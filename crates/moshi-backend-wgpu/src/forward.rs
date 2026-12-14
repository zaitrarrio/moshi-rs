//! Temporal + depth forward-pass definition shared by the GPU wiring
//! ([`crate::gpu_forward`], feature `wgpu`) and its CPU correctness
//! oracle ([`CpuForward`]).
//!
//! This module is pure data + CPU math (no wgpu types), so it compiles
//! and tests headlessly everywhere, including wasm32. It defines:
//!
//! - [`ForwardConfig`]: configurable dims (tiny for tests, medium/wide
//!   synthetic presets, and the real Moshi shapes — constructible and
//!   size-estimable without allocating 7B of synthetic weights).
//! - [`ForwardWeights`]: matrices quantized with the moshi-core ggml
//!   Q8_0 / Q4_K quantizers, **embeddings Q8_0** (the checkpoint's
//!   native format; f32 tables were ~1.06 GB at stock shape), norm
//!   gammas f32. Produced either synthetically
//!   ([`ForwardWeights::generate`], seeded) or from a real GGUF
//!   checkpoint (`crate::weights`). Fused matrices follow the kernel
//!   layout: `qkv` is `[wq; wk; wv]` rows concatenated, `gate_up`
//!   is `[w_gate; w_up]`.
//! - [`CpuForward`]: the same step computed with moshi-core CPU
//!   reference ops over the *dequantized* weights, with the GPU
//!   sampler's CPU mirror (greedy by default). This is the ground
//!   truth the GPU step is checked
//!   against (same weights, same op order; only float reduction order
//!   inside kernels differs).
//!
//! Step semantics mirror `moshi-core`'s `TinyDuplexEngine` minus the
//! stub codec and delay aligner (sampling is GPU-side, which is what
//! keeps the depth chain in one submission):
//!
//! 1. Embed-sum of 17 streams in the order
//!    `[text, own codebooks 0..8, user codebooks 0..8]`
//!    (the caller applies the delay pattern when choosing tokens).
//! 2. Temporal blocks (pre-norm, RoPE, KV ring), final RMSNorm,
//!    text head, sampled text token.
//! 3. Depth walk over the codebooks: per slice, `linear_in` projection
//!    of the temporal state + previous-token embedding (text token for
//!    slice 0), depth blocks (pre-norm, **no RoPE, no final norm** —
//!    upstream depformer shape, as in the CPU engine), output head,
//!    sampled token. Depth KV is fresh per frame and carried
//!    slice-to-slice within the frame.

use moshi_core::config::{MoshiConfig, TransformerConfig};
use moshi_core::cpu::{matvec, rms_norm, transformer_block_forward, BlockWeights};
use moshi_core::kv::KvRingCache;
use moshi_core::quant::{dequantize_q4_k, dequantize_q8_0, quantize_q4_k, quantize_q8_0};
use moshi_core::sampling::Rng;

use crate::gpu_sampling::{sample_mirror, FrameSampling};
use crate::plan::{emb_row_bytes, plan_row_shards, RowShard};

use crate::depth::QuantKind;

/// RMSNorm epsilon, matching moshi-core's CPU block forward.
pub const RMS_EPS: f32 = 1e-8;

/// Synthetic-generation guard: refuse to materialize more than this many
/// bytes of synthetic weights (quantized matrices + Q8 embeddings).
/// Real Moshi shapes are ~8 GB quantized and must come from the weight
/// loader, never from [`SyntheticWeights::generate`].
pub const MAX_SYNTHETIC_BYTES: u64 = 1_500_000_000;

/// Dims + quant choice for one temporal+depth forward step.
///
/// `dim_feedforward` here is the *actual* SwiGLU hidden width the
/// kernels run (gate/up rows), unlike `MoshiConfig`'s convention where
/// the temporal `dim_feedforward = 4 * d_model` and the gated width is
/// `11 * d_model / 4` (see [`ForwardConfig::moshi_shape`]).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ForwardConfig {
    pub temporal: TransformerConfig,
    pub depth: TransformerConfig,
    /// Own-voice codebooks generated per frame (depth slices).
    pub codebooks: usize,
    /// Audio vocabulary including pad (last index).
    pub audio_vocab: usize,
    /// Text input vocabulary (32001 stock: 32000 pieces + start).
    pub text_in_vocab: usize,
    /// Text pad token id fed on cold start / delay steps. Stock
    /// Moshi: 3 (NOT the last index — 32000 is the start token;
    /// docs/PARITY.md). Synthetic configs use the last index.
    pub text_pad_token: u32,
    /// Text output vocabulary (argmax range; must be `<= text_in_vocab`
    /// so the sampled token can seed depth slice 0's embedding).
    pub text_out_vocab: usize,
    /// Matrix quant (transformer/projection matrices, depformer
    /// `linear_in`). Embeddings and output heads (text head,
    /// depformer `linear_out`) are **always Q8_0** and norms f32 —
    /// the mixed-quant shard policy (docs/Q4K-SHARDS.md): embedding
    /// rows add directly into the residual stream and head rows
    /// produce logits directly, so neither gets dot-product error
    /// averaging. `quant = Q4_K` therefore means the browser shard
    /// layout (Q4_K matrices + Q8_0 embeddings/heads + f32 norms),
    /// not all-Q4_K.
    pub quant: QuantKind,
}

impl ForwardConfig {
    /// Tiny synthetic config: exactly `MoshiConfig::tiny()` dims
    /// (temporal d=64/2L, depth d=32/2L, 8 codebooks). Q8_0 only —
    /// Q4_K needs matvec input dims that are multiples of 256.
    pub fn tiny() -> Self {
        Self::from_moshi_config(&MoshiConfig::tiny(), QuantKind::Q8_0)
    }

    /// Medium synthetic config for correctness tests at a less trivial
    /// scale; every matvec input dim is a multiple of 256, so both
    /// Q8_0 and Q4_K run. Temporal d=256/2L, depth d=256/2L.
    pub fn medium(quant: QuantKind) -> Self {
        Self {
            temporal: TransformerConfig {
                d_model: 256,
                num_heads: 4,
                num_layers: 2,
                dim_feedforward: 512,
                context: 32,
                rope_max_period: 10_000.0,
            },
            depth: TransformerConfig {
                d_model: 256,
                num_heads: 4,
                num_layers: 2,
                dim_feedforward: 512,
                context: 8,
                rope_max_period: 10_000.0,
            },
            codebooks: 8,
            audio_vocab: 129,
            text_in_vocab: 256,
            text_pad_token: 255,
            text_out_vocab: 256,
            quant,
        }
    }

    /// Wide synthetic config for desktop GPU benchmarking: big enough
    /// that matvec bandwidth, not dispatch overhead, should dominate,
    /// small enough to generate + upload synthetic weights quickly.
    /// Temporal d=1024/8L (ff 2816 = gated width at this d), depth
    /// d=512/3L. This is **not** the 7B model and its frame times say
    /// nothing directly about 7B realtime; it exercises the same
    /// kernels/dispatch shape at ~1/16 the temporal width-layer product.
    pub fn wide(quant: QuantKind) -> Self {
        Self {
            temporal: TransformerConfig {
                d_model: 1024,
                num_heads: 16,
                num_layers: 8,
                dim_feedforward: 2816,
                context: 512,
                rope_max_period: 10_000.0,
            },
            depth: TransformerConfig {
                d_model: 512,
                num_heads: 8,
                num_layers: 3,
                dim_feedforward: 1536,
                context: 8,
                rope_max_period: 10_000.0,
            },
            codebooks: 8,
            audio_vocab: 2049,
            text_in_vocab: 4096,
            text_pad_token: 4095,
            text_out_vocab: 4096,
            quant,
        }
    }

    /// Real Moshika/Moshiko shapes: temporal 32L d=4096 ff=11264
    /// (gated width), context 3000; depth 6L d=1024 ff=2816, 8
    /// codebooks. Constructible for validation, dispatch counting, and
    /// size estimation; synthetic generation refuses it (see
    /// [`MAX_SYNTHETIC_BYTES`]) — real weights arrive via the loader
    /// integration point documented in `docs/WGPU-FORWARD.md`. The ff
    /// widths must be re-confirmed against the checkpoint tensor shapes
    /// when the loader lands.
    pub fn moshi_shape(quant: QuantKind) -> Self {
        Self {
            temporal: TransformerConfig {
                d_model: 4096,
                num_heads: 32,
                num_layers: 32,
                dim_feedforward: 11264,
                context: 3000,
                rope_max_period: 10_000.0,
            },
            depth: TransformerConfig {
                d_model: 1024,
                num_heads: 16,
                num_layers: 6,
                dim_feedforward: 2816,
                context: 8,
                rope_max_period: 10_000.0,
            },
            codebooks: 8,
            audio_vocab: 2049,
            text_in_vocab: 32001,
            text_pad_token: 3,
            text_out_vocab: 32000,
            quant,
        }
    }

    /// Exact copy of a `MoshiConfig`'s dims (CPU-engine semantics:
    /// `dim_feedforward` used directly as the SwiGLU hidden width).
    pub fn from_moshi_config(cfg: &MoshiConfig, quant: QuantKind) -> Self {
        Self {
            temporal: cfg.temporal,
            depth: cfg.depth,
            codebooks: cfg.audio_codebooks,
            audio_vocab: cfg.audio_vocab,
            text_in_vocab: cfg.text_in_vocab,
            text_pad_token: cfg.text_pad(),
            text_out_vocab: cfg.text_out_vocab,
            quant,
        }
    }

    /// Streams summed into the temporal input: text + own + user.
    pub fn num_streams(&self) -> usize {
        1 + 2 * self.codebooks
    }

    /// Matvec input-dim alignment the quant format requires
    /// (Q8_0 block = 32 weights, Q4_K superblock = 256).
    pub fn quant_alignment(&self) -> usize {
        match self.quant {
            QuantKind::Q8_0 => 32,
            QuantKind::Q4_K => 256,
        }
    }

    /// Output-head quant: always Q8_0 (see `quant`).
    pub const fn head_quant(&self) -> QuantKind {
        QuantKind::Q8_0
    }

    /// Structural validation. Every failure names the offending dim so
    /// CLI/config errors are actionable without a debugger.
    pub fn validate(&self) -> Result<(), String> {
        for (name, t) in [("temporal", &self.temporal), ("depth", &self.depth)] {
            if t.d_model == 0 || t.num_heads == 0 || t.num_layers == 0 {
                return Err(format!("{name}: d_model/num_heads/num_layers must be > 0"));
            }
            if !t.d_model.is_multiple_of(t.num_heads) {
                return Err(format!(
                    "{name}: d_model {} not divisible by num_heads {}",
                    t.d_model, t.num_heads
                ));
            }
            let head_dim = t.head_dim();
            if head_dim < 2 || !head_dim.is_multiple_of(2) {
                return Err(format!(
                    "{name}: head_dim {head_dim} must be even and >= 2 (RoPE pairs)"
                ));
            }
            if head_dim > 1024 {
                return Err(format!(
                    "{name}: head_dim {head_dim} exceeds decode_attention kernel cap 1024"
                ));
            }
            if t.context == 0 {
                return Err(format!("{name}: context must be > 0"));
            }
            if t.rope_max_period <= 0.0 {
                return Err(format!("{name}: rope_max_period must be > 0"));
            }
            let align = self.quant_alignment();
            for (what, dim) in [
                ("d_model", t.d_model),
                ("dim_feedforward", t.dim_feedforward),
            ] {
                if !dim.is_multiple_of(align) {
                    return Err(format!(
                        "{name} {what}={dim} is not a multiple of {align}, required by {:?} matvec",
                        self.quant
                    ));
                }
            }
            // One workgroup per matvec output row; WebGPU's default
            // max_compute_workgroups_per_dimension is 65535.
            for (what, rows) in [
                ("qkv rows", 3 * t.d_model),
                ("gate_up rows", 2 * t.dim_feedforward),
            ] {
                if rows > 65_535 {
                    return Err(format!(
                        "{name} {what}={rows} exceeds 65535 workgroups/dimension"
                    ));
                }
            }
        }
        if self.codebooks == 0 {
            return Err("codebooks must be > 0".into());
        }
        if self.depth.context < self.codebooks {
            return Err(format!(
                "depth context {} < codebooks {} (depth KV must hold one slot per slice)",
                self.depth.context, self.codebooks
            ));
        }
        if self.audio_vocab < 2 {
            return Err("audio_vocab must be >= 2 (tokens + pad)".into());
        }
        if self.text_in_vocab < 2 || self.text_out_vocab == 0 {
            return Err("text vocabs must be >= 2 in / >= 1 out".into());
        }
        if self.text_out_vocab > self.text_in_vocab {
            return Err(format!(
                "text_out_vocab {} > text_in_vocab {} (sampled text token seeds depth slice 0)",
                self.text_out_vocab, self.text_in_vocab
            ));
        }
        if self.text_out_vocab > 65_535 || self.audio_vocab - 1 > 65_535 {
            return Err("output head rows exceed 65535 workgroups/dimension".into());
        }
        Ok(())
    }

    /// Dispatches in the temporal stage of one frame:
    /// embed_gather + layers * 12 + out_norm + text_head + sample
    /// (base count; row-sharded matrices add dispatches — see
    /// `crate::plan::UploadPlan` for the authoritative count).
    /// Per layer: rms_norm, qkv, rope, kv_write, attention, attn_out,
    /// residual, rms_norm, gate_up, silu_mul, down, residual.
    pub fn temporal_dispatches(&self) -> usize {
        1 + self.temporal.num_layers * 12 + 3
    }

    /// Dispatches in the depth stage of one frame:
    /// codebooks * (linear_in + embed_gather + layers * 11 + head + sample).
    /// Per layer: rms_norm, qkv, kv_write, attention, attn_out,
    /// residual, rms_norm, gate_up, silu_mul, down, residual
    /// (no RoPE in the depformer). Matches `DepthScheduler`'s plan at
    /// the same shape (560 at stock Moshi depth dims).
    pub fn depth_dispatches(&self) -> usize {
        self.codebooks * (2 + self.depth.num_layers * 11 + 2)
    }

    pub fn total_dispatches(&self) -> usize {
        self.temporal_dispatches() + self.depth_dispatches()
    }

    fn quant_matrix_bytes(&self, rows: usize, cols: usize) -> u64 {
        Self::matrix_bytes(self.quant, rows, cols)
    }

    fn matrix_bytes(quant: QuantKind, rows: usize, cols: usize) -> u64 {
        let per_row = match quant {
            QuantKind::Q8_0 => (cols / 32) * 34,
            QuantKind::Q4_K => (cols / 256) * 144,
        };
        (rows as u64).saturating_mul(per_row as u64)
    }

    fn block_weight_bytes(&self, t: &TransformerConfig) -> u64 {
        let (d, ff) = (t.d_model, t.dim_feedforward);
        let matrices = self.quant_matrix_bytes(3 * d, d)
            + self.quant_matrix_bytes(d, d)
            + self.quant_matrix_bytes(2 * ff, d)
            + self.quant_matrix_bytes(d, ff);
        matrices + (2 * d * 4) as u64 // two f32 norm gammas
    }

    /// GPU-resident weight bytes: quantized matrices + Q8_0
    /// embeddings + f32 norm gammas. Excludes activations/uniforms
    /// and KV (see [`Self::kv_bytes`]; full accounting in
    /// `crate::plan::UploadPlan`). At stock Q8 this equals the real
    /// checkpoint's tensor-data size exactly.
    pub fn weight_bytes(&self) -> u64 {
        let (d, dd) = (self.temporal.d_model, self.depth.d_model);
        let mut total = 0u64;
        // Temporal embedding tables: text + 2*codebooks audio, Q8_0.
        let emb_rows = self.text_in_vocab + 2 * self.codebooks * self.audio_vocab;
        total += emb_rows as u64 * emb_row_bytes(d) as u64;
        total += self.temporal.num_layers as u64 * self.block_weight_bytes(&self.temporal);
        total += (d as u64) * 4; // out_norm
        total += Self::matrix_bytes(self.head_quant(), self.text_out_vocab, d); // Q8 head
                                                                                // Depth slices (per-codebook weight sets).
        for s in 0..self.codebooks {
            let in_vocab = if s == 0 {
                self.text_in_vocab
            } else {
                self.audio_vocab
            };
            total += in_vocab as u64 * emb_row_bytes(dd) as u64;
            total += self.quant_matrix_bytes(dd, d); // linear_in
            total += self.depth.num_layers as u64 * self.block_weight_bytes(&self.depth);
            total += Self::matrix_bytes(self.head_quant(), self.audio_vocab - 1, dd);
            // linear_out Q8 head
        }
        total
    }

    /// KV ring bytes with f16 storage (the v0.3 default): temporal
    /// per layer `2 * context * d_model * 2 B`, depth likewise.
    /// Stock shape: ~1.57 GB (f32 was ~3.15 GB).
    pub fn kv_bytes(&self) -> u64 {
        self.kv_bytes_with(true)
    }

    pub fn kv_bytes_with(&self, f16: bool) -> u64 {
        let elem = if f16 { 2u64 } else { 4u64 };
        let stack = |t: &TransformerConfig| {
            (t.num_layers as u64) * 2 * (t.context as u64) * (t.d_model as u64) * elem
        };
        stack(&self.temporal) + stack(&self.depth)
    }
}

/// One quantized matrix, row-major `[rows, cols]`, packed ggml blocks.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct QuantMatrix {
    pub rows: usize,
    pub cols: usize,
    pub bytes: Vec<u8>,
}

impl QuantMatrix {
    /// Packed bytes per row (the matvec kernel's `row_bytes` param).
    pub fn row_bytes(&self, quant: QuantKind) -> usize {
        match quant {
            QuantKind::Q8_0 => (self.cols / 32) * 34,
            QuantKind::Q4_K => (self.cols / 256) * 144,
        }
    }

    /// Dequantize to f32 `[rows, cols]` with the moshi-core reference
    /// dequantizer — exactly the values the GPU kernel reconstructs.
    pub fn dequantized(&self, quant: QuantKind) -> Vec<f32> {
        match quant {
            QuantKind::Q8_0 => dequantize_q8_0(&self.bytes, self.rows * self.cols),
            QuantKind::Q4_K => dequantize_q4_k(&self.bytes, self.rows * self.cols),
        }
    }
}

/// Dequantize one Q8_0 embedding row — the CPU mirror of one
/// stream's contribution in `embed_gather_q8_sharded`. Exact vs
/// slicing the fully dequantized table (same blocks, same math).
pub fn gather_q8_row(table: &QuantMatrix, row: usize) -> Vec<f32> {
    assert!(row < table.rows, "emb row {row} >= {}", table.rows);
    let row_bytes = emb_row_bytes(table.cols);
    let start = row * row_bytes;
    dequantize_q8_0(&table.bytes[start..start + row_bytes], table.cols)
}

/// CPU mirror of row-sharded matvec dispatch: each shard computes
/// its row range independently (the GPU writes via `y_off`), so the
/// result is bit-identical to the unsharded matvec over the same
/// dequantized weights. `shards` must partition `m.rows`
/// (see `crate::plan::plan_row_shards`).
pub fn matvec_sharded(
    m: &QuantMatrix,
    quant: QuantKind,
    shards: &[RowShard],
    x: &[f32],
) -> Vec<f32> {
    let w = m.dequantized(quant);
    let mut y = vec![0.0f32; m.rows];
    for shard in shards {
        let part = matvec(
            &w[shard.row_start * m.cols..shard.row_end() * m.cols],
            shard.row_count,
            m.cols,
            x,
        );
        y[shard.row_start..shard.row_end()].copy_from_slice(&part);
    }
    y
}

/// Shards for a matrix at `cap` (convenience over `plan_row_shards`
/// with the matrix's row bytes).
pub fn matrix_shards(m: &QuantMatrix, quant: QuantKind, cap: u64) -> Result<Vec<RowShard>, String> {
    plan_row_shards(m.rows, m.row_bytes(quant), cap)
}

/// One transformer block's weights in fused kernel layout.
#[derive(Debug, Clone)]
pub struct BlockWeightsQ {
    pub attn_norm: Vec<f32>,  // [d]
    pub qkv: QuantMatrix,     // [3d, d] = wq; wk; wv
    pub wo: QuantMatrix,      // [d, d]
    pub ffn_norm: Vec<f32>,   // [d]
    pub gate_up: QuantMatrix, // [2ff, d] = w_gate; w_up
    pub down: QuantMatrix,    // [d, ff]
}

/// One depth slice's (codebook step's) weight set.
#[derive(Debug, Clone)]
pub struct DepthSliceWeights {
    /// Previous-token embedding table `[in_vocab, depth_d]`, Q8_0.
    /// Slice 0's in_vocab is the text vocab, later slices' the audio
    /// vocab (upstream depformer conditioning).
    pub emb: QuantMatrix,
    pub in_vocab: usize,
    pub linear_in: QuantMatrix, // [depth_d, temporal_d]
    pub blocks: Vec<BlockWeightsQ>,
    pub linear_out: QuantMatrix, // [audio_vocab - 1, depth_d]
}

/// Owned forward weights for a [`ForwardConfig`]: synthetic
/// ([`ForwardWeights::generate`]) or loaded from GGUF
/// (`crate::weights::load_forward_weights`). The GPU upload path
/// does not require this owned form — `crate::weights::WeightProvider`
/// streams tensor-by-tensor from mmap — but the CPU oracle and
/// tests use it.
///
/// Synthetic generation order (fixed, seeded): temporal embedding
/// tables (text, then own codebooks, then user codebooks), temporal
/// blocks, text head, then per depth slice (emb, linear_in, blocks,
/// linear_out). Matrix entries are uniform in
/// `(-1/sqrt(cols), 1/sqrt(cols))` like the tiny CPU engine; norm
/// gammas are ones. Synthetic weights produce noise tokens — they
/// exist to exercise wiring and measure kernel throughput shape,
/// never speech.
#[derive(Debug, Clone)]
pub struct ForwardWeights {
    pub config: ForwardConfig,
    /// Per-stream temporal embedding tables, Q8_0, in stream order
    /// `[text, own.., user..]`: first `[text_in_vocab, d]`, then
    /// `2 * codebooks` tables `[audio_vocab, d]`.
    pub temporal_emb_tables: Vec<QuantMatrix>,
    pub temporal_blocks: Vec<BlockWeightsQ>,
    pub out_norm: Vec<f32>, // [d]
    pub text_head: QuantMatrix,
    pub depth_slices: Vec<DepthSliceWeights>,
}

/// Back-compat alias (v0.2 name).
pub type SyntheticWeights = ForwardWeights;

impl ForwardWeights {
    /// Row offset of each stream's table in the concatenated
    /// temporal embedding row space (what the sharded gather kernel
    /// indexes with).
    pub fn temporal_emb_row_offsets(&self) -> Vec<u32> {
        let mut offsets = Vec::with_capacity(self.temporal_emb_tables.len());
        let mut acc = 0u32;
        for table in &self.temporal_emb_tables {
            offsets.push(acc);
            acc += table.rows as u32;
        }
        offsets
    }
}

fn synth_f32(rng: &mut Rng, n: usize, scale: f32) -> Vec<f32> {
    (0..n).map(|_| rng.next_signed() * scale).collect()
}

fn synth_quant(rng: &mut Rng, rows: usize, cols: usize, quant: QuantKind) -> QuantMatrix {
    let scale = 1.0 / (cols as f32).sqrt();
    let w = synth_f32(rng, rows * cols, scale);
    let bytes = match quant {
        QuantKind::Q8_0 => quantize_q8_0(&w),
        QuantKind::Q4_K => quantize_q4_k(&w),
    };
    QuantMatrix { rows, cols, bytes }
}

fn synth_block(rng: &mut Rng, t: &TransformerConfig, quant: QuantKind) -> BlockWeightsQ {
    let (d, ff) = (t.d_model, t.dim_feedforward);
    BlockWeightsQ {
        attn_norm: vec![1.0; d],
        qkv: synth_quant(rng, 3 * d, d, quant),
        wo: synth_quant(rng, d, d, quant),
        ffn_norm: vec![1.0; d],
        gate_up: synth_quant(rng, 2 * ff, d, quant),
        down: synth_quant(rng, d, ff, quant),
    }
}

impl ForwardWeights {
    /// Generate with a fixed seed. Refuses configs whose estimated
    /// weight bytes exceed [`MAX_SYNTHETIC_BYTES`] (real Moshi shapes)
    /// instead of attempting a multi-GB allocation.
    pub fn generate(config: ForwardConfig, seed: u64) -> Result<Self, String> {
        config.validate()?;
        let bytes = config.weight_bytes();
        if bytes > MAX_SYNTHETIC_BYTES {
            return Err(format!(
                "refusing synthetic generation: config needs ~{:.2} GB of weights \
                 (limit {:.2} GB); real shapes must come from the weight loader",
                bytes as f64 / 1e9,
                MAX_SYNTHETIC_BYTES as f64 / 1e9
            ));
        }
        // Mix the seed first: moshi-core's Rng forces state odd
        // (`seed | 1`), which would alias adjacent seed pairs.
        let mut rng = Rng::new(seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ 0x6d6f_7368_695f_7273);
        let (d, dd) = (config.temporal.d_model, config.depth.d_model);
        let cb = config.codebooks;

        // Embeddings are Q8_0 whatever the matrix quant is.
        let synth_emb = |rng: &mut Rng, rows: usize, dim: usize| QuantMatrix {
            rows,
            cols: dim,
            bytes: quantize_q8_0(&synth_f32(rng, rows * dim, 1.0 / (dim as f32).sqrt())),
        };
        let mut temporal_emb_tables = Vec::with_capacity(config.num_streams());
        temporal_emb_tables.push(synth_emb(&mut rng, config.text_in_vocab, d));
        for _ in 0..2 * cb {
            temporal_emb_tables.push(synth_emb(&mut rng, config.audio_vocab, d));
        }

        let temporal_blocks = (0..config.temporal.num_layers)
            .map(|_| synth_block(&mut rng, &config.temporal, config.quant))
            .collect();
        let text_head = synth_quant(&mut rng, config.text_out_vocab, d, config.head_quant());

        let depth_slices = (0..cb)
            .map(|s| {
                let in_vocab = if s == 0 {
                    config.text_in_vocab
                } else {
                    config.audio_vocab
                };
                DepthSliceWeights {
                    emb: synth_emb(&mut rng, in_vocab, dd),
                    in_vocab,
                    linear_in: synth_quant(&mut rng, dd, d, config.quant),
                    blocks: (0..config.depth.num_layers)
                        .map(|_| synth_block(&mut rng, &config.depth, config.quant))
                        .collect(),
                    linear_out: synth_quant(
                        &mut rng,
                        config.audio_vocab - 1,
                        dd,
                        config.head_quant(),
                    ),
                }
            })
            .collect();

        Ok(Self {
            config,
            temporal_emb_tables,
            temporal_blocks,
            out_norm: vec![1.0; d],
            text_head,
            depth_slices,
        })
    }
}

/// Tokens fed into one frame step. The caller owns delay alignment:
/// these are exactly the tokens embedded this frame.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FrameInput {
    /// Previous inner-monologue text token (`< text_in_vocab`).
    pub text_token: u32,
    /// Own-voice codebook tokens, `codebooks` long (`< audio_vocab`).
    pub own_tokens: Vec<u32>,
    /// User codebook tokens, `codebooks` long (`< audio_vocab`).
    pub user_tokens: Vec<u32>,
}

impl FrameInput {
    /// All-pad input (text pad + audio pads): the cold-start frame.
    pub fn pad(config: &ForwardConfig) -> Self {
        Self {
            text_token: config.text_pad_token,
            own_tokens: vec![(config.audio_vocab - 1) as u32; config.codebooks],
            user_tokens: vec![(config.audio_vocab - 1) as u32; config.codebooks],
        }
    }

    pub fn validate(&self, config: &ForwardConfig) -> Result<(), String> {
        if self.text_token as usize >= config.text_in_vocab {
            return Err(format!(
                "text_token {} >= text_in_vocab {}",
                self.text_token, config.text_in_vocab
            ));
        }
        for (name, toks) in [
            ("own_tokens", &self.own_tokens),
            ("user_tokens", &self.user_tokens),
        ] {
            if toks.len() != config.codebooks {
                return Err(format!(
                    "{name} has {} tokens, config wants {} codebooks",
                    toks.len(),
                    config.codebooks
                ));
            }
            if let Some(&t) = toks.iter().find(|&&t| t as usize >= config.audio_vocab) {
                return Err(format!(
                    "{name} token {t} >= audio_vocab {}",
                    config.audio_vocab
                ));
            }
        }
        Ok(())
    }

    /// Stream-order token list `[text, own.., user..]` for embed-sum.
    pub fn stream_tokens(&self) -> Vec<u32> {
        let mut v = Vec::with_capacity(1 + self.own_tokens.len() + self.user_tokens.len());
        v.push(self.text_token);
        v.extend_from_slice(&self.own_tokens);
        v.extend_from_slice(&self.user_tokens);
        v
    }
}

/// What to read back from a step. Tokens always; logits are opt-in
/// because at real vocabs the text logits alone are 128 KB/frame.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct StepOptions {
    pub read_logits: bool,
}

/// Per-step execution accounting. For the GPU step, `submissions` is
/// the number of command-buffer submissions (design goal: exactly 1);
/// `host_writes` counts `queue.write_buffer` uploads (input tokens +
/// dynamic uniforms) which wgpu may submit internally but which are
/// not command buffers we encode. CPU reference reports zeros.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct StepStats {
    pub dispatches: usize,
    pub temporal_dispatches: usize,
    pub depth_dispatches: usize,
    pub submissions: usize,
    pub host_writes: usize,
    /// GPU timestamp duration of the temporal compute pass, when the
    /// adapter exposes `TIMESTAMP_QUERY`; `None` otherwise.
    pub gpu_temporal_ms: Option<f64>,
    /// GPU timestamp duration of the depth compute pass.
    pub gpu_depth_ms: Option<f64>,
}

/// Output of one frame step (greedy tokens).
#[derive(Debug, Clone, PartialEq)]
pub struct FrameOutput {
    pub text_token: u32,
    /// Own-voice codebook tokens, `codebooks` long, **not**
    /// delay-aligned (alignment is the caller's stream layer).
    pub audio_tokens: Vec<u32>,
    pub text_logits: Option<Vec<f32>>,
    /// Per-slice depth logits, `codebooks` rows of `audio_vocab - 1`.
    pub depth_logits: Option<Vec<Vec<f32>>>,
    pub stats: StepStats,
}

fn dequant_block(b: &BlockWeightsQ, t: &TransformerConfig, quant: QuantKind) -> BlockWeights {
    let (d, ff) = (t.d_model, t.dim_feedforward);
    let qkv = b.qkv.dequantized(quant);
    let gate_up = b.gate_up.dequantized(quant);
    BlockWeights {
        attn_norm: b.attn_norm.clone(),
        wq: qkv[0..d * d].to_vec(),
        wk: qkv[d * d..2 * d * d].to_vec(),
        wv: qkv[2 * d * d..3 * d * d].to_vec(),
        wo: b.wo.dequantized(quant),
        ffn_norm: b.ffn_norm.clone(),
        w_gate: gate_up[0..ff * d].to_vec(),
        w_up: gate_up[ff * d..2 * ff * d].to_vec(),
        w_down: b.down.dequantized(quant),
    }
}

struct CpuDepthSlice {
    emb: Vec<f32>,
    linear_in: Vec<f32>,
    blocks: Vec<BlockWeights>,
    linear_out: Vec<f32>,
}

/// CPU reference forward over dequantized weights: the correctness
/// oracle for the GPU step. Uses moshi-core's
/// `transformer_block_forward` / `rms_norm` / `matvec` directly.
/// Options mirror the GPU layout choices so parity tests compare
/// like with like: `kv_f16` rounds K/V through f16 on push (exactly
/// the GPU storage), and `sampling` draws via the GPU sampler's CPU
/// mirror with the same seeded state sequence.
pub struct CpuForward {
    config: ForwardConfig,
    emb_tables: Vec<Vec<f32>>,
    temporal_blocks: Vec<BlockWeights>,
    out_norm: Vec<f32>,
    text_head: Vec<f32>,
    depth_slices: Vec<CpuDepthSlice>,
    temporal_kv: KvRingCache,
    kv_f16: bool,
    sampling: FrameSampling,
    rng_state: u32,
    position: usize,
}

impl CpuForward {
    /// Greedy sampling, f32 KV (v0.2 oracle behaviour).
    pub fn new(weights: &ForwardWeights) -> Self {
        Self::with_options(weights, false, FrameSampling::default())
    }

    pub fn with_options(weights: &ForwardWeights, kv_f16: bool, sampling: FrameSampling) -> Self {
        let cfg = weights.config;
        Self {
            config: cfg,
            emb_tables: weights
                .temporal_emb_tables
                .iter()
                .map(|t| t.dequantized(QuantKind::Q8_0))
                .collect(),
            temporal_blocks: weights
                .temporal_blocks
                .iter()
                .map(|b| dequant_block(b, &cfg.temporal, cfg.quant))
                .collect(),
            out_norm: weights.out_norm.clone(),
            text_head: weights.text_head.dequantized(cfg.head_quant()),
            depth_slices: weights
                .depth_slices
                .iter()
                .map(|s| CpuDepthSlice {
                    emb: s.emb.dequantized(QuantKind::Q8_0),
                    linear_in: s.linear_in.dequantized(cfg.quant),
                    blocks: s
                        .blocks
                        .iter()
                        .map(|b| dequant_block(b, &cfg.depth, cfg.quant))
                        .collect(),
                    linear_out: s.linear_out.dequantized(cfg.head_quant()),
                })
                .collect(),
            temporal_kv: KvRingCache::with_f16_storage(
                cfg.temporal.num_layers,
                cfg.temporal.context,
                cfg.temporal.d_model,
                kv_f16,
            ),
            kv_f16,
            sampling,
            rng_state: sampling.seed,
            position: 0,
        }
    }

    pub fn config(&self) -> &ForwardConfig {
        &self.config
    }

    pub fn position(&self) -> usize {
        self.position
    }

    pub fn reset(&mut self) {
        self.temporal_kv.clear();
        self.rng_state = self.sampling.seed;
        self.position = 0;
    }

    /// One frame step (sampling per constructor options; greedy by
    /// default). Logits are always computed;
    /// `options.read_logits` only controls whether they are returned,
    /// mirroring the GPU readback contract.
    pub fn step(
        &mut self,
        input: &FrameInput,
        options: StepOptions,
    ) -> Result<FrameOutput, String> {
        let cfg = self.config;
        input.validate(&cfg)?;
        let (d, dd) = (cfg.temporal.d_model, cfg.depth.d_model);

        // 1. Embed-sum in stream order [text, own.., user..].
        let mut x = vec![0.0f32; d];
        for (stream, &tok) in input.stream_tokens().iter().enumerate() {
            let base = tok as usize * d;
            for (a, b) in x.iter_mut().zip(&self.emb_tables[stream][base..base + d]) {
                *a += b;
            }
        }

        // 2. Temporal blocks (RoPE + KV ring).
        for (layer, block) in self.temporal_blocks.iter().enumerate() {
            x = transformer_block_forward(
                &x,
                block,
                &cfg.temporal,
                &mut self.temporal_kv,
                layer,
                self.position,
                true,
            );
        }

        // 3. Final norm + text head + greedy token.
        let normed = rms_norm(&x, &self.out_norm, RMS_EPS);
        let text_logits = matvec(&self.text_head, cfg.text_out_vocab, d, &normed);
        let text_token = sample_mirror(&text_logits, &self.sampling.text, &mut self.rng_state);

        // 4. Depth walk: fresh KV per frame, carried slice-to-slice,
        //    no RoPE, no final norm (depformer shape).
        let mut depth_kv =
            KvRingCache::with_f16_storage(cfg.depth.num_layers, cfg.depth.context, dd, self.kv_f16);
        let mut audio_tokens = Vec::with_capacity(cfg.codebooks);
        let mut depth_logits = Vec::with_capacity(cfg.codebooks);
        let mut prev_token = text_token;
        for (s, slice) in self.depth_slices.iter().enumerate() {
            // Depformer input is the out-normed hidden (upstream lm.rs:897-899;
            // docs/PARITY.md), not the raw temporal output.
            let mut h = matvec(&slice.linear_in, dd, d, &normed);
            let base = prev_token as usize * dd;
            for (a, b) in h.iter_mut().zip(&slice.emb[base..base + dd]) {
                *a += b;
            }
            for (layer, block) in slice.blocks.iter().enumerate() {
                h = transformer_block_forward(
                    &h,
                    block,
                    &cfg.depth,
                    &mut depth_kv,
                    layer,
                    s,
                    false,
                );
            }
            let logits = matvec(&slice.linear_out, cfg.audio_vocab - 1, dd, &h);
            let tok = sample_mirror(&logits, &self.sampling.depth, &mut self.rng_state);
            audio_tokens.push(tok);
            depth_logits.push(logits);
            prev_token = tok;
        }

        self.position += 1;
        Ok(FrameOutput {
            text_token,
            audio_tokens,
            text_logits: options.read_logits.then_some(text_logits),
            depth_logits: options.read_logits.then_some(depth_logits),
            stats: StepStats::default(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use moshi_core::sampling::argmax;

    #[test]
    fn presets_validate_and_dispatch_counts() {
        for cfg in [
            ForwardConfig::tiny(),
            ForwardConfig::medium(QuantKind::Q8_0),
            ForwardConfig::medium(QuantKind::Q4_K),
            ForwardConfig::wide(QuantKind::Q8_0),
            ForwardConfig::wide(QuantKind::Q4_K),
            ForwardConfig::moshi_shape(QuantKind::Q8_0),
            ForwardConfig::moshi_shape(QuantKind::Q4_K),
        ] {
            cfg.validate().unwrap();
        }
        // Stock Moshi depth: 8 * (2 + 6*11 + 2) = 560, one submit.
        let moshi = ForwardConfig::moshi_shape(QuantKind::Q8_0);
        assert_eq!(moshi.depth_dispatches(), 560);
        // Temporal: 1 + 32*12 + 3 = 388. Whole frame 948 dispatches.
        assert_eq!(moshi.temporal_dispatches(), 388);
        assert_eq!(moshi.total_dispatches(), 948);
        // Tiny: temporal 1+24+3=28, depth 8*(2+22+2)=208.
        let tiny = ForwardConfig::tiny();
        assert_eq!(tiny.total_dispatches(), 28 + 208);
    }

    #[test]
    fn validation_rejects_bad_dims() {
        // Q4_K at tiny dims: d=64 is not a multiple of 256.
        let mut cfg = ForwardConfig::tiny();
        cfg.quant = QuantKind::Q4_K;
        assert!(cfg.validate().unwrap_err().contains("multiple of 256"));
        // Depth context smaller than codebooks.
        let mut cfg = ForwardConfig::tiny();
        cfg.depth.context = 4;
        assert!(cfg.validate().unwrap_err().contains("depth context"));
        // Head dim not dividing d_model.
        let mut cfg = ForwardConfig::tiny();
        cfg.temporal.num_heads = 3;
        assert!(cfg.validate().is_err());
    }

    #[test]
    fn moshi_shape_sizes_are_honest() {
        let cfg = ForwardConfig::moshi_shape(QuantKind::Q8_0);
        // KV f16 (default): 1,573,060,608 B; f32 exactly double.
        assert_eq!(cfg.kv_bytes(), 1_573_060_608);
        assert_eq!(cfg.kv_bytes_with(false), 2 * cfg.kv_bytes());
        // Weight bytes == real checkpoint tensor-data size.
        assert_eq!(cfg.weight_bytes(), 8_169_420_704 - 46_240);
        // Synthetic generation must refuse real shapes, not allocate.
        let err = SyntheticWeights::generate(cfg, 1).unwrap_err();
        assert!(err.contains("refusing synthetic generation"), "{err}");
    }

    #[test]
    fn synthetic_generation_is_deterministic() {
        let a = SyntheticWeights::generate(ForwardConfig::tiny(), 42).unwrap();
        let b = SyntheticWeights::generate(ForwardConfig::tiny(), 42).unwrap();
        assert_eq!(a.temporal_emb_tables, b.temporal_emb_tables);
        assert_eq!(
            a.temporal_blocks[0].qkv.bytes,
            b.temporal_blocks[0].qkv.bytes
        );
        assert_eq!(
            a.depth_slices[7].linear_out.bytes,
            b.depth_slices[7].linear_out.bytes
        );
        let c = SyntheticWeights::generate(ForwardConfig::tiny(), 43).unwrap();
        assert_ne!(a.temporal_emb_tables, c.temporal_emb_tables);
        // Fused shapes.
        assert_eq!(
            (a.temporal_blocks[0].qkv.rows, a.temporal_blocks[0].qkv.cols),
            (192, 64)
        );
        assert_eq!(
            (
                a.temporal_blocks[0].gate_up.rows,
                a.temporal_blocks[0].gate_up.cols
            ),
            (256, 64)
        );
        assert_eq!(a.temporal_emb_tables.len(), 17);
        assert_eq!(a.temporal_emb_row_offsets().len(), 17);
    }

    #[test]
    fn cpu_step_tiny_feedback_and_reset() {
        let weights = SyntheticWeights::generate(ForwardConfig::tiny(), 7).unwrap();
        let mut cpu = CpuForward::new(&weights);
        let mut input = FrameInput::pad(&weights.config);
        let mut first = None;
        for frame in 0..4 {
            let out = cpu.step(&input, StepOptions { read_logits: true }).unwrap();
            assert_eq!(out.audio_tokens.len(), 8);
            assert!(out.audio_tokens.iter().all(|&t| t < 255));
            let logits = out.text_logits.as_ref().unwrap();
            assert_eq!(logits.len(), 511); // tiny text_out_vocab (start input-only)
            assert!(logits.iter().all(|v| v.is_finite()));
            assert_eq!(out.depth_logits.as_ref().unwrap().len(), 8);
            assert_eq!(out.depth_logits.as_ref().unwrap()[0].len(), 255);
            // Greedy token is the argmax of its own logits.
            assert_eq!(out.text_token, argmax(logits));
            if frame == 0 {
                first = Some(out.clone());
            }
            input = FrameInput {
                text_token: out.text_token,
                own_tokens: out.audio_tokens.clone(),
                user_tokens: vec![0; 8],
            };
        }
        assert_eq!(cpu.position(), 4);
        cpu.reset();
        let again = cpu
            .step(
                &FrameInput::pad(&weights.config),
                StepOptions { read_logits: true },
            )
            .unwrap();
        assert_eq!(again, first.unwrap());
    }

    #[test]
    fn cpu_step_medium_q4_k_runs() {
        let weights =
            SyntheticWeights::generate(ForwardConfig::medium(QuantKind::Q4_K), 9).unwrap();
        let mut cpu = CpuForward::new(&weights);
        let out = cpu
            .step(
                &FrameInput::pad(&weights.config),
                StepOptions { read_logits: true },
            )
            .unwrap();
        assert!(out.text_logits.unwrap().iter().all(|v| v.is_finite()));
        assert_eq!(out.audio_tokens.len(), 8);
    }

    #[test]
    fn quantized_gather_matches_dequantized_table() {
        let weights = ForwardWeights::generate(ForwardConfig::tiny(), 3).unwrap();
        for table in &weights.temporal_emb_tables {
            let full = table.dequantized(QuantKind::Q8_0);
            for row in [0, 1, table.rows / 2, table.rows - 1] {
                assert_eq!(
                    gather_q8_row(table, row),
                    full[row * table.cols..(row + 1) * table.cols],
                    "row {row}"
                );
            }
        }
        // Depth slice-0 table (text vocab rows) too.
        let table = &weights.depth_slices[0].emb;
        let full = table.dequantized(QuantKind::Q8_0);
        assert_eq!(
            gather_q8_row(table, 7),
            full[7 * table.cols..8 * table.cols]
        );
    }

    #[test]
    fn sharded_matvec_matches_unsharded_exactly() {
        // Medium Q8 text head (256x256) forced into many shards by a
        // tiny cap; also Q4_K gate_up. Row sharding must be exact.
        for quant in [QuantKind::Q8_0, QuantKind::Q4_K] {
            let weights = ForwardWeights::generate(ForwardConfig::medium(quant), 5).unwrap();
            let m = &weights.temporal_blocks[0].gate_up;
            let x: Vec<f32> = (0..m.cols).map(|i| ((i % 13) as f32 - 6.0) / 7.0).collect();
            let unsharded = matvec(&m.dequantized(quant), m.rows, m.cols, &x);
            for cap in [1024u64, 4096, 1 << 20] {
                let shards = matrix_shards(m, quant, cap).unwrap();
                assert_eq!(shards.iter().map(|s| s.row_count).sum::<usize>(), m.rows);
                assert!(shards.iter().all(|s| s.bytes <= cap));
                assert_eq!(
                    matvec_sharded(m, quant, &shards, &x),
                    unsharded,
                    "cap {cap}"
                );
            }
        }
    }

    #[test]
    fn cpu_f16_kv_close_to_f32_and_sampling_deterministic() {
        use moshi_core::sampling::SamplingParams;
        let weights = ForwardWeights::generate(ForwardConfig::medium(QuantKind::Q8_0), 11).unwrap();
        let cfg = weights.config;
        let run = |kv_f16: bool, sampling: FrameSampling| {
            let mut cpu = CpuForward::with_options(&weights, kv_f16, sampling);
            let mut input = FrameInput::pad(&cfg);
            let mut outs = Vec::new();
            for _ in 0..4 {
                let out = cpu.step(&input, StepOptions { read_logits: true }).unwrap();
                input = FrameInput {
                    text_token: out.text_token,
                    own_tokens: out.audio_tokens.clone(),
                    user_tokens: vec![0; cfg.codebooks],
                };
                outs.push(out);
            }
            outs
        };
        let f32_outs = run(false, FrameSampling::default());
        let f16_outs = run(true, FrameSampling::default());
        let mut max_diff = 0.0f32;
        for (a, b) in f32_outs.iter().zip(&f16_outs) {
            for (x, y) in a
                .text_logits
                .as_ref()
                .unwrap()
                .iter()
                .zip(b.text_logits.as_ref().unwrap())
            {
                max_diff = max_diff.max((x - y).abs());
            }
        }
        eprintln!("cpu f16-vs-f32 KV text-logit max diff over 4 frames: {max_diff:.3e}");
        // f16 KV rounding (rel <= 2^-11 per stored element) through
        // 2 layers stays well under the GPU parity tolerance scale.
        assert!(max_diff < 5e-3, "f16 KV logit diff {max_diff}");
        // Sampled run: same seed reproduces, tokens in vocab.
        let sampling = FrameSampling {
            text: SamplingParams {
                temperature: 0.8,
                top_k: 40,
                top_p: 0.95,
            },
            depth: SamplingParams {
                temperature: 0.8,
                top_k: 40,
                top_p: 0.95,
            },
            seed: 42,
        };
        let a = run(true, sampling);
        let b = run(true, sampling);
        assert_eq!(
            a.iter()
                .map(|o| (o.text_token, o.audio_tokens.clone()))
                .collect::<Vec<_>>(),
            b.iter()
                .map(|o| (o.text_token, o.audio_tokens.clone()))
                .collect::<Vec<_>>()
        );
        assert!(a.iter().all(|o| o.audio_tokens.iter().all(|&t| t < 128)));
    }

    #[test]
    fn frame_input_validation() {
        let cfg = ForwardConfig::tiny();
        let mut input = FrameInput::pad(&cfg);
        input.own_tokens.pop();
        assert!(input.validate(&cfg).is_err());
        let mut input = FrameInput::pad(&cfg);
        input.user_tokens[0] = 9999;
        assert!(input.validate(&cfg).is_err());
    }
}
