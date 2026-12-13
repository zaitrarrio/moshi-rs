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
//! - [`SyntheticWeights`]: deterministic seeded weights, matrices
//!   quantized with the moshi-core ggml Q8_0 / Q4_K quantizers,
//!   embeddings and norm gammas kept f32. Fused matrices follow the
//!   kernel layout: `qkv` is `[wq; wk; wv]` rows concatenated,
//!   `gate_up` is `[w_gate; w_up]`.
//! - [`CpuForward`]: the same step computed with moshi-core CPU
//!   reference ops over the *dequantized* weights, greedy argmax
//!   sampling. This is the ground truth the GPU step is checked
//!   against (same weights, same op order; only float reduction order
//!   inside kernels differs).
//!
//! Step semantics mirror `moshi-core`'s `TinyDuplexEngine` minus the
//! stub codec, delay aligner, and temperature sampling (greedy only —
//! GPU-side argmax is what keeps the depth chain in one submission):
//!
//! 1. Embed-sum of 17 streams in the order
//!    `[text, own codebooks 0..8, user codebooks 0..8]`
//!    (the caller applies the delay pattern when choosing tokens).
//! 2. Temporal blocks (pre-norm, RoPE, KV ring), final RMSNorm,
//!    text head, greedy text token.
//! 3. Depth walk over the codebooks: per slice, `linear_in` projection
//!    of the temporal state + previous-token embedding (text token for
//!    slice 0), depth blocks (pre-norm, **no RoPE, no final norm** —
//!    upstream depformer shape, as in the CPU engine), output head,
//!    greedy token. Depth KV is fresh per frame and carried
//!    slice-to-slice within the frame.

use moshi_core::config::{MoshiConfig, TransformerConfig};
use moshi_core::cpu::{matvec, rms_norm, transformer_block_forward, BlockWeights};
use moshi_core::kv::KvRingCache;
use moshi_core::quant::{dequantize_q4_k, dequantize_q8_0, quantize_q4_k, quantize_q8_0};
use moshi_core::sampling::{argmax, Rng};

use crate::depth::QuantKind;

/// RMSNorm epsilon, matching moshi-core's CPU block forward.
pub const RMS_EPS: f32 = 1e-8;

/// Synthetic-generation guard: refuse to materialize more than this many
/// bytes of synthetic weights (quantized matrices + f32 embeddings).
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
    /// Text input vocabulary including pad (last index).
    pub text_in_vocab: usize,
    /// Text output vocabulary (argmax range; must be `<= text_in_vocab`
    /// so the sampled token can seed depth slice 0's embedding).
    pub text_out_vocab: usize,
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
    /// embed_sum + layers * 12 + out_norm + text_head + argmax.
    /// Per layer: rms_norm, qkv, rope, kv_write, attention, attn_out,
    /// residual, rms_norm, gate_up, silu_mul, down, residual.
    pub fn temporal_dispatches(&self) -> usize {
        1 + self.temporal.num_layers * 12 + 3
    }

    /// Dispatches in the depth stage of one frame:
    /// codebooks * (linear_in + embed_add + layers * 11 + head + argmax).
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
        let per_row = match self.quant {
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

    /// Estimated GPU-resident bytes: quantized matrices + f32
    /// embeddings/norms. Excludes activations/uniforms (small) and KV
    /// (see [`Self::kv_bytes`]).
    pub fn weight_bytes(&self) -> u64 {
        let (d, dd) = (self.temporal.d_model, self.depth.d_model);
        let mut total = 0u64;
        // Temporal embedding tables: text + 2*codebooks audio, f32.
        total += (self.text_in_vocab as u64) * (d as u64) * 4;
        total += (2 * self.codebooks as u64) * (self.audio_vocab as u64) * (d as u64) * 4;
        total += self.temporal.num_layers as u64 * self.block_weight_bytes(&self.temporal);
        total += (d as u64) * 4; // out_norm
        total += self.quant_matrix_bytes(self.text_out_vocab, d);
        // Depth slices (per-codebook weight sets).
        for s in 0..self.codebooks {
            let in_vocab = if s == 0 {
                self.text_in_vocab
            } else {
                self.audio_vocab
            };
            total += (in_vocab as u64) * (dd as u64) * 4;
            total += self.quant_matrix_bytes(dd, d); // linear_in
            total += self.depth.num_layers as u64 * self.block_weight_bytes(&self.depth);
            total += self.quant_matrix_bytes(self.audio_vocab - 1, dd); // linear_out
        }
        total
    }

    /// KV ring bytes (f32 K + V): temporal per layer
    /// `heads * context * head_dim`, depth likewise at depth context.
    /// At stock Moshi shapes this is ~3.1 GB temporal — the known
    /// browser-memory problem; f16 KV is future work.
    pub fn kv_bytes(&self) -> u64 {
        let stack = |t: &TransformerConfig| {
            (t.num_layers as u64) * 2 * (t.context as u64) * (t.d_model as u64) * 4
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
    /// Previous-token embedding table `[in_vocab, depth_d]`, f32.
    /// Slice 0's in_vocab is the text vocab, later slices' the audio
    /// vocab (upstream depformer conditioning).
    pub emb: Vec<f32>,
    pub in_vocab: usize,
    pub linear_in: QuantMatrix, // [depth_d, temporal_d]
    pub blocks: Vec<BlockWeightsQ>,
    pub linear_out: QuantMatrix, // [audio_vocab - 1, depth_d]
}

/// Deterministic synthetic weights for a [`ForwardConfig`].
///
/// Generation order (fixed, seeded): temporal embedding tables
/// (text, then own codebooks, then user codebooks), temporal blocks,
/// text head, then per depth slice (emb, linear_in, blocks,
/// linear_out). Matrix entries are uniform in
/// `(-1/sqrt(cols), 1/sqrt(cols))` like the tiny CPU engine; norm
/// gammas are ones. These weights produce noise tokens — they exist to
/// exercise wiring and measure kernel throughput shape, never speech.
#[derive(Debug, Clone)]
pub struct SyntheticWeights {
    pub config: ForwardConfig,
    /// Concatenated temporal embedding tables, f32:
    /// `[text_in_vocab, d]`, then `2 * codebooks` tables
    /// `[audio_vocab, d]` (own first, then user).
    pub temporal_emb_tables: Vec<f32>,
    /// Element offset of each stream's table in `temporal_emb_tables`,
    /// in stream order `[text, own.., user..]`.
    pub temporal_emb_offsets: Vec<u32>,
    pub temporal_blocks: Vec<BlockWeightsQ>,
    pub out_norm: Vec<f32>, // [d]
    pub text_head: QuantMatrix,
    pub depth_slices: Vec<DepthSliceWeights>,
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

impl SyntheticWeights {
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

        let mut temporal_emb_tables = Vec::new();
        let mut temporal_emb_offsets = Vec::with_capacity(config.num_streams());
        let emb_scale = 1.0 / (d as f32).sqrt();
        temporal_emb_offsets.push(0);
        temporal_emb_tables.extend(synth_f32(&mut rng, config.text_in_vocab * d, emb_scale));
        for _ in 0..2 * cb {
            temporal_emb_offsets.push(temporal_emb_tables.len() as u32);
            temporal_emb_tables.extend(synth_f32(&mut rng, config.audio_vocab * d, emb_scale));
        }

        let temporal_blocks = (0..config.temporal.num_layers)
            .map(|_| synth_block(&mut rng, &config.temporal, config.quant))
            .collect();
        let text_head = synth_quant(&mut rng, config.text_out_vocab, d, config.quant);

        let depth_emb_scale = 1.0 / (dd as f32).sqrt();
        let depth_slices = (0..cb)
            .map(|s| {
                let in_vocab = if s == 0 {
                    config.text_in_vocab
                } else {
                    config.audio_vocab
                };
                DepthSliceWeights {
                    emb: synth_f32(&mut rng, in_vocab * dd, depth_emb_scale),
                    in_vocab,
                    linear_in: synth_quant(&mut rng, dd, d, config.quant),
                    blocks: (0..config.depth.num_layers)
                        .map(|_| synth_block(&mut rng, &config.depth, config.quant))
                        .collect(),
                    linear_out: synth_quant(&mut rng, config.audio_vocab - 1, dd, config.quant),
                }
            })
            .collect();

        Ok(Self {
            config,
            temporal_emb_tables,
            temporal_emb_offsets,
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
            text_token: (config.text_in_vocab - 1) as u32,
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

/// CPU reference forward over dequantized synthetic weights: the
/// correctness oracle for the GPU step. Uses moshi-core's
/// `transformer_block_forward` / `rms_norm` / `matvec` directly.
pub struct CpuForward {
    config: ForwardConfig,
    emb_tables: Vec<f32>,
    emb_offsets: Vec<u32>,
    temporal_blocks: Vec<BlockWeights>,
    out_norm: Vec<f32>,
    text_head: Vec<f32>,
    depth_slices: Vec<CpuDepthSlice>,
    temporal_kv: KvRingCache,
    position: usize,
}

impl CpuForward {
    pub fn new(weights: &SyntheticWeights) -> Self {
        let cfg = weights.config;
        Self {
            config: cfg,
            emb_tables: weights.temporal_emb_tables.clone(),
            emb_offsets: weights.temporal_emb_offsets.clone(),
            temporal_blocks: weights
                .temporal_blocks
                .iter()
                .map(|b| dequant_block(b, &cfg.temporal, cfg.quant))
                .collect(),
            out_norm: weights.out_norm.clone(),
            text_head: weights.text_head.dequantized(cfg.quant),
            depth_slices: weights
                .depth_slices
                .iter()
                .map(|s| CpuDepthSlice {
                    emb: s.emb.clone(),
                    linear_in: s.linear_in.dequantized(cfg.quant),
                    blocks: s
                        .blocks
                        .iter()
                        .map(|b| dequant_block(b, &cfg.depth, cfg.quant))
                        .collect(),
                    linear_out: s.linear_out.dequantized(cfg.quant),
                })
                .collect(),
            temporal_kv: KvRingCache::new(
                cfg.temporal.num_layers,
                cfg.temporal.context,
                cfg.temporal.d_model,
            ),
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
        self.position = 0;
    }

    /// One frame step, greedy sampling. Logits are always computed;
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
            let base = self.emb_offsets[stream] as usize + tok as usize * d;
            for (a, b) in x.iter_mut().zip(&self.emb_tables[base..base + d]) {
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
        let text_token = argmax(&text_logits);

        // 4. Depth walk: fresh KV per frame, carried slice-to-slice,
        //    no RoPE, no final norm (depformer shape).
        let mut depth_kv = KvRingCache::new(cfg.depth.num_layers, cfg.depth.context, dd);
        let mut audio_tokens = Vec::with_capacity(cfg.codebooks);
        let mut depth_logits = Vec::with_capacity(cfg.codebooks);
        let mut prev_token = text_token;
        for (s, slice) in self.depth_slices.iter().enumerate() {
            let mut h = matvec(&slice.linear_in, dd, d, &x);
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
            let tok = argmax(&logits);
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
        // Temporal KV f32: 32 layers * 2 * 3000 * 4096 * 4 B = 3.15 GB.
        let temporal_kv = 32u64 * 2 * 3000 * 4096 * 4;
        assert!(cfg.kv_bytes() > temporal_kv);
        assert!(cfg.kv_bytes() < temporal_kv + 100_000_000);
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
        assert_eq!(a.temporal_emb_offsets.len(), 17);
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
            assert_eq!(logits.len(), 512);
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
