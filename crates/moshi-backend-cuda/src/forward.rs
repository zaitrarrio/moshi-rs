//! Full temporal+depth forward step on CUDA: a pure launch-plan
//! builder (always compiled, no `cuda` feature needed) plus, behind
//! the `cuda` feature, [`CudaForward`], the cudarc executor that
//! allocates the plan's buffers, uploads weights from a
//! [`WeightByteSource`], and launches the plan on one stream.
//!
//! Semantics mirror `moshi-core::model::MoshiModel::step`
//! (docs/PARITY.md) and the wgpu forward
//! (`moshi-backend-wgpu::gpu_forward` + `full_step`):
//!
//! 1. 17-stream Q8_0 embed-sum `[text, own 0..8, user 0..8]`, plain
//!    sum, no scale. The caller/state machine applies the delay
//!    timeline (acoustic delay 2; text pad is token **3**, the start
//!    token 32000 is fed at step 0 — see [`StepState`]).
//! 2. Temporal pre-norm blocks: RMSNorm (eps 1e-8) -> fused QKV
//!    `[Q;K;V]` matvec -> RoPE over Q+K (interleaved pairs, theta
//!    10000) -> KV ring push -> decode attention -> out proj ->
//!    residual -> RMSNorm -> gate/up matvec -> `silu(gate)*up` ->
//!    down -> residual. 12 launches per layer.
//! 3. `out_norm`, text head, sampled text token. The depformer
//!    consumes the **out-normed** hidden state (`linear_in` reads
//!    `normed`), exactly as upstream / `model.rs`.
//! 4. Depth walk over the 8 codebooks: per slice `linear_in` +
//!    previous-token embedding gather-add (slice 0 embeds the sampled
//!    text token, slices 1.. the previous slice's sampled audio
//!    token, read on-GPU from `token_out`; during the first
//!    `acoustic_delay` steps slices 2.. are forced to the audio pad (slice 1 embeds slice 0 token, upstream ForcedAudioTokens)),
//!    6 pre-norm blocks (**no RoPE, no final norm**), output head
//!    over `audio_vocab - 1` (pad can never be emitted), sampled
//!    token. Depth KV is fresh per frame, carried slice-to-slice.
//!    64 launches per slice at stock depth dims.
//!
//! Launch accounting: fused plan (2026-12-15) is **836** at stock
//! f32 KV (temporal `1 + 32*10 + 3 = 324`, depth
//! `8 * (2 + 6*10 + 2) = 512`); rope+kv_write and
//! residual+ffn_norm are single kernels, attention is split-K
//! flash-decoding. Packed KV keeps separate rope/kv temporal
//! launches (868). Pre-fusion count was 948 (= wgpu base).
//!
//! Deliberate differences from the wgpu path, following
//! `moshi-core::model` where they disagree:
//!
//! - Temporal KV ring capacity is `context + 1 = 3001` positions
//!   (upstream attention window; wgpu uses 3000).
//! - KV storage follows [`CudaForwardConfig::kv_storage`]
//!   (`KvStorage::{F32, F16, Q8}`, default F32 = historical
//!   behaviour), applied to both the temporal ring and the depth
//!   KV (depth is tiny — 393,216 B f32 — but one storage mode
//!   everywhere keeps kernel selection and accounting uniform).
//!   Packed modes quantize on write (`kv_write_f16` /
//!   `kv_write_q8`) and dequantize in-kernel
//!   (`decode_attention_f16` / `decode_attention_q8`); launch
//!   counts are identical for every storage. Stock temporal ring
//!   (3001 slots) storage, which is also the KV bytes attention
//!   reads per frame at a full ring: f32 3,146,776,576 B, f16
//!   1,573,388,288 B, Q8 811,278,336 B (786,694,144 payload +
//!   24,584,192 of per-(slot, head) f32 scales — see
//!   `kernels::KV_WRITE_Q8_CU` for why CUDA Q8 scales are per-head
//!   where the moshi-core CPU oracle's are per-vector).
//! - Embeddings/heads are always Q8_0, matrices follow
//!   [`CudaForwardConfig::quant`], norms f32 — the same mixed-quant
//!   policy as wgpu. Weight upload is raw-blocks only: a Q4_K config
//!   needs Q4_K matrix tensors from the byte source (no
//!   dequantize/requantize conversion like wgpu's `GgufProvider`)
//!   — [`crate::shard_source::ShardByteSource`] over a converted
//!   shard directory is that source.
//!
//! Sampling: one `sample_topk` launch per token (temperature /
//! top-k / top-p, splitmix32 state on-GPU), identical semantics to
//! the WGSL `sample` kernel; [`sample_mirror`] is its CPU spec.
//! Greedy tokens (temperature <= 0 or effective top-k 1) are
//! launched as the plain `argmax` kernel instead, 1-for-1, so the
//! launch count never changes. Host top-k fallback: download the
//! logits and call [`host_sample_fallback`] (moshi-core
//! `sampling::sample`, xorshift RNG — same distribution, different
//! stream); that costs a host sync per token and breaks the
//! one-chain depth walk, so the executor does not use it — it exists
//! for parity debugging on hardware.
//!
//! CUDA graphs: the launch list is position-independent — every
//! per-frame scalar (temporal RoPE position, KV slot/window,
//! forced-pad warmup, pinned-prefix count) lives in the 6-word
//! `frame_scalars` device
//! buffer ([`FrameScalars`], uploaded per frame outside the graph,
//! like `input_tokens`), depth scalars are slice-static and stay
//! baked, and split-K attention geometry is pinned by ring capacity
//! (not current `seq_len`). So [`CudaForward`] captures the whole
//! 836-launch chain once (after one warmup frame) and replays it
//! per frame; token download + sync stay outside the graph.
//! `MOSHI_CUDA_GRAPHS=0` (or [`CudaForward::set_graphs_enabled`])
//! forces the plain launch loop, `MOSHI_CUDA_PROFILE=1` bypasses
//! graphs for per-kernel events, and any capture/instantiate
//! failure logs once and falls back to plain launches — graphs
//! never fail a session. Status via [`CudaForward::graph_status`].
//!
//! COMPILE-CHECKED ONLY / UNTESTED ON HARDWARE: the dev VM has no
//! GPU and no libcuda. The plan builder and its tests run anywhere;
//! `CudaForward` is type-checked with
//! `cargo check -p moshi-backend-cuda --features cuda` (cudarc
//! dynamic-loading, no toolkit) and has never executed a kernel.
//! docs/CUDA-FORWARD.md has the exact L4 verification commands.

use std::borrow::Cow;
use std::collections::BTreeMap;

use moshi_core::config::TransformerConfig;
use moshi_core::cpu::RMS_EPS;
use moshi_core::gguf::{GgufType, TensorSource};
use moshi_core::sampling::{argmax as cpu_argmax, sample as cpu_sample, Rng, SamplingParams};
use moshi_core::stream::StreamAligner;

use crate::kernels::{geometry, q4_k_row_bytes, q8_0_row_bytes, LaunchGeometry, ALL_KERNELS};

/// KV cache storage format, shared with the moshi-core CPU oracle
/// (`moshi_core::kv::KvStorage`): `F32` verbatim (default), `F16`
/// binary16 (half the KV bytes), `Q8` 8-bit symmetric with
/// per-(slot, head) f32 scales on CUDA (quarter payload + scales;
/// the CPU oracle groups per whole vector instead — see
/// `kernels::KV_WRITE_Q8_CU`).
pub use moshi_core::kv::KvStorage;

/// Parse a `MOSHI_KV_STORAGE` / `--kv` value (`f32|f16|q8`,
/// case-insensitive).
pub fn parse_kv_storage(s: &str) -> Result<KvStorage, String> {
    match s.to_ascii_lowercase().as_str() {
        "f32" => Ok(KvStorage::F32),
        "f16" => Ok(KvStorage::F16),
        "q8" => Ok(KvStorage::Q8),
        other => Err(format!("kv storage {other:?}: want f32|f16|q8")),
    }
}

/// KV ring-push kernel entry point for a storage mode.
pub const fn kv_write_kernel(storage: KvStorage) -> &'static str {
    match storage {
        KvStorage::F32 => "kv_write",
        KvStorage::F16 => "kv_write_f16",
        KvStorage::Q8 => "kv_write_q8",
    }
}

/// Q8 scale-buffer name for a KV cache buffer name
/// (`temporal_k_cache.3` -> `temporal_k_scale.3`). Cache names are
/// constructed by the planner in exactly this shape.
fn kv_scale_name(cache: &str) -> String {
    cache.replacen("_cache.", "_scale.", 1)
}

/// Decode-attention kernel entry point for a storage mode.
pub const fn attention_kernel(storage: KvStorage) -> &'static str {
    match storage {
        KvStorage::F32 => "decode_attention",
        KvStorage::F16 => "decode_attention_f16",
        KvStorage::Q8 => "decode_attention_q8",
    }
}

/// Matrix quantization. Embeddings and output heads are always
/// Q8_0 regardless (see module docs).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[allow(non_camel_case_types)] // ggml format names, as in moshi-core
pub enum QuantKind {
    Q8_0,
    Q4_K,
}

impl QuantKind {
    /// Matvec input-dim alignment the format requires.
    pub const fn alignment(self) -> usize {
        match self {
            QuantKind::Q8_0 => 32,
            QuantKind::Q4_K => 256,
        }
    }

    /// Packed bytes per weight row of `cols` weights.
    pub const fn row_bytes(self, cols: usize) -> usize {
        match self {
            QuantKind::Q8_0 => q8_0_row_bytes(cols as u32) as usize,
            QuantKind::Q4_K => q4_k_row_bytes(cols as u32) as usize,
        }
    }

    /// Matvec kernel entry point for this quant.
    pub const fn matvec_kernel(self) -> &'static str {
        match self {
            QuantKind::Q8_0 => "dequant_matvec_q8_0",
            QuantKind::Q4_K => "dequant_matvec_q4_k",
        }
    }

    /// Matvec v2 entry point for `rpw` rows per warp (1/2/4;
    /// other values map to r1 — callers pass
    /// `geometry::matvec_rpw_auto` or a forced 1/2/4).
    pub const fn matvec_kernel_v2(self, rpw: u32) -> &'static str {
        match (self, rpw) {
            (QuantKind::Q8_0, 2) => "dequant_matvec_q8_0_v2_r2",
            (QuantKind::Q8_0, 4) => "dequant_matvec_q8_0_v2_r4",
            (QuantKind::Q8_0, _) => "dequant_matvec_q8_0_v2_r1",
            (QuantKind::Q4_K, 2) => "dequant_matvec_q4_k_v2_r2",
            (QuantKind::Q4_K, 4) => "dequant_matvec_q4_k_v2_r4",
            (QuantKind::Q4_K, _) => "dequant_matvec_q4_k_v2_r1",
        }
    }
}

/// Dims + quant choice for one temporal+depth forward step.
///
/// `dim_feedforward` is the *actual* SwiGLU hidden width the kernels
/// run (gate/up rows: 11264 temporal / 2816 depth at stock shape),
/// unlike `MoshiConfig`'s convention. `context` is the KV ring
/// **capacity** in positions (stock temporal: 3001 = upstream
/// context 3000 + 1, see module docs).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CudaForwardConfig {
    pub temporal: TransformerConfig,
    pub depth: TransformerConfig,
    /// Own-voice codebooks generated per frame (depth slices).
    pub codebooks: usize,
    /// Audio vocabulary including pad (last index).
    pub audio_vocab: usize,
    /// Text input vocabulary (32001 stock: 32000 pieces + start).
    pub text_in_vocab: usize,
    /// Text output vocabulary (must be `<= text_in_vocab` so the
    /// sampled token can seed depth slice 0's embedding).
    pub text_out_vocab: usize,
    /// Text pad token id. Stock Moshi: **3** (not the last index;
    /// 32000 is the start token). A sampled value fed back on later
    /// steps, never the cold-start input.
    pub text_pad_token: u32,
    /// Acoustic delay in frames (forced-pad warmup length).
    pub acoustic_delay: usize,
    /// Matrix quant (embeddings/heads always Q8_0, norms f32).
    pub quant: QuantKind,
    /// KV cache storage for temporal + depth (default
    /// [`KvStorage::F32`], the historical behaviour; see module
    /// docs for the byte table).
    pub kv_storage: KvStorage,
}

impl CudaForwardConfig {
    /// Real Moshika/Moshiko shapes: temporal 32L d=4096 ff=11264,
    /// KV ring 3001; depth 6L d=1024 ff=2816, 8 codebooks.
    pub fn stock(quant: QuantKind) -> Self {
        Self {
            temporal: TransformerConfig {
                d_model: 4096,
                num_heads: 32,
                num_layers: 32,
                dim_feedforward: 11264,
                context: 3001,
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
            text_pad_token: 3,
            acoustic_delay: 2,
            quant,
            kv_storage: KvStorage::F32,
        }
    }

    /// Tiny synthetic config, same dims as wgpu `ForwardConfig::tiny`
    /// (temporal d=64/2L ff=128, depth d=32/2L ff=64). Q8_0 only —
    /// Q4_K needs matvec input dims that are multiples of 256.
    pub fn tiny() -> Self {
        Self {
            temporal: TransformerConfig {
                d_model: 64,
                num_heads: 4,
                num_layers: 2,
                dim_feedforward: 128,
                context: 64,
                rope_max_period: 10_000.0,
            },
            depth: TransformerConfig {
                d_model: 32,
                num_heads: 4,
                num_layers: 2,
                dim_feedforward: 64,
                context: 8,
                rope_max_period: 10_000.0,
            },
            codebooks: 8,
            audio_vocab: 256,
            text_in_vocab: 512,
            text_out_vocab: 511,
            text_pad_token: 3,
            acoustic_delay: 2,
            quant: QuantKind::Q8_0,
            kv_storage: KvStorage::F32,
        }
    }

    /// Medium synthetic config (wgpu `ForwardConfig::medium` dims):
    /// temporal/depth d=256/2L, every matvec input dim a multiple of
    /// 256 so both quants run. The L4 smoke shape.
    pub fn medium(quant: QuantKind) -> Self {
        let stack = TransformerConfig {
            d_model: 256,
            num_heads: 4,
            num_layers: 2,
            dim_feedforward: 512,
            context: 32,
            rope_max_period: 10_000.0,
        };
        Self {
            temporal: stack,
            depth: TransformerConfig {
                context: 8,
                ..stack
            },
            codebooks: 8,
            audio_vocab: 129,
            text_in_vocab: 256,
            text_out_vocab: 256,
            text_pad_token: 255,
            acoustic_delay: 2,
            quant,
            kv_storage: KvStorage::F32,
        }
    }

    /// Same config with a different KV storage mode (temporal +
    /// depth). Buffer sizes and kv_write/attention kernel
    /// selection follow; launch counts do not change.
    pub fn with_kv_storage(mut self, storage: KvStorage) -> Self {
        self.kv_storage = storage;
        self
    }

    /// Streams summed into the temporal input: text + own + user.
    pub fn num_streams(&self) -> usize {
        1 + 2 * self.codebooks
    }

    /// Audio pad token id (last vocab index).
    pub fn audio_pad(&self) -> u32 {
        (self.audio_vocab - 1) as u32
    }

    /// Text start token: the extra input-only id `text_in_vocab - 1`
    /// (32000 stock), fed at step 0, never emitted.
    pub fn text_start(&self) -> u32 {
        (self.text_in_vocab - 1) as u32
    }

    /// Launches in the temporal stage: embed gather +
    /// layers * 10 (f32 KV; 11 packed) + out_norm + text head + sample.
    pub fn temporal_launches(&self) -> usize {
        let per_layer = if self.kv_storage == KvStorage::F32 {
            10
        } else {
            11
        };
        1 + self.temporal.num_layers * per_layer + 3
    }

    /// Launches in the depth stage:
    /// codebooks * (linear_in + embed gather + layers * 10 + head + sample).
    pub fn depth_launches(&self) -> usize {
        self.codebooks * (2 + self.depth.num_layers * 10 + 2)
    }

    pub fn total_launches(&self) -> usize {
        self.temporal_launches() + self.depth_launches()
    }

    /// Structural validation. Every failure names the offending dim.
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
                return Err(format!("{name}: context (KV ring capacity) must be > 0"));
            }
            if t.rope_max_period <= 0.0 || !t.rope_max_period.is_finite() {
                return Err(format!("{name}: rope_max_period must be finite > 0"));
            }
            let align = self.quant.alignment();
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
                if !dim.is_multiple_of(32) {
                    return Err(format!(
                        "{name} {what}={dim} is not a multiple of 32, required by Q8_0 embeddings/heads"
                    ));
                }
            }
            // Kernel scalar args are i32; grid.x is u32.
            for (what, v) in [
                ("d_model", t.d_model),
                ("dim_feedforward", t.dim_feedforward),
                ("context", t.context),
                ("num_layers", t.num_layers),
            ] {
                if v > 1_000_000 {
                    return Err(format!("{name} {what}={v} exceeds sane bound 1000000"));
                }
            }
        }
        // linear_in matvec input is the temporal width.
        if !self.temporal.d_model.is_multiple_of(self.quant.alignment()) {
            return Err("temporal d_model not aligned for depth linear_in matvec".into());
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
        if self.text_pad_token as usize >= self.text_in_vocab {
            return Err(format!(
                "text_pad_token {} >= text_in_vocab {}",
                self.text_pad_token, self.text_in_vocab
            ));
        }
        Ok(())
    }
}

/// Maximum candidates the sample kernel selects (block arrays).
pub const MAX_SAMPLE_CANDIDATES: usize = 256;

/// Sampling parameters for one frame: text and depth (audio) tokens
/// usually want different temperature/top-k; one splitmix32 seed
/// drives the whole sequence (state advances once per non-greedy
/// token: text first, then depth slices in order).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FrameSampling {
    pub text: SamplingParams,
    pub depth: SamplingParams,
    /// Initial splitmix32 state; reset reseeds to this.
    pub seed: u32,
}

impl Default for FrameSampling {
    /// Greedy everywhere, seed 0.
    fn default() -> Self {
        Self {
            text: SamplingParams::greedy(),
            depth: SamplingParams::greedy(),
            seed: 0,
        }
    }
}

impl FrameSampling {
    /// Upstream server defaults: text temperature 0.8 top-k 25,
    /// audio temperature 0.8 top-k 250, top-p disabled.
    pub fn upstream() -> Self {
        Self {
            text: SamplingParams {
                temperature: 0.8,
                top_k: 25,
                top_p: 1.0,
            },
            depth: SamplingParams {
                temperature: 0.8,
                top_k: 250,
                top_p: 1.0,
            },
            seed: 0,
        }
    }

    pub fn validate(&self) -> Result<(), String> {
        for (name, p) in [("text", &self.text), ("depth", &self.depth)] {
            if !p.temperature.is_finite() || p.temperature < 0.0 {
                return Err(format!(
                    "{name} temperature {} must be finite >= 0",
                    p.temperature
                ));
            }
            if p.top_k > MAX_SAMPLE_CANDIDATES {
                return Err(format!(
                    "{name} top_k {} exceeds sample kernel cap {MAX_SAMPLE_CANDIDATES}",
                    p.top_k
                ));
            }
            if !p.top_p.is_finite() || p.top_p <= 0.0 {
                return Err(format!("{name} top_p {} must be finite > 0", p.top_p));
            }
        }
        Ok(())
    }

    pub fn is_greedy(&self) -> bool {
        self.text.temperature <= 0.0 && self.depth.temperature <= 0.0
    }
}

/// Effective candidate count the sample kernel selects for `n`
/// logits: 1 when greedy, else `top_k` (or the 256 cap when
/// disabled), capped at `n`. Host computes this into the launch so
/// the kernel loop bound is uniform.
pub fn effective_top_k(params: &SamplingParams, n: usize) -> usize {
    if params.temperature <= 0.0 || n == 0 {
        return 1;
    }
    let k = if params.top_k == 0 {
        MAX_SAMPLE_CANDIDATES
    } else {
        params.top_k
    };
    k.min(MAX_SAMPLE_CANDIDATES).min(n)
}

/// Advance splitmix32 state and return `u` in `[0, 1)` —
/// bit-identical to the `sample_topk` kernel's RNG.
pub fn rng_next_u(state: &mut u32) -> f32 {
    *state = state.wrapping_add(0x9e37_79b9);
    let mut z = *state;
    z = (z ^ (z >> 16)).wrapping_mul(0x21f0_aaad);
    z = (z ^ (z >> 15)).wrapping_mul(0x735a_2d97);
    z ^= z >> 15;
    (z >> 8) as f32 / 16_777_216.0
}

/// CPU spec of the `sample_topk` kernel (same semantics as wgpu's
/// `sample_mirror`): greedy is argmax with lowest-index ties and RNG
/// untouched; otherwise temperature-scale, select top-k, renormalize,
/// top-p prefix, splitmix32 draw. Empty logits yield 0.
#[allow(clippy::neg_cmp_op_on_partial_ord)] // negated guards also catch NaN, mirroring the kernel
pub fn sample_mirror(logits: &[f32], params: &SamplingParams, state: &mut u32) -> u32 {
    if logits.is_empty() {
        return 0;
    }
    let k = effective_top_k(params, logits.len());
    if params.temperature <= 0.0 || k <= 1 {
        return cpu_argmax(logits);
    }
    let mut scratch: Vec<f32> = logits.iter().map(|x| x / params.temperature).collect();
    let mut sel_idx: Vec<usize> = Vec::with_capacity(k);
    let mut sel_logit: Vec<f32> = Vec::with_capacity(k);
    for _ in 0..k {
        let best = cpu_argmax(&scratch) as usize;
        sel_idx.push(best);
        sel_logit.push(scratch[best]);
        scratch[best] = -1.0e30;
    }
    let max_logit = sel_logit[0];
    if !(max_logit > -1.0e29) {
        return sel_idx[0] as u32;
    }
    let sum_exp: f32 = sel_logit.iter().map(|x| (x - max_logit).exp()).sum();
    if !(sum_exp > 0.0) {
        return sel_idx[0] as u32;
    }
    let mut cum = 0.0f32;
    let mut count = k;
    for (i, &l) in sel_logit.iter().enumerate() {
        cum += (l - max_logit).exp() / sum_exp;
        if cum >= params.top_p {
            count = i + 1;
            break;
        }
    }
    let mut u = rng_next_u(state) * cum;
    for i in 0..count {
        u -= (sel_logit[i] - max_logit).exp() / sum_exp;
        if u <= 0.0 {
            return sel_idx[i] as u32;
        }
    }
    sel_idx[count - 1] as u32
}

/// Host top-k fallback (documented, not used by the executor):
/// sample downloaded logits with moshi-core's sampler. Same
/// distribution as the kernel for top-k <= 256, but the RNG is
/// xorshift64*, not splitmix32, and using it mid-frame costs a host
/// sync per token. For parity debugging on hardware.
pub fn host_sample_fallback(logits: &[f32], params: SamplingParams, rng: &mut Rng) -> u32 {
    cpu_sample(logits, params, rng)
}

/// What a device buffer holds (accounting + executor allocation).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BufferKind {
    Weights,
    Embeddings,
    Norms,
    Kv,
    Scratch,
    Logits,
    Tokens,
}

/// Element type of a device buffer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ElemKind {
    U8,
    /// IEEE binary16 elements (f16 KV caches).
    F16,
    F32,
    U32,
}

impl ElemKind {
    pub const fn byte_size(self) -> u64 {
        match self {
            ElemKind::U8 => 1,
            ElemKind::F16 => 2,
            ElemKind::F32 | ElemKind::U32 => 4,
        }
    }
}

/// One device buffer the forward allocates.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BufferSpec {
    pub name: String,
    pub kind: BufferKind,
    pub elem: ElemKind,
    pub elems: u64,
}

impl BufferSpec {
    pub fn bytes(&self) -> u64 {
        self.elems * self.elem.byte_size()
    }
}

/// Stored format of one uploaded tensor.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[allow(non_camel_case_types)] // ggml format names, as in moshi-core
pub enum TensorFormat {
    Q8_0,
    Q4_K,
    /// RMSNorm gamma, little-endian f32.
    F32,
}

impl TensorFormat {
    /// Expected packed byte length for a `[rows, cols]` tensor
    /// (norms: `rows = len, cols = 1`).
    pub fn byte_len(self, rows: usize, cols: usize) -> u64 {
        match self {
            TensorFormat::Q8_0 => rows as u64 * q8_0_row_bytes(cols as u32) as u64,
            TensorFormat::Q4_K => rows as u64 * q4_k_row_bytes(cols as u32) as u64,
            TensorFormat::F32 => (rows * cols) as u64 * 4,
        }
    }

    pub(crate) fn gguf_type(self) -> GgufType {
        match self {
            TensorFormat::Q8_0 => GgufType::Q8_0,
            TensorFormat::Q4_K => GgufType::Q4_K,
            TensorFormat::F32 => GgufType::F32,
        }
    }
}

/// One weight tensor upload: `tensor` (checkpoint name, e.g.
/// `transformer.layers.0.self_attn.in_proj_weight`) into `buffer`
/// at `byte_offset`. Most buffers hold exactly one tensor at offset
/// 0; the temporal embedding buffer concatenates the 17 stream
/// tables, so its uploads carry offsets.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UploadSpec {
    pub buffer: String,
    pub tensor: String,
    pub byte_offset: u64,
    pub bytes: u64,
    pub format: TensorFormat,
}

/// Where uploaded weight bytes come from. Called once per
/// [`UploadSpec`], in plan order, at construction; each result is
/// uploaded and dropped before the next call, so implementations
/// may materialize one tensor at a time (mmap GGUF, shard files,
/// synthetic generation). Raw blocks only: the returned bytes must
/// already be in `format` (no conversion — see module docs).
pub trait WeightByteSource {
    fn tensor_bytes(
        &mut self,
        name: &str,
        format: TensorFormat,
        expected_bytes: u64,
    ) -> Result<Cow<'_, [u8]>, String>;
}

/// In-memory tensor map (tests, synthetic weights).
impl WeightByteSource for std::collections::HashMap<String, Vec<u8>> {
    fn tensor_bytes(
        &mut self,
        name: &str,
        _format: TensorFormat,
        expected_bytes: u64,
    ) -> Result<Cow<'_, [u8]>, String> {
        let bytes = self
            .get(name)
            .ok_or_else(|| format!("tensor {name} not in map"))?;
        if bytes.len() as u64 != expected_bytes {
            return Err(format!(
                "tensor {name}: {} bytes, expected {expected_bytes}",
                bytes.len()
            ));
        }
        Ok(Cow::Borrowed(bytes))
    }
}

/// All-zero weights with unit norm gammas: exercises every launch
/// and allocation with no checkpoint (logits are all zero, greedy
/// tokens are 0). The hardware smoke source.
#[derive(Debug, Clone, Copy, Default)]
pub struct ZeroWeights;

impl WeightByteSource for ZeroWeights {
    fn tensor_bytes(
        &mut self,
        _name: &str,
        format: TensorFormat,
        expected_bytes: u64,
    ) -> Result<Cow<'_, [u8]>, String> {
        if format == TensorFormat::F32 {
            let ones: Vec<u8> = (0..expected_bytes / 4)
                .flat_map(|_| 1.0f32.to_le_bytes())
                .collect();
            Ok(Cow::Owned(ones))
        } else {
            Ok(Cow::Owned(vec![0u8; expected_bytes as usize]))
        }
    }
}

/// Adapter over a moshi-core GGUF tensor source (mmap file or byte
/// slice). The stored GGUF type must match the wanted format
/// exactly — a Q8 checkpoint into a Q4_K config errors here rather
/// than silently converting (raw-block policy, module docs).
pub struct GgufByteSource<'a, S: TensorSource> {
    src: &'a S,
}

impl<'a, S: TensorSource> GgufByteSource<'a, S> {
    pub fn new(src: &'a S) -> Self {
        Self { src }
    }
}

impl<S: TensorSource> WeightByteSource for GgufByteSource<'_, S> {
    fn tensor_bytes(
        &mut self,
        name: &str,
        format: TensorFormat,
        expected_bytes: u64,
    ) -> Result<Cow<'_, [u8]>, String> {
        let info = self
            .src
            .tensor(name)
            .ok_or_else(|| format!("tensor {name} not in GGUF"))?;
        if info.ty != format.gguf_type() {
            return Err(format!(
                "tensor {name}: GGUF type {} != wanted {format:?} (raw-block upload, no conversion)",
                info.ty
            ));
        }
        let bytes = self
            .src
            .tensor_bytes(name)
            .map_err(|e| format!("tensor {name}: {e}"))?;
        if bytes.len() as u64 != expected_bytes {
            return Err(format!(
                "tensor {name}: {} bytes, expected {expected_bytes} \
                 (config/checkpoint shape mismatch?)",
                bytes.len()
            ));
        }
        Ok(Cow::Borrowed(bytes))
    }
}

/// Which stage a launch belongs to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Stage {
    Temporal,
    Depth,
}

/// How a launch touches a buffer (plan validation / accounting).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Access {
    Read,
    Write,
    ReadWrite,
}

/// One buffer reference of a launch: element range `[offset,
/// offset + elems)` of `name`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BufferRef<'a> {
    pub name: &'a str,
    pub access: Access,
    pub offset: u64,
    pub elems: u64,
}

/// Device buffer holding the per-frame dynamic scalars.
pub const FRAME_SCALARS_BUFFER: &str = "frame_scalars";

/// Per-frame dynamic scalars, uploaded to [`FRAME_SCALARS_BUFFER`]
/// before each frame's launch chain / graph replay. Temporal
/// kernels flagged `dynamic` read these instead of their baked
/// scalar args, which is what makes one captured CUDA graph valid
/// at every position (incl. ring wrap and forced-pad warmup).
/// Layout (`to_array`, matching the `MOSHI_FS_*` defines in
/// `kernels::CUDA_COMMON`): `[position, slot, seq_len, start_pos,
/// forced_pad, pinned]`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FrameScalars {
    /// Frame position (temporal RoPE angle index).
    pub position: u32,
    /// Temporal KV ring slot this frame writes (see
    /// [`FrameScalars::for_position_pinned`] for the pinned mapping).
    pub slot: u32,
    /// Temporal attention window: `min(position + 1, capacity)`.
    /// Pinned or not, this never exceeds capacity — a pinned prefix
    /// shrinks the live window, not the attended length, so ring
    /// geometry (splits, graph, p95 budget) is unchanged.
    pub seq_len: u32,
    /// Oldest attended live position's offset: ring slot when
    /// unpinned, offset within the live region when pinned (the
    /// kernel's `moshi_ring_slot` interprets it per `pinned`).
    pub start_pos: u32,
    /// Forced-pad warmup active: depformer slices >= 2 embed the
    /// audio pad. Dialogue-step based (see `CudaForward::step`):
    /// with a style prefix the first dialogue frames are at
    /// positions `>= pinned` but still warm up.
    pub forced_pad: bool,
    /// Pinned prefix slots (style conditioning; 0 = plain ring).
    pub pinned: u32,
}

impl FrameScalars {
    /// Words in the device buffer.
    pub const COUNT: usize = 6;

    pub fn for_position(config: &CudaForwardConfig, position: usize) -> Self {
        Self::for_position_pinned(config, position, 0)
    }

    /// Scalars for `position` with `pinned` prefix slots reserved:
    /// positions `< pinned` write their own slot; live positions
    /// ring through `pinned..capacity`. Mirrors
    /// `moshi_core::kv::KvRingCache::slot_for` exactly.
    pub fn for_position_pinned(config: &CudaForwardConfig, position: usize, pinned: usize) -> Self {
        let cap = config.temporal.context;
        assert!(pinned < cap, "pinned {pinned} must leave a live slot");
        let seq_len = (position + 1).min(cap);
        let (slot, start_pos) = if pinned == 0 {
            (position % cap, (position + 1 - seq_len) % cap)
        } else if position < pinned {
            (position, 0)
        } else {
            let live_cap = cap - pinned;
            let live_n = (position - pinned + 1).min(live_cap);
            (
                pinned + (position - pinned) % live_cap,
                (position - pinned + 1 - live_n) % live_cap,
            )
        };
        Self {
            position: position as u32,
            slot: slot as u32,
            seq_len: seq_len as u32,
            start_pos: start_pos as u32,
            forced_pad: position < config.acoustic_delay,
            pinned: pinned as u32,
        }
    }

    pub fn to_array(self) -> [u32; Self::COUNT] {
        [
            self.position,
            self.slot,
            self.seq_len,
            self.start_pos,
            self.forced_pad as u32,
            self.pinned,
        ]
    }
}

/// CUDA-graph state of a [`CudaForward`] (see
/// [`CudaForward::graph_status`]); pure data so server/metrics
/// code can name it without the `cuda` feature.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct GraphStatus {
    /// Graphs allowed (`MOSHI_CUDA_GRAPHS` / setter; profile mode
    /// still bypasses per frame).
    pub enabled: bool,
    /// A graph has been captured + instantiated and is replayed.
    pub captured: bool,
    /// Capture/instantiate failed once; plain launches from then
    /// on (never retried — the failure is logged once).
    pub capture_failed: bool,
    /// Graph replays submitted (the capture frame's replay counts).
    pub launches: u64,
}

/// Parse a `MOSHI_CUDA_GRAPHS` value: default on; `0|off|false|no`
/// (case-insensitive) disables, anything else (incl. unset) enables.
pub fn parse_graphs_env(value: Option<&str>) -> bool {
    !matches!(
        value.map(|v| v.trim().to_ascii_lowercase()).as_deref(),
        Some("0" | "off" | "false" | "no")
    )
}

/// Which dequant-matvec kernels the executor launches
/// (`MOSHI_MATVEC`). The launch plan always describes v1; v2 is an
/// executor-level substitution (same args, v2 kernel + geometry),
/// exactly like `MOSHI_CUDA_ATTN=legacy` in reverse, so plan
/// tests/counts and CUDA-graph capture are unaffected (the
/// substitution is fixed for the life of the forward). v2 keeps
/// v1's lane assignment and accumulation order — output should be
/// bit-identical; see `kernels::DEQUANT_MATVEC_Q4_K_V2_CU`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum MatvecMode {
    /// Warp-per-row v1 (default; the L4-verified path).
    #[default]
    V1,
    /// v2 with per-launch rows-per-warp from
    /// `geometry::matvec_rpw_auto`.
    V2,
    /// v2 with rows-per-warp forced to 1/2/4 for every matvec
    /// (tuning A/B without a rebuild).
    V2Forced(u32),
}

impl MatvecMode {
    /// Rows per warp for one matvec of `out_dim` rows, or `None`
    /// for v1.
    pub const fn rpw(self, out_dim: u32) -> Option<u32> {
        match self {
            MatvecMode::V1 => None,
            MatvecMode::V2 => Some(geometry::matvec_rpw_auto(out_dim)),
            MatvecMode::V2Forced(rpw) => Some(rpw),
        }
    }
}

/// Parse a `MOSHI_MATVEC` value: unset/`v2` (default, L4-verified 2026-12-15: parity exact, ring step p95 49.5->38.7 ms) is v2; `v1` is the legacy fallback;
/// `v2` is v2-auto; `v2r1|v2r2|v2r4` force rows-per-warp.
/// Anything else is v2 (fail-safe to the verified path; the
/// example/server log the mode via `CudaForward::matvec_mode`).
pub fn parse_matvec_env(value: Option<&str>) -> MatvecMode {
    match value.map(|v| v.trim().to_ascii_lowercase()).as_deref() {
        Some("v2") => MatvecMode::V2,
        Some("v2r1") => MatvecMode::V2Forced(1),
        Some("v2r2") => MatvecMode::V2Forced(2),
        Some("v2r4") => MatvecMode::V2Forced(4),
        Some("v1") => MatvecMode::V1,
        _ => MatvecMode::V2,
    }
}

/// Typed kernel arguments for one launch. Buffer fields are buffer
/// names from the plan; offsets are in elements. The launch list
/// is position-independent (identical at every frame position, so
/// it can be captured into one CUDA graph): temporal launches
/// carry `dynamic: true` and their baked position/slot/window
/// scalars are ignored on device in favour of [`FrameScalars`];
/// depth launches bake slice-static scalars (`dynamic: false`).
#[derive(Debug, Clone, PartialEq)]
pub enum LaunchArgs {
    Matvec {
        weights: String,
        x: String,
        x_off: u64,
        y: String,
        y_off: u64,
        out_dim: usize,
        in_dim: usize,
        row_bytes: usize,
        quant: QuantKind,
    },
    RmsNorm {
        x: String,
        gamma: String,
        y: String,
        dim: usize,
        eps: f32,
    },
    Rope {
        x: String,
        num_heads: usize,
        head_dim: usize,
        /// Baked RoPE position (ignored when `dynamic`).
        position: usize,
        theta: f32,
        /// Read position from `frame_scalars` (temporal).
        dynamic: bool,
    },
    KvWrite {
        qkv: String,
        k_cache: String,
        v_cache: String,
        /// Q8 per-(slot, head) scale buffers (`[num_heads,
        /// capacity]` f32); `Some` iff `storage == KvStorage::Q8`.
        k_scale: Option<String>,
        v_scale: Option<String>,
        storage: KvStorage,
        dim: usize,
        num_heads: usize,
        head_dim: usize,
        capacity: usize,
        /// Baked KV slot (ignored when `dynamic`).
        slot: usize,
        k_off: usize,
        v_off: usize,
        /// Read slot from `frame_scalars` (temporal; depth bakes
        /// its slice index).
        dynamic: bool,
    },
    Attention {
        q: String,
        k_cache: String,
        v_cache: String,
        /// Q8 scale buffers, as in `KvWrite`.
        k_scale: Option<String>,
        v_scale: Option<String>,
        storage: KvStorage,
        out: String,
        /// Split-K partials scratch (f32 storage only; named but
        /// unused for packed storage).
        partials: String,
        /// Split-K factor (f32 storage; 1 for packed).
        splits: usize,
        num_heads: usize,
        head_dim: usize,
        capacity: usize,
        /// Baked window (ignored when `dynamic`).
        seq_len: usize,
        start_pos: usize,
        scale: f32,
        /// Read seq_len/start_pos from `frame_scalars` (temporal;
        /// depth bakes slice + 1 / 0).
        dynamic: bool,
    },
    SiluMul {
        gate: String,
        gate_off: u64,
        up: String,
        up_off: u64,
        out: String,
        n: usize,
    },
    ResidualAdd {
        a: String,
        b: String,
        out: String,
        n: usize,
    },
    /// Fused residual_add + RMSNorm (2026-12-15).
    ResidualRmsNorm {
        a: String,
        b: String,
        gamma: String,
        res: String,
        normed: String,
        dim: usize,
        eps: f32,
    },
    /// Fused RoPE(Q,K) + f32 KV write (temporal, 2026-12-15).
    RopeKvWrite {
        qkv: String,
        k_cache: String,
        v_cache: String,
        dim: usize,
        head_dim: usize,
        capacity: usize,
        /// Baked slot/position (ignored when `dynamic`).
        slot: usize,
        position: usize,
        theta: f32,
        /// Read slot/position from `frame_scalars` (always true
        /// for this temporal-only kernel; kept for uniformity).
        dynamic: bool,
    },
    EmbedGatherQ8 {
        tables: String,
        /// Total packed bytes of `tables` (bounds checking).
        table_bytes: u64,
        tokens: String,
        offsets: String,
        /// Projection added when `add_proj` (depformer); not read
        /// otherwise, but must name a real buffer.
        proj: String,
        out: String,
        dim: usize,
        num_streams: usize,
        row_bytes: usize,
        token_off: usize,
        add_proj: bool,
        /// `Some(audio_pad)` for depth slices 2..: embed the pad
        /// instead of the token while `frame_scalars.forced_pad`
        /// is set (acoustic-delay warmup). Position-independent —
        /// the warmup gate is the dynamic scalar, not this field.
        forced_pad_token: Option<u32>,
    },
    Sample {
        logits: String,
        logits_off: u64,
        scratch: String,
        token_out: String,
        token_off: u64,
        rng_state: String,
        n: usize,
        top_k_eff: usize,
        temperature: f32,
        top_p: f32,
    },
}

impl LaunchArgs {
    /// Kernel entry point this launch runs. Greedy `Sample`
    /// launches are substituted with `argmax` by the executor
    /// (1-for-1); the plan always names `sample_topk`.
    pub fn kernel(&self) -> &'static str {
        match self {
            LaunchArgs::Matvec { quant, .. } => quant.matvec_kernel(),
            LaunchArgs::RmsNorm { .. } => "rms_norm",
            LaunchArgs::Rope { .. } => "rope_apply",
            LaunchArgs::KvWrite { storage, .. } => kv_write_kernel(*storage),
            LaunchArgs::Attention { storage, .. } => {
                if *storage == KvStorage::F32 {
                    "decode_attention_split"
                } else {
                    attention_kernel(*storage)
                }
            }
            LaunchArgs::SiluMul { .. } => "silu_mul",
            LaunchArgs::ResidualAdd { .. } => "residual_add",
            LaunchArgs::ResidualRmsNorm { .. } => "residual_rms_norm",
            LaunchArgs::RopeKvWrite { .. } => "rope_kv_write",
            LaunchArgs::EmbedGatherQ8 { .. } => "embed_gather_q8",
            LaunchArgs::Sample { .. } => "sample_topk",
        }
    }

    /// True when this is a sample launch the executor runs as the
    /// plain `argmax` kernel (greedy).
    pub fn is_greedy_sample(&self) -> bool {
        matches!(
            self,
            LaunchArgs::Sample {
                temperature,
                top_k_eff,
                ..
            } if *temperature <= 0.0 || *top_k_eff <= 1
        )
    }

    /// Every buffer range this launch touches.
    pub fn buffer_refs(&self) -> Vec<BufferRef<'_>> {
        use Access::*;
        fn r<'a>(name: &'a str, access: Access, offset: u64, elems: u64) -> BufferRef<'a> {
            BufferRef {
                name,
                access,
                offset,
                elems,
            }
        }
        // Dynamic launches also read the frame_scalars buffer.
        fn dyn_refs<'a>(refs: &mut Vec<BufferRef<'a>>, dynamic: bool) {
            if dynamic {
                refs.push(r(
                    FRAME_SCALARS_BUFFER,
                    Access::Read,
                    0,
                    FrameScalars::COUNT as u64,
                ));
            }
        }
        match self {
            LaunchArgs::Matvec {
                weights,
                x,
                x_off,
                y,
                y_off,
                out_dim,
                in_dim,
                row_bytes,
                ..
            } => vec![
                r(weights, Read, 0, (*out_dim * *row_bytes) as u64),
                r(x, Read, *x_off, *in_dim as u64),
                r(y, Write, *y_off, *out_dim as u64),
            ],
            LaunchArgs::RmsNorm {
                x, gamma, y, dim, ..
            } => vec![
                r(x, Read, 0, *dim as u64),
                r(gamma, Read, 0, *dim as u64),
                r(y, Write, 0, *dim as u64),
            ],
            LaunchArgs::Rope {
                x,
                num_heads,
                head_dim,
                dynamic,
                ..
            } => {
                let mut refs = vec![r(x, ReadWrite, 0, (*num_heads * *head_dim) as u64)];
                dyn_refs(&mut refs, *dynamic);
                refs
            }
            LaunchArgs::KvWrite {
                qkv,
                k_cache,
                v_cache,
                k_scale,
                v_scale,
                dim,
                num_heads,
                capacity,
                dynamic,
                ..
            } => {
                // Cache element counts are storage-invariant (f32 /
                // f16 / i8 elements, `capacity * dim` of them); only
                // the byte size per element changes.
                let mut refs = vec![
                    r(qkv, Read, 0, (3 * *dim) as u64),
                    r(k_cache, Write, 0, (*capacity * *dim) as u64),
                    r(v_cache, Write, 0, (*capacity * *dim) as u64),
                ];
                for scale_buf in [k_scale, v_scale].into_iter().flatten() {
                    refs.push(r(scale_buf, Write, 0, (*num_heads * *capacity) as u64));
                }
                dyn_refs(&mut refs, *dynamic);
                refs
            }
            LaunchArgs::Attention {
                q,
                k_cache,
                v_cache,
                k_scale,
                v_scale,
                out,
                partials,
                splits,
                num_heads,
                head_dim,
                capacity,
                dynamic,
                ..
            } => {
                let d = (*num_heads * *head_dim) as u64;
                let mut refs = vec![
                    r(
                        partials,
                        ReadWrite,
                        0,
                        (*num_heads * *splits * (*head_dim + 2) + *num_heads) as u64,
                    ),
                    r(q, Read, 0, d),
                    r(k_cache, Read, 0, *capacity as u64 * d),
                    r(v_cache, Read, 0, *capacity as u64 * d),
                    r(out, Write, 0, d),
                ];
                for scale_buf in [k_scale, v_scale].into_iter().flatten() {
                    refs.push(r(scale_buf, Read, 0, (*num_heads * *capacity) as u64));
                }
                dyn_refs(&mut refs, *dynamic);
                refs
            }
            LaunchArgs::SiluMul {
                gate,
                gate_off,
                up,
                up_off,
                out,
                n,
            } => vec![
                r(gate, Read, *gate_off, *n as u64),
                r(up, Read, *up_off, *n as u64),
                r(out, Write, 0, *n as u64),
            ],
            LaunchArgs::ResidualAdd { a, b, out, n } => vec![
                r(a, Read, 0, *n as u64),
                r(b, Read, 0, *n as u64),
                r(out, Write, 0, *n as u64),
            ],
            LaunchArgs::ResidualRmsNorm {
                a,
                b,
                gamma,
                res,
                normed,
                dim,
                ..
            } => vec![
                r(a, Read, 0, *dim as u64),
                r(b, Read, 0, *dim as u64),
                r(gamma, Read, 0, *dim as u64),
                r(res, Write, 0, *dim as u64),
                r(normed, Write, 0, *dim as u64),
            ],
            LaunchArgs::RopeKvWrite {
                qkv,
                k_cache,
                v_cache,
                dim,
                capacity,
                dynamic,
                ..
            } => {
                let mut refs = vec![
                    r(qkv, ReadWrite, 0, (3 * *dim) as u64),
                    r(k_cache, Write, 0, (*capacity * *dim) as u64),
                    r(v_cache, Write, 0, (*capacity * *dim) as u64),
                ];
                dyn_refs(&mut refs, *dynamic);
                refs
            }
            LaunchArgs::EmbedGatherQ8 {
                tables,
                table_bytes,
                tokens,
                offsets,
                proj,
                out,
                dim,
                num_streams,
                token_off,
                forced_pad_token,
                ..
            } => {
                let mut refs = vec![
                    r(tables, Read, 0, *table_bytes),
                    r(tokens, Read, *token_off as u64, *num_streams as u64),
                    r(offsets, Read, 0, *num_streams as u64),
                    r(proj, Read, 0, *dim as u64),
                    r(out, Write, 0, *dim as u64),
                ];
                // Slices with a forced-pad token read the dynamic
                // forced_pad gate.
                dyn_refs(&mut refs, forced_pad_token.is_some());
                refs
            }
            LaunchArgs::Sample {
                logits,
                logits_off,
                scratch,
                token_out,
                token_off,
                rng_state,
                n,
                ..
            } => vec![
                r(logits, Read, *logits_off, *n as u64),
                r(scratch, ReadWrite, 0, *n as u64),
                r(token_out, Write, *token_off, 1),
                r(rng_state, ReadWrite, 0, 1),
            ],
        }
    }
}

/// One planned kernel launch, in frame order.
#[derive(Debug, Clone, PartialEq)]
pub struct LaunchSpec {
    /// Site label (`embed_sum`, `qkv`, `rope_qk`, `text_sample`, …),
    /// matching the wgpu site labels.
    pub label: &'static str,
    pub stage: Stage,
    /// Transformer layer within its stack, if any.
    pub layer: Option<usize>,
    /// Depth slice, if any.
    pub slice: Option<usize>,
    pub geometry: LaunchGeometry,
    pub args: LaunchArgs,
}

impl LaunchSpec {
    pub fn kernel(&self) -> &'static str {
        self.args.kernel()
    }
}

/// Complete buffer + upload + launch accounting for one frame at
/// one position. Pure data: building it needs no GPU, and the
/// executor allocates/uploads/launches exactly what it says.
#[derive(Debug, Clone)]
pub struct LaunchPlan {
    pub config: CudaForwardConfig,
    pub sampling: FrameSampling,
    /// Frame position this plan was built for. Only
    /// `frame_scalars` depends on it — `launches`/`buffers`/
    /// `uploads` are identical at every position (graph capture
    /// relies on this; a test pins it).
    pub position: usize,
    /// Dynamic scalars for `position` (uploaded per frame).
    pub frame_scalars: FrameScalars,
    pub buffers: Vec<BufferSpec>,
    pub uploads: Vec<UploadSpec>,
    pub launches: Vec<LaunchSpec>,
}

struct Planner {
    config: CudaForwardConfig,
    buffers: Vec<BufferSpec>,
    uploads: Vec<UploadSpec>,
    launches: Vec<LaunchSpec>,
    /// `MOSHI_ATTN_SPLITS` override, read once per plan build
    /// (was: env lookup per block).
    attn_splits_override: Option<usize>,
}

impl Planner {
    fn buffer(&mut self, name: &str, kind: BufferKind, elem: ElemKind, elems: u64) {
        debug_assert!(
            !self.buffers.iter().any(|b| b.name == name),
            "duplicate buffer {name}"
        );
        self.buffers.push(BufferSpec {
            name: name.to_string(),
            kind,
            elem,
            elems,
        });
    }

    fn scratch(&mut self, name: &str, elems: usize) {
        self.buffer(name, BufferKind::Scratch, ElemKind::F32, elems as u64);
    }

    /// Per-layer K/V cache buffers for one stack (`{prefix}_k_cache.{layer}`
    /// / `{prefix}_v_cache.{layer}`), sized by the config's KV
    /// storage: `context * d_model` elements of f32 / f16 / i8
    /// (element count is storage-invariant), plus for Q8 the
    /// per-(slot, head) f32 scale buffers
    /// (`{prefix}_k_scale.{layer}`, `num_heads * context` f32).
    /// All count as [`BufferKind::Kv`] for `kv_bytes()` accounting.
    fn kv_buffers(&mut self, prefix: &str, t: &TransformerConfig) {
        let elem = match self.config.kv_storage {
            KvStorage::F32 => ElemKind::F32,
            KvStorage::F16 => ElemKind::F16,
            KvStorage::Q8 => ElemKind::U8,
        };
        for layer in 0..t.num_layers {
            for kv in ["k", "v"] {
                let cache = format!("{prefix}_{kv}_cache.{layer}");
                self.buffer(&cache, BufferKind::Kv, elem, (t.context * t.d_model) as u64);
                if self.config.kv_storage == KvStorage::Q8 {
                    self.buffer(
                        &kv_scale_name(&cache),
                        BufferKind::Kv,
                        ElemKind::F32,
                        (t.num_heads * t.context) as u64,
                    );
                }
            }
        }
    }

    /// Weight buffer + upload for one tensor; buffer name is the
    /// tensor name unless `buffer` overrides it (embedding concat).
    #[allow(clippy::too_many_arguments)]
    fn tensor(
        &mut self,
        buffer: &str,
        tensor: String,
        kind: BufferKind,
        format: TensorFormat,
        rows: usize,
        cols: usize,
        byte_offset: u64,
    ) {
        let bytes = format.byte_len(rows, cols);
        if byte_offset == 0 && !self.buffers.iter().any(|b| b.name == buffer) {
            let elem = if format == TensorFormat::F32 {
                ElemKind::F32
            } else {
                ElemKind::U8
            };
            let elems = if format == TensorFormat::F32 {
                (rows * cols) as u64
            } else {
                bytes
            };
            self.buffer(buffer, kind, elem, elems);
        }
        self.uploads.push(UploadSpec {
            buffer: buffer.to_string(),
            tensor,
            byte_offset,
            bytes,
            format,
        });
    }

    fn matrix(&mut self, tensor: String, rows: usize, cols: usize, quant: QuantKind) {
        let format = match quant {
            QuantKind::Q8_0 => TensorFormat::Q8_0,
            QuantKind::Q4_K => TensorFormat::Q4_K,
        };
        let buffer = tensor.clone();
        self.tensor(&buffer, tensor, BufferKind::Weights, format, rows, cols, 0);
    }

    fn launch(
        &mut self,
        label: &'static str,
        stage: Stage,
        layer: Option<usize>,
        slice: Option<usize>,
        geometry: LaunchGeometry,
        args: LaunchArgs,
    ) {
        self.launches.push(LaunchSpec {
            label,
            stage,
            layer,
            slice,
            geometry,
            args,
        });
    }

    #[allow(clippy::too_many_arguments)]
    fn matvec(
        &mut self,
        label: &'static str,
        stage: Stage,
        layer: Option<usize>,
        slice: Option<usize>,
        weights: String,
        rows: usize,
        cols: usize,
        quant: QuantKind,
        x: &str,
        y: &str,
        y_off: u64,
    ) {
        self.launch(
            label,
            stage,
            layer,
            slice,
            geometry::matvec_launch(rows as u32),
            LaunchArgs::Matvec {
                weights,
                x: x.to_string(),
                x_off: 0,
                y: y.to_string(),
                y_off,
                out_dim: rows,
                in_dim: cols,
                row_bytes: quant.row_bytes(cols),
                quant,
            },
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn rms(
        &mut self,
        label: &'static str,
        stage: Stage,
        layer: Option<usize>,
        slice: Option<usize>,
        x: &str,
        gamma: String,
        y: &str,
        dim: usize,
    ) {
        self.launch(
            label,
            stage,
            layer,
            slice,
            geometry::rms_norm_launch(1),
            LaunchArgs::RmsNorm {
                x: x.to_string(),
                gamma,
                y: y.to_string(),
                dim,
                eps: RMS_EPS,
            },
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn residual(
        &mut self,
        label: &'static str,
        stage: Stage,
        layer: Option<usize>,
        slice: Option<usize>,
        a: &str,
        b: &str,
        out: &str,
        n: usize,
    ) {
        self.launch(
            label,
            stage,
            layer,
            slice,
            geometry::elementwise_launch(n as u32),
            LaunchArgs::ResidualAdd {
                a: a.to_string(),
                b: b.to_string(),
                out: out.to_string(),
                n,
            },
        );
    }

    /// One transformer block's weight uploads + launches (12
    /// temporal with RoPE, 11 depth without). `prefix` is the
    /// checkpoint tensor prefix (`transformer.layers.3`,
    /// `depformer.2.transformer.layers.1`); scratch names are the
    /// stage's shared set, KV buffers are per-layer.
    #[allow(clippy::too_many_arguments)]
    fn block(
        &mut self,
        prefix: &str,
        t: &TransformerConfig,
        stage: Stage,
        layer: usize,
        slice: Option<usize>,
        x: &str,
        x_tmp: &str,
        normed: &str,
        qkv: &str,
        attn: &str,
        proj: &str,
        gate_up: &str,
        hidden: &str,
        k_cache: &str,
        v_cache: &str,
        // Temporal: frame position. Depth: slice index (KV slot,
        // seq_len = slice + 1, no RoPE).
        position: usize,
    ) {
        let (d, ff) = (t.d_model, t.dim_feedforward);
        let quant = self.config.quant;
        let attn_norm = format!("{prefix}.norm1.alpha");
        let qkv_w = format!("{prefix}.self_attn.in_proj_weight");
        let wo_w = format!("{prefix}.self_attn.out_proj.weight");
        let ffn_norm = format!("{prefix}.norm2.alpha");
        let gate_up_w = format!("{prefix}.gating.linear_in.weight");
        let down_w = format!("{prefix}.gating.linear_out.weight");
        // Uploads are registered once per tensor; the executor only
        // uploads from the position-0 plan, but every plan carries
        // the full list so any plan is self-describing. Depth slices
        // share scratch/KV but own distinct weights per slice.
        if !self.uploads.iter().any(|u| u.tensor == attn_norm) {
            self.tensor(
                &attn_norm.clone(),
                attn_norm.clone(),
                BufferKind::Norms,
                TensorFormat::F32,
                d,
                1,
                0,
            );
            self.matrix(qkv_w.clone(), 3 * d, d, quant);
            self.matrix(wo_w.clone(), d, d, quant);
            self.tensor(
                &ffn_norm.clone(),
                ffn_norm.clone(),
                BufferKind::Norms,
                TensorFormat::F32,
                d,
                1,
                0,
            );
            self.matrix(gate_up_w.clone(), 2 * ff, d, quant);
            self.matrix(down_w.clone(), d, ff, quant);
        }

        let layer = Some(layer);
        self.rms("attn_norm", stage, layer, slice, x, attn_norm, normed, d);
        self.matvec(
            "qkv",
            stage,
            layer,
            slice,
            qkv_w,
            3 * d,
            d,
            quant,
            normed,
            qkv,
            0,
        );
        // Temporal scalars are dynamic (read from frame_scalars
        // on device; baked values below are the plan-position
        // values, ignored at runtime). Depth scalars are
        // slice-static and baked. Either way the launch list is
        // position-independent for temporal — except the baked
        // values themselves, so bake the position-0 values for
        // temporal to keep plans byte-identical across positions
        // (graph capture + the pinning test rely on it).
        let dynamic = stage == Stage::Temporal;
        let (slot, seq_len, start_pos) = match stage {
            Stage::Temporal => (0, 1, 0),
            Stage::Depth => (position, position + 1, 0),
        };
        let storage = self.config.kv_storage;
        let (k_scale, v_scale) = if storage == KvStorage::Q8 {
            (Some(kv_scale_name(k_cache)), Some(kv_scale_name(v_cache)))
        } else {
            (None, None)
        };
        if stage == Stage::Temporal && storage == KvStorage::F32 {
            // Fused RoPE(Q,K) + KV write (one launch).
            self.launch(
                "rope_kv_write",
                stage,
                layer,
                slice,
                geometry::elementwise_launch(d as u32),
                LaunchArgs::RopeKvWrite {
                    qkv: qkv.to_string(),
                    k_cache: k_cache.to_string(),
                    v_cache: v_cache.to_string(),
                    dim: d,
                    head_dim: t.head_dim(),
                    capacity: t.context,
                    slot,
                    position: 0, // baked; dynamic reads frame_scalars
                    theta: t.rope_max_period,
                    dynamic,
                },
            );
        } else {
            if stage == Stage::Temporal {
                self.launch(
                    "rope_qk",
                    stage,
                    layer,
                    slice,
                    geometry::rope_launch(2 * t.num_heads as u32, t.head_dim() as u32),
                    LaunchArgs::Rope {
                        x: qkv.to_string(),
                        num_heads: 2 * t.num_heads,
                        head_dim: t.head_dim(),
                        position: 0, // baked; dynamic reads frame_scalars
                        theta: t.rope_max_period,
                        dynamic,
                    },
                );
            }
            self.launch(
                "kv_write",
                stage,
                layer,
                slice,
                if storage == KvStorage::Q8 {
                    geometry::kv_write_q8_launch(t.num_heads as u32)
                } else {
                    geometry::kv_write_launch(d as u32)
                },
                LaunchArgs::KvWrite {
                    qkv: qkv.to_string(),
                    k_cache: k_cache.to_string(),
                    v_cache: v_cache.to_string(),
                    k_scale: k_scale.clone(),
                    v_scale: v_scale.clone(),
                    storage,
                    dim: d,
                    num_heads: t.num_heads,
                    head_dim: t.head_dim(),
                    capacity: t.context,
                    slot,
                    k_off: d,
                    v_off: 2 * d,
                    dynamic,
                },
            );
        }
        let splits = if storage == KvStorage::F32 {
            // Pinned by ring capacity, NOT current seq_len: grid
            // geometry is baked into a captured CUDA graph, so it
            // must not change as the ring fills. Stock temporal
            // capacity 3001 -> splits=8 (the full-ring measured
            // best); short windows just leave some splits empty
            // (kernel handles t0 >= seq_len: empty partials merge
            // to zero weight). Depth capacity 8 -> 1, as before.
            // MOSHI_ATTN_SPLITS overrides for tuning (clamped to
            // the partials scratch capacity of 32).
            self.attn_splits_override
                .unwrap_or_else(|| t.context.div_ceil(384).clamp(1, 32))
        } else {
            1
        };
        self.launch(
            "attention",
            stage,
            layer,
            slice,
            if storage == KvStorage::F32 {
                geometry::decode_attention_split_launch(t.num_heads as u32, splits as u32)
            } else {
                geometry::decode_attention_launch(t.num_heads as u32)
            },
            LaunchArgs::Attention {
                q: qkv.to_string(),
                k_cache: k_cache.to_string(),
                v_cache: v_cache.to_string(),
                k_scale,
                v_scale,
                storage,
                out: attn.to_string(),
                partials: "attn_partials".to_string(),
                splits,
                num_heads: t.num_heads,
                head_dim: t.head_dim(),
                capacity: t.context,
                seq_len,
                start_pos,
                scale: 1.0 / (t.head_dim() as f32).sqrt(),
                dynamic,
            },
        );
        self.matvec(
            "attn_out", stage, layer, slice, wo_w, d, d, quant, attn, proj, 0,
        );
        self.launch(
            "residual_ffn_norm",
            stage,
            layer,
            slice,
            geometry::rms_norm_launch(1),
            LaunchArgs::ResidualRmsNorm {
                a: x.to_string(),
                b: proj.to_string(),
                gamma: ffn_norm,
                res: x_tmp.to_string(),
                normed: normed.to_string(),
                dim: d,
                eps: RMS_EPS,
            },
        );
        self.matvec(
            "gate_up",
            stage,
            layer,
            slice,
            gate_up_w,
            2 * ff,
            d,
            quant,
            normed,
            gate_up,
            0,
        );
        self.launch(
            "silu_mul",
            stage,
            layer,
            slice,
            geometry::elementwise_launch(ff as u32),
            LaunchArgs::SiluMul {
                gate: gate_up.to_string(),
                gate_off: 0,
                up: gate_up.to_string(),
                up_off: ff as u64,
                out: hidden.to_string(),
                n: ff,
            },
        );
        self.matvec(
            "down", stage, layer, slice, down_w, d, ff, quant, hidden, proj, 0,
        );
        self.residual("residual_ffn", stage, layer, slice, x_tmp, proj, x, d);
    }
}

impl LaunchPlan {
    /// Build the full plan for one frame at `position` (0-based
    /// frame index). Only `frame_scalars` depends on `position`
    /// (RoPE position, temporal KV slot/window, forced-pad warmup
    /// while `position < acoustic_delay`); the launch list is
    /// identical at every position.
    pub fn build(
        config: CudaForwardConfig,
        sampling: FrameSampling,
        position: usize,
    ) -> Result<Self, String> {
        config.validate()?;
        sampling.validate()?;
        let (d, dd) = (config.temporal.d_model, config.depth.d_model);
        let (ff, dff) = (
            config.temporal.dim_feedforward,
            config.depth.dim_feedforward,
        );
        let cb = config.codebooks;
        let quant = config.quant;
        let mut p = Planner {
            config,
            buffers: Vec::new(),
            uploads: Vec::new(),
            launches: Vec::new(),
            attn_splits_override: std::env::var("MOSHI_ATTN_SPLITS")
                .ok()
                .and_then(|v| v.parse::<usize>().ok())
                .map(|v| v.clamp(1, 32)),
        };

        // ---- temporal embeddings: one concatenated Q8 table ----
        // Row space [text, own x cb, user x cb]; stream offsets in
        // rows. No sharding (no binding cap on CUDA).
        let emb_row_bytes = q8_0_row_bytes(d as u32) as u64;
        let mut emb_offsets: Vec<u32> = Vec::with_capacity(config.num_streams());
        let mut row_acc = 0usize;
        for stream in 0..config.num_streams() {
            emb_offsets.push(row_acc as u32);
            row_acc += if stream == 0 {
                config.text_in_vocab
            } else {
                config.audio_vocab
            };
        }
        let temporal_emb_bytes = row_acc as u64 * emb_row_bytes;
        p.buffer(
            "temporal_emb",
            BufferKind::Embeddings,
            ElemKind::U8,
            temporal_emb_bytes,
        );
        for (stream, &off_rows) in emb_offsets.iter().enumerate() {
            let (tensor, rows) = if stream == 0 {
                ("text_emb.weight".to_string(), config.text_in_vocab)
            } else {
                (format!("emb.{}.weight", stream - 1), config.audio_vocab)
            };
            p.tensor(
                "temporal_emb",
                tensor,
                BufferKind::Embeddings,
                TensorFormat::Q8_0,
                rows,
                d,
                off_rows as u64 * emb_row_bytes,
            );
        }
        p.buffer(
            "temporal_emb_offsets",
            BufferKind::Tokens,
            ElemKind::U32,
            config.num_streams() as u64,
        );
        p.buffer("zero_offsets", BufferKind::Tokens, ElemKind::U32, 1);
        p.buffer(
            "input_tokens",
            BufferKind::Tokens,
            ElemKind::U32,
            config.num_streams() as u64,
        );
        p.buffer(
            "token_out",
            BufferKind::Tokens,
            ElemKind::U32,
            (1 + cb) as u64,
        );
        p.buffer("rng_state", BufferKind::Tokens, ElemKind::U32, 1);
        p.buffer(
            FRAME_SCALARS_BUFFER,
            BufferKind::Tokens,
            ElemKind::U32,
            FrameScalars::COUNT as u64,
        );
        // Split-K attention partials: max over stacks of
        // heads * 32 splits * (head_dim + 2) + head counters.
        p.scratch(
            "attn_partials",
            [&config.temporal, &config.depth]
                .iter()
                .map(|t| t.num_heads * 32 * (t.head_dim() + 2) + t.num_heads)
                .max()
                .unwrap_or(0),
        );
        p.scratch(
            "sample_scratch",
            config.text_out_vocab.max(config.audio_vocab - 1),
        );

        // ---- scratch + KV (storage per config.kv_storage) ----
        for (label, elems) in [
            ("x", d),
            ("x_tmp", d),
            ("normed", d),
            ("qkv_out", 3 * d),
            ("attn_out", d),
            ("proj_out", d),
            ("gate_up_out", 2 * ff),
            ("hidden", ff),
        ] {
            p.scratch(label, elems);
        }
        p.kv_buffers("temporal", &config.temporal);
        for (label, elems) in [
            ("depth_proj", dd),
            ("depth_h", dd),
            ("depth_h_tmp", dd),
            ("depth_normed", dd),
            ("depth_qkv_out", 3 * dd),
            ("depth_attn_out", dd),
            ("depth_attn_proj", dd),
            ("depth_gate_up_out", 2 * dff),
            ("depth_hidden", dff),
        ] {
            p.scratch(label, elems);
        }
        p.kv_buffers("depth", &config.depth);
        p.buffer(
            "text_logits",
            BufferKind::Logits,
            ElemKind::F32,
            config.text_out_vocab as u64,
        );
        p.buffer(
            "depth_logits",
            BufferKind::Logits,
            ElemKind::F32,
            (cb * (config.audio_vocab - 1)) as u64,
        );

        // ---- temporal launches ----
        p.launch(
            "embed_sum",
            Stage::Temporal,
            None,
            None,
            geometry::embed_gather_launch(d as u32),
            LaunchArgs::EmbedGatherQ8 {
                tables: "temporal_emb".into(),
                table_bytes: temporal_emb_bytes,
                tokens: "input_tokens".into(),
                offsets: "temporal_emb_offsets".into(),
                // Not read (add_proj = false); names a real buffer.
                proj: "x".into(),
                out: "x".into(),
                dim: d,
                num_streams: config.num_streams(),
                row_bytes: emb_row_bytes as usize,
                token_off: 0,
                add_proj: false,
                forced_pad_token: None,
            },
        );
        for layer in 0..config.temporal.num_layers {
            p.block(
                &format!("transformer.layers.{layer}"),
                &config.temporal,
                Stage::Temporal,
                layer,
                None,
                "x",
                "x_tmp",
                "normed",
                "qkv_out",
                "attn_out",
                "proj_out",
                "gate_up_out",
                "hidden",
                &format!("temporal_k_cache.{layer}"),
                &format!("temporal_v_cache.{layer}"),
                position,
            );
        }
        p.tensor(
            "out_norm.alpha",
            "out_norm.alpha".into(),
            BufferKind::Norms,
            TensorFormat::F32,
            d,
            1,
            0,
        );
        // Out-normed hidden feeds both the text head and every
        // depformer slice's linear_in.
        p.rms(
            "out_norm",
            Stage::Temporal,
            None,
            None,
            "x",
            "out_norm.alpha".into(),
            "normed",
            d,
        );
        p.matrix(
            "text_linear.weight".into(),
            config.text_out_vocab,
            d,
            QuantKind::Q8_0,
        );
        p.matvec(
            "text_head",
            Stage::Temporal,
            None,
            None,
            "text_linear.weight".into(),
            config.text_out_vocab,
            d,
            QuantKind::Q8_0,
            "normed",
            "text_logits",
            0,
        );
        p.launch(
            "text_sample",
            Stage::Temporal,
            None,
            None,
            geometry::sample_launch(),
            LaunchArgs::Sample {
                logits: "text_logits".into(),
                logits_off: 0,
                scratch: "sample_scratch".into(),
                token_out: "token_out".into(),
                token_off: 0,
                rng_state: "rng_state".into(),
                n: config.text_out_vocab,
                top_k_eff: effective_top_k(&sampling.text, config.text_out_vocab),
                temperature: sampling.text.temperature,
                top_p: sampling.text.top_p,
            },
        );

        // ---- depth launches ----
        // Forced-pad warmup is gated on device by
        // frame_scalars.forced_pad; slices 2.. always carry the
        // pad token (slice 1 embeds slice 0's sampled token,
        // upstream ForcedAudioTokens).
        for s in 0..cb {
            let in_vocab = if s == 0 {
                config.text_in_vocab
            } else {
                config.audio_vocab
            };
            let linear_in = format!("depformer.{s}.linear_in.weight");
            p.matrix(linear_in.clone(), dd, d, quant);
            p.matvec(
                "linear_in",
                Stage::Depth,
                None,
                Some(s),
                linear_in,
                dd,
                d,
                quant,
                "normed",
                "depth_proj",
                0,
            );
            let emb = format!("depformer.{s}.emb.weight");
            let emb_bytes = TensorFormat::Q8_0.byte_len(in_vocab, dd);
            p.tensor(
                &emb.clone(),
                emb.clone(),
                BufferKind::Embeddings,
                TensorFormat::Q8_0,
                in_vocab,
                dd,
                0,
            );
            p.launch(
                "embed_add",
                Stage::Depth,
                None,
                Some(s),
                geometry::embed_gather_launch(dd as u32),
                LaunchArgs::EmbedGatherQ8 {
                    tables: emb,
                    table_bytes: emb_bytes,
                    tokens: "token_out".into(),
                    offsets: "zero_offsets".into(),
                    proj: "depth_proj".into(),
                    out: "depth_h".into(),
                    dim: dd,
                    num_streams: 1,
                    row_bytes: q8_0_row_bytes(dd as u32) as usize,
                    // Slice 0 reads the text token slot, slice s
                    // reads audio token s-1's slot.
                    token_off: s,
                    add_proj: true,
                    forced_pad_token: (s >= 2).then_some(config.audio_pad()),
                },
            );
            for layer in 0..config.depth.num_layers {
                p.block(
                    &format!("depformer.{s}.transformer.layers.{layer}"),
                    &config.depth,
                    Stage::Depth,
                    layer,
                    Some(s),
                    "depth_h",
                    "depth_h_tmp",
                    "depth_normed",
                    "depth_qkv_out",
                    "depth_attn_out",
                    "depth_attn_proj",
                    "depth_gate_up_out",
                    "depth_hidden",
                    &format!("depth_k_cache.{layer}"),
                    &format!("depth_v_cache.{layer}"),
                    s,
                );
            }
            let linear_out = format!("depformer.{s}.linear_out.weight");
            p.matrix(
                linear_out.clone(),
                config.audio_vocab - 1,
                dd,
                QuantKind::Q8_0,
            );
            p.matvec(
                "output_head",
                Stage::Depth,
                None,
                Some(s),
                linear_out,
                config.audio_vocab - 1,
                dd,
                QuantKind::Q8_0,
                "depth_h",
                "depth_logits",
                (s * (config.audio_vocab - 1)) as u64,
            );
            p.launch(
                "depth_sample",
                Stage::Depth,
                None,
                Some(s),
                geometry::sample_launch(),
                LaunchArgs::Sample {
                    logits: "depth_logits".into(),
                    logits_off: (s * (config.audio_vocab - 1)) as u64,
                    scratch: "sample_scratch".into(),
                    token_out: "token_out".into(),
                    token_off: (s + 1) as u64,
                    rng_state: "rng_state".into(),
                    n: config.audio_vocab - 1,
                    top_k_eff: effective_top_k(&sampling.depth, config.audio_vocab - 1),
                    temperature: sampling.depth.temperature,
                    top_p: sampling.depth.top_p,
                },
            );
        }

        let plan = Self {
            frame_scalars: FrameScalars::for_position(&config, position),
            config,
            sampling,
            position,
            buffers: p.buffers,
            uploads: p.uploads,
            launches: p.launches,
        };
        plan.validate()?;
        Ok(plan)
    }

    pub fn buffer(&self, name: &str) -> Option<&BufferSpec> {
        self.buffers.iter().find(|b| b.name == name)
    }

    pub fn temporal_launches(&self) -> usize {
        self.launches
            .iter()
            .filter(|l| l.stage == Stage::Temporal)
            .count()
    }

    pub fn depth_launches(&self) -> usize {
        self.launches
            .iter()
            .filter(|l| l.stage == Stage::Depth)
            .count()
    }

    /// Launch counts by kernel entry point.
    pub fn launches_by_kernel(&self) -> BTreeMap<&'static str, usize> {
        let mut counts = BTreeMap::new();
        for launch in &self.launches {
            *counts.entry(launch.kernel()).or_insert(0) += 1;
        }
        counts
    }

    pub fn total_bytes(&self) -> u64 {
        self.buffers.iter().map(|b| b.bytes()).sum()
    }

    pub fn bytes_by_kind(&self, kind: BufferKind) -> u64 {
        self.buffers
            .iter()
            .filter(|b| b.kind == kind)
            .map(|b| b.bytes())
            .sum()
    }

    /// Checkpoint-resident bytes: matrices + embeddings + norms.
    /// At stock Q8 this equals the GGUF tensor-data size exactly
    /// (same invariant as the wgpu upload plan).
    pub fn weight_bytes(&self) -> u64 {
        self.bytes_by_kind(BufferKind::Weights)
            + self.bytes_by_kind(BufferKind::Embeddings)
            + self.bytes_by_kind(BufferKind::Norms)
    }

    pub fn kv_bytes(&self) -> u64 {
        self.bytes_by_kind(BufferKind::Kv)
    }

    /// Stream row offsets of the temporal embedding table, in
    /// stream order `[text, own.., user..]` (uploaded once).
    pub fn temporal_emb_offsets(&self) -> Vec<u32> {
        let mut offsets = Vec::with_capacity(self.config.num_streams());
        let mut acc = 0u32;
        for stream in 0..self.config.num_streams() {
            offsets.push(acc);
            acc += if stream == 0 {
                self.config.text_in_vocab
            } else {
                self.config.audio_vocab
            } as u32;
        }
        offsets
    }

    /// Self-check: counts match the config formulas, every launch
    /// kernel exists in the registry, every buffer reference is in
    /// bounds, uploads fit their buffers and cover each tensor
    /// once, geometry is non-degenerate.
    pub fn validate(&self) -> Result<(), String> {
        if self.launches.len() != self.config.total_launches() {
            return Err(format!(
                "launch count {} != config formula {}",
                self.launches.len(),
                self.config.total_launches()
            ));
        }
        if self.temporal_launches() != self.config.temporal_launches()
            || self.depth_launches() != self.config.depth_launches()
        {
            return Err("temporal/depth launch split mismatch".into());
        }
        let mut names: Vec<&str> = self.buffers.iter().map(|b| b.name.as_str()).collect();
        names.sort_unstable();
        names.dedup();
        if names.len() != self.buffers.len() {
            return Err("duplicate buffer names".into());
        }
        for (i, launch) in self.launches.iter().enumerate() {
            if !ALL_KERNELS.iter().any(|k| k.name == launch.kernel()) {
                return Err(format!(
                    "launch {i} ({}): kernel {} not in registry",
                    launch.label,
                    launch.kernel()
                ));
            }
            if launch.geometry.grid.0 == 0 || launch.geometry.block.0 == 0 {
                return Err(format!(
                    "launch {i} ({}): degenerate geometry",
                    launch.label
                ));
            }
            for r in launch.args.buffer_refs() {
                let buf = self.buffer(r.name).ok_or_else(|| {
                    format!("launch {i} ({}): unknown buffer {}", launch.label, r.name)
                })?;
                if r.offset + r.elems > buf.elems {
                    return Err(format!(
                        "launch {i} ({}): {} range {}..{} exceeds buffer elems {}",
                        launch.label,
                        r.name,
                        r.offset,
                        r.offset + r.elems,
                        buf.elems
                    ));
                }
            }
        }
        let mut tensors: Vec<&str> = self.uploads.iter().map(|u| u.tensor.as_str()).collect();
        tensors.sort_unstable();
        tensors.dedup();
        if tensors.len() != self.uploads.len() {
            return Err("duplicate tensor uploads".into());
        }
        for up in &self.uploads {
            let buf = self
                .buffer(&up.buffer)
                .ok_or_else(|| format!("upload {}: unknown buffer {}", up.tensor, up.buffer))?;
            if up.byte_offset + up.bytes > buf.bytes() {
                return Err(format!(
                    "upload {}: {}..{} exceeds buffer {} ({} bytes)",
                    up.tensor,
                    up.byte_offset,
                    up.byte_offset + up.bytes,
                    up.buffer,
                    buf.bytes()
                ));
            }
        }
        Ok(())
    }
}

/// One frame's embedding input, delay timeline already applied by
/// [`StepState`] (or the caller): text token + own/user codebook
/// tokens to embed this frame.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FrameInput {
    pub text_token: u32,
    pub own_tokens: Vec<u32>,
    pub user_tokens: Vec<u32>,
}

impl FrameInput {
    pub fn validate(&self, config: &CudaForwardConfig) -> Result<(), String> {
        if self.own_tokens.len() != config.codebooks || self.user_tokens.len() != config.codebooks {
            return Err(format!(
                "own/user tokens len {}/{} != codebooks {}",
                self.own_tokens.len(),
                self.user_tokens.len(),
                config.codebooks
            ));
        }
        if self.text_token as usize >= config.text_in_vocab {
            return Err(format!(
                "text token {} >= text_in_vocab {}",
                self.text_token, config.text_in_vocab
            ));
        }
        for &t in self.own_tokens.iter().chain(&self.user_tokens) {
            if t as usize >= config.audio_vocab {
                return Err(format!(
                    "audio token {t} >= audio_vocab {}",
                    config.audio_vocab
                ));
            }
        }
        Ok(())
    }

    /// The 17-stream token vector in embed order
    /// `[text, own.., user..]`.
    pub fn stream_tokens(&self) -> Vec<u32> {
        let mut tokens = Vec::with_capacity(1 + self.own_tokens.len() + self.user_tokens.len());
        tokens.push(self.text_token);
        tokens.extend_from_slice(&self.own_tokens);
        tokens.extend_from_slice(&self.user_tokens);
        tokens
    }
}

/// One frame's sampled output (tokens sampled at this step, not the
/// delay-aligned emittable frame — see [`StepState::finish`]).
#[derive(Debug, Clone, PartialEq)]
pub struct FrameOutput {
    pub text_token: u32,
    pub audio_tokens: Vec<u32>,
    /// Present only when logits were requested.
    pub text_logits: Option<Vec<f32>>,
    /// Per-slice depth logits, present only when requested.
    pub depth_logits: Option<Vec<Vec<f32>>>,
    /// Kernel launches submitted for this frame.
    pub launches: usize,
    /// Frame position this output was sampled at.
    pub position: usize,
}

/// Full-step state machine (one conversation): turns
/// `step(user_tokens[codebooks])` into a [`FrameInput`] with the
/// upstream timeline — acoustic delay, text start token at step 0
/// then previously sampled text (which may be pad **3**), forced-pad
/// warmup handled by the plan while `position < acoustic_delay`.
/// Pure CPU logic, mirroring wgpu `FullStepState` / core
/// `MoshiModel::step`.
#[derive(Debug, Clone)]
pub struct StepState {
    aligner: StreamAligner,
    codebooks: usize,
    audio_vocab: usize,
    text_start: u32,
    text_pad: u32,
    prev_text_token: u32,
    step: usize,
}

impl StepState {
    pub fn new(config: &CudaForwardConfig) -> Self {
        Self {
            aligner: StreamAligner::new(
                config.codebooks,
                config.codebooks,
                config.acoustic_delay,
                config.audio_pad(),
            ),
            codebooks: config.codebooks,
            audio_vocab: config.audio_vocab,
            text_start: config.text_start(),
            text_pad: config.text_pad_token,
            prev_text_token: config.text_start(),
            step: 0,
        }
    }

    pub fn step_idx(&self) -> usize {
        self.step
    }

    pub fn reset(&mut self) {
        self.aligner.reset();
        self.prev_text_token = self.text_start;
        self.step = 0;
    }

    /// After a forced style prefix: the first dialogue step embeds
    /// the text pad (mirrors CPU `MoshiModel::step_forced`), and
    /// dialogue step counting / delay lines start fresh — only the
    /// temporal position has advanced.
    pub fn begin_dialogue_after_prefix(&mut self) {
        self.prev_text_token = self.text_pad;
    }

    /// Prime the delay timeline from the forced prefix tail so
    /// dialogue embeds prefix-tail silence/marker codes (training
    /// continuation), not audio pads. See core StreamAligner.
    pub fn aligner_tail(&self, n: usize) -> (Vec<[u32; 8]>, Vec<[u32; 8]>) {
        self.aligner.tail(n)
    }

    pub fn prime_after_prefix(&mut self, own: &[[u32; 8]], user: &[[u32; 8]]) {
        self.aligner.prime_after_prefix(own, user);
        self.step = self.aligner.step_idx();
        self.prev_text_token = self.text_pad;
    }

    /// Begin one step with this frame's user Mimi codes.
    pub fn begin(&mut self, user_tokens: &[u32]) -> Result<FrameInput, String> {
        if user_tokens.len() != self.codebooks {
            return Err(format!(
                "user_tokens len {} != codebooks {}",
                user_tokens.len(),
                self.codebooks
            ));
        }
        if let Some(&t) = user_tokens
            .iter()
            .find(|&&t| t as usize >= self.audio_vocab)
        {
            return Err(format!(
                "user token {t} >= audio_vocab {}",
                self.audio_vocab
            ));
        }
        let codes = self.aligner.begin_step(user_tokens);
        Ok(FrameInput {
            text_token: self.prev_text_token,
            own_tokens: codes[..self.codebooks].to_vec(),
            user_tokens: codes[self.codebooks..].to_vec(),
        })
    }

    /// Record the sampled output; returns the delay-aligned
    /// emittable audio frame when one completes (`None` during the
    /// first `acoustic_delay` steps).
    pub fn finish(&mut self, out: &FrameOutput) -> Option<Vec<u32>> {
        let aligned = self.aligner.finish_step(&out.audio_tokens);
        self.prev_text_token = out.text_token;
        self.step += 1;
        aligned
    }
}

// ---------------------------------------------------------------------------
// cudarc executor (feature `cuda`)
// ---------------------------------------------------------------------------

#[cfg(feature = "cuda")]
mod executor {
    use std::collections::HashMap;
    use std::sync::Arc;

    use cudarc::driver::{
        CudaGraph, CudaSlice, CudaStream, DevicePtr, LaunchConfig, PushKernelArg,
    };

    use super::*;
    use crate::device::CudaBackend;
    use crate::{CudaError, Result};

    enum DevBuf {
        Bytes(CudaSlice<u8>),
        /// f16 KV caches (binary16 elements).
        U16(CudaSlice<u16>),
        F32(CudaSlice<f32>),
        U32(CudaSlice<u32>),
    }

    impl DevBuf {
        fn elem_size(&self) -> u64 {
            match self {
                DevBuf::Bytes(_) => 1,
                DevBuf::U16(_) => 2,
                DevBuf::F32(_) | DevBuf::U32(_) => 4,
            }
        }
    }

    /// One kernel argument value, alive until the launch is
    /// submitted. Pointers are raw device addresses (cached buffer
    /// base + element offset): all buffers are owned by
    /// [`CudaForward`] for its whole lifetime and never
    /// reallocated, every launch runs on its single dedicated
    /// stream (stream order is the synchronization), and the plan
    /// validator has bounds-checked every reference — so passing
    /// addresses instead of cudarc views is sound here, keeps the
    /// executor plan-driven, and (unlike `device_ptr` guards, which
    /// record events on drop) is safe inside CUDA-graph capture.
    enum KernelArg {
        Ptr(u64),
        I32(i32),
        F32(f32),
    }

    /// CUDA forward engine: weights resident on device, one launch
    /// chain per frame on a single stream, one token readback (plus
    /// optional logits) per frame.
    ///
    /// COMPILE-CHECKED ONLY / UNTESTED ON HARDWARE (module docs).
    /// After any driver error mid-frame the KV/token state is
    /// unspecified; call [`CudaForward::reset`] before stepping
    /// again.
    /// `CudaGraph` is not `Send` (raw CUgraph pointers), but graph
    /// objects only require externally serialized access (cudarc
    /// docs): every use here is under `&mut CudaForward`, and the
    /// server additionally holds the engine behind a Mutex, so
    /// moving the handle between threads is sound.
    struct GraphHandle(CudaGraph);
    // SAFETY: see above — access is serialized by &mut/Mutex.
    unsafe impl Send for GraphHandle {}

    pub struct CudaForward {
        // Field order is drop order: the graph (which references
        // buffer addresses + module functions) dies first, then
        // buffers, then the stream/backend that own the context.
        /// Captured frame graph, once captured (see module docs).
        graph: Option<GraphHandle>,
        buffers: HashMap<String, DevBuf>,
        /// Cached device base address + element size per buffer.
        ptrs: HashMap<String, (u64, u64)>,
        /// Dedicated non-blocking stream for ALL forward work
        /// (alloc/upload/launch/graph/download). Not the legacy
        /// default stream: that stream cannot be captured, and
        /// cudarc's event tracking is disabled for this context
        /// (single-stream ordering is the synchronization; event
        /// records inside capture would pollute/invalidate it).
        stream: Arc<CudaStream>,
        backend: CudaBackend,
        config: CudaForwardConfig,
        sampling: FrameSampling,
        /// Position-0 plan. Its launch list is position-
        /// independent and reused for every frame (plain or
        /// captured); per-frame scalars go through
        /// `frame_scalars`.
        plan: LaunchPlan,
        state: StepState,
        position: usize,
        /// Pinned style-prefix slots (0 = plain ring). Set only at
        /// position 0, cleared on reset; carried in frame_scalars,
        /// so the captured graph serves pinned and unpinned
        /// sessions alike.
        pinned: usize,
        /// Dialogue-step forced-pad override for the next
        /// `step_frame` (set by `step`, consumed there).
        forced_pad_override: Option<bool>,
        /// Delayed switch repin: (at_position, injected_start_pos).
        pending_repin: Option<(usize, usize)>,
        /// MOSHI_CUDA_ATTN=legacy: A/B the pre-split attention.
        legacy_attn: bool,
        /// MOSHI_MATVEC: v2 (default) or v1 matvec substitution.
        matvec_mode: MatvecMode,
        /// MOSHI_CUDA_PROFILE=1: per-kernel event timing to stderr
        /// (bypasses graphs: events are invalid inside capture).
        profile: bool,
        /// MOSHI_CUDA_GRAPHS (default on) / set_graphs_enabled.
        graphs_enabled: bool,
        /// Capture/instantiate failed once: plain launches forever.
        graph_capture_failed: bool,
        graph_launches: u64,
        /// Completed frames; capture waits for one warmup frame so
        /// every kernel is loaded/JIT-compiled before capture.
        frames_completed: u64,
    }

    impl CudaForward {
        /// Open device `ordinal`, allocate every plan buffer, and
        /// upload weights from `source` (each tensor fetched,
        /// length-checked, uploaded, dropped — a mmap GGUF source
        /// never materializes a second copy).
        pub fn new(
            ordinal: usize,
            config: CudaForwardConfig,
            sampling: FrameSampling,
            source: &mut dyn WeightByteSource,
        ) -> Result<Self> {
            let plan = LaunchPlan::build(config, sampling, 0).map_err(CudaError::Invalid)?;
            let backend = CudaBackend::new(ordinal)?;
            // SAFETY: this context's slices are only ever used on
            // the one dedicated stream created below, in stream
            // order, and freed after the graph (field drop order)
            // with no work in flight (step_frame synchronizes) —
            // cudarc's cross-stream event tracking would only add
            // event records, which are invalid/polluting inside
            // graph capture.
            unsafe { backend.context.disable_event_tracking() };
            let stream = backend
                .context
                .new_stream()
                .map_err(|e| drv("create forward stream", e))?;
            let mut buffers: HashMap<String, DevBuf> = HashMap::with_capacity(plan.buffers.len());
            for spec in &plan.buffers {
                let elems = usize::try_from(spec.elems).map_err(|_| {
                    CudaError::Invalid(format!(
                        "buffer {} too large: {} elems",
                        spec.name, spec.elems
                    ))
                })?;
                let buf = match spec.elem {
                    ElemKind::U8 => DevBuf::Bytes(
                        stream
                            .alloc_zeros::<u8>(elems)
                            .map_err(|e| drv(&format!("alloc {}", spec.name), e))?,
                    ),
                    ElemKind::F16 => DevBuf::U16(
                        stream
                            .alloc_zeros::<u16>(elems)
                            .map_err(|e| drv(&format!("alloc {}", spec.name), e))?,
                    ),
                    ElemKind::F32 => DevBuf::F32(
                        stream
                            .alloc_zeros::<f32>(elems)
                            .map_err(|e| drv(&format!("alloc {}", spec.name), e))?,
                    ),
                    ElemKind::U32 => DevBuf::U32(
                        stream
                            .alloc_zeros::<u32>(elems)
                            .map_err(|e| drv(&format!("alloc {}", spec.name), e))?,
                    ),
                };
                buffers.insert(spec.name.clone(), buf);
            }
            // Weight uploads, in plan order.
            for up in &plan.uploads {
                let bytes = source
                    .tensor_bytes(&up.tensor, up.format, up.bytes)
                    .map_err(CudaError::Weights)?;
                if bytes.len() as u64 != up.bytes {
                    return Err(CudaError::Weights(format!(
                        "tensor {}: source returned {} bytes, expected {}",
                        up.tensor,
                        bytes.len(),
                        up.bytes
                    )));
                }
                let buf = buffers
                    .get_mut(&up.buffer)
                    .ok_or_else(|| CudaError::Invalid(format!("unknown buffer {}", up.buffer)))?;
                match (up.format, buf) {
                    (TensorFormat::F32, DevBuf::F32(slice)) => {
                        let values: Vec<f32> = bytes
                            .as_chunks::<4>()
                            .0
                            .iter()
                            .map(|c| f32::from_le_bytes(*c))
                            .collect();
                        let start = (up.byte_offset / 4) as usize;
                        let mut view = slice.slice_mut(start..start + values.len());
                        stream
                            .memcpy_htod(&values, &mut view)
                            .map_err(|e| drv(&format!("upload {}", up.tensor), e))?;
                    }
                    (_, DevBuf::Bytes(slice)) => {
                        let start = up.byte_offset as usize;
                        let mut view = slice.slice_mut(start..start + bytes.len());
                        stream
                            .memcpy_htod(bytes.as_ref(), &mut view)
                            .map_err(|e| drv(&format!("upload {}", up.tensor), e))?;
                    }
                    _ => {
                        return Err(CudaError::Invalid(format!(
                            "upload {}: format/buffer element mismatch",
                            up.tensor
                        )));
                    }
                }
            }
            // Static token-side buffers: embedding stream offsets,
            // zero offsets (depth gather), RNG seed.
            let offsets = plan.temporal_emb_offsets();
            upload_u32(&stream, &mut buffers, "temporal_emb_offsets", &offsets)?;
            upload_u32(&stream, &mut buffers, "zero_offsets", &[0])?;
            upload_u32(&stream, &mut buffers, "rng_state", &[sampling.seed])?;
            // Cache raw device addresses for launch marshaling
            // (buffers never move/reallocate after this).
            let mut ptrs: HashMap<String, (u64, u64)> = HashMap::with_capacity(buffers.len());
            for (name, buf) in &buffers {
                let (addr, _guard) = match buf {
                    DevBuf::Bytes(slice) => slice.device_ptr(&stream),
                    DevBuf::U16(slice) => slice.device_ptr(&stream),
                    DevBuf::F32(slice) => slice.device_ptr(&stream),
                    DevBuf::U32(slice) => slice.device_ptr(&stream),
                };
                ptrs.insert(name.clone(), (addr, buf.elem_size()));
            }
            stream
                .synchronize()
                .map_err(|e| drv("synchronize after upload", e))?;
            Ok(Self {
                graph: None,
                buffers,
                ptrs,
                stream,
                backend,
                config,
                sampling,
                plan,
                state: StepState::new(&config),
                position: 0,
                pinned: 0,
                forced_pad_override: None,
                pending_repin: None,
                legacy_attn: std::env::var("MOSHI_CUDA_ATTN")
                    .map(|v| v == "legacy")
                    .unwrap_or(false),
                matvec_mode: parse_matvec_env(std::env::var("MOSHI_MATVEC").ok().as_deref()),
                profile: std::env::var("MOSHI_CUDA_PROFILE")
                    .map(|v| v == "1")
                    .unwrap_or(false),
                graphs_enabled: parse_graphs_env(
                    std::env::var("MOSHI_CUDA_GRAPHS").ok().as_deref(),
                ),
                graph_capture_failed: false,
                graph_launches: 0,
                frames_completed: 0,
            })
        }

        pub fn config(&self) -> &CudaForwardConfig {
            &self.config
        }

        pub fn sampling(&self) -> FrameSampling {
            self.sampling
        }

        /// Position-0 plan (buffer/upload accounting; the launch
        /// list itself is position-independent).
        pub fn plan(&self) -> &LaunchPlan {
            &self.plan
        }

        pub fn position(&self) -> usize {
            self.position
        }

        /// CUDA-graph state for server/metrics/docs.
        pub fn graph_status(&self) -> GraphStatus {
            GraphStatus {
                enabled: self.graphs_enabled,
                captured: self.graph.is_some(),
                capture_failed: self.graph_capture_failed,
                launches: self.graph_launches,
            }
        }

        /// Enable/disable CUDA-graph replay (overrides
        /// `MOSHI_CUDA_GRAPHS`; intended before the first step, e.g.
        /// the example's `--graphs` A/B flag). Disabling keeps any
        /// captured graph for re-enable; a previous capture
        /// failure is not retried.
        pub fn set_graphs_enabled(&mut self, enabled: bool) {
            self.graphs_enabled = enabled;
        }

        /// Active matvec mode (`MOSHI_MATVEC` at construction).
        pub fn matvec_mode(&self) -> MatvecMode {
            self.matvec_mode
        }

        /// Override the matvec mode (intended before the first
        /// step; a captured graph keeps the kernels it captured,
        /// so changing this after capture only affects plain /
        /// profile launches until reset of the graph — there is
        /// none, so set it before stepping).
        pub fn set_matvec_mode(&mut self, mode: MatvecMode) {
            self.matvec_mode = mode;
        }

        /// Reset conversation state: position 0, delay timeline and
        /// text feedback cleared, RNG reseeded. KV buffers are not
        /// zeroed — temporal attention is gated by `seq_len` and
        /// depth KV is overwritten slice-by-slice each frame, so
        /// stale slots are never read. A captured graph stays
        /// valid: buffer addresses are unchanged and every
        /// per-frame input (`input_tokens`, `frame_scalars`, RNG
        /// reseed) is uploaded outside the graph.
        pub fn reset(&mut self) -> Result<()> {
            self.state.reset();
            self.position = 0;
            self.pinned = 0;
            self.forced_pad_override = None;
            self.pending_repin = None;
            upload_u32(
                &self.stream,
                &mut self.buffers,
                "rng_state",
                &[self.sampling.seed],
            )?;
            self.stream
                .synchronize()
                .map_err(|e| drv("synchronize after reset", e))
        }

        /// One full step from this frame's user Mimi codes, with
        /// the delay timeline applied. Returns the sampled output
        /// and the delay-aligned emittable frame when one completes.
        pub fn step(
            &mut self,
            user_tokens: &[u32],
            want_logits: bool,
        ) -> Result<(FrameOutput, Option<Vec<u32>>)> {
            if let Some((at, start_pos)) = self.pending_repin {
                if self.position >= at {
                    self.repin_from(start_pos)?;
                    self.pending_repin = None;
                }
            }
            let input = self.state.begin(user_tokens).map_err(CudaError::Invalid)?;
            // Forced-pad warmup counts dialogue steps, not temporal
            // positions: after a style prefix the position is
            // already >= pinned, but the depformer warmup still
            // applies to the first dialogue frames.
            self.forced_pad_override = Some(self.state.step_idx() < self.config.acoustic_delay);
            let out = self.step_frame(&input, want_logits);
            self.forced_pad_override = None;
            let out = out?;
            let aligned = self.state.finish(&out);
            Ok((out, aligned))
        }

        /// Reserve `n` pinned prefix slots (style conditioning).
        /// Only at position 0 (after `reset`, before the prefix
        /// frames): changing the slot mapping mid-session would
        /// reinterpret live KV.
        pub fn set_pinned_prefix(&mut self, n: usize) -> Result<()> {
            if self.position != 0 {
                return Err(CudaError::Invalid(format!(
                    "set_pinned_prefix at position {} (want 0)",
                    self.position
                )));
            }
            if n >= self.config.temporal.context {
                return Err(CudaError::Invalid(format!(
                    "pinned {n} must leave a live slot in ring {}",
                    self.config.temporal.context
                )));
            }
            self.pinned = n;
            Ok(())
        }

        pub fn pinned_prefix(&self) -> usize {
            self.pinned
        }

        /// One forced prefix frame (style conditioning): full frame
        /// launch/graph replay with the exact 17-stream input,
        /// sampled output discarded. Temporal KV is written exactly
        /// as a dialogue frame's; dialogue state (aligner, step
        /// count) does not advance, and the next dialogue step
        /// embeds the text pad. Cost is a full frame step per
        /// prefix frame — there is no temporal-only/batched prefill
        /// plan yet, so a ~116-frame prefix is ~116 frame times of
        /// session-start (or switch) stall.
        pub fn step_forced(&mut self, input: &FrameInput) -> Result<usize> {
            let out = self.step_frame(input, false)?;
            self.state.begin_dialogue_after_prefix();
            Ok(out.position)
        }

        /// Prime dialogue delay state from the forced prefix tail
        /// (initial prefill only; a switch keeps live state).
        pub fn prime_after_prefix(&mut self, own: &[[u32; 8]], user: &[[u32; 8]]) {
            self.state.prime_after_prefix(own, user);
        }

        pub fn aligner_tail(&self, n: usize) -> (Vec<[u32; 8]>, Vec<[u32; 8]>) {
            self.state.aligner_tail(n)
        }

        /// Schedule the switch repin for just before the injected
        /// prefix would evict from the live ring. Immediate repin
        /// duplicates the prefix in attention (pinned + live) and
        /// degenerates/silences the session.
        pub fn schedule_repin(&mut self, at_position: usize, injected_start_pos: usize) {
            self.pending_repin = Some((at_position, injected_start_pos));
        }

        /// Mid-session switch repin: copy the last `pinned` live
        /// frames' temporal K/V (every layer, plus Q8 scales) over
        /// the pinned slots via the `kv_repin` kernel, so the newly
        /// injected prefix is what survives ring wrap. Runs outside
        /// the captured graph (switch-time only), stream-ordered
        /// after the injection frames, synchronized before return.
        pub fn repin_prefix(&mut self) -> Result<()> {
            let pinned = self.pinned;
            if pinned == 0 {
                return Err(CudaError::Invalid(
                    "repin_prefix with no pinned prefix".into(),
                ));
            }
            if self.position < 2 * pinned {
                return Err(CudaError::Invalid(format!(
                    "repin_prefix at position {} < pinned+injected {}",
                    self.position,
                    2 * pinned
                )));
            }
            let src_start = (self.position - 2 * pinned)
                % (self.config.temporal.context - pinned);
            self.repin_from_src(src_start)
        }

        /// Repin from injected frames starting at temporal
        /// position `start_pos` (delayed repin at eviction).
        pub fn repin_from(&mut self, start_pos: usize) -> Result<()> {
            let pinned = self.pinned;
            if pinned == 0 {
                return Err(CudaError::Invalid(
                    "repin_from with no pinned prefix".into(),
                ));
            }
            let live_cap = self.config.temporal.context - pinned;
            let src_start = (start_pos - pinned) % live_cap;
            self.repin_from_src(src_start)
        }

        fn repin_from_src(&mut self, src_start: usize) -> Result<()> {
            let pinned = self.pinned;
            let cap = self.config.temporal.context;
            let heads = self.config.temporal.num_heads;
            let head_dim = self.config.temporal.head_dim();
            let elem_bytes = match self.config.kv_storage {
                KvStorage::F32 => 4,
                KvStorage::F16 => 2,
                KvStorage::Q8 => 1,
            };
            let func = self
                .backend
                .function("kv_repin")
                .ok_or_else(|| CudaError::Driver("kernel kv_repin not loaded".into()))?;
            let mut targets: Vec<(String, usize, usize)> = Vec::new();
            for layer in 0..self.config.temporal.num_layers {
                for kv in ["k", "v"] {
                    let cache = format!("temporal_{kv}_cache.{layer}");
                    targets.push((cache.clone(), head_dim, elem_bytes));
                    if self.config.kv_storage == KvStorage::Q8 {
                        targets.push((kv_scale_name(&cache), 1, 4));
                    }
                }
            }
            for (name, hd, eb) in &targets {
                let ptr = self.buffer_ptr(name, 0)?;
                let total = heads * pinned * hd * eb;
                let blocks = total.div_ceil(256).clamp(1, 1024) as u32;
                let cfg = LaunchConfig {
                    grid_dim: (blocks, 1, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                };
                let args: Vec<KernelArg> = vec![
                    KernelArg::Ptr(ptr),
                    KernelArg::I32(heads as i32),
                    KernelArg::I32(cap as i32),
                    KernelArg::I32(*hd as i32),
                    KernelArg::I32(pinned as i32),
                    KernelArg::I32(src_start as i32),
                    KernelArg::I32(*eb as i32),
                ];
                let mut builder = self.stream.launch_builder(func);
                for arg in &args {
                    match arg {
                        KernelArg::Ptr(v) => {
                            builder.arg(v);
                        }
                        KernelArg::I32(v) => {
                            builder.arg(v);
                        }
                        KernelArg::F32(v) => {
                            builder.arg(v);
                        }
                    }
                }
                // SAFETY: arg order/types match kv_repin in
                // kernels.rs; pointer is into a buffer owned by
                // self; single stream ordering; args outlive launch.
                unsafe {
                    builder.launch(cfg).map_err(|e| drv("launch kv_repin", e))?;
                }
            }
            self.stream
                .synchronize()
                .map_err(|e| drv("synchronize after repin", e))
        }

        /// One frame from a pre-aligned [`FrameInput`] (the caller
        /// owns the timeline; `position` still advances and drives
        /// RoPE/KV/forced-pad).
        pub fn step_frame(&mut self, input: &FrameInput, want_logits: bool) -> Result<FrameOutput> {
            input.validate(&self.config).map_err(CudaError::Invalid)?;
            // Per-frame inputs upload OUTSIDE the graph, on the
            // same stream, so stream order makes them visible to
            // the launch chain / graph replay that follows.
            upload_u32(
                &self.stream,
                &mut self.buffers,
                "input_tokens",
                &input.stream_tokens(),
            )?;
            let mut scalars =
                FrameScalars::for_position_pinned(&self.config, self.position, self.pinned);
            if let Some(forced) = self.forced_pad_override {
                scalars.forced_pad = forced;
            }
            upload_u32(
                &self.stream,
                &mut self.buffers,
                FRAME_SCALARS_BUFFER,
                &scalars.to_array(),
            )?;
            let mut prof: Vec<(
                &'static str,
                cudarc::driver::CudaEvent,
                cudarc::driver::CudaEvent,
            )> = Vec::new();
            if self.profile {
                // Events are invalid inside capture: profile mode
                // always runs the plain launch loop.
                for launch in &self.plan.launches {
                    let ev = |s: &Self| {
                        s.stream
                            .record_event(None)
                            .map_err(|e| drv("profile event", e))
                    };
                    let start = ev(self)?;
                    self.launch(launch)?;
                    let end = ev(self)?;
                    prof.push((launch.kernel(), start, end));
                }
            } else if self.graphs_enabled && self.graph.is_some() {
                self.launch_graph()?;
            } else if self.graphs_enabled
                && !self.graph_capture_failed
                && self.frames_completed >= 1
            {
                // Capture after one warmup frame (kernels loaded).
                // Capture does not execute: the replay right after
                // is what runs this frame, exactly once.
                match self.capture_graph() {
                    Ok(graph) => {
                        self.graph = Some(graph);
                        self.launch_graph()?;
                    }
                    Err(e) => {
                        // Never fail a session for graphs: log
                        // once, plain launches from here on. The
                        // captured launches never executed, so
                        // running them now is not a double-apply.
                        eprintln!(
                            "moshi-backend-cuda: CUDA graph capture failed ({e}); \
                             falling back to plain launches (MOSHI_CUDA_GRAPHS=0 silences)"
                        );
                        self.graph_capture_failed = true;
                        self.launch_all()?;
                    }
                }
            } else {
                self.launch_all()?;
            }
            let tokens = self.download_u32("token_out")?;
            let (text_logits, depth_logits) = if want_logits {
                let text = self.download_f32("text_logits")?;
                let flat = self.download_f32("depth_logits")?;
                let per = self.config.audio_vocab - 1;
                let depth = flat.chunks_exact(per).map(|c| c.to_vec()).collect();
                (Some(text), Some(depth))
            } else {
                (None, None)
            };
            self.stream
                .synchronize()
                .map_err(|e| drv("synchronize after frame", e))?;
            if self.profile {
                let mut totals: std::collections::BTreeMap<&str, (f32, usize)> = Default::default();
                for (kernel, start, end) in &prof {
                    if let Ok(ms) = start.elapsed_ms(end) {
                        let e = totals.entry(kernel).or_default();
                        e.0 += ms;
                        e.1 += 1;
                    }
                }
                let mut rows: Vec<_> = totals.into_iter().collect();
                rows.sort_by(|a, b| b.1 .0.partial_cmp(&a.1 .0).unwrap());
                eprintln!("profile pos={} launches={}", self.position, prof.len());
                for (kernel, (ms, n)) in rows {
                    eprintln!("profile {kernel} total_ms={ms:.3} n={n}");
                }
            }
            let out = FrameOutput {
                text_token: tokens[0],
                audio_tokens: tokens[1..].to_vec(),
                text_logits,
                depth_logits,
                launches: self.plan.launches.len(),
                position: self.position,
            };
            self.position += 1;
            self.frames_completed += 1;
            Ok(out)
        }

        /// Plain launch loop (warmup frame, profile, fallback).
        fn launch_all(&self) -> Result<()> {
            for launch in &self.plan.launches {
                self.launch(launch)?;
            }
            Ok(())
        }

        /// Replay the captured graph for this frame. A launch
        /// error here is a hard driver error (execution state
        /// unknown — re-running plainly could double-apply KV/RNG
        /// state), unlike capture errors which fall back.
        fn launch_graph(&mut self) -> Result<()> {
            let graph = self.graph.as_ref().expect("launch_graph with graph");
            graph.0.launch().map_err(|e| drv("graph launch", e))?;
            self.graph_launches += 1;
            Ok(())
        }

        /// Capture the plan's launch chain into an instantiated
        /// graph. Nothing executes during capture. On any error
        /// the stream is taken back out of capture mode (the
        /// `end_capture` call below runs unconditionally) and the
        /// caller falls back to plain launches for this frame.
        fn capture_graph(&self) -> std::result::Result<GraphHandle, String> {
            use cudarc::driver::sys::{CUgraphInstantiate_flags, CUstreamCaptureMode};
            // Thread-local: only this thread's launches are
            // captured; other threads' CUDA work (none expected —
            // decode owns this stream) is neither captured nor
            // blocked.
            self.stream
                .begin_capture(CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)
                .map_err(|e| format!("begin_capture: {e:?}"))?;
            let mut launched = Ok(());
            for launch in &self.plan.launches {
                if let Err(e) = self.launch(launch) {
                    launched = Err(e.to_string());
                    break;
                }
            }
            // cudarc 0.17.8's CUgraphInstantiate_flags has no zero
            // variant; flags=0 is the documented driver default
            // (the enum is repr(u32) and only read as u32 by the
            // FFI call).
            let flags: CUgraphInstantiate_flags =
                unsafe { std::mem::transmute::<u32, CUgraphInstantiate_flags>(0) };
            let ended = self.stream.end_capture(flags);
            match (launched, ended) {
                (Ok(()), Ok(Some(graph))) => Ok(GraphHandle(graph)),
                (Ok(()), Ok(None)) => Err("capture produced no graph".to_string()),
                (Ok(()), Err(e)) => Err(format!("end_capture/instantiate: {e:?}")),
                (Err(e), _) => Err(format!("launch during capture: {e}")),
            }
        }

        fn download_u32(&self, name: &str) -> Result<Vec<u32>> {
            match self.buffers.get(name) {
                Some(DevBuf::U32(slice)) => self
                    .stream
                    .memcpy_dtov(slice)
                    .map_err(|e| drv(&format!("download {name}"), e)),
                _ => Err(CudaError::Invalid(format!("buffer {name} is not u32"))),
            }
        }

        fn download_f32(&self, name: &str) -> Result<Vec<f32>> {
            match self.buffers.get(name) {
                Some(DevBuf::F32(slice)) => self
                    .stream
                    .memcpy_dtov(slice)
                    .map_err(|e| drv(&format!("download {name}"), e)),
                _ => Err(CudaError::Invalid(format!("buffer {name} is not f32"))),
            }
        }

        /// Cached device address of `name[offset..]`.
        fn buffer_ptr(&self, name: &str, offset: u64) -> Result<u64> {
            let (base, elem_size) = self
                .ptrs
                .get(name)
                .ok_or_else(|| CudaError::Invalid(format!("unknown buffer {name}")))?;
            Ok(base + offset * elem_size)
        }

        fn push_ptr(&self, args: &mut Vec<KernelArg>, name: &str, offset: u64) -> Result<()> {
            args.push(KernelArg::Ptr(self.buffer_ptr(name, offset)?));
            Ok(())
        }

        /// Trailing `(frame_scalars, dynamic)` args shared by the
        /// position-dependent kernels.
        fn push_dynamic(&self, args: &mut Vec<KernelArg>, dynamic: bool) -> Result<()> {
            self.push_ptr(args, FRAME_SCALARS_BUFFER, 0)?;
            args.push(KernelArg::I32(dynamic as i32));
            Ok(())
        }

        fn launch(&self, launch: &LaunchSpec) -> Result<()> {
            // Greedy sample launches run the plain argmax kernel,
            // 1-for-1 (same geometry: one 256-thread block).
            let legacy_attn = self.legacy_attn
                && matches!(
                    launch.args,
                    LaunchArgs::Attention {
                        storage: KvStorage::F32,
                        ..
                    }
                );
            // Matvec v2 substitution (MOSHI_MATVEC): same args,
            // v2 kernel + rows-per-warp geometry. Fixed per
            // forward, so graph capture bakes it consistently.
            let matvec_v2 = match &launch.args {
                LaunchArgs::Matvec { out_dim, quant, .. } => self
                    .matvec_mode
                    .rpw(*out_dim as u32)
                    .map(|rpw| (quant.matvec_kernel_v2(rpw), rpw)),
                _ => None,
            };
            let kernel = if launch.args.is_greedy_sample() {
                "argmax"
            } else if legacy_attn {
                "decode_attention"
            } else if let Some((name, _)) = matvec_v2 {
                name
            } else {
                launch.kernel()
            };
            let func = self
                .backend
                .function(kernel)
                .ok_or_else(|| CudaError::Driver(format!("kernel {kernel} not loaded")))?;
            let mut args: Vec<KernelArg> = Vec::new();
            match &launch.args {
                LaunchArgs::Matvec {
                    weights,
                    x,
                    x_off,
                    y,
                    y_off,
                    out_dim,
                    in_dim,
                    row_bytes,
                    ..
                } => {
                    self.push_ptr(&mut args, weights, 0)?;
                    self.push_ptr(&mut args, x, *x_off)?;
                    self.push_ptr(&mut args, y, *y_off)?;
                    args.push(KernelArg::I32(*out_dim as i32));
                    args.push(KernelArg::I32(*in_dim as i32));
                    args.push(KernelArg::I32(*row_bytes as i32));
                }
                LaunchArgs::RmsNorm {
                    x,
                    gamma,
                    y,
                    dim,
                    eps,
                } => {
                    self.push_ptr(&mut args, x, 0)?;
                    self.push_ptr(&mut args, gamma, 0)?;
                    self.push_ptr(&mut args, y, 0)?;
                    args.push(KernelArg::I32(1));
                    args.push(KernelArg::I32(*dim as i32));
                    args.push(KernelArg::F32(*eps));
                }
                LaunchArgs::Rope {
                    x,
                    num_heads,
                    head_dim,
                    position,
                    theta,
                    dynamic,
                } => {
                    self.push_ptr(&mut args, x, 0)?;
                    args.push(KernelArg::I32(*num_heads as i32));
                    args.push(KernelArg::I32(*head_dim as i32));
                    args.push(KernelArg::I32(*position as i32));
                    args.push(KernelArg::F32(*theta));
                    self.push_dynamic(&mut args, *dynamic)?;
                }
                LaunchArgs::KvWrite {
                    qkv,
                    k_cache,
                    v_cache,
                    k_scale,
                    v_scale,
                    storage,
                    dim,
                    head_dim,
                    capacity,
                    slot,
                    k_off,
                    v_off,
                    dynamic,
                    ..
                } => {
                    // kv_write / kv_write_f16: (qkv, k, v, dim,
                    // head_dim, capacity, slot, k_off, v_off,
                    // frame_scalars, dynamic).
                    // kv_write_q8: (qkv, k, v, k_scale, v_scale,
                    // head_dim, capacity, slot, k_off, v_off,
                    // frame_scalars, dynamic).
                    self.push_ptr(&mut args, qkv, 0)?;
                    self.push_ptr(&mut args, k_cache, 0)?;
                    self.push_ptr(&mut args, v_cache, 0)?;
                    if *storage == KvStorage::Q8 {
                        let (ks, vs) = match (k_scale, v_scale) {
                            (Some(ks), Some(vs)) => (ks, vs),
                            _ => {
                                return Err(CudaError::Invalid(
                                    "q8 kv_write without scale buffers".into(),
                                ))
                            }
                        };
                        self.push_ptr(&mut args, ks, 0)?;
                        self.push_ptr(&mut args, vs, 0)?;
                        for v in [head_dim, capacity, slot, k_off, v_off] {
                            args.push(KernelArg::I32(*v as i32));
                        }
                    } else {
                        for v in [dim, head_dim, capacity, slot, k_off, v_off] {
                            args.push(KernelArg::I32(*v as i32));
                        }
                    }
                    self.push_dynamic(&mut args, *dynamic)?;
                }
                LaunchArgs::Attention {
                    q,
                    k_cache,
                    v_cache,
                    k_scale,
                    v_scale,
                    storage,
                    out,
                    partials,
                    splits,
                    num_heads,
                    head_dim,
                    capacity,
                    seq_len,
                    start_pos,
                    scale,
                    dynamic,
                } => {
                    // decode_attention_split (f32): (q, k, v, out,
                    // partials, ..., scale, splits, frame_scalars,
                    // dynamic). Legacy f32 via
                    // MOSHI_CUDA_ATTN=legacy / f16 / q8: same minus
                    // partials/splits (q8 adds k_scale, v_scale
                    // before out).
                    self.push_ptr(&mut args, q, 0)?;
                    self.push_ptr(&mut args, k_cache, 0)?;
                    self.push_ptr(&mut args, v_cache, 0)?;
                    if *storage == KvStorage::Q8 {
                        let (ks, vs) = match (k_scale, v_scale) {
                            (Some(ks), Some(vs)) => (ks, vs),
                            _ => {
                                return Err(CudaError::Invalid(
                                    "q8 attention without scale buffers".into(),
                                ))
                            }
                        };
                        self.push_ptr(&mut args, ks, 0)?;
                        self.push_ptr(&mut args, vs, 0)?;
                    }
                    self.push_ptr(&mut args, out, 0)?;
                    let split = *storage == KvStorage::F32 && !self.legacy_attn;
                    if split {
                        self.push_ptr(&mut args, partials, 0)?;
                    }
                    for v in [num_heads, head_dim, capacity, seq_len, start_pos] {
                        args.push(KernelArg::I32(*v as i32));
                    }
                    args.push(KernelArg::F32(*scale));
                    if split {
                        args.push(KernelArg::I32(*splits as i32));
                    }
                    self.push_dynamic(&mut args, *dynamic)?;
                }
                LaunchArgs::SiluMul {
                    gate,
                    gate_off,
                    up,
                    up_off,
                    out,
                    n,
                } => {
                    self.push_ptr(&mut args, gate, *gate_off)?;
                    self.push_ptr(&mut args, up, *up_off)?;
                    self.push_ptr(&mut args, out, 0)?;
                    args.push(KernelArg::I32(*n as i32));
                }
                LaunchArgs::ResidualAdd { a, b, out, n } => {
                    self.push_ptr(&mut args, a, 0)?;
                    self.push_ptr(&mut args, b, 0)?;
                    self.push_ptr(&mut args, out, 0)?;
                    args.push(KernelArg::I32(*n as i32));
                }
                LaunchArgs::ResidualRmsNorm {
                    a,
                    b,
                    gamma,
                    res,
                    normed,
                    dim,
                    eps,
                } => {
                    self.push_ptr(&mut args, a, 0)?;
                    self.push_ptr(&mut args, b, 0)?;
                    self.push_ptr(&mut args, gamma, 0)?;
                    self.push_ptr(&mut args, res, 0)?;
                    self.push_ptr(&mut args, normed, 0)?;
                    args.push(KernelArg::I32(*dim as i32));
                    args.push(KernelArg::F32(*eps));
                }
                LaunchArgs::RopeKvWrite {
                    qkv,
                    k_cache,
                    v_cache,
                    dim,
                    head_dim,
                    capacity,
                    slot,
                    position,
                    theta,
                    dynamic,
                } => {
                    self.push_ptr(&mut args, qkv, 0)?;
                    self.push_ptr(&mut args, k_cache, 0)?;
                    self.push_ptr(&mut args, v_cache, 0)?;
                    for v in [dim, head_dim, capacity, slot, position] {
                        args.push(KernelArg::I32(*v as i32));
                    }
                    args.push(KernelArg::F32(*theta));
                    self.push_dynamic(&mut args, *dynamic)?;
                }
                LaunchArgs::EmbedGatherQ8 {
                    tables,
                    tokens,
                    offsets,
                    proj,
                    out,
                    dim,
                    num_streams,
                    row_bytes,
                    token_off,
                    add_proj,
                    forced_pad_token,
                    ..
                } => {
                    self.push_ptr(&mut args, tables, 0)?;
                    self.push_ptr(&mut args, tokens, 0)?;
                    self.push_ptr(&mut args, offsets, 0)?;
                    self.push_ptr(&mut args, proj, 0)?;
                    self.push_ptr(&mut args, out, 0)?;
                    for v in [dim, num_streams, row_bytes, token_off] {
                        args.push(KernelArg::I32(*v as i32));
                    }
                    args.push(KernelArg::I32(*add_proj as i32));
                    args.push(KernelArg::I32(
                        forced_pad_token.map(|t| t as i32 + 1).unwrap_or(0),
                    ));
                    // Dynamic iff this slice has a forced-pad
                    // token: the kernel gates it on
                    // frame_scalars.forced_pad.
                    self.push_dynamic(&mut args, forced_pad_token.is_some())?;
                }
                LaunchArgs::Sample {
                    logits,
                    logits_off,
                    scratch,
                    token_out,
                    token_off,
                    rng_state,
                    n,
                    top_k_eff,
                    temperature,
                    top_p,
                } => {
                    if launch.args.is_greedy_sample() {
                        self.push_ptr(&mut args, logits, *logits_off)?;
                        self.push_ptr(&mut args, token_out, *token_off)?;
                        args.push(KernelArg::I32(*n as i32));
                    } else {
                        self.push_ptr(&mut args, logits, 0)?;
                        self.push_ptr(&mut args, scratch, 0)?;
                        self.push_ptr(&mut args, token_out, 0)?;
                        self.push_ptr(&mut args, rng_state, 0)?;
                        args.push(KernelArg::I32(*n as i32));
                        args.push(KernelArg::I32(*logits_off as i32));
                        args.push(KernelArg::I32(*token_off as i32));
                        args.push(KernelArg::I32(*top_k_eff as i32));
                        args.push(KernelArg::F32(*temperature));
                        args.push(KernelArg::F32(*top_p));
                    }
                }
            }
            let cfg = if let Some((_, rpw)) = matvec_v2 {
                let out_dim = match &launch.args {
                    LaunchArgs::Matvec { out_dim, .. } => *out_dim as u32,
                    _ => unreachable!(),
                };
                let geo = geometry::matvec_launch_v2(out_dim, rpw);
                LaunchConfig {
                    grid_dim: geo.grid,
                    block_dim: geo.block,
                    shared_mem_bytes: geo.shared_mem_bytes,
                }
            } else if legacy_attn {
                let heads = match &launch.args {
                    LaunchArgs::Attention { num_heads, .. } => *num_heads as u32,
                    _ => unreachable!(),
                };
                let geo = geometry::decode_attention_launch(heads);
                LaunchConfig {
                    grid_dim: geo.grid,
                    block_dim: geo.block,
                    shared_mem_bytes: geo.shared_mem_bytes,
                }
            } else {
                LaunchConfig {
                    grid_dim: launch.geometry.grid,
                    block_dim: launch.geometry.block,
                    shared_mem_bytes: launch.geometry.shared_mem_bytes,
                }
            };
            let mut builder = self.stream.launch_builder(func);
            for arg in &args {
                match arg {
                    KernelArg::Ptr(v) => {
                        builder.arg(v);
                    }
                    KernelArg::I32(v) => {
                        builder.arg(v);
                    }
                    KernelArg::F32(v) => {
                        builder.arg(v);
                    }
                }
            }
            // SAFETY: argument order/types match the kernel
            // signatures in kernels.rs (checked per-variant above);
            // every pointer is into a buffer owned by `self` and
            // bounds-checked by LaunchPlan::validate; all launches
            // share one stream, so execution order is plan order
            // (also inside graph capture, where the same addresses
            // are baked into graph nodes); `args` outlives the
            // submission.
            unsafe {
                builder
                    .launch(cfg)
                    .map_err(|e| drv(&format!("launch {} ({kernel})", launch.label), e))?;
            }
            Ok(())
        }
    }

    fn drv(what: &str, e: cudarc::driver::DriverError) -> CudaError {
        CudaError::Driver(format!("{what}: {e:?}"))
    }

    fn upload_u32(
        stream: &Arc<CudaStream>,
        buffers: &mut HashMap<String, DevBuf>,
        name: &str,
        values: &[u32],
    ) -> Result<()> {
        match buffers.get_mut(name) {
            Some(DevBuf::U32(slice)) => {
                let mut view = slice.slice_mut(0..values.len());
                stream
                    .memcpy_htod(values, &mut view)
                    .map_err(|e| drv(&format!("upload {name}"), e))
            }
            _ => Err(CudaError::Invalid(format!("buffer {name} is not u32"))),
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        /// Hardware gate (L4): medium config, zero weights, greedy
        /// and upstream sampling, several frames incl. forced-pad
        /// warmup and reset. Ignored by default; run with
        /// `cargo test -p moshi-backend-cuda --features cuda -- --ignored`.
        #[test]
        #[ignore = "needs a real NVIDIA GPU"]
        fn cuda_forward_medium_zero_weights_steps() {
            let config = CudaForwardConfig::medium(QuantKind::Q8_0);
            let mut fwd = CudaForward::new(0, config, FrameSampling::default(), &mut ZeroWeights)
                .expect("CudaForward on GPU");
            for frame in 0..4 {
                let (out, aligned) = fwd.step(&[64; 8], true).expect("step");
                assert_eq!(out.position, frame);
                assert_eq!(out.launches, config.total_launches());
                assert_eq!(out.audio_tokens.len(), 8);
                // Zero weights -> zero logits -> greedy token 0.
                assert_eq!(out.text_token, 0);
                assert!(out.audio_tokens.iter().all(|&t| t == 0));
                assert!(out
                    .text_logits
                    .unwrap()
                    .iter()
                    .all(|v| v.is_finite() && *v == 0.0));
                assert_eq!(aligned.is_some(), frame >= 2);
            }
            // CUDA graphs (default on): frame 0 warmup (plain),
            // frame 1 capture+replay, frames 2.. replay.
            let status = fwd.graph_status();
            assert!(status.enabled, "graphs default on: {status:?}");
            assert!(status.captured, "graph captured by frame 1: {status:?}");
            assert!(!status.capture_failed, "{status:?}");
            assert_eq!(status.launches, 3, "frames 1..4 replay: {status:?}");
            fwd.reset().expect("reset");
            let (out, _) = fwd.step(&[64; 8], false).expect("step after reset");
            assert_eq!(out.position, 0);
            // Graph survives reset (scalars/RNG re-uploaded outside).
            assert_eq!(fwd.graph_status().launches, 4);
            assert_eq!(out.text_token, 0);
        }

        /// Hardware gate (L4): graphs explicitly off = plain
        /// launches every frame, same tokens.
        #[test]
        #[ignore = "needs a real NVIDIA GPU"]
        fn cuda_forward_graphs_off_steps() {
            let config = CudaForwardConfig::medium(QuantKind::Q8_0);
            let mut fwd = CudaForward::new(0, config, FrameSampling::default(), &mut ZeroWeights)
                .expect("CudaForward on GPU");
            fwd.set_graphs_enabled(false);
            for _ in 0..3 {
                let (out, _) = fwd.step(&[64; 8], false).expect("step");
                assert_eq!(out.text_token, 0);
            }
            let status = fwd.graph_status();
            assert!(
                !status.enabled && !status.captured && status.launches == 0,
                "{status:?}"
            );
        }

        /// Hardware gate (L4): every KV storage mode steps the
        /// medium zero-weight config (packed write + dequantizing
        /// attention kernels actually launch; zero K/V quantize to
        /// zero codes/scales, so greedy tokens stay 0).
        #[test]
        #[ignore = "needs a real NVIDIA GPU"]
        fn cuda_forward_kv_storage_modes_step() {
            for storage in [KvStorage::F32, KvStorage::F16, KvStorage::Q8] {
                let config = CudaForwardConfig::medium(QuantKind::Q8_0).with_kv_storage(storage);
                let mut fwd =
                    CudaForward::new(0, config, FrameSampling::default(), &mut ZeroWeights)
                        .unwrap_or_else(|e| panic!("CudaForward {storage:?}: {e}"));
                for frame in 0..4 {
                    let (out, _) = fwd
                        .step(&[64; 8], false)
                        .unwrap_or_else(|e| panic!("step {storage:?} frame {frame}: {e}"));
                    assert_eq!(out.launches, config.total_launches());
                    assert_eq!(out.text_token, 0, "{storage:?}");
                    assert!(out.audio_tokens.iter().all(|&t| t == 0), "{storage:?}");
                }
            }
        }
    }
}

#[cfg(feature = "cuda")]
pub use executor::CudaForward;

#[cfg(test)]
mod tests {
    use super::*;

    fn stock_plan(quant: QuantKind, position: usize) -> LaunchPlan {
        LaunchPlan::build(
            CudaForwardConfig::stock(quant),
            FrameSampling::upstream(),
            position,
        )
        .unwrap()
    }

    #[test]
    fn stock_launch_counts_vs_wgpu() {
        // Fused plan (2026-12-15): temporal 1 + 32*10 + 3 = 324
        // (rope+kv and residual+ffn_norm fused), depth
        // 8*(2 + 6*10 + 2) = 512, total 836 (was 948 pre-fusion).
        for quant in [QuantKind::Q8_0, QuantKind::Q4_K] {
            let plan = stock_plan(quant, 0);
            assert_eq!(plan.temporal_launches(), 324);
            assert_eq!(plan.depth_launches(), 512);
            assert_eq!(plan.launches.len(), 836);
        }
        let plan = stock_plan(QuantKind::Q8_0, 0);
        let by_kernel = plan.launches_by_kernel();
        assert_eq!(by_kernel["embed_gather_q8"], 9); // 1 temporal + 8 depth
        assert_eq!(by_kernel["rms_norm"], 81); // attn norms 32 + out 1 + depth 48
        assert_eq!(by_kernel["dequant_matvec_q8_0"], 337); // 32*4+1 + 8*(1+24+1)
        assert_eq!(by_kernel["rope_kv_write"], 32);
        assert_eq!(by_kernel["kv_write"], 48); // depth only
        assert_eq!(by_kernel["decode_attention_split"], 80);
        assert_eq!(by_kernel["residual_add"], 80); // residual_ffn only
        assert_eq!(by_kernel["residual_rms_norm"], 80);
        assert_eq!(by_kernel["silu_mul"], 80);
        assert_eq!(by_kernel["sample_topk"], 9);
        assert_eq!(by_kernel.values().sum::<usize>(), 836);
        // Q4_K: matrices switch kernel, embeddings/heads stay Q8.
        let q4 = stock_plan(QuantKind::Q4_K, 0);
        let by_kernel = q4.launches_by_kernel();
        // Heads: text head + 8 linear_out = 9 Q8 matvecs remain.
        assert_eq!(by_kernel["dequant_matvec_q8_0"], 9);
        assert_eq!(by_kernel["dequant_matvec_q4_k"], 337 - 9);
    }

    #[test]
    fn tiny_and_medium_launch_counts() {
        // Fused formulas: tiny 24 + 192 = 216.
        let tiny =
            LaunchPlan::build(CudaForwardConfig::tiny(), FrameSampling::default(), 0).unwrap();
        assert_eq!(tiny.temporal_launches(), 24);
        assert_eq!(tiny.depth_launches(), 192);
        assert_eq!(tiny.launches.len(), 216);
        for quant in [QuantKind::Q8_0, QuantKind::Q4_K] {
            let medium = LaunchPlan::build(
                CudaForwardConfig::medium(quant),
                FrameSampling::upstream(),
                3,
            )
            .unwrap();
            assert_eq!(medium.launches.len(), 216);
            medium.validate().unwrap();
        }
    }

    #[test]
    fn stock_buffer_and_weight_accounting() {
        let plan = stock_plan(QuantKind::Q8_0, 0);
        // Same invariant as wgpu plan: Q8 weight bytes == GGUF
        // tensor-data bytes (file 8,169,420,704 - data_offset 46,240).
        assert_eq!(plan.weight_bytes(), 8_169_420_704 - 46_240);
        // Text head is ONE 139,264,000 B buffer (wgpu shards it).
        assert_eq!(
            plan.buffer("text_linear.weight").unwrap().bytes(),
            32000 * 4352
        );
        // Temporal embeddings: 64,785 rows in one buffer.
        assert_eq!(
            plan.buffer("temporal_emb").unwrap().bytes(),
            (32001 + 16 * 2049) * 4352
        );
        // f32 KV, ring capacity 3001 (context+1).
        assert_eq!(
            plan.kv_bytes(),
            32 * 2 * 3001 * 4096 * 4 + 6 * 2 * 8 * 1024 * 4
        );
        // Q4_K mixed quant equals the wgpu shard-plan total.
        let q4 = stock_plan(QuantKind::Q4_K, 0);
        assert_eq!(q4.weight_bytes(), 4_555_981_568);
        assert_eq!(q4.kv_bytes(), plan.kv_bytes());
        eprintln!(
            "stock CUDA plan: {} buffers, {} uploads, {} launches, total {:.3} GB, \
             weights {:.3} GB, kv {:.3} GB",
            plan.buffers.len(),
            plan.uploads.len(),
            plan.launches.len(),
            plan.total_bytes() as f64 / 1e9,
            plan.weight_bytes() as f64 / 1e9,
            plan.kv_bytes() as f64 / 1e9,
        );
    }

    #[test]
    fn stock_uploads_match_manifest_tensors() {
        // Every checkpoint tensor exactly once, names and byte
        // sizes matching moshi-core's verified manifest.
        let plan = stock_plan(QuantKind::Q8_0, 0);
        assert_eq!(plan.uploads.len(), 523);
        let specs = moshi_core::manifest::tensor_specs(&moshi_core::MoshiConfig::moshika());
        assert_eq!(specs.len(), 523);
        for spec in &specs {
            let up = plan
                .uploads
                .iter()
                .find(|u| u.tensor == spec.name)
                .unwrap_or_else(|| panic!("missing upload {}", spec.name));
            let want_format = if spec.dtype == "F32" {
                TensorFormat::F32
            } else {
                TensorFormat::Q8_0
            };
            assert_eq!(up.format, want_format, "{}", spec.name);
            let (rows, cols) = (spec.shape[0], *spec.shape.get(1).unwrap_or(&1));
            assert_eq!(up.bytes, want_format.byte_len(rows, cols), "{}", spec.name);
        }
    }

    #[test]
    fn launch_sequence_and_wiring_stock() {
        let plan = stock_plan(QuantKind::Q8_0, 0);
        let labels: Vec<&str> = plan.launches.iter().map(|l| l.label).collect();
        assert_eq!(labels[0], "embed_sum");
        // Temporal layer 0: 10 launches in block order (fused).
        assert_eq!(
            &labels[1..11],
            [
                "attn_norm",
                "qkv",
                "rope_kv_write",
                "attention",
                "attn_out",
                "residual_ffn_norm",
                "gate_up",
                "silu_mul",
                "down",
                "residual_ffn"
            ]
        );
        // After 32 layers: out_norm -> text_head -> text_sample.
        let tail = 1 + 32 * 10;
        assert_eq!(
            &labels[tail..tail + 3],
            ["out_norm", "text_head", "text_sample"]
        );
        // Depth slice 0 starts right after; linear_in reads the
        // out-normed hidden (`normed`), embed reads token slot 0.
        let depth0 = &plan.launches[tail + 3];
        assert_eq!(depth0.label, "linear_in");
        assert_eq!(depth0.slice, Some(0));
        match &depth0.args {
            LaunchArgs::Matvec { x, weights, .. } => {
                assert_eq!(x, "normed", "depformer input must be out-normed");
                assert_eq!(weights, "depformer.0.linear_in.weight");
            }
            other => panic!("linear_in args: {other:?}"),
        }
        match &plan.launches[tail + 4].args {
            LaunchArgs::EmbedGatherQ8 {
                token_off,
                add_proj,
                forced_pad_token,
                num_streams,
                ..
            } => {
                assert_eq!((*token_off, *add_proj, *num_streams), (0, true, 1));
                assert_eq!(*forced_pad_token, None, "slice 0 never forced");
            }
            other => panic!("embed_add args: {other:?}"),
        }
        // No RoPE in the depformer; depth blocks are 10 launches.
        assert!(plan
            .launches
            .iter()
            .filter(|l| l.stage == Stage::Depth)
            .all(|l| l.kernel() != "rope_apply"));
        // Embed-sum: 17 streams from input_tokens.
        match &plan.launches[0].args {
            LaunchArgs::EmbedGatherQ8 {
                num_streams,
                token_off,
                add_proj,
                forced_pad_token,
                dim,
                ..
            } => {
                assert_eq!(
                    (*num_streams, *token_off, *add_proj, *dim),
                    (17, 0, false, 4096)
                );
                assert_eq!(*forced_pad_token, None);
            }
            other => panic!("embed_sum args: {other:?}"),
        }
        // Sampling params: text top-k 25, depth top-k 250 at T=0.8.
        let samples: Vec<&LaunchSpec> = plan
            .launches
            .iter()
            .filter(|l| l.kernel() == "sample_topk")
            .collect();
        assert_eq!(samples.len(), 9);
        match &samples[0].args {
            LaunchArgs::Sample {
                n,
                top_k_eff,
                temperature,
                token_off,
                ..
            } => assert_eq!(
                (*n, *top_k_eff, *temperature, *token_off),
                (32000, 25, 0.8, 0)
            ),
            other => panic!("text sample args: {other:?}"),
        }
        match &samples[1].args {
            LaunchArgs::Sample {
                n,
                top_k_eff,
                token_off,
                logits_off,
                ..
            } => assert_eq!((*n, *top_k_eff, *token_off, *logits_off), (2048, 250, 1, 0)),
            other => panic!("depth sample args: {other:?}"),
        }
        // Geometry spot checks at stock shapes.
        assert_eq!(plan.launches[2].geometry.grid, (3072, 1, 1)); // qkv matvec rows/4
        assert_eq!(plan.launches[3].geometry.grid, (16, 1, 1)); // rope_kv_write dim/256
    }

    #[test]
    fn dynamic_scalars_position_and_forced_pad() {
        // The launch list is position-independent (one captured
        // CUDA graph serves every frame): plans at warmup, steady
        // state, full ring, and past wrap have identical launches
        // (args + geometry) and buffers; only frame_scalars moves.
        let plan0 = stock_plan(QuantKind::Q8_0, 0);
        for pos in [1, 2, 5, 3000, 3001, 6002] {
            let plan = stock_plan(QuantKind::Q8_0, pos);
            assert_eq!(plan.launches, plan0.launches, "launches differ at {pos}");
            assert_eq!(plan.buffers.len(), plan0.buffers.len());
        }
        // Split-K geometry pinned by capacity (3001 -> 8 splits)
        // even at position 0, where seq_len = 1.
        match &plan0
            .launches
            .iter()
            .find(|l| l.label == "attention" && l.stage == Stage::Temporal)
            .unwrap()
            .args
        {
            LaunchArgs::Attention {
                splits, dynamic, ..
            } => assert_eq!((*splits, *dynamic), (8, true)),
            _ => unreachable!(),
        }
        // Forced-pad: slices 2.. always carry the pad token; the
        // warmup gate is frame_scalars.forced_pad, not the plan.
        let forced: Vec<Option<u32>> = plan0
            .launches
            .iter()
            .filter(|l| l.label == "embed_add")
            .map(|l| match &l.args {
                LaunchArgs::EmbedGatherQ8 {
                    forced_pad_token, ..
                } => *forced_pad_token,
                _ => unreachable!(),
            })
            .collect();
        assert_eq!(forced[0], None);
        assert_eq!(forced[1], None);
        assert!(forced[2..].iter().all(|f| *f == Some(2048)));
        // frame_scalars values per position, incl. wrap at 3001.
        let scalars_at = |pos: usize| stock_plan(QuantKind::Q8_0, pos).frame_scalars;
        assert_eq!(
            scalars_at(0),
            FrameScalars {
                position: 0,
                slot: 0,
                seq_len: 1,
                start_pos: 0,
                forced_pad: true,
                pinned: 0,
            }
        );
        // Position 1 still warmup (acoustic_delay = 2); 2 is not.
        assert!(scalars_at(1).forced_pad);
        assert!(!scalars_at(2).forced_pad);
        assert_eq!(scalars_at(5).to_array(), [5, 5, 6, 0, 0, 0]);
        // Full ring: position 3000 fills slot 3000, window starts 0.
        assert_eq!(scalars_at(3000).to_array(), [3000, 3000, 3001, 0, 0, 0]);
        // Wrap: position 3001 -> slot 0, full window from slot 1.
        assert_eq!(scalars_at(3001).to_array(), [3001, 0, 3001, 1, 0, 0]);
        assert_eq!(
            scalars_at(6002).to_array(),
            [6002, 0, 3001, 3002 % 3001, 0, 0]
        );
        // Temporal launches are dynamic; depth launches bake
        // slice-static scalars (slot = slice, seq_len = slice + 1).
        for launch in &plan0.launches {
            let dynamic = match &launch.args {
                LaunchArgs::Rope { dynamic, .. }
                | LaunchArgs::KvWrite { dynamic, .. }
                | LaunchArgs::Attention { dynamic, .. }
                | LaunchArgs::RopeKvWrite { dynamic, .. } => Some(*dynamic),
                _ => None,
            };
            if let Some(dynamic) = dynamic {
                assert_eq!(
                    dynamic,
                    launch.stage == Stage::Temporal,
                    "{} dynamic flag",
                    launch.label
                );
            }
        }
        let depth_attn: Vec<(usize, usize)> = plan0
            .launches
            .iter()
            .filter(|l| l.label == "attention" && l.stage == Stage::Depth && l.layer == Some(0))
            .map(|l| match &l.args {
                LaunchArgs::Attention {
                    seq_len, start_pos, ..
                } => (*seq_len, *start_pos),
                _ => unreachable!(),
            })
            .collect();
        assert_eq!(depth_attn, (1..=8).map(|s| (s, 0)).collect::<Vec<_>>());
        // frame_scalars buffer is in the plan (6 u32 words).
        let buf = plan0.buffer(FRAME_SCALARS_BUFFER).unwrap();
        assert_eq!((buf.elems, buf.bytes()), (6, 24));
        // MOSHI_CUDA_GRAPHS parsing: default on.
        assert!(parse_graphs_env(None));
        assert!(parse_graphs_env(Some("1")));
        assert!(parse_graphs_env(Some("on")));
        for off in ["0", "off", "OFF", "false", "no", " 0 "] {
            assert!(!parse_graphs_env(Some(off)), "{off}");
        }
        // MOSHI_MATVEC parsing: v2 default/fail-safe, v1 legacy,
        // v2rN forced rows-per-warp.
        assert_eq!(parse_matvec_env(None), MatvecMode::V2);
        assert_eq!(parse_matvec_env(Some("v1")), MatvecMode::V1);
        assert_eq!(parse_matvec_env(Some("bogus")), MatvecMode::V2);
        assert_eq!(parse_matvec_env(Some("v2")), MatvecMode::V2);
        assert_eq!(parse_matvec_env(Some(" V2 ")), MatvecMode::V2);
        assert_eq!(parse_matvec_env(Some("v2r1")), MatvecMode::V2Forced(1));
        assert_eq!(parse_matvec_env(Some("v2r2")), MatvecMode::V2Forced(2));
        assert_eq!(parse_matvec_env(Some("v2r4")), MatvecMode::V2Forced(4));
        assert_eq!(MatvecMode::V1.rpw(22528), None);
        assert_eq!(MatvecMode::V2.rpw(22528), Some(4));
        assert_eq!(MatvecMode::V2.rpw(4096), Some(2));
        assert_eq!(MatvecMode::V2.rpw(1024), Some(1));
        assert_eq!(MatvecMode::V2Forced(4).rpw(1024), Some(4));
        // v2 kernel names per quant/rpw.
        assert_eq!(
            QuantKind::Q4_K.matvec_kernel_v2(4),
            "dequant_matvec_q4_k_v2_r4"
        );
        assert_eq!(
            QuantKind::Q4_K.matvec_kernel_v2(2),
            "dequant_matvec_q4_k_v2_r2"
        );
        assert_eq!(
            QuantKind::Q8_0.matvec_kernel_v2(1),
            "dequant_matvec_q8_0_v2_r1"
        );
    }

    #[test]
    fn pinned_scalars_slot_window_and_wrap() {
        // Stock ring 3001, pinned prefix 116: attended length caps
        // at 3001 exactly as unpinned (ring geometry / p95 budget
        // unchanged), live window is 2885, pinned slots never
        // written by live positions. Mirrors the CPU oracle
        // (moshi_core kv pinned tests) position for position.
        let cfg = CudaForwardConfig::stock(QuantKind::Q4_K);
        let at = |pos: usize| FrameScalars::for_position_pinned(&cfg, pos, 116);
        assert_eq!(at(0).to_array(), [0, 0, 1, 0, 1, 116]);
        assert_eq!(at(115).slot, 115);
        assert_eq!(at(115).seq_len, 116);
        assert_eq!(at(116).to_array(), [116, 116, 117, 0, 0, 116]);
        assert_eq!(at(3000).to_array(), [3000, 3000, 3001, 0, 0, 116]);
        // Wrap: live region wraps to slot 116, oldest live offset 1.
        assert_eq!(at(3001).to_array(), [3001, 116, 3001, 1, 0, 116]);
        // >3001 steps / >240 s: position 10116 (116 + 10000 live).
        let s = at(10_116);
        assert_eq!(s.seq_len, 3001);
        assert_eq!(s.slot, 116 + (10_000 % 2885) as u32);
        assert_eq!(s.start_pos, ((10_001 - 2885) % 2885) as u32);
        let ring_slot = |t: usize, start: usize| -> usize {
            if t < 116 {
                t
            } else {
                116 + (start + (t - 116)) % 2885
            }
        };
        for pos in [116usize, 1000, 3000, 3001, 5886, 10_116, 22_500] {
            let s = at(pos);
            assert!(s.slot >= 116, "pos {pos} writes pinned slot {}", s.slot);
            let visited: Vec<usize> = (0..s.seq_len as usize)
                .map(|t| ring_slot(t, s.start_pos as usize))
                .collect();
            assert_eq!(&visited[..116], &(0..116).collect::<Vec<_>>()[..]);
            let mut live = visited[116..].to_vec();
            live.sort_unstable();
            live.dedup();
            assert_eq!(live.len(), visited.len() - 116, "pos {pos} live dupes");
            assert!(live.iter().all(|&slot| (116..3001).contains(&slot)));
            assert_eq!(*visited.last().unwrap(), s.slot as usize);
        }
        assert!(crate::kernels::CUDA_COMMON.contains("moshi_ring_slot"));
        for src in [
            crate::kernels::DECODE_ATTENTION_CU,
            crate::kernels::DECODE_ATTENTION_SPLIT_CU,
            crate::kernels::DECODE_ATTENTION_F16_CU,
            crate::kernels::DECODE_ATTENTION_Q8_CU,
        ] {
            assert!(
                src.contains("MOSHI_FS_PINNED"),
                "attn kernel missing pinned"
            );
            assert!(src.contains("moshi_ring_slot(t, start_pos, capacity, pinned)"));
        }
        assert!(crate::kernels::KV_REPIN_CU.contains("kv_repin"));
        assert!(ALL_KERNELS.iter().any(|k| k.entry_point == "kv_repin"));
    }

    #[test]
    fn step_state_prefix_dialogue_text_pad() {
        let cfg = CudaForwardConfig::stock(QuantKind::Q4_K);
        let mut st = StepState::new(&cfg);
        assert_eq!(st.begin(&[0; 8]).unwrap().text_token, cfg.text_start());
        st.reset();
        st.begin_dialogue_after_prefix();
        let input = st.begin(&[0; 8]).unwrap();
        assert_eq!(input.text_token, cfg.text_pad_token);
        assert!(input.own_tokens.iter().all(|&t| t == cfg.audio_pad()));
        assert_eq!(st.step_idx(), 0);
    }

    #[test]
    fn config_validation_rejects_bad_shapes() {
        // Q4_K at tiny dims: 64 is not a multiple of 256.
        let mut cfg = CudaForwardConfig::tiny();
        cfg.quant = QuantKind::Q4_K;
        assert!(cfg.validate().unwrap_err().contains("multiple of 256"));
        // Depth context smaller than codebooks.
        let mut cfg = CudaForwardConfig::stock(QuantKind::Q8_0);
        cfg.depth.context = 4;
        assert!(cfg.validate().unwrap_err().contains("depth context"));
        // text_out > text_in.
        let mut cfg = CudaForwardConfig::stock(QuantKind::Q8_0);
        cfg.text_out_vocab = 32002;
        assert!(cfg.validate().is_err());
        // Sampling cap.
        let bad = FrameSampling {
            depth: SamplingParams {
                temperature: 0.8,
                top_k: 257,
                top_p: 1.0,
            },
            ..Default::default()
        };
        assert!(bad.validate().unwrap_err().contains("cap"));
        assert!(FrameSampling::upstream().validate().is_ok());
        assert!(FrameSampling::default().is_greedy());
    }

    #[test]
    fn step_state_timeline_start_pad_delay() {
        let config = CudaForwardConfig::stock(QuantKind::Q8_0);
        let mut st = StepState::new(&config);
        // Step 0: text = start 32000 (not pad 3), audio all pad.
        let input = st.begin(&[100; 8]).unwrap();
        assert_eq!(input.text_token, 32000);
        assert_eq!(input.own_tokens, vec![2048; 8]);
        assert_eq!(input.user_tokens, vec![2048; 8]);
        assert_eq!(input.stream_tokens().len(), 17);
        let fake = |text: u32, audio: Vec<u32>| FrameOutput {
            text_token: text,
            audio_tokens: audio,
            text_logits: None,
            depth_logits: None,
            launches: 836,
            position: 0,
        };
        // Sampled text = pad 3: next step embeds 3.
        assert_eq!(st.finish(&fake(3, vec![10; 8])), None);
        let input = st.begin(&[101; 8]).unwrap();
        assert_eq!(input.text_token, 3);
        assert_eq!(input.own_tokens[0], 10);
        assert_eq!(input.own_tokens[1..], [2048; 7]);
        assert_eq!(input.user_tokens[0], 100);
        assert_eq!(st.finish(&fake(42, vec![11; 8])), None);
        let input = st.begin(&[102; 8]).unwrap();
        assert_eq!(input.text_token, 42);
        let aligned = st.finish(&fake(43, vec![12; 8])).unwrap();
        assert_eq!(aligned[0], 10);
        assert_eq!(aligned[1], 12);
        // Reset replays from the start token.
        st.reset();
        assert_eq!(st.begin(&[100; 8]).unwrap().text_token, 32000);
        // Validation mirrors MoshiModel::step.
        assert!(st.begin(&[1, 2, 3]).is_err());
        assert!(st.begin(&[2049; 8]).is_err());
    }

    #[test]
    fn sample_mirror_semantics() {
        let greedy = SamplingParams::greedy();
        let mut state = 12345u32;
        // Lowest index wins ties; RNG untouched when greedy.
        assert_eq!(sample_mirror(&[0.1, 5.0, 5.0, 0.2], &greedy, &mut state), 1);
        assert_eq!(state, 12345);
        assert_eq!(effective_top_k(&greedy, 32000), 1);
        let p = SamplingParams {
            temperature: 0.8,
            top_k: 25,
            top_p: 1.0,
        };
        assert_eq!(effective_top_k(&p, 32000), 25);
        // Deterministic, draws stay in top-k support, state advances.
        let logits: Vec<f32> = (0..2048).map(|i| ((i * 37 % 101) as f32) / 25.0).collect();
        let run = |seed: u32| {
            let mut s = seed;
            let toks: Vec<u32> = (0..32)
                .map(|_| sample_mirror(&logits, &p, &mut s))
                .collect();
            (toks, s)
        };
        let (a, sa) = run(42);
        assert_eq!((a.clone(), sa), run(42));
        assert_eq!(sa, 42u32.wrapping_add(32u32.wrapping_mul(0x9e37_79b9)));
        let mut sorted: Vec<usize> = (0..logits.len()).collect();
        sorted.sort_by(|&x, &y| logits[y].partial_cmp(&logits[x]).unwrap());
        let support: std::collections::HashSet<usize> = sorted[..25].iter().copied().collect();
        assert!(a.iter().all(|t| support.contains(&(*t as usize))));
        // Host fallback: greedy is argmax.
        let mut rng = Rng::new(7);
        assert_eq!(host_sample_fallback(&[0.1, 5.0, 0.2], greedy, &mut rng), 1);
    }

    #[test]
    fn weight_byte_sources() {
        // ZeroWeights: exact lengths, unit norms.
        let plan =
            LaunchPlan::build(CudaForwardConfig::tiny(), FrameSampling::default(), 0).unwrap();
        let mut zero = ZeroWeights;
        for up in &plan.uploads {
            let bytes = zero.tensor_bytes(&up.tensor, up.format, up.bytes).unwrap();
            assert_eq!(bytes.len() as u64, up.bytes, "{}", up.tensor);
            if up.format == TensorFormat::F32 {
                assert_eq!(&bytes[..4], &1.0f32.to_le_bytes());
            } else {
                assert!(bytes.iter().all(|b| *b == 0));
            }
        }
        // HashMap source: missing / wrong-length tensors error.
        let mut map = std::collections::HashMap::new();
        map.insert("a".to_string(), vec![0u8; 4]);
        assert!(map.tensor_bytes("a", TensorFormat::Q8_0, 4).is_ok());
        assert!(map.tensor_bytes("a", TensorFormat::Q8_0, 8).is_err());
        assert!(map.tensor_bytes("missing", TensorFormat::Q8_0, 4).is_err());
    }

    #[test]
    fn kv_storage_stock_byte_accounting_and_kernel_selection() {
        // Default is F32 (historical behaviour) in every constructor.
        assert_eq!(
            CudaForwardConfig::stock(QuantKind::Q8_0).kv_storage,
            KvStorage::F32
        );
        assert_eq!(CudaForwardConfig::tiny().kv_storage, KvStorage::F32);
        assert_eq!(
            CudaForwardConfig::medium(QuantKind::Q4_K).kv_storage,
            KvStorage::F32
        );
        assert_eq!(parse_kv_storage("f32").unwrap(), KvStorage::F32);
        assert_eq!(parse_kv_storage("F16").unwrap(), KvStorage::F16);
        assert_eq!(parse_kv_storage("q8").unwrap(), KvStorage::Q8);
        assert!(parse_kv_storage("q4").is_err());

        // Temporal ring 3001 (32L x 3001 x 4096 x 2) + depth
        // (6L x 8 x 1024 x 2); Q8 adds per-(slot, head) f32 scales
        // (temporal 32 x 3001 x 2 x 32 heads x 4 B, depth
        // 6 x 8 x 2 x 16 heads x 4 B).
        let temporal_elems: u64 = 32 * 3001 * 4096 * 2;
        let depth_elems: u64 = 6 * 8 * 1024 * 2;
        let cases = [
            (
                KvStorage::F32,
                "rope_kv_write",
                "decode_attention_split",
                4u64,
                0u64,
            ),
            (KvStorage::F16, "kv_write_f16", "decode_attention_f16", 2, 0),
            (
                KvStorage::Q8,
                "kv_write_q8",
                "decode_attention_q8",
                1,
                32 * 3001 * 2 * 32 * 4 + 6 * 8 * 2 * 16 * 4,
            ),
        ];
        for (storage, write_kernel, attn_kernel, bytes_per_elem, scale_bytes) in cases {
            let config = CudaForwardConfig::stock(QuantKind::Q8_0).with_kv_storage(storage);
            let plan = LaunchPlan::build(config, FrameSampling::upstream(), 3001).unwrap();
            plan.validate().unwrap();
            // Fused f32: 836 total; packed keeps separate rope/kv
            // temporal launches: 868. 80 attention either way.
            let want_total = if storage == KvStorage::F32 { 836 } else { 868 };
            assert_eq!(plan.launches.len(), want_total, "{storage:?}");
            let by_kernel = plan.launches_by_kernel();
            let want_write = if storage == KvStorage::F32 { 32 } else { 80 };
            assert_eq!(by_kernel[write_kernel], want_write, "{storage:?}");
            assert_eq!(by_kernel[attn_kernel], 80, "{storage:?}");
            assert_eq!(by_kernel.values().sum::<usize>(), want_total);
            // Exact KV bytes (temporal + depth, scales included).
            assert_eq!(
                plan.kv_bytes(),
                (temporal_elems + depth_elems) * bytes_per_elem + scale_bytes,
                "{storage:?}"
            );
            // Buffer shapes: cache element count is
            // storage-invariant; element kind carries the width.
            let k0 = plan.buffer("temporal_k_cache.0").unwrap();
            assert_eq!(k0.elems, 3001 * 4096);
            assert_eq!(k0.bytes(), 3001 * 4096 * bytes_per_elem);
            assert_eq!(
                k0.elem,
                match storage {
                    KvStorage::F32 => ElemKind::F32,
                    KvStorage::F16 => ElemKind::F16,
                    KvStorage::Q8 => ElemKind::U8,
                }
            );
            let depth_v = plan.buffer("depth_v_cache.5").unwrap();
            assert_eq!(depth_v.bytes(), 8 * 1024 * bytes_per_elem);
            // Scale buffers exist iff Q8, per layer for K and V,
            // temporal and depth.
            match storage {
                KvStorage::Q8 => {
                    let ks = plan.buffer("temporal_k_scale.0").unwrap();
                    assert_eq!((ks.elem, ks.elems), (ElemKind::F32, 32 * 3001));
                    assert_eq!(ks.bytes(), 32 * 3001 * 4);
                    let dvs = plan.buffer("depth_v_scale.5").unwrap();
                    assert_eq!((dvs.elem, dvs.elems), (ElemKind::F32, 16 * 8));
                    // Every kv_write/attention launch names its
                    // scale buffers; Q8 write geometry is
                    // block-per-head.
                    for launch in &plan.launches {
                        match &launch.args {
                            LaunchArgs::KvWrite {
                                k_scale,
                                v_scale,
                                storage: s,
                                num_heads,
                                ..
                            } => {
                                assert_eq!(*s, KvStorage::Q8);
                                assert!(k_scale.is_some() && v_scale.is_some());
                                assert_eq!(launch.geometry.grid, (*num_heads as u32, 1, 1));
                                assert_eq!(launch.geometry.block, (128, 1, 1));
                            }
                            LaunchArgs::Attention {
                                k_scale, v_scale, ..
                            } => assert!(k_scale.is_some() && v_scale.is_some()),
                            _ => {}
                        }
                    }
                }
                _ => {
                    assert!(plan.buffer("temporal_k_scale.0").is_none());
                    assert!(plan.buffer("depth_v_scale.5").is_none());
                    for launch in &plan.launches {
                        match &launch.args {
                            LaunchArgs::KvWrite {
                                k_scale, v_scale, ..
                            }
                            | LaunchArgs::Attention {
                                k_scale, v_scale, ..
                            } => assert!(k_scale.is_none() && v_scale.is_none()),
                            _ => {}
                        }
                    }
                }
            }
        }
        // The headline stock numbers (temporal+depth totals).
        let kv = |s: KvStorage| {
            LaunchPlan::build(
                CudaForwardConfig::stock(QuantKind::Q8_0).with_kv_storage(s),
                FrameSampling::default(),
                0,
            )
            .unwrap()
            .kv_bytes()
        };
        assert_eq!(kv(KvStorage::F32), 3_147_169_792);
        assert_eq!(kv(KvStorage::F16), 1_573_584_896);
        assert_eq!(kv(KvStorage::Q8), 811_382_784);
    }

    #[test]
    fn kv_storage_tiny_and_medium_plans_validate() {
        for storage in [KvStorage::F32, KvStorage::F16, KvStorage::Q8] {
            let tiny = LaunchPlan::build(
                CudaForwardConfig::tiny().with_kv_storage(storage),
                FrameSampling::default(),
                5,
            )
            .unwrap();
            tiny.validate().unwrap();
            assert_eq!(
                tiny.launches.len(),
                if storage == KvStorage::F32 { 216 } else { 218 }
            );
            let medium = LaunchPlan::build(
                CudaForwardConfig::medium(QuantKind::Q4_K).with_kv_storage(storage),
                FrameSampling::upstream(),
                3,
            )
            .unwrap();
            medium.validate().unwrap();
            assert_eq!(
                medium.launches.len(),
                if storage == KvStorage::F32 { 216 } else { 218 }
            );
            // Tiny KV: temporal 2L x 64 x 64 x 2 + depth
            // 2L x 8 x 32 x 2 elements; Q8 scales temporal
            // 2 x 64 x 2 x 4 heads x 4 B + depth 2 x 8 x 2 x 4 x 4 B.
            let elems: u64 = 2 * 64 * 64 * 2 + 2 * 8 * 32 * 2;
            let want = match storage {
                KvStorage::F32 => elems * 4,
                KvStorage::F16 => elems * 2,
                KvStorage::Q8 => elems + (2 * 64 * 2 * 4 * 4 + 2 * 8 * 2 * 4 * 4),
            };
            assert_eq!(tiny.kv_bytes(), want, "{storage:?}");
        }
    }
}
