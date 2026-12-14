//! moshi-backend-wgpu — wgpu + hand-written WGSL kernels for moshi-rs.
//!
//! Browser WebGPU + desktop from the same shader sources. No Burn, no
//! Candle, no CubeCL: raw wgpu dispatches over the kernels in
//! [`shaders`], scheduled per [`depth::DepthScheduler`] for the depth
//! transformer (all 8 codebook steps in ONE command buffer — the sts-web
//! lesson; see that module).
//!
//! Scope: kernel sources + dispatch geometry + depth scheduling
//! plan (pure data, naga-validated headlessly), the temporal+depth
//! forward definition with a CPU correctness oracle ([`forward`]),
//! upload planning with binding-cap sharding + f16 KV ([`plan`]),
//! GPU temperature/top-k/top-p sampling ([`gpu_sampling`]), real
//! GGUF weight streaming ([`weights`]), mixed-quant shard upload
//! planning + capability assessment ([`shard_upload`]), full-step
//! delay/forced-pad semantics ([`full_step`]), and behind the `wgpu`
//! feature the real GPU step ([`gpu_forward`]): weight upload, KV
//! rings on device, one command-buffer submission per frame,
//! token/logit readback. The VM this was written in has no GPU
//! adapter, so GPU tests skip there with a clear message and run
//! for real on GPU hardware; no frame times are claimed from the
//! VM. See `docs/WGPU-FORWARD.md`.

pub mod depth;
pub mod forward;
pub mod full_step;
pub mod gpu_sampling;
pub mod plan;
pub mod shaders;
pub mod shard_upload;
pub mod weights;

#[cfg(feature = "wgpu")]
pub mod device;
#[cfg(feature = "wgpu")]
pub mod gpu_forward;

pub use depth::{DepthConfig, DepthPlan, DepthScheduler, Dispatch, KernelKind, QuantKind};
pub use forward::{
    CpuForward, ForwardConfig, ForwardWeights, FrameInput, FrameOutput, StepOptions, StepStats,
    SyntheticWeights,
};
pub use full_step::{upstream_sampling, FullStepInput, FullStepState};
pub use gpu_sampling::FrameSampling;
pub use plan::{GpuForwardOptions, UploadPlan, DEFAULT_BINDING_CAP};
pub use shaders::KernelShader;
pub use shard_upload::{
    assess_capability, CapabilityLimits, CapabilityReport, ShardUploadPlan, ShardUploadState,
    ShardWrite,
};
pub use weights::{GgufProvider, WeightProvider};

/// Moshi temporal transformer width.
pub const TEMPORAL_DIM: u32 = 4096;
/// Moshi temporal FFN (SwiGLU) intermediate width used for geometry.
pub const TEMPORAL_FF_DIM: u32 = 16384;
/// Moshi temporal attention heads.
pub const TEMPORAL_HEADS: u32 = 32;
/// Head dimension (temporal 4096/32; depth 1024/16 = 64).
pub const TEMPORAL_HEAD_DIM: u32 = 128;
/// Temporal KV ring capacity (frames; 3000 x 80 ms = 4 minutes).
pub const TEMPORAL_CONTEXT: u32 = 3000;
/// Depth (depformer) transformer width.
pub const DEPTH_DIM: u32 = 1024;
/// Depth FFN intermediate width.
pub const DEPTH_FF_DIM: u32 = 4096;
/// Depth attention heads.
pub const DEPTH_HEADS: u32 = 16;
/// Depth layers.
pub const DEPTH_LAYERS: u32 = 6;
/// Audio codebooks generated per frame (own-audio steps of the depth
/// transformer; user-audio codebooks come from Mimi encode).
pub const NUM_CODEBOOKS: u32 = 8;
/// Streams summed into the temporal input: 1 text + 8 user + 8 own.
pub const NUM_STREAMS: u32 = 17;
/// Mimi codebook vocabulary.
pub const CODEBOOK_VOCAB: u32 = 2048;

/// Errors from the wgpu backend (device path; kernel/geometry code is
/// infallible pure data).
#[derive(Debug, thiserror::Error)]
pub enum WgpuError {
    /// No WebGPU/wgpu adapter available (headless VM, unsupported browser).
    #[error("no wgpu adapter available: {0}")]
    NoAdapter(String),
    /// Adapter found but device request failed.
    #[error("wgpu device request failed: {0}")]
    DeviceRequest(String),
    /// Forward config / frame input failed validation.
    #[error("invalid forward config/input: {0}")]
    InvalidConfig(String),
    /// A buffer exceeds the adapter's size/binding limits.
    #[error("buffer too large for adapter: {0}")]
    BufferTooLarge(String),
    /// Staging-buffer readback failed.
    #[error("gpu readback failed: {0}")]
    Readback(String),
    /// Weight provider / GGUF load failed (missing tensor, shape
    /// mismatch, unsupported type).
    #[error("weight load failed: {0}")]
    Weights(String),
}

pub type Result<T> = std::result::Result<T, WgpuError>;

/// Dispatch geometry helpers: workgroup counts `(x, y, z)` for each
/// kernel, matching the `@workgroup_size` in [`shaders`]. Pure functions,
/// unit-tested against Moshi shapes; the depth scheduler and the device
/// layer both go through here so geometry lives in exactly one place.
pub mod geometry {
    /// Threads per workgroup: matvec + decode_attention.
    pub const WG_ROW: u32 = 128;
    /// Threads per workgroup: rms_norm + elementwise kernels.
    pub const WG_ELEM: u32 = 256;

    pub const fn ceil_div(n: u32, d: u32) -> u32 {
        n.div_ceil(d)
    }

    /// Dequant matvec (Q4_K / Q8_0 / subgroup): one workgroup per row.
    pub const fn matvec_workgroups(out_dim: u32) -> (u32, u32, u32) {
        (out_dim, 1, 1)
    }

    /// RMSNorm: one workgroup per row.
    pub const fn rms_norm_workgroups(rows: u32) -> (u32, u32, u32) {
        (rows, 1, 1)
    }

    /// RoPE: one thread per (head, pair).
    pub const fn rope_workgroups(num_heads: u32, head_dim: u32) -> (u32, u32, u32) {
        (ceil_div(num_heads * (head_dim / 2), WG_ELEM), 1, 1)
    }

    /// Decode attention: one workgroup per head.
    pub const fn decode_attention_workgroups(num_heads: u32) -> (u32, u32, u32) {
        (num_heads, 1, 1)
    }

    /// silu_mul / residual_add / embed_sum: one thread per element.
    pub const fn elementwise_workgroups(n: u32) -> (u32, u32, u32) {
        (ceil_div(n, WG_ELEM), 1, 1)
    }

    /// Argmax: exactly one workgroup regardless of vocab.
    pub const fn argmax_workgroups() -> (u32, u32, u32) {
        (1, 1, 1)
    }
}

#[cfg(test)]
mod tests {
    use super::geometry::*;
    use super::*;

    #[test]
    fn geometry_for_temporal_shapes() {
        // d=4096 projections: qkv out = 3*4096, attn out = 4096.
        assert_eq!(matvec_workgroups(3 * TEMPORAL_DIM), (12288, 1, 1));
        assert_eq!(matvec_workgroups(TEMPORAL_DIM), (4096, 1, 1));
        // FFN gate+up fused out = 2*16384, down out = 4096.
        assert_eq!(matvec_workgroups(2 * TEMPORAL_FF_DIM), (32768, 1, 1));
        assert_eq!(elementwise_workgroups(TEMPORAL_FF_DIM), (64, 1, 1));
        assert_eq!(rms_norm_workgroups(1), (1, 1, 1));
        // RoPE over 32 heads x 128 head_dim = 2048 pairs.
        assert_eq!(
            rope_workgroups(TEMPORAL_HEADS, TEMPORAL_HEAD_DIM),
            (8, 1, 1)
        );
        assert_eq!(decode_attention_workgroups(TEMPORAL_HEADS), (32, 1, 1));
        // embed_sum over temporal dim.
        assert_eq!(elementwise_workgroups(TEMPORAL_DIM), (16, 1, 1));
    }

    #[test]
    fn geometry_for_depth_shapes() {
        assert_eq!(matvec_workgroups(3 * DEPTH_DIM), (3072, 1, 1));
        assert_eq!(matvec_workgroups(2 * DEPTH_FF_DIM), (8192, 1, 1));
        // Output head: one row per codebook token.
        assert_eq!(matvec_workgroups(CODEBOOK_VOCAB), (2048, 1, 1));
        assert_eq!(elementwise_workgroups(DEPTH_FF_DIM), (16, 1, 1));
        assert_eq!(elementwise_workgroups(DEPTH_DIM), (4, 1, 1));
        // Depth RoPE: 16 heads x 64 head_dim = 512 pairs.
        assert_eq!(
            rope_workgroups(DEPTH_HEADS, DEPTH_DIM / DEPTH_HEADS),
            (2, 1, 1)
        );
        assert_eq!(decode_attention_workgroups(DEPTH_HEADS), (16, 1, 1));
        assert_eq!(argmax_workgroups(), (1, 1, 1));
    }

    #[test]
    fn geometry_edge_cases() {
        assert_eq!(ceil_div(0, 256), 0);
        assert_eq!(ceil_div(1, 256), 1);
        assert_eq!(ceil_div(255, 256), 1);
        assert_eq!(ceil_div(256, 256), 1);
        assert_eq!(ceil_div(257, 256), 2);
        assert_eq!(elementwise_workgroups(0), (0, 1, 1));
        // Non-multiple dims still cover every element.
        assert_eq!(elementwise_workgroups(1000), (4, 1, 1));
        assert_eq!(rope_workgroups(1, 2), (1, 1, 1));
    }

    #[test]
    fn moshi_shape_constants_are_consistent() {
        assert_eq!(TEMPORAL_HEADS * TEMPORAL_HEAD_DIM, TEMPORAL_DIM);
        assert_eq!(NUM_STREAMS, 1 + 2 * NUM_CODEBOOKS);
        assert_eq!(DEPTH_DIM % DEPTH_HEADS, 0);
        // Quant block alignment of every matvec input dim.
        for dim in [TEMPORAL_DIM, TEMPORAL_FF_DIM, DEPTH_DIM, DEPTH_FF_DIM] {
            assert_eq!(dim % shaders::Q8_0_BLOCK_WEIGHTS, 0, "Q8_0 align {dim}");
            assert_eq!(
                dim % shaders::Q4_K_SUPERBLOCK_WEIGHTS,
                0,
                "Q4_K align {dim}"
            );
        }
    }
}
