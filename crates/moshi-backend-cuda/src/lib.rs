//! moshi-backend-cuda — cudarc CUDA backend for moshi-rs desktop.
//!
//! Opt-in native path mirroring the WGSL kernel set in
//! moshi-backend-wgpu (same semantics, same ggml Q8_0/Q4_K quant
//! contract). No Burn/Candle: kernel sources in [`kernels`] are compiled
//! at runtime by NVRTC through cudarc directly, behind the `cuda`
//! feature (dynamic-loading, so building needs no CUDA toolkit).
//!
//! Default build (no feature) is pure data: sources + launch geometry +
//! the full-step launch plan in [`forward`] + tests, no CUDA
//! dependency at all. Behind `cuda`, `forward::CudaForward` executes
//! that plan (836 launches/frame at stock shape, captured into one
//! CUDA graph and replayed per frame by default —
//! `MOSHI_CUDA_GRAPHS=0` for plain launches; docs/CUDA-FORWARD.md).
//!
//! COMPILE-CHECKED ONLY / UNTESTED ON HARDWARE: the dev VM has no GPU
//! and no libcuda. The `cuda` feature is type-checked with
//! `cargo check -p moshi-backend-cuda --features cuda`; runtime
//! correctness vs the moshi-core CPU reference remains an open gate on
//! a real NVIDIA machine.
//!
//! [`mimi`] is the hybrid GPU Mimi SEANet (SEANet convs on CUDA,
//! transformer + RVQ on CPU behind `MOSHI_MIMI_GPU=1`, default off;
//! docs/MIMI-GPU.md).

pub mod forward;
pub mod kernels;
pub mod mimi;
pub mod shard_source;
pub mod stats;

#[cfg(feature = "cuda")]
pub mod device;

pub use forward::{parse_matvec_env, FrameScalars, GraphStatus, MatvecMode};
pub use kernels::{KernelSource, LaunchGeometry};
pub use shard_source::{ShardByteSource, ShardSourceOptions};
pub use stats::{summarize_ms, FrameTimeStats};

/// Errors from the CUDA backend (device path only).
#[derive(Debug, thiserror::Error)]
pub enum CudaError {
    /// No CUDA device / libcuda could not be loaded.
    #[error("CUDA device unavailable: {0}")]
    Unavailable(String),
    /// NVRTC compilation of the kernel module failed.
    #[error("NVRTC compile failed: {0}")]
    Compile(String),
    /// Driver call (alloc/copy/launch) failed.
    #[error("CUDA driver error: {0}")]
    Driver(String),
    /// Invalid config / plan / frame input.
    #[error("invalid CUDA forward input: {0}")]
    Invalid(String),
    /// Weight byte source failed or returned wrong bytes.
    #[error("weight source error: {0}")]
    Weights(String),
}

pub type Result<T> = std::result::Result<T, CudaError>;
