//! cudarc device layer (feature `cuda`): NVRTC-compile the kernel
//! module, load entry points, launch the Q8_0 matvec smoke test.
//!
//! Pattern adapted from the user's chatterbox-rs CUDA backend (inline
//! CUDA source compiled by NVRTC at backend creation, `catch_unwind`
//! around construction because cudarc's dynamic loader panics instead of
//! erroring when `libcuda` is absent).
//!
//! COMPILE-CHECKED ONLY / UNTESTED ON HARDWARE: no NVIDIA GPU or libcuda
//! exists in the dev VM, so [`CudaBackend::new`] has only ever taken the
//! graceful-error path here. [`CudaBackend::smoke_q8_matvec`] is written
//! to run on real hardware and verify a known answer; until then it is
//! type-checked, not executed.

use std::sync::Arc;

use cudarc::driver::{
    CudaContext, CudaFunction, CudaModule, CudaStream, LaunchConfig, PushKernelArg,
};
use cudarc::nvrtc::compile_ptx;

use crate::kernels::{geometry, module_source, q8_0_row_bytes, ALL_KERNELS};
use crate::{CudaError, Result};

/// CUDA device + NVRTC-compiled kernel module + loaded entry points.
pub struct CudaBackend {
    pub context: Arc<CudaContext>,
    pub stream: Arc<CudaStream>,
    pub module: Arc<CudaModule>,
    functions: Vec<(&'static str, CudaFunction)>,
    pub ordinal: usize,
}

impl CudaBackend {
    /// Open CUDA device `ordinal`, NVRTC-compile [`module_source`], and
    /// load every entry point in [`ALL_KERNELS`]. Fails cleanly (no
    /// panic) when no GPU / libcuda / libnvrtc is present.
    pub fn new(ordinal: usize) -> Result<Self> {
        // cudarc's dynamic loader panics ("Unable to dynamically load
        // the \"cuda\" shared library") when libcuda is missing instead
        // of returning an error — catch it to keep the clean-failure
        // contract (chatterbox-rs lesson).
        match std::panic::catch_unwind(|| Self::try_new(ordinal)) {
            Ok(r) => r,
            Err(_) => Err(CudaError::Unavailable(format!(
                "cudarc device {ordinal}: libcuda could not be loaded \
                 (no NVIDIA driver installed?)"
            ))),
        }
    }

    fn try_new(ordinal: usize) -> Result<Self> {
        let context = CudaContext::new(ordinal)
            .map_err(|e| CudaError::Unavailable(format!("cudarc device {ordinal}: {e:?}")))?;
        let stream = context.default_stream();
        let ptx = compile_ptx(module_source()).map_err(|e| CudaError::Compile(format!("{e:?}")))?;
        let module = context
            .load_module(ptx)
            .map_err(|e| CudaError::Driver(format!("load_module: {e:?}")))?;
        let mut functions = Vec::with_capacity(ALL_KERNELS.len());
        for kernel in ALL_KERNELS {
            let func = module.load_function(kernel.entry_point).map_err(|e| {
                CudaError::Driver(format!("load_function {}: {e:?}", kernel.entry_point))
            })?;
            functions.push((kernel.name, func));
        }
        Ok(Self {
            context,
            stream,
            module,
            functions,
            ordinal,
        })
    }

    /// Loaded entry point by kernel name.
    pub fn function(&self, name: &str) -> Option<&CudaFunction> {
        self.functions
            .iter()
            .find(|(n, _)| *n == name)
            .map(|(_, f)| f)
    }

    /// Launch `dequant_matvec_q8_0` on a known-answer case and verify:
    /// out_dim = 2, in_dim = 32 (one Q8_0 block per row), x = all ones;
    /// row 0: scale 1.0, qs all 1 -> y[0] = 32;
    /// row 1: scale 0.5, qs all 2 -> y[1] = 32.
    /// Returns the downloaded `y`. UNTESTED ON HARDWARE (see module docs).
    pub fn smoke_q8_matvec(&self) -> Result<Vec<f32>> {
        let func = self
            .function("dequant_matvec_q8_0")
            .ok_or_else(|| CudaError::Driver("dequant_matvec_q8_0 not loaded".into()))?;
        let (out_dim, in_dim) = (2u32, 32u32);
        let row_bytes = q8_0_row_bytes(in_dim);
        // f16 bit patterns: 1.0 = 0x3c00, 0.5 = 0x3800 (little-endian).
        let mut weights = vec![0u8; (out_dim * row_bytes) as usize];
        weights[0] = 0x00;
        weights[1] = 0x3c;
        weights[2..34].fill(1);
        weights[34] = 0x00;
        weights[35] = 0x38;
        weights[36..68].fill(2);
        let x = vec![1.0f32; in_dim as usize];

        let mut d_weights = self
            .stream
            .alloc_zeros::<u8>(weights.len())
            .map_err(|e| CudaError::Driver(format!("alloc weights: {e:?}")))?;
        self.stream
            .memcpy_htod(&weights, &mut d_weights)
            .map_err(|e| CudaError::Driver(format!("htod weights: {e:?}")))?;
        let mut d_x = self
            .stream
            .alloc_zeros::<f32>(x.len())
            .map_err(|e| CudaError::Driver(format!("alloc x: {e:?}")))?;
        self.stream
            .memcpy_htod(&x, &mut d_x)
            .map_err(|e| CudaError::Driver(format!("htod x: {e:?}")))?;
        let mut d_y = self
            .stream
            .alloc_zeros::<f32>(out_dim as usize)
            .map_err(|e| CudaError::Driver(format!("alloc y: {e:?}")))?;

        let geo = geometry::matvec_launch(out_dim);
        let cfg = LaunchConfig {
            grid_dim: geo.grid,
            block_dim: geo.block,
            shared_mem_bytes: geo.shared_mem_bytes,
        };
        let (out_i, in_i, row_i) = (out_dim as i32, in_dim as i32, row_bytes as i32);
        // SAFETY: `func` is `dequant_matvec_q8_0` with signature
        // (const unsigned char*, const float*, float*, int, int, int);
        // d_weights holds out_dim*row_bytes bytes, d_x holds in_dim f32,
        // d_y holds out_dim f32, and the grid is one block per row, so
        // every access is in bounds.
        unsafe {
            self.stream
                .launch_builder(func)
                .arg(&d_weights)
                .arg(&d_x)
                .arg(&mut d_y)
                .arg(&out_i)
                .arg(&in_i)
                .arg(&row_i)
                .launch(cfg)
                .map_err(|e| CudaError::Driver(format!("q8 matvec launch: {e:?}")))?;
        }
        let mut y = vec![0.0f32; out_dim as usize];
        self.stream
            .memcpy_dtoh(&d_y, &mut y)
            .map_err(|e| CudaError::Driver(format!("dtoh y: {e:?}")))?;
        if y.iter().any(|v| (v - 32.0).abs() > 1e-4) {
            return Err(CudaError::Driver(format!(
                "q8 matvec smoke: expected [32, 32], got {y:?}"
            )));
        }
        Ok(y)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Without a GPU this must be a graceful Err; with one, the smoke
    /// kernel must produce the known answer. Compile-checked only in
    /// the dev VM — the Err path is what runs there.
    #[test]
    fn cuda_smoke_is_graceful_without_gpu() {
        match CudaBackend::new(0) {
            Ok(backend) => {
                let y = backend.smoke_q8_matvec().expect("smoke on GPU");
                assert_eq!(y.len(), 2);
            }
            Err(CudaError::Unavailable(_)) | Err(CudaError::Compile(_)) => {}
            Err(e) => panic!("unexpected CUDA error: {e}"),
        }
    }
}
