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
    /// Launch one matvec kernel (v1 or v2 variant) on host-built
    /// weights/x and download `y`. Shared by the smoke tests.
    #[allow(clippy::too_many_arguments)]
    fn run_matvec(
        &self,
        kernel: &str,
        weights: &[u8],
        x: &[f32],
        out_dim: u32,
        in_dim: u32,
        row_bytes: u32,
        geo: crate::kernels::LaunchGeometry,
    ) -> Result<Vec<f32>> {
        let func = self
            .function(kernel)
            .ok_or_else(|| CudaError::Driver(format!("{kernel} not loaded")))?;
        let mut d_weights = self
            .stream
            .alloc_zeros::<u8>(weights.len())
            .map_err(|e| CudaError::Driver(format!("alloc weights: {e:?}")))?;
        self.stream
            .memcpy_htod(weights, &mut d_weights)
            .map_err(|e| CudaError::Driver(format!("htod weights: {e:?}")))?;
        let mut d_x = self
            .stream
            .alloc_zeros::<f32>(x.len())
            .map_err(|e| CudaError::Driver(format!("alloc x: {e:?}")))?;
        self.stream
            .memcpy_htod(x, &mut d_x)
            .map_err(|e| CudaError::Driver(format!("htod x: {e:?}")))?;
        let mut d_y = self
            .stream
            .alloc_zeros::<f32>(out_dim as usize)
            .map_err(|e| CudaError::Driver(format!("alloc y: {e:?}")))?;
        let cfg = LaunchConfig {
            grid_dim: geo.grid,
            block_dim: geo.block,
            shared_mem_bytes: geo.shared_mem_bytes,
        };
        let (out_i, in_i, row_i) = (out_dim as i32, in_dim as i32, row_bytes as i32);
        // SAFETY: every matvec kernel (v1/v2, Q4_K/Q8_0) has
        // signature (const unsigned char*, const float*, float*,
        // int, int, int); callers size weights = out_dim*row_bytes,
        // x = in_dim, y = out_dim, and pass the matching geometry
        // (v1 warp/row or v2 rows-per-warp), so all accesses are
        // in bounds. Weight buffers are device allocations
        // (>= 16-byte aligned, as Q4_K v2 uint4 loads require).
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
                .map_err(|e| CudaError::Driver(format!("{kernel} launch: {e:?}")))?;
        }
        let mut y = vec![0.0f32; out_dim as usize];
        self.stream
            .memcpy_dtoh(&d_y, &mut y)
            .map_err(|e| CudaError::Driver(format!("dtoh y: {e:?}")))?;
        Ok(y)
    }

    /// Matvec v2 known-answer gate (Track C): every RPW variant of
    /// both quants must reproduce v1 exactly on constructed rows.
    /// Q8_0: 5 rows (odd, exercises the row guard at r2/r4),
    /// in_dim 64, row r has scale 0.5*(r+1) in both blocks and qs
    /// all 1, x = ones -> y[r] = 64 * 0.5*(r+1) = 32*(r+1).
    /// Q4_K: 5 rows, in_dim 256 (one superblock), d = 1, dmin = 0,
    /// every sub-block scale 1 / min 0 (scales[0..4] = 1,
    /// scales[8..12] = 0x01; see get_scale_min_k4 packing), qs
    /// bytes 0x11 (every nibble 1), x = ones -> y[r] = 256.
    /// UNTESTED ON HARDWARE in the dev VM (no GPU); this is the
    /// first thing to run on the L4 before any v2 A/B bench.
    pub fn smoke_matvec_v2(&self) -> Result<()> {
        use crate::kernels::{geometry, q4_k_row_bytes};
        // Q8_0.
        let (out_dim, in_dim) = (5u32, 64u32);
        let row_bytes = q8_0_row_bytes(in_dim);
        let mut weights = vec![0u8; (out_dim * row_bytes) as usize];
        for r in 0..out_dim as usize {
            // f16 0.5, 1.0, 1.5, 2.0, 2.5.
            let scale_bits = [0x3800u16, 0x3c00, 0x3e00, 0x4000, 0x4100][r];
            for b in 0..2usize {
                let blk = r * row_bytes as usize + b * 34;
                weights[blk] = (scale_bits & 0xff) as u8;
                weights[blk + 1] = (scale_bits >> 8) as u8;
                weights[blk + 2..blk + 34].fill(1);
            }
        }
        let x = vec![1.0f32; in_dim as usize];
        let want: Vec<f32> = (0..out_dim).map(|r| 32.0 * (r + 1) as f32).collect();
        let y1 = self.run_matvec(
            "dequant_matvec_q8_0",
            &weights,
            &x,
            out_dim,
            in_dim,
            row_bytes,
            geometry::matvec_launch(out_dim),
        )?;
        if y1 != want {
            return Err(CudaError::Driver(format!(
                "q8 v1 smoke: expected {want:?}, got {y1:?}"
            )));
        }
        for rpw in [1u32, 2, 4] {
            let kernel = format!("dequant_matvec_q8_0_v2_r{rpw}");
            let y = self.run_matvec(
                &kernel,
                &weights,
                &x,
                out_dim,
                in_dim,
                row_bytes,
                geometry::matvec_launch_v2(out_dim, rpw),
            )?;
            if y != want {
                return Err(CudaError::Driver(format!(
                    "{kernel} smoke: expected {want:?}, got {y:?}"
                )));
            }
        }
        // Q4_K.
        let (out_dim, in_dim) = (5u32, 256u32);
        let row_bytes = q4_k_row_bytes(in_dim);
        let mut weights = vec![0u8; (out_dim * row_bytes) as usize];
        for r in 0..out_dim as usize {
            let sb = r * row_bytes as usize;
            weights[sb] = 0x00; // d = 1.0 (0x3c00 LE)
            weights[sb + 1] = 0x3c;
            // dmin = 0 (bytes sb+2..sb+4 already zero).
            weights[sb + 4..sb + 8].fill(1); // scales[0..4]: sc=1, j<4
            weights[sb + 12..sb + 16].fill(0x01); // scales[8..12]: sc=1, j>=4
            weights[sb + 16..sb + 144].fill(0x11); // every nibble 1
        }
        let x = vec![1.0f32; in_dim as usize];
        let want = vec![256.0f32; out_dim as usize];
        let y1 = self.run_matvec(
            "dequant_matvec_q4_k",
            &weights,
            &x,
            out_dim,
            in_dim,
            row_bytes,
            geometry::matvec_launch(out_dim),
        )?;
        if y1 != want {
            return Err(CudaError::Driver(format!(
                "q4_k v1 smoke: expected {want:?}, got {y1:?}"
            )));
        }
        for rpw in [1u32, 2, 4] {
            let kernel = format!("dequant_matvec_q4_k_v2_r{rpw}");
            let y = self.run_matvec(
                &kernel,
                &weights,
                &x,
                out_dim,
                in_dim,
                row_bytes,
                geometry::matvec_launch_v2(out_dim, rpw),
            )?;
            if y != want {
                return Err(CudaError::Driver(format!(
                    "{kernel} smoke: expected {want:?}, got {y:?}"
                )));
            }
        }
        Ok(())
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
                backend.smoke_matvec_v2().expect("matvec v2 smoke on GPU");
            }
            Err(CudaError::Unavailable(_)) | Err(CudaError::Compile(_)) => {}
            Err(e) => panic!("unexpected CUDA error: {e}"),
        }
    }
}
