//! Real wgpu device init + pipeline creation (feature `wgpu`).
//!
//! Adapted from the user's chatterbox-rs `WgpuBackend` constructor
//! (instance -> high-performance adapter -> device -> compute pipelines
//! from WGSL strings). Differences for Moshi: pipelines are created for
//! the decode kernel set in [`crate::shaders`], and the subgroup Q4_K
//! variant is only created when the adapter exposes `Features::SUBGROUP`
//! (requested in `required_features` when present).
//!
//! v0.2 adds the forward wiring in [`crate::gpu_forward`], built on
//! this device/pipeline layer. The dev VM has no GPU adapter, so
//! [`smoke`] returning [`WgpuError::NoAdapter`] gracefully is the path
//! exercised there; the same code runs for real on GPU hardware.

use crate::forward::ForwardConfig;
use crate::plan::GpuForwardOptions;
use crate::shaders::{KernelShader, ALL_KERNELS};
use crate::shard_upload::{assess_capability, CapabilityLimits, CapabilityReport};
use crate::{Result, WgpuError};

/// True when this environment can create a wgpu instance at all.
/// On wasm32, wgpu's WebGPU backend **panics** inside
/// `Instance::new` when `navigator.gpu` is absent (verified in
/// Node: `RuntimeError: unreachable` from the wgpu dispatch
/// layer), so every entry point checks first and fails closed
/// with a named reason instead of trapping the tab/worker.
pub fn webgpu_available() -> bool {
    #[cfg(target_arch = "wasm32")]
    {
        let global = js_sys::global();
        let navigator = match js_sys::Reflect::get(&global, &"navigator".into()) {
            Ok(n) if !n.is_undefined() && !n.is_null() => n,
            _ => return false,
        };
        match js_sys::Reflect::get(&navigator, &"gpu".into()) {
            Ok(gpu) => !gpu.is_undefined() && !gpu.is_null(),
            Err(_) => false,
        }
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        true
    }
}

/// What [`smoke`] / [`WgpuBackend::new_async`] found and built.
#[derive(Debug, Clone)]
pub struct SmokeReport {
    pub adapter_name: String,
    pub backend: String,
    pub subgroups: bool,
    /// True if `Features::TIMESTAMP_QUERY` was enabled (per-stage GPU
    /// timing in the forward step).
    pub timestamps: bool,
    /// Pipelines successfully created, by kernel name.
    pub pipelines: Vec<&'static str>,
}

/// wgpu device + queue + one compute pipeline per kernel.
/// Pipeline lookup is by kernel name (see [`crate::shaders::ALL_KERNELS`]).
pub struct WgpuBackend {
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
    pub adapter_name: String,
    pub backend: String,
    /// True if `Features::SUBGROUP` was enabled on the device; gates the
    /// subgroup Q4_K matvec variant.
    pub subgroups: bool,
    /// True if `Features::TIMESTAMP_QUERY` was enabled on the device.
    pub timestamps: bool,
    /// Adapter limits, requested in full at device creation (the
    /// forward pass checks buffer sizes against these).
    pub limits: wgpu::Limits,
    pipelines: Vec<(&'static str, wgpu::ComputePipeline)>,
}

impl WgpuBackend {
    /// Async constructor (browser + desktop). On native targets callers
    /// may block with [`Self::new_blocking`]; on wasm32 await from JS.
    pub async fn new_async() -> Result<Self> {
        if !webgpu_available() {
            return Err(WgpuError::NoAdapter(
                "navigator.gpu is absent (WebGPU not available in this browser)".into(),
            ));
        }
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
            backends: wgpu::Backends::all(),
            flags: wgpu::InstanceFlags::default(),
            memory_budget_thresholds: wgpu::MemoryBudgetThresholds::default(),
            backend_options: wgpu::BackendOptions::default(),
            display: None,
        });
        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                compatible_surface: None,
                force_fallback_adapter: false,
                apply_limit_buckets: false,
            })
            .await
            .map_err(|e| WgpuError::NoAdapter(format!("{e:?}")))?;
        let info = adapter.get_info();
        let subgroups = adapter.features().contains(wgpu::Features::SUBGROUP);
        let timestamps = adapter.features().contains(wgpu::Features::TIMESTAMP_QUERY);
        let mut required_features = wgpu::Features::empty();
        if subgroups {
            required_features |= wgpu::Features::SUBGROUP;
        }
        if timestamps {
            required_features |= wgpu::Features::TIMESTAMP_QUERY;
        }
        // Request the adapter's full limits: default WebGPU limits cap
        // storage bindings at 128 MiB, below real embedding tables and
        // some weight buffers. The forward pass validates every buffer
        // against these limits and errors clearly instead of relying on
        // wgpu validation failures.
        let limits = adapter.limits();
        let (device, queue) = adapter
            .request_device(&wgpu::DeviceDescriptor {
                label: Some("moshi-backend-wgpu"),
                required_features,
                required_limits: limits.clone(),
                ..Default::default()
            })
            .await
            .map_err(|e| WgpuError::DeviceRequest(format!("{e:?}")))?;

        let mut pipelines = Vec::new();
        for kernel in ALL_KERNELS {
            if kernel.requires_subgroups && !subgroups {
                continue;
            }
            pipelines.push((kernel.name, make_pipeline(&device, kernel)));
        }

        Ok(Self {
            device,
            queue,
            adapter_name: info.name,
            backend: format!("{:?}", info.backend),
            subgroups,
            timestamps,
            limits,
            pipelines,
        })
    }

    /// Blocking constructor for native targets.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn new_blocking() -> Result<Self> {
        pollster::block_on(Self::new_async())
    }

    /// Pipeline for a kernel name from [`crate::shaders::ALL_KERNELS`],
    /// or `None` for the subgroup variant on a non-subgroup adapter.
    pub fn pipeline(&self, name: &str) -> Option<&wgpu::ComputePipeline> {
        self.pipelines
            .iter()
            .find(|(n, _)| *n == name)
            .map(|(_, p)| p)
    }

    pub fn report(&self) -> SmokeReport {
        SmokeReport {
            adapter_name: self.adapter_name.clone(),
            backend: self.backend.clone(),
            subgroups: self.subgroups,
            timestamps: self.timestamps,
            pipelines: self.pipelines.iter().map(|(n, _)| *n).collect(),
        }
    }
}

fn make_pipeline(device: &wgpu::Device, kernel: &KernelShader) -> wgpu::ComputePipeline {
    // Browser WebGPU requires `enable subgroups;` in the shader text;
    // naga 30 cannot parse that directive yet (wgpu#5555) and wgpu-native
    // does not need it, so the stored source omits it and we prepend it
    // only on wasm32.
    let source: std::borrow::Cow<'_, str> =
        if kernel.requires_subgroups && cfg!(target_arch = "wasm32") {
            format!("enable subgroups;\n{}", kernel.source).into()
        } else {
            kernel.source.into()
        };
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some(kernel.name),
        source: wgpu::ShaderSource::Wgsl(source),
    });
    device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some(kernel.name),
        layout: None,
        module: &module,
        entry_point: Some(kernel.entry_point),
        compilation_options: wgpu::PipelineCompilationOptions::default(),
        cache: None,
    })
}

impl From<&wgpu::Limits> for CapabilityLimits {
    fn from(l: &wgpu::Limits) -> Self {
        Self {
            max_buffer_size: l.max_buffer_size,
            max_storage_buffer_binding_size: l.max_storage_buffer_binding_size,
            max_storage_buffers_per_shader_stage: l.max_storage_buffers_per_shader_stage,
            max_compute_workgroups_per_dimension: l.max_compute_workgroups_per_dimension,
            max_compute_workgroup_size_x: l.max_compute_workgroup_size_x,
            max_uniform_buffer_binding_size: l.max_uniform_buffer_binding_size,
        }
    }
}

/// Probe adapter capability for `config` without creating a device
/// or allocating anything: request an adapter (WebGPU in the
/// browser, native backends on desktop) and assess its limits.
/// Never errors — no adapter is a `supported: false` report with
/// the reason, which is what the browser UI displays.
pub async fn probe_capability(
    config: &ForwardConfig,
    options: GpuForwardOptions,
) -> CapabilityReport {
    if !webgpu_available() {
        return assess_capability(config, options, None);
    }
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
        backends: wgpu::Backends::all(),
        flags: wgpu::InstanceFlags::default(),
        memory_budget_thresholds: wgpu::MemoryBudgetThresholds::default(),
        backend_options: wgpu::BackendOptions::default(),
        display: None,
    });
    match instance
        .request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: None,
            force_fallback_adapter: false,
            apply_limit_buckets: false,
        })
        .await
    {
        Ok(adapter) => {
            let info = adapter.get_info();
            let name = if info.name.is_empty() {
                format!("{:?}", info.backend)
            } else {
                info.name
            };
            assess_capability(
                config,
                options,
                Some((&name, CapabilityLimits::from(&adapter.limits()))),
            )
        }
        Err(_) => assess_capability(config, options, None),
    }
}

/// Headless smoke check: init a device and create every pipeline the
/// adapter supports (at minimum `dequant_matvec_q8_0` + `rms_norm`).
/// Returns `Err(WgpuError::NoAdapter)` — never panics — when no adapter
/// exists, so CI / GPU-less VMs can call it unconditionally.
pub async fn smoke() -> Result<SmokeReport> {
    let backend = WgpuBackend::new_async().await?;
    let report = backend.report();
    for required in ["dequant_matvec_q8_0", "rms_norm"] {
        if !report.pipelines.contains(&required) {
            return Err(WgpuError::DeviceRequest(format!(
                "pipeline {required} was not created"
            )));
        }
    }
    Ok(report)
}

/// Blocking [`smoke`] for native targets.
#[cfg(not(target_arch = "wasm32"))]
pub fn smoke_blocking() -> Result<SmokeReport> {
    pollster::block_on(smoke())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// On a GPU-less machine this must be a graceful Err, not a panic;
    /// on a GPU machine it must report the required pipelines. Either
    /// outcome passes — the point is the contract.
    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn smoke_is_graceful_without_adapter() {
        match smoke_blocking() {
            Ok(report) => {
                assert!(report.pipelines.contains(&"dequant_matvec_q8_0"));
                assert!(report.pipelines.contains(&"rms_norm"));
                if !report.subgroups {
                    assert!(!report.pipelines.contains(&"dequant_matvec_q4_k_subgroup"));
                }
            }
            Err(WgpuError::NoAdapter(_)) => {}
            Err(e) => panic!("unexpected smoke error: {e}"),
        }
    }
}
