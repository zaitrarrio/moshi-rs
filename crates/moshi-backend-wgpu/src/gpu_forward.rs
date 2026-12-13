//! GPU temporal+depth forward step (feature `wgpu`): the kernels in
//! [`crate::shaders`] wired into one frame step, encoded as **one
//! command-buffer submission** (two compute passes — temporal, then
//! depth — so GPU timestamps can split the stages; still one submit).
//!
//! Construction uploads synthetic weights ([`SyntheticWeights`]) once
//! and prebuilds every bind group for the whole frame: the dispatch
//! list is static for a given config, so a step only updates the input
//! tokens + three dynamic uniform slots per temporal layer (RoPE
//! position, KV slot, attention window), encodes the prebuilt sites,
//! copies tokens (and optionally logits) to a staging buffer, submits
//! once, and maps the staging buffer for readback.
//!
//! The depth chain never leaves the GPU between codebook steps: the
//! text `argmax` writes token slot 0, slice 0's `embed_add` reads it,
//! slice k's `argmax` writes slot k+1, and so on — the sts-web
//! one-submit lesson (their framework path created ~150 command
//! buffers per frame; see `docs/WGPU-FORWARD.md`).
//!
//! Same code on desktop (Metal/Vulkan/DX12) and browser (WebGPU):
//! [`GpuForward::step_async`] is the portable entry point;
//! `step_blocking` exists only off-wasm. Nothing here has run on GPU
//! hardware in the dev VM (no adapter); correctness tests skip
//! gracefully there and run for real on GPU machines.

use std::sync::{Arc, Mutex};
use std::task::{Poll, Waker};

use crate::depth::QuantKind;
use crate::device::WgpuBackend;
use crate::forward::{
    BlockWeightsQ, ForwardConfig, FrameInput, FrameOutput, QuantMatrix, StepOptions, StepStats,
    SyntheticWeights, RMS_EPS,
};
use crate::{geometry, Result, WgpuError};

/// One prebuilt dispatch: pipeline + bind group + geometry, in frame
/// order. Built once at construction; a step just replays the list.
struct Site {
    pipeline: wgpu::ComputePipeline,
    bind_group: wgpu::BindGroup,
    workgroups: (u32, u32, u32),
    #[allow(dead_code)] // kept for tracing/debug dumps
    label: &'static str,
}

/// Byte offsets of one temporal layer's dynamic uniform slots inside
/// the dynamic uniform arena (updated per frame).
#[derive(Clone, Copy)]
struct DynamicSlots {
    rope: usize,
    kv_write: usize,
    attention: usize,
}

/// Staging-buffer readback layout (256B-aligned sections):
/// `[tokens][timestamps][text_logits][depth_logits]`.
#[derive(Clone, Copy)]
struct StagingLayout {
    tokens_off: u64,
    tokens_len: u64,
    ts_off: u64,
    text_logits_off: u64,
    depth_logits_off: u64,
    total: u64,
}

fn align256(n: u64) -> u64 {
    n.div_ceil(256) * 256
}

fn f32_bytes(xs: &[f32]) -> Vec<u8> {
    xs.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn u32_bytes(xs: &[u32]) -> Vec<u8> {
    xs.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn pad4(mut bytes: Vec<u8>) -> Vec<u8> {
    while !bytes.len().is_multiple_of(4) {
        bytes.push(0);
    }
    bytes
}

/// Builder that accumulates buffers/sites/uniform arenas against a
/// borrowed backend; [`GpuForward::with_backend`] then takes ownership
/// of the backend plus the built parts.
struct Builder<'a> {
    backend: &'a WgpuBackend,
    config: ForwardConfig,
    buffers: Vec<wgpu::Buffer>,
    sites: Vec<Site>,
    static_arena: wgpu::Buffer,
    dynamic_arena: wgpu::Buffer,
    static_cpu: Vec<u8>,
    static_next: usize,
    dynamic_cpu: Vec<u8>,
    stride: usize,
    matvec_pipeline: &'static str,
}

impl<'a> Builder<'a> {
    fn new(backend: &'a WgpuBackend, config: ForwardConfig) -> Self {
        // Uniform binding offsets must be multiples of
        // min_uniform_buffer_offset_alignment (256 under default
        // limits); one slot per dispatch site.
        let stride = (backend.limits.min_uniform_buffer_offset_alignment as usize).max(64);
        let dynamic_sites = 3 * config.temporal.num_layers;
        let static_sites = config.total_dispatches() - dynamic_sites;
        let make_arena = |label: &str, sites: usize| {
            backend.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: (sites * stride).max(stride) as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        };
        let matvec_pipeline = match (config.quant, backend.subgroups) {
            (QuantKind::Q8_0, _) => "dequant_matvec_q8_0",
            (QuantKind::Q4_K, true) => "dequant_matvec_q4_k_subgroup",
            (QuantKind::Q4_K, false) => "dequant_matvec_q4_k",
        };
        Self {
            backend,
            config,
            buffers: Vec::new(),
            sites: Vec::with_capacity(config.total_dispatches()),
            static_arena: make_arena("uniforms-static", static_sites),
            dynamic_arena: make_arena("uniforms-dynamic", dynamic_sites),
            static_cpu: vec![0u8; static_sites * stride],
            static_next: 0,
            dynamic_cpu: vec![0u8; dynamic_sites * stride],
            stride,
            matvec_pipeline,
        }
    }

    /// Create a buffer, optionally uploading `data` (length must be a
    /// multiple of 4; padded by callers). Validates against adapter
    /// limits and errors clearly instead of tripping wgpu validation.
    fn buffer(
        &mut self,
        label: &str,
        size: u64,
        usage: wgpu::BufferUsages,
        data: Option<&[u8]>,
    ) -> Result<wgpu::Buffer> {
        let limits = &self.backend.limits;
        if size > limits.max_buffer_size {
            return Err(WgpuError::BufferTooLarge(format!(
                "{label}: {size} B exceeds max_buffer_size {} B",
                limits.max_buffer_size
            )));
        }
        if usage.contains(wgpu::BufferUsages::STORAGE)
            && size > limits.max_storage_buffer_binding_size
        {
            return Err(WgpuError::BufferTooLarge(format!(
                "{label}: {size} B exceeds max_storage_buffer_binding_size {} B \
                 (embedding tables / weight buffers this large need sharding)",
                limits.max_storage_buffer_binding_size
            )));
        }
        let buf = self.backend.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size: size.max(4),
            usage,
            mapped_at_creation: false,
        });
        if let Some(data) = data {
            debug_assert!(data.len().is_multiple_of(4));
            self.backend.queue.write_buffer(&buf, 0, data);
        }
        self.buffers.push(buf.clone());
        Ok(buf)
    }

    fn storage(&mut self, label: &str, data: &[u8]) -> Result<wgpu::Buffer> {
        self.buffer(
            label,
            data.len() as u64,
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            Some(data),
        )
    }

    fn scratch(&mut self, label: &str, elems: usize) -> Result<wgpu::Buffer> {
        self.buffer(label, (elems * 4) as u64, wgpu::BufferUsages::STORAGE, None)
    }

    fn quant_buffer(&mut self, label: &str, m: &QuantMatrix) -> Result<wgpu::Buffer> {
        self.storage(label, &pad4(m.bytes.clone()))
    }

    /// Allocate a static uniform slot holding `words`; returns the
    /// bind-group entry triple `(buffer, offset, size)`.
    fn static_params(&mut self, words: &[u32]) -> (wgpu::Buffer, u64, u64) {
        let off = self.static_next * self.stride;
        self.static_next += 1;
        assert!(
            off + words.len() * 4 <= self.static_cpu.len(),
            "static uniform arena exhausted (dispatch count mismatch)"
        );
        for (i, w) in words.iter().enumerate() {
            self.static_cpu[off + i * 4..off + i * 4 + 4].copy_from_slice(&w.to_le_bytes());
        }
        (
            self.static_arena.clone(),
            off as u64,
            (words.len() * 4) as u64,
        )
    }

    fn site(
        &mut self,
        pipeline_name: &str,
        label: &'static str,
        workgroups: (u32, u32, u32),
        entries: Vec<(u32, wgpu::Buffer, u64, u64)>,
    ) {
        let pipeline = self
            .backend
            .pipeline(pipeline_name)
            .unwrap_or_else(|| panic!("pipeline {pipeline_name} not created"))
            .clone();
        let layout = pipeline.get_bind_group_layout(0);
        let bind_entries: Vec<wgpu::BindGroupEntry> = entries
            .iter()
            .map(|(binding, buffer, offset, size)| wgpu::BindGroupEntry {
                binding: *binding,
                resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                    buffer,
                    offset: *offset,
                    size: wgpu::BufferSize::new(*size),
                }),
            })
            .collect();
        let bind_group = self
            .backend
            .device
            .create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(label),
                layout: &layout,
                entries: &bind_entries,
            });
        self.sites.push(Site {
            pipeline,
            bind_group,
            workgroups,
            label,
        });
    }

    #[allow(clippy::too_many_arguments)]
    fn matvec_site(
        &mut self,
        label: &'static str,
        weights: &wgpu::Buffer,
        m: &QuantMatrix,
        x: &wgpu::Buffer,
        y: &wgpu::Buffer,
        x_off: u32,
        y_off: u32,
    ) {
        let params = self.static_params(&[
            m.rows as u32,
            m.cols as u32,
            m.row_bytes(self.config.quant) as u32,
            x_off,
            y_off,
            0,
            0,
            0,
        ]);
        self.site(
            self.matvec_pipeline,
            label,
            geometry::matvec_workgroups(m.rows as u32),
            vec![
                (0, weights.clone(), 0, weights.size()),
                (1, x.clone(), 0, x.size()),
                (2, y.clone(), 0, y.size()),
                (3, params.0, params.1, params.2),
            ],
        );
    }

    fn rms_site(
        &mut self,
        label: &'static str,
        x: &wgpu::Buffer,
        gamma: &wgpu::Buffer,
        y: &wgpu::Buffer,
        dim: usize,
    ) {
        let params = self.static_params(&[1, dim as u32, RMS_EPS.to_bits(), 0, 0, 0, 0, 0]);
        self.site(
            "rms_norm",
            label,
            geometry::rms_norm_workgroups(1),
            vec![
                (0, x.clone(), 0, x.size()),
                (1, gamma.clone(), 0, gamma.size()),
                (2, y.clone(), 0, y.size()),
                (3, params.0, params.1, params.2),
            ],
        );
    }

    fn residual_site(
        &mut self,
        label: &'static str,
        a: &wgpu::Buffer,
        b: &wgpu::Buffer,
        out: &wgpu::Buffer,
        n: usize,
    ) {
        let params = self.static_params(&[n as u32, 0, 0, 0]);
        self.site(
            "residual_add",
            label,
            geometry::elementwise_workgroups(n as u32),
            vec![
                (0, a.clone(), 0, a.size()),
                (1, b.clone(), 0, b.size()),
                (2, out.clone(), 0, out.size()),
                (3, params.0, params.1, params.2),
            ],
        );
    }

    /// One transformer block's sites (11 depth / 12 temporal with
    /// RoPE). `dynamic` is `Some` for temporal layers (per-frame
    /// uniforms), `None` for depth (slot/seq_len fixed per slice).
    #[allow(clippy::too_many_arguments)]
    fn block_sites(
        &mut self,
        block: &BlockWeightsQ,
        t: &moshi_core::TransformerConfig,
        x: &wgpu::Buffer,
        x_tmp: &wgpu::Buffer,
        normed: &wgpu::Buffer,
        qkv: &wgpu::Buffer,
        attn: &wgpu::Buffer,
        proj: &wgpu::Buffer,
        gate_up: &wgpu::Buffer,
        hidden: &wgpu::Buffer,
        k_cache: &wgpu::Buffer,
        v_cache: &wgpu::Buffer,
        dynamic: Option<DynamicSlots>,
        depth_slot: u32,
    ) -> Result<()> {
        let (d, ff) = (t.d_model, t.dim_feedforward);
        let attn_norm = self.storage("attn_norm", &f32_bytes(&block.attn_norm))?;
        let ffn_norm = self.storage("ffn_norm", &f32_bytes(&block.ffn_norm))?;
        let qkv_w = self.quant_buffer("qkv", &block.qkv)?;
        let wo_w = self.quant_buffer("wo", &block.wo)?;
        let gate_up_w = self.quant_buffer("gate_up", &block.gate_up)?;
        let down_w = self.quant_buffer("down", &block.down)?;

        self.rms_site("attn_norm", x, &attn_norm, normed, d);
        self.matvec_site("qkv", &qkv_w, &block.qkv, normed, qkv, 0, 0);

        let head_dim = t.head_dim() as u32;
        match dynamic {
            Some(slots) => {
                // RoPE over concatenated Q+K heads in the qkv buffer.
                self.site(
                    "rope_apply",
                    "rope_qk",
                    geometry::rope_workgroups(2 * t.num_heads as u32, head_dim),
                    vec![
                        (0, qkv.clone(), 0, qkv.size()),
                        (1, self.dynamic_arena.clone(), slots.rope as u64, 32),
                    ],
                );
                self.site(
                    "kv_write",
                    "kv_write",
                    geometry::elementwise_workgroups(d as u32),
                    vec![
                        (0, qkv.clone(), 0, qkv.size()),
                        (1, k_cache.clone(), 0, k_cache.size()),
                        (2, v_cache.clone(), 0, v_cache.size()),
                        (3, self.dynamic_arena.clone(), slots.kv_write as u64, 32),
                    ],
                );
                self.site(
                    "decode_attention",
                    "attention",
                    geometry::decode_attention_workgroups(t.num_heads as u32),
                    vec![
                        (0, qkv.clone(), 0, qkv.size()),
                        (1, k_cache.clone(), 0, k_cache.size()),
                        (2, v_cache.clone(), 0, v_cache.size()),
                        (3, attn.clone(), 0, attn.size()),
                        (4, self.dynamic_arena.clone(), slots.attention as u64, 32),
                    ],
                );
            }
            None => {
                let kv_params = self.static_params(&[
                    d as u32,
                    head_dim,
                    t.context as u32,
                    depth_slot,
                    d as u32,
                    (2 * d) as u32,
                    0,
                    0,
                ]);
                self.site(
                    "kv_write",
                    "kv_write",
                    geometry::elementwise_workgroups(d as u32),
                    vec![
                        (0, qkv.clone(), 0, qkv.size()),
                        (1, k_cache.clone(), 0, k_cache.size()),
                        (2, v_cache.clone(), 0, v_cache.size()),
                        (3, kv_params.0, kv_params.1, kv_params.2),
                    ],
                );
                let scale = 1.0 / (head_dim as f32).sqrt();
                let attn_params = self.static_params(&[
                    t.num_heads as u32,
                    head_dim,
                    t.context as u32,
                    depth_slot + 1, // seq_len grows per slice
                    0,              // start_pos: depth ring never wraps
                    scale.to_bits(),
                    0,
                    0,
                ]);
                self.site(
                    "decode_attention",
                    "attention",
                    geometry::decode_attention_workgroups(t.num_heads as u32),
                    vec![
                        (0, qkv.clone(), 0, qkv.size()),
                        (1, k_cache.clone(), 0, k_cache.size()),
                        (2, v_cache.clone(), 0, v_cache.size()),
                        (3, attn.clone(), 0, attn.size()),
                        (4, attn_params.0, attn_params.1, attn_params.2),
                    ],
                );
            }
        }

        self.matvec_site("attn_out", &wo_w, &block.wo, attn, proj, 0, 0);
        self.residual_site("residual_attn", x, proj, x_tmp, d);
        self.rms_site("ffn_norm", x_tmp, &ffn_norm, normed, d);
        self.matvec_site("gate_up", &gate_up_w, &block.gate_up, normed, gate_up, 0, 0);
        let silu_params = self.static_params(&[ff as u32, 0, ff as u32, 0]);
        self.site(
            "silu_mul",
            "silu_mul",
            geometry::elementwise_workgroups(ff as u32),
            vec![
                (0, gate_up.clone(), 0, gate_up.size()),
                (1, gate_up.clone(), 0, gate_up.size()),
                (2, hidden.clone(), 0, hidden.size()),
                (3, silu_params.0, silu_params.1, silu_params.2),
            ],
        );
        self.matvec_site("down", &down_w, &block.down, hidden, proj, 0, 0);
        self.residual_site("residual_ffn", x_tmp, proj, x, d);
        Ok(())
    }
}

/// GPU forward engine: synthetic (or, later, loader-supplied) weights
/// resident on device, one submission per frame step.
pub struct GpuForward {
    backend: WgpuBackend,
    config: ForwardConfig,
    // Keeps every weight/scratch/KV buffer alive; bind groups also
    // reference them, but explicit ownership documents the lifetime.
    _buffers: Vec<wgpu::Buffer>,
    sites: Vec<Site>,
    temporal_site_count: usize,
    // Static uniform arena: bind groups reference it; kept explicitly
    // so its lifetime does not rely on bind-group retention.
    _static_arena: wgpu::Buffer,
    dynamic_arena: wgpu::Buffer,
    dynamic_cpu: Vec<u8>,
    dynamic_slots: Vec<DynamicSlots>,
    input_tokens: wgpu::Buffer,
    token_out: wgpu::Buffer,
    text_logits: wgpu::Buffer,
    depth_logits: wgpu::Buffer,
    staging: wgpu::Buffer,
    layout: StagingLayout,
    timestamps: Option<(wgpu::QuerySet, wgpu::Buffer)>,
    position: usize,
}

impl GpuForward {
    /// Create a backend (adapter probe) and upload weights.
    /// `Err(WgpuError::NoAdapter)` on GPU-less machines — callers
    /// (CLI, tests) treat that as a graceful diagnostic, not a failure.
    pub async fn new_async(weights: &SyntheticWeights) -> Result<Self> {
        let backend = WgpuBackend::new_async().await?;
        Self::with_backend(backend, weights)
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub fn new_blocking(weights: &SyntheticWeights) -> Result<Self> {
        pollster::block_on(Self::new_async(weights))
    }

    /// Upload weights to an existing backend and prebuild the frame's
    /// dispatch list. Probing the adapter first (via
    /// [`WgpuBackend::new_blocking`]) lets callers skip synthetic
    /// weight generation entirely on GPU-less machines.
    pub fn with_backend(backend: WgpuBackend, weights: &SyntheticWeights) -> Result<Self> {
        let config = weights.config;
        config.validate().map_err(WgpuError::InvalidConfig)?;
        let (d, dd) = (config.temporal.d_model, config.depth.d_model);
        let (ff, dff) = (
            config.temporal.dim_feedforward,
            config.depth.dim_feedforward,
        );
        let cb = config.codebooks;

        let mut b = Builder::new(&backend, config);

        // ---- temporal embedding tables + token buffers ----
        let emb_tables = b.storage(
            "temporal_emb_tables",
            &f32_bytes(&weights.temporal_emb_tables),
        )?;
        let emb_offsets = b.storage(
            "temporal_emb_offsets",
            &u32_bytes(&weights.temporal_emb_offsets),
        )?;
        let input_tokens = b.buffer(
            "input_tokens",
            (config.num_streams() * 4) as u64,
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            None,
        )?;
        let token_out = b.buffer(
            "token_out",
            ((1 + cb) * 4) as u64,
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            None,
        )?;

        // ---- temporal scratch + KV rings ----
        let x = b.scratch("x", d)?;
        let x_tmp = b.scratch("x_tmp", d)?;
        let normed = b.scratch("normed", d)?;
        let qkv = b.scratch("qkv_out", 3 * d)?;
        let attn = b.scratch("attn_out", d)?;
        let proj = b.scratch("proj_out", d)?;
        let gate_up = b.scratch("gate_up_out", 2 * ff)?;
        let hidden = b.scratch("hidden", ff)?;
        let kv_elems = |t: &moshi_core::TransformerConfig| t.context * t.d_model;
        let mut temporal_kv = Vec::new();
        for _ in 0..config.temporal.num_layers {
            temporal_kv.push((
                b.scratch("temporal_k_cache", kv_elems(&config.temporal))?,
                b.scratch("temporal_v_cache", kv_elems(&config.temporal))?,
            ));
        }

        // ---- depth scratch + KV rings (shared across slices) ----
        let d_proj = b.scratch("depth_proj", dd)?;
        let h = b.scratch("depth_h", dd)?;
        let h_tmp = b.scratch("depth_h_tmp", dd)?;
        let d_normed = b.scratch("depth_normed", dd)?;
        let d_qkv = b.scratch("depth_qkv_out", 3 * dd)?;
        let d_attn = b.scratch("depth_attn_out", dd)?;
        let d_attn_out = b.scratch("depth_attn_proj", dd)?;
        let d_gate_up = b.scratch("depth_gate_up_out", 2 * dff)?;
        let d_hidden = b.scratch("depth_hidden", dff)?;
        let mut depth_kv = Vec::new();
        for _ in 0..config.depth.num_layers {
            depth_kv.push((
                b.scratch("depth_k_cache", kv_elems(&config.depth))?,
                b.scratch("depth_v_cache", kv_elems(&config.depth))?,
            ));
        }

        let text_logits = b.buffer(
            "text_logits",
            (config.text_out_vocab * 4) as u64,
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            None,
        )?;
        let depth_logits = b.buffer(
            "depth_logits",
            (cb * (config.audio_vocab - 1) * 4) as u64,
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            None,
        )?;

        // Dynamic uniform slots: 3 per temporal layer, in layer order.
        let stride = b.stride;
        let dynamic_slots: Vec<DynamicSlots> = (0..config.temporal.num_layers)
            .map(|l| DynamicSlots {
                rope: (3 * l) * stride,
                kv_write: (3 * l + 1) * stride,
                attention: (3 * l + 2) * stride,
            })
            .collect();

        // ---- temporal sites ----
        let embed_params = b.static_params(&[d as u32, config.num_streams() as u32, 0, 0]);
        b.site(
            "embed_sum_gather",
            "embed_sum",
            geometry::elementwise_workgroups(d as u32),
            vec![
                (1, x.clone(), 0, x.size()),
                (2, embed_params.0, embed_params.1, embed_params.2),
                (3, emb_tables.clone(), 0, emb_tables.size()),
                (4, input_tokens.clone(), 0, input_tokens.size()),
                (5, emb_offsets.clone(), 0, emb_offsets.size()),
            ],
        );
        for (layer, block) in weights.temporal_blocks.iter().enumerate() {
            let (k_cache, v_cache) = &temporal_kv[layer];
            b.block_sites(
                block,
                &config.temporal,
                &x,
                &x_tmp,
                &normed,
                &qkv,
                &attn,
                &proj,
                &gate_up,
                &hidden,
                k_cache,
                v_cache,
                Some(dynamic_slots[layer]),
                0,
            )?;
        }
        let out_norm = b.storage("out_norm", &f32_bytes(&weights.out_norm))?;
        b.rms_site("out_norm", &x, &out_norm, &normed, d);
        let text_head_w = b.quant_buffer("text_head", &weights.text_head)?;
        b.matvec_site(
            "text_head",
            &text_head_w,
            &weights.text_head,
            &normed,
            &text_logits,
            0,
            0,
        );
        let argmax_params = b.static_params(&[config.text_out_vocab as u32, 0, 0, 0]);
        b.site(
            "argmax",
            "text_argmax",
            geometry::argmax_workgroups(),
            vec![
                (0, text_logits.clone(), 0, text_logits.size()),
                (1, token_out.clone(), 0, token_out.size()),
                (2, argmax_params.0, argmax_params.1, argmax_params.2),
            ],
        );
        let temporal_site_count = b.sites.len();

        // ---- depth sites (the DepthScheduler plan, encoded) ----
        for (s, slice) in weights.depth_slices.iter().enumerate() {
            let linear_in_w = b.quant_buffer("depth_linear_in", &slice.linear_in)?;
            b.matvec_site(
                "linear_in",
                &linear_in_w,
                &slice.linear_in,
                &x,
                &d_proj,
                0,
                0,
            );
            let emb = b.storage("depth_emb", &f32_bytes(&slice.emb))?;
            let embed_add_params = b.static_params(&[dd as u32, s as u32, 0, 0]);
            b.site(
                "embed_add",
                "embed_add",
                geometry::elementwise_workgroups(dd as u32),
                vec![
                    (0, d_proj.clone(), 0, d_proj.size()),
                    (1, emb.clone(), 0, emb.size()),
                    (2, token_out.clone(), 0, token_out.size()),
                    (3, h.clone(), 0, h.size()),
                    (
                        4,
                        embed_add_params.0,
                        embed_add_params.1,
                        embed_add_params.2,
                    ),
                ],
            );
            for (layer, block) in slice.blocks.iter().enumerate() {
                let (k_cache, v_cache) = &depth_kv[layer];
                b.block_sites(
                    block,
                    &config.depth,
                    &h,
                    &h_tmp,
                    &d_normed,
                    &d_qkv,
                    &d_attn,
                    &d_attn_out,
                    &d_gate_up,
                    &d_hidden,
                    k_cache,
                    v_cache,
                    None,
                    s as u32,
                )?;
            }
            let linear_out_w = b.quant_buffer("depth_linear_out", &slice.linear_out)?;
            b.matvec_site(
                "output_head",
                &linear_out_w,
                &slice.linear_out,
                &h,
                &depth_logits,
                0,
                (s * (config.audio_vocab - 1)) as u32,
            );
            let argmax_params = b.static_params(&[
                (config.audio_vocab - 1) as u32,
                (s * (config.audio_vocab - 1)) as u32,
                (s + 1) as u32,
                0,
            ]);
            b.site(
                "argmax",
                "sample_argmax",
                geometry::argmax_workgroups(),
                vec![
                    (0, depth_logits.clone(), 0, depth_logits.size()),
                    (1, token_out.clone(), 0, token_out.size()),
                    (2, argmax_params.0, argmax_params.1, argmax_params.2),
                ],
            );
        }
        assert_eq!(
            b.sites.len(),
            config.total_dispatches(),
            "dispatch site count must match ForwardConfig accounting"
        );
        assert_eq!(
            b.static_next * b.stride,
            b.static_cpu.len(),
            "static uniform arena must be exactly filled"
        );

        // Upload static uniforms once.
        backend
            .queue
            .write_buffer(&b.static_arena, 0, &b.static_cpu);

        // ---- staging + timestamps ----
        let tokens_len = ((1 + cb) * 4) as u64;
        let layout = StagingLayout {
            tokens_off: 0,
            tokens_len,
            ts_off: align256(tokens_len),
            text_logits_off: align256(tokens_len) + 256,
            depth_logits_off: align256(tokens_len)
                + 256
                + align256((config.text_out_vocab * 4) as u64),
            total: align256(tokens_len)
                + 256
                + align256((config.text_out_vocab * 4) as u64)
                + align256((cb * (config.audio_vocab - 1) * 4) as u64),
        };
        let staging = backend.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("readback_staging"),
            size: layout.total,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let timestamps = if backend.timestamps {
            let query_set = backend.device.create_query_set(&wgpu::QuerySetDescriptor {
                label: Some("frame_timestamps"),
                ty: wgpu::QueryType::Timestamp,
                count: 4,
            });
            let ts_buffer = backend.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("timestamp_resolve"),
                size: 32,
                usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            });
            Some((query_set, ts_buffer))
        } else {
            None
        };

        let Builder {
            buffers,
            sites,
            static_arena,
            dynamic_arena,
            dynamic_cpu,
            ..
        } = b;
        Ok(Self {
            backend,
            config,
            _buffers: buffers,
            sites,
            temporal_site_count,
            _static_arena: static_arena,
            dynamic_arena,
            dynamic_cpu,
            dynamic_slots,
            input_tokens,
            token_out,
            text_logits,
            depth_logits,
            staging,
            layout,
            timestamps,
            position: 0,
        })
    }

    pub fn config(&self) -> &ForwardConfig {
        &self.config
    }

    pub fn backend(&self) -> &WgpuBackend {
        &self.backend
    }

    pub fn position(&self) -> usize {
        self.position
    }

    /// Reset streaming state. KV buffers need no clearing: the
    /// attention window (`seq_len`) gates reads and every slot is
    /// overwritten before it can be read again.
    pub fn reset(&mut self) {
        self.position = 0;
    }

    fn write_dynamic_uniforms(&mut self) {
        let cfg = self.config;
        let t = &cfg.temporal;
        let pos = self.position;
        let seq_len = (pos + 1).min(t.context);
        let start_pos = (pos + 1 - seq_len) % t.context;
        let slot = pos % t.context;
        let head_dim = t.head_dim() as u32;
        let scale = 1.0 / (head_dim as f32).sqrt();
        let rope_words = [
            2 * t.num_heads as u32,
            head_dim,
            pos as u32,
            t.rope_max_period.to_bits(),
            0,
            0,
            0,
            0,
        ];
        let kv_words = [
            t.d_model as u32,
            head_dim,
            t.context as u32,
            slot as u32,
            t.d_model as u32,
            (2 * t.d_model) as u32,
            0,
            0,
        ];
        let attn_words = [
            t.num_heads as u32,
            head_dim,
            t.context as u32,
            seq_len as u32,
            start_pos as u32,
            scale.to_bits(),
            0,
            0,
        ];
        for slots in &self.dynamic_slots {
            for (off, words) in [
                (slots.rope, &rope_words),
                (slots.kv_write, &kv_words),
                (slots.attention, &attn_words),
            ] {
                for (i, w) in words.iter().enumerate() {
                    self.dynamic_cpu[off + i * 4..off + i * 4 + 4]
                        .copy_from_slice(&w.to_le_bytes());
                }
            }
        }
    }

    /// One frame step: embed-sum -> temporal layers -> text argmax ->
    /// depth walk over all codebooks -> token readback, in **one**
    /// command-buffer submission. Greedy sampling only.
    pub async fn step_async(
        &mut self,
        input: &FrameInput,
        options: StepOptions,
    ) -> Result<FrameOutput> {
        let cfg = self.config;
        input.validate(&cfg).map_err(WgpuError::InvalidConfig)?;

        // Host uploads: stream tokens + dynamic uniforms (2 writes).
        let tokens = u32_bytes(&input.stream_tokens());
        self.backend
            .queue
            .write_buffer(&self.input_tokens, 0, &tokens);
        self.write_dynamic_uniforms();
        self.backend
            .queue
            .write_buffer(&self.dynamic_arena, 0, &self.dynamic_cpu);

        let mut encoder =
            self.backend
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("moshi_frame"),
                });
        // Temporal pass (timestamps 0..1), depth pass (2..3): two
        // passes, one submission.
        for (pass_idx, range) in [
            (0u32, 0..self.temporal_site_count),
            (1u32, self.temporal_site_count..self.sites.len()),
        ] {
            let timestamp_writes =
                self.timestamps
                    .as_ref()
                    .map(|(qs, _)| wgpu::ComputePassTimestampWrites {
                        query_set: qs,
                        beginning_of_pass_write_index: Some(pass_idx * 2),
                        end_of_pass_write_index: Some(pass_idx * 2 + 1),
                    });
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some(if pass_idx == 0 { "temporal" } else { "depth" }),
                timestamp_writes,
            });
            for site in &self.sites[range] {
                pass.set_pipeline(&site.pipeline);
                pass.set_bind_group(0, &site.bind_group, &[]);
                pass.dispatch_workgroups(site.workgroups.0, site.workgroups.1, site.workgroups.2);
            }
        }
        if let Some((qs, ts_buffer)) = &self.timestamps {
            encoder.resolve_query_set(qs, 0..4, ts_buffer, 0);
            encoder.copy_buffer_to_buffer(ts_buffer, 0, &self.staging, self.layout.ts_off, 32);
        }
        encoder.copy_buffer_to_buffer(
            &self.token_out,
            0,
            &self.staging,
            self.layout.tokens_off,
            self.layout.tokens_len,
        );
        if options.read_logits {
            encoder.copy_buffer_to_buffer(
                &self.text_logits,
                0,
                &self.staging,
                self.layout.text_logits_off,
                (cfg.text_out_vocab * 4) as u64,
            );
            encoder.copy_buffer_to_buffer(
                &self.depth_logits,
                0,
                &self.staging,
                self.layout.depth_logits_off,
                (cfg.codebooks * (cfg.audio_vocab - 1) * 4) as u64,
            );
        }
        let submission = self.backend.queue.submit([encoder.finish()]);
        // GPU state (KV ring) has advanced once submitted, even if
        // readback later fails.
        self.position += 1;

        let map_len = if options.read_logits {
            self.layout.total
        } else {
            self.layout.text_logits_off
        };
        let shared = Arc::new(MapShared {
            result: Mutex::new(None),
            waker: Mutex::new(None),
        });
        let cb_shared = shared.clone();
        self.staging
            .slice(0..map_len)
            .map_async(wgpu::MapMode::Read, move |res| {
                *cb_shared.result.lock().unwrap() =
                    Some(res.map_err(|e| format!("staging map failed: {e:?}")));
                if let Some(w) = cb_shared.waker.lock().unwrap().take() {
                    w.wake();
                }
            });
        // Native: block until the submission completes so the map
        // callback fires. WebGPU: poll is a no-op and the callback
        // arrives via the event loop; the future below wakes then.
        let _ = self.backend.device.poll(wgpu::PollType::Wait {
            submission_index: Some(submission),
            timeout: None,
        });
        MapFuture(shared).await.map_err(WgpuError::Readback)?;

        let (text_token, audio_tokens, text_logits, depth_logits, gpu_ms) = {
            let view = self
                .staging
                .slice(0..map_len)
                .get_mapped_range()
                .map_err(|e| WgpuError::Readback(format!("get_mapped_range: {e:?}")))?;
            let read_u32 = |off: u64| -> u32 {
                let o = off as usize;
                u32::from_le_bytes(view[o..o + 4].try_into().unwrap())
            };
            let text_token = read_u32(self.layout.tokens_off);
            let audio_tokens: Vec<u32> = (0..cfg.codebooks)
                .map(|i| read_u32(self.layout.tokens_off + ((i + 1) * 4) as u64))
                .collect();
            let read_f32s = |off: u64, n: usize| -> Vec<f32> {
                (0..n)
                    .map(|i| {
                        let o = off as usize + i * 4;
                        f32::from_le_bytes(view[o..o + 4].try_into().unwrap())
                    })
                    .collect()
            };
            let (text_logits, depth_logits) = if options.read_logits {
                let tl = read_f32s(self.layout.text_logits_off, cfg.text_out_vocab);
                let per = cfg.audio_vocab - 1;
                let dl = (0..cfg.codebooks)
                    .map(|s| read_f32s(self.layout.depth_logits_off + (s * per * 4) as u64, per))
                    .collect();
                (Some(tl), Some(dl))
            } else {
                (None, None)
            };
            let gpu_ms = if self.timestamps.is_some() {
                let read_u64 = |idx: u64| -> u64 {
                    let o = (self.layout.ts_off + idx * 8) as usize;
                    u64::from_le_bytes(view[o..o + 8].try_into().unwrap())
                };
                let period_ns = self.backend.queue.get_timestamp_period() as f64;
                let dur = |a: u64, b: u64| -> Option<f64> {
                    if b >= a && period_ns > 0.0 {
                        Some((b - a) as f64 * period_ns / 1.0e6)
                    } else {
                        None
                    }
                };
                (dur(read_u64(0), read_u64(1)), dur(read_u64(2), read_u64(3)))
            } else {
                (None, None)
            };
            (text_token, audio_tokens, text_logits, depth_logits, gpu_ms)
        };
        self.staging.unmap();

        Ok(FrameOutput {
            text_token,
            audio_tokens,
            text_logits,
            depth_logits,
            stats: StepStats {
                dispatches: self.sites.len(),
                temporal_dispatches: self.temporal_site_count,
                depth_dispatches: self.sites.len() - self.temporal_site_count,
                submissions: 1,
                host_writes: 2,
                gpu_temporal_ms: gpu_ms.0,
                gpu_depth_ms: gpu_ms.1,
            },
        })
    }

    /// Blocking step for native targets.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn step_blocking(
        &mut self,
        input: &FrameInput,
        options: StepOptions,
    ) -> Result<FrameOutput> {
        pollster::block_on(self.step_async(input, options))
    }
}

/// Minimal oneshot for the staging-buffer map callback (no futures
/// dependency; works on wasm where the callback fires from the JS
/// event loop and must wake the awaiting task).
struct MapShared {
    result: Mutex<Option<std::result::Result<(), String>>>,
    waker: Mutex<Option<Waker>>,
}

struct MapFuture(Arc<MapShared>);

impl std::future::Future for MapFuture {
    type Output = std::result::Result<(), String>;

    fn poll(self: std::pin::Pin<&mut Self>, cx: &mut std::task::Context<'_>) -> Poll<Self::Output> {
        if let Some(res) = self.0.result.lock().unwrap().take() {
            return Poll::Ready(res);
        }
        *self.0.waker.lock().unwrap() = Some(cx.waker().clone());
        // Re-check after registering the waker (callback may have
        // fired between the first check and registration).
        if let Some(res) = self.0.result.lock().unwrap().take() {
            return Poll::Ready(res);
        }
        Poll::Pending
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests {
    use super::*;
    use crate::forward::CpuForward;

    /// Build GPU + CPU engines, or `None` (with a printed skip reason)
    /// when this machine has no wgpu adapter. GPU correctness is only
    /// ever claimed from a run that actually had an adapter.
    fn engines(config: ForwardConfig, seed: u64) -> Option<(GpuForward, CpuForward)> {
        let backend = match WgpuBackend::new_blocking() {
            Ok(b) => b,
            Err(WgpuError::NoAdapter(e)) => {
                eprintln!("SKIP gpu forward test: no wgpu adapter on this machine ({e})");
                return None;
            }
            Err(e) => panic!("backend init failed: {e}"),
        };
        eprintln!(
            "gpu forward test on adapter {:?} backend {} subgroups={} timestamps={}",
            backend.adapter_name, backend.backend, backend.subgroups, backend.timestamps
        );
        let weights = SyntheticWeights::generate(config, seed).unwrap();
        let cpu = CpuForward::new(&weights);
        let gpu = GpuForward::with_backend(backend, &weights).unwrap();
        Some((gpu, cpu))
    }

    fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
        assert_eq!(a.len(), b.len());
        a.iter()
            .zip(b)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0, f32::max)
    }

    /// Token must match the CPU argmax unless the CPU top-2 margin is
    /// within float-reduction noise of the tolerance (near-tie), in
    /// which case either of the top two is accepted.
    fn assert_token(cpu_logits: &[f32], gpu_token: u32, tol: f32, what: &str) {
        let mut sorted: Vec<(usize, f32)> = cpu_logits.iter().copied().enumerate().collect();
        sorted.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
        let margin = sorted[0].1 - sorted[1].1;
        if margin > 4.0 * tol {
            assert_eq!(
                gpu_token as usize, sorted[0].0,
                "{what}: gpu token {gpu_token} != cpu argmax {} (margin {margin})",
                sorted[0].0
            );
        } else {
            assert!(
                gpu_token as usize == sorted[0].0 || gpu_token as usize == sorted[1].0,
                "{what}: gpu token {gpu_token} not in cpu top-2 {:?} (near-tie margin {margin})",
                [sorted[0].0, sorted[1].0]
            );
        }
    }

    fn run_frames(gpu: &mut GpuForward, cpu: &mut CpuForward, frames: usize, tol: f32) {
        let cfg = *gpu.config();
        let mut input = FrameInput::pad(&cfg);
        for frame in 0..frames {
            let opts = StepOptions { read_logits: true };
            let g = gpu.step_blocking(&input, opts).unwrap();
            let c = cpu.step(&input, opts).unwrap();
            assert_eq!(g.stats.submissions, 1, "one submit per frame");
            assert_eq!(g.stats.dispatches, cfg.total_dispatches());
            assert_eq!(g.stats.temporal_dispatches, cfg.temporal_dispatches());
            assert_eq!(g.stats.depth_dispatches, cfg.depth_dispatches());
            let text_diff = max_abs_diff(
                g.text_logits.as_ref().unwrap(),
                c.text_logits.as_ref().unwrap(),
            );
            assert!(
                text_diff < tol,
                "frame {frame}: text logits max diff {text_diff} >= tol {tol}"
            );
            assert_token(c.text_logits.as_ref().unwrap(), g.text_token, tol, "text");
            for s in 0..cfg.codebooks {
                let diff = max_abs_diff(
                    &g.depth_logits.as_ref().unwrap()[s],
                    &c.depth_logits.as_ref().unwrap()[s],
                );
                assert!(
                    diff < tol,
                    "frame {frame} slice {s}: depth logits max diff {diff} >= tol {tol}"
                );
                assert_token(
                    &c.depth_logits.as_ref().unwrap()[s],
                    g.audio_tokens[s],
                    tol,
                    "depth",
                );
            }
            eprintln!(
                "frame {frame}: text_token={} audio={:?} text_logit_diff={text_diff:.2e} \
                 gpu_temporal_ms={:?} gpu_depth_ms={:?}",
                g.text_token, g.audio_tokens, g.stats.gpu_temporal_ms, g.stats.gpu_depth_ms
            );
            input = FrameInput {
                text_token: g.text_token,
                own_tokens: g.audio_tokens.clone(),
                user_tokens: (0..cfg.codebooks)
                    .map(|i| ((frame * 31 + i * 17) % (cfg.audio_vocab - 1)) as u32)
                    .collect(),
            };
        }
    }

    #[test]
    fn gpu_tiny_q8_matches_cpu_reference() {
        let Some((mut gpu, mut cpu)) = engines(ForwardConfig::tiny(), 7) else {
            return;
        };
        run_frames(&mut gpu, &mut cpu, 4, 2e-3);
        // Reset reproduces the first frame's tokens.
        gpu.reset();
        cpu.reset();
        let input = FrameInput::pad(gpu.config());
        let opts = StepOptions { read_logits: false };
        let g = gpu.step_blocking(&input, opts).unwrap();
        let c = cpu.step(&input, opts).unwrap();
        assert_eq!(g.text_token, c.text_token);
        assert_eq!(g.audio_tokens, c.audio_tokens);
    }

    #[test]
    fn gpu_medium_q8_matches_cpu_reference() {
        let Some((mut gpu, mut cpu)) = engines(ForwardConfig::medium(QuantKind::Q8_0), 11) else {
            return;
        };
        run_frames(&mut gpu, &mut cpu, 3, 5e-3);
    }

    #[test]
    fn gpu_medium_q4_k_matches_cpu_reference() {
        let Some((mut gpu, mut cpu)) = engines(ForwardConfig::medium(QuantKind::Q4_K), 13) else {
            return;
        };
        run_frames(&mut gpu, &mut cpu, 3, 5e-3);
    }
}
