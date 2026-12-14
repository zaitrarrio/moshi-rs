//! Shard-streamed upload plan (browser 7B): validate a Q4_K shard
//! manifest (`moshi_core::shard::ShardManifest`, docs/Q4K-SHARDS.md)
//! against a [`ForwardConfig`] and turn each shard into a list of
//! GPU buffer writes, **before** any GPU allocation. Pure CPU data —
//! no wgpu types — so the exact stock layout (9 shards,
//! 4,555,981,568 bytes, every tensor byte landing in exactly one
//! ≤128 MiB storage buffer) is testable headlessly, and the same
//! write list drives the real `queue.write_buffer` calls in
//! `gpu_forward` and the CPU buffer simulation in tests.
//!
//! Mixed-quant contract enforced here: matrices in `config.quant`
//! (Q4_K for the browser shards), embeddings and output heads
//! Q8_0, norms f32. A manifest tensor in any other type is rejected
//! by name — there is no silent dequantize/requantize on this path;
//! shard bytes are uploaded raw, bit-identical to the converter
//! output.
//!
//! Buffer labels match [`UploadPlan`]'s `BufferSpec` labels exactly
//! (`temporal_emb#0`, `temporal.3.gate_up`, `depth.2.linear_out`,
//! …), which is how `gpu_forward`'s registry and the test CPU
//! simulation find the destination buffer for each write. Large
//! tensors row-shard across buffers exactly as the upload plan
//! shards them (text head: 2 buffers at the 128 MiB cap; temporal
//! embeddings: 3), so no storage binding exceeds the cap.

use std::collections::HashMap;

use moshi_core::gguf::GgufType;
#[cfg(test)]
use moshi_core::gguf::TensorInfo;
#[cfg(test)]
use moshi_core::shard::plan_shards;
use moshi_core::shard::ShardManifest;

use crate::depth::QuantKind;
use crate::forward::ForwardConfig;
#[cfg(test)]
use crate::forward::ForwardWeights;
use crate::plan::{emb_row_bytes, plan_row_shards, quant_row_bytes, GpuForwardOptions, UploadPlan};

/// One `queue.write_buffer` segment: copy
/// `shard_bytes[src_offset..src_offset + len]` into buffer `buffer`
/// at `dst_offset`. `src_offset` is absolute within the shard file.
/// Offsets and lengths are multiples of 4 (wgpu requirement),
/// enforced at plan construction.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ShardWrite {
    pub buffer: String,
    pub dst_offset: u64,
    pub src_offset: u64,
    pub len: u64,
    /// Tensor this segment belongs to (diagnostics / coverage).
    pub tensor: String,
}

/// Validated shard layout: per-shard write lists + the upload plan
/// whose buffers they fill.
#[derive(Debug, Clone)]
pub struct ShardUploadPlan {
    pub config: ForwardConfig,
    pub upload_plan: UploadPlan,
    /// Writes per shard index, in manifest tensor order.
    pub writes: Vec<Vec<ShardWrite>>,
    pub shard_bytes: Vec<u64>,
    pub tensor_count: usize,
    /// Sum of shard file bytes (== manifest total).
    pub total_shard_bytes: u64,
    /// Sum of tensor bytes written (== total minus alignment
    /// padding between tensors inside shards).
    pub total_tensor_bytes: u64,
}

fn shard_label(base: &str, index: usize, count: usize) -> String {
    if count > 1 {
        format!("{base}#{index}")
    } else {
        base.to_string()
    }
}

fn quant_gguf_type(quant: QuantKind) -> GgufType {
    match quant {
        QuantKind::Q8_0 => GgufType::Q8_0,
        QuantKind::Q4_K => GgufType::Q4_K,
    }
}

/// What a manifest tensor is in the forward layout: destination
/// buffer base label, expected type, and how its bytes split.
enum Role {
    /// Row-sharded quantized matrix/head.
    Matrix {
        label: String,
        rows: usize,
        cols: usize,
        quant: QuantKind,
    },
    /// Q8_0 embedding table inside a concatenated row space
    /// (temporal streams) or its own shard set (depth slice).
    Embedding {
        label: String,
        rows: usize,
        dim: usize,
        /// First row of this table in the shard set's row space.
        row_start: usize,
        shards: Vec<crate::plan::RowShard>,
    },
    /// f32 norm vector, one buffer.
    Norm { label: String, len: usize },
}

impl Role {
    fn expected_type(&self, config: &ForwardConfig) -> GgufType {
        match self {
            Role::Matrix { quant, .. } => quant_gguf_type(*quant),
            Role::Embedding { .. } => GgufType::Q8_0,
            Role::Norm { .. } => {
                let _ = config;
                GgufType::F32
            }
        }
    }
}

/// Every tensor the config expects, with its role. Mirrors
/// `weights::expected_tensors` (names + logical shapes); the stock
/// test cross-checks this against the real 523-tensor shard plan.
fn expected_roles(
    config: &ForwardConfig,
    upload_plan: &UploadPlan,
) -> Vec<(String, Vec<usize>, Role)> {
    let (d, dd) = (config.temporal.d_model, config.depth.d_model);
    let (ff, dff) = (
        config.temporal.dim_feedforward,
        config.depth.dim_feedforward,
    );
    let mut out: Vec<(String, Vec<usize>, Role)> = Vec::new();

    // Temporal embeddings: concatenated row space [text, own, user].
    let mut row_start = 0usize;
    for stream in 0..config.num_streams() {
        let (name, rows) = if stream == 0 {
            ("text_emb.weight".to_string(), config.text_in_vocab)
        } else {
            (format!("emb.{}.weight", stream - 1), config.audio_vocab)
        };
        out.push((
            name,
            vec![rows, d],
            Role::Embedding {
                label: "temporal_emb".into(),
                rows,
                dim: d,
                row_start,
                shards: upload_plan.temporal_emb_shards.clone(),
            },
        ));
        row_start += rows;
    }

    let block = |out: &mut Vec<(String, Vec<usize>, Role)>,
                 name_prefix: &str,
                 label_prefix: &str,
                 bd: usize,
                 bff: usize| {
        out.push((
            format!("{name_prefix}.norm1.alpha"),
            vec![bd],
            Role::Norm {
                label: format!("{label_prefix}.attn_norm"),
                len: bd,
            },
        ));
        out.push((
            format!("{name_prefix}.self_attn.in_proj_weight"),
            vec![3 * bd, bd],
            Role::Matrix {
                label: format!("{label_prefix}.qkv"),
                rows: 3 * bd,
                cols: bd,
                quant: config.quant,
            },
        ));
        out.push((
            format!("{name_prefix}.self_attn.out_proj.weight"),
            vec![bd, bd],
            Role::Matrix {
                label: format!("{label_prefix}.wo"),
                rows: bd,
                cols: bd,
                quant: config.quant,
            },
        ));
        out.push((
            format!("{name_prefix}.norm2.alpha"),
            vec![bd],
            Role::Norm {
                label: format!("{label_prefix}.ffn_norm"),
                len: bd,
            },
        ));
        out.push((
            format!("{name_prefix}.gating.linear_in.weight"),
            vec![2 * bff, bd],
            Role::Matrix {
                label: format!("{label_prefix}.gate_up"),
                rows: 2 * bff,
                cols: bd,
                quant: config.quant,
            },
        ));
        out.push((
            format!("{name_prefix}.gating.linear_out.weight"),
            vec![bd, bff],
            Role::Matrix {
                label: format!("{label_prefix}.down"),
                rows: bd,
                cols: bff,
                quant: config.quant,
            },
        ));
    };

    for layer in 0..config.temporal.num_layers {
        block(
            &mut out,
            &format!("transformer.layers.{layer}"),
            &format!("temporal.{layer}"),
            d,
            ff,
        );
    }
    out.push((
        "out_norm.alpha".into(),
        vec![d],
        Role::Norm {
            label: "out_norm".into(),
            len: d,
        },
    ));
    out.push((
        "text_linear.weight".into(),
        vec![config.text_out_vocab, d],
        Role::Matrix {
            label: "text_head".into(),
            rows: config.text_out_vocab,
            cols: d,
            quant: config.head_quant(),
        },
    ));

    for s in 0..config.codebooks {
        let in_vocab = if s == 0 {
            config.text_in_vocab
        } else {
            config.audio_vocab
        };
        out.push((
            format!("depformer.{s}.emb.weight"),
            vec![in_vocab, dd],
            Role::Embedding {
                label: format!("depth.{s}.emb"),
                rows: in_vocab,
                dim: dd,
                row_start: 0,
                shards: upload_plan.depth_emb_shards[s].clone(),
            },
        ));
        out.push((
            format!("depformer.{s}.linear_in.weight"),
            vec![dd, d],
            Role::Matrix {
                label: format!("depth.{s}.linear_in"),
                rows: dd,
                cols: d,
                quant: config.quant,
            },
        ));
        for layer in 0..config.depth.num_layers {
            block(
                &mut out,
                &format!("depformer.{s}.transformer.layers.{layer}"),
                &format!("depth.{s}.{layer}"),
                dd,
                dff,
            );
        }
        out.push((
            format!("depformer.{s}.linear_out.weight"),
            vec![config.audio_vocab - 1, dd],
            Role::Matrix {
                label: format!("depth.{s}.linear_out"),
                rows: config.audio_vocab - 1,
                cols: dd,
                quant: config.head_quant(),
            },
        ));
    }
    out
}

impl ShardUploadPlan {
    /// Validate `manifest` against `config` and build the write
    /// lists. `options.binding_cap` must be the effective cap the
    /// GPU buffers will be allocated with (the caller clamps it to
    /// the adapter limit first, exactly as `gpu_forward` does).
    pub fn new(
        manifest: &ShardManifest,
        config: ForwardConfig,
        options: GpuForwardOptions,
    ) -> Result<Self, String> {
        config.validate()?;
        // Q8 embedding rows must be 4-aligned for write_buffer
        // offsets (row_bytes = dim/32*34; multiple of 4 iff
        // dim % 64 == 0). Stock 4096/1024 and medium 256 satisfy
        // this; the upload plan already enforces it for temporal.
        for (what, dim) in [
            ("temporal d_model", config.temporal.d_model),
            ("depth d_model", config.depth.d_model),
        ] {
            if !dim.is_multiple_of(64) {
                return Err(format!(
                    "{what} {dim} is not a multiple of 64; Q8 embedding rows \
                     would not be 4-byte aligned for shard upload"
                ));
            }
        }
        if manifest.format != "moshi-q4k-shards" || manifest.version != 1 {
            return Err(format!(
                "unsupported shard manifest format {:?} version {} \
                 (want \"moshi-q4k-shards\" v1)",
                manifest.format, manifest.version
            ));
        }
        let upload_plan = UploadPlan::new(config, options)?;
        let buffer_bytes: HashMap<&str, u64> = upload_plan
            .buffers
            .iter()
            .map(|b| (b.label.as_str(), b.bytes))
            .collect();

        let shard_bytes: Vec<u64> = manifest.plan.shards.iter().map(|s| s.bytes).collect();
        if shard_bytes.is_empty() {
            return Err("shard manifest has no shards".into());
        }
        let total_shard_bytes: u64 = shard_bytes.iter().sum();
        if total_shard_bytes != manifest.plan.total_bytes {
            return Err(format!(
                "manifest total_bytes {} != sum of shard bytes {total_shard_bytes}",
                manifest.plan.total_bytes
            ));
        }
        for (i, shard) in manifest.plan.shards.iter().enumerate() {
            if shard.bytes > manifest.plan.max_shard_bytes {
                return Err(format!(
                    "shard {i} ({} B) exceeds manifest max_shard_bytes {}",
                    shard.bytes, manifest.plan.max_shard_bytes
                ));
            }
            let counted = manifest
                .plan
                .tensors
                .iter()
                .filter(|t| t.shard == i)
                .count();
            if counted != shard.tensor_count {
                return Err(format!(
                    "shard {i}: manifest tensor_count {} != {counted} tensors assigned",
                    shard.tensor_count
                ));
            }
        }

        let expected = expected_roles(&config, &upload_plan);
        if manifest.plan.tensors.len() != expected.len() {
            return Err(format!(
                "manifest has {} tensors, config expects {}",
                manifest.plan.tensors.len(),
                expected.len()
            ));
        }
        let by_name: HashMap<&str, &moshi_core::shard::PlannedTensor> = manifest
            .plan
            .tensors
            .iter()
            .map(|t| (t.name.as_str(), t))
            .collect();
        if by_name.len() != manifest.plan.tensors.len() {
            return Err("manifest contains duplicate tensor names".into());
        }

        // Overlap check inside each shard file.
        for (i, &bytes) in shard_bytes.iter().enumerate() {
            let mut intervals: Vec<(u64, u64, &str)> = manifest
                .plan
                .tensors
                .iter()
                .filter(|t| t.shard == i)
                .map(|t| (t.offset, t.offset + t.byte_len, t.name.as_str()))
                .collect();
            intervals.sort();
            for pair in intervals.windows(2) {
                if pair[1].0 < pair[0].1 {
                    return Err(format!(
                        "shard {i}: tensors {} and {} overlap",
                        pair[0].2, pair[1].2
                    ));
                }
            }
            if let Some((_, end, name)) = intervals.last() {
                if *end > bytes {
                    return Err(format!(
                        "shard {i}: tensor {name} ends at {end}, shard is {bytes} B"
                    ));
                }
            }
        }

        let mut writes: Vec<Vec<ShardWrite>> = vec![Vec::new(); shard_bytes.len()];
        let mut total_tensor_bytes = 0u64;
        for (name, shape, role) in &expected {
            let tensor = by_name
                .get(name.as_str())
                .ok_or_else(|| format!("manifest is missing tensor {name}"))?;
            if tensor.logical_shape != *shape {
                return Err(format!(
                    "{name}: manifest shape {:?} != expected {shape:?}",
                    tensor.logical_shape
                ));
            }
            let want_ty = role.expected_type(&config);
            if tensor.ty != want_ty {
                return Err(format!(
                    "{name}: manifest type {} != expected {want_ty} \
                     (mixed-quant policy: matrices {:?}, embeddings/heads Q8_0, norms F32)",
                    tensor.ty, config.quant
                ));
            }
            let numel: u64 = shape.iter().map(|&n| n as u64).product();
            if tensor.numel != numel {
                return Err(format!(
                    "{name}: manifest numel {} != shape product {numel}",
                    tensor.numel
                ));
            }
            let want_len = want_ty
                .byte_len(numel)
                .ok_or_else(|| format!("{name}: type {want_ty} has no byte length"))?;
            if tensor.byte_len != want_len {
                return Err(format!(
                    "{name}: manifest byte_len {} != {want_ty} length {want_len}",
                    tensor.byte_len
                ));
            }
            if tensor.shard >= shard_bytes.len() {
                return Err(format!(
                    "{name}: shard index {} out of range ({} shards)",
                    tensor.shard,
                    shard_bytes.len()
                ));
            }
            if !tensor.offset.is_multiple_of(4) {
                return Err(format!(
                    "{name}: shard offset {} is not 4-byte aligned",
                    tensor.offset
                ));
            }
            total_tensor_bytes += tensor.byte_len;

            // Split the tensor's bytes across destination buffers.
            // Segments are (buffer label, dst offset, tensor-relative
            // src offset, len).
            let mut segments: Vec<(String, u64, u64, u64)> = Vec::new();
            match role {
                Role::Norm { label, len } => {
                    segments.push((label.clone(), 0, 0, (*len * 4) as u64));
                }
                Role::Matrix {
                    label,
                    rows,
                    cols,
                    quant,
                } => {
                    let row_bytes = quant_row_bytes(*quant, *cols);
                    let shards = plan_row_shards(*rows, row_bytes, options.binding_cap)
                        .map_err(|e| format!("{name}: {e}"))?;
                    for (i, shard) in shards.iter().enumerate() {
                        segments.push((
                            shard_label(label, i, shards.len()),
                            0,
                            shard.byte_offset,
                            shard.bytes,
                        ));
                    }
                }
                Role::Embedding {
                    label,
                    rows,
                    dim,
                    row_start,
                    shards,
                } => {
                    let row_bytes = emb_row_bytes(*dim) as u64;
                    for (i, shard) in shards.iter().enumerate() {
                        let lo = (*row_start).max(shard.row_start);
                        let hi = (row_start + rows).min(shard.row_end());
                        if lo < hi {
                            segments.push((
                                shard_label(label, i, shards.len()),
                                (lo - shard.row_start) as u64 * row_bytes,
                                (lo - row_start) as u64 * row_bytes,
                                (hi - lo) as u64 * row_bytes,
                            ));
                        }
                    }
                }
            }
            let covered: u64 = segments.iter().map(|s| s.3).sum();
            if covered != tensor.byte_len {
                return Err(format!(
                    "{name}: upload segments cover {covered} B of {} B tensor",
                    tensor.byte_len
                ));
            }
            for (buffer, dst_offset, rel_src, len) in segments {
                if !dst_offset.is_multiple_of(4) || !len.is_multiple_of(4) {
                    return Err(format!(
                        "{name}: write to {buffer} at {dst_offset} len {len} \
                         is not 4-byte aligned (wgpu write_buffer requirement)"
                    ));
                }
                let capacity = buffer_bytes.get(buffer.as_str()).copied().ok_or_else(|| {
                    format!("{name}: destination buffer {buffer} not in upload plan")
                })?;
                if dst_offset + len > capacity {
                    return Err(format!(
                        "{name}: write to {buffer} [{dst_offset}, {}) exceeds \
                         buffer size {capacity}",
                        dst_offset + len
                    ));
                }
                if capacity > options.binding_cap {
                    return Err(format!(
                        "{name}: destination buffer {buffer} is {capacity} B, \
                         over binding cap {} B",
                        options.binding_cap
                    ));
                }
                writes[tensor.shard].push(ShardWrite {
                    buffer,
                    dst_offset,
                    src_offset: tensor.offset + rel_src,
                    len,
                    tensor: name.clone(),
                });
            }
        }

        Ok(Self {
            config,
            upload_plan,
            writes,
            shard_bytes,
            tensor_count: expected.len(),
            total_shard_bytes,
            total_tensor_bytes,
        })
    }

    pub fn shard_count(&self) -> usize {
        self.shard_bytes.len()
    }

    /// GPU-resident bytes once built: every buffer in the upload
    /// plan (weights + KV + scratch + logits + uniforms + staging).
    pub fn resident_bytes(&self) -> u64 {
        self.upload_plan.total_bytes()
    }
}

/// Tracks which shards have been uploaded. `begin` validates and
/// hands back the write list; the caller performs the writes and
/// calls `finish`. Splitting begin/finish lets the browser layer
/// copy each segment out of the JS `Uint8Array` in bounded chunks
/// instead of materializing a whole 512 MiB shard in wasm memory.
#[derive(Debug, Clone)]
pub struct ShardUploadState {
    plan: ShardUploadPlan,
    received: Vec<bool>,
    received_bytes: u64,
}

impl ShardUploadState {
    pub fn new(plan: ShardUploadPlan) -> Self {
        let received = vec![false; plan.shard_count()];
        Self {
            plan,
            received,
            received_bytes: 0,
        }
    }

    pub fn plan(&self) -> &ShardUploadPlan {
        &self.plan
    }

    pub fn ready(&self) -> bool {
        self.received.iter().all(|&r| r)
    }

    pub fn received_count(&self) -> usize {
        self.received.iter().filter(|&&r| r).count()
    }

    pub fn received_bytes(&self) -> u64 {
        self.received_bytes
    }

    /// Validate shard `index` of `len` bytes and return its writes.
    /// Does not mark it received — call [`Self::finish`] after the
    /// writes are queued.
    pub fn begin(&self, index: usize, len: u64) -> Result<&[ShardWrite], String> {
        let want = self.plan.shard_bytes.get(index).ok_or_else(|| {
            format!(
                "shard index {index} out of range ({} shards)",
                self.plan.shard_count()
            )
        })?;
        if self.received[index] {
            return Err(format!("shard {index} already uploaded"));
        }
        if len != *want {
            return Err(format!("shard {index} is {len} B, manifest says {want} B"));
        }
        Ok(&self.plan.writes[index])
    }

    pub fn finish(&mut self, index: usize) {
        if !self.received[index] {
            self.received[index] = true;
            self.received_bytes += self.plan.shard_bytes[index];
        }
    }

    /// Validate + mark in one call (native path, where the caller
    /// already holds the shard bytes and writes them immediately).
    pub fn accept(&mut self, index: usize, len: u64) -> Result<Vec<ShardWrite>, String> {
        let writes = self.begin(index, len)?.to_vec();
        self.finish(index);
        Ok(writes)
    }
}

// ------------------------------------------------------------ capability

/// Adapter limits relevant to the browser forward, as plain numbers
/// so the assessment is testable without a GPU.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CapabilityLimits {
    pub max_buffer_size: u64,
    pub max_storage_buffer_binding_size: u64,
    pub max_storage_buffers_per_shader_stage: u32,
    pub max_compute_workgroups_per_dimension: u32,
    pub max_compute_workgroup_size_x: u32,
    pub max_uniform_buffer_binding_size: u64,
}

/// Honest capability verdict for running `config` on an adapter.
/// `supported` means the *limits* allow the layout; it cannot
/// guarantee the ~6 GB of allocations succeed on the device (total
/// GPU memory is not exposed by WebGPU), which the reason states.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CapabilityReport {
    pub supported: bool,
    pub reason: String,
    pub max_buffer_size: u64,
    pub max_storage_buffer_binding_size: u64,
    pub adapter: String,
    /// GPU-resident bytes the forward will allocate (plan total).
    pub resident_bytes: u64,
}

/// Assess `limits` (`None` = no adapter / WebGPU unavailable)
/// against what the forward layout requires at the 128 MiB binding
/// cap. Every failed requirement is named in the reason.
pub fn assess_capability(
    config: &ForwardConfig,
    options: GpuForwardOptions,
    adapter: Option<(&str, CapabilityLimits)>,
) -> CapabilityReport {
    let plan = UploadPlan::new(*config, options);
    let resident_bytes = plan.as_ref().map(|p| p.total_bytes()).unwrap_or(0);
    let Some((name, limits)) = adapter else {
        return CapabilityReport {
            supported: false,
            reason: "WebGPU adapter unavailable (navigator.gpu missing or \
                     requestAdapter returned null); the 7B browser forward \
                     needs WebGPU — desktop Chrome/Edge/Safari 26+ class \
                     browsers, not most phone browsers today"
                .into(),
            max_buffer_size: 0,
            max_storage_buffer_binding_size: 0,
            adapter: String::new(),
            resident_bytes,
        };
    };
    let mut failures: Vec<String> = Vec::new();
    if let Err(e) = &plan {
        failures.push(format!("upload plan invalid: {e}"));
    }
    // Largest single buffer / binding the layout creates.
    let largest_buffer = plan
        .as_ref()
        .map(|p| p.buffers.iter().map(|b| b.bytes).max().unwrap_or(0))
        .unwrap_or(0);
    if limits.max_storage_buffer_binding_size < options.binding_cap {
        failures.push(format!(
            "maxStorageBufferBindingSize {} B < required {} B (128 MiB): \
             embedding/head shards are sized to the 128 MiB cap and this \
             adapter cannot bind them",
            limits.max_storage_buffer_binding_size, options.binding_cap
        ));
    }
    if limits.max_buffer_size < largest_buffer {
        failures.push(format!(
            "maxBufferSize {} B < largest buffer {largest_buffer} B",
            limits.max_buffer_size
        ));
    }
    if limits.max_storage_buffers_per_shader_stage < 8 {
        failures.push(format!(
            "maxStorageBuffersPerShaderStage {} < 8 (sharded embedding \
             gather binds 4 table shards + tokens/offsets/proj/out)",
            limits.max_storage_buffers_per_shader_stage
        ));
    }
    // Widest matvec dispatch: gate_up rows, or a text-head shard.
    let head_shard_rows = plan_row_shards(
        config.text_out_vocab,
        quant_row_bytes(config.head_quant(), config.temporal.d_model),
        options.binding_cap,
    )
    .map(|shards| shards.iter().map(|s| s.row_count).max().unwrap_or(0))
    .unwrap_or(usize::MAX);
    let widest = [
        3 * config.temporal.d_model,
        2 * config.temporal.dim_feedforward,
        3 * config.depth.d_model,
        2 * config.depth.dim_feedforward,
        head_shard_rows,
    ]
    .into_iter()
    .max()
    .unwrap_or(0);
    if (limits.max_compute_workgroups_per_dimension as usize) < widest {
        failures.push(format!(
            "maxComputeWorkgroupsPerDimension {} < widest matvec dispatch \
             {widest} workgroups",
            limits.max_compute_workgroups_per_dimension
        ));
    }
    if limits.max_compute_workgroup_size_x < 256 {
        failures.push(format!(
            "maxComputeWorkgroupSizeX {} < 256",
            limits.max_compute_workgroup_size_x
        ));
    }
    if limits.max_uniform_buffer_binding_size < 48 {
        failures.push(format!(
            "maxUniformBufferBindingSize {} < 48 (largest params struct)",
            limits.max_uniform_buffer_binding_size
        ));
    }
    let supported = failures.is_empty();
    let reason = if supported {
        format!(
            "adapter limits allow the layout (binding cap {} B, largest \
             buffer {largest_buffer} B); resident allocation will be \
             {resident_bytes} B total, which WebGPU cannot pre-check \
             against device memory — allocation can still fail on \
             memory-constrained devices",
            options.binding_cap
        )
    } else {
        failures.join("; ")
    };
    CapabilityReport {
        supported,
        reason,
        max_buffer_size: limits.max_buffer_size,
        max_storage_buffer_binding_size: limits.max_storage_buffer_binding_size,
        adapter: name.to_string(),
        resident_bytes,
    }
}

/// Synthetic medium mixed-quant manifest + shard bytes for tests
/// (also used by the GPU shard-mode test in `gpu_forward`).
#[cfg(test)]
/// Build synthetic medium mixed-quant shards in memory: manifest
/// via moshi-core's planner, shard bytes filled from generated
/// weights by tensor name.
pub(crate) fn synthetic_medium_shards(
) -> (ForwardConfig, ForwardWeights, ShardManifest, Vec<Vec<u8>>) {
    // Medium dims with wider FFN so a small binding cap shards
    // both the embedding row space (<= 4 shards) and gate_up
    // matrices in the destination layout.
    let mut cfg = ForwardConfig::medium(QuantKind::Q4_K);
    cfg.temporal.dim_feedforward = 1024;
    cfg.depth.dim_feedforward = 1024;
    let weights = ForwardWeights::generate(cfg, 31).unwrap();
    // Name -> raw bytes, mirroring weights.rs test helper.
    let mut by_name: HashMap<String, Vec<u8>> = HashMap::new();
    let norm = |v: &[f32]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
    for (s, t) in weights.temporal_emb_tables.iter().enumerate() {
        let name = if s == 0 {
            "text_emb.weight".into()
        } else {
            format!("emb.{}.weight", s - 1)
        };
        by_name.insert(name, t.bytes.clone());
    }
    fn insert_block(
        by_name: &mut HashMap<String, Vec<u8>>,
        prefix: &str,
        b: &crate::forward::BlockWeightsQ,
    ) {
        let norm = |v: &[f32]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
        by_name.insert(format!("{prefix}.norm1.alpha"), norm(&b.attn_norm));
        by_name.insert(
            format!("{prefix}.self_attn.in_proj_weight"),
            b.qkv.bytes.clone(),
        );
        by_name.insert(
            format!("{prefix}.self_attn.out_proj.weight"),
            b.wo.bytes.clone(),
        );
        by_name.insert(format!("{prefix}.norm2.alpha"), norm(&b.ffn_norm));
        by_name.insert(
            format!("{prefix}.gating.linear_in.weight"),
            b.gate_up.bytes.clone(),
        );
        by_name.insert(
            format!("{prefix}.gating.linear_out.weight"),
            b.down.bytes.clone(),
        );
    }
    for (l, b) in weights.temporal_blocks.iter().enumerate() {
        insert_block(&mut by_name, &format!("transformer.layers.{l}"), b);
    }
    by_name.insert("out_norm.alpha".into(), norm(&weights.out_norm));
    by_name.insert("text_linear.weight".into(), weights.text_head.bytes.clone());
    for (s, slice) in weights.depth_slices.iter().enumerate() {
        by_name.insert(format!("depformer.{s}.emb.weight"), slice.emb.bytes.clone());
        by_name.insert(
            format!("depformer.{s}.linear_in.weight"),
            slice.linear_in.bytes.clone(),
        );
        for (l, b) in slice.blocks.iter().enumerate() {
            insert_block(
                &mut by_name,
                &format!("depformer.{s}.transformer.layers.{l}"),
                b,
            );
        }
        by_name.insert(
            format!("depformer.{s}.linear_out.weight"),
            slice.linear_out.bytes.clone(),
        );
    }
    // TensorInfo list from the expected roles (source types:
    // norms F32, everything else Q8 — the planner's policy then
    // maps matrices to Q4_K, embeddings/heads stay Q8).
    let upload = UploadPlan::new(cfg, GpuForwardOptions::default()).unwrap();
    let infos: Vec<TensorInfo> = expected_roles(&cfg, &upload)
        .iter()
        .map(|(name, shape, role)| TensorInfo {
            name: name.clone(),
            dims: if shape.len() == 1 {
                vec![shape[0] as u64, 1, 1]
            } else {
                shape.iter().rev().map(|&d| d as u64).collect()
            },
            ty: match role {
                Role::Norm { .. } => GgufType::F32,
                _ => GgufType::Q8_0,
            },
            offset: 0,
        })
        .collect();
    // Small cap forces several shards (medium weights ~10 MB).
    let plan = plan_shards(&infos, 2 * 1024 * 1024).unwrap();
    assert!(plan.shards.len() >= 3, "{}", plan.shards.len());
    let mut shards: Vec<Vec<u8>> = plan
        .shards
        .iter()
        .map(|s| vec![0u8; s.bytes as usize])
        .collect();
    for t in &plan.tensors {
        let bytes = &by_name[&t.name];
        assert_eq!(bytes.len() as u64, t.byte_len, "{}", t.name);
        shards[t.shard][t.offset as usize..(t.offset + t.byte_len) as usize].copy_from_slice(bytes);
    }
    let manifest = ShardManifest::new(plan, Some("synthetic".into()), None);
    (cfg, weights, manifest, shards)
}

#[cfg(test)]
mod tests {
    use super::*;
    use moshi_core::shard::moshika_q4k_plan;

    fn stock_manifest() -> ShardManifest {
        ShardManifest::new(moshika_q4k_plan(), None, None)
    }

    #[test]
    fn stock_manifest_validates_and_covers_every_byte() {
        let cfg = ForwardConfig::moshi_shape(QuantKind::Q4_K);
        let plan =
            ShardUploadPlan::new(&stock_manifest(), cfg, GpuForwardOptions::default()).unwrap();
        assert_eq!(plan.shard_count(), 9);
        assert_eq!(plan.tensor_count, 523);
        assert_eq!(plan.total_shard_bytes, 4_555_981_568);
        // Tensor bytes == shard bytes (offsets are 32-aligned and
        // every tensor length is a multiple of 32 in this layout,
        // so there is no inter-tensor padding to skip).
        assert_eq!(plan.total_tensor_bytes, plan.total_shard_bytes);
        let write_bytes: u64 = plan.writes.iter().flatten().map(|w| w.len).sum();
        assert_eq!(write_bytes, plan.total_tensor_bytes);
        // Every write lands in a real plan buffer within the cap,
        // 4-aligned; per-buffer coverage never exceeds the buffer.
        let buffers: HashMap<&str, u64> = plan
            .upload_plan
            .buffers
            .iter()
            .map(|b| (b.label.as_str(), b.bytes))
            .collect();
        let mut coverage: HashMap<&str, u64> = HashMap::new();
        for w in plan.writes.iter().flatten() {
            let cap = buffers[w.buffer.as_str()];
            assert!(cap <= 128 * 1024 * 1024, "{} = {cap}", w.buffer);
            assert!(w.dst_offset + w.len <= cap, "{}", w.tensor);
            assert_eq!(w.dst_offset % 4, 0);
            assert_eq!(w.len % 4, 0);
            assert_eq!(w.src_offset % 4, 0);
            *coverage.entry(w.buffer.as_str()).or_default() += w.len;
        }
        for (label, covered) in &coverage {
            assert!(*covered <= buffers[label], "{label}");
        }
        // The known shard splits: temporal emb 3 buffers, text head 2.
        assert!(coverage.contains_key("temporal_emb#0"));
        assert!(coverage.contains_key("temporal_emb#2"));
        assert!(coverage.contains_key("text_head#0"));
        assert!(coverage.contains_key("text_head#1"));
        assert_eq!(plan.upload_plan.dispatches, 949);
        eprintln!(
            "stock shard upload: {} writes, resident {} B ({:.2} GB)",
            plan.writes.iter().map(|w| w.len()).sum::<usize>(),
            plan.resident_bytes(),
            plan.resident_bytes() as f64 / 1e9
        );
    }

    #[test]
    fn manifest_validation_names_problems() {
        let cfg = ForwardConfig::moshi_shape(QuantKind::Q4_K);
        let opts = GpuForwardOptions::default();
        // Head in Q4_K instead of Q8: rejected by name.
        let mut m = stock_manifest();
        let head = m
            .plan
            .tensors
            .iter_mut()
            .find(|t| t.name == "text_linear.weight")
            .unwrap();
        head.ty = GgufType::Q4_K;
        head.byte_len = GgufType::Q4_K.byte_len(head.numel).unwrap();
        let err = ShardUploadPlan::new(&m, cfg, opts).unwrap_err();
        assert!(err.contains("text_linear.weight"), "{err}");
        // Missing tensor.
        let mut m = stock_manifest();
        m.plan.tensors.pop();
        m.plan.shards[8].tensor_count -= 1;
        let err = ShardUploadPlan::new(&m, cfg, opts).unwrap_err();
        assert!(err.contains("tensors"), "{err}");
        // Wrong format.
        let mut m = stock_manifest();
        m.format = "something-else".into();
        assert!(ShardUploadPlan::new(&m, cfg, opts).is_err());
        // Q8 config against Q4 manifest: matrices mismatch.
        let err = ShardUploadPlan::new(
            &stock_manifest(),
            ForwardConfig::moshi_shape(QuantKind::Q8_0),
            opts,
        )
        .unwrap_err();
        assert!(err.contains("Q8_0"), "{err}");
    }

    #[test]
    fn synthetic_shard_roundtrip_through_cpu_buffers() {
        use crate::forward::{CpuForward, FrameInput, StepOptions};
        let (cfg, weights, manifest, shards) = synthetic_medium_shards();
        // Small binding cap forces matrix/emb row-sharding in the
        // destination layout too (gate_up 2048x256 Q4 = 294,912 B
        // shards at 160 KiB; temporal emb 631,040 B = 4 shards,
        // the kernel's binding limit).
        let options = GpuForwardOptions {
            binding_cap: 160 * 1024,
            ..Default::default()
        };
        let plan = ShardUploadPlan::new(&manifest, cfg, options).unwrap();
        let mut state = ShardUploadState::new(plan);
        // CPU simulation of the GPU buffers.
        let mut buffers: HashMap<String, Vec<u8>> = state
            .plan()
            .upload_plan
            .buffers
            .iter()
            .filter(|b| b.storage)
            .map(|b| (b.label.clone(), vec![0u8; b.bytes as usize]))
            .collect();
        // Out-of-order upload; duplicate + wrong-length rejected.
        let order: Vec<usize> = (0..shards.len()).rev().collect();
        for &i in &order {
            assert!(!state.ready());
            let writes = state.accept(i, shards[i].len() as u64).unwrap();
            for w in &writes {
                let dst = buffers.get_mut(&w.buffer).unwrap();
                dst[w.dst_offset as usize..(w.dst_offset + w.len) as usize].copy_from_slice(
                    &shards[i][w.src_offset as usize..(w.src_offset + w.len) as usize],
                );
            }
        }
        assert!(state.ready());
        assert_eq!(state.received_count(), shards.len());
        assert!(
            state.accept(0, shards[0].len() as u64).is_err(),
            "duplicate"
        );
        assert!(state.begin(99, 0).is_err(), "index range");

        // Reconstruct tensors from the simulated buffers and compare
        // byte-for-byte with the generated weights.
        let read_matrix = |label: &str, rows: usize, cols: usize, quant: QuantKind| {
            let row_bytes = quant_row_bytes(quant, cols);
            let shards = plan_row_shards(rows, row_bytes, options.binding_cap).unwrap();
            let mut bytes = Vec::new();
            for (i, shard) in shards.iter().enumerate() {
                let buf = &buffers[&shard_label(label, i, shards.len())];
                bytes.extend_from_slice(&buf[..shard.bytes as usize]);
            }
            bytes
        };
        assert_eq!(
            read_matrix(
                "text_head",
                cfg.text_out_vocab,
                cfg.temporal.d_model,
                QuantKind::Q8_0
            ),
            weights.text_head.bytes
        );
        assert_eq!(
            read_matrix(
                "temporal.1.gate_up",
                2 * cfg.temporal.dim_feedforward,
                cfg.temporal.d_model,
                QuantKind::Q4_K
            ),
            weights.temporal_blocks[1].gate_up.bytes
        );
        assert_eq!(
            read_matrix(
                "depth.5.linear_out",
                cfg.audio_vocab - 1,
                cfg.depth.d_model,
                QuantKind::Q8_0
            ),
            weights.depth_slices[5].linear_out.bytes
        );
        // Temporal embedding row space: stream tables concatenated.
        let emb_shards = &state.plan().upload_plan.temporal_emb_shards;
        let mut emb_bytes = Vec::new();
        for (i, shard) in emb_shards.iter().enumerate() {
            let buf = &buffers[&shard_label("temporal_emb", i, emb_shards.len())];
            emb_bytes.extend_from_slice(&buf[..shard.bytes as usize]);
        }
        let want_emb: Vec<u8> = weights
            .temporal_emb_tables
            .iter()
            .flat_map(|t| t.bytes.iter().copied())
            .collect();
        assert_eq!(emb_bytes, want_emb);
        // Norms.
        let norm_buf = &buffers["temporal.0.attn_norm"];
        let want_norm: Vec<u8> = weights.temporal_blocks[0]
            .attn_norm
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        assert_eq!(&norm_buf[..want_norm.len()], want_norm.as_slice());

        // Full CPU step parity from reconstructed weights would need
        // rebuilding every tensor; the byte checks above cover each
        // role class (matrix/head/emb/norm, sharded and not), and
        // the original weights step is finite as a sanity anchor.
        let mut cpu = CpuForward::new(&weights);
        let out = cpu
            .step(&FrameInput::pad(&cfg), StepOptions { read_logits: true })
            .unwrap();
        assert!(out.text_logits.unwrap().iter().all(|v| v.is_finite()));
    }

    #[test]
    fn capability_assessment_is_honest() {
        let cfg = ForwardConfig::moshi_shape(QuantKind::Q4_K);
        let opts = GpuForwardOptions::default();
        // No adapter.
        let r = assess_capability(&cfg, opts, None);
        assert!(!r.supported);
        assert!(r.reason.contains("WebGPU"), "{}", r.reason);
        assert!(r.resident_bytes > 6_000_000_000, "{}", r.resident_bytes);
        // Phone-class limits: 64 MiB binding.
        let phone = CapabilityLimits {
            max_buffer_size: 256 * 1024 * 1024,
            max_storage_buffer_binding_size: 64 * 1024 * 1024,
            max_storage_buffers_per_shader_stage: 8,
            max_compute_workgroups_per_dimension: 65535,
            max_compute_workgroup_size_x: 256,
            max_uniform_buffer_binding_size: 65536,
        };
        let r = assess_capability(&cfg, opts, Some(("phone-gpu", phone)));
        assert!(!r.supported);
        assert!(
            r.reason.contains("maxStorageBufferBindingSize"),
            "{}",
            r.reason
        );
        assert_eq!(r.adapter, "phone-gpu");
        // Desktop-class limits pass, with the memory caveat stated.
        let desktop = CapabilityLimits {
            max_buffer_size: 2 * 1024 * 1024 * 1024,
            max_storage_buffer_binding_size: 1024 * 1024 * 1024,
            ..phone
        };
        let r = assess_capability(&cfg, opts, Some(("desktop-gpu", desktop)));
        assert!(r.supported, "{}", r.reason);
        assert!(r.reason.contains("cannot pre-check"), "{}", r.reason);
        // Exactly 128 MiB binding passes the binding check.
        let exact = CapabilityLimits {
            max_storage_buffer_binding_size: 128 * 1024 * 1024,
            ..desktop
        };
        assert!(assess_capability(&cfg, opts, Some(("exact", exact))).supported);
    }
}
