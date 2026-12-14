//! Upload planning for the GPU forward (v0.3 real weights): every
//! GPU buffer the forward will create, its size, and the dispatch
//! count, computed **before** any allocation so stock-shape
//! invariants are testable headlessly (no GPU in the dev VM).
//!
//! The binding cap is the conservative WebGPU default
//! `max_storage_buffer_binding_size` = 128 MiB. The device layer
//! requests the adapter's full limits, but the plan shards to the
//! cap regardless (or to the adapter limit when smaller), so the
//! same layout works in a browser tab and on desktop Metal:
//!
//! - **Embeddings** are Q8_0 (the checkpoint's native format; the
//!   f32 tables were a single ~1.06 GB buffer). Temporal tables
//!   concatenate into one row space (64,785 rows x 4352 B = 281.9 MB
//!   at stock shape) partitioned into <= [`MAX_EMB_SHARDS`] row
//!   shards (3 at the 128 MiB cap), gathered by
//!   `embed_gather_q8_sharded` in one dispatch. Depth slice tables
//!   shard the same way (slice 0 is 34.8 MB: one shard at cap).
//! - **Matrices** row-shard when over cap: one extra matvec dispatch
//!   per extra shard, writing its row range via the kernel's
//!   existing `y_off` param (partial-sum / column sharding is
//!   unnecessary — rows are independent). At stock Q8 only the text
//!   head (139.3 MB) shards: +1 dispatch, 949 total vs 948 base.
//! - **KV** is f16 by default: 24.6 MB per K/V buffer per temporal
//!   layer, ~1.57 GB total vs ~3.15 GB f32. KV buffers are not
//!   sharded (attention binds one K and one V); the plan errors if
//!   `context * d_model * elem_bytes` exceeds the cap, which at
//!   stock width means context > 16384 (f16) — far past Moshi's 3000.
//!
//! [`UploadPlan`] mirrors `gpu_forward::Builder`'s allocations;
//! construction asserts the built dispatch count equals the plan's.

use crate::depth::QuantKind;
use crate::forward::ForwardConfig;
use crate::gpu_sampling::FrameSampling;

/// Conservative storage-binding cap: WebGPU default
/// `max_storage_buffer_binding_size` (128 MiB).
pub const DEFAULT_BINDING_CAP: u64 = 128 * 1024 * 1024;

/// Shard bindings in `embed_gather_q8_sharded` (plus tokens, offsets,
/// proj, out = 8 storage bindings, the WebGPU default per-stage cap).
pub const MAX_EMB_SHARDS: usize = 4;

/// Options controlling layout + sampling for one `GpuForward`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GpuForwardOptions {
    /// Max bytes per storage-buffer binding. Shard to this even if
    /// the adapter allows more; use `min(adapter_limit, cap)` at
    /// construction. Must be >= the largest single row / scratch
    /// buffer (the plan errors otherwise, naming the buffer).
    pub binding_cap: u64,
    /// Store KV as packed f16 (default) vs f32. f32 exists for
    /// exact-parity GPU tests against the CPU oracle.
    pub kv_f16: bool,
    /// Text/depth sampling (default greedy, seed 0).
    pub sampling: FrameSampling,
    /// Uniform arena slot stride (adapter
    /// `min_uniform_buffer_offset_alignment`, 256 by default).
    /// Only affects plan accounting for the arenas.
    pub uniform_stride: usize,
}

impl Default for GpuForwardOptions {
    fn default() -> Self {
        Self {
            binding_cap: DEFAULT_BINDING_CAP,
            kv_f16: true,
            sampling: FrameSampling::default(),
            uniform_stride: 256,
        }
    }
}

/// One row range of a sharded row-major matrix/table.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RowShard {
    pub row_start: usize,
    pub row_count: usize,
    /// Byte offset of `row_start` in the unsharded layout.
    pub byte_offset: u64,
    /// Packed bytes in this shard (`row_count * row_bytes`).
    pub bytes: u64,
}

impl RowShard {
    pub fn row_end(&self) -> usize {
        self.row_start + self.row_count
    }
}

/// Partition `rows` rows of `row_bytes` into the fewest contiguous
/// shards each <= `cap` bytes. Errors if one row alone exceeds cap.
pub fn plan_row_shards(rows: usize, row_bytes: usize, cap: u64) -> Result<Vec<RowShard>, String> {
    if rows == 0 || row_bytes == 0 {
        return Err(format!(
            "cannot shard empty matrix ({rows} rows x {row_bytes} B)"
        ));
    }
    if row_bytes as u64 > cap {
        return Err(format!(
            "single row of {row_bytes} B exceeds binding cap {cap} B; \
             column sharding would be required (not implemented)"
        ));
    }
    let rows_per_shard = (cap / row_bytes as u64) as usize;
    let mut shards = Vec::new();
    let mut start = 0usize;
    while start < rows {
        let count = rows_per_shard.min(rows - start);
        shards.push(RowShard {
            row_start: start,
            row_count: count,
            byte_offset: start as u64 * row_bytes as u64,
            bytes: count as u64 * row_bytes as u64,
        });
        start += count;
    }
    Ok(shards)
}

/// Packed row bytes for a quantized matrix row of `cols` weights.
pub fn quant_row_bytes(quant: QuantKind, cols: usize) -> usize {
    match quant {
        QuantKind::Q8_0 => (cols / 32) * 34,
        QuantKind::Q4_K => (cols / 256) * 144,
    }
}

/// Embedding row bytes: embeddings are always Q8_0 in v0.3 (the
/// checkpoint format), whatever the matrix quant is.
pub fn emb_row_bytes(dim: usize) -> usize {
    quant_row_bytes(QuantKind::Q8_0, dim)
}

/// Round up to a multiple of 4 (wgpu buffer sizes / write lengths).
pub fn padded4(n: u64) -> u64 {
    n.div_ceil(4) * 4
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BufferKind {
    Weights,
    Embeddings,
    Norms,
    Kv,
    Scratch,
    Logits,
    Tokens,
    Uniforms,
    Staging,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BufferSpec {
    pub label: String,
    pub kind: BufferKind,
    /// Allocated size in bytes (padded to 4 where the builder pads).
    pub bytes: u64,
    /// True if bound as a storage buffer (subject to the cap).
    /// Uniform arenas and the staging buffer are not storage-bound.
    pub storage: bool,
}

/// Complete buffer + dispatch accounting for one forward config.
#[derive(Debug, Clone)]
pub struct UploadPlan {
    pub config: ForwardConfig,
    pub options: GpuForwardOptions,
    pub buffers: Vec<BufferSpec>,
    pub dispatches: usize,
    pub temporal_dispatches: usize,
    pub depth_dispatches: usize,
    /// Temporal embedding shards over the concatenated row space.
    pub temporal_emb_shards: Vec<RowShard>,
    /// Per-depth-slice embedding shards.
    pub depth_emb_shards: Vec<Vec<RowShard>>,
}

struct Planner {
    config: ForwardConfig,
    options: GpuForwardOptions,
    buffers: Vec<BufferSpec>,
}

impl Planner {
    fn buffer(&mut self, label: String, kind: BufferKind, bytes: u64) -> Result<(), String> {
        let bytes = padded4(bytes.max(4));
        if bytes > self.options.binding_cap {
            return Err(format!(
                "buffer {label} is {bytes} B, over binding cap {} B \
                 (this buffer kind is not sharded)",
                self.options.binding_cap
            ));
        }
        self.buffers.push(BufferSpec {
            label,
            kind,
            bytes,
            storage: true,
        });
        Ok(())
    }

    /// Add a quantized matrix, sharded by rows; returns its dispatch
    /// count (one matvec per shard).
    fn matrix(
        &mut self,
        label: &str,
        rows: usize,
        cols: usize,
        quant: QuantKind,
    ) -> Result<usize, String> {
        let row_bytes = quant_row_bytes(quant, cols);
        let shards = plan_row_shards(rows, row_bytes, self.options.binding_cap)
            .map_err(|e| format!("{label}: {e}"))?;
        for (i, shard) in shards.iter().enumerate() {
            let name = if shards.len() > 1 {
                format!("{label}#{i}")
            } else {
                label.to_string()
            };
            // Shard bytes are already <= cap by construction; route
            // through buffer() anyway so padding is accounted.
            self.buffer(name, BufferKind::Weights, shard.bytes)?;
        }
        Ok(shards.len())
    }

    fn emb_table(&mut self, label: &str, rows: usize, dim: usize) -> Result<Vec<RowShard>, String> {
        let shards = plan_row_shards(rows, emb_row_bytes(dim), self.options.binding_cap)
            .map_err(|e| format!("{label}: {e}"))?;
        if shards.len() > MAX_EMB_SHARDS {
            return Err(format!(
                "{label}: {rows} rows x {} B needs {} shards at cap {} B, \
                 but embed_gather_q8_sharded binds at most {MAX_EMB_SHARDS}; \
                 raise the binding cap to at least {} B",
                emb_row_bytes(dim),
                shards.len(),
                self.options.binding_cap,
                (rows as u64 * emb_row_bytes(dim) as u64).div_ceil(MAX_EMB_SHARDS as u64),
            ));
        }
        for (i, shard) in shards.iter().enumerate() {
            let name = if shards.len() > 1 {
                format!("{label}#{i}")
            } else {
                label.to_string()
            };
            self.buffer(name, BufferKind::Embeddings, shard.bytes)?;
        }
        Ok(shards)
    }

    /// One transformer block's weight buffers; returns dispatch count
    /// for the block's matvecs (4 matrices, sharded) — caller adds
    /// the fixed non-matvec dispatches.
    fn block_weights(
        &mut self,
        prefix: &str,
        t: &moshi_core::TransformerConfig,
    ) -> Result<usize, String> {
        let (d, ff) = (t.d_model, t.dim_feedforward);
        self.buffer(
            format!("{prefix}.attn_norm"),
            BufferKind::Norms,
            (d * 4) as u64,
        )?;
        let mut matvecs = self.matrix(&format!("{prefix}.qkv"), 3 * d, d, self.config.quant)?;
        matvecs += self.matrix(&format!("{prefix}.wo"), d, d, self.config.quant)?;
        self.buffer(
            format!("{prefix}.ffn_norm"),
            BufferKind::Norms,
            (d * 4) as u64,
        )?;
        matvecs += self.matrix(&format!("{prefix}.gate_up"), 2 * ff, d, self.config.quant)?;
        matvecs += self.matrix(&format!("{prefix}.down"), d, ff, self.config.quant)?;
        Ok(matvecs)
    }
}

impl UploadPlan {
    pub fn new(config: ForwardConfig, options: GpuForwardOptions) -> Result<Self, String> {
        config.validate()?;
        options.sampling.validate()?;
        if options.binding_cap == 0 {
            return Err("binding_cap must be > 0".into());
        }
        let (d, dd) = (config.temporal.d_model, config.depth.d_model);
        let (ff, dff) = (
            config.temporal.dim_feedforward,
            config.depth.dim_feedforward,
        );
        let cb = config.codebooks;
        let kv_elem = if options.kv_f16 { 2u64 } else { 4u64 };
        let mut p = Planner {
            config,
            options,
            buffers: Vec::new(),
        };

        // Temporal table segments are written into shard buffers at
        // row offsets; wgpu write offsets must be 4-aligned, so the
        // Q8 row size must be a multiple of 4 (d_model % 64 == 0;
        // stock/tiny/medium/wide all satisfy this).
        if !emb_row_bytes(d).is_multiple_of(4) {
            return Err(format!(
                "temporal d_model {d}: Q8 embedding row {} B is not 4-aligned; \
                 d_model must be a multiple of 64 for sharded embedding upload",
                emb_row_bytes(d)
            ));
        }
        // Temporal embeddings: concatenated row space
        // [text, own x cb, user x cb].
        let temporal_emb_rows = config.text_in_vocab + 2 * cb * config.audio_vocab;
        let temporal_emb_shards = p.emb_table("temporal_emb", temporal_emb_rows, d)?;
        p.buffer(
            "temporal_emb_offsets".into(),
            BufferKind::Tokens,
            (config.num_streams() * 4) as u64,
        )?;
        p.buffer("zero_offsets".into(), BufferKind::Tokens, 4)?;
        p.buffer(
            "input_tokens".into(),
            BufferKind::Tokens,
            (config.num_streams() * 4) as u64,
        )?;
        p.buffer(
            "token_out".into(),
            BufferKind::Tokens,
            ((1 + cb) * 4) as u64,
        )?;
        p.buffer("rng_state".into(), BufferKind::Tokens, 4)?;
        p.buffer(
            "sample_scratch".into(),
            BufferKind::Scratch,
            (config.text_out_vocab.max(config.audio_vocab - 1) * 4) as u64,
        )?;

        // Temporal scratch + KV.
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
            p.buffer(label.into(), BufferKind::Scratch, (elems * 4) as u64)?;
        }
        for layer in 0..config.temporal.num_layers {
            for kv in ["k", "v"] {
                p.buffer(
                    format!("temporal_{kv}_cache.{layer}"),
                    BufferKind::Kv,
                    config.temporal.context as u64 * d as u64 * kv_elem,
                )?;
            }
        }
        // Depth scratch + KV (shared across slices).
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
            p.buffer(label.into(), BufferKind::Scratch, (elems * 4) as u64)?;
        }
        for layer in 0..config.depth.num_layers {
            for kv in ["k", "v"] {
                p.buffer(
                    format!("depth_{kv}_cache.{layer}"),
                    BufferKind::Kv,
                    config.depth.context as u64 * dd as u64 * kv_elem,
                )?;
            }
        }
        p.buffer(
            "text_logits".into(),
            BufferKind::Logits,
            (config.text_out_vocab * 4) as u64,
        )?;
        p.buffer(
            "depth_logits".into(),
            BufferKind::Logits,
            (cb * (config.audio_vocab - 1) * 4) as u64,
        )?;

        // Temporal stage dispatches: embed_gather + per layer
        // (12 fixed incl. 4 matvecs, +1 per extra matrix shard) +
        // out_norm + text_head shards + sample.
        let mut temporal_dispatches = 1usize;
        for layer in 0..config.temporal.num_layers {
            let matvecs = p.block_weights(&format!("temporal.{layer}"), &config.temporal)?;
            temporal_dispatches += 8 + matvecs; // 12 = 8 fixed + 4 matvecs
        }
        p.buffer("out_norm".into(), BufferKind::Norms, (d * 4) as u64)?;
        temporal_dispatches += 1; // out_norm rms
        temporal_dispatches +=
            p.matrix("text_head", config.text_out_vocab, d, config.head_quant())?;
        temporal_dispatches += 1; // sample

        // Depth stage: per slice linear_in shards + embed_gather +
        // per layer (11 = 7 fixed + 4 matvecs) + head shards + sample.
        let mut depth_dispatches = 0usize;
        let mut depth_emb_shards = Vec::with_capacity(cb);
        for s in 0..cb {
            let in_vocab = if s == 0 {
                config.text_in_vocab
            } else {
                config.audio_vocab
            };
            depth_dispatches += p.matrix(&format!("depth.{s}.linear_in"), dd, d, config.quant)?;
            depth_emb_shards.push(p.emb_table(&format!("depth.{s}.emb"), in_vocab, dd)?);
            depth_dispatches += 1; // embed gather-add
            for layer in 0..config.depth.num_layers {
                let matvecs = p.block_weights(&format!("depth.{s}.{layer}"), &config.depth)?;
                depth_dispatches += 7 + matvecs;
            }
            depth_dispatches += p.matrix(
                &format!("depth.{s}.linear_out"),
                config.audio_vocab - 1,
                dd,
                config.head_quant(),
            )?;
            depth_dispatches += 1; // sample
        }

        let dispatches = temporal_dispatches + depth_dispatches;

        // Uniform arenas + staging (not storage-bound; accounted for
        // total memory, exempt from the binding cap).
        let stride = options.uniform_stride.max(64) as u64;
        let dynamic_sites = 3 * config.temporal.num_layers as u64;
        let static_sites = dispatches as u64 - dynamic_sites;
        for (label, sites) in [
            ("uniforms_static", static_sites),
            ("uniforms_dynamic", dynamic_sites),
        ] {
            p.buffers.push(BufferSpec {
                label: label.into(),
                kind: BufferKind::Uniforms,
                bytes: (sites * stride).max(stride),
                storage: false,
            });
        }
        let align256 = |n: u64| n.div_ceil(256) * 256;
        let staging = align256(((1 + cb) * 4) as u64)
            + 256
            + align256((config.text_out_vocab * 4) as u64)
            + align256((cb * (config.audio_vocab - 1) * 4) as u64);
        p.buffers.push(BufferSpec {
            label: "readback_staging".into(),
            kind: BufferKind::Staging,
            bytes: staging,
            storage: false,
        });

        Ok(Self {
            config,
            options,
            buffers: p.buffers,
            dispatches,
            temporal_dispatches,
            depth_dispatches,
            temporal_emb_shards,
            depth_emb_shards,
        })
    }

    pub fn total_bytes(&self) -> u64 {
        self.buffers.iter().map(|b| b.bytes).sum()
    }

    pub fn bytes_by_kind(&self, kind: BufferKind) -> u64 {
        self.buffers
            .iter()
            .filter(|b| b.kind == kind)
            .map(|b| b.bytes)
            .sum()
    }

    /// Checkpoint-resident bytes: matrices + embeddings + norms.
    /// At stock Q8 this equals the GGUF tensor-data size exactly.
    pub fn weight_bytes(&self) -> u64 {
        self.bytes_by_kind(BufferKind::Weights)
            + self.bytes_by_kind(BufferKind::Embeddings)
            + self.bytes_by_kind(BufferKind::Norms)
    }

    pub fn kv_bytes(&self) -> u64 {
        self.bytes_by_kind(BufferKind::Kv)
    }

    pub fn max_storage_buffer(&self) -> Option<&BufferSpec> {
        self.buffers
            .iter()
            .filter(|b| b.storage)
            .max_by_key(|b| b.bytes)
    }

    /// Every storage buffer within the cap (the plan's core promise;
    /// construction already enforces it, this re-checks for tests).
    pub fn storage_within_cap(&self) -> bool {
        self.buffers
            .iter()
            .filter(|b| b.storage)
            .all(|b| b.bytes <= self.options.binding_cap)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::forward::ForwardConfig;

    #[test]
    fn row_shard_partitioning() {
        // Stock text head: 32000 rows x 4352 B = 139,264,000 > 128 MiB.
        let shards = plan_row_shards(32000, 4352, DEFAULT_BINDING_CAP).unwrap();
        assert_eq!(shards.len(), 2);
        assert_eq!(shards[0].row_count, 30840); // floor(128MiB / 4352)
        assert_eq!(shards[1].row_start, 30840);
        assert_eq!(shards[1].row_count, 1160);
        assert_eq!(shards.iter().map(|s| s.bytes).sum::<u64>(), 32000 * 4352);
        assert!(shards.iter().all(|s| s.bytes <= DEFAULT_BINDING_CAP));
        // Exact fit and single row.
        assert_eq!(plan_row_shards(10, 100, 1000).unwrap().len(), 1);
        assert_eq!(plan_row_shards(1, 100, 100).unwrap().len(), 1);
        // Row larger than cap errors.
        assert!(plan_row_shards(10, 2000, 1000).is_err());
        assert!(plan_row_shards(0, 100, 1000).is_err());
    }

    #[test]
    fn stock_shape_plan_invariants_q8() {
        let cfg = ForwardConfig::moshi_shape(QuantKind::Q8_0);
        let plan = UploadPlan::new(cfg, GpuForwardOptions::default()).unwrap();
        // Every storage binding within the 128 MiB cap.
        assert!(plan.storage_within_cap());
        let max = plan.max_storage_buffer().unwrap();
        assert!(
            max.bytes <= DEFAULT_BINDING_CAP,
            "{} = {}",
            max.label,
            max.bytes
        );
        // Temporal embeddings: 3 shards covering 64,785 rows.
        assert_eq!(plan.temporal_emb_shards.len(), 3);
        assert_eq!(
            plan.temporal_emb_shards
                .iter()
                .map(|s| s.row_count)
                .sum::<usize>(),
            32001 + 16 * 2049
        );
        // Depth slice 0 emb fits one shard; all slices single-shard.
        assert!(plan.depth_emb_shards.iter().all(|s| s.len() == 1));
        // Dispatches: 948 base + 1 extra text-head shard.
        assert_eq!(cfg.total_dispatches(), 948);
        assert_eq!(plan.dispatches, 949);
        assert_eq!(plan.temporal_dispatches, 389);
        assert_eq!(plan.depth_dispatches, 560);
        // Weight bytes == GGUF tensor-data bytes of the real
        // checkpoint (file 8,169,420,704 - data_offset 46,240),
        // verified header fixture in docs/GGUF.md. This is the
        // total-bytes-accounted invariant: no tensor missing/extra.
        assert_eq!(plan.weight_bytes(), 8_169_420_704 - 46_240);
        // KV f16: temporal 32*2*3000*4096*2 + depth 6*2*8*1024*2.
        assert_eq!(
            plan.kv_bytes(),
            32 * 2 * 3000 * 4096 * 2 + 6 * 2 * 8 * 1024 * 2
        );
        assert_eq!(plan.kv_bytes(), 1_573_060_608);
        // Total accounted = sum of parts.
        let parts: u64 = [
            BufferKind::Weights,
            BufferKind::Embeddings,
            BufferKind::Norms,
            BufferKind::Kv,
            BufferKind::Scratch,
            BufferKind::Logits,
            BufferKind::Tokens,
            BufferKind::Uniforms,
            BufferKind::Staging,
        ]
        .iter()
        .map(|k| plan.bytes_by_kind(*k))
        .sum();
        assert_eq!(plan.total_bytes(), parts);
        eprintln!(
            "stock plan: {} buffers, total {:.3} GB, weights {:.3} GB, kv {:.3} GB, \
             max storage {} = {} B, dispatches {}",
            plan.buffers.len(),
            plan.total_bytes() as f64 / 1e9,
            plan.weight_bytes() as f64 / 1e9,
            plan.kv_bytes() as f64 / 1e9,
            max.label,
            max.bytes,
            plan.dispatches,
        );
    }

    #[test]
    fn stock_shape_f32_kv_and_q4_variants() {
        let cfg = ForwardConfig::moshi_shape(QuantKind::Q8_0);
        let f32_plan = UploadPlan::new(
            cfg,
            GpuForwardOptions {
                kv_f16: false,
                ..Default::default()
            },
        )
        .unwrap();
        // f32 KV is exactly 2x f16 (the before/after math).
        let f16_plan = UploadPlan::new(cfg, GpuForwardOptions::default()).unwrap();
        assert_eq!(f32_plan.kv_bytes(), 2 * f16_plan.kv_bytes());
        assert_eq!(f32_plan.kv_bytes(), 3_146_121_216);
        assert!(f32_plan.storage_within_cap());
        // Mixed quant (browser shards): Q4_K matrices, Q8_0
        // embeddings AND heads, f32 norms. The Q8 text head
        // (139.3 MB) still row-shards in two, so dispatches stay
        // 949; embeddings stay Q8 (3 shards). Weight bytes equal
        // the shard plan total exactly — the mixed-quant
        // no-tensor-missing invariant (docs/Q4K-SHARDS.md).
        let q4_cfg = ForwardConfig::moshi_shape(QuantKind::Q4_K);
        let q4 = UploadPlan::new(q4_cfg, GpuForwardOptions::default()).unwrap();
        assert_eq!(q4.dispatches, 949);
        assert_eq!(q4.temporal_emb_shards.len(), 3);
        assert!(q4.storage_within_cap());
        assert_eq!(q4.weight_bytes(), 4_555_981_568);
        assert_eq!(
            q4.weight_bytes(),
            moshi_core::shard::moshika_q4k_plan().total_bytes
        );
        assert_eq!(q4_cfg.weight_bytes(), q4.weight_bytes());
        assert!(q4.weight_bytes() < f16_plan.weight_bytes());
    }

    #[test]
    fn small_cap_shards_more_and_emb_shard_limit_errors() {
        let cfg = ForwardConfig::moshi_shape(QuantKind::Q8_0);
        // 90 MiB cap: emb still 3 shards, gate_up (98.0 MB) now
        // shards per temporal layer (+32 dispatches).
        let plan = UploadPlan::new(
            cfg,
            GpuForwardOptions {
                binding_cap: 90 * 1024 * 1024,
                ..Default::default()
            },
        )
        .unwrap();
        assert!(plan.storage_within_cap());
        assert_eq!(plan.dispatches, 949 + 32);
        // 64 MiB cap: temporal emb needs 5 shards > MAX_EMB_SHARDS.
        let err = UploadPlan::new(
            cfg,
            GpuForwardOptions {
                binding_cap: 64 * 1024 * 1024,
                ..Default::default()
            },
        )
        .unwrap_err();
        assert!(err.contains("shards"), "{err}");
    }

    #[test]
    fn tiny_and_medium_plans() {
        for cfg in [
            ForwardConfig::tiny(),
            ForwardConfig::medium(QuantKind::Q8_0),
            ForwardConfig::medium(QuantKind::Q4_K),
            ForwardConfig::wide(QuantKind::Q8_0),
        ] {
            let plan = UploadPlan::new(cfg, GpuForwardOptions::default()).unwrap();
            assert!(plan.storage_within_cap());
            // Nothing shards at these sizes: plan == base formula.
            assert_eq!(plan.dispatches, cfg.total_dispatches());
            assert_eq!(plan.temporal_emb_shards.len(), 1);
        }
    }
}
