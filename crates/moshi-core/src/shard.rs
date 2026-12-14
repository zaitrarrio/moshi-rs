//! Q4_K shard pipeline: Q8 GGUF -> browser-loadable shards + manifest.
//!
//! The browser cannot take the 8.17 GB Q8 checkpoint as one file
//! (Cache API / tab memory / single-buffer limits), so the LM is
//! repacked into shards of at most [`MAX_SHARD_BYTES`] (512 MiB)
//! with a JSON manifest mapping every tensor to `(shard, offset,
//! byte_len, type)`. Tensors are never split across shards — the
//! largest planned tensor is 139 MB, well under the cap — and are
//! packed in logical order (embeddings, temporal layers 0..31,
//! text head, depformer slices) so a loader can upload layer by
//! layer as shards arrive. Tensor offsets inside a shard are
//! 32-byte aligned for GPU buffer upload.
//!
//! Precision policy ([`output_type`]), decided 2026-12-13:
//! * **Norms / 1-D tensors stay at source precision** (F32 in the
//!   real checkpoint): 161 tensors, 1.46 MB total — quantizing them
//!   saves nothing and RMSNorm gains multiply every activation.
//! * **Embeddings and output heads stay Q8_0** (copied verbatim
//!   from the Q8 source, no requantization loss): text/audio/
//!   depformer embedding rows are added directly into the residual
//!   stream and head rows produce logits directly — neither gets
//!   the error-averaging over a 1024–11264-wide dot product that
//!   transformer matrices get, and logit error directly perturbs
//!   sampling. Cost vs all-Q4_K: +230 MB (+5.3%).
//! * **Everything else (temporal + depformer transformer matrices,
//!   depformer `linear_in`) becomes Q4_K.**
//!
//! Exact Moshika plan from the verified 523-tensor manifest shapes
//! (no GGUF download needed; [`moshika_q4k_plan`] + its test):
//! **4,555,981,568 bytes total in 9 shards** (Q4_K 4,065,067,008 +
//! Q8_0 489,456,384 + F32 1,458,176). That corrects the earlier
//! "~4.4 GB" estimate, which was the all-Q4_K number
//! (4,325,649,152 bytes) before the embedding/head policy.
//!
//! Conversion ([`convert_to_shards`], native only) streams: the
//! source is memory-mapped ([`crate::gguf::MmapGguf`]) and each
//! tensor is processed in bounded chunks, so peak RAM is a few MB
//! of chunk buffers regardless of checkpoint size. Shards are
//! written first and `manifest.json` last — a directory without a
//! manifest is an incomplete conversion and must not be published.
//! Each shard's SHA-256 is computed while writing and recorded in
//! the manifest; the web loader verifies it after download.

use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::gguf::{GgufType, TensorInfo};
use crate::manifest::WeightManifest;

/// Default shard cap: 512 MiB.
pub const MAX_SHARD_BYTES: u64 = 512 * 1024 * 1024;
/// Tensor offset alignment inside a shard.
pub const SHARD_ALIGNMENT: u64 = 32;
/// Manifest file name written beside the shards.
pub const MANIFEST_FILE: &str = "manifest.json";

#[derive(Debug, Error)]
pub enum ShardError {
    #[error("tensor {name} is {bytes} bytes, larger than the shard cap {cap}")]
    TensorTooLarge { name: String, bytes: u64, cap: u64 },
    #[error("tensor {name} has unknown/unsupported type {ty} for conversion")]
    UnsupportedType { name: String, ty: GgufType },
    #[error("shard cap {0} is zero or below the {SHARD_ALIGNMENT}-byte alignment")]
    BadCap(u64),
    #[error(transparent)]
    Gguf(#[from] crate::gguf::GgufError),
    #[error(transparent)]
    Io(#[from] std::io::Error),
    #[error(transparent)]
    Json(#[from] serde_json::Error),
}

pub type Result<T> = std::result::Result<T, ShardError>;

/// Why a tensor got its output type; recorded in the manifest.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum TensorCategory {
    /// RMSNorm alpha / other 1-D: kept at source precision.
    Norm,
    /// Embedding table: kept Q8_0 (direct residual-stream add).
    Embedding,
    /// Output head: kept Q8_0 (direct logits).
    Head,
    /// Transformer / projection matrix: Q4_K.
    Matrix,
    /// Shape not Q4_K/Q8_0 block-aligned: kept at source precision
    /// rather than padded (padding would change numel semantics).
    Unaligned,
}

impl TensorCategory {
    pub fn rationale(self) -> &'static str {
        match self {
            Self::Norm => "1-D norm/bias kept at source precision (tiny, multiplies activations)",
            Self::Embedding => "embedding rows added directly to residual stream; kept Q8_0",
            Self::Head => "head rows produce logits directly; kept Q8_0",
            Self::Matrix => "transformer/projection matrix; Q4_K (dot-product error averaging)",
            Self::Unaligned => "numel not block-aligned for Q4_K/Q8_0; kept at source precision",
        }
    }
}

/// `depformer.<slice>.<leaf>` exactly — not the depformer
/// transformer's own `gating.linear_out.weight` matrices, which are
/// ordinary Q4_K matrices despite the similar suffix.
fn is_depformer_leaf(name: &str, leaf: &str) -> bool {
    let parts: Vec<&str> = name.split('.').collect();
    parts.len() == 4
        && parts[0] == "depformer"
        && parts[1].parse::<usize>().is_ok()
        && parts[2] == leaf
        && parts[3] == "weight"
}

fn is_embedding(name: &str) -> bool {
    if name == "text_emb.weight" || is_depformer_leaf(name, "emb") {
        return true;
    }
    // emb.<stream>.weight (temporal audio embeddings)
    let parts: Vec<&str> = name.split('.').collect();
    parts.len() == 3
        && parts[0] == "emb"
        && parts[1].parse::<usize>().is_ok()
        && parts[2] == "weight"
}

fn is_head(name: &str) -> bool {
    name == "text_linear.weight" || is_depformer_leaf(name, "linear_out")
}

/// Output type + category for one tensor under the policy above.
/// `dims` is GGUF order; a tensor is "1-D" if its logical shape is.
pub fn output_type(name: &str, dims: &[u64], source: GgufType) -> (GgufType, TensorCategory) {
    let numel: u64 = dims.iter().product();
    let logical_len = dims.iter().filter(|&&d| d > 1).count();
    if logical_len <= 1 || name.ends_with(".alpha") {
        return (source, TensorCategory::Norm);
    }
    if is_embedding(name) || is_head(name) {
        let cat = if is_embedding(name) {
            TensorCategory::Embedding
        } else {
            TensorCategory::Head
        };
        // Q8_0 needs 32-element blocks; every real embedding/head
        // qualifies. Anything else stays at source precision.
        if numel.is_multiple_of(32) {
            return (GgufType::Q8_0, cat);
        }
        return (source, TensorCategory::Unaligned);
    }
    if numel.is_multiple_of(256) {
        (GgufType::Q4_K, TensorCategory::Matrix)
    } else if numel.is_multiple_of(32) {
        // Too small/odd for Q4_K superblocks but Q8_0-aligned.
        (GgufType::Q8_0, TensorCategory::Unaligned)
    } else {
        (source, TensorCategory::Unaligned)
    }
}

/// One tensor placed in a shard.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PlannedTensor {
    pub name: String,
    /// GGUF-order dims (innermost first), as in the source header.
    pub dims: Vec<u64>,
    pub logical_shape: Vec<usize>,
    pub numel: u64,
    pub source_type: GgufType,
    #[serde(rename = "type")]
    pub ty: GgufType,
    pub category: TensorCategory,
    pub shard: usize,
    pub offset: u64,
    pub byte_len: u64,
}

/// One shard file in the plan (hash filled in by conversion).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PlannedShard {
    pub file: String,
    pub bytes: u64,
    pub tensor_count: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sha256: Option<String>,
}

/// A complete shard layout: which tensors where, exact byte totals.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ShardPlan {
    pub max_shard_bytes: u64,
    pub total_bytes: u64,
    pub shards: Vec<PlannedShard>,
    pub tensors: Vec<PlannedTensor>,
}

impl ShardPlan {
    /// Bytes by output type, e.g. `[("Q4_K", ...), ("Q8_0", ...)]`.
    pub fn bytes_by_type(&self) -> Vec<(GgufType, u64)> {
        let mut out: Vec<(GgufType, u64)> = Vec::new();
        for t in &self.tensors {
            match out.iter_mut().find(|(ty, _)| *ty == t.ty) {
                Some((_, n)) => *n += t.byte_len,
                None => out.push((t.ty, t.byte_len)),
            }
        }
        out.sort_by_key(|(_, n)| std::cmp::Reverse(*n));
        out
    }
}

pub fn shard_file_name(index: usize) -> String {
    format!("moshi-q4k-{index:03}.bin")
}

/// Order header tensors for packing: manifest logical order first
/// (embeddings -> temporal -> head -> depformer), then any tensors
/// the manifest does not know, in header order.
pub fn logical_order(tensors: &[TensorInfo]) -> Vec<TensorInfo> {
    let manifest = WeightManifest::moshika();
    let rank: std::collections::HashMap<&str, usize> = manifest
        .tensors
        .iter()
        .enumerate()
        .map(|(i, t)| (t.name.as_str(), i))
        .collect();
    let mut ordered: Vec<(usize, usize, TensorInfo)> = tensors
        .iter()
        .enumerate()
        .map(|(i, t)| {
            (
                rank.get(t.name.as_str()).copied().unwrap_or(usize::MAX),
                i,
                t.clone(),
            )
        })
        .collect();
    ordered.sort_by_key(|(r, i, _)| (*r, *i));
    ordered.into_iter().map(|(_, _, t)| t).collect()
}

/// Plan shards for tensors already in packing order. Greedy fill:
/// a tensor that would overflow the current shard starts the next
/// one (tensors are never split).
pub fn plan_shards(tensors: &[TensorInfo], max_shard_bytes: u64) -> Result<ShardPlan> {
    if max_shard_bytes < SHARD_ALIGNMENT {
        return Err(ShardError::BadCap(max_shard_bytes));
    }
    let mut plan = ShardPlan {
        max_shard_bytes,
        total_bytes: 0,
        shards: Vec::new(),
        tensors: Vec::with_capacity(tensors.len()),
    };
    let mut shard_bytes: u64 = 0;
    let mut shard_tensors: usize = 0;
    for info in tensors {
        let (ty, category) = output_type(&info.name, &info.dims, info.ty);
        let byte_len = ty
            .byte_len(info.numel())
            .ok_or(ShardError::UnsupportedType {
                name: info.name.clone(),
                ty,
            })?;
        if byte_len > max_shard_bytes {
            return Err(ShardError::TensorTooLarge {
                name: info.name.clone(),
                bytes: byte_len,
                cap: max_shard_bytes,
            });
        }
        let mut offset = shard_bytes.div_ceil(SHARD_ALIGNMENT) * SHARD_ALIGNMENT;
        if shard_tensors > 0 && offset + byte_len > max_shard_bytes {
            plan.shards.push(PlannedShard {
                file: shard_file_name(plan.shards.len()),
                bytes: shard_bytes,
                tensor_count: shard_tensors,
                sha256: None,
            });
            shard_tensors = 0;
            offset = 0;
        }
        plan.tensors.push(PlannedTensor {
            name: info.name.clone(),
            dims: info.dims.clone(),
            logical_shape: info.logical_shape(),
            numel: info.numel(),
            source_type: info.ty,
            ty,
            category,
            shard: plan.shards.len(),
            offset,
            byte_len,
        });
        shard_bytes = offset + byte_len;
        shard_tensors += 1;
    }
    if shard_tensors > 0 || plan.shards.is_empty() {
        plan.shards.push(PlannedShard {
            file: shard_file_name(plan.shards.len()),
            bytes: shard_bytes,
            tensor_count: shard_tensors,
            sha256: None,
        });
    }
    plan.total_bytes = plan.shards.iter().map(|s| s.bytes).sum();
    Ok(plan)
}

/// The exact Moshika Q4_K plan, computed from the verified manifest
/// shapes alone (no checkpoint download). This is the number the
/// web app's weights manager mirrors.
pub fn moshika_q4k_plan() -> ShardPlan {
    let manifest = WeightManifest::moshika();
    let tensors: Vec<TensorInfo> = manifest
        .tensors
        .iter()
        .map(|spec| TensorInfo {
            name: spec.name.clone(),
            // Manifest shapes are logical; GGUF dims are reversed.
            // Norms gain their real [d, 1, 1] padding so dims match
            // the header exactly.
            dims: if spec.dtype == "F32" {
                vec![spec.shape[0] as u64, 1, 1]
            } else {
                spec.shape.iter().rev().map(|&d| d as u64).collect()
            },
            ty: if spec.dtype == "F32" {
                GgufType::F32
            } else {
                GgufType::Q8_0
            },
            offset: 0,
        })
        .collect();
    plan_shards(&tensors, MAX_SHARD_BYTES).expect("moshika plan fits the shard cap")
}

/// The `manifest.json` written beside converted shards: the plan
/// plus provenance and per-shard SHA-256.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ShardManifest {
    pub format: String,
    pub version: u32,
    pub source_file: Option<String>,
    pub source_gguf_version: Option<u32>,
    pub tensor_count: usize,
    pub total_params: u64,
    pub policy: Vec<String>,
    #[serde(flatten)]
    pub plan: ShardPlan,
}

impl ShardManifest {
    pub fn new(plan: ShardPlan, source_file: Option<String>, gguf_version: Option<u32>) -> Self {
        let tensor_count = plan.tensors.len();
        let total_params = plan.tensors.iter().map(|t| t.numel).sum();
        Self {
            format: "moshi-q4k-shards".into(),
            version: 1,
            source_file,
            source_gguf_version: gguf_version,
            tensor_count,
            total_params,
            policy: [
                TensorCategory::Norm,
                TensorCategory::Embedding,
                TensorCategory::Head,
                TensorCategory::Matrix,
                TensorCategory::Unaligned,
            ]
            .iter()
            .map(|c| c.rationale().to_string())
            .collect(),
            plan,
        }
    }
}

// ------------------------------------------------------------ converter

/// Elements per conversion chunk. Bounds the f32 + quantized chunk
/// buffers to ~5 MB however large the tensor is.
#[cfg(not(target_arch = "wasm32"))]
const CHUNK_ELEMS: usize = 1 << 20;

/// Convert a GGUF source (typically the Q8 checkpoint, mmap-backed)
/// into shards + `manifest.json` under `out_dir`, streaming tensor
/// by tensor in logical order. `progress(tensors_done, tensors_total,
/// bytes_written)` is called after each tensor.
///
/// Tensors whose output type equals their source type are copied
/// verbatim (embeddings/heads/norms from a Q8 source lose nothing);
/// the rest are dequantized chunk-wise and requantized. Refuses to
/// overwrite an existing `manifest.json` unless `force` — a manifest
/// marks a complete, publishable conversion.
#[cfg(not(target_arch = "wasm32"))]
pub fn convert_to_shards<S: crate::gguf::TensorSource>(
    src: &S,
    source_file: Option<String>,
    out_dir: &std::path::Path,
    max_shard_bytes: u64,
    force: bool,
    progress: &mut dyn FnMut(usize, usize, u64),
) -> Result<ShardManifest> {
    use std::io::Write;

    let header = src.header();
    if header.tensors.is_empty() {
        return Err(ShardError::Io(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "source GGUF has no tensors",
        )));
    }
    let ordered = logical_order(&header.tensors);
    let mut plan = plan_shards(&ordered, max_shard_bytes)?;

    std::fs::create_dir_all(out_dir)?;
    let manifest_path = out_dir.join(MANIFEST_FILE);
    if manifest_path.exists() && !force {
        return Err(ShardError::Io(std::io::Error::new(
            std::io::ErrorKind::AlreadyExists,
            format!(
                "{} exists (complete conversion); pass force to overwrite",
                manifest_path.display()
            ),
        )));
    }

    // Remove stale shard files from an earlier (partial or forced)
    // conversion so the directory never mixes two conversions.
    for entry in std::fs::read_dir(out_dir)? {
        let entry = entry?;
        let name = entry.file_name();
        let name = name.to_string_lossy();
        if name.starts_with("moshi-q4k-") && name.ends_with(".bin") {
            std::fs::remove_file(entry.path())?;
        }
    }

    let total_tensors = plan.tensors.len();
    let mut bytes_written: u64 = 0;
    let mut current_shard: Option<usize> = None;
    let mut writer: Option<std::io::BufWriter<std::fs::File>> = None;
    let mut hasher = crate::sha256::Sha256::new();
    let mut shard_pos: u64 = 0;

    // Finish the open shard: flush and record its hash.
    macro_rules! finish_shard {
        () => {
            if let (Some(idx), Some(mut w)) = (current_shard.take(), writer.take()) {
                w.flush()?;
                let hash = std::mem::take(&mut hasher).finalize_hex();
                debug_assert_eq!(shard_pos, plan.shards[idx].bytes);
                plan.shards[idx].sha256 = Some(hash);
            }
        };
    }

    for (done, planned) in plan.tensors.clone().iter().enumerate() {
        if current_shard != Some(planned.shard) {
            finish_shard!();
            let path = out_dir.join(&plan.shards[planned.shard].file);
            writer = Some(std::io::BufWriter::with_capacity(
                1 << 20,
                std::fs::File::create(path)?,
            ));
            current_shard = Some(planned.shard);
            shard_pos = 0;
        }
        let w = writer.as_mut().expect("writer open for current shard");
        // Alignment padding before the tensor.
        if planned.offset > shard_pos {
            let pad = vec![0u8; (planned.offset - shard_pos) as usize];
            w.write_all(&pad)?;
            hasher.update(&pad);
            shard_pos += pad.len() as u64;
            bytes_written += pad.len() as u64;
        }
        debug_assert_eq!(shard_pos, planned.offset);

        let source_bytes = src.tensor_bytes(&planned.name)?;
        if planned.ty == planned.source_type {
            // Verbatim copy, chunked (no dequant/requant loss).
            for chunk in source_bytes.chunks(8 << 20) {
                w.write_all(chunk)?;
                hasher.update(chunk);
            }
        } else {
            convert_tensor_chunked(planned, source_bytes, w, &mut hasher)?;
        }
        shard_pos += planned.byte_len;
        bytes_written += planned.byte_len;
        progress(done + 1, total_tensors, bytes_written);
    }
    finish_shard!();

    let manifest = ShardManifest::new(plan, source_file, Some(header.version));
    let json = serde_json::to_string_pretty(&manifest)?;
    std::fs::write(&manifest_path, json)?;
    Ok(manifest)
}

/// Dequantize -> requantize one tensor in bounded chunks. Chunk
/// boundaries are multiples of 256 elements so Q4_K superblocks and
/// Q8_0 blocks never straddle chunks (the final chunk may be short
/// only when the tensor itself is, which the policy prevents for
/// quantized outputs).
#[cfg(not(target_arch = "wasm32"))]
fn convert_tensor_chunked(
    planned: &PlannedTensor,
    source_bytes: &[u8],
    w: &mut impl std::io::Write,
    hasher: &mut crate::sha256::Sha256,
) -> Result<()> {
    let numel = planned.numel as usize;
    let mut done_elems = 0usize;
    while done_elems < numel {
        let chunk_elems = CHUNK_ELEMS.min(numel - done_elems);
        let src_start =
            planned
                .source_type
                .byte_len(done_elems as u64)
                .ok_or(ShardError::UnsupportedType {
                    name: planned.name.clone(),
                    ty: planned.source_type,
                })? as usize;
        let src_len =
            planned
                .source_type
                .byte_len(chunk_elems as u64)
                .ok_or(ShardError::UnsupportedType {
                    name: planned.name.clone(),
                    ty: planned.source_type,
                })? as usize;
        let values = crate::gguf::dequantize_tensor(
            planned.source_type,
            &source_bytes[src_start..src_start + src_len],
            chunk_elems,
        )?;
        let encoded = match planned.ty {
            GgufType::Q4_K => crate::quant::quantize_q4_k(&values),
            GgufType::Q8_0 => crate::quant::quantize_q8_0(&values),
            GgufType::F32 => values.iter().flat_map(|v| v.to_le_bytes()).collect(),
            other => {
                return Err(ShardError::UnsupportedType {
                    name: planned.name.clone(),
                    ty: other,
                })
            }
        };
        debug_assert_eq!(
            encoded.len() as u64,
            planned.ty.byte_len(chunk_elems as u64).unwrap_or(0)
        );
        w.write_all(&encoded)?;
        hasher.update(&encoded);
        done_elems += chunk_elems;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn policy_categories() {
        let cases = [
            (
                "text_emb.weight",
                vec![4096, 32001],
                GgufType::Q8_0,
                TensorCategory::Embedding,
            ),
            (
                "emb.15.weight",
                vec![4096, 2049],
                GgufType::Q8_0,
                TensorCategory::Embedding,
            ),
            (
                "depformer.0.emb.weight",
                vec![1024, 32001],
                GgufType::Q8_0,
                TensorCategory::Embedding,
            ),
            (
                "text_linear.weight",
                vec![4096, 32000],
                GgufType::Q8_0,
                TensorCategory::Head,
            ),
            (
                "depformer.7.linear_out.weight",
                vec![1024, 2048],
                GgufType::Q8_0,
                TensorCategory::Head,
            ),
            (
                "transformer.layers.0.norm1.alpha",
                vec![4096, 1, 1],
                GgufType::F32,
                TensorCategory::Norm,
            ),
            (
                "out_norm.alpha",
                vec![4096, 1, 1],
                GgufType::F32,
                TensorCategory::Norm,
            ),
            (
                "transformer.layers.0.gating.linear_in.weight",
                vec![4096, 22528],
                GgufType::Q4_K,
                TensorCategory::Matrix,
            ),
            (
                "depformer.3.linear_in.weight",
                vec![4096, 1024],
                GgufType::Q4_K,
                TensorCategory::Matrix,
            ),
            (
                "depformer.3.transformer.layers.2.self_attn.in_proj_weight",
                vec![1024, 3072],
                GgufType::Q4_K,
                TensorCategory::Matrix,
            ),
            // Regression: depformer FFN down-projection is a matrix,
            // not a head, despite the linear_out suffix.
            (
                "depformer.3.transformer.layers.2.gating.linear_out.weight",
                vec![2816, 1024],
                GgufType::Q4_K,
                TensorCategory::Matrix,
            ),
        ];
        for (name, dims, want_ty, want_cat) in cases {
            let src = if want_cat == TensorCategory::Norm {
                GgufType::F32
            } else {
                GgufType::Q8_0
            };
            assert_eq!(output_type(name, &dims, src), (want_ty, want_cat), "{name}");
        }
        // Unaligned fallbacks.
        assert_eq!(
            output_type("odd.weight", &[100, 48], GgufType::Q8_0),
            (GgufType::Q8_0, TensorCategory::Unaligned) // 4800 % 256 != 0, % 32 == 0
        );
        assert_eq!(
            output_type("odder.weight", &[100, 3], GgufType::F32),
            (GgufType::F32, TensorCategory::Unaligned)
        );
    }

    #[test]
    fn moshika_plan_exact_numbers() {
        // The exact shard plan the web app mirrors, from the verified
        // 523-tensor manifest shapes (docs/Q4K-SHARDS.md).
        let plan = moshika_q4k_plan();
        assert_eq!(plan.tensors.len(), 523);
        assert_eq!(plan.shards.len(), 9);
        assert_eq!(plan.total_bytes, 4_555_981_568);
        let sizes: Vec<u64> = plan.shards.iter().map(|s| s.bytes).collect();
        assert_eq!(
            sizes,
            vec![
                513_237_248,
                500_318_208,
                514_457_600,
                526_286_848,
                514_457_600,
                526_286_848,
                514_457_600,
                512_147_456,
                434_332_160,
            ]
        );
        assert!(sizes.iter().all(|&s| s <= MAX_SHARD_BYTES));
        let counts: Vec<usize> = plan.shards.iter().map(|s| s.tensor_count).collect();
        assert_eq!(counts, vec![30, 27, 25, 29, 25, 29, 25, 21, 312]);
        assert_eq!(
            plan.bytes_by_type(),
            vec![
                (GgufType::Q4_K, 4_065_067_008),
                (GgufType::Q8_0, 489_456_384),
                (GgufType::F32, 1_458_176),
            ]
        );
        // Logical order: embeddings first, depformer last; offsets
        // 32-aligned and non-overlapping within each shard.
        assert_eq!(plan.tensors[0].name, "text_emb.weight");
        assert_eq!(plan.tensors[522].name, "depformer.7.linear_out.weight");
        for t in &plan.tensors {
            assert_eq!(t.offset % SHARD_ALIGNMENT, 0, "{}", t.name);
            assert!(t.offset + t.byte_len <= plan.shards[t.shard].bytes);
        }
        // All-Q4_K comparison number quoted in the docs.
        let all_q4: u64 = plan
            .tensors
            .iter()
            .map(|t| match t.category {
                TensorCategory::Norm => t.byte_len,
                _ => GgufType::Q4_K.byte_len(t.numel).unwrap(),
            })
            .sum();
        assert_eq!(all_q4, 4_325_649_152);
    }

    #[test]
    fn plan_rejects_oversize_tensor_and_bad_cap() {
        let big = vec![TensorInfo {
            name: "transformer.layers.0.gating.linear_in.weight".into(),
            dims: vec![4096, 22528],
            ty: GgufType::Q8_0,
            offset: 0,
        }];
        assert!(matches!(
            plan_shards(&big, 1024),
            Err(ShardError::TensorTooLarge { .. })
        ));
        assert!(matches!(plan_shards(&big, 16), Err(ShardError::BadCap(16))));
    }

    /// End-to-end converter test on a synthetic GGUF: mixed types,
    /// small shard cap forcing several shards, verbatim + requantized
    /// paths, manifest hashes and tensor bytes verified by reading
    /// the shards back.
    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn convert_synthetic_gguf_end_to_end() {
        use crate::gguf::{dequantize_tensor, write_gguf, GgufFile, TensorData};
        use crate::quant::{dequantize_q4_k, quantize_q8_0};

        fn pseudo(n: usize, seed: u64) -> Vec<f32> {
            let mut s = seed | 1;
            (0..n)
                .map(|_| {
                    s ^= s << 13;
                    s ^= s >> 7;
                    s ^= s << 17;
                    ((s >> 40) as f32 / (1u64 << 24) as f32) * 0.2 - 0.1
                })
                .collect()
        }

        // Shapes chosen to exercise every category at small size.
        let norm = pseudo(256, 1);
        let norm_b: Vec<u8> = norm.iter().flat_map(|v| v.to_le_bytes()).collect();
        let emb_src = pseudo(512 * 256, 2);
        let emb_b = quantize_q8_0(&emb_src);
        let mat_src = pseudo(1024 * 256, 3);
        let mat_b = quantize_q8_0(&mat_src);
        let head_src = pseudo(512 * 256, 4);
        let head_b = quantize_q8_0(&head_src);
        let f32_mat = pseudo(256 * 256, 5);
        let f32_mat_b: Vec<u8> = f32_mat.iter().flat_map(|v| v.to_le_bytes()).collect();

        let gguf = write_gguf(
            2,
            &[],
            &[
                TensorData {
                    name: "transformer.layers.0.norm1.alpha",
                    dims: &[256, 1, 1],
                    ty: GgufType::F32,
                    bytes: &norm_b,
                },
                TensorData {
                    name: "text_emb.weight",
                    dims: &[256, 512],
                    ty: GgufType::Q8_0,
                    bytes: &emb_b,
                },
                TensorData {
                    name: "transformer.layers.0.gating.linear_in.weight",
                    dims: &[256, 1024],
                    ty: GgufType::Q8_0,
                    bytes: &mat_b,
                },
                TensorData {
                    name: "text_linear.weight",
                    dims: &[256, 512],
                    ty: GgufType::Q8_0,
                    bytes: &head_b,
                },
                // F32 matrix (not in the real checkpoint) -> Q4_K path.
                TensorData {
                    name: "transformer.layers.0.self_attn.out_proj.weight",
                    dims: &[256, 256],
                    ty: GgufType::F32,
                    bytes: &f32_mat_b,
                },
            ],
        )
        .unwrap();
        let src = GgufFile::parse(&gguf).unwrap();

        let dir = std::env::temp_dir().join(format!("moshi-shard-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        // Cap small enough to force multiple shards (emb alone is
        // 139,264 bytes at Q8_0; mat is 147,456 at Q4_K).
        let cap = 200_000u64;
        let mut progress_calls = 0;
        let manifest = convert_to_shards(
            &src,
            Some("synthetic.gguf".into()),
            &dir,
            cap,
            false,
            &mut |done, total, _| {
                progress_calls += 1;
                assert!(done <= total);
            },
        )
        .unwrap();
        assert_eq!(progress_calls, 5);
        assert!(
            manifest.plan.shards.len() >= 3,
            "{:?}",
            manifest.plan.shards
        );
        assert!(manifest.plan.shards.iter().all(|s| s.bytes <= cap));
        assert_eq!(manifest.tensor_count, 5);
        assert_eq!(manifest.source_gguf_version, Some(2));

        // Manifest on disk parses and matches; hashes verify.
        let on_disk: ShardManifest =
            serde_json::from_str(&std::fs::read_to_string(dir.join(MANIFEST_FILE)).unwrap())
                .unwrap();
        assert_eq!(on_disk, manifest);
        let mut shard_bytes = Vec::new();
        for shard in &manifest.plan.shards {
            let bytes = std::fs::read(dir.join(&shard.file)).unwrap();
            assert_eq!(bytes.len() as u64, shard.bytes);
            assert_eq!(
                crate::sha256::sha256_hex(&bytes),
                shard.sha256.clone().unwrap()
            );
            shard_bytes.push(bytes);
        }
        let tensor_bytes = |name: &str| {
            let t = manifest
                .plan
                .tensors
                .iter()
                .find(|t| t.name == name)
                .unwrap();
            shard_bytes[t.shard][t.offset as usize..(t.offset + t.byte_len) as usize].to_vec()
        };
        // Verbatim paths are byte-identical to the source.
        assert_eq!(tensor_bytes("text_emb.weight"), emb_b);
        assert_eq!(tensor_bytes("text_linear.weight"), head_b);
        assert_eq!(tensor_bytes("transformer.layers.0.norm1.alpha"), norm_b);
        // Requantized matrix: Q4_K, close to the Q8-dequantized source.
        let mat_t = manifest
            .plan
            .tensors
            .iter()
            .find(|t| t.name.contains("linear_in"))
            .unwrap();
        assert_eq!(mat_t.ty, GgufType::Q4_K);
        let reference = dequantize_tensor(GgufType::Q8_0, &mat_b, mat_src.len()).unwrap();
        let approx = dequantize_q4_k(&tensor_bytes(&mat_t.name), mat_src.len());
        let err = crate::quant::quant_error(&reference, &approx);
        assert!(err.cosine > 0.99, "cosine {}", err.cosine);
        // F32 matrix also landed as Q4_K.
        let f32_t = manifest
            .plan
            .tensors
            .iter()
            .find(|t| t.name.contains("out_proj"))
            .unwrap();
        assert_eq!(
            (f32_t.source_type, f32_t.ty),
            (GgufType::F32, GgufType::Q4_K)
        );

        // Second conversion without force refuses (manifest exists);
        // with force it succeeds.
        assert!(convert_to_shards(&src, None, &dir, cap, false, &mut |_, _, _| {}).is_err());
        assert!(convert_to_shards(&src, None, &dir, cap, true, &mut |_, _, _| {}).is_ok());
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Real-tensor Q4_K requantization error, gated on a range-fetched
    /// Q8 tensor file: `MOSHI_Q8_TENSOR_BIN=/path/out_proj_q8.bin
    /// MOSHI_Q8_TENSOR_NUMEL=16777216 cargo test -p moshi-core --
    /// --ignored real_tensor_q4k_error --nocapture`.
    /// Measured 2026-12-13 on `transformer.layers.0.self_attn.
    /// out_proj.weight` (4096x4096, bytes 5439592736-5457418527 of
    /// kyutai/moshika-candle-q8 model.q8.gguf): see docs/Q4K-SHARDS.md.
    #[test]
    #[ignore = "needs MOSHI_Q8_TENSOR_BIN (range-fetched real Q8 tensor)"]
    fn real_tensor_q4k_error() {
        let path = std::env::var("MOSHI_Q8_TENSOR_BIN")
            .expect("set MOSHI_Q8_TENSOR_BIN to the range-fetched tensor bytes");
        let numel: usize = std::env::var("MOSHI_Q8_TENSOR_NUMEL")
            .expect("set MOSHI_Q8_TENSOR_NUMEL")
            .parse()
            .unwrap();
        let bytes = std::fs::read(path).unwrap();
        assert_eq!(
            bytes.len() as u64,
            GgufType::Q8_0.byte_len(numel as u64).unwrap()
        );
        let reference = crate::gguf::dequantize_tensor(GgufType::Q8_0, &bytes, numel).unwrap();
        let approx = crate::quant::dequantize_q4_k(&crate::quant::quantize_q4_k(&reference), numel);
        let err = crate::quant::quant_error(&reference, &approx);
        println!(
            "Q8->Q4_K requantization: n={} cosine={:.8} snr_db={:.3} max_abs_err={:.6} rmse={:.6}",
            err.n, err.cosine, err.snr_db, err.max_abs_err, err.rmse
        );
        assert!(err.cosine > 0.99);
    }
}
