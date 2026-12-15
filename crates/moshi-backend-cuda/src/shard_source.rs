//! [`ShardByteSource`]: [`WeightByteSource`] over a local Q4_K shard
//! directory (`manifest.json` + `moshi-q4k-*.bin`, the format
//! `moshi_core::shard::convert_to_shards` writes and the web loader
//! consumes; docs/Q4K-SHARDS.md).
//!
//! This is the missing byte source for a `QuantKind::Q4_K` CUDA
//! config: matrices are Q4_K, embeddings/heads Q8_0, norms F32 —
//! exactly the shard precision policy, and exactly what the stock
//! Q4_K launch plan requests (4,555,981,568 weight bytes over 523
//! tensors; cross-checked against `moshi_core::shard::
//! moshika_q4k_plan` in this module's tests). A Q8 GGUF cannot feed
//! that config (`GgufByteSource` errors on the type mismatch, by
//! design: raw-block upload, no conversion).
//!
//! Reads are slice reads: shard files stay open and each
//! `tensor_bytes` call seeks + reads exactly one tensor into a fresh
//! buffer, which the executor uploads and drops before the next
//! call. Peak host RAM is one tensor (largest stock tensor: the
//! 139 MB Q8 text embedding/head), never the whole 4.56 GB set.
//!
//! Integrity: with verification on (the default in
//! [`ShardByteSource::open`]) every shard's SHA-256 is streamed and
//! compared against the manifest at open time, before any tensor is
//! handed out; a shard with no recorded hash is an error in that
//! mode, not a silent skip. Verification is one extra read pass over
//! the shard set (~4.56 GB stock) — pass `verify_sha256: false` via
//! [`ShardByteSource::open_with_options`] when the bytes were just
//! verified by whoever fetched them (the server's download path
//! verifies each shard against the manifest as it lands).

use std::borrow::Cow;
use std::collections::HashMap;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

use moshi_core::gguf::GgufType;
use moshi_core::sha256::Sha256;
use moshi_core::shard::{ShardManifest, MANIFEST_FILE};

use crate::forward::{TensorFormat, WeightByteSource};

/// Options for [`ShardByteSource::open_with_options`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ShardSourceOptions {
    /// Stream-verify every shard's SHA-256 against the manifest at
    /// open. Default `true`; see module docs for when to skip.
    pub verify_sha256: bool,
}

impl Default for ShardSourceOptions {
    fn default() -> Self {
        Self {
            verify_sha256: true,
        }
    }
}

/// Weight bytes from a local shard directory. See module docs.
pub struct ShardByteSource {
    dir: PathBuf,
    manifest: ShardManifest,
    /// Tensor name -> index into `manifest.plan.tensors`.
    index: HashMap<String, usize>,
    /// One open handle per shard, in manifest order.
    files: Vec<File>,
}

impl std::fmt::Debug for ShardByteSource {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ShardByteSource")
            .field("dir", &self.dir)
            .field("tensors", &self.manifest.plan.tensors.len())
            .field("shards", &self.manifest.plan.shards.len())
            .field("total_bytes", &self.manifest.plan.total_bytes)
            .finish()
    }
}

impl ShardByteSource {
    /// Open `dir` with SHA-256 verification of every shard.
    pub fn open(dir: &Path) -> Result<Self, String> {
        Self::open_with_options(dir, ShardSourceOptions::default())
    }

    /// Open `dir` (containing `manifest.json` + the shard files it
    /// names), validating the manifest structure and every shard
    /// file's presence and size, and — when
    /// `options.verify_sha256` — each shard's SHA-256.
    ///
    /// Structural validation: format/version, tensor/shard counts,
    /// duplicate tensor names, shard indices in range, tensor
    /// extents inside their shard, `byte_len` consistent with
    /// `type` + `numel`, no overlapping tensors within a shard, and
    /// shard file names that are plain basenames (a manifest must
    /// not be able to point outside `dir`).
    pub fn open_with_options(dir: &Path, options: ShardSourceOptions) -> Result<Self, String> {
        let manifest_path = dir.join(MANIFEST_FILE);
        let text = std::fs::read_to_string(&manifest_path).map_err(|e| {
            format!(
                "shard manifest {}: {e} (is {} a converted shard directory? \
                 see `moshi-cli convert-q4k`)",
                manifest_path.display(),
                dir.display()
            )
        })?;
        let manifest: ShardManifest = serde_json::from_str(&text).map_err(|e| {
            format!(
                "shard manifest {}: invalid JSON: {e}",
                manifest_path.display()
            )
        })?;
        Self::from_manifest(dir, manifest, options)
    }

    fn from_manifest(
        dir: &Path,
        manifest: ShardManifest,
        options: ShardSourceOptions,
    ) -> Result<Self, String> {
        validate_manifest(&manifest)?;
        let mut files = Vec::with_capacity(manifest.plan.shards.len());
        for (i, shard) in manifest.plan.shards.iter().enumerate() {
            // validate_manifest has already rejected non-basename
            // file names, so this join cannot escape `dir`.
            let path = dir.join(&shard.file);
            let mut file =
                File::open(&path).map_err(|e| format!("shard {i} {}: {e}", path.display()))?;
            let len = file
                .metadata()
                .map_err(|e| format!("shard {i} {}: {e}", path.display()))?
                .len();
            if len != shard.bytes {
                return Err(format!(
                    "shard {i} {}: {len} bytes on disk, manifest says {} \
                     (truncated or wrong shard set?)",
                    path.display(),
                    shard.bytes
                ));
            }
            if options.verify_sha256 {
                let want = shard.sha256.as_deref().ok_or_else(|| {
                    format!(
                        "shard {i} {}: manifest records no sha256, cannot verify \
                         (open with verify_sha256: false to skip)",
                        path.display()
                    )
                })?;
                let got = sha256_stream(&mut file)
                    .map_err(|e| format!("shard {i} {}: hashing: {e}", path.display()))?;
                if !got.eq_ignore_ascii_case(want) {
                    return Err(format!(
                        "shard {i} {}: sha256 {got} != manifest {want} \
                         (corrupt or wrong shard set; re-convert or re-download)",
                        path.display()
                    ));
                }
            }
            files.push(file);
        }
        let index = manifest
            .plan
            .tensors
            .iter()
            .enumerate()
            .map(|(i, t)| (t.name.clone(), i))
            .collect();
        Ok(Self {
            dir: dir.to_path_buf(),
            manifest,
            index,
            files,
        })
    }

    /// Directory the shards were opened from.
    pub fn dir(&self) -> &Path {
        &self.dir
    }

    /// The parsed, validated shard manifest.
    pub fn manifest(&self) -> &ShardManifest {
        &self.manifest
    }

    /// Number of tensors in the shard set.
    pub fn tensor_count(&self) -> usize {
        self.manifest.plan.tensors.len()
    }

    /// Total shard bytes (stock Q4_K set: 4,555,981,568).
    pub fn total_bytes(&self) -> u64 {
        self.manifest.plan.total_bytes
    }
}

impl WeightByteSource for ShardByteSource {
    fn tensor_bytes(
        &mut self,
        name: &str,
        format: TensorFormat,
        expected_bytes: u64,
    ) -> Result<Cow<'_, [u8]>, String> {
        let &idx = self.index.get(name).ok_or_else(|| {
            format!(
                "tensor {name} not in shard manifest {} ({} tensors)",
                self.dir.join(MANIFEST_FILE).display(),
                self.manifest.plan.tensors.len()
            )
        })?;
        let tensor = &self.manifest.plan.tensors[idx];
        if tensor.ty != format.gguf_type() {
            return Err(format!(
                "tensor {name}: shard type {} != wanted {format:?} \
                 (raw-block upload, no conversion; Q4_K shards need a \
                 QuantKind::Q4_K config, a Q8 GGUF a QuantKind::Q8_0 one)",
                tensor.ty
            ));
        }
        if tensor.byte_len != expected_bytes {
            return Err(format!(
                "tensor {name}: shard byte_len {} != expected {expected_bytes} \
                 (config/checkpoint shape mismatch?)",
                tensor.byte_len
            ));
        }
        let (shard, offset, byte_len) = (tensor.shard, tensor.offset, tensor.byte_len);
        let file = &mut self.files[shard];
        file.seek(SeekFrom::Start(offset))
            .map_err(|e| format!("tensor {name}: seek shard {shard} to {offset}: {e}"))?;
        let mut buf = vec![0u8; byte_len as usize];
        file.read_exact(&mut buf).map_err(|e| {
            format!(
                "tensor {name}: read {byte_len} bytes from shard {shard} \
                 at {offset}: {e}"
            )
        })?;
        Ok(Cow::Owned(buf))
    }
}

/// Structural manifest checks that need no filesystem access.
/// Mirrors the invariants `moshi-backend-wgpu::shard_upload`
/// enforces on the browser side, so a shard set that loads there
/// loads here and vice versa.
fn validate_manifest(manifest: &ShardManifest) -> Result<(), String> {
    if manifest.format != "moshi-q4k-shards" || manifest.version != 1 {
        return Err(format!(
            "unsupported shard manifest format {:?} version {} \
             (want \"moshi-q4k-shards\" v1)",
            manifest.format, manifest.version
        ));
    }
    let plan = &manifest.plan;
    if plan.shards.is_empty() {
        return Err("shard manifest has no shards".into());
    }
    if manifest.tensor_count != plan.tensors.len() {
        return Err(format!(
            "shard manifest tensor_count {} != {} tensor entries",
            manifest.tensor_count,
            plan.tensors.len()
        ));
    }
    let shard_sum: u64 = plan.shards.iter().map(|s| s.bytes).sum();
    if shard_sum != plan.total_bytes {
        return Err(format!(
            "shard manifest total_bytes {} != sum of shard bytes {shard_sum}",
            plan.total_bytes
        ));
    }
    for (i, shard) in plan.shards.iter().enumerate() {
        let name = Path::new(&shard.file);
        if name
            .file_name()
            .map(|n| n != shard.file.as_str())
            .unwrap_or(true)
            || shard.file.is_empty()
        {
            return Err(format!(
                "shard {i}: file {:?} is not a plain basename; refusing \
                 to follow it outside the shard directory",
                shard.file
            ));
        }
        if shard.bytes > plan.max_shard_bytes {
            return Err(format!(
                "shard {i} ({} B) exceeds manifest max_shard_bytes {}",
                shard.bytes, plan.max_shard_bytes
            ));
        }
    }
    let mut seen: HashMap<&str, ()> = HashMap::with_capacity(plan.tensors.len());
    for t in &plan.tensors {
        if seen.insert(t.name.as_str(), ()).is_some() {
            return Err(format!("shard manifest lists tensor {} twice", t.name));
        }
        let shard = plan.shards.get(t.shard).ok_or_else(|| {
            format!(
                "tensor {}: shard index {} out of range ({} shards)",
                t.name,
                t.shard,
                plan.shards.len()
            )
        })?;
        match t.ty.byte_len(t.numel) {
            Some(want) if want == t.byte_len => {}
            Some(want) => {
                return Err(format!(
                    "tensor {}: byte_len {} != {} bytes for {} elements of {}",
                    t.name, t.byte_len, want, t.numel, t.ty
                ))
            }
            None => {
                return Err(format!(
                    "tensor {}: type {} has no packed byte length for {} elements",
                    t.name, t.ty, t.numel
                ))
            }
        }
        // Only the three formats the CUDA plan uploads may appear;
        // anything else could never satisfy a tensor_bytes call.
        if !matches!(t.ty, GgufType::Q4_K | GgufType::Q8_0 | GgufType::F32) {
            return Err(format!(
                "tensor {}: shard type {} is not Q4_K/Q8_0/F32",
                t.name, t.ty
            ));
        }
        if t.offset
            .checked_add(t.byte_len)
            .is_none_or(|end| end > shard.bytes)
        {
            return Err(format!(
                "tensor {}: extent {}..{} exceeds shard {} ({} B)",
                t.name,
                t.offset,
                t.offset.saturating_add(t.byte_len),
                t.shard,
                shard.bytes
            ));
        }
    }
    for (i, shard) in plan.shards.iter().enumerate() {
        let counted = plan.tensors.iter().filter(|t| t.shard == i).count();
        if counted != shard.tensor_count {
            return Err(format!(
                "shard {i}: manifest tensor_count {} != {counted} tensors assigned",
                shard.tensor_count
            ));
        }
    }
    // No two tensors may overlap inside a shard file.
    for (i, shard) in plan.shards.iter().enumerate() {
        let mut extents: Vec<(u64, u64, &str)> = plan
            .tensors
            .iter()
            .filter(|t| t.shard == i)
            .map(|t| (t.offset, t.offset + t.byte_len, t.name.as_str()))
            .collect();
        extents.sort_unstable();
        for pair in extents.windows(2) {
            if pair[1].0 < pair[0].1 {
                return Err(format!(
                    "shard {i} ({}): tensors {} and {} overlap",
                    shard.file, pair[0].2, pair[1].2
                ));
            }
        }
    }
    Ok(())
}

fn sha256_stream(file: &mut File) -> std::io::Result<String> {
    file.seek(SeekFrom::Start(0))?;
    let mut hasher = Sha256::new();
    let mut buf = [0u8; 1 << 20];
    loop {
        let n = file.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(hasher.finalize_hex())
}

#[cfg(test)]
mod tests {
    use super::*;
    use moshi_core::gguf::{write_gguf, GgufFile, TensorData};
    use moshi_core::quant::quantize_q8_0;
    use moshi_core::shard::{convert_to_shards, moshika_q4k_plan, ShardManifest};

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

    /// Build a tiny multi-shard directory in a temp dir by running
    /// the real converter over a synthetic GGUF: norm F32, embedding
    /// and head Q8_0 verbatim, matrix requantized to Q4_K. Same
    /// fixture shape as moshi-core's converter test, so the source
    /// is tested against bytes the real pipeline produces.
    /// Returns (dir, source bytes by tensor name for verbatim ones).
    fn tiny_shard_dir(tag: &str) -> (PathBuf, HashMap<String, Vec<u8>>) {
        let norm = pseudo(256, 1);
        let norm_b: Vec<u8> = norm.iter().flat_map(|v| v.to_le_bytes()).collect();
        let emb_b = quantize_q8_0(&pseudo(512 * 256, 2));
        let mat_b = quantize_q8_0(&pseudo(1024 * 256, 3));
        let head_b = quantize_q8_0(&pseudo(512 * 256, 4));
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
            ],
        )
        .unwrap();
        let src = GgufFile::parse(&gguf).unwrap();
        let dir = std::env::temp_dir().join(format!(
            "moshi-shard-source-test-{}-{tag}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        // Cap forces several shards (emb/head 139,264 B each at Q8_0,
        // matrix 147,456 B at Q4_K).
        let manifest = convert_to_shards(
            &src,
            Some("synthetic.gguf".into()),
            &dir,
            200_000,
            false,
            &mut |_, _, _| {},
        )
        .unwrap();
        assert!(
            manifest.plan.shards.len() >= 3,
            "{:?}",
            manifest.plan.shards
        );
        let verbatim = HashMap::from([
            ("transformer.layers.0.norm1.alpha".to_string(), norm_b),
            ("text_emb.weight".to_string(), emb_b),
            ("text_linear.weight".to_string(), head_b),
        ]);
        (dir, verbatim)
    }

    #[test]
    fn shard_source_roundtrip_verified() {
        let (dir, verbatim) = tiny_shard_dir("roundtrip");
        // Default open = SHA-256 verification on.
        let mut source = ShardByteSource::open(&dir).unwrap();
        assert_eq!(source.tensor_count(), 4);
        assert_eq!(source.dir(), dir.as_path());
        assert!(source.total_bytes() > 0);
        for (name, want) in &verbatim {
            let format = if name.ends_with(".alpha") {
                TensorFormat::F32
            } else {
                TensorFormat::Q8_0
            };
            let got = source
                .tensor_bytes(name, format, want.len() as u64)
                .unwrap();
            assert_eq!(&got[..], &want[..], "{name} verbatim bytes");
        }
        // Matrix landed as Q4_K with the packed length for 256x1024.
        let mat = "transformer.layers.0.gating.linear_in.weight";
        let want_len = TensorFormat::Q4_K.byte_len(1024, 256);
        let got = source
            .tensor_bytes(mat, TensorFormat::Q4_K, want_len)
            .unwrap()
            .into_owned();
        assert_eq!(got.len() as u64, want_len);
        // And it matches the raw shard slice the manifest points at.
        let t = source
            .manifest()
            .plan
            .tensors
            .iter()
            .find(|t| t.name == mat)
            .unwrap()
            .clone();
        let shard = std::fs::read(dir.join(&source.manifest().plan.shards[t.shard].file)).unwrap();
        assert_eq!(
            &got[..],
            &shard[t.offset as usize..(t.offset + t.byte_len) as usize]
        );
        // Repeated reads (seek reuse) return identical bytes.
        let again = source
            .tensor_bytes(mat, TensorFormat::Q4_K, want_len)
            .unwrap();
        assert_eq!(&got[..], &again[..]);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn shard_source_clear_errors() {
        let (dir, _) = tiny_shard_dir("errors");
        let mut source = ShardByteSource::open(&dir).unwrap();
        // Unknown tensor.
        let e = source
            .tensor_bytes("nope.weight", TensorFormat::Q4_K, 144)
            .unwrap_err();
        assert!(e.contains("not in shard manifest"), "{e}");
        // Type mismatch: Q4_K matrix asked as Q8_0 (the Q8-config
        // against Q4_K shards case) and vice versa for the head.
        let e = source
            .tensor_bytes(
                "transformer.layers.0.gating.linear_in.weight",
                TensorFormat::Q8_0,
                TensorFormat::Q8_0.byte_len(1024, 256),
            )
            .unwrap_err();
        assert!(e.contains("shard type Q4_K != wanted Q8_0"), "{e}");
        let e = source
            .tensor_bytes(
                "text_linear.weight",
                TensorFormat::Q4_K,
                TensorFormat::Q4_K.byte_len(512, 256),
            )
            .unwrap_err();
        assert!(e.contains("shard type Q8_0 != wanted Q4_K"), "{e}");
        // Length mismatch.
        let e = source
            .tensor_bytes("text_emb.weight", TensorFormat::Q8_0, 123)
            .unwrap_err();
        assert!(e.contains("byte_len"), "{e}");
        drop(source);

        // Missing manifest / missing dir.
        let e = ShardByteSource::open(Path::new("/nonexistent-moshi-shards")).unwrap_err();
        assert!(e.contains("shard manifest"), "{e}");

        // Corrupt one shard byte: verified open refuses, unverified
        // open still serves (documented escape hatch).
        let manifest: ShardManifest =
            serde_json::from_str(&std::fs::read_to_string(dir.join(MANIFEST_FILE)).unwrap())
                .unwrap();
        let shard0 = dir.join(&manifest.plan.shards[0].file);
        let mut bytes = std::fs::read(&shard0).unwrap();
        bytes[0] ^= 0xff;
        std::fs::write(&shard0, &bytes).unwrap();
        let e = ShardByteSource::open(&dir).unwrap_err();
        assert!(e.contains("sha256"), "{e}");
        assert!(ShardByteSource::open_with_options(
            &dir,
            ShardSourceOptions {
                verify_sha256: false
            }
        )
        .is_ok());

        // Truncated shard: size check fires even unverified.
        std::fs::write(&shard0, &bytes[..bytes.len() - 1]).unwrap();
        let e = ShardByteSource::open_with_options(
            &dir,
            ShardSourceOptions {
                verify_sha256: false,
            },
        )
        .unwrap_err();
        assert!(e.contains("bytes on disk"), "{e}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn shard_manifest_validation_rejects_bad_layouts() {
        let base = ShardManifest::new(moshika_q4k_plan(), None, None);
        assert!(validate_manifest(&base).is_ok());

        let mut m = base.clone();
        m.format = "something-else".into();
        assert!(validate_manifest(&m).unwrap_err().contains("format"));

        let mut m = base.clone();
        m.plan.shards[0].file = "../escape.bin".into();
        assert!(validate_manifest(&m).unwrap_err().contains("basename"));

        let mut m = base.clone();
        m.plan.tensors[1].name = m.plan.tensors[0].name.clone();
        assert!(validate_manifest(&m).unwrap_err().contains("twice"));

        let mut m = base.clone();
        m.plan.tensors[0].shard = 99;
        assert!(validate_manifest(&m).unwrap_err().contains("out of range"));

        let mut m = base.clone();
        m.plan.tensors[0].byte_len += 32;
        assert!(validate_manifest(&m).unwrap_err().contains("byte_len"));

        // Overlap: move tensor 1 onto tensor 0 within the same shard
        // (both live in shard 0 in the stock plan).
        let mut m = base.clone();
        assert_eq!(m.plan.tensors[0].shard, m.plan.tensors[1].shard);
        m.plan.tensors[1].offset = m.plan.tensors[0].offset;
        assert!(validate_manifest(&m).unwrap_err().contains("overlap"));
    }

    #[test]
    fn stock_q4k_plan_uploads_match_shard_manifest() {
        // The whole point: every upload the stock Q4_K CUDA plan
        // requests exists in the published shard manifest with the
        // same type and byte length, and the manifest has nothing
        // extra. No GPU, no shard files — plan vs plan.
        use crate::forward::{CudaForwardConfig, FrameSampling, LaunchPlan, QuantKind};
        let plan = LaunchPlan::build(
            CudaForwardConfig::stock(QuantKind::Q4_K),
            FrameSampling::upstream(),
            0,
        )
        .unwrap();
        let manifest = ShardManifest::new(moshika_q4k_plan(), None, None);
        assert_eq!(plan.uploads.len(), 523);
        assert_eq!(manifest.plan.tensors.len(), 523);
        assert_eq!(plan.weight_bytes(), manifest.plan.total_bytes);
        assert_eq!(manifest.plan.total_bytes, 4_555_981_568);
        let by_name: HashMap<&str, &moshi_core::shard::PlannedTensor> = manifest
            .plan
            .tensors
            .iter()
            .map(|t| (t.name.as_str(), t))
            .collect();
        for up in &plan.uploads {
            let t = by_name
                .get(up.tensor.as_str())
                .unwrap_or_else(|| panic!("upload {} not in shard manifest", up.tensor));
            assert_eq!(t.ty, up.format.gguf_type(), "{}", up.tensor);
            assert_eq!(t.byte_len, up.bytes, "{}", up.tensor);
        }
    }
}
