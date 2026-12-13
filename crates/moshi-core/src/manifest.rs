//! Weight manifest for the published Moshika / Moshiko checkpoints.
//!
//! This is a *map*, not a loader: it records where the weights live and
//! the tensor names/shapes a loader should expect, so backend crates
//! can plan allocation and name resolution before any download happens.
//! Nothing here fetches anything.
//!
//! Tensor paths were derived by reading upstream Kyutai `lm.rs` /
//! `transformer.rs` VarBuilder prefixes (Apache-2.0; names/shapes only,
//! no code copied), then **verified against the real
//! `kyutai/moshika-candle-q8` GGUF header** on 2026-12-13 (range
//! request, header only; fixture at `docs/gguf-header-moshika-q8.json`,
//! details in `docs/GGUF.md`). Result: all 523 names match exactly,
//! every logical shape matches, norms are F32 and everything else is
//! Q8_0. The header-only surprises were format-level, not model-level:
//! GGUF version 2, zero metadata KVs, dims stored reversed vs logical
//! `[out, in]`, and norm alphas stored as `[d, 1, 1]`. Moshika specs
//! therefore carry `verified: true`; Moshiko (same architecture,
//! header not fetched) stays `verified: false` until checked.

use serde::{Deserialize, Serialize};

use std::collections::HashMap;

use crate::config::{MoshiConfig, TransformerConfig};
use crate::gguf::TensorInfo;

/// One file in a checkpoint repo.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ManifestFile {
    pub name: String,
    pub role: String,
    /// Approximate size in bytes (from the repo listing), if known.
    pub approx_bytes: Option<u64>,
}

/// One expected tensor.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TensorSpec {
    pub name: String,
    /// Logical `[out, in, ...]` shape (GGUF dims are the reverse).
    pub shape: Vec<usize>,
    /// Expected GGUF element type (`"Q8_0"` / `"F32"` for Moshika).
    #[serde(default = "default_dtype")]
    pub dtype: String,
    /// True only once checked against a real checkpoint header.
    /// True for Moshika (2026-12-13 header fetch), false for Moshiko
    /// and for the generic [`tensor_specs`] list — see module docs.
    pub verified: bool,
}

fn default_dtype() -> String {
    "Q8_0".into()
}

impl TensorSpec {
    fn new(name: String, shape: Vec<usize>) -> Self {
        Self::with_dtype(name, shape, "Q8_0")
    }

    fn norm(name: String, d: usize) -> Self {
        Self::with_dtype(name, vec![d], "F32")
    }

    fn with_dtype(name: String, shape: Vec<usize>, dtype: &str) -> Self {
        Self {
            name,
            shape,
            dtype: dtype.into(),
            verified: false,
        }
    }

    pub fn numel(&self) -> u64 {
        self.shape.iter().map(|&s| s as u64).product()
    }
}

/// Checkpoint manifest for one voice.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WeightManifest {
    pub voice: String,
    pub hf_repo: String,
    pub files: Vec<ManifestFile>,
    pub tensors: Vec<TensorSpec>,
    pub notes: String,
}

fn checkpoint_files() -> Vec<ManifestFile> {
    vec![
        ManifestFile {
            name: "model.q8.gguf".into(),
            role: "temporal + depformer LM, Q8_0 GGUF".into(),
            approx_bytes: Some(8_170_000_000),
        },
        ManifestFile {
            name: "tokenizer-e351c8d8-checkpoint125.safetensors".into(),
            role: "Mimi codec (encoder + decoder)".into(),
            approx_bytes: Some(385_000_000),
        },
        ManifestFile {
            name: "tokenizer_spm_32k_3.model".into(),
            role: "SentencePiece text tokenizer (32k)".into(),
            approx_bytes: Some(553_000),
        },
    ]
}

fn block_tensors(prefix: &str, cfg: &TransformerConfig, out: &mut Vec<TensorSpec>) {
    let d = cfg.d_model;
    let hidden = cfg.gated_hidden();
    for i in 0..cfg.num_layers {
        let p = format!("{prefix}.layers.{i}");
        out.push(TensorSpec::norm(format!("{p}.norm1.alpha"), d));
        // Fused QKV in-projection: [3d, d] at kv_repeat=1.
        out.push(TensorSpec::new(
            format!("{p}.self_attn.in_proj_weight"),
            vec![3 * d, d],
        ));
        out.push(TensorSpec::new(
            format!("{p}.self_attn.out_proj.weight"),
            vec![d, d],
        ));
        out.push(TensorSpec::norm(format!("{p}.norm2.alpha"), d));
        // SiLU-gated FFN: linear_in emits [gate; up] halves.
        out.push(TensorSpec::new(
            format!("{p}.gating.linear_in.weight"),
            vec![2 * hidden, d],
        ));
        out.push(TensorSpec::new(
            format!("{p}.gating.linear_out.weight"),
            vec![d, hidden],
        ));
    }
}

/// Generate the expected tensor list for a config. Audio embeddings
/// cover both streams (`2 * audio_codebooks`: own + user), matching
/// upstream streaming. Depformer slices each own a full depth
/// transformer; slice 0 embeds text, later slices embed audio tokens,
/// and no slice can emit the audio pad token (`audio_vocab - 1` outs).
pub fn tensor_specs(cfg: &MoshiConfig) -> Vec<TensorSpec> {
    let d = cfg.temporal.d_model;
    let dd = cfg.depth.d_model;
    let mut out = Vec::new();
    out.push(TensorSpec::new(
        "text_emb.weight".into(),
        vec![cfg.text_in_vocab, d],
    ));
    for i in 0..2 * cfg.audio_codebooks {
        out.push(TensorSpec::new(
            format!("emb.{i}.weight"),
            vec![cfg.audio_vocab, d],
        ));
    }
    block_tensors("transformer", &cfg.temporal, &mut out);
    out.push(TensorSpec::norm("out_norm.alpha".into(), d));
    out.push(TensorSpec::new(
        "text_linear.weight".into(),
        vec![cfg.text_out_vocab, d],
    ));
    for s in 0..cfg.audio_codebooks {
        let p = format!("depformer.{s}");
        let in_vocab = if s == 0 {
            cfg.text_in_vocab
        } else {
            cfg.audio_vocab
        };
        out.push(TensorSpec::new(
            format!("{p}.emb.weight"),
            vec![in_vocab, dd],
        ));
        out.push(TensorSpec::new(
            format!("{p}.linear_in.weight"),
            vec![dd, d],
        ));
        block_tensors(&format!("{p}.transformer"), &cfg.depth, &mut out);
        out.push(TensorSpec::new(
            format!("{p}.linear_out.weight"),
            vec![cfg.audio_vocab - 1, dd],
        ));
    }
    out
}

/// Total parameter count implied by [`tensor_specs`] (LM only; Mimi is
/// a separate file and not counted).
pub fn param_count_estimate(cfg: &MoshiConfig) -> u64 {
    tensor_specs(cfg).iter().map(|t| t.numel()).sum()
}

impl WeightManifest {
    fn for_voice(voice: &str, hf_repo: &str, cfg: &MoshiConfig, verified: bool) -> Self {
        let mut tensors = tensor_specs(cfg);
        if verified {
            for t in &mut tensors {
                t.verified = true;
            }
        }
        Self {
            voice: voice.into(),
            hf_repo: hf_repo.into(),
            files: checkpoint_files(),
            tensors,
            notes: if verified {
                "All 523 tensor names, logical shapes and dtypes verified \
                 against the real GGUF header (2026-12-13 range fetch; \
                 docs/gguf-header-moshika-q8.json, docs/GGUF.md). GGUF \
                 v2, zero metadata, dims reversed vs logical, norm \
                 alphas F32 [d,1,1], everything else Q8_0."
                    .into()
            } else {
                "Same architecture as Moshika (whose header is verified), \
                 but this voice's header has not been fetched; \
                 verified=false on every spec until it is."
                    .into()
            },
        }
    }

    pub fn moshika() -> Self {
        Self::for_voice(
            "moshika",
            "kyutai/moshika-candle-q8",
            &MoshiConfig::moshika(),
            true,
        )
    }

    pub fn moshiko() -> Self {
        Self::for_voice(
            "moshiko",
            "kyutai/moshiko-candle-q8",
            &MoshiConfig::moshiko(),
            false,
        )
    }

    pub fn param_count(&self) -> u64 {
        self.tensors.iter().map(|t| t.numel()).sum()
    }
}

/// Result of checking manifest specs against a real GGUF header.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ManifestReport {
    pub matched: usize,
    /// In the manifest, absent from the header.
    pub missing: Vec<String>,
    /// In the header, absent from the manifest.
    pub extra: Vec<String>,
    /// Present in both but shape/dtype differ (human-readable).
    pub mismatches: Vec<String>,
}

impl ManifestReport {
    pub fn is_exact(&self) -> bool {
        self.missing.is_empty() && self.extra.is_empty() && self.mismatches.is_empty()
    }
}

/// Compare expected specs with header tensor infos: names, logical
/// shapes (GGUF dims reversed, norm padding stripped) and dtypes.
pub fn verify_specs(specs: &[TensorSpec], header_tensors: &[TensorInfo]) -> ManifestReport {
    let by_name: HashMap<&str, &TensorInfo> = header_tensors
        .iter()
        .map(|t| (t.name.as_str(), t))
        .collect();
    let mut report = ManifestReport {
        matched: 0,
        missing: Vec::new(),
        extra: Vec::new(),
        mismatches: Vec::new(),
    };
    for spec in specs {
        match by_name.get(spec.name.as_str()) {
            None => report.missing.push(spec.name.clone()),
            Some(info) => {
                let shape = info.logical_shape();
                let dtype = info.ty.to_string();
                if shape != spec.shape || dtype != spec.dtype {
                    report.mismatches.push(format!(
                        "{}: manifest {:?}/{} vs header {:?}/{} (gguf dims {:?})",
                        spec.name, spec.shape, spec.dtype, shape, dtype, info.dims
                    ));
                } else {
                    report.matched += 1;
                }
            }
        }
    }
    let spec_names: std::collections::HashSet<&str> =
        specs.iter().map(|s| s.name.as_str()).collect();
    for info in header_tensors {
        if !spec_names.contains(info.name.as_str()) {
            report.extra.push(info.name.clone());
        }
    }
    report
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn moshika_manifest_files_and_repos() {
        let m = WeightManifest::moshika();
        assert_eq!(m.hf_repo, "kyutai/moshika-candle-q8");
        assert_eq!(
            WeightManifest::moshiko().hf_repo,
            "kyutai/moshiko-candle-q8"
        );
        let names: Vec<&str> = m.files.iter().map(|f| f.name.as_str()).collect();
        assert_eq!(
            names,
            vec![
                "model.q8.gguf",
                "tokenizer-e351c8d8-checkpoint125.safetensors",
                "tokenizer_spm_32k_3.model"
            ]
        );
    }

    #[test]
    fn tensor_names_and_shapes_present() {
        let specs = tensor_specs(&MoshiConfig::moshika());
        let find = |name: &str| specs.iter().find(|t| t.name == name);
        assert_eq!(find("text_emb.weight").unwrap().shape, vec![32001, 4096]);
        // 16 audio embedding streams (8 own + 8 user), no emb.16.
        assert!(find("emb.15.weight").is_some());
        assert!(find("emb.16.weight").is_none());
        assert_eq!(
            find("transformer.layers.31.self_attn.in_proj_weight")
                .unwrap()
                .shape,
            vec![12288, 4096]
        );
        assert_eq!(
            find("transformer.layers.0.gating.linear_in.weight")
                .unwrap()
                .shape,
            vec![22528, 4096]
        );
        assert_eq!(
            find("transformer.layers.0.gating.linear_out.weight")
                .unwrap()
                .shape,
            vec![4096, 11264]
        );
        assert_eq!(find("text_linear.weight").unwrap().shape, vec![32000, 4096]);
        // Depformer: slice 0 embeds text, slice 1 audio; heads exclude pad.
        assert_eq!(
            find("depformer.0.emb.weight").unwrap().shape,
            vec![32001, 1024]
        );
        assert_eq!(
            find("depformer.1.emb.weight").unwrap().shape,
            vec![2049, 1024]
        );
        assert_eq!(
            find("depformer.7.linear_out.weight").unwrap().shape,
            vec![2048, 1024]
        );
        assert_eq!(
            find("depformer.7.transformer.layers.5.self_attn.in_proj_weight")
                .unwrap()
                .shape,
            vec![3072, 1024]
        );
        // Generic spec list is unverified; dtypes: norms F32, rest Q8_0.
        assert!(specs.iter().all(|t| !t.verified));
        assert_eq!(find("out_norm.alpha").unwrap().dtype, "F32");
        assert_eq!(find("text_emb.weight").unwrap().dtype, "Q8_0");
        assert_eq!(specs.len(), 523);
        assert_eq!(specs.iter().filter(|t| t.dtype == "F32").count(), 161);
        assert_eq!(specs.iter().filter(|t| t.dtype == "Q8_0").count(), 362);
    }

    #[test]
    fn moshika_verified_moshiko_not() {
        assert!(WeightManifest::moshika().tensors.iter().all(|t| t.verified));
        assert!(WeightManifest::moshiko()
            .tensors
            .iter()
            .all(|t| !t.verified));
    }

    #[test]
    fn manifest_matches_real_header_fixture() {
        // Offline: committed summary of the real header range-fetched
        // 2026-12-13 from kyutai/moshika-candle-q8 (docs/GGUF.md).
        let path = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../docs/gguf-header-moshika-q8.json"
        );
        let text = std::fs::read_to_string(path).expect("header fixture present");
        let summary: crate::gguf::HeaderSummary =
            serde_json::from_str(&text).expect("header fixture parses");
        assert_eq!(summary.version, 2);
        assert_eq!(summary.tensor_count, 523);
        assert_eq!(summary.metadata_count, 0);
        assert_eq!(summary.data_offset, 46_240);
        assert_eq!(summary.file_size, Some(8_169_420_704));
        let manifest = WeightManifest::moshika();
        let report = verify_specs(&manifest.tensors, &summary.tensors);
        assert!(report.is_exact(), "{report:?}");
        assert_eq!(report.matched, 523);
        // Data layout: contiguous, 32-aligned, ends exactly at EOF.
        let mut by_offset: Vec<&TensorInfo> = summary.tensors.iter().collect();
        by_offset.sort_by_key(|t| t.offset);
        let mut cursor = 0u64;
        for t in by_offset {
            assert_eq!(t.offset, cursor, "gap/overlap before {}", t.name);
            assert_eq!(t.offset % 32, 0);
            cursor += t.byte_len().unwrap();
        }
        assert_eq!(summary.data_offset + cursor, summary.file_size.unwrap());
    }

    #[test]
    fn param_count_is_about_seven_billion() {
        let n = param_count_estimate(&MoshiConfig::moshika());
        // Exact count from the verified header: 7,687,815,168 params.
        assert_eq!(n, 7_687_815_168);
        assert!(
            (6_500_000_000..8_500_000_000).contains(&n),
            "param estimate {n}"
        );
        assert_eq!(WeightManifest::moshika().param_count(), n);
    }

    #[test]
    fn manifest_json_roundtrip() {
        let m = WeightManifest::moshiko();
        let json = serde_json::to_string(&m).unwrap();
        let back: WeightManifest = serde_json::from_str(&json).unwrap();
        assert_eq!(m, back);
    }
}
