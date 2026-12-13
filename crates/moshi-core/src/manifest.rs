//! Weight manifest for the published Moshika / Moshiko checkpoints.
//!
//! This is a *map*, not a loader: it records where the weights live and
//! the tensor names/shapes a loader should expect, so backend crates
//! can plan allocation and name resolution before any download happens.
//! Nothing here fetches anything.
//!
//! Tensor paths were derived by reading upstream Kyutai `lm.rs` /
//! `transformer.rs` VarBuilder prefixes (Apache-2.0; names/shapes only,
//! no code copied): e.g. `text_emb`, `emb.{i}` for audio embeddings,
//! `transformer.layers.{i}.self_attn.in_proj_weight`,
//! `transformer.layers.{i}.gating.linear_in`, `out_norm`,
//! `text_linear`, `depformer.{s}.transformer.layers.{i}...`,
//! `depformer.{s}.emb` / `linear_in` / `linear_out`, RMSNorm weight
//! leaf `alpha`. Leaf suffixes for embeddings/linears (`.weight`) and
//! the exact GGUF tensor naming are **not verified** against a real
//! checkpoint file — every spec carries `verified: false` until a
//! loader checks it against an actual header. Treat names as the
//! safetensors-style logical paths.

use serde::{Deserialize, Serialize};

use crate::config::{MoshiConfig, TransformerConfig};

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
    pub shape: Vec<usize>,
    /// True only once checked against a real checkpoint header.
    /// Currently always false — see module docs.
    pub verified: bool,
}

impl TensorSpec {
    fn new(name: String, shape: Vec<usize>) -> Self {
        Self {
            name,
            shape,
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
        out.push(TensorSpec::new(format!("{p}.norm1.alpha"), vec![d]));
        // Fused QKV in-projection: [3d, d] at kv_repeat=1.
        out.push(TensorSpec::new(
            format!("{p}.self_attn.in_proj_weight"),
            vec![3 * d, d],
        ));
        out.push(TensorSpec::new(
            format!("{p}.self_attn.out_proj.weight"),
            vec![d, d],
        ));
        out.push(TensorSpec::new(format!("{p}.norm2.alpha"), vec![d]));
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
    out.push(TensorSpec::new("out_norm.alpha".into(), vec![d]));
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
    fn for_voice(voice: &str, hf_repo: &str, cfg: &MoshiConfig) -> Self {
        Self {
            voice: voice.into(),
            hf_repo: hf_repo.into(),
            files: checkpoint_files(),
            tensors: tensor_specs(cfg),
            notes: "Tensor names are logical VarBuilder-style paths read from \
                    upstream lm.rs/transformer.rs; .weight leaf suffixes and \
                    GGUF naming are unverified against a real header \
                    (verified=false on every spec). Sizes are approximate \
                    repo-listing values."
                .into(),
        }
    }

    pub fn moshika() -> Self {
        Self::for_voice(
            "moshika",
            "kyutai/moshika-candle-q8",
            &MoshiConfig::moshika(),
        )
    }

    pub fn moshiko() -> Self {
        Self::for_voice(
            "moshiko",
            "kyutai/moshiko-candle-q8",
            &MoshiConfig::moshiko(),
        )
    }

    pub fn param_count(&self) -> u64 {
        self.tensors.iter().map(|t| t.numel()).sum()
    }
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
        assert!(specs.iter().all(|t| !t.verified));
    }

    #[test]
    fn param_count_is_about_seven_billion() {
        let n = param_count_estimate(&MoshiConfig::moshika());
        // Temporal stack alone is ~7B; including depformer slices and
        // embeddings lands somewhat above. Sanity band, not exactness:
        // names/shapes are unverified against a real header.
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
