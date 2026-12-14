//! Real-weights upload source (v0.3): [`WeightProvider`] abstracts
//! where `GpuForward` construction pulls tensors from, so the same
//! builder uploads synthetic weights ([`ForwardWeights`]) or streams
//! a real GGUF checkpoint tensor-by-tensor from mmap
//! ([`GgufProvider`]) without ever holding a second full copy of
//! the 8.17 GB checkpoint in RAM: each block/slice is fetched,
//! uploaded to GPU buffers, and dropped before the next.
//!
//! GGUF mapping (names/shapes verified against the real Moshika
//! header, 523/523 — see moshi-core `manifest`):
//! - temporal embeddings: `text_emb.weight`, `emb.{0..16}.weight`
//!   (stream order `[text, own.., user..]`)
//! - temporal blocks: `transformer.layers.{l}.*`
//! - `out_norm.alpha`, `text_linear.weight`
//! - depth slices: `depformer.{s}.emb.weight`,
//!   `depformer.{s}.linear_in.weight`,
//!   `depformer.{s}.transformer.layers.{l}.*`,
//!   `depformer.{s}.linear_out.weight`
//! - block tensors: `norm1.alpha`, `self_attn.in_proj_weight`
//!   (rows `[Q;K;V]`), `self_attn.out_proj.weight`, `norm2.alpha`,
//!   `gating.linear_in.weight` (rows `[gate;up]`),
//!   `gating.linear_out.weight`
//!
//! Raw-block policy: a tensor already in the wanted quant format
//! (Q8_0 embeddings and output heads always; matrices in
//! `config.quant` — so a Q8 checkpoint into a Q4_K config converts
//! only the matrices and keeps embeddings/heads raw, exactly the
//! shard policy) is uploaded
//! as its raw ggml blocks — no dequantize/requantize roundtrip, so
//! GPU values are bit-identical to the checkpoint. A tensor in any
//! other supported type (F32/F16/BF16/Q8_0/Q4_K) is dequantized
//! and requantized, and counted in
//! [`WeightProvider::converted_tensors`] so callers can report the
//! lossy conversions instead of hiding them. Norm gammas dequantize
//! to f32 (they are F32 in the real checkpoint).

use std::borrow::Cow;
use std::cell::Cell;

use moshi_core::gguf::{GgufType, TensorSource};
use moshi_core::quant::{quantize_q4_k, quantize_q8_0};

use crate::depth::QuantKind;
use crate::forward::{
    BlockWeightsQ, DepthSliceWeights, ForwardConfig, ForwardWeights, QuantMatrix,
};

/// A quantized matrix borrowed (raw GGUF bytes / owned weights) or
/// owned (converted tensor), ready to upload.
#[derive(Debug, Clone)]
pub struct QuantMatrixRef<'a> {
    pub rows: usize,
    pub cols: usize,
    pub bytes: Cow<'a, [u8]>,
}

impl QuantMatrixRef<'_> {
    pub fn to_owned(&self) -> QuantMatrix {
        QuantMatrix {
            rows: self.rows,
            cols: self.cols,
            bytes: self.bytes.clone().into_owned(),
        }
    }
}

/// Tensor source for `GpuForward` construction. Methods are called
/// once each, in construction order (embeddings, temporal blocks,
/// out_norm, text head, depth slices), and each result is uploaded
/// and dropped before the next call — implementations may therefore
/// materialize one block/slice at a time.
pub trait WeightProvider {
    fn config(&self) -> ForwardConfig;
    /// Stream `stream`'s temporal embedding table (Q8_0 bytes).
    fn temporal_emb_table(&self, stream: usize) -> Result<QuantMatrixRef<'_>, String>;
    fn temporal_block(&self, layer: usize) -> Result<BlockWeightsQ, String>;
    fn out_norm(&self) -> Result<Vec<f32>, String>;
    fn text_head(&self) -> Result<QuantMatrixRef<'_>, String>;
    fn depth_slice(&self, slice: usize) -> Result<DepthSliceWeights, String>;
    /// Tensors dequantized+requantized so far because their stored
    /// type differed from the wanted quant format (0 for the real
    /// Q8 checkpoint into a Q8 config).
    fn converted_tensors(&self) -> usize {
        0
    }
}

impl WeightProvider for ForwardWeights {
    fn config(&self) -> ForwardConfig {
        self.config
    }
    fn temporal_emb_table(&self, stream: usize) -> Result<QuantMatrixRef<'_>, String> {
        let t = self
            .temporal_emb_tables
            .get(stream)
            .ok_or_else(|| format!("temporal emb stream {stream} out of range"))?;
        Ok(QuantMatrixRef {
            rows: t.rows,
            cols: t.cols,
            bytes: Cow::Borrowed(&t.bytes),
        })
    }
    fn temporal_block(&self, layer: usize) -> Result<BlockWeightsQ, String> {
        self.temporal_blocks
            .get(layer)
            .cloned()
            .ok_or_else(|| format!("temporal layer {layer} out of range"))
    }
    fn out_norm(&self) -> Result<Vec<f32>, String> {
        Ok(self.out_norm.clone())
    }
    fn text_head(&self) -> Result<QuantMatrixRef<'_>, String> {
        Ok(QuantMatrixRef {
            rows: self.text_head.rows,
            cols: self.text_head.cols,
            bytes: Cow::Borrowed(&self.text_head.bytes),
        })
    }
    fn depth_slice(&self, slice: usize) -> Result<DepthSliceWeights, String> {
        self.depth_slices
            .get(slice)
            .cloned()
            .ok_or_else(|| format!("depth slice {slice} out of range"))
    }
}

// ---------------------------------------------------------- GGUF names

fn temporal_emb_name(stream: usize) -> String {
    if stream == 0 {
        "text_emb.weight".to_string()
    } else {
        format!("emb.{}.weight", stream - 1)
    }
}

fn block_prefix_temporal(layer: usize) -> String {
    format!("transformer.layers.{layer}")
}

fn block_prefix_depth(slice: usize, layer: usize) -> String {
    format!("depformer.{slice}.transformer.layers.{layer}")
}

/// Every tensor a config expects: `(name, logical shape)`. Used to
/// validate a GGUF header before any upload (CLI real-weights mode
/// reports mismatches without touching tensor data).
pub fn expected_tensors(config: &ForwardConfig) -> Vec<(String, Vec<usize>)> {
    let (d, dd) = (config.temporal.d_model, config.depth.d_model);
    let mut out = Vec::new();
    out.push(("text_emb.weight".into(), vec![config.text_in_vocab, d]));
    for i in 0..2 * config.codebooks {
        out.push((format!("emb.{i}.weight"), vec![config.audio_vocab, d]));
    }
    let blocks = |prefix: &str, t: &moshi_core::TransformerConfig, out: &mut Vec<_>| {
        let (bd, ff) = (t.d_model, t.dim_feedforward);
        for l in 0..t.num_layers {
            let p = format!("{prefix}.layers.{l}");
            out.push((format!("{p}.norm1.alpha"), vec![bd]));
            out.push((format!("{p}.self_attn.in_proj_weight"), vec![3 * bd, bd]));
            out.push((format!("{p}.self_attn.out_proj.weight"), vec![bd, bd]));
            out.push((format!("{p}.norm2.alpha"), vec![bd]));
            out.push((format!("{p}.gating.linear_in.weight"), vec![2 * ff, bd]));
            out.push((format!("{p}.gating.linear_out.weight"), vec![bd, ff]));
        }
    };
    blocks("transformer", &config.temporal, &mut out);
    out.push(("out_norm.alpha".into(), vec![d]));
    out.push(("text_linear.weight".into(), vec![config.text_out_vocab, d]));
    for s in 0..config.codebooks {
        let in_vocab = if s == 0 {
            config.text_in_vocab
        } else {
            config.audio_vocab
        };
        out.push((format!("depformer.{s}.emb.weight"), vec![in_vocab, dd]));
        out.push((format!("depformer.{s}.linear_in.weight"), vec![dd, d]));
        blocks(
            &format!("depformer.{s}.transformer"),
            &config.depth,
            &mut out,
        );
        out.push((
            format!("depformer.{s}.linear_out.weight"),
            vec![config.audio_vocab - 1, dd],
        ));
    }
    out
}

/// Validate a GGUF header against a config's expected tensors:
/// presence, logical shape, and a supported element type. Returns
/// the expected tensor count. Does not read tensor data.
pub fn validate_gguf_header<S: TensorSource>(
    src: &S,
    config: &ForwardConfig,
) -> Result<usize, String> {
    let expected = expected_tensors(config);
    let mut problems = Vec::new();
    for (name, shape) in &expected {
        match src.tensor(name) {
            None => problems.push(format!("missing {name}")),
            Some(info) => {
                if info.logical_shape() != *shape {
                    problems.push(format!(
                        "{name}: shape {:?} != expected {shape:?}",
                        info.logical_shape()
                    ));
                }
                if matches!(info.ty, GgufType::Unknown(_))
                    || !matches!(
                        info.ty,
                        GgufType::F32
                            | GgufType::F16
                            | GgufType::BF16
                            | GgufType::Q8_0
                            | GgufType::Q4_K
                    )
                {
                    problems.push(format!("{name}: unsupported type {}", info.ty));
                }
            }
        }
    }
    if problems.is_empty() {
        Ok(expected.len())
    } else {
        let shown = problems.len().min(8);
        Err(format!(
            "GGUF does not match config ({} problem(s)): {}{}",
            problems.len(),
            problems[..shown].join("; "),
            if problems.len() > shown { "; ..." } else { "" }
        ))
    }
}

// ------------------------------------------------------------- provider

/// Streaming GGUF provider over any [`TensorSource`] (mmap file on
/// desktop, byte slice in browser/shard contexts).
pub struct GgufProvider<'a, S: TensorSource> {
    src: &'a S,
    config: ForwardConfig,
    converted: Cell<usize>,
}

impl<'a, S: TensorSource> GgufProvider<'a, S> {
    pub fn new(src: &'a S, config: ForwardConfig) -> Self {
        Self {
            src,
            config,
            converted: Cell::new(0),
        }
    }

    fn check_shape(&self, name: &str, rows: usize, cols: usize) -> Result<GgufType, String> {
        let info = self
            .src
            .tensor(name)
            .ok_or_else(|| format!("tensor not found: {name}"))?;
        let want = if cols == 0 {
            vec![rows]
        } else {
            vec![rows, cols]
        };
        if info.logical_shape() != want {
            return Err(format!(
                "shape mismatch for {name}: want {want:?}, got logical {:?}",
                info.logical_shape()
            ));
        }
        Ok(info.ty)
    }

    fn quantize_to(&self, values: &[f32], want: QuantKind) -> Vec<u8> {
        self.converted.set(self.converted.get() + 1);
        match want {
            QuantKind::Q8_0 => quantize_q8_0(values),
            QuantKind::Q4_K => quantize_q4_k(values),
        }
    }

    /// Fetch a matrix in `want` format: raw blocks borrowed from the
    /// source when the stored type already matches, else converted.
    fn fetch_quant_ref(
        &self,
        name: &str,
        rows: usize,
        cols: usize,
        want: QuantKind,
    ) -> Result<QuantMatrixRef<'_>, String> {
        let ty = self.check_shape(name, rows, cols)?;
        let want_ty = match want {
            QuantKind::Q8_0 => GgufType::Q8_0,
            QuantKind::Q4_K => GgufType::Q4_K,
        };
        if ty == want_ty {
            let bytes = self.src.tensor_bytes(name).map_err(|e| e.to_string())?;
            Ok(QuantMatrixRef {
                rows,
                cols,
                bytes: Cow::Borrowed(bytes),
            })
        } else {
            let values = self.src.dequantize(name).map_err(|e| e.to_string())?;
            Ok(QuantMatrixRef {
                rows,
                cols,
                bytes: Cow::Owned(self.quantize_to(&values, want)),
            })
        }
    }

    fn fetch_quant(
        &self,
        name: &str,
        rows: usize,
        cols: usize,
        want: QuantKind,
    ) -> Result<QuantMatrix, String> {
        Ok(self.fetch_quant_ref(name, rows, cols, want)?.to_owned())
    }

    fn fetch_norm(&self, name: &str, d: usize) -> Result<Vec<f32>, String> {
        self.check_shape(name, d, 0)?;
        self.src.dequantize(name).map_err(|e| e.to_string())
    }

    fn fetch_block(
        &self,
        prefix: &str,
        t: &moshi_core::TransformerConfig,
    ) -> Result<BlockWeightsQ, String> {
        let (d, ff) = (t.d_model, t.dim_feedforward);
        let q = self.config.quant;
        Ok(BlockWeightsQ {
            attn_norm: self.fetch_norm(&format!("{prefix}.norm1.alpha"), d)?,
            qkv: self.fetch_quant(&format!("{prefix}.self_attn.in_proj_weight"), 3 * d, d, q)?,
            wo: self.fetch_quant(&format!("{prefix}.self_attn.out_proj.weight"), d, d, q)?,
            ffn_norm: self.fetch_norm(&format!("{prefix}.norm2.alpha"), d)?,
            gate_up: self.fetch_quant(
                &format!("{prefix}.gating.linear_in.weight"),
                2 * ff,
                d,
                q,
            )?,
            down: self.fetch_quant(&format!("{prefix}.gating.linear_out.weight"), d, ff, q)?,
        })
    }
}

impl<S: TensorSource> WeightProvider for GgufProvider<'_, S> {
    fn config(&self) -> ForwardConfig {
        self.config
    }

    fn temporal_emb_table(&self, stream: usize) -> Result<QuantMatrixRef<'_>, String> {
        let cfg = &self.config;
        if stream >= cfg.num_streams() {
            return Err(format!("temporal emb stream {stream} out of range"));
        }
        let rows = if stream == 0 {
            cfg.text_in_vocab
        } else {
            cfg.audio_vocab
        };
        // Embeddings are always Q8_0 (checkpoint-native).
        self.fetch_quant_ref(
            &temporal_emb_name(stream),
            rows,
            cfg.temporal.d_model,
            QuantKind::Q8_0,
        )
    }

    fn temporal_block(&self, layer: usize) -> Result<BlockWeightsQ, String> {
        if layer >= self.config.temporal.num_layers {
            return Err(format!("temporal layer {layer} out of range"));
        }
        self.fetch_block(&block_prefix_temporal(layer), &self.config.temporal)
    }

    fn out_norm(&self) -> Result<Vec<f32>, String> {
        self.fetch_norm("out_norm.alpha", self.config.temporal.d_model)
    }

    fn text_head(&self) -> Result<QuantMatrixRef<'_>, String> {
        self.fetch_quant_ref(
            "text_linear.weight",
            self.config.text_out_vocab,
            self.config.temporal.d_model,
            self.config.head_quant(),
        )
    }

    fn depth_slice(&self, slice: usize) -> Result<DepthSliceWeights, String> {
        let cfg = self.config;
        if slice >= cfg.codebooks {
            return Err(format!("depth slice {slice} out of range"));
        }
        let (d, dd) = (cfg.temporal.d_model, cfg.depth.d_model);
        let in_vocab = if slice == 0 {
            cfg.text_in_vocab
        } else {
            cfg.audio_vocab
        };
        let p = format!("depformer.{slice}");
        Ok(DepthSliceWeights {
            emb: self.fetch_quant(&format!("{p}.emb.weight"), in_vocab, dd, QuantKind::Q8_0)?,
            in_vocab,
            linear_in: self.fetch_quant(&format!("{p}.linear_in.weight"), dd, d, cfg.quant)?,
            blocks: (0..cfg.depth.num_layers)
                .map(|l| self.fetch_block(&block_prefix_depth(slice, l), &cfg.depth))
                .collect::<Result<Vec<_>, _>>()?,
            linear_out: self.fetch_quant(
                &format!("{p}.linear_out.weight"),
                cfg.audio_vocab - 1,
                dd,
                cfg.head_quant(),
            )?,
        })
    }

    fn converted_tensors(&self) -> usize {
        self.converted.get()
    }
}

/// Outcome of [`load_forward_weights`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LoadReport {
    /// Tensors fetched (== `expected_tensors(config).len()`).
    pub tensors: usize,
    /// Tensors dequantized+requantized (stored type != wanted).
    pub converted: usize,
}

/// Load owned [`ForwardWeights`] from GGUF (CPU oracle / tests /
/// small configs). For the 7B checkpoint prefer streaming upload
/// via [`GgufProvider`] — this copies every tensor into RAM.
pub fn load_forward_weights<S: TensorSource>(
    src: &S,
    config: ForwardConfig,
) -> Result<(ForwardWeights, LoadReport), String> {
    let tensors = validate_gguf_header(src, &config)?;
    let provider = GgufProvider::new(src, config);
    let weights = ForwardWeights {
        config,
        temporal_emb_tables: (0..config.num_streams())
            .map(|s| provider.temporal_emb_table(s).map(|t| t.to_owned()))
            .collect::<Result<Vec<_>, _>>()?,
        temporal_blocks: (0..config.temporal.num_layers)
            .map(|l| provider.temporal_block(l))
            .collect::<Result<Vec<_>, _>>()?,
        out_norm: provider.out_norm()?,
        text_head: provider.text_head()?.to_owned(),
        depth_slices: (0..config.codebooks)
            .map(|s| provider.depth_slice(s))
            .collect::<Result<Vec<_>, _>>()?,
    };
    Ok((
        weights,
        LoadReport {
            tensors,
            converted: provider.converted_tensors(),
        },
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::forward::{CpuForward, FrameInput, StepOptions};
    use moshi_core::gguf::{write_gguf, GgufFile, TensorData};

    /// Serialize ForwardWeights as a GGUF with manifest tensor names
    /// at the weights' config dims (dims in GGUF reversed order).
    fn weights_to_gguf(w: &ForwardWeights) -> Vec<u8> {
        let cfg = w.config;
        let mut owned: Vec<(String, Vec<u64>, GgufType, Vec<u8>)> = Vec::new();
        let quant_ty = match cfg.quant {
            QuantKind::Q8_0 => GgufType::Q8_0,
            QuantKind::Q4_K => GgufType::Q4_K,
        };
        fn push_matrix(
            owned: &mut Vec<(String, Vec<u64>, GgufType, Vec<u8>)>,
            name: String,
            m: &QuantMatrix,
            ty: GgufType,
        ) {
            owned.push((
                name,
                vec![m.cols as u64, m.rows as u64],
                ty,
                m.bytes.clone(),
            ));
        }
        fn push_norm(
            owned: &mut Vec<(String, Vec<u64>, GgufType, Vec<u8>)>,
            name: String,
            v: &[f32],
        ) {
            owned.push((
                name,
                vec![v.len() as u64, 1, 1],
                GgufType::F32,
                v.iter().flat_map(|x| x.to_le_bytes()).collect(),
            ));
        }
        fn push_block(
            owned: &mut Vec<(String, Vec<u64>, GgufType, Vec<u8>)>,
            prefix: String,
            b: &BlockWeightsQ,
            quant_ty: GgufType,
        ) {
            push_norm(owned, format!("{prefix}.norm1.alpha"), &b.attn_norm);
            push_matrix(
                owned,
                format!("{prefix}.self_attn.in_proj_weight"),
                &b.qkv,
                quant_ty,
            );
            push_matrix(
                owned,
                format!("{prefix}.self_attn.out_proj.weight"),
                &b.wo,
                quant_ty,
            );
            push_norm(owned, format!("{prefix}.norm2.alpha"), &b.ffn_norm);
            push_matrix(
                owned,
                format!("{prefix}.gating.linear_in.weight"),
                &b.gate_up,
                quant_ty,
            );
            push_matrix(
                owned,
                format!("{prefix}.gating.linear_out.weight"),
                &b.down,
                quant_ty,
            );
        }
        for (s, t) in w.temporal_emb_tables.iter().enumerate() {
            push_matrix(&mut owned, temporal_emb_name(s), t, GgufType::Q8_0);
        }
        for (l, b) in w.temporal_blocks.iter().enumerate() {
            push_block(&mut owned, block_prefix_temporal(l), b, quant_ty);
        }
        push_norm(&mut owned, "out_norm.alpha".into(), &w.out_norm);
        push_matrix(
            &mut owned,
            "text_linear.weight".into(),
            &w.text_head,
            GgufType::Q8_0, // heads always Q8 (mixed policy)
        );
        for (s, slice) in w.depth_slices.iter().enumerate() {
            push_matrix(
                &mut owned,
                format!("depformer.{s}.emb.weight"),
                &slice.emb,
                GgufType::Q8_0,
            );
            push_matrix(
                &mut owned,
                format!("depformer.{s}.linear_in.weight"),
                &slice.linear_in,
                quant_ty,
            );
            for (l, b) in slice.blocks.iter().enumerate() {
                push_block(&mut owned, block_prefix_depth(s, l), b, quant_ty);
            }
            push_matrix(
                &mut owned,
                format!("depformer.{s}.linear_out.weight"),
                &slice.linear_out,
                GgufType::Q8_0, // heads always Q8 (mixed policy)
            );
        }
        let tensors: Vec<TensorData<'_>> = owned
            .iter()
            .map(|(name, dims, ty, bytes)| TensorData {
                name,
                dims,
                ty: *ty,
                bytes,
            })
            .collect();
        write_gguf(2, &[], &tensors).unwrap()
    }

    #[test]
    fn gguf_roundtrip_tiny_raw_q8_no_conversions() {
        let cfg = ForwardConfig::tiny();
        let weights = ForwardWeights::generate(cfg, 21).unwrap();
        let bytes = weights_to_gguf(&weights);
        let file = GgufFile::parse(&bytes).unwrap();
        assert_eq!(
            validate_gguf_header(&file, &cfg).unwrap(),
            expected_tensors(&cfg).len()
        );
        let (loaded, report) = load_forward_weights(&file, cfg).unwrap();
        assert_eq!(report.converted, 0, "raw Q8 path must not convert");
        assert_eq!(report.tensors, expected_tensors(&cfg).len());
        // Byte-identical tensors.
        assert_eq!(loaded.temporal_emb_tables, weights.temporal_emb_tables);
        assert_eq!(loaded.text_head, weights.text_head);
        assert_eq!(
            loaded.temporal_blocks[0].qkv.bytes,
            weights.temporal_blocks[0].qkv.bytes
        );
        assert_eq!(loaded.depth_slices[0].emb, weights.depth_slices[0].emb);
        assert_eq!(loaded.out_norm, weights.out_norm);
        // CPU step parity: loaded weights produce identical output.
        let mut a = CpuForward::new(&weights);
        let mut b = CpuForward::new(&loaded);
        let input = FrameInput::pad(&cfg);
        let opts = StepOptions { read_logits: true };
        assert_eq!(a.step(&input, opts).unwrap(), b.step(&input, opts).unwrap());
        // Streaming provider agrees tensor-by-tensor.
        let provider = GgufProvider::new(&file, cfg);
        assert_eq!(
            provider.temporal_emb_table(0).unwrap().bytes.as_ref(),
            weights.temporal_emb_tables[0].bytes.as_slice()
        );
        assert_eq!(
            provider.temporal_block(0).unwrap().gate_up.bytes,
            weights.temporal_blocks[0].gate_up.bytes
        );
        assert_eq!(provider.converted_tensors(), 0);
    }

    #[test]
    fn gguf_roundtrip_medium_mixed_q4_matrices_q8_heads() {
        // The browser shard layout through the GGUF path: Q4_K
        // matrices, Q8_0 embeddings/heads, f32 norms. Raw blocks
        // everywhere -> zero conversions, byte-identical tensors,
        // identical CPU step.
        let cfg = ForwardConfig::medium(QuantKind::Q4_K);
        let weights = ForwardWeights::generate(cfg, 23).unwrap();
        // Head byte lengths prove Q8 (34 B/32), not Q4_K (144 B/256).
        assert_eq!(
            weights.text_head.bytes.len(),
            cfg.text_out_vocab * (cfg.temporal.d_model / 32) * 34
        );
        assert_eq!(
            weights.depth_slices[0].linear_out.bytes.len(),
            (cfg.audio_vocab - 1) * (cfg.depth.d_model / 32) * 34
        );
        assert_eq!(
            weights.temporal_blocks[0].qkv.bytes.len(),
            3 * cfg.temporal.d_model * (cfg.temporal.d_model / 256) * 144
        );
        let bytes = weights_to_gguf(&weights);
        let file = GgufFile::parse(&bytes).unwrap();
        let (loaded, report) = load_forward_weights(&file, cfg).unwrap();
        assert_eq!(report.converted, 0, "mixed raw path must not convert");
        assert_eq!(loaded.text_head, weights.text_head);
        assert_eq!(
            loaded.depth_slices[3].linear_out,
            weights.depth_slices[3].linear_out
        );
        assert_eq!(
            loaded.temporal_blocks[1].gate_up.bytes,
            weights.temporal_blocks[1].gate_up.bytes
        );
        let mut a = CpuForward::new(&weights);
        let mut b = CpuForward::new(&loaded);
        let input = FrameInput::pad(&cfg);
        let opts = StepOptions { read_logits: true };
        assert_eq!(a.step(&input, opts).unwrap(), b.step(&input, opts).unwrap());
    }

    #[test]
    fn gguf_header_validation_names_problems() {
        let cfg = ForwardConfig::tiny();
        let weights = ForwardWeights::generate(cfg, 21).unwrap();
        let bytes = weights_to_gguf(&weights);
        let file = GgufFile::parse(&bytes).unwrap();
        // Wrong config (medium) against tiny tensors: named mismatch.
        let err = validate_gguf_header(&file, &ForwardConfig::medium(QuantKind::Q8_0)).unwrap_err();
        assert!(err.contains("does not match"), "{err}");
        // Empty GGUF: everything missing.
        let empty = write_gguf(2, &[], &[]).unwrap();
        let empty = GgufFile::parse(&empty).unwrap();
        let err = validate_gguf_header(&empty, &cfg).unwrap_err();
        assert!(err.contains("missing text_emb.weight"), "{err}");
    }

    #[test]
    fn stock_expected_tensors_match_manifest() {
        // The provider's expected list at stock shape must equal the
        // verified 523-tensor manifest (names + shapes).
        let cfg = ForwardConfig::moshi_shape(QuantKind::Q8_0);
        let expected = expected_tensors(&cfg);
        assert_eq!(expected.len(), 523);
        let manifest = moshi_core::manifest::WeightManifest::moshika();
        let manifest_set: std::collections::HashMap<&str, &[usize]> = manifest
            .tensors
            .iter()
            .map(|t| (t.name.as_str(), t.shape.as_slice()))
            .collect();
        for (name, shape) in &expected {
            assert_eq!(
                manifest_set.get(name.as_str()).copied(),
                Some(shape.as_slice()),
                "{name}"
            );
        }
    }
}
