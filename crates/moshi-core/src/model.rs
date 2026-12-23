//! Complete Moshi LM step (temporal + depth) on CPU, from any
//! [`WeightSource`]: a memory-mapped GGUF checkpoint (fused Q8_0
//! dequant-matvec, weights never materialized as f32), a partial
//! parity pack of range-fetched real tensors, dense in-memory
//! weights (tiny synthetic engine), or structured synthetic weights
//! at full Moshika shape (shape/logic test without 8 GB of weights).
//!
//! Architecture semantics resolved against upstream Kyutai source
//! (Apache-2.0, read 2026-12-13; citations in docs/PARITY.md, no
//! code copied):
//!
//! * 17-stream embed-sum: text + `emb.0..7` generated + `emb.8..15`
//!   user, plain sum, no scale/norm (lm.rs:876-895 `forward_cond`).
//! * Temporal: 32 pre-norm blocks, RMSNorm eps 1e-8
//!   (transformer.rs:643), fused `in_proj_weight` rows `[Q; K; V]`
//!   (reshape `(b,t,3,heads,head_dim)`, transformer.rs:458-462),
//!   RoPE interleaved pairs, theta 10000 (transformer.rs:357,370;
//!   lm.rs:93), attention scale `1/sqrt(head_dim)`, gated FFN
//!   `silu(first_half) * second_half` (transformer.rs:568-571).
//! * `out_norm` applied to the temporal output; text logits and
//!   the depformer both consume the **normed** hidden state
//!   (lm.rs:898-899 returns `(logits, ys)` with `ys` normed;
//!   lm_generate_multistream.rs:257-268 passes `ys` to
//!   `depformer_sample`). v0.2's tiny engine fed the depformer the
//!   un-normed state — fixed.
//! * Depformer: 8 slices, each its own 6-layer d=1024 transformer,
//!   no positional embedding (lm.rs:60-67), context = 8 slices.
//!   Slice 0 embeds the sampled text token (vocab 32001), slices
//!   1-7 embed the previous slice's audio token (vocab 2049); no
//!   slice can emit the audio pad (2048 outs) (lm.rs:521-537).
//!   Per slice: `linear_in(hidden) + emb(prev_token)`, transformer
//!   with KV state carried slice-to-slice (`copy_state`,
//!   lm.rs:548-553 — here one shared depth KV cache per frame,
//!   which is the same sequence of appends), `linear_out` logits.
//!   During the first `acoustic_delay` steps, slices 1-7 are
//!   teacher-forced with the audio pad as their input token
//!   (`ForcedAudioTokens`, lm.rs:1098-1116) while still sampling.
//! * Delay/token conventions: see [`crate::stream`] and
//!   [`crate::config::MoshiConfig::text_pad`] (pad=3, eop=0,
//!   start=32000, audio pad=2048, acoustic_delay=2).
//!
//! Memory: with GGUF weights the only large allocations are the
//! temporal KV cache (lazy, capped 32 x 3001 x 4096 x 2 x 4 B =
//! 3.15 GB f32 at full 3000-frame context; ~1 MB/frame of growth)
//! and per-matvec outputs (<= 32000 f32). The checkpoint itself is
//! mmap'd and paged by the OS. This is a correctness reference,
//! single-threaded: expect seconds/frame on CPU, not realtime.

use std::collections::HashMap;

use thiserror::Error;

use crate::config::{MoshiConfig, TransformerConfig};
use crate::cpu::{attention_decode, rms_norm, rope_apply, silu, RMS_EPS};
use crate::gguf::{dequantize_tensor, GgufError, GgufType, TensorSource};
use crate::kv::{KvRingCache, KvStorage};
use crate::quant::matvec_q8_0;
use crate::sampling::{argmax, sample, Rng, SamplingParams};
use crate::stream::StreamAligner;

#[derive(Debug, Error)]
pub enum ModelError {
    #[error(transparent)]
    Gguf(#[from] GgufError),
    #[error("invalid model input: {0}")]
    Invalid(String),
    #[error("tensor {name}: want shape {want:?}, got {got:?}")]
    Shape {
        name: String,
        want: Vec<usize>,
        got: Vec<usize>,
    },
}

pub type Result<T> = std::result::Result<T, ModelError>;

fn shape_err(name: &str, want: &[usize], got: &[usize]) -> ModelError {
    ModelError::Shape {
        name: name.to_string(),
        want: want.to_vec(),
        got: got.to_vec(),
    }
}

/// Where model weights come from. All matrices are logical row-major
/// `[rows, cols]`; embedding tables `[vocab, dim]`.
pub trait WeightSource {
    /// `y = W x` for `W [rows, cols]`.
    fn matvec(&self, name: &str, rows: usize, cols: usize, x: &[f32]) -> Result<Vec<f32>>;
    /// One embedding row `[dim]`.
    fn embed_row(&self, name: &str, token: u32, dim: usize) -> Result<Vec<f32>>;
    /// A 1-D tensor (RMSNorm alpha) of length `len`.
    fn vector(&self, name: &str, len: usize) -> Result<Vec<f32>>;
    /// Logical shape if known (lets the block derive gated hidden
    /// width from `gating.linear_in.weight` instead of config).
    fn shape(&self, _name: &str) -> Option<Vec<usize>> {
        None
    }
}

// ------------------------------------------------------------ GGUF source

/// Weights from a GGUF tensor source (mmap file or byte slice).
/// Q8_0 matrices use the fused dequant-matvec; other types fall
/// back to dequantize-then-matvec (norms are F32 vectors).
pub struct GgufWeights<S: TensorSource> {
    src: S,
}

impl<S: TensorSource> GgufWeights<S> {
    pub fn new(src: S) -> Self {
        Self { src }
    }
    pub fn source(&self) -> &S {
        &self.src
    }
    fn check(&self, name: &str, want: &[usize]) -> Result<GgufType> {
        let info = self
            .src
            .tensor(name)
            .ok_or_else(|| GgufError::TensorNotFound(name.to_string()))?;
        let got = info.logical_shape();
        if got != want {
            return Err(shape_err(name, want, &got));
        }
        Ok(info.ty)
    }
}

impl<S: TensorSource> WeightSource for GgufWeights<S> {
    fn matvec(&self, name: &str, rows: usize, cols: usize, x: &[f32]) -> Result<Vec<f32>> {
        if x.len() != cols {
            return Err(ModelError::Invalid(format!(
                "matvec {name}: x len {} != cols {cols}",
                x.len()
            )));
        }
        let ty = self.check(name, &[rows, cols])?;
        let bytes = self.src.tensor_bytes(name)?;
        if ty == GgufType::Q8_0 && cols.is_multiple_of(32) {
            Ok(matvec_q8_0(bytes, rows, cols, x))
        } else {
            let w = dequantize_tensor(ty, bytes, rows * cols)?;
            Ok(crate::cpu::matvec(&w, rows, cols, x))
        }
    }

    fn embed_row(&self, name: &str, token: u32, dim: usize) -> Result<Vec<f32>> {
        let info = self
            .src
            .tensor(name)
            .ok_or_else(|| GgufError::TensorNotFound(name.to_string()))?;
        let shape = info.logical_shape();
        if shape.len() != 2 || shape[1] != dim || (token as usize) >= shape[0] {
            return Err(shape_err(
                name,
                &[shape.first().copied().unwrap_or(0), dim],
                &shape,
            ));
        }
        let bytes = self.src.tensor_bytes(name)?;
        // Slice just this row's bytes where the format allows it.
        let row_bytes = info.ty.byte_len(dim as u64).map(|b| b as usize);
        match row_bytes {
            Some(rb) if bytes.len() >= rb * (token as usize + 1) => Ok(dequantize_tensor(
                info.ty,
                &bytes[rb * token as usize..rb * (token as usize + 1)],
                dim,
            )?),
            _ => {
                let all = dequantize_tensor(info.ty, bytes, shape[0] * dim)?;
                Ok(all[token as usize * dim..(token as usize + 1) * dim].to_vec())
            }
        }
    }

    fn vector(&self, name: &str, len: usize) -> Result<Vec<f32>> {
        self.check(name, &[len])?;
        Ok(self.src.dequantize(name)?)
    }

    fn shape(&self, name: &str) -> Option<Vec<usize>> {
        self.src.tensor(name).map(|t| t.logical_shape())
    }
}

// ------------------------------------------------------------ dense source

/// Dense f32 weights by name (tiny synthetic engine, tests).
#[derive(Debug, Default, Clone)]
pub struct DenseWeights {
    tensors: HashMap<String, (Vec<usize>, Vec<f32>)>,
}

impl DenseWeights {
    pub fn new() -> Self {
        Self::default()
    }
    pub fn insert(&mut self, name: &str, shape: Vec<usize>, data: Vec<f32>) {
        debug_assert_eq!(shape.iter().product::<usize>(), data.len(), "{name}");
        self.tensors.insert(name.to_string(), (shape, data));
    }
    fn get(&self, name: &str, want: &[usize]) -> Result<&[f32]> {
        let (shape, data) = self
            .tensors
            .get(name)
            .ok_or_else(|| GgufError::TensorNotFound(name.to_string()))?;
        if shape != want {
            return Err(shape_err(name, want, shape));
        }
        Ok(data)
    }
}

impl WeightSource for DenseWeights {
    fn matvec(&self, name: &str, rows: usize, cols: usize, x: &[f32]) -> Result<Vec<f32>> {
        Ok(crate::cpu::matvec(
            self.get(name, &[rows, cols])?,
            rows,
            cols,
            x,
        ))
    }
    fn embed_row(&self, name: &str, token: u32, dim: usize) -> Result<Vec<f32>> {
        let (shape, data) = self
            .tensors
            .get(name)
            .ok_or_else(|| GgufError::TensorNotFound(name.to_string()))?;
        if shape.len() != 2 || shape[1] != dim || (token as usize) >= shape[0] {
            return Err(shape_err(name, &[0, dim], shape));
        }
        Ok(data[token as usize * dim..(token as usize + 1) * dim].to_vec())
    }
    fn vector(&self, name: &str, len: usize) -> Result<Vec<f32>> {
        Ok(self.get(name, &[len])?.to_vec())
    }
    fn shape(&self, name: &str) -> Option<Vec<usize>> {
        self.tensors.get(name).map(|(s, _)| s.clone())
    }
}

// ------------------------------------------------------- synthetic source

/// Structured synthetic weights at any shape, including full
/// Moshika: each matrix is rank-1, `W = scale * u v^T / sqrt(cols)`
/// with `u`/`v` hashed from the tensor name, so a full-shape step
/// exercises every shape, allocation and code path in O(rows+cols)
/// per matvec instead of materializing 7.7B weights. This proves
/// shape/logic/finiteness/determinism — it is **not** dense
/// arithmetic and says nothing about real-weight outputs or speed
/// of the dense path. Embedding rows and norm alphas are hashed
/// vectors of realistic magnitude.
#[derive(Debug, Clone, Copy)]
pub struct SyntheticWeights {
    pub seed: u64,
}

fn hash_unit(seed: u64, name: &str, kind: u8, idx: usize) -> f32 {
    // splitmix64 over (seed, name, kind, idx) -> (-1, 1)
    let mut h = seed ^ 0x9e37_79b9_7f4a_7c15;
    for b in name.bytes() {
        h = (h ^ b as u64).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        h ^= h >> 27;
    }
    h ^= (kind as u64) << 56 | idx as u64;
    h = h.wrapping_mul(0x94d0_49bb_1331_11eb);
    h ^= h >> 31;
    ((h >> 40) as f32 / (1u64 << 23) as f32) - 1.0
}

fn synthetic_scale(name: &str) -> f32 {
    if name.ends_with("gating.linear_out.weight") || name.ends_with("out_proj.weight") {
        0.3
    } else if name.ends_with("text_linear.weight") || name.ends_with("linear_out.weight") {
        1.0
    } else {
        0.5
    }
}

impl WeightSource for SyntheticWeights {
    fn matvec(&self, name: &str, rows: usize, cols: usize, x: &[f32]) -> Result<Vec<f32>> {
        if x.len() != cols {
            return Err(ModelError::Invalid(format!("matvec {name}: bad x len")));
        }
        let dot: f32 = (0..cols)
            .map(|j| hash_unit(self.seed, name, b'v', j) * x[j])
            .sum::<f32>()
            / (cols as f32).sqrt();
        let scale = synthetic_scale(name);
        Ok((0..rows)
            .map(|i| scale * hash_unit(self.seed, name, b'u', i) * dot)
            .collect())
    }
    fn embed_row(&self, name: &str, token: u32, dim: usize) -> Result<Vec<f32>> {
        Ok((0..dim)
            .map(|i| 0.08 * hash_unit(self.seed, name, b'e', token as usize * dim + i))
            .collect())
    }
    fn vector(&self, name: &str, len: usize) -> Result<Vec<f32>> {
        Ok((0..len)
            .map(|i| 1.0 + 0.1 * hash_unit(self.seed, name, b'n', i))
            .collect())
    }
}

// ---------------------------------------------------------- parity pack

/// A partial set of real tensors range-fetched from the checkpoint
/// (see `scripts/parity_fetch.py`): a directory with `pack.json`
/// plus one raw-bytes file per tensor (or per contiguous row range
/// for embedding tables, via `first_row`). Lets parity stages run
/// on real layer-0 / depformer-slice tensors without the 8.17 GB
/// file. Native only (filesystem).
#[cfg(not(target_arch = "wasm32"))]
pub struct PackWeights {
    tensors: HashMap<String, PackTensor>,
}

#[cfg(not(target_arch = "wasm32"))]
struct PackTensor {
    shape: Vec<usize>,
    ty: GgufType,
    first_row: usize,
    bytes: Vec<u8>,
}

#[cfg(not(target_arch = "wasm32"))]
impl PackWeights {
    pub fn open(dir: &std::path::Path) -> Result<Self> {
        let manifest = std::fs::read_to_string(dir.join("pack.json"))
            .map_err(|e| ModelError::Invalid(format!("read pack.json: {e}")))?;
        let v: serde_json::Value = serde_json::from_str(&manifest)
            .map_err(|e| ModelError::Invalid(format!("parse pack.json: {e}")))?;
        let mut tensors = HashMap::new();
        for entry in v["tensors"].as_array().cloned().unwrap_or_default() {
            let name = entry["name"].as_str().unwrap_or_default().to_string();
            let shape: Vec<usize> = entry["shape"]
                .as_array()
                .map(|a| {
                    a.iter()
                        .filter_map(|x| x.as_u64().map(|n| n as usize))
                        .collect()
                })
                .unwrap_or_default();
            let ty = match entry["ty"].as_str().unwrap_or_default() {
                "Q8_0" => GgufType::Q8_0,
                "F32" => GgufType::F32,
                "F16" => GgufType::F16,
                "BF16" => GgufType::BF16,
                other => {
                    return Err(ModelError::Invalid(format!(
                        "pack tensor {name}: unsupported ty {other}"
                    )))
                }
            };
            let first_row = entry["first_row"].as_u64().unwrap_or(0) as usize;
            let file = entry["file"].as_str().unwrap_or_default();
            let bytes = std::fs::read(dir.join(file))
                .map_err(|e| ModelError::Invalid(format!("read pack tensor {name}: {e}")))?;
            tensors.insert(
                name,
                PackTensor {
                    shape,
                    ty,
                    first_row,
                    bytes,
                },
            );
        }
        Ok(Self { tensors })
    }

    fn get(&self, name: &str) -> Result<&PackTensor> {
        self.tensors
            .get(name)
            .ok_or_else(|| GgufError::TensorNotFound(name.to_string()).into())
    }
}

#[cfg(not(target_arch = "wasm32"))]
impl WeightSource for PackWeights {
    fn matvec(&self, name: &str, rows: usize, cols: usize, x: &[f32]) -> Result<Vec<f32>> {
        let t = self.get(name)?;
        if t.shape != [rows, cols] || t.first_row != 0 {
            return Err(shape_err(name, &[rows, cols], &t.shape));
        }
        if t.ty == GgufType::Q8_0 && cols.is_multiple_of(32) {
            Ok(matvec_q8_0(&t.bytes, rows, cols, x))
        } else {
            let w = dequantize_tensor(t.ty, &t.bytes, rows * cols)?;
            Ok(crate::cpu::matvec(&w, rows, cols, x))
        }
    }
    fn embed_row(&self, name: &str, token: u32, dim: usize) -> Result<Vec<f32>> {
        let t = self.get(name)?;
        if t.shape.len() != 2 || t.shape[1] != dim {
            return Err(shape_err(name, &[0, dim], &t.shape));
        }
        let token = token as usize;
        if token < t.first_row {
            return Err(ModelError::Invalid(format!(
                "pack tensor {name}: row {token} not fetched (first_row {})",
                t.first_row
            )));
        }
        let row = token - t.first_row;
        let rb =
            t.ty.byte_len(dim as u64)
                .ok_or(GgufError::UnsupportedType(t.ty))? as usize;
        if t.bytes.len() < rb * (row + 1) {
            return Err(ModelError::Invalid(format!(
                "pack tensor {name}: row {token} not fetched"
            )));
        }
        Ok(dequantize_tensor(
            t.ty,
            &t.bytes[rb * row..rb * (row + 1)],
            dim,
        )?)
    }
    fn vector(&self, name: &str, len: usize) -> Result<Vec<f32>> {
        let t = self.get(name)?;
        if t.shape.iter().product::<usize>() != len {
            return Err(shape_err(name, &[len], &t.shape));
        }
        Ok(dequantize_tensor(t.ty, &t.bytes, len)?)
    }
    fn shape(&self, name: &str) -> Option<Vec<usize>> {
        self.tensors.get(name).map(|t| t.shape.clone())
    }
}

// ------------------------------------------------------------- block step

/// Gated hidden width for a block: from the weight shape when the
/// source knows it, else the config formula.
fn gated_hidden<W: WeightSource>(w: &W, prefix: &str, cfg: &TransformerConfig) -> usize {
    match w.shape(&format!("{prefix}.gating.linear_in.weight")) {
        Some(shape) if shape.len() == 2 && shape[1] == cfg.d_model => shape[0] / 2,
        _ => cfg.gated_hidden(),
    }
}

/// One pre-norm transformer block from a weight source. `prefix` is
/// e.g. `transformer.layers.0` or `depformer.3.transformer.layers.2`.
/// Pushes this position's K/V into `kv` at `layer`.
#[allow(clippy::too_many_arguments)]
pub fn block_forward<W: WeightSource>(
    w: &W,
    prefix: &str,
    cfg: &TransformerConfig,
    x: &[f32],
    kv: &mut KvRingCache,
    layer: usize,
    position: usize,
    use_rope: bool,
) -> Result<Vec<f32>> {
    let d = cfg.d_model;
    if x.len() != d {
        return Err(ModelError::Invalid(format!(
            "block {prefix}: x len {} != d {d}",
            x.len()
        )));
    }
    let hidden = gated_hidden(w, prefix, cfg);

    // Attention: norm1 -> fused QKV [Q;K;V] -> RoPE -> KV -> attn -> out.
    let alpha1 = w.vector(&format!("{prefix}.norm1.alpha"), d)?;
    let h = rms_norm(x, &alpha1, RMS_EPS);
    let qkv = w.matvec(&format!("{prefix}.self_attn.in_proj_weight"), 3 * d, d, &h)?;
    let mut q = qkv[..d].to_vec();
    let mut k = qkv[d..2 * d].to_vec();
    let v = qkv[2 * d..].to_vec();
    if use_rope {
        rope_apply(&mut q, position, cfg.num_heads, cfg.rope_max_period);
        rope_apply(&mut k, position, cfg.num_heads, cfg.rope_max_period);
    }
    kv.push(layer, &k, &v);
    let attn = attention_decode(&q, kv, layer, cfg.num_heads);
    let attn = w.matvec(&format!("{prefix}.self_attn.out_proj.weight"), d, d, &attn)?;
    let mut x: Vec<f32> = x.iter().zip(&attn).map(|(a, b)| a + b).collect();

    // Gated FFN: norm2 -> linear_in [gate;up] -> silu(gate)*up -> out.
    let alpha2 = w.vector(&format!("{prefix}.norm2.alpha"), d)?;
    let h = rms_norm(&x, &alpha2, RMS_EPS);
    let gate_up = w.matvec(
        &format!("{prefix}.gating.linear_in.weight"),
        2 * hidden,
        d,
        &h,
    )?;
    let gated: Vec<f32> = gate_up[..hidden]
        .iter()
        .zip(&gate_up[hidden..])
        .map(|(g, u)| silu(*g) * u)
        .collect();
    let ffn = w.matvec(
        &format!("{prefix}.gating.linear_out.weight"),
        d,
        hidden,
        &gated,
    )?;
    for (a, b) in x.iter_mut().zip(&ffn) {
        *a += b;
    }
    Ok(x)
}

/// 17-stream embedding sum: text row + one row per audio stream
/// (`emb.0..` in stream order), plain sum.
pub fn embed_sum<W: WeightSource>(
    w: &W,
    cfg: &MoshiConfig,
    text_token: u32,
    audio_codes: &[u32],
) -> Result<Vec<f32>> {
    let d = cfg.temporal.d_model;
    let mut x = w.embed_row("text_emb.weight", text_token, d)?;
    for (i, &tok) in audio_codes.iter().enumerate() {
        let row = w.embed_row(&format!("emb.{i}.weight"), tok, d)?;
        for (a, b) in x.iter_mut().zip(&row) {
            *a += b;
        }
    }
    Ok(x)
}

/// One depformer slice: `linear_in(hidden) + emb(prev_token)` ->
/// 6 depth blocks (KV carried in `depth_kv` across slices) ->
/// `linear_out` logits over `audio_vocab - 1`. `hidden` is the
/// **out-normed** temporal state. Returns logits.
pub fn depformer_slice_forward<W: WeightSource>(
    w: &W,
    cfg: &MoshiConfig,
    slice: usize,
    hidden: &[f32],
    prev_token: u32,
    depth_kv: &mut KvRingCache,
) -> Result<Vec<f32>> {
    let d = cfg.temporal.d_model;
    let dd = cfg.depth.d_model;
    let prefix = format!("depformer.{slice}");
    let mut h = w.matvec(&format!("{prefix}.linear_in.weight"), dd, d, hidden)?;
    let emb = w.embed_row(&format!("{prefix}.emb.weight"), prev_token, dd)?;
    for (a, b) in h.iter_mut().zip(&emb) {
        *a += b;
    }
    for layer in 0..cfg.depth.num_layers {
        h = block_forward(
            w,
            &format!("{prefix}.transformer.layers.{layer}"),
            &cfg.depth,
            &h,
            depth_kv,
            layer,
            slice,
            false, // depformer: no positional embedding (lm.rs:67)
        )?;
    }
    w.matvec(
        &format!("{prefix}.linear_out.weight"),
        cfg.audio_vocab - 1,
        dd,
        &h,
    )
}

// ------------------------------------------------------------------ model

/// Per-step diagnostics (stage norms / argmaxes) for parity prints.
#[derive(Debug, Clone, PartialEq)]
pub struct StepDiagnostics {
    pub embed_norm: f32,
    pub temporal_norm: f32,
    pub hidden_norm: f32,
    pub text_logits_norm: f32,
    pub text_argmax: u32,
    pub depth_logits_norms: Vec<f32>,
    pub depth_argmaxes: Vec<u32>,
}

/// Output of one full LM step.
#[derive(Debug, Clone, PartialEq)]
pub struct ModelStepOut {
    pub step: usize,
    /// Temporal position (RoPE/KV index) this step ran at: dialogue
    /// step plus any forced prefix frames injected before it.
    pub position: usize,
    /// Codes embedded this step (generated streams, then user).
    pub input_codes: Vec<u32>,
    /// Text token embedded this step (start token at step 0).
    pub input_text_token: u32,
    /// Inner-monologue text token sampled this step.
    pub text_token: u32,
    /// Own-voice audio tokens sampled this step (8 codebooks).
    pub audio_tokens: Vec<u32>,
    /// Complete generated frame now emittable, if any (delay-aligned;
    /// `None` for the first `acoustic_delay` steps).
    pub aligned_audio_tokens: Option<Vec<u32>>,
    pub diagnostics: StepDiagnostics,
}

fn norm(xs: &[f32]) -> f32 {
    xs.iter().map(|v| v * v).sum::<f32>().sqrt()
}

/// The full Moshi LM (temporal + depformer) over a weight source,
/// with upstream multistream state semantics.
pub struct MoshiModel<W: WeightSource> {
    cfg: MoshiConfig,
    weights: W,
    temporal_kv: KvRingCache,
    /// Storage mode for both KV caches (temporal ring and the
    /// per-frame depth cache). The window cap applies only to the
    /// temporal ring; the depth cache always spans its 8 slices.
    kv_storage: KvStorage,
    aligner: StreamAligner,
    /// Temporal position counter: dialogue steps + forced prefix
    /// frames. RoPE/KV indexing uses this, not the dialogue step,
    /// so a pinned style prefix occupies positions `0..P` and the
    /// first dialogue frame runs at position `P`.
    position: usize,
    /// Delayed switch repin: (at_position, injected_start_pos).
    pending_repin: Option<(usize, usize)>,
    prev_text_token: u32,
    rng: Rng,
    text_sampling: SamplingParams,
    audio_sampling: SamplingParams,
}

impl<W: WeightSource> MoshiModel<W> {
    /// `seed` drives both samplers (deterministic). Sampling
    /// defaults match upstream server: text TopK(25, T=0.8), audio
    /// TopK(250, T=0.8) (rust/moshi-server/src/lm.rs:127-134).
    ///
    /// KV defaults: full temporal ring (`context + 1` slots; 3001
    /// stock) in f32 — exactly the historical behaviour. See
    /// [`MoshiModel::with_kv_options`] to cap the window or change
    /// the storage mode.
    pub fn new(cfg: MoshiConfig, weights: W, seed: u64) -> Self {
        Self::with_kv_options(cfg, weights, seed, None, KvStorage::F32)
    }

    /// Like [`MoshiModel::new`], with KV window/storage options.
    ///
    /// `window` caps the temporal ring at that many slots (frames
    /// retained, current frame included): `None` keeps the full
    /// `context + 1` ring, and a window above `context + 1` is
    /// capped to it — the ring never grows past the config context,
    /// so e.g. `Some(22_500)` on the stock config still retains
    /// 3001 slots and a 30-minute session wraps instead of growing
    /// (docs/KV-SIZING.md). A window below `context + 1` trades
    /// history for memory: attention then sees only the most recent
    /// `window` frames, less than the 3000-frame context upstream
    /// trained with, which may cost long-range coherence.
    ///
    /// `storage` selects the packed KV format both caches model
    /// ([`KvStorage::F32`] verbatim, [`KvStorage::F16`] /
    /// [`KvStorage::Q8`] rounded on push in this CPU oracle). The
    /// window does not apply to the per-frame depth cache, which
    /// always spans its config context (8 slices).
    ///
    /// # Panics
    /// If `window` is `Some(0)`.
    pub fn with_kv_options(
        cfg: MoshiConfig,
        weights: W,
        seed: u64,
        window: Option<usize>,
        storage: KvStorage,
    ) -> Self {
        // Upstream attends over up to context+1 positions at
        // t=1 (mask `t_pos <= k_pos + context`,
        // transformer.rs:853-868; trim ibid. :477-486), so the
        // full ring holds context+1 slots; `window` can only
        // shrink it.
        let full_ring = cfg.temporal.context + 1;
        let ring_slots = match window {
            None => full_ring,
            Some(w) => {
                assert!(w > 0, "KV window must be at least 1 slot");
                w.min(full_ring)
            }
        };
        Self {
            temporal_kv: KvRingCache::with_storage(
                cfg.temporal.num_layers,
                ring_slots,
                cfg.temporal.d_model,
                storage,
            ),
            kv_storage: storage,
            aligner: StreamAligner::new(
                cfg.audio_codebooks,
                cfg.audio_codebooks,
                cfg.acoustic_delay_frames,
                cfg.audio_pad(),
            ),
            position: 0,
            pending_repin: None,
            prev_text_token: cfg.text_start(),
            rng: Rng::new(seed),
            text_sampling: SamplingParams {
                temperature: 0.8,
                top_k: 25,
                top_p: 1.0,
            },
            audio_sampling: SamplingParams {
                temperature: 0.8,
                top_k: 250,
                top_p: 1.0,
            },
            cfg,
            weights,
        }
    }

    pub fn config(&self) -> &MoshiConfig {
        &self.cfg
    }

    pub fn weights(&self) -> &W {
        &self.weights
    }

    pub fn step_idx(&self) -> usize {
        self.aligner.step_idx()
    }

    /// Temporal position the next step (dialogue or forced) runs at.
    pub fn position(&self) -> usize {
        self.position
    }

    /// Reserve `n` pinned prefix slots in the temporal KV ring
    /// (style conditioning; see [`KvRingCache::set_pinned`]). Call
    /// after `reset`, before the prefix `step_forced` frames.
    pub fn set_pinned_prefix(&mut self, n: usize) {
        self.temporal_kv.set_pinned(n);
    }

    pub fn pinned_prefix(&self) -> usize {
        self.temporal_kv.pinned()
    }

    /// Mid-session switch repin: copy the last `pinned_prefix`
    /// forced frames' KV over the pinned slots (see
    /// [`KvRingCache::repin_last`]).
    pub fn repin_prefix(&mut self) {
        self.temporal_kv.repin_last();
    }

    /// Prime dialogue state from the forced prefix tail (see
    /// `StreamAligner::prime_after_prefix`); next text embedding is
    /// the text pad, as after the final delimiter.
    pub fn aligner_tail(&self, n: usize) -> (Vec<[u32; 8]>, Vec<[u32; 8]>) {
        self.aligner.tail(n)
    }

    /// Schedule the switch repin for just before the injected
    /// prefix would evict from the live ring (see kv::repin_from).
    pub fn schedule_repin(&mut self, at_position: usize, injected_start_pos: usize) {
        self.pending_repin = Some((at_position, injected_start_pos));
    }

    pub fn prime_after_prefix(&mut self, own: &[[u32; 8]], user: &[[u32; 8]]) {
        self.aligner.prime_after_prefix(own, user);
        self.prev_text_token = self.cfg.text_pad();
    }

    /// Bytes allocated by the temporal KV cache so far (lazy).
    pub fn kv_allocated_bytes(&self) -> usize {
        self.temporal_kv.allocated_bytes()
    }

    /// Temporal ring capacity in slots (frames retained):
    /// `context + 1` by default, less if capped via
    /// [`MoshiModel::with_kv_options`].
    pub fn kv_window(&self) -> usize {
        self.temporal_kv.context()
    }

    /// Packed KV storage mode both caches model.
    pub fn kv_storage(&self) -> KvStorage {
        self.kv_storage
    }

    /// Packed bytes of the full temporal ring at the current
    /// window/storage (the cap lazy allocation grows to; see
    /// [`crate::kv::sizing_bytes`]).
    pub fn kv_storage_bytes(&self) -> u64 {
        self.temporal_kv.storage_bytes()
    }

    pub fn set_sampling(&mut self, text: SamplingParams, audio: SamplingParams) {
        self.text_sampling = text;
        self.audio_sampling = audio;
    }

    pub fn reset(&mut self, seed: u64) {
        self.temporal_kv.clear();
        self.aligner.reset();
        self.position = 0;
        self.pending_repin = None;
        self.prev_text_token = self.cfg.text_start();
        self.rng = Rng::new(seed);
    }

    /// One 80 ms frame step. `user_tokens` are this frame's Mimi
    /// codes for the user stream (8 codebooks, each `< audio_vocab`;
    /// pad allowed). See module docs for what is embedded/sampled.
    pub fn step(&mut self, user_tokens: &[u32]) -> Result<ModelStepOut> {
        let cfg = self.cfg;
        let cb = cfg.audio_codebooks;
        if user_tokens.len() != cb {
            return Err(ModelError::Invalid(format!(
                "user_tokens len {} != codebooks {cb}",
                user_tokens.len()
            )));
        }
        if let Some(&t) = user_tokens.iter().find(|&&t| t as usize >= cfg.audio_vocab) {
            return Err(ModelError::Invalid(format!(
                "user token {t} >= audio_vocab {}",
                cfg.audio_vocab
            )));
        }
        if let Some((at, start_pos)) = self.pending_repin {
            if self.position >= at {
                self.temporal_kv.repin_from(start_pos);
                self.pending_repin = None;
            }
        }
        let step = self.aligner.step_idx();
        let position = self.position;
        let input_codes = self.aligner.begin_step(user_tokens);
        let input_text_token = self.prev_text_token;

        // 1. 17-stream embed-sum.
        let mut x = embed_sum(&self.weights, &cfg, input_text_token, &input_codes)?;
        let embed_norm = norm(&x);

        // 2. Temporal transformer (RoPE, KV ring).
        for layer in 0..cfg.temporal.num_layers {
            x = block_forward(
                &self.weights,
                &format!("transformer.layers.{layer}"),
                &cfg.temporal,
                &x,
                &mut self.temporal_kv,
                layer,
                position,
                true,
            )?;
        }
        let temporal_norm = norm(&x);

        // 3. Out-norm; text logits + depformer consume normed hidden.
        let out_alpha = self
            .weights
            .vector("out_norm.alpha", cfg.temporal.d_model)?;
        let hidden = rms_norm(&x, &out_alpha, RMS_EPS);
        let text_logits = self.weights.matvec(
            "text_linear.weight",
            cfg.text_out_vocab,
            cfg.temporal.d_model,
            &hidden,
        )?;
        let text_argmax = argmax(&text_logits);
        let text_token = sample(&text_logits, self.text_sampling, &mut self.rng);

        // 4. Depformer over codebooks, fresh KV per frame carried
        //    slice-to-slice. First `acoustic_delay` steps force pad
        //    as the input token of slices 1.. (ForcedAudioTokens).
        let mut depth_kv = KvRingCache::with_storage(
            cfg.depth.num_layers,
            cfg.depth.context,
            cfg.depth.d_model,
            self.kv_storage,
        );
        let mut audio_tokens = Vec::with_capacity(cb);
        let mut depth_logits_norms = Vec::with_capacity(cb);
        let mut depth_argmaxes = Vec::with_capacity(cb);
        let mut prev_token = text_token;
        for slice in 0..cb {
            let logits = depformer_slice_forward(
                &self.weights,
                &cfg,
                slice,
                &hidden,
                prev_token,
                &mut depth_kv,
            )?;
            depth_logits_norms.push(norm(&logits));
            depth_argmaxes.push(argmax(&logits));
            let tok = sample(&logits, self.audio_sampling, &mut self.rng);
            audio_tokens.push(tok);
            prev_token = if step < cfg.acoustic_delay_frames && slice >= 1 {
                cfg.audio_pad()
            } else {
                tok
            };
        }

        // 5. Timeline write-back + emittable frame.
        let aligned_audio_tokens = self.aligner.finish_step(&audio_tokens);
        self.prev_text_token = text_token;
        self.position += 1;

        Ok(ModelStepOut {
            step,
            position,
            input_codes,
            input_text_token,
            text_token,
            audio_tokens,
            aligned_audio_tokens,
            diagnostics: StepDiagnostics {
                embed_norm,
                temporal_norm,
                hidden_norm: norm(&hidden),
                text_logits_norm: norm(&text_logits),
                text_argmax,
                depth_logits_norms,
                depth_argmaxes,
            },
        })
    }

    /// One forced prefix frame (style conditioning): embed exactly
    /// `text_token` + `own_tokens` + `user_tokens` (the 17-stream
    /// sum, no delay aligner) and run the temporal transformer so
    /// the frame's K/V lands in the ring (pinned slots for the
    /// initial prefix, live slots for a switch injection). No text
    /// or audio sampling, no depformer (its KV is per-frame and
    /// stateless across frames), no aligner advance. The caller
    /// delay-shifts initial-prefill frames (semantic s-1, acoustic
    /// s-3) and then primes the aligner from the prefix tail
    /// (`prime_after_prefix`), so dialogue continues the training
    /// delay pattern instead of restarting from audio pads at a
    /// nonzero position (which collapsed styled sessions to
    /// silence). The next dialogue step embeds the text pad.
    ///
    /// Note the CUDA forward's forced frames run the full frame
    /// (depformer + sampling, output discarded) because its launch
    /// plan/graph is whole-frame; the temporal KV written is the
    /// same, but RNG consumption differs between backends when a
    /// style prefix is used.
    pub fn step_forced(
        &mut self,
        text_token: u32,
        own_tokens: &[u32],
        user_tokens: &[u32],
    ) -> Result<usize> {
        let cfg = self.cfg;
        let cb = cfg.audio_codebooks;
        if own_tokens.len() != cb || user_tokens.len() != cb {
            return Err(ModelError::Invalid(format!(
                "forced own/user len {}/{} != codebooks {cb}",
                own_tokens.len(),
                user_tokens.len()
            )));
        }
        if text_token as usize >= cfg.text_in_vocab {
            return Err(ModelError::Invalid(format!(
                "forced text token {text_token} >= text_in_vocab {}",
                cfg.text_in_vocab
            )));
        }
        if let Some(&t) = own_tokens
            .iter()
            .chain(user_tokens)
            .find(|&&t| t as usize >= cfg.audio_vocab)
        {
            return Err(ModelError::Invalid(format!(
                "forced audio token {t} >= audio_vocab {}",
                cfg.audio_vocab
            )));
        }
        let position = self.position;
        let mut codes = Vec::with_capacity(2 * cb);
        codes.extend_from_slice(own_tokens);
        codes.extend_from_slice(user_tokens);
        let mut x = embed_sum(&self.weights, &cfg, text_token, &codes)?;
        for layer in 0..cfg.temporal.num_layers {
            x = block_forward(
                &self.weights,
                &format!("transformer.layers.{layer}"),
                &cfg.temporal,
                &x,
                &mut self.temporal_kv,
                layer,
                position,
                true,
            )?;
        }
        self.position += 1;
        self.prev_text_token = cfg.text_pad();
        Ok(position)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn small_cfg() -> MoshiConfig {
        MoshiConfig {
            temporal: TransformerConfig {
                d_model: 64,
                num_heads: 4,
                num_layers: 2,
                dim_feedforward: 256,
                context: 16,
                rope_max_period: 10_000.0,
            },
            depth: TransformerConfig {
                d_model: 32,
                num_heads: 4,
                num_layers: 2,
                dim_feedforward: 128,
                context: 8,
                rope_max_period: 10_000.0,
            },
            audio_codebooks: 8,
            audio_vocab: 2049,
            text_in_vocab: 32001,
            text_out_vocab: 32000,
            acoustic_delay_frames: 2,
        }
    }

    #[test]
    fn synthetic_small_step_deterministic() {
        let cfg = small_cfg();
        let run = || {
            let mut m = MoshiModel::new(cfg, SyntheticWeights { seed: 7 }, 42);
            m.set_sampling(SamplingParams::greedy(), SamplingParams::greedy());
            (0..4)
                .map(|_| m.step(&[2048; 8]).unwrap())
                .collect::<Vec<_>>()
        };
        let a = run();
        assert_eq!(a, run());
        assert_eq!(a[0].input_text_token, 32000);
        assert!(a[0].input_codes.iter().all(|&t| t == 2048));
        assert!(a[0].aligned_audio_tokens.is_none());
        assert!(a[1].aligned_audio_tokens.is_none());
        assert!(a[2].aligned_audio_tokens.is_some());
        assert!(a.iter().all(|o| o.diagnostics.embed_norm.is_finite()
            && o.diagnostics.temporal_norm.is_finite()
            && o.audio_tokens.iter().all(|&t| t < 2048)));
    }

    /// Full Moshika shape (32L d4096 + 8x6L d1024, real vocabs) on
    /// structured synthetic weights: finite, deterministic, and the
    /// KV cache stays lazy (2 frames << 3.15 GB full ring).
    #[test]
    fn synthetic_full_shape_step() {
        let cfg = MoshiConfig::moshika();
        let run = || {
            let mut m = MoshiModel::new(cfg, SyntheticWeights { seed: 1 }, 299_792_458);
            m.set_sampling(SamplingParams::greedy(), SamplingParams::greedy());
            let outs: Vec<_> = (0..2).map(|_| m.step(&[2048; 8]).unwrap()).collect();
            (outs, m.kv_allocated_bytes())
        };
        let (a, kv_bytes) = run();
        let (b, _) = run();
        assert_eq!(a, b);
        for o in &a {
            assert!(o.diagnostics.embed_norm.is_finite() && o.diagnostics.embed_norm > 0.0);
            assert!(o.diagnostics.temporal_norm.is_finite());
            assert!(o.diagnostics.text_logits_norm.is_finite());
            assert!(o
                .diagnostics
                .depth_logits_norms
                .iter()
                .all(|n| n.is_finite()));
            assert!(o.text_token < 32000);
            assert!(o.audio_tokens.iter().all(|&t| t < 2048));
        }
        // 2 frames x 32 layers x 4096 x 2 (K+V) x 4 B.
        assert_eq!(kv_bytes, 2 * 32 * 4096 * 2 * 4);
    }

    /// Dense GGUF path: a synthetic F32 GGUF built from the manifest
    /// specs for a small config steps identically to the same weights
    /// in DenseWeights (exercises header parse, embed-row slicing,
    /// norm vectors, fused-tensor splits through the GGUF source).
    #[test]
    fn gguf_source_matches_dense() {
        use crate::gguf::{write_gguf, GgufFile, GgufType, TensorData};
        let cfg = small_cfg();
        let specs = crate::manifest::tensor_specs(&cfg);
        let mut dense = DenseWeights::new();
        let mut owned: Vec<(String, Vec<u64>, Vec<u8>)> = Vec::new();
        for spec in &specs {
            let n: usize = spec.shape.iter().product();
            let is_norm = spec.name.ends_with(".alpha");
            let data: Vec<f32> = (0..n)
                .map(|i| {
                    if is_norm {
                        1.0 + 0.01 * hash_unit(3, &spec.name, b'n', i)
                    } else {
                        0.02 * hash_unit(3, &spec.name, b'w', i)
                    }
                })
                .collect();
            dense.insert(&spec.name, spec.shape.clone(), data.clone());
            let bytes: Vec<u8> = data.iter().flat_map(|v| v.to_le_bytes()).collect();
            // GGUF dims are reversed vs logical shape.
            let dims: Vec<u64> = spec.shape.iter().rev().map(|&d| d as u64).collect();
            owned.push((spec.name.clone(), dims, bytes));
        }
        let tensors: Vec<TensorData> = owned
            .iter()
            .map(|(name, dims, bytes)| TensorData {
                name,
                dims,
                ty: GgufType::F32,
                bytes,
            })
            .collect();
        let gguf_bytes = write_gguf(3, &[], &tensors).unwrap();
        let run_dense = || {
            let mut m = MoshiModel::new(cfg, dense.clone(), 9);
            m.set_sampling(SamplingParams::greedy(), SamplingParams::greedy());
            (0..3)
                .map(|_| m.step(&[100; 8]).unwrap())
                .collect::<Vec<_>>()
        };
        let mut m = MoshiModel::new(
            cfg,
            GgufWeights::new(GgufFile::parse(&gguf_bytes).unwrap()),
            9,
        );
        m.set_sampling(SamplingParams::greedy(), SamplingParams::greedy());
        let via_gguf: Vec<_> = (0..3).map(|_| m.step(&[100; 8]).unwrap()).collect();
        assert_eq!(via_gguf, run_dense());
    }

    #[test]
    fn with_kv_options_caps_window_and_sets_storage() {
        let cfg = small_cfg(); // temporal: 2 layers, d 64, context 16

        // Default new(): full context+1 ring, f32.
        let m = MoshiModel::new(cfg, SyntheticWeights { seed: 1 }, 1);
        assert_eq!(m.kv_window(), 17);
        assert_eq!(m.kv_storage(), KvStorage::F32);
        assert_eq!(m.kv_storage_bytes(), 2 * 17 * 64 * 2 * 4);

        // A window above the ring is capped to it, never grows it
        // (stock analogue: Some(22_500) still retains 3001 slots).
        let m = MoshiModel::with_kv_options(
            cfg,
            SyntheticWeights { seed: 1 },
            1,
            Some(22_500),
            KvStorage::F16,
        );
        assert_eq!(m.kv_window(), 17);
        assert_eq!(m.kv_storage_bytes(), 2 * 17 * 64 * 2 * 2);

        // A window below the ring caps it; Q8 bytes are payload
        // (2 x 4 x 64 x 2 x 1 B) plus scales (2 x 4 x 2 x 4 B).
        let mut m = MoshiModel::with_kv_options(
            cfg,
            SyntheticWeights { seed: 1 },
            1,
            Some(4),
            KvStorage::Q8,
        );
        assert_eq!(m.kv_window(), 4);
        assert_eq!(m.kv_storage(), KvStorage::Q8);
        assert_eq!(m.kv_storage_bytes(), 1024 + 64);

        // Stepping past the capped window wraps and stays finite;
        // CPU allocation stops at the 4-slot ring.
        m.set_sampling(SamplingParams::greedy(), SamplingParams::greedy());
        for _ in 0..10 {
            let out = m.step(&[2048; 8]).unwrap();
            assert!(out.diagnostics.temporal_norm.is_finite());
            assert!(out.audio_tokens.iter().all(|&t| t < 2048));
        }
        assert_eq!(m.kv_allocated_bytes(), 2 * 4 * 64 * 2 * 4);
    }

    #[test]
    #[should_panic(expected = "KV window must be at least 1 slot")]
    fn with_kv_options_rejects_zero_window() {
        let _ = MoshiModel::with_kv_options(
            small_cfg(),
            SyntheticWeights { seed: 1 },
            1,
            Some(0),
            KvStorage::F32,
        );
    }

    #[test]
    fn step_rejects_bad_user_tokens() {
        let mut m = MoshiModel::new(small_cfg(), SyntheticWeights { seed: 1 }, 1);
        assert!(m.step(&[0; 4]).is_err());
        assert!(m.step(&[2049; 8]).is_err());
    }

    #[test]
    fn forced_prefix_shifts_position_not_dialogue_step() {
        let cfg = small_cfg();
        let mut m = MoshiModel::new(cfg, SyntheticWeights { seed: 7 }, 42);
        m.set_sampling(SamplingParams::greedy(), SamplingParams::greedy());
        m.set_pinned_prefix(4);
        for i in 0..4 {
            let pos = m.step_forced(100 + i, &[2048; 8], &[7; 8]).unwrap();
            assert_eq!(pos, i as usize);
        }
        assert_eq!(m.position(), 4);
        assert_eq!(m.step_idx(), 0);
        assert_eq!(m.pinned_prefix(), 4);
        // First dialogue step: position 4, dialogue step 0, input
        // text is the pad (not start, not a sampled prefix token),
        // delay line behaves as a fresh session.
        let out = m.step(&[2048; 8]).unwrap();
        assert_eq!((out.step, out.position), (0, 4));
        assert_eq!(out.input_text_token, cfg.text_pad());
        assert!(out.aligned_audio_tokens.is_none());
        let out = m.step(&[2048; 8]).unwrap();
        assert_eq!((out.step, out.position), (1, 5));
        // Switch: inject 4 forced frames, repin, dialogue continues.
        for i in 0..4 {
            m.step_forced(200 + i, &[2048; 8], &[9; 8]).unwrap();
        }
        m.repin_prefix();
        let out = m.step(&[2048; 8]).unwrap();
        assert_eq!((out.step, out.position), (2, 10));
        assert_eq!(out.input_text_token, cfg.text_pad());
        // Reset drops pinning and positions.
        m.reset(42);
        assert_eq!(m.pinned_prefix(), 0);
        assert_eq!(m.position(), 0);
        let out = m.step(&[2048; 8]).unwrap();
        assert_eq!((out.step, out.position), (0, 0));
        assert_eq!(out.input_text_token, cfg.text_start());
    }

    #[test]
    fn step_forced_rejects_bad_tokens() {
        let cfg = small_cfg();
        let mut m = MoshiModel::new(cfg, SyntheticWeights { seed: 7 }, 42);
        assert!(m.step_forced(32001, &[2048; 8], &[0; 8]).is_err());
        assert!(m.step_forced(0, &[2049; 8], &[0; 8]).is_err());
        assert!(m.step_forced(0, &[0; 4], &[0; 8]).is_err());
        assert_eq!(m.position(), 0);
    }
}
