//! Causal transformer bottleneck (encoder + decoder instances).
//!
//! Upstream v0.1 config: 8 layers, d_model 512, 8 heads (head_dim
//! 64), dim_feedforward 2048, pre-norm LayerNorm (eps 1e-5), no
//! attention/FF biases, GELU (exact erf) MLP, per-layer LayerScale,
//! interleaved RoPE (theta 10000) on Q/K, causal attention with a
//! context window of 250 previous positions (so at most 251 keys,
//! including the current one).
//!
//! Streaming state is explicit: per-layer K/V caches (position-major
//! `[pos][d_model]`) plus the absolute position counter that RoPE
//! needs. One-shot `forward` runs the same per-step code against a
//! fresh local cache and does not touch streaming state.

use crate::seq::{dot, matvec, Seq};

#[derive(Debug, Clone)]
pub struct LayerWeights {
    pub norm1_weight: Vec<f32>,
    pub norm1_bias: Vec<f32>,
    pub norm2_weight: Vec<f32>,
    pub norm2_bias: Vec<f32>,
    /// `[3*d, d]` fused QKV projection (Q rows, then K, then V).
    pub in_proj_weight: Vec<f32>,
    /// `[d, d]`
    pub out_proj_weight: Vec<f32>,
    /// `[ff, d]`
    pub linear1_weight: Vec<f32>,
    /// `[d, ff]`
    pub linear2_weight: Vec<f32>,
    pub layer_scale_1: Vec<f32>,
    pub layer_scale_2: Vec<f32>,
}

#[derive(Debug, Clone, Default)]
struct KvCache {
    /// Position-major keys, RoPE already applied.
    k: Vec<f32>,
    v: Vec<f32>,
    /// Absolute position of the first cached entry.
    start_pos: usize,
}

#[derive(Debug, Clone)]
pub struct Transformer {
    pub d_model: usize,
    pub num_heads: usize,
    pub dim_feedforward: usize,
    /// Previous positions attended to (window is `context + 1`
    /// including the current position).
    pub context: usize,
    pub layers: Vec<LayerWeights>,
    caches: Vec<KvCache>,
    pos: usize,
}

impl Transformer {
    pub fn new(
        d_model: usize,
        num_heads: usize,
        dim_feedforward: usize,
        context: usize,
        layers: Vec<LayerWeights>,
    ) -> Self {
        assert_eq!(d_model % num_heads, 0);
        assert_eq!((d_model / num_heads) % 2, 0, "RoPE needs even head_dim");
        let caches = vec![KvCache::default(); layers.len()];
        Self {
            d_model,
            num_heads,
            dim_feedforward,
            context,
            layers,
            caches,
            pos: 0,
        }
    }

    pub fn reset(&mut self) {
        for c in &mut self.caches {
            c.k.clear();
            c.v.clear();
            c.start_pos = 0;
        }
        self.pos = 0;
    }

    pub fn position(&self) -> usize {
        self.pos
    }

    /// Streaming: process every column of `input` (`[d_model, t]`),
    /// advancing KV state. Returns `[d_model, t]`.
    pub fn step(&mut self, input: &Seq) -> Seq {
        assert_eq!(input.channels, self.d_model);
        let mut out = Seq::zeros(self.d_model, input.t);
        // Take caches/pos out so the layer loop can borrow weights.
        let mut caches = std::mem::take(&mut self.caches);
        let mut pos = self.pos;
        for t in 0..input.t {
            let mut x = input.column(t);
            self.step_one(&mut x, &mut caches, pos);
            pos += 1;
            out.set_column(t, &x);
        }
        self.caches = caches;
        self.pos = pos;
        out
    }

    /// One-shot: same computation from a fresh cache; streaming
    /// state is untouched.
    pub fn forward(&self, input: &Seq) -> Seq {
        assert_eq!(input.channels, self.d_model);
        let mut caches = vec![KvCache::default(); self.layers.len()];
        let mut out = Seq::zeros(self.d_model, input.t);
        for t in 0..input.t {
            let mut x = input.column(t);
            self.step_one(&mut x, &mut caches, t);
            out.set_column(t, &x);
        }
        out
    }

    fn step_one(&self, x: &mut [f32], caches: &mut [KvCache], pos: usize) {
        let d = self.d_model;
        let head_dim = d / self.num_heads;
        let mut normed = vec![0.0; d];
        let mut qkv = vec![0.0; 3 * d];
        let mut attn = vec![0.0; d];
        let mut proj = vec![0.0; d];
        let mut hidden = vec![0.0; self.dim_feedforward];

        for (layer, cache) in self.layers.iter().zip(caches.iter_mut()) {
            // --- attention block (pre-norm) ---
            layer_norm(x, &layer.norm1_weight, &layer.norm1_bias, &mut normed);
            matvec(&layer.in_proj_weight, 3 * d, d, &normed, &mut qkv);
            let (q, rest) = qkv.split_at_mut(d);
            let (k, v) = rest.split_at_mut(d);
            apply_rope(q, self.num_heads, head_dim, pos);
            apply_rope(k, self.num_heads, head_dim, pos);
            cache.k.extend_from_slice(k);
            cache.v.extend_from_slice(v);
            // Prune to the context window: keep positions
            // `pos - context ..= pos`.
            let cached = cache.k.len() / d;
            let keep = self.context + 1;
            if cached > keep {
                let drop = cached - keep;
                cache.k.drain(..drop * d);
                cache.v.drain(..drop * d);
                cache.start_pos += drop;
            }
            let n_pos = cache.k.len() / d;
            let scale = 1.0 / (head_dim as f32).sqrt();
            let mut scores = vec![0.0f32; n_pos];
            for h in 0..self.num_heads {
                let q_h = &q[h * head_dim..(h + 1) * head_dim];
                let mut max = f32::NEG_INFINITY;
                for (p, score) in scores.iter_mut().enumerate() {
                    let k_h = &cache.k[p * d + h * head_dim..p * d + (h + 1) * head_dim];
                    let s = dot(q_h, k_h) * scale;
                    *score = s;
                    if s > max {
                        max = s;
                    }
                }
                let mut denom = 0.0;
                for s in &mut scores {
                    *s = (*s - max).exp();
                    denom += *s;
                }
                let out_h = &mut attn[h * head_dim..(h + 1) * head_dim];
                out_h.fill(0.0);
                for (p, &score) in scores.iter().enumerate() {
                    let w = score / denom;
                    let v_h = &cache.v[p * d + h * head_dim..p * d + (h + 1) * head_dim];
                    for (o, vv) in out_h.iter_mut().zip(v_h) {
                        *o += w * vv;
                    }
                }
            }
            matvec(&layer.out_proj_weight, d, d, &attn, &mut proj);
            for i in 0..d {
                x[i] += layer.layer_scale_1[i] * proj[i];
            }

            // --- MLP block (pre-norm, exact GELU) ---
            layer_norm(x, &layer.norm2_weight, &layer.norm2_bias, &mut normed);
            matvec(
                &layer.linear1_weight,
                self.dim_feedforward,
                d,
                &normed,
                &mut hidden,
            );
            for h in &mut hidden {
                *h = gelu_erf(*h);
            }
            matvec(
                &layer.linear2_weight,
                d,
                self.dim_feedforward,
                &hidden,
                &mut proj,
            );
            for i in 0..d {
                x[i] += layer.layer_scale_2[i] * proj[i];
            }
        }
    }
}

fn layer_norm(x: &[f32], weight: &[f32], bias: &[f32], out: &mut [f32]) {
    let n = x.len() as f32;
    let mean = x.iter().sum::<f32>() / n;
    let var = x.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / n;
    let inv = 1.0 / (var + 1e-5).sqrt();
    for i in 0..x.len() {
        out[i] = (x[i] - mean) * inv * weight[i] + bias[i];
    }
}

/// Interleaved RoPE: pairs `(2i, 2i+1)` within each head rotate by
/// `pos * theta^(-2i/head_dim)`, theta = 10000.
fn apply_rope(x: &mut [f32], num_heads: usize, head_dim: usize, pos: usize) {
    if pos == 0 {
        return;
    }
    for h in 0..num_heads {
        let head = &mut x[h * head_dim..(h + 1) * head_dim];
        for i in 0..head_dim / 2 {
            let freq = (10000f64).powf(-2.0 * i as f64 / head_dim as f64);
            let angle = pos as f64 * freq;
            let (sin, cos) = angle.sin_cos();
            let (a, b) = (head[2 * i] as f64, head[2 * i + 1] as f64);
            head[2 * i] = (a * cos - b * sin) as f32;
            head[2 * i + 1] = (a * sin + b * cos) as f32;
        }
    }
}

/// Exact (erf) GELU, matching PyTorch `F.gelu` default and upstream
/// Candle `gelu_erf`.
pub fn gelu_erf(x: f32) -> f32 {
    0.5 * x * (1.0 + erf(x / std::f32::consts::SQRT_2))
}

/// erf via Abramowitz & Stegun 7.1.26 (max abs error 1.5e-7).
fn erf(x: f32) -> f32 {
    let sign = if x < 0.0 { -1.0f64 } else { 1.0f64 };
    let x = x.abs() as f64;
    let t = 1.0 / (1.0 + 0.327_591_1 * x);
    let poly = t
        * (0.254_829_592
            + t * (-0.284_496_736
                + t * (1.421_413_741 + t * (-1.453_152_027 + t * 1.061_405_429))));
    (sign * (1.0 - poly * (-x * x).exp())) as f32
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gelu_known_values() {
        assert!(gelu_erf(0.0).abs() < 1e-7);
        // Reference: 0.5*1*(1+erf(1/sqrt2)) = 0.8413447...
        assert!((gelu_erf(1.0) - 0.841_344_7).abs() < 1e-6);
        assert!((gelu_erf(-1.0) - (-0.158_655_3)).abs() < 1e-6);
    }

    #[test]
    fn rope_pos0_identity_and_norm_preserving() {
        let mut x = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
        let orig = x.clone();
        apply_rope(&mut x, 2, 4, 0);
        assert_eq!(x, orig);
        apply_rope(&mut x, 2, 4, 17);
        let n0: f32 = orig.iter().map(|v| v * v).sum();
        let n1: f32 = x.iter().map(|v| v * v).sum();
        assert!((n0 - n1).abs() < 1e-4);
        assert_ne!(x, orig);
    }
}
