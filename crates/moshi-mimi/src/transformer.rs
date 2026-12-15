//! Causal transformer bottleneck (encoder + decoder instances).
//!
//! Upstream v0.1 config: 8 layers, d_model 512, 8 heads (head_dim
//! 64), dim_feedforward 2048, pre-norm LayerNorm (eps 1e-5), no
//! attention/FF biases, GELU (exact erf) MLP, per-layer LayerScale,
//! interleaved RoPE (theta 10000) on Q/K, causal attention with a
//! context window of 250 previous positions (so at most 251 keys,
//! including the current one).
//!
//! Streaming state is explicit: per-layer K/V ring caches
//! (position-major `[pos][d_model]`, oldest entry overwritten in
//! place — no per-step drain memmove) plus the absolute position
//! counter that RoPE needs. One-shot `forward` runs the same
//! per-step code against a fresh local cache and does not touch
//! streaming state. Matvecs parallelize over output rows and
//! attention over heads (see [`crate::parallel`]); every output
//! element keeps its serial accumulation order, so thread count
//! never changes bits. The RoPE sin/cos table is computed once per
//! position and shared by all layers/heads/Q/K (identical f64
//! values to computing it per use).

use crate::parallel::{parallel_for, SyncMutPtr};
use crate::seq::{dot, matvec, matvec_act, Seq, PAR_MIN_WORK};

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

/// Ring buffer of the last `cap` positions. `head` is the physical
/// slot of the oldest entry; logical position `p` lives at
/// `(head + p) % cap`.
#[derive(Debug, Clone)]
struct KvCache {
    /// Position-major keys, RoPE already applied. `cap * d` floats.
    k: Vec<f32>,
    v: Vec<f32>,
    head: usize,
    len: usize,
}

impl KvCache {
    fn new(cap: usize, d: usize) -> Self {
        Self {
            k: vec![0.0; cap * d],
            v: vec![0.0; cap * d],
            head: 0,
            len: 0,
        }
    }

    fn reset(&mut self) {
        self.head = 0;
        self.len = 0;
    }

    fn push(&mut self, cap: usize, d: usize, k: &[f32], v: &[f32]) {
        let slot = if self.len < cap {
            let s = (self.head + self.len) % cap;
            self.len += 1;
            s
        } else {
            let s = self.head;
            self.head = (self.head + 1) % cap;
            s
        };
        self.k[slot * d..(slot + 1) * d].copy_from_slice(k);
        self.v[slot * d..(slot + 1) * d].copy_from_slice(v);
    }
}

/// Reusable per-step buffers (allocated once per `step`/`forward`
/// call, not per layer or position).
struct Scratch {
    normed: Vec<f32>,
    qkv: Vec<f32>,
    attn: Vec<f32>,
    proj: Vec<f32>,
    hidden: Vec<f32>,
    /// `[num_heads, cap]` attention scores.
    scores: Vec<f32>,
    /// `(sin, cos)` per RoPE pair for the current position.
    rope: Vec<(f64, f64)>,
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
        let caches = (0..layers.len())
            .map(|_| KvCache::new(context + 1, d_model))
            .collect();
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
            c.reset();
        }
        self.pos = 0;
    }

    pub fn position(&self) -> usize {
        self.pos
    }

    fn scratch(&self) -> Scratch {
        let d = self.d_model;
        Scratch {
            normed: vec![0.0; d],
            qkv: vec![0.0; 3 * d],
            attn: vec![0.0; d],
            proj: vec![0.0; d],
            hidden: vec![0.0; self.dim_feedforward],
            scores: vec![0.0; self.num_heads * (self.context + 1)],
            rope: vec![(0.0, 1.0); d / self.num_heads / 2],
        }
    }

    /// Streaming: process every column of `input` (`[d_model, t]`),
    /// advancing KV state. Returns `[d_model, t]`.
    pub fn step(&mut self, input: &Seq) -> Seq {
        assert_eq!(input.channels, self.d_model);
        let mut out = Seq::zeros(self.d_model, input.t);
        // Take caches/pos out so the layer loop can borrow weights.
        let mut caches = std::mem::take(&mut self.caches);
        let mut pos = self.pos;
        let mut scratch = self.scratch();
        for t in 0..input.t {
            let mut x = input.column(t);
            self.step_one(&mut x, &mut caches, pos, &mut scratch);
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
        let mut caches: Vec<KvCache> = (0..self.layers.len())
            .map(|_| KvCache::new(self.context + 1, self.d_model))
            .collect();
        let mut out = Seq::zeros(self.d_model, input.t);
        let mut scratch = self.scratch();
        for t in 0..input.t {
            let mut x = input.column(t);
            self.step_one(&mut x, &mut caches, t, &mut scratch);
            out.set_column(t, &x);
        }
        out
    }

    fn step_one(&self, x: &mut [f32], caches: &mut [KvCache], pos: usize, s: &mut Scratch) {
        let d = self.d_model;
        let head_dim = d / self.num_heads;
        let cap = self.context + 1;
        rope_table(&mut s.rope, head_dim, pos);

        for (layer, cache) in self.layers.iter().zip(caches.iter_mut()) {
            // --- attention block (pre-norm) ---
            layer_norm(x, &layer.norm1_weight, &layer.norm1_bias, &mut s.normed);
            matvec(&layer.in_proj_weight, 3 * d, d, &s.normed, &mut s.qkv);
            let (q, rest) = s.qkv.split_at_mut(d);
            let (k, v) = rest.split_at_mut(d);
            if pos != 0 {
                apply_rope_table(q, self.num_heads, head_dim, &s.rope);
                apply_rope_table(k, self.num_heads, head_dim, &s.rope);
            }
            cache.push(cap, d, k, v);
            let n_pos = cache.len;
            let head0 = cache.head;
            let scale = 1.0 / (head_dim as f32).sqrt();
            let attn_ptr = SyncMutPtr::new(&mut s.attn);
            let scores_ptr = SyncMutPtr::new(&mut s.scores);
            let (cache_k, cache_v) = (&cache.k, &cache.v);
            let q_ref = &*q;
            parallel_for(
                self.num_heads,
                self.num_heads * n_pos * head_dim * 2,
                PAR_MIN_WORK / 2,
                &|_, h_lo, h_hi| {
                    for h in h_lo..h_hi {
                        let q_h = &q_ref[h * head_dim..(h + 1) * head_dim];
                        // SAFETY: heads own disjoint score/attn rows.
                        let scores = unsafe { scores_ptr.slice_mut(h * cap..h * cap + n_pos) };
                        let mut max = f32::NEG_INFINITY;
                        for (p, score) in scores.iter_mut().enumerate() {
                            let phys = (head0 + p) % cap;
                            let k_h =
                                &cache_k[phys * d + h * head_dim..phys * d + (h + 1) * head_dim];
                            let sc = dot(q_h, k_h) * scale;
                            *score = sc;
                            if sc > max {
                                max = sc;
                            }
                        }
                        let mut denom = 0.0;
                        for sc in scores.iter_mut() {
                            *sc = (*sc - max).exp();
                            denom += *sc;
                        }
                        let out_h = unsafe { attn_ptr.slice_mut(h * head_dim..(h + 1) * head_dim) };
                        out_h.fill(0.0);
                        for (p, &score) in scores.iter().enumerate() {
                            let w = score / denom;
                            let phys = (head0 + p) % cap;
                            let v_h =
                                &cache_v[phys * d + h * head_dim..phys * d + (h + 1) * head_dim];
                            for (o, vv) in out_h.iter_mut().zip(v_h) {
                                *o += w * vv;
                            }
                        }
                    }
                },
            );
            matvec(&layer.out_proj_weight, d, d, &s.attn, &mut s.proj);
            for i in 0..d {
                x[i] += layer.layer_scale_1[i] * s.proj[i];
            }

            // --- MLP block (pre-norm, exact GELU fused) ---
            layer_norm(x, &layer.norm2_weight, &layer.norm2_bias, &mut s.normed);
            matvec_act(
                &layer.linear1_weight,
                self.dim_feedforward,
                d,
                &s.normed,
                &mut s.hidden,
                gelu_erf,
            );
            matvec(
                &layer.linear2_weight,
                d,
                self.dim_feedforward,
                &s.hidden,
                &mut s.proj,
            );
            for i in 0..d {
                x[i] += layer.layer_scale_2[i] * s.proj[i];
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

/// Interleaved RoPE table for one position: pair `i` rotates by
/// `pos * theta^(-2i/head_dim)`, theta = 10000. Same f64 math as
/// computing it inside every head/layer.
fn rope_table(table: &mut [(f64, f64)], head_dim: usize, pos: usize) {
    for (i, slot) in table.iter_mut().enumerate() {
        let freq = (10000f64).powf(-2.0 * i as f64 / head_dim as f64);
        *slot = (pos as f64 * freq).sin_cos();
    }
}

fn apply_rope_table(x: &mut [f32], num_heads: usize, head_dim: usize, table: &[(f64, f64)]) {
    for h in 0..num_heads {
        let head = &mut x[h * head_dim..(h + 1) * head_dim];
        for (i, &(sin, cos)) in table.iter().enumerate() {
            let (a, b) = (head[2 * i] as f64, head[2 * i + 1] as f64);
            head[2 * i] = (a * cos - b * sin) as f32;
            head[2 * i + 1] = (a * sin + b * cos) as f32;
        }
    }
}

#[cfg(test)]
fn apply_rope(x: &mut [f32], num_heads: usize, head_dim: usize, pos: usize) {
    if pos == 0 {
        return;
    }
    let mut table = vec![(0.0, 1.0); head_dim / 2];
    rope_table(&mut table, head_dim, pos);
    apply_rope_table(x, num_heads, head_dim, &table);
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
