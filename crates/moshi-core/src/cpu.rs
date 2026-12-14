//! CPU reference transformer ops: the ground truth GPU/WGSL/CUDA
//! kernels are checked against. Plain f32, single position (decode),
//! pre-norm blocks with RoPE and SiLU-gated FFN — the Moshi block shape
//! (norm_first, RMSNorm, no biases, SiLU gating upstream).
//!
//! Matrices are row-major `[out, in]`.

use crate::config::TransformerConfig;
use crate::kv::KvRingCache;

/// RMSNorm epsilon for every Moshi norm (temporal, depth, out_norm).
/// Upstream: `RmsNorm::new(d_model, 1e-8, vb)` in
/// rust/moshi-core/src/transformer.rs:643 (`Norm::new_shortcut`).
/// Resolved in v0.3 track 2; see docs/PARITY.md.
pub const RMS_EPS: f32 = 1e-8;

/// RMSNorm: `x / sqrt(mean(x^2) + eps) * weight`.
pub fn rms_norm(x: &[f32], weight: &[f32], eps: f32) -> Vec<f32> {
    debug_assert_eq!(x.len(), weight.len());
    let mean_sq = x.iter().map(|v| v * v).sum::<f32>() / x.len().max(1) as f32;
    let inv = 1.0 / (mean_sq + eps).sqrt();
    x.iter().zip(weight).map(|(v, w)| v * inv * w).collect()
}

/// SiLU / swish: `x * sigmoid(x)`.
pub fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

/// Matrix-vector product `y = W x`, `w` row-major `[rows, cols]`.
pub fn matvec(w: &[f32], rows: usize, cols: usize, x: &[f32]) -> Vec<f32> {
    debug_assert_eq!(w.len(), rows * cols);
    debug_assert_eq!(x.len(), cols);
    (0..rows)
        .map(|r| {
            w[r * cols..(r + 1) * cols]
                .iter()
                .zip(x)
                .map(|(a, b)| a * b)
                .sum()
        })
        .collect()
}

/// Apply RoPE in place to a `num_heads * head_dim` vector at `position`.
/// Pairs are adjacent `(2i, 2i+1)` within each head (interleaved, not
/// half-split); angle for pair `i` is `position / max_period^(2i/head_dim)`
/// with `max_period = 10000` temporal. Upstream: `rope_i` (interleaved)
/// rust/moshi-core/src/transformer.rs:357, inv_freq step_by(2) at :370,
/// `max_period: 10000` lm.rs:93; PyTorch `apply_rope(interleave=True)`
/// moshi/moshi/modules/rope.py:58-63, freqs :45-46. See docs/PARITY.md.
pub fn rope_apply(x: &mut [f32], position: usize, num_heads: usize, max_period: f32) {
    let head_dim = x.len() / num_heads.max(1);
    for head in 0..num_heads {
        let base = head * head_dim;
        for i in 0..head_dim / 2 {
            let freq = 1.0 / max_period.powf(2.0 * i as f32 / head_dim as f32);
            let (sin, cos) = (position as f32 * freq).sin_cos();
            let a = x[base + 2 * i];
            let b = x[base + 2 * i + 1];
            x[base + 2 * i] = a * cos - b * sin;
            x[base + 2 * i + 1] = a * sin + b * cos;
        }
    }
}

/// Single-query attention over a layer's KV ring (oldest to newest).
/// `q` must already have RoPE applied; keys were roped before pushing.
/// Scale is `1/sqrt(head_dim)`. Empty cache yields zeros.
pub fn attention_decode(
    q: &[f32],
    cache: &KvRingCache,
    layer: usize,
    num_heads: usize,
) -> Vec<f32> {
    let head_dim = q.len() / num_heads.max(1);
    let entries = cache.iter(layer);
    let mut out = vec![0.0f32; q.len()];
    if entries.is_empty() {
        return out;
    }
    let scale = 1.0 / (head_dim as f32).sqrt();
    for head in 0..num_heads {
        let lo = head * head_dim;
        let hi = lo + head_dim;
        let scores: Vec<f32> = entries
            .iter()
            .map(|(_, k, _)| {
                q[lo..hi]
                    .iter()
                    .zip(&k[lo..hi])
                    .map(|(a, b)| a * b)
                    .sum::<f32>()
                    * scale
            })
            .collect();
        let weights = crate::sampling::softmax(&scores);
        for (w, (_, _, v)) in weights.iter().zip(&entries) {
            for d in 0..head_dim {
                out[lo + d] += w * v[lo + d];
            }
        }
    }
    out
}

/// Weights of one pre-norm transformer block (no biases).
#[derive(Debug, Clone)]
pub struct BlockWeights {
    pub attn_norm: Vec<f32>, // [d]
    pub wq: Vec<f32>,        // [d, d]
    pub wk: Vec<f32>,        // [d, d]
    pub wv: Vec<f32>,        // [d, d]
    pub wo: Vec<f32>,        // [d, d]
    pub ffn_norm: Vec<f32>,  // [d]
    pub w_gate: Vec<f32>,    // [ff, d]
    pub w_up: Vec<f32>,      // [ff, d]
    pub w_down: Vec<f32>,    // [d, ff]
}

/// Decode one position through one block, pushing its K/V into
/// `cache` at `layer`. `position` is the absolute position (for RoPE);
/// it should match the cache's next position for that layer.
/// `use_rope` is true for the temporal stack, false for the depth
/// stack (upstream depformer has no positional embedding).
pub fn transformer_block_forward(
    x: &[f32],
    w: &BlockWeights,
    cfg: &TransformerConfig,
    cache: &mut KvRingCache,
    layer: usize,
    position: usize,
    use_rope: bool,
) -> Vec<f32> {
    let d = cfg.d_model;
    // Gated hidden width comes from the weights, not
    // cfg.dim_feedforward: for real checkpoints hidden is
    // gated_hidden() (11264 temporal), not dim_feedforward (16384).
    let ff = w.w_gate.len() / d.max(1);
    debug_assert_eq!(x.len(), d);
    debug_assert_eq!(w.w_up.len(), ff * d);
    debug_assert_eq!(w.w_down.len(), d * ff);

    // Attention sub-block (pre-norm).
    let h = rms_norm(x, &w.attn_norm, RMS_EPS);
    let mut q = matvec(&w.wq, d, d, &h);
    let mut k = matvec(&w.wk, d, d, &h);
    let v = matvec(&w.wv, d, d, &h);
    if use_rope {
        rope_apply(&mut q, position, cfg.num_heads, cfg.rope_max_period);
        rope_apply(&mut k, position, cfg.num_heads, cfg.rope_max_period);
    }
    cache.push(layer, &k, &v);
    let attn = attention_decode(&q, cache, layer, cfg.num_heads);
    let attn = matvec(&w.wo, d, d, &attn);
    let mut x: Vec<f32> = x.iter().zip(&attn).map(|(a, b)| a + b).collect();

    // SiLU-gated FFN sub-block (pre-norm): down(silu(gate) * up).
    let h = rms_norm(&x, &w.ffn_norm, RMS_EPS);
    let gate = matvec(&w.w_gate, ff, d, &h);
    let up = matvec(&w.w_up, ff, d, &h);
    let hidden: Vec<f32> = gate.iter().zip(&up).map(|(g, u)| silu(*g) * u).collect();
    let ffn = matvec(&w.w_down, d, ff, &hidden);
    for (a, b) in x.iter_mut().zip(&ffn) {
        *a += b;
    }
    x
}

#[cfg(test)]
mod tests {
    use super::*;

    fn approx(a: &[f32], b: &[f32], tol: f32) {
        assert_eq!(a.len(), b.len());
        for (x, y) in a.iter().zip(b) {
            assert!((x - y).abs() < tol, "{x} vs {y}");
        }
    }

    #[test]
    fn rms_norm_hand_computed() {
        // mean_sq = (9+16)/2 = 12.5; inv = 1/sqrt(12.5) ≈ 0.282843
        let out = rms_norm(&[3.0, 4.0], &[1.0, 1.0], 0.0);
        approx(&out, &[0.848_528, 1.131_371], 1e-6);
        // Weight scales elementwise.
        let out = rms_norm(&[3.0, 4.0], &[2.0, 0.5], 0.0);
        approx(&out, &[1.697_056, 0.565_685], 1e-6);
    }

    #[test]
    fn silu_known_values() {
        assert_eq!(silu(0.0), 0.0);
        assert!((silu(1.0) - 0.731_058_6).abs() < 1e-6);
        assert!((silu(-1.0) + 0.268_941_4).abs() < 1e-6);
    }

    #[test]
    fn matvec_hand_computed() {
        // W = [[1,2],[3,4]], x = [5,6] -> [17, 39]
        assert_eq!(
            matvec(&[1.0, 2.0, 3.0, 4.0], 2, 2, &[5.0, 6.0]),
            vec![17.0, 39.0]
        );
    }

    #[test]
    fn rope_position_zero_identity_and_rotation() {
        let mut x = vec![1.0, 0.0, 0.0, 1.0];
        rope_apply(&mut x, 0, 1, 10_000.0);
        approx(&x, &[1.0, 0.0, 0.0, 1.0], 1e-7);
        // head_dim=2: pair freq = 1, position 1 rotates by 1 radian.
        let mut x = vec![1.0, 0.0];
        rope_apply(&mut x, 1, 1, 10_000.0);
        approx(&x, &[1.0f32.cos(), 1.0f32.sin()], 1e-7);
        // RoPE preserves norm.
        let mut x = vec![0.3, -0.7, 1.2, 0.5];
        let before: f32 = x.iter().map(|v| v * v).sum();
        rope_apply(&mut x, 37, 2, 10_000.0);
        let after: f32 = x.iter().map(|v| v * v).sum();
        assert!((before - after).abs() < 1e-5);
    }

    #[test]
    fn attention_single_entry_returns_v() {
        let mut kv = KvRingCache::new(1, 4, 2);
        kv.push(0, &[5.0, -3.0], &[0.25, 0.75]);
        let out = attention_decode(&[1.0, 2.0], &kv, 0, 1);
        approx(&out, &[0.25, 0.75], 1e-7);
        // Empty cache -> zeros.
        let kv = KvRingCache::new(1, 4, 2);
        assert_eq!(attention_decode(&[1.0, 2.0], &kv, 0, 1), vec![0.0, 0.0]);
    }

    #[test]
    fn attention_two_entries_hand_computed() {
        // head_dim=1, scale=1. q=[1]; k=[0],[ln2] -> scores [0, ln2]
        // weights [1/3, 2/3]; v=[3],[6] -> 1 + 4 = 5.
        let mut kv = KvRingCache::new(1, 4, 1);
        kv.push(0, &[0.0], &[3.0]);
        kv.push(0, &[2.0f32.ln()], &[6.0]);
        let out = attention_decode(&[1.0], &kv, 0, 1);
        approx(&out, &[5.0], 1e-6);
    }

    fn zero_block(d: usize, ff: usize) -> BlockWeights {
        BlockWeights {
            attn_norm: vec![1.0; d],
            wq: vec![0.0; d * d],
            wk: vec![0.0; d * d],
            wv: vec![0.0; d * d],
            wo: vec![0.0; d * d],
            ffn_norm: vec![1.0; d],
            w_gate: vec![0.0; ff * d],
            w_up: vec![0.0; ff * d],
            w_down: vec![0.0; d * ff],
        }
    }

    #[test]
    fn zero_weight_block_is_residual_identity() {
        let cfg = TransformerConfig {
            d_model: 4,
            num_heads: 2,
            num_layers: 1,
            dim_feedforward: 8,
            context: 4,
            rope_max_period: 10_000.0,
        };
        let w = zero_block(4, 8);
        let mut kv = KvRingCache::new(1, 4, 4);
        let x = vec![0.5, -1.0, 2.0, 0.25];
        let out = transformer_block_forward(&x, &w, &cfg, &mut kv, 0, 0, true);
        assert_eq!(out, x);
        assert_eq!(kv.len(0), 1);
    }
}
