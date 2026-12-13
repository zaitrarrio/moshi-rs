//! Deterministic token sampling: temperature / top-k / top-p with a
//! seeded xorshift RNG (no `rand` dependency — lean wasm).
//!
//! Pattern adapted from the user's chatterbox-rs
//! (`chatterbox-core/src/sampling.rs`): xorshift64 RNG, in-place logit
//! filters, softmax + multinomial draw.

/// Deterministic xorshift64* RNG.
#[derive(Debug, Clone)]
pub struct Rng {
    state: u64,
}

impl Rng {
    pub fn new(seed: u64) -> Self {
        // xorshift state must be non-zero.
        Self { state: seed | 1 }
    }

    pub fn next_u64(&mut self) -> u64 {
        let mut x = self.state;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.state = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    /// Uniform float in [0, 1).
    pub fn next_f32(&mut self) -> f32 {
        (self.next_u64() >> 40) as f32 / (1u64 << 24) as f32
    }

    /// Uniform float in (-1, 1); used for synthetic weight init.
    pub fn next_signed(&mut self) -> f32 {
        self.next_f32() * 2.0 - 1.0
    }
}

/// Sampling parameters for one row of logits.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SamplingParams {
    /// `<= 0` means greedy (argmax, RNG untouched).
    pub temperature: f32,
    /// 0 = disabled.
    pub top_k: usize,
    /// `>= 1` = disabled.
    pub top_p: f32,
}

impl Default for SamplingParams {
    fn default() -> Self {
        Self {
            temperature: 0.8,
            top_k: 0,
            top_p: 1.0,
        }
    }
}

impl SamplingParams {
    pub fn greedy() -> Self {
        Self {
            temperature: 0.0,
            top_k: 0,
            top_p: 1.0,
        }
    }
}

/// Index of the maximum logit (first max wins ties).
pub fn argmax(logits: &[f32]) -> u32 {
    // Strict `>` keeps the first maximum on ties, matching the WGSL
    // argmax kernel (lowest index wins). `Iterator::max_by` would
    // return the last maximum instead.
    let mut best = 0usize;
    for (i, &v) in logits.iter().enumerate().skip(1) {
        if v > logits[best] {
            best = i;
        }
    }
    best as u32
}

/// Numerically stable softmax.
pub fn softmax(logits: &[f32]) -> Vec<f32> {
    let max = logits.iter().fold(f32::NEG_INFINITY, |a, &b| a.max(b));
    if !max.is_finite() {
        return vec![0.0; logits.len()];
    }
    let mut out: Vec<f32> = logits.iter().map(|x| (x - max).exp()).collect();
    let sum: f32 = out.iter().sum();
    if sum > 0.0 {
        for p in out.iter_mut() {
            *p /= sum;
        }
    }
    out
}

/// Keep only the top-k logits (others become -inf).
pub fn apply_top_k(logits: &mut [f32], top_k: usize) {
    if top_k == 0 || top_k >= logits.len() {
        return;
    }
    let mut idx: Vec<usize> = (0..logits.len()).collect();
    idx.sort_by(|&a, &b| {
        logits[b]
            .partial_cmp(&logits[a])
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    let mut keep = vec![false; logits.len()];
    for &i in &idx[..top_k] {
        keep[i] = true;
    }
    for (i, l) in logits.iter_mut().enumerate() {
        if !keep[i] {
            *l = f32::NEG_INFINITY;
        }
    }
}

/// Keep the smallest set of top tokens whose cumulative probability
/// (after temperature, which the caller applies first) is >= top_p.
pub fn apply_top_p(logits: &mut [f32], top_p: f32) {
    if top_p >= 1.0 || logits.is_empty() {
        return;
    }
    let probs = softmax(logits);
    let mut idx: Vec<usize> = (0..logits.len()).collect();
    idx.sort_by(|&a, &b| {
        logits[b]
            .partial_cmp(&logits[a])
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    let mut keep = vec![false; logits.len()];
    let mut cum = 0.0f32;
    for &i in &idx {
        cum += probs[i];
        keep[i] = true;
        if cum >= top_p {
            break;
        }
    }
    for (i, l) in logits.iter_mut().enumerate() {
        if !keep[i] {
            *l = f32::NEG_INFINITY;
        }
    }
}

/// Sample one token: temperature -> top-k -> top-p -> multinomial.
/// Deterministic given the RNG state. Empty/degenerate logits yield 0.
pub fn sample(logits: &[f32], params: SamplingParams, rng: &mut Rng) -> u32 {
    if logits.is_empty() {
        return 0;
    }
    if params.temperature <= 0.0 {
        return argmax(logits);
    }
    let mut l: Vec<f32> = logits.iter().map(|x| x / params.temperature).collect();
    apply_top_k(&mut l, params.top_k);
    apply_top_p(&mut l, params.top_p);
    let probs = softmax(&l);
    let sum: f32 = probs.iter().sum();
    if sum <= 0.0 || !sum.is_finite() {
        return argmax(logits);
    }
    let mut u = rng.next_f32() * sum;
    for (i, p) in probs.iter().enumerate() {
        u -= p;
        if u <= 0.0 {
            return i as u32;
        }
    }
    (probs.len() - 1) as u32
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rng_deterministic_and_in_range() {
        let mut a = Rng::new(42);
        let mut b = Rng::new(42);
        for _ in 0..100 {
            let (x, y) = (a.next_f32(), b.next_f32());
            assert_eq!(x, y);
            assert!((0.0..1.0).contains(&x));
        }
        assert_ne!(Rng::new(1).next_u64(), Rng::new(2).next_u64());
    }

    #[test]
    fn greedy_is_argmax_and_rng_untouched() {
        let logits = [0.1, 5.0, 0.2];
        let mut rng = Rng::new(7);
        assert_eq!(sample(&logits, SamplingParams::greedy(), &mut rng), 1);
        assert_eq!(rng.next_u64(), Rng::new(7).next_u64());
    }

    #[test]
    fn top_k_and_top_p_filter() {
        let mut l = vec![3.0, 2.0, 1.0, 0.0];
        apply_top_k(&mut l, 2);
        assert!(l[0].is_finite() && l[1].is_finite());
        assert_eq!(l[2], f32::NEG_INFINITY);
        // probs ~ [0.7, 0.2, 0.1]; top_p 0.75 keeps first two.
        let mut l = vec![1.0, -0.25, -0.95];
        apply_top_p(&mut l, 0.75);
        assert!(l[0].is_finite() && l[1].is_finite());
        assert_eq!(l[2], f32::NEG_INFINITY);
    }

    #[test]
    fn sample_respects_top_k_1_and_is_deterministic() {
        let logits = [0.0, 1.0, 0.5];
        let params = SamplingParams {
            temperature: 1.0,
            top_k: 1,
            top_p: 1.0,
        };
        for seed in 0..20 {
            assert_eq!(sample(&logits, params, &mut Rng::new(seed)), 1);
        }
        let params = SamplingParams::default();
        let a = sample(&logits, params, &mut Rng::new(99));
        let b = sample(&logits, params, &mut Rng::new(99));
        assert_eq!(a, b);
        // Very low temperature concentrates on the argmax.
        let cold = SamplingParams {
            temperature: 0.01,
            ..Default::default()
        };
        for seed in 0..20 {
            assert_eq!(sample(&logits, cold, &mut Rng::new(seed)), 1);
        }
    }

    #[test]
    fn softmax_sums_to_one() {
        let p = softmax(&[1.0, 2.0, 3.0, -10.0]);
        assert!((p.iter().sum::<f32>() - 1.0).abs() < 1e-6);
        assert!(p[2] > p[1] && p[1] > p[0]);
    }
}
