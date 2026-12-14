//! GPU sampling configuration + exact CPU mirror of the WGSL
//! `sample` kernel (`shaders::SAMPLE_WGSL`).
//!
//! Design choice (v0.3): sampling stays **fully on GPU** in one
//! workgroup dispatch per token, replacing the greedy `argmax`
//! dispatch 1-for-1. The alternative — GPU top-k candidates + CPU
//! draw — would insert a host sync between every depth slice (8
//! syncs/frame) and break the one-submit frame chain that the whole
//! forward is built around; the candidate readback is tiny but the
//! pipeline stall is not. The single-workgroup selection kernel
//! costs O(top_k * vocab / 256) scratch scans: trivial for depth
//! (vocab 2048), and for text (32k) bounded by the 256-candidate
//! cap. Greedy (temperature <= 0) short-circuits to argmax cost.
//!
//! Semantics, identical in WGSL and in [`sample_mirror`]:
//! 1. `temperature <= 0` or effective top-k == 1: greedy argmax,
//!    lowest index on ties, RNG state untouched.
//! 2. Else scaled logits `logit / temperature`, select top
//!    `k = min(top_k or 256, n, 256)` (repeated argmax, lowest
//!    index on ties), softmax renormalized over the selected set,
//!    keep the smallest prefix with cumulative probability >=
//!    `top_p` (`>= 1` keeps all k), draw `u ~ [0, cum)` from
//!    splitmix32 and walk the prefix.
//!
//! Deviations from moshi-core `sampling::sample` (documented, not
//! hidden): the candidate cap of 256 truncates pure-temperature /
//! top-p sampling over large vocabs to the top 256 logits, and the
//! RNG is splitmix32 (u32 state, WGSL-friendly) rather than
//! xorshift64*. Top-k <= 256 with any temperature/top-p is exact
//! under these semantics. Float summation order differs between the
//! GPU tree reduction / thread-0 walk and this mirror, so a draw
//! landing exactly on a prefix boundary could pick a neighbouring
//! token on GPU vs CPU; the distribution is the same.

use moshi_core::sampling::SamplingParams;

/// Maximum candidates the GPU sampler selects (workgroup arrays).
pub const MAX_SAMPLE_CANDIDATES: usize = 256;

/// Sampling parameters for one frame: text and depth (audio) tokens
/// usually want different temperature/top-k, and one seed drives the
/// whole frame sequence (state advances once per non-greedy token:
/// text first, then depth slices in order).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FrameSampling {
    pub text: SamplingParams,
    pub depth: SamplingParams,
    /// Initial splitmix32 state. `GpuForward::reset` reseeds to
    /// this; the CPU mirror takes the state explicitly.
    pub seed: u32,
}

impl Default for FrameSampling {
    /// Greedy everywhere (v0.2 behaviour), seed 0.
    fn default() -> Self {
        Self {
            text: SamplingParams::greedy(),
            depth: SamplingParams::greedy(),
            seed: 0,
        }
    }
}

impl FrameSampling {
    pub fn validate(&self) -> Result<(), String> {
        for (name, p) in [("text", &self.text), ("depth", &self.depth)] {
            if !p.temperature.is_finite() || p.temperature < 0.0 {
                return Err(format!(
                    "{name} temperature {} must be finite >= 0",
                    p.temperature
                ));
            }
            if p.top_k > MAX_SAMPLE_CANDIDATES {
                return Err(format!(
                    "{name} top_k {} exceeds GPU sampler cap {MAX_SAMPLE_CANDIDATES}",
                    p.top_k
                ));
            }
            if !p.top_p.is_finite() || p.top_p <= 0.0 {
                return Err(format!("{name} top_p {} must be finite > 0", p.top_p));
            }
        }
        Ok(())
    }

    pub fn is_greedy(&self) -> bool {
        self.text.temperature <= 0.0 && self.depth.temperature <= 0.0
    }
}

/// Effective candidate count the kernel selects for `n` logits:
/// 1 when greedy, else `top_k` (or the 256 cap when disabled),
/// capped at `n`. Host computes this into the uniform so the WGSL
/// loop bound is uniform.
pub fn effective_top_k(params: &SamplingParams, n: usize) -> usize {
    if params.temperature <= 0.0 || n == 0 {
        return 1;
    }
    let k = if params.top_k == 0 {
        MAX_SAMPLE_CANDIDATES
    } else {
        params.top_k
    };
    k.min(MAX_SAMPLE_CANDIDATES).min(n)
}

/// Advance splitmix32 state and return `u` in `[0, 1)` with 24-bit
/// granularity — bit-identical to the WGSL `rng_next_u` plus the
/// state increment the kernel performs before calling it.
pub fn rng_next_u(state: &mut u32) -> f32 {
    *state = state.wrapping_add(0x9e37_79b9);
    let mut z = *state;
    z = (z ^ (z >> 16)).wrapping_mul(0x21f0_aaad);
    z = (z ^ (z >> 15)).wrapping_mul(0x735a_2d97);
    z ^= z >> 15;
    (z >> 8) as f32 / 16_777_216.0
}

/// CPU mirror of the WGSL `sample` kernel. `state` is the splitmix32
/// state (advanced only on a non-greedy draw, exactly like the GPU
/// storage buffer). Empty logits yield 0; degenerate (all -inf/NaN)
/// logits yield the argmax slot the kernel would pick (index 0
/// unless a finite logit exists).
#[allow(clippy::neg_cmp_op_on_partial_ord)] // negated guards also catch NaN, mirroring WGSL
pub fn sample_mirror(logits: &[f32], params: &SamplingParams, state: &mut u32) -> u32 {
    if logits.is_empty() {
        return 0;
    }
    let k = effective_top_k(params, logits.len());
    if params.temperature <= 0.0 || k <= 1 {
        // Greedy: first (lowest-index) maximum, RNG untouched.
        let mut best = 0usize;
        for (i, &v) in logits.iter().enumerate().skip(1) {
            if v > logits[best] {
                best = i;
            }
        }
        return best as u32;
    }
    // Selection: repeated argmax over a masked scratch copy, exactly
    // the kernel's algorithm (O(k*n) here; the GPU parallelizes the
    // scan across 256 threads).
    let mut scratch: Vec<f32> = logits.iter().map(|x| x / params.temperature).collect();
    let mut sel_idx: Vec<usize> = Vec::with_capacity(k);
    let mut sel_logit: Vec<f32> = Vec::with_capacity(k);
    for _ in 0..k {
        let mut best = 0usize;
        for (i, &v) in scratch.iter().enumerate().skip(1) {
            if v > scratch[best] {
                best = i;
            }
        }
        sel_idx.push(best);
        sel_logit.push(scratch[best]);
        scratch[best] = -1.0e30;
    }
    let max_logit = sel_logit[0];
    if !(max_logit > -1.0e29) {
        return sel_idx[0] as u32;
    }
    let sum_exp: f32 = sel_logit.iter().map(|x| (x - max_logit).exp()).sum();
    if !(sum_exp > 0.0) {
        return sel_idx[0] as u32;
    }
    let mut cum = 0.0f32;
    let mut count = k;
    for (i, &l) in sel_logit.iter().enumerate() {
        cum += (l - max_logit).exp() / sum_exp;
        if cum >= params.top_p {
            count = i + 1;
            break;
        }
    }
    let mut u = rng_next_u(state) * cum;
    for i in 0..count {
        u -= (sel_logit[i] - max_logit).exp() / sum_exp;
        if u <= 0.0 {
            return sel_idx[i] as u32;
        }
    }
    sel_idx[count - 1] as u32
}

#[cfg(test)]
mod tests {
    use super::*;

    fn params(temperature: f32, top_k: usize, top_p: f32) -> SamplingParams {
        SamplingParams {
            temperature,
            top_k,
            top_p,
        }
    }

    #[test]
    fn greedy_and_topk1_are_argmax_rng_untouched() {
        let logits = [0.1, 5.0, 5.0, 0.2];
        let mut state = 12345u32;
        // Lowest index wins ties, matching WGSL argmax/sample.
        assert_eq!(sample_mirror(&logits, &params(0.0, 0, 1.0), &mut state), 1);
        assert_eq!(state, 12345);
        assert_eq!(sample_mirror(&logits, &params(0.8, 1, 1.0), &mut state), 1);
        assert_eq!(state, 12345);
        assert_eq!(effective_top_k(&params(0.0, 0, 1.0), 32000), 1);
        assert_eq!(effective_top_k(&params(0.8, 0, 1.0), 32000), 256);
        assert_eq!(effective_top_k(&params(0.8, 40, 1.0), 32000), 40);
        assert_eq!(effective_top_k(&params(0.8, 40, 1.0), 10), 10);
    }

    #[test]
    fn seeded_determinism_and_state_advance() {
        let logits: Vec<f32> = (0..2048).map(|i| ((i * 37 % 101) as f32) / 25.0).collect();
        let p = params(0.8, 40, 0.95);
        let run = |seed: u32| {
            let mut state = seed;
            let toks: Vec<u32> = (0..32)
                .map(|_| sample_mirror(&logits, &p, &mut state))
                .collect();
            (toks, state)
        };
        let (a, sa) = run(42);
        let (b, sb) = run(42);
        assert_eq!(a, b);
        assert_eq!(sa, sb);
        // State advanced exactly 32 increments.
        assert_eq!(sa, 42u32.wrapping_add(32u32.wrapping_mul(0x9e37_79b9)));
        let (c, _) = run(43);
        assert_ne!(a, c);
        // Every draw inside the top-40 support.
        let mut sorted: Vec<usize> = (0..logits.len()).collect();
        sorted.sort_by(|&x, &y| logits[y].partial_cmp(&logits[x]).unwrap());
        let support: std::collections::HashSet<usize> = sorted[..40].iter().copied().collect();
        assert!(a.iter().all(|t| support.contains(&(*t as usize))));
    }

    #[test]
    fn top_p_restricts_support() {
        // probs at temp 1: ~[0.70, 0.20, 0.10]; top_p 0.75 keeps 2.
        let logits = [1.0, -0.25, -0.95];
        let p = params(1.0, 0, 0.75);
        let mut state = 7u32;
        let mut seen = [0usize; 3];
        for _ in 0..2000 {
            seen[sample_mirror(&logits, &p, &mut state) as usize] += 1;
        }
        assert_eq!(seen[2], 0, "top-p excluded token drawn");
        assert!(seen[0] > seen[1] && seen[1] > 0);
    }

    #[test]
    fn distribution_matches_softmax() {
        // Uniform over 4: each ~25% of 8000 draws (sigma ~43).
        let logits = [0.0; 4];
        let p = params(1.0, 0, 1.0);
        let mut state = 99u32;
        let mut seen = [0usize; 4];
        for _ in 0..8000 {
            seen[sample_mirror(&logits, &p, &mut state) as usize] += 1;
        }
        for (i, &c) in seen.iter().enumerate() {
            assert!(
                (c as i64 - 2000).abs() < 220,
                "token {i} count {c} (expect ~2000)"
            );
        }
        // [ln 3, 0] at temp 1: p0 = 0.75.
        let logits = [3.0f32.ln(), 0.0];
        let mut state = 5u32;
        let mut c0 = 0usize;
        for _ in 0..8000 {
            if sample_mirror(&logits, &p, &mut state) == 0 {
                c0 += 1;
            }
        }
        assert!((c0 as i64 - 6000).abs() < 260, "c0 {c0} (expect ~6000)");
        // Temperature sharpening: temp 0.5 on [1, 0] -> p0 = e^2/(e^2+1) = 0.881.
        let logits = [1.0, 0.0];
        let p = params(0.5, 0, 1.0);
        let mut state = 11u32;
        let mut c0 = 0usize;
        for _ in 0..8000 {
            if sample_mirror(&logits, &p, &mut state) == 0 {
                c0 += 1;
            }
        }
        assert!((c0 as i64 - 7048).abs() < 260, "c0 {c0} (expect ~7048)");
    }

    #[test]
    fn rng_u_in_range_and_validation() {
        let mut state = 0u32;
        for _ in 0..1000 {
            let u = rng_next_u(&mut state);
            assert!((0.0..1.0).contains(&u));
        }
        assert!(FrameSampling::default().validate().is_ok());
        assert!(FrameSampling::default().is_greedy());
        let bad = FrameSampling {
            text: params(0.8, 257, 1.0),
            ..Default::default()
        };
        assert!(bad.validate().unwrap_err().contains("cap"));
        let bad = FrameSampling {
            depth: params(-1.0, 0, 1.0),
            ..Default::default()
        };
        assert!(bad.validate().is_err());
    }
}
