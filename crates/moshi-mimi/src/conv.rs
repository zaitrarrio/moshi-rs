//! Streaming causal Conv1d / ConvTranspose1d with explicit state.
//!
//! Semantics follow the upstream Kyutai Mimi configuration
//! (architecture reference: kyutai-labs/moshi, Apache-2.0; this is an
//! independent implementation, no Candle):
//!
//! - Conv1d is causal: total padding `effective_kernel - stride` goes
//!   on the left (constant-zero, or replicate-edge for the latent
//!   downsample), plus just enough right padding to land on a whole
//!   number of output frames in one-shot mode.
//! - ConvTranspose1d is causal the other way: the raw transposed
//!   output has `kernel - stride` extra samples on the right, which
//!   are trimmed in one-shot mode and carried as overlap state when
//!   streaming.
//!
//! Streaming state is explicit: a conv keeps the unconsumed input
//! tail plus a "left pad already applied" flag; a conv-transpose
//! keeps the not-yet-emitted output overlap. `step` in chunks must
//! reproduce `forward` on the concatenation exactly (up to float
//! summation order); the tests assert this.

use crate::seq::Seq;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PadMode {
    Constant,
    Replicate,
}

#[derive(Debug, Clone)]
pub struct Conv1d {
    pub in_c: usize,
    pub out_c: usize,
    pub kernel: usize,
    pub stride: usize,
    pub dilation: usize,
    pub pad_mode: PadMode,
    /// Row-major `[out_c, in_c, kernel]` (PyTorch layout), weight
    /// norm already folded by the loader when present.
    pub weight: Vec<f32>,
    pub bias: Option<Vec<f32>>,
    // Streaming state.
    prev_xs: Option<Seq>,
    left_pad_applied: bool,
}

impl Conv1d {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        in_c: usize,
        out_c: usize,
        kernel: usize,
        stride: usize,
        dilation: usize,
        pad_mode: PadMode,
        weight: Vec<f32>,
        bias: Option<Vec<f32>>,
    ) -> Self {
        assert_eq!(weight.len(), out_c * in_c * kernel);
        if let Some(b) = &bias {
            assert_eq!(b.len(), out_c);
        }
        assert!(kernel >= stride, "kernel {kernel} < stride {stride}");
        Self {
            in_c,
            out_c,
            kernel,
            stride,
            dilation,
            pad_mode,
            weight,
            bias,
            prev_xs: None,
            left_pad_applied: false,
        }
    }

    pub fn reset(&mut self) {
        self.prev_xs = None;
        self.left_pad_applied = false;
    }

    fn effective_kernel(&self) -> usize {
        (self.kernel - 1) * self.dilation + 1
    }

    fn padding_total(&self) -> usize {
        self.effective_kernel() - self.stride
    }

    /// Raw conv, no padding: `input.t` must be `(out_t-1)*stride +
    /// effective_kernel` for the emitted `out_t`.
    fn raw(&self, input: &Seq, out_t: usize) -> Seq {
        debug_assert_eq!(input.channels, self.in_c);
        let mut out = Seq::zeros(self.out_c, out_t);
        if out_t == 0 {
            return out;
        }
        // im2col + matvec when there are enough output channels to
        // amortize patch gathering: weight rows and patches are both
        // contiguous, unlike the strided direct form.
        if self.out_c >= 8 {
            let patch_dim = self.in_c * self.kernel;
            let mut patch = vec![0.0f32; patch_dim];
            let mut col = vec![0.0f32; self.out_c];
            for t in 0..out_t {
                for ic in 0..self.in_c {
                    let in_ch = input.channel(ic);
                    let base = t * self.stride;
                    for k in 0..self.kernel {
                        patch[ic * self.kernel + k] = in_ch[base + k * self.dilation];
                    }
                }
                crate::seq::matvec(&self.weight, self.out_c, patch_dim, &patch, &mut col);
                for oc in 0..self.out_c {
                    let bias = self.bias.as_ref().map_or(0.0, |b| b[oc]);
                    out.data[oc * out_t + t] = col[oc] + bias;
                }
            }
            return out;
        }
        for oc in 0..self.out_c {
            let out_ch = out.channel_mut(oc);
            if let Some(bias) = &self.bias {
                out_ch.fill(bias[oc]);
            }
            for ic in 0..self.in_c {
                let in_ch = input.channel(ic);
                let w_base = (oc * self.in_c + ic) * self.kernel;
                for k in 0..self.kernel {
                    let w = self.weight[w_base + k];
                    if w == 0.0 {
                        continue;
                    }
                    let offset = k * self.dilation;
                    if self.stride == 1 {
                        let src = &in_ch[offset..offset + out_t];
                        for (o, s) in out_ch.iter_mut().zip(src) {
                            *o += w * s;
                        }
                    } else {
                        for (t, o) in out_ch.iter_mut().enumerate() {
                            *o += w * in_ch[t * self.stride + offset];
                        }
                    }
                }
            }
        }
        out
    }

    fn pad(&self, input: &Seq, left: usize, right: usize) -> Seq {
        if left == 0 && right == 0 {
            return input.clone();
        }
        let mut out = Seq::zeros(input.channels, left + input.t + right);
        for c in 0..input.channels {
            let src = input.channel(c);
            let dst = out.channel_mut(c);
            dst[left..left + input.t].copy_from_slice(src);
            if self.pad_mode == PadMode::Replicate && input.t > 0 {
                for v in &mut dst[..left] {
                    *v = src[0];
                }
                for v in &mut dst[left + input.t..] {
                    *v = src[input.t - 1];
                }
            }
        }
        out
    }

    /// One-shot causal forward (does not touch streaming state).
    pub fn forward(&self, input: &Seq) -> Seq {
        assert_eq!(input.channels, self.in_c);
        let eff_k = self.effective_kernel();
        let padding_total = self.padding_total();
        // Frames the padded input yields, rounding up, then the
        // extra right padding needed to reach exactly that many.
        let padded_len = input.t + padding_total;
        let n_frames = if padded_len >= eff_k {
            (padded_len - eff_k).div_ceil(self.stride) + 1
        } else {
            1
        };
        let ideal_len = (n_frames - 1) * self.stride + eff_k;
        let extra = ideal_len.saturating_sub(padded_len);
        let padded = self.pad(input, padding_total, extra);
        self.raw(&padded, n_frames)
    }

    /// Streaming step: consume `input`, emit however many whole
    /// output frames are now available (possibly zero).
    pub fn step(&mut self, input: &Seq) -> Seq {
        assert_eq!(input.channels, self.in_c);
        if input.t == 0 {
            return Seq::zeros(self.out_c, 0);
        }
        let input = if self.left_pad_applied {
            input.clone()
        } else {
            self.left_pad_applied = true;
            self.pad(input, self.padding_total(), 0)
        };
        let xs = match &self.prev_xs {
            None => input,
            Some(prev) => Seq::concat_time(prev, &input),
        };
        let eff_k = self.effective_kernel();
        let num_frames = if xs.t >= eff_k {
            (xs.t - eff_k) / self.stride + 1
        } else {
            0
        };
        if num_frames == 0 {
            self.prev_xs = Some(xs);
            return Seq::zeros(self.out_c, 0);
        }
        let in_l = (num_frames - 1) * self.stride + eff_k;
        let ys = self.raw(&xs.slice_time(0, in_l), num_frames);
        let consumed = num_frames * self.stride;
        self.prev_xs = Some(xs.slice_time(consumed, xs.t - consumed));
        ys
    }
}

#[derive(Debug, Clone)]
pub struct ConvTranspose1d {
    pub in_c: usize,
    pub out_c: usize,
    pub kernel: usize,
    pub stride: usize,
    /// 1, or `in_c == out_c` for the channel-wise latent upsample
    /// (upstream's `upsample_channel_wise_bug` behaviour, which the
    /// released checkpoint was trained with).
    pub groups: usize,
    /// Row-major `[in_c, out_c / groups, kernel]` (PyTorch layout).
    pub weight: Vec<f32>,
    pub bias: Option<Vec<f32>>,
    // Streaming state: output overlap not yet emitted, bias included.
    prev_ys: Option<Seq>,
}

impl ConvTranspose1d {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        in_c: usize,
        out_c: usize,
        kernel: usize,
        stride: usize,
        groups: usize,
        weight: Vec<f32>,
        bias: Option<Vec<f32>>,
    ) -> Self {
        assert_eq!(weight.len(), in_c * (out_c / groups) * kernel);
        assert!(groups == 1 || (groups == in_c && in_c == out_c));
        if let Some(b) = &bias {
            assert_eq!(b.len(), out_c);
        }
        Self {
            in_c,
            out_c,
            kernel,
            stride,
            groups,
            weight,
            bias,
            prev_ys: None,
        }
    }

    pub fn reset(&mut self) {
        self.prev_ys = None;
    }

    /// Raw transposed conv: output length `(t-1)*stride + kernel`.
    fn raw(&self, input: &Seq) -> Seq {
        debug_assert_eq!(input.channels, self.in_c);
        if input.t == 0 {
            return Seq::zeros(self.out_c, 0);
        }
        let out_t = (input.t - 1) * self.stride + self.kernel;
        let mut out = Seq::zeros(self.out_c, out_t);
        if let Some(bias) = &self.bias {
            for (oc, &b) in bias.iter().enumerate() {
                out.channel_mut(oc).fill(b);
            }
        }
        let out_per_group = self.out_c / self.groups;
        // Loop order ic -> t -> oc -> k: the innermost axpy over k
        // is contiguous in both the weight row and the output row.
        for ic in 0..self.in_c {
            let in_ch = input.channel(ic);
            // With groups == in_c == out_c, input channel ic feeds
            // only output channel ic; otherwise every output.
            let oc_range = if self.groups == 1 {
                0..self.out_c
            } else {
                ic..ic + 1
            };
            for (t, &x) in in_ch.iter().enumerate() {
                if x == 0.0 {
                    continue;
                }
                for oc in oc_range.clone() {
                    let oc_in_group = if self.groups == 1 { oc } else { 0 };
                    let w_base = (ic * out_per_group + oc_in_group) * self.kernel;
                    let w = &self.weight[w_base..w_base + self.kernel];
                    let dst_start = oc * out_t + t * self.stride;
                    let dst = &mut out.data[dst_start..dst_start + self.kernel];
                    for (o, ww) in dst.iter_mut().zip(w) {
                        *o += x * ww;
                    }
                }
            }
        }
        out
    }

    /// One-shot causal forward: trim `kernel - stride` from the
    /// right, yielding `input.t * stride` samples.
    pub fn forward(&self, input: &Seq) -> Seq {
        assert_eq!(input.channels, self.in_c);
        let ys = self.raw(input);
        let keep = input.t * self.stride;
        ys.slice_time(0, keep)
    }

    /// Streaming step: emit `input.t * stride` samples, carrying the
    /// `kernel - stride` overlap tail as state.
    pub fn step(&mut self, input: &Seq) -> Seq {
        assert_eq!(input.channels, self.in_c);
        if input.t == 0 {
            return Seq::zeros(self.out_c, 0);
        }
        let mut ys = self.raw(input);
        if let Some(prev) = &self.prev_ys {
            // prev already carries one bias application; the fresh
            // raw output carries another. Upstream removes the bias
            // from the carried overlap before adding so each emitted
            // sample sees bias exactly once.
            for oc in 0..self.out_c {
                let bias = self.bias.as_ref().map_or(0.0, |b| b[oc]);
                let dst = ys.channel_mut(oc);
                for (o, p) in dst[..prev.t].iter_mut().zip(prev.channel(oc)) {
                    *o += p - bias;
                }
            }
        }
        let invalid = self.kernel - self.stride;
        let emit = ys.t - invalid;
        self.prev_ys = Some(ys.slice_time(emit, invalid));
        ys.slice_time(0, emit)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pseudo(n: usize, seed: u32) -> Vec<f32> {
        let mut s = seed;
        (0..n)
            .map(|_| {
                s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                ((s >> 8) as f32 / (1 << 24) as f32) - 0.5
            })
            .collect()
    }

    fn assert_close(a: &Seq, b: &Seq) {
        assert_eq!((a.channels, a.t), (b.channels, b.t));
        for (x, y) in a.data.iter().zip(&b.data) {
            assert!((x - y).abs() < 1e-5, "{x} vs {y}");
        }
    }

    #[test]
    fn conv_streaming_matches_oneshot() {
        for (kernel, stride, dilation) in [(7, 1, 1), (8, 4, 1), (3, 1, 1), (3, 2, 2), (4, 2, 1)] {
            for pad in [PadMode::Constant, PadMode::Replicate] {
                let weight = pseudo(3 * 2 * kernel, 42);
                let bias = pseudo(3, 7);
                let mut conv = Conv1d::new(2, 3, kernel, stride, dilation, pad, weight, Some(bias));
                let xs = Seq::from_data(2, 36, pseudo(2 * 36, 99));
                let want = conv.forward(&xs);
                // Stream in awkward chunks.
                let mut pieces = Vec::new();
                let mut at = 0;
                for chunk in [1usize, 5, 3, 16, 11] {
                    let ys = conv.step(&xs.slice_time(at, chunk));
                    if ys.t > 0 {
                        pieces.push(ys);
                    }
                    at += chunk;
                }
                assert_eq!(at, 36);
                let mut got = pieces.remove(0);
                for p in pieces {
                    got = Seq::concat_time(&got, &p);
                }
                assert_close(&got, &want);
            }
        }
    }

    #[test]
    fn conv_tr_streaming_matches_oneshot() {
        for (kernel, stride) in [(16, 8), (8, 4), (4, 2), (3, 1)] {
            let weight = pseudo(2 * 3 * kernel, 1234);
            let bias = pseudo(3, 5);
            let mut conv = ConvTranspose1d::new(2, 3, kernel, stride, 1, weight, Some(bias));
            let xs = Seq::from_data(2, 11, pseudo(2 * 11, 77));
            let want = conv.forward(&xs);
            assert_eq!(want.t, 11 * stride);
            let mut pieces = Vec::new();
            let mut at = 0;
            for chunk in [1usize, 4, 1, 5] {
                pieces.push(conv.step(&xs.slice_time(at, chunk)));
                at += chunk;
            }
            let mut got = pieces.remove(0);
            for p in pieces {
                got = Seq::concat_time(&got, &p);
            }
            assert_close(&got, &want);
        }
    }

    #[test]
    fn conv_tr_channel_wise() {
        // groups == in == out, no bias: the latent upsample shape.
        let weight = pseudo(16, 3); // [in=4, out/groups=1, k=4]
        let mut conv = ConvTranspose1d::new(4, 4, 4, 2, 4, weight, None);
        let xs = Seq::from_data(4, 5, pseudo(4 * 5, 8));
        let want = conv.forward(&xs);
        let a = conv.step(&xs.slice_time(0, 2));
        let b = conv.step(&xs.slice_time(2, 3));
        assert_close(&Seq::concat_time(&a, &b), &want);
    }

    #[test]
    fn reset_restores_initial_state() {
        let weight = pseudo(2 * 2 * 3, 1);
        let mut conv = Conv1d::new(2, 2, 3, 1, 1, PadMode::Constant, weight, Some(pseudo(2, 2)));
        let xs = Seq::from_data(2, 6, pseudo(12, 3));
        let first = conv.step(&xs);
        let _ = conv.step(&xs);
        conv.reset();
        assert_close(&conv.step(&xs), &first);
    }
}
