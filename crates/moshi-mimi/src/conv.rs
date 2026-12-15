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
//!
//! Kernels (all parallel over output channels via
//! [`crate::parallel`], each output element accumulated by one
//! thread in a fixed order, so thread count never changes bits):
//! - Conv1d, `out_t >= 8`: transposed im2col `[patch_dim, out_t]`
//!   plus a register-blocked microkernel (4 output channels x 8
//!   time steps of accumulators, patch column loaded once per
//!   4 FMAs). Weights are read once, not once per output step.
//! - Conv1d, small `out_t`: im2col `[out_t, patch_dim]` plus
//!   dot-product GEMM tiled over output channels / time.
//! - Conv1d, few output channels: direct form parallel over time.
//! - ConvTranspose1d: output-channel-major axpy over the kernel.

use crate::parallel::{parallel_for, SyncMutPtr};
use crate::seq::{dot, fma, Seq, PAR_MIN_WORK};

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

    fn bias(&self, oc: usize) -> f32 {
        self.bias.as_ref().map_or(0.0, |b| b[oc])
    }

    /// Raw conv, no padding: reads the first
    /// `(out_t-1)*stride + effective_kernel` steps of `input`
    /// (which may be longer).
    fn raw(&self, input: &Seq, out_t: usize) -> Seq {
        debug_assert_eq!(input.channels, self.in_c);
        let mut out = Seq::zeros(self.out_c, out_t);
        if out_t == 0 {
            return out;
        }
        let patch_dim = self.in_c * self.kernel;
        let macs = self.out_c * out_t * patch_dim;
        if self.out_c >= 4 && out_t >= 8 {
            self.raw_microkernel(input, out_t, patch_dim, macs, &mut out);
        } else if self.out_c >= 8 {
            self.raw_dot_gemm(input, out_t, patch_dim, macs, &mut out);
        } else {
            self.raw_direct(input, out_t, macs, &mut out);
        }
        out
    }

    /// Transposed im2col + 4x8 register-blocked microkernel.
    /// Accumulation per element: bias, then FMA over patch_dim in
    /// order — fixed regardless of chunking.
    fn raw_microkernel(
        &self,
        input: &Seq,
        out_t: usize,
        patch_dim: usize,
        macs: usize,
        out: &mut Seq,
    ) {
        // patch_t[k * out_t + t] = input[ic][t*stride + kk*dilation]
        // where k = ic*kernel + kk.
        let mut patch_t = vec![0.0f32; patch_dim * out_t];
        {
            let ptr = SyncMutPtr::new(&mut patch_t);
            let (kernel, stride, dilation, in_t) =
                (self.kernel, self.stride, self.dilation, input.t);
            parallel_for(
                patch_dim,
                patch_dim * out_t,
                PAR_MIN_WORK / 2,
                &|_, lo, hi| {
                    for k in lo..hi {
                        let ic = k / kernel;
                        let kk = k % kernel;
                        let src = &input.data[ic * in_t + kk * dilation..];
                        // SAFETY: rows are disjoint.
                        let dst = unsafe { ptr.slice_mut(k * out_t..(k + 1) * out_t) };
                        if stride == 1 {
                            dst.copy_from_slice(&src[..out_t]);
                        } else {
                            for (t, d) in dst.iter_mut().enumerate() {
                                *d = src[t * stride];
                            }
                        }
                    }
                },
            );
        }
        let out_ptr = SyncMutPtr::new(&mut out.data);
        let weight = &self.weight;
        // Parallel over output channels in blocks of 4 (the
        // microkernel width); time tiled so the patch tile stays
        // in L2 across the blocks a thread owns.
        let t_tile = (16_384 / patch_dim.max(1)).clamp(8, 256) / 8 * 8;
        parallel_for(self.out_c, macs, PAR_MIN_WORK, &|_, oc_lo, oc_hi| {
            let mut t0 = 0;
            while t0 < out_t {
                let t1 = (t0 + t_tile).min(out_t);
                let mut oc = oc_lo;
                while oc + 4 <= oc_hi {
                    self.micro_block::<4>(&patch_t, out_t, patch_dim, t0, t1, oc, weight, &out_ptr);
                    oc += 4;
                }
                while oc < oc_hi {
                    self.micro_block::<1>(&patch_t, out_t, patch_dim, t0, t1, oc, weight, &out_ptr);
                    oc += 1;
                }
                t0 = t1;
            }
        });
    }

    #[allow(clippy::too_many_arguments)]
    fn micro_block<const OC: usize>(
        &self,
        patch_t: &[f32],
        out_t: usize,
        patch_dim: usize,
        t0: usize,
        t1: usize,
        oc0: usize,
        weight: &[f32],
        out_ptr: &SyncMutPtr<f32>,
    ) {
        let mut t = t0;
        while t + 16 <= t1 {
            self.micro_tile::<OC, 16>(patch_t, out_t, patch_dim, t, oc0, weight, out_ptr);
            t += 16;
        }
        while t + 8 <= t1 {
            self.micro_tile::<OC, 8>(patch_t, out_t, patch_dim, t, oc0, weight, out_ptr);
            t += 8;
        }
        // Time remainder (< 8): same accumulation order, scalar.
        while t < t1 {
            for i in 0..OC {
                let oc = oc0 + i;
                let mut acc = self.bias(oc);
                for k in 0..patch_dim {
                    acc = fma(weight[oc * patch_dim + k], patch_t[k * out_t + t], acc);
                }
                // SAFETY: this thread owns row oc.
                unsafe { out_ptr.write(oc * out_t + t, acc) };
            }
            t += 1;
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn micro_tile<const OC: usize, const TW: usize>(
        &self,
        patch_t: &[f32],
        out_t: usize,
        patch_dim: usize,
        t: usize,
        oc0: usize,
        weight: &[f32],
        out_ptr: &SyncMutPtr<f32>,
    ) {
        let mut acc = [[0.0f32; TW]; OC];
        for (i, a) in acc.iter_mut().enumerate() {
            a.fill(self.bias(oc0 + i));
        }
        for k in 0..patch_dim {
            let p = &patch_t[k * out_t + t..k * out_t + t + TW];
            for (i, a) in acc.iter_mut().enumerate() {
                let w = weight[(oc0 + i) * patch_dim + k];
                for j in 0..TW {
                    a[j] = fma(w, p[j], a[j]);
                }
            }
        }
        for (i, a) in acc.iter().enumerate() {
            // SAFETY: this thread owns rows oc0..oc0+OC.
            let dst =
                unsafe { out_ptr.slice_mut((oc0 + i) * out_t + t..(oc0 + i) * out_t + t + TW) };
            dst.copy_from_slice(a);
        }
    }

    /// im2col + dot GEMM for small `out_t` (weights read once,
    /// patch rows reused across the output-channel tile).
    fn raw_dot_gemm(
        &self,
        input: &Seq,
        out_t: usize,
        patch_dim: usize,
        macs: usize,
        out: &mut Seq,
    ) {
        let mut patch = vec![0.0f32; out_t * patch_dim];
        for t in 0..out_t {
            for ic in 0..self.in_c {
                let in_ch = input.channel(ic);
                let base = t * self.stride;
                let dst = &mut patch[t * patch_dim + ic * self.kernel..];
                for k in 0..self.kernel {
                    dst[k] = in_ch[base + k * self.dilation];
                }
            }
        }
        let out_ptr = SyncMutPtr::new(&mut out.data);
        let weight = &self.weight;
        parallel_for(self.out_c, macs, PAR_MIN_WORK, &|_, oc_lo, oc_hi| {
            for oc in oc_lo..oc_hi {
                let w_row = &weight[oc * patch_dim..(oc + 1) * patch_dim];
                let bias = self.bias(oc);
                for t in 0..out_t {
                    let p = &patch[t * patch_dim..(t + 1) * patch_dim];
                    // SAFETY: chunks are disjoint rows.
                    unsafe { out_ptr.write(oc * out_t + t, dot(w_row, p) + bias) };
                }
            }
        });
    }

    /// Direct form for few output channels, parallel over time.
    /// Per element: bias, then FMA over (ic, k) in order.
    fn raw_direct(&self, input: &Seq, out_t: usize, macs: usize, out: &mut Seq) {
        let out_ptr = SyncMutPtr::new(&mut out.data);
        parallel_for(out_t, macs, PAR_MIN_WORK, &|_, t_lo, t_hi| {
            for t in t_lo..t_hi {
                for oc in 0..self.out_c {
                    let mut acc = self.bias(oc);
                    for ic in 0..self.in_c {
                        let in_ch = input.channel(ic);
                        let w_base = (oc * self.in_c + ic) * self.kernel;
                        let base = t * self.stride;
                        for k in 0..self.kernel {
                            acc = fma(
                                self.weight[w_base + k],
                                in_ch[base + k * self.dilation],
                                acc,
                            );
                        }
                    }
                    // SAFETY: chunks are disjoint time ranges.
                    unsafe { out_ptr.write(oc * out_t + t, acc) };
                }
            }
        });
    }

    fn pad(&self, input: &Seq, left: usize, right: usize) -> Seq {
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
        if padding_total == 0 && extra == 0 {
            return self.raw(input, n_frames);
        }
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
        let xs = if self.left_pad_applied {
            match &self.prev_xs {
                None => input.clone(),
                Some(prev) => Seq::concat_time(prev, input),
            }
        } else {
            self.left_pad_applied = true;
            let padded = self.pad(input, self.padding_total(), 0);
            match &self.prev_xs {
                None => padded,
                Some(prev) => Seq::concat_time(prev, &padded),
            }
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
        let ys = self.raw(&xs, num_frames);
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
    /// Row-major `[in_c, out_c / groups, kernel]` (PyTorch layout)
    /// as passed to `new`. For `groups == 1` it is transposed into
    /// `weight_t` at construction and this is left empty.
    pub weight: Vec<f32>,
    /// Phase-major transpose `[kernel, out_c, in_c]` for the GEMM
    /// kernel (groups == 1 only; empty otherwise).
    weight_t: Vec<f32>,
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
        // Transpose once: the phase GEMM reads w[k][oc][ic] with
        // ic contiguous; the PyTorch layout strides by
        // out_c*kernel between ic rows and thrashes cache/TLB.
        let (weight, weight_t) = if groups == 1 {
            let mut wt = vec![0.0f32; kernel * out_c * in_c];
            for ic in 0..in_c {
                for oc in 0..out_c {
                    for k in 0..kernel {
                        wt[(k * out_c + oc) * in_c + ic] = weight[(ic * out_c + oc) * kernel + k];
                    }
                }
            }
            (Vec::new(), wt)
        } else {
            (weight, Vec::new())
        };
        Self {
            in_c,
            out_c,
            kernel,
            stride,
            groups,
            weight,
            weight_t,
            bias,
            prev_ys: None,
        }
    }

    pub fn reset(&mut self) {
        self.prev_ys = None;
    }

    /// Phase-major weight transpose `[kernel, out_c, in_c]`
    /// (groups == 1; empty otherwise). For the hybrid SEANet
    /// weight export (`hybrid` module).
    pub(crate) fn weight_t(&self) -> &[f32] {
        &self.weight_t
    }

    /// Raw transposed conv: output length `(t-1)*stride + kernel`.
    /// Parallel over output channels; per element the accumulation
    /// order is bias, then (ic, t) contributions in order — the
    /// same for any thread count.
    fn raw(&self, input: &Seq) -> Seq {
        debug_assert_eq!(input.channels, self.in_c);
        if input.t == 0 {
            return Seq::zeros(self.out_c, 0);
        }
        let out_t = (input.t - 1) * self.stride + self.kernel;
        if self.groups == 1 {
            return self.raw_phase_gemm(input, out_t);
        }
        let mut out = Seq::zeros(self.out_c, out_t);
        let out_per_group = self.out_c / self.groups;
        let macs = self.in_c * out_per_group * self.kernel * input.t;
        let out_ptr = SyncMutPtr::new(&mut out.data);
        // Tile output channels against input channels: the naive
        // oc-major order strides through the whole weight tensor
        // (out_per_group*kernel floats between consecutive rows),
        // thrashing TLB/cache. Within a tile the weight segment
        // per ic is contiguous and the dst tile stays in L2.
        // Per-element accumulation order (bias, then ic, then t)
        // is unchanged, so bits do not depend on tiling/threads.
        let oc_tile = (8192 / out_t.max(1)).clamp(2, 32);
        parallel_for(self.out_c, macs, PAR_MIN_WORK, &|_, oc_lo, oc_hi| {
            let mut block_lo = oc_lo;
            while block_lo < oc_hi {
                let block_hi = (block_lo + oc_tile).min(oc_hi);
                for oc in block_lo..block_hi {
                    // SAFETY: chunks are disjoint rows.
                    let dst_row = unsafe { out_ptr.slice_mut(oc * out_t..(oc + 1) * out_t) };
                    if let Some(bias) = &self.bias {
                        dst_row.fill(bias[oc]);
                    }
                }
                // With groups == in_c == out_c, output channel oc
                // is fed only by input channel oc.
                let (ic_lo, ic_hi) = if self.groups == 1 {
                    (0, self.in_c)
                } else {
                    (block_lo, block_hi)
                };
                for ic in ic_lo..ic_hi {
                    let in_ch = input.channel(ic);
                    for oc in block_lo..block_hi {
                        let oc_in_group = if self.groups == 1 { oc } else { 0 };
                        if self.groups != 1 && oc != ic {
                            continue;
                        }
                        let w_base = (ic * out_per_group + oc_in_group) * self.kernel;
                        let w = &self.weight[w_base..w_base + self.kernel];
                        // SAFETY: chunks are disjoint rows.
                        let dst_row = unsafe { out_ptr.slice_mut(oc * out_t..(oc + 1) * out_t) };
                        for (t, &x) in in_ch.iter().enumerate() {
                            if x == 0.0 {
                                continue;
                            }
                            let dst = &mut dst_row[t * self.stride..t * self.stride + self.kernel];
                            for (o, ww) in dst.iter_mut().zip(w) {
                                *o = fma(x, *ww, *o);
                            }
                        }
                    }
                }
                block_lo = block_hi;
            }
        });
        out
    }

    /// Phase-decomposition GEMM (groups == 1). Output sample
    /// `s = t*stride + r` receives, per input channel, kernel taps
    /// `k = r + stride*j` from input steps `t - j`:
    /// `out[oc][t*stride+r] = bias + sum_ic sum_j
    /// w_t[r+stride*j][oc][ic] * in[ic][t-j]`.
    /// Each phase `r` is thus a GEMM `[out_c, in_c] x [in_c, L]`
    /// computed with the same 4x8 register blocking as Conv1d,
    /// then phases are interleaved into the output rows. This
    /// avoids the overlapping-axpy form, whose half-overlapping
    /// stores stall on store-forwarding. Accumulation per element
    /// (bias, then ic, then j) is fixed for any thread count.
    fn raw_phase_gemm(&self, input: &Seq, out_t: usize) -> Seq {
        let (in_c, out_c, kernel, stride) = (self.in_c, self.out_c, self.kernel, self.stride);
        let in_t = input.t;
        let l_max = out_t.div_ceil(stride);
        // Pad the phase length to a multiple of 16 so the
        // microkernel never falls back to a scalar remainder
        // (the first upsample stage has l_max = 3: scalar there
        // was a single FMA latency chain over 25M MACs). Extra
        // phase slots are computed from zero padding and dropped
        // at interleave.
        let l_stride = l_max.div_ceil(16) * 16;
        let j_max = kernel.div_ceil(stride);
        let pad_left = j_max - 1;
        // Zero-padded input [in_c, l_stride + pad_left]: column
        // t - j + pad_left is the (possibly out-of-range) source.
        let p_t = l_stride + pad_left;
        let mut padded = vec![0.0f32; in_c * p_t];
        for ic in 0..in_c {
            padded[ic * p_t + pad_left..ic * p_t + pad_left + in_t]
                .copy_from_slice(input.channel(ic));
        }
        let mut phase = vec![0.0f32; out_c * stride * l_stride];
        let mut out = Seq::zeros(out_c, out_t);
        let phase_ptr = SyncMutPtr::new(&mut phase);
        let out_ptr = SyncMutPtr::new(&mut out.data);
        let macs = in_c * out_c * kernel * in_t;
        parallel_for(out_c, macs, PAR_MIN_WORK, &|_, oc_lo, oc_hi| {
            for r in 0..stride {
                // Kernel taps for this phase: k = r + stride*j.
                let js = if r < kernel {
                    (kernel - r).div_ceil(stride)
                } else {
                    0
                };
                let mut oc = oc_lo;
                while oc + 4 <= oc_hi {
                    self.phase_block::<4>(&padded, p_t, l_stride, pad_left, r, js, oc, &phase_ptr);
                    oc += 4;
                }
                while oc < oc_hi {
                    self.phase_block::<1>(&padded, p_t, l_stride, pad_left, r, js, oc, &phase_ptr);
                    oc += 1;
                }
            }
            // Interleave phases into output rows for this chunk.
            for oc in oc_lo..oc_hi {
                // SAFETY: chunks are disjoint rows in both buffers.
                let dst = unsafe { out_ptr.slice_mut(oc * out_t..(oc + 1) * out_t) };
                let src = unsafe {
                    phase_ptr.slice_mut(oc * stride * l_stride..(oc + 1) * stride * l_stride)
                };
                for (s, d) in dst.iter_mut().enumerate() {
                    *d = src[(s % stride) * l_stride + s / stride];
                }
            }
        });
        out
    }

    #[allow(clippy::too_many_arguments)]
    fn phase_block<const OC: usize>(
        &self,
        padded: &[f32],
        p_t: usize,
        l_stride: usize,
        pad_left: usize,
        r: usize,
        js: usize,
        oc0: usize,
        phase_ptr: &SyncMutPtr<f32>,
    ) {
        let mut t = 0;
        while t < l_stride {
            self.phase_tile::<OC, 16>(padded, p_t, l_stride, pad_left, r, js, oc0, t, phase_ptr);
            t += 16;
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn phase_tile<const OC: usize, const TW: usize>(
        &self,
        padded: &[f32],
        p_t: usize,
        l_stride: usize,
        pad_left: usize,
        r: usize,
        js: usize,
        oc0: usize,
        t: usize,
        phase_ptr: &SyncMutPtr<f32>,
    ) {
        let (in_c, out_c, stride) = (self.in_c, self.out_c, self.stride);
        let mut acc = [[0.0f32; TW]; OC];
        for (i, a) in acc.iter_mut().enumerate() {
            a.fill(self.bias.as_ref().map_or(0.0, |b| b[oc0 + i]));
        }
        for ic in 0..in_c {
            for j in 0..js {
                let k = r + stride * j;
                let src = &padded[ic * p_t + pad_left + t - j..];
                let p = &src[..TW];
                for (i, a) in acc.iter_mut().enumerate() {
                    let w = self.weight_t[(k * out_c + oc0 + i) * in_c + ic];
                    for jj in 0..TW {
                        a[jj] = fma(w, p[jj], a[jj]);
                    }
                }
            }
        }
        for (i, a) in acc.iter().enumerate() {
            // SAFETY: this thread owns rows oc0..oc0+OC.
            let dst = unsafe {
                phase_ptr.slice_mut(
                    ((oc0 + i) * stride + r) * l_stride + t
                        ..((oc0 + i) * stride + r) * l_stride + t + TW,
                )
            };
            dst.copy_from_slice(a);
        }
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
