//! Channel-major sequence tensor: `data[channel * t + time]`.
//!
//! Mimi is a conv net over time, so `[C, T]` with time contiguous is
//! the layout that makes stride-1 convs and per-channel ops vectorize
//! without transposes. Batch is always 1 (one duplex stream).

use crate::parallel::{parallel_for, SyncMutPtr};

#[derive(Debug, Clone, PartialEq)]
pub struct Seq {
    pub channels: usize,
    pub t: usize,
    pub data: Vec<f32>,
}

impl Seq {
    pub fn zeros(channels: usize, t: usize) -> Self {
        Self {
            channels,
            t,
            data: vec![0.0; channels * t],
        }
    }

    pub fn from_data(channels: usize, t: usize, data: Vec<f32>) -> Self {
        debug_assert_eq!(data.len(), channels * t);
        Self { channels, t, data }
    }

    pub fn channel(&self, c: usize) -> &[f32] {
        &self.data[c * self.t..(c + 1) * self.t]
    }

    pub fn channel_mut(&mut self, c: usize) -> &mut [f32] {
        &mut self.data[c * self.t..(c + 1) * self.t]
    }

    /// Column (all channels at one time step) as an owned vector.
    pub fn column(&self, time: usize) -> Vec<f32> {
        (0..self.channels)
            .map(|c| self.data[c * self.t + time])
            .collect()
    }

    pub fn set_column(&mut self, time: usize, col: &[f32]) {
        debug_assert_eq!(col.len(), self.channels);
        for (c, &v) in col.iter().enumerate() {
            self.data[c * self.t + time] = v;
        }
    }

    /// Concatenate along time. Channel counts must match.
    pub fn concat_time(a: &Seq, b: &Seq) -> Seq {
        debug_assert_eq!(a.channels, b.channels);
        let mut out = Seq::zeros(a.channels, a.t + b.t);
        for c in 0..a.channels {
            out.channel_mut(c)[..a.t].copy_from_slice(a.channel(c));
            out.channel_mut(c)[a.t..].copy_from_slice(b.channel(c));
        }
        out
    }

    /// Time slice `[start, start + len)`.
    pub fn slice_time(&self, start: usize, len: usize) -> Seq {
        let mut out = Seq::zeros(self.channels, len);
        for c in 0..self.channels {
            out.channel_mut(c)
                .copy_from_slice(&self.channel(c)[start..start + len]);
        }
        out
    }

    pub fn elu(&mut self) {
        // Per-element map: chunking cannot change results.
        let ptr = SyncMutPtr::new(&mut self.data);
        parallel_for(self.data.len(), self.data.len(), 16_384, &|_, lo, hi| {
            // SAFETY: chunks are disjoint.
            for x in unsafe { ptr.slice_mut(lo..hi) } {
                if *x < 0.0 {
                    *x = x.exp() - 1.0;
                }
            }
        });
    }
}

/// Minimum MACs before a matvec/conv kernel goes parallel; below
/// this the dispatch costs more than the split saves.
pub const PAR_MIN_WORK: usize = 1 << 16;

/// Dense matvec: `out[o] = sum_i weight[o * in_dim + i] * x[i]`
/// (weight row-major `[out, in]`, the PyTorch Linear layout).
/// Parallel over output rows; each row's dot keeps the serial
/// accumulation order, so any thread count is bitwise identical.
pub fn matvec(weight: &[f32], out_dim: usize, in_dim: usize, x: &[f32], out: &mut [f32]) {
    matvec_impl(weight, out_dim, in_dim, x, out, |v| v);
}

/// Matvec with a per-element activation fused into the row loop
/// (saves a dispatch + a pass over the output).
pub fn matvec_act(
    weight: &[f32],
    out_dim: usize,
    in_dim: usize,
    x: &[f32],
    out: &mut [f32],
    act: fn(f32) -> f32,
) {
    matvec_impl(weight, out_dim, in_dim, x, out, act);
}

fn matvec_impl<F: Fn(f32) -> f32 + Sync>(
    weight: &[f32],
    out_dim: usize,
    in_dim: usize,
    x: &[f32],
    out: &mut [f32],
    act: F,
) {
    debug_assert_eq!(weight.len(), out_dim * in_dim);
    debug_assert_eq!(x.len(), in_dim);
    debug_assert_eq!(out.len(), out_dim);
    let ptr = SyncMutPtr::new(out);
    parallel_for(out_dim, out_dim * in_dim, PAR_MIN_WORK, &|_, lo, hi| {
        for o in lo..hi {
            let row = &weight[o * in_dim..(o + 1) * in_dim];
            // SAFETY: chunks are disjoint rows.
            unsafe { ptr.write(o, act(dot(row, x))) };
        }
    });
}

#[inline(always)]
pub(crate) fn fma(a: f32, b: f32, c: f32) -> f32 {
    // mul_add without a hardware FMA is a libm call; only use it
    // when the target has FMA (x86-64-v3+ / aarch64 always).
    #[cfg(any(target_feature = "fma", target_arch = "aarch64"))]
    {
        a.mul_add(b, c)
    }
    #[cfg(not(any(target_feature = "fma", target_arch = "aarch64")))]
    {
        a * b + c
    }
}

/// Dot product with 8 partial sums: one AVX2 register of
/// accumulators, no reassociation of a single chain. The partial
/// order is fixed, so results do not depend on thread count.
#[allow(clippy::chunks_exact_to_as_chunks)]
pub fn dot(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    let mut acc = [0.0f32; 8];
    let chunks_a = a.chunks_exact(8);
    let rem_a = chunks_a.remainder();
    let chunks_b = b.chunks_exact(8);
    let rem_b = chunks_b.remainder();
    for (ca, cb) in chunks_a.zip(chunks_b) {
        acc[0] = fma(ca[0], cb[0], acc[0]);
        acc[1] = fma(ca[1], cb[1], acc[1]);
        acc[2] = fma(ca[2], cb[2], acc[2]);
        acc[3] = fma(ca[3], cb[3], acc[3]);
        acc[4] = fma(ca[4], cb[4], acc[4]);
        acc[5] = fma(ca[5], cb[5], acc[5]);
        acc[6] = fma(ca[6], cb[6], acc[6]);
        acc[7] = fma(ca[7], cb[7], acc[7]);
    }
    let mut sum = ((acc[0] + acc[1]) + (acc[2] + acc[3])) + ((acc[4] + acc[5]) + (acc[6] + acc[7]));
    for (x, y) in rem_a.iter().zip(rem_b) {
        sum = fma(*x, *y, sum);
    }
    sum
}
