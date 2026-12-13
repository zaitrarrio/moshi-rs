//! Channel-major sequence tensor: `data[channel * t + time]`.
//!
//! Mimi is a conv net over time, so `[C, T]` with time contiguous is
//! the layout that makes stride-1 convs and per-channel ops vectorize
//! without transposes. Batch is always 1 (one duplex stream).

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
        for x in &mut self.data {
            if *x < 0.0 {
                *x = x.exp() - 1.0;
            }
        }
    }
}

/// Dense matvec: `out[o] = sum_i weight[o * in_dim + i] * x[i]`
/// (weight row-major `[out, in]`, the PyTorch Linear layout).
pub fn matvec(weight: &[f32], out_dim: usize, in_dim: usize, x: &[f32], out: &mut [f32]) {
    debug_assert_eq!(weight.len(), out_dim * in_dim);
    debug_assert_eq!(x.len(), in_dim);
    debug_assert_eq!(out.len(), out_dim);
    for o in 0..out_dim {
        let row = &weight[o * in_dim..(o + 1) * in_dim];
        out[o] = dot(row, x);
    }
}

/// Dot product with 4 partial sums so the compiler can vectorize
/// without reassociating a single accumulator chain.
#[allow(clippy::chunks_exact_to_as_chunks)]
pub fn dot(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    let mut acc = [0.0f32; 4];
    let chunks_a = a.chunks_exact(4);
    let rem_a = chunks_a.remainder();
    let chunks_b = b.chunks_exact(4);
    let rem_b = chunks_b.remainder();
    for (ca, cb) in chunks_a.zip(chunks_b) {
        acc[0] += ca[0] * cb[0];
        acc[1] += ca[1] * cb[1];
        acc[2] += ca[2] * cb[2];
        acc[3] += ca[3] * cb[3];
    }
    let mut sum = (acc[0] + acc[1]) + (acc[2] + acc[3]);
    for (x, y) in rem_a.iter().zip(rem_b) {
        sum += x * y;
    }
    sum
}
