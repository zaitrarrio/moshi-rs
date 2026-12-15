//! SEANet encoder/decoder.
//!
//! Upstream v0.1 shape (ratios `[8, 6, 5, 4]`, n_filters 64,
//! dimension 512): the encoder walks the ratios in reverse
//! (4, 5, 6, 8), doubling channels 64 -> 128 -> 256 -> 512 -> 1024,
//! then projects to 512. 24000 / (4*5*6*8) = 25 Hz latent. The
//! decoder mirrors it (ratios in listed order 8, 6, 5, 4).
//!
//! Each stage is one residual block (ELU -> conv k=3 dim->dim/2 ->
//! ELU -> conv k=1 dim/2->dim, true skip) plus a strided conv with
//! kernel `2*ratio` (down) or transposed conv kernel `2*ratio`
//! (up). ELU also precedes each strided conv and the final conv;
//! there is no activation after the initial conv or the final conv.

use crate::conv::{Conv1d, ConvTranspose1d};
use crate::parallel::{parallel_for, SyncMutPtr};
use crate::profile::{self, Stage};
use crate::seq::Seq;

#[derive(Debug, Clone)]
pub struct ResBlock {
    pub conv1: Conv1d,
    pub conv2: Conv1d,
}

impl ResBlock {
    pub fn forward(&self, input: &Seq) -> Seq {
        let mut ys = input.clone();
        ys.elu();
        let mut ys = self.conv1.forward(&ys);
        ys.elu();
        let ys = self.conv2.forward(&ys);
        add(input, &ys)
    }

    pub fn step(&mut self, input: &Seq) -> Seq {
        if input.t == 0 {
            return input.clone();
        }
        let mut ys = input.clone();
        ys.elu();
        let mut ys = self.conv1.step(&ys);
        ys.elu();
        let ys = self.conv2.step(&ys);
        // conv1/conv2 are stride-1 with causal padding, so ys has
        // the same t as input once primed; on the very first step
        // the left pads make that true immediately as well.
        debug_assert_eq!(ys.t, input.t);
        add(input, &ys)
    }

    pub fn reset(&mut self) {
        self.conv1.reset();
        self.conv2.reset();
    }
}

fn add(a: &Seq, b: &Seq) -> Seq {
    debug_assert_eq!((a.channels, a.t), (b.channels, b.t));
    let mut data = vec![0.0; a.data.len()];
    let ptr = SyncMutPtr::new(&mut data);
    parallel_for(data.len(), data.len(), 16_384, &|_, lo, hi| {
        // SAFETY: chunks are disjoint.
        let dst = unsafe { ptr.slice_mut(lo..hi) };
        for (i, d) in dst.iter_mut().enumerate() {
            *d = a.data[lo + i] + b.data[lo + i];
        }
    });
    Seq::from_data(a.channels, a.t, data)
}

#[derive(Debug, Clone)]
pub struct Encoder {
    pub init: Conv1d,
    /// (residual, downsample) per stage, ratios reversed.
    pub layers: Vec<(ResBlock, Conv1d)>,
    pub final_conv: Conv1d,
}

impl Encoder {
    pub fn forward(&self, input: &Seq) -> Seq {
        let mut xs = self.init.forward(input);
        for (residual, down) in &self.layers {
            xs = residual.forward(&xs);
            xs.elu();
            xs = down.forward(&xs);
        }
        xs.elu();
        self.final_conv.forward(&xs)
    }

    pub fn step(&mut self, input: &Seq) -> Seq {
        let mut xs = profile::time(Stage::EncInitFinal, || self.init.step(input));
        for (residual, down) in &mut self.layers {
            xs = profile::time(Stage::EncRes, || residual.step(&xs));
            xs.elu();
            xs = profile::time(Stage::EncDown, || down.step(&xs));
        }
        xs.elu();
        profile::time(Stage::EncInitFinal, || self.final_conv.step(&xs))
    }

    pub fn reset(&mut self) {
        self.init.reset();
        for (residual, down) in &mut self.layers {
            residual.reset();
            down.reset();
        }
        self.final_conv.reset();
    }
}

#[derive(Debug, Clone)]
pub struct Decoder {
    pub init: Conv1d,
    /// (upsample, residual) per stage, ratios in listed order.
    pub layers: Vec<(ConvTranspose1d, ResBlock)>,
    pub final_conv: Conv1d,
}

impl Decoder {
    pub fn forward(&self, input: &Seq) -> Seq {
        let mut xs = self.init.forward(input);
        for (up, residual) in &self.layers {
            xs.elu();
            xs = up.forward(&xs);
            xs = residual.forward(&xs);
        }
        xs.elu();
        self.final_conv.forward(&xs)
    }

    pub fn step(&mut self, input: &Seq) -> Seq {
        let mut xs = profile::time(Stage::DecInitFinal, || self.init.step(input));
        for (up, residual) in &mut self.layers {
            xs.elu();
            xs = profile::time(Stage::DecUp, || up.step(&xs));
            xs = profile::time(Stage::DecRes, || residual.step(&xs));
        }
        xs.elu();
        profile::time(Stage::DecInitFinal, || self.final_conv.step(&xs))
    }

    pub fn reset(&mut self) {
        self.init.reset();
        for (up, residual) in &mut self.layers {
            up.reset();
            residual.reset();
        }
        self.final_conv.reset();
    }
}
