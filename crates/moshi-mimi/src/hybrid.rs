//! Hybrid split for an external (GPU) SEANet: weight export plus the
//! CPU remainder on each side of the SEANet boundary.
//!
//! The SEANet conv stacks are 73-83% of Mimi encode/decode cost on
//! CPU; the transformer + split RVQ remainder is ~3-4 ms/frame. The
//! boundary tensors are tiny (`[dimension, 2]` = 512x2 f32 each way
//! at v0.1), so a GPU SEANet (moshi-backend-cuda `mimi` module)
//! feeding the CPU remainder here keeps the exact CPU transformer /
//! RVQ math — including token selection — while removing the conv
//! cost. [`crate::MimiEncoder::into_hybrid`] /
//! [`crate::MimiDecoder::into_hybrid`] hand over the SEANet weights
//! (owned, upload-once) and return the tail/head that consumes /
//! produces the boundary latent.
//!
//! Boundary layout is the crate-wide channel-major `[C, T]`
//! (`data[c * t + time]`), `T = latent_steps_per_frame` (2 at v0.1).

use std::sync::Arc;

use crate::conv::{Conv1d, ConvTranspose1d};
use crate::quantizer::SplitRvq;
use crate::seanet::{Decoder, Encoder, ResBlock};
use crate::seq::Seq;
use crate::transformer::Transformer;
use crate::MimiConfig;

/// One causal Conv1d's weights, exported for an external executor.
/// `weight` is PyTorch layout `[out_c, in_c, kernel]`; `bias` is
/// always materialized (zeros when the conv has none). Dilation is
/// always 1 in SEANet and padding is constant-zero causal
/// (`kernel - stride` history samples) — the exported form carries
/// exactly those semantics.
#[derive(Debug, Clone)]
pub struct ConvWeights {
    pub in_c: usize,
    pub out_c: usize,
    pub kernel: usize,
    pub stride: usize,
    pub weight: Vec<f32>,
    pub bias: Vec<f32>,
}

impl ConvWeights {
    pub(crate) fn from_conv(c: &Conv1d) -> Self {
        debug_assert_eq!(c.dilation, 1, "SEANet export assumes dilation 1");
        Self {
            in_c: c.in_c,
            out_c: c.out_c,
            kernel: c.kernel,
            stride: c.stride,
            weight: c.weight.clone(),
            bias: c.bias.clone().unwrap_or_else(|| vec![0.0; c.out_c]),
        }
    }
}

/// One ConvTranspose1d's weights (groups == 1 only; the channel-wise
/// latent upsample stays on CPU in the decoder head). `weight_t` is
/// the phase-major transpose `[kernel, out_c, in_c]` the CPU phase
/// GEMM reads, so an external kernel can reproduce the CPU
/// accumulation order (bias, then ic, then kernel phase tap)
/// element-for-element.
#[derive(Debug, Clone)]
pub struct ConvTrWeights {
    pub in_c: usize,
    pub out_c: usize,
    pub kernel: usize,
    pub stride: usize,
    pub weight_t: Vec<f32>,
    pub bias: Vec<f32>,
}

impl ConvTrWeights {
    pub(crate) fn from_conv(c: &ConvTranspose1d) -> Self {
        debug_assert_eq!(c.groups, 1, "SEANet export assumes groups == 1");
        Self {
            in_c: c.in_c,
            out_c: c.out_c,
            kernel: c.kernel,
            stride: c.stride,
            weight_t: c.weight_t().to_vec(),
            bias: c.bias.clone().unwrap_or_else(|| vec![0.0; c.out_c]),
        }
    }
}

/// Residual block weights: ELU -> conv1 (k=3, dim->dim/2) -> ELU ->
/// conv2 (k=1, dim/2->dim), true skip.
#[derive(Debug, Clone)]
pub struct ResBlockWeights {
    pub conv1: ConvWeights,
    pub conv2: ConvWeights,
}

impl ResBlockWeights {
    pub(crate) fn from_block(b: &ResBlock) -> Self {
        Self {
            conv1: ConvWeights::from_conv(&b.conv1),
            conv2: ConvWeights::from_conv(&b.conv2),
        }
    }
}

/// SEANet encoder weights in execution order: `init`, then per stage
/// (residual, strided down conv) with ratios reversed, then ELU +
/// `final_conv`. No activation after `init`/`final_conv`; ELU before
/// each down conv and before `final_conv` (see `seanet` module).
#[derive(Debug, Clone)]
pub struct EncoderSeanetWeights {
    pub init: ConvWeights,
    pub stages: Vec<(ResBlockWeights, ConvWeights)>,
    pub final_conv: ConvWeights,
}

impl EncoderSeanetWeights {
    pub(crate) fn from_encoder(e: &Encoder) -> Self {
        Self {
            init: ConvWeights::from_conv(&e.init),
            stages: e
                .layers
                .iter()
                .map(|(res, down)| {
                    (
                        ResBlockWeights::from_block(res),
                        ConvWeights::from_conv(down),
                    )
                })
                .collect(),
            final_conv: ConvWeights::from_conv(&e.final_conv),
        }
    }
}

/// SEANet decoder weights in execution order: `init`, then per stage
/// ELU + (transposed up conv, residual) with ratios in listed order,
/// then ELU + `final_conv`.
#[derive(Debug, Clone)]
pub struct DecoderSeanetWeights {
    pub init: ConvWeights,
    pub stages: Vec<(ConvTrWeights, ResBlockWeights)>,
    pub final_conv: ConvWeights,
}

impl DecoderSeanetWeights {
    pub(crate) fn from_decoder(d: &Decoder) -> Self {
        Self {
            init: ConvWeights::from_conv(&d.init),
            stages: d
                .layers
                .iter()
                .map(|(up, res)| {
                    (
                        ConvTrWeights::from_conv(up),
                        ResBlockWeights::from_block(res),
                    )
                })
                .collect(),
            final_conv: ConvWeights::from_conv(&d.final_conv),
        }
    }
}

/// CPU encode remainder after the SEANet boundary: encoder
/// transformer + learned downsample + split RVQ. Owns the
/// transformer/downsample streaming state. `Clone` so a parity
/// harness can run the same tail on CPU-SEANet and GPU-SEANet
/// latents and compare tokens exactly.
#[derive(Clone)]
pub struct MimiEncoderTail {
    cfg: MimiConfig,
    transformer: Transformer,
    downsample: Conv1d,
    quantizer: Arc<SplitRvq>,
}

impl std::fmt::Debug for MimiEncoderTail {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MimiEncoderTail")
            .field("cfg", &self.cfg)
            .field("encode_pos", &self.transformer.position())
            .finish()
    }
}

impl MimiEncoderTail {
    pub(crate) fn new(
        cfg: MimiConfig,
        transformer: Transformer,
        downsample: Conv1d,
        quantizer: Arc<SplitRvq>,
    ) -> Self {
        Self {
            cfg,
            transformer,
            downsample,
            quantizer,
        }
    }

    pub fn config(&self) -> &MimiConfig {
        &self.cfg
    }

    pub fn num_codebooks(&self) -> usize {
        self.quantizer.num_codebooks()
    }

    pub fn reset(&mut self) {
        self.transformer.reset();
        self.downsample.reset();
    }

    /// Boundary latent `[dimension, latent_steps]` (channel-major)
    /// -> `num_codebooks` tokens, advancing streaming state.
    /// Identical math to the back half of
    /// [`crate::MimiEncoder::encode_frame`].
    pub fn encode_seanet_latent(&mut self, latent: &[f32]) -> Vec<u32> {
        let steps = self.cfg.latent_steps_per_frame();
        assert_eq!(
            latent.len(),
            self.cfg.dimension * steps,
            "seanet latent must be [dimension={}, steps={steps}]",
            self.cfg.dimension
        );
        let xs = Seq::from_data(self.cfg.dimension, steps, latent.to_vec());
        let xs = self.transformer.step(&xs);
        let xs = self.downsample.step(&xs);
        debug_assert_eq!(xs.t, 1, "one latent step per frame");
        self.quantizer.encode(&xs.column(0))
    }
}

/// CPU decode head before the SEANet boundary: split RVQ decode +
/// channel-wise upsample + decoder transformer. Owns the
/// upsample/transformer streaming state.
#[derive(Clone)]
pub struct MimiDecoderHead {
    cfg: MimiConfig,
    upsample: ConvTranspose1d,
    transformer: Transformer,
    quantizer: Arc<SplitRvq>,
}

impl std::fmt::Debug for MimiDecoderHead {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MimiDecoderHead")
            .field("cfg", &self.cfg)
            .field("decode_pos", &self.transformer.position())
            .finish()
    }
}

impl MimiDecoderHead {
    pub(crate) fn new(
        cfg: MimiConfig,
        upsample: ConvTranspose1d,
        transformer: Transformer,
        quantizer: Arc<SplitRvq>,
    ) -> Self {
        Self {
            cfg,
            upsample,
            transformer,
            quantizer,
        }
    }

    pub fn config(&self) -> &MimiConfig {
        &self.cfg
    }

    pub fn num_codebooks(&self) -> usize {
        self.quantizer.num_codebooks()
    }

    pub fn reset(&mut self) {
        self.upsample.reset();
        self.transformer.reset();
    }

    /// `num_codebooks` tokens -> boundary latent
    /// `[dimension, latent_steps]` (channel-major), advancing
    /// streaming state. Identical math to the front half of
    /// [`crate::MimiDecoder::decode_frame`].
    pub fn decode_to_seanet_latent(&mut self, tokens: &[u32]) -> Vec<f32> {
        assert_eq!(
            tokens.len(),
            self.quantizer.num_codebooks(),
            "decode_to_seanet_latent expects {} tokens",
            self.quantizer.num_codebooks()
        );
        let latent = self.quantizer.decode(tokens, self.cfg.dimension);
        let xs = Seq::from_data(self.cfg.dimension, 1, latent);
        let xs = self.upsample.step(&xs);
        let xs = self.transformer.step(&xs);
        debug_assert_eq!(xs.t, self.cfg.latent_steps_per_frame());
        xs.data
    }
}
