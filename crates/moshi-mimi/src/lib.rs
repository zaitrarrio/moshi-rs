//! moshi-mimi — the Mimi neural audio codec, CPU f32 reference.
//!
//! Architecture (Kyutai Mimi v0.1, as used by Moshi; independent
//! implementation from the published architecture/config, no Candle,
//! no Burn):
//!
//! ```text
//! encode: 1920 samples @24kHz
//!   -> SEANet encoder (ratios 4,5,6,8; 64..1024 ch)   [512, 2] @25Hz
//!   -> encoder transformer (8L, d512, RoPE, ctx 250)  [512, 2]
//!   -> learned conv downsample x2 (replicate pad)     [512, 1] @12.5Hz
//!   -> split RVQ (1 semantic + 7 acoustic, 2048 bins) 8 tokens
//! decode: 8 tokens -> split RVQ decode -> channel-wise conv-tr
//!   upsample x2 -> decoder transformer -> SEANet decoder
//!   -> 1920 samples
//! ```
//!
//! Streaming state is explicit and separate per direction: conv
//! input tails / transposed-conv output overlaps, transformer KV
//! caches + position. [`Mimi::reset`] clears both directions;
//! `reset_encode`/`reset_decode` clear one. One-shot
//! `encode_oneshot`/`decode_oneshot` run the same modules with fresh
//! state and must agree with frame-by-frame streaming.
//!
//! CPU parallelism: kernels split over output channels/rows/heads
//! on a persistent pool (see `parallel` module); thread count from
//! `MOSHI_MIMI_THREADS` or [`set_threads`], default
//! `available_parallelism` capped at 8. Results are bitwise
//! identical for any thread count.
//!
//! Weights: [`Mimi::load_safetensors`] /
//! [`Mimi::from_safetensors_bytes`] for the released checkpoint
//! (never bundled), [`Mimi::synthetic`] for seeded-noise tests.

mod config;
mod conv;
mod parallel;
mod profile;
mod quantizer;
mod seanet;
mod seq;
mod transformer;
mod weights;

pub use config::MimiConfig;
pub use parallel::{set_threads, threads};
use profile::Stage;
pub use profile::{report as profile_report, reset as profile_reset};
pub use weights::{expected_tensors, parse_safetensors, synthetic_tensors, LoadError, TensorMap};

use conv::{Conv1d, ConvTranspose1d};
use moshi_audio::{MimiCodec, FRAME_SAMPLES};
use quantizer::SplitRvq;
use seanet::{Decoder, Encoder};
use seq::Seq;
use transformer::Transformer;

/// Pad token id in the Moshi audio vocab (2048 codes + pad).
/// Encoding never emits it; decoding treats it (and any token
/// `>= bins`) as a zero embedding contribution.
pub const PAD_TOKEN: u32 = 2048;

pub struct Mimi {
    cfg: MimiConfig,
    encoder: Encoder,
    encoder_transformer: Transformer,
    downsample: Conv1d,
    quantizer: SplitRvq,
    upsample: ConvTranspose1d,
    decoder_transformer: Transformer,
    decoder: Decoder,
}

impl std::fmt::Debug for Mimi {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Mimi")
            .field("cfg", &self.cfg)
            .field("encode_pos", &self.encoder_transformer.position())
            .field("decode_pos", &self.decoder_transformer.position())
            .finish()
    }
}

impl Mimi {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn from_parts(
        cfg: MimiConfig,
        encoder: Encoder,
        encoder_transformer: Transformer,
        downsample: Conv1d,
        quantizer: SplitRvq,
        upsample: ConvTranspose1d,
        decoder_transformer: Transformer,
        decoder: Decoder,
    ) -> Self {
        Self {
            cfg,
            encoder,
            encoder_transformer,
            downsample,
            quantizer,
            upsample,
            decoder_transformer,
            decoder,
        }
    }

    pub fn config(&self) -> &MimiConfig {
        &self.cfg
    }

    pub fn num_codebooks(&self) -> usize {
        self.quantizer.num_codebooks()
    }

    /// Load the released checkpoint (or any safetensors file with
    /// the same tensor tree) from disk. Only the configured
    /// codebooks are materialized.
    pub fn load_safetensors(
        cfg: MimiConfig,
        path: impl AsRef<std::path::Path>,
    ) -> Result<Self, LoadError> {
        let bytes = std::fs::read(path)?;
        Self::from_safetensors_bytes(cfg, &bytes)
    }

    pub fn from_safetensors_bytes(cfg: MimiConfig, bytes: &[u8]) -> Result<Self, LoadError> {
        let map = parse_safetensors(bytes)?;
        weights::build(cfg, &map)
    }

    pub fn from_tensors(cfg: MimiConfig, map: &TensorMap) -> Result<Self, LoadError> {
        weights::build(cfg, map)
    }

    /// Seeded synthetic weights through the same builder as the real
    /// checkpoint. Not a trained codec.
    pub fn synthetic(cfg: MimiConfig, seed: u64) -> Self {
        let map = synthetic_tensors(&cfg, seed);
        weights::build(cfg, &map).expect("synthetic tensors match config")
    }

    pub fn reset_encode(&mut self) {
        self.encoder.reset();
        self.encoder_transformer.reset();
        self.downsample.reset();
    }

    pub fn reset_decode(&mut self) {
        self.upsample.reset();
        self.decoder_transformer.reset();
        self.decoder.reset();
    }

    pub fn reset(&mut self) {
        self.reset_encode();
        self.reset_decode();
    }

    /// Encode one 80 ms frame (1920 samples) to `num_codebooks`
    /// tokens, advancing encode state.
    pub fn encode_frame(&mut self, pcm: &[f32]) -> Vec<u32> {
        assert_eq!(
            pcm.len(),
            FRAME_SAMPLES,
            "encode_frame expects {FRAME_SAMPLES} samples"
        );
        let xs = Seq::from_data(1, FRAME_SAMPLES, pcm.to_vec());
        let xs = profile::time(Stage::EncSeanet, || self.encoder.step(&xs));
        let xs = profile::time(Stage::EncTransformer, || self.encoder_transformer.step(&xs));
        let xs = profile::time(Stage::EncDownsample, || self.downsample.step(&xs));
        debug_assert_eq!(xs.t, 1, "one latent step per frame");
        profile::time(Stage::EncRvq, || self.quantizer.encode(&xs.column(0)))
    }

    /// Decode `num_codebooks` tokens to one 80 ms frame, advancing
    /// decode state.
    pub fn decode_frame(&mut self, tokens: &[u32]) -> Vec<f32> {
        assert_eq!(
            tokens.len(),
            self.num_codebooks(),
            "decode_frame expects {} tokens",
            self.num_codebooks()
        );
        let latent = profile::time(Stage::DecRvq, || {
            self.quantizer.decode(tokens, self.cfg.dimension)
        });
        let xs = Seq::from_data(self.cfg.dimension, 1, latent);
        let xs = profile::time(Stage::DecUpsample, || self.upsample.step(&xs));
        let xs = profile::time(Stage::DecTransformer, || self.decoder_transformer.step(&xs));
        let xs = profile::time(Stage::DecSeanet, || self.decoder.step(&xs));
        debug_assert_eq!(xs.t, FRAME_SAMPLES);
        xs.data
    }

    /// One-shot encode of a whole number of frames from fresh state;
    /// does not touch streaming state. Returns one token vector per
    /// frame.
    pub fn encode_oneshot(&self, pcm: &[f32]) -> Vec<Vec<u32>> {
        assert_eq!(pcm.len() % FRAME_SAMPLES, 0);
        let xs = Seq::from_data(1, pcm.len(), pcm.to_vec());
        let xs = self.encoder.forward(&xs);
        let xs = self.encoder_transformer.forward(&xs);
        let xs = self.downsample.forward(&xs);
        (0..xs.t)
            .map(|t| self.quantizer.encode(&xs.column(t)))
            .collect()
    }

    /// One-shot decode of per-frame token vectors from fresh state;
    /// does not touch streaming state.
    pub fn decode_oneshot(&self, frames: &[Vec<u32>]) -> Vec<f32> {
        if frames.is_empty() {
            return Vec::new();
        }
        let mut latent = Seq::zeros(self.cfg.dimension, frames.len());
        for (t, tokens) in frames.iter().enumerate() {
            assert_eq!(tokens.len(), self.num_codebooks());
            let col = self.quantizer.decode(tokens, self.cfg.dimension);
            latent.set_column(t, &col);
        }
        let xs = self.upsample.forward(&latent);
        let xs = self.decoder_transformer.forward(&xs);
        let xs = self.decoder.forward(&xs);
        debug_assert_eq!(xs.t, frames.len() * FRAME_SAMPLES);
        xs.data
    }

    /// Pre-quantizer latent for one frame (streaming, advances
    /// encode state): the `[dimension]` column the RVQ sees.
    /// Useful for parity debugging.
    pub fn encode_latent_frame(&mut self, pcm: &[f32]) -> Vec<f32> {
        assert_eq!(pcm.len(), FRAME_SAMPLES);
        let xs = Seq::from_data(1, FRAME_SAMPLES, pcm.to_vec());
        let xs = self.encoder.step(&xs);
        let xs = self.encoder_transformer.step(&xs);
        let xs = self.downsample.step(&xs);
        xs.column(0)
    }
}

impl MimiCodec for Mimi {
    fn num_codebooks(&self) -> usize {
        Mimi::num_codebooks(self)
    }

    fn encode_frame(&mut self, pcm: &[f32]) -> Vec<u32> {
        // Trait contract is frame-shaped; pad/truncate defensively
        // rather than panic in the duplex loop.
        if pcm.len() == FRAME_SAMPLES {
            Mimi::encode_frame(self, pcm)
        } else {
            let mut frame = vec![0.0; FRAME_SAMPLES];
            let n = pcm.len().min(FRAME_SAMPLES);
            frame[..n].copy_from_slice(&pcm[..n]);
            Mimi::encode_frame(self, &frame)
        }
    }

    fn decode_frame(&mut self, tokens: &[u32]) -> Vec<f32> {
        if tokens.len() == self.num_codebooks() {
            Mimi::decode_frame(self, tokens)
        } else {
            let mut padded = vec![PAD_TOKEN; self.num_codebooks()];
            let n = tokens.len().min(padded.len());
            padded[..n].copy_from_slice(&tokens[..n]);
            Mimi::decode_frame(self, &padded)
        }
    }

    fn reset(&mut self) {
        Mimi::reset(self)
    }
}
