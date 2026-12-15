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
//! on persistent per-direction pools (encode and decode dispatch
//! concurrently; see `parallel` module). Thread counts from
//! `MOSHI_MIMI_ENC_THREADS`/`MOSHI_MIMI_DEC_THREADS` (each falling
//! back to legacy `MOSHI_MIMI_THREADS`, else a split of
//! `available_parallelism` between the directions) or
//! [`set_encode_threads`]/[`set_decode_threads`]/[`set_threads`].
//! Results are bitwise identical for any thread counts.
//!
//! Weights: [`Mimi::load_safetensors`] /
//! [`Mimi::from_safetensors_bytes`] for the released checkpoint
//! (never bundled), [`Mimi::synthetic`] for seeded-noise tests.

mod config;
mod conv;
mod hybrid;
mod parallel;
mod profile;
mod quantizer;
mod seanet;
mod seq;
mod transformer;
mod weights;

pub use config::MimiConfig;
pub use parallel::{
    decode_threads, encode_threads, set_decode_threads, set_encode_threads, set_threads,
    spin_iterations, threads,
};
pub use hybrid::{
    ConvTrWeights, ConvWeights, DecoderSeanetWeights, EncoderSeanetWeights, MimiDecoderHead,
    MimiEncoderTail, ResBlockWeights,
};
use profile::Stage;
pub use profile::{report as profile_report, reset as profile_reset};
pub use weights::{expected_tensors, parse_safetensors, synthetic_tensors, LoadError, TensorMap};

use std::sync::Arc;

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
        encode_frame_parts(
            &mut self.encoder,
            &mut self.encoder_transformer,
            &mut self.downsample,
            &self.quantizer,
            pcm,
        )
    }

    /// Decode `num_codebooks` tokens to one 80 ms frame, advancing
    /// decode state.
    pub fn decode_frame(&mut self, tokens: &[u32]) -> Vec<f32> {
        decode_frame_parts(
            &mut self.upsample,
            &mut self.decoder_transformer,
            &mut self.decoder,
            &self.quantizer,
            self.cfg.dimension,
            tokens,
        )
    }

    /// Split into independently owned encode/decode halves for
    /// pipelined use (decode of frame N on a worker thread while
    /// frame N+1 encodes on the main thread). The halves share the
    /// split RVQ through an `Arc` — quantizer encode/decode are
    /// `&self` and read-only, so no locking is involved. Streaming
    /// state carries over exactly as-is; results are identical to
    /// the unsplit codec frame for frame.
    ///
    /// Thread sizing: each half dispatches into its own pool
    /// (encode / decode), so the halves' kernels run truly
    /// concurrently instead of serializing on one dispatch lock.
    /// Size the pools so enc + dec fits the core count alongside
    /// any other concurrent thread — e.g. on an 8-vCPU host where
    /// the session thread is the encode caller and also runs the
    /// LM step, `MOSHI_MIMI_ENC_THREADS=3` +
    /// `MOSHI_MIMI_DEC_THREADS=4` leaves a core spare (decode is
    /// larger because it also overlaps the step). The legacy
    /// `MOSHI_MIMI_THREADS` now sizes EACH direction, so leaving
    /// it at 7 would oversubscribe that host 7+7.
    pub fn split(self) -> (MimiEncoder, MimiDecoder) {
        let quantizer = Arc::new(self.quantizer);
        (
            MimiEncoder {
                cfg: self.cfg.clone(),
                encoder: self.encoder,
                encoder_transformer: self.encoder_transformer,
                downsample: self.downsample,
                quantizer: quantizer.clone(),
            },
            MimiDecoder {
                cfg: self.cfg,
                upsample: self.upsample,
                decoder_transformer: self.decoder_transformer,
                decoder: self.decoder,
                quantizer,
            },
        )
    }

    /// One-shot encode of a whole number of frames from fresh state;
    /// does not touch streaming state. Returns one token vector per
    /// frame.
    pub fn encode_oneshot(&self, pcm: &[f32]) -> Vec<Vec<u32>> {
        parallel::with_direction(parallel::Direction::Encode, || {
            self.encode_oneshot_inner(pcm)
        })
    }

    fn encode_oneshot_inner(&self, pcm: &[f32]) -> Vec<Vec<u32>> {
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
        parallel::with_direction(parallel::Direction::Decode, || {
            self.decode_oneshot_inner(frames)
        })
    }

    fn decode_oneshot_inner(&self, frames: &[Vec<u32>]) -> Vec<f32> {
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
        parallel::with_direction(parallel::Direction::Encode, || {
            self.encode_latent_frame_inner(pcm)
        })
    }

    fn encode_latent_frame_inner(&mut self, pcm: &[f32]) -> Vec<f32> {
        assert_eq!(pcm.len(), FRAME_SAMPLES);
        let xs = Seq::from_data(1, FRAME_SAMPLES, pcm.to_vec());
        let xs = self.encoder.step(&xs);
        let xs = self.encoder_transformer.step(&xs);
        let xs = self.downsample.step(&xs);
        xs.column(0)
    }
}

fn encode_frame_parts(
    encoder: &mut Encoder,
    encoder_transformer: &mut Transformer,
    downsample: &mut Conv1d,
    quantizer: &SplitRvq,
    pcm: &[f32],
) -> Vec<u32> {
    parallel::with_direction(parallel::Direction::Encode, || {
        encode_frame_parts_inner(encoder, encoder_transformer, downsample, quantizer, pcm)
    })
}

fn encode_frame_parts_inner(
    encoder: &mut Encoder,
    encoder_transformer: &mut Transformer,
    downsample: &mut Conv1d,
    quantizer: &SplitRvq,
    pcm: &[f32],
) -> Vec<u32> {
    assert_eq!(
        pcm.len(),
        FRAME_SAMPLES,
        "encode_frame expects {FRAME_SAMPLES} samples"
    );
    let xs = Seq::from_data(1, FRAME_SAMPLES, pcm.to_vec());
    let xs = profile::time(Stage::EncSeanet, || encoder.step(&xs));
    let xs = profile::time(Stage::EncTransformer, || encoder_transformer.step(&xs));
    let xs = profile::time(Stage::EncDownsample, || downsample.step(&xs));
    debug_assert_eq!(xs.t, 1, "one latent step per frame");
    profile::time(Stage::EncRvq, || quantizer.encode(&xs.column(0)))
}

fn decode_frame_parts(
    upsample: &mut ConvTranspose1d,
    decoder_transformer: &mut Transformer,
    decoder: &mut Decoder,
    quantizer: &SplitRvq,
    dimension: usize,
    tokens: &[u32],
) -> Vec<f32> {
    parallel::with_direction(parallel::Direction::Decode, || {
        decode_frame_parts_inner(
            upsample,
            decoder_transformer,
            decoder,
            quantizer,
            dimension,
            tokens,
        )
    })
}

fn decode_frame_parts_inner(
    upsample: &mut ConvTranspose1d,
    decoder_transformer: &mut Transformer,
    decoder: &mut Decoder,
    quantizer: &SplitRvq,
    dimension: usize,
    tokens: &[u32],
) -> Vec<f32> {
    assert_eq!(
        tokens.len(),
        quantizer.num_codebooks(),
        "decode_frame expects {} tokens",
        quantizer.num_codebooks()
    );
    let latent = profile::time(Stage::DecRvq, || quantizer.decode(tokens, dimension));
    let xs = Seq::from_data(dimension, 1, latent);
    let xs = profile::time(Stage::DecUpsample, || upsample.step(&xs));
    let xs = profile::time(Stage::DecTransformer, || decoder_transformer.step(&xs));
    let xs = profile::time(Stage::DecSeanet, || decoder.step(&xs));
    debug_assert_eq!(xs.t, FRAME_SAMPLES);
    xs.data
}

/// Encode half of a [`Mimi::split`]: SEANet encoder + encoder
/// transformer + downsample + shared quantizer. Owns the encode
/// streaming state; `Send` so it can live on a different thread
/// from the [`MimiDecoder`].
pub struct MimiEncoder {
    cfg: MimiConfig,
    encoder: Encoder,
    encoder_transformer: Transformer,
    downsample: Conv1d,
    quantizer: Arc<SplitRvq>,
}

impl std::fmt::Debug for MimiEncoder {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MimiEncoder")
            .field("cfg", &self.cfg)
            .field("encode_pos", &self.encoder_transformer.position())
            .finish()
    }
}

impl MimiEncoder {
    pub fn config(&self) -> &MimiConfig {
        &self.cfg
    }

    pub fn num_codebooks(&self) -> usize {
        self.quantizer.num_codebooks()
    }

    pub fn reset(&mut self) {
        self.encoder.reset();
        self.encoder_transformer.reset();
        self.downsample.reset();
    }

    /// Encode one 80 ms frame to `num_codebooks` tokens, advancing
    /// encode state. Identical to [`Mimi::encode_frame`].
    pub fn encode_frame(&mut self, pcm: &[f32]) -> Vec<u32> {
        encode_frame_parts(
            &mut self.encoder,
            &mut self.encoder_transformer,
            &mut self.downsample,
            &self.quantizer,
            pcm,
        )
    }
}

impl MimiEncoder {
    /// SEANet-only encode: one frame -> boundary latent
    /// `[dimension, latent_steps]` (channel-major), advancing only
    /// the SEANet streaming state. Parity reference for an external
    /// (GPU) SEANet; pair with [`MimiEncoderTail`] via
    /// [`MimiEncoder::into_hybrid`] for the full encode.
    pub fn encode_seanet_frame(&mut self, pcm: &[f32]) -> Vec<f32> {
        assert_eq!(pcm.len(), FRAME_SAMPLES);
        let xs = Seq::from_data(1, FRAME_SAMPLES, pcm.to_vec());
        self.encoder.step(&xs).data
    }

    /// Split into exported SEANet weights (for an external/GPU
    /// executor) + the CPU tail (transformer + downsample + RVQ).
    /// Streaming state: the tail keeps the transformer/downsample
    /// state as-is; the SEANet conv state is NOT carried into the
    /// export (weights only) — split before streaming, or reset
    /// both sides, for exact continuity.
    pub fn into_hybrid(self) -> (EncoderSeanetWeights, MimiEncoderTail) {
        let weights = EncoderSeanetWeights::from_encoder(&self.encoder);
        let tail = MimiEncoderTail::new(
            self.cfg,
            self.encoder_transformer,
            self.downsample,
            self.quantizer,
        );
        (weights, tail)
    }
}

/// Decode half of a [`Mimi::split`]: shared quantizer + upsample +
/// decoder transformer + SEANet decoder. Owns the decode streaming
/// state; `Send` so it can run on a worker thread.
pub struct MimiDecoder {
    cfg: MimiConfig,
    upsample: ConvTranspose1d,
    decoder_transformer: Transformer,
    decoder: Decoder,
    quantizer: Arc<SplitRvq>,
}

impl std::fmt::Debug for MimiDecoder {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MimiDecoder")
            .field("cfg", &self.cfg)
            .field("decode_pos", &self.decoder_transformer.position())
            .finish()
    }
}

impl MimiDecoder {
    pub fn config(&self) -> &MimiConfig {
        &self.cfg
    }

    pub fn num_codebooks(&self) -> usize {
        self.quantizer.num_codebooks()
    }

    pub fn reset(&mut self) {
        self.upsample.reset();
        self.decoder_transformer.reset();
        self.decoder.reset();
    }

    /// Decode `num_codebooks` tokens to one 80 ms frame, advancing
    /// decode state. Identical to [`Mimi::decode_frame`].
    pub fn decode_frame(&mut self, tokens: &[u32]) -> Vec<f32> {
        decode_frame_parts(
            &mut self.upsample,
            &mut self.decoder_transformer,
            &mut self.decoder,
            &self.quantizer,
            self.cfg.dimension,
            tokens,
        )
    }
}

impl MimiDecoder {
    /// SEANet-only decode: boundary latent
    /// `[dimension, latent_steps]` (channel-major) -> one frame,
    /// advancing only the SEANet streaming state. Parity reference
    /// for an external (GPU) SEANet.
    pub fn decode_seanet_frame(&mut self, latent: &[f32]) -> Vec<f32> {
        let steps = self.cfg.latent_steps_per_frame();
        assert_eq!(latent.len(), self.cfg.dimension * steps);
        let xs = Seq::from_data(self.cfg.dimension, steps, latent.to_vec());
        self.decoder.step(&xs).data
    }

    /// Split into exported SEANet weights (for an external/GPU
    /// executor) + the CPU head (RVQ + upsample + transformer).
    /// Same streaming-state caveat as
    /// [`MimiEncoder::into_hybrid`]: SEANet conv state is not
    /// carried into the export.
    pub fn into_hybrid(self) -> (DecoderSeanetWeights, MimiDecoderHead) {
        let weights = DecoderSeanetWeights::from_decoder(&self.decoder);
        let head = MimiDecoderHead::new(
            self.cfg,
            self.upsample,
            self.decoder_transformer,
            self.quantizer,
        );
        (weights, head)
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
