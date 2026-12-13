//! Duplex engine interface and the tiny synthetic CPU engine.
//!
//! [`TinyDuplexEngine`] runs the real Moshi *shape* of computation —
//! multi-stream embedding sum (text + own audio + user audio), temporal
//! transformer with KV ring, text sampling, depth transformer walking
//! the codebooks with state carried slice-to-slice, acoustic delay
//! alignment — but with seeded synthetic weights and stub tokenization
//! / synthesis in place of Mimi. It produces deterministic noise-shaped
//! audio, **not speech**. Its purpose is exercising the streaming
//! plumbing end-to-end (causality, reset, frame timing) before real
//! weights and backends land.

use crate::config::MoshiConfig;
use crate::cpu::{matvec, rms_norm, transformer_block_forward, BlockWeights};
use crate::kv::KvRingCache;
use crate::sampling::{sample, Rng, SamplingParams};
use crate::stream::StreamAligner;

/// Samples in one 80 ms frame at 24 kHz.
pub const FRAME_SAMPLES: usize = 1920;

/// Output of one duplex frame step.
#[derive(Debug, Clone, PartialEq)]
pub struct FrameOut {
    /// Own-voice PCM at 24 kHz, same length as the input frame
    /// (1920 samples for a standard 80 ms frame).
    pub pcm: Vec<f32>,
    /// Inner-monologue text token sampled this frame, if any
    /// (`None` when the pad token was sampled).
    pub text_token: Option<u32>,
    /// Own-voice audio tokens for this frame, delay-aligned
    /// (semantic current, acoustic delayed; pad until the line fills).
    pub audio_tokens: Vec<u32>,
}

/// A full-duplex speech engine: consume one 80 ms user frame, emit one
/// 80 ms own-voice frame. Causal and stateful; [`Self::reset`] starts
/// a new conversation.
pub trait DuplexEngine {
    fn push_frame(&mut self, pcm_24k_80ms: &[f32]) -> FrameOut;
    fn reset(&mut self);
}

/// Optional cascaded re-voicing: render inner-monologue text through a
/// separate TTS (e.g. Chatterbox Nano) instead of Moshi's own voice.
///
/// This **breaks duplex**: a cascaded TTS cannot barge in or be
/// interrupted mid-frame the way the native audio stream can, and adds
/// its own latency. It exists as an explicitly opt-in alternative voice
/// path, never as part of the duplex loop.
#[cfg(feature = "revoice")]
pub trait RevoiceEngine {
    /// Synthesize 24 kHz PCM for `text`.
    fn synthesize(&mut self, text: &str) -> Vec<f32>;
    fn reset(&mut self);
}

struct DepthSlice {
    emb: Vec<f32>,       // [in_vocab, depth_d]
    linear_in: Vec<f32>, // [depth_d, temporal_d]
    blocks: Vec<BlockWeights>,
    linear_out: Vec<f32>, // [audio_vocab-1, depth_d]
}

fn synth_matrix(rng: &mut Rng, rows: usize, cols: usize) -> Vec<f32> {
    let scale = 1.0 / (cols as f32).sqrt();
    (0..rows * cols)
        .map(|_| rng.next_signed() * scale)
        .collect()
}

fn synth_block(rng: &mut Rng, d: usize, ff: usize) -> BlockWeights {
    BlockWeights {
        attn_norm: vec![1.0; d],
        wq: synth_matrix(rng, d, d),
        wk: synth_matrix(rng, d, d),
        wv: synth_matrix(rng, d, d),
        wo: synth_matrix(rng, d, d),
        ffn_norm: vec![1.0; d],
        w_gate: synth_matrix(rng, ff, d),
        w_up: synth_matrix(rng, ff, d),
        w_down: synth_matrix(rng, d, ff),
    }
}

/// Deterministic synthetic-weight duplex engine. See module docs.
pub struct TinyDuplexEngine {
    config: MoshiConfig,
    seed: u64,
    // Weights (immutable after construction).
    text_emb: Vec<f32>,
    audio_embs: Vec<Vec<f32>>, // 2*codebooks: own first, then user
    temporal_blocks: Vec<BlockWeights>,
    out_norm: Vec<f32>,
    text_head: Vec<f32>,
    depth_slices: Vec<DepthSlice>,
    // Streaming state (cleared by reset).
    temporal_kv: KvRingCache,
    aligner: StreamAligner,
    prev_own_tokens: Vec<u32>,
    prev_text_token: u32,
    position: usize,
    rng: Rng,
    synth_phase: f32,
    sampling: SamplingParams,
}

impl TinyDuplexEngine {
    /// Build with seeded synthetic weights for `config`.
    ///
    /// # Panics
    /// If the config is full-size: this engine materializes dense f32
    /// weights, so it refuses configs beyond test scale rather than
    /// attempting a multi-gigabyte allocation. Use
    /// [`MoshiConfig::tiny`] (or similarly small) here; real Moshika /
    /// Moshiko weights belong to the backend crates.
    pub fn new(config: MoshiConfig) -> Self {
        assert!(
            config.temporal.d_model <= 512 && config.depth.d_model <= 512,
            "TinyDuplexEngine is synthetic/test-scale only (d_model <= 512); \
             got temporal d={} depth d={}",
            config.temporal.d_model,
            config.depth.d_model
        );
        let seed = 0x6d6f_7368_695f_7273; // "moshi_rs"
        let mut rng = Rng::new(seed);
        let d = config.temporal.d_model;
        let dd = config.depth.d_model;
        let cb = config.audio_codebooks;

        let text_emb = synth_matrix(&mut rng, config.text_in_vocab, d);
        let audio_embs = (0..2 * cb)
            .map(|_| synth_matrix(&mut rng, config.audio_vocab, d))
            .collect();
        let temporal_blocks = (0..config.temporal.num_layers)
            .map(|_| synth_block(&mut rng, d, config.temporal.dim_feedforward))
            .collect();
        let text_head = synth_matrix(&mut rng, config.text_out_vocab, d);
        let depth_slices = (0..cb)
            .map(|s| {
                let in_vocab = if s == 0 {
                    config.text_in_vocab
                } else {
                    config.audio_vocab
                };
                DepthSlice {
                    emb: synth_matrix(&mut rng, in_vocab, dd),
                    linear_in: synth_matrix(&mut rng, dd, d),
                    blocks: (0..config.depth.num_layers)
                        .map(|_| synth_block(&mut rng, dd, config.depth.dim_feedforward))
                        .collect(),
                    linear_out: synth_matrix(&mut rng, config.audio_vocab - 1, dd),
                }
            })
            .collect();

        Self {
            config,
            seed,
            text_emb,
            audio_embs,
            temporal_blocks,
            out_norm: vec![1.0; d],
            text_head,
            depth_slices,
            temporal_kv: KvRingCache::new(config.temporal.num_layers, config.temporal.context, d),
            aligner: StreamAligner::new(
                cb,
                config.acoustic_delay_frames,
                config.audio_pad(),
                config.text_pad(),
            ),
            prev_own_tokens: vec![config.audio_pad(); cb],
            prev_text_token: config.text_pad(),
            position: 0,
            rng: Rng::new(seed ^ 0x5eed),
            synth_phase: 0.0,
            sampling: SamplingParams { temperature: 0.8, top_k: 0, top_p: 0.95 },
        }
    }

    /// Set sampling parameters for text + audio token sampling.
    pub fn set_sampling(&mut self, temperature: f32, top_k: usize) {
        self.sampling.temperature = temperature.clamp(0.0, 2.0);
        self.sampling.top_k = top_k;
    }

    pub fn sampling(&self) -> SamplingParams { self.sampling }

    /// Engine with [`MoshiConfig::tiny`].
    pub fn tiny() -> Self {
        Self::new(MoshiConfig::tiny())
    }

    pub fn config(&self) -> &MoshiConfig {
        &self.config
    }

    /// Frames processed since construction/reset.
    pub fn position(&self) -> usize {
        self.position
    }

    /// Stub user tokenization (NOT Mimi): per-codebook energy /
    /// zero-crossing of a frame segment, hashed into the vocab.
    /// Deterministic and input-sensitive, which is all the plumbing
    /// tests need.
    fn stub_encode_user(&self, pcm: &[f32]) -> Vec<u32> {
        let cb = self.config.audio_codebooks;
        let vocab = (self.config.audio_vocab - 1) as u32; // exclude pad
        (0..cb)
            .map(|i| {
                if pcm.is_empty() {
                    return 0;
                }
                let start = i * pcm.len() / cb;
                let end = ((i + 1) * pcm.len() / cb).max(start + 1).min(pcm.len());
                let seg = &pcm[start..end];
                let energy: f32 = seg.iter().map(|x| x * x).sum::<f32>() / seg.len() as f32;
                let zc = seg
                    .windows(2)
                    .filter(|w| (w[0] < 0.0) != (w[1] < 0.0))
                    .count();
                let h = (energy.sqrt() * 997.0) as u32 ^ (zc as u32).wrapping_mul(131);
                h % vocab
            })
            .collect()
    }

    /// Stub synthesis (NOT Mimi decode): sum of per-codebook sinusoids
    /// whose frequencies derive from the tokens; pad codebooks are
    /// silent. Phase is continuous across frames.
    fn stub_synthesize(&mut self, tokens: &[u32], n: usize) -> Vec<f32> {
        let pad = self.config.audio_pad();
        let mut out = vec![0.0f32; n];
        let active: Vec<(usize, u32)> = tokens
            .iter()
            .copied()
            .enumerate()
            .filter(|(_, t)| *t != pad)
            .collect();
        if active.is_empty() {
            self.synth_phase = 0.0;
            return out;
        }
        let amp = 0.3 / active.len() as f32;
        for (i, sample) in out.iter_mut().enumerate() {
            let t = self.synth_phase + i as f32 / 24_000.0;
            let env = ((i + 1) as f32 / n as f32 * std::f32::consts::PI).sin();
            let mut s = 0.0;
            for &(cb, tok) in &active {
                let freq = 80.0 + ((tok.wrapping_mul(37 + cb as u32 * 17)) % 400) as f32;
                s += (2.0 * std::f32::consts::PI * freq * t).sin();
            }
            *sample = (amp * env * s).clamp(-1.0, 1.0);
        }
        self.synth_phase += n as f32 / 24_000.0;
        out
    }
}

impl TinyDuplexEngine {
    /// Token-level step: real codec tokens in, own-voice tokens out.
    /// This is the seam the browser app uses (Mimi encode -> tiny
    /// engine -> Mimi decode). User tokens are clamped into this
    /// engine's synthetic vocab (`token % (audio_vocab-1)`, pad
    /// preserved) because the tiny config's vocab (256) is smaller
    /// than real Mimi's 2048 codes — labelled synthetic-brain glue,
    /// not a property of the real model. Returned `pcm` is the stub
    /// synthesis; callers with a real codec decode `audio_tokens`
    /// themselves and ignore it.
    pub fn push_tokens(&mut self, user_tokens: &[u32]) -> FrameOut {
        let cb = self.config.audio_codebooks;
        let vocab = (self.config.audio_vocab - 1) as u32;
        let pad = self.config.audio_pad();
        let mapped: Vec<u32> = (0..cb)
            .map(|i| match user_tokens.get(i) {
                Some(&t) if t >= 2048 => pad,
                Some(&t) => t % vocab,
                None => pad,
            })
            .collect();
        self.step(&mapped, FRAME_SAMPLES)
    }

    fn step(&mut self, user_tokens: &[u32], out_len: usize) -> FrameOut {
        let cfg = self.config;
        let d = cfg.temporal.d_model;
        let cb = cfg.audio_codebooks;

        // 1. User tokens, delay-aligned; own previous tokens likewise
        //    were aligned when generated. Embed text + own + user sum.
        let user_tokens = user_tokens.to_vec();
        let user_aligned = self.aligner.align_user(&user_tokens);
        let mut x = vec![0.0f32; d];
        let add_emb = |emb: &[f32], token: u32, dim: usize, x: &mut [f32]| {
            let row = &emb[(token as usize) * dim..(token as usize + 1) * dim];
            for (a, b) in x.iter_mut().zip(row) {
                *a += b;
            }
        };
        add_emb(&self.text_emb, self.prev_text_token, d, &mut x);
        for (i, &user_tok) in user_aligned.iter().enumerate() {
            add_emb(&self.audio_embs[i], self.prev_own_tokens[i], d, &mut x);
            add_emb(&self.audio_embs[cb + i], user_tok, d, &mut x);
        }

        // 2. Temporal transformer (RoPE, KV ring).
        for (layer, block) in self.temporal_blocks.iter().enumerate() {
            x = transformer_block_forward(
                &x,
                block,
                &cfg.temporal,
                &mut self.temporal_kv,
                layer,
                self.position,
                true,
            );
        }

        // 3. Sample inner-monologue text token (pad excluded).
        let normed = rms_norm(&x, &self.out_norm, 1e-8);
        let text_logits = matvec(&self.text_head, cfg.text_out_vocab, d, &normed);
        let text_vocab = cfg.text_out_vocab.min(cfg.text_in_vocab - 1);
        let text_token = sample(
            &text_logits[..text_vocab],
            self.sampling,
            &mut self.rng,
        );

        // 4. Depth transformer over codebooks: fresh KV per frame,
        //    state carried slice-to-slice (upstream copy_state), no
        //    RoPE. Slice 0 conditions on the text token, later slices
        //    on the previous codebook's token.
        let mut depth_kv =
            KvRingCache::new(cfg.depth.num_layers, cfg.depth.context, cfg.depth.d_model);
        let mut own_tokens = Vec::with_capacity(cb);
        let mut prev_token = text_token;
        for (s, slice) in self.depth_slices.iter().enumerate() {
            let mut h = matvec(&slice.linear_in, cfg.depth.d_model, d, &x);
            let emb_row = &slice.emb[(prev_token as usize) * cfg.depth.d_model
                ..(prev_token as usize + 1) * cfg.depth.d_model];
            for (a, b) in h.iter_mut().zip(emb_row) {
                *a += b;
            }
            for (layer, block) in slice.blocks.iter().enumerate() {
                h = transformer_block_forward(
                    &h,
                    block,
                    &cfg.depth,
                    &mut depth_kv,
                    layer,
                    s,
                    false,
                );
            }
            let logits = matvec(
                &slice.linear_out,
                cfg.audio_vocab - 1,
                cfg.depth.d_model,
                &h,
            );
            let tok = sample(
                &logits,
                self.sampling,
                &mut self.rng,
            );
            own_tokens.push(tok);
            prev_token = tok;
        }

        // 5. Delay-align own tokens for output/feedback, synthesize.
        let aligned_own = self.aligner.align_own(&own_tokens);
        let pcm = self.stub_synthesize(&aligned_own, out_len);

        self.prev_own_tokens = aligned_own.clone();
        // Advance the aligner's text-feedback line (its return is the
        // token embedded *this* frame); next frame embeds the token
        // just sampled.
        let _ = self.aligner.push_text_feedback(text_token);
        self.prev_text_token = text_token;
        self.position += 1;

        FrameOut {
            pcm,
            text_token: Some(text_token),
            audio_tokens: aligned_own,
        }
    }
}

impl DuplexEngine for TinyDuplexEngine {
    fn push_frame(&mut self, pcm_24k_80ms: &[f32]) -> FrameOut {
        let out_len = if pcm_24k_80ms.is_empty() {
            FRAME_SAMPLES
        } else {
            pcm_24k_80ms.len()
        };
        let user_tokens = self.stub_encode_user(pcm_24k_80ms);
        self.step(&user_tokens, out_len)
    }

    fn reset(&mut self) {
        self.temporal_kv.clear();
        self.aligner.reset();
        self.prev_own_tokens = vec![self.config.audio_pad(); self.config.audio_codebooks];
        self.prev_text_token = self.config.text_pad();
        self.position = 0;
        self.rng = Rng::new(self.seed ^ 0x5eed);
        self.synth_phase = 0.0;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn frame(freq: f32) -> Vec<f32> {
        (0..FRAME_SAMPLES)
            .map(|i| 0.5 * (2.0 * std::f32::consts::PI * freq * i as f32 / 24_000.0).sin())
            .collect()
    }

    #[test]
    fn push_frame_shapes_and_tokens() {
        let mut e = TinyDuplexEngine::tiny();
        let out = e.push_frame(&frame(220.0));
        assert_eq!(out.pcm.len(), FRAME_SAMPLES);
        assert_eq!(out.audio_tokens.len(), 8);
        // First frame: acoustic codebooks still pad (delay line).
        assert!(out.audio_tokens[1..]
            .iter()
            .all(|&t| t == MoshiConfig::tiny().audio_pad()));
        assert!(out.text_token.is_some());
        assert!(out.pcm.iter().all(|x| x.is_finite() && x.abs() <= 1.0));
        let out2 = e.push_frame(&frame(220.0));
        // Acoustic delay is 2 frames (upstream default): still pad.
        assert!(out2.audio_tokens[1..]
            .iter()
            .all(|&t| t == MoshiConfig::tiny().audio_pad()));
        let out3 = e.push_frame(&frame(220.0));
        // Third frame: acoustic tokens have arrived (not pad).
        assert!(out3.audio_tokens[1..]
            .iter()
            .all(|&t| t != MoshiConfig::tiny().audio_pad()));
        assert_eq!(e.position(), 3);
    }

    #[test]
    fn deterministic_and_reset_reproduces() {
        let input = frame(330.0);
        let mut a = TinyDuplexEngine::tiny();
        let mut b = TinyDuplexEngine::tiny();
        let outs_a: Vec<FrameOut> = (0..5).map(|_| a.push_frame(&input)).collect();
        let outs_b: Vec<FrameOut> = (0..5).map(|_| b.push_frame(&input)).collect();
        assert_eq!(outs_a, outs_b);
        a.reset();
        assert_eq!(a.position(), 0);
        let again: Vec<FrameOut> = (0..5).map(|_| a.push_frame(&input)).collect();
        assert_eq!(outs_a, again);
    }

    #[test]
    fn stateful_and_input_sensitive() {
        let mut a = TinyDuplexEngine::tiny();
        let first = a.push_frame(&frame(220.0));
        let second = a.push_frame(&frame(220.0));
        // Same input, different state -> different output tokens.
        assert_ne!(first.audio_tokens, second.audio_tokens);
        // Different input -> (almost surely) different trajectory.
        let mut b = TinyDuplexEngine::tiny();
        let other = b.push_frame(&vec![0.0; FRAME_SAMPLES]);
        assert_ne!(first.text_token, other.text_token);
    }

    #[test]
    fn long_run_wraps_kv_context() {
        // Tiny temporal context is 64; run past it.
        let mut e = TinyDuplexEngine::tiny();
        let input = frame(440.0);
        for _ in 0..80 {
            let out = e.push_frame(&input);
            assert!(out.pcm.iter().all(|x| x.is_finite()));
        }
        assert_eq!(e.position(), 80);
    }

    #[test]
    #[should_panic(expected = "synthetic/test-scale only")]
    fn refuses_full_size_config() {
        let _ = TinyDuplexEngine::new(MoshiConfig::moshika());
    }
}
