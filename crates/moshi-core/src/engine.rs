//! Duplex engine interface and the tiny synthetic CPU engine.
//!
//! [`TinyDuplexEngine`] runs the exact [`crate::model::MoshiModel`]
//! step logic (17-stream embed-sum, temporal transformer, out-norm,
//! depformer, upstream delay timeline) at tiny config with seeded
//! dense synthetic weights and stub tokenization/synthesis in place
//! of Mimi. It produces deterministic noise-shaped audio, **not
//! speech**. Real weights run through `MoshiModel<GgufWeights<..>>`
//! (see `moshi-cli step`).

use crate::config::MoshiConfig;
use crate::model::{DenseWeights, MoshiModel};
use crate::sampling::{Rng, SamplingParams};

/// Samples in one 80 ms frame at 24 kHz.
pub const FRAME_SAMPLES: usize = 1920;

/// Output of one duplex frame step.
#[derive(Debug, Clone, PartialEq)]
pub struct FrameOut {
    /// Own-voice PCM at 24 kHz, same length as the input frame
    /// (1920 samples for a standard 80 ms frame).
    pub pcm: Vec<f32>,
    /// Inner-monologue text token sampled this frame, if any
    /// (`None` when the text pad token, id 3, was sampled).
    pub text_token: Option<u32>,
    /// Own-voice audio tokens, delay-aligned complete frame
    /// (all pad until the acoustic-delay line fills, i.e. the
    /// first `acoustic_delay` frames).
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

fn synth_matrix(rng: &mut Rng, rows: usize, cols: usize) -> Vec<f32> {
    let scale = 1.0 / (cols as f32).sqrt();
    (0..rows * cols)
        .map(|_| rng.next_signed() * scale)
        .collect()
}

fn synth_block(w: &mut DenseWeights, rng: &mut Rng, prefix: &str, d: usize, ff: usize) {
    w.insert(&format!("{prefix}.norm1.alpha"), vec![d], vec![1.0; d]);
    let mut in_proj = synth_matrix(rng, d, d);
    in_proj.extend(synth_matrix(rng, d, d));
    in_proj.extend(synth_matrix(rng, d, d));
    w.insert(
        &format!("{prefix}.self_attn.in_proj_weight"),
        vec![3 * d, d],
        in_proj,
    );
    w.insert(
        &format!("{prefix}.self_attn.out_proj.weight"),
        vec![d, d],
        synth_matrix(rng, d, d),
    );
    w.insert(&format!("{prefix}.norm2.alpha"), vec![d], vec![1.0; d]);
    let mut linear_in = synth_matrix(rng, ff, d);
    linear_in.extend(synth_matrix(rng, ff, d));
    w.insert(
        &format!("{prefix}.gating.linear_in.weight"),
        vec![2 * ff, d],
        linear_in,
    );
    w.insert(
        &format!("{prefix}.gating.linear_out.weight"),
        vec![d, ff],
        synth_matrix(rng, d, ff),
    );
}

/// Deterministic synthetic-weight duplex engine. See module docs.
pub struct TinyDuplexEngine {
    model: MoshiModel<DenseWeights>,
    seed: u64,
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
    /// [`MoshiConfig::tiny`] (or similarly small) here; real weights
    /// belong to [`MoshiModel`] over a GGUF source.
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
        let mut w = DenseWeights::new();
        w.insert(
            "text_emb.weight",
            vec![config.text_in_vocab, d],
            synth_matrix(&mut rng, config.text_in_vocab, d),
        );
        for i in 0..2 * cb {
            w.insert(
                &format!("emb.{i}.weight"),
                vec![config.audio_vocab, d],
                synth_matrix(&mut rng, config.audio_vocab, d),
            );
        }
        for layer in 0..config.temporal.num_layers {
            synth_block(
                &mut w,
                &mut rng,
                &format!("transformer.layers.{layer}"),
                d,
                config.temporal.dim_feedforward,
            );
        }
        w.insert("out_norm.alpha", vec![d], vec![1.0; d]);
        w.insert(
            "text_linear.weight",
            vec![config.text_out_vocab, d],
            synth_matrix(&mut rng, config.text_out_vocab, d),
        );
        for s in 0..cb {
            let in_vocab = if s == 0 {
                config.text_in_vocab
            } else {
                config.audio_vocab
            };
            w.insert(
                &format!("depformer.{s}.emb.weight"),
                vec![in_vocab, dd],
                synth_matrix(&mut rng, in_vocab, dd),
            );
            w.insert(
                &format!("depformer.{s}.linear_in.weight"),
                vec![dd, d],
                synth_matrix(&mut rng, dd, d),
            );
            for layer in 0..config.depth.num_layers {
                synth_block(
                    &mut w,
                    &mut rng,
                    &format!("depformer.{s}.transformer.layers.{layer}"),
                    dd,
                    config.depth.dim_feedforward,
                );
            }
            w.insert(
                &format!("depformer.{s}.linear_out.weight"),
                vec![config.audio_vocab - 1, dd],
                synth_matrix(&mut rng, config.audio_vocab - 1, dd),
            );
        }
        let sampling = SamplingParams {
            temperature: 0.8,
            top_k: 0,
            top_p: 0.95,
        };
        let mut model = MoshiModel::new(config, w, seed ^ 0x5eed);
        model.set_sampling(sampling, sampling);
        Self {
            model,
            seed,
            synth_phase: 0.0,
            sampling,
        }
    }

    pub fn tiny() -> Self {
        Self::new(MoshiConfig::tiny())
    }

    pub fn config(&self) -> &MoshiConfig {
        self.model.config()
    }

    /// Frames processed since construction/reset.
    pub fn position(&self) -> usize {
        self.model.step_idx()
    }

    /// Temporal position incl. forced prefix frames.
    pub fn temporal_position(&self) -> usize {
        self.model.position()
    }

    /// Set sampling parameters for text + audio token sampling.
    pub fn set_sampling(&mut self, temperature: f32, top_k: usize) {
        self.sampling.temperature = temperature.clamp(0.0, 2.0);
        self.sampling.top_k = top_k;
        self.model.set_sampling(self.sampling, self.sampling);
    }

    pub fn sampling(&self) -> SamplingParams {
        self.sampling
    }

    /// Style-prefix plumbing for the tiny engine (synthetic codes,
    /// labelled as such by the server): reserve pinned slots, inject
    /// forced prefix frames, repin on switch. Same model calls the
    /// real CPU engine makes.
    pub fn set_pinned_prefix(&mut self, n: usize) {
        self.model.set_pinned_prefix(n);
    }

    pub fn pinned_prefix(&self) -> usize {
        self.model.pinned_prefix()
    }

    pub fn step_forced(
        &mut self,
        text_token: u32,
        own_tokens: &[u32],
        user_tokens: &[u32],
    ) -> Result<usize, crate::model::ModelError> {
        self.model.step_forced(text_token, own_tokens, user_tokens)
    }

    pub fn repin_prefix(&mut self) {
        self.model.repin_prefix();
    }

    pub fn prime_after_prefix(&mut self, own: &[[u32; 8]], user: &[[u32; 8]]) {
        self.model.prime_after_prefix(own, user);
    }

    pub fn aligner_tail(&self, n: usize) -> (Vec<[u32; 8]>, Vec<[u32; 8]>) {
        self.model.aligner_tail(n)
    }

    pub fn schedule_repin(&mut self, at_position: usize, injected_start_pos: usize) {
        self.model.schedule_repin(at_position, injected_start_pos);
    }

    /// Stub user tokenization (NOT Mimi): per-codebook energy /
    /// zero-crossing of a frame segment, hashed into the vocab.
    /// Deterministic and input-sensitive, which is all the plumbing
    /// tests need.
    fn stub_encode_user(&self, pcm: &[f32]) -> Vec<u32> {
        let cfg = self.config();
        let cb = cfg.audio_codebooks;
        let vocab = (cfg.audio_vocab - 1) as u32; // exclude pad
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
        let pad = self.config().audio_pad();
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

    /// Token-level step: real codec tokens in, own-voice tokens out.
    /// User tokens are clamped into this engine's synthetic vocab
    /// (`token % (audio_vocab-1)`, pad preserved) because the tiny
    /// config's vocab (256) is smaller than real Mimi's 2048 codes —
    /// labelled synthetic-brain glue, not a property of the real
    /// model. Returned `pcm` is the stub synthesis; callers with a
    /// real codec decode `audio_tokens` themselves and ignore it.
    pub fn push_tokens(&mut self, user_tokens: &[u32]) -> FrameOut {
        let cfg = *self.config();
        let vocab = (cfg.audio_vocab - 1) as u32;
        let pad = cfg.audio_pad();
        let mapped: Vec<u32> = (0..cfg.audio_codebooks)
            .map(|i| match user_tokens.get(i) {
                Some(&t) if t >= 2048 => pad,
                Some(&t) => t % vocab,
                None => pad,
            })
            .collect();
        self.step(&mapped, FRAME_SAMPLES)
    }

    fn step(&mut self, user_tokens: &[u32], out_len: usize) -> FrameOut {
        let cfg = *self.config();
        let out = self
            .model
            .step(user_tokens)
            .expect("tiny synthetic step cannot fail on clamped tokens");
        let audio_tokens = out
            .aligned_audio_tokens
            .unwrap_or_else(|| vec![cfg.audio_pad(); cfg.audio_codebooks]);
        let pcm = self.stub_synthesize(&audio_tokens, out_len);
        FrameOut {
            pcm,
            text_token: (out.text_token != cfg.text_pad()).then_some(out.text_token),
            audio_tokens,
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
        self.model.reset(self.seed ^ 0x5eed);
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
        let pad = MoshiConfig::tiny().audio_pad();
        // Upstream timeline: no complete frame for the first
        // acoustic_delay (2) steps; frame 0 emittable after step 2.
        for i in 0..2 {
            let out = e.push_frame(&frame(220.0));
            assert_eq!(out.pcm.len(), FRAME_SAMPLES, "frame {i}");
            assert_eq!(out.audio_tokens, vec![pad; 8], "frame {i}");
            assert!(out.pcm.iter().all(|x| x.is_finite() && x.abs() <= 1.0));
        }
        let out = e.push_frame(&frame(220.0));
        assert!(out.audio_tokens.iter().all(|&t| t != pad));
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
        // Token trajectories (not single tokens, which can coincide)
        // differ across state and across inputs.
        let traj = |freq: f32| {
            let mut e = TinyDuplexEngine::tiny();
            (0..6)
                .map(|_| {
                    let o = e.push_frame(&frame(freq));
                    (o.text_token, o.audio_tokens)
                })
                .collect::<Vec<_>>()
        };
        assert_ne!(traj(220.0), traj(440.0));
        let mut e = TinyDuplexEngine::tiny();
        let outs: Vec<_> = (0..6).map(|_| e.push_frame(&frame(220.0))).collect();
        assert!(outs
            .windows(2)
            .any(|w| w[0].audio_tokens != w[1].audio_tokens));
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
