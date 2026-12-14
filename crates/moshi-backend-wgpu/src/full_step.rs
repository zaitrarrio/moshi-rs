//! Full-step semantics for the browser 7B API: the state machine
//! that turns `step(user_tokens[8])` into one [`FrameInput`] for
//! [`crate::gpu_forward::GpuForward`], matching moshi-core's CPU
//! full step (`MoshiModel::step`, docs/PARITY.md) exactly:
//!
//! - **Delay timeline** (`StreamAligner`, acoustic delay 2):
//!   semantic streams embed the previous frame, acoustic streams
//!   lag by `delay + 1` steps; own-voice codes embedded at step `s`
//!   are those sampled at `s - 1`.
//! - **Text feedback**: step 0 embeds the text start token (32000
//!   stock); later steps embed the previously sampled text token
//!   (which may be the text pad, id **3** — pad is a sampled value,
//!   never the cold-start input; v0.2 conflated pad with start).
//! - **Forced pad**: during the first `acoustic_delay` steps,
//!   depformer slices 1.. embed the audio pad (2048) instead of the
//!   previous slice's sampled token (upstream `ForcedAudioTokens`).
//!   Slice 0 always embeds the sampled text token. The GPU side
//!   implements this via the embed-gather `forced_token` uniform
//!   (`GpuForward::set_depth_forced_pad`); this module decides when.
//! - **Depformer input** is the out-normed temporal hidden state —
//!   already the `GpuForward` wiring (`linear_in` reads `normed`),
//!   restated here because it is part of the contract.
//! - **Sampling** defaults match the upstream server / CPU model:
//!   text temperature 0.8 top-k 25, audio temperature 0.8 top-k
//!   250, top-p disabled. The GPU sampler's splitmix32 seed is
//!   fixed (0) and reseeded on reset, so a reset conversation
//!   replays deterministically given the same user tokens.
//!
//! Returned tokens are the ones **sampled at this step**
//! (`[text, audio0..7]`), like `ModelStepOut::text_token` /
//! `audio_tokens` — not the delay-aligned emittable frame
//! (`aligned_audio_tokens`, `None` for the first `delay` steps).
//! Callers feeding Mimi decode must apply the delay alignment
//! themselves; [`FullStepState::finish`] returns the aligned frame
//! when one becomes emittable for callers that want it.

use moshi_core::sampling::SamplingParams;
use moshi_core::stream::StreamAligner;

use crate::forward::{FrameInput, FrameOutput};
use crate::gpu_sampling::FrameSampling;

/// Upstream-server sampling defaults (see module docs).
pub fn upstream_sampling() -> FrameSampling {
    FrameSampling {
        text: SamplingParams {
            temperature: 0.8,
            top_k: 25,
            top_p: 1.0,
        },
        depth: SamplingParams {
            temperature: 0.8,
            top_k: 250,
            top_p: 1.0,
        },
        seed: 0,
    }
}

/// What one full step needs from the GPU forward.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FullStepInput {
    pub frame: FrameInput,
    /// `Some(audio_pad)` during the forced-pad warmup steps
    /// (depformer slices 1.. embed pad), else `None`.
    pub forced_depth_pad: Option<u32>,
    pub step: usize,
}

/// Stateful full-step driver (one conversation). Pure CPU logic;
/// the GPU forward executes `begin`'s frame and reports back via
/// `finish`.
#[derive(Debug, Clone)]
pub struct FullStepState {
    aligner: StreamAligner,
    codebooks: usize,
    audio_vocab: usize,
    audio_pad: u32,
    text_start: u32,
    acoustic_delay: usize,
    prev_text_token: u32,
    step: usize,
}

impl FullStepState {
    /// Stock Moshika/Moshiko semantics: 8 codebooks, audio vocab
    /// 2049 (pad 2048), text start 32000, acoustic delay 2.
    pub fn moshi7b() -> Self {
        Self::new(8, 2049, 32000, 2)
    }

    pub fn new(
        codebooks: usize,
        audio_vocab: usize,
        text_start: u32,
        acoustic_delay: usize,
    ) -> Self {
        let audio_pad = (audio_vocab - 1) as u32;
        Self {
            aligner: StreamAligner::new(codebooks, codebooks, acoustic_delay, audio_pad),
            codebooks,
            audio_vocab,
            audio_pad,
            text_start,
            acoustic_delay,
            prev_text_token: text_start,
            step: 0,
        }
    }

    pub fn step_idx(&self) -> usize {
        self.step
    }

    pub fn reset(&mut self) {
        self.aligner.reset();
        self.prev_text_token = self.text_start;
        self.step = 0;
    }

    /// Begin one step with this frame's user Mimi codes. Validates
    /// length/vocab exactly like `MoshiModel::step`.
    pub fn begin(&mut self, user_tokens: &[u32]) -> Result<FullStepInput, String> {
        if user_tokens.len() != self.codebooks {
            return Err(format!(
                "user_tokens len {} != codebooks {}",
                user_tokens.len(),
                self.codebooks
            ));
        }
        if let Some(&t) = user_tokens
            .iter()
            .find(|&&t| t as usize >= self.audio_vocab)
        {
            return Err(format!(
                "user token {t} >= audio_vocab {}",
                self.audio_vocab
            ));
        }
        let codes = self.aligner.begin_step(user_tokens);
        Ok(FullStepInput {
            frame: FrameInput {
                text_token: self.prev_text_token,
                own_tokens: codes[..self.codebooks].to_vec(),
                user_tokens: codes[self.codebooks..].to_vec(),
            },
            forced_depth_pad: (self.step < self.acoustic_delay).then_some(self.audio_pad),
            step: self.step,
        })
    }

    /// Record the sampled output; returns the delay-aligned
    /// emittable audio frame when one completes (`None` during the
    /// first `acoustic_delay` steps).
    pub fn finish(&mut self, out: &FrameOutput) -> Option<Vec<u32>> {
        let aligned = self.aligner.finish_step(&out.audio_tokens);
        self.prev_text_token = out.text_token;
        self.step += 1;
        aligned
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::forward::StepStats;

    fn fake_out(text: u32, audio: Vec<u32>) -> FrameOutput {
        FrameOutput {
            text_token: text,
            audio_tokens: audio,
            text_logits: None,
            depth_logits: None,
            stats: StepStats::default(),
        }
    }

    #[test]
    fn stock_timeline_start_pad_delay_forced() {
        let mut st = FullStepState::moshi7b();
        // Step 0: text = start 32000 (not pad 3), all audio codes
        // pad, forced-pad warmup on.
        let input = st.begin(&[100; 8]).unwrap();
        assert_eq!(input.step, 0);
        assert_eq!(input.frame.text_token, 32000);
        assert_eq!(input.frame.own_tokens, vec![2048; 8]);
        assert_eq!(input.frame.user_tokens, vec![2048; 8]);
        assert_eq!(input.forced_depth_pad, Some(2048));
        // Sampled text = pad 3: next step embeds 3 (pad is a value).
        assert_eq!(st.finish(&fake_out(3, vec![10; 8])), None);

        // Step 1: text = 3; semantic own/user = step-0 tokens,
        // acoustic still pad; forced-pad still on (step < delay=2).
        let input = st.begin(&[101; 8]).unwrap();
        assert_eq!(input.frame.text_token, 3);
        assert_eq!(input.frame.own_tokens[0], 10);
        assert_eq!(input.frame.own_tokens[1..], [2048; 7]);
        assert_eq!(input.frame.user_tokens[0], 100);
        assert_eq!(input.frame.user_tokens[1..], [2048; 7]);
        assert_eq!(input.forced_depth_pad, Some(2048));
        assert_eq!(st.finish(&fake_out(42, vec![11; 8])), None);

        // Step 2: forced-pad off; aligned frame 0 emittable after.
        let input = st.begin(&[102; 8]).unwrap();
        assert_eq!(input.frame.text_token, 42);
        assert_eq!(input.forced_depth_pad, None);
        let aligned = st.finish(&fake_out(43, vec![12; 8])).unwrap();
        assert_eq!(aligned[0], 10, "semantic from step 0");
        assert_eq!(aligned[1], 12, "acoustic overwritten by step 2 sample");

        // Step 3: own acoustic = sampled at step 2; user acoustic =
        // arrived at step 0 (delay+1 lag).
        let input = st.begin(&[103; 8]).unwrap();
        assert_eq!(input.frame.own_tokens, vec![12; 8]);
        assert_eq!(input.frame.user_tokens[0], 102);
        assert_eq!(input.frame.user_tokens[1], 100);

        // Reset replays from start token + warmup.
        st.reset();
        let input = st.begin(&[100; 8]).unwrap();
        assert_eq!(input.frame.text_token, 32000);
        assert_eq!(input.forced_depth_pad, Some(2048));
    }

    #[test]
    fn begin_validates_user_tokens() {
        let mut st = FullStepState::moshi7b();
        assert!(st.begin(&[1, 2, 3]).is_err());
        assert!(st.begin(&[2049; 8]).is_err());
        assert!(st.begin(&[2048; 8]).is_ok(), "pad is a valid user token");
    }

    #[test]
    fn upstream_sampling_defaults() {
        let s = upstream_sampling();
        assert_eq!((s.text.temperature, s.text.top_k), (0.8, 25));
        assert_eq!((s.depth.temperature, s.depth.top_k), (0.8, 250));
        assert!(s.validate().is_ok());
    }
}
