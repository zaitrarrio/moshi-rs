//! Multi-stream delay alignment.
//!
//! Moshi models, per 80 ms frame, a text token plus 8 own-voice and 8
//! user audio codebooks. The streams are *not* synchronous: the text
//! token and the semantic codebook (codebook 0) of a frame are aligned
//! with that frame, while the acoustic codebooks (1..8) lag by
//! `acoustic_delay_frames` frames. Intuition: the model commits to
//! *what* is said (text + semantics) first and fills in *how it sounds*
//! (acoustics) a frame later, which is what makes 80 ms duplex latency
//! possible at all.
//!
//! What upstream actually does (read from Kyutai's Apache-2.0
//! `lm_generate_multistream.rs`, no code copied): its multistream
//! generator defaults to `acoustic_delay = 2`, not 1. Codebook 0 of both
//! the generated and the user stream is treated specially (delay 0);
//! acoustic tokens sampled at step `s` are written back into the token
//! timeline at frame `s - acoustic_delay`, and when feeding the temporal
//! transformer at step `s`, semantic tokens come from frame `s - 1`
//! while acoustic tokens come from frame `s - acoustic_delay - 1`.
//! Net effect: the acoustic tokens belonging to a frame become known
//! `acoustic_delay` steps after that frame's text/semantic tokens, and
//! a *complete* frame (all codebooks) can only be emitted that many
//! steps late. [`crate::config::MoshiConfig`] presets therefore use
//! `acoustic_delay_frames = 2`, matching upstream; the aligner itself
//! is delay-agnostic.
//!
//! [`StreamAligner`] implements the same relative offsets as explicit
//! delay lines: semantic codebook and text pass at their frame,
//! acoustic codebooks emerge `acoustic_delay_frames` later (pad tokens
//! until the line fills). Text *feedback* into the temporal transformer
//! is the previously sampled text token, i.e. a 1-frame delay line.

use std::collections::VecDeque;

/// Delay, in frames, applied to `codebook`: 0 for the semantic
/// codebook, `acoustic_delay_frames` for acoustic codebooks.
pub fn delay_for_codebook(codebook: usize, acoustic_delay_frames: usize) -> usize {
    if codebook == 0 {
        0
    } else {
        acoustic_delay_frames
    }
}

/// Fixed-length token delay line, pre-filled with pad.
#[derive(Debug, Clone)]
struct DelayLine {
    queue: VecDeque<u32>,
    pad: u32,
}

impl DelayLine {
    fn new(delay: usize, pad: u32) -> Self {
        Self {
            queue: vec![pad; delay].into(),
            pad,
        }
    }

    fn push_pop(&mut self, token: u32) -> u32 {
        if self.queue.is_empty() {
            return token;
        }
        self.queue.push_back(token);
        self.queue.pop_front().unwrap_or(self.pad)
    }

    fn reset(&mut self) {
        for t in self.queue.iter_mut() {
            *t = self.pad;
        }
    }
}

/// Delay lines aligning user audio, own audio, and text feedback to a
/// common frame timeline.
#[derive(Debug, Clone)]
pub struct StreamAligner {
    codebooks: usize,
    acoustic_delay_frames: usize,
    audio_pad: u32,
    text_pad: u32,
    user_lines: Vec<DelayLine>,
    own_lines: Vec<DelayLine>,
    text_feedback: DelayLine,
}

impl StreamAligner {
    pub fn new(
        codebooks: usize,
        acoustic_delay_frames: usize,
        audio_pad: u32,
        text_pad: u32,
    ) -> Self {
        let lines = |pad| {
            (0..codebooks)
                .map(|cb| DelayLine::new(delay_for_codebook(cb, acoustic_delay_frames), pad))
                .collect::<Vec<_>>()
        };
        Self {
            codebooks,
            acoustic_delay_frames,
            audio_pad,
            text_pad,
            user_lines: lines(audio_pad),
            own_lines: lines(audio_pad),
            // The temporal transformer consumes the *previous* text token.
            text_feedback: DelayLine::new(1, text_pad),
        }
    }

    pub fn codebooks(&self) -> usize {
        self.codebooks
    }

    pub fn acoustic_delay_frames(&self) -> usize {
        self.acoustic_delay_frames
    }

    pub fn audio_pad(&self) -> u32 {
        self.audio_pad
    }

    pub fn text_pad(&self) -> u32 {
        self.text_pad
    }

    fn align(lines: &mut [DelayLine], tokens: &[u32], pad: u32) -> Vec<u32> {
        lines
            .iter_mut()
            .enumerate()
            .map(|(cb, line)| line.push_pop(tokens.get(cb).copied().unwrap_or(pad)))
            .collect()
    }

    /// Align one frame of user audio tokens (semantic now, acoustic
    /// delayed). Short input is pad-filled; extra tokens are ignored.
    pub fn align_user(&mut self, tokens: &[u32]) -> Vec<u32> {
        Self::align(&mut self.user_lines, tokens, self.audio_pad)
    }

    /// Align one frame of generated own-voice audio tokens for output.
    pub fn align_own(&mut self, tokens: &[u32]) -> Vec<u32> {
        Self::align(&mut self.own_lines, tokens, self.audio_pad)
    }

    /// Push the text token sampled this frame; returns the text token
    /// to embed at the *next* temporal step (pad on the first frame).
    pub fn push_text_feedback(&mut self, token: u32) -> u32 {
        self.text_feedback.push_pop(token)
    }

    /// Text token to embed at the current step without advancing:
    /// equivalently, the value the last [`Self::push_text_feedback`]
    /// returned. Tracked by the caller in the engine; provided here as
    /// a peek at the head of the feedback line.
    pub fn peek_text_feedback(&self) -> u32 {
        self.text_feedback
            .queue
            .front()
            .copied()
            .unwrap_or(self.text_pad)
    }

    pub fn reset(&mut self) {
        for line in self.user_lines.iter_mut().chain(self.own_lines.iter_mut()) {
            line.reset();
        }
        self.text_feedback.reset();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const PAD: u32 = 2048;
    const TPAD: u32 = 32000;

    #[test]
    fn semantic_now_acoustic_delayed_one() {
        let mut a = StreamAligner::new(8, 1, PAD, TPAD);
        // Frame 0: semantic passes, acoustic still pad.
        let f0 = a.align_own(&[10, 11, 12, 13, 14, 15, 16, 17]);
        assert_eq!(f0, vec![10, PAD, PAD, PAD, PAD, PAD, PAD, PAD]);
        // Frame 1: semantic of frame 1 + acoustic of frame 0.
        let f1 = a.align_own(&[20, 21, 22, 23, 24, 25, 26, 27]);
        assert_eq!(f1, vec![20, 11, 12, 13, 14, 15, 16, 17]);
        let f2 = a.align_own(&[30, 31, 32, 33, 34, 35, 36, 37]);
        assert_eq!(f2, vec![30, 21, 22, 23, 24, 25, 26, 27]);
    }

    #[test]
    fn delay_two_matches_upstream_default_shape() {
        let mut a = StreamAligner::new(4, 2, PAD, TPAD);
        assert_eq!(a.align_user(&[1, 2, 3, 4]), vec![1, PAD, PAD, PAD]);
        assert_eq!(a.align_user(&[5, 6, 7, 8]), vec![5, PAD, PAD, PAD]);
        assert_eq!(a.align_user(&[9, 10, 11, 12]), vec![9, 2, 3, 4]);
    }

    #[test]
    fn user_and_own_lines_independent_and_text_feedback() {
        let mut a = StreamAligner::new(2, 1, PAD, TPAD);
        assert_eq!(a.peek_text_feedback(), TPAD);
        assert_eq!(a.align_user(&[1, 2]), vec![1, PAD]);
        assert_eq!(a.align_own(&[3, 4]), vec![3, PAD]);
        assert_eq!(a.align_user(&[5, 6]), vec![5, 2]);
        assert_eq!(a.align_own(&[7, 8]), vec![7, 4]);
        // Text feedback: previous token, pad first.
        assert_eq!(a.push_text_feedback(100), TPAD);
        assert_eq!(a.peek_text_feedback(), 100);
        assert_eq!(a.push_text_feedback(101), 100);
    }

    #[test]
    fn reset_refills_pads_and_short_input_padded() {
        let mut a = StreamAligner::new(3, 1, PAD, TPAD);
        a.align_own(&[1, 2, 3]);
        a.push_text_feedback(5);
        a.reset();
        assert_eq!(a.align_own(&[9]), vec![9, PAD, PAD]);
        assert_eq!(a.peek_text_feedback(), TPAD);
    }
}
