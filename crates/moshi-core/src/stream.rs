//! Multi-stream delay alignment — exact upstream timeline semantics.
//!
//! Moshi models, per 80 ms frame, a text token plus 8 own-voice
//! (generated) and 8 user (input) audio codebooks. The streams are
//! *not* synchronous. This module replicates the token timeline of
//! upstream `lm_generate_multistream::State::step_`
//! (rust/moshi-core/src/lm_generate_multistream.rs:185-290, read
//! 2026-12-13; no code copied), with `acoustic_delay = 2`
//! (`Config::v0_1`, ibid. :29):
//!
//! * At step `s` the incoming user tokens are stored at timeline
//!   frame `s`, streams `8..16` (ibid. :197-199).
//! * The codes actually embedded at step `s` are, per stream `cb`
//!   (ibid. :202-213): semantic streams (`cb == 0` generated,
//!   `cb == 8` user) read timeline frame `s - 1` (audio pad at
//!   `s == 0`); acoustic streams read frame `s - acoustic_delay - 1`
//!   (pad while `s <= acoustic_delay`).
//! * Tokens sampled at step `s` are written back at frame
//!   `s - delay` (delay 0 semantic, `acoustic_delay` acoustic,
//!   saturating at 0; ibid. :272-284). Net effect: the generated
//!   tokens embedded at step `s` are exactly those sampled at step
//!   `s - 1` (all codebooks), while user acoustic tokens lag their
//!   arrival by `acoustic_delay + 1` steps.
//! * A complete generated frame becomes emittable
//!   `acoustic_delay + 1` steps after it was sampled
//!   (`last_audio_tokens`, ibid. :330-342): after step `s` completes,
//!   frame `s - acoustic_delay` is available if none of its tokens
//!   is the audio pad.
//!
//! v0.2's delay-line aligner embedded the *current* user frame and
//! delayed generated acoustics by an extra `acoustic_delay` frames;
//! that was wrong vs upstream and is replaced here (v0.3 track 2,
//! docs/PARITY.md). Text feedback is handled by the model: the text
//! token embedded at step `s` is the one sampled at `s - 1`, with
//! the text start token (32000) at `s == 0`.

/// Delay, in frames, between sampling a generated token and the
/// timeline frame it belongs to: 0 for the semantic codebook,
/// `acoustic_delay_frames` for acoustic codebooks.
pub fn delay_for_codebook(codebook: usize, acoustic_delay_frames: usize) -> usize {
    if codebook == 0 {
        0
    } else {
        acoustic_delay_frames
    }
}

const UNGENERATED: u32 = u32::MAX;

/// Upstream token timeline: `generated + input` audio streams over
/// frames. See module docs for the exact indexing.
#[derive(Debug, Clone)]
pub struct StreamAligner {
    generated: usize,
    input: usize,
    acoustic_delay_frames: usize,
    audio_pad: u32,
    /// `[frame][stream]`, streams `0..generated` own-voice,
    /// `generated..generated+input` user.
    timeline: Vec<Vec<u32>>,
    step_idx: usize,
    suppress_emittable: usize,
}

impl StreamAligner {
    pub fn new(
        generated_codebooks: usize,
        input_codebooks: usize,
        acoustic_delay_frames: usize,
        audio_pad: u32,
    ) -> Self {
        Self {
            generated: generated_codebooks,
            input: input_codebooks,
            acoustic_delay_frames,
            audio_pad,
            timeline: Vec::new(),
            step_idx: 0,
            suppress_emittable: 0,
        }
    }

    pub fn generated_codebooks(&self) -> usize {
        self.generated
    }

    pub fn input_codebooks(&self) -> usize {
        self.input
    }

    pub fn acoustic_delay_frames(&self) -> usize {
        self.acoustic_delay_frames
    }

    pub fn audio_pad(&self) -> u32 {
        self.audio_pad
    }

    pub fn step_idx(&self) -> usize {
        self.step_idx
    }

    fn ensure_frame(&mut self, frame: usize) {
        while self.timeline.len() <= frame {
            self.timeline
                .push(vec![UNGENERATED; self.generated + self.input]);
        }
    }

    /// Begin step `s`: store this frame's user tokens (short input
    /// pad-filled, extra ignored) and return the
    /// `generated + input` codes to embed at this step, in stream
    /// order (own codebooks first, then user) — matching the
    /// `emb.0..15` embedding order upstream.
    pub fn begin_step(&mut self, user_tokens: &[u32]) -> Vec<u32> {
        let s = self.step_idx;
        self.ensure_frame(s);
        for c in 0..self.input {
            self.timeline[s][self.generated + c] =
                user_tokens.get(c).copied().unwrap_or(self.audio_pad);
        }
        let delay = self.acoustic_delay_frames;
        (0..self.generated + self.input)
            .map(|cb| {
                let semantic = cb == 0 || cb == self.generated;
                let t = if semantic {
                    if s == 0 {
                        self.audio_pad
                    } else {
                        self.timeline[s - 1][cb]
                    }
                } else if s <= delay {
                    self.audio_pad
                } else {
                    self.timeline[s - delay - 1][cb]
                };
                // Upstream bails on UNGENERATED here; with the write
                // pattern above it cannot occur for generated streams
                // (sampled at s-1, written at <= s-1) or user streams
                // (stored on arrival). Pad is the safe fallback.
                if t == UNGENERATED {
                    self.audio_pad
                } else {
                    t
                }
            })
            .collect()
    }

    /// Finish step `s` with the generated tokens sampled this step:
    /// write them into the timeline at `s - delay` per codebook,
    /// advance, and return the complete generated frame that just
    /// became emittable (`last_audio_tokens` semantics), or `None`
    /// while the delay line fills / if that frame contains pad.
    pub fn finish_step(&mut self, generated_tokens: &[u32]) -> Option<Vec<u32>> {
        let s = self.step_idx;
        self.ensure_frame(s);
        for c in 0..self.generated {
            let delay = delay_for_codebook(c, self.acoustic_delay_frames);
            let frame = s.saturating_sub(delay);
            self.timeline[frame][c] = generated_tokens.get(c).copied().unwrap_or(self.audio_pad);
        }
        self.step_idx += 1;
        if self.suppress_emittable > 0 {
            self.suppress_emittable -= 1;
            return None;
        }
        // Upstream checks after incrementing: emittable frame is
        // step_idx - delay - 1 == s - delay.
        if self.step_idx <= self.acoustic_delay_frames {
            return None;
        }
        let frame = &self.timeline[self.step_idx - self.acoustic_delay_frames - 1];
        let out: Vec<u32> = frame[..self.generated].to_vec();
        if out.iter().any(|&t| t >= self.audio_pad) {
            None
        } else {
            Some(out)
        }
    }

    pub fn reset(&mut self) {
        self.timeline.clear();
        self.step_idx = 0;
        self.suppress_emittable = 0;
    }

    /// Prime the timeline with the tail of a forced style prefix
    /// (own/user code frames, oldest first, at least
    /// `acoustic_delay + 2` frames) so the first dialogue steps
    /// embed delay-shifted prefix-tail codes (agent silence / user
    /// marker) exactly as training/PyTorch-LMGen continuation does,
    /// instead of audio-pad embeddings at a nonzero temporal
    /// position. Step counting advances past the depformer
    /// forced-pad warmup. The first `acoustic_delay` emittable
    /// frames (prefix-tail semantics paired with freshly sampled
    /// acoustics) are suppressed, mirroring LMGen's discard.
    /// Last `n` timeline frames as (own, user) code frames, oldest
    /// first, pad-filled at the front if the timeline is shorter.
    /// Used as delay-pattern history when forcing a switch prefix
    /// into live dialogue.
    pub fn tail(&self, n: usize) -> (Vec<[u32; 8]>, Vec<[u32; 8]>) {
        let mut own = vec![[self.audio_pad; 8]; n];
        let mut user = vec![[self.audio_pad; 8]; n];
        let avail = self.timeline.len().min(n);
        for i in 0..avail {
            let row = &self.timeline[self.timeline.len() - avail + i];
            for c in 0..self.generated.min(8) {
                own[n - avail + i][c] = if row[c] == UNGENERATED {
                    self.audio_pad
                } else {
                    row[c]
                };
            }
            for c in 0..self.input.min(8) {
                let v = row[self.generated + c];
                user[n - avail + i][c] = if v == UNGENERATED {
                    self.audio_pad
                } else {
                    v
                };
            }
        }
        (own, user)
    }

    pub fn prime_after_prefix(&mut self, own: &[[u32; 8]], user: &[[u32; 8]]) {
        let n = own.len().min(user.len());
        self.timeline = (0..n)
            .map(|i| {
                let mut row = Vec::with_capacity(self.generated + self.input);
                row.extend_from_slice(&own[i][..self.generated.min(8)]);
                row.extend_from_slice(&user[i][..self.input.min(8)]);
                row
            })
            .collect();
        self.step_idx = n;
        self.suppress_emittable = self.acoustic_delay_frames;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const PAD: u32 = 2048;

    #[test]
    fn upstream_timeline_delay_two() {
        // 2 generated + 2 input codebooks, delay 2. User frame s is
        // [100+s, 200+s]; generated sampled at s is [10+s, 20+s].
        let mut a = StreamAligner::new(2, 2, 2, PAD);
        // s=0: everything pad embedded.
        assert_eq!(a.begin_step(&[100, 200]), vec![PAD, PAD, PAD, PAD]);
        assert_eq!(a.finish_step(&[10, 20]), None);
        // s=1: semantic = frame0 (gen 10, user 100); acoustic pad.
        assert_eq!(a.begin_step(&[101, 201]), vec![10, PAD, 100, PAD]);
        assert_eq!(a.finish_step(&[11, 21]), None);
        // s=2: semantic frame1; acoustic still pad (s <= delay).
        assert_eq!(a.begin_step(&[102, 202]), vec![11, PAD, 101, PAD]);
        // After s=2, frame 0 emittable. Its acoustic slot was
        // overwritten by the s=1 and s=2 samples (saturating write,
        // upstream comment ibid. :280-281): [10, 22], not [10, 20].
        assert_eq!(a.finish_step(&[12, 22]), Some(vec![10, 22]));
        // s=3: generated embedded = sampled at s=2 ([12, 22]); user
        // semantic 102, user acoustic 200 (arrived s=0).
        assert_eq!(a.begin_step(&[103, 203]), vec![12, 22, 102, 200]);
        // Frame 1: semantic 11 (sampled s=1), acoustic 23 (sampled s=3).
        assert_eq!(a.finish_step(&[13, 23]), Some(vec![11, 23]));
        // s=4: generated sampled s=3; user semantic 103, acoustic 201.
        assert_eq!(a.begin_step(&[104, 204]), vec![13, 23, 103, 201]);
    }

    #[test]
    fn prime_after_prefix_continues_delay_pattern() {
        // 8+8 codebooks like production; own tail = silence-ish
        // constants per frame, user tail = marker constants.
        let own: Vec<[u32; 8]> = (0..4).map(|i| [10 + i; 8]).collect();
        let user: Vec<[u32; 8]> = (0..4).map(|i| [20 + i; 8]).collect();
        let mut a = StreamAligner::new(8, 8, 2, PAD);
        a.prime_after_prefix(&own, &user);
        assert_eq!(a.step_idx(), 4);
        // First dialogue step embeds semantic from tail frame 3,
        // acoustic from tail frame 1 (s-1 / s-3), not audio pads.
        let codes = a.begin_step(&[99; 8]);
        assert_eq!(codes[0], 13);
        assert_eq!(codes[1], 11);
        assert_eq!(codes[8], 23);
        assert_eq!(codes[9], 21);
        // First `acoustic_delay` emittable frames suppressed.
        assert_eq!(a.finish_step(&[50; 8]), None);
        let _ = a.begin_step(&[99; 8]);
        assert_eq!(a.finish_step(&[51; 8]), None);
        let _ = a.begin_step(&[99; 8]);
        // Third finish emits first dialogue frame: semantic sampled
        // at dialogue step 0, acoustic sampled now.
        let out = a.finish_step(&[52; 8]).expect("emittable");
        assert_eq!(out[0], 50);
        assert_eq!(out[1], 52);
    }

    #[test]
    fn reset_and_short_input() {
        let mut a = StreamAligner::new(2, 2, 2, PAD);
        a.begin_step(&[1]);
        a.finish_step(&[5, 6]);
        a.reset();
        assert_eq!(a.step_idx(), 0);
        assert_eq!(a.begin_step(&[]), vec![PAD, PAD, PAD, PAD]);
    }
}
