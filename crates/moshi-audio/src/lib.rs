//! moshi-audio — 24 kHz framing for moshi-rs.
//!
//! Moshi/Mimi run at 24 kHz with 12.5 Hz frames: one frame every
//! 80 ms, 1920 samples. This crate provides the sample plumbing around
//! the model: ring buffer, linear resampling, jitter buffer, an AEC
//! (acoustic echo cancellation) interface, and the Mimi codec
//! interface with a clearly-labelled stub implementation.
//!
//! [`StubMimi`] is **not a codec**: it maps frame energy/zero-crossings
//! to tokens and synthesizes sinusoids back. It exists so the duplex
//! loop can run end-to-end before real Mimi weights are wired up; its
//! tokens are meaningless to a real Moshi checkpoint.

use std::collections::VecDeque;

/// Mimi/Moshi sample rate.
pub const SAMPLE_RATE: u32 = 24_000;
/// Frame duration in milliseconds (12.5 Hz).
pub const FRAME_MS: u32 = 80;
/// Samples per frame: 24000 * 80 / 1000.
pub const FRAME_SAMPLES: usize = 1920;

// ------------------------------------------------------------ RingBuffer

/// Fixed-capacity f32 ring buffer for capture/playback plumbing.
/// Pushing into a full buffer overwrites the oldest samples (the
/// right behavior for a live mic: stale audio is worthless).
#[derive(Debug, Clone)]
pub struct RingBuffer {
    buf: Vec<f32>,
    /// Index of the oldest live sample.
    head: usize,
    len: usize,
}

impl RingBuffer {
    pub fn new(capacity: usize) -> Self {
        assert!(capacity > 0);
        Self {
            buf: vec![0.0; capacity],
            head: 0,
            len: 0,
        }
    }

    pub fn capacity(&self) -> usize {
        self.buf.len()
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn is_full(&self) -> bool {
        self.len == self.buf.len()
    }

    pub fn clear(&mut self) {
        self.head = 0;
        self.len = 0;
    }

    /// Push samples, overwriting oldest on overflow. Input longer
    /// than capacity keeps only its last `capacity` samples.
    /// Returns the number of samples retained from this push.
    pub fn push(&mut self, samples: &[f32]) -> usize {
        let cap = self.buf.len();
        let samples = if samples.len() > cap {
            &samples[samples.len() - cap..]
        } else {
            samples
        };
        for &s in samples {
            let tail = (self.head + self.len) % cap;
            self.buf[tail] = s;
            if self.len == cap {
                self.head = (self.head + 1) % cap;
            } else {
                self.len += 1;
            }
        }
        samples.len()
    }

    /// Pop up to `out.len()` oldest samples into `out`; returns how
    /// many were written (the rest of `out` is untouched).
    pub fn pop_into(&mut self, out: &mut [f32]) -> usize {
        let n = out.len().min(self.len);
        let cap = self.buf.len();
        for slot in out.iter_mut().take(n) {
            *slot = self.buf[self.head];
            self.head = (self.head + 1) % cap;
        }
        self.len -= n;
        n
    }

    /// Pop exactly one frame if available.
    pub fn pop_frame(&mut self) -> Option<Vec<f32>> {
        if self.len < FRAME_SAMPLES {
            return None;
        }
        let mut frame = vec![0.0; FRAME_SAMPLES];
        self.pop_into(&mut frame);
        Some(frame)
    }
}

// ------------------------------------------------------------ resampling

/// Linear-interpolation resample, preserving duration:
/// output length is `round(len * to_rate / from_rate)`, sample `i`
/// reads input position `i * from_rate / to_rate`. Adequate for
/// 48 kHz <-> 24 kHz device-rate conversion in v0.1; a polyphase
/// filter is a later quality step. Empty input or zero rates yield
/// empty output.
pub fn resample_linear(input: &[f32], from_rate: u32, to_rate: u32) -> Vec<f32> {
    if input.is_empty() || from_rate == 0 || to_rate == 0 {
        return Vec::new();
    }
    if from_rate == to_rate {
        return input.to_vec();
    }
    let out_len = (input.len() as f64 * to_rate as f64 / from_rate as f64).round() as usize;
    let step = from_rate as f64 / to_rate as f64;
    (0..out_len)
        .map(|i| {
            let pos = i as f64 * step;
            let idx = pos.floor() as usize;
            let frac = (pos - idx as f64) as f32;
            let a = input[idx.min(input.len() - 1)];
            let b = input[(idx + 1).min(input.len() - 1)];
            a + (b - a) * frac
        })
        .collect()
}

// ------------------------------------------------------------ JitterBuffer

/// Frame queue between network/model and playback. On underrun it
/// emits a silence frame (and counts it) rather than stalling the
/// audio callback; on overflow incoming frames are dropped.
#[derive(Debug, Clone)]
pub struct JitterBuffer {
    frames: VecDeque<Vec<f32>>,
    capacity_frames: usize,
    underruns: u64,
    dropped: u64,
}

impl JitterBuffer {
    pub fn new(capacity_frames: usize) -> Self {
        assert!(capacity_frames > 0);
        Self {
            frames: VecDeque::with_capacity(capacity_frames),
            capacity_frames,
            underruns: 0,
            dropped: 0,
        }
    }

    pub fn len(&self) -> usize {
        self.frames.len()
    }

    pub fn is_empty(&self) -> bool {
        self.frames.is_empty()
    }

    pub fn underruns(&self) -> u64 {
        self.underruns
    }

    pub fn dropped(&self) -> u64 {
        self.dropped
    }

    /// Queue one frame. Returns false (frame dropped) when full.
    pub fn push_frame(&mut self, frame: Vec<f32>) -> bool {
        if self.frames.len() >= self.capacity_frames {
            self.dropped += 1;
            return false;
        }
        self.frames.push_back(frame);
        true
    }

    /// Next frame for playback, or a silence frame on underrun.
    pub fn pop_frame(&mut self) -> Vec<f32> {
        match self.frames.pop_front() {
            Some(frame) => frame,
            None => {
                self.underruns += 1;
                vec![0.0; FRAME_SAMPLES]
            }
        }
    }

    pub fn clear(&mut self) {
        self.frames.clear();
    }
}

// ------------------------------------------------------------ AEC

/// Acoustic echo cancellation: remove `reference` (what we are
/// playing) from `mic` (what the microphone hears), in place.
/// Full-duplex Moshi needs this on speakers; on headphones it can be
/// a no-op. v0.1 ships only [`NoopAec`]; a real canceller (e.g.
/// SpeexDSP/WebRTC AEC) plugs in behind this trait.
pub trait Aec {
    fn process(&mut self, mic: &mut [f32], reference: &[f32]);
    fn reset(&mut self) {}
}

/// AEC that does nothing (headphones / loopback / tests).
#[derive(Debug, Default, Clone, Copy)]
pub struct NoopAec;

impl Aec for NoopAec {
    fn process(&mut self, _mic: &mut [f32], _reference: &[f32]) {}
}

// ------------------------------------------------------------ Mimi codec

/// Streaming neural audio codec interface (Mimi): one 80 ms PCM frame
/// <-> one token per codebook. The real implementation is
/// `moshi_mimi::Mimi` (SEANet + transformer + split RVQ); this crate
/// keeps the trait and [`StubMimi`] so framing code need not depend
/// on the codec or its weights.
pub trait MimiCodec {
    fn num_codebooks(&self) -> usize;
    /// Encode one frame (1920 samples at 24 kHz) to `num_codebooks`
    /// tokens.
    fn encode_frame(&mut self, pcm: &[f32]) -> Vec<u32>;
    /// Decode `num_codebooks` tokens to one PCM frame.
    fn decode_frame(&mut self, tokens: &[u32]) -> Vec<f32>;
    fn reset(&mut self);
}

/// Pad token id recognized by [`StubMimi`] decode (silence), matching
/// the real audio vocab layout (2049 = 2048 codes + pad).
pub const STUB_PAD_TOKEN: u32 = 2048;

/// Deterministic stub codec — **not Mimi, not a codec**. Encode maps
/// per-codebook segment energy/zero-crossings into token ids; decode
/// sums per-codebook sinusoids with phase continuous across frames.
/// Round-tripping through it does not reconstruct the input.
#[derive(Debug, Clone)]
pub struct StubMimi {
    codebooks: usize,
    phase: f32,
    frames_encoded: u64,
    frames_decoded: u64,
}

impl StubMimi {
    pub fn new(codebooks: usize) -> Self {
        assert!(codebooks > 0);
        Self {
            codebooks,
            phase: 0.0,
            frames_encoded: 0,
            frames_decoded: 0,
        }
    }

    pub fn frames_encoded(&self) -> u64 {
        self.frames_encoded
    }

    pub fn frames_decoded(&self) -> u64 {
        self.frames_decoded
    }
}

impl MimiCodec for StubMimi {
    fn num_codebooks(&self) -> usize {
        self.codebooks
    }

    fn encode_frame(&mut self, pcm: &[f32]) -> Vec<u32> {
        self.frames_encoded += 1;
        (0..self.codebooks)
            .map(|i| {
                if pcm.is_empty() {
                    return 0;
                }
                let start = i * pcm.len() / self.codebooks;
                let end = ((i + 1) * pcm.len() / self.codebooks)
                    .max(start + 1)
                    .min(pcm.len());
                let seg = &pcm[start..end];
                let energy: f32 = seg.iter().map(|x| x * x).sum::<f32>() / seg.len() as f32;
                let zc = seg
                    .windows(2)
                    .filter(|w| (w[0] < 0.0) != (w[1] < 0.0))
                    .count();
                let h = (energy.sqrt() * 997.0) as u32 ^ (zc as u32).wrapping_mul(131);
                h % STUB_PAD_TOKEN
            })
            .collect()
    }

    fn decode_frame(&mut self, tokens: &[u32]) -> Vec<f32> {
        self.frames_decoded += 1;
        let active: Vec<(usize, u32)> = tokens
            .iter()
            .copied()
            .enumerate()
            .filter(|(_, t)| *t != STUB_PAD_TOKEN)
            .collect();
        if active.is_empty() {
            self.phase = 0.0;
            return vec![0.0; FRAME_SAMPLES];
        }
        let amp = 0.3 / active.len() as f32;
        let mut out = vec![0.0f32; FRAME_SAMPLES];
        for (i, sample) in out.iter_mut().enumerate() {
            let t = self.phase + i as f32 / SAMPLE_RATE as f32;
            let env = ((i + 1) as f32 / FRAME_SAMPLES as f32 * std::f32::consts::PI).sin();
            let mut s = 0.0;
            for &(cb, tok) in &active {
                let freq = 80.0 + ((tok.wrapping_mul(37 + cb as u32 * 17)) % 400) as f32;
                s += (2.0 * std::f32::consts::PI * freq * t).sin();
            }
            *sample = (amp * env * s).clamp(-1.0, 1.0);
        }
        self.phase += FRAME_SAMPLES as f32 / SAMPLE_RATE as f32;
        out
    }

    fn reset(&mut self) {
        self.phase = 0.0;
        self.frames_encoded = 0;
        self.frames_decoded = 0;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn frame_constants_consistent() {
        assert_eq!(SAMPLE_RATE, 24_000);
        assert_eq!(FRAME_MS, 80);
        assert_eq!(FRAME_SAMPLES, (SAMPLE_RATE * FRAME_MS / 1000) as usize);
    }

    #[test]
    fn ring_buffer_push_pop_wrap() {
        let mut rb = RingBuffer::new(4);
        assert!(rb.is_empty());
        rb.push(&[1.0, 2.0, 3.0]);
        let mut out = [0.0; 2];
        assert_eq!(rb.pop_into(&mut out), 2);
        assert_eq!(out, [1.0, 2.0]);
        rb.push(&[4.0, 5.0, 6.0]); // wraps; capacity 4 -> [3,4,5,6]
        assert!(rb.is_full());
        let mut out = [0.0; 4];
        assert_eq!(rb.pop_into(&mut out), 4);
        assert_eq!(out, [3.0, 4.0, 5.0, 6.0]);
        assert!(rb.is_empty());
        assert_eq!(rb.pop_into(&mut out), 0);
    }

    #[test]
    fn ring_buffer_overwrite_oldest_and_oversize_push() {
        let mut rb = RingBuffer::new(3);
        rb.push(&[1.0, 2.0, 3.0, 4.0, 5.0]); // keeps last 3
        let mut out = [0.0; 3];
        rb.pop_into(&mut out);
        assert_eq!(out, [3.0, 4.0, 5.0]);
        rb.push(&[7.0, 8.0]);
        rb.push(&[9.0, 10.0]); // overwrites 7
        let mut out = [0.0; 3];
        rb.pop_into(&mut out);
        assert_eq!(out, [8.0, 9.0, 10.0]);
    }

    #[test]
    fn ring_buffer_pop_frame() {
        let mut rb = RingBuffer::new(FRAME_SAMPLES * 2);
        assert!(rb.pop_frame().is_none());
        rb.push(&vec![0.5; FRAME_SAMPLES]);
        let frame = rb.pop_frame().unwrap();
        assert_eq!(frame.len(), FRAME_SAMPLES);
        assert!(frame.iter().all(|&x| x == 0.5));
        assert!(rb.is_empty());
    }

    #[test]
    fn resample_48k_to_24k_decimates() {
        let input: Vec<f32> = (0..8).map(|i| i as f32).collect();
        assert_eq!(
            resample_linear(&input, 48_000, 24_000),
            vec![0.0, 2.0, 4.0, 6.0]
        );
    }

    #[test]
    fn resample_24k_to_48k_interpolates() {
        let out = resample_linear(&[0.0, 1.0, 0.0], 24_000, 48_000);
        assert_eq!(out.len(), 6);
        assert_eq!(out[0], 0.0);
        assert_eq!(out[1], 0.5);
        assert_eq!(out[2], 1.0);
        assert_eq!(out[3], 0.5);
    }

    #[test]
    fn resample_identity_and_empty() {
        assert_eq!(resample_linear(&[1.0, 2.0], 24_000, 24_000), vec![1.0, 2.0]);
        assert!(resample_linear(&[], 48_000, 24_000).is_empty());
        // Duration preserved for a full frame.
        let frame = vec![0.25; FRAME_SAMPLES * 2];
        assert_eq!(resample_linear(&frame, 48_000, 24_000).len(), FRAME_SAMPLES);
    }

    #[test]
    fn jitter_buffer_underrun_silence_and_overflow_drop() {
        let mut jb = JitterBuffer::new(2);
        let silence = jb.pop_frame();
        assert_eq!(silence.len(), FRAME_SAMPLES);
        assert!(silence.iter().all(|&x| x == 0.0));
        assert_eq!(jb.underruns(), 1);
        assert!(jb.push_frame(vec![1.0; FRAME_SAMPLES]));
        assert!(jb.push_frame(vec![2.0; FRAME_SAMPLES]));
        assert!(!jb.push_frame(vec![3.0; FRAME_SAMPLES])); // full: dropped
        assert_eq!(jb.dropped(), 1);
        assert_eq!(jb.pop_frame()[0], 1.0);
        assert_eq!(jb.pop_frame()[0], 2.0);
        assert!(jb.is_empty());
    }

    #[test]
    fn noop_aec_leaves_mic_untouched() {
        let mut aec = NoopAec;
        let mut mic = vec![0.1, -0.2, 0.3];
        aec.process(&mut mic, &[0.9, 0.9, 0.9]);
        assert_eq!(mic, vec![0.1, -0.2, 0.3]);
        aec.reset();
    }

    #[test]
    fn stub_mimi_encode_deterministic_and_input_sensitive() {
        let mut m = StubMimi::new(8);
        assert_eq!(m.num_codebooks(), 8);
        let silence = vec![0.0; FRAME_SAMPLES];
        let tone: Vec<f32> = (0..FRAME_SAMPLES)
            .map(|i| 0.5 * (2.0 * std::f32::consts::PI * 440.0 * i as f32 / 24_000.0).sin())
            .collect();
        let a = m.encode_frame(&tone);
        let b = m.encode_frame(&tone);
        assert_eq!(a, b);
        assert_eq!(a.len(), 8);
        assert!(a.iter().all(|&t| t < STUB_PAD_TOKEN));
        assert_ne!(a, m.encode_frame(&silence));
        assert_eq!(m.frames_encoded(), 3);
    }

    #[test]
    fn stub_mimi_decode_state_and_reset() {
        let mut m = StubMimi::new(8);
        let tokens = vec![10u32; 8];
        let f1 = m.decode_frame(&tokens);
        let f2 = m.decode_frame(&tokens);
        assert_eq!(f1.len(), FRAME_SAMPLES);
        assert!(f1.iter().all(|x| x.is_finite() && x.abs() <= 1.0));
        // Phase advances across frames: same tokens, different PCM.
        assert_ne!(f1, f2);
        m.reset();
        assert_eq!(m.frames_decoded(), 0);
        assert_eq!(m.decode_frame(&tokens), f1);
        // All-pad decodes to silence.
        let silence = m.decode_frame(&[STUB_PAD_TOKEN; 8]);
        assert!(silence.iter().all(|&x| x == 0.0));
    }
}
