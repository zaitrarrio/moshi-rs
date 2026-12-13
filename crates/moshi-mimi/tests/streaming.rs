//! Frame-boundary continuity at synthetic (tiny) config: streaming
//! in 80 ms chunks must reproduce one-shot encode/decode, and reset
//! must restore exact initial behaviour.

use moshi_audio::{MimiCodec, FRAME_SAMPLES};
use moshi_mimi::{Mimi, MimiConfig, PAD_TOKEN};

fn chirp(frames: usize) -> Vec<f32> {
    let n = frames * FRAME_SAMPLES;
    (0..n)
        .map(|i| {
            let t = i as f32 / 24_000.0;
            let f = 100.0 + 900.0 * (i as f32 / n as f32);
            0.5 * (2.0 * std::f32::consts::PI * f * t).sin()
        })
        .collect()
}

#[test]
fn streaming_encode_matches_oneshot() {
    let pcm = chirp(6);
    let mut mimi = Mimi::synthetic(MimiConfig::tiny(), 42);
    let streamed: Vec<Vec<u32>> = pcm
        .chunks(FRAME_SAMPLES)
        .map(|f| mimi.encode_frame(f))
        .collect();
    assert_eq!(streamed.len(), 6);
    assert!(streamed.iter().all(|t| t.len() == 8));
    assert!(streamed.iter().flatten().all(|&t| t < 64));
    let oneshot = mimi.encode_oneshot(&pcm);
    assert_eq!(streamed, oneshot);
}

#[test]
fn streaming_decode_matches_oneshot() {
    let frames: Vec<Vec<u32>> = (0..6)
        .map(|f| (0..8).map(|c| ((f * 7 + c * 13) % 64) as u32).collect())
        .collect();
    let mut mimi = Mimi::synthetic(MimiConfig::tiny(), 7);
    let streamed: Vec<f32> = frames.iter().flat_map(|t| mimi.decode_frame(t)).collect();
    assert_eq!(streamed.len(), 6 * FRAME_SAMPLES);
    assert!(streamed.iter().all(|x| x.is_finite()));
    let oneshot = mimi.decode_oneshot(&frames);
    let max_diff = streamed
        .iter()
        .zip(&oneshot)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(max_diff < 1e-5, "max diff {max_diff}");
}

#[test]
fn reset_determinism_and_direction_independence() {
    let pcm = chirp(3);
    let mut mimi = Mimi::synthetic(MimiConfig::tiny(), 99);
    let first: Vec<Vec<u32>> = pcm
        .chunks(FRAME_SAMPLES)
        .map(|f| mimi.encode_frame(f))
        .collect();
    let dec_first = mimi.decode_frame(&first[0]);
    // More traffic in both directions, then reset: exact replay.
    let _ = mimi.encode_frame(&pcm[..FRAME_SAMPLES]);
    let _ = mimi.decode_frame(&first[1]);
    mimi.reset();
    let replay: Vec<Vec<u32>> = pcm
        .chunks(FRAME_SAMPLES)
        .map(|f| mimi.encode_frame(f))
        .collect();
    assert_eq!(first, replay);
    assert_eq!(dec_first, mimi.decode_frame(&first[0]));
    // Resetting decode must not disturb encode state.
    let mut a = Mimi::synthetic(MimiConfig::tiny(), 99);
    let mut b = Mimi::synthetic(MimiConfig::tiny(), 99);
    for f in pcm.chunks(FRAME_SAMPLES) {
        assert_eq!(a.encode_frame(f), b.encode_frame(f));
        let _ = a.decode_frame(&[1; 8]);
        a.reset_decode();
    }
}

#[test]
fn context_window_pruning_still_continuous() {
    // Tiny context (4 previous positions = 5 keys) forces KV
    // pruning within a few frames; streaming must still equal
    // one-shot, which prunes identically.
    let mut cfg = MimiConfig::tiny();
    cfg.transformer_context = 4;
    let pcm = chirp(8);
    let mut mimi = Mimi::synthetic(cfg, 5);
    let streamed: Vec<Vec<u32>> = pcm
        .chunks(FRAME_SAMPLES)
        .map(|f| mimi.encode_frame(f))
        .collect();
    assert_eq!(streamed, mimi.encode_oneshot(&pcm));
    let streamed_pcm: Vec<f32> = streamed.iter().flat_map(|t| mimi.decode_frame(t)).collect();
    let oneshot_pcm = mimi.decode_oneshot(&streamed);
    let max_diff = streamed_pcm
        .iter()
        .zip(&oneshot_pcm)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(max_diff < 1e-5, "max diff {max_diff}");
}

#[test]
fn trait_surface_and_pad_tokens() {
    let mut mimi = Mimi::synthetic(MimiConfig::tiny(), 3);
    assert_eq!(MimiCodec::num_codebooks(&mimi), 8);
    let tokens = MimiCodec::encode_frame(&mut mimi, &chirp(1));
    assert_eq!(tokens.len(), 8);
    let pcm = MimiCodec::decode_frame(&mut mimi, &tokens);
    assert_eq!(pcm.len(), FRAME_SAMPLES);
    // All-pad decodes to finite PCM (zero latent through decoder),
    // not a panic; short token slices are padded by the trait.
    let pad_pcm = MimiCodec::decode_frame(&mut mimi, &[PAD_TOKEN; 8]);
    assert!(pad_pcm.iter().all(|x| x.is_finite()));
    let short = MimiCodec::decode_frame(&mut mimi, &[1, 2]);
    assert_eq!(short.len(), FRAME_SAMPLES);
    MimiCodec::reset(&mut mimi);
}

#[test]
fn synthetic_roundtrip_shape_and_token_stability() {
    // Synthetic weights reconstruct nothing meaningful; this only
    // pins shapes/finiteness/determinism of the full loop.
    let pcm = chirp(4);
    let mut mimi = Mimi::synthetic(MimiConfig::tiny(), 1234);
    let tokens: Vec<Vec<u32>> = pcm
        .chunks(FRAME_SAMPLES)
        .map(|f| mimi.encode_frame(f))
        .collect();
    let decoded: Vec<f32> = tokens.iter().flat_map(|t| mimi.decode_frame(t)).collect();
    assert_eq!(decoded.len(), pcm.len());
    assert!(decoded.iter().all(|x| x.is_finite()));
    // Same input after reset -> identical tokens (stability).
    mimi.reset();
    let again: Vec<Vec<u32>> = pcm
        .chunks(FRAME_SAMPLES)
        .map(|f| mimi.encode_frame(f))
        .collect();
    assert_eq!(tokens, again);
}
