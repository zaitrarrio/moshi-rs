//! `Mimi::split` halves must reproduce the unsplit codec exactly,
//! including when encode and decode run concurrently on two
//! threads (the moshi-server pipeline shape).

use moshi_audio::FRAME_SAMPLES;
use moshi_mimi::{Mimi, MimiConfig};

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
fn split_matches_unsplit_sequential() {
    let pcm = chirp(6);
    let mut whole = Mimi::synthetic(MimiConfig::tiny(), 42);
    let (mut enc, mut dec) = Mimi::synthetic(MimiConfig::tiny(), 42).split();
    assert_eq!(enc.num_codebooks(), whole.num_codebooks());
    assert_eq!(dec.num_codebooks(), whole.num_codebooks());
    for frame in pcm.chunks(FRAME_SAMPLES) {
        let want_tokens = whole.encode_frame(frame);
        let got_tokens = enc.encode_frame(frame);
        assert_eq!(got_tokens, want_tokens);
        // Decode the same token frame through both decoders.
        assert_eq!(
            dec.decode_frame(&got_tokens),
            whole.decode_frame(&want_tokens)
        );
    }
    // Reset of each half restores initial behaviour independently.
    enc.reset();
    dec.reset();
    whole.reset();
    let tokens = enc.encode_frame(&pcm[..FRAME_SAMPLES]);
    assert_eq!(tokens, whole.encode_frame(&pcm[..FRAME_SAMPLES]));
    assert_eq!(dec.decode_frame(&tokens), whole.decode_frame(&tokens));
}

#[test]
fn split_concurrent_encode_decode_matches_unsplit() {
    let pcm = chirp(8);
    // Reference: unsplit, sequential.
    let mut whole = Mimi::synthetic(MimiConfig::tiny(), 7);
    let want_tokens: Vec<Vec<u32>> = pcm
        .chunks(FRAME_SAMPLES)
        .map(|f| whole.encode_frame(f))
        .collect();
    let want_pcm: Vec<Vec<f32>> = want_tokens.iter().map(|t| whole.decode_frame(t)).collect();

    // Split: decoder on a worker thread fed through a bounded
    // channel while the main thread keeps encoding — exactly the
    // server pipeline. Results must be bitwise identical.
    let (mut enc, mut dec) = Mimi::synthetic(MimiConfig::tiny(), 7).split();
    let (tx, rx) = std::sync::mpsc::sync_channel::<Vec<u32>>(2);
    let worker = std::thread::spawn(move || {
        let mut out = Vec::new();
        while let Ok(tokens) = rx.recv() {
            out.push(dec.decode_frame(&tokens));
        }
        out
    });
    let mut got_tokens = Vec::new();
    for frame in pcm.chunks(FRAME_SAMPLES) {
        let tokens = enc.encode_frame(frame);
        tx.send(tokens.clone()).unwrap();
        got_tokens.push(tokens);
    }
    drop(tx);
    let got_pcm = worker.join().unwrap();
    assert_eq!(got_tokens, want_tokens);
    assert_eq!(got_pcm, want_pcm);
}
