//! Threaded encode/decode must be bitwise identical to serial.
//!
//! Uses a medium synthetic config (not `tiny`, whose shapes fall
//! below the parallel thresholds and would only test the serial
//! path): SEANet stages 32..512 channels, transformer d256/ff1024,
//! RVQ 512 bins x 128 — every parallel kernel (conv microkernel,
//! dot GEMM, conv-transpose, matvec, attention heads, RVQ nearest,
//! ELU/add) is exercised. Thread counts 3 (uneven chunks) and 4
//! are compared against 1. Asymmetric per-direction pool sizes
//! (enc != dec), including split halves running concurrently the
//! way the server pipeline drives them, are compared against the
//! serial reference too.

use std::sync::Mutex;

use moshi_audio::FRAME_SAMPLES;
use moshi_mimi::{Mimi, MimiConfig};

/// Pool thread counts are process-global; tests in this binary
/// that mutate them must not run concurrently.
static TEST_LOCK: Mutex<()> = Mutex::new(());

fn test_guard() -> std::sync::MutexGuard<'static, ()> {
    TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner())
}

fn medium() -> MimiConfig {
    MimiConfig {
        dimension: 256,
        n_filters: 32,
        ratios: vec![8, 6, 5, 4],
        kernel_size: 7,
        residual_kernel_size: 3,
        last_kernel_size: 3,
        compress: 2,
        transformer_layers: 2,
        transformer_heads: 4,
        transformer_ff: 1024,
        transformer_context: 250,
        quantizer_dim: 128,
        quantizer_bins: 512,
        num_codebooks: 8,
        downsample_stride: 2,
    }
}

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

fn assert_bits_eq(a: &[u32], b: &[u32], what: &str) {
    assert_eq!(a.len(), b.len(), "{what}: length");
    if let Some(i) = a.iter().zip(b).position(|(x, y)| x != y) {
        panic!(
            "{what}: first diff at {i}: {:#010x} vs {:#010x}",
            a[i], b[i]
        );
    }
}

fn run(threads: usize, pcm: &[f32]) -> (Vec<Vec<u32>>, Vec<u32>) {
    moshi_mimi::set_threads(threads);
    let mut mimi = Mimi::synthetic(medium(), 42);
    let tokens: Vec<Vec<u32>> = pcm
        .chunks(FRAME_SAMPLES)
        .map(|f| mimi.encode_frame(f))
        .collect();
    let decoded: Vec<u32> = tokens
        .iter()
        .flat_map(|t| mimi.decode_frame(t))
        .map(|x| x.to_bits())
        .collect();
    (tokens, decoded)
}

#[test]
fn threaded_bitwise_equals_serial() {
    let _guard = test_guard();
    let (prev_enc, prev_dec) = (moshi_mimi::encode_threads(), moshi_mimi::decode_threads());
    let pcm = chirp(4);
    let (tokens1, pcm1) = run(1, &pcm);
    for threads in [3, 4] {
        let (tokens, decoded) = run(threads, &pcm);
        assert_eq!(tokens, tokens1, "tokens differ at {threads} threads");
        assert_bits_eq(
            &decoded,
            &pcm1,
            &format!("decode PCM bits at {threads} threads"),
        );
    }
    // One-shot paths: threaded bitwise equals serial one-shot
    // (streaming vs one-shot may differ in last bits by design —
    // overlap-add association — so compare like with like).
    moshi_mimi::set_threads(1);
    let mimi = Mimi::synthetic(medium(), 42);
    let oneshot_tokens1 = mimi.encode_oneshot(&pcm);
    let oneshot_bits1: Vec<u32> = mimi
        .decode_oneshot(&tokens1)
        .iter()
        .map(|x| x.to_bits())
        .collect();
    moshi_mimi::set_threads(4);
    assert_eq!(mimi.encode_oneshot(&pcm), oneshot_tokens1);
    let oneshot_bits: Vec<u32> = mimi
        .decode_oneshot(&tokens1)
        .iter()
        .map(|x| x.to_bits())
        .collect();
    assert_bits_eq(&oneshot_bits, &oneshot_bits1, "oneshot decode PCM bits");
    moshi_mimi::set_encode_threads(prev_enc);
    moshi_mimi::set_decode_threads(prev_dec);
}

/// Per-direction pools at asymmetric sizes: sequential unsplit
/// (enc 2 / dec 4) and the server pipeline shape — split halves,
/// decoder on a worker thread fed through a bounded channel while
/// the main thread keeps encoding (enc 3 / dec 2) — must both be
/// bitwise identical to the fully serial codec. This is the
/// regression test for cross-direction dispatch: encode and
/// decode kernels now run concurrently on separate pools, and
/// chunking differs per direction, yet no output bit may move.
#[test]
fn asymmetric_pools_concurrent_bitwise_equals_serial() {
    let _guard = test_guard();
    let (prev_enc, prev_dec) = (moshi_mimi::encode_threads(), moshi_mimi::decode_threads());
    let pcm = chirp(6);
    let (tokens1, pcm1) = run(1, &pcm);

    // Sequential, asymmetric the other way round.
    moshi_mimi::set_encode_threads(2);
    moshi_mimi::set_decode_threads(4);
    let mut mimi = Mimi::synthetic(medium(), 42);
    let tokens: Vec<Vec<u32>> = pcm
        .chunks(FRAME_SAMPLES)
        .map(|f| mimi.encode_frame(f))
        .collect();
    assert_eq!(tokens, tokens1, "tokens differ at enc=2/dec=4");
    let decoded: Vec<u32> = tokens
        .iter()
        .flat_map(|t| mimi.decode_frame(t))
        .map(|x| x.to_bits())
        .collect();
    assert_bits_eq(&decoded, &pcm1, "decode PCM bits at enc=2/dec=4");

    // Concurrent split halves (pipeline shape), enc=3/dec=2.
    moshi_mimi::set_encode_threads(3);
    moshi_mimi::set_decode_threads(2);
    let (mut enc, mut dec) = Mimi::synthetic(medium(), 42).split();
    let (tx, rx) = std::sync::mpsc::sync_channel::<Vec<u32>>(2);
    let worker = std::thread::spawn(move || {
        let mut out = Vec::new();
        while let Ok(tokens) = rx.recv() {
            out.extend(dec.decode_frame(&tokens).iter().map(|x| x.to_bits()));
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
    assert_eq!(
        got_tokens, tokens1,
        "concurrent tokens differ at enc=3/dec=2"
    );
    assert_bits_eq(&got_pcm, &pcm1, "concurrent decode PCM bits at enc=3/dec=2");

    moshi_mimi::set_encode_threads(prev_enc);
    moshi_mimi::set_decode_threads(prev_dec);
}
