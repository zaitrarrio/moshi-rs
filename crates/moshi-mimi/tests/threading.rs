//! Threaded encode/decode must be bitwise identical to serial.
//!
//! Uses a medium synthetic config (not `tiny`, whose shapes fall
//! below the parallel thresholds and would only test the serial
//! path): SEANet stages 32..512 channels, transformer d256/ff1024,
//! RVQ 512 bins x 128 — every parallel kernel (conv microkernel,
//! dot GEMM, conv-transpose, matvec, attention heads, RVQ nearest,
//! ELU/add) is exercised. Thread counts 3 (uneven chunks) and 4
//! are compared against 1.

use moshi_audio::FRAME_SAMPLES;
use moshi_mimi::{Mimi, MimiConfig};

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
    let prev = moshi_mimi::threads();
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
    moshi_mimi::set_threads(prev);
}
