//! Per-frame encode/decode timing harness (release).
//!
//! Usage:
//! ```bash
//! cargo run --release -p moshi-mimi --example bench -- \
//!   ~/workspace/moshi-spike/cache/tokenizer-e351c8d8-checkpoint125.safetensors [frames] [warmup]
//! MOSHI_MIMI_THREADS=4 cargo run --release -p moshi-mimi --example bench -- synthetic
//! ```
//! `synthetic` uses seeded v0.1-shaped weights (timing only, not a
//! trained codec). Prints median/min/mean ms per 80 ms frame plus
//! token/PCM checksums so runs at different thread counts can be
//! compared for exact parity. Set MOSHI_MIMI_PROFILE=1 for the
//! component breakdown (SEANet / transformer / RVQ).

use std::time::Instant;

use moshi_audio::FRAME_SAMPLES;
use moshi_mimi::{Mimi, MimiConfig};

fn signal(frames: usize) -> Vec<f32> {
    let n = frames * FRAME_SAMPLES;
    (0..n)
        .map(|i| {
            let t = i as f32 / 24_000.0;
            let env = 0.6 + 0.4 * (2.0 * std::f32::consts::PI * 3.0 * t).sin();
            env * (0.35 * (2.0 * std::f32::consts::PI * 440.0 * t).sin()
                + 0.25 * (2.0 * std::f32::consts::PI * 220.0 * t).sin())
        })
        .collect()
}

fn stats(name: &str, mut ms: Vec<f64>) {
    ms.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let mean = ms.iter().sum::<f64>() / ms.len() as f64;
    println!(
        "{name}: median {:.2} ms  min {:.2}  mean {:.2}  p90 {:.2}  (n={})",
        ms[ms.len() / 2],
        ms[0],
        mean,
        ms[(ms.len() as f64 * 0.9) as usize],
        ms.len()
    );
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let src = args.get(1).map(String::as_str).unwrap_or("synthetic");
    let frames: usize = args.get(2).map(|s| s.parse().unwrap()).unwrap_or(40);
    let warmup: usize = args.get(3).map(|s| s.parse().unwrap()).unwrap_or(60);
    // Optional 4th arg: comma thread list, e.g. 1,2,4,8 (both
    // pools) or encxdec pairs, e.g. 2x4,3x3,3x4,4x3. Each entry
    // re-runs warmup+timed from reset state in-process. Note this
    // bench is sequential (encode then decode), so it sizes each
    // direction in isolation; concurrent contention only shows
    // in the pipelined server e2e.
    let thread_list: Vec<(usize, usize)> = args
        .get(4)
        .map(|s| {
            s.split(',')
                .map(|v| match v.trim().split_once('x') {
                    Some((e, d)) => (e.trim().parse().unwrap(), d.trim().parse().unwrap()),
                    None => {
                        let n: usize = v.trim().parse().unwrap();
                        (n, n)
                    }
                })
                .collect()
        })
        .unwrap_or_else(|| vec![(moshi_mimi::encode_threads(), moshi_mimi::decode_threads())]);

    let t0 = Instant::now();
    let mut mimi = if src == "synthetic" {
        Mimi::synthetic(MimiConfig::v0_1(8), 42)
    } else {
        Mimi::load_safetensors(MimiConfig::v0_1(8), src).expect("load weights")
    };
    println!(
        "source={src} loaded/built in {:.2?}; enc_threads={} dec_threads={} spin={} \
         env(enc/dec/legacy/spin)={:?}/{:?}/{:?}/{:?} available_parallelism={:?}",
        t0.elapsed(),
        moshi_mimi::encode_threads(),
        moshi_mimi::decode_threads(),
        moshi_mimi::spin_iterations(),
        std::env::var("MOSHI_MIMI_ENC_THREADS").ok(),
        std::env::var("MOSHI_MIMI_DEC_THREADS").ok(),
        std::env::var("MOSHI_MIMI_THREADS").ok(),
        std::env::var("MOSHI_MIMI_SPIN").ok(),
        std::thread::available_parallelism().map(|n| n.get())
    );

    let pcm = signal(warmup + frames);
    for &(enc_threads, dec_threads) in &thread_list {
        moshi_mimi::set_encode_threads(enc_threads);
        moshi_mimi::set_decode_threads(dec_threads);
        mimi.reset();
        println!("--- enc_threads={enc_threads} dec_threads={dec_threads} ---");
        // Warmup: prime streaming state and grow KV caches toward the
        // 250-position context (2 positions/frame).
        let mut tokens: Vec<Vec<u32>> = Vec::new();
        for f in pcm[..warmup * FRAME_SAMPLES].chunks(FRAME_SAMPLES) {
            tokens.push(mimi.encode_frame(f));
        }
        for t in &tokens {
            let _ = mimi.decode_frame(t);
        }

        moshi_mimi::profile_reset();
        let mut enc_ms = Vec::new();
        let mut timed_tokens: Vec<Vec<u32>> = Vec::new();
        for f in pcm[warmup * FRAME_SAMPLES..].chunks(FRAME_SAMPLES) {
            let t0 = Instant::now();
            timed_tokens.push(mimi.encode_frame(f));
            enc_ms.push(t0.elapsed().as_secs_f64() * 1e3);
        }
        let mut dec_ms = Vec::new();
        let mut pcm_sum = 0f64;
        let mut pcm_bits: u64 = 0;
        for t in &timed_tokens {
            let t0 = Instant::now();
            let out = mimi.decode_frame(t);
            dec_ms.push(t0.elapsed().as_secs_f64() * 1e3);
            for (i, x) in out.iter().enumerate() {
                pcm_sum += *x as f64;
                pcm_bits ^= (x.to_bits() as u64).rotate_left((i % 61) as u32);
            }
        }
        stats("encode", enc_ms);
        stats("decode", dec_ms);
        println!(
            "timed tokens: {:?}",
            &timed_tokens[..3.min(timed_tokens.len())]
        );
        let tok_checksum: u64 = timed_tokens
            .iter()
            .flatten()
            .fold(0u64, |a, t| a.wrapping_mul(1_000_003) ^ *t as u64);
        println!(
            "token_checksum={tok_checksum:#018x} pcm_sum={pcm_sum:.6} pcm_bits_xor={pcm_bits:#018x}"
        );
        print!("{}", moshi_mimi::profile_report());
    }
}
