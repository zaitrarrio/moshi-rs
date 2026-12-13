//! Real-weights parity harness (not a test; weights are never
//! bundled). Usage:
//!
//! ```bash
//! cargo run --release -p moshi-mimi --example parity -- \
//!   ~/workspace/moshi-spike/cache/tokenizer-e351c8d8-checkpoint125.safetensors [frames]
//! ```
//!
//! Encodes a chirp + tone signal frame-by-frame, decodes it back,
//! and reports SNR/cosine (overall and skipping the first frame,
//! where causal state is still priming), token determinism across
//! reset, decode-from-fixed-tokens stats, streaming-vs-oneshot
//! agreement, and per-frame CPU time.

use std::time::Instant;

use moshi_audio::FRAME_SAMPLES;
use moshi_mimi::{Mimi, MimiConfig};

fn signal(frames: usize) -> Vec<f32> {
    let n = frames * FRAME_SAMPLES;
    (0..n)
        .map(|i| {
            let t = i as f32 / 24_000.0;
            // Chirp 100 -> 4000 Hz plus a steady 220 Hz tone,
            // amplitude-enveloped like a vowel-ish burst train.
            let phase = 2.0
                * std::f32::consts::PI
                * (100.0 * t + 0.5 * (3900.0 / (n as f32 / 24_000.0)) * t * t);
            let env = 0.6 + 0.4 * (2.0 * std::f32::consts::PI * 3.0 * t).sin();
            env * (0.35 * phase.sin() + 0.25 * (2.0 * std::f32::consts::PI * 220.0 * t).sin())
        })
        .collect()
}

fn metrics(reference: &[f32], got: &[f32]) -> (f64, f64) {
    let (mut sig, mut err, mut dot, mut a2, mut b2) = (0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64);
    for (a, b) in reference.iter().zip(got) {
        let (a, b) = (*a as f64, *b as f64);
        sig += a * a;
        err += (a - b) * (a - b);
        dot += a * b;
        a2 += a * a;
        b2 += b * b;
    }
    let snr = 10.0 * (sig / err.max(1e-20)).log10();
    let cos = dot / (a2.sqrt() * b2.sqrt()).max(1e-20);
    (snr, cos)
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let path = args.get(1).unwrap_or_else(|| {
        eprintln!("usage: parity <tokenizer.safetensors> [frames]");
        std::process::exit(2);
    });
    let frames: usize = args.get(2).map(|s| s.parse().unwrap()).unwrap_or(25);

    let t0 = Instant::now();
    let codebooks: usize = args.get(3).map(|s| s.parse().unwrap()).unwrap_or(8);
    let mut mimi = Mimi::load_safetensors(MimiConfig::v0_1(codebooks), path).expect("load weights");
    println!("loaded {path} in {:.2?}", t0.elapsed());

    let pcm = signal(frames);

    let t0 = Instant::now();
    let tokens: Vec<Vec<u32>> = pcm
        .chunks(FRAME_SAMPLES)
        .map(|f| mimi.encode_frame(f))
        .collect();
    let encode_time = t0.elapsed();

    let t0 = Instant::now();
    let decoded: Vec<f32> = tokens.iter().flat_map(|t| mimi.decode_frame(t)).collect();
    let decode_time = t0.elapsed();

    let (snr, cos) = metrics(&pcm, &decoded);
    let (snr_skip, cos_skip) = metrics(&pcm[FRAME_SAMPLES..], &decoded[FRAME_SAMPLES..]);
    println!("frames={frames} tokens/frame={}", tokens[0].len());
    println!("first frame tokens: {:?}", tokens[0]);
    println!("second frame tokens: {:?}", tokens[1]);
    println!("roundtrip SNR {snr:.2} dB, cosine {cos:.4} (all frames)");
    println!("roundtrip SNR {snr_skip:.2} dB, cosine {cos_skip:.4} (skip frame 0)");
    let rms_in = (pcm.iter().map(|x| x * x).sum::<f32>() / pcm.len() as f32).sqrt();
    let rms_out = (decoded.iter().map(|x| x * x).sum::<f32>() / decoded.len() as f32).sqrt();
    let peak_out = decoded.iter().fold(0.0f32, |m, x| m.max(x.abs()));
    println!("rms in {rms_in:.4}, rms out {rms_out:.4}, peak out {peak_out:.4}");

    // Lag scan: is the reconstruction time-shifted vs the input?
    // (Causal codecs can have an effective delay; SNR at lag 0 is
    // the headline number either way.)
    let mut best = (0isize, f64::NEG_INFINITY);
    for lag in (-1920isize..=1920).step_by(80) {
        let (a, b) = if lag >= 0 {
            (&pcm[..pcm.len() - lag as usize], &decoded[lag as usize..])
        } else {
            (
                &pcm[(-lag) as usize..],
                &decoded[..decoded.len() - (-lag) as usize],
            )
        };
        let (snr_lag, _) = metrics(a, b);
        if snr_lag > best.1 {
            best = (lag, snr_lag);
        }
    }
    println!("best lag {} samples: SNR {:.2} dB", best.0, best.1);

    // Token stability: reset + re-encode must be identical, and
    // one-shot encode must match streaming token-for-token.
    mimi.reset();
    let tokens2: Vec<Vec<u32>> = pcm
        .chunks(FRAME_SAMPLES)
        .map(|f| mimi.encode_frame(f))
        .collect();
    println!("token determinism across reset: {}", tokens == tokens2);
    let oneshot_tokens = mimi.encode_oneshot(&pcm);
    println!("streaming == oneshot tokens: {}", tokens == oneshot_tokens);
    let oneshot_pcm = mimi.decode_oneshot(&tokens);
    let max_diff = decoded
        .iter()
        .zip(&oneshot_pcm)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    println!("streaming vs oneshot decode max |diff|: {max_diff:.3e}");

    // Decode-only from fixed tokens.
    mimi.reset_decode();
    let fixed: Vec<f32> = (0..frames)
        .flat_map(|_| mimi.decode_frame(&vec![0; codebooks]))
        .collect();
    let rms_fixed = (fixed.iter().map(|x| x * x).sum::<f32>() / fixed.len() as f32).sqrt();
    let peak_fixed = fixed.iter().fold(0.0f32, |m, x| m.max(x.abs()));
    println!(
        "decode fixed all-zero tokens: rms {rms_fixed:.4}, peak {peak_fixed:.4}, finite {}",
        fixed.iter().all(|x| x.is_finite())
    );
    mimi.reset_decode();
    let pad: Vec<f32> = (0..4)
        .flat_map(|_| mimi.decode_frame(&vec![2048; codebooks]))
        .collect();
    let rms_pad = (pad.iter().map(|x| x * x).sum::<f32>() / pad.len() as f32).sqrt();
    println!("decode all-pad tokens: rms {rms_pad:.4}");

    // Speech-like harmonic stack (f0 gliding 110->140 Hz, formant-ish
    // harmonic rolloff, syllabic amplitude modulation).
    let harm: Vec<f32> = (0..frames * FRAME_SAMPLES)
        .map(|i| {
            let t = i as f32 / 24_000.0;
            let f0 = 110.0 + 30.0 * (i as f32 / (frames * FRAME_SAMPLES) as f32);
            let env = 0.55 + 0.45 * (2.0 * std::f32::consts::PI * 4.0 * t).sin();
            let mut v = 0.0;
            for h in 1..=24 {
                let amp = (-((h as f32 * f0 - 800.0) / 900.0).powi(2)).exp() / h as f32;
                v += amp * (2.0 * std::f32::consts::PI * h as f32 * f0 * t).sin();
            }
            env * 0.5 * v
        })
        .collect();
    mimi.reset();
    let harm_tokens: Vec<Vec<u32>> = harm
        .chunks(FRAME_SAMPLES)
        .map(|f| mimi.encode_frame(f))
        .collect();
    let harm_decoded: Vec<f32> = harm_tokens
        .iter()
        .flat_map(|t| mimi.decode_frame(t))
        .collect();
    let (snr_h, cos_h) = metrics(&harm, &harm_decoded);
    println!("harmonic-stack roundtrip SNR {snr_h:.2} dB, cosine {cos_h:.4}");

    println!(
        "encode {:.1} ms/frame, decode {:.1} ms/frame (CPU f32 reference, single thread)",
        encode_time.as_secs_f64() * 1000.0 / frames as f64,
        decode_time.as_secs_f64() * 1000.0 / frames as f64
    );
}
