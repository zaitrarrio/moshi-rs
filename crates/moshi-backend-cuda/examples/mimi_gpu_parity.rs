//! GPU Mimi SEANet parity + bench harness (docs/MIMI-GPU.md).
//! Needs `--features cuda` and a real NVIDIA GPU; without the
//! feature it just explains itself.
//!
//! ```bash
//! # Real weights (the L4 gate): exact-token parity + timing A/B.
//! cargo run --release -p moshi-backend-cuda --features cuda \
//!   --example mimi_gpu_parity -- --weights /tmp/weights/mimi.safetensors --frames 200
//! # Synthetic tiny config (smoke only, not speech, small shapes).
//! cargo run --release -p moshi-backend-cuda --features cuda \
//!   --example mimi_gpu_parity -- --synthetic --frames 50
//! ```
//!
//! Parity: CPU SEANet latent vs GPU SEANet latent (max |diff|,
//! exact-element fraction), tokens through identical CPU tails
//! (must match exactly; exit code 2 on any mismatch), decode PCM
//! through identical CPU heads + CPU/GPU SEANet. Bench: full
//! hybrid encode/decode (GPU SEANet + CPU tail/head) vs full CPU,
//! per-frame p50/p95 after warmup, same process/threads.

#[cfg(not(feature = "cuda"))]
fn main() {
    eprintln!(
        "mimi_gpu_parity needs --features cuda and a real NVIDIA GPU; \
         see docs/MIMI-GPU.md"
    );
}

#[cfg(feature = "cuda")]
fn main() {
    use std::time::Instant;

    use moshi_backend_cuda::mimi::{GpuMimiDecoder, GpuMimiEncoder, FRAME_SAMPLES};
    use moshi_mimi::{Mimi, MimiConfig};

    let args: Vec<String> = std::env::args().collect();
    let mut weights: Option<String> = None;
    let mut synthetic = false;
    let mut frames = 200usize;
    let mut warmup = 20usize;
    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--weights" => {
                weights = Some(args.get(i + 1).expect("--weights <path>").clone());
                i += 2;
            }
            "--synthetic" => {
                synthetic = true;
                i += 1;
            }
            "--frames" => {
                frames = args
                    .get(i + 1)
                    .expect("--frames <n>")
                    .parse()
                    .expect("frames");
                i += 2;
            }
            "--warmup" => {
                warmup = args
                    .get(i + 1)
                    .expect("--warmup <n>")
                    .parse()
                    .expect("warmup");
                i += 2;
            }
            other => panic!("unknown arg {other}"),
        }
    }
    assert!(
        synthetic ^ weights.is_some(),
        "pass exactly one of --weights/--synthetic"
    );

    let cfg = if synthetic {
        MimiConfig::tiny()
    } else {
        MimiConfig::v0_1(8)
    };
    let load = |cfg: &MimiConfig| -> Mimi {
        if synthetic {
            Mimi::synthetic(cfg.clone(), 42)
        } else {
            Mimi::load_safetensors(cfg.clone(), weights.as_ref().unwrap())
                .expect("load mimi weights")
        }
    };

    // A: CPU SEANet reference. B: GPU hybrid. C: CPU tail/head for
    // the reference token/PCM path (identical state evolution).
    let (mut cpu_enc, mut cpu_dec) = load(&cfg).split();
    let (gpu_enc_half, gpu_dec_half) = load(&cfg).split();
    let mut gpu_enc = GpuMimiEncoder::new(0, gpu_enc_half).expect("gpu encoder");
    let mut gpu_dec = GpuMimiDecoder::new(0, gpu_dec_half).expect("gpu decoder");
    let (tail_half, head_half) = load(&cfg).split();
    let (_w, mut cpu_tail) = tail_half.into_hybrid();
    let (_w, mut cpu_head) = head_half.into_hybrid();

    println!(
        "mimi_gpu_parity synthetic={synthetic} frames={frames} warmup={warmup} \
         enc_launches={} dec_launches={} enc_macs={} dec_macs={} resident_bytes={}",
        gpu_enc.plan().launch_count(),
        gpu_dec.plan().launch_count(),
        gpu_enc.plan().macs,
        gpu_dec.plan().macs,
        gpu_enc.plan().resident_bytes() + gpu_dec.plan().resident_bytes(),
    );

    // Deterministic chirp + tones, speech-band-ish energy.
    let total = warmup + frames;
    let pcm: Vec<f32> = (0..total * FRAME_SAMPLES)
        .map(|n| {
            let t = n as f32 / 24_000.0;
            let f = 200.0 + 1800.0 * (t / (total as f32 * 0.08));
            0.30 * (2.0 * std::f32::consts::PI * f * t).sin()
                + 0.15 * (2.0 * std::f32::consts::PI * 440.0 * t).sin()
        })
        .collect();
    let frame = |idx: usize| &pcm[idx * FRAME_SAMPLES..(idx + 1) * FRAME_SAMPLES];

    // ---- parity (warmup frames advance all states equally) ----
    let mut latent_max = 0.0f32;
    let mut latent_exact = 0usize;
    let mut latent_elems = 0usize;
    let mut token_match = 0usize;
    let mut token_total = 0usize;
    let mut pcm_max = 0.0f32;
    let mut first_mismatch: Option<String> = None;
    for idx in 0..total {
        let cpu_latent = cpu_enc.encode_seanet_frame(frame(idx));
        let gpu_latent = gpu_enc
            .encode_seanet_frame(frame(idx))
            .expect("gpu seanet enc");
        if idx >= warmup {
            for (a, b) in cpu_latent.iter().zip(&gpu_latent) {
                latent_max = latent_max.max((a - b).abs());
                latent_exact += usize::from(a.to_bits() == b.to_bits());
                latent_elems += 1;
            }
        }
        let cpu_tokens = cpu_tail.encode_seanet_latent(&cpu_latent);
        let gpu_tokens = gpu_enc.tail_mut().encode_seanet_latent(&gpu_latent);
        if idx >= warmup {
            for (a, b) in cpu_tokens.iter().zip(&gpu_tokens) {
                token_total += 1;
                token_match += usize::from(a == b);
                if a != b && first_mismatch.is_none() {
                    first_mismatch = Some(format!(
                        "frame {idx}: cpu {cpu_tokens:?} gpu {gpu_tokens:?}"
                    ));
                }
            }
        }
        // Decode parity on the CPU tokens (same tokens both sides).
        let cpu_dec_latent = cpu_head.decode_to_seanet_latent(&cpu_tokens);
        let gpu_dec_latent = gpu_dec.head_mut().decode_to_seanet_latent(&cpu_tokens);
        debug_assert_eq!(
            cpu_dec_latent, gpu_dec_latent,
            "CPU heads must agree bitwise"
        );
        let cpu_pcm = cpu_dec.decode_seanet_frame(&cpu_dec_latent);
        let gpu_pcm = gpu_dec
            .decode_seanet_frame(&gpu_dec_latent)
            .expect("gpu seanet dec");
        if idx >= warmup {
            for (a, b) in cpu_pcm.iter().zip(&gpu_pcm) {
                pcm_max = pcm_max.max((a - b).abs());
            }
        }
    }
    println!(
        "parity latent_max_abs_diff={latent_max:.3e} latent_exact={latent_exact}/{latent_elems} \
         tokens_match={token_match}/{token_total} decode_pcm_max_abs_diff={pcm_max:.3e}"
    );
    if let Some(m) = &first_mismatch {
        println!("first token mismatch: {m}");
    }

    // ---- bench: full hybrid vs full CPU, reset + warmup each ----
    let bench = |name: &str, mut ms: Vec<f64>| {
        ms.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let p = |q: f64| ms[((ms.len() as f64 * q) as usize).min(ms.len() - 1)];
        println!(
            "bench {name}: p50 {:.2} ms p95 {:.2} ms max {:.2} ms (n={})",
            p(0.50),
            p(0.95),
            ms[ms.len() - 1],
            ms.len()
        );
    };

    gpu_enc.reset().expect("gpu enc reset");
    gpu_dec.reset().expect("gpu dec reset");
    let mut gpu_tokens = Vec::new();
    for idx in 0..warmup {
        let t = gpu_enc.encode_frame(frame(idx)).expect("gpu enc warmup");
        let _ = gpu_dec.decode_frame(&t).expect("gpu dec warmup");
    }
    let (mut enc_ms, mut dec_ms) = (Vec::new(), Vec::new());
    for idx in warmup..total {
        let t0 = Instant::now();
        let t = gpu_enc.encode_frame(frame(idx)).expect("gpu enc");
        enc_ms.push(t0.elapsed().as_secs_f64() * 1e3);
        let t0 = Instant::now();
        let _ = gpu_dec.decode_frame(&t).expect("gpu dec");
        dec_ms.push(t0.elapsed().as_secs_f64() * 1e3);
        gpu_tokens.push(t);
    }
    bench("gpu_hybrid_encode", enc_ms);
    bench("gpu_hybrid_decode", dec_ms);

    let (mut cpu_enc2, mut cpu_dec2) = load(&cfg).split();
    for idx in 0..warmup {
        let t = cpu_enc2.encode_frame(frame(idx));
        let _ = cpu_dec2.decode_frame(&t);
    }
    let (mut enc_ms, mut dec_ms) = (Vec::new(), Vec::new());
    for idx in warmup..total {
        let t0 = Instant::now();
        let t = cpu_enc2.encode_frame(frame(idx));
        enc_ms.push(t0.elapsed().as_secs_f64() * 1e3);
        let t0 = Instant::now();
        let _ = cpu_dec2.decode_frame(&t);
        dec_ms.push(t0.elapsed().as_secs_f64() * 1e3);
    }
    bench("cpu_encode", enc_ms);
    bench("cpu_decode", dec_ms);
    println!("mimi_threads={}", moshi_mimi::threads());

    if token_match != token_total {
        eprintln!("TOKEN PARITY FAILED: {token_match}/{token_total}");
        std::process::exit(2);
    }
    println!("TOKEN PARITY OK ({token_match}/{token_total})");
}
