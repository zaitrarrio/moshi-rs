//! Hardware verification driver for the CUDA forward
//! (docs/CUDA-FORWARD.md). Needs the `cuda` feature and a real
//! NVIDIA GPU; without the feature it just explains itself.
//!
//! ```bash
//! # Smoke: medium config, zero weights, no checkpoint needed.
//! cargo run --release -p moshi-backend-cuda --features cuda \
//!   --example cuda_forward -- --zero-medium --frames 10
//!
//! # Real weights: stock Q8 GGUF, greedy (parity mode), pad user codes.
//! cargo run --release -p moshi-backend-cuda --features cuda \
//!   --example cuda_forward -- --weights model.q8.gguf --frames 10 --greedy
//! ```

#[cfg(not(feature = "cuda"))]
fn main() {
    eprintln!(
        "cuda_forward needs --features cuda and a real NVIDIA GPU; \
         see docs/CUDA-FORWARD.md"
    );
}

#[cfg(feature = "cuda")]
fn main() {
    use std::time::Instant;

    use moshi_backend_cuda::forward::{
        CudaForward, CudaForwardConfig, FrameSampling, GgufByteSource, QuantKind, ZeroWeights,
    };
    use moshi_core::gguf::MmapGguf;

    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut weights: Option<String> = None;
    let mut zero_medium = false;
    let mut greedy = false;
    let mut frames = 10usize;
    let mut user = [2048u32; 8];
    let mut user_set = false;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--weights" => {
                i += 1;
                weights = Some(
                    args.get(i)
                        .cloned()
                        .unwrap_or_else(|| usage("--weights needs a path")),
                );
            }
            "--zero-medium" => zero_medium = true,
            "--greedy" => greedy = true,
            "--frames" => {
                i += 1;
                frames = args
                    .get(i)
                    .and_then(|v| v.parse().ok())
                    .unwrap_or_else(|| usage("--frames needs a number"));
            }
            "--user" => {
                i += 1;
                let spec = args
                    .get(i)
                    .cloned()
                    .unwrap_or_else(|| usage("--user needs 8 codes"));
                let codes: Vec<u32> = spec
                    .split(',')
                    .map(|v| {
                        v.trim()
                            .parse()
                            .unwrap_or_else(|_| usage("--user codes must be numbers"))
                    })
                    .collect();
                if codes.len() != 8 {
                    usage("--user needs exactly 8 comma-separated codes");
                }
                user.copy_from_slice(&codes);
                user_set = true;
            }
            other => usage(&format!("unknown argument {other}")),
        }
        i += 1;
    }
    if weights.is_none() && !zero_medium {
        usage("pass --weights <model.q8.gguf> or --zero-medium");
    }
    let sampling = if greedy {
        FrameSampling::default()
    } else {
        FrameSampling::upstream()
    };

    let started = Instant::now();
    let (mut fwd, label) = if zero_medium {
        let config = CudaForwardConfig::medium(QuantKind::Q8_0);
        if !user_set {
            user = [64; 8]; // in-vocab for the medium audio vocab (129)
        }
        (
            CudaForward::new(0, config, sampling, &mut ZeroWeights)
                .unwrap_or_else(|e| fail(&format!("CudaForward::new (zero-medium): {e}"))),
            "medium zero weights".to_string(),
        )
    } else {
        let path = weights.unwrap();
        let gguf = MmapGguf::open(std::path::Path::new(&path))
            .unwrap_or_else(|e| fail(&format!("open {path}: {e}")));
        let config = CudaForwardConfig::stock(QuantKind::Q8_0);
        let mut source = GgufByteSource::new(&gguf);
        (
            CudaForward::new(0, config, sampling, &mut source)
                .unwrap_or_else(|e| fail(&format!("CudaForward::new ({path}): {e}"))),
            format!("stock Q8 from {path}"),
        )
    };
    let plan = fwd.plan();
    println!(
        "{label}: {} buffers, {:.2} GB resident (weights {:.2} GB, KV {:.2} GB), \
         {} launches/frame, upload+alloc {:.1} s",
        plan.buffers.len(),
        plan.total_bytes() as f64 / 1e9,
        plan.weight_bytes() as f64 / 1e9,
        plan.kv_bytes() as f64 / 1e9,
        plan.launches.len(),
        started.elapsed().as_secs_f64(),
    );

    let mut times_ms = Vec::with_capacity(frames);
    for frame in 0..frames {
        let t0 = Instant::now();
        let (out, aligned) = fwd
            .step(&user, frame == 0)
            .unwrap_or_else(|e| fail(&format!("step {frame}: {e}")));
        let ms = t0.elapsed().as_secs_f64() * 1e3;
        times_ms.push(ms);
        let logits_note = match &out.text_logits {
            Some(logits) => {
                let norm = logits.iter().map(|v| v * v).sum::<f32>().sqrt();
                format!(" text_logits_norm={norm:.3}")
            }
            None => String::new(),
        };
        println!(
            "frame {}: {:.2} ms text={} audio={:?} aligned={:?}{}",
            out.position, ms, out.text_token, out.audio_tokens, aligned, logits_note
        );
    }
    if times_ms.len() > 1 {
        let steady = &times_ms[1..];
        let mean = steady.iter().sum::<f64>() / steady.len() as f64;
        let min = steady.iter().copied().fold(f64::INFINITY, f64::min);
        println!(
            "steady-state (frames 1..): mean {mean:.2} ms, min {min:.2} ms \
             (80 ms/frame budget at 12.5 Hz)"
        );
    }
}

#[cfg(feature = "cuda")]
fn usage(msg: &str) -> ! {
    eprintln!("cuda_forward: {msg}");
    eprintln!(
        "usage: cuda_forward (--weights <model.q8.gguf> | --zero-medium) \
         [--frames N] [--greedy] [--user c0,c1,...,c7]"
    );
    std::process::exit(2);
}

#[cfg(feature = "cuda")]
fn fail(msg: &str) -> ! {
    eprintln!("cuda_forward: {msg}");
    std::process::exit(1);
}
