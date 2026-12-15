//! Hardware verification + bench driver for the CUDA forward
//! (docs/CUDA-FORWARD.md). Needs the `cuda` feature and a real
//! NVIDIA GPU; without the feature it just explains itself.
//!
//! ```bash
//! # Smoke: medium config, zero weights, no checkpoint needed.
//! cargo run --release -p moshi-backend-cuda --features cuda \
//!   --example cuda_forward -- --zero-medium --frames 10
//!
//! # Real weights, Q8 GGUF, greedy (parity mode), pad user codes.
//! cargo run --release -p moshi-backend-cuda --features cuda \
//!   --example cuda_forward -- --weights model.q8.gguf --frames 10 --greedy
//!
//! `--kv f32|f16|q8` selects KV storage (default f32).
//! `--graphs on|off` toggles CUDA-graph replay (default on, or
//! `MOSHI_CUDA_GRAPHS`); graph status prints with the bench summary
//! so an A/B run proves which path actually ran. `MOSHI_MATVEC`
//! (`v1` default, `v2`, `v2r1|v2r2|v2r4`) selects the matvec
//! kernels and likewise prints with the summary.
//!
//! # Real weights, Q4_K shards (convert first, see below), greedy,
//! # token dump for parity diffing against the Q8 run.
//! cargo run --release -p moshi-cli -- convert-q4k \
//!   --in model.q8.gguf --out-dir shards/
//! cargo run --release -p moshi-backend-cuda --features cuda \
//!   --example cuda_forward -- --shards shards/ --frames 100 --greedy \
//!   --dump-tokens q4k-tokens.tsv
//!
//! # Bench: 10 warmup frames, then 100 timed frames, p50/p95/max/mean.
//! cargo run --release -p moshi-backend-cuda --features cuda \
//!   --example cuda_forward -- --shards shards/ --greedy \
//!   --warmup 10 --bench-frames 100
//!
//! # Full-ring KV bench: prefill to position 3000 (untimed), then
//! # bench the next 100 frames against a full 3001-position ring.
//! cargo run --release -p moshi-backend-cuda --features cuda \
//!   --example cuda_forward -- --shards shards/ --greedy \
//!   --bench-at-position 3000 --warmup 0 --bench-frames 100
//! ```
//!
//! Run order is always: prefill (`--bench-at-position`, untimed) ->
//! warmup (`--warmup`, untimed) -> timed frames (`--bench-frames`,
//! or `--frames` when no bench count is given). `--warmup` defaults
//! to 10 in bench mode (`--bench-frames` given) and 0 otherwise.
//! `--dump-tokens <file>` records every frame run (prefill and
//! warmup included) as TSV:
//! `position<TAB>text_token<TAB>audio0,...,audio7<TAB>aligned0,...|-`
//! (`-` while the delay line is still filling), preceded by `#`
//! comment lines naming the weight source and sampling mode, so a
//! Q8 dump and a Q4_K dump diff cleanly.
//!
//! Shard SHA-256 verification is on by default for `--shards`;
//! `--no-verify-shards` skips the extra read pass over the shard
//! set when the bytes were just verified by the fetch/convert step.

#[cfg(not(feature = "cuda"))]
fn main() {
    eprintln!(
        "cuda_forward needs --features cuda and a real NVIDIA GPU; \
         see docs/CUDA-FORWARD.md"
    );
}

#[cfg(feature = "cuda")]
fn main() {
    use std::io::Write;
    use std::time::Instant;

    use moshi_backend_cuda::forward::{
        parse_kv_storage, CudaForward, CudaForwardConfig, FrameSampling, GgufByteSource, KvStorage,
        QuantKind, ZeroWeights,
    };
    use moshi_backend_cuda::{summarize_ms, ShardByteSource, ShardSourceOptions};
    use moshi_core::gguf::MmapGguf;

    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut weights: Option<String> = None;
    let mut shards: Option<String> = None;
    let mut verify_shards = true;
    let mut zero_medium = false;
    let mut greedy = false;
    // [kv-storage] --kv f32|f16|q8 (default f32 = historical CUDA KV)
    let mut kv_storage = KvStorage::F32;
    // --graphs on|off (default: MOSHI_CUDA_GRAPHS env, itself
    // default on). Applied via set_graphs_enabled after construct.
    let mut graphs: Option<bool> = None;
    let mut frames = 10usize;
    let mut bench_frames: Option<usize> = None;
    let mut warmup: Option<usize> = None;
    let mut bench_at_position = 0usize;
    let mut dump_tokens: Option<String> = None;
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
            "--shards" => {
                i += 1;
                shards = Some(
                    args.get(i)
                        .cloned()
                        .unwrap_or_else(|| usage("--shards needs a directory")),
                );
            }
            "--no-verify-shards" => verify_shards = false,
            "--zero-medium" => zero_medium = true,
            // [kv-storage]
            "--kv" => {
                i += 1;
                let spec = args
                    .get(i)
                    .cloned()
                    .unwrap_or_else(|| usage("--kv needs f32|f16|q8"));
                kv_storage =
                    parse_kv_storage(&spec).unwrap_or_else(|e| usage(&format!("--kv: {e}")));
            }
            "--greedy" => greedy = true,
            "--graphs" => {
                i += 1;
                let spec = args
                    .get(i)
                    .cloned()
                    .unwrap_or_else(|| usage("--graphs needs on|off"));
                graphs = Some(match spec.to_ascii_lowercase().as_str() {
                    "on" | "1" | "true" => true,
                    "off" | "0" | "false" => false,
                    _ => usage("--graphs needs on|off"),
                });
            }
            "--frames" => {
                i += 1;
                frames = parse_usize(&args, i, "--frames");
            }
            "--bench-frames" => {
                i += 1;
                bench_frames = Some(parse_usize(&args, i, "--bench-frames"));
            }
            "--warmup" => {
                i += 1;
                warmup = Some(parse_usize(&args, i, "--warmup"));
            }
            // --prefill-to is the same knob under its other name:
            // run (untimed) until the position reaches N, then bench.
            "--bench-at-position" | "--prefill-to" => {
                i += 1;
                bench_at_position = parse_usize(&args, i, "--bench-at-position");
            }
            "--dump-tokens" => {
                i += 1;
                dump_tokens = Some(
                    args.get(i)
                        .cloned()
                        .unwrap_or_else(|| usage("--dump-tokens needs a file path")),
                );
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
    let sources = weights.is_some() as usize + shards.is_some() as usize + zero_medium as usize;
    if sources != 1 {
        usage("pass exactly one of --weights <model.q8.gguf>, --shards <dir>, --zero-medium");
    }
    if bench_frames == Some(0) {
        usage("--bench-frames must be > 0");
    }
    let bench_mode = bench_frames.is_some();
    let timed_frames = bench_frames.unwrap_or(frames);
    // Bench runs get a warmup by default; plain --frames runs keep
    // the historical behavior (frame 0 is the cold frame, reported
    // separately in the steady-state line).
    let warmup = warmup.unwrap_or(if bench_mode { 10 } else { 0 });
    let sampling = if greedy {
        FrameSampling::default()
    } else {
        FrameSampling::upstream()
    };

    let started = Instant::now();
    let (mut fwd, label) = if zero_medium {
        let config = CudaForwardConfig::medium(QuantKind::Q8_0).with_kv_storage(kv_storage); // [kv-storage]
        if !user_set {
            user = [64; 8]; // in-vocab for the medium audio vocab (129)
        }
        (
            CudaForward::new(0, config, sampling, &mut ZeroWeights)
                .unwrap_or_else(|e| fail(&format!("CudaForward::new (zero-medium): {e}"))),
            "medium zero weights".to_string(),
        )
    } else if let Some(dir) = &shards {
        let mut source = ShardByteSource::open_with_options(
            std::path::Path::new(dir),
            ShardSourceOptions {
                verify_sha256: verify_shards,
            },
        )
        .unwrap_or_else(|e| fail(&format!("open shards {dir}: {e}")));
        let label = format!(
            "stock Q4_K from shards {dir} ({} tensors, {:.3} GB, sha256 {})",
            source.tensor_count(),
            source.total_bytes() as f64 / 1e9,
            if verify_shards { "verified" } else { "skipped" },
        );
        let config = CudaForwardConfig::stock(QuantKind::Q4_K).with_kv_storage(kv_storage);
        (
            CudaForward::new(0, config, sampling, &mut source)
                .unwrap_or_else(|e| fail(&format!("CudaForward::new ({dir}): {e}"))),
            label,
        )
    } else {
        let path = weights.unwrap();
        let gguf = MmapGguf::open(std::path::Path::new(&path))
            .unwrap_or_else(|e| fail(&format!("open {path}: {e}")));
        let config = CudaForwardConfig::stock(QuantKind::Q8_0).with_kv_storage(kv_storage); // [kv-storage]
        let mut source = GgufByteSource::new(&gguf);
        (
            CudaForward::new(0, config, sampling, &mut source)
                .unwrap_or_else(|e| fail(&format!("CudaForward::new ({path}): {e}"))),
            format!("stock Q8 from {path}"),
        )
    };
    if let Some(enabled) = graphs {
        fwd.set_graphs_enabled(enabled);
    }
    let plan = fwd.plan();
    println!(
        "{label}: {} buffers, {:.2} GB resident (weights {:.2} GB, KV {:.2} GB {kv_storage:?}), \
         {} launches/frame, upload+alloc {:.1} s",
        plan.buffers.len(),
        plan.total_bytes() as f64 / 1e9,
        plan.weight_bytes() as f64 / 1e9,
        plan.kv_bytes() as f64 / 1e9,
        plan.launches.len(),
        started.elapsed().as_secs_f64(),
    );

    let mut dump = dump_tokens.as_ref().map(|path| {
        let mut f = std::io::BufWriter::new(
            std::fs::File::create(path)
                .unwrap_or_else(|e| fail(&format!("create dump file {path}: {e}"))),
        );
        let _ = writeln!(f, "# cuda_forward token dump: {label}");
        let _ = writeln!(
            f,
            "# sampling={} user={user:?}",
            if greedy { "greedy" } else { "upstream" }
        );
        let _ = writeln!(f, "# position\ttext_token\taudio_tokens\taligned_tokens");
        f
    });

    // One frame, optionally timed, optionally printed, always
    // dumped when a dump file is open. Logits are only downloaded
    // for the legacy frame-0 report — never in bench/prefill/warmup,
    // where the extra copies would pollute the timing.
    let run_frame = |fwd: &mut CudaForward,
                     dump: &mut Option<std::io::BufWriter<std::fs::File>>,
                     timed: bool,
                     print: bool|
     -> f64 {
        let want_logits = print && !bench_mode && fwd.position() == 0;
        let t0 = Instant::now();
        let (out, aligned) = fwd
            .step(&user, want_logits)
            .unwrap_or_else(|e| fail(&format!("step at position {}: {e}", fwd.position())));
        let ms = t0.elapsed().as_secs_f64() * 1e3;
        if let Some(f) = dump.as_mut() {
            let audio: Vec<String> = out.audio_tokens.iter().map(u32::to_string).collect();
            let aligned_s = match &aligned {
                Some(toks) => toks
                    .iter()
                    .map(u32::to_string)
                    .collect::<Vec<_>>()
                    .join(","),
                None => "-".to_string(),
            };
            if let Err(e) = writeln!(
                f,
                "{}\t{}\t{}\t{}",
                out.position,
                out.text_token,
                audio.join(","),
                aligned_s
            ) {
                fail(&format!("write token dump: {e}"));
            }
        }
        if print {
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
        if timed {
            ms
        } else {
            0.0
        }
    };

    // Prefill to the bench position (full-ring KV timing). Progress
    // every 500 frames: 3000 frames at ~80 ms is ~4 minutes, and a
    // silent driver looks hung.
    if bench_at_position > 0 {
        println!("prefill: running to position {bench_at_position} (untimed)…");
        let t0 = Instant::now();
        while fwd.position() < bench_at_position {
            run_frame(&mut fwd, &mut dump, false, false);
            if fwd.position() % 500 == 0 {
                println!(
                    "prefill: position {}/{bench_at_position} ({:.0} s)",
                    fwd.position(),
                    t0.elapsed().as_secs_f64()
                );
            }
        }
        println!(
            "prefill: at position {} after {:.1} s",
            fwd.position(),
            t0.elapsed().as_secs_f64()
        );
    }
    if warmup > 0 {
        println!("warmup: {warmup} frames (untimed)…");
        for _ in 0..warmup {
            run_frame(&mut fwd, &mut dump, false, false);
        }
    }

    let bench_start_position = fwd.position();
    let mut times_ms = Vec::with_capacity(timed_frames);
    for _ in 0..timed_frames {
        // Per-frame lines only outside bench mode; a 100-frame bench
        // prints the summary (tokens still go to --dump-tokens).
        let ms = run_frame(&mut fwd, &mut dump, true, !bench_mode);
        times_ms.push(ms);
    }
    if let Some(mut f) = dump {
        if let Err(e) = f.flush() {
            fail(&format!("flush token dump: {e}"));
        }
    }
    if let Some(path) = &dump_tokens {
        println!("tokens dumped to {path}");
    }

    if bench_mode {
        let stats = summarize_ms(&times_ms).expect("bench_frames > 0");
        println!(
            "bench: start_position={bench_start_position} warmup={warmup} {} \
             (80 ms/frame budget at 12.5 Hz)",
            stats.summary_line()
        );
    } else if times_ms.len() > 1 {
        // Legacy steady-state line (frames 1.., frame 0 is cold),
        // now with the full percentile summary alongside.
        let steady = &times_ms[1..];
        let stats = summarize_ms(steady).expect("steady non-empty");
        println!(
            "steady-state (frames 1..): {} (80 ms/frame budget at 12.5 Hz)",
            stats.summary_line()
        );
    } else if let Some(stats) = summarize_ms(&times_ms) {
        println!("frame time: {}", stats.summary_line());
    }
    println!("matvec mode: {:?} (MOSHI_MATVEC)", fwd.matvec_mode());
    let gs = fwd.graph_status();
    println!(
        "cuda graphs: enabled={} captured={} capture_failed={} graph_launches={} \
         (frame 0 warmup plain, capture on frame 1 when enabled)",
        gs.enabled, gs.captured, gs.capture_failed, gs.launches
    );
}

#[cfg(feature = "cuda")]
fn parse_usize(args: &[String], i: usize, flag: &str) -> usize {
    args.get(i)
        .and_then(|v| v.parse().ok())
        .unwrap_or_else(|| usage(&format!("{flag} needs a number")))
}

#[cfg(feature = "cuda")]
fn usage(msg: &str) -> ! {
    eprintln!("cuda_forward: {msg}");
    eprintln!(
        "usage: cuda_forward (--weights <model.q8.gguf> | --shards <dir> | --zero-medium) \
         [--frames N] [--greedy] [--kv f32|f16|q8] [--user c0,c1,...,c7] \
         [--bench-frames N] [--warmup M] [--bench-at-position P] \
         [--graphs on|off] [--dump-tokens <file>] [--no-verify-shards]"
    );
    std::process::exit(2);
}

#[cfg(feature = "cuda")]
fn fail(msg: &str) -> ! {
    eprintln!("cuda_forward: {msg}");
    std::process::exit(1);
}
