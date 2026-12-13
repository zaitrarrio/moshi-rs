//! moshi-cli — info / benchmark / bench-gpu / file for moshi-rs.
//!
//! Everything runs synthetic configs/weights only. Nothing here loads
//! or runs the 7B Moshika/Moshiko checkpoint; output says so wherever
//! a number could be mistaken for 7B performance.

use moshi_audio::resample_linear;
use moshi_audio::{FRAME_SAMPLES, SAMPLE_RATE};
use moshi_cli::{parse_args, read_wav, step_stats, write_wav, Command, GpuPreset, GpuQuant, HELP};
use moshi_core::gguf::{MmapGguf, TensorSource};
use moshi_core::manifest::{verify_specs, WeightManifest};
use moshi_core::{DuplexEngine, MoshiConfig, TinyDuplexEngine};
use std::process::ExitCode;
use std::time::Instant;

fn print_config(name: &str, c: &MoshiConfig) {
    println!("{name}:");
    println!(
        "  temporal: d_model={} heads={} layers={} ffn={} context={}",
        c.temporal.d_model,
        c.temporal.num_heads,
        c.temporal.num_layers,
        c.temporal.dim_feedforward,
        c.temporal.context
    );
    println!(
        "  depth:    d_model={} heads={} layers={} ffn={} context={}",
        c.depth.d_model,
        c.depth.num_heads,
        c.depth.num_layers,
        c.depth.dim_feedforward,
        c.depth.context
    );
    println!(
        "  audio_codebooks={} audio_vocab={} text_in_vocab={} text_out_vocab={}",
        c.audio_codebooks, c.audio_vocab, c.text_in_vocab, c.text_out_vocab
    );
}

fn info() {
    println!(
        "moshi-cli {} — Moshi full-duplex, Rust, no Burn/Candle",
        env!("CARGO_PKG_VERSION")
    );
    println!("frame: {SAMPLE_RATE} Hz mono, {FRAME_SAMPLES} samples = 80 ms, 12.5 frames/s");
    println!();
    print_config(
        "moshika (target 7B checkpoint shapes — manifest header-verified, not run)",
        &MoshiConfig::moshika(),
    );
    print_config(
        "tiny (synthetic config that actually runs)",
        &MoshiConfig::tiny(),
    );
    println!();
    let manifest = WeightManifest::moshika();
    println!(
        "weight manifest ({} — header verified 523/523, weights not run):",
        manifest.hf_repo
    );
    let mut total = 0u64;
    for f in &manifest.files {
        let size = f
            .approx_bytes
            .map(|b| {
                total += b;
                format!("{:.2} GB", b as f64 / 1e9)
            })
            .unwrap_or_else(|| "unknown".into());
        println!("  {:<52} {:>9}  {}", f.name, size, f.role);
    }
    println!("  total ~{:.2} GB, {} tensors, ~{:.2}B params; browser build will shard (<512 MB/shard, Cache API)",
        total as f64 / 1e9, manifest.tensors.len(), manifest.param_count() as f64 / 1e9);
    println!();
    println!("backend matrix:");
    println!("  cpu   (moshi-core reference forward)  tiny config runs today; 7B not yet");
    println!(
        "  wgpu  (moshi-backend-wgpu, WGSL)      temporal+depth forward wired, one submit/frame;"
    );
    println!("                                        synthetic weights only — run bench-gpu on GPU hardware");
    println!(
        "  cuda  (moshi-backend-cuda, cudarc)    compile-checked only; desktop NVIDIA, opt-in"
    );
    println!("  wasm  (moshi-wasm)                    tiny config in browser worker today");
    println!();
    println!("status: tiny synthetic engine + verified loader/codec pieces — real 7B");
    println!("loaded on any backend yet. See docs/ARCHITECTURE.md roadmap.");
}

fn benchmark(frames: usize) {
    println!("benchmark: TINY SYNTHETIC config (not the 7B model), silence input");
    println!(
        "{frames} frames x 80 ms = {:.1} s of audio; realtime budget 80 ms/frame (12.5 Hz)",
        frames as f64 * 0.08
    );
    let mut engine = TinyDuplexEngine::tiny();
    let silence = vec![0.0f32; FRAME_SAMPLES];
    for _ in 0..10 {
        let _ = engine.push_frame(&silence); // warmup, untimed
    }
    let mut ms = Vec::with_capacity(frames);
    let start = Instant::now();
    for _ in 0..frames {
        let t = Instant::now();
        let out = engine.push_frame(&silence);
        std::hint::black_box(&out.pcm);
        ms.push(t.elapsed().as_secs_f64() * 1000.0);
    }
    let wall = start.elapsed().as_secs_f64();
    let (p50, p95, max, mean) = step_stats(ms);
    println!("per-step ms: p50={p50:.3} p95={p95:.3} max={max:.3} mean={mean:.3}");
    println!(
        "throughput: {:.1} frames/s ({:.2}x the 12.5 Hz realtime rate), wall {wall:.3} s",
        frames as f64 / wall,
        (frames as f64 / wall) / 12.5
    );
    println!("note: tiny-config plumbing numbers only — no 7B inference is measured here.");
}

/// `bench-gpu` without the `wgpu` feature: clear diagnostic, exit 0.
#[cfg(not(feature = "wgpu"))]
fn bench_gpu(
    _frames: usize,
    _warmup: usize,
    _preset: GpuPreset,
    _quant: GpuQuant,
    _temporal_layers: Option<usize>,
    _depth_layers: Option<usize>,
) -> ExitCode {
    println!("bench-gpu: NOT RUN — this moshi-cli was built without the `wgpu` feature.");
    println!("rebuild with: cargo run --release -p moshi-cli --features wgpu -- bench-gpu");
    ExitCode::SUCCESS
}

/// `bench-gpu`: time the wgpu temporal+depth forward step on synthetic
/// weights. Adapter probe first (no weight generation on GPU-less
/// machines); no adapter is a graceful diagnostic + exit 0, never a
/// panic and never a fabricated frame time.
#[cfg(feature = "wgpu")]
fn bench_gpu(
    frames: usize,
    warmup: usize,
    preset: GpuPreset,
    quant: GpuQuant,
    temporal_layers: Option<usize>,
    depth_layers: Option<usize>,
) -> ExitCode {
    use moshi_backend_wgpu::depth::QuantKind;
    use moshi_backend_wgpu::device::WgpuBackend;
    use moshi_backend_wgpu::forward::{ForwardConfig, FrameInput, StepOptions, SyntheticWeights};
    use moshi_backend_wgpu::gpu_forward::GpuForward;
    use moshi_backend_wgpu::WgpuError;

    let quant_kind = match quant {
        GpuQuant::Q8_0 => QuantKind::Q8_0,
        GpuQuant::Q4_K => QuantKind::Q4_K,
    };
    let mut config = match preset {
        GpuPreset::Tiny => {
            let mut c = ForwardConfig::tiny();
            c.quant = quant_kind;
            c
        }
        GpuPreset::Medium => ForwardConfig::medium(quant_kind),
        GpuPreset::Wide => ForwardConfig::wide(quant_kind),
    };
    if let Some(n) = temporal_layers {
        config.temporal.num_layers = n;
    }
    if let Some(n) = depth_layers {
        config.depth.num_layers = n;
    }
    if let Err(e) = config.validate() {
        eprintln!("bench-gpu: invalid config: {e}");
        if preset == GpuPreset::Tiny && quant == GpuQuant::Q4_K {
            eprintln!("hint: tiny dims are not Q4_K-aligned; use --preset medium|wide for q4_k");
        }
        return ExitCode::FAILURE;
    }

    println!("bench-gpu: wgpu temporal+depth forward, SYNTHETIC weights (not the 7B model)");
    let backend = match WgpuBackend::new_blocking() {
        Ok(b) => b,
        Err(WgpuError::NoAdapter(e)) => {
            println!("bench-gpu: NOT RUN — no wgpu adapter found on this machine.");
            println!("  adapter probe: {e}");
            println!("  no frame time is reported without GPU hardware.");
            println!("  on a Mac: cargo run --release -p moshi-cli --features wgpu -- bench-gpu");
            return ExitCode::SUCCESS;
        }
        Err(e) => {
            eprintln!("bench-gpu: backend init failed: {e}");
            return ExitCode::FAILURE;
        }
    };
    println!(
        "adapter: {} (backend {}, subgroups={}, timestamps={})",
        backend.adapter_name, backend.backend, backend.subgroups, backend.timestamps
    );
    println!(
        "config: preset={preset:?} quant={quant:?} temporal d={} heads={} layers={} ff={} context={}; \
         depth d={} heads={} layers={} ff={} codebooks={} audio_vocab={} text_vocab={}",
        config.temporal.d_model, config.temporal.num_heads, config.temporal.num_layers,
        config.temporal.dim_feedforward, config.temporal.context,
        config.depth.d_model, config.depth.num_heads, config.depth.num_layers,
        config.depth.dim_feedforward, config.codebooks, config.audio_vocab,
        config.text_out_vocab
    );
    println!(
        "weights ~{:.1} MB, KV rings ~{:.1} MB, dispatches/frame {} (temporal {} + depth {}), \
         submissions/frame 1 (design; verified per step below)",
        config.weight_bytes() as f64 / 1e6,
        config.kv_bytes() as f64 / 1e6,
        config.total_dispatches(),
        config.temporal_dispatches(),
        config.depth_dispatches()
    );

    let setup_start = Instant::now();
    let weights = match SyntheticWeights::generate(config, 0xbeef) {
        Ok(w) => w,
        Err(e) => {
            eprintln!("bench-gpu: synthetic weight generation failed: {e}");
            return ExitCode::FAILURE;
        }
    };
    let gen_ms = setup_start.elapsed().as_secs_f64() * 1000.0;
    let upload_start = Instant::now();
    let mut gpu = match GpuForward::with_backend(backend, &weights) {
        Ok(g) => g,
        Err(e) => {
            eprintln!("bench-gpu: GPU forward construction failed: {e}");
            return ExitCode::FAILURE;
        }
    };
    println!(
        "setup: synthetic generation {gen_ms:.1} ms, upload+bind-group build {:.1} ms (untimed)",
        upload_start.elapsed().as_secs_f64() * 1000.0
    );
    drop(weights);

    // Feedback loop: previous text/own tokens in, user stream pad.
    let mut input = FrameInput::pad(&config);
    let opts = StepOptions { read_logits: false };
    let mut last = None;
    for i in 0..warmup {
        match gpu.step_blocking(&input, opts) {
            Ok(out) => {
                input = FrameInput {
                    text_token: out.text_token,
                    own_tokens: out.audio_tokens.clone(),
                    user_tokens: vec![(config.audio_vocab - 1) as u32; config.codebooks],
                };
                last = Some(out);
            }
            Err(e) => {
                eprintln!("bench-gpu: warmup step {i} failed: {e}");
                return ExitCode::FAILURE;
            }
        }
    }
    let mut frame_ms = Vec::with_capacity(frames);
    let mut temporal_ms = Vec::new();
    let mut depth_ms = Vec::new();
    for i in 0..frames {
        let t = Instant::now();
        let out = match gpu.step_blocking(&input, opts) {
            Ok(out) => out,
            Err(e) => {
                eprintln!("bench-gpu: step {i} failed: {e}");
                return ExitCode::FAILURE;
            }
        };
        frame_ms.push(t.elapsed().as_secs_f64() * 1000.0);
        if out.stats.submissions != 1 {
            eprintln!(
                "bench-gpu: WARNING step {i} used {} submissions (design goal 1)",
                out.stats.submissions
            );
        }
        if let Some(ms) = out.stats.gpu_temporal_ms {
            temporal_ms.push(ms);
        }
        if let Some(ms) = out.stats.gpu_depth_ms {
            depth_ms.push(ms);
        }
        input = FrameInput {
            text_token: out.text_token,
            own_tokens: out.audio_tokens.clone(),
            user_tokens: vec![(config.audio_vocab - 1) as u32; config.codebooks],
        };
        last = Some(out);
    }
    let (p50, p95, max, mean) = step_stats(frame_ms);
    println!(
        "frame time over {frames} frames (+{warmup} warmup), host wall submit->readback: \
         p50={p50:.3} ms p95={p95:.3} ms max={max:.3} ms mean={mean:.3} ms"
    );
    if !temporal_ms.is_empty() && !depth_ms.is_empty() {
        let (t50, t95, _, tmean) = step_stats(temporal_ms);
        let (d50, d95, _, dmean) = step_stats(depth_ms);
        println!(
            "gpu stage time (timestamp queries): temporal p50={t50:.3} p95={t95:.3} mean={tmean:.3} ms; \
             depth p50={d50:.3} p95={d95:.3} mean={dmean:.3} ms"
        );
    } else {
        println!("gpu stage time: n/a (adapter has no TIMESTAMP_QUERY); host wall time above only");
    }
    if let Some(out) = last {
        println!(
            "last frame: text_token={} audio_tokens={:?} dispatches={} submissions={} host_writes={}",
            out.text_token, out.audio_tokens, out.stats.dispatches, out.stats.submissions,
            out.stats.host_writes
        );
    }
    println!(
        "note: synthetic-weight kernel/dispatch timing at these dims only — not 7B inference, \
         no realtime claim. Frame budget for reference: 80 ms."
    );
    ExitCode::SUCCESS
}

fn file(
    input: &std::path::Path,
    output: &std::path::Path,
    log: Option<&std::path::Path>,
) -> Result<(), String> {
    let bytes = std::fs::read(input).map_err(|e| format!("read {}: {e}", input.display()))?;
    let wav = read_wav(&bytes)?;
    let pcm = resample_linear(&wav.pcm, wav.sample_rate, SAMPLE_RATE);
    let n_frames = pcm.len().div_ceil(FRAME_SAMPLES);
    println!(
        "file: {} ({} Hz, {:.2} s) -> {} frames of 80 ms, tiny synthetic engine",
        input.display(),
        wav.sample_rate,
        wav.pcm.len() as f64 / wav.sample_rate as f64,
        n_frames
    );
    println!("note: output audio is stub synthesis from the tiny config, not 7B speech.");
    let mut engine = TinyDuplexEngine::tiny();
    let mut out_pcm = Vec::with_capacity(n_frames * FRAME_SAMPLES);
    let mut log_text =
        String::from("# frame\ttext_token\taudio_tokens (inner monologue, tiny synthetic)\n");
    for i in 0..n_frames {
        let mut frame = vec![0.0f32; FRAME_SAMPLES];
        let start = i * FRAME_SAMPLES;
        let end = (start + FRAME_SAMPLES).min(pcm.len());
        frame[..end - start].copy_from_slice(&pcm[start..end]);
        let out = engine.push_frame(&frame);
        let mut p = out.pcm;
        p.resize(FRAME_SAMPLES, 0.0);
        out_pcm.extend_from_slice(&p[..FRAME_SAMPLES]);
        let toks: Vec<String> = out.audio_tokens.iter().map(|t| t.to_string()).collect();
        let text = out
            .text_token
            .map(|t| t.to_string())
            .unwrap_or_else(|| "-".into());
        log_text.push_str(&format!("{i}\t{text}\t{}\n", toks.join(",")));
    }
    std::fs::write(output, write_wav(&out_pcm, SAMPLE_RATE))
        .map_err(|e| format!("write {}: {e}", output.display()))?;
    let log_path = log
        .map(|p| p.to_path_buf())
        .unwrap_or_else(|| output.with_extension("tokens.txt"));
    std::fs::write(&log_path, log_text)
        .map_err(|e| format!("write {}: {e}", log_path.display()))?;
    println!(
        "wrote {} ({:.2} s) and token log {}",
        output.display(),
        out_pcm.len() as f64 / SAMPLE_RATE as f64,
        log_path.display()
    );
    Ok(())
}

fn inspect(path: &std::path::Path) -> Result<(), String> {
    let file = MmapGguf::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let h = file.header();
    println!("{}: GGUF v{}", path.display(), h.version);
    println!(
        "  file size {} bytes ({:.2} GB), header {} bytes, alignment {}, data_offset {}",
        file.file_len(),
        file.file_len() as f64 / 1e9,
        h.header_len,
        h.alignment,
        h.data_offset
    );
    println!("  metadata: {} entries", h.metadata.len());
    for (k, v) in &h.metadata {
        println!("    {k} = {}", v.describe());
    }
    println!(
        "  tensors: {} ({:.3}B params)",
        h.tensors.len(),
        h.total_params() as f64 / 1e9
    );
    for (ty, n) in h.type_histogram() {
        println!("    {ty:<8} {n}");
    }
    match h.data_end() {
        Some(end) => println!(
            "  tensor data ends at {end} ({} bytes {} file size)",
            end.abs_diff(file.file_len() as u64),
            if end <= file.file_len() as u64 {
                "inside"
            } else {
                "BEYOND"
            }
        ),
        None => println!("  tensor data end: unknown (unrecognized tensor type)"),
    }
    if let (Some(first), Some(last)) = (h.tensors.first(), h.tensors.last()) {
        println!(
            "  first tensor: {} {:?} {}",
            first.name, first.dims, first.ty
        );
        println!("  last tensor:  {} {:?} {}", last.name, last.dims, last.ty);
    }
    Ok(())
}

fn verify_manifest(path: &std::path::Path) -> Result<(), String> {
    let file = MmapGguf::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let manifest = WeightManifest::moshika();
    let report = verify_specs(&manifest.tensors, &file.header().tensors);
    println!(
        "verify-manifest {} vs {} ({} expected tensors):",
        path.display(),
        manifest.hf_repo,
        manifest.tensors.len()
    );
    println!("  matched:    {}", report.matched);
    println!("  missing:    {}", report.missing.len());
    println!("  extra:      {}", report.extra.len());
    println!("  mismatched: {}", report.mismatches.len());
    for line in report
        .missing
        .iter()
        .map(|n| format!("missing {n}"))
        .chain(report.extra.iter().map(|n| format!("extra {n}")))
        .chain(report.mismatches.iter().cloned())
        .take(20)
    {
        println!("    {line}");
    }
    if report.is_exact() {
        println!("  result: exact match");
        Ok(())
    } else {
        Err("manifest mismatch".into())
    }
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match parse_args(&args) {
        Ok(Command::Help) => {
            print!("{HELP}");
            ExitCode::SUCCESS
        }
        Ok(Command::Info) => {
            info();
            ExitCode::SUCCESS
        }
        Ok(Command::Benchmark { frames }) => {
            benchmark(frames);
            ExitCode::SUCCESS
        }
        Ok(Command::BenchGpu {
            frames,
            warmup,
            preset,
            quant,
            temporal_layers,
            depth_layers,
        }) => bench_gpu(frames, warmup, preset, quant, temporal_layers, depth_layers),
        Ok(Command::File { input, output, log }) => match file(&input, &output, log.as_deref()) {
            Ok(()) => ExitCode::SUCCESS,
            Err(e) => {
                eprintln!("error: {e}");
                ExitCode::FAILURE
            }
        },
        Ok(Command::Inspect { path }) => match inspect(&path) {
            Ok(()) => ExitCode::SUCCESS,
            Err(e) => {
                eprintln!("error: {e}");
                ExitCode::FAILURE
            }
        },
        Ok(Command::VerifyManifest { path }) => match verify_manifest(&path) {
            Ok(()) => ExitCode::SUCCESS,
            Err(e) => {
                eprintln!("error: {e}");
                ExitCode::FAILURE
            }
        },
        Err(e) => {
            eprintln!("error: {e}\n");
            eprint!("{HELP}");
            ExitCode::FAILURE
        }
    }
}
