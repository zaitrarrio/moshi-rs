//! moshi-cli — info / benchmark / bench-gpu / file / step / parity.
//!
//! `step --weights` and `parity --weights` run the complete 7B LM
//! step on real GGUF weights via the moshi-core CPU reference
//! (seconds/frame). `infer` connects that model to Mimi for offline audio.

mod infer;

use moshi_audio::resample_linear;
use moshi_audio::{FRAME_SAMPLES, SAMPLE_RATE};
use moshi_cli::{parse_args, read_wav, step_stats, write_wav, Command, GpuPreset, GpuQuant, HELP};
use moshi_core::cpu::{rms_norm, RMS_EPS};
use moshi_core::gguf::{MmapGguf, TensorSource};
use moshi_core::kv::KvRingCache;
use moshi_core::manifest::{verify_specs, WeightManifest};
use moshi_core::model::{
    block_forward, depformer_slice_forward, embed_sum, GgufWeights, MoshiModel, PackWeights,
    SyntheticWeights,
};
use moshi_core::sampling::SamplingParams;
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
    let plan = moshi_core::shard::moshika_q4k_plan();
    println!("  total ~{:.2} GB, {} tensors, ~{:.2}B params; browser Q4_K plan: {} shards, {} bytes ({:.3} GB, <=512 MiB/shard; run q4k-plan)",
        total as f64 / 1e9, manifest.tensors.len(), manifest.param_count() as f64 / 1e9,
        plan.shards.len(), plan.total_bytes, plan.total_bytes as f64 / 1e9);
    println!();
    println!("backend matrix:");
    println!("  cpu   (moshi-core reference forward)  full 7B step and offline WAV inference");
    println!("                                        (step --weights / infer; seconds/frame)");
    println!(
        "  wgpu  (moshi-backend-wgpu, WGSL)      temporal+depth forward wired, one submit/frame;"
    );
    println!("                                        synthetic weights only — run bench-gpu on GPU hardware");
    println!(
        "  cuda  (moshi-backend-cuda, cudarc)    compile-checked only; desktop NVIDIA, opt-in"
    );
    println!("  wasm  (moshi-wasm)                    tiny config in browser worker today");
    println!();
    println!("status: full temporal+depth CPU step implemented (docs/PARITY.md);");
    println!("upstream token parity and GPU hardware validation are pending.");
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

/// Parsed `bench-gpu` options (mirrors `Command::BenchGpu`).
#[allow(dead_code)] // most fields are read only in the wgpu build
struct BenchGpuArgs {
    frames: usize,
    warmup: usize,
    preset: GpuPreset,
    quant: GpuQuant,
    temporal_layers: Option<usize>,
    depth_layers: Option<usize>,
    weights: Option<std::path::PathBuf>,
    temperature: f32,
    top_k: usize,
    top_p: f32,
    seed: u32,
    kv_f16: bool,
    binding_cap_mib: u64,
}

/// Checks that apply with or without the `wgpu` feature: a missing
/// weights file is a clear error (exit 1), never a panic or a silent
/// synthetic fallback.
fn bench_gpu_precheck(args: &BenchGpuArgs) -> Option<ExitCode> {
    if let Some(path) = &args.weights {
        if args.temporal_layers.is_some() || args.depth_layers.is_some() {
            eprintln!(
                "bench-gpu: --temporal-layers/--depth-layers cannot combine with \
                 --weights (real checkpoint has fixed stock shape)"
            );
            return Some(ExitCode::FAILURE);
        }
        if !path.exists() {
            eprintln!("bench-gpu: weights file not found: {}", path.display());
            eprintln!(
                "  download the checkpoint first (e.g. kyutai/moshika-candle-q8 \
                 model.q8.gguf, ~8.17 GB), then re-run with --weights <path>"
            );
            return Some(ExitCode::FAILURE);
        }
    }
    None
}

/// `bench-gpu` without the `wgpu` feature: clear diagnostic, exit 0
/// (after the weights-file precheck). With `--weights`, the GGUF
/// header is still validated against the Moshika manifest so the
/// file is proven loadable before a GPU build is needed.
#[cfg(not(feature = "wgpu"))]
fn bench_gpu(args: BenchGpuArgs) -> ExitCode {
    if let Some(code) = bench_gpu_precheck(&args) {
        return code;
    }
    if let Some(path) = &args.weights {
        match verify_manifest(path) {
            Ok(()) => {}
            Err(e) => {
                eprintln!("bench-gpu: {e}");
                return ExitCode::FAILURE;
            }
        }
    }
    println!("bench-gpu: NOT RUN — this moshi-cli was built without the `wgpu` feature.");
    println!("rebuild with: cargo run --release -p moshi-cli --features wgpu -- bench-gpu");
    ExitCode::SUCCESS
}

/// `bench-gpu`: time the wgpu temporal+depth forward step, on
/// synthetic preset weights or (`--weights`) a real GGUF checkpoint
/// streamed from mmap at stock Moshi shape. The upload plan
/// (sharding, KV size, dispatch count) is computed and printed
/// before the adapter probe, so even a GPU-less machine reports
/// exactly what would be allocated; no adapter is a graceful
/// NOT RUN diagnostic + exit 0, never a fabricated frame time.
#[cfg(feature = "wgpu")]
fn bench_gpu(args: BenchGpuArgs) -> ExitCode {
    use moshi_backend_wgpu::depth::QuantKind;
    use moshi_backend_wgpu::device::WgpuBackend;
    use moshi_backend_wgpu::forward::{ForwardConfig, ForwardWeights, FrameInput, StepOptions};
    use moshi_backend_wgpu::gpu_forward::GpuForward;
    use moshi_backend_wgpu::gpu_sampling::FrameSampling;
    use moshi_backend_wgpu::plan::{BufferKind, GpuForwardOptions, UploadPlan};
    use moshi_backend_wgpu::weights::{validate_gguf_header, GgufProvider, WeightProvider};
    use moshi_backend_wgpu::WgpuError;
    use moshi_core::sampling::SamplingParams;

    if let Some(code) = bench_gpu_precheck(&args) {
        return code;
    }
    let quant_kind = match args.quant {
        GpuQuant::Q8_0 => QuantKind::Q8_0,
        GpuQuant::Q4_K => QuantKind::Q4_K,
    };
    let real = args.weights.is_some();
    let mut config = if real {
        ForwardConfig::moshi_shape(quant_kind)
    } else {
        match args.preset {
            GpuPreset::Tiny => {
                let mut c = ForwardConfig::tiny();
                c.quant = quant_kind;
                c
            }
            GpuPreset::Medium => ForwardConfig::medium(quant_kind),
            GpuPreset::Wide => ForwardConfig::wide(quant_kind),
        }
    };
    if let Some(n) = args.temporal_layers {
        config.temporal.num_layers = n;
    }
    if let Some(n) = args.depth_layers {
        config.depth.num_layers = n;
    }
    if let Err(e) = config.validate() {
        eprintln!("bench-gpu: invalid config: {e}");
        if args.preset == GpuPreset::Tiny && args.quant == GpuQuant::Q4_K && !real {
            eprintln!("hint: tiny dims are not Q4_K-aligned; use --preset medium|wide for q4_k");
        }
        return ExitCode::FAILURE;
    }
    let sampling_params = SamplingParams {
        temperature: args.temperature,
        top_k: args.top_k,
        top_p: args.top_p,
    };
    let options = GpuForwardOptions {
        binding_cap: args.binding_cap_mib * 1024 * 1024,
        kv_f16: args.kv_f16,
        sampling: FrameSampling {
            text: sampling_params,
            depth: sampling_params,
            seed: args.seed,
        },
        uniform_stride: 256,
    };
    let plan = match UploadPlan::new(config, options) {
        Ok(p) => p,
        Err(e) => {
            eprintln!("bench-gpu: upload plan failed: {e}");
            return ExitCode::FAILURE;
        }
    };

    // Real-weights mode: mmap + header/range validation up front.
    let mmap = match &args.weights {
        Some(path) => {
            let file = match MmapGguf::open(path) {
                Ok(f) => f,
                Err(e) => {
                    eprintln!("bench-gpu: cannot open weights {}: {e}", path.display());
                    return ExitCode::FAILURE;
                }
            };
            if let Err(e) = file.validate_ranges() {
                eprintln!("bench-gpu: weights file is truncated/incomplete: {e}");
                return ExitCode::FAILURE;
            }
            match validate_gguf_header(&file, &config) {
                Ok(n) => println!(
                    "weights: {} ({:.2} GB, {n} tensors match stock Moshi shape)",
                    path.display(),
                    file.file_len() as f64 / 1e9
                ),
                Err(e) => {
                    eprintln!("bench-gpu: {e}");
                    return ExitCode::FAILURE;
                }
            }
            Some(file)
        }
        None => None,
    };

    if real {
        println!("bench-gpu: wgpu temporal+depth forward, REAL GGUF weights (stock Moshi shape)");
    } else {
        println!("bench-gpu: wgpu temporal+depth forward, SYNTHETIC weights (not the 7B model)");
    }
    println!(
        "config: {} quant={:?} temporal d={} heads={} layers={} ff={} context={}; \
         depth d={} heads={} layers={} ff={} codebooks={} audio_vocab={} text_vocab={}",
        if real {
            "stock".to_string()
        } else {
            format!("preset={:?}", args.preset)
        },
        args.quant,
        config.temporal.d_model,
        config.temporal.num_heads,
        config.temporal.num_layers,
        config.temporal.dim_feedforward,
        config.temporal.context,
        config.depth.d_model,
        config.depth.num_heads,
        config.depth.num_layers,
        config.depth.dim_feedforward,
        config.codebooks,
        config.audio_vocab,
        config.text_out_vocab
    );
    let max_buf = plan.max_storage_buffer();
    println!(
        "upload plan: {} buffers, total {:.2} GB (weights {:.2} GB, KV {} {:.2} GB, \
         scratch+logits {:.1} MB), binding cap {} MiB, max storage buffer {} = {:.1} MiB, \
         temporal emb shards {}, dispatches/frame {} (temporal {} + depth {}), \
         submissions/frame 1, sampling temp={} top_k={} top_p={} seed={}",
        plan.buffers.len(),
        plan.total_bytes() as f64 / 1e9,
        plan.weight_bytes() as f64 / 1e9,
        if args.kv_f16 { "f16" } else { "f32" },
        plan.kv_bytes() as f64 / 1e9,
        (plan.bytes_by_kind(BufferKind::Scratch) + plan.bytes_by_kind(BufferKind::Logits)) as f64
            / 1e6,
        args.binding_cap_mib,
        max_buf.map(|b| b.label.as_str()).unwrap_or("-"),
        max_buf.map(|b| b.bytes).unwrap_or(0) as f64 / 1048576.0,
        plan.temporal_emb_shards.len(),
        plan.dispatches,
        plan.temporal_dispatches,
        plan.depth_dispatches,
        args.temperature,
        args.top_k,
        args.top_p,
        args.seed,
    );

    let backend = match WgpuBackend::new_blocking() {
        Ok(b) => b,
        Err(WgpuError::NoAdapter(e)) => {
            println!("bench-gpu: NOT RUN — no wgpu adapter found on this machine.");
            println!("  adapter probe: {e}");
            println!("  upload plan above is what would be allocated; no frame time");
            println!("  is reported without GPU hardware.");
            println!(
                "  on a Mac: cargo run --release -p moshi-cli --features wgpu -- bench-gpu{}",
                if real {
                    " --weights <model.q8.gguf>"
                } else {
                    ""
                }
            );
            return ExitCode::SUCCESS;
        }
        Err(e) => {
            eprintln!("bench-gpu: backend init failed: {e}");
            return ExitCode::FAILURE;
        }
    };
    println!(
        "adapter: {} (backend {}, subgroups={}, timestamps={}, max_storage_binding={:.0} MiB)",
        backend.adapter_name,
        backend.backend,
        backend.subgroups,
        backend.timestamps,
        backend.limits.max_storage_buffer_binding_size as f64 / 1048576.0
    );

    let setup_start = Instant::now();
    let mut gpu = if let Some(file) = &mmap {
        let provider = GgufProvider::new(file, config);
        let gpu = match GpuForward::with_provider(backend, &provider, options) {
            Ok(g) => g,
            Err(e) => {
                eprintln!("bench-gpu: GPU forward construction failed: {e}");
                return ExitCode::FAILURE;
            }
        };
        println!(
            "setup: streamed GGUF upload + bind-group build {:.1} ms ({} tensor(s) \
             dequantized+requantized; 0 = raw checkpoint blocks)",
            setup_start.elapsed().as_secs_f64() * 1000.0,
            provider.converted_tensors()
        );
        gpu
    } else {
        let weights = match ForwardWeights::generate(config, 0xbeef) {
            Ok(w) => w,
            Err(e) => {
                eprintln!("bench-gpu: synthetic weight generation failed: {e}");
                return ExitCode::FAILURE;
            }
        };
        let gen_ms = setup_start.elapsed().as_secs_f64() * 1000.0;
        let upload_start = Instant::now();
        let gpu = match GpuForward::with_backend_options(backend, &weights, options) {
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
        gpu
    };

    // Feedback loop: previous text/own tokens in, user stream pad.
    let frames = args.frames;
    let warmup = args.warmup;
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
    if real {
        println!(
            "note: real checkpoint weights on this machine only; token correctness vs \
             upstream is not yet validated, and the user stream was pad tokens (no Mimi \
             input). Frame budget for reference: 80 ms."
        );
    } else {
        println!(
            "note: synthetic-weight kernel/dispatch timing at these dims only — not 7B \
             inference, no realtime claim. Frame budget for reference: 80 ms."
        );
    }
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

fn open_model(
    path: &std::path::Path,
    seed: u64,
    greedy: bool,
) -> Result<MoshiModel<GgufWeights<MmapGguf>>, String> {
    let file = MmapGguf::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
    file.validate_ranges()
        .map_err(|e| format!("{}: incomplete checkpoint: {e}", path.display()))?;
    let manifest = WeightManifest::moshika();
    let report = verify_specs(&manifest.tensors, &file.header().tensors);
    if !report.is_exact() {
        return Err(format!(
            "{}: manifest mismatch (matched {}/{}, missing {}, extra {}, mismatched {}); \
             first missing: {}",
            path.display(),
            report.matched,
            manifest.tensors.len(),
            report.missing.len(),
            report.extra.len(),
            report.mismatches.len(),
            report.missing.first().cloned().unwrap_or_default()
        ));
    }
    let mut model = MoshiModel::new(MoshiConfig::moshika(), GgufWeights::new(file), seed);
    if greedy {
        model.set_sampling(SamplingParams::greedy(), SamplingParams::greedy());
    }
    Ok(model)
}

fn step_cmd(
    weights: &std::path::Path,
    frames: usize,
    seed: u64,
    greedy: bool,
    user_tokens: Option<Vec<u32>>,
) -> Result<(), String> {
    let mut model = open_model(weights, seed, greedy)?;
    let user = user_tokens.unwrap_or_else(|| vec![2048; 8]);
    println!(
        "step: {} (manifest exact 523/523), {frames} frames, seed {seed}, {}, user codes {user:?}",
        weights.display(),
        if greedy {
            "greedy"
        } else {
            "upstream sampling"
        }
    );
    println!("note: CPU reference, single-threaded; 80 ms/frame is the realtime budget.");
    let mut ms = Vec::with_capacity(frames);
    for _ in 0..frames {
        let t = Instant::now();
        let out = model.step(&user).map_err(|e| e.to_string())?;
        let elapsed = t.elapsed().as_secs_f64() * 1000.0;
        ms.push(elapsed);
        println!(
            "frame {}: {elapsed:.1} ms text_in={} text={} audio={:?} aligned={:?} \
             norms embed={:.4} temporal={:.4} hidden={:.4} text_logits={:.4}",
            out.step,
            out.input_text_token,
            out.text_token,
            out.audio_tokens,
            out.aligned_audio_tokens,
            out.diagnostics.embed_norm,
            out.diagnostics.temporal_norm,
            out.diagnostics.hidden_norm,
            out.diagnostics.text_logits_norm,
        );
    }
    let (p50, p95, max, mean) = step_stats(ms);
    println!(
        "per-frame ms: p50={p50:.1} p95={p95:.1} max={max:.1} mean={mean:.1}; \
         KV allocated {:.1} MB (cap 3150 MB at full context)",
        model.kv_allocated_bytes() as f64 / 1e6
    );
    Ok(())
}

/// Parity stage definitions — must match scripts/parity_numpy.py.
mod parity_stages {
    pub const TEXT_TOKEN: u32 = 32000;
    pub fn audio_codes() -> Vec<u32> {
        (0..16).map(|i| (100 + 137 * i as u32) % 2048).collect()
    }
    pub fn layer0_input(embed: &[f32], t: usize) -> Vec<f32> {
        embed
            .iter()
            .enumerate()
            .map(|(i, v)| {
                v * (1.0 + 0.05 * t as f32) + 0.001 * (((i * 7 + t * 13) % 17) as f32 - 8.0) / 8.0
            })
            .collect()
    }
    pub const DEP_TEXT_TOKEN: u32 = 1234;
    pub const DEP_AUDIO_TOKEN: u32 = 777;
}

fn parity_pack(dir: &std::path::Path, out: Option<&std::path::Path>) -> Result<(), String> {
    use parity_stages::*;
    let cfg = MoshiConfig::moshika();
    let w = PackWeights::open(dir).map_err(|e| e.to_string())?;
    let embed = embed_sum(&w, &cfg, TEXT_TOKEN, &audio_codes()).map_err(|e| e.to_string())?;
    let mut kv = KvRingCache::new(1, cfg.temporal.context + 1, cfg.temporal.d_model);
    let mut layer0_out = Vec::new();
    for t in 0..3 {
        let x = layer0_input(&embed, t);
        layer0_out = block_forward(
            &w,
            "transformer.layers.0",
            &cfg.temporal,
            &x,
            &mut kv,
            0,
            t,
            true,
        )
        .map_err(|e| e.to_string())?;
    }
    let out_alpha = moshi_core::model::WeightSource::vector(&w, "out_norm.alpha", 4096)
        .map_err(|e| e.to_string())?;
    let hidden = rms_norm(&layer0_out, &out_alpha, RMS_EPS);
    let mut depth_kv = KvRingCache::new(cfg.depth.num_layers, cfg.depth.context, cfg.depth.d_model);
    let depth0 = depformer_slice_forward(&w, &cfg, 0, &hidden, DEP_TEXT_TOKEN, &mut depth_kv)
        .map_err(|e| e.to_string())?;
    let depth1 = depformer_slice_forward(&w, &cfg, 1, &hidden, DEP_AUDIO_TOKEN, &mut depth_kv)
        .map_err(|e| e.to_string())?;
    let norm = |xs: &[f32]| xs.iter().map(|v| v * v).sum::<f32>().sqrt();
    let argmax = |xs: &[f32]| moshi_core::sampling::argmax(xs);
    println!(
        "parity pack {} (real range-fetched tensors, Rust f32):",
        dir.display()
    );
    println!(
        "  embed_sum   norm={:.6} first4={:?}",
        norm(&embed),
        &embed[..4]
    );
    println!(
        "  layer0_out  norm={:.6} first4={:?}",
        norm(&layer0_out),
        &layer0_out[..4]
    );
    println!(
        "  hidden      norm={:.6} first4={:?}",
        norm(&hidden),
        &hidden[..4]
    );
    println!(
        "  depth0      norm={:.6} argmax={} first4={:?}",
        norm(&depth0),
        argmax(&depth0),
        &depth0[..4]
    );
    println!(
        "  depth1      norm={:.6} argmax={} first4={:?}",
        norm(&depth1),
        argmax(&depth1),
        &depth1[..4]
    );
    if let Some(out) = out {
        let json = serde_json::json!({
            "embed": embed, "layer0_out": layer0_out, "hidden": hidden,
            "depth0_logits": depth0, "depth1_logits": depth1,
        });
        std::fs::write(out, serde_json::to_string(&json).unwrap())
            .map_err(|e| format!("write {}: {e}", out.display()))?;
        println!("  stage vectors written to {}", out.display());
    }
    Ok(())
}

fn parity_cmd(
    weights: Option<&std::path::Path>,
    pack: Option<&std::path::Path>,
    frames: usize,
    seed: u64,
    greedy: bool,
    out: Option<&std::path::Path>,
) -> Result<(), String> {
    if let Some(dir) = pack {
        return parity_pack(dir, out);
    }
    if let Some(path) = weights {
        // Deterministic fingerprint: greedy unless sampling asked.
        let mut model = open_model(path, seed, greedy)?;
        println!(
            "parity {}: manifest exact 523/523, {frames} frames, seed {seed}, {}",
            path.display(),
            if greedy {
                "greedy"
            } else {
                "upstream sampling"
            }
        );
        for _ in 0..frames {
            let t = Instant::now();
            let o = model.step(&[2048; 8]).map_err(|e| e.to_string())?;
            println!(
                "frame {}: {:.1} ms text={} (argmax {}) audio={:?} depth_argmax={:?} \
                 norms embed={:.6} temporal={:.6} hidden={:.6} text_logits={:.6}",
                o.step,
                t.elapsed().as_secs_f64() * 1000.0,
                o.text_token,
                o.diagnostics.text_argmax,
                o.audio_tokens,
                o.diagnostics.depth_argmaxes,
                o.diagnostics.embed_norm,
                o.diagnostics.temporal_norm,
                o.diagnostics.hidden_norm,
                o.diagnostics.text_logits_norm,
            );
        }
        return Ok(());
    }
    // No weights: synthetic full-shape determinism/finiteness check.
    let run = || {
        let mut m = MoshiModel::new(MoshiConfig::moshika(), SyntheticWeights { seed: 1 }, seed);
        m.set_sampling(SamplingParams::greedy(), SamplingParams::greedy());
        let t = Instant::now();
        let outs: Vec<_> = (0..frames.max(2))
            .map(|_| m.step(&[2048; 8]).map_err(|e| e.to_string()))
            .collect::<Result<Vec<_>, _>>()?;
        Ok::<_, String>((
            outs,
            t.elapsed().as_secs_f64() * 1000.0,
            m.kv_allocated_bytes(),
        ))
    };
    let (a, ms, kv) = run()?;
    let (b, _, _) = run()?;
    if a != b {
        return Err("synthetic full-shape step is not deterministic".into());
    }
    if a.iter().any(|o| !o.diagnostics.temporal_norm.is_finite()) {
        return Err("synthetic full-shape step produced non-finite norms".into());
    }
    println!(
        "parity synthetic full-shape (32L d4096 + 8x6L d1024, structured rank-1 weights): \
         {} frames deterministic + finite, {:.1} ms total, KV {:.1} MB",
        a.len(),
        ms,
        kv as f64 / 1e6
    );
    println!("note: shape/logic check only — not dense arithmetic, not real weights.");
    Ok(())
}

fn convert_q4k(
    input: &std::path::Path,
    out_dir: &std::path::Path,
    max_shard_bytes: u64,
    force: bool,
) -> Result<(), String> {
    let src = MmapGguf::open(input).map_err(|e| format!("{}: {e}", input.display()))?;
    src.validate_ranges()
        .map_err(|e| format!("{}: incomplete checkpoint: {e}", input.display()))?;
    let h = src.header();
    println!(
        "convert-q4k: {} (GGUF v{}, {} tensors, {:.2} GB) -> {} (shards <= {} MiB)",
        input.display(),
        h.version,
        h.tensors.len(),
        src.file_len() as f64 / 1e9,
        out_dir.display(),
        max_shard_bytes / (1024 * 1024)
    );
    println!("policy: embeddings/heads Q8_0 verbatim, norms source precision, matrices Q4_K");
    let start = Instant::now();
    let mut last_pct = u64::MAX;
    let manifest = moshi_core::shard::convert_to_shards(
        &src,
        input.file_name().map(|n| n.to_string_lossy().into_owned()),
        out_dir,
        max_shard_bytes,
        force,
        &mut |done, total, bytes| {
            let pct = (done as u64 * 100) / total.max(1) as u64;
            if pct != last_pct && (pct.is_multiple_of(5) || done == total) {
                last_pct = pct;
                println!(
                    "  {done}/{total} tensors, {:.2} GB written ({:.0}s)",
                    bytes as f64 / 1e9,
                    start.elapsed().as_secs_f64()
                );
            }
        },
    )
    .map_err(|e| e.to_string())?;
    for shard in &manifest.plan.shards {
        println!(
            "  {}  {} bytes  {} tensors  sha256 {}",
            shard.file,
            shard.bytes,
            shard.tensor_count,
            shard.sha256.as_deref().unwrap_or("-")
        );
    }
    println!(
        "done in {:.0}s: {} shards, {} bytes total ({:.3} GB), manifest {}",
        start.elapsed().as_secs_f64(),
        manifest.plan.shards.len(),
        manifest.plan.total_bytes,
        manifest.plan.total_bytes as f64 / 1e9,
        out_dir.join(moshi_core::shard::MANIFEST_FILE).display()
    );
    Ok(())
}

fn q4k_plan(json: bool) -> Result<(), String> {
    let plan = moshi_core::shard::moshika_q4k_plan();
    if json {
        let manifest = moshi_core::shard::ShardManifest::new(
            plan,
            Some("model.q8.gguf (plan only; not converted)".into()),
            Some(2),
        );
        println!(
            "{}",
            serde_json::to_string_pretty(&manifest).map_err(|e| e.to_string())?
        );
        return Ok(());
    }
    println!("Moshika Q4_K shard plan (exact, from the verified 523-tensor manifest shapes)");
    println!(
        "policy: embeddings/heads Q8_0 verbatim, norms F32, matrices Q4_K; tensors never split"
    );
    for (ty, bytes) in plan.bytes_by_type() {
        println!("  {ty:<5} {bytes:>13} bytes");
    }
    for (i, shard) in plan.shards.iter().enumerate() {
        let first = plan.tensors.iter().find(|t| t.shard == i);
        let last = plan.tensors.iter().rev().find(|t| t.shard == i);
        println!(
            "  {}  {:>11} bytes  {:>3} tensors  {} .. {}",
            shard.file,
            shard.bytes,
            shard.tensor_count,
            first.map(|t| t.name.as_str()).unwrap_or("-"),
            last.map(|t| t.name.as_str()).unwrap_or("-")
        );
    }
    println!(
        "total: {} shards, {} bytes ({:.3} GB), cap {} MiB/shard",
        plan.shards.len(),
        plan.total_bytes,
        plan.total_bytes as f64 / 1e9,
        plan.max_shard_bytes / (1024 * 1024)
    );
    println!("note: plan only — no shards exist until convert-q4k runs on the Q8 checkpoint");
    println!("and the output is published; sha256 values come from that conversion.");
    Ok(())
}

fn detokenize(model: &std::path::Path, ids: &[u32]) -> Result<(), String> {
    let bytes = std::fs::read(model).map_err(|e| format!("read {}: {e}", model.display()))?;
    let detok = moshi_core::detokenizer::Detokenizer::from_model_bytes(&bytes)
        .map_err(|e| format!("{}: {e}", model.display()))?;
    eprintln!(
        "detokenize: {} pieces, model_type {}",
        detok.vocab_size(),
        detok.model_type.as_deref().unwrap_or("unknown")
    );
    println!("{}", detok.decode(ids));
    Ok(())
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
            weights,
            temperature,
            top_k,
            top_p,
            seed,
            kv_f16,
            binding_cap_mib,
        }) => bench_gpu(BenchGpuArgs {
            frames,
            warmup,
            preset,
            quant,
            temporal_layers,
            depth_layers,
            weights,
            temperature,
            top_k,
            top_p,
            seed,
            kv_f16,
            binding_cap_mib,
        }),
        Ok(Command::File { input, output, log }) => match file(&input, &output, log.as_deref()) {
            Ok(()) => ExitCode::SUCCESS,
            Err(e) => {
                eprintln!("error: {e}");
                ExitCode::FAILURE
            }
        },
        Ok(Command::Infer(args)) => match infer::run(args) {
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
        Ok(Command::Step {
            weights,
            frames,
            seed,
            greedy,
            user_tokens,
        }) => match step_cmd(&weights, frames, seed, greedy, user_tokens) {
            Ok(()) => ExitCode::SUCCESS,
            Err(e) => {
                eprintln!("error: {e}");
                ExitCode::FAILURE
            }
        },
        Ok(Command::ConvertQ4k {
            input,
            out_dir,
            max_shard_bytes,
            force,
        }) => match convert_q4k(&input, &out_dir, max_shard_bytes, force) {
            Ok(()) => ExitCode::SUCCESS,
            Err(e) => {
                eprintln!("error: {e}");
                ExitCode::FAILURE
            }
        },
        Ok(Command::Parity {
            weights,
            pack,
            frames,
            seed,
            greedy,
            out,
        }) => match parity_cmd(
            weights.as_deref(),
            pack.as_deref(),
            frames,
            seed,
            greedy,
            out.as_deref(),
        ) {
            Ok(()) => ExitCode::SUCCESS,
            Err(e) => {
                eprintln!("error: {e}");
                ExitCode::FAILURE
            }
        },
        Ok(Command::Q4kPlan { json }) => match q4k_plan(json) {
            Ok(()) => ExitCode::SUCCESS,
            Err(e) => {
                eprintln!("error: {e}");
                ExitCode::FAILURE
            }
        },
        Ok(Command::Detokenize { model, ids }) => match detokenize(&model, &ids) {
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
