//! moshi-cli — info / benchmark / file for moshi-rs.
//!
//! v0.1 runs the tiny synthetic config only. Nothing here loads or runs
//! the 7B Moshika/Moshiko checkpoint; output says so wherever a number
//! could be mistaken for 7B performance.

use moshi_audio::resample_linear;
use moshi_audio::{FRAME_SAMPLES, SAMPLE_RATE};
use moshi_cli::{parse_args, read_wav, step_stats, write_wav, Command, HELP};
use moshi_core::manifest::WeightManifest;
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
        "moshika (target 7B checkpoint shapes — NOT loaded in v0.1)",
        &MoshiConfig::moshika(),
    );
    print_config(
        "tiny (synthetic config that actually runs in v0.1)",
        &MoshiConfig::tiny(),
    );
    println!();
    let manifest = WeightManifest::moshika();
    println!(
        "weight manifest ({} — not downloaded by v0.1):",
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
    println!("  wgpu  (moshi-backend-wgpu, WGSL)      kernels naga-validated, not yet GPU-run; browser+desktop");
    println!("  cuda  (moshi-backend-cuda, cudarc)    compile-checked only; desktop NVIDIA, opt-in");
    println!("  wasm  (moshi-wasm)                    tiny config in browser worker today");
    println!();
    println!("status: v0.1 tiny synthetic engine only — real 7B weights are not");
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
        Ok(Command::File { input, output, log }) => match file(&input, &output, log.as_deref()) {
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
