//! moshi-cli library half: hand-rolled arg parsing, minimal WAV I/O,
//! and frame-timing stats. Kept in the lib so tests cover them without
//! spawning the binary. No clap, no audio crates.
//!
//! Honest status: `info`/`benchmark`/`file` run the tiny synthetic
//! config (`TinyDuplexEngine`); `inspect`/`verify-manifest` read real
//! GGUF headers; `step --weights model.q8.gguf` runs the complete
//! temporal+depth LM step on real weights (CPU reference, mmap +
//! fused Q8 matvec — seconds/frame, not realtime); `parity` runs
//! stage-parity fingerprints; `infer` runs Moshika and Mimi over WAV.
//! `convert-q4k`/`q4k-plan`/`detokenize` cover the shard pipeline
//! and SentencePiece decode. `bench-gpu`
//! (feature `wgpu`) runs the wgpu forward on synthetic weights or,
//! with `--weights`, streams a real GGUF at stock shape. No number
//! here is a 7B performance claim until it has run on GPU hardware.
//! See docs/PARITY.md, docs/Q4K-SHARDS.md, docs/WGPU-FORWARD.md.

use std::path::PathBuf;

pub const DEFAULT_SEED: u64 = 299_792_458;

/// Synthetic dims preset for `bench-gpu` (see moshi-backend-wgpu
/// `ForwardConfig::{tiny,medium,wide}`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GpuPreset {
    Tiny,
    Medium,
    Wide,
}

/// Quant format for `bench-gpu` synthetic weights. Variant names match
/// the ggml quant names exactly.
#[allow(non_camel_case_types)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GpuQuant {
    Q8_0,
    Q4_K,
}

/// Parsed command line.
#[derive(Debug, Clone, PartialEq)]
pub enum Command {
    Info,
    Benchmark {
        frames: usize,
    },
    BenchGpu {
        frames: usize,
        warmup: usize,
        preset: GpuPreset,
        quant: GpuQuant,
        temporal_layers: Option<usize>,
        depth_layers: Option<usize>,
        /// Real GGUF checkpoint path: stock Moshi shape, streamed
        /// upload. `None` = synthetic preset weights.
        weights: Option<PathBuf>,
        /// Sampling temperature (0 = greedy, the default).
        temperature: f32,
        /// Sampling top-k (0 = disabled, cap 256).
        top_k: usize,
        /// Sampling top-p (>= 1 = disabled).
        top_p: f32,
        /// Sampling RNG seed.
        seed: u32,
        /// KV storage: true = f16 (default), false = f32.
        kv_f16: bool,
        /// Storage binding cap in MiB (default 128).
        binding_cap_mib: u64,
    },
    File {
        input: PathBuf,
        output: PathBuf,
        log: Option<PathBuf>,
    },
    Infer(InferArgs),
    Inspect {
        path: PathBuf,
    },
    VerifyManifest {
        path: PathBuf,
    },
    Step {
        weights: PathBuf,
        frames: usize,
        seed: u64,
        greedy: bool,
        user_tokens: Option<Vec<u32>>,
    },
    Parity {
        weights: Option<PathBuf>,
        pack: Option<PathBuf>,
        frames: usize,
        seed: u64,
        greedy: bool,
        out: Option<PathBuf>,
    },
    /// Q8 GGUF -> Q4_K shards + manifest.json (streaming, mmap).
    ConvertQ4k {
        input: PathBuf,
        out_dir: PathBuf,
        max_shard_bytes: u64,
        force: bool,
    },
    /// Exact Moshika Q4_K shard plan from the manifest shapes.
    Q4kPlan {
        json: bool,
    },
    /// SentencePiece token ids -> text.
    Detokenize {
        model: PathBuf,
        ids: Vec<u32>,
    },
    Help,
}

#[derive(Debug, Clone, PartialEq)]
pub struct InferArgs {
    pub input: PathBuf,
    pub output: PathBuf,
    pub weights: PathBuf,
    pub mimi: PathBuf,
    pub tokenizer: Option<PathBuf>,
    pub greedy: bool,
}

pub const HELP: &str = "\
moshi-cli — Moshi full-duplex engine, desktop CLI

USAGE:
    moshi-cli <SUBCOMMAND> [OPTIONS]

SUBCOMMANDS:
    info                          Config shapes, weight manifest, backend matrix, status
    benchmark [--frames N]        Time N tiny-engine steps on silence (default 250 = 20 s of audio)
    bench-gpu [--frames N] [--warmup N] [--preset tiny|medium|wide]
              [--quant q8_0|q4_k] [--temporal-layers N] [--depth-layers N]
              [--weights model.q8.gguf] [--temperature F] [--top-k N]
              [--top-p F] [--seed N] [--kv f16|f32] [--binding-cap-mib N]
                                  Time the wgpu temporal+depth forward step
                                  (needs --features wgpu build; defaults:
                                  100 frames, 10 warmup, wide synthetic, q8_0,
                                  greedy, f16 KV, 128 MiB binding cap).
                                  --weights streams a real GGUF checkpoint at
                                  stock Moshi shape (layer overrides rejected
                                  with it). Missing weights file -> clear
                                  error, exit 1. No adapter -> upload plan
                                  printed, NOT RUN diagnostic, exit 0.
    file <in.wav> <out.wav> [--log tokens.txt]
                                  Run the tiny engine over a WAV file frame by frame;
                                  writes output WAV + inner-monologue token log
    infer <in.wav> <out.wav> --weights <model.q8.gguf> --mimi <codec.safetensors>
              [--tokenizer <tokenizer.model>] [--greedy]
                                  Run real Moshika and Mimi offline on the CPU;
                                  writes 24 kHz mono WAV + token trace
    inspect <file.gguf>           GGUF header: version, metadata, tensor count,
                                  type histogram, data layout (mmap; header only
                                  is enough, tensor data is not read)
    verify-manifest <file.gguf>   Check a GGUF header against the verified
                                  Moshika 523-tensor manifest; exit 1 on mismatch
    step --weights <model.q8.gguf> [--frames N] [--seed S] [--greedy]
              [--user t0,t1,...,t7]
                                  Full temporal+depth LM step on real weights
                                  (CPU reference; user stream pad unless --user
                                  gives 8 Mimi codes). Per-frame timing + tokens.
                                  Default seed 299792458, upstream sampling
                                  (text TopK25/T0.8, audio TopK250/T0.8).
    parity [--weights <model.q8.gguf> | --pack <dir>] [--frames N]
              [--seed S] [--greedy] [--out stages.json]
                                  Stage-parity fingerprint. --pack: embed-sum,
                                  layer-0 block, depformer slices 0-1 on real
                                  range-fetched tensors (scripts/parity_fetch.py),
                                  vectors to --out for NumPy comparison.
                                  --weights: manifest + deterministic step norms.
                                  Neither: synthetic full-shape step check.
    convert-q4k --in <model.q8.gguf> --out-dir <shards/>
              [--max-shard-mib N] [--force]
                                  Stream-convert a Q8 GGUF to browser Q4_K
                                  shards (<=512 MiB each by default) +
                                  manifest.json with per-shard SHA-256.
                                  Embeddings/heads stay Q8_0 (verbatim),
                                  norms stay F32, matrices become Q4_K.
                                  mmap + chunked: the checkpoint is never
                                  loaded into RAM. Refuses to overwrite a
                                  complete conversion without --force.
    q4k-plan [--json]             Exact Moshika Q4_K shard plan (count,
                                  sizes, total) from the verified manifest
                                  shapes; no checkpoint download needed
    detokenize --model <tokenizer_spm_32k_3.model> <id> [id...]
                                  SentencePiece ids -> inner-monologue text
                                  (ids may also be comma-separated)
    help                          This text

NOTES:
    benchmark/bench-gpu/file run synthetic configs/weights only; their
    numbers say nothing about 7B performance and file-mode output audio
    is stub synthesis, not speech. step/parity --weights run the real
    7B LM on the CPU reference (not realtime; mmap'd Q8 weights, KV
    cache grows ~1 MB/frame to a 3.15 GB cap at full context).
    Input WAV: 16-bit PCM or 32-bit float, any channel count (downmixed),
    any sample rate (linear-resampled to 24 kHz). Output: 16-bit mono 24 kHz.
";

/// Parse argv (without program name). Unknown input is an error string
/// the caller prints next to HELP; never panics.
pub fn parse_args(args: &[String]) -> Result<Command, String> {
    let Some((cmd, rest)) = args.split_first() else {
        return Ok(Command::Help);
    };
    match cmd.as_str() {
        "help" | "--help" | "-h" => Ok(Command::Help),
        "info" if rest.is_empty() => Ok(Command::Info),
        "info" => Err(format!("info takes no arguments, got: {}", rest.join(" "))),
        "benchmark" | "bench" => {
            let mut frames = 250usize;
            let mut i = 0;
            while i < rest.len() {
                match rest[i].as_str() {
                    "--frames" | "-n" => {
                        let v = rest.get(i + 1).ok_or("--frames needs a value")?;
                        frames = v.parse().map_err(|_| format!("bad --frames value: {v}"))?;
                        if frames == 0 {
                            return Err("--frames must be > 0".into());
                        }
                        i += 2;
                    }
                    other => return Err(format!("unknown benchmark option: {other}")),
                }
            }
            Ok(Command::Benchmark { frames })
        }
        "bench-gpu" => {
            let (mut frames, mut warmup) = (100usize, 10usize);
            let (mut preset, mut quant) = (GpuPreset::Wide, GpuQuant::Q8_0);
            let (mut temporal_layers, mut depth_layers) = (None, None);
            let mut weights: Option<PathBuf> = None;
            let (mut temperature, mut top_k, mut top_p, mut seed) = (0.0f32, 0usize, 1.0f32, 0u32);
            let (mut kv_f16, mut binding_cap_mib) = (true, 128u64);
            let mut i = 0;
            while i < rest.len() {
                let opt = rest[i].as_str();
                let val = rest
                    .get(i + 1)
                    .ok_or_else(|| format!("{opt} needs a value"))?;
                match opt {
                    "--frames" | "-n" => {
                        frames = val
                            .parse()
                            .map_err(|_| format!("bad --frames value: {val}"))?;
                        if frames == 0 {
                            return Err("--frames must be > 0".into());
                        }
                    }
                    "--warmup" => {
                        warmup = val
                            .parse()
                            .map_err(|_| format!("bad --warmup value: {val}"))?;
                    }
                    "--preset" => {
                        preset = match val.as_str() {
                            "tiny" => GpuPreset::Tiny,
                            "medium" => GpuPreset::Medium,
                            "wide" => GpuPreset::Wide,
                            other => {
                                return Err(format!("unknown --preset: {other} (tiny|medium|wide)"))
                            }
                        };
                    }
                    "--quant" => {
                        quant = match val.as_str() {
                            "q8_0" | "q8" => GpuQuant::Q8_0,
                            "q4_k" | "q4" => GpuQuant::Q4_K,
                            other => return Err(format!("unknown --quant: {other} (q8_0|q4_k)")),
                        };
                    }
                    "--temporal-layers" => {
                        let n: usize = val
                            .parse()
                            .map_err(|_| format!("bad --temporal-layers value: {val}"))?;
                        if n == 0 {
                            return Err("--temporal-layers must be > 0".into());
                        }
                        temporal_layers = Some(n);
                    }
                    "--depth-layers" => {
                        let n: usize = val
                            .parse()
                            .map_err(|_| format!("bad --depth-layers value: {val}"))?;
                        if n == 0 {
                            return Err("--depth-layers must be > 0".into());
                        }
                        depth_layers = Some(n);
                    }
                    "--weights" => {
                        weights = Some(PathBuf::from(val));
                    }
                    "--temperature" => {
                        temperature = val
                            .parse()
                            .map_err(|_| format!("bad --temperature value: {val}"))?;
                        if !temperature.is_finite() || temperature < 0.0 {
                            return Err("--temperature must be finite >= 0".into());
                        }
                    }
                    "--top-k" => {
                        top_k = val
                            .parse()
                            .map_err(|_| format!("bad --top-k value: {val}"))?;
                        if top_k > 256 {
                            return Err("--top-k must be <= 256 (GPU sampler cap)".into());
                        }
                    }
                    "--top-p" => {
                        top_p = val
                            .parse()
                            .map_err(|_| format!("bad --top-p value: {val}"))?;
                        if !top_p.is_finite() || top_p <= 0.0 {
                            return Err("--top-p must be finite > 0".into());
                        }
                    }
                    "--seed" => {
                        seed = val
                            .parse()
                            .map_err(|_| format!("bad --seed value: {val}"))?;
                    }
                    "--kv" => {
                        kv_f16 = match val.as_str() {
                            "f16" => true,
                            "f32" => false,
                            other => return Err(format!("unknown --kv: {other} (f16|f32)")),
                        };
                    }
                    "--binding-cap-mib" => {
                        binding_cap_mib = val
                            .parse()
                            .map_err(|_| format!("bad --binding-cap-mib value: {val}"))?;
                        if binding_cap_mib == 0 {
                            return Err("--binding-cap-mib must be > 0".into());
                        }
                    }
                    other => return Err(format!("unknown bench-gpu option: {other}")),
                }
                i += 2;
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
            })
        }
        "file" => {
            let mut positional: Vec<PathBuf> = Vec::new();
            let mut log = None;
            let mut i = 0;
            while i < rest.len() {
                match rest[i].as_str() {
                    "--log" => {
                        let v = rest.get(i + 1).ok_or("--log needs a path")?;
                        log = Some(PathBuf::from(v));
                        i += 2;
                    }
                    s if s.starts_with('-') => return Err(format!("unknown file option: {s}")),
                    s => {
                        positional.push(PathBuf::from(s));
                        i += 1;
                    }
                }
            }
            match positional.len() {
                2 => Ok(Command::File {
                    input: positional[0].clone(),
                    output: positional[1].clone(),
                    log,
                }),
                n => Err(format!("file needs <in.wav> <out.wav>, got {n} path(s)")),
            }
        }
        "infer" => parse_infer(rest).map(Command::Infer),
        "inspect" | "verify-manifest" => {
            let [path] = rest else {
                return Err(format!("{cmd} needs exactly one <file.gguf> path"));
            };
            let path = PathBuf::from(path);
            Ok(if cmd == "inspect" {
                Command::Inspect { path }
            } else {
                Command::VerifyManifest { path }
            })
        }
        "step" | "parity" => parse_step_parity(cmd, rest),
        "convert-q4k" => {
            let (mut input, mut out_dir) = (None, None);
            let mut max_shard_bytes = moshi_core::shard::MAX_SHARD_BYTES;
            let mut force = false;
            let mut i = 0;
            while i < rest.len() {
                match rest[i].as_str() {
                    "--force" => {
                        force = true;
                        i += 1;
                    }
                    "--in" | "--out-dir" | "--max-shard-mib" => {
                        let opt = rest[i].as_str();
                        let val = rest
                            .get(i + 1)
                            .ok_or_else(|| format!("{opt} needs a value"))?;
                        match opt {
                            "--in" => input = Some(PathBuf::from(val)),
                            "--out-dir" => out_dir = Some(PathBuf::from(val)),
                            _ => {
                                let mib: u64 = val
                                    .parse()
                                    .map_err(|_| format!("bad --max-shard-mib value: {val}"))?;
                                if mib == 0 {
                                    return Err("--max-shard-mib must be > 0".into());
                                }
                                max_shard_bytes = mib * 1024 * 1024;
                            }
                        }
                        i += 2;
                    }
                    other => return Err(format!("unknown convert-q4k option: {other}")),
                }
            }
            Ok(Command::ConvertQ4k {
                input: input.ok_or("convert-q4k needs --in <model.q8.gguf>")?,
                out_dir: out_dir.ok_or("convert-q4k needs --out-dir <shards/>")?,
                max_shard_bytes,
                force,
            })
        }
        "q4k-plan" => match rest {
            [] => Ok(Command::Q4kPlan { json: false }),
            [flag] if flag == "--json" => Ok(Command::Q4kPlan { json: true }),
            _ => Err("q4k-plan takes only optional --json".into()),
        },
        "detokenize" => {
            let mut model = None;
            let mut ids = Vec::new();
            let mut i = 0;
            while i < rest.len() {
                match rest[i].as_str() {
                    "--model" => {
                        let val = rest.get(i + 1).ok_or("--model needs a path")?;
                        model = Some(PathBuf::from(val));
                        i += 2;
                    }
                    s => {
                        for part in s.split(',').filter(|p| !p.is_empty()) {
                            ids.push(part.parse().map_err(|_| format!("bad token id: {part}"))?);
                        }
                        i += 1;
                    }
                }
            }
            if ids.is_empty() {
                return Err("detokenize needs at least one token id".into());
            }
            Ok(Command::Detokenize {
                model: model.ok_or("detokenize needs --model <tokenizer.model>")?,
                ids,
            })
        }
        other => Err(format!("unknown subcommand: {other}")),
    }
}

// ---------------------------------------------------------------- WAV I/O

/// Decoded WAV: mono f32 PCM in [-1, 1] plus its sample rate.
#[derive(Debug, Clone, PartialEq)]
pub struct WavData {
    pub sample_rate: u32,
    pub pcm: Vec<f32>,
}

fn u16le(b: &[u8]) -> u16 {
    u16::from_le_bytes([b[0], b[1]])
}
fn u32le(b: &[u8]) -> u32 {
    u32::from_le_bytes([b[0], b[1], b[2], b[3]])
}

/// Minimal RIFF/WAVE reader: PCM16 (format 1) and float32 (format 3),
/// any channel count, downmixed to mono. Extra chunks are skipped.
pub fn read_wav(bytes: &[u8]) -> Result<WavData, String> {
    if bytes.len() < 44 || &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
        return Err("not a RIFF/WAVE file".into());
    }
    let (mut format, mut channels, mut rate, mut bits) = (0u16, 0u16, 0u32, 0u16);
    let mut data: Option<&[u8]> = None;
    let mut pos = 12usize;
    while pos + 8 <= bytes.len() {
        let id = &bytes[pos..pos + 4];
        let size = u32le(&bytes[pos + 4..pos + 8]) as usize;
        let body = bytes
            .get(pos + 8..pos + 8 + size)
            .ok_or("truncated chunk")?;
        match id {
            b"fmt " => {
                if body.len() < 16 {
                    return Err("short fmt chunk".into());
                }
                format = u16le(&body[0..2]);
                channels = u16le(&body[2..4]);
                rate = u32le(&body[4..8]);
                bits = u16le(&body[14..16]);
            }
            b"data" => data = Some(body),
            _ => {}
        }
        pos += 8 + size + (size & 1); // chunks are word-aligned
    }
    let data = data.ok_or("no data chunk")?;
    if channels == 0 || rate == 0 {
        return Err("missing fmt chunk".into());
    }
    let ch = channels as usize;
    let pcm: Vec<f32> = match (format, bits) {
        (1, 16) => data
            .chunks_exact(2 * ch)
            .map(|f| {
                f.as_chunks::<2>()
                    .0
                    .iter()
                    .map(|s| i16::from_le_bytes(*s) as f32 / 32768.0)
                    .sum::<f32>()
                    / ch as f32
            })
            .collect(),
        (3, 32) => data
            .chunks_exact(4 * ch)
            .map(|f| {
                f.as_chunks::<4>()
                    .0
                    .iter()
                    .map(|s| f32::from_le_bytes(*s))
                    .sum::<f32>()
                    / ch as f32
            })
            .collect(),
        _ => {
            return Err(format!(
                "unsupported WAV format {format}/{bits}-bit (want PCM16 or float32)"
            ))
        }
    };
    Ok(WavData {
        sample_rate: rate,
        pcm,
    })
}

/// 16-bit mono WAV writer (canonical 44-byte header).
pub fn write_wav(pcm: &[f32], sample_rate: u32) -> Vec<u8> {
    let data_len = (pcm.len() * 2) as u32;
    let mut out = Vec::with_capacity(44 + data_len as usize);
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&(36 + data_len).to_le_bytes());
    out.extend_from_slice(b"WAVEfmt ");
    out.extend_from_slice(&16u32.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes()); // PCM
    out.extend_from_slice(&1u16.to_le_bytes()); // mono
    out.extend_from_slice(&sample_rate.to_le_bytes());
    out.extend_from_slice(&(sample_rate * 2).to_le_bytes()); // byte rate
    out.extend_from_slice(&2u16.to_le_bytes()); // block align
    out.extend_from_slice(&16u16.to_le_bytes()); // bits
    out.extend_from_slice(b"data");
    out.extend_from_slice(&data_len.to_le_bytes());
    for &s in pcm {
        let v = (s.clamp(-1.0, 1.0) * 32767.0).round() as i16;
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

/// Linear resample from moshi-audio (48k->24k etc.), re-exported for tests/callers.
pub use moshi_audio::resample_linear;

// ------------------------------------------------------------------- stats

/// Percentile of a sorted slice, nearest-rank, p in [0, 100].
pub fn percentile(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let rank = ((p / 100.0) * sorted.len() as f64).ceil() as usize;
    sorted[rank.saturating_sub(1).min(sorted.len() - 1)]
}

/// (p50, p95, max, mean) of per-step milliseconds.
pub fn step_stats(mut ms: Vec<f64>) -> (f64, f64, f64, f64) {
    if ms.is_empty() {
        return (0.0, 0.0, 0.0, 0.0);
    }
    ms.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let mean = ms.iter().sum::<f64>() / ms.len() as f64;
    (
        percentile(&ms, 50.0),
        percentile(&ms, 95.0),
        *ms.last().unwrap(),
        mean,
    )
}

fn parse_infer(args: &[String]) -> Result<InferArgs, String> {
    let mut paths = Vec::new();
    let (mut weights, mut mimi, mut tokenizer) = (None, None, None);
    let mut greedy = false;
    let mut args = args.iter();
    while let Some(arg) = args.next() {
        let slot = match arg.as_str() {
            "--weights" => &mut weights,
            "--mimi" => &mut mimi,
            "--tokenizer" => &mut tokenizer,
            "--greedy" => {
                greedy = true;
                continue;
            }
            flag if flag.starts_with('-') => return Err(format!("unknown infer option: {flag}")),
            path => {
                paths.push(PathBuf::from(path));
                continue;
            }
        };
        let path = args
            .next()
            .filter(|path| !path.starts_with("--"))
            .ok_or_else(|| format!("{arg} needs a path"))?;
        if slot.replace(PathBuf::from(path)).is_some() {
            return Err(format!("duplicate infer option: {arg}"));
        }
    }
    let [input, output] = paths
        .try_into()
        .map_err(|_| "infer needs <in.wav> <out.wav>")?;
    Ok(InferArgs {
        input,
        output,
        weights: weights.ok_or("infer needs --weights <model.q8.gguf>")?,
        mimi: mimi.ok_or("infer needs --mimi <codec.safetensors>")?,
        tokenizer,
        greedy,
    })
}

/// Shared option parsing for `step` / `parity`.
fn parse_step_parity(cmd: &str, rest: &[String]) -> Result<Command, String> {
    let (mut weights, mut pack, mut out) = (None, None, None);
    let (mut frames, mut seed, mut greedy) = (10usize, DEFAULT_SEED, false);
    let mut user_tokens = None;
    let mut i = 0;
    while i < rest.len() {
        let opt = rest[i].as_str();
        if opt == "--greedy" {
            greedy = true;
            i += 1;
            continue;
        }
        let val = rest
            .get(i + 1)
            .ok_or_else(|| format!("{opt} needs a value"))?;
        match opt {
            "--weights" => weights = Some(PathBuf::from(val)),
            "--pack" => pack = Some(PathBuf::from(val)),
            "--out" => out = Some(PathBuf::from(val)),
            "--frames" | "-n" => {
                frames = val
                    .parse()
                    .map_err(|_| format!("bad --frames value: {val}"))?;
                if frames == 0 {
                    return Err("--frames must be > 0".into());
                }
            }
            "--seed" => {
                seed = val
                    .parse()
                    .map_err(|_| format!("bad --seed value: {val}"))?;
            }
            "--user" => {
                let toks: Result<Vec<u32>, _> =
                    val.split(',').map(|t| t.trim().parse::<u32>()).collect();
                let toks = toks.map_err(|_| format!("bad --user value: {val}"))?;
                if toks.len() != 8 || toks.iter().any(|&t| t > 2048) {
                    return Err("--user needs 8 comma-separated codes, each <= 2048".into());
                }
                user_tokens = Some(toks);
            }
            other => return Err(format!("unknown {cmd} option: {other}")),
        }
        i += 2;
    }
    if cmd == "step" {
        if pack.is_some() || out.is_some() {
            return Err("step takes --weights, not --pack/--out".into());
        }
        let weights = weights.ok_or("step needs --weights <model.q8.gguf>")?;
        Ok(Command::Step {
            weights,
            frames,
            seed,
            greedy,
            user_tokens,
        })
    } else {
        if weights.is_some() && pack.is_some() {
            return Err("parity takes --weights or --pack, not both".into());
        }
        if user_tokens.is_some() {
            return Err("parity does not take --user".into());
        }
        Ok(Command::Parity {
            weights,
            pack,
            frames,
            seed,
            greedy,
            out,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn args(v: &[&str]) -> Vec<String> {
        v.iter().map(|s| s.to_string()).collect()
    }

    #[test]
    fn infer_requires_both_checkpoints() {
        assert_eq!(
            parse_args(&args(&[
                "infer",
                "in.wav",
                "out.wav",
                "--weights",
                "lm.gguf",
                "--mimi",
                "codec.safetensors",
                "--tokenizer",
                "tokenizer.model",
                "--greedy",
            ]))
            .unwrap(),
            Command::Infer(InferArgs {
                input: "in.wav".into(),
                output: "out.wav".into(),
                weights: "lm.gguf".into(),
                mimi: "codec.safetensors".into(),
                tokenizer: Some("tokenizer.model".into()),
                greedy: true,
            })
        );
        assert!(parse_args(&args(&[
            "infer",
            "in.wav",
            "out.wav",
            "--weights",
            "lm.gguf"
        ]))
        .is_err());
        assert!(parse_args(&args(&["infer", "in.wav", "out.wav", "--mimi", "--greedy"])).is_err());
    }

    #[test]
    fn parse_subcommands() {
        assert_eq!(parse_args(&args(&[])).unwrap(), Command::Help);
        assert_eq!(parse_args(&args(&["info"])).unwrap(), Command::Info);
        assert_eq!(
            parse_args(&args(&["benchmark"])).unwrap(),
            Command::Benchmark { frames: 250 }
        );
        assert_eq!(
            parse_args(&args(&["benchmark", "--frames", "10"])).unwrap(),
            Command::Benchmark { frames: 10 }
        );
        assert_eq!(
            parse_args(&args(&["file", "a.wav", "b.wav", "--log", "t.txt"])).unwrap(),
            Command::File {
                input: "a.wav".into(),
                output: "b.wav".into(),
                log: Some("t.txt".into())
            }
        );
        assert_eq!(
            parse_args(&args(&["inspect", "model.q8.gguf"])).unwrap(),
            Command::Inspect {
                path: "model.q8.gguf".into()
            }
        );
        assert_eq!(
            parse_args(&args(&["verify-manifest", "model.q8.gguf"])).unwrap(),
            Command::VerifyManifest {
                path: "model.q8.gguf".into()
            }
        );
        assert!(parse_args(&args(&["inspect"])).is_err());
        assert!(parse_args(&args(&["inspect", "a.gguf", "b.gguf"])).is_err());
        assert_eq!(
            parse_args(&args(&["bench-gpu"])).unwrap(),
            Command::BenchGpu {
                frames: 100,
                warmup: 10,
                preset: GpuPreset::Wide,
                quant: GpuQuant::Q8_0,
                temporal_layers: None,
                depth_layers: None,
                weights: None,
                temperature: 0.0,
                top_k: 0,
                top_p: 1.0,
                seed: 0,
                kv_f16: true,
                binding_cap_mib: 128,
            }
        );
        assert_eq!(
            parse_args(&args(&[
                "bench-gpu",
                "--preset",
                "medium",
                "--quant",
                "q4_k",
                "--frames",
                "5",
                "--temporal-layers",
                "4",
            ]))
            .unwrap(),
            Command::BenchGpu {
                frames: 5,
                warmup: 10,
                preset: GpuPreset::Medium,
                quant: GpuQuant::Q4_K,
                temporal_layers: Some(4),
                depth_layers: None,
                weights: None,
                temperature: 0.0,
                top_k: 0,
                top_p: 1.0,
                seed: 0,
                kv_f16: true,
                binding_cap_mib: 128,
            }
        );
        assert_eq!(
            parse_args(&args(&[
                "convert-q4k",
                "--in",
                "model.q8.gguf",
                "--out-dir",
                "shards",
            ]))
            .unwrap(),
            Command::ConvertQ4k {
                input: "model.q8.gguf".into(),
                out_dir: "shards".into(),
                max_shard_bytes: 512 * 1024 * 1024,
                force: false,
            }
        );
        assert_eq!(
            parse_args(&args(&[
                "convert-q4k",
                "--out-dir",
                "s",
                "--in",
                "m.gguf",
                "--max-shard-mib",
                "64",
                "--force",
            ]))
            .unwrap(),
            Command::ConvertQ4k {
                input: "m.gguf".into(),
                out_dir: "s".into(),
                max_shard_bytes: 64 * 1024 * 1024,
                force: true,
            }
        );
        assert!(parse_args(&args(&["convert-q4k", "--in", "m.gguf"])).is_err());
        assert_eq!(
            parse_args(&args(&["q4k-plan"])).unwrap(),
            Command::Q4kPlan { json: false }
        );
        assert_eq!(
            parse_args(&args(&["q4k-plan", "--json"])).unwrap(),
            Command::Q4kPlan { json: true }
        );
        assert_eq!(
            parse_args(&args(&[
                "detokenize",
                "--model",
                "tok.model",
                "11725,671",
                "263"
            ]))
            .unwrap(),
            Command::Detokenize {
                model: "tok.model".into(),
                ids: vec![11725, 671, 263],
            }
        );
        assert!(parse_args(&args(&["detokenize", "--model", "tok.model"])).is_err());
        assert!(parse_args(&args(&["detokenize", "12"])).is_err());
        // Real-weights + sampling flags.
        let cmd = parse_args(&args(&[
            "bench-gpu",
            "--weights",
            "model.q8.gguf",
            "--temperature",
            "0.8",
            "--top-k",
            "40",
            "--top-p",
            "0.95",
            "--seed",
            "42",
            "--kv",
            "f32",
            "--binding-cap-mib",
            "96",
        ]))
        .unwrap();
        match cmd {
            Command::BenchGpu {
                weights,
                temperature,
                top_k,
                top_p,
                seed,
                kv_f16,
                binding_cap_mib,
                ..
            } => {
                assert_eq!(weights, Some("model.q8.gguf".into()));
                assert_eq!((temperature, top_k, top_p, seed), (0.8, 40, 0.95, 42));
                assert!(!kv_f16);
                assert_eq!(binding_cap_mib, 96);
            }
            other => panic!("expected BenchGpu, got {other:?}"),
        }
        assert!(parse_args(&args(&["bench-gpu", "--top-k", "257"])).is_err());
        assert!(parse_args(&args(&["bench-gpu", "--temperature", "-1"])).is_err());
        assert!(parse_args(&args(&["bench-gpu", "--kv", "f8"])).is_err());
        assert!(parse_args(&args(&["bench-gpu", "--preset", "huge"])).is_err());
        assert!(parse_args(&args(&["bench-gpu", "--frames", "0"])).is_err());
        assert!(parse_args(&args(&["nope"])).is_err());
        assert!(parse_args(&args(&["benchmark", "--frames", "0"])).is_err());
        assert!(parse_args(&args(&["file", "only.wav"])).is_err());
        assert_eq!(
            parse_args(&args(&[
                "step",
                "--weights",
                "m.gguf",
                "--frames",
                "3",
                "--greedy"
            ]))
            .unwrap(),
            Command::Step {
                weights: "m.gguf".into(),
                frames: 3,
                seed: 299_792_458,
                greedy: true,
                user_tokens: None,
            }
        );
        assert!(parse_args(&args(&["step"])).is_err());
        assert!(parse_args(&args(&["step", "--weights", "m.gguf", "--user", "1,2"])).is_err());
        assert_eq!(
            parse_args(&args(&["parity", "--pack", "cache-t2", "--out", "s.json"])).unwrap(),
            Command::Parity {
                weights: None,
                pack: Some("cache-t2".into()),
                frames: 10,
                seed: 299_792_458,
                greedy: false,
                out: Some("s.json".into()),
            }
        );
        assert!(parse_args(&args(&["parity", "--weights", "m.gguf", "--pack", "d"])).is_err());
    }

    #[test]
    fn wav_roundtrip_16bit_mono() {
        let pcm: Vec<f32> = (0..1920).map(|i| (i as f32 / 1920.0) * 2.0 - 1.0).collect();
        let bytes = write_wav(&pcm, 24000);
        let back = read_wav(&bytes).unwrap();
        assert_eq!(back.sample_rate, 24000);
        assert_eq!(back.pcm.len(), pcm.len());
        for (a, b) in pcm.iter().zip(&back.pcm) {
            // write scales by 32767, read by 32768: ~1.5 LSB worst case.
            assert!((a - b).abs() < 2.0 / 32767.0, "{a} vs {b}");
        }
    }

    #[test]
    fn wav_rejects_garbage_and_resample_halves() {
        assert!(read_wav(b"not a wav at all, nope, no").is_err());
        let half = resample_linear(&vec![0.5; 3840], 48000, 24000);
        assert_eq!(half.len(), 1920);
        assert!(half.iter().all(|s| (*s - 0.5).abs() < 1e-6));
    }

    #[test]
    fn stats_percentiles() {
        let (p50, p95, max, mean) = step_stats((1..=100).map(|i| i as f64).collect());
        assert_eq!((p50, p95, max), (50.0, 95.0, 100.0));
        assert!((mean - 50.5).abs() < 1e-9);
    }
}
