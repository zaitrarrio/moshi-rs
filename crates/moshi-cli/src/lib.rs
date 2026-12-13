//! moshi-cli library half: hand-rolled arg parsing, minimal WAV I/O,
//! and frame-timing stats. Kept in the lib so tests cover them without
//! spawning the binary. No clap, no audio crates.
//!
//! Honest status: `info`/`benchmark`/`file` run the tiny synthetic
//! config (`TinyDuplexEngine`); `inspect`/`verify-manifest` read real
//! GGUF headers via the moshi-core mmap loader but do not run the
//! model; `bench-gpu` (feature `wgpu`) runs the wgpu temporal+depth
//! forward on synthetic weights at configurable dims. None of these
//! loads or runs the 7B Moshika/Moshiko checkpoint, and no number
//! here is a 7B performance claim.

use std::path::PathBuf;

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
#[derive(Debug, Clone, PartialEq, Eq)]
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
    },
    File {
        input: PathBuf,
        output: PathBuf,
        log: Option<PathBuf>,
    },
    Inspect {
        path: PathBuf,
    },
    VerifyManifest {
        path: PathBuf,
    },
    Help,
}

pub const HELP: &str = "\
moshi-cli — Moshi full-duplex engine, desktop CLI (v0.1, tiny synthetic config)

USAGE:
    moshi-cli <SUBCOMMAND> [OPTIONS]

SUBCOMMANDS:
    info                          Config shapes, weight manifest, backend matrix, status
    benchmark [--frames N]        Time N tiny-engine steps on silence (default 250 = 20 s of audio)
    bench-gpu [--frames N] [--warmup N] [--preset tiny|medium|wide]
              [--quant q8_0|q4_k] [--temporal-layers N] [--depth-layers N]
                                  Time the wgpu temporal+depth forward step on
                                  synthetic weights (needs --features wgpu build;
                                  defaults: 100 frames, 10 warmup, wide, q8_0).
                                  No adapter -> clear diagnostic, exit 0.
    file <in.wav> <out.wav> [--log tokens.txt]
                                  Run the tiny engine over a WAV file frame by frame;
                                  writes output WAV + inner-monologue token log
    inspect <file.gguf>           GGUF header: version, metadata, tensor count,
                                  type histogram, data layout (mmap; header only
                                  is enough, tensor data is not read)
    verify-manifest <file.gguf>   Check a GGUF header against the verified
                                  Moshika 523-tensor manifest; exit 1 on mismatch
    help                          This text

NOTES:
    Everything runs synthetic configs/weights only. The 7B Moshika/Moshiko
    weights are not loaded; benchmark/bench-gpu numbers say nothing about
    7B performance and file-mode output audio is stub synthesis, not speech.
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

#[cfg(test)]
mod tests {
    use super::*;

    fn args(v: &[&str]) -> Vec<String> {
        v.iter().map(|s| s.to_string()).collect()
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
            }
        );
        assert!(parse_args(&args(&["bench-gpu", "--preset", "huge"])).is_err());
        assert!(parse_args(&args(&["bench-gpu", "--frames", "0"])).is_err());
        assert!(parse_args(&args(&["nope"])).is_err());
        assert!(parse_args(&args(&["benchmark", "--frames", "0"])).is_err());
        assert!(parse_args(&args(&["file", "only.wav"])).is_err());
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
