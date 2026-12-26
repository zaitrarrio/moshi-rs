//! moshi-server — one duplex Moshi session per process, implementing
//! the deploy/gke contract: `GET /healthz` (process), `GET /readyz`
//! (weights resident + warmup frame done), `POST /admin/drain`,
//! `GET /metrics`, WebSocket session at `/api/chat` (also `/ws`).
//!
//! Wire protocol: client sends binary frames of 1920 PCM16-LE samples
//! (80 ms @ 24 kHz); server replies one binary PCM16 frame per input
//! frame plus JSON text events (`{"type":"text","token":N,"text":"…"}`,
//! `{"type":"session",…}` hello, `{"type":"end","reason":…}`).
//! Auth: `Authorization: Bearer $AUTH_TOKEN` or `?token=` (browsers
//! cannot set WS headers). Empty AUTH_TOKEN = no auth (local dev only,
//! logged loudly).
//!
//! HONEST STATE: CPU backend is functional (real GGUF + real Mimi when
//! weights are present; tiny synthetic otherwise, labelled in hello)
//! but NOT realtime at 7B scale. CUDA backend (feature `cuda`) is
//! wired into the session loop and L4-verified 2026-12-14 (Cloud Run
//! L4, docs/CUDA-FORWARD.md): greedy parity vs CPU, but Q8 frame time
//! ~87-93 ms > 80 ms budget — near-realtime, not realtime, until
//! Q4_K / kernel tuning lands. Mimi encode/decode CPU by default;
//! `MOSHI_MIMI_GPU=1` (CUDA backend + feature) moves the SEANet conv
//! stacks to GPU, transformer+RVQ stay CPU (docs/MIMI-GPU.md).
//!
//! Pipeline (default on for real/CUDA engines, `MOSHI_PIPELINE=0`
//! disables): the session thread runs read -> Mimi encode ->
//! transformer step, then hands the aligned audio tokens to a
//! decode worker thread (bounded queue, capacity 2) and
//! immediately reads/encodes the next frame while the worker
//! Mimi-decodes and writes the previous one. Decode of frame N
//! starts as soon as step N finishes, so the pipeline adds no
//! frame of latency — it only overlaps decode(N) with
//! encode+step(N+1), taking Mimi decode (~18 ms measured) off the
//! critical path. Each Mimi half dispatches into its own pool
//! (encode / decode), so their kernels run concurrently instead
//! of serializing on one dispatch lock; size the pools so
//! enc + dec fits the core count — e.g. enc 3 / dec 4 via
//! `MOSHI_MIMI_ENC_THREADS`/`MOSHI_MIMI_DEC_THREADS` on 8 vCPU
//! (the session thread is
//! the encode caller and also runs the step; decode also overlaps
//! the step, when the encode pool is idle). The legacy
//! `MOSHI_MIMI_THREADS` now sizes EACH direction, so 7 alone
//! would oversubscribe that host 7+7. The tiny synthetic engine
//! stays sequential.
//!
//! Weights selection: `MOSHI_WEIGHTS=q8` (default, unchanged: the
//! Q8 GGUF at `<MOSHI_MODEL_DIR>/model.q8.gguf`, CPU or CUDA) or
//! `MOSHI_WEIGHTS=q4k` (CUDA backend only: Q4_K shard directory at
//! `MOSHI_SHARD_DIR`, default `<MOSHI_MODEL_DIR>/shards`, fed to the
//! forward through `ShardByteSource`; shards are fetched from
//! `MOSHI_SHARD_BASE_URL` — or `MODEL_URL` treated as a shard base —
//! when set and not already present, each verified against the
//! shard manifest's per-shard SHA-256). Produce a shard directory
//! from the Q8 GGUF with `moshi-cli convert-q4k`.

pub mod style;
pub mod ws;

use moshi_core::detokenizer::{Detokenizer, StreamingDetokenizer};
use moshi_core::engine::TinyDuplexEngine;
use moshi_core::gguf::MmapGguf;
use moshi_core::kv::KvStorage;
use moshi_core::model::{GgufWeights, MoshiModel};
use moshi_core::sha256::Sha256;
use moshi_core::{DuplexEngine, MoshiConfig};
use moshi_mimi::{Mimi, MimiConfig, MimiDecoder, MimiEncoder};
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc::{self, Receiver, SyncSender};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

pub const FRAME_SAMPLES: usize = 1920;
pub const FRAME_MS: u64 = 80;

// ---------------------------------------------------------------- config
#[derive(Debug, Clone, PartialEq)]
pub enum Backend {
    Cpu,
    Cuda,
    Wgpu,
}

/// Which LM weight format to load (`MOSHI_WEIGHTS`). Default `Q8`
/// is the historical behavior; `Q4k` is CUDA-only (the CPU model
/// reads the GGUF directly and has no shard path).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WeightsKind {
    /// `model.q8.gguf` in the model dir (CPU or CUDA forward).
    Q8,
    /// Q4_K shard directory (`MOSHI_SHARD_DIR`), CUDA forward only.
    Q4k,
}

impl WeightsKind {
    pub fn parse(v: &str) -> Result<Self, String> {
        match v.trim().to_ascii_lowercase().as_str() {
            "q8" | "q8_0" => Ok(Self::Q8),
            "q4k" | "q4_k" => Ok(Self::Q4k),
            other => Err(format!("MOSHI_WEIGHTS={other}: want q8|q4k")),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Q8 => "q8",
            Self::Q4k => "q4k",
        }
    }
}

#[derive(Debug, Clone)]
pub struct Config {
    pub port: u16,
    pub model_dir: PathBuf,
    pub max_session_secs: u64,
    pub auth_token: String,
    pub backend: Backend,
    pub kv_window: Option<usize>,
    pub kv_storage: String, // f32|f16|q8 (parsed by core integration)
    pub seed: u64,
    pub weights: WeightsKind,
    /// Q4_K shard directory (only used when `weights == Q4k`).
    pub shard_dir: PathBuf,
    /// Verify each shard's SHA-256 against the shard manifest at
    /// load (`MOSHI_SHARD_VERIFY_SHA256`, default on). Downloads are
    /// always verified as they land; this covers pre-mounted shards
    /// and re-checks downloaded ones.
    pub shard_verify_sha256: bool,
    /// Overlap Mimi decode with the next frame's encode+step on a
    /// worker thread (`MOSHI_PIPELINE`, default on; real/CUDA
    /// engines only — tiny stays sequential either way).
    pub pipeline: bool,
    /// Hybrid GPU Mimi SEANet (`MOSHI_MIMI_GPU=1`, default off).
    /// Requires `MOSHI_BACKEND=cuda` and the `cuda` feature;
    /// transformer + RVQ remain CPU either way.
    pub mimi_gpu: bool,
    /// Style asset directory (`MOSHI_STYLE_DIR`): marker code cache
    /// and exemplar WAV/JSON bank (see [`style`]). `None` means
    /// live-encode silence/marker, text-only prefixes (labelled).
    pub style_dir: Option<PathBuf>,
    /// Operator assertion that served weights are LoRA-trained for
    /// style prefix conditioning (`MOSHI_EXPRESSIVE_WEIGHTS=1`).
    /// Only changes the honesty label in hello/ack events.
    pub expressive_weights: bool,
    /// Sampling overrides (`MOSHI_TEXT_TEMP`, `MOSHI_AUDIO_TEMP`,
    /// `MOSHI_TEXT_TOPK`, `MOSHI_AUDIO_TOPK`); `None` = upstream
    /// defaults (text 0.8/25, audio 0.8/250).
    pub text_temp: Option<f32>,
    pub audio_temp: Option<f32>,
    pub text_topk: Option<usize>,
    pub audio_topk: Option<usize>,
}

/// Apply `MOSHI_*_TEMP/TOPK` sampling overrides (CUDA engines).
#[cfg(feature = "cuda")]
fn apply_sampling_env(
    sampling: &mut moshi_backend_cuda::forward::FrameSampling,
    cfg: &Config,
) {
    if let Some(t) = cfg.text_temp { sampling.text.temperature = t; }
    if let Some(t) = cfg.audio_temp { sampling.depth.temperature = t; }
    if let Some(k) = cfg.text_topk { sampling.text.top_k = k; }
    if let Some(k) = cfg.audio_topk { sampling.depth.top_k = k; }
    log("sampling", &[
        ("text_temp", &sampling.text.temperature.to_string()),
        ("text_topk", &sampling.text.top_k.to_string()),
        ("audio_temp", &sampling.depth.temperature.to_string()),
        ("audio_topk", &sampling.depth.top_k.to_string()),
    ]);
}

impl Config {
    pub fn from_env() -> Result<Self, String> {
        let backend = match env_or("MOSHI_BACKEND", "cpu").to_ascii_lowercase().as_str() {
            "cpu" => Backend::Cpu,
            "cuda" => Backend::Cuda,
            "wgpu" => Backend::Wgpu,
            other => return Err(format!("MOSHI_BACKEND={other}: want cpu|cuda|wgpu")),
        };
        let model_dir = PathBuf::from(env_or("MOSHI_MODEL_DIR", "/models"));
        let shard_dir = std::env::var("MOSHI_SHARD_DIR")
            .ok()
            .filter(|v| !v.trim().is_empty())
            .map(PathBuf::from)
            .unwrap_or_else(|| model_dir.join("shards"));
        Ok(Self {
            port: env_or("MOSHI_PORT", "8998")
                .parse()
                .map_err(|_| "MOSHI_PORT not a number")?,
            model_dir,
            max_session_secs: env_or("MOSHI_MAX_SESSION_SECS", "1800")
                .parse()
                .map_err(|_| "MOSHI_MAX_SESSION_SECS not a number")?,
            auth_token: std::env::var("AUTH_TOKEN").unwrap_or_default(),
            backend,
            kv_window: std::env::var("MOSHI_KV_WINDOW")
                .ok()
                .and_then(|v| v.parse().ok()),
            // f32 measured fastest on L4 2026-12-15 (packed KV dequant loses).
            kv_storage: env_or("MOSHI_KV_STORAGE", "f32"),
            seed: env_or("MOSHI_SEED", "42").parse().unwrap_or(42),
            weights: WeightsKind::parse(&env_or("MOSHI_WEIGHTS", "q8"))?,
            shard_dir,
            shard_verify_sha256: !matches!(
                env_or("MOSHI_SHARD_VERIFY_SHA256", "1")
                    .trim()
                    .to_ascii_lowercase()
                    .as_str(),
                "0" | "false" | "no"
            ),
            mimi_gpu: moshi_backend_cuda::mimi::mimi_gpu_enabled(),
            pipeline: !matches!(
                env_or("MOSHI_PIPELINE", "1")
                    .trim()
                    .to_ascii_lowercase()
                    .as_str(),
                "0" | "false" | "no"
            ),
            style_dir: std::env::var("MOSHI_STYLE_DIR")
                .ok()
                .filter(|v| !v.trim().is_empty())
                .map(PathBuf::from),
            text_temp: std::env::var("MOSHI_TEXT_TEMP").ok().and_then(|v| v.parse().ok()),
            audio_temp: std::env::var("MOSHI_AUDIO_TEMP").ok().and_then(|v| v.parse().ok()),
            text_topk: std::env::var("MOSHI_TEXT_TOPK").ok().and_then(|v| v.parse().ok()),
            audio_topk: std::env::var("MOSHI_AUDIO_TOPK").ok().and_then(|v| v.parse().ok()),
            expressive_weights: matches!(
                env_or("MOSHI_EXPRESSIVE_WEIGHTS", "0")
                    .trim()
                    .to_ascii_lowercase()
                    .as_str(),
                "1" | "true" | "yes"
            ),
        })
    }
}

fn env_or(k: &str, d: &str) -> String {
    std::env::var(k).unwrap_or_else(|_| d.to_string())
}

// ---------------------------------------------------------------- drop policy
/// Input drop policy: drop a frame when compute has fallen more
/// than 3 frames behind the client's 80 ms pacing, rather than
/// growing latency unboundedly. On a drop the schedule RESYNCS to
/// now: the previous formulation compared elapsed session time
/// against `frames * FRAME_MS` with `frames` counting dropped
/// frames too, so once lag exceeded the threshold it could never
/// recover (both sides advance 80 ms/frame) and every subsequent
/// frame was dropped — measured on L4 2026-12-15: graph capture
/// on session frame 1 created >240 ms lag, frames 5..3500 all
/// dropped. Resync drops the stale frame(s) and re-anchors, so a
/// transient stall costs a frame, not the session.
pub struct DropPolicy {
    epoch: Instant,
    epoch_frame: u64,
}
impl DropPolicy {
    pub fn new(start: Instant) -> Self {
        Self {
            epoch: start,
            epoch_frame: 0,
        }
    }
    /// True if frame `frames` (0-based count of frames seen,
    /// dropped included) should be dropped at time `now`.
    pub fn should_drop(&mut self, frames: u64, now: Instant) -> bool {
        if frames <= 4 {
            return false;
        }
        let expected_ms = (frames - self.epoch_frame) * FRAME_MS;
        if now.duration_since(self.epoch).as_millis() as u64 > expected_ms + 3 * FRAME_MS {
            // Resync: next frame is expected one frame period
            // from now (client keeps pacing at FRAME_MS).
            self.epoch = now;
            self.epoch_frame = frames + 1;
            return true;
        }
        false
    }
}

// ---------------------------------------------------------------- metrics
/// Pipeline stage whose wall time is summed in [`Metrics`].
#[derive(Debug, Clone, Copy)]
pub enum Stage {
    Encode,
    Step,
    Decode,
}

#[derive(Default)]
pub struct Metrics {
    pub frames_in: AtomicU64,
    pub frames_out: AtomicU64,
    pub frames_dropped: AtomicU64, // input >2 frames behind, or decode queue full
    /// Subset of `frames_dropped`: aligned tokens dropped because
    /// the bounded decode queue was full (pipeline overload).
    pub decode_dropped: AtomicU64,
    pub sessions_total: AtomicU64,
    pub sessions_rejected_busy: AtomicU64,
    pub sessions_rejected_drain: AtomicU64,
    /// Sessions that requested a style (prefix prefilled + pinned).
    pub style_sessions: AtomicU64,
    /// Successful mid-session style switches (seam+prefix+repin).
    pub style_switches: AtomicU64,
    /// Style parse/prefill/switch errors reported to the client.
    pub style_errors: AtomicU64,
    /// Server-initiated WS pings (1/s during a session; keeps
    /// proxy downstream buffers flushing, see run_session).
    pub pings_sent: AtomicU64,
    /// Buckets: <=10,25,40,60,80,120,200,500,>500 ms. Per output
    /// frame end-to-end latency: input frame arrival -> audio
    /// frame written (sequential path: same span, since compute
    /// and write happen inline).
    pub frame_ms_buckets: [AtomicU64; 9],
    pub frame_ms_sum: AtomicU64,
    /// Per-stage wall-time sums (microseconds; rendered as ms)
    /// and counts: [encode, step, decode]. Decode counts only
    /// real token decodes, not pad-silence frames.
    pub stage_us_sum: [AtomicU64; 3],
    pub stage_count: [AtomicU64; 3],
    /// Last 2000 per-frame e2e latencies (ms, arrival order) for
    /// exact tail percentiles; render() reports last-500 (the
    /// full-ring window of a 3500-frame sustained run) and
    /// last-2000 p50/p95/max.
    pub frame_ms_samples: Mutex<std::collections::VecDeque<u64>>,
}
impl Metrics {
    pub fn record_frame_ms(&self, ms: u64) {
        let edges = [10u64, 25, 40, 60, 80, 120, 200, 500];
        let idx = edges.iter().position(|&e| ms <= e).unwrap_or(8);
        self.frame_ms_buckets[idx].fetch_add(1, Ordering::Relaxed);
        self.frame_ms_sum.fetch_add(ms, Ordering::Relaxed);
        if let Ok(mut q) = self.frame_ms_samples.lock() {
            if q.len() >= 2000 {
                q.pop_front();
            }
            q.push_back(ms);
        }
    }
    pub fn record_stage(&self, stage: Stage, dur: Duration) {
        let idx = match stage {
            Stage::Encode => 0,
            Stage::Step => 1,
            Stage::Decode => 2,
        };
        self.stage_us_sum[idx].fetch_add(dur.as_micros() as u64, Ordering::Relaxed);
        self.stage_count[idx].fetch_add(1, Ordering::Relaxed);
    }
    pub fn render(&self) -> String {
        let mut s = String::new();
        let g = |a: &AtomicU64| a.load(Ordering::Relaxed);
        s += &format!("moshi_frames_in_total {}\n", g(&self.frames_in));
        s += &format!("moshi_frames_out_total {}\n", g(&self.frames_out));
        s += &format!("moshi_frames_dropped_total {}\n", g(&self.frames_dropped));
        s += &format!("moshi_sessions_total {}\n", g(&self.sessions_total));
        s += &format!(
            "moshi_sessions_rejected_busy_total {}\n",
            g(&self.sessions_rejected_busy)
        );
        s += &format!(
            "moshi_sessions_rejected_drain_total {}\n",
            g(&self.sessions_rejected_drain)
        );
        let labels = ["10", "25", "40", "60", "80", "120", "200", "500", "+Inf"];
        let mut cum = 0u64;
        for (i, l) in labels.iter().enumerate() {
            cum += g(&self.frame_ms_buckets[i]);
            s += &format!("moshi_frame_ms_bucket{{le=\"{l}\"}} {cum}\n");
        }
        s += &format!("moshi_frame_ms_sum {}\n", g(&self.frame_ms_sum));
        s += &format!("moshi_frame_ms_count {}\n", cum);
        s += &format!("moshi_decode_dropped_total {}\n", g(&self.decode_dropped));
        s += &format!("moshi_style_sessions_total {}\n", g(&self.style_sessions));
        s += &format!("moshi_style_switches_total {}\n", g(&self.style_switches));
        s += &format!("moshi_style_errors_total {}\n", g(&self.style_errors));
        s += &format!("moshi_pings_sent_total {}\n", g(&self.pings_sent));
        if let Ok(q) = self.frame_ms_samples.lock() {
            for window in [500usize, 2000] {
                let start = q.len().saturating_sub(window);
                let mut v: Vec<u64> = q.iter().skip(start).copied().collect();
                if v.is_empty() {
                    continue;
                }
                v.sort_unstable();
                let pct = |p: usize| {
                    v[((v.len() * p).div_ceil(100))
                        .saturating_sub(1)
                        .min(v.len() - 1)]
                };
                s += &format!(
                    "moshi_frame_ms_last{window}_count {}\nmoshi_frame_ms_last{window}_p50 {}\nmoshi_frame_ms_last{window}_p95 {}\nmoshi_frame_ms_last{window}_max {}\n",
                    v.len(),
                    pct(50),
                    pct(95),
                    v[v.len() - 1]
                );
            }
        }
        for (i, stage) in ["encode", "step", "decode"].iter().enumerate() {
            s += &format!(
                "moshi_stage_ms_sum{{stage=\"{stage}\"}} {:.3}\n",
                g(&self.stage_us_sum[i]) as f64 / 1000.0
            );
            s += &format!(
                "moshi_stage_count{{stage=\"{stage}\"}} {}\n",
                g(&self.stage_count[i])
            );
        }
        s
    }
}

// ---------------------------------------------------------------- weights
/// One downloadable weight file. Env: `<PREFIX>_URL`, `<PREFIX>_SHA256`
/// (optional but strongly recommended), stored as `<model_dir>/<file>`.
pub struct WeightSpec {
    pub env_prefix: &'static str,
    pub file: &'static str,
    /// Pinned hash when known from the repo's own manifests.
    pub pinned_sha256: Option<&'static str>,
}
pub const WEIGHTS: &[WeightSpec] = &[
    WeightSpec {
        env_prefix: "MODEL",
        file: "model.q8.gguf",
        // kyutai/moshika-candle-q8 GGUF, pinned in web-app/moshi-shards.json.
        pinned_sha256: Some("4ff7a871cf427da6e1dca0298c9347ac00860d527b7a60319f62ee6d05810106"),
    },
    WeightSpec {
        env_prefix: "MIMI",
        file: "mimi.safetensors",
        pinned_sha256: None,
    },
    WeightSpec {
        env_prefix: "TOKENIZER",
        file: "tokenizer.model",
        pinned_sha256: None,
    },
];

pub fn sha256_file(path: &Path) -> std::io::Result<String> {
    let mut f = std::fs::File::open(path)?;
    let mut h = Sha256::new();
    let mut buf = [0u8; 1 << 20];
    loop {
        let n = f.read(&mut buf)?;
        if n == 0 {
            break;
        }
        h.update(&buf[..n]);
    }
    Ok(h.finalize_hex())
}

/// Fetch `url` to `tmp` via curl (https/file) or
/// `gcloud storage cp` (gs://). Caller verifies + renames.
fn download_to(url: &str, tmp: &Path, label: &str) -> Result<(), String> {
    let status = if url.starts_with("gs://") {
        std::process::Command::new("gcloud")
            .args(["storage", "cp", url, &tmp.to_string_lossy()])
            .status()
    } else {
        std::process::Command::new("curl")
            .args(["-fSL", "--retry", "3", "-o", &tmp.to_string_lossy(), url])
            .status()
    }
    .map_err(|e| format!("download {label} spawn: {e}"))?;
    if !status.success() {
        let _ = std::fs::remove_file(tmp);
        return Err(format!("download {label} failed ({status}) from {url}"));
    }
    Ok(())
}

/// Ensure weights present: cache hit (hash match) skips download;
/// otherwise fetch to a temp file, verify SHA-256, atomic rename.
/// Returns present files. This is the Q8 set (GGUF + Mimi +
/// tokenizer); [`ensure_weights_for`] is the config-aware entry.
pub fn ensure_weights(dir: &Path) -> Result<Vec<PathBuf>, String> {
    ensure_weight_files(dir, true)
}

/// Config-aware weight fetch: Q8 mode is exactly
/// [`ensure_weights`]; Q4_K mode skips the GGUF (Mimi + tokenizer
/// still fetched) and ensures the shard directory instead
/// ([`ensure_shards`]).
pub fn ensure_weights_for(cfg: &Config) -> Result<Vec<PathBuf>, String> {
    match cfg.weights {
        WeightsKind::Q8 => ensure_weights(&cfg.model_dir),
        WeightsKind::Q4k => {
            let mut present = ensure_weight_files(&cfg.model_dir, false)?;
            if ensure_shards(cfg)? {
                present.push(cfg.shard_dir.join(moshi_core::shard::MANIFEST_FILE));
            }
            Ok(present)
        }
    }
}

fn ensure_weight_files(dir: &Path, include_model: bool) -> Result<Vec<PathBuf>, String> {
    std::fs::create_dir_all(dir).map_err(|e| format!("model dir: {e}"))?;
    let mut present = Vec::new();
    for spec in WEIGHTS {
        if !include_model && spec.env_prefix == "MODEL" {
            continue;
        }
        let dest = dir.join(spec.file);
        let want = std::env::var(format!("{}_SHA256", spec.env_prefix))
            .ok()
            .filter(|s| !s.is_empty())
            .or_else(|| spec.pinned_sha256.map(str::to_string));
        if dest.exists() {
            match &want {
                Some(w) => match sha256_file(&dest) {
                    Ok(got) if &got == w => {
                        log("weights_cache_hit", &[("file", spec.file)]);
                        present.push(dest);
                        continue;
                    }
                    Ok(got) => log(
                        "weights_hash_mismatch_redownload",
                        &[("file", spec.file), ("got", &got)],
                    ),
                    Err(e) => return Err(format!("hash {}: {e}", dest.display())),
                },
                None => {
                    present.push(dest);
                    continue;
                }
            }
        }
        let url = std::env::var(format!("{}_URL", spec.env_prefix)).unwrap_or_default();
        if url.is_empty() {
            log("weights_absent_no_url", &[("file", spec.file)]);
            continue;
        }
        let tmp = dir.join(format!(".{}.part", spec.file));
        download_to(&url, &tmp, spec.file)?;
        if let Some(w) = &want {
            let got = sha256_file(&tmp).map_err(|e| e.to_string())?;
            if &got != w {
                let _ = std::fs::remove_file(&tmp);
                return Err(format!("{} sha256 {got} != pinned {w}", spec.file));
            }
        } else {
            log("weights_downloaded_unverified", &[("file", spec.file)]);
        }
        std::fs::rename(&tmp, &dest).map_err(|e| e.to_string())?;
        log("weights_downloaded", &[("file", spec.file)]);
        present.push(dest);
    }
    Ok(present)
}

/// Normalize a shard base URL: a directory base
/// (`https://host/moshi/moshika-q4k/`) or the manifest URL itself
/// (`.../manifest.json`) both become the directory base with no
/// trailing slash, so `format!("{base}/{file}")` joins cleanly.
pub fn normalize_shard_base(url: &str) -> String {
    let url = url.trim().trim_end_matches('/');
    url.strip_suffix("/manifest.json")
        .unwrap_or(url)
        .trim_end_matches('/')
        .to_string()
}

/// Where Q4_K shards are fetched from when not already in
/// `MOSHI_SHARD_DIR`: `MOSHI_SHARD_BASE_URL`, falling back to
/// `MODEL_URL` reinterpreted as a shard base (directory or
/// `.../manifest.json` URL) in Q4_K mode. `None` = shards must be
/// pre-mounted / converted in place.
fn shard_base_url() -> Option<String> {
    for key in ["MOSHI_SHARD_BASE_URL", "MODEL_URL"] {
        if let Ok(v) = std::env::var(key) {
            if !v.trim().is_empty() {
                return Some(normalize_shard_base(&v));
            }
        }
    }
    None
}

/// Ensure the Q4_K shard directory is complete: `manifest.json`
/// parses and every shard it names is present at the manifest size.
/// Missing/bad shards are downloaded from [`shard_base_url`] when
/// set (each verified against the manifest's per-shard SHA-256
/// before the atomic rename; the manifest itself is downloaded
/// first when absent). Returns whether a complete set is present;
/// `false` with no base URL is not an error here — `Engine::load`
/// decides between tiny-synthetic and `MOSHI_REQUIRE_REAL` failure.
/// Full SHA-256 verification of pre-existing shards happens at load
/// (`MOSHI_SHARD_VERIFY_SHA256`, default on), not here, so the set
/// is hashed once per start.
pub fn ensure_shards(cfg: &Config) -> Result<bool, String> {
    use moshi_core::shard::{ShardManifest, MANIFEST_FILE};
    let dir = &cfg.shard_dir;
    std::fs::create_dir_all(dir).map_err(|e| format!("shard dir {}: {e}", dir.display()))?;
    let manifest_path = dir.join(MANIFEST_FILE);
    let base = shard_base_url();

    let read_manifest = |path: &Path| -> Result<Option<ShardManifest>, String> {
        if !path.exists() {
            return Ok(None);
        }
        let text = std::fs::read_to_string(path)
            .map_err(|e| format!("shard manifest {}: {e}", path.display()))?;
        serde_json::from_str(&text)
            .map(Some)
            .map_err(|e| format!("shard manifest {}: invalid JSON: {e}", path.display()))
    };

    let mut manifest = read_manifest(&manifest_path)?;
    if manifest.is_none() {
        let Some(base) = &base else {
            log(
                "shards_absent_no_url",
                &[("dir", &dir.display().to_string())],
            );
            return Ok(false);
        };
        let tmp = dir.join(format!(".{MANIFEST_FILE}.part"));
        download_to(&format!("{base}/{MANIFEST_FILE}"), &tmp, MANIFEST_FILE)?;
        // Parse before renaming: never install a manifest we cannot
        // read (an HTML error page from a wrong base URL, say).
        let parsed = read_manifest(&tmp)?;
        std::fs::rename(&tmp, &manifest_path).map_err(|e| e.to_string())?;
        log("shard_manifest_downloaded", &[("base", base)]);
        manifest = parsed;
    }
    let manifest = manifest.expect("manifest present or downloaded");

    // A manifest must not point outside the shard directory.
    for shard in &manifest.plan.shards {
        if Path::new(&shard.file)
            .file_name()
            .map(|n| n != shard.file.as_str())
            .unwrap_or(true)
        {
            return Err(format!(
                "shard manifest {}: file {:?} is not a plain basename",
                manifest_path.display(),
                shard.file
            ));
        }
    }
    let bad: Vec<usize> = manifest
        .plan
        .shards
        .iter()
        .enumerate()
        .filter(|(_, shard)| {
            std::fs::metadata(dir.join(&shard.file))
                .map(|m| m.len() != shard.bytes)
                .unwrap_or(true)
        })
        .map(|(i, _)| i)
        .collect();
    if bad.is_empty() {
        log(
            "shards_cache_hit",
            &[
                ("dir", &dir.display().to_string()),
                ("shards", &manifest.plan.shards.len().to_string()),
                ("bytes", &manifest.plan.total_bytes.to_string()),
            ],
        );
        return Ok(true);
    }
    let Some(base) = &base else {
        log(
            "shards_incomplete_no_url",
            &[
                ("dir", &dir.display().to_string()),
                ("missing_or_bad", &bad.len().to_string()),
            ],
        );
        return Ok(false);
    };
    for i in bad {
        let shard = &manifest.plan.shards[i];
        let tmp = dir.join(format!(".{}.part", shard.file));
        download_to(&format!("{base}/{}", shard.file), &tmp, &shard.file)?;
        let len = std::fs::metadata(&tmp).map(|m| m.len()).unwrap_or(0);
        if len != shard.bytes {
            let _ = std::fs::remove_file(&tmp);
            return Err(format!(
                "shard {}: downloaded {len} bytes, manifest says {}",
                shard.file, shard.bytes
            ));
        }
        match &shard.sha256 {
            Some(want) => {
                let got = sha256_file(&tmp).map_err(|e| e.to_string())?;
                if !got.eq_ignore_ascii_case(want) {
                    let _ = std::fs::remove_file(&tmp);
                    return Err(format!(
                        "shard {}: sha256 {got} != manifest {want}",
                        shard.file
                    ));
                }
            }
            None => log("shard_downloaded_unverified", &[("file", &shard.file)]),
        }
        std::fs::rename(&tmp, dir.join(&shard.file)).map_err(|e| e.to_string())?;
        log("shard_downloaded", &[("file", &shard.file)]);
    }
    Ok(true)
}

// ---------------------------------------------------------------- engine

// ---------------------------------------------------------------- codec
/// Mimi encode half: CPU, or hybrid GPU SEANet + CPU tail
/// (`MOSHI_MIMI_GPU=1`). Same tokens contract either way; GPU
/// errors surface as `Err` (state unspecified until reset).
pub enum CodecEncoder {
    Cpu(Box<MimiEncoder>),
    #[cfg(feature = "cuda")]
    Gpu(Box<moshi_backend_cuda::mimi::GpuMimiEncoder>),
}

impl CodecEncoder {
    fn encode_frame(&mut self, pcm: &[f32]) -> Result<Vec<u32>, String> {
        match self {
            CodecEncoder::Cpu(enc) => Ok(enc.encode_frame(pcm)),
            #[cfg(feature = "cuda")]
            CodecEncoder::Gpu(enc) => enc
                .encode_frame(pcm)
                .map_err(|e| format!("mimi gpu encode: {e}")),
        }
    }

    fn reset(&mut self) {
        match self {
            CodecEncoder::Cpu(enc) => enc.reset(),
            #[cfg(feature = "cuda")]
            CodecEncoder::Gpu(enc) => {
                if let Err(e) = enc.reset() {
                    log("mimi_gpu_reset_error", &[("error", &e.to_string())]);
                }
            }
        }
    }
}

/// Mimi decode half; see [`CodecEncoder`]. `Send` in both variants
/// so the pipeline decode worker can own it.
pub enum CodecDecoder {
    Cpu(Box<MimiDecoder>),
    #[cfg(feature = "cuda")]
    Gpu(Box<moshi_backend_cuda::mimi::GpuMimiDecoder>),
}

impl CodecDecoder {
    fn decode_frame(&mut self, tokens: &[u32]) -> Result<Vec<f32>, String> {
        match self {
            CodecDecoder::Cpu(dec) => Ok(dec.decode_frame(tokens)),
            #[cfg(feature = "cuda")]
            CodecDecoder::Gpu(dec) => dec
                .decode_frame(tokens)
                .map_err(|e| format!("mimi gpu decode: {e}")),
        }
    }

    fn reset(&mut self) {
        match self {
            CodecDecoder::Cpu(dec) => dec.reset(),
            #[cfg(feature = "cuda")]
            CodecDecoder::Gpu(dec) => {
                if let Err(e) = dec.reset() {
                    log("mimi_gpu_reset_error", &[("error", &e.to_string())]);
                }
            }
        }
    }
}

/// Split Mimi into codec halves, GPU SEANet when configured.
/// Fails loudly (never silently CPU) when `MOSHI_MIMI_GPU=1` but
/// the backend/feature cannot honor it.
fn make_codec(mimi: Mimi, cfg: &Config) -> Result<(CodecEncoder, CodecDecoder), String> {
    let (enc, dec) = mimi.split();
    if !cfg.mimi_gpu {
        return Ok((
            CodecEncoder::Cpu(Box::new(enc)),
            CodecDecoder::Cpu(Box::new(dec)),
        ));
    }
    if cfg.backend != Backend::Cuda {
        return Err("MOSHI_MIMI_GPU=1 requires MOSHI_BACKEND=cuda".into());
    }
    #[cfg(not(feature = "cuda"))]
    return Err("MOSHI_MIMI_GPU=1 but binary built without --features cuda".into());
    #[cfg(feature = "cuda")]
    {
        use moshi_backend_cuda::mimi::{GpuMimiDecoder, GpuMimiEncoder};
        let enc = GpuMimiEncoder::new(0, enc).map_err(|e| format!("mimi gpu encoder: {e}"))?;
        let dec = GpuMimiDecoder::new(0, dec).map_err(|e| format!("mimi gpu decoder: {e}"))?;
        log(
            "mimi_gpu",
            &[
                ("enc_launches", &enc.plan().launch_count().to_string()),
                ("dec_launches", &dec.plan().launch_count().to_string()),
                ("enc_macs", &enc.plan().macs.to_string()),
                ("dec_macs", &dec.plan().macs.to_string()),
                (
                    "resident_bytes",
                    &(enc.plan().resident_bytes() + dec.plan().resident_bytes()).to_string(),
                ),
            ],
        );
        Ok((
            CodecEncoder::Gpu(Box::new(enc)),
            CodecDecoder::Gpu(Box::new(dec)),
        ))
    }
}

/// Session engine: real weights (GGUF temporal/depformer + Mimi +
/// detokenizer) or tiny synthetic (labelled, not speech).
#[allow(clippy::large_enum_variant)] // one engine per process; boxing buys nothing
pub enum Engine {
    Real {
        model: MoshiModel<GgufWeights<MmapGguf>>,
        enc: CodecEncoder,
        /// `None` only while a session's decode worker owns it
        /// (or if that worker was lost — then sessions error
        /// loudly rather than serving without a decoder).
        dec: Option<CodecDecoder>,
        detok: Option<Detokenizer>,
        detok_pending: Vec<u8>,
    },
    Tiny {
        inner: TinyDuplexEngine,
    },
    #[cfg(feature = "cuda")]
    Cuda {
        fwd: moshi_backend_cuda::forward::CudaForward,
        enc: CodecEncoder,
        /// See `Real::dec`.
        dec: Option<CodecDecoder>,
        detok: Option<Detokenizer>,
        detok_pending: Vec<u8>,
        /// `real-weights-cuda` (Q8 GGUF) or `real-weights-cuda-q4k`
        /// (Q4_K shards), reported in the session hello.
        kind: &'static str,
    },
}

pub struct FrameResult {
    pub pcm: Vec<f32>,
    pub text_token: Option<u32>,
    pub text: String,
    pub audio_tokens: Vec<u32>,
}

impl Engine {
    pub fn kind(&self) -> &'static str {
        match self {
            Engine::Real { .. } => "real-weights-cpu",
            Engine::Tiny { .. } => "tiny-synthetic-not-speech",
            #[cfg(feature = "cuda")]
            Engine::Cuda { kind, .. } => kind,
        }
    }
    fn load_detok(cfg: &Config) -> Result<Option<Detokenizer>, String> {
        let tok = cfg.model_dir.join("tokenizer.model");
        if tok.exists() {
            let bytes = std::fs::read(&tok).map_err(|e| e.to_string())?;
            Ok(Some(
                Detokenizer::from_model_bytes(&bytes).map_err(|e| format!("tokenizer: {e}"))?,
            ))
        } else {
            Ok(None)
        }
    }

    /// Load real weights if present, else tiny. Q8 mode needs
    /// GGUF+Mimi in the model dir; Q4_K mode needs a shard
    /// directory (`MOSHI_SHARD_DIR`) + Mimi and the CUDA backend.
    /// `MOSHI_REQUIRE_REAL=1` makes absence a hard error (GKE pods
    /// must never silently serve synthetic audio). A present but
    /// incomplete/corrupt shard set is always a hard error, never
    /// a silent tiny fallback.
    pub fn load(cfg: &Config) -> Result<Self, String> {
        if cfg.mimi_gpu && cfg.backend != Backend::Cuda {
            return Err("MOSHI_MIMI_GPU=1 requires MOSHI_BACKEND=cuda".into());
        }
        #[cfg(not(feature = "cuda"))]
        if cfg.mimi_gpu {
            return Err("MOSHI_MIMI_GPU=1 but binary built without --features cuda".into());
        }
        let mimi_path = cfg.model_dir.join("mimi.safetensors");
        if cfg.weights == WeightsKind::Q4k {
            if cfg.backend != Backend::Cuda {
                return Err(
                    "MOSHI_WEIGHTS=q4k requires MOSHI_BACKEND=cuda (the CPU                      model reads the Q8 GGUF directly; Q4_K shards feed                      the CUDA forward via ShardByteSource)"
                        .into(),
                );
            }
            #[cfg(not(feature = "cuda"))]
            return Err("MOSHI_WEIGHTS=q4k but binary built without --features cuda".into());
            #[cfg(feature = "cuda")]
            {
                use moshi_backend_cuda::forward::{
                    parse_kv_storage, CudaForward, CudaForwardConfig, FrameSampling, QuantKind,
                };
                use moshi_backend_cuda::{ShardByteSource, ShardSourceOptions};
                let manifest = cfg.shard_dir.join(moshi_core::shard::MANIFEST_FILE);
                if manifest.exists() && mimi_path.exists() {
                    let mut source = ShardByteSource::open_with_options(
                        &cfg.shard_dir,
                        ShardSourceOptions {
                            verify_sha256: cfg.shard_verify_sha256,
                        },
                    )
                    .map_err(|e| format!("q4k shards: {e}"))?;
                    log(
                        "weights_q4k",
                        &[
                            ("dir", &cfg.shard_dir.display().to_string()),
                            ("tensors", &source.tensor_count().to_string()),
                            ("bytes", &source.total_bytes().to_string()),
                            ("sha256_verified", &cfg.shard_verify_sha256.to_string()),
                        ],
                    );
                    let mut sampling = FrameSampling::upstream();
                    sampling.seed = cfg.seed as u32;
                    apply_sampling_env(&mut sampling, cfg);
                    // [kv-storage] MOSHI_KV_STORAGE applies to CUDA too
                    // (env default f16; f32 = historical). KV_WINDOW is
                    // CPU-only: CUDA ring fixed at context+1.
                    let kv_storage = parse_kv_storage(&cfg.kv_storage)
                        .map_err(|e| format!("MOSHI_KV_STORAGE: {e}"))?;
                    let fwd = CudaForward::new(
                        0,
                        CudaForwardConfig::stock(QuantKind::Q4_K).with_kv_storage(kv_storage),
                        sampling,
                        &mut source,
                    )
                    .map_err(|e| format!("cuda forward (q4k): {e}"))?;
                    log(
                        "kv_config",
                        &[
                            ("backend", "cuda-q4k"),
                            ("storage", &format!("{kv_storage:?}").to_lowercase()),
                            ("storage_bytes", &fwd.plan().kv_bytes().to_string()),
                        ],
                    );
                    let mimi = Mimi::load_safetensors(MimiConfig::v0_1(8), &mimi_path)
                        .map_err(|e| format!("mimi: {e}"))?;
                    let (enc, dec) = make_codec(mimi, cfg)?;
                    return Ok(Engine::Cuda {
                        fwd,
                        enc,
                        dec: Some(dec),
                        detok: Self::load_detok(cfg)?,
                        detok_pending: Vec::new(),
                        kind: "real-weights-cuda-q4k",
                    });
                } else if std::env::var("MOSHI_REQUIRE_REAL").as_deref() == Ok("1") {
                    return Err(format!(
                        "MOSHI_REQUIRE_REAL=1 but Q4_K weights missing (need {} + {})",
                        manifest.display(),
                        mimi_path.display()
                    ));
                } else {
                    log(
                        "engine_tiny_synthetic",
                        &[("reason", "q4k shards or mimi absent")],
                    );
                    return Ok(Engine::Tiny {
                        inner: TinyDuplexEngine::tiny(),
                    });
                }
            }
        }
        let gguf = cfg.model_dir.join("model.q8.gguf");
        if gguf.exists() && mimi_path.exists() {
            #[cfg(feature = "cuda")]
            if cfg.backend == Backend::Cuda {
                use moshi_backend_cuda::forward::{
                    parse_kv_storage, CudaForward, CudaForwardConfig, FrameSampling,
                    GgufByteSource, QuantKind,
                };
                let file = MmapGguf::open(&gguf).map_err(|e| format!("gguf: {e}"))?;
                let mut sampling = FrameSampling::upstream();
                sampling.seed = cfg.seed as u32;
                apply_sampling_env(&mut sampling, cfg);
                let mut source = GgufByteSource::new(&file);
                let kv_storage = parse_kv_storage(&cfg.kv_storage)
                    .map_err(|e| format!("MOSHI_KV_STORAGE: {e}"))?;
                let fwd = CudaForward::new(
                    0,
                    CudaForwardConfig::stock(QuantKind::Q8_0).with_kv_storage(kv_storage),
                    sampling,
                    &mut source,
                )
                .map_err(|e| format!("cuda forward: {e}"))?;
                log(
                    "kv_config",
                    &[
                        ("backend", "cuda"),
                        ("storage", &format!("{kv_storage:?}").to_lowercase()),
                        ("storage_bytes", &fwd.plan().kv_bytes().to_string()),
                    ],
                );
                let mimi = Mimi::load_safetensors(MimiConfig::v0_1(8), &mimi_path)
                    .map_err(|e| format!("mimi: {e}"))?;
                let (enc, dec) = make_codec(mimi, cfg)?;
                return Ok(Engine::Cuda {
                    fwd,
                    enc,
                    dec: Some(dec),
                    detok: Self::load_detok(cfg)?,
                    detok_pending: Vec::new(),
                    kind: "real-weights-cuda",
                });
            }
            let file = MmapGguf::open(&gguf).map_err(|e| format!("gguf: {e}"))?;
            let storage = match cfg.kv_storage.to_ascii_lowercase().as_str() {
                "f32" => KvStorage::F32,
                "f16" => KvStorage::F16,
                "q8" => KvStorage::Q8,
                other => return Err(format!("MOSHI_KV_STORAGE={other}: want f32|f16|q8")),
            };
            let model = MoshiModel::with_kv_options(
                MoshiConfig::moshika(),
                GgufWeights::new(file),
                cfg.seed,
                cfg.kv_window,
                storage,
            );
            log(
                "kv_config",
                &[
                    ("window", &model.kv_window().to_string()),
                    ("storage_bytes", &model.kv_storage_bytes().to_string()),
                ],
            );
            let mimi = Mimi::load_safetensors(MimiConfig::v0_1(8), &mimi_path)
                .map_err(|e| format!("mimi: {e}"))?;
            let (enc, dec) = make_codec(mimi, cfg)?;
            Ok(Engine::Real {
                model,
                enc,
                dec: Some(dec),
                detok: Self::load_detok(cfg)?,
                detok_pending: Vec::new(),
            })
        } else if std::env::var("MOSHI_REQUIRE_REAL").as_deref() == Ok("1") {
            Err(format!(
                "MOSHI_REQUIRE_REAL=1 but weights missing in {} (need model.q8.gguf + mimi.safetensors)",
                cfg.model_dir.display()
            ))
        } else {
            log("engine_tiny_synthetic", &[("reason", "weights absent")]);
            Ok(Engine::Tiny {
                inner: TinyDuplexEngine::tiny(),
            })
        }
    }

    pub fn reset(&mut self, seed: u64) {
        match self {
            Engine::Real {
                model,
                enc,
                dec,
                detok_pending,
                ..
            } => {
                model.reset(seed);
                enc.reset();
                if let Some(dec) = dec {
                    dec.reset();
                }
                detok_pending.clear();
            }
            Engine::Tiny { inner } => inner.reset(),
            #[cfg(feature = "cuda")]
            Engine::Cuda {
                fwd,
                enc,
                dec,
                detok_pending,
                ..
            } => {
                if let Err(e) = fwd.reset() {
                    log("cuda_reset_error", &[("error", &e.to_string())]);
                }
                enc.reset();
                if let Some(dec) = dec {
                    dec.reset();
                }
                detok_pending.clear();
            }
        }
    }

    /// Real/CUDA engines can pipeline (split Mimi halves); the
    /// tiny synthetic engine is sequential-only.
    pub fn pipeline_capable(&self) -> bool {
        !matches!(self, Engine::Tiny { .. })
    }

    /// Hand the Mimi decoder to a session decode worker. Must be
    /// returned via [`Engine::return_decoder`] when the worker
    /// joins; `None` for tiny or if already taken/lost.
    pub fn take_decoder(&mut self) -> Option<CodecDecoder> {
        match self {
            Engine::Real { dec, .. } => dec.take(),
            Engine::Tiny { .. } => None,
            #[cfg(feature = "cuda")]
            Engine::Cuda { dec, .. } => dec.take(),
        }
    }

    pub fn return_decoder(&mut self, decoder: CodecDecoder) {
        match self {
            Engine::Real { dec, .. } => *dec = Some(decoder),
            Engine::Tiny { .. } => {}
            #[cfg(feature = "cuda")]
            Engine::Cuda { dec, .. } => *dec = Some(decoder),
        }
    }

    /// Stage 1: Mimi-encode one input frame to user tokens.
    pub fn encode(&mut self, pcm: &[f32]) -> Result<Vec<u32>, String> {
        match self {
            Engine::Real { enc, .. } => enc.encode_frame(pcm),
            Engine::Tiny { .. } => Err("tiny engine has no split stages".into()),
            #[cfg(feature = "cuda")]
            Engine::Cuda { enc, .. } => enc.encode_frame(pcm),
        }
    }

    /// Stage 2: transformer step. Delay alignment (acoustic_delay
    /// = 2) is handled inside `model.step`/`fwd.step` exactly as
    /// before: `aligned` is `None` while the delay line fills.
    pub fn step(&mut self, user_tokens: &[u32]) -> Result<StepResult, String> {
        match self {
            Engine::Real {
                model,
                detok,
                detok_pending,
                ..
            } => {
                let step = model.step(user_tokens).map_err(|e| e.to_string())?;
                let (text_token, text) = detokenize(detok, detok_pending, step.text_token);
                Ok(StepResult {
                    text_token,
                    text,
                    aligned: step.aligned_audio_tokens,
                })
            }
            Engine::Tiny { .. } => Err("tiny engine has no split stages".into()),
            #[cfg(feature = "cuda")]
            Engine::Cuda {
                fwd,
                detok,
                detok_pending,
                ..
            } => {
                let (out, aligned) = fwd.step(user_tokens, false).map_err(|e| e.to_string())?;
                let (text_token, text) = detokenize(detok, detok_pending, out.text_token);
                Ok(StepResult {
                    text_token,
                    text,
                    aligned,
                })
            }
        }
    }

    /// Stage 3 (sequential path): Mimi-decode aligned tokens.
    /// `None` (delay line filling) is pad silence and must NOT
    /// advance decoder state — preserved from the original loop.
    pub fn decode(&mut self, aligned: Option<&[u32]>) -> Result<Vec<f32>, String> {
        let Some(tokens) = aligned else {
            return Ok(vec![0.0; FRAME_SAMPLES]);
        };
        let dec = match self {
            Engine::Real { dec, .. } => dec.as_mut(),
            Engine::Tiny { .. } => return Err("tiny engine has no split stages".into()),
            #[cfg(feature = "cuda")]
            Engine::Cuda { dec, .. } => dec.as_mut(),
        };
        match dec {
            Some(d) => d.decode_frame(tokens),
            None => Err("mimi decoder missing (decode worker lost?)".to_string()),
        }
    }

    /// Sequential whole frame (warmup, tiny engine, pipeline-off
    /// fallback semantics). Real/CUDA go through the same stages
    /// the pipeline uses, in order, on this thread.
    pub fn push_frame(&mut self, pcm: &[f32]) -> Result<FrameResult, String> {
        if let Engine::Tiny { inner } = self {
            let out = inner.push_frame(pcm);
            return Ok(FrameResult {
                pcm: out.pcm,
                text_token: out.text_token,
                text: String::new(),
                audio_tokens: out.audio_tokens,
            });
        }
        let user_tokens = self.encode(pcm)?;
        let step = self.step(&user_tokens)?;
        let audio_tokens = step.aligned.clone().unwrap_or_else(|| vec![2048; 8]);
        let pcm_out = self.decode(step.aligned.as_deref())?;
        Ok(FrameResult {
            pcm: pcm_out,
            text_token: step.text_token,
            text: step.text,
            audio_tokens,
        })
    }
}

/// Process-wide cache of Mimi-encoded prefix codes (silence, marker,
/// exemplars by id): assets are immutable per deployment, and live
/// encoding 64+ frames per session would add seconds to connect.
pub type StyleCodeCache = Mutex<std::collections::HashMap<String, Vec<[u32; 8]>>>;

/// Outcome of a style prefill/switch, reported in hello/ack events.
#[derive(Debug, Clone)]
pub struct StyleReport {
    /// Prefix frames forced (excluding switch seam frames).
    pub prefix_frames: usize,
    /// Pinned slots after the operation (0 = unpinned legacy switch).
    pub pinned_frames: usize,
    pub descriptor_tokens: usize,
    /// "wav" | "json" | "missing-text-only" | "synthetic-tiny".
    pub exemplar_source: &'static str,
    /// Exemplar asset id actually used (fallback may differ).
    pub exemplar_id: Option<String>,
    /// "exact" | "seam-padded" | "exemplar-truncated".
    pub fit: &'static str,
    /// Temporal position after the operation.
    pub position: usize,
}

fn encode_pcm_frames(
    enc: &mut CodecEncoder,
    pcm: &[f32],
    frames: usize,
) -> Result<Vec<[u32; 8]>, String> {
    let mut out = Vec::with_capacity(frames);
    for f in 0..frames {
        let start = f * FRAME_SAMPLES;
        let mut frame = vec![0.0f32; FRAME_SAMPLES];
        if start < pcm.len() {
            let end = (start + FRAME_SAMPLES).min(pcm.len());
            frame[..end - start].copy_from_slice(&pcm[start..end]);
        }
        let tokens = enc.encode_frame(&frame)?;
        let arr: [u32; 8] = tokens
            .try_into()
            .map_err(|_| "mimi encode returned != 8 codebooks".to_string())?;
        out.push(arr);
    }
    Ok(out)
}

impl Engine {
    /// Temporal position incl. forced prefix frames.
    pub fn position(&self) -> usize {
        match self {
            Engine::Real { model, .. } => model.position(),
            Engine::Tiny { inner } => inner.temporal_position(),
            #[cfg(feature = "cuda")]
            Engine::Cuda { fwd, .. } => fwd.position(),
        }
    }

    pub fn pinned_prefix(&self) -> usize {
        match self {
            Engine::Real { model, .. } => model.pinned_prefix(),
            Engine::Tiny { inner } => inner.pinned_prefix(),
            #[cfg(feature = "cuda")]
            Engine::Cuda { fwd, .. } => fwd.pinned_prefix(),
        }
    }

    fn descriptor_tokens(&self, sel: &style::SessionStyle) -> Result<Vec<u32>, String> {
        let descriptor = sel.descriptor();
        match self {
            Engine::Tiny { .. } => {
                // Synthetic plumbing only: one hashed token per word
                // (tiny text vocab 512), labelled in hello/ack.
                Ok(descriptor
                    .split_whitespace()
                    .map(|w| {
                        let mut h: u32 = 2166136261;
                        for b in w.bytes() {
                            h = (h ^ b as u32).wrapping_mul(16777619);
                        }
                        4 + h % 500
                    })
                    .collect())
            }
            Engine::Real { detok, .. } => {
                detok
                    .as_ref()
                    .map(|d| d.encode(&descriptor))
                    .ok_or_else(|| {
                        "style conditioning requires tokenizer.model in the model dir \
                     (descriptor tokenization)"
                            .to_string()
                    })
            }
            #[cfg(feature = "cuda")]
            Engine::Cuda { detok, .. } => {
                detok
                    .as_ref()
                    .map(|d| d.encode(&descriptor))
                    .ok_or_else(|| {
                        "style conditioning requires tokenizer.model in the model dir \
                     (descriptor tokenization)"
                            .to_string()
                    })
            }
        }
    }

    /// Silence/marker/exemplar codes for a style selection, from
    /// assets or live Mimi encoding (cached). Encoder state is
    /// reset afterwards so live user encoding starts clean.
    fn prefix_codes(
        &mut self,
        sel: &style::SessionStyle,
        assets: &style::StyleAssets,
        cache: &StyleCodeCache,
    ) -> Result<(style::PrefixCodes, Option<String>), String> {
        if matches!(self, Engine::Tiny { .. }) {
            // Synthetic codes, labelled: silence = audio pad (255 in
            // tiny vocab), marker/exemplar distinct constants.
            return Ok((
                style::PrefixCodes {
                    silence: vec![[255; 8]],
                    marker: vec![[100; 8]],
                    exemplar: Some(vec![[50 + sel.intensity as u32 * 10; 8]; 8]),
                    exemplar_source: "synthetic-tiny",
                },
                Some(sel.exemplar_id()),
            ));
        }
        // Exemplar lookup with trainer fallback chain (exact, then
        // same voice+style at I1). Never another voice's exemplar:
        // a missing per-voice take degrades to labelled text-only.
        let exact = sel.exemplar_id();
        let fallback = sel.exemplar_fallback_id();
        let mut exemplar: Option<Vec<[u32; 8]>> = None;
        let mut exemplar_source = "missing-text-only";
        let mut exemplar_id: Option<String> = None;
        for cand in [&exact, &fallback] {
            if let Some(codes) = assets.exemplar_json(cand)? {
                exemplar = Some(codes);
                exemplar_source = "json";
                exemplar_id = Some(cand.clone());
                break;
            }
            if let Some(wav) = assets.exemplar_wav(cand) {
                let cached = cache.lock().unwrap().get(cand).cloned();
                let codes = match cached {
                    Some(c) => c,
                    None => {
                        let pcm = style::read_wav_pcm16_24k(&wav)?;
                        let frames = (pcm.len() / FRAME_SAMPLES).min(style::MAX_EXEMPLAR_FRAMES);
                        if frames == 0 {
                            return Err(format!(
                                "exemplar {} shorter than one 80 ms frame",
                                wav.display()
                            ));
                        }
                        let enc = match self {
                            Engine::Real { enc, .. } => enc,
                            #[cfg(feature = "cuda")]
                            Engine::Cuda { enc, .. } => enc,
                            Engine::Tiny { .. } => unreachable!(),
                        };
                        let codes = encode_pcm_frames(enc, &pcm, frames);
                        enc.reset();
                        let codes = codes?;
                        cache.lock().unwrap().insert(cand.clone(), codes.clone());
                        codes
                    }
                };
                exemplar = Some(codes);
                exemplar_source = "wav";
                exemplar_id = Some(cand.clone());
                break;
            }
        }
        // Silence/marker: trainer cache asset, else live encode.
        let (silence, marker) = match assets.marker_codes()? {
            Some(pair) => pair,
            None => {
                let cached = {
                    let c = cache.lock().unwrap();
                    (c.get("silence").cloned(), c.get("marker").cloned())
                };
                match cached {
                    (Some(s), Some(m)) => (s, m),
                    _ => {
                        let frames = style::MAX_EXEMPLAR_FRAMES;
                        let enc = match self {
                            Engine::Real { enc, .. } => enc,
                            #[cfg(feature = "cuda")]
                            Engine::Cuda { enc, .. } => enc,
                            Engine::Tiny { .. } => unreachable!(),
                        };
                        let silence = encode_pcm_frames(enc, &style::silence_pcm(frames), frames);
                        enc.reset();
                        let silence = silence?;
                        let marker = encode_pcm_frames(enc, &style::marker_pcm(frames), frames);
                        enc.reset();
                        let marker = marker?;
                        let mut c = cache.lock().unwrap();
                        c.insert("silence".into(), silence.clone());
                        c.insert("marker".into(), marker.clone());
                        (silence, marker)
                    }
                }
            }
        };
        Ok((
            style::PrefixCodes {
                silence,
                marker,
                exemplar,
                exemplar_source,
            },
            exemplar_id,
        ))
    }

    fn step_forced_frame(&mut self, frame: &style::PrefixFrame) -> Result<(), String> {
        match self {
            Engine::Real { model, .. } => model
                .step_forced(frame.text, &frame.own, &frame.user)
                .map(|_| ())
                .map_err(|e| e.to_string()),
            Engine::Tiny { inner } => inner
                .step_forced(frame.text, &frame.own, &frame.user)
                .map(|_| ())
                .map_err(|e| e.to_string()),
            #[cfg(feature = "cuda")]
            Engine::Cuda { fwd, .. } => fwd
                .step_forced(&moshi_backend_cuda::forward::FrameInput {
                    text_token: frame.text,
                    own_tokens: frame.own.to_vec(),
                    user_tokens: frame.user.to_vec(),
                })
                .map(|_| ())
                .map_err(|e| e.to_string()),
        }
    }

    /// Apply a style selection.
    ///
    /// `initial = true` (session start, position 0): build the
    /// prefix, reserve its length as pinned slots, force it.
    /// `initial = false` (mid-session switch): force 2 seam frames
    /// + the new prefix (fitted so seam+prefix+flush == pinned
    /// length), delay-shifted with live aligner history, prime the
    /// aligner from its tail, then repin
    /// so the new style survives ring wrap. In a legacy (unpinned)
    /// session a switch still injects seam+prefix, unpinned — it
    /// evicts after ~240 s and the ack says so (`pinned_frames: 0`).
    ///
    /// Blocking: a full frame step per prefix frame (~116 max).
    /// The session loop stalls audio processing for the duration;
    /// the drop policy resyncs afterwards. Documented in
    /// docs/STYLE-API.md.
    pub fn apply_style(
        &mut self,
        sel: &style::SessionStyle,
        assets: &style::StyleAssets,
        cache: &StyleCodeCache,
        initial: bool,
    ) -> Result<StyleReport, String> {
        let descriptor_tokens = self.descriptor_tokens(sel)?;
        let (codes, exemplar_id) = self.prefix_codes(sel, assets, cache)?;
        let frames = style::build_prefix(&descriptor_tokens, &codes)?;
        let pinned_before = self.pinned_prefix();
        // Prefix columns to force. A switch prepends the 2 seam
        // frames and fits the prefix so seam + fitted + 3 delay
        // flush frames == pinned length (repin then copies exactly
        // the injected block). Unpinned switch: seam + prefix as-is.
        let (cols, fit) = if initial {
            (frames, "exact")
        } else if pinned_before > 0 {
            let (fitted, fit) =
                style::fit_prefix_len(frames, &codes, pinned_before - 5);
            let mut cols = style::seam_frames(&codes);
            cols.extend(fitted);
            (cols, fit)
        } else {
            let mut cols = style::seam_frames(&codes);
            cols.extend(frames);
            (cols, "exact")
        };
        // Embed the columns through the same delay pattern dialogue
        // uses (aligner: semantic codes from timeline frame s-1,
        // acoustic from s-3; text synchronous), plus 3 flush frames
        // so the exemplar/delimiter acoustics land, then prime the
        // dialogue aligner from the column tail. Embedding all 17
        // streams of a column synchronously and (re)starting
        // dialogue from audio-pad / pre-prefix aligner state is
        // out-of-distribution vs training: initial styled sessions
        // collapsed to digital silence (36/36 sampling clips,
        // 2026-12-23), and a switch out of an audible styled session
        // silenced it again, while the delay-shifted form is audible
        // and coherent (cheerful i2 RMS 0.00022 -> 0.033).
        // Delay history before column 0: audio pads at session
        // start, live aligner tail on a switch.
        let pad = match self {
            Engine::Real { model, .. } => model.config().audio_pad(),
            Engine::Tiny { inner } => inner.config().audio_pad(),
            #[cfg(feature = "cuda")]
            Engine::Cuda { fwd, .. } => fwd.config().audio_pad(),
        };
        let (hist_own, hist_user) = if initial {
            (vec![[pad; 8]; 3], vec![[pad; 8]; 3])
        } else {
            match self {
                Engine::Real { model, .. } => model.aligner_tail(3),
                Engine::Tiny { inner } => inner.aligner_tail(3),
                #[cfg(feature = "cuda")]
                Engine::Cuda { fwd, .. } => fwd.aligner_tail(3),
            }
        };
        let tail: Vec<style::PrefixFrame> =
            cols[cols.len().saturating_sub(4)..].to_vec();
        let p = cols.len();
        // Column index for embedding step s at the given delay;
        // negative indices read the 3 history frames.
        let pick = |s: usize, delay: usize| -> i32 {
            (s as i32 - delay as i32).min(p as i32 - 1)
        };
        let own_at = |i: i32| -> [u32; 8] {
            if i < 0 {
                hist_own[(3 + i) as usize]
            } else {
                cols[i as usize].own
            }
        };
        let user_at = |i: i32| -> [u32; 8] {
            if i < 0 {
                hist_user[(3 + i) as usize]
            } else {
                cols[i as usize].user
            }
        };
        let frames: Vec<style::PrefixFrame> = (0..p + 3)
            .map(|s| {
                let mut own = own_at(pick(s, 3));
                own[0] = own_at(pick(s, 1))[0];
                let mut user = user_at(pick(s, 3));
                user[0] = user_at(pick(s, 1))[0];
                style::PrefixFrame {
                    text: if s < p { cols[s].text } else { style::TEXT_PAD },
                    own,
                    user,
                }
            })
            .collect();
        if initial {
            if self.position() != 0 {
                return Err("initial style prefill must run at position 0".into());
            }
            // Ring must leave at least one live slot.
            let ring = match self {
                Engine::Real { model, .. } => model.kv_window(),
                Engine::Tiny { inner } => inner.config().temporal.context + 1,
                #[cfg(feature = "cuda")]
                Engine::Cuda { fwd, .. } => fwd.config().temporal.context,
            };
            if frames.len() >= ring {
                return Err(format!(
                    "prefix {} frames does not fit KV ring {ring} (raise MOSHI_KV_WINDOW)",
                    frames.len()
                ));
            }
            match self {
                Engine::Real { model, .. } => model.set_pinned_prefix(frames.len()),
                Engine::Tiny { inner } => inner.set_pinned_prefix(frames.len()),
                #[cfg(feature = "cuda")]
                Engine::Cuda { fwd, .. } => fwd
                    .set_pinned_prefix(frames.len())
                    .map_err(|e| e.to_string())?,
            }
        }
        let prefix_frames = frames.len();
        for frame in &frames {
            self.step_forced_frame(frame)?;
        }
        {
            let own: Vec<[u32; 8]> = tail.iter().map(|f| f.own).collect();
            let user: Vec<[u32; 8]> = tail.iter().map(|f| f.user).collect();
            match self {
                Engine::Real { model, .. } => model.prime_after_prefix(&own, &user),
                Engine::Tiny { inner } => inner.prime_after_prefix(&own, &user),
                #[cfg(feature = "cuda")]
                Engine::Cuda { fwd, .. } => fwd.prime_after_prefix(&own, &user),
            }
        }
        if !initial && pinned_before > 0 {
            // Delayed repin: copy the injected prefix over the
            // pinned slots only just before it would evict from
            // the live ring. Immediate repin duplicates the prefix
            // in attention (pinned + live copies), which
            // degenerates an early switch and silences a post-wrap
            // switch (2026-12-23 verify); a single live copy is
            // coherent, and the delayed copy then persists it.
            let ring = match self {
                Engine::Real { model, .. } => model.kv_window(),
                Engine::Tiny { inner } => inner.config().temporal.context + 1,
                #[cfg(feature = "cuda")]
                Engine::Cuda { fwd, .. } => fwd.config().temporal.context,
            };
            let live_cap = ring - pinned_before;
            let injected_start = self.position() - prefix_frames;
            let at_position = injected_start + live_cap;
            match self {
                Engine::Real { model, .. } => {
                    model.schedule_repin(at_position, injected_start)
                }
                Engine::Tiny { inner } => {
                    inner.schedule_repin(at_position, injected_start)
                }
                #[cfg(feature = "cuda")]
                Engine::Cuda { fwd, .. } => {
                    fwd.schedule_repin(at_position, injected_start)
                }
            }
        }
        Ok(StyleReport {
            prefix_frames,
            pinned_frames: self.pinned_prefix(),
            descriptor_tokens: descriptor_tokens.len(),
            exemplar_source: codes.exemplar_source,
            exemplar_id,
            fit,
            position: self.position(),
        })
    }
}

/// Output of [`Engine::step`]: text side plus the delay-aligned
/// audio tokens to decode (`None` = pad silence, no decode call).
pub struct StepResult {
    pub text_token: Option<u32>,
    pub text: String,
    pub aligned: Option<Vec<u32>>,
}

/// Text pad token (3) yields no event; other tokens stream through
/// the detokenizer with its pending-byte state carried across
/// frames. Unchanged from the original sequential loop.
fn detokenize(
    detok: &mut Option<Detokenizer>,
    detok_pending: &mut Vec<u8>,
    token: u32,
) -> (Option<u32>, String) {
    let text = match (detok.as_ref(), token) {
        (Some(d), t) if t != 3 => {
            let mut s = StreamingDetokenizer::new(d);
            s.set_pending(std::mem::take(detok_pending));
            let out = s.push(t);
            *detok_pending = s.take_pending();
            out
        }
        _ => String::new(),
    };
    ((token != 3).then_some(token), text)
}

// ---------------------------------------------------------------- server
pub struct Shared {
    pub cfg: Config,
    pub ready: AtomicBool,
    pub draining: AtomicBool,
    pub busy: AtomicBool,
    pub metrics: Arc<Metrics>,
    pub engine_kind: Mutex<&'static str>,
    /// Cached Mimi-encoded style prefix codes (process-wide).
    pub style_cache: StyleCodeCache,
}

pub fn log(event: &str, fields: &[(&str, &str)]) {
    let mut s = format!("{{\"event\":\"{event}\"");
    for (k, v) in fields {
        s += &format!(",\"{k}\":{}", serde_json::Value::String(v.to_string()));
    }
    s += "}";
    eprintln!("{s}");
}

static SIGTERM: AtomicBool = AtomicBool::new(false);
extern "C" fn on_sigterm(_: i32) {
    SIGTERM.store(true, Ordering::SeqCst);
}

/// Run until SIGTERM/SIGINT: drain (stop accepting sessions, let the
/// live one finish or hit cap), then exit. Blocks.
pub fn serve(cfg: Config) -> Result<(), String> {
    match cfg.backend {
        Backend::Wgpu => {
            return Err("MOSHI_BACKEND=wgpu: wgpu forward exists in moshi-backend-wgpu but is not wired into the session loop; use cpu (functional, not realtime) or cuda feature build".into())
        }
        Backend::Cuda => {
            #[cfg(not(feature = "cuda"))]
            return Err("MOSHI_BACKEND=cuda but binary built without --features cuda".into());
            #[cfg(feature = "cuda")]
            log("cuda_backend_selected", &[("note", "L4-verified 2026-12-14, Q8 ~87-93ms/frame")]);
        }
        Backend::Cpu => {}
    }
    if cfg.weights == WeightsKind::Q4k && cfg.backend != Backend::Cuda {
        return Err(
            "MOSHI_WEIGHTS=q4k requires MOSHI_BACKEND=cuda (Q4_K shards              feed the CUDA forward; the CPU model reads the Q8 GGUF)"
                .into(),
        );
    }
    if cfg.auth_token.is_empty() {
        log("auth_disabled_warning", &[("detail", "AUTH_TOKEN empty")]);
    }
    log(
        "weights_config",
        &[
            ("weights", cfg.weights.as_str()),
            ("shard_dir", &cfg.shard_dir.display().to_string()),
        ],
    );
    ensure_weights_for(&cfg)?;
    let mut engine = Engine::load(&cfg)?;
    // Warmup frames: readiness only after these succeed. Three
    // frames so CUDA graph capture (frame 1) and first graph
    // replay (frame 2) happen here, not inside a live session
    // where the stall tripped the drop policy (2026-12-15).
    let t0 = Instant::now();
    for _ in 0..3 {
        engine.push_frame(&vec![0.0; FRAME_SAMPLES])?;
    }
    engine.reset(cfg.seed);
    log(
        "warmup_done",
        &[
            ("engine", engine.kind()),
            ("ms", &t0.elapsed().as_millis().to_string()),
        ],
    );
    let engine = Arc::new(Mutex::new(engine));
    let shared = Arc::new(Shared {
        engine_kind: Mutex::new(engine.lock().unwrap().kind()),
        cfg,
        ready: AtomicBool::new(true),
        draining: AtomicBool::new(false),
        busy: AtomicBool::new(false),
        metrics: Arc::new(Metrics::default()),
        style_cache: Mutex::new(std::collections::HashMap::new()),
    });
    unsafe {
        libc::signal(libc::SIGTERM, on_sigterm as *const () as usize);
        libc::signal(libc::SIGINT, on_sigterm as *const () as usize);
    }
    let listener = TcpListener::bind(("0.0.0.0", shared.cfg.port))
        .map_err(|e| format!("bind {}: {e}", shared.cfg.port))?;
    listener.set_nonblocking(true).map_err(|e| e.to_string())?;
    log("listening", &[("port", &shared.cfg.port.to_string())]);
    loop {
        if SIGTERM.load(Ordering::SeqCst) && !shared.draining.swap(true, Ordering::SeqCst) {
            log("drain_started_signal", &[]);
        }
        if shared.draining.load(Ordering::SeqCst) && !shared.busy.load(Ordering::SeqCst) {
            // Give preStop curl a moment, then exit cleanly.
            std::thread::sleep(Duration::from_millis(200));
            log("shutdown_clean", &[]);
            return Ok(());
        }
        match listener.accept() {
            Ok((stream, _)) => {
                let shared = shared.clone();
                let engine = engine.clone();
                std::thread::spawn(move || {
                    if let Err(e) = handle_conn(stream, shared, engine) {
                        log("conn_error", &[("error", &e)]);
                    }
                });
            }
            Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                std::thread::sleep(Duration::from_millis(20));
            }
            Err(e) => return Err(format!("accept: {e}")),
        }
    }
}

fn authorized(cfg: &Config, headers: &[(String, String)], query: &str) -> bool {
    if cfg.auth_token.is_empty() {
        return true;
    }
    if let Some((_, v)) = headers
        .iter()
        .find(|(k, _)| k.eq_ignore_ascii_case("authorization"))
    {
        if v.strip_prefix("Bearer ").map(str::trim) == Some(cfg.auth_token.as_str()) {
            return true;
        }
    }
    query
        .split('&')
        .any(|kv| kv.strip_prefix("token=") == Some(cfg.auth_token.as_str()))
}

fn handle_conn(
    mut stream: TcpStream,
    shared: Arc<Shared>,
    engine: Arc<Mutex<Engine>>,
) -> Result<(), String> {
    stream.set_nodelay(true).ok();
    let mut reader = BufReader::new(stream.try_clone().map_err(|e| e.to_string())?);
    let mut request_line = String::new();
    reader
        .read_line(&mut request_line)
        .map_err(|e| e.to_string())?;
    let mut parts = request_line.split_whitespace();
    let method = parts.next().unwrap_or("").to_string();
    let target = parts.next().unwrap_or("/").to_string();
    let (path, query) = match target.split_once('?') {
        Some((p, q)) => (p.to_string(), q.to_string()),
        None => (target.clone(), String::new()),
    };
    let mut headers: Vec<(String, String)> = Vec::new();
    loop {
        let mut line = String::new();
        if reader.read_line(&mut line).map_err(|e| e.to_string())? == 0 {
            break;
        }
        let line = line.trim_end();
        if line.is_empty() {
            break;
        }
        if let Some((k, v)) = line.split_once(':') {
            headers.push((k.trim().to_string(), v.trim().to_string()));
        }
    }
    let reply = |stream: &mut TcpStream,
                 code: u16,
                 ctype: &str,
                 body: &str|
     -> Result<(), String> {
        let reason = match code {
            200 => "OK",
            400 => "Bad Request",
            401 => "Unauthorized",
            404 => "Not Found",
            409 => "Conflict",
            503 => "Service Unavailable",
            _ => "Error",
        };
        write!(
            stream,
            "HTTP/1.1 {code} {reason}\r\nContent-Type: {ctype}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
            body.len()
        )
        .map_err(|e| e.to_string())
    };
    match (method.as_str(), path.as_str()) {
        ("GET", "/healthz") => reply(&mut stream, 200, "text/plain", "ok\n"),
        ("GET", "/readyz") => {
            if shared.ready.load(Ordering::SeqCst) && !shared.draining.load(Ordering::SeqCst) {
                reply(&mut stream, 200, "text/plain", "ready\n")
            } else {
                reply(&mut stream, 503, "text/plain", "not ready\n")
            }
        }
        ("GET", "/metrics") => reply(&mut stream, 200, "text/plain", &shared.metrics.render()),
        ("POST", "/admin/drain") => {
            // Localhost preStop hook; still require auth if token set
            // and caller is not loopback.
            let loopback = stream
                .peer_addr()
                .map(|a| a.ip().is_loopback())
                .unwrap_or(false);
            if !loopback && !authorized(&shared.cfg, &headers, &query) {
                return reply(&mut stream, 401, "text/plain", "unauthorized\n");
            }
            shared.draining.store(true, Ordering::SeqCst);
            log("drain_started_admin", &[]);
            reply(&mut stream, 200, "text/plain", "draining\n")
        }
        ("GET", "/api/chat") | ("GET", "/ws") => {
            if !authorized(&shared.cfg, &headers, &query) {
                return reply(&mut stream, 401, "text/plain", "unauthorized\n");
            }
            if shared.draining.load(Ordering::SeqCst) {
                shared
                    .metrics
                    .sessions_rejected_drain
                    .fetch_add(1, Ordering::Relaxed);
                return reply(&mut stream, 503, "text/plain", "draining\n");
            }
            let session_style = match style::parse_query(&query) {
                Ok(sel) => sel,
                Err(e) => {
                    shared.metrics.style_errors.fetch_add(1, Ordering::Relaxed);
                    return reply(&mut stream, 400, "text/plain", &format!("{e}\n"));
                }
            };
            if shared.busy.swap(true, Ordering::SeqCst) {
                shared
                    .metrics
                    .sessions_rejected_busy
                    .fetch_add(1, Ordering::Relaxed);
                return reply(
                    &mut stream,
                    409,
                    "text/plain",
                    "session in progress (1/pod)\n",
                );
            }
            let result = run_session(
                &mut stream,
                &mut reader,
                &headers,
                &shared,
                &engine,
                session_style,
            );
            shared.busy.store(false, Ordering::SeqCst);
            result
        }
        _ => reply(&mut stream, 404, "text/plain", "not found\n"),
    }
}

/// Frame-atomic WS writer shared by the session thread (text
/// events, pong, end) and the decode worker (binary audio): the
/// lock is held across header+payload+flush of one frame, so
/// frames from the two threads can interleave only at frame
/// boundaries. The reader stays on the session thread.
type SharedWriter = Arc<Mutex<TcpStream>>;

fn write_ws(writer: &SharedWriter, opcode: u8, payload: &[u8]) -> std::io::Result<()> {
    let mut w = writer.lock().unwrap();
    ws::write_frame(&mut *w, opcode, payload)
}

enum DecodeKind {
    Tokens(Vec<u32>),
    /// Delay-line pad frame: written as silence WITHOUT calling
    /// decode, so decoder state does not advance (as sequential).
    Silence,
}

struct DecodeJob {
    kind: DecodeKind,
    /// Input-frame arrival, for end-to-end latency accounting.
    arrival: Instant,
}

/// Decode worker body, generic over the decode/write closures so
/// ordering is unit-testable without a network or real weights.
/// Single worker + FIFO channel = audio frames leave in enqueue
/// order. Runs until the sender is dropped (queue drained).
fn decode_loop<D, W>(
    rx: Receiver<DecodeJob>,
    mut decode: D,
    mut write: W,
    metrics: &Metrics,
) -> Result<(), String>
where
    D: FnMut(&[u32]) -> Vec<f32>,
    W: FnMut(&[u8]) -> std::io::Result<()>,
{
    while let Ok(job) = rx.recv() {
        let pcm = match &job.kind {
            DecodeKind::Tokens(tokens) => {
                let t0 = Instant::now();
                let pcm = decode(tokens);
                metrics.record_stage(Stage::Decode, t0.elapsed());
                pcm
            }
            DecodeKind::Silence => vec![0.0; FRAME_SAMPLES],
        };
        write(&f32_to_pcm16(&pcm)).map_err(|e| e.to_string())?;
        // Honest e2e: input arrival -> audio frame on the wire.
        metrics.record_frame_ms(job.arrival.elapsed().as_millis() as u64);
        metrics.frames_out.fetch_add(1, Ordering::Relaxed);
    }
    Ok(())
}

/// Spawn the decode worker owning the Mimi decoder half. Bounded
/// queue (capacity 2): the session thread never blocks on decode;
/// a full queue means decode is >2 frames behind and the job is
/// dropped+counted by the caller instead of growing latency.
/// The worker returns the decoder over the done channel so the
/// session can drain with a timeout and hand it back to the
/// engine for the next session.
type DecodeDone = Receiver<(CodecDecoder, Result<(), String>)>;

fn spawn_decode_worker(
    decoder: CodecDecoder,
    writer: SharedWriter,
    metrics: Arc<Metrics>,
) -> (SyncSender<DecodeJob>, DecodeDone) {
    let (tx, rx) = mpsc::sync_channel::<DecodeJob>(2);
    let (done_tx, done_rx) = mpsc::channel();
    std::thread::spawn(move || {
        let mut decoder = decoder;
        let result = {
            let dec = &mut decoder;
            decode_loop(
                rx,
                |tokens| match dec.decode_frame(tokens) {
                    Ok(pcm) => pcm,
                    Err(e) => {
                        log("mimi_decode_error", &[("error", &e)]);
                        vec![0.0; FRAME_SAMPLES]
                    }
                },
                |bytes| write_ws(&writer, ws::OP_BINARY, bytes),
                &metrics,
            )
        };
        let _ = done_tx.send((decoder, result));
    });
    (tx, done_rx)
}

/// Honesty label for style conditioning in hello/ack events.
fn conditioning_label(cfg: &Config, engine_kind: &str) -> &'static str {
    if engine_kind.starts_with("tiny") {
        "tiny-synthetic: style plumbing only, not speech"
    } else if cfg.expressive_weights {
        "trained-expressive-weights (operator-asserted via MOSHI_EXPRESSIVE_WEIGHTS=1)"
    } else {
        "untrained-stock-weights: conditioning plumbing only, no expressive claim"
    }
}

fn style_report_json(
    sel: &style::SessionStyle,
    report: &StyleReport,
    cfg: &Config,
    engine_kind: &str,
) -> serde_json::Value {
    let mut v = sel.to_json();
    v["prefix_frames"] = report.prefix_frames.into();
    v["pinned_frames"] = report.pinned_frames.into();
    v["descriptor_tokens"] = report.descriptor_tokens.into();
    v["exemplar_source"] = report.exemplar_source.into();
    v["exemplar_id"] = match &report.exemplar_id {
        Some(id) => id.clone().into(),
        None => serde_json::Value::Null,
    };
    v["fit"] = report.fit.into();
    v["position"] = report.position.into();
    v["conditioning"] = conditioning_label(cfg, engine_kind).into();
    v
}

fn run_session(
    stream: &mut TcpStream,
    reader: &mut BufReader<TcpStream>,
    headers: &[(String, String)],
    shared: &Arc<Shared>,
    engine: &Arc<Mutex<Engine>>,
    session_style: Option<style::SessionStyle>,
) -> Result<(), String> {
    let key = headers
        .iter()
        .find(|(k, _)| k.eq_ignore_ascii_case("sec-websocket-key"))
        .map(|(_, v)| v.clone())
        .ok_or("missing Sec-WebSocket-Key")?;
    write!(
        stream,
        "HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Accept: {}\r\n\r\n",
        ws::accept_key(&key)
    )
    .map_err(|e| e.to_string())?;
    shared
        .metrics
        .sessions_total
        .fetch_add(1, Ordering::Relaxed);
    let kind = *shared.engine_kind.lock().unwrap();
    let mut engine = engine.lock().unwrap();
    engine.reset(shared.cfg.seed);
    // Style prefill (optional): forced hybrid prefix, KV pinned.
    // Runs before hello so the hello reports the outcome, and
    // before the drop-policy epoch so prefill stall (a full frame
    // step per prefix frame) is not charged to live pacing.
    // Clients should wait for hello before sending mic audio.
    let style_assets = style::StyleAssets {
        dir: shared.cfg.style_dir.clone(),
    };
    let mut current_style = session_style;
    let mut style_hello = serde_json::Value::Null;
    if let Some(sel) = &current_style {
        let t0 = Instant::now();
        match engine.apply_style(sel, &style_assets, &shared.style_cache, true) {
            Ok(report) => {
                shared
                    .metrics
                    .style_sessions
                    .fetch_add(1, Ordering::Relaxed);
                log(
                    "style_prefill",
                    &[
                        ("voice", &sel.voice),
                        ("style", &sel.style),
                        ("intensity", &sel.intensity.to_string()),
                        ("prefix_frames", &report.prefix_frames.to_string()),
                        ("pinned_frames", &report.pinned_frames.to_string()),
                        ("exemplar_source", report.exemplar_source),
                        ("ms", &t0.elapsed().as_millis().to_string()),
                    ],
                );
                style_hello = style_report_json(sel, &report, &shared.cfg, kind);
            }
            Err(e) => {
                shared.metrics.style_errors.fetch_add(1, Ordering::Relaxed);
                log("style_prefill_error", &[("error", &e)]);
                // Explicit style request that cannot be served:
                // fail the session loudly, never silently unstyled.
                let writer: SharedWriter =
                    Arc::new(Mutex::new(stream.try_clone().map_err(|e| e.to_string())?));
                let ev = serde_json::json!({"type":"style_error","error":e});
                let _ = write_ws(&writer, ws::OP_TEXT, ev.to_string().as_bytes());
                let _ = write_ws(&writer, ws::OP_CLOSE, &[]);
                return Err(format!("style prefill: {e}"));
            }
        }
    }
    // Pipeline: decode(N) on a worker overlaps encode+step(N+1)
    // here. No added frame of latency: the job is enqueued the
    // moment step N returns and the worker starts immediately.
    let pipeline = shared.cfg.pipeline && engine.pipeline_capable();
    let writer: SharedWriter = Arc::new(Mutex::new(stream.try_clone().map_err(|e| e.to_string())?));
    let mut decode_tx: Option<SyncSender<DecodeJob>> = None;
    let mut decode_done: Option<DecodeDone> = None;
    if pipeline {
        let decoder = engine
            .take_decoder()
            .ok_or("mimi decoder missing (decode worker lost in a prior session?)")?;
        let (tx, done) = spawn_decode_worker(decoder, writer.clone(), shared.metrics.clone());
        decode_tx = Some(tx);
        decode_done = Some(done);
    }
    let hello = serde_json::json!({
        "type": "session", "engine": kind, "backend": format!("{:?}", shared.cfg.backend).to_lowercase(),
        "weights": shared.cfg.weights.as_str(),
        "frame_samples": FRAME_SAMPLES, "sample_rate": 24000, "frame_ms": FRAME_MS,
        "max_session_secs": shared.cfg.max_session_secs,
        "pipeline": pipeline,
        // Per-direction Mimi pools; enc + dec should fit the core
        // count. mimi_threads is the legacy field (= encode pool).
        "mimi_threads": moshi_mimi::threads(),
        "mimi_enc_threads": moshi_mimi::encode_threads(),
        "mimi_dec_threads": moshi_mimi::decode_threads(),
        "mimi_spin": moshi_mimi::spin_iterations(),
        "mimi_gpu": shared.cfg.mimi_gpu,
        "style": style_hello,
        "styles": style::STYLES,
        "voices": style::VOICES,
        "default_voice": style::DEFAULT_VOICE,
        // Top-level (also for legacy sessions, where style is null)
        // so clients can gate style UI on the weights actually
        // served, not on operator hope. True only when the operator
        // asserted expressive-trained weights AND a real engine is
        // serving (tiny synthetic never counts).
        "expressive_weights": shared.cfg.expressive_weights && !kind.starts_with("tiny"),
        "conditioning": conditioning_label(&shared.cfg, kind),
        "realtime": false,
        "note": "cpu backend is functional, not realtime at 7B; tiny engine is synthetic, not speech"
    });
    if let Err(e) = write_ws(&writer, ws::OP_TEXT, hello.to_string().as_bytes()) {
        // Still drain the worker / recover the decoder below.
        log("session_hello_error", &[("error", &e.to_string())]);
    }
    log(
        "session_started",
        &[("engine", kind), ("pipeline", &pipeline.to_string())],
    );
    let start = Instant::now();
    let mut drop_policy = DropPolicy::new(start);
    let cap = Duration::from_secs(shared.cfg.max_session_secs);
    let mut frames: u64 = 0;
    let end_reason;
    let mut fatal: Option<String> = None;
    // Server ping 1/s: WS proxies (RunPod/Cloudflare) buffered
    // downstream audio into ~1 s bursts and some client paths
    // stalled mid-session while server frames_out stayed ~98.8%
    // (2026-12-23). A periodic ping/pong keeps the downstream
    // leg flushing and surfaces a dead peer as a write error.
    // Browsers pong automatically; OP_PONG is ignored below.
    let mut last_ping = Instant::now();
    'session: loop {
        if start.elapsed() >= cap {
            end_reason = "session_cap";
            break;
        }
        if last_ping.elapsed() >= Duration::from_secs(1) {
            last_ping = Instant::now();
            if write_ws(&writer, ws::OP_PING, b"moshi").is_ok() {
                shared.metrics.pings_sent.fetch_add(1, Ordering::Relaxed);
            }
        }
        let frame = match ws::read_frame(reader) {
            Ok(Some(f)) => f,
            Ok(None) => {
                end_reason = "client_closed";
                break;
            }
            Err(e) => {
                end_reason = "read_error";
                log("session_read_error", &[("error", &e.to_string())]);
                break;
            }
        };
        match frame.opcode {
            ws::OP_CLOSE => {
                // No close reply yet: queued audio must precede
                // the close frame; end+close go out after drain.
                end_reason = "client_close_frame";
                break;
            }
            ws::OP_PING => {
                if let Err(e) = write_ws(&writer, ws::OP_PONG, &frame.payload) {
                    end_reason = "write_error";
                    fatal = Some(e.to_string());
                    break;
                }
            }
            ws::OP_BINARY => {
                let arrival = Instant::now();
                shared.metrics.frames_in.fetch_add(1, Ordering::Relaxed);
                // Drop policy (see DropPolicy): drop when >3 frames
                // behind pacing, resyncing so a transient stall
                // (e.g. CUDA graph capture) cannot latch.
                if drop_policy.should_drop(frames, arrival) {
                    shared
                        .metrics
                        .frames_dropped
                        .fetch_add(1, Ordering::Relaxed);
                    frames += 1;
                    continue;
                }
                let pcm = pcm16_to_f32(&frame.payload);
                if !engine.pipeline_capable() {
                    // Tiny synthetic: sequential, as before.
                    let out = match engine.push_frame(&pcm) {
                        Ok(out) => out,
                        Err(e) => {
                            end_reason = "engine_error";
                            fatal = Some(e);
                            break 'session;
                        }
                    };
                    if let Some(tok) = out.text_token {
                        let ev = serde_json::json!({"type":"text","token":tok,"text":out.text});
                        if let Err(e) = write_ws(&writer, ws::OP_TEXT, ev.to_string().as_bytes()) {
                            end_reason = "write_error";
                            fatal = Some(e.to_string());
                            break 'session;
                        }
                    }
                    if let Err(e) = write_ws(&writer, ws::OP_BINARY, &f32_to_pcm16(&out.pcm)) {
                        end_reason = "write_error";
                        fatal = Some(e.to_string());
                        break 'session;
                    }
                    shared
                        .metrics
                        .record_frame_ms(arrival.elapsed().as_millis() as u64);
                    shared.metrics.frames_out.fetch_add(1, Ordering::Relaxed);
                    frames += 1;
                    continue;
                }
                // Real/CUDA stages: encode -> step on this thread.
                let t0 = Instant::now();
                let user_tokens = match engine.encode(&pcm) {
                    Ok(t) => t,
                    Err(e) => {
                        end_reason = "engine_error";
                        fatal = Some(e);
                        break 'session;
                    }
                };
                shared.metrics.record_stage(Stage::Encode, t0.elapsed());
                let t0 = Instant::now();
                let step = match engine.step(&user_tokens) {
                    Ok(s) => s,
                    Err(e) => {
                        end_reason = "engine_error";
                        fatal = Some(e);
                        break 'session;
                    }
                };
                shared.metrics.record_stage(Stage::Step, t0.elapsed());
                if let Some(tok) = step.text_token {
                    let ev = serde_json::json!({"type":"text","token":tok,"text":step.text});
                    if let Err(e) = write_ws(&writer, ws::OP_TEXT, ev.to_string().as_bytes()) {
                        end_reason = "write_error";
                        fatal = Some(e.to_string());
                        break 'session;
                    }
                }
                if let Some(tx) = &decode_tx {
                    // Hand decode to the worker and loop straight
                    // back to read/encode of the next frame.
                    let job = DecodeJob {
                        kind: match step.aligned {
                            Some(tokens) => DecodeKind::Tokens(tokens),
                            None => DecodeKind::Silence,
                        },
                        arrival,
                    };
                    match tx.try_send(job) {
                        Ok(()) => {}
                        Err(mpsc::TrySendError::Full(_)) => {
                            // Decode >2 frames behind: same drop
                            // accounting as the input policy. The
                            // decoder skips this frame (state
                            // discontinuity like an input drop);
                            // latency stays bounded.
                            shared
                                .metrics
                                .frames_dropped
                                .fetch_add(1, Ordering::Relaxed);
                            shared
                                .metrics
                                .decode_dropped
                                .fetch_add(1, Ordering::Relaxed);
                            log(
                                "pipeline_decode_dropped",
                                &[("frames", &frames.to_string())],
                            );
                        }
                        Err(mpsc::TrySendError::Disconnected(_)) => {
                            end_reason = "decode_worker_error";
                            fatal = Some("decode worker exited".into());
                            break 'session;
                        }
                    }
                } else {
                    // Sequential fallback (MOSHI_PIPELINE=0).
                    let t0 = Instant::now();
                    let pcm_out = match engine.decode(step.aligned.as_deref()) {
                        Ok(p) => p,
                        Err(e) => {
                            end_reason = "engine_error";
                            fatal = Some(e);
                            break 'session;
                        }
                    };
                    if step.aligned.is_some() {
                        shared.metrics.record_stage(Stage::Decode, t0.elapsed());
                    }
                    if let Err(e) = write_ws(&writer, ws::OP_BINARY, &f32_to_pcm16(&pcm_out)) {
                        end_reason = "write_error";
                        fatal = Some(e.to_string());
                        break 'session;
                    }
                    shared
                        .metrics
                        .record_frame_ms(arrival.elapsed().as_millis() as u64);
                    shared.metrics.frames_out.fetch_add(1, Ordering::Relaxed);
                }
                frames += 1;
            }
            ws::OP_TEXT => {
                // Control messages: {"type":"style_switch",...}.
                // Switch semantics: 2 seam frames + fresh prefix
                // fitted to the pinned length + repin, executed
                // inline between audio frames (audio processing
                // stalls for the injection, ~a frame step per
                // prefix frame; drop policy resyncs after). Old
                // style KV is overwritten in the pinned slots; the
                // injected frames also remain in the live ring
                // until the delayed repin at eviction. Acked with
                // style_switch_ack;
                // errors are style_error and the session continues
                // in the previous style.
                let text = String::from_utf8_lossy(&frame.payload);
                match style::parse_control(
                    &text,
                    current_style.as_ref().map(|s| s.voice.as_str()),
                ) {
                    Ok(Some(sel)) => {
                        let t0 = Instant::now();
                        match engine.apply_style(&sel, &style_assets, &shared.style_cache, false) {
                            Ok(report) => {
                                shared
                                    .metrics
                                    .style_switches
                                    .fetch_add(1, Ordering::Relaxed);
                                log(
                                    "style_switch",
                                    &[
                                        ("voice", &sel.voice),
                                        ("style", &sel.style),
                                        ("intensity", &sel.intensity.to_string()),
                                        ("prefix_frames", &report.prefix_frames.to_string()),
                                        ("pinned_frames", &report.pinned_frames.to_string()),
                                        ("fit", report.fit),
                                        ("ms", &t0.elapsed().as_millis().to_string()),
                                    ],
                                );
                                let mut ev = style_report_json(&sel, &report, &shared.cfg, kind);
                                ev["type"] = "style_switch_ack".into();
                                ev["dialogue_frames"] = frames.into();
                                if report.pinned_frames == 0 {
                                    ev["warning"] = "unpinned: session started without                                         style, injected prefix evicts after ~240 s"
                                        .into();
                                }
                                current_style = Some(sel);
                                if let Err(e) =
                                    write_ws(&writer, ws::OP_TEXT, ev.to_string().as_bytes())
                                {
                                    end_reason = "write_error";
                                    fatal = Some(e.to_string());
                                    break;
                                }
                            }
                            Err(e) => {
                                shared.metrics.style_errors.fetch_add(1, Ordering::Relaxed);
                                log("style_switch_error", &[("error", &e)]);
                                let ev = serde_json::json!({"type":"style_error","error":e});
                                if let Err(e) =
                                    write_ws(&writer, ws::OP_TEXT, ev.to_string().as_bytes())
                                {
                                    end_reason = "write_error";
                                    fatal = Some(e.to_string());
                                    break;
                                }
                            }
                        }
                    }
                    Ok(None) => {} // other control types ignored
                    Err(e) => {
                        shared.metrics.style_errors.fetch_add(1, Ordering::Relaxed);
                        let ev = serde_json::json!({"type":"style_error","error":e});
                        if let Err(e) = write_ws(&writer, ws::OP_TEXT, ev.to_string().as_bytes()) {
                            end_reason = "write_error";
                            fatal = Some(e.to_string());
                            break;
                        }
                    }
                }
            }
            _ => {}
        }
    }
    // Drain queued decodes before the end event so no audio frame
    // lands after it, then recover the decoder for the next
    // session. Queue holds at most 2 jobs + 1 in flight (~3
    // decodes); the timeout is pure sanity against a wedged
    // worker, after which the decoder is lost and later sessions
    // error loudly instead of hanging.
    drop(decode_tx);
    if let Some(done) = decode_done {
        match done.recv_timeout(Duration::from_secs(10)) {
            Ok((decoder, result)) => {
                engine.return_decoder(decoder);
                if let Err(e) = result {
                    log("decode_worker_error", &[("error", &e)]);
                }
            }
            Err(e) => {
                log("decode_worker_drain_timeout", &[("error", &e.to_string())]);
            }
        }
    }
    let end = serde_json::json!({"type":"end","reason":end_reason,"frames":frames,
        "secs": start.elapsed().as_secs(),
        "style": current_style.as_ref().map(|sel| sel.to_json())});
    let _ = write_ws(&writer, ws::OP_TEXT, end.to_string().as_bytes());
    let _ = write_ws(&writer, ws::OP_CLOSE, &[]);
    log(
        "session_ended",
        &[("reason", end_reason), ("frames", &frames.to_string())],
    );
    match fatal {
        Some(e) => Err(e),
        None => Ok(()),
    }
}

pub fn pcm16_to_f32(bytes: &[u8]) -> Vec<f32> {
    let mut out: Vec<f32> = bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|c| i16::from_le_bytes([c[0], c[1]]) as f32 / 32768.0)
        .collect();
    out.resize(FRAME_SAMPLES, 0.0);
    out.truncate(FRAME_SAMPLES);
    out
}
pub fn f32_to_pcm16(pcm: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(pcm.len() * 2);
    for &s in pcm {
        let v = (s.clamp(-1.0, 1.0) * 32767.0) as i16;
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn drop_policy_resyncs_after_stall() {
        // Regression (L4 2026-12-15): a >240 ms stall early in
        // the session must drop a frame and recover, not latch
        // into dropping every subsequent frame.
        let t0 = Instant::now();
        let mut p = DropPolicy::new(t0);
        let at = |ms: u64| t0 + Duration::from_millis(ms);
        // Frames 0..=4 paced, then a stall: frame 5 arrives
        // processed at 1000 ms (expected 400, +240 threshold).
        for f in 0..=4 {
            assert!(!p.should_drop(f, at(f * FRAME_MS)));
        }
        assert!(p.should_drop(5, at(1000)));
        // Client keeps pacing from the stall point: frame 6 at
        // 1080, 7 at 1160, ... none dropped.
        for f in 6..50 {
            assert!(
                !p.should_drop(f, at(1000 + (f - 5) * FRAME_MS)),
                "frame {f}"
            );
        }
        // Sustained overload (compute 160 ms/frame, arrivals
        // paced but read late): drops recur but never latch
        // into dropping everything.
        let mut p = DropPolicy::new(t0);
        let mut dropped = 0;
        for f in 0..100u64 {
            if p.should_drop(f, at(f * 160)) {
                dropped += 1;
            }
        }
        assert!(dropped > 0 && dropped < 90, "dropped {dropped}/100");
    }

    #[test]
    fn pcm_roundtrip_and_padding() {
        let bytes = f32_to_pcm16(&[0.0, 0.5, -1.0]);
        let back = pcm16_to_f32(&bytes);
        assert_eq!(back.len(), FRAME_SAMPLES);
        assert!((back[1] - 0.5).abs() < 0.001);
        assert_eq!(back[100], 0.0);
    }

    #[test]
    fn metrics_histogram_cumulative() {
        let m = Metrics::default();
        m.record_frame_ms(5);
        m.record_frame_ms(90);
        m.record_frame_ms(900);
        let s = m.render();
        assert!(s.contains("moshi_frame_ms_bucket{le=\"80\"} 1"));
        assert!(s.contains("moshi_frame_ms_count 3"));
    }

    #[test]
    fn auth_bearer_and_query() {
        let mut cfg = Config {
            port: 0,
            model_dir: PathBuf::from("/tmp"),
            max_session_secs: 60,
            auth_token: "sekret".into(),
            backend: Backend::Cpu,
            kv_window: None,
            kv_storage: "f16".into(),
            seed: 1,
            weights: WeightsKind::Q8,
            shard_dir: PathBuf::from("/tmp/moshi-test-shards"),
            shard_verify_sha256: true,
            pipeline: true,
            mimi_gpu: false,
            style_dir: None,
            expressive_weights: false,
            text_temp: None,
            audio_temp: None,
            text_topk: None,
            audio_topk: None,
        };
        assert!(authorized(
            &cfg,
            &[("Authorization".into(), "Bearer sekret".into())],
            ""
        ));
        assert!(authorized(&cfg, &[], "token=sekret"));
        assert!(!authorized(&cfg, &[], "token=nope"));
        cfg.auth_token.clear();
        assert!(authorized(&cfg, &[], ""));
    }

    fn test_cfg(model_dir: PathBuf, shard_dir: PathBuf) -> Config {
        Config {
            port: 0,
            model_dir,
            max_session_secs: 60,
            auth_token: String::new(),
            backend: Backend::Cpu,
            kv_window: None,
            kv_storage: "f16".into(),
            seed: 1,
            weights: WeightsKind::Q4k,
            shard_dir,
            shard_verify_sha256: true,
            pipeline: true,
            mimi_gpu: false,
            style_dir: None,
            expressive_weights: false,
            text_temp: None,
            audio_temp: None,
            text_topk: None,
            audio_topk: None,
        }
    }

    #[test]
    fn mimi_gpu_requires_cuda_backend() {
        let mut cfg = test_cfg(PathBuf::from("/tmp"), PathBuf::from("/tmp/shards"));
        cfg.mimi_gpu = true;
        cfg.backend = Backend::Cpu;
        match Engine::load(&cfg) {
            Ok(_) => panic!("MOSHI_MIMI_GPU=1 on cpu backend must fail"),
            Err(e) => assert!(
                e.contains("MOSHI_MIMI_GPU=1 requires MOSHI_BACKEND=cuda"),
                "{e}"
            ),
        }
    }

    #[test]
    fn weights_kind_parse() {
        assert_eq!(WeightsKind::parse("q8").unwrap(), WeightsKind::Q8);
        assert_eq!(WeightsKind::parse("Q8_0").unwrap(), WeightsKind::Q8);
        assert_eq!(WeightsKind::parse("q4k").unwrap(), WeightsKind::Q4k);
        assert_eq!(WeightsKind::parse(" q4_k ").unwrap(), WeightsKind::Q4k);
        let e = WeightsKind::parse("q6").unwrap_err();
        assert!(e.contains("MOSHI_WEIGHTS=q6"), "{e}");
        assert_eq!(WeightsKind::Q8.as_str(), "q8");
        assert_eq!(WeightsKind::Q4k.as_str(), "q4k");
    }

    #[test]
    fn shard_base_normalization() {
        assert_eq!(
            normalize_shard_base("https://host/moshi/moshika-q4k/"),
            "https://host/moshi/moshika-q4k"
        );
        assert_eq!(
            normalize_shard_base("https://host/moshi/moshika-q4k/manifest.json"),
            "https://host/moshi/moshika-q4k"
        );
        assert_eq!(
            normalize_shard_base("gs://bucket/shards"),
            "gs://bucket/shards"
        );
    }

    #[test]
    fn q4k_weights_require_cuda_backend() {
        let cfg = test_cfg(
            PathBuf::from("/nonexistent-moshi-test"),
            PathBuf::from("/nonexistent-moshi-test/shards"),
        );
        // Backend::Cpu + Q4k: clear error, never a silent GGUF/tiny path.
        let e = Engine::load(&cfg).err().expect("q4k+cpu must error");
        assert!(
            e.contains("MOSHI_WEIGHTS=q4k requires MOSHI_BACKEND=cuda"),
            "{e}"
        );
    }

    /// ensure_shards against a real converted tiny shard set:
    /// cache hit, full fetch from a base URL (file://, so no
    /// network), and re-fetch of a truncated shard. Each downloaded
    /// shard is verified against the manifest SHA-256 by
    /// ensure_shards itself.
    #[test]
    fn ensure_shards_cache_fetch_and_repair() {
        use moshi_core::gguf::{write_gguf, GgufFile, GgufType, TensorData};
        use moshi_core::quant::quantize_q8_0;

        let norm_b: Vec<u8> = (0..256).flat_map(|_| 1.0f32.to_le_bytes()).collect();
        let mat_b = quantize_q8_0(&vec![0.01f32; 1024 * 256]);
        let gguf = write_gguf(
            2,
            &[],
            &[
                TensorData {
                    name: "transformer.layers.0.norm1.alpha",
                    dims: &[256, 1, 1],
                    ty: GgufType::F32,
                    bytes: &norm_b,
                },
                TensorData {
                    name: "transformer.layers.0.gating.linear_in.weight",
                    dims: &[256, 1024],
                    ty: GgufType::Q8_0,
                    bytes: &mat_b,
                },
            ],
        )
        .unwrap();
        let src = GgufFile::parse(&gguf).unwrap();
        let root =
            std::env::temp_dir().join(format!("moshi-server-shard-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let src_dir = root.join("src-shards");
        let manifest = moshi_core::shard::convert_to_shards(
            &src,
            Some("synthetic.gguf".into()),
            &src_dir,
            200_000,
            false,
            &mut |_, _, _| {},
        )
        .unwrap();
        assert!(!manifest.plan.shards.is_empty());

        std::env::remove_var("MOSHI_SHARD_BASE_URL");
        // Complete local set: cache hit, no base URL needed.
        let cfg = test_cfg(root.clone(), src_dir.clone());
        assert!(ensure_shards(&cfg).unwrap());
        // Absent set, no base URL: not present, not an error.
        let empty_dir = root.join("empty-shards");
        let cfg = test_cfg(root.clone(), empty_dir.clone());
        assert!(!ensure_shards(&cfg).unwrap());

        // Fetch the whole set from a base URL (manifest + shards).
        std::env::set_var(
            "MOSHI_SHARD_BASE_URL",
            format!("file://{}/", src_dir.display()),
        );
        let dest_dir = root.join("dest-shards");
        let cfg = test_cfg(root.clone(), dest_dir.clone());
        assert!(ensure_shards(&cfg).unwrap());
        for shard in &manifest.plan.shards {
            let got = std::fs::read(dest_dir.join(&shard.file)).unwrap();
            let want = std::fs::read(src_dir.join(&shard.file)).unwrap();
            assert_eq!(got, want, "{}", shard.file);
        }
        assert!(dest_dir.join("manifest.json").exists());

        // Truncate a shard: ensure_shards re-fetches just the bad one.
        let victim = dest_dir.join(&manifest.plan.shards[0].file);
        let bytes = std::fs::read(&victim).unwrap();
        std::fs::write(&victim, &bytes[..bytes.len() / 2]).unwrap();
        assert!(ensure_shards(&cfg).unwrap());
        assert_eq!(std::fs::read(&victim).unwrap(), bytes);

        std::env::remove_var("MOSHI_SHARD_BASE_URL");
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn stage_metrics_render() {
        let m = Metrics::default();
        m.record_stage(Stage::Encode, Duration::from_micros(17_400));
        m.record_stage(Stage::Step, Duration::from_micros(51_000));
        m.record_stage(Stage::Decode, Duration::from_micros(17_800));
        m.decode_dropped.fetch_add(1, Ordering::Relaxed);
        let s = m.render();
        assert!(
            s.contains("moshi_stage_ms_sum{stage=\"encode\"} 17.400"),
            "{s}"
        );
        assert!(
            s.contains("moshi_stage_ms_sum{stage=\"step\"} 51.000"),
            "{s}"
        );
        assert!(s.contains("moshi_stage_count{stage=\"decode\"} 1"), "{s}");
        assert!(s.contains("moshi_decode_dropped_total 1"), "{s}");
    }

    /// Pipeline worker: FIFO order preserved through a capacity-2
    /// queue, silence jobs written without a decode call (decoder
    /// state must not advance for pad frames), frames_out and
    /// decode stage counted only for real decodes.
    #[test]
    fn decode_loop_ordering_and_silence() {
        let metrics = Arc::new(Metrics::default());
        let (tx, rx) = mpsc::sync_channel::<DecodeJob>(2);
        let written: Arc<Mutex<Vec<Vec<u8>>>> = Arc::new(Mutex::new(Vec::new()));
        let decode_calls = Arc::new(AtomicU64::new(0));
        let worker = {
            let written = written.clone();
            let decode_calls = decode_calls.clone();
            let metrics = metrics.clone();
            std::thread::spawn(move || {
                decode_loop(
                    rx,
                    |tokens| {
                        decode_calls.fetch_add(1, Ordering::Relaxed);
                        // Tag the frame with its first token.
                        vec![tokens[0] as f32 / 100.0; FRAME_SAMPLES]
                    },
                    |bytes| {
                        written.lock().unwrap().push(bytes.to_vec());
                        Ok(())
                    },
                    &metrics,
                )
            })
        };
        // Silence first (delay line), then token frames 1..=5.
        tx.send(DecodeJob {
            kind: DecodeKind::Silence,
            arrival: Instant::now(),
        })
        .unwrap();
        for i in 1..=5u32 {
            tx.send(DecodeJob {
                kind: DecodeKind::Tokens(vec![i; 8]),
                arrival: Instant::now(),
            })
            .unwrap();
        }
        drop(tx); // drain + exit
        worker.join().unwrap().unwrap();
        let written = written.lock().unwrap();
        assert_eq!(written.len(), 6);
        assert!(written[0].iter().all(|&b| b == 0), "silence frame");
        for (i, frame) in written[1..].iter().enumerate() {
            let expect = f32_to_pcm16(&vec![(i as f32 + 1.0) / 100.0; FRAME_SAMPLES]);
            assert_eq!(*frame, expect, "frame {} out of order", i + 1);
        }
        assert_eq!(decode_calls.load(Ordering::Relaxed), 5);
        assert_eq!(metrics.frames_out.load(Ordering::Relaxed), 6);
        assert_eq!(metrics.stage_count[2].load(Ordering::Relaxed), 5);
        assert_eq!(
            metrics
                .frame_ms_buckets
                .iter()
                .map(|b| b.load(Ordering::Relaxed))
                .sum::<u64>(),
            6
        );
    }

    #[test]
    fn tiny_engine_not_pipeline_capable() {
        let mut e = Engine::Tiny {
            inner: TinyDuplexEngine::tiny(),
        };
        assert!(!e.pipeline_capable());
        assert!(e.take_decoder().is_none());
        assert!(e.encode(&vec![0.0; FRAME_SAMPLES]).is_err());
    }

    #[test]
    fn tiny_engine_frame_shape() {
        let cfg = Config {
            port: 0,
            model_dir: PathBuf::from("/nonexistent-moshi-test"),
            max_session_secs: 60,
            auth_token: String::new(),
            backend: Backend::Cpu,
            kv_window: None,
            kv_storage: "f16".into(),
            seed: 1,
            weights: WeightsKind::Q8,
            shard_dir: PathBuf::from("/tmp/moshi-test-shards"),
            shard_verify_sha256: true,
            pipeline: true,
            mimi_gpu: false,
            style_dir: None,
            expressive_weights: false,
            text_temp: None,
            audio_temp: None,
            text_topk: None,
            audio_topk: None,
        };
        let mut e = Engine::load(&cfg).unwrap();
        assert_eq!(e.kind(), "tiny-synthetic-not-speech");
        let out = e.push_frame(&vec![0.0; FRAME_SAMPLES]).unwrap();
        assert_eq!(out.pcm.len(), FRAME_SAMPLES);
    }
}
