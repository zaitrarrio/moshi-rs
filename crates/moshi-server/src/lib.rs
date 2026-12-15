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
//! Q4_K / kernel tuning lands. Mimi encode/decode still CPU.

pub mod ws;

use moshi_core::detokenizer::{Detokenizer, StreamingDetokenizer};
use moshi_core::engine::TinyDuplexEngine;
use moshi_core::gguf::MmapGguf;
use moshi_core::kv::KvStorage;
use moshi_core::model::{GgufWeights, MoshiModel};
use moshi_core::sha256::Sha256;
use moshi_core::{DuplexEngine, MoshiConfig};
use moshi_mimi::{Mimi, MimiConfig};
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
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
}

impl Config {
    pub fn from_env() -> Result<Self, String> {
        let backend = match env_or("MOSHI_BACKEND", "cpu").to_ascii_lowercase().as_str() {
            "cpu" => Backend::Cpu,
            "cuda" => Backend::Cuda,
            "wgpu" => Backend::Wgpu,
            other => return Err(format!("MOSHI_BACKEND={other}: want cpu|cuda|wgpu")),
        };
        Ok(Self {
            port: env_or("MOSHI_PORT", "8998")
                .parse()
                .map_err(|_| "MOSHI_PORT not a number")?,
            model_dir: PathBuf::from(env_or("MOSHI_MODEL_DIR", "/models")),
            max_session_secs: env_or("MOSHI_MAX_SESSION_SECS", "1800")
                .parse()
                .map_err(|_| "MOSHI_MAX_SESSION_SECS not a number")?,
            auth_token: std::env::var("AUTH_TOKEN").unwrap_or_default(),
            backend,
            kv_window: std::env::var("MOSHI_KV_WINDOW")
                .ok()
                .and_then(|v| v.parse().ok()),
            kv_storage: env_or("MOSHI_KV_STORAGE", "f16"),
            seed: env_or("MOSHI_SEED", "42").parse().unwrap_or(42),
        })
    }
}

fn env_or(k: &str, d: &str) -> String {
    std::env::var(k).unwrap_or_else(|_| d.to_string())
}

// ---------------------------------------------------------------- metrics
#[derive(Default)]
pub struct Metrics {
    pub frames_in: AtomicU64,
    pub frames_out: AtomicU64,
    pub frames_dropped: AtomicU64, // input arrived while >2 frames behind
    pub sessions_total: AtomicU64,
    pub sessions_rejected_busy: AtomicU64,
    pub sessions_rejected_drain: AtomicU64,
    /// Buckets: <=10,25,40,60,80,120,200,500,>500 ms frame compute.
    pub frame_ms_buckets: [AtomicU64; 9],
    pub frame_ms_sum: AtomicU64,
}
impl Metrics {
    pub fn record_frame_ms(&self, ms: u64) {
        let edges = [10u64, 25, 40, 60, 80, 120, 200, 500];
        let idx = edges.iter().position(|&e| ms <= e).unwrap_or(8);
        self.frame_ms_buckets[idx].fetch_add(1, Ordering::Relaxed);
        self.frame_ms_sum.fetch_add(ms, Ordering::Relaxed);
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

/// Ensure weights present: cache hit (hash match) skips download;
/// otherwise fetch via curl (https) or `gcloud storage cp` (gs://)
/// to a temp file, verify SHA-256, atomic rename. Returns present files.
pub fn ensure_weights(dir: &Path) -> Result<Vec<PathBuf>, String> {
    std::fs::create_dir_all(dir).map_err(|e| format!("model dir: {e}"))?;
    let mut present = Vec::new();
    for spec in WEIGHTS {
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
        let status = if let Some(gs) = url.strip_prefix("gs://") {
            let _ = gs;
            std::process::Command::new("gcloud")
                .args(["storage", "cp", &url, &tmp.to_string_lossy()])
                .status()
        } else {
            std::process::Command::new("curl")
                .args(["-fSL", "--retry", "3", "-o", &tmp.to_string_lossy(), &url])
                .status()
        }
        .map_err(|e| format!("download {} spawn: {e}", spec.file))?;
        if !status.success() {
            let _ = std::fs::remove_file(&tmp);
            return Err(format!("download {} failed ({status})", spec.file));
        }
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

// ---------------------------------------------------------------- engine
/// Session engine: real weights (GGUF temporal/depformer + Mimi +
/// detokenizer) or tiny synthetic (labelled, not speech).
#[allow(clippy::large_enum_variant)] // one engine per process; boxing buys nothing
pub enum Engine {
    Real {
        model: MoshiModel<GgufWeights<MmapGguf>>,
        mimi: Mimi,
        detok: Option<Detokenizer>,
        detok_pending: Vec<u8>,
    },
    Tiny {
        inner: TinyDuplexEngine,
    },
    #[cfg(feature = "cuda")]
    Cuda {
        fwd: moshi_backend_cuda::forward::CudaForward,
        mimi: Mimi,
        detok: Option<Detokenizer>,
        detok_pending: Vec<u8>,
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
            Engine::Cuda { .. } => "real-weights-cuda",
        }
    }
    /// Load real weights if GGUF+Mimi present in dir, else tiny.
    /// `MOSHI_REQUIRE_REAL=1` makes absence a hard error (GKE pods
    /// must never silently serve synthetic audio).
    pub fn load(cfg: &Config) -> Result<Self, String> {
        let gguf = cfg.model_dir.join("model.q8.gguf");
        let mimi_path = cfg.model_dir.join("mimi.safetensors");
        if gguf.exists() && mimi_path.exists() {
            #[cfg(feature = "cuda")]
            if cfg.backend == Backend::Cuda {
                use moshi_backend_cuda::forward::{
                    CudaForward, CudaForwardConfig, FrameSampling, GgufByteSource, QuantKind,
                };
                let file = MmapGguf::open(&gguf).map_err(|e| format!("gguf: {e}"))?;
                let mut sampling = FrameSampling::upstream();
                sampling.seed = cfg.seed as u32;
                let mut source = GgufByteSource::new(&file);
                let fwd = CudaForward::new(
                    0,
                    CudaForwardConfig::stock(QuantKind::Q8_0),
                    sampling,
                    &mut source,
                )
                .map_err(|e| format!("cuda forward: {e}"))?;
                let mimi = Mimi::load_safetensors(MimiConfig::v0_1(8), &mimi_path)
                    .map_err(|e| format!("mimi: {e}"))?;
                let tok = cfg.model_dir.join("tokenizer.model");
                let detok = if tok.exists() {
                    let bytes = std::fs::read(&tok).map_err(|e| e.to_string())?;
                    Some(Detokenizer::from_model_bytes(&bytes).map_err(|e| format!("tokenizer: {e}"))?)
                } else {
                    None
                };
                return Ok(Engine::Cuda { fwd, mimi, detok, detok_pending: Vec::new() });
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
            let tok = cfg.model_dir.join("tokenizer.model");
            let detok = if tok.exists() {
                let bytes = std::fs::read(&tok).map_err(|e| e.to_string())?;
                Some(Detokenizer::from_model_bytes(&bytes).map_err(|e| format!("tokenizer: {e}"))?)
            } else {
                None
            };
            Ok(Engine::Real {
                model,
                mimi,
                detok,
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
                mimi,
                detok_pending,
                ..
            } => {
                model.reset(seed);
                mimi.reset();
                detok_pending.clear();
            }
            Engine::Tiny { inner } => inner.reset(),
            #[cfg(feature = "cuda")]
            Engine::Cuda { fwd, mimi, detok_pending, .. } => {
                if let Err(e) = fwd.reset() {
                    log("cuda_reset_error", &[("error", &e.to_string())]);
                }
                mimi.reset();
                detok_pending.clear();
            }
        }
    }

    pub fn push_frame(&mut self, pcm: &[f32]) -> Result<FrameResult, String> {
        match self {
            Engine::Tiny { inner } => {
                let out = inner.push_frame(pcm);
                Ok(FrameResult {
                    pcm: out.pcm,
                    text_token: out.text_token,
                    text: String::new(),
                    audio_tokens: out.audio_tokens,
                })
            }
            #[cfg(feature = "cuda")]
            Engine::Cuda { fwd, mimi, detok, detok_pending } => {
                let user_tokens = mimi.encode_frame(pcm);
                let (out, aligned) = fwd.step(&user_tokens, false).map_err(|e| e.to_string())?;
                let (pcm_out, audio_tokens) = match &aligned {
                    Some(toks) => (mimi.decode_frame(toks), toks.clone()),
                    None => (vec![0.0; FRAME_SAMPLES], vec![2048; 8]),
                };
                let text = match (detok, out.text_token) {
                    (Some(d), t) if t != 3 => {
                        let mut s = StreamingDetokenizer::new(d);
                        s.set_pending(std::mem::take(detok_pending));
                        let text = s.push(t);
                        *detok_pending = s.take_pending();
                        text
                    }
                    _ => String::new(),
                };
                Ok(FrameResult {
                    pcm: pcm_out,
                    text_token: (out.text_token != 3).then_some(out.text_token),
                    text,
                    audio_tokens,
                })
            }
            Engine::Real {
                model,
                mimi,
                detok,
                detok_pending,
            } => {
                let user_tokens = mimi.encode_frame(pcm);
                let step = model.step(&user_tokens).map_err(|e| e.to_string())?;
                let (pcm_out, audio_tokens) = match &step.aligned_audio_tokens {
                    Some(toks) => (mimi.decode_frame(toks), toks.clone()),
                    // Delay line filling (first acoustic_delay frames):
                    // silence, tokens are pad.
                    None => (vec![0.0; FRAME_SAMPLES], vec![2048; 8]),
                };
                let text = match (detok, step.text_token) {
                    (Some(d), t) if t != 3 => {
                        let mut s = StreamingDetokenizer::new(d);
                        s.set_pending(std::mem::take(detok_pending));
                        let out = s.push(t);
                        *detok_pending = s.take_pending();
                        out
                    }
                    _ => String::new(),
                };
                Ok(FrameResult {
                    pcm: pcm_out,
                    text_token: (step.text_token != 3).then_some(step.text_token),
                    text,
                    audio_tokens,
                })
            }
        }
    }
}

// ---------------------------------------------------------------- server
pub struct Shared {
    pub cfg: Config,
    pub ready: AtomicBool,
    pub draining: AtomicBool,
    pub busy: AtomicBool,
    pub metrics: Metrics,
    pub engine_kind: Mutex<&'static str>,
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
    if cfg.auth_token.is_empty() {
        log("auth_disabled_warning", &[("detail", "AUTH_TOKEN empty")]);
    }
    ensure_weights(&cfg.model_dir)?;
    let mut engine = Engine::load(&cfg)?;
    // Warmup frame: readiness only after this succeeds.
    let t0 = Instant::now();
    engine.push_frame(&vec![0.0; FRAME_SAMPLES])?;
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
        metrics: Metrics::default(),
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
            let result = run_session(&mut stream, &mut reader, &headers, &shared, &engine);
            shared.busy.store(false, Ordering::SeqCst);
            result
        }
        _ => reply(&mut stream, 404, "text/plain", "not found\n"),
    }
}

fn run_session(
    stream: &mut TcpStream,
    reader: &mut BufReader<TcpStream>,
    headers: &[(String, String)],
    shared: &Arc<Shared>,
    engine: &Arc<Mutex<Engine>>,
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
    let hello = serde_json::json!({
        "type": "session", "engine": kind, "backend": format!("{:?}", shared.cfg.backend).to_lowercase(),
        "frame_samples": FRAME_SAMPLES, "sample_rate": 24000, "frame_ms": FRAME_MS,
        "max_session_secs": shared.cfg.max_session_secs,
        "realtime": false,
        "note": "cpu backend is functional, not realtime at 7B; tiny engine is synthetic, not speech"
    });
    ws::write_frame(stream, ws::OP_TEXT, hello.to_string().as_bytes())
        .map_err(|e| e.to_string())?;
    log("session_started", &[("engine", kind)]);
    let start = Instant::now();
    let cap = Duration::from_secs(shared.cfg.max_session_secs);
    let mut frames: u64 = 0;
    let mut engine = engine.lock().unwrap();
    engine.reset(shared.cfg.seed);
    let end_reason;
    loop {
        if start.elapsed() >= cap {
            end_reason = "session_cap";
            break;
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
                let _ = ws::write_frame(stream, ws::OP_CLOSE, &[]);
                end_reason = "client_close_frame";
                break;
            }
            ws::OP_PING => {
                ws::write_frame(stream, ws::OP_PONG, &frame.payload).map_err(|e| e.to_string())?;
            }
            ws::OP_BINARY => {
                shared.metrics.frames_in.fetch_add(1, Ordering::Relaxed);
                // Drop policy: if compute has fallen >2 frames behind
                // wall-clock session time, drop input rather than
                // growing latency unboundedly (counted in metrics).
                let expected_ms = frames * FRAME_MS;
                if start.elapsed().as_millis() as u64 > expected_ms + 3 * FRAME_MS && frames > 4 {
                    shared
                        .metrics
                        .frames_dropped
                        .fetch_add(1, Ordering::Relaxed);
                    frames += 1;
                    continue;
                }
                let pcm = pcm16_to_f32(&frame.payload);
                let t0 = Instant::now();
                let out = engine.push_frame(&pcm)?;
                shared
                    .metrics
                    .record_frame_ms(t0.elapsed().as_millis() as u64);
                if let Some(tok) = out.text_token {
                    let ev = serde_json::json!({"type":"text","token":tok,"text":out.text});
                    ws::write_frame(stream, ws::OP_TEXT, ev.to_string().as_bytes())
                        .map_err(|e| e.to_string())?;
                }
                ws::write_frame(stream, ws::OP_BINARY, &f32_to_pcm16(&out.pcm))
                    .map_err(|e| e.to_string())?;
                shared.metrics.frames_out.fetch_add(1, Ordering::Relaxed);
                frames += 1;
            }
            _ => {} // text control frames ignored for now
        }
    }
    let end = serde_json::json!({"type":"end","reason":end_reason,"frames":frames,
        "secs": start.elapsed().as_secs()});
    let _ = ws::write_frame(stream, ws::OP_TEXT, end.to_string().as_bytes());
    let _ = ws::write_frame(stream, ws::OP_CLOSE, &[]);
    log(
        "session_ended",
        &[("reason", end_reason), ("frames", &frames.to_string())],
    );
    Ok(())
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
        };
        let mut e = Engine::load(&cfg).unwrap();
        assert_eq!(e.kind(), "tiny-synthetic-not-speech");
        let out = e.push_frame(&vec![0.0; FRAME_SAMPLES]).unwrap();
        assert_eq!(out.pcm.len(), FRAME_SAMPLES);
    }
}
