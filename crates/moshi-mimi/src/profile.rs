//! Optional per-stage timing for the frame paths, enabled with
//! `MOSHI_MIMI_PROFILE=1`. When disabled the only cost is one
//! cached-bool check per stage. Counters are process-global
//! atomics (diagnostics only; concurrent codecs share them).

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::OnceLock;
use std::time::{Duration, Instant};

#[derive(Clone, Copy)]
pub enum Stage {
    EncSeanet = 0,
    EncTransformer = 1,
    EncDownsample = 2,
    EncRvq = 3,
    DecRvq = 4,
    DecUpsample = 5,
    DecTransformer = 6,
    DecSeanet = 7,
    EncRes = 8,
    EncDown = 9,
    DecUp = 10,
    DecRes = 11,
    DecInitFinal = 12,
    EncInitFinal = 13,
}

const NAMES: [&str; 14] = [
    "enc seanet",
    "enc transformer",
    "enc downsample",
    "enc rvq",
    "dec rvq",
    "dec upsample",
    "dec transformer",
    "dec seanet",
    "  enc res",
    "  enc down",
    "  dec up (convtr)",
    "  dec res",
    "  dec init+final",
    "  enc init+final",
];

static NANOS: [AtomicU64; 14] = [const { AtomicU64::new(0) }; 14];
static COUNTS: [AtomicU64; 14] = [const { AtomicU64::new(0) }; 14];

pub fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("MOSHI_MIMI_PROFILE").is_some_and(|v| v != "0"))
}

/// Time `f` under `stage` when profiling is on; plain call otherwise.
pub fn time<T>(stage: Stage, f: impl FnOnce() -> T) -> T {
    if !enabled() {
        return f();
    }
    let t0 = Instant::now();
    let out = f();
    record(stage, t0.elapsed());
    out
}

fn record(stage: Stage, dur: Duration) {
    NANOS[stage as usize].fetch_add(dur.as_nanos() as u64, Ordering::Relaxed);
    COUNTS[stage as usize].fetch_add(1, Ordering::Relaxed);
}

pub fn reset() {
    for i in 0..14 {
        NANOS[i].store(0, Ordering::Relaxed);
        COUNTS[i].store(0, Ordering::Relaxed);
    }
}

/// Mean ms per call per stage, or empty string when profiling is
/// off / nothing recorded.
pub fn report() -> String {
    if !enabled() {
        return String::new();
    }
    let mut s = String::from("profile (mean ms/call):\n");
    for i in 0..14 {
        let n = COUNTS[i].load(Ordering::Relaxed);
        if n > 0 {
            let mean_ms = NANOS[i].load(Ordering::Relaxed) as f64 / n as f64 / 1e6;
            s.push_str(&format!("  {:<16} {mean_ms:7.2} ms  (n={n})\n", NAMES[i]));
        }
    }
    s
}
