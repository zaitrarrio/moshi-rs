//! Minimal persistent thread pools for Mimi's per-frame kernels —
//! one pool per codec direction (encode, decode).
//!
//! Why hand-rolled: rayon is not in the workspace lockfile, and the
//! dispatch pattern here is many small, back-to-back parallel
//! sections per 80 ms frame (conv GEMMs, transformer matvecs, RVQ
//! search), where a spin-then-park pool beats both `thread::scope`
//! (spawn per op) and a pure condvar pool (futex wake per op).
//! Workers spin briefly after each job — the next dispatch in a
//! frame is microseconds away — then park on a condvar so an idle
//! codec burns no CPU between frames.
//!
//! Why two pools: the server pipeline runs decode of frame N on a
//! worker thread concurrently with encode+step of frame N+1 on the
//! session thread. With a single global pool, the dispatch lock
//! serialized the two directions' kernels against each other —
//! encode and decode alternated instead of overlapping, so the
//! frame paid roughly encode+decode CPU time on the critical path
//! even though cores sat idle. Each direction now has its own pool,
//! dispatch lock, and thread count, so an encode dispatch and a
//! decode dispatch proceed truly concurrently. Dispatches within
//! one direction (e.g. two sessions encoding at once) still
//! serialize on that direction's lock, as before.
//!
//! Routing: frame entry points (`encode_frame`/`decode_frame`,
//! one-shot variants) set a thread-local direction via
//! [`with_direction`]; [`parallel_for`] dispatches into that
//! direction's pool. Code running outside any frame defaults to
//! the encode pool. Nested dispatch from inside a chunk runs
//! serially instead of deadlocking.
//!
//! Determinism contract: [`parallel_for`] splits `0..n` into
//! contiguous chunks and each chunk is computed by exactly one
//! thread with the same inner accumulation order as the serial
//! code, so results are bitwise identical for any thread count in
//! either pool, concurrent or not. Callers must keep that property
//! (no cross-chunk reductions except exact merges such as
//! lexicographic min).
//!
//! Thread counts (each includes the calling thread, so a pool of
//! N occupies at most N cores while dispatching):
//! `MOSHI_MIMI_ENC_THREADS` / `MOSHI_MIMI_DEC_THREADS`, each
//! falling back to the legacy `MOSHI_MIMI_THREADS`, else a split
//! of `available_parallelism` between the two directions
//! (decode gets the odd core; each capped at 8) so the
//! no-config default cannot oversubscribe the host 8+8. NOTE the legacy variable
//! now sizes EACH direction: `MOSHI_MIMI_THREADS=7` alone means
//! 7 encode + 7 decode threads, which oversubscribes an 8-vCPU
//! host once both directions run concurrently — set the
//! per-direction variables so enc + dec (+ any non-Mimi thread
//! that must run concurrently, e.g. networking) fits the core
//! count. On the 8-vCPU L4 host the session thread is the encode
//! caller and also runs the LM step, so enc 3 + dec 4 = 7 leaves
//! a core spare; decode is sized larger because it also overlaps
//! the step, when the encode pool is idle.
//! [`set_encode_threads`]/[`set_decode_threads`] override at
//! runtime (tests, server config); [`set_threads`] sets both
//! (legacy). Pools grow on demand and never shrink.
//!
//! Spin: workers spin `MOSHI_MIMI_SPIN` iterations (default 200,
//! ~microseconds) waiting for the next dispatch before parking;
//! 0 parks immediately. The spin only bridges the gap between
//! back-to-back kernels inside a frame — after a frame's last
//! dispatch the waste is one spin window per worker, negligible
//! against an 80 ms frame — but with two pools plus the LM step
//! thread on few cores, spinning workers/dispatchers can steal
//! cycles from the other direction, so the knob exists for A/B
//! (try 0 / 50 / 200). The dispatching thread likewise yields
//! early while waiting for its last chunks so it does not starve
//! the other pool under oversubscription.

use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Condvar, Mutex, OnceLock};

/// Raw pointer wrapper for disjoint writes from parallel chunks.
/// The caller guarantees chunks touch disjoint elements.
pub struct SyncMutPtr<T>(pub *mut T);
// SAFETY: disjointness is the caller's contract, as documented.
unsafe impl<T> Send for SyncMutPtr<T> {}
unsafe impl<T> Sync for SyncMutPtr<T> {}

impl<T> SyncMutPtr<T> {
    pub fn new(slice: &mut [T]) -> Self {
        Self(slice.as_mut_ptr())
    }
    /// # Safety
    /// `i` must be in bounds and exclusively owned by this chunk.
    pub unsafe fn write(&self, i: usize, v: T) {
        *self.0.add(i) = v;
    }
    /// # Safety
    /// `range` must be in bounds and exclusively owned by this chunk.
    #[allow(clippy::mut_from_ref)] // disjointness is the safety contract
    pub unsafe fn slice_mut(&self, range: std::ops::Range<usize>) -> &mut [T] {
        std::slice::from_raw_parts_mut(self.0.add(range.start), range.len())
    }
}

const MAX_THREADS: usize = 64;
const DEFAULT_CAP: usize = 8;
const DEFAULT_SPIN: usize = 200;
const MAX_SPIN: usize = 1_000_000;

/// Codec direction, selecting which pool a dispatch runs on.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Direction {
    Encode,
    Decode,
}

impl Direction {
    fn label(self) -> &'static str {
        match self {
            Direction::Encode => "enc",
            Direction::Decode => "dec",
        }
    }
    fn env_var(self) -> &'static str {
        match self {
            Direction::Encode => "MOSHI_MIMI_ENC_THREADS",
            Direction::Decode => "MOSHI_MIMI_DEC_THREADS",
        }
    }
}

thread_local! {
    static CURRENT: std::cell::Cell<Direction> = const { std::cell::Cell::new(Direction::Encode) };
    static IN_CHUNK: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

pub(crate) fn current_direction() -> Direction {
    CURRENT.with(|c| c.get())
}

/// Run `f` with `dir` as this thread's dispatch direction,
/// restoring the previous direction afterwards (including on
/// panic). Frame entry points wrap their whole body in this.
pub(crate) fn with_direction<T>(dir: Direction, f: impl FnOnce() -> T) -> T {
    struct Restore(Direction);
    impl Drop for Restore {
        fn drop(&mut self) {
            CURRENT.with(|c| c.set(self.0));
        }
    }
    let prev = CURRENT.with(|c| c.replace(dir));
    let _restore = Restore(prev);
    f()
}

fn parse_count(v: Option<&str>) -> Option<usize> {
    let n: usize = v?.trim().parse().ok()?;
    (n >= 1).then(|| n.min(MAX_THREADS))
}

fn env_count(var: &str) -> Option<usize> {
    parse_count(std::env::var(var).ok().as_deref())
}

/// No-env default: split the cores between directions (decode
/// gets the odd core — it is the heavier direction and also
/// overlaps the LM step), each capped at [`DEFAULT_CAP`].
fn default_split(avail: usize, dir: Direction) -> usize {
    let enc = (avail / 2).max(1);
    let dec = avail.saturating_sub(enc).max(1);
    match dir {
        Direction::Encode => enc,
        Direction::Decode => dec,
    }
    .min(DEFAULT_CAP)
}

fn initial_threads(dir: Direction) -> usize {
    env_count(dir.env_var())
        .or_else(|| env_count("MOSHI_MIMI_THREADS"))
        .unwrap_or_else(|| {
            let avail = std::thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(1);
            default_split(avail, dir)
        })
}

fn parse_spin(v: Option<&str>) -> usize {
    v.and_then(|s| s.trim().parse::<usize>().ok())
        .map(|n| n.min(MAX_SPIN))
        .unwrap_or(DEFAULT_SPIN)
}

/// Worker spin iterations before parking (`MOSHI_MIMI_SPIN`,
/// default 200; read once). See module docs.
pub fn spin_iterations() -> usize {
    static SPIN: OnceLock<usize> = OnceLock::new();
    *SPIN.get_or_init(|| parse_spin(std::env::var("MOSHI_MIMI_SPIN").ok().as_deref()))
}

/// Current encode-pool thread count (including the calling thread).
pub fn encode_threads() -> usize {
    pool(Direction::Encode).count()
}

/// Current decode-pool thread count (including the calling thread).
pub fn decode_threads() -> usize {
    pool(Direction::Decode).count()
}

/// Thread count of the pool this thread would dispatch into right
/// now: the current frame direction's pool, or the encode pool
/// outside any frame. Legacy single-pool accessor — prefer
/// [`encode_threads`]/[`decode_threads`] for reporting.
pub fn threads() -> usize {
    pool(current_direction()).count()
}

/// Override the encode-pool thread count (1 = serial encode).
/// Grows the pool if needed. Intended for server config and
/// parity tests. Must not be called from inside a parallel chunk.
pub fn set_encode_threads(n: usize) {
    pool(Direction::Encode).set_count(n);
}

/// Override the decode-pool thread count (1 = serial decode).
/// See [`set_encode_threads`].
pub fn set_decode_threads(n: usize) {
    pool(Direction::Decode).set_count(n);
}

/// Override BOTH pools' thread counts (legacy single-pool API).
/// For pipelined use prefer the per-direction setters so
/// enc + dec fits the core count.
pub fn set_threads(n: usize) {
    set_encode_threads(n);
    set_decode_threads(n);
}

struct Job {
    // Lifetime-erased; valid until the dispatcher observes
    // `remaining == 0`, which it waits for before returning.
    f: *const (dyn Fn(usize, usize, usize) + Sync),
    n: usize,
    chunks: usize,
}
// SAFETY: see Job::f — the dispatcher outlives all workers' use.
unsafe impl Send for Job {}
unsafe impl Sync for Job {}

struct Pool {
    dir: Direction,
    count: AtomicUsize, // 0 = uninitialized (read env on first use)
    dispatch_lock: Mutex<()>,
    job: Mutex<Option<Job>>,
    wake: Condvar,
    generation: AtomicU64,
    remaining: AtomicUsize,
    panicked: AtomicBool,
    panic_payload: Mutex<Option<Box<dyn std::any::Any + Send>>>,
    workers: Mutex<usize>, // spawned worker count
}

static ENC_POOL: OnceLock<&'static Pool> = OnceLock::new();
static DEC_POOL: OnceLock<&'static Pool> = OnceLock::new();

fn pool(dir: Direction) -> &'static Pool {
    let cell = match dir {
        Direction::Encode => &ENC_POOL,
        Direction::Decode => &DEC_POOL,
    };
    cell.get_or_init(|| {
        // Leaked: workers reference it for the process lifetime.
        Box::leak(Box::new(Pool {
            dir,
            count: AtomicUsize::new(0),
            dispatch_lock: Mutex::new(()),
            job: Mutex::new(None),
            wake: Condvar::new(),
            generation: AtomicU64::new(0),
            remaining: AtomicUsize::new(0),
            panicked: AtomicBool::new(false),
            panic_payload: Mutex::new(None),
            workers: Mutex::new(0),
        }))
    })
}

impl Pool {
    fn count(&self) -> usize {
        let n = self.count.load(Ordering::Relaxed);
        if n != 0 {
            return n;
        }
        let n = initial_threads(self.dir);
        // Benign race: every initializer computes the same value.
        self.count.store(n, Ordering::Relaxed);
        n
    }

    fn set_count(&'static self, n: usize) {
        let n = n.clamp(1, MAX_THREADS);
        // Serialize against in-flight dispatches on THIS pool only;
        // the other direction is unaffected.
        let _guard = self.dispatch_lock.lock().unwrap();
        self.count.store(n, Ordering::Relaxed);
        self.ensure_workers(n - 1);
    }

    fn ensure_workers(&'static self, want: usize) {
        let mut have = self.workers.lock().unwrap();
        while *have < want {
            let idx = *have; // worker idx runs chunk idx + 1
            *have += 1;
            let pool: &'static Pool = self;
            std::thread::Builder::new()
                .name(format!("mimi-{}-{idx}", self.dir.label()))
                .spawn(move || pool.worker_loop(idx))
                .expect("spawn mimi pool worker");
        }
    }

    fn worker_loop(&self, idx: usize) {
        let spin = spin_iterations();
        let mut seen_gen = 0u64;
        loop {
            // Spin briefly: within a frame the next dispatch is
            // microseconds away. Then park.
            let mut spins = 0;
            while self.generation.load(Ordering::Acquire) == seen_gen {
                if spins < spin {
                    std::hint::spin_loop();
                    spins += 1;
                } else {
                    let guard = self.job.lock().unwrap();
                    if self.generation.load(Ordering::Acquire) == seen_gen {
                        drop(self.wake.wait(guard).unwrap());
                    }
                    spins = 0;
                }
            }
            seen_gen = self.generation.load(Ordering::Acquire);
            let job = {
                let guard = self.job.lock().unwrap();
                match &*guard {
                    Some(j) if idx + 1 < j.chunks => Some((j.f, j.n, j.chunks)),
                    _ => None,
                }
            };
            if let Some((f, n, chunks)) = job {
                let (lo, hi) = chunk_range(n, chunks, idx + 1);
                // SAFETY: dispatcher waits for remaining == 0.
                let f = unsafe { &*f };
                IN_CHUNK.with(|c| c.set(true));
                let r =
                    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| f(idx + 1, lo, hi)));
                IN_CHUNK.with(|c| c.set(false));
                if let Err(payload) = r {
                    *self.panic_payload.lock().unwrap() = Some(payload);
                    self.panicked.store(true, Ordering::Release);
                }
                self.remaining.fetch_sub(1, Ordering::AcqRel);
            }
        }
    }
}

fn chunk_range(n: usize, chunks: usize, idx: usize) -> (usize, usize) {
    let base = n / chunks;
    let rem = n % chunks;
    let lo = idx * base + idx.min(rem);
    let hi = lo + base + usize::from(idx < rem);
    (lo, hi)
}

/// Run `f(chunk_idx, lo, hi)` over contiguous chunks of `0..n`, in
/// parallel on the current direction's pool when `work` (caller's
/// estimate, e.g. MACs or elements) reaches `min_work` and that
/// pool has more than one thread; serially otherwise. `f` must
/// produce bitwise-identical per-element results regardless of
/// chunking.
pub fn parallel_for(
    n: usize,
    work: usize,
    min_work: usize,
    f: &(dyn Fn(usize, usize, usize) + Sync),
) {
    let pool = pool(current_direction());
    let t = pool.count();
    if t <= 1 || n <= 1 || work < min_work || IN_CHUNK.with(|c| c.get()) {
        f(0, 0, n);
        return;
    }
    let chunks = t.min(n);
    let _guard = pool.dispatch_lock.lock().unwrap();
    pool.ensure_workers(chunks - 1);
    {
        let mut job = pool.job.lock().unwrap();
        *job = Some(Job {
            // SAFETY: lifetime erased; dispatcher waits for all
            // workers before `f` can go out of scope.
            f: unsafe {
                std::mem::transmute::<
                    &(dyn Fn(usize, usize, usize) + Sync),
                    *const (dyn Fn(usize, usize, usize) + Sync),
                >(f)
            },
            n,
            chunks,
        });
    }
    pool.remaining.store(chunks - 1, Ordering::Release);
    // Bump + notify under the job lock: a worker that just checked
    // the generation and is about to park must not miss the wakeup
    // (lost-wakeup hang observed on the L4 host at threads=2 and 7,
    // while 4 happened to win the race).
    {
        let _job = pool.job.lock().unwrap();
        pool.generation.fetch_add(1, Ordering::AcqRel);
        pool.wake.notify_all();
    }
    let (lo, hi) = chunk_range(n, chunks, 0);
    IN_CHUNK.with(|c| c.set(true));
    let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| f(0, lo, hi)));
    IN_CHUNK.with(|c| c.set(false));
    // Wait for the workers' chunks. Yield early (and immediately
    // when spin is configured to 0): under oversubscription —
    // both pools plus the LM step thread on few cores — a spinning
    // dispatcher steals a core from the other direction's workers
    // or the step, inflating exactly the tail we are shaving.
    let yield_after = spin_iterations().min(64) as u32;
    let mut spins = 0u32;
    while pool.remaining.load(Ordering::Acquire) != 0 {
        std::hint::spin_loop();
        spins += 1;
        if spins > yield_after && spins.is_multiple_of(16) {
            std::thread::yield_now();
        }
    }
    *pool.job.lock().unwrap() = None;
    if let Err(payload) = r {
        std::panic::resume_unwind(payload);
    }
    if pool.panicked.swap(false, Ordering::AcqRel) {
        if let Some(payload) = pool.panic_payload.lock().unwrap().take() {
            std::panic::resume_unwind(payload);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Pool thread counts are process-global; tests that mutate
    /// them must not run concurrently with each other.
    static TEST_LOCK: Mutex<()> = Mutex::new(());

    fn test_guard() -> std::sync::MutexGuard<'static, ()> {
        TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner())
    }

    #[test]
    fn chunk_ranges_tile() {
        for n in [0, 1, 5, 100, 2048] {
            for chunks in 1..=8usize {
                let mut at = 0;
                for idx in 0..chunks {
                    let (lo, hi) = chunk_range(n, chunks, idx);
                    assert_eq!(lo, at, "n={n} chunks={chunks} idx={idx}");
                    at = hi;
                }
                assert_eq!(at, n);
            }
        }
    }

    #[test]
    fn env_value_parsing() {
        assert_eq!(parse_count(None), None);
        assert_eq!(parse_count(Some("")), None);
        assert_eq!(parse_count(Some("0")), None);
        assert_eq!(parse_count(Some("-2")), None);
        assert_eq!(parse_count(Some(" 3 ")), Some(3));
        assert_eq!(parse_count(Some("9999")), Some(MAX_THREADS));
        assert_eq!(parse_spin(None), DEFAULT_SPIN);
        assert_eq!(parse_spin(Some("junk")), DEFAULT_SPIN);
        assert_eq!(parse_spin(Some("0")), 0);
        assert_eq!(parse_spin(Some("50")), 50);
        assert_eq!(parse_spin(Some("99999999")), MAX_SPIN);
        // No-env default splits cores, decode gets the odd one.
        assert_eq!(default_split(8, Direction::Encode), 4);
        assert_eq!(default_split(8, Direction::Decode), 4);
        assert_eq!(default_split(7, Direction::Encode), 3);
        assert_eq!(default_split(7, Direction::Decode), 4);
        assert_eq!(default_split(4, Direction::Encode), 2);
        assert_eq!(default_split(4, Direction::Decode), 2);
        assert_eq!(default_split(1, Direction::Encode), 1);
        assert_eq!(default_split(1, Direction::Decode), 1);
        assert_eq!(default_split(64, Direction::Decode), DEFAULT_CAP);
    }

    #[test]
    fn parallel_for_covers_all() {
        let _guard = test_guard();
        let (prev_enc, prev_dec) = (encode_threads(), decode_threads());
        set_threads(4);
        let mut out = vec![0usize; 1000];
        let ptr = SyncMutPtr::new(&mut out);
        parallel_for(1000, usize::MAX, 1, &|_, lo, hi| {
            for i in lo..hi {
                // SAFETY: chunks are disjoint.
                unsafe { ptr.write(i, i * 2) };
            }
        });
        set_encode_threads(prev_enc);
        set_decode_threads(prev_dec);
        assert!(out.iter().enumerate().all(|(i, &v)| v == i * 2));
    }

    /// Encode and decode dispatches must overlap in time, not
    /// serialize on a shared lock: chunk 0 of each direction waits
    /// (bounded) until chunk 0 of the other direction is also
    /// inside its closure. Under the old single-pool design the
    /// first dispatch would time out before the second could
    /// start. Outputs must also be fully covered at asymmetric
    /// pool sizes.
    #[test]
    fn enc_dec_dispatches_overlap() {
        let _guard = test_guard();
        let (prev_enc, prev_dec) = (encode_threads(), decode_threads());
        set_encode_threads(3);
        set_decode_threads(2);

        let enc_inside = AtomicBool::new(false);
        let dec_inside = AtomicBool::new(false);
        let enc_saw_dec = AtomicBool::new(false);
        let dec_saw_enc = AtomicBool::new(false);
        let mut enc_out = vec![0usize; 1000];
        let mut dec_out = vec![0usize; 1000];
        // Raw pointers so each scoped thread can fill its own vec
        // through parallel chunks (disjoint per chunk, as usual).
        let enc_ptr = SyncMutPtr::new(&mut enc_out);
        let dec_ptr = SyncMutPtr::new(&mut dec_out);

        let wait_for = |flag: &AtomicBool| -> bool {
            let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
            while !flag.load(Ordering::Acquire) {
                if std::time::Instant::now() >= deadline {
                    return false;
                }
                std::thread::sleep(std::time::Duration::from_micros(100));
            }
            true
        };

        std::thread::scope(|s| {
            s.spawn(|| {
                with_direction(Direction::Encode, || {
                    parallel_for(1000, usize::MAX, 1, &|chunk, lo, hi| {
                        if chunk == 0 {
                            enc_inside.store(true, Ordering::Release);
                            enc_saw_dec.store(wait_for(&dec_inside), Ordering::Release);
                        }
                        for i in lo..hi {
                            // SAFETY: chunks are disjoint.
                            unsafe { enc_ptr.write(i, i * 2) };
                        }
                    });
                });
            });
            s.spawn(|| {
                with_direction(Direction::Decode, || {
                    parallel_for(1000, usize::MAX, 1, &|chunk, lo, hi| {
                        if chunk == 0 {
                            dec_inside.store(true, Ordering::Release);
                            dec_saw_enc.store(wait_for(&enc_inside), Ordering::Release);
                        }
                        for i in lo..hi {
                            // SAFETY: chunks are disjoint.
                            unsafe { dec_ptr.write(i, i * 3) };
                        }
                    });
                });
            });
        });

        set_encode_threads(prev_enc);
        set_decode_threads(prev_dec);
        assert!(
            enc_saw_dec.load(Ordering::Acquire) && dec_saw_enc.load(Ordering::Acquire),
            "encode/decode dispatches did not overlap (cross-direction serialization?)"
        );
        assert!(enc_out.iter().enumerate().all(|(i, &v)| v == i * 2));
        assert!(dec_out.iter().enumerate().all(|(i, &v)| v == i * 3));
    }

    /// Direction is thread-local and restored after nesting/panic,
    /// so a decode frame on the session thread (non-pipelined)
    /// cannot leak its routing into the next encode.
    #[test]
    fn direction_routing_restores() {
        assert_eq!(current_direction(), Direction::Encode);
        with_direction(Direction::Decode, || {
            assert_eq!(current_direction(), Direction::Decode);
            with_direction(Direction::Encode, || {
                assert_eq!(current_direction(), Direction::Encode);
            });
            assert_eq!(current_direction(), Direction::Decode);
        });
        assert_eq!(current_direction(), Direction::Encode);
        let r = std::panic::catch_unwind(|| {
            with_direction(Direction::Decode, || panic!("boom"));
        });
        assert!(r.is_err());
        assert_eq!(current_direction(), Direction::Encode);
    }
}
