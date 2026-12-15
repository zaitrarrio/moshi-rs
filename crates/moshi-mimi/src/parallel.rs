//! Minimal persistent thread pool for Mimi's per-frame kernels.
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
//! Determinism contract: [`parallel_for`] splits `0..n` into
//! contiguous chunks and each chunk is computed by exactly one
//! thread with the same inner accumulation order as the serial
//! code, so results are bitwise identical for any thread count.
//! Callers must keep that property (no cross-chunk reductions
//! except exact merges such as lexicographic min).
//!
//! Thread count: `MOSHI_MIMI_THREADS` env, else
//! `available_parallelism` capped at 8. [`set_threads`] overrides
//! at runtime (tests, server config); the pool grows on demand and
//! never shrinks. Concurrent dispatches from several codec
//! instances serialize on a dispatch lock (each still runs
//! internally parallel); nested dispatch from inside a chunk runs
//! serially instead of deadlocking.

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

static THREADS: AtomicUsize = AtomicUsize::new(0); // 0 = uninitialized

fn initial_threads() -> usize {
    if let Ok(v) = std::env::var("MOSHI_MIMI_THREADS") {
        if let Ok(n) = v.trim().parse::<usize>() {
            if n >= 1 {
                return n.min(MAX_THREADS);
            }
        }
    }
    std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
        .min(DEFAULT_CAP)
}

/// Current Mimi worker-thread count (including the calling thread).
pub fn threads() -> usize {
    let n = THREADS.load(Ordering::Relaxed);
    if n != 0 {
        return n;
    }
    let n = initial_threads();
    // Benign race: every initializer computes the same value.
    THREADS.store(n, Ordering::Relaxed);
    n
}

/// Override the thread count (1 = fully serial). Grows the pool if
/// needed. Intended for server config and parity tests.
pub fn set_threads(n: usize) {
    let n = n.clamp(1, MAX_THREADS);
    let pool = pool();
    let _guard = pool.dispatch_lock.lock().unwrap();
    THREADS.store(n, Ordering::Relaxed);
    pool.ensure_workers(n - 1);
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
    dispatch_lock: Mutex<()>,
    job: Mutex<Option<Job>>,
    wake: Condvar,
    generation: AtomicU64,
    remaining: AtomicUsize,
    panicked: AtomicBool,
    panic_payload: Mutex<Option<Box<dyn std::any::Any + Send>>>,
    workers: Mutex<usize>, // spawned worker count
}

static POOL: OnceLock<&'static Pool> = OnceLock::new();

fn pool() -> &'static Pool {
    POOL.get_or_init(|| {
        // Leaked: workers reference it for the process lifetime.
        Box::leak(Box::new(Pool {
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

thread_local! {
    static IN_CHUNK: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

impl Pool {
    fn ensure_workers(&self, want: usize) {
        let mut have = self.workers.lock().unwrap();
        while *have < want {
            let idx = *have; // worker idx runs chunk idx + 1
            *have += 1;
            let pool: &'static Pool = pool();
            std::thread::Builder::new()
                .name(format!("mimi-pool-{idx}"))
                .spawn(move || pool.worker_loop(idx))
                .expect("spawn mimi pool worker");
        }
    }

    fn worker_loop(&self, idx: usize) {
        let mut seen_gen = 0u64;
        loop {
            // Spin briefly: within a frame the next dispatch is
            // microseconds away. Then park.
            let mut spins = 0;
            while self.generation.load(Ordering::Acquire) == seen_gen {
                if spins < 200 {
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

/// Run `f(chunk_idx, lo, hi)` over contiguous chunks of `0..n`, in parallel
/// when `work` (caller's estimate, e.g. MACs or elements) reaches
/// `min_work` and more than one thread is configured; serially
/// otherwise. `f` must produce bitwise-identical per-element
/// results regardless of chunking.
pub fn parallel_for(
    n: usize,
    work: usize,
    min_work: usize,
    f: &(dyn Fn(usize, usize, usize) + Sync),
) {
    let t = threads();
    if t <= 1 || n <= 1 || work < min_work || IN_CHUNK.with(|c| c.get()) {
        f(0, 0, n);
        return;
    }
    let chunks = t.min(n);
    let pool = pool();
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
    let mut spins = 0u32;
    while pool.remaining.load(Ordering::Acquire) != 0 {
        std::hint::spin_loop();
        spins += 1;
        // Yield under oversubscription (shared host, LM thread):
        // pure spinning would starve the workers we wait for.
        if spins > 200 && spins.is_multiple_of(20) {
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
    fn parallel_for_covers_all() {
        let prev = threads();
        set_threads(4);
        let mut out = vec![0usize; 1000];
        let ptr = SyncMutPtr::new(&mut out);
        parallel_for(1000, usize::MAX, 1, &|_, lo, hi| {
            for i in lo..hi {
                // SAFETY: chunks are disjoint.
                unsafe { ptr.write(i, i * 2) };
            }
        });
        set_threads(prev);
        assert!(out.iter().enumerate().all(|(i, &v)| v == i * 2));
    }
}
