//! Frame-time summary statistics for bench drivers
//! (`examples/cuda_forward.rs --bench-frames`): mean / p50 / p95 /
//! max over per-frame wall-clock milliseconds. Pure functions, so
//! the percentile definition is unit-tested without a GPU.

/// Summary of a set of per-frame times in milliseconds.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FrameTimeStats {
    pub frames: usize,
    pub mean_ms: f64,
    pub min_ms: f64,
    pub p50_ms: f64,
    pub p95_ms: f64,
    pub max_ms: f64,
}

impl FrameTimeStats {
    /// One-line, grep-able rendering:
    /// `frames=N mean_ms=.. p50_ms=.. p95_ms=.. max_ms=.. min_ms=..`
    pub fn summary_line(&self) -> String {
        format!(
            "frames={} mean_ms={:.2} p50_ms={:.2} p95_ms={:.2} max_ms={:.2} min_ms={:.2}",
            self.frames, self.mean_ms, self.p50_ms, self.p95_ms, self.max_ms, self.min_ms
        )
    }
}

/// Summarize per-frame times. Percentiles are nearest-rank
/// (`ceil(p/100 * n)`, 1-based) over the sorted samples — with the
/// usual bench sizes (100 frames) p95 is the 95th smallest sample,
/// no interpolation. Returns `None` for an empty slice.
pub fn summarize_ms(times_ms: &[f64]) -> Option<FrameTimeStats> {
    if times_ms.is_empty() {
        return None;
    }
    let mut sorted = times_ms.to_vec();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let n = sorted.len();
    let nearest_rank = |p: f64| {
        let rank = ((p / 100.0) * n as f64).ceil() as usize;
        sorted[rank.clamp(1, n) - 1]
    };
    Some(FrameTimeStats {
        frames: n,
        mean_ms: times_ms.iter().sum::<f64>() / n as f64,
        min_ms: sorted[0],
        p50_ms: nearest_rank(50.0),
        p95_ms: nearest_rank(95.0),
        max_ms: sorted[n - 1],
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn summarize_empty_and_single() {
        assert_eq!(summarize_ms(&[]), None);
        let s = summarize_ms(&[42.0]).unwrap();
        assert_eq!(s.frames, 1);
        assert_eq!(s.mean_ms, 42.0);
        assert_eq!(s.p50_ms, 42.0);
        assert_eq!(s.p95_ms, 42.0);
        assert_eq!(s.max_ms, 42.0);
        assert_eq!(s.min_ms, 42.0);
    }

    #[test]
    fn summarize_nearest_rank_percentiles() {
        // 1..=100 ms shuffled deterministically (reverse): mean
        // 50.5, p50 = 50th smallest = 50, p95 = 95, max 100.
        let times: Vec<f64> = (1..=100).rev().map(|v| v as f64).collect();
        let s = summarize_ms(&times).unwrap();
        assert_eq!(s.frames, 100);
        assert_eq!(s.mean_ms, 50.5);
        assert_eq!(s.min_ms, 1.0);
        assert_eq!(s.p50_ms, 50.0);
        assert_eq!(s.p95_ms, 95.0);
        assert_eq!(s.max_ms, 100.0);
        assert_eq!(
            s.summary_line(),
            "frames=100 mean_ms=50.50 p50_ms=50.00 p95_ms=95.00 max_ms=100.00 min_ms=1.00"
        );
        // Small n: p95 is the max (ceil(0.95*3)=3).
        let s = summarize_ms(&[10.0, 30.0, 20.0]).unwrap();
        assert_eq!(s.p50_ms, 20.0);
        assert_eq!(s.p95_ms, 30.0);
    }
}
