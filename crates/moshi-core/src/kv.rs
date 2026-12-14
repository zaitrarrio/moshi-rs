//! Per-layer KV ring cache for streaming decode.
//!
//! Each layer owns a `context`-slot ring of K and V vectors
//! (`kv_dim` each, typically `num_heads * head_dim`), allocated lazily
//! slot-by-slot as positions arrive: a full Moshika temporal cache is
//! 32 layers x 3001 slots x 4096 x 2 x 4 B = 3.15 GB f32, and
//! preallocating it would OOM small machines before frame 0. Pushing past the
//! context overwrites the oldest slot — a sliding window, which is how
//! Moshi's 3000-frame (4-minute) temporal context behaves in streaming.
//! Positions are monotonic per layer and never reused, so RoPE phases
//! and attention order stay correct after wrap.

/// Ring KV cache for all layers of one transformer stack.
///
/// With `f16_storage` set, pushed K/V values are rounded through
/// IEEE binary16 (`f16_to_f32(f32_to_f16(x))`) before storage. That
/// models the GPU f16 KV buffers exactly (values are stored as f16
/// bit patterns and decoded back to f32 on read) while keeping this
/// CPU cache's f32 layout, so the CPU forward stays a faithful oracle
/// for the f16-KV GPU path. Rounding error is at most half an f16 ulp:
/// relative error <= 2^-11 for normal-range values, absolute error
/// <= 2^-25 near zero (subnormal step 2^-24).
#[derive(Debug, Clone)]
pub struct KvRingCache {
    num_layers: usize,
    context: usize,
    kv_dim: usize,
    /// `[layer][slot * kv_dim ..]` flattened.
    keys: Vec<Vec<f32>>,
    values: Vec<Vec<f32>>,
    /// Total pushes per layer (== next position to assign).
    pushed: Vec<usize>,
    f16_storage: bool,
}

impl KvRingCache {
    pub fn new(num_layers: usize, context: usize, kv_dim: usize) -> Self {
        Self::with_f16_storage(num_layers, context, kv_dim, false)
    }

    pub fn with_f16_storage(
        num_layers: usize,
        context: usize,
        kv_dim: usize,
        f16_storage: bool,
    ) -> Self {
        assert!(context > 0 && kv_dim > 0);
        Self {
            num_layers,
            context,
            kv_dim,
            // Lazy: grows to min(pushed, context) slots per layer.
            keys: vec![Vec::new(); num_layers],
            values: vec![Vec::new(); num_layers],
            pushed: vec![0; num_layers],
            f16_storage,
        }
    }

    pub fn f16_storage(&self) -> bool {
        self.f16_storage
    }

    /// Bytes the cache occupies on GPU: 2 B/elem with f16 storage,
    /// 4 B/elem f32. (This CPU struct always holds f32; the count is
    /// for upload planning.)
    pub fn storage_bytes(&self) -> u64 {
        let elems = self.num_layers as u64 * 2 * self.context as u64 * self.kv_dim as u64;
        elems * if self.f16_storage { 2 } else { 4 }
    }

    pub fn num_layers(&self) -> usize {
        self.num_layers
    }

    pub fn context(&self) -> usize {
        self.context
    }

    pub fn kv_dim(&self) -> usize {
        self.kv_dim
    }

    /// Number of live entries in `layer` (<= context).
    pub fn len(&self, layer: usize) -> usize {
        self.pushed[layer].min(self.context)
    }

    pub fn is_empty(&self, layer: usize) -> bool {
        self.pushed[layer] == 0
    }

    /// Next position that will be assigned in `layer`.
    pub fn next_position(&self, layer: usize) -> usize {
        self.pushed[layer]
    }

    /// Push one position's K/V into `layer`; returns its position.
    /// The caller applies RoPE to K (and Q) before pushing.
    ///
    /// # Panics
    /// On layer out of range or wrong vector lengths.
    pub fn push(&mut self, layer: usize, k: &[f32], v: &[f32]) -> usize {
        assert_eq!(k.len(), self.kv_dim, "K length");
        assert_eq!(v.len(), self.kv_dim, "V length");
        let pos = self.pushed[layer];
        let slot = pos % self.context;
        let range = slot * self.kv_dim..(slot + 1) * self.kv_dim;
        if range.end > self.keys[layer].len() {
            self.keys[layer].resize(range.end, 0.0);
            self.values[layer].resize(range.end, 0.0);
        }
        if self.f16_storage {
            for (dst, &src) in self.keys[layer][range.clone()].iter_mut().zip(k) {
                *dst = crate::quant::f16_to_f32(crate::quant::f32_to_f16(src));
            }
            for (dst, &src) in self.values[layer][range].iter_mut().zip(v) {
                *dst = crate::quant::f16_to_f32(crate::quant::f32_to_f16(src));
            }
        } else {
            self.keys[layer][range.clone()].copy_from_slice(k);
            self.values[layer][range].copy_from_slice(v);
        }
        self.pushed[layer] += 1;
        pos
    }

    /// Live entries of `layer` in attention order (oldest to newest):
    /// `(position, key, value)`. After wrap, positions are the most
    /// recent `context` values, still ascending.
    pub fn iter(&self, layer: usize) -> Vec<(usize, &[f32], &[f32])> {
        let n = self.len(layer);
        let start = self.pushed[layer] - n;
        (0..n)
            .map(|i| {
                let pos = start + i;
                let slot = pos % self.context;
                let range = slot * self.kv_dim..(slot + 1) * self.kv_dim;
                (
                    pos,
                    &self.keys[layer][range.clone()],
                    &self.values[layer][range],
                )
            })
            .collect()
    }

    /// Bytes currently allocated for K+V storage (lazy growth means
    /// this tracks live entries, capped at the full ring size).
    pub fn allocated_bytes(&self) -> usize {
        self.keys
            .iter()
            .chain(&self.values)
            .map(|v| v.len() * 4)
            .sum()
    }

    pub fn clear(&mut self) {
        for p in self.pushed.iter_mut() {
            *p = 0;
        }
        // Slots are fully overwritten before being read again (len gates
        // reads), so no need to zero the buffers.
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn push_and_iter_order() {
        let mut kv = KvRingCache::new(2, 4, 2);
        assert!(kv.is_empty(0));
        assert_eq!(kv.push(0, &[1.0, 0.0], &[10.0, 0.0]), 0);
        assert_eq!(kv.push(0, &[0.0, 1.0], &[0.0, 20.0]), 1);
        let entries = kv.iter(0);
        assert_eq!(entries.len(), 2);
        assert_eq!(entries[0].0, 0);
        assert_eq!(entries[0].1, &[1.0, 0.0]);
        assert_eq!(entries[1].2, &[0.0, 20.0]);
        // Layers are independent.
        assert!(kv.is_empty(1));
        assert_eq!(kv.next_position(0), 2);
    }

    #[test]
    fn wrap_overwrites_oldest_keeps_order() {
        let mut kv = KvRingCache::new(1, 3, 1);
        for i in 0..7 {
            assert_eq!(kv.push(0, &[i as f32], &[100.0 + i as f32]), i);
        }
        assert_eq!(kv.len(0), 3);
        let entries = kv.iter(0);
        let positions: Vec<usize> = entries.iter().map(|e| e.0).collect();
        assert_eq!(positions, vec![4, 5, 6]);
        assert_eq!(entries[0].1, &[4.0]);
        assert_eq!(entries[2].2, &[106.0]);
    }

    #[test]
    fn f16_storage_rounds_on_push_with_bounded_error() {
        let mut kv = KvRingCache::with_f16_storage(1, 4, 4, true);
        assert!(kv.f16_storage());
        assert_eq!(kv.storage_bytes(), 2 * 4 * 4 * 2);
        let k = [1.0, 0.1, -3.25, 1e-6];
        let v = [100.0, -0.333, 2.5, 0.0];
        kv.push(0, &k, &v);
        let entries = kv.iter(0);
        for (stored, orig) in entries[0]
            .1
            .iter()
            .zip(&k)
            .chain(entries[0].2.iter().zip(&v))
        {
            // Stored value is exactly the f16 roundtrip...
            assert_eq!(
                *stored,
                crate::quant::f16_to_f32(crate::quant::f32_to_f16(*orig))
            );
            // ...within half an f16 ulp: rel <= 2^-11 (normal range),
            // abs <= 2^-25 near zero.
            let err = (stored - orig).abs();
            assert!(
                err <= orig.abs() * 2f32.powi(-11) + 2f32.powi(-25),
                "{orig} -> {stored} err {err}"
            );
        }
        // Exactly-representable values survive untouched.
        assert_eq!(entries[0].1[0], 1.0);
        assert_eq!(entries[0].2[2], 2.5);
        // f32 cache reports 4 B/elem and stores verbatim.
        let mut kv32 = KvRingCache::new(1, 4, 4);
        assert_eq!(kv32.storage_bytes(), 2 * 4 * 4 * 4);
        kv32.push(0, &k, &v);
        assert_eq!(kv32.iter(0)[0].1, &k);
    }

    #[test]
    fn clear_resets_positions() {
        let mut kv = KvRingCache::new(1, 2, 1);
        kv.push(0, &[1.0], &[1.0]);
        kv.push(0, &[2.0], &[2.0]);
        kv.clear();
        assert!(kv.is_empty(0));
        assert_eq!(kv.push(0, &[9.0], &[9.0]), 0);
        assert_eq!(kv.iter(0)[0].1, &[9.0]);
    }
}
