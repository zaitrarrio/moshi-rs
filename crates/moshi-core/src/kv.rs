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
//!
//! **Pinned prefix slots** (expressive style conditioning): after
//! [`KvRingCache::set_pinned`]`(n)` — called before any push — the
//! first `n` positions occupy slots `0..n` and are never overwritten;
//! live positions ring through the remaining `context - n` slots.
//! Total attended entries stay `<= context`, so a pinned session has
//! the same attention length (and ring geometry) as an unpinned one
//! at a full ring; the live window is what shrinks. A mid-session
//! style switch injects a fresh prefix as live frames and then
//! [`KvRingCache::repin_last`] copies those frames' K/V over the
//! pinned slots, so the *new* style is the one that survives wrap
//! (the injected frames also remain in the live ring until they age
//! out — duplicate attendance of the same K/V, harmless to softmax).
//! Pinned keys keep the RoPE phase of the position they were pushed
//! at, so their relative distance to the query grows past the trained
//! context in a long session; that is the PersonaPlex attention-sink
//! arrangement and is a model-quality question for the trained
//! weights, not something the cache can fix by re-roping stored keys.
//!
//! Session length therefore does not drive KV memory: a 30-minute
//! session is 22,500 steps at 12.5 Hz, but the stock temporal ring
//! still holds only `context + 1 = 3001` slots and overwrites the
//! oldest frame thereafter. See `docs/KV-SIZING.md` for the exact
//! byte table (including the hypothetical 22,500-slot full-retention
//! row) and the quality caveat for windows below the trained context.

/// Packed storage format a KV cache models.
///
/// This CPU cache always *holds* f32 values (see
/// [`KvRingCache::allocated_bytes`]); the storage mode decides how
/// pushed values are rounded before storage, so the CPU forward is a
/// faithful oracle for a packed GPU/backend buffer, and what
/// [`KvRingCache::storage_bytes`] reports for upload planning. The
/// rounding itself does not shrink this struct's CPU allocation —
/// realising the saving requires a packed backend buffer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum KvStorage {
    /// Verbatim f32, 4 B/elem. The default; historical behaviour.
    #[default]
    F32,
    /// IEEE binary16, 2 B/elem: pushed values are rounded through
    /// `f16_to_f32(f32_to_f16(x))`. Error is at most half an f16
    /// ulp: relative error <= 2^-11 for normal-range values,
    /// absolute error <= 2^-25 near zero (subnormal step 2^-24).
    F16,
    /// 8-bit symmetric per-vector quantization, 1 B/elem plus one
    /// f32 scale per vector (see [`KvStorage::scale_bytes_per_vector`]).
    ///
    /// Each pushed K vector and each pushed V vector is quantized
    /// independently (per layer, per slot): with
    /// `scale = absmax / 127`, each element round-trips as
    /// `round(x / scale).clamp(-127, 127) * scale` (round half away
    /// from zero). The absolute error of every element is at most
    /// `scale / 2 = absmax / 254` (~0.394% of the vector's largest
    /// magnitude), up to a few f32 ulps from the scale arithmetic
    /// itself. That is an absolute bound relative to the vector's
    /// outlier, not a per-element relative bound: small elements in
    /// a vector with one large element are represented coarsely.
    /// An all-zero vector round-trips exactly; a vector containing a
    /// non-finite value is stored verbatim (degenerate input, no
    /// meaningful scale).
    Q8,
}

impl KvStorage {
    /// Packed bytes per K/V element, excluding scale overhead.
    pub fn bytes_per_elem(self) -> u64 {
        match self {
            KvStorage::F32 => 4,
            KvStorage::F16 => 2,
            KvStorage::Q8 => 1,
        }
    }

    /// Extra packed bytes stored per K or V vector. Only Q8 has any:
    /// one f32 `absmax / 127` scale per vector. At the stock
    /// `kv_dim = 4096` that is 4 B per 4096 payload bytes (~0.098%
    /// overhead); it dominates only for toy dimensions.
    pub fn scale_bytes_per_vector(self) -> u64 {
        match self {
            KvStorage::F32 | KvStorage::F16 => 0,
            KvStorage::Q8 => 4,
        }
    }
}

/// One row of a KV sizing table: exact packed bytes for one
/// `(window, storage)` pair. `window` is ring slots retained.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KvSizingRow {
    pub window: usize,
    pub storage: KvStorage,
    /// `num_layers * window * kv_dim * 2 (K+V) * bytes_per_elem`.
    pub payload_bytes: u64,
    /// Q8 scale overhead:
    /// `num_layers * window * 2 (K and V vectors) * 4 B`; else 0.
    pub scale_bytes: u64,
    /// `payload_bytes + scale_bytes`.
    pub total_bytes: u64,
}

/// Exact packed KV bytes for `num_layers` layers retaining `window`
/// ring slots of `kv_dim`-wide K and V vectors:
/// `num_layers * window * kv_dim * 2 * bytes_per_elem`, plus Q8's
/// per-vector f32 scales. This is the full-ring size; lazy
/// allocation reaches it only once `window` frames have been pushed
/// and never exceeds it, however long the session runs.
pub fn sizing_row(
    num_layers: usize,
    window: usize,
    kv_dim: usize,
    storage: KvStorage,
) -> KvSizingRow {
    let vectors = num_layers as u64 * window as u64 * 2; // K and V
    let payload_bytes = vectors * kv_dim as u64 * storage.bytes_per_elem();
    let scale_bytes = vectors * storage.scale_bytes_per_vector();
    KvSizingRow {
        window,
        storage,
        payload_bytes,
        scale_bytes,
        total_bytes: payload_bytes + scale_bytes,
    }
}

/// [`sizing_row`]'s total, for callers that only need the byte count.
pub fn sizing_bytes(num_layers: usize, window: usize, kv_dim: usize, storage: KvStorage) -> u64 {
    sizing_row(num_layers, window, kv_dim, storage).total_bytes
}

/// Sizing table for `windows` x `[F32, F16, Q8]`, window-major.
pub fn sizing_table(num_layers: usize, kv_dim: usize, windows: &[usize]) -> Vec<KvSizingRow> {
    windows
        .iter()
        .flat_map(|&window| {
            [KvStorage::F32, KvStorage::F16, KvStorage::Q8]
                .into_iter()
                .map(move |storage| sizing_row(num_layers, window, kv_dim, storage))
        })
        .collect()
}

/// Stock Moshika/Moshiko temporal sizing (32 layers, `kv_dim` 4096)
/// at the windows tabulated in `docs/KV-SIZING.md`: 22,500 slots
/// (30 min at 12.5 Hz, hypothetical full retention — the ring caps
/// at 3001), the full 3001-slot ring, and the 2048/1024/512
/// reduced windows.
pub fn stock_sizing_table() -> Vec<KvSizingRow> {
    sizing_table(32, 4096, &[22_500, 3001, 2048, 1024, 512])
}

/// Q8 round-trip of one vector into `dst` (same length as `src`):
/// per-vector symmetric `absmax / 127` quantization, decoded back
/// to f32. See [`KvStorage::Q8`] for the error bound.
fn q8_roundtrip(dst: &mut [f32], src: &[f32]) {
    debug_assert_eq!(dst.len(), src.len());
    if src.iter().any(|x| !x.is_finite()) {
        dst.copy_from_slice(src);
        return;
    }
    let absmax = src.iter().fold(0.0f32, |m, &x| m.max(x.abs()));
    if absmax == 0.0 {
        dst.fill(0.0);
        return;
    }
    let scale = absmax / 127.0;
    for (d, &x) in dst.iter_mut().zip(src) {
        *d = (x / scale).round().clamp(-127.0, 127.0) * scale;
    }
}

/// Ring KV cache for all layers of one transformer stack.
///
/// Pushed K/V values are rounded according to the cache's
/// [`KvStorage`] mode before storage (verbatim for
/// [`KvStorage::F32`]), modelling the packed backend buffers while
/// keeping this CPU cache's f32 layout.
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
    storage: KvStorage,
    /// Pinned prefix slots (`0` = plain ring, historical behaviour).
    pinned: usize,
    /// Position each pinned slot's K/V was pushed at (length
    /// `pinned` once set; updated by `repin_last`).
    pinned_positions: Vec<usize>,
}

impl KvRingCache {
    pub fn new(num_layers: usize, context: usize, kv_dim: usize) -> Self {
        Self::with_storage(num_layers, context, kv_dim, KvStorage::F32)
    }

    /// Compatibility constructor for the original f16 bool:
    /// `true` is [`KvStorage::F16`], `false` is [`KvStorage::F32`].
    pub fn with_f16_storage(
        num_layers: usize,
        context: usize,
        kv_dim: usize,
        f16_storage: bool,
    ) -> Self {
        Self::with_storage(
            num_layers,
            context,
            kv_dim,
            if f16_storage {
                KvStorage::F16
            } else {
                KvStorage::F32
            },
        )
    }

    pub fn with_storage(
        num_layers: usize,
        context: usize,
        kv_dim: usize,
        storage: KvStorage,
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
            storage,
            pinned: 0,
            pinned_positions: Vec::new(),
        }
    }

    pub fn storage(&self) -> KvStorage {
        self.storage
    }

    /// Reserve the first `n` slots for a pinned prefix (see module
    /// docs). Must be called before any push — the slot mapping of
    /// already-pushed live entries would change under them.
    ///
    /// # Panics
    /// If any layer has pushed, or `n >= context` (at least one live
    /// slot must remain).
    pub fn set_pinned(&mut self, n: usize) {
        assert!(
            self.pushed.iter().all(|&p| p == 0),
            "set_pinned after pushes would remap live slots"
        );
        assert!(n < self.context, "pinned {n} must leave a live slot");
        self.pinned = n;
        self.pinned_positions = (0..n).collect();
    }

    /// Pinned prefix slots currently reserved (0 = plain ring).
    pub fn pinned(&self) -> usize {
        self.pinned
    }

    /// Positions the pinned slots' K/V were pushed at, slot order.
    pub fn pinned_positions(&self) -> &[usize] {
        &self.pinned_positions
    }

    /// Ring slot a position is stored in. Pinned positions
    /// (`pos < pinned`, only reachable for the initial prefix) take
    /// their own slot; live positions ring through
    /// `pinned..context`. With `pinned == 0` this is `pos % context`,
    /// the historical mapping. The CUDA kernels mirror this mapping
    /// (`moshi_ring_slot` in `kernels::CUDA_COMMON`, host scalars in
    /// `forward::FrameScalars`).
    pub fn slot_for(&self, pos: usize) -> usize {
        if self.pinned == 0 {
            pos % self.context
        } else if pos < self.pinned {
            pos
        } else {
            self.pinned + (pos - self.pinned) % (self.context - self.pinned)
        }
    }

    /// Copy the most recent `pinned` live frames' K/V (every layer)
    /// over the pinned slots: the mid-session style-switch repin.
    /// The caller injects the new prefix as exactly `pinned` forced
    /// frames immediately before calling this, so the last `pinned`
    /// positions are the new prefix. Source slots are all
    /// `>= pinned` and destination slots `< pinned`, so the copy
    /// never overlaps itself.
    ///
    /// # Panics
    /// If no prefix is pinned, or fewer than `pinned` live frames
    /// have been pushed on some layer.
    pub fn repin_last(&mut self) {
        assert!(self.pinned > 0, "repin_last with no pinned prefix");
        let n = self.pinned;
        for layer in 0..self.num_layers {
            let pushed = self.pushed[layer];
            assert!(
                pushed >= 2 * n,
                "repin_last: layer {layer} pushed {pushed} < pinned+injected {}",
                2 * n
            );
            for i in 0..n {
                let src_pos = pushed - n + i;
                let src = self.slot_for(src_pos) * self.kv_dim;
                let dst = i * self.kv_dim;
                self.keys[layer].copy_within(src..src + self.kv_dim, dst);
                self.values[layer].copy_within(src..src + self.kv_dim, dst);
            }
        }
        let pushed = self.pushed[0];
        self.pinned_positions = (pushed - n..pushed).collect();
    }

    /// Copy live frames at positions `start_pos..start_pos+pinned`
    /// over the pinned slots (delayed switch repin, called just
    /// before those frames would evict from the live ring).
    /// Immediate repin at injection time duplicates the prefix in
    /// attention (pinned + live copies) and degenerates/silences
    /// the session; delaying until eviction keeps a single copy
    /// for almost the whole live window.
    pub fn repin_from(&mut self, start_pos: usize) {
        assert!(self.pinned > 0, "repin_from with no pinned prefix");
        let n = self.pinned;
        for layer in 0..self.num_layers {
            for i in 0..n {
                let src = self.slot_for(start_pos + i) * self.kv_dim;
                let dst = i * self.kv_dim;
                self.keys[layer].copy_within(src..src + self.kv_dim, dst);
                self.values[layer].copy_within(src..src + self.kv_dim, dst);
            }
        }
        self.pinned_positions = (start_pos..start_pos + n).collect();
    }

    /// Whether this cache rounds through f16 (the original bool API).
    pub fn f16_storage(&self) -> bool {
        self.storage == KvStorage::F16
    }

    /// Bytes the full ring occupies in packed storage:
    /// `num_layers * context * kv_dim * 2 * bytes_per_elem`, plus
    /// Q8's per-vector scales. (This CPU struct always holds f32;
    /// the count is for upload planning. See [`sizing_bytes`].)
    pub fn storage_bytes(&self) -> u64 {
        sizing_bytes(self.num_layers, self.context, self.kv_dim, self.storage)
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
        let slot = self.slot_for(pos);
        let range = slot * self.kv_dim..(slot + 1) * self.kv_dim;
        if range.end > self.keys[layer].len() {
            self.keys[layer].resize(range.end, 0.0);
            self.values[layer].resize(range.end, 0.0);
        }
        match self.storage {
            KvStorage::F32 => {
                self.keys[layer][range.clone()].copy_from_slice(k);
                self.values[layer][range].copy_from_slice(v);
            }
            KvStorage::F16 => {
                for (dst, &src) in self.keys[layer][range.clone()].iter_mut().zip(k) {
                    *dst = crate::quant::f16_to_f32(crate::quant::f32_to_f16(src));
                }
                for (dst, &src) in self.values[layer][range].iter_mut().zip(v) {
                    *dst = crate::quant::f16_to_f32(crate::quant::f32_to_f16(src));
                }
            }
            KvStorage::Q8 => {
                // K and V are separate vectors with separate scales.
                q8_roundtrip(&mut self.keys[layer][range.clone()], k);
                q8_roundtrip(&mut self.values[layer][range], v);
            }
        }
        self.pushed[layer] += 1;
        pos
    }

    /// Live entries of `layer` in attention order (oldest to newest):
    /// `(position, key, value)`. After wrap, positions are the most
    /// recent `context` values, still ascending.
    pub fn iter(&self, layer: usize) -> Vec<(usize, &[f32], &[f32])> {
        let pushed = self.pushed[layer];
        // (position, slot) pairs in attention order: pinned prefix
        // first, then the live window oldest to newest. After a
        // repin the pinned positions are recent, so the sequence is
        // not chronological — attention is order-invariant (RoPE
        // phase lives in the stored keys), and pinned-first matches
        // the CUDA kernel's `t < pinned` segment.
        let mut pairs: Vec<(usize, usize)> = Vec::with_capacity(self.len(layer));
        if self.pinned == 0 {
            let n = self.len(layer);
            let start = pushed - n;
            pairs.extend((0..n).map(|i| {
                let pos = start + i;
                (pos, pos % self.context)
            }));
        } else {
            let pinned_live = self.pinned.min(pushed);
            pairs.extend((0..pinned_live).map(|i| (self.pinned_positions[i], i)));
            if pushed > self.pinned {
                let live_cap = self.context - self.pinned;
                let live_n = (pushed - self.pinned).min(live_cap);
                let start = pushed - live_n;
                pairs.extend((0..live_n).map(|i| {
                    let pos = start + i;
                    (pos, self.slot_for(pos))
                }));
            }
        }
        pairs
            .into_iter()
            .map(|(pos, slot)| {
                let range = slot * self.kv_dim..(slot + 1) * self.kv_dim;
                (
                    pos,
                    &self.keys[layer][range.clone()],
                    &self.values[layer][range],
                )
            })
            .collect()
    }

    /// Bytes currently allocated by this CPU struct for K+V (always
    /// f32, whatever the [`KvStorage`] mode; lazy growth means this
    /// tracks live entries, capped at the full ring size). For the
    /// packed size a backend buffer would occupy, see
    /// [`KvRingCache::storage_bytes`].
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
        // Pinning is per-session: the next session re-declares its
        // prefix length (or runs unpinned, the historical ring).
        self.pinned = 0;
        self.pinned_positions.clear();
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
    fn q8_roundtrip_error_bound_and_storage_bytes() {
        // Compat: the bool constructor maps onto the enum.
        assert_eq!(
            KvRingCache::with_f16_storage(1, 4, 4, true).storage(),
            KvStorage::F16
        );
        assert_eq!(
            KvRingCache::with_f16_storage(1, 4, 4, false).storage(),
            KvStorage::F32
        );

        let mut kv = KvRingCache::with_storage(1, 4, 4, KvStorage::Q8);
        assert_eq!(kv.storage(), KvStorage::Q8);
        assert!(!kv.f16_storage());
        // Payload 1 layer x 4 slots x 4 dim x 2 (K+V) x 1 B = 32 B,
        // plus scales 1 x 4 x 2 vectors x 4 B = 32 B. (Scale overhead
        // is only this large at toy dims; at kv_dim 4096 it is ~0.1%.)
        assert_eq!(kv.storage_bytes(), 32 + 32);

        // K absmax 2.54 -> scale 0.02; V absmax 127 -> scale 1.0.
        // Separate scales: V's outlier must not coarsen K.
        let k = [2.54, -1.27, 0.011, 0.0];
        let v = [127.0, -63.4, 0.49, -0.51];
        kv.push(0, &k, &v);
        let entries = kv.iter(0);
        for (stored, orig) in [(entries[0].1, &k[..]), (entries[0].2, &v[..])] {
            let absmax = orig.iter().fold(0.0f32, |m, &x| m.max(x.abs()));
            let scale = absmax / 127.0;
            for (&s, &o) in stored.iter().zip(orig) {
                // Absolute bound absmax/254, plus f32 scale-arithmetic
                // slack (a few ulps of the scale).
                assert!(
                    (s - o).abs() <= absmax / 254.0 + scale * 1e-6,
                    "{o} -> {s} (absmax {absmax})"
                );
                // Stored values are exact multiples of the scale.
                let q = s / scale;
                assert!(
                    (q - q.round()).abs() < 1e-4,
                    "{s} not a multiple of {scale}"
                );
                assert!(q.abs() <= 127.0 + 1e-4);
            }
            // The absmax element itself lands within half a step.
            assert!((stored[0] - orig[0]).abs() <= scale / 2.0 + scale * 1e-6);
        }
        // Exact grid points survive; sub-half-step values round to 0.
        assert_eq!(entries[0].2[0], 127.0);
        assert_eq!(entries[0].1[3], 0.0);

        // All-zero vector round-trips exactly (no divide-by-zero);
        // a non-finite vector is stored verbatim.
        kv.push(0, &[0.0; 4], &[f32::NAN, 1.0, f32::INFINITY, -1.0]);
        let entries = kv.iter(0);
        assert_eq!(entries[1].1, &[0.0; 4]);
        assert!(entries[1].2[0].is_nan());
        assert_eq!(entries[1].2[2], f32::INFINITY);
    }

    #[test]
    fn wrap_at_22500_pushes_keeps_only_ring() {
        // 30 min at 12.5 Hz = 22,500 steps into the stock 3001-slot
        // ring (small dim so the test stays tiny): memory and length
        // stay capped at the ring, positions keep ascending.
        let mut kv = KvRingCache::new(1, 3001, 1);
        for i in 0..22_500 {
            assert_eq!(kv.push(0, &[i as f32], &[-(i as f32)]), i);
        }
        assert_eq!(kv.len(0), 3001);
        assert_eq!(kv.next_position(0), 22_500);
        // CPU allocation capped at 2 (K+V) x 3001 slots x 1 dim x 4 B.
        assert_eq!(kv.allocated_bytes(), 2 * 3001 * 4);
        let entries = kv.iter(0);
        assert_eq!(entries.len(), 3001);
        assert_eq!(entries[0].0, 22_500 - 3001);
        assert_eq!(entries[0].1, &[(22_500 - 3001) as f32]);
        assert_eq!(entries[3000].0, 22_499);
        assert_eq!(entries[3000].2, &[-22_499.0]);
        assert!(entries.windows(2).all(|w| w[0].0 + 1 == w[1].0));
    }

    #[test]
    fn sizing_numbers_stock() {
        // Exact totals: 32 layers x window x 4096 x 2 (K+V) x
        // bytes/elem, Q8 plus 32 x window x 2 x 4 B of scales.
        // Mirrors docs/KV-SIZING.md.
        let expected: [(usize, [u64; 3]); 5] = [
            (22_500, [23_592_960_000, 11_796_480_000, 5_904_000_000]),
            (3001, [3_146_776_576, 1_573_388_288, 787_462_400]),
            (2048, [2_147_483_648, 1_073_741_824, 537_395_200]),
            (1024, [1_073_741_824, 536_870_912, 268_697_600]),
            (512, [536_870_912, 268_435_456, 134_348_800]),
        ];
        let rows = stock_sizing_table();
        assert_eq!(rows.len(), 15);
        for (chunk, (window, totals)) in rows.chunks(3).zip(expected) {
            assert_eq!(
                chunk.iter().map(|r| r.storage).collect::<Vec<_>>(),
                [KvStorage::F32, KvStorage::F16, KvStorage::Q8]
            );
            for (row, total) in chunk.iter().zip(totals) {
                assert_eq!(row.window, window);
                assert_eq!(row.total_bytes, total, "window {window} {:?}", row.storage);
                assert_eq!(row.payload_bytes + row.scale_bytes, row.total_bytes);
                assert_eq!(
                    sizing_bytes(32, window, 4096, row.storage),
                    total,
                    "window {window} {:?}",
                    row.storage
                );
            }
            // Only Q8 carries scale overhead: 32 x window x 2 x 4 B.
            assert_eq!(chunk[0].scale_bytes, 0);
            assert_eq!(chunk[1].scale_bytes, 0);
            assert_eq!(chunk[2].scale_bytes, 32 * window as u64 * 2 * 4);
            assert_eq!(chunk[2].payload_bytes, 32 * window as u64 * 4096 * 2);
        }
        // A cache's storage_bytes agrees with the table.
        assert_eq!(
            KvRingCache::with_storage(32, 1024, 4096, KvStorage::Q8).storage_bytes(),
            268_697_600
        );
    }

    #[test]
    fn pinned_prefix_survives_wrap() {
        // context 8, pinned 3: live window is 5, total attended 8.
        let mut kv = KvRingCache::new(2, 8, 1);
        kv.set_pinned(3);
        for i in 0..20 {
            assert_eq!(kv.push(0, &[i as f32], &[100.0 + i as f32]), i);
            kv.push(1, &[-(i as f32)], &[200.0 + i as f32]);
        }
        assert_eq!(kv.len(0), 8);
        let entries = kv.iter(0);
        let positions: Vec<usize> = entries.iter().map(|e| e.0).collect();
        // Pinned 0,1,2 then live window 15..20.
        assert_eq!(positions, vec![0, 1, 2, 15, 16, 17, 18, 19]);
        assert_eq!(entries[0].1, &[0.0]);
        assert_eq!(entries[2].2, &[102.0]);
        assert_eq!(entries[3].1, &[15.0]);
        assert_eq!(entries[7].2, &[119.0]);
        // Layer 1 pinned independently.
        assert_eq!(kv.iter(1)[1].1, &[-1.0]);
        assert_eq!(kv.pinned_positions(), &[0, 1, 2]);
        // Slot mapping: pinned own slots, live rings in 3..8.
        assert_eq!(kv.slot_for(2), 2);
        assert_eq!(kv.slot_for(3), 3);
        assert_eq!(kv.slot_for(8), 3);
        assert_eq!(kv.slot_for(19), 3 + (19 - 3) % 5);
    }

    #[test]
    fn pinned_prefix_survives_10000_steps_at_stock_ring() {
        // The >240 s gate: stock 3001-slot ring, 116-frame prefix
        // (max hybrid prefix), 10,000 live steps (~800 s of audio).
        // Pinned entries must still be attended, live window must be
        // the most recent 3001-116 positions, allocation capped.
        let mut kv = KvRingCache::new(1, 3001, 1);
        kv.set_pinned(116);
        for i in 0..(116 + 10_000) {
            kv.push(0, &[i as f32], &[-(i as f32)]);
        }
        assert_eq!(kv.len(0), 3001);
        assert_eq!(kv.allocated_bytes(), 2 * 3001 * 4);
        let entries = kv.iter(0);
        assert_eq!(entries.len(), 3001);
        for (i, entry) in entries[..116].iter().enumerate() {
            assert_eq!(entry.0, i, "pinned slot {i}");
            assert_eq!(entry.1, &[i as f32]);
        }
        let live_start = 116 + 10_000 - (3001 - 116);
        assert_eq!(entries[116].0, live_start);
        assert_eq!(entries[116].1, &[live_start as f32]);
        assert_eq!(entries[3000].0, 116 + 10_000 - 1);
        assert!(entries[116..].windows(2).all(|w| w[0].0 + 1 == w[1].0));
    }

    #[test]
    fn repin_last_replaces_pinned_with_injected_prefix() {
        let mut kv = KvRingCache::new(1, 8, 1);
        kv.set_pinned(3);
        // Initial prefix 0..3, dialogue 3..10, switch prefix 10..13.
        for i in 0..13 {
            kv.push(0, &[i as f32], &[100.0 + i as f32]);
        }
        kv.repin_last();
        assert_eq!(kv.pinned_positions(), &[10, 11, 12]);
        let entries = kv.iter(0);
        let positions: Vec<usize> = entries.iter().map(|e| e.0).collect();
        // New pinned first; live window (5) still holds 8..13,
        // including the injected frames (duplicate attendance).
        assert_eq!(positions, vec![10, 11, 12, 8, 9, 10, 11, 12]);
        assert_eq!(entries[0].1, &[10.0]);
        assert_eq!(entries[2].2, &[112.0]);
        // Long after the switch the new style is what survives:
        // push past another full live wrap.
        for i in 13..40 {
            kv.push(0, &[i as f32], &[100.0 + i as f32]);
        }
        let entries = kv.iter(0);
        assert_eq!(
            entries.iter().map(|e| e.0).collect::<Vec<_>>(),
            vec![10, 11, 12, 35, 36, 37, 38, 39]
        );
        assert_eq!(entries[1].1, &[11.0]);
    }

    #[test]
    #[should_panic(expected = "set_pinned after pushes")]
    fn set_pinned_after_push_panics() {
        let mut kv = KvRingCache::new(1, 8, 1);
        kv.push(0, &[1.0], &[1.0]);
        kv.set_pinned(2);
    }

    #[test]
    fn clear_drops_pinning() {
        let mut kv = KvRingCache::new(1, 4, 1);
        kv.set_pinned(2);
        for i in 0..6 {
            kv.push(0, &[i as f32], &[i as f32]);
        }
        kv.clear();
        assert_eq!(kv.pinned(), 0);
        for i in 0..6 {
            kv.push(0, &[i as f32], &[i as f32]);
        }
        // Plain ring again: only the last 4 positions.
        assert_eq!(
            kv.iter(0).iter().map(|e| e.0).collect::<Vec<_>>(),
            vec![2, 3, 4, 5]
        );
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
