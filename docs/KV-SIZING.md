# KV cache sizing — 30-minute (22,500-step) sessions

Temporal KV memory for the stock Moshika/Moshiko config, what a
30-minute session actually costs, and the window/storage knobs
(`KvStorage`, `MoshiModel::with_kv_options`, `kv::sizing_table` /
`kv::stock_sizing_table` in `crates/moshi-core/src/kv.rs`).

## TL;DR

- A 30-minute session is 22,500 steps (12.5 Hz, 80 ms/frame), but
  KV memory does **not** grow with session length. The temporal
  cache is a ring of `context + 1 = 3001` slots; once full (~4 min
  in) each new frame overwrites the oldest. A 30-minute session
  therefore cannot OOM from KV growth — it sits at the 3001-slot
  row of the table below for its last ~26 minutes.
- Full stock ring: **3,146,776,576 B (2.931 GiB) f32**,
  **1,573,388,288 B (1.465 GiB) f16**, or
  **787,462,400 B (0.733 GiB) Q8** (payload + scales).
- The 22,500-slot row is hypothetical full retention (what keeping
  the whole half hour would cost: 21.973 GiB f32). It is **not**
  reachable through `with_kv_options`: windows above 3001 are
  capped to the ring.
- Shrinking the window below 3001 saves memory linearly but drops
  history the model was trained to use (see Quality caveat). Even
  at the full ring, anything older than ~4 minutes is evicted, so
  a 30-minute conversation has sliding-window recall, not
  full-session recall.

## Formula

Stock temporal transformer: 32 layers, `kv_dim = d_model = 4096`
(32 heads × 128 head_dim), K and V per slot. For a window of `W`
retained ring slots:

```
payload_bytes = 32 layers × W slots × 4096 × 2 (K+V) × bytes/elem
              = 262,144 × W × bytes/elem
bytes/elem    = 4 (F32) | 2 (F16) | 1 (Q8)
Q8 scale_bytes = 32 layers × W slots × 2 vectors (K, V) × 4 B (f32 scale)
               = 256 × W        (~0.098% of Q8 payload at kv_dim 4096)
total_bytes   = payload_bytes + scale_bytes
```

In code: `kv::sizing_bytes(32, W, 4096, storage)` /
`kv::sizing_row(...)` for the payload/scale split;
`kv::stock_sizing_table()` returns exactly the table below.
`KvRingCache::storage_bytes()` and `MoshiModel::kv_storage_bytes()`
report the same total for a live cache.

Notes on the terms:

- **Window = ring slots retained**, current frame included. The
  config context is 3000 frames; upstream attention can span
  `context + 1` positions, so the full ring is 3001 slots.
- Allocation is lazy: the cache grows slot-by-slot until the ring
  is full, then never grows again. Growth per frame before the
  cap is 1,048,576 B (1 MiB) f32, 524,288 B f16, or
  262,144 + 256 = 262,400 B Q8 (packed sizes; see CPU-oracle
  caveat below).
- The depth (depformer) KV cache is excluded: it is rebuilt per
  frame over 8 codebook slices (6 layers × 8 × 1024 × 2 =
  98,304 elems; 393,216 B f32) and does not accumulate.
  `with_kv_options`' storage mode applies to it; the window does
  not (it always spans its 8 slices).

## Exact table (stock config)

| Window (slots) | History retained | F32 total | F16 total | Q8 payload | Q8 scales | Q8 total |
|---:|---:|---:|---:|---:|---:|---:|
| 22,500 (hypothetical full 30 min) | 1800.00 s | 23,592,960,000 B (21.973 GiB) | 11,796,480,000 B (10.986 GiB) | 5,898,240,000 B | 5,760,000 B | 5,904,000,000 B (5.499 GiB) |
| 3,001 (full ring, default) | 240.08 s | 3,146,776,576 B (2.931 GiB) | 1,573,388,288 B (1.465 GiB) | 786,694,144 B | 768,256 B | 787,462,400 B (0.733 GiB) |
| 2,048 | 163.84 s | 2,147,483,648 B (2.000 GiB) | 1,073,741,824 B (1.000 GiB) | 536,870,912 B | 524,288 B | 537,395,200 B (0.500 GiB) |
| 1,024 | 81.92 s | 1,073,741,824 B (1.000 GiB) | 536,870,912 B (0.500 GiB) | 268,435,456 B | 262,144 B | 268,697,600 B (0.250 GiB) |
| 512 | 40.96 s | 536,870,912 B (0.500 GiB) | 268,435,456 B (0.250 GiB) | 134,217,728 B | 131,072 B | 134,348,800 B (0.125 GiB) |

GiB figures are rounded to 3 decimals; byte counts are exact
(asserted by the `sizing_numbers_stock` test).

## Storage modes

`KvStorage::{F32, F16, Q8}` replaces the old f16 bool
(`KvRingCache::with_f16_storage(.., true/false)` still works and
maps to `F16`/`F32`; `f16_storage()` still reports the bool).

- **F32** — verbatim, 4 B/elem. `MoshiModel::new` default;
  behaviour unchanged.
- **F16** — values rounded through IEEE binary16 on push,
  2 B/elem. Error ≤ half an f16 ulp: relative ≤ 2^-11 in normal
  range, absolute ≤ 2^-25 near zero.
- **Q8** — per-vector symmetric quantization, 1 B/elem + one f32
  scale per vector. Each K vector and each V vector (per layer,
  per slot) is quantized independently with
  `scale = absmax / 127`, element round-trip
  `round(x / scale).clamp(-127, 127) * scale` (round half away
  from zero). All-zero vectors round-trip exactly; a vector
  containing a non-finite value is stored verbatim.

### Q8 error bound

Every element's absolute error is at most half a quantization
step:

```
|stored - x| <= scale / 2 = absmax / 254  ≈ 0.394% of absmax
```

(up to a few f32 ulps from the scale arithmetic itself). This is
an absolute bound set by the vector's largest element, **not** a
per-element relative bound: one outlier coarsens the whole vector,
and small elements can round to zero. There is no per-head or
per-channel scaling. Whether that error is inaudible in K/V is an
empirical question this change does not measure — validate
(perplexity / listening) before shipping Q8 as a default. F16's
relative bound is far tighter; Q8 buys another 2× over F16.

### CPU-oracle caveat

`KvRingCache` always *holds* f32 values; F16/Q8 rounding on push
makes the CPU forward a faithful oracle for a packed backend
buffer, and `storage_bytes()` reports the packed size for upload
planning. The rounding does not shrink this struct's CPU
allocation (`allocated_bytes()` is f32-sized) — realising the
saving requires the packed buffer in the backend that consumes it.

The CUDA backend now has that packed buffer
(`CudaForwardConfig::kv_storage`, server `MOSHI_KV_STORAGE`,
`cuda_forward --kv`): F16 matches this oracle bit-for-bit; Q8
uses per-(slot, head) f32 scales instead of per-vector (stock
temporal scales 24,584,192 B vs 768,256 B, total Q8 KV
811,382,784 B including depth vs the 787,462,400 B temporal-only
per-vector row above), with a tighter per-head error bound
(head absmax/254). See docs/CUDA-FORWARD.md.

## Window option

```rust
use moshi_core::kv::KvStorage;
use moshi_core::model::MoshiModel;

// Full ring, f32 — identical to MoshiModel::new(cfg, weights, seed).
let model = MoshiModel::with_kv_options(cfg, weights, seed, None, KvStorage::F32);

// Retain only the last 1024 frames (~82 s), Q8-packed:
// kv_storage_bytes() == 268,697,600.
let model = MoshiModel::with_kv_options(cfg, weights, seed, Some(1024), KvStorage::Q8);
```

`window` is in ring slots. `None` = full `context + 1` ring;
values above that are capped to it (so `Some(22_500)` retains
3001 slots stock); `Some(0)` panics. `kv_window()` /
`kv_storage()` / `kv_storage_bytes()` report the effective
configuration.

## Quality caveat

Upstream Moshi is configured/trained for a 3000-frame (4-minute)
temporal context. A window below 3001 slots is an inference-time
truncation the model was not trained for: attention simply never
sees frames older than the window, so earlier turns, names, and
instructions fall out of context sooner. Expect degraded
long-range coherence as the window shrinks (512 slots ≈ 41 s is
barely a few exchanges); the size of the effect is unmeasured
here. The same applies in milder form at the default ring: a
30-minute session retains only its last ~4 minutes, so anything
needing full-session recall needs an external summary/memory
mechanism, not a bigger KV window — the ring cap is also what
keeps 30-minute sessions from OOMing in the first place.
