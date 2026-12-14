# wgpu forward wiring (v0.2, Track C)

The WGSL kernels are now wired into a real temporal+depth frame step in
`moshi-backend-wgpu`: synthetic weights uploaded once, KV rings resident
on device, **one command-buffer submission per frame**, greedy tokens
(and optionally logits) read back. Same code on desktop
(Metal/Vulkan/DX12) and browser (WebGPU) — `step_async` is the portable
entry point, `step_blocking` is native-only.

> **Verification status, honestly:** the dev VM has **no GPU adapter**
> (wgpu probe: `NotFound`, Vulkan backend present but no adapter). Every
> GPU test therefore *skips* there with a printed reason, and
> `bench-gpu` prints a NOT RUN diagnostic and exits 0. **No frame time,
> realtime, or on-hardware correctness claim is made anywhere in this
> track.** What is verified in the VM: naga parse+validation of every
> kernel, the CPU reference step at tiny/medium dims, config/dispatch
> accounting, graceful no-adapter behavior, clippy, and
> `wasm32-unknown-unknown` compilation with the `wgpu` feature. The
> first real GPU run is the user's Mac (commands below); the same tests
> that skip in the VM assert correctness there.

## Dataflow (one 80 ms frame)

```
FrameInput { text_token, own_tokens[8], user_tokens[8] }   (caller owns delay alignment)
  │  queue.write_buffer: stream tokens (17×u32) + dynamic uniforms   [2 host writes]
  ▼
┌─ compute pass "temporal" ─────────────────────────────────────────────┐
│ embed_sum_gather   17 stream rows summed -> x                         │
│ per temporal layer (×N, configurable):                                │
│   rms_norm -> qkv matvec (fused dequant) -> rope_apply (Q+K)          │
│   -> kv_write (ring slot = position % context)                        │
│   -> decode_attention (online softmax over ring window)               │
│   -> attn_out matvec -> residual_add                                  │
│   -> rms_norm -> gate_up matvec -> silu_mul -> down matvec            │
│   -> residual_add                                                     │
│ rms_norm (out_norm) -> text_head matvec -> argmax -> token slot 0     │
├─ compute pass "depth" (the DepthScheduler plan, encoded) ─────────────┤
│ per codebook slice s = 0..8:                                          │
│   linear_in matvec (temporal x -> depth dim)                          │
│   embed_add: + emb[prev_token]   (prev = token slot s, GPU-produced)  │
│   per depth layer (×6 stock): rms_norm -> qkv -> kv_write (slot s)    │
│     -> decode_attention (seq_len s+1) -> attn_out -> residual          │
│     -> rms_norm -> gate_up -> silu_mul -> down -> residual            │
│   output_head matvec -> argmax -> token slot s+1                      │
└───────────────────────────────────────────────────────────────────────┘
  │  copy token buffer (+ logits if requested, + timestamps) to staging
  ▼  ONE queue.submit, then map staging and read back
FrameOutput { text_token, audio_tokens[8], text_logits?, depth_logits?, stats }
```

Semantics mirror moshi-core's CPU engine minus stub codec / delay
aligner / temperature sampling: pre-norm blocks, RoPE temporal-only,
depformer with **no RoPE and no final norm**, slice 0 conditioned on
the text token, depth KV fresh per frame and carried slice-to-slice,
greedy argmax only (temperature/top-k must stay GPU-side to preserve
the one-submit chain; that kernel is future work).

Dispatch accounting (`ForwardConfig::total_dispatches`, asserted
against the prebuilt site list at construction):

| config | temporal | depth | total/frame | submissions |
|---|---|---|---|---|
| tiny (d64/2L + d32/2L) | 28 | 208 | 236 | 1 |
| medium (d256/2L + d256/2L) | 28 | 208 | 236 | 1 |
| wide (d1024/8L + d512/3L) | 100 | 296 | 396 | 1 |
| stock Moshi shape (32L + 6L×8) | 388 | 560 | 948 | 1 |

Per temporal layer 12 dispatches; per depth slice `2 + 11·layers + 2`.
The depth count at stock dims is the v0.1 plan's 560, but the plan's
contents were corrected to match the depformer: `linear_in` +
`embed_add` in, RoPE and final-norm out, `kv_write` added (the v0.1
plan had no way to populate the KV ring at all).

## Submission strategy

The sts-web lesson: their framework path created ~150 command buffers
per frame and frame time went to submission overhead; their fix was a
raw-wgpu depth engine encoding all 8 steps as one submit. Here the
*whole frame* (temporal + depth) is one submission:

- **Prebuilt dispatch list.** Bind groups for every dispatch are
  created once at construction (948 at stock shape). A step replays
  the list; no per-frame allocation, no bind-group creation.
- **Two compute passes, one submit.** Temporal and depth are separate
  passes only so `TIMESTAMP_QUERY` writes can split per-stage GPU
  time. Copies (tokens/logits/timestamps → staging) ride the same
  encoder after the passes.
- **No host readback mid-frame.** The token buffer `[text, cb0..cb7]`
  is written by `argmax` dispatches and read by the next slice's
  `embed_add` on GPU. The host sees tokens only after the submit.
- **Two host writes per frame** (`queue.write_buffer`): the 17 input
  stream tokens and the dynamic uniform arena (RoPE position, KV slot,
  attention window — 3 slots × temporal layers). Counted separately
  in `StepStats.host_writes`; they are not command buffers we encode,
  though wgpu may submit internally.
- **Uniform arenas.** One static arena (all fixed params, uploaded
  once) + one dynamic arena, one 256B-aligned slot per dispatch.
  Element offsets (logit slice, token slot, fused gate/up halves)
  live in params, not bind-group buffer offsets, because storage
  binding offsets must be 256B-aligned under default WebGPU limits.
- **Readback.** Tokens always (36 B); logits opt-in
  (`StepOptions.read_logits`) — at real vocabs text logits alone are
  128 KB/frame. Staging layout `[tokens][timestamps][text_logits]
  [depth_logits]`, 256B-aligned sections, one map per step.

## Buffer layout

- **Weights**: quantized matrices as packed ggml blocks in storage
  buffers (`array<u32>`, byte-extracted in-kernel), fused rows:
  `qkv = [wq; wk; wv]`, `gate_up = [w_gate; w_up]`. Q8_0 (34 B/32
  weights) or Q4_K (144 B/256, subgroup matvec variant selected when
  the adapter exposes `SUBGROUP`). Synthetic weights are quantized
  with moshi-core's `quantize_q8_0` / `quantize_q4_k`.
- **Embeddings + norm gammas**: f32. Temporal tables concatenated
  into one buffer with per-stream element offsets
  `[text, own×8, user×8]`; depth slice tables separate buffers.
- **KV rings**: per layer, separate K and V buffers laid out
  `[heads, capacity, head_dim]` f32, matching `decode_attention`.
  Temporal capacity = context (3000 stock → 49 MB per K or V buffer
  per layer, ~3.1 GB total f32 — the known browser-memory problem;
  f16 KV is future work). Depth capacity = codebooks.
- **Activations**: single-token f32 scratch, ping-pong residual pair
  per stack, reused across layers/slices. Depth logits keep all 8
  slices (`[codebooks, audio_vocab-1]`) so correctness readback needs
  no mid-frame copies.
- **Limits**: device creation requests the adapter's full limits
  (default WebGPU caps storage bindings at 128 MiB). Every buffer is
  checked against `max_buffer_size` /
  `max_storage_buffer_binding_size` at construction and fails with a
  named `BufferTooLarge` error instead of a wgpu validation panic.

Preset sizes (synthetic, Q8_0 / Q4_K weights + KV):

| preset | dims | weights | KV |
|---|---|---|---|
| tiny | temporal d64/2L, depth d32/2L, vocabs 512/256 | 1.9 MB (Q8 only) | 0.07 MB |
| medium | d256/2L + d256/2L, vocabs 256/129 | 17.0 / 10.7 MB | 0.16 MB |
| wide | d1024/8L ff2816 + d512/3L ff1536, vocabs 4096/2049 | 402.9 / 302.2 MB | 33.7 MB |
| moshi shape | d4096/32L ff11264 ctx3000 + d1024/6L ff2816 | ~9.1 / ~5.4 GB* | ~3.15 GB |

\* With f32 embedding tables as laid out here; the real Q8 checkpoint
is ~8.17 GB total, so the loader path must quantize/shard embeddings
(see below). `ForwardConfig::moshi_shape` is constructible for
validation/counting/estimation; synthetic generation refuses it
(>1.5 GB guard) rather than allocating.

## Correctness vs CPU reference

`CpuForward` (in `forward.rs`, no wgpu types) runs the identical step
with moshi-core CPU ops (`transformer_block_forward`, `rms_norm`,
`matvec`) over the **dequantized** synthetic weights — same weights,
same op order, greedy argmax. GPU tests compare, per frame over
several feedback frames:

- text + per-slice depth **logits**: max abs diff < tolerance
  (tiny Q8: 2e-3; medium Q8 and Q4_K: 5e-3). Tolerance covers float
  reduction-order differences inside kernels (tree/subgroup matvec
  reduction, online-softmax attention) vs sequential CPU sums; it is
  not a quantization-error allowance, since both sides use the same
  dequantized values.
- **tokens**: exact argmax match, unless the CPU top-2 margin is
  within 4× tolerance (near-tie), where either top-2 token passes.
  Note moshi-core's `argmax` returns the *last* maximum on exact ties
  (Rust `max_by` semantics) while the WGSL argmax returns the lowest
  index; exact float ties in logits are measure-zero here, but the
  discrepancy is flagged for the moshi-core track.
- **stats**: `submissions == 1`, dispatch counts match the config
  formulas; reset reproduces first-frame tokens.

In the VM these tests skip (no adapter) — measured results there are
only the CPU-reference runs. On GPU hardware they print adapter,
per-frame token/logit-diff, and stage timings with `--nocapture`.

## Run it on the Mac

```bash
cd moshi-rs
# Correctness (tiny + medium Q8/Q4_K vs CPU reference):
cargo test -p moshi-backend-wgpu --features wgpu -- --nocapture

# Bench: wide synthetic preset, 100 frames (default), Q8_0:
cargo run --release -p moshi-cli --features wgpu -- bench-gpu

# Variants:
cargo run --release -p moshi-cli --features wgpu -- bench-gpu --preset medium --quant q4_k --frames 200
cargo run --release -p moshi-cli --features wgpu -- bench-gpu --preset wide --quant q4_k
cargo run --release -p moshi-cli --features wgpu -- bench-gpu --temporal-layers 32 --depth-layers 6
```

`bench-gpu` probes the adapter before generating any weights, reports
adapter/backend/subgroups/timestamps, dims, weight/KV sizes, dispatch
and submission counts, setup (generation + upload) time separately,
host-wall frame p50/p95/max/mean (submit→readback), and per-stage GPU
ms from timestamp queries when the adapter exposes them. Without an
adapter (or without `--features wgpu`) it prints a clear NOT RUN
diagnostic and exits 0. Wide-preset setup generates ~400 MB of
synthetic weights; that cost is reported, not hidden in frame times.

Browser: `cargo check -p moshi-backend-wgpu --features wgpu --target
wasm32-unknown-unknown` passes (WebGPU backend selected by target cfg;
`step_async` + the map-callback oneshot are the browser path — no
pollster, no `Instant` in the backend). `moshi-wasm` still builds for
wasm32; wiring `GpuForward` into the web worker is not part of this
track.

## What remains for real weights

The loader integration point is `SyntheticWeights`' shape: a loader
(track B / manifest work) needs to produce the same struct — or a
sibling that `GpuForward::with_backend` accepts — from the checkpoint:

1. **Tensor mapping**: fused `qkv`/`gate_up` row concatenation,
   per-slice depformer weight sets (8 stock; 16 for PersonaPlex-style),
   norm gammas, `linear_in`/`linear_out`, embedding tables in stream
   order `[text, own, user]`. Confirm ff widths against checkpoint
   shapes (`moshi_shape` uses gated widths 11264/2816;
   `MoshiConfig.dim_feedforward` is the pre-gating 4·d convention).
2. **Embedding tables**: f32 temporal tables are one ~1.06 GB buffer
   at stock shape — over most adapters' storage-binding limits, and
   depth slice-0 emb is ~131 MB. Needs per-stream sharding and/or a
   quantized embedding-gather kernel before real weights fit,
   especially in the browser (shard loading via the web shell).
3. **Text head** Q8 buffer is ~139 MB — also over the 128 MiB default
   binding cap; full adapter limits are requested, but sharding the
   head may still be needed on some adapters/browsers.
4. **KV memory**: ~3.1 GB f32 at context 3000. f16 KV (halves it) or
   shorter context before browser duplex is plausible.
5. **Sampling**: greedy only. Temperature/top-k/top-p must be a GPU
   kernel writing the same token slots, or the one-submit chain
   breaks.
6. **Mimi + stream layer**: this step consumes/produces tokens only;
   codec, delay alignment, and the duplex loop are other tracks.
7. **Performance work** (only measurable on hardware): attention
   kernel is barrier-heavy at seq_len 3000 (split-K / subgroup score
   reduction), matvec occupancy at depth dims, f16 activations/KV,
   pipelining next-frame submission. No numbers are claimed until
   `bench-gpu` and the correctness tests have run on the Mac, and
   synthetic-preset frame times must not be extrapolated into a 7B
   realtime claim.

## v0.3: real-weights upload (Track 1)

The blockers listed under "What remains for real weights" above are
addressed in code; **none of it has run on GPU hardware yet** (the
dev VM still has no adapter — every GPU test skips there, and
`bench-gpu` prints the upload plan plus a NOT RUN diagnostic). What
is verified headlessly: upload-plan invariants at stock shape, CPU
oracle parity for the new kernel logic, naga validation of every
WGSL kernel, and a synthetic-GGUF roundtrip through the real tensor
mapping. First hardware run remains the Mac (commands below).

### Design decisions

- **Embeddings Q8_0 + row-sharded gather.** Embeddings use the
  checkpoint's native Q8_0 (whatever the matrix quant is). Temporal
  tables concatenate into one row space (64,785 rows × 4352 B =
  281.9 MB at stock shape, vs ~1.06 GB f32) partitioned into ≤4 row
  shards under the binding cap (3 shards at 128 MiB), gathered by
  `embed_gather_q8_sharded` in one dispatch (8 storage bindings =
  WebGPU default per-stage cap). The same kernel serves depth
  embed-add (slice-0 text table 34.8 MB = 1 shard at cap). Caps
  below ~70 MiB would need >4 shards and error with the minimum cap
  named.
- **Matrices row-shard, no partial sums.** A matrix over the cap
  splits by output rows; each shard is one extra matvec dispatch
  writing its row range via the existing `y_off` param. At stock Q8
  only the text head (139.3 MB) shards: **949 dispatches/frame**
  (948 base + 1), still one submission. Column sharding/partial
  sums are unnecessary because rows are independent.
- **Binding cap 128 MiB by default** (WebGPU default
  `max_storage_buffer_binding_size`), clamped to the adapter limit
  when smaller; `--binding-cap-mib` overrides. The upload plan
  (`plan::UploadPlan`) enumerates every buffer before allocation
  and errors naming any unshardable buffer over cap. Plan weight
  bytes at stock Q8 equal the real checkpoint's tensor-data size
  exactly (8,169,374,464 B) — the no-tensor-missing invariant.
- **f16 KV by default.** Packed f16 pairs in `array<u32>`, manual
  encode/decode in WGSL (no `shader-f16` requirement, same as the
  matvec scales). Stock KV: **1.573 GB f16 vs 3.146 GB f32**
  (per temporal K/V buffer 24.6 MB vs 49.2 MB). `--kv f32` keeps
  the exact-parity path for GPU-vs-CPU tests; the CPU oracle models
  f16 storage by rounding on push (`KvRingCache::with_f16_storage`),
  so parity tests compare like with like. KV buffers are not
  sharded; the plan errors if `context × d × elem` exceeds the cap
  (context > 16384 at stock width, f16).
- **Sampling fully on GPU.** `sample` kernel: temperature/top-k/
  top-p in one workgroup, replacing `argmax` 1-for-1, seeded
  splitmix32 state in a storage buffer (advanced once per
  non-greedy token, reseeded on `reset`). The hybrid alternative
  (GPU top-k + CPU draw) was rejected: it inserts a host sync
  between every depth slice and breaks the one-submit chain.
  Candidate cap 256 (top-k ≤ 256 exact; pure-temperature sampling
  over 32k vocab truncates to top 256 — documented deviation).
  Greedy (temperature 0, the default) is exact argmax, RNG
  untouched. Sync points per frame are unchanged: 2 host writes
  (input tokens, dynamic uniforms) + 1 submit + 1 readback map.
- **Streaming GGUF upload.** `weights::WeightProvider` abstracts
  the tensor source; `GgufProvider` streams from mmap
  tensor-by-tensor (fetch → upload → drop one block/slice at a
  time), uploading raw Q8_0 blocks bit-identically when the stored
  type matches the wanted quant. Type mismatches dequantize +
  requantize and are counted/reported, never silent. Peak host
  memory is one block plus GPU buffers, not a second checkpoint
  copy. Tensor mapping is validated against the verified
  523-tensor manifest (`expected_tensors` == manifest at stock
  shape, asserted in tests).

### Buffer/KV math at stock shape (Q8, 128 MiB cap, f16 KV)

| item | before (v0.2 layout) | after (v0.3) |
|---|---|---|
| temporal embeddings | 1,061,699,584 B f32, 1 buffer | 281,944,320 B Q8, 3 shards ≤128 MiB |
| depth slice-0 emb | 131,076,096 B f32 | 34,817,088 B Q8, 1 shard |
| text head | 139,264,000 B, 1 buffer (over cap) | 2 shards (134,215,680 + 5,048,320 B) |
| KV total | 3,146,121,216 B f32 | 1,573,060,608 B f16 |
| max storage binding | ~1.06 GB | ≤128 MiB (plan-asserted) |
| dispatches/frame | 948 | 949, 1 submission |

### Run real weights on the Mac

```bash
# Plan + header validation only (also works GPU-less, exits 0 NOT RUN):
cargo run --release -p moshi-cli --features wgpu -- \
  bench-gpu --weights /path/to/model.q8.gguf --frames 20

# Sampling + f32 KV variants:
cargo run --release -p moshi-cli --features wgpu -- \
  bench-gpu --weights /path/to/model.q8.gguf \
  --temperature 0.8 --top-k 40 --top-p 0.95 --seed 42
cargo run --release -p moshi-cli --features wgpu -- \
  bench-gpu --weights /path/to/model.q8.gguf --kv f32

# Correctness (tiny + medium, f32-KV parity and f16/sampling):
cargo test -p moshi-backend-wgpu --features wgpu -- --nocapture
```

Missing weights file: clear error, exit 1. Weights present but
header/shape mismatch: named problems, exit 1. No adapter: plan
printed, NOT RUN, exit 0.

### Still blocked for a real GPU run

1. **Hardware itself**: no kernel in this track has executed on a
   GPU. Naga validation + CPU mirrors are not execution proof;
   first Mac run may surface validation errors (binding counts,
   workgroup limits) or numeric drift the tolerances don't cover.
2. **Token correctness vs upstream** is unvalidated: fused row
   order (`[Q;K;V]`, `[gate;up]`), RMSNorm eps, RoPE pairing, and
   delay alignment are assumptions until a fixed-input comparison
   against upstream tokens runs with the real checkpoint.
3. **Memory on small Macs**: weights 8.17 GB + KV 1.57 GB (f16) +
   scratch ≈ 9.8 GB GPU-resident; unified-memory machines under
   ~16 GB will swap or fail allocation. Q4_K matrices would cut
   weights to ~5 GB but need a Q4_K checkpoint (conversion not in
   this track; `--quant q4_k` with a Q8 file requantizes on upload
   and reports the converted count).
4. **Performance**: attention is barrier-heavy at seq_len 3000,
   the sampler's selection loop is O(top_k × vocab/256), and
   matvec occupancy at depth dims is unmeasured. No frame-time or
   realtime claim until `bench-gpu --weights` runs on hardware.
5. **Mimi + duplex loop** remain other tracks: `bench-gpu` feeds
   pad user tokens; there is no audio in/out in this path yet.
