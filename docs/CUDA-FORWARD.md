# CUDA forward (moshi-backend-cuda)

Status: **L4-verified 2026-12-14** (Cloud Run L4 job, us-central1;
GKE Autopilot blocked by GPUS_ALL_REGIONS=0 quota in the Maximal
projects — regional NVIDIA_L4_GPUS=1 but global GPU quota 0).
Results, stock Q8, pad user codes:
- Kernel smoke, zero-medium (2.44 ms/frame), ignored hardware test: pass.
- Real greedy 25 frames: text pad (3) throughout, frame-0
  text_logits_norm 1372.382 vs CPU 1372.388.
- CPU cross-check: frames 2-24 audio+text identical except a
  near-tie flip at frame 10 (slices 4-7, reconverged frame 11);
  frame 0 slice 3 and frame 1 differed — root cause was the
  forced-pad off-by-one below, since fixed (slices 2..).
- Frame time: 25-frame mean 87.5 ms; 250-frame mean 92.9 ms
  (min 86.9) vs 80 ms budget. **Not realtime at Q8** (~94 GB/s
  effective vs L4 300 GB/s; kernel/launch efficiency + Q4_K are
  the levers). Sampled upstream mode: mean 90.3 ms.
- Two concurrent processes: ~194-195 ms/frame each — 2 sessions
  per L4 not feasible at Q8; even 1 exceeds budget.
- Wired into moshi-server (`MOSHI_BACKEND=cuda`, Mimi still CPU).

Update **2026-12-15 L4 run** (Cloud Run job `moshi-l4-verify`,
gia-os-509918/us-central1, 1x L4, 8 CPU/32 GiB;
`scripts/l4-verify.sh`). Q4_K shards converted in-job from the
SHA-verified Q8 GGUF (523/523 tensors, 4.556 GB). Transformer-only
frame time, 100 bench frames, greedy, pad user codes:

| weights | KV | pos ~10-110 | pos 3000 (full ring) |
|---|---|---|---|
| Q4_K | f32 | p50 87.7 / p95 89.4 ms | p50 197.3 / p95 197.4 ms |
| Q4_K | f16 | p50 88.7 / p95 90.6 ms | p50 219.1 / p95 219.3 ms |
| Q4_K | q8 | p50 89.2 / p95 91.4 ms | p50 209.5 / p95 209.7 ms |
| Q8 | q8 | (2026-12-14: mean 92.9 ms) | p50 212.6 / p95 212.8 ms (50f) |

Verdict: **not realtime, and Q4_K/KV-quant are not the lever.**
Halving streamed weight bytes (8.17 -> 4.56 GB) bought only
~5 ms at short context — the frame is kernel/launch-bound
(948 launches), not bandwidth-bound. At the full 3001-position
ring the attention path dominates: +~110 ms vs short context,
and f16/q8 KV make it *worse* (in-kernel dequant beats the
bytes saved); f32 KV is fastest at every position measured.
End-to-end p95 at frame 3000 is therefore >197 ms before Mimi —
no realtime claim, 2 sessions/GPU infeasible. Next levers, in
order: decode_attention kernel rewrite (split-K / flash-style
online softmax over the ring; the current kernel is the
bottleneck), launch fusion / CUDA graphs for the 948 launches,
matvec occupancy. KV storage default should be f32 until the
attention kernel changes (server env default is f16 — override
with `MOSHI_KV_STORAGE=f32`).

Also from this run:
- Q8 vs Q4_K greedy token agreement was **not computed**: the
  verify script's parity parser assumed tab-separated audio
  columns but `--dump-tokens` writes comma-joined audio
  (IndexError). Parser fixed in `scripts/l4-verify.sh`; rerun
  needed for the agreement rate. Greedy steady-state: Q8 mean
  87.4 ms, Q4_K mean 86.9 ms (109 frames, short context).
- Mimi host-CPU bench **hung**: threads 1,2,4,8 produced no
  output in 21 min (task timed out at 3600 s); a threads=4
  retry also produced no stats within a 180 s timeout.
  `available_parallelism=7` on the job host. Bench-example /
  thread-pool interaction on that host is suspect — the server
  smoke below ran Mimi fine in-process.
- **moshi-server smoke passed** (retry execution): readyz
  `ready`, healthz `ok`, WS 101, hello
  `engine=real-weights-cuda-q4k`, 40 PCM frames in at 80 ms
  pacing, 8 audio frames back, 32 dropped (drop policy working
  as designed), frame_ms sum 908/8 = 113.5 ms mean at short
  context including CPU Mimi. This closes the 2026-12-14
  live-server-smoke gap.

Update **2026-12-15 split-K + fusion run** (Cloud Run L4 job,
same setup): decode_attention rewritten as split-K flash-decoding
(warp-per-position, online softmax, atomic last-block reduction;
`MOSHI_CUDA_ATTN=legacy` A/Bs the old kernel), rope+kv_write and
residual+ffn_norm fused (948 -> 836 launches), matvecs warp-per-row
with float4 x loads, server KV default f32. Transformer-only,
greedy, Q4_K f32 KV:

| | short (pos ~10-110) | full ring pos 3000 |
|---|---|---|
| before (2026-12-15 earlier) | p50 87.7 / p95 89.4 ms | p50 197.3 / p95 197.4 ms |
| legacy attention + new matvec/fusion (3f) | — | p50 146.6 ms |
| split-K (100f) | p50 36.3 / p95 37.7 ms | p50 50.5 / p95 51.2 ms |
| Q8 split-K pos3000 (50f) | p50 42.9 (110f steady) | p50 57.2 / p95 57.7 ms |

Server smoke (Q4_K, f32 KV, CPU Mimi): 40/40 frames <= 80 ms,
mean 64.5 ms at short context including Mimi encode+decode.
Q8-vs-Q4_K greedy agreement (110f, pad input): text 110/110,
audio slices 172/880 = 19.5% — greedy divergence compounds under
quantization with pad/silence input. Split-vs-legacy attention
parity is exact (text 110/110, audio 880/880), so the divergence
is quantization, not the kernel rewrite. Split tuning at ring:
8 splits p95 50.2 ms (best, now default), 16 -> 50.8, 24 -> 51.0,
32 -> 51.3. Mimi host CPU (8 vCPU job): threads=7 encode median
17.4 + decode 17.8 ms (p90 sum 37.3); threads=4 varied 30.5-39.4
median sum across runs. A lost-wakeup race in the Mimi thread
pool (hangs at threads=2/7) was found and fixed; all counts now
complete. **End-to-end at full ring is still over budget
sequentially**: transformer p95 51.0 + Mimi p90 ~37 = ~88 ms
(median sum ~85 ms) vs 80 ms. Transformer alone is realtime at
every position; closing e2e needs Mimi/transformer pipelining
(decode frame n while encoding n+1), Mimi on GPU, or CUDA
graphs/matvec tuning for another ~10 ms. 2 sessions/GPU not
claimed (single-session p95 51 ms > 40 ms threshold).

## What exists

`crates/moshi-backend-cuda/src/forward.rs`:

- **Launch-plan builder** (always compiled, no `cuda` feature):
  `LaunchPlan::build(config, sampling, position)` enumerates every
  buffer (608 at stock shape), every weight upload (523, exactly
  the verified manifest tensors), and every kernel launch of one
  full frame with typed arguments, shapes, and geometry.
  `LaunchPlan::validate` bounds-checks every buffer reference.
- **`CudaForward`** (`cuda` feature): allocates the plan's buffers
  via cudarc, uploads weights from a `WeightByteSource`
  (`GgufByteSource` over a mmap GGUF for Q8,
  `ShardByteSource` over a Q4_K shard directory
  (`manifest.json` + `moshi-q4k-*.bin`, per-shard SHA-256 verified
  by default) for Q4_K, a tensor map, or `ZeroWeights` for smoke),
  and launches the plan on one stream. `moshi-server` selects via
  `MOSHI_WEIGHTS=q8|q4k` (default q8; q4k is CUDA-only).
  One token readback per frame (plus optional logits); the depth
  chain never syncs to host between slices. Launch lists are
  rebuilt per frame for the dynamic scalars (RoPE position, KV
  slot/window, forced pad) — 948 small structs, negligible next to
  the GPU work; buffers/uploads are built once.
- **`StepState`**: the full-step timeline (acoustic delay 2, text
  start token 32000 at step 0 then sampled text — pad is **3**,
  forced-pad warmup), mirroring `moshi-core::model` and wgpu
  `full_step`. Depformer input is the **out-normed** hidden state.

New kernels in `kernels.rs` (same style as the existing set):
`kv_write` (KV ring push; packed variants `kv_write_f16` /
`kv_write_q8` + `decode_attention_f16` / `decode_attention_q8`,
see Memory), `embed_gather_q8` (Q8_0 embed-sum /
depth embed-add with forced-token override), `sample_topk`
(temperature/top-k/top-p, splitmix32 state on-GPU, WGSL `sample`
semantics). `argmax` tie-breaking was fixed to lowest-index (the
plain `>` tree reduction could keep a higher index on ties;
moshi-core semantics are first-max-wins). Greedy sample launches
run `argmax` 1-for-1; the host top-k fallback
(`host_sample_fallback`, moshi-core sampler over downloaded
logits) is documented for parity debugging and not used by the
executor — it would cost a host sync per token.

## Launch accounting vs wgpu

| | temporal | depth | total |
|---|---|---|---|
| CUDA plan (stock) | 388 = 1 + 32·12 + 3 | 560 = 8·(2 + 6·11 + 2) | **948** |
| wgpu base formula | 388 | 560 | 948 |
| wgpu upload plan | 389 | 560 | **949** |

The one-launch difference is the wgpu 128 MiB storage-binding cap
row-sharding the 139.3 MB Q8 text head into two matvec dispatches.
CUDA has no binding cap: one buffer, one launch. Per-kernel at
stock Q8: matvec 337, rms_norm 161, residual_add 160, kv_write 80,
decode_attention 80, silu_mul 80, rope_apply 32, embed_gather_q8 9,
sample_topk 9. Tiny/medium configs: 236 launches (28 + 208), same
as wgpu tiny.

Per temporal layer: attn_norm, qkv, rope_qk, kv_write, attention,
attn_out, residual_attn, ffn_norm, gate_up, silu_mul, down,
residual_ffn. Per depth slice: linear_in, embed_add, 6×11 block
launches (no RoPE), output_head, depth_sample.

## Memory (stock shape)

| | Q8_0 | Q4_K matrices |
|---|---|---|
| weights (matrices + Q8 embeddings/heads + f32 norms) | 8.169 GB | 4.556 GB |
| KV f32 (temporal ring 3001 + depth) | 3.147 GB | 3.147 GB |
| KV f16 | 1.574 GB | 1.574 GB |
| KV Q8 (payload + per-head scales) | 0.811 GB | 0.811 GB |
| total resident (plan, f32 KV) | 11.317 GB | ~7.70 GB |

Weight bytes equal the GGUF tensor-data size exactly at Q8 (same
invariant as the wgpu plan) and the wgpu mixed-quant shard total
at Q4_K. An L4 (24 GB) holds either with room to spare.

Deliberate differences from wgpu, following `moshi-core::model`
where they disagree: temporal KV ring capacity is **3001**
(context+1 attention window; wgpu uses 3000). KV storage follows
`CudaForwardConfig::kv_storage` (`KvStorage::{F32,F16,Q8}`,
default F32; server `MOSHI_KV_STORAGE`, example `--kv`), applied
to temporal + depth with identical launch counts (80 kv_write +
80 attention under storage-specific kernels). Packed modes
quantize on write and dequantize in-kernel; at a full ring the
KV bytes above are also the bytes attention reads per frame
(temporal: f32 3,146,776,576 / f16 1,573,388,288 / Q8
811,278,336). Q8 scales are per-(slot, head) f32, separate for K
and V (24,584,192 B temporal) — finer than the moshi-core CPU
oracle's per-vector grouping, error <= head absmax/254 per
element; see `kernels::KV_WRITE_Q8_CU`. Weight upload is
raw-blocks only: a Q4_K config needs Q4_K matrix tensors from the
byte source; unlike wgpu's `GgufProvider` there is no
dequantize/requantize conversion, and `GgufByteSource` errors on a
type mismatch instead of converting. `ShardByteSource` is that
source: the shard precision policy (Q4_K matrices, Q8_0
embeddings/heads, F32 norms) matches the stock Q4_K plan's 523
uploads exactly (plan-vs-manifest test, no GPU).

## Verified in this VM (no GPU)

```bash
cargo test -p moshi-backend-cuda                    # plan + kernel-source tests
cargo test -p moshi-backend-cuda --features cuda    # + graceful no-GPU device test
cargo check -p moshi-backend-cuda --features cuda   # cudarc dynamic-loading, no toolkit
cargo clippy -p moshi-backend-cuda --all-targets
cargo clippy -p moshi-backend-cuda --all-targets --features cuda
```

Plan tests assert: 948/388/560 stock counts and per-kernel counts,
236 tiny/medium, weight/KV byte accounting, 523 uploads matching
the manifest names/formats/sizes, launch sequence and wiring
(embed-sum 17 streams, out-normed depformer input, no depth RoPE,
sampling params), dynamic scalars (forced pad only slices 1..
during warmup, KV slot/window incl. ring wrap at position 3001,
depth seq_len per slice), StepState timeline, and the sample
mirror semantics.

## L4 verification (exact commands, in order)

Prereqs: NVIDIA driver with `libcuda` + `libnvrtc` visible to the
loader (cudarc dynamic-loading; no toolkit needed to build), the
Q8 checkpoint for step 4 (`model.q8.gguf`, ~8.17 GB).

```bash
nvidia-smi   # expect the L4, driver version noted in the report

# 1. Host-side plan tests + compile checks (same as VM).
cargo test -p moshi-backend-cuda
cargo check -p moshi-backend-cuda --features cuda

# 2. Kernel smoke: with a GPU present this test now runs the Q8
#    matvec known-answer instead of the graceful-error path.
cargo test -p moshi-backend-cuda --features cuda cuda_smoke -- --nocapture

# 3. Full forward, synthetic shape, no checkpoint: medium config,
#    zero weights (greedy tokens must all be 0, logits all zero),
#    then the ignored hardware test (warmup, aligned frames, reset).
cargo run --release -p moshi-backend-cuda --features cuda \
  --example cuda_forward -- --zero-medium --frames 10
cargo test --release -p moshi-backend-cuda --features cuda -- --ignored --nocapture

# 4. Real weights, greedy parity mode, pad user codes. Watch:
#    frame-0 text_logits_norm finite and sane, text token mostly
#    pad (3) early, aligned frame from frame 2, steady-state ms
#    vs the 80 ms/frame budget.
cargo run --release -p moshi-backend-cuda --features cuda \
  --example cuda_forward -- --weights model.q8.gguf --frames 25 --greedy

# 5. CPU cross-check on the same inputs (seconds/frame, greedy):
cargo run --release -p moshi-cli -- step \
  --weights model.q8.gguf --frames 25 --greedy
# Compare text/audio token streams frame by frame. Exact greedy
# agreement is the goal; near-tie argmax flips from f32 reduction
# order are possible and should be reported, not hidden.

# 6. Sampled mode (upstream defaults T=0.8, text top-k 25,
#    audio top-k 250) + a real user-code frame:
cargo run --release -p moshi-backend-cuda --features cuda \
  --example cuda_forward -- --weights model.q8.gguf --frames 25 \
  --user 12,345,678,901,234,567,890,123

# 7. Q4_K shards: convert from the SHA-verified Q8 GGUF (existing
#    moshi-cli converter; ~4.556 GB, 9 shards + manifest.json),
#    then greedy parity dump + bench. Shard SHA-256 verification is
#    on by default (--no-verify-shards skips the extra read pass).
cargo run --release -p moshi-cli -- convert-q4k \
  --in model.q8.gguf --out-dir shards/
cargo run --release -p moshi-backend-cuda --features cuda \
  --example cuda_forward -- --weights model.q8.gguf --frames 100 \
  --greedy --dump-tokens q8-tokens.tsv
cargo run --release -p moshi-backend-cuda --features cuda \
  --example cuda_forward -- --shards shards/ --frames 100 \
  --greedy --dump-tokens q4k-tokens.tsv
diff q8-tokens.tsv q4k-tokens.tsv   # header lines differ; tokens are the signal
cargo run --release -p moshi-backend-cuda --features cuda \
  --example cuda_forward -- --shards shards/ --greedy \
  --warmup 10 --bench-frames 100
# Full-ring KV timing: prefill (untimed) to position 3000, then
# bench 100 frames against the full 3001-position ring.
cargo run --release -p moshi-backend-cuda --features cuda \
  --example cuda_forward -- --shards shards/ --greedy \
  --bench-at-position 3000 --warmup 0 --bench-frames 100
```

Bench output is one line: `bench: start_position=P warmup=M
frames=N mean_ms=.. p50_ms=.. p95_ms=.. max_ms=.. min_ms=..`
(nearest-rank percentiles). `--dump-tokens` writes TSV
`position<TAB>text<TAB>audio0,...,audio7<TAB>aligned...|-` for
every frame run, prefill/warmup included.

Report back: driver/GPU, each command's outcome, frame-0 logits
norm, first 25 greedy tokens vs the CPU run, steady-state ms/frame
(mean/min), and any NVRTC or launch errors verbatim.

## Known gaps / not yet done

- Transformer frame time is under budget (Q4_K f32 p95 48.6 ms
  full ring, graphs on, 2026-12-15); sustained server
  throughput is realtime (3499/3500, 1 drop). Remaining gap:
  per-frame e2e latency p95 at full ring slightly over 80 ms
  (encode+step+decode ~79 ms mean). See e2e close-out update.
- No pinned-memory staging; uploads use `alloc_zeros` (one-time
  memset of ~11 GB at stock shape) and pageable host copies.
- Q4_K shard source (`ShardByteSource`, step 7 above) is
  L4-verified; conversion from the Q8 checkpoint is
  `moshi-cli convert-q4k`.
- No CLI wiring (`moshi-cli` still reports CUDA as compile-checked
  only) and no Mimi/tokenizer integration — user codes in, token
  ids out, same as the CPU `step`.
- **Forced-pad slice range: RESOLVED 2026-12-14.** Upstream
  `ForcedAudioTokens` sets token_for_next = forced[slice_idx], with
  forced[0]=None, forced[1..]=pad — so slice 1 embeds slice 0's
  sampled token and slices 2.. embed pad. CPU `model.rs` was
  right; CUDA plan and wgpu both forced slices 1.. (wrong). Both
  fixed to slices 2.. after the L4 cross-check showed frame 0/1
  divergence exactly there.
- Sampling RNG (splitmix32) differs from moshi-core/upstream;
  greedy is the parity mode. Repetition penalty / CFG not
  implemented (same as the rest of moshi-rs).

Update **2026-12-15 e2e close-out (L4 sustained run complete)**:
pipelined Mimi decode in moshi-server (Mimi split into
encoder/decoder sharing the quantizer; decode worker thread,
bounded queue cap 2, `MOSHI_PIPELINE=0` sequential fallback;
stage + e2e-latency metrics) and CUDA graphs in the forward
(position-independent launch list via device `frame_scalars`
[position, slot, seq_len, start_pos, forced_pad]; capture frame 1
on a dedicated non-blocking stream, replay after;
`MOSHI_CUDA_GRAPHS=0` fallback, capture failure self-falls-back;
split-K geometry pinned by ring capacity so grid dims do not bake
short-seq splits into the graph).

Sustained verification ran 2026-12-15 on Cloud Run L4
(8 CPU/32 GiB, driver 580.126.20, scripts/l4-verify-e2e.sh),
twice. First run exposed a drop-policy latch bug: the policy
compared elapsed session time to `frames * 80 ms` counting
dropped frames, so the >240 ms lag from graph capture inside
the session made every later frame drop (5/3500 out). Fixed:
schedule resyncs on drop (regression test
`drop_policy_resyncs_after_stall`), warmup extended to 3 frames
so capture+replay happen before ready. Retry results:

- Graphs A/B Q4_K f32: short p95 35.5 on / 36.2 off; full ring
  (pos 3000) p50/p95 48.1/48.6 on, 48.8/49.4 off. Capture
  clean (`captured=true`, no failures); graph-vs-nograph token
  parity exact (text 110/110, audio 880/880).
- Sustained server, 3500 paced frames: **3499 audio out, 1
  dropped**, output period p50 79.9 / p95 86.5 ms. Throughput
  critical path at ring = encode ~15.0 + step 48.2 ≈ 63 ms
  (stage averages over run: encode 15.0, step 37.5, decode
  16.2 ms; step rises with position to the 48.2 ring value).
- Per-frame latency (arrival -> audio out, server histogram):
  mean 68.2 ms, 3296/3499 (94%) <=80 ms, 3491/3499 <=120 ms.
  At full ring encode+step+decode sums to ~79 ms mean, so
  **p95 at ring exceeds 80 ms: sustained throughput is
  realtime, strict e2e p95<80 is not yet claimed.** Client-side
  send->recv latency at frames >=3000 was p50 153 / p95 176 ms,
  which includes Moshi's inherent 2-frame acoustic delay
  (160 ms) and is not processing latency.
- Next levers for the last ~5-10 ms of p95: Mimi on GPU or
  fewer Mimi threads contending with step, matvec tuning,
  encode/step overlap across frames is not possible (step
  needs encode output), but decode already overlaps.
