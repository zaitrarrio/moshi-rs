# GPU Mimi (hybrid SEANet) — Track B

Status: **implemented, compile-checked, NOT yet run on GPU hardware.**
Dev VM has no GPU/libcuda; every number below marked "expected" is an
estimate to be replaced by the L4 run at the bottom. Default off:
`MOSHI_MIMI_GPU=1` opts in (requires `MOSHI_BACKEND=cuda` + server
built `--features cuda`; otherwise startup fails loudly, never
silently CPU).

## Why hybrid, not full-GPU Mimi first

Measured CPU (L4 host, 8 vCPU): encode ~15.0 ms, decode ~16.2 ms,
SEANet convs 73–83% of each; transformer step 48.2 ms (ring p95
48.6). Critical path today ≈ encode 15 + step 48.2 ≈ 63 ms against
the 80 ms frame (decode is pipelined off-path).

| stage | CPU ms | MACs/frame | GPU-hybrid |
|---|---|---|---|
| SEANet encode | ~11–12 | 161.3M | **GPU** |
| enc transformer (2 pos × 8L) + downsample + RVQ | ~3–4 | ~55M | CPU |
| RVQ decode + upsample + dec transformer | ~3–4 | ~52M | CPU |
| SEANet decode | ~12–13 | 165.0M | **GPU** |

The SEANet boundary latent is `[512, 2]` f32 (4 KB) each way, so
moving SEANet alone removes ~11–13 ms/direction and leaves token
selection (transformer + RVQ nearest-codebook) on the exact CPU
math. Full-GPU transformer/RVQ is feasible (below) but buys only
the remaining ~3–4 ms/direction — decode's share is already
off the critical path — at the highest exact-token parity risk
(GELU erf, RoPE f64, LayerNorm reductions, softmax exp). Hybrid
first, measure, then decide.

Expected hybrid timing (estimate, L4): SEANet GPU compute
161M MAC at even 2–10% of L4 f32 peak ≈ 0.1–0.5 ms, plus
31 launches/direction and one htod+dtoh sync ≈ 0.1–0.3 ms, plus
small-shape serial-FMA tail latency (largest: 1024–2048-thread
convs with 3–8k-long patch chains). Budget **0.3–1.0 ms** per
SEANet direction. Hybrid totals: encode ~4–5 ms (was 15), decode
~4–5 ms (was 16.2); critical path ≈ 48.2 + ~4.5 ≈ **53 ms** +
overhead, vs ~63 ms today. CPU cores freed: `MOSHI_MIMI_THREADS`
can likely drop from 7 (tail/head only) — measure, don't assume.
Risk to watch in the A/B: pipelined GPU decode now shares SMs with
the transformer step; if step p95 regresses, options are a
lower-priority stream for decode or sequential decode (still
~4–5 ms, affordable inside 80 ms).

## What is implemented

- `moshi-mimi::hybrid`: SEANet weight export
  (`EncoderSeanetWeights`/`DecoderSeanetWeights`, convtr in the
  CPU phase-major `[kernel, out_c, in_c]` layout) +
  `MimiEncoderTail`/`MimiDecoderHead` CPU remainders.
  `MimiEncoder::into_hybrid` / `MimiDecoder::into_hybrid`;
  `encode_seanet_frame`/`decode_seanet_frame` CPU parity
  references. Boundary-exactness unit-tested
  (`crates/moshi-mimi/tests/hybrid.rs`, bitwise vs unsplit).
  Caveat: export carries weights only, not SEANet streaming
  state — split before streaming or reset both sides.
- `moshi-backend-cuda::mimi`: pure-data `SeanetPlan` (31
  launches/direction at v0.1, shapes/MACs/state unit-tested) +
  CUDA kernels (`mimi_conv1d`, `mimi_convtr1d`, `mimi_elu`,
  `mimi_add`, NVRTC-compiled separately from the transformer
  module) + `GpuSeanet`/`GpuMimiEncoder`/`GpuMimiDecoder`
  executor behind `cuda`. Weights uploaded once into one
  concatenated buffer (~52 MB/direction resident incl. buffers);
  streaming state resident in ping-pong buffers, next-frame state
  written fused into each conv launch (no state-copy launches,
  no host round-trip). One dedicated stream per direction;
  decoder half is `Send` for the pipeline worker.
- Server wiring: `CodecEncoder`/`CodecDecoder` enums,
  `Config::mimi_gpu` from `MOSHI_MIMI_GPU` (default off),
  fail-fast on cpu backend / missing feature, `mimi_gpu` in the
  session hello, plan summary logged at load. GPU decode error in
  the pipeline worker logs + emits silence (state reset next
  session); encode error fails the frame.
- `examples/mimi_gpu_parity`: CPU-vs-GPU latent/PCM diffs, exact
  token comparison through identical CPU tails (exit 2 on any
  mismatch), hybrid-vs-CPU bench p50/p95.
- Ignored GPU unit test `gpu_seanet_tiny_parity` (synthetic tiny).
- A CPU transcription of the exact plan/kernel semantics in the
  plan unit tests reproduces CPU SEANet **bitwise** over 5 frames
  both directions (tiny config) — plan order, buffer rotation,
  state history/overlap formulas, and accumulation modes are
  verified pre-GPU; only `expf` and actual CUDA execution remain
  hardware-gated.

Not implemented (deliberately): GPU transformer, GPU RVQ,
CUDA-graph capture of the SEANet plan (feasible: fixed plan +
staging buffers; needs two alternating graphs for state
ping-pong parity, capture after warmup — do only if launch
overhead measures >~0.3 ms), kernel tiling/shared-memory
optimization (one thread/output element, serial patch loop —
chosen for exact accumulation order; optimize only with parity
re-verification).

## Token parity: design and risks

Exact tokens vs CPU are required eventually. The kernels mirror
the CPU accumulation order per shape:

- Conv1d: CPU dispatch is shape-dependent — microkernel/direct
  (sequential FMA, bias first) vs dot-GEMM for small `out_t`
  (`dot()` 8-partial tree, bias last). `AccumMode::for_shape`
  mirrors that rule (unit-tested); e.g. encoder final (512×2) and
  last down (1024×2) and decoder init (1024×2) are dot8-mode,
  decoder final (1×1920) is sequential. If CPU dispatch
  thresholds change, this must change with them.
- ConvTranspose1d: CPU phase-GEMM order (bias, then ic, then
  phase taps), zero contributions outside the input still FMA'd,
  overlap add as `(raw + (prev - bias))` with separate rounding,
  first frame after reset has no overlap add.
- Explicit `fmaf`/`__fadd_rn`/`__fsub_rn` everywhere; NVRTC
  default options, **no fast-math** — compiler cannot reassociate.
- **The one non-bitwise step: ELU `expf`** (CUDA) vs Rust f32
  `exp` (libm), ~1 ulp on negative inputs. Downstream latents
  differ ~1e-7 relative; a token flips only if a latent sits
  within that of a codebook Voronoi boundary. The parity example
  measures latent exact-fraction + token match over 200 frames;
  if flips appear, options in order: (1) correctly-rounded exp
  polynomial matching libm results, (2) accept a measured flip
  rate if inaudible — but that breaks exact-token parity, so (1)
  is the default path if needed.
- Streaming state equivalence: GPU history/overlap state is the
  same math as CPU `prev_xs`/`prev_ys`, restructured to fixed
  frame geometry (history = `kernel - stride` samples). Verified
  by construction + plan tests; hardware parity run is the proof.

## Full-GPU Mimi (next step, if hybrid measures well)

- Transformer: 2 positions × 8 layers, ~50M MAC/direction,
  KV resident 8L × 251 × 512 × 2 × 4 B ≈ 8.2 MB/direction,
  ~6 fused launches/layer ≈ 100/direction. Parity hazards:
  LayerNorm serial-sum order, RoPE f64 table (upload host-computed
  sin/cos f64→f32 exactly as CPU applies), GELU erf f64 polynomial
  + f64 exp, attention `dot()` 8-partial + softmax exp/serial
  denom, residual adds without FMA contraction.
- RVQ encode: projections (512↔256) + nearest of 2048×256 per
  codebook ×8 ≈ 4.2M MAC; one thread/entry with CPU `dot()` order
  for `norms[i] - 2*dot(x,e)`, lexicographic (dist, index)
  block reduction for exact tie-breaking. Decode: embedding sum
  + output projection, pad token = zero contribution.
- Expected gain over hybrid: ~3 ms encode (on-path), ~3 ms
  decode (off-path). Only worth it if e2e p95 still misses after
  hybrid + step tuning, or to free the CPU entirely.

## L4 verification (exact commands)

Already added to `scripts/l4-verify-e2e.sh` (image builds the
example via `deploy/cloud-run-verify/Dockerfile`):

```bash
# 1. Parity + bench (exit 2 = token mismatch vs CPU)
MOSHI_MIMI_THREADS=7 ./target/release/examples/mimi_gpu_parity \
  --weights $W/mimi.safetensors --frames 200 --warmup 20

# 2. Sustained server A/B: existing CPU-Mimi run, then identical
#    run with MOSHI_MIMI_GPU=1 (3500 paced frames, measure >=3000)
MOSHI_BACKEND=cuda MOSHI_WEIGHTS=q4k MOSHI_KV_STORAGE=f32 MOSHI_REQUIRE_REAL=1 \
MOSHI_MODEL_DIR=$W/model MOSHI_PORT=8998 AUTH_TOKEN=<redacted> \
MOSHI_CUDA_GRAPHS=1 MOSHI_PIPELINE=1 MOSHI_MIMI_THREADS=7 MOSHI_MIMI_GPU=1 \
./target/release/moshi-server
python3 scripts/e2e_client.py --frames 3500 --measure-from 3000 --token verify
curl -s http://127.0.0.1:8998/metrics
```

Pass criteria: `TOKEN PARITY OK` (200/200 frames × 8 tokens),
latent max |diff| ~1e-6 or better, hybrid encode/decode p95
≤ ~6 ms each, sustained e2e p95 < 80 ms with no step-time
regression vs the CPU-Mimi run, no `mimi_decode_error` /
`mimi_gpu_reset_error` in the server log, hello shows
`"mimi_gpu": true`. Also run once with `MOSHI_PIPELINE=0` to
exercise sequential GPU decode, and a second session on the same
server to exercise reset.
