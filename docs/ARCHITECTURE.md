# moshi-rs architecture

Moshi full-duplex speech-to-speech in Rust, browser + desktop, no
Burn/Candle. v0.1 is the frame loop and the shells around it, running a
**tiny synthetic config**. The 7B Moshika/Moshiko weights do not run
anywhere yet; every surface (CLI, wasm `status()`, web panel) says so.

Consistent with the 2026-12-13 spikes (`moshi-spike/GATE0.md`,
`STS-WEB-EVAL.md`, `CHATTERBOX-REVIEW.md`): stock Moshi Q8 is ~8.55 GB
(`model.q8.gguf` 8.17 GB + Mimi 385 MB + text tokenizer 553 kB), the
frame budget is 80 ms with p95 < 50 ms as the pass bar, sts-web proves
browser plumbing but not realtime duplex, and cascaded TTS re-voicing
must never enter the duplex path.

## Crate map

| crate | role | v0.1 state |
|---|---|---|
| `moshi-core` | config (moshika/tiny shapes), quant, KV ring, CPU reference forward, `DuplexEngine` trait, `TinyDuplexEngine`, weight manifest | tiny engine runs; 7B forward in progress |
| `moshi-audio` | 24 kHz framing (`SAMPLE_RATE`, `FRAME_SAMPLES`=1920), ring buffer, resampling, `MimiCodec` trait + `StubMimi` | interface + stub; real Mimi not yet |
| `moshi-backend-wgpu` | wgpu + hand-written WGSL kernels (browser WebGPU + desktop) | scaffold |
| `moshi-backend-cuda` | cudarc CUDA, opt-in `cuda` feature, dynamic loading | scaffold |
| `moshi-wasm` | wasm-bindgen `MoshiEngine` over the tiny engine; honest `status()`/`config_info()` JSON | runs (tiny) |
| `moshi-cli` | `info` / `benchmark` / `file` subcommands, hand-rolled args + WAV I/O | runs (tiny) |
| `web/` | demo shell: worklets, worker, shard-loader design | runs (tiny / labelled fallback) |

Optional `revoice` feature on moshi-core is the only sanctioned place
for cascaded TTS (Chatterbox/Phonon-class); see `docs/PHONON.md`.

## Data flow per 80 ms frame

```
mic ─48k─▶ capture worklet ──downsample──▶ 1920 samples @24k
        ──MessageChannel──▶ worker: DuplexEngine::push_frame
                              1. Mimi encode user frame -> 8 codebook tokens
                              2. temporal transformer step (1 token position,
                                 17-stream delay pattern, KV ring)
                              3. depth transformer: 8 agent audio tokens
                                 + inner-monologue text token
                              4. Mimi decode agent tokens -> 1920 samples
        ◀─MessageChannel── playback worklet ring ─upsample─▶ speakers
```

Desktop replaces worklets with file/device I/O (`moshi-cli file` today);
the engine call is identical. Budget: the whole step must hold 80 ms
(12.5 Hz) with headroom — Gate 0 pass bar p95 < 50 ms, max < 80 ms.
In v0.1 steps 1–4 are the tiny synthetic engine + stub codec; the
plumbing, timing, and token log are real.

## Backend matrix

| backend | where | precision plan | state |
|---|---|---|---|
| CPU reference (`moshi-core`) | desktop, wasm fallback, correctness oracle | f32 activations, quantized weights | tiny runs |
| wgpu/WGSL (`moshi-backend-wgpu`) | browser WebGPU, desktop GPU | Q4_K/Q8 fused dequant-matvec, GPU-resident KV | scaffold |
| CUDA/cudarc (`moshi-backend-cuda`) | desktop NVIDIA | bf16/q8, dynamic-loaded libcuda | scaffold |

Rules from the spikes: one command buffer per frame on GPU (sts-web's
depth engine; per-op submits were their bottleneck), KV cache is the
biggest browser memory item after weights (~3.1 GB f32 at 32 layers —
f16 KV is the first optimization), no Burn/Candle anywhere.

## Browser vs desktop

- **Browser**: wasm engine in a worker, AudioWorklet capture/playback
  with direct MessageChannel ports (audio never transits main thread),
  echo cancellation on (full-duplex hears itself otherwise), weights as
  <512 MB shards via Cache API with SHA-256 + revision-pinned cache
  names (`web/weights.js`), one raw shard resident at a time.
  ~8.55 GB Q8 total means first-load download and tab memory (~6–7 GB
  class, per sts-web) are product constraints, not afterthoughts.
- **Desktop**: same engine, CUDA/wgpu/CPU backends, weights from disk,
  CLI for info/benchmark/file. Gate 0 (stock upstream Q8 on the Mac)
  sets the realtime bar our engine must meet.

## Roadmap to real weights

1. **v0.1 (this)**: frame loop, shells, tiny synthetic engine, honest
   status everywhere, Phonon verdict (interface-only).
2. CPU reference forward for temporal+depth at moshika shapes, verified
   against upstream token streams on fixed inputs; real Mimi
   encode/decode behind `MimiCodec` (8 codebooks).
3. Weight loading: GGUF/safetensors manifest, shard packaging,
   desktop file mode on real weights; measure vs Gate 0 numbers.
4. wgpu kernels: fused dequant-matvec, single-token attention, RMSNorm/
   SwiGLU, GPU sampling; one submit per frame; f16 KV.
5. Browser: shard loader wired to the engine, WebGPU path, frame-ms
   p95/max instrumentation in the demo; only then claim browser duplex.
6. CUDA backend for desktop parity; optional `revoice` mode last.

Each step keeps the status surfaces truthful: a backend claims real
weights only when its `status()`/panel can prove a frame ran on them.
