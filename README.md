# moshi-rs

Our own Rust implementation of [Moshi](https://github.com/kyutai-labs/moshi) —
Kyutai's full-duplex speech-to-speech model — for **browser and desktop**,
with no Burn and no Candle.

> **Status: v0.1 — engine skeleton, honestly labelled.** The architecture,
> kernels, quant formats, streaming alignment, CPU reference forward, CLI,
> wasm API and web demo shell are real and tested. The 7B model does **not**
> run yet: no real weights are loaded anywhere in this repo, the Mimi codec
> is an interface plus a documented stub, and the only end-to-end engine is
> a tiny synthetic config with seeded-noise weights. Nothing here claims
> realtime 7B inference. See [What works / what's stubbed](#what-works--whats-stubbed).

## Why

Moshi listens and speaks simultaneously: one model, two parallel audio
streams (yours and its own), 80 ms frames, inner-monologue text tokens
alongside audio tokens. That makes barge-in and overlap native instead of
bolted on. Upstream ships PyTorch, MLX, and a Candle-based Rust server.
moshi-rs is the lean hand-rolled version: same kernels in the browser
(WebGPU) and on desktop (wgpu native, or cudarc CUDA), CPU reference as the
correctness oracle.

## Architecture

Per 80 ms frame (24 kHz mono, 1920 samples):

1. Mic PCM → Mimi encode → 8 user audio tokens *(codec stubbed in v0.1)*
2. Multi-stream embedding sum: text + 8 own-voice + 8 user codebooks
3. Temporal transformer step (32L, d4096, RoPE, KV ring, context 3000)
4. Sample inner-monologue text token
5. Depth transformer (6L, d1024) over 8 codebooks, one GPU submission
6. Delay alignment (semantic now, acoustic +2 frames, matching upstream)
7. Mimi decode → speaker PCM *(stubbed in v0.1)*

Details: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Crates

| Crate | What |
|---|---|
| `moshi-core` | Config (Moshika/Moshiko/tiny), ggml Q8_0/Q4_K quant, sampling, KV ring cache, stream delay alignment, CPU reference forward, weight manifest, `DuplexEngine` trait, tiny synthetic engine |
| `moshi-audio` | 24 kHz framing, ring/jitter buffers, resampling, AEC interface, `MimiCodec` trait + stub |
| `moshi-backend-wgpu` | Hand-written WGSL: fused Q4_K/Q8_0 dequant-matvec (+subgroup variant), RMSNorm, RoPE, decode attention over KV ring, SiLU-mul, multi-stream embed-sum, argmax; single-submit depth scheduler; naga-validated in tests |
| `moshi-backend-cuda` | Same kernel set as CUDA C via cudarc (opt-in `cuda` feature, dynamic-loading; compile-checked, not yet hardware-tested) |
| `moshi-wasm` | wasm-bindgen browser API over the tiny engine, honest status JSON |
| `moshi-cli` | Desktop CLI: `info`, `benchmark` (paced-silence steps), `file in.wav out.wav` |
| `web/` | Demo shell: worker + AudioWorklet topology, Cache-API weight-shard loader, status/frame-ms UI |

## Backends

| Backend | Where | Status |
|---|---|---|
| CPU reference | everywhere | Real; tiny-config forward, correctness oracle |
| wgpu / WGSL | browser WebGPU, desktop Metal/Vulkan/DX12 | Kernels naga-validated; device/pipeline code compile-checked; **not yet run on GPU hardware** |
| cudarc CUDA | desktop NVIDIA, `--features cuda` | Compile-checked only; untested on hardware |

Kernel design notes: fused dequant-matvecs decode f16 scales manually so no
`shader-f16` capability is required; the depth transformer encodes all 8
codebook steps as **one** command-buffer submission (the sts-web lesson:
framework-generated dispatch created ~150 command buffers per frame).

## Quick start

```bash
cargo test --workspace
cargo run -p moshi-cli -- info
cargo run -p moshi-cli -- benchmark --frames 200
cargo run -p moshi-cli -- file in.wav out.wav
cargo check -p moshi-wasm --target wasm32-unknown-unknown
cargo check -p moshi-backend-wgpu --features wgpu
cargo check -p moshi-backend-cuda --features cuda   # no toolkit needed to build
```

Web demo: see [web/README.md](web/README.md). It runs the tiny synthetic
engine (or a labelled silence fallback) — real weights are not loaded.

## What works / what's stubbed

**Real and tested**
- ggml Q8_0 (34 B/block) and Q4_K (144 B/superblock) quantize/dequantize,
  hand-written f16 conversion, roundtrip + known-block tests
- KV ring cache with wrap, RoPE/RMSNorm/SiLU/attention CPU reference ops
  with hand-computed tests, transformer block forward at tiny config
- Stream delay alignment matching upstream semantics (acoustic delay 2)
- Deterministic sampling (temperature/top-k/top-p, seeded RNG)
- Weight manifest for `kyutai/moshika-candle-q8` / `moshiko-candle-q8`
  (files, sizes, generated tensor specs, ~7.69B param estimate)
- WGSL kernel set, naga parse+validate in tests; depth one-submit plan
- CUDA kernel set + cudarc launch path, compile-checked
- CLI info/benchmark/file, wasm API, web worker/worklet/shard-loader shell

**Stubbed / not yet**
- **Real-weights inference** — no loader wired to the forward pass yet;
  manifest tensor names are logical paths, `verified: false` until checked
  against a real GGUF/safetensors header
- **Mimi codec** — `MimiCodec` trait + `StubMimi` (energy/zero-crossing
  tokens, phase-continuous synth). Not a codec. Phonon's Mimi is not
  exposed for reuse — see [docs/PHONON.md](docs/PHONON.md)
- **GPU execution** — kernels validated, never run on hardware; no frame
  times claimed. Gate 0 (upstream Q8 on a Mac) is still the pending
  headroom measurement
- Sampling on GPU is greedy argmax only (temperature/top-k must stay
  GPU-side to preserve the one-submit depth plan)
- AEC is an interface + no-op; use headphones

## Chatterbox Nano / Phonon

Leveraged where honest, kept out where it would break duplex:

- **chatterbox-rs** (our Rust TTS engine): quant format + dequant-oracle
  pattern, safetensors loader shape, sampling, audio DSP, tiny-wasm
  packaging, bench-harness patterns. Its wgpu/cudarc backends were never
  wired into its forward pass, so kernels here are new, informed by
  sts-web's proven shapes.
- **Chatterbox Nano as re-voice**: behind the `revoice` feature as a trait
  only. Cascaded TTS over inner-monologue text kills barge-in, so it is an
  optional mode, never the duplex path.
- **Phonon/ptts**: interface-only. Its Mimi is not exposed (TTS generation
  entry points only, different checkpoint, no encode path). Lessons copied:
  worker-owned model, 80 ms frame stats, Cache-API pinned revisions.
  Full analysis: [docs/PHONON.md](docs/PHONON.md).

## Roadmap to real-weights realtime

1. **Gate 0**: upstream Kyutai Rust backend, Moshika Q8, on a Mac —
   benchmark p95 step < 50 ms or stop/rethink (Metal runs F32 upstream).
2. GGUF Q8 loader → manifest verification against real header → CPU
   reference parity on one temporal layer, then full step.
3. wgpu forward wiring (temporal + depth one-submit) on desktop, frame-time
   measurement vs the 80 ms budget; kernel-vs-CPU-reference correctness.
4. Real Mimi encode/decode (own implementation; SEANet + RVQ).
5. Browser: Q4_K weights, shard loading via the web shell, AudioWorklet
   duplex loop with AEC. Desktop discrete GPU / Apple Silicon first;
   phone browser needs a distilled model that doesn't exist yet.
6. cudarc path hardware verification on NVIDIA.

## Attribution & licence

- Moshi architecture/config reference: [Kyutai](https://github.com/kyutai-labs/moshi)
  (code Apache-2.0; weights CC-BY-4.0 — weights are not included here).
  No Candle-based upstream code copied.
- Kernel/scheduling patterns: [sts-web](https://github.com/idle-intelligence/sts-web)
  (MIT), pattern-level, attributed in module docs.
- Patterns from [chatterbox-rs](https://github.com/zaitrarrio/chatterbox-rs)
  (ours) and lessons from Phonon/ptts (MIT OR Apache-2.0; no code/weights copied).

moshi-rs itself: MIT OR Apache-2.0, at your option.
