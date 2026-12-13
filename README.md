# moshi-rs

Our own Rust implementation of [Moshi](https://github.com/kyutai-labs/moshi) —
Kyutai's full-duplex speech-to-speech model — for **browser and desktop**,
with no Burn and no Candle.

> **Status: v0.2 — loader, codec and GPU forward landed; 7B not yet run
> end-to-end.** The GGUF Q8 loader is verified against the real Moshika
> header (523/523 tensors), our own Mimi encode/decode is verified against
> the real 385 MB checkpoint, and the wgpu temporal+depth forward is wired
> as one submission per frame on synthetic weights. The 7B model still does
> **not** run as a conversation: real LM weights have not been driven
> through the full forward, and GPU kernels have not yet executed on
> hardware (no adapter in the build VM). Nothing here claims realtime 7B
> inference. See [What works / what's stubbed](#what-works--whats-stubbed).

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

1. Mic PCM → Mimi encode → 8 user audio tokens *(real codec, CPU; see docs/MIMI.md)*
2. Multi-stream embedding sum: text + 8 own-voice + 8 user codebooks
3. Temporal transformer step (32L, d4096, RoPE, KV ring, context 3000)
4. Sample inner-monologue text token
5. Depth transformer (6L, d1024) over 8 codebooks, one GPU submission
6. Delay alignment (semantic now, acoustic +2 frames, matching upstream)
7. Mimi decode → speaker PCM *(real codec, CPU)*

Details: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Crates

| Crate | What |
|---|---|
| `moshi-core` | Config (Moshika/Moshiko/tiny), ggml Q8_0/Q4_K quant, sampling, KV ring cache, stream delay alignment, CPU reference forward, weight manifest, `DuplexEngine` trait, tiny synthetic engine |
| `moshi-audio` | 24 kHz framing, ring/jitter buffers, resampling, AEC interface, `MimiCodec` trait + stub |
| `moshi-mimi` | Own Mimi codec: SEANet streaming conv encoder/decoder, transformer bottleneck, split RVQ (1 semantic + 7 acoustic), safetensors loader; verified vs real checkpoint |
| `moshi-backend-wgpu` | Hand-written WGSL: fused Q4_K/Q8_0 dequant-matvec (+subgroup variant), RMSNorm, RoPE, decode attention over KV ring, SiLU-mul, multi-stream embed-sum, argmax; single-submit depth scheduler; naga-validated in tests |
| `moshi-backend-cuda` | Same kernel set as CUDA C via cudarc (opt-in `cuda` feature, dynamic-loading; compile-checked, not yet hardware-tested) |
| `moshi-wasm` | wasm-bindgen browser API over the tiny engine, honest status JSON |
| `moshi-cli` | Desktop CLI: `info`, `benchmark`, `file in.wav out.wav`, `inspect`/`verify-manifest <file.gguf>`, `bench-gpu` (feature `wgpu`) |
| `web/` | Web test page (WebGPU/WASM/mic diagnostics, deployed) + demo shell: worker + AudioWorklet topology, Cache-API weight-shard loader |
| `web-app/` | Conversation app page (deployed): real Mimi codec in WASM after explicit checkpoint download, tiny synthetic brain, frame trace, weights manager; 7B slot labelled blocked |

## Backends

| Backend | Where | Status |
|---|---|---|
| CPU reference | everywhere | Real; tiny-config forward, correctness oracle |
| wgpu / WGSL | browser WebGPU, desktop Metal/Vulkan/DX12 | Temporal+depth forward wired, one submission/frame, synthetic weights; kernels naga-validated; **not yet run on GPU hardware** (bench-gpu ready for Mac) |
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
cargo run -p moshi-cli -- verify-manifest model.q8.gguf   # header check
cargo run --release -p moshi-cli --features wgpu -- bench-gpu  # on GPU hardware
cargo check -p moshi-wasm --target wasm32-unknown-unknown
cargo check -p moshi-backend-wgpu --features wgpu
cargo check -p moshi-backend-cuda --features cuda   # no toolkit needed to build
```

Web test page: **https://moshi-rs-test.maximalize.workers.dev** — WebGPU
Q8_0 kernel benchmark, WASM tiny-engine steps, mic frame timing, copyable
report. See [web/README.md](web/README.md). Real weights are not loaded.

Conversation app: **https://moshi-rs-app.maximalize.workers.dev** — real
Mimi encode/decode in the browser (384.6 MB checkpoint on explicit tap,
SHA-256 verified, cached), codec loopback + tiny synthetic duplex modes,
frame trace with honest lag/drop counts. The 7B brain does not run yet.
See [web-app/README.md](web-app/README.md).

## What works / what's stubbed

**Real and tested**
- ggml Q8_0 (34 B/block) and Q4_K (144 B/superblock) quantize/dequantize,
  hand-written f16 conversion, roundtrip + known-block tests
- KV ring cache with wrap, RoPE/RMSNorm/SiLU/attention CPU reference ops
  with hand-computed tests, transformer block forward at tiny config
- Stream delay alignment matching upstream semantics (acoustic delay 2)
- Deterministic sampling (temperature/top-k/top-p, seeded RNG)
- Weight manifest **verified 523/523** against the real Moshika Q8 GGUF
  header (range-fetched; GGUF v2, 362×Q8_0 + 161×F32, 7.688B params);
  mmap GGUF loader + dequant, partial-layer parity vs float64 reference
  at d=4096 (docs/GGUF.md). Moshiko header not yet fetched.
- **Real Mimi encode/decode** (moshi-mimi): streaming == one-shot tokens
  exactly with real weights; harmonic-stack roundtrip SNR 7.53 dB,
  cosine 0.9075; CPU reference only, not realtime (docs/MIMI.md)
- WGSL kernel set, naga parse+validate in tests; temporal+depth forward
  wired end-to-end on synthetic weights, one submission/frame
  (docs/WGPU-FORWARD.md)
- CUDA kernel set + cudarc launch path, compile-checked
- CLI info/benchmark/file, wasm API, web worker/worklet/shard-loader shell

**Stubbed / not yet**
- **Real-weights LM inference** — loader and manifest are verified, but
  the 7B weights have not been driven through the full temporal+depth
  forward; fused row-order/RMSNorm-eps/RoPE assumptions are labelled in
  code until full-step parity vs upstream proves them
- **GPU execution** — forward wired and naga-validated, never run on
  hardware; no frame times claimed. First run: `bench-gpu` on a Mac.
  Gate 0 (upstream Q8 on a Mac) is still the pending headroom measurement
- **Mimi on GPU / realtime** — codec is CPU f32 single-thread; measured
  ~81 ms encode + ~106 ms decode per frame on the shared build VM
  (wide variance), so not realtime yet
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
2. ~~GGUF Q8 loader + manifest verification~~ **done in v0.2**; next is
   full-step CPU parity vs upstream with the local checkpoint.
3. ~~wgpu forward wiring~~ **done in v0.2** (synthetic weights); next is
   first hardware run (`bench-gpu` on Mac) + frame-time vs 80 ms budget,
   then real-weights upload (embedding-table sharding needed).
4. ~~Real Mimi encode/decode~~ **done in v0.2** (CPU); next is wgpu Mimi
   and cross-implementation token parity vs upstream fixtures.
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
