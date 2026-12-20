# moshi-rs

Our own Rust implementation of [Moshi](https://github.com/kyutai-labs/moshi) —
Kyutai's full-duplex speech-to-speech model — for **browser and desktop**,
with no Burn and no Candle.

> **Status: v0.3 — offline 7B WAV inference; live conversation pending.**
> Complete temporal+depth CPU step with upstream semantics resolved and
> stage parity ~1e-6 rel vs NumPy f64 on range-fetched real tensors
> (docs/PARITY.md); sharded wgpu upload (every binding ≤128 MiB), f16 KV
> and GPU sampling with `bench-gpu --weights` ready for a Mac; Q4_K shard
> pipeline (exact 4.556 GB / 9-shard plan, converter, web loader scaffold)
> and a SentencePiece detokenizer (docs/Q4K-SHARDS.md). The desktop
> `infer` command runs the full CPU audio path with the Moshika Q8
> checkpoint and Mimi. Real-time 7B inference and live browser
> conversation are pending.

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
| `moshi-core` | Config (Moshika/Moshiko/tiny), ggml Q8_0/Q4_K quant, sampling, KV ring cache, stream delay alignment, CPU reference forward, weight manifest, Q4_K shard plan/converter, SentencePiece detokenizer, `DuplexEngine` trait, tiny synthetic engine |
| `moshi-audio` | 24 kHz framing, ring/jitter buffers, resampling, AEC interface, `MimiCodec` trait + stub |
| `moshi-mimi` | Own Mimi codec: SEANet streaming conv encoder/decoder, transformer bottleneck, split RVQ (1 semantic + 7 acoustic), safetensors loader; verified vs real checkpoint |
| `moshi-backend-wgpu` | Hand-written WGSL: fused Q4_K/Q8_0 dequant-matvec (+subgroup variant), RMSNorm, RoPE, decode attention over KV ring, SiLU-mul, multi-stream embed-sum, argmax; single-submit depth scheduler; naga-validated in tests |
| `moshi-backend-cuda` | Same kernel set as CUDA C via cudarc (opt-in `cuda` feature, dynamic-loading; compile-checked, not yet hardware-tested) |
| `moshi-wasm` | wasm-bindgen browser API over the tiny engine, honest status JSON |
| `moshi-cli` | Desktop CLI: `info`, `benchmark`, `file` (synthetic), `infer` (real Moshika + Mimi), `inspect`/`verify-manifest <file.gguf>`, `convert-q4k`/`q4k-plan`, `detokenize`, `bench-gpu` (feature `wgpu`) |
| `web/` | Web test page (WebGPU/WASM/mic diagnostics, deployed) + demo shell: worker + AudioWorklet topology, Cache-API weight-shard loader |
| `web-app/` | Conversation app page (deployed): real Mimi codec in WASM after explicit checkpoint download, tiny synthetic brain, frame trace, weights manager, capability-gated 7B WebGPU mode (tap-only 4.556 GB shard download, device-unverified) |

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
cargo run --release -p moshi-cli -- step --weights model.q8.gguf --frames 10 --greedy
cargo run -p moshi-cli -- parity   # synthetic full-shape check; --pack/--weights for real
cargo run --release -p moshi-cli --features wgpu -- bench-gpu  # on GPU hardware
cargo run --release -p moshi-cli --features wgpu -- bench-gpu --weights model.q8.gguf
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
frame trace with honest lag/drop counts, and a capability-gated Moshi 7B
mode: WebGPU verdict on load (adapter/limits/exact reason), tap-only
4.556 GB Q4_K shard download with per-shard SHA-256 against the pinned
manifest streamed shard-by-shard into `Moshi7B`, enabled only when
capability + Mimi + loaded shards all pass — never fake-enabled.
Exact remaining blockers: device verification on a real GPU (step ms vs
the 80 ms budget unmeasured), phone likely cannot hold ~6.1GB GPU resident
(desktop Chrome/Edge with discrete/Apple-Silicon GPU target), and
converter/shard provenance (shards must come from `convert-q4k` on the
real Q8 checkpoint, published with pinned hashes; unpublished = download
disabled). See [web-app/README.md](web-app/README.md).

## Run offline with real weights

Download `model.q8.gguf` and `tokenizer-e351c8d8-checkpoint125.safetensors`
from the [Kyutai Moshika Q8 checkpoint](https://huggingface.co/kyutai/moshika-candle-q8).
The optional `tokenizer_spm_32k_3.model` from the same repository renders
the generated inner-monologue tokens as text.

```bash
cargo run --release -p moshi-cli -- infer input.wav reply.wav \
  --weights model.q8.gguf \
  --mimi tokenizer-e351c8d8-checkpoint125.safetensors \
  --tokenizer tokenizer_spm_32k_3.model
```

The command accepts PCM16 or float32 WAV, downmixes and resamples to
24 kHz, and writes mono PCM16 output plus `reply.tokens.jsonl`. The
output WAV matches the resampled input duration. The last partial frame
is padded for the model, and additional silent steps drain its acoustic
delay line. Supply trailing silence in the input if you want time for
a reply after the input speech ends. Use `--greedy` for argmax sampling.
Frame timings include Mimi encode, Moshika inference, and Mimi decode.
This is a single-threaded CPU reference path.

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
- CLI info/benchmark/file/infer, wasm API, web worker/worklet/shard-loader shell
- **Q4_K shard pipeline** (`docs/Q4K-SHARDS.md`): exact plan from the
  verified manifest — 4,555,981,568 bytes in 9 shards ≤512 MiB
  (embeddings/heads Q8_0 verbatim, norms F32, matrices Q4_K;
  corrects the ~4.4 GB all-Q4 estimate) — streaming
  `convert-q4k` (mmap + chunked, per-shard SHA-256 manifest),
  tested on synthetic GGUF; measured Q8→Q4_K error on a real
  range-fetched 4096×4096 matrix: cosine 0.99673, SNR 21.81 dB.
  Shards not yet converted/published; web loader scaffold refuses
  to download until hashes are pinned
- **SentencePiece detokenizer** (hand-rolled protobuf parse, byte
  fallback, streaming): verified against the real 32k tokenizer
  (fixtures by piece lookup); wired into the web transcript and
  `moshi-cli detokenize`. Decode only, no encoder

**Stubbed / not yet**
- **Real-weights GPU LM inference** — sharded wgpu upload (every
  binding ≤128 MiB), f16 KV, GPU sampling, and streaming GGUF upload
  (`bench-gpu --weights`) are wired and headlessly tested. Hardware
  execution remains to be measured.
- **GPU execution** — forward wired and naga-validated, never run on
  hardware; no frame times claimed. First run: `bench-gpu` on a Mac.
  Gate 0 (upstream Q8 on a Mac) is still the pending headroom measurement
- **Mimi on GPU / realtime** — codec is CPU f32 single-thread; measured
  ~81 ms encode + ~106 ms decode per frame on the shared build VM
  (wide variance), so not realtime yet
- GPU sampling kernel (temperature/top-k/top-p, seeded) and f16 KV
  are wired and CPU-mirror-tested, but like the rest of the GPU
  forward they have not executed on hardware yet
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
2. ~~GGUF Q8 loader + manifest verification~~ **done in v0.2**;
   ~~full-step CPU implementation + assumption resolution + stage
   parity~~ **done in v0.3 track 2** (docs/PARITY.md); upstream greedy argmax agreement remains pending.
3. ~~wgpu forward wiring~~ **done in v0.2**; ~~sharded real-weights
   upload + f16 KV + GPU sampling~~ **done in v0.3 track 1**
   (docs/WGPU-FORWARD.md); next is first hardware run
   (`bench-gpu --weights` on Mac) + frame-time vs 80 ms budget.
4. ~~Real Mimi encode/decode~~ **done in v0.2** (CPU); next is wgpu Mimi
   and cross-implementation token parity vs upstream fixtures.
5. Browser: Q4_K shard pipeline + detokenizer done
   (docs/Q4K-SHARDS.md); web-app 7B mode wired behind the capability
   gate (manifest/shard download, `Moshi7B` frame loop, lag/drop/
   resident trace). Next is converting/publishing shards with pinned
   hashes, device verification on a real desktop GPU, and AEC.
   Desktop discrete GPU / Apple Silicon first; phone likely cannot
   hold ~6.1GB GPU resident and needs a distilled model that doesn't
   exist yet.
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
