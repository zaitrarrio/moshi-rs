# Phonon (ptts) investigation — can we reuse its Mimi?

Date: 2026-12-13. Sources: `phonon-tts@0.6.0` as installed in
`realtime-speech-browser` (`package.json`, `src/tts.ts`,
`node_modules/phonon-tts/{index.d.ts,worker.js,README.md,THIRD_PARTY_LICENSES.md,wasm/phonon_tts.d.ts}`),
crates.io/docs.rs for `ptts`, Gradium docs. No compiled wasm or weights
were copied; this is API-surface inspection only.

## What Phonon is

Gradium's on-device TTS. The runtime is `ptts` (repo
`gradium-ai/xn-ptts`), pure Rust, no PyTorch/ONNX. It builds on Pocket
TTS and Kyutai's Mimi codec: a flow-matching transformer emits latents
frame by frame and a Mimi decoder renders them to 24 kHz PCM in 80 ms
chunks — the same frame geometry as Moshi (1920 samples @ 24 kHz,
12.5 Hz), which is why it is interesting to us.

Distribution: npm `phonon-tts` (browser), crates.io `ptts` (Rust
library + optional CLI), PyPI `ptts`, Swift package, C FFI. The npm
package we ship today is 0.6.0; crates.io was at 0.8.5 when checked.

## API surface (npm 0.6.0, as used in realtime-speech)

`PhononTTS.load({lang, quant:'q8'|'f32', device:'cpu'|'webgpu'|'auto',
model, cache, onProgress, threads})` → instance with
`stream(text,{voice,temperature,seed,signal})` (async iterable of
80 ms `Float32Array` chunks + `done` stats), `synth`, `synthWav`,
`addVoice`, `dispose`, and honest introspection: `device`/
`deviceReason`, `threads`/`threadsReason`, `sampleRate` (24000),
`voices`, `languages`. `SpeechStats` reports frames, first-audio ms,
per-frame step ms avg/min/max.

The raw wasm export (`phonon-tts/raw`, `wasm/phonon_tts.d.ts`) exposes
exactly one class, `Model`: `load(weights, tokenizer, config, quant,
lang, rewrites, conditions, device)`, `start_generation`,
`next_chunk`, `generation_step()` (whole 80 ms frames of PCM),
`stop_generation`, `add_voice`, `frame_size`, `sample_rate`, `device`.
**There is no codec entry point**: no Mimi encode, no decode-from-tokens,
no latent in/out. Mimi is fused inside `generation_step`.

## Is the Mimi codec reusable as a Rust dependency?

Partly, with a caveat:

- `ptts` **is** a real crates.io library (`cargo add ptts --features hf`;
  `hub` feature for `hf://` downloads, `cli` for the binary). Code is
  MIT OR Apache-2.0.
- But its public API is the TTS pipeline: `checkpoint::Checkpoint`,
  `synth::{Synth, SpeechOptions, DeviceKind, Quant}`, `preprocess::Lang`,
  `wav`. The `mimi`/`seanet` modules exist internally (per repo
  structure) but are not part of the documented public surface on
  docs.rs, and the checkpoint format is Phonon's own config/GGUF —
  its Mimi weights/shapes are the Pocket-TTS/Phonon variant, not
  Moshi's `tokenizer-e351c8d8-checkpoint125` (8 codebooks) checkpoint.
  Even if the module were public, it would not load Moshi's Mimi
  weights as-is, and Moshi needs Mimi **encode** (user audio → tokens)
  in the duplex loop, which a TTS decoder path does not exercise.

## Licence analysis

- Runtime code (npm package, `ptts` crate): **MIT OR Apache-2.0** —
  compatible with moshi-rs's MIT OR Apache-2.0; vendoring or depending
  is licence-clean with attribution/notices preserved.
- `THIRD_PARTY_LICENSES.md` in the npm package lists the crates compiled
  into the wasm (ptts, ptts-wasm, xn-gemm-*, …) under Apache-2.0 / MIT /
  Unicode-3.0 / zlib — all permissive, no copyleft surprise.
- **Weights are separate**: Phonon 31m Apache-2.0; Phonon 40m and 40m
  multilingual **CC BY-NC 4.0** (non-commercial) and gated. Voices have
  their own terms. Any reuse must not drag 40m weights/voices into a
  commercial path. (We copy no weights regardless.)

## Verdict: interface-only (for now), dependency later for re-voice

1. **Do not vendor, do not depend on `ptts` for Mimi.** Its codec is not
   exposed, is the wrong checkpoint variant, and decode-only in
   practice. moshi-audio keeps its own `MimiCodec` trait + `StubMimi`;
   the real Mimi implementation is ours to write (or evaluate
   `mimi-rs`-style code separately), against Moshi's checkpoint.
2. **Do copy the interface lessons** (below) — they are proven in our
   own realtime-speech deployment.
3. **Optional later**: `ptts` as a dependency behind moshi-core's
   `revoice` feature (clause-level re-voicing of inner-monologue text,
   explicitly outside the duplex path — same conclusion as the
   Chatterbox review). That is a product decision, not a codec shortcut;
   if taken, pin a version, use 31m/Apache weights only, and keep it
   feature-gated so the duplex engine never depends on it.

## What Phonon's topology teaches our web demo

- **Worker-owned model, main thread only receives audio.** Phonon runs
  generation in a dedicated worker; `web/worker.js` does the same.
- **80 ms frame as the unit of everything**: generation step = 1 frame
  on CPU, several batched on WebGPU, stats reported per frame
  (avg/min/max step ms, first-audio ms). Our worker reports frame-ms
  avg/max against the 80 ms budget the same way; when wgpu lands,
  batching several frames per submit (Phonon) / one command buffer per
  frame (sts-web depth engine) is the known-good shape.
- **Honest device/threads introspection** (`deviceReason`,
  `threadsReason`): the demo status panel mirrors this — backend,
  model status, and "real weights NOT loaded" are always visible.
- **Cache API for weights, pinned revisions**: Phonon caches downloads
  and pins HF files to a commit so a cache entry never serves a changed
  model. `web/weights.js` adopts both, plus per-shard SHA-256 and a
  <512 MB shard cap (Moshi's ~8.55 GB checkpoint vs Phonon's ~65 MB
  q8 makes sharding mandatory for us, optional for them).
- **Threaded + single-thread wasm builds**, Relaxed-SIMD variants,
  cross-origin isolation for threads: relevant when moshi-wasm grows
  CPU Mimi; v0.1 ships single-thread and says so.
- **Self-hosted model files beat Hub lookups from the worker**
  (realtime-speech lesson, 2026-11-02): serve shards same-origin.
