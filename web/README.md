# moshi-rs web test page

Browser diagnostics for moshi-rs, deployed at
**https://moshi-rs-test.maximalize.workers.dev** (verify current URL after
deploy; `cf-wrangler deploy` prints it).

**Honest status (v0.2):** the real 7B Moshika/Moshiko weights do **not**
run in the browser yet. This page measures the groundwork on the visitor's
device:

1. **Environment** — WebGPU adapter/features/limits, isolation, CPU/RAM hints.
2. **WebGPU compute** — the actual `DEQUANT_MATVEC_Q8_0_WGSL` kernel,
   extracted verbatim from `crates/moshi-backend-wgpu/src/shaders.rs` by
   `extract-kernel.py` into `kernels.js` (no hand-copied drift), verified
   against a JS reference, then benchmarked at Moshi shapes
   (4096×4096, 11264×4096) reporting ms/dispatch and effective GB/s
   against the 80 ms frame budget (~102 GB/s Q8, ~55 GB/s Q4_K streaming).
3. **WASM engine** — `crates/moshi-wasm` tiny-synthetic duplex engine,
   200 steps timed p50/p95. Synthetic model, labelled as such.
4. **Microphone** — echo cancellation on, AudioWorklet resamples to
   24 kHz and reports 80 ms frame timing/levels. Audio samples never
   leave the audio thread, let alone the device.

Plus a copyable JSON report. No framework, no CDN dependencies,
COOP/COEP headers via `_headers`.

## Build

```sh
web/build.sh        # extract kernel, wasm-pack build, assemble web/dist/
```

Requires `wasm-pack` + `wasm-bindgen` CLI and the wasm32 target.
`web/pkg/` and `web/dist/` are generated and gitignored.

## Deploy (Cloudflare Workers static assets)

```sh
web/build.sh
cd web && ~/workspace/custom-connectors/custom.legacy-cloudflare/bin/cf-wrangler deploy
```

Worker name `moshi-rs-test` (see `wrangler.toml`). Always build
immediately before deploying and verify the live URL content afterwards —
never judge a deploy by a piped exit code.

## Serve locally

```sh
web/build.sh
cd web/dist && python3 -m http.server 8000
# open http://localhost:8000 (mic + WebGPU need https or localhost)
```

## Files

| file | role |
|---|---|
| `index.html` | test page UI (dark, mobile + desktop, pass/warn/fail chips) |
| `test.js` | environment / GPU bench / WASM steps / mic timing / report |
| `test-worklet.js` | capture worklet: 24 kHz, 80 ms frames, level stats only |
| `kernels.js` | GENERATED Q8_0 WGSL from the Rust backend (committed) |
| `extract-kernel.py` | regenerates `kernels.js` from `shaders.rs` |
| `build.sh` | kernel extract + wasm-pack + dist assembly |
| `wrangler.toml`, `_headers` | Cloudflare deploy + COOP/COEP |
| `main.js`, `worker.js`, `worklet.js`, `weights.js` | earlier demo shell: worker + AudioWorklet topology, Cache-API shard-loader design for real weights |
| `pkg/`, `dist/` | generated, not committed |
