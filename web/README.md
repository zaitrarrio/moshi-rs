# moshi-rs web demo

Browser shell for the full-duplex frame loop. **v0.1 runs the tiny
synthetic engine only** — the 7B Moshika/Moshiko weights are not loaded
and do not run in the browser yet. The status panel says which engine is
live; without the wasm pkg it falls back to labelled JS silence so the
audio plumbing can still be exercised.

## Build the wasm pkg

```sh
# from the repo root; wasm-pack >= 0.13, wasm32 target installed
wasm-pack build crates/moshi-wasm --target web --out-dir ../../web/pkg
```

(`wasm-opt` is disabled in `crates/moshi-wasm/Cargo.toml` metadata —
the binaryen download is not needed for this crate.)

## Serve

Any static server on a secure context (mic + Cache API need https or
localhost). No build step, no CDN dependencies:

```sh
cd web && python3 -m http.server 8000
# open http://localhost:8000
```

## Files

| file | role |
|---|---|
| `index.html` | status panel: backend, model status, frame-ms meter |
| `main.js` | getUserMedia (echoCancellation on), worklet/worker wiring |
| `worklet.js` | capture (48k→24k, 1920-sample frames) + playback ring buffer |
| `worker.js` | owns the wasm `MoshiEngine`; times each `push_frame` |
| `weights.js` | Cache API shard loader design for real weights (<512 MB shards, SHA-256, progress) — not exercised in v0.1 |
| `pkg/` | wasm-pack output (generated, not committed) |

Topology: capture worklet → MessageChannel → worker → MessageChannel →
playback worklet. Audio frames never transit the main thread.
