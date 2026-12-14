# moshi-rs conversation app (web-app)

The full-implementation app surface: mic -> worker (Mimi codec +
tiny synthetic brain) -> speaker, with frame trace, inner-monologue
token stream, barge-in state, and a weights manager.

Live: https://moshi-rs-app.maximalize.workers.dev
Diagnostics: https://moshi-rs-test.maximalize.workers.dev (`../web/`)

## What actually runs in the browser today

- **Real Mimi codec** (encode + decode) in WASM, after explicit-tap
  download of the 384.6 MB checkpoint, SHA-256 verified, Cache-API
  persisted. Download is same-origin via the `/weights/mimi.safetensors`
  proxy in `cf-worker.js` (Safari fails the direct cross-origin HF
  redirect chain); direct HF plain GET is the labelled fallback.
  Without it, a clearly labelled stub codec runs instead.
- **Tiny synthetic duplex brain** at token level (temperature/top-k
  wired). Not speech, not Moshi.
- **SentencePiece detokenizer**: 0.55 MB tokenizer downloads on tap
  (same-origin proxy, SHA-256 verified); transcript then shows
  detokenized pieces instead of token ids — gibberish while the
  brain is synthetic, labelled as such.
- **Moshi 7B: does not run.** Exact Q4_K shard plan is in the
  weights manager (4.556 GB, 9 shards ≤512 MiB; embeddings/heads
  Q8_0, matrices Q4_K — see ../docs/Q4K-SHARDS.md) with the exact
  blocker list; shard download is scaffolded but disabled until
  shards are published and hashes pinned. Q8 (8.17 GB) is
  desktop-only.

Measured in Node on the build VM (simd128 WASM): Mimi encode
~63 ms + decode ~105 ms per 80 ms frame — above realtime budget, so
the app drops stale frames (max 2 queued) and shows lag/dropped
counts. Desktop browsers on faster CPUs will do better; the trace
strip is the measurement.

## Build / deploy

```sh
./build.sh                     # wasm-pack (simd128, mimi feature) + dist/
cf-wrangler deploy             # from this dir; verify live after
npm test                       # Node unit tests: cf-worker routes + shard scaffold
npm run check                  # node --check every JS file
```
