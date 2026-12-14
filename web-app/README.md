# moshi-rs conversation app (web-app)

The full-implementation app surface: mic -> worker (Mimi codec +
tiny synthetic brain) -> speaker, with frame trace, inner-monologue
transcript, barge-in state, a weights manager, and a
capability-gated Moshi 7B WebGPU mode.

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
  brain is synthetic, labelled as such. The 7B inner monologue uses
  a JS mirror of the Rust detokenizer (`weights.js`
  `createDetokenizer`, same semantics, unit-tested) because the
  WASM `AppCore` only detokenizes tiny-engine tokens; if a
  `detokenize_text_token` export appears, the app prefers it.
- **Moshi 7B mode: wired, capability-gated, device-unverified.**
  On load the app calls the Track 1 WASM contract
  `moshi7b_capability()` and shows the WebGPU verdict (adapter,
  `maxBufferSize`, `maxStorageBufferBindingSize`, exact reason).
  It also fetches the shard manifest summary
  (`moshi-shards.json`; full manifest at
  `/weights/moshi/manifest.json`, shard bytes at
  `/weights/moshi/<name>`) — 404 on both is the unpublished state,
  shown as such, download disabled. 7B enables only when
  capability is supported **and** Mimi is loaded **and** shards
  are downloaded into the GPU. No fake enable.
  - Download is tap-only behind a 4.556 GB warning (confirm
    dialog: size, ~6.1 GB GPU resident, cache eviction, unmetered
    Wi-Fi). Per-shard + total progress, chunked Range fetch with
    per-chunk retry, SHA-256 verified per shard against the
    pinned manifest, best-effort Cache API persistence (quota /
    eviction failures are surfaced in the UI, never swallowed;
    resume is shard-granular — verified cached shards are reused,
    a partial shard re-downloads).
  - Shards stream one at a time into `Moshi7B.add_shard(index,
    Uint8Array)` and the JS bytes are released after each — all
    shards are never held in heap together. Mode enables only if
    `Moshi7B.ready()` is true after the last shard.
  - Frame loop: mic 80 ms -> Mimi encode -> `Moshi7B.step(
    Uint32Array[8])` -> `[text, audio0..7]` -> Mimi decode ->
    speaker, in a second inline module worker spawned from
    `app.js` (it owns its own `MoshiApp` codec instance plus
    `Moshi7B`; `worker.js` loopback/tiny is untouched and has no
    encode-only/decode-only messages). Barge-in state, lag ms,
    dropped-frame count (max 2 queued, stale dropped when a frame
    exceeds 80 ms), step ms vs the 80 ms budget, GPU resident GB
    from `resident_bytes()`, adapter name, and shard state are
    all shown live.
  - Q8 (8.17 GB) remains desktop-only; browser uses Q4_K shards
    (embeddings/heads Q8_0, matrices Q4_K, norms F32 — see
    ../docs/Q4K-SHARDS.md).

Measured in Node on the build VM (simd128 WASM): Mimi encode
~63 ms + decode ~105 ms per 80 ms frame — above realtime budget, so
the app drops stale frames (max 2 queued) and shows lag/dropped
counts. Desktop browsers on faster CPUs will do better; the trace
strip is the measurement.

## Exact remaining blockers (7B)

- **Device verification on a real GPU** — the 7B WebGPU path has
  not run on hardware yet; step ms vs the 80 ms budget, resident
  memory, and conversation quality are unmeasured until a desktop
  Chrome/Edge run on a discrete/Apple-Silicon GPU. Nothing here
  claims realtime 7B.
- **Phone unlikely** — desktop Chrome/Edge with
  discrete/Apple-Silicon GPU target; phone likely cannot hold
  ~6.1GB GPU resident (4.556 GB shards + KV/activations + a second
  Mimi codec instance in the 7B worker).
- **Converter / shard provenance** — shards must be produced by
  `moshi-cli convert-q4k` from the real Q8 checkpoint and
  published with SHA-256 pinned in `moshi-shards.json` /
  `/weights/moshi/manifest.json` (served same-origin by the
  Track 2 worker). Unpublished or unpinned shards never download;
  the built-in 9-shard / 4,555,981,568-byte plan is exact but
  hashless.
- **Mimi CPU cost** above the 80 ms budget on most hardware;
  **Cache API quota/eviction** may not persist 4.556 GB (esp.
  iOS); **temperature/top-k not wired to 7B** (the `Moshi7B`
  contract has no sampling setter yet); AEC is a no-op — use
  headphones.

## Build / deploy

```sh
./build.sh                     # wasm-pack (simd128, mimi feature) + dist/
cf-wrangler deploy             # from this dir; verify live after
npm test                       # Node unit tests: cf-worker routes, shard
                               # manifest/gate/progress, detokenizer
npm run check                  # node --check every JS file
```

Tests and syntax checks are headless; the 7B path itself is
device-gated and cannot be verified without a real WebGPU adapter.
