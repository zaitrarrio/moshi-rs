# Q4_K shard pipeline + detokenizer (Track 3, v0.3)

Status: converter, exact shard plan, web download scaffold, and
SentencePiece detokenizer are implemented and tested. **The shards
themselves do not exist yet** — `convert-q4k` has not run on the
real 8.17 GB Q8 checkpoint, nothing is published, and the 7B still
does not run in the browser. This doc is the plan + the measured
numbers + what integration/deploy still needs.

## Exact shard plan (no GGUF download needed)

Computed from the verified 523-tensor manifest shapes
(`moshi-cli q4k-plan`, `moshi_core::shard::moshika_q4k_plan`,
asserted in tests):

- **Total: 4,555,981,568 bytes (4.556 GB) in 9 shards**, cap
  512 MiB (536,870,912 bytes) per shard, tensors never split,
  32-byte-aligned offsets, logical packing order (embeddings →
  temporal layers 0..31 → text head → depformer slices 0..7).
- By type: Q4_K 4,065,067,008 B + Q8_0 489,456,384 B +
  F32 1,458,176 B.
- This **corrects the earlier "~4.4 GB" estimate**: all-Q4_K
  (norms excepted) would be 4,325,649,152 B; the embedding/head
  policy below adds 230,332,416 B (+5.3%).

| shard | bytes | tensors | first .. last |
|---|---|---|---|
| moshi-q4k-000.bin | 513,237,248 | 30 | text_emb.weight .. transformer.layers.2.norm1.alpha |
| moshi-q4k-001.bin | 500,318,208 | 27 | transformer.layers.2.self_attn.in_proj_weight .. transformer.layers.6.norm2.alpha |
| moshi-q4k-002.bin | 514,457,600 | 25 | transformer.layers.6.gating.linear_in.weight .. transformer.layers.10.gating.linear_in.weight |
| moshi-q4k-003.bin | 526,286,848 | 29 | transformer.layers.10.gating.linear_out.weight .. transformer.layers.15.norm2.alpha |
| moshi-q4k-004.bin | 514,457,600 | 25 | transformer.layers.15.gating.linear_in.weight .. transformer.layers.19.gating.linear_in.weight |
| moshi-q4k-005.bin | 526,286,848 | 29 | transformer.layers.19.gating.linear_out.weight .. transformer.layers.24.norm2.alpha |
| moshi-q4k-006.bin | 514,457,600 | 25 | transformer.layers.24.gating.linear_in.weight .. transformer.layers.28.gating.linear_in.weight |
| moshi-q4k-007.bin | 512,147,456 | 21 | transformer.layers.28.gating.linear_out.weight .. text_linear.weight |
| moshi-q4k-008.bin | 434,332,160 | 312 | depformer.0.emb.weight .. depformer.7.linear_out.weight |

## Precision policy

- **Norms / 1-D stay F32** (161 tensors, 1.46 MB): quantizing them
  saves nothing; RMSNorm gains multiply every activation.
- **Embeddings + output heads stay Q8_0, copied verbatim** from the
  Q8 source (no requantization loss): embedding rows are added
  directly into the residual stream and head rows produce logits
  directly — neither gets the error averaging of a
  1024–11264-wide dot product, and logit error perturbs sampling.
  Covers `text_emb`, `emb.0..15`, `depformer.*.emb`,
  `text_linear`, `depformer.*.linear_out` (33 tensors).
- **Everything else → Q4_K**: temporal + depformer transformer
  matrices and depformer `linear_in` (329 tensors). Note the
  depformer FFN `gating.linear_out.weight` matrices are Q4_K
  matrices, not heads (name-collision regression-tested).
- Unaligned shapes (none in Moshika) fall back to Q8_0/source
  precision rather than padding, which would change numel.

## Converter

```sh
moshi-cli q4k-plan [--json]        # exact plan, no checkpoint needed
moshi-cli convert-q4k --in model.q8.gguf --out-dir shards/ [--max-shard-mib N] [--force]
```

Streaming by construction: source is memory-mapped, each tensor is
processed in ≤1M-element chunks (verbatim copy when output type ==
source type, else dequantize → requantize), peak chunk buffers
~5 MB regardless of checkpoint size — the 8 GB file is never loaded
into RAM. Shards are written first, `manifest.json` last (tensor
map with shard/offset/byte_len/type/category, shard sizes +
SHA-256 computed while writing, policy rationale, provenance). A
directory without `manifest.json` is an incomplete conversion.
Refuses to overwrite a complete conversion without `--force`.

Tested end-to-end on a synthetic GGUF (all categories, multi-shard
cap, verbatim byte-identity, manifest hash verification, overwrite
refusal). **Not yet run on the real checkpoint** (no full GGUF
download in this track; run it where the Q8 file already exists).

## Measured Q4_K requantization error (real tensor)

One mid-size matrix range-fetched from
`kyutai/moshika-candle-q8` `model.q8.gguf` (206 response,
17,825,792 bytes; cached outside the repo, never committed):
`transformer.layers.0.self_attn.out_proj.weight`, logical
4096×4096, GGUF bytes 5,439,592,736–5,457,418,527.
Q8_0 dequantize → Q4_K quantize (reference min/max quantizer in
`moshi-core::quant`) → dequantize, over all 16,777,216 weights:

- **cosine 0.99672518**
- **SNR 21.812 dB** (relative RMSE 8.12%)
- **max abs error 0.015478** (weight std 0.005746, range
  [−0.247, 0.245]; RMSE 0.000466)
- Per-row cosine: mean 0.99678, min 0.99334.

Reproduce: `MOSHI_Q8_TENSOR_BIN=<file> MOSHI_Q8_TENSOR_NUMEL=16777216
cargo test -p moshi-core -- --ignored real_tensor_q4k_error
--nocapture`. A scale-search variant was checked offline and gains
only ~0.03 dB on this tensor (min/max is already near-optimal for
this distribution), so the reference quantizer stays. What this
does **not** prove: end-to-end quality after 32 temporal + 48
depformer layers of Q4_K — that needs a listening/perplexity gate
once the real forward runs, before shards are published as "the"
browser weights.

## Web loader scaffold

- `cf-worker.js`: `/weights/moshi/<shard>` same-origin proxy with
  Range passthrough (incl. slicing when upstream ignores Range).
  Shard names are whitelisted against the exact plan +
  `manifest.json` — never an open proxy. Upstream base is the
  clearly-marked placeholder `MOSHI_SHARD_UPSTREAM_BASE`
  (`REPLACE-ME`); until it is replaced the route answers **503
  without fetching**. `/weights/tokenizer.model` proxies the real
  tokenizer the same way. Mimi route unchanged.
- `weights.js`: `MOSHI_Q4K` mirrors the exact plan (count, sizes,
  tensor counts, total) with `sha256: null` per shard;
  `fetchMoshiShards` downloads sequentially (one shard resident at
  a time, 32 MiB Range chunks into a preallocated buffer, per-shard
  SHA-256 verify, best-effort Cache API, `onShard` GPU-upload
  hook) and **refuses to start while any hash is unpinned**.
  `fetchTokenizer` downloads/verifies/caches the 0.55 MB tokenizer
  today.
- UI: weights manager shows the exact plan and the blocker list;
  the 7B mode and shard download stay **disabled**.
- Node tests (`web-app/tests/`, `npm test` in `web-app/`): worker
  whitelist/503/416/range/slice/HEAD/502 with mocked fetch;
  download scaffold verify/cache/handoff/mismatch with mocked
  fetch+cache; plan-constant self-consistency.

## Detokenizer

`moshi_core::detokenizer`: hand-rolled minimal protobuf parse of
the SentencePiece `ModelProto` piece table (no new dependencies;
workspace had no protobuf/SentencePiece crate). Real file
`tokenizer_spm_32k_3.model` fetched from `kyutai/moshika-candle-q8`
(552,778 bytes, SHA-256
`78d4336533ddc26f9acf7250d7fb83492152196c6ea4212c841df76933f18d2d`;
cached outside the repo, **not committed** — downloaded at runtime
via the proxy like the other weights). Verified facts: 32,000
pieces, unigram, `<unk>`=0, `<s>`=1, `</s>`=2, `<pad>`=3,
byte-fallback `<0x00>`..`<0xFF>`=4..259, `▁` word marker.
Moshi's model-level text pad (id 32,000, one past the vocab)
renders as nothing, as do control pieces; `<unk>`/out-of-vocab →
U+FFFD; byte pieces reassemble across pushes (streaming mode holds
incomplete UTF-8). Fixtures derived by piece lookup in the real
vocab: `[11725, 671, 263]` → "Hello world.",
`[705, 298, 304, 330]` → "How are you?" (gated test
`real_tokenizer`, plus synthetic-vocab tests offline).

Wired through `moshi-wasm` (`load_tokenizer` / `last_text_piece`),
the web worker, and the app transcript: text pieces when the
tokenizer is loaded, token-id chips as fallback. Honest label in
the UI: tiny-engine tokens are synthetic (vocab 512), so
detokenized text is gibberish until the 7B produces real
inner-monologue tokens. CLI: `moshi-cli detokenize --model
tokenizer_spm_32k_3.model 11725 671 263`.

Limits: **decode only, no encoder** (unigram Viterbi not
implemented; nothing needs text→ids yet), no normalizer (the real
model's is `identity`), scores parsed but unused.

## Remaining blockers for browser 7B (exact)

1. Shards unpublished: run `convert-q4k` on the real Q8 checkpoint,
   host shards + manifest, replace `MOSHI_SHARD_UPSTREAM_BASE`,
   pin shard SHA-256s in `weights.js`, flip `published`.
2. Mixed-quant GPU forward not wired: embed-sum kernel is f32-only
   today; embeddings/heads are Q8_0, matrices Q4_K, norms F32, and
   no single storage buffer may hold a whole embedding table
   (128 MiB binding limits) — per-table/per-shard buffer sharding
   needed in the wgpu forward.
3. GPU forward never run on hardware; frame time vs the 80 ms
   budget unmeasured (Gate 0 / bench-gpu on a Mac still pending).
4. GPU-side temperature/top-k sampling not implemented (argmax).
5. Mimi codec CPU f32, above the 80 ms frame budget on most
   hardware; needs GPU/realtime work for a real conversation.
6. Browser storage: 4.56 GB shards + 385 MB Mimi exceeds many
   Cache API quotas (especially iOS) — persistence is best-effort
   and re-download may be the norm there.
7. Q4_K end-to-end quality gate (listening/perplexity) once the
   real forward runs; per-tensor error above is necessary, not
   sufficient.

## Integration / deploy needs

- Merge order is independent of the other v0.3 tracks except
  `web-app/` (app.js/weights.js/cf-worker.js/index.html/worker.js)
  and `crates/moshi-wasm`/`moshi-cli` surfaces — expect textual
  conflicts there, none in `moshi-core` (new modules + one quant
  helper).
- Deploy: `./build.sh` in `web-app/` (rebuilds WASM with the
  detokenizer) then `cf-wrangler deploy`; verify live: tokenizer
  row downloads 0.55 MB and transcript switches to text pieces,
  `/weights/moshi/moshi-q4k-000.bin` answers 503, Mimi route
  unchanged. This track did not deploy.
- Publishing shards later is a weights.js + cf-worker.js constants
  change only (hashes + upstream base), no loader code change.
