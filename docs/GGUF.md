# GGUF Q8 loader + manifest verification (Track A, v0.2)

Status: the loader and manifest verification are real and tested. The
full 7B forward is **not** wired to these weights yet — what runs on
real tensors today is one temporal layer's norm → out-projection →
residual → norm path at full d=4096 (parity below), plus block-weight
loading/splitting proven on synthetic GGUF. Nothing here claims
realtime or full-model inference.

## What was fetched (bounded)

From `https://huggingface.co/kyutai/moshika-candle-q8/resolve/main/model.q8.gguf`
(repo commit `4b4a873fc1d3b92ce32b3ae91ff8e95bbb62193f`, file size
8,169,420,704 bytes), via `curl -L -r` range requests only — the 8 GB
file was never downloaded:

| bytes | what |
|---|---|
| `0-1048575` (1 MiB) | header; tensor-info table ends at 46,217, data starts 46,240 |
| `593167776-593184159` (16 KiB) | `transformer.layers.0.norm1.alpha` (F32) |
| `706868640-706885023` (16 KiB) | `transformer.layers.0.norm2.alpha` (F32) |
| `5439592736-5457418527` (17.8 MB) | `transformer.layers.0.self_attn.out_proj.weight` (Q8_0) |

Total ≈ 18.9 MB. Header summary (no weights) is committed as
[`gguf-header-moshika-q8.json`](gguf-header-moshika-q8.json) and is the
offline fixture for the manifest-verification test.

## Header facts

- **GGUF version 2** (the brief assumed v3; v2/v3 share this layout).
- **523 tensors, 0 metadata KVs.** No `general.alignment`, no
  architecture/name keys — alignment is the spec default 32.
- Types: **362 × Q8_0** (every matrix, embedding, head) +
  **161 × F32** (every RMSNorm `alpha`). No F16/BF16 in this file;
  the loader supports them anyway for other checkpoints.
- Params: **7,687,815,168**. Tensor data is contiguous from
  `data_offset = 46,240` with no gaps and 32-aligned offsets, ending
  exactly at EOF (46,240 + 8,169,374,464 = 8,169,420,704).
- Tensor-info order equals offset order, which is neither logical nor
  alphabetical (first tensor is `transformer.layers.27.gating.linear_in.weight`;
  looks like writer hash-map order). Loaders must index by name.

## Manifest verification: 523/523 exact

Every name, logical shape and dtype in `moshi-core`'s manifest matched
the header. Moshika specs now carry `verified: true`; Moshiko stays
`verified: false` (same architecture, header not fetched — do not
assume, fetch it the same way when needed).

Format-level discrepancies found and handled (model-level: none):

1. **Dims are reversed** vs logical `[out, in]` (GGUF innermost-first):
   `gating.linear_in.weight` dims `[4096, 22528]`, logical
   `[22528, 4096]`. `TensorInfo::logical_shape()` converts.
2. **Norm alphas are `[d, 1, 1]` F32**, not `[d]`. Logical shape
   strips the padding.
3. **Depformer layout is exactly as spec'd**, no fused/sliced
   surprises: 8 slices, each with its own 6-layer d=1024 transformer
   (hidden 2816), `depformer.0.emb.weight` is text `[32001, 1024]`,
   slices 1–7 embed audio `[2049, 1024]`, every
   `linear_in.weight` is `[1024, 4096]`, every `linear_out.weight`
   is `[2048, 1024]` (pad token excluded).
4. **Embeddings/heads as spec'd**: `text_emb.weight [32001, 4096]`,
   16 audio streams `emb.0..15.weight [2049, 4096]`,
   `text_linear.weight [32000, 4096]`, `out_norm.alpha` F32.
5. Temporal gated hidden is 11264 (`linear_in [22528, 4096]`,
   `linear_out [4096, 11264]`), confirming `gated_hidden()`, not
   `dim_feedforward` 16384. `cpu::transformer_block_forward` now
   derives the hidden width from the weights.

What a header cannot prove (still assumptions, labelled in code):
row order inside fused tensors (`in_proj_weight` = `[Q; K; V]`,
`gating.linear_in` = `[gate; up]`, from upstream naming), RMSNorm eps,
and RoPE conventions. Those need a full-step parity run against
upstream token streams.

## Loader (`moshi-core::gguf`)

- `parse_header(&[u8])` — GGUF v2/v3, all metadata value types,
  duplicate-name and truncation checks. Works on a header-only shard.
- `GgufFile<'a>` — byte-slice interface for wasm/shards:
  `tensor_bytes(name)` yields the exact range (error if outside the
  resident slice), `dequantize(name)` copies out f32.
- `MmapGguf` — native only (`memmap2`, target-gated out of wasm):
  maps the file, never reads it wholesale; `validate_ranges()` checks
  completeness, but a header-only file still opens/inspects.
- Dequant: F32, F16, BF16, Q8_0, Q4_K (existing `quant` code). Other
  ggml types parse and size correctly but error on dequantize.
- `load_block_weights(src, prefix, d, hidden)` — dequantizes one
  block into `cpu::BlockWeights`, splitting fused QKV and gate/up.
- `write_gguf(...)` — synthetic-fixture writer (tests, parity packs);
  not a checkpoint converter.

CLI: `moshi-cli inspect <file.gguf>` (version, metadata, tensor
count, type histogram, data layout) and
`moshi-cli verify-manifest <file.gguf>` (matched/missing/extra/
mismatched vs the Moshika manifest, exit 1 on mismatch). Both work on
a header-only file.

## Parity actually measured

Real tensors, full temporal dims (d=4096), bounded fetch above. The
three fetched tensors were repacked verbatim into a 17.9 MB GGUF
"parity pack" (same names/dims/types; header rewritten). Rust
(`MmapGguf` + `cpu::rms_norm`/`matvec`, f32) vs an independent NumPy
float64 dequantization of the same bytes, with
`x[i] = 0.5·sin(0.001i) + 0.25·cos(0.00037i)`,
`h = rms_norm(x, norm1)`, `y = out_proj @ h`,
`z = rms_norm(x + y, norm2)`, eps 1e-8:

- `y[0..8]` and `z[0..8]` agree to < 1e-4 absolute (asserted);
  `‖y‖` 1.369905088 (Rust) vs 1.369904063 (NumPy), Δ≈1e-6;
  `‖z‖` 7.602348353 vs 7.602347915, Δ≈4e-7.
- Dequantized `out_proj` stats (NumPy): mean ≈ 3.9e-7, std 0.005746,
  range [−0.247, 0.245] — sane trained-weight distribution, which
  also sanity-checks the Q8_0 block layout and row-major orientation
  at square dims (orientation itself is not distinguishable at
  4096×4096; the non-square header dims are what pin it).

This is a **partial** layer (attention out-projection path), not a
full temporal layer: all six layer-0 tensors total ≈218 MB, over the
bounded-fetch budget. Full-layer/full-step parity needs either a
local checkpoint (`MOSHI_GGUF_FILE` ignored test verifies the
manifest against it) or a larger approved fetch.

Reproduce: rebuild the pack from the byte ranges above (any GGUF
writer; `gguf::write_gguf` does it), then

```bash
MOSHI_GGUF_PARITY_PACK=/path/pack.gguf \
  cargo test -p moshi-core -- --ignored real_layer0_parity --nocapture
MOSHI_GGUF_FILE=/path/model.q8.gguf \
  cargo test -p moshi-core -- --ignored real_file_manifest
```

Offline tests (no network): synthetic GGUF roundtrip across
F32/F16/BF16/Q8_0/Q4_K + metadata, synthetic block split/forward
parity, and manifest-vs-committed-header-fixture exactness including
contiguous-layout checks.
