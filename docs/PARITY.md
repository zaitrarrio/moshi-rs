# Full-step CPU parity (v0.3 track 2)

Status: complete temporal (32L) + depth (8 slices x 6L) LM step
implemented in `moshi-core::model` and driven by `moshi-cli step`.
Every v0.2 labelled assumption was resolved against upstream Kyutai
source (read-only clone, plain file reads, 2026-12-13; Apache-2.0,
no code copied). Real-tensor stage parity measured against an
independent NumPy float64 reference on range-fetched tensors
(395.7 MB total, never the full 8.17 GB). The full 32-layer step on
real weights has **not** run yet — that needs the local checkpoint
on the Mac (runbook below); what is proven here is listed exactly.

## Assumption verdicts

Paths below are upstream-relative (`rust/moshi-core/src/...` unless
noted). Line numbers from the clone as read.

| # | Assumption (v0.2) | Verdict | Evidence |
|---|---|---|---|
| 1 | Fused QKV rows `[Q; K; V]` | **Correct** | `transformer.rs:458-462`: in-proj output reshaped `(b,t,3,num_heads,head_dim)`, index 0/1/2 = q/k/v. Head-major within each third. |
| 2 | Gated FFN rows `[gate; up]`, `silu(gate)*up` | **Correct** | `transformer.rs:568-571`: reshape `(b,t,2,())`, `activation(first) * second`; activation is SiLU (`lm.rs:66,98`). Hidden 11264 temporal / 2816 depth (`transformer.rs:551-556`, matches header). |
| 3 | RMSNorm eps | **1e-8** (was hardcoded, now `cpu::RMS_EPS` with citation) | `transformer.rs:643`: `RmsNorm::new(d_model, 1e-8, vb)` for every norm incl. `out_norm` and depformer. Alpha stored `[1,1,d]` (`transformer.rs:585`). |
| 4 | RoPE interleaving / theta | **Interleaved adjacent pairs, theta 10000, temporal only** — existing `rope_apply` correct | `transformer.rs:357` uses candle `rope_i` (interleaved); inv_freq `(0..dim).step_by(2) -> theta^(-i/dim)` at `:370`; `max_period: 10000` `lm.rs:93`. PyTorch cross-check: `moshi/moshi/modules/rope.py:45-46` freqs, `:58-63` interleave `[r0,i0,r1,i1,...]`, and `"rope"` (not `"rope_concat"`) selects interleave (`modules/transformer.py:865`). Depformer: `PositionalEmbedding::None` (`lm.rs:67`), context = num_slices = 8 (`lm.rs:60`). |
| 5 | Depformer slicing | **Mostly correct; two fixes** (below) | 8 slices, slice 0 embeds text (32001), 1-7 audio (2049), all emit 2048 (`lm.rs:521-537`). Per slice `linear_in(hidden) + emb(prev)` then 6 blocks then `linear_out` (`lm.rs:558-575`). KV state carried slice-to-slice via `copy_state` (`lm.rs:548-553`) = one shared depth KV per frame. |
| 6 | acoustic_delay = 2 alignment | **Delay value correct; v0.2 aligner semantics wrong — rewritten** | `lm_generate_multistream.rs:29` delay 2; timeline indexing `:197-213` (embed semantic from frame s-1, acoustic from s-3, pad rules), write-back `:272-284`, emittable frame `:330-342`. See `stream.rs` module docs. Net: generated codes embedded at step s are those sampled at s-1 (all codebooks); user acoustics lag arrival by 3 steps. |
| 7 | Text/audio token ids incl. padding | **Audio pad 2048 correct; text pad was wrong — fixed** | Text pad = **3**, eop = **0**, start = **32000** (`lm_generate_multistream.rs:30-32`; PyTorch `existing_text_padding_id=3`, `existing_text_end_padding_id=0`, `moshi/moshi/models/lm.py:99-100`). v0.2 `text_pad()` returned 32000 (the start token). First step embeds start token; sampled text (vocab 32000) can be pad/eop but never start. Audio pad = vocab-1 = 2048 (`lm.rs:807-809`), depformer cannot emit it. |

### Fixes beyond the labelled list

- **Depformer input is the out-normed hidden state**, not the raw
  temporal output: `forward_cond` returns `(logits, ys)` with
  `ys = out_norm(transformer(emb))` (`lm.rs:897-899`) and the
  generator passes `ys` to `depformer_sample`
  (`lm_generate_multistream.rs:257-268`). v0.2 tiny engine (and the
  wgpu crate's CPU oracle, not touched here) fed the un-normed
  state. Fixed in `model.rs`; tiny engine now delegates to the same
  step logic.
- **Forced pad during warmup**: for steps `s < acoustic_delay`,
  depformer slices 1-7 receive the audio pad as input token
  regardless of what was sampled (`ForcedAudioTokens`,
  `lm.rs:1098-1116`, applied `lm.rs:578-582`). Implemented.
- **Attention window is context+1 = 3001 positions** at t=1: mask
  allows `k_pos >= t_pos - context` (`transformer.rs:853-868`) and
  the cache trim keeps `t + min(context, ...)` (`:477-486`). The
  temporal ring is sized 3001.
- **Sampling defaults**: text TopK(25, T=0.8), audio TopK(250,
  T=0.8), seed 299792458 (`rust/moshi-server/src/lm.rs:127-134`).
  Our RNG/top-k implementation is our own — token streams will not
  match upstream's candle LogitsProcessor bit-for-bit even with the
  same seed. Greedy (`--greedy`) is the parity mode.
- Embed-sum is a plain sum of 17 rows, no scale (`lm.rs:876-895`);
  stream order text, generated `emb.0..7`, user `emb.8..15`
  (user stored at `c + generated_codebooks`,
  `lm_generate_multistream.rs:197-199`).

## Implementation

`crates/moshi-core/src/model.rs`:

- `WeightSource` trait: `matvec` / `embed_row` / `vector` / `shape`.
  - `GgufWeights<S: TensorSource>`: Q8_0 via fused dequant-matvec
    (`quant::matvec_q8_0`, per-block partial sums, no f32 weight
    materialization — a dequantized model would be ~30 GB);
    embedding rows sliced by byte range; norms dequantized.
  - `PackWeights`: partial parity pack directory (below).
  - `DenseWeights`: in-memory f32 (tiny engine, tests).
  - `SyntheticWeights`: structured rank-1 hashed matrices — full
    Moshika shape step in O(rows+cols) per matvec for
    shape/logic/finiteness/determinism tests. Not dense arithmetic.
- `MoshiModel<W>`: upstream multistream state (timeline aligner,
  prev-text start token, forced-pad warmup), temporal KV ring
  (lazy allocation — see memory), fresh shared depth KV per frame.
- `block_forward` / `embed_sum` / `depformer_slice_forward` are
  public for stage parity.

Memory with real weights: mmap'd checkpoint (OS-paged) + temporal
KV growing ~1 MB/frame (32L x 4096 x K+V x 4 B) to a 3.15 GB f32
cap at 3001 positions + small activations. The KV cache allocates
lazily slot-by-slot (`kv.rs`); v0.2 preallocated the full ring,
which alone would OOM the build VM. Single-threaded CPU reference:
expect seconds/frame. This is the correctness oracle, not realtime.

## Parity measurements (real tensors vs independent NumPy f64)

Method: `scripts/parity_fetch.py` range-fetched 395.7 MB from
`kyutai/moshika-candle-q8` `model.q8.gguf` (header 1 MiB parsed
independently in Python; every request HTTP Range, 206 verified;
cache outside the repo, sha256 per tensor in `pack.json`):
17 temporal embedding rows, all of temporal layer 0, `out_norm`,
depformer slices 0-1 (embedding rows only for their conditioning
tokens). `scripts/parity_numpy.py` is an independent float64
re-implementation (own Q8 dequant in row chunks, RMSNorm, RoPE,
attention, gated FFN, depformer walk). Rust side:
`moshi-cli parity --pack <cache> --out rust-stages.json`.

Stages: (a) 17-stream embed-sum (text=start 32000, audio codes
`(100+137i) mod 2048`); (b) layer-0 block over 3 positions
(inputs `embed*(1+0.05t) + 0.001*((7i+13t) mod 17 - 8)/8`, RoPE
positions 0-2, KV accumulating); (c) depformer slices 0 (prev text
1234) and 1 (prev audio 777, KV carried from slice 0) on
`hidden = out_norm(layer0_out)` — synthetic hidden in the sense
that it is not the real 32-layer output.

Measured 2026-12-13 (Rust f32 vs NumPy f64; `max_rel_to_scale` =
max_abs / max|reference|):

| stage | norm (f64) | max abs diff | rms diff | max rel to scale | argmax |
|---|---|---|---|---|---|
| (a) embed-sum [4096] | 2.264504 | 0 | 0 | 0 | match |
| (b) layer-0 out [4096] | 2.362345 | 3.5e-7 | 1.7e-8 | 3.8e-7 | match |
| hidden = out_norm(layer0) | 86.866091 | 3.2e-5 | 1.3e-6 | 1.1e-6 | match |
| (c) depformer slice 0 logits [2048] | 162.734148 | 1.3e-5 | 4.0e-6 | 1.4e-6 | 1848 = 1848 |
| (c) depformer slice 1 logits [2048] | 163.819593 | 1.0e-5 | 3.8e-6 | 1.2e-6 | 1312 = 1312 |

Embed-sum is exact (dequantized Q8 values and their f32 sum happen
to be representable at this magnitude); everything downstream is
f32-accumulation noise at ~1e-6 relative — the two implementations
agree. This validates dequantization, row splits, norm, RoPE,
attention, gating and depformer wiring on real weights; it does
not by itself prove the *semantic* choices (those come from the
upstream citations above — a wrong-but-shared convention would
still agree here, which is why both were done).

## CLI

```bash
# Full step on real weights (Mac, local checkpoint):
cargo run --release -p moshi-cli -- step \
  --weights model.q8.gguf --frames 10 --greedy
cargo run --release -p moshi-cli -- step \
  --weights model.q8.gguf --frames 100 --seed 299792458 \
  --user 12,345,678,901,234,567,890,123   # 8 user Mimi codes, repeated

# Parity fingerprint on real weights (stage norms per frame):
cargo run --release -p moshi-cli -- parity \
  --weights model.q8.gguf --frames 5 --greedy

# Stage parity vs NumPy (partial pack, no full checkpoint):
python3 scripts/parity_fetch.py            # ~396 MB range fetch
cargo run --release -p moshi-cli -- parity \
  --pack ~/workspace/moshi-v03/cache-t2 \
  --out ~/workspace/moshi-v03/cache-t2/rust-stages.json
python3 scripts/parity_numpy.py \
  --pack ~/workspace/moshi-v03/cache-t2 \
  --rust ~/workspace/moshi-v03/cache-t2/rust-stages.json

# No weights: synthetic full-shape determinism/finiteness check.
cargo run -p moshi-cli -- parity
```

`step` verifies the 523-tensor manifest and tensor ranges before
running and errors gracefully (missing file, truncated checkpoint,
manifest mismatch, bad `--user`). User stream defaults to audio pad
— that is *not* Mimi-encoded silence; feed real codes via `--user`
or wire Mimi encode in front. Per-frame timing, tokens, aligned
frame and stage norms are printed; summary p50/p95/max/mean + KV
bytes at the end.

## What is proven / not proven

Proven here:
- Assumption verdicts above, from upstream source.
- Stage parity (a)/(b)/(c) on real tensors vs NumPy f64 (numbers
  above) — embed-sum, one full temporal block incl. RoPE/attention
  over 3 positions, two depformer slices incl. KV carry.
- Synthetic full-shape step (32L + 8x6L, real vocabs) finite +
  deterministic, lazy KV accounting (`model::tests`).
- GGUF-source step identical to dense-source step on a synthetic
  F32 checkpoint built from the manifest specs (small config).
- Tiny engine delegates to the same step logic; upstream timeline
  unit-tested (`stream::tests`).

The full Moshika Q8 checkpoint passed a five-step CPU smoke run on
Linux with `moshi-cli infer --greedy`. Three 80 ms input frames plus
two drain steps produced three aligned Mimi frames and a nonzero
24 kHz WAV of the expected length. On this run the end-to-end step
p50 was 12.2 s and p95 was 15.7 s. This checks the integrated audio
path on real weights. Speech quality and upstream token agreement
remain unmeasured.

Remaining validation:
1. No comparison against upstream *token streams* — greedy argmax
   agreement with upstream on identical input codes is the next
   parity gate (needs upstream running on the Mac, Gate 0).
2. Sampling RNG/top-k differ from candle's LogitsProcessor;
   repetition penalty, `pad_mult`, CFG (`sample_cfg`) not
   implemented. Greedy is exact; sampled streams are plausible,
   not upstream-identical.
3. Upstream quantized path converts QKV output dtype
   (`matmul_dtype`, `transformer.rs:460`) and runs activations in
   the checkpoint dtype on GPU; we are f32 throughout. Expect
   small numeric drift vs upstream even greedy — argmax flips on
   near-ties are possible.
4. CPU speed: single-threaded fused Q8 matvec, seconds/frame
   expected. Realtime needs the wgpu path; GPU token parity still needs verification, including the startup
   depth-token forcing and the stream delay alignment.
5. KV cache is f32, 3.15 GB at full context. f16 KV is the known
   optimization (docs/ARCHITECTURE.md).
6. Moshiko header still unverified (manifest `verified: false`);
   `step` checks against the Moshika manifest, which should match
   Moshiko shapes but that is unproven.
7. No Mimi/text-tokenizer wiring in `step`: user codes in, token
   ids out. Use `infer` for the offline WAV and Mimi path.
