# Mimi codec (`moshi-mimi`)

Real Mimi encode/decode, CPU f32 reference, no Burn, no Candle.
Implemented from the published Kyutai architecture/config
(kyutai-labs/moshi, Apache-2.0; weights CC-BY-4.0, never bundled).
Phonon's Mimi remains unused for the reasons in
[PHONON.md](PHONON.md).

## Where it lives, and why

New crate `crates/moshi-mimi`, depending on `moshi-audio` for the
`MimiCodec` trait (implemented by `moshi_mimi::Mimi`; `StubMimi`
unchanged). Separate crate because the codec + safetensors loader
is ~2.5k lines and a 385 MB checkpoint, neither of which the
framing/ring-buffer crate should drag into every consumer (wasm
shell, CLI). A wgpu backend can later sit beside it without
touching `moshi-audio`.

## Architecture as implemented

Per 80 ms frame (24 kHz mono, 1920 samples <-> 8 tokens):

```
encode
  SEANet encoder   ratios reversed 4,5,6,8; channels 64->128->256->512->1024
                   init conv k7, per stage: residual block + ELU + strided
                   conv k=2*ratio, final ELU + conv k3 1024->512   [512, 2] @25 Hz
  encoder transformer  8L, d512, 8 heads (head_dim 64), ff 2048, pre-norm
                   LayerNorm eps 1e-5, no attn/ff biases, exact-erf GELU,
                   LayerScale, interleaved RoPE theta 10000, causal,
                   context 250 previous positions (<=251 keys)
  downsample       learned conv k4 s2 512->512, no bias, replicate left pad
                                                                [512, 1] @12.5 Hz
  split RVQ        1 semantic codebook (rvq_first) + 7 acoustic (rvq_rest),
                   separate 512<->256 projections per branch, 2048 bins,
                   both branches encode the same latent (acoustic does not
                   see the semantic residual); residual within rvq_rest
decode
  split RVQ decode (branch output projections summed; token >= 2048 = pad,
                   contributes zero)
  upsample         channel-wise transposed conv k4 s2 (groups=512, the
                   upstream `upsample_channel_wise_bug` the checkpoint was
                   trained with), no bias                       [512, 2]
  decoder transformer  same config as encoder transformer
  SEANet decoder   init conv k7 512->1024; ratios 8,6,5,4: ELU + transposed
                   conv k=2*ratio halving channels + residual block;
                   final ELU + conv k3 64->1                    [1, 1920]
```

Residual blocks: ELU -> conv k3 dim->dim/2 -> ELU -> conv k1
dim/2->dim, true skip (identity shortcut), dilation 1 (one residual
layer per stage). No activation after the initial or final convs,
no final activation.

Streaming state is explicit and split by direction: each conv
keeps its unconsumed input tail + left-pad-applied flag, each
transposed conv keeps its `kernel - stride` output overlap (bias
de-duplicated on carry, matching upstream), each transformer keeps
per-layer KV caches + absolute position for RoPE. `reset()` clears
both directions; `reset_encode()` / `reset_decode()` clear one.
One-shot `encode_oneshot` / `decode_oneshot` run the same modules
from fresh state without touching streaming state.

Causal padding: conv total pad `effective_kernel - stride` on the
left (constant zero; replicate-edge only for the latent
downsample), plus minimal right pad in one-shot mode to land on
whole frames. Transposed conv trims `kernel - stride` from the
right in one-shot mode and carries it as overlap when streaming.

## Weights

`Mimi::load_safetensors(MimiConfig::v0_1(8), path)` for
`tokenizer-e351c8d8-checkpoint125.safetensors` from
`kyutai/moshika-candle-q8` (384,644,900 bytes, sha256
`09b782f0...63f50`). Own safetensors parser (F32/F16/BF16), own
builder validating every required tensor's name and shape.

- The checkpoint has weight norm already folded into plain
  `weight` tensors (per upstream `loaders.py`: "weights are
  pre-processed for inference"). The loader also accepts unfolded
  `weight_g`/`weight_v` and folds it, so either export loads.
- 318 F32 tensors total. At 8 codebooks the loader requires and
  materializes 246; the other 72 are acoustic codebooks 8..32
  (`rvq_rest` layers 7..31), present in the file but intentionally
  not loaded. `v0_1(32)` loads all of them.
- Codebook embeddings are EMA state in the file:
  `embedding = embedding_sum / max(cluster_usage, 1e-5)` per row.
- Tensor manifest fixture (names/shapes only, from the real
  header): `crates/moshi-mimi/tests/fixtures/tokenizer-manifest.json`;
  `tests/manifest.rs` verifies loader expectations against it
  offline, including that the 72 unloaded tensors are exactly the
  unused codebooks.
- Synthetic weights (`Mimi::synthetic(cfg, seed)`, tiny config:
  same strides/geometry, d32, n_filters 4, 2 transformer layers,
  64 bins) go through the identical builder for tests. Not a
  trained codec.

## Measured parity (real weights)

Weights downloaded to `~/workspace/moshi-spike/cache/` (outside the
repo, never committed; sha256 matches the HF etag). Harness:
`cargo run --release -p moshi-mimi --example parity -- <path> 25 8`
(25 frames = 2 s per signal).

| check | result |
|---|---|
| chirp 100->4000 Hz + 220 Hz tone, roundtrip | SNR 1.07 dB, cosine 0.5168 |
| same, skipping frame 0 | SNR 0.98 dB, cosine 0.5047 |
| lag scan -1920..1920 samples | best lag 0 (no time shift) |
| harmonic stack (f0 110->140 Hz, 24 harmonics, AM) | SNR 7.53 dB, cosine 0.9075 |
| 32 codebooks, chirp roundtrip | SNR 1.41 dB, cosine 0.5886 |
| token determinism across reset | exact |
| streaming vs one-shot tokens (real weights) | exact |
| streaming vs one-shot decode | max \|diff\| ~7e-7 |
| decode fixed all-zero tokens | rms 0.0214, peak 0.0739, finite |
| decode all-pad (2048) tokens | rms 0.0160 |
| first frame tokens (chirp) | `[1116, 1095, 1324, 1278, 924, 559, 2031, 150]` |

The chirp numbers are low because a fast sweep is far off the
speech manifold Mimi was trained on (and waveform SNR punishes
phase incoherence that perceptual metrics forgive); the
speech-like harmonic stack reconstructs at cosine 0.91. There is
no upstream token/PCM fixture in the repo to diff against
(`moshi/tests/assets` holds LM fixtures only, and
`scripts/mimi_streaming_test.py` needs the Python stack), so
cross-implementation token parity is **not** yet verified — the
evidence is config/shape exactness against the real header plus
sane reconstruction. That is the main remaining parity gap.

Speed (this shared, throttled VM, single thread, release):
encode ~81 ms/frame, decode ~106 ms/frame in the best run, with
wide run-to-run variance (decode observed 106-458 ms under load).
This is a correctness reference, **not** realtime: it does not meet
the 80 ms frame budget on this machine, and no frame-time claim is
made for other hardware. The wgpu track is where realtime comes
from; convs here use im2col+matvec / contiguous-k axpy so the CPU
path is at least not naive-strided.

## Tests

- Unit: conv/conv-transpose streaming == one-shot across
  kernel/stride/dilation/pad-mode (incl. channel-wise groups),
  reset, RVQ residual encode/decode + pad, GELU/RoPE known values,
  safetensors parse + F16 conversion, expected-tensor counts.
- Integration (`tests/streaming.rs`, tiny synthetic config):
  streaming encode tokens == one-shot, streaming decode PCM ==
  one-shot (<1e-5), reset determinism, encode/decode direction
  independence, KV-context pruning continuity (context=4),
  trait surface incl. pad/short token slices, roundtrip shape.
- `tests/manifest.rs`: loader expectations vs real header fixture.

## Known gaps

- No cross-implementation parity fixture (see above): tokens are
  not yet diffed against upstream Python/Candle on identical
  input. First-frame tokens above are recorded so that check can
  be done the moment a reference is available.
- CPU f32 only, single-threaded, batch 1. No quantization, no
  wgpu path yet (separate track); weights load as f32 (~250 MB
  resident at 8 codebooks after dropping unused codebooks).
- Loader reads the whole file into memory; no mmap/shard streaming
  for the browser path yet.
- `encode_frame`/`decode_frame` (inherent) assert exact frame
  shape; the `MimiCodec` trait impl pads/truncates defensively.
- Context window is a hard 251-key cap with cache pruning;
  positions (RoPE) keep counting past it, matching upstream mask
  semantics (`t_pos - k_pos <= context`).
