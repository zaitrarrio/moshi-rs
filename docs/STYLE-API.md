# Expressive style API (moshi-server)

Style-conditioned sessions for the expressive Moshi LoRA programme:
option-1 voices (emma / george / default control) × 8 styles ×
intensity I0–I3, English only, PersonaPlex-style hybrid
prefix conditioning with pinned prefix KV and mid-session switch.

**Honest state:** with stock weights this is conditioning plumbing
only. The prefix is forced into context and pinned, but stock
Moshika was never trained to obey it — no expressive behaviour is
claimed. The hello/ack `conditioning` field says so until the
operator serves LoRA-trained weights and sets
`MOSHI_EXPRESSIVE_WEIGHTS=1` (an operator assertion; the server
cannot verify training provenance from weights alone).

## Session parameters

WebSocket `/api/chat` (also `/ws`), query parameters:

```
wss://host/api/chat?token=…&voice=george&style=cheerful&intensity=2&language=en
```

| Param | Values | Default |
|---|---|---|
| `voice` | `emma` `george` `default` (v0 replay/control) | `emma` when style given; voice alone = warm_neutral I1 |
| `style` | `warm_neutral` `cheerful` `playful` `empathetic` `sad` `anxious_urgent` `frustrated_firm` `surprised_curious` | absent = legacy session |
| `intensity` | `0`–`3` (or `i0`–`i3`) | `1` |
| `language` | `en` only (reserved; other values are a 400) | `en` |

No `style` and no `voice` = exactly the historical session: no
prefix, plain KV ring. `voice` alone starts that voice at
warm_neutral I1 (option-1 training is prefix_prob 1.0: there is no
unconditional mode); `style` alone implies voice `emma`.
`intensity`/`language` without `style`/`voice`, an unknown voice or
style, or
a non-English language is HTTP 400 before upgrade — never a silent
fallback to unstyled.

On connect the server prefills the prefix **before** the hello
event; clients should wait for the hello before sending mic audio
(the RunPod test page gates on it). The hello gains:

```json
{"type":"session", …,
 "style":{"voice":"george","style":"cheerful","intensity":2,"language":"en",
          "prefix_frames":108,"pinned_frames":108,
          "descriptor_tokens":41,"exemplar_source":"wav",
          "exemplar_id":"george__cheerful__en__i2","fit":"exact",
          "position":108,
          "conditioning":"untrained-stock-weights: conditioning plumbing only, no expressive claim"},
 "styles":["warm_neutral", …],
 "voices":["emma","george","default"],"default_voice":"emma"}
```

`style` is `null` for legacy sessions. Every hello also carries
top-level `"expressive_weights":bool` and `"conditioning":"..."`
(also for legacy sessions) so clients can gate style UI on the
weights actually served: true only when
`MOSHI_EXPRESSIVE_WEIGHTS=1` and a real (non-tiny) engine is
serving. The RunPod test page enables its voice/style/intensity pickers
and switch button only after such a hello (remembered per origin
so a styled reconnect can preselect; a stock hello clears it). An explicit style request
that cannot be served (e.g. no `tokenizer.model` for descriptor
tokenization, prefix longer than a capped KV ring) sends a
`style_error` event and closes — never silently unstyled.

## Mid-session switch

Text control message at any point in the session:

```json
{"type":"style_switch","voice":"george","style":"empathetic","intensity":3,"language":"en"}
```

`voice`/`intensity`/`language` optional; voice is fixed at session
start — a switch naming a different voice is a `style_error`
(reconnect to change voice), omitting it keeps the session voice.
`set_style` is an accepted
alias. Semantics:

1. 2 seam frames (text PAD, agent silence, user 440 Hz marker) —
   the same seam shape the trainer splices at segment boundaries.
2. A fresh hybrid prefix for the new style, fitted to the session's
   pinned length (seam-padded or exemplar-truncated; `fit` in the
   ack says which). The pinned length is fixed at session start:
   changing it would remap live KV slots.
3. **Delayed repin:** the injected prefix's KV is copied over
   the pinned slots (CPU `KvRingCache::repin_from`; CUDA
   `kv_repin` kernel) only just before it would evict from the
   live ring, so the *new* style is what survives ring wrap.
   Immediate repin duplicates the prefix in attention (pinned +
   live copies) — measured 2026-12-23 to degenerate an early
   switch and silence a post-wrap switch; a single live copy is
   coherent. Until the delayed repin, the old style remains in
   the pinned slots and the new prefix attends from the live
   ring; duplicate attendance then lasts only the pinned-length
   eviction tail (~9 s).
4. Ack: `{"type":"style_switch_ack", …same fields as hello style…,
   "dialogue_frames":N}`. Errors: `{"type":"style_error","error":…}`
   and the session continues in the previous style.

Switching in a legacy (unstyled) session injects seam+prefix
**unpinned** — it evicts after ~240 s; the ack carries
`pinned_frames:0` and a `warning`. Start styled if persistence
matters.

**Stall:** injection runs inline between audio frames, one full
frame step per prefix frame (~116 max; at the L4 ring step that is
seconds of audio stall, at session start and at switch). There is
no temporal-only or batched prefill plan yet. The drop policy
resyncs after the stall instead of latching. This is the main
known UX cost; a batched/temporal-only prefill is future work.

## Prefix format (train/serve contract)

Identical to the trainer's `prefix_conditioning/codes.py` splice
(loss-masked there; forced here), 17 streams per frame:

```
[delim] [descriptor tokens | agent silence | user 440 Hz]
        [delim] [text PAD | agent exemplar | user 440 Hz] [delim ×2]
```

- Delimiter frame: text zero-token (0), agent silence, user marker.
- Descriptor: `<system> Voice: {Emma|George|Default}. Speak English
  in a {slightly|mildly|clearly|very}
  {style phrase} style. Delivery: {cues}. Language: English (en). </system>`
  — byte-identical to the trainer template, tokenized with the
  serving SentencePiece model (unigram Viterbi encoder in
  `moshi-core` detokenizer), cap 48 tokens (loud error, no
  truncation).
- Exemplar: head ≤64 frames (5.12 s) of the
  voice×style×intensity take (`exemplars/<voice>__<style>__en__i<n>.wav`;
  fallback exact → same voice+style I1 → labelled text-only, never
  another voice's exemplar).
- Marker: 440 Hz sine, amplitude 0.1 (−20 dBFS), user channel.
- Max prefix 116 frames (+3 delay-flush frames at initial
  prefill, so pinned length ≤119). Silence/marker codes tile from
  codec frame 0 at each segment, matching the trainer.
- Initial prefill embeds through the dialogue delay pattern
  (text synchronous, semantic codes from column s−1, acoustic
  from s−3, audio pad before column 0) and primes the delay
  aligner from the prefix tail (agent silence / user marker), so
  dialogue continues the training alignment. Embedding prefix
  columns synchronously and restarting dialogue from audio pads
  collapsed styled sessions to digital silence (fixed
  2026-12-23; switch injections use the same delay-shift with
  live aligner history + tail priming, after a synchronous
  switch was found to silence an audible styled session).
  First dialogue frame embeds
  text PAD; the first 2 emittable frames are suppressed
  (prefix-tail semantics), mirroring LMGen's discard.

## KV pinning

The first `P` ring slots are reserved for the prefix; live frames
ring through the remaining `3001 − P` slots. Total attended length
still caps at 3001, split-K geometry and the captured CUDA graph
are unchanged (`pinned` rides in `frame_scalars`), so the strict
full-ring p95 budget is not regressed by construction — attention
reads the same number of KV entries, plus one branch in slot
mapping. Pinned entries survive arbitrarily long sessions (CPU
oracle test: 116 pinned + 10,000 live steps at the stock ring;
CUDA scalar test: slot/window mapping past wrap). Live history is
what shrinks: ~2885 frames ≈ 231 s at P=116.

Caveats, stated plainly:

- Pinned keys keep their original RoPE phase; relative distance to
  the query grows past the trained context in long sessions
  (PersonaPlex attention-sink arrangement). Whether trained weights
  hold style under that is an eval question (>240 s persistence
  gate), not settled by this plumbing.
- CUDA pinning/repin kernels are compile-checked and unit-tested
  at the scalar/source level; they have **not run on a GPU** in
  this change (no GPU spend). First L4 run must verify parity
  (styled vs CPU oracle tokens) and re-measure full-ring p95 with
  a pinned prefix before any realtime claim.
- CPU forced frames skip depformer/sampling (temporal only); CUDA
  forced frames run the whole frame graph and discard sampled
  output. Temporal KV written is the same; RNG consumption differs
  between backends when a style is used.

## Assets

`MOSHI_STYLE_DIR` (optional):

```text
<dir>/marker_codes.json                  trainer code cache
  {"freq_hz":440,"amplitude":0.1,"sample_rate":24000,
   "silence_codes":[[8 rows]…],"marker_codes":[[8 rows]…]}
<dir>/exemplars/<style>__en__i<n>.wav    mono/stereo 24 kHz PCM16
<dir>/exemplars/<style>__en__i<n>.json   {"codes":[[8 rows]…]}
```

Without `marker_codes.json`, silence/marker PCM is generated and
Mimi-encoded live (same freq/amplitude contract), cached for the
process. Exemplar WAVs are Mimi-encoded live (head 64 frames),
cached likewise. Exemplar fallback: exact id, then same style at
I1. Missing exemplar ⇒ text-only prefix, labelled
`exemplar_source:"missing-text-only"` in hello/ack — never silent.
Tiny synthetic engine: synthetic codes/tokens, labelled
`synthetic-tiny`, plumbing tests only.

Env: `MOSHI_STYLE_DIR`, `MOSHI_EXPRESSIVE_WEIGHTS=1` (label only).

Metrics: `moshi_style_sessions_total`, `moshi_style_switches_total`,
`moshi_style_errors_total`.

Test page: `deploy/runpod/page.html` — style/intensity pickers
(language fixed en), connect with style, switch button mid-session.
