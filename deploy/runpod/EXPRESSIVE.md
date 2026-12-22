# Expressive Moshi deploy runbook (RunPod)

Deploy the expressive-trained weights behind the style API
(docs/STYLE-API.md) with the test page. Prep only: nothing here has
been run against expressive weights yet; the first run is also the
CUDA KV-pinning GPU check (below).

## Which weights

- **Q8 GGUF preferred** (user choice 2026-12-22, "Keep Q8"): best
  fidelity. Measured on a community RTX 3090 with stock weights:
  frame ~72-74 ms against the 80 ms budget, realtime, thin
  headroom. Full-ring (3001-frame) p95 with a pinned prefix is
  unmeasured; the KV check measures it.
- **Q4_K shards fallback**: brighter, much faster (stock frame mean
  ~32 ms on the same 3090 class). Use if Q8 drops frames at full
  ring or the only stock is a slower card.
- **A40 caution**: ~696 GB/s vs the 3090's ~936 GB/s; Q8 is
  bandwidth-bound and may miss 80 ms on A40. A40 = Q4_K only until
  measured otherwise. L4/4090 secure-cloud also fine for Q8.

## Preconditions (from the training/converter tracks)

1. Expressive Q8 GGUF at a fetchable URL + its SHA-256, **or**
   expressive Q4_K shard set (manifest.json + shards) at a base URL.
   Converter gate caveat: the server pins the *stock* Q8 hash; a
   finetuned GGUF served without `MODEL_SHA256` override is rejected
   / redownloaded over. launch.py enforces URL+SHA together and
   refuses `--expressive` on stock sources.
2. Style assets tar.gz: `exemplars/<style>__en__i<n>.wav` (32 takes)
   + `marker_codes.json` at the tar root, + its SHA-256. Without it
   the server still runs but prefixes are text-only and labelled
   `exemplar_source:"missing-text-only"`, not the trained format,
   do not judge quality from that.
3. A pushed moshi-rs rev containing the style API + page gate
   (hello `expressive_weights`). Pass it explicitly with `--rev`;
   the pod builds exactly that commit.
4. `RUNPOD_API_KEY` in the environment (or the proxy that injects
   it). Spend guard: `--hours` is the hard wall-clock cap, the pod
   terminates itself at the deadline (boot.sh watchdog; implausible
   deadlines fall back to +2 h with a WARN in status.txt rather than
   killing the pod at boot).

## Budget (~$4 deploy sub-cap)

Community RTX 3090 was $0.22/hr (2026-12-22 stock pod). A 3 h
window (boot/build/download ~10-15 min, KV check ~6 min, listening
session, slack) is ~$0.66 at that rate; even at 3x the rate it
stays inside $4. A40 community is the same class. Secure-cloud
L4/A40 costs more per hour, keep `--hours 3` and terminate early
with `launch.py down` when done; do not raise hours to "be safe",
the deadline is the spend cap.

## Launch (Q8, community 3090)

```bash
deploy/runpod/launch.py up \
  --cloud community --gpu "NVIDIA GeForce RTX 3090" \
  --hours 3 --rev <pushed-sha> \
  --weights q8 --expressive \
  --model-url <expressive-q8-gguf-url> \
  --model-sha256 <sha256-of-that-gguf> \
  --style-assets-url <style-assets-tar.gz-url> \
  --style-assets-sha256 <sha256-of-tarball>
```

Q4_K variant: `--weights q4k --expressive --shard-base-url
<shard-base-url>` (drop `--model-*`). Finetuned shards land in
`/models/shards-<hash-of-base>` so they can never mix with a stock
set on a reused volume.

`up` writes `deploy/runpod/pod.json` (git-ignored, mode 600) with
the **plain page URL**, boot.sh embeds the session token in the
page, no `#token=` fragment needed. Anyone with the URL can use the
GPU: share it like a password, terminate when done.

## Verify before judging audio

1. `deploy/runpod/launch.py status`, pod RUNNING, `/readyz` 200.
   First boot builds + downloads (~8.2 GB Q8 / ~4.6 GB Q4_K); follow
   `https://<pod>-8999.proxy.runpod.net/status.txt`. Check there:
   `watchdog deadline=... in Ns` sane, `session token embedded`,
   `style assets unpacked`, no `WARN`.
2. Open the plain page URL, Connect with no style. Hello in the log
   must show `"expressive_weights":true` and the trained-weights
   conditioning label; only then do the style/intensity pickers and
   Switch button enable (stock hello keeps them disabled). If they
   stay disabled, the weights/env are wrong, fix that first, do
   not work around the gate.
3. Pick a style + intensity, Disconnect, Connect again: styled
   session, hello `style.pinned_frames` > 0,
   `exemplar_source` not `missing-text-only`. Talk; switch style
   mid-session; ack reports the same `pinned_frames`.

## CUDA KV-pinning GPU check (>240 s persistence)

Script (ready, not yet run on GPU):
`scripts/kv_pinning_gpu_check.py`, paced styled session past the
3001-frame ring wrap, style switch after wrap, machine checks on
hello/ack pinned frames, recv counts and wrap-window latency;
saves `output.wav` + monologue + report.json. Style persistence
itself is a listening judgement on that wav (pre-wrap vs post-wrap
vs post-switch), never auto-claimed by the script.

```bash
python3 scripts/kv_pinning_gpu_check.py \
  --url wss://<pod>-8998.proxy.runpod.net/api/chat \
  --token <token from pod.json> \
  --style cheerful --intensity 2 \
  --switch-style empathetic --switch-intensity 3 \
  --seconds 330 --switch-at 275 \
  --input-wav prompts.wav \   # 24 kHz mono PCM16 spoken prompts, looped
  --out-dir kv-check-out
```

Note `MOSHI_MAX_SESSION_SECS=1800` in launch.py env already allows
the 330 s session. Silence input (no `--input-wav`) checks plumbing
only and is labelled a weak probe in the report.

Pass bar: exit 0 (all machine checks), wrap-window p95 frame
latency inside the 80 ms pacing budget with no drop latch, and a
human listening verdict on output.wav. Q8 failing the latency bar
at full ring on 3090 => rerun the same check on Q4_K shards before
any realtime claim.

## Teardown

```bash
deploy/runpod/launch.py down        # terminate now
deploy/runpod/launch.py status      # confirm gone / not answering
```

The deadline watchdog is the backstop, not the plan: terminate
explicitly and confirm, then report actual pod-hours against the
$4 sub-cap. Never touch other running pods (stock test pod is a
separate track).
