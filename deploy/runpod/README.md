# moshi-server on RunPod

One on-demand GPU pod running `moshi-server` (CUDA, Q4_K weights,
pipelined Mimi, CUDA graphs: the GKE manifest's settings) from the
stock `nvidia/cuda:12.8.1-devel-ubuntu24.04` image. No image to build or
publish: the pod builds the server at a pinned commit on first boot.

```bash
deploy/runpod/launch.py up                 # HEAD of this checkout (must be pushed), 2 h
deploy/runpod/launch.py up --hours 6 --rev <sha> --gpu "NVIDIA L4"
deploy/runpod/launch.py status             # pod state + /healthz, /readyz
deploy/runpod/launch.py down               # terminate now
```

Needs `RUNPOD_API_KEY` in the environment. `up` writes
`deploy/runpod/pod.json` (git-ignored, mode 600): pod id, URLs, the
session token and the test-page link.

- **Ports.** 8998 = moshi-server (`wss://<pod>-8998.proxy.runpod.net/api/chat`,
  `/healthz`, `/readyz`, `/metrics`). 8999 = a test page (mic in, speaker
  out, inner monologue) with `status.txt`, `build.log` and `server.log`.
- **Token.** A fresh 32-char `AUTH_TOKEN` per pod, kept in the pod's
  env and in pod.json. boot.sh embeds it in the served test page so
  the plain page URL works (`--no-embed-token` restores the
  `#token=` fragment link). Anyone who can open the page can use
  the GPU: share the URL like a password.
- **Lifetime.** `--hours` (default 2, min 0.25, max 12) sets
  `MOSHI_DEADLINE`; the boot script then terminates its own pod with the pod-scoped
  `RUNPOD_API_KEY` RunPod injects. Nothing else stops it: there is no
  idle timeout. A non-numeric/zero/absurd deadline at first boot
  falls back to +2 h with a WARN in status.txt instead of killing
  the pod (watchdog guard).
- **Weights.** Stock Q4_K shards (4.56 GB, per-shard SHA-256 from
  their manifest) by default, Mimi and the SentencePiece tokenizer
  (both SHA-256-pinned) from the moshi-rs-app Worker's `/weights/`.
  `--weights q8 --model-url/--model-sha256` or `--weights q4k
  --shard-base-url` serve other (e.g. expressive finetuned) weights;
  `--expressive` asserts trained weights and refuses stock sources.
  See EXPRESSIVE.md. With the tokenizer the session's `text` events
  carry the inner monologue.
- **GPUs.** Tried in order until one has stock: L4 (where the server was
  verified, docs/CUDA-FORWARD.md), RTX 4090, A40, RTX A5000. At least
  8 vCPU (`--min-vcpu`): Mimi encode/decode runs on the CPU, and
  realtime was measured on an 8 vCPU host; per-direction Mimi pools default enc 3 / dec 4 (`--mimi-enc-threads`/`--mimi-dec-threads`). `--cloud community` selects the cheaper pool (e.g. RTX 3090).
- **First boot** = apt + rustup + `cargo build --release` + weights
  download; follow it in `status.txt`. A restart of the same pod
  rebuilds (no volume). Measured 2026-12-15 (L4, RunPod secure cloud,
  US, commit e8ed85c): boot to `built` 40 s, `/readyz` 6 min after the
  pod was created (almost all of it the 4.56 GB shard download); a 10 s
  paced session then returned 125 / 125 frames, none dropped, 64.7 ms
  mean per frame (encode 16.0, step 28.6, decode 20.3). An earlier pod
  on another L4 host never reached its status page in 15 min (CPU idle,
  cause not seen; the boot script then started the page only after its
  checks). `launch.py down` and relaunch if `status.txt` stays dark.
