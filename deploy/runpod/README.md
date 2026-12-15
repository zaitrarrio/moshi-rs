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
  env and in pod.json only. The test page reads it from the URL
  fragment (`#token=…`), which browsers never send to the server, so the
  page itself carries no secret. Anyone with the full link can use the
  GPU: share it like a password.
- **Lifetime.** `--hours` (default 2, max 12) sets `MOSHI_DEADLINE`; the
  boot script then terminates its own pod with the pod-scoped
  `RUNPOD_API_KEY` RunPod injects. Nothing else stops it: there is no
  idle timeout.
- **Weights.** Q4_K shards (4.56 GB, per-shard SHA-256 from their
  manifest), Mimi and the SentencePiece tokenizer (both SHA-256-pinned)
  from the moshi-rs-app Worker's `/weights/`. With the tokenizer the
  session's `text` events carry the inner monologue.
- **GPUs.** Tried in order until one has stock: L4 (where the server was
  verified, docs/CUDA-FORWARD.md), RTX 4090, A40, RTX A5000. At least
  8 vCPU (`--min-vcpu`): Mimi encode/decode runs on the CPU, and
  realtime was measured on an 8 vCPU host with `MOSHI_MIMI_THREADS=7`.
- **First boot** = apt + rustup + `cargo build --release` + weights
  download; follow it in `status.txt`. A restart of the same pod
  rebuilds (no volume).
