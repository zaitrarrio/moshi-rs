# GKE (Autopilot + Pod snapshots) deployment for Moshi sessions

Run Moshi sessions server-side — hybrid route: Mimi on the phone,
transformer on a GKE L4 — with scale-to-zero that doesn't pay the
cold start. Pod snapshots checkpoint a warm pod's full state (CPU
and GPU memory) to Cloud Storage; new session replicas restore
from the snapshot instead of pulling an image and loading ~8.6 GB
of weights.

**Status: sustained throughput realtime on L4; per-frame e2e
latency p95 still slightly over 80 ms at full ring.** Nothing
has been applied to a GCP project (GKE blocked by
GPUS_ALL_REGIONS=0; verification ran on Cloud Run L4 jobs).
Sustained run 2026-12-15 (scripts/l4-verify-e2e.sh, 3500 paced
frames, pipelined Mimi + CUDA graphs, 8 vCPU host): 3499/3500
audio frames out, 1 dropped, output period p50 79.9 ms — the
pipeline keeps up indefinitely at full KV ring. Throughput
critical path at ring: encode ~15 ms + step 48.2 ms ≈ 63 ms
(decode ~16 ms overlapped). Per-frame latency (encode+step+
decode) averages 68.2 ms over the run with 94% of frames
<=80 ms, but at full ring it sums to ~79 ms mean, so p95
exceeds 80 ms — **strict e2e p95<80 realtime not yet claimed.**
Graphs: captured cleanly, token parity exact (110/110 text,
880/880 audio), worth ~0.5-0.8 ms/frame. The run also exposed
and fixed a drop-policy latch bug (transient stall dropped the
rest of the session; now resyncs, regression-tested) and moved
graph capture into warmup.
Manifest defaults: backend cuda, weights q4k, KV f32 (fastest
measured), pipeline+graphs on, Mimi threads 3 (4 vCPU pod; the
8 vCPU verify host used 7 — CPU sizing for realtime on
g2-standard-4 is unmeasured, see Cost).

## Shape

- **Autopilot, one NVIDIA L4 (24 GB) per session pod**
  (g2-standard-4 class: 4 vCPU / 16 GiB). L4 is the GPU Kyutai
  quotes ~200 ms practical latency on and the smallest GKE GPU
  that comfortably holds Moshi (Q8 ~8.5 GB resident incl. Mimi).
  T4 (16 GB) is unproven for Moshi and Turing-generation; not
  planned. GPU-state snapshots are supported on g2 (L4), a2
  (A100), a3-highgpu (H100) — L4 is inside that set.
- **One pod = one session**, pinned for its whole life. Sessions
  are stateful (KV, depformer, Mimi streaming state); there is no
  migration. Scale-out adds pods; scale-in drains
  (`preStop` → `POST /admin/drain`, 1860 s grace covering the
  30-min session cap).
- **Session cap 30 min** (`MOSHI_MAX_SESSION_SECS=1800`), vs
  upstream Kyutai's 4500-step / 360 s cap. The KV cache must be
  sized or windowed for 22,500 steps before this cap is safe —
  see blockers.
- **Pods run under GKE Sandbox (gVisor)** — required for
  snapshots. Autopilot enables Sandbox + Workload Identity by
  default. Requires GKE ≥ 1.35.3-gke.1234000 (setup.sh uses the
  rapid channel).
- **TLS terminates in front** (Gateway/Ingress + managed cert);
  pods speak plain HTTP/WebSocket on 8998 in-cluster. LB backend
  timeout is raised to 3600 s in `service.yaml` — the 30 s default
  would sever every call.

## Cost

From the Dec 14, 2026 analysis (us-central1 list prices):

- L4 node $0.707/hr + Autopilot GPU premium $0.067/hr ≈
  **$0.77/hr per concurrent session**, i.e. **~$0.35–0.39 per
  30-min session** at one session per GPU (Standard mode drops
  the premium). Measured basis caveat: sustained throughput was
  verified on an 8 vCPU / 32 GiB Cloud Run L4 host (Mimi
  threads=7, encode+decode ~31 ms/frame CPU); the
  g2-standard-4 pod (4 vCPU, threads=3) Mimi CPU time is
  unmeasured — if realtime needs 8 vCPU, session cost rises
  with the larger node (g2-standard-8 class). 2 sessions/GPU:
  transformer p95 ~49-51 ms > 40 ms threshold, not feasible;
  cost stays one session per GPU.
- **Idle ≈ $0**: cluster fee $0.10/hr (~$73/mo), covered by the
  $74.40/mo free-tier credit for one zonal Autopilot cluster.
  At 0 replicas no GPU nodes exist. Snapshot storage + any load
  balancer bill separately (small).
- Comparison that motivated this: Gemini Live bills all context
  tokens every turn, so a 30-min session models at ~$3.1–11.8
  depending on compression window — Moshi on L4 is roughly
  8–30× cheaper per half-hour session, before concurrency packing.
  Gemini still wins on brain/tools/no-infra and short calls.

## Cold start vs snapshot restore

- **Cold start** (first replica, or any replica when no matching
  snapshot exists): node provisioning (if scaling from zero) +
  image pull + ~8.6 GB weight download/load + CUDA init + warmup
  frame. Minutes class. This is why the first replica is warmed
  and snapshotted before scaling.
- **Snapshot restore**: Google benchmarks an 8B model restoring in
  ~15 s (up to 89% faster startup). Expect Moshi in that
  seconds-not-minutes class — **untested for Moshi**, and GPU node
  provisioning on scale-up from zero is separate from restore time
  and also unmeasured here. Measure both on the real cluster
  before promising session-start latency.
- Snapshot an **idle** pod (weights resident, warmup done, no
  session attached): external connections close on restore, and a
  mid-session snapshot would clone that session's state into every
  replica. gVisor kernel / GPU driver version mismatch or any
  pod-spec change → silent cold start, not an error; re-snapshot
  after every image/weights/spec change and check
  `kubectl get podsnapshots` after deploys.

## Setup (dry-run first; nothing here spends by default)

```bash
PROJECT=my-project AUTH_TOKEN=... ./deploy/gke/setup.sh   # dry run: prints commands
PROJECT=my-project AUTH_TOKEN=... CONFIRM_CREATE=1 ./deploy/gke/setup.sh
```

`setup.sh` creates the cluster (`--enable-pod-snapshots`), the
snapshot bucket (same region, hierarchical namespace, soft delete
off), IAM for the `moshi` ServiceAccount, the auth secret, and
applies `deployment.yaml` + `service.yaml` + `snapshot.yaml`.
Check L4 quota in the region first — commands are in the script
header; fresh projects often have quota 0.

Then: wait for the single replica
to go Ready (`/readyz` = weights resident + warmup frame), confirm
no session is attached, trigger the snapshot
(`PodSnapshotManualTrigger`, snippet in `snapshot.yaml`), wait for
Ready, then scale. Scale to 0 when idle. A KEDA ScaledObject
(min 0) on a session-broker queue is the planned autoscaler once
there is a broker metric; until then, manual `kubectl scale`.

## Weights: Q8 GGUF (default) or Q4_K shards

`MOSHI_WEIGHTS=q8` (default, unchanged) loads `model.q8.gguf` from
`/models` (`MODEL_URL` download-on-start, pinned SHA-256).
`MOSHI_WEIGHTS=q4k` loads the 4.556 GB Q4_K shard set instead —
CUDA backend only (`MOSHI_BACKEND=cuda`, `--features cuda` image);
the CPU model has no shard path and the server refuses the
combination. Shards live in `MOSHI_SHARD_DIR` (default
`/models/shards`): pre-mount/convert them there, or set
`MOSHI_SHARD_BASE_URL` to a directory/`manifest.json` URL
(`MODEL_URL` is read as the shard base in q4k mode when unset) and
the server downloads `manifest.json` + `moshi-q4k-*.bin` on start,
verifying each shard against the manifest SHA-256 (re-verified at
load unless `MOSHI_SHARD_VERIFY_SHA256=0`). Mimi/tokenizer fetch is
unchanged. Convert a shard set from the SHA-verified Q8 GGUF with
`cargo run --release -p moshi-cli -- convert-q4k --in model.q8.gguf
--out-dir shards/` (docs/Q4K-SHARDS.md). Q4_K frame time on L4 is
not yet measured — Q8 measured ~87–93 ms/frame vs the 80 ms budget.

## Security note

A whole-pod snapshot contains process memory — including
`AUTH_TOKEN`. Treat the snapshot bucket like a secret store: the
IAM grant in setup.sh is scoped to the one ServiceAccount and
bucket; don't widen it, and rotate the token if bucket access
ever broadens.

## Blockers checklist (before this serves realtime voice)

Done 2026-12-14 (no spend):
- [x] **Session server binary** (`moshi-server`): WS endpoint,
      health/ready/drain/metrics, auth, cap, drain on SIGTERM.
      Smoke-tested locally with tiny synthetic engine.
- [x] **Weights distribution**: `MODEL_URL`/`MIMI_URL`/
      `TOKENIZER_URL` download-on-start into `/models`, SHA-256
      verified (Moshika Q8 hash pinned), cache-hit skip, atomic
      rename; gs:// via `gcloud storage cp`. Snapshot captures them.
- [x] **KV sizing for 30-min sessions**: ring-bounded (see
      docs/KV-SIZING.md); Q8 KV + window cap implemented in core,
      `MOSHI_KV_STORAGE`/`MOSHI_KV_WINDOW` knobs.
- [x] **CUDA forward code**: cudarc launch plan + forward in
      moshi-backend-cuda, compile-checked (docs/CUDA-FORWARD.md).

Remaining — need spend / go-ahead:
- [x] **L4 verification**: CUDA forward parity vs CPU, split-K
      attention, Q4_K, server smoke (docs/CUDA-FORWARD.md).
- [ ] **Sustained e2e verification**: pipelined decode + CUDA
      graphs, 500 paced frames at full ring, drop rate ~0
      (scripts/l4-verify-e2e.sh; blocked on ADC reauth 2026-12-15).
- [ ] **gVisor GPU snapshot test**: snapshot warm pod, restore,
      measure restore + node-provision time, serve from restored pod.
- [ ] **L4 quota** in region >= peak concurrent sessions.
- [x] **2 sessions/GPU?** No — single-session transformer p95
      51 ms at full ring exceeds the 40 ms packing threshold.

## Where this slots in later

Standalone now: `setup.sh` creates its own Autopilot cluster so
the target can be proven without touching anything else. Later,
the cluster belongs in maximal-infra (Terraform-managed, Fabric
modules) with this directory's manifests applied on top — cluster
lifecycle in Terraform, workload + snapshot policy here. Nothing
in these manifests assumes the standalone cluster beyond
Autopilot + pod snapshots + L4 availability.
