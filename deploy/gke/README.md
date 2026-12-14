# GKE (Autopilot + Pod snapshots) deployment for Moshi sessions

Run Moshi sessions server-side — hybrid route: Mimi on the phone,
transformer on a GKE L4 — with scale-to-zero that doesn't pay the
cold start. Pod snapshots checkpoint a warm pod's full state (CPU
and GPU memory) to Cloud Storage; new session replicas restore
from the snapshot instead of pulling an image and loading ~8.6 GB
of weights.

**Status: deploy target only.** Manifests, image definition, and
setup script are written and validated locally (YAML parse +
dry-run). Nothing has been applied to a GCP project, and the image
currently packages `moshi-cli` as a placeholder — there is no CUDA
session server in moshi-rs yet, so this does not serve voice today.
Blockers below are the path from here to a real session.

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
  the premium). Packing 2 sessions/GPU would halve it; unmeasured,
  jitter coupling is a real risk, not assumed.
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

Then, once the session server exists: wait for the single replica
to go Ready (`/readyz` = weights resident + warmup frame), confirm
no session is attached, trigger the snapshot
(`PodSnapshotManualTrigger`, snippet in `snapshot.yaml`), wait for
Ready, then scale. Scale to 0 when idle. A KEDA ScaledObject
(min 0) on a session-broker queue is the planned autoscaler once
there is a broker metric; until then, manual `kubectl scale`.

## Security note

A whole-pod snapshot contains process memory — including
`AUTH_TOKEN`. Treat the snapshot bucket like a secret store: the
IAM grant in setup.sh is scoped to the one ServiceAccount and
bucket; don't widen it, and rotate the token if bucket access
ever broadens.

## Blockers checklist (before this serves a session)

- [ ] **CUDA forward**: wire `moshi-backend-cuda` (cudarc) into a
      real forward, verified on L4 vs the CPU reference
      (`docs/PARITY.md`). Compile-checked only today.
- [ ] **Session server binary** (`moshi-server`): WebSocket
      endpoint, `/healthz`, `/readyz` (weights + warmup),
      `/admin/drain`, auth, session cap, one session/process.
      Swap it into the Dockerfile entrypoint when it lands.
- [ ] **KV sizing for 30-min sessions** (22,500 steps): window or
      quantize KV so the cap doesn't OOM; upstream caps at 360 s.
- [ ] **Weights distribution**: `MODEL_URL` download into
      `/models` (snapshot captures them), or bake into image, or
      pull from GCS / Artifact Registry. Decide + pin hashes.
- [ ] **gVisor GPU snapshot test**: snapshot a warm pod on L4,
      restore a second replica, measure restore + node-provision
      time, serve a session from the restored pod.
- [ ] **L4 quota** in the chosen region ≥ peak concurrent
      sessions (one L4 each).
- [ ] **Frame-time measurement on L4** for our stack vs the
      80 ms budget; decides whether 2 sessions/GPU is ever safe.

## Where this slots in later

Standalone now: `setup.sh` creates its own Autopilot cluster so
the target can be proven without touching anything else. Later,
the cluster belongs in maximal-infra (Terraform-managed, Fabric
modules) with this directory's manifests applied on top — cluster
lifecycle in Terraform, workload + snapshot policy here. Nothing
in these manifests assumes the standalone cluster beyond
Autopilot + pod snapshots + L4 availability.
