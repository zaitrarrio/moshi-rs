# Moshi session-server image for GKE (L4). Build from the repo root:
#   docker build -f deploy/gke/Dockerfile -t ghcr.io/zaitrarrio/moshi-rs:cuda .
#
# HONEST STATE (2026-12-14): there is no CUDA session server in
# moshi-rs yet. moshi-backend-cuda is cudarc kernel sources +
# launch geometry, compile-checked only, never run on hardware;
# the wgpu forward exists but has no server around it either.
# This image therefore packages the closest real binary, moshi-cli
# (info / inspect / step / bench-gpu), purely so the image build
# and the GKE manifests can be validated end to end. It does NOT
# serve sessions: the default command prints engine info and exits.
#
# What must land before this image is real:
#   1. CUDA forward wired through moshi-backend-cuda (cudarc),
#      verified on an L4 against the CPU reference (docs/PARITY.md).
#   2. A session-server binary (moshi-server) implementing the
#      contract deployment.yaml assumes: WebSocket session endpoint
#      on MOSHI_PORT, GET /healthz (process), GET /readyz (weights
#      resident + warmup frame done), POST /admin/drain, AUTH_TOKEN
#      check, MOSHI_MAX_SESSION_SECS cap, one session per process.
#   3. Weights distribution: MODEL_URL download into /models on
#      first start (snapshot then captures them), or weights baked
#      into the image / pulled from GCS or Artifact Registry.
# When (2) lands, swap the final-stage COPY + ENTRYPOINT to
# moshi-server and re-snapshot; nothing else in deploy/gke changes.
FROM rust:1-bookworm AS build
WORKDIR /src
COPY . .
# Default features only: no wgpu (no Vulkan in the runtime image),
# no CUDA toolkit needed at build time (cudarc dynamic-loading).
RUN cargo build --release -p moshi-cli \
 && cp target/release/moshi-cli /moshi-cli

# CUDA runtime base so the eventual cudarc server finds libcuda
# userspace + NVRTC; the driver itself comes from the GKE node.
# The placeholder CLI needs none of this, but building on the real
# base now surfaces base-image problems before the server lands.
FROM nvidia/cuda:12.8.1-runtime-ubuntu24.04
RUN apt-get update \
 && apt-get install -y --no-install-recommends curl ca-certificates \
 && rm -rf /var/lib/apt/lists/*
COPY --from=build /moshi-cli /usr/local/bin/moshi-cli
# Weights mount point (emptyDir in deployment.yaml).
RUN mkdir -p /models
EXPOSE 8998
ENTRYPOINT ["/usr/local/bin/moshi-cli"]
CMD ["info"]
