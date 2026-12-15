# Moshi session-server image for GKE (L4). Build from repo root:
#   docker build -f deploy/gke/Dockerfile -t ghcr.io/zaitrarrio/moshi-rs:cuda .
#
# STATE (2026-12-14): real moshi-server binary. CPU backend functional
# (real GGUF + Mimi when weights present, MOSHI_REQUIRE_REAL=1 in
# deployment.yaml so pods never serve synthetic audio) but NOT
# realtime at 7B. CUDA forward compile-checked only, never run on
# hardware; server refuses MOSHI_BACKEND=cuda unless
# MOSHI_ALLOW_UNVERIFIED_CUDA=1, and even then probes + falls back to
# CPU loop until L4 verification wires it in. See README blockers.
FROM rust:1-bookworm AS build
WORKDIR /src
COPY . .
# cudarc dynamic-loading: no CUDA toolkit needed to build.
RUN cargo build --release -p moshi-server --features cuda \
 && cp target/release/moshi-server /moshi-server

FROM nvidia/cuda:12.8.1-runtime-ubuntu24.04
RUN apt-get update \
 && apt-get install -y --no-install-recommends curl ca-certificates \
 && rm -rf /var/lib/apt/lists/*
COPY --from=build /moshi-server /usr/local/bin/moshi-server
RUN mkdir -p /models
EXPOSE 8998
ENTRYPOINT ["/usr/local/bin/moshi-server"]
