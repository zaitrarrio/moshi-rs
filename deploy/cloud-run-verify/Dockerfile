# L4 verification image: builds moshi-server + cuda_forward + moshi-cli +
# mimi bench, runs scripts/l4-verify-e2e.sh as a Cloud Run GPU job
# (override CMD with scripts/l4-verify.sh for the older matrix).
FROM nvidia/cuda:12.8.0-devel-ubuntu24.04
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl ca-certificates python3 build-essential pkg-config git \
    && rm -rf /var/lib/apt/lists/*
RUN curl -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal
ENV PATH=/root/.cargo/bin:$PATH
WORKDIR /app
COPY . /app
RUN cargo build --release -p moshi-cli \
 && cargo build --release -p moshi-server --features cuda \
 && cargo build --release -p moshi-backend-cuda --features cuda --example cuda_forward --example mimi_gpu_parity \
 && cargo build --release -p moshi-mimi --example bench
CMD ["bash", "scripts/l4-verify-e2e.sh"]
