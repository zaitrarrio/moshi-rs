#!/usr/bin/env bash
# Boot script for a moshi-server pod on RunPod. launch.py passes it, and
# the test page as /page.html, in the pod's start command (the stock CUDA
# image has no curl or git yet).
#
# Env (set by launch.py on the pod):
#   AUTH_TOKEN      session token (required; never written to disk or logs)
#   MOSHI_REV       git commit of zaitrarrio/moshi-rs to build
#   MOSHI_DEADLINE  unix time at which the pod terminates itself
#   + every MOSHI_* / *_URL / *_SHA256 knob moshi-server reads
# Injected by RunPod: RUNPOD_POD_ID, RUNPOD_API_KEY (pod-scoped key,
# used only for podTerminate at the deadline).
#
# Port 8998: moshi-server (WebSocket /api/chat, /healthz, /readyz,
# /metrics). Port 8999: the test page plus status.txt / server.log. No
# token on either.
set -u
S=/srv/status
mkdir -p "$S"
exec > >(tee -a "$S/status.txt") 2>&1
say() { echo "[$(date -u +%FT%TZ)] $*"; }
say "boot rev=${MOSHI_REV:-?} deadline=$(date -u -d "@${MOSHI_DEADLINE:-0}" +%FT%TZ 2>/dev/null)"

terminate() {
  say "deadline reached: terminating pod ${RUNPOD_POD_ID:-?}"
  pkill -f moshi-server || true
  while true; do
    if [ -n "${RUNPOD_POD_ID:-}" ] && [ -n "${RUNPOD_API_KEY:-}" ]; then
      curl -s -m 60 https://api.runpod.io/graphql \
        -H "Authorization: Bearer $RUNPOD_API_KEY" -H 'Content-Type: application/json' \
        -d "{\"query\":\"mutation { podTerminate(input: {podId: \\\"$RUNPOD_POD_ID\\\"}) }\"}" \
        -o /dev/null -w "podTerminate HTTP %{http_code}\n"
    else
      say "no RUNPOD_POD_ID / RUNPOD_API_KEY: stop the pod by hand"
    fi
    sleep 60
  done
}
# Wall-clock backstop first: every later failure parks in `sleep infinity`,
# and the pod must still end (2 h if launch.py set no deadline).
DEADLINE=${MOSHI_DEADLINE:-$(( $(date +%s) + 7200 ))}
( while [ "$(date +%s)" -lt "$DEADLINE" ]; do sleep 30; done; terminate ) &

# Status page first, so every later failure is visible on port 8999.
export DEBIAN_FRONTEND=noninteractive
say "apt"
apt-get update -qq && apt-get install -y -qq --no-install-recommends \
  git curl ca-certificates build-essential pkg-config python3 >/dev/null || say "apt failed"
cp /page.html "$S/index.html" 2>/dev/null || true
(cd "$S" && python3 -m http.server 8999 >/dev/null 2>&1) &
say "status page up"

if [ -z "${AUTH_TOKEN:-}" ] || [ ${#AUTH_TOKEN} -lt 24 ]; then
  say "FATAL: AUTH_TOKEN missing or shorter than 24 chars; refusing to serve"
  say "env keys: $(env | cut -d= -f1 | grep -E '^(MOSHI|RUNPOD|MIMI|TOKENIZER)_' | sort | tr '\n' ' ')"
  sleep infinity
fi

say "rustup"
curl -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal -q || { say "FATAL: rustup failed"; sleep infinity; }
export PATH=$HOME/.cargo/bin:$PATH

say "fetch moshi-rs ${MOSHI_REV:-main}"
mkdir -p /src/moshi-rs && cd /src/moshi-rs && git init -q \
  && git fetch -q --depth 1 https://github.com/zaitrarrio/moshi-rs "${MOSHI_REV:-main}" \
  && git checkout -q FETCH_HEAD || { say "FATAL: fetch failed"; sleep infinity; }
say "commit $(git rev-parse HEAD)"

say "build"
cargo build --release -q -p moshi-server --features cuda >> "$S/build.log" 2>&1 \
  || { say "FATAL: build failed, see build.log"; sleep infinity; }
say "built; starting server (weights download on first start)"

nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader || true
mkdir -p "${MOSHI_MODEL_DIR:-/models}"
while true; do
  ./target/release/moshi-server >> "$S/server.log" 2>&1
  say "server exited $?; restart in 5 s"
  sleep 5
done
