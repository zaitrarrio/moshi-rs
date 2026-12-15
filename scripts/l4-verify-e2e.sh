#!/usr/bin/env bash
# L4 e2e close-out: CUDA graphs A/B (transformer) + sustained paced
# server run at full KV ring (pipelined Mimi decode).
# Runs inside Cloud Run L4 job; image from deploy/cloud-run-verify/.
set -u
cd /app
export PATH=$HOME/.cargo/bin:$PATH
W=/tmp/weights; mkdir -p $W/shards
echo "== host"; nproc; grep -m1 "model name" /proc/cpuinfo; free -g | head -2
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv

dl() {
  if [ -f "$2" ] && echo "$3  $2" | sha256sum -c - >/dev/null 2>&1; then echo "cached $2"; return 0; fi
  for i in 1 2 3 4 5; do
    curl -fL -C - --retry 3 --connect-timeout 30 -o "$2" "$1" && break
    echo "retry $i $1"; sleep 5
  done
  echo "$3  $2" | sha256sum -c -
}
echo "== weights download"
dl "https://huggingface.co/kyutai/moshika-candle-q8/resolve/main/model.q8.gguf" $W/model.q8.gguf 4ff7a871cf427da6e1dca0298c9347ac00860d527b7a60319f62ee6d05810106 || exit 1
dl "https://moshi-rs-app.maximalize.workers.dev/weights/mimi.safetensors" $W/mimi.safetensors 09b782f0629851a271227fb9d36db65c041790365f11bbe5d3d59369cf863f50 || exit 1
ls -la $W

echo "== convert q4k shards"
./target/release/moshi-cli convert-q4k --in $W/model.q8.gguf --out-dir $W/shards || exit 1

CF="./target/release/examples/cuda_forward"
echo "== transformer bench Q4_K f32 graphs ON short"
MOSHI_CUDA_GRAPHS=1 $CF --shards $W/shards --greedy --kv f32 --warmup 10 --bench-frames 100 2>&1 | grep -E "bench:|graph|resident"
echo "== transformer bench Q4_K f32 graphs OFF short"
MOSHI_CUDA_GRAPHS=0 $CF --shards $W/shards --greedy --kv f32 --warmup 10 --bench-frames 100 2>&1 | grep -E "bench:|graph|resident"
echo "== transformer bench Q4_K f32 graphs ON pos3000"
MOSHI_CUDA_GRAPHS=1 $CF --shards $W/shards --greedy --kv f32 --bench-at-position 3000 --warmup 0 --bench-frames 100 2>&1 | grep -E "bench:|graph|resident"
echo "== transformer bench Q4_K f32 graphs OFF pos3000"
MOSHI_CUDA_GRAPHS=0 $CF --shards $W/shards --greedy --kv f32 --bench-at-position 3000 --warmup 0 --bench-frames 100 2>&1 | grep -E "bench:|graph|resident"
echo "== parity graphs vs no-graphs tokens 110f"
MOSHI_CUDA_GRAPHS=1 $CF --shards $W/shards --greedy --frames 110 --dump-tokens /tmp/q4k-graph.tsv 2>&1 | tail -2
MOSHI_CUDA_GRAPHS=0 $CF --shards $W/shards --greedy --frames 110 --dump-tokens /tmp/q4k-nograph.tsv 2>&1 | tail -2
python3 - <<'PY'
def load(p):
    return [l.rstrip('\n').split('\t') for l in open(p) if not l.startswith('#') and l.strip()]
a,b=load('/tmp/q4k-graph.tsv'),load('/tmp/q4k-nograph.tsv')
n=min(len(a),len(b))
text=sum(1 for i in range(n) if a[i][1]==b[i][1])
aa=[r[2].split(',') for r in a]; bb=[r[2].split(',') for r in b]
audio=sum(1 for i in range(n) for j in range(8) if aa[i][j]==bb[i][j])
print(f"graph-vs-nograph text agree {text}/{n}; audio {audio}/{8*n} = {audio/(8*n):.3f}" if n else "no rows")
PY

# Per-direction Mimi pools (enc+dec should fit 8 vCPU alongside
# networking; session thread = encode caller + LM step). A/B by
# exporting MOSHI_MIMI_ENC_THREADS / MOSHI_MIMI_DEC_THREADS /
# MOSHI_MIMI_SPIN in the job env, e.g. enc/dec in {2,3,4} with
# enc+dec<=7, spin in {0,50,200}. Do NOT set legacy
# MOSHI_MIMI_THREADS here: it now sizes EACH direction (7 => 7+7).
ENC=${MOSHI_MIMI_ENC_THREADS:-3}; DEC=${MOSHI_MIMI_DEC_THREADS:-4}; SPIN=${MOSHI_MIMI_SPIN:-200}
echo "== sustained server e2e (pipelined, graphs on, mimi enc=$ENC dec=$DEC spin=$SPIN)"
echo "== mimi GPU SEANet parity + bench (hybrid: GPU convs, CPU transformer/RVQ)"
# Exit 2 = token mismatch vs CPU (ELU expf risk, docs/MIMI-GPU.md);
# script continues so the server A/B below still runs.
MOSHI_MIMI_THREADS=7 ./target/release/examples/mimi_gpu_parity \
  --weights $W/mimi.safetensors --frames 200 --warmup 20
echo "mimi_gpu_parity exit=$?"

echo "== sustained server e2e (pipelined, graphs on, mimi threads=7)"
mkdir -p $W/model && cp -r $W/shards $W/model/shards && cp $W/mimi.safetensors $W/model/mimi.safetensors
MOSHI_BACKEND=cuda MOSHI_WEIGHTS=q4k MOSHI_KV_STORAGE=f32 MOSHI_REQUIRE_REAL=1 \
MOSHI_MODEL_DIR=$W/model MOSHI_PORT=8998 AUTH_TOKEN=verify \
MOSHI_CUDA_GRAPHS=1 MOSHI_PIPELINE=1 \
MOSHI_MIMI_ENC_THREADS=$ENC MOSHI_MIMI_DEC_THREADS=$DEC MOSHI_MIMI_SPIN=$SPIN \
./target/release/moshi-server > /tmp/server.log 2>&1 &
SRV=$!
for i in $(seq 1 90); do curl -sf http://127.0.0.1:8998/readyz && break; sleep 2; done; echo
curl -s http://127.0.0.1:8998/healthz; echo
# 3500 paced frames = 280 s; measure frames >=3000 (full ring, 500 frames)
python3 scripts/e2e_client.py --frames 3500 --measure-from 3000 --token verify
echo "== metrics after sustained run"
curl -s http://127.0.0.1:8998/metrics; echo
kill $SRV 2>/dev/null; sleep 2; tail -30 /tmp/server.log

echo "== sustained server e2e GPU MIMI (MOSHI_MIMI_GPU=1, pipelined, graphs on)"
# Same sustained shape as above for a direct A/B; decode worker owns
# the GPU decoder (cross-thread context use is part of this gate).
# Watch: step time must not regress from SM contention with the
# pipelined GPU decode; encode stage should drop ~11 ms.
MOSHI_BACKEND=cuda MOSHI_WEIGHTS=q4k MOSHI_KV_STORAGE=f32 MOSHI_REQUIRE_REAL=1 \
MOSHI_MODEL_DIR=$W/model MOSHI_PORT=8998 AUTH_TOKEN=<redacted> \
MOSHI_CUDA_GRAPHS=1 MOSHI_PIPELINE=1 MOSHI_MIMI_ENC_THREADS=$ENC MOSHI_MIMI_DEC_THREADS=$DEC MOSHI_MIMI_GPU=1 \
./target/release/moshi-server > /tmp/server-gpu-mimi.log 2>&1 &
SRV=$!
for i in $(seq 1 90); do curl -sf http://127.0.0.1:8998/readyz && break; sleep 2; done; echo
curl -s http://127.0.0.1:8998/healthz; echo
grep -E "mimi_gpu|mimi_decode_error|mimi_gpu_reset_error" /tmp/server-gpu-mimi.log || true
python3 scripts/e2e_client.py --frames 3500 --measure-from 3000 --token verify
echo "== metrics after GPU-mimi sustained run"
curl -s http://127.0.0.1:8998/metrics; echo
kill $SRV 2>/dev/null; sleep 2; tail -30 /tmp/server-gpu-mimi.log
echo "== DONE"
