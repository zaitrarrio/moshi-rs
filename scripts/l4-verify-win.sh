#!/usr/bin/env bash
# Close strict e2e p95<80 at full ring: A/B thread pools, matvec v2,
# Mimi-GPU hybrid, combined. Each sustained run 3500 paced frames;
# gate = moshi_frame_ms_last500_p95 < 80 (frames >=3000, full ring),
# drops ~0. Env WIN_RUNS subset, WIN_FRAMES override for smoke.
set -u
cd /app
export PATH=$HOME/.cargo/bin:$PATH
W=/tmp/weights; mkdir -p $W/shards $W/model
FRAMES=${WIN_FRAMES:-3500}; MEASURE=$((FRAMES-500))
echo "== host"; nproc; grep -m1 "model name" /proc/cpuinfo; free -g | head -2
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
dl() {
  if [ -f "$2" ] && echo "$3  $2" | sha256sum -c - >/dev/null 2>&1; then echo "cached $2"; return 0; fi
  for i in 1 2 3 4 5; do curl -fL -C - --retry 3 --connect-timeout 30 -o "$2" "$1" && break; echo "retry $i"; sleep 5; done
  echo "$3  $2" | sha256sum -c -
}
dl "https://huggingface.co/kyutai/moshika-candle-q8/resolve/main/model.q8.gguf" $W/model.q8.gguf 4ff7a871cf427da6e1dca0298c9347ac00860d527b7a60319f62ee6d05810106 || exit 1
dl "https://moshi-rs-app.maximalize.workers.dev/weights/mimi.safetensors" $W/mimi.safetensors 09b782f0629851a271227fb9d36db65c041790365f11bbe5d3d59369cf863f50 || exit 1
./target/release/moshi-cli convert-q4k --in $W/model.q8.gguf --out-dir $W/shards || exit 1
rm -f $W/model.q8.gguf; ln -sfn $W/shards $W/model/shards; ln -sfn $W/mimi.safetensors $W/model/mimi.safetensors
CF="./target/release/examples/cuda_forward"

echo "== matvec v2 smoke+parity+bench"
MOSHI_MATVEC=v1 $CF --shards $W/shards --greedy --frames 110 --dump-tokens /tmp/v1.tsv 2>&1 | tail -2
MOSHI_MATVEC=v2 $CF --shards $W/shards --greedy --frames 110 --dump-tokens /tmp/v2.tsv 2>&1 | tail -2
diff <(grep -v '^#' /tmp/v1.tsv) <(grep -v '^#' /tmp/v2.tsv) && echo "MATVEC PARITY EXACT" || echo "MATVEC PARITY DIFF"
for mv in v1 v2 v2r2; do
  echo "-- matvec $mv short"; MOSHI_MATVEC=$mv MOSHI_CUDA_GRAPHS=1 $CF --shards $W/shards --greedy --kv f32 --warmup 10 --bench-frames 100 2>&1 | grep -E "bench:|matvec"
  echo "-- matvec $mv ring"; MOSHI_MATVEC=$mv MOSHI_CUDA_GRAPHS=1 $CF --shards $W/shards --greedy --kv f32 --bench-at-position 3000 --warmup 0 --bench-frames 100 2>&1 | grep -E "bench:|matvec"
done

echo "== mimi GPU parity"
MOSHI_MIMI_ENC_THREADS=4 MOSHI_MIMI_DEC_THREADS=4 ./target/release/examples/mimi_gpu_parity --weights $W/mimi.safetensors --frames 200 --warmup 20
echo "mimi_gpu_parity exit=$?"

run_server() {
  name=$1; shift
  echo "== SUSTAINED $name env: $*"
  env MOSHI_BACKEND=cuda MOSHI_WEIGHTS=q4k MOSHI_KV_STORAGE=f32 MOSHI_REQUIRE_REAL=1 \
    MOSHI_MODEL_DIR=$W/model MOSHI_PORT=8998 AUTH_TOKEN=verify \
    MOSHI_CUDA_GRAPHS=1 MOSHI_PIPELINE=1 "$@" \
    ./target/release/moshi-server > /tmp/server-$name.log 2>&1 &
  SRV=$!
  ok=0; for i in $(seq 1 90); do curl -sf http://127.0.0.1:8998/readyz >/dev/null && { ok=1; break; }; sleep 2; done
  if [ $ok = 0 ]; then echo "READY FAIL $name"; tail -20 /tmp/server-$name.log; kill $SRV 2>/dev/null; return; fi
  python3 scripts/e2e_client.py --frames $FRAMES --measure-from $MEASURE --token verify
  echo "-- metrics $name"; curl -s http://127.0.0.1:8998/metrics | grep -E "frames_|frame_ms_last|stage"
  kill $SRV 2>/dev/null; sleep 3; grep -E "mimi|matvec|graph" /tmp/server-$name.log | tail -5
}
RUNS=${WIN_RUNS:-baseline threads24 threads43 matvec2 mimigpu combined}
for r in $RUNS; do case $r in
  baseline) run_server baseline MOSHI_MIMI_ENC_THREADS=3 MOSHI_MIMI_DEC_THREADS=4 MOSHI_MATVEC=v1 ;;
  threads24) run_server threads24 MOSHI_MIMI_ENC_THREADS=2 MOSHI_MIMI_DEC_THREADS=4 MOSHI_MATVEC=v1 ;;
  threads43) run_server threads43 MOSHI_MIMI_ENC_THREADS=4 MOSHI_MIMI_DEC_THREADS=3 MOSHI_MATVEC=v1 ;;
  matvec2) run_server matvec2 MOSHI_MIMI_ENC_THREADS=3 MOSHI_MIMI_DEC_THREADS=4 MOSHI_MATVEC=v2 ;;
  mimigpu) run_server mimigpu MOSHI_MIMI_ENC_THREADS=2 MOSHI_MIMI_DEC_THREADS=2 MOSHI_MATVEC=v1 MOSHI_MIMI_GPU=1 ;;
  combined) run_server combined MOSHI_MIMI_ENC_THREADS=2 MOSHI_MIMI_DEC_THREADS=2 MOSHI_MATVEC=v2 MOSHI_MIMI_GPU=1 ;;
  small) run_server small MOSHI_MIMI_ENC_THREADS=2 MOSHI_MIMI_DEC_THREADS=2 MOSHI_MATVEC=v2 ;;
esac; done
echo "== DONE"
