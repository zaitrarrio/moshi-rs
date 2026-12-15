#!/usr/bin/env bash
# L4 end-to-end verification: Q4_K + KV storage + Mimi timing + server smoke.
# Runs inside Cloud Run L4 job (see deploy/cloud-run-verify/README.md).
set -u
cd /app
export PATH=$HOME/.cargo/bin:$PATH
W=/tmp/weights; mkdir -p $W/shards
echo "== host"; nproc; grep -m1 "model name" /proc/cpuinfo; free -g | head -2
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv

dl() { # url dest sha256
  if [ -f "$2" ] && echo "$3  $2" | sha256sum -c - >/dev/null 2>&1; then echo "cached $2"; return 0; fi
  for i in 1 2 3 4 5; do
    curl -fL -C - --retry 3 --connect-timeout 30 -o "$2" "$1" && break
    echo "retry $i $1"; sleep 5
  done
  echo "$3  $2" | sha256sum -c -
}
echo "== weights download"
dl "https://huggingface.co/kyutai/moshika-candle-q8/resolve/main/model.q8.gguf" $W/model.q8.gguf 4ff7a871cf427da6e1dca0298c9347ac00860d527b7a60319f62ee6d05810106 || exit 1
dl "https://moshi-rs-app.maximalize.workers.dev/weights/mimi.safetensors" $W/mimi.safetensors 09b782f0629851a271227fb9d36db65c041790365f11bbe5d3d59369cf863f50 || echo "mimi sha check skipped/failed - see log"
ls -la $W

echo "== convert q4k shards (local, from SHA-verified GGUF)"
./target/release/moshi-cli convert-q4k --in $W/model.q8.gguf --out-dir $W/shards || exit 1
ls -la $W/shards | head

CF="./target/release/examples/cuda_forward"
echo "== Q8 baseline sanity 25f greedy + tokens"
$CF --weights $W/model.q8.gguf --greedy --frames 110 --dump-tokens /tmp/q8.tsv 2>&1 | tail -5
echo "== Q4_K greedy 110f tokens (parity vs Q8)"
$CF --shards $W/shards --greedy --frames 110 --dump-tokens /tmp/q4k.tsv 2>&1 | tail -5
python3 - <<'PY'
def load(p):
    rows=[]
    for l in open(p):
        if l.startswith('#') or not l.strip(): continue
        f=l.rstrip('\n').split('\t'); rows.append(f)
    return rows
a,b=load('/tmp/q8.tsv'),load('/tmp/q4k.tsv')
n=min(len(a),len(b)); print(f"parity frames={n}")
if n:
    text=sum(1 for i in range(n) if a[i][1]==b[i][1])
    # dump format: position<TAB>text<TAB>audio0,...,audio7<TAB>aligned
    aa=[r[2].split(',') for r in a]; bb=[r[2].split(',') for r in b]
    audio=sum(1 for i in range(n) for j in range(8) if aa[i][j]==bb[i][j])
    print(f"text agree {text}/{n} = {text/n:.3f}; audio slices agree {audio}/{8*n} = {audio/(8*n):.3f}")
    print("q8 text[:30] ", [r[1] for r in a[:30]])
    print("q4k text[:30]", [r[1] for r in b[:30]])
PY

echo "== legacy-attention Q4_K tokens (parity vs split)"
MOSHI_CUDA_ATTN=legacy $CF --shards $W/shards --greedy --frames 110 --dump-tokens /tmp/q4k-legacy.tsv 2>&1 | tail -2
python3 - <<'PYEOF'
def load(p):
    return [l.rstrip('\n').split('\t') for l in open(p) if not l.startswith('#') and l.strip()]
a,b=load('/tmp/q4k.tsv'),load('/tmp/q4k-legacy.tsv')
n=min(len(a),len(b))
text=sum(1 for i in range(n) if a[i][1]==b[i][1])
aa=[r[2].split(',') for r in a]; bb=[r[2].split(',') for r in b]
audio=sum(1 for i in range(n) for j in range(8) if aa[i][j]==bb[i][j])
print(f"split-vs-legacy text agree {text}/{n}; audio {audio}/{8*n} = {audio/(8*n):.3f}")
PYEOF
echo "== profile legacy attention pos3000 (3 frames)"
MOSHI_CUDA_ATTN=legacy MOSHI_CUDA_PROFILE=1 $CF --shards $W/shards --greedy --kv f32 --bench-at-position 3000 --warmup 0 --bench-frames 3 2>&1 | grep -E "bench:|profile .*total_ms" | tail -15
echo "== profile split attention pos3000 (3 frames)"
MOSHI_CUDA_PROFILE=1 $CF --shards $W/shards --greedy --kv f32 --bench-at-position 3000 --warmup 0 --bench-frames 3 2>&1 | grep -E "bench:|profile .*total_ms" | tail -15
echo "== profile split attention short (3 frames)"
MOSHI_CUDA_PROFILE=1 $CF --shards $W/shards --greedy --kv f32 --warmup 10 --bench-frames 3 2>&1 | grep -E "bench:|profile .*total_ms" | tail -15
echo "== bench Q4_K kv=f32 pos~250"
$CF --shards $W/shards --greedy --kv f32 --warmup 10 --bench-frames 100 2>&1 | grep -E "bench:|resident"
echo "== bench Q4_K kv=f32 pos3000 (full ring)"
$CF --shards $W/shards --greedy --kv f32 --bench-at-position 3000 --warmup 0 --bench-frames 100 2>&1 | grep -E "bench:|resident"
for sp in 8 16 32; do
  echo "== bench Q4_K pos3000 splits=$sp"
  MOSHI_ATTN_SPLITS=$sp $CF --shards $W/shards --greedy --kv f32 --bench-at-position 3000 --warmup 0 --bench-frames 50 2>&1 | grep -E "bench:"
done
echo "== bench Q8 kv=f32 pos3000"
$CF --weights $W/model.q8.gguf --greedy --kv f32 --bench-at-position 3000 --warmup 0 --bench-frames 50 2>&1 | grep -E "bench:|resident"

echo "== Mimi bench host CPU (one process per thread count)"
for th in 2 4 7 8; do
  echo "-- mimi threads=$th"
  timeout 120 env MOSHI_MIMI_THREADS=$th ./target/release/examples/bench $W/mimi.safetensors 60 20 2>&1 | tail -6
  echo "mimi threads=$th exit=${PIPESTATUS[0]}"
done

echo "== moshi-server smoke (q4k + kv f32)"
mkdir -p $W/model && cp -r $W/shards $W/model/shards && cp $W/mimi.safetensors $W/model/mimi.safetensors
MOSHI_BACKEND=cuda MOSHI_WEIGHTS=q4k MOSHI_KV_STORAGE=f32 MOSHI_REQUIRE_REAL=1 \
MOSHI_MODEL_DIR=$W/model MOSHI_PORT=8998 MOSHI_TOKEN=verify-token \
./target/release/moshi-server > /tmp/server.log 2>&1 &
SRV=$!
for i in $(seq 1 60); do curl -sf http://127.0.0.1:8998/readyz && break; sleep 2; done; echo
curl -s http://127.0.0.1:8998/healthz; echo
python3 - <<'PY'
import socket, base64, os, struct, time, json
# minimal WS client: handshake + send 20 PCM frames, read replies
s=socket.create_connection(('127.0.0.1',8998),timeout=10)
key=base64.b64encode(os.urandom(16)).decode()
s.sendall((f"GET /api/chat?token=verify-token HTTP/1.1\r\nHost: x\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Key: {key}\r\nSec-WebSocket-Version: 13\r\n\r\n").encode())
buf=b''
while b'\r\n\r\n' not in buf: buf+=s.recv(4096)
print("handshake:", buf.split(b'\r\n')[0])
rest=buf.split(b'\r\n\r\n',1)[1]
def frame(op,payload):
    mask=os.urandom(4); n=len(payload)
    hdr=bytes([0x80|op])
    if n<126: hdr+=bytes([0x80|n])
    elif n<65536: hdr+=bytes([0x80|126])+struct.pack('>H',n)
    else: hdr+=bytes([0x80|127])+struct.pack('>Q',n)
    masked=bytes(b^mask[i%4] for i,b in enumerate(payload))
    return hdr+mask+masked
pcm=b'\x00\x00'*1920
t0=time.time(); sent=0; got_bin=0; got_text=[]
s.settimeout(0.2)
data=rest
while time.time()-t0<8:
    if sent<40 and time.time()-t0>sent*0.08:
        s.sendall(frame(2,pcm)); sent+=1
    try:
        chunk=s.recv(65536)
        if chunk: data+=chunk
    except socket.timeout: pass
    while len(data)>=2:
        op=data[0]&0x0f; ln=data[1]&0x7f; off=2
        if ln==126:
            if len(data)<4: break
            ln=struct.unpack('>H',data[2:4])[0]; off=4
        elif ln==127:
            if len(data)<10: break
            ln=struct.unpack('>Q',data[2:10])[0]; off=10
        if len(data)<off+ln: break
        payload=data[off:off+ln]; data=data[off+ln:]
        if op==2: got_bin+=1
        elif op==1: got_text.append(payload[:200])
print(f"sent={sent} audio_frames_back={got_bin} text_events={len(got_text)}")
for t in got_text[:5]: print(t)
s.close()
PY
curl -s http://127.0.0.1:8998/metrics; echo
kill $SRV 2>/dev/null; tail -20 /tmp/server.log
echo "== DONE"
