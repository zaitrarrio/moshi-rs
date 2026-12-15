#!/usr/bin/env python3
"""Run moshi-server on a RunPod GPU pod.

    deploy/runpod/launch.py up [--hours H] [--rev SHA] [--gpu ID ...] [--dry-run]
    deploy/runpod/launch.py status [POD]
    deploy/runpod/launch.py down [POD]

`up` creates one on-demand pod (secure cloud, any data centre; GPU types
tried in order until one has stock) from the stock CUDA devel image. The
pod builds moshi-server at the given commit (default: this checkout's
HEAD, which must be pushed), downloads the Q4_K shards, Mimi and the
tokenizer (each SHA-256-checked), and serves on port 8998. It terminates
itself at the deadline (`--hours`, default 2), through the pod-scoped
RUNPOD_API_KEY RunPod injects.

A fresh random AUTH_TOKEN is made per pod and kept only in the pod's env
and in deploy/runpod/pod.json (git-ignored), with the test-page link
(token in the URL fragment). Nothing printed here contains it.

Env: RUNPOD_API_KEY (or a proxy that injects it).
"""
import argparse, base64, json, os, secrets, subprocess, sys, time, urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
POD_JSON = os.path.join(HERE, "pod.json")
GQL = "https://api.runpod.io/graphql"
IMAGE = "nvidia/cuda:12.8.1-devel-ubuntu24.04"
# L4 is the GPU the server was verified on (README, docs/CUDA-FORWARD.md);
# the others are the same 24-48 GB class with sm_86 / sm_89.
GPUS = ["NVIDIA L4", "NVIDIA GeForce RTX 4090", "NVIDIA A40", "NVIDIA RTX A5000"]
WEIGHTS = "https://moshi-rs-app.maximalize.workers.dev/weights"
SERVER_ENV = {
    "MOSHI_PORT": "8998",
    "MOSHI_MODEL_DIR": "/models",
    "MOSHI_BACKEND": "cuda",
    "MOSHI_WEIGHTS": "q4k",
    "MOSHI_KV_STORAGE": "f32",
    "MOSHI_PIPELINE": "1",
    "MOSHI_CUDA_GRAPHS": "1",
    "MOSHI_REQUIRE_REAL": "1",
    "MOSHI_MAX_SESSION_SECS": "1800",
    "MOSHI_SHARD_BASE_URL": f"{WEIGHTS}/moshi/",
    "MIMI_URL": f"{WEIGHTS}/mimi.safetensors",
    "MIMI_SHA256": "09b782f0629851a271227fb9d36db65c041790365f11bbe5d3d59369cf863f50",
    "TOKENIZER_URL": f"{WEIGHTS}/tokenizer.model",
    "TOKENIZER_SHA256": "78d4336533ddc26f9acf7250d7fb83492152196c6ea4212c841df76933f18d2d",
}


def gql(q, timeout=90):
    hdr = {"Content-Type": "application/json", "User-Agent": "moshi-rs-launch/1"}
    if os.environ.get("RUNPOD_API_KEY"):
        hdr["Authorization"] = f"Bearer {os.environ['RUNPOD_API_KEY']}"
    r = urllib.request.Request(GQL, data=json.dumps({"query": q}).encode(), headers=hdr)
    d = json.load(urllib.request.urlopen(r, timeout=timeout))
    if d.get("errors"):
        raise RuntimeError(json.dumps(d["errors"])[:300])
    return d["data"]


def head_rev():
    rev = subprocess.check_output(["git", "-C", HERE, "rev-parse", "HEAD"], text=True).strip()
    # A remote-tracking branch containing it, or (shallow / single-branch
    # clones track few refs) a branch tip on origin equal to it.
    pushed = subprocess.run(["git", "-C", HERE, "branch", "-r", "--contains", rev], capture_output=True, text=True).stdout.strip()
    if not pushed:
        tips = subprocess.run(["git", "-C", HERE, "ls-remote", "--heads", "origin"], capture_output=True, text=True).stdout
        pushed = any(line.split()[0] == rev for line in tips.splitlines() if line.strip())
    if not pushed:
        print(f"warning: could not find {rev[:12]} on origin; the pod can build only pushed commits", file=sys.stderr)
    return rev


def pod_from_args(a):
    if a.pod:
        return a.pod
    if os.path.exists(POD_JSON):
        return json.load(open(POD_JSON))["pod"]
    raise SystemExit("no POD given and no deploy/runpod/pod.json")


def up(a):
    s = json.dumps
    rev = a.rev or head_rev()
    token = secrets.token_urlsafe(24)
    deadline = int(time.time() + a.hours * 3600)
    boot = open(os.path.join(HERE, "boot.sh"), "rb").read()
    page = open(os.path.join(HERE, "page.html"), "rb").read()
    env = dict(SERVER_ENV, AUTH_TOKEN=token, MOSHI_REV=rev, MOSHI_DEADLINE=str(deadline),
               MOSHI_MIMI_THREADS=str(a.mimi_threads))
    env_list = ", ".join(f"{{key: {s(k)}, value: {s(v)}}}" for k, v in env.items())
    start = (f"bash -c 'echo {base64.b64encode(page).decode()} | base64 -d > /page.html; "
             f"echo {base64.b64encode(boot).decode()} | base64 -d > /boot.sh && exec bash /boot.sh'")
    if a.dry_run:
        print(json.dumps({"rev": rev, "gpus": a.gpu or GPUS, "hours": a.hours, "image": IMAGE,
                          "env": sorted(k for k in env if k != "AUTH_TOKEN"), "start_bytes": len(start)}, indent=1))
        return
    for gpu in a.gpu or GPUS:
        q = f'''mutation {{ podFindAndDeployOnDemand(input: {{
    cloudType: SECURE, gpuCount: 1, gpuTypeId: {s(gpu)}, name: {s("moshi-rs-" + rev[:7])}, imageName: {s(IMAGE)},
    dockerArgs: {s(start)}, containerDiskInGb: 40, volumeInGb: 0, ports: "8998/http,8999/http",
    minMemoryInGb: 32, minVcpuCount: {a.min_vcpu}, env: [{env_list}] }}) {{ id costPerHr machine {{ gpuDisplayName location }} }} }}'''
        try:
            p = gql(q)["podFindAndDeployOnDemand"]
        except RuntimeError as e:
            print(f"{gpu}: {e}", file=sys.stderr)
            continue
        if p and p.get("id"):
            pid = p["id"]
            out = {"pod": pid, "gpu": (p.get("machine") or {}).get("gpuDisplayName") or gpu,
                   "location": (p.get("machine") or {}).get("location"), "cost_per_hr": p.get("costPerHr"),
                   "rev": rev, "deadline": deadline, "server": f"https://{pid}-8998.proxy.runpod.net",
                   "status": f"https://{pid}-8999.proxy.runpod.net/status.txt",
                   "token": token, "page": f"https://{pid}-8999.proxy.runpod.net/#token={token}"}
            with open(POD_JSON, "w") as f:
                json.dump(out, f, indent=1)
            os.chmod(POD_JSON, 0o600)
            print("CREATED", json.dumps({k: v for k, v in out.items() if k not in ("token", "page")}))
            print(f"test page link (with token) is in {os.path.relpath(POD_JSON)}; first boot builds and downloads for ~5-10 min")
            return
        print(f"{gpu}: no stock", file=sys.stderr)
    raise SystemExit("no stock for any of the GPUs")


def status(a):
    pid = pod_from_args(a)
    p = gql(f'{{ pod(input: {{podId: {json.dumps(pid)}}}) {{ id name desiredStatus costPerHr runtime {{ uptimeInSeconds }} machine {{ gpuDisplayName }} }} }}')["pod"]
    print(json.dumps(p))
    for path in ("healthz", "readyz"):
        try:
            r = urllib.request.urlopen(f"https://{pid}-8998.proxy.runpod.net/{path}", timeout=20)
            print(path, r.status, r.read().decode().strip())
        except Exception as e:
            print(path, "not answering:", getattr(e, "code", e))


def down(a):
    pid = pod_from_args(a)
    gql(f"mutation {{ podTerminate(input: {{podId: {json.dumps(pid)}}}) }}")
    print("terminated", pid)
    if os.path.exists(POD_JSON) and json.load(open(POD_JSON)).get("pod") == pid:
        os.remove(POD_JSON)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    u = sub.add_parser("up")
    u.add_argument("--hours", type=float, default=2.0, help="wall-clock limit; the pod terminates itself (max 12)")
    u.add_argument("--rev", help="moshi-rs commit to build (default: HEAD of this checkout)")
    u.add_argument("--gpu", action="append", help="RunPod GPU type id, repeatable, tried in order")
    u.add_argument("--min-vcpu", type=int, default=8, help="Mimi runs on the CPU; realtime was measured with 8 vCPU")
    u.add_argument("--mimi-threads", type=int, default=7)
    u.add_argument("--dry-run", action="store_true")
    for name in ("status", "down"):
        p = sub.add_parser(name)
        p.add_argument("pod", nargs="?")
    a = ap.parse_args()
    if a.cmd == "up" and not 0 < a.hours <= 12:
        raise SystemExit("--hours must be in (0, 12]")
    {"up": up, "status": status, "down": down}[a.cmd](a)


if __name__ == "__main__":
    main()
