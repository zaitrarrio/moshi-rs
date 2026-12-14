#!/usr/bin/env python3
"""Independent NumPy float64 reference for the parity stages, and
comparison against the Rust f32 stage vectors.

Independence: this script re-implements Q8_0 dequantization, RMSNorm
(eps 1e-8), RoPE (interleaved, theta 10000), attention, SiLU-gated
FFN, embed-sum and the depformer slice walk from the architecture
spec / docs/PARITY.md — it shares no code with the Rust. Stage
definitions (tokens, layer-0 inputs) match
crates/moshi-cli/src/main.rs `parity_stages`.

Memory: matrices are dequantized in row chunks (<=1024 rows) so peak
use stays ~100 MB even for the 22528x4096 linear_in.

Usage:
  python3 scripts/parity_numpy.py --pack ~/workspace/moshi-v03/cache-t2 \
      --rust ~/workspace/moshi-v03/cache-t2/rust-stages.json
"""
import argparse
import json
import os

import numpy as np

EPS = 1e-8
THETA = 10000.0


class Pack:
    def __init__(self, cache):
        self.cache = cache
        self.entries = {e["name"]: e for e in json.load(open(os.path.join(cache, "pack.json")))["tensors"]}

    def raw(self, name):
        e = self.entries[name]
        return e, np.memmap(os.path.join(self.cache, e["file"]), dtype=np.uint8, mode="r")

    def vector(self, name):
        e, raw = self.raw(name)
        assert e["ty"] == "F32"
        return np.frombuffer(bytes(raw), dtype="<f4").astype(np.float64)

    def embed_row(self, name, token):
        e, raw = self.raw(name)
        dim = e["shape"][1]
        row = token - e["first_row"]
        assert row >= 0
        if e["ty"] == "Q8_0":
            rb = (dim // 32) * 34
            return dequant_q8(np.asarray(raw[row * rb:(row + 1) * rb]), 1, dim)[0]
        raise ValueError(e["ty"])

    def matvec(self, name, x):
        e, raw = self.raw(name)
        rows, cols = e["shape"]
        assert x.shape == (cols,)
        if e["ty"] != "Q8_0":
            raise ValueError(e["ty"])
        out = np.empty(rows, dtype=np.float64)
        chunk = 512
        rb = (cols // 32) * 34
        for r0 in range(0, rows, chunk):
            r1 = min(rows, r0 + chunk)
            w = dequant_q8(np.asarray(raw[r0 * rb:r1 * rb]), r1 - r0, cols)
            out[r0:r1] = w @ x
        return out


def dequant_q8(raw, rows, cols):
    """Q8_0: per 32 weights, f16 scale + 32 i8 codes."""
    blocks = raw.reshape(rows, cols // 32, 34)
    scales = blocks[:, :, :2].copy().view("<f2").reshape(rows, cols // 32).astype(np.float64)
    codes = blocks[:, :, 2:].view(np.int8).astype(np.float64)
    return (codes * scales[:, :, None]).reshape(rows, cols)


def rms_norm(x, alpha):
    return x / np.sqrt(np.mean(x * x) + EPS) * alpha


def silu(x):
    return x / (1.0 + np.exp(-x))


def rope(x, pos, num_heads):
    head_dim = len(x) // num_heads
    out = x.copy().reshape(num_heads, head_dim // 2, 2)
    freqs = THETA ** (-2.0 * np.arange(head_dim // 2) / head_dim)
    ang = pos * freqs
    cos, sin = np.cos(ang), np.sin(ang)
    r, i = out[:, :, 0].copy(), out[:, :, 1].copy()
    out[:, :, 0] = r * cos - i * sin
    out[:, :, 1] = r * sin + i * cos
    return out.reshape(-1)


def block(pack, prefix, x, kv, num_heads, pos, use_rope):
    d = len(x)
    h = rms_norm(x, pack.vector(f"{prefix}.norm1.alpha"))
    qkv = pack.matvec(f"{prefix}.self_attn.in_proj_weight", h)
    q, k, v = qkv[:d].copy(), qkv[d:2 * d].copy(), qkv[2 * d:].copy()
    if use_rope:
        q = rope(q, pos, num_heads)
        k = rope(k, pos, num_heads)
    kv.append((k, v))
    head_dim = d // num_heads
    attn = np.zeros(d)
    for head in range(num_heads):
        sl = slice(head * head_dim, (head + 1) * head_dim)
        scores = np.array([q[sl] @ kk[sl] for kk, _ in kv]) / np.sqrt(head_dim)
        scores -= scores.max()
        w = np.exp(scores)
        w /= w.sum()
        for wi, (_, vv) in zip(w, kv):
            attn[sl] += wi * vv[sl]
    x = x + pack.matvec(f"{prefix}.self_attn.out_proj.weight", attn)
    h = rms_norm(x, pack.vector(f"{prefix}.norm2.alpha"))
    gate_up = pack.matvec(f"{prefix}.gating.linear_in.weight", h)
    hidden = len(gate_up) // 2
    gated = silu(gate_up[:hidden]) * gate_up[hidden:]
    return x + pack.matvec(f"{prefix}.gating.linear_out.weight", gated)


def depformer_slice(pack, slice_idx, hidden, prev_token, depth_kv):
    prefix = f"depformer.{slice_idx}"
    h = pack.matvec(f"{prefix}.linear_in.weight", hidden)
    h = h + pack.embed_row(f"{prefix}.emb.weight", prev_token)
    for layer in range(6):
        # KV carried slice-to-slice: depth_kv[layer] is the shared list.
        h = block(pack, f"{prefix}.transformer.layers.{layer}", h,
                  depth_kv[layer], 16, slice_idx, use_rope=False)
    return pack.matvec(f"{prefix}.linear_out.weight", h)


def reference(pack):
    # (a) 17-stream embed-sum
    embed = pack.embed_row("text_emb.weight", 32000)
    for i in range(16):
        embed = embed + pack.embed_row(f"emb.{i}.weight", (100 + 137 * i) % 2048)
    # (b) temporal layer 0, 3 positions (RoPE + attention exercised)
    kv = []
    out = None
    for t in range(3):
        perturb = 0.001 * ((np.arange(4096) * 7 + t * 13) % 17 - 8) / 8.0
        x = embed * (1.0 + 0.05 * t) + perturb
        out = block(pack, "transformer.layers.0", x, kv, 32, t, use_rope=True)
    hidden = rms_norm(out, pack.vector("out_norm.alpha"))
    # (c) depformer slices 0-1 on synthetic (out-normed layer-0) hidden
    depth_kv = [[] for _ in range(6)]
    depth0 = depformer_slice(pack, 0, hidden, 1234, depth_kv)
    depth1 = depformer_slice(pack, 1, hidden, 777, depth_kv)
    return {"embed": embed, "layer0_out": out, "hidden": hidden,
            "depth0_logits": depth0, "depth1_logits": depth1}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pack", default=os.path.expanduser("~/workspace/moshi-v03/cache-t2"))
    ap.add_argument("--rust", default=None, help="rust-stages.json from moshi-cli parity --pack --out")
    args = ap.parse_args()
    ref = reference(Pack(args.pack))
    for name, v in ref.items():
        print(f"{name:15s} norm={np.linalg.norm(v):.6f} argmax={int(np.argmax(v))} first4={v[:4]}")
    if args.rust:
        rust = json.load(open(args.rust))
        print("\nRust f32 vs NumPy f64:")
        for name, v in ref.items():
            r = np.array(rust[name], dtype=np.float64)
            diff = np.abs(r - v)
            scale = np.max(np.abs(v))
            print(f"{name:15s} max_abs={diff.max():.3e} rms_diff={np.sqrt(np.mean(diff**2)):.3e} "
                  f"max_rel_to_scale={diff.max() / scale:.3e} "
                  f"argmax_match={int(np.argmax(r)) == int(np.argmax(v))}")


if __name__ == "__main__":
    main()
