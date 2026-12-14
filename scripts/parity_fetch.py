#!/usr/bin/env python3
"""Range-fetch the parity pack: real tensors from kyutai/moshika-candle-q8
model.q8.gguf, WITHOUT downloading the 8.17 GB file.

Fetches only:
  * the 1 MiB header (parsed here, independently of the Rust loader),
  * embedding rows for the parity stage tokens (17 temporal rows +
    depformer slice 0/1 conditioning rows),
  * all of temporal layer 0 (6 tensors, ~218 MB),
  * out_norm.alpha,
  * depformer slices 0 and 1 in full except their embedding tables
    (~89 MB each).

Total ~400 MB. Every request is an HTTP Range request; a non-206
response aborts. Files land in the cache dir (default
~/workspace/moshi-v03/cache-t2, OUTSIDE the repo) with a pack.json
manifest (name, logical shape, type, first_row, byte range, sha256).
Existing files of the right size are reused. Weights are never
committed.

Usage: python3 scripts/parity_fetch.py [--cache DIR] [--dry-run]
"""
import argparse
import hashlib
import json
import os
import struct
import sys
import urllib.request

URL = "https://huggingface.co/kyutai/moshika-candle-q8/resolve/main/model.q8.gguf"
HEADER_BYTES = 1 << 20
TYPE_NAMES = {0: "F32", 1: "F16", 8: "Q8_0", 12: "Q4_K", 30: "BF16"}


def type_byte_len(ty, numel):
    if ty == "F32":
        return numel * 4
    if ty in ("F16", "BF16"):
        return numel * 2
    if ty == "Q8_0":
        return (numel // 32) * 34
    if ty == "Q4_K":
        return (numel // 256) * 144
    raise ValueError(ty)


def range_fetch(start, end, dest=None):
    """Fetch bytes [start, end) via one Range request. Returns bytes
    if dest is None, else streams to dest (via .part) and returns
    (size, sha256)."""
    req = urllib.request.Request(URL, headers={"Range": f"bytes={start}-{end - 1}"})
    with urllib.request.urlopen(req) as resp:
        if resp.status != 206:
            raise SystemExit(f"range request {start}-{end}: HTTP {resp.status}, want 206")
        if dest is None:
            data = resp.read()
            if len(data) != end - start:
                raise SystemExit(f"short read {len(data)} != {end - start}")
            return data
        h = hashlib.sha256()
        n = 0
        with open(dest + ".part", "wb") as f:
            while True:
                chunk = resp.read(1 << 20)
                if not chunk:
                    break
                f.write(chunk)
                h.update(chunk)
                n += len(chunk)
        if n != end - start:
            os.unlink(dest + ".part")
            raise SystemExit(f"short read {n} != {end - start} for {dest}")
        os.rename(dest + ".part", dest)
        return n, h.hexdigest()


def parse_header(data):
    """Minimal independent GGUF v2/v3 header parse -> (data_offset, tensors).
    tensors: name -> (dims_gguf_order, ty_name, offset)."""
    pos = 0

    def take(fmt):
        nonlocal pos
        size = struct.calcsize(fmt)
        vals = struct.unpack_from(fmt, data, pos)
        pos += size
        return vals

    magic, version, n_tensors, n_kv = take("<4sIQQ")
    assert magic == b"GGUF", magic
    assert version in (2, 3), version

    def read_string():
        nonlocal pos
        (n,) = take("<Q")
        s = data[pos:pos + n].decode()
        pos += n
        return s

    def read_value(ty):
        nonlocal pos
        sizes = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
        if ty == 8:
            return read_string()
        if ty == 9:
            (elem,) = take("<I")
            (count,) = take("<Q")
            return [read_value(elem) for _ in range(count)]
        fmt = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i",
               6: "<f", 7: "<B", 10: "<Q", 11: "<q", 12: "<d"}[ty]
        assert struct.calcsize(fmt) == sizes[ty]
        return take(fmt)[0]

    alignment = 32
    for _ in range(n_kv):
        key = read_string()
        (ty,) = take("<I")
        val = read_value(ty)
        if key == "general.alignment":
            alignment = val
    tensors = {}
    for _ in range(n_tensors):
        name = read_string()
        (ndims,) = take("<I")
        dims = [take("<Q")[0] for _ in range(ndims)]
        (ty_code,) = take("<I")
        (offset,) = take("<Q")
        tensors[name] = (dims, TYPE_NAMES[ty_code], offset)
    data_offset = (pos + alignment - 1) // alignment * alignment
    return data_offset, tensors


def logical_shape(dims):
    shape = list(reversed(dims))
    while len(shape) > 1 and shape[0] == 1:  # [d,1,1] norm padding
        shape.pop(0)
    return shape


def wanted():
    """(name, first_row or None for full tensor). Stage tokens must
    match crates/moshi-cli parity_stages + scripts/parity_numpy.py."""
    items = [("text_emb.weight", 32000)]
    for i in range(16):
        items.append((f"emb.{i}.weight", (100 + 137 * i) % 2048))
    for suffix in ("norm1.alpha", "self_attn.in_proj_weight",
                   "self_attn.out_proj.weight", "norm2.alpha",
                   "gating.linear_in.weight", "gating.linear_out.weight"):
        items.append((f"transformer.layers.0.{suffix}", None))
    items.append(("out_norm.alpha", None))
    items.append(("depformer.0.emb.weight", 1234))
    items.append(("depformer.1.emb.weight", 777))
    for s in (0, 1):
        items.append((f"depformer.{s}.linear_in.weight", None))
        items.append((f"depformer.{s}.linear_out.weight", None))
        for layer in range(6):
            for suffix in ("norm1.alpha", "self_attn.in_proj_weight",
                           "self_attn.out_proj.weight", "norm2.alpha",
                           "gating.linear_in.weight", "gating.linear_out.weight"):
                items.append((f"depformer.{s}.transformer.layers.{layer}.{suffix}", None))
    return items


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default=os.path.expanduser("~/workspace/moshi-v03/cache-t2"))
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    os.makedirs(args.cache, exist_ok=True)

    header_path = os.path.join(args.cache, "header.bin")
    if os.path.exists(header_path) and os.path.getsize(header_path) == HEADER_BYTES:
        header = open(header_path, "rb").read()
    else:
        header = range_fetch(0, HEADER_BYTES)
        open(header_path, "wb").write(header)
    data_offset, tensors = parse_header(header)
    print(f"header: {len(tensors)} tensors, data_offset={data_offset}")

    entries = []
    total = 0
    for name, first_row in wanted():
        dims, ty, offset = tensors[name]
        shape = logical_shape(dims)
        numel = 1
        for d in shape:
            numel *= d
        if first_row is None:
            start = data_offset + offset
            nbytes = type_byte_len(ty, numel)
            row = 0
        else:
            cols = shape[1]
            row_bytes = type_byte_len(ty, cols)
            start = data_offset + offset + first_row * row_bytes
            nbytes = row_bytes
            row = first_row
        fname = name.replace(".", "_") + (f".row{row}" if first_row is not None else "") + ".bin"
        dest = os.path.join(args.cache, fname)
        total += nbytes
        entry = {"name": name, "shape": shape, "ty": ty, "first_row": row,
                 "file": fname, "range": [start, start + nbytes], "bytes": nbytes}
        if args.dry_run:
            print(f"  {name} row={first_row} bytes={nbytes} range={start}-{start + nbytes}")
        elif os.path.exists(dest) and os.path.getsize(dest) == nbytes:
            entry["sha256"] = hashlib.sha256(open(dest, "rb").read()).hexdigest()
            print(f"  cached {name} ({nbytes} B)")
        else:
            n, sha = range_fetch(start, start + nbytes, dest)
            entry["sha256"] = sha
            print(f"  fetched {name} ({n} B)")
        entries.append(entry)
    print(f"total pack bytes: {total} ({total / 1e6:.1f} MB)")
    if not args.dry_run:
        pack = {"source_url": URL, "data_offset": data_offset, "tensors": entries}
        with open(os.path.join(args.cache, "pack.json"), "w") as f:
            json.dump(pack, f, indent=1)
        print(f"wrote {args.cache}/pack.json ({len(entries)} tensors)")


if __name__ == "__main__":
    main()
