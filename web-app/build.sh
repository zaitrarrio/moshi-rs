#!/bin/sh
# Build the moshi-rs conversation app into web-app/dist/ (gitignored).
# WASM is built with simd128: measured ~2x faster Mimi codec in Node
# (enc ~63ms + dec ~105ms/frame on the build VM vs ~137+205 without),
# identical tokens. Safari 16.4+ / Chrome / Firefox support wasm SIMD.
set -eu
cd "$(dirname "$0")"
export PATH="$HOME/.cargo/bin:$PATH"
export RUSTFLAGS="-C target-feature=+simd128"
wasm-pack build ../crates/moshi-wasm --target web --out-dir ../../web-app/pkg -- --features mimi
rm -rf dist
mkdir -p dist/pkg
cp index.html app.js worker.js worklet.js weights.js moshi-shards.json _headers dist/
cp pkg/moshi_wasm.js pkg/moshi_wasm_bg.wasm dist/pkg/
echo "dist assembled:"
find dist -type f -exec ls -la {} \;
