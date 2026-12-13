#!/bin/sh
# Build the moshi-rs web test page into web/dist/ (gitignored).
# Run from anywhere; paths resolve relative to this script.
set -eu
cd "$(dirname "$0")"
export PATH="$HOME/.cargo/bin:$PATH"

python3 extract-kernel.py
wasm-pack build ../crates/moshi-wasm --target web --out-dir ../../web/pkg

rm -rf dist
mkdir -p dist/pkg
cp index.html test.js test-worklet.js kernels.js _headers dist/
cp pkg/moshi_wasm.js pkg/moshi_wasm_bg.wasm dist/pkg/
echo "dist assembled:"
find dist -type f -exec ls -la {} \;
