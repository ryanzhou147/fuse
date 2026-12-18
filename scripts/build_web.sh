#!/usr/bin/env bash
# Build the in-browser demo into site/play: the game as WebAssembly (fuse_web) and the model as one
# ONNX graph with its sprite atlases (tools/export_web.py). Then deploy site/ (Vercel).
#
#   scripts/build_web.sh [ckpt]   # default: runs/fuse/wm.pt
set -euo pipefail
cd "$(dirname "$0")/.."
CKPT=${1:-runs/fuse/wm.pt}
(cd fuse_web && cargo build -q --release --target wasm32-unknown-unknown)
cp fuse_web/target/wasm32-unknown-unknown/release/fuse_web.wasm site/play/
CUDA_VISIBLE_DEVICES= uv run python tools/export_web.py "$CKPT" site/play  # CPU only
