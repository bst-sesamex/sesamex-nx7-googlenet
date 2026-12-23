#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$HERE"
mkdir -p ignore
EXPORT_ID="reexport_$(date -u +%Y%m%dT%H%M%SZ)"
python3 export_onnx.py \
  --weights assets/pt/googlenet-1378be20.pth \
  --output "ignore/${EXPORT_ID}.onnx" \
  --report "ignore/${EXPORT_ID}_validation.json" \
  --batch-size 1 --height 224 --width 224 --opset 17 --seed 0
