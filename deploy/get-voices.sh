#!/bin/sh
# Download the Piper voices into ./voices
set -e
cd "$(dirname "$0")/.." && mkdir -p voices
base=https://huggingface.co/rhasspy/piper-voices/resolve/main
for v in en/en_US/lessac/medium/en_US-lessac-medium ro/ro_RO/mihai/medium/ro_RO-mihai-medium; do
  n=$(basename "$v")
  [ -f "voices/$n.onnx" ] || curl -fL -o "voices/$n.onnx" "$base/$v.onnx"
  [ -f "voices/$n.onnx.json" ] || curl -fL -o "voices/$n.onnx.json" "$base/$v.onnx.json"
done
