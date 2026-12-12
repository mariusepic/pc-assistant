#!/bin/sh
# Build the Mojo native module: pc_assistant/_pca_native.so
# MOJO defaults to the mojo-baro toolchain (Mojo 1.2).
set -e
cd "$(dirname "$0")"
MOJO="${MOJO:-$HOME/mojo-baro/.venv/bin/mojo}"
"$MOJO" build pca_native.mojo --emit shared-lib -O3 -o ../pc_assistant/_pca_native.so
echo "built pc_assistant/_pca_native.so"
