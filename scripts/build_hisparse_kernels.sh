#!/usr/bin/env bash
set -euo pipefail

# Build HCU gfx936 shared libraries for HiSparse V4 Arena & spec_fuse.
# Usage: bash scripts/build_hisparse_kernels.sh [gfx936]

ARCH="${1:-gfx936}"
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PKG_DIR="${ROOT_DIR}/hcu_sglang"

echo "[build] Building libarena41_0.so for ${ARCH}..."
hipcc -O3 -shared -fPIC --offload-arch="${ARCH}" -DMODE=0 \
  "${PKG_DIR}/arena41.hip" -o "${PKG_DIR}/libarena41_0.so"

echo "[build] Building libspec_fuse.so for ${ARCH}..."
hipcc -O3 -shared -fPIC --offload-arch="${ARCH}" \
  "${PKG_DIR}/spec_fuse.hip" -o "${PKG_DIR}/libspec_fuse.so"

ls -lh "${PKG_DIR}/libarena41_0.so" "${PKG_DIR}/libspec_fuse.so"
echo "[build] Done."
