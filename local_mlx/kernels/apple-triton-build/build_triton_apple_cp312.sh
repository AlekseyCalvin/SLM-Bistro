#!/usr/bin/env bash
# Isolated cp312 build plan for `triton` + `triton-ext-agpu-squashed` (AppleGPU).
# Strictly targets a scratch venv ($BUILD_VENV); never touches `local_mlx/.venv`.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
TRITON_EXT_DIR="${TRITON_EXT_DIR:-$REPO_ROOT/triton-ext-agpu-squashed}"
TRITON_COMMIT="$(cat "$TRITON_EXT_DIR/ci/triton-hash.txt")"
BUILD_ROOT="${BUILD_ROOT:-/tmp/triton-apple-cp312-build}"
BUILD_VENV="${BUILD_VENV:-/tmp/triton-apple-cp312-venv}"
TORCH_CMAKE_DIR="${TORCH_CMAKE_DIR:-$("$REPO_ROOT/local_mlx/.venv/bin/python" -c 'import torch; print(torch.utils.cmake_prefix_path)')}"

echo "Triton commit: $TRITON_COMMIT"
echo "Torch cmake prefix: $TORCH_CMAKE_DIR"
echo "Build root: $BUILD_ROOT"
echo "Build venv: $BUILD_VENV"

if [[ "${DRY_RUN:-0}" == "1" ]]; then
  echo "DRY_RUN=1: validated paths; exiting cleanly."
  exit 0
fi

python3.12 -m venv "$BUILD_VENV"
source "$BUILD_VENV/bin/activate"
python -m pip install --upgrade pip wheel setuptools scikit-build-core cmake ninja pybind11 requests

# 1) Fetch matching asserts LLVM pinned in Triton's cmake/llvm-info.json (`TRITON_EXT_ENABLED=1` requires ABI breaking checks=1)
mkdir -p "$BUILD_ROOT"
python "$TRITON_EXT_DIR/ci/download_llvm.py"
LLVM_DIR="$(find "$BUILD_ROOT" "$PWD" -maxdepth 2 -type d -name 'llvm-*' | head -n 1)"

# 2) Clone & build Triton at exact pinned commit with extension headers exported
if [[ ! -d "$BUILD_ROOT/triton" ]]; then
  git clone https://github.com/triton-lang/triton.git "$BUILD_ROOT/triton"
fi
git -C "$BUILD_ROOT/triton" fetch --all
git -C "$BUILD_ROOT/triton" checkout "$TRITON_COMMIT"

export TRITON_EXT_ENABLED=1
export LLVM_INCLUDE_DIRS="$LLVM_DIR/include"
export LLVM_LIBRARY_DIR="$LLVM_DIR/lib"
export LLVM_SYSPATH="$LLVM_DIR"

python -m pip wheel "$BUILD_ROOT/triton" --no-build-isolation --no-deps -w "$BUILD_ROOT/dist"
python -m pip install "$BUILD_ROOT/dist"/triton-*.whl

# 3) Build AppleGPU backend wheel (`libapplegpu_backend.dylib`, `metal_torch`, `metal_native`) against .venv's torch ABI
export LLVM_INSTALL_DIR="$LLVM_DIR"
export CMAKE_ARGS="-DTorch_DIR=$TORCH_CMAKE_DIR/Torch"
python -m pip wheel "$TRITON_EXT_DIR/backend/AppleGPU" --no-build-isolation --no-deps -w "$BUILD_ROOT/dist"
echo "Built cp312 wheels in $BUILD_ROOT/dist"
