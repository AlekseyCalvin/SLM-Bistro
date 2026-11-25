#!/usr/bin/env bash
# Replay the FATuring overlays from the immutable base, then build for the
# Python, Torch and CUDA toolkit already installed in this build environment.
set -euo pipefail
overlay="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
python_bin="${PYTHON:-python3}"
upstream_commit=9ef98fcb506bb1e2fe3cece50935e2935bf6b124
fork_commit=7a7876faaf489b00d251d32b86db9162e33d2589
cutlass_commit=df18f5e4f5de76bed8be1de8e4c245f2f5ec3020
scratch="$(mktemp -d)"
trap 'rm -rf -- "$scratch"' EXIT

if [[ ${1:-} == --prepare-only ]]; then
    [[ $# == 2 ]] || { echo "Usage: $0 --prepare-only new-source-directory" >&2; exit 2; }
    source_dir="$2"
    [[ ! -e "$source_dir" ]] || { echo "Source directory already exists" >&2; exit 2; }
    prepare_only=1
else
    [[ ${1:-} == --wheel-dir && $# == 2 ]] || { echo "Usage: $0 --wheel-dir output-directory" >&2; exit 2; }
    mkdir -p -- "$2"
    wheel_dir="$(cd -- "$2" && pwd)"
    source_dir="$scratch/source"
    prepare_only=0
fi

git -c core.autocrlf=false clone --quiet "${FATURING_UPSTREAM:-https://github.com/ssiu/flash-attention-turing}" "$source_dir"
git -C "$source_dir" -c core.autocrlf=false checkout --quiet --detach "$upstream_commit"
git -c core.autocrlf=false clone --quiet "${FATURING_FORK:-https://github.com/AlekseyCalvin/FATuring_v2_bistro}" "$scratch/bundle"
git -C "$scratch/bundle" -c core.autocrlf=false checkout --quiet --detach "$fork_commit"
bundle="$scratch/bundle"
cd -- "$source_dir"

git apply --check "$overlay/ssiu_to_v1.patch"
git apply "$overlay/ssiu_to_v1.patch"
"$python_bin" "$overlay/replay_v2.py" "$bundle/V2.0"
"$python_bin" "$bundle/V2.2/apply_v22_overlay.py"
# V23.2's full payload supersedes both the V23 and V23.1 patch variants.
"$python_bin" "$bundle/V2.3.2_d96n128/apply_v23_overlay.py"
"$python_bin" - <<'PY'
from pathlib import Path
for name in ("setup.py", "csrc/flash_attn/flash_api.cpp"):
    path = Path(name)
    path.write_bytes(path.read_bytes().replace(b"\r\n", b"\n"))
PY
git apply --check "$overlay/V23.2_to_V24_d256.patch"
git apply "$overlay/V23.2_to_V24_d256.patch"
"$python_bin" - "${FA_TURING_VERSION:-2.4.0}" <<'PY'
import sys
from pathlib import Path

path = Path("setup.py")
version = sys.argv[1]
source = path.read_text()
name = '\n    name="flash_attn_turing",'
if source.count(name) != 1:
    raise ValueError("Unexpected FATuring setup.py")
source = source.replace('"-std=c++17"', '"-std=c++20"')
source = source.replace(name, f'{name}\n    version={version!r},\n    py_modules=["flash_attention_interface"],')
compile(source, str(path), "exec")
path.write_text(source)
PY
echo "Prepared $upstream_commit + $fork_commit + V2.4_d256"

if (( prepare_only )); then
    exit 0
fi
[[ "$(uname -s)" == Linux ]] || { echo "Wheel build requires Linux" >&2; exit 2; }
git submodule update --init csrc/cutlass
[[ "$(git -C csrc/cutlass rev-parse HEAD)" == "$cutlass_commit" ]]
export TORCH_CUDA_ARCH_LIST=7.5 MAX_JOBS="${MAX_JOBS:-2}"
export FLASH_TURING_NATIVE_D32=1 FLASH_TURING_SEPV=1 FLASH_TURING_FASTSM=1
export FLASH_TURING_SMALLM=2 FLASH_TURING_CAUSAL_REVERSE=1 FLASH_TURING_D96_M64_N128=1
"$python_bin" -m pip wheel --no-deps --no-build-isolation --wheel-dir "$wheel_dir" .
