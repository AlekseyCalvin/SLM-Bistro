"""What a rented machine needs beyond its image, and the shell step that installs only that.

A Colab or cloud image ships a maintained Python with CUDA torch and most libraries the app uses (Colab in 2026-11:
Python 3.13, torch 2.11, transformers 5.13, peft 0.19, accelerate 1.14, safetensors 0.8). The machine keeps its own
torch and every library that is new enough. Only a package that is missing, or older than the floor the app's code
needs, is installed, from wheels; torch, torchvision, torchaudio and numpy are held at the image's versions, so pip
never swaps the CUDA stack.
"""
from __future__ import annotations

import json

# Package name: the lowest version the app's code needs (None: any). Raise a floor only for a feature the code uses.
FLOORS = {
    "transformers": "5.22",        # the cache-layer API engine/torch_cache and engine/torch_paged are written for
    "accelerate": "1.0",
    "safetensors": "0.5",
    "huggingface_hub": "1.0",
    "peft": "0.17",
    "datasets": "3.0",
    "optimum-quanto": None,
    "pytorch-optimizer": None,
    "sentencepiece": None,
    "einops": None,
    "psutil": None,
    "pyyaml": None,
}
TRAINING = {"trl": "1.0"}         # TRL 1.x compute_loss behaviour (see AGENTS.md, ALSO)

CORE = ("torch", "torchvision", "torchaudio", "numpy")


def floors(training: bool = False) -> str:
    return json.dumps(FLOORS | (TRAINING if training else {}), indent=1)


# Runs in the unpacked bundle with floors.json beside it; output lines go to the job log.
INSTALL = r"""
export PIP_BREAK_SYSTEM_PACKAGES=1 PIP_ROOT_USER_ACTION=ignore PIP_DISABLE_PIP_VERSION_CHECK=1
python - <<'PY'
import importlib.metadata as m, json, re
core = ("torch", "torchvision", "torchaudio", "numpy")
def parse(v): return tuple(int(x) for x in re.findall(r"\d+", v)[:3])
held, need = [], []
for name in core:
    try:
        held.append(f"{name}=={m.version(name)}")
    except m.PackageNotFoundError:
        pass
for name, floor in json.load(open("floors.json")).items():
    try:
        have = m.version(name)
    except m.PackageNotFoundError:
        need.append(name + (f">={floor}" if floor else ""))
        continue
    if floor and parse(have) < parse(floor):
        need.append(f"{name}>={floor}")
open("constraints.txt", "w").write("\n".join(held) + "\n")
open("need.txt", "w").write("\n".join(need) + ("\n" if need else ""))
print("Image keeps " + ", ".join(held))
PY
if [ -s need.txt ]; then
  echo "Installing what the image lacks: $(tr '\n' ' ' < need.txt)"
  python -m pip install -q --prefer-binary -r need.txt -c constraints.txt </dev/null
else
  echo "The image already has every library the app needs"
fi
# transformers refuses an old torchao at import (Colab shipped 0.10; it wants >= 0.16): drop it if present and old
python - <<'PY' || python -m pip uninstall -y -q torchao </dev/null
import importlib.metadata as m, sys
try:
    v = m.version("torchao")
except m.PackageNotFoundError:
    sys.exit(0)
sys.exit(0 if tuple(int(x) for x in v.split(".")[:2] if x.isdigit()) >= (0, 16) else 1)
PY
python - <<'PY'
import platform, torch, transformers
gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "no CUDA device"
print(f"Python {platform.python_version()} · torch {torch.__version__} · transformers {transformers.__version__} · {gpu}")
PY
"""

# A one-line view of the machine for progress: GPU use and memory, and free disk under the job folder.
PROBE = r"""
def _machine(path):
    import shutil, subprocess
    out = []
    try:
        row = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,memory.total",
                              "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=5).stdout
        u, used, total = [x.strip() for x in row.splitlines()[0].split(",")]
        out.append(f"GPU {u}% · {float(used) / 1024:.1f}/{float(total) / 1024:.1f} GB")
    except Exception:
        pass
    try:
        out.append(f"{shutil.disk_usage(path).free / 2**30:.0f} GB disk free")
    except Exception:
        pass
    return " · ".join(out)
"""
