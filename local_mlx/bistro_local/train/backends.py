"""Compute targets for training: what this machine can run, plus the remote machines the person has connected.

The host process stays light: `quick()` reads only the platform and which packages exist. `probe()` asks a
subprocess with torch / mlx imported (devices, names, memory) and caches the answer per interpreter and package set,
so the UI and agents can list every real option without loading a framework themselves.

Each local target is `<framework>:<device>`:
  mlx:gpu            Apple silicon, MLX (unified memory)
  torch:cuda         NVIDIA CUDA  (also torch builds for ROCm report cuda; `kind` says rocm)
  torch:xpu          Intel GPUs (oneAPI / SYCL backend)
  torch:xla          Google TPU through torch_xla
  torch:mps          Apple GPU through Metal Performance Shaders
  torch:cpu          always
Remote targets are `runpod:<gpu type>` and `colab:<accelerator>`; see `train.remote`.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path

from .. import paths

CACHE = paths.SETTINGS_DIR / "backends.json"

_PROBE = r"""
import json, os, platform, sys
out = {"python": sys.version.split()[0], "platform": platform.platform(), "machine": platform.machine(), "targets": []}
def add(**t): out["targets"].append(t)
try:
    import torch
    out["torch"] = torch.__version__
    hip = getattr(torch.version, "hip", None)
    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            p = torch.cuda.get_device_properties(i)
            add(id="torch:cuda" + (f":{i}" if i else ""), framework="torch", device="cuda", kind="rocm" if hip else "cuda",
                name=p.name, memory_gb=round(p.total_memory / 2**30, 1),
                bf16=bool(torch.cuda.is_bf16_supported()), version=hip or torch.version.cuda)
    if hasattr(torch, "xpu") and torch.xpu.is_available():
        for i in range(torch.xpu.device_count()):
            p = torch.xpu.get_device_properties(i)
            add(id="torch:xpu" + (f":{i}" if i else ""), framework="torch", device="xpu", kind="xpu", name=p.name,
                memory_gb=round(getattr(p, "total_memory", 0) / 2**30, 1), bf16=True)
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        add(id="torch:mps", framework="torch", device="mps", kind="mps", name="Apple GPU (Metal)", bf16=True)
    try:
        import torch_xla.core.xla_model as xm
        dev = xm.xla_device()
        add(id="torch:xla", framework="torch", device="xla", kind="tpu", name=str(xm.xla_device_hw(dev)), bf16=True)
    except Exception:
        pass
    add(id="torch:cpu", framework="torch", device="cpu", kind="cpu", name=platform.processor() or platform.machine(),
        threads=torch.get_num_threads(), bf16=False)
except Exception as e:
    out["torch_error"] = f"{type(e).__name__}: {e}"
try:
    import mlx.core as mx
    info = mx.metal.device_info() if hasattr(mx, "metal") and mx.metal.is_available() else {}
    if info:
        add(id="mlx:gpu", framework="mlx", device="gpu", kind="mlx", name=info.get("device_name", "Apple GPU"),
            memory_gb=round(info.get("memory_size", 0) / 2**30, 1), bf16=True)
    import mlx_lm
    out["mlx_lm"] = mlx_lm.__version__
except Exception:
    pass
try:
    import trl, transformers, peft
    out.update(trl=trl.__version__, transformers=transformers.__version__, peft=peft.__version__)
except Exception:
    pass
print(json.dumps(out))
"""


def quick() -> dict:
    """No imports of heavy packages: enough to label the machine and decide what a probe would find."""
    have = {m: importlib.util.find_spec(m) is not None for m in ("torch", "mlx", "trl", "peft", "torch_xla")}
    gpu_hint = ("nvidia" if shutil.which("nvidia-smi") else "rocm" if shutil.which("rocm-smi") or Path("/opt/rocm").exists()
                else "tpu" if os.environ.get("TPU_NAME") or Path("/dev/accel0").exists()
                else "apple" if sys.platform == "darwin" and platform.machine() == "arm64" else "")
    return {"system": platform.system(), "machine": platform.machine(), "python": sys.version.split()[0],
            "packages": have, "accelerator": gpu_hint}


def _key() -> str:
    q = quick()
    stamp = []
    for m in ("torch", "mlx", "trl", "transformers", "peft", "torch_xla", "mlx_lm"):
        spec = importlib.util.find_spec(m)
        if spec and spec.origin:
            try:
                stamp.append(f"{m}:{Path(spec.origin).stat().st_mtime_ns}")
            except OSError:
                pass
    return hashlib.sha256(json.dumps([sys.executable, q, stamp]).encode()).hexdigest()[:16]


def probe(refresh: bool = False, timeout: float = 90) -> dict:
    """Devices this interpreter can train on (cached; `refresh=True` asks again)."""
    key = _key()
    if not refresh:
        try:
            cached = json.loads(CACHE.read_text())
            if cached.get("key") == key:
                return cached
        except (OSError, ValueError):
            pass
    t0 = time.time()
    try:
        r = subprocess.run([sys.executable, "-c", _PROBE], capture_output=True, text=True, timeout=timeout,
                           env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1", TOKENIZERS_PARALLELISM="false"))
        out = json.loads(r.stdout.strip().splitlines()[-1]) if r.stdout.strip() else {"error": r.stderr[-800:]}
    except (subprocess.TimeoutExpired, ValueError, IndexError) as e:
        out = {"error": f"{type(e).__name__}: {e}", "targets": [{"id": "torch:cpu", "framework": "torch",
                                                                  "device": "cpu", "kind": "cpu", "name": "CPU"}]}
    out.update(key=key, probed_at=time.time(), probe_seconds=round(time.time() - t0, 1), quick=quick())
    try:
        CACHE.parent.mkdir(parents=True, exist_ok=True)
        CACHE.write_text(json.dumps(out, indent=1))
    except OSError:
        pass
    return out


def local_targets(refresh: bool = False) -> list[dict]:
    return probe(refresh).get("targets", [])


# preference order for "auto": the fastest real accelerator first
_ORDER = ["torch:cuda", "torch:xla", "torch:xpu", "mlx:gpu", "torch:mps", "torch:cpu"]


def pick(method_backends: list[str], targets: list[dict], prefer: str = "auto") -> dict | None:
    """The target a run uses: the requested one if the method supports it, else the best supported local one."""
    usable = [t for t in targets if t["framework"] in method_backends or t["id"] in method_backends]
    if prefer and prefer != "auto":
        hit = next((t for t in usable if t["id"] == prefer or t["id"].split(":")[:2] == prefer.split(":")[:2]), None)
        if hit:
            return hit
    rank = {k: i for i, k in enumerate(_ORDER)}
    usable.sort(key=lambda t: rank.get(":".join(t["id"].split(":")[:2]), 99))
    return usable[0] if usable else None


def describe(t: dict | None) -> str:
    if not t:
        return "no supported device"
    mem = f" · {t['memory_gb']:g} GB" if t.get("memory_gb") else ""
    fw = {"mlx": "MLX", "torch": "PyTorch"}.get(t["framework"], t["framework"])
    kind = "GPU" if t["kind"] == "mlx" else t["kind"].upper()
    return f"{fw} · {kind} · {t.get('name', '')}{mem}"
