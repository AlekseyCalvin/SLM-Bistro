"""Task-specific wheel requirements for an existing cloud image."""
from __future__ import annotations

from importlib import invalidate_caches, metadata
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

BASE = {
    "transformers": "5.22",    # cache-layer API used by engine/torch_paged
    "accelerate": "1.0",
    "safetensors": "0.5",
    "huggingface_hub": "1.0",
    "peft": "0.17",
    "psutil": None,
}
TRAINING = {"datasets": "3.0", "trl": "1.0", "pyyaml": None}
CORE = ("torch", "torchvision", "torchaudio", "numpy")
CUDA_KERNELS = "0.18.2"
BUILTIN_OPTIMIZERS = {"adamw", "adamw_torch", "adamw_8bit_cpu", "adamw_4bit_cpu", "microadam", "sophiag", "cosmos", "also"}
NO_DEPS_PACKAGES = frozenset({"unsloth", "unsloth_zoo"})


def training_requirements(spec):
    requirements = BASE | TRAINING
    opt = str(spec.get("optimizer") or "adamw").lower()
    if ((opt not in BUILTIN_OPTIMIZERS and not opt.startswith("torch_"))
            or spec.get("meta_wrapper") not in (None, "", "none")):
        requirements["pytorch-optimizer"] = None
    target = str(spec.get("target") or "").strip().lower()
    device = str(spec.get("device") or "").strip().lower()
    is_cuda = (device == "cuda") or (target.startswith(("colab:", "runpod:")) and target != "colab:cpu")
    cuda_backend = str(spec.get("cuda_train_backend") or "auto").strip().lower()
    if is_cuda:
        if cuda_backend != "builtin":
            requirements["kernels"] = CUDA_KERNELS
        if spec.get("adapter") in ("qlora4", "qlora8") or cuda_backend == "unsloth":
            requirements["bitsandbytes"] = None
        if spec.get("merged_precision") in ("q4", "q8"):
            requirements["optimum-quanto"] = None
        if cuda_backend == "unsloth":
            requirements["unsloth"] = None
            requirements["unsloth_zoo"] = None
    elif spec.get("adapter") in ("qlora4", "qlora8") or spec.get("merged_precision") in ("q4", "q8"):
        requirements["optimum-quanto"] = None
    return requirements


def inference_requirements(spec, checkpoint_scheme=""):
    requirements = {**BASE, "fastapi": None}
    if spec["backend"].startswith("llama.cpp"):
        return requirements
    precision = str(spec.get("precision") or "").lower()
    scheme = str(checkpoint_scheme or "").lower()
    cache = str((spec.get("kv") or {}).get("format") or "").lower()
    if (precision.startswith("quanto_") or cache.startswith("quanto-") or "quanto" in scheme):
        requirements["optimum-quanto"] = None
    if precision.startswith("hqq_") or cache.startswith("hqq-") or "hqq" in scheme:
        requirements["hqq"] = None
    if precision.startswith("bitsandbytes_") or scheme in ("bitsandbytes", "bnb_4bit", "bnb_8bit"):
        requirements["bitsandbytes"] = None
    if precision.startswith("torchao_"):
        requirements["torchao"] = "0.16"
    if "awq" in scheme or "gptq" in scheme:
        requirements["gptqmodel"] = None
    if spec.get("backend") == "torch-cuda":
        explicit = spec.get("cuda_kernels")
        policy = str(spec.get("kernel_policy") or "builtin").strip().lower()
        want = explicit if explicit is not None else (bool(spec.get("_cuda_chooser")) or policy != "builtin")
        if want:
            requirements["kernels"] = CUDA_KERNELS
            requirements["helion"] = None
    return requirements


def package_version(name):
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None


def missing(requirements, installed=package_version):
    from packaging.version import Version
    need = []
    for name, floor in requirements.items():
        version = installed(name)
        if name == "kernels" and floor == CUDA_KERNELS:
            if version is None or not Version(CUDA_KERNELS) <= Version(version) < Version("0.19"):
                need.append(f"kernels>={CUDA_KERNELS},<0.19")
            continue
        if version is None or (floor and Version(version).release < Version(floor).release):
            need.append(name + (f">={floor}" if floor else ""))
    return need


def install(requirements, report=print):
    from shutil import which

    need = missing(requirements)
    pip = [sys.executable, "-m", "pip", "--disable-pip-version-check"]
    uv = which("uv")
    env = {**os.environ, "PIP_BREAK_SYSTEM_PACKAGES": "1", "PIP_ROOT_USER_ACTION": "ignore"}

    def run_install(args):
        if uv:
            uv_args = [uv, "pip", "install", "--python", sys.executable, "--break-system-packages",
                       *[("--only-binary" if x == "--only-binary=:all:" else x) for x in args]]
            # Split "--only-binary" -> "--only-binary", ":all:" cleanly
            flat = []
            for tok in uv_args:
                if tok == "--only-binary":
                    flat.extend(["--only-binary", ":all:"])
                else:
                    flat.append(tok)
            try:
                subprocess.run(flat, check=True, stdin=subprocess.DEVNULL, env=env)
                return
            except subprocess.CalledProcessError:
                pass
        subprocess.run([*pip, "install", *args], check=True, stdin=subprocess.DEVNULL, env=env)

    if need:
        normal = [r for r in need if r.split(">")[0].split("=")[0].split("<")[0].strip().lower() not in NO_DEPS_PACKAGES]
        no_deps = [r for r in need if r.split(">")[0].split("=")[0].split("<")[0].strip().lower() in NO_DEPS_PACKAGES]
        report("Installing required wheels: " + ", ".join(need))
        with TemporaryDirectory(prefix="bistro-wheels-") as tmp:
            held = Path(tmp) / "constraints.txt"
            pins = [f"{name}=={v}" for name in CORE if (v := package_version(name))]
            if requirements.get("kernels") != CUDA_KERNELS and any(
                req == "kernels" or req.startswith("kernels>") for req in normal
            ):
                try:
                    from transformers.utils.import_utils import KERNELS_MAX_VERSION, KERNELS_MIN_VERSION
                    pins.append(f"kernels>={KERNELS_MIN_VERSION},<{KERNELS_MAX_VERSION}")
                except Exception:
                    pass
            held.write_text("\n".join(pins) + "\n")
            if normal:
                run_install(["-q", "--only-binary=:all:", "-c", str(held), *normal])
            if no_deps:
                # Optional training accelerators (e.g. Unsloth) pin older transformers/torch; install
                # with --no-deps so the image's CUDA torch and Bistro's transformers stay untouched.
                run_install(["-q", "--no-deps", *no_deps])
        invalidate_caches()
    else:
        report("Using the image's installed libraries")
    # The image's torchao 0.10 registers operators that newer transformers rejects
    # on import. Leave the CUDA stack pinned and remove only that incompatible add-on.
    version = package_version("torchao")
    if version and missing({"torchao": "0.16"}):
        report("Removing the image's incompatible torchao add-on")
        subprocess.run([*pip, "uninstall", "-y", "-q", "torchao"], check=True,
                       stdin=subprocess.DEVNULL, env=env)
        invalidate_caches()


# A one-line view of the machine for progress while preparing the detached worker.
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


if __name__ == "__main__":
    install(json.loads(Path(sys.argv[1]).read_text()), report=lambda s: print(s, flush=True))
