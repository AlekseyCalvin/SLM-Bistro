"""Offline & compile-check audit utility for macOS Triton wheels and `triton-ext` trees.

Does not install anything into any Python environment and works identically in
headless CPU sandboxes and Metal hosts.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import zipfile

REPO = Path(__file__).resolve().parents[3]


def _wheel_report(whl: Path) -> dict:
    with zipfile.ZipFile(whl) as zf:
        names = zf.namelist()
        meta_files = [n for n in names if n.endswith("METADATA")]
        meta_text = zf.read(meta_files[0]).decode("utf-8", errors="replace") if meta_files else ""
        ep_files = [n for n in names if n.endswith("entry_points.txt")]
        ep_text = zf.read(ep_files[0]).decode("utf-8", errors="replace") if ep_files else ""
        attr_files = [n for n in names if n.endswith("ATTRIBUTION")]
        attr_text = zf.read(attr_files[0]).decode("utf-8", errors="replace") if attr_files else ""
    llvm_tags = sorted({m.group(1) for n in names for m in [re.search(r"(\d+\.\d+git)\.(?:dylib|so)", n)] if m})
    py_tags = sorted({m.group(1) for n in names for m in [re.search(r"\.(cp\d+|cpython-\d+)-", n)] if m})
    backends = sorted({n.split("/")[2] for n in names if n.startswith("triton/backends/") and len(n.split("/")) > 2})
    include_count = sum(1 for n in names if "/include/" in n)
    bins = [n for n in names if n.endswith((".so", ".dylib"))]
    return {
        "file": whl.name,
        "exists": True,
        "python_tags_in_bins": py_tags,
        "llvm_abi_tags": llvm_tags,
        "include_files": include_count,
        "triton_backends": backends,
        "binaries": bins,
        "entry_points": ep_text.strip(),
        "attribution": attr_text.strip(),
        "requires_python": next((ln.split(":", 1)[1].strip() for ln in meta_text.splitlines() if ln.startswith("Requires-Python:")), None),
        "requires_dist": [ln.split(":", 1)[1].strip() for ln in meta_text.splitlines() if ln.startswith("Requires-Dist:")],
    }


def inspect_repo_wheels(repo_root: Path = REPO) -> list[dict]:
    whls = sorted(repo_root.glob("*.whl"))
    return [_wheel_report(w) for w in whls]


def inspect_triton_ext_trees(repo_root: Path = REPO) -> dict[str, dict]:
    out: dict[str, dict] = {}
    for name in ("triton-ext-main", "triton-ext-agpu-squashed"):
        root = repo_root / name
        if not root.is_dir():
            out[name] = {"exists": False}
            continue
        hash_file = root / "ci" / "triton-hash.txt"
        agpu = root / "backend" / "AppleGPU"
        to_msl = agpu / "lib" / "TritonAppleGPUToMSL"
        cpp_files = sorted(p.name for p in to_msl.glob("*.cpp")) if to_msl.is_dir() else []
        out[name] = {
            "exists": True,
            "triton_hash": hash_file.read_text(encoding="utf-8").strip() if hash_file.is_file() else None,
            "has_dot_lowering": "AgpuDot.cpp" in cpp_files,
            "has_reduce_scan_lowering": "AgpuRegions.cpp" in cpp_files,
            "has_metal_native": (agpu / "python" / "triton_apple_backend" / "metal_native.m").is_file(),
            "has_metal_torch": (agpu / "python" / "triton_apple_backend" / "metal_torch.mm").is_file(),
            "to_msl_file_count": len(cpp_files),
        }
    return out


def check_nbx_torch_abi(repo_root: Path = REPO) -> dict:
    """Verify whether `nbx_triton_apple`'s `metal_torch` undefined `c10/at::mps` symbols resolve in active `torch`."""
    import torch

    whl = repo_root / "nbx_triton_apple-0.1.0-cp312-cp312-macosx_14_0_arm64.whl"
    torch_lib_dir = Path(torch.__file__).resolve().parent / "lib"
    dylibs = [p for p in (torch_lib_dir / "libtorch_cpu.dylib", torch_lib_dir / "libc10.dylib",
                          torch_lib_dir / "libtorch_python.dylib", torch_lib_dir / "libtorch.dylib") if p.is_file()]
    if not whl.is_file() or not dylibs:
        return {"checked": False, "reason": "wheel or libtorch dylibs absent"}
    with tempfile.TemporaryDirectory(prefix="nbx_abi_") as tmp:
        member = "triton_apple_backend/metal_torch.cpython-312-darwin.so"
        with zipfile.ZipFile(whl) as zf:
            zf.extract(member, tmp)
        so_path = Path(tmp) / member
        u_proc = subprocess.run(["nm", "-u", str(so_path)], capture_output=True, text=True, check=True)
        need = {
            ln.strip() for ln in u_proc.stdout.splitlines()
            if ln.strip().startswith("__Z") and ("mps" in ln or "c10" in ln or "TensorImpl" in ln or "StorageImpl" in ln)
        }
    exported: set[str] = set()
    for dylib in dylibs:
        g_proc = subprocess.run(["nm", "-gU", str(dylib)], capture_output=True, text=True, check=True)
        for ln in g_proc.stdout.splitlines():
            parts = ln.split()
            if len(parts) >= 3 and parts[1] in ("T", "S", "D", "V"):
                exported.add(parts[-1])
    missing = sorted(need - exported)
    return {
        "checked": True,
        "torch_version": torch.__version__,
        "checked_dylibs": [d.name for d in dylibs],
        "needed_cpp_mps_c10_symbols": sorted(need),
        "missing_in_libtorch": missing,
        "compatible": len(missing) == 0,
    }


def compile_metal_torch_probe(repo_root: Path = REPO, out_dir: Path | None = None) -> dict:
    """Compile `triton-ext-agpu-squashed`'s `metal_torch.mm` syntax/ABI check against active `torch`."""
    import sysconfig
    import torch

    src = repo_root / "triton-ext-agpu-squashed" / "backend" / "AppleGPU" / "python" / "triton_apple_backend" / "metal_torch.mm"
    if not src.is_file():
        return {"ok": False, "error": f"missing {src}"}
    torch_dir = Path(torch.__file__).resolve().parent
    torch_inc = torch_dir / "include"
    torch_api = torch_inc / "torch" / "csrc" / "api" / "include"
    torch_lib = torch_dir / "lib"
    py_inc = sysconfig.get_path("include")
    ext_sfx = sysconfig.get_config_var("EXT_SUFFIX") or ".so"

    def _run_compile(dest_dir: Path) -> dict:
        dest_dir.mkdir(parents=True, exist_ok=True)
        out_so = dest_dir / f"metal_torch{ext_sfx}"
        cmd = [
            "clang++", "-std=c++20", "-ObjC++", "-fPIC", "-shared",
            f"-I{py_inc}", f"-I{torch_inc}", f"-I{torch_api}",
            f"-L{torch_lib}", f"-Wl,-rpath,{torch_lib}",
            "-ltorch", "-ltorch_cpu", "-ltorch_python", "-lc10",
            "-framework", "Foundation", "-framework", "Metal",
            "-undefined", "dynamic_lookup",
            str(src), "-o", str(out_so),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True)
        return {
            "ok": res.returncode == 0 and out_so.is_file(),
            "returncode": res.returncode,
            "torch_version": torch.__version__,
            "source": str(src),
            "output": str(out_so) if res.returncode == 0 else None,
            "stderr_tail": res.stderr[-800:] if res.stderr else "",
        }

    if out_dir is None:
        with tempfile.TemporaryDirectory(prefix="metal_torch_probe_") as tmp:
            return _run_compile(Path(tmp))
    return _run_compile(out_dir)


def main() -> None:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--compile-metal-torch", action="store_true", help="Compile triton-ext-agpu-squashed metal_torch.mm against active torch")
    cli.add_argument("--json", type=Path, default=None)
    args = cli.parse_args()
    report = {
        "python": sys.version.split()[0],
        "wheels": inspect_repo_wheels(),
        "triton_ext_trees": inspect_triton_ext_trees(),
        "nbx_torch_abi": check_nbx_torch_abi(),
    }
    if args.compile_metal_torch:
        report["metal_torch_compile_probe"] = compile_metal_torch_probe()
    text = json.dumps(report, indent=2)
    if args.json:
        args.json.write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
