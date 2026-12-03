"""Rebuild tool for `metal-flash-sdpa` & PyTorch `2.16` MPS extensions on macOS.

Compiles `src/bistro_mps_stream_ops.mm` directly against the active Python /
`torch` (`2.16.0.dev20261109`) headers into `build/` without modifying
`local_mlx/.venv`. Also supports building a local checkout of
`kernels-community/metal-flash-sdpa` (`--upstream-dir`) for
`torch216-metal-aarch64-darwin`.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys
import sysconfig

PKG_DIR = Path(__file__).resolve().parent
BUILD_DIR = PKG_DIR / "build"
SRC_MM = PKG_DIR / "src" / "bistro_mps_stream_ops.mm"
EXT_NAME = "bistro_metal_sdpa_ext"


def compiled_extension_path(build_dir: Path = BUILD_DIR) -> Path:
    sfx = sysconfig.get_config_var("EXT_SUFFIX") or ".so"
    return build_dir / f"{EXT_NAME}{sfx}"


def build_local_shim(build_dir: Path = BUILD_DIR) -> dict:
    import torch

    if sys.platform != "darwin":
        return {"ok": False, "error": "Apple Metal builds require macOS"}
    torch_dir = Path(torch.__file__).resolve().parent
    torch_inc = torch_dir / "include"
    torch_api = torch_inc / "torch" / "csrc" / "api" / "include"
    torch_lib = torch_dir / "lib"
    py_inc = sysconfig.get_path("include")
    out_so = compiled_extension_path(build_dir)
    build_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        "clang++", "-std=c++20", "-ObjC++", "-fobjc-arc", "-O2", "-fPIC", "-shared",
        f"-DTORCH_EXTENSION_NAME={EXT_NAME}",
        f"-I{py_inc}", f"-I{torch_inc}", f"-I{torch_api}", f"-I{torch_inc / 'pybind11'}",
        f"-L{torch_lib}", f"-Wl,-rpath,{torch_lib}",
        "-ltorch", "-ltorch_cpu", "-ltorch_python", "-lc10",
        "-framework", "Foundation", "-framework", "Metal",
        "-undefined", "dynamic_lookup",
        str(SRC_MM), "-o", str(out_so),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    return {
        "ok": proc.returncode == 0 and out_so.is_file(),
        "returncode": proc.returncode,
        "torch_version": torch.__version__,
        "output": str(out_so) if proc.returncode == 0 else None,
        "stderr_tail": proc.stderr[-1200:] if proc.stderr else "",
    }


def variant_tag() -> str:
    import torch

    parts = torch.__version__.split("+", 1)[0].split(".")
    major, minor = parts[0], "".join(ch for ch in parts[1] if ch.isdigit())
    return f"torch{major}{minor}-metal-aarch64-darwin"


def build_upstream_checkout(upstream_dir: Path, out_root: Path | None = None, *, dry_run: bool = False) -> dict:
    """Build or dry-plan an upstream `kernels-community/metal-flash-sdpa` checkout for `torch 2.16`."""
    if not upstream_dir.is_dir():
        return {"ok": False, "error": f"Upstream directory not found: {upstream_dir}"}
    tag = variant_tag()
    dest = (out_root or (BUILD_DIR / tag))
    env_hint = {
        "TORCH_VARIANT": tag,
        "MACOSX_DEPLOYMENT_TARGET": "15.0",
        "CXXFLAGS": "-std=c++20",
    }
    plan = {
        "upstream_dir": str(upstream_dir),
        "target_variant": tag,
        "output_dir": str(dest),
        "env": env_hint,
        "commands": [
            ["kernel-builder", "build-and-copy", "-L"],
            [sys.executable, "setup.py", "build_ext", "--inplace"],
        ],
    }
    if dry_run:
        return {"ok": True, "dry_run": True, **plan}

    # Prefer kernel-builder if available; fall back to setup.py build_ext into an isolated build dir.
    kb = shutil.which("kernel-builder")
    if kb:
        proc = subprocess.run([kb, "build-and-copy", "-L"], cwd=upstream_dir, capture_output=True, text=True)
        return {"ok": proc.returncode == 0, "tool": "kernel-builder", "stdout_tail": proc.stdout[-800:], "stderr_tail": proc.stderr[-800:], **plan}
    setup_py = upstream_dir / "setup.py"
    if setup_py.is_file():
        proc = subprocess.run(
            [sys.executable, str(setup_py), "build_ext", "--build-lib", str(dest)],
            cwd=upstream_dir, capture_output=True, text=True,
        )
        return {"ok": proc.returncode == 0, "tool": "setup.py", "stdout_tail": proc.stdout[-800:], "stderr_tail": proc.stderr[-800:], **plan}
    return {"ok": False, "error": "Neither `kernel-builder` nor `setup.py` present in upstream checkout", **plan}


def main() -> None:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--upstream-dir", type=Path, default=None, help="Path to cloned metal-flash-sdpa repo")
    cli.add_argument("--dry-run", action="store_true")
    cli.add_argument("--json", type=Path, default=None)
    args = cli.parse_args()
    result = {
        "variant_tag": variant_tag(),
        "local_shim": build_local_shim() if not args.dry_run else {"dry_run": True, "target": str(compiled_extension_path())},
    }
    if args.upstream_dir is not None:
        result["upstream"] = build_upstream_checkout(args.upstream_dir, dry_run=args.dry_run)
    text = json.dumps(result, indent=2)
    if args.json:
        args.json.write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
