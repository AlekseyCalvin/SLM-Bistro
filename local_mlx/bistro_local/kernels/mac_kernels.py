"""Host-safe inventory and runtime toggle controller for macOS & MLX kernels.

Keeps idle UI inspection free of ``torch`` and ``mlx`` imports by reading
package metadata (``importlib.metadata`` / ``importlib.util.find_spec``),
workspace receipts, and saved settings in ``settings.json``.
"""
from __future__ import annotations

import importlib.metadata as meta
import importlib.util
import json
from pathlib import Path
import platform
import re
import sys
from typing import Any

from .. import mlx_fast, packs, paths
from . import mfa

LOCAL_MLX_ROOT = Path(__file__).resolve().parents[2]
REPO_ROOT = LOCAL_MLX_ROOT.parent
A7_RECEIPT_PATH = LOCAL_MLX_ROOT / "tests" / "gpu" / "a7_mac_kernels_results.json"

TOGGLE_DEFAULTS: dict[str, bool] = {
    "mac_triton_enabled": True,
    "mlx_fast_enabled": True,
    "mlx_fast_qmm": bool(mlx_fast.DEFAULTS.get("qmm", True)),
    "mlx_fast_gqa": bool(mlx_fast.DEFAULTS.get("gqa", False)),
    "mlx_fast_norm": bool(mlx_fast.DEFAULTS.get("norm", False)),
    "mlx_fast_mtp": bool(mlx_fast.DEFAULTS.get("mtp", True)),
    "mlx_fast_chain": bool(mlx_fast.DEFAULTS.get("chain", True)),
}

_MLX_FAST_PARTS: tuple[tuple[str, str, str, str, str], ...] = (
    (
        "qmm",
        "mlx_fast_qmm",
        "Verify quantized matmul",
        "manager.verify-quantized-matmul",
        "Affine int4/int8 quantized matrix multiply used during speculative verification passes.",
    ),
    (
        "gqa",
        "mlx_fast_gqa",
        "Packed GQA verify attention",
        "manager.packed-gqa-verify-attention",
        "Grouped-query attention Metal kernel matching packed KV layout during verification.",
    ),
    (
        "norm",
        "mlx_fast_norm",
        "Fused add and RMSNorm",
        "manager.fused-add-and-rmsnorm",
        "Single-pass residual addition and RMS normalization in Metal (bistro_fast_add_rms_norm).",
    ),
    (
        "mtp",
        "mlx_fast_mtp",
        "Checkpoint MTP drafting",
        "manager.checkpoint-mtp-drafting",
        "Multi-token prediction head Metal forward path for checkpoints with built-in draft heads.",
    ),
    (
        "chain",
        "mlx_fast_chain",
        "Device draft chains",
        "manager.device-draft-chains",
        "Multi-step autoregressive draft proposal loop kept on-device without per-token host sync.",
    ),
)


def _dist_version(*names: str) -> str | None:
    for name in names:
        try:
            return meta.version(name)
        except meta.PackageNotFoundError:
            continue
        except Exception:
            continue
    return None


def _spec_present(module_name: str) -> bool:
    try:
        return importlib.util.find_spec(module_name) is not None
    except Exception:
        return False


def _read_a7_receipt() -> dict[str, Any]:
    try:
        if A7_RECEIPT_PATH.is_file():
            data = json.loads(A7_RECEIPT_PATH.read_text())
            if isinstance(data, dict):
                return data
    except Exception:
        pass
    return {}


def _toml_field(path: Path, key: str) -> str | None:
    try:
        text = path.read_text()
    except Exception:
        return None
    m = re.search(rf'^{re.escape(key)}\s*=\s*"([^"]+)"', text, flags=re.M)
    return m.group(1) if m else None


def _triton_workspace_summary() -> tuple[str, str]:
    py_tag = f"cp{sys.version_info.major}{sys.version_info.minor}"
    ext_hash_file = REPO_ROOT / "triton-ext-agpu-squashed" / "ci" / "triton-hash.txt"
    ext_hash = ""
    try:
        if ext_hash_file.is_file():
            ext_hash = ext_hash_file.read_text().strip()[:8]
    except Exception:
        pass
    wheels = sorted(p.name for p in REPO_ROOT.glob("*.whl") if "triton" in p.name.lower())
    ver_bits: list[str] = []
    for dist_name in ("triton", "triton-msl", "nbx-triton-apple", "triton-apple-backend"):
        v = _dist_version(dist_name)
        if v:
            ver_bits.append(f"{dist_name} {v}")
    if not ver_bits:
        if wheels:
            ver_bits.append(f"{len(wheels)} workspace wheels ({py_tag} active)")
        if ext_hash:
            ver_bits.append(f"ext {ext_hash}")
    version_text = " · ".join(ver_bits) if ver_bits else "Not installed"

    detail_bits: list[str] = []
    if ext_hash:
        detail_bits.append(f"triton-ext AppleGPU source ({ext_hash})")
    nbx_wheel = next((w for w in wheels if "nbx_triton_apple" in w and py_tag in w), None)
    if nbx_wheel:
        detail_bits.append(f"wheel {nbx_wheel}")
    elif wheels:
        detail_bits.append("wheels target other Python ABI")
    audit_script = LOCAL_MLX_ROOT / "kernels" / "apple-triton-build" / "audit.py"
    if audit_script.is_file():
        detail_bits.append("isolated cp312 build audit ready")
    return version_text, " · ".join(detail_bits) or "Workspace Triton audit unavailable"


def apply_settings(settings: dict[str, Any] | None = None) -> dict[str, bool]:
    """Apply saved kernel toggles in the current process without importing torch or mlx."""
    s = dict(settings) if settings is not None else paths.settings()
    master_mlx = bool(s.get("mlx_fast_enabled", TOGGLE_DEFAULTS["mlx_fast_enabled"]))
    for part, key, _, _, _ in _MLX_FAST_PARTS:
        part_val = bool(s.get(key, TOGGLE_DEFAULTS[key]))
        mlx_fast.set_enabled(part, bool(master_mlx and part_val))

    triton_on = bool(s.get("mac_triton_enabled", TOGGLE_DEFAULTS["mac_triton_enabled"]))
    loaded_triton = sys.modules.get("bistro_local.kernels.triton_apple")
    if loaded_triton is not None and hasattr(loaded_triton, "set_enabled"):
        loaded_triton.set_enabled(triton_on)

    return {key: bool(s.get(key, default)) for key, default in TOGGLE_DEFAULTS.items()}


def worker_runtime_status() -> dict[str, Any]:
    """Return in-process kernel status inside the worker without extra framework imports."""
    out: dict[str, Any] = {"mlx_fast": mlx_fast.status()}
    try:
        out["mfa"] = mfa.status()
    except Exception:
        pass
    loaded_triton = sys.modules.get("bistro_local.kernels.triton_apple")
    if loaded_triton is not None and hasattr(loaded_triton, "status"):
        try:
            out["triton_apple"] = loaded_triton.status()
        except Exception:
            pass
    return out


def inventory(
    settings: dict[str, Any] | None = None,
    worker_runtime: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build structured status, versions, and toggle metadata for the Manager Kernels panel."""
    s = dict(settings) if settings is not None else paths.settings()
    toggles = {key: bool(s.get(key, default)) for key, default in TOGGLE_DEFAULTS.items()}
    rt = worker_runtime or {}

    mf_status = rt.get("mlx_fast") if isinstance(rt.get("mlx_fast"), dict) else mlx_fast.status()
    mf_enabled = mf_status.get("defaults") if isinstance(mf_status.get("defaults"), dict) else {}
    mf_counts = mf_status.get("counts") if isinstance(mf_status.get("counts"), dict) else {}
    mf_last = mf_status.get("last") if isinstance(mf_status.get("last"), dict) else {}
    mf_env = mf_status.get("env") if isinstance(mf_status.get("env"), list) else None

    triton_rt = rt.get("triton_apple") if isinstance(rt.get("triton_apple"), dict) else None
    receipt = _read_a7_receipt()

    torch_ver = _dist_version("torch") or "not installed"
    mlx_ver = _dist_version("mlx") or "not installed"
    mlx_lm_ver = _dist_version("mlx-lm")
    mlx_pair = f"mlx {mlx_ver}" + (f" · mlx-lm {mlx_lm_ver}" if mlx_lm_ver else "")
    kernels_ver = _dist_version("kernels")

    triton_on = toggles["mac_triton_enabled"]
    has_triton = bool(triton_rt.get("triton_installed")) if triton_rt else _spec_present("triton")
    has_msl = bool(triton_rt.get("triton_msl_installed")) if triton_rt else _spec_present("triton_msl")
    has_agpu = bool(triton_rt.get("triton_apple_backend_installed")) if triton_rt else _spec_present("triton_apple_backend")
    if triton_rt and triton_rt.get("active_backend"):
        triton_backend = str(triton_rt["active_backend"])
    elif not triton_on:
        triton_backend = "disabled"
    elif has_triton and has_msl:
        triton_backend = "triton-msl"
    elif has_triton and has_agpu:
        triton_backend = "triton-apple-backend"
    else:
        triton_backend = "fallback"

    triton_ver, triton_detail = _triton_workspace_summary()
    triton_abi = (receipt.get("triton_and_zero_abi") or {}) if isinstance(receipt, dict) else {}
    if triton_abi.get("ok"):
        probe = triton_abi.get("metal_torch_compile_probe") or {}
        abi_chk = triton_abi.get("nbx_torch_abi") or {}
        abi_bits: list[str] = []
        if abi_chk.get("compatible"):
            abi_bits.append(f"torch {abi_chk.get('torch_version', torch_ver)} C++ ABI verified")
        if probe.get("ok"):
            abi_bits.append("metal_torch compile ok")
        if "mps_int4_max_err" in triton_abi:
            abi_bits.append(f"mps_int4 err {triton_abi['mps_int4_max_err']:.4f}")
        if abi_bits:
            triton_detail = f"{triton_detail} · " + " · ".join(abi_bits)

    if not triton_on:
        triton_status = "Disabled · fallback path"
    elif triton_backend in ("triton-msl", "triton-apple-backend"):
        triton_status = f"Enabled · {triton_backend}"
    else:
        triton_status = "Enabled · MPS/PyTorch fallback"

    rows: list[dict[str, Any]] = [
        {
            "id": "macos-triton",
            "name": "macOS Triton build",
            "version": triton_ver,
            "status": triton_status,
            "detail": triton_detail,
            "note_key": "manager.macos-triton-build",
            "setting_key": "mac_triton_enabled",
            "enabled": triton_on,
            "calls": None,
        }
    ]

    master_mlx = toggles["mlx_fast_enabled"]
    active_mlx_count = 0
    for part, setting_key, title, note_key, desc in _MLX_FAST_PARTS:
        part_saved = toggles[setting_key]
        part_live = (part in mf_env) if mf_env is not None else bool(mf_enabled.get(part, master_mlx and part_saved))
        counts_map = mf_counts.get(part) if isinstance(mf_counts.get(part), dict) else {}
        call_count = sum(int(v or 0) for v in counts_map.values())
        last_note = str(mf_last.get(part) or "").strip()
        if part_live:
            active_mlx_count += 1
        if mf_env is not None:
            st = f"BISTRO_MLX_FAST={'on' if part in mf_env else 'off'}"
        elif not master_mlx:
            st = "Off (master off)" if part_saved else "Disabled"
        elif part_live:
            st = f"Enabled · {call_count} calls" if call_count > 0 else "Enabled · ready"
        else:
            st = f"Disabled · {call_count} calls" if call_count > 0 else "Disabled"
        detail = f"{desc} Last: {last_note}." if last_note else desc
        rows.append(
            {
                "id": f"mlx-fast-{part}",
                "name": title,
                "version": f"{mlx_pair} · {part}",
                "status": st,
                "detail": detail,
                "note_key": note_key,
                "setting_key": setting_key,
                "enabled": part_saved,
                "calls": call_count,
            }
        )

    dory_toml = LOCAL_MLX_ROOT / "kernels" / "dory-ngpt-mlx" / "build.toml"
    dory_ext = LOCAL_MLX_ROOT / "kernels" / "dory-ngpt-mlx" / "mlx-ext" / "bistro_dory_ngpt_mlx" / "__init__.py"
    dory_name = _toml_field(dory_toml, "name") or "bistro_dory_ngpt_mlx"
    dory_rec = (receipt.get("dory_ngpt_mlx") or {}) if isinstance(receipt, dict) else {}
    dory_cases = dory_rec.get("cases") if isinstance(dory_rec.get("cases"), list) else []
    best_speed = max((float(c.get("speedup", 0.0) or 0.0) for c in dory_cases), default=0.0)
    dory_status = (
        f"Verified · {best_speed:.2f}x f16 batch" if dory_rec.get("ok") and best_speed > 0.0
        else ("Package ready" if dory_ext.is_file() else "Unavailable")
    )
    rows.append(
        {
            "id": "dory-ngpt-mlx",
            "name": "Dory nGPT MLX kernels",
            "version": f"{dory_name} · {mlx_pair}",
            "status": dory_status,
            "detail": "Portable Metal [mlx-noarch] package: justnorm, loop_inject, and slerp_norm.",
            "note_key": "manager.dory-ngpt-mlx-kernels",
            "setting_key": None,
            "enabled": None,
            "calls": None,
        }
    )

    sdpa_dir = LOCAL_MLX_ROOT / "kernels" / "metal-flash-sdpa-torch216"
    sdpa_so = list((sdpa_dir / "torch-ext" / "bistro_metal_flash_sdpa").glob("*.so"))
    sdpa_rec = (receipt.get("metal_flash_sdpa_torch216") or {}) if isinstance(receipt, dict) else {}
    sdpa_abi = sdpa_rec.get("abi") if isinstance(sdpa_rec.get("abi"), dict) else {}
    sdpa_ver = f"torch {sdpa_abi.get('torch_version', torch_ver)}"
    if sdpa_rec.get("ok"):
        umfa = sdpa_rec.get("umfa_ffi_probe") or {}
        sdpa_status = (
            f"Compiled · max err {sdpa_rec.get('mps_flash_attn_max_err', 0.0):.1f}"
            + (f" · UMFA rc={umfa.get('create_context_rc')}" if "create_context_rc" in umfa else "")
        )
    elif sdpa_so:
        sdpa_status = "Compiled · .so present"
    else:
        sdpa_status = "Source ready · not built"
    rows.append(
        {
            "id": "metal-flash-sdpa",
            "name": "Metal Flash SDPA bridge",
            "version": sdpa_ver,
            "status": sdpa_status,
            "detail": "C++20 Objective-C++ PyTorch MPS bridge without forced commits or coalescing stalls.",
            "note_key": "manager.metal-flash-sdpa-bridge",
            "setting_key": None,
            "enabled": None,
            "calls": None,
        }
    )

    # D8: UMFA (PyTorch's SDPA on Metal). The worker reports its live state;
    # the idle host reads the fingerprinted child-probe verdict from disk.
    mfa_state = rt.get("mfa") if isinstance(rt.get("mfa"), dict) else None
    if mfa_state is None:
        try:
            mfa_state = mfa.status()
        except Exception:
            mfa_state = None
    if mfa_state:
        state = str(mfa_state.get("state") or "")
        mfa_status = {
            "loaded": "Enabled · loaded",
            "ready": "Ready · passed the isolated check",
            "checking": "Checking in the background",
            "pending": "Not checked yet",
            "not_loaded": "Opted in · not loaded",
            "unavailable": "Unavailable",
            "missing": "Not built",
            "load_failed": "Load failed",
            "disabled": "Off",
        }.get(state, state or "Unknown")
        mfa_ver = ".".join(str(x) for x in (mfa_state.get("version") or ())) or None
        rows.append(
            {
                "id": "metal-flash-attention",
                "name": "Metal Flash Attention",
                "version": f"UMFA {mfa_ver}" if mfa_ver else f"UMFA · torch {torch_ver}",
                "status": mfa_status,
                "detail": mfa_state.get("reason") or "",
                "note_key": "manager.metal-flash-attention",
                "setting_key": None,
                "enabled": None,
                "calls": None,
            }
        )

    hf_pack = packs.BY_ID.get("hf-kernels", {})
    hf_req = ", ".join(hf_pack.get("requires", ())) or "kernels>=0.19.0,<0.21.0"
    hf_status = f"Installed ({kernels_ver})" if kernels_ver else "Not installed in runtime"
    rows.append(
        {
            "id": "hf-kernels-pack",
            "name": "Hugging Face Kernels pack",
            "version": hf_req,
            "status": hf_status,
            "detail": "Hub kernel loader constraint allowing >=0.19 [mlx-noarch] packages below 0.21.0.",
            "note_key": "manager.hugging-face-kernels-pack",
            "setting_key": None,
            "enabled": None,
            "calls": None,
        }
    )

    mlx_label = f"{active_mlx_count}/5 MLX Metal kernels active" if master_mlx else "MLX Metal kernels off"
    triton_label = f"Triton {triton_backend}"
    mfa_label = ""
    if mfa_state:
        mfa_label = {"loaded": "MFA on", "ready": "MFA ready", "checking": "MFA checking"}.get(str(mfa_state.get("state")), "")
    summary = " · ".join(x for x in (mlx_label, triton_label, mfa_label, f"Hub pin {hf_req}", platform.machine()) if x)

    return {
        "toggles": toggles,
        "rows": rows,
        "summary": summary,
        "receipt_present": bool(receipt),
        "hf_kernels_requires": hf_req,
    }
