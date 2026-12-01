"""Universal Metal Flash Attention (UMFA) bridge for PyTorch on MPS.

Wraps the compiled `universal-metal-flash-attention` Swift FFI + PyTorch C++
extension (`metal_sdpa_extension`) and exposes three Transformers
`AttentionInterface` implementations:
  - `umfa`: exact FP16/BF16/FP32 Metal Flash Attention
  - `umfa_int8`: quantized INT8 Metal Flash Attention (dequantize-on-load)
  - `umfa_int4`: quantized INT4 Metal Flash Attention (dequantize-on-load)

When UMFA is not built, Metal is unavailable, or a shape/mask/compiler limit is
hit (for example macOS 26 runtime JIT rejecting `__asm` without MetalToolchain),
each function falls back cleanly to Bistro's verified `exact` / SDPA path and
records the reason in `status()`.
"""
from __future__ import annotations

import ctypes
import os
import sys
import threading
import time
from pathlib import Path
from typing import Any

REPO_ROOT = next(
    (p for p in Path(__file__).resolve().parents if (p / "universal-metal-flash-attention-main").is_dir()),
    Path(__file__).resolve().parents[4],
)
UMFA_ROOT = REPO_ROOT / "universal-metal-flash-attention-main"
UMFA_EXT_DIR = UMFA_ROOT / "examples" / "pytorch-custom-op-ffi"
UMFA_SWIFT_RELEASE = UMFA_ROOT / ".build" / "arm64-apple-macosx" / "release"
UMFA_SWIFT_DEBUG = UMFA_ROOT / ".build" / "arm64-apple-macosx" / "debug"

_LOCK = threading.Lock()
_LOADED = False
_EXT: Any = None
_LOAD_ERROR: str = ""
_RUNTIME_ERROR: str = ""
_NOTED: set[str] = set()


def _note_once(key: str, msg: str) -> None:
    from bistro.telemetry import log_space

    with _LOCK:
        if key in _NOTED:
            return
        _NOTED.add(key)
    log_space("UMFA", msg)


def _load_extension():
    global _LOADED, _EXT, _LOAD_ERROR
    with _LOCK:
        if _LOADED:
            return _EXT
        _LOADED = True
        try:
            for d in (UMFA_SWIFT_RELEASE, UMFA_SWIFT_DEBUG):
                dylib = d / "libMFAFFI.dylib"
                if dylib.is_file():
                    ctypes.CDLL(str(dylib), mode=ctypes.RTLD_GLOBAL)
                    break
            if UMFA_EXT_DIR.is_dir() and str(UMFA_EXT_DIR) not in sys.path:
                sys.path.insert(0, str(UMFA_EXT_DIR))
            import metal_sdpa_extension as ext  # type: ignore
            _EXT = ext
        except Exception as exc:
            _EXT = None
            _LOAD_ERROR = f"{type(exc).__name__}: {exc}"
        return _EXT


def is_built() -> bool:
    return any(UMFA_EXT_DIR.glob("metal_sdpa_extension*.so")) and (
        (UMFA_SWIFT_RELEASE / "libMFAFFI.dylib").is_file()
        or (UMFA_SWIFT_DEBUG / "libMFAFFI.dylib").is_file()
    )


# Claude, 2026-11-21, on this Mac (torch 2.16.0.dev20261109): importing the extension replaces torch's
# scaled_dot_product_attention for the whole process. Its first in-stream version called
# MPSHooks::commitStream() from the caller's thread, which this torch asserts on (EXC_BREAKPOINT in
# dispatch_assert_queue) and killed the first attention call of any model, so it loaded only on an explicit
# opt-in. The encoder now joins PyTorch's active MPS command buffer from the stream's own dispatch queue and
# never commits off it (src/mps_utils.mm), so the default is the isolated probe: the extension loads wherever
# that child check passes, and an update to Torch, macOS or the build re-runs it.
OPT_IN = "BISTRO_UMFA"


def _probe_fingerprint() -> str:
    """Fingerprint tying a cached child-probe verdict to torch, OS, and compiled UMFA binaries."""
    import platform
    from importlib.metadata import PackageNotFoundError, version

    try:
        torch_version = version("torch")
    except PackageNotFoundError:
        torch_version = "uninstalled"
    parts = [platform.platform(), f"torch-{torch_version}"]
    for p in (
        UMFA_SWIFT_RELEASE / "libMFAFFI.dylib",
        UMFA_SWIFT_DEBUG / "libMFAFFI.dylib",
        *sorted(UMFA_EXT_DIR.glob("metal_sdpa_extension*.so")),
    ):
        try:
            st = p.stat()
            parts.append(f"{p.name}:{st.st_size}:{int(st.st_mtime)}")
        except OSError:
            pass
    return "|".join(parts)


def probe_safe(*, force: bool = False, timeout_s: float = 15.0, cache=None) -> dict[str, Any]:
    """Run UMFA's real MPS smoke test inside an isolated child process.

    Prevents an off-queue MPS commit (`SIGTRAP` / `EXC_BREAKPOINT`) from killing
    the parent Bistro server; caches the verdict in KernelCache's protected
    `probes/` folder keyed by OS + torch + binary mtime/size.
    """
    if not is_built():
        return {"ok": False, "crashed": False, "timed_out": False, "reason": "UMFA extension not built", "cached": False}
    from .. import tuner

    kc = cache if cache is not None else tuner.KernelCache()
    probe_code = (
        "import json, os, sys, torch\n"
        "import torch.nn.functional as F\n"
        f"sys.path.insert(0, {str(Path(__file__).resolve().parents[2])!r})\n"
        "os.environ['BISTRO_UMFA'] = '1'\n"
        "def emit(**kw):\n"
        "    print('__BISTRO_PROBE_JSON__:' + json.dumps(kw))\n"
        "if not (hasattr(torch.backends, 'mps') and torch.backends.mps.is_available()):\n"
        "    emit(ok=False, reason='mps unavailable'); raise SystemExit(0)\n"
        "torch.manual_seed(0)\n"
        "d = torch.float16\n"
        "def rnd(*s): return torch.randn(*s, device='mps', dtype=d)\n"
        "q8, k2, v2 = rnd(1, 8, 1, 64), rnd(1, 2, 64, 64), rnd(1, 2, 64, 64)\n"
        "qp, kp, vp = rnd(1, 8, 128, 64), rnd(1, 2, 128, 64), rnd(1, 2, 128, 64)\n"
        "m = torch.zeros(1, 1, 128, 128, dtype=torch.bool, device='mps'); m[..., 112:] = True\n"
        "cases = {\n"
        "  'decode-gqa': (q8, k2, v2, dict(is_causal=False, enable_gqa=True)),\n"
        "  'prefill-causal': (qp, kp, vp, dict(is_causal=True, enable_gqa=True)),\n"
        "  'left-padded': (qp, kp, vp, dict(attn_mask=m, enable_gqa=True)),\n"
        "}\n"
        "ref = {name: F.scaled_dot_product_attention(*args[:3], **args[3]) for name, args in cases.items()}\n"
        "torch.mps.synchronize()\n"
        "from bistro_local.kernels import mfa\n"
        "ext = mfa._load_extension()\n"
        "if ext is None or not ext.is_metal_available():\n"
        "    emit(ok=False, reason='extension or metal unavailable'); raise SystemExit(0)\n"
        "bad = {}\n"
        "for name, (q, k, v, kw) in cases.items():\n"
        "    out = ext.metal_scaled_dot_product_attention(q, k, v, **kw)\n"
        "    torch.mps.synchronize()\n"
        "    if not bool(torch.isfinite(out).all()):\n"
        "        bad[name] = 'non-finite'; continue\n"
        "    diff = (out.float() - ref[name].float()).abs()\n"
        "    denom = ref[name].float().abs().mean().clamp_min(1e-6)\n"
        "    rel, mx = float(diff.mean() / denom), float(diff.max())\n"
        "    if rel > 0.01 or mx > 0.25:\n"
        "        bad[name] = {'rel': round(rel, 5), 'max': round(mx, 4)}\n"
        "emit(ok=not bad, reason='mps smoke passed' if not bad else 'parity failed', failed=bad)\n"
    )
    return tuner.run_capability_probe(
        "umfa_mps_sdpa",
        probe_code,
        fingerprint=_probe_fingerprint(),
        timeout_s=timeout_s,
        cache=kc,
        force=force,
    )


def _cached_verdict() -> dict[str, Any] | None:
    """The fingerprinted child-probe verdict for this Torch/OS/build, or None."""
    if not is_built():
        return None
    from ..tuner import KernelCache

    return KernelCache().load_probe("umfa_mps_sdpa", _probe_fingerprint())


_PROBE_LOCK = threading.Lock()
_PROBE_THREAD: threading.Thread | None = None
_PROBE_STATE = "idle"        # idle | running | done
_PROBE_LAST: dict[str, Any] | None = None
_AVAILABLE: bool | None = None


def probe_async(*, cache=None, delay_s: float = 1.0) -> dict[str, Any]:
    """Start the isolated MPS check in a daemon thread, at most once per process.

    The check runs in a child process (an off-queue MPS trap kills only that
    child) and its verdict is cached under the Torch/OS/build fingerprint.
    A model load never runs it: it reads the cached verdict and waits for the
    next load if the check has not finished yet.
    """
    global _PROBE_THREAD, _PROBE_STATE
    import torch

    if _AVAILABLE:
        return {"state": "loaded", "verdict": _PROBE_LAST}
    if os.environ.get(OPT_IN, "probe") not in ("probe", "1"):
        return {"state": "disabled", "reason": f"{OPT_IN} disables Metal Flash Attention in this process"}
    if not is_built():
        return {"state": "missing", "reason": "UMFA extension is not built"}
    if not (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()):
        return {"state": "unavailable", "reason": "MPS is unavailable"}
    with _PROBE_LOCK:
        if _PROBE_THREAD is not None:
            return {"state": "done" if _PROBE_STATE == "done" else "running", "verdict": _PROBE_LAST}
        _PROBE_STATE = "running"

        def run():
            global _PROBE_STATE, _PROBE_LAST
            try:
                if delay_s:
                    time.sleep(delay_s)
                _PROBE_LAST = probe_safe(cache=cache)
            except Exception as exc:   # the thread must never take the worker down
                _PROBE_LAST = {"ok": False, "reason": f"{type(exc).__name__}: {exc}", "cached": False}
            finally:
                _PROBE_STATE = "done"

        _PROBE_THREAD = threading.Thread(target=run, daemon=True, name="bistro-umfa-probe")
        _PROBE_THREAD.start()
    return {"state": "started"}


def probe_progress() -> dict[str, Any]:
    """What the background check has done so far, without running anything."""
    with _PROBE_LOCK:
        thread, state, last = _PROBE_THREAD, _PROBE_STATE, _PROBE_LAST
    return {"state": state, "running": bool(thread is not None and thread.is_alive()), "verdict": last}


def probe_background_process(*, delay_s: float = 0.5) -> dict[str, Any]:
    """Start the isolated check from the idle host, which must not import torch.

    The child imports Torch, runs the same parity smoke test, and writes the
    fingerprinted verdict; the worker reads it when it starts. A valid cached
    verdict for this fingerprint means nothing is spawned.
    """
    if os.environ.get(OPT_IN, "probe") not in ("probe", "1"):
        return {"state": "disabled", "reason": f"{OPT_IN} disables Metal Flash Attention in this process"}
    if not is_built():
        return {"state": "missing", "reason": "UMFA extension is not built"}
    if _cached_verdict() is not None:
        return {"state": "cached", "reason": "A verdict for this Torch/OS/build already exists"}
    import subprocess

    repo, local = str(REPO_ROOT), str(REPO_ROOT / "local_mlx")
    code = (
        "import sys, time\n"
        f"sys.path[:0] = [{local!r}, {repo!r}]\n"
        f"time.sleep({float(delay_s)})\n"
        "from bistro_local.kernels import mfa\n"
        "mfa.probe_safe()\n"
    )
    env = dict(os.environ)
    parts = [p for p in (local, repo, env.get("PYTHONPATH", "")) if p]
    env["PYTHONPATH"] = os.pathsep.join(parts)
    subprocess.Popen([sys.executable, "-B", "-c", code], cwd=repo, env=env,
                     stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                     start_new_session=True)
    return {"state": "started"}


def is_available() -> bool:
    """Whether the umfa* attention implementations can run in this process.

    Never runs the child probe: `probe` mode reads the cached verdict (started
    at app start by `probe_async`), so a person's load or first token never
    waits on it. `BISTRO_UMFA=1` is an explicit opt-in that skips the gate.
    """
    global _AVAILABLE
    import torch

    if _AVAILABLE is not None:
        return _AVAILABLE
    mode = os.environ.get(OPT_IN, "probe")
    if mode == "probe":
        verdict = _cached_verdict()
        if verdict is None:
            progress = probe_progress()
            if progress["running"]:
                # The background check owns the answer; do not cache a "no"
                # that would outlive it in this process.
                return False
            _AVAILABLE = False
            _note_once("probe-pending", "Metal Flash Attention is built; its isolated Metal check has not "
                       "finished on this Torch build yet. The next model load uses it once the check passes.")
            return False
        if not verdict.get("ok"):
            _AVAILABLE = False
            _note_once("probe-fail", f"Metal Flash Attention disabled by its isolated check ({verdict.get('reason', 'failed')})")
            return False
    elif mode != "1":
        if is_built():
            _note_once("opt-in", "Metal Flash Attention is built but not loaded. Its process-wide SDPA override "
                       f"requires an opt-in ({OPT_IN}=probe runs the isolated MPS check).")
        return False
    if not (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()):
        return False
    ext = _load_extension()
    if ext is None:
        return False
    try:
        _AVAILABLE = bool(ext.is_metal_available())
    except Exception:
        _AVAILABLE = False
    return _AVAILABLE


def status() -> dict[str, Any]:
    """Describe the current candidate without loading or probing the extension."""
    with _LOCK:
        ext, load_error, runtime_error = _EXT, _LOAD_ERROR, _RUNTIME_ERROR
    built = is_built()
    ver = None
    metal_ok = None
    if ext is not None:
        try:
            ver = tuple(ext.get_version())
        except Exception:
            ver = None
        try:
            metal_ok = bool(ext.is_metal_available())
        except Exception:
            metal_ok = False
    mode = os.environ.get(OPT_IN, "probe")
    verdict = None
    if built and ext is None:
        from ..tuner import KernelCache

        verdict = KernelCache().load_probe("umfa_mps_sdpa", _probe_fingerprint())
    if ext is not None:
        state, reason = ("loaded", "The extension is loaded in this process") if metal_ok else (
            "unavailable", "The loaded extension did not report an available Metal device")
    elif load_error:
        state, reason = "load_failed", load_error
    elif not built:
        state, reason = "missing", "The local Swift and PyTorch extension build is absent"
    elif mode == "1":
        state, reason = "not_loaded", "The extension is built and explicitly opted in"
    elif mode == "probe":
        progress = probe_progress()
        if verdict and verdict.get("ok"):
            state, reason = "ready", "Passed the isolated Metal check on this Torch build; it loads with the next model."
        elif verdict and verdict.get("crashed") and verdict.get("signal") == "SIGTRAP":
            state, reason = "unavailable", "Its attention override hit an MPS stream trap on this Torch build."
        elif verdict and not verdict.get("timed_out"):
            state, reason = "unavailable", "It failed its isolated Metal check on this Torch build."
        elif verdict:
            state, reason = "unavailable", "Its isolated Metal check timed out on this Torch build."
        elif progress["running"]:
            state, reason = "checking", "Its isolated Metal check is running in the background."
        else:
            state, reason = "pending", "Its isolated Metal check has not run yet on this Torch build."
    else:
        state, reason = "disabled", "Off by default. It hasn’t been checked on this Torch build."
        if verdict and verdict.get("ok"):
            reason = "Off by default. It passed the isolated check on this Torch build."
        elif verdict and verdict.get("crashed") and verdict.get("signal") == "SIGTRAP":
            reason = "Off by default. Its attention override hit an MPS stream trap on this Torch build."
        elif verdict and not verdict.get("timed_out"):
            reason = "Off by default. It failed its isolated check on this Torch build."
        elif verdict:
            reason = "Off by default. Its isolated check timed out on this Torch build."
    return {
        "label": "Metal Flash Attention",
        "state": state, "reason": reason,
        "mode": mode,
        "probe_state": probe_progress()["state"] if built and ext is None else None,
        "probe_detail": f"{verdict['fingerprint']} · {verdict.get('reason', '')}" if verdict else None,
        "probe_ok": bool(verdict.get("ok")) if verdict else None,
        "built": built,
        "loaded": ext is not None,
        "metal_available": metal_ok,
        "mps_available": bool(getattr(getattr(sys.modules.get("torch"), "mps", None), "is_available", lambda: False)()),
        "version": ver,
        "load_error": load_error or None,
        "runtime_error": runtime_error or None,
    }


def _can_use_umfa(query: torch.Tensor, key: torch.Tensor, value: torch.Tensor) -> bool:
    import torch

    return (
        query.device.type == "mps"
        and key.device.type == "mps"
        and value.device.type == "mps"
        and query.dim() == 4
        and query.dtype in (torch.float16, torch.bfloat16, torch.float32)
        and is_available()
    )


def _call_umfa(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    *,
    attn_mask: torch.Tensor | None = None,
    dropout_p: float = 0.0,
    is_causal: bool = False,
    scale: float | None = None,
    precision: str | None = None,
) -> torch.Tensor:
    import torch

    global _RUNTIME_ERROR
    ext = _load_extension()
    if ext is None:
        raise RuntimeError(f"UMFA extension not loaded: {_LOAD_ERROR}")
    # No host sync on entry: the encode below joins PyTorch's active MPS
    # command buffer, so it is ordered after every producer op already on the
    # stream. `torch.mps.synchronize()` here made each attention call wait for
    # the whole pipeline.
    q = query.contiguous()
    k = key.contiguous()
    v = value.contiguous()
    gqa = k.shape[1] != q.shape[1]
    if precision in ("int8", "int4"):
        # Quantized path requires matching head counts and no custom additive mask
        if gqa and q.shape[1] % k.shape[1] == 0:
            rep = q.shape[1] // k.shape[1]
            k = k.repeat_interleave(rep, dim=1).contiguous()
            v = v.repeat_interleave(rep, dim=1).contiguous()
        if attn_mask is not None:
            raise RuntimeError("UMFA quantized attention does not accept an explicit attention_mask")
        out = ext.quantized_scaled_dot_product_attention(
            q, k, v, precision=precision, is_causal=bool(is_causal), scale=scale
        )
    else:
        mask = attn_mask.contiguous() if attn_mask is not None else None
        out = ext.metal_scaled_dot_product_attention(
            q, k, v, attn_mask=mask, dropout_p=float(dropout_p),
            is_causal=bool(is_causal), scale=scale, enable_gqa=gqa,
        )
    if os.environ.get("BISTRO_UMFA_NAN_CHECK") == "1" and not torch.isfinite(out).all():
        raise RuntimeError("UMFA returned non-finite output")
    return out


def _make_attention_fn(name: str, precision: str | None):
    def _attn(module, query, key, value, attention_mask, dropout=0.0, scaling=None, softcap=None, s_aux=None, **kwargs):
        from .. import attention

        # If a K1 fused compressed cache layer is attached, honor it directly
        layer = getattr(key, "_bistro_fused_layer", None)
        if layer is not None and softcap is None and s_aux is None and not kwargs.get("output_attentions"):
            causal = bool(getattr(module, "is_causal", True))
            out = layer.attend(query, attention_mask=attention_mask, scaling=scaling, is_causal=causal, **kwargs)
            return out.transpose(1, 2).contiguous(), None

        want_w = bool(kwargs.get("output_attentions"))
        mask = attention_mask
        if mask is not None and mask.shape[-1] != key.shape[-2]:
            mask = mask[..., : key.shape[-2]]
        causal = mask is None and query.shape[2] > 1 and getattr(module, "is_causal", True)

        if softcap is None and s_aux is None and not want_w and _can_use_umfa(query, key, value):
            try:
                out = _call_umfa(
                    query, key, value, attn_mask=mask,
                    dropout_p=dropout if module.training else 0.0,
                    is_causal=causal, scale=scaling, precision=precision,
                )
                attention.STATS[name] = attention.STATS.get(name, 0) + 1
                return out.transpose(1, 2).contiguous(), None
            except Exception as exc:
                global _RUNTIME_ERROR
                _RUNTIME_ERROR = f"{type(exc).__name__}: {str(exc)[:180]}"
                attention.STATS["fallback"] += 1
                _note_once(f"{name}:{type(module).__name__}", f"{name} fell back in {type(module).__name__} ({_RUNTIME_ERROR})")

        out, w = attention.exact(
            query, key, value, mask=mask, scale=scaling, causal=causal, softcap=softcap,
            sinks=s_aux, dropout=dropout, training=module.training, return_weights=want_w,
        )
        attention.STATS["exact"] += 1
        return out.transpose(1, 2).contiguous(), w

    _attn.__name__ = f"{name}_attention"
    return _attn


umfa_attention = _make_attention_fn("umfa", None)
umfa_int8_attention = _make_attention_fn("umfa_int8", "int8")
umfa_int4_attention = _make_attention_fn("umfa_int4", "int4")

IMPLEMENTATIONS = {
    "umfa": umfa_attention,
    "umfa_int8": umfa_int8_attention,
    "umfa_int4": umfa_int4_attention,
}
