"""The frame's light data (host side; 2026-11-19 rebuild): the one-line telemetry. (Activity comes from the
`activity` state topic, which the page reads directly.)

One sampler (macmon.MON) feeds both the compact line and the full monitor, so a number never disagrees between them:
``mac_cpu`` is whole-Mac CPU (P and E cores weighted by count) and ``app_cpu`` is Bistro's own processes, each
labelled where it appears. The model is named by its folder or repo name plus its quantization, never by a path.
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

from .rpc import rpc


def mac_cpu(c: dict) -> float:
    """Whole-Mac CPU %, the same figure in the line and the monitor (macmon's total_pct, the mean over every core)."""
    if c.get("total_pct") is not None:
        return c["total_pct"]
    from .macmon import N_E, N_P
    if N_P + N_E:
        return (c.get("p_pct", 0) * N_P + c.get("e_pct", 0) * N_E) / (N_P + N_E)
    per = c.get("per") or []
    return sum(per) / max(1, len(per))


def _quant_label(repo: str, status: dict) -> str:
    """'mlx-6bit', 'mlx-mxfp4', 'q4_k_m' … from what the engine reports, else from the folder's config."""
    for k in ("quant_label", "precision_label", "quant"):
        v = status.get(k)
        if isinstance(v, str) and v and v not in ("none", "keep", "auto"):
            return v
    p = Path(repo)
    if not p.is_dir():
        return ""
    try:
        cfg = json.loads((p / "config.json").read_text())
    except (OSError, ValueError):
        return ""
    q = cfg.get("quantization") or {}
    if isinstance(q, dict) and q.get("bits"):
        mode = q.get("mode") or "affine"
        return f"mlx-{q['bits']}bit" if mode == "affine" else f"mlx-{mode}"
    qc = cfg.get("quantization_config") or {}
    if isinstance(qc, dict) and qc.get("quant_method"):
        bits = qc.get("bits") or qc.get("w_bit") or ""
        return f"{qc['quant_method']}{'-' + str(bits) + 'bit' if bits else ''}"
    return ""


def short_name(repo: str) -> str:
    repo = (repo or "").rstrip("/")
    if not repo:
        return ""
    for pre in ("openrouter:", "openai:", "anthropic:", "ollama:"):
        if repo.startswith(pre):
            return repo
    return repo.rsplit("/", 1)[-1]


_DTYPE = {"bfloat16": "bf16", "float16": "fp16", "float32": "fp32"}


def _status() -> dict:
    """What is loaded: the engine's receipt when it made the load, else the state files the worker already writes."""
    try:
        from .engine.state import read as engine_state   # Sol, engine/state.py
        st = engine_state()
        if st.get("loaded") and st.get("repo"):
            quant, prec, name = str(st.get("quantization") or ""), str(st.get("precision") or ""), st.get("name") or ""
            q_clean = quant.removeprefix("auto_") if quant not in ("", "none", "keep", "auto") else ""
            label = q_clean or _DTYPE.get(prec) or ("" if prec in ("", "none", "keep", "auto") else prec)
            if label and label.lower() in name.lower():   # a quantized load carries its scheme in the name (short_name)
                label = ""
            runtime = (st.get('remote') or {}).get('label') or st.get('backend') or ''
            return {"repo": st["repo"], "name": name, "runtime": runtime, "status": "loaded",
                    "phase": "ready", "quant_label": label}
    except Exception:   # noqa: BLE001
        pass
    from .workspace import runtime_state
    return runtime_state() or {}


_BACKEND = {"mlx": "MLX", "torch": "PyTorch", "torch · MPS": "PyTorch · MPS", "torch · CPU": "PyTorch · CPU",
            "torch-mps": "PyTorch · MPS", "torch-cpu": "PyTorch · CPU", "torch-cuda": "PyTorch · CUDA",
            "llama.cpp": "llama.cpp", "llama": "llama.cpp", "gguf": "llama.cpp", "native": "MLX · multimodal",
            "remote": "Remote API", "openrouter": "OpenRouter", "openrouter API": "OpenRouter"}


@rpc("frame.telemetry", where="host")
def telemetry() -> dict:
    """Everything the one-line telemetry shows, as numbers and short strings."""
    from . import macmon
    s, _ = macmon.MON.snapshot()
    m, c, g = (s.get(k) or {} for k in ("mem", "cpu", "gpu"))
    app = s.get("app") or macmon.app_usage(s.get("processes") or [], s.get("scope") or {})
    st = _status()
    repo = st.get("repo") or ""
    raw = str(st.get("runtime") or st.get("backend") or "") if repo else ""
    used, tot = float(m.get("used_gb", 0) or 0), float(m.get("total_gb", 0) or 0)
    return {
        "chip": macmon.CHIP,
        "mac_cpu": round(mac_cpu(c), 1),
        "p_cpu": round(c.get("p_pct", 0), 1), "e_cpu": round(c.get("e_pct", 0), 1),
        "app_cpu": round(app.get("cpu_pct", 0), 1) if app.get("cpu_ready") else None,
        "gpu": round(g.get("util_pct", 0), 1) if g else None,
        "ram_used": round(used, 2), "ram_total": round(tot, 1),
        "app_mb": round(app.get("footprint_gb", 0) * 1024) if app.get("known_count") else None,
        "swap_gb": round(float(m.get("swap_used_gb", 0) or 0), 2),
        "pressure": m.get("pressure", ""),
        "backend": _BACKEND.get(raw, raw),
        "model": {"repo": repo, "name": st.get("name") or short_name(repo),
                  "quant": "" if not repo else st.get("quant_label", "") if st.get("name") else _quant_label(repo, st),
                  "status": st.get("status") or ("loaded" if repo else ""), "phase": st.get("phase") or ""},
        "stats": st.get("stats") or "",
        "t": time.time(),
    }
