"""Local registry for model architectures that the installed `mlx-lm` package does not yet ship.

Each `<model_type>.py` module lives here until upstream `mlx-lm` includes it. `install(config)` binds
`mlx_lm.models.<name>` in `sys.modules` ONLY when `mlx_lm` itself lacks that module, so an upstream
update automatically takes precedence. `has_model(model_type)` inspects this directory on disk with
zero framework imports so the idle host can route unquantized checkpoints cleanly.
"""
from __future__ import annotations

import importlib
import importlib.util
from pathlib import Path
import re
import sys

_ROOT = Path(__file__).resolve().parent


def _normalize(model_type: object) -> str:
    if not isinstance(model_type, str):
        return ""
    name = model_type.strip().replace("-", "_")
    return name if name and re.fullmatch(r"[A-Za-z0-9_]+", name) else ""


def has_model(model_type: object) -> bool:
    """True when this registry contains an implementation for `model_type` (disk check only, no imports)."""
    name = _normalize(model_type)
    if not name:
        return False
    return (_ROOT / f"{name}.py").is_file() or (_ROOT / name / "__init__.py").is_file()


def _resolve_model_type(config: dict | None, lm_utils) -> str:
    cfg = dict(config or {})
    model_type = str(cfg.get("model_type") or "").strip()
    if not model_type:
        return ""
    architectures = cfg.get("architectures") or ()
    if isinstance(architectures, str):
        architectures = (architectures,)
    arch_map = getattr(lm_utils, "MODEL_ARCHITECTURE_REMAPPING", {})
    for arch in architectures:
        remapped = arch_map.get((model_type, arch))
        if remapped is not None:
            return _normalize(remapped)
    remap = getattr(lm_utils, "MODEL_REMAPPING", {})
    return _normalize(remap.get(model_type, model_type))


def register(model_type: str) -> bool:
    """Register `mlx_lm.models.<model_type>` from `bistro_local.mlx_models` iff upstream lacks it."""
    name = _normalize(model_type)
    if not name or not has_model(name):
        return False
    full_name = f"mlx_lm.models.{name}"
    if full_name in sys.modules:
        return False
    if importlib.util.find_spec(full_name) is not None:
        return False
    lm_models = importlib.import_module("mlx_lm.models")
    mod = importlib.import_module(f"{__name__}.{name}")
    sys.modules[full_name] = mod
    setattr(lm_models, name, mod)
    return True


def install(config: dict | None = None) -> bool:
    """Inspect `config` (or config dict) and register any missing `mlx_lm.models.*` implementation."""
    if not isinstance(config, dict):
        return False
    import mlx_lm.utils as lm_utils

    name = _resolve_model_type(config, lm_utils)
    return register(name) if name else False
