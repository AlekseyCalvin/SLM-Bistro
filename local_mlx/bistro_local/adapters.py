"""Universal PEFT adapter inspection, attachment, mixing, and MLX float32 delta merging.

Supports every tuner type in the installed `peft` package (all 45 PeftTypes in
PEFT 0.21.2), plus `mlx-lm` LoRA/DoRA adapters and Bistro structured adapters
(`gpart`, `gaws`, `gaws_d`):

- `inspect(path_or_repo, token=None)` -> `{type, label, peft_type, format, rank,
  alpha, targets, base_model, mergeable, mlx_mode, variant, note, path}`
  Host-safe when inspecting local folders (imports no torch/mlx/peft).
- `attach(model, backend, adapters, method="linear", *, merge=False, ...)`
  - On `torch*`: loads and mixes via PEFT itself (`add_weighted_adapter` where
    supported, exact float32 delta composition for any other mergeable tuner or
    cross-type mix), or attaches prompt/routing tuners directly.
  - On `mlx*`: merges every weight-delta PEFT type into MLX weights by computing
    the exact float32 delta through PEFT on a lightweight CPU mirror of only the
    targeted modules (supporting quantized MLX layers too), and returns a clear
    backend note for prompt/routing types that require Torch.
"""
from __future__ import annotations

import copy
import json
import math
import os
import re
from pathlib import Path
from typing import Any

# ─────────────────────────────────────────────────────────────────────────────
# Canonical PEFT type metadata (host-safe, no heavy imports)
# ─────────────────────────────────────────────────────────────────────────────

# Prompt / virtual-token / dynamic-routing types whose effect is NOT a static weight delta
PROMPT_LEARNING_TYPES: frozenset[str] = frozenset({
    "PROMPT_TUNING",
    "MULTITASK_PROMPT_TUNING",
    "P_TUNING",
    "PREFIX_TUNING",
    "CPT",
    "CARTRIDGE",
})

NON_MERGEABLE_TYPES: frozenset[str] = PROMPT_LEARNING_TYPES | frozenset({
    "ADAPTION_PROMPT",
    "POLY",
    "XLORA",
    "LILY",
    "SHADOW",
})

# Types supporting PEFT's built-in `add_weighted_adapter` directly
PEFT_WEIGHTED_MIX_TYPES: frozenset[str] = frozenset({
    "LORA",
    "ADALORA",
    "IA3",
})

PEFT_LABELS: dict[str, str] = {
    "LORA": "LoRA",
    "ADALORA": "AdaLoRA",
    "ADAMSS": "AdaMSS",
    "ADAPTION_PROMPT": "Adaption Prompt",
    "BEFT": "BeFT",
    "BOFT": "BOFT",
    "C3A": "C3A",
    "CARTRIDGE": "Cartridge",
    "CPT": "CPT (Context Prompt)",
    "DEFT": "DeFT",
    "DELORA": "DeLoRA",
    "FOURIERFT": "FourierFT",
    "FROD": "FRoD",
    "GLORA": "GLoRA",
    "GRALORA": "GraLoRA",
    "HIRA": "HiRA",
    "HRA": "HRA",
    "IA3": "IA³",
    "LILY": "Lily",
    "LN_TUNING": "LN Tuning",
    "LOHA": "LoHa",
    "LOKR": "LoKr",
    "MISS": "MiSS · Bone",
    "MULTITASK_PROMPT_TUNING": "Multitask Prompt Tuning",
    "OFT": "OFT",
    "OSF": "OSF",
    "PEANUT": "Peanut",
    "POLY": "Poly",
    "PREFIX_TUNING": "Prefix Tuning",
    "PROMPT_TUNING": "Prompt Tuning",
    "PSOFT": "PSOFT",
    "PVERA": "PVeRA",
    "P_TUNING": "P-Tuning",
    "RANDLORA": "RandLoRA",
    "ROAD": "Road",
    "SHADOW": "Shadow",
    "SHIRA": "SHiRA",
    "SUPERTUNING": "Supertuning",
    "TINYLORA": "TinyLoRA",
    "TRAINABLE_TOKENS": "Trainable Tokens",
    "UNILORA": "UniLoRA",
    "VBLORA": "VBLoRA",
    "VERA": "VeRA",
    "WAVEFT": "WaveFT",
    "XLORA": "X-LoRA",
}


def all_peft_types() -> list[str]:
    """Return every PeftType enum name available in the installed `peft` package."""
    try:
        import peft
        return [t.value for t in peft.PeftType]
    except Exception:
        return sorted(PEFT_LABELS.keys())


def is_mergeable_type(peft_type: str, cfg: dict | None = None) -> bool:
    pt = str(peft_type or "").upper()
    if pt in NON_MERGEABLE_TYPES:
        return False
    if pt == "BEFT":
        # BeFT modifies bias vectors; mergeable only when base layer has bias
        return True
    return True


def _clean_path(ref: str) -> str:
    s = str(ref or "").strip()
    if len(s) > 1 and s[0] == s[-1] and s[0] in "'\"":
        s = s[1:-1]
    if s.startswith("file://"):
        import urllib.parse
        s = urllib.parse.unquote(s[7:])
    s = s.replace("\\ ", " ")
    return os.path.expanduser(s) if s.startswith("~") else s


def _latest_checkpoint_dir(d: Path) -> Path | None:
    cks = [c for c in d.glob("checkpoint-*") if c.is_dir() and c.name.split("-")[-1].isdigit()]
    return max(cks, key=lambda c: int(c.name.split("-")[-1])) if cks else None


def _resolve_local_or_hub(ref: str, token: str | None = None) -> tuple[str, str, bool]:
    """Return `(resolved_ref, subfolder, is_local)` without downloading weights."""
    raw = _clean_path(ref)
    sub = ""
    if "::" in raw:
        raw, sub = [p.strip() for p in raw.split("::", 1)]
    p = Path(raw)
    if p.is_file() and p.name in ("adapter_config.json", "bistro_adapter.json", "adapter_model.safetensors", "adapter_model.bin", "adapters.safetensors"):
        p = p.parent
    if p.is_dir():
        target = (p / sub) if sub else p
        if not (target / "adapter_config.json").is_file() and not (target / "bistro_adapter.json").is_file():
            ck = _latest_checkpoint_dir(target)
            if ck is not None:
                target = ck
        return str(target), "", True
    repo = raw.removeprefix("https://huggingface.co/").strip("/")
    return repo, sub, False


def _read_adapter_config(ref: str, token: str | None = None) -> tuple[dict, str, str]:
    """Read `(config_dict, format_kind, resolved_location)`."""
    loc, sub, is_local = _resolve_local_or_hub(ref, token=token)
    if is_local:
        d = Path(loc)
        if (d / "bistro_adapter.json").is_file():
            return json.loads((d / "bistro_adapter.json").read_text()), "bistro_structured", str(d)
        if (d / "adapter_config.json").is_file():
            cfg = json.loads((d / "adapter_config.json").read_text())
            fmt = "mlx" if ("lora_parameters" in cfg or "fine_tune_type" in cfg) else "peft"
            return cfg, fmt, str(d)
        raise FileNotFoundError(f"No adapter_config.json or bistro_adapter.json found in {d}")

    from huggingface_hub import HfApi, hf_hub_download

    tok = (token or os.environ.get("HF_TOKEN") or "").strip() or None
    if not sub:
        files = HfApi(token=tok).list_repo_files(loc, repo_type="model")
        if "bistro_adapter.json" in files:
            p = hf_hub_download(loc, "bistro_adapter.json", token=tok)
            return json.loads(Path(p).read_text()), "bistro_structured", loc
        if "adapter_config.json" not in files:
            cks = sorted(
                {n.split("/")[0] for n in files if n.startswith("checkpoint-")},
                key=lambda x: int(x.split("-")[-1]) if x.split("-")[-1].isdigit() else 0,
            )
            if cks:
                sub = cks[-1]
    fname = f"{sub}/adapter_config.json" if sub else "adapter_config.json"
    try:
        p = hf_hub_download(loc, fname, token=tok)
        cfg = json.loads(Path(p).read_text())
        fmt = "mlx" if ("lora_parameters" in cfg or "fine_tune_type" in cfg) else "peft"
        return cfg, fmt, (f"{loc}::{sub}" if sub else loc)
    except Exception:
        bname = f"{sub}/bistro_adapter.json" if sub else "bistro_adapter.json"
        p = hf_hub_download(loc, bname, token=tok)
        return json.loads(Path(p).read_text()), "bistro_structured", (f"{loc}::{sub}" if sub else loc)


def _extract_rank(cfg: dict, peft_type: str) -> int | None:
    for k in ("r", "init_r", "rank", "effective_rank", "oft_block_size", "boft_block_size",
              "block_size", "n_frequency", "num_virtual_tokens", "adapter_len", "num_ranks"):
        v = cfg.get(k)
        if isinstance(v, int) and v > 0:
            return v
    lp = cfg.get("lora_parameters")
    if isinstance(lp, dict) and isinstance(lp.get("rank"), int):
        return lp["rank"]
    return None


def _extract_alpha(cfg: dict) -> float | None:
    for k in ("lora_alpha", "alpha", "scale", "hra_alpha", "shadow_alpha", "c3a_alpha"):
        v = cfg.get(k)
        if isinstance(v, (int, float)):
            return float(v)
    lp = cfg.get("lora_parameters")
    if isinstance(lp, dict) and isinstance(lp.get("scale"), (int, float)):
        return float(lp["scale"])
    return None


def _extract_targets(cfg: dict) -> list[str] | str:
    tm = cfg.get("target_modules")
    if isinstance(tm, list):
        return [str(x) for x in tm]
    if isinstance(tm, str) and tm:
        return tm
    tp = cfg.get("target_parameters")
    if isinstance(tp, list):
        return [str(x) for x in tp]
    lp = cfg.get("lora_parameters")
    if isinstance(lp, dict) and isinstance(lp.get("keys"), list):
        return [str(x) for x in lp["keys"]]
    mods = cfg.get("modules")
    if isinstance(mods, list):
        return [str(x) for x in mods]
    return []


def inspect(path_or_repo: str, token: str | None = None) -> dict[str, Any]:
    """Inspect any local or Hub adapter and return structured metadata for the loader and deck.

    Returns:
      {type, label, peft_type, format, rank, alpha, targets, base_model,
       mergeable, mlx_mode, variant, note, path}
    """
    cfg, fmt, resolved = _read_adapter_config(path_or_repo, token=token)

    if fmt == "bistro_structured":
        m = str(cfg.get("method", "gpart")).lower()
        label = {"gpart": "GPart", "gaws": "GAWS", "gaws_d": "GAWS-D"}.get(m, m.upper())
        return {
            "type": m,
            "label": label,
            "peft_type": m.upper(),
            "format": fmt,
            "rank": cfg.get("d"),
            "alpha": None,
            "targets": _extract_targets(cfg),
            "base_model": str(cfg.get("base_model") or cfg.get("base_model_name_or_path") or ""),
            "mergeable": True,
            "mlx_mode": "torch_only",
            "variant": "",
            "note": f"{label} structured parameter-sharing adapter (runs on Torch).",
            "path": resolved,
        }

    if fmt == "mlx":
        ft = str(cfg.get("fine_tune_type", "lora")).lower()
        label = "MLX DoRA" if ft == "dora" else ("MLX LoRA" if ft == "lora" else f"MLX {ft}")
        return {
            "type": ft,
            "label": label,
            "peft_type": "MLX_" + ft.upper(),
            "format": fmt,
            "rank": _extract_rank(cfg, "LORA"),
            "alpha": _extract_alpha(cfg),
            "targets": _extract_targets(cfg),
            "base_model": str(cfg.get("model") or ""),
            "mergeable": True,
            "mlx_mode": "attach",
            "variant": ft if ft != "lora" else "",
            "note": "MLX adapter format; attaches directly or merges into MLX weights.",
            "path": resolved,
        }

    peft_type = str(cfg.get("peft_type") or "LORA").upper()
    canonical = peft_type.lower()
    variant = ""
    label = PEFT_LABELS.get(peft_type, peft_type.replace("_", " ").title())
    if peft_type == "LORA":
        if cfg.get("use_dora"):
            canonical, variant, label = "dora", "dora", "DoRA"
        elif cfg.get("use_rslora"):
            variant, label = "rslora", "rsLoRA"
        elif cfg.get("use_qalora"):
            variant, label = "qalora", "QA-LoRA"
        init_w = cfg.get("init_lora_weights")
        if isinstance(init_w, str) and init_w.lower() not in ("", "true"):
            variant = f"{variant}+{init_w}" if variant else init_w
            label = f"{label} ({init_w})"

    mergeable = is_mergeable_type(peft_type, cfg)
    if peft_type in PROMPT_LEARNING_TYPES:
        mlx_mode = "torch_only"
        note = f"{label} learns virtual prompt tokens; runs on Torch (MPS or CPU)."
    elif not mergeable:
        mlx_mode = "torch_only"
        note = f"{label} uses runtime routing or layer hooks; runs on Torch (MPS or CPU)."
    else:
        mlx_mode = "merge"
        note = f"{label} merges cleanly into weights (Torch or MLX via float32 delta)."

    return {
        "type": canonical,
        "label": label,
        "peft_type": peft_type,
        "format": fmt,
        "rank": _extract_rank(cfg, peft_type),
        "alpha": _extract_alpha(cfg),
        "targets": _extract_targets(cfg),
        "base_model": str(cfg.get("base_model_name_or_path") or ""),
        "mergeable": mergeable,
        "mlx_mode": mlx_mode,
        "variant": variant,
        "note": note,
        "path": resolved,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Normalizing adapter specifications
# ─────────────────────────────────────────────────────────────────────────────

def _normalize_adapter_list(adapters: Any) -> list[dict[str, Any]]:
    if not adapters:
        return []
    if isinstance(adapters, (str, Path)):
        return [{"path": str(adapters), "weight": 1.0}]
    if isinstance(adapters, dict):
        if "path" in adapters or "repo" in adapters:
            return [{"path": str(adapters.get("path") or adapters.get("repo")), "weight": float(adapters.get("weight", adapters.get("w", 1.0)))}]
        rows = [adapters[k] for k in sorted(adapters) if isinstance(adapters[k], dict)]
        return _normalize_adapter_list(rows)
    out = []
    for item in adapters:
        if isinstance(item, (str, Path)):
            p = str(item).strip()
            if p:
                out.append({"path": p, "weight": 1.0})
        elif isinstance(item, dict):
            p = str(item.get("path") or item.get("repo") or "").strip()
            if p:
                out.append({"path": p, "weight": float(item.get("weight", item.get("w", 1.0)))})
    return out


def _ensure_local_adapter_dir(ref: str, token: str | None = None) -> tuple[Path, dict[str, Any]]:
    """Download Hub adapter files (small) if remote; return `(local_dir, inspect_info)`."""
    info = inspect(ref, token=token)
    loc, sub, is_local = _resolve_local_or_hub(ref, token=token)
    if is_local:
        return Path(loc), info
    from huggingface_hub import snapshot_download

    tok = (token or os.environ.get("HF_TOKEN") or "").strip() or None
    if "::" in info["path"]:
        loc, sub = info["path"].split("::", 1)
    pats = [f"{sub}/*" if sub else "*"]
    snap = Path(snapshot_download(loc, allow_patterns=pats, token=tok))
    return (snap / sub if sub else snap), info


# ─────────────────────────────────────────────────────────────────────────────
# CPU Float32 PEFT Delta Computation (works for EVERY mergeable PEFT type!)
# ─────────────────────────────────────────────────────────────────────────────

def _load_adapter_tensors_cpu(adapter_dir: Path) -> dict[str, Any]:
    import torch
    st = adapter_dir / "adapter_model.safetensors"
    if st.is_file():
        from safetensors.torch import load_file
        return load_file(str(st), device="cpu")
    bn = adapter_dir / "adapter_model.bin"
    if bn.is_file():
        return torch.load(str(bn), map_location="cpu", weights_only=True)
    raise FileNotFoundError(f"No adapter_model.safetensors or adapter_model.bin in {adapter_dir}")


def _infer_adapter_target_paths(sd_keys: list[str]) -> set[str]:
    """Extract base module paths (relative to model root) touched by a PEFT adapter state dict."""
    paths: set[str] = set()
    # Known PEFT parameter markers that follow the targeted module path
    markers = (
        ".lora_", ".adalora_", ".ia3_", ".oft_", ".boft_", ".hada_", ".lokr_",
        ".vera_", ".pvera_", ".fourierft_", ".waveft_", ".hra_", ".miss_", ".bone_",
        ".c3a_", ".randlora_", ".road_", ".shira_", ".hira_", ".glora_", ".vblora_",
        ".unilora_", ".delora_", ".gralora_", ".tinylora_", ".psoft_", ".peanut_",
        ".osf_", ".adamss_", ".frod_", ".deft_", ".supertuning_", ".beft_",
        ".ln_tuning_", ".trainable_tokens_", ".modules_to_save.", ".original_module.", ".base_layer.",
    )
    for k in sd_keys:
        rel = k.removeprefix("base_model.model.")
        hit = None
        for m in markers:
            idx = rel.find(m)
            if idx > 0 and (hit is None or idx < hit):
                hit = idx
        if hit is not None:
            paths.add(rel[:hit])
        elif "." in rel:
            # Fallback for tuners saving `<module>.weight` / `<module>.bias` directly
            paths.add(rel.rsplit(".", 1)[0])
    return paths


def _resolve_touched_paths(adapter_dir: Path, sd_keys: list[str], available_paths: list[str] | tuple[str, ...] | set[str]) -> list[str]:
    """Resolve base module paths touched by an adapter in deterministic model order, with config `target_modules` fallback (e.g. UniLoRA)."""
    ordered = list(available_paths) if not isinstance(available_paths, set) else sorted(available_paths)
    inferred = _infer_adapter_target_paths(sd_keys)
    matched = [p for p in ordered if p in inferred]
    if matched:
        return matched
    cfg_path = adapter_dir / "adapter_config.json"
    if not cfg_path.is_file():
        return sorted(inferred)
    try:
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    except Exception:
        return sorted(inferred)
    tm = cfg.get("target_modules")
    if isinstance(tm, str):
        if tm == "all-linear":
            return ordered
        pat = re.compile(tm)
        return [p for p in ordered if pat.search(p)]
    if isinstance(tm, list) and tm:
        tset = set(str(x) for x in tm)
        return [p for p in ordered if p in tset or p.split(".")[-1] in tset]
    return sorted(inferred)


def _build_cpu_mirror_module(named_weights: dict[str, tuple[Any, Any | None, str]]):
    """Build a minimal `torch.nn.Module` hierarchy on CPU in float32 for only the targeted modules.

    `named_weights`: `{module_path: (weight_f32_tensor, bias_f32_or_None, kind)}` where
    `kind` is `"linear"` | `"embedding"` | `"norm"`.
    """
    import torch
    import torch.nn as nn

    class _NormShell(nn.Module):
        def __init__(self, w: torch.Tensor, b: torch.Tensor | None):
            super().__init__()
            self.weight = nn.Parameter(w.clone())
            if b is not None:
                self.bias = nn.Parameter(b.clone())

        def forward(self, x):
            return x * self.weight

    class _Cfg(dict):
        def __getattr__(self, k):
            try:
                return self[k]
            except KeyError as e:
                raise AttributeError(k) from e

        def to_dict(self):
            return dict(self)

    class _MirrorModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.config = _Cfg(model_type="custom", tie_word_embeddings=False)

        def forward(self, *a, **k):
            return None

        def prepare_inputs_for_generation(self, *a, **k):
            return {}

    root = _MirrorModel()
    for path, (w, b, kind) in named_weights.items():
        parts = path.split(".")
        cur: nn.Module = root
        for part in parts[:-1]:
            if not hasattr(cur, part):
                sub = nn.Module()
                cur.add_module(part, sub)
            cur = getattr(cur, part)
        leaf_name = parts[-1]
        if kind == "embedding":
            mod = nn.Embedding(w.shape[0], w.shape[1])
            with torch.no_grad():
                mod.weight.copy_(w)
        elif kind == "norm":
            mod = _NormShell(w, b)
        else:
            mod = nn.Linear(w.shape[1], w.shape[0], bias=(b is not None))
            with torch.no_grad():
                mod.weight.copy_(w)
                if b is not None:
                    mod.bias.copy_(b)
        cur.add_module(leaf_name, mod)
    return root


def compute_peft_deltas_cpu(
    adapter_dir: Path,
    base_weights: dict[str, tuple[Any, Any | None, str]],
) -> dict[str, tuple[Any, Any | None]]:
    """Compute exact float32 `(delta_weight, delta_bias_or_None)` per module path using PEFT on CPU.

    `base_weights`: `{hf_module_path: (torch_f32_weight, torch_f32_bias_or_None, kind)}`.
    Works for EVERY mergeable PEFT tuner (LoRA, DoRA, rsLoRA, AdaLoRA, LoHa, LoKr, OFT, BOFT,
    IA³, VeRA, PVeRA, FourierFT, WaveFT, LN_TUNING, HRA, MiSS/Bone, C3A, RandLoRA, Road, SHiRA,
    HiRA, GLoRA, VBLoRA, UniLoRA, DeLoRA, GraLoRA, TinyLoRA, PSOFT, Peanut, OSF, Adamss, FRoD,
    DeFT, Supertuning, TrainableTokens, BeFT).
    """
    import torch
    from peft import PeftModel

    sd = _load_adapter_tensors_cpu(adapter_dir)
    touched = _resolve_touched_paths(adapter_dir, list(sd.keys()), list(base_weights.keys()))
    subset = {k: base_weights[k] for k in touched if k in base_weights}
    if not subset:
        subset = dict(base_weights)

    mirror = _build_cpu_mirror_module(subset)
    # Snapshot float32 base tensors
    orig_w = {k: v[0].float().clone() for k, v in subset.items()}
    orig_b = {k: (v[1].float().clone() if v[1] is not None else None) for k, v in subset.items()}

    pm = PeftModel.from_pretrained(mirror, str(adapter_dir), is_trainable=False)
    merged = pm.merge_and_unload()

    deltas: dict[str, tuple[torch.Tensor, torch.Tensor | None]] = {}
    mods = dict(merged.named_modules())
    for path in subset:
        m = mods.get(path)
        if m is None or not hasattr(m, "weight"):
            continue
        dw = m.weight.detach().float() - orig_w[path]
        db = None
        if orig_b[path] is not None and getattr(m, "bias", None) is not None:
            db = m.bias.detach().float() - orig_b[path]
        if float(dw.abs().max()) > 0.0 or (db is not None and float(db.abs().max()) > 0.0):
            deltas[path] = (dw, db)
    return deltas


# ─────────────────────────────────────────────────────────────────────────────
# Torch Attachment & Multi-Adapter Mixing
# ─────────────────────────────────────────────────────────────────────────────

def _attach_torch(model, rows: list[dict[str, Any]], method: str, merge: bool, token: str | None) -> tuple[Any, dict[str, Any]]:
    import torch
    from peft import PeftModel

    # Unwrap any prior PeftModel cleanly
    if isinstance(model, PeftModel) and hasattr(model, "unload"):
        try:
            model = model.unload()
        except Exception:
            pass

    resolved = [_ensure_local_adapter_dir(r["path"], token=token) for r in rows]
    infos = [inf for _, inf in resolved]
    dirs = [d for d, _ in resolved]
    weights = [float(r["weight"]) for r in rows]

    # Bistro structured adapters (GPart / GAWS / GAWS-D)
    if any(inf["format"] == "bistro_structured" for inf in infos):
        if len(rows) > 1:
            raise ValueError("Structured adapters (GPart / GAWS) attach one at a time.")
        from bistro.structured_adapters import has_structured, load_structured, merge_structured, scale_structured, unwrap_structured
        if has_structured(model):
            unwrap_structured(model)
        load_structured(model, str(dirs[0]))
        if weights[0] != 1.0:
            scale_structured(model, weights[0])
        if merge:
            merge_structured(model)
        model.eval()
        return model, {"backend": "torch", "merged": merge, "adapters": infos, "method": method}

    # Check if all adapters are the same PEFT weighted-mix-capable type
    peft_types = [inf["peft_type"] for inf in infos]
    all_prompt = all(pt in PROMPT_LEARNING_TYPES for pt in peft_types)
    any_non_mergeable = any(not inf["mergeable"] for inf in infos)

    if len(dirs) == 1:
        pm = PeftModel.from_pretrained(model, str(dirs[0]), adapter_name="adapter_0", is_trainable=False)
        if weights[0] != 1.0 and peft_types[0] in PEFT_WEIGHTED_MIX_TYPES:
            try:
                pm.add_weighted_adapter(["adapter_0"], [weights[0]], "scaled_0", combination_type="linear")
                pm.set_adapter("scaled_0")
            except Exception:
                pm.set_adapter("adapter_0")
        elif weights[0] != 1.0 and infos[0]["mergeable"]:
            # Apply exact scaled delta via float32 CPU delta
            model = _apply_torch_delta_mix(model, dirs, weights)
            model.eval()
            return model, {"backend": "torch", "merged": True, "adapters": infos, "method": "delta_scale"}

        if merge and infos[0]["mergeable"]:
            merged = pm.merge_and_unload()
            merged.eval()
            return merged, {"backend": "torch", "merged": True, "adapters": infos, "method": method}
        pm.eval()
        return pm, {"backend": "torch", "merged": False, "adapters": infos, "method": method}

    # Multiple adapters:
    if any_non_mergeable:
        bad = [inf["label"] for inf in infos if not inf["mergeable"]]
        raise ValueError(f"Multiple-adapter mixing requires weight-delta adapters; cannot mix {', '.join(bad)}.")

    # Same PEFT weighted-mix type (LoRA, AdaLoRA, IA³) -> PEFT's own `add_weighted_adapter`
    if len(set(peft_types)) == 1 and peft_types[0] in PEFT_WEIGHTED_MIX_TYPES:
        pm = PeftModel.from_pretrained(model, str(dirs[0]), adapter_name="adapter_0", is_trainable=False)
        names = ["adapter_0"]
        for idx, d in enumerate(dirs[1:], 1):
            aname = f"adapter_{idx}"
            pm.load_adapter(str(d), adapter_name=aname, is_trainable=False)
            names.append(aname)
        eff_method = method or "linear"
        ranks = {inf.get("rank") for inf in infos if inf.get("rank") is not None}
        # PEFT's `linear` combination requires identical LoRA ranks; `cat` computes the exact
        # same linear sum (w1*dW1 + w2*dW2 + ...) across mixed ranks with zero approximation error.
        if eff_method == "linear" and peft_types[0] == "lora" and len(ranks) > 1:
            eff_method = "cat"
        mix_kw: dict[str, Any] = {
            "adapters": names,
            "weights": weights,
            "adapter_name": "bistro_mixed",
            "combination_type": eff_method,
        }
        if "ties" in eff_method or "dare" in eff_method:
            mix_kw["density"] = 0.5
        pm.add_weighted_adapter(**mix_kw)
        pm.set_adapter("bistro_mixed")
        if merge:
            merged = pm.merge_and_unload()
            merged.eval()
            return merged, {"backend": "torch", "merged": True, "adapters": infos, "method": eff_method}
        pm.eval()
        return pm, {"backend": "torch", "merged": False, "adapters": infos, "method": eff_method}

    # General multi-adapter or cross-type weight-delta mix (e.g. LoHa + LoKr, OFT + LoRA, etc.)
    model = _apply_torch_delta_mix(model, dirs, weights)
    model.eval()
    return model, {"backend": "torch", "merged": True, "adapters": infos, "method": "delta_mix"}


def _apply_torch_delta_mix(model, dirs: list[Path], weights: list[float]):
    import torch
    import torch.nn as nn

    # Collect touched module paths across all adapters (preserving model order)
    mods = dict(model.named_modules())
    avail = [p for p, m in mods.items() if p and hasattr(m, "weight")]
    touched_set: set[str] = set()
    for d in dirs:
        touched_set.update(_resolve_touched_paths(d, list(_load_adapter_tensors_cpu(d).keys()), avail))
    touched = [p for p in avail if p in touched_set]

    base_weights: dict[str, tuple[torch.Tensor, torch.Tensor | None, str]] = {}
    for path in touched:
        m = mods.get(path)
        if m is None or not hasattr(m, "weight"):
            continue
        kind = "embedding" if isinstance(m, nn.Embedding) else ("linear" if isinstance(m, nn.Linear) else "norm")
        w = m.weight.detach().to("cpu", dtype=torch.float32)
        b = m.bias.detach().to("cpu", dtype=torch.float32) if getattr(m, "bias", None) is not None else None
        base_weights[path] = (w, b, kind)

    accum_w: dict[str, torch.Tensor] = {}
    accum_b: dict[str, torch.Tensor] = {}
    for d, scale_w in zip(dirs, weights):
        deltas = compute_peft_deltas_cpu(d, base_weights)
        for path, (dw, db) in deltas.items():
            accum_w[path] = accum_w[path] + scale_w * dw if path in accum_w else scale_w * dw
            if db is not None:
                accum_b[path] = accum_b[path] + scale_w * db if path in accum_b else scale_w * db

    with torch.no_grad():
        for path, dw in accum_w.items():
            m = mods[path]
            new_w = m.weight.detach().float() + dw.to(device=m.weight.device, dtype=torch.float32)
            m.weight.copy_(new_w.to(dtype=m.weight.dtype))
            if path in accum_b and getattr(m, "bias", None) is not None:
                new_b = m.bias.detach().float() + accum_b[path].to(device=m.bias.device, dtype=torch.float32)
                m.bias.copy_(new_b.to(dtype=m.bias.dtype))
    return model


# ─────────────────────────────────────────────────────────────────────────────
# MLX Attachment & Float32 PEFT Delta Merge (EVERY weight-delta PEFT type!)
# ─────────────────────────────────────────────────────────────────────────────

def _mlx_module_map(model) -> tuple[dict[str, Any], str]:
    """Return `{dot_path: mlx_module}` and the layers prefix (e.g. `'model.layers'`)."""
    mods: dict[str, Any] = {}
    for name, mod in model.named_modules():
        if name and hasattr(mod, "weight"):
            mods[name] = mod
    pre = ""
    for m in mods:
        hit = re.match(r"(.*?\blayers)\.\d+\.", m)
        if hit:
            pre = hit.group(1)
            break
    return mods, pre


def _match_mlx_path(hf_rel: str, mlx_mods: dict[str, Any], pre: str) -> str | None:
    if hf_rel in mlx_mods:
        return hf_rel
    hit = re.search(r"\blayers\.(\d+)\.(.+)$", hf_rel)
    if hit and pre:
        cand = f"{pre}.{hit.group(1)}.{hit.group(2)}"
        if cand in mlx_mods:
            return cand
    tail = hf_rel.split(".")[-1]
    if not hit:
        cands = [m for m in mlx_mods if (m == tail or m.endswith("." + tail)) and "layers." not in m]
        if len(cands) == 1:
            return cands[0]
    return None


def _mlx_weight_to_torch_f32(mod) -> tuple[Any, Any | None, str, dict | None]:
    """Extract `(weight_f32, bias_f32_or_None, kind, quant_meta_or_None)` from an MLX module."""
    import mlx.core as mx
    import mlx.nn as nn
    import numpy as np
    import torch

    qmeta = None
    if isinstance(mod, (nn.QuantizedLinear, nn.QuantizedEmbedding)):
        qmeta = {
            "bits": mod.bits,
            "group_size": mod.group_size,
            "mode": getattr(mod, "mode", "affine"),
            "orig_dtype": mod.scales.dtype,
        }
        w_mx = mx.dequantize(
            mod.weight, mod.scales, getattr(mod, "biases", None),
            group_size=mod.group_size, bits=mod.bits, mode=qmeta["mode"],
        ).astype(mx.float32)
    else:
        w_mx = mod.weight.astype(mx.float32)
    mx.eval(w_mx)
    w_pt = torch.from_numpy(np.array(w_mx, copy=True))

    b_pt = None
    if getattr(mod, "bias", None) is not None:
        b_mx = mod.bias.astype(mx.float32)
        mx.eval(b_mx)
        b_pt = torch.from_numpy(np.array(b_mx, copy=True))

    if isinstance(mod, (nn.Embedding, nn.QuantizedEmbedding)):
        kind = "embedding"
    elif w_pt.ndim == 1:
        kind = "norm"
    else:
        kind = "linear"
    return w_pt, b_pt, kind, qmeta


def _write_mlx_weight_with_delta(mod, dw_pt, db_pt, qmeta: dict | None) -> None:
    import mlx.core as mx
    import mlx.nn as nn
    import numpy as np

    dw_mx = mx.array(dw_pt.detach().cpu().numpy(), dtype=mx.float32)
    if qmeta is not None:
        w_f32 = mx.dequantize(
            mod.weight, mod.scales, getattr(mod, "biases", None),
            group_size=qmeta["group_size"], bits=qmeta["bits"], mode=qmeta["mode"],
        ).astype(mx.float32)
        w_new = (w_f32 + dw_mx).astype(qmeta["orig_dtype"])
        q_out = mx.quantize(w_new, group_size=qmeta["group_size"], bits=qmeta["bits"], mode=qmeta["mode"])
        if len(q_out) == 3:
            mod.weight, mod.scales, mod.biases = q_out
        else:
            mod.weight, mod.scales = q_out
        mx.eval(mod.weight, mod.scales)
    else:
        orig_dt = mod.weight.dtype
        mod.weight = (mod.weight.astype(mx.float32) + dw_mx).astype(orig_dt)
        mx.eval(mod.weight)

    if db_pt is not None and getattr(mod, "bias", None) is not None:
        db_mx = mx.array(db_pt.detach().cpu().numpy(), dtype=mx.float32)
        b_dt = mod.bias.dtype
        mod.bias = (mod.bias.astype(mx.float32) + db_mx).astype(b_dt)
        mx.eval(mod.bias)


def _attach_mlx(model, rows: list[dict[str, Any]], method: str, merge: bool, token: str | None) -> tuple[Any, dict[str, Any]]:
    resolved = [_ensure_local_adapter_dir(r["path"], token=token) for r in rows]
    infos = [inf for _, inf in resolved]
    dirs = [d for d, _ in resolved]
    weights = [float(r["weight"]) for r in rows]

    # Reject non-mergeable / prompt-learning / structured adapters cleanly with guidance
    torch_only = [inf for inf in infos if inf["mlx_mode"] == "torch_only"]
    if torch_only:
        names = ", ".join(inf["label"] for inf in torch_only)
        raise ValueError(f"{names} runs on Torch (MPS or CPU) rather than MLX; switch Backend to Torch to load it.")

    # Fast path: single unweighted mlx-lm adapter when not merging
    if len(dirs) == 1 and weights[0] == 1.0 and infos[0]["format"] == "mlx" and not merge:
        from mlx_lm.tuner.utils import load_adapters
        model = load_adapters(model, str(dirs[0]))
        return model, {"backend": "mlx", "merged": False, "adapters": infos, "method": method}

    # Merge every PEFT / MLX weight-delta adapter directly into MLX weights in float32
    import mlx.core as mx
    import numpy as np
    import torch

    mlx_mods, pre = _mlx_module_map(model)
    accum_w: dict[str, torch.Tensor] = {}
    accum_b: dict[str, torch.Tensor] = {}
    qmetas: dict[str, dict | None] = {}
    merged_modules = 0

    for d, inf, scale_w in zip(dirs, infos, weights):
        if inf["format"] == "mlx":
            cfg = json.loads((d / "adapter_config.json").read_text())
            scale = float((cfg.get("lora_parameters") or {}).get("scale", 1.0)) * scale_w
            t = mx.load(str(d / "adapters.safetensors"))
            for k, a in t.items():
                if not k.endswith(".lora_a"):
                    continue
                mpath = k[: -len(".lora_a")]
                if mpath not in mlx_mods or (mpath + ".lora_b") not in t:
                    continue
                # mlx-lm stores lora_a as (in, r), lora_b as (r, out); delta W (out, in) = scale * (lora_a @ lora_b).T
                delta_mx = (scale * (a.astype(mx.float32) @ t[mpath + ".lora_b"].astype(mx.float32))).T
                mx.eval(delta_mx)
                dw = torch.from_numpy(np.array(delta_mx, copy=True))
                accum_w[mpath] = accum_w[mpath] + dw if mpath in accum_w else dw
                if mpath not in qmetas:
                    _, _, _, qmetas[mpath] = _mlx_weight_to_torch_f32(mlx_mods[mpath])
            continue

        # PEFT adapter (ANY mergeable PEFT type: LoRA/DoRA/rsLoRA/PiSSA/OLoRA, LoHa, LoKr,
        # OFT, BOFT, IA³, AdaLoRA, VeRA, FourierFT, LN_TUNING, HRA, MiSS, C3A, RandLoRA, SHiRA, ...)
        sd = _load_adapter_tensors_cpu(d)
        touched = _infer_adapter_target_paths(list(sd.keys()))
        base_weights: dict[str, tuple[torch.Tensor, torch.Tensor | None, str]] = {}
        hf_to_mlx: dict[str, str] = {}
        for hf_rel in touched:
            mpath = _match_mlx_path(hf_rel, mlx_mods, pre)
            if mpath is None:
                continue
            w_pt, b_pt, kind, qm = _mlx_weight_to_torch_f32(mlx_mods[mpath])
            base_weights[hf_rel] = (w_pt, b_pt, kind)
            hf_to_mlx[hf_rel] = mpath
            qmetas[mpath] = qm

        if not base_weights:
            # Shared-vector tuners like UniLoRA have no per-module keys; resolve via target_modules
            for mpath in _resolve_touched_paths(d, list(sd.keys()), list(mlx_mods.keys())):
                w_pt, b_pt, kind, qm = _mlx_weight_to_torch_f32(mlx_mods[mpath])
                base_weights[mpath] = (w_pt, b_pt, kind)
                hf_to_mlx[mpath] = mpath
                qmetas[mpath] = qm

        if not base_weights:
            raise ValueError(f"No module in {d.name} ({inf['label']}) matched this MLX model's layers.")

        deltas = compute_peft_deltas_cpu(d, base_weights)
        for hf_rel, (dw, db) in deltas.items():
            mpath = hf_to_mlx[hf_rel]
            accum_w[mpath] = accum_w[mpath] + scale_w * dw if mpath in accum_w else scale_w * dw
            if db is not None:
                accum_b[mpath] = accum_b[mpath] + scale_w * db if mpath in accum_b else scale_w * db

    for mpath, dw in accum_w.items():
        _write_mlx_weight_with_delta(mlx_mods[mpath], dw, accum_b.get(mpath), qmetas.get(mpath))
        merged_modules += 1

    if merged_modules == 0:
        raise ValueError("Adapter produced zero non-zero weight updates on this MLX model.")

    return model, {
        "backend": "mlx",
        "merged": True,
        "merged_modules": merged_modules,
        "adapters": infos,
        "method": method,
    }


def attach(
    model: Any,
    backend: str,
    adapters: Any,
    method: str = "linear",
    *,
    merge: bool = False,
    token: str | None = None,
) -> tuple[Any, dict[str, Any]]:
    """Attach (or merge) one or more adapters onto `model` for `backend` (`mlx` or `torch*`).

    Returns `(model, receipt_dict)`.
    """
    rows = _normalize_adapter_list(adapters)
    if not rows:
        return model, {"backend": backend, "merged": False, "adapters": [], "method": method}
    be = str(backend or "torch").lower()
    if be.startswith("mlx"):
        return _attach_mlx(model, rows, method=method, merge=merge, token=token)
    return _attach_torch(model, rows, method=method, merge=merge, token=token)
