"""MergeKit (Arcee AI, Goddard et al. 2024): method catalogue from its own registry, configuration from fields, run.

The page never shows YAML: each method's parameters come from MergeKit's `MergeMethodSpec` (name, type, default,
description, whether it applies to every input or once), so new MergeKit methods appear without code here. A
parameter given as a list is a per-layer gradient (MergeKit interpolates it across the layers).
"""
from __future__ import annotations

import json
import typing
from pathlib import Path

_SCOPE = {"shared": "once", "per_input": "per model", "input": "per model", "non_base": "per model (not the base)"}


def _type(t) -> str:
    name = getattr(t, "__name__", None) or str(t)
    args = typing.get_args(t)
    if args:
        return "|".join(sorted({_type(a) for a in args if a is not type(None)}))
    return {"float": "number", "int": "integer", "bool": "boolean", "str": "text"}.get(name, name)


def catalog() -> list[dict]:
    from mergekit.merge_methods import registry
    out = []
    for m in registry.registered_methods():
        s = getattr(m, "spec", None)
        if s is None:
            continue
        params = []
        for p in s.parameters:
            d = None if p.required else p.default
            params.append({"name": p.name, "type": _type(p.value_type), "scope": _SCOPE.get(str(p.scope.value), str(p.scope.value)),
                           "default": d if isinstance(d, (int, float, str, bool, type(None))) else str(d),
                           "required": p.required, "about": p.description or ""})
        c = s.contract
        out.append({"id": s.name, "title": s.pretty_name or s.name, "source": s.reference_url or "",
                    "base": str(c.base.value), "min_inputs": c.min_inputs, "max_inputs": c.max_inputs, "min_non_base": c.min_non_base, "max_non_base": c.max_non_base, "parameters": params})
    for m in out:
        if m["id"] == "passthrough":   # layer ranges from one or more models stacked in order (frankenmerges)
            m.update(title="Passthrough (layer stacking)", slices=True)
    seen, uniq = set(), []
    for m in out:
        if m["id"] not in seen:
            seen.add(m["id"]); uniq.append(m)
    return sorted(uniq, key=lambda m: m["title"].lower())


def _validate_config(cfg):
    """Use the installed method contract without loading any checkpoint."""
    import math
    from mergekit.config import MergeConfiguration
    from mergekit.merge_methods import registry
    mc = MergeConfiguration.model_validate(cfg)
    method = registry.get(cfg['merge_method']).spec
    by = {p.name:p for p in method.parameters}
    def leaves(v):
        if isinstance(v, dict):
            if 'value' not in v or set(v)-{'filter','value'}: raise ValueError('A conditional parameter needs filter/value')
            yield from leaves(v['value'])
        elif isinstance(v, list):
            if not v: raise ValueError('Parameter gradients must not be empty')
            for item in v: yield from leaves(item)
        else: yield v
    def params(values, scope=None):
        for name, v in (values or {}).items():
            if name not in by: raise ValueError(f'{method.name} has no parameter {name}')
            p = by[name]
            if scope == 'input' and p.scope.value == 'shared':
                raise ValueError(f'{name} applies once, not per model')
            for x in leaves(v):
                y = p.validate(x)
                if isinstance(y,(int,float)) and not math.isfinite(y): raise ValueError(f'{name} must be finite')
    params(cfg.get('parameters'))
    groups = cfg.get('slices') or [{'sources':cfg.get('models',[])}]
    for group in groups:
        sources = group['sources']
        ids = [m['model'] for m in sources]
        base = group.get('base_model',cfg.get('base_model'))
        method.contract.validate_ids(ids, base)
        params(group.get('parameters'))
        for src in sources:
            params(src.get('parameters'), 'input')
            if 'layer_range' in src:
                lo,hi=src['layer_range']
                if not 0 <= lo < hi: raise ValueError('Layer ranges are [from,to), with 0 <= from < to')
        for p in method.parameters:
            if not p.required: continue
            for src in sources:
                if p.scope.value == 'non_base' and src['model'] == base: continue
                if p.name not in cfg.get('parameters',{}) and p.name not in group.get('parameters',{}) and p.name not in src.get('parameters',{}):
                    raise ValueError(f'{method.name} requires parameter {p.name}')
    if cfg.get('tokenizer_source') == 'base' and not cfg.get('base_model'):
        raise ValueError('Tokenizer source base needs a base model')
    if cfg.get('dtype') not in ('float32','float16','bfloat16'):
        raise ValueError('Precision is float32, float16 or bfloat16')
    return mc


def config(spec: dict) -> dict:
    """MergeKit configuration from the page's fields.

    spec: {method, base_model?, models: [{model, parameters: {name: value | [values…]}}], parameters: {…},
           slices: [{model, from, to}] (passthrough), dtype, tokenizer_source}
    """
    if not isinstance(spec, dict) or not spec.get("method"): raise ValueError("Choose a merge method")
    method = spec["method"]
    cfg: dict = {"merge_method": method, "dtype": spec.get("dtype") or "bfloat16"}
    if spec.get('parameters'): cfg['parameters'] = spec['parameters']
    if spec.get("tokenizer_source"):
        cfg["tokenizer_source"] = spec["tokenizer_source"]
    if method == "passthrough":
        sl = spec.get("slices") or []
        if not sl:
            raise ValueError("Passthrough needs at least one layer range")
        cfg['slices'] = []
        for s in sl:
            if type(s.get('from')) is not int or type(s.get('to')) is not int:
                raise ValueError('Layer range endpoints must be integers')
            cfg['slices'].append({'sources':[{'model':s['model'], 'layer_range':[s['from'],s['to']],
                                            **({'parameters':s['parameters']} if s.get('parameters') else {})}]})
        _validate_config(cfg)
        return cfg
    models = [m for m in spec.get("models") or [] if m.get("model")]
    if not models:
        raise ValueError("Choose the models to merge")
    cfg["models"] = [{"model": m["model"], **({"parameters": m["parameters"]} if m.get("parameters") else {})} for m in models]
    if spec.get("base_model"):
        cfg["base_model"] = spec["base_model"]
        if not any(m["model"] == spec["base_model"] for m in models):
            cfg["models"].append({"model": spec["base_model"]})
    if spec.get("parameters"):
        cfg["parameters"] = spec["parameters"]
    _validate_config(cfg)
    return cfg


def run(spec: dict, out: str | Path, log=print) -> dict:
    import torch
    from mergekit.config import MergeConfiguration
    from mergekit.merge import run_merge
    from mergekit.options import MergeOptions
    cfg = config(spec)
    from .api import _local   # library entries and cached Hub snapshots go to MergeKit as folders: no network needed
    def here(ref):
        p = _local(ref) if isinstance(ref, str) and ref else None
        if p is not None:
            c = p / "config.json"
            if c.is_file():
                try:
                    cfg_raw = json.loads(c.read_text(encoding="utf-8"))
                except (OSError, ValueError) as exc:
                    raise ValueError(f"{p}: config.json cannot be read ({exc})") from None
                arch = cfg_raw.get("architectures")
                if not isinstance(arch, list) or len(arch) != 1:
                    raise ValueError(f"{p}: MergeKit needs exactly one architecture in config.json "
                                     f"(`architectures: [\"...ForCausalLM\"]`); found {arch!r}")
        return str(p) if p else ref
    run_cfg = json.loads(json.dumps(cfg))
    for m in run_cfg.get("models", []):
        m["model"] = here(m["model"])
    if run_cfg.get("base_model"):
        run_cfg["base_model"] = here(run_cfg["base_model"])
    for sl in run_cfg.get("slices", []):
        for src in sl["sources"]:
            src["model"] = here(src["model"])
    if run_cfg.get("tokenizer_source") not in (None, "base", "union"):
        run_cfg["tokenizer_source"] = here(run_cfg["tokenizer_source"])
    mc = _validate_config(run_cfg)
    requested = spec.get('device', 'auto')
    if requested not in ('auto', 'cpu', 'mps', 'cuda'): raise ValueError('Device is auto, cpu, mps or cuda')
    dev = ('cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu') if requested == 'auto' else requested
    if dev == 'mps' and not torch.backends.mps.is_available(): raise ValueError('MPS is unavailable')
    if dev == 'cuda' and not torch.cuda.is_available(): raise ValueError('CUDA is unavailable')
    log(f"MergeKit {cfg['merge_method']} on {dev}")
    opts = MergeOptions(device=dev, copy_tokenizer=True, lazy_unpickle=True, trust_remote_code=True,
                        allow_crimes=bool(spec.get("allow_crimes")), random_seed=spec.get("seed"),
                        out_shard_size=int(5e9), write_model_card=True, safe_serialization=True)
    run_merge(mc, out_path=str(out), options=opts)
    try:
        from .. import paths
        paths.clean_appledouble(out)
    except Exception:
        pass
    return cfg
