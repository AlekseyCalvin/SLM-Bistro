"""Local paths everywhere a repo id goes: Bistro's resolver, the ATELIER dataset loader and the BISTRO adapter mixer
are wrapped so a folder or file on this Mac works in each (see `imports`). Installed by `app._patch_runtime`."""
from __future__ import annotations

import functools
import inspect
import os
import sys

from . import imports as IM
from . import paths


def _local_resolve(orig):
    @functools.wraps(orig)
    def resolve(selection: str, custom_repo: str = "") -> str:
        r = orig(selection, custom_repo)
        if IM.looks_local(r):
            return IM.loadable(r, token=os.environ.get("HF_TOKEN") or None)
        from .library import locate
        kept = locate(r)
        return str(kept) if kept is not None else r

    resolve._nx_local = True
    return resolve


def _patch_resolver() -> None:
    from bistro import config as BC
    if getattr(BC.resolve_repo_id, "_nx_local", False):
        return
    new = _local_resolve(BC.resolve_repo_id)
    for name, mod in list(sys.modules.items()):
        if mod is not None and (name == "bistro" or name.startswith(("bistro.", "bistro_local."))) \
                and getattr(mod, "resolve_repo_id", None) is not None and name != "bistro_local.dual":
            mod.resolve_repo_id = new
    dual = sys.modules.get("bistro_local.dual")   # a training job never loads it; a later import reads bistro.config's
    if dual is not None:
        dual.resolve_repo_id = new   # dual keeps `_plain_resolve` for its own adapter / GGUF routing


def _patch_datasets() -> None:
    from bistro import data_pipeline as DP
    from bistro import trainer as TR
    orig = DP.load_dataset_universal
    if getattr(orig, "_nx_local", False):
        return
    sig = inspect.signature(orig)

    @functools.wraps(orig)
    def load(*a, **k):
        kw = sig.bind(*a, **k)
        kw.apply_defaults()
        v = kw.arguments
        if "hub" in str(v.get("source_type") or "hub").lower() and not IM.looks_local(v.get("hub_dataset_id")):
            from .library import locate
            kept = locate(str(v.get("hub_dataset_id") or ''),kind='dataset')
            if kept is not None:v['hub_dataset_id']=str(kept)
        if "hub" in str(v.get("source_type") or "hub").lower() and IM.looks_local(v.get("hub_dataset_id")):
            p = IM.clean(v["hub_dataset_id"])
            if os.path.isfile(p) and p.lower().endswith((".json", ".jsonl", ".csv", ".tsv", ".parquet", ".txt")):
                return orig(**dict(v, source_type="File Upload", hub_dataset_id="", upload_file=p, streaming=False))
            ds = IM.load_local_dataset(p, v.get("hub_split") or "train")
            if len(ds) == 0:
                raise ValueError(f"{p}: the dataset is empty")
            seed = int(v.get("seed") if v.get("seed") is not None and int(v.get("seed")) >= 0 else 42)
            if v.get("shuffle_samples") and len(ds) > 1:
                ds = ds.shuffle(seed=seed)
            cap = int(v.get("max_samples") or 0)
            return ds.select(range(cap)) if 0 < cap < len(ds) else ds
        return orig(*a, **k)

    load._nx_local = True
    DP.load_dataset_universal = load
    TR.load_dataset_universal = load


def _patch_adapters() -> None:
    """The BISTRO mixer on MLX: PEFT or mlx-lm adapters (local or Hub) convert to mlx-lm LoRA layers, two adapters
    sum exactly; on torch, paths are cleaned and PEFT does the rest."""
    from bistro import quant_peft as QPF
    from bistro.ui import bistro_tab as BTAB

    from . import llama_local as LL
    orig_mix, orig_unload = QPF.load_and_mix_peft_adapters, QPF.unload_peft_adapters
    if getattr(orig_mix, "_nx_local", False):
        return

    def _mlx():
        try:
            from .mlx_engine import MLX
            return MLX if MLX.current is not None else None
        except Exception:
            return None

    def _reload(M, adapter: str):
        import json
        cur = M.current
        repo, dt, q, rope, rf = json.loads(cur.key)[:5]
        if adapter:
            M.adapters[repo] = adapter
        else:
            M.adapters.pop(repo, None)
        return M.load(repo, dtype_choice=dt, quant_choice=q, rope_mode=rope, rope_factor=rf, adapter_path=adapter,
                      force_reload=True)

    @functools.wraps(orig_mix)
    def mix(adapter_1, weight_1=1.0, adapter_2="", weight_2=0.5, combination_type="linear", merge_into_base=False,
            hf_token=""):
        token = (hf_token or os.environ.get("HF_TOKEN") or "").strip() or None
        M = _mlx()
        if M is not None:
            a1 = IM.adapter_dir(adapter_1, token)
            a2 = IM.adapter_dir(adapter_2, token) if (adapter_2 or "").strip() else ""
            b = _reload(M, IM.mix_spec(a1, weight_1, a2, weight_2 if a2 else 0.0))
            how = f"{IM.inspect(a1).name} ×{float(weight_1):g}" + (f" + {IM.inspect(a2).name} ×{float(weight_2):g}" if a2 else "")
            notes = []
            if a2 and combination_type != "linear":
                notes.append(f"{combination_type} is a torch method: MLX sums the two deltas exactly")
            if merge_into_base:
                notes.append("MLX keeps LoRA layers live (no merge)")
            return f"✓ MLX: attached {how} to {b.repo_id}" + "".join(f" · {n}" for n in notes)
        if LL.current() is not None:
            raise ValueError("llama.cpp runs GGUF models: attach adapters on MLX or torch (Execution Backend)")
        return orig_mix(adapter_1=IM.clean(adapter_1), weight_1=weight_1, adapter_2=IM.clean(adapter_2),
                        weight_2=weight_2, combination_type=combination_type, merge_into_base=merge_into_base,
                        hf_token=hf_token)

    @functools.wraps(orig_unload)
    def unload():
        M = _mlx()
        if M is not None:
            if not M.current.active_adapters:
                return "No adapter attached to the MLX model."
            b = _reload(M, "")
            return f"✓ Detached adapters from {b.repo_id} (MLX)"
        return orig_unload()

    from .library import wrap_mixer
    from .dual import DUAL
    mix = wrap_mixer(mix,lambda:DUAL.current)
    mix._nx_local = True
    for mod in (QPF, BTAB):
        mod.load_and_mix_peft_adapters = mix
        mod.unload_peft_adapters = unload


def install(adapters: bool = True) -> None:
    """`adapters=False` for a training job: the BISTRO mixer patch needs the inference UI and runtimes."""
    _patch_resolver()
    _patch_datasets()
    if adapters:
        _patch_adapters()
    if paths.settings().get("offline"):
        IM.set_offline(True)
