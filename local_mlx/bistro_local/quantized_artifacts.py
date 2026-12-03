"""Persist successful local quantization before offering any source-checkpoint deletion."""
from __future__ import annotations

import copy
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile

from . import paths,progress as P,workspace as W


def destination(repo,scheme,signature=''):
    name=Path(repo).name.replace('/','_')
    key=hashlib.sha256((repo+'|'+scheme+'|'+signature).encode()).hexdigest()[:12]
    return paths.folder('quantized')/(name+'-'+key)


def source_stamp(source):
    p=Path(source)
    return [(f.name,f.stat().st_size,f.stat().st_mtime_ns) for f in p.glob('*.safetensors')] if p.is_dir() else []


def copy_aux(source,target):
    """Tokenizers, configs and custom modeling code; never link to a deletable source."""
    if not source or not Path(source).is_dir():return
    for p in Path(source).rglob('*'):
        if p.is_file() and not p.name.startswith('._') and p.name not in ('bistro_quant.json','quanto_qmap.json') and not p.name.endswith('.safetensors.index.json') and p.suffix in ('.json','.jinja','.model','.txt','.py','.tiktoken'):
            rel=p.relative_to(source)
            if any(x in ('.git','.cache') for x in rel.parts) or p.stat().st_size>128*2**20:continue
            out=target/rel;out.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(p,out)


@contextmanager
def staging(out):
    """Expose the final name only after the independent checkpoint verifies."""
    if out.exists():
        raise ValueError(f"Quantized output conflicts with an existing folder: {out}")
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent, prefix=".quantizing-") as tmp:
        pending = Path(tmp)
        yield pending
        paths.clean_appledouble(pending)
        if not P.verified_output(pending):
            raise ValueError("Saved weights did not verify; source retained.")
        for file in pending.rglob("*"):
            if file.is_file():
                with file.open("rb+") as stream:
                    os.fsync(stream.fileno())
        pending.rename(out)


def torch_save(bundle, *, source=None, revision="", precision=None, offer_delete=True):
    scheme = precision or getattr(bundle, "quant_mode", "none")
    if not scheme or scheme == "none" or getattr(bundle, "model", None) is None:
        return None
    source_path = Path(bundle.repo_id)
    if (source_path / "bistro_complete.json").is_file():
        return source_path
    if scheme.startswith("prequantized-") and (source_path / "bistro_quant.json").is_file():
        return source_path
    from .engine.precision import FLOATS
    from .quant_store import destination as named_destination

    original = source or bundle.repo_id
    out = named_destination(original, scheme, revision or str(source_stamp(source_path)))
    if P.verified_output(out):   # a copy saved before the destination switch stays usable where it is
        return out
    out = paths.quantized_destination(out)   # the deck's Quantized copies switch (internal or external)
    if P.verified_output(out):
        return out

    P.stage("convert", destination=str(out), detail=scheme, total=None)
    model = bundle.model
    with staging(out) as pending:
        from bistro.prequant import save_modules_safetensors, save_quantized_safetensors

        if scheme in FLOATS or getattr(model, "hf_quantizer", None) is not None:
            model.save_pretrained(str(pending), safe_serialization=True)
        elif scheme.startswith("quanto"):
            save_quantized_safetensors(model, scheme, str(pending), base_repo=original)
        elif scheme.startswith("nanoquant"):
            from bistro.nanoquant import save_nanoquant
            save_nanoquant(model, str(pending), base_repo=original)
        else:
            save_modules_safetensors(model, str(pending), base_repo=original, label=scheme)
            from .portable_int4 import append
            append(model, pending)
        copy_aux(source_path, pending)
        if not type(model).__module__.startswith(("torch.", "transformers.", "peft.")):
            import inspect
            try:
                copy_aux(Path(inspect.getfile(type(model))).parent, pending)
            except (TypeError, OSError):
                pass
        for obj in (bundle.tokenizer, bundle.processor, bundle.config):
            if hasattr(obj, "save_pretrained"):
                obj.save_pretrained(str(pending))
        (pending / "bistro_complete.json").write_text(json.dumps({"source": original, "scheme": scheme}))
    if offer_delete:
        P.pending_delete(bundle.repo_id, out)
    return out


def write_mlx_weights(model, pending, out, *, rebind):
    """Evaluate each module before grouping evaluated arrays into safetensors shards."""
    import mlx.core as mx
    from mlx.utils import tree_flatten, tree_unflatten

    params = dict(tree_flatten(model.parameters()))
    total = sum(v.nbytes for v in params.values())
    groups, group, size = [], [], 0
    for key, value in params.items():
        if group and size + value.nbytes > 128 << 20:
            groups.append(group)
            group, size = [], 0
        group.append(key)
        size += value.nbytes
    if group:
        groups.append(group)
    index, completed = {}, 0
    P.stage("convert", completed=0, total=total, unit="bytes", destination=str(out))
    for n, keys in enumerate(groups, 1):
        name = f"model-{n:05d}-of-{len(groups):05d}.safetensors"
        file = pending / name
        weights = {k: params.pop(k) for k in keys}
        # Packed arrays can drive much larger lazy reads than their compressed size indicates.
        for value in weights.values():
            mx.eval(value)
        mx.save_safetensors(str(file), weights, metadata={"format": "mlx"})
        completed += sum(v.nbytes for v in weights.values())
        index.update({k: name for k in keys})
        if rebind:
            rebound = mx.load(str(file))
            # The offload planner runs before resident materialization. Keep the new arrays lazy so a
            # checkpoint larger than the working set can bind file-backed blocks instead of filling RAM.
            model.update(tree_unflatten(list(rebound.items())))
        del weights
        mx.clear_cache()
        P.stage("convert", completed=completed, total=total, unit="bytes",
                destination=str(out), detail=f"Shard {n}/{len(groups)}")
    (pending / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": total}, "weight_map": index}))


def mlx_save(model, config, tokenizer, source, repo, scheme, *, revision="", out=None, offer_delete=True,
             processor=None):
    """Persist indexed MLX weights, config and tokenizer using an atomic directory rename."""
    from mlx_lm.utils import save_config
    from .engine.precision import FLOATS
    from .quant_store import destination as named_destination

    out = out or named_destination(repo, scheme, revision or str(source_stamp(source)))
    if P.verified_output(out):
        return out
    cfg = copy.deepcopy(config)
    quant = {name: {"bits": mod.bits, "group_size": mod.group_size, "mode": getattr(mod, "mode", "affine")}
             for name, mod in model.named_modules() if hasattr(mod, "bits") and hasattr(mod, "group_size")}
    if quant:
        # GPTQ, AWQ and DWQ write a per-layer plan into the config (fallback widths for the layers they left alone);
        # keep its defaults and let the modules correct the entries they own.
        existing = cfg.get("quantization") if isinstance(cfg.get("quantization"), dict) else {}
        defaults = ({k: v for k, v in existing.items() if k in ("bits", "group_size", "mode")}
                    or next(iter(quant.values())))
        cfg["quantization"] = {**defaults, **existing, **quant}
        cfg["quantization_config"] = cfg["quantization"]
    elif scheme not in FLOATS:
        return None
    else:
        cfg["dtype"] = FLOATS[scheme]
        cfg["torch_dtype"] = FLOATS[scheme]
    with staging(out) as pending:
        write_mlx_weights(model, pending, out, rebind=True)
        copy_aux(source, pending)
        save_config(cfg, pending / "config.json", keep_vision_config=True)
        tokenizer.save_pretrained(str(pending))
        if processor is not None and processor is not tokenizer and hasattr(processor, "save_pretrained"):
            processor.save_pretrained(str(pending))
        (pending / "bistro_complete.json").write_text(json.dumps({"source": repo, "scheme": scheme}))
    if offer_delete:
        P.pending_delete(repo, out)
        W.add(str(out), "model", metadata={"quantized_from": repo, "runtime": "mlx"})
    return out
