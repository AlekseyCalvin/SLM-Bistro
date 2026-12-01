"""Checkpoint surgery: remove whole blocks, remove MoE experts, or write masked weights, without a framework.

Reads and writes safetensors shard by shard (a shard is loaded only when something in it changes), keeps every
non-weight file (tokenizer, chat template, generation config, licensing), and rewrites config.json:
`num_hidden_layers`/`n_layer`, any top-level per-layer list of the old length, and the MoE expert count. The result
is a plain checkpoint that BISTRO, transformers and mlx-lm all load.
"""
from __future__ import annotations

import json
import math
import re
import shutil
from pathlib import Path

from ..merge import names as N
from ..merge import wsl

_WEIGHT_SUFFIX = (".safetensors", ".bin", ".pt", ".pth", ".gguf", ".msgpack", ".h5", ".onnx")
_COPY_SKIP = ("._", "athanor_", "prune_", "merges", "training_args", "events", "trainer_state")
_LAYER_COUNT = ("num_hidden_layers", "n_layer")
_EXPERT_COUNT = ("num_experts", "num_local_experts")
_EXPERT_RE = re.compile(r"\.experts\.(\d+)\.")
_GATE_RE = re.compile(r"^layers\.(\d+)\.(?:mlp|block_sparse_moe)\.(?:gate|router)\.weight$")
_LAYER_SEG = re.compile(r"^(.*?\.(?:layers|h|blocks|layer|decoder\.layers)\.)(\d+)(\..*)$")


def _rename_layer(name: str, new_index: int) -> str:
    """Rewrite a tensor name's layer index (model.layers.N…, transformer.h.N…, gpt_neox.layers.N…)."""
    m = _LAYER_SEG.match(name)
    return f"{m.group(1)}{new_index}{m.group(3)}" if m else name


def _shards(folder: Path) -> list[Path]:
    return sorted(set(wsl.Checkpoint(folder).where.values()))


def _header(f: Path) -> dict:
    with f.open("rb") as s:
        n = int.from_bytes(s.read(8), "little")
        return json.loads(s.read(n))


def _copy_aux(src: Path, out: Path) -> None:
    for f in sorted(src.iterdir()):
        if not f.is_file() or f.name.startswith(_COPY_SKIP) or f.name.endswith(_WEIGHT_SUFFIX):
            continue
        if f.name == "config.json" or f.name.endswith(".safetensors.index.json"):
            continue   # rewritten below
        shutil.copyfile(f, out / f.name)


def _save(out: Path, name: str, tensors: dict, log, meta=None) -> None:
    from safetensors.torch import save_file
    save_file(tensors, out / name, metadata=meta or {"format": "pt"})
    log(f"wrote {name} ({len(tensors)} tensors)")


def _layer_indexes(ck: wsl.Checkpoint) -> list[int]:
    return sorted({li for li in (N.layer_of(c) for c in ck.canon.values()) if li is not None})


def _count(ck: wsl.Checkpoint, layers: list[int]) -> int:
    cfg = ck.text_config()
    n = int(cfg.get("num_hidden_layers") or cfg.get("n_layer") or 0)
    if n and layers and set(layers) != set(range(n)):
        n = 0   # the config disagrees with the tensors; trust the tensors
    return n or (max(layers) + 1 if layers else 0)


def _clean_index(src: Path, out: Path) -> None:
    """Rewrite the shard index from the written shards, so removed or renamed tensors leave it exactly."""
    for idx in src.glob("*.safetensors.index.json"):
        index = json.loads(idx.read_text())
        wm = {}
        for f in sorted(out.glob("*.safetensors")):
            for k in _header(f):
                if k != "__metadata__":
                    wm[k] = f.name
        index["weight_map"] = wm
        (out / idx.name).write_text(json.dumps(index, indent=1) + "\n")


def _begin(src: Path, out: Path) -> Path:
    """Shared guard: a separate, fresh output folder, staged as `<out>.partial`."""
    src, out = Path(src), Path(out)
    if out.resolve() == src.resolve() or out.resolve() in src.resolve().parents or src.resolve() in out.resolve().parents:
        raise ValueError("The output must be separate from the source checkpoint")
    if out.exists():
        raise FileExistsError(f"{out} already exists; choose a new output name")
    tmp = out.with_name(out.name + ".partial")
    if tmp.exists():
        raise FileExistsError(f"{tmp} already exists; choose a new output name")
    tmp.mkdir(parents=True)
    return tmp


def _finish(tmp: Path, out: Path) -> None:
    tmp.rename(out)
    from .. import paths
    try:
        paths.clean_appledouble(out)
    except Exception:
        pass


def remove_layers(src: str | Path, out: str | Path, remove: list[int], *, log=print) -> dict:
    """Write the checkpoint without the given blocks, with config.json fixed."""
    src, out = Path(src), Path(out)
    remove = sorted(set(int(i) for i in remove))
    if not remove:
        raise ValueError("No blocks to remove")
    ck = wsl.Checkpoint(src)
    layers = _layer_indexes(ck)
    if not layers:
        raise ValueError("No per-block weights found in this checkpoint")
    if min(remove) < layers[0] or max(remove) > layers[-1]:
        raise ValueError(f"Blocks to remove must be between {layers[0]} and {layers[-1]}")
    count = _count(ck, layers)
    if len(remove) >= count:
        raise ValueError("Every block cannot be removed; keep at least one")
    tmp = _begin(src, out)
    drop, keep = set(remove), [i for i in range(count) if i not in set(remove)]
    reindex = {old: new for new, old in enumerate(keep)}
    removed_tensors, removed_params, kept_params = [], 0, 0
    try:
        for f in _shards(src):
            head = _header(f)
            tensors, renamed, original = {}, False, {}
            for k, meta in head.items():
                if k == "__metadata__":
                    continue
                li = N.layer_of(ck.canon.get(k, "other"))
                n = math.prod(meta["shape"])
                if li in drop:
                    removed_tensors.append(k)
                    removed_params += n
                    continue
                kept_params += n
                nk = _rename_layer(k, reindex.get(li, 0)) if li is not None else k
                renamed = renamed or nk != k
                original[nk] = k
                tensors[nk] = None
            if not tensors:
                continue
            if not renamed and len(tensors) == sum(1 for k in head if k != "__metadata__"):
                shutil.copyfile(f, tmp / f.name)   # nothing removed or renamed in this shard
                continue
            from safetensors import safe_open
            with safe_open(f, "pt") as h:
                for nk in list(tensors):
                    tensors[nk] = h.get_tensor(original.get(nk, nk))
            _save(tmp, f.name, tensors, log, meta=head.get("__metadata__"))
        _fix_layer_config(src / "config.json", tmp / "config.json", count, keep)
        _copy_aux(src, tmp)
        _clean_index(src, tmp)
        _finish(tmp, out)
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    return {"removed_layers": remove, "layers_before": count, "layers_after": count - len(remove),
            "removed_tensors": removed_tensors, "removed_params": removed_params, "kept_params": kept_params}


def _fix_layer_config(src: Path, out: Path, old_count: int, keep: list[int]) -> dict:
    cfg = json.loads(src.read_text()) if src.is_file() else {}
    for key in _LAYER_COUNT:
        if key in cfg:
            cfg[key] = len(keep)
    for key, value in list(cfg.items()):
        if isinstance(value, list) and len(value) == old_count:
            cfg[key] = [value[i] for i in keep]
    out.write_text(json.dumps(cfg, indent=1) + "\n")
    return cfg


def remove_experts(src: str | Path, out: str | Path, drop: list[int], *, log=print) -> dict:
    """Drop the same expert indexes in every layer: tensors removed and reindexed, gate rows rewritten, config fixed."""
    src, out = Path(src), Path(out)
    drop = sorted(set(int(i) for i in drop))
    if not drop:
        raise ValueError("No experts to remove")
    tmp = _begin(src, out)
    ck = wsl.Checkpoint(src)
    by_layer: dict[int, list[str]] = {}
    gates: dict[int, str] = {}
    for name, canon in ck.canon.items():
        m = _EXPERT_RE.search(canon)
        if m:
            by_layer.setdefault(int(canon.split(".")[1]), []).append(name)
            continue
        g = _GATE_RE.match(canon)
        if g:
            gates[int(g.group(1))] = name
    if not by_layer:
        raise ValueError("No mixture-of-experts weights found in this checkpoint")
    experts_old = sorted({int(_EXPERT_RE.search(ck.canon[n]).group(1)) for rows in by_layer.values() for n in rows})
    for li, names in by_layer.items():
        got = sorted({int(_EXPERT_RE.search(ck.canon[n]).group(1)) for n in names})
        if got != experts_old:
            raise ValueError("Expert sets differ between layers; expert pruning drops the same experts everywhere")
    if not set(drop) <= set(experts_old):
        raise ValueError(f"Experts run {experts_old[0]}–{experts_old[-1]}; the chosen set is out of range")
    keep = [e for e in experts_old if e not in drop]
    per_tok = int(ck.text_config().get("num_experts_per_tok") or 0)
    if per_tok and len(keep) < per_tok:
        raise ValueError(f"This model routes every token to {per_tok} experts; at least {per_tok} must stay")
    reindex = {e: i for i, e in enumerate(keep)}
    gate_rows: dict[int, dict] = {}
    for li, name in gates.items():
        w = ck.get(name).float()
        if w.shape[0] == len(experts_old):
            gate_rows[li] = {"tensor": w[keep], "name": name}
        elif w.shape[1] == len(experts_old):
            gate_rows[li] = {"tensor": w[:, keep], "name": name}
        else:
            raise ValueError(f"{name}: gate shape {tuple(w.shape)} has no expert axis of {len(experts_old)}")
    removed_tensors, removed_params, kept_params = [], 0, 0
    try:
        for f in _shards(src):
            head = _header(f)
            tensors, renamed = {}, False
            original = {}   # written name → stored name (experts are reindexed)
            for k, meta in head.items():
                if k == "__metadata__":
                    continue
                n = math.prod(meta["shape"])
                m = _EXPERT_RE.search(ck.canon.get(k, ""))
                if m and int(m.group(1)) in drop:
                    removed_tensors.append(k)
                    removed_params += n
                    continue
                kept_params += n
                nk = _EXPERT_RE.sub(lambda mm: f".experts.{reindex[int(mm.group(1))]}.", k)
                renamed = renamed or nk != k
                original[nk] = k
                tensors[nk] = None
            if not tensors:
                continue
            if not renamed and not any(gates[li] in tensors for li in gates) \
                    and len(tensors) == sum(1 for k in head if k != "__metadata__"):
                shutil.copyfile(f, tmp / f.name)   # nothing removed, renamed or re-routed here
                continue
            from safetensors import safe_open
            with safe_open(f, "pt") as h:
                for nk in list(tensors):
                    k = original.get(nk, nk)
                    t = h.get_tensor(k)
                    for li, gr in gate_rows.items():
                        if k == gr["name"]:
                            t = gr["tensor"].to(t.dtype)
                            break
                    tensors[nk] = t
            _save(tmp, f.name, tensors, log, meta=head.get("__metadata__"))
        _fix_expert_config(src / "config.json", tmp / "config.json", len(keep))
        _copy_aux(src, tmp)
        _clean_index(src, tmp)
        _finish(tmp, out)
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    return {"dropped_experts": drop, "experts_before": len(experts_old), "experts_after": len(keep),
            "layers": len(by_layer), "removed_tensors": removed_tensors, "removed_params": removed_params,
            "kept_params": kept_params}


def _fix_expert_config(src: Path, out: Path, keep: int) -> dict:
    cfg = json.loads(src.read_text()) if src.is_file() else {}
    for key in _EXPERT_COUNT:
        if key in cfg:
            cfg[key] = keep
        for sub in ("text_config", "language_config"):
            if isinstance(cfg.get(sub), dict) and key in cfg[sub]:
                cfg[sub][key] = keep
    out.write_text(json.dumps(cfg, indent=1) + "\n")
    return cfg


def write_masked(src: str | Path, out: str | Path, changed: dict, *, log=print) -> dict:
    """Write a checkpoint where `changed` maps tensor name → new tensor (same shape, stored dtype restored)."""
    src, out = Path(src), Path(out)
    if not changed:
        raise ValueError("Nothing to write")
    tmp = _begin(src, out)
    ck = wsl.Checkpoint(src)
    zeroed = 0
    try:
        for f in _shards(src):
            head = _header(f)
            tensors = {}
            for k, meta in head.items():
                if k == "__metadata__":
                    continue
                if k in changed:
                    t = changed[k]
                    if tuple(t.shape) != tuple(meta["shape"]):
                        raise ValueError(f"{k}: pruned shape {tuple(t.shape)} differs from stored {meta['shape']}")
                    import torch
                    dt = {"F32": torch.float32, "F16": torch.float16, "BF16": torch.bfloat16,
                          "F8_E4M3": torch.float8_e4m3fn, "F8_E5M2": torch.float8_e5m2}.get(meta["dtype"])
                    if dt is not None:
                        t = t.to(dt)
                    zeroed += t.numel() - int(t.count_nonzero())
                    tensors[k] = t.contiguous()
                else:
                    from safetensors import safe_open
                    with safe_open(f, "pt") as h:
                        tensors[k] = h.get_tensor(k)
            _save(tmp, f.name, tensors, log, meta=head.get("__metadata__"))
        if (src / "config.json").is_file():
            shutil.copyfile(src / "config.json", tmp / "config.json")
        _copy_aux(src, tmp)
        _clean_index(src, tmp)
        _finish(tmp, out)
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    return {"changed_tensors": len(changed), "zeroed_entries": zeroed}
