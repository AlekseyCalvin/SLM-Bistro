"""Size estimates before a prune runs: header reads only, no torch, so the page's estimate route stays light.

For each method and the amounts the person has set, the size after pruning and whether it fits this machine
(`registration.fit`, the same verdict the model browser shows). Depth estimates are exact for the "deepest"
criterion and a range for score-based ones, whose chosen blocks depend on the calibration scores.
"""
from __future__ import annotations

import math
import re
from pathlib import Path

from ..merge import names as N
from ..merge import wsl

_BYTES = {"F32": 4, "F16": 2, "BF16": 2, "F8_E4M3": 1, "F8_E5M2": 1}
_EXPERT = re.compile(r"^layers\.(\d+)\.(?:mlp|block_sparse_moe)\.experts\.(\d+)\.")


def _bytes(dtype: str) -> int:
    return _BYTES.get(dtype, 2)


def survey(folder: str | Path) -> dict:
    """Per-tensor header rows plus per-layer, per-expert and global summaries."""
    ck = wsl.Checkpoint(folder)
    dt = ck.dtypes()
    rows, layers, experts = [], {}, {}
    total = 0
    for name, canon in ck.canon.items():
        dtype, shape = dt[name]
        n = math.prod(shape)
        bytes_ = n * _bytes(dtype)
        total += bytes_
        li = N.layer_of(canon)
        row = {"name": name, "path": canon, "shape": list(shape), "dtype": dtype, "layer": li,
               "params": n, "bytes": bytes_}
        rows.append(row)
        if li is not None:
            layers.setdefault(li, 0)
            layers[li] += bytes_
        m = _EXPERT.match(canon)
        if m:
            key = (int(m.group(1)), int(m.group(2)))
            experts.setdefault(key, 0)
            experts[key] += bytes_
    cfg = ck.text_config()
    count = int(cfg.get("num_hidden_layers") or cfg.get("n_layer") or 0)
    expert_ids = sorted({e for _, e in experts})
    per_layer = {li: sorted(e for l, e in experts if l == li) for li in sorted({l for l, _ in experts})}
    num_experts = cfg.get("num_experts") or cfg.get("num_local_experts") or 0
    return {"tensors": rows, "total_bytes": total, "total_params": sum(r["params"] for r in rows),
            "layers": count, "layer_bytes": layers, "model_type": ck.config.get("model_type"),
            "experts": expert_ids, "experts_per_layer": per_layer, "num_experts": num_experts,
            "num_experts_per_tok": int(cfg.get("num_experts_per_tok") or 0)}


def _fit(size_bytes: int) -> dict:
    from ..registration import fit
    return fit(size_bytes)


def _fmt(n: int) -> str:
    for unit, div in (("B", 1), ("KB", 1024), ("MB", 1024 ** 2), ("GB", 1024 ** 3), ("TB", 1024 ** 4)):
        if n < 1024 * div or unit == "TB":
            return f"{n / div:.2f} {unit}"
    return f"{n} B"


def estimate(folder: str | Path, *, depth_n: int = 6, wanda_sparsity: float = 0.5, expert_keep: int | None = None,
             depth_criterion: str = "block_influence") -> dict:
    """All three methods' estimates for one checkpoint: sizes, what is removed, and whether each result fits."""
    s = survey(folder)
    return estimate_from(s, depth_n=depth_n, wanda_sparsity=wanda_sparsity, expert_keep=expert_keep,
                         depth_criterion=depth_criterion)


def survey_remote(repo: str) -> dict:
    """The same survey from Hub safetensors headers (HTTP range reads, no download)."""
    from huggingface_hub import get_safetensors_metadata, hf_hub_download
    meta = get_safetensors_metadata(repo)
    rows, layers, experts, total = [], {}, {}, 0
    for fm in meta.files_metadata.values():
        for k, t in fm.tensors.items():
            c = N.canonical(k)
            n = 1
            for s in t.shape:
                n *= s
            bytes_ = n * _bytes(t.dtype)
            total += bytes_
            li = N.layer_of(c)
            rows.append({"name": k, "path": c, "shape": list(t.shape), "dtype": t.dtype, "layer": li,
                         "params": n, "bytes": bytes_})
            if li is not None:
                layers.setdefault(li, 0)
                layers[li] += bytes_
            m = _EXPERT.match(c)
            if m:
                experts.setdefault((int(m.group(1)), int(m.group(2))), 0)
    import json
    cfg = json.loads(Path(hf_hub_download(repo, "config.json")).read_text())
    expert_ids = sorted({e for _, e in experts})
    per_layer = {li: sorted(e for l, e in experts if l == li) for li in sorted({l for l, _ in experts})}
    num_experts = cfg.get("num_experts") or cfg.get("num_local_experts") or 0
    return {"tensors": rows, "total_bytes": total, "total_params": sum(r["params"] for r in rows),
            "layers": int(cfg.get("num_hidden_layers") or cfg.get("n_layer") or 0), "layer_bytes": layers,
            "model_type": cfg.get("model_type"), "experts": expert_ids, "experts_per_layer": per_layer,
            "num_experts": num_experts, "num_experts_per_tok": int(cfg.get("num_experts_per_tok") or 0)}


def estimate_from(s: dict, *, depth_n: int = 6, wanda_sparsity: float = 0.5, expert_keep: int | None = None,
                  depth_criterion: str = "block_influence") -> dict:
    """The estimate for a survey dict: all three methods at the amounts given."""
    out = {"total_bytes": s["total_bytes"], "total_params": s["total_params"], "layers": s["layers"],
           "model_type": s["model_type"], "estimates": {}}
    out["estimates"]["depth"] = _depth(s, depth_n, depth_criterion)
    out["estimates"]["wanda"] = _wanda(s, wanda_sparsity)
    out["estimates"]["expert"] = _expert(s, expert_keep)
    return out


def _depth(s: dict, n: int, criterion: str) -> dict:
    blocks = {li: b for li, b in s["layer_bytes"].items()}
    L = s["layers"] or (max(blocks) + 1 if blocks else 0)
    if L < 1 or not blocks:
        return {"ok": False, "error": "No per-layer weights found: this checkpoint's blocks cannot be counted"}
    n = min(n, L - 1)
    if criterion == "deepest":
        removed = [i for i in range(L - 1 - n, L - 1)]
        saved = sum(blocks[i] for i in removed)
        size = s["total_bytes"] - saved
        range_ = None
    else:
        sizes = sorted(blocks.values())
        lo, hi = sum(sizes[:n]), sum(sizes[-n:])
        size = s["total_bytes"] - (lo + hi) / 2
        range_ = {"lo": s["total_bytes"] - hi, "hi": s["total_bytes"] - lo}
        removed = []
    frac = (s["total_bytes"] - size) / max(1, s["total_bytes"])
    return {"ok": True, "n": n, "removed": removed, "removed_frac": round(frac, 3), "size": int(size),
            "size_text": _fmt(int(size)), "range": range_ and {k: _fmt(v) for k, v in range_.items()},
            "fits": _fit(int(size))}


def _wanda(s: dict, sparsity: float) -> dict:
    # Wanda zeroes weights in the transformer blocks' matrices; embeddings, head and norms keep their values.
    linear = 0
    for t in s["tensors"]:
        c = t["path"]
        if t["layer"] is None or len(t["shape"]) != 2:
            continue
        if c.startswith(("layers.",)) and re.search(r"\.(?:weight)$", c) and "norm" not in c:
            linear += t["bytes"]
    size = s["total_bytes"] - linear * sparsity
    return {"ok": True, "sparsity": sparsity, "size": int(size), "size_text": _fmt(int(size)),
            "pruned_bytes": int(linear * sparsity), "fits": _fit(int(size)),
            "note": "the checkpoint file keeps its size: the zeroed weights are stored as zeros; a sparse runtime "
                    "or a compressed format is what turns the sparsity into saved bytes"}


def _expert(s: dict, keep: int | None) -> dict:
    E = s["num_experts"] or len(s["experts"])
    if not E:
        return {"ok": False, "error": "No mixture-of-experts weights found: this checkpoint has no experts to prune"}
    per_layer = s["experts_per_layer"]
    if per_layer and len({tuple(v) for v in per_layer.values()}) > 1:
        return {"ok": False, "error": "Expert sets differ between layers; expert pruning drops the same experts everywhere"}
    keep = min(keep or E, E)
    per = s["total_bytes"] / E if E else 0
    size = s["total_bytes"] - (E - keep) * per
    min_keep = s["num_experts_per_tok"] or 1
    return {"ok": True, "experts": E, "keep": keep, "dropped": E - keep, "size": int(size), "size_text": _fmt(int(size)),
            "fits": _fit(int(size)), "min_keep": min_keep,
            "note": "the router gate rows of the dropped experts go with them; the survivors are reindexed"}
