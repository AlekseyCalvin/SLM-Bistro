"""Wanda (Sun et al. 2023, arXiv:2306.11695): prune weights by |W|·‖X‖₂ per output row, no weight update.

The paper calibrates on 128 sequences of 2048 C4 tokens; the app's defaults are small so a first run is quick, and
the calibration fields are editable. Unstructured sparsity keeps the top (1−s)·in features per row; 2:4 keeps the two
largest scores in each group of four consecutive input features (hardware-supported on Ampere-and-newer NVIDIA GPUs).
Embeddings, the head and norms stay dense. The saved checkpoint stores the zeroed weights as zeros: the file keeps
its size; the sparsity pays off in a sparse runtime or a compressed format, which the estimate says plainly.
"""
from __future__ import annotations

import math
from pathlib import Path

import torch

from ..merge import names as N


def _linear_layers(model) -> list[tuple[str, torch.nn.Module]]:
    out = []
    for name, mod in model.named_modules():
        w = getattr(mod, "weight", None)
        if w is None or w.ndim != 2:
            continue
        canon = N.canonical(name + ".weight")
        if canon in ("embed", "head", "norm") or "norm" in canon:
            continue
        if not canon.startswith("layers."):
            continue   # vision towers, projectors and the like stay dense
        out.append((name + ".weight", mod))
    return out


def _norm2(handle, windows_ids: list[list[int]]) -> dict:
    """‖X‖₂ per input feature for every prunable linear layer, accumulated over the calibration windows."""
    acc = {}
    hooks = []
    for tname, mod in _linear_layers(handle.model):
        def hook(m, args, out, tname=tname):
            x = args[0].detach().float()
            x = x.reshape(-1, x.shape[-1])
            sums = x.pow(2).sum(0)
            if tname not in acc:
                acc[tname] = sums
            else:
                acc[tname] += sums
        hooks.append(mod.register_forward_hook(hook))
    try:
        with torch.no_grad():
            for ids in windows_ids:
                handle.model(torch.tensor([ids], device=handle.dev))
    finally:
        for h in hooks:
            h.remove()
    return {k: v.sqrt().cpu() for k, v in acc.items()}


def prune(handle, sparsity: float, pattern: str, windows_ids: list[list[int]]) -> dict:
    """Score every prunable layer and apply the mask in place. Returns name → pruned float tensor."""
    norms = _norm2(handle, windows_ids)
    changed = {}
    report = []
    for tname, mod in _linear_layers(handle.model):
        if tname not in norms:
            continue
        w = mod.weight.data.float().cpu()
        x = norms[tname].to(w.device)
        score = w.abs() * x.unsqueeze(0).clamp_min(1e-12)
        if pattern == "2:4":
            if w.shape[1] % 4 != 0:
                raise ValueError(f"{tname}: 2:4 needs an input width divisible by 4, it is {w.shape[1]}")
            keep = torch.zeros_like(score, dtype=torch.bool)
            for g in range(0, w.shape[1], 4):
                block = score[:, g:g + 4]
                top = block.topk(2, dim=1).indices
                keep[:, g:g + 4].scatter_(1, top, True)
            mask = keep
        else:
            k = max(1, math.ceil(w.shape[1] * (1 - sparsity)))
            k = min(k, w.shape[1] - 1)
            _, idx = score.topk(k, dim=1)
            mask = torch.zeros_like(score, dtype=torch.bool).scatter_(1, idx, True)
        w = w * mask
        changed[tname] = w
        actual = 1 - mask.float().mean().item()
        report.append({"tensor": tname, "shape": list(w.shape), "sparsity": round(actual, 4)})
    return changed, report
