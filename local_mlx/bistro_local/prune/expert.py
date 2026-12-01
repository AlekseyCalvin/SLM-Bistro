"""Expert pruning for mixture-of-experts models (REAP, Lasby et al. 2025, arXiv:2510.13999).

REAP scores each expert by its router gate value times the norm of the input it would see, summed over the
calibration tokens and all layers; the least-used experts are dropped uniformly across layers, the survivors'
tensors are reindexed and the router rows are rewritten, exactly as Cerebras' published Qwen3-Coder-REAP checkpoints
do (128 → 103 experts, near-lossless). Works on the MoE families the app loads: Qwen2MoE / OLMoE (`mlp.gate` +
`mlp.experts.*`) and Mixtral (`block_sparse_moe.gate` + `block_sparse_moe.experts.*`).
"""
from __future__ import annotations

import re

import torch

from ..merge import names as N

_GATE = re.compile(r"^layers\.(\d+)\.(?:mlp|block_sparse_moe)\.(?:gate|router)\.weight$")
_EXPERT = re.compile(r"^layers\.(\d+)\.(?:mlp|block_sparse_moe)\.experts\.(\d+)\.(.*)$")


def _router_modules(model) -> tuple[dict, dict]:
    """gate modules per layer and the expert count from the module structure, by canonical names."""
    gates, experts = {}, {}
    for name, mod in model.named_modules():
        canon = N.canonical(name + (".weight" if hasattr(mod, "weight") else ""))
        m = _GATE.match(canon)
        if m and hasattr(mod, "weight"):
            gates[int(m.group(1))] = mod
            continue
        e = _EXPERT.match(canon)
        if e:
            li, ei = int(e.group(1)), int(e.group(2))
            experts.setdefault(li, set()).add(ei)
    return gates, experts


def measure(handle, windows_ids: list[list[int]]) -> dict:
    """Per-expert router-weighted input norms: Σ_tokens softmax-gate[e]·‖x‖₂, summed over layers."""
    gates, experts = _router_modules(handle.model)
    if not gates:
        raise ValueError("No MoE router found: this model is not a mixture of experts")
    layers = sorted(experts)
    count = {li: max(experts[li]) + 1 for li in layers}
    if len(set(count.values())) > 1:
        raise ValueError("Expert counts differ between layers; expert pruning drops the same experts everywhere")
    E = count[layers[0]]
    usage = torch.zeros(E, dtype=torch.float64)
    captured = {}

    def make_hook(li):
        def hook(m, args, out):
            x = args[0].detach() if isinstance(args[0], torch.Tensor) else args[0][0].detach()
            logits = out[0].detach() if isinstance(out, tuple) else out.detach()
            captured[li] = (x, logits)
        return hook

    hooks = [gate.register_forward_hook(make_hook(li)) for li, gate in gates.items()]
    try:
        with torch.no_grad():
            for ids in windows_ids:
                handle.model(torch.tensor([ids], device=handle.dev))
                for li, (x, logits) in captured.items():
                    probs = torch.softmax(logits.double().reshape(-1, E), dim=-1)
                    xn = x.double().reshape(-1, x.shape[-1]).norm(dim=-1)
                    usage += (probs * xn.unsqueeze(1)).sum(dim=0).cpu().to(torch.float64)
                captured.clear()
    finally:
        for h in hooks:
            h.remove()
    usage = usage / max(1, len(windows_ids))
    total = usage.sum()
    return {"usage": [float(u) for u in usage.tolist()],
            "share": [float(u / total) if total else 0.0 for u in usage.tolist()],
            "experts": E, "layers": layers}


def drop_experts(usage: dict, keep: int) -> list[int]:
    """The expert indexes to drop: the least-used, so exactly `keep` survive."""
    order = sorted(range(usage["experts"]), key=lambda e: usage["usage"][e])
    return sorted(order[: max(0, usage["experts"] - keep)])
