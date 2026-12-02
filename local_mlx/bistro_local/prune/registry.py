"""The pruning method registry and the published healing recipe: plain data, host-safe (no torch).

The page draws the Prune stage's fields from this, the estimate route reads the method list, and the healing button
turns `healing()` into an ATELIER draft. Published figures are cited inline; the sources live in
`sources_local.py` (local) and `bistro/sources.py` (Space).
"""
from __future__ import annotations

import json
from pathlib import Path

# ATELIER's recipe for healing a depth-pruned model, straight from Gromov et al. 2024 (arXiv:2403.17887v2,
# Appendix B): QLoRA, rank 64, α = rank, dropout 0.05, LoRA on the FFN modules only, C4 data, global batch 16,
# 5000 steps, cosine schedule, 100 warm-up steps, peak LR 3e-4 (the models' pretraining rate; 2e-4 for Phi-2).
# C4 is not gated (Hub API, 2026-12-01: gated False, ODC-BY), so the pre-filled data is allenai/c4 config "en",
# streamed — nothing large downloads; the built-in general-text corpus is the offline fallback. Every number is
# editable in ATELIER before the run starts.
def healing() -> dict:
    return {
        "name": "Heal after depth pruning · Gromov et al. 2024",
        "source": "arXiv:2403.17887 Appendix B (QLoRA r64, α=r, dropout 0.05, FFN-only, C4, batch 16, 5000 steps, cosine, warm-up 100, peak LR 3e-4). The paper trains on a 4-bit base (QLoRA); the pre-fill uses plain LoRA because merging a 4-bit base dequantizes it and keeps the quantization error (see the note). Switch Adapter to QLoRA on a GPU if you want the paper's exact base.",
        "data_note": "The paper healed on C4; the default Data is allenai/c4 (config en, streamed — nothing large downloads, not gated, ODC-BY), and without a connection it falls back to the app's built-in general-text corpus. The paper healed on 164M–328M C4 tokens; scale the row cap and steps for the full effect.",
        "spec": {
            "method": "cpt",
            "adapter": "lora",
            "lora_r": 64,
            "lora_alpha": 64,
            "lora_dropout": 0.05,
            "target_modules": ["gate_proj", "up_proj", "down_proj"],
            "data": "allenai/c4",
            "data_subset": "en",
            "data_split": "train",
            "streaming": True,
            "max_samples": 2000,
            "shuffle": False,
            "batch_size": 1,
            "grad_accum": 16,
            "max_length": 2048,
            "truncation": "keep_end",
            "learning_rate": 3e-4,
            "scheduler": "cosine",
            "warmup": 0.02,
            "max_steps": 5000,
            "eval": "none",
            "log_every": 25,
            "save_every": 0,
            "merge_when_done": True,
            "merged_precision": "bfloat16",
            "target": "auto",
        },
    }


METHODS = [
    {
        "id": "depth",
        "label": "Depth · drop blocks",
        "family": "structured",
        "summary": "Remove whole blocks that change the hidden state least; heal afterwards with a short LoRA run",
        "source": "Men et al. 2024 (ShortGPT, arXiv:2403.03853); Gromov et al. 2024 (arXiv:2403.17887)",
        "links": [["ShortGPT · Men et al. 2024", "https://arxiv.org/abs/2403.03853"],
                  ["Gromov et al. 2024", "https://arxiv.org/abs/2403.17887"]],
        "frameworks": ["torch", "mlx"],
        "healing": "depth",
        "criteria": [
            ["Block influence", "block_influence",
             "Remove the n blocks whose output is closest to their input: 1 − mean cosine, ShortGPT's metric"],
            ["Angular distance · run", "angular",
             "Remove the contiguous run of n blocks with the smallest angular distance across it: Gromov et al.'s d(x(ℓ), x(ℓ+n)) on the final token"],
            ["Deepest · simple", "deepest",
             "Remove the deepest n blocks above the last one: the paper's simple heuristic, which needs no scoring"],
        ],
    },
    {
        "id": "wanda",
        "label": "Wanda · sparse weights",
        "family": "unstructured",
        "summary": "Zero the smallest |W|·‖X‖₂ weights per output, to a chosen sparsity or a 2:4 pattern; no weight update",
        "source": "Sun et al. 2023, A Simple and Effective Pruning Approach for LLMs (arXiv:2306.11695, ICLR 2024)",
        "links": [["Wanda · Sun et al. 2023", "https://arxiv.org/abs/2306.11695"],
                  ["Reference code", "https://github.com/locuslab/wanda"]],
        "frameworks": ["torch"],
        "patterns": [["Unstructured", "unstructured"], ["2:4 · four out of two", "2:4"]],
    },
    {
        "id": "expert",
        "label": "Experts · MoE",
        "family": "structured",
        "summary": "Drop the experts the router uses least (router weight × input norm, per REAP), reindex the rest, rewrite the gate",
        "source": "Lasby et al. 2025, REAP the Experts (arXiv:2510.13999); Qwen3-Coder-REAP-25B-A3B model card",
        "links": [["REAP · Lasby et al. 2025", "https://arxiv.org/abs/2510.13999"],
                  ["Qwen3-Coder-REAP-25B-A3B", "https://huggingface.co/cerebras/Qwen3-Coder-REAP-25B-A3B"]],
        "frameworks": ["torch"],
    },
]

BY_ID = {m["id"]: m for m in METHODS}


def frameworks(method: str) -> list[str]:
    m = BY_ID.get(method)
    return m["frameworks"] if m else []


def method_ids() -> list[str]:
    return [m["id"] for m in METHODS]


def catalog() -> dict:
    """The prune part of /api/athanor/catalog: methods with their choices, and the healing recipe."""
    return {"methods": METHODS, "healing": healing(), "sources": {
        "depth": "Men et al. 2024 arXiv:2403.03853 · Gromov et al. 2024 arXiv:2403.17887",
        "wanda": "Sun et al. 2023 arXiv:2306.11695",
        "expert": "Lasby et al. 2025 arXiv:2510.13999 (REAP)",
    }}


def validate(spec: dict) -> dict:
    """Check a prune spec on the host: types and bounds only; models and weights are the child's business."""
    if not isinstance(spec, dict):
        raise ValueError("A job spec must be an object")
    kind = spec.get("kind")
    if kind != "prune":
        raise ValueError("kind is prune")
    if not isinstance(spec.get("name"), str) or not spec["name"].strip():
        raise ValueError("Name the output")
    mode = spec.get("mode") or "run"
    if mode not in ("run", "score", "compare"):
        raise ValueError("mode is run, score or compare")
    if mode == "compare":
        models = spec.get("models")
        if not isinstance(models, list) or len(models) < 2 or any(not isinstance(x, str) or not x.strip() for x in models):
            raise ValueError("A comparison needs the original and at least two pruned or healed models")
        if not isinstance(spec.get("base"), str) or not spec["base"].strip():
            raise ValueError("Choose a base model")
        return spec
    if not isinstance(spec.get("base"), str) or not spec["base"].strip():
        raise ValueError("Choose a base model")
    fw = spec.get("framework") or "auto"
    if fw not in ("auto", "torch", "mlx"):
        raise ValueError("Framework is auto, torch or mlx")
    method = spec.get("method")
    if method not in BY_ID:
        raise ValueError("Method is depth, wanda or expert")
    if fw != "auto" and fw not in BY_ID[method]["frameworks"]:
        raise ValueError(f"{BY_ID[method]['label']} scores with {' and '.join(BY_ID[method]['frameworks'])}, not {fw}")
    dev = spec.get("device") or "auto"
    if dev not in ("auto", "cpu", "mps", "cuda"):
        raise ValueError("Device is auto, cpu, mps or cuda")
    cal = spec.get("calibration") or {}
    for key, lo, hi, name in (("samples", 1, 64, "Calibration samples"), ("tokens", 32, 4096, "Calibration tokens")):
        n = cal.get(key, {"samples": 4, "tokens": 128}[key])
        if type(n) is not int or not lo <= n <= hi:
            raise ValueError(f"{name} must be an integer between {lo} and {hi}")
    seed = cal.get("seed", 0)
    if type(seed) is not int:
        raise ValueError("Calibration seed must be a whole number")
    for key in ("goal_prompts", "keep_prompts"):
        if key in spec and (not isinstance(spec[key], list) or any(not isinstance(x, str) or not x.strip() for x in spec[key])):
            raise ValueError(f"{key} must be a list of nonempty strings")
    n = spec.get("max_new_tokens", 80)
    if type(n) is not int or not 8 <= n <= 4096:
        raise ValueError("Answer length must be an integer between 8 and 4096")
    if method == "depth":
        d = spec.get("depth") or {}
        criterion = d.get("criterion") or "block_influence"
        if criterion not in ("block_influence", "angular", "deepest"):
            raise ValueError("Criterion is block influence, angular distance or deepest")
        blocks = str(d.get("blocks") or "").strip()
        if blocks:
            for part in blocks.split(","):
                part = part.strip()
                if not part:
                    continue
                if "-" in part:
                    a, _, b = part.partition("-")
                    if not (a.isdigit() and b.isdigit() and int(a) <= int(b)):
                        raise ValueError("Blocks are indices and ranges like 4,7 or 10-14")
                elif not part.isdigit():
                    raise ValueError("Blocks are indices and ranges like 4,7 or 10-14")
        if not blocks:
            k = d.get("n", 6)
            if type(k) is not int or not 1 <= k <= 256:
                raise ValueError("Blocks to remove must be an integer between 1 and 256")
    elif method == "wanda":
        w = spec.get("wanda") or {}
        s = w.get("sparsity", 0.5)
        if not (isinstance(s, (int, float)) and 0.1 <= float(s) <= 0.9):
            raise ValueError("Sparsity must be between 0.1 and 0.9")
        if w.get("pattern", "unstructured") not in ("unstructured", "2:4"):
            raise ValueError("Pattern is unstructured or 2:4")
    elif method == "expert":
        e = spec.get("expert") or {}
        keep = e.get("keep")
        if type(keep) is not int or keep < 1:
            raise ValueError("Experts to keep must be a whole number of at least 1")
    return spec


def _info(artifact: dict) -> dict:
    """The prune_info.json a finished prune job leaves beside its weights."""
    return {
        "tool": "SLM Bistro · ATHANOR · Prune",
        "created": artifact.get("created", ""),
        **{k: artifact[k] for k in artifact if k not in ("created",)},
    }


def write_info(folder: str | Path, artifact: dict) -> Path:
    p = Path(folder) / "prune_info.json"
    p.write_text(json.dumps(_info(artifact), indent=1, default=str))
    return p
