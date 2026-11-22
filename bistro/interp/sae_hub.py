"""Hub SAE discovery and loading: curated presets for small CPU hosts, repo inspection (one entry per SAE folder
or file), and download of just the files one SAE needs (config + weights, never the whole repo)."""
from __future__ import annotations

import json
import os
import re
from collections import OrderedDict
from typing import Any

from .sae import SAE, _load_tensors, build_sae

WEIGHT_EXT = (".safetensors", ".pt", ".pth", ".bin", ".npz")
CFG_NAMES = ("cfg.json", "config.json", "sae_config.json", "hparams.json", "hyperparams.json", "bistro_sae.json")
NOT_SAE = ("sparsity", "optimizer", "scheduler", "rng_state", "training_args", "value_head", "adapter_model")

# label → (repo, sae_id, base model repo, config overrides). Sizes/hooks from the repos' own configs.
SAE_PRESETS: "OrderedDict[str, dict[str, Any]]" = OrderedDict([
    ("GPT-2 small · L0–11 resid_pre · ReLU 24k (jbloom res-jb)", dict(
        repo="jbloom/GPT2-Small-SAEs-Reformatted", sae_id="blocks.6.hook_resid_pre", base="openai-community/gpt2")),
    ("Pythia-70M · L3 MLP neurons · ReLU 8k (lovish)", dict(
        repo="lovish/SAE-pythia-70m-L3-6", sae_id="", base="EleutherAI/pythia-70m")),
    ("Pythia-70M · L5 MLP neurons · ReLU 8k (lovish)", dict(
        repo="lovish/SAE-pythia-70m-L5-110", sae_id="", base="EleutherAI/pythia-70m")),
    ("Pythia-160M-deduped · L8 resid · TopK k30 4k (XiangPan)", dict(
        repo="XiangPan/pythia-160m-deduped-saes",
        sae_id="top_k/k-30_dict_size-4096_diversity_type-decoder_reg_diversity_scale-10.0_seed-4",
        base="EleutherAI/pythia-160m-deduped")),
    ("TinyStories-2L-33M · L1 MLP neurons · 16k (lovish)", dict(
        repo="lovish/SAE-tiny-stories-2L-33M-L1-291", sae_id="", base="roneneldan/TinyStories-2Layers-33M")),
    ("Qwen2.5-0.5B-Instruct · L12 resid · ReLU 14k (aditya123579)", dict(
        repo="aditya123579/qwen25-05b-sae-l12", sae_id="", base="Qwen/Qwen2.5-0.5B-Instruct")),
    ("Qwen3-0.6B · L18 resid · ReLU 16k (aditya123579)", dict(
        repo="aditya123579/qwen3-06b-sae-l18", sae_id="", base="Qwen/Qwen3-0.6B")),
    ("Qwen3-0.6B · L7/14/21 resid · BatchTopK 8k (japhba)", dict(
        repo="japhba/qwen3-0.6b-saes", sae_id="saes_Qwen_Qwen3-0.6B_batch_top_k/resid_post_layer_14/trainer_0",
        base="Qwen/Qwen3-0.6B")),
    ("Qwen3-0.6B · L0–27 resid · TopK k16 32k (gzxiong)", dict(
        repo="gzxiong/sae-qwen3-0.6b", sae_id="layers.14", base="Qwen/Qwen3-0.6B")),
    ("Qwen3.5-0.8B · L5/11/17 resid · BatchTopK-Matryoshka 65k (decoderesearch)", dict(
        repo="decoderesearch/qwen-3.5-saes", sae_id="qwen-3.5-0.8b/btk-mat-layer-11-k-100", base="Qwen/Qwen3.5-0.8B")),
    ("Qwen3-1.7B · L7/14/21 resid · BatchTopK 16k (Karvonen)", dict(
        repo="adamkarvonen/qwen3-1.7b-saes", sae_id="saes_Qwen_Qwen3-1.7B_batch_top_k/resid_post_layer_14/trainer_0",
        base="Qwen/Qwen3-1.7B")),
    ("Qwen3-1.7B-Base · L0–27 resid · TopK k100 32k (Qwen SAE-Res)", dict(
        repo="Qwen/SAE-Res-Qwen3-1.7B-Base-W32K-L0_100", sae_id="layer14.sae.pt", base="Qwen/Qwen3-1.7B-Base")),
    ("Qwen3.5-2B-Base · L0–23 resid · TopK k50 32k (Qwen SAE-Res)", dict(
        repo="Qwen/SAE-Res-Qwen3.5-2B-Base-W32K-L0_50", sae_id="layer12.sae.pt", base="Qwen/Qwen3.5-2B-Base")),
    ("Qwen3.5-2B · L0–23 resid · TopK k100 32k (Qwen SAE-Res, the QwenScope demo pairing)", dict(
        repo="Qwen/SAE-Res-Qwen3.5-2B-Base-W32K-L0_100", sae_id="layer12.sae.pt", base="Qwen/Qwen3.5-2B")),
])
CUSTOM = "custom (any Hub repo or local folder)"


def _api(token: str | None):
    from huggingface_hub import HfApi

    return HfApi(token=token or None)


def _is_weight(path: str) -> bool:
    b = os.path.basename(path).lower()
    return b.endswith(WEIGHT_EXT) and not any(x in b for x in NOT_SAE) and not b.startswith(("tokenizer", "model-0", "pytorch_model-0"))


def list_saes(repo: str, token: str | None = None) -> list[str]:
    """Every SAE in a repo or local folder: folders holding one weight file, or individual per-layer weight files."""
    if os.path.isdir(repo):
        files = [os.path.relpath(os.path.join(r, f), repo) for r, _, fs in os.walk(repo) for f in fs]
    else:
        files = _api(token).list_repo_files(repo)
    weights = [f for f in files if _is_weight(f)]
    by_dir: dict[str, list[str]] = {}
    for f in weights:
        by_dir.setdefault(os.path.dirname(f), []).append(f)
    out: list[str] = []
    for d, ws in sorted(by_dir.items()):
        if d.split("/")[-1] == "checkpoints" and len(ws) > 1:
            out += sorted(ws, key=_num_key)           # dictionary_learning training snapshots: keep each
        elif len(ws) == 1:
            out.append(d if d else ws[0])
        else:
            out += sorted(ws, key=_num_key)           # one file per layer (e.g. layer12.sae.pt)
    return out


def _num_key(s: str):
    return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", s)]


def _pick_files(files: list[str], sae_id: str) -> tuple[str | None, list[str]]:
    """Weight file and candidate config files for one SAE id (a folder or a file path inside the repo)."""
    sid = sae_id.strip("/")
    if sid and any(f == sid for f in files):
        wfile = sid
        folder = os.path.dirname(sid)
    else:
        folder = sid
        inside = [f for f in files if os.path.dirname(f) == folder and _is_weight(f)]
        pref = ("sae_weights.safetensors", "sae.safetensors", "ae.safetensors", "params.npz", "model.safetensors", "ae.pt")
        wfile = next((f for p in pref for f in inside if os.path.basename(f) == p), None) or (inside[0] if inside else None)
    cfgs = []
    d = folder
    while True:
        cfgs += [f"{d}/{n}" if d else n for n in CFG_NAMES if (f"{d}/{n}" if d else n) in files]
        if not d:
            break
        d = os.path.dirname(d)
    return wfile, cfgs


def _match_id(sae_id: str, ids: list[str]) -> str:
    """Exact SAE id, the repo's only SAE when none is given, or the unique id ending with what was typed."""
    sid = (sae_id or "").strip().strip("/")
    if sid in ids:
        return sid
    if not sid:
        if len(ids) == 1:
            return ids[0]
        raise FileNotFoundError(f"This repo holds {len(ids)} SAEs; pick one: {ids[:12]}{' …' if len(ids) > 12 else ''}")
    hits = [i for i in ids if i.endswith(sid) or i.endswith(sid + "/")] or [i for i in ids if sid in i]
    if len(hits) == 1:
        return hits[0]
    if hits:
        raise FileNotFoundError(f"`{sid}` matches {len(hits)} SAEs: {hits[:8]}")
    return sid


def resolve_sae(repo: str, sae_id: str = "", token: str | None = None) -> tuple[str, list[str]]:
    """Local paths of the weight file and the config chain (nearest folder first) for one SAE, downloading if needed."""
    sae_id = _match_id(sae_id, list_saes(repo, token))
    if os.path.isdir(repo):
        files = [os.path.relpath(os.path.join(r, f), repo) for r, _, fs in os.walk(repo) for f in fs]
        w, cfgs = _pick_files(files, sae_id)
        if w is None:
            raise FileNotFoundError(f"No SAE weights for `{sae_id or '(root)'}` in `{repo}`")
        return os.path.join(repo, w), [os.path.join(repo, c) for c in cfgs]
    from huggingface_hub import hf_hub_download

    files = _api(token).list_repo_files(repo)
    w, cfgs = _pick_files(files, sae_id)
    if w is None:
        cands = list_saes(repo, token)
        raise FileNotFoundError(f"No SAE weights for `{sae_id or '(root)'}` in `{repo}`. Available: {cands[:12]}")
    loc_cfgs = [hf_hub_download(repo, c, token=token or None) for c in cfgs]
    loc_w = hf_hub_download(repo, w, token=token or None)
    return loc_w, loc_cfgs


def load_sae(repo: str, sae_id: str = "", token: str | None = None, overrides: dict[str, Any] | None = None) -> SAE:
    """Download (or read) one SAE and build it in SAELens conventions, whatever its source layout."""
    wpath, cfg_paths = resolve_sae(repo, sae_id, token)
    cfg_raw: dict[str, Any] = {}
    order = sorted(reversed(cfg_paths), key=lambda c: os.path.basename(c) == "bistro_sae.json")
    for cp in order:                          # outer configs first, nearest folder wins, Bistro's own file last
        try:
            cfg_raw.update(json.load(open(cp, encoding="utf-8")))
        except Exception:
            pass
    if overrides:
        cfg_raw.update(overrides)
    tensors = _load_tensors(wpath)
    sid = sae_id or os.path.basename(wpath)
    sae = build_sae(cfg_raw, tensors, source=repo, sae_id=sid)
    sae.cfg.notes = f"weights: {os.path.basename(wpath)} · config: {', '.join(os.path.basename(c) for c in cfg_paths) or 'none (inferred from shapes)'}"
    return sae
