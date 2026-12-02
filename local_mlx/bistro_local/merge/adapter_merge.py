"""Merge one or more PEFT LoRA adapters into a float base checkpoint, locally or on a remote GPU.

Exact linear superposition: each adapter i is attached, scaled by its weight w_i
(w_i * lora_alpha / r), and merged in turn with `merge_and_unload(safe_merge=True)`.
Sequential scaled merging handles mixed ranks, different target-module sets, and
negative weights without SVD approximation error or holding multiple adapters in VRAM.

Can be invoked in-process via `run(spec, out, emit=...)` or as a standalone worker:
    python3 -B -m bistro_local.merge.adapter_merge /path/to/spec.json
When run as a script, emits one JSON event per line to stdout (`{"t", "kind", ...}`).
"""
from __future__ import annotations

import gc
import json
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Callable


def normalize_adapters(raw) -> list[dict]:
    """Validate and normalize adapter rows to [{path: str, weight: float}]."""
    if not isinstance(raw, list) or not raw:
        raise ValueError("Add at least one adapter to merge")
    rows: list[dict] = []
    for item in raw:
        if isinstance(item, str):
            path, w = item.strip(), 1.0
        elif isinstance(item, dict):
            path = str(item.get("path") or item.get("adapter") or item.get("repo") or "").strip()
            raw_w = item.get("weight", item.get("w", 1.0))
            w = 1.0 if raw_w in ("", None) else float(raw_w)
        else:
            continue
        if not path:
            continue
        if not (-10.0 <= w <= 10.0):
            raise ValueError(f"Adapter weight {w} for {path} must be between -10 and 10")
        rows.append({"path": path, "weight": w})
    if not rows:
        raise ValueError("Add at least one adapter to merge")
    return rows


def _model_card(base: str, adapters: list[dict], dtype: str, name: str) -> str:
    tags = ["merged", "lora", "slm-bistro", "athanor"]
    lines = [
        "---",
        f"base_model: {base}",
        "tags:",
        *[f"  - {t}" for t in tags],
        "---",
        "",
        f"# {name}",
        "",
        "Merged with **SLM Bistro · ATHANOR**.",
        "",
        f"- **Base model:** `{base}`",
        f"- **Precision:** `{dtype}`",
        "- **Adapters merged:**",
        *[f"  - `{a['path']}` (weight `{a['weight']}`)" for a in adapters],
        "",
    ]
    return "\n".join(lines)


def _scale_adapter_modules(peft_model, adapter_name: str, weight: float) -> int:
    """Scale PEFT LoRA layer scaling factors in place by `weight`. Returns count of scaled layers."""
    if weight == 1.0:
        return 0
    scaled = 0
    for module in peft_model.modules():
        sc = getattr(module, "scaling", None)
        if isinstance(sc, dict) and adapter_name in sc:
            sc[adapter_name] = float(sc[adapter_name]) * float(weight)
            scaled += 1
    return scaled


def _pick_device(requested: str, torch):
    req = (requested or "auto").strip().lower()
    if req == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but no CUDA GPU is available on this machine")
        return "cuda"
    if req == "mps":
        if not (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()):
            raise RuntimeError("Apple GPU (MPS) was requested but is unavailable")
        return "mps"
    if req == "cpu":
        return "cpu"
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def upload_folder_to_hub(
    folder: Path,
    hub_repo: str,
    *,
    private: bool = True,
    token: str | None = None,
    emit: Callable | None = None,
) -> dict:
    """Create (or reuse) a Hub model repo and upload `folder` to it."""
    repo = str(hub_repo or "").strip()
    if not repo or "/" not in repo:
        raise ValueError("Hub repository must be in the form `owner/name`")
    from huggingface_hub import HfApi

    tok = token or os.environ.get("HF_TOKEN") or None
    if not tok:
        try:
            from .. import account
            tok = account.token_in_memory()
        except Exception:
            tok = None
    if not tok:
        raise ValueError("Sign in to Hugging Face first (masthead account button) to upload a merged model.")
    api = HfApi(token=tok)
    if emit:
        emit("stage", text=f"uploading merged checkpoint to {repo} ({'private' if private else 'public'})")
    api.create_repo(repo_id=repo, repo_type="model", private=bool(private), exist_ok=True)
    commit = api.upload_folder(
        repo_id=repo,
        repo_type="model",
        folder_path=str(folder),
        ignore_patterns=["optimizer*", "scheduler*", "rng_state*", "._*", "*.tmp", "*.partial"],
    )
    url = f"https://huggingface.co/{repo}"
    if emit:
        emit("uploaded", repo=repo, private=bool(private), url=url, commit=str(getattr(commit, "oid", "") or ""))
    return {"repo": repo, "private": bool(private), "url": url}


def delete_hub_repo(hub_repo: str, *, token: str | None = None) -> dict:
    """Delete a model repository on the Hugging Face Hub."""
    repo = str(hub_repo or "").strip()
    if not repo or "/" not in repo:
        raise ValueError("Hub repository must be in the form `owner/name`")
    from huggingface_hub import HfApi

    tok = token or os.environ.get("HF_TOKEN") or None
    if not tok:
        try:
            from .. import account
            tok = account.token_in_memory()
        except Exception:
            tok = None
    if not tok:
        raise ValueError("Sign in to Hugging Face first to delete a Hub repository.")
    api = HfApi(token=tok)
    api.delete_repo(repo_id=repo, repo_type="model", missing_ok=True)
    return {"deleted_repo": repo}


def run(spec: dict, out: Path, emit: Callable) -> dict:
    """Execute an adapter merge into `out` (and optionally upload to Hugging Face Hub)."""
    import torch
    from peft import PeftModel
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    base = str(spec.get("base") or "").strip()
    if not base:
        raise ValueError("Choose a float base model")
    adapters = normalize_adapters(spec.get("adapters"))
    dtype_name = str(spec.get("dtype") or "bfloat16").strip().lower()
    if dtype_name not in ("bfloat16", "float16", "float32"):
        raise ValueError("Precision must be bfloat16, float16 or float32")
    dtype = getattr(torch, dtype_name)
    dev = _pick_device(str(spec.get("device") or "auto"), torch)
    tok = os.environ.get("HF_TOKEN") or None

    emit("stage", text=f"loading base model {base} ({dtype_name} on {dev})")
    cfg = AutoConfig.from_pretrained(base, trust_remote_code=True, token=tok)
    if getattr(cfg, "quantization_config", None):
        raise ValueError(
            f"{base} is pre-quantized; choose an unquantized float base checkpoint (e.g. bf16) to merge adapters."
        )

    load_kw: dict = {"trust_remote_code": True, "low_cpu_mem_usage": True, "dtype": dtype, "token": tok}
    # Place directly on CUDA when VRAM comfortably holds the bf16 base + LoRA overhead; otherwise keep on CPU.
    use_device = dev
    if dev == "cuda":
        try:
            free_bytes, total_bytes = torch.cuda.mem_get_info()
            emit("log", text=f"CUDA GPU: {torch.cuda.get_device_name(0)} · {free_bytes / (1024**3):.1f} GiB free / {total_bytes / (1024**3):.1f} GiB total")
            # Keep safe: load on CPU first, move to CUDA if it fits cleanly, or merge layerwise on CUDA/CPU.
            if free_bytes >= 18 * (1024 ** 3):
                load_kw["device_map"] = {"": 0}
            else:
                use_device = "cpu"
                emit("log", text="Merging on host CPU RAM so the full float base does not exceed GPU VRAM")
        except Exception:
            use_device = "cpu"

    t0 = time.monotonic()
    model = AutoModelForCausalLM.from_pretrained(base, **load_kw)
    emit("log", text=f"Base loaded in {time.monotonic() - t0:.1f}s ({dtype_name}, {use_device})")

    applied: list[dict] = []
    for idx, row in enumerate(adapters):
        ap = row["path"]
        w = float(row["weight"])
        if w == 0.0:
            emit("log", text=f"Skipping {ap} (weight 0)")
            continue
        aname = f"a{idx}"
        emit("stage", text=f"merging adapter {idx + 1}/{len(adapters)}: {ap} (weight {w:g})")
        t_a = time.monotonic()
        peft_kw = {"adapter_name": aname, "is_trainable": False}
        if not Path(ap).exists():
            peft_kw["token"] = tok
        pm = PeftModel.from_pretrained(model, ap, **peft_kw)
        n_scaled = _scale_adapter_modules(pm, aname, w)
        if w != 1.0 and n_scaled == 0:
            emit("log", text=f"Note: adapter {ap} has no LoRA scaling dict; merged at native weight")
        model = pm.merge_and_unload(safe_merge=True)
        applied.append({"path": ap, "weight": w, "scaled_layers": n_scaled})
        emit("log", text=f"Merged {ap} (weight {w:g}, {n_scaled} scaled modules) in {time.monotonic() - t_a:.1f}s")
        del pm
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    if not applied:
        raise ValueError("Every adapter had weight 0; nothing was merged.")

    emit("stage", text=f"writing merged safetensors ({dtype_name})")
    out.mkdir(parents=True, exist_ok=True)
    if dtype_name == "bfloat16" and getattr(model, "dtype", None) != torch.bfloat16:
        model = model.to(torch.bfloat16)
    elif dtype_name == "float16" and getattr(model, "dtype", None) != torch.float16:
        model = model.to(torch.float16)
    model.config.use_cache = True
    t_s = time.monotonic()
    # save_pretrained serializes safetensors shards directly without duplicating the full model on host RAM.
    model.save_pretrained(out, safe_serialization=True, max_shard_size="4GB")
    if getattr(model, "generation_config", None) is not None:
        try:
            model.generation_config.save_pretrained(out)
        except Exception:
            pass
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    AutoTokenizer.from_pretrained(base, trust_remote_code=True, token=tok).save_pretrained(out)
    meta = {
        "tool": "SLM Bistro · ATHANOR · Adapter Merge",
        "base": base,
        "dtype": dtype_name,
        "adapters": applied,
        "name": spec.get("name") or out.name,
        "created_at": time.time(),
    }
    (out / "athanor_merge.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    (out / "README.md").write_text(
        _model_card(base, applied, dtype_name, str(spec.get("name") or out.name)),
        encoding="utf-8",
    )
    shards = sorted(out.glob("*.safetensors"))
    total_bytes = sum(f.stat().st_size for f in shards)
    emit("log", text=f"Saved {len(shards)} safetensors shard(s) ({total_bytes / (1024**3):.2f} GiB) in {time.monotonic() - t_s:.1f}s")

    uploaded = None
    if spec.get("push") and spec.get("hub_repo"):
        uploaded = upload_folder_to_hub(
            out,
            str(spec["hub_repo"]),
            private=bool(spec.get("hub_private", True)),
            token=tok,
            emit=emit,
        )
        emit("log", text=f"Uploaded to {uploaded['url']} ({'private' if uploaded['private'] else 'public'})")

    return {
        "path": str(out),
        "base": base,
        "dtype": dtype_name,
        "adapters": applied,
        "shards": len(shards),
        "size_bytes": total_bytes,
        "uploaded": uploaded,
    }


def _cli_emit(kind: str, **kw):
    print(json.dumps({"t": time.time(), "kind": kind, **kw}, default=str), flush=True)


def main(spec_path: str) -> int:
    spec = json.loads(Path(spec_path).read_text(encoding="utf-8"))
    out = Path(spec["output_dir"])
    try:
        res = run(spec, out, _cli_emit)
        _cli_emit(
            "artifact",
            path=res["path"],
            base=res["base"],
            dtype=res["dtype"],
            adapters=res["adapters"],
            size_bytes=res["size_bytes"],
            hub_repo=(res.get("uploaded") or {}).get("repo", ""),
            hub_private=(res.get("uploaded") or {}).get("private", True),
        )
        # If running on a remote machine and keep_local is False (default when pushing to Hub),
        # remove the large temporary checkpoint folder once uploaded to free VM disk.
        if spec.get("cleanup_after_upload") and res.get("uploaded"):
            shutil.rmtree(out, ignore_errors=True)
            _cli_emit("log", text="Removed temporary merged checkpoint on the remote machine after Hub upload")
        _cli_emit("done", text="finished")
        return 0
    except BaseException as exc:
        _cli_emit("error", text=f"{type(exc).__name__}: {exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1]))
