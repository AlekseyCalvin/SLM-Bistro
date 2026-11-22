"""CPU Pre-Quantization, Hub Repository Publisher, and Multi-LoRA / PEFT Adapter Co-Loading & Mixing."""
import gc
import json
import os
import re
import shutil
import time
from typing import Any

import torch
import torch.nn as nn
from huggingface_hub import HfApi

from .config import ADAPTER_DIR, QUANT_DIR
from .cpu_kernels import dynamic_int8_inplace
from .engine import ENGINE, LoadedBundle
from .telemetry import log_space


def _tensor_bytes(t: Any) -> int:
    data = getattr(t, "_data", None)
    if data is not None:
        inner = _tensor_bytes(data)
        scale = getattr(t, "_scale", None)
        s_bytes = _tensor_bytes(scale) if scale is not None else 0
        return inner + s_bytes
    if hasattr(t, "numel") and hasattr(t, "element_size"):
        return int(t.numel() * t.element_size())
    return 0


def model_footprint_mb(model: nn.Module) -> float:
    """Calculate total parameter + buffer memory footprint in MB (including packed QBytesTensor storage)."""
    total_bytes = 0
    for p in model.parameters():
        total_bytes += _tensor_bytes(p)
    for b in model.buffers():
        total_bytes += _tensor_bytes(b)
    return round(total_bytes / (1024 ** 2), 2)


def quantize_and_optionally_push(
    scheme: str,
    push_to_hub: bool,
    target_repo_id: str,
    hf_write_token: str,
    private_repo: bool = True,
    nq_kwargs: dict | None = None,
    progress=None,
) -> str:
    """Quantize the currently loaded model on CPU and optionally save & push to a new Hugging Face Hub repo.
    `nq_kwargs` (NanoQuant only) are forwarded to `nanoquant.nanoquant_compress`; `progress(str)` receives log lines."""
    bundle = ENGINE.current
    if bundle is None or bundle.model is None:
        raise ValueError("Load a model in the Bistro first before running pre-quantization.")

    base_repo = bundle.repo_id
    sc = (scheme or "quanto_int8").lower().strip()

    # If the model in RAM was already quantized to a non-reversible format, reload clean weights first
    # (NanoQuant factorises full-precision weights, so it always starts from a clean float32 copy)
    as_loaded = sc.startswith("as loaded")
    if as_loaded and bundle.quant_mode in ("none", ""):
        raise ValueError("The model in RAM is not quantized: pick a scheme here, or load it with On-Load Quantization "
                         "or a Quantization Composer plan first.")
    needs_fp32 = sc.startswith("nanoquant") and (bundle.quant_mode not in ("none", "") or bundle.dtype_str != "float32")
    if not as_loaded and (needs_fp32 or (bundle.quant_mode not in ("none", "") and not bundle.quant_mode.startswith("downcast_"))):
        log_space("QUANT", f"Reloading clean base weights for `{base_repo}` before applying `{sc}`...")
        bundle = ENGINE.load(
            model_choice=base_repo,
            dtype_choice="float32" if ("dynamic_int8" in sc or sc.startswith("nanoquant")) else "auto",
            quant_choice="none",
            hf_token=hf_write_token,
            force_reload=True,
        )

    model = bundle.model
    tok = bundle.tokenizer
    proc = bundle.processor
    before_mb = model_footprint_mb(model)
    t0 = time.perf_counter()

    log_space("QUANT", f"Starting pre-quantization `{sc}` on `{base_repo}` (initial footprint: {before_mb:.1f} MB)...")

    if as_loaded:
        sc = re.sub(r"[^a-z0-9_.-]+", "_", bundle.quant_mode.lower()).strip("_")[:80] or "bistro"
    save_dir = os.path.join(QUANT_DIR, base_repo.replace("/", "__") + f"__{sc}")
    shutil.rmtree(save_dir, ignore_errors=True)
    os.makedirs(save_dir, exist_ok=True)

    quant_desc = sc
    if as_loaded:
        quant_desc = f"as loaded: {bundle.quant_mode}"
    elif sc in ("bfloat16", "float16"):
        target_dtype = torch.bfloat16 if sc == "bfloat16" else torch.float16
        model = model.to(dtype=target_dtype)
        bundle.model = model
        bundle.dtype_str = sc
        bundle.quant_mode = f"downcast_{sc}"
        quant_desc = f"Half-Precision ({sc})"
    elif sc.startswith("quanto"):
        from optimum.quanto import freeze, qfloat8, qint4, qint8, quantize
        first_p = next(model.parameters(), None)
        # quanto's CPU int8/int4 kernels take bfloat16 activations (float32 dequantizes every weight each token)
        if first_p is not None and first_p.dtype != torch.bfloat16 and ("int4" in sc or "int8" in sc):
            log_space("QUANT", f"Casting `{base_repo}` to bfloat16 for quanto's CPU {sc} kernel...")
            model = model.to(dtype=torch.bfloat16)
            bundle.model = model
            bundle.dtype_str = "bfloat16"
        qtype = qint4 if "int4" in sc else (qfloat8 if "float8" in sc else qint8)
        log_space("QUANT", f"Running optimum-quanto `quantize(model, weights={qtype})` on `{base_repo}`...")
        try:
            quantize(model, weights=qtype, exclude=["lm_head"])
        except TypeError:
            quantize(model, weights=qtype)
        log_space("QUANT", f"Freezing quantized weights in `{base_repo}`...")
        freeze(model)
        bundle.quant_mode = sc
        quant_desc = f"Optimum-Quanto ({sc.replace('quanto_', '').upper()} weight-only)"
    elif "dynamic_int8" in sc:
        log_space("QUANT", f"Dynamic INT8 on `{base_repo}` Linear layers (one at a time, in place)...")
        dynamic_int8_inplace(model)
        bundle.model = model
        bundle.quant_mode = "dynamic_int8"
        quant_desc = "PyTorch AO Dynamic INT8 (Linear layers)"
    elif sc.startswith("nanoquant"):
        from .nanoquant import nanoquant_compress

        if bundle.active_adapters:
            raise ValueError("Unload or merge PEFT adapters before NanoQuant (it factorises the base weights).")
        sc = "nanoquant"
        save_dir = os.path.join(QUANT_DIR, base_repo.replace("/", "__") + "__nanoquant")
        shutil.rmtree(save_dir, ignore_errors=True)
        os.makedirs(save_dir, exist_ok=True)
        say = progress or (lambda line: None)

        def _say(line):
            log_space("NANOQ", line)
            say(line)

        rep = nanoquant_compress(model, tok, progress=_say, token=hf_write_token or None, **(nq_kwargs or {}))
        bundle.dtype_str = "float32"
        bundle.quant_mode = f"nanoquant_{rep['bpw']:.2f}bpw"
        quant_desc = (f"NanoQuant ({rep['bpw']:.3f} bits/weight binary low-rank · held-out ppl "
                      f"{rep['ppl_fp']:.2f} → {rep['ppl_nq']:.2f})")
    else:
        raise ValueError(f"Unknown quantization scheme: {scheme}")

    gc.collect()
    after_mb = model_footprint_mb(model)
    dt_q = time.perf_counter() - t0
    log_space(
        "QUANT",
        f"✓ Completed `{sc}` quantization on `{base_repo}` in {dt_q:.2f}s · "
        f"Footprint: {before_mb:.1f} MB -> {after_mb:.1f} MB",
    )
    summary = (
        f"✓ Quantized `{base_repo}` in RAM via **{quant_desc}** ({dt_q:.2f}s) · "
        f"Footprint: {before_mb:.1f} MB → {after_mb:.1f} MB"
    )

    if not push_to_hub:
        return summary + " (Active in RAM for immediate chat inference)."

    repo_target = (target_repo_id or "").strip()
    token = (hf_write_token or os.environ.get("HF_TOKEN") or "").strip()
    if not repo_target:
        raise ValueError("Specify a Target Hub Repo ID (e.g. `username/model-quantized`) to push weights.")
    if not token:
        raise ValueError("Enter a Hugging Face Write Token (`hf_...`) to push quantized weights to the Hub.")

    log_space("HUB", f"Saving and uploading quantized `{base_repo}` ({sc}) to Hub repo `{repo_target}`...")
    api = HfApi(token=token)
    if "/" not in repo_target:
        user_name = api.whoami().get("name", "user")
        repo_target = f"{user_name}/{repo_target}"

    api.create_repo(repo_id=repo_target, repo_type="model", private=bool(private_repo), exist_ok=True)

    # Save tokenizer, processor, and config
    if tok is not None:
        tok.save_pretrained(save_dir)
    if proc is not None:
        try:
            proc.save_pretrained(save_dir)
        except Exception:
            pass
    if bundle.config is not None:
        try:
            bundle.config.save_pretrained(save_dir)
        except Exception:
            pass

    # Save model weights: ALWAYS safetensors (no pickles / .bin / .pt)
    hf_quantized = getattr(model, "hf_quantizer", None) is not None or getattr(getattr(model, "config", None), "quantization_config", None)
    if as_loaded and hf_quantized:
        model.save_pretrained(save_dir, safe_serialization=True)   # SINQ, torchao, compressed-tensors, … own their format
    elif as_loaded and not bundle.quant_mode.startswith("quanto"):
        from .prequant import save_modules_safetensors

        save_modules_safetensors(model, save_dir, base_repo=base_repo, label=bundle.quant_mode)
    elif sc == "nanoquant":
        from .nanoquant import save_nanoquant

        save_nanoquant(model, save_dir, base_repo=base_repo)
    elif sc.startswith("quanto") or "dynamic_int8" in sc or (as_loaded and bundle.quant_mode.startswith("quanto")):
        from .prequant import save_quantized_safetensors

        save_quantized_safetensors(model, sc, save_dir, base_repo=base_repo)
    else:
        model.save_pretrained(save_dir, safe_serialization=True)

    # Generate Model Card README.md
    card_md = f"""---
base_model: {base_repo}
tags:
- small-lm-bistro
- quantized
- {sc}
- cpu-optimized
library_name: transformers
---

# {repo_target} ({quant_desc})

Pre-quantized checkpoint of [`{base_repo}`](https://huggingface.co/{base_repo}) created in **Small LM Bistro**.

- **Quantization Scheme:** `{sc}` ({quant_desc})
- **RAM Footprint:** `{before_mb:.1f} MB` → `{after_mb:.1f} MB`
- **Target Hardware:** CPU / Low-Memory Inference

## Usage

```python
from transformers import AutoTokenizer, AutoModelForCausalLM
import torch

repo_id = "{repo_target}"
tokenizer = AutoTokenizer.from_pretrained(repo_id, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(repo_id, trust_remote_code=True)
```

> `quanto_*` / `dynamic_int8` / `nanoquant` checkpoints are stored as `model.safetensors` + `bistro_quant.json` (+ `quanto_qmap.json`).
> Load them with **Small LM Bistro** (it reads `bistro_quant.json` automatically), or with
> `optimum.quanto.requantize` using the stored quantization map.
"""
    if sc == "nanoquant":
        card_md += (
            "\n## NanoQuant\n\nEach block linear is stored as `W ≈ diag(s_post)·U·V·diag(s_pre)` with `U, V ∈ {±1}` "
            "(bit-packed `*.U_bits` / `*.V_bits`, 8 signs per byte) and fp16 scales; embeddings, norms and the output head "
            "stay in bfloat16. Calibration and evaluation settings are in `bistro_quant.json`.\n\n"
            "Method: H. Chong, D. Kim, C. Kim, M. Choi, *NanoQuant: Efficient Sub-1-Bit Quantization of Large Language "
            "Models*, arXiv:2602.06694 (ICML 2026).\n"
        )
    with open(os.path.join(save_dir, "README.md"), "w", encoding="utf-8") as f:
        f.write(card_md)

    api.upload_folder(
        repo_id=repo_target,
        folder_path=save_dir,
        repo_type="model",
        commit_message=f"Upload {sc} pre-quantized weights from Small LM Bistro",
    )
    shutil.rmtree(save_dir, ignore_errors=True)
    log_space("HUB", f"✓ Successfully uploaded quantized model to https://huggingface.co/{repo_target}")
    return f"{summary} · Pushed to Hub: https://huggingface.co/{repo_target} ({'private' if private_repo else 'public'})"


# ── Multi-LoRA / PEFT Co-Loading & Mixing ─────────────────────────────────────

def _resolve_adapter_source(ref: str, token: str | None) -> tuple[str, dict[str, Any]]:
    """Resolve an adapter reference into `(path_or_repo_id, extra_kwargs)` for PEFT.

    Accepts a local directory or a Hub repo ID (public or private; requires `token` for private),
    optionally with an explicit subfolder as `repo::checkpoint-8`. If the location has no root
    `adapter_config.json` but contains `checkpoint-N` folders (mid-training pushes), the latest one is used.
    """
    ref = (ref or "").strip()
    sub = ""
    if "::" in ref:
        ref, sub = [p.strip() for p in ref.split("::", 1)]
    if not os.path.isdir(ref):
        # Hub URL / repo ID (an absolute local path must keep its leading slash)
        ref = ref.removeprefix("https://huggingface.co/").strip("/")

    def _latest(names: list[str]) -> str:
        cks = sorted(
            {n.split("/")[0] for n in names if n.startswith("checkpoint-")},
            key=lambda x: int(x.split("-")[-1]) if x.split("-")[-1].isdigit() else 0,
        )
        return cks[-1] if cks else ""

    if os.path.isdir(ref):
        if sub:
            return os.path.join(ref, sub), {}
        if not any(os.path.isfile(os.path.join(ref, f)) for f in ("adapter_config.json", "bistro_adapter.json")):
            ck = _latest(os.listdir(ref))
            if ck:
                return os.path.join(ref, ck), {}
        return ref, {}

    # Hub repo
    try:
        files = HfApi(token=token).list_repo_files(ref, repo_type="model")
    except Exception as e:
        hint = "" if token else " If the repo is private, paste a Hugging Face read token in the token field."
        raise ValueError(
            f"Could not access adapter repo `{ref}` ({type(e).__name__}).{hint} "
            "Also check the repo ID spelling and that you have access."
        ) from e
    if sub:
        return ref, {"subfolder": sub}
    if "adapter_config.json" not in files and "bistro_adapter.json" not in files:
        ck = _latest(files)
        if ck:
            return ref, {"subfolder": ck}
        raise ValueError(f"`{ref}` is visible but contains no `adapter_config.json` (not a PEFT adapter repo).")
    return ref, {}


def _structured_local(src: str, kw: dict[str, Any], token: str | None) -> str | None:
    """Local folder of a Bistro GPart / GAWS adapter (`bistro_adapter.json`), downloading it from the Hub if needed."""
    from .structured_adapters import ADAPTER_CFG, ADAPTER_FILE

    sub = kw.get("subfolder", "")
    if os.path.isdir(src):
        return src if os.path.isfile(os.path.join(src, ADAPTER_CFG)) else None
    try:
        files = HfApi(token=token).list_repo_files(src, repo_type="model")
    except Exception:
        return None
    cfg_path = f"{sub}/{ADAPTER_CFG}" if sub else ADAPTER_CFG
    if cfg_path not in files:
        return None
    from huggingface_hub import snapshot_download

    pats = [f"{sub}/{ADAPTER_CFG}", f"{sub}/{ADAPTER_FILE}", f"{sub}/bistro_train_meta.json"] if sub else \
           [ADAPTER_CFG, ADAPTER_FILE, "bistro_train_meta.json"]
    root = snapshot_download(src, token=token, allow_patterns=pats)
    return os.path.join(root, sub) if sub else root


def load_and_mix_peft_adapters(
    adapter_1: str,
    weight_1: float = 1.0,
    adapter_2: str = "",
    weight_2: float = 0.5,
    combination_type: str = "linear",
    merge_into_base: bool = False,
    hf_token: str = "",
) -> str:
    """Dynamically co-load 1 or 2 LoRA/PEFT adapters onto the active model, scale or mix them, and optionally merge."""
    bundle = ENGINE.current
    if bundle is None or bundle.model is None:
        raise ValueError("Open a base model first before attaching PEFT/LoRA adapters.")

    a1 = (adapter_1 or "").strip()
    a2 = (adapter_2 or "").strip()
    if not a1:
        raise ValueError("Provide at least Primary Adapter Repo ID or local path (e.g. from the Atelier tab).")

    from peft import PeftModel

    t0 = time.perf_counter()
    log_space("PEFT", f"Attaching PEFT adapter(s) to `{bundle.repo_id}`: a1=`{a1}` (w={weight_1}), a2=`{a2}` (w={weight_2}), mode={combination_type}...")

    token = (hf_token or os.environ.get("HF_TOKEN") or "").strip() or None
    model = bundle.model

    # If model is already a PeftModel and we want to load fresh adapters, unwrap base if possible
    if isinstance(model, PeftModel) and hasattr(model, "unload"):
        try:
            model = model.unload()
        except Exception:
            pass

    a1_src, a1_kw = _resolve_adapter_source(a1, token)
    from .structured_adapters import has_structured, load_structured, merge_structured, scale_structured, unwrap_structured

    if has_structured(model):
        unwrap_structured(model)
    st_dir = _structured_local(a1_src, a1_kw, token)
    if st_dir is not None:
        if a2:
            raise ValueError("Two-adapter mixing needs PEFT adapters; GPart / GAWS adapters load one at a time.")
        cfg = load_structured(model, st_dir)
        if float(weight_1) != 1.0:
            scale_structured(model, float(weight_1))
        kind = {"gpart": "GPart", "gaws": "GAWS", "gaws_d": "GAWS-D"}.get(cfg.get("method", ""), cfg.get("method", ""))
        label = f"{a1} ({kind} ×{float(weight_1):.2f}, {cfg.get('n_params', 0):,} params)"
        model.eval()
        bundle.model = model
        dt_p = time.perf_counter() - t0
        if merge_into_base:
            n = merge_structured(model)
            bundle.active_adapters = [f"merged:{label}"]
            log_space("PEFT", f"✓ Merged {kind} adapter into {n} linears of `{bundle.repo_id}` in {dt_p:.2f}s")
            return f"✓ Loaded and merged {kind} adapter into base weights: {label}"
        bundle.active_adapters = [label]
        log_space("PEFT", f"✓ Attached {kind} adapter on `{bundle.repo_id}` in {dt_p:.2f}s: {label}")
        return f"✓ Attached {kind} adapter: {label}"

    peft_model = PeftModel.from_pretrained(
        model,
        a1_src,
        adapter_name="adapter_1",
        token=token,
        is_trainable=False,
        **a1_kw,
    )
    active_list = [f"{a1} (×{weight_1:.2f})"]

    if a2:
        a2_src, a2_kw = _resolve_adapter_source(a2, token)
        peft_model.load_adapter(a2_src, adapter_name="adapter_2", token=token, is_trainable=False, **a2_kw)
        active_list.append(f"{a2} (×{weight_2:.2f})")
        mix_kw: dict[str, Any] = {
            "adapters": ["adapter_1", "adapter_2"],
            "weights": [float(weight_1), float(weight_2)],
            "adapter_name": "bistro_mixed",
            "combination_type": combination_type,
        }
        if "ties" in combination_type or "dare" in combination_type:
            mix_kw["density"] = 0.5
        peft_model.add_weighted_adapter(**mix_kw)
        peft_model.set_adapter("bistro_mixed")
    else:
        # Single adapter with custom scaling weight
        if float(weight_1) != 1.0:
            try:
                peft_model.add_weighted_adapter(
                    adapters=["adapter_1"],
                    weights=[float(weight_1)],
                    adapter_name="scaled_1",
                    combination_type="linear",
                )
                peft_model.set_adapter("scaled_1")
            except Exception:
                peft_model.set_adapter("adapter_1")
        else:
            peft_model.set_adapter("adapter_1")

    dt_p = time.perf_counter() - t0
    if merge_into_base:
        merged = peft_model.merge_and_unload()
        merged.eval()
        bundle.model = merged
        bundle.active_adapters = [f"merged:{'+'.join(active_list)}"]
        log_space("PEFT", f"✓ Merged PEFT adapter(s) into `{bundle.repo_id}` in {dt_p:.2f}s: {' + '.join(active_list)}")
        return f"✓ Loaded, mixed ({combination_type}), and merged into base weights: {' + '.join(active_list)}"

    peft_model.eval()
    bundle.model = peft_model
    bundle.active_adapters = active_list
    log_space("PEFT", f"✓ Co-loaded PEFT adapter(s) on `{bundle.repo_id}` in {dt_p:.2f}s: {' + '.join(active_list)}")
    return f"✓ Co-loaded PEFT adapter(s) [{combination_type}]: {' + '.join(active_list)}"


def unload_peft_adapters() -> str:
    """Detach unmerged PEFT adapters and restore the clean base model."""
    bundle = ENGINE.current
    if bundle is None or bundle.model is None:
        return "No model loaded."
    model = bundle.model
    orig_fmt = getattr(bundle, "_orig_prompt_fmt", None)
    if orig_fmt is not None:
        # Undo the training prompt format a hot-swapped adapter installed
        try:
            bundle.tokenizer.chat_template, bundle.is_base_model, bundle.template_source = orig_fmt
        except Exception:
            pass
        del bundle._orig_prompt_fmt
    from .structured_adapters import has_structured, unwrap_structured

    if has_structured(model):
        n = unwrap_structured(model)
        bundle.active_adapters = []
        gc.collect()
        log_space("PEFT", f"Detached GPart/GAWS adapter ({n} linears) from `{bundle.repo_id}`.")
        return f"✓ Detached GPart/GAWS adapter from `{bundle.repo_id}`."
    if hasattr(model, "unload"):
        try:
            bundle.model = model.unload()
            bundle.active_adapters = []
            gc.collect()
            log_space("PEFT", f"Detached PEFT adapters from `{bundle.repo_id}`.")
            return f"✓ Detached PEFT adapters from `{bundle.repo_id}`."
        except Exception as e:
            return f"Could not unload (may already be merged): {e}"
    bundle.active_adapters = []
    return "No unmerged PEFT wrapper active on current model."
