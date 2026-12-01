"""CUDA / Colab training optimizations for Bistro's ATELIER PyTorch path.

Keeps `bistro/` (Hugging Face Space) untouched while fixing T4/L4 training
defects and enabling fast, verified CUDA training kernels:

  - Precision: auto -> float16 on sm < 80 (T4 sm75 has no hardware bf16),
    bfloat16 + TF32 on sm >= 80 (L4 sm89, A100, H100).
  - Memory-safe loading: low_cpu_mem_usage=True + device_map={"": 0} so 7-9B
    models stream to GPU without blowing Colab T4's ~12.7 GB host RAM.
  - QLoRA: streaming bitsandbytes 4-bit NF4 double-quant (or 8-bit) +
    peft.prepare_model_for_kbit_training + safe `.to()` no-op guard so
    `bistro/trainer.py`'s `model.to(TRAIN_DEVICE)` does not raise.
  - Training kernels (default `hub_kernels` via `kernels==0.18.2`):
      * kernels-community/liger-kernels@v4 (universal Triton, T4 + L4):
        LigerRMSNormFunction (llama & gemma offset+1), zero-copy SwiGLU/GeGLU
        (LigerSiLUMulFunction / LigerGELUMulFunction), full-dim RoPE, and
        LigerForCausalLMLoss fallback when TRL's Triton `add_fused_lm_head` is
        not active.
      * kernels-community/flash-attn2@v4 on sm >= 80 (via transformers 5.22
        attn_implementation="kernels-community/flash-attn2" with SDPA fallback),
        or FATuring V2.3.2 on T4 sm75 when installed and head_dim <= 128.
      * kernels-community/fla@v2 (`chunk_gated_delta_rule` + `FusedRMSNormGated`)
        and kernels-community/causal-conv1d@v3 for hybrid GDN models (Qwen3.5 /
        Ornith) loaded lazily only when the model graph actually uses them.
  - Optional `unsloth` arm (`cuda_train_backend="unsloth"`): attempts
    `FastLanguageModel.from_pretrained` / `get_peft_model` without touching
    Colab's pinned torch/transformers, with strict-mode error reporting or
    logged fallback to `hub_kernels`.
  - Optimizer: fused `torch.optim.AdamW(fused=True)` for adapter runs and
    `bitsandbytes.optim.PagedAdamW8bit` for full FT / >=100M trainable params
    when plain AdamW is requested; custom optimizers are left untouched.
"""
from __future__ import annotations

import functools
import importlib.util
import inspect
import os
import sys
import types
from typing import Any, Callable

VALID_BACKENDS = ("auto", "hub_kernels", "unsloth", "builtin")
FATURING_RELEASE_TAG = "Flash_attn_turing_V2.3.2_linux_cu130_torch2.14"
FATURING_RELEASE_URL = (
    "https://github.com/AlekseyCalvin/FATuring_v2_bistro/releases/tag/"
    + FATURING_RELEASE_TAG
)
HUB_TRAINING_KERNELS: dict[str, tuple[str, int]] = {
    "liger": ("kernels-community/liger-kernels", 4),
    "flash_attn2": ("kernels-community/flash-attn2", 4),
    "fla": ("kernels-community/fla", 2),
    "causal_conv1d": ("kernels-community/causal-conv1d", 3),
}
PAGED_OPTIMIZER_PARAM_THRESHOLD = 100_000_000

_ACTIVE: dict[str, Any] | None = None


def _has_pkg(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except Exception:
        return False


def probe_cuda_device() -> dict[str, Any]:
    """Inspect local CUDA hardware and installed training accelerators."""
    installed = {
        pkg: _has_pkg(pkg)
        for pkg in ("kernels", "bitsandbytes", "flash_attn", "unsloth", "triton", "trl", "peft")
    }
    try:
        import torch
        if not torch.cuda.is_available():
            return {
                "available": False,
                "device_name": "",
                "capability": (0, 0),
                "vram_gb": 0.0,
                "bf16_supported": False,
                "installed": installed,
            }
        props = torch.cuda.get_device_properties(0)
        cap = (int(props.major), int(props.minor))
        try:
            bf16_ok = bool(torch.cuda.is_bf16_supported())
        except Exception:
            bf16_ok = cap[0] >= 8
        return {
            "available": True,
            "device_name": str(props.name),
            "capability": cap,
            "vram_gb": round(float(props.total_memory) / (1024 ** 3), 2),
            "bf16_supported": bf16_ok,
            "installed": installed,
        }
    except Exception:
        return {
            "available": False,
            "device_name": "",
            "capability": (0, 0),
            "vram_gb": 0.0,
            "bf16_supported": False,
            "installed": installed,
        }


def plan_cuda_training(
    spec: dict[str, Any],
    *,
    capability: tuple[int, int],
    vram_gb: float,
    bf16_supported: bool,
    installed: dict[str, bool],
    device_name: str = "",
) -> dict[str, Any]:
    """Pure, deterministic CUDA training plan for a given spec and GPU."""
    cap = (int(capability[0]), int(capability[1]))
    sm = cap[0] * 10 + cap[1]

    raw_backend = str(
        spec.get("cuda_train_backend")
        or os.environ.get("BISTRO_CUDA_TRAIN_BACKEND")
        or "auto"
    ).strip().lower()
    if raw_backend not in VALID_BACKENDS:
        raise ValueError(
            f"Unsupported cuda_train_backend {raw_backend!r}; expected one of {', '.join(VALID_BACKENDS)}."
        )
    strict = bool(
        spec.get("cuda_train_strict")
        or os.environ.get("BISTRO_CUDA_TRAIN_STRICT") == "1"
    )
    backend = "hub_kernels" if raw_backend == "auto" else raw_backend
    backend_note = ""
    if backend == "unsloth" and not installed.get("unsloth", False):
        if not strict:
            backend = "hub_kernels"
            backend_note = "unsloth not installed; fell back to hub_kernels"
        else:
            backend_note = "unsloth requested in strict mode but package not installed"

    req_prec = str(spec.get("precision") or "auto").strip().lower()
    precision_note = ""
    if req_prec.startswith("float32"):
        precision = "float32"
    elif req_prec.startswith("float16") or req_prec == "fp16":
        precision = "float16"
    elif req_prec.startswith("bfloat16") or req_prec == "bf16":
        if bf16_supported and sm >= 80:
            precision = "bfloat16"
        else:
            precision = "float16"
            precision_note = f"bfloat16 unsupported on sm{sm}; downgraded to float16"
    else:
        if sm >= 80 and bf16_supported:
            precision = "bfloat16"
            precision_note = f"auto -> bfloat16 on sm{sm}"
        else:
            precision = "float16"
            precision_note = f"auto -> float16 on sm{sm} (bf16 unsupported)"

    adapter = str(spec.get("adapter") or "lora").strip().lower()
    has_bnb = bool(installed.get("bitsandbytes", False))
    if adapter == "qlora4":
        quantization = "bitsandbytes_nf4" if has_bnb else "quanto_fallback"
    elif adapter == "qlora8":
        quantization = "bitsandbytes_int8" if has_bnb else "quanto_fallback"
    else:
        quantization = "none"

    compute_dtype = precision if precision in ("float16", "bfloat16") else "float16"

    has_kernels = bool(installed.get("kernels", False))
    has_fa = bool(installed.get("flash_attn", False))
    if backend == "builtin":
        attn_impl = "sdpa"
    elif backend == "unsloth":
        attn_impl = "unsloth"
    else:
        if sm >= 80 and has_kernels:
            attn_impl = "kernels-community/flash-attn2"
        elif 75 <= sm < 80 and has_fa:
            attn_impl = "fa_turing"
        else:
            attn_impl = "sdpa"

    use_hub = backend == "hub_kernels" and has_kernels
    hub_ops = {
        "liger_rmsnorm": use_hub,
        "liger_mlp": use_hub,
        "liger_rope": use_hub,
        "fla_gdn": use_hub,
        "causal_conv1d": use_hub,
        "liger_fused_ce": use_hub,
    }

    tf32 = bool(sm >= 80 and backend != "builtin")

    opt_key = str(spec.get("optimizer") or "adamw").split()[0].strip().lower()
    wrapper = str(spec.get("meta_wrapper") or "none").strip().lower()
    has_custom_opt_params = bool(spec.get("optimizer_params"))
    plain_adamw = (
        opt_key in ("adamw", "adamw_torch", "torch_adamw")
        and wrapper in ("", "none")
        and not bool(spec.get("grad_central"))
        and not has_custom_opt_params
    )
    if not plain_adamw:
        optimizer_mode = "custom"
    elif backend == "builtin":
        optimizer_mode = "standard_adamw"
    elif adapter == "full" and has_bnb:
        optimizer_mode = "paged_adamw_8bit"
    else:
        optimizer_mode = "fused_adamw"

    return {
        "device_name": device_name,
        "capability": list(cap),
        "sm": sm,
        "vram_gb": float(vram_gb),
        "bf16_supported": bool(bf16_supported),
        "requested_backend": raw_backend,
        "backend": backend,
        "strict": strict,
        "backend_note": backend_note,
        "precision": precision,
        "precision_note": precision_note,
        "compute_dtype": compute_dtype,
        "quantization": quantization,
        "attn_implementation": attn_impl,
        "hub_ops": hub_ops,
        "tf32": tf32,
        "optimizer_mode": optimizer_mode,
        "low_cpu_mem_usage": True,
        "device_map": {"": 0},
        "grad_checkpoint_non_reentrant": bool(spec.get("grad_checkpoint", True)),
        "pin_memory": backend != "builtin",
    }


def _torch_dtype(name: str):
    import torch
    return {
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
    }[name]


def _default_kernel_loader(repo: str, rev: int):
    from kernels import get_kernel
    return get_kernel(repo, version=rev)


def _extract_attr(mod: Any, *paths: str) -> Any:
    for path in paths:
        cur = mod
        ok = True
        for part in path.split("."):
            cur = getattr(cur, part, None)
            if cur is None:
                ok = False
                break
        if ok and cur is not None:
            return cur
    return None


def _is_standard_gated_mlp(mod: Any) -> str | None:
    """Return 'silu' or 'gelu' for standard (gate_proj, up_proj, down_proj) MLPs."""
    if not all(hasattr(mod, k) for k in ("gate_proj", "up_proj", "down_proj")):
        return None
    if hasattr(mod, "experts") or hasattr(mod, "shared_expert") or hasattr(mod, "gate"):
        return None
    act = getattr(mod, "act_fn", None)
    if act is None:
        return None
    act_name = (type(act).__name__ + " " + getattr(act, "__name__", "")).lower()
    if "silu" in act_name or "swish" in act_name:
        return "silu"
    if "gelu" in act_name:
        return "gelu"
    return None


def _model_needs_fla(model: Any) -> bool:
    for m in model.modules():
        name = type(m).__name__.lower()
        if "gateddeltanet" in name or "rmsnormgated" in name or hasattr(m, "chunk_gated_delta_rule"):
            return True
        pymod = sys.modules.get(type(m).__module__)
        if pymod is not None and hasattr(pymod, "chunk_gated_delta_rule"):
            return True
    return False


def _model_needs_causal_conv1d(model: Any) -> bool:
    for m in model.modules():
        if hasattr(m, "causal_conv1d_fn"):
            return True
        pymod = sys.modules.get(type(m).__module__)
        if pymod is not None and hasattr(pymod, "causal_conv1d_fn"):
            return True
    return False


def _is_gated_rmsnorm(mod: Any) -> bool:
    name = type(mod).__name__.lower()
    if "rmsnormgated" not in name and "gatedrmsnorm" not in name:
        return False
    w = getattr(mod, "weight", None)
    if w is None or not getattr(w, "is_floating_point", lambda: False)():
        return False
    return hasattr(mod, "variance_epsilon") or hasattr(mod, "eps")


def apply_hub_training_kernels(
    model: Any,
    *,
    capability: tuple[int, int] = (8, 9),
    loader: Callable[[str, int], Any] | None = None,
    require_cuda: bool = True,
) -> dict[str, Any]:
    """Reversibly patch autograd-safe Hub training kernels onto a loaded model.

    Uses `kernels-community/liger-kernels@v4` (universal Triton: RMSNorm llama &
    gemma offset+1, zero-copy SwiGLU/GeGLU, full-dim RoPE), plus lazy
    `kernels-community/fla@v2` (`chunk_gated_delta_rule` + `FusedRMSNormGated`)
    and `kernels-community/causal-conv1d@v3` when the model actually uses GDN /
    causal conv1d layers.
    """
    from ..cuda_candidates import find_rmsnorm_modules, find_rotary_modules

    fetch = loader or _default_kernel_loader
    undos: list[Callable[[], None]] = []
    patched = {
        "liger_rmsnorm": 0,
        "liger_rmsnorm_offset1": 0,
        "liger_swiglu": 0,
        "liger_geglu": 0,
        "liger_rope": 0,
        "fla_chunk_gdn": 0,
        "fla_rmsnorm_gated": 0,
        "causal_conv1d": 0,
    }
    errors: dict[str, str] = {}

    # 1. kernels-community/liger-kernels@v4 (universal Triton, works on T4 sm75 & L4 sm89)
    liger_mod = None
    try:
        liger_mod = fetch(*HUB_TRAINING_KERNELS["liger"])
    except Exception as exc:
        errors["liger"] = f"{type(exc).__name__}: {exc}"

    if liger_mod is not None:
        rms_fn = _extract_attr(
            liger_mod,
            "rms_norm.LigerRMSNormFunction",
            "layers.LigerRMSNormFunction",
            "LigerRMSNormFunction",
        )
        if rms_fn is not None:
            for _name, mod, eps, weight_offset, cast_before_weight in find_rmsnorm_modules(model):
                w = getattr(mod, "weight", None)
                if w is None or not w.is_floating_point():
                    continue
                casting_mode = "gemma" if (weight_offset != 0.0 or not cast_before_weight) else "llama"
                orig_fwd = mod.forward

                def _rms_fwd(
                    hidden_states,
                    _m=mod,
                    _orig=orig_fwd,
                    _eps=float(eps),
                    _off=float(weight_offset),
                    _mode=casting_mode,
                    _fn=rms_fn,
                ):
                    wt = _m.weight
                    if require_cuda and (not hidden_states.is_cuda or not wt.is_cuda):
                        return _orig(hidden_states)
                    x = hidden_states if hidden_states.dtype == wt.dtype else hidden_states.to(wt.dtype)
                    return _fn.apply(x, wt, _eps, _off, _mode, False, None)

                mod.forward = _rms_fwd
                undos.append(lambda _m=mod, _f=orig_fwd: setattr(_m, "forward", _f))
                patched["liger_rmsnorm"] += 1
                if weight_offset != 0.0:
                    patched["liger_rmsnorm_offset1"] += 1

        silu_fn = _extract_attr(
            liger_mod,
            "swiglu.LigerSiLUMulFunction",
            "layers.LigerSiLUMulFunction",
            "LigerSiLUMulFunction",
        )
        gelu_fn = _extract_attr(
            liger_mod,
            "geglu.LigerGELUMulFunction",
            "layers.LigerGELUMulFunction",
            "LigerGELUMulFunction",
        )
        for _name, mod in model.named_modules():
            kind = _is_standard_gated_mlp(mod)
            if kind is None:
                continue
            act_fn = silu_fn if kind == "silu" else gelu_fn
            if act_fn is None:
                continue
            orig_fwd = mod.forward

            def _mlp_fwd(x, _m=mod, _orig=orig_fwd, _fn=act_fn):
                if require_cuda and not x.is_cuda:
                    return _orig(x)
                g = _m.gate_proj(x)
                u = _m.up_proj(x)
                if g.dtype != u.dtype:
                    u = u.to(g.dtype)
                return _m.down_proj(_fn.apply(g, u))

            mod.forward = _mlp_fwd
            undos.append(lambda _m=mod, _f=orig_fwd: setattr(_m, "forward", _f))
            patched["liger_swiglu" if kind == "silu" else "liger_geglu"] += 1

        rope_fn = _extract_attr(liger_mod, "liger_rotary_pos_emb", "layers.liger_rotary_pos_emb")
        if rope_fn is not None:
            for pymod, attr in find_rotary_modules(model):
                orig_rope = getattr(pymod, attr)

                def _rope_wrap(
                    q,
                    k,
                    cos,
                    sin,
                    position_ids=None,
                    unsqueeze_dim=1,
                    _orig=orig_rope,
                    _fn=rope_fn,
                ):
                    if isinstance(position_ids, int):
                        unsqueeze_dim = position_ids
                        position_ids = None
                    if (
                        (require_cuda and not q.is_cuda)
                        or q.ndim != 4
                        or k.ndim != 4
                        or cos.shape[-1] != q.shape[-1]
                        or k.shape[-1] != q.shape[-1]
                        or unsqueeze_dim not in (1, 2)
                    ):
                        if position_ids is not None:
                            return _orig(q, k, cos, sin, position_ids, unsqueeze_dim)
                        return _orig(q, k, cos, sin, unsqueeze_dim=unsqueeze_dim)
                    return _fn(q, k, cos, sin, unsqueeze_dim=unsqueeze_dim)

                setattr(pymod, attr, _rope_wrap)
                undos.append(lambda _pm=pymod, _a=attr, _o=orig_rope: setattr(_pm, _a, _o))
                patched["liger_rope"] += 1

    # 2. kernels-community/fla@v2 (lazy: only on GDN / Qwen3.5 / Ornith architectures)
    if _model_needs_fla(model):
        try:
            fla_mod = fetch(*HUB_TRAINING_KERNELS["fla"])
            chunk_gdn = _extract_attr(fla_mod, "chunk_gated_delta_rule", "ops.gated_delta_rule.chunk_gated_delta_rule")
            if chunk_gdn is not None:
                def _chunk_gdn_wrap(*args, _fn=chunk_gdn, **kwargs):
                    if "cu_seq_lens_q" in kwargs and "cu_seqlens" not in kwargs:
                        kwargs["cu_seqlens"] = kwargs.pop("cu_seq_lens_q")
                    return _fn(*args, **kwargs)

                seen_pymods: set[int] = set()
                for m in model.modules():
                    if hasattr(m, "chunk_gated_delta_rule"):
                        orig_m = getattr(m, "chunk_gated_delta_rule")
                        setattr(m, "chunk_gated_delta_rule", _chunk_gdn_wrap)
                        undos.append(lambda _m=m, _o=orig_m: setattr(_m, "chunk_gated_delta_rule", _o))
                        patched["fla_chunk_gdn"] += 1
                    pymod = sys.modules.get(type(m).__module__)
                    if pymod is not None and id(pymod) not in seen_pymods and hasattr(pymod, "chunk_gated_delta_rule"):
                        seen_pymods.add(id(pymod))
                        orig_p = getattr(pymod, "chunk_gated_delta_rule")
                        setattr(pymod, "chunk_gated_delta_rule", _chunk_gdn_wrap)
                        undos.append(lambda _pm=pymod, _o=orig_p: setattr(_pm, "chunk_gated_delta_rule", _o))
                        patched["fla_chunk_gdn"] += 1

            norm_gated_fn = _extract_attr(fla_mod, "modules.fused_norm_gate.rms_norm_gated", "rms_norm_gated")
            norm_gated_cls = _extract_attr(fla_mod, "layers.FusedRMSNormGated")
            if norm_gated_fn is not None or norm_gated_cls is not None:
                for _name, mod in model.named_modules():
                    if not _is_gated_rmsnorm(mod):
                        continue
                    orig_fwd = mod.forward
                    eps = float(getattr(mod, "variance_epsilon", getattr(mod, "eps", 1e-6)))
                    act = str(getattr(mod, "activation", "silu"))

                    def _gated_norm_fwd(
                        hidden_states,
                        gate=None,
                        _m=mod,
                        _orig=orig_fwd,
                        _eps=eps,
                        _act=act,
                        _fn=norm_gated_fn,
                        _cls=norm_gated_cls,
                    ):
                        if require_cuda and not hidden_states.is_cuda:
                            return _orig(hidden_states, gate)
                        if _fn is not None:
                            return _fn(
                                hidden_states,
                                gate,
                                _m.weight,
                                None,
                                _act,
                                residual=None,
                                eps=_eps,
                                prenorm=False,
                                residual_in_fp32=False,
                            )
                        return _cls.forward(_m, hidden_states, gate)

                    mod.forward = _gated_norm_fwd
                    undos.append(lambda _m=mod, _f=orig_fwd: setattr(_m, "forward", _f))
                    patched["fla_rmsnorm_gated"] += 1
        except Exception as exc:
            errors["fla"] = f"{type(exc).__name__}: {exc}"

    # 3. kernels-community/causal-conv1d@v3 (lazy: only on GDN / Mamba models)
    if _model_needs_causal_conv1d(model):
        try:
            conv_mod = fetch(*HUB_TRAINING_KERNELS["causal_conv1d"])
            raw_conv = _extract_attr(conv_mod, "causal_conv1d_fn", "causal_conv1d_interface.causal_conv1d_fn")
            if raw_conv is not None:
                def _conv_wrap(hidden_states, weight, bias=None, activation=None, _fn=raw_conv, **kwargs):
                    seq_idx = kwargs.pop("seq_idx", None)
                    return _fn(
                        x=hidden_states,
                        weight=weight,
                        bias=bias,
                        activation=activation,
                        seq_idx=seq_idx,
                    )

                seen_pymods = set()
                for m in model.modules():
                    if hasattr(m, "causal_conv1d_fn"):
                        orig_m = getattr(m, "causal_conv1d_fn")
                        setattr(m, "causal_conv1d_fn", _conv_wrap)
                        undos.append(lambda _m=m, _o=orig_m: setattr(_m, "causal_conv1d_fn", _o))
                        patched["causal_conv1d"] += 1
                    pymod = sys.modules.get(type(m).__module__)
                    if pymod is not None and id(pymod) not in seen_pymods and hasattr(pymod, "causal_conv1d_fn"):
                        seen_pymods.add(id(pymod))
                        orig_p = getattr(pymod, "causal_conv1d_fn")
                        setattr(pymod, "causal_conv1d_fn", _conv_wrap)
                        undos.append(lambda _pm=pymod, _o=orig_p: setattr(_pm, "causal_conv1d_fn", _o))
                        patched["causal_conv1d"] += 1
        except Exception as exc:
            errors["causal_conv1d"] = f"{type(exc).__name__}: {exc}"

    def undo() -> None:
        for fn in reversed(undos):
            try:
                fn()
            except Exception:
                pass
        undos.clear()

    return {
        "patched": patched,
        "total_patched": sum(patched.values()),
        "errors": errors,
        "undo": undo,
    }


def _unwrap_model(model: Any) -> Any:
    if hasattr(model, "get_base_model"):
        try:
            return model.get_base_model()
        except Exception:
            pass
    return model


def _has_trl_fused_lm_head(model: Any) -> bool:
    for cand in (model, _unwrap_model(model)):
        try:
            sig = inspect.signature(cand.forward)
            if "fused_lm_head" in sig.parameters:
                return True
        except Exception:
            continue
    return False


def install_fused_ce_loss(
    trainer: Any,
    spec: dict[str, Any],
    *,
    loader: Callable[[str, int], Any] | None = None,
    require_cuda: bool = True,
) -> dict[str, Any]:
    """Use TRL 1.17+ Triton fused LM head when present; else wrap with LigerForCausalLMLoss."""
    model = trainer.model
    if _has_trl_fused_lm_head(model):
        return {"mode": "trl_triton_chunked"}

    method = str(spec.get("method") or "sft").lower()
    if method not in ("sft", "cpt"):
        return {"mode": "model_default", "reason": f"method={method}"}
    if float(spec.get("label_smoothing") or 0) > 0:
        return {"mode": "model_default", "reason": "label_smoothing"}
    if str(spec.get("optimizer") or "").lower() == "also":
        return {"mode": "model_default", "reason": "also_optimizer"}

    base_model = _unwrap_model(model)
    backbone = getattr(base_model, "base_model", None)
    if backbone is None or backbone is base_model:
        return {"mode": "model_default", "reason": "no_backbone"}
    try:
        lm_head = base_model.get_output_embeddings()
    except Exception:
        lm_head = None
    w = getattr(lm_head, "weight", None)
    if w is None or not getattr(w, "is_floating_point", lambda: False)():
        return {"mode": "model_default", "reason": "non_floating_lm_head"}

    fetch = loader or _default_kernel_loader
    try:
        liger_mod = fetch(*HUB_TRAINING_KERNELS["liger"])
        loss_fn = _extract_attr(liger_mod, "LigerForCausalLMLoss", "layers.LigerForCausalLMLoss")
    except Exception as exc:
        return {"mode": "model_default", "reason": f"liger_load_failed: {type(exc).__name__}: {exc}"}
    if loss_fn is None:
        return {"mode": "model_default", "reason": "LigerForCausalLMLoss_missing"}

    orig_compute_loss = trainer.compute_loss
    cfg = getattr(base_model, "config", None)
    text_cfg = cfg.get_text_config() if hasattr(cfg, "get_text_config") else cfg
    softcap = getattr(text_cfg, "final_logit_softcapping", None)

    def _liger_compute_loss(mdl, inputs, return_outputs=False, num_items_in_batch=None):
        labels = inputs.get("labels")
        if return_outputs or labels is None or not mdl.training:
            return orig_compute_loss(mdl, inputs, return_outputs=return_outputs, num_items_in_batch=num_items_in_batch)
        if require_cuda and not labels.is_cuda:
            return orig_compute_loss(mdl, inputs, return_outputs=return_outputs, num_items_in_batch=num_items_in_batch)
        bm = _unwrap_model(mdl)
        head = bm.get_output_embeddings()
        bb = getattr(bm, "base_model", None)
        if bb is None or head is None or getattr(head, "weight", None) is None:
            return orig_compute_loss(mdl, inputs, return_outputs=return_outputs, num_items_in_batch=num_items_in_batch)
        fwd_inputs = {k: v for k, v in inputs.items() if k != "labels"}
        fwd_inputs["use_cache"] = False
        bb_out = bb(**fwd_inputs)
        hidden = bb_out.last_hidden_state if hasattr(bb_out, "last_hidden_state") else bb_out[0]
        weight = head.weight
        bias = getattr(head, "bias", None)
        if hidden.dtype != weight.dtype:
            hidden = hidden.to(weight.dtype)
        return loss_fn(
            logits=None,
            labels=labels,
            vocab_size=int(weight.shape[0]),
            num_items_in_batch=num_items_in_batch,
            hidden_states=hidden,
            lm_head_weight=weight,
            lm_head_bias=bias,
            hidden_size=int(hidden.shape[-1]),
            final_logit_softcapping=softcap,
        )

    trainer.compute_loss = _liger_compute_loss

    def undo() -> None:
        trainer.compute_loss = orig_compute_loss

    return {"mode": "liger_fused_ce", "undo": undo}


def _wrap_bnb_safe_to(model: Any) -> Callable[[], None]:
    """Guard `model.to("cuda")` on bitsandbytes 4/8-bit models where `.to()` raises ValueError."""
    orig_to = model.to

    def _safe_to(self, *args, **kwargs):
        device = kwargs.get("device")
        dtype = kwargs.get("dtype")
        if args:
            first = args[0]
            if isinstance(first, str) or type(first).__name__ == "device":
                device = first
        if dtype is None and device is not None and str(device).startswith("cuda"):
            return self
        return orig_to(*args, **kwargs)

    model.to = types.MethodType(_safe_to, model)
    return lambda: setattr(model, "to", orig_to)


def _wrap_non_reentrant_gc(model: Any) -> Callable[[], None] | None:
    orig_gc = getattr(model, "gradient_checkpointing_enable", None)
    if not callable(orig_gc):
        return None

    def _gc_enable(self, gradient_checkpointing_kwargs=None):
        kw = dict(gradient_checkpointing_kwargs or {})
        kw.setdefault("use_reentrant", False)
        return orig_gc(gradient_checkpointing_kwargs=kw)

    model.gradient_checkpointing_enable = types.MethodType(_gc_enable, model)
    return lambda: setattr(model, "gradient_checkpointing_enable", orig_gc)


def _config_head_dim(repo: str, token: str | None = None) -> int | None:
    try:
        from transformers import AutoConfig
        cfg = AutoConfig.from_pretrained(repo, trust_remote_code=True, token=token)
        tc = cfg.get_text_config() if hasattr(cfg, "get_text_config") else cfg
        hd = getattr(tc, "head_dim", None)
        if hd:
            return int(hd)
        hs = getattr(tc, "hidden_size", None)
        nh = getattr(tc, "num_attention_heads", None)
        if hs and nh:
            return int(hs) // int(nh)
    except Exception:
        pass
    return None


def _resolve_attn_for_model(plan: dict[str, Any], repo: str, token: str | None) -> tuple[str, str]:
    want = plan["attn_implementation"]
    if want == "fa_turing":
        hd = _config_head_dim(repo, token)
        if hd is not None and hd > 128:
            return "sdpa", f"head_dim={hd} > 128 (FATuring slower than SDPA at D256)"
        return "flash_attention_2", f"FATuring V2.3.2 on T4 (head_dim={hd or 'auto'})"
    return want, ""


def detect_bnb_quantization(model: Any) -> dict[str, Any] | None:
    """Inspect live model for bitsandbytes Linear4bit/Linear8bitLt modules."""
    kinds: set[str] = set()
    compute_dtype = None
    for m in model.modules():
        cls_name = type(m).__name__
        mod_name = type(m).__module__
        if not mod_name.startswith("bitsandbytes"):
            continue
        if "4bit" in cls_name.lower():
            kinds.add("q4")
            dt = getattr(m, "compute_dtype", None)
            if dt is not None and compute_dtype is None:
                compute_dtype = str(dt).replace("torch.", "")
        elif "8bit" in cls_name.lower():
            kinds.add("q8")
    if not kinds:
        return None
    scheme = next(iter(kinds)) if len(kinds) == 1 else "mixed"
    qname = "bitsandbytes_nf4" if scheme == "q4" else "bitsandbytes_int8" if scheme == "q8" else "bitsandbytes_mixed"
    return {
        "scheme": scheme,
        "dtype": compute_dtype or "float16",
        "quantization": qname,
        "basis": "live bitsandbytes QLoRA training modules",
    }


def install(
    spec: dict[str, Any],
    emit: Callable[..., None],
    *,
    device_info: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    """Install CUDA training hooks for `runner.run_torch` on a CUDA device."""
    global _ACTIVE
    info = device_info if device_info is not None else probe_cuda_device()
    if not info.get("available"):
        return None

    plan = plan_cuda_training(
        spec,
        capability=tuple(info["capability"]),
        vram_gb=float(info["vram_gb"]),
        bf16_supported=bool(info["bf16_supported"]),
        installed=dict(info.get("installed") or {}),
        device_name=str(info.get("device_name") or ""),
    )

    import torch
    import transformers
    from bistro import trainer as T

    if plan["tf32"]:
        try:
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
            torch.set_float32_matmul_precision("high")
        except Exception:
            pass

    state: dict[str, Any] = {
        "plan": plan,
        "actual_attn": plan["attn_implementation"],
        "attn_note": "",
        "hub_kernels": {},
        "hub_kernel_errors": {},
        "unsloth_active": False,
        "unsloth_error": "",
        "optimizer": "",
        "lm_head_fusion": "",
        "loaded_model_id": None,
        "undos": [],
    }

    emit("cuda_opt", phase="plan", **plan)
    emit(
        "log",
        text=(
            f"✓ CUDA plan ({plan['device_name'] or 'CUDA'} sm{plan['sm']} · {plan['vram_gb']:.1f} GB): "
            f"backend={plan['backend']} · precision={plan['precision']} · quant={plan['quantization']} · "
            f"attn={plan['attn_implementation']} · tf32={plan['tf32']} · opt={plan['optimizer_mode']}"
        ),
    )
    if plan["precision_note"]:
        emit("log", text=f"✓ CUDA precision: {plan['precision_note']}")
    if plan["backend_note"]:
        emit("log", text=f"⚙️ CUDA backend note: {plan['backend_note']}")

    target_repo = str(spec.get("model") or "")
    target_dtype = _torch_dtype(plan["precision"])
    compute_dtype = _torch_dtype(plan["compute_dtype"])
    undos: list[Callable[[], None]] = state["undos"]

    # 1. Hook AutoModel*.from_pretrained for memory-safe streaming load, bnb QLoRA, attn, and Hub/Unsloth kernels
    def _wrap_from_pretrained(cls_obj: Any, cls_name: str) -> None:
        orig_fp = cls_obj.from_pretrained

        def _cuda_from_pretrained(repo, *a, **kw):
            if str(repo) != target_repo or state["loaded_model_id"] is not None:
                return orig_fp(repo, *a, **kw)

            # Optional Unsloth path
            if plan["backend"] == "unsloth":
                try:
                    from unsloth import FastLanguageModel
                    u_model, _u_tok = FastLanguageModel.from_pretrained(
                        model_name=str(repo),
                        max_seq_length=int(spec.get("max_length") or 2048),
                        dtype=target_dtype,
                        load_in_4bit=(plan["quantization"] == "bitsandbytes_nf4"),
                        token=kw.get("token"),
                    )
                    state["unsloth_active"] = True
                    state["actual_attn"] = "unsloth"
                    state["loaded_model_id"] = id(u_model)
                    if getattr(u_model, "is_quantized", False):
                        undos.append(_wrap_bnb_safe_to(u_model))
                    emit("log", text=f"✓ Unsloth FastLanguageModel loaded `{repo}` ({plan['precision']}, quant={plan['quantization']}).")
                    return u_model
                except Exception as exc:
                    err_msg = f"{type(exc).__name__}: {exc}"
                    state["unsloth_error"] = err_msg
                    if plan["strict"]:
                        raise RuntimeError(f"Unsloth backend failed in strict mode: {err_msg}") from exc
                    emit("log", text=f"⚠️ Unsloth unavailable ({err_msg}); falling back to hub_kernels.")
                    plan["backend"] = "hub_kernels"

            call_kw = dict(kw)
            call_kw["low_cpu_mem_usage"] = True
            call_kw.setdefault("device_map", dict(plan["device_map"]))
            call_kw.pop("torch_dtype", None)
            call_kw["dtype"] = target_dtype

            if plan["quantization"] == "bitsandbytes_nf4":
                from transformers import BitsAndBytesConfig
                call_kw["quantization_config"] = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_use_double_quant=True,
                    bnb_4bit_compute_dtype=compute_dtype,
                )
            elif plan["quantization"] == "bitsandbytes_int8":
                from transformers import BitsAndBytesConfig
                call_kw["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)

            attn_want, attn_note = _resolve_attn_for_model(plan, str(repo), call_kw.get("token"))
            state["attn_note"] = attn_note
            tried_attns = [attn_want] if attn_want == "sdpa" else [attn_want, "sdpa"]
            model = None
            last_err: Exception | None = None
            for att in tried_attns:
                attempt_kw = dict(call_kw)
                attempt_kw["attn_implementation"] = att
                try:
                    model = orig_fp(repo, *a, **attempt_kw)
                    state["actual_attn"] = att
                    if att != attn_want and last_err is not None:
                        state["attn_note"] = f"{attn_want} failed ({type(last_err).__name__}); fell back to {att}"
                        emit("log", text=f"⚠️ Attention `{attn_want}` unavailable ({last_err}); using `{att}`.")
                    break
                except Exception as exc:
                    last_err = exc
                    continue
            if model is None:
                # Final fallback without attn_implementation override for custom architectures
                model = orig_fp(repo, *a, **call_kw)
                state["actual_attn"] = "model_default"

            if plan["quantization"] in ("bitsandbytes_nf4", "bitsandbytes_int8"):
                from peft import prepare_model_for_kbit_training
                model = prepare_model_for_kbit_training(
                    model,
                    use_gradient_checkpointing=bool(spec.get("grad_checkpoint", True)),
                    gradient_checkpointing_kwargs={"use_reentrant": False},
                )
                undos.append(_wrap_bnb_safe_to(model))
                emit("log", text=f"✓ Prepared {plan['quantization']} model for k-bit training (compute={plan['compute_dtype']}).")

            if plan["grad_checkpoint_non_reentrant"]:
                gc_undo = _wrap_non_reentrant_gc(model)
                if gc_undo is not None:
                    undos.append(gc_undo)

            if plan["backend"] == "hub_kernels":
                rep = apply_hub_training_kernels(model, capability=tuple(plan["capability"]))
                state["hub_kernels"] = rep["patched"]
                state["hub_kernel_errors"] = rep["errors"]
                undos.append(rep["undo"])
                nonzero = {k: v for k, v in rep["patched"].items() if v}
                emit("log", text=f"✓ Hub training kernels patched: {nonzero or 'none applicable'}")
                if rep["errors"]:
                    emit("log", text=f"⚠️ Hub kernel warnings: {rep['errors']}")

            state["loaded_model_id"] = id(model)
            return model

        cls_obj.from_pretrained = _cuda_from_pretrained
        undos.append(lambda _c=cls_obj, _f=orig_fp: setattr(_c, "from_pretrained", _f))

    for cname in (
        "AutoModelForCausalLM",
        "AutoModelForSeq2SeqLM",
        "AutoModelForSequenceClassification",
        "AutoModelForTokenClassification",
        "AutoModelForImageTextToText",
    ):
        cls_obj = getattr(transformers, cname, None)
        if cls_obj is not None and hasattr(cls_obj, "from_pretrained"):
            _wrap_from_pretrained(cls_obj, cname)

    # 2. Wrap T.materialize_and_fix_model so T4 float16 models aren't cast back to bfloat16
    orig_mat = T.materialize_and_fix_model

    def _cuda_materialize(model, target_device="cpu", target_dtype=torch.float32):
        if id(model) == state["loaded_model_id"] or str(target_device).startswith("cuda"):
            return orig_mat(model, target_device=target_device, target_dtype=_torch_dtype(plan["precision"]))
        return orig_mat(model, target_device=target_device, target_dtype=target_dtype)

    T.materialize_and_fix_model = _cuda_materialize
    undos.append(lambda: setattr(T, "materialize_and_fix_model", orig_mat))

    # 3. Wrap T._safe_get_peft_model for Unsloth fast LoRA patching when Unsloth loaded the model
    orig_peft = T._safe_get_peft_model

    def _cuda_get_peft(model, peft_cfg):
        if state["unsloth_active"] and type(peft_cfg).__name__ == "LoraConfig":
            try:
                from unsloth import FastLanguageModel
                u_peft = FastLanguageModel.get_peft_model(
                    model,
                    r=int(peft_cfg.r),
                    lora_alpha=int(peft_cfg.lora_alpha),
                    lora_dropout=float(peft_cfg.lora_dropout or 0.0),
                    target_modules=peft_cfg.target_modules,
                    bias=getattr(peft_cfg, "bias", "none"),
                    use_gradient_checkpointing="unsloth" if spec.get("grad_checkpoint", True) else False,
                    use_rslora=bool(getattr(peft_cfg, "use_rslora", False)),
                    random_state=int(spec.get("seed") or 42),
                )
                emit("log", text="✓ Unsloth FastLanguageModel.get_peft_model applied.")
                return u_peft
            except Exception as exc:
                emit("log", text=f"⚠️ Unsloth get_peft_model failed ({type(exc).__name__}: {exc}); using PEFT.")
        return orig_peft(model, peft_cfg)

    T._safe_get_peft_model = _cuda_get_peft
    undos.append(lambda: setattr(T, "_safe_get_peft_model", orig_peft))

    # 4. Wrap T.build_custom_optimizer_and_scheduler for fused AdamW / PagedAdamW8bit on CUDA
    orig_opt_fn = T.build_custom_optimizer_and_scheduler

    def _cuda_build_opt(
        model,
        optimizer_name,
        learning_rate,
        weight_decay=0.01,
        total_steps=20,
        warmup_ratio=0.1,
        scheduler_name="cosine",
        meta_wrapper="none",
        use_gc=False,
        embedding_learning_rate=0.0,
        also_pi_lr=0.1,
        also_pi_kl=0.01,
        optimizer_params=None,
    ):
        mode = plan["optimizer_mode"]
        if mode in ("fused_adamw", "paged_adamw_8bit"):
            trainable_named = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
            trainable = [p for _, p in trainable_named]
            if trainable and all(p.is_cuda for p in trainable):
                from bistro.optimizers import build_lr_scheduler
                lr = float(learning_rate)
                wd = float(weight_decay)
                emb_lr = float(embedding_learning_rate or 0.0)
                emb_params = [p for n, p in trainable_named if any(k in n for k in ("embed_tokens", "lm_head", "wte", "wpe"))]
                body_params = [p for n, p in trainable_named if not any(k in n for k in ("embed_tokens", "lm_head", "wte", "wpe"))]
                if emb_lr > 0.0 and emb_params and body_params:
                    param_input: Any = [
                        {"params": body_params, "lr": lr, "weight_decay": wd},
                        {"params": emb_params, "lr": emb_lr, "weight_decay": 0.0},
                    ]
                else:
                    param_input = trainable
                n_trainable = sum(p.numel() for p in trainable)
                use_paged = mode == "paged_adamw_8bit" or n_trainable >= PAGED_OPTIMIZER_PARAM_THRESHOLD
                opt = None
                tag = ""
                if use_paged:
                    try:
                        import bitsandbytes as bnb
                        opt = bnb.optim.PagedAdamW8bit(param_input, lr=lr, weight_decay=wd)
                        tag = "PagedAdamW8bit"
                    except Exception:
                        opt = None
                if opt is None:
                    try:
                        opt = torch.optim.AdamW(param_input, lr=lr, weight_decay=wd, fused=True)
                        tag = "AdamW(fused=True)"
                    except Exception:
                        opt = torch.optim.AdamW(param_input, lr=lr, weight_decay=wd)
                        tag = "AdamW"
                sched_raw = (scheduler_name or "cosine").split()[0].lower().strip()
                sched = build_lr_scheduler(opt, sched_raw, lr, max(1, int(total_steps or 20)), float(warmup_ratio))
                state["optimizer"] = tag
                emit("log", text=f"✓ CUDA optimizer: {tag} ({n_trainable:,} trainable params)")
                return opt, sched, f"{tag} (lr={lr:.2e}, sched={sched_raw})"
        opt, sched, summary = orig_opt_fn(
            model=model,
            optimizer_name=optimizer_name,
            learning_rate=learning_rate,
            weight_decay=weight_decay,
            total_steps=total_steps,
            warmup_ratio=warmup_ratio,
            scheduler_name=scheduler_name,
            meta_wrapper=meta_wrapper,
            use_gc=use_gc,
            embedding_learning_rate=embedding_learning_rate,
            also_pi_lr=also_pi_lr,
            also_pi_kl=also_pi_kl,
            optimizer_params=optimizer_params,
        )
        state["optimizer"] = summary
        return opt, sched, summary

    T.build_custom_optimizer_and_scheduler = _cuda_build_opt
    undos.append(lambda: setattr(T, "build_custom_optimizer_and_scheduler", orig_opt_fn))

    # 5. Wrap TrainingArguments.__post_init__ so T4 uses fp16=True (not bf16=True), L4 enables tf32 & pin_memory
    orig_post = transformers.TrainingArguments.__post_init__

    def _cuda_post_init(self, *a, **k):
        self.bf16 = plan["precision"] == "bfloat16"
        self.fp16 = plan["precision"] == "float16"
        if hasattr(self, "tf32"):
            self.tf32 = bool(plan["tf32"])
        if plan["pin_memory"] and hasattr(self, "dataloader_pin_memory"):
            self.dataloader_pin_memory = True
        if getattr(self, "gradient_checkpointing", False) and plan["grad_checkpoint_non_reentrant"]:
            gck = dict(getattr(self, "gradient_checkpointing_kwargs", None) or {})
            gck.setdefault("use_reentrant", False)
            self.gradient_checkpointing_kwargs = gck
        return orig_post(self, *a, **k)

    transformers.TrainingArguments.__post_init__ = _cuda_post_init
    undos.append(lambda: setattr(transformers.TrainingArguments, "__post_init__", orig_post))

    _ACTIVE = state
    return state


def attach_trainer(trainer: Any, spec: dict[str, Any], emit: Callable[..., None]) -> dict[str, Any]:
    """Attach post-build CUDA optimizations (fused LM-head check) and emit the ready receipt."""
    state = _ACTIVE
    if state is None:
        return {}
    plan = state["plan"]
    if plan["backend"] == "hub_kernels" and plan["hub_ops"].get("liger_fused_ce"):
        ce = install_fused_ce_loss(trainer, spec)
        state["lm_head_fusion"] = ce["mode"]
        if "undo" in ce:
            state["undos"].append(ce["undo"])
    elif _has_trl_fused_lm_head(trainer.model):
        state["lm_head_fusion"] = "trl_triton_chunked"
    else:
        state["lm_head_fusion"] = "model_default"

    receipt = {
        "phase": "ready",
        "device_name": plan["device_name"],
        "capability": plan["capability"],
        "sm": plan["sm"],
        "vram_gb": plan["vram_gb"],
        "backend": plan["backend"],
        "precision": plan["precision"],
        "quantization": plan["quantization"],
        "attn_implementation": state["actual_attn"],
        "attn_note": state["attn_note"],
        "hub_kernels": state["hub_kernels"],
        "hub_kernel_errors": state["hub_kernel_errors"],
        "lm_head_fusion": state["lm_head_fusion"],
        "optimizer": state["optimizer"],
        "tf32": plan["tf32"],
        "unsloth_active": state["unsloth_active"],
        "unsloth_error": state["unsloth_error"],
    }
    emit("cuda_opt", **receipt)
    emit(
        "log",
        text=(
            f"✓ CUDA ready: attn={receipt['attn_implementation']} · lm_head={receipt['lm_head_fusion']} · "
            f"opt={receipt['optimizer'] or 'default'} · unsloth={receipt['unsloth_active']}"
        ),
    )
    return receipt


def cleanup() -> None:
    """Restore all hooks installed by `install()`."""
    global _ACTIVE
    state = _ACTIVE
    _ACTIVE = None
    if not state:
        return
    for fn in reversed(state.get("undos", [])):
        try:
            fn()
        except Exception:
            pass
    state["undos"].clear()
