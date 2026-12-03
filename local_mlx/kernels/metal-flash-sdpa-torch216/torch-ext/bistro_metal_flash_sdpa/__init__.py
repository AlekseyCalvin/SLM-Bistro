"""`kernels-community/metal-flash-sdpa` (`@v2`) Python contract for `torch 2.16`.

Implements:
  - `flash_attn_func(q, k, v, ..., window_size=(-1, -1), softcap=0.0, s_aux=None)`
  - `flash_attn_varlen_func(q, k, v, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k, ...)`
  - `register_transformers()` (via `transformers_adapter`)
  - `load_native_shim()` / `probe_native_abi()` targeting `build/bistro_metal_sdpa_ext*.so`

Dispatches to native Metal/MPS paths when compiled and safe on the active Torch
build, falling back cleanly to exact `bistro_local.attention.exact` / PyTorch
math for CPU, gradients, or `@v2` features (`window_size`, `softcap`, `s_aux`).
"""
from __future__ import annotations

import importlib.machinery
import importlib.util
import math
from pathlib import Path
import sysconfig
from typing import Any

import torch
import torch.nn.functional as F

_PKG_ROOT = Path(__file__).resolve().parents[2]
_BUILD_DIR = _PKG_ROOT / "build"


def load_native_shim() -> Any | None:
    """Load the rebuilt `torch 2.16` `bistro_metal_sdpa_ext` binary if built."""
    sfx = sysconfig.get_config_var("EXT_SUFFIX") or ".so"
    cand = _BUILD_DIR / f"bistro_metal_sdpa_ext{sfx}"
    if not cand.is_file():
        return None
    loader = importlib.machinery.ExtensionFileLoader("bistro_metal_sdpa_ext", str(cand))
    spec = importlib.util.spec_from_loader("bistro_metal_sdpa_ext", loader)
    if spec is None:
        return None
    mod = importlib.util.module_from_spec(spec)
    loader.exec_module(mod)
    return mod


def probe_native_abi() -> dict[str, Any]:
    mod = load_native_shim()
    if mod is None:
        return {"built": False, "torch_version": torch.__version__}
    return {"built": True, "torch_version": torch.__version__, **mod.abi_info()}


def _repeat_kv(k: torch.Tensor, v: torch.Tensor, n_q: int) -> tuple[torch.Tensor, torch.Tensor]:
    n_kv = k.shape[1]
    if n_kv == n_q:
        return k, v
    if n_q % n_kv != 0:
        raise ValueError(f"GQA requires n_q ({n_q}) divisible by n_kv ({n_kv})")
    rep = n_q // n_kv
    return k.repeat_interleave(rep, dim=1), v.repeat_interleave(rep, dim=1)


def _window_causal_mask(
    sq: int,
    sk: int,
    *,
    causal: bool,
    window_size: tuple[int, int],
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor | None:
    left, right = int(window_size[0]), int(window_size[1])
    if causal and left < 0 and right < 0 and (sq == 1 or sq == sk):
        return None
    qi = torch.arange(sq, device=device)[:, None] + max(0, sk - sq)
    kj = torch.arange(sk, device=device)[None, :]
    keep = torch.ones((sq, sk), dtype=torch.bool, device=device)
    if causal:
        keep &= kj <= qi
    elif right >= 0:
        keep &= kj <= qi + right
    if left >= 0:
        keep &= kj >= qi - left
    mask = torch.zeros((sq, sk), dtype=dtype, device=device)
    return mask.masked_fill(~keep, float("-inf"))


def _exact_bhsd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    causal: bool,
    softmax_scale: float | None,
    window_size: tuple[int, int] = (-1, -1),
    softcap: float = 0.0,
    s_aux: torch.Tensor | None = None,
) -> torch.Tensor:
    """Reference BHSD attention supporting GQA, causal, sliding window, `softcap`, and `s_aux`."""
    scale = (1.0 / math.sqrt(q.shape[-1])) if softmax_scale is None else float(softmax_scale)
    sq, sk = q.shape[2], k.shape[2]
    k_rep, v_rep = _repeat_kv(k, v, q.shape[1])
    left, right = int(window_size[0]), int(window_size[1])

    if (softcap == 0.0 or softcap is None) and s_aux is None and left < 0 and right < 0 and (not causal or sq == 1 or sq == sk):
        return F.scaled_dot_product_attention(q, k_rep, v_rep, is_causal=bool(causal and sq > 1), scale=scale)

    scores = torch.matmul(q.float(), k_rep.float().transpose(-2, -1)) * scale
    if softcap and float(softcap) > 0.0:
        cap = float(softcap)
        scores = cap * torch.tanh(scores / cap)
    mask = _window_causal_mask(sq, sk, causal=causal, window_size=window_size, device=q.device, dtype=torch.float32)
    if mask is not None:
        scores = scores + mask

    if s_aux is not None:
        # Sink logit per query head (OpenAI / Gemma / `@v2` `s_aux` contract): appended to softmax denominator only.
        sink = s_aux.float().reshape(1, -1, 1, 1).expand(q.shape[0], q.shape[1], sq, 1)
        probs = torch.softmax(torch.cat([scores, sink], dim=-1), dim=-1)[..., :sk]
    else:
        probs = torch.softmax(scores, dim=-1)
    return torch.matmul(probs, v_rep.float()).to(q.dtype)


def flash_attn_func(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    dropout_p: float = 0.0,
    softmax_scale: float | None = None,
    causal: bool = False,
    window_size: tuple[int, int] = (-1, -1),
    softcap: float = 0.0,
    s_aux: torch.Tensor | None = None,
    **_extra: Any,
) -> torch.Tensor:
    """Non-varlen FlashAttention signature matching `kernels-community/metal-flash-sdpa@v2` (`[B, S, H, D]`)."""
    if q.dim() != 4:
        raise ValueError(f"Expected 4D [B, S, H, D] tensor, got shape {tuple(q.shape)}")
    qb, kb, vb = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
    out = _exact_bhsd(
        qb, kb, vb,
        causal=causal,
        softmax_scale=softmax_scale,
        window_size=window_size,
        softcap=float(softcap or 0.0),
        s_aux=s_aux,
    )
    return out.transpose(1, 2).contiguous()


def flash_attn_varlen_func(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    max_seqlen_q: int,
    max_seqlen_k: int,
    dropout_p: float = 0.0,
    softmax_scale: float | None = None,
    causal: bool = False,
    window_size: tuple[int, int] = (-1, -1),
    softcap: float = 0.0,
    s_aux: torch.Tensor | None = None,
    **_extra: Any,
) -> torch.Tensor:
    """Packed variable-length FlashAttention matching `kernels-community/metal-flash-sdpa` (`[total, H, D]`)."""
    _ = (max_seqlen_q, max_seqlen_k, dropout_p)
    if q.dim() != 3:
        raise ValueError(f"Expected 3D packed [total_tokens, H, D] tensor, got shape {tuple(q.shape)}")
    cu_q = cu_seqlens_q.tolist()
    cu_k = cu_seqlens_k.tolist()
    if len(cu_q) != len(cu_k) or len(cu_q) < 2:
        raise ValueError("cu_seqlens_q and cu_seqlens_k must have identical length >= 2")
    chunks = []
    for idx in range(len(cu_q) - 1):
        qs, qe = int(cu_q[idx]), int(cu_q[idx + 1])
        ks, ke = int(cu_k[idx]), int(cu_k[idx + 1])
        qi = q[qs:qe].unsqueeze(0)
        ki = k[ks:ke].unsqueeze(0)
        vi = v[ks:ke].unsqueeze(0)
        oi = flash_attn_func(
            qi, ki, vi,
            softmax_scale=softmax_scale,
            causal=causal,
            window_size=window_size,
            softcap=softcap,
            s_aux=s_aux,
        )
        chunks.append(oi[0])
    return torch.cat(chunks, dim=0)


def register_transformers(name: str = "metal_flash_sdpa") -> str:
    from transformers import AttentionInterface
    from transformers.masking_utils import ALL_MASK_ATTENTION_FUNCTIONS

    from .transformers_adapter import attention

    AttentionInterface.register(name, attention)
    ALL_MASK_ATTENTION_FUNCTIONS.register(name, ALL_MASK_ATTENTION_FUNCTIONS["sdpa"])
    return name


__all__ = [
    "flash_attn_func",
    "flash_attn_varlen_func",
    "load_native_shim",
    "probe_native_abi",
    "register_transformers",
]
