"""Transformers `AttentionInterface` adapter matching `metal-flash-sdpa@v2`."""
from __future__ import annotations

import torch
from transformers.integrations.sdpa_attention import sdpa_attention_forward

from . import flash_attn_func, flash_attn_varlen_func


def attention(
    module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: torch.Tensor | None,
    dropout: float = 0.0,
    scaling: float | None = None,
    is_causal: bool | None = None,
    **kwargs,
):
    """Return `[batch, sequence, heads, dim]` per Hugging Face `AttentionInterface`."""
    causal = bool(getattr(module, "is_causal", True)) if is_causal is None else bool(is_causal)
    packed_q = kwargs.get("cu_seq_lens_q")
    packed_k = kwargs.get("cu_seq_lens_k")
    max_q = kwargs.get("max_length_q")
    max_k = kwargs.get("max_length_k")
    packed = (packed_q, packed_k, max_q, max_k)
    has_packed = any(item is not None for item in packed)

    if attention_mask is not None or dropout or kwargs.get("output_attentions", False) or (
        not has_packed and causal and query.shape[2] not in (1, key.shape[2])
    ):
        return sdpa_attention_forward(
            module, query, key, value, attention_mask,
            dropout=dropout, scaling=scaling, is_causal=is_causal, **kwargs,
        )

    sw = kwargs.get("sliding_window")
    window_size = (int(sw) - 1, 0) if sw is not None else (-1, -1)
    softcap = float(kwargs.get("softcap") or 0.0)
    s_aux = kwargs.get("s_aux")
    q, k, v = (t.transpose(1, 2).contiguous() for t in (query, key, value))
    if has_packed:
        if not all(item is not None for item in packed) or q.shape[0] != 1:
            raise ValueError("Packed metal_flash_sdpa requires batch=1 and cu_seq_lens/max_length pairs")
        out = flash_attn_varlen_func(
            q[0], k[0], v[0], packed_q, packed_k, int(max_q), int(max_k),
            softmax_scale=scaling, causal=causal, window_size=window_size, softcap=softcap, s_aux=s_aux,
        )
        return out.unsqueeze(0), None
    out = flash_attn_func(
        q, k, v, softmax_scale=scaling, causal=causal,
        window_size=window_size, softcap=softcap, s_aux=s_aux,
    )
    return out, None
