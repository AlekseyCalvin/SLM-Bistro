"""Transformers AttentionInterface, with the SDPA mask contract."""

import math
from functools import lru_cache

import torch
from transformers.integrations.sdpa_attention import sdpa_attention_forward

from . import wheel


@lru_cache
def _is_sm75(device):
    return torch.cuda.get_device_capability(device) == (7, 5)


def attention(module, query, key, value, attention_mask, dropout=0.0,
              scaling=None, is_causal=None, **kwargs):
    """Return [batch, sequence, heads, dim] per AttentionInterface."""
    causal = getattr(module, "is_causal", True) if is_causal is None else is_causal
    packed_q = kwargs.get("cu_seq_lens_q")
    packed_k = kwargs.get("cu_seq_lens_k")
    max_q = kwargs.get("max_length_q")
    max_k = kwargs.get("max_length_k")
    packed = (packed_q, packed_k, max_q, max_k)
    has_packed = any(item is not None for item in packed)
    needs_grad = torch.is_grad_enabled() and any(t.requires_grad for t in (query, key, value))
    supported = (
        query.is_cuda and _is_sm75(query.device)
        and all(t.device == query.device and t.dtype == torch.float16 for t in (query, key, value))
        and query.shape[-1] in (32, 64, 96, 128, 256)
        and query.shape[-1] == key.shape[-1] == value.shape[-1]
        and attention_mask is None and not dropout and not needs_grad
        and (scaling is None or (math.isfinite(scaling) and scaling > 0))
        and all(kwargs.get(arg) is None for arg in
                ("sliding_window", "softcap", "s_aux", "position_bias", "packed_block_mask"))
        and not kwargs.get("output_attentions", False)
    )
    # Transformers SDPA uses an upper-left mask for rectangular multi-row
    # inputs without an explicit mask. Only packed callers opt into FA semantics.
    if not supported or (not has_packed and causal and query.shape[2] not in (1, key.shape[2])):
        return sdpa_attention_forward(
            module, query, key, value, attention_mask, dropout=dropout,
            scaling=scaling, is_causal=is_causal, **kwargs,
        )

    fa = wheel()
    q, k, v = (tensor.transpose(1, 2).contiguous() for tensor in (query, key, value))
    if has_packed:
        if not all(item is not None for item in packed) or q.shape[0] != 1:
            raise ValueError("Packed FATuring requires batch=1 and both cu_seq_lens/max_length pairs")
        result = fa.flash_attn_varlen_func(
            q[0], k[0], v[0], packed_q, packed_k, max_q, max_k,
            softmax_scale=scaling, causal=causal,
        )
        return result.unsqueeze(0), None
    return fa.flash_attn_func(q, k, v, softmax_scale=scaling, causal=causal), None
