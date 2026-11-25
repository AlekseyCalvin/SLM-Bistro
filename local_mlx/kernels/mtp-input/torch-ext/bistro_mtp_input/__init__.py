"""Fuse the Qwen3.5 predictor's two RMSNorms and concatenation."""

import torch
import triton
import triton.language as tl


@triton.jit
def _norm_concat(E, H, WE, WH, Y,
                 D: tl.constexpr, BLOCK: tl.constexpr,
                 EPS_E: tl.constexpr, EPS_H: tl.constexpr):
    row = tl.program_id(0)
    input_half = tl.program_id(1)
    col = tl.arange(0, BLOCK)
    if input_half == 0:
        x = tl.load(E + row * D + col, col < D, 0).to(tl.float32)
        w = tl.load(WE + col, col < D, 0).to(tl.float32)
    else:
        x = tl.load(H + row * D + col, col < D, 0).to(tl.float32)
        w = tl.load(WH + col, col < D, 0).to(tl.float32)
    eps = tl.where(input_half == 0, EPS_E, EPS_H)
    norm = x * tl.rsqrt(tl.sum(x * x, axis=0) / D + eps)
    tl.store(Y + row * (2 * D) + input_half * D + col, norm * (1.0 + w), col < D)


def norm_concat(embedding, hidden, embedding_weight, hidden_weight, embedding_eps, hidden_eps):
    """Return [RMSNorm(embedding), RMSNorm(hidden)], with zero-centred gains."""
    if embedding.shape != hidden.shape or embedding.ndim < 1:
        raise ValueError("MTP inputs must have the same non-scalar shape")
    if not embedding.is_cuda or embedding.dtype not in (torch.float16, torch.bfloat16):
        raise ValueError("MTP input requires CUDA fp16 or bf16")
    if hidden.device != embedding.device or hidden.dtype != embedding.dtype:
        raise ValueError("MTP embedding and hidden state must agree on device and dtype")
    width = hidden.shape[-1]
    if not 0 < width <= 16384:
        raise ValueError("MTP width must be in [1, 16384]")
    for gain in (embedding_weight, hidden_weight):
        if gain.shape != (width,) or gain.device != embedding.device or not gain.is_floating_point():
            raise ValueError("RMSNorm gains must be floating-point [width] on the input device")
    out = embedding.new_empty((*embedding.shape[:-1], 2 * width))
    rows = embedding.numel() // width
    if rows:
        _norm_concat[(rows, 2)](
            embedding.contiguous(), hidden.contiguous(),
            embedding_weight.contiguous(), hidden_weight.contiguous(), out,
            width, triton.next_power_of_2(width), embedding_eps, hidden_eps,
            num_warps=4, enable_fp_fusion=False,
        )
    return out


def vllm_predictor_input(predictor, embedding, hidden):
    """Call at vLLM's pre-FC site. Keep the predictor FC and verification intact."""
    en = predictor.pre_fc_norm_embedding
    hn = predictor.pre_fc_norm_hidden
    if not embedding.is_cuda:
        return torch.cat((en(embedding), hn(hidden)), dim=-1)
    return norm_concat(embedding, hidden, en.weight, hn.weight, en.variance_epsilon, hn.variance_epsilon)
