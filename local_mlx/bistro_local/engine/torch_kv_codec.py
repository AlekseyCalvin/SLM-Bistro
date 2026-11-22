"""Independent K/V codecs for the Transformers cache protocol."""
from __future__ import annotations

from functools import lru_cache
from math import sqrt

import torch
from torch.nn.functional import pad

from .kv_codebook import centroid_values


def _pack(codes, bits):
    unit = 8 if bits == 3 else 8 // bits
    codes = codes.reshape(*codes.shape[:-1], -1, unit).to(torch.int32)
    word = (codes << (bits * torch.arange(unit, device=codes.device, dtype=torch.int32))).sum(-1, dtype=torch.int32)
    if bits == 3:
        word = (word.unsqueeze(-1) >> torch.arange(0, 24, 8, device=codes.device, dtype=torch.int32)).flatten(-2)
    return word.to(torch.uint8)


def _unpack(payload, bits):
    if bits == 8:
        return payload   # one code per byte: the payload is the codes
    word = payload.to(torch.int32)
    if bits == 3:
        lanes = torch.arange(0, 24, 8, device=word.device, dtype=torch.int32)
        word = (word.reshape(*word.shape[:-1], -1, 3) << lanes).sum(-1, dtype=torch.int32)
    unit = 8 if bits == 3 else 8 // bits
    shift = bits * torch.arange(unit, device=word.device, dtype=torch.int32)
    return ((word.unsqueeze(-1) >> shift) & ((1 << bits) - 1)).flatten(-2)


def _wht(x):
    width = x.shape[-1]
    for stride in (1 << i for i in range(width.bit_length() - 1)):
        y = x.reshape(*x.shape[:-1], -1, 2, stride)
        a, b = y.unbind(-2)
        x = torch.stack((a + b, a - b), dim=-2).flatten(-3)
    return x / sqrt(width)


@lru_cache(maxsize=24)
def _codebook(width, bits, device, seed):
    levels = torch.tensor(centroid_values(bits), dtype=torch.float32, device=device)
    boundaries = (levels[1:] + levels[:-1]) / 2
    rng = torch.Generator().manual_seed(seed)
    signs = (torch.randint(0, 2, (width,), generator=rng) * 2 - 1).to(device=device, dtype=torch.float32)
    return levels, boundaries, signs


def encode(x, bits, group, *, turbo=False, seed=42):
    if bits == 16:
        return (x,)
    if turbo:
        width = 1 << (x.shape[-1] - 1).bit_length()
        y = pad(x.float(), (0, width - x.shape[-1]))
        norm = torch.linalg.vector_norm(y, dim=-1, keepdim=True)
        levels, edges, signs = _codebook(width, bits, x.device, seed)
        z = _wht(y * signs) / norm.clamp_min(1e-12) * sqrt(width)
        # Comparisons work on MPS and avoid bucketize's device-specific dispatch.
        codes = (z.unsqueeze(-1) > edges).sum(-1, dtype=torch.int32)
        recon_norm = torch.linalg.vector_norm(levels[codes.long()], dim=-1, keepdim=True)
        return _pack(codes, bits), (norm / recon_norm.clamp_min(1e-12)).to(x.dtype)
    width = (x.shape[-1] + group - 1) // group * group
    y = pad(x.float(), (0, width - x.shape[-1])).reshape(*x.shape[:-1], -1, group)
    low, high = y.amin(-1, keepdim=True), y.amax(-1, keepdim=True)
    maximum = (1 << bits) - 1
    scale = (high - low) / maximum
    codes = ((y - low) / torch.where(scale > 0, scale, 1)).round().clamp(0, maximum)
    return _pack(codes.flatten(-2), bits), scale.squeeze(-1).to(x.dtype), low.squeeze(-1).to(x.dtype)


def decode(parts, width, bits, group, *, turbo=False, seed=42):
    if bits == 16 or len(parts) == 1:
        return parts[0]
    payload, scale = parts[:2]
    codes = _unpack(payload, bits)
    if turbo:
        levels, _, signs = _codebook(codes.shape[-1], bits, payload.device, seed)
        restored = _wht(levels[codes.long()]) * signs * scale.float()
    else:
        # One fused multiply-add in the cache's dtype: no float32 copies of the whole history per step.
        codes = codes.reshape(*scale.shape, group).to(scale.dtype)
        restored = torch.addcmul(parts[2].unsqueeze(-1), codes, scale.unsqueeze(-1)).flatten(-2)
    return restored[..., :width].to(scale.dtype)
