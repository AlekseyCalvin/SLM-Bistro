"""Compute kernels for SLM Bistro: fused quantized KV attention (MLX & Torch MPS),
Universal Metal Flash Attention (UMFA), and optional Apple GPU Triton dispatch.

Host-safe to import: heavy frameworks (`mlx`, `torch`, compiled extensions) are
imported lazily inside call sites so host RPCs (`engine.plan`, `engine.options`)
stay light.
"""
from __future__ import annotations

from .kv import FORMATS, by_id, format_ids

__all__ = ["FORMATS", "by_id", "format_ids"]
