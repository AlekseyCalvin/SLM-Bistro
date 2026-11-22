"""Kernel-backed KV cache format registry — contract with Sol's `bistro_local/kv_formats.py`.

Host-safe: imports zero GPU or ML frameworks at module load time. Every entry in
`FORMATS` carries:
  id, label, backends, k_bits, v_bits, group, exact,
  bytes_per_token(kv_heads, k_dim, v_dim) -> int,
  make_cache(model, layer_index, n_layers, settings) -> cache,
  attention(model) -> bool | None,
  evidence: dict
"""
from __future__ import annotations

from typing import Any, Callable


def _affine_vec_bytes(dim: int, bits: int, group: int) -> int:
    if bits >= 16:
        return dim * 2
    g = min(group, dim) if dim > 0 else group
    n_groups = max(1, (dim + g - 1) // g)
    packed = (dim * bits + 7) // 8
    return packed + n_groups * 4  # fp16 scale + fp16 bias per group


def _polar_vec_bytes(dim: int, bits: int) -> int:
    if bits == 4:
        return ((dim + 1) // 2) + 4  # nibble-packed (D-1) angles + fp32 norm
    return max(1, dim - 1) + 4       # uint8 angles + fp32 norm


def _qjl_k_vec_bytes(dim: int, sketch_ratio: int = 2) -> int:
    m = min(768, max(64, ((dim * sketch_ratio + 31) // 32) * 32))
    return (m // 8) + 4  # packed uint32 sketch + fp32 norm


def _bytes_fn(k_kind: str, k_bits: int, v_kind: str, v_bits: int, group: int) -> Callable[[int, int, int], int]:
    def _calc(kv_heads: int, k_dim: int, v_dim: int) -> int:
        if k_kind == "affine":
            kb = _affine_vec_bytes(k_dim, k_bits, group)
        elif k_kind == "polar":
            kb = _polar_vec_bytes(k_dim, k_bits)
        elif k_kind == "qjl":
            kb = _qjl_k_vec_bytes(k_dim)
        else:
            kb = k_dim * 2

        if v_kind == "affine":
            vb = _affine_vec_bytes(v_dim, v_bits, group)
        elif v_kind == "polar":
            vb = _polar_vec_bytes(v_dim, v_bits)
        else:
            vb = v_dim * 2
        return int(kv_heads) * (kb + vb)

    return _calc


def _is_torch_model(model: Any, settings: dict | None) -> bool:
    backend = str((settings or {}).get("backend", "") or "").lower()
    if backend.startswith("torch"):
        return True
    if backend.startswith("mlx"):
        return False
    mod = type(model).__module__ if model is not None else ""
    return mod.startswith(("transformers.", "torch.")) or hasattr(model, "parameters") and hasattr(model, "state_dict")


def _make_cache_fn(fmt_id: str) -> Callable[[Any, int, int, dict | None], Any]:
    def _make(model: Any, layer_index: int, n_layers: int, settings: dict | None = None):
        if _is_torch_model(model, settings):
            from . import torch_kv
            return torch_kv.make_torch_cache_layer(fmt_id, model, layer_index, n_layers, settings)
        from . import mlx_kv
        return mlx_kv.make_mlx_cache(fmt_id, model, layer_index, n_layers, settings)

    return _make


def _make_attention_fn(fmt_id: str) -> Callable[[Any], Any]:
    def _patch(model: Any):
        if _is_torch_model(model, None):
            from . import torch_kv
            return torch_kv.patch_torch_attention(model, fmt_id=fmt_id)
        from . import mlx_kv
        return mlx_kv.patch_mlx_attention(model)

    return _patch


FORMATS: list[dict[str, Any]] = [
    {
        "id": "fused_k8v4",
        "label": "Fused K8 · V4 (boundary FP16)",
        "backends": ["mlx", "torch-mps"],
        "k_bits": 8,
        "v_bits": 4,
        "group": 32,
        "exact": False,
        "bytes_per_token": _bytes_fn("affine", 8, "affine", 4, 32),
        "make_cache": _make_cache_fn("fused_k8v4"),
        "attention": _make_attention_fn("fused_k8v4"),
        "evidence": {
            "source": "https://arxiv.org/abs/2604.16957; https://github.com/TheTom/turboquant_plus",
            "basis": "Asymmetric K8/V4 with first/last 2 boundary layers in FP16 and sparse V dequant; avoids K-side softmax amplification.",
            "status": "pending_metal_run",
            "gpu_script": "local_mlx/tests/gpu/neon_k1_mlx_fused.py",
        },
    },
    {
        "id": "fused_k16v4",
        "label": "Fused K16 · V4",
        "backends": ["mlx", "torch-mps"],
        "k_bits": 16,
        "v_bits": 4,
        "group": 32,
        "exact": False,
        "bytes_per_token": _bytes_fn("affine", 16, "affine", 4, 32),
        "make_cache": _make_cache_fn("fused_k16v4"),
        "attention": _make_attention_fn("fused_k16v4"),
        "evidence": {
            "source": "https://github.com/TheTom/turboquant_plus",
            "basis": "Exact FP16 keys with fused packed int4 values; zero routing error.",
            "status": "pending_metal_run",
            "gpu_script": "local_mlx/tests/gpu/neon_k1_mlx_fused.py",
        },
    },
    {
        "id": "fused_int4",
        "label": "Fused INT4 (boundary FP16)",
        "backends": ["mlx", "torch-mps"],
        "k_bits": 4,
        "v_bits": 4,
        "group": 32,
        "exact": False,
        "bytes_per_token": _bytes_fn("affine", 4, "affine", 4, 32),
        "make_cache": _make_cache_fn("fused_int4"),
        "attention": _make_attention_fn("fused_int4"),
        "evidence": {
            "source": "https://arxiv.org/abs/2604.16957",
            "basis": "Direct port of turboquant-llama3.170B fused int4 K/V Metal kernel with Split-K, causal prefill, and boundary FP16.",
            "status": "pending_metal_run",
            "gpu_script": "local_mlx/tests/gpu/neon_k1_mlx_fused.py",
        },
    },
    {
        "id": "fused_k8v2",
        "label": "Fused K8 · V2 (boundary FP16)",
        "backends": ["mlx", "torch-mps"],
        "k_bits": 8,
        "v_bits": 2,
        "group": 32,
        "exact": False,
        "bytes_per_token": _bytes_fn("affine", 8, "affine", 2, 32),
        "make_cache": _make_cache_fn("fused_k8v2"),
        "attention": _make_attention_fn("fused_k8v2"),
        "evidence": {
            "source": "https://github.com/TheTom/turboquant_plus",
            "basis": "Boundary V policy: K8 throughout, 2-bit packed V on interior layers, FP16 on first/last 2 layers.",
            "status": "pending_metal_run",
            "gpu_script": "local_mlx/tests/gpu/neon_k1_mlx_fused.py",
        },
    },
    {
        "id": "fused_polar4",
        "label": "Fused PolarQuant 4-bit (boundary FP16)",
        "backends": ["mlx", "torch-mps"],
        "k_bits": 4,
        "v_bits": 4,
        "group": 128,
        "exact": False,
        "bytes_per_token": _bytes_fn("polar", 4, "polar", 4, 128),
        "make_cache": _make_cache_fn("fused_polar4"),
        "attention": _make_attention_fn("fused_polar4"),
        "evidence": {
            "source": "https://arxiv.org/abs/2502.02617; https://arxiv.org/abs/2604.16957",
            "basis": "Nibble-packed 4-bit recursive polar coordinates with fused top-down SIMD decode and fixed root-level indexing.",
            "status": "pending_metal_run",
            "gpu_script": "local_mlx/tests/gpu/neon_k1_mlx_fused.py",
        },
    },
    {
        "id": "fused_k8_polar4",
        "label": "Fused K8 · PolarQuant V4 (boundary FP16)",
        "backends": ["mlx", "torch-mps"],
        "k_bits": 8,
        "v_bits": 4,
        "group": 32,
        "exact": False,
        "bytes_per_token": _bytes_fn("affine", 8, "polar", 4, 32),
        "make_cache": _make_cache_fn("fused_k8_polar4"),
        "attention": _make_attention_fn("fused_k8_polar4"),
        "evidence": {
            "source": "https://arxiv.org/abs/2502.02617; https://github.com/TheTom/turboquant_plus",
            "basis": "Asymmetric K8 affine + 4-bit nibble-packed PolarQuant V with boundary FP16.",
            "status": "pending_metal_run",
            "gpu_script": "local_mlx/tests/gpu/neon_k1_mlx_fused.py",
        },
    },
    {
        "id": "fused_polar5",
        "label": "Fused PolarQuant 5-bit (boundary FP16)",
        "backends": ["mlx", "torch-mps"],
        "k_bits": 5,
        "v_bits": 5,
        "group": 128,
        "exact": False,
        "bytes_per_token": _bytes_fn("polar", 5, "polar", 5, 128),
        "make_cache": _make_cache_fn("fused_polar5"),
        "attention": _make_attention_fn("fused_polar5"),
        "evidence": {
            "source": "https://arxiv.org/abs/2604.16957",
            "basis": "5-bit PolarQuant matching turboquant-llama3.170B validation (32 angle bins, cosine sim ~0.989).",
            "status": "pending_metal_run",
            "gpu_script": "local_mlx/tests/gpu/neon_k1_mlx_fused.py",
        },
    },
    {
        "id": "fused_qjl",
        "label": "Fused QJL 1-bit K · INT4 V (experimental)",
        "backends": ["mlx", "torch-mps"],
        "k_bits": 1,
        "v_bits": 4,
        "group": 32,
        "exact": False,
        "bytes_per_token": _bytes_fn("qjl", 1, "affine", 4, 32),
        "make_cache": _make_cache_fn("fused_qjl"),
        "attention": _make_attention_fn("fused_qjl"),
        "evidence": {
            "source": "https://arxiv.org/abs/2406.03482; https://arxiv.org/abs/2604.16957",
            "basis": "1-bit Rademacher key sketch (XNOR + popcount in Metal) + int4 V. Optional; score variance compounds on deep models (>32 layers).",
            "status": "pending_metal_run",
            "gpu_script": "local_mlx/tests/gpu/neon_k1_mlx_fused.py",
        },
    },
]

_BY_ID = {f["id"]: f for f in FORMATS}


def by_id(fmt_id: str) -> dict[str, Any] | None:
    return _BY_ID.get(fmt_id)


def format_ids(backend: str | None = None) -> list[str]:
    if not backend:
        return [f["id"] for f in FORMATS]
    return [f["id"] for f in FORMATS if backend in f["backends"]]
