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
        "defer": True,
        "bytes_per_token": _bytes_fn("affine", 8, "affine", 4, 32),
        "make_cache": _make_cache_fn("fused_k8v4"),
        "attention": _make_attention_fn("fused_k8v4"),
        "evidence": {
            "source": "https://arxiv.org/abs/2604.16957; https://github.com/TheTom/turboquant_plus",
            "basis": "Asymmetric K8/V4 with first/last 2 boundary layers in FP16 and sparse V dequant; avoids K-side softmax amplification.",
            "status": "verified_metal_m3",
            "measured_on": "Apple M3 (16 GB, macOS, MLX + PyTorch MPS)",
            "results_file": "local_mlx/tests/gpu/neon_m1_b1_results.json",
            "model_probe": {
                "model": "SmolLM2-360M-Instruct",
                "mlx_24tok_vs_fp16": {"kl": 0.000121, "top1_agree": 1.0},
                "mps_24tok_vs_fp16": {"kl": 0.000050, "top1_agree": 1.0},
                "mlx_4k_tps": {"prefill": 470.3, "decode": 36.8, "kv_mb": 86.33},
                "mlx_8k_tps": {"prefill": 244.0, "decode": 29.6, "kv_mb": 167.58},
                "mps_4k_tps": {"prefill": 449.4, "decode": 44.7},
                "mps_8k_tps": {"prefill": 221.2, "decode": 37.6},
            },
            "e4_2026_11_26": {
                "machine": "Apple M3, 16 GB, MLX 0.32.4",
                "protocol": "Paired decode, exact cache interleaved with the fused cache on the same prompt; "
                            "teacher-forced KL at 8192 tokens, 24 positions.",
                "models": {
                    "Qwen/Qwen3-1.7B": {
                        "exact_tok_s": {"1024": 23.97, "4096": 19.58, "8192": 16.61, "16384": 15.72, "32768": 11.65},
                        "fused_tok_s": {"1024": 21.97, "4096": 17.17, "8192": 15.28, "16384": 15.69, "32768": 12.13},
                        "cache_mb": {"16384": [1908.4, 1048.7], "32768": [3787.5, 2021.8]},
                        "kl_8192": 0.0, "top1": 1.0,
                    },
                    "Qwen/Qwen2.5-0.5B-Instruct": {
                        "exact_tok_s": {"1024": 75.91, "4096": 69.88, "8192": 65.36, "16384": 55.32, "32768": 46.4},
                        "fused_tok_s": {"1024": 61.86, "4096": 58.55, "8192": 54.4, "16384": 41.84, "32768": 33.82},
                        "kl_8192": 4.53e-06, "top1": 1.0,
                        "verdict": "context-only: the exact attention stays faster with two KV heads",
                    },
                },
                "result": "The fused cache wins from 16K on this machine; below it the exact cache is faster. "
                          "The automatic default starts the fused format at 16,384 tokens for models with four "
                          "or more KV heads and keeps the exact cache below that.",
            },
            "gpu_script": "local_mlx/tests/gpu/neon_m1_b1_k8v4_v2.py",
        },
    },
    {
        "id": "fused_k8v4_v2",
        "label": "Fused K8 · V4 v2 (GQA zero-dequant, boundary FP16)",
        "backends": ["mlx", "torch-mps"],
        "k_bits": 8,
        "v_bits": 4,
        "group": 32,
        "exact": False,
        "defer": True,
        "bytes_per_token": _bytes_fn("affine", 8, "affine", 4, 32),
        "make_cache": _make_cache_fn("fused_k8v4_v2"),
        "attention": _make_attention_fn("fused_k8v4_v2"),
        "evidence": {
            "source": "https://github.com/magnitudedev/magnitude; https://github.com/TheTom/turboquant_plus",
            "basis": "Clean-room cooperative multi-simdgroup zero-spill GQA K8/V4 Metal decode (SIMDS=4..8, SLICES with H*E<=8, compile-time unrolled 4-key batches, threadgroup SRAM merge, fast exp2 + halving-exchange score sums) + 1-launch MSL FP16/BF16 dequant prefill feeding hardware Flash SDPA.",
            "status": "verified_metal_m3",
            "measured_on": "Apple M3 (16 GB, macOS, MLX + PyTorch MPS)",
            "results_file": "local_mlx/tests/gpu/neon_m1_b1_results.json",
            "synthetic_parity": "9/9 shapes pass C1 STRICT on both MLX and Torch MPS",
            "synthetic_speedup_vs_v1": {
                "mps_decode": {"D64_G7_4k": "5.70x", "D64_G7_32k": "3.81x", "D128_G4_4k": "2.29x", "D128_G4_32k": "2.69x"},
                "mps_decode_vs_fp16": {"D64_G7_4k": "2.20x", "D64_G7_32k": "3.27x", "D128_G4_4k": "1.42x", "D128_G4_32k": "4.44x"},
                "mlx_decode": {"D64_G7_4k": "2.65x", "D64_G7_32k": "3.13x", "D128_G4_4k": "1.79x", "D128_G4_32k": "3.11x"},
                "mlx_decode_vs_fp16": {"D64_G7_4k": "0.89x", "D64_G7_32k": "0.79x", "D128_G4_4k": "1.04x", "D128_G4_32k": "1.05x"},
                "prefill_Sq512_Skv4096": {"mps": "12.73-21.57x (0.98-0.99x fp16)", "mlx": "13.60-19.82x (0.93-1.02x fp16)"},
            },
            "model_probe": {
                "model": "SmolLM2-360M-Instruct",
                "mlx_24tok_vs_fp16": {"kl": 0.000097, "top1_agree": 1.0},
                "mps_24tok_vs_fp16": {"kl": 0.000065, "top1_agree": 1.0},
                "mlx_4k_tps": {"prefill": 2678.0, "decode": 49.8, "fp16_prefill": 2799.8, "fp16_decode": 67.2, "kv_mb": 86.33},
                "mlx_8k_tps": {"prefill": 2089.3, "decode": 55.6, "fp16_prefill": 2132.9, "fp16_decode": 53.2, "kv_mb": 167.58},
                "mps_4k_tps": {"prefill": 2415.3, "decode": 69.4, "fp16_prefill": 2609.1, "fp16_decode": 63.6},
                "mps_8k_tps": {"prefill": 1102.2, "decode": 46.5, "fp16_prefill": 1996.5, "fp16_decode": 43.1},
            },
            "gpu_script": "local_mlx/tests/gpu/neon_m1_b1_k8v4_v2.py",
        },
    },
    {
        "id": "fused_k8v8",
        "label": "Fused K8 · V8 (boundary FP16)",
        "backends": ["mlx"],
        "k_bits": 8,
        "v_bits": 8,
        "group": 32,
        "exact": False,
        "defer": True,
        "bytes_per_token": _bytes_fn("affine", 8, "affine", 8, 32),
        "make_cache": _make_cache_fn("fused_k8v8"),
        "attention": _make_attention_fn("fused_k8v8"),
        "evidence": {
            "source": "https://github.com/magnitudedev/magnitude; https://github.com/TheTom/turboquant_plus",
            "basis": "Symmetric 8-bit fused decode: the safest compressed form, half the exact cache bytes, with "
                     "the same in-register dequant and online softmax as the asymmetric kernel.",
            "status": "verified_metal_m3",
            "measured_on": "Apple M3 (16 GB, macOS, MLX 0.32.4)",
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
        "defer": True,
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
        "defer": True,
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
        "defer": True,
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
