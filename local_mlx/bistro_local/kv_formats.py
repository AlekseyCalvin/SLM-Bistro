"""Storage formats shared by the host's estimates and the execution worker."""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from functools import lru_cache
from math import ceil
from pathlib import Path
import os
import re
import shutil
import subprocess
from typing import Callable

MLX = ("mlx", "mlx-vlm")
TORCH = ("torch-cpu", "torch-mps", "torch-cuda")
GGUF = ("llama.cpp", "llama.cpp-metal", "llama.cpp-cpu", "llama.cpp-cuda")
DYNAMIC = (*MLX, *TORCH)
AFFINE_SOURCE = "https://ml-explore.github.io/mlx/build/html/python/_autosummary/mlx.core.quantize.html"
TORCH_SOURCE = "https://github.com/huggingface/transformers/blob/main/src/transformers/cache_utils.py"
TURBO_SOURCE = "https://github.com/TheTom/turboquant_plus/blob/main/docs/papers/asymmetric-kv-compression.md"
GGUF_SOURCE = "https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-common.h"


@dataclass(frozen=True)
class CacheFormat:
    id: str
    label: str
    backends: tuple[str, ...]
    k_bits: int
    v_bits: int
    group: int | None
    exact: bool
    measure: Callable
    make_cache: Callable | None = None
    attention: Callable | None = None
    evidence: tuple = field(default_factory=tuple)
    codec: str = "full"
    server_types: tuple[str, str] | None = None
    donor_size: Callable | None = None
    defer: bool = False   # the cache can stay exact until `start` and convert in one step

    def can_defer(self, backend):
        return self.codec in ("affine", "turbo") or self.defer and backend == "mlx"

    def parts(self, kv_heads, k_dim, v_dim, *, group=None, dtype_bytes=2, v_heads=None):
        """Count the actual packed payload, including group metadata and padding."""
        vh = kv_heads if v_heads is None else v_heads
        if self.donor_size is not None:
            total = self.donor_size(kv_heads, k_dim, v_dim)
            k = self.donor_size(kv_heads, k_dim, 0)
            return k, total - k
        return self.measure(kv_heads, k_dim, self.k_bits, group or self.group, dtype_bytes), self.measure(
            vh, v_dim, self.v_bits, group or self.group, dtype_bytes)

    def bytes_per_token(self, kv_heads, k_dim, v_dim):
        return sum(self.parts(kv_heads, k_dim, v_dim))

    def describe(self, *, group=None, backend=None):
        evidence = filter_evidence(self.evidence, backend) if backend else list(self.evidence)
        return dict(id=self.id, label=self.label, backends=list(self.backends), k_bits=self.k_bits,
                    v_bits=self.v_bits, group=group or self.group, exact=self.exact,
                    evidence=evidence, server_types=self.server_types)


def _device_class(backend):
    b = str(backend or "").lower()
    if not b:
        return None
    if any(tok in b for tok in ("cuda", "vllm", "nvidia", "tesla", "t4", "l4", "a100", "h100", "rtx")):
        return "cuda"
    if any(tok in b for tok in ("mps", "metal", "mlx", "apple", "m1", "m2", "m3", "m4")):
        return "apple"
    if "cpu" in b:
        return "cpu"
    return None


def filter_evidence(evidence, backend):
    """Keep reference-only citations and measurements taken on the target device class."""
    target = _device_class(backend)
    if not target:
        return list(evidence)
    out = []
    for row in evidence:
        measured_on = _device_class(row.get("backend")) if isinstance(row, dict) else None
        if measured_on is None or measured_on == target:
            out.append(row)
    return out


def _evidence(source, **row):
    return (dict(source=source, model=None, date=None, kl=None, ppl_delta=None,
                 decode_tok_s=None, prefill_tok_s=None) | row,)


def _full(heads, dim, bits, group, dtype):
    return heads * dim * dtype


def _affine(heads, dim, bits, group, dtype):
    if bits == 16:
        return _full(heads, dim, bits, group, dtype)
    return heads * ceil(dim / group) * (ceil(group * bits / 8) + 2 * dtype)


def _turbo_value(heads, dim, bits, group, dtype):
    return heads * (ceil(max(8, 1 << (max(1, dim) - 1).bit_length()) * bits / 8) + dtype)


def _turbo(kb):
    return lambda heads, dim, bits, group, dtype: (
        _affine(heads, dim, bits, group, dtype) if bits == kb else _turbo_value(heads, dim, bits, group, dtype)
    )


def _reference_cache(model, layer_index, n_layers, settings):
    # Import a framework only in the process constructing its tensors.
    if settings["backend"] in TORCH:
        from .engine.torch_cache import make_layer
    else:
        from .kv_growth import make_layer
    return make_layer(model, layer_index, n_layers, settings)


FULL = CacheFormat("full", "As computed", DYNAMIC, 16, 16, None, True, _full, _reference_cache)
FORMATS = {FULL.id: FULL}
for backend, prefix, allowed in ((MLX, "mlx-affine", (2, 3, 4, 5, 6, 8)), (TORCH, "torch-affine", (2, 3, 4, 8))):
    for kb, vb in {*((b, b) for b in allowed), *((k, v) for k in (8, 16) for v in (2, 3, 4))}:
        fid = f"{prefix}-k{kb}-v{vb}"
        routes = backend if backend != MLX or kb == vb else ("mlx",)
        FORMATS[fid] = CacheFormat(fid, f"Affine · K{kb} / V{vb}", routes, kb, vb, 64, False, _affine,
                                   _reference_cache, evidence=_evidence(AFFINE_SOURCE if backend == MLX else TORCH_SOURCE),
                                   codec="affine")
for kb in (8, 16):
    for vb in (2, 3, 4):
        fid = f"turbo-k{kb}-v{vb}"
        FORMATS[fid] = CacheFormat(fid, f"TurboQuant · K{kb} / V{vb}", ("mlx", *TORCH), kb, vb, 64, False,
                                   _turbo(kb), _reference_cache, evidence=_evidence(TURBO_SOURCE), codec="turbo")
for codec, widths, backends in (("quanto", (2, 4), TORCH), ("hqq", (2, 3, 4, 8), TORCH)):
    for b in widths:
        fid = f"{codec}-{b}"
        FORMATS[fid] = CacheFormat(fid, f"{'HQQ' if codec == 'hqq' else 'Quanto'} · K{b} / V{b}",
                                   backends, b, b, 64, False, _affine, _reference_cache,
                                   evidence=_evidence(TORCH_SOURCE), codec=codec)

FORMATS["torch-fp8"] = CacheFormat("torch-fp8", "FP8 · K8 / V8", ("torch-cuda",), 8, 8, None, False,
    lambda heads, dim, bits, group, dtype: heads * dim, _reference_cache,
    evidence=_evidence(TORCH_SOURCE), codec="fp8")


def _velox_cache(model, layer_index, n_layers, settings):
    from .engine.mlx_cache import make_velox_layer
    return make_velox_layer(model, layer_index, n_layers, settings)


def _velox_size(heads, dim, bits, group, dtype):
    return heads * (dim * dtype if bits == 16 else 2 + 8 * ceil(dim / (64 // bits)))


for bits in (2, 4, 8):
    fid = f"velox-rvq-k{bits}-v16"
    FORMATS[fid] = CacheFormat(fid, f"VeloxQuant RVQ · K{bits} / V16", ("mlx",), bits, 16, None, False,
                               _velox_size, _velox_cache, codec="velox",
                               evidence=_evidence("https://github.com/rajveer43/VeloxQuant-MLX/issues/27"))

KV800_ID = "lfm3-kv800"
KV800_WINDOWS = (2, 18)
KV800_GROWING = (6, 10, 14, 22)
KV800_BLOCK, KV800_LAG, KV800_WINDOW = 256, 128, 260
AGE_ID = "mlx-age-tiered"
AGE_BLOCK, AGE_RECENT, AGE_MIDDLE = 256, 512, 4096


def kv800_supported(model):
    config = model.get("config") or {}
    names = config.get("layer_types") or ()
    full = tuple(i for i, kind in enumerate(names) if kind == "full_attention")
    return (model.get("family") == "lfm3" and len(names) == 24
            and full == tuple(sorted(KV800_WINDOWS + KV800_GROWING))
            and (model.get("heads"), model.get("kv_heads"), model.get("head_dim")) == (16, 4, 128))


def _kv800_size(heads, dim, bits, group, dtype):
    # One E4M3 scale and bias per key channel per block, or per pair of
    # value heads per token. The supported geometry has exact byte counts.
    return heads * dim * bits // 8 + (heads * dim * 2 // KV800_BLOCK if bits == 2 else heads)


FORMATS[KV800_ID] = CacheFormat(
    # On CUDA it runs through the upstream vLLM plugin on a Compute machine (engine/vllm_remote.py).
    KV800_ID, "LFM3 KV800", ("mlx-vlm", "vllm-cuda"), 2, 1, None, False, _kv800_size, codec="kv800",
    evidence=_evidence("https://huggingface.co/darioooooo0o/LFM3-1.7B-Base-KV800",
                       model="LiquidAI/LFM3-1.7B-Base", basis="800 bytes per aged token across four full-attention layers"),
)


def _activate_mlx_cache(model):
    from .kernels.mlx_kv import patch_mlx_attention
    if not patch_mlx_attention(model):
        raise ValueError("This model does not use the shared MLX attention interface.")


def _age_layer(model, index, count, settings):
    from .engine.mlx_kv_extra import make_age_layer
    return make_age_layer(model, index, count, settings)


FORMATS[AGE_ID] = CacheFormat(
    AGE_ID, "Age-tiered · exact / 4-bit / 2-bit", ("mlx",), 2, 2, 64, False, _affine,
    _age_layer, _activate_mlx_cache, codec="age",
    evidence=_evidence("https://github.com/rajveer43/VeloxQuant-MLX/blob/master/docs-site/docs/algorithms/age-tiered.md"),
)


def _turbo_layer(model, index, count, settings):
    from .engine.mlx_kv_extra import make_turbo_layer
    return make_turbo_layer(model, index, count, settings)


def _codebook_size(heads, dim, bits, group, dtype):
    return heads * (4 * ceil(dim * bits / 32) + 2)


for bits in (2, 3, 4):
    fid = f"mlx-turboquant-{bits}"
    FORMATS[fid] = CacheFormat(fid, f"TurboQuant · K{bits} / V{bits}", MLX, bits, bits, None, False,
                               _codebook_size, _turbo_layer, _activate_mlx_cache, codec="turbo-fused",
                               evidence=_evidence("https://github.com/Blaizzy/mlx-vlm/blob/main/mlx_vlm/turboquant.py"))


# One short-context comparison with 16-bit weights/cache and 256 WikiText-2 tokens.
# Evidence is scoped to this checkpoint and does not set a cross-backend default.
def _michel_evidence(**row):
    return _evidence("https://huggingface.co/finnianx/michel-nano-v2",
                     model="finnianx/michel-nano-v2", date="2026-11-21",
                     backend="torch-cpu", precision="fp16", context_tokens=768,
                     protocol="SOL4 CPU fixture; 24 KL positions, 256 WikiText-2 tokens", **row)


for fid, kl, ppl, prefill, decode in (
    ("torch-affine-k8-v8", .0000798246, .07954, 4146.39, 185.69),
    ("torch-affine-k8-v4", .00341220, -.40017, 4040.33, 153.91),
    ("turbo-k8-v3", .00946498, -.23473, 3733.43, 76.02),
):
    fmt = FORMATS[fid]
    FORMATS[fid] = replace(fmt, evidence=fmt.evidence + _michel_evidence(
        kl=kl, ppl_delta=ppl, prefill_tok_s=prefill, decode_tok_s=decode))

# Name, block elements, bytes. The fork's turbo blocks are admitted only when its binary reports them.
GGML = {
    "f32": (32, 1, 4), "f16": (16, 1, 2), "bf16": (16, 1, 2),
    "q8_0": (8, 32, 34), "q4_0": (4, 32, 18), "q4_1": (4, 32, 20), "iq4_nl": (4, 32, 18),
    "q5_0": (5, 32, 22), "q5_1": (5, 32, 24), "turbo2": (2, 32, 10),
    "turbo3": (3, 32, 14), "turbo4": (4, 64, 34),
}


def _ggml_pair(k, v):
    def half(heads, dim, spec):
        _, width, size = GGML[spec]
        return ceil(heads * dim / width) * size

    # Keep K/V type identity even when both types have the same bit width.
    return CacheFormat(
        f"ggml-{k}-{v}", f"K {k} / V {v}", GGUF, GGML[k][0], GGML[v][0], GGML[v][1],
        k == v == "f32", _full, evidence=_evidence(GGUF_SOURCE), codec="ggml", server_types=(k, v),
        donor_size=lambda heads, dk, dv: half(heads, dk, k) + half(heads, dv, v),
    )


for k in GGML:
    for v in GGML:
        entry = _ggml_pair(k, v)
        FORMATS[entry.id] = entry


def _metal_evidence(**row):
    return _evidence("https://github.com/ggml-org/llama.cpp/tree/master/tools/llama-bench",
                     model="Qwen/Qwen2.5-0.5B-Instruct-GGUF (q8_0 weights)", date="2026-11-22",
                     backend="llama.cpp b12064 Metal, Apple M3", context_tokens=4096,
                     protocol="llama-bench -fa on -ngl 99; llama-perplexity --kl-divergence against the f16 cache, "
                              "WikiText-2", **row)


# Paired runs of one model: KL and perplexity change against the f16 cache, tok/s at 4K (decode 32K beside it).
for (k, v), kl, ppl, prefill, decode, decode_32k, note in (
    (("f16", "f16"), None, 0.0, 2759.2, 83.7, 47.7, None),
    (("q8_0", "q8_0"), .024379, .417463, 1413.5, 75.5, 37.6, None),
    (("q8_0", "q4_0"), .027664, .509324, 153.6, 26.1, None,
     "Different key and value types skip Metal's fused attention; the 32K prefill passed 30 minutes."),
    (("q4_0", "q4_0"), 1.342514, 34.099225, 1813.4, 81.1, 41.7,
     "4-bit keys: the top token matched the f16 cache 52% of the time."),
):
    fid = f"ggml-{k}-{v}"
    fmt = FORMATS[fid]
    FORMATS[fid] = replace(fmt, evidence=_metal_evidence(
        kl=kl, ppl_delta=ppl, prefill_tok_s=prefill, decode_tok_s=decode, decode_tok_s_32k=decode_32k, note=note)
        + fmt.evidence)


def _mps_evidence(**row):
    return _evidence("https://github.com/pytorch/pytorch",
                     model="Qwen/Qwen2.5-0.5B-Instruct (bf16)", date="2026-11-22",
                     backend="torch 2.16 MPS, Apple M3 (fanless MacBook Air)", context_tokens=4096,
                     protocol="24 teacher-forced positions after a WikiText-2 prefill, KL against the exact cache; "
                              "decode is the best of three 16-token windows", **row)


for fid, kl, agree, decode, decode_32k, note in (
    ("torch-affine-k8-v8", .0065, .958, 50.1, 11.6,
     "From 8K tokens decode steps read the codes in place (fused kernel): 32K decode 11.6 tok/s against 6.6 when "
     "the history is expanded each step; the exact cache decoded at 21.7."),
    ("quanto-4", .2314, .542, 43.9, None, "4-bit keys: the top token matched the exact cache 54% of the time."),
):
    fmt = FORMATS[fid]
    FORMATS[fid] = replace(fmt, evidence=_mps_evidence(kl=kl, greedy_agreement=agree, decode_tok_s=decode,
                                                       decode_tok_s_32k=decode_32k, note=note) + fmt.evidence)


def _donors():
    try:
        from .kernels.kv import FORMATS as formats
    except ImportError:
        return ()
    return tuple(CacheFormat(
        id=f["id"], label=f["label"], backends=tuple(f["backends"]), k_bits=f["k_bits"],
        v_bits=f["v_bits"], group=f["group"], exact=f["exact"], measure=_full,
        make_cache=f["make_cache"], attention=f.get("attention"), evidence=(f["evidence"],) if isinstance(f.get("evidence"), dict) else tuple(f.get("evidence") or ()),
        codec="extension", donor_size=f["bytes_per_token"], defer=bool(f.get("defer")),
    ) for f in formats)


def _package(name):
    from importlib.metadata import PackageNotFoundError, version
    try:
        return bool(version(name))
    except PackageNotFoundError:
        return False


def llama_candidates():
    """Discover binaries without importing torch into the host."""
    from . import paths

    root = paths.SETTINGS_DIR / "llamacpp"
    pin = paths.settings().get("llamacpp_bin")
    pinned = Path(pin).expanduser() if pin else None
    if pinned and pinned.is_dir():
        pinned /= "llama-server"
    candidates = [(pinned, "pinned in PREFS")] if pinned else []
    candidates += [(p, "app install") for p in root.glob("b*/**/llama-server")]
    candidates += [(Path(s), "Homebrew" if s.startswith("/opt/homebrew") else "PATH") for s in
                   dict.fromkeys(("/opt/homebrew/bin/llama-server", "/usr/local/bin/llama-server",
                                  shutil.which("llama-server"))) if s]
    return list(dict.fromkeys((str(p), where) for p, where in candidates if p.is_file() and os.access(p, os.X_OK)))


@lru_cache(maxsize=12)
def _llama_caps(binary, stamp):
    def output(flag):
        try:
            result = subprocess.run([binary, flag], capture_output=True, text=True, timeout=30)   # a first launch may wait on the signature check
            return result.stdout + result.stderr
        except (OSError, subprocess.TimeoutExpired):
            return ""

    version, help_text = output("--version"), output("--help")
    build = re.search(r"build (\d+)|version:\s*(\d+)\s*\(", version)
    choices = {}
    for side in ("k", "v"):
        lines = re.search(r"--cache-type-" + side + r"\b([^\n]*(?:\n[ \t]+(?!--?\w)[^\n]*)*)", help_text)
        choices[side] = tuple(k for k in GGML if lines and re.search(r"\b" + k + r"\b", lines[0]))
    return dict(build=int(next(g for g in build.groups() if g)) if build else 0, help=help_text,
                keys=choices["k"], values=choices["v"])


def llama_build():
    rows = []
    for binary, where in llama_candidates():
        try:
            caps = _llama_caps(binary, Path(binary).stat().st_mtime_ns)
        except OSError:
            continue
        if caps["help"]:
            rows.append(dict(caps, server=binary, source=where))
    return max(rows, key=lambda r: (r["source"].startswith("pinned"), r["build"]), default={})


def turbo_llama_build():
    """Optional pack binary. The normal upstream path remains the default."""
    from . import paths
    selected = paths.settings().get("llamacpp_turboquant_bin")
    if not selected:
        return {}
    binary = Path(selected).expanduser()
    if binary.is_dir():
        binary /= "llama-server"
    try:
        caps = _llama_caps(str(binary), binary.stat().st_mtime_ns)
    except OSError:
        return {}
    return dict(caps, server=str(binary), source="TurboQuant pack") if caps["help"] else {}


def formats(backend, *, binary=None, model=None):
    candidates = [*FORMATS.values(), *_donors()]
    builds = ([binary] if binary is not None else [llama_build(), turbo_llama_build()]) if backend in GGUF else []
    return sorted((fmt for fmt in candidates if backend in fmt.backends
                   and (fmt.codec != "kv800" or model is not None and kv800_supported(model))
                   and (fmt.codec != "quanto" or _package("optimum-quanto"))
                   and (fmt.codec != "hqq" or _package("hqq"))
                   and (fmt.codec != "velox" or _velox_present())
                   and (fmt.codec != "ggml" or any(b and fmt.server_types[0] in b["keys"]
                        and fmt.server_types[1] in b["values"] for b in builds))), key=lambda f: (not f.exact, f.id))


def get(format_id):
    return FORMATS.get(format_id) or next((f for f in _donors() if f.id == format_id), None)


def _velox_present():
    from importlib.util import find_spec
    return find_spec("veloxquant_mlx") is not None


def resolve(backend, kv):
    """Resolve explicit IDs, old launch settings and backend-specific auto choices."""
    requested = getattr(kv, "format", "") or ""
    if backend in GGUF:
        if not requested or requested == "auto":
            k = getattr(kv, "device_format_k", "") or kv.device_format
            v = getattr(kv, "device_format_v", "") or kv.device_format
            requested = f"ggml-{k}-{v}"
        choices = {f.id: f for f in formats(backend)}
        default = FORMATS["ggml-f16-f16"]
        return choices.get(requested, default) if choices else FORMATS.get(requested, default)
    prefix = "mlx-affine" if backend in MLX else "torch-affine"
    if requested == "auto":
        # 8-bit is the comparison reference pending paired device measurements.
        requested = f"{prefix}-k8-v8"
    elif requested == "full":
        return FULL
    elif not requested:
        if kv.bits:
            requested = f"{prefix}-k{kv.bits}-v{kv.bits}"
        else:
            return FULL
    selected = get(requested)
    if selected and backend in selected.backends and (selected.codec != "quanto" or _package("optimum-quanto"))             and (selected.codec != "hqq" or _package("hqq")) and (selected.codec != "velox" or _velox_present()):
        return selected
    return FULL


def boundary_count(kv):
    if kv.boundary_layers is not None:
        return kv.boundary_layers
    return 2 if kv.format else 0
