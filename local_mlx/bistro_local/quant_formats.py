"""The weight formats this machine and runtime can actually run.

Everything here is decided from the installed libraries and the checkpoint's own tensor shapes, not from a fixed
menu: MLX's affine widths and groups, its floating modes, mlx-lm's mixed and calibrated quantizers, the torch
backends (`optimum-quanto`, `bitsandbytes`, `torchao`, `hqq`) and the GGUF types the installed `llama-quantize`
understands. A format the installed build does not provide is not offered.

The rows use the deck's shape (`value`, `label`, `group`, `note`, `size_bytes`, `quality`, `speed`, `source`, plus
`on_load` and `stored`). `group` is the deck's family name, not a quantization group: the separate `group_size`
field carries that.
"""
from __future__ import annotations

import importlib.metadata
import importlib.util
import platform
import re
import shutil
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

from . import headroom, paths
from .engine.precision import MLX_DYNAMIC, MLX_FLOAT, MLX_MIXED, MPS_QUANTS, TORCH_QUANTS

def _spec(name: str):
    try:
        return importlib.util.find_spec(name)
    except (ImportError, ValueError):
        return None


def _version(name: str) -> tuple[int, ...]:
    try:
        text = importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return ()
    return tuple(int(n) for n in re.findall(r"\d+", text)[:3])


def _at_least(version: tuple[int, ...], floor: tuple[int, ...]) -> bool:
    return version >= floor if version else False


@lru_cache(maxsize=1)
def capabilities() -> dict:
    mlx = _version("mlx")
    mlx_lm = _version("mlx-lm")
    quant_dir = _spec("mlx_lm").submodule_search_locations if _spec("mlx_lm") else None
    modules = {}
    if quant_dir:
        root = Path(next(iter(quant_dir))) / "quant"
        modules = {name: (root / f"{name}.py").is_file() for name in ("gptq", "awq", "dwq")}
    bnb = _spec("bitsandbytes") is not None
    bnb_backends = set()
    if bnb:
        spec = _spec("bitsandbytes")
        root = Path(next(iter(spec.submodule_search_locations)))
        # bitsandbytes >= 0.48 keeps one package per device under backends/ (cpu, cuda, mps, default, ...);
        # earlier multi-backend builds used one module per device; older builds are CUDA only.
        folder = root / "backends"
        bnb_backends = ({p.name for p in folder.iterdir() if p.is_dir() and not p.name.startswith("_")}
                        | {p.stem for p in folder.glob("*.py") if p.stem not in ("__init__", "utils")}) if folder.is_dir() else {"cuda"}
    return {
        "mlx": mlx,
        "mlx_lm": mlx_lm,
        # mlx 0.32's table; the 1-bit and 7-bit widths are left out of the deck on purpose.
        "mlx_affine_bits": tuple(b for b in (2, 3, 4, 5, 6, 8) if _at_least(mlx, (0, 21))),
        "mlx_affine_groups": tuple(g for g in (32, 64, 128) if _at_least(mlx, (0, 21))),
        "mlx_float": tuple(k for k, since in (("mxfp4", (0, 25)), ("mxfp8", (0, 25)), ("nvfp4", (0, 28)))
                           if _at_least(mlx, since)),
        "mlx_mixed": bool(_at_least(mlx_lm, (0, 20))),
        "mlx_quant_modules": modules,
        "torch": _version("torch"),
        "quanto": _spec("optimum.quanto") is not None,
        "hqq": _spec("hqq") is not None,
        "torchao": _spec("torchao") is not None,
        # torchao >= 0.18 runs int4 weight-only through the separate mslk kernels, which have no macOS build yet.
        "torchao_int4": _spec("torchao") is not None and _spec("mslk") is not None,
        "bnb": bnb,
        "bnb_backends": tuple(sorted(bnb_backends)),
        "bnb_version": _version("bitsandbytes"),
        "mps": platform.system() == "Darwin" and platform.machine() == "arm64",
        "arm": platform.machine().lower() in ("arm64", "aarch64"),
    }


# bpw for llama.cpp weight types; block metadata included. Source: llama.cpp's quantization tables.
GGUF_BPW = {
    "F32": 32.0, "F16": 16.0, "BF16": 16.0,
    "Q2_K": 2.6, "Q3_K_S": 3.4, "Q3_K_M": 3.9, "Q3_K_L": 4.3,
    "Q4_0": 4.55, "Q4_1": 5.0, "Q4_K_S": 4.6, "Q4_K_M": 4.85,
    "Q5_0": 5.55, "Q5_1": 6.0, "Q5_K_S": 5.5, "Q5_K_M": 5.7,
    "Q6_K": 6.6, "Q8_0": 8.5, "IQ4_NL": 4.5, "IQ4_XS": 4.25,
    "TQ1_0": 1.7, "TQ2_0": 2.1,
}
GGUF_CONVERTIBLE = ("F16", "BF16", "Q8_0", "Q6_K", "Q5_K_M", "Q5_K_S", "Q5_0", "Q5_1", "Q4_K_M", "Q4_K_S",
                    "Q4_0", "Q4_1", "IQ4_XS", "IQ4_NL", "Q3_K_L", "Q3_K_M", "Q3_K_S", "Q2_K")


@dataclass(frozen=True)
class Format:
    value: str
    label: str
    family: str
    bits: float
    group_size: int | None = None
    mode: str = "affine"
    on_load: bool = True
    stored: bool = True
    note: str = ""
    source: str = ""
    measured: str = ""
    size_hint: int | None = None
    extra: dict = field(default_factory=dict)

    def row(self, size_bytes=None) -> dict:
        row = dict(value=self.value, label=self.label, group=self.family, note=self.note,
                   size_bytes=size_bytes if size_bytes is not None else self.size_hint,
                   quality="", speed="", source=self.source, on_load=self.on_load, stored=self.stored,
                   bits=self.bits, group_size=self.group_size, mode=self.mode,
                   note_id=note_key(self.value, self.family), **self.extra)
        if self.measured:
            row["speed"] = f"{self.measured} · Qwen3-0.6B"
            row["source"] = "Bistro BENCHMARKS.md, Qwen3-0.6B weight formats on M3"
        from .quant_measured import for_format
        row.update(for_format(self.value))
        return row


def _note(text: str) -> str:
    return " ".join(text.split())


def note_key(value: str, family: str) -> str:
    """The hover note this format shares; `notes/bistro.md` carries one section per family."""
    if value.startswith("mlx gptq"):
        return "bistro.quant-gptq"
    if value.startswith("mlx awq"):
        return "bistro.quant-awq"
    if value.startswith("mlx dwq"):
        return "bistro.quant-dwq"
    if value.startswith("mlx turbo"):
        return "bistro.quant-turbo"
    if value.startswith("mlx mxfp"):
        return "bistro.quant-mxfp"
    if value.startswith("mlx nvfp4"):
        return "bistro.quant-nvfp4"
    if value.startswith("mlx mixed"):
        return "bistro.quant-mixed"
    if value.startswith("mlx dyn"):
        return "bistro.quant-dynamic"
    if value.startswith("mlx q"):
        return "bistro.quant-affine"
    if value.startswith("mps_int4"):
        return "bistro.quant-mps-int4"
    if value.startswith("quanto"):
        return "bistro.quant-quanto"
    if value.startswith("bnb_") or value.startswith("bitsandbytes"):
        return "bistro.quant-bitsandbytes"
    if value.startswith("hqq"):
        return "bistro.quant-hqq"
    if value.startswith("torchao"):
        return "bistro.quant-torchao"
    if family == "GGUF":
        return "bistro.quant-gguf"
    if value in ("dynamic_int8", "dynamic_fp16", "dynamic_int4", "int4_weight_only", "int8_weight_only"):
        return "bistro.quant-torch-native"
    return "bistro.on-load-quantization"


def mlx_formats(model, backend) -> list[Format]:
    c = capabilities()
    if not str(backend).startswith("mlx"):
        return []
    reference = {"mlx q4": "168.8 tok/s", "mlx q6": "124.3 tok/s", "mlx q8": "101.0 tok/s",
                 "mlx mxfp4": "181.6 tok/s"}
    out = []
    for bits in c["mlx_affine_bits"]:
        for group in c["mlx_affine_groups"]:
            value = f"mlx q{bits}" + (f"-g{group}" if group != 64 else "")
            out.append(Format(
                value, f"MLX {bits}-bit affine · group {group}", "MLX affine", bits + 32 / group, group, "affine",
                note=_note(f"{bits} bits per weight in groups of {group}. Each group stores one scale and one bias, "
                           f"which is why the real cost is {bits + 32 / group:.2f} bits per weight at group {group}. "
                           "Smaller groups follow outliers more closely and cost a few tenths of a bit more."),
                source="MLX mx.quantize; mlx-lm affine linear",
                measured=reference.get(value, "")))
    for name in c["mlx_float"]:
        bits, group = MLX_FLOAT[name]
        out.append(Format(
            f"mlx {name}", {"mxfp4": "MXFP4", "mxfp8": "MXFP8", "nvfp4": "NVFP4"}[name],
            "MLX floating formats", float(bits) + 8 / group, group, name,
            note=_note({"mxfp4": "4-bit microscaling float: one shared 8-bit exponent per group of 32 values and 4-bit "
                                  "mantissas. It keeps a wider exponent range than affine int4, so it suits weights with "
                                  "rare large values, and MLX has a fused Metal kernel for it.",
                        "mxfp8": "8-bit microscaling float, 32-value groups with an 8-bit shared exponent. Near-lossless "
                                 "for most checkpoints and larger than 4-bit formats.",
                        "nvfp4": "4-bit float in groups of 16 with an FP8 block scale and a per-tensor global scale. "
                                 "Finer blocks than MXFP4, so it follows outliers more closely at the same width."}[name]),
            source="MLX mx.quantize (mxfp4 / mxfp8 / nvfp4)"))
    modules = model.get("components", {}).get("modules", [])
    if c["mlx_mixed"] and (any("down_proj" in m["name"] for m in modules)
                           or any(p.get("key") == "mlp" for p in model.get("parts", []))):
        for name in MLX_MIXED:
            out.append(Format(
                f"mlx {name}", "MLX mixed " + name[6:].replace("_", " / ") + "-bit", "MLX mixed", 4.75, 64,
                note=_note("mlx-lm's Q4_K_M-style recipe: the first and last layers and the sensitive value and down "
                           "projections keep more bits, the rest use fewer. It spends the bit budget where a change "
                           "moves the output most, and costs a little more than a uniform format."),
                source="mlx-lm mixed_quant_predicate_builder"))
    for key, bits in MLX_DYNAMIC.items():
        out.append(Format(
            f"mlx {key}", f"MLX {bits}-bit dynamic", "Dynamic", bits + 16 / 64, 64,
            note=_note(f"Starts from a float model and measures each block's effect on next-token probabilities on "
                       f"calibration text, then raises the blocks that matter most to {bits + 2} bits within a "
                       f"{bits + 0.75:.2f}-bit average. Each load repeats the measurement, so it takes minutes."),
            source="Bistro KL calibration, dyn_quant.py; mlx-lm dynamic_quant"))
    modules = c["mlx_quant_modules"]
    native = str(backend) == "mlx"   # the multimodal worker has its own quantizer; these run only on mlx-lm
    if modules.get("gptq") and native:
        for bits in (2, 4, 8):   # mlx-lm's GPTQ kernel rounds at these widths
            for group in (32, 64, 128) if bits == 4 else (64,):
                value = f"mlx gptq{bits}" + (f"-g{group}" if group != 64 else "")
                out.append(Format(
                    value, f"GPTQ {bits}-bit · group {group}", "Dynamic", bits + 32 / group, group, "gptq",
                    note=_note(f"GPTQ computes each layer's Hessian on calibration text and rounds the weights while "
                               f"compensating the error in the columns not yet quantized, then stores {bits}-bit "
                               "affine weights. It costs one calibration pass (minutes on a small model) and saves "
                               "as a normal MLX quantized checkpoint."),
                    source="mlx-lm quant/gptq.py (Frantar et al. 2022)"))
    if modules.get("awq") and native and _awq_supports(model):
        for bits in (3, 4):
            out.append(Format(
                f"mlx awq{bits}", f"AWQ {bits}-bit · group 64", "Dynamic", bits + 32 / 64, 64, "awq",
                note=_note(f"AWQ searches a per-channel input scale on calibration text so the salient channels keep "
                           f"their range, then stores {bits}-bit affine weights. It changes the preceding normalisation "
                           "weights, so the result is a complete checkpoint rather than a drop-in swap."),
                source="mlx-lm quant/awq.py (Lin et al. 2023)"))
    if modules.get("dwq") and native:
        out.append(Format(
            "mlx dwq4", "DWQ 4-bit · distilled scales", "Dynamic", 4.5, 64, "dwq",
            note=_note("Distilled Weight Quantization keeps the quantized model and tunes its scales and biases "
                       "against the float model's next-token distribution. It needs both models in memory and a few "
                       "calibration steps, and usually recovers part of the gap between 4-bit and 8-bit."),
            source="mlx-lm quant/dwq.py; Lee et al. 2025"))
    for bits in ((2, 3, 4) if native else ()):
        out.append(Format(
            f"mlx turbo{bits}", f"TurboQuant {bits}-bit · rotated codebook", "Dynamic", bits + 16 / 64, 64, "turbo",
            on_load=True, stored=True,
            note=_note(f"Rotates every row with a fixed Hadamard transform, then codes it against the Lloyd–Max "
                       f"codebook at {bits} bits and stores the row norm. Rotation spreads outliers over all "
                       "coordinates, which is what makes the same tiny codebook work across layers. The copy on disk "
                       "is much smaller; it is rebuilt into float weights when loaded, so decode speed matches the "
                       "float model and the saving is in storage."),
            source="TurboQuant (Zandieh et al. 2025); Bistro kv_codebook / mlx_cache codec"))
    return out


def _awq_supports(model) -> bool:
    # mlx-lm 0.32's registry; a future build that adds types is picked up by this list only when updated.
    supported = {"llama", "mistral", "ministral3", "mistral3", "llava", "qwen2", "qwen3", "gemma3_text", "gemma3",
                 "deepseek_v2"}
    config = model.get("config") or {}
    kind = str(model.get("model_type") or config.get("model_type") or model.get("family") or "")
    return kind in supported


def _torch_extra(c: dict, backend: str) -> list[tuple[str, str, float, str, str]]:
    """(value, label, bpw, why, source) for the torch quantizers actually installed on this backend."""
    out = []
    family = backend.split("-")[-1]
    if c["quanto"] and family in ("mps", "cuda"):
        out += [("quanto_int8", "Quanto INT8", 8.2, "Portable int8 linear; dequantizes on backends without a native kernel.",
                 "optimum-quanto")]
    if c["quanto"] and family == "cuda":
        # quanto's 4-bit MPS extension does not build against this torch (it is compiled as C++17 and rejects
        # <bit>); the int8 path uses no extension, so MPS is offered int8 only.
        out += [("quanto_int4", "Quanto INT4", 4.5, "Portable int4 linear; 4-bit codes with per-channel scales.",
                 "optimum-quanto")]
    if c["bnb"] and family in c["bnb_backends"]:
        # These names reach the torch loader's own BitsAndBytesConfig branch unchanged.
        out += [("bitsandbytes_nf4", "NF4 · double quant", 4.5,
                 "4-bit NormalFloat with quantized absmax; the QLoRA default.", "bitsandbytes")]
        if family != "mps":   # LLM.int8 keeps state on the CPU when moved, and ran 11 tok/s on MPS (2026-11-30)
            out += [("bitsandbytes_int8", "LLM.int8()", 8.5,
                     "8-bit weights with outlier columns kept in float.", "bitsandbytes")]
    if c["torchao_int4"] and family in ("cpu", "cuda"):
        out += [("torchao_int4", "torchao INT4", 4.5, "torchao's int4 weight-only linear (group 128).", "torchao")]
    # On MPS torchao's INT8 linear overflows in float16 (end-of-text at once, NaN logits; SmolLM2-135M and -360M),
    # so the loader quantizes it after the move in bfloat16, where it matched the float model (dual.py).
    if c["torchao"] and family in ("cpu", "cuda", "mps"):
        out += [("torchao_int8", "torchao INT8", 8.2, "torchao's int8 weight-only linear.", "torchao")]
    # HQQ runs on MPS through plain torch ops: SmolLM2-135M int8 matched fp16 greedy for 48/48 tokens, int4
    # for 20/48 (a near-tie), measured 2026-11-30.
    if c["hqq"] and family in ("cpu", "cuda", "mps"):
        out += [("hqq_int4", "HQQ INT4", 4.5, "Half-Quadratic Quantization: no calibration data, per-group scales.",
                 "hqq"),
                ("hqq_int8", "HQQ INT8", 8.2, "HQQ 8-bit weights for a near-lossless small copy.", "hqq")]
    return out


def torch_formats(model, backend) -> list[Format]:
    c = capabilities()
    if not str(backend).startswith("torch"):
        return []
    out = []
    if backend == "torch-cpu":
        for key, label in TORCH_QUANTS.items():
            if key == "dynamic_int4" and not (c["arm"] and platform.system() == "Darwin"):
                continue
            if key.startswith("quanto") and not c["quanto"]:
                continue
            bits = 16 if "fp16" in key else 4 if "int4" in key else 8
            family = "Dynamic" if key.startswith("dynamic") else "Weight-only"
            out.append(Format(key, label, family, bits, note=_note(
                "PyTorch's own CPU path: dynamic schemes quantize activations per call and weights in blocks; "
                "weight-only schemes keep bf16 activations and packed int weights."),
                source="PyTorch CPU kernels; bistro cpu_kernels"))
    elif backend == "torch-mps":
        for key, group in MPS_QUANTS.items():
            out.append(Format(key, f"4-bit weights · group {group}", "Weight-only", 4 + 64 / group, group,
                              stored=False,
                              note=_note("4-bit weights in groups along the input dimension, decoded by Bistro's Metal "
                                         "GEMV. The only format with a native MPS kernel here, made at each load."),
                              source="kernels/mps_int4.py; triton-msl int4 GEMV"))
    if backend == "torch-cuda":
        out.append(Format("fp8", "FP8 · per-channel (Ada+)", "Float", 8.0, stored=False,
                          note=_note("Per-channel FP8 weights with dynamic per-token activations on CUTLASS SM89+ "
                                     "(L4, H100). Halves weight bandwidth with near-BF16 quality."),
                          source="vLLM CUTLASS SM89 FP8 GEMM"))
    for value, label, bpw, why, source in _torch_extra(c, backend):
        out.append(Format(value, label, "Weight-only", bpw, 64, stored=not value.startswith(("torchao", "hqq")),
                          note=_note(why), source=source))
    return out


def gguf_formats(model, backend) -> list[Format]:
    from . import kv_formats
    if backend not in kv_formats.GGUF:
        return []
    out = []
    seen = set()
    for f in model.get("files", []):
        if not f["name"].endswith(".gguf"):
            continue
        value = Path(f["name"]).stem.split("-")[-1].upper()
        if value in seen:
            continue
        seen.add(value)
        out.append(Format(value, value, "GGUF", GGUF_BPW.get(value, 0), on_load=False, stored=True,
                          note=_note("A GGUF file already in the repository: loaded as it is, with the type its "
                                     "file declares."), source="Repository file", size_hint=f.get("bytes")))
    if _llama_quantize():
        for value in GGUF_CONVERTIBLE:
            if value in seen or value not in GGUF_BPW:
                continue
            out.append(Format(value, value, "GGUF", GGUF_BPW[value], on_load=True, stored=True,
                              note=_note(f"Converted from the safetensors checkpoint with llama.cpp's converter, then "
                                         f"quantized to {value} with llama-quantize. The result is a GGUF file on "
                                         "disk and later loads open it directly."),
                              source="llama.cpp convert_hf_to_gguf.py + llama-quantize"))
    return out


@lru_cache(maxsize=1)
def _llama_quantize() -> str:
    """The installed llama-quantize, found on disk; importing llama_local here would load torch into the page."""
    root = paths.SETTINGS_DIR / "llamacpp"
    found = sorted(root.glob("b*/**/llama-quantize"), key=lambda p: -len(p.parts))
    for candidate in (*found, Path("/opt/homebrew/bin/llama-quantize"), Path("/usr/local/bin/llama-quantize")):
        if candidate.is_file():
            return str(candidate)
    return shutil.which("llama-quantize") or ""


def _total_ram() -> int | None:
    try:
        return headroom.host()["total"]
    except Exception:
        return None


def calibrated_allowed(model, backend, kind: str) -> bool:
    """Calibrated quantizers keep a working copy (DWQ keeps a teacher too); gate by the machine's RAM, not by the
    moment's free memory, since the deck's fit bar already reports the current load budget."""
    if not str(backend).startswith("mlx"):
        return False
    params = int(model.get("params") or 0)
    total = _total_ram()
    if not params or not total:
        return False
    weights = params * 2   # bf16/fp16 resident
    if kind == "dwq":
        return weights * 2 <= total * 0.8
    if kind in ("gptq", "awq"):
        return weights * 1.3 <= total * 0.75
    return weights <= total * 0.8   # turbo: decoded float weights, no second model


def choices(model, backend, project=None) -> list[dict]:
    """Every format this checkpoint can take on this runtime and machine, with its real size when `project` is given."""
    rows = [Format("keep", "Keep as stored", "Stored", 0, on_load=False, stored=True).row(
        size_bytes=sum(p["bytes"] for p in model.get("parts", [])) or None)]
    if model.get("quantized"):
        return rows
    rows += [Format(key, label, "Float", bits, on_load=False, stored=False,
                    note=_note("The checkpoint's tensors cast to this float dtype; no quantization."),
                    source="safetensors dtype").row(size_bytes=round(int(model.get("params") or 0) * bits / 8) or None)
             for key, label, bits in (("bf16", "BFloat16", 16), ("fp16", "Float16", 16), ("fp32", "Float32", 32))]
    formats = mlx_formats(model, backend) + torch_formats(model, backend) + gguf_formats(model, backend)
    for fmt in formats:
        if fmt.mode in ("gptq", "awq", "dwq", "turbo") and not calibrated_allowed(model, backend, fmt.mode):
            continue
        size = None
        if project is not None:
            try:
                size = project(model, fmt.value, backend).get("bytes")
            except (ValueError, KeyError, TypeError):
                size = None
        if size is None and fmt.bits and fmt.size_hint is None:
            size = round(int(model.get("params") or 0) * fmt.bits / 8) or None
        rows.append(fmt.row(size_bytes=size))
    if model.get("parts") and (backend == "torch-cpu" or str(backend).startswith("mlx")):
        rows.append(Format("custom", "Custom per part…", "Custom", 0, note=_note(
            "Choose a format per part of the model: attention, MLP, experts, embeddings, the head and vision/audio "
            "towers can each use a different width."), source="Bistro precision plan").row(size_bytes=None))
    return rows
