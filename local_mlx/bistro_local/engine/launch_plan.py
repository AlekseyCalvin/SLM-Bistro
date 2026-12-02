"""Pre-load projections derived from checkpoint headers and backend cache rules."""

from collections import defaultdict
from functools import lru_cache
from math import ceil
from pathlib import Path
import re
import time

from .. import headroom, kv_formats, paths, registration
from .execution import KVSettings
from .kv_geometry import layout
from .precision import MPS_QUANTS, TORCH_QUANTS, canonical, mlx_format, mlx_part, normalize_precision, plan_value


GIB = 1 << 30
MIB = 1 << 20
_FLOAT = {"fp16": 2, "bf16": 2, "fp32": 4}


_FP8_GPU_TOKENS = ("l4", "g4", "h100", "h200", "b200", "rtx pro 6000", "rtx 40", "rtx 50", "ada", "hopper", "blackwell")


def _is_fp8_gpu(gpu_name: str) -> bool:
    low = str(gpu_name or "").lower()
    if "t4" in low or "a100" in low or "v100" in low:
        return False
    return any(tok in low for tok in _FP8_GPU_TOKENS)


def _compute_bytes(model, precision, backend):
    if precision in _FLOAT:
        return _FLOAT[precision]
    if (backend in kv_formats.GGUF or not str(backend).startswith("torch")
            or model.get("dtype_stored") in ("BF16", "F16", "bfloat16", "float16")
            or (backend == "torch-cuda" and (model.get("quantized") or model.get("dtype_stored") != "F32"))):
        return 2
    return 4


def cache_projection(model, backend, precision, context, kv, source_tokens=0):
    geometry = layout(model, backend, _compute_bytes(model, precision, backend), kv, source_tokens)
    row = geometry.sizes(context)
    growth = row["growth_k"] + row["growth_v"]
    active = geometry.start is not None and context >= geometry.start
    basis = "Checkpoint architecture and cache format"
    if not geometry.known:
        basis = "Checkpoint does not declare all cache dimensions"
    if geometry.fixed is None:
        basis += " · recurrent state could not be sized from the metadata"
    return dict(row, peak_bytes=geometry.peak(context), bytes_per_token=sum(
                    sum(layer.packed if active else layer.full) for layer in geometry.layers),
                growth_bytes_per_token=growth, fixed_bytes=geometry.fixed, recurrent_known=geometry.fixed is not None,
                context=context, sliding_window=geometry.declared_window or None,
                requested_window=geometry.requested_window or None,
                packed_bits=geometry.selected.v_bits if active and not geometry.selected.exact else 0,
                quantize_at=geometry.start, architecture=geometry.architecture, layers=geometry.counts, basis=basis)


def _module_bytes(module, group, value, layer_count, dtype):
    n = module["params"]
    stored = module["bytes"]
    inside, outside = module["in"], module["out"]
    if value == "keep" or not n:
        return stored
    if value in _FLOAT:
        return n * _FLOAT[value] if module.get("weight_dtype") in ("BF16", "F16", "F32", "F64") else stored
    if not (inside and outside) or module.get("kind") in ("conv", "norm"):
        return stored
    matrix = inside * outside * module.get("replicas", 1)
    extras = max(0, stored - matrix * dtype)
    fmt = mlx_part(value) if value.startswith("mlx ") else None
    if value.startswith("mlx mixed_"):
        low, high = map(int, value.removeprefix("mlx mixed_").split("_"))
        i = module.get("layer") or 0
        edge = i < layer_count // 8 or i >= 7 * layer_count // 8 or (i - layer_count // 8) % 3 == 2
        sensitive = group == "lm_head" or edge and any(mark in module["name"] for mark in ("v_proj", "v_a_proj", "v_b_proj", "down_proj"))
        fmt = mlx_format(f"q{high if sensitive else low}")
    if value.startswith("mlx dyn") and inside % 64 == 0 and group != "vision_audio" and not module.get("replicas"):
        from ..dyn_quant import parse

        schedule = parse(value.removeprefix("mlx "))
        if schedule:
            return round(matrix * schedule[2] / 8) + extras
    if value.startswith("mlx turbo") and group != "vision_audio" and not module.get("replicas"):
        bits = int(value.removeprefix("mlx turbo"))
        width = 1 << (max(1, inside) - 1).bit_length()      # the Hadamard transform pads each row
        return (ceil(width * bits / 8) + 2) * outside + extras
    if value.startswith(("mlx gptq", "mlx awq", "mlx dwq")) and group != "vision_audio" \
            and not module.get("replicas"):
        name = value.removeprefix("mlx ")
        bits = int(re.search(r"\d", name)[0])
        g = int((re.search(r"-g(\d+)", name) or [None, 64])[1])
        if inside % g:
            return stored
        # GPTQ leaves embeddings and the head at its 6-bit fallback; AWQ/DWQ keep their own widths.
        width = 6 if name.startswith("gptq") and group in ("embeddings", "per_layer_embeddings", "lm_head") else bits
        return round(matrix * (width + 32 / g) / 8) + extras
    if value in ("bnb_nf4", "bnb_fp4") and not module.get("replicas"):
        return ceil(matrix * 0.55) + extras
    if value in ("bnb_int8", "torchao_int8", "hqq_int8") and not module.get("replicas"):
        return matrix + outside * 4 + extras
    if value == "fp8" and group not in ("embeddings", "per_layer_embeddings", "lm_head", "vision_audio") and not module.get("replicas"):
        return matrix + outside * 4 + extras
    if value in ("torchao_int4", "hqq_int4") and not module.get("replicas"):
        return ceil(matrix / 2) + ceil(matrix / 128) * 4 + extras
    if fmt and inside % fmt["group_size"] == 0:
        scales = 2 * dtype if fmt["mode"] == "affine" else 1
        return ceil(matrix * fmt["bits"] / 8) + (matrix // fmt["group_size"]) * scales + extras
    if value == "int8 rows" and group in ("embeddings", "per_layer_embeddings"):
        return matrix + outside * 2 + extras
    if value in MPS_QUANTS and group not in ("embeddings", "per_layer_embeddings", "lm_head") \
            and not module.get("replicas") and module.get("kind") not in ("conv", "norm"):
        g = MPS_QUANTS[value]
        g = next((x for x in (g, 128, 64, 32) if inside % x == 0), None)
        return ceil(matrix / 2) + (matrix // g) * 8 + extras if g else stored   # codes, fp32 scale + zero per group
    if value in TORCH_QUANTS and group not in ("embeddings", "per_layer_embeddings") and not module.get("replicas"):
        if value == "int4_weight_only" and group == "lm_head":
            return stored
        if "int4" in value:
            return ceil(matrix / 2) + ceil(matrix / 64) * 4 + extras
        if "int8" in value:
            return matrix + outside * 4 + extras
        return 2 * matrix + extras
    return stored


def weight_projection(model, precision, backend):
    parts, blocks, experts = defaultdict(int), defaultdict(int), defaultdict(int)
    modules = model.get("components", {}).get("modules", [])
    plan = plan_value(precision)
    for m in modules:
        group = registration._group(m["name"])
        choice = plan.get(group, "keep") if plan is not None else precision
        if backend.startswith("mlx") and plan is not None and mlx_part(choice):
            choice = "mlx q" + choice[3:] if choice.startswith("int") else choice
        if backend.startswith("torch") and plan is not None:
            choice = {"int4": "int4_weight_only", "int8": "int8_weight_only"}.get(choice, choice)
        dtype = {"F64": 8, "F32": 4, "F16": 2, "BF16": 2}.get(m.get("weight_dtype"), 2)
        size = _module_bytes(m, group, choice, model.get("layers") or 0, dtype)
        parts[group] += size
        if m["layer"] is not None and group != "vision_audio":
            blocks[m["layer"]] += size
            if group == "experts":
                experts[m["layer"]] += size
    return dict(bytes=sum(parts.values()) or None, parts=dict(parts), blocks=dict(blocks), experts=dict(experts),
                basis="Stored tensor bytes" if precision == "keep" else "Tensor dimensions and format layout estimate")


@lru_cache(maxsize=24)
def _facts(repo, revision, epoch):
    from .host import _model_info

    return _model_info(repo, revision, detail=True)


@lru_cache(maxsize=32)
def _catalogue(repo, revision, backend, epoch):
    from ..quant_formats import choices

    model = _facts(repo, revision, epoch)
    effective = "llama.cpp" if backend in kv_formats.GGUF else backend
    project = None if backend in kv_formats.GGUF else weight_projection
    rows = []
    for row in choices(model, effective, project=project):
        value = row["value"]
        estimate = weight_projection(model, value, backend) if project and value != "custom" else {}
        rows.append(dict(row, speed=row.get("speed") or None,
                         size_bytes=estimate.get("bytes") or row["size_bytes"],
                         part_bytes=estimate.get("parts", {}), basis=estimate.get("basis") or row["source"]))
    return rows


def _disk_weights(model, filename):
    files = model["files"]
    if filename:
        return next((f["bytes"] for f in files if f["name"] == filename), None)
    for suffixes in ((".safetensors",), (".gguf",), (".bin", ".pt", ".pth")):
        found = [f["bytes"] for f in files if f["name"].endswith(suffixes) and "/" not in f["name"] and f["bytes"]]
        if found:
            return found[0] if suffixes == (".gguf",) else sum(found)
    return None


@lru_cache(maxsize=1)
def _metal_limit():
    import platform

    if platform.system() != "Darwin" or platform.machine() != "arm64":
        return None
    import ctypes as C

    try:
        metal = C.CDLL("/System/Library/Frameworks/Metal.framework/Metal")
        objc = C.CDLL("/usr/lib/libobjc.A.dylib")
        metal.MTLCreateSystemDefaultDevice.restype = C.c_void_p
        objc.sel_registerName.argtypes = [C.c_char_p]
        objc.sel_registerName.restype = C.c_void_p
        query = C.CFUNCTYPE(C.c_size_t, C.c_void_p, C.c_void_p)(("objc_msgSend", objc))
        device = metal.MTLCreateSystemDefaultDevice()
        recommended = query(device, objc.sel_registerName(b"recommendedMaxWorkingSetSize")) if device else 0
        return recommended - max(recommended // 50, GIB) if recommended > GIB else None
    except (OSError, AttributeError, ValueError):
        return None


@lru_cache(maxsize=4)
def _cuda_limit(epoch):
    import subprocess
    try:
        device = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.free,memory.total", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, check=True, timeout=2)
        free, total = (int(n.strip()) * MIB for n in device.stdout.splitlines()[0].split(","))
        return max(0, free - max(256 * MIB, total // 50))
    except (OSError, ValueError, IndexError, subprocess.SubprocessError):
        return None


def _fit(model, backend, weights, memory, required, request):
    budget = memory["budget_bytes"]
    if required is None or budget is None:
        return dict(status="unknown")
    over = max(0, required - budget)
    result = dict(status="fits" if not over else "exceeds", over_bytes=over, free_bytes=max(0, budget-required))
    if backend in kv_formats.GGUF and over and headroom.mode() == "fit":
        return dict(result, status="backend_fit", reason="llama.cpp chooses placement at load time.")
    if backend.startswith("torch") and over and headroom.mode() == "fit":
        return dict(result, status="backend_fit", reason="Torch may place modules on disk at load time; the device map decides.")
    if backend != "mlx" or not weights["blocks"]:
        return result
    offload = request.get("offload") or {}
    blocks = weights["blocks"]
    force = int(offload.get("resident_blocks", -1))
    slots = int(offload.get("expert_slots") or 0)
    automatic = over and headroom.mode() == "fit"
    if not (automatic or 0 <= force < len(blocks) or slots):
        return result
    experts = weights["experts"]
    c = model.get("config", {})
    n = c.get("num_local_experts") or c.get("num_experts") or c.get("n_routed_experts") or 0
    if experts and n and force < 0:
        per_slot = max(1, sum(experts.values()) // n)
        fixed = required - sum(experts.values())
        top = c.get("num_experts_per_tok") or c.get("moe_k") or 1
        capacity = min(n, slots or max(top, (budget - fixed) // per_slot))
        resident = fixed + capacity * per_slot
        status = "streams" if resident <= budget and capacity < n else "exceeds" if resident > budget else "fits"
        return dict(result, status=status, over_bytes=max(0, resident - budget), expert_slots=capacity, experts_per_layer=n,
                    experts_streamable=n-capacity, resident_bytes=resident)
    buffer = (1 + int(offload.get("prefetch", 1))) * max(blocks.values())
    fixed = required - sum(blocks.values()) + buffer
    if 0 <= force < len(blocks):
        resident_n = force
    else:
        resident_n = 0
        remain = budget - fixed
        for size in sorted(blocks.values(), reverse=True):
            if size > remain:
                break
            remain -= size
            resident_n += 1
        resident_n = min(len(blocks) - 1, resident_n)
    resident = fixed + sum(sorted(blocks.values(), reverse=True)[:resident_n])
    return dict(result, status="streams" if resident <= budget else "exceeds", over_bytes=max(0, resident - budget),
                resident_blocks=resident_n,
                blocks_streamed=len(blocks)-resident_n, stream_buffer_bytes=buffer, resident_bytes=resident)


def adaptive_start(model, backend, dtype, kv, budget, context, source_tokens=0):
    """Where the deferred automatic formats convert the cache. They stay exact while it fits and convert as a
    whole (mlx-lm's quantized_kv_start) only from the length where it would not; if the whole limit fits exact,
    they never convert. This is the path for formats whose attention reads a decoded cache, which decodes slower
    than the exact one: Qwen2.5-0.5B 4-bit on MLX ran 147 → 115 tok/s at 4K and 76 → 39 at 32K with K8/V8 (SOL4
    matrix, 2026-11-21), so memory the talk does not need is not traded for speed. The fused formats read their
    codes in place and take the measured default instead (auto_cache)."""
    from dataclasses import replace
    never = context + 1
    exact = layout(model, backend, dtype, replace(kv, start=never), source_tokens)
    if not exact.start or not exact.known or budget is None:
        return kv.start   # an exact format, or a codec that cannot defer its conversion
    fits = _tokens_that_fit(exact, max(0, budget), context)
    if fits is None:
        return kv.start
    if fits >= context:
        return never
    n = max(1, fits - 512)   # room for the conversion's one-chunk overlap
    while n > 1 and layout(model, backend, dtype, replace(kv, start=n), source_tokens).peak(n) > budget:
        n //= 2
    return n


def auto_cache(model, backend, dtype, kv, budget, context, repo="", revision="", source_tokens=0, precision="keep"):
    """Choose the measured decode winner with an exact prefix where possible."""
    if backend not in (*kv_formats.MLX, "torch-mps"):
        return None
    from dataclasses import replace
    from .. import kv_verdicts

    exact = kv_formats.FULL
    exact_layout = layout(model, backend, dtype, replace(kv, format=exact.id, start=0), source_tokens)
    exact_peak = exact_layout.peak(context)
    exact_fits = exact_peak is None or budget is None or exact_peak <= budget
    available = {f.id: f for f in kv_formats.formats(backend, model=model)}
    rows = kv_verdicts.measurements(repo, revision, backend, precision, kv_formats.boundary_count(kv))
    eligible = []
    for fid, crossover, measured_to, row in kv_verdicts.winning_starts(rows):
        fmt = available.get(fid)
        if fmt is None or not crossover <= context <= measured_to or kv.window:
            continue
        start = row.get("start")
        if not isinstance(start, int) or start < 0 or start > crossover:
            continue
        if start:
            # Timing an always-compressed cache does not measure conversion
            # or the exact-tail mix of a deferred schedule.
            if not fmt.can_defer(backend) or start != crossover:
                continue
        elif crossover > 1:
            # A fixed format must have measurements from the short-context
            # range as it cannot defer until a later crossover.
            continue
        projected = layout(model, backend, dtype, replace(kv, format=fid, start=start), source_tokens)
        peak = projected.peak(context)
        if budget is not None and (peak is None or peak > budget):
            continue
        measured = row["decode"][str(max(int(n) for n in row["decode"] if n.isdecimal() and int(n) <= context))]
        eligible.append((measured["compressed"] / measured["exact"], fmt, start, row))
    if eligible:
        _, fmt, start, row = max(eligible, key=lambda choice: choice[0])
        return fmt, start, dict(row, mode="default",
                                reason="Paired decode is faster and meets both alignment limits on this setup.")

    if exact_fits:
        reason = ("No measured compressed format wins throughout this context on this setup."
                  if rows else "The exact cache fits. There is no paired decode measurement for this setup.")
        return exact, 0, dict(mode="exact", source="measured" if rows else "fit",
                              reason=reason, comparisons=list(rows.values()))
    prefix = "mlx" if backend in kv_formats.MLX else "torch"
    fallback = kv_formats.get(f"{prefix}-affine-k8-v8")
    start = adaptive_start(model, backend, dtype, replace(kv, format=fallback.id, start=1),
                           budget, context, source_tokens)
    return fallback, start, dict(mode="context", source="fit", comparisons=list(rows.values()),
                                 reason="The exact cache exceeds the memory budget. Affine K8/V8 saves memory "
                                        "and may decode more slowly.")


GGUF_AUTOMATIC = (("f16", "f16"), ("q8_0", "q8_0"), ("q8_0", "q4_0"))


def llama_gpu():
    """Whether llama.cpp puts layers on a GPU: its setting once loaded, else its default where Metal or CUDA exists."""
    import platform
    import shutil
    import sys
    LL = sys.modules.get("bistro_local.llama_local")
    if LL is not None:
        return LL.GPU["layers"] != 0
    return (platform.system() == "Darwin" and platform.machine() == "arm64") or bool(shutil.which("nvidia-smi"))


def gguf_automatic(model, backend, dtype, kv, room, context, source_tokens=0, gpu=None):
    """llama.cpp fixes its cache type at launch, so Automatic picks it from the room beside the weights: exact while
    the whole limit fits, then 8-bit, then (CPU only) 8-bit keys with 4-bit values. Keys set the attention scores and
    keep 8 bits (asymmetric K/V, TurboQuant+ and the SOL4 matrix: K8/V4 KL 0.022 against 0.42 for K4/V4). On a GPU the
    fused attention needs one type for both: q8_0/q4_0 ran 9x slower prefill on Metal (b12064, 2026-11-22)."""
    from dataclasses import replace
    available = {f.id for f in kv_formats.formats(backend)}
    gpu = llama_gpu() if gpu is None else gpu
    ladder = [f"ggml-{k}-{v}" for k, v in GGUF_AUTOMATIC if f"ggml-{k}-{v}" in available and not (gpu and k != v)]
    ladder = ladder or ["ggml-f16-f16"]
    for fid in ladder:
        geometry = layout(model, backend, dtype, replace(kv, format=fid), source_tokens)
        if room is not None and geometry.known and geometry.peak(context) <= room:
            return fid
    return ladder[-1]


def _tokens_that_fit(geometry, budget, ceiling):
    """Find the contiguous capacity, including the exact phase before a deferred conversion."""
    def search(lo, hi):
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if geometry.peak(mid) <= budget:
                lo = mid
            else:
                hi = mid - 1
        return lo

    if budget is None or not geometry.known or geometry.fixed is None:
        return None
    if geometry.peak(0) > budget:
        return 0
    boundary = min(ceiling, max(0, (geometry.start or 1) - 1))
    before = search(0, boundary)
    return before if before < boundary else search(before, ceiling)


def _disk_headroom():
    from shutil import disk_usage

    try:
        root = paths.existing_parent(paths.FAST)
        return max(0, disk_usage(root).free - int(paths.keep_free() * GIB))
    except OSError:
        return None


def _gb(n):
    return f"{n / 1e9:.1f} GB"


def _fit_summary(fit, at_length, context, threshold):
    status = fit["status"]
    if status == "streams" and fit.get("blocks_streamed"):
        n = fit["blocks_streamed"]
        return f"Fits · {n} of {n + fit['resident_blocks']} weight blocks stream from disk"
    if status == "streams":
        return f"Fits · {fit['experts_streamable']} routed experts per layer stream from disk"
    if status == "backend_fit":
        return "Automatic placement · the runtime resolves weight placement at load"
    if status == "exceeds":
        return f"Exceeds load budget by {_gb(fit['over_bytes'])} after placement"
    if status == "unknown":
        return "Load estimate needs checkpoint dimensions and memory headroom"
    reference = next((row for row in at_length if row["tokens"] == min(32768, context)), None)
    text = (f"Fits · {_gb(reference['total_ram_bytes'])} at {reference['tokens']:,} tokens"
            if reference and reference["total_ram_bytes"] is not None else "Fits at load")
    if threshold is not None and threshold <= context:
        text += f" · older cache blocks move to disk from {threshold:,} tokens"
        if at_length[-1]["state"] == "disk_capacity":
            text += " · the context limit needs more SSD space"
    elif at_length[-1]["state"] == "memory_capacity":
        text += " · longer turns need more resident memory"
    return text


def _cache_policy(model, backend, precision, context, kv, memory, weights, runtime, fit, speed, source_tokens,
                  *, remote_vllm=False):
    geometry = layout(model, backend, _compute_bytes(model, precision, backend), kv, source_tokens)
    startup_tokens = min(context, headroom.RUNWAY_TOKENS)
    startup = cache_projection(model, backend, precision, startup_tokens, kv, source_tokens)
    runway = startup["peak_bytes"]
    # Placement may reclaim weight bytes while retaining stream buffers.
    placed = fit.get("resident_bytes")
    placed = placed - runtime - runway if placed is not None and runway is not None else weights["bytes"]
    budget = memory["budget_bytes"]
    remaining = max(0, budget - runtime - placed) if budget is not None and placed is not None else None
    if remote_vllm and memory.get("remote"):
        hw = memory["remote"].get("hardware") or {}
        gpu_total = hw.get("device_total_bytes") or int((hw.get("memory_gb") or 0) * GIB)
        if gpu_total and placed is not None:
            # vLLM reserves gpu_memory_utilization (0.90) of VRAM for weights, activations/CUDA graphs, and paged KV.
            vllm_overhead = runtime + 512 * MIB
            remaining = max(0, int(gpu_total * 0.90) - vllm_overhead - placed)
    if fit.get("status") == "backend_fit" and backend in kv_formats.GGUF and budget is not None:
        # llama.cpp --fit places layers around the cache and reads the rest of the weights from the mmapped file;
        # half the memory stays with the weights' pages, so decoding does not read every layer from disk.
        remaining = max(remaining or 0, max(0, budget - runtime) // 2)
    if kv.resident_mb and not remote_vllm:
        cap = kv.resident_mb * MIB
        remaining = min(remaining, cap) if remaining is not None else cap
    resident_limit = _tokens_that_fit(geometry, remaining, context)
    from .kv_store import PAGE_TOKENS, supports_live_tier
    host_offload = (not remote_vllm) and backend == "torch-cuda" and kv.host_offload and geometry.architecture != "Encoder–decoder"
    live_disk = bool((not remote_vllm) and kv.disk and not kv.window and not host_offload and supports_live_tier(backend, geometry))
    if live_disk and resident_limit is not None and resident_limit < context:
        # Active pages are aligned across layers and at least one stays available
        # for pending writes and the next token.
        resident_limit = max(PAGE_TOKENS, resident_limit // PAGE_TOKENS * PAGE_TOKENS)

    disk_limit = (_disk_headroom() if not memory.get("remote") else max(0, memory["disk_free_bytes"] - 10 * GIB)
                  if memory.get("disk_free_bytes") is not None else None) if live_disk else 0
    threshold = resident_limit + 1 if live_disk and resident_limit is not None and resident_limit < context else None
    rates = {}
    if threshold is not None and not memory.get("remote"):
        from .storage import _rate, _rates
        rates = _rate(paths.existing_parent(paths.FAST), _rates())
    baseline_len = (speed["prompt_tokens"] + max(0, speed["output_tokens"] // 2 - 1)
                    if speed and speed.get("prompt_tokens") and speed.get("output_tokens") else None)
    rows = []
    for length in sorted({min(n, context) for n in (4096, 32768, 131072, context)}):
        size = geometry.sizes(length)
        total = size["bytes"]
        spilled_tokens = 0
        if live_disk and resident_limit is not None and length > resident_limit:
            excess = length - resident_limit
            spilled_tokens = min((length - 1) // PAGE_TOKENS, ceil(excess / PAGE_TOKENS)) * PAGE_TOKENS
        spill_rate = sum(sum(layer.packed if geometry.start is None or length >= geometry.start else layer.full)
                         for layer in geometry.layers if not layer.limit)
        overflow = spilled_tokens * spill_rate
        resident = total - overflow if total is not None else None
        device_kv = max((sum(layer.full) * length for layer in geometry.layers if not layer.limit), default=0)
        host_kv = max(0, resident - device_kv) if host_offload and resident is not None else 0
        state = "disk" if overflow else "host" if host_kv else "resident"
        if overflow and disk_limit is not None and overflow > disk_limit:
            state = "disk_capacity"
        if not overflow and resident_limit is not None and length > resident_limit and not host_offload:
            state = "memory_capacity"
        if host_offload and remaining is not None and device_kv > remaining:
            state = "memory_capacity"
        measured = speed if baseline_len == length and not overflow else None
        bw = rates.get("read_bytes_per_s")
        if measured:
            decode = dict(kind="measured", tok_s=measured["tok_s"], basis="Local generation with this load setup")
        elif speed and overflow and bw:
            decode = dict(kind="estimate", tok_s=1 / (1 / speed["tok_s"] + overflow / bw),
                          basis="Measured local decode plus one uncached SSD read of the overflow per token")
        else:
            decode = dict(kind="unknown", tok_s=None, basis="Needs a matching decode measurement")
        rows.append(dict(tokens=length, resident_bytes=resident, disk_bytes=overflow, spilled_tokens=spilled_tokens,
                         host_kv_bytes=host_kv, key_bytes=size["key_bytes"],
                         value_bytes=size["value_bytes"], growth_k_bytes_per_1k=size["growth_k"] * 1024,
                         growth_v_bytes_per_1k=size["growth_v"] * 1024, state=state, decode=decode,
                         total_ram_bytes=placed + runtime + resident if placed is not None and resident is not None else None))
    active_formats = {layer.format for layer in geometry.layers}
    used = [f.describe(group=kv.group if f.codec in ("affine", "turbo", "quanto", "hqq") else None, backend=backend)
            for f in ({geometry.selected.id: geometry.selected, "full": kv_formats.FULL}).values()
            if f.id in active_formats]
    steps = []
    codec = geometry.selected.codec
    if codec in ("age", "kv800"):
        first = (kv_formats.KV800_BLOCK + kv_formats.KV800_LAG if codec == "kv800"
                 else kv_formats.AGE_RECENT + kv_formats.AGE_BLOCK)
        if first <= context:
            steps.append(dict(kind="age", tokens=first, format=geometry.selected.id))
    elif (not remote_vllm or not geometry.selected.exact) and geometry.start is not None and geometry.start <= context and geometry.selected.id in active_formats:
        steps.append(dict(kind="compress" if not geometry.selected.exact else "format",
                          tokens=max(1, geometry.start), format=geometry.selected.id))
    if threshold is not None:
        steps.append(dict(kind="disk", tokens=threshold))
        if disk_limit is not None:
            final_rate = sum(sum(layer.packed) for layer in geometry.layers if not layer.limit)
            if final_rate:
                max_spill = disk_limit // (PAGE_TOKENS * final_rate) * PAGE_TOKENS
                exhausted = max(resident_limit, PAGE_TOKENS) + max_spill + 1
                if exhausted <= context:
                    steps.append(dict(kind="disk_capacity", tokens=exhausted))
    if host_offload:
        steps.append(dict(kind="host", tokens=1))
    if not live_disk and not host_offload and resident_limit is not None and resident_limit < context:
        steps.append(dict(kind="resident_limit", tokens=resident_limit + 1))
    if geometry.declared_window and geometry.declared_window < context:
        steps.append(dict(kind="sliding", tokens=geometry.declared_window))
    if codec == "kv800" and context > kv_formats.KV800_WINDOW:
        steps.append(dict(kind="kv800_window", tokens=kv_formats.KV800_WINDOW))
    if geometry.requested_window:
        steps.append(dict(kind="rotate", tokens=geometry.requested_window))
    paged_tokens = None
    if remote_vllm and remaining is not None and geometry.known and geometry.fixed is not None:
        per_tok = sum(sum(layer.packed if geometry.start == 0 else layer.full)
                      for layer in geometry.layers if not layer.limit)
        if per_tok > 0:
            paged_tokens = int(max(0, remaining - geometry.fixed) // per_tok)
        else:
            paged_tokens = resident_limit
    last = rows[-1]
    policy = dict(format=geometry.selected.id, context_limit=context, resident_budget_bytes=remaining, resident_window_tokens=resident_limit,
                  startup_tokens=startup_tokens, startup_bytes=runway, disk_budget_bytes=disk_limit,
                  live_disk=live_disk, disk_at=threshold, host_offload=host_offload,
                  page_tokens=PAGE_TOKENS if live_disk else None,
                  startup_capacity_tokens=startup_tokens if backend in kv_formats.GGUF else None,
                  prefix_reuse=bool(kv.reuse and backend != "mlx-vlm" and codec not in ("age", "turbo-fused")),
                  prefix_disk_budget_bytes=0 if remote_vllm else int(kv.cold_gb * GIB),
                  paged_bytes=remaining if remote_vllm else None,
                  paged_tokens=paged_tokens if remote_vllm else None,
                  steps=sorted(steps, key=lambda x: x["tokens"]),
                  requested_window=geometry.requested_window or None, source_tokens=source_tokens)
    return dict(startup, context=context, formats=used, policy=policy, projection=rows,
                growth_k_bytes_per_1k=last["growth_k_bytes_per_1k"],
                growth_v_bytes_per_1k=last["growth_v_bytes_per_1k"]), resident_limit, threshold


def plan(repo, spec):
    from . import history
    from .host import HAS_MLX, backends, short_name
    from .state import read
    from ..quant_store import saved_copies

    if not repo:
        return dict(repo="", fit={"status": "unknown"}, precisions=[], saved_copies=[], speed=None)
    from .. import openrouter_free
    parsed = openrouter_free.parse_remote(repo)
    if parsed is not None:
        provider, model_id = parsed
        model = _facts(repo, None, (0, 0))
        ctx = model.get("max_context")
        label = "OpenRouter" if provider == "openrouter" else provider
        return dict(
            repo=repo, backend="remote", precision="keep", name=model.get("short_name") or model_id.split("/")[-1],
            context=ctx or 4096, max_context=ctx, memory_safe_context=ctx,
            requested=dict(spec or {}, repo=repo),
            effective=dict(backend="remote", precision="keep", context=ctx or 4096, kv={}),
            weights={"bytes": 0, "parts": {}, "basis": f"{label} API"},
            precisions=[], saved_copies=[], kv={"bytes": 0, "peak_bytes": 0, "policy": {"steps": []}, "projection": []},
            runtime={"bytes": 0, "basis": f"{label} API"},
            memory={"total_bytes": 0, "available_bytes": 0, "reserve_bytes": 0, "budget_bytes": 0},
            required_bytes=0,
            fit={"status": "fits", "tight": False, "summary": f"Runs via {label} API · no local memory used"},
            disk={"path": None, "stored_bytes": 0}, speed=None, performance=None, warnings=[],
        )
    request = dict(spec or {}, repo=repo)
    revision = request.get("revision") or ""
    try:
        library_stamp = (paths.SETTINGS_DIR / "file-library.json").stat().st_mtime_ns
    except OSError:
        library_stamp = 0
    lifetime = 10 if Path(repo).expanduser().exists() else 300
    epoch = (int(time.monotonic() / lifetime), library_stamp)
    model = _facts(repo, revision or None, epoch)
    precision = request.get("precision", "keep")
    precision = canonical(request.get("precision_plan", {}) if precision == "custom" else precision)
    backend = request.get("backend", "auto")
    gguf = request.get("gguf_file", "")
    remote = None
    remote_vllm = False
    remote_label = ""
    if backend.startswith("remote:"):
        remote = next((b for b in backends() if b["id"] == backend), None)
        if not remote:
            raise ValueError("Choose a connected Compute session.")
        remote_label = str(remote.get("label") or "Remote machine").removesuffix(" · Standard")
        backend = ("llama.cpp-cuda" if remote["device"] == "cuda" else "llama.cpp-cpu") if (
            gguf or model.get("backend") == "llama.cpp") else "torch-cuda" if remote["device"] == "cuda" else "torch-cpu"
    if backend == "auto":
        backend = ("llama.cpp" if gguf or model.get("backend") == "llama.cpp" else
                   "torch-cpu" if precision in TORCH_QUANTS else model.get("backend") or "auto")
    if backend in ("auto", "torch"):
        backend = "mlx" if backend == "auto" and HAS_MLX else next(
            (k["id"] for k in backends() if k["available"] and k["id"] in ("torch-mps", "torch-cuda")), "torch-cpu")
    if backend == "mlx" and model.get("backend") == "mlx-vlm":
        backend = "mlx-vlm"
    _, _, warning = normalize_precision(precision, "mlx" if backend == "mlx-vlm" else
                                        "llama.cpp" if backend in kv_formats.GGUF else backend)
    if warning and precision != "keep":
        precision = "keep"
    if remote and backend == "torch-cuda":
        from . import rpc as _rpc, vllm_remote
        _known = {f.name for f in _rpc.LoadSpec.__dataclass_fields__.values()}
        _probe_fields = {k: v for k, v in request.items() if k in _known and v is not None}
        _probe_spec = _rpc.LoadSpec(**(_probe_fields | {"repo": repo, "backend": backend, "precision": precision}))
        remote_vllm = vllm_remote.eligible(_probe_spec) and str(_probe_spec.kernel_policy or "builtin").lower() == "builtin"
    ceiling = model.get("max_context")
    context = int(request.get("context") or ceiling or 4096)
    context = max(1, min(context, ceiling)) if ceiling else max(1, context)
    kv_settings = KVSettings.from_dict(request.get("kv"))
    source_tokens = max(0, int(request.get("source_tokens") or 0))
    if not source_tokens and (model.get("raw_config", {}).get("is_encoder_decoder") or
                              model.get("family") in ("t5", "mt5", "bart", "whisper", "t5gemma", "t5gemma2")):
        source_tokens = min(context, headroom.RUNWAY_TOKENS)
    startup = cache_projection(model, backend, precision, min(context, headroom.RUNWAY_TOKENS), kv_settings, source_tokens)
    warnings = [warning] if warning else []
    pair = kv_formats.get(str(kv_settings.format or ""))
    if backend in kv_formats.GGUF and pair and pair.server_types and pair.server_types[0] != pair.server_types[1] \
            and llama_gpu():
        warnings.append("Different key and value types skip the GPU's fused attention: prefill ran 9× slower and "
                        "decode 3× slower at 4K tokens (q8_0 keys, q4_0 values, measured).")
    copies = saved_copies(repo, revision)
    saved = copies.get(precision)
    catalogue = [dict(row, loads_directly=row["value"] in copies or row["value"] == "keep" and bool(saved or
                      Path(model["source_path"]).exists()), artifact=copies.get(row["value"])) for row in
                 _catalogue(repo, revision or None, backend, epoch)]
    effective_fp8_weights = False
    if remote_vllm and remote:
        _gpu_name = str((remote.get("hardware") or {}).get("gpu") or remote_label)
        if _is_fp8_gpu(_gpu_name) and not model.get("quantized") and precision in ("keep", "auto", "fp8"):
            effective_fp8_weights = True
    weights = weight_projection(model, "fp8" if effective_fp8_weights else precision, backend)
    if effective_fp8_weights:
        weights = dict(weights, basis="vLLM online FP8 per-channel (CUTLASS SM89 GEMM)")
    if precision.startswith("mlx turbo"):
        # The codec shrinks the folder, not the model: loading decodes every matrix into float weights. Fit and the
        # memory readout must use the float size; the catalogue row keeps the smaller stored size.
        resident = weight_projection(model, "keep", backend)
        weights = dict(resident, bytes=resident["bytes"],
                       basis="TurboQuant codes rebuilt as float weights at load; RAM is the float size")
    disk_bytes = _disk_weights(model, gguf)
    path = model["source_path"]
    if saved:
        path = saved["path"]
        disk_bytes = saved["size_bytes"]
        if precision.startswith("mlx turbo"):
            weights = dict(weights, basis=weights["basis"] + " · verified saved codebook")
        else:
            stored = _facts(path, None, epoch)
            weights = weight_projection(stored, "keep", backend)
            weights["bytes"] = weights["bytes"] or disk_bytes
            weights["basis"] = "Verified saved copy · stored tensor bytes"
    elif backend in kv_formats.GGUF:
        entry = next((row for row in catalogue if row["value"] == precision), None)
        disk_bytes = _disk_weights(model, gguf) if gguf else entry["size_bytes"] if entry else disk_bytes
        weights.update(bytes=disk_bytes, basis="GGUF file bytes")
    if weights["bytes"] is None and precision == "keep" and disk_bytes:
        # no tensor headers to read (a .bin or .pt checkpoint): loading as stored costs about its file bytes
        weights.update(bytes=disk_bytes, basis="Stored file bytes")
    live = read()
    traffic_weights = weights
    loaded_spec = live.get("spec") or {}
    loaded_kernel_bytes = int(live["memory"].get("kernel_resident_bytes") or 0)
    live_choice = live.get("execution", {}).get("kernel_choice") or {}
    if ((loaded_kernel_bytes or live_choice.get("winner") not in (None, "builtin"))
            and live["loaded"] and not remote and not live.get("remote")
            and live["repo"] == repo and live["backend"] == backend
            and canonical(loaded_spec.get("precision", "keep")) == precision
            and (loaded_spec.get("revision") or "") == revision
            and request.get("kernel_policy", loaded_spec.get("kernel_policy")) == "auto"):
        weights = dict(weights, parts={**weights["parts"], "kernel": loaded_kernel_bytes},
                       bytes=weights["bytes"] + loaded_kernel_bytes if weights["bytes"] is not None else None)
    if backend in kv_formats.GGUF and Path(path).is_dir() and gguf:
        path = str(Path(path) / gguf)
    c = model.get("config", {})
    hidden = model.get("hidden") or 0
    inter = c.get("moe_intermediate_size") or c.get("intermediate_size") or 4 * hidden
    prefill = min(context, 512)
    runtime = prefill * (8 * hidden + 3 * inter) * _compute_bytes(model, precision, backend) + 128 * MIB
    required = (weights["bytes"] + startup["peak_bytes"] + runtime
                if weights["bytes"] is not None and startup.get("peak_bytes") is not None and startup.get("recurrent_known") else None)
    from .storage import choose_root, rows, storage_for

    disk = storage_for(path, disk_bytes)
    if disk["path"] is None and disk_bytes:
        manifest = {f["name"]: f["bytes"] for f in model["files"] if f.get("bytes")}
        try:
            target = str(choose_root(manifest, "models", probe=False))
        except ValueError:
            target = None
        if target:
            volume = next((r for r in rows() if r["root"] == target), {})
            disk = dict(volume, path=None, stored_bytes=disk_bytes, expected_read_s=None, prospective=True)
    h = headroom.host()
    reclaim = (int(live["memory"].get("weight_bytes") or 0) + loaded_kernel_bytes
               if live["loaded"] and not live.get("remote") else 0)
    device = (_cuda_limit(int(time.monotonic() / 5)) if backend in ("torch-cuda", "llama.cpp-cuda") else
              _metal_limit() if backend in ("mlx", "mlx-vlm", "torch-mps", "llama.cpp", "llama.cpp-metal") else None)
    if remote:
        hardware = remote["hardware"]
        total = hardware.get("host_total_bytes") or 0
        h = dict(total=total, available=hardware.get("host_available_bytes", 0), reserve=headroom.spare_reserve(total),
                 floor=headroom.floor_bytes(total))
        reclaim = 0
        gpu_total = hardware.get("device_total_bytes") or int((hardware.get("memory_gb") or 0) * GIB)
        same_remote = bool(live["loaded"] and (live.get("remote") or {}).get("session_id") == remote["id"].removeprefix("remote:"))
        gpu_free = gpu_total if same_remote else (hardware.get("device_free_bytes") or gpu_total)
        device = max(0, gpu_free - max(256 * MIB, gpu_total // 50)) if gpu_free else None
    memory = dict(total_bytes=h["total"], available_bytes=h["available"], reserve_bytes=h["reserve"],
                  load_floor_bytes=h["floor"], reclaimable_loaded_weights_bytes=reclaim, device_budget_bytes=device)
    budget = min(h["total"], h["available"] + reclaim) - h["floor"] if h["total"] else None
    if device is not None:
        budget = min(budget, device) if budget is not None else device
    if remote:
        memory["remote"] = remote
        memory["disk_free_bytes"] = remote["hardware"].get("disk_free_bytes")
    memory["budget_bytes"] = max(0, budget) if budget is not None else None
    verdict = None
    if (backend in kv_formats.GGUF and str(kv_settings.format or "auto") == "auto"
            and memory["budget_bytes"] is not None and weights["bytes"] is not None):
        room = memory["budget_bytes"] - runtime - weights["bytes"]
        if kv_settings.resident_mb:
            room = min(room, kv_settings.resident_mb * MIB)
        kv_settings.format = gguf_automatic(model, backend, _compute_bytes(model, precision, backend), kv_settings,
                                            room, context, source_tokens)
        exact = kv_formats.get(kv_settings.format).exact
        verdict = dict(mode="exact" if exact else "context", source="fit",
                       reason="The exact cache fits the selected context." if exact else
                       "The server selected a smaller cache for this context. Compressed storage may decode more slowly.")
        startup = cache_projection(model, backend, precision, min(context, headroom.RUNWAY_TOKENS), kv_settings,
                                   source_tokens)
        required = (weights["bytes"] + startup["peak_bytes"] + runtime
                    if startup.get("peak_bytes") is not None and startup.get("recurrent_known") else None)
    elif remote_vllm:
        # vLLM uses GPU paged attention directly in VRAM (no local disk spill, no Mac affine KV schedule).
        req_fmt = str((request.get("kv") or {}).get("format") or "auto").lower()
        gpu_name = str((remote.get("hardware") or {}).get("gpu") or remote_label)
        is_t4 = "t4" in gpu_name.lower()
        is_fp8_gpu = _is_fp8_gpu(gpu_name)
        if req_fmt in ("fp8", "torch-fp8") and is_fp8_gpu:
            fmt = kv_formats.get("torch-fp8") or kv_formats.FULL
            kv_dtype_label = "FP8 e4m3"
        else:
            fmt = kv_formats.FULL
            kv_dtype_label = "FP16" if is_t4 else "BF16"
        kv_settings.format, kv_settings.scheme = fmt.id, fmt.codec
        kv_settings.k_bits, kv_settings.v_bits = fmt.k_bits, fmt.v_bits
        kv_settings.start = 0
        kv_settings.disk = False
        weight_tag = "FP8 per-channel weights (CUTLASS SM89) · " if effective_fp8_weights else ""
        verdict = dict(mode="fp8" if fmt.id == "torch-fp8" else "exact", source="vllm",
                       reason=f"{weight_tag}vLLM paged KV cache ({kv_dtype_label}) in {remote_label} VRAM; no disk spill.")
        startup = cache_projection(model, backend, precision, min(context, headroom.RUNWAY_TOKENS), kv_settings,
                                   source_tokens)
        required = (weights["bytes"] + startup["peak_bytes"] + runtime
                    if weights["bytes"] is not None and startup.get("peak_bytes") is not None and startup.get("recurrent_known") else None)
    elif kv_settings.auto_start and memory["budget_bytes"] is not None and weights["bytes"] is not None:
        room = max(0, memory["budget_bytes"] - runtime - weights["bytes"])
        if kv_settings.resident_mb:
            room = min(room, kv_settings.resident_mb * MIB)
        from .execution import _adapter_rows
        measured_repo = "" if _adapter_rows(request.get("adapters", []))[0] else repo
        choice = auto_cache(model, backend, _compute_bytes(model, precision, backend), kv_settings, room,
                            context, repo=measured_repo, revision=revision, source_tokens=source_tokens, precision=precision)
        if choice is not None:
            fmt, start, verdict = choice
            kv_settings.format, kv_settings.scheme = fmt.id, fmt.codec
            kv_settings.k_bits, kv_settings.v_bits = fmt.k_bits, fmt.v_bits
            kv_settings.group = fmt.group or kv_settings.group
            if fmt.codec == "extension":
                kv_settings.start = int(start or 0)
                kv_settings.boundary_layers = kv_formats.boundary_count(kv_settings)
            else:
                kv_settings.start = start if start is not None else context + 1
        else:
            kv_settings.start = adaptive_start(model, backend, _compute_bytes(model, precision, backend),
                                               kv_settings, room, context, source_tokens)
        startup = cache_projection(model, backend, precision, min(context, headroom.RUNWAY_TOKENS), kv_settings,
                                   source_tokens)
        required = (weights["bytes"] + startup["peak_bytes"] + runtime
                    if startup.get("peak_bytes") is not None and startup.get("recurrent_known") else None)
    fit = _fit(model, backend, weights, memory, required, request)
    speed = None if remote else history.measured(repo, request, backend)
    kv, safe_context, threshold = _cache_policy(model, backend, precision, context, kv_settings, memory,
                                              weights, runtime, fit, speed, source_tokens, remote_vllm=remote_vllm)
    if verdict is not None:
        if remote_vllm and verdict.get("source") == "vllm":
            paged_b = kv["policy"].get("paged_bytes")
            paged_t = kv["policy"].get("paged_tokens")
            if paged_b is not None and paged_t:
                base_reason = verdict["reason"].removesuffix("; no disk spill.").rstrip(".")
                verdict = dict(
                    verdict,
                    reason=(f"{base_reason} · ~{paged_b / GIB:.2f} GiB VRAM headroom "
                            f"(~{paged_t:,} paged tokens); no disk spill."),
                )
        effective_fmt = kv_formats.get(kv_settings.format)
        kv["compression"] = dict(verdict, format=kv_settings.format,
                                 start=kv_settings.start if effective_fmt and not effective_fmt.exact
                                 and kv_settings.start <= context else None)
        for row in kv["projection"]:
            measured = verdict.get("decode", {}).get(str(row["tokens"]))
            if measured and row["tokens"] >= kv_settings.start:
                row["decode"] = dict(kind="measured", tok_s=measured["compressed"],
                                     basis="Paired local cache comparison")
    fit["tight"] = fit["status"] == "fits" and required > .85 * budget
    fit["summary"] = _fit_summary(fit, kv["projection"], context, threshold)
    for step in kv["policy"].get("steps") or []:
        if step["kind"] == "compress" and step["tokens"] <= context:
            fit["summary"] += (f" · cache compresses from {step['tokens']:,} tokens"
                               if step["tokens"] > 1 else " · compressed KV cache")
            break
    effective_backend = backend
    if remote:
        engine_name = ("vLLM" if remote_vllm else
                       "llama.cpp" if backend in kv_formats.GGUF else "Transformers")
        effective_backend = f"{engine_name} on {remote_label}"
    performance = _performance(model, traffic_weights, backend, precision, context, kv_settings, source_tokens,
                               request, remote)
    return dict(repo=repo, backend=backend, precision=precision, name=Path(path).name if saved else short_name(
                repo, {"scheme": precision} if precision != "keep" else model.get("quantized")),
                context=context, max_context=ceiling, memory_safe_context=safe_context,
                requested=request, effective=dict(backend=effective_backend, precision="fp8" if effective_fp8_weights else precision, context=context, kv=kv,
                                                  engine="vllm" if remote_vllm else ("llama.cpp" if backend in kv_formats.GGUF else "transformers" if remote else backend)),
                weights=weights, precisions=catalogue,
                saved_copies=list(copies.values()), kv=kv, runtime=dict(bytes=runtime, basis="Prefill activations and 128 MiB scratch estimate"),
                memory=memory, required_bytes=required, fit=fit,
                disk=disk, speed=speed, performance=performance, warnings=warnings)


def _performance(model, weights, backend, precision, context, kv, source_tokens, request, remote):
    from ..perf import bound, machine, workload

    # Optional readout. Checkpoint and backend support for other parts of the
    # launch plan must not depend on the estimator recognizing every layout.
    try:
        device = {"torch-mps": "mps", "mlx": "mlx", "mlx-vlm": "mlx",
                  "torch-cpu": "cpu", "torch-cuda": "cuda"}.get(backend)
        rates = machine.load(device, paths.SETTINGS_DIR) if device and not remote else None
        if remote:
            rates = remote.get("machine_facts")
        geometry = layout(model, backend, _compute_bytes(model, precision, backend), kv, source_tokens)
        speculative = request.get("speculative") or {}
        width = int(speculative.get("tokens") or 0) if speculative.get("mode", "off") != "off" else 0
        work = workload.projection(model, weights, geometry, precision=precision, context=context,
                                   draft_tokens=max(0, width))
        return {"machine": rates, "workloads": work, "bounds": {key: bound(w, rates) for key, w in work.items()}}
    except (OSError, ValueError, TypeError, AttributeError, RuntimeError):
        return None
