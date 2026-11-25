"""Work implied by checkpoint metadata and the proposed forward schedule."""
from __future__ import annotations

import math

from .trace import number


def matmul_format(precision, stored=None):
    value = str(precision or "keep").lower()
    if value in ("mps_int4", "mps_int4-g32", "mps_int4-g128"):
        return value
    if value in ("mlx q4", "mlx q8", "mlx q4-g64", "mlx q8-g64"):
        return "affine" + value[5]
    if value in ("mlx mxfp4", "mlx mxfp8", "mlx nvfp4"):
        return value[4:]
    names = {"f16": "float16", "fp16": "float16", "float16": "float16",
             "bf16": "bfloat16", "bfloat16": "bfloat16", "f32": "float32",
             "fp32": "float32", "float32": "float32"}
    return names.get(str(stored).lower() if value == "keep" else value)


def _expert_ratio(model, parts):
    if not parts.get("experts"):
        return None if model.get("moe") else 0.
    config = model.get("config") or {}
    total = config.get("num_experts") or config.get("num_local_experts") or config.get("n_routed_experts")
    active = config.get("num_experts_per_tok") or config.get("top_k") or config.get("num_selected_experts")
    return active / total if isinstance(active, int) and isinstance(total, int) and 0 < active <= total else None


def _schedule(phase, launched, passes, context):
    if phase == "decode" and passes == launched:
        return [(context + i, 1) for i in range(launched)]
    if passes == 1:
        return [(context, launched)]
    return None


def _cache_work(geometry, schedule):
    if not geometry or not schedule:
        return None, None
    state = 2 * geometry.fixed * len(schedule) if geometry.fixed is not None else None
    if not geometry.known:
        return None, state
    traffic = 0
    for context, rows in schedule:
        before = geometry.sizes(context)
        # One read of the prior history plus one write per new KV row. Extra
        # tile reads and deferred cache conversion belong to intermediate passes.
        traffic += before["key_bytes"] + before["value_bytes"]
        packed = 0 if geometry.start is None else min(rows, max(0, context + rows - geometry.start + 1))
        traffic += sum(sum(layer.full) * (rows - packed) + sum(layer.packed) * packed
                       for layer in geometry.layers)
        if context == 0:
            traffic += before["cross_key_bytes"] + before["cross_value_bytes"]
    return traffic, state


def _flops(model, geometry, schedule, expert_ratio, tied, output_rows):
    from ..registration import _group

    modules = model.get("components", {}).get("modules", ())
    heads, dim = model.get("heads"), model.get("head_dim")
    if not modules or not schedule:
        return None
    values = {"body": 0, "lm_head": 0, "experts": 0}
    for module in modules:
        group = _group(module["name"])
        if group == "embeddings" and tied and module["name"].endswith(("embed_tokens.weight", "wte.weight")):
            group = "lm_head"
        if (group in ("embeddings", "per_layer_embeddings", "vision_audio")
                or module.get("kind") in ("conv", "norm") or not module["in"] or not module["out"]):
            continue
        group = group if group in ("lm_head", "experts") else "body"
        values[group] += module["in"] * module["out"] * (module.get("replicas") or 1)
    rows = sum(rows for _, rows in schedule)
    matmul = round(2 * (rows * (values["body"] + values["experts"] * (expert_ratio or 0))
                        + output_rows * values["lm_head"])) if any(values.values()) else None
    attention = None
    # The dense score/value estimate still applies to ordinary layers in a
    # hybrid. Recurrence, cross attention and nonuniform head layouts have
    # their own work and must not be counted as dense attention.
    if (geometry and geometry.known and not geometry.counts.get("shared")
            and geometry.architecture not in ("MLA", "Encoder–decoder")
            and not model.get("config", {}).get("per_layer_config")
            and not model.get("config", {}).get("global_head_dim")
            and isinstance(heads, int) and isinstance(dim, int)):
        visible = 0
        for context, steps in schedule:
            for layer in geometry.layers:
                limit = layer.limit or context + steps
                growing = max(0, min(limit - context, steps))
                visible += growing * context + growing * (growing + 1) // 2 + (steps - growing) * limit
        attention = 4 * heads * dim * visible
    return {"linear_flops": matmul, "attention_flops": attention}


def checkpoint(model, weights, geometry, *, phase, tokens, context, precision="keep",
               launched_tokens=None, target_passes=None, output_rows=None, draft=None,
               pass_bytes=None, launches=None, syncs=None, io_bytes=None, host_s=None,
               page_cache_bytes=None, upload_bytes=None, sync_kind=None, write_cache=True):
    """Estimate one phase. Context excludes the rows evaluated in this window."""
    for key, value in (("tokens", tokens), ("context", context), ("launched_tokens", launched_tokens),
                       ("target_passes", target_passes), ("output_rows", output_rows)):
        number(value, key, whole=True)
    if phase not in ("prefill", "decode", "verify") or not tokens or context is None:
        raise ValueError("Supply a known phase, emitted work and context")
    launched = tokens if launched_tokens is None and phase != "verify" else launched_tokens
    passes = (tokens if phase == "decode" else 1) if target_passes is None else target_passes
    schedule = _schedule(phase, launched, passes, context) if launched else None
    parts = weights.get("parts", {})
    cfg = model.get("config", {})
    tied = bool(cfg.get("tie_word_embeddings", model.get("raw_config", {}).get("tie_word_embeddings")))
    active = _expert_ratio(model, parts)
    weight_reads = expert_reads = None
    if weights.get("bytes") is not None:
        embedding = parts.get("embeddings", 0)
        body = sum(size for group, size in parts.items()
                   if group not in ("vision_audio", "experts", "embeddings", "per_layer_embeddings"))
        vocab = model.get("vocab") or cfg.get("vocab_size")
        # Indexed embeddings read one row. Tied output heads also scan their
        # shared matrix once per target pass.
        if tied and "lm_head" not in parts:
            body += embedding
        lookup = embedding + parts.get("per_layer_embeddings", 0)
        if launched is not None and (vocab or not lookup):
            weight_reads = body * passes + (math.ceil(lookup / vocab) * launched if lookup else 0)
        if active is not None and (launched is not None or not active):
            # At least one selected expert set per forward. Expert diversity
            # across rows and physical misses require a route trace.
            expert_reads = round(parts.get("experts", 0) * active * passes)
    kv, state = _cache_work(geometry, schedule)
    if not write_cache:
        if context != 0 or passes != 1:
            raise ValueError("An uncached forward needs an empty history and one pass")
        kv, state = 0, 0
    outputs = output_rows if output_rows is not None else launched
    quantized = model.get("quantized") or {}
    rate_precision = precision
    if precision == "keep" and quantized:
        rate_precision = quantized.get("scheme") or "unreported"
        if rate_precision == "mlx" and quantized.get("bits") in (4, 8) and quantized.get("group") == 64:
            rate_precision = f"mlx q{quantized['bits']}"
    kind = matmul_format(rate_precision, model.get("dtype_stored"))
    ops = _flops(model, geometry, schedule, active, tied and "lm_head" not in parts, outputs)
    known_ops = [value for value in (ops or {}).values() if value is not None]
    shape = "decode" if phase == "decode" else "prefill"
    # Attention works on activation tensors. Weight packing alone cannot
    # identify the arithmetic used on those tensors.
    activation = kind if kind in ("float16", "bfloat16", "float32") else None
    if kind and kind.startswith("mps_int4"):
        activation = "float16"  # Bistro Int4Linear's activation contract.
    arithmetic = [
        {"operation": operation, "flops": value, "rate_key": f"{dtype}:{shape}" if dtype else None}
        for operation, value, dtype in (
            ("linear", (ops or {}).get("linear_flops"), kind),
            ("dense_attention", (ops or {}).get("attention_flops"), activation),
        )
    ]
    return {
        "schema": 1, "phase": phase, "tokens": tokens, "launched_tokens": launched,
        "context_tokens": context, "target_passes": passes,
        "bytes": dict(weights=weight_reads, experts=expert_reads, kv=kv, state=state),
        "flops": sum(known_ops) if known_ops else None, "ops": ops, "arithmetic": arithmetic,
        "pass_bytes": pass_bytes, "launches": launches, "syncs": syncs, "sync_kind": sync_kind, "io_bytes": io_bytes,
        "page_cache_bytes": page_cache_bytes, "upload_bytes": upload_bytes, "host_s": host_s,
        "matmul_key": f"{kind}:{shape}" if kind else None,
        "layers": geometry.counts if geometry else None, "draft": draft,
        "source": ("Checkpoint weight parts and cache layout, one weight traversal per target pass, "
                   "minimum active expert set per pass, indexed embeddings and modeled linear and dense attention "
                   "FLOPs where known. Specialized recurrence, convolution and other elementwise work are excluded."),
    }


def projection(model, weights, geometry, *, precision, context, draft_tokens=None):
    """Independent windows for the launch deck. Verification acceptance is scenario input."""
    prompt = max(1, min(256, context))
    history = max(0, context - 1)
    cases = {
        "prefill": checkpoint(model, weights, geometry, phase="prefill", tokens=prompt, context=0,
                              precision=precision, output_rows=1),
        "decode": checkpoint(model, weights, geometry, phase="decode", tokens=1, context=history,
                             precision=precision),
    }
    if draft_tokens and context > 1:
        width = min(draft_tokens + 1, context)
        # Best-acceptance target-only illustration. The live verifier supplies
        # accepted units and drafter work, which a plan without a drafter cannot size.
        verify = checkpoint(model, weights, geometry, phase="verify", tokens=width, context=context - width,
                            precision=precision, launched_tokens=width, target_passes=1)
        verify["source"] += " · all accepted scenario, target only"
        cases["verify"] = verify
    return cases


def torch_checkpoint(model, settings, device, dtype):
    """Read shape and storage metadata from the loaded Torch checkpoint."""
    from collections import Counter
    from ..engine.execution import KVSettings
    from ..engine.kv_geometry import layout, model_from_config
    from ..registration import _group

    config = model.config
    c = config.to_dict() if hasattr(config, "to_dict") else vars(config)
    facts = model_from_config(c)
    facts["moe"] = bool(c.get("num_experts") or c.get("num_local_experts") or c.get("n_routed_experts"))
    parts = Counter()
    modules = []
    supported = True
    for name, parameter in model.named_parameters():
        if not parameter.is_floating_point():
            supported = False
        parts[_group(name)] += parameter.numel() * parameter.element_size()
        shape = parameter.shape
        # Stacked expert matrices are layout dependent. Leave their FLOPs
        # unknown unless an actual checkpoint header supplies the dimensions.
        rows, cols = shape if len(shape) == 2 and name.endswith(".weight") else (None, None)
        modules.append(dict(name=name, **{"in": cols, "out": rows}))
    if any(name.endswith((".packed", ".qweight", ".weight_packed")) for name, _ in model.named_buffers()):
        supported = False
    if supported and not facts["moe"]:
        facts["components"] = {"modules": modules}
    widths = {"float16": 2, "bfloat16": 2, "float32": 4, "float64": 8}
    geometry = layout(facts, f"torch-{device}", widths.get(dtype, 4), KVSettings.from_dict(settings))
    weights = dict(parts=parts, bytes=sum(parts.values()) or None) if supported else {}
    return facts, weights, geometry
