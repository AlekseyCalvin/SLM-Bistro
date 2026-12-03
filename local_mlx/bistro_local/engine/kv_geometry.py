"""Architecture-specific cache sizing. No model or execution framework is loaded."""
from __future__ import annotations

from dataclasses import dataclass
import re

from .. import kv_formats as formats

_RECURRENT = ("linear", "mamba", "conv", "recurrent", "ssm", "rwkv", "gated_delta")
_CACHELESS = ("mlp", "ffn", "feed_forward", "none", "passthrough", "identity")


def _layer_types(config, count, family):
    names = config.get("layer_types") or config.get("layers_block_type") or config.get("layers_block_types")
    if isinstance(names, (tuple, list)) and len(names) == count:
        return ["none" if str(n).lower() in _CACHELESS else
                "fixed" if any(x in str(n).lower() for x in _RECURRENT) else
                "sliding" if "sliding" in str(n).lower() or "chunked" in str(n).lower() else "full" for n in names]
    for key in ("full_attn_idxs", "attention_layers_idx", "attn_layer_indices"):
        indices = config.get(key)
        if isinstance(indices, (tuple, list)):
            return ["full" if i in indices else "fixed" for i in range(count)]
    if re.fullmatch(r"mamba(?:2)?|rwkv\d*|jamba_mamba", family):
        return ["fixed"] * count
    if interval := config.get("full_attention_interval"):
        return ["full" if (i + 1) % interval == 0 else "fixed" for i in range(count)]
    window = config.get("sliding_window") if config.get("use_sliding_window") is not False else None
    if window:
        pattern = config.get("sliding_window_pattern")
        if isinstance(pattern, int) and pattern > 0:
            return ["full" if (i + 1) % pattern == 0 else "sliding" for i in range(count)]
        if family.startswith("gemma2"):
            return ["full" if i % 2 else "sliding" for i in range(count)]
        if family.startswith("qwen") and (cut := config.get("max_window_layers")) is not None:
            return ["sliding" if i >= cut else "full" for i in range(count)]
        return ["sliding"] * count
    return ["full"] * count


def recurrent_bytes(c, b, family):
    vh, kh = c.get("linear_num_value_heads"), c.get("linear_num_key_heads")
    kd, vd = c.get("linear_key_head_dim"), c.get("linear_value_head_dim")
    conv = c.get("linear_conv_kernel_dim")
    if all((vh, kh, kd, vd, conv)):
        return b * (conv - 1) * (2 * kh * kd + vh * vd) + max(4, b) * vh * kd * vd
    if family.startswith("lfm") and c.get("hidden_size") and c.get("conv_L_cache"):
        return b * c["hidden_size"] * max(1, c["conv_L_cache"] - 1)
    hidden, ss = c.get("hidden_size"), c.get("mamba_d_state") or c.get("state_size")
    width = c.get("mamba_d_head") or c.get("mamba_head_dim")
    n = c.get("mamba_n_heads") or c.get("num_heads")
    g = c.get("mamba_n_groups") or c.get("n_groups") or 1
    conv = c.get("mamba_d_conv") or c.get("conv_kernel")
    if all((width, n, ss, conv)):
        inner = width * n
        return b * (inner * ss + (inner + 2 * g * ss) * conv)
    if all((hidden, ss, conv)) and family == "mamba":
        return b * (c.get("intermediate_size") or hidden * c.get("expand", 2)) * (ss + conv)
    return None


@dataclass(frozen=True)
class Layer:
    index: int
    kind: str
    limit: int
    full: tuple[int, int]
    packed: tuple[int, int]
    format: str
    middle: tuple[int, int] | None = None


@dataclass(frozen=True)
class Layout:
    layers: tuple[Layer, ...]
    counts: dict
    architecture: str
    family: str
    fixed: int | None
    cross: tuple[int, int]
    source_tokens: int
    declared_window: int
    requested_window: int
    selected: formats.CacheFormat
    start: int | None
    known: bool

    def sizes(self, tokens):
        active = self.start is not None and tokens >= self.start
        key = value = delta_k = delta_v = local = full = 0
        for layer in self.layers:
            length = min(tokens, layer.limit) if layer.limit else tokens
            k, v = layer.packed if active else layer.full
            regions = [(length, (k, v))]
            if active and layer.format == formats.KV800_ID:
                packed = max(0, (length - formats.KV800_LAG) // formats.KV800_BLOCK) * formats.KV800_BLOCK
                regions = [(packed, layer.packed), (length - packed, layer.full)]
                k, v = layer.packed if length >= formats.KV800_BLOCK + formats.KV800_LAG else layer.full
            elif active and layer.format == formats.AGE_ID:
                old = max(0, (length - formats.AGE_MIDDLE) // formats.AGE_BLOCK) * formats.AGE_BLOCK
                aged = max(0, (length - formats.AGE_RECENT) // formats.AGE_BLOCK) * formats.AGE_BLOCK
                middle = layer.middle
                regions = [(old, layer.packed), (aged - old, middle), (length - aged, layer.full)]
                k, v = layer.packed if length >= formats.AGE_MIDDLE else middle if length >= formats.AGE_RECENT else layer.full
            lk = sum(n * widths[0] for n, widths in regions)
            lv = sum(n * widths[1] for n, widths in regions)
            key += lk
            value += lv
            if not layer.limit or tokens < layer.limit:
                delta_k += k
                delta_v += v
            if layer.kind == "sliding":
                local += lk + lv
            else:
                full += lk + lv
        ck, cv = (n * self.source_tokens for n in self.cross)
        return dict(bytes=key + value + (self.fixed or 0) + ck + cv if self.known else None,
                    key_bytes=key + ck, value_bytes=value + cv, full_bytes=full, sliding_bytes=local,
                    cross_key_bytes=ck, cross_value_bytes=cv, growth_k=delta_k, growth_v=delta_v)

    def peak(self, tokens):
        total = self.sizes(tokens)["bytes"]
        if total is None or self.start is None or tokens < self.start:
            return total
        if self.selected.codec in ("kv800", "age"):
            # Chunked prefill materializes one layer's dense K and V. Resident
            # cache totals describe the packed state retained after attention.
            dense = max((tokens * sum(layer.full) for layer in self.layers
                         if layer.format == self.selected.id), default=0)
            return total + dense
        if self.start <= 0:
            return total
        # A deferred conversion may keep an old cache and its packed replacement alive for one prefill chunk.
        edge = min(tokens, self.start + 511)
        extra = max((sum(layer.full) * min(edge, layer.limit or edge)
                     for layer in self.layers if layer.full != layer.packed), default=0)
        return max(total, self.sizes(edge)["bytes"] + extra)


def model_from_config(c):
    heads = c.get("num_attention_heads") or c.get("n_head") or c.get("decoder_attention_heads") or c.get("num_heads")
    hidden = c.get("hidden_size") or c.get("n_embd") or c.get("d_model")
    return dict(config=c, family=c.get("model_type") or "", hidden=hidden, heads=heads,
                layers=c.get("num_hidden_layers") or c.get("n_layer") or c.get("decoder_layers")
                or c.get("num_decoder_layers") or c.get("num_layers"),
                kv_heads=c.get("num_key_value_heads") or c.get("n_head_kv") or heads,
                head_dim=c.get("head_dim") or c.get("d_kv") or (hidden // heads if hidden and heads else None))


def layout(model, backend, dtype, kv, source_tokens=0):
    c = model.get("config", {})
    gg = model.get("gguf") or {}
    family = str(model.get("family") or "").lower()
    count = int(model.get("layers") or 0)
    kinds = _layer_types(c, count, family)
    window = int(c.get("sliding_window") or c.get("sliding_window_size") or model.get("sliding_window") or 0)
    if gg.get("arch") and window and not c.get("layer_types"):
        pattern = gg.get(f"{gg['arch']}.attention.sliding_window_pattern")
        if isinstance(pattern, list) and len(pattern) == count:
            kinds = ["sliding" if x else "full" for x in pattern]
        elif isinstance(pattern, int) and pattern > 0:
            kinds = ["full" if (i + 1) % pattern == 0 else "sliding" for i in range(count)]
    encoder = bool(c.get("is_encoder_decoder") or model.get("raw_config", {}).get("is_encoder_decoder")
                   or family in ("t5", "mt5", "bart", "whisper", "t5gemma", "t5gemma2"))
    latent, rope = c.get("kv_lora_rank"), c.get("qk_rope_head_dim")
    mla = bool(latent and rope and backend not in formats.GGUF)
    dim = model.get("head_dim")
    heads = model.get("kv_heads")
    base = ((1, latent, rope) if mla else
            (heads, c.get("k_head_dim") or c.get("key_length") or dim,
             c.get("v_head_dim") or c.get("value_length") or dim))
    if isinstance(heads, list) and len(heads) == count:
        kinds = [k if k == "none" else ("fixed" if heads[i] == 0 else k) for i, k in enumerate(kinds)]
    shared = max(0, int(c.get("num_kv_shared_layers") or 0))
    if shared and family.startswith("gemma4"):
        kinds[max(0, count - shared):] = ["shared"] * min(count, shared)
    lo = max(0, int(c.get("n_input_layers") or 0))
    rec = max(0, int(c.get("n_recurrent_layers") or 0))
    loops = max(1, int(c.get("n_recurrent_loops") or 1))
    hi = min(count, lo + rec)
    per_loop = str(c.get("recurrent_kv_cache_mode") or "per_loop").lower() == "per_loop"
    slots = []
    for orig_i, kind in enumerate(kinds):
        if kind in ("none", "shared"):
            continue
        if rec > 0 and loops > 1 and lo <= orig_i < hi:
            if per_loop:
                for _ in range(loops):
                    slots.append((orig_i, kind))
            else:
                # last_loop rewinds recurrent offsets across passes, so sliding layers require full KV.
                slots.append((orig_i, "full" if kind == "sliding" else kind))
        else:
            slots.append((orig_i, kind))
    slot_kinds = [k for _, k in slots]
    selected = formats.resolve(backend, kv)
    if (encoder or backend == "torch-cuda" and kv.host_offload or selected.codec == "kv800"
            and (kv.window or not formats.kv800_supported(model))):
        selected = formats.FULL
    dynamic = backend in formats.DYNAMIC
    requested_window = max(8, kv.window) if kv.window and dynamic else 0
    fixed_count = slot_kinds.count("fixed")
    fixed_each = recurrent_bytes(c, dtype, family) if fixed_count else 0
    fixed = fixed_count * fixed_each if fixed_each is not None else None
    kv_slots = [(slot_idx, orig_i, k) for slot_idx, (orig_i, k) in enumerate(slots) if k in ("full", "sliding")]
    n = formats.boundary_count(kv) if dynamic and (backend != "mlx-vlm" or selected.codec == "turbo-fused") else 0
    protected = {slot_idx for slot_idx, _, _ in (kv_slots[:n] + kv_slots[-n:])} if n else set()
    layers = []
    known = bool(count)
    for slot_idx, orig_i, kind in kv_slots:
        nh, dk, dv = base
        if isinstance(nh, list):
            nh = nh[orig_i] if orig_i < len(nh) else None
        overrides = c.get("per_layer_config") or {}
        override = overrides.get(orig_i, overrides.get(str(orig_i), {})) if isinstance(overrides, dict) else {}
        if kind == "full" and not mla:
            global_dim = c.get("global_head_dim") or None
            dk, dv = global_dim or dk, global_dim or dv
            nh = c.get("num_global_key_value_heads") or nh
        if override and not mla:
            nh = override.get("num_key_value_heads", nh)
            dk, dv = override.get("head_dim", dk), override.get("head_dim", dv)
        if not all(isinstance(d, int) and d > 0 for d in (nh, dk, dv)):
            known = False
            continue
        group = kv.group if selected.codec in ("affine", "turbo", "quanto", "hqq", "age") else selected.group
        keep_full = slot_idx in protected or (kind == "sliding" and selected.codec in ("fp8", "quanto", "hqq", "velox")
                                              or kind == "sliding" and backend == "mlx-vlm")
        if selected.codec in ("velox", "age", "turbo-fused") and (requested_window or kind == "sliding"):
            keep_full = True
        if selected.codec == "kv800":
            keep_full = orig_i not in formats.KV800_GROWING
        entry = formats.FULL if keep_full else selected
        exact = formats.FULL.parts(nh, dk, dv, dtype_bytes=dtype)
        packed = entry.parts(nh, dk, dv, group=group, dtype_bytes=dtype)
        local = window if kind == "sliding" else 0
        if selected.codec == "kv800" and orig_i in formats.KV800_WINDOWS:
            local = formats.KV800_WINDOW
            kind = "sliding"
        limit = min(local, requested_window) if local and requested_window else local or requested_window
        middle = (formats.get("mlx-affine-k4-v4").parts(nh, dk, dv, group=group, dtype_bytes=dtype)
                  if entry.codec == "age" else None)
        layers.append(Layer(slot_idx, kind, limit, exact, packed, entry.id, middle))
    cross = tuple(sum(layer.full[i] for layer in layers) if encoder else 0 for i in range(2))
    start = (kv.start if selected.can_defer(backend) else 0) if selected != formats.FULL else None
    architecture = ("Encoder–decoder" if encoder else "MLA" if mla else "Recurrent" if fixed_count and not kv_slots
                    else "GQA" if model.get("heads") != heads else "MHA")
    counts = {kind: slot_kinds.count(kind) for kind in ("full", "sliding", "fixed")}
    if selected.codec == "kv800":
        counts["full"] -= len(formats.KV800_WINDOWS)
        counts["sliding"] += len(formats.KV800_WINDOWS)
    if shared:
        counts["shared"] = kinds.count("shared")
    if none_count := kinds.count("none"):
        counts["none"] = none_count
    return Layout(tuple(layers), counts, architecture, family, fixed, cross, source_tokens, window, requested_window,
                  selected, start, known)
