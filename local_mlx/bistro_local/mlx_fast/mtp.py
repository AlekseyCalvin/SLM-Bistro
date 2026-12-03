"""Checkpoint MTP drafting for MLX Qwen3.5/3.6-style models.

Follows `MTPLX-main/mtplx/qwen3_5_mtp_patch.py` and `mtp_patch.py` (Apache-2.0,
Copyright 2026 Youssof Altoukhi; "Powered by MTPLX",
https://github.com/youssofal/mtplx), re-expressed as a drafter object beside
Bistro's working paths instead of a subclass swap on the loaded model.

A Qwen3.5-MTP export ships one appended NextN predictor in a `mtp.*`
namespace:

    pre_fc_norm_embedding   RMSNorm on the next token's embedding
    pre_fc_norm_hidden      RMSNorm on the trunk's residual stream
    fc                      concat[e, h] (2H -> H)
    layers.0                one FULL-attention decoder block (the trunk's own
                            DecoderLayer class, built with a full-attention
                            layer index)
    norm                    RMSNorm before the shared lm_head

Its arithmetic, in the order DeepSeek's MTP spec states it: from the trunk
hidden at position `q` and the token at `q+1`, predict the token at `q+2`.
Depth 1 starts from the trunk's pre-final-norm hidden; depth `d+1` starts from
depth `d`'s own block output, which is what makes one trunk pass yield several
proposals. The head's attention cache holds the drafted positions only (as
vLLM's drafter does) and is trimmed to the accepted prefix after every verify.

Scope: this path is verified on dense Qwen3.5-shaped trunks. A MoE export
whose `mtp.*` routed experts are stored numbered (per-expert `experts.N.*`)
needs a stacker into `switch_mlp` before `_coverage`, which is not ported; such
a checkpoint is refused with the missing/extra key list rather than loaded
silently. Hybrid (GDN) trunks load and draft, but `can_speculate` refuses the
mode because mlx-lm's `ArraysCache` recurrent state cannot be rolled back
exactly (see `can_speculate`).

The trunk tap (`trunk`) swaps the final RMSNorm for identity for the duration
of one forward, so the stock layers run unchanged and the pre-norm residual
stream comes out of the model's own `__call__`; logits are recomputed from the
real norm. It is a property of `TextModel.__call__` that the final norm is the
last operation before `lm_head`, so this is branch-free across Qwen3.5/3.6
dense and MoE trunks, and is checked bit-for-bit against the stock logits.
"""
from __future__ import annotations

from pathlib import Path

import mlx.core as mx
import mlx.nn as nn

from . import bump, note

_MTP_FAMILIES = ("qwen3_5", "qwen3_6", "qwen3_next")
_NORM_SUFFIXES = (
    "self_attn.q_norm.weight",
    "self_attn.k_norm.weight",
    "input_layernorm.weight",
    "post_attention_layernorm.weight",
    "pre_fc_norm_hidden.weight",
    "pre_fc_norm_embedding.weight",
)
_FINAL_NORMS = ("norm.weight", "mtp.norm.weight")


# ── config and checkpoint ─────────────────────────────────────────────────────────────────────────────────────────

def _text_config(config: dict) -> dict:
    inner = config.get("text_config")
    return inner if isinstance(inner, dict) else config


def declares(config: dict) -> bool:
    """True for a config that declares an appended MTP predictor."""
    if not isinstance(config, dict):
        return False
    tcfg = _text_config(config)
    n = (config.get("num_nextn_predict_layers") or tcfg.get("num_nextn_predict_layers")
         or config.get("mtp_num_hidden_layers") or tcfg.get("mtp_num_hidden_layers")
         or config.get("num_mtp_layers") or tcfg.get("num_mtp_layers") or 0)
    try:
        n = int(n)
    except (TypeError, ValueError):
        n = 0
    family = str(tcfg.get("model_type") or config.get("model_type") or "").lower()
    return n > 0 and any(family.startswith(f) for f in _MTP_FAMILIES)


def install_trunk_shim(config: dict) -> bool:
    """Alias `mlx_lm.models.<type>_mtp` to the trunk module so `load_model` builds it.

    The MTP export differs from the AR export only in the top-level model type;
    the trunk is the plain family module. `mtp.*` tensors are dropped by the
    trunk's own `sanitize` and loaded by `attach` below. Idempotent.
    """
    family = str(_text_config(config).get("model_type") or config.get("model_type") or "").lower()
    if not family or not declares(config):
        return False
    import sys
    import types

    name = f"mlx_lm.models.{family}_mtp"
    if name in sys.modules:
        return True
    import importlib

    trunk = importlib.import_module(f"mlx_lm.models.{family}")
    shim = types.ModuleType(name)
    shim.Model = trunk.Model
    shim.ModelArgs = trunk.ModelArgs
    shim.TextModel = getattr(trunk, "TextModel", None)
    shim.TextModelArgs = getattr(trunk, "TextModelArgs", None)
    sys.modules[name] = shim
    note("mtp", f"trunk shim {name} -> mlx_lm.models.{family}")
    return True


def _strip(key: str) -> str | None:
    k = str(key)
    if "mtp." not in k:
        return None
    return k[k.index("mtp.") + len("mtp."):]


def read_weights(path, config: dict) -> dict:
    """Map every `mtp.*` tensor in a local folder (or one safetensors file)."""
    root = Path(path)
    files = [root] if root.is_file() else sorted(root.glob("*.safetensors"))
    out: dict[str, mx.array] = {}
    for f in files:
        try:
            tensors = mx.load(str(f))
        except Exception:
            continue
        for key, value in tensors.items():
            local = _strip(key)
            if local is not None:
                out[local] = value
    return _shift_delta_norms(out)


def _family_means(weights: dict, suffixes) -> list[float]:
    means = []
    for key, value in weights.items():
        if getattr(value, "ndim", None) == 1 and any(key.endswith(s) for s in suffixes):
            means.append(float(value.astype(mx.float32).mean()))
    return means


def _shift_delta_norms(weights: dict) -> dict:
    """Restore the +1 absolute convention on a delta-encoded sidecar.

    Two-signal gate from MTPLX: both the q/k norms (mean < 1.25) and the low-set
    norms (min mean < 0.5) must look delta-encoded; a sidecar missing either
    family is treated as absolute, so nothing is ever blind-shifted.
    """
    qk = _family_means(weights, ("self_attn.q_norm.weight", "self_attn.k_norm.weight"))
    low = _family_means(weights, ("input_layernorm.weight", "post_attention_layernorm.weight",
                                  "pre_fc_norm_hidden.weight", "pre_fc_norm_embedding.weight"))
    if not qk or not low or not (max(qk) < 1.25 and min(low) < 0.5):
        return weights
    note("mtp", "MTP norm gains are delta-encoded; restored the +1.0 convention")
    shifted = {}
    for key, value in weights.items():
        if getattr(value, "ndim", None) == 1 and (any(key.endswith(s) for s in _NORM_SUFFIXES)
                                                  or any(key.endswith(s) for s in _FINAL_NORMS)):
            value = (value + 1.0).astype(value.dtype)
        shifted[key] = value
    return shifted


# ── model introspection ──────────────────────────────────────────────────────────────────────────────────────────

def _text_parts(model):
    text = getattr(model, "language_model", model)
    inner = getattr(text, "model", None)
    if inner is None or not hasattr(inner, "layers"):
        raise ValueError("MTP needs a Qwen3.5-style TextModel (layers + final norm)")
    return text, inner


def head_of(model):
    text, _ = _text_parts(model)
    return getattr(text, "_bistro_mtp", None)


def supports(model) -> bool:
    try:
        return head_of(model) is not None
    except Exception:
        return False


def hybrid(model) -> bool:
    """True when the trunk's cache has recurrent (non-trimmable) state."""
    try:
        cache = model.make_cache()
    except Exception:
        return True
    return any(type(c).__name__ == "ArraysCache" for c in cache)


def can_speculate(model) -> tuple[bool, str]:
    """Whether the checkpoint's attention and recurrent layers can rewind."""
    if not supports(model):
        return False, "This checkpoint has no MTP head loaded."
    if hybrid(model):
        from .dflash import recurrent_ops

        try:
            recurrent_ops(model)
        except (ImportError, NotImplementedError, ValueError) as exc:
            return False, str(exc)
    return True, ""


def recurrent_rollback(model, cache):
    """Enable GDN tape replay on a prefilled cache when this trunk needs it."""
    if not any(type(c).__name__ == "ArraysCache" for c in cache):
        return None
    from . import dflash

    dflash.recurrent_cache(model, cache, dflash.recurrent_ops(model))
    return dflash


def trunk(model, ids, cache):
    """One trunk pass: `(logits, pre_final_norm_hidden)` for the fed tokens."""
    text, inner = _text_parts(model)
    real = inner.norm
    inner.norm = lambda x: x
    try:
        hidden = inner(ids, cache=cache)
    finally:
        inner.norm = real
    normed = real(hidden)
    args = getattr(text, "args", None)
    tied = bool(getattr(args, "tie_word_embeddings", False))
    head = getattr(text, "lm_head", None)
    if tied or head is None:
        logits = inner.embed_tokens.as_linear(normed)
    else:
        logits = head(normed)
    return logits, hidden


class MTPCache:
    """Causal cache for the drafter block whose `offset` is a *global* position.

    The drafter sees only drafted tokens, but RoPE needs the real position, so
    storage is relative to `base` while `offset` stays absolute. `make_mask`
    builds the mask over the stored entries only.
    """

    def __init__(self):
        self.keys = None
        self.values = None
        self.base = 0
        self.offset = 0

    def start(self, position: int):
        if self.keys is not None:
            raise ValueError("MTP cache already started")
        self.base = self.offset = int(position)

    def update_and_fetch(self, keys, values):
        if self.keys is None:
            self.keys, self.values = keys, values
        else:
            self.keys = mx.concatenate([self.keys, keys], axis=2)
            self.values = mx.concatenate([self.values, values], axis=2)
        self.offset += int(keys.shape[2])
        return self.keys, self.values

    def trim(self, n: int) -> int:
        n = min(int(n), self.offset - self.base)
        if n > 0:
            self.offset -= n
            keep = self.offset - self.base
            if self.keys is not None:
                self.keys = mx.contiguous(self.keys[..., :keep, :])
                self.values = mx.contiguous(self.values[..., :keep, :])
        return n

    def skip(self, n: int) -> None:
        """Advance past tokens the drafter never saw (drafting was gated off)."""
        self.offset += int(n)

    def stored(self) -> int:
        return 0 if self.keys is None else int(self.keys.shape[2])

    def make_mask(self, n: int, return_array: bool = False, window_size=None):
        if n <= 1:
            return None
        from mlx_lm.models.base import create_causal_mask

        return create_causal_mask(n, offset=self.stored(), window_size=window_size)

    def size(self) -> int:
        return self.offset - self.base

    def empty(self) -> bool:
        return self.keys is None

    def is_trimmable(self) -> bool:
        return True

    @property
    def state(self):
        return self.keys, self.values, self.base, self.offset

    @state.setter
    def state(self, value):
        self.keys, self.values, self.base, self.offset = value

    @property
    def nbytes(self) -> int:
        if self.keys is None:
            return 0
        return self.keys.nbytes + self.values.nbytes


class MTPHead(nn.Module):
    """The NextN predictor, built out of the trunk's own decoder layer class."""

    def __init__(self, args, layer_cls):
        super().__init__()
        hidden = int(args.hidden_size)
        eps = float(getattr(args, "rms_norm_eps", 1e-6))
        interval = int(getattr(args, "full_attention_interval", 4) or 4)
        self.pre_fc_norm_embedding = nn.RMSNorm(hidden, eps=eps)
        self.pre_fc_norm_hidden = nn.RMSNorm(hidden, eps=eps)
        self.fc = nn.Linear(hidden * 2, hidden, bias=False)
        self.layers = [layer_cls(args=args, layer_idx=max(0, interval - 1))]
        self.norm = nn.RMSNorm(hidden, eps=eps)

class MTPDrafter:
    """Owns the head and the trunk handles, so no module tree is polluted."""

    def __init__(self, model, head):
        self.text, self.inner = _text_parts(model)
        self.head = head

    def cache(self, position: int) -> "MTPCache":
        c = MTPCache()
        c.start(position)
        return c

    def step(self, hidden, token_ids, cache):
        """`(logits, block_hidden)` for one draft depth; writes one cache entry."""
        e = self.head.pre_fc_norm_embedding(self.inner.embed_tokens(token_ids))
        h = self.head.pre_fc_norm_hidden(hidden)
        mixed = self.head.fc(mx.concatenate([e, h], axis=-1))
        from mlx_lm.models.base import create_attention_mask

        mask = create_attention_mask(mixed, cache)
        out = self.head.layers[0](mixed, mask=mask, cache=cache)
        normed = self.head.norm(out)
        lm = getattr(self.text, "lm_head", None)
        tied = bool(getattr(self.text.args, "tie_word_embeddings", False))
        logits = self.inner.embed_tokens.as_linear(normed) if (lm is None or tied) else lm(normed)
        bump("mtp", "draft_step")
        return logits, out


def build_head(model):
    text, inner = _text_parts(model)
    args = getattr(text, "args", None)
    if args is None:
        raise ValueError("MTP needs the TextModel's args (hidden size, norm eps, attention interval)")
    head = MTPHead(args, type(inner.layers[0]))
    return MTPDrafter(model, head)


def _quant_params(config: dict) -> dict | None:
    q = config.get("quantization") or _text_config(config).get("quantization")
    if isinstance(q, dict) and q.get("bits") and q.get("group_size"):
        return {"bits": int(q["bits"]), "group_size": int(q["group_size"]), "mode": str(q.get("mode", "affine"))}
    return None


def _coverage(head, weights: dict) -> None:
    from mlx.utils import tree_flatten

    current = tree_flatten(head.parameters(), destination={})
    supplied = dict(weights)
    extra = sorted(set(supplied) - set(current))
    missing = sorted(set(current) - set(supplied))
    mismatched = [(k, tuple(current[k].shape), tuple(supplied[k].shape))
                  for k in sorted(set(current) & set(supplied)) if tuple(current[k].shape) != tuple(supplied[k].shape)]
    if extra or missing or mismatched:
        parts = []
        if missing:
            parts.append(f"missing={missing[:8]}" + (" ..." if len(missing) > 8 else ""))
        if extra:
            parts.append(f"extra={extra[:8]}" + (" ..." if len(extra) > 8 else ""))
        if mismatched:
            parts.append("shape=" + str([f"{k}: want {w}, got {g}" for k, w, g in mismatched[:4]]))
        raise ValueError("MTP head does not match the runtime module tree: " + "; ".join(parts))


def attach(model, path, config: dict) -> dict:
    """Bind the checkpoint's MTP head to a loaded trunk. Returns a receipt."""
    if not declares(config):
        return {"attached": False, "why": "config declares no MTP predictor"}
    weights = read_weights(path, config)
    if not weights:
        return {"attached": False, "why": "no mtp.* tensors in the folder"}
    drafter = build_head(model)
    head = drafter.head
    q = _quant_params(config)
    quantized = bool(q and any(k.endswith(".scales") for k in weights))
    if quantized:
        nn.quantize(head, group_size=q["group_size"], bits=q["bits"], mode=q["mode"])
    _coverage(head, weights)
    head.load_weights(list(weights.items()), strict=True)
    mx.eval(head.parameters())
    text = drafter.text
    text._bistro_mtp = drafter
    text._bistro_mtp_meta = {"tensors": len(weights), "quantized": quantized}
    note("mtp", f"head bound ({len(weights)} tensors" + (", quantized)" if quantized else ")"))
    return {"attached": True, **text._bistro_mtp_meta}
