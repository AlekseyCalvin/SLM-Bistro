"""Tensor names in one canonical form, and the selectors of the rule language.

Checkpoints name the same parts differently (`model.layers.3.self_attn.o_proj.weight`,
`model.language_model.layers.3…`, `transformer.h.3.attn.c_proj.weight`). Each name maps to a canonical path:

  layers.<i>.<rest>   a block's tensor (`self_attn` is written `attn`)
  embed               the token embedding
  head                the output head (`lm_head`)
  norm                the final norm
  other.<rest>        anything else (vision tower, projector, …)

A selector is a dotted pattern matched segment by segment against the start of a canonical path: `*` (everything),
`layers.10-13`, `layers.*.mlp`, `layers.0-5.*norm`, `layers.*.attn.o_proj`, `embed`, `head`, `norm`.
"""
from __future__ import annotations

import fnmatch
import re

_LAYER = re.compile(r"^(?:.*?\.)?(?:layers|h|blocks|layer|decoder\.layers)\.(\d+)\.(.+)$")
_EMBED = re.compile(r"(?:^|\.)(?:embed_tokens|embed_in|wte|tok_embeddings|word_embeddings|embeddings\.word_embeddings)\.weight$")
_HEAD = re.compile(r"(?:^|\.)(?:lm_head|output|embed_out)\.weight$")
_NORM = re.compile(r"^(?:model\.|transformer\.|model\.language_model\.|language_model\.model\.)?(?:norm|ln_f|final_layernorm|final_layer_norm)\.(?:weight|bias)$")
_SKIP_PREFIX = ("vision", "visual", "vision_tower", "multi_modal_projector", "audio", "mtp")


def canonical(name: str) -> str:
    """The canonical path of a checkpoint tensor name."""
    low = name
    if not any(seg in low.split(".")[:3] for seg in _SKIP_PREFIX):
        m = _LAYER.match(low)
        if m:
            rest = re.sub(r"^(self_attn|attention)\.", "attn.", m.group(2))
            return f"layers.{int(m.group(1))}.{rest}"
        if _EMBED.search(low):
            return "embed"
        if _HEAD.search(low):
            return "head"
        if _NORM.match(low):
            return "norm"
    return "other." + low


def _seg(pat: str, seg: str) -> bool:
    if pat == "*":
        return True
    m = re.fullmatch(r"(\d+)-(\d+)", pat)
    if m and seg.isdigit():
        return int(m.group(1)) <= int(seg) <= int(m.group(2))
    if pat == "self_attn":
        pat = "attn"
    return fnmatch.fnmatchcase(seg, pat)


def matches(selector: str, path: str) -> bool:
    """True when the selector picks the canonical path."""
    selector = selector.strip()
    if selector == "*":
        return True
    ps, ts = selector.split("."), path.split(".")
    if len(ps) > len(ts):
        return False
    return all(_seg(p, t) for p, t in zip(ps, ts))


def check_selector(selector: str) -> None:
    if not selector or any(not s for s in selector.split(".")):
        raise ValueError("A selector needs nonempty dotted segments")
    for seg in selector.split("."):
        m = re.fullmatch(r"(\d+)-(\d+)", seg)
        if m and int(m[1]) > int(m[2]):
            raise ValueError(f"Reversed selector range `{seg}`")
    head = selector.split(".")[0]
    if selector != "*" and head not in ("layers", "embed", "head", "norm", "other", "*"):
        raise ValueError(f"Unknown selector `{selector}`: it starts with layers, embed, head, norm, other or *")


def layer_of(path: str) -> int | None:
    m = re.match(r"^layers\.(\d+)\.", path)
    return int(m.group(1)) if m else None
