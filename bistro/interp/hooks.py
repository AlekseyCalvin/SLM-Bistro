"""Architecture-agnostic residual-stream access for any model the Bistro engine loads.

Block discovery works by known attribute paths first (Llama/Qwen/Gemma `model.layers`, GPT-2 `transformer.h`,
GPT-NeoX `gpt_neox.layers`, Mamba `backbone.layers`, ...) and falls back to the largest `nn.ModuleList` of
identical blocks, so remote-code and synthesized architectures resolve too. Sites follow TransformerLens naming:

    resid_pre.L  = input of block L          resid_post.L = output of block L
    mlp_out.L    = output of block L's MLP    attn_out.L   = output of block L's attention
    mlp_post.L   = MLP hidden activations (input of the down projection; TransformerLens `mlp.hook_post`)

Capture can stop the forward pass right after the deepest requested site (no wasted layers on CPU)."""
from __future__ import annotations

import contextlib
import inspect
from dataclasses import dataclass
from typing import Any, Callable, Iterable
from weakref import WeakSet

import torch
import torch.nn as nn

BLOCK_PATHS = (
    "model.layers", "model.language_model.layers", "language_model.model.layers", "model.model.layers",
    "model.text_model.layers", "transformer.h", "gpt_neox.layers", "model.decoder.layers", "decoder.layers",
    "backbone.layers", "transformer.blocks", "transformer.layers", "rwkv.blocks", "blocks", "layers", "h",
)
NORM_PATHS = (
    "model.norm", "model.language_model.norm", "language_model.model.norm", "model.model.norm", "transformer.ln_f",
    "gpt_neox.final_layer_norm", "model.final_layernorm", "model.decoder.final_layer_norm", "backbone.norm_f",
    "rwkv.ln_out", "transformer.norm_f", "norm_f", "ln_f", "norm", "final_norm",
)
MLP_NAMES = ("mlp", "feed_forward", "ffn", "mlp_block", "moe", "block_sparse_moe", "channel_mixer", "fc")
ATTN_NAMES = ("self_attn", "attn", "attention", "self_attention", "mixer", "token_mixer", "time_mixer")
SITES = ("resid_post", "resid_pre", "mlp_out", "attn_out", "mlp_post")
DOWN_NAMES = ("down_proj", "dense_4h_to_h", "c_proj", "fc2", "fc_out", "w2", "wo", "out_proj", "proj_out")


class StopForward(Exception):
    """Raised inside a capture hook to end the forward pass once every requested site has been read."""


def unwrap(model: nn.Module) -> nn.Module:
    """PEFT-wrapped models expose the original module through `get_base_model()`."""
    m = model
    for _ in range(3):
        if hasattr(m, "get_base_model") and callable(m.get_base_model):
            try:
                nm = m.get_base_model()
                if nm is m:
                    break
                m = nm
                continue
            except Exception:
                break
        break
    return m


def _get_path(root: nn.Module, path: str) -> Any:
    obj = root
    for part in path.split("."):
        if not hasattr(obj, part):
            return None
        obj = getattr(obj, part)
    return obj


@dataclass
class ModelSites:
    blocks: nn.ModuleList
    path: str
    n_layers: int
    d_model: int
    final_norm: nn.Module | None
    unembed: nn.Module | None
    embed: nn.Module | None


def _largest_block_list(model: nn.Module) -> tuple[str, nn.ModuleList] | None:
    best, best_n = None, 0
    for name, mod in model.named_modules():
        if isinstance(mod, nn.ModuleList) and len(mod) >= 2:
            kinds = {type(c).__name__ for c in mod}
            if len(kinds) > 2:
                continue
            n = sum(p.numel() for p in mod.parameters())
            if n > best_n:
                best, best_n = (name, mod), n
    return best


def _d_model(model: nn.Module, blocks: nn.ModuleList) -> int:
    cfg = getattr(model, "config", None)
    for c in (cfg, getattr(cfg, "text_config", None)):
        if c is None:
            continue
        for k in ("hidden_size", "d_model", "n_embd", "dim", "model_dim", "embed_dim"):
            v = getattr(c, k, None)
            if isinstance(v, int) and v > 0:
                return v
    emb = None
    try:
        emb = model.get_input_embeddings()
    except Exception:
        pass
    if emb is not None and getattr(emb, "weight", None) is not None:
        return int(emb.weight.shape[-1])
    return 0


def locate(model: nn.Module) -> ModelSites:
    """Find the residual blocks, final norm, and (un)embeddings of an arbitrary language model (cached)."""
    root = unwrap(model)
    cached = getattr(root, "_bistro_sites", None)
    if isinstance(cached, ModelSites):
        return cached
    found = None
    for p in BLOCK_PATHS:
        obj = _get_path(root, p)
        if isinstance(obj, nn.ModuleList) and len(obj) >= 1:
            found = (p, obj)
            break
    if found is None:
        found = _largest_block_list(root)
    if found is None:
        raise RuntimeError(f"Could not find the residual blocks of `{type(root).__name__}`.")
    path, blocks = found
    norm = None
    for p in NORM_PATHS:
        obj = _get_path(root, p)
        if isinstance(obj, nn.Module) and not isinstance(obj, nn.ModuleList) and sum(1 for _ in obj.parameters()) <= 3:
            norm = obj
            break
    unembed = embed = None
    try:
        unembed = root.get_output_embeddings()
    except Exception:
        unembed = None
    try:
        embed = root.get_input_embeddings()
    except Exception:
        embed = None
    sites = ModelSites(blocks=blocks, path=path, n_layers=len(blocks), d_model=_d_model(root, blocks),
                       final_norm=norm, unembed=unembed, embed=embed)
    try:
        object.__setattr__(root, "_bistro_sites", sites)
    except Exception:
        pass
    return sites


def first_tensor(out: Any) -> torch.Tensor | None:
    if isinstance(out, torch.Tensor):
        return out
    if isinstance(out, (tuple, list)) and out:
        return first_tensor(out[0])
    for k in ("last_hidden_state", "hidden_states"):
        v = getattr(out, k, None)
        if isinstance(v, torch.Tensor):
            return v
    return None


def replace_first(out: Any, new: torch.Tensor) -> Any:
    if isinstance(out, torch.Tensor):
        return new
    if isinstance(out, tuple) and out:
        return (replace_first(out[0], new),) + tuple(out[1:])
    if isinstance(out, list) and out:
        return [replace_first(out[0], new)] + list(out[1:])
    if hasattr(out, "last_hidden_state"):
        out.last_hidden_state = new
    return out


def _child(block: nn.Module, names: Iterable[str]) -> nn.Module | None:
    for n in names:
        m = getattr(block, n, None)
        if isinstance(m, nn.Module):
            return m
    return None


def parse_site(spec: str) -> tuple[str, int]:
    """`resid_post.6`, `blocks.6.hook_resid_post`, `model.layers.6`, or `layers.6` → ('resid_post', 6)."""
    s = (spec or "").strip()
    import re

    m = re.search(r"(\d+)", s)
    layer = int(m.group(1)) if m else 0
    low = s.lower()
    if "mlp_post" in low or "mlp.hook_post" in low or "hook_mlp_post" in low or "mlp.act" in low:
        site = "mlp_post"
    elif "resid_pre" in low or "hook_resid_pre" in low:
        site = "resid_pre"
    elif "mlp_out" in low or "hook_mlp_out" in low or low.endswith(".mlp"):
        site = "mlp_out"
    elif "attn_out" in low or "hook_attn_out" in low or low.endswith(".self_attn") or "hook_z" in low:
        site = "attn_out"
    else:
        site = "resid_post"
    return site, layer


def site_target(sites: ModelSites, layer: int, site: str) -> tuple[nn.Module, str]:
    """Return (module, 'out' | 'pre') whose output (or input) is the requested activation."""
    layer = max(0, min(int(layer), sites.n_layers - 1))
    block = sites.blocks[layer]
    if site == "resid_pre":
        return block, "pre"
    if site == "mlp_out":
        m = _child(block, MLP_NAMES)
        if m is not None:
            return m, "out"
    if site == "attn_out":
        m = _child(block, ATTN_NAMES)
        if m is not None:
            return m, "out"
    if site == "mlp_post":
        m = _child(block, MLP_NAMES)
        d = _child(m, DOWN_NAMES) if m is not None else None
        if d is not None:
            return d, "pre"
        raise RuntimeError(f"No MLP down projection found in block {layer} for site mlp_post.")
    return block, "out"


def _pre_tensor(args: tuple, kwargs: dict) -> torch.Tensor | None:
    if args and isinstance(args[0], torch.Tensor):
        return args[0]
    for k in ("hidden_states", "x", "hidden_state", "input"):
        v = kwargs.get(k)
        if isinstance(v, torch.Tensor):
            return v
    return None


class HookSet:
    """A group of forward hooks that is always removed together (context manager or explicit `.remove()`)."""

    def __init__(self):
        self.handles: list[Any] = []
        self.models = WeakSet()

    def add(self, h):
        self.handles.append(h)

    def watch(self, model):
        """Expose the lifetime of activation reads/edits to local execution kernels."""
        if model not in self.models:
            self.models.add(model)
            model._bistro_interp_hooks = getattr(model, "_bistro_interp_hooks", 0) + 1

    def remove(self):
        for h in self.handles:
            try:
                h.remove()
            except Exception:
                pass
        self.handles = []
        for model in self.models:
            model._bistro_interp_hooks -= 1
        self.models.clear()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.remove()
        return False


def add_edit_hook(model: nn.Module, layer: int, site: str, fn: Callable[[torch.Tensor], torch.Tensor], hs: HookSet | None = None) -> HookSet:
    """Register `fn(h[B,T,d]) -> h'` at a site; returns the HookSet holding the handle."""
    hs = hs or HookSet()
    sites = locate(model)
    mod, kind = site_target(sites, layer, site)
    if kind == "pre":
        def pre_hook(module, args, kwargs):
            h = _pre_tensor(args, kwargs)
            if h is None:
                return None
            new = fn(h)
            if args and isinstance(args[0], torch.Tensor):
                return (new,) + tuple(args[1:]), kwargs
            for k in ("hidden_states", "x", "hidden_state", "input"):
                if isinstance(kwargs.get(k), torch.Tensor):
                    kwargs = dict(kwargs)
                    kwargs[k] = new
                    break
            return args, kwargs

        hs.add(mod.register_forward_pre_hook(pre_hook, with_kwargs=True))
    else:
        def out_hook(module, args, out):
            h = first_tensor(out)
            if h is None:
                return out
            return replace_first(out, fn(h))

        hs.add(mod.register_forward_hook(out_hook))
    hs.watch(unwrap(model))
    return hs


def model_inputs(model: nn.Module, tok: Any, texts: list[str], max_len: int = 128, add_special: bool = True) -> dict[str, torch.Tensor]:
    """Right-padded batch on the model's device; drops kwargs the forward signature rejects."""
    if getattr(tok, "pad_token", None) is None and getattr(tok, "eos_token", None) is not None:
        try:
            tok.pad_token = tok.eos_token
        except Exception:
            pass
    side = getattr(tok, "padding_side", "right")
    try:
        tok.padding_side = "right"
    except Exception:
        pass
    try:
        enc = tok(texts, return_tensors="pt", padding=True, truncation=True, max_length=int(max_len), add_special_tokens=add_special)
    finally:
        try:
            tok.padding_side = side
        except Exception:
            pass
    dev = next(unwrap(model).parameters()).device
    out = {k: v.to(dev) for k, v in enc.items() if isinstance(v, torch.Tensor)}
    try:
        params = inspect.signature(unwrap(model).forward).parameters
        if not any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()):
            out = {k: v for k, v in out.items() if k in params}
    except Exception:
        pass
    out.pop("token_type_ids", None)
    return out


def forward_quiet(model: nn.Module, inputs: dict[str, torch.Tensor]) -> Any:
    """One no-grad forward pass that tolerates custom models rejecting `attention_mask` / `use_cache`."""
    m = unwrap(model)
    tries = [dict(inputs, use_cache=False), dict(inputs), {"input_ids": inputs["input_ids"]}]
    last = None
    for kw in tries:
        try:
            return m(**kw)
        except StopForward:
            raise
        except TypeError as e:
            last = e
            continue
    if last is not None:
        raise last
    return None


@torch.no_grad()
def capture(
    model: nn.Module,
    tok: Any,
    texts: list[str],
    specs: list[tuple[str, int]],
    max_len: int = 128,
    stop_early: bool = True,
    add_special: bool = True,
) -> tuple[dict[tuple[str, int], torch.Tensor], torch.Tensor, torch.Tensor]:
    """Run `texts` once and return ({(site, layer): float32 [B, T, d]}, input_ids [B, T], attention_mask [B, T])."""
    sites = locate(model)
    inputs = model_inputs(model, tok, texts, max_len=max_len, add_special=add_special)
    got: dict[tuple[str, int], torch.Tensor] = {}
    want = {(s, max(0, min(int(l), sites.n_layers - 1))) for s, l in specs}
    deepest = max(l for _, l in want) if want else 0
    hs = HookSet()

    def make(key, kind):
        def rec(h):
            got[key] = h.detach().float()
            if stop_early and len(got) == len(want) and key[1] == deepest:
                raise StopForward()
            return h
        return rec

    for key in want:
        mod, kind = site_target(sites, key[1], key[0])
        add_edit_hook(model, key[1], key[0], make(key, kind), hs)
    try:
        forward_quiet(model, inputs)
    except StopForward:
        pass
    finally:
        hs.remove()
    ids = inputs["input_ids"]
    mask = inputs.get("attention_mask", torch.ones_like(ids))
    return got, ids, mask


def resid_to_logits(model: nn.Module, h: torch.Tensor) -> torch.Tensor | None:
    """Logit lens: final norm then unembedding (float32)."""
    sites = locate(model)
    if sites.unembed is None or getattr(sites.unembed, "weight", None) is None:
        return None
    x = h
    w = sites.unembed.weight
    if sites.final_norm is not None:
        try:
            x = sites.final_norm(h.to(next(sites.final_norm.parameters()).dtype))
        except Exception:
            x = h
    return torch.nn.functional.linear(x.float(), w.float(), None)


def unembed_matrix(model: nn.Module) -> torch.Tensor | None:
    """W_U as float32 [V, d] (folding the final norm's gain when it has one)."""
    sites = locate(model)
    w = getattr(sites.unembed, "weight", None)
    if callable(w) and not isinstance(w, torch.Tensor):  # fbgemm dynamic Linear: weight() unpacks
        w = w()
    if w is None:
        return None
    w = (w.dequantize() if w.is_quantized else w).detach().float()
    g = getattr(sites.final_norm, "weight", None) if sites.final_norm is not None else None
    if isinstance(g, torch.Tensor) and g.ndim == 1 and g.shape[0] == w.shape[1]:
        w = w * g.detach().float().unsqueeze(0)
    return w


@contextlib.contextmanager
def no_hooks_leak(model: nn.Module):
    """Snapshot the number of forward hooks on every block and drop any added inside the block on exit."""
    sites = locate(model)
    before = [dict(b._forward_hooks) for b in sites.blocks]
    try:
        yield
    finally:
        for b, h in zip(sites.blocks, before):
            for k in list(b._forward_hooks.keys()):
                if k not in h:
                    b._forward_hooks.pop(k, None)
