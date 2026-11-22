"""Per-layer packed pages for Transformers attention and the SSD prefix tier."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch
from safetensors import SafetensorError
from safetensors.torch import load_file, save_file
from transformers.cache_utils import DynamicLayer

from .kv_store import DiskPages, PAGE_TOKENS
from .torch_kv_codec import decode, encode


def _write(path, arrays):
    save_file({k: t.detach().contiguous().cpu() for k, t in arrays.items()}, str(path))


def _read(path):
    return load_file(str(path), device="cpu")


def _size(arrays):
    return sum(t.numel() * t.element_size() for t in arrays.values())


def _cut(arrays, start, end):
    return {k: t[..., start:end, :].contiguous().clone() for k, t in arrays.items()}


def _join(a, b):
    return {k: torch.cat((t, b[k]), dim=-2) for k, t in a.items()}


def _merge(group):
    return group[0] if len(group) == 1 else {k: torch.cat([a[k] for a in group], dim=-2) for k in group[0]}


@dataclass
class Page:
    start: int
    end: int
    arrays: dict | None
    path: Path | None = None
    offset: int = 0
    nbytes: int = 0
    slab: dict | None = None    # shared storage of consolidated closed pages; `arrays` are views into it
    slab_at: int = 0


class PagedLayer(DynamicLayer):
    """Store compact pages and materialize the visible K/V for the model's attention call."""

    def __init__(self, settings, disk, window=0, *, sliding=False):
        super().__init__()
        self.params = dict(settings)
        self.pages = []
        self.disk = disk
        self.window = window
        self.is_sliding = sliding
        self.record_past = False
        self.length = 0
        self.widths = ()
        self.kbits, self.vbits = settings["k_bits"], settings["v_bits"]
        self.group = settings["group"]
        self.start = settings["start"]
        self.turbo = settings["codec"] == "turbo"
        self.converted = not self.start or self.kbits == self.vbits == 16
        self.resident_tokens = settings.get("resident_tokens")
        self.online_attention = settings.get("online_attention", False)
        self.fused_decode = settings.get("fused_decode", False)
        self.fused_steps = 0

    def lazy_initialization(self, key_states, value_states):
        super().lazy_initialization(key_states, value_states)
        self.widths = (key_states.shape[-1], value_states.shape[-1])

    def activate_past_recording(self):
        self.record_past = True

    def get_seq_length(self):
        return self.length

    def get_max_length(self):
        return self.window or -1

    def get_mask_sizes(self, query_length):
        start = max(0, self.length - self.window + 1) if self.window else 0
        return self.length - start + query_length, start

    def _encode(self, key, value):
        kb, vb = (self.kbits, self.vbits) if self.converted else (16, 16)
        return {f"{side}{i}": t.detach().contiguous().clone()
                for side, parts in (
                    ("k", encode(key, kb, self.group)),
                    ("v", encode(value, vb, self.group, turbo=self.turbo and vb != 16, seed=43)))
                for i, t in enumerate(parts)}

    def _decode(self, arrays, shape):
        keys = [arrays[f"k{i}"] for i in range(3) if f"k{i}" in arrays]
        values = [arrays[f"v{i}"] for i in range(3) if f"v{i}" in arrays]
        # The first cold prefix inherits device and dtype from the next attention write.
        keys = [t.to(self.device) for t in keys]
        values = [t.to(self.device) for t in values]
        return (decode(keys, shape[0], self.kbits, self.group),
                decode(values, shape[1], self.vbits, self.group, turbo=self.turbo and len(values) > 1, seed=43))

    def _page_arrays(self, page, next_path=None):
        if page.arrays is not None:
            return page.arrays
        data = self.disk.read_page(page.path, page.nbytes, next_path)
        end = page.offset + page.end - page.start
        return {k: t[..., page.offset:end, :] for k, t in data.items()}

    def _append(self, start, end, arrays):
        if self.pages and self.pages[-1].arrays is not None and self.pages[-1].start // PAGE_TOKENS == start // PAGE_TOKENS:
            last = self.pages[-1]
            last.arrays = _join(last.arrays, arrays)
            last.end, last.slab = end, None
        else:
            self.pages.append(Page(start, end, arrays))

    def _spill(self):
        if self.disk is None or self.resident_tokens is None or self.window or not self.converted:
            return
        # A page is immutable after crossing the target. Attention streams it back in order.
        overflow = max(0, self.length - max(PAGE_TOKENS, self.resident_tokens))
        cutoff = (overflow + PAGE_TOKENS - 1) // PAGE_TOKENS * PAGE_TOKENS
        for page in reversed(self.pages):
            if page.end > cutoff or page.end % PAGE_TOKENS or page.end == self.length:
                continue
            if page.arrays is None:
                break
            page.nbytes = _size(page.arrays)
            page.path = self.disk.write(page.arrays, page.nbytes)
            page.arrays, page.slab = None, None

    def _drop_before(self, start):
        while self.pages and self.pages[0].end <= start:
            self.pages.pop(0)
        if self.pages and self.pages[0].start < start:
            p = self.pages[0]
            p.arrays = _cut(p.arrays, start - p.start, p.end - p.start)
            p.start, p.slab = start, None

    def _compact(self):
        """Gather the closed resident pages into one slab that the pages view (no bytes are duplicated), so a step
        reads them as one tensor. Rebuilt when a page closes, spills or is cut: once per 256 tokens, not per step."""
        if self.window or len(self.pages) < 3:
            return
        run = [p for p in self.pages[:-1] if p.arrays is not None]
        if len(run) < 2:
            for p in run:   # a lone page keeps only its own rows
                if p.slab is not None:
                    p.arrays, p.slab = {k: t.clone() for k, t in p.arrays.items()}, None
            return
        slab = run[0].slab
        if slab is not None and run[0].slab_at == 0 and all(p.slab is slab for p in run) \
                and sum(p.end - p.start for p in run) == next(iter(slab.values())).shape[-2]:
            return
        device = getattr(self, "device", None)
        slab = {k: torch.cat([p.arrays[k].to(device) if device is not None else p.arrays[k] for p in run], dim=-2)
                for k in run[0].arrays}
        at = 0
        for p in run:
            n = p.end - p.start
            p.arrays = {k: t[..., at:at + n, :] for k, t in slab.items()}
            p.slab, p.slab_at = slab, at
            at += n

    def visible(self, start, chunk=None, raw=False):
        """Decoded K/V from `start`, in pieces of up to `chunk` tokens (None: one piece). Page codes are joined before
        decoding (slab pages as one slice), so a step costs a few kernels per piece, not a few per 256-token page.
        `raw` yields the joined codes instead of decoding them."""
        self._compact()
        pages = [p for p in self.pages if p.end > start]
        device = getattr(self, "device", None)
        group, tokens, run = [], 0, None

        def close():
            if run is not None:
                group.append({k: t[..., run[1]:run[2], :] for k, t in run[0].items()})

        for i, page in enumerate(pages):
            skip = max(0, start - page.start)
            if page.slab is not None and page.arrays is not None:
                a, b = page.slab_at + skip, page.slab_at + page.end - page.start
                if run is not None and run[0] is page.slab and run[2] == a:
                    run = (run[0], run[1], b)
                else:
                    close()
                    run = (page.slab, a, b)
            else:
                close()
                run = None
                next_path = pages[i + 1].path if i + 1 < len(pages) else None
                arrays = self._page_arrays(page, next_path)
                if skip:
                    arrays = {k: t[..., skip:, :] for k, t in arrays.items()}
                if device is not None:
                    arrays = {k: t.to(device) for k, t in arrays.items()}
                group.append(arrays)
            tokens += page.end - page.start - skip
            if chunk and tokens >= chunk:
                close()
                run = None
                yield _merge(group) if raw else self._decode(_merge(group), self.widths)
                group, tokens = [], 0
        close()
        if group:
            yield _merge(group) if raw else self._decode(_merge(group), self.widths)

    def update(self, key_states, value_states, *args, **kwargs):
        if not self.is_initialized:
            self.lazy_initialization(key_states, value_states)
        old = self.length
        self.length += key_states.shape[-2]
        start = max(0, old - self.window + 1) if self.window else 0
        # Deferred conversion takes place at a page boundary before the next attention pass.
        if not self.converted and self.length >= self.start:
            self.converted = True
            for page in self.pages:
                page.arrays, page.slab = self._encode(page.arrays["k0"], page.arrays["v0"]), None
        a = old
        while a < self.length:
            b = min((a // PAGE_TOKENS + 1) * PAGE_TOKENS, self.length)
            self._append(a, b, self._encode(key_states[..., a - old:b - old, :], value_states[..., a - old:b - old, :]))
            a = b
        self._spill()
        if self.online_attention and not self.window and any(p.path for p in self.pages):
            marker = key_states[..., -1:, :]
            marker._bistro_paged_layer = self
            return marker, value_states[..., -1:, :]
        if self.fused_decode and self.converted and not self.window and key_states.shape[:1] == (1,) \
                and key_states.shape[-2] == 1 and self.length >= FUSED_FROM and self.widths[0] == self.widths[1] \
                and self.widths[0] % self.group == 0 and not any(p.path for p in self.pages):
            # one decoded token: attention reads the codes in place (fused kernel), nothing is decoded
            marker = key_states[..., -1:, :]
            marker._bistro_fused_paged = self
            return marker, value_states[..., -1:, :]
        key, value = self.materialized(start)
        if self.window and not self.record_past:
            self._drop_before(max(0, self.length - self.window + 1))
        return key, value

    def materialized(self, start=0):
        """All visible K/V from `start`, decoded, as the attention call takes them."""
        visible = self.visible(start)
        first = next(visible)
        remaining = self.length - start
        if first[0].shape[-2] == remaining:
            return first
        key = first[0].new_empty((*first[0].shape[:-2], remaining, first[0].shape[-1]))
        value = first[1].new_empty((*first[1].shape[:-2], remaining, first[1].shape[-1]))
        offset = 0
        from itertools import chain
        for k, v in chain((first,), visible):
            end = offset + k.shape[-2]
            key[..., offset:end, :].copy_(k)
            value[..., offset:end, :].copy_(v)
            offset = end
        return key, value

    def fused_attention(self, query, attention_mask, scaling):
        """Decode-step attention straight from the affine codes (kernels/torch_kv, split-K Metal), or None when the
        step needs something the kernel does not take (a mask, several queries)."""
        if attention_mask is not None or query.shape[-2] != 1:
            return None
        from ..kernels.torch_kv import fused_affine_sdpa_torch

        codes = next(self.visible(0, raw=True))
        k, v = codes["k0"].contiguous(), codes["v0"].contiguous()
        ks, kb, vs, vb = (codes[n].to(torch.float16).contiguous() for n in ("k1", "k2", "v1", "v2"))
        out = fused_affine_sdpa_torch(query, k, ks, kb, v, vs, vb, k_bits=self.kbits, v_bits=self.vbits,
                                      group_size=self.group, seq_len_kv=k.shape[-2], is_causal=True,
                                      scale=scaling if scaling is not None else query.shape[-1] ** -.5,
                                      sparse_v_thresh=0.0)
        self.fused_steps += 1
        return out.transpose(1, 2).contiguous()

    def crop(self, tokens_to_remove):
        if tokens_to_remove > 0:
            raise ValueError("Specify a negative number of tokens to remove")
        self.length = max(0, self.length + tokens_to_remove)
        while self.pages and self.pages[-1].start >= self.length:
            self.pages.pop()
        if self.pages and self.pages[-1].end > self.length:
            p = self.pages[-1]
            if p.arrays is not None:
                p.arrays = _cut(p.arrays, 0, self.length - p.start)
            p.end, p.slab = self.length, None
        if self.window:
            self._drop_before(max(0, self.length - self.window + 1))

    def reset(self):
        self.pages.clear()
        self.length = 0
        self.converted = not self.start or self.kbits == self.vbits == 16
        super().reset()

    def _map_batch(self, fn):
        if self.disk is not None and any(p.path for p in self.pages):
            raise ValueError("Batch reordering needs a resident cache")
        for p in self.pages:
            p.arrays, p.slab = {k: fn(t) for k, t in p.arrays.items()}, None

    def reorder_cache(self, beam_idx):
        self._map_batch(lambda t: t.index_select(0, beam_idx.to(t.device)))

    def batch_select_indices(self, indices):
        self.reorder_cache(indices)

    def batch_repeat_interleave(self, repeats):
        self._map_batch(lambda t: t.repeat_interleave(repeats, dim=0))


_PAGED_SDPA = "bistro-paged-sdpa"
ONLINE_CHUNK = 4096   # tokens decoded at once when attention streams pages back from disk


# Decode steps read the affine codes in place from this length on. Qwen2.5-0.5B bf16, M3, torch 2.16, best of three
# 16-token windows: decoding the history first is about 10% faster at 4K and 8K (50.1 vs 43.7, 42.8 vs 38.1 tok/s);
# from 16K the fused kernel is 1.8-2.3x faster (32K: 11.6 vs 6.6) and allocates no decoded copy per step, which kept
# it steady while the decoded path swung between 4 and 23 tok/s under memory pressure. BISTRO_FUSED_KV_FROM overrides.
import os as _os
FUSED_FROM = int(_os.environ.get("BISTRO_FUSED_KV_FROM", "8192"))


def fused_decode_supported(fmt, model):
    """The fused affine kernel takes 2-, 4- and 8-bit codes on MPS; BISTRO_FUSED_KV=0 turns it off."""
    import os
    if os.environ.get("BISTRO_FUSED_KV", "1") == "0" or fmt.codec != "affine":
        return False
    if fmt.k_bits not in (2, 4, 8) or fmt.v_bits not in (2, 4, 8):
        return False
    try:
        if next(model.parameters()).device.type != "mps":
            return False
        from ..kernels.torch_kv import _mps_shader_available
        return bool(_mps_shader_available())
    except Exception:
        return False


def install_online_attention(model, family):
    """Configure the Transformers registry in models using its standard SDPA call."""
    if family not in ("llama", "qwen2", "qwen3", "mistral"):
        return False
    attn = getattr(model.config, "_attn_implementation", None)
    if attn in (_PAGED_SDPA, "bistro"):   # `bistro` (attention.bistro_attention) dispatches the markers itself
        return True
    if attn != "sdpa" or not hasattr(model, "set_attn_implementation"):
        return False
    from transformers.masking_utils import ALL_MASK_ATTENTION_FUNCTIONS
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

    ALL_ATTENTION_FUNCTIONS.register(_PAGED_SDPA, _paged_sdpa)
    ALL_MASK_ATTENTION_FUNCTIONS.register(_PAGED_SDPA, ALL_MASK_ATTENTION_FUNCTIONS["sdpa"])
    model.set_attn_implementation(_PAGED_SDPA)
    return model.config._attn_implementation == _PAGED_SDPA


def _paged_sdpa(module, query, key, value, attention_mask, dropout=0., scaling=None, **kw):
    from transformers.integrations.sdpa_attention import sdpa_attention_forward

    fused = getattr(key, "_bistro_fused_paged", None)
    if fused is not None:
        out = None if dropout else fused.fused_attention(query, attention_mask, scaling)
        if out is not None:
            return out, None
        key, value = fused.materialized()
        return sdpa_attention_forward(module, query, key, value, attention_mask, dropout=dropout,
                                      scaling=scaling, **kw)
    layer = getattr(key, "_bistro_paged_layer", None)
    if layer is None:
        return sdpa_attention_forward(module, query, key, value, attention_mask, dropout=dropout,
                                      scaling=scaling, **kw)
    scale = scaling if scaling is not None else query.shape[-1] ** -.5
    q = query.float() * scale
    q_start = layer.length - query.shape[-2]
    q_positions = torch.arange(q_start, layer.length, device=q.device).unsqueeze(-1)
    m = torch.full((*q.shape[:-1], 1), -torch.inf, device=q.device)
    normalizer = torch.zeros_like(m)
    acc = torch.zeros((*q.shape[:-1], layer.widths[1]), dtype=q.dtype, device=q.device)
    start = 0
    for keys, values in layer.visible(0, ONLINE_CHUNK):
        k = keys.float().repeat_interleave(q.shape[1] // keys.shape[1], dim=1)
        v = values.float().repeat_interleave(q.shape[1] // values.shape[1], dim=1)
        scores = q @ k.transpose(-1, -2)
        end = start + k.shape[-2]
        if attention_mask is not None:
            mask = attention_mask[..., start:end]
            scores = scores.masked_fill(~mask, -torch.inf) if mask.dtype == torch.bool else scores + mask
        elif getattr(module, "is_causal", True):
            scores = scores.masked_fill(q_positions < torch.arange(start, end, device=q.device), -torch.inf)
        new_max = torch.maximum(m, scores.amax(dim=-1, keepdim=True))
        safe = torch.where(torch.isfinite(new_max), new_max, 0)
        gain = (m - safe).exp()
        weights = (scores - safe).exp()
        acc = acc * gain + weights @ v
        normalizer = normalizer * gain + weights.sum(-1, keepdim=True)
        m, start = new_max, end
    return (acc / normalizer.clamp_min(1e-30)).to(query.dtype).transpose(1, 2).contiguous(), None


def disk_pages():
    return DiskPages(_write, _read)


def restore_prefix(cache, store, ids):
    hits = store.match(ids)
    if not hits:
        return 0
    # Load and validate before mutating a cache. Each page stores only immutable K/V.
    usable = 0
    for end, path in hits:
        try:
            arrays = _read(path)
            by_layer = []
            for i, layer in enumerate(cache.layers):
                prefix = f"{i}."
                parts = {k[len(prefix):]: t for k, t in arrays.items() if k.startswith(prefix)}
                if not parts or any(t.ndim != 4 or t.shape[-2] != PAGE_TOKENS for t in parts.values()):
                    raise ValueError("Invalid cache page")
                by_layer.append(parts)
        except (OSError, ValueError, RuntimeError, KeyError, SafetensorError):
            break
        for layer, arrays in zip(cache.layers, by_layer):
            layer.pages.append(Page(end - PAGE_TOKENS, end, arrays))
            layer.length = end
            layer._spill()
        usable = end
    return usable


def save_prefix(cache, store, ids):
    from .kv_store import prefix_keys

    rows = [iter(layer.pages) for layer in cache.layers]
    current = [next(pages, None) for pages in rows]
    covered = 0
    for end, key in prefix_keys(store.signature, ids):
        start = end - PAGE_TOKENS
        if any(p is None or p.start != start or p.end != end for p in current):
            break
        path = store.root / f"{key}.safetensors"
        if path.is_file():
            covered += path.stat().st_size
        else:
            arrays = {f"{i}.{k}": tensor for i, (layer, page) in enumerate(zip(cache.layers, current))
                      for k, tensor in layer._page_arrays(page).items()}
            size = _size(arrays) + 4096
            covered += size
            if covered > store.budget:
                break
            store.put(key, size, lambda target: _write(target, arrays))
        current = [next(pages, None) for pages in rows]
