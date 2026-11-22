"""Prompt (KV) cache in two tiers, after oMLX (`omlx/cache/paged_ssd_cache.py`) and mlx-lm's `LRUPromptCache`:

  hot  · live cache objects in RAM, LRU under a byte budget (handed out as deep copies, as mlx-lm does)
  cold · one `save_prompt_cache` safetensors file per entry on disk, LRU under a byte budget; written through
         from the hot tier via temp file + fsync + rename, indexed in index.json, so entries survive restarts

Matching follows mlx-lm: an entry whose tokens are a prefix of the new prompt is reused as is; for trimmable caches
(plain / quantized / rotating-below-capacity KV) a longer entry is trimmed back to the common prefix, and an entry is
dropped once a longer trimmable entry covers it. Recurrent or full rotating caches cannot be trimmed, so they are
reused only on an exact prefix (the engine also snapshots them at the end of the prompt). At least one prompt token
is always left to feed, since decoding needs its logits. Entries carry a signature (model files, quantization, dtype,
adapters, KV format): a file never feeds a model it was not made by.

All calls run on the MLX executor thread (MLX arrays are not shared across threads here)."""
from __future__ import annotations

import copy
import gzip
import hashlib
import json
import os
import shutil
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import headroom, paths

MB = 1 << 20


def signature(**parts) -> str:
    return hashlib.sha1(json.dumps(parts, sort_keys=True, default=str).encode()).hexdigest()[:16]


def _lcp(a: np.ndarray, b: np.ndarray) -> int:
    n = min(len(a), len(b))
    if n == 0:
        return 0
    neq = np.nonzero(a[:n] != b[:n])[0]
    return int(neq[0]) if len(neq) else n


def _compact(cache: list) -> list:
    """KVCache / QuantizedKVCache keep buffers preallocated in 256-token steps and `state` returns them whole
    (mlx-lm 0.32), so a 100-token prompt would be stored as 256. Copy each layer down to its `offset`."""
    import mlx.core as mx

    out, arrs = [], []
    for c in cache:
        k, off = getattr(c, "keys", None), getattr(c, "offset", None)
        name = type(c).__name__
        if name in ("KVCache", "QuantizedKVCache") and k is not None and isinstance(off, int):
            first = k[0] if isinstance(k, tuple) else k
            if first.shape[2] > off:
                n = copy.copy(c)
                cut = lambda x: mx.contiguous(x[..., :off, :])  # noqa: E731
                n.keys = tuple(cut(x) for x in c.keys) if isinstance(c.keys, tuple) else cut(c.keys)
                n.values = tuple(cut(x) for x in c.values) if isinstance(c.values, tuple) else cut(c.values)
                arrs += list(n.keys if isinstance(n.keys, tuple) else [n.keys])
                arrs += list(n.values if isinstance(n.values, tuple) else [n.values])
                out.append(n)
                continue
        out.append(c)
    if arrs:
        mx.eval(arrs)
    return out


@dataclass
class Entry:
    key: str
    tokens: np.ndarray
    trimmable: bool
    nbytes: int
    last: float = field(default_factory=time.time)
    cache: list | None = None          # hot copy (None once demoted)
    on_disk: bool = False
    disk_size: int = 0
    codec: str = "off"


class KVTiers:
    def __init__(self):
        self.enabled = True
        self.hot_cap = 256 * MB
        self.cold_cap = 2048 * MB
        self.write_through = True
        self.codec = "off"
        self.resident_tokens = None
        self._sig: dict[str, dict[str, Entry]] = {}
        self._loaded: set[str] = set()
        self.last = {"tier": "off", "reused": 0, "load_s": 0.0, "save_s": 0.0}

    # ── layout ──
    def _dir(self, sig: str) -> Path:
        d = paths.tier_dir("kv") / sig
        d.mkdir(parents=True, exist_ok=True)
        return d

    def _index_path(self, sig: str) -> Path:
        return self._dir(sig) / "index.json"

    def _cache_path(self, sig, key, codec="off"):
        return self._dir(sig) / (f"{key}.safetensors" + (".gz" if codec == "gzip" else ""))

    def _load_index(self, sig: str):
        if sig in self._loaded:
            return
        self._loaded.add(sig)
        ents = self._sig.setdefault(sig, {})
        try:
            idx = json.loads(self._index_path(sig).read_text())
        except Exception:
            return
        for k, e in idx.items():
            codec = e.get("codec", "off")
            f = self._cache_path(sig, k, codec)
            if f.exists() and k not in ents:
                ents[k] = Entry(k, np.asarray(e["tokens"], dtype=np.int32), bool(e["trim"]), int(e["nbytes"]),
                                float(e.get("last", 0)), None, True, paths.real_bytes(f), codec)

    def _write_index(self, sig: str):
        ents = self._sig.get(sig, {})
        idx = {k: {"tokens": e.tokens.tolist(), "trim": e.trimmable, "nbytes": e.nbytes, "last": e.last, "codec": e.codec}
               for k, e in ents.items() if e.on_disk}
        p = self._index_path(sig)
        tmp = p.with_suffix(".tmp")
        tmp.write_text(json.dumps(idx))
        os.replace(tmp, p)

    # ── accounting ──
    def hot_bytes(self) -> int:
        return sum(e.nbytes for es in self._sig.values() for e in es.values() if e.cache is not None)

    def cold_bytes(self) -> int:
        return sum(e.disk_size for es in self._sig.values() for e in es.values() if e.on_disk)

    def stats(self) -> str:
        n_hot = sum(1 for es in self._sig.values() for e in es.values() if e.cache is not None)
        n_cold = sum(1 for es in self._sig.values() for e in es.values() if e.on_disk)
        return (f"hot {n_hot} · {self.hot_bytes() / MB:.0f}/{self.hot_cap / MB:.0f} MB · "
                f"cold {n_cold} · {self.cold_bytes() / MB:.0f}/{self.cold_cap / MB:.0f} MB @ {paths.tier_dir('kv')}")

    def drop_hot(self, keep_sig: str | None = None):
        for sig, es in self._sig.items():
            if sig == keep_sig:
                continue
            for e in es.values():
                e.cache = None

    def _forget(self, sig: str, e: Entry):
        self._sig[sig].pop(e.key, None)
        if e.on_disk:
            self._cache_path(sig, e.key, e.codec).unlink(missing_ok=True)

    def _enforce(self, sig: str):
        hot = sorted((e for es in self._sig.values() for e in es.values() if e.cache is not None), key=lambda e: e.last)
        while hot and self.hot_bytes() > self.hot_cap:
            hot.pop(0).cache = None
        allc = sorted(((s, e) for s, es in self._sig.items() for e in es.values() if e.on_disk), key=lambda t: t[1].last)
        changed = set()
        while allc and self.cold_bytes() > self.cold_cap:
            s, e = allc.pop(0)
            e.on_disk = False
            self._cache_path(s, e.key, e.codec).unlink(missing_ok=True)
            if e.cache is None:
                self._sig[s].pop(e.key, None)
            changed.add(s)
        for s in changed | ({sig} if self.cold_cap else set()):
            self._write_index(s)

    def _prefix_pages(self, sig):
        from .engine.kv_store import PrefixPages
        return PrefixPages("mlx", sig, max(0, self.cold_cap - self.cold_bytes()))

    def _restore_pages(self, sig, tokens, minimum):
        if not self.cold_cap:
            return None, 0
        from .engine.mlx_cache import PackedMLXCache, register_cache_type
        from mlx_lm.models.cache import load_prompt_cache

        hits = self._prefix_pages(sig).match(tokens)
        if not hits or hits[-1][0] <= minimum:
            return None, 0
        register_cache_type()
        merged, last = None, 0
        for n, path in hits:
            try:
                page = load_prompt_cache(str(path))
                if not page or any(type(c) is not PackedMLXCache or not c.is_trimmable() or c.offset != n - last for c in page):
                    break
                if merged is None:
                    merged = page
                else:
                    if len(merged) != len(page):
                        break
                    # Merge copies so a corrupt page does not leave unequal layer offsets.
                    next_cache = [copy.copy(c) for c in merged]
                    for model_layer, new in zip(next_cache, page):
                        model_layer.append_prefix_page(new)
                    merged = next_cache
                last = n
            except (OSError, ValueError, RuntimeError, KeyError):
                break
        return merged, last

    def _save_pages(self, sig, tokens, cache):
        from .engine.kv_store import PAGE_TOKENS, prefix_keys
        from .engine.mlx_cache import PackedMLXCache
        from mlx_lm.models.cache import save_prompt_cache

        if len(tokens) < PAGE_TOKENS or not cache or not all(
                type(c) is PackedMLXCache and c.is_trimmable() and c.converted and not c.start for c in cache):
            return False
        store = self._prefix_pages(sig)
        if not store.budget:
            return False
        used = 0
        for end, key in prefix_keys(sig, tokens):
            existing = store.root / f"{key}.safetensors"
            if existing.is_file():
                used += existing.stat().st_size
                continue
            piece = [c.prefix_page(end - PAGE_TOKENS, end) for c in cache]
            size = sum(c.nbytes for c in piece) + 4096
            used += size
            if used > store.budget:
                break
            store.put(key, size, lambda path: save_prompt_cache(str(path), piece))
        return True

    # ── API ──
    def fetch(self, sig: str, tokens: list[int]):
        """(cache or None, n_tokens_reused, tier) for a prompt; the cache is the caller's to mutate."""
        from mlx_lm.models.cache import load_prompt_cache, trim_prompt_cache

        self.last = {"tier": "miss", "reused": 0, "load_s": 0.0, "save_s": self.last.get("save_s", 0.0)}
        if not self.enabled or not paths.settings().get("kv_prefix_reuse", True) or len(tokens) < 2:
            return None, 0, "off"
        if self.cold_cap:
            self._load_index(sig)
        t = np.asarray(tokens, dtype=np.int32)
        best, best_n = None, 0
        for e in self._sig.get(sig, {}).values():
            n = _lcp(e.tokens, t)
            if n == len(e.tokens) and n < len(t):
                use = n                                  # shorter entry: reuse whole
            elif e.trimmable:
                use = min(n, len(t) - 1)                 # trim a longer (or exact) entry back
            else:
                use = 0
            if use > best_n or (use == best_n and use and e.cache is not None and best is not None and best.cache is None):
                best, best_n = e, use
        t0 = time.perf_counter()
        paged, paged_n = self._restore_pages(sig, tokens, best_n)
        if paged_n > best_n:
            self.last.update(tier="cold", reused=paged_n, load_s=time.perf_counter() - t0)
            for layer in paged:
                layer.resident_tokens = self.resident_tokens
            return paged, paged_n, "cold"
        if best is None or best_n == 0:
            return None, 0, "miss"
        if best.cache is not None:
            cache, tier = copy.deepcopy(best.cache), "hot"
        else:
            final = self._cache_path(sig, best.key, best.codec)
            try:
                if best.codec == "gzip":
                    import mlx.core as mx
                    with tempfile.TemporaryDirectory(dir=final.parent, prefix=".kv-read-") as temp:
                        unpacked = Path(temp) / "cache.safetensors"
                        with gzip.open(final, "rb") as inp, unpacked.open("wb") as out:
                            shutil.copyfileobj(inp, out, length=1 << 20)
                        cache = load_prompt_cache(str(unpacked))
                        for layer in cache:
                            mx.eval(layer.state)
                else:
                    cache = load_prompt_cache(str(final))
            except (OSError, ValueError, RuntimeError, EOFError):
                self._forget(sig, best)
                self._write_index(sig)
                return None, 0, "miss"
            tier = "cold"
        for layer in cache:
            if hasattr(layer, "resident_tokens"):
                layer.resident_tokens = self.resident_tokens if not layer.window else None
        excess = len(best.tokens) - best_n
        if excess > 0:
            trim_prompt_cache(cache, excess)
        best.last = time.time()
        self.last.update(tier=tier, reused=best_n, load_s=time.perf_counter() - t0)
        return cache, best_n, tier

    def insert(self, sig: str, tokens: list[int], cache: list, copy_cache: bool = False):
        """Keep `cache` (covering exactly `tokens`) hot and write it through to disk."""
        from mlx_lm.models.cache import can_trim_prompt_cache, save_prompt_cache

        if not self.enabled or not paths.settings().get("kv_prefix_reuse", True) or len(tokens) < 2:
            return
        if self.cold_cap:
            self._load_index(sig)
        if any(getattr(c, "spilled", None) for c in cache):
            # A turn owns its scratch files. Persisting a snapshot that references them would be lossy.
            return
        ents = self._sig.setdefault(sig, {})
        t = np.asarray(tokens, dtype=np.int32)
        key = hashlib.sha1(t.tobytes()).hexdigest()[:20]
        trim = can_trim_prompt_cache(cache)
        if trim:  # a longer trimmable entry makes its prefixes redundant
            for e in list(ents.values()):
                if e.key != key and len(e.tokens) <= len(t) and _lcp(e.tokens, t) == len(e.tokens):
                    self._forget(sig, e)
        cache = _compact(copy.deepcopy(cache) if copy_cache else cache)
        nbytes = int(sum(getattr(c, "nbytes", 0) for c in cache))
        e = Entry(key, t, trim, nbytes, time.time(), cache, False)
        ents[key] = e
        paged = False
        if self.write_through and self.cold_cap:
            try:
                paged = self._save_pages(sig, tokens, cache)
            except (OSError, ValueError, RuntimeError):
                pass
        if self.write_through and not paged and nbytes <= self.cold_cap:
            t0 = time.perf_counter()
            f = self._cache_path(sig, key, self.codec)
            try:
                with tempfile.TemporaryDirectory(dir=f.parent, prefix=".kv-write-") as temp:
                    raw = Path(temp) / "cache.safetensors"
                    save_prompt_cache(str(raw), e.cache, {"bistro_sig": sig, "n_tokens": str(len(t))})
                    saved = raw
                    if self.codec == "gzip":
                        saved = raw.with_suffix(".gz")
                        with raw.open("rb") as src, gzip.open(saved, "wb", compresslevel=1) as dst:
                            shutil.copyfileobj(src, dst, length=1 << 20)
                    with saved.open("rb+") as fh:
                        os.fsync(fh.fileno())
                    saved.rename(f)
                e.on_disk, e.disk_size, e.codec = True, paths.real_bytes(f), self.codec
            except OSError:
                # Cache persistence is opportunistic. The turn completed and the RAM entry remains usable.
                pass
            self.last["save_s"] = time.perf_counter() - t0
        if nbytes > self.hot_cap or headroom.constrained():   # short on spare memory: the disk copy only
            e.cache = None
            if not e.on_disk:
                ents.pop(key, None)
        self._enforce(sig)

    def clear(self, sig: str | None = None, disk: bool = False):
        if disk:  # include signatures whose index this process has not read yet
            paged = self._prefix_pages(sig).root if sig else paths.FAST / "kv" / "pages" / "mlx"
            if paged.is_dir():
                shutil.rmtree(paged)
            root = paths.tier_dir("kv")
            for d in ([root / sig] if sig else [d for d in root.iterdir() if d.is_dir()]):
                if (d / "index.json").exists():
                    self._load_index(d.name)
        for s in list(self._sig) if sig is None else [sig]:
            for e in list(self._sig.get(s, {}).values()):
                e.cache = None
                if disk:
                    self._forget(s, e)
            if disk:
                self._write_index(s)


KV = KVTiers()
