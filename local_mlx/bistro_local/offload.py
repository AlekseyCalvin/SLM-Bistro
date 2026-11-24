"""Running MLX models larger than free memory: an oversize load is fitted, not refused.

- **Plan** (`plan`): weights, a KV runway and prefill activations against `headroom.room`. When everything fits,
  nothing changes. A dense model keeps as many blocks resident as fit and streams the rest; an MoE model keeps every
  block's attention, router and shared experts resident and caches its routed experts in per-layer slot tables.
- **Layer streaming** (`Streamer`): a streamed block's tensors are read with `os.preadv` straight into MLX buffers
  (unified memory, no copy) by a small thread pool, one block ahead of the GPU. Reads go through the macOS file
  cache, which keeps recently streamed blocks as reclaimable memory. The resident set is the blocks with the largest
  block influence (ShortGPT: 1 − cos(input, output) on a probe), so the resident layers alone make a usable draft.
- **Expert cache** (`Experts`), exact: each MoE layer syncs once on its router indices, loads missing experts into
  slots and runs the switch layer on slot indices. Eviction is LCP (mlx-moe: frequency × 0.25^(age / 128)). The next
  layer's router applied to this layer's input predicts its experts, which are read while the GPU works (Speculating
  Experts). A chunk that needs more experts than there are slots (prefill) runs in expert groups.
- **Drafting** (`resident_drafter`): with streamed blocks, drafts come from the resident blocks alone (streamed ones
  pass their input through); one verification pass over the streamed weights then yields several tokens
  (SpecExec / Sequoia: offloading makes verification nearly free per token). Lossless: `mlx_engine.spec_generate`
  accepts or resamples.
- **Rebalance**: between generations, blocks and expert slots move in and out of memory as headroom changes."""
from __future__ import annotations

import concurrent.futures as cf
import gc
import json
import os
import time
from dataclasses import dataclass
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx.utils import tree_flatten, tree_unflatten

from . import headroom, mlx_compat, paths
from .headroom import log_space

MB, GB = 1 << 20, 1 << 30
CHUNK = 8 << 20                     # one preadv per 8 MB, so a block's reads spread over the pool
IO = cf.ThreadPoolExecutor(max_workers=min(8, os.cpu_count() or 4), thread_name_prefix="bistro-io")   # 21 GB/s from the file cache with 8 on an M3, 16 with 4
LCP_BASE, LCP_DECAY = 0.25, 128.0   # mlx-moe's LCP constants
DRAFT_MIN_P = 0.3                   # a resident-layer draft stops at a token below this probability
PROBE = ("The history of science shows how careful measurement, open debate and simple models together explain the "
         "natural world. In 1687 Newton published the laws of motion; two centuries later Maxwell unified electricity "
         "and magnetism, and in 1905 Einstein")

_DT = {"F32": mx.float32, "F16": mx.float16, "BF16": mx.bfloat16, "U32": mx.uint32, "I32": mx.int32, "U8": mx.uint8,
       "I8": mx.int8, "U16": mx.uint16, "I16": mx.int16, "I64": mx.int64, "U64": mx.uint64, "BOOL": mx.bool_}


# ── reading tensors without mmap ───────────────────────────────────────────────────────────────────────────────

@dataclass
class Src:
    fd: int
    off: int          # absolute offset of the tensor's bytes in the file
    nbytes: int
    dtype: object
    shape: tuple


class Files:
    """Open file descriptors and safetensors headers (no tensor bytes read)."""

    def __init__(self):
        self.fds: dict[str, int] = {}

    def index(self, files) -> dict[str, Src]:
        out = {}
        for f in files:
            f = str(f)
            with open(f, "rb") as fh:
                n = int.from_bytes(fh.read(8), "little")
                hdr = json.loads(fh.read(n))
            fd = self.fds.get(f)
            if fd is None:
                fd = self.fds[f] = os.open(f, os.O_RDONLY)
            for k, t in hdr.items():
                dt = _DT.get(t.get("dtype", "")) if k != "__metadata__" else None
                if dt is not None:
                    a, b = t["data_offsets"]
                    out[k] = Src(fd, 8 + n + a, b - a, dt, tuple(t["shape"]))
        return out

    def close(self):
        for fd in self.fds.values():
            try:
                os.close(fd)
            except OSError:
                pass
        self.fds.clear()


def _pread(fd: int, mv: memoryview, off: int) -> int:
    got = 0
    while got < len(mv):
        n = os.preadv(fd, [mv[got:]], off + got)
        if n <= 0:
            raise OSError(f"short read at byte {off + got}")
        got += n
    return got


def read_async(jobs) -> list[cf.Future]:
    """jobs: (writable byte view, fd, file offset). The GIL is released during each read."""
    futs = []
    for mv, fd, off in jobs:
        for a in range(0, len(mv), CHUNK):
            futs.append(IO.submit(_pread, fd, mv[a:a + CHUNK], off + a))
    return futs


def wait(futs) -> None:
    for f in futs:
        f.result()


def buffer(shape, dtype) -> tuple[mx.array, memoryview]:
    """An evaluated MLX array and a writable byte view of its memory (Metal shared storage: the GPU sees CPU writes)."""
    a = mx.zeros(tuple(shape), dtype=dtype)
    mx.eval(a)
    mv = memoryview(a).cast("B")
    if mv.nbytes != a.nbytes or not mv.contiguous:
        raise RuntimeError("MLX returned a non-contiguous buffer")
    return a, mv


def _arrays(x) -> list:
    try:
        return [v for v in tree_flatten(x) if isinstance(v, mx.array)] if not isinstance(x, mx.array) else [x]
    except Exception:
        return []


def _flat(x) -> list:
    out = []
    for v in (x if isinstance(x, (list, tuple)) else [x]):
        if isinstance(v, mx.array):
            out.append(v)
        elif isinstance(v, (list, tuple)):
            out += _flat(v)
    return out


# ── where block weights live on disk ─────────────────────────────────────────────────────────────────────────────

def layers_of(model) -> tuple[list, str]:
    from .mlx_engine import _layers
    layers = _layers(model)
    flat = [k for k, _ in tree_flatten(model.parameters())]
    prefix = next((p for p in ("model.layers.", "layers.", "model.model.layers.", "backbone.layers.", "transformer.h.",
                               "language_model.model.layers.", "language_model.layers.") if any(k.startswith(p) for k in flat)), "model.layers.")
    return layers, prefix


def _shard_files(snap: Path) -> list[Path]:
    return [f for f in sorted(Path(snap).glob("*.safetensors")) if not f.name.startswith("._")]


def _parked(params: dict):
    """Empty placeholders of the same dtypes: the module keeps its structure, the memory goes back."""
    return tree_unflatten([(n, mx.array([], dtype=v.dtype)) for n, v in params.items()])


def _same_values(params: dict, srcs: list[tuple[str, Src]]) -> bool:
    """The in-memory (lazy) tensors equal the stored bytes: sanitize, casts and quantization change neither."""
    for n, s in srcs:
        a, mv = buffer(s.shape, s.dtype)
        wait(read_async([(mv, s.fd, s.off)]))
        if not bool(mx.array_equal(params[n], a).item()):
            return False
    return True


def block_sources(model, snap: Path, files: Files, copy_dir: Path | None, blocks: list[int], what: str = "block") \
        -> tuple[dict[int, list[tuple[str, Src]]] | None, str]:
    """Per block, (parameter name, file location) for every parameter. Straight from the checkpoint shards when keys,
    shapes, dtypes and (checked on the first block) values match; otherwise one safetensors copy per block, written
    once (each block is evaluated on its own, so a cast or on-load quantization never holds the whole model)."""
    layers, prefix = layers_of(model)
    shard = files.index(_shard_files(snap))
    out, direct = {}, True
    for i in blocks:
        params = dict(tree_flatten(layers[i].parameters()))
        srcs = []
        for n, v in params.items():
            s = shard.get(f"{prefix}{i}.{n}")
            if s is None or s.shape != tuple(v.shape) or s.dtype != v.dtype:
                direct = False
                break
            srcs.append((n, s))
        if not direct:
            break
        out[i] = srcs
    if direct and blocks and not _same_values(dict(tree_flatten(layers[blocks[0]].parameters())), out[blocks[0]]):
        direct = False
    if direct:
        return out, "checkpoint shards"
    if copy_dir is None:
        return None, ""
    need = sum(v.nbytes for i in blocks for _, v in tree_flatten(layers[i].parameters()))
    where = copy_dir
    if paths.check_budget("fast", need) and not paths.check_budget("root", need):
        where = paths.ROOT / "stream" / copy_dir.name
    where.mkdir(parents=True, exist_ok=True)
    out = {}
    for i in blocks:
        params = dict(tree_flatten(layers[i].parameters()))
        f = where / f"{what}_{i:03d}.safetensors"
        if not f.exists():
            mx.eval(list(params.values()))
            mx.save_safetensors(str(f), params)
        idx = files.index([f])
        out[i] = [(n, idx[n]) for n in params]
        layers[i].update(_parked(params))
        del params
    paths.clean_appledouble(where)
    return out, f"copies in {where}"


# ── layer streaming ──────────────────────────────────────────────────────────────────────────────────────────

class _Buf:
    __slots__ = ("arrays", "views", "tree", "block", "futs", "busy")

    def __init__(self, srcs):
        self.arrays, self.views = {}, {}
        for n, s in srcs:
            self.arrays[n], self.views[n] = buffer(s.shape, s.dtype)
        self.tree = tree_unflatten(list(self.arrays.items()))
        self.block, self.futs, self.busy = -1, [], False


_STREAM_CLS: dict[type, type] = {}


def _streamed_class(cls: type) -> type:
    """The block's own class with a call that binds a filled ring buffer, starts the next read, runs the block and
    evaluates its output and cache before the buffer can be refilled."""
    if cls in _STREAM_CLS:
        return _STREAM_CLS[cls]

    def __call__(self, *a, **k):
        S = self._bx
        if S.skip and a and isinstance(a[0], mx.array):
            return a[0]
        i = self._bx_i
        b = S.acquire(i)
        self.update(b.tree)
        S.prefetch_after(i)
        out = super(new, self).__call__(*a, **k)
        c = k.get("cache", a[2] if len(a) > 2 else None)
        extra = _arrays(getattr(c, "state", None)) if c is not None else []
        mx.eval(_arrays(out) + extra)
        if S.probe is not None and a and isinstance(a[0], mx.array) and isinstance(out, mx.array):
            x, y = a[0].astype(mx.float32), out.astype(mx.float32)
            cos = (x * y).sum(-1) / (mx.linalg.norm(x, axis=-1) * mx.linalg.norm(y, axis=-1) + 1e-6)
            S.probe[i] = float((1 - cos).mean().item())
        self.update(self._bx_empty)
        b.busy = False
        return out

    new = type(f"Streamed{cls.__name__}", (cls,), {"__call__": __call__})
    _STREAM_CLS[cls] = new
    return new


class Streamer:
    def __init__(self, model, srcs: dict[int, list[tuple[str, Src]]], depth: int):
        self.layers, self.prefix = layers_of(model)
        self.srcs, self.depth = srcs, max(0, int(depth))
        self.streamed: set[int] = set()
        self.order: list[int] = []
        self.rings: dict[tuple, list[_Buf]] = {}
        self.skip = False
        self.probe: dict[int, float] | None = None
        self.influence: dict[int, float] = {}
        self.read_bytes = 0
        self.wait_s = 0.0
        self.block_bytes = {i: sum(s.nbytes for _, s in v) for i, v in srcs.items()}

    def _layout(self, i):
        return tuple((n, s.shape, str(s.dtype)) for n, s in self.srcs[i])

    def _ring(self, i) -> list[_Buf]:
        key = self._layout(i)
        r = self.rings.get(key)
        if r is None:
            r = self.rings[key] = [_Buf(self.srcs[i]) for _ in range(self.depth + 1)]
        return r

    def ring_bytes(self) -> int:
        seen, tot = set(), 0
        for i in self.streamed:
            key = self._layout(i)
            if key not in seen:
                seen.add(key)
                tot += (self.depth + 1) * self.block_bytes[i]
        return tot

    def _fill(self, b: _Buf, i: int):
        b.block = i
        b.futs = read_async([(b.views[n], s.fd, s.off) for n, s in self.srcs[i]])
        self.read_bytes += self.block_bytes[i]

    def _free(self, ring, avoid) -> _Buf | None:
        for x in ring:
            if not x.busy and x.block not in avoid:
                wait(x.futs)   # a read still landing in this buffer must finish before it is reused
                x.futs = []
                return x
        return None

    def acquire(self, i: int) -> _Buf:
        ring = self._ring(i)
        b = next((x for x in ring if x.block == i), None)
        if b is None:
            b = self._free(ring, set()) or ring[0]
            self._fill(b, i)
        t = time.perf_counter()
        wait(b.futs)
        self.wait_s += time.perf_counter() - t
        b.futs, b.busy = [], True
        return b

    def prefetch_after(self, i: int):
        if not self.depth or i not in self.streamed:
            return
        p = self.order.index(i)
        ahead = [self.order[(p + j) % len(self.order)] for j in range(1, self.depth + 1)]
        for j in ahead:
            ring = self._ring(j)
            if any(x.block == j for x in ring):
                continue
            x = self._free(ring, set(ahead))
            if x is None:
                break
            self._fill(x, j)

    def demote(self, i: int):
        blk = self.layers[i]
        blk._bx, blk._bx_i, blk._bx_cls = self, i, type(blk)
        blk._bx_empty = tree_unflatten([(n, mx.array([], dtype=s.dtype)) for n, s in self.srcs[i]])
        blk.update(blk._bx_empty)
        blk.__class__ = _streamed_class(type(blk))
        self.streamed.add(i)
        self.order = sorted(self.streamed)
        self._ring(i)

    def promote(self, i: int):
        blk = self.layers[i]
        arrays, jobs = {}, []
        for n, s in self.srcs[i]:
            arrays[n], mv = buffer(s.shape, s.dtype)
            jobs.append((mv, s.fd, s.off))
        wait(read_async(jobs))
        blk.update(tree_unflatten(list(arrays.items())))
        blk.__class__ = blk._bx_cls
        self.streamed.discard(i)
        self.order = sorted(self.streamed)
        for r in list(self.rings):   # drop rings no streamed block uses any more
            if not any(self._layout(j) == r for j in self.streamed):
                del self.rings[r]

    def ranked(self) -> list[int]:
        """Blocks by how much they change the residual stream (largest first); the first and last always lead."""
        L = len(self.layers)
        rest = sorted((i for i in range(L) if i not in (0, L - 1)), key=lambda i: -self.influence.get(i, 0.0))
        return [0, L - 1] + rest if L > 1 else [0]

    def set_resident(self, n: int) -> tuple[list[int], list[int]]:
        keep = set(self.ranked()[:max(0, n)])
        down = [i for i in range(len(self.layers)) if i not in self.streamed and i not in keep]
        up = [i for i in sorted(self.streamed) if i in keep]
        for i in down:
            self.demote(i)
        gc.collect()
        mx.clear_cache()
        for i in up:
            self.promote(i)
        return up, down

    def stats(self) -> dict:
        return {"streamed": len(self.streamed), "stream_bytes": sum(self.block_bytes[i] for i in self.streamed),
                "read_gb": self.read_bytes / GB, "wait_s": self.wait_s}


# ── exact expert cache ────────────────────────────────────────────────────────────────────────────────────────

def _switch_types() -> tuple:
    from mlx_lm.models import switch_layers as SL
    return tuple(c for c in (getattr(SL, "SwitchGLU", None), getattr(SL, "SwitchMLP", None)) if c is not None)


_SORT_MIN: list = []


def _sort_min() -> float:
    """The pair count from which mlx-lm's switch layers sort their (token, expert) pairs and so take another matmul
    kernel (`do_sort = indices.size >= 64`); inf when the wrapped classes do not state one plainly."""
    if not _SORT_MIN:
        import inspect
        import math
        import re
        found: set[int] = set()
        try:
            for c in _switch_types():
                found |= {int(n) for n in re.findall(r"indices\.size\s*>=\s*(\d+)", inspect.getsource(c.__call__))}
        except (OSError, TypeError):
            found = set()
        _SORT_MIN.append(found.pop() if len(found) == 1 else math.inf)
    return _SORT_MIN[0]


def _projections(sw: nn.Module) -> list[nn.Module]:
    return [m for m in sw.children().values()
            if isinstance(m, nn.Module) and getattr(m, "weight", None) is not None and m.weight.ndim == 3]


def _starts(sw: nn.Module, experts: int) -> list[float]:
    """Per projection of switch layer `sw`, the pair count from which a call over a bank of `experts` weight rows
    takes MLX's batched kernel (MLX 0.32, measured 2026-11-23): mlx-lm sorts the pairs from `_sort_min()`, and a
    sorted call batches at once for plain weights (gather_mm) but only from 4 pairs per expert for quantized ones
    (gather_qmm). Below its start a call computes each pair alone. Within either kernel a pair's output does not
    depend on the call's other pairs or on the bank's size, so a cached call that takes the resident call's kernels
    gives the resident call's bits (tests/kernels/test_expert_kernels.py checks all of this on the installed MLX)."""
    from mlx_lm.models import switch_layers as SL
    quantized = getattr(SL, "QuantizedSwitchLinear", ())
    lo = max(_sort_min(), 16)
    return [max(lo, 4 * experts) if isinstance(m, quantized) else lo for m in _projections(sw)]


def _bank(sw: nn.Module) -> int:
    return int(_projections(sw)[0].weight.shape[0])


def same_kernel(sw: nn.Module, total: int, experts: int) -> bool:
    """Whether a whole call of `total` pairs on the cached bank in `sw` takes the kernels the resident call over the
    model's `experts` takes. A bank smaller or larger than the model crosses the batching start elsewhere: OLMoE at
    16 slots (2026-11-22) left the resident greedy text at token 90 when they differed."""
    if total < _sort_min():
        return True
    return [total >= t for t in _starts(sw, experts)] == [total >= t for t in _starts(sw, _bank(sw))]


_MIXED_WARNED: list = []


def exact_call(sw: nn.Module, call, xf: mx.array, rows: np.ndarray, slots: np.ndarray, total: int,
               experts: int) -> mx.array:
    """`call(x, indices)` of switch layer `sw` on some of one call's (token, expert) pairs: pair j is token row
    rows[j] of xf through bank slot slots[j]; the whole call has `total` pairs over the model's `experts`. Each
    piece runs at a size that takes the whole resident call's kernels (`_starts`): padded with copies of its first
    pair, or split. Returns the pairs' outputs in order."""
    import math
    n = len(rows)
    want = [total >= t for t in _starts(sw, experts)]
    have = _starts(sw, _bank(sw))
    lo = max([t for t, w in zip(have, want) if w], default=1)
    hi = min([t for t, w in zip(have, want) if not w], default=math.inf)
    if lo >= hi:   # projections of mixed precision over a small bank: no single call size gives every kernel
        if not _MIXED_WARNED:
            _MIXED_WARNED.append(True)
            import warnings
            warnings.warn("Expert cache: these mixed-precision experts cannot match the resident kernels exactly")
        lo, hi = 1, math.inf
    lo = int(lo)
    step = n if n < hi else int(hi) - 1
    out = []
    for i in range(0, n, step):
        r, s = rows[i:i + step], slots[i:i + step]
        m = len(r)
        if m < lo:
            r = np.concatenate([r, np.full(lo - m, r[0], dtype=r.dtype)])
            s = np.concatenate([s, np.full(lo - m, s[0], dtype=s.dtype)])
        ys = call(xf[mx.array(r)], mx.array(s.astype(np.uint32))[:, None]).reshape(len(r), -1)
        out.append(ys[:m] if len(r) > m else ys)
    return out[0] if len(out) == 1 else mx.concatenate(out)


def whole_call(sw: nn.Module, call, x: mx.array, slot_ids: np.ndarray, experts: int) -> mx.array:
    """A whole switch call through the cached bank (`slot_ids` shaped like the call's indices), on the resident
    call's kernels."""
    if same_kernel(sw, slot_ids.size, experts):
        return call(x, mx.array(slot_ids.astype(np.uint32)))
    k = slot_ids.shape[-1]
    flat = slot_ids.reshape(-1)
    ys = exact_call(sw, call, x.reshape(-1, x.shape[-1]), np.arange(flat.size) // k, flat, flat.size, experts)
    return ys.reshape(*slot_ids.shape, ys.shape[-1])


def moe_switches(model) -> dict[int, list[tuple[str, nn.Module, nn.Module]]]:
    """Per block: (path inside the block, switch module, its parent) for every routed-expert layer."""
    types = _switch_types()
    layers, _ = layers_of(model)
    out = {}
    for i, blk in enumerate(layers):
        mods = dict(blk.named_modules())
        for name, m in mods.items():
            if types and isinstance(m, types):
                parent = mods.get(name.rsplit(".", 1)[0] if "." in name else "", blk)
                out.setdefault(i, []).append((name, m, parent))
    return out


class _NestedRouter:
    """Adapter for structured MoE router modules (e.g. `bailing_hybrid.Gate` with `gate_proj`,
    `bailing_moe_v3.BailingGate` with raw 2D `weight`, or DeepSeek `MoEGate`) so both legacy
    and pooled caches get accurate router-ahead predictions."""

    def __init__(self, mod, linear=None):
        self.mod = mod
        self.linear = linear

    def __call__(self, x):
        if self.linear is not None:
            g = self.linear(x)
        else:
            w = getattr(self.mod, "weight")
            g = x.astype(mx.float32) @ w.astype(mx.float32).T
        bias = getattr(self.mod, "expert_bias", None)
        if bias is None:
            return g
        gf = g.astype(mx.float32)
        if getattr(self.mod, "score_function", "sigmoid") == "sigmoid":
            return mx.sigmoid(gf) + bias
        return mx.softmax(gf, axis=-1) + bias

    def predict_topk(self, x, k: int):
        try:
            res = self.mod(x)
            if isinstance(res, tuple) and len(res) >= 1 and isinstance(res[0], mx.array):
                inds = res[0]
                if inds.ndim >= 1 and int(inds.shape[-1]) == int(k) and inds.dtype in (
                    mx.int32, mx.uint32, mx.int64, mx.uint64,
                ):
                    return inds
        except Exception:
            pass
        return mx.argpartition(-self(x), kth=k - 1, axis=-1)[..., :k]


def _predict_topk(router, x, k: int):
    if hasattr(router, "predict_topk"):
        return router.predict_topk(x, k)
    return mx.argpartition(-router(x), kth=k - 1, axis=-1)[..., :k]


def _router(parent, E: int):
    """The parent's router with E outputs (direct Linear, nested Gate with Linear, or Gate module
    holding a raw 2D `[E, D]` weight such as `bailing_moe_v3.BailingGate`), used for router-ahead prefetch."""
    for _, m in parent.items():
        if isinstance(m, (nn.Linear, nn.QuantizedLinear)) and getattr(m, "weight", None) is not None \
                and m.weight.shape[0] == E:
            return m
    # Nested gate modules (bailing_hybrid.Gate, bailing_moe_v3.BailingGate, DeepSeek MoEGate)
    for _, m in parent.items():
        if not isinstance(m, nn.Module):
            continue
        gp = getattr(m, "gate_proj", None)
        if isinstance(gp, (nn.Linear, nn.QuantizedLinear)) and getattr(gp, "weight", None) is not None \
                and gp.weight.shape[0] == E:
            return _NestedRouter(m, gp)
        w = getattr(m, "weight", None)
        if isinstance(w, mx.array) and w.ndim == 2 and int(w.shape[0]) == E:
            return _NestedRouter(m, None)
        for _, sub in m.named_modules():
            if isinstance(sub, (nn.Linear, nn.QuantizedLinear)) and getattr(sub, "weight", None) is not None \
                    and sub.weight.shape[0] == E:
                return _NestedRouter(m, sub)
    return None


def _n_experts(d: dict) -> int:
    s = next(iter(d.values()))
    return len(s) if isinstance(s, list) else s.shape[0]


def _src_bytes(d: dict) -> int:
    return sum(sum(x.nbytes for x in s) if isinstance(s, list) else s.nbytes for s in d.values())


class Experts:
    def __init__(self, layer: int, sw: nn.Module, srcs: dict[str, Src | list[Src]], E: int, cap: int, router):
        """srcs: per parameter, one stacked [E, ...] tensor or a list of E per-expert tensors (checkpoints that store
        `experts.{e}.*` and are stacked on load)."""
        self.layer, self.E, self.cap, self.router = layer, E, cap, router
        self.srcs = srcs
        self.loc, self.row, self.rowshape, self.dt = {}, {}, {}, {}
        for n, s in srcs.items():
            if isinstance(s, list):
                self.loc[n] = [(x.fd, x.off) for x in s]
                self.row[n], self.rowshape[n], self.dt[n] = s[0].nbytes, tuple(s[0].shape), s[0].dtype
            else:
                r = s.nbytes // E
                self.loc[n] = [(s.fd, s.off + e * r) for e in range(E)]
                self.row[n], self.rowshape[n], self.dt[n] = r, tuple(s.shape[1:]), s.dtype
        self.slots, self.views = {}, {}
        for n in srcs:
            self.slots[n], self.views[n] = buffer((cap,) + self.rowshape[n], self.dt[n])
        sw.update(tree_unflatten(list(self.slots.items())))
        self.lookup = np.full(E, -1, np.int64)
        self.owner = np.full(cap, -1, np.int64)
        self.freq = np.zeros(E, np.float64)
        self.last = np.zeros(E, np.float64)
        self.step = 0
        self.pending: dict[int, tuple[int, list]] = {}
        self.k = 0
        self.ahead: list[Experts] = []    # the next layers whose experts this layer's input predicts
        self.hits = self.misses = self.prefetched = self.pf_used = 0
        self.read_bytes = 0
        self.prof: dict[str, float] | None = None

    def expert_bytes(self) -> int:
        return sum(self.row.values())

    def _settle(self, need: set, *, track_read: bool = False):
        prof = self.prof if track_read else None
        for e, (s, futs) in list(self.pending.items()):
            if prof is not None:
                t0 = time.perf_counter()
                wait(futs)
                prof["read_s"] += time.perf_counter() - t0
            else:
                wait(futs)
            if self.owner[s] == e:
                self.lookup[e] = s
                self.pf_used += e in need
            del self.pending[e]

    def _victims(self, n: int, keep: set) -> list[int]:
        busy = {s for s, _ in self.pending.values()}
        cand = [s for s in range(self.cap) if s not in busy and self.owner[s] not in keep]
        age = self.step - self.last
        pri = lambda s: -1.0 if self.owner[s] < 0 else self.freq[self.owner[s]] * LCP_BASE ** (age[self.owner[s]] / LCP_DECAY)
        return sorted(cand, key=pri)[:n]

    def _load(self, e: int, s: int) -> list:
        old = self.owner[s]
        if old >= 0:
            self.lookup[old] = -1
        self.owner[s] = e
        self.read_bytes += self.expert_bytes()
        return read_async([(self.views[n][s * r:(s + 1) * r],) + self.loc[n][e] for n, r in self.row.items()])

    def ensure(self, ids: np.ndarray, counts: np.ndarray | None = None, *, is_decode: bool = False):
        prof = self.prof if is_decode else None
        t_start = time.perf_counter() if prof is not None else 0.0
        r0 = prof["read_s"] if prof is not None else 0.0
        need = set(int(e) for e in ids)
        self._settle(need, track_read=is_decode)
        miss = [e for e in need if self.lookup[e] < 0]
        self.hits += len(need) - len(miss)
        self.misses += len(miss)
        if miss:
            slots = self._victims(len(miss), need)
            if prof is not None:
                t_io = time.perf_counter()
                futs = []
                for e, s in zip(miss, slots):
                    futs += self._load(e, s)
                wait(futs)
                prof["read_s"] += time.perf_counter() - t_io
            else:
                futs = []
                for e, s in zip(miss, slots):
                    futs += self._load(e, s)
                wait(futs)
            for e, s in zip(miss, slots):
                self.lookup[e] = s
        self.step += 1
        idx = np.asarray(ids, np.int64)
        self.freq[idx] += 1 if counts is None else counts
        self.last[idx] = self.step
        if prof is not None:
            prof["plan_s"] += max(0.0, (time.perf_counter() - t_start) - (prof["read_s"] - r0))

    def prefetch(self, ids: np.ndarray, *, is_decode: bool = False):
        prof = self.prof if is_decode else None
        t0 = time.perf_counter() if prof is not None else 0.0
        cand = [int(e) for e in ids if self.lookup[int(e)] < 0 and int(e) not in self.pending]
        if not cand:
            if prof is not None:
                prof["plan_s"] += time.perf_counter() - t0
            return
        victims = self._victims(len(cand), set(int(x) for x in ids))
        if prof is not None:
            t1 = time.perf_counter()
            prof["plan_s"] += t1 - t0
        for e, s in zip(cand, victims):
            self.pending[e] = (s, self._load(e, s))
            self.prefetched += 1
        if prof is not None:
            prof["read_s"] += time.perf_counter() - t1

    def resize(self, cap: int, sw: nn.Module):
        """New slot tables of `cap` rows, keeping the highest-priority experts already loaded."""
        cap = max(self.k or 1, min(self.E, int(cap)))
        if cap == self.cap:
            return
        self._settle(set())
        held = [s for s in range(self.cap) if self.owner[s] >= 0]
        age = self.step - self.last
        held.sort(key=lambda s: -self.freq[self.owner[s]] * LCP_BASE ** (age[self.owner[s]] / LCP_DECAY))
        held = held[:cap]
        slots, views = {}, {}
        for n in self.srcs:
            slots[n], views[n] = buffer((cap,) + self.rowshape[n], self.dt[n])
            if held:
                r = self.row[n]
                old = self.views[n]
                for j, s0 in enumerate(held):
                    views[n][j * r:(j + 1) * r] = old[s0 * r:(s0 + 1) * r]
        owner = np.full(cap, -1, np.int64)
        lookup = np.full(self.E, -1, np.int64)
        for j, s0 in enumerate(held):
            owner[j] = self.owner[s0]
            lookup[owner[j]] = j
        self.slots, self.views, self.owner, self.lookup, self.cap = slots, views, owner, lookup, cap
        sw.update(tree_unflatten(list(self.slots.items())))

    def stats(self) -> dict:
        n = self.hits + self.misses
        return {"hit": self.hits / n if n else 0.0, "prefetched": self.prefetched, "pf_used": self.pf_used}


_SWITCH_CLS: dict[type, type] = {}


def _switch_class(cls: type) -> type:
    if cls in _SWITCH_CLS:
        return _SWITCH_CLS[cls]

    def __call__(self, x, indices):
        C: Experts = self._bx
        prof = C.prof
        is_dec = bool(indices.size <= 64)
        t0 = time.perf_counter() if (prof is not None and is_dec) else 0.0
        preds = []
        if C.k and is_dec:   # decode-sized calls: the next layers' routers on this layer's input
            for T in C.ahead:
                if T.router is not None:
                    preds.append((T, _predict_topk(T.router, x, C.k)))
        mx.eval([indices] + [p for _, p in preds])
        if prof is not None and is_dec:
            t1 = time.perf_counter()
            prof["router_sync_s"] += t1 - t0
            prof["decode_calls"] += 1
        ids = np.array(indices)
        C.k = int(ids.shape[-1])
        uniq, counts = np.unique(ids, return_counts=True)
        if prof is not None and is_dec:
            prof["plan_s"] += time.perf_counter() - t1
        if len(uniq) <= C.cap:
            C.ensure(uniq, counts, is_decode=is_dec)
            for T, p in preds:
                if prof is not None and is_dec:
                    tp0 = time.perf_counter()
                    pu = np.unique(np.array(p))
                    prof["plan_s"] += time.perf_counter() - tp0
                    T.prefetch(pu, is_decode=True)
                else:
                    T.prefetch(np.unique(np.array(p)))
            ts0 = time.perf_counter() if (prof is not None and is_dec) else 0.0
            out = whole_call(self, lambda a, b: super(new, self).__call__(a, b), x, C.lookup[ids], C.E)
            if prof is not None and is_dec:
                prof["switch_s"] += time.perf_counter() - ts0
            return out
        if prof is not None:
            prof["prefill_calls"] += 1
        # more experts than slots (a prefill chunk): run the (token, expert) pairs in groups of `cap` experts
        k = ids.shape[-1]
        flat = ids.reshape(-1)
        xf = x.reshape(-1, x.shape[-1])
        y = None
        for g0 in range(0, len(uniq), C.cap):
            grp = uniq[g0:g0 + C.cap]
            C.ensure(grp, counts[g0:g0 + C.cap])
            sel = np.nonzero(np.isin(flat, grp))[0]
            ys = exact_call(self, lambda a, b: super(new, self).__call__(a, b), xf, sel // k, C.lookup[flat[sel]],
                            flat.size, C.E)
            if y is None:
                y = mx.zeros((flat.size, ys.shape[-1]), dtype=ys.dtype)
            y[mx.array(sel)] = ys
            mx.eval(y)   # the next group overwrites these slots
        return y.reshape(*ids.shape, y.shape[-1])

    new = type(f"Cached{cls.__name__}", (cls,), {"__call__": __call__})
    _SWITCH_CLS[cls] = new
    return new


_EXPERT_ALIAS = {"gate_proj": ("gate_proj", "w1"), "down_proj": ("down_proj", "w2"), "up_proj": ("up_proj", "w3")}


def _per_expert(shard: dict, base: str, n: str, v) -> list[Src] | None:
    """E per-expert tensors `{base}.experts.{e}.{proj}.{rest}` that mlx-lm stacks into `v` on load (Mixtral names
    the projections w1 / w2 / w3)."""
    proj, _, rest = n.partition(".")
    for alias in _EXPERT_ALIAS.get(proj, (proj,)):
        keys = [f"{base}.experts.{e}.{alias}.{rest}" if rest else f"{base}.experts.{e}.{alias}" for e in range(v.shape[0])]
        got = [shard.get(k) for k in keys]
        if all(s is not None and s.shape == tuple(v.shape[1:]) and s.dtype == v.dtype for s in got):
            return got
    return None


def _same_expert_values(params: dict, d: dict) -> bool:
    """First and last expert of every parameter equal the stored bytes."""
    for n, s in d.items():
        E = len(s)
        for e in {0, E - 1}:
            a, mv = buffer(s[e].shape, s[e].dtype)
            wait(read_async([(mv, s[e].fd, s[e].off)]))
            if not bool(mx.array_equal(params[n][e], a).item()):
                return False
    return True


def expert_sources(model, snap: Path, files: Files, copy_dir: Path | None, sw_map) -> tuple[dict | None, str]:
    """Per (block, switch path): {param: stacked [E, ...] source, or E per-expert sources}. Direct from the shards when
    stored as loaded, stacked or one tensor per expert; else one copy per switch layer."""
    layers, prefix = layers_of(model)
    shard = files.index(_shard_files(snap))
    out, direct = {}, True
    for i, sws in sw_map.items():
        for name, sw, _ in sws:
            params = dict(tree_flatten(sw.parameters()))
            base = f"{prefix}{i}.{name.rsplit('.', 1)[0]}" if "." in name else f"{prefix}{i}"
            d = {}
            for n, v in params.items():
                key = f"{prefix}{i}.{name}.{n}"
                s = shard.get(key)
                if s is None:   # stored under another conversion's module names (mlx_compat.ALIASES)
                    s = next((x for a in mlx_compat.stored_names(key) if (x := shard.get(a)) is not None), None)
                if s is not None and s.shape == tuple(v.shape) and s.dtype == v.dtype:
                    d[n] = s
                    continue
                s = _per_expert(shard, base, n, v)
                if s is None:
                    direct = False
                    break
                d[n] = s
            if not direct:
                break
            out[(i, name)] = d
    if direct and out:
        (i, name), d = next(iter(out.items()))
        sw = next(m for nm, m, _ in sw_map[i] if nm == name)
        params = dict(tree_flatten(sw.parameters()))
        stacked = [(n, s) for n, s in d.items() if not isinstance(s, list)]
        each = {n: s for n, s in d.items() if isinstance(s, list)}
        if not (_same_values(params, stacked) and _same_expert_values(params, each)):
            direct = False
    if direct:
        return out, "checkpoint shards" + (" (one tensor per expert)" if any(
            isinstance(s, list) for d in out.values() for s in d.values()) else "")
    if copy_dir is None:
        return None, ""
    need = sum(v.nbytes for sws in sw_map.values() for _, sw, _ in sws for _, v in tree_flatten(sw.parameters()))
    where = copy_dir
    if paths.check_budget("fast", need) and not paths.check_budget("root", need):
        where = paths.ROOT / "stream" / copy_dir.name
    where.mkdir(parents=True, exist_ok=True)
    out = {}
    for i, sws in sw_map.items():
        for name, sw, _ in sws:
            params = dict(tree_flatten(sw.parameters()))
            f = where / f"experts_{i:03d}_{name.replace('.', '-')}.safetensors"
            if not f.exists():
                mx.eval(list(params.values()))
                mx.save_safetensors(str(f), params)
            idx = files.index([f])
            out[(i, name)] = {n: idx[n] for n in params}
            sw.update(_parked(params))
            del params
    paths.clean_appledouble(where)
    return out, f"copies in {where}"


# ── plan ─────────────────────────────────────────────────────────────────────────────────────────────────────

@dataclass
class Plan:
    kind: str           # "resident" | "layers" | "experts"
    need: int           # bytes the load would take fully resident
    room: int           # bytes it may take now
    n_resident: int = -1
    capacity: int = 0
    note: str = ""


def plan(model, config: dict, prefill: int, kv_bits: int, forced_blocks: int = -1, forced_slots: int = 0,
         depth: int = 1) -> Plan:
    """Fit the load to `headroom.room` (available memory less the floor, within the GPU budget)."""
    layers, _ = layers_of(model)
    c = config.get("text_config") or config
    hidden = int(c.get("hidden_size") or 0)
    inter = int(c.get("moe_intermediate_size") or c.get("intermediate_size") or 4 * hidden)
    total = sum(v.nbytes for _, v in tree_flatten(model.parameters()))
    from .engine.execution import KVSettings, torch_load_cache
    kv = headroom.runway_bytes(config, kv=torch_load_cache() or KVSettings(bits=kv_bits, start=0))
    act = int(prefill) * (8 * hidden + 3 * inter) * 2 + 128 * MB
    room = headroom.room(gpu=True)
    need = total + kv + act
    lb = [sum(v.nbytes for _, v in tree_flatten(b.parameters())) for b in layers]
    sw_map = moe_switches(model)
    p = Plan("resident", need, room)
    if forced_blocks >= 0 and forced_blocks < len(layers):
        p.kind, p.n_resident = "layers", forced_blocks
    elif forced_slots > 0 and sw_map:
        p.kind, p.capacity = "experts", forced_slots
    elif headroom.mode() != "fit" or need <= room or not layers:
        return p
    elif sw_map:
        E = {i: tree_flatten(v[0][1].parameters())[0][1].shape[0] for i, v in sw_map.items()}
        per = sum(sum(v.nbytes for _, v in tree_flatten(sw.parameters())) // E[i] for i, sws in sw_map.items()
                  for _, sw, _ in sws)
        experts = sum(v.nbytes for i, sws in sw_map.items() for _, sw, _ in sws for _, v in tree_flatten(sw.parameters()))
        fixed = need - experts
        cap = (room - fixed) // max(1, per)
        k = int(c.get("num_experts_per_tok") or c.get("moe_k") or c.get("top_k") or 8)
        p.kind, p.capacity = "experts", int(max(k, min(min(E.values()), cap)))
        if p.capacity >= min(E.values()):
            p.kind = "resident"
            return p
    else:
        rest = need - sum(lb)
        biggest = max(lb)
        spare = room - rest - (depth + 1) * biggest
        n, acc = 0, 0
        for size in sorted(lb, reverse=True):   # resident blocks are chosen later by influence; sizes are ~equal
            if acc + size > spare:
                break
            acc += size
            n += 1
        p.kind, p.n_resident = "layers", max(0, min(len(layers) - 1, n))
    log_space("MEMORY", f"fit: needs {need / GB:.2f} GB, {room / GB:.2f} GB free · {p.kind}"
                        + (f" · {p.n_resident}/{len(layers)} blocks resident" if p.kind == "layers" else "")
                        + (f" · {p.capacity} expert slots per layer" if p.kind == "experts" else ""))
    return p


# ── the controller a bundle carries ──────────────────────────────────────────────────────────────────────────────

class Offload:
    def __init__(self, model, kind: str):
        self.model, self.kind = model, kind
        self.files = Files()
        self.streamer: Streamer | None = None
        self.experts: list[tuple[Experts, nn.Module]] = []
        self._pooled_banks: list = []
        self._io_pool = None
        self.expert_mode = "legacy"
        self.src = ""
        self.drafted = self.accepted = 0
        self.last_rebalance = 0.0
        self.prof: dict[str, float] | None = None

    def reset_profile(self, enabled: bool = True) -> dict[str, float] | None:
        """Enable/reset (or disable) lightweight per-token stage timing across legacy or pooled caches."""
        p: dict[str, float] | None = (
            {
                "router_sync_s": 0.0,
                "plan_s": 0.0,
                "read_s": 0.0,
                "switch_s": 0.0,
                "decode_calls": 0.0,
                "prefill_calls": 0.0,
            }
            if enabled
            else None
        )
        self.prof = p
        for C, _ in self.experts:
            if hasattr(C, "prof"):
                C.prof = p
        for b in self._pooled_banks:
            b.prof = p
            b.directory.prof = p
        return p

    # dense
    def install_layers(self, snap: Path, copy_dir: Path, n_resident: int, depth: int, tokenizer=None, probe=True):
        layers, _ = layers_of(self.model)
        L = len(layers)
        t0 = time.perf_counter()
        srcs, self.src = block_sources(self.model, snap, self.files, copy_dir, list(range(L)))
        S = self.streamer = Streamer(self.model, srcs, depth)
        for i in range(L):   # everything parked and streamed first
            S.demote(i)
        gc.collect()
        mx.clear_cache()
        if probe and 0 < n_resident < L and tokenizer is not None:   # block influence, with every block streamed
            from .mlx_engine import _make_cache
            S.probe = {}
            try:
                ids = mx.array(tokenizer.encode(PROBE)[:64])[None]
                self.model(ids, cache=_make_cache(self.model))
                S.influence = dict(S.probe)
            except Exception as e:
                log_space("MEMORY", f"influence probe skipped ({type(e).__name__}: {str(e)[:120]})")
            S.probe = None
        keep = set(S.ranked()[:n_resident]) if S.influence else set(range(n_resident))
        for i in sorted(keep):
            S.promote(i)
        gc.collect()
        mx.clear_cache()
        log_space("MEMORY", f"layer streaming: {len(keep)}/{L} blocks resident "
                            f"({', '.join(map(str, sorted(keep))) if len(keep) <= 24 else str(len(keep)) + ' blocks'}) · "
                            f"{S.stats()['stream_bytes'] / GB:.2f} GB streamed per pass from {self.src} · "
                            f"read-ahead {depth} · set up in {time.perf_counter() - t0:.1f}s"
                            + (f" · influence {' '.join(f'{i}:{v:.2f}' for i, v in sorted(S.influence.items()))}"
                               if S.influence else ""))

    # MoE
    def install_experts(self, snap: Path, copy_dir: Path | None, capacity: int, predict: bool = True, srcs=None,
                        depth: int = 1, mode: str | None = None, conveyor_slots: int = 8, forced_window: int = 0,
                        force_direct_io: bool | None = None):
        chosen_mode = (mode or os.environ.get("BISTRO_EXPERT_CACHE", "legacy")).strip().lower()
        if chosen_mode == "pooled":
            from . import expert_pool
            self.expert_mode = "pooled"
            expert_pool.install_pooled_experts(
                self, snap, copy_dir, capacity,
                predict=predict, srcs=srcs, depth=depth,
                conveyor_slots=conveyor_slots, forced_window=forced_window,
                force_direct_io=force_direct_io,
            )
            return
        self.expert_mode = "legacy"
        t0 = time.perf_counter()
        sw_map = moe_switches(self.model)
        if srcs is None:
            srcs, self.src = expert_sources(self.model, snap, self.files, copy_dir, sw_map)
        chain: list[Experts] = []
        for i in sorted(sw_map):
            for name, sw, parent in sw_map[i]:
                d = srcs[(i, name)]
                E = _n_experts(d)
                C = Experts(i, sw, d, E, min(E, capacity), _router(parent, E) if predict else None)
                sw._bx = C
                sw.__class__ = _switch_class(type(sw))
                chain.append(C)
                self.experts.append((C, sw))
        for j, C in enumerate(chain):
            C.ahead = chain[j + 1:j + 1 + max(1, int(depth))] if predict else []
        gc.collect()
        mx.clear_cache()
        tot = sum(C.cap * C.expert_bytes() for C, _ in self.experts)
        log_space("MEMORY", f"expert cache: {len(self.experts)} MoE layers · {capacity} slots of "
                            f"{self.experts[0][0].E if self.experts else 0} experts per layer · {tot / GB:.2f} GB of "
                            f"slots · from {self.src} · router-ahead prefetch {max(1, int(depth)) if predict else 0} layers · "
                            f"set up in {time.perf_counter() - t0:.1f}s")

    def resident_bytes(self) -> int:
        return sum(v.nbytes for _, v in tree_flatten(self.model.parameters())) + \
            (self.streamer.ring_bytes() if self.streamer else 0)

    @staticmethod
    def _delta(room: int, margin: int, per: int) -> int:
        """Units to add (> 0) or give back (< 0) so `room` (memory still free beside the model) stays above `margin`;
        growing waits for twice the margin (hysteresis)."""
        if room < margin:
            return -int(-(-(margin - room) // per))
        if room > 2 * margin + per:
            return int((room - 2 * margin) // per)
        return 0

    def rebalance(self, room: int, margin: int) -> str:
        """Between generations: give blocks / expert slots back when memory is short, take them when it returns."""
        if self.streamer is not None:
            S = self.streamer
            L = len(S.layers)
            n_now = L - len(S.streamed)
            target = max(0, min(L, n_now + self._delta(room, margin, max(S.block_bytes.values()))))
            if target == n_now:
                return ""
            up, down = S.set_resident(target)
            return f"{L - len(S.streamed)}/{L} blocks resident (+{len(up)} −{len(down)})"
        if self.kind == "standby-experts":   # first shortage of a fully resident MoE model
            sw_map = moe_switches(self.model)
            E = min(_n_experts(d) for d in self._expert_srcs.values())
            per = sum(_src_bytes(d) // E for d in self._expert_srcs.values())
            delta = self._delta(room, margin, per)
            if delta >= 0:
                return ""
            k = max(1, min(int(getattr(p, "top_k", 0) or getattr(p, "num_experts_per_tok", 0) or 8)
                           for sws in sw_map.values() for _, _, p in sws))
            cap = max(k, E + delta)
            self.kind = "experts"
            self.install_experts(None, None, cap, srcs=self._expert_srcs)
            return f"expert cache installed: {cap}/{E} slots per layer"
        if self._pooled_banks:
            bank = self._pooled_banks[0]
            per_slot = bank.expert_bytes()
            gran = bank.directory.granule_slots
            cur_hot = bank.directory.hot_cap
            delta_slots = self._delta(room, margin, max(1, per_slot * gran)) * gran
            target_hot = max(bank.L, min(bank.L * bank.E, cur_hot + delta_slots))
            if target_hot == cur_hot or (delta_slots > 0 and target_hot - cur_hot < gran):
                return ""
            bank.resize_hot_slots(target_hot, constrained=headroom.constrained())
            return f"pooled expert slots {cur_hot} → {bank.directory.hot_cap}"
        if self.experts:
            per = sum(C.expert_bytes() for C, _ in self.experts)
            cap0 = self.experts[0][0].cap
            delta = self._delta(room, margin, per)
            cap = max(self.experts[0][0].k or 1, min(self.experts[0][0].E, cap0 + delta))
            if cap == cap0 or (delta > 0 and cap - cap0 < max(2, cap0 // 8)):
                return ""
            for C, sw in self.experts:
                C.resize(cap, sw)
            gc.collect()
            mx.clear_cache()
            return f"expert slots {cap0} → {cap} per layer"
        return ""

    def summary(self) -> str:
        if self.streamer is not None:
            s = self.streamer.stats()
            d = f" · drafts accepted {self.accepted}/{self.drafted}" if self.drafted else ""
            return (f"{s['streamed']} blocks streamed ({s['stream_bytes'] / MB:.0f} MB/pass from {self.src}) · "
                    f"read {s['read_gb']:.2f} GB · waited {s['wait_s']:.1f}s{d}")
        if self._pooled_banks:
            h = sum(C.hits for C, _ in self.experts)
            m = sum(C.misses for C, _ in self.experts)
            pf = sum(C.prefetched for C, _ in self.experts)
            pu = sum(C.pf_used for C, _ in self.experts)
            rd = sum(C.read_bytes for C, _ in self.experts)
            b0 = self._pooled_banks[0]
            wc = b0.window_ctrl
            conv = sum(b.directory.conveyor_reads for b in self._pooled_banks)
            win_info = f" · W={wc.window_size} (saved {wc.syncs_saved} syncs)"
            conv_info = f" · conveyor {conv}" if conv else ""
            return (f"pooled bank {b0.directory.hot_cap}+{b0.directory.conv_cap}/{b0.L * b0.E} · "
                    f"hits {h / max(1, h + m):.0%} · prefetched {pf} (used {pu / max(1, pf):.0%}){win_info}{conv_info} · "
                    f"read {rd / GB:.2f} GB from {self.src}")
        if self.experts:
            h = sum(C.hits for C, _ in self.experts)
            m = sum(C.misses for C, _ in self.experts)
            pf = sum(C.prefetched for C, _ in self.experts)
            pu = sum(C.pf_used for C, _ in self.experts)
            rd = sum(C.read_bytes for C, _ in self.experts)
            C0 = self.experts[0][0]
            return (f"expert cache {C0.cap}/{C0.E} per layer · hits {h / max(1, h + m):.0%} · prefetched {pf} "
                    f"(used {pu / max(1, pf):.0%}) · read {rd / GB:.2f} GB from {self.src}")
        return ""

    def close(self):
        """Wait for reads still landing in buffers, then close the files."""
        futs = []
        if self.streamer is not None:
            for ring in self.streamer.rings.values():
                for b in ring:
                    futs += b.futs
        if self._pooled_banks:
            layers, _ = layers_of(self.model)
            for b in self._pooled_banks:
                b.close()
                for bidx in b.block_indices:
                    blk = layers[bidx]
                    orig = getattr(blk, "_bx_pool_orig_cls", None)
                    if orig is not None:
                        blk.__class__ = orig
                for sw in b.switches:
                    orig_sw = getattr(sw, "_bx_orig_cls", None)
                    if orig_sw is not None:
                        sw.__class__ = orig_sw
            if self._io_pool is not None:
                self._io_pool.close()
                self._io_pool = None
            self.files.close()
            return
        for C, _ in self.experts:
            for _, f in C.pending.values():
                futs += f
        for f in futs:
            try:
                f.result()
            except Exception:
                pass
        self.files.close()


def standby(model, snap: Path, depth: int = 1) -> Offload | None:
    """A controller for a model loaded fully resident, so a memory shortage can stream blocks or cache experts instead
    of unloading it. Only when its weights sit unchanged in the checkpoint shards (no copies are written)."""
    off = Offload(model, "standby")
    try:
        sw_map = moe_switches(model)
        if sw_map:
            srcs, off.src = expert_sources(model, snap, off.files, None, sw_map)
            if srcs is None:
                off.close()
                return None
            off.kind, off._expert_srcs = "standby-experts", srcs
            return off
        layers, _ = layers_of(model)
        srcs, off.src = block_sources(model, snap, off.files, None, list(range(len(layers))))
        if srcs is None:
            off.close()
            return None
        off.kind, off.streamer = "layers", Streamer(model, srcs, depth)
        return off
    except Exception as e:
        log_space("MEMORY", f"no offload controller ({type(e).__name__}: {str(e)[:120]})")
        off.close()
        return None


# ── drafting from the resident layers ────────────────────────────────────────────────────────────────────────────

def resident_drafter(model, cache, off: Offload, k_max: int = 8):
    """Draft greedily with the streamed blocks skipped; trims the resident blocks' caches back afterwards. None when the
    caches do not map one-to-one onto the blocks."""
    S = off.streamer
    layers, _ = layers_of(model)
    if S is None or not S.streamed or len(cache) != len(layers):
        return None
    state = {"k": 4}

    def draft(hist: list[int], y: int, k: int) -> list[int]:
        if not S.streamed:
            return []
        k = min(k, state["k"])
        out, t = [], y
        S.skip = True
        try:
            for _ in range(k):
                logits = model(mx.array([[t]]), cache=cache)[0, -1]
                p = mx.softmax(logits.astype(mx.float32))
                t = int(mx.argmax(p).item())
                out.append(t)
                if float(p[t].item()) < DRAFT_MIN_P:
                    break
        finally:
            S.skip = False
            for i in range(len(layers)):
                if i not in S.streamed and out:
                    cache[i].trim(len(out))
        return out

    def feedback(n_draft: int, n_acc: int):
        off.drafted += n_draft
        off.accepted += n_acc
        if n_draft:
            state["k"] = min(k_max, state["k"] + 1) if n_acc == n_draft else max(1, min(state["k"], n_acc + 1))

    draft.feedback = feedback
    return draft
