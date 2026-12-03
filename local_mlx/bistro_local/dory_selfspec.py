"""Isolated loop-0 self-speculative drafter for looped Dory models (`recurrent_kv_cache_mode == "per_loop"`).

Architecture & cache partition invariant (`mlx_models/dory.py`):
  In `per_loop` mode with `L = n_recurrent_loops >= 2`, layers `0 .. lo-1` (`in`) and recurrent loop
  `l = 0` (`lo .. hi-1`, initialized from `state = input_h`) depend solely on prior causal tokens in
  `in + loop0` caches (`plan[(i, 0)]` for `0 <= i < hi`) and never on `loop 1..L-1` or `output_layers`.
  Drafting runs `in + loop0` + a separate private `draft_out` cache list mirroring `output_layers`
  (`hi .. N-1`), stashing `(input_h, state0)` per drafted token. Verification runs `dm` once through
  `in + loop0`, concatenates `[input_h[0..m], state0[0..m]]`, and evaluates recurrent loops `1..L-1`
  plus `main_out` (`plan[(i, 0)]` for `hi <= i < N`) in one batched `S = m + 1` pass. Verify never reads
  `draft_out`; accepted tokens' `in + loop0` K/V stay valid and are never re-run. Rejected suffixes roll
  back cleanly via H2's snapshot machinery (`rollback_cache`) for the batched tail and exact per-step
  `S=1` slot backups for `in + loop0` and `draft_out`.

Pure-Python checks and `Loop0Gate` stay free of top-level `mlx` imports so host/CPU routing and gating
logic can be imported and tested without a Metal device.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import time
from typing import Any, Callable


def _cfg_value(obj: Any, name: str, default: Any = None) -> Any:
    if isinstance(obj, dict):
        return obj.get(name, default)
    return getattr(obj, name, default)


def is_dory_loop0_config(cfg: Any) -> bool:
    """True when `cfg` (dict or ModelArgs) describes a Dory checkpoint in `per_loop` mode with >= 2 loops."""
    if cfg is None:
        return False
    mtype = str(_cfg_value(cfg, "model_type", "") or "").lower()
    if mtype != "dory":
        return False
    mode = str(_cfg_value(cfg, "recurrent_kv_cache_mode", "per_loop") or "per_loop")
    loops = int(_cfg_value(cfg, "n_recurrent_loops", 0) or 0)
    n_in = int(_cfg_value(cfg, "n_input_layers", 0) or 0)
    n_rec = int(_cfg_value(cfg, "n_recurrent_layers", 0) or 0)
    n_out = int(_cfg_value(cfg, "n_output_layers", 0) or 0)
    n_tot = int(_cfg_value(cfg, "num_hidden_layers", 0) or 0)
    return (
        mode == "per_loop"
        and loops >= 2
        and n_in > 0
        and n_rec > 0
        and n_out > 0
        and (n_in + n_rec + n_out) == n_tot
    )


def supports_dory_loop0(target: Any) -> tuple[bool, str]:
    """Check whether a bundle, model, ModelArgs, or config dict supports loop-0 self-drafting."""
    if target is None:
        return False, "No MLX model is loaded."
    if hasattr(target, "offload") and getattr(target, "offload", None) is not None:
        return False, "Loop-0 self-speculation requires the Dory layers to reside in memory (offload is active)."
    model = getattr(target, "model", target)
    cfg = getattr(target, "config", None)
    args = getattr(model, "args", None)
    if args is not None and hasattr(model, "_cache_plan") and hasattr(model, "backbone"):
        if is_dory_loop0_config(args):
            return True, ""
        mode = str(getattr(args, "recurrent_kv_cache_mode", "") or "")
        loops = int(getattr(args, "n_recurrent_loops", 0) or 0)
        return False, (
            f"Model `{getattr(args, 'model_type', '')}` (cache={mode or '?'}, loops={loops}) "
            "does not expose an isolated per_loop recurrent exit."
        )
    if isinstance(cfg, dict) and is_dory_loop0_config(cfg):
        return True, ""
    if is_dory_loop0_config(target):
        return True, ""
    mtype = _cfg_value(cfg, "model_type", None) or getattr(target, "model_type", None) or getattr(args, "model_type", "")
    return False, f"MLX self · early exit currently requires a Dory `per_loop` model (got `{mtype or 'unknown'}`)."


def dory_layer_costs(args: Any) -> dict[str, Any]:
    """Exact block counts and draft/full pass cost ratio from Dory `ModelArgs` (or config dict)."""
    n_in = int(_cfg_value(args, "n_input_layers", 16) or 0)
    n_rec = int(_cfg_value(args, "n_recurrent_layers", 40) or 0)
    n_out = int(_cfg_value(args, "n_output_layers", 16) or 0)
    loops = int(_cfg_value(args, "n_recurrent_loops", 2) or 1)
    draft_blocks = n_in + n_rec + n_out
    shared_blocks = n_in + n_rec
    verify_tail_blocks = max(0, loops - 1) * n_rec + n_out
    full_blocks = n_in + loops * n_rec + n_out
    return {
        "in_layers": n_in,
        "rec_layers": n_rec,
        "out_layers": n_out,
        "loops": loops,
        "draft_blocks": draft_blocks,
        "shared_blocks": shared_blocks,
        "verify_tail_blocks": verify_tail_blocks,
        "full_blocks": full_blocks,
        "draft_ratio": (draft_blocks / full_blocks) if full_blocks > 0 else 1.0,
    }


@dataclass
class Loop0Gate:
    """Adaptive draft-length and break-even controller for Dory loop-0 self-drafting.

    Mirrors `LookupGate` (`engine/speculation.py`) with depth-wise conditional acceptance EWMAs and
    cost-aware expected gain against plain autoregressive decoding. Because a loop-0 draft pass runs
    `draft_blocks / full_blocks` (`72 / 112 ≈ 0.643`) of a full 2-loop step, break-even acceptance
    is high (`> ~0.64`); non-paying free-form generations switch `k = 0` (`enabled = False`) and back
    off exponentially between brief 1-draft probes.
    """

    max_k: int = 4
    draft_ratio: float = 72.0 / 112.0
    warmup_rounds: int = 4
    warmup_k: int = 2
    margin: float = 1.02
    cooldown_base: int = 32
    cooldown_max: int = 128

    enabled: bool = True
    current_k: int = 0
    cooldown: int = 0
    cooldown_limit: int = 0
    rounds: int = 0
    ar_steps: int = 0
    probes: int = 0
    switches_off: int = 0
    proposed_total: int = 0
    accepted_total: int = 0
    depth_p: list[float] = field(default_factory=list)
    depth_n: list[int] = field(default_factory=list)
    k_history: list[tuple[int, int]] = field(default_factory=list)
    _ar_ms: float | None = None
    _draft_step_ms: float | None = None
    _verify_ms: float | None = None
    _probing: bool = False
    _last_gain: float = 1.0

    def __post_init__(self) -> None:
        self.max_k = max(1, min(16, int(self.max_k)))
        self.draft_ratio = max(0.05, min(1.0, float(self.draft_ratio)))
        self.warmup_rounds = max(1, int(self.warmup_rounds))
        self.warmup_k = max(1, min(self.max_k, int(self.warmup_k)))
        self.current_k = self.warmup_k
        self.cooldown_limit = max(4, int(self.cooldown_base))
        self.depth_p = [0.0] * self.max_k
        self.depth_n = [0] * self.max_k

    def choose_k(self) -> int:
        if self.enabled:
            return self.current_k
        self.ar_steps += 1
        self.cooldown += 1
        if self.cooldown >= self.cooldown_limit:
            self.cooldown = 0
            self.enabled = True
            self._probing = True
            self.probes += 1
            self.current_k = 1
            return 1
        return 0

    def record_ar_step(self, step_ms: float | None = None) -> None:
        if step_ms is not None and step_ms > 0.0:
            val = float(step_ms)
            if self._ar_ms is None:
                self._ar_ms = val
            elif val <= 4.0 * self._ar_ms:
                self._ar_ms = 0.75 * self._ar_ms + 0.25 * val

    def _cost_model(self) -> tuple[float, float, float]:
        """Normalized `(c_draft_step, c_verify_base, c_verify_slope)` in units of 1 plain AR step."""
        c_draft = self.draft_ratio
        c_vbase = 1.0
        c_vslope = 0.015
        if self._draft_step_ms is not None and self._draft_step_ms > 0.0:
            ar_est = self._ar_ms if (self._ar_ms is not None and self._ar_ms > 0.0) else (
                self._draft_step_ms / self.draft_ratio
            )
            if ar_est > 0.0:
                c_draft = max(0.5 * self.draft_ratio, min(1.25, self._draft_step_ms / ar_est))
                if self._verify_ms is not None and self._verify_ms > 0.0:
                    c_vbase = max(0.85, min(2.0, self._verify_ms / ar_est))
        return c_draft, c_vbase, c_vslope

    def expected_gain(self, k: int) -> float:
        """Expected throughput multiplier (`expected_tokens / normalized_cycle_cost`) for depth `k`."""
        if k <= 0:
            return 1.0
        c_draft, c_vbase, c_vslope = self._cost_model()
        exp_tokens = 1.0
        # `depth_p[j]` is conditional P(accepted >= j + 1 | accepted >= j) because `feedback`
        # breaks on `accepted < j`; multiplying reconstructs unconditional P(accepted >= j + 1).
        cum = 1.0
        for j in range(k):
            if self.depth_n[j] > 0:
                pj = self.depth_p[j]
            elif j > 0 and self.depth_n[j - 1] >= 2:
                pj = self.depth_p[j - 1] * 0.90
            else:
                pj = 0.0
            cum *= pj
            exp_tokens += cum
        cycle_cost = k * c_draft + (c_vbase + c_vslope * k)
        return exp_tokens / max(1e-6, cycle_cost)

    def feedback(
        self,
        proposed: int,
        accepted: int,
        *,
        draft_ms: float | None = None,
        verify_ms: float | None = None,
    ) -> int:
        if proposed <= 0:
            return self.current_k
        self.rounds += 1
        self.proposed_total += int(proposed)
        self.accepted_total += int(accepted)
        self.k_history.append((int(proposed), int(accepted)))

        for j in range(min(int(proposed), self.max_k)):
            if accepted < j:
                break
            hit = 1.0 if accepted > j else 0.0
            n = self.depth_n[j] + 1
            self.depth_n[j] = n
            if n <= 4:
                self.depth_p[j] += (hit - self.depth_p[j]) / n
            else:
                self.depth_p[j] = 0.75 * self.depth_p[j] + 0.25 * hit

        if draft_ms is not None and draft_ms > 0.0:
            d_step = float(draft_ms) / max(1, proposed)
            if self._draft_step_ms is None:
                self._draft_step_ms = d_step
            elif d_step <= 4.0 * self._draft_step_ms or self.rounds <= 2:
                alpha = 0.5 if self.rounds <= 2 else 0.25
                self._draft_step_ms = (1.0 - alpha) * self._draft_step_ms + alpha * d_step
        if verify_ms is not None and verify_ms > 0.0:
            v_val = float(verify_ms)
            if self._verify_ms is None:
                self._verify_ms = v_val
            elif v_val <= 4.0 * self._verify_ms or self.rounds <= 2:
                alpha = 0.5 if self.rounds <= 2 else 0.25
                self._verify_ms = (1.0 - alpha) * self._verify_ms + alpha * v_val

        if self._probing:
            self._probing = False
            if accepted == 0:
                self.enabled = False
                self.current_k = 0
                self.switches_off += 1
                self.cooldown = 0
                self.cooldown_limit = min(self.cooldown_max, self.cooldown_limit * 2)
                self._last_gain = self.expected_gain(1)
                return 0

        if self.rounds < self.warmup_rounds:
            self.enabled = True
            self.current_k = self.warmup_k
            self._last_gain = self.expected_gain(self.current_k)
            return self.current_k

        max_probe_k = min(self.max_k, max(self.warmup_k, self.current_k + 1))
        best_k = 0
        best_gain = 1.0
        for cand_k in range(1, max_probe_k + 1):
            gain = self.expected_gain(cand_k)
            if gain >= self.margin and gain > best_gain + 1e-6:
                best_gain = gain
                best_k = cand_k

        self._last_gain = self.expected_gain(best_k or 1)
        if best_k == 0:
            self.enabled = False
            self.current_k = 0
            self.switches_off += 1
            self.cooldown = 0
            return 0
        self.enabled = True
        self.current_k = best_k
        self.cooldown_limit = max(4, int(self.cooldown_base))
        return best_k

    def stats(self) -> dict[str, Any]:
        return {
            "enabled": self.enabled,
            "k": self.current_k,
            "max_k": self.max_k,
            "draft_ratio": round(self.draft_ratio, 4),
            "rounds": self.rounds,
            "ar_steps": self.ar_steps,
            "probes": self.probes,
            "switches_off": self.switches_off,
            "draft_proposed": self.proposed_total,
            "draft_accepted": self.accepted_total,
            "accept_rate": (self.accepted_total / self.proposed_total) if self.proposed_total else 0.0,
            "per_depth_rate": [round(float(p), 4) for p in self.depth_p],
            "per_depth_attempts": list(self.depth_n),
            "last_expected_gain": round(float(self._last_gain), 4),
        }


# ── MLX loop-0 partition, rollback & lossless speculative generation ──────────────────────────────────────────

@dataclass
class DoryCachePartition:
    """Index partition mapping `model._cache_plan()` into disjoint draft/shared/verify roles."""

    in_idx: list[int]
    loop0_idx: list[int]
    shared_idx: list[int]
    tail_loop_idx: list[int]
    out_idx: list[int]
    tail_idx: list[int]
    lo: int
    hi: int
    num_layers: int
    num_loops: int
    out_layer_to_pos: dict[int, int]
    plan: dict[tuple[int, int], int]

    @classmethod
    def from_model(cls, model: Any) -> "DoryCachePartition":
        ok, reason = supports_dory_loop0(model)
        if not ok:
            raise ValueError(reason)
        a = model.args
        plan, _ = model._cache_plan()
        layers = model.backbone.layers
        lo = int(a.n_input_layers)
        hi = lo + int(a.n_recurrent_layers)
        n_layers = int(a.num_hidden_layers)
        n_loops = int(a.n_recurrent_loops)
        in_idx = [plan[(i, 0)] for i in range(lo) if layers[i].is_attn]
        loop0_idx = [plan[(i, 0)] for i in range(lo, hi) if layers[i].is_attn]
        shared_idx = in_idx + loop0_idx
        tail_loop_idx = [
            plan[(i, loop)]
            for loop in range(1, n_loops)
            for i in range(lo, hi)
            if layers[i].is_attn
        ]
        out_idx = [plan[(i, 0)] for i in range(hi, n_layers) if layers[i].is_attn]
        out_layer_to_pos = {i: pos for pos, i in enumerate(i for i in range(hi, n_layers) if layers[i].is_attn)}
        return cls(
            in_idx=in_idx,
            loop0_idx=loop0_idx,
            shared_idx=shared_idx,
            tail_loop_idx=tail_loop_idx,
            out_idx=out_idx,
            tail_idx=tail_loop_idx + out_idx,
            lo=lo,
            hi=hi,
            num_layers=n_layers,
            num_loops=n_loops,
            out_layer_to_pos=out_layer_to_pos,
            plan=plan,
        )


def _clone_cache_entry(entry: Any) -> Any:
    """Deep-clone a single KV cache instance so `draft_out` never shares buffers with `main_out`."""
    import mlx.core as mx
    from mlx.utils import tree_map
    from mlx_lm.models.cache import KVCache, RotatingKVCache

    if entry is None:
        return None
    if hasattr(entry, "caches") and isinstance(entry.caches, (list, tuple)):
        cloned = type(entry)([_clone_cache_entry(sub) for sub in entry.caches])
        return cloned
    if type(entry).__name__ == "RotatingKVCache":
        out = RotatingKVCache(max_size=int(entry.max_size), keep=int(entry.keep))
        out.offset = int(entry.offset)
        out._idx = int(entry._idx)
        if entry.keys is not None:
            out.keys = mx.concatenate([entry.keys], axis=2)
            out.values = mx.concatenate([entry.values], axis=2)
        return out
    if type(entry).__name__ == "KVCache":
        out = KVCache()
        out.offset = int(entry.offset)
        if entry.keys is not None:
            out.keys = mx.concatenate([entry.keys], axis=2)
            out.values = mx.concatenate([entry.values], axis=2)
        return out
    if type(entry).__name__ == "PackedMLXCache":
        from .engine.mlx_cache import PackedMLXCache

        settings = {
            "group": entry.group,
            "k_bits": entry.kbits,
            "v_bits": entry.vbits,
            "start": entry.start,
            "codec": entry.codec,
            "resident_tokens": None,
        }
        out = PackedMLXCache(settings, window=entry.window, keep=entry.keep)
        clone_val = lambda x: mx.concatenate([x], axis=-2) if hasattr(x, "ndim") and x.ndim >= 2 else x
        out.state = tree_map(clone_val, entry.state)
        return out
    raise ValueError(f"Unsupported cache type for Dory draft_out clone: {type(entry).__name__}")


def _empty_like_cache_entry(entry: Any) -> Any:
    from mlx_lm.models.cache import KVCache, RotatingKVCache

    if entry is None:
        return None
    if type(entry).__name__ == "RotatingKVCache":
        return RotatingKVCache(max_size=int(entry.max_size), keep=int(entry.keep))
    if type(entry).__name__ == "KVCache":
        return KVCache()
    if type(entry).__name__ == "PackedMLXCache":
        from .engine.mlx_cache import PackedMLXCache

        return PackedMLXCache(
            {
                "group": entry.group,
                "k_bits": entry.kbits,
                "v_bits": entry.vbits,
                "start": entry.start,
                "codec": entry.codec,
                "resident_tokens": None,
            },
            window=entry.window,
            keep=entry.keep,
        )
    raise ValueError(f"Unsupported cache type for Dory draft_out: {type(entry).__name__}")


def build_draft_out_caches(part: DoryCachePartition, main_cache: list[Any]) -> list[Any]:
    """Create the isolated `draft_out` cache list matching `main_out`'s window/codec geometry."""
    outs = [main_cache[idx] for idx in part.out_idx]
    if any(int(getattr(c, "offset", 0) or 0) > 0 for c in outs if c is not None):
        return [_clone_cache_entry(c) for c in outs]
    return [_empty_like_cache_entry(c) for c in outs]


def sync_draft_out_from_main(part: DoryCachePartition, main_cache: list[Any], draft_out: list[Any]) -> None:
    """Re-synchronize `draft_out` from `main_out` with detached buffers before waking from cooldown."""
    for pos, idx in enumerate(part.out_idx):
        draft_out[pos] = _clone_cache_entry(main_cache[idx])


def _compact_rotating_cache(cache_list: list[Any]) -> None:
    """Keep `RotatingKVCache` storage bounded to `max_size` after batched concat accepts."""
    for c in cache_list:
        if type(c).__name__ == "RotatingKVCache" and c.keys is not None and c.keys.shape[2] > c.max_size:
            if c._idx != c.keys.shape[2]:
                c.keys = c._temporal_order(c.keys)
                c.values = c._temporal_order(c.values)
                c._idx = c.keys.shape[2]
            excess = c.keys.shape[2] - c.max_size
            c.keys = c._trim(excess, c.keys)
            c.values = c._trim(excess, c.values)
            c._idx = c.keys.shape[2]


def _capture_s1_entry(c: Any):
    """Capture minimal pre-step undo state for one sequential `S == 1` write."""
    import mlx.core as mx

    if c is None:
        return ("none", None)
    name = type(c).__name__
    if name == "RotatingKVCache":
        # Compact before measuring write slot if concat verify left > max_size.
        _compact_rotating_cache([c])
        if c.keys is None:
            return ("rot_empty", None)
        if c.offset < c.max_size:
            if c.offset >= c.keys.shape[2] and c.keys.shape[2] < c.max_size:
                return ("rot_grow", (int(c.keys.shape[2]), int(c.offset), int(c._idx)))
            return ("rot_trim", (int(c.offset), int(c._idx)))
        slot = int(c.keep if c._idx == c.max_size else c._idx)
        return (
            "rot_slot",
            (
                int(c.offset),
                int(c._idx),
                slot,
                mx.concatenate([c.keys[..., slot : slot + 1, :]], axis=2),
                mx.concatenate([c.values[..., slot : slot + 1, :]], axis=2),
            ),
        )
    if name == "PackedMLXCache":
        return ("packed", (tuple(c.state), bool(c.converted)))
    if hasattr(c, "trim"):
        return ("trim", int(c.offset))
    raise ValueError(f"Unsupported cache type in Dory sequential S=1 rollback: {name}")


def _restore_s1_entry(c: Any, snap: tuple[str, Any]) -> None:
    kind, val = snap
    if kind == "none" or c is None:
        return
    if kind == "trim":
        diff = int(c.offset) - int(val)
        if diff > 0:
            c.trim(diff)
        return
    if kind == "rot_empty":
        c.keys = None
        c.values = None
        c.offset = 0
        c._idx = 0
        return
    if kind == "rot_grow":
        old_len, pre_off, pre_idx = val
        c.keys = c.keys[..., :old_len, :]
        c.values = c.values[..., :old_len, :]
        c.offset = pre_off
        c._idx = pre_idx
        return
    if kind == "rot_trim":
        pre_off, pre_idx = val
        c.offset = pre_off
        c._idx = pre_idx
        return
    if kind == "rot_slot":
        pre_off, pre_idx, slot, sk, sv = val
        c.keys[..., slot : slot + 1, :] = sk
        c.values[..., slot : slot + 1, :] = sv
        c.offset = pre_off
        c._idx = pre_idx
        return
    if kind == "packed":
        state, conv = val
        c.state = state
        c.converted = conv
        return
    raise ValueError(f"Unknown S=1 rollback kind: {kind!r}")


def record_s1_step(caches: list[Any], indices: list[int] | None = None) -> list[tuple[int, Any]]:
    targets = enumerate(caches) if indices is None else ((i, caches[i]) for i in indices)
    return [(i, _capture_s1_entry(c)) for i, c in targets]


def undo_s1_steps(
    caches: list[Any],
    journal: list[list[tuple[int, Any]]],
    keep_steps: int,
) -> None:
    """Rewind sequential `S == 1` writes backward from latest step down to `keep_steps`."""
    for step_snaps in reversed(journal[keep_steps:]):
        for i, snap in step_snaps:
            _restore_s1_entry(caches[i], snap)


def _forward_in_and_loop0(model: Any, part: DoryCachePartition, main_cache: list[Any], tok_arr: Any):
    from .mlx_models.dory import justnorm, loop_inject

    layers = model.backbone.layers
    plan = part.plan
    h = model.backbone.embeddings(tok_arr)
    for i in range(part.lo):
        c = main_cache[plan[(i, 0)]] if layers[i].is_attn else None
        h = layers[i](h, c)
    input_h = h
    h = loop_inject(input_h, input_h)
    for i in range(part.lo, part.hi):
        c = main_cache[plan[(i, 0)]] if layers[i].is_attn else None
        h = layers[i](h, c, None) if layers[i].is_attn else layers[i](h)
    state0 = justnorm(h)
    return input_h, state0


def _forward_output_and_logits(
    model: Any,
    part: DoryCachePartition,
    state: Any,
    out_cache_getter: Callable[[int], Any],
):
    import mlx.core as mx

    layers = model.backbone.layers
    h = state
    for i in range(part.hi, part.num_layers):
        c = out_cache_getter(i) if layers[i].is_attn else None
        h = layers[i](h, c)
    if model._ls is None:
        model._ls = model.logit_scale.astype(mx.float32) / model.args.initializer_range
        mx.eval(model._ls)
    return (model.lm_head(h).astype(mx.float32) * model._ls).astype(h.dtype)


def draft_step(
    model: Any,
    part: DoryCachePartition,
    main_cache: list[Any],
    draft_out: list[Any],
    tok_id: int,
):
    """Run one `S = 1` loop-0 draft pass (`in + loop0` shared, `draft_out` private) -> `(input_h, state0, logits)`."""
    import mlx.core as mx

    tok_arr = mx.array([[int(tok_id)]], dtype=mx.int32)
    input_h, state0 = _forward_in_and_loop0(model, part, main_cache, tok_arr)
    logits = _forward_output_and_logits(
        model,
        part,
        state0,
        lambda i: draft_out[part.out_layer_to_pos[i]],
    )
    return input_h, state0, logits


def draft_out_catchup(
    model: Any,
    part: DoryCachePartition,
    draft_out: list[Any],
    state0: Any,
) -> None:
    """Advance `draft_out` by one stashed `state0` (`dm` after an all-accept round) with zero `in`/`loop0` work."""
    import mlx.core as mx

    layers = model.backbone.layers
    h = state0
    for i in range(part.hi, part.num_layers):
        if layers[i].is_attn:
            h = layers[i](h, draft_out[part.out_layer_to_pos[i]])
        else:
            h = layers[i](h)
    mx.eval([c.state for c in draft_out if c is not None])


def verify_tail(
    model: Any,
    part: DoryCachePartition,
    main_cache: list[Any],
    last_tok_id: int,
    prev_input_h: list[Any],
    prev_state0: list[Any],
):
    """Compute `(in + loop0)` ONLY for `dm`, then evaluate `loop 1..L-1 + main_out` over `[y, d1..dm]` in batch."""
    import mlx.core as mx
    from .mlx_models.dory import justnorm, loop_inject

    tok_arr = mx.array([[int(last_tok_id)]], dtype=mx.int32)
    in_last, st_last = _forward_in_and_loop0(model, part, main_cache, tok_arr)
    input_h_all = mx.concatenate([*prev_input_h, in_last], axis=1)
    state = mx.concatenate([*prev_state0, st_last], axis=1)

    layers = model.backbone.layers
    plan = part.plan
    for loop in range(1, part.num_loops):
        h = loop_inject(state, input_h_all)
        for i in range(part.lo, part.hi):
            c = main_cache[plan[(i, loop)]] if layers[i].is_attn else None
            h = layers[i](h, c, None) if layers[i].is_attn else layers[i](h)
        state = justnorm(h)
    logits = _forward_output_and_logits(
        model,
        part,
        state,
        lambda i: main_cache[plan[(i, 0)]],
    )
    return logits, st_last


def _apply_processors(logits_2d: Any, ctx_tokens: list[int], logits_processors: list[Callable] | None):
    """Apply logits processors in model dtype, matching `mlx_lm.generate.generate_step`."""
    import mlx.core as mx

    x = logits_2d
    if logits_processors:
        ctx_arr = mx.array(ctx_tokens)
        for pr in logits_processors:
            x = pr(ctx_arr, x)
    return x


def _apply_processors_and_logprobs(logits_2d: Any, ctx_tokens: list[int], logits_processors: list[Callable] | None):
    import mlx.core as mx

    x = _apply_processors(logits_2d, ctx_tokens, logits_processors)
    return x - mx.logsumexp(x, axis=-1, keepdims=True)


def _pick_next_token(
    logits_2d: Any,
    ctx_tokens: list[int],
    logits_processors: list[Callable] | None,
    *,
    greedy: bool,
    dist_fn: Callable | None,
) -> tuple[int, Any | None]:
    """Select next token using `generate_step`-identical model-dtype logprobs (`(tok, None)` if greedy)."""
    import mlx.core as mx

    lp = _apply_processors_and_logprobs(logits_2d, ctx_tokens, logits_processors)
    if greedy:
        return int(mx.argmax(lp, axis=-1).item()), None
    probs = _normalized_probs_1d(dist_fn, lp)
    return _sample_from_probs(probs), probs


def make_mlx_probs_fn(temp: float = 1.0, top_p: float = 0.0, min_p: float = 0.0, top_k: int = 0) -> Callable:
    """Return a deterministic `[1, V] -> [1, V]` probability mapping matching `mlx_lm.sample_utils.make_sampler`."""
    import mlx.core as mx
    from mlx_lm import sample_utils as sample

    methods = []
    if 0.0 < float(top_p) < 1.0:
        tp = float(top_p)
        methods.append(lambda x, tp=tp: sample.apply_top_p(x, tp))
    if float(min_p) != 0.0:
        mp = float(min_p)
        methods.append(lambda x, mp=mp: sample.apply_min_p(x, mp, 1))
    if int(top_k) > 0:
        tk = int(top_k)
        methods.append(lambda x, tk=tk: sample.apply_top_k(x, tk) if tk < x.shape[-1] else x)
    inv_t = 1.0 / float(temp) if float(temp) > 0.0 else 1.0

    def probs_fn(logprobs: Any):
        x = logprobs
        for m in methods:
            x = m(x)
        return mx.softmax((x * inv_t).astype(mx.float32), axis=-1)

    return probs_fn


def _resolve_probs_fn(sampler: Any, probs_fn: Callable | None, temp: float | None):
    import mlx.core as mx

    if probs_fn is not None:
        return lambda logp: mx.maximum(probs_fn(logp).astype(mx.float32), 0.0)
    attached = getattr(sampler, "_bistro_probs_fn", None)
    if attached is not None:
        return lambda logp: mx.maximum(attached(logp).astype(mx.float32), 0.0)
    inv_t = 1.0 / float(temp) if (temp is not None and float(temp) > 0.0) else 1.0
    return lambda logp: mx.softmax(logp.astype(mx.float32) * inv_t, axis=-1)


def _normalized_probs_1d(probs_fn: Callable, logp_2d: Any):
    import mlx.core as mx

    p = probs_fn(logp_2d).reshape(-1).astype(mx.float32)
    s = mx.sum(p)
    return mx.where(s > 0, p / mx.maximum(s, 1e-38), mx.softmax(logp_2d.reshape(-1).astype(mx.float32), axis=-1))


def _sample_from_probs(probs_1d: Any) -> int:
    import mlx.core as mx

    safe_log = mx.where(probs_1d > 0.0, mx.log(mx.maximum(probs_1d, 1e-38)), -mx.inf)
    return int(mx.random.categorical(safe_log).item())


def leviathan_accept_or_resample(p_vec: Any, q_vec: Any, draft_tok: int, u: float | None = None) -> tuple[bool, int]:
    """Standard lossless speculative-sampling step (Leviathan et al. 2023): accept w.p. `min(1, p/q)`, else resample from `norm(max(p - q, 0))`."""
    import mlx.core as mx

    p_d = float(p_vec[draft_tok].item())
    q_d = float(q_vec[draft_tok].item())
    if q_d <= 0.0:
        acc_prob = 1.0 if p_d > 0.0 else 0.0
    else:
        acc_prob = min(1.0, p_d / q_d)
    draw = float(mx.random.uniform().item()) if u is None else float(u)
    if draw < acc_prob:
        return True, int(draft_tok)
    residual = mx.maximum(p_vec - q_vec, 0.0)
    res_sum = float(mx.sum(residual).item())
    if res_sum > 0.0:
        return False, _sample_from_probs(residual / res_sum)
    return False, _sample_from_probs(p_vec)


def self_spec_prefill(
    model: Any,
    main_cache: list[Any],
    prompt_prefix_ids: list[int],
    *,
    part: DoryCachePartition | None = None,
    draft_out: list[Any] | None = None,
    prefill_step_size: int = 512,
    stop: Callable[[], bool] | None = None,
) -> list[Any]:
    """Chunked prefill populating `main_cache` (`[in, loop0, loop1, main_out]`) and isolated `draft_out`."""
    import mlx.core as mx

    part = part or DoryCachePartition.from_model(model)
    draft_out = build_draft_out_caches(part, main_cache) if draft_out is None else draft_out
    cur_off = max((int(getattr(c, "offset", 0) or 0) for c in main_cache if c is not None), default=0)
    if cur_off > len(prompt_prefix_ids):
        raise ValueError(f"Cache offset ({cur_off}) exceeds prefix length ({len(prompt_prefix_ids)})")
    rest = prompt_prefix_ids[cur_off:]
    step = max(1, int(prefill_step_size))
    layers = model.backbone.layers
    plan = part.plan
    from .mlx_models.dory import justnorm, loop_inject

    while rest:
        if stop is not None and stop():
            break
        n = min(step, len(rest))
        chunk = mx.array(rest[:n], dtype=mx.int32)[None]
        input_h, state0 = _forward_in_and_loop0(model, part, main_cache, chunk)
        # Keep draft_out aligned on loop-0 states across prompt chunks.
        dh = state0
        for i in range(part.hi, part.num_layers):
            dh = layers[i](dh, draft_out[part.out_layer_to_pos[i]]) if layers[i].is_attn else layers[i](dh)
        # Complete recurrent loops 1..L-1 and main output caches on the exact same chunk.
        state = state0
        for loop in range(1, part.num_loops):
            h = loop_inject(state, input_h)
            for i in range(part.lo, part.hi):
                c = main_cache[plan[(i, loop)]] if layers[i].is_attn else None
                h = layers[i](h, c, None) if layers[i].is_attn else layers[i](h)
            state = justnorm(h)
        mh = state
        for i in range(part.hi, part.num_layers):
            mh = layers[i](mh, main_cache[plan[(i, 0)]]) if layers[i].is_attn else layers[i](mh)
        mx.eval([c.state for c in main_cache if c is not None] + [c.state for c in draft_out if c is not None])
        rest = rest[n:]
    return draft_out


def self_spec_generate(
    model: Any,
    cache: list[Any],
    prompt: list[int],
    max_tokens: int,
    *,
    max_k: int = 4,
    sampler: Callable | None = None,
    logits_processors: list[Callable] | None = None,
    probs_fn: Callable | None = None,
    temp: float | None = None,
    eos: set[int] | None = None,
    stop: Callable[[], bool] | None = None,
    gate: Loop0Gate | None = None,
    draft_out: list[Any] | None = None,
    stats_out: dict[str, Any] | None = None,
):
    """Yield `(token_id, from_draft)` losslessly using Dory `per_loop` loop-0 self-drafting.

    Expects `cache` (and optional paired `draft_out`) prefilled on `prompt[:-1]` (`offset == len(prompt) - 1`).
    If `cache` is empty (`offset == 0`) and `len(prompt) > 1`, `self_spec_prefill` runs automatically on
    `prompt[:-1]`.
    """
    import mlx.core as mx
    from .mlx_engine import can_rollback_cache, rollback_cache, snapshot_cache_rollback

    if max_tokens <= 0:
        if stats_out is not None and gate is not None:
            stats_out.update(gate.stats())
        return
    if not can_rollback_cache(cache):
        raise ValueError("Dory cache state does not support lossless speculative rollback")

    part = DoryCachePartition.from_model(model)
    costs = dory_layer_costs(model.args)
    if gate is None:
        gate = Loop0Gate(max_k=max_k, draft_ratio=costs["draft_ratio"])

    expected_prefill = max(0, len(prompt) - 1)
    cur_off = max((int(getattr(c, "offset", 0) or 0) for c in cache if c is not None), default=0)
    if cur_off < expected_prefill:
        draft_out = self_spec_prefill(model, cache, prompt[:-1], part=part, draft_out=draft_out, stop=stop)
    elif draft_out is None:
        draft_out = build_draft_out_caches(part, cache)
    if stop is not None and stop():
        if stats_out is not None:
            stats_out.update(gate.stats())
        return

    greedy = sampler is None or (temp is not None and float(temp) == 0.0)
    dist_fn = None if greedy else _resolve_probs_fn(sampler, probs_fn, temp)
    eos_set = set(eos or ())
    hist = list(prompt)
    y = int(prompt[-1])
    emitted = 0
    pending_draft_out_state0 = None
    layers = model.backbone.layers

    try:
        while emitted < max_tokens and not (stop is not None and stop()):
            k_round = min(gate.choose_k(), max_tokens - emitted)
            if k_round <= 0:
                # Gate disabled speculation: run stock 2-loop AR step with zero draft overhead.
                t_ar0 = time.perf_counter()
                ar_logits = model(mx.array([[y]], dtype=mx.int32), cache=cache)[:, -1, :]
                nxt, _ = _pick_next_token(ar_logits, hist, logits_processors, greedy=greedy, dist_fn=dist_fn)
                mx.eval([c.state for c in cache if c is not None])
                gate.record_ar_step((time.perf_counter() - t_ar0) * 1000.0)
                if stats_out is not None:
                    stats_out.update(gate.stats())
                hist.append(nxt)
                y = nxt
                emitted += 1
                yield nxt, False
                if nxt in eos_set:
                    break
                # Next wake-up probe will re-sync draft_out from main_out before drafting.
                pending_draft_out_state0 = "RESYNC"
                continue

            if pending_draft_out_state0 == "RESYNC":
                sync_draft_out_from_main(part, cache, draft_out)
                pending_draft_out_state0 = None
            elif pending_draft_out_state0 is not None:
                draft_out_catchup(model, part, draft_out, pending_draft_out_state0)
                pending_draft_out_state0 = None

            t_d0 = time.perf_counter()
            # Step j = 0: feed committed `y` through `in + loop0 + draft_out`.
            in_h0, st0_0, dlogits_0 = draft_step(model, part, cache, draft_out, y)
            d_tok, q_vec = _pick_next_token(dlogits_0[:, -1, :], hist, logits_processors, greedy=greedy, dist_fn=dist_fn)

            drafted_toks = [d_tok]
            q_vecs = [q_vec]
            in_list = [in_h0]
            st0_list = [st0_0]

            # Snapshot verify tail BEFORE any tail mutations (`tail_caches` sit at offset P).
            tail_caches = [cache[idx] for idx in part.tail_idx]
            snap_tail = snapshot_cache_rollback(tail_caches, copy_slot=False)
            undo_shared: list[list[tuple[int, Any]]] = []
            undo_draft: list[list[tuple[int, Any]]] = []

            # Steps j = 1 .. k_round - 1: draft remaining speculative tokens.
            draft_hist = list(hist) + [d_tok]
            if d_tok not in eos_set:
                for _ in range(1, k_round):
                    undo_shared.append(record_s1_step(cache, part.shared_idx))
                    undo_draft.append(record_s1_step(draft_out))
                    in_j, st0_j, dlogits_j = draft_step(model, part, cache, draft_out, drafted_toks[-1])
                    in_list.append(in_j)
                    st0_list.append(st0_j)
                    dj, qj = _pick_next_token(
                        dlogits_j[:, -1, :], draft_hist, logits_processors, greedy=greedy, dist_fn=dist_fn
                    )
                    drafted_toks.append(dj)
                    q_vecs.append(qj)
                    draft_hist.append(dj)
                    if dj in eos_set:
                        break
            t_d1 = time.perf_counter()

            m = len(drafted_toks)
            # Verify: run `dm` (`drafted_toks[-1]`) through shared `in + loop0`, then batched tail on `[y, d1..dm]`.
            t_v0 = time.perf_counter()
            undo_shared.append(record_s1_step(cache, part.shared_idx))
            vlogits_all, st0_last = verify_tail(model, part, cache, drafted_toks[-1], in_list, st0_list)
            mx.eval(vlogits_all, st0_last)

            # Acceptance loop over positions j = 0 .. m - 1.
            accepted = 0
            correction: int | None = None
            run_hist = list(hist)
            for j in range(m):
                dj = drafted_toks[j]
                if greedy:
                    scores_vj = _apply_processors_and_logprobs(vlogits_all[:, j, :], run_hist, logits_processors)
                    tj = int(mx.argmax(scores_vj, axis=-1).item())
                    if tj == dj:
                        accepted += 1
                        run_hist.append(dj)
                    else:
                        correction = tj
                        break
                else:
                    lp_vj = _apply_processors_and_logprobs(vlogits_all[:, j, :], run_hist, logits_processors)
                    pj = _normalized_probs_1d(dist_fn, lp_vj)
                    acc_j, tok_j = leviathan_accept_or_resample(pj, q_vecs[j], dj)
                    if acc_j:
                        accepted += 1
                        run_hist.append(dj)
                    else:
                        correction = tok_j
                        break
            t_v1 = time.perf_counter()
            gate.feedback(
                m,
                accepted,
                draft_ms=(t_d1 - t_d0) * 1000.0,
                verify_ms=(t_v1 - t_v0) * 1000.0,
            )

            # Determine exact emitted slice respecting `max_tokens` and `eos`.
            acc_toks = drafted_toks[:accepted]
            emit_seq: list[tuple[int, bool]] = []
            hit_stop_token = False
            for t in acc_toks:
                if emitted + len(emit_seq) >= max_tokens:
                    break
                emit_seq.append((t, True))
                if t in eos_set:
                    hit_stop_token = True
                    break

            bonus: int | None = None
            extra_tok: int | None = None
            if not hit_stop_token and emitted + len(emit_seq) < max_tokens:
                if correction is not None:
                    extra_tok = correction
                elif accepted == m:
                    bonus, _ = _pick_next_token(
                        vlogits_all[:, m, :], run_hist, logits_processors, greedy=greedy, dist_fn=dist_fn
                    )
                    extra_tok = bonus
                if extra_tok is not None:
                    emit_seq.append((extra_tok, False))
                    if extra_tok in eos_set:
                        hit_stop_token = True

            # Reconcile cache state to match `[y] + accepted_cached` (`n_keep = 1 + keep_acc`), so the last
            # yielded token becomes next `y` (never ahead of `hist`), preserving `cache.offset <= len(prompt + out)`.
            keep_acc = sum(1 for _, is_draft in emit_seq if is_draft)
            if extra_tok is None:
                # Stopped right on an EOS or `max_tokens` boundary inside `acc_toks`; keep preceding verified prefix.
                keep_acc = max(0, keep_acc - 1)
            n_keep = 1 + keep_acc
            n_fed = m + 1
            if n_keep < n_fed:
                rollback_cache(tail_caches, snap_tail, n_fed=n_fed, n_keep=n_keep)
                undo_s1_steps(cache, undo_shared, keep_steps=keep_acc)
                if keep_acc < len(undo_draft):
                    undo_s1_steps(draft_out, undo_draft, keep_steps=keep_acc)
                pending_draft_out_state0 = None
            else:
                _compact_rotating_cache(tail_caches)
                pending_draft_out_state0 = st0_last

            if stats_out is not None:
                stats_out.update(gate.stats())
            for tok, flag in emit_seq:
                hist.append(tok)
                y = tok
                emitted += 1
                yield tok, flag
            if hit_stop_token or emitted >= max_tokens:
                break
    except GeneratorExit:
        mx.eval([c.state for c in cache if c is not None])
        raise
    else:
        mx.eval([c.state for c in cache if c is not None])
    finally:
        if stats_out is not None:
            stats_out.update(gate.stats())
