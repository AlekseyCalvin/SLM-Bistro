"""Pooled cross-layer MoE expert bank, prefill conveyor, 20-tracker eviction,
counterfactual HintGate, headroom-gated direct I/O, and windowed optimistic
zero-spin hit execution (A1+A2 fork beside legacy per-layer `offload.Experts`).

Clean-room implementation of five coupled mechanisms:
1. Cross-layer pooled slot bank (`PooledDirectory`): layers of matching tensor
   geometry share one slot bank `[0 .. N_hot - 1]` so skewed MoE layers hold
   more slots while flat layers yield theirs, with fixed granule step sizing and
   drop-first-then-preadv shrink to avoid transient 2x peak-RAM spikes.
2. Reserved prefill conveyor (`[N_hot .. N_hot + N_conv - 1]`): prefill chunks
   run hot hits first from the hot bank and stream cold experts through the
   double-buffered conveyor without wiping the hot decode cache; optional prompt
   seeding promotes a prefill expert only when its expected future uses strictly
   beat the coldest hot victim.
3. Online 20-tracker half-life race (`TwentyTrackerRanker`): 10 half-lives
   `(0, 1, 2, 4, 8, 16, 32, 64, 128, 256)` x `{per-layer, group-pooled}` scored
   by exponentially decayed miss counts (`MISS_HALF_LIFE = 128`) and combined via
   softmax weights to compute turnover-horizon expected future uses.
4. Counterfactual `HintGate` + non-blocking `settle_needed`: tracks exclusive
   catches per `(layer, lead)` and gates router-ahead prefetch on a Wilson/Poisson
   lower confidence bound; never blocks on in-flight prefetches for experts not
   needed by the current layer, and never evicts a hotter banked expert.
5. Headroom-gated direct I/O (`DirectFilePool`) + adaptive Windowed Optimistic
   Zero-Spin Execution (`OptimisticWindowController`): switches file reads to
   `F_NOCACHE` + `F_RDAHEAD=0` (macOS) only when `headroom.constrained()` is True
   (keeping full macOS file-cache speed when RAM is plentiful), and executes MoE
   layer windows of size `W in {1, 2, 4, 8, L}` lazily on GPU with ONE `mx.eval`
   per window, rolling back cleanly from the exact first missed layer `j` on miss.

Top-level imports are host-safe (stdlib + NumPy only; MLX is imported lazily).
"""
from __future__ import annotations

import concurrent.futures as cf
import fcntl
import gc
import math
import os
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np

MB = 1 << 20
GB = 1 << 30
HALF_LIVES = (0, 1, 2, 4, 8, 16, 32, 64, 128, 256)
MISS_HALF_LIFE = 128.0
COALESCE_MAX_BYTES = 128 << 10   # 128 KiB coalesced read unit
F_NOCACHE = 48                   # macOS fcntl(fd, F_NOCACHE, 1)
F_RDAHEAD = 45                   # macOS fcntl(fd, F_RDAHEAD, 0)


# ─────────────────────────────────────────────────────────────────────────────
# 1. Online 20-Tracker Half-Life Eviction Ranker (Pure NumPy, O(k) per step)
# ─────────────────────────────────────────────────────────────────────────────

class TwentyTrackerRanker:
    """20 competing trackers: 10 half-lives x {per-layer, group-pooled} with
    online miss-weighted softmax combination, per-layer token clocks (preventing
    cyclic round-robin self-eviction of layer l+1), precomputed float32 decay LUTs,
    and bias-corrected [0, 1] per-token usage probability estimates."""

    _LUT_MAX = 2048
    _MISS_EVAL_STRIDE = 4

    def __init__(self, num_layers: int, num_experts: int, total_hot_slots: int):
        self.L = int(num_layers)
        self.E = int(num_experts)
        self.K = max(1, int(total_hot_slots))
        self.n_hl = len(HALF_LIVES)
        self.n_trackers = self.n_hl * 2

        # Per-token decay per half-life; half-life 0 = pure recency (1 / (1 + dt))
        self.decays = np.array(
            [0.0 if h == 0 else (0.5 ** (1.0 / float(h))) for h in HALF_LIVES],
            dtype=np.float32,
        )
        # Precomputed float32 decay & Laplace-smoothed bias-correction LUTs (zero np.power calls in hot path).
        # Using `t_pos + 1.0` adds 1 virtual prior step so a single 1/1 observation (~0.50-0.67) never ties
        # or beats a 20/20 proven hot expert (~0.98) due to float32 accumulation rounding.
        dts = np.arange(self._LUT_MAX, dtype=np.float64)
        self._decay_lut = np.zeros((self.n_hl, self._LUT_MAX), dtype=np.float32)
        self._decay_lut[0, 0] = 1.0
        self._inv_norm_lut = np.ones((self.n_hl, self._LUT_MAX), dtype=np.float32)
        t_pos = np.maximum(1.0, dts)
        for idx in range(1, self.n_hl):
            d = float(0.5 ** (1.0 / float(HALF_LIVES[idx])))
            self._decay_lut[idx] = np.power(d, dts).astype(np.float32)
            self._inv_norm_lut[idx] = ((1.0 - d) / (1.0 - np.power(d, t_pos + 1.0))).astype(np.float32)
        self._rec_lut = (1.0 / (1.0 + dts)).astype(np.float32)

        # Lazy per-expert decayed activity indexed by per-layer token clock (`layer_step[l]`)
        self.activity = np.zeros((self.n_hl, self.L, self.E), dtype=np.float32)
        self.last_layer_step = np.full((self.L, self.E), -1, dtype=np.int32)
        self.last_step = np.zeros((self.L, self.E), dtype=np.int64)
        self.layer_step = np.zeros(self.L, dtype=np.int32)
        self.global_step = 0
        self.total_misses = 0
        self._miss_events = 0

        # Exponentially decayed miss counters for all 20 trackers (0..9 per-layer, 10..19 pooled)
        self.tracker_miss = np.zeros(self.n_trackers, dtype=np.float64)
        self._miss_decay = 0.5 ** (1.0 / MISS_HALF_LIFE)
        self._weights = np.full(self.n_trackers, 1.0 / self.n_trackers, dtype=np.float32)
        self._w_layer = self._weights[: self.n_hl]
        self._w_pool = self._weights[self.n_hl :]
        # Inverse of running per-layer peak probability so per-layer normalized scores sit in [0, 1]
        self.layer_peak = np.ones((self.n_hl, self.L), dtype=np.float32)
        self._inv_layer_peak = np.ones((self.n_hl, self.L), dtype=np.float32)

    def _decay_factors(self, dt_int: np.ndarray) -> np.ndarray:
        """Look up `decays[:, None] ** dt[None, :]` in O(N) via precomputed LUT (shape [n_hl, N])."""
        idx = np.minimum(np.maximum(dt_int, 0), self._LUT_MAX - 1)
        return self._decay_lut[:, idx]

    def _recompute_weights(self) -> None:
        m = self.tracker_miss
        shifted = -(m - float(np.min(m))) * 0.5
        shifted = np.clip(shifted, -30.0, 0.0)
        ex = np.exp(shifted)
        s = float(np.sum(ex))
        w = (ex / s) if s > 0.0 else np.full(self.n_trackers, 1.0 / self.n_trackers)
        self._weights = w.astype(np.float32)
        self._w_layer = self._weights[: self.n_hl]
        self._w_pool = self._weights[self.n_hl :]

    def turnover_horizon(self) -> float:
        """Empirical turnover horizon tau = K * T / (M + 1) in global layer steps."""
        return float(self.K * max(1, self.global_step)) / float(self.total_misses + 1)

    def _prob_matrix(self, layers: np.ndarray, experts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Compute `(per_layer [10, N], pooled [10, N])` float32 probabilities with minimal temp allocations."""
        last_s = self.last_layer_step[layers, experts]
        cur_s = self.layer_step[layers]
        max_lut = self._LUT_MAX - 1
        dt_c = cur_s - last_s
        np.maximum(dt_c, 0, out=dt_c)
        np.minimum(dt_c, max_lut, out=dt_c)
        unseen = last_s < 0
        has_unseen = bool(np.any(unseen))
        if has_unseen:
            dt_c[unseen] = max_lut

        cur_c = np.maximum(cur_s, 1)
        np.minimum(cur_c, max_lut, out=cur_c)
        prob = self.activity[:, layers, experts] * self._decay_lut[:, dt_c]
        prob *= self._inv_norm_lut[:, cur_c]
        np.minimum(prob, np.float32(1.0), out=prob)
        rec = self._rec_lut[dt_c]
        if has_unseen:
            rec = np.where(unseen, np.float32(0.0), rec)
        prob[0] = rec

        per_layer = prob * self._inv_layer_peak[:, layers]
        np.minimum(per_layer, np.float32(1.0), out=per_layer)
        return per_layer, prob

    def tracker_scores_for_pairs(self, layers: np.ndarray, experts: np.ndarray) -> np.ndarray:
        """Return calibrated [20, N] per-token usage probability estimates in [0, 1] using per-layer clocks."""
        if layers.shape[0] == 0:
            return np.zeros((self.n_trackers, 0), dtype=np.float32)
        per_layer, prob = self._prob_matrix(layers, experts)
        return np.vstack([per_layer, prob])  # [20, N]

    def next_step_prob(self, layers: np.ndarray, experts: np.ndarray) -> np.ndarray:
        """Calibrated combined probability in [0, 1] that each `(layer, expert)` runs on its next pass."""
        if layers.shape[0] == 0:
            return np.zeros(0, dtype=np.float32)
        per_layer, prob = self._prob_matrix(layers, experts)
        return (self._w_layer @ per_layer) + (self._w_pool @ prob)

    def expected_uses(self, layers: np.ndarray, experts: np.ndarray) -> np.ndarray:
        """Combined expected future uses over the turnover horizon for `(layer, expert)` pairs."""
        if layers.shape[0] == 0:
            return np.zeros(0, dtype=np.float32)
        tau_scale = np.float32(min(64.0, max(1.0, self.turnover_horizon() / max(1.0, float(self.L)))))
        return self.next_step_prob(layers, experts) * tau_scale

    def record_access(
        self,
        layer: int,
        experts: np.ndarray,
        counts: np.ndarray | None = None,
        *,
        missed_experts: np.ndarray | None = None,
        resident_layers: np.ndarray | None = None,
        resident_experts: np.ndarray | None = None,
    ) -> bool:
        """Update per-layer clock & activity for `experts`, and score the 20 trackers on misses.
        Returns `True` when tracker softmax weights changed (signalling callers to refresh cached scores)."""
        self.global_step += 1
        self.layer_step[layer] += 1
        cur_ls = int(self.layer_step[layer])
        weights_changed = False

        # Score the 20 trackers BEFORE updating missed experts' activity (fair online evaluation,
        # strided every `_MISS_EVAL_STRIDE` miss events after warmup to keep CPU planning <0.5 ms/tok).
        if (
            missed_experts is not None
            and missed_experts.size > 0
            and resident_layers is not None
            and resident_layers.size > 0
        ):
            self.total_misses += int(missed_experts.size)
            self._miss_events += 1
            if self._miss_events <= 8 or (self._miss_events % self._MISS_EVAL_STRIDE == 0):
                self.tracker_miss *= self._miss_decay
                m_layers = np.full(missed_experts.shape[0], layer, dtype=np.int32)
                m_scores = self.tracker_scores_for_pairs(m_layers, missed_experts)  # [20, M]
                r_n = resident_layers.shape[0]
                if r_n > 32:
                    step = max(1, r_n // 32)
                    rl = resident_layers[::step][:32]
                    re = resident_experts[::step][:32]
                else:
                    rl, re = resident_layers, resident_experts
                r_scores = self.tracker_scores_for_pairs(rl, re)  # [20, R]
                kth = max(0, min(r_scores.shape[1] - 1, int(0.15 * (r_scores.shape[1] - 1))))
                thresh = np.partition(r_scores, kth, axis=1)[:, kth : kth + 1]  # [20, 1]
                penalties = np.sum(m_scores <= thresh, axis=1).astype(np.float64)
                self.tracker_miss += penalties
                self._recompute_weights()
                weights_changed = True

        exp = np.asarray(experts, dtype=np.intp)
        if exp.size == 0:
            return weights_changed
        if counts is None:
            w = np.ones(exp.shape[0], dtype=np.float32)
        else:
            c_arr = np.asarray(counts, dtype=np.float32)
            c_max = float(np.max(c_arr)) if c_arr.size else 1.0
            w = c_arr / np.float32(max(1.0, c_max))

        prev_ls = self.last_layer_step[layer, exp]
        if np.all(prev_ls >= 0):
            dt_int = cur_ls - prev_ls
            np.maximum(dt_int, 0, out=dt_int)
            np.minimum(dt_int, self._LUT_MAX - 1, out=dt_int)
            updated = self.activity[:, layer, exp] * self._decay_lut[:, dt_int] + w[None, :]
        else:
            dt_int = np.where(prev_ls >= 0, np.maximum(0, cur_ls - prev_ls), 0)
            df = self._decay_factors(dt_int)  # [10, N]
            prev_act = np.where(prev_ls[None, :] >= 0, self.activity[:, layer, exp], np.float32(0.0))
            updated = prev_act * df + w[None, :]
        self.activity[:, layer, exp] = updated
        self.last_layer_step[layer, exp] = cur_ls
        self.last_step[layer, exp] = self.global_step

        # Smooth per-layer peak probability estimate in [0.05, 1.0]
        inv_norm_col = self._inv_norm_lut[:, min(cur_ls, self._LUT_MAX - 1)]
        peak_now = np.minimum(np.float32(1.0), np.max(updated, axis=1) * inv_norm_col)
        peak_now[0] = np.float32(1.0)
        new_peak = self.layer_peak[:, layer] * np.float32(0.90) + peak_now * np.float32(0.10)
        self.layer_peak[:, layer] = new_peak
        self._inv_layer_peak[:, layer] = np.float32(1.0) / np.maximum(np.float32(0.05), new_peak)
        return weights_changed

    def winning_tracker_summary(self) -> str:
        best = int(np.argmax(self._weights))
        scope = "layer" if best < self.n_hl else "pool"
        hl = HALF_LIVES[best % self.n_hl]
        return f"{scope}-hl{hl}({self._weights[best]:.2f})"


# ─────────────────────────────────────────────────────────────────────────────
# 2. Counterfactual HintGate (Exclusive-Catch Wilson/Poisson Confidence Gate)
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class _LeadStats:
    predictions: float = 0.0
    exclusive_catches: float = 0.0
    false_positives: float = 0.0
    passes: int = 0
    ticks: int = 0
    enabled: bool = True
    last_probe_tick: int = 0


class HintGate:
    """Gates router-ahead prefetch per `(src_layer, lead)` using counterfactual
    cold-catch precision (`|cold_pred & needed| / |cold_pred|`) and an empirical
    lower confidence bound, with periodic probe ticks so disabled leads can recover."""

    PROBE_EVERY = 32
    DECAY = 0.985

    def __init__(self, cost_ratio: float = 0.30, min_samples: int = 6):
        self.cost_ratio = float(cost_ratio)
        self.min_samples = int(min_samples)
        self._stats: dict[tuple[int, int], _LeadStats] = {}
        self._pending_hints: dict[int, list[tuple[int, int, set[int]]]] = {}

    def _entry(self, src_layer: int, lead: int) -> _LeadStats:
        key = (src_layer, lead)
        st = self._stats.get(key)
        if st is None:
            st = self._stats[key] = _LeadStats()
        return st

    def should_predict(self, src_layer: int, lead: int) -> bool:
        """True when `(src_layer, lead)` is enabled or due for a lightweight exploration probe."""
        st = self._entry(src_layer, lead)
        st.ticks += 1
        if st.passes < self.min_samples or st.enabled:
            return True
        if (st.ticks - st.last_probe_tick) >= self.PROBE_EVERY:
            st.last_probe_tick = st.ticks
            return True
        return False

    def record_prediction(self, src_layer: int, lead: int, target_layer: int, predicted: set[int]) -> None:
        st = self._entry(src_layer, lead)
        st.passes += 1
        st.last_probe_tick = st.ticks
        self._pending_hints.setdefault(target_layer, []).append((src_layer, lead, set(predicted)))

    def capture_cold_preds(self, target_layer: int, look_l: np.ndarray) -> list[tuple[int, int, set[int]]] | None:
        """Pop pending hints for `target_layer` and filter to cold-only predictions in O(k) without
        allocating a full resident set."""
        hints = self._pending_hints.pop(target_layer, None)
        if not hints:
            return None
        out: list[tuple[int, int, set[int]]] = []
        for src_layer, lead, pred in hints:
            cold = {e for e in pred if int(look_l[e]) < 0}
            if cold:
                out.append((src_layer, lead, cold))
        return out or None

    def observe_cold_preds(self, cold_hints: list[tuple[int, int, set[int]]] | None, needed: set[int]) -> None:
        """Score pre-captured cold predictions against actual `needed` experts."""
        if not cold_hints:
            return
        for src_layer, lead, cold_pred in cold_hints:
            st = self._entry(src_layer, lead)
            st.predictions *= self.DECAY
            st.exclusive_catches *= self.DECAY
            st.false_positives *= self.DECAY

            catches = len(cold_pred & needed)
            fps = len(cold_pred) - catches
            st.predictions += float(len(cold_pred))
            st.exclusive_catches += float(catches)
            st.false_positives += float(fps)

            if st.passes >= self.min_samples and st.predictions >= 1.0:
                n = st.predictions
                p_hat = st.exclusive_catches / n
                z = math.sqrt(2.0 * math.log(1.0 + max(1.0, float(st.passes)) / 2.0))
                z = min(z, 1.8)
                se = math.sqrt(max(1e-9, p_hat * (1.0 - p_hat) / n))
                lcb = p_hat - 0.5 * z * se
                st.enabled = lcb >= self.cost_ratio

    def observe_target(self, target_layer: int, needed: set[int], already_hot: set[int]) -> None:
        """Score every pending hint aimed at `target_layer` strictly on cold prefetch candidates."""
        hints = self._pending_hints.pop(target_layer, None)
        if not hints:
            return
        cold_hints = [(src, lead, pred - already_hot) for src, lead, pred in hints]
        cold_hints = [(src, lead, cp) for src, lead, cp in cold_hints if cp]
        self.observe_cold_preds(cold_hints, needed)

    def expected_hit_prob(self, src_layer: int, lead: int) -> float:
        st = self._entry(src_layer, lead)
        if st.predictions < 1.0:
            return 0.65
        return max(0.0, min(1.0, st.exclusive_catches / st.predictions))

    def summary(self) -> dict[str, int]:
        en = sum(1 for st in self._stats.values() if st.enabled)
        return {"leads_total": len(self._stats), "leads_enabled": en}


# ─────────────────────────────────────────────────────────────────────────────
# 3. Adaptive Windowed Optimistic Zero-Spin Controller
# ─────────────────────────────────────────────────────────────────────────────

def sync_opt_enabled(
    explicit: bool | None = None,
    *,
    all_fit: bool = False,
    mode: str = "pooled",
) -> bool:
    """Resolve whether Round N3 router-sync optimization (per-layer speculative skip + piggyback
    miss check + batched expert I/O) is active.

    Precedence:
      1. Explicit `explicit: bool` argument.
      2. Explicit non-empty `BISTRO_MOE_SYNC_OPT` env var (`1`/`true`/`on`/`yes` vs `0`/`false`/`off`/`no`).
      3. Load-time default: ON only in `legacy` mode when every routed expert fits (`all_fit=True`);
         OFF in `pooled` mode and on tight pools.
    """
    if explicit is not None:
        return bool(explicit)
    raw = os.environ.get("BISTRO_MOE_SYNC_OPT")
    if raw is not None and raw.strip() != "":
        return raw.strip().lower() in ("1", "true", "on", "yes")
    return bool(all_fit and str(mode).lower() == "legacy")


def async_overlap_enabled(explicit: bool | None = None) -> bool:
    """Whether per-layer `mx.async_eval(out)` overlap on SwitchGLU is active.
    Always defaults OFF when `BISTRO_MOE_ASYNC_OVERLAP` is unset; explicit env/arg wins."""
    if explicit is not None:
        return bool(explicit)
    raw = os.environ.get("BISTRO_MOE_ASYNC_OVERLAP")
    if raw is not None and raw.strip() != "":
        return raw.strip().lower() in ("1", "true", "on", "yes")
    return False


def format_opt_tag(sync_opt: bool, async_overlap: bool, *, all_fit: bool = False) -> str:
    """Compact summary fragment describing active MoE router-sync / overlap flags for `Offload.summary()`."""
    if sync_opt and async_overlap:
        return " · sync_opt+async (all-fit)" if all_fit else " · sync_opt+async"
    if sync_opt:
        return " · sync_opt (all-fit)" if all_fit else " · sync_opt"
    if async_overlap:
        return " · async_overlap"
    return " · sync_opt off"


def format_offload_expert_summary(off: Any) -> str:
    """Format the expert-cache summary line for `Offload.summary()` (host-safe, zero MLX imports)."""
    gb = float(1 << 30)
    pooled_banks = getattr(off, "_pooled_banks", None) or []
    experts = getattr(off, "experts", None) or []
    src = getattr(off, "src", "shards")
    if pooled_banks:
        h = sum(C.hits for C, _ in experts)
        m = sum(C.misses for C, _ in experts)
        pf = sum(C.prefetched for C, _ in experts)
        pu = sum(C.pf_used for C, _ in experts)
        rd = sum(C.read_bytes for C, _ in experts)
        b0 = pooled_banks[0]
        wc = b0.window_ctrl
        conv = sum(b.directory.conveyor_reads for b in pooled_banks)
        opt_info = format_opt_tag(b0.sync_opt, b0.async_overlap, all_fit=b0.directory.all_fit)
        win_info = f" · W={wc.window_size} (saved {wc.syncs_saved} syncs)"
        conv_info = f" · conveyor {conv}" if conv else ""
        io_pool = getattr(off, "_io_pool", None)
        dio = getattr(io_pool, "direct_reads", 0) if io_pool is not None else 0
        dio_info = f" · direct_io {dio}" if dio else ""
        return (
            f"pooled bank {b0.directory.hot_cap}+{b0.directory.conv_cap}/{b0.L * b0.E} · "
            f"hits {h / max(1, h + m):.0%} · prefetched {pf} (used {pu / max(1, pf):.0%}){opt_info}"
            f"{win_info}{conv_info}{dio_info} · read {rd / gb:.2f} GB from {src}"
        )
    if experts:
        h = sum(C.hits for C, _ in experts)
        m = sum(C.misses for C, _ in experts)
        pf = sum(C.prefetched for C, _ in experts)
        pu = sum(C.pf_used for C, _ in experts)
        rd = sum(C.read_bytes for C, _ in experts)
        C0 = experts[0][0]
        legacy_groups = getattr(off, "_legacy_groups", None) or []
        saved = sum(g.window_ctrl.syncs_saved for g in legacy_groups)
        g0 = legacy_groups[0] if legacy_groups else None
        opt_info = format_opt_tag(
            bool(g0.sync_opt if g0 is not None else getattr(off, "_sync_opt", C0._sync_opt)),
            bool(g0.async_overlap if g0 is not None else getattr(off, "_async_overlap", False)),
            all_fit=bool(g0.all_fit if g0 is not None else False),
        )
        win_info = f" · saved {saved} syncs" if saved else ""
        return (
            f"expert cache {C0.cap}/{C0.E} per layer · hits {h / max(1, h + m):.0%} · prefetched {pf} "
            f"(used {pu / max(1, pf):.0%}){opt_info}{win_info} · read {rd / gb:.2f} GB from {src}"
        )
    return ""


# ─────────────────────────────────────────────────────────────────────────────
# 3b. Load-time expert-cache choice in the shared chooser receipt shape
# ─────────────────────────────────────────────────────────────────────────────

def expert_cache_choice_receipt(*, mode: str, slots: int, num_experts: int, sync_opt: bool,
                                async_overlap: bool, slots_fixed: bool = False) -> dict[str, Any]:
    """Report the expert-cache settings chosen at load, in `kernel_chooser`'s receipt shape.

    The choice comes from the load-time rule (`sync_opt_enabled`, `async_overlap_enabled`) and
    the slot plan; nothing is measured on the person's load.
    """
    pooled = str(mode).strip().lower() == "pooled"
    E = max(1, int(num_experts))
    cap = max(1, min(E, int(slots)))
    fits = cap >= E
    title = "Pooled expert bank" if pooled else "Expert cache"
    label = f"{title} · {cap}/{E} slots · {format_opt_tag(sync_opt, async_overlap, all_fit=fits and sync_opt).lstrip(' ·')}"
    if any((os.environ.get(name) or "").strip()
           for name in ("BISTRO_MOE_SYNC_OPT", "BISTRO_MOE_ASYNC_OVERLAP", "BISTRO_EXPERT_CACHE")):
        rule = "Set by the environment"
    elif sync_opt and fits:
        rule = "Every routed expert fits, so the router is read once per token"
    else:
        rule = "Router reads stay per layer while some experts stream from disk"
    reason = f"{rule}. {cap} of {E} expert slots per layer, " + (
        "as set for this load." if slots_fixed else "from the memory available at load.")
    config = {"mode": "pooled" if pooled else "legacy", "slots": cap, "slots_fixed": bool(slots_fixed),
              "sync_opt": bool(sync_opt), "async_overlap": bool(async_overlap), "all_fit": fits}
    return {"winner": "builtin", "label": label, "version": "expert-cache-v1", "cached": False,
            "reason": reason, "rows": [{"id": "builtin", "label": label, "setup_seconds": {}, "cases": {},
                                         "outcome": "kept", "reason": reason, "config": config}],
            "expert_cache": config}



class _SpecRollback(Exception):
    """Lightweight internal signal raised when a piggybacked speculative miss check detects a miss
    in an earlier layer, unwinding cleanly to the enclosing block wrapper for exact cache restore & replay."""

    def __init__(self, first_miss: int, start_x: Any, replay_entries: list, replay_known: tuple[int, np.ndarray]):
        self.first_miss = first_miss
        self.start_x = start_x
        self.replay_entries = replay_entries
        self.replay_known = replay_known


class OptimisticWindowController:
    """Chooses both the coarse optimistic window size `W in {1, 2, 4, L}` and fine-grained
    per-layer speculative skipping (`should_skip_layer`) from measured per-layer all-hit
    probabilities and lookahead-prefetch benefit.

    Cost model (M3 decode: single-layer GPU time `g ~ 0.50 ms`, Metal sync barrier `s ~ 1.00 ms`):
      Extending an open speculative run past layer `l` saves `P_joint * s` and risks
      `(1 - P_joint) * g + pf_loss(l+1)`, so we skip layer `l` iff:
          P_joint = run_joint_p * p_native[l] >= (g + 0.90 * pf_benefit[l+1]) / (g + s).
    - When every expert hits (`p_native -> 1, pf_benefit -> 0`): skips all `L - 1` layers -> <= 1 sync/token!
    - When hot and cold layers coexist: hot layers skip and piggyback their miss check FOR FREE onto the next
      cold syncing layer's `mx.eval`, while cold layers keep `W = 1` + router-ahead prefetch!
    """

    def __init__(self, num_moe_layers: int, forced_window: int = 0, *, sync_opt: bool = False, all_fit: bool = False):
        self.L = max(1, int(num_moe_layers))
        self.forced_window = int(forced_window)
        self.sync_opt = bool(sync_opt)
        self.all_fit = bool(self.sync_opt and all_fit)
        self.layer_hit_ema = 0.50
        # Start conservatively on tight pools (0.40 -> won't thrash rollbacks at 32/16/8 slots),
        # and optimistic when all experts fit under sync_opt (`all_fit=True`: 0.85 -> locks onto 1 sync/tok).
        p0 = 0.85 if self.all_fit else 0.40
        self.layer_native_p = np.full(self.L, p0, dtype=np.float32)
        self.layer_post_pf_p = np.full(self.L, p0 + 0.05, dtype=np.float32)
        self.steps = 0
        self.windows_run = 0
        self.windows_clean = 0
        self.windows_rolled_back = 0
        self.syncs_saved = 0
        self.syncs_total = 0
        self.layers_executed = 0

    @property
    def window_size(self) -> int:
        if self.forced_window > 0:
            return min(self.L, self.forced_window)
        if self.L <= 1:
            return 1
        p = self.layer_hit_ema
        if p >= 0.96:
            return self.L
        if p >= 0.88:
            return min(self.L, 4)
        if p >= 0.72:
            return min(self.L, 2)
        return 1

    def wants_lead2_prefetch(self, src_li: int) -> bool:
        """True only when `src_li + 1` is natively hot enough (>= 90%) to skip its sync without
        blocking on prefetches (grounded in M3 MLX `round_trip_s = 0.342 ms` vs ~2.8 ms rollback)."""
        if not self.sync_opt or self.all_fit or self.forced_window == 1:
            return False
        nxt = src_li + 1
        if nxt + 1 >= self.L:
            return False
        return float(self.layer_native_p[nxt]) >= 0.90

    def should_skip_layer(
        self,
        li: int,
        run_len: int,
        run_joint_p: float,
        *,
        is_last: bool = False,
    ) -> tuple[bool, float]:
        """Return `(enter_speculative, next_joint_p)` for layer `li`.

        K2 cost model (measured Apple M3 MLX `round_trip_s = 0.342 ms`, rollback + replay ~ 2.8 ms):
        - When `all_fit=True`: skips all `L - 1` layers -> exact 1.00 sync/decode-token.
        - When `all_fit=False`: skips ONLY natively hot layers (`p_native >= 0.90`) without ever
          blocking on `wait_all=True` prefetches, avoiding the 1.7-2.1 rollback/tok thrashing that
          costs 5-11 ms/tok against a 0.342 ms round-trip saving.
        """
        if not self.sync_opt or self.forced_window == 1 or self.L <= 1:
            return False, 1.0
        p_li = float(self.layer_native_p[li])
        next_p = run_joint_p * p_li
        if self.forced_window > 1:
            w = min(self.L, self.forced_window)
            if is_last:
                return (run_len > 0), next_p
            return (run_len + 1 < w), next_p
        if self.all_fit:
            if is_last:
                return (run_len > 0 and next_p >= 0.30), next_p
            return (next_p >= 0.35), next_p
        if is_last:
            return (run_len > 0 and next_p >= 0.88), next_p
        pf_benefit = max(0.0, float(self.layer_post_pf_p[li + 1] - self.layer_native_p[li + 1])) if (li + 1 < self.L) else 0.0
        thresh = min(0.97, 0.90 + 0.25 * pf_benefit)
        if next_p >= thresh:
            return True, next_p
        return False, 1.0

    def observe_window(
        self,
        window_len: int,
        first_miss_pos: int | None,
        *,
        layer_indices: list[int] | None = None,
        piggybacked: bool = False,
        is_compulsory: bool = False,
        had_pf_at_0: bool = False,
    ) -> None:
        self.windows_run += 1
        self.steps += 1
        hit_a = 0.50 if self.all_fit else 0.35
        miss_keep = 0.92 if (self.all_fit or is_compulsory) else 0.65
        if first_miss_pos is None:
            self.windows_clean += 1
            self.syncs_saved += window_len if piggybacked else max(0, window_len - 1)
            for idx in range(window_len):
                self.layer_hit_ema = self.layer_hit_ema * 0.88 + 0.12
                if layer_indices is not None and idx < len(layer_indices):
                    li = layer_indices[idx]
                    self.layer_post_pf_p[li] = np.float32(float(self.layer_post_pf_p[li]) * (1.0 - hit_a) + hit_a)
                    if self.all_fit or idx > 0 or not had_pf_at_0:
                        self.layer_native_p[li] = np.float32(float(self.layer_native_p[li]) * (1.0 - hit_a) + hit_a)
        else:
            self.windows_rolled_back += 1
            self.syncs_saved += max(0, first_miss_pos)
            for idx in range(first_miss_pos):
                self.layer_hit_ema = self.layer_hit_ema * 0.88 + 0.12
                if layer_indices is not None and idx < len(layer_indices):
                    li = layer_indices[idx]
                    self.layer_post_pf_p[li] = np.float32(float(self.layer_post_pf_p[li]) * (1.0 - hit_a) + hit_a)
                    if self.all_fit or idx > 0 or not had_pf_at_0:
                        self.layer_native_p[li] = np.float32(float(self.layer_native_p[li]) * (1.0 - hit_a) + hit_a)
            self.layer_hit_ema = self.layer_hit_ema * 0.88
            if layer_indices is not None and first_miss_pos < len(layer_indices):
                li = layer_indices[first_miss_pos]
                self.layer_native_p[li] = np.float32(float(self.layer_native_p[li]) * miss_keep)
                self.layer_post_pf_p[li] = np.float32(float(self.layer_post_pf_p[li]) * miss_keep)

    def observe_exact_layer(
        self,
        had_miss: bool,
        *,
        layer: int | None = None,
        had_miss_after_pf: bool | None = None,
        is_compulsory: bool = False,
    ) -> None:
        self.steps += 1
        self.layer_hit_ema = self.layer_hit_ema * 0.90 + (0.0 if had_miss else 0.10)
        if layer is not None and 0 <= layer < self.L:
            hit_a = 0.50 if self.all_fit else 0.35
            miss_keep = 0.92 if (self.all_fit or is_compulsory) else 0.65
            cur_n = float(self.layer_native_p[layer])
            self.layer_native_p[layer] = np.float32(cur_n * miss_keep if had_miss else (cur_n * (1.0 - hit_a) + hit_a))
            post = had_miss if had_miss_after_pf is None else had_miss_after_pf
            cur_p = float(self.layer_post_pf_p[layer])
            self.layer_post_pf_p[layer] = np.float32(cur_p * miss_keep if post else (cur_p * (1.0 - hit_a) + hit_a))


# ─────────────────────────────────────────────────────────────────────────────
# 4. Headroom-Gated Direct I/O Pool (F_NOCACHE when constrained, cached otherwise)
# ─────────────────────────────────────────────────────────────────────────────

def _try_enable_nocache(fd: int) -> bool:
    """Disable OS file caching / read-ahead on `fd` (macOS F_NOCACHE + F_RDAHEAD=0)."""
    if sys.platform == "darwin":
        try:
            fcntl.fcntl(fd, F_NOCACHE, 1)
            try:
                fcntl.fcntl(fd, F_RDAHEAD, 0)
            except OSError:
                pass
            return True
        except OSError:
            return False
    return False


def _pread_exact(fd: int, mv: memoryview, off: int) -> int:
    got = 0
    total = len(mv)
    while got < total:
        n = os.preadv(fd, [mv[got:]], off + got)
        if n <= 0:
            raise OSError(f"short preadv at byte {off + got}")
        got += n
    return got


def _pread_batch(items: list[tuple[int, memoryview, int]]) -> int:
    """Read all tensor slices of one expert (or small group) inside a SINGLE worker task,
    cutting Python ThreadPoolExecutor submit/GIL wakeups by 9x (9 quantized SwitchGLU params -> 1 future)."""
    tot = 0
    for fd, mv, off in items:
        got = 0
        n_bytes = len(mv)
        while got < n_bytes:
            n = os.preadv(fd, [mv[got:]], off + got)
            if n <= 0:
                raise OSError(f"short preadv at byte {off + got}")
            got += n
        tot += got
    return tot


class DirectFilePool:
    """Dual-mode reader: uses macOS page cache when headroom is ample (16-21 GB/s),
    automatically switching to `F_NOCACHE` + `F_RDAHEAD=0` when `headroom.constrained()`
    to stop cold SSD streaming from thrashing unified memory.

    Uses full 8-worker demand and prefetch pools to preserve Apple Silicon's 21 GB/s page-cache
    bandwidth, with per-projection `_pread_batch` grouping (3 parallel futures per SwitchGLU expert:
    gate/up/down weight+scales+biases) so futures drop 3x without serializing large weights.
    """

    def __init__(
        self,
        *,
        constrained_fn: Callable[[], bool] | None = None,
        force_direct: bool | None = None,
        max_workers: int | None = None,
        prefetch_workers: int | None = None,
    ):
        self._constrained_fn = constrained_fn
        self._force_direct = force_direct
        ncpu = os.cpu_count() or 4
        # Full 8-worker pools preserve Apple Silicon's 21 GB/s page-cache read ceiling across
        # parallel projections (gate/up/down); per-projection batching cuts futures 3x without serializing weights!
        d_workers = max_workers or min(8, ncpu)
        p_workers = prefetch_workers or min(8, ncpu)
        self._demand_pool = cf.ThreadPoolExecutor(max_workers=d_workers, thread_name_prefix="bistro-moe-io")
        self._prefetch_pool = cf.ThreadPoolExecutor(max_workers=p_workers, thread_name_prefix="bistro-moe-pf")
        self._cached_to_path: dict[int, str] = {}
        self._direct_fds: dict[int, int] = {}   # cached_fd -> direct_fd
        self._lock = threading.Lock()
        self.direct_reads = 0
        self.cached_reads = 0
        self.bytes_read = 0
        self.direct_bytes = 0

    def register_files(self, path_to_fd: dict[str, int]) -> None:
        with self._lock:
            for path, fd in path_to_fd.items():
                self._cached_to_path[fd] = path

    def use_direct_io(self) -> bool:
        if self._force_direct is not None:
            return bool(self._force_direct)
        if self._constrained_fn is not None:
            try:
                return bool(self._constrained_fn())
            except Exception:
                return False
        return False

    def _resolve_fd(self, cached_fd: int, direct: bool) -> int:
        if not direct:
            return cached_fd
        with self._lock:
            dfd = self._direct_fds.get(cached_fd)
            if dfd is not None:
                return dfd
            path = self._cached_to_path.get(cached_fd)
            if not path:
                return cached_fd
            try:
                dfd = os.open(path, os.O_RDONLY)
                if _try_enable_nocache(dfd):
                    self._direct_fds[cached_fd] = dfd
                    return dfd
                os.close(dfd)
            except OSError:
                pass
            return cached_fd

    def submit_expert_reads(
        self,
        expert_job_groups: list[list[tuple[memoryview, int, int]]],
        *,
        priority: str = "demand",
        direct_override: bool | None = None,
    ) -> list[cf.Future]:
        """Submit ONE batched `_pread_batch` future per job group (e.g. per projection: weight+scales+biases)."""
        direct = self.use_direct_io() if direct_override is None else bool(direct_override)
        pool = self._demand_pool if priority in ("demand", "conveyor") else self._prefetch_pool
        chunk = max(COALESCE_MAX_BYTES, 8 << 20)
        futs: list[cf.Future] = []
        for jobs in expert_job_groups:
            if not jobs:
                continue
            batch: list[tuple[int, memoryview, int]] = []
            for mv, cfd, off in jobs:
                fd = self._resolve_fd(cfd, direct)
                n = len(mv)
                self.bytes_read += n
                if direct and fd != cfd:
                    self.direct_reads += 1
                    self.direct_bytes += n
                else:
                    self.cached_reads += 1
                if n <= chunk:
                    batch.append((fd, mv, off))
                else:
                    for a in range(0, n, chunk):
                        futs.append(pool.submit(_pread_exact, fd, mv[a : a + chunk], off + a))
            if len(batch) == 1:
                fd0, mv0, off0 = batch[0]
                futs.append(pool.submit(_pread_exact, fd0, mv0, off0))
            elif batch:
                futs.append(pool.submit(_pread_batch, batch))
        return futs

    def submit_reads(
        self,
        jobs: list[tuple[memoryview, int, int]],
        *,
        priority: str = "demand",
        direct_override: bool | None = None,
    ) -> list[cf.Future]:
        """Submit `(writable_mv, cached_fd, file_offset)` jobs (exact 37c4613 per-job path)."""
        if not jobs:
            return []
        direct = self.use_direct_io() if direct_override is None else bool(direct_override)
        pool = self._demand_pool if priority in ("demand", "conveyor") else self._prefetch_pool
        chunk = max(COALESCE_MAX_BYTES, 8 << 20)
        futs: list[cf.Future] = []
        for mv, cfd, off in jobs:
            fd = self._resolve_fd(cfd, direct)
            n = len(mv)
            self.bytes_read += n
            if direct and fd != cfd:
                self.direct_reads += 1
                self.direct_bytes += n
            else:
                self.cached_reads += 1
            if n <= chunk:
                futs.append(pool.submit(_pread_exact, fd, mv, off))
            else:
                for a in range(0, n, chunk):
                    futs.append(pool.submit(_pread_exact, fd, mv[a : a + chunk], off + a))
        return futs

    def close(self) -> None:
        self._demand_pool.shutdown(wait=False)
        self._prefetch_pool.shutdown(wait=False)
        with self._lock:
            for fd in self._direct_fds.values():
                try:
                    os.close(fd)
                except OSError:
                    pass
            self._direct_fds.clear()


# ─────────────────────────────────────────────────────────────────────────────
# 5. Cross-Layer Pooled Directory + Reserved Prefill Conveyor (Host-Safe Core)
# ─────────────────────────────────────────────────────────────────────────────

class PooledDirectory:
    """Host-safe cross-layer pooled slot directory with reserved prefill conveyor.

    Slots `[0 .. hot_cap - 1]` are the hot decode bank shared across `L` layers.
    Slots `[hot_cap .. hot_cap + conv_cap - 1]` are the reserved prefill conveyor
    so cold prefill chunks never wipe hot decode experts.
    """

    def __init__(
        self,
        num_layers: int,
        num_experts: int,
        hot_cap: int,
        conv_cap: int = 8,
        *,
        granule_slots: int = 16,
        sync_opt: bool = False,
    ):
        self.L = int(num_layers)
        self.E = int(num_experts)
        self.hot_cap = max(1, int(hot_cap))
        self.conv_cap = max(0, int(conv_cap))
        self.granule_slots = max(1, int(granule_slots))
        self._sync_opt = bool(sync_opt)
        self.all_fit = bool(self._sync_opt and self.hot_cap >= self.L * self.E)

        # lookup[l, e] -> slot in [0..hot_cap-1], or -1 if absent
        self.lookup = np.full((self.L, self.E), -1, dtype=np.int32)
        self.owner_layer = np.full(self.hot_cap, -1, dtype=np.int32)
        self.owner_expert = np.full(self.hot_cap, -1, dtype=np.int32)
        self.free_slots: list[int] = list(range(self.hot_cap - 1, -1, -1))
        self.lookup_version = 0

        self.ranker = TwentyTrackerRanker(self.L, self.E, self.hot_cap)
        self.hint_gate = HintGate()

        # pending[(layer, expert)] = (slot, futures) + per-layer index for O(pending_l) harvest
        self.pending: dict[tuple[int, int], tuple[int, list[cf.Future]]] = {}
        self._pending_by_layer: list[set[tuple[int, int]]] = [set() for _ in range(self.L)]
        self._layer_pending_cnt = np.zeros(self.L, dtype=np.int32)
        self.busy_slots: set[int] = set()
        self._busy_mask = np.zeros(self.hot_cap, dtype=np.bool_)
        self.last_had_cold_before_prefetch = False
        self.prof: dict[str, float] | None = None

        # Incremental per-slot next_step_prob cache: refreshes ONLY dirty layers (~1/L of hot_cap)
        self._slot_prob = np.zeros(self.hot_cap, dtype=np.float32)
        self._slot_dirty = np.ones(self.hot_cap, dtype=np.bool_)
        self._has_dirty_slots = True
        self._dirty_layers: set[int] = set()
        self._all_dirty = True

        # Per-layer counters (compatible with offload.py / mlx_chat.py telemetry)
        self.layer_hits = np.zeros(self.L, dtype=np.int64)
        self.layer_misses = np.zeros(self.L, dtype=np.int64)
        self.layer_prefetched = np.zeros(self.L, dtype=np.int64)
        self.layer_pf_used = np.zeros(self.L, dtype=np.int64)
        self.conveyor_reads = 0
        self.decode_steps = 0
        self.prefill_chunks = 0

    def _refresh_slot_probs(self) -> None:
        """Incrementally refresh `self._slot_prob` for only dirty slots/layers (~16x faster than rescoring all slots)."""
        if self._all_dirty:
            occ = np.flatnonzero(self.owner_layer >= 0)
            if occ.size:
                self._slot_prob[occ] = self.ranker.next_step_prob(self.owner_layer[occ], self.owner_expert[occ])
            self._slot_dirty[:] = False
            self._has_dirty_slots = False
            self._dirty_layers.clear()
            self._all_dirty = False
            return
        if not self._dirty_layers and not self._has_dirty_slots:
            return
        if self._dirty_layers:
            for dl in self._dirty_layers:
                self._slot_dirty |= (self.owner_layer == dl)
            self._dirty_layers.clear()
            self._has_dirty_slots = True
        dirty = np.flatnonzero(self._slot_dirty & (self.owner_layer >= 0))
        if dirty.size:
            self._slot_prob[dirty] = self.ranker.next_step_prob(self.owner_layer[dirty], self.owner_expert[dirty])
            self._slot_dirty[dirty] = False
        self._has_dirty_slots = False

    def _mark_busy(self, slot: int) -> None:
        self.busy_slots.add(slot)
        if 0 <= slot < self._busy_mask.shape[0]:
            self._busy_mask[slot] = True

    def _unmark_busy(self, slot: int) -> None:
        self.busy_slots.discard(slot)
        if 0 <= slot < self._busy_mask.shape[0]:
            self._busy_mask[slot] = False

    def resident_pairs(self) -> tuple[np.ndarray, np.ndarray]:
        mask = self.owner_layer >= 0
        return self.owner_layer[mask], self.owner_expert[mask]

    def resident_count(self, layer: int | None = None) -> int:
        if layer is None:
            return int(np.sum(self.owner_layer >= 0))
        return int(np.sum(self.lookup[layer] >= 0))

    def harvest_layer_prefetches(
        self,
        layer: int,
        needed_keys: set[tuple[int, int]] | None = None,
        *,
        wait_all: bool = False,
        track_read: bool = False,
    ) -> set[int]:
        """O(pending_l) prefetch harvest strictly for `layer` (no scan of other layers).
        Returns the set of expert IDs newly published into `lookup[layer]`."""
        pkeys = self._pending_by_layer[layer]
        if not pkeys:
            return set()
        prof = self.prof if track_read else None
        changed = False
        published: set[int] = set()
        for key in list(pkeys):
            entry = self.pending.get(key)
            if entry is None:
                pkeys.discard(key)
                continue
            slot, futs = entry
            need_this = needed_keys is not None and key in needed_keys
            all_done = all(f.done() for f in futs)
            if not wait_all and not need_this and not all_done:
                continue
            if prof is not None and not all_done:
                t_w = time.perf_counter()
                for f in futs:
                    f.result()
                prof["read_s"] += time.perf_counter() - t_w
            else:
                for f in futs:
                    f.result()
            l_idx, e_idx = key
            if self.owner_layer[slot] == l_idx and self.owner_expert[slot] == e_idx:
                self.lookup[l_idx, e_idx] = slot
                changed = True
                published.add(e_idx)
                if need_this:
                    self.layer_pf_used[l_idx] += 1
            self._unmark_busy(slot)
            del self.pending[key]
            pkeys.discard(key)
            self._layer_pending_cnt[l_idx] = max(0, int(self._layer_pending_cnt[l_idx]) - 1)
        if changed:
            self.lookup_version += 1
        return published

    def _harvest_done_prefetches(self, needed_keys: set[tuple[int, int]] | None = None, *, track_read: bool = False) -> None:
        """Complete any already-finished prefetches at zero wait, plus wait ONLY for needed keys."""
        if not self.pending:
            return
        prof = self.prof if track_read else None
        changed = False
        for key in list(self.pending.keys()):
            slot, futs = self.pending[key]
            need_this = needed_keys is not None and key in needed_keys
            all_done = all(f.done() for f in futs)
            if not need_this and not all_done:
                continue
            if prof is not None and not all_done:
                t_w = time.perf_counter()
                for f in futs:
                    f.result()
                prof["read_s"] += time.perf_counter() - t_w
            else:
                for f in futs:
                    f.result()
            l_idx, e_idx = key
            if self.owner_layer[slot] == l_idx and self.owner_expert[slot] == e_idx:
                self.lookup[l_idx, e_idx] = slot
                changed = True
                if need_this:
                    self.layer_pf_used[l_idx] += 1
            self._unmark_busy(slot)
            del self.pending[key]
            self._pending_by_layer[l_idx].discard(key)
            self._layer_pending_cnt[l_idx] = max(0, int(self._layer_pending_cnt[l_idx]) - 1)
        if changed:
            self.lookup_version += 1

    def pick_victims(
        self,
        n: int,
        protect: set[tuple[int, int]] | None,
        *,
        protect_slots: np.ndarray | list[int] | None = None,
        avoid_slot_zero: bool = False,
        min_beat_score: float | None = None,
        use_next_step_prob: bool = False,
        discount_layer: int | None = None,
        discount_factor: float = 1.0,
    ) -> list[int]:
        """Select up to `n` free or lowest-value hot slots without evicting `protect` or busy slots."""
        chosen: list[int] = []
        # 1. Free slots first (O(1) pop)
        requeue: list[int] = []
        while self.free_slots and len(chosen) < n:
            s = self.free_slots.pop()
            if s in self.busy_slots or (avoid_slot_zero and s == 0 and self.hot_cap > 1):
                requeue.append(s)
                continue
            chosen.append(s)
        if requeue:
            self.free_slots.extend(requeue)
        if len(chosen) >= n:
            return chosen

        need_more = n - len(chosen)
        valid = (self.owner_layer >= 0) & (~self._busy_mask)
        if avoid_slot_zero and self.hot_cap > 1:
            valid[0] = False
        if chosen:
            for cs in chosen:
                valid[cs] = False
        if protect_slots is not None:
            for ps in protect_slots:
                psi = int(ps)
                if 0 <= psi < self.hot_cap:
                    valid[psi] = False
        if protect:
            for pl, pe in protect:
                ps = int(self.lookup[pl, pe])
                if ps >= 0:
                    valid[ps] = False
        cand_slots = np.flatnonzero(valid)
        if cand_slots.size == 0:
            return chosen

        self._refresh_slot_probs()
        scores = self._slot_prob[cand_slots]
        if not use_next_step_prob and min_beat_score is not None:
            tau_scale = np.float32(min(64.0, max(1.0, self.ranker.turnover_horizon() / max(1.0, float(self.L)))))
            scores = scores * tau_scale

        if discount_layer is not None and discount_factor < 1.0:
            cand_l = self.owner_layer[cand_slots]
            scores = np.where(cand_l == int(discount_layer), scores * np.float32(discount_factor), scores)

        if min_beat_score is not None:
            keep = scores < np.float32(min_beat_score)
            if not np.any(keep):
                return chosen
            cand_slots = cand_slots[keep]
            scores = scores[keep]

        m = int(cand_slots.size)
        take = min(need_more, m)
        if take < m:
            part = np.argpartition(scores, take - 1)[:take]
            order = part[np.argsort(scores[part], kind="mergesort")]
        else:
            order = np.argsort(scores, kind="mergesort")
        for idx in order[:take]:
            chosen.append(int(cand_slots[int(idx)]))
        return chosen

    def assign_slot(self, slot: int, layer: int, expert: int, *, publish_now: bool) -> None:
        """Bind `slot` to `(layer, expert)`, clearing any previous occupant from `lookup` first."""
        old_l = int(self.owner_layer[slot])
        old_e = int(self.owner_expert[slot])
        if old_l >= 0 and self.lookup[old_l, old_e] == slot:
            self.lookup[old_l, old_e] = -1
            self.lookup_version += 1
        self.owner_layer[slot] = layer
        self.owner_expert[slot] = expert
        self._slot_dirty[slot] = True
        self._has_dirty_slots = True
        if publish_now:
            self.lookup[layer, expert] = slot
            self.lookup_version += 1

    def ensure_ready_for_gpu(
        self,
        layer: int,
        uniq: np.ndarray,
        *,
        harvest_all_done: bool = False,
    ) -> tuple[list[tuple[int, int]], list[int], list[int], Any, bool]:
        """Critical-path residency check & victim allocation ONLY (runs BEFORE dispatching SwitchGLU
        via `mx.async_eval` so GPU compute overlaps with prefetch launch and `finalize_decode_step`)."""
        prof = self.prof
        t0 = time.perf_counter() if prof is not None else 0.0
        r0 = prof["read_s"] if prof is not None else 0.0

        uniq_list = uniq.tolist()
        look_l = self.lookup[layer]
        self.last_had_cold_before_prefetch = any(int(look_l[e]) < 0 for e in uniq_list)
        cold_hints = self.hint_gate.capture_cold_preds(layer, look_l)
        has_hints = cold_hints is not None
        if harvest_all_done:
            if self.pending:
                need_keys = {(layer, e) for e in uniq_list}
                self._harvest_done_prefetches(need_keys, track_read=(prof is not None))
        elif self._pending_by_layer[layer]:
            need_keys = {(layer, e) for e in uniq_list}
            self.harvest_layer_prefetches(layer, need_keys, track_read=(prof is not None))

        miss = [e for e in uniq_list if int(look_l[e]) < 0]
        self.layer_hits[layer] += len(uniq_list) - len(miss)
        self.layer_misses[layer] += len(miss)
        self.decode_steps += 1
        if miss and prof is not None:
            prof["miss_layers"] = prof.get("miss_layers", 0.0) + 1.0

        assignments: list[tuple[int, int]] = []
        if miss:
            p_slots = [int(look_l[e]) for e in uniq_list if int(look_l[e]) >= 0]
            victims = self.pick_victims(len(miss), None, protect_slots=p_slots)
            if len(victims) < len(miss) and self.pending:
                for s in victims:
                    if self.owner_layer[s] < 0 and s not in self.free_slots:
                        self.free_slots.append(s)
                self._harvest_done_prefetches(set(self.pending.keys()), track_read=(prof is not None))
                miss = [e for e in uniq_list if int(look_l[e]) < 0]
                p_slots = [int(look_l[e]) for e in uniq_list if int(look_l[e]) >= 0]
                victims = self.pick_victims(len(miss), None, protect_slots=p_slots)
            if len(victims) < len(miss):
                raise RuntimeError(
                    f"PooledDirectory: insufficient hot slots ({len(victims)} < {len(miss)}) "
                    f"at layer {layer} (hot_cap={self.hot_cap}, need={len(uniq_list)})"
                )
            for e, s in zip(miss, victims):
                self.assign_slot(s, layer, e, publish_now=False)
                assignments.append((e, s))

        if prof is not None:
            prof["plan_s"] += max(0.0, (time.perf_counter() - t0) - (prof["read_s"] - r0))
        return assignments, miss, uniq_list, cold_hints, has_hints

    def finalize_decode_step(
        self,
        layer: int,
        uniq: np.ndarray,
        counts: np.ndarray | None,
        miss: list[int],
        uniq_list: list[int],
        cold_hints: Any,
        has_hints: bool,
    ) -> None:
        """Non-critical post-dispatch bookkeeping (runs on CPU in parallel with SwitchGLU on GPU)."""
        prof = self.prof
        t0 = time.perf_counter() if prof is not None else 0.0
        if has_hints and cold_hints is not None:
            if isinstance(cold_hints, set):
                self.hint_gate.observe_target(layer, set(uniq_list), cold_hints)
            else:
                self.hint_gate.observe_cold_preds(cold_hints, set(uniq_list))
        if not (self.all_fit and not miss):
            rl, re = self.resident_pairs() if miss else (None, None)
            w_changed = self.ranker.record_access(
                layer,
                uniq,
                counts,
                missed_experts=np.asarray(miss, dtype=np.int32) if miss else None,
                resident_layers=rl,
                resident_experts=re,
            )
            if w_changed:
                self._all_dirty = True
            else:
                self._dirty_layers.add(layer)
        if prof is not None:
            prof["plan_s"] += time.perf_counter() - t0

    def plan_decode_ensure(
        self,
        layer: int,
        uniq: np.ndarray,
        counts: np.ndarray | None = None,
    ) -> tuple[list[tuple[int, int]], np.ndarray]:
        """Settle needed prefetches, record hits/misses, and return `([(expert, slot), ...], missed_experts)`."""
        assignments, miss, uniq_list, resident_before, has_hints = self.ensure_ready_for_gpu(
            layer, uniq, harvest_all_done=True,
        )
        self.finalize_decode_step(layer, uniq, counts, miss, uniq_list, resident_before, has_hints)
        return assignments, np.asarray(miss, dtype=np.int64)

    def publish_loaded(self, layer: int, assignments: list[tuple[int, int]]) -> None:
        if not assignments:
            return
        for e, s in assignments:
            self.lookup[layer, e] = s
        self.lookup_version += 1

    def plan_prefetches(
        self,
        src_layer: int,
        lead: int,
        target_layer: int,
        predicted: np.ndarray,
        *,
        protect_extra: set[tuple[int, int]] | None = None,
        protect_slots: np.ndarray | list[int] | None = None,
    ) -> list[tuple[int, int]]:
        """Gate router-ahead prefetches through `HintGate` and apples-to-apples [0, 1] probability comparison."""
        pred_set = {int(e) for e in predicted}
        self.hint_gate.record_prediction(src_layer, lead, target_layer, pred_set)
        st = self.hint_gate._entry(src_layer, lead)
        if not st.enabled and st.passes >= self.hint_gate.min_samples:
            return []
        look_t = self.lookup[target_layer]
        cand = [e for e in pred_set if int(look_t[e]) < 0 and (target_layer, e) not in self.pending]
        if not cand:
            return []
        p_hit = self.hint_gate.expected_hit_prob(src_layer, lead)
        p_slots = [int(look_t[e]) for e in pred_set if int(look_t[e]) >= 0]
        if protect_slots is not None:
            p_slots.extend(int(s) for s in protect_slots)
        victims = self.pick_victims(
            len(cand),
            protect_extra,
            protect_slots=p_slots,
            avoid_slot_zero=True,
            min_beat_score=p_hit,
            use_next_step_prob=True,
            discount_layer=target_layer,
            discount_factor=max(0.05, 1.0 - 0.90 * p_hit),
        )
        out: list[tuple[int, int]] = []
        for e, s in zip(cand, victims):
            self.assign_slot(s, target_layer, e, publish_now=False)
            self._mark_busy(s)
            self.layer_prefetched[target_layer] += 1
            out.append((e, s))
        return out

    def register_pending(self, target_layer: int, expert: int, slot: int, futs: list[cf.Future]) -> None:
        self._mark_busy(slot)
        key = (target_layer, expert)
        if key not in self.pending:
            self._layer_pending_cnt[target_layer] += 1
        self.pending[key] = (slot, futs)
        self._pending_by_layer[target_layer].add(key)

    def plan_prefill_partition(
        self,
        layer: int,
        uniq: np.ndarray,
        counts: np.ndarray,
    ) -> tuple[list[int], list[tuple[int, int]], list[int]]:
        """Partition prefill experts into:
        - `hot_hits`: already resident in `[0..hot_cap-1]` (zero I/O!)
        - `warm_fill`: cold experts that fit into *currently empty* hot slots (first-turn warmup, zero eviction!)
        - `conveyor_cold`: cold experts streamed through reserved conveyor `[hot_cap..hot_cap+conv_cap-1]`
          without evicting a single hot decode expert!
        """
        self.prefill_chunks += 1
        need_keys = {(layer, int(e)) for e in uniq}
        self._harvest_done_prefetches(need_keys)

        hot_hits: list[int] = []
        cold: list[tuple[int, int]] = []  # (expert, count)
        for e, c in zip(uniq, counts):
            ei = int(e)
            if self.lookup[layer, ei] >= 0:
                hot_hits.append(ei)
            else:
                cold.append((ei, int(c)))

        self.layer_hits[layer] += len(hot_hits)
        self.layer_misses[layer] += len(cold)

        # Fill ONLY genuinely free slots (never evict occupied hot slots during prefill!)
        # Sort cold by count descending so highest-frequency prompt experts take free slots first
        cold.sort(key=lambda t: -t[1])
        warm_fill: list[tuple[int, int]] = []
        conveyor_cold: list[int] = []
        for ei, _cnt in cold:
            if self.free_slots:
                s = self.free_slots.pop()
                self.assign_slot(s, layer, ei, publish_now=False)
                warm_fill.append((ei, s))
            else:
                conveyor_cold.append(ei)
                self.conveyor_reads += 1

        # Update ranker with prefill hits & warm fills (keeps prompt statistics fresh without wiping bank)
        rl, re = self.resident_pairs()
        w_changed = self.ranker.record_access(
            layer,
            uniq,
            counts,
            missed_experts=None,  # don't skew decode half-life trackers on full-sweep prefill chunks
            resident_layers=rl,
            resident_experts=re,
        )
        if w_changed:
            self._all_dirty = True
        else:
            self._dirty_layers.add(layer)
        return hot_hits, warm_fill, conveyor_cold

    def top_hot_entries_for_resize(self, new_hot_cap: int) -> list[tuple[int, int, int]]:
        """Return up to `new_hot_cap` highest-value `(old_slot, layer, expert)` tuples for granule resize."""
        self._harvest_done_prefetches(set(self.pending.keys()))
        held = [s for s in range(self.hot_cap) if self.owner_layer[s] >= 0]
        if not held:
            return []
        hl = np.asarray([self.owner_layer[s] for s in held], dtype=np.int64)
        he = np.asarray([self.owner_expert[s] for s in held], dtype=np.int64)
        sc = self.ranker.expected_uses(hl, he)
        order = np.argsort(-sc, kind="mergesort")[:new_hot_cap]
        return [(held[int(i)], int(hl[int(i)]), int(he[int(i)])) for i in order]

    def reset_for_resized_hot_cap(self, new_hot_cap: int, kept: list[tuple[int, int]]) -> None:
        """Reset directory tables for `new_hot_cap` with `kept = [(layer, expert), ...]` in slots `0..len-1`."""
        self.hot_cap = max(1, int(new_hot_cap))
        self.all_fit = bool(self._sync_opt and self.hot_cap >= self.L * self.E)
        self.lookup = np.full((self.L, self.E), -1, dtype=np.int32)
        self.owner_layer = np.full(self.hot_cap, -1, dtype=np.int32)
        self.owner_expert = np.full(self.hot_cap, -1, dtype=np.int32)
        for slot, (l_idx, e_idx) in enumerate(kept[: self.hot_cap]):
            self.owner_layer[slot] = l_idx
            self.owner_expert[slot] = e_idx
            self.lookup[l_idx, e_idx] = slot
        self.free_slots = list(range(self.hot_cap - 1, len(kept[: self.hot_cap]) - 1, -1))
        self.pending.clear()
        for pset in self._pending_by_layer:
            pset.clear()
        self.busy_slots.clear()
        self._busy_mask = np.zeros(self.hot_cap, dtype=np.bool_)
        self._layer_pending_cnt[:] = 0
        self._slot_prob = np.zeros(self.hot_cap, dtype=np.float32)
        self._slot_dirty = np.ones(self.hot_cap, dtype=np.bool_)
        self._dirty_layers.clear()
        self._all_dirty = True
        self.ranker.K = self.hot_cap
        self.lookup_version += 1


# ─────────────────────────────────────────────────────────────────────────────
# 6. MLX Pooled Expert Bank + Windowed Optimistic Zero-Spin Execution
# ─────────────────────────────────────────────────────────────────────────────

class _PooledLayerProxy:
    """Per-layer compatibility handle stored in `Offload.experts` so existing callers
    (`mlx_chat._offload_counters`, `bench_offload.py`, `Offload.summary`) work unchanged."""

    def __init__(self, bank: "PooledExpertBank", local_idx: int, block_idx: int, E: int, router):
        self.bank = bank
        self.local_idx = local_idx
        self.layer = block_idx
        self.E = E
        self.router = router
        self.k = 0
        self.ahead: list[_PooledLayerProxy] = []
        self.read_bytes = 0

    @property
    def cap(self) -> int:
        return max(1, self.bank.directory.hot_cap // max(1, self.bank.L))

    @property
    def hits(self) -> int:
        return int(self.bank.directory.layer_hits[self.local_idx])

    @property
    def misses(self) -> int:
        return int(self.bank.directory.layer_misses[self.local_idx])

    @property
    def prefetched(self) -> int:
        return int(self.bank.directory.layer_prefetched[self.local_idx])

    @property
    def pf_used(self) -> int:
        return int(self.bank.directory.layer_pf_used[self.local_idx])

    @property
    def pending(self) -> dict:
        return {e: v for (l, e), v in self.bank.directory.pending.items() if l == self.local_idx}

    def expert_bytes(self) -> int:
        return self.bank.expert_bytes()

    def stats(self) -> dict:
        h, m = self.hits, self.misses
        return {"hit": h / (h + m) if (h + m) else 0.0, "prefetched": self.prefetched, "pf_used": self.pf_used}


class PooledExpertBank:
    """Shared MLX slot bank + reserved prefill conveyor for one geometry group of MoE layers."""

    def __init__(
        self,
        layer_specs: list[tuple[int, Any, dict[str, Any], int, Any]],  # (block_idx, sw, srcs, E, router)
        total_slots: int,
        io_pool: DirectFilePool,
        *,
        conveyor_slots: int = 8,
        forced_window: int = 0,
        sync_opt: bool | None = None,
        async_overlap: bool | None = None,
    ):
        import mlx.core as mx
        from mlx.utils import tree_unflatten
        from . import offload as O

        self.io = io_pool
        self.L = len(layer_specs)
        self.E = int(layer_specs[0][3])
        self.switches = [sp[1] for sp in layer_specs]
        self.block_indices = [sp[0] for sp in layer_specs]
        # Preserve full `total_slots` for the hot decode bank (matching legacy hot capacity even at
        # tight `capacity == k`), adding only a small shared prefill conveyor on top (+4..8 slots total).
        hot_cap = max(self.L, min(self.L * self.E, int(total_slots)))
        all_fit_cap = bool(hot_cap >= self.L * self.E)
        self.sync_opt = sync_opt_enabled(sync_opt, all_fit=all_fit_cap, mode="pooled")
        self.async_overlap = async_overlap_enabled(async_overlap)

        # Extract per-(layer, param) byte locations and tensor shapes
        first_srcs = layer_specs[0][2]
        self.param_names = list(first_srcs.keys())
        proj_map: dict[str, list[str]] = {}
        for n in self.param_names:
            proj_map.setdefault(n.partition(".")[0], []).append(n)
        self._proj_groups: list[list[str]] = list(proj_map.values())
        self.row: dict[str, int] = {}
        self.rowshape: dict[str, tuple] = {}
        self.dt: dict[str, Any] = {}
        # loc[local_layer][param_name] -> list[(fd, offset)] of length E
        self.loc: list[dict[str, list[tuple[int, int]]]] = []

        for _bidx, _sw, srcs, E, _router in layer_specs:
            layer_loc: dict[str, list[tuple[int, int]]] = {}
            for n, s in srcs.items():
                if isinstance(s, list):
                    layer_loc[n] = [(x.fd, x.off) for x in s]
                    self.row[n] = s[0].nbytes
                    self.rowshape[n] = tuple(s[0].shape)
                    self.dt[n] = s[0].dtype
                else:
                    r = s.nbytes // E
                    layer_loc[n] = [(s.fd, s.off + e * r) for e in range(E)]
                    self.row[n] = r
                    self.rowshape[n] = tuple(s.shape[1:])
                    self.dt[n] = s.dtype
            self.loc.append(layer_loc)

        per_layer_cap = max(1, hot_cap // max(1, self.L))
        conv_cap = 0 if all_fit_cap else max(2, min(int(conveyor_slots), max(2, per_layer_cap // 2)))
        self.directory = PooledDirectory(
            self.L, self.E, hot_cap=hot_cap, conv_cap=conv_cap, granule_slots=max(8, self.L), sync_opt=self.sync_opt,
        )
        self.window_ctrl = OptimisticWindowController(
            self.L, forced_window=forced_window, sync_opt=self.sync_opt, all_fit=self.directory.all_fit,
        )
        self._sort_min = O._sort_min()

        self.slots: dict[str, Any] = {}
        self.views: dict[str, memoryview] = {}
        self._alloc_buffers(hot_cap + conv_cap)

        self.proxies = [
            _PooledLayerProxy(self, li, sp[0], self.E, sp[4])
            for li, sp in enumerate(layer_specs)
        ]

        # GPU-resident immutable snapshot of directory.lookup ([L, E], int32)
        self._gpu_lookup = mx.array(self.directory.lookup, dtype=mx.int32)
        self._gpu_lookup_ver = self.directory.lookup_version

        # Windowed optimistic / piggyback speculative execution state (single MLX thread)
        self._in_optimistic = False
        self._in_replay = False
        self._replay_known: tuple[int, np.ndarray] | None = None
        self._win_joint_p: float = 1.0
        self._piggyback_entry: tuple | None = None
        self._win_entries: list[tuple[int, Any, Any, Any, Any, tuple, dict, Any]] = []
        self._win_traces: list[tuple[int, Any, Any]] = []             # (local_idx, indices, miss_flag)
        self.prof: dict[str, float] | None = None

    def _alloc_buffers(self, total_rows: int) -> None:
        from mlx.utils import tree_unflatten
        from . import offload as O

        slots, views = {}, {}
        for n in self.param_names:
            slots[n], views[n] = O.buffer((total_rows,) + self.rowshape[n], self.dt[n])
        self.slots = slots
        self.views = views
        tree = tree_unflatten(list(slots.items()))
        for sw in self.switches:
            sw.update(tree)

    def expert_bytes(self) -> int:
        return sum(self.row.values())

    @property
    def total_slots(self) -> int:
        return self.directory.hot_cap + self.directory.conv_cap

    def gpu_lookup(self):
        import mlx.core as mx

        if self._gpu_lookup_ver != self.directory.lookup_version:
            self._gpu_lookup = mx.array(self.directory.lookup, dtype=mx.int32)
            self._gpu_lookup_ver = self.directory.lookup_version
        return self._gpu_lookup

    def _read_jobs(self, local_layer: int, expert: int, slot: int) -> list[tuple[memoryview, int, int]]:
        lloc = self.loc[local_layer]
        return [
            (self.views[n][slot * r : (slot + 1) * r], *lloc[n][expert])
            for n, r in self.row.items()
        ]

    def _proj_read_groups(self, local_layer: int, expert: int, slot: int) -> list[list[tuple[memoryview, int, int]]]:
        """Group an expert's tensor reads by projection (gate/up/down -> 3 parallel futures)."""
        lloc = self.loc[local_layer]
        return [
            [(self.views[n][slot * self.row[n] : (slot + 1) * self.row[n]], *lloc[n][expert]) for n in grp]
            for grp in self._proj_groups
        ]

    def load_experts_sync(self, local_layer: int, assignments: list[tuple[int, int]], *, priority: str = "demand", track_read: bool = False) -> None:
        if not assignments:
            return
        prof = self.prof if track_read else None
        t0 = time.perf_counter() if prof is not None else 0.0
        eb = self.expert_bytes()
        if self.sync_opt:
            groups: list[list[tuple[memoryview, int, int]]] = []
            for e, s in assignments:
                groups.extend(self._proj_read_groups(local_layer, e, s))
                self.proxies[local_layer].read_bytes += eb
            futs = self.io.submit_expert_reads(groups, priority=priority)
        else:
            jobs: list[tuple[memoryview, int, int]] = []
            for e, s in assignments:
                jobs.extend(self._read_jobs(local_layer, e, s))
                self.proxies[local_layer].read_bytes += eb
            futs = self.io.submit_reads(jobs, priority=priority)
        for f in futs:
            f.result()
        if prof is not None:
            prof["read_s"] += time.perf_counter() - t0

    def load_experts_async(self, local_layer: int, assignments: list[tuple[int, int]], *, priority: str = "prefetch", track_read: bool = False) -> list[tuple[int, int, list[cf.Future]]]:
        prof = self.prof if track_read else None
        t0 = time.perf_counter() if prof is not None else 0.0
        out: list[tuple[int, int, list[cf.Future]]] = []
        eb = self.expert_bytes()
        for e, s in assignments:
            if self.sync_opt:
                futs = self.io.submit_expert_reads(self._proj_read_groups(local_layer, e, s), priority=priority)
            else:
                futs = self.io.submit_reads(self._read_jobs(local_layer, e, s), priority=priority)
            self.proxies[local_layer].read_bytes += eb
            out.append((e, s, futs))
        if prof is not None:
            prof["read_s"] += time.perf_counter() - t0
        return out

    def submit_gated_prefetches(
        self,
        src_local: int,
        preds: list[tuple[int, _PooledLayerProxy, Any]],
        *,
        protect_current: set[tuple[int, int]] | None = None,
        protect_slots: np.ndarray | list[int] | None = None,
    ) -> None:
        prof = self.prof
        for lead, target_proxy, p_arr in preds:
            t0 = time.perf_counter() if prof is not None else 0.0
            arr = np.asarray(p_arr, dtype=np.int64).reshape(-1)
            # Fast uniqueness check for single-token top-k (already distinct 99.9% of the time)
            pred_uniq = arr if len(set(arr.tolist())) == arr.size else np.unique(arr)
            assigns = self.directory.plan_prefetches(
                src_local, lead, target_proxy.local_idx, pred_uniq,
                protect_extra=protect_current, protect_slots=protect_slots,
            )
            if prof is not None:
                prof["plan_s"] += time.perf_counter() - t0
            if not assigns:
                continue
            for e, s, futs in self.load_experts_async(target_proxy.local_idx, assigns, priority="prefetch", track_read=(prof is not None)):
                self.directory.register_pending(target_proxy.local_idx, e, s, futs)

    def resize_hot_slots(self, new_hot_cap: int, *, constrained: bool = False) -> None:
        """Resize the pooled hot bank cleanly; drops old buffers BEFORE allocating when
        constrained (or shrinking) so peak RAM never spikes to 2x."""
        import mlx.core as mx
        from mlx.utils import tree_unflatten

        min_hot = max(self.L, max((p.k for p in self.proxies), default=1))
        max_hot = self.L * self.E
        new_hot_cap = max(min_hot, min(max_hot, int(new_hot_cap)))
        if new_hot_cap == self.directory.hot_cap:
            return

        kept = self.directory.top_hot_entries_for_resize(new_hot_cap)
        conv_cap = self.directory.conv_cap
        drop_first = constrained or (new_hot_cap < self.directory.hot_cap)

        if drop_first:
            # Drop old monolithic buffers FIRST to eliminate transient 2x peak-RAM spike!
            empty_tree = tree_unflatten([(n, mx.array([], dtype=self.dt[n])) for n in self.param_names])
            for sw in self.switches:
                sw.update(empty_tree)
            self.slots.clear()
            self.views.clear()
            gc.collect()
            mx.clear_cache()

            self._alloc_buffers(new_hot_cap + conv_cap)
            jobs: list[tuple[memoryview, int, int]] = []
            kept_pairs: list[tuple[int, int]] = []
            for new_s, (_old_s, l_idx, e_idx) in enumerate(kept):
                jobs.extend(self._read_jobs(l_idx, e_idx, new_s))
                kept_pairs.append((l_idx, e_idx))
            if jobs:
                for f in self.io.submit_reads(jobs, priority="demand"):
                    f.result()
            self.directory.reset_for_resized_hot_cap(new_hot_cap, kept_pairs)
        else:
            old_views = self.views
            self._alloc_buffers(new_hot_cap + conv_cap)
            kept_pairs = []
            for new_s, (old_s, l_idx, e_idx) in enumerate(kept):
                for n, r in self.row.items():
                    self.views[n][new_s * r : (new_s + 1) * r] = old_views[n][old_s * r : (old_s + 1) * r]
                kept_pairs.append((l_idx, e_idx))
            del old_views
            self.directory.reset_for_resized_hot_cap(new_hot_cap, kept_pairs)
            gc.collect()
            mx.clear_cache()

    def close(self) -> None:
        # Wait on any in-flight reads before releasing unified-memory views & MLX buffers
        for _key, (_s, futs) in list(self.directory.pending.items()):
            for f in futs:
                try:
                    f.result()
                except Exception:
                    pass
        self.directory.pending.clear()
        for pset in self.directory._pending_by_layer:
            pset.clear()
        self.directory._layer_pending_cnt[:] = 0
        self.directory.busy_slots.clear()
        self.directory._busy_mask[:] = False
        # Park every switch layer with empty arrays and drop memoryviews/slots/cycles immediately
        # so reloading never leaves the previous multi-GB pooled bank pinned in unified memory!
        if self.switches and self.param_names:
            try:
                import mlx.core as mx
                from mlx.utils import tree_unflatten

                empty_tree = tree_unflatten([(n, mx.array([], dtype=self.dt[n])) for n in self.param_names])
                for sw in self.switches:
                    sw.update(empty_tree)
            except Exception:
                pass
        self.views.clear()
        self.slots.clear()
        self._gpu_lookup = None
        self._win_entries.clear()
        self._win_traces.clear()
        self._piggyback_entry = None
        for p in self.proxies:
            p.ahead.clear()
            p.router = None
            p.bank = None
        self.proxies.clear()
        self.switches.clear()


# ─────────────────────────────────────────────────────────────────────────────
# 7. Exact Cache Snapshot / Restore & Hybrid Speculative Rollback (KVCache + ArraysCache)
# ─────────────────────────────────────────────────────────────────────────────

def _is_cache_trimmable(c) -> bool:
    if c is None:
        return True
    if not hasattr(c, "trim"):
        return False
    if hasattr(c, "is_trimmable"):
        try:
            return bool(c.is_trimmable())
        except Exception:
            return False
    return True


def can_rollback_cache_entry(c) -> bool:
    """True if `c` supports bit-exact rollback via `trim` (KVCache) or zero-copy `.state` snapshot
    (linear-attention / SSM `ArraysCache` and composite `CacheList`)."""
    if c is None or _is_cache_trimmable(c):
        return True
    if hasattr(c, "caches") and isinstance(c.caches, list):
        return all(can_rollback_cache_entry(sub) for sub in c.caches)
    return hasattr(c, "cache") and isinstance(c.cache, list) and hasattr(c, "state")


def can_rollback_cache(cache: list[Any] | None) -> bool:
    if not cache:
        return True
    return all(can_rollback_cache_entry(c) for c in cache)


def _clone_if_mutable(x):
    if isinstance(x, np.ndarray):
        return x.copy()
    if isinstance(x, list):
        return [_clone_if_mutable(v) for v in x]
    return x


def snapshot_cache_entry(c) -> tuple[str, Any]:
    """Capture a zero-copy rollback handle for `KVCache`, `ArraysCache`, or `CacheList`."""
    if c is None:
        return ("none", None)
    if _is_cache_trimmable(c):
        return ("trim", int(getattr(c, "offset", 0)))
    if hasattr(c, "caches") and isinstance(c.caches, list):
        return ("list", [snapshot_cache_entry(sub) for sub in c.caches])
    if hasattr(c, "cache") and isinstance(c.cache, list) and hasattr(c, "state"):
        st = c.state
        if isinstance(st, tuple) and len(st) == 3:
            arr_list, left_pad, lengths = st
            return ("arrays3", ([_clone_if_mutable(a) for a in arr_list], _clone_if_mutable(left_pad), _clone_if_mutable(lengths)))
        return ("state", _clone_if_mutable(st))
    raise TypeError(f"Cache entry {type(c).__name__} does not support exact rollback")


def restore_cache_entry(c, snap: tuple[str, Any], trim_n: int | None = None) -> None:
    """Restore a single cache layer bit-exactly from `snapshot_cache_entry(c)`."""
    kind, val = snap
    if kind == "none" or c is None:
        return
    if kind == "trim":
        if trim_n is not None:
            if trim_n > 0:
                c.trim(trim_n)
        else:
            delta = int(getattr(c, "offset", 0)) - int(val)
            if delta > 0:
                c.trim(delta)
        return
    if kind == "list":
        for sub, ss in zip(c.caches, val):
            restore_cache_entry(sub, ss, trim_n=trim_n)
        return
    if kind == "arrays3":
        arr_list, left_pad, lengths = val
        c.state = ([_clone_if_mutable(a) for a in arr_list], _clone_if_mutable(left_pad), _clone_if_mutable(lengths))
        return
    if kind == "state":
        c.state = _clone_if_mutable(val)
        return
    raise ValueError(f"Unknown cache snapshot kind: {kind!r}")


def snapshot_cache(cache: list[Any]) -> list[tuple[str, Any]]:
    return [snapshot_cache_entry(c) for c in cache]


def restore_cache(cache: list[Any], snaps: list[tuple[str, Any]], trim_n: int | None = None) -> None:
    for c, sn in zip(cache, snaps):
        restore_cache_entry(c, sn, trim_n=trim_n)


def _eval_cache_states(cache: list[Any]) -> None:
    try:
        import mlx.core as mx
        from . import offload as O
    except Exception:
        return
    arrs: list[Any] = []
    for c in cache:
        if c is not None and hasattr(c, "state"):
            arrs.extend(O._arrays(c.state))
    if arrs:
        mx.eval(arrs)


def spec_generate_exact(
    model,
    cache: list[Any],
    prompt: list[int],
    k: int,
    sampler,
    processors: list[Callable],
    max_tokens: int,
    stop: Callable[[], bool],
    drafter: Callable | None = None,
    *,
    stats_out: dict[str, int] | None = None,
):
    """Lossless draft-and-verify loop supporting BOTH trimmable KV caches AND hybrid
    linear-attention (`ArraysCache` + `KVCache`) models with bit-exact state rollback.

    When drafts are rejected on a hybrid model (`n_keep < n_fed` and any layer is non-trimmable):
      1. Restores every `ArraysCache` to its exact pre-verify state snapshot and trims every
         `KVCache` back to its pre-verify offset.
      2. Re-advances the model over ONLY the accepted prefix `[y] + draft[:accepted]`.
    Thus rejected draft tokens leave ZERO residual contamination in any recurrent linear-attention
    matrix, matching resident replay bit-for-bit (and plain single-token decode when `accepted == 0`).
    """
    try:
        import mlx.core as mx
        _has_mlx = True
    except Exception:
        mx = None
        _has_mlx = False

    def _default_lookup(hist: list[int], n_tok: int, max_ngram: int = 3) -> list[int]:
        for ng in range(max_ngram, 0, -1):
            if len(hist) <= ng:
                continue
            tail = hist[-ng:]
            for i in range(len(hist) - ng - 1, -1, -1):
                if hist[i : i + ng] == tail:
                    return hist[i + ng : i + ng + n_tok]
        return []

    propose = drafter or (lambda hist, y, n: _default_lookup(hist, n))
    feedback = getattr(drafter, "feedback", None)
    all_trimmable = all(_is_cache_trimmable(c) for c in cache)
    hist = list(prompt)
    y = hist[-1]
    produced = 0
    st = stats_out if stats_out is not None else {}
    st.setdefault("rounds", 0)
    st.setdefault("drafted", 0)
    st.setdefault("accepted", 0)
    st.setdefault("rollbacks", 0)
    st.setdefault("hybrid_rollbacks", 0)

    while produced < max_tokens and not stop():
        draft = list(propose(hist, y, k))
        st["rounds"] += 1
        st["drafted"] += len(draft)

        # Snapshot BEFORE running verify when non-trimmable linear-attention layers are present and drafts exist
        snap = snapshot_cache(cache) if (draft and not all_trimmable) else None
        seq = [y] + draft
        inp = mx.array(seq)[None] if _has_mlx else np.asarray([seq], dtype=np.int64)
        logits = model(inp, cache=cache)[0]

        accepted, out = 0, []
        for j in range(len(draft) + 1):
            lj = logits[j : j + 1]
            if processors:
                ctx = mx.array(hist + out) if _has_mlx else np.asarray(hist + out, dtype=np.int64)
                for pr in processors:
                    lj = pr(ctx, lj)
            if _has_mlx and isinstance(lj, mx.array):
                logp = lj - mx.logsumexp(lj, axis=-1, keepdims=True)
                pick = int(sampler(logp).item()) if sampler is not None else int(mx.argmax(logp, axis=-1).item())
            else:
                lj_np = np.asarray(lj, dtype=np.float64)
                m = np.max(lj_np, axis=-1, keepdims=True)
                logp = lj_np - (m + np.log(np.sum(np.exp(lj_np - m), axis=-1, keepdims=True)))
                pick = int(sampler(logp)) if sampler is not None else int(np.argmax(logp, axis=-1).item())
            if j < len(draft):
                d = draft[j]
                if pick == d:
                    out.append(d)
                    accepted += 1
                    continue
                out.append(pick)
                break
            out.append(pick)

        st["accepted"] += accepted
        if feedback is not None:
            feedback(len(draft), accepted)

        n_fed = 1 + len(draft)
        n_keep = len(out)  # y + accepted drafts must remain in cache; out[-1] feeds the next round
        if n_keep < n_fed:
            st["rollbacks"] += 1
            if all_trimmable:
                for c in cache:
                    if c is not None:
                        c.trim(n_fed - n_keep)
            else:
                st["hybrid_rollbacks"] += 1
                restore_cache(cache, snap)
                keep_seq = [y] + draft[:accepted]
                keep_inp = mx.array(keep_seq)[None] if _has_mlx else np.asarray([keep_seq], dtype=np.int64)
                model(keep_inp, cache=cache)
                if _has_mlx:
                    _eval_cache_states(cache)

        for i, t in enumerate(out):
            hist.append(t)
            produced += 1
            yield t, i < accepted
            if produced >= max_tokens or stop():
                return
        y = out[-1]


_POOLED_SWITCH_CLS: dict[type, type] = {}
_POOLED_BLOCK_CLS: dict[type, type] = {}


def _fast_unique_1d(arr: np.ndarray, is_single_tok: bool) -> tuple[np.ndarray, np.ndarray | None]:
    if is_single_tok:
        flat = arr.reshape(-1)
        if len(set(flat.tolist())) == flat.size:
            return flat, None
        return np.unique(flat, return_counts=True)
    return np.unique(arr, return_counts=True)


def _commit_pooled_spec_layers(
    bank: PooledExpertBank,
    traces: list[tuple],
    all_idx_np: np.ndarray,
    count: int,
    is_single_tok: bool,
) -> None:
    """Commit hit counts, HintGate feedback, and (when evicting) ranker updates for clean speculative prefix."""
    d = bank.directory
    skip_ranker = d.all_fit
    for idx in range(count):
        tr = traces[idx]
        l_i = tr[0]
        cold_hints = tr[3] if len(tr) > 3 else None
        uniq, cnts = _fast_unique_1d(all_idx_np[idx], is_single_tok)
        d.layer_hits[l_i] += int(uniq.size)
        d.decode_steps += 1
        if cold_hints is not None:
            d.hint_gate.observe_cold_preds(cold_hints, set(uniq.tolist()))
        if not skip_ranker:
            if d.ranker.record_access(l_i, uniq, cnts):
                d._all_dirty = True
            else:
                d._dirty_layers.add(l_i)


def _replay_pooled_entries(
    bank: PooledExpertBank,
    entries: list,
    start_x: Any,
    replay_known: tuple[int, np.ndarray],
) -> Any:
    """Replay blocks starting from `first_miss` with layer `first_miss` guaranteed hit (zero sync)."""
    cur_h = start_x
    bank._in_replay = True
    bank._replay_known = replay_known
    try:
        for _li, blk, _x_in, msk, c, a, kw, _cs in entries:
            cur_h = super(type(blk), blk).__call__(cur_h, msk, c, *a, **kw)
    finally:
        bank._in_replay = False
        bank._replay_known = None
    return cur_h


def _pooled_switch_class(cls: type) -> type:
    if cls in _POOLED_SWITCH_CLS:
        return _POOLED_SWITCH_CLS[cls]

    def __call__(self, x, indices):
        import mlx.core as mx

        from . import offload as O

        proxy: _PooledLayerProxy = self._bx
        bank: PooledExpertBank = proxy.bank
        li = proxy.local_idx
        k = int(indices.shape[-1])
        proxy.k = k
        n_tokens = int(indices.size // max(1, k))
        prof = bank.prof

        # ── Fast path 1: Speculative GPU-side slot lookup (ZERO mx.eval, NEVER wait_all on prefetches!) ──
        call = lambda a, b: super(new, self).__call__(a, b)   # noqa: E731
        max_opt_tok = 4 if bank.sync_opt else 8
        if bank._in_optimistic and not bank._in_replay and n_tokens <= max_opt_tok and O.same_kernel(self, int(indices.size), bank.E):
            if bank.sync_opt:
                cold_hints = (
                    bank.directory.hint_gate.capture_cold_preds(li, bank.directory.lookup[li])
                    if bank.directory.hint_gate._pending_hints
                    else None
                )
                had_pf = False
                if bank.directory._pending_by_layer[li]:
                    # Non-blocking harvest ONLY: never stall the main thread waiting for false-positive prefetches!
                    published = bank.directory.harvest_layer_prefetches(li, wait_all=False, track_read=False)
                    had_pf = bool(published)
                lut = bank.gpu_lookup()[li]                 # [E] int32
                raw_slots = lut[indices]                    # [..., k] int32; -1 on miss
                miss_flag = mx.any(raw_slots < 0)           # lazy scalar bool
                safe_slots = mx.maximum(raw_slots, 0).astype(mx.uint32)
                bank._win_traces.append((li, indices, miss_flag, cold_hints, had_pf))
            else:
                lut = bank.gpu_lookup()[li]                 # [E] int32
                raw_slots = lut[indices]                    # [..., k] int32; -1 on miss
                miss_flag = mx.any(raw_slots < 0)           # lazy scalar bool
                safe_slots = mx.maximum(raw_slots, 0).astype(mx.uint32)
                bank._win_traces.append((li, indices, miss_flag))
            if prof is not None:
                prof["spec_layers"] = prof.get("spec_layers", 0.0) + 1.0
            return super(new, self).__call__(x, safe_slots)

        # ── Fast path 2: First missed layer during replay (already loaded, ZERO extra mx.eval!) ──
        if bank._in_replay and bank._replay_known is not None and bank._replay_known[0] == li:
            known_ids = bank._replay_known[1]
            bank._replay_known = None
            slot_ids = bank.directory.lookup[li, known_ids].astype(np.uint32)
            out = O.whole_call(self, call, x, slot_ids, bank.E)
            if bank.async_overlap:
                mx.async_eval(out)
            return out

        # ── Syncing path (with FREE piggyback miss-check for any open preceding speculative run!) ──
        is_dec = bool(n_tokens <= 8)
        if prof is not None and is_dec and not bank._in_replay and li == bank.L - 1:
            prof["decode_tokens"] = prof.get("decode_tokens", 0.0) + 1.0
        piggy_entries = bank._win_entries if (is_dec and not bank._in_replay and bank._win_traces) else None
        piggy_traces = bank._win_traces if piggy_entries is not None else None
        piggy_self = bank._piggyback_entry if piggy_entries is not None else None

        t_sync0 = time.perf_counter() if (prof is not None and is_dec) else 0.0
        preds = []
        if proxy.k and is_dec and proxy.ahead:
            for lead_i, target in enumerate(proxy.ahead, start=1):
                if target.router is not None and bank.directory.hint_gate.should_predict(li, lead_i):
                    preds.append((lead_i, target, O._predict_topk(target.router, x, k)))
            if not bank._in_replay and len(proxy.ahead) < 2 and li + 2 < bank.L and bank.window_ctrl.wants_lead2_prefetch(li):
                t2 = bank.proxies[li + 2]
                if t2.router is not None and bank.directory.hint_gate.should_predict(li, 2):
                    preds.append((2, t2, O._predict_topk(t2.router, x, k)))

        eval_list: list[Any] = [indices] + [p for _, _, p in preds]
        stacked_miss = stacked_idx = None
        if piggy_traces:
            stacked_miss = mx.stack([t[2] for t in piggy_traces])
            stacked_idx = mx.stack([t[1] for t in piggy_traces])
            eval_list.append(stacked_miss)
            eval_list.append(stacked_idx)

        mx.eval(eval_list)
        if prof is not None and is_dec:
            t_p0 = time.perf_counter()
            prof["router_sync_s"] += t_p0 - t_sync0
            prof["syncs"] = prof.get("syncs", 0.0) + 1.0
            prof["decode_calls"] += 1 + (len(piggy_traces) if piggy_traces else 0)

        # Resolve piggybacked speculative run BEFORE serving this layer
        if piggy_traces is not None and piggy_entries is not None:
            bank._win_entries = []
            bank._win_traces = []
            bank._piggyback_entry = None
            bank._win_joint_p = 1.0
            miss_flags = np.asarray(stacked_miss, dtype=np.bool_).tolist()
            all_idx_np = np.asarray(stacked_idx, dtype=np.int64)
            first_miss = next((idx for idx, m in enumerate(miss_flags) if m), None)
            layer_ids = [t[0] for t in piggy_traces]
            had_pf0 = bool(piggy_traces[0][4]) if len(piggy_traces[0]) > 4 else False

            if first_miss is None:
                _commit_pooled_spec_layers(bank, piggy_traces, all_idx_np, len(piggy_traces), n_tokens == 1)
                bank.window_ctrl.observe_window(
                    len(piggy_entries), first_miss_pos=None, layer_indices=layer_ids,
                    piggybacked=True, is_compulsory=bank.directory.all_fit, had_pf_at_0=had_pf0,
                )
            else:
                if prof is not None:
                    prof["rollbacks"] = prof.get("rollbacks", 0.0) + 1.0
                _commit_pooled_spec_layers(bank, piggy_traces, all_idx_np, first_miss, n_tokens == 1)
                # Restore caches for `first_miss .. end` AND THIS piggyback layer `li` (exact offset/state snap)!
                for idx in range(first_miss, len(piggy_entries)):
                    c = piggy_entries[idx][4]
                    if c is not None:
                        restore_cache_entry(c, piggy_entries[idx][7])
                if piggy_self is not None and piggy_self[4] is not None:
                    restore_cache_entry(piggy_self[4], piggy_self[7])
                if prof is not None and is_dec:
                    prof["plan_s"] += time.perf_counter() - t_p0
                # Load exact missing experts for `first_miss` (already evaluated!)
                m_layer = piggy_traces[first_miss][0]
                m_cold = piggy_traces[first_miss][3] if len(piggy_traces[first_miss]) > 3 else None
                m_ids = all_idx_np[first_miss]
                m_uniq, m_cnts = _fast_unique_1d(m_ids, n_tokens == 1)
                if m_cold is not None:
                    bank.directory.hint_gate.observe_cold_preds(m_cold, set(m_uniq.tolist()))
                m_assigns, _ = bank.directory.plan_decode_ensure(m_layer, m_uniq, m_cnts)
                if m_assigns:
                    bank.load_experts_sync(m_layer, m_assigns, priority="demand", track_read=(prof is not None))
                    bank.directory.publish_loaded(m_layer, m_assigns)
                bank.window_ctrl.observe_window(
                    len(piggy_entries), first_miss_pos=first_miss, layer_indices=layer_ids,
                    piggybacked=True, is_compulsory=(bank.directory.all_fit or len(bank.directory.free_slots) > 0),
                    had_pf_at_0=had_pf0,
                )
                replay_list = piggy_entries[first_miss:] + ([piggy_self] if piggy_self is not None else [])
                raise _SpecRollback(first_miss, piggy_entries[first_miss][2], replay_list, (m_layer, m_ids))

        ids = np.asarray(indices, dtype=np.int64)
        uniq, counts = _fast_unique_1d(ids, n_tokens == 1)
        if prof is not None and is_dec:
            prof["plan_s"] += time.perf_counter() - t_p0

        # Decode-sized exact call (<= 8 tokens and fits hot bank)
        if is_dec and len(uniq) <= bank.directory.hot_cap:
            if bank.async_overlap:
                assigns, miss, uniq_list, cold_hints, has_hints = bank.directory.ensure_ready_for_gpu(li, uniq)
                if assigns:
                    bank.load_experts_sync(li, assigns, priority="demand", track_read=(prof is not None))
                    bank.directory.publish_loaded(li, assigns)
                ts0 = time.perf_counter() if prof is not None else 0.0
                slot_ids = bank.directory.lookup[li, ids].astype(np.uint32)
                out = O.whole_call(self, call, x, slot_ids, bank.E)
                # Submit SwitchGLU(li) to Metal NOW so GPU runs concurrently with prefetch I/O + ranker!
                mx.async_eval(out)
                if prof is not None:
                    prof["switch_s"] += time.perf_counter() - ts0
                if preds:
                    if len(bank.directory.busy_slots) > max(8, bank.directory.hot_cap // 4):
                        bank.directory._harvest_done_prefetches(None)
                    bank.submit_gated_prefetches(li, preds, protect_slots=slot_ids.reshape(-1))
                bank.directory.finalize_decode_step(li, uniq, counts, miss, uniq_list, cold_hints, has_hints)
                if not bank._in_replay:
                    bank.window_ctrl.observe_exact_layer(
                        bank.directory.last_had_cold_before_prefetch,
                        layer=li,
                        had_miss_after_pf=bool(miss),
                        is_compulsory=(len(bank.directory.free_slots) > 0 or bank.directory.all_fit),
                    )
                return out

            # Fused single-CB order (exact 37c4613 order when flags off; avoids double-CB split when async_overlap=off)
            assigns, missed = bank.directory.plan_decode_ensure(li, uniq, counts)
            if assigns:
                bank.load_experts_sync(li, assigns, priority="demand", track_read=(prof is not None))
                bank.directory.publish_loaded(li, assigns)
            if not bank._in_replay:
                if bank.sync_opt:
                    bank.window_ctrl.observe_exact_layer(
                        bank.directory.last_had_cold_before_prefetch,
                        layer=li,
                        had_miss_after_pf=bool(missed.size > 0),
                        is_compulsory=(len(bank.directory.free_slots) > 0 or bank.directory.all_fit),
                    )
                else:
                    bank.window_ctrl.observe_exact_layer(had_miss=bank.directory.last_had_cold_before_prefetch)
            if preds:
                bank.submit_gated_prefetches(li, preds, protect_current={(li, int(e)) for e in uniq.tolist()})
            ts0 = time.perf_counter() if prof is not None else 0.0
            slot_ids = bank.directory.lookup[li, ids].astype(np.uint32)
            out = O.whole_call(self, call, x, slot_ids, bank.E)
            if prof is not None:
                prof["switch_s"] += time.perf_counter() - ts0
            return out

        if prof is not None:
            prof["prefill_calls"] += 1
        # ── Prefill / multi-token conveyor path (ZERO hot-cache wipe!) ──
        hot_hits, warm_fill, conveyor_cold = bank.directory.plan_prefill_partition(li, uniq, counts)
        if warm_fill:
            bank.load_experts_sync(li, warm_fill, priority="demand")
            bank.directory.publish_loaded(li, warm_fill)

        # If ALL experts are now resident in the hot bank, run a single full SwitchGLU call (bit-exact!)
        if not conveyor_cold:
            slot_ids = bank.directory.lookup[li, ids].astype(np.uint32)
            return O.whole_call(self, call, x, slot_ids, bank.E)

        flat = ids.reshape(-1)
        xf = x.reshape(-1, x.shape[-1])
        y = None

        # 1. Execute all hot hits in ONE batched pass (zero I/O, zero evictions)
        hot_slots_flat = bank.directory.lookup[li, flat]
        sel_hot = np.nonzero(hot_slots_flat >= 0)[0]
        if sel_hot.size > 0:
            ys_hot = O.exact_call(self, call, xf, sel_hot // k, hot_slots_flat[sel_hot], int(flat.size), bank.E)
            y = mx.zeros((flat.size, ys_hot.shape[-1]), dtype=ys_hot.dtype)
            y[mx.array(sel_hot)] = ys_hot

        # 2. Stream cold experts through the double-buffered reserved conveyor `[hot_cap .. hot_cap + conv_cap - 1]`
        conv_base = bank.directory.hot_cap
        conv_cap = bank.directory.conv_cap
        half = max(1, conv_cap // 2) if conv_cap >= 4 else conv_cap
        batches = [conveyor_cold[i : i + half] for i in range(0, len(conveyor_cold), half)]
        eb = bank.expert_bytes()

        def _kick_batch(batch_experts: list[int], buf_idx: int) -> tuple[dict[int, int], list[cf.Future]]:
            base_slot = conv_base + (buf_idx % 2) * half if half < conv_cap else conv_base
            cmap: dict[int, int] = {}
            if bank.sync_opt:
                groups: list[list[tuple[memoryview, int, int]]] = []
                for j, e in enumerate(batch_experts):
                    s = base_slot + j
                    cmap[e] = s
                    groups.extend(bank._proj_read_groups(li, e, s))
                    proxy.read_bytes += eb
                return cmap, bank.io.submit_expert_reads(groups, priority="conveyor")
            jobs: list[tuple[memoryview, int, int]] = []
            for j, e in enumerate(batch_experts):
                s = base_slot + j
                cmap[e] = s
                jobs.extend(bank._read_jobs(li, e, s))
                proxy.read_bytes += eb
            return cmap, bank.io.submit_reads(jobs, priority="conveyor")

        cur_map, cur_futs = _kick_batch(batches[0], 0)
        for bi, grp in enumerate(batches):
            for f in cur_futs:
                f.result()
            next_map, next_futs = _kick_batch(batches[bi + 1], bi + 1) if (bi + 1 < len(batches) and half < conv_cap) else (None, None)

            sel = np.nonzero(np.isin(flat, grp))[0]
            if sel.size > 0:
                c_slots = np.fromiter((cur_map[int(flat[idx])] for idx in sel), dtype=np.uint32, count=int(sel.size))
                ys = O.exact_call(self, call, xf, sel // k, c_slots, int(flat.size), bank.E)
                if y is None:
                    y = mx.zeros((flat.size, ys.shape[-1]), dtype=ys.dtype)
                y[mx.array(sel)] = ys
                mx.eval(y)   # finish GPU reads from this conveyor half before reusing it!

            if next_map is not None:
                cur_map, cur_futs = next_map, next_futs
            elif bi + 1 < len(batches):
                cur_map, cur_futs = _kick_batch(batches[bi + 1], bi + 1)

        return y.reshape(*ids.shape, y.shape[-1])

    new = type(f"Pooled{cls.__name__}", (cls,), {"__call__": __call__})
    _POOLED_SWITCH_CLS[cls] = new
    return new


def _pooled_block_class(cls: type) -> type:
    """Transformer block wrapper enabling Per-Layer Speculative Skipping + Free Piggyback
    Miss-Check + Exact Cache Rollback across consecutive MoE blocks (KVCache & hybrid ArraysCache)."""
    if cls in _POOLED_BLOCK_CLS:
        return _POOLED_BLOCK_CLS[cls]

    def __call__(self, x, mask=None, cache=None, *args, **kwargs):
        import mlx.core as mx

        from . import offload as O

        bank: PooledExpertBank = self._bx_pool
        li: int = self._bx_pool_li
        sq = int(x.shape[1]) if x.ndim >= 2 else 1

        # ── Default (sync_opt=False): exact 37c4613 coarse W in {1, 2, 4, L} optimistic window ──
        if not bank.sync_opt:
            win_target = bank.window_ctrl.window_size
            if bank._in_replay or sq > 8 or win_target <= 1 or not can_rollback_cache_entry(cache):
                return super(new, self).__call__(x, mask, cache, *args, **kwargs)
            if not bank._win_entries:
                bank.directory._harvest_done_prefetches(None)
                bank._win_target = win_target
            csnap = snapshot_cache_entry(cache)
            bank._in_optimistic = True
            bank._win_entries.append((li, self, x, mask, cache, args, kwargs, csnap))
            h = super(new, self).__call__(x, mask, cache, *args, **kwargs)

            is_last = (li == bank.L - 1)
            if len(bank._win_entries) < getattr(bank, "_win_target", win_target) and not is_last:
                return h

            entries = bank._win_entries
            traces = bank._win_traces
            bank._win_entries = []
            bank._win_traces = []
            bank._in_optimistic = False
            if len(traces) != len(entries):
                mx.eval(h)
                return h

            prof = bank.prof
            t_sync0 = time.perf_counter() if prof is not None else 0.0
            stacked_miss = mx.stack([t[2] for t in traces])
            stacked_idx = mx.stack([t[1] for t in traces])
            eval_list = [h, stacked_miss, stacked_idx]
            eval_list.extend(e[2] for e in entries[1:])
            mx.eval(eval_list)
            if prof is not None:
                t_p0 = time.perf_counter()
                prof["router_sync_s"] += t_p0 - t_sync0
                prof["syncs"] = prof.get("syncs", 0.0) + 1.0
                if is_last:
                    prof["decode_tokens"] = prof.get("decode_tokens", 0.0) + 1.0
                prof["decode_calls"] += len(entries)

            miss_flags = np.asarray(stacked_miss, dtype=np.bool_).tolist()
            all_idx_np = np.asarray(stacked_idx, dtype=np.int64)
            first_miss = next((idx for idx, m in enumerate(miss_flags) if m), None)
            if first_miss is None:
                for idx, (l_i, _ind_arr, _mf) in enumerate(traces):
                    ids_np = all_idx_np[idx]
                    uniq, cnts = np.unique(ids_np, return_counts=True)
                    bank.directory.layer_hits[l_i] += int(uniq.size)
                    bank.directory.decode_steps += 1
                    if bank.directory.ranker.record_access(l_i, uniq, cnts):
                        bank.directory._all_dirty = True
                    else:
                        bank.directory._dirty_layers.add(l_i)
                bank.directory._harvest_done_prefetches(None)
                bank.window_ctrl.observe_window(len(entries), first_miss_pos=None)
                if prof is not None:
                    prof["plan_s"] += time.perf_counter() - t_p0
                return h

            if prof is not None:
                prof["rollbacks"] = prof.get("rollbacks", 0.0) + 1.0
            for idx in range(first_miss):
                l_i = traces[idx][0]
                ids_np = all_idx_np[idx]
                uniq, cnts = np.unique(ids_np, return_counts=True)
                bank.directory.layer_hits[l_i] += int(uniq.size)
                bank.directory.decode_steps += 1
                if bank.directory.ranker.record_access(l_i, uniq, cnts):
                    bank.directory._all_dirty = True
                else:
                    bank.directory._dirty_layers.add(l_i)
            for idx in range(first_miss, len(entries)):
                c = entries[idx][4]
                if c is not None:
                    restore_cache_entry(c, entries[idx][7], trim_n=sq)
            if prof is not None:
                prof["plan_s"] += time.perf_counter() - t_p0
            m_layer = traces[first_miss][0]
            m_ids = all_idx_np[first_miss]
            m_uniq, m_cnts = np.unique(m_ids, return_counts=True)
            assigns, _missed = bank.directory.plan_decode_ensure(m_layer, m_uniq, m_cnts)
            if assigns:
                bank.load_experts_sync(m_layer, assigns, priority="demand", track_read=(prof is not None))
                bank.directory.publish_loaded(m_layer, assigns)
            bank.window_ctrl.observe_window(len(entries), first_miss_pos=first_miss)
            return _replay_pooled_entries(bank, entries[first_miss:], entries[first_miss][2], (m_layer, m_ids))

        k_est = max(1, bank.proxies[li].k or 8)

        # Exact path during replay, prefill (sq > 4 or sq*k >= sort_min), or non-rollbackable cache
        if bank._in_replay or sq > 4 or (sq * k_est >= bank._sort_min) or not can_rollback_cache_entry(cache):
            return super(new, self).__call__(x, mask, cache, *args, **kwargs)

        is_last = (li == bank.L - 1)
        do_spec, next_p = bank.window_ctrl.should_skip_layer(
            li, len(bank._win_entries), bank._win_joint_p, is_last=is_last,
        )

        if not do_spec:
            # This layer will sync. If preceding hot layers ran speculatively, piggyback their
            # miss-check onto THIS layer's own `mx.eval` for FREE!
            if bank._win_entries:
                csnap = snapshot_cache_entry(cache)
                bank._in_optimistic = False
                bank._piggyback_entry = (li, self, x, mask, cache, args, kwargs, csnap)
                try:
                    return super(new, self).__call__(x, mask, cache, *args, **kwargs)
                except _SpecRollback as rb:
                    return _replay_pooled_entries(bank, rb.replay_entries, rb.start_x, rb.replay_known)
                finally:
                    bank._piggyback_entry = None
            return super(new, self).__call__(x, mask, cache, *args, **kwargs)

        # Enter/continue speculative zero-sync run on GPU!
        csnap = snapshot_cache_entry(cache)
        bank._in_optimistic = True
        bank._win_joint_p = next_p
        bank._win_entries.append((li, self, x, mask, cache, args, kwargs, csnap))
        h = super(new, self).__call__(x, mask, cache, *args, **kwargs)

        if not is_last:
            return h

        # End-of-token flush: ONE single `mx.eval` for the entire speculative run!
        entries = bank._win_entries
        traces = bank._win_traces
        bank._win_entries = []
        bank._win_traces = []
        bank._in_optimistic = False
        bank._win_joint_p = 1.0

        if len(traces) != len(entries):
            mx.eval(h)
            return h

        prof = bank.prof
        t_sync0 = time.perf_counter() if prof is not None else 0.0
        stacked_miss = mx.stack([t[2] for t in traces])
        layer_ids = [t[0] for t in traces]
        had_pf0 = bool(traces[0][4]) if len(traces[0]) > 4 else False

        if bank.directory.all_fit and len(entries) == bank.L:
            # All-fit fast path: ONE Metal command buffer + ONE 1-byte scalar check (zero index stack,
            # zero forced activation materialization, zero ranker work on clean hit!).
            any_miss = mx.any(stacked_miss)
            mx.eval(h, any_miss)
            if prof is not None:
                t_p0 = time.perf_counter()
                prof["router_sync_s"] += t_p0 - t_sync0
                prof["syncs"] = prof.get("syncs", 0.0) + 1.0
                prof["decode_tokens"] = prof.get("decode_tokens", 0.0) + 1.0
                prof["decode_calls"] += len(entries)
            if not bool(any_miss.item()):
                d = bank.directory
                for tr in traces:
                    d.layer_hits[tr[0]] += int(tr[1].size)
                    d.decode_steps += 1
                bank.window_ctrl.observe_window(
                    len(entries), first_miss_pos=None, layer_indices=layer_ids,
                    is_compulsory=True, had_pf_at_0=False,
                )
                if prof is not None:
                    prof["plan_s"] += time.perf_counter() - t_p0
                return h
            stacked_idx = mx.stack([t[1] for t in traces])
            mx.eval(stacked_miss, stacked_idx)
        else:
            stacked_idx = mx.stack([t[1] for t in traces])
            if bank.async_overlap:
                mx.async_eval(h)
                mx.eval(stacked_miss, stacked_idx)
            else:
                mx.eval(h, stacked_miss, stacked_idx)
            if prof is not None:
                t_p0 = time.perf_counter()
                prof["router_sync_s"] += t_p0 - t_sync0
                prof["syncs"] = prof.get("syncs", 0.0) + 1.0
                prof["decode_tokens"] = prof.get("decode_tokens", 0.0) + 1.0
                prof["decode_calls"] += len(entries)

        miss_flags = np.asarray(stacked_miss, dtype=np.bool_).tolist()
        all_idx_np = np.asarray(stacked_idx, dtype=np.int64)
        first_miss = next((idx for idx, m in enumerate(miss_flags) if m), None)

        if first_miss is None:
            _commit_pooled_spec_layers(bank, traces, all_idx_np, len(traces), sq == 1)
            if bank.directory.pending:
                bank.directory._harvest_done_prefetches(None)
            bank.window_ctrl.observe_window(
                len(entries), first_miss_pos=None, layer_indices=layer_ids,
                is_compulsory=bank.directory.all_fit, had_pf_at_0=had_pf0,
            )
            if prof is not None:
                prof["plan_s"] += time.perf_counter() - t_p0
            return h

        # Exact rollback from `first_miss` (prefix `0..first_miss-1` is already exact!)
        if prof is not None:
            prof["rollbacks"] = prof.get("rollbacks", 0.0) + 1.0
        _commit_pooled_spec_layers(bank, traces, all_idx_np, first_miss, sq == 1)
        for idx in range(first_miss, len(entries)):
            c = entries[idx][4]
            if c is not None:
                restore_cache_entry(c, entries[idx][7])
        if prof is not None:
            prof["plan_s"] += time.perf_counter() - t_p0

        m_layer = traces[first_miss][0]
        m_cold = traces[first_miss][3] if len(traces[first_miss]) > 3 else None
        m_ids = all_idx_np[first_miss]
        m_uniq, m_cnts = _fast_unique_1d(m_ids, sq == 1)
        if m_cold is not None:
            bank.directory.hint_gate.observe_cold_preds(m_cold, set(m_uniq.tolist()))
        assigns, _ = bank.directory.plan_decode_ensure(m_layer, m_uniq, m_cnts)
        if assigns:
            bank.load_experts_sync(m_layer, assigns, priority="demand", track_read=(prof is not None))
            bank.directory.publish_loaded(m_layer, assigns)
        bank.window_ctrl.observe_window(
            len(entries), first_miss_pos=first_miss, layer_indices=layer_ids,
            is_compulsory=(bank.directory.all_fit or len(bank.directory.free_slots) > 0),
            had_pf_at_0=had_pf0,
        )
        return _replay_pooled_entries(bank, entries[first_miss:], entries[first_miss][2], (m_layer, m_ids))

    new = type(f"PooledBlock{cls.__name__}", (cls,), {"__call__": __call__})
    _POOLED_BLOCK_CLS[cls] = new
    return new


def install_pooled_experts(
    off,
    snap: Path | None,
    copy_dir: Path | None,
    capacity: int,
    *,
    predict: bool = True,
    srcs=None,
    depth: int = 1,
    conveyor_slots: int = 8,
    forced_window: int = 0,
    force_direct_io: bool | None = None,
    sync_opt: bool | None = None,
    async_overlap: bool | None = None,
) -> list[PooledExpertBank]:
    """Install pooled cross-layer MoE expert banks + prefill conveyor on `off: offload.Offload`."""
    import mlx.core as mx
    from . import headroom, offload as O

    t0 = time.perf_counter()
    sw_map = O.moe_switches(off.model)
    if srcs is None:
        srcs, off.src = O.expert_sources(off.model, snap, off.files, copy_dir, sw_map)

    total_expert_bytes = sum(O._src_bytes(d) for d in srcs.values())

    # Group MoE switches by identical expert tensor geometry so matching layers share ONE bank
    groups: dict[tuple, list[tuple[int, Any, dict, int, Any]]] = {}
    for i in sorted(sw_map):
        for name, sw, parent in sw_map[i]:
            d = srcs[(i, name)]
            E = O._n_experts(d)
            geom = tuple(
                (n, tuple(s[0].shape) if isinstance(s, list) else tuple(s.shape[1:]),
                 str(s[0].dtype) if isinstance(s, list) else str(s.dtype))
                for n, s in sorted(d.items())
            )
            groups.setdefault(geom, []).append((i, sw, d, E, O._router(parent, E) if predict else None))

    all_fit_all = bool(groups) and all(int(capacity) >= specs[0][3] for specs in groups.values())
    use_sync_opt = sync_opt_enabled(sync_opt, all_fit=all_fit_all, mode="pooled")
    use_async_overlap = async_overlap_enabled(async_overlap)

    def _should_use_direct_io() -> bool:
        h = headroom.host()
        if headroom.below_floor(h):
            return True
        # Only bypass OS page cache (17.3 GB/s -> 5.5 GB/s F_NOCACHE) when memory is constrained AND
        # the checkpoint's routed experts exceed spare RAM (e.g. 30B-120B oversize MoEs).
        return headroom.constrained(h) and (total_expert_bytes > h["spare"])

    io_pool = DirectFilePool(
        constrained_fn=_should_use_direct_io if use_sync_opt else headroom.constrained,
        force_direct=force_direct_io,
    )
    io_pool.register_files(off.files.fds)
    off._io_pool = io_pool

    layers, _ = O.layers_of(off.model)
    banks: list[PooledExpertBank] = []
    chain: list[_PooledLayerProxy] = []

    for geom, specs in groups.items():
        L_g = len(specs)
        E_g = specs[0][3]
        total_slots = max(L_g, min(L_g * E_g, L_g * int(capacity)))
        bank_sync_opt = sync_opt_enabled(sync_opt, all_fit=(total_slots >= L_g * E_g), mode="pooled")
        bank = PooledExpertBank(
            specs,
            total_slots=total_slots,
            io_pool=io_pool,
            conveyor_slots=conveyor_slots,
            forced_window=forced_window,
            sync_opt=bank_sync_opt,
            async_overlap=use_async_overlap,
        )
        banks.append(bank)

        # Wrap switch modules
        for li, (bidx, sw, _d, _E, _r) in enumerate(specs):
            proxy = bank.proxies[li]
            sw._bx = proxy
            sw._bx_orig_cls = type(sw)
            sw.__class__ = _pooled_switch_class(type(sw))
            chain.append(proxy)
            off.experts.append((proxy, sw))

        # Wrap consecutive transformer blocks for Per-Layer Speculative Skipping + Piggyback Miss-Check
        block_ids = [sp[0] for sp in specs]
        if block_ids == list(range(block_ids[0], block_ids[0] + len(block_ids))):
            for li, bidx in enumerate(block_ids):
                blk = layers[bidx]
                blk._bx_pool = bank
                blk._bx_pool_li = li
                blk._bx_pool_orig_cls = type(blk)
                blk.__class__ = _pooled_block_class(type(blk))

    for j, proxy in enumerate(chain):
        proxy.ahead = chain[j + 1 : j + 1 + max(1, int(depth))] if predict else []

    off._pooled_banks = banks
    gc.collect()
    mx.clear_cache()
    tot = sum(b.total_slots * b.expert_bytes() for b in banks)
    hot_tot = sum(b.directory.hot_cap for b in banks)
    conv_tot = sum(b.directory.conv_cap for b in banks)
    O.log_space(
        "MEMORY",
        f"pooled expert bank: {len(off.experts)} MoE layers · {hot_tot} pooled hot + {conv_tot} conveyor slots "
        f"({tot / GB:.2f} GB) · from {off.src} · HintGate lookahead {max(1, int(depth)) if predict else 0} · "
        f"sync_opt={'on' if use_sync_opt else 'off'} · async_overlap={'on' if use_async_overlap else 'off'} · "
        f"set up in {time.perf_counter() - t0:.1f}s",
    )
    return banks
