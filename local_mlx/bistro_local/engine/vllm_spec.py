"""Adaptive n-gram speculative proposer for vLLM (custom_class, zero-JIT).

Inspired by MTPLX's `copy_gate.py` (online round-cost & acceptance gating) and
Suffix Decoding's incremental suffix matching, this proposer runs inside vLLM's
V1 worker (`method="custom_class"`):

- Maintains an O(1)-amortized incremental n-gram index per active request slot
  instead of scanning the entire prompt with KMP on every decode step.
- Uses `min_n >= 3` (and `>= 4` on long prompts or guarded models) so common
  1-token and 2-token collisions in long contexts do not fire wasted verify passes.
- Tracks per-request acceptance and wall-time round costs (`plain_s` vs
  `verify_s`). When drafting loses to plain decoding or misses repeatedly, the
  request is gated (returning `[]`, which runs on a 1-token FULL CUDA graph) with
  a cheap periodic probe so mid-reply repetition or code rewrites immediately
  re-enable full-speed speculation.
- Reads persisted host `spec_auto` verdicts via `BISTRO_VLLM_SPEC_STATE` at
  engine startup so a cold remote machine applies learned settings before the
  first token.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import json
import os
import time
from typing import Any


_MAX_POSITIONS = 8


def load_spec_state() -> dict[str, Any]:
    raw = (os.environ.get("BISTRO_VLLM_SPEC_STATE") or "").strip()
    if not raw:
        return {}
    try:
        parsed = json.loads(raw)
        return parsed if isinstance(parsed, dict) else {}
    except ValueError:
        return {}


@dataclass
class _SlotState:
    prompt_len: int = 0
    last_num_tokens: int = 0
    last_tail_tok: int = -1
    prefix_sig: tuple[int, ...] = ()
    indexed_upto: int = 0
    index: dict[tuple[int, ...], list[int]] = field(default_factory=dict)

    # Online acceptance & round-cost meter (MTPLX copy_gate style)
    last_draft_len: int = 0
    last_step_t: float = 0.0
    plain_seen: int = 0
    plain_n: int = 0
    plain_s: float = 0.0
    verify_seen: int = 0
    verify_n: int = 0
    verify_s: float = 0.0
    verify_tok_ema: float = 1.0

    drafted: int = 0
    accepted: int = 0
    misses: int = 0
    streak: int = 0
    gated: bool = False
    cooldown: int = 16
    steps_since_probe: int = 0

    def observe_plain(self, dt: float) -> None:
        self.plain_seen += 1
        if self.plain_seen <= 1 or dt <= 0.0:
            return
        if self.plain_n >= 2 and dt > 5.0 * self.plain_s:
            return
        self.plain_n += 1
        w = max(0.15, 1.0 / self.plain_n)
        self.plain_s += w * (dt - self.plain_s)

    def observe_verify(self, dt: float, committed: int) -> None:
        self.verify_seen += 1
        if self.verify_seen <= 1 or dt <= 0.0:
            return
        if self.verify_n >= 2 and dt > 5.0 * self.verify_s:
            return
        self.verify_n += 1
        w = max(0.15, 1.0 / self.verify_n)
        self.verify_s += w * (dt - self.verify_s)
        self.verify_tok_ema += w * (float(committed) - self.verify_tok_ema)

    def cost_loses(self) -> bool:
        if self.plain_n < 2 or self.verify_n < 2:
            return False
        if self.plain_s <= 0.0 or self.verify_s <= 0.0:
            return False
        plain_tps = 1.0 / self.plain_s
        verify_tps = self.verify_tok_ema / self.verify_s
        return verify_tps < 0.97 * plain_tps


def _signature(row: Any, num_tokens: int) -> tuple[int, ...]:
    if num_tokens <= 0:
        return ()
    if num_tokens <= 4:
        return tuple(int(row[i]) for i in range(num_tokens))
    mid = num_tokens // 2
    return (int(row[0]), int(row[1]), int(row[mid]), int(row[num_tokens - 1]))


class AdaptiveNgramProposer:
    """vLLM V1 `custom_class` proposer with incremental indexing and online gating."""

    def __init__(self, vllm_config: Any):
        spec = vllm_config.speculative_config
        assert spec is not None, "Speculative config must be set"
        state = load_spec_state()
        self.k = max(1, int(getattr(spec, "num_speculative_tokens", None) or state.get("tokens") or 4))
        self.max_model_len = int(vllm_config.model_config.max_model_len)
        self.base_n = max(2, int(state.get("min_n") or getattr(spec, "prompt_lookup_min", None) or 3))
        self.max_n = max(self.base_n, int(state.get("max_n") or getattr(spec, "prompt_lookup_max", None) or 5))
        self.adaptive = bool(state.get("adaptive", True))
        self.initial_guard = bool(state.get("guard", False))
        self.probe_interval = max(4, int(state.get("probe_interval") or 16))
        self.long_prompt_threshold = max(128, int(state.get("long_prompt_threshold") or 512))
        self._slots: dict[int, _SlotState] = {}
        self.stats = {
            "steps": 0,
            "drafted_steps": 0,
            "plain_steps": 0,
            "gated_steps": 0,
            "ungates": 0,
            "drafted_tokens": 0,
            "accepted_tokens": 0,
        }

    def update_state(self, state: dict[str, Any]) -> dict[str, Any]:
        """Live update from `WorkerFacts.bistro_spec_state` without restarting vLLM."""
        if not isinstance(state, dict):
            return self.snapshot()
        if "adaptive" in state:
            self.adaptive = bool(state["adaptive"])
        if "guard" in state:
            self.initial_guard = bool(state["guard"])
        if "min_n" in state and state["min_n"]:
            self.base_n = max(2, int(state["min_n"]))
            self.max_n = max(self.base_n, self.max_n)
        if "max_n" in state and state["max_n"]:
            self.max_n = max(self.base_n, int(state["max_n"]))
        if "probe_interval" in state and state["probe_interval"]:
            self.probe_interval = max(4, int(state["probe_interval"]))
        return self.snapshot()

    def snapshot(self) -> dict[str, Any]:
        return dict(
            self.stats,
            k=self.k,
            min_n=self.base_n,
            max_n=self.max_n,
            adaptive=self.adaptive,
            guard=self.initial_guard,
            active_slots=len(self._slots),
        )

    def _reset_if_new(self, slot: int, row: Any, num_tokens: int, sampled_len: int) -> _SlotState:
        st = self._slots.get(slot)
        is_new = st is None
        if not is_new:
            assert st is not None
            if (num_tokens < st.last_num_tokens
                    or num_tokens > st.last_num_tokens + max(self.k + 2, sampled_len + 2)):
                is_new = True
            elif st.last_num_tokens > 0 and int(row[st.last_num_tokens - 1]) != st.last_tail_tok:
                is_new = True
            elif st.prompt_len > 0 and _signature(row, st.prompt_len) != st.prefix_sig:
                is_new = True
        if is_new:
            prompt_len = max(0, num_tokens - sampled_len)
            st = _SlotState(
                prompt_len=prompt_len,
                prefix_sig=_signature(row, prompt_len) if prompt_len > 0 else (),
                cooldown=self.probe_interval,
            )
            self._slots[slot] = st
        assert st is not None
        return st

    def _index_new_tokens(self, st: _SlotState, row: Any, num_tokens: int) -> None:
        base_n = self.base_n
        # Index all base_n-grams ending before `num_tokens - 1` (so at least 1 token follows the match).
        limit = num_tokens - base_n
        if limit <= st.indexed_upto:
            return
        start = st.indexed_upto
        # Convert the newly added slice once to Python ints for fast tuple construction.
        seq = row[start : num_tokens].tolist()
        idx = st.index
        span = limit - start
        if base_n == 3:
            for j in range(span):
                key = (seq[j], seq[j + 1], seq[j + 2])
                pos = start + j
                bucket = idx.get(key)
                if bucket is None:
                    idx[key] = [pos]
                elif len(bucket) < _MAX_POSITIONS:
                    bucket.append(pos)
                else:
                    # Keep the earliest 2 positions (full continuation) plus the 6 most recent.
                    bucket[2:-1] = bucket[3:]
                    bucket[-1] = pos
        else:
            for j in range(span):
                key = tuple(seq[j : j + base_n])
                pos = start + j
                bucket = idx.get(key)
                if bucket is None:
                    idx[key] = [pos]
                elif len(bucket) < _MAX_POSITIONS:
                    bucket.append(pos)
                else:
                    bucket[2:-1] = bucket[3:]
                    bucket[-1] = pos
        st.indexed_upto = limit

    def _match(self, st: _SlotState, row: Any, num_tokens: int, min_match: int, max_draft: int) -> tuple[int, list[int]]:
        base_n = self.base_n
        if num_tokens < min_match + 1:
            return 0, []
        tail_start = num_tokens - base_n
        key = tuple(int(row[tail_start + j]) for j in range(base_n))
        positions = st.index.get(key)
        if not positions:
            return 0, []
        best_len = 0
        best_avail = 0
        best_pos = -1
        max_extra = min(self.max_n - base_n, tail_start)
        for pos in reversed(positions):
            if pos >= tail_start:
                continue
            avail = num_tokens - (pos + base_n)
            if avail <= 0:
                continue
            extra = 0
            limit_extra = min(max_extra, pos)
            while extra < limit_extra and int(row[pos - 1 - extra]) == int(row[tail_start - 1 - extra]):
                extra += 1
            match_len = base_n + extra
            if match_len < min_match:
                continue
            usable = min(max_draft, avail)
            if match_len > best_len or (match_len == best_len and usable > best_avail):
                best_len = match_len
                best_avail = usable
                best_pos = pos
                if best_len == self.max_n and best_avail == max_draft:
                    break
        if best_pos < 0 or best_avail <= 0:
            return 0, []
        start = best_pos + base_n
        draft = [int(x) for x in row[start : start + best_avail].tolist()]
        return best_len, draft

    def propose(
        self,
        sampled_token_ids: list[list[int]],
        num_tokens_no_spec: Any,
        token_ids_cpu: Any,
        slot_mappings: Any = None,
    ) -> list[list[int]]:
        del slot_mappings
        now = time.perf_counter()
        n_reqs = len(sampled_token_ids)
        # Drop stale slots when batch shrinks.
        if len(self._slots) > n_reqs:
            for dead in [k for k in self._slots if k >= n_reqs]:
                self._slots.pop(dead, None)

        out: list[list[int]] = []
        for i, sampled in enumerate(sampled_token_ids):
            if not sampled:
                out.append([])
                continue
            num_tokens = int(num_tokens_no_spec[i])
            if num_tokens <= self.base_n or num_tokens >= self.max_model_len:
                out.append([])
                continue
            row = token_ids_cpu[i]
            st = self._reset_if_new(i, row, num_tokens, len(sampled))
            self.stats["steps"] += 1

            # 1. Book the previous step's outcome and round wall time.
            dt = (now - st.last_step_t) if st.last_step_t > 0.0 else 0.0
            if st.last_draft_len > 0:
                accepted = max(0, min(st.last_draft_len, len(sampled) - 1))
                st.drafted += st.last_draft_len
                st.accepted += accepted
                self.stats["drafted_tokens"] += st.last_draft_len
                self.stats["accepted_tokens"] += accepted
                st.observe_verify(dt, 1 + accepted)
                if accepted > 0:
                    st.misses = 0
                    st.streak += 1
                    if st.gated and accepted >= 2:
                        st.gated = False
                        st.cooldown = self.probe_interval
                        st.steps_since_probe = 0
                        self.stats["ungates"] += 1
                else:
                    st.misses += 1
                    st.streak = 0
                    if st.gated:
                        st.cooldown = min(64, st.cooldown * 2)
                    elif self.adaptive:
                        low_acc = st.drafted >= 8 and (st.accepted / st.drafted) < 0.15
                        if st.misses >= 2 or low_acc or st.cost_loses():
                            st.gated = True
                            st.steps_since_probe = 0
            elif st.last_num_tokens > 0:
                st.observe_plain(dt)

            st.last_num_tokens = num_tokens
            st.last_tail_tok = int(row[num_tokens - 1])
            st.last_step_t = now

            # 2. If gated, return [] immediately except on periodic cheap probes.
            if self.adaptive and st.gated:
                st.steps_since_probe += 1
                if st.steps_since_probe < st.cooldown:
                    st.last_draft_len = 0
                    self.stats["gated_steps"] += 1
                    self.stats["plain_steps"] += 1
                    out.append([])
                    continue
                # Probe step: index lazily and require a strong >=4-gram match.
                self._index_new_tokens(st, row, num_tokens)
                max_draft = min(self.k, self.max_model_len - num_tokens)
                _, draft = self._match(st, row, num_tokens, max(self.base_n + 1, 4), max_draft)
                if draft:
                    st.steps_since_probe = 0
                    st.last_draft_len = len(draft)
                    self.stats["drafted_steps"] += 1
                    out.append(draft)
                else:
                    st.last_draft_len = 0
                    self.stats["gated_steps"] += 1
                    self.stats["plain_steps"] += 1
                    out.append([])
                continue

            # 3. Ungated step: update incremental index and look up trailing n-gram.
            self._index_new_tokens(st, row, num_tokens)
            max_draft = min(self.k, self.max_model_len - num_tokens)
            if max_draft <= 0:
                st.last_draft_len = 0
                self.stats["plain_steps"] += 1
                out.append([])
                continue

            # Guarded models or long prompts require a 4-gram match before unlocking
            # shorter matches, eliminating spurious collisions on long plain prompts
            # while still accelerating repetitive text from token 4.
            cautious = self.adaptive and st.streak == 0 and (
                self.initial_guard or st.prompt_len >= self.long_prompt_threshold
            )
            min_match = max(self.base_n + 1, 4) if cautious else self.base_n
            match_len, draft = self._match(st, row, num_tokens, min_match, max_draft)
            if draft:
                # On an unproven 3-gram match, draft conservatively (up to 2 tokens)
                # until one step accepts and confirms repetition.
                if self.adaptive and st.streak == 0 and match_len <= 3 and len(draft) > 2:
                    draft = draft[:2]
                st.last_draft_len = len(draft)
                self.stats["drafted_steps"] += 1
                out.append(draft)
            else:
                st.last_draft_len = 0
                self.stats["plain_steps"] += 1
                out.append([])
        return out

    def load_model(self, *args: Any, **kwargs: Any) -> None:
        return None
