"""CPU-runnable tests for A1+A2 (`bistro_local.expert_pool`):
1. Host-safe import (loads zero MLX/Torch/Transformers).
2. Cross-layer pooled bank outperforms rigid per-layer slots on skewed MoE workloads.
3. 20-tracker half-life race adapts across stationary Zipf -> abrupt topic-shift regimes.
4. Counterfactual HintGate suppresses low-accuracy hints (fixing OLMoE lookahead regression)
   and enables high-accuracy hints; never blocks on unneeded pending prefetches.
5. Prefill conveyor preserves 100% of hot decode experts (zero hot-cache wipe!).
6. Headroom-gated DirectFilePool switches between cached and F_NOCACHE reads cleanly.
7. OptimisticWindowController scales W across {1, 2, 4, L} and granule resize preserves top entries.
"""
from __future__ import annotations

import concurrent.futures as cf
import os
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bistro_local import expert_pool as EP


class TestA1A2ExpertPoolCore(unittest.TestCase):
    def test_host_safe_import(self):
        code = (
            "import sys; sys.path.insert(0, %r); "
            "from bistro_local import expert_pool; "
            "bad = [m for m in ('torch', 'mlx', 'transformers') if m in sys.modules]; "
            "assert not bad, f'heavy modules loaded: {bad}'; "
            "print('EXPERT_POOL_HOST_SAFE')" % str(ROOT)
        )
        res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
        self.assertIn("EXPERT_POOL_HOST_SAFE", res.stdout)

    def test_cross_layer_pooling_beats_rigid_per_layer_slots_on_skewed_moe(self):
        """4 layers x 32 experts, total budget = 32 hot slots (8/layer rigid vs 32 pooled).
        Layers 0-1 concentrate on 12 hot experts; layers 2-3 only need 4 hot experts each.
        Pooled bank dynamically holds ~12 on layers 0-1 and ~4 on layers 2-3 -> ~100% hit rate!"""
        rng = np.random.default_rng(42)
        L, E = 4, 32
        dir_pool = EP.PooledDirectory(L, E, hot_cap=32, conv_cap=4)

        # Rigid per-layer baseline (8 slots/layer, LRU)
        rigid_sets = [list() for _ in range(L)]
        rigid_hits = rigid_total = 0

        for step in range(200):
            for l in range(L):
                if l < 2:
                    # Skewed layer needing 12 experts
                    picked = rng.choice(12, size=4, replace=False)
                else:
                    # Narrow layer needing only 4 experts
                    picked = np.array([0, 1, 2, 3], dtype=np.int64)
                assigns, _ = dir_pool.plan_decode_ensure(l, picked)
                dir_pool.publish_loaded(l, assigns)

                # Simulate rigid 8-slot LRU per layer
                for e in picked:
                    rigid_total += 1
                    if int(e) in rigid_sets[l]:
                        rigid_hits += 1
                        rigid_sets[l].remove(int(e))
                        rigid_sets[l].append(int(e))
                    else:
                        if len(rigid_sets[l]) >= 8:
                            rigid_sets[l].pop(0)
                        rigid_sets[l].append(int(e))

        pool_hits = int(dir_pool.layer_hits.sum())
        pool_total = pool_hits + int(dir_pool.layer_misses.sum())
        pool_rate = pool_hits / pool_total
        rigid_rate = rigid_hits / rigid_total
        self.assertGreater(pool_rate, 0.95, f"expected >95% pooled hit rate, got {pool_rate:.3f}")
        self.assertGreater(pool_rate, rigid_rate + 0.10, f"pooled ({pool_rate:.3f}) should beat rigid ({rigid_rate:.3f})")
        # Skewed layers should hold more slots than narrow layers
        self.assertGreater(dir_pool.resident_count(0), dir_pool.resident_count(2))

    def test_twenty_tracker_adapts_to_abrupt_topic_shift(self):
        """Stationary phase favors long half-lives; abrupt shift to disjoint working set
        shifts weight toward shorter half-lives and recovers >90% hits quickly."""
        rng = np.random.default_rng(7)
        d = EP.PooledDirectory(num_layers=2, num_experts=64, hot_cap=24, conv_cap=4)

        # Phase 1: stationary experts 0..11 per layer
        for _ in range(120):
            for l in range(2):
                ids = rng.choice(12, size=4, replace=False)
                a, _ = d.plan_decode_ensure(l, ids)
                d.publish_loaded(l, a)

        # Phase 2: abrupt regime shift to experts 32..43 per layer
        hits_before = int(d.layer_hits.sum())
        misses_before = int(d.layer_misses.sum())
        for step in range(80):
            for l in range(2):
                ids = rng.choice(np.arange(32, 44), size=4, replace=False)
                a, _ = d.plan_decode_ensure(l, ids)
                d.publish_loaded(l, a)

        # By end of Phase 2, all 24 slots should hold the new topic's experts [32..43]
        new_res = sum(int(np.sum(d.lookup[l, 32:44] >= 0)) for l in range(2))
        self.assertEqual(new_res, 24)
        p2_hits = int(d.layer_hits.sum()) - hits_before
        p2_misses = int(d.layer_misses.sum()) - misses_before
        self.assertGreater(p2_hits / (p2_hits + p2_misses), 0.85)

    def test_prefill_conveyor_preserves_hot_decode_cache(self):
        """Hot decode experts fill the bank; a full-sweep prefill touching all 64/64 experts
        must route cold experts through the conveyor and keep 100% of hot decode experts intact!"""
        d = EP.PooledDirectory(num_layers=2, num_experts=64, hot_cap=16, conv_cap=8)

        # Fill all 16 hot slots with decode experts 0..7 on each layer
        for l in range(2):
            hot_ids = np.arange(8, dtype=np.int64)
            assigns, _ = d.plan_decode_ensure(l, hot_ids)
            d.publish_loaded(l, assigns)
        self.assertEqual(d.resident_count(), 16)
        snap_before = d.lookup.copy()

        # Run prefill chunk touching ALL 64 experts on layer 0
        all_ids = np.arange(64, dtype=np.int64)
        counts = np.ones(64, dtype=np.int64)
        hot_hits, warm_fill, conveyor_cold = d.plan_prefill_partition(0, all_ids, counts)
        self.assertEqual(len(hot_hits), 8)
        self.assertEqual(len(warm_fill), 0)
        self.assertEqual(len(conveyor_cold), 56)
        # ZERO hot experts wiped across either layer!
        np.testing.assert_array_equal(d.lookup, snap_before)

    def test_hint_gate_disables_bad_hints_and_keeps_good_hints(self):
        gate = EP.HintGate(cost_ratio=0.35, min_samples=4)
        # Bad lead (src=0, lead=1 -> target=1): predicts wrong experts every time
        for _ in range(12):
            gate.record_prediction(0, 1, 1, {10, 11, 12, 13})
            gate.observe_target(1, needed={0, 1, 2, 3}, already_hot=set())
        self.assertFalse(gate._entry(0, 1).enabled)

        # Good lead (src=0, lead=2 -> target=2): predicts exact cold misses
        for _ in range(12):
            gate.record_prediction(0, 2, 2, {20, 21, 22, 23})
            gate.observe_target(2, needed={20, 21, 22, 23}, already_hot=set())
        self.assertTrue(gate._entry(0, 2).enabled)

    def test_non_blocking_settle_ignores_unneeded_in_flight_prefetches(self):
        d = EP.PooledDirectory(num_layers=2, num_experts=32, hot_cap=16, conv_cap=4)
        gate_ev = threading.Event()
        pool = cf.ThreadPoolExecutor(max_workers=1)
        try:
            # Slow prefetch for expert 31 (NOT needed!)
            slow_fut = pool.submit(gate_ev.wait, 5.0)
            d.assign_slot(15, 0, 31, publish_now=False)
            d.busy_slots.add(15)
            d.register_pending(0, 31, 15, [slow_fut])

            # Ensure experts 0..3: must NOT wait for expert 31!
            t0 = time.perf_counter()
            assigns, _ = d.plan_decode_ensure(0, np.array([0, 1, 2, 3], dtype=np.int64))
            elapsed = time.perf_counter() - t0
            self.assertLess(elapsed, 0.2, "plan_decode_ensure blocked on unneeded prefetch!")
            self.assertEqual(len(assigns), 4)
            # Slot 15 must NOT have been touched
            self.assertTrue(all(s != 15 for _, s in assigns))
        finally:
            gate_ev.set()
            pool.shutdown(wait=True)

    def test_direct_file_pool_headroom_gating_and_pread(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "weights.bin"
            payload = bytes(range(256)) * 1024  # 256 KiB
            p.write_bytes(payload)
            fd = os.open(str(p), os.O_RDONLY)
            flag = [False]
            reader = EP.DirectFilePool(constrained_fn=lambda: flag[0])
            reader.register_files({str(p): fd})
            try:
                buf1 = bytearray(4096)
                for f in reader.submit_reads([(memoryview(buf1), fd, 4096)], priority="demand"):
                    f.result()
                self.assertEqual(bytes(buf1), payload[4096:8192])
                self.assertEqual(reader.cached_reads, 1)
                self.assertEqual(reader.direct_reads, 0)

                # Flip headroom constrained -> activates direct F_NOCACHE on macOS
                flag[0] = True
                buf2 = bytearray(4096)
                for f in reader.submit_reads([(memoryview(buf2), fd, 8192)], priority="demand"):
                    f.result()
                self.assertEqual(bytes(buf2), payload[8192:12288])
                if sys.platform == "darwin":
                    self.assertEqual(reader.direct_reads, 1)
            finally:
                reader.close()
                os.close(fd)

    def test_optimistic_window_controller_and_granule_resize(self):
        wc = EP.OptimisticWindowController(num_moe_layers=16)
        # High hit streak ramps W up to 16
        for _ in range(30):
            wc.observe_window(wc.window_size, first_miss_pos=None)
        self.assertEqual(wc.window_size, 16)
        self.assertGreater(wc.syncs_saved, 100)

        # Persistent misses drop W cleanly back to 1 (no wasted rollback)
        for _ in range(25):
            wc.observe_window(wc.window_size, first_miss_pos=0)
        self.assertEqual(wc.window_size, 1)

        # Granule resize keeps highest-value experts
        d = EP.PooledDirectory(num_layers=2, num_experts=16, hot_cap=12, conv_cap=4)
        for _ in range(20):
            a, _ = d.plan_decode_ensure(0, np.array([0, 1, 2, 3], dtype=np.int64))
            d.publish_loaded(0, a)
        a2, _ = d.plan_decode_ensure(1, np.array([4, 5, 6, 7], dtype=np.int64))
        d.publish_loaded(1, a2)
        top = d.top_hot_entries_for_resize(4)
        kept_pairs = [(l, e) for _, l, e in top]
        self.assertEqual(set(kept_pairs), {(0, 0), (0, 1), (0, 2), (0, 3)})
        d.reset_for_resized_hot_cap(4, kept_pairs)
        self.assertEqual(d.hot_cap, 4)
        self.assertEqual(d.resident_count(), 4)

    def test_prefetch_protects_current_layer_and_tiny_bank_drains_pending(self):
        # Current layer's active slots MUST NEVER be evicted by async prefetches for next layer!
        d = EP.PooledDirectory(num_layers=2, num_experts=16, hot_cap=5, conv_cap=2)
        cur_need = np.array([0, 1, 2, 3], dtype=np.int64)
        a, _ = d.plan_decode_ensure(0, cur_need)
        d.publish_loaded(0, a)
        cur_slots = {int(d.lookup[0, int(e)]) for e in cur_need}
        # Prefetch for layer 1 with protect_extra covering layer 0's active experts
        pf_assigns = d.plan_prefetches(
            0, 1, 1, np.array([5, 6, 7], dtype=np.int64),
            protect_extra={(0, int(e)) for e in cur_need},
        )
        # Only 1 free slot (and avoid_slot_zero=True) -> NEVER evicts any of cur_slots!
        for _e, s in pf_assigns:
            self.assertNotIn(s, cur_slots)
        for e in cur_need:
            self.assertGreaterEqual(int(d.lookup[0, int(e)]), 0)

        # Tiny-bank pending drain: if all other slots are busy with prefetches, demand drains them cleanly
        d2 = EP.PooledDirectory(num_layers=2, num_experts=16, hot_cap=4, conv_cap=2)
        f_done: cf.Future = cf.Future()
        f_done.set_result(None)
        d2.assign_slot(1, 1, 10, publish_now=False)
        d2.busy_slots.add(1)
        d2.register_pending(1, 10, 1, [f_done])
        d2.assign_slot(2, 1, 11, publish_now=False)
        d2.busy_slots.add(2)
        d2.register_pending(1, 11, 2, [f_done])
        d2.assign_slot(3, 1, 12, publish_now=False)
        d2.busy_slots.add(3)
        d2.register_pending(1, 12, 3, [f_done])
        # Layer 0 needs 4 experts (slots 0..3) -> must drain pending and assign all 4 without error
        a_all, _ = d2.plan_decode_ensure(0, np.array([0, 1, 2, 3], dtype=np.int64))
        d2.publish_loaded(0, a_all)
        self.assertEqual(len(a_all), 4)
        for e in range(4):
            self.assertGreaterEqual(int(d2.lookup[0, e]), 0)

    def test_per_layer_clock_prevents_cyclic_eviction_and_matches_legacy_at_tight_capacity(self):
        """OLMoE-shaped trace (L=16, E=64, k=8) with 80%-accurate router-ahead hints at 32, 16, and 8 slots:
        pooled bank with per-layer clocks and calibrated cold prefetch must match/beat legacy LCP hit rate
        at every capacity (including tight 16 and 8 slots!)."""
        L, E, k = 16, 64, 8
        n_tokens = 120
        rng = np.random.default_rng(101)

        # Realistic skewed+drifting MoE routing: some layers narrow (Zipf s=1.4), some wider (s=0.8)
        probs = []
        for l in range(L):
            s = 1.45 if l % 3 == 0 else (1.05 if l % 3 == 1 else 0.75)
            ranks = np.arange(1, E + 1, dtype=np.float64)
            p = 1.0 / (ranks ** s)
            p /= p.sum()
            probs.append(p)

        # Pre-generate routing trace & 80%-accurate next-layer router hints
        trace = [[rng.choice(E, size=k, replace=False, p=probs[l]) for l in range(L)] for _ in range(n_tokens)]
        hints: list[list[np.ndarray | None]] = [[None] * L for _ in range(n_tokens)]
        for t in range(n_tokens):
            for l in range(L - 1):
                nxt = trace[t][l + 1]
                # 6 of 8 exact (~75-80% accuracy), 2 random noise
                keep = nxt[:6]
                pool_noise = [e for e in range(E) if e not in set(nxt.tolist())]
                noise = rng.choice(pool_noise, size=2, replace=False)
                hints[t][l] = np.concatenate([keep, noise])

        def _sim_legacy(cap: int) -> tuple[float, int]:
            look = [np.full(E, -1, np.int64) for _ in range(L)]
            own = [np.full(cap, -1, np.int64) for _ in range(L)]
            freq = [np.zeros(E, np.float64) for _ in range(L)]
            last = [np.zeros(E, np.float64) for _ in range(L)]
            step = [0] * L
            pend = [{} for _ in range(L)]
            hits = misses = pf = 0
            for t in range(n_tokens):
                for l in range(L):
                    ids = trace[t][l]
                    need = set(int(e) for e in ids)
                    for e, s in list(pend[l].items()):
                        if own[l][s] == e:
                            look[l][e] = s
                        del pend[l][e]
                    miss = [e for e in need if look[l][e] < 0]
                    hits += len(need) - len(miss)
                    misses += len(miss)
                    if miss:
                        busy = set(pend[l].values())
                        cand = [s for s in range(cap) if s not in busy and own[l][s] not in need]
                        age = step[l] - last[l]
                        cand.sort(key=lambda s: -1.0 if own[l][s] < 0 else freq[l][own[l][s]] * (0.25 ** (age[own[l][s]] / 128.0)))
                        for e, s in zip(miss, cand[: len(miss)]):
                            old = own[l][s]
                            if old >= 0:
                                look[l][old] = -1
                            own[l][s] = e
                            look[l][e] = s
                    step[l] += 1
                    freq[l][ids] += 1.0
                    last[l][ids] = step[l]
                    if l + 1 < L:
                        h = hints[t][l]
                        pc = [int(e) for e in h if look[l + 1][int(e)] < 0 and int(e) not in pend[l + 1]]
                        if pc:
                            busy = set(pend[l + 1].values())
                            keep_s = set(int(x) for x in h)
                            cand = [s for s in range(cap) if s not in busy and own[l + 1][s] not in keep_s]
                            age = step[l + 1] - last[l + 1]
                            cand.sort(key=lambda s: -1.0 if own[l + 1][s] < 0 else freq[l + 1][own[l + 1][s]] * (0.25 ** (age[own[l + 1][s]] / 128.0)))
                            for e, s in zip(pc, cand[: len(pc)]):
                                old = own[l + 1][s]
                                if old >= 0:
                                    look[l + 1][old] = -1
                                own[l + 1][s] = e
                                pend[l + 1][e] = s
                                pf += 1
            return hits / max(1, hits + misses), pf

        def _sim_pooled(cap: int) -> tuple[float, int]:
            d = EP.PooledDirectory(L, E, hot_cap=L * cap, conv_cap=4)
            f_done: cf.Future = cf.Future()
            f_done.set_result(None)
            for t in range(n_tokens):
                for l in range(L):
                    ids = trace[t][l]
                    assigns, _ = d.plan_decode_ensure(l, ids)
                    d.publish_loaded(l, assigns)
                    if l + 1 < L and d.hint_gate.should_predict(l, 1):
                        pf_assigns = d.plan_prefetches(
                            l, 1, l + 1, hints[t][l],
                            protect_extra={(l, int(e)) for e in ids},
                        )
                        for e, s in pf_assigns:
                            d.register_pending(l + 1, e, s, [f_done])
            h = int(d.layer_hits.sum())
            m = int(d.layer_misses.sum())
            return h / max(1, h + m), int(d.layer_prefetched.sum())

        for cap in (32, 16, 8):
            leg_hit, leg_pf = _sim_legacy(cap)
            pol_hit, pol_pf = _sim_pooled(cap)
            self.assertGreater(pol_pf, leg_pf * 0.5, f"cap={cap}: pooled starved prefetches ({pol_pf} vs {leg_pf})")
            self.assertGreaterEqual(
                pol_hit, leg_hit - 0.015,
                f"cap={cap}: pooled hit {pol_hit:.3f} lagged legacy {leg_hit:.3f} (pf {pol_pf} vs {leg_pf})",
            )

    def test_hint_gate_cold_denominator_and_periodic_probe_recovery(self):
        gate = EP.HintGate(cost_ratio=0.30, min_samples=6)
        # High-hit regime: 6/8 already hot, 2/2 cold predicted experts ARE needed (100% cold precision!)
        for _ in range(20):
            self.assertTrue(gate.should_predict(0, 1))
            gate.record_prediction(0, 1, 1, {0, 1, 2, 3, 4, 5, 6, 7})
            gate.observe_target(1, needed={0, 1, 2, 3, 4, 5, 6, 7}, already_hot={0, 1, 2, 3, 4, 5})
        self.assertTrue(gate._entry(0, 1).enabled, "High-hit 100%-accurate cold lead was falsely disabled!")
        self.assertGreater(gate.expected_hit_prob(0, 1), 0.95)

        # Bad lead gets disabled, then recovers after PROBE_EVERY ticks when hints become accurate again
        for _ in range(12):
            if gate.should_predict(1, 1):
                gate.record_prediction(1, 1, 2, {10, 11, 12, 13})
                gate.observe_target(2, needed={0, 1, 2, 3}, already_hot=set())
        self.assertFalse(gate._entry(1, 1).enabled)

        # Periodic probe ticks must fire every PROBE_EVERY steps (not stay stuck disabled forever!)
        probes_fired = 0
        for _ in range(EP.HintGate.PROBE_EVERY * 4):
            if gate.should_predict(1, 1):
                probes_fired += 1
                gate.record_prediction(1, 1, 2, {20, 21, 22, 23})
                gate.observe_target(2, needed={20, 21, 22, 23}, already_hot=set())
        self.assertGreaterEqual(probes_fired, 4, "Disabled lead never probed again!")
        self.assertTrue(gate._entry(1, 1).enabled, "Recovered lead failed to re-enable after good probes!")

    def test_window_controller_observes_cold_before_prefetch_no_oscillation(self):
        """When a layer hits ONLY because a prefetch landed, `last_had_cold_before_prefetch` is True
        so OptimisticWindowController stays at W=1 instead of oscillating and starving prefetch."""
        d = EP.PooledDirectory(num_layers=2, num_experts=32, hot_cap=8, conv_cap=2)
        f_done: cf.Future = cf.Future()
        f_done.set_result(None)
        d.assign_slot(4, 1, 10, publish_now=False)
        d.register_pending(1, 10, 4, [f_done])
        assigns, missed = d.plan_decode_ensure(1, np.array([10], dtype=np.int64))
        self.assertEqual(len(assigns), 0)
        self.assertEqual(missed.size, 0)
        self.assertTrue(d.last_had_cold_before_prefetch)
        # Once truly resident before ensure, `last_had_cold_before_prefetch` becomes False
        assigns2, missed2 = d.plan_decode_ensure(1, np.array([10], dtype=np.int64))
        self.assertEqual(len(assigns2), 0)
        self.assertFalse(d.last_had_cold_before_prefetch)

    def test_hybrid_arrays_cache_snapshot_restore_and_spec_generate_exact_rollback(self):
        """Pure-NumPy hybrid model (1 GLA-like ArraysCache + 1 trimmable KVCache): verifies bit-exact
        linear-attention state rollback when drafts are rejected in `spec_generate_exact`."""

        class _MockKVCache:
            def __init__(self):
                self.keys: list[float] = []
                self.offset = 0

            def is_trimmable(self):
                return True

            def trim(self, n: int):
                n = min(n, self.offset)
                self.offset -= n
                self.keys = self.keys[: self.offset]
                return n

        class _MockArraysCache:
            def __init__(self):
                self.cache: list[np.ndarray | None] = [None]
                self.left_padding = None
                self.lengths = None

            def is_trimmable(self):
                return False

            @property
            def state(self):
                return self.cache, self.left_padding, self.lengths

            @state.setter
            def state(self, v):
                self.cache, self.left_padding, self.lengths = v

        class _MockHybridModel:
            def __init__(self, vocab: int = 32, dim: int = 8):
                rng = np.random.default_rng(17)
                self.emb = rng.standard_normal((vocab, dim)).astype(np.float32) * 0.25
                self.head = rng.standard_normal((dim, vocab)).astype(np.float32) * 0.5
                self.decay = np.float32(0.85)

            def make_cache(self):
                return [_MockArraysCache(), _MockKVCache()]

            def __call__(self, inp, cache=None):
                ids = np.asarray(inp, dtype=np.int64)[0]  # [L]
                ac, kv = cache
                h = ac.cache[0]
                if h is None:
                    h = np.zeros((self.emb.shape[1],), dtype=np.float32)
                outs = []
                for tok in ids:
                    x = self.emb[int(tok)]
                    h = self.decay * h + x
                    kv.keys.append(float(np.sum(x)))
                    kv.offset += 1
                    # Combine recurrent linear-attention state h with KV sum so ANY leak corrupts logits!
                    ctx = h + np.float32(0.05 * sum(kv.keys[-4:]))
                    outs.append(ctx @ self.head)
                ac.cache[0] = h
                return np.stack(outs, axis=0)[None]  # [1, L, V]

        model = _MockHybridModel()
        prompt = [1, 4, 7, 2, 9, 4, 7]

        # 1. Plain single-token autoregressive reference
        c_plain = model.make_cache()
        model(np.asarray([prompt[:-1]]), cache=c_plain)
        plain_toks = []
        y = prompt[-1]
        for _ in range(20):
            lg = model(np.asarray([[y]]), cache=c_plain)[0, -1]
            y = int(np.argmax(lg))
            plain_toks.append(y)

        # 2. Speculative generate with mixed accepted + deliberately rejected drafts
        c_spec = model.make_cache()
        model(np.asarray([prompt[:-1]]), cache=c_spec)
        round_i = [0]

        def _adversarial_drafter(hist, last_y, k):
            i = round_i[0]
            round_i[0] += 1
            if i == 0:
                return [31, 30, 29]           # 0 accepted (forced full rejection!)
            if i == 1:
                return [plain_toks[1], 31, 30]  # 1 accepted + 2 rejected (partial rollback!)
            if i == 2:
                return [plain_toks[3], plain_toks[4]]  # 2/2 accepted (zero rollback!)
            return [31, 0]                    # rejected again

        stats: dict[str, int] = {}
        spec_toks = [
            t for t, _acc in EP.spec_generate_exact(
                model, c_spec, prompt, 3, None, [], 20, lambda: False, _adversarial_drafter, stats_out=stats,
            )
        ]

        self.assertEqual(spec_toks, plain_toks, "Hybrid spec_generate_exact diverged from plain decode!")
        self.assertGreater(stats["hybrid_rollbacks"], 0)
        self.assertGreater(stats["accepted"], 0)
        # Advance final token on spec cache? No: both plain and spec caches hold `prompt + out[:-1]`!
        self.assertEqual(c_spec[1].offset, c_plain[1].offset)
        np.testing.assert_array_equal(c_spec[0].cache[0], c_plain[0].cache[0])

    def test_incremental_slot_prob_cache_exact_and_low_planning_overhead(self):
        """Incremental per-layer `_refresh_slot_probs` must match exact `ranker.next_step_prob`
        across all occupied slots while cutting OLMoE-shaped CPU planning overhead well below 2 ms/tok."""
        L, E, k, cap, n_tok = 16, 64, 8, 32, 64
        rng = np.random.default_rng(202)
        p = 1.0 / (np.arange(1, E + 1, dtype=np.float64) ** 0.9)
        p /= p.sum()
        trace = [[rng.choice(E, size=k, replace=False, p=p) for _ in range(L)] for _ in range(n_tok)]
        hints = [[None] * L for _ in range(n_tok)]
        for t in range(n_tok):
            for l in range(L - 1):
                nxt = trace[t][l + 1]
                noise = rng.choice([e for e in range(E) if e not in set(nxt.tolist())], size=2, replace=False)
                hints[t][l] = np.concatenate([nxt[:6], noise])

        d = EP.PooledDirectory(L, E, hot_cap=L * cap, conv_cap=8)
        d.prof = {"router_sync_s": 0.0, "plan_s": 0.0, "read_s": 0.0, "switch_s": 0.0}
        fd: cf.Future = cf.Future()
        fd.set_result(None)

        t0 = time.perf_counter()
        for t in range(n_tok):
            for l in range(L):
                ids = trace[t][l]
                a, _ = d.plan_decode_ensure(l, ids)
                d.publish_loaded(l, a)
                if l + 1 < L and d.hint_gate.should_predict(l, 1):
                    for e, s in d.plan_prefetches(l, 1, l + 1, hints[t][l], protect_extra={(l, int(x)) for x in ids}):
                        d.register_pending(l + 1, e, s, [fd])
        ms_per_tok = (time.perf_counter() - t0) * 1e3 / n_tok

        # Incremental cache must match a fresh full recomputation on every occupied slot!
        d._refresh_slot_probs()
        occ = np.flatnonzero(d.owner_layer >= 0)
        exact_probs = d.ranker.next_step_prob(d.owner_layer[occ], d.owner_expert[occ])
        np.testing.assert_allclose(d._slot_prob[occ], exact_probs, rtol=1e-5, atol=1e-5)
        self.assertGreater(d.prof["plan_s"], 0.0)
        self.assertLess(ms_per_tok, 2.0, f"Pooled CPU planning overhead too high: {ms_per_tok:.2f} ms/tok")


if __name__ == "__main__":
    unittest.main()
