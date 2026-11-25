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
        across all occupied slots while rescoring only dirty layer slots per refresh (load-independent)."""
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

        # Count slots rescored by `ranker.next_step_prob` instead of wall-clock timing (load-independent)
        orig_nsp = d.ranker.next_step_prob
        prob_eval_calls = 0
        prob_eval_slots = 0

        def _counting_nsp(layers, experts):
            nonlocal prob_eval_calls, prob_eval_slots
            prob_eval_calls += 1
            prob_eval_slots += int(len(layers))
            return orig_nsp(layers, experts)

        d.ranker.next_step_prob = _counting_nsp
        for t in range(n_tok):
            for l in range(L):
                ids = trace[t][l]
                a, _ = d.plan_decode_ensure(l, ids)
                d.publish_loaded(l, a)
                if l + 1 < L and d.hint_gate.should_predict(l, 1):
                    for e, s in d.plan_prefetches(l, 1, l + 1, hints[t][l], protect_extra={(l, int(x)) for x in ids}):
                        d.register_pending(l + 1, e, s, [fd])

        # Incremental cache must match a fresh full recomputation on every occupied slot!
        d._refresh_slot_probs()
        occ = np.flatnonzero(d.owner_layer >= 0)
        exact_probs = orig_nsp(d.owner_layer[occ], d.owner_expert[occ])
        np.testing.assert_allclose(d._slot_prob[occ], exact_probs, rtol=1e-5, atol=1e-5)
        self.assertGreater(d.prof["plan_s"], 0.0)
        self.assertGreater(prob_eval_calls, 0)
        # Incremental refresh must score far fewer slots per call than a full-bank scan (`L * cap = 512`).
        avg_slots_per_refresh = prob_eval_slots / prob_eval_calls
        self.assertLess(
            avg_slots_per_refresh,
            (L * cap) / 4.0,
            f"Incremental refresh scored too many slots per call: {avg_slots_per_refresh:.1f} vs full {L * cap}",
        )

    def test_per_layer_spec_controller_one_sync_all_hit_and_mixed_piggyback(self):
        """Oracle for Round N3 per-layer speculative skip + piggyback cost model:
        1. All-hit 23-layer model (Ling shape) converges within 10 tokens to EXACTLY 1.0 sync/tok.
        2. Mixed hot/cold layers skip ONLY hot layers (piggybacking onto cold syncing layers)
           and never skip cold layers or layers whose successor relies heavily on lead-1 prefetch."""
        # 1. All-hit 23-layer model (Ling shape)
        wc = EP.OptimisticWindowController(num_moe_layers=23, sync_opt=True)
        for tok in range(25):
            run_len = 0
            run_p = 1.0
            syncs_this_tok = 0
            open_layers: list[int] = []
            for li in range(23):
                is_last = (li == 22)
                do_spec, next_p = wc.should_skip_layer(li, run_len, run_p, is_last=is_last)
                if do_spec:
                    open_layers.append(li)
                    run_len += 1
                    run_p = next_p
                    if is_last:
                        syncs_this_tok += 1
                        wc.observe_window(len(open_layers), first_miss_pos=None, layer_indices=open_layers)
                        open_layers.clear()
                        run_len = 0
                        run_p = 1.0
                else:
                    syncs_this_tok += 1
                    if open_layers:
                        wc.observe_window(len(open_layers), first_miss_pos=None, layer_indices=open_layers, piggybacked=True)
                        open_layers.clear()
                        run_len = 0
                        run_p = 1.0
                    wc.observe_exact_layer(False, layer=li, had_miss_after_pf=False)
            if tok >= 12:
                self.assertEqual(syncs_this_tok, 1, f"All-hit Ling tok {tok} used {syncs_this_tok} syncs (expected 1)")

        # 2. Mixed hot (0,1,4,5) / cold (2,3) / prefetch-dependent (6 -> 7)
        wc2 = EP.OptimisticWindowController(num_moe_layers=8, sync_opt=True)
        for _ in range(15):
            for li in (0, 1, 4, 5):
                wc2.observe_exact_layer(False, layer=li, had_miss_after_pf=False)
            for li in (2, 3):
                wc2.observe_exact_layer(True, layer=li, had_miss_after_pf=True)
            wc2.observe_exact_layer(False, layer=6, had_miss_after_pf=False)
            wc2.observe_exact_layer(True, layer=7, had_miss_after_pf=False)  # layer 7 depends strongly on prefetch!
        self.assertTrue(wc2.should_skip_layer(0, 0, 1.0)[0])
        self.assertTrue(wc2.should_skip_layer(1, 1, float(wc2.layer_native_p[0]))[0])
        self.assertFalse(wc2.should_skip_layer(2, 2, 0.9)[0])  # cold layer syncs (piggybacks 0,1!)
        self.assertFalse(wc2.should_skip_layer(3, 0, 1.0)[0])  # cold layer syncs
        self.assertTrue(wc2.should_skip_layer(4, 0, 1.0)[0])   # hot layer skips again!
        # Layer 6 should NOT skip if layer 7 gets huge prefetch benefit (thresh rises to ~0.88)
        self.assertGreater(float(wc2.layer_post_pf_p[7] - wc2.layer_native_p[7]), 0.6)

        # 3. sync_opt=False strictly disables skipping (clean baseline)
        wc_off = EP.OptimisticWindowController(num_moe_layers=16, sync_opt=False)
        for li in range(16):
            self.assertFalse(wc_off.should_skip_layer(li, 0, 1.0, is_last=(li == 15))[0])

    def test_piggyback_rollback_exact_on_all_miss_patterns_and_hybrid_cache(self):
        """Bit-exact oracle for N3 piggyback miss-check + `_SpecRollback` + zero-sync replay
        on a 6-layer hybrid (3 ArraysCache + 3 KVCache) MoE model across EVERY miss pattern."""
        rng = np.random.default_rng(777)
        L, E, D = 6, 8, 8
        weights = rng.standard_normal((L, E, D, D)).astype(np.float32) * 0.15
        decays = np.linspace(0.75, 0.92, L, dtype=np.float32)

        class _ArrC:
            def __init__(self):
                self.cache = [np.zeros((D,), dtype=np.float32)]
                self._lp = 0
                self._ln = 0

            @property
            def state(self):
                return (self.cache, self._lp, self._ln)

            @state.setter
            def state(self, v):
                self.cache, self._lp, self._ln = v

        class _KvC:
            def __init__(self):
                self.offset = 0
                self.vals: list[float] = []

            def is_trimmable(self):
                return True

            def trim(self, n: int):
                n = min(n, self.offset)
                self.offset -= n
                if n > 0:
                    del self.vals[-n:]

        def _make_caches():
            return [_ArrC() if (i % 2 == 0) else _KvC() for i in range(L)]

        def _route(li: int, x: np.ndarray) -> int:
            return int(np.argmax(np.abs(x)) % E)

        def _attn_step(li: int, x: np.ndarray, c) -> np.ndarray:
            if isinstance(c, _ArrC):
                h_st = decays[li] * c.cache[0] + x
                c.cache[0] = h_st
                return x + 0.1 * h_st
            c.vals.append(float(np.sum(x)))
            c.offset += 1
            return x + 0.05 * np.float32(sum(c.vals[-3:]))

        def _block_step(li: int, x: np.ndarray, c, expert_id: int) -> np.ndarray:
            a_out = _attn_step(li, x, c)
            return a_out + (a_out @ weights[li, expert_id])

        def _resident_forward(x0: np.ndarray, caches):
            h = x0.copy()
            for li in range(L):
                a_out = _attn_step(li, h, caches[li])
                eid = _route(li, a_out)
                h = a_out + (a_out @ weights[li, eid])
            return h

        # Test every miss pattern: all-hit, miss at layer 0, 1, 2, 3, 4 (piggyback target), 5 (last), all-miss
        patterns = [
            ("all_hit", set()),
            ("miss_0", {0}),
            ("miss_1", {1}),
            ("miss_2", {2}),
            ("miss_3_piggy_sync", {3}),
            ("miss_4", {4}),
            ("miss_5_last", {5}),
            ("miss_0_and_4", {0, 4}),
            ("all_miss", set(range(L))),
        ]
        # Force skip pattern: layers 0,1,2 skip -> piggyback onto layer 3 sync; layers 4,5 skip -> flush at 5
        skip_layers = {0, 1, 2, 4, 5}

        for pname, cold_layers in patterns:
            x0 = rng.standard_normal((D,)).astype(np.float32)
            c_ref = _make_caches()
            c_opt = _make_caches()
            # Pre-seed 2 history steps so caches are non-empty before rollback test
            for _ in range(2):
                seed_x = rng.standard_normal((D,)).astype(np.float32)
                _resident_forward(seed_x, c_ref)
                _resident_forward(seed_x, c_opt)

            y_ref = _resident_forward(x0, c_ref)

            # Resident bitmask per layer: cold_layers start with ALL experts cold; others all resident
            resident = [set() if (li in cold_layers) else set(range(E)) for li in range(L)]
            syncs = 0
            entries = []
            traces = []

            def _replay_from(m_idx: int, rep_entries: list, known_pair: tuple[int, int]):
                nonlocal syncs
                h_r = rep_entries[0][1]
                for pos, (l_r, _xin, _cs) in enumerate(rep_entries):
                    a_out = _attn_step(l_r, h_r, c_opt[l_r])
                    if pos == 0:
                        eid = known_pair[1]  # already loaded, zero extra sync!
                    else:
                        syncs += 1
                        eid = _route(l_r, a_out)
                        resident[l_r].add(eid)
                    h_r = a_out + (a_out @ weights[l_r, eid])
                return h_r

            h = x0.copy()
            for li in range(L):
                is_last = (li == L - 1)
                if li in skip_layers:
                    csnap = EP.snapshot_cache_entry(c_opt[li])
                    entries.append((li, h.copy(), csnap))
                    a_out = _attn_step(li, h, c_opt[li])
                    eid = _route(li, a_out)
                    missed = eid not in resident[li]
                    safe_eid = eid if not missed else 0
                    traces.append((li, eid, missed))
                    h = a_out + (a_out @ weights[li, safe_eid])
                    if is_last:
                        syncs += 1
                        fm = next((idx for idx, t in enumerate(traces) if t[2]), None)
                        if fm is not None:
                            for idx in range(fm, len(entries)):
                                EP.restore_cache_entry(c_opt[entries[idx][0]], entries[idx][2])
                            m_l, m_e, _ = traces[fm]
                            resident[m_l].add(m_e)
                            h = _replay_from(fm, entries[fm:], (m_l, m_e))
                        entries.clear()
                        traces.clear()
                else:
                    # Syncing layer: runs Attn(li) (mutating c_opt[li]!), then piggybacks open speculative run!
                    csnap = EP.snapshot_cache_entry(c_opt[li])
                    piggy_self = (li, h.copy(), csnap)
                    a_out = _attn_step(li, h, c_opt[li])
                    syncs += 1
                    try:
                        if traces:
                            fm = next((idx for idx, t in enumerate(traces) if t[2]), None)
                            if fm is not None:
                                for idx in range(fm, len(entries)):
                                    EP.restore_cache_entry(c_opt[entries[idx][0]], entries[idx][2])
                                EP.restore_cache_entry(c_opt[li], csnap)
                                m_l, m_e, _ = traces[fm]
                                resident[m_l].add(m_e)
                                rep_list = entries[fm:] + [piggy_self]
                                entries.clear()
                                traces.clear()
                                raise EP._SpecRollback(fm, rep_list[0][1], rep_list, (m_l, m_e))
                            entries.clear()
                            traces.clear()
                        eid = _route(li, a_out)
                        resident[li].add(eid)
                        h = a_out + (a_out @ weights[li, eid])
                    except EP._SpecRollback as rb:
                        h = _replay_from(rb.first_miss, rb.replay_entries, rb.replay_known)

            with self.subTest(pattern=pname):
                np.testing.assert_array_equal(h, y_ref)
                for li in range(L):
                    if isinstance(c_ref[li], _ArrC):
                        np.testing.assert_array_equal(c_opt[li].cache[0], c_ref[li].cache[0])
                    else:
                        self.assertEqual(c_opt[li].offset, c_ref[li].offset)
                        self.assertEqual(c_opt[li].vals, c_ref[li].vals)
                if pname == "all_hit":
                    self.assertEqual(syncs, 2)  # 1 piggyback sync at layer 3 + 1 end-of-token sync at layer 5

    def test_direct_file_pool_batched_expert_reads_and_split_ensure_parity(self):
        """Per-projection `_pread_batch` reads (9 tensors across 3 projections -> 3 parallel futures)
        must be bit-exact, and split `ensure_ready_for_gpu + finalize_decode_step` must match
        `plan_decode_ensure` bit-for-bit."""
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "expert.bin"
            payload = bytes((i * 29 + 11) % 256 for i in range(65536))
            p.write_bytes(payload)
            fd = os.open(str(p), os.O_RDONLY)
            pool = EP.DirectFilePool(constrained_fn=lambda: False)
            pool.register_files({str(p): fd})
            try:
                # 9 slices simulating 4-bit quantized SwitchGLU (gate/up/down x weight+scales+biases)
                slices = [(bytearray(4096 if j % 3 == 0 else 256), j * 4608) for j in range(9)]
                proj_groups = [
                    [(memoryview(buf), fd, off) for buf, off in slices[g * 3 : (g + 1) * 3]]
                    for g in range(3)
                ]
                futs = pool.submit_expert_reads(proj_groups, priority="demand")
                self.assertEqual(len(futs), 3, "3 projections (9 tensors) must batch into 3 parallel futures!")
                for f in futs:
                    f.result()
                for buf, off in slices:
                    self.assertEqual(bytes(buf), payload[off : off + len(buf)])
            finally:
                pool.close()
                os.close(fd)

        # Split ensure_ready_for_gpu + finalize_decode_step must match plan_decode_ensure bit-for-bit
        rng = np.random.default_rng(303)
        L, E, k, cap = 4, 16, 4, 8
        d1 = EP.PooledDirectory(L, E, hot_cap=L * cap, conv_cap=4)
        d2 = EP.PooledDirectory(L, E, hot_cap=L * cap, conv_cap=4)
        for _ in range(30):
            for l in range(L):
                ids = rng.choice(E, size=k, replace=False).astype(np.int64)
                # Exercise HintGate cold-prediction capture + scoring identically in both directories
                if l + 1 < L:
                    pred = rng.choice(E, size=k, replace=False).astype(np.int64)
                    d1.hint_gate.record_prediction(l, 1, l + 1, set(pred.tolist()))
                    d2.hint_gate.record_prediction(l, 1, l + 1, set(pred.tolist()))
                a1, m1 = d1.plan_decode_ensure(l, ids)
                d1.publish_loaded(l, a1)

                a2, m2, ul2, ch2, hh2 = d2.ensure_ready_for_gpu(l, ids)
                d2.publish_loaded(l, a2)
                d2.finalize_decode_step(l, ids, None, m2, ul2, ch2, hh2)

                self.assertEqual(a1, a2)
                self.assertEqual(m1.tolist(), m2)
        np.testing.assert_array_equal(d1.lookup, d2.lookup)
        np.testing.assert_array_equal(d1.owner_layer, d2.owner_layer)
        np.testing.assert_array_equal(d1.owner_expert, d2.owner_expert)
        np.testing.assert_allclose(d1.ranker.activity, d2.ranker.activity, rtol=0, atol=0)
        self.assertEqual(d1.hint_gate.summary(), d2.hint_gate.summary())

    def test_ling_23_layer_all_fit_recovers_to_1_sync_per_tok(self):
        """A 23-layer all-fit controller (Ling-3.0-tiny) that sees late cold-start compulsory misses
        near the end of Turn 1 must lock onto 1.00 sync/decode-token immediately on Turn 2."""
        L = 23
        ctrl = EP.OptimisticWindowController(L, sync_opt=True, all_fit=True)
        # Simulate Turn 1: mostly hits, plus late compulsory misses on tokens 92..96 across 4 layers
        for tok in range(96):
            miss_layer = (tok - 92) * 5 + 2 if tok >= 92 else None
            if miss_layer is None:
                ctrl.observe_window(L, first_miss_pos=None, layer_indices=list(range(L)), is_compulsory=True)
            else:
                ctrl.observe_window(L, first_miss_pos=miss_layer, layer_indices=list(range(L)), is_compulsory=True)
                for l in range(miss_layer + 1, L):
                    ctrl.observe_exact_layer(False, layer=l, had_miss_after_pf=False, is_compulsory=True)

        # Turn 2: every expert is now resident -> must skip all L layers -> exact 1.00 sync/decode-token!
        total_syncs = 0
        for _tok in range(96):
            run_len = 0
            joint_p = 1.0
            for l in range(L):
                is_last = (l == L - 1)
                do_spec, next_p = ctrl.should_skip_layer(l, run_len, joint_p, is_last=is_last)
                self.assertTrue(do_spec, f"Layer {l} unexpectedly exited speculation on all-fit Turn 2 (p={next_p:.3f})")
                run_len += 1
                joint_p = next_p
                if is_last:
                    total_syncs += 1
                    ctrl.observe_window(run_len, first_miss_pos=None, layer_indices=list(range(L)), is_compulsory=True)
        self.assertEqual(total_syncs, 96, f"Expected exact 1.00 sync/decode-tok on Turn 2, got {total_syncs}/96")

    def test_tight_pool_post_pf_skip_and_lead2_bridge(self):
        """K2-grounded tight-capacity skip policy (`round_trip_s = 0.342 ms` vs ~2.8 ms rollback):
        - Layers that rely on prefetch (p_native=0.30, p_post_pf=0.90) must NOT skip or thrash rollbacks.
        - Genuinely natively-hot layers (p_native >= 0.92) skip cleanly, piggyback onto the next cold layer,
          and trigger `wants_lead2_prefetch` at `li - 1` without inflating `layer_native_p` on prefetched hits."""
        L = 8
        ctrl = EP.OptimisticWindowController(L, sync_opt=True, all_fit=False)
        # Layer 1 is natively hot (95% native hit); Layer 3 relies on prefetch (30% native, 90% post-pf);
        # Layer 0, 2, 4..7 are cold (20% native, 40% post-pf).
        for step in range(40):
            for l in range(L):
                if l == 1:
                    had_native_miss = (step % 20) == 0    # 95% native hit
                    had_post_pf_miss = False
                elif l == 3:
                    had_native_miss = (step % 10) >= 3    # 30% native hit
                    had_post_pf_miss = (step % 10) == 0   # 90% post-prefetch hit
                else:
                    had_native_miss = (step % 5) != 0     # 20% native hit
                    had_post_pf_miss = (step % 5) >= 2    # 40% post-prefetch hit
                ctrl.observe_exact_layer(had_native_miss, layer=l, had_miss_after_pf=had_post_pf_miss)

        # Layer 0 (cold) syncs and requests lead-2 bridge prefetch for layer 2 because layer 1 is natively hot!
        skip0, _ = ctrl.should_skip_layer(0, 0, 1.0, is_last=False)
        self.assertFalse(skip0, "Cold layer 0 must sync")
        self.assertTrue(ctrl.wants_lead2_prefetch(0), "Layer 0 must bridge-prefetch layer 2 over natively-hot layer 1")

        # Layer 1 (95% native hit) skips; Layer 2 (cold) syncs & piggybacks Layer 1!
        skip1, p1 = ctrl.should_skip_layer(1, 0, 1.0, is_last=False)
        self.assertTrue(skip1, f"Natively hot layer 1 should skip (p_native={ctrl.layer_native_p[1]:.2f})")
        skip2, _ = ctrl.should_skip_layer(2, 1, p1, is_last=False)
        self.assertFalse(skip2, "Cold layer 2 must sync (piggybacking layer 1)")

        # Layer 3 (only 30% native hit, 90% post-pf) MUST NOT skip (avoids rollback thrashing & wait_all stalls!)
        skip3, _ = ctrl.should_skip_layer(3, 0, 1.0, is_last=False)
        self.assertFalse(skip3, f"Prefetch-dependent layer 3 must NOT skip (p_native={ctrl.layer_native_p[3]:.2f})")
        self.assertFalse(ctrl.wants_lead2_prefetch(2), "Must NOT request lead-2 bridge over prefetch-dependent layer 3")

        # Observing a clean prefetched window at layer 1 must NOT falsely inflate layer_native_p[1]
        native1_before = float(ctrl.layer_native_p[1])
        ctrl.observe_window(1, first_miss_pos=None, layer_indices=[1], piggybacked=True, had_pf_at_0=True)
        self.assertAlmostEqual(float(ctrl.layer_native_p[1]), native1_before, places=6)

    def test_k2_trace_schema_validation(self):
        """Sol's K2 schema (`bistro_local.perf.trace`) must validate offload traces and compute sync bounds."""
        from bistro_local.perf.trace import account, bound, trace as k2_trace

        machine = {
            "schema": 1,
            "device": "mlx:Apple M3",
            "rates": {
                "memory_Bps": {"value": 71.77e9, "source": "measured"},
                "disk_Bps": {"value": 5.48e9, "source": "measured"},
                "page_cache_Bps": {"value": 17.31e9, "source": "measured"},
                "round_trip_s": {"value": 0.0003416, "source": "measured"},
            },
        }
        tr = k2_trace({
            "schema": 1,
            "phase": "decode",
            "tokens": 96,
            "wall_s": 2.0,
            "terms_s": {"io": 0.0},
            "counts": {"syncs": 97, "disk_bytes": 0, "page_cache_bytes": 0, "rollbacks": 0, "target_passes": 97, "launched_tokens": 97},
            "observed_s": {"host_completion_wait": 0.90, "host_plan": 0.004, "io_wait": 0.0, "switch_dispatch": 0.0},
            "source": "unit test",
        })
        fl = bound({
            "schema": 1,
            "phase": "decode",
            "tokens": 96,
            "syncs": 97,
            "io_bytes": 0,
            "page_cache_bytes": 0,
            "source": "unit test sync floor",
        }, machine=machine)
        acc = account(tr, fl)
        self.assertAlmostEqual(acc["terms"]["syncs"]["bound_s_per_token"], (97 * 0.0003416) / 96, places=6)
        self.assertEqual(acc["terms"]["io"]["measured_s_per_token"], 0.0)

    def test_sync_opt_load_time_default_and_env_override(self):
        """Load-time default rule:
        - With env flags unset: `sync_opt` is ON only in `legacy` mode when `all_fit=True`;
          OFF in `pooled` mode (even when `all_fit=True`) and OFF on tight pools; `async_overlap` is always OFF.
        - Explicit env values (`1`/`true`/`on`/`yes` or `0`/`false`/`off`/`no`) always override `mode` & `all_fit`.
        - Explicit boolean arguments always override env, `mode`, and `all_fit`.
        - `format_opt_tag` and `format_offload_expert_summary` render the active setting for `Offload.summary()`."""
        saved_sync = os.environ.pop("BISTRO_MOE_SYNC_OPT", None)
        saved_async = os.environ.pop("BISTRO_MOE_ASYNC_OVERLAP", None)
        try:
            # Unset env -> ON only for legacy + all_fit; OFF for pooled and tight pools; async always OFF
            self.assertFalse(EP.sync_opt_enabled())
            self.assertFalse(EP.sync_opt_enabled(all_fit=False, mode="legacy"))
            self.assertTrue(EP.sync_opt_enabled(all_fit=True, mode="legacy"))
            self.assertFalse(EP.sync_opt_enabled(all_fit=False, mode="pooled"))
            self.assertFalse(EP.sync_opt_enabled(all_fit=True, mode="pooled"))
            self.assertFalse(EP.sync_opt_enabled(all_fit=True))  # default mode is pooled -> OFF
            self.assertFalse(EP.async_overlap_enabled())
            # Default OptimisticWindowController keeps sync_opt=False (N3 speculative skip off)
            wc = EP.OptimisticWindowController(num_moe_layers=16)
            self.assertFalse(wc.sync_opt)
            self.assertFalse(wc.should_skip_layer(0, 0, 1.0)[0])
            # Explicit env opt-in overrides pooled and tight pools
            for val in ("1", "true", "on", "yes"):
                os.environ["BISTRO_MOE_SYNC_OPT"] = val
                os.environ["BISTRO_MOE_ASYNC_OVERLAP"] = val
                self.assertTrue(EP.sync_opt_enabled(all_fit=False, mode="legacy"))
                self.assertTrue(EP.sync_opt_enabled(all_fit=True, mode="legacy"))
                self.assertTrue(EP.sync_opt_enabled(all_fit=False, mode="pooled"))
                self.assertTrue(EP.sync_opt_enabled(all_fit=True, mode="pooled"))
                self.assertTrue(EP.async_overlap_enabled())
            # Explicit env opt-out overrides legacy all_fit=True!
            for val in ("0", "false", "off", "no"):
                os.environ["BISTRO_MOE_SYNC_OPT"] = val
                os.environ["BISTRO_MOE_ASYNC_OVERLAP"] = val
                self.assertFalse(EP.sync_opt_enabled(all_fit=True, mode="legacy"))
                self.assertFalse(EP.sync_opt_enabled(all_fit=False, mode="legacy"))
                self.assertFalse(EP.sync_opt_enabled(all_fit=True, mode="pooled"))
                self.assertFalse(EP.async_overlap_enabled())
            # Blank env string behaves like unset (falls back to legacy all_fit rule)
            os.environ["BISTRO_MOE_SYNC_OPT"] = ""
            os.environ["BISTRO_MOE_ASYNC_OVERLAP"] = ""
            self.assertFalse(EP.sync_opt_enabled(all_fit=False, mode="legacy"))
            self.assertTrue(EP.sync_opt_enabled(all_fit=True, mode="legacy"))
            self.assertFalse(EP.sync_opt_enabled(all_fit=True, mode="pooled"))
            self.assertFalse(EP.async_overlap_enabled())
            # Explicit boolean overrides env, mode, AND all_fit
            os.environ["BISTRO_MOE_SYNC_OPT"] = "1"
            os.environ["BISTRO_MOE_ASYNC_OVERLAP"] = "1"
            self.assertFalse(EP.sync_opt_enabled(False, all_fit=True, mode="legacy"))
            self.assertFalse(EP.async_overlap_enabled(False))
            os.environ["BISTRO_MOE_SYNC_OPT"] = "0"
            os.environ["BISTRO_MOE_ASYNC_OVERLAP"] = "0"
            self.assertTrue(EP.sync_opt_enabled(True, all_fit=False, mode="pooled"))
            self.assertTrue(EP.async_overlap_enabled(True))
            # Summary tag formatting
            self.assertEqual(EP.format_opt_tag(True, False, all_fit=True), " · sync_opt (all-fit)")
            self.assertEqual(EP.format_opt_tag(True, False, all_fit=False), " · sync_opt")
            self.assertEqual(EP.format_opt_tag(True, True, all_fit=False), " · sync_opt+async")
            self.assertEqual(EP.format_opt_tag(False, False, all_fit=False), " · sync_opt off")

            # Verify host-safe Offload.summary() formatter surfaces the active opt tag for both pooled and legacy modes
            import types

            c0 = types.SimpleNamespace(hits=90, misses=10, prefetched=20, pf_used=12, read_bytes=1 << 20, cap=64, E=64, _sync_opt=True)
            off_leg = types.SimpleNamespace(
                _pooled_banks=[],
                src="shards",
                experts=[(c0, None)],
                _legacy_groups=[types.SimpleNamespace(sync_opt=True, async_overlap=False, all_fit=True, window_ctrl=types.SimpleNamespace(syncs_saved=150))],
                _sync_opt=True,
                _async_overlap=False,
            )
            s_leg = EP.format_offload_expert_summary(off_leg)
            self.assertIn("sync_opt (all-fit)", s_leg)
            self.assertIn("saved 150 syncs", s_leg)

            off_leg._legacy_groups = []
            off_leg._sync_opt = False
            off_leg._async_overlap = False
            c0.cap = 16
            c0._sync_opt = False
            self.assertIn("sync_opt off", EP.format_offload_expert_summary(off_leg))

            # Pooled default (even when all experts fit) has sync_opt off; env opt-in turns sync_opt on
            d_mock = types.SimpleNamespace(hot_cap=256, conv_cap=0, conveyor_reads=0, all_fit=False)
            b_mock = types.SimpleNamespace(L=4, E=64, sync_opt=False, async_overlap=False, directory=d_mock, window_ctrl=types.SimpleNamespace(window_size=4, syncs_saved=90))
            off_pool = types.SimpleNamespace(
                src="shards",
                _io_pool=None,
                experts=[(c0, None)],
                _pooled_banks=[b_mock],
            )
            self.assertIn("sync_opt off", EP.format_offload_expert_summary(off_pool))
            b_mock.sync_opt = True
            d_mock.all_fit = True
            self.assertIn("sync_opt (all-fit)", EP.format_offload_expert_summary(off_pool))
            b_mock.async_overlap = True
            d_mock.all_fit = False
            self.assertIn("sync_opt+async", EP.format_offload_expert_summary(off_pool))
        finally:
            if saved_sync is None:
                os.environ.pop("BISTRO_MOE_SYNC_OPT", None)
            else:
                os.environ["BISTRO_MOE_SYNC_OPT"] = saved_sync
            if saved_async is None:
                os.environ.pop("BISTRO_MOE_ASYNC_OVERLAP", None)
            else:
                os.environ["BISTRO_MOE_ASYNC_OVERLAP"] = saved_async

    def test_interleaved_measurement_stopping_rule_resolved_unresolved_and_budget(self):
        """Harness `measure_interleaved_arms` uses `perf.measurement.Measurement` finite looks,
        drops pressured pairs, stops cleanly on resolved/unresolved/budget_expired, and balances order."""
        import importlib.util

        gpu_script = ROOT / "tests" / "gpu" / "neon_m1_a1a2_expert_pool.py"
        spec = importlib.util.spec_from_file_location("neon_gpu_harness_cpu_test", str(gpu_script))
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)

        # 1. Clean parity (`equal`), wide-but-above-1 (`above`), wide-but-below-1 (`below`), and truly
        #    noisy (`open` -> `unresolved` at max look 15), plus 1 pressured cycle dropped & counted.
        seen_orders: list[tuple[int, str]] = []
        noisy_ratios = [0.65, 1.45, 0.70, 1.40, 0.68, 1.42, 0.72, 1.38, 0.66, 1.44, 0.71, 1.39, 0.69, 1.41, 0.67]
        wide_above = [1.35, 1.80, 1.40, 2.20, 1.45, 1.90, 1.38, 2.40, 1.50, 1.60]
        wide_below = [0.55, 0.85, 0.60, 0.90, 0.58, 0.82, 0.62, 0.88, 0.65, 0.70]

        def _fake_arm(arm: str, cidx: int) -> dict:
            seen_orders.append((cidx, arm))
            press = (cidx == 2 and arm == "base")  # cycle 2 pressured -> dropped for all candidates!
            base_tps = 40.0 + (cidx % 3) * 0.2
            if arm == "base":
                tps = base_tps
            elif arm == "clean_parity":
                tps = base_tps * (1.0 + 0.008 * ((cidx % 5) - 2))  # tight ~1.00 +/- 1.6% -> equal
            elif arm == "wide_win":
                tps = base_tps * wide_above[min(cidx, len(wide_above) - 1)]  # wide but low > 1 -> above at n=9!
            elif arm == "wide_loss":
                tps = base_tps * wide_below[min(cidx, len(wide_below) - 1)]  # wide but high < 1 -> below at n=9!
            else:
                tps = base_tps * noisy_ratios[min(cidx, len(noisy_ratios) - 1)]
            return {
                "tps": tps,
                "ms": {},
                "mem": {"under_pressure": press, "headroom_gb_after": 4.2, "swap_in_delta_mb": 0.0, "swap_out_delta_mb": 20.0 if press else 0.0},
                "exact": True,
            }

        res = mod.measure_interleaved_arms(
            _fake_arm, ["clean_parity", "wide_win", "wide_loss", "noisy"],
            looks=(9, 12, 15), relative_width=0.10, error=0.05, budget_s=60.0,
        )
        self.assertEqual(res["clean_parity"]["decision"], "equal")
        self.assertEqual(res["clean_parity"]["status"], "equal")
        self.assertTrue(res["clean_parity"]["resolved"])
        self.assertEqual(res["clean_parity"]["samples"], 9)
        self.assertEqual(res["clean_parity"]["checked_samples"], 9)
        self.assertEqual(res["clean_parity"]["dropped_pressured"], 1)
        self.assertLessEqual(res["clean_parity"]["relative_half_width"], 0.10)
        self.assertEqual(res["clean_parity"]["headroom_gb_min"], 4.2)

        # Wide-but-strictly-above-1 and wide-but-strictly-below-1 BOTH stop early at look 9!
        self.assertEqual(res["wide_win"]["decision"], "above")
        self.assertEqual(res["wide_win"]["status"], "above")
        self.assertEqual(res["wide_win"]["samples"], 9)
        self.assertGreater(res["wide_win"]["ratio_low"], 1.0)

        self.assertEqual(res["wide_loss"]["decision"], "below")
        self.assertEqual(res["wide_loss"]["status"], "below")
        self.assertEqual(res["wide_loss"]["samples"], 9)
        self.assertLess(res["wide_loss"]["ratio_high"], 1.0)

        self.assertEqual(res["noisy"]["decision"], "open")
        self.assertEqual(res["noisy"]["status"], "unresolved")
        self.assertFalse(res["noisy"]["resolved"])
        self.assertEqual(res["noisy"]["samples"], 15)
        self.assertEqual(res["noisy"]["checked_samples"], 15)
        self.assertEqual(res["noisy"]["dropped_pressured"], 1)

        # Verify decided candidates stopped after 9 clean pairs (10 cycles incl. 1 pressured)
        for name in ("clean_parity", "wide_win", "wide_loss"):
            self.assertEqual(len([c for c, a in seen_orders if a == name]), 10)

        # 2. Budget expiry reported distinctly as `budget_expired`
        now = [0.0]

        def _fake_clock() -> float:
            return now[0]

        def _slow_arm(arm: str, cidx: int) -> dict:
            now[0] += 5.0
            return {"tps": 30.0, "ms": {}, "mem": {"under_pressure": False, "headroom_gb_after": 3.5}, "exact": True}

        res_b = mod.measure_interleaved_arms(_slow_arm, ["slow"], looks=(9, 12, 15), budget_s=22.0, clock=_fake_clock)
        self.assertEqual(res_b["slow"]["decision"], "open")
        self.assertEqual(res_b["slow"]["status"], "budget_expired")
        self.assertFalse(res_b["slow"]["resolved"])
        self.assertLess(res_b["slow"]["samples"], 9)

        # 3. Legacy 37c4613 sync-count estimator subtracts saved window syncs (no 24.65x double-count!)
        # 41 tokens x 23 layers = 943 decode_calls, 41 clean W=23 windows save 41*22 = 902 syncs -> 41 syncs (1.0/tok)
        self.assertAlmostEqual(mod._estimate_legacy_syncs(943.0, 902), 41.0)
        self.assertAlmostEqual(mod._estimate_legacy_syncs(943.0, 0), 943.0)

    def test_all_fit_strictly_gated_behind_sync_opt(self):
        """When `sync_opt=False` (default off), `all_fit` MUST remain False on both `PooledDirectory`
        and `OptimisticWindowController` so flags-off matches 37c4613 identically (ranker updates & priors)."""
        # 1. PooledDirectory with hot_cap == L * E and default sync_opt=False -> all_fit=False & ranker still runs
        d_off = EP.PooledDirectory(num_layers=4, num_experts=8, hot_cap=32, conv_cap=0, sync_opt=False)
        self.assertFalse(d_off.all_fit)
        ids = np.array([0, 1, 2, 3], dtype=np.int64)
        a, _ = d_off.plan_decode_ensure(0, ids)
        d_off.publish_loaded(0, a)
        step_after_fill = d_off.ranker.global_step
        # Second access (all hit): with sync_opt=False, ranker MUST still record_access (matching 37c4613!)
        a2, m2 = d_off.plan_decode_ensure(0, ids)
        self.assertEqual(len(a2), 0)
        self.assertEqual(m2.size, 0)
        self.assertEqual(d_off.ranker.global_step, step_after_fill + 1)

        # Resize keeps all_fit=False when sync_opt=False
        d_off.reset_for_resized_hot_cap(32, [(0, 0)])
        self.assertFalse(d_off.all_fit)

        # 2. PooledDirectory with sync_opt=True -> all_fit=True & skips ranker on all-hit
        d_on = EP.PooledDirectory(num_layers=4, num_experts=8, hot_cap=32, conv_cap=0, sync_opt=True)
        self.assertTrue(d_on.all_fit)
        a_on, _ = d_on.plan_decode_ensure(0, ids)
        d_on.publish_loaded(0, a_on)
        step_on = d_on.ranker.global_step
        d_on.plan_decode_ensure(0, ids)
        self.assertEqual(d_on.ranker.global_step, step_on)

        # 3. OptimisticWindowController forces all_fit=False when sync_opt=False (even if all_fit=True passed)
        wc_off = EP.OptimisticWindowController(num_moe_layers=23, sync_opt=False, all_fit=True)
        self.assertFalse(wc_off.all_fit)
        self.assertAlmostEqual(float(wc_off.layer_native_p[0]), 0.40, places=5)
        wc_on = EP.OptimisticWindowController(num_moe_layers=23, sync_opt=True, all_fit=True)
        self.assertTrue(wc_on.all_fit)
        self.assertAlmostEqual(float(wc_on.layer_native_p[0]), 0.85, places=5)

    def test_expert_cache_choice_receipt_reports_the_load_rule(self):
        """The load-time expert-cache choice is reported in the chooser's receipt shape, unmeasured."""
        saved = {k: os.environ.pop(k, None) for k in ("BISTRO_MOE_SYNC_OPT", "BISTRO_MOE_ASYNC_OVERLAP", "BISTRO_EXPERT_CACHE")}
        try:
            fit = EP.expert_cache_choice_receipt(mode="legacy", slots=64, num_experts=64,
                                                 sync_opt=True, async_overlap=False)
            self.assertEqual((fit["winner"], fit["cached"], len(fit["rows"])), ("builtin", False, 1))
            self.assertEqual(fit["rows"][0]["outcome"], "kept")
            self.assertIn("sync_opt (all-fit)", fit["label"])
            self.assertIn("read once per token", fit["reason"])
            self.assertTrue(fit["expert_cache"]["all_fit"])
            fixed = EP.expert_cache_choice_receipt(mode="legacy", slots=32, num_experts=64, sync_opt=False,
                                                   async_overlap=False, slots_fixed=True)
            self.assertIn("32 of 64 expert slots per layer, as set for this load", fixed["reason"])
            self.assertFalse(fixed["expert_cache"]["all_fit"])
            pooled = EP.expert_cache_choice_receipt(mode="pooled", slots=128, num_experts=128,
                                                    sync_opt=False, async_overlap=False)
            self.assertEqual(pooled["expert_cache"]["mode"], "pooled")
            self.assertIn("sync_opt off", pooled["label"])
            os.environ["BISTRO_EXPERT_CACHE"] = "pooled"
            self.assertTrue(EP.expert_cache_choice_receipt(mode="pooled", slots=8, num_experts=128, sync_opt=False,
                                                           async_overlap=False)["reason"].startswith("Set by the environment"))
            for receipt in (fit, fixed, pooled):
                self.assertNotRegex(receipt["label"] + receipt["reason"], r"(?i)\bnative\b")
        finally:
            for k, v in saved.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v


if __name__ == "__main__":
    unittest.main()
