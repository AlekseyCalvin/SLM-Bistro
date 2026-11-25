"""CPU unit tests for C1: perturbation yardstick, atomic evidence cache + reselect, child probes, VFT tuner, and attention.tune_v2."""
from __future__ import annotations

import math
import os
import signal
import sys
import tempfile
import time
import unittest
from pathlib import Path

import numpy as np
import torch
from transformers import LlamaConfig, LlamaForCausalLM

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bistro_local import attention, tuner


class TestC1PerturbationYardstick(unittest.TestCase):
    def test_alignment_uses_worst_token_row_and_requires_finite_logits(self):
        reference = np.zeros((2, 8, 2), dtype=np.float32)
        candidate = reference.copy()
        candidate[0, 0, 1] = 3.
        reading = tuner.alignment_receipt(tuner.compare_alignment(reference, candidate))
        self.assertLess(reading["kl_mean"], tuner.ALIGNMENT.max_kl_mean)
        self.assertGreater(reading["kl_row"], tuner.ALIGNMENT.max_kl_row)
        self.assertIn("kl_row", reading["reason"])
        self.assertFalse(reading["aligned"])
        shifted = tuner.alignment_receipt(tuner.compare_alignment(reference, candidate * 0 + 8.))
        self.assertTrue(shifted["aligned"])
        self.assertGreater(shifted["ratio"], 8.)
        reference[0, 0, 0] = np.nan
        self.assertFalse(tuner.alignment_receipt(tuner.compare_alignment(reference, reference))["aligned"])

    def test_ulp_width_exact_boundaries(self):
        # float16: 1.0 -> 2^-10, 0.0 -> 2^-24 (subnormal), min normal 2^-14 -> 2^-24
        vals = np.array([0.0, 2.0**-14, 1.0, 2.0, -4.0], dtype=np.float64)
        w16 = tuner.ulp_width(vals, "float16")
        np.testing.assert_allclose(w16, [2.0**-24, 2.0**-24, 2.0**-10, 2.0**-9, 2.0**-8], rtol=0, atol=0)

        # bfloat16: 1.0 -> 2^-7, 0.0 -> 2^-133
        wbf = tuner.ulp_width(np.array([0.0, 1.0, 2.0]), "bfloat16")
        np.testing.assert_allclose(wbf, [2.0**-133, 2.0**-7, 2.0**-6], rtol=0, atol=0)

        # float32: 1.0 -> 2^-23, 0.0 -> 2^-149
        w32 = tuner.ulp_width(np.array([0.0, 1.0]), "float32")
        np.testing.assert_allclose(w32, [2.0**-149, 2.0**-23], rtol=0, atol=0)

    def test_step_power_and_ratio_scaling(self):
        # Uniform +/- 0.5 ULP error has power w^2 / 4, while step_power = w^2 / 12 -> ratio = sqrt(3) ~= 1.732
        ref = np.ones(1024, dtype=np.float32)
        w = tuner.ulp_width(ref, "float16")  # 2^-10
        cand_half_ulp = (ref + 0.5 * w).astype(np.float32)
        obs = tuner.compare_outputs(ref, cand_half_ulp, governing_dtype="float16")
        self.assertTrue(obs.layout_match)
        self.assertTrue(obs.nonfinite_exact)
        self.assertFalse(obs.bit_exact)
        self.assertAlmostEqual(obs.ratio, math.sqrt(3.0), places=5)

        # Exact match gives ratio 0 and passes BIT_EXACT
        obs_exact = tuner.compare_outputs(ref, ref.copy(), governing_dtype="float16")
        self.assertEqual(obs_exact.ratio, 0.0)
        self.assertTrue(obs_exact.bit_exact)
        self.assertTrue(tuner.admit(obs_exact, tuner.BIT_EXACT)[0])
        self.assertFalse(tuner.admit(obs, tuner.BIT_EXACT)[0])
        self.assertTrue(tuner.admit(obs, tuner.TIGHT)[0])  # sqrt(3) < 2

        # Perturbation helper reproduces expected variance ~ step_power
        p = tuner.perturb_input_step(np.ones(200_000, dtype=np.float64), "float16", seed=7)
        emp_err = float(np.sum((p - 1.0) ** 2))
        ana_sp = tuner.step_power(np.ones(200_000, dtype=np.float64), "float16")
        self.assertAlmostEqual(math.sqrt(emp_err / ana_sp), 1.0, delta=0.05)

    def test_hard_gates_shape_dtype_discrete_and_nonfinite(self):
        a = np.array([1.0, np.nan, np.inf, -np.inf], dtype=np.float32)
        b = np.array([1.0, np.nan, np.inf, -np.inf], dtype=np.float32)
        obs = tuner.compare_outputs(a, b, governing_dtype="float32")
        self.assertTrue(tuner.admit(obs, tuner.STANDARD)[0])

        # Flipped +inf to -inf fails hard gate
        c = np.array([1.0, np.nan, -np.inf, -np.inf], dtype=np.float32)
        obs_bad = tuner.compare_outputs(a, c, governing_dtype="float32")
        self.assertFalse(obs_bad.nonfinite_exact)
        self.assertFalse(tuner.admit(obs_bad, tuner.STANDARD)[0])

        # Integer output mismatch fails hard gate
        obs_int = tuner.compare_outputs(
            (np.ones(4, dtype=np.float32), np.array([1, 2, 3], dtype=np.int32)),
            (np.ones(4, dtype=np.float32), np.array([1, 2, 4], dtype=np.int32)),
            governing_dtype="float16",
        )
        self.assertFalse(obs_int.discrete_exact)
        self.assertFalse(tuner.admit(obs_int, tuner.STANDARD)[0])

        # bfloat16 torch tensor bit-exactness
        t1 = torch.tensor([1.0, -2.5, 0.25], dtype=torch.bfloat16)
        t2 = t1.clone()
        obs_bf = tuner.compare_outputs(t1, t2, governing_dtype=torch.bfloat16)
        self.assertTrue(obs_bf.bit_exact)
        self.assertEqual(obs_bf.governing_dtype, "bfloat16")


class TestC1CacheAndReselect(unittest.TestCase):
    def test_atomic_evidence_first_reselect_and_orphan_reap(self):
        with tempfile.TemporaryDirectory() as td:
            kc = tuner.KernelCache(Path(td))
            ref = np.ones(256, dtype=np.float32)
            w16 = tuner.ulp_width(ref, "float16")

            # Candidate A: fastest (1.0 ms), ratio ~= 6.0 (passes alpha=8, fails alpha=4)
            cand_a = (ref + 6.0 * w16 / math.sqrt(12.0)).astype(np.float32)
            # Candidate B: medium (2.0 ms), ratio ~= 3.0 (passes alpha=4, fails alpha=2)
            cand_b = (ref + 3.0 * w16 / math.sqrt(12.0)).astype(np.float32)
            # Candidate C: slower (3.0 ms), ratio ~= 1.0 (passes alpha=2, fails bit_exact)
            cand_c = (ref + 1.0 * w16 / math.sqrt(12.0)).astype(np.float32)

            ev = tuner.EvidenceRecord(
                key="demo_gemv|m3|fp16",
                reference_id="ref",
                candidates=[
                    tuner.CandidateEvidence(id="ref", is_reference=True, latency_ms=5.0, observation=tuner.compare_outputs(ref, ref, governing_dtype="float16")),
                    tuner.CandidateEvidence(id="cand_a", latency_ms=1.0, observation=tuner.compare_outputs(ref, cand_a, governing_dtype="float16")),
                    tuner.CandidateEvidence(id="cand_b", latency_ms=2.0, observation=tuner.compare_outputs(ref, cand_b, governing_dtype="float16")),
                    tuner.CandidateEvidence(id="cand_c", latency_ms=3.0, observation=tuner.compare_outputs(ref, cand_c, governing_dtype="float16")),
                ],
            )
            ch8 = kc.save(ev, tuner.STANDARD)
            self.assertEqual(ch8.winner_id, "cand_a")

            # Zero-retime reselect across alpha=4, alpha=2, bit_exact, and back to alpha=8!
            ch4 = kc.reselect("demo_gemv|m3|fp16", tuner.STRICT)
            self.assertIsNotNone(ch4)
            self.assertEqual(ch4.winner_id, "cand_b")
            self.assertEqual(ch4.evidence_digest, ch8.evidence_digest)

            ch2 = kc.reselect("demo_gemv|m3|fp16", tuner.TIGHT)
            self.assertEqual(ch2.winner_id, "cand_c")

            ch0 = kc.reselect("demo_gemv|m3|fp16", tuner.BIT_EXACT)
            self.assertEqual(ch0.winner_id, "ref")

            ch8_again = kc.reselect("demo_gemv|m3|fp16", tuner.STANDARD)
            self.assertEqual(ch8_again.winner_id, "cand_a")

            # Simulate interrupted write leaving an orphan evidence file; probes must survive clear_tuning & reap_orphans
            orphan = kc.evidence_dir / "orphan_deadbeef.json"
            orphan.write_text("{}", encoding="utf-8")
            kc.save_probe("fake_probe", "fp1", {"ok": False, "crashed": True, "reason": "SIGTRAP"})
            self.assertEqual(kc.reap_orphans(), 1)
            self.assertFalse(orphan.exists())
            self.assertIsNotNone(kc.load_probe("fake_probe", "fp1"))

            kc.clear_tuning()
            self.assertIsNone(kc.load_choice("demo_gemv|m3|fp16"))
            # Protected probes/ directory must remain intact
            self.assertIsNotNone(kc.load_probe("fake_probe", "fp1"))

    def test_memory_gate_enforced_on_every_tier_including_reference(self):
        """Reproduces Claude's M3 catch: eager (+1071 MB) must be excluded under strict and bit_exact too,
        keeping the closest memory-safe candidate (+40 MB) with an explicit explanation in `reason`."""
        with tempfile.TemporaryDirectory() as td:
            kc = tuner.KernelCache(Path(td))
            ref = np.ones(256, dtype=np.float32)
            w16 = tuner.ulp_width(ref, "float16")
            sdpa_out = (ref + 4.4 * w16 / math.sqrt(12.0)).astype(np.float32)
            bistro_out = (ref + 4.4 * w16 / math.sqrt(12.0)).astype(np.float32)

            ev = tuner.EvidenceRecord(
                key="attn_v2|m3_quad_guard",
                reference_id="eager",
                tie_prefer=["bistro", "sdpa"],
                max_memory_factor=2.0,
                max_memory_overhead_bytes=128 << 20,
                candidates=[
                    tuner.CandidateEvidence(
                        id="eager", is_reference=True, latency_ms=370.0, memory_bytes=1071 << 20,
                        observation=tuner.compare_outputs(ref, ref, governing_dtype="float16"),
                    ),
                    tuner.CandidateEvidence(
                        id="sdpa", latency_ms=17.0, memory_bytes=40 << 20,
                        observation=tuner.compare_outputs(ref, sdpa_out, governing_dtype="float16"),
                    ),
                    tuner.CandidateEvidence(
                        id="bistro", latency_ms=22.0, memory_bytes=40 << 20,
                        observation=tuner.compare_outputs(ref, bistro_out, governing_dtype="float16"),
                    ),
                ],
            )
            ch_std = kc.save(ev, tuner.STANDARD)
            self.assertEqual(ch_std.winner_id, "sdpa")

            for prof in (tuner.STRICT, tuner.BIT_EXACT):
                ch = kc.reselect("attn_v2|m3_quad_guard", prof)
                self.assertIsNotNone(ch)
                self.assertEqual(ch.winner_id, "sdpa")
                self.assertNotEqual(ch.winner_id, "eager")
                self.assertIn("memory gate", ch.reason)
                self.assertIn("eager", ch.reason)


class TestC1ChildProbes(unittest.TestCase):
    def test_crashing_child_probe_sigabrt_and_sigtrap_cached_safely(self):
        with tempfile.TemporaryDirectory() as td:
            kc = tuner.KernelCache(Path(td))
            for sig in (signal.SIGTRAP, signal.SIGABRT):
                name = f"crash_{sig.name.lower()}"
                code = f"import os, signal; os.kill(os.getpid(), signal.{sig.name})"
                v1 = tuner.run_capability_probe(name, code, fingerprint="test-fp", cache=kc)
                self.assertFalse(v1["ok"])
                self.assertTrue(v1["crashed"])
                self.assertEqual(v1["signal"], sig.name)
                self.assertFalse(v1["cached"])

                # Second call hits cache without running subprocess
                v2 = tuner.run_capability_probe(name, "raise RuntimeError('should not run')", fingerprint="test-fp", cache=kc)
                self.assertTrue(v2["cached"])
                self.assertFalse(v2["ok"])
                self.assertEqual(v2["signal"], sig.name)

            # Passing probe returns structured detail
            ok_v = tuner.run_capability_probe(
                "ok_probe",
                "import json; print('__BISTRO_PROBE_JSON__:' + json.dumps({'ok': True, 'reason': 'verified'}))",
                fingerprint="test-fp",
                cache=kc,
            )
            self.assertTrue(ok_v["ok"])
            self.assertFalse(ok_v["crashed"])
            self.assertEqual(ok_v["reason"], "verified")

            # Timeout probe is caught cleanly
            to_v = tuner.run_capability_probe("hang_probe", "import time; time.sleep(5)", fingerprint="test-fp", timeout_s=0.25, cache=kc)
            self.assertFalse(to_v["ok"])
            self.assertTrue(to_v["timed_out"])


class TestC1BudgetedVftTunerAndAttentionV2(unittest.TestCase):
    def test_vft_tuner_overlapped_prepare_alike_and_reselect(self):
        with tempfile.TemporaryDirectory() as td:
            kc = tuner.KernelCache(Path(td))
            bt = tuner.BudgetedTuner(kc, profile=tuner.STANDARD, compile_workers=2)
            base_x = np.linspace(-2.0, 2.0, 512, dtype=np.float32).reshape(8, 64)
            w16 = tuner.ulp_width(base_x, "float16")

            def ref_fn(x):
                time.sleep(0.004)
                return x * 2.0

            def fast_good(x, prepared=None):
                assert prepared == "compiled_ok"
                time.sleep(0.0005)
                return (x * 2.0 + 0.5 * w16[: x.shape[0]]).astype(np.float32)

            def fast_divergent_batch(x):
                # Violates alike invariance: row 0 changes when batch size > 1!
                out = x * 2.0
                if x.shape[0] > 1:
                    out = out.copy()
                    out[0, 0] += 0.01
                return out

            def fast_bad_accuracy(x):
                return x * 2.0 + 1.0  # r >> 8

            unit = tuner.TuningUnit(
                unit_id="proj_demo",
                cache_key="proj_demo|cpu|fp16",
                reference=tuner.CandidateSpec(id="ref", fn=ref_fn, is_reference=True),
                candidates=[
                    tuner.CandidateSpec(
                        id="fast_good",
                        fn=fast_good,
                        params={"lanes": 16},
                        prepare=lambda: (time.sleep(0.005), "compiled_ok")[1],
                        alike_group="gemv",
                    ),
                    tuner.CandidateSpec(
                        id="fast_divergent_batch",
                        fn=fast_divergent_batch,
                        alike_group="gemv",
                    ),
                    tuner.CandidateSpec(id="fast_bad_accuracy", fn=fast_bad_accuracy),
                ],
                make_inputs=lambda: ((base_x[:1],), {}),
                alike_inputs=[
                    lambda: ((base_x[:1],), {}),
                    lambda: ((base_x[:8],), {}),
                ],
                governing_dtype="float16",
                warmup_runs=1,
                timed_runs=2,
            )

            res = bt.tune_units([unit], budget_s=5.0)
            self.assertEqual(res["proj_demo"].winner_id, "fast_good")
            self.assertEqual(res["proj_demo"].winner_params, {"lanes": 16})

            # Verify fast_divergent_batch was rejected by alike check & fast_bad_accuracy by alpha
            ev, _ = kc.load_evidence("proj_demo|cpu|fp16")
            by_id = {c.id: c for c in ev.candidates}
            self.assertFalse(by_id["fast_divergent_batch"].alike_ok)
            self.assertTrue(by_id["fast_good"].alike_ok)
            self.assertGreater(by_id["fast_bad_accuracy"].observation.ratio, 8.0)

            # Second call with BIT_EXACT reselects `ref` from cache without calling ref_fn again
            res_exact = bt.tune_units([unit], budget_s=5.0, profile=tuner.BIT_EXACT)
            self.assertEqual(res_exact["proj_demo"].winner_id, "ref")

    def test_vft_prioritizes_higher_share_unit_under_tight_budget(self):
        with tempfile.TemporaryDirectory() as td:
            kc = tuner.KernelCache(Path(td))
            bt = tuner.BudgetedTuner(kc, profile=tuner.STANDARD, compile_workers=1)
            x = np.ones(64, dtype=np.float32)
            order: list[str] = []

            def heavy_ref(v):
                time.sleep(0.015)
                return v + 1.0

            def heavy_fast(v):
                order.append("heavy")
                time.sleep(0.002)
                return v + 1.0

            def tiny_ref(v):
                time.sleep(0.001)
                return v + 1.0

            def tiny_fast(v):
                order.append("tiny")
                time.sleep(0.0005)
                return v + 1.0

            u_tiny = tuner.TuningUnit(
                unit_id="tiny",
                cache_key="vft_tiny",
                reference=tuner.CandidateSpec(id="ref", fn=tiny_ref, is_reference=True),
                candidates=[tuner.CandidateSpec(id="fast", fn=tiny_fast)],
                make_inputs=lambda: ((x,), {}),
                warmup_runs=1,
                timed_runs=1,
            )
            u_heavy = tuner.TuningUnit(
                unit_id="heavy",
                cache_key="vft_heavy",
                reference=tuner.CandidateSpec(id="ref", fn=heavy_ref, is_reference=True),
                candidates=[tuner.CandidateSpec(id="fast", fn=heavy_fast)],
                make_inputs=lambda: ((x,), {}),
                warmup_runs=1,
                timed_runs=1,
            )
            # Pass tiny first; VFT must still search heavy first because heavy's share*opportunity >> tiny's
            res = bt.tune_units([u_tiny, u_heavy], budget_s=2.0)
            self.assertEqual(order[0], "heavy")
            self.assertEqual(res["heavy"].winner_id, "fast")
            self.assertEqual(res["tiny"].winner_id, "fast")

    def test_attention_tune_v2_and_legacy_cache_interop(self):
        with tempfile.TemporaryDirectory() as td:
            old_env = os.environ.get("BISTRO_SETTINGS_DIR")
            os.environ["BISTRO_SETTINGS_DIR"] = td
            try:
                from bistro_local import paths
                orig_settings = paths.SETTINGS_DIR
                paths.SETTINGS_DIR = Path(td)
                try:
                    torch.manual_seed(0)
                    attention.install()
                    cfg = LlamaConfig(
                        vocab_size=128, hidden_size=64, intermediate_size=128,
                        num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
                        head_dim=16, max_position_embeddings=512,
                    )
                    model = LlamaForCausalLM(cfg).eval()
                    kc = tuner.KernelCache(Path(td) / "kernel_cache")

                    # Run v2 tuner
                    rep_v2 = attention.tune_v2(model, tok=None, key="test_c1_llama", profile="standard", cache=kc)
                    self.assertIn(rep_v2["chose"], ("bistro", "sdpa", "eager"))
                    self.assertEqual(rep_v2["tuner"], "v2")
                    self.assertIn("evidence_digest", rep_v2)

                    # Zero-retime reselect to strict/bit_exact
                    rep_strict = attention.tune_v2(model, tok=None, key="test_c1_llama", profile="bit_exact", cache=kc, reselect_only=True)
                    self.assertTrue(rep_strict.get("reselected"))
                    self.assertIn(rep_strict["chose"], ("bistro", "sdpa", "eager"))

                    # Legacy attention.tune() reads the attention.json entry written by tune_v2 seamlessly!
                    rep_legacy = attention.tune(model, tok=None, key="test_c1_llama")
                    self.assertEqual(rep_legacy["why"], "cached measurement")
                    self.assertEqual(rep_legacy["chose"], rep_strict["chose"])
                finally:
                    paths.SETTINGS_DIR = orig_settings
            finally:
                if old_env is None:
                    os.environ.pop("BISTRO_SETTINGS_DIR", None)
                else:
                    os.environ["BISTRO_SETTINGS_DIR"] = old_env


if __name__ == "__main__":
    unittest.main()
