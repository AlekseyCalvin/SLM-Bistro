"""Automatic speculation: resolution order, verdict cache and adaptive step-down (no model, no GPU).

Run: PYTHONPATH=local_mlx:. local_mlx/.venv/bin/python -B -m unittest -v local_mlx/tests/test_spec_auto.py
"""
from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

_ROOT = Path(tempfile.gettempdir()) / "bistro_test_spec_auto"
os.environ.setdefault("BISTRO_LOCAL_ROOT", str(_ROOT / "root"))
os.environ.setdefault("BISTRO_SETTINGS_DIR", str(_ROOT / "settings"))
os.environ.setdefault("BISTRO_WORK_DIR", str(_ROOT / "work"))

from bistro_local.engine import spec_auto  # noqa: E402


SPARK = dict(family="spark2_5", vocab=131072, mtp=False, recurrent_loop_spec=False)
QWEN35 = dict(family="qwen3_5", vocab=248320, mtp=True, recurrent_loop_spec=False)
QWEN3 = dict(family="qwen3", vocab=151936, mtp=False, recurrent_loop_spec=False)


class Resolve(unittest.TestCase):
    def setUp(self):
        spec_auto._file().unlink(missing_ok=True)

    def test_plain_model_starts_on_prompt_lookup(self):
        plan = spec_auto.resolve("mlx", "local/spark", "", SPARK, tokens=4)
        self.assertEqual(plan["rung"], "lookup")
        self.assertEqual(plan["mode"], "prompt lookup")
        self.assertTrue(plan["auto"])
        self.assertIn("lookup", plan["candidates"])
        self.assertTrue(plan["reason"].startswith("Automatic:"))

    def test_torch_puts_lookup_before_self(self):
        with patch.object(spec_auto, "draft_candidate", return_value={}):
            plan = spec_auto.resolve("torch", "local/smol", "", dict(SPARK, family="smollm2", vocab=49152), fetch=False)
        self.assertEqual(plan["rung"], "lookup")
        self.assertEqual(plan["candidates"], ["lookup", "self"])

    def test_checkpoint_mtp_is_the_first_rung(self):
        plan = spec_auto.resolve("mlx", "qwen/Qwen3.5-2B", "", QWEN35, tokens=4)
        self.assertEqual(plan["rung"], "mtp")
        self.assertEqual(plan["mode"], "mtp")
        self.assertEqual(plan["best"], "mtp")

    def test_cached_drafter_is_used_and_its_repo_carried(self):
        original = spec_auto.draft_candidate
        spec_auto.draft_candidate = lambda *a, **k: {"repo": "HuggingFaceTB/SmolLM2-135M-Instruct",
                                                     "kind": "draft model", "cached": True, "state": "ready"}
        try:
            plan = spec_auto.resolve("mlx", "HuggingFaceTB/SmolLM2-1.7B", "", dict(SPARK, family="smollm2", vocab=49152))
        finally:
            spec_auto.draft_candidate = original
        self.assertEqual(plan["rung"], "drafter")
        self.assertEqual(plan["repo"], "HuggingFaceTB/SmolLM2-135M-Instruct")
        self.assertEqual(plan["repo_kind"], "draft model")

    def test_fetching_drafter_keeps_generation_on_lookup(self):
        original = spec_auto.draft_candidate
        spec_auto.draft_candidate = lambda *a, **k: {"repo": "Qwen/Qwen3-0.6B", "kind": "draft model",
                                                     "cached": False, "state": "fetching"}
        try:
            plan = spec_auto.resolve("mlx", "Qwen/Qwen3-1.7B", "", QWEN3)
        finally:
            spec_auto.draft_candidate = original
        self.assertEqual(plan["rung"], "lookup")
        self.assertEqual(plan["pending"], "Qwen/Qwen3-0.6B")
        self.assertEqual(plan["best"], "drafter")

    def test_a_vetted_verdict_starts_the_later_load(self):
        spec_auto._entry("local/spark", "", "mlx", rung="lookup", mode="prompt lookup", reason="lookup won",
                         best="mtp", candidates=["mtp", "lookup"], samples=3)
        plan = spec_auto.resolve("mlx", "local/spark", "", QWEN35)
        self.assertEqual(plan["rung"], "lookup")

    def test_a_provisional_choice_does_not_override_the_best_rung(self):
        spec_auto._entry("local/spark", "", "mlx", rung="lookup", mode="prompt lookup", reason="provisional",
                         best="lookup", candidates=["lookup"])
        plan = spec_auto.resolve("mlx", "local/spark", "", QWEN35)
        self.assertEqual(plan["rung"], "mtp")


class Store(unittest.TestCase):
    def setUp(self):
        spec_auto._file().unlink(missing_ok=True)

    def test_a_cache_that_quantizes_beyond_the_turn_is_not_lossy_for_it(self):
        self.assertFalse(spec_auto.kv_quantized({"bits": 8, "start": 474991}, 400, 8192))
        self.assertTrue(spec_auto.kv_quantized({"bits": 8, "start": 0}, 400, 8192))
        self.assertTrue(spec_auto.kv_quantized({"bits": 8, "start": 5000}, 8000, 8192))
        self.assertFalse(spec_auto.kv_quantized({"bits": 0, "start": 0}, 400, 8192))

    def test_a_verdict_is_keyed_per_machine_runtime_and_revision(self):
        spec_auto.observe_plain("mlx", "repo/a", "r1", tok_s=40.0, tokens=64)
        self.assertIsNotNone(spec_auto.get("repo/a", "r1", "mlx").get("plain_tok_s"))
        self.assertEqual(spec_auto.get("repo/a", "r2", "mlx"), {})
        self.assertEqual(spec_auto.get("repo/a", "r1", "torch"), {})
        self.assertAlmostEqual(spec_auto.plain_rate("mlx", "repo/a", "r1"), 40.0)


class Adaptive(unittest.TestCase):
    def setUp(self):
        spec_auto._file().unlink(missing_ok=True)

    def test_two_slow_replies_step_a_drafter_down_to_lookup(self):
        spec = {"auto": True, "mode": "draft model", "rung": "drafter", "candidates": ["drafter", "lookup"]}
        first = spec_auto.observe("mlx", "local/m", "", spec, tok_s=10.0, tokens=64, drafted=64,
                                  accepted=30, plain_tok_s=20.0)
        self.assertFalse(first["changed"])
        second = spec_auto.observe("mlx", "local/m", "", spec, tok_s=10.0, tokens=64, drafted=64,
                                   accepted=30)
        self.assertTrue(second["changed"])
        self.assertEqual(spec["mode"], "prompt lookup")
        self.assertEqual(spec_auto.status("local/m", "mlx")["rung"], "lookup")
        self.assertIn("drafter", spec_auto.status("local/m", "mlx")["lost"])

    def test_starved_drafter_steps_down_at_once(self):
        spec = {"auto": True, "mode": "block drafter", "rung": "drafter", "candidates": ["drafter", "lookup"]}
        out = spec_auto.observe("torch", "local/m", "", spec, tok_s=20.0, tokens=64, drafted=64, accepted=0)
        self.assertTrue(out["changed"])
        self.assertEqual(spec["mode"], "prompt lookup")

    def test_lookup_that_loses_twice_is_gated_not_removed(self):
        spec = {"auto": True, "mode": "prompt lookup", "rung": "lookup", "candidates": ["lookup"]}
        spec_auto.observe_plain("mlx", "local/m", "", tok_s=50.0, tokens=64)
        spec_auto.observe("mlx", "local/m", "", spec, tok_s=40.0, tokens=64, drafted=64, accepted=0)
        out = spec_auto.observe("mlx", "local/m", "", spec, tok_s=40.0, tokens=64, drafted=64, accepted=0)
        self.assertTrue(out["changed"])
        self.assertEqual(spec["mode"], "prompt lookup")
        self.assertTrue(spec["guard"])
        self.assertTrue(spec_auto.status("local/m", "mlx")["guard"])

    def test_a_pinned_method_is_never_stepped_down(self):
        spec = {"auto": False, "mode": "draft model", "rung": "drafter", "candidates": ["drafter", "lookup"]}
        for _ in range(3):
            out = spec_auto.observe("mlx", "local/m", "", spec, tok_s=2.0, tokens=64, drafted=64, accepted=0)
        self.assertFalse(out["changed"])
        self.assertEqual(spec["mode"], "draft model")

    def test_a_plain_run_records_the_baseline(self):
        spec_auto.observe_plain("mlx", "local/m", "", tok_s=42.5, tokens=80)
        self.assertAlmostEqual(spec_auto.plain_rate("mlx", "local/m"), 42.5)
        self.assertIsNone(spec_auto.plain_rate("mlx", "local/other"))


try:
    import mlx.core as mx
    from mlx_lm.sample_utils import make_sampler
    from bistro_local.mlx_engine import verify_pick
    HAVE_MLX = True
except Exception:   # a CPU-only host without the runtime can still check the policy
    HAVE_MLX = False


@unittest.skipUnless(HAVE_MLX, "MLX is not installed")
class Lossless(unittest.TestCase):
    def test_accept_or_resample_reproduces_the_sampler(self):
        logits = mx.array([[2.0, 0.5, -1.0, 0.0]])
        logp = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
        temp = 0.9
        sampler = make_sampler(temp=temp)
        n = 20000
        draws = {0: 0, 1: 0, 2: 0, 3: 0}
        for i in range(n):
            token, _same = verify_pick(logp, i % 4, sampler)
            draws[token] = draws.get(token, 0) + 1
        expected = mx.softmax(logits / temp, axis=-1).tolist()[0]
        for token in range(4):
            self.assertAlmostEqual(draws[token] / n, expected[token], delta=0.02)

    def test_greedy_accepts_the_argmax_and_rejects_the_rest(self):
        logp = mx.array([[0.1, 2.0, -1.0]])
        token, same = verify_pick(logp, 1, None)
        self.assertEqual((token, same), (1, True))
        token, same = verify_pick(logp, 2, None)
        self.assertEqual((token, same), (1, False))


class Prepare(unittest.TestCase):
    def test_chat_lookup_is_injected_once(self):
        bundle = type("B", (), {"_engine_speculation": {"mode": "prompt lookup", "tokens": 5}})()
        kw = {"prompt_lookup_num_tokens": 0}
        out = spec_auto.prepare_chat_torch(bundle, kw)
        self.assertEqual(out["tokens"], 5)
        self.assertEqual(kw["prompt_lookup_num_tokens"], 5)
        self.assertEqual(kw["max_matching_ngram_size"], 3)

    def test_guarded_lookup_stays_plain(self):
        bundle = type("B", (), {"_engine_speculation": {"mode": "prompt lookup", "tokens": 5, "guard": True}})()
        kw = {"prompt_lookup_num_tokens": 0}
        out = spec_auto.prepare_chat_torch(bundle, kw)
        self.assertTrue(out["guard"])
        self.assertEqual(kw["prompt_lookup_num_tokens"], 0)

    def test_torch_auto_starts_on_lookup_and_keeps_self_available(self):
        class Config:
            def get_text_config(self):
                return self
            num_mtp_layers = 0
        class Model:
            generation_config = object()
        bundle = type("B", (), {"config": Config(), "model": Model()})()
        spec = {"auto": True, "mode": "mtp", "rung": "mtp", "candidates": ["mtp", "lookup", "self"]}
        why = {}
        out = spec_auto.finalize("torch", bundle, spec, why)
        self.assertEqual(out["mode"], "prompt lookup")
        self.assertEqual(out["candidates"], ["lookup", "self"])

    def test_an_explicit_unavailable_mode_turns_off_with_the_reason(self):
        class Config:
            def get_text_config(self):
                return self
            num_mtp_layers = 0
        class Model:
            generation_config = object()
        bundle = type("B", (), {"config": Config(), "model": Model()})()
        spec = {"auto": False, "mode": "block drafter", "repo": "", "rung": "drafter"}
        why = {}
        spec_auto.finalize("torch", bundle, spec, why)
        self.assertEqual(spec["mode"], "off")
        self.assertIn("speculative", why)


if __name__ == "__main__":
    unittest.main()
