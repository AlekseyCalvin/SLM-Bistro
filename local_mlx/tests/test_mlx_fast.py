"""CPU-side checks for `bistro_local.mlx_fast` (no GPU work).

Run:

    local_mlx/.venv/bin/python -m unittest -v local_mlx/tests/test_mlx_fast.py

The Metal receipts live in `tests/gpu/mlx_fast_kernels.py` and
`tests/gpu/mlx_fast_mtp.py`; this module covers what can be decided by reading
values: switches, shape gates, the MTP cache's absolute positions, the
delta/absolute norm detector, and the host pick the device chain confirms.
"""
from __future__ import annotations

import os
import unittest

import numpy as np

from bistro_local import mlx_fast


class Switches(unittest.TestCase):
    def setUp(self):
        self._env = os.environ.pop("BISTRO_MLX_FAST", None)

    def tearDown(self):
        os.environ.pop("BISTRO_MLX_FAST", None)
        if self._env is not None:
            os.environ["BISTRO_MLX_FAST"] = self._env

    def test_defaults_follow_the_receipt(self):
        self.assertTrue(mlx_fast.enabled("qmm"))
        self.assertFalse(mlx_fast.enabled("gqa"))
        self.assertFalse(mlx_fast.enabled("norm"))
        self.assertTrue(mlx_fast.enabled("mtp"))
        self.assertTrue(mlx_fast.enabled("chain"))

    def test_env_list_and_negation(self):
        os.environ["BISTRO_MLX_FAST"] = "gqa,norm"
        self.assertEqual({p for p in mlx_fast.PARTS if mlx_fast.enabled(p)}, {"gqa", "norm"})
        os.environ["BISTRO_MLX_FAST"] = "all,no-gqa"
        self.assertEqual({p for p in mlx_fast.PARTS if mlx_fast.enabled(p)},
                         {"qmm", "norm", "mtp", "chain"})
        os.environ["BISTRO_MLX_FAST"] = "off"
        self.assertFalse(any(mlx_fast.enabled(p) for p in mlx_fast.PARTS))
        os.environ["BISTRO_MLX_FAST"] = ""
        self.assertFalse(any(mlx_fast.enabled(p) for p in mlx_fast.PARTS))

    def test_unknown_part_raises(self):
        with self.assertRaises(KeyError):
            mlx_fast.enabled("qmm2")


class ShapeGates(unittest.TestCase):
    def test_verify_matmul_gate(self):
        from bistro_local.mlx_fast.verify_qmm import FAST_SHAPES, fast_shape

        self.assertEqual(FAST_SHAPES, {(4, 4), (4, 5), (4, 6), (4, 7), (6, 6), (6, 7), (6, 8)})
        self.assertTrue(fast_shape(4, 4))
        self.assertFalse(fast_shape(4, 8))   # 32 accumulators spill (0.35x receipt)
        self.assertFalse(fast_shape(8, 4))   # 8-bit never cleared the dispatch cost
        self.assertFalse(fast_shape(2, 4))   # neutral; keep the stock kernel


class ChainConfirm(unittest.TestCase):
    def test_confirm_matches_numpy_weighted_choice(self):
        from bistro_local.mlx_fast import device_chain as DC

        rng = np.random.default_rng(0)
        for _ in range(50):
            ids = np.sort(rng.choice(500, size=17, replace=False))
            probs = rng.random(17).astype(np.float32)
            probs /= probs.sum()
            u = float(rng.random())
            cdf = np.cumsum(probs.astype(np.float64))
            cdf /= cdf[-1]
            want = int(ids[min(int(np.searchsorted(cdf, u, side="right")), 16)])
            self.assertEqual(DC.confirm(ids, probs, u), want)

    def test_nucleus_cut_matches_reference(self):
        from bistro_local.mlx_fast import device_chain as DC

        ids = np.array([4, 9, 2, 7])
        probs = np.array([0.5, 0.3, 0.15, 0.05], dtype=np.float32)
        # value order 4 (0.5), 9 (0.3), 2 (0.15), 7 (0.05); top_p 0.7 drops
        # 2 and 7 (cumulative mass before them is 0.8 > 0.7), leaving 4/9 at
        # 0.625/0.375 after renormalisation
        self.assertEqual(DC.confirm(ids, probs, 0.0, top_p=0.7), 4)
        self.assertEqual(DC.confirm(ids, probs, 0.5, top_p=0.7), 4)
        self.assertEqual(DC.confirm(ids, probs, 0.99, top_p=0.7), 9)


class MTPConfig(unittest.TestCase):
    def test_declares(self):
        from bistro_local.mlx_fast import mtp

        self.assertTrue(mtp.declares({"model_type": "qwen3_5", "mtp_num_hidden_layers": 1}))
        self.assertTrue(mtp.declares({"model_type": "qwen3_5_mtp", "num_nextn_predict_layers": 1}))
        self.assertTrue(mtp.declares({"text_config": {"model_type": "qwen3_5_moe"},
                                      "num_nextn_predict_layers": 2}))
        self.assertFalse(mtp.declares({"model_type": "qwen3_5"}))
        self.assertFalse(mtp.declares({"model_type": "llama", "mtp_num_hidden_layers": 1}))

    def test_optional_mtp_attachment_error_does_not_interrupt_the_loader(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from unittest.mock import patch

        from bistro_local import mlx_engine

        class TokenizerReached(Exception):
            pass

        engine = mlx_engine.MLXEngine()
        with (
            TemporaryDirectory() as folder,
            patch("bistro_local.kv_growth.install"),
            patch.object(mlx_engine, "check_mlx_support", return_value={}),
            patch.object(mlx_engine, "local_snapshot", return_value=Path(folder)),
            patch("bistro_local.mlx_compat.install"),
            patch("mlx_lm.utils.load_model", return_value=(object(), {})),
            patch("mlx_lm.utils.load_tokenizer", side_effect=TokenizerReached),
            patch.object(mlx_fast, "install", return_value={"mtp": "ValueError: incompatible head"}),
            patch("bistro_local.headroom.log_space") as log,
        ):
            with self.assertRaises(TokenizerReached):
                engine._load("fixture", "", "auto", "none", "none", 1, None, "", ())

        log.assert_any_call("SPEC", "MLX MTP head not bound: ValueError: incompatible head")

    def test_delta_norms_shift_only_when_both_families_agree(self):
        import mlx.core as mx

        from bistro_local.mlx_fast import mtp

        delta = {
            "layers.0.self_attn.q_norm.weight": mx.zeros((4,)),
            "layers.0.self_attn.k_norm.weight": mx.full((4,), 0.2),
            "layers.0.input_layernorm.weight": mx.zeros((4,)),
            "layers.0.post_attention_layernorm.weight": mx.full((4,), 0.3),
        }
        out = mtp._shift_delta_norms(delta)
        for key in delta:
            self.assertTrue(bool((out[key] == delta[key] + 1.0).all()), key)

        absolute = {k: v + 1.0 for k, v in delta.items()}
        out = mtp._shift_delta_norms(dict(absolute))
        for key in absolute:
            self.assertTrue(bool((out[key] == absolute[key]).all()), key)

        # only one family present: treated as absolute, nothing blind-shifted
        partial = {"layers.0.self_attn.q_norm.weight": mx.zeros((4,))}
        out = mtp._shift_delta_norms(dict(partial))
        self.assertTrue(bool((out["layers.0.self_attn.q_norm.weight"] == 0.0).all()))


class MTPCache(unittest.TestCase):
    def test_absolute_positions_and_trim(self):
        import mlx.core as mx

        from bistro_local.mlx_fast.mtp import MTPCache

        cache = MTPCache()
        cache.start(100)
        self.assertEqual(cache.offset, 100)
        self.assertEqual(cache.size(), 0)
        self.assertIsNone(cache.make_mask(1))
        k = mx.full((1, 2, 1, 8), 1.0)
        v = mx.full((1, 2, 1, 8), 1.0)
        cache.update_and_fetch(k, v)
        cache.update_and_fetch(k * 2, v * 2)
        self.assertEqual((cache.offset, cache.size()), (102, 2))
        cache.trim(1)
        self.assertEqual((cache.offset, cache.size()), (101, 1))
        self.assertIsNotNone(cache.make_mask(2))
        self.assertEqual(cache.make_mask(2).shape, (2, 3))
        cache.update_and_fetch(k * 3, v * 3)   # reuses the trimmed position
        self.assertEqual((cache.offset, cache.size()), (102, 2))
        self.assertTrue(bool((cache.keys[..., 1, :] == 3).all()))


if __name__ == "__main__":
    unittest.main()


class RejectionSampling(unittest.TestCase):
    """The MTP verify step's exact rejection sampling (mlx_fast.spec.rejection_step)."""

    def test_law_is_target_and_acceptance_is_one_minus_tv(self):
        import mlx.core as mx
        import numpy as np
        from bistro_local.mlx_fast.spec import rejection_step, _q_vector

        mx.random.seed(7)
        rng = np.random.default_rng(7)
        p_np = np.array([0.40, 0.25, 0.15, 0.10, 0.06, 0.04, 0.0, 0.0])
        q_np = np.array([0.10, 0.30, 0.30, 0.05, 0.05, 0.10, 0.10, 0.0])
        p, q = mx.array(p_np, dtype=mx.float32), mx.array(q_np, dtype=mx.float32)
        n = 6000
        counts, accepted = np.zeros(8), 0
        for d in rng.choice(8, size=n, p=q_np):
            token, ok = rejection_step(p, q, int(d))
            counts[token] += 1
            accepted += ok
        freq = counts / n
        self.assertEqual(counts[6] + counts[7], 0, "a token with p = 0 was emitted")
        self.assertLess(np.abs(freq - p_np).max(), 0.025, f"emitted law {freq.round(3)} is not p")
        expected = np.minimum(p_np, q_np).sum()   # 1 - TV(p, q) = 0.65 here
        self.assertLess(abs(accepted / n - expected), 0.025)
        # the old rule ("keep d only when the target's own sample equals d") accepts sum q*p = 0.2025 here
        self.assertGreater(accepted / n, (p_np * q_np).sum() + 0.3)

    def test_q_vector_matches_the_draft_pick(self):
        import mlx.core as mx
        import numpy as np
        from bistro_local.mlx_fast.spec import _q_vector

        ids = mx.array([5, 2, 9, 1])
        probs = mx.array([0.5, 0.3, 0.15, 0.05])
        q = np.array(_q_vector(ids, probs, 0.75, 12))   # nucleus keeps 5 and 2 (cumulative before < 0.75)
        self.assertAlmostEqual(q[5], 0.5 / 0.8, places=5)
        self.assertAlmostEqual(q[2], 0.3 / 0.8, places=5)
        self.assertAlmostEqual(q.sum(), 1.0, places=5)
        self.assertEqual(q[9], 0.0)
