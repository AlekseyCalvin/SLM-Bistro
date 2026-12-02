from __future__ import annotations

from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch


class AutomaticDFlash(TestCase):
    def test_registered_pair_leads_mtp_while_fetching(self):
        from bistro_local.engine import spec_auto

        repo = "mlx-community/Qwen3.5-9B-4bit"
        with (patch.object(spec_auto, "fetch_state", return_value="absent"),
              patch.object(spec_auto, "start_fetch", return_value=True) as fetch,
              patch.object(spec_auto, "get", return_value={"rung": "mtp", "samples": 5}),
              patch.object(spec_auto, "record_choice"),
              patch.object(spec_auto.paths, "settings", return_value={})):
            spec = spec_auto.resolve("mlx", repo, "revision", {"mtp": True})
        fetch.assert_called_once_with("z-lab/Qwen3.5-9B-DFlash")
        self.assertEqual(spec["pending"], "z-lab/Qwen3.5-9B-DFlash")
        self.assertEqual(spec["dflash_repo"], spec["pending"])
        self.assertEqual(spec["candidates"][:2], ["dflash", "mtp"])

    def test_configure_keeps_the_dflash_pair_for_attachment(self):
        from bistro_local.engine import execution, spec_auto
        from bistro_local.engine.rpc import LoadSpec

        request = LoadSpec(repo="mlx-community/Qwen3-4B-4bit", backend="mlx")
        with (patch.object(spec_auto, "fetch_state", return_value="ready"),
              patch.object(spec_auto, "get", return_value={}),
              patch.object(spec_auto, "record_choice"),
              patch.object(execution, "_spec_facts", return_value={})):
            _, spec, _ = execution.configure(request, "mlx")
        self.assertEqual(spec["mode"], "dflash")
        self.assertEqual(spec["dflash_repo"], "z-lab/Qwen3-4B-DFlash-b16")
        self.assertEqual(spec["dflash_state"], "ready")

    def test_loss_demotes_only_the_measured_workload(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory

        from bistro_local.engine import spec_auto

        repo, revision = "mlx-community/Qwen3-4B-4bit", "revision"
        parent = {"mode": "dflash", "rung": "dflash", "auto": True, "candidates": ["dflash", "mtp"],
                  "dflash_repo": "z-lab/Qwen3-4B-DFlash-b16", "dflash_state": "loaded"}
        bundle = SimpleNamespace(repo_id="/local/model", _library_id=repo, _engine_dflash=object(), quant_mode="4bit",
                                 _engine_kv={"format": "full"})
        with (TemporaryDirectory() as folder, patch.object(spec_auto.paths, "SETTINGS_DIR", Path(folder)),
              patch.object(spec_auto, "_dflash_machine", return_value="Apple test chip|test memory|MLX=test"),
              patch.object(spec_auto, "_mtp_gate", return_value=(True, "")),
              patch.object(spec_auto, "_self_gate", return_value=(False, ""))):
            greedy = spec_auto.dflash_scope(bundle, {"greedy": True}, 100)
            sampled = spec_auto.dflash_scope(bundle, {"greedy": False}, 100)
            spec_auto.observe_dflash(repo, revision, greedy, plain=True, tok_s=100, tokens=128)
            for _ in range(2):
                spec_auto.observe_dflash(repo, revision, greedy, tok_s=80, tokens=128, drafted=180, accepted=100)
            self.assertEqual(spec_auto.dflash_for_turn(bundle, parent, greedy, revision)["mode"], "mtp")
            self.assertEqual(spec_auto.dflash_for_turn(bundle, parent, sampled, revision)["mode"], "dflash")
            self.assertEqual(parent["mode"], "dflash")


class SampledVerification(TestCase):
    def test_resident_cache_can_verify_until_the_first_page_spill(self):
        from bistro_local.engine.kv_store import PAGE_TOKENS
        from bistro_local.engine.mlx_cache import PackedMLXCache
        from bistro_local.mlx_fast.dflash import block_width

        limit = PAGE_TOKENS * 3
        cache = PackedMLXCache({"group": 64, "k_bits": 16, "v_bits": 16, "start": 0,
                                "codec": "affine", "resident_tokens": limit})
        for offset, width in ((8, 16), (limit - 3, 3), (limit, 1)):
            cache.offset = offset
            self.assertEqual(block_width([cache], offset, 16), width)

    def test_affine_conversion_and_rejection_keep_the_serial_packed_rows(self):
        import mlx.core as mx

        from bistro_local.engine.mlx_cache import PackedMLXCache
        from bistro_local.mlx_fast.dflash import arm_cache, block_width, commit_cache

        settings = dict(group=64, k_bits=4, v_bits=4, start=5, codec="affine")
        plain, verify = PackedMLXCache(settings), PackedMLXCache(settings)
        with mx.stream(mx.cpu):
            data = mx.sin(mx.arange(8 * 64, dtype=mx.float32)).reshape(1, 1, 8, 64)

            def append(cache, start, end):
                keys = data[..., start:end, :]
                return cache.update_and_fetch(keys, keys * 0.3)

            for cache in (plain, verify):
                append(cache, 0, 4)
                self.assertFalse(cache.converted)
                self.assertEqual(block_width([cache], 4, 4), 1)
                append(cache, 4, 5)
                self.assertTrue(cache.converted)

            armed = arm_cache([verify])
            batch_k, batch_v = append(verify, 5, 8)
            serial_k, serial_v = append(plain, 5, 6)
            for batch, serial in ((batch_k, serial_k), (batch_v, serial_v)):
                self.assertTrue(mx.array_equal(batch[..., :6, :], serial).item())

            commit_cache(armed, 3, 1)
            self.assertEqual(verify.offset, plain.offset)
            for actual, expected in zip((*verify.keys, *verify.values), (*plain.keys, *plain.values), strict=True):
                self.assertTrue(mx.array_equal(actual, expected).item())

    def test_the_emitted_token_and_acceptance_follow_the_target_law(self):
        import mlx.core as mx

        device = mx.default_device()
        mx.set_default_device(mx.cpu)
        self.addCleanup(mx.set_default_device, device)
        import numpy as np

        from bistro_local.mlx_fast.dflash import _verify

        p = np.array([0.42, 0.25, 0.20, 0.08, 0.05, 0.0])
        q = np.array([0.10, 0.35, 0.25, 0.02, 0.10, 0.18])
        rows = mx.array(np.log(np.array([p, p]) + 1e-30), dtype=mx.float32)
        indices = mx.arange(len(q))[None]
        probabilities = mx.array(q, dtype=mx.float32)[None]

        def target(logp):
            return mx.random.categorical(logp)

        target._bistro_probs_fn = lambda logp: mx.softmax(logp, axis=-1)
        mx.random.seed(2026)
        rng = np.random.default_rng(2026)
        n = 12000
        baseline = np.bincount(rng.choice(len(p), size=n, p=p), minlength=len(p)) / n
        emitted = np.zeros(len(p))
        accepted = 0
        for token in rng.choice(len(q), size=n, p=q):
            result, ok = _verify(rows, [int(token)], indices, probabilities, [], target, (), False, None)
            emitted[result[0]] += 1
            accepted += ok
        observed = emitted / n
        error = np.abs(observed - p).max()
        direct_error = np.abs(baseline - p).max()
        expected_acceptance = np.minimum(p, q).sum()
        print(f"DFlash sample law: max error {error:.4f}, direct {direct_error:.4f}, "
              f"acceptance {accepted/n:.4f}, expected {expected_acceptance:.4f}")
        self.assertEqual(emitted[-1], 0)
        bound = 4 * np.sqrt(p * (1 - p) / n)
        self.assertTrue((np.abs(observed - p) <= bound).all())
        self.assertAlmostEqual(accepted / n, expected_acceptance,
                               delta=4 * np.sqrt(expected_acceptance * (1 - expected_acceptance) / n))
