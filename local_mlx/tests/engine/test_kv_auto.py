"""Regression coverage for scoped KV cache election and age-aware geometry."""
from dataclasses import replace
from unittest import TestCase
from unittest.mock import patch

from bistro_local import kv_formats as formats, kv_verdicts as verdicts
from bistro_local.engine.execution import KVSettings
from bistro_local.engine.kv_geometry import layout, model_from_config
from bistro_local.engine.launch_plan import auto_cache


QWEN = model_from_config(dict(model_type="qwen3", hidden_size=2048, num_hidden_layers=28,
                              num_attention_heads=16, num_key_value_heads=8, head_dim=128))
FUSED = "fused_k8v4_v2"


class CacheElectionTests(TestCase):
    def test_measured_crossover_and_scope(self):
        record = {
            "repo": "test/fixture", "revision": "main", "backend": "mlx", "machine": "Test · 16 GB",
            "runtime": "0.32.4", "precision": "keep", "boundary_layers": 2, "format": FUSED, "start": 4096,
            "decode": {"1024": dict(exact=50, compressed=43, kl_mean=0.01, kl_row=0.02),
                       "4096": dict(exact=41, compressed=50, kl_mean=0.02, kl_row=0.05),
                       "8192": dict(exact=25, compressed=32, kl_mean=0.02, kl_row=0.06)},
        }
        kv = KVSettings.from_dict({"format": "auto"})
        with patch.object(verdicts, "_published", return_value=[record]), patch.object(verdicts, "_read", return_value=[]), \
                patch.object(verdicts, "machine_key", return_value="Test · 16 GB"), \
                patch.object(verdicts, "runtime_version", return_value="0.32.4"):
            def choice(length, **opts):
                values = dict(repo="test/fixture", revision="main") | opts
                f, start, _ = auto_cache(QWEN, "mlx", 2, kv, 4 << 30, length, **values)
                return f.id, start

            self.assertEqual(choice(1024), ("full", 0))
            self.assertEqual(choice(8192), (FUSED, 4096))
            self.assertEqual(choice(16384), ("full", 0))
            self.assertEqual(choice(8192, revision="other"), ("full", 0))
            self.assertEqual(choice(8192, repo="test/another"), ("full", 0))
            self.assertEqual(choice(8192, precision="int4"), ("full", 0))
            record["start"] = 0
            self.assertEqual(choice(8192), ("full", 0))
            record["start"] = 4096
            record["decode"]["8192"]["kl_row"] = 0.13
            self.assertEqual(choice(8192), ("full", 0))

    def test_measured_near_tie_keeps_exact(self):
        measured = dict(exact=40.0, compressed=40.2, kl_mean=0.0, kl_row=0.0)
        self.assertEqual(list(verdicts.winning_starts({FUSED: {"decode": {"4096": measured}}})), [])


class AgeGeometryTests(TestCase):
    def test_age_bands_have_different_storage_rates(self):
        opts = KVSettings(format=formats.AGE_ID, group=64, boundary_layers=0)
        span = layout(QWEN, "mlx", 2, opts)
        layer = span.layers[0]
        self.assertEqual(span.sizes(767)["bytes"], 767 * 28 * sum(layer.full))
        self.assertEqual(span.sizes(768)["bytes"], 28 * (256 * sum(layer.middle) + 512 * sum(layer.full)))
        self.assertEqual(span.sizes(4352)["bytes"],
                         28 * (256 * sum(layer.packed) + 3584 * sum(layer.middle) + 512 * sum(layer.full)))

    def test_kv800_format_is_model_scoped(self):
        config = dict(model_type="lfm3", hidden_size=1024, num_hidden_layers=24, conv_L_cache=3,
                      num_attention_heads=16, num_key_value_heads=4, head_dim=128, sliding_window=256,
                      layer_types=["full_attention" if i in (2, 6, 10, 14, 18, 22) else "conv" for i in range(24)])
        model = model_from_config(config)
        self.assertIn(formats.KV800_ID, [f.id for f in formats.formats("mlx-vlm", model=model)])
        self.assertNotIn(formats.KV800_ID, [f.id for f in formats.formats("mlx-vlm", model=QWEN)])
        # On CUDA only the vLLM plugin carries it (a Compute GPU), not the Transformers cache path.
        self.assertIn(formats.KV800_ID, [f.id for f in formats.formats("vllm-cuda", model=model)])
        self.assertNotIn(formats.KV800_ID, [f.id for f in formats.formats("torch-cuda", model=model)])
        self.assertNotIn(formats.KV800_ID, [f.id for f in formats.formats("vllm-cuda", model=QWEN)])
        opts = KVSettings(format=formats.KV800_ID)
        span = layout(model, "mlx-vlm", 2, opts)
        self.assertEqual(span.sizes(4096)["growth_k"] + span.sizes(4096)["growth_v"], 800)
        self.assertEqual([l.limit for l in span.layers if l.kind == "sliding"], [260, 260])
        self.assertEqual(layout(model, "mlx-vlm", 2, replace(opts, window=512)).selected.id, "full")
