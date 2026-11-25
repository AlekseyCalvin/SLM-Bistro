"""Architecture formulas, portable precision projections and launch receipts."""

from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace
import tempfile
from unittest import TestCase
from unittest.mock import patch

from bistro_local import paths
from bistro_local.engine.execution import KVSettings
from bistro_local.engine.history import measured, record, remember, remembered
from bistro_local.engine.launch_plan import cache_projection, weight_projection, plan
from bistro_local.engine.rpc import LoadSpec


class PlanTests(TestCase):
    def setUp(self):
        self.model = dict(layers=6, heads=16, kv_heads=4, head_dim=64, dtype_stored="bfloat16",
                          family="test", config={})

    def test_cache_formats_by_architecture(self):
        full = cache_projection(self.model, "mlx", "keep", 100, KVSettings())
        self.assertEqual(full["bytes"], 614400)
        self.assertEqual(full["bytes_per_token"], 6144)
        packed = cache_projection(self.model, "mlx", "keep", 100, KVSettings(bits=4, start=40))
        self.assertEqual(packed["bytes"], 172800)
        self.assertGreater(packed["peak_bytes"], packed["bytes"])
        q8 = cache_projection(self.model, "llama.cpp", "keep", 100, KVSettings(device_format="q8_0"))
        self.assertEqual(q8["bytes"], 326400)
        config = dict(kv_lora_rank=512, qk_rope_head_dim=64)
        self.model.update(config=config)
        latent = cache_projection(self.model, "mlx", "keep", 100, KVSettings())
        self.assertEqual(latent["bytes"], 6 * 100 * (512 + 64) * 2)

    def test_hybrid_saturates_local_and_keeps_constant_state(self):
        self.model.update(family="lfm2", config=dict(hidden_size=1024, conv_L_cache=3, sliding_window=16,
            layer_types=["full_attention", "conv", "full_attention", "sliding_attention", "conv", "conv"]))
        kv = cache_projection(self.model, "mlx", "keep", 100, KVSettings())
        self.assertEqual(kv["layers"], {"full": 2, "sliding": 1, "fixed": 3})
        self.assertEqual(kv["fixed_bytes"], 3 * 2 * 1024 * 2)
        self.assertEqual(kv["sliding_bytes"], 16 * 1024)
        self.assertEqual(kv["growth_bytes_per_token"], 2 * 1024)
        more = cache_projection(self.model, "mlx", "keep", 101, KVSettings())
        self.assertEqual(more["bytes"] - kv["bytes"], kv["growth_bytes_per_token"])

    def test_mixed_weight_bytes(self):
        q = dict(name="model.layers.0.self_attn.q_proj", params=64*32, bytes=64*32*2,
                 weight_dtype="BF16", kind="attn", layer=0, **{"in":64, "out":32})
        k = dict(q, name="model.layers.0.mlp.down_proj", layer=0)
        self.model["components"] = {"modules": [q, k]}
        result = weight_projection(self.model, {"attention": "mlx q4"}, "mlx")
        self.assertEqual(result["parts"], {"attention": 1152, "mlp": 4096})
        self.assertEqual(result["blocks"][0], 5248)

    def test_remembered_setup_and_matching_estimate(self):
        with tempfile.TemporaryDirectory() as folder, patch.object(paths, "SETTINGS_DIR", Path(folder)):
            spec = asdict(LoadSpec("fixture/model", backend="mlx", context=2048, precision="mlx q4"))
            remember(spec["repo"], spec)
            self.assertEqual(remembered(spec["repo"]), spec)
            self.assertIsNone(measured(spec["repo"], spec, "mlx"))
            out = SimpleNamespace(runtime="mlx", completion_tokens=20, prompt_tokens=11, ttft=.1, tps=42.)
            record(SimpleNamespace(_engine_spec=spec), out)
            self.assertEqual(measured(spec["repo"], spec, "mlx")["tok_s"], 42.)
            self.assertIsNone(measured(spec["repo"], dict(spec, context=4096), "mlx"))
            self.assertIsNone(measured(spec["repo"], spec, "torch-cpu"))

    def test_launch_fit_charges_only_the_matching_active_kernel(self):
        source = str(Path(__file__))
        live = dict(loaded=True, repo=source, backend="torch-mps", remote=None,
                    spec=dict(precision="fp16", kernel_policy="auto"),
                    memory=dict(weight_bytes=8192, kernel_resident_bytes=512))
        with patch("bistro_local.engine.state.read", return_value=live):
            fixture = dict(self.model, source_path=source, files=[], hidden=32,
                           components={"modules": [{"name": "model.layers.0.mlp.down_proj", "in": 32, "out": 64,
                                                    "params": 2048, "bytes": 4096, "layer": 0}]})
            with patch("bistro_local.engine.launch_plan._facts", return_value=fixture), patch(
                "bistro_local.engine.launch_plan._catalogue", return_value=[]
            ), patch("bistro_local.engine.launch_plan._disk_weights", return_value=4096):
                chosen = plan(source, dict(backend="torch-mps", precision="fp16", kernel_policy="auto"))
                plain = plan(source, dict(backend="torch-mps", precision="fp16", kernel_policy="builtin"))
        self.assertEqual(chosen["weights"]["parts"]["kernel"], 512)
        self.assertEqual(chosen["weights"]["bytes"] - plain["weights"]["bytes"], 512)
        self.assertNotIn("kernel", plain["weights"]["parts"])
