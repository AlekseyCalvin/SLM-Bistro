"""CPU regressions for the installed GDN step's compatibility and reversibility."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

import torch

from bistro_local.kernels import gdn_decode


class GDNDecodeTests(TestCase):
    def _layer(self):
        from transformers.cache_utils import DynamicCache
        from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5GatedDeltaNet, Qwen3_5TextConfig

        class RenamedDeltaNet(Qwen3_5GatedDeltaNet):
            pass

        config = Qwen3_5TextConfig(hidden_size=32, num_hidden_layers=1, layer_types=["linear_attention"],
                                   linear_num_key_heads=1, linear_num_value_heads=2, linear_key_head_dim=16,
                                   linear_value_head_dim=16, linear_conv_kernel_dim=4)
        layer = RenamedDeltaNet(config, 0).half().eval()
        return layer, DynamicCache(config=config)

    def test_selection_uses_geometry_and_contract(self):
        layer, _ = self._layer()
        self.assertEqual(gdn_decode.layers_for(layer, "cpu")[0][1][:6], (32, 1, 2, 16, 16, 4))
        layer.conv_dim += 1
        self.assertEqual(gdn_decode.layers_for(layer, "cpu"), [])

    def test_measurement_stages_only_the_pinned_artifact_without_loading_it(self):
        layer, _ = self._layer()
        with TemporaryDirectory() as temp:
            repository = Path(temp) / gdn_decode.REVISION

            def download(*_, **kwargs):
                path = repository / "build" / "torch-metal"
                path.mkdir(parents=True)
                (path / "metadata.json").write_text("{}")
                return repository

            with patch.object(gdn_decode, "layers_for", return_value=gdn_decode.layers_for(layer, "cpu")), patch(
                "huggingface_hub.constants.HF_HUB_CACHE", temp
            ), patch("bistro_local.headroom.host", return_value={"headroom": 1 << 30}), patch(
                "huggingface_hub.snapshot_download", side_effect=download
            ) as staging, patch.object(gdn_decode, "_load") as native:
                decode = gdn_decode.build(layer, "0.17.2")
                staging.assert_called_once_with(gdn_decode.REPO, revision=gdn_decode.REVISION, repo_type="kernel",
                                                token=False, allow_patterns="build/torch-metal/*", etag_timeout=8)
                self.assertEqual(decode.snapshot, repository)
                self.assertIsNotNone(decode.candidate().preflight)
                native.assert_not_called()

    def test_cached_step_preserves_hook_scope_weights_and_verification(self):
        layer, cache = self._layer()
        baseline = layer.forward
        layer_hooks = []
        packages = []

        def native(proxy, hidden, current_cache):
            packages.append(proxy)
            return baseline(hidden, cache_params=current_cache)

        decode = gdn_decode.Decode(gdn_decode.layers_for(layer, "cpu"), Path("/fixture"), "revision", device="cpu")
        supports = Mock(return_value=True)
        kernel = SimpleNamespace(supports=supports, gated_delta_net_step=native)
        original = tuple(layer.parameters())
        with torch.inference_mode(), patch.object(gdn_decode, "_load", return_value=kernel):
            layer(torch.randn(1, 8, 32).half(), cache_params=cache)
            handle = layer.register_forward_hook(lambda *_: layer_hooks.append(True))
            undo = decode.install(layer)
            try:
                token = torch.randn(1, 1, 32).half()
                layer(token, cache_params=cache)
                layer(torch.randn(1, 2, 32).half(), cache_params=cache)
                with patch.object(cache, "is_recording_past", return_value=True):
                    layer(token, cache_params=cache)
                subhook = layer.in_proj_qkv.register_forward_hook(lambda *_: None)
                try:
                    layer(token, cache_params=cache)
                finally:
                    subhook.remove()
                self.assertEqual(decode.calls, 1)
                self.assertEqual(len(layer_hooks), 4)
                self.assertIsNot(packages[0], layer)
                self.assertTrue(all(a is b for a, b in zip(original, layer.parameters())))
                self.assertFalse(hasattr(layer, "_metal_in_proj"))
            finally:
                undo()
                handle.remove()
        self.assertNotIn("forward", vars(layer))

    def test_failed_step_never_retries_its_mutable_cache(self):
        layer, cache = self._layer()
        decode = gdn_decode.Decode(gdn_decode.layers_for(layer, "cpu"), Path("/fixture"), "revision", device="cpu")
        native = Mock(side_effect=RuntimeError("after modifying live state"))
        kernel = SimpleNamespace(supports=lambda *_: True, gated_delta_net_step=native)
        with torch.inference_mode(), patch.object(gdn_decode, "_load", return_value=kernel):
            token = torch.ones(1, 1, 32).half()
            layer(token.repeat(1, 3, 1), cache_params=cache)
            undo = decode.install(layer)
            try:
                with self.assertRaisesRegex(RuntimeError, "modifying live state"):
                    layer(token, cache_params=cache)
                layer(token, cache_params=cache)
                native.assert_called_once()
            finally:
                undo()
