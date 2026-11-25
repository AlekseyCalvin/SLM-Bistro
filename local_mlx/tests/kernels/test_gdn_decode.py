"""CPU regressions for the installed GDN step's compatibility and reversibility."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

import torch

from bistro_local.kernels import gdn_decode


class GDNDecodeTests(TestCase):
    def _model(self):
        from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForCausalLM, Qwen3_5TextConfig

        config = Qwen3_5TextConfig(hidden_size=32, vocab_size=37, intermediate_size=64,
                                   num_hidden_layers=3,
                                   layer_types=["linear_attention", "linear_attention", "full_attention"],
                                   num_attention_heads=2, num_key_value_heads=1, head_dim=16,
                                   linear_num_key_heads=1, linear_num_value_heads=2, linear_key_head_dim=16,
                                   linear_value_head_dim=16, linear_conv_kernel_dim=4)
        return Qwen3_5ForCausalLM(config).half().eval()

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
            undo = decode.deploy(layer)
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
                layer.in_proj_z.weight.add_(.5)
                layer(token, cache_params=cache)
                self.assertEqual(decode.calls, 1)
                self.assertEqual(len(layer_hooks), 5)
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
            undo = decode.deploy(layer)
            try:
                with self.assertRaisesRegex(RuntimeError, "modifying live state"):
                    layer(token, cache_params=cache)
                layer(token, cache_params=cache)
                native.assert_called_once()
            finally:
                undo()

    def test_bank_preserves_identity_and_roundtrips_both_safetensors_exports(self):
        from safetensors.torch import load_file, save_file

        model = self._model()
        layers = gdn_decode.layers_for(model, "cpu")
        decode = gdn_decode.Decode(layers, Path("/fixture"), "revision", device="cpu")
        originals = dict(model.named_parameters())
        before = {name: p.detach().clone() for name, p in originals.items()}
        old_storages = [{w.untyped_storage().data_ptr() for w in gdn_decode._projections(layer)}
                        for layer, _ in layers]
        undo = decode.deploy(model)
        try:
            self.assertEqual(decode.aliased_bytes, decode.weight_bytes)
            self.assertEqual(decode.resident_bytes, 2 * len(layers) * layers[0][0].num_v_heads * 4)
            self.assertEqual(dict(model.named_parameters()).keys(), originals.keys())
            for name, weight in model.named_parameters():
                self.assertIs(weight, originals[name])
                self.assertTrue(torch.equal(weight, before[name]))
            for (layer, _), previous in zip(layers, old_storages):
                bank = {w.untyped_storage().data_ptr() for w in gdn_decode._projections(layer)}
                self.assertEqual(len(bank), 1)
                self.assertTrue(bank.isdisjoint(previous))
            with TemporaryDirectory() as temp:
                file = str(Path(temp) / "projection.safetensors")
                projection = {name: p for name, p in model.state_dict().items() if ".in_proj_" in name}
                save_file(projection, file)
                for name, weight in load_file(file).items():
                    self.assertTrue(torch.equal(weight, before[name]))
                model.save_pretrained(temp)
                reloaded = type(model).from_pretrained(temp, dtype=torch.float16)
                for name, weight in reloaded.named_parameters():
                    self.assertTrue(torch.equal(weight, before[name]))
        finally:
            undo()
        for layer, _ in layers:
            self.assertEqual(len({w.untyped_storage().data_ptr() for w in gdn_decode._projections(layer)}), 4)
        self.assertEqual(decode.resident_bytes, 0)

    def test_projection_view_keeps_a_reported_private_bank(self):
        layer, _ = self._layer()
        w = layer.in_proj_qkv.weight
        with torch.no_grad():
            original_storage = torch.cat((w[:1], w))
            w.data = original_storage[1:]
        decode = gdn_decode.Decode(gdn_decode.layers_for(layer, "cpu"), Path("/fixture"), "revision", device="cpu")
        undo = decode.deploy(layer)
        try:
            self.assertEqual(decode.aliased_bytes, 0)
            self.assertEqual(decode.resident_bytes, decode.weight_bytes + layer.num_v_heads * 8)
            self.assertTrue(w.is_set_to(original_storage[1:]))
        finally:
            undo()

    def test_real_capture_and_edit_hooks_make_all_layers_exact(self):
        from transformers.cache_utils import DynamicCache
        from bistro.interp.hooks import SITES, HookSet, add_edit_hook

        model = self._model()
        for p in model.parameters():
            self.assertFalse(torch.is_inference(p))
        layers = gdn_decode.layers_for(model, "cpu")
        original = {layer.layer_idx: layer.forward for layer, _ in layers}
        seen = []

        def native(proxy, hidden, cache):
            seen.append(proxy.layer_idx)
            return original[proxy.layer_idx](hidden, cache_params=cache) + 1

        kernel = SimpleNamespace(supports=lambda *_: True, gated_delta_net_step=native)

        def run(site):
            activations = []
            with HookSet() as hooks, torch.inference_mode():
                cache = DynamicCache(config=model.config)
                model(torch.tensor([[1, 2, 3]]), past_key_values=cache)
                if site:
                    def probe(h):
                        activations.append(h.detach().clone())
                        return h + 0.125
                    add_edit_hook(model, 2, site, probe, hooks)
                result = model(torch.tensor([[4]]), past_key_values=cache).logits
            return result, activations

        expected = {site: run(site) for site in SITES}
        decode = gdn_decode.Decode(layers, Path("/fixture"), "revision", device="cpu")
        with patch.object(gdn_decode, "_load", return_value=kernel):
            undo = decode.deploy(model)
            try:
                for site, (left, taps) in expected.items():
                    right, actual = run(site)
                    self.assertTrue(torch.equal(left, right), site)
                    self.assertTrue(torch.equal(taps[0], actual[0]), site)
                self.assertEqual(seen, [])
                run(None)
                self.assertEqual(seen, [0, 1])
            finally:
                undo()
