"""KV planning, bit layouts, exact paging and cache protocol regression tests."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from bistro_local import kv_formats, paths
from bistro_local.engine.execution import KVSettings
from bistro_local.engine.kv_geometry import layout, model_from_config
from bistro_local.engine.kv_store import prefix_keys
from bistro_local.engine.launch_plan import _cache_policy, cache_projection


SPARK = dict(
    family="spark2_5", layers=28, heads=8, kv_heads=2, head_dim=256, dtype_stored="bfloat16",
    config=dict(layer_types=["sliding_attention", "sliding_attention", "sliding_attention", "full_attention"] * 7,
                sliding_window=512, max_position_embeddings=1048576),
)


class GeometryTests(TestCase):
    def test_million_token_limit_does_not_change_startup_charge(self):
        opts = KVSettings(format="full")
        rows = []
        for tokens in (32768, 1048576):
            kv, safe, spill = _cache_policy(SPARK, "torch-cpu", "keep", tokens, opts, {"budget_bytes": 6 << 30},
                                           {"bytes": 3200000000}, 134217728, {}, None, 0)
            rows.append(kv)
        small, large = rows
        self.assertEqual(small["peak_bytes"], large["peak_bytes"])
        self.assertEqual(large["peak_bytes"], 80740352)
        self.assertEqual(large["growth_k_bytes_per_1k"], 7340032)
        self.assertEqual(large["growth_v_bytes_per_1k"], 7340032)
        self.assertEqual(large["projection"][-1]["key_bytes"] * 2, 15054405632)
        self.assertGreater(large["projection"][-1]["disk_bytes"], 10 << 30)

    def test_packed_layout_protects_attention_ordinals_and_saturates_sliding(self):
        spec = KVSettings(format="torch-affine-k8-v3", start=0, boundary_layers=2)
        g = layout(SPARK, "torch-cpu", 2, spec)
        self.assertEqual([l.index for l in g.layers if l.format == "full"], [0, 1, 26, 27])
        self.assertEqual(g.sizes(32768)["sliding_bytes"], g.sizes(65536)["sliding_bytes"])
        packed = g.layers[3].packed
        self.assertEqual(packed, (544, 224))

    def test_cross_attention_is_fixed_over_decoder_growth(self):
        cfg = dict(model_type="t5", d_model=64, num_heads=4, d_kv=16, num_decoder_layers=3)
        model = model_from_config(cfg) | {"dtype_stored": "bfloat16"}
        a = cache_projection(model, "torch-cpu", "keep", 200, KVSettings(), 300)
        b = cache_projection(model, "torch-cpu", "keep", 300, KVSettings(), 300)
        self.assertEqual(a["cross_key_bytes"], 115200)
        self.assertEqual(a["cross_key_bytes"], b["cross_key_bytes"])
        self.assertEqual(b["bytes"] - a["bytes"], 76800)

    def test_prefix_keys_match_only_until_an_edit(self):
        ids = list(range(1024))
        shifted = ids[:513] + [1] + ids[514:]
        a, b = list(prefix_keys("model", ids)), list(prefix_keys("model", shifted))
        self.assertEqual(a[:2], b[:2])
        self.assertNotEqual(a[2:], b[2:])
        self.assertNotEqual(a, list(prefix_keys("another checkpoint", ids)))


class TorchCacheTests(TestCase):
    def test_interpretability_neither_reads_nor_replaces_the_unsteered_prefix(self):
        from transformers import LlamaConfig, LlamaForCausalLM
        from bistro.interp.hooks import add_edit_hook
        from bistro_local.engine.torch_cache import acquire, save

        cfg = LlamaConfig(vocab_size=32, hidden_size=16, intermediate_size=32, num_attention_heads=2,
                          num_key_value_heads=1, num_hidden_layers=1)
        model = LlamaForCausalLM(cfg).eval()
        kv = KVSettings(format="full", hot_mb=4, cold_gb=0, reuse=True).describe()
        prefix = object()
        bundle = SimpleNamespace(model=model, config=cfg, runtime="torch · cpu",
                                 _engine_kv=kv, _engine_prefix=prefix)
        with add_edit_hook(model, 0, "resid_post", lambda h: h), patch.object(paths, "settings", return_value={}):
            kwargs = {}
            self.assertEqual(acquire(bundle, [1, 2, 3], None, kwargs), 0)
            self.assertIs(bundle._engine_prefix, prefix)
            result = SimpleNamespace(past_key_values=kwargs["past_key_values"], sequences=object())
            save(bundle, [1, 2, 3], result, 1 << 20)
            self.assertIs(bundle._engine_prefix, prefix)

    def test_packed_bytes_match_registry(self):
        import torch
        from bistro_local.engine.torch_kv_codec import decode, encode

        x = torch.randn((1, 2, 13, 192), dtype=torch.bfloat16)
        for mode in ("torch-affine-k8-v2", "torch-affine-k16-v3", "turbo-k8-v3", "turbo-k16-v4"):
            fmt = kv_formats.get(mode)
            for i, bits in enumerate((fmt.k_bits, fmt.v_bits)):
                turbo = i == 1 and fmt.codec == "turbo"
                parts = encode(x, bits, 64, turbo=turbo)
                y = decode(parts, x.shape[-1], bits, 64, turbo=turbo)
                self.assertEqual(x.shape, y.shape)
                self.assertTrue(torch.isfinite(y).all())
                self.assertEqual(sum(t.numel() * t.element_size() for t in parts) // x.shape[-2],
                                 fmt.parts(2, 192, 192)[i])
                if bits == 16:
                    self.assertTrue(torch.equal(x, y))

    def test_exact_disk_spill_and_prefix_restore_preserve_greedy_tokens(self):
        import torch
        from transformers import LlamaConfig, LlamaForCausalLM
        from bistro_local.engine.torch_cache import acquire, close, save

        torch.set_num_threads(1)
        torch.manual_seed(42)
        config = LlamaConfig(vocab_size=128, hidden_size=32, intermediate_size=64,
                             num_attention_heads=4, num_key_value_heads=2, num_hidden_layers=2,
                             bos_token_id=1, eos_token_id=None, pad_token_id=0)
        model = LlamaForCausalLM(config).eval()
        ids = torch.randint(8, 127, (1, 531))
        kv = dict(format="full", start=0, group=64, window=0, reuse=True, cold_gb=.02,
                  disk=True, resident_tokens=256, boundary_layers=0)
        bundle = SimpleNamespace(model=model, config=config, runtime="torch · cpu",
                                 _engine_kv=kv, _engine_cache_sig="fixed-model")
        opts = dict(max_new_tokens=5, do_sample=False)
        with TemporaryDirectory() as root, patch.object(paths, "FAST", Path(root)), patch.object(paths, "keep_free", lambda: 0):
            with torch.inference_mode():
                baseline = model.generate(ids, **opts)
                kw = dict(opts)
                self.assertEqual(acquire(bundle, ids[0].tolist(), None, kw), 0)
                result = model.generate(ids, **kw)
                self.assertTrue(torch.equal(baseline, result.sequences))
                save(bundle, ids[0].tolist(), result, 0)
                usage = close(kw["past_key_values"])
                self.assertGreater(usage["kv_ssd_read_bytes"], 0)
                self.assertGreater(usage["kv_ssd_written_bytes"], 0)
                shifted = torch.cat((ids[:, :515], torch.full((1, 36), 5)), -1)
                kw = dict(opts)
                self.assertEqual(acquire(bundle, shifted[0].tolist(), None, kw), 512)
                warm = model.generate(shifted, **kw)
                self.assertTrue(torch.equal(model.generate(shifted, **opts), warm.sequences))
                close(kw["past_key_values"])
            self.assertEqual(list((Path(root) / "kv-live").iterdir()), [])

    def test_sliding_cache_returns_only_visible_union_for_chunks(self):
        import torch
        from transformers.cache_utils import DynamicSlidingWindowLayer
        from bistro_local.engine.torch_paged import PagedLayer

        ours = PagedLayer(dict(start=0, k_bits=16, v_bits=16, codec="full", group=32), None, 8, sliding=True)
        oracle = DynamicSlidingWindowLayer(sliding_window=8)
        for n in (17, 1, 5, 19, 1):
            data = torch.randn(1, 2, n, 8)
            self.assertEqual(ours.get_mask_sizes(n), oracle.get_mask_sizes(n))
            result, expected = ours.update(data, data + 1), oracle.update(data, data + 1)
            self.assertTrue(all(torch.equal(x, y) for x, y in zip(result, expected)))

    def test_sliding_mistral_keeps_greedy_tokens_with_chunked_prefill(self):
        import torch
        from transformers import MistralConfig, MistralForCausalLM
        from bistro_local.engine.torch_cache import build

        torch.set_num_threads(1)
        torch.manual_seed(123)
        config = MistralConfig(vocab_size=128, hidden_size=32, intermediate_size=64, head_dim=8,
                               num_attention_heads=4, num_key_value_heads=2, num_hidden_layers=2,
                               sliding_window=16, bos_token_id=1, eos_token_id=None, pad_token_id=0)
        model = MistralForCausalLM(config).eval()
        ids = torch.randint(8, 127, (1, 60))
        bundle = SimpleNamespace(config=config, model=model, runtime="torch · cpu")
        policy = dict(format="full", disk=False, window=0, group=64, start=0)
        exact = build(bundle, policy, pages=True)
        self.assertTrue(all(layer.is_sliding for layer in exact.layers))
        with torch.inference_mode():
            options = dict(do_sample=False, max_new_tokens=6, prefill_chunk_size=7)
            baseline = model.generate(ids, **options)
            paged = model.generate(ids, past_key_values=exact, **options)
        self.assertTrue(torch.equal(baseline, paged))

    def test_sliding_verification_can_trim_rejected_tokens(self):
        import torch
        from transformers.cache_utils import DynamicSlidingWindowLayer
        from bistro_local.engine.torch_paged import PagedLayer

        actual = PagedLayer(dict(start=0, k_bits=16, v_bits=16, codec="full", group=32), None, 8, sliding=True)
        expected = DynamicSlidingWindowLayer(sliding_window=8)
        for layer in (actual, expected):
            layer.activate_past_recording()
        for n, rollback in ((12, 0), (7, -4), (3, -2), (1, 0)):
            data = torch.randn(1, 2, n, 8)
            self.assertTrue(all(torch.equal(a, b) for a, b in zip(actual.update(data, data), expected.update(data, data))))
            actual.crop(rollback)
            expected.crop(rollback)
            self.assertEqual(actual.get_seq_length(), expected.get_seq_length())

    def test_adapter_info_and_attach_through_engine_seam(self):
        import torch
        from peft import LoraConfig, PeftModel, get_peft_model
        from transformers import LlamaConfig, LlamaForCausalLM
        from bistro_local.engine.execution import _adapter_identity, _adapters
        from bistro_local.engine.host import adapter_info

        torch.manual_seed(23)
        config = LlamaConfig(vocab_size=128, hidden_size=32, intermediate_size=64,
                             num_attention_heads=4, num_key_value_heads=2, num_hidden_layers=1)
        base = LlamaForCausalLM(config).eval()
        adapter = get_peft_model(base, LoraConfig(r=2, lora_alpha=4, target_modules=["q_proj"]))
        with TemporaryDirectory() as tmp:
            adapter.save_pretrained(tmp)
            base = adapter.unload()
            self.assertEqual(adapter_info(tmp)["peft_type"], "LORA")
            bundle = SimpleNamespace(model=base, runtime="torch · cpu")
            _adapters(bundle, "torch", [{"path": tmp}], {})
            self.assertIsInstance(bundle.model, PeftModel)
            self.assertEqual(bundle._engine_adapter_paths, [tmp])
            self.assertTrue(_adapter_identity(bundle)["stamps"])
