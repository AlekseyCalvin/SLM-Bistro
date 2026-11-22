"""CPU-runnable tests for K2: Torch fused KV caches, Transformers Cache integration, attention.py, and UMFA loader."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import torch
from transformers import LlamaConfig, LlamaForCausalLM

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bistro_local import attention
from bistro_local.kernels import kv, mfa, torch_kv


class TestK2TorchAndMFA(unittest.TestCase):
    def test_attention_register_and_umfa_status(self):
        self.assertTrue(attention.register())
        from transformers import AttentionInterface
        for name in ("bistro", "umfa", "umfa_int8", "umfa_int4"):
            self.assertIn(name, AttentionInterface._global_mapping)
        st = mfa.status()
        self.assertIn("built", st)
        self.assertIn("loaded", st)

    def test_torch_kv_layers_roundtrip_and_crop(self):
        torch.manual_seed(0)
        for fmt_id in kv.format_ids("torch-mps"):
            layer = torch_kv.make_torch_cache_layer(fmt_id, None, layer_index=3, n_layers=8, settings={"boundary_layers": 2})
            k1 = torch.randn(1, 2, 16, 64)
            v1 = torch.randn(1, 2, 16, 64)
            kh, vh = layer.update(k1, v1)
            self.assertEqual(layer.get_seq_length(), 16)
            self.assertEqual(kh.shape[2], 16)
            self.assertGreater(layer.nbytes, 0)

            k2 = torch.randn(1, 2, 4, 64)
            v2 = torch.randn(1, 2, 4, 64)
            layer.update(k2, v2)
            self.assertEqual(layer.get_seq_length(), 20)

            q = torch.randn(1, 4, 4, 64)  # GQA 4 q_heads / 2 kv_heads
            out = layer.attend(q, is_causal=True)
            self.assertEqual(tuple(out.shape), (1, 4, 4, 64))
            self.assertTrue(torch.isfinite(out).all(), f"non-finite output for {fmt_id}")

            # Crop (trim / speculative rollback)
            layer.crop(16)
            self.assertEqual(layer.get_seq_length(), 16)

    def test_boundary_layer_protection(self):
        # Layers 0, 1, 6, 7 in an 8-layer model must be FP16 (k_bits=16, v_bits=16); interior layers compressed
        for idx in (0, 1, 6, 7):
            layer = torch_kv.make_torch_cache_layer("fused_int4", None, layer_index=idx, n_layers=8, settings={"boundary_layers": 2})
            self.assertEqual((layer.k_bits, layer.v_bits), (16, 16))
        for idx in (2, 3, 4, 5):
            layer = torch_kv.make_torch_cache_layer("fused_int4", None, layer_index=idx, n_layers=8, settings={"boundary_layers": 2})
            self.assertEqual((layer.k_bits, layer.v_bits), (4, 4))

    def test_end_to_end_tiny_llama_with_fused_caches(self):
        torch.manual_seed(42)
        attention.install()
        cfg = LlamaConfig(
            vocab_size=128, hidden_size=128, intermediate_size=256,
            num_hidden_layers=6, num_attention_heads=4, num_key_value_heads=2,
            head_dim=32, max_position_embeddings=256,
        )
        model = LlamaForCausalLM(cfg).eval()
        model.set_attn_implementation("bistro")
        prompt = torch.randint(0, 128, (1, 24))

        with torch.inference_mode():
            ref_out = model(prompt, use_cache=True)
            ref_next = model(prompt[:, -1:], past_key_values=ref_out.past_key_values, use_cache=True).logits

        for fmt_id in ("fused_k8v4", "fused_k16v4", "fused_int4", "fused_polar4", "fused_k8_polar4", "fused_qjl"):
            cache = torch_kv.make_torch_cache(fmt_id, model, settings={"boundary_layers": 1})
            with torch.inference_mode():
                # Chunked prefill (12 + 12), then 1-token decode
                model(prompt[:, :12], past_key_values=cache, use_cache=True)
                model(prompt[:, 12:], past_key_values=cache, use_cache=True)
                out_next = model(prompt[:, -1:], past_key_values=cache, use_cache=True).logits
            self.assertEqual(tuple(out_next.shape), tuple(ref_next.shape))
            self.assertTrue(torch.isfinite(out_next).all(), f"non-finite logits for {fmt_id}")
            self.assertEqual(cache.get_seq_length(), 25)
            if fmt_id in ("fused_k8v4", "fused_k16v4"):
                diff = float((out_next - ref_next).abs().max())
                self.assertLess(diff, 0.25, f"{fmt_id} drifted too far from fp32 ref: {diff}")

    def test_attention_tune_on_cpu_picks_valid_impl(self):
        torch.manual_seed(0)
        attention.install()
        cfg = LlamaConfig(
            vocab_size=128, hidden_size=64, intermediate_size=128,
            num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
            head_dim=16, max_position_embeddings=512,
        )
        model = LlamaForCausalLM(cfg).eval()
        rep = attention.tune(model, tok=None, key="test_tiny_llama_k2")
        self.assertIn(rep["chose"], ("bistro", "sdpa", "eager"))


if __name__ == "__main__":
    unittest.main()
