"""CPU tests for K4: every PEFT 0.21.2 adapter type (inspect, attach, mix, float32 delta, train hook)."""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import peft
import torch
import torch.nn as nn
from peft import PeftModel, TaskType, get_peft_model
from transformers import LlamaConfig, LlamaForCausalLM

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bistro_local import adapters
from bistro_local.train import methods as Mt


def _tiny_llama(seed: int = 0) -> LlamaForCausalLM:
    torch.manual_seed(seed)
    cfg = LlamaConfig(
        vocab_size=64, hidden_size=64, intermediate_size=128,
        num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
        head_dim=16, max_position_embeddings=128,
    )
    return LlamaForCausalLM(cfg).eval()


def _perturb_trainable(pm: nn.Module, scale: float = 0.05) -> None:
    """Give adapter parameters non-zero values so deltas are genuinely non-trivial."""
    g = torch.Generator().manual_seed(123)
    with torch.no_grad():
        for name, p in pm.named_parameters():
            if p.requires_grad and p.is_floating_point():
                p.add_(torch.randn(p.shape, generator=g, dtype=p.dtype) * scale)


class TestK4Adapters(unittest.TestCase):
    def test_every_installed_peft_type_is_covered(self):
        installed = {t.value for t in peft.PeftType}
        adapter_ids = {aid for _, aid in Mt.ADAPTERS}
        for pt in installed:
            self.assertIn(pt.lower(), adapter_ids, f"PEFT type {pt} missing from train.methods.ADAPTERS")
            self.assertIn(pt, adapters.PEFT_LABELS, f"PEFT type {pt} missing from adapters.PEFT_LABELS")
            self.assertIn(pt.lower(), Mt.ADAPTER_FW)
            self.assertIn(pt.lower(), Mt.ADAPTER_TORCH)
        # No banned UI words in labels
        for label, _ in Mt.ADAPTERS:
            self.assertNotIn("native", label.lower())
            self.assertNotIn("unavailable", label.lower())

    def test_inspect_is_host_safe(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            (d / "adapter_config.json").write_text(json.dumps({
                "peft_type": "LOHA", "r": 8, "alpha": 16,
                "target_modules": ["q_proj", "v_proj"],
                "base_model_name_or_path": "HuggingFaceTB/SmolLM2-135M",
            }))
            code = (
                "import sys; sys.path.insert(0, %r); "
                "from bistro_local import adapters; "
                "info = adapters.inspect(%r); "
                "bad = [m for m in ('torch', 'mlx', 'peft', 'transformers') if m in sys.modules]; "
                "assert not bad, f'heavy modules loaded: {bad}'; "
                "assert info['type'] == 'loha' and info['rank'] == 8 and info['mergeable'] is True; "
                "print('INSPECT_HOST_SAFE_OK')" % (str(ROOT), str(d))
            )
            res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
            self.assertIn("INSPECT_HOST_SAFE_OK", res.stdout)

    def test_build_save_inspect_attach_and_delta_across_peft_types(self):
        """Test 35+ PEFT types: build config -> attach -> perturb -> save -> inspect ->
        re-attach on torch -> verify exact float32 CPU delta matches PeftModel forward."""
        targets = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
        x = torch.randint(0, 64, (1, 10))

        # Core weight-delta PEFT types that support save_pretrained -> from_pretrained -> merge_and_unload
        weight_delta_cases = [
            ("lora", {"lora_r": 4, "lora_alpha": 8}),
            ("dora", {"lora_r": 4, "lora_alpha": 8}),
            ("lora", {"lora_r": 4, "lora_alpha": 8, "rslora": True}),
            ("lora", {"lora_r": 4, "lora_alpha": 8, "lora_init": "gaussian"}),
            ("lora", {"lora_r": 4, "lora_alpha": 8, "lora_init": "pissa"}),
            ("lora", {"lora_r": 4, "lora_alpha": 8, "lora_init": "olora"}),
            ("adalora", {"lora_r": 4, "lora_alpha": 8, "max_steps": 20}),
            ("loha", {"lora_r": 4, "lora_alpha": 8}),
            ("lokr", {"lora_r": 4, "lora_alpha": 8}),
            ("oft", {"peft_block_size": 8}),
            ("boft", {"peft_block_size": 8}),
            ("ia3", {}),
            ("vera", {"lora_r": 4}),
            ("pvera", {"lora_r": 4}),
            ("fourierft", {"peft_n_frequency": 32}),
            ("waveft", {"peft_n_frequency": 32}),
            ("ln_tuning", {}),
            ("hra", {"lora_r": 4}),
            ("miss", {"lora_r": 4}),
            ("c3a", {"peft_block_size": 8}),
            ("randlora", {"lora_r": 4}),
            ("road", {"peft_block_size": 8}),
            ("shira", {"lora_r": 4}),
            ("hira", {"lora_r": 4}),
            ("trainable_tokens", {}),
            ("glora", {"lora_r": 4}),
            ("vblora", {"lora_r": 4}),
            ("unilora", {"lora_r": 4}),
            ("delora", {"lora_r": 4, "lora_alpha": 8}),
            ("gralora", {"lora_r": 4, "lora_alpha": 8}),
            ("tinylora", {"lora_r": 4}),
            ("psoft", {"lora_r": 4, "lora_alpha": 8}),
            ("peanut", {"lora_r": 4}),
            ("osf", {"lora_r": 4}),
            ("adamss", {"lora_r": 4}),
            ("deft", {"lora_r": 4}),
            ("supertuning", {"lora_r": 4}),
        ]

        # Exact-delta parity check subset (mirrors MLX float32 delta merge path)
        delta_verify_set = {
            "lora", "dora", "loha", "lokr", "oft", "boft", "ia3", "adalora",
            "vera", "fourierft", "ln_tuning", "hra", "miss", "c3a", "randlora",
            "shira", "trainable_tokens", "road", "unilora",
        }

        with tempfile.TemporaryDirectory() as td:
            for idx, (aid, extra_spec) in enumerate(weight_delta_cases):
                base = _tiny_llama(seed=10)
                spec = {"adapter": aid, "lora_r": 4, "lora_alpha": 8, "lora_dropout": 0.0, **extra_spec}
                pcfg = Mt.build_torch_peft_config(aid, base, spec, task_type=TaskType.CAUSAL_LM, target_modules=targets)
                pm = get_peft_model(base, pcfg)
                _perturb_trainable(pm, scale=0.05)
                pm.eval()
                with torch.no_grad():
                    ref_logits = pm(x).logits.float()

                ad_dir = Path(td) / f"ad_{idx}_{aid}"
                pm.save_pretrained(str(ad_dir))

                info = adapters.inspect(str(ad_dir))
                for k in ("type", "rank", "alpha", "targets", "base_model", "mergeable", "label", "mlx_mode"):
                    self.assertIn(k, info)
                self.assertTrue(info["mergeable"], f"{aid} should be mergeable")

                # Re-attach on fresh base via adapters.attach(..., backend="torch")
                fresh = _tiny_llama(seed=10)
                attached, rec = adapters.attach(fresh, "torch-cpu", str(ad_dir), merge=True)
                self.assertTrue(rec["merged"])
                with torch.no_grad():
                    got_logits = attached(x).logits.float()
                max_err = float((got_logits - ref_logits).abs().max())
                self.assertLess(max_err, 5e-4, f"Torch re-attach mismatch for {aid} ({extra_spec}): {max_err}")

                # Verify lightweight CPU mirror delta extraction (used by MLX float32 merge)
                if aid in delta_verify_set and not extra_spec.get("lora_init"):
                    fresh2 = _tiny_llama(seed=10)
                    mods = dict(fresh2.named_modules())
                    sd = adapters._load_adapter_tensors_cpu(ad_dir)
                    avail = [p for p, m in mods.items() if p and hasattr(m, "weight")]
                    touched = adapters._resolve_touched_paths(ad_dir, list(sd.keys()), avail)
                    bw = {}
                    for p in touched:
                        m = mods.get(p)
                        if m is not None and hasattr(m, "weight"):
                            kind = "embedding" if isinstance(m, nn.Embedding) else ("linear" if isinstance(m, nn.Linear) else "norm")
                            b = m.bias.detach().float().clone() if getattr(m, "bias", None) is not None else None
                            bw[p] = (m.weight.detach().float().clone(), b, kind)
                    deltas = adapters.compute_peft_deltas_cpu(ad_dir, bw)
                    with torch.no_grad():
                        for p, (dw, db) in deltas.items():
                            mods[p].weight.add_(dw)
                            if db is not None and getattr(mods[p], "bias", None) is not None:
                                mods[p].bias.add_(db)
                        delta_logits = fresh2(x).logits.float()
                    d_err = float((delta_logits - ref_logits).abs().max())
                    self.assertLess(d_err, 5e-4, f"CPU mirror delta mismatch for {aid}: {d_err}")

    def test_prompt_learning_types_torch_ok_and_mlx_guided(self):
        x = torch.randint(0, 64, (1, 8))
        with tempfile.TemporaryDirectory() as td:
            for aid in ("prompt_tuning", "prefix_tuning", "p_tuning", "cpt", "cartridge"):
                base = _tiny_llama(seed=5)
                spec = {"adapter": aid, "num_virtual_tokens": 4}
                pcfg = Mt.build_torch_peft_config(aid, base, spec, task_type=TaskType.CAUSAL_LM)
                pm = get_peft_model(base, pcfg).eval()
                with torch.no_grad():
                    y = pm(x).logits
                self.assertTrue(torch.isfinite(y).all())
                ad_dir = Path(td) / aid
                pm.save_pretrained(str(ad_dir))

                info = adapters.inspect(str(ad_dir))
                self.assertFalse(info["mergeable"])
                self.assertEqual(info["mlx_mode"], "torch_only")
                self.assertNotIn("native", info["note"].lower())
                self.assertNotIn("unavailable", info["note"].lower())

                # Attaches cleanly on torch
                fresh = _tiny_llama(seed=5)
                attached, rec = adapters.attach(fresh, "torch-cpu", str(ad_dir), merge=False)
                self.assertFalse(rec["merged"])
                with torch.no_grad():
                    self.assertTrue(torch.isfinite(attached(x).logits).all())

                # Refuses cleanly on MLX with Torch guidance
                with self.assertRaises(ValueError) as ctx:
                    adapters.attach(object(), "mlx", str(ad_dir))
                self.assertIn("Torch", str(ctx.exception))
                self.assertNotIn("unavailable", str(ctx.exception).lower())

    def test_multi_adapter_mixing_lora_and_cross_type(self):
        targets = ["q_proj", "v_proj"]
        x = torch.randint(0, 64, (1, 8))
        with tempfile.TemporaryDirectory() as td:
            # 1. Two LoRA adapters via PEFT add_weighted_adapter
            dirs_lora = []
            for s in (1, 2):
                m = _tiny_llama(seed=0)
                pm = get_peft_model(m, Mt.build_torch_peft_config("lora", m, {"lora_r": 4, "lora_alpha": 8}, target_modules=targets))
                _perturb_trainable(pm, scale=0.04 * s)
                d = Path(td) / f"lora_{s}"
                pm.save_pretrained(str(d))
                dirs_lora.append(str(d))
            mixed, rec = adapters.attach(
                _tiny_llama(seed=0), "torch-cpu",
                [{"path": dirs_lora[0], "weight": 0.6}, {"path": dirs_lora[1], "weight": 0.4}],
                method="linear", merge=True,
            )
            self.assertTrue(rec["merged"])
            with torch.no_grad():
                self.assertTrue(torch.isfinite(mixed(x).logits).all())

            # 2. Cross-type mix: LoHa + OFT + IA³ via exact float32 delta mix
            cross = []
            for aid in ("loha", "oft", "ia3"):
                m = _tiny_llama(seed=0)
                pm = get_peft_model(m, Mt.build_torch_peft_config(aid, m, {"lora_r": 4, "peft_block_size": 8}, target_modules=targets))
                _perturb_trainable(pm, scale=0.04)
                d = Path(td) / f"cross_{aid}"
                pm.save_pretrained(str(d))
                cross.append({"path": str(d), "weight": 0.5})
            mixed2, rec2 = adapters.attach(_tiny_llama(seed=0), "torch-cpu", cross, method="linear", merge=True)
            self.assertTrue(rec2["merged"])
            self.assertEqual(rec2["method"], "delta_mix")
            with torch.no_grad():
                self.assertTrue(torch.isfinite(mixed2(x).logits).all())

    def test_torch_trainer_adapter_hook(self):
        from bistro import trainer as T
        from peft import LoraConfig

        orig = getattr(T._safe_get_peft_model, "_bistro_orig", T._safe_get_peft_model)
        try:
            Mt.install_torch_adapter_hook({"adapter": "loha", "lora_r": 4, "lora_alpha": 8})
            m = _tiny_llama(seed=0)
            dummy_lora = LoraConfig(r=4, lora_alpha=8, target_modules=["q_proj", "v_proj"], task_type=TaskType.CAUSAL_LM)
            pm = T._safe_get_peft_model(m, dummy_lora)
            self.assertEqual(pm.peft_config["default"].peft_type.value, "LOHA")
        finally:
            T._safe_get_peft_model = orig


if __name__ == "__main__":
    unittest.main()
