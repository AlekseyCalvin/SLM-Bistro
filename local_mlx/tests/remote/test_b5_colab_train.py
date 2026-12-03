"""CPU unit tests for B5 (Colab CUDA training optimizations & capped driver)."""
from __future__ import annotations

import copy
import json
import os
import subprocess
import sys
import tarfile
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

import torch
import torch.nn as nn
import torch.nn.functional as F

from bistro_local import remote_env
from bistro_local.train import cuda_opt, finish, memory, remote, spec as train_spec


class _StdRMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.variance_epsilon = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        v = x.float().pow(2).mean(-1, keepdim=True)
        return (x.float() * torch.rsqrt(v + self.variance_epsilon)).to(x.dtype) * self.weight


class _GemmaRMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(dim))
        self.eps = eps

    def _norm(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self._norm(x.float())
        out = out * (1.0 + self.weight.float())
        return out.type_as(x)


class _Qwen3_5RMSNormGated(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.variance_epsilon = eps
        self.activation = "silu"

    def forward(self, hidden_states: torch.Tensor, gate: torch.Tensor | None = None) -> torch.Tensor:
        v = hidden_states.float().pow(2).mean(-1, keepdim=True)
        out = (hidden_states.float() * torch.rsqrt(v + self.variance_epsilon) * self.weight.float()).to(hidden_states.dtype)
        if gate is not None:
            out = out * F.silu(gate)
        return out


class _GatedMLP(nn.Module):
    def __init__(self, dim: int, inter: int, act: str = "silu"):
        super().__init__()
        self.gate_proj = nn.Linear(dim, inter, bias=False)
        self.up_proj = nn.Linear(dim, inter, bias=False)
        self.down_proj = nn.Linear(inter, dim, bias=False)
        self.act_fn = nn.SiLU() if act == "silu" else nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))


class _FakeLoRALinear(nn.Module):
    """Minimal LoRA wrapper over an nn.Linear to prove patched MLP forward hits PEFT wrappers."""
    def __init__(self, base: nn.Linear, r: int = 2):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.lora_a = nn.Parameter(torch.randn(r, base.in_features) * 0.05)
        self.lora_b = nn.Parameter(torch.randn(base.out_features, r) * 0.05)
        self.called = 0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self.called += 1
        return self.base(x) + F.linear(F.linear(x, self.lora_a), self.lora_b)


def _ref_rotate_half(x: torch.Tensor) -> torch.Tensor:
    d = x.shape[-1] // 2
    return torch.cat((-x[..., d:], x[..., :d]), dim=-1)


def _ref_rope(q, k, cos, sin, position_ids=None, unsqueeze_dim=1):
    if isinstance(position_ids, int):
        unsqueeze_dim = position_ids
    cos_u = cos.unsqueeze(unsqueeze_dim)
    sin_u = sin.unsqueeze(unsqueeze_dim)
    dims = cos.shape[-1]
    if dims < q.shape[-1]:
        q_rot = (q[..., :dims] * cos_u) + (_ref_rotate_half(q[..., :dims]) * sin_u)
        k_rot = (k[..., :dims] * cos_u) + (_ref_rotate_half(k[..., :dims]) * sin_u)
        return torch.cat((q_rot, q[..., dims:]), dim=-1), torch.cat((k_rot, k[..., dims:]), dim=-1)
    return (q * cos_u) + (_ref_rotate_half(q) * sin_u), (k * cos_u) + (_ref_rotate_half(k) * sin_u)


def _make_stub_hub_loader(calls: list[str]):
    class _StubLigerRMS(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x, w, eps, offset, casting_mode, in_place, row_mode):
            calls.append(f"liger_rms:{casting_mode}:{offset}")
            with torch.enable_grad():
                xf = x.detach().float().requires_grad_(x.requires_grad)
                wf = w.detach().float().requires_grad_(w.requires_grad)
                v = xf.pow(2).mean(-1, keepdim=True)
                inv = torch.rsqrt(v + eps)
                if casting_mode == "gemma":
                    y = (xf * inv * (wf + offset)).to(x.dtype)
                else:
                    y = (xf * inv).to(x.dtype) * (wf + offset).to(x.dtype)
            ctx.save_for_backward(x, w)
            ctx.meta = (eps, offset, casting_mode)
            return y.detach()

        @staticmethod
        def backward(ctx, grad_out):
            x, w = ctx.saved_tensors
            eps, offset, casting_mode = ctx.meta
            with torch.enable_grad():
                xf = x.detach().float().requires_grad_(True)
                wf = w.detach().float().requires_grad_(True)
                v = xf.pow(2).mean(-1, keepdim=True)
                inv = torch.rsqrt(v + eps)
                if casting_mode == "gemma":
                    y = (xf * inv * (wf + offset)).to(x.dtype)
                else:
                    y = (xf * inv).to(x.dtype) * (wf + offset).to(x.dtype)
                gx, gw = torch.autograd.grad(y, (xf, wf), grad_out, allow_unused=True)
            return (
                gx.to(x.dtype) if gx is not None else None,
                gw.to(w.dtype) if gw is not None else None,
                None, None, None, None, None,
            )

    class _StubSiLUMul:
        @staticmethod
        def apply(g, u):
            calls.append("liger_swiglu")
            return F.silu(g) * u

    class _StubGELUMul:
        @staticmethod
        def apply(g, u):
            calls.append("liger_geglu")
            return F.gelu(g) * u

    def _stub_liger_rope(q, k, cos, sin, unsqueeze_dim=1):
        calls.append("liger_rope")
        return _ref_rope(q, k, cos, sin, unsqueeze_dim=unsqueeze_dim)

    def _stub_liger_loss(
        logits=None, labels=None, vocab_size=0, num_items_in_batch=None,
        ignore_index=-100, shift_labels=None, hidden_states=None,
        lm_head_weight=None, lm_head_bias=None, hidden_size=None,
        final_logit_softcapping=None, **kwargs,
    ):
        calls.append("liger_ce")
        if shift_labels is None:
            pad = F.pad(labels, (0, 1), value=ignore_index)
            shift_labels = pad[..., 1:].contiguous()
        h = hidden_states.view(-1, hidden_size)
        lg = F.linear(h, lm_head_weight, lm_head_bias).float()
        if final_logit_softcapping is not None:
            lg = torch.tanh(lg / final_logit_softcapping) * final_logit_softcapping
        if num_items_in_batch is not None:
            return F.cross_entropy(lg, shift_labels.view(-1), ignore_index=ignore_index, reduction="sum") / num_items_in_batch
        return F.cross_entropy(lg, shift_labels.view(-1), ignore_index=ignore_index, reduction="mean")

    def _stub_chunk_gdn(q, k, v, g, beta, cu_seqlens=None, **kw):
        calls.append(f"fla_chunk_gdn:cu={cu_seqlens is not None}")
        return q + v, None

    def _stub_rms_norm_gated(x, gate, weight, bias, activation, residual=None, eps=1e-6, **kw):
        calls.append(f"fla_rmsnorm_gated:{activation}")
        v = x.float().pow(2).mean(-1, keepdim=True)
        y = (x.float() * torch.rsqrt(v + eps) * weight.float()).to(x.dtype)
        return y * F.silu(gate) if gate is not None else y

    def _stub_conv1d_fn(x, weight, bias=None, activation=None, seq_idx=None):
        calls.append(f"causal_conv1d:seq={seq_idx is not None}")
        return x * 2.0

    liger_mod = types.SimpleNamespace(
        rms_norm=types.SimpleNamespace(LigerRMSNormFunction=_StubLigerRMS),
        swiglu=types.SimpleNamespace(LigerSiLUMulFunction=_StubSiLUMul),
        geglu=types.SimpleNamespace(LigerGELUMulFunction=_StubGELUMul),
        liger_rotary_pos_emb=_stub_liger_rope,
        LigerForCausalLMLoss=_stub_liger_loss,
    )
    fla_mod = types.SimpleNamespace(
        chunk_gated_delta_rule=_stub_chunk_gdn,
        modules=types.SimpleNamespace(
            fused_norm_gate=types.SimpleNamespace(rms_norm_gated=_stub_rms_norm_gated)
        ),
    )
    conv_mod = types.SimpleNamespace(causal_conv1d_fn=_stub_conv1d_fn)

    def loader(repo: str, rev: int):
        if repo == "kernels-community/liger-kernels":
            return liger_mod
        if repo == "kernels-community/fla":
            return fla_mod
        if repo == "kernels-community/causal-conv1d":
            return conv_mod
        raise KeyError(repo)

    return loader


class B5PlanAndEnvTests(unittest.TestCase):
    def test_t4_plan_uses_fp16_bnb_nf4_hub_kernels_and_no_tf32(self):
        plan = cuda_opt.plan_cuda_training(
            {"adapter": "qlora4", "precision": "auto", "optimizer": "adamw", "grad_checkpoint": True},
            capability=(7, 5),
            vram_gb=14.56,
            bf16_supported=False,
            installed={"kernels": True, "bitsandbytes": True, "flash_attn": False, "unsloth": False},
            device_name="Tesla T4",
        )
        self.assertEqual(plan["backend"], "hub_kernels")
        self.assertEqual(plan["precision"], "float16")
        self.assertEqual(plan["compute_dtype"], "float16")
        self.assertEqual(plan["quantization"], "bitsandbytes_nf4")
        self.assertEqual(plan["attn_implementation"], "sdpa")
        self.assertFalse(plan["tf32"])
        self.assertEqual(plan["optimizer_mode"], "fused_adamw")
        self.assertTrue(plan["low_cpu_mem_usage"])
        self.assertEqual(plan["device_map"], {"": 0})
        self.assertTrue(plan["hub_ops"]["liger_rmsnorm"])
        self.assertTrue(plan["hub_ops"]["liger_mlp"])

    def test_t4_plan_downgrades_requested_bf16_and_selects_faturing_when_installed(self):
        plan = cuda_opt.plan_cuda_training(
            {"adapter": "lora", "precision": "bfloat16", "optimizer": "adamw"},
            capability=(7, 5),
            vram_gb=14.56,
            bf16_supported=False,
            installed={"kernels": True, "bitsandbytes": True, "flash_attn": True, "unsloth": False},
            device_name="Tesla T4",
        )
        self.assertEqual(plan["precision"], "float16")
        self.assertIn("downgraded", plan["precision_note"])
        self.assertEqual(plan["attn_implementation"], "fa_turing")

    def test_l4_plan_uses_bf16_flash_attn2_tf32_and_paged_opt_for_full_ft(self):
        plan = cuda_opt.plan_cuda_training(
            {"adapter": "full", "precision": "auto", "optimizer": "adamw"},
            capability=(8, 9),
            vram_gb=22.5,
            bf16_supported=True,
            installed={"kernels": True, "bitsandbytes": True, "flash_attn": False, "unsloth": False},
            device_name="NVIDIA L4",
        )
        self.assertEqual(plan["precision"], "bfloat16")
        self.assertEqual(plan["attn_implementation"], "kernels-community/flash-attn2")
        self.assertTrue(plan["tf32"])
        self.assertEqual(plan["optimizer_mode"], "paged_adamw_8bit")
        self.assertEqual(plan["quantization"], "none")

    def test_builtin_and_unsloth_strict_vs_fallback_plans(self):
        builtin = cuda_opt.plan_cuda_training(
            {"adapter": "qlora4", "cuda_train_backend": "builtin"},
            capability=(8, 9),
            vram_gb=22.5,
            bf16_supported=True,
            installed={"kernels": True, "bitsandbytes": True},
        )
        self.assertEqual(builtin["backend"], "builtin")
        self.assertEqual(builtin["attn_implementation"], "sdpa")
        self.assertFalse(builtin["tf32"])
        self.assertFalse(any(builtin["hub_ops"].values()))
        self.assertEqual(builtin["optimizer_mode"], "standard_adamw")
        self.assertEqual(builtin["quantization"], "bitsandbytes_nf4")

        fallback = cuda_opt.plan_cuda_training(
            {"adapter": "qlora4", "cuda_train_backend": "unsloth"},
            capability=(8, 9),
            vram_gb=22.5,
            bf16_supported=True,
            installed={"kernels": True, "bitsandbytes": True, "unsloth": False},
        )
        self.assertEqual(fallback["backend"], "hub_kernels")
        self.assertIn("fell back", fallback["backend_note"])

        strict = cuda_opt.plan_cuda_training(
            {"adapter": "qlora4", "cuda_train_backend": "unsloth", "cuda_train_strict": True},
            capability=(8, 9),
            vram_gb=22.5,
            bf16_supported=True,
            installed={"kernels": True, "bitsandbytes": True, "unsloth": False},
        )
        self.assertEqual(strict["backend"], "unsloth")
        self.assertTrue(strict["strict"])

    def test_custom_optimizer_not_overridden(self):
        plan = cuda_opt.plan_cuda_training(
            {"adapter": "lora", "optimizer": "muon"},
            capability=(8, 9),
            vram_gb=22.5,
            bf16_supported=True,
            installed={"kernels": True, "bitsandbytes": True},
        )
        self.assertEqual(plan["optimizer_mode"], "custom")

    def test_remote_env_training_requirements_cuda_vs_cpu_and_unsloth(self):
        cuda_qlora = remote_env.training_requirements({
            "device": "cuda", "adapter": "qlora4", "optimizer": "adamw",
        })
        self.assertEqual(cuda_qlora["kernels"], remote_env.CUDA_KERNELS)
        self.assertIn("bitsandbytes", cuda_qlora)
        self.assertNotIn("optimum-quanto", cuda_qlora)
        self.assertNotIn("pytorch-optimizer", cuda_qlora)

        cuda_builtin = remote_env.training_requirements({
            "device": "cuda", "adapter": "qlora4", "cuda_train_backend": "builtin",
        })
        self.assertNotIn("kernels", cuda_builtin)
        self.assertIn("bitsandbytes", cuda_builtin)

        cuda_unsloth = remote_env.training_requirements({
            "device": "cuda", "adapter": "qlora4", "cuda_train_backend": "unsloth",
        })
        self.assertIn("unsloth", cuda_unsloth)
        self.assertIn("unsloth_zoo", cuda_unsloth)
        self.assertIn("bitsandbytes", cuda_unsloth)

        # Backwards compatibility for non-CUDA / unspecified qlora4
        cpu_qlora = remote_env.training_requirements({"adapter": "qlora4"})
        self.assertIn("optimum-quanto", cpu_qlora)
        self.assertNotIn("bitsandbytes", cpu_qlora)
        self.assertNotIn("kernels", cpu_qlora)

    def test_remote_env_install_splits_no_deps_packages(self):
        calls: list[list[str]] = []

        def fake_run(cmd, **kw):
            calls.append(list(cmd))

        with (
            mock.patch.object(remote_env, "missing", side_effect=[["bitsandbytes", "unsloth", "unsloth_zoo"], []]),
            mock.patch.object(remote_env, "package_version", return_value=None),
            mock.patch.object(remote_env.subprocess, "run", side_effect=fake_run),
        ):
            remote_env.install({"bitsandbytes": None, "unsloth": None, "unsloth_zoo": None}, report=lambda _s: None)

        self.assertEqual(len(calls), 2)
        self.assertIn("--only-binary=:all:", [
            f"{arg}={calls[0][i + 1]}" if arg == "--only-binary" else arg
            for i, arg in enumerate(calls[0])
        ])
        self.assertIn("bitsandbytes", calls[0])
        self.assertNotIn("unsloth", calls[0])
        self.assertIn("--no-deps", calls[1])
        self.assertIn("unsloth", calls[1])
        self.assertIn("unsloth_zoo", calls[1])

    def test_spec_check_and_remote_bundle_cuda(self):
        s, errs, _w = train_spec.check({
            "model": "Qwen/Qwen3-4B",
            "data": "dummy/ds",
            "method": "sft",
            "target": "colab:T4",
            "adapter": "qlora4",
            "precision": "float16",
            "cuda_train_backend": "hub_kernels",
            "max_steps": 5,
            "batch_size": 1,
            "grad_accum": 4,
            "max_length": 512,
        })
        self.assertEqual(errs, [])
        self.assertEqual(s["cuda_train_backend"], "hub_kernels")

        _, bad_errs, _ = train_spec.check({
            "model": "Qwen/Qwen3-4B",
            "data": "dummy/ds",
            "method": "sft",
            "target": "colab:T4",
            "cuda_train_backend": "bogus",
            "max_steps": 5,
        })
        self.assertTrue(any("cuda_train_backend" in e for e in bad_errs))

        self.assertIn("HF_XET_HIGH_PERFORMANCE=1", remote.SETUP)
        with tempfile.TemporaryDirectory() as td:
            d = Path(td) / "job"
            d.mkdir()
            data = Path(td) / "rows.jsonl"
            data.write_text('{"text":"hi"}\n')
            tgz, rspec = remote.bundle(d, {
                "model": "Qwen/Qwen3-4B",
                "data": str(data),
                "method": "sft",
                "adapter": "qlora4",
                "target": "colab:T4",
                "cuda_train_backend": "hub_kernels",
            })
            self.assertEqual(rspec["device"], "cuda")
            with tarfile.open(tgz) as tar:
                names = set(tar.getnames())
                self.assertIn("code/bistro_local/train/cuda_opt.py", names)
                floors = json.loads(tar.extractfile("floors.json").read().decode())
                self.assertEqual(floors["kernels"], remote_env.CUDA_KERNELS)
                self.assertIn("bitsandbytes", floors)


class B5HubKernelPatchAndAutogradTests(unittest.TestCase):
    def test_hub_training_kernels_forward_backward_peft_and_undo(self):
        fake_mod_name = "transformers.models.fake_b5_test.modeling_fake_b5"
        fake_pymod = types.ModuleType(fake_mod_name)
        fake_pymod.apply_rotary_pos_emb = _ref_rope
        fake_pymod.chunk_gated_delta_rule = lambda q, k, v, g, beta, **kw: (q, None)
        fake_pymod.causal_conv1d_fn = lambda x, weight, bias=None, activation=None, **kw: x
        sys.modules[fake_mod_name] = fake_pymod

        class _FakeAttn(nn.Module):
            def forward(self, q, k, cos, sin, pos_ids=None):
                return fake_pymod.apply_rotary_pos_emb(q, k, cos, sin, pos_ids, 1)

        _FakeAttn.__module__ = fake_mod_name

        class _FakeGDN(nn.Module):
            def __init__(self, dim: int):
                super().__init__()
                self.norm = _Qwen3_5RMSNormGated(dim)

            def forward(self, q, k, v, g, beta, conv_w):
                c = fake_pymod.causal_conv1d_fn(q, conv_w, activation="silu", seq_idx=None)
                out, _ = fake_pymod.chunk_gated_delta_rule(c, k, v, g, beta, cu_seq_lens_q=torch.tensor([0, 2]))
                return self.norm(out, gate=v)

        _FakeGDN.__module__ = fake_mod_name

        class _MiniModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.rms = _StdRMSNorm(16)
                self.gemma_rms = _GemmaRMSNorm(16)
                self.mlp_silu = _GatedMLP(16, 32, "silu")
                self.mlp_gelu = _GatedMLP(16, 32, "gelu")
                self.attn = _FakeAttn()
                self.gdn = _FakeGDN(16)

        torch.manual_seed(0)
        m = _MiniModel()
        x = torch.randn(2, 4, 16, requires_grad=True)

        # Reference outputs & gradients before patching
        y_ref = m.rms(x) + m.gemma_rms(x) + m.mlp_silu(x) + m.mlp_gelu(x)
        y_ref.sum().backward()
        gx_ref = x.grad.detach().clone()
        gw_ref = m.gemma_rms.weight.grad.detach().clone()
        x.grad = None
        m.zero_grad()

        calls: list[str] = []
        rep = cuda_opt.apply_hub_training_kernels(
            m, capability=(7, 5), loader=_make_stub_hub_loader(calls), require_cuda=False
        )
        try:
            self.assertEqual(rep["errors"], {})
            self.assertEqual(rep["patched"]["liger_rmsnorm"], 2)
            self.assertEqual(rep["patched"]["liger_rmsnorm_offset1"], 1)
            self.assertEqual(rep["patched"]["liger_swiglu"], 1)
            self.assertEqual(rep["patched"]["liger_geglu"], 1)
            self.assertEqual(rep["patched"]["liger_rope"], 1)
            self.assertGreaterEqual(rep["patched"]["fla_chunk_gdn"], 1)
            self.assertEqual(rep["patched"]["fla_rmsnorm_gated"], 1)
            self.assertGreaterEqual(rep["patched"]["causal_conv1d"], 1)

            # Verify forward & backward parity
            y_patched = m.rms(x) + m.gemma_rms(x) + m.mlp_silu(x) + m.mlp_gelu(x)
            torch.testing.assert_close(y_patched, y_ref, atol=1e-5, rtol=1e-5)
            y_patched.sum().backward()
            torch.testing.assert_close(x.grad, gx_ref, atol=1e-5, rtol=1e-5)
            torch.testing.assert_close(m.gemma_rms.weight.grad, gw_ref, atol=1e-5, rtol=1e-5)
            self.assertIn("liger_rms:llama:0.0", calls)
            self.assertIn("liger_rms:gemma:1.0", calls)
            self.assertIn("liger_swiglu", calls)
            self.assertIn("liger_geglu", calls)

            # Verify PEFT LoRA wrapping AFTER hub patching still invokes the LoRA layers & gets gradients
            lora_gate = _FakeLoRALinear(m.mlp_silu.gate_proj)
            m.mlp_silu.gate_proj = lora_gate
            x2 = torch.randn(2, 4, 16, requires_grad=True)
            m.mlp_silu(x2).sum().backward()
            self.assertEqual(lora_gate.called, 1)
            self.assertIsNotNone(lora_gate.lora_a.grad)
            self.assertIsNotNone(lora_gate.lora_b.grad)

            # Verify full-dim RoPE hits Liger while partial-dim RoPE falls back cleanly
            q = torch.randn(1, 2, 4, 16)
            k = torch.randn(1, 2, 4, 16)
            cos_full, sin_full = torch.randn(1, 4, 16), torch.randn(1, 4, 16)
            q_o, k_o = m.attn(q, k, cos_full, sin_full, pos_ids=torch.arange(4)[None])
            q_e, k_e = _ref_rope(q, k, cos_full, sin_full)
            torch.testing.assert_close(q_o, q_e)
            torch.testing.assert_close(k_o, k_e)
            self.assertIn("liger_rope", calls)

            calls_before = calls.count("liger_rope")
            cos_part, sin_part = torch.randn(1, 4, 8), torch.randn(1, 4, 8)
            q_p, k_p = m.attn(q, k, cos_part, sin_part)
            q_pe, k_pe = _ref_rope(q, k, cos_part, sin_part)
            torch.testing.assert_close(q_p, q_pe)
            self.assertEqual(calls.count("liger_rope"), calls_before)

            # Verify FLA GDN cu_seq_lens_q adaptation, FusedRMSNormGated, and causal_conv1d
            t = torch.randn(1, 2, 16)
            gdn_out = m.gdn(t, t, t, t, t, torch.ones(16, 4))
            self.assertEqual(gdn_out.shape, t.shape)
            self.assertIn("fla_chunk_gdn:cu=True", calls)
            self.assertIn("fla_rmsnorm_gated:silu", calls)
            self.assertIn("causal_conv1d:seq=False", calls)
        finally:
            rep["undo"]()
            sys.modules.pop(fake_mod_name, None)

        self.assertIs(fake_pymod.apply_rotary_pos_emb, _ref_rope)

    def test_fused_ce_respects_trl_and_falls_back_to_liger(self):
        # 1. Model with TRL's `fused_lm_head` stays untouched
        class _TrlFusedModel(nn.Module):
            def forward(self, input_ids=None, labels=None, fused_lm_head=False):
                return None

        tr1 = types.SimpleNamespace(model=_TrlFusedModel(), compute_loss=lambda *a, **k: None)
        res1 = cuda_opt.install_fused_ce_loss(tr1, {"method": "sft"})
        self.assertEqual(res1["mode"], "trl_triton_chunked")

        # 2. Plain CausalLM without `fused_lm_head` wraps trainer.compute_loss with LigerForCausalLMLoss
        class _Backbone(nn.Module):
            def __init__(self, d):
                super().__init__()
                self.emb = nn.Embedding(32, d)
                self.proj = nn.Linear(d, d)

            def forward(self, input_ids, **kw):
                return types.SimpleNamespace(last_hidden_state=self.proj(self.emb(input_ids)))

        class _PlainLM(nn.Module):
            def __init__(self):
                super().__init__()
                self.base_model = _Backbone(8)
                self.lm_head = nn.Linear(8, 32, bias=False)
                self.config = types.SimpleNamespace(final_logit_softcapping=None)

            def get_output_embeddings(self):
                return self.lm_head

            def forward(self, input_ids=None, labels=None, **kw):
                h = self.base_model(input_ids).last_hidden_state
                return types.SimpleNamespace(logits=self.lm_head(h))

        lm = _PlainLM()
        orig_loss = mock.Mock(return_value=torch.tensor(0.0))
        tr2 = types.SimpleNamespace(model=lm, compute_loss=orig_loss)
        calls: list[str] = []
        res2 = cuda_opt.install_fused_ce_loss(
            tr2, {"method": "sft"}, loader=_make_stub_hub_loader(calls), require_cuda=False
        )
        self.assertEqual(res2["mode"], "liger_fused_ce")
        try:
            inp = {"input_ids": torch.tensor([[1, 2, 3, 4]]), "labels": torch.tensor([[-100, 2, 3, 4]])}
            loss = tr2.compute_loss(lm, inp)
            loss.backward()
            self.assertIn("liger_ce", calls)
            self.assertIsNotNone(lm.base_model.proj.weight.grad)
            self.assertIsNotNone(lm.lm_head.weight.grad)
            orig_loss.assert_not_called()
        finally:
            res2["undo"]()
        self.assertIs(tr2.compute_loss, orig_loss)

    def test_bnb_safe_to_and_detect_bnb_quantization(self):
        class _FakeLinear4bit(nn.Module):
            def __init__(self):
                super().__init__()
                self.compute_dtype = torch.float16

        _FakeLinear4bit.__module__ = "bitsandbytes.nn.modules"

        class _FakeBnbModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.proj = _FakeLinear4bit()

            def to(self, *args, **kwargs):
                raise ValueError(".to is not supported for 4-bit or 8-bit bitsandbytes models")

        m = _FakeBnbModel()
        fmt = cuda_opt.detect_bnb_quantization(m)
        self.assertEqual(fmt["scheme"], "q4")
        self.assertEqual(fmt["quantization"], "bitsandbytes_nf4")
        self.assertEqual(fmt["dtype"], "float16")

        undo = cuda_opt._wrap_bnb_safe_to(m)
        self.assertIs(m.to("cuda"), m)
        self.assertIs(m.to(torch.device("cuda:0")), m)
        with self.assertRaises(ValueError):
            m.to("cpu")
        undo()

    def test_memory_torch_ready_handles_cuda_rng_cache_and_grad_scaler(self):
        from transformers import TrainerCallback

        events: list[tuple[str, dict]] = []
        step_calls: list[str] = []

        class _FakeScaler:
            def __init__(self):
                self._scale = 65536.0

            def is_enabled(self):
                return True

            def state_dict(self):
                return {"scale": self._scale}

            def load_state_dict(self, st):
                self._scale = st["scale"]

            def step(self, opt):
                step_calls.append("scaler.step")
                opt.step()

            def update(self):
                step_calls.append("scaler.update")
                self._scale = 32768.0

        scaler = _FakeScaler()
        model = nn.Linear(4, 2)
        opt = torch.optim.SGD(model.parameters(), lr=0.1)
        w0 = model.weight.detach().clone()

        class _FakeTrainer:
            def __init__(self):
                self.model = model
                self.optimizer = opt
                self.train_dataset = [{"input_ids": [1, 2, 3]}, {"input_ids": [1, 2, 3, 4]}]
                self.data_collator = lambda items: {"x": torch.ones(len(items), 4)}
                self.args = types.SimpleNamespace(
                    device=torch.device("cuda"),
                    per_device_train_batch_size=2,
                    gradient_accumulation_steps=1,
                    max_steps=4,
                    output_dir="/tmp",
                )
                self.accelerator = types.SimpleNamespace(scaler=scaler)
                self.callbacks = []

            def create_optimizer_and_scheduler(self, _steps):
                return None

            def training_step(self, mdl, batch):
                loss = mdl(batch["x"]).sum()
                loss.backward()
                return loss

            def add_callback(self, cb):
                self.callbacks.append(cb)

            def train(self, *a, **kw):
                return None

        tr = _FakeTrainer()
        fake_rng = torch.tensor([1, 2, 3], dtype=torch.uint8)
        set_rng = mock.Mock()
        empty_cache = mock.Mock()

        with (
            mock.patch.object(torch.cuda, "is_available", return_value=True),
            mock.patch.object(torch.cuda, "get_rng_state", return_value=fake_rng),
            mock.patch.object(torch.cuda, "set_rng_state", set_rng),
            mock.patch.object(torch.cuda, "empty_cache", empty_cache),
            mock.patch.object(memory, "TrainingGovernor") as gov_cls,
        ):
            gov_cls.return_value.check.return_value = {"backend": "cuda", "used_gb": 1.0}
            memory.torch_ready(tr, None, lambda kind, **kw: events.append((kind, kw)))

        self.assertIsInstance(tr.callbacks[0], TrainerCallback)
        self.assertEqual(step_calls, ["scaler.step", "scaler.update"])
        self.assertEqual(scaler._scale, 65536.0)
        torch.testing.assert_close(model.weight, w0)
        set_rng.assert_called_once()
        empty_cache.assert_called_once()
        self.assertTrue(any(k == "preflight" for k, _ in events))

    def test_driver_dry_run_exits_clean(self):
        driver = Path(__file__).resolve().parent / "b5_colab_train.py"
        env = dict(os.environ, BISTRO_NO_MLX="1")
        proc = subprocess.run(
            [sys.executable, "-B", str(driver), "--dry-run"],
            capture_output=True, text=True, timeout=60, env=env,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        payload = json.loads(proc.stdout.strip().splitlines()[-1])
        self.assertEqual(payload["status"], "dry_ok")
        self.assertEqual(payload["t4_plan"]["precision"], "float16")
        self.assertEqual(payload["l4_plan"]["precision"], "bfloat16")

    def test_driver_live_provisioning_uses_real_compute_remote_api(self):
        import argparse
        import contextlib
        import importlib.util
        import time

        drv_path = Path(__file__).resolve().parent / "b5_colab_train.py"
        spec_mod = importlib.util.spec_from_file_location("b5_colab_train_test", drv_path)
        drv = importlib.util.module_from_spec(spec_mod)
        spec_mod.loader.exec_module(drv)

        calls: list[tuple[str, object]] = []
        sess_state = {
            "id": "sid123",
            "provider": "colab",
            "resource": "bistro-sid123",
            "state": "starting",
            "started": time.time(),
            "deadline": time.time() + 1500,
            "hardware": {"device": "cuda", "gpu": "Tesla T4", "memory_gb": 15.0},
            "units_used": 0.12,
        }
        polls = [0]

        class _FakeCompute:
            PROVIDERS = {"colab": {"paid_units": 688.17}}

            @staticmethod
            def connect(provider):
                calls.append(("connect", provider))
                return {"colab_assignments": []}

            @staticmethod
            def caps(patch):
                calls.append(("caps", dict(patch)))
                return {"caps": patch}

            @staticmethod
            def start(req):
                calls.append(("start", dict(req)))
                if req.get("dry_run", True) is not False:
                    return {"quote": {
                        "reserved_usd": 1.0,
                        "minutes": req["minutes"],
                        "free_only": False,
                        "unit_cap": 10.0,
                        "unit_price": 0.10,
                        "offer": {"id": req["target"], "name": "Colab T4", "device": "cuda", "accelerator": "T4", "memory_gb": 15},
                    }}
                return {"sessions": [dict(sess_state)]}

            @staticmethod
            def _get(sid):
                polls[0] += 1
                if polls[0] == 1:
                    sess_state["state"] = "ready"
                return dict(sess_state)

            @staticmethod
            def stop(sid):
                calls.append(("stop", sid))
                sess_state["state"] = "stopped"
                sess_state["ended"] = time.time()

            @staticmethod
            @contextlib.contextmanager
            def colab_activity(sess):
                calls.append(("activity_enter", sess["id"]))
                try:
                    yield
                finally:
                    calls.append(("activity_exit", sess["id"]))

        class _FakeLink:
            def __init__(self, name):
                calls.append(("link_open", name))

            def execute(self, code):
                return 'B5_ENV {"python":"3.12.13","torch":"2.14.1+cu130","transformers":"5.22.1","gpu":"Tesla T4","capability":[7,5],"vram_gb":14.56}\n'

            def close(self):
                calls.append(("link_close", True))

        def _fake_arm(_link, _name, arm, _checked, _deadline, _work, _wheel):
            return {
                "arm": arm,
                "status": "measured",
                "final_loss": 1.25 if arm == "hub_kernels" else 1.26,
                "steady_step_s": 0.8 if arm == "hub_kernels" else 1.2,
                "peak_vram_mib": 4100 if arm == "hub_kernels" else 4400,
            }

        with tempfile.TemporaryDirectory(dir="/private/tmp", prefix="bistro-b5-ut-") as td:
            out_json = Path(td) / "out.json"
            args = argparse.Namespace(
                gpu="T4", model="smollm2-1.7b", adapter="qlora4", arms=["hub_kernels", "builtin"],
                steps=4, max_length=256, batch_size=1, grad_accum=2, free_only=False,
                faturing_wheel=None, max_minutes=20.0, max_dollars=1.00, out=out_json,
            )
            with (
                mock.patch.dict(sys.modules, {"bistro_local.compute_remote": _FakeCompute}),
                mock.patch.object(sys.modules["bistro_local"], "compute_remote", _FakeCompute, create=True),
                mock.patch("bistro_local.colab_transport.KernelLink", _FakeLink),
                mock.patch.object(drv, "_run_arm", side_effect=_fake_arm),
                mock.patch.object(drv, "_check_zero_assignments", return_value=(0, "active assignments: 0")),
                mock.patch.object(drv.time, "sleep", return_value=None),
            ):
                rc = drv._run_live(args)
            self.assertEqual(rc, 0)
            rep = json.loads(out_json.read_text())
            self.assertEqual(rep["status"], "measured")
            self.assertEqual(rep["active_assignments"], 0)
            self.assertEqual(rep["comparison"]["steady_step_speedup"], 1.5)
            self.assertIn(("connect", "colab"), calls)
            self.assertIn(("activity_enter", "sid123"), calls)
            self.assertIn(("stop", "sid123"), calls)

            # Paid account must refuse --free-only before any live start
            calls.clear()
            out_free = Path(td) / "free.json"
            args_free = argparse.Namespace(**{**vars(args), "free_only": True, "out": out_free})
            with (
                mock.patch.dict(sys.modules, {"bistro_local.compute_remote": _FakeCompute}),
                mock.patch.object(sys.modules["bistro_local"], "compute_remote", _FakeCompute, create=True),
                mock.patch.object(drv, "_check_zero_assignments", return_value=(0, "active assignments: 0")),
            ):
                rc_free = drv._run_live(args_free)
            self.assertEqual(rc_free, 1)
            rep_free = json.loads(out_free.read_text())
            self.assertEqual(rep_free["status"], "failed")
            self.assertIn("paid compute units", rep_free["error"])
            self.assertFalse(any(k == "start" for k, _ in calls))

    def test_facts_budget_cuda_bnb_nf4_fp16_and_remote_accounting(self):
        from bistro_local.train import facts, methods

        self.assertIn("cuda_train_backend", methods.FIELD)
        self.assertIn(["float16", "float16"], methods.FIELD["precision"]["choices"])

        fake_facts = {
            "layers": 4,
            "hidden": 1024,
            "config": {"vocab_size": 32000, "intermediate_size": 2048, "num_attention_heads": 8, "model_type": "qwen3"},
            "quant": None,
            "warnings": [],
            "extras": [{"name": "model.embed_tokens", "params": 32000 * 1024, "bytes": 32000 * 1024 * 2, "in": None, "out": None, "kind": "embed", "layer": None, "relative": "embed_tokens"}],
            "modules": [
                {"name": "model.embed_tokens", "params": 32000 * 1024, "bytes": 32000 * 1024 * 2, "in": None, "out": None, "kind": "embed", "layer": None, "relative": "embed_tokens"},
                *[
                    {"name": f"model.layers.{i}.self_attn.q_proj", "params": 1024 * 1024, "bytes": 1024 * 1024 * 2,
                     "in": 1024, "out": 1024, "kind": "linear", "layer": i, "relative": "self_attn.q_proj"}
                    for i in range(4)
                ],
            ],
            "totals": {"params": 32000 * 1024 + 4 * 1024 * 1024, "bytes": (32000 * 1024 + 4 * 1024 * 1024) * 2},
        }
        remote_hw = {"total": 22 * (1 << 30), "other": 0, "reserve": 0, "basis": "Colab L4", "machine": "Colab L4", "memory_kind": "VRAM", "device": "cuda"}
        with mock.patch("bistro_local.compute_remote.training_memory", return_value=remote_hw):
            b_nf4 = facts.budget({"model": "Qwen/Qwen3-4B", "target": "colab:L4", "adapter": "qlora4", "precision": "float16"}, facts=fake_facts)
            b_fp16 = facts.budget({"model": "Qwen/Qwen3-4B", "target": "colab:L4", "adapter": "lora", "precision": "float16"}, facts=fake_facts)
        w_nf4 = next(p for p in b_nf4["parts"] if p["key"] == "weights")
        w_fp16 = next(p for p in b_fp16["parts"] if p["key"] == "weights")
        self.assertIn("bitsandbytes NF4", w_nf4["note"])
        self.assertLess(w_nf4["gb"], w_fp16["gb"])

        with tempfile.TemporaryDirectory(dir="/private/tmp", prefix="bistro-rem-ut-") as td:
            d = Path(td)
            (d / "status.json").write_text("{}")
            remote._record(d, {"t": 1.0, "kind": "cuda_opt", "stage": "plan", "plan": {"backend": "hub_kernels"}})
            st = json.loads((d / "status.json").read_text())
            self.assertEqual(st["cuda_opt"]["plan"]["backend"], "hub_kernels")

        acct = remote._session_accounting(
            {
                "id": "s1", "provider": "colab", "name": "Colab L4", "accelerator": "L4", "device": "cuda",
                "hardware": {"gpu": "NVIDIA L4"}, "started": 100.0, "deadline": 1300.0,
                "unit_cap": 10.0, "unit_price": 0.10, "units_used": 0.25, "estimated_units": 0.25,
                "unit_rate": 1.8, "meter_at": 160.0,
            },
            {"cuda_train_backend": "hub_kernels"},
            started_at=100.0,
            now=220.0,
        )
        self.assertEqual(acct["elapsed_s"], 120.0)
        self.assertEqual(acct["seconds_left"], 1080)
        self.assertAlmostEqual(acct["units"], 0.28, places=3)
        self.assertAlmostEqual(acct["cost_usd"], 0.028, places=4)
        self.assertEqual(acct["cuda_train_backend"], "hub_kernels")


if __name__ == "__main__":
    unittest.main(verbosity=2)
