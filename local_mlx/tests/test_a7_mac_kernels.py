"""CPU-side unit tests for A7 Mac track deliverables (`kernels >= 0.19` MLX, `triton`, `metal-flash-sdpa` 2.16).

Runs cleanly in headless sandboxes without a Metal GPU (`HAS_METAL = False`)
while compiling and ABI-checking PyTorch 2.16 Objective-C++ MPS shims and
validating math/packaging invariants across all three A7 prongs.
"""
from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys
import tomllib
import unittest

import numpy as np
import torch
import torch.nn.functional as F

REPO = Path(__file__).resolve().parents[2]
KERNELS = REPO / "local_mlx" / "kernels"
for p in (
    str(KERNELS / "dory-ngpt-mlx" / "mlx-ext"),
    str(KERNELS / "metal-flash-sdpa-torch216" / "torch-ext"),
    str(KERNELS / "apple-triton-build"),
    str(REPO / "local_mlx"),
    str(REPO),
):
    if p not in sys.path:
        sys.path.insert(0, p)


class DoryNgptMlxNoarchTests(unittest.TestCase):
    def test_build_toml_declares_mlx_noarch_metal(self):
        cfg = tomllib.loads((KERNELS / "dory-ngpt-mlx" / "build.toml").read_text(encoding="utf-8"))
        self.assertEqual(cfg["general"]["name"], "bistro_dory_ngpt_mlx")
        self.assertIn("metal", cfg["general"]["backends"])
        self.assertIn("mlx-noarch", cfg)

    def test_host_safe_import_and_reference_math_match_dory(self):
        import bistro_dory_ngpt_mlx as ngpt

        rng = np.random.default_rng(7)
        for dim in (64, 2560):
            x = rng.normal(size=(2, 3, dim)).astype(np.float16)
            y = ngpt.ref_justnorm(x)
            self.assertEqual(y.shape, x.shape)
            self.assertEqual(y.dtype, np.float16)
            norms = np.linalg.norm(y.astype(np.float32), axis=-1)
            np.testing.assert_allclose(norms, np.ones_like(norms), atol=5e-3, rtol=5e-3)

            res = rng.normal(size=(2, dim)).astype(np.float32)
            out = rng.normal(size=(2, dim)).astype(np.float32)
            alpha = np.abs(rng.normal(scale=0.1, size=(dim,))).astype(np.float32)
            s_ref = ngpt.ref_slerp_norm(res, out, alpha)
            s_norms = np.linalg.norm(s_ref, axis=-1)
            np.testing.assert_allclose(s_norms, np.ones_like(s_norms), atol=1e-5)

            inj = ngpt.ref_loop_inject(res, out)
            self.assertEqual(inj.shape, res.shape)
            np.testing.assert_allclose(np.linalg.norm(inj, axis=-1), 1.0, atol=1e-5)


class AppleTritonAuditTests(unittest.TestCase):
    def test_wheel_and_tree_compatibility_audit(self):
        import audit as triton_audit

        wheels = {w["file"]: w for w in triton_audit.inspect_repo_wheels(REPO)}
        self.assertIn("nbx_triton_apple-0.1.0-cp312-cp312-macosx_14_0_arm64.whl", wheels)
        self.assertIn("triton-3.7.0+git4da2e268-cp314-cp314-macosx_15_0_arm64.whl", wheels)
        nbx = wheels["nbx_triton_apple-0.1.0-cp312-cp312-macosx_14_0_arm64.whl"]
        t37 = wheels["triton-3.7.0+git4da2e268-cp314-cp314-macosx_15_0_arm64.whl"]
        self.assertEqual(nbx["llvm_abi_tags"], ["24.0git"])
        self.assertEqual(t37["llvm_abi_tags"], ["23.0git"])
        self.assertEqual(nbx["python_tags_in_bins"], ["cpython-312"])

        trees = triton_audit.inspect_triton_ext_trees(REPO)
        self.assertFalse(trees["triton-ext-main"]["has_dot_lowering"])
        self.assertTrue(trees["triton-ext-agpu-squashed"]["has_dot_lowering"])
        self.assertTrue(trees["triton-ext-agpu-squashed"]["has_reduce_scan_lowering"])
        self.assertTrue(trees["triton-ext-agpu-squashed"]["has_metal_native"])

        abi = triton_audit.check_nbx_torch_abi(REPO)
        self.assertTrue(abi["checked"])
        self.assertTrue(abi["compatible"], abi)
        self.assertEqual(abi["missing_in_libtorch"], [])

    def test_compile_agpu_metal_torch_against_torch216_and_dry_script(self):
        import audit as triton_audit

        probe = triton_audit.compile_metal_torch_probe(REPO)
        self.assertTrue(probe["ok"], probe)

        script = KERNELS / "apple-triton-build" / "build_triton_apple_cp312.sh"
        env = dict(os.environ, DRY_RUN="1")
        res = subprocess.run(["bash", str(script)], env=env, capture_output=True, text=True)
        self.assertEqual(res.returncode, 0, res.stderr)
        self.assertIn("4fd7cc5cfd0a84acfeb5dadb1578dffa409903fc", res.stdout)


class MetalFlashSdpaTorch216Tests(unittest.TestCase):
    def test_build_toml_and_rebuild_torch216_shim(self):
        cfg = tomllib.loads((KERNELS / "metal-flash-sdpa-torch216" / "build.toml").read_text(encoding="utf-8"))
        self.assertEqual(cfg["general"]["name"], "bistro_metal_flash_sdpa")
        self.assertIn("metal", cfg["general"]["backends"])
        self.assertFalse(cfg["torch"]["universal"])

        sys.path.insert(0, str(KERNELS / "metal-flash-sdpa-torch216"))
        import rebuild

        res = rebuild.build_local_shim()
        self.assertTrue(res["ok"], res)
        import bistro_metal_flash_sdpa as mfs

        abi = mfs.probe_native_abi()
        self.assertTrue(abi["built"], abi)
        self.assertEqual(abi["torch_version_major"], 2)
        self.assertEqual(abi["torch_version_minor"], 16)
        self.assertTrue(abi["cxx20"])
        self.assertTrue(abi["avoids_forced_commit"])
        self.assertTrue(abi["avoids_end_kernel_coalescing"])

        if (REPO / "universal-metal-flash-attention-main" / ".build").is_dir():
            ext = mfs.load_native_shim()
            ffi_lib = REPO / "universal-metal-flash-attention-main" / ".build" / "arm64-apple-macosx" / "release" / "libMFAFFI.dylib"
            if ffi_lib.is_file():
                ffi_info = ext.probe_mfa_ffi(str(ffi_lib))
                self.assertTrue(ffi_info["loaded"], ffi_info)
                self.assertTrue(ffi_info["has_encode_mtl"])

    def test_flash_attn_v2_contract_gqa_softcap_window_s_aux_varlen_and_transformers(self):
        import bistro_metal_flash_sdpa as mfs

        torch.manual_seed(13)
        # Non-varlen [B, S, H, D] with GQA (8 q heads, 2 kv heads) + head_dim=192 (@v2 support)
        q = torch.randn(1, 6, 8, 192, dtype=torch.float32)
        k = torch.randn(1, 6, 2, 192, dtype=torch.float32)
        v = torch.randn(1, 6, 2, 192, dtype=torch.float32)

        out_plain = mfs.flash_attn_func(q, k, v, causal=True)
        k_rep = k.transpose(1, 2).repeat_interleave(4, dim=1)
        v_rep = v.transpose(1, 2).repeat_interleave(4, dim=1)
        ref_plain = F.scaled_dot_product_attention(q.transpose(1, 2), k_rep, v_rep, is_causal=True).transpose(1, 2)
        torch.testing.assert_close(out_plain, ref_plain, atol=1e-5, rtol=1e-5)

        # Sliding window + softcap + s_aux exact verification
        s_aux = torch.tensor([0.25] * 8, dtype=torch.float32)
        out_v2 = mfs.flash_attn_func(q, k, v, causal=True, window_size=(2, 0), softcap=30.0, s_aux=s_aux)
        scores = torch.matmul(q.transpose(1, 2), k_rep.transpose(-2, -1)) / (192 ** 0.5)
        scores = 30.0 * torch.tanh(scores / 30.0)
        qi = torch.arange(6)[:, None]
        kj = torch.arange(6)[None, :]
        mask = torch.where((kj <= qi) & (kj >= qi - 2), 0.0, float("-inf"))
        scores = scores + mask
        sink = s_aux.reshape(1, 8, 1, 1).expand(1, 8, 6, 1)
        probs = torch.softmax(torch.cat([scores, sink], dim=-1), dim=-1)[..., :6]
        ref_v2 = torch.matmul(probs, v_rep).transpose(1, 2)
        torch.testing.assert_close(out_v2, ref_v2, atol=1e-5, rtol=1e-5)

        # Packed varlen check (`cu_seqlens` splits two independent sequences of lengths 2 and 4)
        qp = torch.cat([q[0, :2], q[0, 2:]], dim=0)
        kp = torch.cat([k[0, :2], k[0, 2:]], dim=0)
        vp = torch.cat([v[0, :2], v[0, 2:]], dim=0)
        cu = torch.tensor([0, 2, 6], dtype=torch.int32)
        var_out = mfs.flash_attn_varlen_func(qp, kp, vp, cu, cu, 4, 4, causal=True)
        o0 = mfs.flash_attn_func(q[:, :2], k[:, :2], v[:, :2], causal=True)[0]
        o1 = mfs.flash_attn_func(q[:, 2:], k[:, 2:], v[:, 2:], causal=True)[0]
        torch.testing.assert_close(var_out, torch.cat([o0, o1], dim=0), atol=1e-5, rtol=1e-5)

        # Transformers AttentionInterface registration + dispatch roundtrip
        from types import SimpleNamespace
        from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

        reg_name = mfs.register_transformers("bistro_metal_flash_sdpa_test")
        self.assertIn(reg_name, ALL_ATTENTION_FUNCTIONS.valid_keys())
        iface_out, iface_w = ALL_ATTENTION_FUNCTIONS[reg_name](
            SimpleNamespace(is_causal=True),
            q.transpose(1, 2),
            k.transpose(1, 2),
            v.transpose(1, 2),
            None,
        )
        self.assertIsNone(iface_w)
        torch.testing.assert_close(iface_out, out_plain, atol=1e-5, rtol=1e-5)


if __name__ == "__main__":
    unittest.main()
