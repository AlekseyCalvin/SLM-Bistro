"""CPU tests for K3: Triton-on-Apple status probe and automatic fallback correctness."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bistro_local.kernels import triton_apple


class TestK3TritonFallback(unittest.TestCase):
    def test_status_and_pack_spec(self):
        st = triton_apple.status()
        self.assertIn("active_backend", st)
        self.assertEqual(triton_apple.PACK_SPEC["id"], "triton-msl")
        self.assertEqual(triton_apple.PACK_SPEC["license"], "MIT")

    def test_rms_norm_fallback_exact(self):
        torch.manual_seed(0)
        x = torch.randn(2, 16, 128)
        w = torch.randn(128)
        got = triton_apple.rms_norm(x, w, eps=1e-6)
        ref = x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + 1e-6) * w
        self.assertLess(float((got - ref).abs().max()), 1e-5)

    def test_int4_gemv_fallback_exact(self):
        torch.manual_seed(1)
        N, K, G = 64, 256, 128
        ng = K // G
        x = torch.randn(K)
        w4 = torch.randint(0, 16, (N, K), dtype=torch.int32)
        packed = (w4[:, 0::2] | (w4[:, 1::2] << 4)).to(torch.uint8)
        scales = torch.rand(N, ng) * 0.02 + 0.005
        zeros = torch.randint(0, 16, (N, ng)).float()
        got = triton_apple.int4_gemv(x, packed, scales, zeros, group_size=G)
        gidx = torch.arange(K) // G
        ref = ((w4.float() - zeros[:, gidx]) * scales[:, gidx]) @ x
        self.assertLess(float((got - ref).abs().max()), 1e-4)


if __name__ == "__main__":
    unittest.main()
