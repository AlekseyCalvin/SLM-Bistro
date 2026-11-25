"""GPU tests for the D256 API. Run on sm75 with the V2.4 wheel installed."""

import unittest

import flash_attention_interface as fa
import flash_attn_turing as extension
import torch

from bench_d256 import probability_kl, probability_values, qkv, sdpa_reference, time_graphs


@unittest.skipUnless(torch.cuda.is_available(), "requires CUDA sm75")
class D256Tests(unittest.TestCase):
    def setUp(self):
        self.assertEqual(torch.cuda.get_device_capability(), (7, 5))
        self.assertTrue(extension.supports_d256)
        torch.manual_seed(256)

    @torch.inference_mode()
    def test_fixed_gqa_and_softmax_rows(self):
        for heads, kv_heads in ((4, 4), (4, 2), (4, 1)):
            for causal in (False, True):
                for sq, sk in ((33, 33), (67, 19), (17, 69), (1, 257)):
                    with self.subTest(heads=heads, kv=kv_heads, sq=sq, sk=sk, causal=causal):
                        q, k, v = qkv(2, sq, sk, heads, kv_heads)
                        expected = sdpa_reference(q, k, v, causal, 0.04)
                        actual = fa.flash_attn_func(q, k, v, softmax_scale=0.04, causal=causal)
                        torch.testing.assert_close(actual, expected, rtol=3e-3, atol=3e-3)
                        basis = probability_values(v)
                        p = sdpa_reference(q, k, basis, causal, 0.04)
                        q_probs = fa.flash_attn_func(q, k, basis, softmax_scale=0.04, causal=causal)
                        self.assertLess(probability_kl(p, q_probs)["max"], 1e-4)

    @torch.inference_mode()
    def test_varlen_uneven_gqa_and_empty_kv(self):
        q_lengths = [33, 1, 49, 3]
        k_lengths = [17, 97, 0, 61]
        pairs = [qkv(1, sq, sk, 4, 2) for sq, sk in zip(q_lengths, k_lengths)]
        q, k, v = (torch.cat([pair[i][0] for pair in pairs]) for i in range(3))
        cq = torch.tensor([0, 33, 34, 83, 86], device="cuda", dtype=torch.int32)
        ck = torch.tensor([0, 17, 114, 114, 175], device="cuda", dtype=torch.int32)
        for causal in (False, True):
            actual = fa.flash_attn_varlen_func(q, k, v, cq, ck, max(q_lengths), max(k_lengths), causal=causal)
            expected = torch.cat([
                sdpa_reference(a, b, c, causal)[0] if b.shape[1] else torch.zeros_like(a[0])
                for a, b, c in pairs
            ])
            torch.testing.assert_close(actual, expected, atol=3e-3, rtol=3e-3)

    @torch.inference_mode()
    def test_graph_and_current_stream(self):
        q, k, v = qkv(1, 1, 4096, 4, 2)
        out, lse = fa.allocate_fwd_buffers(q)
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())

        def call():
            return fa.flash_attn_func_into(q, k, v, out, lse, causal=True)

        with torch.cuda.stream(stream):
            q.mul_(0.75)
            call()
        torch.cuda.current_stream().wait_stream(stream)
        expected = sdpa_reference(q, k, v, True)
        torch.testing.assert_close(out, expected, atol=3e-3, rtol=3e-3)
        self.assertGreater(time_graphs({"fat": call}, samples=2)["fat"]["median_ms"], 0)
        torch.testing.assert_close(out, expected, atol=3e-3, rtol=3e-3)

    def test_d256_backward_rejected(self):
        q, k, v = qkv(1, 3, 7, 4, 2)
        with self.assertRaisesRegex(RuntimeError, "D256 is forward-only"):
            fa.flash_attn_func(q.requires_grad_(), k, v).sum().backward()


if __name__ == "__main__":
    unittest.main()
