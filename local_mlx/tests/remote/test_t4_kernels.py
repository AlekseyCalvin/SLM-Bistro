"""CPU checks for T1 routing, indexing, and receipt metrics."""

from pathlib import Path
from types import SimpleNamespace
import sys
import unittest

import torch

from t4_kernels import ORNITH_NK, alignment, source_paths

for path in source_paths(Path(__file__).resolve().parents[2] / "kernels"):
    sys.path.insert(0, str(path))

from bench_d256 import probability_kl, probability_values, sdpa_reference
from bistro_faturing.prefill import is_fresh_prefill


class T4KernelCPUChecks(unittest.TestCase):
    def test_e4m3_bit_mapping(self):
        # Mirrors the integer transform used before MMA. Compare every byte
        # to Torch's independent CPU e4m3fn decoder, including signed zero.
        bytes_ = torch.arange(256).to(torch.uint8)
        raw = bytes_.to(torch.int32)
        magnitude = raw & 0x7F
        bits = torch.where(magnitude == 0x7F, 0x7E00, magnitude << 7) | ((raw & 0x80) << 8)
        actual = bits.to(torch.int16).view(torch.float16).float() * 256
        expected = bytes_.view(torch.float8_e4m3fn).float()
        torch.testing.assert_close(actual, expected, atol=0, rtol=0, equal_nan=True)
        self.assertTrue(torch.signbit(actual[0x80]))
        self.assertEqual(actual[0x01].item(), 2 ** -9)
        self.assertEqual(actual[0x7E].item(), 448)

    def test_processes_only_full_fresh_prefill(self):
        cases = (
            ({}, True),
            ({"num_actual_tokens": 95}, False),                           # padded tokens
            ({"max_query_len": 1}, False),                                # decode
            ({"causal": False}, False),                                  # unsupported mode
            ({"causal": torch.tensor([True, True])}, False),             # per-row mask
            ({"seq_lens_cpu_upper_bound": torch.tensor([31, 97])}, False), # KV prefix
            ({"seq_lens_cpu_upper_bound": None}, False),                  # unknown context
            ({"mm_req_doc_ranges": {1: [(0, 3)]}}, False),                # multimodal mask
            ({"rswa_prefix_lens": torch.tensor([0, 2])}, False),          # sliding prefix
            ({"is_prefilling": torch.tensor([True, False])}, False),     # mixed batch
            ({"query_start_loc_cpu": torch.tensor([1, 32, 96])}, False),  # bad initial index
            ({"query_start_loc_cpu": torch.tensor([0, 96, 96])}, False),  # padding row
            ({"query_start_loc_cpu": torch.tensor([0, 96])}, False),     # missing offset
        )
        defaults = dict(
            max_query_len=65, causal=True, mm_req_doc_ranges=None,
            rswa_prefix_lens=None, num_actual_tokens=96,
            seq_lens_cpu_upper_bound=torch.tensor([31, 65]),
            is_prefilling=torch.tensor([True, True]),
            query_start_loc_cpu=torch.tensor([0, 31, 96]),
        )
        for override, want in cases:
            with self.subTest(override=override):
                self.assertEqual(is_fresh_prefill(SimpleNamespace(**(defaults | override))), want)

    def test_sdpa_reference_bottom_right_and_gqa(self):
        q = torch.zeros(1, 4, 2, 2, dtype=torch.float16)
        k = torch.zeros(1, 2, 1, 2, dtype=torch.float16)
        v = torch.tensor([[[[2, 4]], [[6, 8]]]], dtype=torch.float16)
        actual = sdpa_reference(q, k, v, causal=True)
        expected = torch.tensor([[0, 0], [0, 0], [2, 4], [4, 6]], dtype=q.dtype)
        torch.testing.assert_close(actual[0, :, 0], expected)
        torch.testing.assert_close(actual[0, :, 1], expected)

    def test_probability_buckets_and_kl(self):
        v = torch.empty((1, 5, 2, 2))
        projected = probability_values(v)
        torch.testing.assert_close(projected[0, :, 1], torch.eye(2)[torch.arange(5) % 2])
        p = torch.tensor([[0.25, 0.75], [0.0, 0.0]])
        self.assertEqual(probability_kl(p, p), {"max": 0.0, "mean": 0.0})
        self.assertGreater(probability_kl(p, p.flip(-1))["max"], 0.5)

    def test_alignment_rejects_changed_argmax(self):
        expected = torch.tensor([[1.0, 0.0, -1.0]])
        self.assertEqual(alignment(expected, expected)["same_row_top1"], 1.0)
        with self.assertRaises(AssertionError):
            alignment(expected, -expected)

    def test_ornith_gated_q_and_mlp_shapes(self):
        self.assertEqual(ORNITH_NK, (
            (2 * 16 * 256, 4096), (4 * 256, 4096), (4096, 4096),
            (12288, 4096), (4096, 12288),
        ))


if __name__ == "__main__":
    unittest.main()
