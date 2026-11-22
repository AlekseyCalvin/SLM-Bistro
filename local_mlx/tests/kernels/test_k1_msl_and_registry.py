"""CPU-runnable tests for K1: host-safe KV registry, MSL codegen, and exact algorithmic parity."""
from __future__ import annotations

import math
import subprocess
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bistro_local.kernels import kv, msl_sources as M


class TestK1RegistryAndMath(unittest.TestCase):
    def test_host_safe_import(self):
        """Importing bistro_local.kernels.kv must not load torch, mlx, transformers, or scipy."""
        code = (
            "import sys; sys.path.insert(0, %r); "
            "from bistro_local.kernels import kv; "
            "bad = [m for m in ('torch', 'mlx', 'transformers', 'scipy') if m in sys.modules]; "
            "assert not bad, f'heavy modules loaded: {bad}'; "
            "assert len(kv.FORMATS) >= 8; "
            "print('HOST_SAFE_OK', len(kv.FORMATS))" % str(ROOT)
        )
        res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
        self.assertIn("HOST_SAFE_OK", res.stdout)

    def test_sol_contract_fields(self):
        required = {
            "id", "label", "backends", "k_bits", "v_bits", "group",
            "exact", "bytes_per_token", "make_cache", "attention", "evidence",
        }
        seen = set()
        for entry in kv.FORMATS:
            self.assertTrue(required.issubset(entry.keys()), f"missing keys in {entry.get('id')}")
            self.assertNotIn(entry["id"], seen)
            seen.add(entry["id"])
            # Never the word "native" or "unavailable" in UI labels
            low = entry["label"].lower()
            self.assertNotIn("native", low)
            self.assertNotIn("unavailable", low)
            self.assertIn("mlx", entry["backends"])
            self.assertIn("torch-mps", entry["backends"])
            bpt = entry["bytes_per_token"](8, 128, 128)
            fp16_bpt = 8 * (128 * 2 + 128 * 2)  # 4096 bytes/token
            self.assertGreater(bpt, 0)
            self.assertLess(bpt, fp16_bpt, f"{entry['id']} should compress below fp16")
            self.assertTrue(callable(entry["make_cache"]))
            self.assertTrue(callable(entry["attention"]))

        # Verify specific compression ratios for Llama-like (8 kv_heads, D=128)
        int4_bpt = kv.by_id("fused_int4")["bytes_per_token"](8, 128, 128)
        self.assertEqual(int4_bpt, 8 * ((64 + 16) + (64 + 16)))  # 1280 bytes = 3.2x compression
        k8v4_bpt = kv.by_id("fused_k8v4")["bytes_per_token"](8, 128, 128)
        self.assertEqual(k8v4_bpt, 8 * ((128 + 16) + (64 + 16)))  # 1792 bytes = 2.29x compression
        polar4_bpt = kv.by_id("fused_polar4")["bytes_per_token"](8, 128, 128)
        self.assertEqual(polar4_bpt, 8 * ((64 + 4) + (64 + 4)))  # 1088 bytes = 3.76x compression

    def test_msl_codegen_syntax_and_balance(self):
        for D in (32, 64, 96, 128, 256):
            for kb, vb in ((16, 4), (8, 4), (4, 4), (8, 2)):
                g = min(32, D)
                h, b = M.affine_sdpa_single_body(D, kb, vb, g)
                self.assertEqual(b.count("{"), b.count("}"), f"unbalanced braces affine single D={D} k={kb} v={vb}")
                self.assertNotIn("{ept}", b)
                hp, bp = M.affine_sdpa_partial_body(D, kb, vb, g)
                self.assertEqual(bp.count("{"), bp.count("}"))
            hr, br = M.splitk_reduce_body(D)
            self.assertEqual(br.count("{"), br.count("}"))
            hq, bq = M.qjl_sdpa_single_body(D, min(32, D))
            self.assertEqual(bq.count("{"), bq.count("}"))
            hqp, bqp = M.qjl_sdpa_partial_body(D, min(32, D))
            self.assertEqual(bqp.count("{"), bqp.count("}"))

        for D in (32, 64, 128, 256):
            for bits, packed in ((4, True), (5, False)):
                he, be = M.polar_encode_body(D, bits, packed)
                self.assertEqual(be.count("{"), be.count("}"))
                for k_mode in ("polar", "int8", "fp16"):
                    hs, bs = M.polar_sdpa_single_body(D, bits, packed, k_mode=k_mode, k_group_size=min(32, D))
                    self.assertEqual(hs.count("{"), hs.count("}"))
                    self.assertEqual(bs.count("{"), bs.count("}"))
                    hp, bp = M.polar_sdpa_partial_body(D, bits, packed, k_mode=k_mode, k_group_size=min(32, D))
                    self.assertEqual(bp.count("{"), bp.count("}"))

    def test_polar_topdown_simd_tree_matches_full_decode_exact(self):
        """Verify our generalized top-down SIMD PolarQuant decode matches bottom-up decode to < 1e-6
        across D = 32, 64, 128, 256 (catching the root-level shift bug in turboquant-llama3.170B)."""
        rng = np.random.default_rng(123)
        for D in (32, 64, 128, 256):
            for bits in (4, 5):
                n_bins = 1 << bits
                bw = (2.0 * math.pi) / n_bins
                x = rng.standard_normal(D).astype(np.float32)

                # Encode
                cur = x.copy()
                angles = []
                while len(cur) > 1:
                    x0, x1 = cur[0::2], cur[1::2]
                    r = np.sqrt(x0 * x0 + x1 * x1)
                    th = np.arctan2(x1, x0)
                    bins = np.clip(np.floor((th + math.pi) / bw).astype(np.int32), 0, n_bins - 1)
                    angles.extend(bins.tolist())
                    cur = r
                norm = float(cur[0])
                angles = np.array(angles, dtype=np.uint8)

                # Reference full bottom-up decode
                n_levels, ept, offsets = M._check_polar_dim(D)
                rad = np.zeros(D, dtype=np.float32)
                rad[0] = norm
                for lvl in range(n_levels - 1, -1, -1):
                    n_pairs = D >> (lvl + 1)
                    off = offsets[lvl]
                    for p in range(n_pairs - 1, -1, -1):
                        r = rad[p]
                        th = (float(angles[off + p]) + 0.5) * bw - math.pi
                        rad[2 * p] = r * math.cos(th)
                        rad[2 * p + 1] = r * math.sin(th)
                ref_vec = rad

                # Simulated SIMD top-down decode (exact formula emitted in _polar_decode_helper)
                k = int(math.log2(ept))
                simd_vec = np.zeros(D, dtype=np.float32)
                for lane_id in range(32):
                    radius = norm
                    for L in range(n_levels - 1, k - 1, -1):
                        out_idx = lane_id >> (L - k)
                        pair_idx = out_idx >> 1
                        child_side = out_idx & 1
                        th = (float(angles[offsets[L] + pair_idx]) + 0.5) * bw - math.pi
                        radius = radius * math.sin(th) if child_side else radius * math.cos(th)
                    if k == 0:
                        simd_vec[lane_id] = radius
                    else:
                        c = np.zeros(ept, dtype=np.float32)
                        c[0] = radius
                        for step in range(k):
                            lvl = k - 1 - step
                            n_in = 1 << step
                            for i in range(n_in - 1, -1, -1):
                                pair_idx = (lane_id << step) + i
                                th = (float(angles[offsets[lvl] + pair_idx]) + 0.5) * bw - math.pi
                                r = c[i]
                                c[2 * i] = r * math.cos(th)
                                c[2 * i + 1] = r * math.sin(th)
                        simd_vec[lane_id * ept : (lane_id + 1) * ept] = c

                max_err = float(np.max(np.abs(simd_vec - ref_vec)))
                self.assertLess(max_err, 1e-6, f"SIMD PolarQuant mismatch at D={D}, bits={bits}: {max_err}")
                cos = float(np.dot(x, ref_vec) / (np.linalg.norm(x) * np.linalg.norm(ref_vec) + 1e-12))
                self.assertGreater(cos, 0.90 if bits == 4 else 0.97, f"low polar cos sim at D={D}, bits={bits}: {cos}")

    def test_splitk_online_softmax_masked_chunks_no_nan(self):
        """Verify Split-K reduction with completely masked chunks matches single-pass exactly with zero NaNs."""
        rng = np.random.default_rng(7)
        Skv, D = 1200, 64
        q = rng.standard_normal(D).astype(np.float32) * (1.0 / math.sqrt(D))
        K = rng.standard_normal((Skv, D)).astype(np.float32)
        V = rng.standard_normal((Skv, D)).astype(np.float32)

        # Causal cutoff at kv_hi = 300 (chunks 1 and 2 are completely masked out)
        kv_hi = 300
        scores_ref = K[:kv_hi] @ q
        w_ref = np.exp(scores_ref - scores_ref.max())
        out_ref = (w_ref / w_ref.sum()) @ V[:kv_hi]

        # Split into 3 chunks of 512
        chunk_size, num_chunks = 512, 3
        p_out = np.zeros((num_chunks, D), dtype=np.float32)
        p_max = np.full(num_chunks, -np.inf, dtype=np.float32)
        p_sum = np.zeros(num_chunks, dtype=np.float32)
        for c in range(num_chunks):
            cs = c * chunk_size
            ce = min(kv_hi, (c + 1) * chunk_size)
            if cs >= ce:
                continue
            sc = K[cs:ce] @ q
            m = float(sc.max())
            es = np.exp(sc - m)
            p_max[c] = m
            p_sum[c] = float(es.sum())
            p_out[c] = es @ V[cs:ce]

        # Reduce (exact logic of splitk_reduce_body)
        gmax = -np.inf
        for c in range(num_chunks):
            if p_sum[c] > 0.0 and np.isfinite(p_max[c]):
                gmax = max(gmax, float(p_max[c]))
        tsum = 0.0
        comb = np.zeros(D, dtype=np.float32)
        for c in range(num_chunks):
            if p_sum[c] <= 0.0 or not np.isfinite(p_max[c]):
                continue
            corr = math.exp(float(p_max[c]) - gmax)
            tsum += float(p_sum[c]) * corr
            comb += p_out[c] * corr
        out_sk = comb / tsum
        self.assertTrue(np.all(np.isfinite(out_sk)))
        self.assertLess(float(np.max(np.abs(out_sk - out_ref))), 1e-5)


if __name__ == "__main__":
    unittest.main()
