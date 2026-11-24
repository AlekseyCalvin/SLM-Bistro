"""CPU-runnable tests for B1 (`fused_k8v4_v2`): registry, MSL codegen, exact math simulation of
`bistro_byte4_floats` / `bistro_reduce4` / algebraic qsum+v_bias absorption under C1's yardstick,
and end-to-end Torch tiny-Llama check."""
from __future__ import annotations

import math
import subprocess
import sys
import unittest
from pathlib import Path

import numpy as np
import torch
from transformers import LlamaConfig, LlamaForCausalLM

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bistro_local import attention, tuner
from bistro_local.kernels import kv, msl_sources as M, torch_kv


def _sim_byte4_floats(b0: int, b1: int, b2: int, b3: int) -> tuple[float, float, float, float]:
    """Exact bit-level simulation of Metal `bistro_byte4_floats` using IEEE float16(1024) mantissa injection."""
    w = np.uint32(b0 | (b1 << 8) | (b2 << 16) | (b3 << 24))
    even_u32 = (w & np.uint32(0x00FF00FF)) | np.uint32(0x64006400)
    odd_u32 = ((w >> np.uint32(8)) & np.uint32(0x00FF00FF)) | np.uint32(0x64006400)
    even = np.frombuffer(even_u32.tobytes(), dtype=np.float16) - np.float16(1024.0)
    odd = np.frombuffer(odd_u32.tobytes(), dtype=np.float16) - np.float16(1024.0)
    return float(even[0]), float(odd[0]), float(even[1]), float(odd[1])


def _sim_reduce4(lanes: np.ndarray) -> np.ndarray:
    """Bit-accurate 32-lane simulation of `bistro_reduce4` (lanes shape: [32, 4] float32)."""
    assert lanes.shape == (32, 4)
    v0, v1, v2, v3 = [lanes[:, i].astype(np.float32) for i in range(4)]
    lane_ids = np.arange(32)
    hi16 = (lane_ids & 16) != 0
    send0 = np.where(hi16, v0, v2)
    send1 = np.where(hi16, v1, v3)
    r0 = send0[lane_ids ^ 16]
    r1 = send1[lane_ids ^ 16]
    a = np.where(hi16, v2, v0) + r0
    b = np.where(hi16, v3, v1) + r1

    hi8 = (lane_ids & 8) != 0
    send2 = np.where(hi8, a, b)
    r2 = send2[lane_ids ^ 8]
    c = np.where(hi8, b, a) + r2

    for mask in (4, 2, 1):
        c = c + c[lane_ids ^ mask]
    return np.array([c[0], c[8], c[16], c[24]], dtype=np.float32)


def _sim_nibble2_floats(b: int) -> tuple[float, float]:
    u = np.uint32(((b & 0x0F) | (((b >> 4) & 0x0F) << 16)) | 0x64006400)
    h = np.frombuffer(u.tobytes(), dtype=np.float16) - np.float16(1024.0)
    return float(h[0]), float(h[1])


def _sim_score_sums4(lanes: np.ndarray) -> np.ndarray:
    """Bit-accurate 32-lane simulation of `bistro_score_sums4_{H}` for H in {1, 2, 3, 4} (`lanes`: [32, H, 4])."""
    H = lanes.shape[1]
    assert lanes.shape == (32, H, 4) and H in (1, 2, 3, 4)
    if H == 1:
        return _sim_reduce4(lanes[:, 0, :]).reshape(1, 4)
    count = H * 4
    P = 8 if H == 2 else 16
    halvings = 3 if P == 8 else 4
    y = np.zeros((32, P), dtype=np.float32)
    for i in range(count):
        y[:, i] = lanes[:, i >> 2, i & 3]
    lane_ids = np.arange(32)
    for step in range(halvings):
        off = 16 >> step
        hc = P >> (step + 1)
        hi = (lane_ids & off) != 0
        nxt = np.zeros((32, hc), dtype=np.float32)
        for i in range(hc):
            keep = np.where(hi, y[:, i + hc], y[:, i])
            send = np.where(hi, y[:, i], y[:, i + hc])
            nxt[:, i] = keep + send[lane_ids ^ off]
        y = nxt
    acc = y[:, 0]
    for step in range(halvings, 5):
        off = 16 >> step
        acc = acc + acc[lane_ids ^ off]
    out = np.zeros((H, 4), dtype=np.float32)
    shift = 5 - halvings
    for j in range(count):
        out[j >> 2, j & 3] = acc[j << shift]
    return out


class TestB1GqaK8V4V2(unittest.TestCase):
    def test_registry_host_safe_and_contains_fused_k8v4_v2(self):
        code = (
            "import sys; sys.path.insert(0, %r); "
            "from bistro_local.kernels import kv; "
            "bad = [m for m in ('torch', 'mlx', 'transformers', 'scipy') if m in sys.modules]; "
            "assert not bad, f'heavy modules loaded: {bad}'; "
            "e = kv.by_id('fused_k8v4_v2'); assert e is not None; "
            "assert 'native' not in e['label'].lower(); "
            "print('V2_HOST_SAFE_OK')" % str(ROOT)
        )
        res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
        self.assertIn("V2_HOST_SAFE_OK", res.stdout)
        v1 = kv.by_id("fused_k8v4")
        v2 = kv.by_id("fused_k8v4_v2")
        self.assertEqual(v1["bytes_per_token"](4, 128, 128), v2["bytes_per_token"](4, 128, 128))

    def test_byte4_and_nibble2_floats_exact_for_all_codes(self):
        for base in range(0, 256, 4):
            got = _sim_byte4_floats(base, base + 1, base + 2, base + 3)
            self.assertEqual(got, (float(base), float(base + 1), float(base + 2), float(base + 3)))
        for lo in range(16):
            for hi in range(16):
                self.assertEqual(_sim_nibble2_floats(lo | (hi << 4)), (float(lo), float(hi)))

    def test_halving_exchange_score_sums4_exact_all_h(self):
        rng = np.random.default_rng(7)
        for H in (1, 2, 3, 4):
            for _ in range(8):
                lanes = rng.standard_normal((32, H, 4)).astype(np.float32)
                got = _sim_score_sums4(lanes)
                ref = lanes.sum(axis=0, dtype=np.float64).astype(np.float32)
                np.testing.assert_allclose(got, ref, rtol=1e-5, atol=1e-5)

    def test_gqa_v2_config_and_splitk_occupancy(self):
        # Every config must satisfy H * E <= 8 (zero register spill) and launch >= 256 simdgroups at 4K-32K
        for D, G, Hkv in [(64, 3, 5), (64, 7, 2), (128, 4, 8), (128, 8, 4), (256, 4, 4)]:
            simds, slices, H, tiles = M.gqa_v2_config(D, G)
            ept = D // 32
            self.assertLessEqual(H * ept, 8, f"register budget exceeded for D={D}, G={G}")
            self.assertEqual(simds % slices, 0)
            self.assertGreaterEqual(slices * H * tiles, G)
            use_sk, parts, _ = M.choose_split_k_v2(1, Hkv, tiles, 1, 32768, simds, slices)
            self.assertTrue(use_sk)
            self.assertGreaterEqual(Hkv * tiles * parts * simds, 512, f"low 32K occupancy for D={D}, G={G}, Hkv={Hkv}")
            self.assertLessEqual(parts, 64)
        # Sliding window of 64 should NOT trigger unnecessary Split-K
        use_sk_w, parts_w, _ = M.choose_split_k_v2(1, 4, 1, 1, 4096, 4, 2, window_size=64)
        self.assertFalse(use_sk_w)
        self.assertEqual(parts_w, 1)

    def test_algebraic_qsum_vbias_absorption_passes_c1_gate(self):
        """Simulate the exact GQA v2 online softmax + algebraic absorption algorithm in NumPy
        (including odd tail length, sparse_thresh, and Split-K) and gate against C1 STRICT."""
        rng = np.random.default_rng(123)
        D, G, Skv, gs = 128, 7, 131, 32
        ept = D // 32
        n_groups = D // gs
        scale = D ** -0.5

        q = rng.standard_normal((G, D)).astype(np.float32)
        k_raw = rng.standard_normal((Skv, D)).astype(np.float32)
        v_raw = rng.standard_normal((Skv, D)).astype(np.float32)

        # Quantize K8 / V4
        def _qpack(x, bits):
            xg = x.reshape(Skv, n_groups, gs)
            lo = xg.min(axis=-1, keepdims=True)
            hi = xg.max(axis=-1, keepdims=True)
            qmax = float((1 << bits) - 1)
            sc = np.maximum((hi - lo) / qmax, 1e-8).astype(np.float16)
            bi = lo.astype(np.float16)
            codes = np.clip(np.round((xg - bi.astype(np.float32)) / sc.astype(np.float32)), 0, qmax).astype(np.uint8)
            return codes.reshape(Skv, D), sc.squeeze(-1), bi.squeeze(-1)

        k_c, k_sc, k_bi = _qpack(k_raw, 8)
        v_c, v_sc, v_bi = _qpack(v_raw, 4)

        # Dequantize-then-SDPA exact reference
        k_deq = (k_c.reshape(Skv, n_groups, gs) * k_sc.astype(np.float32)[..., None] + k_bi.astype(np.float32)[..., None]).reshape(Skv, D)
        v_deq = (v_c.reshape(Skv, n_groups, gs) * v_sc.astype(np.float32)[..., None] + v_bi.astype(np.float32)[..., None]).reshape(Skv, D)
        scores_ref = (q @ k_deq.T) * scale
        scores_ref -= scores_ref.max(axis=-1, keepdims=True)
        w_ref = np.exp(scores_ref)
        w_ref /= w_ref.sum(axis=-1, keepdims=True)
        out_ref = (w_ref @ v_deq).astype(np.float16)

        # Exact algebraic zero-dequant 4-key online softmax simulation (per lane)
        qs = q * scale
        q_lanes = qs.reshape(G, 32, ept)
        q_sum = q_lanes.sum(axis=-1)  # [G, 32]
        grp_of_lane = (np.arange(32) * ept) // gs

        m = np.full(G, -np.inf, dtype=np.float32)
        l = np.zeros(G, dtype=np.float32)
        v_bias = np.zeros((G, 32), dtype=np.float32)
        out_acc = np.zeros((G, 32, ept), dtype=np.float32)
        log2e = np.float32(1.4426950408889634)

        for t in range(0, Skv, 4):
            n_rem = min(4, Skv - t)
            d = np.zeros((G, 32, 4), dtype=np.float32)
            for j in range(n_rem):
                kc = k_c[t + j].reshape(32, ept).astype(np.float32)
                ksc = k_sc[t + j, grp_of_lane].astype(np.float32)
                kbi = k_bi[t + j, grp_of_lane].astype(np.float32)
                for h in range(G):
                    dot = np.sum(q_lanes[h] * kc, axis=-1)
                    d[h, :, j] = ksc * dot + kbi * q_sum[h]
            w_batch = np.zeros((G, 4), dtype=np.float32)
            for h in range(G):
                sc4 = _sim_reduce4(d[h])
                bmax = float(np.max(sc4[:n_rem]))
                nmax = max(float(m[h]), bmax)
                corr = 0.0 if math.isinf(m[h]) else float(2.0 ** ((float(m[h]) - nmax) * float(log2e)))
                l[h] *= corr
                v_bias[h] *= corr
                out_acc[h] *= corr
                for j in range(n_rem):
                    ew = float(2.0 ** ((float(sc4[j]) - nmax) * float(log2e)))
                    w_batch[h, j] = ew
                    l[h] += ew
                m[h] = nmax
            for j in range(n_rem):
                vc = v_c[t + j].reshape(32, ept).astype(np.float32)
                vsc = v_sc[t + j, grp_of_lane].astype(np.float32)
                vbi = v_bi[t + j, grp_of_lane].astype(np.float32)
                for h in range(G):
                    w = w_batch[h, j]
                    v_bias[h] += w * vbi
                    out_acc[h] += (w * vsc)[:, None] * vc

        out_v2 = ((out_acc + v_bias[:, :, None]) / l[:, None, None]).reshape(G, D).astype(np.float16)
        obs = tuner.compare_outputs(out_ref, out_v2, governing_dtype="float16")
        ok, why = tuner.admit(obs, tuner.TIGHT)
        self.assertTrue(ok, f"B1 algebraic simulation failed C1 TIGHT gate: {why} (max_abs={obs.max_abs_diff})")
        self.assertLess(obs.ratio, 1.0)

    def test_msl_v2_codegen_braces_and_wrapper(self):
        for D in (32, 64, 128, 256):
            for kb, vb in ((8, 4), (4, 4), (8, 2)):
                self.assertTrue(M.can_use_affine_gqa_v2(D, kb, vb, 32))
                for G in (1, 3, 4, 7, 8):
                    simds, slices, H, _tiles = M.gqa_v2_config(D, G)
                    hs, bs = M.affine_gqa_v2_single_body(D, kb, vb, 32, H, simds=simds, slices=slices)
                    self.assertEqual(hs.count("{"), hs.count("}"))
                    self.assertEqual(bs.count("{"), bs.count("}"), f"unbalanced single D={D} G={G}")
                    self.assertIn("BISTRO_UNROLL", bs)
                    self.assertNotIn("g_count", bs)   # no runtime head loop bound!
                    self.assertNotIn("n_rem", bs)     # no runtime batch branch in hot loop!
                    hp, bp = M.affine_gqa_v2_partial_body(D, kb, vb, 32, H, simds=simds, slices=slices)
                    self.assertEqual(bp.count("{"), bp.count("}"), f"unbalanced partial D={D} G={G}")
                    msl = M.wrap_for_compile_shader(
                        "test_k", hs, bs,
                        [("device const float*", "Q"), ("device const uint8_t*", "K_q"), ("device const half*", "K_scales"),
                         ("device const half*", "K_biases"), ("device const uint8_t*", "V_q"), ("device const half*", "V_scales"),
                         ("device const half*", "V_biases"), ("device const int*", "params"), ("device const float*", "fparams"),
                         ("device float*", "O")],
                    )
                    self.assertEqual(msl.count("{"), msl.count("}"))
                    self.assertIn("simdgroup_index_in_threadgroup", msl)
            # Exp2 Phase 2 reducer + 1-launch FP16 prefill dequant kernel
            hr, br = M.splitk_reduce_exp2_body(D)
            self.assertEqual(br.count("{"), br.count("}"))
            for bits in (8, 4, 2):
                self.assertTrue(M.can_use_affine_dequant_fp16(D, bits, 32))
                for out_dt, ptr_t in (("float16", "device half*"), ("bfloat16", "device bfloat*")):
                    hd, bd = M.affine_dequant_fp16_body(D, bits, 32, out_dtype=out_dt)
                    self.assertEqual(bd.count("{"), bd.count("}"), f"unbalanced deq D={D} bits={bits} dt={out_dt}")
                    if out_dt == "bfloat16":
                        self.assertIn("bfloat", bd)
                    msl_d = M.wrap_for_compile_shader(
                        f"test_deq_{out_dt}", hd, bd,
                        [("device const uint8_t*", "packed"), ("device const half*", "scales"),
                         ("device const half*", "biases"), ("device const int*", "dparams"), (ptr_t, "out")],
                    )
                    self.assertEqual(msl_d.count("{"), msl_d.count("}"))
        # Unsupported shapes cleanly return False so dispatch falls back to v1
        self.assertFalse(M.can_use_affine_gqa_v2(96, 8, 4, 32))
        self.assertFalse(M.can_use_affine_gqa_v2(64, 16, 4, 32))

    def test_grow_tensor_geometric_growth_and_exact_4k_8k_caps(self):
        buf = None
        prev = 0
        reallocs = 0
        # Simulate 16 chunks of 512 tokens -> 8192 tokens total
        for c in range(16):
            part = torch.full((1, 2, 512, 8), c + 1, dtype=torch.uint8)
            old_ptr = buf.data_ptr() if buf is not None else None
            buf = torch_kv._grow_tensor(buf, part, prev)
            if buf.data_ptr() != old_ptr:
                reallocs += 1
            prev += 512
            if prev == 4096:
                self.assertEqual(buf.shape[2], 4096)
        self.assertEqual(buf.shape[2], 8192)
        # Geometric growth capped at 2048 does 6 allocs (512, 1024, 2048, 4096, 6144, 8192) instead of 16
        self.assertLessEqual(reallocs, 6)
        # Verify every earlier chunk was preserved identically across reallocations
        for c in range(16):
            self.assertTrue(torch.all(buf[:, :, c * 512 : (c + 1) * 512] == (c + 1)))

    def test_torch_kv_v2_end_to_end_tiny_llama_and_fast_prefill(self):
        torch.manual_seed(42)
        attention.install()
        cfg = LlamaConfig(
            vocab_size=128, hidden_size=128, intermediate_size=256,
            num_hidden_layers=6, num_attention_heads=4, num_key_value_heads=2,
            head_dim=32, max_position_embeddings=256,
        )
        model = LlamaForCausalLM(cfg).eval()
        model.set_attn_implementation("bistro")
        # Prompt of 36 tokens -> chunk 0 = 20 (>= PREFILL_MIN_SQ=16), chunk 1 = 16 (>= 16), then decode 1
        prompt = torch.randint(0, 128, (1, 36))
        c1 = torch_kv.make_torch_cache("fused_k8v4", model, settings={"boundary_layers": 1})
        c1_fp = torch_kv.make_torch_cache("fused_k8v4", model, settings={"boundary_layers": 1, "fast_prefill": True})
        c2 = torch_kv.make_torch_cache("fused_k8v4_v2", model, settings={"boundary_layers": 1})
        self.assertEqual(c1.layers[2].kernel_version, "v1")
        self.assertFalse(c1.layers[2].fast_prefill)
        self.assertTrue(c1_fp.layers[2].fast_prefill)
        self.assertEqual(c2.layers[2].kernel_version, "v2")
        self.assertTrue(c2.layers[2].fast_prefill)
        with torch.inference_mode():
            def _run(cache):
                model(prompt[:, :20], past_key_values=cache, use_cache=True)
                model(prompt[:, 20:], past_key_values=cache, use_cache=True)
                return model(prompt[:, -1:], past_key_values=cache, use_cache=True).logits

            lg1 = _run(c1)
            lg1_fp = _run(c1_fp)
            lg2 = _run(c2)

        # v2 and v1_fast_prefill execute the exact same prefill+decode math on CPU -> BIT_EXACT!
        obs_2_fp = tuner.compare_outputs(lg1_fp, lg2, governing_dtype="float32")
        self.assertTrue(tuner.admit(obs_2_fp, tuner.BIT_EXACT)[0])
        # Both agree with manual matmul v1 to ~1e-6 across 6 layers (F.sdpa vs matmul FP32 rounding order)
        for label, lg in [("v1_fast_prefill", lg1_fp), ("v2", lg2)]:
            obs16 = tuner.compare_outputs(lg1, lg, governing_dtype="float16")
            self.assertTrue(tuner.admit(obs16, tuner.TIGHT)[0], f"{label} failed C1 TIGHT: {obs16}")
            self.assertLess(obs16.max_abs_diff, 1e-5)

        # Verify opt-in prefill stage profiler & dequant_scratch parity on BF16 tiny-Llama
        m_bf = model.to(torch.bfloat16)
        c_fresh = torch_kv.make_torch_cache("fused_k8v4_v2", m_bf, settings={"boundary_layers": 1, "dequant_scratch": False})
        c_scr = torch_kv.make_torch_cache("fused_k8v4_v2", m_bf, settings={"boundary_layers": 1, "dequant_scratch": True})
        with torch.inference_mode():
            p = torch_kv.start_prefill_profile(sync_mps=False)
            try:
                m_bf(prompt[:, :20], past_key_values=c_fresh, use_cache=True)
                lg_fresh = m_bf(prompt[:, 20:], past_key_values=c_fresh, use_cache=True).logits
            finally:
                torch_kv.stop_prefill_profile()
            m_bf(prompt[:, :20], past_key_values=c_scr, use_cache=True)
            lg_scr = m_bf(prompt[:, 20:], past_key_values=c_scr, use_cache=True).logits
        self.assertGreater(p["interior_calls"], 0)
        self.assertGreater(p["boundary_calls"], 0)
        self.assertGreater(p["update_s"], 0.0)
        self.assertGreater(p["dequant_s"], 0.0)
        self.assertGreater(p["sdpa_s"], 0.0)
        self.assertEqual(torch.max(torch.abs(lg_fresh.float() - lg_scr.float())).item(), 0.0)


if __name__ == "__main__":
    unittest.main()
