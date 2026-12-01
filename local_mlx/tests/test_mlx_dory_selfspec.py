"""Tests for Task H3: Dory `per_loop` loop-0 self-speculative drafting.

CPU tests (`Loop0Gate`, architecture checks, host/execution routing) always run anywhere, including
headless sandboxes without a Metal device. Metal tests verify cache isolation, 200-token greedy
parity under & past the sliding window, and seeded sampled-mode distribution parity (KL / chi-square).
"""
from __future__ import annotations

import ctypes
import math
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

REPO = Path(__file__).resolve().parents[2]
for p in (str(REPO / "local_mlx"), str(REPO)):
    if p not in sys.path:
        sys.path.insert(0, p)


def _has_metal_device() -> bool:
    if sys.platform != "darwin":
        return False
    try:
        metal = ctypes.CDLL("/System/Library/Frameworks/Metal.framework/Metal")
        metal.MTLCreateSystemDefaultDevice.restype = ctypes.c_void_p
        return bool(metal.MTLCreateSystemDefaultDevice())
    except Exception:
        return False


if _has_metal_device():
    try:
        import mlx.core as mx
        import mlx.nn as nn
        HAS_METAL = True
    except Exception:
        mx = None
        nn = None
        HAS_METAL = False
else:
    mx = None
    nn = None
    HAS_METAL = False


def _tiny_dory_dict(mode: str = "per_loop", *, vocab_size: int = 32, sliding_window: int = 8) -> dict:
    return {
        "model_type": "dory",
        "vocab_size": vocab_size,
        "hidden_size": 64,
        "intermediate_size": 128,
        "num_hidden_layers": 6,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 16,
        "sliding_window": sliding_window,
        "n_input_layers": 2,
        "n_recurrent_layers": 2,
        "n_output_layers": 2,
        "n_recurrent_loops": 2,
        "recurrent_kv_cache_mode": mode,
        "ngpt_alpha_init": 0.05,
        "initializer_range": 0.0177,
        "layer_types": [
            "sliding_attention",
            "mlp",
            "sliding_attention",
            "mlp",
            "full_attention",
            "mlp",
        ],
        "tie_word_embeddings": False,
        "max_position_embeddings": 512,
    }


def _dory_4b_dict(mode: str = "per_loop") -> dict:
    layer_types = [
        "mlp" if i % 2 else ("full_attention" if i % 8 == 6 else "sliding_attention")
        for i in range(72)
    ]
    return {
        "model_type": "dory",
        "vocab_size": 131072,
        "hidden_size": 2560,
        "intermediate_size": 7168,
        "num_hidden_layers": 72,
        "num_attention_heads": 16,
        "num_key_value_heads": 4,
        "head_dim": 256,
        "sliding_window": 1024,
        "n_input_layers": 16,
        "n_recurrent_layers": 40,
        "n_output_layers": 16,
        "n_recurrent_loops": 2,
        "recurrent_kv_cache_mode": mode,
        "ngpt_alpha_init": 0.05,
        "initializer_range": 0.0177,
        "layer_types": layer_types,
        "tie_word_embeddings": False,
        "max_position_embeddings": 262144,
    }


def _init_scaled_dory(cfg: dict, seed: int = 17, *, rec_scale: float = 0.05):
    from mlx.utils import tree_flatten
    from bistro_local.mlx_models.dory import Model, ModelArgs

    mx.random.seed(seed)
    args = ModelArgs.from_dict(cfg)
    model = Model(args)
    new_params = []
    for k, v in tree_flatten(model.parameters()):
        if v.ndim >= 2:
            # Keep random weights modestly conditioned while giving loop 1 visible leverage.
            scale = 0.25 if any(f"layers.{i}." in k for i in range(args.n_input_layers, args.n_input_layers + args.n_recurrent_layers)) else 0.15
            new_params.append((k, (mx.random.normal(v.shape) * scale).astype(mx.float16)))
        elif k.endswith("_alpha"):
            new_params.append((k, mx.full(v.shape, args.initializer_range * rec_scale / max(args.ngpt_alpha_init, 1e-4), dtype=mx.float16)))
        else:
            new_params.append((k, mx.ones(v.shape, dtype=mx.float16) * (args.initializer_range if "logit_scale" in k or "sqk" in k or "s_gate" in k or "suv_" in k else 1.0)))
    model.load_weights(new_params, strict=False)
    model.eval()
    mx.eval(model.parameters())
    return args, model


class DorySelfSpecHostTests(unittest.TestCase):
    def test_supports_dory_loop0_and_layer_costs(self):
        from bistro_local.dory_selfspec import dory_layer_costs, is_dory_loop0_config, supports_dory_loop0

        cfg_4b = _dory_4b_dict("per_loop")
        self.assertTrue(is_dory_loop0_config(cfg_4b))
        ok, msg = supports_dory_loop0(cfg_4b)
        self.assertTrue(ok, msg)
        costs = dory_layer_costs(cfg_4b)
        self.assertEqual(costs["draft_blocks"], 72)
        self.assertEqual(costs["full_blocks"], 112)
        self.assertEqual(costs["shared_blocks"], 56)
        self.assertEqual(costs["verify_tail_blocks"], 56)
        self.assertAlmostEqual(costs["draft_ratio"], 72.0 / 112.0, places=6)

        # last_loop, 1-loop, non-Dory, and offload bundles are rejected cleanly.
        self.assertFalse(supports_dory_loop0(_dory_4b_dict("last_loop"))[0])
        one_loop = dict(cfg_4b, n_recurrent_loops=1)
        self.assertFalse(supports_dory_loop0(one_loop)[0])
        self.assertFalse(supports_dory_loop0({"model_type": "qwen3", "num_hidden_layers": 28})[0])
        offloaded = SimpleNamespace(config=cfg_4b, offload=object())
        ok_off, reason_off = supports_dory_loop0(offloaded)
        self.assertFalse(ok_off)
        self.assertIn("offload", reason_off.lower())

    def test_loop0_gate_adapts_k_and_switches_off_below_break_even(self):
        from bistro_local.dory_selfspec import Loop0Gate

        # 1) High acceptance scales k upward cleanly toward max_k.
        g_hi = Loop0Gate(max_k=4, draft_ratio=72.0 / 112.0)
        for _ in range(8):
            k = g_hi.choose_k()
            self.assertGreaterEqual(k, 1)
            g_hi.feedback(k, k)
        self.assertTrue(g_hi.enabled)
        self.assertGreaterEqual(g_hi.choose_k(), 3)

        # 2) Moderate acceptance (~0.4) loses to 72/112 draft overhead -> switches off!
        g_lo = Loop0Gate(max_k=4, draft_ratio=72.0 / 112.0, cooldown_base=16, cooldown_max=64)
        outcomes = [(2, 1), (2, 0), (2, 1), (2, 0)]  # p0 = 0.50, exp = 1.50 < cost ~1.658
        for prop, acc in outcomes:
            self.assertGreater(g_lo.choose_k(), 0)
            g_lo.feedback(prop, acc)
        self.assertFalse(g_lo.enabled)
        self.assertEqual(g_lo.switches_off, 1)
        # Spends cooldown_base - 1 calls at k == 0, then fires one 1-draft probe.
        ar_zeros = [g_lo.choose_k() for _ in range(15)]
        self.assertTrue(all(x == 0 for x in ar_zeros))
        self.assertEqual(g_lo.ar_steps, 15)
        self.assertEqual(g_lo.choose_k(), 1)
        self.assertEqual(g_lo.probes, 1)
        # Missing the probe doubles cooldown_limit and returns to off state.
        g_lo.feedback(1, 0)
        self.assertFalse(g_lo.enabled)
        self.assertEqual(g_lo.cooldown_limit, 32)
        self.assertEqual(g_lo.switches_off, 2)

    def test_host_options_and_execution_routing_for_self_early_exit(self):
        from bistro_local.engine import execution, host
        from bistro_local.engine.rpc import LoadSpec

        base_facts = {
            "name": "dory-test", "short_name": "dory-test", "params": 1_000_000, "layers": 72,
            "hidden": 2560, "heads": 16, "kv_heads": 4, "head_dim": 256, "max_context": 8192,
            "vocab": 131072, "dtype_stored": "float16", "quantized": None, "parts": [],
            "files": [], "has_gguf": [], "vision": False, "audio": False, "mtp": False,
            "recurrent_loop_spec": True, "sliding_window": 1024, "chat_template": True,
            "reasoning": False, "tool_format": None, "tools": False, "defaults": {},
            "family": "dory", "revision": "main", "trust_code_files": [], "moe": False,
            "backend": "mlx", "warnings": [],
        }
        backends_payload = [
            {"id": "mlx", "label": "MLX", "available": True, "why_not": "", "unified_memory": True, "device": "gpu"},
        ]
        with patch.object(host, "_model_info", return_value=base_facts), patch.object(host, "backends", return_value=backends_payload):
            opts_dory = host.options("fixture/dory-4b", "mlx")
        spec_row = next(r for r in opts_dory if r["key"] == "speculative.mode")
        self.assertEqual(spec_row["default"], "auto")
        self.assertIn("self · early exit", [c["value"] for c in spec_row["choices"]])

        qwen_facts = dict(base_facts, family="qwen3", recurrent_loop_spec=False)
        with patch.object(host, "_model_info", return_value=qwen_facts), patch.object(host, "backends", return_value=backends_payload):
            opts_qwen = host.options("fixture/qwen3", "mlx")
        qwen_spec = next(r for r in opts_qwen if r["key"] == "speculative.mode")
        self.assertNotIn("self · early exit", [c["value"] for c in qwen_spec["choices"]])

        # Mock dual/mlx_engine when Metal is unavailable so host-side configure & attach run cleanly.
        fake_kv_sys = SimpleNamespace(codec="off", resident_tokens=None, enabled=False, hot_cap=0, cold_cap=0)
        fake_ms = SimpleNamespace(kv_tiers=False)
        fake_sig = lambda **kw: "sig"
        fake_mlx_mod = SimpleNamespace(KV=fake_kv_sys, MS=fake_ms)
        fake_dual_mod = SimpleNamespace()
        fake_tiers = SimpleNamespace(signature=fake_sig)
        fake_serve_mod = SimpleNamespace(_kind=lambda b: "mlx")
        from bistro_local.engine import spec_auto

        patches = {
            "bistro_local.mlx_engine": fake_mlx_mod,
            "bistro_local.dual": fake_dual_mod,
            "bistro_local.kv_tiers": fake_tiers,
            "bistro_local.serve": fake_serve_mod,
        }
        if HAS_METAL:
            # patch.dict drops every module first imported inside its block, and MLX's C extensions can't be
            # imported twice in one process: import the real modules first and patch nothing.
            import bistro_local.dual, bistro_local.kv_tiers, bistro_local.mlx_engine, bistro_local.serve  # noqa: F401
            patches = {}
            kind = patch.object(bistro_local.serve, "_kind", return_value="mlx")  # the fixtures aren't MLXBundles
            kind.start()
            self.addCleanup(kind.stop)
        else:
            # Prevent `_mtp_gate` from importing `mlx.core` inside a headless/sandboxed host test.
            mtp_stub = patch.object(spec_auto, "_mtp_gate", return_value=(False, ""))
            mtp_stub.start()
            self.addCleanup(mtp_stub.stop)
        with patch.dict(sys.modules, patches):
            req = LoadSpec(
                "fixture/dory-4b",
                kv={"format": "full", "prefix_reuse": False, "disk": False},
                speculative={"mode": "self · early exit", "tokens": 4},
            )
            kv, spec_out, why = execution.configure(req, "mlx")
            kv.disk = False
            kv.reuse = False
            self.assertEqual(spec_out["mode"], "self · early exit")
            self.assertEqual(spec_out["tokens"], 4)
            self.assertNotIn("speculative", why)

            bad_bundle = SimpleNamespace(
                repo_id="qwen3", path=".", dtype_str="float16", sig="s", offload=None,
                model=SimpleNamespace(model_type="qwen3"), config={"model_type": "qwen3"},
            )
            bad_spec = {"mode": "self · early exit", "repo": "", "tokens": 4, "skip": 0.5}
            bad_why = {}
            with patch.object(execution, "_adapters"), patch.object(execution, "_attach_kernel_choice"):
                execution.attach(bad_bundle, "mlx", kv, bad_spec, bad_why, req)
            self.assertEqual(bad_bundle._engine_speculation["mode"], "off")
            self.assertIn("speculative", bad_why)

            good_bundle = SimpleNamespace(
                repo_id="dory", path=".", dtype_str="float16", sig="s", offload=None,
                model=SimpleNamespace(_bistro_kv_settings=None), config=_dory_4b_dict("per_loop"),
            )
            good_spec = {"mode": "self · early exit", "repo": "", "tokens": 4, "skip": 0.5}
            good_why = {}
            with patch.object(execution, "_adapters"), patch.object(execution, "_attach_kernel_choice"):
                execution.attach(good_bundle, "mlx", kv, good_spec, good_why, req)
            self.assertEqual(good_bundle._engine_speculation["mode"], "self · early exit", good_why)
            self.assertNotIn("speculative", good_why)

    def test_apply_processors_and_logprobs_matches_generate_step(self):
        import numpy as np
        from bistro_local import mlx_fast
        from bistro_local.dory_selfspec import _apply_processors_and_logprobs

        # Coexistence check: host-safe mlx_fast state remains valid alongside dory_selfspec.
        self.assertIn("mtp", mlx_fast.status()["defaults"])

        if HAS_METAL:
            raw_only = mx.array([[20.0, 20.0]], dtype=mx.float16)
            lp_raw = _apply_processors_and_logprobs(raw_only, [1, 2], None)
            self.assertEqual(lp_raw.dtype, mx.float16)

            logits = mx.array([[20.0, 20.0]], dtype=mx.bfloat16)
            lp = _apply_processors_and_logprobs(
                logits, [1, 2], [lambda _ctx, x: x + mx.array([[0.0, 0.03]], dtype=mx.float32)]
            )
            self.assertEqual(lp.dtype, mx.float32)
            self.assertEqual(int(mx.argmax(lp, axis=-1).item()), 1)
            return

        class _FakeArray:
            def __init__(self, arr):
                self.arr = np.asarray(arr)
                self.dtype = str(self.arr.dtype)

            def astype(self, dt):
                return _FakeArray(self.arr.astype(dt))

            def __sub__(self, other):
                return _FakeArray(self.arr - other.arr)

            def __add__(self, other):
                return _FakeArray(self.arr + (other.arr if isinstance(other, _FakeArray) else other))

        def _fake_logsumexp(x, axis=-1, keepdims=False):
            m = np.max(x.arr, axis=axis, keepdims=True)
            out = np.log(np.sum(np.exp(x.arr - m), axis=axis, keepdims=keepdims)) + (m if keepdims else m.squeeze(axis))
            return _FakeArray(out.astype(x.arr.dtype))

        fake_mx = SimpleNamespace(
            float32=np.float32,
            array=lambda v: _FakeArray(np.asarray(v)),
            logsumexp=_fake_logsumexp,
        )
        fake_mlx = SimpleNamespace(core=fake_mx)
        raw = _FakeArray(np.array([[20.0, 20.0]], dtype=np.float16))
        with patch.dict(sys.modules, {"mlx": fake_mlx, "mlx.core": fake_mx}):
            lp_no_proc = _apply_processors_and_logprobs(raw, [1, 2], None)
            lp = _apply_processors_and_logprobs(
                raw, [1, 2], [lambda _ctx, x: x + np.array([[0.0, 0.004]], dtype=np.float32)]
            )
        self.assertEqual(lp_no_proc.dtype, "float16")
        self.assertEqual(lp.dtype, "float32")
        self.assertEqual(int(np.argmax(lp.arr, axis=-1).item()), 1)

    def test_loop0_gate_conditional_survival_and_greedy_matches_model_logprobs(self):
        import numpy as np
        from bistro_local import dory_selfspec
        from bistro_local.dory_selfspec import Loop0Gate, _pick_next_token

        # M review check: `feedback` breaks on `accepted < j`, so depth_p[j] estimates
        # conditional P(A >= j+1 | A >= j); expected_gain must multiply rather than sum.
        g = Loop0Gate(max_k=2, draft_ratio=0.5, warmup_rounds=1, margin=0.0)
        g.feedback(2, 0)  # depth 0: 0/1; depth 1: untouched (`accepted < 1`)
        g.feedback(2, 2)  # depth 0: 1/2 -> 0.5; depth 1: 1/1 -> 1.0
        # Exact E[min(A, 2) + 1] across those two rounds is (1 + 3) / 2 = 2.0.
        cycle_cost = 2 * g._cost_model()[0] + (g._cost_model()[1] + g._cost_model()[2] * 2)
        self.assertAlmostEqual(g.expected_gain(2) * cycle_cost, 2.0, places=6)

        if HAS_METAL:
            logits = mx.array([[0.2783203125, 0.2802734375] + [0.0] * 30], dtype=mx.float16)
            tok, probs = _pick_next_token(logits, [1], None, greedy=True, dist_fn=None)
            expected = int(mx.argmax(logits - mx.logsumexp(logits, axis=-1, keepdims=True), axis=-1).item())
            self.assertIsNone(probs)
            self.assertEqual(tok, expected)
            return

        class _Arr:
            def __init__(self, a):
                self.a = np.asarray(a)
                self.dtype = str(self.a.dtype)

            def __sub__(self, other):
                return _Arr(self.a - other.a)

            def item(self):
                return self.a.item()

        def _lse(x, axis=-1, keepdims=False):
            m = np.max(x.a.astype(np.float32), axis=axis, keepdims=True)
            out = np.log(np.sum(np.exp(x.a.astype(np.float32) - m), axis=axis, keepdims=keepdims)) + (
                m if keepdims else m.squeeze(axis)
            )
            return _Arr(out.astype(x.a.dtype))

        called = {"lse": 0}

        def _counted_lse(x, axis=-1, keepdims=False):
            called["lse"] += 1
            return _lse(x, axis=axis, keepdims=keepdims)

        fake_mx = SimpleNamespace(
            float32=np.float32,
            array=lambda v: _Arr(v),
            logsumexp=_counted_lse,
            argmax=lambda x, axis=-1: _Arr(np.argmax(x.a, axis=axis)),
        )
        with patch.dict(sys.modules, {"mlx": SimpleNamespace(core=fake_mx), "mlx.core": fake_mx}):
            # Mirrors seed=108 step 75 (0.2802734375 vs 0.2783203125 -> float16 logsumexp ties at argmax 0).
            tok, probs = _pick_next_token(
                _Arr(np.array([[0.2783203125, 0.2802734375] + [0.0] * 30], dtype=np.float16)),
                [1],
                None,
                greedy=True,
                dist_fn=None,
            )
        self.assertIsNone(probs)
        self.assertEqual(called["lse"], 1)
        self.assertEqual(tok, 0)

    def test_self_spec_generate_populates_stats_on_early_eos_break(self):
        from bistro_local import dory_selfspec

        # Regression test for early consumer `break` (e.g. `mlx_chat.py` `if tok in eos: break`):
        # `stats_out` must already be populated before yielding and on `GeneratorExit`, never `{}`.
        class _DummyCache:
            def __init__(self, off=1):
                self.offset = off
                self.state = []

        fake_part = SimpleNamespace(
            in_idx=[0], rec_idx=[1], out_idx=[2], shared_idx=[0, 1], tail_idx=[1, 2],
            plan={(0, 0): 0, (1, 0): 1, (2, 0): 2}, out_layer_to_pos={2: 0},
            num_loops=2, num_layers=3, lo=1, hi=2,
        )
        fake_model = SimpleNamespace(
            args=SimpleNamespace(
                model_type="dory", n_input_layers=1, n_recurrent_layers=1, n_output_layers=1,
                n_recurrent_loops=2, num_hidden_layers=3,
            ),
            backbone=SimpleNamespace(layers=[]),
        )

        class _DummyArr:
            def __getitem__(self, item):
                return self

        fake_mx = SimpleNamespace(
            int32="int32",
            eval=lambda *a, **k: None,
            array=lambda *a, **k: _DummyArr(),
            argmax=lambda x, axis=-1: SimpleNamespace(item=lambda: 99),
        )
        fake_mlx_engine = SimpleNamespace(
            can_rollback_cache=lambda cache: True,
            snapshot_cache_rollback=lambda *a, **k: [],
            rollback_cache=lambda *a, **k: None,
        )
        stats: dict = {}
        with (
            patch.dict(
                sys.modules,
                {"mlx": SimpleNamespace(core=fake_mx), "mlx.core": fake_mx, "bistro_local.mlx_engine": fake_mlx_engine},
            ),
            patch.object(dory_selfspec.DoryCachePartition, "from_model", return_value=fake_part),
            patch.object(dory_selfspec, "build_draft_out_caches", return_value=[_DummyCache(1)]),
            patch.object(dory_selfspec, "draft_step", return_value=(None, None, _DummyArr())),
            patch.object(dory_selfspec, "verify_tail", return_value=(_DummyArr(), None)),
            patch.object(dory_selfspec, "_pick_next_token", return_value=(99, None)),
            patch.object(dory_selfspec, "_apply_processors_and_logprobs", return_value=_DummyArr()),
            patch.object(dory_selfspec, "record_s1_step", return_value=[]),
            patch.object(dory_selfspec, "undo_s1_steps", return_value=None),
            patch.object(dory_selfspec, "_compact_rotating_cache", return_value=None),
        ):
            gen = dory_selfspec.self_spec_generate(
                fake_model, [_DummyCache(1), _DummyCache(1), _DummyCache(1)], [1, 2],
                max_tokens=16, max_k=2, eos={99}, stats_out=stats,
            )
            emitted = []
            for tok, _flag in gen:
                emitted.append(tok)
                if tok == 99:
                    # Inspect `stats` BEFORE closing `gen`, mirroring `mlx_chat.py` after `break`.
                    self.assertEqual(stats.get("rounds"), 1)
                    self.assertEqual(stats.get("draft_proposed"), 1)
                    self.assertEqual(stats.get("draft_accepted"), 1)
                    break
            self.assertEqual(emitted, [99])
            gen.close()
            self.assertEqual(stats.get("rounds"), 1)
            self.assertEqual(stats.get("draft_proposed"), 1)


@unittest.skipUnless(HAS_METAL, "requires Apple Silicon Metal device")
class DorySelfSpecMetalTests(unittest.TestCase):
    def test_cache_partition_and_draft_out_isolation(self):
        from bistro_local.dory_selfspec import (
            DoryCachePartition,
            build_draft_out_caches,
            draft_step,
            self_spec_prefill,
        )

        cfg = _tiny_dory_dict("per_loop", vocab_size=32, sliding_window=8)
        _, model = _init_scaled_dory(cfg, seed=11)
        part = DoryCachePartition.from_model(model)
        main_cache = model.make_cache()
        self.assertEqual(len(part.shared_idx) + len(part.tail_idx), len(main_cache))
        self.assertEqual(set(part.shared_idx) & set(part.tail_idx), set())

        draft_out = self_spec_prefill(model, main_cache, [1, 2, 3, 4, 5], part=part)
        self.assertEqual(len(draft_out), len(part.out_idx))
        for pos, idx in enumerate(part.out_idx):
            self.assertIsNot(draft_out[pos], main_cache[idx])
            self.assertEqual(draft_out[pos].offset, 5)
            self.assertEqual(main_cache[idx].offset, 5)
            # Loop-0 draft_out K/V came from state0 rather than loop-1 state1, so keys must differ.
            k_diff = mx.max(mx.abs(draft_out[pos].keys[..., :5, :] - main_cache[idx].keys[..., :5, :])).item()
            self.assertGreater(k_diff, 1e-4)

        # Running one draft_step leaves verify-only tail untouched while advancing shared + draft_out.
        before_tail = [c.offset for c in (main_cache[i] for i in part.tail_idx)]
        draft_step(model, part, main_cache, draft_out, 6)
        self.assertEqual([c.offset for c in (main_cache[i] for i in part.tail_idx)], before_tail)
        self.assertTrue(all(main_cache[i].offset == 6 for i in part.shared_idx))
        self.assertTrue(all(c.offset == 6 for c in draft_out))

        # Cloning helper also returns detached buffers when building draft_out post-prefill.
        cloned_out = build_draft_out_caches(part, main_cache)
        for pos, idx in enumerate(part.out_idx):
            self.assertIsNot(cloned_out[pos], main_cache[idx])
            self.assertEqual(cloned_out[pos].offset, main_cache[idx].offset)

    def _assert_replay_greedy_parity(
        self, model, prompt: list[int], plain_toks: list[int], spec_toks: list[int], *, tie_tol: float = 5e-3, label: str = ""
    ) -> None:
        self.assertEqual(len(spec_toks), len(plain_toks), f"{label}: token count mismatch")
        p_raw = model(mx.array(list(prompt) + list(plain_toks[:-1]))[None], cache=model.make_cache())[0, len(prompt) - 1:]
        p_lp = (p_raw - mx.logsumexp(p_raw, axis=-1, keepdims=True)).astype(mx.float32)
        p_sorted = mx.sort(p_lp, axis=-1)
        min_margin = float(mx.min(p_sorted[:, -1] - p_sorted[:, -2]).item())
        if min_margin > tie_tol:
            self.assertEqual(spec_toks, plain_toks, f"{label}: unexpected divergence with min_margin={min_margin:.5f}")
            return
        if spec_toks == plain_toks:
            return

        # Near-tie exists: first differing step must lie within `tie_tol` on plain logits, and every
        # emitted token must pass clean teacher-forced sequential replay within `tie_tol`.
        t0 = next(i for i, (a, b) in enumerate(zip(plain_toks, spec_toks)) if a != b)
        p_best_t0 = float(mx.max(p_lp[t0]).item())
        p_spec_t0 = float(p_lp[t0, spec_toks[t0]].item())
        self.assertLessEqual(
            p_best_t0 - p_spec_t0,
            tie_tol,
            f"{label}: first divergence at step {t0} exceeds near-tie tolerance ({p_best_t0 - p_spec_t0:.6f} > {tie_tol})",
        )

        s_raw = model(mx.array(list(prompt) + list(spec_toks[:-1]))[None], cache=model.make_cache())[0, len(prompt) - 1:]
        s_lp = (s_raw - mx.logsumexp(s_raw, axis=-1, keepdims=True)).astype(mx.float32)
        s_best = mx.max(s_lp, axis=-1)
        s_chosen = mx.take_along_axis(s_lp, mx.array(spec_toks)[:, None], axis=-1)[:, 0]
        worst_gap = float(mx.max(s_best - s_chosen).item())
        self.assertLessEqual(
            worst_gap,
            tie_tol,
            f"{label}: replay-greedy failed (worst gap {worst_gap:.6f} > {tie_tol})",
        )

    def test_greedy_200_tokens_under_and_past_window(self):
        from mlx_lm.generate import generate_step
        from bistro_local.dory_selfspec import Loop0Gate, self_spec_generate

        cfg = _tiny_dory_dict("per_loop", vocab_size=32, sliding_window=8)
        # Keep rec_scale tiny in subtest 1 (high acceptance) and larger in subtest 2 (frequent rejections + gate shutoff).
        for rec_scale, prompt, force_stay_on in (
            (0.05, [1, 2, 3, 4], True),                       # starts < W=8, crosses W=8 across 200 tokens
            (0.85, [(i * 7 + 1) % 32 for i in range(13)], False),  # starts > W=8, exercises rejections + adaptive gate
        ):
            _, model = _init_scaled_dory(cfg, seed=23 + int(rec_scale * 100), rec_scale=rec_scale)
            plain_cache = model.make_cache()
            plain_toks = [int(t) for t, _ in generate_step(mx.array(prompt), model, max_tokens=200, prompt_cache=plain_cache)]
            self.assertEqual(len(plain_toks), 200)

            spec_cache = model.make_cache()
            gate = Loop0Gate(
                max_k=4,
                draft_ratio=6.0 / 8.0,
                warmup_rounds=4,
                margin=0.0 if force_stay_on else 1.02,
                cooldown_base=16,
                cooldown_max=64,
            )
            stats = {}
            spec_pairs = list(
                self_spec_generate(
                    model, spec_cache, prompt, 200,
                    max_k=4, sampler=None, gate=gate, stats_out=stats,
                )
            )
            spec_toks = [t for t, _ in spec_pairs]
            self._assert_replay_greedy_parity(
                model, prompt, plain_toks, spec_toks,
                tie_tol=5e-3, label=f"rec_scale={rec_scale}, prompt_len={len(prompt)}",
            )
            expected_max_off = len(prompt) + len(spec_toks) - 1
            self.assertTrue(all(c.offset <= expected_max_off for c in spec_cache))
            self.assertGreater(stats["rounds"], 0)
            if not force_stay_on and stats["accept_rate"] < 0.70:
                self.assertGreater(stats["switches_off"] + stats["ar_steps"], 0)

        # Boundary checks: exact max_tokens cut inside an all-accept batch & EOS cutoff.
        _, m_short = _init_scaled_dory(cfg, seed=31, rec_scale=0.02)
        p_short = [1, 2, 3]
        plain_3 = [int(t) for t, _ in generate_step(mx.array(p_short), m_short, max_tokens=3, prompt_cache=m_short.make_cache())]
        c_short = m_short.make_cache()
        spec_3 = list(self_spec_generate(m_short, c_short, p_short, 3, max_k=4, gate=Loop0Gate(max_k=4, margin=0.0)))
        self.assertEqual([t for t, _ in spec_3], plain_3)
        self.assertTrue(all(c.offset <= len(p_short) + 3 - 1 for c in c_short))

    def test_sampled_mode_distribution_matches_plain(self):
        from mlx_lm.generate import generate_step
        from mlx_lm.sample_utils import make_sampler
        from bistro_local.dory_selfspec import Loop0Gate, make_mlx_probs_fn, self_spec_generate

        vocab = 8
        cfg = _tiny_dory_dict("per_loop", vocab_size=vocab, sliding_window=8)
        # Moderate recurrent delta so loop-0 draft q intentionally differs from full-2-loop p,
        # exercising both accept(min(1, p/q)) and residual resampling norm(max(p - q, 0)).
        _, model = _init_scaled_dory(cfg, seed=41, rec_scale=0.65)
        prompt = [1, 2, 3, 4, 5, 6, 7, 1, 2, 3]  # crosses window W=8
        temp = 0.85
        top_p = 0.92
        sampler = make_sampler(temp=temp, top_p=top_p)
        probs_fn = make_mlx_probs_fn(temp=temp, top_p=top_p)

        # Exact target next-token distribution at offset len(prompt) + 1 (plain 1-token vs spec 2-token second token).
        n_trials = 500
        plain_counts = [0] * vocab
        spec_counts = [0] * vocab
        plain_second = [0] * vocab
        spec_second = [0] * vocab

        for i in range(n_trials):
            mx.random.seed(10_000 + i)
            cp = model.make_cache()
            toks_p = [int(t) for t, _ in generate_step(mx.array(prompt), model, max_tokens=2, sampler=sampler, prompt_cache=cp)]
            plain_counts[toks_p[0]] += 1
            plain_second[toks_p[1]] += 1

            mx.random.seed(20_000 + i)
            cs = model.make_cache()
            gate = Loop0Gate(max_k=2, margin=0.0, warmup_rounds=1, warmup_k=2)
            toks_s = [
                int(t)
                for t, _ in self_spec_generate(
                    model, cs, prompt, 2,
                    max_k=2, sampler=sampler, probs_fn=probs_fn, temp=temp, gate=gate,
                )
            ]
            spec_counts[toks_s[0]] += 1
            spec_second[toks_s[1]] += 1

        def _chi2_and_kl(c_a: list[int], c_b: list[int]) -> tuple[float, float]:
            tot_a, tot_b = float(sum(c_a)), float(sum(c_b))
            chi2 = 0.0
            kl = 0.0
            for a, b in zip(c_a, c_b):
                if a + b == 0:
                    continue
                pa = (a + 0.5) / (tot_a + 0.5 * vocab)
                pb = (b + 0.5) / (tot_b + 0.5 * vocab)
                kl += pa * math.log(pa / pb)
                exp_b = (a + b) * 0.5
                chi2 += ((a - exp_b) ** 2 + (b - exp_b) ** 2) / max(1.0, exp_b)
            return chi2, kl

        chi2_1, kl_1 = _chi2_and_kl(plain_counts, spec_counts)
        chi2_2, kl_2 = _chi2_and_kl(plain_second, spec_second)
        # With df <= 7, chi2 critical at p=0.001 is 24.32; genuine lossless match is typically < 15 & KL < 0.03.
        self.assertLess(kl_1, 0.04, f"Token-1 KL too high ({kl_1:.4f}, plain={plain_counts}, spec={spec_counts})")
        self.assertLess(kl_2, 0.04, f"Token-2 KL too high ({kl_2:.4f}, plain={plain_second}, spec={spec_second})")
        self.assertLess(chi2_1, 24.5, f"Token-1 chi2={chi2_1:.2f} too high (plain={plain_counts}, spec={spec_counts})")
        self.assertLess(chi2_2, 24.5, f"Token-2 chi2={chi2_2:.2f} too high (plain={plain_second}, spec={spec_second})")

    def test_app_decode_job_loop0_self_spec_end_to_end(self):
        import queue
        import threading
        from mlx_lm.sample_utils import make_sampler
        from bistro_local import kv_tiers, mlx_chat, mlx_engine

        orig_kv_tiers = mlx_engine.MS.kv_tiers
        orig_kv_enabled = kv_tiers.KV.enabled
        self.addCleanup(setattr, mlx_engine.MS, "kv_tiers", orig_kv_tiers)
        self.addCleanup(setattr, kv_tiers.KV, "enabled", orig_kv_enabled)
        mlx_engine.MS.kv_tiers = False
        kv_tiers.KV.enabled = False

        cfg = _tiny_dory_dict("per_loop", vocab_size=32, sliding_window=8)
        _, model = _init_scaled_dory(cfg, seed=53, rec_scale=0.05)
        bundle = SimpleNamespace(
            model=model,
            tokenizer=SimpleNamespace(),
            config=cfg,
            model_type="dory",
            repo_id="fixture/tiny-dory",
            sig="tiny-dory-e2e",
            draft=None,
            offload=None,
            weight_bytes=1 << 20,
            bytes_per_token=1024,
            last_used=0.0,
            _engine_speculation={"mode": "self · early exit", "repo": "", "tokens": 4, "skip": 0.5},
        )
        prompt = [1, 2, 3, 4, 5, 6, 7, 1, 2, 3, 4]  # crosses window W=8

        def run_job(self_spec_k: int) -> tuple[list[int], dict]:
            mlx_chat.STOP_EVENT.clear()
            g = {
                "sampler": make_sampler(temp=0.0),
                "procs": [],
                "max_new": 32,
                "eos": set(),
                "pld": 0,
                "self_spec": self_spec_k,
                "greedy": True,
                "temp": 0.0,
                "seed": 0,
                "stop": threading.Event(),
            }
            q: queue.Queue = queue.Queue()
            mlx_engine.EXEC.submit(mlx_chat._decode_job, bundle, list(prompt), g, q)
            toks: list[int] = []
            end_stats = None
            err = None
            while True:
                kind, val = q.get()
                if kind == "tok":
                    toks.append(int(val))
                elif kind == "end":
                    end_stats = val
                elif kind == "error":
                    err = val
                elif kind == "done":
                    break
            if err is not None:
                raise err
            assert end_stats is not None
            return toks, end_stats

        plain_toks, _plain_stats = run_job(0)
        spec_toks, spec_stats = run_job(4)
        self.assertEqual(spec_stats["draft_src"], "loop-0")
        self.assertGreater(spec_stats["from_draft"], 0)
        self.assertIn("self_spec", spec_stats)
        self.assertGreater(spec_stats["self_spec"]["draft_proposed"], 0)
        self.assertGreater(spec_stats["self_spec"]["draft_accepted"], 0)
        self._assert_replay_greedy_parity(
            model, prompt, plain_toks, spec_toks, tie_tol=5e-3, label="app_decode_job_e2e",
        )


if __name__ == "__main__":
    unittest.main()
