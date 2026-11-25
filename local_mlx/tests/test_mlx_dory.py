"""Tests for Task H2: MLX `dory` port (PR #1988 vs dory-mlx parity), registry/tokenizer/AutoConfig
fallbacks, cache-count != layer-count handling, and bounded RotatingKVCache/PackedMLXCache rollback.

Host/CPU tests run anywhere (`unittest`); Metal forward/rollback tests run on Apple Silicon hosts and skip cleanly
in headless sandboxes lacking a Metal device.
"""
from __future__ import annotations

import ctypes
import copy
import json
import math
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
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


def _tiny_dory_dict(mode: str = "per_loop") -> dict:
    return {
        "model_type": "dory",
        "vocab_size": 128,
        "hidden_size": 64,
        "intermediate_size": 128,
        "num_hidden_layers": 6,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 16,
        "sliding_window": 8,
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
        "max_position_embeddings": 256,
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


def _build_minimal_tokenizer(directory: Path) -> None:
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    tok_obj = Tokenizer(
        models.WordLevel(
            {"<unk>": 0, "<s>": 1, "</s>": 2, "hello": 3, "world": 4, "dory": 5},
            unk_token="<unk>",
        )
    )
    tok_obj.pre_tokenizer = pre_tokenizers.Whitespace()
    PreTrainedTokenizerFast(
        tokenizer_object=tok_obj,
        unk_token="<unk>",
        bos_token="<s>",
        eos_token="</s>",
    ).save_pretrained(directory)


class DoryHostCPUTests(unittest.TestCase):
    def test_mlx_models_registry_and_upstream_precedence(self):
        from bistro_local import mlx_models, native, registration
        from bistro_local.engine import catalog

        self.assertTrue(mlx_models.has_model("dory"))
        self.assertFalse(mlx_models.has_model("llama"))
        self.assertFalse(mlx_models.has_model("../escape"))
        self.assertEqual(registration._group("backbone.layers.1.mixer.gate_up_proj.weight"), "mlp")
        self.assertEqual(registration._group("backbone.layers.0.mixer.qkvg_proj.weight"), "attention")

        # When upstream mlx_lm ships `mlx_lm.models.dory`, local registration stays inactive.
        fake_spec = SimpleNamespace(name="mlx_lm.models.dory")
        with patch("importlib.util.find_spec", side_effect=lambda name, *a: fake_spec if name == "mlx_lm.models.dory" else None):
            self.assertFalse(mlx_models.register("dory"))

        # Idle-host routing & catalog detect `dory` without importing mlx.
        if native._has_model("mlx_lm", "llama"):  # only when mlx_lm is installed in env
            self.assertTrue(catalog._model_module("mlx_lm", "dory"))
            self.assertTrue(native._has_model("mlx_lm", "dory"))
            self.assertFalse(native.wants({"model_type": "dory"}))
            with patch("platform.system", return_value="Darwin"), patch("platform.machine", return_value="arm64"):
                rt = registration._runtime(
                    {"model_type": "dory"},
                    [{"name": "model-00001-of-00002.safetensors"}],
                    None,
                )
                self.assertEqual(rt, "mlx")

        # Missing mlx_lm still returns False safely.
        with patch("importlib.util.find_spec", return_value=None):
            self.assertFalse(catalog._model_module("mlx_lm", "dory"))
            self.assertFalse(native._has_model("mlx_lm", "dory"))

    def test_sources_local_cites_pr1988_and_dory_mlx(self):
        from bistro_local.sources_local import LOCAL_SOURCES

        entries = [item for _, rows in LOCAL_SOURCES for item in rows]
        urls = [url for _, _, url in entries]
        self.assertIn("https://github.com/ml-explore/mlx-lm/pull/1988", urls)
        self.assertIn("https://github.com/internet-projects/dory-mlx", urls)
        dory_src = REPO / "local_mlx" / "bistro_local" / "mlx_models" / "dory.py"
        self.assertIn("Copyright © 2026 Apple Inc.", dory_src.read_text())

    def test_kv_geometry_handles_cache_count_distinct_from_layer_count(self):
        from bistro_local.engine.execution import KVSettings
        from bistro_local.engine.kv_geometry import layout, model_from_config
        from bistro_local.engine.launch_plan import cache_projection

        # per_loop: 72 layers (36 mlp) -> 8 + 20*2 + 8 = 56 KV caches (14 full, 42 sliding).
        cfg_per = _dory_4b_dict("per_loop")
        m_per = model_from_config(cfg_per) | {"dtype_stored": "bfloat16"}
        g_per = layout(m_per, "mlx", 2, KVSettings(format="mlx-affine-k8-v4", boundary_layers=2))
        self.assertEqual(len(g_per.layers), 56)
        self.assertEqual(g_per.counts, {"full": 14, "sliding": 42, "fixed": 0, "none": 36})
        self.assertEqual(g_per.fixed, 0)
        self.assertEqual([l.index for l in g_per.layers if l.format == "full"], [0, 1, 54, 55])

        proj_per = cache_projection(m_per, "mlx", "keep", 2048, KVSettings())
        self.assertEqual(proj_per["growth_bytes_per_token"], 14 * 4 * (256 + 256) * 2)

        # last_loop: 72 layers -> 8 + 20 + 8 = 36 KV caches; recurrent sliding layers promote to full.
        cfg_last = _dory_4b_dict("last_loop")
        m_last = model_from_config(cfg_last) | {"dtype_stored": "bfloat16"}
        g_last = layout(m_last, "mlx", 2, KVSettings())
        self.assertEqual(len(g_last.layers), 36)
        self.assertEqual(g_last.counts, {"full": 24, "sliding": 12, "fixed": 0, "none": 36})
        proj_last = cache_projection(m_last, "mlx", "keep", 2048, KVSettings())
        self.assertEqual(proj_last["growth_bytes_per_token"], 24 * 4 * (256 + 256) * 2)

        # Non-loop model with cacheless layers still excludes mlp from KV count.
        plain_cfg = {
            "model_type": "custom_hybrid_test",
            "hidden_size": 128,
            "num_hidden_layers": 4,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 32,
            "sliding_window": 16,
            "layer_types": ["full_attention", "mlp", "sliding_attention", "mlp"],
        }
        g_plain = layout(model_from_config(plain_cfg) | {"dtype_stored": "float16"}, "mlx", 2, KVSettings())
        self.assertEqual(len(g_plain.layers), 2)
        self.assertEqual(g_plain.counts, {"full": 1, "sliding": 1, "fixed": 0, "none": 2})

    def test_tokenizer_and_autoconfig_dict_fallback_general_architecture(self):
        from bistro_local import mlx_compat

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = {"model_type": "unlisted_test_arch", "vocab_size": 16, "hidden_size": 32}
            (root / "config.json").write_text(json.dumps(cfg))
            _build_minimal_tokenizer(root)

            loaded_cfg = mlx_compat.load_config_dict_fallback(root)
            self.assertEqual(loaded_cfg, cfg)

            tok = mlx_compat.load_hf_tokenizer(root)
            self.assertEqual(tok.encode("hello dory", add_special_tokens=False), [3, 5])

            # Explicit failure branch: AutoTokenizer.from_pretrained raising ValueError/StrictDataclassError
            # must fall back to PreTrainedTokenizerFast when tokenizer.json exists.
            from huggingface_hub.errors import StrictDataclassError
            for exc in (ValueError("Unrecognized configuration class"), KeyError("unlisted"), StrictDataclassError("bad field")):
                with patch("transformers.AutoTokenizer.from_pretrained", side_effect=exc):
                    tok_fb = mlx_compat.load_hf_tokenizer(root)
                    self.assertEqual(tok_fb.encode("hello dory", add_special_tokens=False), [3, 5])

            # Test install_tokenizer_fallback proxy in mlx_lm.tokenizer_utils without Metal device init.
            fake_tu = SimpleNamespace(AutoTokenizer=SimpleNamespace(
                from_pretrained=lambda *a, **kw: (_ for _ in ()).throw(ValueError("missing model_type"))
            ))
            fake_mlx_lm = SimpleNamespace(tokenizer_utils=fake_tu)
            with patch.dict(sys.modules, {"mlx_lm": fake_mlx_lm, "mlx_lm.tokenizer_utils": fake_tu}):
                mlx_compat.install_tokenizer_fallback()
                tok_pr = fake_tu.AutoTokenizer.from_pretrained(root)
                self.assertEqual(tok_pr.encode("hello dory", add_special_tokens=False), [3, 5])

            # Without tokenizer.json, genuine AutoTokenizer errors still surface.
            bare = root / "no_json"
            bare.mkdir()
            (bare / "config.json").write_text(json.dumps(cfg))
            with self.assertRaises(Exception):
                mlx_compat.load_hf_tokenizer(bare)

            # Eval TorchEngine handles dict config fallback cleanly too.
            from bistro_local.evals import engines
            captured = {}

            class _FakeModel:
                def to(self, dev):
                    return self

                def eval(self):
                    return self

            def _fake_from_pretrained(src, **opts):
                captured["src"] = src
                captured["opts"] = dict(opts)
                return _FakeModel()

            recipe = {"path": str(root), "execution": {"attention": "sdpa"}}
            with patch("transformers.AutoModelForCausalLM.from_pretrained", side_effect=_fake_from_pretrained), \
                 patch.object(engines, "_matching_metal_load", return_value=recipe), \
                 patch.object(engines, "resolve_model", return_value=str(root)), \
                 patch.object(engines._Base, "_setup", return_value=None), \
                 patch.object(engines.TorchEngine, "_depth_parts", return_value=None), \
                 patch.object(engines.TorchEngine, "_activate_measurement", return_value=None):
                engines.TorchEngine(str(root), device="cpu")
            self.assertNotIn("config", captured["opts"])
            self.assertEqual(captured["opts"]["attn_implementation"], "sdpa")


if HAS_METAL:
    def _build_dory_mlx_reference():
        """Verbatim reference from `internet-projects/dory-mlx` (`dory_mlx/model.py`, Apache-2.0) in float32."""
        from dataclasses import dataclass
        from functools import partial
        from typing import Any, Dict, List, Optional
        from mlx_lm.models.base import BaseModelArgs
        from mlx_lm.models.cache import KVCache

        @dataclass
        class RefModelArgs(BaseModelArgs):
            model_type: str = "dory"
            vocab_size: int = 131072
            hidden_size: int = 2560
            intermediate_size: int = 7168
            num_hidden_layers: int = 72
            num_attention_heads: int = 16
            num_key_value_heads: int = 4
            head_dim: int = 256
            sliding_window: int = 1024
            n_input_layers: int = 16
            n_recurrent_layers: int = 40
            n_output_layers: int = 16
            n_recurrent_loops: int = 2
            recurrent_kv_cache_mode: str = "per_loop"
            ngpt_alpha_init: float = 0.05
            initializer_range: float = 0.0177
            attention_output_gate_logit_scale_init: Optional[float] = None
            rope_parameters: Optional[Dict[str, Any]] = None
            layer_types: Optional[List[str]] = None
            tie_word_embeddings: bool = False
            max_position_embeddings: int = 262144

            def __post_init__(self):
                if self.layer_types is None:
                    self.layer_types = [
                        "mlp" if i % 2 else ("full_attention" if i % 8 == 6 else "sliding_attention")
                        for i in range(self.num_hidden_layers)
                    ]
                rp = self.rope_parameters or {}
                self.theta_sliding = float(rp.get("sliding_attention", {}).get("rope_theta", 10000.0))
                self.theta_full = float(rp.get("full_attention", {}).get("rope_theta", 10000000.0))
                assert self.recurrent_kv_cache_mode in ("per_loop", "last_loop")

        _EPS = 1e-6

        def _jn32(xf):
            return xf * mx.rsqrt(mx.sum(xf * xf, axis=-1, keepdims=True) + _EPS)

        justnorm = lambda x: _jn32(x.astype(mx.float32)).astype(x.dtype)
        slerp_norm = lambda res, out, alpha: _jn32(
            _jn32(res.astype(mx.float32)) + alpha * (_jn32(out.astype(mx.float32)) - _jn32(res.astype(mx.float32)))
        ).astype(res.dtype)
        loop_inject = lambda state, input_h: _jn32((state + input_h).astype(mx.float32)).astype(state.dtype)
        qk_prep = lambda qk, scale: (_jn32(qk.astype(mx.float32)) * scale).astype(qk.dtype)
        gate_out = lambda o, g, sg2: _jn32(o.astype(mx.float32) * mx.sigmoid(g.astype(mx.float32) * sg2)).astype(o.dtype)
        mlp_act = lambda g, u, sg, su: _jn32(nn.silu(g.astype(mx.float32) * sg) * (u.astype(mx.float32) * su)).astype(g.dtype)

        class RingKVCache:
            def __init__(self, window):
                self.W = window
                self.keys = None
                self.values = None
                self.offset = 0

            def _temporal(self):
                if self.keys is None:
                    return None, None
                if self.offset <= self.W:
                    return self.keys, self.values
                shift = (self.offset - self.W) % self.W
                return mx.roll(self.keys, -shift, axis=2), mx.roll(self.values, -shift, axis=2)

            def update_and_fetch(self, k, v):
                T = k.shape[2]
                W = self.W
                if T == 1 and self.keys is not None and self.keys.shape[2] == W:
                    slot = self.offset % W
                    self.keys[..., slot:slot + 1, :] = k
                    self.values[..., slot:slot + 1, :] = v
                    self.offset += 1
                    return self.keys, self.values
                ok, ov = self._temporal()
                K = k if ok is None else mx.concatenate([ok, k], axis=2)
                V = v if ov is None else mx.concatenate([ov, v], axis=2)
                self.offset += T
                if K.shape[2] >= W:
                    shift = (self.offset - W) % W
                    self.keys = mx.contiguous(mx.roll(K[..., -W:, :], shift, axis=2))
                    self.values = mx.contiguous(mx.roll(V[..., -W:, :], shift, axis=2))
                else:
                    self.keys, self.values = K, V
                return K, V

        class RefAttention(nn.Module):
            def __init__(self, args: RefModelArgs, sliding: bool):
                super().__init__()
                self.args = args
                self.sliding = sliding
                d, H, K = args.head_dim, args.num_attention_heads, args.num_key_value_heads
                self.qkvg_proj = nn.Linear(args.hidden_size, (2 * H + 2 * K) * d, bias=False)
                self.o_proj = nn.Linear(H * d, args.hidden_size, bias=False)
                self.sqk = mx.ones((H * d,))
                self.s_gate = mx.ones((H * d,))
                theta = args.theta_sliding if sliding else args.theta_full
                self.rope = nn.RoPE(d, traditional=False, base=theta)
                std = args.initializer_range
                gate_init = args.attention_output_gate_logit_scale_init or math.sqrt(args.hidden_size)
                self._sqk_factor = math.sqrt(d) / std
                self._gate_factor = math.sqrt(gate_init) / std
                self._scales = None

            def _get_scales(self):
                if self._scales is None:
                    H, K, d = self.args.num_attention_heads, self.args.num_key_value_heads, self.args.head_dim
                    sqk = self.sqk.astype(mx.float32) * self._sqk_factor
                    sg = self.s_gate.astype(mx.float32) * self._gate_factor
                    qk_scale = mx.concatenate([(sqk * sqk).reshape(1, H, 1, d), mx.ones((1, K, 1, d), dtype=mx.float32)], axis=1)
                    self._scales = (qk_scale, sg * sg)
                    mx.eval(self._scales)
                return self._scales

            def __call__(self, x, cache=None, reset_to=None):
                B, T, _ = x.shape
                H, K, d = self.args.num_attention_heads, self.args.num_key_value_heads, self.args.head_dim
                qk_scale, sg2 = self._get_scales()
                y = self.qkvg_proj(x)
                n = (H + K) * d
                qk = y[..., :n].reshape(B, T, H + K, d).transpose(0, 2, 1, 3)
                v = y[..., n:n + K * d].reshape(B, T, K, d).transpose(0, 2, 1, 3)
                g = y[..., n + K * d:]
                if cache is not None and reset_to is not None:
                    cache.offset = reset_to
                off = cache.offset if cache is not None else 0
                qk = qk_prep(self.rope(qk, offset=off), qk_scale)
                q, k = qk[:, :H], qk[:, H:]
                if cache is not None:
                    k, v = cache.update_and_fetch(k, v)
                S = k.shape[2]
                W = self.args.sliding_window
                mask = None
                if self.sliding:
                    if T > 1 or S > W:
                        kpos = (mx.arange(S) + (off + T - S))[None, :]
                        qpos = (mx.arange(T) + off)[:, None]
                        mask = (kpos <= qpos) & (kpos > qpos - W)
                elif T > 1:
                    mask = "causal"
                o = mx.fast.scaled_dot_product_attention(q, k, v, scale=1.0 / math.sqrt(d), mask=mask)
                o = o.transpose(0, 2, 1, 3).reshape(B, T, H * d)
                return self.o_proj(gate_out(o, g, sg2))

        class RefMLP(nn.Module):
            def __init__(self, args: RefModelArgs):
                super().__init__()
                self.I = args.intermediate_size
                self.gate_up_proj = nn.Linear(args.hidden_size, 2 * args.intermediate_size, bias=False)
                self.down_proj = nn.Linear(args.intermediate_size, args.hidden_size, bias=False)
                self.suv_gate = mx.ones((args.intermediate_size,))
                self.suv_up = mx.ones((args.intermediate_size,))
                self._s = math.sqrt(args.hidden_size)
                self._scales = None

            def __call__(self, x):
                if self._scales is None:
                    self._scales = (self.suv_gate.astype(mx.float32) * self._s, self.suv_up.astype(mx.float32) * self._s)
                    mx.eval(self._scales)
                sg, su = self._scales
                gu = self.gate_up_proj(x)
                return self.down_proj(mlp_act(gu[..., :self.I], gu[..., self.I:], sg, su))

        class RefLayer(nn.Module):
            def __init__(self, args: RefModelArgs, layer_type: str):
                super().__init__()
                self.is_attn = layer_type != "mlp"
                self._alpha_scale = args.ngpt_alpha_init / args.initializer_range
                self._alpha = None
                if self.is_attn:
                    self.attn_alpha = mx.ones((args.hidden_size,))
                    self.mixer = RefAttention(args, layer_type == "sliding_attention")
                else:
                    self.mlp_alpha = mx.ones((args.hidden_size,))
                    self.mixer = RefMLP(args)

            def __call__(self, h, cache=None, reset_to=None):
                if self._alpha is None:
                    a = self.attn_alpha if self.is_attn else self.mlp_alpha
                    self._alpha = mx.abs(a.astype(mx.float32) * self._alpha_scale)
                    mx.eval(self._alpha)
                out = self.mixer(h, cache, reset_to) if self.is_attn else self.mixer(h)
                return slerp_norm(h, out, self._alpha)

        class RefBackbone(nn.Module):
            def __init__(self, args: RefModelArgs):
                super().__init__()
                self.embeddings = nn.Embedding(args.vocab_size, args.hidden_size)
                self.layers = [RefLayer(args, t) for t in args.layer_types]

        class RefModel(nn.Module):
            def __init__(self, args: RefModelArgs):
                super().__init__()
                self.args = args
                self.backbone = RefBackbone(args)
                self.lm_head = nn.Linear(args.hidden_size, args.vocab_size, bias=False)
                self.logit_scale = mx.ones((args.vocab_size,))
                self._all_logits = True
                self._plan = None
                self._ls = None

            def _cache_plan(self):
                if self._plan is None:
                    a = self.args
                    lo, hi = a.n_input_layers, a.n_input_layers + a.n_recurrent_layers
                    L = a.n_recurrent_loops if a.recurrent_kv_cache_mode == "per_loop" else 1
                    plan, n = {}, 0
                    for i, t in enumerate(a.layer_types):
                        if t == "mlp":
                            continue
                        if lo <= i < hi:
                            for l in range(L):
                                plan[(i, l)] = n
                                n += 1
                        else:
                            plan[(i, 0)] = n
                            n += 1
                    self._plan = (plan, n)
                return self._plan

            def make_cache(self):
                plan, n = self._cache_plan()
                a = self.args
                caches = [None] * n
                use_sliding = a.recurrent_kv_cache_mode == "per_loop"
                lo, hi = a.n_input_layers, a.n_input_layers + a.n_recurrent_layers
                for (i, _l), idx in plan.items():
                    recurrent = lo <= i < hi
                    caches[idx] = RingKVCache(a.sliding_window) if (a.layer_types[i] == "sliding_attention" and (use_sliding or not recurrent)) else KVCache()
                return caches

            def __call__(self, inputs, cache=None, input_embeddings=None):
                a = self.args
                plan, n = self._cache_plan()
                if cache is None:
                    cache = [None] * n
                h = self.backbone.embeddings(inputs) if input_embeddings is None else input_embeddings
                lo, hi = a.n_input_layers, a.n_input_layers + a.n_recurrent_layers
                layers = self.backbone.layers
                for i in range(lo):
                    h = layers[i](h, cache[plan[(i, 0)]] if layers[i].is_attn else None)
                input_h = h
                state = input_h
                per_loop = a.recurrent_kv_cache_mode == "per_loop"
                starts = {}
                for l in range(a.n_recurrent_loops):
                    h = loop_inject(state, input_h)
                    for i in range(lo, hi):
                        if layers[i].is_attn:
                            c = cache[plan[(i, l if per_loop else 0)]]
                            reset = None
                            if not per_loop and c is not None:
                                if l == 0:
                                    starts[i] = c.offset
                                else:
                                    reset = starts[i]
                            h = layers[i](h, c, reset)
                        else:
                            h = layers[i](h)
                    state = justnorm(h)
                h = state
                for i in range(hi, a.num_hidden_layers):
                    h = layers[i](h, cache[plan[(i, 0)]] if layers[i].is_attn else None)
                if not self._all_logits:
                    h = h[:, -1:, :]
                if self._ls is None:
                    self._ls = self.logit_scale.astype(mx.float32) / a.initializer_range
                    mx.eval(self._ls)
                return self.lm_head(h).astype(mx.float32) * self._ls

        return RefModelArgs, RefModel

    def _init_scaled_dory(cfg_dict: dict):
        from mlx.utils import tree_map_with_path
        from bistro_local.mlx_models import dory

        args = dory.ModelArgs.from_dict(cfg_dict)
        mx.random.seed(0)
        model = dory.Model(args)
        scale_names = {"sqk", "s_gate", "suv_gate", "suv_up", "attn_alpha", "mlp_alpha", "logit_scale"}
        std = args.initializer_range
        model.update(
            tree_map_with_path(
                lambda p, v: mx.full(v.shape, std) if p.split(".")[-1] in scale_names else v,
                model.parameters(),
            )
        )
        model.set_dtype(mx.float32)
        mx.eval(model.parameters())
        return args, model


@unittest.skipUnless(HAS_METAL, "Metal GPU unavailable in headless sandbox")
class DoryMetalTests(unittest.TestCase):
    def test_pr1988_vs_dory_mlx_logits_and_incremental_decode_both_modes(self):
        from mlx_lm.models.cache import KVCache, RotatingKVCache
        from bistro_local import mlx_models
        from mlx_lm.utils import _get_classes

        RefModelArgs, RefModel = _build_dory_mlx_reference()
        for mode in ("per_loop", "last_loop"):
            cfg = _tiny_dory_dict(mode)
            mlx_models.install(cfg)
            ModelCls, ArgsCls = _get_classes(cfg)
            args = ArgsCls.from_dict(cfg)
            ref_args = RefModelArgs.from_dict(cfg)
            _, model = _init_scaled_dory(cfg)
            ref = RefModel(ref_args)
            ref.update(model.parameters())
            mx.eval(ref.parameters())

            inputs = mx.random.randint(0, args.vocab_size, (1, 24))
            self.assertEqual(len(model.layers), 6)
            expected_caches = 4 if mode == "per_loop" else 3
            cache = model.make_cache()
            ref_cache = ref.make_cache()
            self.assertEqual(len(cache), expected_caches)
            self.assertEqual(len(ref_cache), expected_caches)

            # 1. Full uncached sequence parity in float32.
            full_logits = model(inputs)
            ref_logits = ref(inputs)
            mx.eval(full_logits, ref_logits)
            self.assertTrue(
                mx.allclose(full_logits, ref_logits, rtol=1e-4, atol=1e-4).item(),
                f"full pass mismatch in {mode}: max diff={float(mx.max(mx.abs(full_logits - ref_logits)).item())}",
            )

            # 2. Cached incremental decode past W=8 (chunked prefill + single-token decode).
            outs = [model(inputs[:, i:i + 4], cache=cache) for i in range(0, 12, 4)]
            outs += [model(inputs[:, i:i + 1], cache=cache) for i in range(12, 24)]
            cached_logits = mx.concatenate(outs, axis=1)

            ref_outs = [ref(inputs[:, i:i + 4], cache=ref_cache) for i in range(0, 12, 4)]
            ref_outs += [ref(inputs[:, i:i + 1], cache=ref_cache) for i in range(12, 24)]
            ref_cached_logits = mx.concatenate(ref_outs, axis=1)
            mx.eval(cached_logits, ref_cached_logits)

            self.assertTrue(
                mx.allclose(cached_logits, ref_cached_logits, rtol=1e-4, atol=1e-4).item(),
                f"cached decode mismatch vs dory-mlx in {mode}: max diff={float(mx.max(mx.abs(cached_logits - ref_cached_logits)).item())}",
            )

            if mode == "per_loop":
                self.assertTrue(
                    mx.allclose(cached_logits, full_logits, rtol=1e-3, atol=1e-3).item(),
                    f"per_loop incremental decode != full sequence: max diff={float(mx.max(mx.abs(cached_logits - full_logits)).item())}",
                )
            else:
                all_kv = [KVCache() for _ in cache]
                all_kv_outs = [model(inputs[:, i:i + 4], cache=all_kv) for i in range(0, 12, 4)]
                all_kv_outs += [model(inputs[:, i:i + 1], cache=all_kv) for i in range(12, 24)]
                all_kv_logits = mx.concatenate(all_kv_outs, axis=1)
                mx.eval(all_kv_logits)
                self.assertTrue(mx.allclose(cached_logits, all_kv_logits, rtol=1e-4, atol=1e-4).item())

                # Recurrent sliding layer uses KVCache in last_loop; input uses RotatingKVCache.
                plan, _ = model._cache_plan()
                self.assertIsInstance(cache[plan[(0, 0)]], RotatingKVCache)
                self.assertIs(type(cache[plan[(2, 0)]]), KVCache)

    def test_sanitize_fuses_separate_weights_and_passes_prefused(self):
        from bistro_local.mlx_models import dory

        cfg = _tiny_dory_dict("per_loop")
        args = dory.ModelArgs.from_dict(cfg)
        model = dory.Model(args)
        H, K, d, hidden, inter = args.num_attention_heads, args.num_key_value_heads, args.head_dim, args.hidden_size, args.intermediate_size

        q = mx.random.normal((H * d, hidden))
        k = mx.random.normal((K * d, hidden))
        v = mx.random.normal((K * d, hidden))
        g = mx.random.normal((H * d, hidden))
        gate = mx.random.normal((inter, hidden))
        up = mx.random.normal((inter, hidden))
        lscale = mx.random.normal((args.vocab_size,))

        separate = {
            "backbone.layers.0.mixer.q_proj.weight": q,
            "backbone.layers.0.mixer.k_proj.weight": k,
            "backbone.layers.0.mixer.v_proj.weight": v,
            "backbone.layers.0.mixer.g_proj.weight": g,
            "backbone.layers.1.mixer.gate_proj.weight": gate,
            "backbone.layers.1.mixer.up_proj.weight": up,
            "lm_head.logit_scale": lscale,
        }
        fused = model.sanitize(dict(separate))
        self.assertIn("backbone.layers.0.mixer.qkvg_proj.weight", fused)
        self.assertNotIn("backbone.layers.0.mixer.q_proj.weight", fused)
        self.assertTrue(mx.array_equal(fused["backbone.layers.0.mixer.qkvg_proj.weight"], mx.concatenate([q, k, v, g], axis=0)).item())
        self.assertIn("backbone.layers.1.mixer.gate_up_proj.weight", fused)
        self.assertTrue(mx.array_equal(fused["backbone.layers.1.mixer.gate_up_proj.weight"], mx.concatenate([gate, up], axis=0)).item())
        self.assertIn("logit_scale", fused)
        self.assertNotIn("lm_head.logit_scale", fused)

        prefused = model.sanitize(dict(fused))
        self.assertEqual(set(prefused.keys()), set(fused.keys()))
        for name, val in fused.items():
            self.assertTrue(mx.array_equal(prefused[name], val).item())

    def test_rotating_and_packed_rollback_bit_exact_and_soundness_guards(self):
        from mlx_lm.models.cache import ArraysCache, BatchRotatingKVCache, KVCache, RotatingKVCache
        from bistro_local.engine.mlx_cache import PackedMLXCache
        from bistro_local.mlx_engine import can_rollback_cache, rollback_cache, snapshot_cache_rollback, spec_generate

        def _assert_cache_chronological_equal(actual: RotatingKVCache, expected: RotatingKVCache):
            self.assertEqual(actual.offset, expected.offset)
            self.assertEqual(actual.size(), expected.size())
            ak = actual._temporal_order(actual.keys)
            ek = expected._temporal_order(expected.keys)
            av = actual._temporal_order(actual.values)
            ev = expected._temporal_order(expected.values)
            mx.eval(ak, ek, av, ev)
            self.assertTrue(mx.array_equal(ak, ek).item())
            self.assertTrue(mx.array_equal(av, ev).item())

        for keep in (0, 2):
            W = 8
            stream_k = mx.random.normal((1, 2, 20, 16))
            stream_v = mx.random.normal((1, 2, 20, 16))
            # Check crossing window (prefix=6) and well past window (prefix=14) for n_keep in {0, 1, 2}.
            for prefix_len in (6, 14):
                for n_keep in (0, 1, 2):
                    n_fed = 4
                    ref = RotatingKVCache(max_size=W, keep=keep)
                    cand = RotatingKVCache(max_size=W, keep=keep)
                    for pos in range(prefix_len):
                        ref.update_and_fetch(stream_k[:, :, pos:pos + 1], stream_v[:, :, pos:pos + 1])
                        cand.update_and_fetch(stream_k[:, :, pos:pos + 1], stream_v[:, :, pos:pos + 1])
                    for pos in range(prefix_len, prefix_len + n_keep):
                        ref.update_and_fetch(stream_k[:, :, pos:pos + 1], stream_v[:, :, pos:pos + 1])

                    snaps = snapshot_cache_rollback([cand], copy_slot=False)
                    cand.update_and_fetch(stream_k[:, :, prefix_len:prefix_len + n_fed], stream_v[:, :, prefix_len:prefix_len + n_fed])
                    rollback_cache([cand], snaps, n_fed=n_fed, n_keep=n_keep)
                    _assert_cache_chronological_equal(cand, ref)

                    # Following single-token step must remain identical.
                    nxt = prefix_len + n_keep
                    ref.update_and_fetch(stream_k[:, :, nxt:nxt + 1], stream_v[:, :, nxt:nxt + 1])
                    cand.update_and_fetch(stream_k[:, :, nxt:nxt + 1], stream_v[:, :, nxt:nxt + 1])
                    _assert_cache_chronological_equal(cand, ref)

            # Verify copy_slot=True preserves bit-exact state even when S==1 mutates in place.
            rc = RotatingKVCache(max_size=W, keep=keep)
            for pos in range(13):
                rc.update_and_fetch(stream_k[:, :, pos:pos + 1], stream_v[:, :, pos:pos + 1])
            ref_k = mx.array(rc.keys)
            ref_v = mx.array(rc.values)
            ref_off, ref_idx = rc.offset, rc._idx
            snaps = snapshot_cache_rollback([rc], copy_slot=True)
            rc.update_and_fetch(stream_k[:, :, 13:14], stream_v[:, :, 13:14])
            rollback_cache([rc], snaps, n_fed=1, n_keep=0)
            self.assertEqual((rc.offset, rc._idx), (ref_off, ref_idx))
            mx.eval(rc.keys, ref_k, rc.values, ref_v)
            self.assertTrue(mx.array_equal(rc.keys, ref_k).item())
            self.assertTrue(mx.array_equal(rc.values, ref_v).item())

            # Verify PackedMLXCache(window=8) rollback exactness past window.
            settings = {"group": 32, "k_bits": 16, "v_bits": 16, "start": 0, "codec": "full"}
            pref = PackedMLXCache(settings, window=W, keep=keep)
            pcand = PackedMLXCache(settings, window=W, keep=keep)
            for pos in range(14):
                pref.update_and_fetch(stream_k[:, :, pos:pos + 1], stream_v[:, :, pos:pos + 1])
                pcand.update_and_fetch(stream_k[:, :, pos:pos + 1], stream_v[:, :, pos:pos + 1])
            for pos in range(14, 16):
                pref.update_and_fetch(stream_k[:, :, pos:pos + 1], stream_v[:, :, pos:pos + 1])
            psnaps = snapshot_cache_rollback([pcand], copy_slot=False)
            pcand.update_and_fetch(stream_k[:, :, 14:18], stream_v[:, :, 14:18])
            rollback_cache([pcand], psnaps, n_fed=4, n_keep=2)
            self.assertEqual(pcand.offset, pref.offset)
            mx.eval(pcand.keys[0], pref.keys[0], pcand.values[0], pref.values[0])
            self.assertTrue(mx.array_equal(pcand.keys[0], pref.keys[0]).item())
            self.assertTrue(mx.array_equal(pcand.values[0], pref.values[0]).item())

        # Soundness guards: reject unsound or non-rollbackable cache types/states.
        self.assertFalse(can_rollback_cache(None))
        self.assertFalse(can_rollback_cache([]))
        self.assertFalse(can_rollback_cache([ArraysCache(2)]))
        self.assertFalse(can_rollback_cache([BatchRotatingKVCache(8, [0])]))
        bad_rot = RotatingKVCache(max_size=4, keep=5)
        self.assertFalse(can_rollback_cache([bad_rot]))
        spilled = PackedMLXCache({"group": 32, "k_bits": 16, "v_bits": 16, "start": 0, "codec": "full"}, window=0, keep=0)
        spilled.spilled = [("dummy", 128)]
        self.assertFalse(can_rollback_cache([spilled]))

        cfg = _tiny_dory_dict("per_loop")
        _, model = _init_scaled_dory(cfg)
        with self.assertRaisesRegex(ValueError, "rollback"):
            list(spec_generate(model, [ArraysCache(2)], [1, 2, 3], 4, None, [], 4, lambda: False))

        # offload.resident_drafter refuses cleanly when len(cache) != len(layers) (Dory 4 != 6).
        from bistro_local import offload
        fake_off = SimpleNamespace(streamer=SimpleNamespace(streamed={1}))
        self.assertIsNone(offload.resident_drafter(model, model.make_cache(), fake_off))

    def test_dory_spec_generate_lossless_past_window(self):
        from mlx_lm.generate import generate_step
        from bistro_local.engine.mlx_cache import build
        from bistro_local.mlx_engine import spec_generate

        cfg = _tiny_dory_dict("per_loop")
        _, model = _init_scaled_dory(cfg)
        prompt = [int((i * 17 + 3) % cfg["vocab_size"]) for i in range(12)]  # > W=8

        # Plain baseline greedy tokens.
        plain_cache = model.make_cache()
        plain_tokens = [int(t) for t, _ in generate_step(mx.array(prompt), model, max_tokens=20, prompt_cache=plain_cache)]

        # Speculative with adversarial drafter forcing rejections before/past W=8.
        spec_cache = model.make_cache()
        model(mx.array(prompt[:-1])[None], cache=spec_cache)
        mx.eval([c.state for c in spec_cache])

        step_counter = [0]

        def adversarial_drafter(hist, last, k):
            step_counter[0] += 1
            if step_counter[0] % 3 == 0:
                return [(last + 1) % cfg["vocab_size"], (last + 2) % cfg["vocab_size"], (last + 3) % cfg["vocab_size"]]
            return [plain_tokens[min(len(hist) - len(prompt) + j, len(plain_tokens) - 1)] for j in range(min(3, k))]

        spec_out = list(spec_generate(model, spec_cache, prompt, 3, None, [], 20, lambda: False, drafter=adversarial_drafter))
        spec_tokens = [int(t) for t, _ in spec_out]
        self.assertEqual(spec_tokens, plain_tokens)
        self.assertTrue(any(accepted for _, accepted in spec_out))

        # last_loop shares recurrent KVCache between loops (chunked draft forward != token-by-token when >1 draft accepted),
        # so rejecting all wrong drafts (n_keep == 1) after verify still reproduces exact token-by-token greedy output.
        cfg_last = _tiny_dory_dict("last_loop")
        _, m_last = _init_scaled_dory(cfg_last)
        plain_last = [int(t) for t, _ in generate_step(mx.array(prompt), m_last, max_tokens=10, prompt_cache=m_last.make_cache())]
        spec_last_cache = m_last.make_cache()
        m_last(mx.array(prompt[:-1])[None], cache=spec_last_cache)
        mx.eval([c.state for c in spec_last_cache])
        wrong_only = lambda h, y, k: [(y + 9 + i) % cfg_last["vocab_size"] for i in range(min(2, k)) if (y + 9 + i) % cfg_last["vocab_size"] != plain_last[len(h) - len(prompt)]][:2] or [(y + 11) % cfg_last["vocab_size"]]
        last_tokens = [int(t) for t, _ in spec_generate(m_last, spec_last_cache, prompt, 2, None, [], 10, lambda: False, drafter=wrong_only)]
        self.assertEqual(last_tokens, plain_last)

        # Also test Dory wrapped in PackedMLXCache via engine.mlx_cache.build (App/DUAL default).
        packed_cache = build(model, model.make_cache(), {
            "format": "full", "k_bits": 16, "v_bits": 16, "group": 64, "start": 0, "window": 0, "boundary_layers": 2,
        })
        model(mx.array(prompt[:-1])[None], cache=packed_cache)
        mx.eval([c.state for c in packed_cache])
        packed_tokens = [
            int(t) for t, _ in spec_generate(
                model, packed_cache, prompt, 3, None, [], 20, lambda: False,
                drafter=adversarial_drafter,
            )
        ]
        self.assertEqual(packed_tokens, plain_tokens)


if __name__ == "__main__":
    unittest.main()
