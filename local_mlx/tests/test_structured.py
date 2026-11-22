"""Exercise native grammar masks and actual tiny model generation without downloading any weights."""
from __future__ import annotations

import json
import string
import threading
import unittest
from dataclasses import dataclass
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from pydantic import BaseModel

from bistro_local.structured import Constraint, Spec, json_schema


def tokenizer():
    from tokenizers import Tokenizer, models, pre_tokenizers, decoders
    from transformers import PreTrainedTokenizerFast
    vocab = {"<eos>": 0, "<unk>": 1}
    vocab.update({c: i + 2 for i, c in enumerate(string.printable)})
    inner = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    inner.pre_tokenizer = pre_tokenizers.Split("", behavior="isolated")
    inner.decoder = decoders.Fuse()
    tok = PreTrainedTokenizerFast(tokenizer_object=inner, eos_token="<eos>", unk_token="<unk>", pad_token="<eos>")
    tok.chat_template = "{% for m in messages %}{{m['content']}}{% endfor %}"
    return tok


class StructuredTests(unittest.TestCase):
    def test_pydantic_dataclass_recursive_and_exported_zod_schemas(self):
        class Item(BaseModel):
            label: str
            values: list[int]
        @dataclass
        class Data:
            flag: bool
        self.assertIn("properties", json_schema(Item))
        self.assertIn("properties", json_schema(Data))
        recursive = {"$defs": {"node": {"type": "object", "properties": {
            "name": {"type": "string"}, "children": {"type": "array", "items": {"$ref": "#/$defs/node"}}},
            "required": ["name", "children"], "additionalProperties": False}}, "$ref": "#/$defs/node"}
        spec = Spec.parse({"type": "json_schema", "json_schema": {"schema": recursive}})
        self.assertEqual(spec.validate('{"name":"root","children":[{"name":"leaf","children":[]}]}')["name"], "root")
        Constraint(tokenizer(), spec, 0)
        with self.assertRaises(Exception):
            spec.validate('{"name":"root","children":[1]}')

    def test_nested_json_masks_match_torch_cpu_mps_and_mlx(self):
        import torch
        tok = tokenizer()
        spec = {"type": "json_schema", "json_schema": {"schema": {"type": "object", "properties": {
            "rows": {"type": "array", "items": {"type": "object", "properties": {"ok": {"type": "boolean"}},
                     "required": ["ok"], "additionalProperties": False}}}, "required": ["rows"], "additionalProperties": False}}}
        text = '{"rows":[{"ok":true}]}'
        ids = tok.encode(text, add_special_tokens=False)
        cpu = Constraint(tok, spec, 1)
        mps = Constraint(tok, spec, 1) if torch.backends.mps.is_available() else None
        try:
            import mlx.core as mx
            mlx = Constraint(tok, spec, 1)
        except ImportError:
            mlx = None
        hist = [1]
        for token in ids + [tok.eos_token_id]:
            scores = cpu(torch.tensor([hist]), torch.zeros((1, len(tok))))
            allowed = torch.isfinite(scores).numpy()
            self.assertTrue(allowed[0, token], f"intended token {token} was blocked after {tok.decode(hist[1:])}")
            if mps:
                gpu = mps(torch.tensor([hist], device="mps"), torch.zeros((1, len(tok)), device="mps"))
                np.testing.assert_array_equal(allowed, torch.isfinite(gpu).cpu().numpy())
            if mlx:
                gpu = mlx(mx.array(hist), mx.zeros((1, len(tok))))
                np.testing.assert_array_equal(allowed, np.asarray(mx.isfinite(gpu)))
            hist.append(token)
        self.assertEqual(cpu.spec.validate(text), {"rows": [{"ok": True}]})

    def test_rollback_and_reordered_rows(self):
        tok = tokenizer()
        c = Constraint(tok, {"type": "regex", "regex": "(?:abc|abd)"}, 0)
        encode = lambda s: tok.encode(s, add_special_tokens=False)
        c.masks([encode("abc"), encode("ab")])
        reordered = c.masks([encode("ab"), encode("abd")])
        fresh = Constraint(tok, {"type": "regex", "regex": "(?:abc|abd)"}, 0).masks([encode("ab"), encode("abd")])
        np.testing.assert_array_equal(reordered, fresh)

    def test_actual_tiny_torch_generation_in_serving_core(self):
        import torch
        from transformers import GPT2Config, GPT2LMHeadModel
        from bistro_local import serve
        tok = tokenizer()
        torch.manual_seed(7)
        model = GPT2LMHeadModel(GPT2Config(vocab_size=len(tok), n_positions=128, n_embd=16, n_layer=1, n_head=2,
                                         bos_token_id=1, eos_token_id=0, pad_token_id=0)).eval()
        bundle = SimpleNamespace(model=model, tokenizer=tok, repo_id="tiny-local-test", max_context_length=128)
        req = serve.GenReq(prompt="test", max_tokens=30, temperature=0,
                           response_format={"type": "json_schema", "json_schema": {"schema": {"const": {"ok": True}}}})
        events = list(serve._local(bundle, req, threading.Event()))
        out = [v for k, v in events if k == "done"][0]
        self.assertEqual(json.loads(out.text), {"ok": True})
        self.assertGreater(out.completion_tokens, 0)
        self.assertEqual(out.finish, "stop")

    def test_actual_tiny_mlx_generation_after_chunked_prefill(self):
        from bistro_local import HAS_MLX
        if not HAS_MLX:
            self.skipTest("MLX requires Apple silicon")
        import mlx.core as mx
        from mlx_lm.models.qwen2 import Model, ModelArgs
        from bistro_local import serve
        from bistro_local.mlx_engine import MLXBundle, MS
        tok = tokenizer()
        model = Model(ModelArgs(model_type="qwen2", hidden_size=16, num_hidden_layers=1,
                                intermediate_size=32, num_attention_heads=2, num_key_value_heads=2,
                                rms_norm_eps=1e-5, vocab_size=len(tok)))
        from mlx.utils import tree_map
        model.update(tree_map(mx.zeros_like, model.parameters()))
        mx.eval(model.parameters())
        bundle = MLXBundle(model=model, tokenizer=tok, repo_id="tiny-mlx-test", config={"vocab_size": len(tok)})
        req = serve.GenReq(prompt="a longer prompt", max_tokens=30, temperature=0,
                           response_format={"type": "json_schema", "json_schema": {"schema": {"const": {"ok": True}}}})
        with patch.object(MS, "kv_tiers", False), patch.object(MS, "prefill_step", 4):
            events = list(serve._local(bundle, req, threading.Event()))
        out = [v for k, v in events if k == "done"][0]
        self.assertEqual(json.loads(out.text), {"ok": True})
        self.assertEqual(out.finish, "stop")

    def test_native_tool_call_is_preserved_with_a_final_answer_schema(self):
        from bistro_local import serve
        tok = tokenizer()
        bundle = SimpleNamespace(model=object(), tokenizer=tok, repo_id="tool-format-fixture", max_context_length=4096)
        req = serve.GenReq(messages=[{"role": "user", "content": "Use the calculator"}], max_tokens=100,
            tools=[{"type": "function", "function": {"name": "calculator", "parameters": {"type": "object"}}}],
            tool_choice={"type": "function", "function": {"name": "calculator"}},
            response_format={"type": "json_schema", "json_schema": {"schema": {"const": {"answer": 5}}}})
        def tokens(b, ids, request, stop, max_new, out, started_at=None):
            out.completion_tokens = 10
            yield '{"expression":"2+3"}}</tool_call>'
        with patch.object(serve, "_torch_tokens", tokens):
            events = list(serve._local(bundle, req, threading.Event()))
        result = next(v for k, v in events if k == "done")
        self.assertEqual(result.finish, "tool_calls")
        self.assertEqual(result.calls[0]["name"], "calculator")


if __name__ == "__main__":
    unittest.main()
