import json
import math
import tempfile
import unittest
from pathlib import Path

import torch
from safetensors.torch import save_file

from bistro_local.prune import estimate, expert, registry, scores, surgery, wanda
from bistro_local.merge import names as N, wsl


def tiny_llama(root, layers=3, sharded=False, dtype=torch.float32):
    """A complete, loadable tiny llama checkpoint (hidden 8, vocab 16, 2 heads) with config, tokenizer files and,
    when asked, two shards and an index."""
    root.mkdir(parents=True, exist_ok=True)
    g = torch.Generator().manual_seed(7)
    ts = {"model.embed_tokens.weight": torch.randn(16, 8, generator=g, dtype=dtype),
          "model.norm.weight": torch.randn(8, generator=g, dtype=dtype),
          "lm_head.weight": torch.randn(16, 8, generator=g, dtype=dtype)}
    for i in range(layers):
        p = f"model.layers.{i}."
        ts[p + "input_layernorm.weight"] = torch.randn(8, generator=g, dtype=dtype)
        ts[p + "post_attention_layernorm.weight"] = torch.randn(8, generator=g, dtype=dtype)
        for name, out in (("q_proj", 8), ("k_proj", 8), ("v_proj", 8), ("o_proj", 8)):
            ts[p + f"self_attn.{name}.weight"] = torch.randn(out, 8, generator=g, dtype=dtype)
        ts[p + "mlp.gate_proj.weight"] = torch.randn(16, 8, generator=g, dtype=dtype)
        ts[p + "mlp.up_proj.weight"] = torch.randn(16, 8, generator=g, dtype=dtype)
        ts[p + "mlp.down_proj.weight"] = torch.randn(8, 16, generator=g, dtype=dtype)
    cfg = {"architectures": ["LlamaForCausalLM"], "model_type": "llama", "hidden_size": 8,
           "intermediate_size": 16, "num_attention_heads": 2, "num_key_value_heads": 2, "head_dim": 4,
           "num_hidden_layers": layers, "vocab_size": 16, "max_position_embeddings": 64,
           "rms_norm_eps": 1e-5, "rope_theta": 10000.0, "rope_scaling": None, "attention_bias": False,
           "tie_word_embeddings": False, "torch_dtype": "float32", "test_per_layer": [7] * layers}
    if sharded:
        half = sorted(ts)[: len(ts) // 2]
        a = {k: ts[k] for k in half}
        b = {k: ts[k] for k in ts if k not in half}
        save_file(a, root / "model-00001-of-00002.safetensors")
        save_file(b, root / "model-00002-of-00002.safetensors")
        idx = {"metadata": {"total_size": 1}, "weight_map": {k: ("model-00001-of-00002.safetensors" if k in half
                else "model-00002-of-00002.safetensors") for k in ts}}
        (root / "model.safetensors.index.json").write_text(json.dumps(idx))
    else:
        save_file(ts, root / "model.safetensors")
    (root / "config.json").write_text(json.dumps(cfg))
    (root / "tokenizer_config.json").write_text(json.dumps(
        {"added_tokens_decoder": {}, "bos_token": "<s>", "eos_token": "</s>", "unk_token": "<unk>",
         "model_max_length": 64}))
    (root / "tokenizer.json").write_text(json.dumps(
        {"version": "1.0", "added_tokens": [],
         "normalizer": {"type": "Sequence", "normalizers": []},
         "pre_tokenizer": {"type": "Sequence", "pretokenizers": [{"type": "Whitespace"}]},
         "decoder": {"type": "Sequence", "decoders": []},
         "model": {"type": "WordLevel", "unk_token": "<unk>",
                   "vocab": {"<s>": 0, "<pad>": 1, "</s>": 2, "<unk>": 3}}}))
    (root / "special_tokens_map.json").write_text(json.dumps(
        {"bos_token": "<s>", "eos_token": "</s>", "unk_token": "<unk>", "pad_token": "<pad>"}))
    return ts


def tiny_moe(root, experts=3, layers=2):
    """A Qwen2MoE-shaped fixture: per-layer gate and expert tensors, MoE config."""
    root.mkdir(parents=True, exist_ok=True)
    g = torch.Generator().manual_seed(11)
    ts = {"model.embed_tokens.weight": torch.randn(16, 8, generator=g), "model.norm.weight": torch.randn(8, generator=g),
          "lm_head.weight": torch.randn(16, 8, generator=g)}
    for i in range(layers):
        p = f"model.layers.{i}."
        ts[p + "input_layernorm.weight"] = torch.randn(8, generator=g)
        ts[p + "post_attention_layernorm.weight"] = torch.randn(8, generator=g)
        for name, out in (("q_proj", 8), ("k_proj", 8), ("v_proj", 8), ("o_proj", 8)):
            ts[p + f"self_attn.{name}.weight"] = torch.randn(out, 8, generator=g)
        ts[p + "mlp.gate.weight"] = torch.randn(experts, 8, generator=g)
        for e in range(experts):
            for name, out in (("gate_proj", 16), ("up_proj", 16), ("down_proj", 8)):
                ts[p + f"mlp.experts.{e}.{name}.weight"] = torch.randn(out, 8 if name != "down_proj" else 16, generator=g)
    cfg = {"architectures": ["Qwen2MoeForCausalLM"], "model_type": "qwen2_moe", "hidden_size": 8,
           "intermediate_size": 16, "moe_intermediate_size": 16, "num_attention_heads": 2, "num_key_value_heads": 2,
           "num_hidden_layers": layers, "vocab_size": 16, "max_position_embeddings": 64,
           "rms_norm_eps": 1e-5, "rope_theta": 10000.0, "num_experts": experts, "num_experts_per_tok": 2,
           "decoder_sparse_step": 1, "norm_topk_prob": False, "tie_word_embeddings": False}
    save_file(ts, root / "model.safetensors")
    (root / "config.json").write_text(json.dumps(cfg))
    (root / "tokenizer_config.json").write_text("{}")
    return ts


class FakeStateHandle:
    """A handle whose states() returns fixed layer inputs; later layers turn the state further."""
    def __init__(self):
        t = torch.arange(8, dtype=torch.float32).unsqueeze(1)
        self._states = [torch.cat([t, 0.0 * t], 1),      # s0
                        torch.cat([t, 0.1 * t], 1),      # s1: small change
                        torch.cat([t, 0.5 * t], 1),      # s2: larger change
                        torch.cat([t, 1.5 * t], 1),      # s3: larger still
                        torch.cat([0.5 * t, 2.0 * t], 1)]   # s4: a big turn

    def states(self, ids):
        return self._states


class SurgeryTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="prune-surg-")
        self.root = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_remove_layers_single_shard(self):
        base = self.root / "base"
        ts = tiny_llama(base, layers=3)
        out = self.root / "out"
        man = surgery.remove_layers(base, out, [1], log=lambda x: None)
        self.assertEqual(man["layers_before"], 3)
        self.assertEqual(man["layers_after"], 2)
        ck = wsl.Checkpoint(out)
        self.assertNotIn("model.layers.2.mlp.down_proj.weight", ck.where)
        self.assertIn("model.layers.0.mlp.down_proj.weight", ck.where)
        # old layer 2 was reindexed to layer 1
        self.assertIn("model.layers.1.mlp.down_proj.weight", ck.where)
        from safetensors import safe_open
        with safe_open(out / "model.safetensors", "pt") as h:
            self.assertTrue(torch.equal(h.get_tensor("model.layers.1.mlp.down_proj.weight"),
                                        ts["model.layers.2.mlp.down_proj.weight"]))
        cfg = json.loads((out / "config.json").read_text())
        self.assertEqual(cfg["num_hidden_layers"], 2)
        self.assertEqual(cfg["test_per_layer"], [7, 7])
        self.assertTrue((out / "tokenizer_config.json").is_file())
        self.assertTrue((out / "tokenizer.json").is_file())
        # the removed layer's parameters are counted
        self.assertEqual(man["removed_params"] + man["kept_params"], sum(math.prod(v.shape) for v in ts.values()))

    def test_remove_layers_forward_pass(self):
        from transformers import AutoModelForCausalLM
        base = self.root / "base"
        tiny_llama(base, layers=3)
        model = AutoModelForCausalLM.from_pretrained(str(base), trust_remote_code=True)
        ids = torch.tensor([[1, 2, 3, 4, 5]])
        with torch.no_grad():
            ref = model(ids).logits
        out = self.root / "out"
        surgery.remove_layers(base, out, [1], log=lambda x: None)
        pruned = AutoModelForCausalLM.from_pretrained(str(out), trust_remote_code=True)
        self.assertEqual(pruned.config.num_hidden_layers, 2)
        with torch.no_grad():
            got = pruned(ids).logits
        self.assertEqual(tuple(got.shape), tuple(ref.shape))
        self.assertTrue(torch.isfinite(got).all())
        self.assertEqual(pruned.generate(ids, max_new_tokens=3, do_sample=False).shape[1], ids.shape[1] + 3)

    def test_remove_layers_sharded_index(self):
        base = self.root / "base"
        tiny_llama(base, layers=3, sharded=True)
        out = self.root / "out"
        surgery.remove_layers(base, out, [0], log=lambda x: None)
        index = json.loads((out / "model.safetensors.index.json").read_text())
        self.assertFalse(any(k.startswith("model.layers.2.") for k in index["weight_map"]))
        self.assertTrue(any(k.startswith("model.layers.0.") for k in index["weight_map"]))
        ck = wsl.Checkpoint(out)
        self.assertEqual(len(ck.where), len(index["weight_map"]))
        self.assertIn("model.layers.1.self_attn.q_proj.weight", ck.where)   # old layer 2, reindexed

    def test_remove_layers_guards(self):
        base = self.root / "base"
        tiny_llama(base, layers=2)
        with self.assertRaises(ValueError):
            surgery.remove_layers(base, self.root / "x", [], log=lambda x: None)
        with self.assertRaises(ValueError):
            surgery.remove_layers(base, self.root / "x", [2], log=lambda x: None)
        with self.assertRaises(ValueError):
            surgery.remove_layers(base, self.root / "x", [0, 1], log=lambda x: None)
        with self.assertRaises(FileExistsError):
            surgery.remove_layers(base, self.root / "y", [0], log=lambda x: None)
            surgery.remove_layers(base, self.root / "y", [0], log=lambda x: None)

    def test_remove_experts(self):
        base = self.root / "base"
        ts = tiny_moe(base, experts=3, layers=2)
        out = self.root / "out"
        man = surgery.remove_experts(base, out, [1], log=lambda x: None)
        self.assertEqual(man["experts_before"], 3)
        self.assertEqual(man["experts_after"], 2)
        ck = wsl.Checkpoint(out)
        from safetensors import safe_open
        with safe_open(out / "model.safetensors", "pt") as h:
            kept0 = h.get_tensor("model.layers.0.mlp.experts.0.down_proj.weight")
            kept1 = h.get_tensor("model.layers.0.mlp.experts.1.down_proj.weight")
            gate = h.get_tensor("model.layers.0.mlp.gate.weight")
            deep_gate_proj = h.get_tensor("model.layers.1.mlp.experts.1.gate_proj.weight")
        # old expert 2 was reindexed to 1; old expert 1 is gone
        self.assertTrue(torch.equal(kept0, ts["model.layers.0.mlp.experts.0.down_proj.weight"]))
        self.assertTrue(torch.equal(kept1, ts["model.layers.0.mlp.experts.2.down_proj.weight"]))
        self.assertEqual(tuple(gate.shape), (2, 8))
        self.assertTrue(torch.equal(gate, ts["model.layers.0.mlp.gate.weight"][[0, 2]]))
        self.assertTrue(torch.equal(deep_gate_proj, ts["model.layers.1.mlp.experts.2.gate_proj.weight"]))
        cfg = json.loads((out / "config.json").read_text())
        self.assertEqual(cfg["num_experts"], 2)
        self.assertEqual(cfg["num_experts_per_tok"], 2)

    def test_expert_per_tok_guard(self):
        base = self.root / "base"
        tiny_moe(base, experts=3, layers=2)
        with self.assertRaises(ValueError):
            surgery.remove_experts(base, self.root / "x", [0, 1], log=lambda x: None)   # 1 < 2 per-token


class ScoreTests(unittest.TestCase):
    def test_block_influence_identity_lowest(self):
        h = FakeStateHandle()
        bi = scores.block_influence(h, [[0, 1, 2, 3]])
        self.assertEqual(len(bi), 4)
        # each successive block turns the state further, so influence rises with depth
        self.assertLess(bi[0], bi[1])
        self.assertLess(bi[1], bi[2])

    def test_angular_runs_minimum(self):
        h = FakeStateHandle()
        runs = scores.angular_runs(h, [[0, 1, 2, 3]], n=2)
        self.assertEqual(len(runs), 2)   # starts 0 and 1
        self.assertLess(runs[0]["distance"], runs[1]["distance"])

    def test_criterion_selection(self):
        # deepest never touches the final block
        self.assertEqual(scores.remove_for_criterion([], 6, "deepest", 2), [3, 4])
        bi = [0.9, 0.1, 0.05, 0.8, 0.2, 0.7]
        got = scores.remove_for_criterion(bi, 6, "block_influence", 2)
        self.assertEqual(sorted(got), [1, 2])
        runs = [{"start": 0, "end": 2, "distance": 0.9}, {"start": 1, "end": 3, "distance": 0.1}]
        self.assertEqual(scores.remove_for_criterion(runs, 4, "angular", 2), [1, 2])

    def test_windows(self):
        class Tok:
            def __call__(self, text, add_special_tokens):
                return type("B", (), {"input_ids": list(range(300))})()
        w = scores.windows(Tok(), 4, 100, seed=0)
        self.assertEqual(len(w), 4)
        self.assertTrue(all(len(x) == 100 for x in w))

    def test_estimate_survey(self):
        base = Path(self.tmp) if hasattr(self, "tmp") else None
        with tempfile.TemporaryDirectory(prefix="prune-est-") as t:
            root = Path(t)
            tiny_llama(root / "base", layers=3)
            s = estimate.survey(root / "base")
            self.assertEqual(s["layers"], 3)
            self.assertEqual(s["layer_bytes"][0], s["layer_bytes"][1])
            e = estimate.estimate_from(s, depth_n=1, wanda_sparsity=0.5, expert_keep=1)
            self.assertTrue(e["estimates"]["depth"]["ok"])
            self.assertTrue(e["estimates"]["wanda"]["ok"])
            self.assertEqual(e["estimates"]["expert"]["ok"], False)   # no experts


class WandaTests(unittest.TestCase):
    def test_wanda_sparsity(self):
        with tempfile.TemporaryDirectory(prefix="prune-wanda-") as t:
            root = Path(t)
            tiny_llama(root / "base", layers=2)
            from bistro_local.prune.scores import TorchHandle
            h = TorchHandle(root / "base", "cpu")
            try:
                windows = [[1, 2, 3, 4, 1, 2, 3, 4], [2, 3, 1, 4, 2, 3, 1, 4]]
                changed, report = wanda.prune(h, 0.5, "unstructured", windows)
                self.assertTrue(len(changed) > 4)
                for name, w in changed.items():
                    zeros = (w == 0).float().mean().item()
                    self.assertAlmostEqual(zeros, 0.5, delta=0.05, msg=name)
                with tempfile.TemporaryDirectory(prefix="prune-wout-") as o:
                    man = surgery.write_masked(root / "base", Path(o) / "out", changed, log=lambda x: None)
                    self.assertTrue(man["zeroed_entries"] > 0)
                    from safetensors import safe_open
                    with safe_open(Path(o) / "out" / "model.safetensors", "pt") as hh:
                        w = hh.get_tensor(next(iter(changed)))
                    self.assertEqual((w == 0).float().mean().item(), 0.5)
            finally:
                h.free()

    def test_wanda_2_4(self):
        with tempfile.TemporaryDirectory(prefix="prune-w24-") as t:
            root = Path(t)
            tiny_llama(root / "base", layers=2)
            from bistro_local.prune.scores import TorchHandle
            h = TorchHandle(root / "base", "cpu")
            try:
                windows = [[1, 2, 3, 4, 1, 2, 3, 4], [2, 3, 1, 4, 2, 3, 1, 4]]
                changed, _ = wanda.prune(h, 0.5, "2:4", windows)
                for name, w in changed.items():
                    if w.shape[1] < 4:
                        continue
                    groups = w[:, :(w.shape[1] // 4) * 4].view(w.shape[0], -1, 4)
                    nz = (groups != 0).sum(-1)
                    self.assertTrue((nz == 2).all(), name)
            finally:
                h.free()


class ExpertMeasureTests(unittest.TestCase):
    def test_measure_and_drop(self):
        class Gate(torch.nn.Module):
            def __init__(self, e):
                super().__init__()
                self.weight = torch.nn.Parameter(torch.randn(e, 8))

            def forward(self, x):
                return torch.einsum("eh,bth->bte", self.weight, x)

        class Block(torch.nn.Module):
            def __init__(self, e):
                super().__init__()
                self.mlp = torch.nn.Module()
                self.mlp.gate = Gate(e)
                self.mlp.experts = torch.nn.ModuleList([torch.nn.Linear(8, 8) for _ in range(e)])

            def forward(self, h):
                g = self.mlp.gate(h)
                out = sum(self.mlp.experts[i](h) for i in range(len(self.mlp.experts)))
                return h + out

        class FakeModel(torch.nn.Module):
            def __init__(self, e, L=2):
                super().__init__()
                self.layers = torch.nn.ModuleList([Block(e) for _ in range(L)])

            def forward(self, ids):
                h = torch.randn(1, ids.shape[1], 8)
                for layer in self.layers:
                    h = layer(h)
                return torch.zeros(1, ids.shape[1], 8)

        class FakeHandle:
            model = FakeModel(3)
            dev = "cpu"

        usage = expert.measure(FakeHandle, [[0, 1, 2, 3]])
        self.assertEqual(usage["experts"], 3)
        self.assertAlmostEqual(sum(usage["share"]), 1.0, places=3)
        dropped = expert.drop_experts(usage, 2)
        self.assertEqual(len(dropped), 1)
        self.assertEqual(usage["share"][dropped[0]], min(usage["share"]))


class FmtTests(unittest.TestCase):
    """The size formatters divide by the unit's power: a KB-sized value must not print as TB (2026-12-01 bug)."""
    CASES = [(0, "0.00 B"), (500, "500.00 B"), (1023, "1023.00 B"), (1024, "1.00 KB"), (1536, "1.50 KB"),
             (1024 ** 2, "1.00 MB"), (3 * 1024 ** 2, "3.00 MB"), (int(2.5 * 1024 ** 3), "2.50 GB"),
             (1024 ** 4, "1.00 TB"), (7 * 1024 ** 4, "7.00 TB")]

    def test_estimate_fmt(self):
        for n, want in self.CASES:
            with self.subTest(n=n):
                self.assertEqual(estimate._fmt(n), want)

    def test_job_fmt(self):
        from bistro_local.prune import job
        for n, want in self.CASES:
            with self.subTest(n=n):
                self.assertEqual(job._fmt(n), want)

    def test_estimate_size_text_units(self):
        with tempfile.TemporaryDirectory(prefix="prune-fmt-") as t:
            root = Path(t)
            tiny_llama(root / "base", layers=2)
            e = estimate.estimate_from(estimate.survey(root / "base"), depth_n=1)
            self.assertIn("KB", e["estimates"]["depth"]["size_text"])   # a tiny fixture is KBs, not TBs


class RegistryTests(unittest.TestCase):
    def test_validate(self):
        spec = {"kind": "prune", "name": "x", "base": "org/model", "method": "depth", "framework": "auto"}
        self.assertEqual(registry.validate(spec)["method"], "depth")
        for bad in ({"kind": "edit"}, {"kind": "prune", "name": "", "base": "a", "method": "depth"},
                    {"kind": "prune", "name": "a", "base": "a", "method": "banana"},
                    {"kind": "prune", "name": "a", "base": "a", "method": "wanda", "wanda": {"sparsity": 2}},
                    {"kind": "prune", "name": "a", "base": "a", "method": "depth", "depth": {"blocks": "3-1"}}):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                registry.validate(bad)
        self.assertEqual(registry.validate({"kind": "prune", "name": "a", "base": "b", "mode": "compare",
                                            "models": ["x", "y"]})["mode"], "compare")
        with self.assertRaises(ValueError):
            registry.validate({"kind": "prune", "name": "a", "base": "b", "mode": "compare", "models": ["x"]})

    def test_healing_recipe(self):
        h = registry.healing()
        self.assertEqual(h["spec"]["method"], "cpt")
        self.assertEqual(h["spec"]["lora_r"], 64)
        self.assertEqual(h["spec"]["learning_rate"], 3e-4)
        self.assertIn("gate_proj", h["spec"]["target_modules"])
        # the pre-filled data is C4 itself (not gated, ODC-BY), streamed so nothing large downloads
        self.assertEqual(h["spec"]["data"], "allenai/c4")
        self.assertEqual(h["spec"]["data_subset"], "en")
        self.assertTrue(h["spec"]["streaming"])
        self.assertIn("allenai/c4", h["data_note"])
        self.assertIn("not gated", h["data_note"].lower())

    def test_healing_data_fallback(self):
        from bistro_local.prune import corpus
        old = corpus._c4_reachable
        try:
            corpus._c4_reachable = lambda: False
            d = corpus.healing_data()
            self.assertEqual(d["data_subset"], "")
            self.assertFalse(d["streaming"])
            self.assertTrue(Path(d["data"]).is_file())   # the built-in corpus stands in
            corpus._c4_reachable = lambda: True
            d = corpus.healing_data()
            self.assertEqual(d["data"], "allenai/c4")
            self.assertEqual(d["data_subset"], "en")
            self.assertTrue(d["streaming"])
        finally:
            corpus._c4_reachable = old


if __name__ == "__main__":
    unittest.main()
