"""CPU tests for the same chooser used by the CUDA and Metal trials."""
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from bistro_local.kernel_chooser import Candidate, Case, ModelKey, Replay, activate, choose


class ChooserTests(unittest.TestCase):
    def setUp(self):
        self.model = torch.nn.Sequential(torch.nn.Identity())
        self.key = ModelKey("example/model", "weights-a", "fixture-cpu", {"torch": "fixture"}, {"dtype": "fp32"})

    def arm(self, name, version, value, *, hook_safe=True):
        def install(model):
            layer = model[0]
            layer.forward = lambda x: x + value
            return lambda: vars(layer).pop("forward")
        return Candidate(name, name, version, install, hook_safe=hook_safe)

    def test_replays_reject_numerical_error_and_plain_only_win_and_cache_exact_versions(self):
        calls = []

        def replay(model, speculative=False):
            score = model(torch.tensor(1.0)).item()
            output = np.array([[1., score], [1., score]], dtype=np.float32)
            speed = getattr(model, "speed", (2., 2.))[speculative]
            calls.append(speed)
            return Replay(output, [5, 6], speed, 2, {"ttft": .1})

        def candidate(name, version, gain, delta=0.):
            arm = self.arm(name, version, delta)

            def install(model):
                undo = arm.install(model)
                model.speed = gain
                def restore():
                    del model.speed
                    undo()
                return restore

            return Candidate(name, name, version, install, hook_safe=True)

        arms = [candidate("fast", "one", (1., 1.)), candidate("wrong", "one", (.5, .5), 2.),
                candidate("plain_only", "one", (1., 3.))]
        cases = [Case("plain", replay), Case("speculative", lambda m: replay(m, speculative=True))]
        with tempfile.TemporaryDirectory() as root:
            decision = choose(self.model, self.key, arms, cases, cache_dir=Path(root))
            self.assertEqual(decision["winner"], "fast")
            rows = {row["id"]: row for row in decision["rows"]}
            self.assertIn("kl_mean", rows["wrong"]["reason"])
            self.assertFalse(rows["wrong"]["cases"]["plain"]["first"]["oracle"]["alignment"]["aligned"])
            self.assertLess(rows["plain_only"]["cases"]["speculative"]["paired_gain"], 1)
            self.assertEqual(rows["fast"]["cases"]["plain"]["first"]["metrics"]["ttft"], .1)
            self.assertFalse(hasattr(self.model, "speed"))
            calls.clear()
            self.assertTrue(choose(self.model, self.key, arms, cases, cache_dir=root)["cached"])
            self.assertFalse(calls)
            arms[0] = candidate("fast", "two", (1., 1.))
            self.assertFalse(choose(self.model, self.key, arms, cases, cache_dir=root)["cached"])
            self.assertTrue(calls)

    def test_unsafe_arm_restores_all_capture_sites_for_hooks_added_after_activation(self):
        # Represent pre/post residual, attention output, MLP output and
        # down-projection prehook by separate named module boundaries.
        class Block(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.attn = torch.nn.Identity()
                self.down = torch.nn.Identity()
                self.mlp = torch.nn.Sequential(self.down)

            def forward(self, x):
                return self.mlp(self.attn(x))

        model = torch.nn.Sequential(Block())
        block = model[0]

        def install(root):
            root.forward = lambda x: x + 1
            return lambda: vars(root).pop("forward")

        arm = Candidate("fused", "Fused", "1", install)
        undo = activate(model, {"winner": arm.id, "version": arm.version}, [arm])
        counted = []
        root_hook = model.register_forward_pre_hook(lambda *_: counted.append(True))
        self.assertEqual(model(torch.tensor(0)).item(), 1)
        self.assertEqual(counted, [True])
        seen = []
        handles = [
            block.register_forward_pre_hook(lambda *_: seen.append("resid_pre")),
            block.attn.register_forward_hook(lambda *_: seen.append("attn_out")),
            block.down.register_forward_pre_hook(lambda *_: seen.append("mlp_post")),
            block.mlp.register_forward_hook(lambda *_: seen.append("mlp_out")),
            block.register_forward_hook(lambda *_: seen.append("resid_post")),
        ]
        try:
            self.assertEqual(model(torch.tensor(0)).item(), 0)
            self.assertEqual(seen, ["resid_pre", "attn_out", "mlp_post", "mlp_out", "resid_post"])
        finally:
            for handle in handles:
                handle.remove()
        self.assertEqual(model(torch.tensor(0)).item(), 1)
        undo()
        root_hook.remove()
        self.assertNotIn("forward", vars(model))
        self.assertEqual(model(torch.tensor(0)).item(), 0)

    def test_training_needs_gradients_and_declared_exactness_keeps_exact_tokens(self):
        fast = self.arm("fast", "1", 0.)

        def replay(model):
            patched = "forward" in vars(model[0])
            return Replay(np.ones(1), [2] if patched else [1], 1., 1)

        choice = choose(self.model, self.key, [replace(fast, bit_exact=True)], [Case("greedy", replay)])
        self.assertIn("Greedy tokens", choice["rows"][1]["reason"])
        case = Case("train", lambda model: Replay(np.ones(1), None, 1., 1), mode="training")
        choice = choose(self.model, self.key, [fast], [case])
        self.assertIn("gradients", choice["rows"][1]["reason"])

    def test_teacher_forces_all_rows_and_admits_a_top_token_change(self):
        arm = self.arm("faster", "1", 0.)
        history = [0, 0, 0]
        ref = np.zeros((3, 2), dtype=np.float32)
        candidate = np.array([[0., .001]] * 3, dtype=np.float32)
        calls = []

        def force(model, ids):
            self.assertIn("forward", vars(model[0]))
            self.assertEqual(ids, history)
            calls.append(ids)
            return Replay(candidate, [1, 1, 1], 1., 3, history=ids)

        case = Case("shared", lambda _: Replay(ref, history, 2., 3), teacher_force=force)
        receipt = choose(self.model, self.key, [arm], [case])
        self.assertEqual(receipt["winner"], "faster")
        self.assertEqual(len(calls), 4)
        oracle = receipt["rows"][1]["cases"]["shared"]["first"]["oracle"]["alignment"]
        self.assertEqual(oracle["top1_agree"], 0.)
        self.assertGreater(oracle["ratio"], 8.)

    def test_metal_adapter_feeds_the_reference_ids_instead_of_its_argmax(self):
        from bistro_local.engine import torch_cache
        from bistro_local.kernels import metal_candidates

        inputs = []

        def model(ids, *, past_key_values, **_):
            inputs.append(ids.tolist()[0])
            return SimpleNamespace(logits=torch.tensor([[[0., 2., 1.]]]), past_key_values=past_key_values)

        history = [2] * metal_candidates._NEW_TOKENS
        with (patch.object(torch_cache, "build", return_value=object()),
              patch.object(torch.mps, "synchronize"),
              patch.object(torch.mps, "current_allocated_memory", return_value=0),
              patch.object(torch.mps, "driver_allocated_memory", return_value=0)):
            result = metal_candidates._run(model, object(), {"reuse": False}, torch.tensor([[0, 1]]),
                                           None, history=history, full_logits=True)
        self.assertEqual(inputs, [[0, 1]] + [[2]] * (len(history) - 1))
        self.assertEqual(result.history.tolist(), [history])
        self.assertEqual(result.outputs["decode"].shape[0], len(history) - 1)
