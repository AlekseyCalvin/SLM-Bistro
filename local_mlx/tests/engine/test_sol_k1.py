"""CPU fixtures for the K1 launch contract, reversible patches and MaxSim."""
from pathlib import Path
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch
import importlib.util

import torch

from bistro_local.engine import execution, host
from bistro_local.engine.rpc import LoadSpec
from bistro_local.kernels import metal_candidates
from bistro_local.representations import maxsim_scores


class KernelSetupTests(TestCase):
    def test_compile_note_applies_to_auto_measurement_for_mps(self):
        _, _, notes = execution.configure(LoadSpec("fixture", compile=True, kernel_policy="auto"), "torch-mps")
        self.assertIn("compile", notes)

    def test_gated_leaf_with_missing_gate_delegates_to_original(self):
        class OptionalGate(torch.nn.Linear):
            def forward(self, hidden_states, gate=None):
                return hidden_states if gate is None else hidden_states * gate

        layer = OptionalGate(128, 128).half().eval()
        hidden = torch.ones(1, 128, dtype=torch.float16)
        with torch.inference_mode():
            candidate = Mock(side_effect=AssertionError("Candidate called without a gate"))
            undo = metal_candidates._installer([(layer, 1)], candidate, fallback=False)(layer)
            self.assertIs(layer(hidden), hidden)
            self.assertIs(layer(hidden, None), hidden)
            candidate.assert_not_called()
            undo()

    def test_options_show_measurement_and_torch_draft_routes(self):
        for backend in ("torch-mps", "torch-cpu", "remote:fixture"):
            target = {"id": "remote:fixture", "label": "Colab", "available": True, "device": "cuda",
                      "unified_memory": False}
            with self.subTest(backend=backend), patch("bistro_local.compute_remote.inference_targets", return_value=[target]):
                options = host.options("", backend)
                rows = {row["key"]: row for row in options}
                self.assertEqual(rows["kernel_policy"]["default"], LoadSpec("sample").kernel_policy)
                self.assertEqual(rows["kernel_policy"]["available"], backend != "torch-cpu")
                self.assertIn("block drafter", [x["value"] for x in rows["speculative.mode"]["choices"]])
                self.assertTrue(rows["speculative.repo"]["available"])

    def test_reload_only_keeps_chosen_model_forwards_and_resets_prefix(self):
        old = Mock()
        new = Mock()
        bundle = SimpleNamespace(runtime="torch · mps", _engine_context=1024, _engine_prefix="from-old",
                                 _engine_kernel_choice={"winner": "old", "version": "1"}, _engine_kernel_undo=old)
        new_receipt = {"winner": "candidate", "label": "Candidate", "version": "2", "rows": []}
        kv, spec = execution.KVSettings(format="full"), {"mode": "off"}

        with patch.object(metal_candidates, "measure", return_value=(new_receipt, new)) as measured:
            execution._attach_kernel_choice(bundle, "torch", kv, spec, LoadSpec("fixture", kernel_policy="auto"), None)
            measured.assert_called_once()
        old.assert_called_once()
        self.assertEqual(bundle._engine_kernel_choice["winner"], "candidate")
        self.assertIsNone(bundle._engine_prefix)

        with patch.object(metal_candidates, "measure") as measured:
            execution._attach_kernel_choice(bundle, "torch", kv, spec, LoadSpec("fixture"), None)
            measured.assert_not_called()
        new.assert_called_once()
        self.assertEqual(bundle._engine_kernel_choice["winner"], "builtin")

        with patch.object(metal_candidates, "measure") as measured:
            execution._attach_kernel_choice(bundle, "torch", kv, {"mode": "block drafter"},
                                            LoadSpec("fixture", kernel_policy="auto"), None)
            measured.assert_not_called()
        self.assertEqual(bundle._engine_kernel_choice["winner"], "builtin")

    def test_leaf_patch_preserves_forward_hooks_and_uses_eager_for_gradients(self):
        from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5RMSNormGated

        layer = Qwen3_5RMSNormGated(128).to(torch.float16).eval()
        x, gate = torch.randn(2, 3, 128).half(), torch.randn(2, 3, 128).half()
        seen = []
        candidate = Mock(side_effect=metal_candidates.gated_reference)
        handle = layer.register_forward_hook(lambda *_: seen.append("forward"))
        with torch.inference_mode():
            expected = layer(x, gate)
            undo = metal_candidates._installer([(layer, 6)], candidate, fallback=False)(layer)
            torch.testing.assert_close(layer(x, gate), expected, atol=0, rtol=0)
            layer(x[:1], gate[:1])  # an unmeasured row count keeps the eager path
        candidate.assert_called_once()
        y = layer(x.requires_grad_(), gate)
        y.float().sum().backward()
        candidate.assert_called_once()
        self.assertIsNotNone(x.grad)
        self.assertEqual(seen, ["forward"] * 4)
        undo()
        handle.remove()
        self.assertNotIn("forward", vars(layer))

    def test_fixed_hub_cases_reach_their_oracles(self):
        script = Path(__file__).resolve().parents[1] / "gpu" / "sol_k1_cases.py"
        spec = importlib.util.spec_from_file_location("sol_k1_cases_fixture", script)
        cases = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cases)
        kernel = SimpleNamespace(gated_rms_norm=lambda mod, x, gate: metal_candidates.gated_reference(
            x, gate, mod.weight, mod.variance_epsilon),
            rearrange=lambda x, pattern, h: x.unflatten(-1, (h, -1)).transpose(1, 2))
        with patch.object(cases, "rand", side_effect=torch.randn):
            for name, count in [("tarekziade/gated-rms-norm-metal", 2), ("kernels-community/einops", 1)]:
                seen = 0
                for _, reference, arms, args, _ in cases.hub_cases(name, kernel):
                    torch.testing.assert_close(reference(*args), arms["hub"](*args), atol=0, rtol=0)
                    seen += 1
                self.assertEqual(seen, count)


class MaxSimTests(TestCase):
    def test_padding_negative_scores_and_empty_documents_match_scalar_oracle(self):
        q = torch.tensor([[[1., 0.], [0., 1.], [20., -20.]]], dtype=torch.float16)
        d = torch.tensor([[[[-2., -1.], [-3., -4.], [999., 999.]],
                           [[-4., -6.], [999., 999.], [999., 999.]],
                           [[999., 999.], [999., 999.], [999., 999.]]]], dtype=torch.float16)
        counts = [2, 1, 0]
        expected = torch.tensor([[sum(max(sum(a * b for a, b in zip(qt, dt)) for dt in doc[:n])
                                      for qt in q[0, :2].tolist()) if n else -torch.inf
                                  for doc, n in zip(d[0].tolist(), counts)]])
        actual = maxsim_scores(q, d, [2], [counts])
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
        self.assertEqual(actual.argsort(descending=True).tolist(), [[0, 1, 2]])

    def test_multi_batch_and_chunked_scores_match_dense_reference(self):
        torch.manual_seed(2)
        q, d = torch.randn(2, 128, 8), torch.randn(2, 41, 128, 8)
        oracle = torch.einsum("bqd,bktd->bkqt", q, d).amax(-1).sum(-1)
        torch.testing.assert_close(maxsim_scores(q, d), oracle)
        with self.assertRaisesRegex(ValueError, "Lengths"):
            maxsim_scores(q, d, query_lengths=[129, 2])
