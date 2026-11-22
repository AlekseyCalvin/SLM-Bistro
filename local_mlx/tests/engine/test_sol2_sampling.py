"""Registry, template AST and reference sampler tests."""

import unittest
from dataclasses import replace
from math import exp, log

from bistro_local.engine.settings import GenSettings, defaults, generation_rows
from bistro_local.engine.templates import controls, preview


class SamplingTests(unittest.TestCase):
    def test_track_bounds(self):
        rows = generation_rows({"defaults": defaults({}, {}, {}), "max_context": 128, "vocab": 12}, "mlx")
        for row in rows:
            if row["type"] in ("integer", "number"):
                self.assertLessEqual(row["hard_min"], row["soft_min"], row)
                self.assertLessEqual(row["soft_min"], row["recommended"], row)
                self.assertLessEqual(row["recommended"], row["soft_max"], row)
                self.assertLessEqual(row["soft_max"], row["hard_max"], row)
        indexed = {r["key"]: r for r in rows}
        self.assertEqual(indexed["max_new_tokens"]["hard_max"], 128)
        self.assertEqual(indexed["top_k"]["hard_max"], 12)
        self.assertEqual(indexed["top_k"]["recommended"], 12)
        self.assertEqual(indexed["temperature"]["neutral"], 1)

    def test_template(self):
        source = """{{ bos_token }}{% if enable_thinking is false %}direct {% endif %}
{% set level = effort|default('medium') %}{% if effort in ['low','high'] %}{{ level }} {% endif %}
{% generation %}{{ messages[0].content }} {{ flavour|default('plain') }}{% endgeneration %}"""
        fields = {r["key"]: r for r in controls(source, "chat_template.jinja")}
        self.assertEqual(set(fields), {"enable_thinking", "effort", "flavour"})
        self.assertEqual(fields["enable_thinking"]["default"], True)
        self.assertEqual(fields["effort"]["type"], "choice")
        self.assertEqual(fields["flavour"]["type"], "text")
        rendered = preview(source, {"bos_token": "<bos>"}, [{"role": "user", "content": "Hello"}],
                           {"enable_thinking": False, "effort": "low", "flavour": "brief"})
        self.assertEqual(rendered["prompt"], "<bos>direct low Hello brief")
        self.assertEqual(rendered["special_tokens"], ["<bos>"])

    def test_reference_cutoffs_and_temperature(self):
        import torch
        from transformers.generation.logits_process import EpsilonLogitsWarper, EtaLogitsWarper
        from bistro_local.engine.samplers import torch_pipeline

        # Reference acts on pre-temperature scores when temperature_last is true.
        x = torch.tensor([[2., 1., .0, -.3, -2., -4.], [1., -1., .1, -.7, -2., -.2]])
        ids = torch.tensor([[0], [2]])
        gs = GenSettings(temperature=1, top_k=0, top_p=1, min_keep=2)
        for key, ref in (("epsilon_cutoff", EpsilonLogitsWarper), ("eta_cutoff", EtaLogitsWarper)):
            current = replace(gs, **{key: .15})
            expected = ref(.15, min_tokens_to_keep=2)(ids, x.clone())
            torch.testing.assert_close(torch_pipeline(current, None)(ids, x.clone()), expected)
        current = replace(gs, dynatemp_range=.35, dynatemp_exponent=1.7)
        ys = torch_pipeline(current, None)(ids, x)
        for row, y in zip(x.tolist(), ys):
            w = [exp(i - max(row)) for i in row]
            p = [i / sum(w) for i in w]
            h = -sum(i * log(i) for i in p) / log(len(row))
            t = .65 + .70 * h**1.7
            torch.testing.assert_close(y, torch.tensor([i / t for i in row]))

    def test_bans_and_min_keep(self):
        import torch
        from bistro_local.engine.samplers import torch_pipeline

        class Tokenizer:
            def encode(self, text, **kwargs):
                return [1, 2] if text.startswith(" ") else [1, 3]

        settings = GenSettings(temperature=1, top_k=1, top_p=1, banned_strings=("pair",), min_keep=2,
                               ignore_eos=True)
        scores = torch.tensor([[0., 1., 3., 4., 6.]])
        apply = torch_pipeline(settings, Tokenizer(), eos=(4,))
        result = apply(torch.tensor([[0, 1]]), scores.clone())
        self.assertEqual(torch.isfinite(result).nonzero()[:, 1].tolist(), [0, 1])
        result = apply(torch.tensor([[0, 0]]), scores.clone())
        self.assertEqual(torch.isfinite(result).nonzero()[:, 1].tolist(), [2, 3])


if __name__ == "__main__":
    unittest.main()
