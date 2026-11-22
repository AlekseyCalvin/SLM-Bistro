"""Accounting regressions: real headers, no model imports or GPU allocations."""
import importlib.util
import json
import math
from pathlib import Path
import sys
import time
import unittest
from unittest.mock import patch

from bistro_local.train import facts as F

HEADERS = json.loads(Path(__file__).with_name('headers.json').read_text())
HOST = {'total': 16 << 30, 'reserve': 2 << 30, 'other': 4 << 30}


class Budget(unittest.TestCase):
    def budget(self, **s):
        f = HEADERS['HuggingFaceTB--SmolLM2-135M']
        return F.budget({'model': 'headers', 'target': 'torch:mps', 'method': 'sft', **s}, facts=f, host=HOST)

    def test_page_adapter_field_and_quantization_order(self):
        vals = []
        for adapter in ('lora', 'qlora8', 'qlora4'):
            b = self.budget(adapter=adapter)
            vals.append(next(p['gb'] for p in b['parts'] if p['key'] == 'weights'))
            self.assertAlmostEqual(sum(p['gb'] for p in b['parts']), b['peak_gb'])
        self.assertGreater(vals[0], vals[1]); self.assertGreater(vals[1], vals[2])
        # Quantization covers the frozen model, regardless of adapter selection.
        a = self.budget(adapter='qlora4', target_modules=['self_attn.q_proj'], layers=[29])
        self.assertEqual(next(p['gb'] for p in a['parts'] if p['key'] == 'weights'), vals[2])

    def test_qwen_text_graph_matches_real_trainer_parameter_count(self):
        f = HEADERS['Qwen--Qwen3.5-2B']
        text, note = F._training_facts(f, {'method': 'dft'})
        self.assertEqual(text['totals']['params'], 1881825088)
        self.assertIn('MTP', note)
        self.assertTrue(any('linear_attn.in_proj_qkv' in r['name'] for r in text['modules']))
        self.assertFalse(any('visual' in r['name'] for r in text['modules']))
        self.assertIs(F._training_facts(f, {'method': 'vision_sft'})[0], f)
        value, note = F._weight_bytes(text, {'adapter': 'qlora4'}, 'torch', 2)
        # Historical actual Quanto payload: 1650.3 MiB, including adapters.
        self.assertLess(abs(value / 2**20 - 1650.3) / 1650.3, .02)
        self.assertIn('Conv1d', note)

    def test_mlx_also_quantizes_embeddings(self):
        f = HEADERS['HuggingFaceTB--SmolLM2-135M']
        qmlx, _ = F._weight_bytes(f, {'adapter': 'qlora4'}, 'mlx', 2)
        qtorch, _ = F._weight_bytes(f, {'adapter': 'qlora4'}, 'torch', 2)
        self.assertLess(qmlx, qtorch)
        self.assertAlmostEqual(qmlx, f['totals']['params'] * (.5+4/64), delta=1<<20)

    def test_already_packed_checkpoint_never_requantized(self):
        f = {**HEADERS['HuggingFaceTB--SmolLM2-135M'], 'quant': {'bits': 8, 'scheme': 'mlx'}}
        for fw in ('mlx', 'torch'):
            self.assertEqual(F._weight_bytes(f, {'adapter': 'qlora4'}, fw, 2)[0], f['totals']['bytes'])

    def test_reference_keeps_its_own_loaded_format(self):
        f = HEADERS['HuggingFaceTB--SmolLM2-135M']
        s = {'model':'headers', 'target':'mlx:gpu', 'method':'dpo', 'adapter':'qlora4', 'reference':'separate'}
        with patch.object(F.MF, 'components', return_value=f) as read:
            b = F.budget(s, facts=f, host=HOST)
        read.assert_called_once_with('separate')
        parts = {p['key']:p['gb'] for p in b['parts']}
        self.assertAlmostEqual(parts['method']-parts['activations'], f['totals']['bytes']/2**30)
        self.assertGreater(parts['method']-parts['activations'], parts['weights'])

    def test_inactive_judge_does_not_inflate_supervised_budget(self):
        with patch.object(F.MF, 'components', side_effect=AssertionError('Inactive judge was read')):
            a = self.budget()
            b = self.budget(judge='saved-from-another-method')
        self.assertEqual(a['peak_gb'], b['peak_gb'])

    def test_mlx_float32_checkpoint_uses_float32_activations(self):
        f = HEADERS['HuggingFaceTB--SmolLM2-135M']
        fp32 = {**f, 'modules':[{**r,'weight_dtype':'F32'} for r in f['modules']]}
        s = {'model':'headers', 'target':'mlx:gpu', 'method':'sft'}
        half = F.budget(s, facts=f, host=HOST)
        full = F.budget(s, facts=fp32, host=HOST)
        self.assertEqual(full['logits_workspace_gb'], 2*half['logits_workspace_gb'])

    def test_logit_path_depends_on_backend_and_objective(self):
        f = HEADERS['Qwen--Qwen3.5-2B']
        a, note = F._logit_bytes({'method': 'dft'}, f, 'torch', 1, 2048, 2)
        full, _ = F._logit_bytes({'method': 'orpo'}, f, 'torch', 1, 2048, 2)
        self.assertLess(a, full / 3); self.assertIn('TRL fused', note)
        self.assertEqual(F._logit_bytes({'method': 'sft', 'label_smoothing': .1}, f, 'torch', 1, 2048, 2)[0], full)
        mlx, _ = F._logit_bytes({'method': 'dft'}, f, 'mlx', 1, 2048, 2)
        self.assertEqual(mlx, full / 2)
        self.assertEqual(F._logit_bytes({'method':'sft','long_context':True,'chunk_size':64}, f, 'mlx',1,2048,2)[0], mlx/32)
        with patch.object(F, '_trl_tiles', return_value=None):
            self.assertEqual(F._logit_bytes({'method':'dft'}, f, 'torch',1,2048,2)[0], full)

    def test_host_uses_governor_available_and_same_reserve(self):
        from bistro_local.headroom import TrainingGovernor
        h = {'total':16<<30, 'available':8<<30, 'floor':1.6*(1<<30), 'wired':0}
        with patch.object(TrainingGovernor, 'host', return_value=h), patch.object(F, '_HOST', [0, None]):
            got = F.host_memory()
        self.assertEqual(got['other'], 8<<30); self.assertEqual(got['reserve'], 2<<30)
        self.assertIn('headroom.host', got['basis'])

    def test_nonnegative_parts_and_cached_latency(self):
        worst = 0
        for i in range(100):
            start = time.perf_counter()
            b = self.budget(adapter='qlora4', batch_size=i%4+1, max_length=128+i)
            worst = max(worst, time.perf_counter()-start)
            self.assertTrue(all(p['gb'] >= 0 for p in b['parts']))
            self.assertTrue(math.isfinite(b['peak_gb']))
        self.assertLess(worst, .15)
        self.assertNotIn('torch', sys.modules); self.assertNotIn('mlx.core', sys.modules)
        print('PASS R12 100 cached budgets; max_ms', round(worst*1000, 3))

    def test_preflight_requires_same_checkpoint_and_finite_peak(self):
        s = {'model':'headers', 'target':'torch:mps', 'method':'sft'}
        f = HEADERS['HuggingFaceTB--SmolLM2-135M']
        a = F.budget(s, facts=f, host=HOST)
        hint = {'spec_key':a['spec_key'], 'peak_gb':1.25}
        b = F.budget({**s, 'preflight':hint}, facts=f, host=HOST)
        self.assertEqual(b['basis'], 'measured'); self.assertEqual(b['peak_gb'], 1.25)
        changed = F.budget({**s,'preflight':hint}, facts={**f,'revision':'replacement'}, host=HOST)
        self.assertNotEqual(changed['basis'], 'measured')
        for bad in (-1, 0, float('nan'), float('inf'), '1'):
            b = F.budget({**s,'preflight':{**hint,'peak_gb':bad}}, facts=f, host=HOST)
            self.assertNotEqual(b['basis'], 'measured'); self.assertTrue(math.isfinite(b['peak_gb']))

    def test_calibration_scope_and_machine_guard(self):
        s = json.loads(Path(__file__).with_name('page.json').read_text())['results'][0]['spec']
        f = HEADERS['HuggingFaceTB--SmolLM2-135M']
        with patch.object(F, '_r12_machine', return_value=True):
            self.assertEqual(F.budget(s, facts=f, host=HOST)['basis'], 'calibrated')
            for changes in ({'lora_r':32}, {'max_length':256}, {'method':'dpo'}, {'batch_size':2}, {'eval':'holdout'}):
                self.assertEqual(F.budget({**s,**changes}, facts=f, host=HOST)['basis'], 'estimate')
        with patch.object(F, '_r12_machine', return_value=False):
            self.assertEqual(F.budget(s, facts=f, host=HOST)['basis'], 'estimate')

    def test_recorded_charge_fit_and_independent_validation(self):
        f = HEADERS['HuggingFaceTB--SmolLM2-135M']
        errors = []
        with patch.object(F, '_r12_machine', return_value=True):
            for name in ('charge_calibration.json', 'charge_validation.json'):
                rows = json.loads(Path(__file__).with_name(name).read_text())['results']
                self.assertEqual(len(rows), 6)
                for row in rows:
                    b = F.budget(row['spec'], facts=f, host=HOST)
                    observed = max(row['charged_gb'], max(e['memory']['peak_bytes']+e['memory']['cache_bytes'] for e in row['memory'])/2**30)
                    error = 100*(b['peak_gb']/observed-1)
                    self.assertEqual(b['basis'], 'calibrated')
                    self.assertGreaterEqual(error, 0); self.assertLessEqual(error, 15)
                    self.assertLessEqual(error, b['error_pct'])
                    errors.append(error)
        print('PASS R12 recorded charge predictions: 12/12 above measurement; max_error_pct', round(max(errors), 4))


if __name__ == '__main__': unittest.main(verbosity=2)
