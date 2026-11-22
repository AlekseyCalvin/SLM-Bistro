"""Host-only R6 regression checks. Run with PYTHONPATH=local_mlx python -B <this file>."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch, Mock
from types import SimpleNamespace
from contextlib import nullcontext

from bistro_local.train import finish as F, methods as M


class FinishChecks(unittest.TestCase):
    def test_checkpoint_validation(self):
        with tempfile.TemporaryDirectory() as d:
            files = [Path(d) / str(i) for i in (1, 2, 3)]
            for p in files: p.touch()
            ev = [{'kind': 'checkpoint', 'step': i+1, 'path': str(p)} for i, p in enumerate(files)]
            ev += [{'kind': 'metric', 'step': i+1, 'eval_loss': v, 'loss': 4-i} for i, v in enumerate([2., 1., 3.])]
            self.assertEqual(F.best_checkpoint(ev, d)['step'], 2)
            # A validation reading on an unsaved step cannot name weights that were never written.
            ev.append({'kind': 'metric', 'step': 4, 'eval_loss': .01})
            self.assertEqual(F.best_checkpoint(ev, d)['step'], 2)
            self.assertEqual(F.best_checkpoint(ev, d, validation=False)['step'], 3)

    def test_no_bad_metric_or_missing_checkpoint(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / 'weights'; p.touch()
            ev = [{'kind': 'metric', 'step': 1, 'loss': float('nan')},
                  {'kind': 'checkpoint', 'step': 1, 'path': str(p)},
                  {'kind': 'checkpoint', 'step': 2, 'path': str(p.parent / 'gone')}]
            self.assertEqual(F.best_checkpoint(ev, d)['path'], str(p))

    def test_disk_consent(self):
        s = {'name': 'r6', 'model': ''}
        with patch.object(F.shutil, 'disk_usage', return_value=Mock(free=10_000_000_000)):
            r = F.disk_check(s)
            self.assertTrue(r['confirmation_required'])
            self.assertEqual(len({v['device'] for v in r['volumes']}), len(r['volumes']))
            s['_merge_consent'] = F.consent(s)
            self.assertFalse(F.disk_check(s)['confirmation_required'])
            s['_merge_consent']['at'] = 0
            self.assertTrue(F.disk_check(s)['confirmation_required'])

    def test_pending_never_loads(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d); (p / 'events.jsonl').touch()
            s = {'name': 'r6', 'model': '', 'merge_when_done': True}
            with patch.object(F, 'disk_check', return_value={'confirmation_required': True, 'volumes': []}), patch.object(F, '_mlx_merge') as merge:
                events = []
                F.finish(s, p, str(p), lambda kind, **kw: events.append(kind))
                merge.assert_not_called()
                self.assertIn('merge_pending', events)
                self.assertEqual(json.loads((p/'merge-result.json').read_text())['state'], 'needs_confirmation')

    def test_upload_scopes(self):
        for mode, folders in [('adapter', ['/adapter']), ('merged', ['/model']), ('both', ['/adapter', '/model'])]:
            api = Mock()
            with self.subTest(mode=mode), patch('huggingface_hub.HfApi', return_value=api):
                s = {'push': True, 'upload_mode': mode, 'merged_repo': 'r6/model', 'hub_repo': 'r6/adapter'}
                F.upload(s, '/adapter', '/model', lambda *a, **kw: None)
                self.assertEqual(api.create_repo.call_count, len(folders))
                self.assertEqual([c.kwargs['folder_path'] for c in api.upload_folder.call_args_list], folders)
                self.assertIn('optimizer*', api.upload_folder.call_args.kwargs['ignore_patterns'])

    def test_registry(self):
        self.assertTrue(M.defaults()['merge_when_done'])
        self.assertEqual(M.defaults()['merged_precision'], 'trained')
        self.assertIn('merged_repo', M.FIELD)

    def test_separate_upload_repositories(self):
        from bistro_local.train.spec import check
        target = [{'id': 'torch:cpu', 'framework': 'torch', 'device': 'cpu', 'kind': 'cpu', 'name': 'CPU'}]
        spec = {'method': 'sft', 'model': 'model', 'data': 'data', 'target': 'torch:cpu',
                'push': True, 'upload_mode': 'both', 'hub_repo': 'r6/adapter', 'merged_repo': 'r6/adapter'}
        _, errors, _ = check(spec, target)
        self.assertIn('The adapter and merged model need different repositories.', errors)
        spec.update(upload_mode='merged', hub_repo='', merged_repo='r6/model')
        _, errors, _ = check(spec, target)
        self.assertEqual(errors, [])

    def test_runtime_reservation(self):
        from bistro_local.train import subject
        from bistro_local import ui_host, statefiles
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder); job = root / 'job'; job.mkdir()
            client = SimpleNamespace(start=lambda: 'inference ready')
            with patch.object(subject.paths, 'SETTINGS_DIR', root), patch.object(ui_host, 'CLIENT', client):
                statefiles.write(root / 'training-reservation.json', {'job': str(job)})
                statefiles.write(job / 'status.json', {'state': 'running'})
                subject.install()
                with self.assertRaisesRegex(ValueError, 'shared model'): client.start()
                statefiles.write(job / 'status.json', {'state': 'done', 'host_finished': True})
                self.assertEqual(client.start(), 'inference ready')

    def test_agent_draft_survives_page_save(self):
        from bistro_local.train import api
        with patch.object(api.J, 'listing', return_value=[]):
            version = api.draft({}, {})['v']
            api.draft({}, {'set': {'name': 'new agent run'}, 'by': 'R6 test'})
            api.draft({}, {'put': {'name': 'old page state'}})
            followed = api.draft({'v': [str(version)]}, {})
            self.assertEqual(followed['spec']['name'], 'new agent run')
            self.assertEqual(followed['by'], 'R6 test')
            self.assertEqual(api.draft({}, {})['spec']['name'], 'old page state')

    def test_merge_retry_keeps_checkpoint_and_updates_precision(self):
        from bistro_local.train import api
        from bistro_local import statefiles
        with tempfile.TemporaryDirectory() as folder:
            d = Path(folder)
            statefiles.write(d / 'spec.json', {'name': 'retry', 'model': 'base', 'merged_precision': 'trained'})
            statefiles.write(d / 'status.json', {'state': 'done', 'artifact': '/saved/checkpoint-1'})
            with patch.object(api.J, '_dir', return_value=d), patch.object(api.J, '_job_lock', return_value=nullcontext()), patch.object(api.J, '_tick') as tick, patch.object(F, 'disk_check', return_value={'confirmation_required': False}):
                api.finish_run({}, {'id': 'retry', 'op': 'merge', 'merged_precision': 'bfloat16'})
            saved = statefiles.read(d / 'spec.json')
            self.assertEqual(saved['merged_precision'], 'bfloat16')
            self.assertEqual(saved['_finish_only'], '/saved/checkpoint-1')
            self.assertEqual(statefiles.read(d / 'status.json')['state'], 'queued')
            tick.assert_called_once()


if __name__ == '__main__':
    unittest.main(verbosity=2)
