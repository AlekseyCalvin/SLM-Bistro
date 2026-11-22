"""P8 persistence proofs, stdlib only. Run with python -m bistro_local.course_store_test.

--owner-copy imports a copy of real manifests into a fresh _test/p8-* root,
compares counts/content/hashes, and removes only that test's own directory.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

from . import store


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False), encoding='utf-8')


class StoreTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix='bistro-p8-')
        self.base = Path(self.tmp.name)
        self.settings, self.root = self.base / 'settings', self.base / 'data'
        self.s = store.Store(self.base / 'state.sqlite3', settings=self.settings, root=self.root)

    def tearDown(self):
        self.tmp.cleanup()

    def test_identity_wal_change_log_and_restart(self):
        ids = [store.new_id() for _ in range(200)]
        self.assertEqual(sorted(set(ids)), ids)
        self.assertTrue(all(len(i) == 26 and i[0] <= '7' for i in ids))
        rid = self.s.put('setting', 'x', {'n': 1})
        self.s.put('setting', 'x', {'n': 1})
        self.assertEqual(len(self.s.changes()), 1)
        self.s.put('setting', 'x', {'n': 2})
        self.s.delete('setting', 'x')
        self.assertIsNone(self.s.row('setting', 'x'))
        row = self.s.row('setting', 'x', include_deleted=True)
        self.assertEqual(row['id'], rid)
        self.assertEqual(row['revision'], 3)
        self.assertEqual([c['operation'] for c in self.s.changes()], ['put', 'put', 'delete'])
        reopened = store.Store(self.s.database, settings=self.settings, root=self.root)
        self.assertEqual(reopened.device_id, self.s.device_id)
        with self.s._connect() as db:
            self.assertEqual(db.execute('PRAGMA journal_mode').fetchone()[0], 'wal')
            self.assertEqual(db.execute('PRAGMA integrity_check').fetchone()[0], 'ok')
            with self.assertRaises(sqlite3.IntegrityError):
                db.execute('DELETE FROM changes')
            with self.assertRaises(sqlite3.IntegrityError):
                db.execute('UPDATE changes SET revision=5')

    def test_read_only_import_updates_deletion_and_conflicts(self):
        path = self.settings / 'settings.json'
        write(path, {'a': 1, 'hf_token': 'do not retain'})
        before = path.read_bytes()
        self.assertEqual(self.s.read_document(path)['hf_token'], '[redacted]')
        self.s.update_document(path, lambda d: dict(d, a=2))
        self.s.import_document(path)
        self.assertEqual(self.s.read_document(path)['a'], 2)
        write(path, {'a': 3})
        with self.assertRaisesRegex(ValueError, 'conflicts'):
            self.s.import_document(path, refresh=True)
        path.write_bytes(before)
        self.s.delete('document', self.s.document_key(path))
        self.assertEqual(self.s.read_document(path), {})
        self.s.import_legacy()
        self.assertEqual(self.s.read_document(path), {})
        self.assertEqual(path.read_bytes(), before)
        self.assertEqual(len(self.s.list('setting')), 0)

    def test_transaction_failure_has_no_partial_rows_or_changes(self):
        with self.assertRaises(TypeError):
            with self.s.transaction() as db:
                self.s._put(db, 'setting', '', 'good', 1)
                self.s._put(db, 'setting', '', 'bad', object())
        self.assertEqual(self.s.list('setting'), [])
        self.assertEqual(self.s.changes(), [])

    def test_parallel_process_read_modify_write(self):
        path = self.settings / 'counter.json'
        self.s.write_document(path, {'n': 0})
        code = '''from bistro_local.store import Store
import sys
s=Store(sys.argv[1],settings=sys.argv[2],root=sys.argv[3])
for i in range(25):s.update_document(sys.argv[4],lambda d:dict(n=d['n']+1))
'''
        ps = [subprocess.Popen([sys.executable, '-B', '-c', code, str(self.s.database), str(self.settings), str(self.root), str(path)]) for _ in range(4)]
        for p in ps:
            self.assertEqual(p.wait(timeout=30), 0)
        self.assertEqual(self.s.read_document(path), {'n': 100})
        self.assertEqual(len(self.s.changes()), 101)

    def course(self):
        folder = self.root / 'courses' / 'a'
        return folder / 'course.json', {'schema': 'bistro-course/2', 'id': 'old-id', 'folder': str(folder),
            'activities': [{'id': 'act', 'text': 'За окнами'}], 'modules': {}, 'artifacts': [],
            'events': [{'id': 'e1', 'group': 'chat', 'kind': 'conversation', 'state': {'raw': [
                {'role': 'user', 'content': 'Привет'}, {'role': 'assistant', 'content': 'Hello'}]}}]}

    def test_course_projection_and_removed_messages(self):
        path, c = self.course()
        write(path, c)
        before = path.read_bytes()
        self.s.import_document(path)
        self.assertEqual(len(self.s.list('course')), 1)
        self.assertEqual(len(self.s.list('course_item')), 1)
        self.assertEqual(len(self.s.list('course_event')), 1)
        self.assertEqual(len(self.s.list('conversation')), 1)
        self.assertEqual([r['data']['content'] for r in self.s.list('message')], ['Привет', 'Hello'])
        c['events'][0]['state']['raw'].pop()
        self.s.write_document(path, c)
        self.assertEqual(len(self.s.list('message')), 1)
        self.assertEqual(len(self.s.list('message', include_deleted=True)), 2)
        self.assertEqual(path.read_bytes(), before)

    def test_artifact_relative_path_and_content_hash(self):
        artifact = self.root / 'adapters' / 'a.safetensors'
        artifact.parent.mkdir(parents=True)
        artifact.write_bytes(b'weights fixture')
        path, c = self.course()
        c['artifacts'] = [{'path': str(artifact), 'kind': 'adapter'}]
        self.s.write_document(path, c)
        ref = self.s.list('artifact')[0]['data']['reference']
        self.assertEqual(ref['root'], 'data')
        self.assertEqual(ref['path'], 'adapters/a.safetensors')
        self.assertEqual(ref['sha256'], hashlib.sha256(artifact.read_bytes()).hexdigest())
        self.assertNotIn(b'weights fixture', self.s.database.read_bytes())

    def test_events_partial_append_restart_and_checkpoint_formats(self):
        d = self.settings / 'jobs' / 'old-run'
        write(d / 'spec.json', {'name': 'run', 'parent': None})
        write(d / 'status.json', {'state': 'done'})
        p = d / 'events.jsonl'
        first = b'{"kind":"checkpoint","step":2,"path":"/missing","optimizer":true}\n'
        p.write_bytes(first + b'{"kind":"metric"')
        self.s.index_run(d)
        self.assertEqual(len(self.s.list('run_event')), 1)
        reopened = store.Store(self.s.database, settings=self.settings, root=self.root)
        with p.open('ab') as f:
            f.write(b',"step":3}\n')
        reopened.index_run(d)
        reopened.index_run(d)
        events = reopened.list('run_event')
        self.assertEqual(len(events), 2)
        self.assertEqual(events[1]['data']['offset'], len(first))
        p.write_bytes(b'{"kind":"metric","step":9}\n')
        reopened.index_run(d)
        self.assertEqual(len(reopened.list('run_event')), 1)
        self.assertEqual(reopened.list('run_event')[0]['data']['event']['step'], 9)

    def test_export_restore_preserves_ids_and_history(self):
        path, c = self.course()
        self.s.write_document(path, c)
        self.s.put('setting', 'forgotten', 1)
        self.s.delete('setting', 'forgotten')
        out = self.base / 'export.json'
        counts = self.s.export_bundle(out)
        other = store.Store(self.base / 'other.sqlite3', settings=self.settings, root=self.root)
        self.assertEqual(other.restore_bundle(out), counts)
        self.assertNotEqual(other.device_id, self.s.device_id)
        self.assertEqual(other.list('message'), self.s.list('message'))
        self.assertEqual(other.changes(), self.s.changes())
        self.assertEqual(other.read_document(path), c)
        with self.assertRaises(FileExistsError):
            self.s.export_bundle(out)
        exported = self.base / 'legacy-export'
        self.s.export_legacy(exported)
        self.assertEqual(json.loads((exported / 'courses/old-id/course.json').read_text()), c)
        with self.assertRaises(FileExistsError):
            self.s.export_legacy(exported)

    def test_recipes_facts_settings_and_legacy_conversation(self):
        write(self.root / 'templates/bistro/writing.json', {'name': 'Writing', 'tab': 'bistro', 'values': {'T': .9}})
        write(self.settings / 'train_recipes.json', [{'name': 'Study', 'spec': {'method': 'sft'}}])
        write(self.settings / 'registration/a.json', {'id': 'lab/model', 'bits': 4})
        write(self.settings / 'settings.json', {'root': str(self.root), 'course_hub_backup': False})
        write(self.root / 'courses/bistro/old.json', {'id': 'old', 'tab': 'bistro', 'state': {'history': [{'role': 'user', 'content': 'old chat'}]}})
        result = self.s.import_legacy()
        self.assertEqual(result, {'documents': 5, 'runs': 0, 'errors': []})
        self.assertEqual(len(self.s.list('recipe')), 2)
        self.assertEqual(len(self.s.list('setting')), 2)
        self.assertEqual(len(self.s.list('library_fact')), 1)
        self.assertEqual(len(self.s.list('message')), 1)

    def test_projects_manual_save_export_and_new_recipe_api(self):
        from . import paths, projects as P, courses
        with patch.object(paths, 'SETTINGS_DIR', self.settings), patch.object(paths, 'ROOT', self.root), \
             patch.object(paths, 'SETTINGS_FILE', self.settings / 'settings.json'), \
             patch.object(courses, 'TEMPLATE_DIR', self.root / 'templates'), \
             patch.object(courses, 'COURSE_DIR', self.root / 'courses'), \
             patch.dict(os.environ, {'BISTRO_STATE_DB': str(self.s.database)}):
            P.WORKING.clear()
            c = P.create('Translation', autosave=False)
            self.assertEqual(len(c['id']), 26)
            P.accept([{'id': 'test-event', 'course_id': c['id'], 'module': 'bistro', 'action': 'Reply', 'kind': 'conversation', 'state': {'history': [{'role': 'user', 'content': 'unsaved'}]}}])
            self.assertEqual(store.read(Path(c['folder']) / 'course.json')['events'], [])
            P.configure(True, False, False, 15, 'JSONL', '', False, '', 'auto', False, False)
            self.assertEqual(store.read(Path(c['folder']) / 'course.json')['events'], [])
            P.save()
            P.WORKING.clear()
            self.assertEqual(len(P.get(c['id'])['events']), 1)
            self.assertEqual(P.import_project(c['folder'])['id'], c['id'])
            exported = P.export_project(self.base / 'course-export')
            self.assertEqual(len(json.loads((exported / 'course.json').read_text())['events']), 1)
            self.assertFalse((Path(c['folder']) / 'course.json').exists())
            courses.save_template('bistro', 'Personal', {'Temperature': .7})
            self.assertIn('Personal', courses.list_templates('bistro'))
            self.assertTrue(courses.delete_template('bistro', 'Personal'))
            self.assertNotIn('Personal', courses.list_templates('bistro'))
            legacy = courses.create('bistro', 'A chat')
            self.assertEqual(courses.get('bistro', legacy['id'])['title'], 'A chat')
            self.assertTrue(courses.file_of(legacy).is_file())
            courses.delete('bistro', legacy['id'])
            self.assertIsNone(courses.get('bistro', legacy['id']))
            P.WORKING.clear()

    def test_chat_recovery_and_clear_no_arbitrary_state(self):
        from . import chat_history as H
        with patch.object(store, 'default_store', return_value=self.s):
            components = {1: {'type': 'chatbot', 'props': {'label': 'Chat'}}, 2: {'type': 'textbox', 'props': {'type': 'password'}}}
            layout = H.layout_key(components)
            messages = [{'role': 'user', 'content': 'A verse'}]
            H.remember('desk', layout, {'1': messages, '2': 'credential'}, components, {'3': messages, '4': {'model': 'object'}})
            saved = H.load('desk', layout)
            self.assertEqual(saved['values'], {'1': messages})
            self.assertEqual(saved['raw'], {'3': messages})
            self.assertEqual(H.load('desk', 'different-layout')['values'], {})
            retained = {'3': messages}
            H.remember('desk', layout, {'1': []}, components, retained)
            self.assertEqual(retained, {'3': []})
            self.assertEqual(H.load('desk', layout)['raw'], {})
            self.assertEqual(self.s.list('message'), [])

    def test_no_heavy_imports(self):
        code = "import bistro_local.store,bistro_local.chat_history,sys; assert not any(k in sys.modules for k in ('torch','transformers','mlx.core','scipy','trl')); print('PASS P8 light imports')"
        result = subprocess.run([sys.executable, '-B', '-c', code], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('PASS P8 light imports', result.stdout)

    def test_default_store_recovers_when_database_is_recreated(self):
        from . import paths
        database = self.base / 'recreated/state.sqlite3'
        with patch.object(paths, 'SETTINGS_DIR', self.settings), patch.object(paths, 'ROOT', self.root), \
             patch.dict(os.environ, {'BISTRO_STATE_DB': str(database)}):
            first = store.default_store()
            first.put('setting', 'a', 1)
            shutil.rmtree(database.parent)
            second = store.default_store()
            self.assertNotEqual(first.device_id, second.device_id)
            self.assertEqual(second.list('setting'), [])

    def test_actual_runner_persists_once_at_end_and_restores_worker_history(self):
        # Run the real dispatch path without a model. This uses an isolated interpreter
        # because importing lean.runner deliberately installs Gradio stand-ins.
        code = '''import os,sys
os.environ.update(BISTRO_SETTINGS_DIR=sys.argv[1]+'/settings',BISTRO_LOCAL_ROOT=sys.argv[1]+'/data',BISTRO_FAST_DIR=sys.argv[1]+'/fast')
from unittest.mock import patch
from bistro_local.lean.runner import Runner
from bistro_local import ui_host,chat_history,store
messages=[{'role':'user','content':'verse'},{'role':'assistant','content':'response'}]
payload={'functions':[{'id':9,'backend':True,'module':'test','name':'test_chat','local':None,'inputs':[],'outputs':[1],'targets':[]}],
 'config':{'components':[{'id':1,'type':'chatbot','props':{'label':'Chat'}}]}}
r=Runner(payload)
def worker(meta,values,session,ed):
 for i in range(10):yield 'data',r._remember_out(session,meta,[messages])
 ui_host.CLIENT.sessions[session]={'5':messages}
with patch.object(r,'_worker',worker),patch.object(chat_history,'save',wraps=chat_history.save) as save:
 assert len(list(r.run(9,[],'desk')))==10
 assert save.call_count==1,save.call_count
ui_host.CLIENT.sessions.clear()
new=Runner(payload)
assert new.values.get('desk')=={'1':messages}
assert ui_host.CLIENT.sessions['desk']=={'5':messages}
assert len(store.default_store().list('message'))==2
print('PASS P8 actual runner restart, raw-history recovery, one commit per reply')
'''
        r = subprocess.run([sys.executable, '-B', '-c', code, str(self.base)], capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn('PASS P8 actual runner restart', r.stdout)

    def test_jobs_checkpoint_and_forget_keep_compatibility_and_tombstones(self):
        from . import paths
        from .train import jobs
        d = self.settings / 'jobs/test-run'
        write(d / 'spec.json', {'name': 'one', 'framework': 'mlx', 'device': 'gpu'})
        write(d / 'status.json', {'state': 'done'})
        checkpoint = self.root / 'adapters/a.safetensors'
        checkpoint.parent.mkdir(parents=True)
        checkpoint.write_bytes(b'fixture')
        event = {'kind': 'checkpoint', 'step': 2, 'path': str(checkpoint), 'optimizer': True}
        raw = json.dumps(event, separators=(',', ':')).encode() + b'\n'
        (d / 'events.jsonl').write_bytes(raw)
        with patch.object(store, 'default_store', return_value=self.s), patch.object(jobs, 'ROOT', self.settings / 'jobs'), \
             patch.object(jobs, 'ensure_watcher'):
            self.assertEqual(jobs.checkpoints('test-run'), [{'step': 2, 'path': str(checkpoint), 'optimizer': True, 'here': True}])
            self.assertEqual(jobs.get('test-run')['events'], [event])
            self.assertEqual(jobs.get('test-run', len(raw))['events'], [])
            self.assertEqual(jobs.listing()[0]['id'], 'test-run')
            jobs.forget('test-run')
            self.assertIsNone(self.s.row('run', 'test-run'))
            self.assertTrue(self.s.row('run', 'test-run', include_deleted=True)['deleted_at'])
            self.assertTrue(checkpoint.exists())
        # A legacy source copied back later cannot revive the deleted run.
        write(d / 'spec.json', {'name': 'one'})
        self.s.index_run(d)
        self.assertIsNone(self.s.row('run', 'test-run'))

    def test_slow_artifact_hash_does_not_hold_database_or_delay_indexing(self):
        s = store.Store(self.base / 'background.sqlite3', settings=self.settings, root=self.root, background_hashes=True)
        d = self.settings / 'jobs/run'
        write(d / 'spec.json', {'name': 'run'})
        artifact = self.root / 'adapter.safetensors'
        artifact.parent.mkdir(parents=True)
        artifact.write_bytes(b'fixture')
        (d / 'events.jsonl').write_text(json.dumps({'kind': 'checkpoint', 'path': str(artifact), 'step': 1}) + '\n')
        entered, release = threading.Event(), threading.Event()
        original = s.reference
        def slow(path, *, hash_file=True):
            if hash_file:
                entered.set()
                release.wait(5)
            return original(path, hash_file=hash_file)
        with patch.object(s, 'reference', slow):
            started = time.monotonic()
            s.index_run(d)
            self.assertLess(time.monotonic() - started, .5)
            self.assertTrue(entered.wait(1))
            started = time.monotonic()
            s.put('setting', 'responsive', True)
            self.assertLess(time.monotonic() - started, .5)
            row = s.list('artifact')[0]
            s.delete('artifact', row['legacy_key'], namespace=row['namespace'])
            release.set()
            s._hash_queue.join()
        self.assertEqual(s.list('artifact'), [])

    def test_restored_runs_remain_readable_without_protocol_files_and_forks_survive(self):
        from .train import jobs
        for name, parent in (('parent', None), ('fork', 'parent')):
            d = self.settings / 'jobs' / name
            write(d / 'spec.json', {'name': name, 'parent': parent, 'fork_step': 2})
            write(d / 'status.json', {'state': 'done'})
            (d / 'events.jsonl').write_text('{"kind":"metric","step":3,"loss":0.5}\n')
            self.s.index_run(d)
        archive = self.base / 'timelines.json'
        self.s.export_bundle(archive)
        restored = store.Store(self.base / 'timeline-restored.sqlite3', settings=self.base / 'absent', root=self.base / 'absent-data')
        restored.restore_bundle(archive)
        with patch.object(store, 'default_store', return_value=restored), patch.object(jobs, 'ROOT', self.base / 'absent/jobs'), \
             patch.object(jobs, 'ensure_watcher'):
            self.assertEqual(len(jobs.listing()), 2)
            data = jobs.get('fork')
            self.assertEqual(data['spec']['parent'], 'parent')
            self.assertEqual(data['events'][0]['step'], 3)
            self.assertGreater(data['offset'], 0)
            self.assertEqual(jobs.get('fork', data['offset'])['events'], [])
            jobs.forget('parent')
            self.assertEqual([r['id'] for r in jobs.listing()], ['fork'])
            self.assertEqual(jobs.get('fork')['events'][0]['loss'], .5)

    def test_selective_bridge_excludes_runtime_protocol_and_bootstrap_works(self):
        from . import paths
        with patch.object(paths, 'SETTINGS_DIR', self.settings), patch.dict(os.environ, {'BISTRO_STATE_DB': str(self.s.database)}):
            for relative in ('settings.json', 'file-library.json', 'registration/a.json', 'model_metadata/a.json', 'train_recipes.json'):
                self.assertTrue(store.manages(self.settings / relative), relative)
            for relative in ('runtime-state.json', 'jobs/a/status.json', 'ui-layout-a.json', 'secrets.json'):
                self.assertFalse(store.manages(self.settings / relative), relative)
            root = paths.ROOT
            del paths.ROOT
            try:
                self.assertEqual(store.default_store().read_document(self.settings / 'settings.json'), {})
            finally:
                paths.ROOT = root


def owner_copy():
    """The real-state proof deliberately never opens the owner's SQLite database."""
    source_settings = Path.home() / '.bistro_local'
    source_root = Path(json.loads((source_settings / 'settings.json').read_text()).get('root', source_settings / 'data'))
    base = source_root / '_test' / ('p8-' + store.new_id())
    settings, root = base / 'copy/settings', base / 'copy/data'
    copied, originals = {}, {}
    excluded = ('ui-layout-', 'lean-', 'execution-', 'runtime-', 'inference-runtime', 'ui-host', 'operation', 'secrets')

    def copy_file(src, dst):
        if not src.is_file() or src.name.startswith('.'):
            return
        data = src.read_bytes()
        originals[src] = hashlib.sha256(data).hexdigest()
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(data)
        copied[dst] = data

    try:
        for p in source_settings.glob('*.json'):
            if not p.name.startswith(('.', *excluded)):
                copy_file(p, settings / p.name)
        for src, dst in ((source_settings / 'registration', settings / 'registration'),
                         (source_settings / 'model_metadata', settings / 'model_metadata'),
                         (source_settings / 'inference-metadata', settings / 'inference-metadata'),
                         (source_root / 'courses', root / 'courses'), (source_root / 'templates', root / 'templates')):
            for p in src.rglob('*.json') if src.exists() else []:
                copy_file(p, dst / p.relative_to(src))
        for d in (source_settings / 'jobs').iterdir() if (source_settings / 'jobs').exists() else []:
            if d.is_dir() and not d.name.startswith('.'):
                for name in ('spec.json', 'status.json', 'events.jsonl'):
                    copy_file(d / name, settings / 'jobs' / d.name / name)
        # Registered chosen folders can live outside the default root.
        registry_path = settings / 'course-library.json'
        if registry_path.exists():
            reg = json.loads(registry_path.read_text())
            for i, entry in enumerate(reg.get('courses', {}).values()):
                old = Path(entry['folder'])
                new = root / 'registered' / str(i)
                for name in ('course.json', 'backup-status.json'):
                    copy_file(old / name, new / name)
                entry['folder'] = str(new)
            # Relocation is applied to the COPY only; expected contents include it.
            registry_path.write_text(json.dumps(reg), encoding='utf-8')
            copied[registry_path] = registry_path.read_bytes()
        s = store.Store(base / 'state.sqlite3', settings=settings, root=root)
        result = s.import_legacy()
        assert not result['errors'], result['errors']
        expected_docs = [p for p in copied if p.suffix == '.json' and 'jobs' not in p.relative_to(settings if p.is_relative_to(settings) else root).parts]
        for p in expected_docs:
            expected = store.clean(json.loads(copied[p]))
            assert s.read_document(p) == expected, str(p)
        for p, raw in copied.items():
            assert p.read_bytes() == raw, 'copy changed during import: ' + str(p)
        for p, digest in originals.items():
            assert hashlib.sha256(p.read_bytes()).hexdigest() == digest, 'owner source changed: ' + str(p)
        runs = s.list('run')
        expected_runs = [d for d in (settings / 'jobs').iterdir() if d.is_dir()] if (settings / 'jobs').exists() else []
        assert len(runs) == len(expected_runs)
        expected_events = sum(sum(1 for line in (d / 'events.jsonl').read_bytes().splitlines() if line.strip()) for d in expected_runs if (d / 'events.jsonl').exists())
        assert len(s.list('run_event')) == expected_events
        samples = 0
        for run in runs:
            d = settings / 'jobs' / run['legacy_key']
            for name in ('spec', 'status'):
                assert run['data'][name] == store.clean(store._raw(d / (name + '.json')))
                samples += 1
            if (d / 'events.jsonl').exists():
                raw_events = [json.loads(line) for line in (d / 'events.jsonl').read_bytes().splitlines() if line.strip()]
                indexed = s.list('run_event', parent=run['id'])
                for i in sorted(set([0, len(raw_events) - 1])) if raw_events else []:
                    assert indexed[i]['data']['event'] == store.clean(raw_events[i])
                    samples += 1
        count_before = len(s.changes(0, 10000))
        again = s.import_legacy()
        assert again == result and len(s.changes(0, 10000)) == count_before
        with s._connect() as db:
            assert db.execute('PRAGMA integrity_check').fetchone()[0] == 'ok'
            counts = {r[0]: r[1] for r in db.execute('SELECT kind,count(*) FROM rows WHERE deleted_at IS NULL GROUP BY kind')}
        print('PASS P8 real-state copy: ' + json.dumps({'documents_compared': len(expected_docs), 'run_samples_compared': samples, 'source_files_unchanged': len(originals), 'runs': len(runs), 'events': expected_events, 'counts': counts}, sort_keys=True))
        s.export_bundle(base / 'export.json')
        restored = store.Store(base / 'restored.sqlite3', settings=settings, root=root)
        restored.restore_bundle(base / 'export.json')
        assert restored.list('run_event') == s.list('run_event')
        assert restored.list('document') == s.list('document')
        print('PASS P8 real-state export/restore and idempotent re-import')
    finally:
        if base.exists():
            def cleanup_error(fn, path, exc):
                if not isinstance(exc, FileNotFoundError):
                    raise exc
            shutil.rmtree(base, onexc=cleanup_error)
        assert not base.exists()
        print('PASS P8 isolated real-state test root removed')


def project_contracts():
    """Re-use the existing mock-only Course/backup contracts, with isolated settings."""
    code = '''import runpy,unittest
ns=runpy.run_path('local_mlx/tests/test_projects.py')
cls=ns['ProjectsTests']
selected={'test_defaults_never_upload_or_create_remote_data','test_native_restore_rejects_a_different_registered_folder',
 'test_pausing_stops_capture_and_worker_only_emits_events','test_host_conversation_identity_survives_fresh_execution_contexts',
 'test_secrets_are_not_retained','test_legacy_import_keeps_source_and_converts_to_project',
 'test_actual_numeric_vectors_are_searchable_and_pinned_for_chat'}
names=[n for n in dir(cls) if n.startswith('test_') and ('backup' in n or n in selected)]
result=unittest.TextTestRunner(verbosity=1).run(unittest.TestSuite(cls(n) for n in names))
if not result.wasSuccessful():raise SystemExit(1)
print('PASS P8 existing Course/backup contracts:',len(names),'tests; mock Hub only')
'''
    with tempfile.TemporaryDirectory(prefix='bistro-p8-projects-') as tmp:
        env = dict(os.environ, BISTRO_SETTINGS_DIR=tmp + '/settings', BISTRO_LOCAL_ROOT=tmp + '/data',
                   BISTRO_FAST_DIR=tmp + '/fast', BISTRO_NO_MLX='1')
        result = subprocess.run([sys.executable, '-B', '-c', code], env=env)
        if result.returncode:
            raise SystemExit(result.returncode)


if __name__ == '__main__':
    if '--owner-copy' in sys.argv:
        owner_copy()
    elif '--projects' in sys.argv:
        project_contracts()
    else:
        unittest.main()
