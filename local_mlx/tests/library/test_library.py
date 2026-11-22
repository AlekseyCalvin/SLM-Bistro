"""P5 safety/contract tests. All mutation is confined to a fresh _test/p5-* root, never the owner's library.
Run: PYTHONPATH=local_mlx local_mlx/.venv/bin/python -B local_mlx/tests/library/test_library.py
"""
from __future__ import annotations

import atexit
import json
import os
from pathlib import Path
import shutil
import struct
import sys
import tempfile
import threading
import time
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

TEST_PARENT = Path('/Volumes/soonRICO/bistro_local/_test')
TEST_PARENT.mkdir(parents=True,exist_ok=True)
TEST_ROOT = Path(tempfile.mkdtemp(prefix='p5-library-',dir=TEST_PARENT))
def cleanup():
    P.close_writer()
    if TEST_ROOT.exists():L._remove_tree(TEST_ROOT)
atexit.register(cleanup)
os.environ.update(BISTRO_LOCAL_ROOT=str(TEST_ROOT/'data'), BISTRO_SETTINGS_DIR=str(TEST_ROOT/'settings'),
                  HF_HUB_CACHE=str(TEST_ROOT/'data'/'hub'),HF_DATASETS_CACHE=str(TEST_ROOT/'data'/'datasets'),
                  BISTRO_FAST_DIR=str(TEST_ROOT/'fast'),BISTRO_NO_MLX='1')

from bistro_local import library as L, paths, progress as P, registration as R, statefiles, workspace as W
from bistro_local.lean import state
paths.DEFAULT_HF_HUB = TEST_ROOT/'unused-cache'
paths.DEFAULT_HF_DATASETS = TEST_ROOT/'unused-datasets'


def safe(d, cfg=None):
    d.mkdir(parents=True,exist_ok=True)
    (d/'config.json').write_text(json.dumps(cfg or {'model_type':'llama','max_position_embeddings':2048}))
    header = {'model.layers.0.self_attn.q_proj.weight':{'dtype':'F16','shape':[2,2],'data_offsets':[0,8]}}
    data = json.dumps(header).encode()
    (d/'model.safetensors').write_bytes(struct.pack('<Q',len(data))+data+b'\0'*8)
    return d


class LibraryTests(unittest.TestCase):
    def setUp(self):
        P.close_writer()
        for d in (paths.ROOT,paths.SETTINGS_DIR):
            if d.exists():L._remove_tree(d)
            d.mkdir(parents=True,exist_ok=True)
        paths.HUB.mkdir(parents=True)
        L._LEASES.clear()
        L._CONTEXT.loading = False
        P.SINK = None
        with P._LOCK:P._VALUE.clear();P._BARS.clear()

    def api(self):
        return NS(sha='revision',siblings=[NS(rfilename='config.json',size=2),NS(rfilename='model.safetensors',size=8)])

    def download(self,*a,**kw):
        d=Path(kw['local_dir']);d.mkdir(parents=True,exist_ok=True)
        (d/'config.json').write_text('{}');(d/'model.safetensors').write_bytes(b'weights!')
        return str(d)

    def prepare(self,keep='after_success'):
        L.policy(keep)
        with patch('huggingface_hub.HfApi') as api,patch('huggingface_hub.snapshot_download',side_effect=self.download):
            api.return_value.repo_info.return_value=self.api()
            lease=L.Lease('owner/model');lease.prepare()
        return lease

    def test_default_keeps_only_after_success(self):
        lease=self.prepare()
        self.assertTrue(lease.stage.exists());self.assertFalse(L.target('owner/model').exists())
        bundle=NS(repo_id=str(lease.path),path=str(lease.path))
        source=lease.path
        lease.success(bundle)
        self.assertFalse(source.exists());self.assertEqual(bundle.path,str(L.target('owner/model')))
        self.assertEqual(set(L._files(L.target('owner/model'))),{'config.json','model.safetensors'})
        self.assertEqual(L.locate('owner/model'),L.target('owner/model'))

    def test_an_active_staging_load_cannot_be_deleted(self):
        lease=self.prepare()
        with self.assertRaisesRegex(ValueError,'load to finish'):L.delete(str(lease.stage),trash=False)
        lease.fail()

    def test_failed_load_removes_only_its_staging(self):
        old=safe(paths.ROOT/'models'/'other'/'kept')
        lease=self.prepare();stage=lease.stage;lease.fail()
        self.assertFalse(stage.exists());self.assertTrue((old/'model.safetensors').exists())
        self.assertIn('Staging removed',P.current()['cleanup'])

    def test_always_keeps_even_if_runtime_fails(self):
        lease=self.prepare('always');lease.fail()
        self.assertTrue(L.target('owner/model').is_dir());self.assertIsNone(lease.stage)

    def test_never_keeps_but_loaded_reader_survives_until_release(self):
        lease=self.prepare('never');bundle=NS(repo_id=str(lease.path));lease.success(bundle)
        self.assertTrue(lease.stage.exists());self.assertFalse(L.target('owner/model').exists())
        L.release(bundle);self.assertFalse(lease.stage.exists())

    def test_partial_download_failure_is_cleaned(self):
        def failed(*a,**kw):self.download(*a,**kw);raise OSError('network disconnected')
        with patch('huggingface_hub.HfApi') as api,patch('huggingface_hub.snapshot_download',side_effect=failed):
            api.return_value.repo_info.return_value=self.api()
            with self.assertRaises(OSError):L.Lease('owner/model').prepare()
        self.assertEqual([p for p in (paths.ROOT/'.staging').glob('*') if not p.name.startswith('._')],[])

    def test_short_download_cannot_promote(self):
        def short(*a,**kw):self.download(*a,**kw);(Path(kw['local_dir'])/'model.safetensors').write_bytes(b'x')
        with patch('huggingface_hub.HfApi') as api,patch('huggingface_hub.snapshot_download',side_effect=short):
            api.return_value.repo_info.return_value=self.api()
            with self.assertRaisesRegex(ValueError,'verification'):L.Lease('owner/model').prepare()
        self.assertFalse(L.target('owner/model').exists())

    def cache(self,kind='models',revision='main-revision'):
        repo=paths.HUB/(kind+'--owner--model');snap=repo/'snapshots'/revision
        safe(snap);(repo/'refs').mkdir(exist_ok=True);(repo/'refs'/'main').write_text(revision)
        return repo,snap

    def test_migration_is_explicit_and_preserves_each_revision(self):
        repo,first=self.cache();second=safe(repo/'snapshots'/'older')
        (first/'._model.safetensors').write_bytes(b'AppleDouble')
        before={str(p.relative_to(repo)):p.read_bytes() for p in repo.rglob('*') if p.is_file()}
        preview=L.migrate()
        self.assertFalse(preview['executed']);self.assertTrue(repo.exists())
        self.assertEqual(before,{str(p.relative_to(repo)):p.read_bytes() for p in repo.rglob('*') if p.is_file()})
        report=L.migrate(execute=True,sources=[str(repo)])
        self.assertTrue(report['items'][0]['removed']);self.assertFalse(repo.exists())
        for item in report['items'][0]['copies']:
            dst=Path(item['destination']);self.assertTrue((dst/'model.safetensors').is_file())
            self.assertFalse(any(p.name.startswith('._') for p in dst.rglob('*')))
        self.assertEqual(len(L.inventory()['items']),2)
        self.assertEqual(L.locate('owner/model'),L.target('owner/model'))

    def test_migration_never_deletes_source_on_short_copy(self):
        repo,_=self.cache()
        real_copy=shutil.copyfile
        def corrupt(src,dst,*a,**kw):
            real_copy(src,dst,*a,**kw)
            if str(dst).endswith('.safetensors'):Path(dst).write_bytes(b'x')
        with patch.object(shutil,'copyfile',side_effect=corrupt):report=L.migrate(execute=True)
        self.assertEqual(report['items'][0]['status'],'retained');self.assertTrue(repo.exists())

    def test_migration_respects_transient_copy_budget(self):
        repo,_=self.cache()
        with patch.object(paths,'check_budget',return_value='root budget would be exceeded'):
            report=L.migrate(execute=True)
        self.assertEqual(report['items'][0]['status'],'retained');self.assertTrue(repo.exists())
        self.assertIn('headroom',report['items'][0]['error'])

    def test_migration_refuses_conflict_or_incomplete(self):
        repo,_=self.cache();dst=safe(L.target('owner/model'));(dst/'model.safetensors').write_bytes(b'wrong')
        self.assertEqual(L.migrate(execute=True)['items'][0]['status'],'retained');self.assertTrue(repo.exists())
        L._remove_tree(dst);(repo/'download.incomplete').write_bytes(b'partial')
        self.assertEqual(L.migrate(execute=True)['items'][0]['status'],'retained');self.assertTrue(repo.exists())

    def test_existing_cache_is_read_without_download_or_migration(self):
        repo,snap=self.cache()
        with patch('huggingface_hub.snapshot_download',side_effect=AssertionError('must reuse')):
            lease=L.Lease('owner/model');self.assertEqual(lease.prepare(),snap);lease.success()
        self.assertTrue(repo.exists());self.assertFalse(L.target('owner/model').exists())

    def test_delete_defaults_to_trash_and_refuses_live_reader_and_root(self):
        d=safe(L.target('owner/model'))
        W.publish_runtime(NS(repo_id=str(d),path=str(d)),model='owner/model')
        with self.assertRaisesRegex(ValueError,'Unload'):L.delete(str(d))
        W.publish_runtime()
        with self.assertRaises(ValueError):L.delete(str(paths.ROOT),trash=False)
        with patch.object(paths,'volume_of',return_value='/'),patch.object(paths,'HOME',TEST_ROOT):
            result=L.delete(str(d))
        self.assertTrue(result['trashed']);self.assertFalse(d.exists());self.assertTrue(Path(result['trash_path']).exists())
        L._remove_tree(Path(result['trash_path']))

    def test_running_job_protects_a_hub_id_without_an_absolute_model_path(self):
        d=safe(L.target('owner/model'))
        job=paths.SETTINGS_DIR/'jobs'/'live';job.mkdir(parents=True)
        statefiles.write(job/'spec.json',{'model':'owner/model'})
        statefiles.write(job/'status.json',{'state':'train','pid':os.getpid()})
        with self.assertRaisesRegex(ValueError,'Stop the run'):L.delete(str(d),trash=False)
        self.assertTrue(d.exists())

    def test_failed_staging_is_listed_and_deletable(self):
        d=paths.ROOT/'.staging'/'interrupted';d.mkdir(parents=True);(d/'weight.incomplete').write_bytes(b'partial')
        row=next(x for x in L.inventory()['items'] if x['path']==str(d))
        self.assertEqual(row['status'],'interrupted');self.assertGreaterEqual(row['size_on_disk'],128<<10)
        self.assertFalse(L.delete(str(d),trash=False)['trashed']);self.assertFalse(d.exists())

    def test_registration_headers_composition_cache_and_context(self):
        d=safe(paths.ROOT/'models'/'owner'/'test')
        f=R.resolve(str(d));self.assertEqual(f['context_length'],2048);self.assertEqual(f['parameters'],4)
        self.assertEqual(f['composition'][0]['params'],4);self.assertFalse(f['already_quantized'])
        with patch.object(R,'_read',side_effect=AssertionError('cache missed')):self.assertEqual(R.resolve(str(d)),f)
        (d/'config.json').write_text(json.dumps({'model_type':'llama','max_position_embeddings':4096,'quantization':{'bits':4,'group_size':64,'model.layers.0.self_attn.q_proj':{'bits':8}}}))
        q=R.resolve(str(d));self.assertEqual(q['context_length'],4096);self.assertTrue(q['quantization']['mixed'])
        self.assertEqual(q['quantization']['bits'],4);self.assertTrue(q['fine_tune']['as_is']);self.assertTrue(q['quantize_notice'])

    def test_gguf_registration_uses_header_and_is_inference_only(self):
        def string(s):
            value=s.encode();return struct.pack('<Q',len(value))+value
        values=[string('general.file_type')+struct.pack('<II',4,15),
                string('general.architecture')+struct.pack('<I',8)+string('llama'),
                string('llama.context_length')+struct.pack('<II',4,4096)]
        p=paths.ROOT/'small.gguf';p.write_bytes(b'GGUF'+struct.pack('<IQQ',3,0,len(values))+b''.join(values))
        f=R.resolve(str(p));self.assertEqual(f['format'],'gguf');self.assertEqual(f['runtime'],'llama.cpp')
        self.assertEqual(f['quantization']['scheme'],'Q4_K_M');self.assertEqual(f['context_length'],4096)
        self.assertFalse(f['fine_tune']['as_is'])

    def test_registration_does_not_import_frameworks(self):
        self.assertFalse(any(x in sys.modules for x in ('torch','transformers','mlx.core','scipy','trl')))

    def test_progress_topic_wakes_blocked_read_and_uses_real_counts(self):
        seen=[];v=state.read(['load'])['v']
        thread=threading.Thread(target=lambda:seen.append(state.read(['load'],v,2)))
        thread.start();P.start('Load model',model='owner/model');P.stage('weights',completed=2,total=4,unit='blocks')
        thread.join(3);self.assertFalse(thread.is_alive());self.assertIn('load',seen[0]['topics'])
        current=state.read(['load'])['topics']['load']
        self.assertEqual((current['completed'],current['total'],current['unit']),(2,4,'blocks'))
        self.assertGreaterEqual(current['elapsed_s'],0);self.assertEqual(current['stages'][0]['id'],'resolve')
        P.failure(OSError('network disconnected'));self.assertIn('Reconnect',P.current()['error']['action'])

    def test_download_progress_counts_bytes_without_double_count(self):
        P.start('Download')
        bar=P.download_tqdm()(total=20,unit='B',desc='weights.safetensors')
        bar.update(5);bar.update(5)
        current=P.current();self.assertEqual(current['completed'],10);self.assertEqual(current['total'],20)
        self.assertEqual(current['file'],'weights.safetensors');self.assertGreater(current['speed_bps'],0);bar.close()

    def test_xet_transfer_and_reconstruction_are_counted_once(self):
        P.start('Download')
        transfer=P.download_tqdm()(total=20,unit='B',desc='Downloading bytes')
        reconstruct=P.download_tqdm()(total=20,unit='B',desc='Reconstructing (incomplete total...)')
        transfer.update(10);reconstruct.update(10)
        self.assertEqual(P.current()['completed'],10)
        self.assertGreaterEqual(reconstruct.format_dict['rate'],0)
        reconstruct.set_postfix_str('network rate',refresh=False)
        transfer.close();reconstruct.close()

    def test_training_publishes_runtime_on_jobs_topic(self):
        d=paths.SETTINGS_DIR/'jobs'/'test';d.mkdir(parents=True)
        statefiles.write(d/'spec.json',{'model':'owner/training','framework':'mlx','device':'gpu'})
        statefiles.write(d/'status.json',{'state':'train','pid':os.getpid()})
        state.publish('jobs',[{'id':'test','state':'train'}])
        runtime=state.read(['runtime'])['topics']['runtime']
        self.assertEqual(runtime['repo'],'owner/training');self.assertEqual(runtime['status'],'training')

    def test_api_shapes_and_search_filters(self):
        from bistro_local import library_api as A
        from bistro_local.hub_catalog import Search, search
        d=safe(paths.ROOT/'models'/'owner'/'test')
        got=A.api_register({}, {'model':str(d)})
        self.assertIn('facts',got);self.assertIn('workspace',got);self.assertEqual(got['facts']['context_length'],2048)
        model=NS(id='owner/model-4bit',tags=['mlx'],safetensors={'total':100},card_data={},siblings=[NS(rfilename='model.safetensors',size=100)],downloads=12)
        with patch('bistro_local.hub_catalog._api') as api:
            api.return_value.list_models.return_value=[model]
            rows=search(Search(query='model',task='text-generation',format='mlx',max_parameters_b=1,sort='downloads'))
            kw=api.return_value.list_models.call_args.kwargs
            self.assertEqual(kw['pipeline_tag'],'text-generation');self.assertEqual(kw['sort'],'downloads')
        self.assertEqual(rows[0]['size_bytes'],100);self.assertEqual(rows[0]['downloads'],12)
        self.assertIn('basis',rows[0]['fits']);self.assertEqual(rows[0]['quantization']['bits'],4)


if __name__=='__main__':
    unittest.main(verbosity=2)
