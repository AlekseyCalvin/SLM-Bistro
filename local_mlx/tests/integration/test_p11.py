"""Framework-free P11 integration regressions; all state is isolated before imports."""
import json
import os
from pathlib import Path
import struct
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = tempfile.TemporaryDirectory(prefix='bistro-p11-unit-')
os.environ.update(BISTRO_SETTINGS_DIR=ROOT.name+'/settings',BISTRO_LOCAL_ROOT=ROOT.name+'/files',
                  BISTRO_FAST_DIR=ROOT.name+'/fast')
from bistro_local import paths, statefiles, workspace as W, library as L
from bistro_local.train import jobs as J
from bistro_local.lean import state


def tensor(folder, name='adapters.safetensors', value=1.0):
    folder.mkdir(parents=True,exist_ok=True)
    head=json.dumps({'weight':{'dtype':'F32','shape':[1],'data_offsets':[0,4]}}).encode()
    (folder/name).write_bytes(struct.pack('<Q',len(head))+head+struct.pack('<f',value))


class Integration(unittest.TestCase):
    def setUp(self):
        import shutil
        shutil.rmtree(paths.SETTINGS_DIR,ignore_errors=True)
        paths.SETTINGS_DIR.mkdir()
        J.ROOT.mkdir()
        J._PUB.clear();J._PUB['last']=None;J._RELAY.clear()

    def job(self,name='run',**status):
        d=J.ROOT/name;d.mkdir()
        statefiles.write(d/'spec.json',{'method':'sft','model':'owner/model','framework':'mlx','device':'gpu','name':name})
        statefiles.write(d/'status.json',status)
        return d

    def test_runtime_strays_phase_restore(self):
        old=W.publish_runtime(model='inference/model',runtime='MLX',status='loaded')
        (J.ROOT/'.DS_Store').write_text('junk');(J.ROOT/'._run').write_text('junk')
        d=self.job(state='running',phase='preflight',pid=os.getpid())
        value=W.runtime_state()
        self.assertEqual((value['repo'],value['phase']),('owner/model','preflight'))
        statefiles.write(paths.SETTINGS_DIR/'runtime-state.json',{})
        statefiles.write(d/'status.json',{'state':'stopped'})
        self.assertEqual(W.runtime_state(),old)

    def test_register_once_without_frameworks_or_lms_copy(self):
        d=self.job(state='done')
        out=Path(ROOT.name)/'adapter';tensor(out)
        statefiles.write(d/'status.json',{'state':'done','artifact':str(out)})
        with patch.object(W,'add',wraps=W.add) as add,patch('bistro_local.registration.resolve',return_value={}):
            J._finish(d);J._finish(d)
            self.assertEqual(add.call_count,1)
        self.assertEqual(statefiles.read(d/'status.json')['registered_artifact'],str(out))
        self.assertEqual(W.active()['adapter'],str(out))
        self.assertFalse(any(name in sys.modules for name in ('torch','mlx.core','transformers')))
        self.assertFalse(any(paths.folder('lms').iterdir()))

    def test_nonfinite_artifact_rejected(self):
        out=Path(ROOT.name)/'nonfinite';tensor(out,value=float('nan'))
        self.assertFalse(W.finite_weights(out))

    def test_quantized_selection_retained(self):
        quant=Path(ROOT.name)/'quant';quant.mkdir(exist_ok=True)
        statefiles.write(paths.SETTINGS_DIR/'workspace.json',{'id':str(quant),'repo':'owner/model','adapter':''})
        self.assertEqual(W.training_source('owner/model'),str(quant))

    def test_topics_restore_after_terminal(self):
        old=W.publish_runtime(model='inference/model',runtime='MLX',status='loaded')
        d=self.job(state='running',phase='train',pid=os.getpid())
        J._publish()
        self.assertEqual(state.read(['runtime','training'])['topics']['runtime']['job'],d.name)
        statefiles.write(d/'status.json',{'state':'stopped'})
        J._publish()
        got=state.read(['runtime','training'])['topics']
        self.assertEqual(got['runtime'],old);self.assertIsNone(got['training'])

    def test_process_topic_relay(self):
        d=self.job(state='done')
        (d/'events.jsonl').write_text(json.dumps({'kind':'topic','topic':'load','value':{'id':'actual','status':'done'}})+'\n')
        J._publish();v=state.read(['load'])
        self.assertEqual(v['topics']['load']['id'],'actual')
        J._publish();self.assertEqual(v['v'],state.read()['v'])

    def test_recover_leases_after_killed_child(self):
        for keep,usable,retained in (('after_success',False,False),('after_success',True,True),
                                     ('never',True,False),('always',False,True)):
            name='lease-'+keep+str(usable)
            d=self.job(name,state='stopped')
            stage=paths.ROOT/'.staging'/name;stage.mkdir(parents=True,exist_ok=True)
            (stage/'config.json').write_text('{}')
            L._record({'id':'owner/'+name,'kind':'model','path':str(stage),'status':'staging',
                       'manifest':{'config.json':2},'job':name,'keep':keep,'active_load':True,'pid':999999})
            statefiles.write(d/'inputs.json',{'usable':usable})
            with patch('bistro_local.registration.resolve',return_value={}):L.finish_training_inputs(d)
            # Always retention normally commits during prepare; simulate this boundary too.
            self.assertEqual(bool(L.locate('owner/'+name)),retained)
            self.assertFalse(stage.exists())

    def test_classic_host_routing(self):
        from bistro_local import ui_host
        for kind in ('training_torch','training_mlx','training_stop'):
            fn=ui_host.local_function({'local':kind,'roles':[]})
            self.assertTrue(callable(fn))
        self.assertFalse(any(name in sys.modules for name in ('torch','mlx.core','transformers')))

    def test_tokenizer_lease_never_becomes_a_primary_model(self):
        from types import SimpleNamespace as NS
        from bistro_local import progress
        d=self.job('template',state='done')
        s={'model':str(d),'data':str(d),'template_repo':'p11-template/tokenizer','framework':'torch'}
        files={'config.json':b'{}','tokenizer_config.json':b'{}','model.safetensors':b'not downloaded'}
        def download(repo,*,local_dir,allow_patterns,**kw):
            for name in allow_patterns:(Path(local_dir)/name).write_bytes(files[name])
        with patch('huggingface_hub.HfApi') as api,patch('huggingface_hub.snapshot_download',side_effect=download),\
             patch.object(L,'policy',return_value='after_success'),patch.object(progress,'SINK',lambda *a:None):
            api.return_value.repo_info.return_value=NS(sha='revision',siblings=[NS(rfilename=k,size=len(v)) for k,v in files.items()])
            inputs=L.TrainingInputs(s,d);inputs.prepare();inputs.ready();inputs.close()
        self.assertEqual(inputs.leases[0][1].kind,'tokenizer')
        self.assertTrue(L.locate('p11-template/tokenizer',kind='tokenizer'))
        self.assertIsNone(L.locate('p11-template/tokenizer',kind='model'))
        self.assertFalse(L.target('p11-template/tokenizer').exists())

    def test_kill_during_incomplete_always_transfer_cleans_staging(self):
        d=self.job('incomplete',state='stopped')
        p=paths.ROOT/'.staging'/'incomplete';p.mkdir(parents=True,exist_ok=True)
        (p/'weight').write_bytes(b'part')
        L._record({'id':'p11-incomplete/model','kind':'model','path':str(p),'status':'staging',
                   'manifest':{'weight':1000},'job':d.name,'keep':'always','active_load':True})
        L.finish_training_inputs(d)
        self.assertFalse(p.exists())
        self.assertIsNone(L.locate('p11-incomplete/model'))

    def test_classic_torch_preserves_kwargs_and_model_identity(self):
        from bistro_local.train import methods, spec
        s=dict(methods.defaults(),method='sft',model='owner/base',data='data',name='classic',framework='torch',device='cpu')
        raw=spec.torch_kwargs(s)
        raw.update(custom_template_str='Exact template',target_modules_str='q_proj,v_proj',hf_write_token='secret',
                   clone_template_repo='owner/template')
        captured=[]
        result={'status':{'state':'done'},'events':[{'kind':'legacy_view','svg':'<svg/>','archive':None}]}
        with patch.object(J,'checked_start',side_effect=lambda v:captured.append(v) or {'id':'job'}),\
             patch.object(J,'follow',return_value=iter([result])),patch('bistro_local.macmon.telemetry_html',return_value='telemetry'):
            output=list(J.classic_torch(raw))
        self.assertEqual(captured[0]['legacy_kwargs']['custom_template_str'],'Exact template')
        self.assertNotIn('hf_write_token',captured[0]['legacy_kwargs'])
        self.assertEqual(captured[0]['model'],'owner/base')
        self.assertEqual(captured[0]['template_repo'],'owner/template')
        self.assertEqual(output[0][0],'<svg/>')

    def test_run_lora_uses_the_common_jobs(self):
        from bistro_local.mlx_train import run_lora
        captured=[]
        with patch.object(J,'checked_start',side_effect=lambda s:captured.append(s) or {'id':'job'}),\
             patch.object(J,'follow',return_value=iter([{'events':[{'kind':'done','text':'finished'}]}])):
            self.assertEqual(list(run_lora('owner/base',Path('data'),Path('adapter'),num_layers=7,rank=4,scale=3)),['finished'])
        self.assertEqual(captured[0]['lora_alpha'],12)
        self.assertEqual(captured[0]['mlx_num_layers'],7)
        self.assertTrue(captured[0]['mlx_prepared_data'])

    def test_menu_reports_run_without_a_selected_model(self):
        self.job(state='running',phase='preflight',pid=os.getpid())
        badge=W.menu_badge()
        for value in ('owner/model','MLX','preflight'):self.assertIn(value,badge)

    def test_stop_during_download_already_has_gpu_lease_identity(self):
        from contextlib import contextmanager
        from bistro_local.train import process, runner
        d=self.job('download',state='running')
        @contextmanager
        def lease():yield 12345
        def downloading(inputs):
            self.assertEqual(statefiles.read(d/'status.json')['gpu_lease_inode'],12345)
            raise RuntimeError('injected transfer failure')
        with patch.object(process,'_gpu_lease',lease),patch.object(runner,'_SPEC',{'model':'owner/base'}),\
             patch.dict(runner._OUT,dir=d),patch.object(runner,'emit',lambda *a,**k:None),\
             patch.object(L.TrainingInputs,'prepare',downloading),patch.object(L.TrainingInputs,'close') as close:
            with self.assertRaisesRegex(RuntimeError,'injected transfer failure'):
                with process.gpu_lease():self.fail('Must not yield after failed transfer')
            close.assert_called_once()

    def test_legacy_stop_targets_only_the_active_local_run(self):
        entries=[{'id':'remote','kind':'train','state':'running','target':'runpod:remote'},
                 {'id':'queued','kind':'train','state':'queued','target':'torch:mps'},
                 {'id':'active','kind':'train','state':'running','target':'mlx:gpu'}]
        with patch.object(J,'listing',return_value=entries),patch.object(J,'stop') as stop:
            J.stop_training();stop.assert_called_once_with('active')

    def test_inference_update_during_training_is_restored_afterwards(self):
        d=self.job(state='running',phase='train',pid=os.getpid())
        loaded={'repo':'other/model','runtime':'PyTorch · MPS','status':'loaded','phase':'ready','pid':os.getpid()}
        self.assertEqual(W.receive_runtime(loaded)['job'],d.name)
        statefiles.write(d/'status.json',{'state':'done'})
        self.assertEqual(W.runtime_state(),loaded)

    def test_explicit_idle_does_not_revive_stale_execution_metrics(self):
        statefiles.write(paths.SETTINGS_DIR/'execution-metrics.json',{'repo':'stale','pid':os.getpid()})
        W.publish_runtime()
        self.assertFalse(W.runtime_state().get('repo'))


if __name__=='__main__':
    try:unittest.main()
    finally:
        from bistro_local.progress import close_writer
        close_writer();ROOT.cleanup()
