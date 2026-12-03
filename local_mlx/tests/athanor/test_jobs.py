import json
import os
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch
from bistro_local.merge import jobs
from bistro_local import paths
from test_core import fixture

class JobTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory(prefix='r9be-job-');self.root=Path(self.tmp.name)
        self.stack=[]
        for ctx in [patch.object(jobs,'ROOT',self.root/'work/athanor'),patch.object(paths,'folder',lambda kind:self.root/kind),
                    patch.object(paths,'SETTINGS_DIR',self.root/'settings'),
                    # The jobs are the subject of this test, so they must not queue behind another session's model.
                    # BISTRO_P1_GPU_LOCK_HELD tells the training lease the test already owns the accelerator.
                    patch.dict(os.environ,{'BISTRO_SETTINGS_DIR':str(self.root/'settings'),'BISTRO_LOCAL_ROOT':str(self.root),
                                           'BISTRO_WORK_DIR':str(self.root/'work'),'BISTRO_ATHANOR_DEVICE':'cpu',
                                           'BISTRO_P1_GPU_LOCK_HELD':'1'})]:
            ctx.start();self.stack.append(ctx)
        fixture(self.root/'base')
    def tearDown(self):
        for job,p in list(jobs._PROCS.items()):
            if (jobs.ROOT/job).exists():
                if p.poll() is None:jobs.stop(job)
                p.wait(timeout=5);jobs._PROCS.pop(job,None)
        for ctx in reversed(self.stack):ctx.stop()
        self.tmp.cleanup()
    def spec(self,name='result',program='norm scale 2'):
        return {'kind':'edit','name':name,'base':str(self.root/'base'),'program':program}
    def wait(self,j):
        deadline=time.monotonic()+40
        while time.monotonic()<deadline:
            r=jobs.events(j)
            if not r['running']:
                time.sleep(.15);return jobs.events(j)
            time.sleep(.1)
        self.fail('Job timeout')
    def test_success_registration_offsets_and_same_second(self):
        a=jobs.start(self.spec('one'))['job'];b=jobs.start(self.spec('two'))['job'];self.assertNotEqual(a,b)
        for j in (a,b):
            r=self.wait(j);self.assertEqual(r['state'],'done',r)
            self.assertEqual(jobs.events(j,r['offset'])['events'],[])
            artifact=next(e for e in r['events'] if e['kind']=='artifact');self.assertEqual(artifact['registered'],artifact['path'])
            self.assertTrue(Path(artifact['path'],'athanor_edit.json').is_file())
            listed=next(x for x in jobs.listing() if x['job']==j);self.assertEqual(listed['path'],artifact['path'])
        with self.assertRaises(FileExistsError):jobs.start(self.spec('one'))
    def test_failure_and_no_partial(self):
        j=jobs.start(self.spec(program='layers.999 zero'))['job'];r=self.wait(j)
        self.assertEqual(r['state'],'error');self.assertIn('matches no tensor',r['events'][-1]['text'])
        self.assertFalse(jobs._out('result').exists());self.assertFalse(jobs._out('result').with_suffix('.partial').exists())
    def test_bad_spec_no_launch(self):
        for delta in [{'name':''},{'base':''},{'program':'* scale nan'},{'rounds':31},{'goal_prompts':'x'}, {'max_new_tokens':True}]:
            with self.subTest(delta=delta),self.assertRaises(ValueError):jobs.start({**self.spec(),**delta})
    def test_merge_options_validated_before_launch(self):
        ok = {'kind': 'merge', 'name': 'm', 'merge': {'method': 'linear', 'device': 'cpu', 'seed': 7, 'allow_crimes': False}}
        jobs.validate(ok)
        for delta in [{'device': 'tpu'}, {'seed': 'x'}, {'seed': 1.5}, {'allow_crimes': 'yes'}]:
            with self.subTest(delta=delta), self.assertRaises(ValueError):
                jobs.validate({**ok, 'merge': {**ok['merge'], **delta}})
    def test_loaded_inference_model_refused(self):
        with patch('bistro_local.workspace.runtime_state', return_value={'status':'loaded'}):
            with self.assertRaisesRegex(ValueError,'Unload'): jobs.start(self.spec())
        self.assertFalse(jobs.ROOT.exists())
    def test_merge_manifest_is_committed_with_output_and_seed(self):
        from bistro_local.merge import mk
        spec={'kind':'merge','name':'merged','merge':{'method':'linear','seed':23,'device':'cpu'}}
        def merge(s,out,log):out.mkdir(parents=True);return {'merge_method':'linear'}
        original=Path.rename
        def rename(source,dest):
            self.assertTrue((source/'athanor_merge.json').is_file())
            return original(source,dest)
        emit=type('Emit',(),{'__call__':lambda self,*a,**k:None,'log':lambda self,*a:None})()
        with patch.object(mk,'run',side_effect=merge),patch.object(Path,'rename',rename):jobs.run_merge(spec,emit)
        manifest=json.loads((jobs._out('merged')/'athanor_merge.json').read_text())
        self.assertEqual(manifest['options']['seed'],23)
    def test_partial_event_bytes(self):
        d=jobs.ROOT/'partial';d.mkdir(parents=True);(d/'spec.json').write_text(json.dumps(self.spec()))
        f=d/'events.jsonl';first=(json.dumps({'kind':'log','text':'é'})+'\n').encode();second=json.dumps({'kind':'done'}).encode()
        f.write_bytes(first+second[:8]);r=jobs.events('partial');self.assertEqual(r['offset'],len(first));self.assertEqual(len(r['events']),1)
        f.write_bytes(first+second+b'\n');self.assertEqual(jobs.events('partial',r['offset'])['events'][0]['kind'],'done')
        with self.assertRaises(ValueError):jobs.events('partial',-1)
    def test_unknown_paths(self):
        for j in ['','../elsewhere','.scratch','unknown']:
            with self.subTest(j=j),self.assertRaises(ValueError):jobs.stop(j)
    def test_pid_reuse_never_signalled(self):
        d=jobs.ROOT/'reuse';d.mkdir(parents=True);(d/'spec.json').write_text(json.dumps(self.spec()))
        (d/'pid').write_text(str(os.getpid()));(d/'birth').write_text('1')
        with patch.object(os,'killpg') as kill:
            jobs.stop('reuse');kill.assert_not_called()
    def test_restart_recovery_cleans_partial_and_torn_event(self):
        d=jobs.ROOT/'recover';d.mkdir(parents=True);(d/'spec.json').write_text(json.dumps(self.spec()))
        (d/'pid').write_text('999999999');(d/'birth').write_text('1')
        (d/'events.jsonl').write_bytes(b'{"kind":"log","text":"complete"}\n{"kind":')
        out=jobs._out('result');partial=out.with_name(out.name+'.partial');partial.mkdir(parents=True)
        reservation=out.with_name(out.name+'.reservation');reservation.write_text('recover')
        r=jobs.events('recover');self.assertEqual(r['state'],'error');self.assertEqual(r['events'][-1]['kind'],'error')
        self.assertFalse(partial.exists());self.assertFalse(reservation.exists());self.assertTrue((d/'finalized').exists())
        self.assertEqual(len(jobs.events('recover')['events']),2)
    def test_stop_catches_child_when_leader_exits_on_term(self):
        d=jobs.ROOT/'tree';d.mkdir(parents=True);(d/'spec.json').write_text(json.dumps(self.spec()))
        ready=self.root/'child-ready'
        child='import os,signal,time,pathlib;signal.signal(signal.SIGTERM,signal.SIG_IGN);pathlib.Path('+repr(str(ready))+').write_text(str(os.getpid()));time.sleep(60)'
        parent='import subprocess,sys,time;subprocess.Popen([sys.executable,"-c",'+repr(child)+']);time.sleep(60)'
        p=subprocess.Popen([sys.executable,'-c',parent],start_new_session=True)
        jobs._PROCS['tree']=p;(d/'pid').write_text(str(p.pid));(d/'birth').write_text(str(jobs._identity(p.pid)))
        records=[]
        try:
            for _ in range(100):
                if ready.exists():break
                time.sleep(.02)
            self.assertTrue(ready.exists());records=jobs._tree(p.pid);self.assertEqual(len(records),2)
            started=time.monotonic();r=jobs.stop('tree')
            self.assertFalse(r['running']);self.assertFalse(jobs._living(records));self.assertLess(time.monotonic()-started,5)
        finally:
            jobs._signal_tree(p.pid,signal.SIGKILL,records)
    def test_stop_escalates_exact_process_group(self):
        d=jobs.ROOT/'stubborn';d.mkdir(parents=True);(d/'spec.json').write_text(json.dumps(self.spec()))
        ready=self.root/'ready'
        code='import signal,time,pathlib;signal.signal(signal.SIGTERM,signal.SIG_IGN);pathlib.Path('+repr(str(ready))+').touch();time.sleep(60)'
        p=subprocess.Popen([sys.executable,'-c',code],start_new_session=True)
        jobs._PROCS['stubborn']=p;(d/'pid').write_text(str(p.pid));(d/'birth').write_text(str(jobs._identity(p.pid)))
        for _ in range(100):
            if ready.exists():break
            time.sleep(.02)
        started=time.monotonic();r=jobs.stop('stubborn');elapsed=time.monotonic()-started
        self.assertFalse(r['running']);self.assertLess(elapsed,5);self.assertEqual(p.wait(),-9)
        print(f'PASS ATHANOR bounded STOP {elapsed:.3f}s')

if __name__=='__main__':unittest.main()
