"""Host-side regression checks: validation, process-group STOP, state and catalog."""
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

from bistro_local.train import jobs, methods, spec
from bistro_local.train.optimizers import catalog
from bistro_local.train.compat import reset_prompt_cache


def target(fw):
    return [{'id': fw+(':mps' if fw=='torch' else ':gpu'), 'framework':fw,
             'device':'mps' if fw=='torch' else 'gpu','kind':fw,'name':'test'}]


def test_invalid_mlx_optimizer_rejected_before_launch():
    s, err, _ = spec.check({'model':'model','data':'data','method':'sft','target':'mlx:gpu','optimizer':'qhadam'}, target('mlx'))
    assert any('not installed' in e for e in err)
    assert 'qhadam' not in [r['id'] for r in catalog()]


def test_real_optimizer_hyperparameters():
    s, err, _ = spec.check({'model':'model','data':'data','method':'sft','target':'mlx:gpu','optimizer':'sgd',
                           'optimizer_params':{'momentum':.75,'nesterov':True}}, target('mlx'))
    assert not err
    cfg,_=spec.mlx_config(s,'data','out',30,100)
    assert cfg['optimizer_config']['sgd']['momentum']==.75
    assert cfg['optimizer_config']['sgd']['nesterov'] is True
    assert methods.FIELD['optimizer']['choices']['mlx']=='mlx_optimizers'


def test_dpo_bias_resolved_before_run():
    for bias in ('all','lora_only'):
        for ref_free in (True,False):
            _, err, _ = spec.check({'model':'model','data':'data','method':'dpo','target':'torch:mps',
                                    'lora_bias':bias,'ref_free':ref_free},target('torch'))
            assert len(err)==1 and 'bias terms set to none' in err[0]


def test_reset_in_place_keeps_constructor_settings():
    class Window:
        def __init__(self,max_size,keep=0):
            self.max_size,self.keep,self.offset,self.keys=max_size,keep,0,None
    c=Window(123,4); c.offset=100;c.keys='allocated'
    assert reset_prompt_cache((c,))[0] is c
    assert c.offset==0 and c.keys is None and c.max_size==123 and c.keep==4


def test_stop_kills_process_group_with_unresponsive_grandchild(tmp_path,monkeypatch):
    monkeypatch.setattr(jobs,'ROOT',tmp_path)
    d=tmp_path/'owned';d.mkdir()
    childfile=d/'pid'
    script='''import os,signal,subprocess,sys,time
signal.signal(signal.SIGTERM,signal.SIG_IGN)
p=subprocess.Popen([sys.executable,'-c','import signal,time;signal.signal(signal.SIGTERM,signal.SIG_IGN);time.sleep(90)'])
open(sys.argv[1],'w').write(str(p.pid))
time.sleep(90)
'''
    p=subprocess.Popen([sys.executable,'-c',script,str(childfile)],start_new_session=True)
    jobs._PROCS[d.name]=p
    (d/'spec.json').write_text(json.dumps({'name':'owned','framework':'mlx','device':'gpu','model':'tiny'}))
    jobs._write_status(d,state='running',pid=p.pid,pgid=p.pid)
    try:
        deadline=time.monotonic()+2
        while time.monotonic()<deadline and (not childfile.exists() or not childfile.read_text()): time.sleep(.01)
        child=int(childfile.read_text())
        t=time.monotonic();st=jobs.stop(d.name)
        assert st['state']=='stopping' and time.monotonic()-t<.2
        p.wait(timeout=4.8)
        import psutil
        deadline=t+4.9
        while time.monotonic()<deadline and psutil.pid_exists(child):
            if psutil.Process(child).status()==psutil.STATUS_ZOMBIE:break
            time.sleep(.02)
        assert time.monotonic()-t<5
        assert not psutil.pid_exists(child) or psutil.Process(child).status()==psutil.STATUS_ZOMBIE
    finally:
        try:os.killpg(p.pid,signal.SIGKILL)
        except ProcessLookupError:pass
        p.wait(); jobs._PROCS.pop(d.name,None)


def test_training_state_topic(monkeypatch,tmp_path):
    from bistro_local.lean import state
    from bistro_local import paths
    monkeypatch.setattr(paths,'SETTINGS_DIR',tmp_path)
    monkeypatch.setattr(jobs,'ROOT',tmp_path)
    d=tmp_path/'run';d.mkdir()
    (d/'spec.json').write_text(json.dumps({'name':'run','framework':'mlx','device':'gpu','model':'tiny'}))
    jobs._write_status(d,state='running',phase='train',pid=os.getpid())
    jobs._PUB.pop('training',None)
    jobs._publish()
    v=state.read(['training'])
    assert v['topics']['training']['model']=='tiny'
    jobs._publish()
    assert not state.read(['training'],v['v'])['topics']


if __name__ == '__main__':
    import contextlib, inspect, tempfile
    from unittest.mock import patch
    class Patches:
        def __init__(self, stack): self.stack=stack
        def setattr(self, obj, key, val): self.stack.enter_context(patch.object(obj,key,val))
    for name, fn in list(globals().items()):
        if not name.startswith('test_'): continue
        with contextlib.ExitStack() as stack, tempfile.TemporaryDirectory() as tmp:
            kw={k:Path(tmp) if k=='tmp_path' else Patches(stack) for k in inspect.signature(fn).parameters}
            fn(**kw)
        print('PASS',name,flush=True)
