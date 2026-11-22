"""Run.sh and Resources/app-layout proofs with a launcher PATH and HTTP STOP."""
from pathlib import Path
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import urllib.request

from p1_matrix import REPO, lock


def main():
    lease=lock();root=Path('/Volumes/soonRICO/bistro_local/_test/p1-training');results=[]
    try:
        root.mkdir(parents=True,exist_ok=True)
        if not (root/'data.jsonl').exists():
            (root/'data.jsonl').write_text(''.join(json.dumps({'prompt':f'Count {i}.','completion':f'The count is {i}.'})+'\n' for i in range(24)))
        with tempfile.TemporaryDirectory(prefix='bistro-p1-host-') as tmp:
            tmp=Path(tmp)
            app=tmp/'Resources/app';app.mkdir(parents=True)
            for src,dst in ((REPO/'bistro',app/'bistro'),(REPO/'local_mlx/bistro_local',app/'bistro_local')):
                shutil.copytree(src,dst,ignore=shutil.ignore_patterns('__pycache__','._*'))
            for i,(label,fw) in enumerate((('run.sh','mlx'),('Resources/app','torch'))):
                port=7874+i;cfg=tmp/f'settings-{i}';cfg.mkdir()
                env=dict(os.environ,PORT=str(port),BISTRO_OPEN_BROWSER='0',BISTRO_SETTINGS_DIR=str(cfg),BISTRO_LOCAL_ROOT=str(root),HF_HUB_CACHE=str(root/'hub'),HF_DATASETS_CACHE=str(root/'datasets'),BISTRO_WORK_DIR=str(root/'work'),BISTRO_P1_GPU_LOCK_HELD='1',BISTRO_PYTHON=sys.executable,PYTHONPATH=str(app) if i else os.pathsep.join([str(REPO/'local_mlx'),str(REPO)]),PATH='/usr/bin:/bin:/usr/sbin:/sbin',TOKENIZERS_PARALLELISM='false')
                cmd=[str(REPO/'local_mlx/run.sh')] if i==0 else [sys.executable,'-B','-m','bistro_local.app']
                logpath=tmp/f'host-{i}.log';stream=logpath.open('w')
                server=subprocess.Popen(cmd,env=env,cwd=REPO if i==0 else app,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
                jobpid=None
                def call(path,body=None):
                    req=urllib.request.Request(f'http://127.0.0.1:{port}'+path,data=json.dumps(body).encode() if body is not None else None,headers={'Content-Type':'application/json'})
                    with urllib.request.urlopen(req,timeout=60) as response:return json.load(response)
                try:
                    deadline=time.monotonic()+90
                    while time.monotonic()<deadline:
                        try:
                            h=call('/api/health')
                            if h.get('ready'):break
                            if h.get('error'):raise RuntimeError(h['error'])
                        except (OSError,ValueError):pass
                        if server.poll() is not None:raise AssertionError(logpath.read_text()[-4000:])
                        time.sleep(.2)
                    else:raise AssertionError('Host never became ready: '+logpath.read_text()[-4000:])
                    spec={'name':f'host-{i}-stop','model':str(root/'mlx-q4') if fw=='mlx' and (root/'mlx-q4').exists() else 'HuggingFaceTB/SmolLM2-135M','data':str(root/'data.jsonl'),'method':'sft' if fw=='mlx' else 'dft','target':fw+(':gpu' if fw=='mlx' else ':mps'),'adapter':'qlora4','max_steps':10000,'batch_size':1,'grad_accum':1,'max_length':64,'lora_r':4,'lora_alpha':8,'eval':'none','save_every':10,'log_every':1,'keep_optimizer':True,'responses_only':False,'output_dir':str(root/f'host-output-{i}')}
                    st=call('/api/train/start',{'spec':spec})
                    assert 'job' in st,st
                    jid=st['job']['id'];jobpid=st['job'].get('pid')
                    deadline=time.monotonic()+90
                    while time.monotonic()<deadline:
                        j=call('/api/train/job?id='+jid)
                        if any(e['kind']=='metric' and 'loss' in e for e in j['events']):break
                        if j['status']['state'] in ('error','done'):raise AssertionError(j)
                        time.sleep(.1)
                    else:raise AssertionError('No training metric')
                    live=call('/api/state?topics=runtime,training&since=-1')
                    assert live['topics'].get('runtime',{}).get('repo')==spec['model'],live
                    t=time.monotonic();st=call('/api/train/stop',{'id':jid})
                    import psutil
                    while time.monotonic()-t<5:
                        if not psutil.pid_exists(jobpid) or psutil.Process(jobpid).status()==psutil.STATUS_ZOMBIE:break
                        time.sleep(.02)
                    seconds=time.monotonic()-t
                    assert seconds<5,(label,'STOP deadline')
                    assert call('/api/health')['ready']
                    r={'launch':label,'framework':fw,'stop_seconds':round(seconds,3),'host_alive':True,'runtime_model':live['topics']['runtime']['repo'],'launcher_path':env['PATH']}
                    results.append(r);print('PASS',json.dumps(r),flush=True)
                except Exception:
                    print(logpath.read_text()[-7000:],flush=True);raise
                finally:
                    if jobpid:
                        try:os.killpg(jobpid,signal.SIGKILL)
                        except (ProcessLookupError, PermissionError):pass
                    server.terminate()
                    try:server.wait(timeout=3)
                    except subprocess.TimeoutExpired:server.kill();server.wait()
                    stream.close()
            (REPO/'local_mlx/tests/gpu/p1_host_results.json').write_text(json.dumps(results,indent=2))
        return 0
    finally:lease.rmdir()
if __name__=='__main__':
    try:sys.exit(main())
    except Exception as e:print('FAIL',type(e).__name__,str(e),flush=True);raise
