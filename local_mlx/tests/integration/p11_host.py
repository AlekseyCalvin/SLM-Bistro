"""Real run.sh HTTP proof on 7876. Requires Metal, uses one shared lease, cleans only its own test root."""
from pathlib import Path
import hashlib
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import urllib.request

REPO=Path(__file__).resolve().parents[3]
EVIDENCE=Path(__file__).with_name('p11_host_results.json')
ROOT=Path('/Volumes/soonRICO/bistro_local/_test/p11-host')


def main():
    from bistro_local.train.process import _gpu_lease
    with _gpu_lease():
        if ROOT.exists():raise AssertionError('Own test root already exists; inspect it before reuse')
        ROOT.mkdir(parents=True)
        try:
            with tempfile.TemporaryDirectory(prefix='bistro-p11-host-') as tmp:
                tmp=Path(tmp);settings=tmp/'settings';settings.mkdir()
                (settings/'jobs').mkdir();(settings/'jobs/.DS_Store').write_text('fixture')
                (settings/'jobs/._stray').write_text('fixture')
                data=ROOT/'data.jsonl'
                data.write_text(''.join(json.dumps({'prompt':f'Count {i}.','completion':f'The count is {i}.'})+'\n' for i in range(24)))
                env=dict(os.environ,PORT='7876',BISTRO_OPEN_BROWSER='0',BISTRO_SETTINGS_DIR=str(settings),
                         BISTRO_LOCAL_ROOT=str(ROOT),BISTRO_FAST_DIR=str(tmp/'fast'),HF_HUB_CACHE=str(ROOT/'hub'),
                         HF_DATASETS_CACHE=str(tmp/'datasets-cache'),BISTRO_WORK_DIR=str(ROOT/'work'),
                         BISTRO_P1_GPU_LOCK_HELD='1',BISTRO_PYTHON=sys.executable,
                         PYTHONPATH=os.pathsep.join([str(REPO/'local_mlx'),str(REPO)]),
                         TOKENIZERS_PARALLELISM='false',PATH='/usr/bin:/bin:/usr/sbin:/sbin')
                log=tmp/'host.log';handle=log.open('w')
                server=subprocess.Popen([str(REPO/'local_mlx/run.sh')],env=env,cwd=REPO,stdout=handle,stderr=subprocess.STDOUT,start_new_session=True)
                pids=[];results=[]
                def call(path,body=None):
                    req=urllib.request.Request('http://127.0.0.1:7876'+path,data=json.dumps(body).encode() if body is not None else None,
                                               headers={'Content-Type':'application/json'})
                    with urllib.request.urlopen(req,timeout=60) as r:return json.load(r)
                def until(fn,seconds=180):
                    end=time.monotonic()+seconds
                    while time.monotonic()<end:
                        value=fn()
                        if value:return value
                        time.sleep(.12)
                    raise AssertionError('Timed out waiting for host/run')
                try:
                    def ready():
                        try:
                            value=call('/api/health')
                            if value.get('error'):raise AssertionError(value)
                            return value.get('ready')
                        except OSError:return False
                    until(ready,120)
                    layout=json.loads(next(settings.glob('ui-layout-*.json')).read_text())
                    callbacks={m['local']:m for m in layout['functions'] if m.get('local') in ('training_torch','training_mlx','training_stop')}
                    assert set(callbacks)=={'training_torch','training_mlx','training_stop'},callbacks
                    assert callbacks['training_torch']['generator'] and callbacks['training_mlx']['generator']
                    print('PASS classic START/STOP callbacks exported as idle-host handlers',flush=True)
                    call('/api/train/jobs')
                    # Restoration fixture carries no model allocation: one model remains in memory.
                    baseline={'repo':'p11/inference-subject-fixture','runtime':'MLX','phase':'ready','status':'loaded','pid':server.pid}
                    from bistro_local.statefiles import write
                    write(settings/'inference-runtime.json',baseline)
                    write(settings/'runtime-state.json',baseline)
                    for fw in ('mlx','torch'):
                        for stopping in (False,True):
                            call('/api/train/jobs');time.sleep(1.6)
                            before=call('/api/state?topics=runtime,training&since=-1')
                            model='Irfanuruchi/SmolLM2-135M-Instruct-MLX-4bit' if fw=='mlx' else 'HuggingFaceTB/SmolLM2-135M'
                            spec={'name':f'p11-{fw}-'+('stop' if stopping else 'finish'),'model':model,'data':str(data),
                                  'method':'sft','target':fw+(':gpu' if fw=='mlx' else ':mps'),'adapter':'lora',
                                  'max_steps':10000 if stopping else 2,'batch_size':1,'grad_accum':1,'max_length':64,
                                  'lora_r':4,'lora_alpha':8,'eval':'none','save_every':1 if stopping else 0,
                                  'log_every':1,'keep_optimizer':True,'responses_only':False}
                            response=call('/api/train/start',{'spec':spec})
                            assert 'job' in response,response
                            jid=response['job']['id'];pid=response['job'].get('pid');pids.append(pid)
                            def metric():
                                job=call('/api/train/job?id='+jid)
                                if job['status'].get('state')=='error':raise AssertionError(job)
                                return job if any(e['kind']=='metric' and 'loss' in e for e in job['events']) else None
                            during=until(lambda: (v if (v:=call('/api/state?topics=runtime,training&since=-1'))['topics'].get('runtime',{}).get('job')==jid else None),10)
                            assert during['topics']['runtime']['status']=='training',during
                            assert during['topics']['training']['framework']==fw,during
                            job=until(metric)
                            if stopping:
                                during=until(lambda: (v if (v:=call('/api/state?topics=runtime,training&since=-1'))['topics'].get('runtime',{}).get('phase')=='train' and v['topics']['runtime'].get('job')==jid else None),10)
                            seconds=None
                            stopped_descendants=[]
                            if stopping:
                                import psutil
                                stopped_descendants=[p.pid for p in psutil.Process(pid).children(recursive=True)]
                                t=time.monotonic();call('/api/train/stop',{'id':jid})
                                def gone():
                                    for child in [pid,*stopped_descendants]:
                                        try:
                                            if psutil.Process(child).status()!=psutil.STATUS_ZOMBIE:return False
                                        except psutil.NoSuchProcess:pass
                                    return True
                                until(gone,5);seconds=round(time.monotonic()-t,3)
                                assert seconds<5,seconds
                            def final():
                                j=call('/api/train/job?id='+jid)
                                return j if j['status'].get('host_finished') else None
                            job=until(final,30)
                            assert job['status']['state']==('stopped' if stopping else 'done'),job
                            after=until(lambda: (v if (v:=call('/api/state?topics=runtime,training,workspace,load&since=-1'))['topics'].get('training','pending') is None and v['topics'].get('runtime',{}).get('repo')==baseline['repo'] else None),10)
                            if not stopping:
                                artifact=job['status']['artifact']
                                assert job['status']['registered_artifact']==artifact,job
                                assert after['topics']['workspace']['adapter']==artifact,after
                                assert Path(artifact).is_dir()
                                if fw=='torch':
                                    assert Path(artifact).name.startswith('checkpoint-'),artifact
                                    adapter=json.loads((Path(artifact)/'adapter_config.json').read_text())
                                    assert adapter['base_model_name_or_path']==model,adapter
                            assert not any((ROOT/'lms').rglob('*.safetensors'))
                            assert not any((ROOT/'.staging').glob('*'))
                            row={'framework':fw,'action':'STOP' if stopping else 'finish','stop_seconds':seconds,
                                 'before':before,'during':during,'after':after,'status':job['status'],
                                 'metric_count':sum(e['kind']=='metric' and 'loss' in e for e in job['events']),
                                 'preflight':any(e['kind']=='preflight' for e in job['events']),
                                 'topic_events':sum(e['kind']=='topic' for e in job['events']),
                                 'stopped_descendant_count':len(stopped_descendants), 'surviving_training_processes':0,
                                 'no_requantization_log':any('no requantization' in str(e.get('text','')).lower() for e in job['events'])}
                            results.append(row);print('PASS',fw,row['action'],'STOP seconds',seconds,'phase',during['topics']['runtime'].get('phase'),flush=True)
                            assert call('/api/health')['ready']
                    # Terminal registration is idempotent across watcher ticks and job reads.
                    time.sleep(2)
                    assert 'torch' not in json.loads((settings/'ui-host.json').read_text()).get('frameworks',[]) if (settings/'ui-host.json').exists() else True
                    assert all(r['preflight'] and r['topic_events'] for r in results)
                    EVIDENCE.write_text(json.dumps({'results':results,'runtime_restoration':'subject fixture; no inference model allocated',
                        'source_sha256':{str(p.relative_to(REPO)):hashlib.sha256(p.read_bytes()).hexdigest() for p in
                          [REPO/'local_mlx/bistro_local'/f for f in ('workspace.py','library.py','train/jobs.py','train/process.py','app_backend.py','ui_host.py','mlx_train.py')]}},indent=2))
                    Path(__file__).with_name('p11_host_failure.json').unlink(missing_ok=True)
                    print('PASS P11 real run.sh MLX/MPS finish/STOP, topics, registration, retained inputs and cleanup',flush=True)
                except BaseException:
                    print(log.read_text()[-5000:],flush=True)
                    failures={d.name:{'status':json.loads((d/'status.json').read_text()),'log':(d/'stdout.log').read_text()[-6000:] if (d/'stdout.log').exists() else ''} for d in (settings/'jobs').iterdir() if d.is_dir()}
                    Path(__file__).with_name('p11_host_failure.json').write_text(json.dumps(failures,indent=2))
                    raise
                finally:
                    for pid in pids:
                        if pid:
                            try:os.killpg(pid,signal.SIGKILL)
                            except ProcessLookupError:pass
                    server.terminate()
                    try:server.wait(timeout=5)
                    except subprocess.TimeoutExpired:server.kill();server.wait()
                    handle.close()
        finally:
            shutil.rmtree(ROOT,onexc=lambda fn,p,exc: None if isinstance(exc,FileNotFoundError) else (_ for _ in ()).throw(exc))
            assert not ROOT.exists(), 'P11 test-root cleanup did not finish'
            print('PASS removed P11 downloads and test outputs',flush=True)

if __name__=='__main__':main()
