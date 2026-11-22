"""Real classic callback and run_lora proofs; isolated run.sh host on 7876 under the GPU lock."""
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

REPO=Path(__file__).resolve().parents[3]
ROOT=Path('/Volumes/soonRICO/bistro_local/_test/p11-compat')


def main():
    from bistro_local.train.process import _gpu_lease
    with _gpu_lease():
        assert not ROOT.exists(),'Inspect the previous P11 compatibility test root before reuse'
        ROOT.mkdir(parents=True)
        server=None
        try:
            with tempfile.TemporaryDirectory(prefix='bistro-p11-compat-') as tmp:
                tmp=Path(tmp);settings=tmp/'settings';settings.mkdir()
                env=dict(os.environ,PORT='7876',BISTRO_OPEN_BROWSER='0',BISTRO_SETTINGS_DIR=str(settings),
                         BISTRO_LOCAL_ROOT=str(ROOT),BISTRO_FAST_DIR=str(tmp/'fast'),HF_HUB_CACHE=str(ROOT/'hub'),
                         HF_DATASETS_CACHE=str(tmp/'datasets-cache'),BISTRO_WORK_DIR=str(ROOT/'work'),
                         BISTRO_P1_GPU_LOCK_HELD='1',BISTRO_PYTHON=sys.executable,
                         PYTHONPATH=os.pathsep.join([str(REPO/'local_mlx'),str(REPO)]),TOKENIZERS_PARALLELISM='false')
                data=ROOT/'data.jsonl'
                data.write_text(''.join(json.dumps({'prompt':f'Count {i}.','completion':f'The count is {i}.'})+'\n' for i in range(24)))
                log=tmp/'host.log'
                with log.open('w') as stream:
                    server=subprocess.Popen([str(REPO/'local_mlx/run.sh')],env=env,cwd=REPO,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
                def call(path,body=None):
                    req=urllib.request.Request('http://127.0.0.1:7876'+path,data=json.dumps(body).encode() if body is not None else None,headers={'Content-Type':'application/json'})
                    with urllib.request.urlopen(req,timeout=60) as r:return json.load(r)
                def wait(fn,seconds=120):
                    deadline=time.monotonic()+seconds
                    while time.monotonic()<deadline:
                        value=fn()
                        if value:return value
                        time.sleep(.15)
                    raise AssertionError('Timed out waiting for P11 compatibility proof')
                def ready():
                    try:return call('/api/health').get('ready')
                    except OSError:return False
                wait(ready)
                layout=json.loads(next(settings.glob('ui-layout-*.json')).read_text())
                callbacks={m['local']:m for m in layout['functions'] if str(m.get('local','')).startswith('training_')}
                from bistro_local.train import methods,spec
                s=dict(methods.defaults(),model='HuggingFaceTB/SmolLM2-135M',data=str(data),name='classic-torch',
                       method='sft',adapter='lora',framework='torch',device='mps',batch_size=1,grad_accum=1,
                       max_steps=2,max_length=64,lora_r=4,lora_alpha=8,eval='none',responses_only=False,
                       keep_optimizer=True,output_dir=str(ROOT/'adapters/classic-torch'))
                values=spec.torch_kwargs(s)
                saved={'train_device':'mps'}
                (settings/'settings.json').write_text(json.dumps(saved))
                meta=callbacks['training_torch']
                request={'fn':meta['id'],'session':'p11','values':[values[k] for k in meta['names']]}
                req=urllib.request.Request('http://127.0.0.1:7876/api/run',data=json.dumps(request).encode(),headers={'Content-Type':'application/json'})
                with urllib.request.urlopen(req,timeout=180) as response:
                    events=[json.loads(line) for line in response if line.strip()]
                assert not any('error' in e for e in events),events[-4:]
                jobs=call('/api/train/jobs')['jobs']
                job=next(j for j in jobs if j['name']=='classic-torch')
                assert job['framework']=='torch' and job['device']=='mps' and job['state']=='done',job
                assert job.get('registered_artifact'),job
                assert any('<svg' in str(e.get('data',[''])[0]) for e in events),events[-2:]
                assert not (settings/'execution-metrics.json').exists(),'Training started an execution worker'
                print('PASS classic Torch/MPS HTTP callback: child job, real chart, registered final path, no execution worker',flush=True)
                # The MLX classic callback shares its host marker but takes its own old dial values.
                meta=callbacks['training_mlx']
                args=['HuggingFaceTB/SmolLM2-135M','lora',str(data),'train',24,1,4,2,1e-5,2,1,64,'adamw',False,True]
                req=urllib.request.Request('http://127.0.0.1:7876/api/run',data=json.dumps({'fn':meta['id'],'session':'p11','values':args}).encode(),headers={'Content-Type':'application/json'})
                with urllib.request.urlopen(req,timeout=180) as response:
                    events=[json.loads(line) for line in response if line.strip()]
                assert not any('error' in e for e in events),events[-4:]
                jobs=call('/api/train/jobs')['jobs']
                mlxjob=next(j for j in jobs if j['framework']=='mlx')
                assert mlxjob['state']=='done' and mlxjob.get('registered_artifact'),mlxjob
                assert not (settings/'execution-metrics.json').exists()
                print('PASS classic MLX HTTP callback: child job, registered final path, no execution worker',flush=True)
                prepared=ROOT/'prepared';prepared.mkdir()
                for name in ('train','valid'):shutil.copyfile(data,prepared/(name+'.jsonl'))
                code='''from pathlib import Path
import sys
from bistro_local.mlx_train import run_lora
from bistro_local.train import jobs
lines=list(run_lora('HuggingFaceTB/SmolLM2-135M',Path(sys.argv[1]),Path(sys.argv[2]),num_layers=1,rank=4,scale=0.5,iters=2,batch_size=1,max_seq_length=64,mask_prompt=False,steps_per_report=1))
st=next(j for j in jobs.listing() if j['name']=='raw-lora')
assert st['state']=='done', (st,lines[-8:])
assert st.get('registered_artifact'),st
assert not any(m in sys.modules for m in ('torch','mlx.core','transformers'))
print('PASS run_lora: shared queue, prepared splits, exact scale, no framework in caller',flush=True)
'''
                raw=subprocess.run([sys.executable,'-B','-c',code,str(prepared),str(ROOT/'adapters/raw-lora')],env=env,cwd=REPO,capture_output=True,text=True,timeout=180)
                assert raw.returncode==0,raw.stdout+raw.stderr
                print(raw.stdout.strip(),flush=True)
                rawjob=next(j for j in call('/api/train/jobs')['jobs'] if j['name']=='raw-lora')
                config=json.loads((Path(rawjob['artifact'])/'adapter_config.json').read_text())
                assert config['lora_parameters']['scale']==0.5,config
                receipt={'classic_torch':job,'classic_mlx':mlxjob,'run_lora':rawjob,'raw_scale':config['lora_parameters']['scale'],
                         'execution_worker_started':False,'classic_stream_responses':len(events)}
                Path(__file__).with_name('p11_compat_results.json').write_text(json.dumps(receipt,indent=2))
                print('PASS P11 compatibility paths: 3 real runs, 6 updates; shared host/compatibility queue',flush=True)
        finally:
            if server is not None:
                # Only descendants of this exact owned test host may remain after an assertion.
                import psutil
                children=psutil.Process(server.pid).children(recursive=True) if server.poll() is None else []
                for child in children:
                    try:child.terminate()
                    except psutil.NoSuchProcess:pass
                _,alive=psutil.wait_procs(children,timeout=4)
                for child in alive:
                    try:child.kill()
                    except psutil.NoSuchProcess:pass
                server.terminate()
                try:server.wait(timeout=5)
                except subprocess.TimeoutExpired:server.kill();server.wait()
            shutil.rmtree(ROOT,onexc=lambda fn,p,exc:None if isinstance(exc,FileNotFoundError) else (_ for _ in ()).throw(exc))
            assert not ROOT.exists(), 'P11 test-root cleanup did not finish'
            print('PASS removed P11 compatibility test outputs',flush=True)

if __name__=='__main__':main()
