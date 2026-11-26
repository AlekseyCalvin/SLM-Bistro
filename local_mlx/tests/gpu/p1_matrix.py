"""Real P1 run matrix. Acquires the shared lock; retains only JSON receipts.
Run with local_mlx/.venv/bin/python -B local_mlx/tests/gpu/p1_matrix.py.
"""
from pathlib import Path
import argparse
import json
import os
import shutil
import subprocess
import sys
import time

REPO = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(REPO/'local_mlx'), str(REPO)]

class _Lease:
    """The shared GPU lock: a plain file every model load (`engine.rpc._load_lock`) and job (`train/process.py`)
    flocks. `rmdir()` releases it, the name kept from the directory lease it replaces."""

    def __init__(self, fd):
        self.fd = fd

    def rmdir(self):
        self.fd.close()


def lock():
    import fcntl
    p = Path('/tmp/bistro-gpu.lock')
    while p.is_dir():   # an older script's directory lease
        if time.time() - p.stat().st_mtime > 2400:
            p.rmdir()
        else:
            print('Waiting for shared GPU lock', flush=True); time.sleep(20)
    fd = open(p, 'a', encoding='utf-8')
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print('Waiting for shared GPU lock', flush=True)
        fcntl.flock(fd, fcntl.LOCK_EX)
    return _Lease(fd)

def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--fw', choices=['mlx','torch','both'],default='both'); parser.add_argument('--method',default='all'); parser.add_argument('--keep',action='store_true')
    a=parser.parse_args()
    root=Path('/Volumes/soonRICO/bistro_local/_test/p1-training')
    gpu_lock=lock()
    try:
        root.mkdir(parents=True,exist_ok=True)
        env=dict(os.environ, BISTRO_LOCAL_ROOT=str(root), BISTRO_SETTINGS_DIR=str(root/'settings'), HF_HUB_CACHE=str(root/'hub'), HF_DATASETS_CACHE=str(root/'datasets'), BISTRO_WORK_DIR=str(root/'work'), PYTHONPATH=os.pathsep.join([str(REPO/'local_mlx'),str(REPO)]), BISTRO_P1_GPU_LOCK_HELD='1', TOKENIZERS_PARALLELISM='false')
        os.environ.update(env)
        from bistro_local.train.spec import check
        rows=[{'prompt':f'What is {i} plus one?','completion':f'The answer is {i+1}.','chosen':f'The answer is {i+1}.','rejected':f'The answer is {i+7}.'} for i in range(24)]
        data=root/'data.jsonl'; data.write_text(''.join(json.dumps(r)+'\n' for r in rows))
        results=[]
        frameworks=['mlx','torch'] if a.fw=='both' else [a.fw]
        for fw in frameworks:
            for method in (['sft','dft','dpo','dpo-free','orpo'] if a.method=='all' else [a.method]):
                name=fw+'-'+method; job=root/'jobs'/name
                shutil.rmtree(job,ignore_errors=True)
                shutil.rmtree(root/'outputs'/name,ignore_errors=True)
                job.mkdir(parents=True,exist_ok=True)
                spec={'name':name,'model':'HuggingFaceTB/SmolLM2-135M','data':str(data),'method':method.replace('-free',''),'ref_free':method.endswith('free'),'target':fw+(':gpu' if fw=='mlx' else ':mps'),'max_steps':6,'batch_size':1,'grad_accum':1,'max_length':64,'lora_r':4,'lora_alpha':8,'optimizer':'sgd' if method=='sft' else 'adamw','learning_rate':1e-4,'warmup':0,'eval':'holdout','eval_every':3,'val_batches':1,'save_every':3,'keep_optimizer':True,'responses_only':False,'precision':'float32','output_dir':str(root/'outputs'/name)}
                if fw=='torch' and method!='sft': spec['adapter']='qlora4'
                if fw=='mlx' and method=='dft': spec['long_context']=True;spec['chunk_size']=8
                spec,err,_=check(spec,[{'id':spec['target'],'framework':fw,'device':'gpu' if fw=='mlx' else 'mps','kind':fw,'name':'P1 test'}]); assert not err,err
                (job/'spec.json').write_text(json.dumps(spec))
                print('RUN',name,flush=True)
                with (job/'stdout.log').open('w') as out:
                    p=subprocess.run([sys.executable,'-B','-m','bistro_local.train','run',str(job)],env=env,cwd=REPO,stdout=out,stderr=subprocess.STDOUT,timeout=900)
                ev=[json.loads(l) for l in (job/'events.jsonl').read_text().splitlines()]
                metrics=[e for e in ev if e['kind']=='metric' and 'loss' in e]
                done=ev[-1]['kind']=='done' and p.returncode==0 and len(metrics)==6 and max([e.get('step',0) for e in metrics] or [0])==6
                done=done and any(e['kind']=='preflight' for e in ev)
                done=done and (all('memory' in e for e in metrics) if fw=='mlx' else len([e for e in ev if e['kind']=='memory'])==6)
                checkpoints=[e for e in ev if e['kind']=='checkpoint']
                if fw=='torch':
                    for checkpoint in checkpoints:
                        weights=[f for f in Path(checkpoint['path']).rglob('*.safetensors') if not f.name.startswith('._')]
                        done=done and len(weights)==1
                else:
                    weights=[f for f in (root/'outputs'/name).glob('*.safetensors') if not f.name.startswith('._')]
                    done=done and len(weights)==4
                logs='\n'.join(e.get('text','') for e in ev)
                if method=='sft' and fw=='torch':done=done and 'Optim=SGD' in logs
                if method=='dpo-free' and fw=='mlx':done=done and 'Loading pretrained reference model' not in logs
                receipt={'run':name,'ok':done,'rc':p.returncode,'metrics':metrics,'preflight':[e for e in ev if e['kind']=='preflight'], 'checkpoints':checkpoints,'end':ev[-1]}
                results.append(receipt)
                print(('PASS' if done else 'FAIL'), name, 'six steps',json.dumps(ev[-1]),flush=True)
                if not done:
                    print((job/'stdout.log').read_text()[-7000:],flush=True)
                (REPO/'local_mlx/tests/gpu/p1_results.json').write_text(json.dumps(results,indent=2))
                if not done: return 1
        return 0
    finally:
        if not a.keep: shutil.rmtree(root,ignore_errors=True)
        gpu_lock.rmdir()
if __name__=='__main__': sys.exit(main())
