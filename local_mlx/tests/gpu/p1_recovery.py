"""Inject one reserve breach at a real step boundary; prove checkpoint + batch adaptation."""
from pathlib import Path
import argparse
import json
import os
import shutil
import subprocess
import sys

from p1_matrix import REPO, lock

def main():
    p=argparse.ArgumentParser();p.add_argument('--child',choices=['mlx','torch']);a=p.parse_args()
    root=Path('/Volumes/soonRICO/bistro_local/_test/p1-training')
    if a.child:
        import bistro_local.train.memory as M
        from bistro_local.headroom import TrainingPressure
        check0=M.TrainingGovernor.check
        counts={'n':0,'fired':False}
        def check(self,clear=True):
            value=check0(self,clear)
            if not M.PROBING:
                counts['n']+=1
                if counts['n']==3 and not counts['fired']:
                    counts['fired']=True
                    raise TrainingPressure('Injected reserve breach for P1 recovery proof')
            return value
        M.TrainingGovernor.check=check
        if a.child=='mlx':
            from bistro_local.train.mlx_entry import install
            install()
            import mlx_lm_lora.train as trainer
            trainer.main({'config':str(root/'recovery-mlx/config.yaml')})
            return 0
        from bistro_local.train.runner import main as run
        return run(str(root/'recovery-torch'))
    lease=lock()
    env=dict(os.environ,BISTRO_LOCAL_ROOT=str(root),BISTRO_SETTINGS_DIR=str(root/'settings'),HF_HUB_CACHE=str(root/'hub'),HF_DATASETS_CACHE=str(root/'datasets'),BISTRO_WORK_DIR=str(root/'work'),PYTHONPATH=os.pathsep.join([str(REPO/'local_mlx'),str(REPO)]),BISTRO_P1_GPU_LOCK_HELD='1',TOKENIZERS_PARALLELISM='false')
    os.environ.update(env)
    from bistro_local.train import spec as S, methods
    import yaml
    try:
        root.mkdir(parents=True, exist_ok=True)
        if not (root/'data.jsonl').exists():
            (root/'data.jsonl').write_text(''.join(json.dumps({'prompt':f'Count {i}.','completion':f'The count is {i}.'})+'\n' for i in range(24)))
        results=[]
        for fw in ('mlx','torch'):
            d=root/f'recovery-{fw}';shutil.rmtree(d,ignore_errors=True);d.mkdir()
            s={**methods.defaults(),'name':f'recovery-{fw}','model':'HuggingFaceTB/SmolLM2-135M','data':str(root/'data.jsonl'),'method':'sft','framework':fw,'device':'gpu' if fw=='mlx' else 'mps','max_steps':6,'batch_size':2,'grad_accum':1,'max_length':64,'lora_r':4,'lora_alpha':8,'lora_dropout':0,'eval':'holdout','val_batches':1,'eval_every':3,'save_every':3,'keep_optimizer':True,'responses_only':False,'precision':'float32','output_dir':str(d/'output')}
            (d/'spec.json').write_text(json.dumps(s))
            if fw=='mlx':
                (d/'data').mkdir()
                text_rows=[{'text':r.get('prompt','')+' '+r.get('completion','')} for r in map(json.loads,(root/'data.jsonl').read_text().splitlines())]
                for split in ('train','valid'):
                    (d/'data'/f'{split}.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in text_rows))
                cfg,cli=S.mlx_config(s,str(d/'data'),str(d/'output'),30,22)
                (d/'config.yaml').write_text(yaml.safe_dump(cfg))
            evfile=d/'stdout.log'
            with evfile.open('w') as log:
                result=subprocess.run([sys.executable,'-B',__file__,'--child',fw],env=dict(env,BISTRO_MLX_SAVE_OPT='1'),cwd=REPO,stdout=log,stderr=subprocess.STDOUT,timeout=600)
            logs=evfile.read_text();ev=[]
            if fw=='mlx':
                for line in logs.replace('\r','\n').splitlines():
                    if 'BISTRO_EVENT ' in line:ev.append(json.JSONDecoder().raw_decode(line.split('BISTRO_EVENT ',1)[1])[0])
            else:
                ev=[json.loads(l) for l in (d/'events.jsonl').read_text().splitlines()]
            recovery=[e for e in ev if e['kind']=='recovery' and e.get('phase')!='preflight']
            metrics=[e for e in ev if e['kind']=='metric' and 'loss' in e]
            if result.returncode or not recovery or recovery[-1]['batch_size']!=1 or recovery[-1]['grad_accum']!=2 or max([e.get('step',0) for e in metrics] or [0])!=6:
                print(logs[-12000:],flush=True)
                raise AssertionError((fw,result.returncode,recovery,metrics))
            checkpoints=[e for e in ev if e['kind']=='checkpoint' and e.get('reason')=='memory']
            assert checkpoints and all(Path(e['path']).exists() for e in checkpoints)
            r={'framework':fw,'recovery':recovery,'checkpoint':checkpoints,'steps':[e['step'] for e in metrics]};results.append(r)
            print('PASS',fw,'injected reserve breach checkpoints then batch 2 -> 1 / accumulation 1 -> 2; ends at step 6',flush=True)
        (REPO/'local_mlx/tests/gpu/p1_recovery_results.json').write_text(json.dumps(results,indent=2))
        return 0
    finally:lease.rmdir()
if __name__=='__main__':
    try:sys.exit(main())
    except Exception as e:print('FAIL',type(e).__name__,str(e),flush=True);raise
