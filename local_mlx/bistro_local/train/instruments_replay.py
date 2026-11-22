"""P9 real MLX/MPS instrument checks. Requires Metal; isolated and accelerator-locked.

All downloads/outputs live in _test/p9-real and are removed on success or failure.
The compact evidence receipt stays beside this script. No dependency install.
"""
from pathlib import Path
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time

REPO=next(p for p in Path(__file__).resolve().parents if (p/'bistro/__init__.py').exists())
ROOT=Path('/Volumes/soonRICO/bistro_local/_test/p9-real')
RESULT=Path('/tmp/p9-real-results.json')

def main():
    env=dict(os.environ,BISTRO_LOCAL_ROOT=str(ROOT),BISTRO_SETTINGS_DIR=str(ROOT/'settings'),
             HF_HUB_CACHE=str(ROOT/'hub'),HF_DATASETS_CACHE=str(ROOT/'datasets'),BISTRO_FAST_DIR=str(ROOT/'fast'),
             BISTRO_WORK_DIR=str(ROOT/'work'),PYTHONPATH=os.pathsep.join([str(REPO/'local_mlx'),str(REPO)]),
             BISTRO_P1_GPU_LOCK_HELD='1',TOKENIZERS_PARALLELISM='false',HF_DATASETS_DISABLE_PROGRESS_BARS='1')
    # Acquire before setting the bypass inherited by this test's children.
    from bistro_local.train.process import _gpu_lease
    with _gpu_lease():
        if ROOT.exists():
            raise RuntimeError('P9 test root already exists; inspect it before replaying.')
        ROOT.mkdir(parents=True)
        os.environ.update(env)
        from bistro_local.train import methods as M,spec as S
        from bistro_local import model_facts as MF,library
        from bistro_local.train.facts import budget
        rows=[{'prompt':f'Count {i}.','completion':f'The count is {i}.','chosen':f'The count is {i}.','rejected':f'It is {i+5}.'} for i in range(12)]
        rows.append({'prompt':'A very long row.','completion':'word '*100,'chosen':'word '*100,'rejected':'word '*90})
        rows.insert(0, rows.pop())
        source=ROOT/'data.jsonl';source.write_text(''.join(json.dumps(r)+'\n' for r in rows))
        results=[]
        try:
            for fw,method,policy,opt in [('mlx','sft','drop','sgd'),('torch','sft','drop','torch_sgd'),
                                          ('mlx','dpo','keep_end','adamw'),('torch','dpo','keep_end','adamw'),
                                          ('mlx','orpo','keep_start','adamw'),('torch','orpo','keep_start','adamw')]:
                name=f'{fw}-{method}-{policy}';d=ROOT/'jobs'/name;d.mkdir(parents=True)
                s={'name':name,'model':'HuggingFaceTB/SmolLM2-135M','data':str(source),'method':method,
                   'framework':fw,'device':'gpu' if fw=='mlx' else 'mps','target':fw+(':gpu' if fw=='mlx' else ':mps'),
                   'max_steps':6,'grad_accum':1,'batch_size':1,'max_length':64,'lora_r':4,'lora_alpha':8,'lora_dropout':0,
                   'target_modules':['self_attn.q_proj','self_attn.v_proj'],'layers':{'start':28,'end':30},
                   'learning_rate':1e-4,'optimizer':opt,'optimizer_params':{'momentum':.3} if 'sgd' in opt else {'eps':1e-7},
                   'warmup':0,'scheduler':'linear','precision':'float32','truncation':policy,'responses_only':False,
                   'eval':'none','save_every':0,'keep_optimizer':True,'shuffle':False,'output_dir':str(d/'out')}
                s,errors,_=S.check(s,[{'id':s['target'],'framework':fw,'device':s['device'],'kind':fw,'name':'P9 test'}])
                assert not errors,errors
                (d/'spec.json').write_text(json.dumps(s))
                (d/'instruments-request.json').write_text(json.dumps({'id':name,'op':'terrain','grid':5,'radius':.05,'seed':17}))
                print('RUN',name,flush=True)
                with (d/'log.txt').open('w') as log:
                    p=subprocess.run([sys.executable,'-B','-m','bistro_local.train','run',str(d)],env=env,cwd=REPO,
                                     stdout=log,stderr=subprocess.STDOUT,timeout=600)
                events=[json.loads(l) for l in (d/'events.jsonl').read_text().splitlines()]
                if p.returncode or events[-1]['kind']!='done':
                    print((d/'log.txt').read_text()[-15000:],flush=True)
                    raise AssertionError((name,p.returncode,events[-1]))
                pre=next(e for e in events if e['kind']=='preflight')
                measured=[e for e in events if e.get('instruments')]
                assert len(measured)==6, (name,len(measured))
                for e in measured:
                    assert e['instruments']['flow']['cells'],e
                    assert e['instruments']['optimizer']['update_norm']>0,e
                    assert e['instruments']['sample'].get('tokens'),e
                terrain=measured[0]['instruments']['terrain']
                assert terrain and terrain.get('forwards')==25,(name,terrain)
                print('PASS P9 instruments',name,'6 updates + 25 measured terrain points',flush=True)
                Path('/tmp/p9-real-'+name+'-events.json').write_text(json.dumps(events,indent=2))
                metrics=[e for e in events if e['kind']=='metric' and 'loss' in e]
                assert [e['step'] for e in metrics]==[1,2,3,4,5,6],metrics
                assert any(e['kind']=='length_policy' for e in events),events
                if policy=='drop':assert any(e.get('rows_lost',0)>0 for e in events if e['kind']=='length_policy')
                artifact=next(e['path'] for e in events if e['kind']=='artifact' and e.get('role')=='adapter')
                out=Path(artifact)
                adapter=out/'adapter_model.safetensors' if fw=='torch' else out/'adapters.safetensors'
                if not adapter.exists():adapter=next(out.rglob('*adapter*.safetensors'))
                from safetensors import safe_open
                with safe_open(str(adapter),framework='numpy') as f:keys=list(f.keys())
                assert keys and all(any('.'+str(i)+'.' in k for i in (28,29)) for k in keys),keys
                assert all('q_proj' in k or 'v_proj' in k for k in keys),keys
                cfg=json.loads((out/'adapter_config.json').read_text())
                base=cfg.get('base_model_name_or_path')
                if fw=='torch':assert base=='HuggingFaceTB/SmolLM2-135M',base
                assert not (ROOT/'.staging').exists() or not list((ROOT/'.staging').iterdir())
                f=MF.components(str(library.locate('HuggingFaceTB/SmolLM2-135M')))
                estimate=budget({**s,'max_length':pre['longest_tokens']},facts=f,host={'total':16<<30,'reserve':2<<30,'other':0})
                measured=max(pre['memory']['rss_bytes'],pre['memory']['peak_bytes']+(pre['memory'].get('cache_bytes') or 0))
                results.append({'run':name,'framework':fw,'spec':s,'preflight':pre,'estimate':estimate,
                                'observed_envelope_bytes':measured,'adapter_keys':keys,'steps':[e['step'] for e in metrics],
                                'rates':[e.get('learning_rate') for e in metrics],
                                'length_policy':[e for e in events if e['kind']=='length_policy'],
                                'topics':sum(e['kind']=='topic' and e.get('topic')=='load' for e in events)})
                print('PASS',name,'6 steps; explicit modules/layers; token policy; portable metadata',flush=True)
                RESULT.write_text(json.dumps({'model_facts':f,'results':results},indent=2))
            print('PASS P9 real battery: 6 runs, 36 steps, both backends',flush=True)
            return 0
        finally:
            shutil.rmtree(ROOT,ignore_errors=True)
            print('CLEANED P9 test downloads and outputs',flush=True)

if __name__=='__main__':
    try:sys.exit(main())
    except Exception as exc:print('FAIL',type(exc).__name__,str(exc),flush=True);raise
