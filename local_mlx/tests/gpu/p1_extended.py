"""P1 quantized-base, timeline and real STOP proofs. All model work holds the shared lock."""
from pathlib import Path
import argparse
import hashlib
import json
import os
import shutil
import signal
import subprocess
import sys
import time

from p1_matrix import REPO, lock


def digest(folder):
    return {str(p.relative_to(folder)):hashlib.sha256(p.read_bytes()).hexdigest()
            for p in folder.rglob('*') if p.is_file() and not p.name.startswith('._')}


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--keep',action='store_true');parser.add_argument('--only',default='all')
    a=parser.parse_args(); root=Path('/Volumes/soonRICO/bistro_local/_test/p1-training')
    gpu_lock=lock();results=[]
    env=dict(os.environ,BISTRO_LOCAL_ROOT=str(root),BISTRO_SETTINGS_DIR=str(root/'settings'),HF_HUB_CACHE=str(root/'hub'),HF_DATASETS_CACHE=str(root/'datasets'),BISTRO_WORK_DIR=str(root/'work'),PYTHONPATH=os.pathsep.join([str(REPO/'local_mlx'),str(REPO)]),BISTRO_P1_GPU_LOCK_HELD='1',TOKENIZERS_PARALLELISM='false')
    os.environ.update(env)
    from bistro_local.train import spec as S, jobs as J
    import psutil
    def receipt(label, **kw):
        print('PASS',label,json.dumps(kw),flush=True)
        results.append({'proof':label,**kw})
        (REPO/'local_mlx/tests/gpu/p1_extended_results.json').write_text(json.dumps(results,indent=2))
    def run(name,fw='mlx',method='sft',**overrides):
        d=root/'extended'/name;shutil.rmtree(d,ignore_errors=True);d.mkdir(parents=True)
        out=root/'outputs'/name;shutil.rmtree(out,ignore_errors=True)
        spec={'name':name,'model':'HuggingFaceTB/SmolLM2-135M','method':method,'data':str(root/'data.jsonl'),'target':fw+(':gpu' if fw=='mlx' else ':mps'),'max_steps':6,'batch_size':1,'grad_accum':1,'max_length':64,'lora_r':4,'lora_alpha':8,'lora_dropout':0,'learning_rate':1e-4,'warmup':0,'eval':'holdout','eval_every':3,'val_batches':1,'save_every':3,'keep_optimizer':True,'responses_only':False,'precision':'float32','output_dir':str(out),**overrides}
        spec,err,_=S.check(spec,[{'id':spec['target'],'framework':fw,'device':'gpu' if fw=='mlx' else 'mps','kind':fw,'name':'P1 test'}]);assert not err,err
        (d/'spec.json').write_text(json.dumps(spec));print('RUN',name,flush=True)
        with (d/'stdout.log').open('w') as log:
            p=subprocess.run([sys.executable,'-B','-m','bistro_local.train','run',str(d)],env=env,cwd=REPO,stdout=log,stderr=subprocess.STDOUT,timeout=900)
        ev=[json.loads(l) for l in (d/'events.jsonl').read_text().splitlines()]
        if p.returncode or ev[-1]['kind']!='done':
            print((d/'stdout.log').read_text()[-10000:],flush=True)
            raise AssertionError((name,p.returncode,ev[-1]))
        return spec,ev
    try:
        root.mkdir(parents=True,exist_ok=True)
        if not (root/'data.jsonl').exists():
            rows=[{'prompt':f'What is {i} plus one?','completion':f'The answer is {i+1}.','chosen':f'The answer is {i+1}.','rejected':f'The answer is {i+7}.'} for i in range(24)]
            (root/'data.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
        if a.only in ('all','quant'):
            for bits in (4,8):
                source=root/f'mlx-q{bits}'
                if not source.exists():
                    subprocess.run([sys.executable,'-B','-c','from mlx_lm.convert import convert;import sys;convert("HuggingFaceTB/SmolLM2-135M",sys.argv[1],quantize=True,q_bits=int(sys.argv[2]),q_group_size=64,trust_remote_code=True)',str(source),str(bits)],env=env,cwd=REPO,check=True,stdout=subprocess.DEVNULL,timeout=600)
                before=digest(source)
                _,ev=run(f'as-loaded-q{bits}',model=str(source),adapter='qlora8' if bits==4 else 'qlora4',long_context=bits==8,chunk_size=8)
                assert digest(source)==before
                logs='\n'.join(e.get('text','') for e in ev)
                assert 'as loaded; no requantization' in logs and 'Quantizing model with' not in logs
                m=[e for e in ev if e['kind']=='metric' and 'loss' in e];assert len(m)==6
                receipt(f'MLX {bits}-bit as loaded despite opposite requested bits',steps=[e['step'] for e in m],unchanged_files=len(before),peak_bytes=max(e['memory']['peak_bytes'] for e in m))
            source=root/'torch-quanto4'
            if not source.exists():
                code='''import sys,torch
from transformers import AutoModelForCausalLM,AutoTokenizer
from optimum.quanto import quantize,freeze,qint4
from bistro.prequant import save_quantized_safetensors
from bistro_local.train.compat import install_quanto_unpack
install_quanto_unpack()
m=AutoModelForCausalLM.from_pretrained('HuggingFaceTB/SmolLM2-135M',trust_remote_code=True,dtype=torch.bfloat16)
quantize(m,weights=qint4,exclude=['*lm_head*','*embed_tokens*']);freeze(m)
m.config.save_pretrained(sys.argv[1]);AutoTokenizer.from_pretrained('HuggingFaceTB/SmolLM2-135M',trust_remote_code=True).save_pretrained(sys.argv[1])
save_quantized_safetensors(m,'quanto_int4',sys.argv[1],'HuggingFaceTB/SmolLM2-135M')
'''
                subprocess.run([sys.executable,'-B','-c',code,str(source)],env=env,cwd=REPO,check=True,stdout=subprocess.DEVNULL,timeout=600)
            before=digest(source)
            _,ev=run('torch-as-loaded',fw='torch',model=str(source),adapter='qlora8')
            assert digest(source)==before
            assert any('as loaded; no requantization' in e.get('text','') for e in ev)
            receipt('MPS Quanto INT4 as loaded',unchanged_files=len(before),steps=[e['step'] for e in ev if e['kind']=='metric' and 'loss' in e])
        if a.only in ('all','fork'):
            for fw in ('mlx','torch'):
                parent,ev=run(f'{fw}-timeline-parent',fw=fw)
                ck=next(e for e in ev if e['kind']=='checkpoint' and e['step']==3)
                path=Path(ck['path']);folder=path.parent if path.is_file() else path
                before=digest(folder)
                child,events=run(f'{fw}-timeline-fork',fw=fw,resume=str(path),fork_step=3,max_steps=6)
                assert digest(folder)==before
                assert max(e['step'] for e in events if e['kind']=='metric' and 'loss' in e)==6
                if fw=='mlx':assert any('Optimizer state restored' in e.get('text','') for e in events)
                receipt(f'{fw} fork restores optimizer and preserves parent',parent_files=len(before),steps=[e['step'] for e in events if e['kind']=='metric' and 'loss' in e])
                no_opt=root/f'{fw}-weights-only';shutil.rmtree(no_opt,ignore_errors=True);no_opt.mkdir()
                for p in folder.iterdir():
                    if p.is_file() and p.name not in ('optimizer.pt','scheduler.pt') and not p.name.endswith('optimizer.safetensors'):
                        shutil.copy2(p,no_opt/p.name)
                resume=no_opt/path.name if path.is_file() else no_opt
                _,events=run(f'{fw}-weights-fork',fw=fw,resume=str(resume),fork_step=3,max_steps=6)
                receipt(f'{fw} weights-only fork',steps=[e['step'] for e in events if e['kind']=='metric' and 'loss' in e])
        if a.only in ('all','checkpointing'):
            _,ev=run('mlx-gradient-checkpointing',method='dft',grad_checkpoint=True,long_context=True,chunk_size=8)
            metrics=[e for e in ev if e['kind']=='metric' and 'loss' in e]
            assert [e['step'] for e in metrics]==list(range(1,7))
            receipt('MLX gradient checkpointing through preflight and long-context validation',steps=[e['step'] for e in metrics])
        if a.only in ('all','stop'):
            for fw in ('mlx','torch'):
                s,_=run(f'{fw}-stop-spec',fw=fw,max_steps=1)
                s.update(name=f'{fw}-real-stop',max_steps=10000,output_dir=str(root/'outputs'/f'{fw}-real-stop'))
                st=J.start(s);pid=st['pid'];jid=st['id'];d=J.ROOT/jid
                deadline=time.monotonic()+90
                while time.monotonic()<deadline:
                    ev=J.get(jid)['events']
                    if any(e['kind']=='metric' and 'loss' in e for e in ev):break
                    if J._status(d)['state'] in ('error','done'):raise AssertionError(J.get(jid))
                    time.sleep(.05)
                else:raise AssertionError('No training metric before STOP deadline')
                children=psutil.Process(pid).children(recursive=True)
                t=time.monotonic();J.stop(jid)
                while time.monotonic()-t<5:
                    p=J._PROCS.get(jid)
                    alive=(p.poll() is None if p else psutil.pid_exists(pid)) or any(c.is_running() and c.status()!=psutil.STATUS_ZOMBIE for c in children)
                    if not alive:break
                    time.sleep(.02)
                assert not alive,(fw,'child survived STOP')
                receipt(f'{fw} STOP mid-training leaves no child',seconds=round(time.monotonic()-t,3),children=len(children),state=J._status(d)['state'])
        return 0
    finally:
        if not a.keep: shutil.rmtree(root,ignore_errors=True)
        gpu_lock.rmdir()
if __name__=='__main__':
    try:sys.exit(main())
    except Exception as e:
        print('FAIL',type(e).__name__,str(e),flush=True);raise
