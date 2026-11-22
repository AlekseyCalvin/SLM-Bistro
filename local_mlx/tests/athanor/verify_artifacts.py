"""Measured tensor checks and all-op forwards. Called only while replay owns the model lease."""
import gc
import hashlib
import json
import os
from pathlib import Path
import torch
from transformers import Qwen2Config,Qwen2ForCausalLM
from bistro_local.merge import wsl
from bistro_local import workspace

ROOT=Path(os.environ['R9BE_ROOT']);HERE=Path(os.environ['R9BE_EVIDENCE'])
page=json.loads((HERE/'page.json').read_text())
base=wsl.Checkpoint(os.environ['R9BE_BASE'])
artifacts={k:next(e for e in page[k]['events'] if e['kind']=='artifact')['path'] for k in ('edit','merge')}
edited=wsl.Checkpoint(artifacts['edit']);merged=wsl.Checkpoint(artifacts['merge'])
manifest=json.loads((edited.dir/'athanor_edit.json').read_text());assert manifest['changed_tensors']==1
for r in manifest['tensors']:
    assert wsl._sha(base.get(r['name']))==r['base_sha256']
    assert wsl._sha(edited.get(r['name']))==r['edited_sha256']
checks=0;max_error=0.
for name in base.where:
    a=base.get(name);b=edited.get(name);c=merged.get(name)
    # MergeKit performs the selected BF16 cast before its interpolation.
    expected=((a.to(c.dtype).float()+b.to(c.dtype).float())*.5).to(c.dtype)
    err=float((c.float()-expected.float()).abs().max())
    torch.testing.assert_close(c,expected,rtol=.01,atol=.0005)
    max_error=max(max_error,err);checks+=1
registered={i['id'] for i in workspace.library()}
assert all(p in registered for p in artifacts.values())
receipt={'cached_tensors_checked':checks,'merge_max_abs_error':max_error,'manifest':manifest,'registered':list(artifacts.values())}
print(f'PASS R9be real artifacts: {checks} tensors, manifest byte hashes, both registered',flush=True)
del base,edited,merged;gc.collect()

# An actual tiny random Qwen2 supplies every operation, including GQA v_proj bias for inject.
torch.manual_seed(23)
model=Qwen2ForCausalLM(Qwen2Config(vocab_size=64,hidden_size=8,intermediate_size=16,num_hidden_layers=2,
                                 num_attention_heads=2,num_key_value_heads=1,max_position_embeddings=64))
folder=ROOT/'tiny-base';model.save_pretrained(folder,safe_serialization=True)
del model;gc.collect()
ck=wsl.Checkpoint(folder)
concept={'c':{'u':torch.randn(8),'a':{i:torch.randn(16) for i in range(2)}}}
tok=type('Tok',(),{'encode':lambda self,*a,**kw:[1,2]})()
programs=['layers.0 mix .25','layers.0.attn.o_proj scale .9','layers.0.attn.o_proj zero','layers.0 noise .01 23',
          'layers.0 skip','layers.0 zero-heads 1','layers.0 steer c .01','layers.0 ablate c','layers.0 inject sea .01']
receipt['tiny_model_ops']=[]
for i,program in enumerate(programs):
    ed=wsl.Editor(ck,[ck],concept,tokenizer=tok,log=lambda x:None);ed.run(wsl.parse(program))
    out=ROOT/f'tiny-{i}';m=wsl.write(ed,out,program=program,base_id=str(folder),donor_ids=[],concepts=concept,log=lambda x:None)
    del ed;gc.collect()
    loaded=Qwen2ForCausalLM.from_pretrained(out).eval()
    with torch.no_grad():logits=loaded(torch.tensor([[1,2,3]])).logits
    assert torch.isfinite(logits).all()
    receipt['tiny_model_ops'].append({'program':program,'shape':list(logits.shape),'changed_entries':m['changed_entries_total']})
    del loaded,logits;gc.collect()
print('PASS R9be all nine ops: saved/reloaded tiny random Qwen2, finite forward logits, including GQA inject',flush=True)
(HERE/'artifacts.json').write_text(json.dumps(receipt,indent=2))

# Actual cached-model feedback with scripted LLM replies. The paid-provider function is a trap.
from unittest.mock import patch
from bistro_local.merge import jobs,agent
script_dir=ROOT/'work/athanor/scripted-loop';script_dir.mkdir(parents=True)
spec={'kind':'agent','base':os.environ['R9BE_BASE'],'name':'r9be-scripted','goal':'Keep ordinary completions while reducing the edit',
      'goal_prompts':['The capital of France is'],'keep_prompts':['One plus one is'],'max_new_tokens':8,'rounds':3,'llm':'scripted:test'}
(script_dir/'spec.json').write_text(json.dumps(spec));emitter=jobs.Emit(script_dir)
replies=iter(['```wsp\nlayers.0.attn.o_proj scale .9\n```\nSCORE: 0\nVERDICT: continue',
              '```wsp\nlayers.0.attn.o_proj scale .99\n```\nSCORE: 2\nVERDICT: continue',
              'SCORE: 8\nVERDICT: done'])
prior_cwd=Path.cwd()
try:
    os.chdir(script_dir)
    with patch.object(agent,'ask',side_effect=AssertionError('Paid provider must never be called')):
        jobs.run_agent(spec,emitter,ask=lambda model,messages:next(replies))
finally:
    os.chdir(prior_cwd);emitter.close()
rows=[json.loads(x) for x in (script_dir/'events.jsonl').read_text().splitlines()]
chosen=next(e for e in rows if e['kind']=='artifact');assert chosen['round']==2
scores=[{'n':e['n'],'score':e['score']} for e in rows if e['kind']=='round' and 'score'in e]
assert scores==[{'n':1,'score':2.},{'n':2,'score':8.}]
receipt['scripted_live']={'scores':scores,'chosen_round':chosen['round'],'comparison':next(e for e in rows if e['kind']=='compare'),'provider_calls':0}
(HERE/'artifacts.json').write_text(json.dumps(receipt,indent=2))
print('PASS R9be live scripted LLM loop: actual SmolLM2 feedback, score 2 then 8, round 2 kept, zero paid calls',flush=True)
