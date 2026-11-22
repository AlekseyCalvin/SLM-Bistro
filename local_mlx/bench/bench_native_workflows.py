"""Replay native select/load/submit/stop/unload without downloading weights.

Build desktop/native/build.sh first. The temporary model, library and settings are
removed after the run; only the explicitly selected JSON receipt remains.
"""
from __future__ import annotations
import argparse,json,os,subprocess,tempfile
from pathlib import Path


def main():
 p=argparse.ArgumentParser();p.add_argument('output',type=Path);args=p.parse_args()
 repo=Path(__file__).resolve().parents[2]
 app=repo/'local_mlx/desktop/native/build/SLM Bistro Native.app'
 schema=json.loads((app/'Contents/Resources/interface.json').read_text())
 components={c['id']:c for c in schema['components']}
 def field(label):
  return next(c['id'] for c in components.values() if c['props'].get('label')==label)
 def function(name):return next(f['id'] for f in schema['functions'] if f.get('name')==name)
 select=next(f['id'] for f in schema['functions'] if f.get('local')=='select')
 stop=next(d['id'] for d in schema['dependencies'] if any(components.get(t[0],{}).get('props',{}).get('value')=='Stop' for t in d['targets'] or []))
 with tempfile.TemporaryDirectory(prefix='bistro-native-e2e-') as tmp:
  root=Path(tmp);model=root/'model';model.mkdir()
  import torch
  from transformers import GPT2Config,GPT2LMHeadModel,PreTrainedTokenizerFast
  from tokenizers import Tokenizer
  from tokenizers.models import WordLevel
  from tokenizers.pre_tokenizers import Whitespace
  vocabulary={'<pad>':0,'<unk>':1,'<eos>':2,'Hello':3,'world':4,'test':5,'user':6,'assistant':7,':':8,'the':9}
  tokenizer=Tokenizer(WordLevel(vocabulary,unk_token='<unk>'));tokenizer.pre_tokenizer=Whitespace()
  tok=PreTrainedTokenizerFast(tokenizer_object=tokenizer,pad_token='<pad>',unk_token='<unk>',eos_token='<eos>')
  tok.chat_template="{% for m in messages %}{{ m['role'] + ': ' + m['content'] + ' ' }}{% endfor %}{% if add_generation_prompt %}assistant: {% endif %}"
  tok.save_pretrained(model);torch.manual_seed(42)
  m=GPT2LMHeadModel(GPT2Config(vocab_size=10,n_layer=6,n_head=4,n_embd=256,n_positions=1024,bos_token_id=2,eos_token_id=2,pad_token_id=0));m.save_pretrained(model,safe_serialization=True)
  del m
  def values(mapping):return {str(field(k)):v for k,v in mapping.items()}
  steps=[
   {'values':values({'Menu':str(model)}),'action':select,'wait':.2},
   {'values':values({'Custom Repo · Local Path':str(model),'Weights Dtype':'float32','Execution Backend':'torch · CPU','Attention Kernel':'eager','Trust Remote Code':False,'Auto-Prune Disk Cache':False}),'action':function('on_load_model'),'wait':.3},
   {'values':values({'Your message':'Hello world','System Prompt':'','History Turns':2,'Max New Tokens':512,'Min New Tokens':512,'Max Input Context Tokens':1024,'Sample (do_sample)':False,'Stop Strings':''}),'action':function('on_user_submit'),'wait':.3},
   {'action':stop,'wait':1,'inspect':[field('Conversation')]},
   {'action':function('on_unload'),'wait':4}]
  target=args.output.resolve();target.parent.mkdir(parents=True,exist_ok=True)
  plan=root/'plan.json';plan.write_text(json.dumps({'steps':steps,'report':str(target),'quit':True}))
  settings=root/'settings'
  env=dict(os.environ,BISTRO_NATIVE_TEST_PLAN=str(plan),BISTRO_SETTINGS_DIR=str(settings),BISTRO_NATIVE_LOG=str(root/'native.log'))
  config=root/'launcher.json';config.write_text(json.dumps({'python':str(repo/'local_mlx/.venv/bin/python'),'source':str(repo),'env':{'BISTRO_SETTINGS_DIR':str(settings),'BISTRO_LOCAL_ROOT':str(root/'library'),'BISTRO_FAST_DIR':str(root/'fast'),'HF_HUB_OFFLINE':'1','HF_DATASETS_OFFLINE':'1'}}));env['BISTRO_LAUNCHER_CONFIG']=str(config)
  with (root/'stdout').open('w') as out,(root/'stderr').open('w') as err:
   proc=subprocess.Popen([str(app/'Contents/MacOS/BistroNative')],env=env,stdout=out,stderr=err)
   try:code=proc.wait(timeout=100)
   except subprocess.TimeoutExpired:
    proc.terminate();proc.wait(timeout=8);raise
  if code:raise RuntimeError((root/'stderr').read_text())
  receipt=json.loads(target.read_text())
  assert not receipt['python_running'] and not receipt['pending'],receipt
  # The submit can still be streaming when the next step presses Stop. An
  # ellipsis is an in-flight status, not a failed action; unload must settle.
  assert all(not s['status'] or s['status'].endswith('…') for s in receipt['samples']),receipt
  assert not receipt['samples'][-1]['status'],receipt
  history=receipt['samples'][3]['values'][str(field('Conversation'))]
  assert [r['role'] for r in history]==['user','assistant'] and history[-1]['content'],history
  print('Passed native selection, CPU load, streamed conversation, Stop dispatch and unload; worker released.')
if __name__=='__main__':main()
