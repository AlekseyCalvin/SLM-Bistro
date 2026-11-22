"""Shared-trainer regression: Space defaults still overwrite final weights/state after resume."""
from pathlib import Path
import hashlib
import json
import os
import shutil
import sys
from p1_matrix import REPO, lock

lease=lock()
root=Path('/Volumes/soonRICO/bistro_local/_test/p1-shared-training')
try:
    os.environ.update(BISTRO_LOCAL_ROOT=str(root),BISTRO_SETTINGS_DIR=str(root/'settings'),BISTRO_WORK_DIR=str(root/'work'),HF_HUB_CACHE=str(root/'hub'),HF_DATASETS_CACHE=str(root/'datasets'),TOKENIZERS_PARALLELISM='false')
    sys.path[:0]=[str(REPO/'local_mlx'),str(REPO)]
    root.mkdir(parents=True,exist_ok=True)
    import torch
    from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast
    from tokenizers import Tokenizer, models, pre_tokenizers
    from bistro import trainer as T
    from bistro_local.train import methods, spec as S
    assert T.TRAIN_DEVICE=='cpu' and not T.RUN_HOOKS and not T.METHOD_HOOKS
    source=root/'model';source.mkdir()
    tokenizer=Tokenizer(models.WordLevel({'[UNK]':0,'[EOS]':1,'[PAD]':2,'the':3,'small':4,'model':5,'learns':6,'a':7,'pattern':8},unk_token='[UNK]'))
    tokenizer.pre_tokenizer=pre_tokenizers.Whitespace()
    tok=PreTrainedTokenizerFast(tokenizer_object=tokenizer,unk_token='[UNK]',eos_token='[EOS]',pad_token='[PAD]')
    tok.save_pretrained(source)
    model=LlamaForCausalLM(LlamaConfig(vocab_size=9,hidden_size=16,intermediate_size=32,num_hidden_layers=1,num_attention_heads=2,num_key_value_heads=2,max_position_embeddings=64,bos_token_id=1,eos_token_id=1,pad_token_id=2))
    model.save_pretrained(source);del model
    data=root/'rows.jsonl';data.write_text(''.join(json.dumps({'text':'the small model learns a pattern [EOS]'})+'\n' for _ in range(8)))
    s={**methods.defaults(),'name':'shared-defaults','model':str(source),'data':str(data),'method':'sft','framework':'torch','device':'cpu','max_steps':1,'batch_size':1,'grad_accum':1,'max_length':32,'lora_r':2,'lora_alpha':4,'lora_dropout':0,'learning_rate':.01,'optimizer':'adamw','warmup':0,'scheduler':'constant','eval':'none','save_every':1,'keep_optimizer':True,'responses_only':False,'precision':'float32','chat_template':'raw'}
    kw=S.torch_kwargs(s);kw['method_params']={};kw.pop('output_dir')
    list(T.run_cpu_training(**kw))
    out=Path(T.LAST_TRAINED_ADAPTER_PATH)
    first=hashlib.sha256((out/'adapter_model.safetensors').read_bytes()).hexdigest()
    state1=hashlib.sha256((out/'optimizer.pt').read_bytes()).hexdigest()
    kw.update(max_steps=2,resume_from_checkpoint=str(out/'checkpoint-1'))
    list(T.run_cpu_training(**kw))
    second=hashlib.sha256((out/'adapter_model.safetensors').read_bytes()).hexdigest()
    assert first!=second, 'resumed final adapter stayed stale'
    assert state1!=hashlib.sha256((out/'optimizer.pt').read_bytes()).hexdigest(), 'resumed optimizer stayed stale'
    assert (out/'checkpoint-2/trainer_state.json').exists()
    assert (out/'optimizer.pt').exists() and (out/'scheduler.pt').exists()
    assert T.RUN_HOOKS=={} and T.METHOD_HOOKS=={}
    result={'cpu_shared_defaults':True,'root_adapter_updated_after_resume':True,'checkpoint_step':2,'hooks_empty':True}
    Path(__file__).with_name('p1_shared_results.json').write_text(json.dumps(result,indent=2))
    print('PASS shared CPU trainer defaults: final adapter updated after resume; hooks empty',flush=True)
finally:
    shutil.rmtree(root,ignore_errors=True)
    lease.rmdir()
