"""Compare a tiny real MLX model with and without framework imports.

This is a diagnostic, not a change to model routing. Both runs use the same
temporary checkpoint and compare real logits and greedy tokens.
"""
from __future__ import annotations
import json,os,subprocess,sys,tempfile
from pathlib import Path


def fixture(path):
    import mlx.core as mx
    from mlx.utils import tree_flatten
    from mlx_lm.models.llama import Model,ModelArgs
    from tokenizers import Tokenizer,models,pre_tokenizers
    p=Path(path);cfg={'model_type':'llama','hidden_size':32,'num_hidden_layers':2,'intermediate_size':64,'num_attention_heads':4,'num_key_value_heads':4,'vocab_size':10,'rms_norm_eps':1e-5,'max_position_embeddings':256,'eos_token_id':2,'bos_token_id':1}
    mx.random.seed(123);model=Model(ModelArgs.from_dict(cfg));mx.eval(model.parameters());mx.save_safetensors(str(p/'model.safetensors'),dict(tree_flatten(model.parameters())));(p/'config.json').write_text(json.dumps(cfg))
    t=Tokenizer(models.WordLevel({'<pad>':0,'<bos>':1,'<eos>':2,'<unk>':3,'Hello':4,'world':5,'user':6,'assistant':7,':':8,'.':9},unk_token='<unk>'));t.pre_tokenizer=pre_tokenizers.Whitespace();t.save(str(p/'tokenizer.json'))
    (p/'tokenizer_config.json').write_text(json.dumps({'tokenizer_class':'PreTrainedTokenizerFast','unk_token':'<unk>','bos_token':'<bos>','eos_token':'<eos>','pad_token':'<pad>','model_max_length':256}))


def run(path,light,upgrade=False):
    if light:
        # Transformers 5 probes installed Torch and torchvision even when a
        # consumer needs only tokenizers. Confine this experiment to one process.
        from bistro_local import light_imports
        light_imports.activate()
    from bistro_local import mlx_engine,macmon
    import mlx.core as mx
    from mlx_lm.generate import generate_step
    b=mlx_engine.MLX.load(path)
    ids=mx.array([1,4,5]);logits=b.model(ids[None]);mx.eval(logits)
    tokens=[]
    for token,_ in generate_step(ids,b.model,max_tokens=4):tokens.append(int(token))
    result={'torch':'torch' in sys.modules,'footprint_mib':round(macmon.process_usage()['footprint_gb']*1024,1),'logits':logits[0,-1].tolist(),'tokens':tokens,'reasoning':b.reasoning.mechanism}
    if upgrade:
        light_imports.promote()
        from bistro_local import app_backend
        demo=app_backend.create_demo()
        assert mlx_engine.MLX.current is b
        again=b.model(ids[None]);mx.eval(again)
        assert max(abs(x-y) for x,y in zip(result['logits'],again[0,-1].tolist()))<1e-6
        from transformers import GPT2Config,GPT2LMHeadModel
        import torch
        tiny=GPT2LMHeadModel(GPT2Config(vocab_size=10,n_layer=1,n_head=2,n_embd=16,n_positions=32))
        assert tiny(torch.tensor([[1,4]])).logits.shape[-1]==10
        result['upgraded']=True
    mlx_engine.MLX.unload();print('RESULT '+json.dumps(result),flush=True)


def main():
    if len(sys.argv)>1:
        if sys.argv[1]=='fixture':fixture(sys.argv[2])
        else:run(sys.argv[2],sys.argv[1] in ('light','upgrade'),sys.argv[1]=='upgrade')
        return
    with tempfile.TemporaryDirectory(prefix='bistro-light-mlx-') as temp:
        p=Path(temp);model=p/'model';model.mkdir()
        env=dict(os.environ,BISTRO_SETTINGS_DIR=str(p/'settings'),BISTRO_LOCAL_ROOT=str(p/'library'),BISTRO_FAST_DIR=str(p/'fast'),BISTRO_LAZY_TORCHVISION='1',HF_HUB_OFFLINE='1',HF_DATASETS_OFFLINE='1')
        subprocess.run([sys.executable,__file__,'fixture',str(model)],env=env,check=True)
        results={}
        for mode in ('normal','light','upgrade'):
            process=subprocess.run([sys.executable,__file__,mode,str(model)],env=env,text=True,capture_output=True)
            if process.returncode:raise RuntimeError(process.stdout+'\n'+process.stderr)
            out=process.stdout
            results[mode]=json.loads(next(line[7:] for line in out.splitlines() if line.startswith('RESULT ')))
        a,b=results['normal'],results['light']
        assert not b['torch'],results
        assert a['tokens']==b['tokens'] and a['reasoning']==b['reasoning'],results
        assert max(abs(x-y) for x,y in zip(a['logits'],b['logits']))<1e-6,results
        assert results['upgrade']['upgraded'],results
        print(json.dumps({'normal_mib':a['footprint_mib'],'light_mib':b['footprint_mib'],'tokens':b['tokens']}))


if __name__=='__main__':main()
