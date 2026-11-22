"""P9 numerical/real-dispatch checks; CPU, MPS or MLX. Uses the shared GPU lease."""
from pathlib import Path
import json, os, sys, tempfile, types, shutil
import numpy as np
REPO=next(p for p in Path(__file__).resolve().parents if (p/'bistro/__init__.py').exists())
sys.path[:0]=[str(REPO/'local_mlx'),str(REPO)]
TEST_ROOT=Path('/Volumes/soonRICO/bistro_local/_test/p9-check')
from bistro_local.train.instruments import Readings, directions, norms, ratios

def request_api():
    from bistro_local.train import api, jobs
    root0=jobs.ROOT
    assert not any(k in sys.modules for k in ('torch','mlx.core','transformers'))
    with tempfile.TemporaryDirectory(prefix='p9-api-') as tmp:
        jobs.ROOT=Path(tmp);d=jobs.ROOT/'test';d.mkdir()
        (d/'spec.json').write_text(json.dumps({'method':'sft','model':'x','framework':'mlx','device':'gpu','target':'mlx:gpu'}))
        (d/'status.json').write_text(json.dumps({'state':'running'}))
        got=api.instruments({}, {'id':'test','op':'configure','sample_every':3,'token_cap':32})
        assert got['op']=='configure'
        r=Readings({},d);r.requests();assert r.every==3 and r.cap==32
        got=api.instruments({}, {'id':'test','op':'terrain','grid':5,'radius':.05})
        assert got['forwards']==25
        try:api.instruments({}, {'id':'test'})
        except ValueError as e:assert 'already waiting' in str(e)
        else:raise AssertionError('overwrote pending request')
        r.requests();assert r.pending['id']==got['queued']
        for body in ({'id':'../outside'}, {'id':'test','grid':999},{'id':'test','radius':float('nan')},{'id':'test','op':'configure','token_cap':10000}):
            try:api.instruments({},body)
            except ValueError:pass
            else:raise AssertionError(body)
        (d/'status.json').write_text(json.dumps({'state':'done'}))
        try:api.instruments({}, {'id':'test'})
        except ValueError:pass
        else:raise AssertionError('finished job accepted')
        assert not any(k in sys.modules for k in ('torch','mlx.core','transformers'))
    jobs.ROOT=root0
    print('PASS P9 request API: framework-free, scope/state/bounds validation, pending guard and child consumption')

def common():
    a=np.array([[3.,4.],[0.,0.]],dtype=np.float32)
    d=directions([a],17)
    assert np.allclose(np.linalg.norm(d[0][0],axis=1),[5,0])
    r=ratios(100,4,16,-8)
    assert r['update_to_weight']==.2 and r['effective_lr']==.5 and r['descent_alignment']==1
    assert ratios(0,0,0,0)['effective_lr'] is None
    state=[a.copy()]; old=a.copy(); obs=Readings({})
    obs.pending={'id':'test','grid':5,'radius':.1,'seed':17}
    def put(v):state[:]=v
    obs.measure_terrain(state,put,lambda:float((state[0]**2).sum()),lambda:put([old]),step=1,batch_key='fixed')
    assert len(obs.terrain['loss'])==5 and np.array_equal(state[0],old)
    assert obs.terrain['forwards']==25
    obs.pending={'id':'error','grid':5,'radius':.1,'seed':17}
    def bad():raise RuntimeError('injected evaluation failure')
    obs.measure_terrain(state,put,bad,lambda:put([old]),step=2,batch_key='fixed')
    assert 'injected' in obs.terrain['error'] and np.array_equal(state[0],old)
    assert norms([('model.layers.3.q.lora_A.weight',9),('model.layers.3.q.lora_B.weight',16)])[0]['norm']==5
    class ByteTok:
        def decode(self,ids,**kw):return bytes(ids).decode('utf-8',errors='replace')
    from bistro_local.train.instruments import row_record
    utf=list('Привет'.encode())
    row=row_record(utf,[1.]*len(utf),[True]*len(utf),ByteTok(),step=1,cap=128)
    assert ''.join(t['text'] for t in row['tokens'])=='Привет'
    with tempfile.TemporaryDirectory(prefix='p9-requests-') as tmp:
        r=Readings({},tmp);p=Path(tmp)/'instruments-request.json'
        p.write_text(json.dumps({'op':'configure','sample_every':2,'token_cap':32}))
        r.requests();assert r.every==2 and r.cap==32 and not p.exists()
        r.last_sample=1;assert not r.due(2) and r.due(3)
    print('PASS common byte-fallback text, consumed requests and sampling cadence',flush=True)
    print('PASS common: analytic ratios, filter norms, zero rows, terrain restoration and failure restoration',flush=True)

def torch_test(device='cpu'):
    import torch
    from transformers import LlamaConfig,LlamaForCausalLM,Trainer,TrainingArguments
    from bistro_local.train.instruments_torch import install
    class Tok:
        def decode(self,ids):return ''.join(chr(65+i%26) for i in ids)
    with tempfile.TemporaryDirectory(prefix='torch-',dir=TEST_ROOT) as tmp:
        cfg=LlamaConfig(hidden_size=32,intermediate_size=64,num_hidden_layers=2,num_attention_heads=4,num_key_value_heads=2,vocab_size=32,max_position_embeddings=128)
        torch.manual_seed(19);model=LlamaForCausalLM(cfg)
        rows=[{'input_ids':list(range(1,13)), 'labels':[-100]*3+list(range(4,13)), 'attention_mask':[1]*12}]*6
        args=TrainingArguments(output_dir=tmp,max_steps=6,per_device_train_batch_size=1,gradient_accumulation_steps=2,
             logging_steps=1,save_strategy='no',report_to='none',disable_tqdm=True,learning_rate=.001,use_cpu=device=='cpu',dataloader_pin_memory=False)
        trainer=Trainer(model=model,args=args,train_dataset=rows)
        trainer.create_optimizer_and_scheduler(6)
        out=[]
        obs=install(trainer,Tok(),lambda kind,**kw:out.append({'kind':kind,**kw}),{},tmp)
        obs.pending={'id':'torch-test','grid':5,'radius':.1,'seed':17}
        callback=trainer.callback_handler.callbacks[-1]
        original_report=callback.on_optimizer_step
        def audited(*a,**kw):
            import copy
            weights={n:p.detach().clone() for n,p in model.named_parameters()}
            rng=torch.get_rng_state().clone()
            mps_rng=torch.mps.get_rng_state() if device=='mps' else None
            optimizer=copy.deepcopy(trainer.optimizer.state_dict())
            original_report(*a,**kw)
            assert all(torch.equal(p,weights[n]) for n,p in model.named_parameters()), 'observer changed weights'
            assert torch.equal(rng,torch.get_rng_state()), 'observer changed CPU RNG'
            if mps_rng is not None:assert torch.equal(mps_rng,torch.mps.get_rng_state()), 'observer changed MPS RNG'
            def equal(x,y):
                if torch.is_tensor(x):return torch.equal(x,y)
                if isinstance(x,dict):return x.keys()==y.keys() and all(equal(x[k],y[k]) for k in x)
                if isinstance(x,(list,tuple)):return len(x)==len(y) and all(equal(a,b) for a,b in zip(x,y))
                return x==y
            assert equal(optimizer,trainer.optimizer.state_dict()), 'observer changed optimizer state'
        callback.on_optimizer_step=audited
        trainer.train()
        print('PASS torch observer restoration: every report preserves all weights, optimizer state and CPU/device RNG',flush=True)
        records=[e['instruments'] for e in out]
        assert len(records)==6,records
        assert all(r['optimizer']['update_norm']>0 for r in records)
        assert all(r['flow']['cells'] for r in records)
        assert records[0]['sample']['tokens'][0]['loss'] is None
        assert records[0]['sample']['tokens'][3]['loss'] is not None
        assert records[0]['terrain']['forwards']==25,records[0]['terrain']
        assert records[0]['terrain']['loss'][2][2]>0
        print('PASS torch '+device+': actual Trainer 6 updates, accumulation, gradients, masked row, 25-point requested terrain',flush=True)
        return out

def mlx_test():
    import mlx.core as mx, mlx.nn as nn, mlx.optimizers as optim
    from mlx_lm.models.llama import Model,ModelArgs
    from mlx.utils import tree_flatten,tree_map
    from bistro_local.train import mlx_entry
    from bistro_local.train.instruments_mlx import MLXReadings
    class Tok:
        def decode(self,ids):return ''.join(chr(65+i%26) for i in ids)
    # Direct compiled reductions give independent numeric before/after proof.
    model=nn.Linear(3,2,bias=False);opt=optim.SGD(learning_rate=.05,momentum=.2)
    mx.eval(model.parameters());probe=MLXReadings({},None,model,Tok())
    state=[model.state,opt.state,probe.state]
    from functools import partial
    @partial(mx.compile,inputs=state,outputs=state)
    def step():
        grads=tree_map(lambda a:mx.ones_like(a)*.2,model.trainable_parameters())
        probe.apply(opt,model,grads)
    for i in range(3):
        before=np.array(model.weight);step();mx.eval(state);after=np.array(model.weight)
        vals=probe.state['totals'].tolist();delta=after-before
        assert np.allclose(vals[0],(before**2).sum(),rtol=1e-5)
        assert np.allclose(vals[1],(delta**2).sum(),rtol=1e-5)
        assert np.allclose(vals[3],(delta*.2).sum(),rtol=1e-5)
    del model,opt,probe,state;mx.clear_cache()
    print('PASS MLX compiled: three actual SGD updates match independent parameter deltas and gradient dot products',flush=True)
    # Actual installed train dispatch plus P1 preflight and AST integration.
    original_report=MLXReadings.report
    def audited(probe,step):
        weights={n:np.array(p) for n,p in tree_flatten(probe.model.parameters())}
        rng=[np.array(p) for p in mx.random.state]
        result=original_report(probe,step)
        assert all(np.array_equal(weights[n],np.array(p)) for n,p in tree_flatten(probe.model.parameters())), 'observer changed MLX weights'
        assert all(np.array_equal(a,np.array(b)) for a,b in zip(rng,mx.random.state)), 'observer changed MLX RNG'
        return result
    MLXReadings.report=audited
    mlx_entry.install()
    import mlx_lm_lora.train as tr
    from mlx_lm_lora.trainer.sft_trainer import SFTTrainingArgs
    import bistro_local.train.memory as memory
    mx.random.seed(19)
    args=ModelArgs(model_type='llama',hidden_size=32,num_hidden_layers=2,intermediate_size=64,num_attention_heads=4,rms_norm_eps=1e-5,vocab_size=32,num_key_value_heads=2,max_position_embeddings=128)
    model=Model(args);model.freeze();model.layers[-1].self_attn.q_proj.unfreeze();model.layers[-1].self_attn.v_proj.unfreeze()
    tr._bistro_tokenizer=Tok()
    data=[list(range(1,13)) for _ in range(6)]
    class Data:
        def __len__(self):return len(data)
        def __getitem__(self,i):return data[i]
        def itemlen(self,i):return len(data[i])
    events=[];emit0=memory.event;memory.event=lambda kind,**kw:events.append({'kind':kind,**kw})
    with tempfile.TemporaryDirectory(prefix='mlx-',dir=TEST_ROOT) as tmp:
        spec=Path(tmp)/'effective_spec.json';spec.write_text('{}');os.environ['BISTRO_TRAIN_SPEC']=str(spec)
        (Path(tmp)/'instruments-request.json').write_text(json.dumps({'id':'mlx-test','op':'terrain','grid':5,'radius':.1,'seed':17}))
        try:
            tr.train_sft(model=model,optimizer=optim.AdamW(.001),train_dataset=Data(),val_dataset=None,
                args=SFTTrainingArgs(batch_size=1,iters=6,steps_per_report=2,steps_per_save=99,steps_per_eval=None,
                     gradient_accumulation_steps=2,adapter_file=str(Path(tmp)/'adapters.safetensors'),max_seq_length=32))
        finally:
            memory.event=emit0;os.environ.pop('BISTRO_TRAIN_SPEC',None)
    metrics=[e for e in events if e['kind']=='metric'];assert len(metrics)==3,events
    assert all(e['instruments']['optimizer']['update_norm']>0 for e in metrics)
    assert metrics[0]['instruments']['sample']['tokens']
    assert metrics[0]['instruments']['terrain']['forwards']==25,metrics[0]['instruments']['terrain']
    print('PASS MLX observer restoration: every report preserves all model weights and RNG',flush=True)
    print('PASS MLX actual SFT dispatch: preflight + 3 accumulated updates, masks, flow and requested terrain',flush=True)
    return metrics

if __name__=='__main__':
    common()
    request_api()
    from bistro_local.train.process import _gpu_lease
    with _gpu_lease():
        TEST_ROOT.mkdir(parents=True,exist_ok=False)
        mode=sys.argv[1] if len(sys.argv)>1 else 'cpu'
        try:
            result=torch_test('mps' if mode=='mps' else 'cpu') if mode in ('cpu','mps') else mlx_test()
            Path('/tmp/p9-'+mode+'-events.json').write_text(json.dumps(result,indent=2))
        finally:
            shutil.rmtree(TEST_ROOT)
            print('CLEANED P9 synthetic outputs',flush=True)
