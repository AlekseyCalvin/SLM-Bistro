"""P2 CPU checks. Fixtures contain no language-model weights and never touch the owner's library."""
from __future__ import annotations
import contextlib
import json
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

ROOT = Path('/Volumes/soonRICO/bistro_local/_test/p2-facts-unit')
ROOT.mkdir(parents=True, exist_ok=True)
os.environ.update(BISTRO_LOCAL_ROOT=str(ROOT / 'root'), BISTRO_SETTINGS_DIR=str(ROOT / 'settings'),
                  HF_HUB_CACHE=str(ROOT / 'hub'), HF_DATASETS_CACHE=str(ROOT / 'datasets'),
                  BISTRO_FAST_DIR=str(ROOT / 'fast'), BISTRO_WORK_DIR=str(ROOT / 'work'))
from bistro_local import model_facts as MF
from bistro_local.train import api, facts, encoding as E, lengths as L, spec as S, methods as Mt
from bistro_local.train.optimizers import metadata


def checkpoint(p, quant=False):
    p.mkdir(parents=True)
    cfg = {'hidden_size': 8, 'intermediate_size': 16, 'num_hidden_layers': 2, 'num_attention_heads': 2, 'vocab_size': 32}
    if quant: cfg['quantization_config'] = {'bits': 4, 'group_size': 8, 'quant_method': 'mlx'}
    (p/'config.json').write_text(json.dumps(cfg))
    h, offset = {}, 0
    def tensor(name, shape, dtype):
        nonlocal offset
        n = __import__('math').prod(shape) * (4 if dtype in ('F32','U32') else 2)
        h[name] = {'shape': shape, 'dtype': dtype, 'data_offsets': [offset, offset+n]}
        offset += n
    for i in range(2):
        for name in ('self_attn.q_proj','self_attn.v_proj','mlp.up_proj'):
            tensor(f'model.layers.{i}.{name}.weight', [8, 1 if quant else 8], 'U32' if quant else 'F16')
            if quant: tensor(f'model.layers.{i}.{name}.scales', [8,1], 'F16')
        tensor(f'model.layers.{i}.input_layernorm.weight', [8], 'F16')
    tensor('model.embed_tokens.weight', [32,8], 'F16')
    raw=json.dumps(h).encode();(p/'model.safetensors').write_bytes(struct.pack('<Q',len(raw))+raw+b'\0'*offset)
    return p


def tokenizer():
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from transformers import PreTrainedTokenizerFast
    inner=Tokenizer(WordLevel({'[UNK]':0,'[EOS]':1,'user':2,'assistant':3,'hello':4,'answer':5,'system':6,':':7},unk_token='[UNK]'))
    inner.pre_tokenizer=Whitespace()
    tok=PreTrainedTokenizerFast(tokenizer_object=inner,unk_token='[UNK]',eos_token='[EOS]',pad_token='[EOS]')
    tok.chat_template="{% for m in messages %}{{ m['role'] + ': ' + m['content'] + ' ' }}{% endfor %}{% if add_generation_prompt %}assistant: {% endif %}"
    return tok


class Facts(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory(dir=ROOT)
        self.p=Path(self.tmp.name)
    def tearDown(self): self.tmp.cleanup()

    def test_headers_and_irregular_layers(self):
        p=checkpoint(self.p/'model')
        f=MF.components(str(p))
        self.assertEqual(f['layers'],2);self.assertEqual(f['hidden'],8)
        self.assertEqual(f['totals']['params'],656)
        self.assertEqual(next(r for r in f['pattern'] if r['name']=='self_attn.q_proj')['layers'],[0,1])
        self.assertEqual(f['basis'],'weight headers')

    def test_packed_dimensions_quantization_config_alias(self):
        f=MF.components(str(checkpoint(self.p/'q',True)))
        q=next(r for r in f['pattern'] if r['name']=='self_attn.q_proj')
        self.assertEqual((q['in'],q['out'],q['params']),(8,8,64))
        self.assertEqual(f['totals']['params'],656)
        self.assertEqual(f['quant']['bits'],4)

    def test_portable_module_map_and_quanto_storage(self):
        p=checkpoint(self.p/'packed')
        (p/'model.safetensors').unlink()
        (p/'bistro_quant.json').write_text(json.dumps({'scheme':'quanto_int4','modules':{
            'model.layers.0.self_attn.q_proj':{'kind':'int4_weight_only','in_features':16,'out_features':8}}}))
        h={'model.layers.0.self_attn.q_proj.weight._data._data':{'dtype':'U8','shape':[4,16],'data_offsets':[0,64]},
           'model.layers.0.self_attn.q_proj.weight._scale':{'dtype':'F16','shape':[8,1],'data_offsets':[64,80]}}
        raw=json.dumps(h).encode();(p/'model.safetensors').write_bytes(struct.pack('<Q',len(raw))+raw+b'\0'*80)
        f=MF.components(str(p));self.assertEqual(f['totals']['params'],128)
        q=f['pattern'][0];self.assertEqual((q['name'],q['in'],q['out']),('self_attn.q_proj',16,8))

    def test_budget_accounting_and_selections(self):
        f=MF.components(str(checkpoint(self.p/'m')))
        s={'framework':'mlx','model':'fixture','max_length':64}
        a=facts.budget(s,facts=f,host={'total':16<<30,'reserve':2<<30,'other':4<<30})
        b=facts.budget(dict(s,layers={'start':1,'end':2},target_modules=['self_attn.q_proj']),facts=f,
                       host={'total':16<<30,'reserve':2<<30,'other':4<<30})
        self.assertEqual(b['trained_params'],256)
        self.assertLess(b['trained_params'],a['trained_params'])
        self.assertAlmostEqual(sum(x['gb'] for x in a['parts']),a['peak_gb'])
        self.assertEqual(a['basis'],'estimate')
        c=facts.budget(dict(s,max_length=128,batch_size=2),facts=f,host={'total':16<<30,'reserve':2<<30,'other':4<<30})
        self.assertGreater(c['peak_gb'],a['peak_gb'])

    def test_budget_measured_key_and_latency(self):
        p=checkpoint(self.p/'m'); s={'model':str(p),'framework':'mlx'}
        host={'total':16<<30,'reserve':2<<30,'other':4<<30}
        a=facts.budget(s,host=host)
        b=facts.budget(dict(s,preflight={'spec_key':a['spec_key'],'peak_gb':2.5}),host=host)
        self.assertEqual(b['basis'],'measured');self.assertEqual(b['peak_gb'],2.5)
        self.assertAlmostEqual(sum(x['gb'] for x in b['parts']),2.5)
        stale=facts.budget(dict(s,max_length=2000,preflight={'spec_key':a['spec_key'],'peak_gb':2.5}),host=host)
        self.assertEqual(stale['basis'],'estimate')
        times=[]
        for i in range(100):
            t=time.perf_counter();facts.budget(dict(s,batch_size=i%4+1),host=host);times.append(time.perf_counter()-t)
        self.assertLess(max(times),.15)
        print('PASS budget cached max_ms',round(max(times)*1000,3),flush=True)

    def test_training_budget_route_uses_selected_remote_memory(self):
        from bistro_local import compute_remote as remote

        gib = 1 << 30
        gpu = {'id': 'gpu', 'provider': 'colab', 'target': 'colab:L4', 'state': 'ready',
               'name': 'Colab L4 · Standard', 'device': 'cuda',
               'hardware': {'device_total_bytes': 45 * gib // 2, 'device_free_bytes': 21 * gib,
                            'host_total_bytes': 53 * gib, 'host_available_bytes': 50 * gib}}
        cpu = {'id': 'cpu', 'provider': 'colab', 'state': 'ready',
               'name': 'Colab CPU · Standard', 'device': 'cpu',
               'hardware': {'host_total_bytes': 12 * gib, 'host_available_bytes': 10 * gib}}
        account = {'paidComputeUnitsBalance': 100, 'eligibleAccelerators': [{'variant': 'GPU', 'models': ['L4']}]}
        offers = remote._colab_catalog(account)[1]
        spec = {'model': str(checkpoint(self.p / 'model')), 'framework': 'mlx', 'max_length': 64}
        with (patch.object(remote, 'FILE', self.p / 'compute.json'), patch.object(remote, 'OFFERS', offers),
              patch.object(facts, 'host_memory', side_effect=AssertionError('Read Mac memory for a remote target'))):
            remote._save({'sessions': [gpu, cpu]})
            for row, kind, total, occupied in [(gpu, 'VRAM', 22.5, 1.5), (cpu, 'RAM', 12, 2)]:
                with self.subTest(kind=kind):
                    b = api.budget({}, {'spec': dict(spec, target='colab:session/' + row['id'])})
                    self.assertEqual((b['machine'], b['memory_kind'], b['framework']), (row['name'], kind, 'torch'))
                    self.assertEqual((b['total_gb'], b['other_gb'], b['fits']), (total, occupied, 'ok'))
            quote = api.budget({}, {'spec': dict(spec, target='colab:L4')})
            self.assertEqual((quote['total_gb'], quote['other_gb'], quote['fits']), (22.5, None, 'unknown'))
            unknown = api.budget({}, {'spec': dict(spec, target='colab:session/missing')})
            self.assertEqual((unknown['total_gb'], unknown['fits']), (None, 'unknown'))

    def test_module_range_validation(self):
        self.assertEqual(MF.selected_layers({'start':2,'end':4},8),[2,3])
        self.assertEqual(MF.selected_layers([3,1,1],8),[1,3])
        with self.assertRaises(ValueError):MF.selected_layers({'start':4,'end':2},8)

    def test_policy_masks_and_pair_drop(self):
        row={'input_ids':list(range(10)),'labels':[-100]*6+[6,7,8,9]}
        cut=E.cut(row,4,'keep_end');self.assertEqual(cut['labels'],[6,7,8,9])
        self.assertEqual(E.cut((list(range(10)),6),4,'keep_end'),([6,7,8,9],0))
        pair={'chosen':list(range(12)),'rejected':[1,2],'chosen_prompt_length':4,'rejected_prompt_length':1}
        self.assertIsNone(E.cut(pair,8,'drop'))
        losses=E.losses([pair],8)
        self.assertEqual(losses['drop']['tokens_lost'],14)
        self.assertEqual(losses['keep_end']['tokens_lost'],4)
        self.assertEqual(losses['drop']['rows_lost'],1)
        masked=E.losses([row],4)['keep_start']
        self.assertEqual((masked['rows_lost'],masked['tokens_lost'],masked['rows_without_target']),(1,10,1))
        with self.assertRaisesRegex(ValueError,'no trainable rows'):E.apply_policy([row],{'truncation':'keep_start','max_length':4})

    def test_lengths_statistics(self):
        r=L.statistics([[1],[1,2],[1,2,3,4]],[5,6,7],100,3,2)
        self.assertEqual(r['n'],3);self.assertEqual(sum(r['hist']['counts']),3)
        self.assertEqual(r['longest'],{'row':7,'tokens':4})
        self.assertEqual(r['tokens']['p50'],2);self.assertTrue(r['sample']['sampled'])

    def test_length_cache_has_framework_and_file_identity(self):
        p=checkpoint(self.p/'m');data=self.p/'d.jsonl';data.write_text('{"text":"a"}\n')
        request={'model':str(p),'data':str(data),'framework':'mlx','max_length':128}
        facts.remember_lengths(request,{'tokens':{'max':12},'sample':{'sampled':False}})
        a=facts.budget(request);self.assertEqual(a['longest_tokens'],12)
        b=facts.budget(dict(request,framework='torch'));self.assertEqual(b['longest_tokens'],128)
        data.write_text('{"text":"different"}\n')
        c=facts.budget(request);self.assertEqual(c['longest_tokens'],128)

    def test_local_splits_and_sampling(self):
        for split,n in (('train',12),('validation',3)):
            (self.p/(split+'.jsonl')).write_text(''.join(json.dumps({'text':str(i)})+'\n' for i in range(n)))
        r=L.local_splits(str(self.p))
        self.assertEqual({s['name']:s['rows'] for s in r['subsets'][0]['splits']},{'train':12,'validation':3})
        sample,total,_=L.sample_rows({'dataset':str(self.p),'split':'train','sample_size':4})
        self.assertEqual(total,12);self.assertEqual(len(sample),4)
        self.assertEqual(sample,L.sample_rows({'dataset':str(self.p),'split':'train','sample_size':4})[0])

    def test_json_split_and_csv(self):
        p=self.p/'d.json';p.write_text(json.dumps({'train':[{'text':'a'}]*2,'test':[{'text':'b'}]}))
        self.assertEqual(list(L.local_rows(str(p),split='test')),[{'text':'b'}])
        q=self.p/'d.csv';q.write_text('text,label\nhello,1\nanswer,0\n')
        self.assertEqual(len(list(L.local_rows(str(q)))),2)

    def test_real_mlx_tokenizer_pipeline_without_metal(self):
        tok=tokenizer()
        for method in ('sft','dft','dpo','orpo','grpo'):
            s={**Mt.defaults(),'method':method}
            rows=[{'prompt':'hello','completion':'answer','chosen':'answer','rejected':'hello','answer':'answer'}]
            shaped=E.shape_mlx(rows,s)
            encoded=E.encode_mlx(shaped,s,tok)
            self.assertTrue(encoded,method)
            self.assertTrue(all(len(x)>0 for x in E.sequences(encoded[0])))
        self.assertNotIn('mlx.core',sys.modules)

    def test_real_torch_preprocessing_without_model(self):
        tok=tokenizer()
        for method in ('sft','dft','dpo','orpo','cpo','reward','kto','grpo'):
            s={**Mt.defaults(),'method':method,'responses_only':False}
            rows=[{'prompt':'hello','completion':'answer','chosen':'answer','rejected':'hello','answer':'answer'}]
            encoded=E.encode_torch(rows,s,tok)
            self.assertTrue(encoded,method)
            self.assertTrue(all(len(x)>0 for x in E.sequences(encoded[0])),method)

    def test_cpt_lengths_are_actual_blocks(self):
        tok=tokenizer();s={**Mt.defaults(),'method':'cpt','max_length':8}
        encoded=E.encode_torch([{'text':'hello '*20}],s,tok)
        self.assertEqual([len(E.sequences(x)[0]) for x in encoded],[8,8,5])

    def test_vision_lengths_include_processor_image_tokens(self):
        from PIL import Image
        tok=tokenizer()
        class Processor:
            def apply_chat_template(self,messages,**kw):
                image=messages[0]['content'][0]['image']
                self_size=image.size
                assert self_size==(2,3)
                return {'input_ids':[[1,2,3,4,5,6]]}
        tok._bistro_length_processor=Processor()
        rows=[{'prompt':[{'role':'user','content':'hello'}],
               'completion':[{'role':'assistant','content':'answer'}],'images':[Image.new('RGB',(2,3))]}]
        with patch.object(E,'torch_shaped',return_value=rows):
            result=E.encode_torch(rows,{'method':'vision_sft'},tok)
        self.assertEqual(E.sequences(result[0]),[[1,2,3,4,5,6]])

    def test_optimizer_catalog_and_forwarded_parameters(self):
        r=metadata('torch'); self.assertGreater(len(r),100)
        mlx=metadata('mlx');self.assertEqual(len(mlx),10)
        self.assertIn('doc',mlx[0]['params'][0]);self.assertIn('supports',r[0])
        import torch
        from bistro.optimizers import build_custom_optimizer_and_scheduler as build
        opt,_,_=build(torch.nn.Linear(2,2),'torch_sgd',.1,0,10,0,'constant',optimizer_params={'momentum':.7,'nesterov':True})
        self.assertAlmostEqual(opt.param_groups[0]['momentum'],.7)
        with self.assertRaisesRegex(ValueError,'no setting'):
            build(torch.nn.Linear(2,2),'adamw',.1,optimizer_params={'imaginary':1})

    def test_schedules_no_fallback_or_normalization(self):
        from bistro_local.train.schedules import curves,mlx_rate
        r=curves({'fw':'torch','steps':30,'warmup':0,'learning_rate':.0003})
        self.assertEqual(set(r['errors']),{'proportion'})
        self.assertAlmostEqual(r['curves']['constant'][0],.0003)
        self.assertEqual(r['classes']['cyclic'],'CyclicLR')
        self.assertNotEqual(r['curves']['cosine'],r['curves']['poly'])
        m=curves({'fw':'mlx','steps':20,'warmup':.1,'learning_rate':.0003})
        self.assertEqual(m['curves']['linear'][0],0)
        self.assertAlmostEqual(m['curves']['linear'][2],.0003)
        self.assertEqual(mlx_rate(20,'linear',20,2,.0003),0)

    def test_spec_explicit_modules_layers(self):
        target=[{'id':'torch:cpu','framework':'torch','device':'cpu','kind':'cpu','name':'CPU'}]
        s,errors,_=S.check({'method':'sft','model':'fixture','data':'fixture','target':'torch:cpu','optimizer':'torch_sgd',
                            'optimizer_params':{'momentum':.7},'target_modules':['self_attn.q_proj'],'layers':{'start':1,'end':2},'truncation':'drop'},target)
        self.assertFalse(errors,errors)
        kw=S.torch_kwargs(s)
        self.assertEqual(kw['target_modules_str'],['self_attn.q_proj']);self.assertEqual(kw['layers_scope'],{'start':1,'end':2})
        self.assertEqual(kw['method_params']['optimizer_params'],{'momentum':.7})
        cfg,_=S.mlx_config(dict(s,framework='mlx',optimizer='sgd'),'data','out',2,10)
        self.assertEqual(cfg['lr_schedule']['bistro']['name'],'cosine')

    def test_route_registration_and_host_import_boundary(self):
        for route in ('/api/train/budget','/api/train/lengths','/api/train/splits','/api/model/components','/api/train/optimizers'):
            self.assertIn(route,api.ROUTES)
        code="import sys;from bistro_local.train import api; assert not any(x in sys.modules for x in ('torch','mlx.core','transformers','trl','datasets'));print('PASS host imports stay light')"
        r=subprocess.run([sys.executable,'-B','-c',code],capture_output=True,text=True,check=True)
        print(r.stdout.strip(),flush=True)

    def test_training_input_leases_all_roles_and_policies(self):
        from types import SimpleNamespace as NS
        from bistro_local import library as L,paths,progress,statefiles
        files={'config.json':b'{}','model.safetensors':b'header fixture','train.jsonl':b'{"text":"hello"}\n'}
        def info(repo,*a,**kw):
            names=['train.jsonl'] if kw.get('repo_type')=='dataset' else ['config.json','model.safetensors']
            return NS(sha='fixed-revision',siblings=[NS(rfilename=n,size=len(files[n])) for n in names])
        def download(repo,*,local_dir,allow_patterns,**kw):
            for name in allow_patterns:(Path(local_dir)/name).write_bytes(files[name])
        def fetch(repo,name,*,local_dir,**kw):  # Lease.prepare downloads file by file for byte progress
            (Path(local_dir)/name).write_bytes(files[name]);return str(Path(local_dir)/name)
        for policy,usable in (('after_success',True),('after_success',False),('never',True),('always',False)):
            slug=policy+str(usable)
            job=self.p/slug;job.mkdir()
            s={'model':f'p2-{slug}/base','data':f'p2-{slug}/data','reference':f'p2-{slug}/reference',
               'judge':f'p2-{slug}/judge','framework':'mlx','name':slug}
            original=dict(s)
            out=job/'out';out.mkdir();statefiles.write(out/'adapter_config.json',{'base_model_name_or_path':'temporary'})
            statefiles.write(job/'spec.json',s);statefiles.write(job/'status.json',{'artifact':str(out)})
            seen=[]
            with patch.object(L,'policy',return_value=policy),patch('huggingface_hub.HfApi') as api_,\
                 patch('huggingface_hub.snapshot_download',side_effect=download),\
                 patch('huggingface_hub.hf_hub_download',side_effect=fetch),patch.dict(os.environ,BISTRO_JOB=job.name),\
                 patch.object(progress,'SINK',side_effect=lambda topic,value:seen.append((topic,value))),\
                 patch('bistro_local.registration.resolve',return_value={}):
                api_.return_value.repo_info.side_effect=info
                inputs=L.TrainingInputs(s,job);inputs.prepare()
                self.assertEqual(len(inputs.leases),4)
                if usable:inputs.ready()
                inputs.close()
                for role,lease in inputs.leases:
                    expected=policy=='always' or (usable and policy=='after_success')
                    self.assertEqual(L.target(lease.repo,lease.kind).exists(),expected,(policy,role))
                    self.assertFalse(lease.stage and lease.stage.exists())
                self.assertEqual(statefiles.read(out/'adapter_config.json')['base_model_name_or_path'],original['model'])
                self.assertTrue(any(topic=='load' for topic,_ in seen))

    def test_stopped_run_cleans_only_its_input_staging(self):
        from bistro_local import library as L,paths,statefiles
        job=self.p/'forced-stop';job.mkdir()
        stage=paths.ROOT/'.staging'/'p2-owned-stop';stage.mkdir(parents=True,exist_ok=True)
        (stage/'weights').write_text('test')
        unrelated=paths.ROOT/'.staging'/'p2-other';unrelated.mkdir()
        L._record({'id':'p2-stop/model','kind':'model','path':str(stage),'job':job.name,'status':'staging',
                   'keep':'after_success','pid':999999,'manifest':{'weights':4}})
        statefiles.write(job/'spec.json',{'model':'p2-stop/model'})
        L.finish_training_inputs(job)
        self.assertFalse(stage.exists());self.assertTrue(unrelated.exists())
        unrelated.rmdir()

    def test_each_checkpoint_metadata_is_portable_before_stop(self):
        from bistro_local.train.runner import portable_metadata
        root=self.p/'checkpoint-1';root.mkdir()
        (root/'adapter_config.json').write_text(json.dumps({'model':'/temporary/stage','base_model_name_or_path':'/temporary/stage','rank':4}))
        (root/'bistro_train_meta.json').write_text(json.dumps({'base_model':'/temporary/stage'}))
        original={'model':'kept/quantized','model_id':'owner/base','data':'owner/dataset'}
        portable_metadata(root,original)
        self.assertEqual(json.loads((root/'adapter_config.json').read_text())['model'],'owner/base')
        self.assertEqual(json.loads((root/'bistro_train_meta.json').read_text())['base_model'],'owner/base')
        self.assertEqual(json.loads((root/'bistro_inputs.json').read_text())['training_source'],'kept/quantized')

    def test_remote_bundle_includes_fact_and_input_dependencies(self):
        import tarfile
        from bistro_local.train.remote import bundle
        d=self.p/'job';d.mkdir()
        data=self.p/'data.jsonl';data.write_text('{"text":"hello"}\n')
        archive,_=bundle(d,{'model':'HuggingFaceTB/SmolLM2-135M','data':str(data),'method':'sft','target':'colab:cpu'})
        out=self.p/'unpacked';out.mkdir()
        with tarfile.open(archive) as tar:tar.extractall(out,filter='data')
        env=dict(os.environ,PYTHONPATH=str(out/'code'))
        code="import bistro_local.train.memory,bistro_local.train.encoding,bistro_local.model_facts;from bistro_local.train.spec import check;s,e,w=check({'model':'fixture','data':'fixture','method':'sft','target':'torch:cpu'},[{'id':'torch:cpu','framework':'torch','device':'cpu','kind':'cpu','name':'CPU'}]);assert not e,e;print('PASS unpacked training bundle imports and validates')"
        r=subprocess.run([sys.executable,'-B','-c',code],cwd=out/'code',env=env,capture_output=True,text=True,timeout=90)
        self.assertEqual(r.returncode,0,r.stderr[-3000:])
        print(r.stdout.strip(),flush=True)


def tearDownModule():
    shutil.rmtree(ROOT,ignore_errors=True)

if __name__=='__main__': unittest.main(verbosity=2)
