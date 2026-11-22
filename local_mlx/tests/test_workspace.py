"""Regression checks for shared selection, evidence-scoped dials and lossless conversation exports."""
import csv
import json
from pathlib import Path
import tempfile
import time
import unittest
from types import SimpleNamespace
from unittest.mock import patch,Mock

from bistro_local import paths,workspace as W,inference_metadata as M,conversation_data as C,progress as P


class WorkspaceTests(unittest.TestCase):
    def test_headless_stream_preserves_full_messages_across_the_ui_worker_boundary(self):
        import asyncio
        import gradio as gr
        from gradio.state_holder import SessionState
        from bistro_local.api import Session
        with gr.Blocks() as demo:
            chat=gr.Chatbot(type='messages')
            button=gr.Button('Generate')
            def answer():
                yield [{'role':'assistant','content':'one'}]
                yield [{'role':'assistant','content':'one two'}]
            button.click(answer,None,chat,api_name='answer')
        session=Session();session.demo=demo;session.state=SessionState(demo)
        session.values={bid:getattr(c,'value',None) for bid,c in demo.blocks.items()}
        async def read():return [event async for event in session.stream('answer')]
        events=asyncio.run(read())
        self.assertGreaterEqual(len(events),2)
        for event in events:
            self.assertTrue(all(isinstance(m,dict) and m.get('role')=='assistant' for m in event['data'][0]))
        self.assertEqual(events[-1]['data'][0][0]['content'],'one two')

    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.root=Path(self.tmp.name)
        self.patches=[patch.object(paths,'SETTINGS_DIR',self.root/'settings'),patch.object(paths,'ROOT',self.root),
                      patch.object(paths,'ADAPTERS',self.root/'adapters'),patch.object(paths,'DATASETS',self.root/'datasets')]
        for p in self.patches:p.start()
        paths.ADAPTERS.mkdir();paths.DATASETS.mkdir()
    def tearDown(self):
        time.sleep(.2)
        for p in self.patches[::-1]:p.stop()
        self.tmp.cleanup()

    def test_model_controls_have_exact_repo_provenance_and_no_architecture_helpers(self):
        source='''
class GenerationConfig:
 def __init__(self, slot_size=16, serial_num_blocks=1, slot_threshold=.9, token_threshold=.3): pass
def generate_dual_pass_mask(sparse_block_size=128): pass
class LM:
 def generate(self, input_ids, temperature=.1, use_diffusion_mode=True, **kwargs): pass
'''
        meta=M.analyze('lab/zarya',{'generation.py':source,'generation_config.json':'{"transformers_version":"5.8","temperature":0.4}',
                    'README.md':'```python\nmodel.generate(input_ids,temperature=.7,serial_num_blocks=4)\n```'})
        controls={p['name']:p for p in meta['controls']}
        self.assertEqual(set(controls),{'slot_size','serial_num_blocks','slot_threshold','token_threshold','use_diffusion_mode'})
        self.assertEqual(controls['serial_num_blocks']['default'],1)
        self.assertEqual(controls['serial_num_blocks']['recommended'],4)
        self.assertEqual(controls['token_threshold']['maximum'],1)
        self.assertEqual(meta['recommendations']['temperature']['default'],.7)
        self.assertTrue(all(p['repo']=='lab/zarya' for p in controls.values()))
        other=M.analyze('lab/orthrus',{'model.py':'class LM:\n def generate(self,input_ids,use_diffusion_mode=True):pass'})
        self.assertEqual([p['name'] for p in other['controls']],['use_diffusion_mode'])

    def test_extras_reach_generate_and_generation_config_without_cross_model_leak(self):
        W.select('lab/zarya');W.set_parameters({'slot_size':16,'token_threshold':.3})
        model=SimpleNamespace(generation_config=SimpleNamespace(),generate=lambda **kw:kw)
        bundle=SimpleNamespace(model=model,repo_id='lab/zarya');W.apply_to_bundle(bundle)
        self.assertEqual(model.generate()['slot_size'],16)
        self.assertEqual(model.generation_config.token_threshold,.3)
        W.select('lab/other')
        self.assertNotIn('slot_size',model.generate())

    def test_bookmarks_and_training_artifacts_do_not_download_models(self):
        W.add('lab/remote');W.select('lab/remote');W.set_runtime('auto','none','torch · MPS','auto','none',1)
        p=paths.ADAPTERS/'run';p.mkdir();(p/'adapter_config.json').write_text('{"base_model_name_or_path":"lab/remote"}')
        from safetensors.numpy import save_file
        import numpy as np
        save_file({'adapter':np.ones((2,2),dtype=np.float32)},str(p/'adapter_model.safetensors'))
        with patch('huggingface_hub.snapshot_download') as download:
            found=W.trained_artifacts_since(0,'lab/remote')
        download.assert_not_called()
        self.assertEqual(found[0]['kind'],'adapter');self.assertEqual(W.active()['repo'],'lab/remote')
        self.assertEqual(W.active()['id'],str(p))
        self.assertEqual(W.active()['runtime_options']['load_mode'],'torch · MPS')

    def test_jsonl_and_csv_retain_roles_tool_ids_and_sft_cpt_templates(self):
        W.select('lab/subject')
        history=[{'role':'system','content':'Be exact.'},{'role':'user','content':'compute'},
                 {'role':'assistant','content':'<tool_call>{"name":"add","arguments":{"a":1}}</tool_call>'},
                 {'role':'tool','name':'add','content':'2'},{'role':'assistant','content':'Two.'}]
        tools=[{'type':'function','function':{'name':'add','parameters':{'type':'object'}}}]
        for fmt in ('JSONL','CSV'):
            file,_=C.export(history,'SFT',fmt,'ChatML · Qwen / Hermes',tools=tools)
            if fmt=='JSONL':row=json.loads(Path(file).read_text())
            else:
                with open(file) as stream:row=next(csv.DictReader(stream))
                row['messages']=json.loads(row['messages']);row['tools']=json.loads(row['tools'])
            self.assertEqual([m['role'] for m in row['messages']],['system','user','assistant','tool','assistant'])
            call=row['messages'][2]['tool_calls'][0]
            self.assertEqual(row['messages'][3]['tool_call_id'],call['id'])
            self.assertEqual(row['tools'],tools);self.assertIn('<tool_call>',row['text'])
        file,_=C.export(history,'CPT','JSONL','Gemma · turns')
        row=json.loads(Path(file).read_text());self.assertNotIn('messages',row)
        self.assertIn('Be exact.',row['text']);self.assertIn('add',row['text'])
        self.assertEqual(row['text'].count('<start_of_turn>user\n'),1)
        file,note=C.export([{'role':'user','content':'hello'},{'role':'assistant','content':'world'}],
                           'SFT','JSONL','ChatML · Qwen / Hermes',system_prompt='Keep exact roles.')
        row=json.loads(Path(file).read_text())
        self.assertEqual(row['messages'][0],{'role':'system','content':'Keep exact roles.'})
        self.assertIn('Keep exact roles.',row['text']);self.assertIn('2 turns',note)

    def test_delete_prompt_requires_completed_independent_weights(self):
        from safetensors.numpy import save_file
        import numpy as np
        source=self.root/'lms'/'original';source.mkdir(parents=True)
        out=self.root/'quantized'/'result';out.mkdir(parents=True)
        self.assertIsNone(P.pending_delete(str(source),out))
        save_file({'w':np.ones((2,2),dtype=np.float32)},str(out/'model.safetensors'))
        (out/'config.json').write_text('{"model_type":"llama"}')
        (out/'bistro_complete.json').write_text('{}')
        self.assertTrue(P.pending_delete(str(source),out))
        from bistro_local import storage
        item=storage.Item('lms','original',str(source),16,0,'internal')
        with patch.object(storage,'scan',return_value=[item]),patch.object(storage,'delete',return_value=(16,['deleted'])) as delete:
            P.delete_original(False);delete.assert_not_called()
            P.pending_delete(str(source),out);P.delete_original(True)
            delete.assert_called_once_with([item])
        self.assertEqual(Path(W.active()['id']).resolve(),out.resolve())

    def test_download_progress_counts_bytes_and_never_invents_a_percentage(self):
        P.start('Download',self.root)
        bar=P.download_tqdm()(total=2000000,unit='B',desc='weights')
        bar.update(1000000)
        self.assertEqual(P._VALUE['completed'],1000000)
        self.assertIn('50.0%',P.render(dict(P._VALUE)))
        self.assertIn('1.0 / 2.0 MB',P.render(dict(P._VALUE)))
        bar.close()
        self.assertNotIn('%',P.render({'label':'Inspect','total':0}))

    def test_combined_size_filters_exclude_unknown_download_sizes(self):
        from bistro_local import hub_catalog as H
        a=Mock()
        a.list_models.return_value=[SimpleNamespace(id='lab/Mini-0.5B-4bit',safetensors={'total':500000000},
            tags=['mlx','en','ru'],card_data={'base_model':'lab/Base','base_model_relation':'quantized'},siblings=[])]
        a.repo_info.return_value=SimpleNamespace(siblings=[SimpleNamespace(size=280000000)])
        with patch.object(H,'_api',return_value=a):
            result=H.search(H.Search(max_parameters_b=1,max_download_gb=.5,library='mlx',relation='quantized',languages='en,ru'))
            self.assertEqual(len(result),1)
            a.repo_info.return_value=SimpleNamespace(siblings=[])
            self.assertEqual(H.search(H.Search(max_download_gb=.5)),[])
        self.assertEqual(result[0]['parameters_source'],'repository-name estimate')

    def test_native_template_gets_structured_arguments_and_preserves_source(self):
        messages=C.normalize([{'role':'assistant','content':'<|python_tag|>{"name":"f","parameters":{"a":1}}'},
                              {'role':'tool','name':'f','content':'ok'}])
        tokenizer=Mock();tokenizer.apply_chat_template.return_value='native'
        C.render(messages,'Model native',tokenizer)
        rendered=tokenizer.apply_chat_template.call_args.args[0]
        self.assertEqual(rendered[0]['tool_calls'][0]['function']['arguments'],{'a':1})
        self.assertEqual(messages[0]['tool_calls'][0]['function']['arguments'],'{"a": 1}')
        self.assertEqual(messages[1]['tool_call_id'],messages[0]['tool_calls'][0]['id'])

    def test_dynamic_int4_portable_recovery_preserves_kernel_outputs(self):
        from bistro_local.cpu_quant import Int4DynamicLinear,available
        if not available():self.skipTest('KleidiAI dynamic INT4 requires Arm')
        import torch
        from bistro_local.portable_int4 import recover,restore
        torch.manual_seed(14);m=Int4DynamicLinear.from_linear(torch.nn.Linear(256,128))
        codes,scales=recover(m)
        meta={'in_features':256,'out_features':128,'group':32}
        new=restore(meta,{'m.qcodes':codes,'m.group_scales':scales},'m',m.bias)
        x=torch.randn(4,256)
        self.assertTrue(torch.equal(m(x),new(x)))

    def test_download_categories_reuse_existing_caches(self):
        with patch.object(paths,'HUB',self.root/'hub'),patch.object(paths,'DEFAULT_HF_HUB',self.root/'default'),patch.dict('os.environ',{'HF_HUB_CACHE':str(self.root/'hub')}):
            self.assertEqual(paths.download_cache('lab/new'),self.root/'lms/hub')
            existing=self.root/'hub'/'models--lab--existing';existing.mkdir(parents=True)
            self.assertEqual(paths.download_cache('lab/existing'),self.root/'hub')


if __name__=='__main__':unittest.main()
