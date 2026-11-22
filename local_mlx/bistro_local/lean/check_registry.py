"""R1's callback contract checks; run with python -m bistro_local.lean.check_registry."""
import asyncio
import tempfile
from pathlib import Path
import unittest

from . import registry as R

R.install()


class RegistryTests(unittest.TestCase):
    def test_worker_notices_do_not_replace_output_values(self):
        from ..ui_host import Notice, callback_values
        notes=[];token=R.NOTES.set(notes)
        try:
            values=list(callback_values(iter([['result'],Notice(kind='warning',text='notice')])))
        finally:R.NOTES.reset(token)
        self.assertEqual(values,[['result']])
        self.assertEqual(notes,[{'kind':'warning','text':'notice'}])

    def run_fn(self, demo, aid, values, state=None, **kwargs):
        return asyncio.run(demo.process_api(demo.fns[aid], values, state=state or R.SessionState(demo), **kwargs))

    def test_layout_and_chains_roundtrip(self):
        with R.Blocks() as demo:
            with R.Tab('Module'):
                a=R.Textbox(label='Input');b=R.Textbox(label='Output')
                a.submit(str.upper,a,b).then(str.lower,b,b)
        config=demo.get_config_file()
        proxy=R.Blocks.from_config(config,[f.fn for f in demo.fns.values()])
        self.assertEqual(len(demo.blocks)-1,len(proxy.blocks))
        self.assertEqual(config['layout'],proxy.get_config_file()['layout'])
        self.assertEqual(config['dependencies'][1]['trigger_after'],0)
        self.assertEqual(self.run_fn(proxy,0,['words'])['data'],['WORDS'])

    def test_session_state_factory(self):
        with R.Blocks() as d:
            s=R.State(lambda: []);v=R.Textbox()
            def add(value,state):return state+[value],str(state+[value])
            v.submit(add,[v,s],[s,v])
        a,b=R.SessionState(d),R.SessionState(d)
        self.assertEqual(self.run_fn(d,0,['one',None],a)['data'],[None,"['one']"])
        self.assertEqual(a[s._id],['one']);self.assertEqual(b[s._id],[])

    def test_generator_and_final_value(self):
        with R.Blocks() as d:
            x=R.Textbox()
            def gen():yield 'first';yield 'last'
            x.click(gen,None,x)
        s=R.SessionState(d);r=self.run_fn(d,0,[],s)
        self.assertEqual(r['data'],['first'])
        r=self.run_fn(d,0,[],s,iterator=r['iterator']);self.assertEqual(r['data'],['last'])
        r=self.run_fn(d,0,[],s,iterator=r['iterator']);self.assertFalse(r['is_generating']);self.assertEqual(r['data'],['last'])

    def test_async_and_request_event(self):
        with R.Blocks() as d:
            x=R.Textbox()
            async def fn(value,evt:R.EventData,request:R.Request):return value+evt.value+request.session_hash
            x.select(fn,x,x)
        r=self.run_fn(d,0,['a'],request=R.Request('session'),event_data=R.EventData(None,{'value':'b'}))
        self.assertEqual(r['data'],['absession'])
        self.assertIsNone(R.LocalContext.request.get())

    def test_async_generator(self):
        with R.Blocks() as d:
            x=R.Textbox()
            async def fn():yield 'async'
            x.click(fn,None,x)
        self.assertEqual(self.run_fn(d,0,[])['data'],['async'])

    def test_dropdown_update_is_session_local(self):
        with R.Blocks() as d:
            x=R.Dropdown(['old'],value='old')
            x.click(lambda:R.update(choices=['new'],value='new'),None,x)
            x.change(lambda value:value,x,x)
        s=R.SessionState(d);self.run_fn(d,0,[],s)
        self.assertEqual(self.run_fn(d,1,['new'],s)['data'],['new'])
        with self.assertRaises(R.Error):self.run_fn(d,1,['new'])
        self.assertEqual(d.blocks[x._id].choices,[('old','old')])

    def test_number_validation(self):
        c=R.Number(precision=0)
        self.assertEqual(c.preprocess(1.7),2)
        for value in ('1',float('inf'),float('nan')):
            with self.assertRaises(R.Error):c.preprocess(value)

    def test_file_image_and_table(self):
        from PIL import Image
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/'image.png';Image.new('RGB',(3,2),'red').save(p)
            image=R.Image(type='pil').preprocess({'path':str(p)})
            self.assertEqual(image.size,(3,2))
            self.assertEqual(R.File().preprocess({'path':str(p)}),str(p))
            self.assertEqual(R.File(type='binary').preprocess(str(p)),p.read_bytes())
            self.assertEqual(R.File().postprocess(str(p))['path'],str(p))
            table=R.Dataframe().preprocess({'headers':['a'],'data':[[2]]})
            self.assertEqual(R.Dataframe().postprocess(table),{'headers':['a'],'data':[[2]]})

    def test_output_arity(self):
        with R.Blocks() as d:
            x,y=R.Textbox(),R.Textbox();x.click(lambda:['only one'],None,[x,y])
        with self.assertRaisesRegex(R.Error,'expected 2 outputs'):self.run_fn(d,0,[])

    def test_external_session_api(self):
        from ..api import Session
        with R.Blocks() as d:
            x=R.Textbox();x.submit(str.upper,x,x)
        s=Session();s.demo=d;s.state=R.SessionState(d);s.values={x._id:''}
        self.assertEqual(s.call(0,['text']),['TEXT'])

    def test_media_wire_shapes(self):
        self.assertEqual(R.Video().preprocess({'video':{'path':'clip.mp4'},'subtitles':None}),('clip.mp4',None))
        self.assertEqual(R.Gallery().postprocess([('image.png','a caption')])[0]['caption'],'a caption')

    def test_dropdown_defaults_and_notes(self):
        self.assertEqual(R.Dropdown(['a','b']).value,'a')
        self.assertEqual(R.Dropdown(['a','b'],multiselect=True).value,[])
        with R.Blocks() as d:
            x=R.Textbox()
            def fn():R.Warning('Choose a corpus');return 'ready'
            x.click(fn,None,x)
        s=R.SessionState(d);self.run_fn(d,0,[],s)
        self.assertEqual(s.notes,[{'kind':'warning','text':'Choose a corpus'}])

    def test_restore_selection_and_runtime_properties(self):
        import json
        from types import SimpleNamespace
        from unittest.mock import patch
        from . import server
        data={'comps':{'1':{'p':{'elem_id':'nx-load-action','interactive':False}},
                       '2':{'p':{'label':'Execution Backend','value':'auto'}},'3':{'p':{'value':'none'}}}}
        runner=SimpleNamespace(payload={'functions':[{'name':'on_load_model','inputs':[3],'names':['qt']}]})
        with patch.dict(server.STATE,schema=json.dumps(data).encode(),runner=runner),patch('bistro_local.workspace.active',return_value={'id':'model','runtime_options':{'load_mode':'torch · CPU','quant_choice':'plan:{}'}}):
            value=json.loads(server.page_schema())
        self.assertTrue(value['comps']['1']['p']['interactive'])
        self.assertEqual(value['comps']['2']['p']['value'],'torch · CPU')
        self.assertEqual(value['comps']['3']['p']['value'],'plan:{}')


if __name__=='__main__':unittest.main(verbosity=2)
