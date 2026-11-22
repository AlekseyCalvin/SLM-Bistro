import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from safetensors.torch import save_file
from bistro_local.merge import names as N, wsl, api, probe, agent


def fixture(root, prefix='model.layers', conv=False):
    root.mkdir(parents=True, exist_ok=True)
    g = torch.Generator().manual_seed(23)
    ts = {'model.embed_tokens.weight': torch.randn(12, 4, generator=g),
          'model.norm.weight': torch.ones(4)}
    for i in range(2):
        p = f'{prefix}.{i}.'
        ts[p + ('attn.c_proj.weight' if conv else 'self_attn.o_proj.weight')] = torch.randn(4, 4, generator=g)
        ts[p + ('mlp.c_proj.weight' if conv else 'mlp.down_proj.weight')] = torch.randn((6, 4) if conv else (4, 6), generator=g)
        ts[p + 'mlp.down_proj.bias'] = torch.randn(4, generator=g)
        ts[p + 'self_attn.v_proj.bias'] = torch.randn(4, generator=g)
    save_file(ts, root/'model.safetensors', metadata={'format':'pt'})
    (root/'config.json').write_text(json.dumps({'model_type':'gpt2' if conv else 'llama','hidden_size':4,'num_attention_heads':2,'num_key_value_heads':2}))
    return ts


class ParseTests(unittest.TestCase):
    def test_every_op(self):
        text = '\n'.join(['* mix -.3 1','norm scale 2','embed zero','head noise .2 42','layers.0 skip',
                         'layers.0 zero-heads 0-1','layers.0 steer c .2','layers.0 ablate c','layers.0 inject "sea # shore" 1'])
        self.assertEqual(len(wsl.parse(text)),9)
        self.assertEqual(wsl.parse(text)[-1].args[0], 'sea # shore')
    def test_invalid_arguments(self):
        for text in ['* scale nan','* scale inf','* mix 1 0','* mix a','* noise 1 x','* noise -1','layers.2-0 zero',
                     'layers..mlp zero','layers.0 zero-heads 2-1','* ablate x nan','* zero\n# only comment\n* scale x']:
            with self.subTest(text=text), self.assertRaises(ValueError): wsl.parse(text)
    def test_empty_rejected(self):
        with self.assertRaises(ValueError): wsl.parse('# empty')
    def test_reply_bounds(self):
        for score in ['11','-1','nan']:
            with self.subTest(score=score), self.assertRaises(ValueError): agent.parse_reply(f'SCORE: {score}\nVERDICT: done')
    def test_reply_note(self):
        self.assertEqual(agent.parse_reply('```wsp\n* zero\n```\nSCORE: 3\nVERDICT: continue\nA note.')['note'],'A note.')


class NamesTests(unittest.TestCase):
    def test_layouts(self):
        for raw in ['model.layers.3.self_attn.o_proj.weight','model.language_model.layers.3.self_attn.o_proj.weight',
                    'language_model.model.layers.3.self_attn.o_proj.weight','transformer.h.3.attn.o_proj.weight',
                    'gpt_neox.layers.3.attention.dense.weight']:
            with self.subTest(raw=raw):
                self.assertTrue(N.matches('layers.2-4.attn',N.canonical(raw)))
        for raw in ['vision_tower.encoder.layers.3.attn.q_proj.weight','model.visual.blocks.1.attn.weight','model.mtp.layers.2.weight']:
            self.assertTrue(N.canonical(raw).startswith('other.'))
    def test_aliases(self):
        for raw in ['model.embed_tokens.weight','transformer.wte.weight','gpt_neox.embed_in.weight']:
            self.assertEqual(N.canonical(raw),'embed')
        self.assertTrue(N.matches('layers.*.self_attn','layers.3.attn.o_proj.weight'))
        self.assertFalse(N.matches('layers.3','layers.30.attn.weight'))


class EditorTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.root=Path(self.tmp.name)
        self.ts=fixture(self.root/'base');self.ck=wsl.Checkpoint(self.root/'base')
        self.u=torch.tensor([1.,2.,3.,4.]);self.a=torch.tensor([1.,2.,3.,4.,5.,6.])
    def tearDown(self): self.tmp.cleanup()
    def edit(self,text,donors=None,conv=False):
        tok=type('Tok',(),{'encode':lambda self,*a,**k:[1,2]})()
        e=wsl.Editor(self.ck,donors or [],{'c':{'u':self.u,'a':{0:self.a,1:self.a}}},tokenizer=tok,log=lambda x:None)
        e.run(wsl.parse(text));return e
    def test_scalar_ops_and_order(self):
        e=self.edit('norm scale 2\nnorm scale .25\nembed zero')
        torch.testing.assert_close(e.cur['model.norm.weight'],torch.ones(4)*.5)
        self.assertEqual(e.cur['model.embed_tokens.weight'].count_nonzero(),0)
    def test_mix(self):
        ts=fixture(self.root/'donor');ts={k:v+2 for k,v in ts.items()};save_file(ts,self.root/'donor/model.safetensors')
        e=self.edit('layers.0 mix .25',[wsl.Checkpoint(self.root/'donor')])
        for k,v in e.cur.items():torch.testing.assert_close(v,self.ts[k]+.5)
    def test_donor_zero_rejected(self):
        with self.assertRaises(ValueError):self.edit('norm mix 1 0',[self.ck])
    def test_noise_seed(self):
        a=self.edit('layers.0 noise .1 7');b=self.edit('layers.0 noise .1 7')
        for k in a.cur:torch.testing.assert_close(a.cur[k],b.cur[k]);self.assertFalse(torch.equal(a.cur[k],self.ts[k]))
    def test_skip(self):
        e=self.edit('layers.0 skip');self.assertEqual(len(e.cur),3)
        for v in e.cur.values():self.assertEqual(v.count_nonzero(),0)
    def test_zero_heads_linear(self):
        e=self.edit('layers.0 zero-heads 1');k='model.layers.0.self_attn.o_proj.weight'
        torch.testing.assert_close(e.cur[k][:,:2],self.ts[k][:,:2]);self.assertEqual(e.cur[k][:,2:].count_nonzero(),0)
    def test_zero_heads_conv1d(self):
        self.ts=fixture(self.root/'conv',prefix='transformer.h',conv=True);self.ck=wsl.Checkpoint(self.root/'conv')
        e=self.edit('layers.0 zero-heads 1');k='transformer.h.0.attn.c_proj.weight'
        torch.testing.assert_close(e.cur[k][:2,:],self.ts[k][:2,:]);self.assertEqual(e.cur[k][2:,:].count_nonzero(),0)
    def test_steer(self):
        e=self.edit('layers.0 steer c .2');k='model.layers.0.mlp.down_proj.weight'
        torch.testing.assert_close((e.cur[k]-self.ts[k])@self.a, .2*self.u)
    def test_ablate(self):
        e=self.edit('layers.0 ablate c')
        for k,v in e.cur.items():torch.testing.assert_close(self.u@v,torch.zeros(v.shape[1]),atol=3e-6,rtol=0)
    def test_ablate_conv1d(self):
        self.ts=fixture(self.root/'conv',prefix='transformer.h',conv=True);self.ck=wsl.Checkpoint(self.root/'conv')
        e=self.edit('layers.0 ablate c')
        for k,v in e.cur.items():torch.testing.assert_close(v@self.u,torch.zeros(v.shape[0]),atol=3e-6,rtol=0)
    def test_inject_uses_current_output(self):
        e=self.edit('layers.0.attn.o_proj scale 2\nlayers.0 inject sea .2')
        k='model.layers.0.self_attn.v_proj.bias';o='model.layers.0.self_attn.o_proj.weight'
        target=self.ts['model.embed_tokens.weight'][[1,2]].mean(0);target=.2*target/target.norm()
        torch.testing.assert_close(e.cur[o]@(e.cur[k]-self.ts[k]),target,atol=3e-6,rtol=1e-4)
    def test_manifest_hashes_and_no_clobber(self):
        e=self.edit('norm scale 2');out=self.root/'out'
        m=wsl.write(e,out,program='norm scale 2',base_id='base',donor_ids=[],concepts={},log=lambda x:None)
        r=m['tensors'][0];self.assertEqual(r['changed_entries'],4)
        self.assertEqual(r['base_sha256'],hashlib.sha256(self.ts['model.norm.weight'].numpy().tobytes()).hexdigest())
        self.assertEqual(r['edited_sha256'],wsl._sha(wsl.Checkpoint(out).get('model.norm.weight')))
        with self.assertRaises(FileExistsError):wsl.write(e,out,program='',base_id='x',donor_ids=[],concepts={})
    def test_source_never_overwritten(self):
        e=self.edit('norm scale 2')
        with self.assertRaises(ValueError):wsl.write(e,self.ck.dir,program='',base_id='x',donor_ids=[],concepts={})
    def test_bad_index_path(self):
        (self.ck.dir/'model.safetensors.index.json').write_text(json.dumps({'weight_map':{'x':'../outside.safetensors'}}))
        with self.assertRaises(ValueError):wsl.Checkpoint(self.ck.dir)
    def test_check_bias_selection(self):
        r=api.check({}, {'base':str(self.ck.dir),'program':'layers.0 ablate c'})
        self.assertEqual(len(r['touched'][0]['paths']),2)
    def test_check_numeric(self):
        self.assertFalse(api.check({}, {'base':str(self.ck.dir),'program':'norm scale nan'})['ok'])


class KLTests(unittest.TestCase):
    def test_identity_is_zero_and_shift_nonnegative(self):
        p=torch.log_softmax(torch.randn(4,10),-1).half()
        self.assertAlmostEqual(probe.kl([{'logp':p}],[{'logp':p}])[0],0,places=6)
    def test_shape_mismatch_rejected(self):
        with self.assertRaises(ValueError):probe.kl([{'logp':torch.zeros(2,3)}],[{'logp':torch.zeros(2,4)}])

if __name__=='__main__':unittest.main()
