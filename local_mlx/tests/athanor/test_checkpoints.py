import hashlib,json,tempfile,unittest
from pathlib import Path
import torch
from safetensors.torch import save_file
from bistro_local.merge import wsl,api
from test_core import fixture

class Checkpoints(unittest.TestCase):
    def setUp(self):self.tmp=tempfile.TemporaryDirectory();self.root=Path(self.tmp.name)
    def tearDown(self):self.tmp.cleanup()
    def test_indexed_shards_preserve_untouched_bytes(self):
        base=self.root/'base';base.mkdir();a='model.layers.0.self_attn.o_proj.weight';b='model.layers.1.mlp.down_proj.weight'
        save_file({a:torch.randn(4,4)},base/'model-00001-of-00002.safetensors')
        save_file({b:torch.randn(4,8)},base/'model-00002-of-00002.safetensors')
        index={'metadata':{'total_size':192},'weight_map':{a:'model-00001-of-00002.safetensors',b:'model-00002-of-00002.safetensors'}}
        (base/'model.safetensors.index.json').write_text(json.dumps(index));(base/'._junk.safetensors').write_bytes(b'ignored')
        ck=wsl.Checkpoint(base);ed=wsl.Editor(ck,[],{},log=lambda x:None);ed.run(wsl.parse('layers.0 scale .5'))
        out=self.root/'out';wsl.write(ed,out,program='layers.0 scale .5',base_id='x',donor_ids=[],concepts={},log=lambda x:None)
        self.assertEqual((base/index['weight_map'][b]).read_bytes(),(out/index['weight_map'][b]).read_bytes())
        self.assertEqual(json.loads((out/'model.safetensors.index.json').read_text()),index)
        self.assertEqual(len(wsl.Checkpoint(out).where),2);self.assertFalse((out/'._junk.safetensors').exists())
    def test_bf16_and_fp16_manifest_counts_stored_bits(self):
        for dtype in (torch.float16,torch.bfloat16):
            with self.subTest(dtype=dtype):
                base=self.root/str(dtype);base.mkdir();t=torch.tensor([1.,0.,-0.,2.],dtype=dtype);save_file({'model.norm.weight':t},base/'model.safetensors')
                ed=wsl.Editor(wsl.Checkpoint(base),[],{},log=lambda x:None);ed.run(wsl.parse('norm scale 1.00001'))
                m=wsl.write(ed,self.root/(str(dtype)+'-out'),program='',base_id='x',donor_ids=[],concepts={},log=lambda x:None)
                self.assertEqual(m['changed_entries_total'],0);self.assertEqual(m['tensors'][0]['base_sha256'],m['tensors'][0]['edited_sha256'])
    def test_failed_write_removes_only_its_partial(self):
        fixture(self.root/'base');ed=wsl.Editor(wsl.Checkpoint(self.root/'base'),[],{},log=lambda x:None)
        ed.run(wsl.parse('norm scale 2'));ed.cur['model.norm.weight'][0]=float('nan')
        with self.assertRaises(ValueError):wsl.write(ed,self.root/'out',program='',base_id='x',donor_ids=[],concepts={},log=lambda x:None)
        self.assertFalse((self.root/'out').exists());self.assertFalse((self.root/'out.partial').exists());self.assertTrue((self.root/'base').exists())
    def test_quantized_edit_refused(self):
        base=self.root/'q';base.mkdir();save_file({'model.norm.weight':torch.ones(4,dtype=torch.int8)},base/'model.safetensors')
        ed=wsl.Editor(wsl.Checkpoint(base),[],{},log=lambda x:None)
        with self.assertRaisesRegex(ValueError,'float weights'):ed.run(wsl.parse('norm zero'))
    def test_duplicate_shards_refused(self):
        base=self.root/'dupe';base.mkdir()
        for f in ('a','b'):save_file({'model.norm.weight':torch.ones(4)},base/(f+'.safetensors'))
        with self.assertRaises(ValueError):wsl.Checkpoint(base)
    def test_quantized_donor_is_not_mixed_as_float_codes(self):
        fixture(self.root/'base');donor=self.root/'donor';donor.mkdir()
        save_file({'model.norm.weight':torch.ones(4,dtype=torch.int8)},donor/'model.safetensors')
        ed=wsl.Editor(wsl.Checkpoint(self.root/'base'),[wsl.Checkpoint(donor)],{},log=lambda x:None)
        with self.assertRaisesRegex(ValueError,'donor tensor.*float weights'):ed.run(wsl.parse('norm mix .5'))
    def test_checkpoint_layout_selectors(self):
        for prefix in ('model.layers','model.language_model.layers','language_model.model.layers','transformer.h','gpt_neox.layers'):
            base=self.root/prefix;fixture(base,prefix=prefix);ck=wsl.Checkpoint(base)
            self.assertEqual(len(ck.select('layers.0-1.attn')),4)
            self.assertEqual(len(ck.select('layers.0-0.mlp')),2)
    def test_out_of_range_head_check(self):
        fixture(self.root/'base');r=api.check({}, {'base':str(self.root/'base'),'program':'layers.0 zero-heads 99'})
        self.assertFalse(r['ok'])
    def test_inject_preview_matches_actual_layer_scope(self):
        fixture(self.root/'base');r=api.check({}, {'base':str(self.root/'base'),'program':'layers.0.attn.o_proj inject sea .1'})
        self.assertTrue(r['ok']);self.assertEqual(r['touched'][0]['paths'],['layers.0.attn.v_proj.bias'])

if __name__=='__main__':unittest.main()
