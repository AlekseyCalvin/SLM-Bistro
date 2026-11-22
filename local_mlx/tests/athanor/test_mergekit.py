import copy
import unittest
from mergekit.config import MergeConfiguration
from mergekit.merge_methods import registry
from bistro_local.merge import mk

class ConfigTests(unittest.TestCase):
    def spec(self, m):
        count=max(m['min_inputs'], (m.get('min_non_base') or 0)+int(m['base']=='required'),2)
        if m['max_inputs']:count=min(count,m['max_inputs'])
        s={'method':m['id'],'models':[{'model':f'org/model-{i}','parameters':{}} for i in range(count)],'parameters':{},'dtype':'float32'}
        if m['base']=='required':s['base_model']=s['models'][0]['model']
        for p in m['parameters']:
            if not p['required']:continue
            value=.5
            if p['scope']=='once':s['parameters'][p['name']]=value
            else:
                for row in s['models']:
                    if p['scope'].endswith('(not the base)') and row['model']==s.get('base_model'):continue
                    row['parameters'][p['name']]=value
        if m['id']=='passthrough':s['slices']=[{'model':'org/a','from':0,'to':2},{'model':'org/b','from':2,'to':4}]
        return s
    def test_every_catalogued_method(self):
        cat=mk.catalog();self.assertEqual(len(cat),len(registry.registered_methods()))
        for m in cat:
            with self.subTest(method=m['id']):
                spec=self.spec(m);before=copy.deepcopy(spec);cfg=mk.config(spec)
                MergeConfiguration.model_validate(cfg);self.assertEqual(spec,before)
                self.assertEqual(cfg['merge_method'],m['id'])
        print(f'PASS MergeKit configs {len(cat)}/{len(cat)} methods')
    def test_gradients_tokenizer_and_base_append(self):
        cfg=mk.config({'method':'slerp','base_model':'org/a','models':[{'model':'org/b'}],
                       'parameters':{'t':[0.,.5,1.]},'tokenizer_source':'base','dtype':'float16'})
        self.assertEqual(len(cfg['models']),2);self.assertEqual(cfg['parameters']['t'],[0.,.5,1.]);self.assertEqual(cfg['tokenizer_source'],'base')
    def test_conditional(self):
        cfg=mk.config({'method':'linear','models':[{'model':'org/a','parameters':{'weight':[{'filter':'mlp','value':[.1,.9]},{'value':.5}]}}]})
        self.assertIsInstance(cfg['models'][0]['parameters']['weight'],list)
    def test_passthrough_scale_and_integer_ranges(self):
        cfg=mk.config({'method':'passthrough','slices':[{'model':'org/a','from':0,'to':2,'parameters':{'scale':[.5,1.]}}]})
        self.assertEqual(cfg['slices'][0]['sources'][0]['parameters']['scale'],[.5,1.])
        with self.assertRaises(ValueError):mk.config({'method':'passthrough','slices':[{'model':'org/a','from':.5,'to':2}]})
    def test_reject_bad_contracts(self):
        for spec in [
            {'method':'nonesuch','models':[{'model':'org/a'}]},
            {'method':'linear','models':[{'model':'org/a'}]},
            {'method':'linear','models':[{'model':'org/a','parameters':{'weight':1}},{'model':'org/a','parameters':{'weight':1}}]},
            {'method':'slerp','models':[{'model':'org/a'},{'model':'org/b'}],'parameters':{'t':.5}},
            {'method':'slerp','base_model':'org/a','models':[{'model':'org/b'},{'model':'org/c'}],'parameters':{'t':.5}},
            {'method':'linear','models':[{'model':'org/a','parameters':{'weight':float('nan')}}]},
            {'method':'linear','models':[{'model':'org/a','parameters':{'weight':1,'typo':2}}]},
            {'method':'passthrough','slices':[{'model':'org/a','from':3,'to':1}]},
            {'method':'linear','models':[{'model':'org/a','parameters':{'weight':[]}}]},
        ]:
            with self.subTest(spec=spec),self.assertRaises((ValueError,RuntimeError)):mk.config(spec)

if __name__=='__main__':unittest.main()
