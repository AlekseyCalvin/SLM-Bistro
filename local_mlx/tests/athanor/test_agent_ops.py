import json
import os
import subprocess
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch
import torch
from bistro_local.merge import agent, api, jobs, probe, wsl
from bistro_local import ops, agent_link, paths
from test_core import fixture

class AgentTests(unittest.TestCase):
    def test_scripted_loop_keeps_best_and_ignores_score_after_failure(self):
        with tempfile.TemporaryDirectory(prefix='r9be-agent-') as temp:
            root=Path(temp);fixture(root/'base');events=[];asked=[]
            class Emit:
                def __call__(self,kind,**kw):events.append({'kind':kind,**kw})
                def log(self,text):pass
            replies=iter(['```wsp\nnorm scale 2\n```\nSCORE: 0\nVERDICT: continue',
                          '```wsp\nlayers.999 zero\n```\nSCORE: 2\nVERDICT: continue',
                          '```wsp\nnorm scale 1.1\n```\nSCORE: 10\nVERDICT: continue',
                          'SCORE: 8\nVERDICT: done'])
            def ask(model,msgs):asked.append(json.loads(json.dumps(msgs)));return next(replies)
            def prompts(m,t,prompts,**kw):return [{'prompt':p,'text':'base','logp':torch.zeros(2,5)} for p in prompts]
            def compare(*a,**kw):return {'rows':[{'set':'goal','prompt':'a','base':'base','text':'edited','kl':.1}], 'kl_goal':.1,'kl_keep':.1},None
            spec={'kind':'agent','name':'best','base':str(root/'base'),'goal':'a','llm':'scripted:test','goal_prompts':['a'],'rounds':4}
            with patch.object(jobs,'ROOT',root/'work'),patch.object(jobs,'_out',lambda name:root/name),patch.object(probe,'load',return_value=(object(),object())),patch.object(probe,'free'),patch.object(probe,'run_prompts',side_effect=prompts),patch.object(jobs,'_compare',side_effect=compare),patch.object(agent,'ask',side_effect=AssertionError('A provider must never be called')):
                jobs.run_agent(spec,Emit(),ask=ask)
            artifact=next(e for e in events if e['kind']=='artifact');self.assertEqual(artifact['round'],3)
            self.assertEqual(artifact['program'],'norm scale 1.1');self.assertEqual(len(asked),4)
            scores=[(e['n'],e['score']) for e in events if e['kind']=='round' and 'score' in e]
            self.assertEqual(scores,[(1,2.),(3,8.)])
            torch.testing.assert_close(wsl.Checkpoint(root/'best').get('model.norm.weight'),torch.ones(4)*1.1)
            self.assertIn('FAILED',asked[2][-1]['content']);self.assertFalse((root/'work/.scratch'/Path.cwd().name).exists())
            print('PASS scripted ATHANOR loop: failed attempt feedback, scores 2/8, round 3 kept; no provider')

class OpsTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory(prefix='r9be-ops-');self.root=Path(self.temp.name);fixture(self.root/'grant/base')
        self.patches=[patch.object(ops,'CONFIG',self.root/'ops.json'),patch.object(ops,'LOG',self.root/'log.jsonl'),
                      patch.object(paths,'folder',lambda kind:self.root/kind),patch.object(paths,'ADAPTERS',self.root/'adapters'),
                      patch.object(agent_link,'_HOST',types.SimpleNamespace(ROUTES=api.ROUTES,STATE={'ready':True}))]
        for p in self.patches:p.start()
        ops.set_config({'level':'observe','folders':[{'path':str(self.root/'grant'),'write':False}]})
    def tearDown(self):
        for p in reversed(self.patches):p.stop()
        self.temp.cleanup()
    def test_named_ops_and_observe(self):
        self.assertTrue(ops.athanor_check('/work/base','norm scale 2')['ok'])
        self.assertEqual(len(ops.athanor_map('/work/base')['tensors']),10)
        for name in ('catalog','map','check','plan','start','job','history','stop'):
            self.assertIn('athanor_'+name,ops._FUNCS)
        with self.assertRaises(PermissionError):ops.athanor_start({'kind':'edit','name':'x','base':'/work/base','program':'norm zero'})
    def test_donors_cannot_escape_mounts(self):
        for key in ('base','donors'):
            value=['/etc/passwd'] if key=='donors' else '/etc/passwd'
            with self.assertRaises(PermissionError):ops.map_paths({key:value})
        self.assertEqual(ops.map_paths({'donors':['/work/base']})['donors'],[str((self.root/'grant/base').resolve())])
    def test_agent_requires_spend_before_start(self):
        ops.set_config({'level':'operate'})
        with patch.object(jobs,'start',side_effect=AssertionError('must not start')):
            with self.assertRaises(PermissionError):ops.athanor_start({'kind':'agent','base':'/work/base','name':'x'})
    def test_host_import_is_framework_free(self):
        env={**os.environ,'BISTRO_SETTINGS_DIR':str(self.root/'settings'),'BISTRO_LOCAL_ROOT':str(self.root/'data')}
        code='import sys;from bistro_local.merge import api,jobs,wsl;assert not any(m in sys.modules for m in ("torch","mlx.core","mergekit"));print("PASS ATHANOR host imports stay framework-free")'
        p=subprocess.run([sys.executable,'-B','-c',code],env=env,capture_output=True,text=True)
        self.assertEqual(p.returncode,0,p.stderr);print(p.stdout.strip())


class ApiTests(unittest.TestCase):
    def test_existing_output_is_user_input_error(self):
        with patch.object(jobs,'start',side_effect=FileExistsError('Choose a new output name')):
            with self.assertRaisesRegex(ValueError,'new output name'):api.start({}, {'kind':'edit'})
    def test_corrupt_catalog_cache_recovers(self):
        with tempfile.TemporaryDirectory() as temp,patch.object(paths,'SETTINGS_DIR',Path(temp)),patch.object(api,'_CAT',None):
            (Path(temp)/'athanor-catalog.json').write_text('{broken')
            with patch('importlib.metadata.version',return_value='fixture'),patch.object(subprocess,'run',return_value=types.SimpleNamespace(returncode=0,stdout='[]\n',stderr='')):
                cat=api.catalog({},{});self.assertEqual(cat['methods'],[])
                self.assertEqual(json.loads((Path(temp)/'athanor-catalog.json').read_text())['schema'],2)
    def test_invalid_program_type_and_base(self):
        self.assertFalse(api.check({}, {'program':{'rule':'zero'}})['ok'])
        with self.assertRaises(ValueError):api.map({}, {'base':42})

if __name__=='__main__':unittest.main()
