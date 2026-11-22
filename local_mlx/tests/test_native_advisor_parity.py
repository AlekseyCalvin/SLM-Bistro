"""Compare native light advisor results with the installed UI's actual rules."""
from __future__ import annotations
import inspect
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
SCHEMA = ROOT/'local_mlx/desktop/native/build/SLM Bistro Native.app/Contents/Resources/interface.json'


def probe():
    from bistro_local.app_backend import create_demo
    with SCHEMA.open(encoding='utf-8') as f:payload=json.load(f)
    components={x['id']:x for x in payload['components']}
    demo=create_demo()
    env=dict(os.environ,BISTRO_NATIVE_SCHEMA=str(SCHEMA),PYTHONPATH=str(ROOT/'local_mlx')+':'+str(ROOT))
    helper=subprocess.Popen([sys.executable,'-S','-B','-u','-m','bistro_local.native_advisor'],
                            env=env,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True)
    count=0;groups=set()
    def normalized(value):
        if isinstance(value,str):return re.sub(r'data-t="[^"]+"','data-t="TIME"',value)
        if isinstance(value,list):return [normalized(x) for x in value]
        if isinstance(value,dict):return {k:normalized(v) for k,v in value.items()}
        return value
    try:
        for meta in payload['functions']:
            advisory=meta.get('native_advisor')
            if not advisory:continue
            bf=demo.fns[meta['id']]
            assert bf.name==meta['name'] and len(bf.inputs)==len(meta['inputs'])
            fn=inspect.unwrap(bf.fn)
            args=[components[i]['props'].get('value') for i in meta['inputs']]
            group=payload['native_advisors'][advisory['group']]
            changed=advisory['changed']
            candidates=[None]
            if changed in group['keys']:
                i=group['keys'].index(changed)+1
                props=components[meta['inputs'][i]]['props']; value=args[i]
                choices=props.get('choices') or []
                if choices:
                    candidates=[c[1] if isinstance(c,list) and len(c)>1 else c for c in choices]
                    if len(candidates)>8:candidates=candidates[:4]+candidates[-4:]
                elif isinstance(value,bool):candidates=[False,True]
                elif isinstance(value,(float,int)):
                    candidates=[value,props.get('minimum',0),props.get('maximum',value)]
                else:candidates=[value,'','example']
            for mode in ('advise','auto'):
                for candidate in candidates:
                    inputs=list(args);inputs[0]=mode
                    if changed in group['keys']:inputs[group['keys'].index(changed)+1]=candidate
                    # Exercise exactly the callback and state seen by the original Gradio UI.
                    expected=fn(*inputs)
                    req={'id':str(count),'action':meta['id'],'values':inputs}
                    helper.stdin.write(json.dumps(req,ensure_ascii=False,default=str)+'\n');helper.stdin.flush()
                    line=helper.stdout.readline()
                    if not line:raise AssertionError('Advisor exited: '+helper.stderr.read())
                    result=json.loads(line)
                    if result.get('error'):raise AssertionError((req,result))
                    if normalized(result['data'])!=normalized(expected):
                        raise AssertionError({'group':advisory['group'],'changed':changed,'candidate':candidate,
                                              'mode':mode,'expected':normalized(expected),'actual':normalized(result['data'])})
                    count+=1;groups.add(advisory['group'])
    finally:
        helper.stdin.close();helper.wait(timeout=10);helper.stdout.close();helper.stderr.close()
    print(f'{count} native advisor comparisons across {len(groups)} groups passed')


class NativeAdvisorParityTests(unittest.TestCase):
    def test_rules_match_original_for_available_control_choices(self):
        with tempfile.TemporaryDirectory(prefix='bistro-advisor-test-') as tmp:
            env=dict(os.environ,BISTRO_SETTINGS_DIR=tmp+'/settings',BISTRO_LOCAL_ROOT=tmp+'/data',
                     HF_HUB_OFFLINE='1',BISTRO_UI_BUILD='1')
            result=subprocess.run([sys.executable,__file__,'--probe'],cwd=ROOT,env=env,capture_output=True,text=True,timeout=90)
            self.assertEqual(result.returncode,0,result.stdout+'\n'+result.stderr)
            self.assertIn('native advisor comparisons across 11 groups passed',result.stdout)
            print(result.stdout.strip())


if __name__=='__main__':
    if '--probe' in sys.argv:probe()
    else:unittest.main()
