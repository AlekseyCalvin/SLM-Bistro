"""Check saved workspace, Course and live library restoration in an isolated app."""
from __future__ import annotations
import json,os,subprocess,tempfile,time
from pathlib import Path


def main():
    repo=Path(__file__).resolve().parents[2];app=repo/'local_mlx/desktop/native/build/SLM Bistro Native.app'
    schema=json.loads((app/'Contents/Resources/interface.json').read_text());components={c['id']:c for c in schema['components']}
    def field(label):return next(c['id'] for c in components.values() if c['props'].get('label')==label)
    resume=next(f for f in schema['functions'] if (f.get('course') or {}).get('op')=='resume')
    bank=schema['course_field_banks'][resume['course']['fields_ref']]
    temperature=next(f for f in bank if f['module']=='bistro' and f['key']=='Temperature')
    loader=next(f for f in schema['functions'] if f.get('name')=='on_load_model')
    runtime=dict(zip(loader['names'],loader['inputs']))
    with tempfile.TemporaryDirectory(prefix='bistro-native-restore-') as temp:
        root=Path(temp);settings=root/'settings'
        env=dict(os.environ,BISTRO_SETTINGS_DIR=str(settings),BISTRO_LOCAL_ROOT=str(root/'library'),BISTRO_FAST_DIR=str(root/'fast'),BISTRO_NATIVE_LOG=str(root/'native.log'),HF_HUB_OFFLINE='1',HF_DATASETS_OFFLINE='1')
        os.environ.update({k:env[k] for k in ('BISTRO_SETTINGS_DIR','BISTRO_LOCAL_ROOT','BISTRO_FAST_DIR')})
        from bistro_local import projects,workspace,statefiles,paths
        workspace.add('fixture/model',name='Fixture model');workspace.select('fixture/model');workspace.set_runtime('float32','none','torch · CPU','eager','none',1)
        course=projects.create('Restore fixture',root/'courses');projects.save(modules={'bistro':{'Temperature':0.73}},workspace=workspace.active())
        marker=root/'update';report=root/'report.json';menu=field('Menu');chooser=next(c['id'] for c in components.values() if c['props'].get('elem_id')=='nx-course-chooser')
        inspect=[menu,chooser,temperature['id'],runtime['dt']]
        steps=[{'wait':3,'inspect':inspect},{'marker':str(marker),'wait':4,'inspect':inspect},{'wait':2}]
        (root/'plan.json').write_text(json.dumps({'steps':steps,'report':str(report),'quit':True}))
        (root/'launcher.json').write_text(json.dumps({'python':str(repo/'local_mlx/.venv/bin/python'),'source':str(repo),'env':{k:env[k] for k in ('BISTRO_SETTINGS_DIR','BISTRO_LOCAL_ROOT','BISTRO_FAST_DIR','HF_HUB_OFFLINE','HF_DATASETS_OFFLINE')}}))
        env.update(BISTRO_NATIVE_TEST_PLAN=str(root/'plan.json'),BISTRO_LAUNCHER_CONFIG=str(root/'launcher.json'))
        process=subprocess.Popen([str(app/'Contents/MacOS/BistroNative')],env=env,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True)
        try:
            deadline=time.monotonic()+20
            while not marker.exists() and process.poll() is None and time.monotonic()<deadline:time.sleep(.1)
            if not marker.exists():raise RuntimeError('native app did not reach the live-update step')
            workspace.add('fixture/second',name='Added while open')
            out,err=process.communicate(timeout=25)
            if process.returncode:raise RuntimeError(err)
        finally:
            if process.poll() is None:process.terminate();process.wait(timeout=8)
        samples=json.loads(report.read_text())['samples'];first,updated=samples[:2]
        assert first['values'][str(menu)]=='fixture/model',first
        assert first['values'][str(chooser)]==course['id'],first
        assert first['values'][str(temperature['id'])]==0.73,first
        assert first['values'][str(runtime['dt'])]=='float32',first
        assert ['Added while open','fixture/second'] in updated['properties'][str(menu)]['choices'],updated
        assert not samples[-1]['worker'] and not samples[-1]['helper'] and not samples[-1]['helper_pending'],samples[-1]
        assert all(not s['status'] for s in samples),samples
        print('Saved workspace, runtime, Course controls and live library updates passed')


if __name__=='__main__':main()
