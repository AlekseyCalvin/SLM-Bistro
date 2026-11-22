"""Exercise native controls with isolated settings; no model download or user data."""
from __future__ import annotations
import json,os,subprocess,tempfile
from pathlib import Path


def main():
    repo=Path(__file__).resolve().parents[2]
    app=repo/'local_mlx/desktop/native/build/SLM Bistro Native.app'
    schema=json.loads((app/'Contents/Resources/interface.json').read_text())
    components={c['id']:c for c in schema['components']}
    def field(label):return next(c['id'] for c in components.values() if c['props'].get('label')==label)
    def function(name):return next(f['id'] for f in schema['functions'] if f.get('name')==name)
    def v(mapping):return {str(field(k)):x for k,x in mapping.items()}
    preset=field('SAE Preset');preset_value=components[preset]['props']['choices'][1][1]
    preset_action=next(f['id'] for f in schema['functions'] if f.get('name')=='on_preset' and f['inputs']==[preset])
    expected=next(value for key,value in schema['ui_tables'][str(preset_action)].items() if json.loads(key)==preset_value)
    trainer=function('on_trainer_type_change');quant=function('on_plan_changed')
    advice=next(f['id'] for f in schema['functions'] if (f.get('native_advisor') or {}).get('group')=='bistro' and f['native_advisor']['changed']=='num_beams')
    quant_out=next(f['outputs'] for f in schema['functions'] if f['id']==quant)
    trainer_out=next(f['outputs'] for f in schema['functions'] if f['id']==trainer)
    with tempfile.TemporaryDirectory(prefix='bistro-native-controls-') as tmp:
        root=Path(tmp);settings=root/'settings';report=root/'report.json'
        steps=[
            {'values':{'5':'off',str(preset):preset_value},'action':preset_action,'inspect':[606,608,611]},
            {'values':v({'Training Method':'DPO','Hub Dataset ID or Local Path':'custom/poems','Learning Rate':0.000123}) | {'384':'custom-model'},'action':trainer,'inspect':[389,384,480,trainer_out[0]]},
            {'values':v({'Use this plan instead of On-Load Quantization':True,'Activations (all quantized Linears)':'auto','Attention projections':'int4'}),'action':quant,'inspect':quant_out},
            {'values':{'5':'auto'} | v({'Num Beams':4,'Sample (do_sample)':True,'No-Repeat N-Gram':0}),'action':advice,'wait':2,'inspect':[80,87]},
            {'wait':2}]
        plan=root/'plan.json';plan.write_text(json.dumps({'steps':steps,'report':str(report),'quit':True}))
        config=root/'launcher.json';config.write_text(json.dumps({'python':str(repo/'local_mlx/.venv/bin/python'),'source':str(repo),'env':{'BISTRO_SETTINGS_DIR':str(settings),'BISTRO_LOCAL_ROOT':str(root/'library'),'BISTRO_FAST_DIR':str(root/'fast'),'HF_HUB_OFFLINE':'1','HF_DATASETS_OFFLINE':'1'}}))
        env=dict(os.environ,BISTRO_NATIVE_TEST_PLAN=str(plan),BISTRO_LAUNCHER_CONFIG=str(config),BISTRO_SETTINGS_DIR=str(settings),BISTRO_NATIVE_LOG=str(root/'native.log'))
        result=subprocess.run([str(app/'Contents/MacOS/BistroNative')],env=env,capture_output=True,text=True,timeout=50,check=True)
        samples=json.loads(report.read_text())['samples']
        for output,value in zip([606,608,611],expected):
            wanted=value.get('value') if isinstance(value,dict) and value.get('__type__')=='update' else value
            if wanted is not None:assert samples[0]['values'][str(output)]==wanted,(samples[0],expected)
        assert samples[1]['values']['389']=='custom/poems'
        assert samples[1]['values']['384']=='custom-model'
        assert samples[1]['values']['480']==0.000123
        assert samples[1]['properties'][str(trainer_out[0])]['headers'][:2]==['#','prompt (shared context / history)']
        assert json.loads(samples[2]['values'][str(quant_out[0])].removeprefix('plan:'))['attention']=='int4',samples[2]
        assert samples[3]['values']['80'] is False and samples[3]['values']['87']==2,samples[3]
        assert not samples[-1]['worker'] and not samples[-1]['helper'] and not samples[-1]['helper_pending'],samples[-1]
        assert all(not s['status'] for s in samples),samples
        print('Native presets, custom training values, quantization plan, advisor and helper exit passed')


if __name__=='__main__':main()
