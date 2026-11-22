"""Build-time export of the canonical interface; never invoked by native idle launch."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
from bistro_local.ui_host import snapshot

SUPPORTED = {'form','row','button','textbox','dropdown','slider','html','checkbox','accordion','number','markdown','column','code','group','radio','file','dataframe','timer','tabitem','state','checkboxgroup','tabs','chatbot','image','audio','video','gallery'}

def export(destination):
    source = snapshot()
    config = source['config']
    unknown = {c['type'] for c in config['components']} - SUPPORTED
    if unknown:
        raise ValueError('Unimplemented native components: '+', '.join(sorted(unknown)))
    components = []
    for c in config['components']:
        props = {k:v for k,v in c['props'].items() if k in {'value','label','type','variant','lines','show_label','info','interactive','minimum','maximum','step','choices','multiselect','allow_custom_value','visible','scale','min_width','elem_id','elem_classes','open','file_count','precision','placeholder'}}
        if props.get('type') == 'password': props['value'] = ''
        components.append({'id':c['id'],'type':c['type'],'props':props})
    # Course save/open handlers share long field banks. Store each bank once so
    # the native UI doesn't allocate a copy for each event listener.
    field_banks = {}
    functions = []
    for original in source['functions']:
        f={k:v for k,v in original.items() if k in {'id','name','backend','local','roles','names','inputs','outputs','mode_defaults','native_advisor'}}
        if original.get('course'):
            course=dict(original['course'])
            fields=course.pop('fields',None)
            if fields is not None:
                key=hashlib.sha256(json.dumps(fields,sort_keys=True,default=str).encode()).hexdigest()[:16]
                field_banks[key]=fields
                course['fields_ref']=key
            f['course']=course
        functions.append(f)
    payload = {'version':1, 'components':components, 'layout':config['layout'],
               'dependencies':[{k:v for k,v in d.items() if k in {'id','targets','inputs','outputs','backend_fn','js','cancels','trigger_after','trigger_only_on_success','trigger_only_on_failure','collects_event_data'}} for d in config['dependencies']], 'functions':functions,'course_field_banks':field_banks,
               'ui_tables':source['ui_tables'], 'qp_table':source['qp_table'], 'qp_groups':source['qp_groups'],
               'native_advisors':source['native_advisors']}
    # State lifetimes contain infinity; native JSON deliberately uses strict JSON.
    def finite(x):
        if isinstance(x,float) and not __import__('math').isfinite(x): return None
        if isinstance(x,dict): return {k:finite(v) for k,v in x.items()}
        if isinstance(x,list): return [finite(v) for v in x]
        return x
    target = Path(destination);target.parent.mkdir(parents=True,exist_ok=True)
    payload=finite(payload)
    target.write_text(json.dumps(payload,ensure_ascii=False,separators=(',',':')))
    # The lightweight client does not need advisor source or Course field banks.
    # Split its view into bounded files so decoding one large JSON object never
    # creates several live copies of every control at startup.
    native=target.parent/'native-schema';native.mkdir(exist_ok=True)
    def write(name,value):
        (native/name).write_text(json.dumps(value,ensure_ascii=False,separators=(',',':')))
    essential={'value','elem_id','elem_classes','visible','interactive','open'}
    core=[];details={}
    for component in payload['components']:
        props=component['props'];keep=essential | ({'label'} if component['type']=='tabitem' else set())
        core.append({'id':component['id'],'type':component['type'],'props':{k:v for k,v in props.items() if k in keep}})
        details.setdefault(component['id']//100,[]).append({'id':component['id'],'props':{k:v for k,v in props.items() if k not in keep}})
    for chunk,items in details.items():write(f'detail-{chunk:03}.json',items)
    manifest={'component_files':[],'function_files':[],'dependency_files':[]}
    for key,items,size in (('component_files',core,200),('function_files',payload['functions'],100),('dependency_files',payload['dependencies'],100)):
        for i in range(0,len(items),size):
            name=f'{key}-{i//size:03}.json';write(name,items[i:i+size]);manifest[key].append(name)
    for key in ('layout','ui_tables','qp_table','qp_groups'):write(key+'.json',payload[key])
    from bistro_local import paths
    catalog=paths.SETTINGS_DIR/'model-catalog.json'
    try:models=json.loads(catalog.read_text()).get('models',[])
    except (OSError,ValueError):models=[]
    write('catalog.json',models)
    write('manifest.json',manifest)
    print(f'{len(components)} components; {len(payload["functions"])} handlers; {target.stat().st_size} bytes')

if __name__ == '__main__':
    p=argparse.ArgumentParser();p.add_argument('destination');export(p.parse_args().destination)
