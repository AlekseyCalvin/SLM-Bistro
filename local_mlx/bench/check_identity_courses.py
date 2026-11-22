"""Validate the shared Course/worker protocol with a generated tiny model; no model downloads or uploads.

Create the fixture with create_workspace_fixture.py, start a private UI, then pass --url and --root.
"""
from __future__ import annotations
import argparse,json,time
from pathlib import Path


def main():
    p=argparse.ArgumentParser();p.add_argument('--url',required=True);p.add_argument('--root',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    from gradio_client import Client
    client=Client(a.url,verbose=False);api=client.view_api(return_format='dict',print_info=False)['named_endpoints'];rows=[]
    def call(name,*args,**kw):
        parameters=api['/'+name]['parameters']
        if not args:args=[kw.get(v['parameter_name'],v.get('parameter_default')) for v in parameters]
        t=time.perf_counter();out=client.predict(*args,api_name='/'+name)
        rows.append({'action':name,'seconds':round(time.perf_counter()-t,4),'output':str(out)[:1200]});a.out.parent.mkdir(parents=True,exist_ok=True);a.out.write_text(json.dumps(rows,ensure_ascii=False,indent=2))
        print(name,rows[-1]['seconds'],str(out)[:200],flush=True);return out
    model=str(a.root/'data/lms/tiny-fixture')
    defaults=[p.get('parameter_default') for p in api['/course_create']['parameters']]
    defaults[:3]=['Protocol validation',str(a.root/'data/courses'),True]
    call('course_create',*defaults)
    call('workspace_select',repo=model)
    call('settings_compute',train_dev='cpu',tools_dev='cpu',threads=4,preflight='fit')
    call('on_load_model',l_mode='torch · CPU',dt='float32')
    def ask(text):
        call('on_user_submit',user_msg=text)
        return call('on_chat_generate',fallback_msg='',max_new=8,do_s=False,temp=.01,stops='')
    ask('hello world')
    pasted='\n'.join(json.dumps({'messages':[{'role':'user','content':'hello'},{'role':'assistant','content':'hello world'}]}) for _ in range(8))
    call('run_cpu_training',source_type='Paste JSONL / Text',pasted_text=pasted,max_samples=8,max_length=64,max_steps=2,
         grad_accum=1,batch_size=1,learning_rate=.001,lora_r=2,lora_alpha=4,target_modules_str='q_proj,v_proj',
         train_on_responses_only=False,optimizer_name='adamw',dtype_choice='float32',neftune_alpha=0,
         save_strategy='steps',save_steps=1,save_optimizer_state=False,run_name='course-validation-adapter',push_to_hub=False)
    state=json.loads((a.root/'settings/workspace.json').read_text());assert state.get('adapter') and Path(state['adapter']).is_dir()
    ask('test model');call('on_unload')
    registry=json.loads((a.root/'settings/course-library.json').read_text());cid=registry['active'];file=Path(registry['courses'][cid]['folder'])/'course.json'
    course=json.loads(file.read_text());assert {'bistro','atelier'}<=set(course['modules']),set(course['modules'])
    assert any(x['kind']=='checkpoint' for x in course['artifacts']),course['artifacts']
    assert any(x['kind']=='adapter' for x in course['artifacts']),course['artifacts']
    groups=[x for x in course['activities'] if x.get('kind')=='conversation'];assert len(groups)==1,len(groups)
    assert course['options']['backup'] is False and course['options']['checkpoint_backup'] is False
    call('course_configure',True,True,False,15,'JSONL','',False,model,'cpu',False,False)
    call('course_build_embeddings')
    embedded=json.loads(file.read_text())['embeddings'];assert embedded['dimensions']==64;assert embedded['model']==model
    call('course_semantic_search',query='hello');call('course_use_context')
    ask('hello');call('on_unload')
    final=json.loads(file.read_text());assert final['options']['use_in_chat'] and final['pinned_context']
    print('PASS: one Course contains chat, training, checkpoints and adapters; actual 64-dimensional embeddings survive worker release and feed later chat.',flush=True)

if __name__=='__main__':main()
