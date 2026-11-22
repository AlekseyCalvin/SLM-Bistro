"""Exercise the real lightweight UI/worker protocol using a disposable local 0.08M model, no downloads.

Run the UI with private BISTRO_* test directories, then pass its --url and --root.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import time


def main():
    p=argparse.ArgumentParser();p.add_argument('--url',required=True);p.add_argument('--root',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True);p.add_argument('--train',action='store_true');a=p.parse_args()
    from gradio_client import Client
    c=Client(a.url,verbose=False);api=c.view_api(return_format='dict',print_info=False)['named_endpoints'];results=[]
    def call(name,**kwargs):
        endpoint=api['/'+name];names={v['parameter_name'] for v in endpoint['parameters']}
        if set(kwargs)-names:raise ValueError(f'{name}: unknown inputs {set(kwargs)-names}')
        values=[kwargs.get(v['parameter_name'],v.get('parameter_default')) for v in endpoint['parameters']]
        t=time.perf_counter();answer=c.predict(*values,api_name='/'+name)
        results.append({'action':name,'seconds':time.perf_counter()-t,'output':str(answer)[:1200]})
        a.out.parent.mkdir(parents=True,exist_ok=True);a.out.write_text(json.dumps(results,indent=2))
        print(name,round(results[-1]['seconds'],3),str(answer)[:240],flush=True)
        return answer
    model=str(a.root/'data/lms/tiny-fixture')
    def ask(text):
        call('on_user_submit',user_msg=text)
        return call('on_chat_generate',fallback_msg='',max_new=16,do_s=False,temp=.01,stops='')
    call('workspace_select',repo=model)
    call('settings_compute',train_dev='cpu',tools_dev='cpu',threads=4,preflight='fit')
    call('on_load_model',l_mode='torch · CPU',dt='float32')
    first=ask('hello world')
    assert 'MLX' not in str(first[1]),'A reply silently changed the selected torch runtime'
    data=call('conversation_dataset',method='SFT',fmt='JSONL',template='ChatML · Qwen / Hermes')
    assert '2 turns' in data[1]
    call('on_unload')
    data=call('conversation_dataset',method='CPT',fmt='CSV',template='Llama 3 · header tokens')
    assert '2 turns' in data[1],'Conversation disappeared across worker release'
    call('on_load_model',l_mode='torch · CPU',dt='float32',qt='dynamic_int4')
    call('on_clear');cpu4=ask('test model')
    cpu_decision=json.loads((a.root/'settings/quantization-deletion.json').read_text())
    call('quant_keep_original');call('on_unload')
    call('workspace_select',repo=cpu_decision['output'])
    call('on_load_model',l_mode='torch · CPU',dt='float32',qt='none')
    call('on_clear');cpu_reload=ask('test model')
    assert cpu4[0]==cpu_reload[0],'Portable dynamic INT4 reload changed greedy text'
    call('on_unload');call('workspace_select',repo=model)
    call('on_load_model',l_mode='MLX only',dt='float32',qt='mlx q4')
    call('on_clear')
    second=ask('test model')
    assert 'MLX' in str(second[1])
    decision=json.loads((a.root/'settings/quantization-deletion.json').read_text())
    assert decision['source']==model and Path(decision['output']).is_dir()
    call('quant_keep_original')
    call('on_unload')
    call('workspace_select',repo=decision['output'])
    call('on_load_model',l_mode='MLX only',dt='float32',qt='none')
    call('on_clear')
    reloaded=ask('test model')
    assert second[0]==reloaded[0],'Quantized save/reload changed greedy text'
    call('on_unload')
    if a.train:
        call('workspace_select',repo=model)
        rows='\n'.join(json.dumps({'messages':[{'role':'user','content':'hello'},{'role':'assistant','content':'hello world'}]}) for _ in range(8))
        call('run_cpu_training',source_type='Paste JSONL / Text',pasted_text=rows,max_samples=8,max_length=64,max_steps=2,
             grad_accum=1,batch_size=1,learning_rate=.001,lora_r=2,lora_alpha=4,target_modules_str='q_proj,v_proj',
             train_on_responses_only=False,optimizer_name='adamw',dtype_choice='float32',neftune_alpha=0,
             save_strategy='no',save_optimizer_state=False,run_name='workspace-fixture-adapter',push_to_hub=False)
        state=json.loads((a.root/'settings/workspace.json').read_text())
        assert state.get('adapter') and Path(state['adapter']).is_dir(),'Training did not select its adapter automatically'
        adapter_reply=ask('hello')
        assert 'LoRA' in str(adapter_reply[1]) or 'adapter' in str(adapter_reply[1]).lower(),'Selected adapter did not attach to chat'
        call('on_unload')
    import shutil
    source=a.root/'data/lms/delete-fixture'
    shutil.copytree(model,source,dirs_exist_ok=True)
    call('workspace_select',repo=str(source));call('on_load_model',l_mode='MLX only',dt='float32',qt='mlx q4')
    intent=json.loads((a.root/'settings/quantization-deletion.json').read_text());output=Path(intent['output'])
    call('quant_delete_original')
    assert not source.exists() and (output/'model.safetensors.index.json').is_file()
    print('Shared model, streaming, export, worker release, quantized reload and automatic adapter flow passed',flush=True)


if __name__=='__main__':main()
