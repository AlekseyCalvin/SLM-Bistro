"""Sample a native app and its child processes during an isolated tiny-model load.

The model and all settings live in a temporary directory. The output directory
contains the receipt, vmmap and heap summaries; no existing app is touched.
"""
from __future__ import annotations
import argparse,json,os,subprocess,tempfile,time
from pathlib import Path

MODEL = r'''
import sys,torch
from transformers import GPT2Config,GPT2LMHeadModel,PreTrainedTokenizerFast
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
p=sys.argv[1];t=Tokenizer(WordLevel({'<pad>':0,'<unk>':1,'<eos>':2,'hello':3},unk_token='<unk>'));t.pre_tokenizer=Whitespace()
PreTrainedTokenizerFast(tokenizer_object=t,pad_token='<pad>',unk_token='<unk>',eos_token='<eos>').save_pretrained(p)
GPT2LMHeadModel(GPT2Config(vocab_size=4,n_layer=6,n_head=4,n_embd=256,n_positions=1024)).save_pretrained(p,safe_serialization=True)
'''


def main():
    parser=argparse.ArgumentParser();parser.add_argument('output',type=Path);args=parser.parse_args()
    repo=Path(__file__).resolve().parents[2];python=repo/'local_mlx/.venv/bin/python'
    app=repo/'local_mlx/desktop/native/build/SLM Bistro Native.app';schema=json.loads((app/'Contents/Resources/interface.json').read_text())
    components={c['id']:c for c in schema['components']}
    def field(label):return next(c['id'] for c in components.values() if c['props'].get('label')==label)
    def function(name):return next(f['id'] for f in schema['functions'] if f.get('name')==name)
    def values(items):return {str(field(k)):v for k,v in items.items()}
    output=args.output.resolve();output.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='bistro-native-memory-') as temp:
        root=Path(temp);settings=root/'settings';model=root/'model';model.mkdir()
        env=dict(os.environ,BISTRO_SETTINGS_DIR=str(settings),BISTRO_LOCAL_ROOT=str(root/'library'),BISTRO_FAST_DIR=str(root/'fast'),BISTRO_NATIVE_LOG=str(root/'native.log'),HF_HUB_OFFLINE='1',HF_DATASETS_OFFLINE='1')
        subprocess.run([str(python),'-c',MODEL,str(model)],env=env,check=True,stdout=subprocess.DEVNULL)
        os.environ.update(BISTRO_SETTINGS_DIR=str(settings),BISTRO_LOCAL_ROOT=str(root/'library'),BISTRO_FAST_DIR=str(root/'fast'))
        import psutil
        from bistro_local import macmon
        select=next(f['id'] for f in schema['functions'] if f.get('local')=='select')
        marker=root/'loaded';report=root/'report.json'
        plan={'steps':[{'values':values({'Menu':str(model)}),'action':select,'wait':0.2},
                       {'values':values({'Custom Repo · Local Path':str(model),'Weights Dtype':'float32','Execution Backend':'torch · CPU','Attention Kernel':'eager','Trust Remote Code':False,'Auto-Prune Disk Cache':False}),'action':function('on_load_model'),'marker':str(marker),'wait':14},
                       {'action':function('on_unload'),'wait':3}], 'report':str(report),'quit':True}
        (root/'plan.json').write_text(json.dumps(plan))
        (root/'launcher.json').write_text(json.dumps({'python':str(python),'source':str(repo),'env':{k:env[k] for k in ('BISTRO_SETTINGS_DIR','BISTRO_LOCAL_ROOT','BISTRO_FAST_DIR','HF_HUB_OFFLINE','HF_DATASETS_OFFLINE')}}))
        env.update(BISTRO_NATIVE_TEST_PLAN=str(root/'plan.json'),BISTRO_LAUNCHER_CONFIG=str(root/'launcher.json'))
        native=subprocess.Popen([str(app/'Contents/MacOS/BistroNative')],env=env,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
        owner=psutil.Process(native.pid);samples=[];profiled=False;processes=[];begin=time.monotonic();loaded_at=None
        try:
            while native.poll() is None and time.monotonic()-begin<90:
                if marker.exists() and loaded_at is None:loaded_at=time.monotonic()
                if loaded_at is not None and not profiled and time.monotonic()-loaded_at>3:
                    for tool,filename in ((['/usr/bin/vmmap','-summary',str(native.pid)],'vmmap.txt'),(['/usr/bin/heap',str(native.pid)],'heap.txt')):
                        file=(output/filename).open('w');processes.append((subprocess.Popen(tool,stdout=file,stderr=subprocess.STDOUT),file))
                    profiled=True
                rows=[]
                try:members=[owner,*owner.children(recursive=True)]
                except psutil.Error:members=[]
                for process in members:
                    try:
                        m=macmon.process_usage(process.pid);rows.append({'pid':process.pid,'name':process.name(),'footprint_mib':m['footprint_gb']*1024,'rss_mib':m['rss_gb']*1024})
                    except (psutil.Error,ProcessLookupError):pass
                samples.append({'seconds':round(time.monotonic()-begin,2),'loaded':loaded_at is not None,'processes':rows})
                time.sleep(.2)
            if native.poll() is None:raise TimeoutError('native app did not finish its isolated workflow')
            if native.returncode:raise RuntimeError(f'native app exited {native.returncode}')
        finally:
            if native.poll() is None:native.terminate();native.wait(timeout=8)
            for process,file in processes:
                try:process.wait(timeout=10)
                except subprocess.TimeoutExpired:process.terminate();process.wait(timeout=5)
                file.close()
        receipt=json.loads(report.read_text())
        (output/'samples.json').write_text(json.dumps({'samples':samples,'workflow':receipt},indent=2))
        high=max((sum(p['footprint_mib'] for p in s['processes']) for s in samples),default=0)
        print(f'Collected {len(samples)} samples; observed process-tree peak {high:.1f} MiB')


if __name__=='__main__':main()
