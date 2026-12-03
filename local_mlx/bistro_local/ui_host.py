"""Bistro layout export and on-demand callback worker for the lean page."""
from __future__ import annotations

import atexit,contextlib
import asyncio
import copy
import hashlib
import importlib
import inspect
import json
import os
from pathlib import Path
import queue
import subprocess
import sys
import threading
import time
import uuid

from . import paths, statefiles

UI_TABLES={}
QP_TABLE={}
QP_GROUPS=[]
COMPUTE_GATE=threading.RLock()


def source_root():
    for parent in Path(__file__).resolve().parents:
        if (parent/'bistro'/'__init__.py').is_file():return parent
    return Path(__file__).resolve().parents[1]


RESTART=None   # the lean host re-executes its own command line (lean.server sets this), not this module


def python_command(*arguments):
    """Retain the already-selected immutable layer paths when its interpreter uses -S."""
    if os.environ.get('BISTRO_LAYER_ROOT'):
        sites=[str(Path(__file__).resolve().parent.parent),str(source_root()),*[p for p in sys.path if p and not p.startswith('__editable__')]]
        code='import sys,runpy;sys.path[:]= '+repr(list(dict.fromkeys(sites)))+';sys.argv='+repr(['bistro_local.ui_host',*arguments])+';runpy.run_module("bistro_local.ui_host",run_name="__main__")'
        return [sys.executable,'-B','-P','-S','-u','-c',code]
    return [sys.executable,'-B','-u','-m','bistro_local.ui_host',*arguments]


def fingerprint():
    from .lean.registry import VERSION
    h=hashlib.sha256(VERSION.encode())
    import importlib.metadata as metadata
    versions = {}
    for name in ('torch','transformers','mlx','mlx-lm','mlx-vlm','pydantic','starlette'):
        try:versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:pass
    h.update(json.dumps([sys.executable,sys.version_info[:2],versions],sort_keys=True).encode())
    settings=paths.settings()
    layout_settings={k:settings.get(k) for k in ('root','fast','folders','root_budget_gb','fast_budget_gb','train_device','torch_device','torch_threads','preflight','native_python')}
    h.update(json.dumps([str(paths.ROOT),str(paths.FAST),layout_settings],sort_keys=True).encode())
    for base in (Path(__file__).parent,source_root()/'bistro'):
        for p in sorted(base.rglob('*.py')):
            # The lean host and agent tools do not shape the exported layout.
            if ('lean' in p.relative_to(base).parts and p.name!='registry.py') or p.name=='agent_tools.py':continue
            h.update(str(p).encode());h.update(p.read_bytes())
    return h.hexdigest()[:20]


def export_snapshot(destination):
    from .app_backend import create_demo
    demo=create_demo()
    config=demo.get_config_file()
    meta=[];tables={};advisor_groups={}
    from .native_advisor_spec import capture as capture_native_advisor
    def plain(v):
        if isinstance(v,(str,int,float,bool,type(None))):return True
        if isinstance(v,(list,tuple)):return all(plain(x) for x in v)
        if isinstance(v,dict):return all(isinstance(k,str) and plain(x) for k,x in v.items())
        return False
    for aid,bf in demo.fns.items():
        fn=bf.fn
        try: sig=inspect.signature(fn) if fn else None
        except (ValueError,TypeError):sig=None
        names=[p.name for p in sig.parameters.values() if p.kind in (p.POSITIONAL_ONLY,p.POSITIONAL_OR_KEYWORD)] if sig else []
        meta.append({'id':aid,'name':bf.name,'module':getattr(fn,'__module__',''),'qualname':getattr(fn,'__qualname__',''),
            'generator':bool(fn and (inspect.isgeneratorfunction(fn) or inspect.isasyncgenfunction(fn))),
            'backend':fn is not None,'local':getattr(fn,'_bistro_light',None),'roles':getattr(fn,'_bistro_roles',[]),
            'course':getattr(fn,'_course_config',None),
            'names':names[:len(bf.inputs)],'inputs':[c._id for c in bf.inputs],'outputs':[c._id for c in bf.outputs],
            'targets':bf.targets,'captures':{'name':inspect.getclosurevars(inspect.unwrap(fn)).nonlocals.get('name')}
            if fn and getattr(fn,'__module__','').endswith('chrome') and inspect.isfunction(inspect.unwrap(fn)) else {}})
        meta[-1]['ops']=list(getattr(getattr(inspect.unwrap(fn) if fn else None,'__code__',None),'co_names',()))
        meta[-1]['native_advisor']=capture_native_advisor(fn,advisor_groups)
        pure=inspect.unwrap(fn) if fn else None
        whitelist={'on_preset_change','on_template_preset_change','on_preset','on_sar_task','on_oracle_preset','on_trainer_type_change','on_recipe'}
        simple=False
        if pure and inspect.isfunction(pure) and pure.__name__=='<lambda>':
            closure=inspect.getclosurevars(pure)
            simple=all(n in {'gr','update','lower','upper','strip','startswith','endswith','bool','str','int','float','len'} or plain(closure.globals.get(n,closure.nonlocals.get(n,object()))) for n in pure.__code__.co_names)
            simple=simple and all(plain(v) for v in closure.nonlocals.values())
        if pure and (pure.__name__ in whitelist or simple) and bf.inputs and any(t[1] in ('change','input') for t in bf.targets or []):
            c=bf.inputs[0];choices=getattr(c,'choices',None)
            if choices is None and type(c).__name__=='Checkbox':choices=[False,True]
            if choices:
                table={}
                for choice in choices:
                    value=choice[1] if isinstance(choice,(list,tuple)) else choice
                    args=[value]+([0] if pure.__name__=='on_recipe' else ['', '',-.123] if pure.__name__=='on_trainer_type_change' else [])
                    if pure.__name__=='on_trainer_type_change':
                        defaults=list(pure.__globals__['MODE_DEFAULTS'].values());args=[value,*defaults[0]]
                        meta[-1]['mode_defaults']=defaults
                    try:table[json.dumps(value,sort_keys=True)]=pure(*args)
                    except (ValueError,TypeError,KeyError):continue
                if table:tables[str(aid)]=table
    for c in config['components']:
        if c['props'].get('type')=='password':c['props']['value']=''
    # The web theme binds these definitions client-side. Put the same text on
    # native controls rather than losing it when the browser is removed.
    from bistro.ui.glossary import HINTS
    for c in config['components']:
        props=c['props'];label=props.get('label')
        if label in HINTS and not props.get('info'):
            props['info']=HINTS[label]
    from bistro import quant_plan as QP
    qp={}
    for act in QP.ACT_MODES:
        for n,g in enumerate(QP.GROUPS):
            for fmt in (QP.EMBED_FORMATS if g in ('embeddings','per_layer_embeddings') else QP.LINEAR_FORMATS):
                qp[json.dumps([g,fmt,act])]=QP.plan_rows({'act':act,g:fmt})[n]
    payload={'config':config,'functions':meta,'css':demo.css,'head':demo.head,'theme':demo.theme.to_dict(),
             'ui_tables':tables,'qp_table':qp,'qp_groups':list(QP.GROUPS),'native_advisors':advisor_groups}
    # State defaults can be factories; they run only in the execution
    # process. They have no browser value and cannot be serialized as Python objects.
    payload=json.loads(json.dumps(payload,default=lambda x: None if callable(x) else str(x)))
    statefiles.write(Path(destination),payload)


def snapshot():
    key=fingerprint();target=paths.SETTINGS_DIR/f'ui-layout-{key}.json'
    if not target.exists():
        target.parent.mkdir(parents=True,exist_ok=True)
        env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1',BISTRO_UI_BUILD='1')
        logfile=target.parent/'ui-layout-build.log'
        with logfile.open('w') as log:
            result=subprocess.run(python_command('--snapshot',str(target)),env=env,
                                  stdout=log,stderr=subprocess.STDOUT)
        if result.returncode or not target.is_file():
            raise RuntimeError('UI layout export failed: '+logfile.read_text()[-2400:])
        for old in target.parent.glob('ui-layout-*.json'):
            if old!=target:old.unlink()
    return statefiles.read(target)


class Ask(dict):
    """A permission request from an agent's tool in the worker (`agent_tools`), relayed to the page."""


class Notice(dict):
    """A callback warning or information message delivered to the page."""


def callback_values(stream):
    """Relay notices without letting them replace a callback's output values."""
    from .lean import registry as gr
    for data in stream:
        if isinstance(data,Notice):
            (gr.Warning if data.get('kind')=='warning' else gr.Info)(data.get('text',''))
        else:
            yield data


class Client:
    def __init__(self):
        self.process=None;self.lock=threading.Lock();self.write_lock=threading.Lock();self.start_job=None
        self.requests={};self.owners={};self.deferred={};self.sessions={};self.tools={};self.host=None;self.state_ids={};self.idle_timer=None;self.busy=0;self.last_error=[]
    def start(self):
        with COMPUTE_GATE,self.lock:
            if self.process is not None and self.process.poll() is None:return
            self.last_error=[]
            from .progress import start as starting
            self.start_job=starting('Preparing execution',phase='Starting the selected runtime',foreground=False)
            env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1',BISTRO_UI_BACKEND='1')
            self.process=subprocess.Popen(python_command('--worker'),env=env,
                stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True,bufsize=1)
            process=self.process
            def read():
                try:
                    for line in process.stdout:
                        try:item=json.loads(line)
                        except ValueError:continue
                        if item.get('event')=='topic':
                            from .progress import receive
                            value=item['value']
                            if item['topic']=='runtime':
                                from .workspace import receive_runtime
                                value=receive_runtime(value)
                            elif item['topic']=='openrouter':
                                from . import account
                                account.apply_openrouter_public_state(value)
                            receive(item['topic'],value)
                            continue
                        q=self.requests.get(item.get('id'))
                        if q is not None:q.put(item)
                finally:
                    for id,q in list(self.requests.items()):
                        if self.owners.get(id) is process:q.put({'event':'error','message':'Execution process closed. '+''.join(self.last_error[-6:])})
            def err():
                for line in process.stderr:
                    self.last_error.append(line[-400:]);self.last_error=self.last_error[-24:]
            threading.Thread(target=read,daemon=True).start();threading.Thread(target=err,daemon=True).start()
    def stream(self,session,action,values,expected=None,keep=False,event_data=None,asks=False):
        if self.idle_timer:self.idle_timer.cancel();self.idle_timer=None
        self.start();id=uuid.uuid4().hex;q=queue.Queue();self.requests[id]=q;self.owners[id]=self.process;self.busy+=1
        if self.start_job and expected and expected[0] in ('on_load_model','on_chat_generate','run_cpu_training','train'):
            from . import progress,workspace
            subject=workspace.active();name=expected[0]
            progress.update(label='Load model' if name=='on_load_model' else 'Prepare conversation' if name=='on_chat_generate' else 'Prepare training',
                model=subject.get('id',''),source=subject.get('id',''),runtime=subject.get('runtime_options',{}).get('load_mode',''),
                destination=str(paths.HUB if name=='on_load_model' else paths.ADAPTERS) if name!='on_chat_generate' else '',
                foreground=name!='on_chat_generate',phase='Preparing the selected runtime',detail='Initializing inference and analysis libraries. Transfer counts appear when downloading begins; no model has been reported loaded yet.')
        try:
            with self.write_lock:
                from . import projects
                query=next((m.get('content','') for state in self.sessions.get(session,{}).values() if isinstance(state,list) for m in reversed(state) if isinstance(m,dict) and m.get('role')=='user' and isinstance(m.get('content'),str)),'')
                if expected and expected[0]=='on_clear':projects.CHAT_GROUPS.pop((projects.current_id(),session),None)
                self.process.stdin.write(json.dumps({'id':id,'session':session,'action':action,'values':values,'state':self.sessions.get(session,{}),'expected':expected,'keep':keep,'event_data':event_data,'course':projects.context_info(query,session=session)})+'\n');self.process.stdin.flush()
            while True:
                item=q.get()
                if item.get('course_events'):
                    from . import projects,workspace
                    for event in item['course_events']:
                        if event.get('kind')=='training':
                            event.setdefault('artifacts',[]).extend({'path':e['id'],'kind':'adapter' if e.get('kind')=='adapter' else 'training'} for e in workspace.library() if e.get('saved_at',0)>=event.get('time',0)-2 and __import__('pathlib').Path(e['id']).exists())
                    projects.accept(item['course_events'])
                if item['event']=='error':raise RuntimeError(item['message'])
                if item['event']=='end':
                    from . import projects
                    projects.refresh()
                    statefiles.write(paths.SETTINGS_DIR/'ui-host.json',{'pid':os.getpid(),'frameworks':[x for x in ('torch','transformers','mlx.core','scipy','trl') if x in sys.modules]})
                    if self.start_job:
                        from . import progress
                        if progress.current().get('id')==self.start_job:
                            progress.update(status='done',phase='Ready');progress.flush()
                        self.start_job=None
                    self.sessions[session]=item.get('state',{})
                    self.tools[session]=item.get('tools',[])
                    if self.host is not None:
                        state=self.host.state_holder[session]
                        for old,value in self.sessions[session].items():
                            if int(old) in self.state_ids:state[self.state_ids[int(old)]]=copy.deepcopy(value)
                    if item.get('sleep') and len(self.requests)==1:self.close()
                    elif item.get('hold'):
                        process=self.process
                        def idle():
                            if not self.busy and self.process is process:self.close()
                        self.idle_timer=threading.Timer(8,idle);self.idle_timer.daemon=True;self.idle_timer.start()
                    return
                if item['event']=='data':yield item['data']
                elif item['event']=='note':yield Notice(item['note'])
                elif item['event']=='ask':
                    # an agent's tool waits for permission: a page that can answer gets the request, others deny it
                    if asks:yield Ask(item['ask'])
                    else:self.answer(item['ask'].get('id'),False)
        finally:
            self.requests.pop(id,None);self.owners.pop(id,None);self.busy=max(0,self.busy-1)
    def rpc(self,name,args=None,cancel=None):
        """Forward one rpc call (bistro_local.rpc) to the execution process; yields its NDJSON items."""
        if self.idle_timer:self.idle_timer.cancel();self.idle_timer=None
        self.start();id=uuid.uuid4().hex;q=queue.Queue();self.requests[id]=q;self.owners[id]=self.process;self.busy+=1
        try:
            with self.write_lock:
                self.process.stdin.write(json.dumps({'id':id,'rpc':name,'args':args or {}},default=str)+'\n');self.process.stdin.flush()
            while True:
                try:item=q.get(timeout=0.5)
                except queue.Empty:
                    if cancel is not None and cancel.is_set():
                        with self.write_lock:
                            self.process.stdin.write(json.dumps({'rpc_cancel':id})+'\n');self.process.stdin.flush()
                        cancel=None
                    continue
                event=item.get('event')
                if self.start_job:   # the worker answered, so starting it is over (the Gradio path closes this in stream)
                    from . import progress
                    if progress.current().get('id')==self.start_job:
                        progress.update(status='done',phase='Ready');progress.flush()
                    self.start_job=None
                if event in ('end','error') and item.get('sleep') and len(self.requests)==1:
                    process=self.process
                    def idle():
                        if not self.busy and self.process is process:self.close()
                    self.idle_timer=threading.Timer(30,idle);self.idle_timer.daemon=True;self.idle_timer.start()
                yield {k:v for k,v in item.items() if k not in ('id','sleep')}
                if event in ('end','error'):return
        finally:
            self.requests.pop(id,None);self.owners.pop(id,None);self.busy=max(0,self.busy-1)
    def answer(self,ask_id,allow,always=False):
        if self.process is None:return False
        with self.write_lock:
            self.process.stdin.write(json.dumps({'answer':ask_id,'allow':bool(allow),'always':bool(always)})+'\n');self.process.stdin.flush()
        return True
    def close(self):
        p,self.process=self.process,None
        if p is None:return
        import psutil
        # macOS can deny the enumeration with a plain PermissionError; the worker itself is still closed and reaped
        try:children=psutil.Process(p.pid).children(recursive=True)
        except (psutil.Error,OSError):children=[]
        try:
            p.stdin.close();p.wait(timeout=4)
        except (OSError,subprocess.TimeoutExpired):
            p.terminate()
            try:p.wait(timeout=4)
            except subprocess.TimeoutExpired:p.kill();p.wait()
        # Only descendants of this exact execution process; no process-name kills.
        # A Metal llama-server writes to a log file, so EOF alone cannot stop it.
        for child in children:
            try:
                if child.is_running():child.terminate()
            except psutil.Error:pass
        _,alive=psutil.wait_procs(children,timeout=1)
        for child in alive:
            try:child.kill()
            except psutil.Error:pass
        for f in (p.stdin,p.stdout,p.stderr):
            try:f.close()
            except OSError:pass
        runtime_file=paths.SETTINGS_DIR/'runtime-state.json'
        if statefiles.read(runtime_file).get('pid')==p.pid:
            statefiles.write(runtime_file,{'repo':'','runtime':'','pid':0})


CLIENT=Client()
atexit.register(CLIENT.close)


def backend_worker():
    protocol=sys.stdout;sys.stdout=sys.stderr
    from .app_backend import create_demo
    from .api import Session
    from .lean.registry import SessionState
    demo=create_demo();sessions={};write=threading.Lock();model_lock=threading.RLock()
    native=bool(os.environ.get('BISTRO_NATIVE_UI'))
    restored_native=[False];native_restore_lock=threading.Lock()
    from . import macmon
    from .dual import DUAL
    from .serve import SERVER
    from .mcp_runtime import MANAGER
    def sample():
        while True:
            try:
                cur=DUAL.current
                from .workspace import runtime_label
                repo=getattr(cur,'repo_id','');runtime=runtime_label(cur)
                representations=sys.modules.get('bistro_local.representations')
                rep=representations.ENGINE.current if representations else None
                if cur is None and rep is not None:
                    repo=rep.repo;runtime=('MLX' if rep.backend=='mlx' else 'PyTorch · '+rep.backend.upper())+' · '+rep.kind
                data={'pid':os.getpid(),'sampled_at':time.time(),'mlx':macmon.mlx_memory() if cur else None,
                      'repo':repo,'runtime':runtime,'services':bool(SERVER.running or MANAGER.connections)}
                engine=sys.modules.get('bistro_local.mlx_engine')
                if engine is not None and cur is not None and getattr(cur,'runtime','')=='mlx':
                    from .kv_tiers import KV
                    data.update(kv=KV.stats(),settings=engine.MS.describe())
                statefiles.write(paths.SETTINGS_DIR/'execution-metrics.json',data)
            except Exception:pass
            time.sleep(2)
    threading.Thread(target=sample,daemon=True,name='bistro-execution-metrics').start()
    def send(item):
        with write:protocol.write(json.dumps(item,default=str)+'\n');protocol.flush()
    from . import progress as _progress
    _progress.SINK=lambda topic,value:send({'event':'topic','topic':topic,'value':value})
    from . import agent_tools
    current={'id':None}
    agent_tools.EMIT=lambda ask:send({'id':current['id'],'event':'ask','ask':ask})
    def is_stop(bf):
        pure=inspect.unwrap(bf.fn) if bf.fn else None
        names=set(getattr(getattr(pure,'__code__',None),'co_names',()))
        labels=[str(getattr(demo.blocks.get(target),'value','')).strip().lower()
                for target,event in bf.targets or [] if event=='click']
        return ('stop' in bf.name.lower() or bool(names & {'request_stop_generation','request_stop_training'})
                or any(label.startswith('stop') for label in labels))
    def execute(item):
        id=item['id'];action=item['action']
        try:
            bf=demo.fns[action]
            if item.get('expected') and item['expected']!=[bf.name,len(bf.inputs),len(bf.outputs)]:
                raise RuntimeError('The application source changed while this window was open. Restart the app to reload its controls.')
            from bistro import trainer
            trainer.TRAIN_DEVICE=paths.settings().get('train_device',trainer.TRAIN_DEVICE)
            from .ui.module_settings import apply_runtime_settings
            if not is_stop(bf): apply_runtime_settings()
            session=sessions.get(item['session'])
            if session is None:
                session=Session();session.id=item['session'];session.demo=demo;session.state=SessionState(demo)
                session.values={bid:copy.deepcopy(getattr(c,'value',None)) for bid,c in demo.blocks.items()};sessions[item['session']]=session
            for key,value in item.get('state',{}).items():session.state[int(key)]=value
            async def run():
                from . import projects
                if native:
                    with native_restore_lock:
                        if not restored_native[0]:
                            projects.native_restore(item.get('course_state'))
                            restored_native[0]=True
                            from .course_cloud import start_scheduler
                            start_scheduler()
                    projects.refresh()
                if getattr(bf.fn,'_course_config',{}).get('op') in ('embed','semantic'):
                    projects.WORKING.pop(item.get('course',{}).get('id'),None)
                if native:
                    def last_user(value):
                        if isinstance(value,dict):
                            if value.get('role')=='user' and isinstance(value.get('content'),str):return value['content']
                            for child in reversed(list(value.values())):
                                found=last_user(child)
                                if found:return found
                        elif isinstance(value,list):
                            for child in reversed(value):
                                found=last_user(child)
                                if found:return found
                        return ''
                    query=last_user(item.get('state',{})) or last_user(item.get('values',[]))
                    course=projects.context_info(query,session=item['session'])
                else:
                    course=item.get('course',{})
                projects.set_context(item['session'],course)
                async for event in session.stream(action,item['values'], event_data=item.get('event_data')):
                    send({'id':id,'event':'data','data':event['data'],'course_events':projects.drain(item['session'])})
                    for note in getattr(session.state,'notes',[]):send({'id':id,'event':'note','note':note})
            if is_stop(bf) or bf.name=='on_clear':asyncio.run(run())
            else:
                if bf.name in ('on_unload','free'):
                    from bistro.chat import request_stop_generation
                    request_stop_generation()
                with model_lock:
                    current['id']=id
                    asyncio.run(run())
            from .serve import SERVER
            from .mcp_runtime import MANAGER
            from .dual import DUAL
            from bistro.interp.lab import LAB
            # Keep auxiliary analysis models alive when in use. Ordinary settings,
            # exports and dataset inspections should not retain a torch process.
            analysis=any(getattr(LAB,k,None) is not None for k in ('sae','nla','manifold'))
            nla=sys.modules.get('bistro.interp.nla')
            analysis=analysis or bool(nla and getattr(nla.NLA_REG,'nla',None) is not None)
            sleep=DUAL.current is None and not SERVER.running and not MANAGER.connections and not analysis
            saved={}
            for key,value in session.state.state_data.items():
                try:
                    json.dumps(value);saved[key]=value
                except (ValueError,TypeError):pass
            from .tools import CHAT
            representations=sys.modules.get('bistro_local.representations')
            representation_ready=bool(representations and representations.ENGINE.current is not None)
            hold=sleep and (bf.name=='on_user_submit' or representation_ready)
            from . import progress
            if sleep and not hold:progress.flush()
            from . import projects
            reply={'id':id,'event':'end','sleep':sleep and not hold and not item.get('keep'),'hold':hold,'state':saved,'tools':CHAT.tools(),'course_events':projects.drain(item['session'])}
            if native:reply['course_state']=projects.native_snapshot()
            send(reply)
        except BaseException as e:send({'id':id,'event':'error','message':f'{type(e).__name__}: {e}'})
    rpc_cancel={}
    def run_rpc(item):
        """bistro_local.rpc in the execution process: the model, MLX and torch live here."""
        from . import rpc as R
        id=item['id'];failed=R.load_modules('worker')
        ctx=R.Ctx(id=id);rpc_cancel[id]=ctx.cancelled
        def asker(payload):
            aid=uuid.uuid4().hex;ev=threading.Event();agent_tools._WAIT[aid]=[ev,False,False]
            send({'id':id,'event':'ask','ask':{'id':aid,**payload}})
            while not ev.wait(0.5):
                if ctx.cancelled.is_set():break
            w=agent_tools._WAIT.pop(aid,[None,False,False]);return bool(w[1]),bool(w[2])
        ctx.asker=asker;ctx.publisher=lambda t,v:send({'event':'topic','topic':t,'value':v})
        try:
            spec=R.REGISTRY.get(item['rpc'])
            if spec is None and failed:raise R.RpcError(f"`{item['rpc']}` is unavailable: "+'; '.join(failed)[:600],'Restart the app; if it persists, see the Terminal.')
            with (model_lock if spec is not None and spec.exclusive else contextlib.nullcontext()):
                for kind,value in R.call(item['rpc'],item.get('args') or {},ctx):
                    if kind=='data':send({'id':id,'event':'data','data':value})
                    else:
                        from .dual import DUAL
                        from .serve import SERVER
                        from .mcp_runtime import MANAGER
                        send({'id':id,'event':'end','value':value,'sleep':DUAL.current is None and not SERVER.running and not MANAGER.connections})
        except BaseException as e:
            try:
                from .dual import DUAL
                from .serve import SERVER
                from .mcp_runtime import MANAGER
                idle=DUAL.current is None and not SERVER.running and not MANAGER.connections
            except Exception:idle=False
            send({'id':id,**R.error_payload(e),'sleep':idle})   # a failed call that leaves nothing loaded may idle out too
        finally:rpc_cancel.pop(id,None)
    # Native controls can flush several deferred dial changes before a click.
    # Preserve wire order; stop requests remain concurrent with generation.
    from concurrent.futures import ThreadPoolExecutor
    serial = ThreadPoolExecutor(max_workers=1) if os.environ.get('BISTRO_NATIVE_UI') else None
    try:
        for line in sys.stdin:
            item=json.loads(line)
            if 'answer' in item:agent_tools.answer(item);continue
            if 'rpc_cancel' in item:
                c=rpc_cancel.get(item['rpc_cancel'])
                if c is not None:c.set()
                continue
            if 'rpc' in item:
                threading.Thread(target=run_rpc,args=(item,),daemon=True,name='bistro-rpc').start();continue
            if 'module_command' in item:
                try:
                    from .ui.module_settings import runtime_command
                    send({'id':item['id'],'event':'data','value':runtime_command(item['module_command'])})
                except Exception as exc:send({'id':item['id'],'event':'error','message':str(exc)})
                continue
            bf=demo.fns[item['action']]
            if is_stop(bf) or bf.name=='on_clear':agent_tools.deny_all(forget=bf.name=='on_clear')
            if serial and not is_stop(bf):
                serial.submit(execute,item)
            else:
                threading.Thread(target=execute,args=(item,),daemon=True).start()
    finally:
        if serial:serial.shutdown(wait=False,cancel_futures=True)
        from bistro.chat import request_stop_generation
        request_stop_generation()
        from .dual import DUAL
        from .mcp_runtime import MANAGER
        from .serve import SERVER
        DUAL.unload_all();MANAGER.close();SERVER.stop()


def local_function(meta):
    from .lean import registry as gr
    from .ui import workspace_ui as U
    from . import workspace as W,progress as P
    kind=meta['local'];roles=meta.get('roles',[])
    if kind=='training_torch':
        from .train.jobs import classic_torch
        def train(*values):yield from classic_torch(dict(zip(roles,values)))
        return train
    if kind=='training_mlx':
        from .train.jobs import classic_mlx
        return classic_mlx
    if kind=='training_stop':
        from .train.jobs import stop_training
        def stop():stop_training()
        return stop
    if kind=='menu_enabled':return lambda repo:gr.update(interactive=bool(repo))
    if kind=='course_action':
        from .ui.course_ui import handler
        return handler(meta['course'])
    if kind=='select':return lambda repo:U.select_values(repo,roles)
    if kind=='library_poll':return lambda old:W.menu_poll(old,roles)
    if kind=='parameters':
        def params(value):W.set_parameters(value)
        return params
    if kind=='runtime_options':return W.set_runtime
    if kind=='add':return lambda repo:U.add_values(repo,'model')[0]
    if kind=='template_description':
        from .conversation_data import TEMPLATES
        return lambda s:TEMPLATES[s][1]
    if kind in ('local_scan','local_pick'):return lambda:U.local_models(kind=='local_pick')
    if kind=='folder':return W.open_storage
    if kind in ('library_list','library_remove'):
        from .lean import registry as gr
        def entries(repo=None):
            if kind=='library_remove':W.remove(repo)
            items=W.library();rows=[[i.get('name',''),i.get('kind','model'),i['id'],i.get('base','')] for i in items]
            out=(rows,gr.update(choices=[i['id'] for i in items]))
            return (*out,'Removed local bookmark; files kept') if kind=='library_remove' else out
        return entries
    if kind=='search':return lambda *v:U.search_values(v)
    if kind=='bookmark':return U.add_values
    if kind=='use_result':
        from .lean import registry as gr
        def use(repo,kind):
            if kind=='dataset':return gr.skip(),gr.update(value=repo),'Dataset selected in ATELIER'
            W.add(repo,kind);return gr.update(choices=U.choices(),value=repo),gr.skip(),'Shared model selected'
        return use
    if kind=='progress':return P.render
    if kind=='quant_poll':
        import html
        def pending():
            i=statefiles.read(paths.SETTINGS_DIR/'quantization-deletion.json')
            return f'<div data-pending-delete="{i["token"]}">Verified output: <code>{html.escape(i["output"])}</code><br>Delete original <code>{html.escape(i["source"])}</code>?</div>' if i.get('status')=='pending' else ''
        return pending
    if kind=='monitor':
        def monitor(shown):
            from .lean import registry as gr
            if not shown:return gr.skip()
            from .ui.monitor_tab import monitor_html,request_speed_probe
            request_speed_probe();return monitor_html()
        return monitor
    if kind=='compact':
        def compact():
            from .macmon import telemetry_html
            value=__import__('bistro_local.workspace',fromlist=['runtime_state']).runtime_state()
            return telemetry_html(value.get('repo') or 'no model loaded',value.get('stats',''))
        return compact
    return None


def lightweight_direct(meta):
    if meta['module']=='bistro_local.ui.bistro_controls' and meta['name']=='history_value':
        from .ui.bistro_controls import history_value
        return history_value
    if meta['local']:return local_function(meta)
    if meta['name']=='on_clear' and len(meta['outputs'])==2:
        def clear():
            from .lean.registry import LocalContext
            from . import projects
            request=LocalContext.request.get(None);sid=getattr(request,'session_hash',None) or 'local'
            projects.CHAT_GROUPS.pop((projects.current_id(),sid),None)
            if CLIENT.process is not None and CLIENT.process.poll() is None:
                last=None
                for data in callback_values(CLIENT.stream(sid,meta['id'],[],[meta['name'],len(meta['inputs']),len(meta['outputs'])])):last=data
                return last or ([],[])
            return [],[]
        return clear
    if meta['name']=='on_plan_changed':
        def plan(qt,on,act,*formats):
            value={'act':act,**dict(zip(QP_GROUPS,formats))}
            return ('plan:'+json.dumps(value)) if on else qt,[QP_TABLE[json.dumps([g,fmt,act])] for g,fmt in zip(QP_GROUPS,formats)]
        return plan
    if str(meta['id']) in UI_TABLES:
        from .lean import registry as gr
        def static(*values):
            if meta['name']=='on_recipe' and CLIENT.process:
                from .lean.registry import LocalContext
                request=LocalContext.request.get();sid=getattr(request,'session_hash',None) or 'local';result=None
                for data in callback_values(CLIENT.stream(sid,meta['id'],list(values))):result=data
                return result
            table=UI_TABLES[str(meta['id'])];key=json.dumps(values[0],sort_keys=True)
            if key not in table:return tuple(gr.skip() for _ in meta['outputs']) if len(meta['outputs'])>1 else gr.skip()
            result=copy.deepcopy(table[key])
            if meta['name']=='on_trainer_type_change':
                defaults=meta['mode_defaults']
                if (values[1] or '') not in {d[0] for d in defaults}:result[5]=gr.skip()
                result[6]=gr.skip() # A training mode never silently selects a different shared model.
                try:default_lr=any(abs(float(values[3])-d[2])<1e-12 for d in defaults)
                except (ValueError,TypeError):default_lr=False
                if not default_lr:result[7]=gr.skip()
            return result
        return static
    allowed=('bistro_local.ui.storage_tab','bistro_local.workspace')
    if meta['module'] in allowed and '<locals>' not in meta['qualname']:
        return getattr(importlib.import_module(meta['module']),meta['name'],None)
    if meta['module']=='bistro_local.ui.settings_tab' and meta['name']=='_compute':
        def compute(train_dev,tools_dev,threads,preflight):
            paths.save_settings(train_device=train_dev,torch_device=tools_dev,torch_threads=int(threads or 0),preflight=preflight)
            return f'saved · ATELIER trains on {train_dev} · interpretability tools under MLX backends use {tools_dev} · oversize loads: {preflight}'
        return compute
    if meta['name']=='export_data' and meta['module']=='bistro_local.ui.workspace_ui':
        from .lean import registry as gr
        from .lean.registry import LocalContext
        def export(history,method,fmt,template,dest,system_prompt=""):
            request=LocalContext.request.get();sid=getattr(request,'session_hash',None) or 'local'
            if template!='Model native':
                from .conversation_data import export as save,training_setup
                from .progress import operation
                with operation('Conversation → '+method,dest):
                    path,note=save(history,method,fmt,template,dest,tools=CLIENT.tools.get(sid,[]),system_prompt=system_prompt)
                return path,note,gr.update(value=path),*[gr.update(value=v) for v in training_setup(method,template)]
            result=None
            for data in callback_values(CLIENT.stream(sid,meta['id'],[history,method,fmt,template,dest,system_prompt])):result=data
            if result and isinstance(result[0],dict):result[0]=result[0]['path']
            return result
        return export
    if meta['module']=='bistro_local.ui.chrome':
        from .ui import chrome as C
        from . import account
        def all_status():return C.icons_html(),C._hf_md(),C._or_md(),C._keys_md()
        name=meta['name']
        if name=='_all':return all_status
        if name=='free':
            def free():
                status=statefiles.read(paths.SETTINGS_DIR/'execution-metrics.json')
                if CLIENT.process and (status.get('services') or CLIENT.busy):
                    from .lean.registry import LocalContext
                    request=LocalContext.request.get();sid=getattr(request,'session_hash',None) or 'local'
                    result=None
                    for data in callback_values(CLIENT.stream(sid,meta['id'],[])):result=data
                    return result[0] if result else 'Model released; active services kept'
                CLIENT.close();statefiles.write(paths.SETTINGS_DIR/'runtime-state.json',{})
                return 'Execution runtime released; conversation state retained'
            return free
        if name=='hf_browser':
            from .lean import registry as gr
            import webbrowser
            def hf_browser(cid):
                if cid:paths.save_settings(hf_oauth_client_id=cid.strip())
                webbrowser.open(account.oauth_start());return gr.update(active=True)
            return hf_browser
        if name=='or_browser':
            from .lean import registry as gr
            import webbrowser
            def or_browser():webbrowser.open(account.openrouter_start());return gr.update(active=True)
            return or_browser
        if name=='poll':
            from .lean import registry as gr
            def poll():
                hf,orr=account.oauth_result(),account.openrouter_result()
                done=hf is not None or orr is not None
                if hf is not None:account.refresh_status(force=True)
                if orr is not None:account.openrouter_status(force=True)
                return (*all_status(),gr.update(active=not done))
            return poll
        if name=='<lambda>' and 'sign_out' in meta.get('ops',[]):
            def out():account.sign_out();return all_status()
            return out
        if name=='<lambda>' and 'set_key' in meta.get('ops',[]):
            def out():account.set_key('openrouter','');return all_status()
            return out
        if name=='hf_token':
            def token(t):account.sign_in_token(t);return (*all_status(),'')
            return token
        if name=='or_key':
            def key(k):account.set_key('openrouter',k);return (*all_status(),'')
            return key
        if name=='run' and meta.get('captures',{}).get('name'):
            def key(k):account.set_key(meta['captures']['name'],k);return (*all_status(),'')
            return key
    if meta['name']=='restart' and meta['module'] in ('bistro_local.updater','bistro_local.ui.chrome'):
        def restart():
            def run():
                CLIENT.close();command=RESTART() if RESTART else python_command();os.execv(command[0],command)
            threading.Timer(.5,run).start()
        return restart
    return None


def create_demo():
    global UI_TABLES,QP_TABLE,QP_GROUPS
    # The visual host never uses torchvision. Bistro's package compatibility probe
    # would otherwise import its entire torch dependency just to check torchvision.io.
    sys.modules.setdefault('torchvision',None)
    from .lean import registry as gr
    from .lean.registry import LocalContext
    payload=snapshot();UI_TABLES=payload.get('ui_tables',{});QP_TABLE=payload.get('qp_table',{});QP_GROUPS=payload.get('qp_groups',[])
    functions=payload['functions'];local_flags=[]
    def make(meta):
        if not meta['backend']:local_flags.append(False);return None
        direct=lightweight_direct(meta);local_flags.append(direct is not None)
        def remote(values):
            request=LocalContext.request.get();sid=getattr(request,'session_hash',None) or 'local'
            if meta['name'] in ('on_load_model','on_chat_generate','run_cpu_training'):
                from .workspace import active
                if not active().get('id'):raise ValueError('Select a model from the Menu first. Add model… opens Hugging Face search and local folders.')
            if CLIENT.host is not None:
                state=CLIENT.host.state_holder[sid]
                for old,current in CLIENT.state_ids.items():
                    if current in state.state_data:CLIENT.sessions.setdefault(sid,{})[str(old)]=copy.deepcopy(state[current])
            if (meta.get('course') or {}).get('op') in ('embed','semantic'):
                from . import projects
                c=projects.get()
                if c and c.get('dirty'):raise ValueError('Save the Course before using its embedding index')
            kinds={event for _,event in meta['targets'] or []}
            restore=meta['module'].endswith('course_bar') and meta['name'] in ('pick','tpl_pick','import_')
            if not CLIENT.process and kinds & {'load','tick','change','input','blur'} and not restore:
                if kinds & {'change','input'}:CLIENT.deferred[(sid,meta['id'])]=list(values)
                return None
            if CLIENT.busy and kinds & {'tick','change','input','blur'}:
                if kinds & {'change','input'}:CLIENT.deferred[(sid,meta['id'])]=list(values)
                return None
            for (session,aid),arguments in list(CLIENT.deferred.items()):
                if session==sid:
                    list(CLIENT.stream(sid,aid,arguments,keep=True));CLIENT.deferred.pop((session,aid),None)
            return CLIENT.stream(sid,meta['id'],list(values),[meta['name'],len(meta['inputs']),len(meta['outputs'])])
        def display(data):
            # State values stay in the worker rather than its serialized response. Keep the
            # mirrored server state instead of overwriting it with that wire-level None.
            data=[gr.skip() if old in CLIENT.state_ids else x for old,x in zip(meta['outputs'],data)]
            if any(isinstance(x,str) and 'class="nx-telem-bar"' in x for x in data):
                from .macmon import telemetry_html
                cur=__import__('bistro_local.workspace',fromlist=['runtime_state']).runtime_state()
                return [telemetry_html(cur.get('repo') or 'no model loaded',cur.get('stats','')) if isinstance(x,str) and 'class="nx-telem-bar"' in x else x for x in data]
            return data
        if direct:
            fn=direct
        elif meta['generator']:
            def fn(*values):
                stream=remote(values)
                if stream is None:
                    yield tuple(gr.skip() for _ in meta['outputs']) if len(meta['outputs'])!=1 else gr.skip()
                else:
                    for data in stream:
                        if isinstance(data,Notice):
                            (gr.Warning if data.get('kind')=='warning' else gr.Info)(data.get('text',''))
                            continue
                        data=display(data)
                        yield data if len(meta['outputs'])!=1 else data[0]
        else:
            def fn(*values):
                stream=remote(values)
                if stream is None:return tuple(gr.skip() for _ in meta['outputs']) if len(meta['outputs'])!=1 else gr.skip()
                last=None
                for data in stream:
                    if isinstance(data,Notice):
                        (gr.Warning if data.get('kind')=='warning' else gr.Info)(data.get('text',''))
                        continue
                    last=display(data)
                return (last or []) if len(meta['outputs'])!=1 else (last or [gr.skip()])[0]
        fn.__name__=meta['name'] or 'action'
        # Retain named HTTP parameters, while request identity stays in LocalContext.
        if len(meta['names'])==len(meta['inputs']):
            fn.__signature__=inspect.Signature([inspect.Parameter(n,inspect.Parameter.POSITIONAL_OR_KEYWORD) for n in meta['names']])
        return fn
    fns=[make(meta) for meta in functions]
    config=payload['config']
    for c in config['components']:
        if c['props'].get('elem_id')=='nx-monitor-live':
            c['props']['value']='<div class="nx-monitor">Reading current system state…</div>'
        if c['props'].get('elem_id')=='nx-telem-live':
            from .macmon import telemetry_html
            live=__import__('bistro_local.workspace',fromlist=['runtime_state']).runtime_state()
            c['props']['value']=telemetry_html(live.get('repo') or 'no model loaded',live.get('stats',''))
    values={c['id']:copy.deepcopy(c['props']['value']) for c in config['components'] if 'value' in c['props']};title=config.get('title','SLM Bistro · local');config['theme']='default'
    demo=gr.Blocks.from_config(config,fns,proxy_url='')
    # Components serve local files and need no remote proxy URL.
    for component in demo.blocks.values():
        component.proxy_url=None
        component.constructor_args.pop('proxy_url',None)
    demo.proxy_urls=set()
    demo.css=payload['css'];demo.head=payload['head'];demo.theme=gr.Theme(**payload['theme'])
    demo.theme_css='';demo.stylesheets=[]
    demo.theme_hash=hashlib.sha256(demo.theme_css.encode()).hexdigest()
    demo.title=title
    demo.fill_width=True
    from . import workspace
    options=workspace.active().get('runtime_options',{})
    labels={'Weights Dtype':'dtype_choice','On-Load Quantization':'quant_choice','Execution Backend':'load_mode','Attention Kernel':'attn_impl','RoPE Scaling':'rope_mode','RoPE Factor':'rope_factor'}
    input_roles={'dt':'dtype_choice','qt':'quant_choice','l_mode':'load_mode','a_impl':'attn_impl','r_mode':'rope_mode','r_fac':'rope_factor'}
    runtime_ids={old:input_roles[name] for meta in functions if meta['name']=='on_load_model'
                 for old,name in zip(meta['inputs'],meta['names']) if name in input_roles}
    for bf,local,meta in zip(demo.fns.values(),local_flags,functions):
        for old,comp in zip(meta['inputs']+meta['outputs'],bf.inputs+bf.outputs):
            if old in values:
                comp.value=copy.deepcopy(values[old]);comp.constructor_args['value']=comp.value
            key=runtime_ids.get(old) or labels.get(getattr(comp,'label',None))
            hidden_quant=old in runtime_ids and runtime_ids[old]=='quant_choice'
            if key in options and (hidden_quant or not (key=='quant_choice' and str(options[key]).startswith('plan:'))):
                comp.value=options[key];comp.constructor_args['value']=comp.value
            if isinstance(comp,gr.State):CLIENT.state_ids[old]=comp._id
            if getattr(comp,'elem_id',None)=='nx-course-chooser':
                from . import projects
                comp.choices=projects.choices();comp.value=projects.current_id() or ''
                comp.constructor_args.update(choices=comp.choices,value=comp.value)
        if local:bf.preprocess=True;bf.postprocess=True
        bf.show_progress='hidden'
    from . import macmon
    macmon.MON.sample()
    live=__import__('bistro_local.workspace',fromlist=['runtime_state']).runtime_state()
    initial=macmon.telemetry_html(live.get('repo') or 'no model loaded',live.get('stats',''))
    for component in demo.blocks.values():
        if getattr(component,'elem_id',None)=='nx-telem-live':
            component.value=initial;component.constructor_args['value']=initial
    statefiles.write(paths.SETTINGS_DIR/'ui-host.json',{'pid':os.getpid(),'frameworks':[n for n in ('torch','transformers','mlx.core','scipy','trl') if n in sys.modules]})
    CLIENT.host=demo
    return demo


def launch():
    from .lean.server import main
    return main()


from .ui.module_settings import install_routes as _install_module_routes
_install_module_routes()


if __name__=='__main__':
    if len(sys.argv)>1 and sys.argv[1]=='--snapshot':
        export_snapshot(sys.argv[2]);sys.stdout.flush();sys.stderr.flush();os._exit(0)
    elif '--worker' in sys.argv:backend_worker()
    elif '--course-vectors' in sys.argv:
        from .course_vectors import batch
        i=sys.argv.index('--course-vectors');batch(sys.argv[i+1],sys.argv[i+2])
    else:launch()
