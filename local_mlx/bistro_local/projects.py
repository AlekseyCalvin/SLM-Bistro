"""Courses are cross-module projects; recording and backup are explicit user choices.

The UI owns working copies. Execution workers emit activity events over RPC and never
silently create per-tab courses. Manual mode keeps changes in memory until Save.
"""
from __future__ import annotations
import contextlib,copy,hashlib,html,json,os,re,secrets,threading,time
from pathlib import Path
from . import paths,store as statefiles

LOCK=threading.RLock()
WORKING={};CONTEXTS={};PENDING={};CHAT_GROUPS={};EXECUTION=['local']
SECRET=re.compile(r'^(?:password|secret|api[_-]?key|access[_-]?token|hf[_-]?token|hub[_-]?token|authorization|openrouter[_-]?key)$',re.I)
FORMATS=('JSONL','Embeddings','Both')


def clean(value,key=''):
    if SECRET.match(str(key).replace(' ','_')):return '[redacted]'
    if isinstance(value,dict):return {str(k):clean(v,k) for k,v in value.items() if str(k)!='__type__'}
    if isinstance(value,(list,tuple)):return [clean(v) for v in value]
    if isinstance(value,str):
        value=re.sub(r'\bhf_[A-Za-z0-9]{16,}\b','[redacted]',value)
        value=re.sub(r'\bsk-[A-Za-z0-9_-]{20,}\b','[redacted]',value)
        value=re.sub(r'(?i)([?&](?:token|api_key|access_token|key)=)[^&\s]+',r'\1[redacted]',value)
        return value
    if isinstance(value,(int,float,bool,type(None))):return value
    try:
        from .courses import _default
        return clean(_default(value))
    except (TypeError,ValueError):return None


def registry():return statefiles.read(paths.SETTINGS_DIR/'course-library.json')
def _registry(**updates):return statefiles.update(paths.SETTINGS_DIR/'course-library.json',lambda v:dict(v,**updates))
def entries():return list(registry().get('courses',{}).values())
def default_folder():return str(Path(paths.settings().get('courses_folder') or paths.ROOT/'courses').expanduser())
def current_id():return registry().get('active','')

def get(cid=None,strict=False):
    cid=cid or current_id()
    if not cid:return None
    with LOCK:
        if cid not in WORKING:
            item=registry().get('courses',{}).get(cid)
            if not item:return None
            file=Path(item['folder'])/'course.json'
            if not file.is_file() and not statefiles.default_store().row('document',statefiles.default_store().document_key(file)):
                if strict:raise ValueError('Course folder is unavailable. Reconnect its drive or open its new folder.')
                return None
            c=statefiles.read(file)
            if c.get('schema')!='bistro-course/2':raise ValueError('This is not a Bistro Course project')
            c['dirty']=False;WORKING[cid]=c
        return WORKING[cid]


def choices():return [('Not recording','')]+[(x['title'],x['id']) for x in entries()]
def _register(c):
    def update(v):
        items=v.get('courses',{});items[c['id']]={k:c[k] for k in ('id','title','folder','updated')}
        return dict(v,courses=items)
    statefiles.update(paths.SETTINGS_DIR/'course-library.json',update)

def create(title,folder='',autosave=True):
    if not str(title).strip():raise ValueError('Give this Course a name')
    cid=statefiles.new_id()
    root=Path(folder or default_folder()).expanduser();dest=root/(re.sub(r'[^\w-]+','-',title.strip()).strip('-')[:60]+'-'+cid)
    c={'schema':'bistro-course/2','id':cid,'title':title.strip(),'folder':str(dest),'created':time.time(),'updated':time.time(),
       'revision':0,'saved_revision':0,'recording':True,'autosave':bool(autosave),'modules':{},'activities':[],'events':[],'artifacts':[],
       'workspace':{},'options':{'backup':False,'interval_minutes':15,'trace_format':'JSONL','repo':'','checkpoint_backup':False,
       'embedding_model':'','embedding_backend':'auto','use_in_chat':False},'embeddings':{},'pinned_context':'','dirty':True}
    with LOCK:WORKING[cid]=c;_registry(active=cid);save(cid)
    return c


def open_course(cid):
    if not cid:_registry(active='');return None
    c=get(cid,strict=True);_registry(active=cid);return c

def import_project(folder):
    p=Path(folder).expanduser();p=p/'course.json' if p.is_dir() else p
    # A saved SQLite Course can be reopened by folder without an export sidecar.
    # Existing manifests are imported by read(), never written back.
    c=statefiles.read(p)
    if c.get('schema')!='bistro-course/2':raise ValueError('Choose a Course folder with course.json')
    c['folder']=str(p.parent);c['dirty']=False
    statefiles.write(p,c)
    with LOCK:WORKING[c['id']]=c;_register(c);_registry(active=c['id'])
    return c


def import_legacy(file,folder=''):
    old=statefiles.read(Path(file).expanduser())
    if not old.get('tab') or not isinstance(old.get('state'),dict):raise ValueError('Choose an original per-module course JSON')
    c=create(old.get('title') or 'Imported activity',folder)
    event={'id':statefiles.new_id(),'module':old['tab'],'action':'Imported legacy activity','state':clean(old['state']),
           'time':old.get('updated',time.time()),'workspace':{},'legacy_log':clean(old.get('log',[]))}
    event.update(course_id=c['id'],kind='import')
    accept([event]);return c


def save(cid=None,modules=None,workspace=None):
    c=get(cid)
    if c is None:raise ValueError('Create or open a Course first')
    with LOCK:
        if (modules is not None and clean(modules)!=c.get('modules')) or (workspace is not None and clean(workspace)!=c.get('workspace')):c['revision']+=1
        if modules is not None:c['modules'].update(clean(modules))
        if workspace is not None:c['workspace']=clean(workspace)
        c['dirty']=True
        saved=dict(c,updated=time.time(),saved_revision=c['revision'],dirty=False)
        folder=Path(c['folder']);folder.mkdir(parents=True,exist_ok=True)
        statefiles.save_project(clean(saved))
        c.update(updated=saved['updated'],saved_revision=saved['saved_revision'],dirty=False)
        paths.clean_appledouble(folder)
    return c


def export_project(destination,cid=None):
    """Explicit portable Course export; requires a new folder and leaves sources intact."""
    c=get(cid)
    if c is None:raise ValueError('Create or open a Course first')
    saved=statefiles.read(Path(c['folder'])/'course.json')
    folder=Path(destination).expanduser();folder.mkdir(parents=True,exist_ok=False)
    statefiles._write_export(folder/'course.json',clean(saved))
    for name,rows in (('traces.jsonl',saved.get('events',[])),('embeddings.jsonl',saved.get('embeddings',{}).get('rows',[]))):
        with (folder/name).open('x',encoding='utf-8') as f:
            for row in rows:f.write(json.dumps(clean(row),ensure_ascii=False)+'\n')
    return folder


def configure(recording,autosave,backup,interval,trace_format,repo,weights,embedding_model,embedding_backend,use_in_chat,allow_backup):
    c=get()
    if c is None:raise ValueError('Create or open a Course first')
    if trace_format not in FORMATS:raise ValueError('Choose JSONL, Embeddings or Both')
    if not 1<=float(interval)<=1440:raise ValueError('Backup interval must be 1–1440 minutes')
    if weights:
        from .account import refresh_status
        if not refresh_status().get('pro'):raise ValueError('Checkpoint backup requires a verified Hugging Face Pro account')
    c.update(recording=bool(recording),autosave=bool(autosave))
    c['options'].update(backup=bool(backup),interval_minutes=float(interval),trace_format=trace_format,repo=str(repo).strip(),
          checkpoint_backup=bool(weights),embedding_model=str(embedding_model).strip(),embedding_backend=embedding_backend,use_in_chat=bool(use_in_chat))
    c['revision']+=1;c['dirty']=True
    paths.save_settings(course_hub_backup=bool(allow_backup))
    if c['autosave']:save()
    else:
        # Saving preferences must not silently commit manually held activity data.
        file=Path(c['folder'])/'course.json';saved=statefiles.read(file)
        saved.update(recording=c['recording'],autosave=False,options=copy.deepcopy(c['options']))
        statefiles.write(file,clean(saved))
    return c


def brief(c=None):
    c=c or get()
    if not c:return 'No Course selected · activity recording is off'
    return f"{c['title']} · {'recording' if c['recording'] else 'paused'} · {len(c['activities'])} activities · {'unsaved changes' if c.get('dirty') else 'saved'}"


def set_recording(value):
    c=get()
    if c is None:raise ValueError('Create or open a Course first')
    with LOCK:
        c['recording']=bool(value)
        statefiles.update(Path(c['folder'])/'course.json',lambda s:dict(s,recording=c['recording']))
    return c


def set_context(session,context):
    with LOCK:CONTEXTS[session]=context or {};EXECUTION[0]=session
def drain(session):
    with LOCK:return PENDING.pop(session,[])
def _session():
    try:
        from gradio.context import LocalContext
        r=LocalContext.request.get(None);return getattr(r,'session_hash',None) or EXECUTION[0]
    except Exception:return EXECUTION[0]


def refresh():
    c=get()
    if c and not c.get('dirty'):
        saved=statefiles.read(Path(c['folder'])/'course.json')
        if saved.get('saved_revision',0)>c.get('saved_revision',0):WORKING[c['id']]=saved


def native_snapshot():
    """Mirror unsaved Course work across an on-demand native runtime restart."""
    with LOCK:
        working = {cid: clean(c) for cid, c in WORKING.items() if c.get('dirty')}
        revisions = {cid: c.get('revision', 0) for cid, c in WORKING.items()}
        groups = [[cid, sid, value] for (cid, sid), value in CHAT_GROUPS.items()]
        return {'working': working, 'revisions': revisions, 'groups': groups}


def native_restore(snapshot):
    """Restore only Courses still registered at their original folders."""
    if not isinstance(snapshot, dict):
        return
    registered = registry().get('courses', {})
    with LOCK:
        for cid, course in snapshot.get('working', {}).items():
            item = registered.get(cid, {})
            if (isinstance(course, dict) and course.get('id') == cid and
                course.get('schema') == 'bistro-course/2' and item.get('folder') == course.get('folder') and
                (cid not in WORKING or course.get('revision', 0) > WORKING[cid].get('revision', 0))):
                WORKING[cid] = copy.deepcopy(course)
        for row in snapshot.get('groups', []):
            if isinstance(row, list) and len(row) == 3 and row[0] in registered:
                CHAT_GROUPS[(row[0], row[1])] = row[2]


def capture(module,action,state,artifacts=None):
    sid=_session();ctx=CONTEXTS.get(sid)
    if ctx is None:
        c=get();ctx={'id':c['id'],'recording':c['recording']} if c else {}
    if not ctx.get('id') or not ctx.get('recording'):return
    name=action.lower().replace('_',' ')
    if name in ('on user submit','on unload','on clear','request stop generation') or name.startswith('stop'):
        if 'clear' in name:CHAT_GROUPS.pop((ctx['id'],sid),None)
        return
    label={'on chat generate':'Chat reply','run cpu training':'Fine-tune model','on probe':'Probe SAE','on read':'Read activations','on reconstruct':'Reconstruct activations','on fit':'Fit manifold','on compare':'Compare activations','on collect':'Collect activations'}.get(name,action)
    event={'id':statefiles.new_id(),'course_id':ctx['id'],'module':module,'action':label,'callback':action,'state':clean(state),
           'artifacts':clean(artifacts or []),'time':time.time()}
    if module=='bistro' and 'chat' in name and 'generat' in name:
        event['kind']='conversation';event['group']=ctx.get('conversation_group') or CHAT_GROUPS.setdefault((ctx['id'],sid),secrets.token_hex(8))
    else:event['kind']='training' if module=='atelier' else 'probe'
    from . import workspace
    event['workspace']=clean(workspace.active())
    if os.environ.get('BISTRO_UI_BACKEND')=='1':
        with LOCK:PENDING.setdefault(sid,[]).append(event)
    else:accept([event])


def _text(value):
    if isinstance(value,str):return html.unescape(re.sub(r'<[^>]+>',' ',value))
    if isinstance(value,list):return '\n'.join(_text(x) for x in value)
    if isinstance(value,dict):
        if value.get('role'):return str(value.get('role'))+': '+_text(value.get('content',''))
        return '\n'.join(_text(v) for k,v in value.items() if k not in ('metadata','options') and not SECRET.match(k))
    return ''


def accept(events):
    for event in events or []:
        c=get(event.get('course_id'))
        if c is None or not c.get('recording'):continue
        with LOCK:
            e=clean(event);module=e['module'];c['modules'].setdefault(module,{}).update(e.get('state') or {})
            c['workspace']=e.get('workspace') or c['workspace']
            e['text']=(module+' · '+e['action']+'\n'+_text(e.get('state',{})))[:24000]
            c['events'].append(e)
            group=e.get('group');existing=next((a for a in c['activities'] if group and a.get('group')==group),None)
            summary={k:e[k] for k in ('id','module','action','kind','time','text') if k in e};summary['group']=group
            if existing:existing.update(summary)
            else:c['activities'].append(summary)
            for artifact in e.get('artifacts',[]):add_artifact(artifact,c)
            c['revision']+=1;c['updated']=time.time();c['dirty']=True
            if c['autosave']:save(c['id'])


def add_artifact(item,c=None):
    c=c or get()
    if not c:return
    if isinstance(item,str):item={'path':item,'kind':'reference'}
    path=str(item.get('path',''))
    if path and not any(a['path']==path for a in c['artifacts']):c['artifacts'].append(clean(item))


def context_info(query='',session=None):
    c=get()
    if not c:return {}
    text=''
    if c['options'].get('use_in_chat'):
        hits=search(query,c['id'],limit=4) if query else []
        text=c.get('pinned_context','') or '\n\n'.join(f"[{h['module']} · {h['action']}] {h['text'][:1800]}" for h in hits)
    group=CHAT_GROUPS.setdefault((c['id'],session or _session()),secrets.token_hex(8))
    return {'id':c['id'],'recording':c['recording'],'title':c['title'],'context_text':text,'revision':c['revision'],'dirty':c.get('dirty',False),'conversation_group':group}


def activity_hash(c):return hashlib.sha256(json.dumps([(a['id'],a.get('text','')) for a in c['activities']],ensure_ascii=False).encode()).hexdigest()


def search(query,cid=None,limit=8,query_vector=None):
    c=get(cid)
    if not c or not query.strip():return []
    words=set(re.findall(r'\w+',query.lower()));rows={x['id']:x for x in c['activities']};scores={}
    for aid,a in rows.items():
        text=(a.get('text') or '').lower();score=sum(text.count(w) for w in words)/max(1,len(text)**.3)
        if score:scores[aid]=score
    if query_vector is not None:
        import math
        q=[float(x) for x in query_vector];qn=math.sqrt(sum(x*x for x in q)) or 1
        for row in c.get('embeddings',{}).get('rows',[]):
            v=row['vector']
            if len(q)!=len(v):raise ValueError('Query embedding dimensions differ from the Course index')
            sim=sum(a*b for a,b in zip(q,v))/(qn*(math.sqrt(sum(x*x for x in v)) or 1))
            scores[row['id']]=sim
    return [dict(rows[aid],score=score) for aid,score in sorted(scores.items(),key=lambda x:x[1],reverse=True)[:int(limit)] if aid in rows]


def build_vectors(embed,model,provenance=None,cid=None):
    c=get(cid)
    if c is None:raise ValueError('Open a Course first')
    acts=list(c['activities']);vectors=embed([a.get('text','') for a in acts]) if acts else []
    if len(vectors)!=len(acts):raise ValueError('Embedding count does not match the Course activities')
    rows=[{'id':a['id'],'text':a.get('text',''),'module':a['module'],'vector':[float(x) for x in v]} for a,v in zip(acts,vectors)]
    dims={len(r['vector']) for r in rows}
    if len(dims)>1:raise ValueError('Embedding dimensions must be consistent')
    c['embeddings']={'model':model,'provenance':provenance or {},'dimensions':next(iter(dims),0),'revision':c['revision'],'content_hash':activity_hash(c),'rows':rows}
    c['revision']+=1;c['dirty']=True
    if c['autosave']:save(c['id'])
    return c['embeddings']


def pin_context(hits):
    c=get()
    if not c:raise ValueError('Open a Course first')
    c['pinned_context']='\n\n'.join(f"[{h['module']} · {h['action']}] {h['text'][:2500]}" for h in hits)
    c['options']['use_in_chat']=True;c['dirty']=True;c['revision']+=1
    if c['autosave']:save()
    return 'Selected Course passages will accompany subsequent chat turns.'
