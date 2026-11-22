"""Explicit, private per-Course dataset backups. No uploads occur without both opt-ins."""
from __future__ import annotations
import io,json,re,threading,time
from pathlib import Path
from . import paths,projects as P,store as statefiles

_LOCK=threading.Lock();_STARTED=False


def _api():
    from huggingface_hub import HfApi
    from .account import token_in_memory
    return HfApi(token=token_in_memory())


def backup(cid=None,api=None):
    c=P.get(cid)
    if not c:raise ValueError('Open a Course first')
    opts=c['options']
    if not paths.settings().get('course_hub_backup') or not opts.get('backup'):
        raise ValueError('Private Hub backups are off. Enable the general switch and this Course first.')
    if c.get('dirty'):raise ValueError('Save the Course before backing it up')
    if not _LOCK.acquire(blocking=False):return 'A Course backup is already running'
    lock_file=None
    try:
        # Native UI and a live execution worker can overlap briefly. Serialize
        # backups across processes as well as across threads.
        try:
            import fcntl
            paths.SETTINGS_DIR.mkdir(parents=True,exist_ok=True)
            lock_file=(paths.SETTINGS_DIR/'course-backup.lock').open('a')
            try:fcntl.flock(lock_file.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:return 'A Course backup is already running'
        except ImportError:pass
        api=api or _api();who=api.whoami()
        weights=bool(opts.get('checkpoint_backup'))
        if weights and not who.get('isPro'):raise ValueError('Checkpoint backup requires verified Hugging Face Pro status')
        if opts.get('trace_format') in ('Embeddings','Both'):
            embedded=c.get('embeddings',{})
            if embedded.get('content_hash')!=P.activity_hash(c) or embedded.get('model')!=opts.get('embedding_model'):
                from .course_vectors import refresh_for_backup
                refresh_for_backup(c)
        repo=opts.get('repo') or f"{who['name']}/bistro-course-{c['id']}"
        if not re.fullmatch(r'[\w.-]+/[\w.-]+',repo):raise ValueError('Use a namespace/name for the private Course dataset')
        from huggingface_hub.errors import RepositoryNotFoundError
        try:info=api.repo_info(repo,repo_type='dataset')
        except RepositoryNotFoundError as e:
            if getattr(getattr(e,'response',None),'status_code',404)!=404:raise
            api.create_repo(repo,repo_type='dataset',private=True,exist_ok=False)
            info=api.repo_info(repo,repo_type='dataset')
        if getattr(info,'private',False) is not True:raise ValueError('The backup target must be private; choose a new private Course dataset')
        files=api.list_repo_files(repo,repo_type='dataset')
        if '.bistro-course.json' in files:
            from huggingface_hub import hf_hub_download
            marker=Path(hf_hub_download(repo,'.bistro-course.json',repo_type='dataset',token=api.token)).read_text()
            if json.loads(marker).get('course_id')!=c['id']:raise ValueError('That dataset belongs to a different Course')
        elif set(files)-{'README.md','.gitattributes'}:
            raise ValueError('Choose an empty private dataset or this Course’s existing backup')
        from huggingface_hub import CommitOperationAdd
        operations=[]
        def add(name,value):
            data=value if isinstance(value,bytes) else value.encode('utf-8')
            operations.append(CommitOperationAdd(path_in_repo=name,path_or_fileobj=io.BytesIO(data)))
        clean=P.clean(c);clean.pop('folder',None);clean.pop('dirty',None)
        add('course.json',json.dumps(clean,ensure_ascii=False))
        add('.bistro-course.json',json.dumps({'course_id':c['id'],'schema':'bistro-course/2'}))
        fmt=opts.get('trace_format','JSONL');configs=[]
        if fmt in ('JSONL','Both'):
            add('traces.jsonl',''.join(json.dumps(P.clean(e),ensure_ascii=False)+'\n' for e in c['events']))
            configs.append(('traces','traces.jsonl'))
        if fmt in ('Embeddings','Both'):
            embedded=c.get('embeddings',{})
            if not embedded.get('rows'):raise ValueError('Build Course embeddings before choosing an embedded backup')
            if embedded.get('model')!=opts.get('embedding_model'):raise ValueError('Rebuild the embeddings after changing their model')
            add('embeddings.jsonl',''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in embedded['rows']))
            add('embedding-provenance.json',json.dumps({k:v for k,v in embedded.items() if k!='rows'},ensure_ascii=False))
            configs.append(('embeddings','embeddings.jsonl'))
        card='---\nconfigs:\n'+''.join(f'  - config_name: {name}\n    data_files: {file}\n' for name,file in configs)+'---\n# Private Bistro Course\n\nOne recoverable project, with module snapshots, activity traces and declared artifacts.\n'
        add('README.md',card)
        if weights:
            for n,item in enumerate(c.get('artifacts',[])):
                if item.get('kind') not in ('adapter','checkpoint','training'):continue
                root=Path(item['path']).expanduser()
                for f in root.rglob('*') if root.is_dir() else [root]:
                    if not f.is_file() or f.is_symlink() or f.name.startswith('._'):continue
                    assets={'config.json','adapter_config.json','generation_config.json','tokenizer.json','tokenizer_config.json','special_tokens_map.json','added_tokens.json','vocab.json','merges.txt','tokenizer.model','spiece.model','chat_template.jinja','bistro_quant.json','model.safetensors.index.json'}
                    if f.suffix!='.safetensors' and f.name not in assets:continue
                    name=f'checkpoints/{n:04d}/'+str(f.relative_to(root) if root.is_dir() else Path(f.name))
                    if f.suffix=='.json':add(name,json.dumps(P.clean(json.loads(f.read_text())),ensure_ascii=False))
                    elif f.suffix=='.safetensors':operations.append(CommitOperationAdd(path_in_repo=name,path_or_fileobj=str(f)))
                    elif f.stat().st_size<8*2**20:add(name,P.clean(f.read_text()) if f.suffix in ('.txt','.jinja') else f.read_bytes())
        result=api.create_commit(repo,repo_type='dataset',operations=operations,commit_message=f"Course {c['title']} · revision {c['saved_revision']}")
        statefiles.write(Path(c['folder'])/'backup-status.json',{'repo':repo,'revision':c['saved_revision'],'time':time.time(),'commit':getattr(result,'oid',''),'status':'saved'})
        return f"Private backup saved · {repo} · revision {c['saved_revision']}"
    except Exception as e:
        statefiles.write(Path(c['folder'])/'backup-status.json',{'time':time.time(),'status':'error','error':P.clean(str(e))[:600]})
        raise
    finally:
        if lock_file is not None:lock_file.close()
        _LOCK.release()


def run_due(attempted,now=None):
    """Run only explicitly enabled, saved Course backups that are due."""
    now=time.time() if now is None else now
    if not paths.settings().get('course_hub_backup'):return
    for entry in P.entries():
        try:
            c=P.get(entry['id']);opts=c['options'];last=statefiles.read(Path(c['folder'])/'backup-status.json')
            if not opts.get('backup') or c.get('dirty') or not c['events'] or last.get('revision')==c['saved_revision']:continue
            due=max(last.get('time',c['created']),attempted.get(c['id'],0))+float(opts.get('interval_minutes',15))*60
            if now<due:continue
            attempted[c['id']]=now;backup(c['id'])
        except Exception:pass  # The error is retained in backup-status.json, never hidden as success.


def start_scheduler():
    global _STARTED
    if _STARTED:return
    _STARTED=True
    def run():
        attempted={}
        while True:
            time.sleep(10)
            run_due(attempted)
    threading.Thread(target=run,daemon=True,name='bistro-course-backups').start()
