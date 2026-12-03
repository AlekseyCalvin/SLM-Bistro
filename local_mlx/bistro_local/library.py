"""Real-file library, explicit lossless cache migration, and transactional download leases.

The index lives in settings, never inside a model. Legacy caches are read in place until migrate() is explicitly
called. A successful load renames staging on the same volume; open mmap/stream descriptors remain valid.
"""
from __future__ import annotations

import contextlib
import functools
import hashlib
import inspect
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import threading
import time
import uuid

from . import paths, statefiles

KINDS = {'model':'models','dataset':'datasets','adapter':'adapters','run':'runs','tokenizer':'tokenizers'}
_LOCK = threading.RLock()
_CONTEXT = threading.local()
_LEASES = {}  # active never-kept copies: released only after their runtime closes its file readers


@contextlib.contextmanager
def inference_request(spec):
    previous = getattr(_CONTEXT, "spec", None)
    _CONTEXT.spec = spec
    try:
        yield
    finally:
        _CONTEXT.spec = previous


def using_inference_request():
    return getattr(_CONTEXT, "spec", None) is not None


def _remove_tree(p):
    # On exFAT unlinking a file can also remove its AppleDouble twin. scandir may have yielded both.
    def error(fn, path, exc):
        if not isinstance(exc,FileNotFoundError):
            raise exc
    shutil.rmtree(p,onexc=error)


def _index():
    return paths.SETTINGS_DIR/'file-library.json'


@contextlib.contextmanager
def _index_locked():
    with _LOCK:
        if getattr(_CONTEXT,'index_depth',0):
            yield
            return
        paths.SETTINGS_DIR.mkdir(parents=True,exist_ok=True)
        with (paths.SETTINGS_DIR/'library.lock').open('a+b') as lock:
            try:
                import fcntl
            except ImportError:
                fcntl = None
            if fcntl:fcntl.flock(lock,fcntl.LOCK_EX)
            _CONTEXT.index_depth = 1
            try:yield
            finally:
                _CONTEXT.index_depth = 0
                if fcntl:fcntl.flock(lock,fcntl.LOCK_UN)


def _change(fn):
    with _index_locked():
        return statefiles.update(_index(),fn)


def _serialized(fn):
    @functools.wraps(fn)
    def call(*a,**k):
        with _index_locked():return fn(*a,**k)
    return call


def _entries():
    return statefiles.read(_index()).get('items', [])


def _record(entry):
    _change( lambda d:dict(d, items=[x for x in d.get('items',[]) if x['path'] != entry['path']]+[entry]))
    return entry


def policy(value=None):
    if value is not None:
        if value not in ('after_success','always','never'):
            raise ValueError('keep_downloads must be after_success, always or never')
        paths.save_settings(keep_downloads=value)
    return paths.settings().get('keep_downloads','after_success')


def target(repo, kind='model', root=None):
    identifier = PurePosixPath(repo)
    parts = identifier.parts
    if identifier.is_absolute() or kind not in KINDS or len(parts) != 2 or any(x in ('.','..') or x.startswith('.') for x in parts) or '\\' in repo:
        raise ValueError('A library repository must have the form owner/name')
    base = paths.folder(KINDS[kind]) if root is None else paths.library_folder(KINDS[kind], root)
    return base/parts[0]/parts[1]


def _files(p):
    """Hub filenames and resolved bytes. Ignore metadata/twins; refuse directory symlinks and traversal."""
    p = Path(p)
    out = {}
    for root, dirs, files in os.walk(p, followlinks=False):
        dirs[:] = [d for d in dirs if not d.startswith(('.', '__')) and not Path(root,d).is_symlink()]
        for name in files:
            if name.startswith('._') or name == '.DS_Store':
                continue
            f = Path(root,name)
            if f.is_file():
                out[str(f.relative_to(p))] = f.stat().st_size
    return out


def _verify(p, manifest):
    for name, size in manifest.items():
        rel = PurePosixPath(name)
        if rel.is_absolute() or '..' in rel.parts:
            raise ValueError('Unsafe Hub filename')
        f = p/name
        if not f.is_file() or f.is_symlink() or f.stat().st_size != size:
            raise ValueError(f'Size verification failed: {name}; source retained')


def _copy_verified(src, dst):
    manifest = _files(src)
    if not manifest:
        raise ValueError(f'No downloaded files in {src}; source retained')
    for name, size in manifest.items():
        f, out = src/name, dst/name
        out.parent.mkdir(parents=True,exist_ok=True)
        if out.exists():
            # Same-sized but different content must never silently replace a checkpoint.
            if out.stat().st_size != size or _sha(f) != _sha(out):
                raise ValueError(f'Existing destination differs: {out}; source retained')
        else:
            shutil.copyfile(f,out)  # follows source blob links; no symlinks/xattrs on exFAT
    _verify(dst,manifest)
    paths.clean_appledouble(dst)
    return manifest


def _sha(p):
    h = hashlib.sha256()
    with p.open('rb') as f:
        while data := f.read(4 << 20):
            h.update(data)
    return h.hexdigest()


def legacy():
    """Known caches only; never scan unrelated external drives."""
    out = []
    for cache in paths.hub_caches():
        for prefix, kind in (('models--','model'),('datasets--','dataset')):
            for repo in sorted(cache.glob(prefix+'*')):
                if not repo.is_dir() or repo.name.startswith('._'):
                    continue
                rid = repo.name[len(prefix):].replace('--','/')
                snaps = [s for s in (repo/'snapshots').glob('*') if s.is_dir() and not s.name.startswith('.')]
                if not snaps:
                    out.append({'id':rid,'kind':kind,'path':str(repo),'cache_repo':str(repo),'revision':None})
                for s in snaps:
                    out.append({'id':rid,'kind':'adapter' if (s/'adapter_config.json').is_file() else kind,'path':str(s),'cache_repo':str(repo),'revision':s.name})
    return out


def locate(repo, kind='model', revision=None):
    try:
        p = target(repo,kind)
    except ValueError:
        return None
    entries = _entries()
    if not revision:
        main = next((e for e in entries if e['id']==repo and e['path']==str(p)),None)
        if main and p.is_dir():
            try:_verify(p,main.get('manifest') or _files(p))
            except ValueError:pass
            else:return p
    for e in entries:
        if e['id']==repo and e['kind'] in ((kind,'adapter') if kind=='model' else (kind,)) and (not revision or e.get('revision')==revision) and Path(e['path']).is_dir():
            if not revision and e['path']!=str(p) and not e.get('primary'):continue
            try:_verify(Path(e['path']),e.get('manifest') or _files(Path(e['path'])))
            except ValueError:continue
            return Path(e['path'])
    for root in paths.library_roots() if not revision else ():
        p = target(repo, kind, root)
        if not (p.is_dir() and _files(p)):
            continue
        try:
            if kind=='model':
                from .imports import _st_header
                safes=list(p.glob('*.safetensors'))
                for f in safes:
                    with f.open('rb') as stream:header_bytes=int.from_bytes(stream.read(8),'little')
                    header=_st_header(f)
                    if 8+header_bytes+max((t['data_offsets'][1] for n,t in header.items() if n!='__metadata__'),default=0)>f.stat().st_size:
                        raise ValueError('Incomplete weights')
                if not safes and not any(f.suffix in ('.bin','.pt','.pth','.gguf') for f in p.iterdir()):
                    raise ValueError('No weights')
            return p
        except (OSError,ValueError,KeyError,__import__('struct').error):
            pass
    choices = [e for e in legacy() if e['id']==repo and e['kind'] in ((kind,'adapter') if kind=='model' else (kind,)) and (not revision or e['revision']==revision)]
    # Honor main rather than lexical hash order.
    choices.sort(key=lambda e:(Path(e['cache_repo'])/'refs'/'main').is_file() and
                 (Path(e['cache_repo'])/'refs'/'main').read_text().strip()==e['revision'],reverse=True)
    for e in choices:
        p = Path(e['path'])
        if kind=='model' and not any(f.endswith(('.safetensors','.bin','.gguf','.pt','.pth')) for f in _files(p)):
            continue
        indices = list(p.glob('*.safetensors.index.json'))
        if all(all((p/f).is_file() for f in set(json.loads(i.read_text()).get('weight_map',{}).values())) for i in indices):
            return p
    return None


@_serialized
def migrate(*, execute=False, sources=None):
    """Explicit only. Preserve every revision; verify all plain destination sizes before deleting any cache repo.

    Sources select exact cache-repo paths from the preview. Shared blob targets outside a repo are never removed.
    A source containing incomplete blobs, dangling links, or conflicting files is retained in its entirety.
    """
    rows = legacy()
    if sources is not None:
        wanted = {str(Path(p).resolve()) for p in sources}
        rows = [e for e in rows if str(Path(e['cache_repo']).resolve()) in wanted]
        if wanted - {str(Path(e['cache_repo']).resolve()) for e in rows}:
            raise ValueError('Choose exact legacy cache paths from the migration preview')
    grouped = {}
    for e in rows:
        grouped.setdefault(e['cache_repo'],[]).append(e)
    report = []
    for source, entries in grouped.items():
        destinations = []
        if any(e['revision'] is None for e in entries):
            report.append({'source':source,'copies':[],'status':'retained','removed':False,'error':'No complete snapshot; downloaded files retained for recovery or explicit deletion'})
            continue
        main_ref = Path(source)/'refs'/'main'
        main = main_ref.read_text().strip() if main_ref.is_file() else entries[-1]['revision']
        for e in entries:
            dst = target(e['id'],e['kind'])
            if e['revision'] != main:
                dst = dst.with_name(dst.name+'--revision-'+e['revision'])
            destinations.append(dict(e,destination=str(dst)))
        row = {'source':source,'copies':destinations,'status':'planned','removed':False}
        if execute:
            try:
                _protect(Path(source))
                # Refuse cleanup of incomplete/unknown cache data. It is still visible and deletable explicitly.
                if any(f.name.endswith('.incomplete') for f in Path(source).rglob('*')) or any(f.is_symlink() and not f.exists() for f in Path(source).rglob('*')):
                    raise ValueError('Incomplete download present; source retained')
                represented = {f.resolve() for e in destinations for f in Path(e['path']).rglob('*') if f.is_file()}
                for blob in (Path(source)/'blobs').glob('*'):
                    if blob.is_file() and not blob.name.startswith('._') and blob.resolve() not in represented:
                        # exFAT caches can contain a plain snapshot copy as well as the original blob.
                        same = [p for p in represented if p.stat().st_size==blob.stat().st_size]
                        digest = _sha(blob)
                        if not any(_sha(p)==digest for p in same):
                            raise ValueError('Unreferenced downloaded blob present; source retained')
                transient = 0
                for e in destinations:
                    dst=Path(e['destination'])
                    cluster=128 << 10 if paths.fs_type(dst)=='exfat' else 4096
                    transient += sum((size+cluster-1)//cluster*cluster for name,size in _files(Path(e['path'])).items() if not (dst/name).exists())
                reason=paths.check_budget('root',transient)
                if reason:raise ValueError('Migration needs verified-copy headroom; source retained. '+reason)
                for e in destinations:
                    src, dst = Path(e['path']), Path(e['destination'])
                    manifest = _copy_verified(src,dst)
                    _record({'id':e['id'],'kind':e['kind'],'path':str(dst),'source':'hub',
                             'revision':e['revision'],'primary':e['revision']==main,'last_used':0,'status':'kept','manifest':manifest})
                # Verify a second time against the still-existing sources immediately before deleting.
                for e in destinations:
                    _verify(Path(e['destination']),_files(Path(e['path'])))
                _remove_tree(source)
                row.update(status='migrated',removed=True)
            except Exception as exc:
                row.update(status='retained',error=str(exc))
        report.append(row)
    return {'executed':bool(execute),'items':report}


def _patterns(files, gguf_file=''):
    names = [x['name'] for x in files]
    safe = any(n.endswith('.safetensors') for n in names)
    weights = ('.safetensors',) if safe else ('.bin','.pt','.pth')
    chosen = [n for n in names if not Path(n).name.startswith('._') and
              (n.endswith(weights+('.json','.py','.txt','.model','.tiktoken','.jinja','.md')) or n in ('.gitattributes',))]
    if gguf_file:
        chosen = [n for n in chosen if not n.endswith(weights)] + [gguf_file]
    elif not safe and not any(n.endswith(weights) for n in names):
        gg = [n for n in names if n.endswith('.gguf')]
        if len(gg)==1:
            chosen += gg
        elif gg:
            raise ValueError('Choose one GGUF file in the model settings')
    # Avoid duplicate alternate-framework weight trees; primary files keep exact Hub names.
    return [n for n in chosen if not n.startswith(('onnx/','openvino/','.cache/'))]


class Lease:
    def __init__(self, repo, kind='model', token=None, gguf_file='', revision=None, allow_patterns=None):
        self.repo,self.kind,self.token,self.gguf_file,self.revision = repo,kind,token,gguf_file,revision
        self.allow_patterns = allow_patterns
        self.stage = None
        self.path = None
        self.manifest = {}
        self.keep = policy()
        self.requested_revision = revision
        self.downloaded = False

    def prepare(self):
        from . import progress as P
        local = Path(self.repo).expanduser()
        if local.exists() or ':' in self.repo:
            self.path = local if local.exists() else self.repo
            return self.path
        active_lease = next((x for x in _LEASES.values() if x.repo == self.repo and x.path and
                             x.requested_revision == self.requested_revision and x.gguf_file == self.gguf_file
                             and Path(x.path).exists()), None)
        existing = active_lease.path if active_lease else locate(self.repo,self.kind,self.revision)
        if existing and self.gguf_file and not (existing / self.gguf_file).is_file():
            existing = None
        if existing:
            self.path = existing
            entry = next((e for e in _entries() if e['path']==str(existing)),{})
            self.kind = entry.get('kind', 'adapter' if (existing/'adapter_config.json').is_file() else self.kind)
            return existing
        paths.install_download_cleaner()
        from huggingface_hub import HfApi, hf_hub_download
        P.stage('resolve',detail=self.repo)
        info = HfApi(token=self.token).repo_info(self.repo,repo_type='dataset' if self.kind=='dataset' else 'model',
                                               revision=self.revision,files_metadata=True)
        self.revision = info.sha
        files = [{'name':s.rfilename,'bytes':s.size} for s in info.siblings or []]
        if self.kind=='model' and any(x['name']=='adapter_config.json' for x in files):self.kind='adapter'
        names = [x['name'] for x in files] if self.kind=='dataset' else _patterns(files,self.gguf_file)
        if self.allow_patterns is not None:
            import fnmatch
            names = [f['name'] for f in files if any(fnmatch.fnmatch(f['name'],pattern) for pattern in self.allow_patterns)]
        self.manifest = {f['name']:f['bytes'] for f in files if f['name'] in names}
        if any(n is None for n in self.manifest.values()):
            raise ValueError('Hub did not provide file sizes; retry registration before downloading')
        if not self.manifest:
            raise ValueError('No loadable files found; choose a model checkpoint')
        self._stage_download()
        P.stage('download',total=sum(self.manifest.values()),download_total=sum(self.manifest.values()),unit='bytes',destination=str(self.stage),completed=0)
        try:
            completed = 0
            total = sum(self.manifest.values())
            for name, size in self.manifest.items():
                P.stage("download", file=name, file_completed=0, file_total=size, completed=completed,
                        total=total, unit="bytes", detail=name, speed_bps=None)
                hf_hub_download(self.repo, name, repo_type="dataset" if self.kind == "dataset" else "model",
                                revision=info.sha, token=self.token, local_dir=self.stage,
                                tqdm_class=P.file_download_tqdm(name, size, completed, total))
                _verify(self.stage, {name: size})
                completed += size
                P.stage("download", file=name, file_completed=size, file_total=size, completed=completed,
                        total=total, unit="bytes", detail=name)
            shutil.rmtree(self.stage/'.cache',ignore_errors=True)
            paths.clean_appledouble(self.stage)
            _verify(self.stage,self.manifest)
            P.stage('download',completed=sum(self.manifest.values()),total=sum(self.manifest.values()),unit='bytes')
            if self.keep=='always':
                self.commit()
        except BaseException:
            self.fail()
            raise
        return self.path

    @_serialized
    def _stage_download(self):
        from .engine.storage import choose_root

        self.root = choose_root(self.manifest, KINDS[self.kind], _entries())
        destination = paths.library_folder(KINDS[self.kind], self.root)
        base = self.root
        if paths.existing_parent(destination).stat().st_dev != paths.existing_parent(base).stat().st_dev:
            base = destination
        self.stage = base / '.staging' / uuid.uuid4().hex
        self.stage.mkdir(parents=True)
        self.path = self.stage
        self.downloaded = True
        _record({'id':self.repo,'kind':self.kind,'path':str(self.stage),'source':'hub','revision':self.revision,
                 'last_used':time.time(),'status':'staging','pid':os.getpid(),'active_load':True,'manifest':self.manifest,
                 'job':os.environ.get('BISTRO_JOB'),'keep':self.keep})

    @_serialized
    def commit(self):
        if not self.stage:
            return self.path
        _verify(self.stage,self.manifest)
        dst = target(self.repo,self.kind,getattr(self, 'root', None))
        if dst.exists() and (self.requested_revision or self.gguf_file):
            variant = hashlib.sha256((str(self.revision) + "|" + self.gguf_file).encode()).hexdigest()[:12]
            dst = dst.parent / (dst.name + "-" + variant)
        dst.parent.mkdir(parents=True,exist_ok=True)
        if dst.exists():
            raise ValueError(f'Library target already exists: {dst}; staging retained')
        old = str(self.stage)
        self.stage.rename(dst)
        _change(lambda d:dict(d,items=[x for x in d.get('items',[]) if x['path']!=old]))
        _record({'id':self.repo,'kind':self.kind,'path':str(dst),'source':'hub','revision':self.revision,
                 'last_used':time.time(),'status':'kept','primary':not bool(self.requested_revision),'pid':os.getpid(),'active_load':True,'manifest':self.manifest,
                 'job':os.environ.get('BISTRO_JOB'),'keep':self.keep})
        self.path,self.stage = dst,None
        paths.clean_appledouble(dst)
        return dst

    def success(self, bundle=None):
        old = str(self.path)
        if self.stage and self.keep=='after_success':
            self.commit()
        if bundle is not None:
            _rebase_runtime(old,str(self.path),bundle)
            # A reload can reuse a never-kept source. Transfer its lease before retiring the old bundle.
            for key,lease in list(_LEASES.items()):
                if str(lease.path)==str(self.path):
                    _LEASES.pop(key,None);_LEASES[(id(bundle),lease.repo)] = lease
            bundle._library_id = self.repo
            bundle._library_path = str(self.path)
            # Renaming preserves open weight descriptors. Update paths used to open files on later requests.
            for key in ('repo_id','repo','path','stream_src'):
                value = getattr(bundle,key,None)
                if isinstance(value,str) and (value==old or value.startswith(old+'/')):
                    setattr(bundle,key,str(self.path)+value[len(old):])
            for key in ('active_adapters',):
                value = getattr(bundle,key,None)
                if isinstance(value,list):setattr(bundle,key,[str(self.path)+v[len(old):] if isinstance(v,str) and (v==old or v.startswith(old+'/')) else v for v in value])
            if self.stage:
                _LEASES[(id(bundle),self.repo)] = self
        for e in _entries():
            if e['path']==str(self.path):
                facts = e.get('facts',{})
                if self.kind in ('model','adapter'):
                    try:
                        from .registration import resolve
                        facts = resolve(str(self.path))
                    except Exception as exc:facts={'error':str(exc)}
                _record(dict(e,last_used=time.time(),status='temporary' if self.stage else 'kept',active_load=False,facts=facts))
        return self.path

    def fail(self):
        if not self.stage and self.path:
            for e in _entries():
                if e['path']==str(self.path) and e.get('active_load'):_record(dict(e,active_load=False))
        if self.stage and self.stage.exists():
            _remove_tree(self.stage)
            _change(lambda d:dict(d,items=[x for x in d.get('items',[]) if x['path']!=str(self.stage)]))
            from . import progress as P
            P.update(cleanup='Staging removed; library and existing downloads kept.')


def _rebase_runtime(old, new, bundle):
    if old == new:
        return
    import sys
    for name in ('bistro.engine','bistro_local.mlx_engine'):
        module = sys.modules.get(name)
        engine = getattr(module,'ENGINE',None) or getattr(module,'MLX',None)
        cache = getattr(engine,'cache',None)
        if isinstance(cache,dict):
            for key,b in list(cache.items()):
                if b is bundle and isinstance(key,str) and old in key:
                    replacement = key.replace(old,new)
                    cache[replacement] = cache.pop(key)
                    if getattr(engine,'current_key',None)==key:
                        engine.current_key = replacement
    if isinstance(getattr(bundle,'key',None),str):
        bundle.key = bundle.key.replace(old,new)


def release(bundle):
    if getattr(_CONTEXT,'depth',0):
        pending = getattr(_CONTEXT,'deferred',[])
        pending.append(id(bundle));_CONTEXT.deferred = pending
        return
    release_id(id(bundle))


def release_id(identifier):
    for key,lease in list(_LEASES.items()):
        if key[0]==identifier:
            _LEASES.pop(key,None)
            lease.fail()


def wrap_unloader(fn, current):
    @functools.wraps(fn)
    def unload(*a,**k):
        previous = current()
        result = fn(*a,**k)
        release(previous)
        return result
    return unload


def _identities(p):
    resolved = p.resolve()
    identities = {e['id'] for e in _entries() if Path(e['path']).resolve()==resolved or resolved in Path(e['path']).resolve().parents}
    for parent in (p,*p.parents):
        if parent.name.startswith(('models--','datasets--')):
            identities.add(parent.name.split('--',1)[1].replace('--','/'))
    for folder in ('models','datasets','adapters'):
        try:
            parts=resolved.relative_to(paths.folder(folder).resolve()).parts
            if len(parts)>=2:identities.add('/'.join(parts[:2]))
        except ValueError:pass
    return identities


def _protect(p):
    identities = _identities(p)
    for e in _entries():
        if e.get('active_load') and (Path(e['path']).resolve()==p.resolve() or p.resolve() in Path(e['path']).resolve().parents):
            if not e.get('pid'):continue
            try:os.kill(int(e['pid']),0)
            except (OSError,ValueError):pass
            else:raise ValueError('Wait for this load to finish before changing its files')
    state = statefiles.read(paths.SETTINGS_DIR/'runtime-state.json')
    try:
        os.kill(int(state.get('pid') or 0),0)
        live = bool(state.get('pid'))
    except (OSError, ValueError):
        live = False
    protected = state.get('protected_paths',[]) + [state.get('repo',''),state.get('path','')]
    for lease in _LEASES.values():
        protected.append(str(lease.path))
    if live and state.get('repo') in identities:
        raise ValueError('Unload this model or stop its run before deleting or migrating its files')
    if live or _LEASES:
        for raw in protected:
            if raw and Path(raw).is_absolute():
                q = Path(raw).resolve()
                if q==p.resolve() or p.resolve() in q.parents or q in p.resolve().parents:
                    raise ValueError('Unload this model or stop its run before deleting or migrating its files')
    # Training is a separate process; its spec names both the model and output folder.
    for d in (paths.SETTINGS_DIR/'jobs').glob('*'):
        if not d.is_dir() or d.name.startswith('._'):continue
        job = statefiles.read(d/'status.json')
        spec = statefiles.read(d/'spec.json')
        if job.get('state') in ('start','running','load','data','train','stopping'):
            if spec.get('model') in identities:
                raise ValueError('Stop the run before changing its files')
            inputs = statefiles.read(d/'inputs.json').get('paths',[])
            for raw in (spec.get('model'),spec.get('data'),spec.get('judge'),spec.get('output_dir'),str(d),*inputs):
                if raw and Path(raw).is_absolute() and (Path(raw).resolve()==p.resolve() or p.resolve() in Path(raw).resolve().parents):
                    raise ValueError('Stop the run before changing its files')


def _allocated(p):
    # Hub snapshots may link to a shared blob store on another filesystem. Count each resolved inode once.
    seen, total = set(), 0
    for f in ([p] if p.is_file() else p.rglob('*')):
        if f.is_file():
            st = f.stat()
            key = (st.st_dev,st.st_ino)
            if key not in seen:
                seen.add(key);total += paths._alloc(st)
    return total


def inventory():
    rows, seen = [], set()
    legacy_rows = {}
    for x in legacy():
        legacy_rows.setdefault(x['cache_repo'],dict(x,path=x['cache_repo'],fact_path=x['path'],source='legacy-cache',status='legacy',last_used=0))
    candidates = _entries()+list(legacy_rows.values())
    for e in statefiles.read(paths.SETTINGS_DIR/'library.json').get('items',[])+list(paths.settings().get('local_models') or []):
        candidate = e.get('path') or e.get('id','')
        if Path(candidate).is_absolute() and Path(candidate).exists():
            candidates.append(dict(e,id=e.get('id') or candidate,path=candidate,kind='model' if e.get('kind')=='gguf' else e.get('kind','model'),source='imported',status='external'))
    for kind, folder in KINDS.items():
        bases = dict.fromkeys(paths.library_folder(folder, root) for root in paths.library_roots())
        for base in (p for p in bases if p.exists()):
            for p in base.iterdir():
                if p.name.startswith('.') or not p.is_dir():
                    continue
                if any((p/n).exists() for n in ('config.json','adapter_config.json','spec.json','run.json')) or any(p.glob('*.safetensors')) or kind=='run':
                    candidates.append({'id':p.name,'kind':kind,'path':str(p),'source':'local','status':'kept'})
                else:
                    for child in p.iterdir():
                        if child.is_dir() and not child.name.startswith('.'):
                            candidates.append({'id':p.name+'/'+child.name,'kind':kind,'path':str(child),'source':'hub','status':'kept'})
    for base in (paths.folder('lms'),paths.folder('vlms'),paths.MLX_DIR,paths.folder('quantized')):
        if base.exists():
            candidates.extend({'id':p.name,'kind':'model','path':str(p),'source':'legacy-folder','status':'kept'}
                              for p in base.iterdir() if p.is_dir() and not p.name.startswith('.') and p.name!='hub')
    # Interrupted/failed staging remains discoverable even after an unclean process exit.
    candidates.extend({'id':p.name,'kind':'model','path':str(p),'source':'staging','status':'interrupted'}
                      for root in paths.library_roots() for p in (root/'.staging').glob('*') if p.is_dir())
    candidates.extend({'id':p.name,'kind':'run','path':str(p),'source':'run','status':statefiles.read(p/'status.json').get('state','unknown')}
                      for p in (paths.SETTINGS_DIR/'jobs').glob('*') if p.is_dir())
    for e in candidates:
        p = Path(e['path'])
        if not p.exists() or str(p.resolve()) in seen:
            continue
        seen.add(str(p.resolve()))
        row = {k:v for k,v in e.items() if k!='manifest'}
        row.update(root=next((str(root) for root in sorted(paths.library_roots(), key=lambda root: -len(root.parts))
                              if p.resolve().is_relative_to(root)), None),
                   size_on_disk=_allocated(p),size_bytes=p.stat().st_size if p.is_file() else sum(_files(p).values()),last_used=e.get('last_used') or p.stat().st_mtime,
                   format='unknown',quantization=None)
        if e['kind'] in ('model','adapter'):
            try:
                from .registration import resolve
                facts = resolve(e.get('fact_path') or str(p))
                row.update(format=facts['format'],quantization=facts['quantization'])
            except Exception as exc:
                row['error'] = str(exc)
        rows.append(row)
    return {'items':rows,'keep_downloads':policy(),'migration_available':any(r.get('status')=='legacy' for r in rows)}


@_serialized
def delete(path, *, trash=True):
    p = Path(path).expanduser()
    entries = inventory()['items']
    # Exact inventory paths only. Reject root, symlink aliases, arbitrary imports and relative paths.
    if not p.is_absolute() or p.is_symlink() or not any(e['path']==str(p) for e in entries):
        raise ValueError('Choose an exact path from the library listing')
    # every library root (SOL2-E7), not only the active one, keeps its models deletable from the listing
    allowed = [paths.SETTINGS_DIR/'jobs',paths.ROOT,*paths.library_roots(),*(paths.folder(k) for k in paths.FOLDERS),*paths.hub_caches()]
    if not any(p.resolve()!=r.resolve() and r.resolve() in p.resolve().parents for r in allowed):
        raise ValueError('Only app-owned library/cache entries may be deleted')
    _protect(p)
    free_before = shutil.disk_usage(p.parent).free
    before = _allocated(p)
    destination = None
    if trash:
        # macOS volumes have their own Trash: no copy of a multi-GB model to the boot disk.
        volume = Path(paths.volume_of(p))
        td = (paths.HOME/'.Trash') if volume==Path('/') else volume/'.Trashes'/str(os.getuid())
        td.mkdir(parents=True,exist_ok=True)
        destination = td/(p.name+'-'+uuid.uuid4().hex[:10])
        if any(f.is_symlink() for f in p.rglob('*')):
            # Trash must be restorable even if the old shared blob cache is later evicted.
            _copy_verified(p,destination)
            _remove_tree(p)
        else:
            p.rename(destination)  # if Trash is unavailable, fail; never silently permanently delete
    else:
        _remove_tree(p) if p.is_dir() else p.unlink()
    _change(lambda d:dict(d,items=[e for e in d.get('items',[]) if e['path']!=str(p)]))
    return {'deleted':str(p),'trashed':bool(trash),'trash_path':str(destination) if destination else None,
            'size_on_disk':before,'freed_bytes':0 if trash else max(0,shutil.disk_usage(p.parent).free-free_before)}


def wrap_loader(fn, *, facade=False, repo_arg='repo'):
    """One boundary for UI, direct tools and API loads; preserves function signature for Gradio/inspect."""
    if getattr(fn,'_library_transaction',False):
        return fn
    sig = inspect.signature(fn)
    @functools.wraps(fn)
    def load(*a,**k):
        bound = sig.bind(*a,**k)
        values = bound.arguments
        if facade:
            from bistro.config import resolve_repo_id
            raw = resolve_repo_id(values.get('model_choice',''),values.get('custom_repo',''))
        else:
            raw = str(values[repo_arg])
        depth = getattr(_CONTEXT,'depth',0)
        if depth and (Path(raw).expanduser().exists() or ':' in raw):
            if 'trust_remote_code' in sig.parameters:values['trust_remote_code']=True
            return fn(*bound.args,**bound.kwargs)
        from . import progress as P
        request = getattr(_CONTEXT, "spec", None) if facade and not depth else None
        lease = Lease(raw,token=values.get('hf_token') or values.get('token'),gguf_file=values.get('gguf_file',''),
                      revision=request.revision or None if request else None)
        managed = P.managed_load()
        if not depth and not managed:
            P.start('Load model', model=raw, phase='Resolve', runtime=values.get('load_mode', ''))
        _CONTEXT.depth = depth+1
        try:
            if request:
                return _load_inference(fn, bound, lease, request)
            src = lease.prepare()
            if facade:
                values['model_choice'],values['custom_repo'] = '',str(src)
            else:
                values[repo_arg] = str(src)
            if 'trust_remote_code' in sig.parameters:
                values['trust_remote_code'] = True
            P.stage('config',detail=str(src))
            bundle = fn(*bound.args,**bound.kwargs)
            lease.success(bundle)
            from .workspace import publish_runtime
            publish_runtime(bundle,model=raw)
            if not depth and not managed:
                P.ready(raw)
            return bundle
        except BaseException as exc:
            lease.fail()
            if not managed:
                P.failure(exc)
            raise
        finally:
            _CONTEXT.depth = depth
            if depth==0:
                deferred = getattr(_CONTEXT,'deferred',[])+list(_RETIRED)
                _RETIRED.clear()
                _CONTEXT.deferred = []
                for identifier in deferred:release_id(identifier)
    load._library_transaction = True
    return load


def _load_inference(fn, bound, lease, request):
    """Run the RPC load transaction and commit either the source, or the verified conversion."""
    from . import progress as P, quant_store as QS
    from .engine.precision import FLOATS, canonical
    from .model_facts import components
    from .workspace import add, publish_runtime

    values = bound.arguments
    precision = canonical(request.precision)
    quant = values.get("quant_choice", "none")
    convert = values.get("dtype_choice") in FLOATS.values() or (
        quant != "none" and not str(values.get("load_mode", "")).startswith("llama.cpp"))
    local = Path(lease.repo).expanduser()
    revision_key = lease.requested_revision or ""
    if local.exists() and convert:
        from .registration import _fingerprint
        revision_key = _fingerprint(local)
    saved = QS.find(lease.repo, precision, revision_key) if convert else None
    if saved:
        lease.path = saved
        values.update(model_choice="", custom_repo=str(saved), quant_choice="none",
                      dtype_choice=FLOATS.get(precision, "auto"))
        P.activity("load.reuse", "Opening saved checkpoint", model=lease.repo, artifact=saved.name)
    else:
        if convert:
            # The original is kept only when asked for, or if it was already on disk.
            lease.keep = "after_success"
        src = lease.prepare()
        values.update(model_choice="", custom_repo=str(src))
        meta = components(str(src)) if convert and Path(src).exists() else None
        if meta and meta["quant"]:
            convert = False
            values.update(quant_choice="none", dtype_choice="auto")
            P.activity("load.stored", "Using the checkpoint's stored quantization",
                       model=lease.repo, precision=meta["quant"]["scheme"])
        if convert:
            values.update(artifact_source=lease.repo, artifact_revision=lease.revision or revision_key,
                          artifact_precision=precision)
    P.stage("config", detail=lease.repo)
    bundle = fn(*bound.args, **bound.kwargs)
    if convert and not saved:
        if getattr(bundle, "runtime", "") == "mlx":
            path = Path(bundle.path)
            saved = path if path != Path(lease.path) and P.verified_output(path) else None
        elif getattr(bundle, "runtime", "") == "mlx-vlm":
            saved_path = bundle.info.get("saved")
            saved = Path(saved_path) if saved_path and P.verified_output(saved_path) else None
        elif precision in FLOATS or getattr(bundle, "quant_mode", "none") != "none":
            from .quantized_artifacts import torch_save
            saved = torch_save(bundle, source=lease.repo, revision=lease.revision or revision_key,
                               precision=precision, offer_delete=False)
        if saved is None:
            P.activity("warning", "This checkpoint could not be saved at the requested precision",
                       model=lease.repo, precision=precision)
        else:
            QS.record(lease.repo, precision, saved, lease.revision or revision_key, requested=revision_key)
            add(str(saved), "model", metadata={"quantized_from": lease.repo, "scheme": precision})
    if saved:
        bundle._engine_artifact = str(saved)
        bundle._workspace_artifact_saved = str(saved)
        bundle._library_id = lease.repo
        bundle._library_path = str(saved)
        streaming_child = getattr(bundle, "runtime", "") == "mlx-vlm" and bundle.info.get("offload") != "resident"
        if lease.downloaded and not streaming_child and not paths.settings().get("keep_originals", False):
            # The transaction created this staging folder and only a verified independent output can retire it.
            old = str(lease.path)
            _rebase_runtime(old, str(saved), bundle)
            for part in ("repo_id", "path"):
                if getattr(bundle, part, None) == old:
                    setattr(bundle, part, str(saved))
            lease.fail()
            P.activity("download.retire", "Removed the temporary original download", model=lease.repo)
        elif lease.downloaded:
            lease.success(bundle)
    else:
        lease.success(bundle)
    publish_runtime(bundle, model=lease.repo)
    if not P.managed_load():
        P.ready(lease.repo)
    return bundle


_RETIRED = []

def retire_after_load(bundle):
    # MLX builds on its own thread. Its retirement reaches the facade only after the new load completes.
    _RETIRED.append(id(bundle))


def wrap_mixer(fn, current):
    """Adapters attach successfully before their files are committed, on both torch and MLX."""
    sig = inspect.signature(fn)
    @functools.wraps(fn)
    def mix(*a,**k):
        values = sig.bind(*a,**k);values.apply_defaults()
        leases = []
        from . import progress as P
        P.start('Attach adapters')
        try:
            from bistro.quant_peft import _resolve_adapter_source
            for field in ('adapter_1','adapter_2'):
                ref = str(values.arguments.get(field) or '').strip()
                if not ref or Path(ref).expanduser().exists():continue
                repo, options = _resolve_adapter_source(ref,values.arguments.get('hf_token') or None)
                sub = options.get('subfolder','')
                pats = [f'{sub}/*' if sub else '*']
                lease = Lease(repo,kind='adapter',token=values.arguments.get('hf_token') or None,allow_patterns=pats)
                src = lease.prepare()
                values.arguments[field] = str(Path(src)/sub) if sub else str(src)
                leases.append((lease,str(src)))
            result = fn(*values.args,**values.kwargs)
            bundle = current()
            for lease,old in leases:
                dst = str(lease.success())
                if bundle is not None:
                    _LEASES[(id(bundle),lease.repo)] = lease if lease.stage else _LEASES.get((id(bundle),lease.repo),lease)
                    bundle._library_attachment_paths = list(getattr(bundle,'_library_attachment_paths',[]))+[dst]
                    for key in ('key','active_adapters'):
                        value = getattr(bundle,key,None)
                        if isinstance(value,str):setattr(bundle,key,value.replace(old,dst))
                        elif isinstance(value,list):setattr(bundle,key,[v.replace(old,dst) if isinstance(v,str) else v for v in value])
                import sys
                engine = getattr(sys.modules.get('bistro_local.mlx_engine'),'MLX',None)
                if engine is not None:
                    engine.adapters = {key:value.replace(old,dst) for key,value in engine.adapters.items()}
                if isinstance(result,str):result=result.replace(old,dst)
            if bundle is not None:
                from .workspace import publish_runtime
                publish_runtime(bundle)
            P.stage('ready');P.update(status='done')
            return result
        except BaseException as exc:
            for lease,_ in leases:lease.fail()
            P.failure(exc)
            raise
    return mix


class TrainingInputs:
    """Input leases live for the entire child process; the host can finish them after a forced STOP.

    Promotion waits for closed model readers. A measured preflight establishes usability; a later
    optimizer error does not make that successful input load a failed download.
    """
    def __init__(self, spec, job):
        self.spec,self.job = spec,Path(job)
        self.original = dict(spec)
        self.leases = []
        self.usable = False

    def prepare(self):
        from . import progress as P
        P.start('Prepare training inputs',model=self.original.get('model_id') or self.original['model'],runtime=self.spec.get('framework',''))
        for key,kind in (('model','model'),('judge','model'),('reference','model'),('ref_model','model'),
                         ('template_repo','tokenizer'),('data','dataset')):
            raw = str(self.spec.get(key) or '')
            if not raw or Path(raw).expanduser().exists() or ':' in raw:continue
            # Streamed Hub data is read by the trainer over the network; nothing is staged, so no lease and no
            # space check against the whole dataset's manifest (C4 would want terabytes).
            if key == 'data' and self.spec.get('streaming'):continue
            # Template donors need their tokenizer, not their weights.
            patterns = ['*.json','*.jinja','*.model','*.txt','*.tiktoken','*.py'] if key=='template_repo' else None
            lease = Lease(raw,kind=kind,token=os.environ.get('HF_TOKEN'),allow_patterns=patterns)
            self.leases.append((key,lease))
            self.spec[key] = str(lease.prepare())
            statefiles.write(self.job/'inputs.json',{'paths':[str(l.path) for _,l in self.leases],
                                                     'original':self.original,'usable':False})
        P.stage('build',detail='Inputs resolved; the training process is constructing the model.')

    def ready(self):
        self.usable = True
        saved = statefiles.read(self.job/'inputs.json')
        statefiles.write(self.job/'inputs.json',dict(saved,usable=True,original=self.original))
        from . import progress as P
        P.stage('ready',status='done',detail='Model and data passed the measured training preflight.')

    def close(self):
        for _,lease in self.leases:
            if self.usable:lease.success()
            lease.fail()  # removes never-kept staging; kept and pre-existing paths survive
        finish_training_inputs(self.job)


def finish_training_inputs(job):
    """Only called after a run's readers have exited, also after SIGKILL or a host restart."""
    job = Path(job)
    info = statefiles.read(job/'inputs.json')
    for entry in _entries():
        if entry.get('job') != job.name:continue
        lease = Lease(entry['id'],kind=entry['kind'],revision=entry.get('revision'))
        lease.keep = entry.get('keep','after_success')
        lease.path = Path(entry['path'])
        lease.manifest = entry.get('manifest',{})
        if entry.get('status') in ('staging','temporary'):lease.stage = lease.path
        try:
            if lease.path.exists() and (info.get('usable') or lease.keep=='always'):
                # A kill during a transfer must not publish a partial checkpoint.
                if lease.stage:_verify(lease.path,lease.manifest)
                if lease.stage and lease.keep=='always':lease.commit()
                lease.success()
        except ValueError:
            if not lease.stage:raise
        finally:lease.fail()
    # A temporary staging path must never be exported as the portable base model.
    original = info.get('original') or statefiles.read(job/'spec.json')
    base = original.get('model_id') or original.get('model','')
    status = statefiles.read(job/'status.json')
    artifact = status.get('artifact')
    if artifact and Path(artifact).is_dir():
        root = Path(artifact)
        config = root/'adapter_config.json'
        if config.is_file():
            data = statefiles.read(config)
            data['base_model_name_or_path'] = base
            statefiles.write(config,data)
        run = root/'bistro_run.json'
        if run.is_file():
            data = statefiles.read(run)
            if isinstance(data.get('spec'),dict):
                for key in ('model','data','judge','reference','ref_model','template_repo'):
                    if key in original:data['spec'][key]=original[key]
                statefiles.write(run,data)
    if info:
        statefiles.write(job/'inputs.json',dict(info,closed=True))


def move_model(path, root, *, ctx=None):
    """Copy and verify an owned checkpoint before switching its library entry."""
    from .engine.rpc import _load_lock

    with _load_lock(), _index_locked():
        return (yield from _move_model(path, root, ctx))


def _move_model(path, root, ctx):
    from . import progress as P, quant_store
    from .engine import state
    from .engine.storage import allocation

    source = Path(path).expanduser()
    destination_root = Path(root).expanduser().resolve()
    roots = paths.library_roots()
    if destination_root not in roots:
        raise ValueError("Choose a mounted library root.")
    if not source.is_absolute() or source.resolve() != source or not source.is_dir():
        raise ValueError("Choose an exact local checkpoint folder.")
    active = state.read()
    legacy_runtime = statefiles.read(paths.SETTINGS_DIR / "inference-runtime.json")
    active_paths = [active["path"]] if active["loaded"] else []
    if legacy_runtime.get("status") == "loaded":
        import psutil
        pid = legacy_runtime.get("pid")
        if isinstance(pid, int) and psutil.pid_exists(pid):
            active_paths.append(legacy_runtime.get("repo", ""))
            active_paths.extend(legacy_runtime.get("protected_paths") or [])
    if any(p and Path(p).is_absolute() and Path(p).resolve().is_relative_to(source) for p in active_paths):
        raise ValueError("Unload this model before moving it.")
    entry = next((row for row in _entries() if row["path"] == str(source)), {})
    if entry and (entry.get("kind") != "model" or entry.get("status") != "kept" or entry.get("active_load")):
        raise ValueError("This model has a download or load in progress.")
    original = next((base for r in roots if source.is_relative_to(base := paths.library_folder("models", r))
                     and source != base), None)
    qroot = paths.folder("quantized").resolve()
    quantized = (source != qroot and source.is_relative_to(qroot)) or any(
        source != r / "quantized" and source.is_relative_to(r / "quantized") for r in roots)
    artifact = statefiles.read(source / "bistro_complete.json") if quantized else {}
    if quantized and not (artifact and P.verified_output(source)):
        raise ValueError("Choose a verified quantized checkpoint.")
    if original is None and not quantized:
        raise ValueError("Moves are available for managed library checkpoints.")
    if original is not None:
        relative = source.relative_to(original)
        if len(relative.parts) not in (1, 2) or any(part.startswith(".") for part in relative.parts):
            raise ValueError("Choose the model folder in the library.")
        name = entry.get("id") or "/".join(relative.parts)
        dest = paths.library_folder("models", destination_root) / relative
    else:
        name = artifact.get("source") or source.name
        dest = paths.library_folder("quantized", destination_root) / source.name
    if dest == source:
        return dict(path=str(source), root=str(destination_root), moved=False)
    if dest.exists() or dest.resolve() != dest or dest.is_relative_to(source):
        raise ValueError("The destination already exists or overlaps the source.")
    def scan():
        files, directories = {}, []
        for item in source.rglob("*"):
            relative = str(item.relative_to(source))
            if item.name == ".DS_Store" or item.name.startswith("._"):
                continue
            if item.is_symlink():
                raise ValueError("Migrate legacy cached copies before moving them.")
            stat = item.stat()
            if item.is_file():
                files[relative] = (stat.st_size, stat.st_mtime_ns, stat.st_ino)
            elif item.is_dir():
                directories.append(relative)
            else:
                raise ValueError("The checkpoint contains a special file.")
        return files, sorted(directories)

    original, directories = scan()
    manifest = {name: stat[0] for name, stat in original.items()}
    if not manifest or not any(n.endswith((".safetensors", ".gguf", ".bin", ".pt", ".pth")) for n in manifest):
        raise ValueError("No model weights were found.")
    need = allocation(manifest, dest.parent)
    if reason := paths.check_space(dest.parent, need):
        raise ValueError(reason)
    dest.parent.mkdir(parents=True, exist_ok=True)
    staging = dest.parent / f".bistro-moving-{uuid.uuid4().hex}"
    staging.mkdir()
    total, completed = sum(manifest.values()), 0
    last = 0.

    def cancelled():
        return ctx is not None and ctx.cancelled.is_set()

    try:
        for directory in directories:
            (staging / directory).mkdir(parents=True, exist_ok=True)
        for name_in_repo in manifest:
            a, b = source / name_in_repo, staging / name_in_repo
            b.parent.mkdir(parents=True, exist_ok=True)
            digest = hashlib.sha256()
            with a.open("rb") as reader, b.open("xb") as writer:
                while chunk := reader.read(4 << 20):
                    if cancelled():
                        return dict(moved=False, cancelled=True, path=str(source))
                    writer.write(chunk)
                    digest.update(chunk)
                    completed += len(chunk)
                    now = time.monotonic()
                    if now - last >= .1 or completed == total:
                        last = now
                        yield dict(stage="copy", completed=completed, total=total, file=name_in_repo, unit="bytes")
                writer.flush()
                os.fsync(writer.fileno())
            yield dict(stage="verify", completed=completed, total=total, file=name_in_repo, unit="bytes")
            if b.stat().st_size != manifest[name_in_repo] or _sha(b) != digest.hexdigest():
                raise OSError(f"Integrity check failed for {name_in_repo}.")
        if (original, directories) != scan():
            raise ValueError("The source checkpoint changed during the move.")
        _verify(staging, manifest)
        if cancelled():
            return dict(moved=False, cancelled=True, path=str(source))
        if reason := paths.check_space(dest.parent, 0):
            raise ValueError(reason)
        if dest.exists():
            raise ValueError("A checkpoint appeared at the destination during the move.")
        paths.clean_appledouble(staging)
        staging.rename(dest)
        try:
            if quantized:
                quant_store.relocate(source, dest)
            replacement = dict(entry, id=str(dest) if quantized else name, kind="model",
                               path=str(dest), status="kept", source="local", manifest=manifest,
                               primary=False if quantized else entry.get("primary", True), last_used=time.time())
            if quantized:
                replacement.update(quantized_from=name, precision=artifact.get("scheme"))
            _change(lambda d: dict(d, items=[row for row in d.get("items", []) if row["path"] != str(source)] + [replacement]))
        except (OSError, ValueError):
            if quantized:
                quant_store.relocate(dest, source)
            _remove_tree(dest)
            raise

        catalog = paths.SETTINGS_DIR / "library.json"

        def repoint(row):
            values = {k: str(dest) for k in ("id", "path") if row.get(k) == str(source)}
            return dict(row, **values)

        statefiles.update(catalog, lambda d: dict(d, items=[repoint(row) for row in d.get("items", [])]))
        try:
            _remove_tree(source)
        except OSError as exc:
            return dict(path=str(dest), root=str(destination_root), moved=True, retained_source=str(source),
                        warning=f"Destination verified; source cleanup failed: {exc}")
        paths.clean_appledouble(dest)
        P.activity("library.move", "Moved model", model=name, destination=str(dest), done=True)
        return dict(path=str(dest), root=str(destination_root), moved=True, bytes=total, repo=name)
    finally:
        if staging.exists():
            _remove_tree(staging)
