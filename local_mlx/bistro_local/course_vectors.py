"""Real cached-model embeddings for Course search; never a substitute hash embedding."""
from __future__ import annotations
import json,subprocess,sys,tempfile
from pathlib import Path
from . import projects as P,paths,statefiles


def cached_source(model):
    if not model:raise ValueError('Choose an embedding model in Course settings first')
    from .representations import source, is_api_model
    if is_api_model(model):return model
    p=Path(source(model)).expanduser()
    if not p.is_dir() or not any(p.glob('*.safetensors')):
        raise ValueError('Download that embedding model through Menu or Retrieval first, or choose a local cached model folder. Course indexing does not download weights automatically.')
    return str(p)


def build(cid=None):
    c=P.get(cid)
    if not c:raise ValueError('Open a Course first')
    if c.get('dirty'):raise ValueError('Save the Course before building embeddings')
    model=c['options'].get('embedding_model','');src=cached_source(model)
    from .representations import ENGINE
    from . import progress
    provenance={'source':src,'normalization':'L2','requested_backend':c['options'].get('embedding_backend','auto')}
    def embed(texts):
        rows=[]
        for i in range(0,len(texts),8):
            rows.extend(ENGINE.embed(src,texts[i:i+8],backend=c['options'].get('embedding_backend','auto')).tolist())
            provenance['backend']=ENGINE.last.get('backend',c['options'].get('embedding_backend','auto'))
            provenance['pooling']=ENGINE.last.get('pooling')
            provenance['dimensions']=ENGINE.last.get('dimensions')
            progress.update(phase='Embedding saved activities',completed=len(rows),total=len(texts),unit='activities')
        return rows
    with progress.operation('Index Course activities',c['folder'],model=model,source=src,runtime=c['options'].get('embedding_backend','auto')):
        progress.update(phase='Preparing cached embedding model',total=len(c['activities']),unit='activities')
        P.build_vectors(embed,model,provenance,cid=c['id'])
        P.save(c['id'])
    return f"Indexed {len(c['activities'])} activities · {c['embeddings']['dimensions']} dimensions · {model}"


def query_vector(query):
    c=P.get();e=c.get('embeddings',{}) if c else {}
    if not e.get('rows'):raise ValueError('Build Course embeddings first')
    if e.get('content_hash')!=P.activity_hash(c):raise ValueError('Activities changed; update embeddings first. Search traces remains available immediately.')
    src=cached_source(e['model'])
    from .representations import ENGINE
    backend=(e.get('provenance') or {}).get('requested_backend') or c['options'].get('embedding_backend','auto')
    return ENGINE.embed(src,[query],backend=backend)[0]


def refresh_for_backup(c):
    """Index a saved snapshot in a short-lived worker only while the app compute worker is absent."""
    from . import ui_host
    with ui_host.COMPUTE_GATE:
        if ui_host.CLIENT.process is not None and ui_host.CLIENT.process.poll() is None:
            raise RuntimeError('Course embeddings are waiting for the model runtime to be idle')
        old_hash=P.activity_hash(c)
        with tempfile.TemporaryDirectory(prefix='bistro-course-vectors-',dir=paths.SETTINGS_DIR) as tmp:
            inp=Path(tmp)/'input.json';out=Path(tmp)/'output.json'
            statefiles.write(inp,{'model':c['options'].get('embedding_model',''),'backend':c['options'].get('embedding_backend','auto'),
                                 'texts':[a.get('text','') for a in c['activities']]})
            command=ui_host.python_command('--course-vectors',str(inp),str(out))
            result=subprocess.run(command,stdout=subprocess.DEVNULL,stderr=subprocess.PIPE,text=True,timeout=180)
            if result.returncode:raise RuntimeError('Course embedding update failed: '+result.stderr[-400:])
            vectors=statefiles.read(out).get('vectors',[])
        with P.LOCK:
            if c.get('dirty') or P.activity_hash(c)!=old_hash:raise RuntimeError('Course changed while indexing; the next backup will retry')
            P.build_vectors(lambda _:vectors,c['options']['embedding_model'],{'normalization':'L2','backend':c['options'].get('embedding_backend','auto')},cid=c['id'])
            P.save(c['id'])


def batch(inp,out):
    data=statefiles.read(Path(inp));src=cached_source(data['model'])
    from .representations import ENGINE
    values=ENGINE.embed(src,data['texts'],backend=data['backend']).tolist()
    statefiles.write(Path(out),{'vectors':values})
