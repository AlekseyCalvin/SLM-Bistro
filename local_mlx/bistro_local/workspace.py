"""One active model and a local, metadata-first library shared by every module."""
from __future__ import annotations

import json
import os
from pathlib import Path
import platform
import subprocess
import time

from . import paths, statefiles


def library():
    items = statefiles.read(paths.SETTINGS_DIR / "library.json").get("items", [])
    # Previously saved favorites are local bookmarks, independently of whether weights were downloaded.
    for e in statefiles.read(paths.SETTINGS_DIR / "favorites.json").get("items", []):
        if e.get("kind") in ("model", "adapter",'dataset') and not any(i["id"] == e["id"] for i in items):
            items.append(dict(e, name=e["id"].split("/")[-1]))
    from .library import _entries
    for e in _entries():
        if e.get('status')=='kept' and Path(e['path']).exists() and not any(i['id']==e['id'] for i in items):
            items.append({'id':e['id'],'name':e['id'].split('/')[-1],'kind':e['kind'],'base':'','adapter':'',
                          'path':e['path'],'metadata':{'facts':e.get('facts',{})},'saved_at':e.get('last_used',0)})
    return items


def add(repo, kind="model", name="", base="", adapter="", metadata=None):
    repo = str(repo).strip()
    if not repo:
        raise ValueError("Choose a model or artifact first")
    if kind in ("model", "adapter"):
        try:
            from .registration import resolve
            metadata = dict(metadata or {}, facts=resolve(base or repo))
        except Exception as exc:
            metadata = dict(metadata or {}, facts={"id":base or repo,"error":str(exc)})
    entry = {"id": repo, "name": name or repo.split("/")[-1], "kind": kind, "base": base,
             "adapter": adapter, "metadata": metadata or {}, "saved_at": time.time()}
    def put(data):
        data["items"] = [i for i in data.get("items", []) if i["id"] != repo] + [entry]
        return data
    statefiles.update(paths.SETTINGS_DIR / "library.json", put)
    return entry


def remove(repo):
    statefiles.update(paths.SETTINGS_DIR / "library.json", lambda d: dict(d, items=[i for i in d.get("items", []) if i["id"] != repo]))


def active():
    return statefiles.read(paths.SETTINGS_DIR / "workspace.json")


def runtime_label(bundle):
    """Report the live device even when a stock Torch chat load omitted facade metadata."""
    if bundle is None:return ''
    runtime=getattr(bundle,'runtime','')
    if runtime and not runtime.lower().startswith('torch'):return runtime
    model=getattr(bundle,'model',None)
    try:device=str(next(model.parameters()).device.type)
    except (AttributeError,StopIteration,TypeError):return runtime or 'PyTorch · device unavailable'
    return 'torch · '+{'cpu':'CPU','mps':'MPS','cuda':'CUDA'}.get(device,device)


def select(repo, **options):
    repo = str(repo or "").strip()
    if not repo:
        raise ValueError("Choose a model")
    item = next((i for i in library() if i["id"] == repo), {})
    metadata = item.get("metadata", {})
    try:
        from .registration import resolve
        metadata = dict(metadata, facts=resolve(item.get("base") or repo))
    except Exception as exc:
        metadata = dict(metadata, facts={"id":repo,"error":str(exc)})
    value = {"id": repo, "repo": item.get("base") or repo, "name": item.get("name") or repo.split("/")[-1],
             "adapter": item.get("adapter") or (repo if item.get("kind") == "adapter" else ""),
             "metadata": metadata, **options}
    from .prefs import values

    def commit(previous):
        selected = dict(previous, **value) if previous.get("id") == repo else dict(value)
        previous_options = previous.get("runtime_options", {})
        selected["runtime_options"] = deck_runtime(selected, values("model")) or (
            {} if "backend" in previous_options else previous_options)
        return selected

    value = statefiles.update(paths.SETTINGS_DIR / "workspace.json", commit)
    from .progress import publish
    publish("workspace",value)
    return value


def set_parameters(value):
    data = json.loads(value) if isinstance(value, str) else dict(value or {})
    if not all(isinstance(v, (str, bool, int, float, type(None))) for v in data.values()):
        raise ValueError("Model inference parameters must be scalar values")
    if active().get('id'):statefiles.update(paths.SETTINGS_DIR / "workspace.json", lambda d: dict(d, parameters=data))
    return data


RUNTIME_FIELDS = ("dtype_choice", "quant_choice", "load_mode", "attn_impl", "rope_mode", "rope_factor")
_DECK_MODES = {"auto": "MLX (auto → torch)", "mlx": "MLX only",
               "torch-mps": "torch · MPS", "torch-cpu": "torch · CPU", "torch-cuda": "torch · CUDA"}


def deck_runtime(state, preferences):
    """Project the active checkpoint's launch preferences for workspace consumers."""
    from .engine.precision import TORCH_QUANTS, normalize_precision

    key = "spec:" + (state.get("repo") or state.get("id") or "")
    if key not in preferences and "backend" not in preferences and "remote_backend" not in preferences:
        return {}
    options = dict(precision="keep", attention="auto", compile=False, kernel_policy="builtin")
    for key, value in preferences.get(key, {}).items():
        parts = key.split(".")
        node = options
        for part in parts[:-1]:
            if not isinstance(node.get(part), dict):
                node[part] = {}
            node = node[part]
        node[parts[-1]] = value
    backend = preferences.get("remote_backend") or preferences.get("backend") or "auto"
    options["backend"] = backend
    options.setdefault("kv", {}).setdefault("format", "auto")
    options.setdefault("speculative", {}).setdefault("mode", "auto")
    precision = options.get("precision", "keep")
    if precision == "custom":
        precision = options.get("precision_plan", {})
    route = backend
    if route == "auto":
        route = "torch-cpu" if isinstance(precision, str) and precision in TORCH_QUANTS else "mlx"
    dtype, quant, _ = normalize_precision(precision, route)
    return dict(options, dtype_choice=dtype, quant_choice=quant, attn_impl=options["attention"],
                load_mode=_DECK_MODES.get(backend, backend))


def sync_deck_runtime():
    from .prefs import values

    file = paths.SETTINGS_DIR / "workspace.json"
    if not file.exists():
        return
    def project(state):
        options = deck_runtime(state, values("model"))
        return dict(state, runtime_options=options) if options and state.get("id") else state
    statefiles.update(file, project)


def update_runtime(options):
    def merge(state):
        current = state.get("runtime_options", {})
        if "backend" in current:   # The launch deck owns the active checkpoint's preferences.
            return state
        return dict(state, runtime_options={**current, **options})
    statefiles.update(paths.SETTINGS_DIR / "workspace.json", merge)


def set_runtime(*values):
    update_runtime(dict(zip(RUNTIME_FIELDS, values)))


def register_artifact(folder, base, runtime="torch"):
    p = Path(folder)
    if not p.is_dir():
        return None
    is_adapter = (p / "adapter_config.json").is_file() or (p / "adapters.safetensors").is_file()
    if not any(p.glob("*.safetensors")):
        return None
    if not finite_weights(p):return None
    item = add(str(p), "adapter" if is_adapter else "model", base=base if is_adapter else "",
               adapter=str(p) if is_adapter else "", metadata={"runtime": runtime, "trained": True})
    select(str(p), artifact_runtime=runtime)
    return item


def finite_weights(folder):
    """Validate adapter tensors without importing a model framework into the idle host."""
    import math
    import struct
    files = [f for f in Path(folder).glob('*.safetensors')
             if not f.name.startswith(('._','optimizer')) and not f.name.endswith('_optimizer.safetensors')]
    if not files:return False
    try:
        for file in files:
            with file.open('rb') as stream:
                size = struct.unpack('<Q',stream.read(8))[0]
                if size > 100_000_000:return False
                header = json.loads(stream.read(size))
                for key, info in header.items():
                    if key == '__metadata__':continue
                    start,end = info['data_offsets']
                    if start < 0 or end < start or 8+size+end > file.stat().st_size:return False
                    dtype = info['dtype']
                    fmt = {'F64':'d','F32':'f','F16':'e','BF16':'H'}.get(dtype)
                    if fmt is None:continue
                    stream.seek(8+size+start)
                    remaining = end-start
                    while remaining:
                        data = stream.read(min(1 << 20,remaining))
                        if not data:return False
                        if dtype == 'BF16':
                            if any(v & 0x7f80 == 0x7f80 for v, in struct.iter_unpack('<H',data)):return False
                        elif any(not math.isfinite(v) for v, in struct.iter_unpack('<'+fmt,data)):return False
                        remaining -= len(data)
        return True
    except (OSError,ValueError,KeyError,struct.error):return False


def training_source(model):
    """Keep the actual selected checkpoint (including its quantization) as the training base."""
    selected = active()
    if model in (selected.get('id'),selected.get('repo')) and not selected.get('adapter'):
        candidate = selected.get('id') or model
    else:candidate = model
    from .library import locate
    return str(locate(candidate) or candidate)


def open_storage():
    root = paths.ROOT
    root.mkdir(parents=True, exist_ok=True)
    system = platform.system()
    if system == "Darwin":
        subprocess.Popen(["/usr/bin/open", str(root)])
    elif system == "Windows":
        os.startfile(str(root))
    else:
        subprocess.Popen(["xdg-open", str(root)])
    return str(root)


def apply_to_bundle(bundle):
    """Remote-code generation knobs reach generate(), including custom GenerationConfig consumers."""
    if getattr(bundle, "model", None) is None or not hasattr(bundle.model, "generate"):
        return
    bundle._workspace_id=active().get('id','')
    model = bundle.model
    if getattr(model, "_bistro_workspace_generate", False):
        return
    original = model.generate
    def generate(*args, **kwargs):
        state = active()
        if state.get("repo") == bundle.repo_id or state.get("id") in (bundle.repo_id,getattr(bundle,'_workspace_id','')):
            extras = state.get("parameters", {})
            config = kwargs.get("generation_config") or getattr(model, "generation_config", None)
            for key, value in extras.items():
                if config is not None:
                    setattr(config, key, value)
                kwargs.setdefault(key, value)
        streamer=kwargs.get('streamer');put=getattr(streamer,'put',None)
        from . import progress as P
        count=[0];first=[True]
        if put is not None:
            def tracked(value):
                if first[0]:first[0]=False
                else:count[0]+=int(value.numel()) if hasattr(value,'numel') else 1
                P.update(phase='Generating',completed=count[0],total=kwargs.get('max_new_tokens',getattr(kwargs.get('generation_config'),'max_new_tokens',0)) or 0,unit='tokens')
                return put(value)
            streamer.put=tracked
        try:return original(*args, **kwargs)
        finally:
            if put is not None:streamer.put=put
    model.generate = generate
    model._bistro_workspace_generate = True


def trained_artifacts_since(t, base, runtime="torch"):
    found = []
    for p in paths.ADAPTERS.iterdir() if paths.ADAPTERS.exists() else []:
        if p.is_dir() and any(f.stat().st_mtime >= t for f in p.glob("*.safetensors")):
            entry = register_artifact(p, base, runtime)
            if entry:
                found.append(entry)
    return found


def install_subject_access():
    """Analysis modules consume the shared selection; their torch hooks request its torch view on demand."""
    import functools
    from .dual import DUAL,TORCH,GPU_MODE,TORCH_CPU,tools_device
    from bistro.ui import sae_tab,manifold_tab,nla_tab,steer_panel
    def ensure():
        state=active();repo=state.get('id') or state.get('repo')
        cur=TORCH.current
        if not repo or (cur is not None and cur.repo_id in (repo,state.get('repo'))):return
        from .progress import update
        update(phase='Preparing shared model for analysis hooks',detail=repo)
        opts=state.get('runtime_options',{})
        mode=opts.get('load_mode','')
        if not mode.startswith('torch'):mode=GPU_MODE if tools_device()!='cpu' else TORCH_CPU
        DUAL.load(model_choice=repo,custom_repo=repo,dtype_choice=opts.get('dtype_choice','auto'),
                  quant_choice='none',load_mode=mode,attn_impl=opts.get('attn_impl','auto'))
    for module,name in ((sae_tab,'_bundle'),(manifold_tab,'_bundle'),(nla_tab,'_bundle'),(steer_panel,'_model')):
        original=getattr(module,name)
        if getattr(original,'_shared_subject',False):continue
        def make(original):
            @functools.wraps(original)
            def get(*a,**k):ensure();return original(*a,**k)
            get._shared_subject=True
            return get
        setattr(module,name,make(original))


def publish_runtime(bundle=None, *, model='', runtime='', phase='ready', status=None, protected_paths=None):
    """Public bridge for inference and run processes. The host relays it through the `runtime` topic."""
    from .progress import publish
    repo = model or getattr(bundle,'_library_id','') or getattr(bundle,'repo_id','') or getattr(bundle,'repo','')
    value = {'repo':repo,'runtime':runtime or runtime_label(bundle),'phase':phase,
             'status':status or ('loaded' if bundle is not None else 'idle'),'pid':os.getpid(),
             'path':getattr(bundle,'_library_path','') or getattr(bundle,'path',''),
             'protected_paths':list(protected_paths or [])}
    if bundle is not None:
        value['protected_paths'] += [getattr(bundle,'repo_id',''),getattr(bundle,'path',''),value['path'],*getattr(bundle,'active_adapters',[]),*getattr(bundle,'_library_attachment_paths',[])]
        if callable(getattr(bundle,'summary',None)):
            value['summary'] = bundle.summary()
    statefiles.write(paths.SETTINGS_DIR/'runtime-state.json',value)
    if not value.get('job'):
        statefiles.write(paths.SETTINGS_DIR/'inference-runtime.json',value)
    publish('runtime',runtime_state())
    return value


def runtime_state():
    """Use current execution facts, including a training job that owns the model outside the UI worker."""
    value = statefiles.read(paths.SETTINGS_DIR/'runtime-state.json')
    if not value.get('repo') or value.get('job'):
        value = statefiles.read(paths.SETTINGS_DIR/'inference-runtime.json')
    metrics = statefiles.read(paths.SETTINGS_DIR/'execution-metrics.json')
    if not value and metrics.get('repo'):
        value = dict(metrics,status='loaded')
    for d in (paths.SETTINGS_DIR/'jobs').glob('*'):
        if not d.is_dir() or d.name.startswith('._'):continue
        st = statefiles.read(d/'status.json')
        if st.get('state') in ('start','running','load','data','train','stopping'):
            spec = statefiles.read(d/'spec.json')
            if spec.get('kind','train') != 'train':continue
            phase = st.get('phase') or st['state']
            label = 'MLX' if spec.get('framework')=='mlx' else 'PyTorch · '+str(spec.get('device','')).upper()
            value = dict(repo=spec.get('model_id') or spec.get('model',''),runtime=label+' · '+phase,
                         framework=spec.get('framework'),device=spec.get('device'),
                         status='training',phase=phase,pid=st.get('pid'),job=d.name,path=spec.get('model',''),
                         protected_paths=[spec.get('model',''),spec.get('model_id') or spec.get('model','')],
                         stats='Training · '+str(phase))
            break
    if value.get('pid'):
        try:
            os.kill(int(value['pid']),0)
        except (OSError,ValueError):
            return {}
    return value


def receive_runtime(value):
    """Retain inference changes while the active run owns the displayed subject."""
    if not value.get('job'):statefiles.write(paths.SETTINGS_DIR/'inference-runtime.json',value)
    statefiles.write(paths.SETTINGS_DIR/'runtime-state.json',value)
    return runtime_state()


def menu_badge():
    """The classic Menu and the lean state topic describe the same execution subject."""
    import html
    live = runtime_state()
    selected = active()
    repo = live.get('repo') or selected.get('id') or ''
    if not repo:return ''
    line = ' · '.join(str(live[k]) for k in ('runtime','phase') if live.get(k)) or 'selected · not loaded'
    return ('<div class="nx-workspace-badge"><strong>'+html.escape(repo)+
            '</strong> · '+html.escape(line)+'</div>')


def menu_poll(previous, roles):
    import hashlib
    import gradio as gr
    from .ui import workspace_ui as U
    selected,entries,live = active(),U.choices(),runtime_state()
    fingerprint = hashlib.sha256(json.dumps([selected.get('id'),entries,live],sort_keys=True).encode()).hexdigest()
    if fingerprint == previous:return [gr.skip()]*(len(roles)+3)
    return [gr.update(choices=entries,value=selected.get('id') or None),menu_badge(),*U.model_values(selected,roles),fingerprint]
