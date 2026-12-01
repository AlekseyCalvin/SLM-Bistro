"""Checkpoint facts from JSON and weight headers. No model frameworks, weights or repository code are loaded."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import platform
import re
import time
from pathlib import Path

from . import paths, statefiles

TTL = 600
VERSION = 1
GROUPS = ('attention', 'mlp', 'experts', 'lm_head', 'embeddings', 'per_layer_embeddings', 'vision_audio', 'other')
LABELS = dict(zip(GROUPS,('Attention projections','MLP / feed-forward','MoE experts','Output head','Token embeddings','Per-layer embeddings','Vision / audio towers','Other weights')))


def _group(name):
    n = name.lower()
    for key, terms in (('vision_audio', ('vision', 'visual', 'audio', 'speech')),
                       ('per_layer_embeddings', ('embed_tokens_per_layer', 'layer_embed', 'per_layer')),
                       ('experts', ('expert',)), ('lm_head', ('lm_head', 'output.weight', 'embed_out', 'output_layer')),
                       ('embeddings', ('embed', 'wte')), ('attention', ('attn', 'attention', 'q_proj', 'k_proj', 'v_proj', 'o_proj', 'qkv', 'query', 'key', 'value')),
                       ('mlp', ('mlp', 'ffn', 'feed_forward', 'feedforward', 'gate_up', 'gate_proj', 'up_proj', 'down_proj', 'fc1', 'fc2'))):
        if any(t in n for t in terms):
            return key
    return 'other'


def _json(p):
    try:
        return json.loads(p.read_text())
    except (OSError, ValueError):
        return {}


def _fingerprint(p):
    if not p.exists():
        return ''
    files = [p] if p.is_file() else [x for x in p.rglob('*') if x.is_file() and not any(y.startswith(('.', '__')) for y in x.relative_to(p).parts)]
    return hashlib.sha256(repr([(str(x), x.stat().st_size, x.stat().st_mtime_ns) for x in sorted(files)]).encode()).hexdigest()


def _small_hub_json(repo, filename, revision, token):
    from huggingface_hub import hf_hub_url, get_token
    from urllib.request import Request
    headers = {'Authorization': 'Bearer ' + (token or get_token())} if token or get_token() else {}
    # urllib strips no auth on redirects; use the same-origin reader already used by the host's model cards.
    from .lean.card import _OPEN
    try:
        with _OPEN.open(Request(hf_hub_url(repo, filename, revision=revision), headers=headers), timeout=20) as response:
            raw = response.read(2_000_001)
        if len(raw) > 2_000_000:
            raise ValueError('Configuration exceeds 2 MB')
        return json.loads(raw)
    except __import__('urllib.error', fromlist=['HTTPError']).HTTPError as e:
        if e.code == 404:
            return {}
        raise


def _gguf_hub(repo, filename, revision, token):
    """Bounded range read: general GGUF metadata precedes the tokenizer arrays; never fetch weights."""
    import tempfile
    from urllib.request import Request
    from huggingface_hub import hf_hub_url, get_token
    from .lean.card import _OPEN
    from .imports import gguf_meta
    secret = token or get_token()
    headers = {'Range':'bytes=0-1048575'}
    if secret:headers['Authorization']='Bearer '+secret
    with _OPEN.open(Request(hf_hub_url(repo,filename,revision=revision),headers=headers),timeout=20) as response:
        raw = response.read(1 << 20)
    paths.SETTINGS_DIR.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=paths.SETTINGS_DIR,suffix='.gguf') as f:
        f.write(raw);f.flush()
        return gguf_meta(Path(f.name))


def _read(repo, token=None, revision=None):
    p = Path(repo).expanduser()
    tensors, warnings, gg = {}, [], {}
    if p.exists():
        d = p if p.is_dir() else p.parent
        cfg = _json(d / 'config.json')
        quant = _json(d / 'bistro_quant.json')
        files = [x for x in (p.rglob('*') if p.is_dir() else [p]) if x.is_file() and not any(t.startswith('.') for t in x.relative_to(d).parts)]
        file_rows = [{'name':str(x.relative_to(d)), 'bytes':x.stat().st_size} for x in files]
        from .imports import _st_header, gguf_meta
        # Only the checkpoint's top-level weights; nested snapshots/checkpoints are separate artifacts.
        for f in files:
            if f.parent != d:
                continue
            if f.suffix == '.safetensors':
                try:
                    tensors.update({k:v for k,v in _st_header(f).items() if k != '__metadata__'})
                except (OSError, ValueError) as exc:
                    warnings.append(f'{f.name}: {exc}')
            elif f.suffix == '.gguf' or (p.is_file() and f == p):
                gg = gguf_meta(f)
        return cfg, quant, file_rows, tensors, _fingerprint(p), warnings, gg
    from huggingface_hub import HfApi
    api = HfApi(token=token)
    info = api.model_info(repo, revision=revision, files_metadata=True)
    rev = info.sha
    file_rows = [{'name':x.rfilename, 'bytes':x.size} for x in info.siblings or [] if not Path(x.rfilename).name.startswith('._')]
    cfg = _small_hub_json(repo, 'config.json', rev, token)
    quant = _small_hub_json(repo, 'bistro_quant.json', rev, token) if any(x['name']=='bistro_quant.json' for x in file_rows) else {}
    try:
        meta = api.get_safetensors_metadata(repo, revision=rev)
        for m in meta.files_metadata.values():
            tensors.update({k:{'dtype':v.dtype, 'shape':v.shape, 'data_offsets':v.data_offsets} for k,v in m.tensors.items()})
    except Exception as exc:
        warnings.append(f'Weight headers unavailable: {type(exc).__name__}')
    if not tensors:
        variants = []
        for f in file_rows:
            if f['name'].endswith('.gguf'):
                try:
                    metadata = _gguf_hub(repo,f['name'],rev,token)
                    variants.append({'file':f['name'],'size_bytes':f['bytes'],'metadata':metadata})
                except Exception as exc:
                    warnings.append(f"{f['name']}: GGUF header unavailable ({type(exc).__name__})")
        if variants:
            gg = dict(variants[0]['metadata'],_variants=variants)
    return cfg, quant, file_rows, tensors, rev, warnings, gg


def _quant(cfg, saved, tensors, gg):
    q = cfg.get('quantization') or cfg.get('quantization_config') or {}
    if not isinstance(q, dict):
        q = {'quant_method': str(q)}
    plan = saved.get('plan') or saved.get('quant_plan') or {}
    modules = saved.get('modules') or {}
    scheme = saved.get('scheme') or q.get('quant_method') or q.get('method') or q.get('mode') or ('mlx' if cfg.get('quantization') else '')
    parts = []
    for name, value in q.items():
        if isinstance(value, dict):
            parts.append({'name':name, 'scheme':value.get('mode',scheme), 'bits':value.get('bits')})
    if isinstance(plan, dict):
        parts.extend({'name':k,'scheme':v,'bits':None} for k,v in plan.items() if k != 'activation')
    for name, value in modules.items():
        kind = value.get('kind','unknown')
        match = re.search(r'(?:int|w)([248])',str(kind))
        parts.append({'name':name,'scheme':kind,'bits':int(match[1]) if match else value.get('bits')})
    bits = q.get('bits') or q.get('nbits') or q.get('weight_bits')
    if saved and not bits:
        match = re.search(r'(?:int|fp|float)(\d+)',str(scheme))
        bits = int(match[1]) if match else None
    if gg:
        variants = gg.get('_variants',[])
        if len(variants)>1:
            parts.extend({'name':v['file'],'scheme':v['metadata'].get('quant'),'bits':None} for v in variants)
        scheme = gg.get('quant') or 'GGUF'
        match = re.search(r'(?:IQ|Q|TQ)(\d)', str(scheme))
        bits = int(match[1]) if match else None
    if not scheme and any(t.get('dtype','').startswith(('I','U','F8')) for t in tensors.values()):
        scheme = 'packed/unknown'
    if not scheme and not parts:
        return None
    return {'scheme':scheme or 'mixed', 'bits':bits, 'mixed':len({(p.get('scheme'),p.get('bits')) for p in parts} | {(scheme,bits)})>1 or bool(plan), 'parts':parts,
            'plan':plan or None, 'group_size':q.get('group_size'), 'bits_per_weight':None,'basis':'config and weight headers'}


def _runtime(cfg, files, quant):
    names = [f['name'] for f in files]
    if any(n.endswith('.gguf') for n in names) and not any(n.endswith('.safetensors') for n in names):
        return 'llama.cpp'
    if platform.system() == 'Darwin' and platform.machine() == 'arm64':
        from .native import wants
        if wants(cfg):
            return 'mlx-vlm'
    if cfg.get('quantization') and (not cfg.get('quantization_config') or cfg.get('quantization_config')==cfg['quantization']):
        return 'mlx'
    if cfg.get('model_file'):
        return 'mlx-vlm' if any(cfg.get(k) for k in ('vision_config','audio_config','vision_tower','decision_types')) else 'mlx'
    if platform.system() == 'Darwin' and platform.machine() == 'arm64':
        spec = importlib.util.find_spec('mlx_lm')
        if spec and spec.submodule_search_locations:
            d = Path(next(iter(spec.submodule_search_locations)))
            typ = str(cfg.get('model_type','')).replace('-','_')
            if any(cfg.get(k) for k in ('vision_config','audio_config','vision_tower')):
                return 'mlx-vlm'
            from .mlx_models import has_model as _has_local_mlx_model
            if ((d/'models'/f'{typ}.py').is_file() or _has_local_mlx_model(typ)) and not quant and any(n.startswith('model') and n.endswith('.safetensors') for n in names):
                return 'mlx'
    return 'torch'


def fit(weight_bytes):
    import psutil
    total = psutil.virtual_memory().total
    reserve = max(2 << 30, int(total * .15))
    estimate = int(weight_bytes * 1.2) if weight_bytes else None
    return {'status':'unknown' if estimate is None else 'ok' if estimate <= total-reserve else 'offload',
            'required_bytes':estimate, 'total_bytes':total, 'reserve_bytes':reserve,
            'basis':'estimate: checkpoint bytes × 1.2; context/KV and other applications require additional memory'}


def _remote_resolve(repo: str) -> dict | None:
    from . import openrouter_free
    parsed = openrouter_free.parse_remote(repo)
    if parsed is None:
        return None
    provider, model_id = parsed
    meta = openrouter_free.lookup_model(model_id) if provider == "openrouter" else None
    ctx = meta.get("context_length") if meta else None
    return {
        "version": VERSION, "id": repo, "revision": "remote", "checked_at": time.time(),
        "source": provider, "format": "remote", "formats": ["remote"],
        "runtime": provider, "runtime_basis": f"{provider} API; no local weights downloaded",
        "quantization": None, "already_quantized": False, "quantize_notice": "",
        "size_bytes": 0, "weight_bytes": 0, "parameters": None, "context_length": ctx,
        "fine_tune": {"as_is": False, "mode": "none", "reason": "Remote API models are inference only"},
        "composition": [{"key": k, "label": LABELS[k], "params": 0, "bytes": 0, "tensors": 0, "dtypes": [], "weight_formats": []} for k in GROUPS],
        "composition_basis": "remote API", "files": [], "variants": [],
        "fits": {"status": "ok", "required_bytes": 0, "total_bytes": 0, "reserve_bytes": 0, "basis": "Runs via remote API; uses no local RAM"},
        "warnings": [],
    }


def resolve(repo, *, token=None, revision=None, refresh=False):
    repo = str(repo).strip()
    remote_data = _remote_resolve(repo)
    if remote_data is not None:
        return remote_data
    p = Path(repo).expanduser()
    cache = paths.SETTINGS_DIR/'registration'/(hashlib.sha256((repo+'@'+str(revision)).encode()).hexdigest()+'.json')
    old = statefiles.read(cache)
    fingerprint = _fingerprint(p) if p.exists() else None
    if not refresh and old.get('version') == VERSION and ((fingerprint and old.get('revision') == fingerprint) or
                                                        (not fingerprint and time.time()-old.get('checked_at',0) < TTL)):
        return old
    cfg, saved, files, tensors, rev, warnings, gg = _read(repo, token, revision)
    quant = _quant(cfg, saved, tensors, gg)
    groups = {k:{'key':k,'label':LABELS[k],'params':0,'bytes':0,'tensors':0,'dtypes':[],'weight_formats':[]} for k in GROUPS}
    logical_params = 0
    for name, t in tensors.items():
        row = groups[_group(name)]
        n = math.prod(t.get('shape',[]))
        offsets = t.get('data_offsets',[0,0])
        row['bytes'] += offsets[1]-offsets[0]
        row['tensors'] += 1
        if t['dtype'] not in row['dtypes']:
            row['dtypes'].append(t['dtype'])
        count = n
        if name.endswith(('.weight','.qweight','.weight_int8','.codes')):
            bits = {'F32':32,'F16':16,'BF16':16,'F64':64,'I8':8,'U8':8}.get(t['dtype'])
            scheme = t['dtype']
            if cfg.get('quantization') and t['dtype'] in ('U32','I32'):
                module_q = cfg['quantization'].get(name.rsplit('.',1)[0],cfg['quantization'])
                if isinstance(module_q,dict):bits=module_q.get('bits');scheme=module_q.get('mode','mlx')
            entry = {'scheme':scheme,'bits':bits}
            if entry not in row['weight_formats']:row['weight_formats'].append(entry)
        if cfg.get('quantization') and name.endswith('.weight') and t['dtype'] in ('U32','I32'):
            module = name.rsplit('.',1)[0]
            q = cfg['quantization'].get(module, cfg['quantization'])
            bits = q.get('bits') if isinstance(q,dict) else None
            if bits:
                count = n*32/int(bits)
        elif cfg.get('quantization') and name.endswith(('.scales','.biases')):
            count = 0
        row['params'] += int(count)
        logical_params += int(count)
    tensor_bytes = sum(r['bytes'] for r in groups.values())
    if quant and logical_params and cfg.get('quantization'):
        quant['bits_per_weight'] = tensor_bytes*8/logical_params
    weight_bytes = sum(f['bytes'] or 0 for f in files if f['name'].endswith(('.safetensors','.gguf','.onnx','.onnx_data','.bin','.pt','.pth')))
    fmt = 'gguf' if gg or any(f['name'].endswith('.gguf') for f in files) and not tensors else 'safetensors' if tensors else 'onnx' if any(f['name'].endswith('.onnx') for f in files) else 'pytorch' if weight_bytes else 'unknown'
    fmts = []
    if fmt == 'gguf' or any(f['name'].endswith('.gguf') for f in files): fmts.append('gguf')
    if cfg.get('quantization') and (not cfg.get('quantization_config') or cfg.get('quantization_config') == cfg['quantization']): fmts.append('mlx')
    if tensors or any(f['name'].endswith('.safetensors') for f in files): fmts.append('safetensors')
    if any(f['name'].endswith('.onnx') for f in files): fmts.append('onnx')
    if fmt == 'pytorch': fmts.append('pytorch')
    if quant and not quant.get('plan') and tensors:
        derived = {}
        for g in groups.values():
            if not g['params'] and not g['bytes']:
                continue
            wf = g['weight_formats']
            bits_list = [x.get('bits') for x in wf if x.get('bits')]
            schemes = [str(x.get('scheme') or '').lower() for x in wf]
            b = min(bits_list) if bits_list else None
            if g['key'] in ('embeddings', 'per_layer_embeddings'):
                derived[g['key']] = 'int8 rows' if (b == 8 or any('i8' in s or 'u8' in s or 'int8' in s for s in schemes)) else ('bf16' if any('bf16' in s for s in schemes) else 'fp16' if b == 16 else 'keep')
            else:
                derived[g['key']] = 'int4' if b == 4 else ('int8' if (b == 8 or any('i8' in s or 'u8' in s or 'int8' in s or 'fp8' in s or 'f8' in s for s in schemes)) else ('fp16' if b == 16 else 'keep'))
        if derived:
            quant['plan'] = derived
    runtime = 'onnxruntime' if fmt == 'onnx' else _runtime(cfg, files, quant)
    text = cfg.get('text_config') or cfg
    context = next((text[k] for k in ('max_position_embeddings','n_positions','max_seq_len','seq_length') if isinstance(text.get(k),int)),None)
    if not context:
        context = next((v for k,v in gg.items() if k.endswith('.context_length')),None)
    can_train = runtime not in ('llama.cpp', 'onnxruntime') and (not quant or (runtime.startswith('mlx') and quant['scheme'] in ('mlx','affine','mxfp4','mxfp8','nvfp4')) or quant['scheme'] in ('quanto','quanto_int4','quanto_int8'))
    train_unknown = bool(quant and not can_train and runtime not in ('llama.cpp', 'onnxruntime'))
    data = {'version':VERSION, 'id':repo, 'revision':rev, 'checked_at':time.time(), 'source':'local' if p.exists() else 'hub',
            'format':fmt,'formats':fmts,'runtime':runtime,'runtime_basis':'metadata; execution may fall back when an architecture is unsupported',
            'quantization':quant, 'already_quantized':quant is not None,
            'quantize_notice':'Already quantized; keep the stored format unless you explicitly request a conversion.' if quant else '',
            'size_bytes':sum(f['bytes'] or 0 for f in files), 'weight_bytes':weight_bytes,
            'parameters':logical_params or None, 'context_length':context,
            'fine_tune':{'as_is':None if train_unknown else can_train,'mode':'adapters' if quant else 'full or adapters',
                         'reason':'ONNX is export/inference only' if runtime=='onnxruntime' else 'GGUF is inference only' if runtime=='llama.cpp' else 'Adapter gradients supported by this storage format' if quant and can_train else 'Adapter gradients depend on this quantization kernel and device; support has not been verified' if quant else 'Floating checkpoint'},
            'composition':list(groups.values()), 'composition_basis':'weight headers' if tensors else 'unavailable',
            'files':files,'variants':gg.get('_variants',[]),'fits':fit(weight_bytes),'warnings':warnings}
    statefiles.write(cache,data)
    return data


_BPW_MAP = {
    'keep': None, 'none': None,
    'float32': 32.0, 'fp32': 32.0,
    'float16': 16.0, 'fp16': 16.0, 'bfloat16': 16.0, 'bf16': 16.0, 'dynamic_fp16': 16.0, 'auto': 16.0,
    'dynamic_int8': 8.2, 'dynamic_int8_channel': 8.2, 'int8_weight_only': 8.2, 'quanto_int8': 8.2, 'quanto_float8': 8.5,
    'int8': 8.2, 'int8 rows': 8.2, 'mlx q8': 8.5, 'mlx mxfp8': 8.5,
    'mlx q6': 6.5, 'mlx q5': 5.5,
    'dynamic_int4': 4.5, 'int4_weight_only': 4.5, 'quanto_int4': 4.5, 'nf4 (bitsandbytes)': 4.5,
    'int4': 4.5, 'mlx q4': 4.5, 'mlx mxfp4': 4.25, 'mlx nvfp4': 4.25,
    'mlx q3': 3.5, 'mlx q2': 2.5,
    'mlx mixed_4_6': 4.75, 'mlx mixed_3_6': 4.1, 'mlx mixed_3_4': 3.4, 'mlx mixed_2_6': 3.2,
}


def predict_loading(facts: dict | None, *, runtime: str = '', quant: str = 'none', plan: dict | None = None,
                    dtype: str = 'auto', preflight: str = 'fit', resident_blocks: int = -1,
                    gpu_layers: int = -1) -> dict:
    """Predict memory footprint and offload behavior from checkpoint facts and selected runtime/quant."""
    import psutil
    vm = psutil.virtual_memory()
    cfg = paths.settings()
    reserve_gb = float(cfg.get('system_reserve_gb') or 0)
    reserve_bytes = int(reserve_gb * (1 << 30)) if reserve_gb > 0 else max(2 << 30, int(vm.total * 0.15))
    budget_bytes = max(0, vm.total - reserve_bytes)
    free_bytes = vm.available

    facts = facts or {}
    already_q = bool(facts.get('already_quantized'))
    comp = facts.get('composition') or []
    base_bytes = int(facts.get('weight_bytes') or facts.get('size_bytes') or 0)
    total_params = int(facts.get('parameters') or 0)

    def _bpw_for(fmt_name: str, default_bpw: float) -> float:
        b = _BPW_MAP.get(str(fmt_name or '').strip())
        return float(b) if b is not None else default_bpw

    dt_bpw = 32.0 if dtype == 'float32' else 16.0
    if plan and isinstance(plan, dict) and any(g in plan for g in GROUPS) and comp and not already_q:
        pred_w = 0
        for g in comp:
            key = g.get('key')
            p = int(g.get('params') or 0)
            gb = int(g.get('bytes') or 0)
            choice = plan.get(key, 'keep')
            if choice == 'keep' or not p:
                pred_w += gb if gb else int(p * dt_bpw / 8.0)
            else:
                pred_w += int(p * _bpw_for(choice, dt_bpw) / 8.0)
    elif already_q and (quant in ('none', '', 'keep') or not quant):
        pred_w = base_bytes
    elif already_q:
        pred_w = base_bytes
    elif quant in ('none', '', 'keep'):
        if total_params and dtype in ('float16', 'bfloat16', 'float32'):
            pred_w = int(total_params * (dt_bpw / 8.0))
        else:
            pred_w = base_bytes
    else:
        q_bpw = _bpw_for(quant, dt_bpw)
        if comp and any(g.get('params') for g in comp):
            pred_w = 0
            for g in comp:
                p = int(g.get('params') or 0)
                key = g.get('key')
                if quant == 'dynamic_int4' and key == 'lm_head':
                    pred_w += int(p * 8.2 / 8.0)
                elif quant.startswith('mlx mixed_') and key in ('embeddings', 'lm_head', 'vision_audio'):
                    hi = 6.5 if quant.endswith('_6') else 4.5
                    pred_w += int(p * hi / 8.0)
                else:
                    pred_w += int(p * q_bpw / 8.0)
        elif total_params:
            pred_w = int(total_params * (q_bpw / 8.0))
        elif base_bytes:
            pred_w = int(base_bytes * (q_bpw / 16.0))
        else:
            pred_w = 0

    kv_and_overhead = max(128 << 20, int(pred_w * 0.2)) if pred_w else 0
    required_bytes = pred_w + kv_and_overhead
    fits_budget = required_bytes <= budget_bytes if pred_w else None
    fits_free = required_bytes <= free_bytes if pred_w else None
    rt = str(runtime or facts.get('runtime') or '')
    status = 'unknown' if not pred_w else ('ok' if fits_budget else 'offload')
    if status == 'ok' and fits_free is False:
        status = 'tight'

    if 'llama.cpp' in rt:
        if gpu_layers == 0:
            offload = 'CPU only (0 GPU layers configured); KV and weights stay in system RAM.'
        elif gpu_layers > 0:
            offload = f'{gpu_layers} layers placed on Metal GPU; remaining layers execute on CPU.'
        elif status == 'offload':
            offload = 'Over memory budget: llama.cpp --fit splits excess layers/KV to CPU or slower swap.'
        else:
            offload = 'All layers fit on Metal GPU (gpu_layers = -1).'
    elif 'disk offload' in rt:
        offload = 'Torch disk offload streams layer weights from the offload folder on every pass.'
    elif 'MLX' in rt or rt.startswith('mlx'):
        if resident_blocks is not None and int(resident_blocks) >= 0:
            offload = f'MLX keeps {resident_blocks} blocks resident and streams the rest per pass via os.preadv.'
        elif status == 'offload' and preflight == 'fit':
            offload = 'Over budget with Auto-fit: dense keeps top-influence blocks resident & streams rest via os.preadv; MoE caches hot experts with LCP eviction.'
        elif status == 'offload':
            offload = 'Over budget with preflight = Load as configured: may swap or fail Metal allocation.'
        elif status == 'tight':
            offload = 'Fits total RAM budget but exceeds currently free RAM; OS file cache / idle apps may reclaim, or enable Auto-fit streaming.'
        else:
            offload = 'Fits free unified memory; all weights remain resident on Apple GPU.'
    else:
        if status == 'offload' and preflight == 'fit':
            offload = 'Exceeds free memory; recommend disk offload or 4-bit CPU quantization (dynamic_int4).'
        elif status == 'offload':
            offload = 'Exceeds free memory with automatic fit disabled; OS may page heavily.'
        else:
            offload = 'All quantized weights stay resident in RAM.'

    return {
        'weight_bytes': pred_w,
        'kv_overhead_bytes': kv_and_overhead,
        'required_bytes': required_bytes,
        'total_ram_bytes': vm.total,
        'available_ram_bytes': free_bytes,
        'reserve_bytes': reserve_bytes,
        'budget_bytes': budget_bytes,
        'status': status,
        'offload_behavior': offload,
    }
