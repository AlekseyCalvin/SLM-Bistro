"""Lightweight page APIs for P5. Importing routes never imports a model framework."""
from __future__ import annotations

from . import library as L, registration as R, workspace as W


def _pick(q, body, key, default=None):
    return body.get(key, (q.get(key) or [default])[0])


def api_library(q, body):
    return L.inventory()


def api_delete(q, body):
    if not isinstance(body.get('trash',True),bool):
        raise ValueError('trash must be true or false')
    return L.delete(body['path'],trash=body.get('trash',True))


def api_migrate(q, body):
    if not isinstance(body.get('execute',False),bool):
        raise ValueError('execute must be true or false')
    return L.migrate(execute=body.get('execute',False),sources=body.get('sources'))


def api_settings(q, body):
    return {'keep_downloads':L.policy(body.get('keep_downloads'))}


def api_facts(q, body):
    return R.resolve(_pick(q,body,'model') or _pick(q,body,'repo'),refresh=body.get('refresh',False),revision=body.get('revision'))


def api_register(q, body):
    repo = body.get('model') or body.get('repo')
    facts = R.resolve(repo,refresh=body.get('refresh',False),revision=body.get('revision'))
    entry = W.add(repo,body.get('kind','model'),name=body.get('name',''),metadata={'facts':facts})
    return {'entry':entry,'facts':facts,'workspace':W.select(repo) if body.get('select',True) else W.active()}


def _as_bool(v, default: bool = False) -> bool:
    if isinstance(v, bool):
        return v
    if v is None:
        return default
    return str(v).strip().lower() in ('1', 'true', 'yes', 'on')


def _quant_catalog(facts: dict | None, runtime: str, dtype: str, caps: dict, has_llama: bool, has_bnb: bool, has_quanto: bool, is_arm: bool, is_mac: bool) -> list[dict]:
    AX, GH = 'https://arxiv.org/abs/', 'https://github.com/'
    devs = caps.get('devices') or []
    rt_rows = {r.get('runtime'): r for r in (caps.get('runtimes') or [])}
    mlx_row = rt_rows.get('MLX', {})
    mlx_ready = bool(is_mac and is_arm and importlib_find('mlx') and 'Unavailable' not in str(mlx_row.get('device', '')))
    torch_ready = bool(importlib_find('torch'))
    preflight = _settings_preflight()
    # Dynamic CPU quantization FIRST per R5 specification, followed by weight-only CPU, MLX GPU formats, and unquantized.
    specs = [
        ('dynamic_int4', 'dynamic_cpu', 4.5, 'Dynamic INT4 (W4A8 KleidiAI, bf16 scales; head int8)',
         is_arm and torch_ready,
         'Arm64 KleidiAI qai8dxp×qsi4c32p kernel (supported here)' if is_arm else 'Requires Arm64 KleidiAI CPU; x86 falls back to scalar fp32 kernel',
         not mlx_ready, True,
         '7B body: 18.6 tok/s (8 thr), 3.65 GB; Qwen2.5-1.5B: 39.7 tok/s (4 thr), PPL 12.97, 1.98 GB [BENCHMARKS.md L186, L200]',
         f'Arm KleidiAI ({GH}ARM-software/kleidiai); PyTorch int4mm_kernel.cpp'),
        ('dynamic_int8', 'dynamic_cpu', 8.2, 'Dynamic INT8 activations × INT8 weights (qnnpack / fbgemm)',
         torch_ready, 'PyTorch dynamic linear (note: scales activations per call, not per token)',
         False, False,
         '7B body: 8.4 / 8.3 tok/s (4 / 8 thr), 6.49 GB; prefill 37.9 tok/s [BENCHMARKS.md L185]',
         'PyTorch torch.ao.quantization dynamic linear; BENCHMARKS.md'),
        ('dynamic_int8_channel', 'dynamic_cpu', 8.2, 'Dynamic INT8 per-token (_int_mm)',
         torch_ready, 'Per-token int8 activation quantization via torch._int_mm; exact rows',
         False, False,
         'Exact per-token row scaling; ~5× slower than qnnpack/fbgemm on decode shape [cpu_kernels.py L8-9]',
         'PyTorch torch._int_mm (bistro/cpu_kernels.py)'),
        ('dynamic_fp16', 'dynamic_cpu', 16.0, 'Dynamic FP16 weights, FP32 activations (qnnpack/fbgemm)',
         torch_ready, 'Keeps greedy outputs identical to float where dynamic_int8 drifts',
         False, False,
         'Half weight footprint vs fp32 while matching fp32 greedy rows [cpu_kernels.py L16-18]',
         'PyTorch dynamic fp16 linear'),
        ('int8_weight_only', 'weight_cpu', 8.2, 'INT8 weight-only, bf16 activations (_weight_int8pack_mm)',
         torch_ready, 'PyTorch CPU packed int8 weights; chunked builder caps RAM spikes',
         False, False,
         '7B body: 5.2 / 6.3 tok/s (4 / 8 thr), 6.48 GB; compute-bound on M3 [BENCHMARKS.md L183]',
         'PyTorch _weight_int8pack_mm (bistro/cpu_kernels.py)'),
        ('int4_weight_only', 'weight_cpu', 4.5, 'INT4 weight-only, bf16 activations (_weight_int4pack_mm_for_cpu)',
         torch_ready, 'Tinygemm group-wise uint4 weights for CPU',
         False, False,
         '7B body: 3.7 / 4.0 tok/s, 3.44 GB; Qwen2.5-1.5B: 13.9 tok/s, PPL 13.45 [BENCHMARKS.md L184, L198]',
         'PyTorch _weight_int4pack_mm_for_cpu (bistro/cpu_kernels.py)'),
        ('quanto_int8', 'weight_cpu', 8.2, 'Optimum-Quanto INT8 weights (portable safetensors)',
         has_quanto and torch_ready, 'Available via optimum-quanto' if has_quanto else 'optimum-quanto not installed',
         False, False, 'Portable INT8 Linear replacement; slower than native KleidiAI/qnnpack decode', 'huggingface/optimum-quanto'),
        ('quanto_int4', 'weight_cpu', 4.5, 'Optimum-Quanto INT4 weights (portable safetensors)',
         has_quanto and torch_ready, 'Available via optimum-quanto' if has_quanto else 'optimum-quanto not installed',
         False, False, 'Portable INT4 Linear replacement (~3.5× memory cut)', 'huggingface/optimum-quanto'),
        ('quanto_float8', 'weight_cpu', 8.5, 'Optimum-Quanto FP8 weights',
         has_quanto and torch_ready, 'Available via optimum-quanto' if has_quanto else 'optimum-quanto not installed',
         False, False, 'FP8 weight compression via optimum-quanto', 'huggingface/optimum-quanto'),
        ('mlx q4', 'mlx', 4.5, 'MLX Affine 4-bit (g64) — on-load or stored Metal',
         mlx_ready, 'Apple GPU Metal kernel (fastest general 4-bit on Apple silicon)' if mlx_ready else 'Requires Apple Silicon + MLX Metal runtime',
         mlx_ready, False,
         'Qwen3-0.6B: 168.8 tok/s (stored: 203.5); 7B body: 18.9 tok/s, prefill 192; 0.5B-4bit: 243.9 tok/s [BENCHMARKS.md L33, L50, L180, L296]',
         f'ml-explore/mlx & mlx-lm ({GH}ml-explore/mlx-lm)'),
        ('mlx mxfp4', 'mlx', 4.25, 'MLX Microscaling FP4 (MXFP4) on Apple GPU',
         mlx_ready, 'Smallest 4-bit MLX format (g32 shared exponent); hardware Metal kernel' if mlx_ready else 'Requires Apple Silicon + MLX Metal runtime',
         False, False,
         'Qwen3-0.6B: 181.6 tok/s, 0.29 GB weights, 0.48 GB peak [BENCHMARKS.md L51]',
         f'ml-explore/mlx-lm; OCP MX Spec ({GH}ml-explore/mlx-lm)'),
        ('mlx q6', 'mlx', 6.5, 'MLX Affine 6-bit (g64)',
         mlx_ready, 'Higher accuracy than q4 with ~1.5× weight size vs q4' if mlx_ready else 'Requires Apple Silicon + MLX',
         False, False,
         'Qwen3-0.6B: 124.3 tok/s, 0.45 GB weights [BENCHMARKS.md L49]', f'ml-explore/mlx-lm ({GH}ml-explore/mlx-lm)'),
        ('mlx q8', 'mlx', 8.5, 'MLX Affine 8-bit (g64)',
         mlx_ready, 'Near-lossless 8-bit weights on Metal GPU' if mlx_ready else 'Requires Apple Silicon + MLX',
         False, False,
         'Qwen3-0.6B: 101.0 tok/s, 0.59 GB; 7B body: 10.4 tok/s [BENCHMARKS.md L48, L181]', f'ml-explore/mlx-lm ({GH}ml-explore/mlx-lm)'),
        ('mlx q5', 'mlx', 5.5, 'MLX Affine 5-bit (g64)',
         mlx_ready, 'Between q4 and q6 in memory and fidelity' if mlx_ready else 'Requires Apple Silicon + MLX',
         False, False, '~5.5 bits/weight Metal affine kernels', f'ml-explore/mlx-lm ({GH}ml-explore/mlx-lm)'),
        ('mlx q3', 'mlx', 3.5, 'MLX Affine 3-bit (g64)',
         mlx_ready, 'Aggressive compression for large models' if mlx_ready else 'Requires Apple Silicon + MLX',
         False, False, 'Higher perplexity than 4-bit; use mixed_3_6 to protect sensitive layers', f'ml-explore/mlx-lm ({GH}ml-explore/mlx-lm)'),
        ('mlx q2', 'mlx', 2.5, 'MLX Affine 2-bit (g64)',
         mlx_ready, 'Minimum footprint (~2.5 bpw), measurable quality loss' if mlx_ready else 'Requires Apple Silicon + MLX',
         False, False, 'Ultra-low bit-width; pair sensitive heads via mixed_2_6', f'ml-explore/mlx-lm ({GH}ml-explore/mlx-lm)'),
        ('mlx mxfp8', 'mlx', 8.5, 'MLX Microscaling FP8 (MXFP8)',
         mlx_ready, '8-bit microscaling float format on Metal' if mlx_ready else 'Requires Apple Silicon + MLX',
         False, False, 'Dynamic range of FP8 with per-block scale', f'ml-explore/mlx-lm ({GH}ml-explore/mlx-lm)'),
        ('mlx nvfp4', 'mlx', 4.25, 'MLX NVFP4 (block 16 FP4)',
         mlx_ready, 'Fine-grained FP4 block format on Metal' if mlx_ready else 'Requires Apple Silicon + MLX',
         False, False, '4-bit float with 16-element E4M3 scales', f'ml-explore/mlx-lm ({GH}ml-explore/mlx-lm)'),
        ('mlx mixed_4_6', 'mlx', 4.75, 'MLX Mixed 4/6-bit (attention/embeddings/head 6-bit, rest 4-bit)',
         mlx_ready, 'Protect sensitive projections after Q4_K_M' if mlx_ready else 'Requires Apple Silicon + MLX',
         False, False, 'Protects lm_head, embeddings and attention projections at 6-bit', f'mlx-lm convert mixed_quant_predicate_builder ({GH}ml-explore/mlx-lm)'),
        ('mlx mixed_3_6', 'mlx', 4.1, 'MLX Mixed 3/6-bit (sensitive layers 6-bit, rest 3-bit)',
         mlx_ready, 'Fits tighter RAM budgets while guarding head & attention' if mlx_ready else 'Requires Apple Silicon + MLX',
         False, False, '3-bit MLP with 6-bit attention and output head', f'mlx-lm convert ({GH}ml-explore/mlx-lm)'),
        ('mlx mixed_3_4', 'mlx', 3.4, 'MLX Mixed 3/4-bit (sensitive layers 4-bit, rest 3-bit)',
         mlx_ready, 'Light 3/4-bit recipe' if mlx_ready else 'Requires Apple Silicon + MLX',
         False, False, '3-bit MLP with 4-bit attention and output head', f'mlx-lm convert ({GH}ml-explore/mlx-lm)'),
        ('mlx mixed_2_6', 'mlx', 3.2, 'MLX Mixed 2/6-bit (sensitive layers 6-bit, rest 2-bit)',
         mlx_ready, 'Extreme compression preserving embeddings/head at 6-bit' if mlx_ready else 'Requires Apple Silicon + MLX',
         False, False, '2-bit body with 6-bit sensitive modules', f'mlx-lm convert ({GH}ml-explore/mlx-lm)'),
        ('none', 'none', 16.0, 'Unquantized (keep checkpoint precision / weights dtype)',
         True, 'Full stored or cast dtype precision (no quantization loss)',
         False, False,
         'Qwen3-0.6B bf16 MLX: 66.5 tok/s; torch·MPS bf16 0.5B: 67.7 tok/s; 7B CPU bf16: 5.8 tok/s [BENCHMARKS.md L47, L182, L254]',
         'local_mlx/BENCHMARKS.md'),
    ]
    specs[-1:-1] = _torch_extra_specs(devs, torch_ready)
    out = []
    for qid, grp, bpw, label, sup, reason, fast_here, fast_cpu, bench, cite in specs:
        pred = R.predict_loading(facts, runtime=runtime, quant=qid, dtype=dtype, preflight=preflight) if facts else None
        out.append({
            'id': qid, 'group': grp, 'bits': bpw, 'label': label,
            'supported': bool(sup), 'support_reason': reason,
            'fastest_here': bool(fast_here), 'fastest_cpu': bool(fast_cpu),
            'benchmark': bench, 'citation': cite,
            'prediction': pred,
        })
    return out


# Measured on an M3 through the app's loader (SmolLM2-135M, float16 182 tok/s on MPS), 2026-11-30.
_EXTRA_BENCH = {
    'bitsandbytes_nf4': 'SmolLM2-135M on MPS: 98 tok/s (float16 182); loads on the CPU and moves whole',
    'hqq_int4': 'SmolLM2-135M on MPS: 37 tok/s, greedy matched float16 for 20/48 tokens (near-tie)',
    'hqq_int8': 'SmolLM2-135M on MPS: 49 tok/s, greedy matched float16 for 48/48 tokens',
    'bitsandbytes_int8': 'LLM.int8(): CPU and CUDA; on MPS it measured 11 tok/s and keeps state on the CPU',
    'torchao_int8': 'Per-layer error about 0.5% on CPU; on MPS a whole float16 model ended at once',
}


def _torch_extra_specs(devs, torch_ready: bool) -> list[tuple]:
    """The installed torch quantizers (bitsandbytes, HQQ, torchao, Quanto) from quant_formats, the one place that
    checks packages and where each runs, as rows of this table."""
    from . import quant_formats as QF
    caps = QF.capabilities()
    families = ['cpu'] + [d for d in ('mps', 'cuda') if d in devs]
    seen: dict[str, dict] = {}
    for fam in families:
        for value, label, bpw, why, source in QF._torch_extra(caps, f'torch-{fam}'):
            if value.startswith('quanto'):
                continue   # the Quanto rows above already cover these
            row = seen.setdefault(value, {'label': label, 'bpw': bpw, 'why': why, 'source': source, 'where': []})
            row['where'].append(fam.upper() if fam != 'cpu' else 'CPU')
    return [(value, 'weight_cpu', r['bpw'], r['label'], torch_ready, f"{r['why']} Runs on {' and '.join(r['where'])}.",
             False, False, _EXTRA_BENCH.get(value, ''), r['source']) for value, r in seen.items()]


def importlib_find(name: str) -> bool:
    import importlib.util
    return importlib.util.find_spec(name) is not None


def _settings_preflight() -> str:
    from . import paths
    return str(paths.settings().get('preflight') or 'fit')


def _machine_info():
    import platform
    import shutil
    import psutil
    from . import paths, statefiles
    caps = statefiles.read(paths.SETTINGS_DIR / 'module-capabilities.json') or {}
    devs = caps.get('devices') or []
    rt_rows = caps.get('runtimes') or []
    is_mac = platform.system() == 'Darwin'
    is_arm = platform.machine().lower() in ('arm64', 'aarch64')
    llama_row = next((r for r in rt_rows if r.get('runtime') == 'llama.cpp'), {})
    has_llama_bin = bool((llama_row and 'Unavailable' not in str(llama_row.get('device', '')) and llama_row.get('version') != 'not installed')
                         or shutil.which('llama-server')
                         or any((paths.SETTINGS_DIR / 'llamacpp').glob('b*/llama-server')) if (paths.SETTINGS_DIR / 'llamacpp').exists() else False)
    llama_ver = str(llama_row.get('version') or '')
    llama_build = llama_ver[1:] if llama_ver.startswith('b') else (llama_ver or None)
    vm = psutil.virtual_memory()
    s = paths.settings()
    reserve_gb = float(s.get('system_reserve_gb') or 0) or round(max(2 << 30, int(vm.total * 0.15)) / (1 << 30), 2)
    mlx_rt = next((r for r in rt_rows if r.get('runtime') == 'MLX'), {})
    mlx_ready = bool(is_mac and is_arm and importlib_find('mlx') and 'Unavailable' not in str(mlx_rt.get('device', '')))
    torch_ready = importlib_find('torch')
    has_bnb = importlib_find('bitsandbytes')
    has_quanto = importlib_find('optimum')
    runtimes = []
    if is_mac and importlib_find('mlx'):
        runtimes.append({'id': 'MLX (auto → torch)', 'label': 'MLX (auto → torch)', 'supported': mlx_ready,
                         'reason': 'Apple GPU Metal when mlx-lm supports the repo; GGUF routes to llama.cpp; CPU quant routes to torch',
                         'fastest_here': mlx_ready,
                         'offload': 'Dense: streams excess blocks via os.preadv; MoE: caches hot experts with LCP eviction'})
        runtimes.append({'id': 'MLX only', 'label': 'MLX only', 'supported': mlx_ready,
                         'reason': 'Strict Apple GPU MLX; refuses silent torch CPU fallback',
                         'fastest_here': False,
                         'offload': 'Streams overflowing blocks or experts from disk when Auto-fit is on'})
    runtimes.append({'id': 'llama.cpp · Metal (GGUF)', 'label': 'llama.cpp · Metal (GGUF)',
                     'supported': has_llama_bin,
                     'reason': (f"llama-server {llama_ver or 'detected'}; 137–157 tok/s on 0.5B Q4_K_M" if has_llama_bin else 'Install llama.cpp under MANAGER → Runtimes'),
                     'fastest_here': False,
                     'offload': 'Splits layers between Metal GPU and CPU RAM via gpu_layers / --fit'})
    if 'mps' in devs:
        runtimes.append({'id': 'torch · MPS', 'label': 'torch · MPS', 'supported': torch_ready,
                         'reason': 'PyTorch Metal (bistro SDPA); bf16/fp16 dense, required for torch STEER hooks (67.7 tok/s on Qwen2.5-0.5B)',
                         'fastest_here': False, 'offload': 'Fits unified memory or falls back if MPS allocates past watermark'})
    if 'cuda' in devs:
        runtimes.append({'id': 'torch · CUDA', 'label': 'torch · CUDA', 'supported': torch_ready,
                         'reason': 'PyTorch CUDA GPU; required for bitsandbytes NF4', 'fastest_here': False, 'offload': 'Device map'})
    runtimes.extend([
        {'id': 'torch · CPU', 'label': 'torch · CPU', 'supported': torch_ready,
         'reason': f"PyTorch CPU; dynamic_int4 KleidiAI hits 18.6 tok/s @ 7B ({'supported' if is_arm else 'x86 reference slow'})",
         'fastest_here': not mlx_ready, 'offload': 'Weights and activations stay in system RAM'},
        {'id': 'disk offload (layer stream)', 'label': 'disk offload (layer stream)', 'supported': torch_ready,
         'reason': 'Accelerate disk offload for torch models larger than RAM',
         'fastest_here': False, 'offload': 'Streams modules from disk offload folder each forward pass'},
        {'id': 'transformers pipeline', 'label': 'transformers pipeline', 'supported': importlib_find('transformers'),
         'reason': 'Standard Hugging Face pipeline fallback', 'fastest_here': False, 'offload': 'Framework default'},
    ])
    machine = {
        'os': platform.system(), 'arch': platform.machine(), 'is_mac': is_mac, 'is_apple_silicon': is_mac and is_arm,
        'total_ram_bytes': vm.total, 'available_ram_bytes': vm.available, 'reserve_gb': reserve_gb,
        'devices': devs, 'runtimes': rt_rows, 'preflight': _settings_preflight(),
        'mlx_memory_gb': float(s.get('mlx_memory_gb') or 0),
        'mlx_wired': s.get('mlx_wired') or 'off',
        'has_llama': has_llama_bin, 'llama_build': llama_build,
    }
    return machine, runtimes, caps, has_llama_bin, has_bnb, has_quanto, is_arm, is_mac


def api_hub_local(q, body):
    from .hub_catalog import Search, local_catalog
    from dataclasses import fields
    options = {f.name: _pick(q, body, f.name, f.default) for f in fields(Search)}
    if _pick(q, body, 'size'):
        options['max_parameters_b'] = _pick(q, body, 'size')
    for key in ('min_parameters_b', 'max_parameters_b', 'max_download_gb'):
        options[key] = float(options[key] or 0)
    options['limit'] = int(options['limit'] or 50)
    items = local_catalog(Search(**options))
    return {'items': items, 'source': 'local', 'size_unit': 'billion parameters'}


def api_hub_confirm_download(q, body):
    """The person said yes to a large Hub download in the model browser."""
    from . import paths
    repo = str((body or {}).get('id') or '').strip()
    if repo.count('/') != 1:
        raise ValueError('Choose a Hub repository in owner/name form.')
    paths.confirm_download(repo)
    return {'ok': True, 'id': repo}


def api_hub_tree(q, body):
    from .hub_catalog import tree
    repo = _pick(q, body, 'id') or _pick(q, body, 'repo')
    if not repo:
        raise ValueError('Provide the repository id whose model tree to read.')
    return tree(str(repo))


def api_hub_inspect(q, body):
    from .hub_catalog import inspect as hub_inspect
    repo = _pick(q, body, 'id') or _pick(q, body, 'repo') or _pick(q, body, 'model')
    if not repo:
        raise ValueError('Select a model or provide an id/path to inspect.')
    kind = _pick(q, body, 'kind', 'model')
    data = hub_inspect(repo, kind=kind)
    return data


QP_GROUPS = ('attention', 'mlp', 'experts', 'lm_head', 'embeddings', 'per_layer_embeddings', 'vision_audio', 'other')
QP_GROUP_LABELS = {
    'attention': 'Attention projections', 'mlp': 'MLP / feed-forward', 'experts': 'MoE experts',
    'lm_head': 'Output head (lm_head)', 'embeddings': 'Token embeddings', 'per_layer_embeddings': 'Per-layer embeddings',
    'vision_audio': 'Vision / audio towers', 'other': 'Other Linear (SSM, adapters, …)',
}
QP_LINEAR_FORMATS = ('keep', 'fp16', 'int8', 'int4')
QP_EMBED_FORMATS = ('keep', 'fp16', 'bf16', 'int8 rows')
QP_ACT_MODES = ('auto', 'float32', 'bfloat16', 'int8 per-token', 'int8 per-tensor')


def api_loading(q, body):
    model = _pick(q, body, 'model') or _pick(q, body, 'repo')
    runtime = str(_pick(q, body, 'runtime', '') or '')
    quant = str(_pick(q, body, 'quant', 'none') or 'none')
    dtype = str(_pick(q, body, 'dtype', 'auto') or 'auto')
    plan = body.get('plan') if isinstance(body.get('plan'), dict) else None
    facts = None
    if model:
        facts = R.resolve(model, refresh=_as_bool(body.get('refresh'), False), revision=body.get('revision'))
    machine, runtimes, caps, has_llama, has_bnb, has_quanto, is_arm, is_mac = _machine_info()
    preflight = machine['preflight']
    eff_runtime = runtime or (facts.get('runtime') if facts else '') or (runtimes[0]['id'] if runtimes else 'torch · CPU')
    q_opts = _quant_catalog(facts, eff_runtime, dtype, caps, has_llama, has_bnb, has_quanto, is_arm, is_mac)
    prediction = R.predict_loading(facts, runtime=eff_runtime, quant=quant, plan=plan, dtype=dtype, preflight=preflight) if facts else None
    mixed_groups = [
        {'key': g, 'label': QP_GROUP_LABELS[g],
         'formats': list(QP_EMBED_FORMATS if g in ('embeddings', 'per_layer_embeddings') else QP_LINEAR_FORMATS)}
        for g in QP_GROUPS
    ]
    return {
        'machine': machine,
        'runtimes': runtimes,
        'quantizations': q_opts,
        'mixed_precision': {
            'groups': mixed_groups,
            'act_modes': list(QP_ACT_MODES),
            'da8w4_supported': False,
            'da8w4_note': 'torchao INT8×INT4 CPU kernel requires source build with USE_CPU_KERNELS=1 (absent from PyPI wheels).',
        },
        'facts': facts,
        'prediction': prediction,
    }


def api_search(q, body):
    from .hub_catalog import Search, local_catalog, search
    from dataclasses import fields
    options = {f.name:_pick(q,body,f.name,f.default) for f in fields(Search)}
    # Concise page aliases: size is billions of parameters; download size is GiB.
    if _pick(q,body,'size'):
        options['max_parameters_b'] = _pick(q,body,'size')
    for key in ('min_parameters_b','max_parameters_b','max_download_gb'):
        options[key] = float(options[key] or 0)
    options['limit'] = int(options['limit'])
    if not 1 <= options['limit'] <= 100:
        raise ValueError('limit must be between 1 and 100')
    if options['sort'] not in ('trending_score','downloads','likes','last_modified','created_at'):
        raise ValueError('sort must be trending_score, downloads, likes, last_modified or created_at')
    s_opt = Search(**options)
    res = {'items': search(s_opt), 'query': options['query'], 'size_unit': 'billion parameters'}
    if _as_bool(_pick(q, body, 'include_local', True), True) and options['kind'] != 'dataset':
        res['local_items'] = local_catalog(s_opt)
    return res


ROUTES = {'/api/library':api_library,'/api/library/delete':api_delete,'/api/library/migrate':api_migrate,
          '/api/library/settings':api_settings,'/api/model/register':api_register,'/api/model/facts':api_facts,
          '/api/model/loading':api_loading,'/api/hub/search':api_search,'/api/hub/local':api_hub_local,
          '/api/hub/inspect':api_hub_inspect,'/api/hub/tree':api_hub_tree,'/api/hub/confirm-download':api_hub_confirm_download}
PAGE_ONLY = {k:v for k,v in ROUTES.items() if k in ('/api/library/delete','/api/library/migrate','/api/library/settings','/api/model/register')}
