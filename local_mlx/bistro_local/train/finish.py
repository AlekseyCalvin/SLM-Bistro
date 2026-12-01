"""Successful-run finalization. Host helpers stay framework-free; merges run under the child's GPU lease."""
from __future__ import annotations

import gc
import json
import math
import os
from pathlib import Path
import shutil
import time

from .. import paths, statefiles

MIN_FREE = 20_000_000_000


def merged_path(s):
    out = Path(s.get('output_dir') or paths.ADAPTERS / s['name'])
    return out.parent / (out.name + '-merged')


def disk_check(s, job=None):
    """Account once per actual filesystem, including scratch, inputs and the output destination."""
    candidates = [paths.ROOT, paths.FAST, paths.WORK, paths.HUB, paths.SETTINGS_DIR,
                  Path(s.get('output_dir') or paths.ADAPTERS / (s.get('name') or 'run')), merged_path(s), Path('/tmp')]
    if job: candidates.append(Path(job))
    for key in ('model', 'data', 'reference', 'judge'):
        p = Path(str(s.get(key) or '')).expanduser()
        if s.get(key) and p.exists(): candidates.append(p)
    volumes = {}
    for p in candidates:
        while not p.exists() and p != p.parent: p = p.parent
        st = p.stat()
        key = str(st.st_dev)
        if key not in volumes:
            mount = p if p.is_dir() else p.parent
            while mount.parent != mount and mount.parent.stat().st_dev == st.st_dev: mount = mount.parent
            free = shutil.disk_usage(p).free
            volumes[key] = {'device': key, 'mount': str(mount), 'free_bytes': free, 'paths': [], 'low': free < MIN_FREE}
        volumes[key]['paths'].append(str(p))
    rows = list(volumes.values())
    confirmed = s.get('_merge_consent') or {}
    # Consent is local to this run and its low-space filesystems. It expires rather than becoming a global bypass.
    needed = [v for v in rows if v['low'] and not (v['device'] in confirmed.get('devices', []) and
              time.time() - float(confirmed.get('at') or 0) < 24 * 3600)]
    return {'volumes': rows, 'threshold_bytes': MIN_FREE, 'confirmation_required': bool(needed)}


def consent(s):
    report = disk_check(s)
    return {'devices': [v['device'] for v in report['volumes'] if v['low']], 'at': time.time()}


def best_checkpoint(events, artifact, validation=True):
    """Rank only weights that exist. Eval must be measured at that exact saved step; EMA spans preceding train logs."""
    ck = {int(e.get('step') or 0): dict(e) for e in events if e.get('kind') == 'checkpoint' and e.get('path') and Path(e['path']).exists()}
    metrics = [e for e in events if e.get('kind') == 'metric' and e.get('step') is not None]
    finals = [e for e in events if e.get('kind') == 'artifact' and e.get('role') == 'adapter' and e.get('step') is not None]
    if finals and Path(artifact).exists():
        step = int(finals[-1]['step'])
        ck.setdefault(step, {'step': step, 'path': str(artifact)})
    if not ck and Path(artifact).exists():
        last = max([int(e['step']) for e in metrics] or [0])
        ck[last] = {'step': last, 'path': str(artifact)}
    if not ck: raise ValueError('No saved checkpoint remains on this machine.')
    ema, scores, ev = None, {}, {}
    for e in sorted(metrics, key=lambda e: int(e['step'])):
        step = int(e['step'])
        loss = e.get('loss')
        if isinstance(loss, (float, int)) and math.isfinite(loss):
            ema = float(loss) if ema is None else .2 * float(loss) + .8 * ema
            scores[step] = ema
        loss = e.get('eval_loss')
        if validation and isinstance(loss, (float, int)) and math.isfinite(loss): ev[step] = float(loss)
    ranked = [(ev[n], n, 'validation loss') for n in ck if n in ev]
    if not ranked:
        for n in ck:
            preceding = [k for k in scores if k <= n]
            if preceding: ranked.append((scores[max(preceding)], n, 'smoothed train loss (EMA 0.2)'))
    if ranked:
        loss, n, basis = min(ranked, key=lambda x: (x[0], -x[1]))
    else:
        n, loss, basis = max(ck), None, 'latest saved checkpoint; no finite loss logged'
    return {**ck[n], 'loss': loss, 'basis': basis}


def read_events(job):
    result = []
    # Long runs carry token traces and terrain grids. Ranking needs only scalar losses and saved paths.
    with (Path(job) / 'events.jsonl').open() as stream:
        for line in stream:
            try: event = json.loads(line)
            except ValueError: continue
            if event.get('kind') in ('checkpoint', 'artifact', 'metric'):
                result.append({k: event[k] for k in ('kind', 'step', 'path', 'role', 'optimizer', 'loss', 'eval_loss') if k in event})
    return result


def trained_precision(s, job):
    recorded = statefiles.read(Path(job) / 'trained-precision.json')
    if recorded: return recorded
    config = statefiles.read(Path(s['model']) / 'config.json')
    quant = config.get('quantization') or config.get('quantization_config') or {}
    if quant.get('bits'):
        return {'scheme': 'q' + str(quant['bits']), 'quantization': quant, 'basis': 'loaded base config'}
    if s.get('framework') == 'mlx' and s.get('adapter') in ('qlora4', 'qlora8'):
        bits = 4 if s['adapter'] == 'qlora4' else 8
        return {'scheme': 'q' + str(bits), 'quantization': {'bits': bits, 'group_size': 64}, 'basis': 'mlx-lm-lora QLoRA setting'}
    dtype = config.get('torch_dtype') or config.get('dtype') or s.get('precision') or 'float32'
    return {'scheme': dtype if dtype in ('float16', 'bfloat16', 'float32') else 'float32', 'basis': 'base dtype'}


def recommendation(folder, precision):
    import psutil
    import platform
    size = sum(f.stat().st_size for f in Path(folder).glob('*.safetensors') if not f.name.startswith('._'))
    free = psutil.virtual_memory().available
    reserve = 0
    memory_basis = 'system available memory'
    if platform.system() == 'Darwin':
        from ..headroom import host
        memory = host(max_age=0)
        free, reserve = memory['available'], memory['floor']
        memory_basis = 'Bistro memory governor available; its OS floor is reserved'
    fits = size * 1.4 < max(0, free - reserve)
    return {'weight_bytes': size, 'available_bytes': free, 'reserve_bytes': reserve,
            'basis': 'estimate: saved tensor bytes × 1.4 versus ' + memory_basis + '; context adds KV memory',
            'suggested_precision': precision if fits else 'q4', 'max_new_tokens': 256, 'context_tokens': 2048,
            'text': (f'{size / 2**30:.2f} GiB weights; {free / 2**30:.2f} GiB RAM available now. ' +
                     ('Keep this precision; start with 2,048 context tokens and 256 output tokens.' if fits else
                      'Choose 4-bit for inference; start with 2,048 context tokens and 256 output tokens.'))}


def _mlx_merge(s, selected, dst, precision, trained):
    import mlx.core as mx
    from mlx.utils import tree_flatten, tree_unflatten
    from mlx_lm.utils import load, save, quantize_model, dequantize_model
    from .compat import install_remote_code
    install_remote_code()
    adapter = Path(selected['path'])
    model, tok, cfg = load(s['model'], return_config=True, trust_remote_code=True)
    if trained['scheme'] in ('q4', 'q8') and not (cfg.get('quantization') or cfg.get('quantization_config')):
        model, cfg = quantize_model(model, cfg, int(trained.get('quantization', {}).get('group_size', 64)), int(trained['scheme'][1:]))
    if s.get('adapter') == 'full':
        model.load_weights(str(adapter / 'adapters.safetensors' if adapter.is_dir() else adapter))
    else:
        from mlx_lm.tuner.utils import linear_to_lora_layers
        root = adapter if adapter.is_dir() else adapter.parent
        weights = mx.load(str(root / 'adapters.safetensors' if adapter.is_dir() else adapter))
        config = statefiles.read(root / 'adapter_config.json')
        params = config.get('lora_parameters') or {}
        params = {**params, 'rank': params.get('rank', s['lora_r']),
                  'scale': params.get('scale', s['lora_alpha'] / s['lora_r']),
                  'dropout': params.get('dropout', 0),
                  'keys': list({n.rsplit('.', 1)[0] for n in weights if n.endswith('.lora_a')})}
        linear_to_lora_layers(model, 0, params, use_dora=s.get('adapter') == 'dora')
        model.load_weights(list(weights.items()), strict=False)
        floating = precision not in ('q4', 'q8')
        mods = [(n, m.fuse(dequantize=floating)) for n, m in model.named_modules() if hasattr(m, 'fuse')]
        if not mods: raise ValueError('No mergeable adapter modules were found in the saved checkpoint.')
        model.update_modules(tree_unflatten(mods))
    existing = cfg.get('quantization') or cfg.get('quantization_config')
    want_bits = int(precision[1:]) if precision.startswith('q') else None
    if existing and (not want_bits or existing.get('bits') != want_bits):
        model = dequantize_model(model)
        cfg.pop('quantization', None); cfg.pop('quantization_config', None)
        existing = None
    if want_bits and not existing:
        model, cfg = quantize_model(model, cfg, int(trained.get('quantization', {}).get('group_size', 64)), want_bits)
    elif not want_bits:
        dtype = getattr(mx, precision)
        model.update(tree_unflatten([(n, a.astype(dtype) if mx.issubdtype(a.dtype, mx.floating) else a)
                                     for n, a in tree_flatten(model.parameters())]))
        cfg['torch_dtype'] = precision
    mx.eval(model.parameters())
    from .encoding import configure_tokenizer
    configure_tokenizer(tok, s)
    save(dst, s['model'], model, tok, cfg, donate_model=False)
    del model
    gc.collect(); mx.clear_cache()


def _torch_merge(s, selected, dst, precision, trained):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, AutoModelForSequenceClassification, AutoModelForTokenClassification
    from .compat import install_quanto_unpack, install_remote_code
    install_quanto_unpack(); install_remote_code()
    from bistro.prequant import detect_prequantized, load_prequantized, save_quantized_safetensors
    from bistro.arch_bridge import load_config_with_fallbacks
    from bistro.structured_adapters import is_structured_dir, load_structured, merge_structured
    base = s['model']
    path = Path(selected['path'])
    cls = AutoModelForSequenceClassification if s.get('method') == 'reward' else AutoModelForTokenClassification if s.get('method') == 'prm' else AutoModelForCausalLM
    dtype = getattr(torch, precision if not precision.startswith('q') else 'bfloat16')
    complete = (path / 'config.json').is_file() and any(path.glob('model*.safetensors')) and not (path / 'adapter_config.json').exists() and not is_structured_dir(str(path))
    if s.get('adapter') == 'full' or complete:
        model = cls.from_pretrained(str(path), trust_remote_code=True, dtype=dtype)
    else:
        pre = detect_prequantized(base, os.environ.get('HF_TOKEN'))
        if pre:
            model, _ = load_prequantized(base, os.environ.get('HF_TOKEN'))
        else:
            cfg, _ = load_config_with_fallbacks(base, os.environ.get('HF_TOKEN'))
            base_dtype = trained.get('dtype') or (trained['scheme'] if not trained['scheme'].startswith('q') else 'bfloat16')
            if base_dtype not in ('float16', 'bfloat16', 'float32'):
                base_dtype = 'bfloat16'
            is_bnb_trained = (str(trained.get('quantization') or '').startswith('bitsandbytes')
                              or 'bitsandbytes' in str(trained.get('basis') or '').lower())
            model = cls.from_pretrained(base, config=cfg, trust_remote_code=True, dtype=getattr(torch, base_dtype))
            if trained['scheme'] in ('q4', 'q8') and not is_bnb_trained:
                from optimum.quanto import quantize, freeze, qint4, qint8
                quantize(model, weights=qint4 if trained['scheme'] == 'q4' else qint8,
                         exclude=['*lm_head*', '*embed_tokens*', '*wte*'])
                freeze(model)
        if pre or (trained['scheme'] in ('q4', 'q8') and not (str(trained.get('quantization') or '').startswith('bitsandbytes')
                   or 'bitsandbytes' in str(trained.get('basis') or '').lower())):
            from optimum.quanto import QModuleMixin
            for name, module in list(model.named_modules()):
                if isinstance(module, QModuleMixin) and isinstance(module, torch.nn.Linear):
                    weight = module.weight.dequantize() if hasattr(module.weight, 'dequantize') else module.weight
                    linear = torch.nn.Linear(module.in_features, module.out_features, bias=module.bias is not None, dtype=dtype)
                    linear.weight = torch.nn.Parameter(weight.to(dtype))
                    if module.bias is not None: linear.bias = torch.nn.Parameter(module.bias.to(dtype))
                    parent, _, leaf = name.rpartition('.')
                    setattr(model.get_submodule(parent) if parent else model, leaf, linear)
        from peft import PeftModel
        if is_structured_dir(str(path)):
            load_structured(model, str(path))
            merge_structured(model)
        elif (path / 'adapter_config.json').is_file():
            model = PeftModel.from_pretrained(model, str(path)).merge_and_unload(safe_merge=True)
        else:
            raise ValueError('This adapter format needs its merge implementation before exporting a complete model.')
    model = model.to('cpu').to(dtype)
    model.config.use_cache = True
    if precision in ('q4', 'q8'):
        from optimum.quanto import quantize, freeze, qint4, qint8
        scheme = 'quanto_int' + precision[1:]
        quantize(model, weights=qint4 if precision == 'q4' else qint8, exclude=['lm_head'])
        freeze(model)
        model.config.save_pretrained(dst)
        save_quantized_safetensors(model, scheme, str(dst), str(s.get('model_id') or base))
    else:
        model.save_pretrained(dst, safe_serialization=True)
    tok_src = str(path) if (path / 'tokenizer_config.json').exists() else str(selected.get('tokenizer_path') or base)
    AutoTokenizer.from_pretrained(tok_src, trust_remote_code=True).save_pretrained(dst)
    for source in (Path(base), path, Path(tok_src)):
        if source.is_dir():
            for pattern in ('*processor*.json', '*.py'):
                for file in source.glob(pattern): shutil.copy2(file, dst / file.name)
    if getattr(model, 'generation_config', None): model.generation_config.save_pretrained(dst)
    del model
    gc.collect()
    if torch.backends.mps.is_available(): torch.mps.empty_cache()
    if torch.cuda.is_available(): torch.cuda.empty_cache()


def upload(s, adapter, merged, emit):
    if not s.get('push'): return
    from huggingface_hub import HfApi
    api = HfApi(token=os.environ.get('HF_TOKEN'))
    mode = s.get('upload_mode') or 'adapter'
    targets = []
    if mode in ('adapter', 'both'): targets.append(('adapter', adapter, s['hub_repo']))
    if mode in ('merged', 'both'):
        if not merged: raise ValueError('The merged model must finish before it can be uploaded.')
        targets.append(('merged', merged, s['merged_repo']))
    for role, folder, repo in targets:
        emit('phase', phase='uploading', text='Uploading ' + role + ' to ' + repo)
        api.create_repo(repo_id=repo, private=bool(s.get('hub_private', True)), exist_ok=True)
        api.upload_folder(repo_id=repo, folder_path=str(folder), ignore_patterns=['optimizer*', '*_optimizer.safetensors',
                          'scheduler*', 'rng_state*', '._*', 'checkpoint-*/*'])
        emit('uploaded', role=role, repo=repo)


def finish(s, job, artifact, emit):
    """Return normally with a durable pending state when disk consent is required; never silently bypass it."""
    if not s.get('merge_when_done', True):
        upload(s, artifact, None, emit)
        return
    selected = best_checkpoint(read_events(job), artifact, s.get('eval') not in (None, '', 'none'))
    final_root = Path(artifact) if Path(artifact).is_dir() else Path(artifact).parent
    if (final_root / 'tokenizer_config.json').exists(): selected['tokenizer_path'] = str(final_root)
    statefiles.write(Path(job) / 'best-checkpoint.json', selected)
    emit('selected_checkpoint', **{k: selected[k] for k in ('step', 'path', 'loss', 'basis')})
    report = disk_check(s, job)
    statefiles.write(Path(job) / 'merge-space.json', report)
    if report['confirmation_required']:
        statefiles.write(Path(job) / 'merge-result.json', {'state': 'needs_confirmation', 'space': report})
        emit('merge_pending', text='A drive has less than 20 GB free. Confirm in the run panel to merge.', space=report)
        return
    trained = trained_precision(s, job)
    precision = s.get('merged_precision') or 'trained'
    if precision == 'trained': precision = trained['scheme']
    if precision == 'unquantized': precision = trained['scheme'] if not trained['scheme'].startswith('q') else 'bfloat16'
    if precision not in ('q4', 'q8', 'bfloat16', 'float16', 'float32'):
        raise ValueError('The trained format is ' + precision + '; choose an explicit supported merged precision.')
    dst = merged_path(s)
    temp = dst.with_name(dst.name + '.building')
    from ..library import _remove_tree
    if dst.exists():
        receipt = statefiles.read(dst / 'bistro_merged.json')
        if receipt.get('job') != Path(job).name: raise ValueError('The merged output already exists; use a new run name.')
        if receipt.get('precision') != precision:
            raise ValueError('This run already has a ' + str(receipt.get('precision')) + ' export. Keep that precision when retrying its upload.')
    else:
        if temp.exists(): _remove_tree(temp)  # this run's interrupted export only
        temp.mkdir(parents=True)
        emit('phase', phase='merging', text=f'Merging checkpoint {selected["step"]} · {precision}')
        try:
            (_mlx_merge if s['framework'] == 'mlx' else _torch_merge)(s, selected, temp, precision, trained)
            # Carry the exact training template and completion policy into the merged checkpoint.
            root = Path(artifact) if Path(artifact).is_dir() else Path(artifact).parent
            for name in ('chat_template.jinja', 'bistro_train_meta.json'):
                if (root / name).exists(): shutil.copy2(root / name, temp / name)
            meta = {'job': Path(job).name, 'base': s.get('model_id') or s['model'], 'checkpoint': selected,
                    'precision': precision, 'trained_precision': trained, 'framework': s['framework']}
            statefiles.write(temp / 'bistro_merged.json', meta)
            from ..workspace import finite_weights
            if not finite_weights(temp): raise ValueError('The merged weights are missing or non-finite.')
            paths.clean_appledouble(temp)
            temp.rename(dst)
        except BaseException:
            if temp.exists(): _remove_tree(temp)
            raise
    rec = recommendation(dst, precision)
    result = {'state': 'ready', 'path': str(dst), 'precision': precision, 'checkpoint': selected,
              'recommendation': rec, 'name': str(s.get('model_id') or s['model']).rstrip('/').split('/')[-1] + ' + ' + s['name']}
    statefiles.write(Path(job) / 'merge-result.json', result)
    emit('artifact', role='merged', path=str(dst), framework=s['framework'], precision=precision, recommendation=rec)
    adapter = Path(selected['path'])
    if adapter.is_file():
        export = Path(job) / 'selected-adapter'
        export.mkdir(exist_ok=True)
        shutil.copy2(adapter, export / 'adapters.safetensors')
        for file in adapter.parent.iterdir():
            if file.suffix in ('.json', '.jinja', '.model', '.txt') and not file.name.startswith('._'):
                shutil.copy2(file, export / file.name)
        adapter = export
    upload(s, str(adapter), str(dst), emit)
