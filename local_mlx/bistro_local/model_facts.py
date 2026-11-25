"""Module dimensions from checkpoint headers, without importing a model framework.

`pattern` describes a block (names relative to that block). `modules` retains every
actual path, including irregular blocks, so parameter budgets never multiply an
imagined homogeneous tower. Byte counts are tensor payload bytes, in GiB at the API.
"""
from __future__ import annotations

import copy
import math
import re
import threading
import time
from pathlib import Path

from . import registration as R

_CACHE = {}
_LOCK = threading.RLock()
_BLOCK = re.compile(r"^(.*?(?:layers|blocks|h|block)\.)(\d+)\.(.+)$")
_DTYPE = {'F64': 8, 'F32': 4, 'F16': 2, 'BF16': 2, 'U32': 4, 'I32': 4, 'I8': 1, 'U8': 1}


def quant_facts(config, headers, *, saved=None, gguf=None):
    """Identify stored formats through declared quantizers and packed-weight tensors."""
    quant = R._quant(config, saved or {}, headers, gguf or {})
    if quant and quant["scheme"] == "packed/unknown":
        packed = any(name.endswith((".qweight", ".qcodes", ".weight_int8")) or
                     (name.endswith(".weight") and value.get("dtype", "").startswith(("I", "U", "F8")))
                     for name, value in headers.items())
        if not packed:
            return None
    return quant


def layer_of(name):
    m = _BLOCK.match(name)
    return (int(m[2]), m[3]) if m else (None, name)


def kind_of(name, shape):
    if 'norm' in name.lower() or len(shape) == 1:
        return 'norm' if 'norm' in name.lower() else 'other'
    if 'conv' in name.lower():
        return 'conv'
    return {'attention': 'attn', 'mlp': 'mlp', 'experts': 'mlp'}.get(R._group(name), 'other')


def components(model, *, refresh=False, revision=None):
    model = str(model).strip()
    if not model:
        raise ValueError('Choose a model before inspecting its modules.')
    from . import openrouter_free
    parsed = openrouter_free.parse_remote(model)
    if parsed is not None:
        provider, model_id = parsed
        meta = openrouter_free.lookup_model(model_id) if provider == 'openrouter' else None
        ctx = meta.get('context_length') if meta else None
        cfg = {'max_position_embeddings': ctx} if ctx else {}
        return {
            'layers': 0, 'hidden': None, 'layer_indices': [], 'pattern': [], 'extras': [], 'modules': [],
            'totals': {'params': None, 'bytes': None}, 'quant': None, 'raw_config': cfg, 'files': [],
            'gguf': {}, 'saved_precision': None, 'config': cfg, 'revision': 'remote',
            'basis': f'{provider} API', 'warnings': [],
        }
    p = Path(model).expanduser()
    # A short stat TTL keeps dragged controls fast, without traversing weights on
    # every call. Local file replacement is noticed within one second.
    key = (model, revision)
    with _LOCK:
        old = _CACHE.get(key)
        if old and not refresh and time.monotonic() - old[0] < (1 if p.exists() else R.TTL):
            return copy.deepcopy(old[1])
    cfg, saved, files, tensors, rev, warnings, gg = R._read(model, revision=revision)
    saved_precision = R._json(p / "bistro_complete.json").get("scheme") if p.is_dir() else None
    text = cfg.get('text_config') or cfg
    quant = quant_facts(cfg, tensors, saved=saved, gguf=gg)
    qcfg = cfg.get('quantization') or cfg.get('quantization_config') or {}
    modules, total_bytes, params = {}, 0, 0
    # Scales/zero points are storage, not independent learned parameters.
    for name, tensor in tensors.items():
        shape = list(tensor.get('shape') or [])
        offsets = tensor.get('data_offsets')
        size = offsets[1] - offsets[0] if offsets else math.prod(shape) * _DTYPE.get(tensor.get('dtype'), 1)
        total_bytes += size
        suffix = name.rsplit('.', 1)[-1]
        module = name.rsplit('.', 1)[0]
        quanto_weight = '.weight._' in name
        if quanto_weight:
            module, tail = name.split('.weight.', 1)
            suffix = 'packed_weight' if tail.endswith('_data') else 'quant_aux'
        row = modules.setdefault(module, {'name': module, 'kind': kind_of(module, shape), 'in': None, 'out': None,
                                         'params': 0, 'bytes': 0, 'dtypes': []})
        row['bytes'] += size
        if tensor['dtype'] not in row['dtypes']:
            row['dtypes'].append(tensor['dtype'])
        count = math.prod(shape)
        q = qcfg.get(module, qcfg) if isinstance(qcfg, dict) else {}
        bits = q.get('bits') if isinstance(q, dict) else None
        if suffix in ('scales', 'biases', 'zeros', 'qzeros', 'weight_scale', 'weight_zero_point', 'weight_scales',
                      'quant_aux', 'input_scale', 'output_scale', 'scales_zeros', 'scale', 'embed_scale'):
            count = 0
        elif suffix == 'packed_weight':
            bits = quant.get('bits') if quant else None
            if bits:
                count = size * 8 // int(bits)
            # Quanto may save a kernel-specific packing. Logical count is
            # known, but a matrix dimension must not be guessed from that layout.
            row['kind'] = kind_of(module, shape)
            row['weight_dtype'] = tensor['dtype']
            row['dimensions_basis'] = 'packed layout; logical dimensions unavailable'
        elif suffix in ('weight', 'qweight', 'weight_int8', 'codes'):
            row['kind'] = kind_of(module, shape)
            if len(shape) >= 2:
                logical = list(shape)
                if tensor['dtype'] in ('I32', 'U32') and bits:
                    if suffix == 'qweight' and quant and quant['scheme'] == 'gptq':
                        logical = [shape[-1], shape[-2] * 32 // int(bits)]
                    elif suffix == 'qweight' and quant and quant['scheme'] == 'awq':
                        logical = [shape[-1] * 32 // int(bits), shape[-2]]
                    else:
                        logical[-1] = logical[-1] * 32 // int(bits)
                    count = math.prod(logical)
                row['in'], row['out'] = logical[-1], logical[-2]
                if row['kind'] == 'conv' and len(logical) > 2:
                    row.update({'in': math.prod(logical[1:]), 'out': logical[0], 'kernel': logical[2:]})
                elif len(logical) > 2:
                    row['replicas'] = math.prod(logical[:-2])
            row['weight_dtype'] = tensor['dtype']
        row['params'] += count
        params += count
    for module, definition in (saved.get('modules') or {}).items():
        if module not in modules:
            continue
        row = modules[module]
        inside = definition.get('in_features') or definition.get('dim')
        outside = definition.get('out_features') or definition.get('num')
        if inside and outside:
            # The portable module map carries the original dimensions even
            # when the tensor's storage is opaque kernel packing.
            params -= row['params']
            bias = tensors.get(module + '.bias', {})
            row.update({'in': inside, 'out': outside, 'params': inside * outside + math.prod(bias.get('shape') or [0]),
                        'dimensions_basis': 'portable module map'})
            params += row['params']
    actual = []
    pattern = {}
    extras = []
    layers = set()
    for row in modules.values():
        layer, relative = layer_of(row['name'])
        row.update(layer=layer, relative=relative)
        actual.append(row)
        if layer is None:
            extras.append(dict(row))
        else:
            layers.add(layer)
            signature = (relative, row['in'], row['out'], row['params'])
            if signature not in pattern:
                pattern[signature] = dict(row, name=relative, layers=[])
            pattern[signature]['layers'].append(layer)
    hidden = next((text[k] for k in ('hidden_size', 'n_embd', 'd_model', 'dim') if text.get(k)), None)
    if hidden is None:
        hidden = next((r['out'] for r in actual if r['name'].endswith('q_proj')), None)
    result = {'layers': len(layers), 'hidden': hidden, 'layer_indices': sorted(layers),
              'pattern': list(pattern.values()), 'extras': extras, 'modules': actual,
              'totals': {'params': params or None, 'bytes': total_bytes or None},
              'quant': quant, 'raw_config': cfg, 'files': files, 'gguf': gg, 'saved_precision': saved_precision,
              'config': text, 'revision': rev, 'basis': 'weight headers' if tensors else 'unavailable',
              'warnings': warnings}
    if not tensors:
        result['warnings'].append('No tensor headers: module dimensions and training memory remain unknown.')
    with _LOCK:
        if len(_CACHE) >= 32:
            _CACHE.pop(next(iter(_CACHE)))
        _CACHE[key] = (time.monotonic(), result)
    return copy.deepcopy(result)


def selected_layers(value, count):
    """Presets, an explicit index list, or {start,end} (end exclusive)."""
    if value in (None, '', 'all'):
        return list(range(count))
    if value == 'top-half':
        return list(range(count // 2, count))
    if value == 'top-quarter':
        return list(range(count * 3 // 4, count))
    if isinstance(value, dict):
        start, end = int(value.get('start', 0)), int(value.get('end', count))
        if not 0 <= start < end <= count:
            raise ValueError(f'Choose a layer range within 0–{count}, with end excluded.')
        return list(range(start, end))
    if isinstance(value, list) and value and all(isinstance(i, int) and not isinstance(i, bool) and 0 <= i < count for i in value):
        return sorted(set(value))
    raise ValueError('Layers must be a preset, a list of indices, or a start/end range.')


def target_names(value):
    if isinstance(value, list):
        if not value or any(not isinstance(x, str) or not x.strip() for x in value):
            raise ValueError('Choose at least one target module.')
        return list(dict.fromkeys(x.strip() for x in value))
    value = str(value or 'all-linear').split('(')[0].strip()
    return [] if value in ('', 'auto', 'all-linear') else [x.strip() for x in value.split(',') if x.strip()]
