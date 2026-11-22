"""MLX optimizer discovery without importing Metal in the interface process.

The installed Python definitions are the catalog, including optional mlx-optimizers.
Construction happens only in the training child and rejects unknown parameters.
"""
from __future__ import annotations

import ast
import importlib
import importlib.util
import inspect
import json
import re
from functools import lru_cache
from pathlib import Path


@lru_cache(maxsize=1)
def catalog() -> list[dict]:
    rows = {}
    for module, relative in (("mlx.optimizers", "optimizers/optimizers.py"), ("mlx_optimizers", "")):
        root = importlib.util.find_spec(module.split(".")[0])
        if root is None or not root.submodule_search_locations:
            continue
        folder = Path(next(iter(root.submodule_search_locations)))
        files = [folder / relative] if relative else list(folder.rglob("*.py"))
        for file in files:
            if not file.is_file():
                continue
            tree = ast.parse(file.read_text())
            for cls in (n for n in tree.body if isinstance(n, ast.ClassDef)):
                if cls.name.startswith("_") or cls.name in ("Optimizer", "MultiOptimizer"):
                    continue
                init = next((n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "__init__"), None)
                if init is None or not any(a.arg == "learning_rate" for a in init.args.args):
                    continue
                args = init.args.args[1:]
                defaults = [None] * (len(args) - len(init.args.defaults)) + list(init.args.defaults)
                params = []
                for arg, default in zip(args, defaults):
                    if arg.arg == "learning_rate":
                        continue
                    try:
                        value = ast.literal_eval(default) if default is not None else None
                    except (ValueError, TypeError):
                        continue
                    params.append({"key": arg.arg, "default": value})
                # Optional packages export their public classes from their root.
                doc = ast.get_docstring(cls) or ''
                rows.setdefault(cls.name.lower(), {"id": cls.name.lower(), "label": cls.name,
                    "module": module, "class": cls.name, "params": params,
                    "summary": doc.split("\n")[0], "doc": doc})
    return sorted(rows.values(), key=lambda r: r["id"])


def build(name: str, learning_rate, params: dict | None = None):
    row = next((r for r in catalog() if r["id"] == name.lower()), None)
    if row is None:
        raise ValueError(f"MLX optimizer {name!r} is not installed. Choose one of: " + ", ".join(r["id"] for r in catalog()))
    cls = getattr(importlib.import_module(row["module"]), row["class"])
    kw = dict(params or {})
    unknown = set(kw) - (set(inspect.signature(cls).parameters) - {"self", "learning_rate"})
    if unknown:
        raise ValueError(f"{row['label']} has no setting {', '.join(sorted(unknown))}.")
    return cls(learning_rate=learning_rate, **kw)


def _param_doc(doc, key):
    lines = doc.splitlines()
    for i, line in enumerate(lines):
        if re.match(r'\s*(?::param\s+)?' + re.escape(key) + r'\s*(?:\(|:)', line):
            text = [line.strip().split(':', 1)[-1].strip()]
            for more in lines[i + 1:]:
                if not more.strip() or re.match(r'\s*\w+\s*(?:\(|:)', more):
                    break
                text.append(more.strip())
            return ' '.join(text)
    return 'Constructor setting; validated by the optimizer before the first update.'


def _summary(doc, limit=320):
    """The docstring's first paragraph as whole sentences: a docstring's first line wraps mid-sentence."""
    para = ' '.join(doc.strip().split('\n\n')[0].split())
    if len(para) <= limit:
        return para
    cut = max((m.end() for m in re.finditer(r'[.!?](?=\s)', para[:limit + 1])), default=0)
    return para[:cut] if cut else para[:limit].rsplit(' ', 1)[0] + ' …'


def _parameter(key, default, doc='', required=False, annotation=''):
    typ = ('bool' if isinstance(default, bool) else 'int' if isinstance(default, int) else
           'float' if isinstance(default, float) else 'tuple' if isinstance(default, (tuple, list)) else
           'string' if isinstance(default, str) else 'optional')
    lower = key.lower()
    if typ == 'int' and ('float' in str(annotation) or lower in ('momentum', 'dampening', 'weight_decay', 'beta', 'eps', 'alpha', 'lr')):
        typ = 'float'
    if default is None and 'bool' in str(annotation):
        typ = 'optional_bool'
    # Constructor signatures do not encode ranges. Do not invent slider bounds
    # from a parameter's name (alpha and momentum mean different things across
    # optimizers); null leaves exact numeric entry and library validation.
    mn = mx = None
    step = 1 if typ == 'int' else 1e-8 if 'eps' in lower else .01 if typ == 'float' else None
    return {'key': key, 'label': key.replace('_', ' ').capitalize(), 'type': typ, 'default': default,
            'min': mn, 'max': mx, 'step': step, 'doc': _param_doc(doc, key), 'required': required}


def state_slots(name, params=None):
    """Full-sized persistent tensors per parameter. None means shape dependent.

    Counts exclude scalar step counters and allocator temporaries. Compressed
    optimizers retain two logical moments but use fewer than four bytes per slot.
    """
    name = name.lower().removeprefix('torch_')
    p = params or {}
    if name in ('sgd', 'signsgd'):
        return int(float(p.get('momentum', 0) or 0) != 0)
    if name in ('adam', 'adamw', 'adamw_torch', 'radam', 'nadam', 'adamax', 'qhadam', 'adamw_8bit_cpu', 'adamw_4bit_cpu', 'also', 'sophiag'):
        return 2 + int(bool(p.get('amsgrad')))
    if name in ('lion', 'tiger', 'rmsprop', 'adagrad', 'adadelta'):
        return {'lion': 1, 'tiger': 1, 'adagrad': 1, 'adadelta': 2}.get(name,
            1 + int(bool(p.get('centered'))) + int(float(p.get('momentum', 0) or 0) != 0))
    if name in ('adan', 'ademamix', 'simplifiedademamix'):
        return 3
    return None


def supports(name, fw):
    n = name.lower().removeprefix('torch_')
    # These algorithms need a closure, a second backward, a model-specific
    # protocol, or explicit train/eval switching absent from HF's update loop.
    unsafe = ('sam', 'bsam', 'gsam', 'esam', 'looksam', 'asam', 'wsam', 'pcsam', 'friendlysam',
              'lbfgs', 'lomo', 'adalomo', 'alig', 'schedulefree', 'psgd', 'nero', 'sparseadam', 'distributedmuon')
    safe = not any(n == x or n.startswith(x) for x in unsafe)
    wraps = ['Lookahead', 'OrthoGrad', 'TRAC'] if fw == 'torch' and safe else []
    if n in ('orthograd', 'lookahead', 'trac'):
        safe, wraps = False, []
    return {'clip': fw == 'torch' and safe, 'centralize': fw == 'torch' and safe,
            'wrappers': wraps, 'train': safe,
            'reason': '' if safe else 'This optimizer requires an update protocol the training loop does not supply.'}


@lru_cache(maxsize=2)
def metadata(fw='mlx'):
    if fw not in ('mlx', 'torch'):
        raise ValueError('Choose torch or mlx for the optimizer catalog.')
    if fw == 'torch':
        from .facts import worker
        return worker('optimizers', {})
    rows = []
    for original in catalog():
        r = dict(original)
        doc = r.pop('doc', '')
        r['params'] = [_parameter(p['key'], p['default'], doc) for p in r['params']]
        r.update(family='MLX', supports=supports(r['id'], fw), state_slots=state_slots(r['id']))
        r['state_note'] = 'Persistent full-sized slots; shape-dependent state is null. Step scalars excluded.'
        rows.append(r)
    return rows


def torch_metadata():
    """Called in a CPU subprocess; the idle host never imports torch."""
    import torch
    import pytorch_optimizer as po
    from bistro import optimizers as shared
    classes = {}
    for key in po.get_supported_optimizers():
        name = key if isinstance(key, str) else key.__name__.lower()
        try:
            classes[name.lower()] = po.load_optimizer(name.lower())
        except (ValueError, KeyError):
            continue
    for name in dir(torch.optim):
        cls = getattr(torch.optim, name)
        if isinstance(cls, type) and issubclass(cls, torch.optim.Optimizer) and cls is not torch.optim.Optimizer:
            classes['torch_' + name.lower()] = cls
    classes.update(adamw_8bit_cpu=shared.CPUBlockwiseQuantizedAdamW, adamw_4bit_cpu=shared.CPUBlockwiseQuantizedAdamW,
                   microadam=shared.CPUMicroAdam, sophiag=shared.CPUSophiaG, cosmos=shared.CPUCOSMOS, also=shared.CPUALSO)
    rows = []
    for name, cls in sorted(classes.items()):
        doc = inspect.getdoc(cls) or inspect.getdoc(cls.__init__) or ''
        params = []
        for key, p in inspect.signature(cls).parameters.items():
            if key in ('params', 'model', 'optimizer') or p.kind in (p.VAR_POSITIONAL, p.VAR_KEYWORD):
                continue
            default = None if p.default is inspect.Parameter.empty else p.default
            try:
                json.dumps(default, allow_nan=False)
            except (TypeError, ValueError):
                default = repr(default)
            params.append(_parameter(key, default, doc, p.default is inspect.Parameter.empty, p.annotation))
        support = supports(name, 'torch')
        supplied = {'lr', 'num_iterations', 'num_data', 'num_embeds', 'num_heads'}
        if any(p['required'] and p['key'] not in supplied for p in params):
            support.update(train=False, wrappers=[], clip=False, centralize=False,
                           reason='Supply the required constructor settings before starting this optimizer.')
        rows.append({'id': name, 'label': name if name.startswith('adamw_') else cls.__name__,
                     'family': 'PyTorch' if name.startswith('torch_') else 'Bistro' if cls.__module__ == shared.__name__ else 'pytorch-optimizer',
                     'summary': _summary(doc), 'params': params, 'supports': support,
                     'state_slots': state_slots(name), 'state_note': 'Full-sized persistent slots; null denotes shape-dependent or uncharacterised state.',
                     'module': cls.__module__, 'class': cls.__name__})
    return rows
