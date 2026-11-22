"""Export the actual advisor rules for a small, framework-free native helper.

The rule bodies are copied from the functions already registered by the app at
snapshot time. Their inputs and trigger keys come from the same Advisor instance.
Only application-authored Python is exported; model code and user input are never
compiled here.
"""
from __future__ import annotations

import ast
import inspect
import json
import textwrap


def _source(fn):
    tree = ast.parse(textwrap.dedent(inspect.getsource(fn)))
    definition = next(n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)))
    definition.decorator_list = []
    return ast.unparse(definition)


def capture(fn, groups):
    if fn is None:
        return None
    fn = inspect.unwrap(fn)
    if getattr(fn, '__module__', '') != 'bistro.ui.advisor':
        return None
    closure = inspect.getclosurevars(fn).nonlocals
    advisor = closure.get('self')
    if advisor is None or not all(hasattr(advisor, k) for k in ('name', 'comps', 'rules')):
        return None
    name = advisor.name
    if name not in groups:
        spec = {'keys': list(advisor.comps),
                'labels': {k: getattr(c, 'label', None) or k for k, c in advisor.comps.items()},
                'rules': [], 'helpers': {}, 'values': {}}
        for triggers, sticky, rule in advisor.rules:
            spec['rules'].append({'triggers': list(triggers), 'sticky': sticky,
                                  'name': rule.__name__, 'source': _source(rule)})
            env = inspect.getclosurevars(rule)
            for key, value in env.nonlocals.items():
                if key == 'T':
                    continue  # alias for Tip
                if inspect.isfunction(value):
                    spec['helpers'][key] = _source(value)
                    for inner, item in inspect.getclosurevars(value).nonlocals.items():
                        try:
                            json.dumps(item)
                        except (TypeError, ValueError):
                            raise ValueError(f'Unexportable advisor helper capture {name}.{key}.{inner}')
                        spec['values'][inner] = item
                elif key == 'MF':
                    spec['values']['families'] = {k: {'label': v.label, 'topology': v.topology,
                                                     'suffix': v.suffix} for k, v in value.FAMILIES.items()}
                elif key == 'A':
                    continue  # alias for advisor module
                else:
                    try:
                        json.dumps(value)
                    except (TypeError, ValueError):
                        raise ValueError(f'Unexportable advisor capture {name}.{rule.__name__}.{key}')
                    spec['values'][key] = value
            for key in ('DEVICE', 'BF16_DECODE_SLOWER', 'TORCH_CPU', 'TORCH_MPS'):
                if key in env.globals:
                    spec['values'][key] = env.globals[key]
            cpu = env.globals.get('cpu_quant')
            if cpu is not None:
                spec['values']['cpu_quant_name'] = cpu.NAME
        groups[name] = spec
    return {'group': name, 'changed': closure.get('changed', ''), 'gated': closure.get('gate') is not None}
