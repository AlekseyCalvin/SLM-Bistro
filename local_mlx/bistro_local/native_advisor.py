"""Evaluate the app's exported advisor rules without model frameworks or Gradio.

This process lives only while the user is adjusting controls. It receives no
model code and never executes text typed into controls. Rule source is exported
from Bistro's own Advisor instances when the native interface is built.
"""
from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
import sys
import types


def _load_advisor():
    # The advisor's rule engine uses only the standard library. Its ordinary
    # imports include the UI and Torch configuration, which are unnecessary here.
    for name in ('bistro', 'bistro.ui'):
        package = types.ModuleType(name)
        package.__path__ = []
        sys.modules[name] = package
    config = types.ModuleType('bistro.config')
    config.DEVICE = 'cpu'
    config.BF16_DECODE_SLOWER = False
    sys.modules['bistro.config'] = config
    gr = types.ModuleType('gradio')
    gr.__path__ = []
    gr.update = lambda **values: dict(values, __type__='update')
    gr.skip = lambda: {'__type__': 'update'}
    sys.modules['gradio'] = gr
    layouts = types.ModuleType('gradio.layouts');layouts.__path__ = []
    form = types.ModuleType('gradio.layouts.form');form.Form = type('Form', (), {})
    sys.modules['gradio.layouts'] = layouts;sys.modules['gradio.layouts.form'] = form
    # Course dispatch itself is independent of the event-wiring helper.
    course_bar = types.ModuleType('bistro_local.ui.course_bar')
    course_bar.Bank = type('Bank', (), {})
    course_bar._tab_of = lambda *a: None
    course_bar._hook = lambda *a: None
    sys.modules[course_bar.__name__] = course_bar
    source = next((p / 'bistro' / 'ui' / 'advisor.py' for p in Path(__file__).resolve().parents
                   if (p / 'bistro' / 'ui' / 'advisor.py').is_file()), None)
    if source is None:
        raise RuntimeError('Bistro advisor source is unavailable')
    spec = importlib.util.spec_from_file_location('bistro.ui.advisor', source)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    # A tools rule imports the facade only to ask whether a model is loaded.
    dual = types.ModuleType('bistro_local.dual')
    dual.DUAL = types.SimpleNamespace(current=None)
    sys.modules[dual.__name__] = dual
    return module


class Evaluator:
    def __init__(self, payload):
        import hashlib
        import math
        import re
        from . import account, inference_metadata, paths, statefiles, workspace

        self.module = ad = _load_advisor()
        self.functions = {f['id']: f for f in payload['functions']}
        self.components = {c['id']: c for c in payload['components']}
        self.field_banks = payload.get('course_field_banks', {})
        self.groups = {}
        for name, spec in payload['native_advisors'].items():
            values = dict(spec['values'])
            families = {k: types.SimpleNamespace(**v) for k, v in values.pop('families', {}).items()}
            cpu_quant_name = values.pop('cpu_quant_name', 'dynamic_int4')
            for k in ('DEVICE', 'BF16_DECODE_SLOWER'):
                if k in values:
                    setattr(ad, k, values[k])
            namespace = dict(vars(ad), __package__='bistro_local.ui', A=ad, AD=ad, T=ad.Tip,
                             MF=types.SimpleNamespace(FAMILIES=families),
                             MLX=types.SimpleNamespace(current=None),
                             cpu_quant=types.SimpleNamespace(NAME=cpu_quant_name),
                             S=types.SimpleNamespace(_key=lambda: account.secret_get('server_api_key') or ''),
                             W=workspace, M=inference_metadata, paths=paths, statefiles=statefiles,
                             hashlib=hashlib, math=math, re=re, **values)
            for helper in spec['helpers'].values():
                exec(compile(helper, '<Bistro advisor helper>', 'exec'), namespace)
            advisor = ad.Advisor(name)
            advisor.watch(**{k: types.SimpleNamespace(label=spec['labels'][k]) for k in spec['keys']})
            for rule in spec['rules']:
                exec(compile(rule['source'], '<Bistro advisor rule>', 'exec'), namespace)
                advisor.rules.append((tuple(rule['triggers']), rule['sticky'], namespace[rule['name']]))
            self.groups[name] = advisor

    def evaluate(self, action, arguments):
        function = self.functions[action]
        meta = function['native_advisor']
        advisor = self.groups[meta['group']]
        mode, _, quiet = str(arguments[0] or 'advise').partition('~')
        if meta['gated'] or (quiet and meta['changed'] == '__mode__'):
            return [{'__type__': 'update'} for _ in range(len(advisor.comps) + 1)]
        if mode == 'off':
            return [''] + [{'__type__': 'update'} for _ in advisor.comps]
        tips, updates = advisor.evaluate(mode, dict(zip(advisor.comps, arguments[1:])), meta['changed'])
        return [advisor.render(tips)] + [({'__type__': 'update', 'value': updates[k]} if k in updates else
                                         {'__type__': 'update'}) for k in advisor.comps]

    def local(self, action, arguments, session, snapshot):
        from . import progress, projects
        from .ui_host import local_function

        meta = dict(self.functions[action])
        if 'course' in meta:
            course = dict(meta['course'])
            ref = course.pop('fields_ref', None)
            if ref is not None:
                course['fields'] = self.field_banks[ref]
            meta['course'] = course
        projects.native_restore(snapshot)
        projects.set_context(session, projects.context_info(session=session))
        # Gradio's File preprocessing returns local path strings. Other local
        # handlers consume the scalar / structured values sent by native controls.
        for i, component_id in enumerate(meta['inputs']):
            comp = self.components[component_id]
            if comp['type'] == 'file':
                def path(value):
                    return value.get('path') if isinstance(value, dict) else value
                arguments[i] = [path(v) for v in arguments[i]] if isinstance(arguments[i], list) else path(arguments[i])
        fn = local_function(meta)
        if fn is None:
            raise ValueError('No lightweight handler for '+str(meta.get('local')))
        result = fn(*arguments)
        progress.flush()
        count = len(meta['outputs'])
        if count == 0:
            data = []
        elif count == 1:
            data = [result]
        else:
            data = list(result)
            if len(data) != count:
                raise ValueError(f'Expected {count} output values, received {len(data)}')
        return data, projects.native_snapshot()


def main():
    # -S avoids startup hooks and model packages; optional Hub/psutil imports
    # come from the selected runtime only when a local action needs them.
    site = Path(sys.executable).parent.parent / 'lib' / f'python{sys.version_info.major}.{sys.version_info.minor}' / 'site-packages'
    if site.is_dir():
        sys.path.append(str(site))
    with open(os.environ['BISTRO_NATIVE_SCHEMA'], encoding='utf-8') as file:
        evaluator = Evaluator(json.load(file))
    for line in sys.stdin:
        request = {}
        try:
            request = json.loads(line)
            meta = evaluator.functions[request['action']]
            if meta.get('native_advisor'):
                data=evaluator.evaluate(request['action'],request['values'])
                result={'id':request['id'],'data':data}
            else:
                data,course=evaluator.local(request['action'],request['values'],request.get('session','native'),request.get('course_state',{}))
                result={'id':request['id'],'data':data,'course_state':course}
        except Exception as exc:
            result = {'id': request.get('id'), 'error': f'{type(exc).__name__}: {exc}'}
        print(json.dumps(result, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
