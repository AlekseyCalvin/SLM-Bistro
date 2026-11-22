"""Use the ordinary inference callback when restoring a training subject. No model imports in the host."""
from __future__ import annotations

import time
import threading
import platform
from .. import paths, statefiles

_CONTEXT = threading.local()


def install():
    """Block a second inference model while the common child owns the accelerator."""
    from .. import ui_host
    client = ui_host.CLIENT
    if getattr(client.start, '_training_gate', False): return
    original = client.start
    def start():
        reservation = statefiles.read(paths.SETTINGS_DIR / 'training-reservation.json')
        if reservation and not getattr(_CONTEXT, 'restoring', False):
            status = statefiles.read(Path(reservation['job']) / 'status.json')
            if status and not status.get('host_finished'):
                raise ValueError('Training or evaluation owns the shared model. Wait for it to finish, or stop the run.')
        return original()
    from pathlib import Path
    start._training_gate = True
    client.start = start


def release():
    from .. import ui_host, workspace
    client = ui_host.CLIENT
    live = workspace.runtime_state()
    current = workspace.active()
    if live.get('status') != 'loaded': return None
    metrics = statefiles.read(paths.SETTINGS_DIR / 'execution-metrics.json')
    if client.busy or metrics.get('services'):
        raise ValueError('Finish inference or stop the serving session before training this shared model.')
    if not client.process or client.process.poll() is not None:
        raise ValueError('This model is owned by another app process. Unload it there before training.')
    saved = {'selection': current, 'runtime': live}
    client.close()
    statefiles.write(paths.SETTINGS_DIR / 'inference-runtime.json', {})
    statefiles.write(paths.SETTINGS_DIR / 'execution-metrics.json', {})
    return saved


def load(repo, framework, session='r6-finish', options=None, restoring=False):
    from .. import ui_host, workspace
    if ui_host.CLIENT.busy: raise ValueError('The shared runtime is busy. Try Chat with it when it finishes.')
    options = options or {}
    # Values match the published runtime choices, not user-facing aliases.
    mode = options.get('load_mode') or ('MLX only' if framework == 'mlx' else
                                       'torch · MPS' if platform.system() == 'Darwin' else 'torch · CPU')
    payload = ui_host.snapshot()
    fn = next(f for f in payload['functions'] if f['name'] == 'on_load_model')
    comps = {c['id']: c for c in payload['config']['components']}
    values = [comps[c]['props'].get('value') for c in fn['inputs']]
    overrides = {'m_choice': '', 'c_repo': repo, 'qt': 'none', 'l_mode': mode, 'dt': 'auto',
                 'tok': '', 'prune': False}
    for key, value in [('dt', 'dtype_choice'), ('qt', 'quant_choice'), ('a_impl', 'attn_impl'),
                       ('r_mode', 'rope_mode'), ('r_fac', 'rope_factor')]:
        if value in options: overrides[key] = options[value]
    for i, name in enumerate(fn['names']):
        if name in overrides: values[i] = overrides[name]
    workspace.select(repo)
    from .process import _gpu_lease
    with _gpu_lease():
        _CONTEXT.restoring = restoring
        try:
            list(ui_host.CLIENT.stream(session, fn['id'], values, [fn['name'], len(values), len(fn['outputs'])]))
        finally:
            _CONTEXT.restoring = False
    live = workspace.runtime_state()
    if live.get('status') != 'loaded' or repo not in [live.get('repo'), live.get('path'), *live.get('protected_paths', [])]:
        raise RuntimeError('The merged model did not load. Check the model loading log.')
    return live


def restore(saved):
    if not saved: return
    from .. import workspace
    selection = saved['selection']
    # A deliberate selection change while training owns the model wins.
    if workspace.active().get('id') != selection.get('id'): return
    live = saved['runtime']
    fw = 'mlx' if str(live.get('runtime', '')).lower().startswith('mlx') else 'torch'
    options = dict(selection.get('runtime_options') or {})
    label = str(live.get('runtime', '')).lower()
    options.setdefault('load_mode', 'MLX only' if fw == 'mlx' else 'torch · CUDA' if 'cuda' in label else
                       'torch · MPS' if 'mps' in label else 'torch · CPU')
    return load(selection['id'], fw, options=options, restoring=True)
