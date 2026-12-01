"""P7 compute/cache page APIs. Metadata and filesystem accounting never import a model framework."""
from __future__ import annotations

import importlib.metadata as metadata
import math
import os
from pathlib import Path
import platform
import queue
import shutil
import sys
import threading
import time
import uuid

from .. import paths, statefiles

LOCK = threading.RLock()
_LAST_APPLIED = None
from ..kernels import mac_kernels

DEFAULTS = dict(system_reserve_gb=2.0, mlx_memory_gb=0.0, mlx_wired='off', mlx_cache_mb=512,
                mps_watermark=0.9, torch_threads=0, train_device='cpu', torch_device='cpu', preflight='fit',
                kv_reuse=True, kv_persist=True, kv_hot_mb=256, kv_cold_gb=2.0,
                **mac_kernels.TOGGLE_DEFAULTS)


def version(name):
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return ''


def devices():
    # Query a previously exported capability receipt, never import torch into the idle host.
    receipt = statefiles.read(paths.SETTINGS_DIR / 'module-capabilities.json')
    return receipt.get('devices', ['cpu'])


def values():
    s = paths.settings()
    v = {k: s.get(k, d) for k, d in DEFAULTS.items()}
    if 'train_device' not in s:
        v['train_device'] = next(iter(devices()), 'cpu')
    return v


def runtime_rows():
    caps = statefiles.read(paths.SETTINGS_DIR / 'module-capabilities.json')
    return caps.get('runtimes', [dict(runtime=n, version=version(p) or 'not installed', device='Not probed', use=u)
        for n, p, u in [('MLX', 'mlx', 'Text generation, adapter training and conversion'),
                       ('PyTorch', 'torch', 'Text models, training and interpretability'),
                       ('mlx-vlm', 'mlx-vlm', 'Vision, audio and video in a separate process'),
                       ('llama.cpp', 'llama-cpp-python', 'GGUF inference')]])


def capture_capabilities():
    """Called only from the layout/execution process, where the frameworks already exist."""
    torch = sys.modules.get('torch')
    ds = []
    if torch is not None:
        if torch.cuda.is_available(): ds.append('cuda')
        if torch.backends.mps.is_available(): ds.append('mps')
    ds.append('cpu')
    mx = sys.modules.get('mlx.core')
    mlx_device = ('Apple GPU · Metal' if mx.metal.is_available() else 'CPU') if mx else 'Unavailable'
    td = ' · '.join({'mps': 'Apple GPU · MPS', 'cuda': 'CUDA', 'cpu': 'CPU'}[d] for d in ds)
    from .. import llama_local, native
    chosen = llama_local.choose()
    mm = native.installed()
    rows = [dict(runtime='MLX', device=mlx_device, version=' / '.join(filter(None, [version('mlx'), version('mlx-lm')])),
                 use='Text inference, MLX adapter training and conversion; unified memory on an Apple GPU'),
            dict(runtime='PyTorch', device=td, version=version('torch'), use='Text models, training, SAE, manifolds, NLA and steering; MPS uses its own kernels in unified memory'),
            dict(runtime='mlx-vlm', device=mlx_device, version=mm.get('mlx-vlm') or 'not installed', use='Vision, audio and video in a separate process'),
            dict(runtime='llama.cpp', device=('Apple GPU · Metal' if llama_local.METAL else 'CPU') if chosen else 'Unavailable',
                 version=f"b{chosen['build']}" if chosen else 'not installed', use='GGUF inference; automatic routing for GGUF files')]
    statefiles.write(paths.SETTINGS_DIR / 'module-capabilities.json', {'devices': ds, 'runtimes': rows})


def validate(patch):
    if not isinstance(patch, dict) or set(patch) - DEFAULTS.keys():
        raise ValueError('Unknown compute or cache setting')
    out = {}
    bounds = dict(system_reserve_gb=(0.5, 1024), mlx_memory_gb=(0, 1024), mlx_cache_mb=(0, 65536),
                  mps_watermark=(0.05, 1), torch_threads=(0, os.cpu_count() or 1), kv_hot_mb=(0, 65536), kv_cold_gb=(0, 1024))
    for key, val in patch.items():
        default = DEFAULTS[key]
        if isinstance(default, bool):
            if not isinstance(val, bool): raise ValueError(f'{key} needs an on/off value')
        elif key in bounds:
            if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val):
                raise ValueError(f'{key} needs a finite number')
            lo, hi = bounds[key]
            if not lo <= val <= hi: raise ValueError(f'{key} must be between {lo} and {hi}')
            if isinstance(default, int) and int(val) != val: raise ValueError(f'{key} needs a whole number')
            val = int(val) if isinstance(default, int) else float(val)
        elif val not in {'mlx_wired': ['off', 'model', 'recommended'], 'preflight': ['fit', 'as set'],
                         'train_device': devices(), 'torch_device': devices()}[key]:
            raise ValueError(f'Unsupported choice for {key}')
        out[key] = val
    return out


def worker_command(command):
    """Use an existing idle execution process only. Opening settings cannot start one."""
    from ..ui_host import CLIENT
    if CLIENT.process is None or CLIENT.process.poll() is not None: return None
    if CLIENT.busy: raise ValueError('Wait for the current operation to finish before changing runtime caches or settings')
    ident = 'modules-' + uuid.uuid4().hex
    messages = queue.Queue()
    CLIENT.requests[ident] = messages
    try:
        with CLIENT.write_lock:
            CLIENT.process.stdin.write(__import__('json').dumps({'id': ident, 'module_command': command}) + '\n')
            CLIENT.process.stdin.flush()
        result = messages.get(timeout=15)
        if result.get('event') == 'error': raise ValueError(result.get('message', 'Runtime operation failed'))
        return result.get('value')
    finally:
        CLIENT.requests.pop(ident, None)


def apply_runtime_settings():
    """Execution process only; run before the next operation as well as after an idle-page save."""
    global _LAST_APPLIED
    s = values()
    if s == _LAST_APPLIED: return
    torch = sys.modules.get('torch')
    if torch is not None:
        from bistro import config, trainer
        from .. import macmon
        threads = s['torch_threads'] or (macmon.N_P if platform.system() == 'Darwin' else config.CPU_THREADS)
        torch.set_num_threads(max(1, threads)); trainer.TRAIN_DEVICE = s['train_device']
        if torch.backends.mps.is_available(): torch.mps.set_per_process_memory_fraction(s['mps_watermark'])
    # This local wrapper leaves P1's independent training governor intact.
    from .. import headroom
    if not getattr(headroom.spare_reserve, '_p7', False):
        reserve0, floor0 = headroom.spare_reserve, headroom.floor_bytes
        def reserve(total): return min(total, max(reserve0(total), int(values()['system_reserve_gb'] * (1 << 30))))
        def floor(total): return min(total, max(floor0(total), int(values()['system_reserve_gb'] * (1 << 30))))
        reserve._p7 = floor._p7 = True
        headroom.spare_reserve, headroom.floor_bytes = reserve, floor
    headroom._CACHE['t'] = 0
    mac_kernels.apply_settings(s)
    engine = sys.modules.get('bistro_local.mlx_engine')
    if engine is not None:
        ms = engine.MS
        for k, v in dict(memory_limit_gb=s['mlx_memory_gb'], wired=s['mlx_wired'], cache_limit_mb=s['mlx_cache_mb'],
                         kv_tiers=s['kv_reuse'], hot_mb=s['kv_hot_mb'], cold_gb=s['kv_cold_gb']).items(): setattr(ms, k, v)
        from ..kv_tiers import KV
        KV.enabled, KV.write_through = s['kv_reuse'], s['kv_persist']
        KV.hot_cap, KV.cold_cap = s['kv_hot_mb'] << 20, int(s['kv_cold_gb'] * (1 << 30))
        def limits():
            # Zero restores the runtime default even after a nonzero page limit.
            if not ms.memory_limit_gb:
                engine.mx.set_memory_limit(int(engine.mx.device_info().get('max_recommended_working_set_size', 0)))
            engine.apply_memory_limits(engine.MLX.current.weight_bytes if engine.MLX.current else 0)
            KV._enforce('')
        engine.EXEC.submit(limits).result()
    _LAST_APPLIED = dict(s)


def runtime_command(command):
    engine = sys.modules.get('bistro_local.mlx_engine')
    if command == 'apply': apply_runtime_settings()
    elif command in ('kv_hot', 'kv_disk', 'mlx_pool') and engine is not None:
        from ..kv_tiers import KV
        if command == 'kv_hot': engine.EXEC.submit(KV.drop_hot).result()
        elif command == 'kv_disk': engine.EXEC.submit(KV.clear, None, True).result()
        else: engine.EXEC.submit(engine.mx.clear_cache).result()
    return runtime_stats()


def runtime_stats():
    engine = sys.modules.get('bistro_local.mlx_engine')
    kernels = mac_kernels.worker_runtime_status()
    if engine is None:
        return {'kv_hot_bytes': 0, 'mlx_pool_bytes': 0, 'worker': True, 'kernels': kernels}
    from ..kv_tiers import KV
    return dict(kv_hot_bytes=KV.hot_bytes(), mlx_pool_bytes=int(engine.mx.get_cache_memory()), worker=True, kernels=kernels)


def cache_paths():
    compile_root = Path(os.environ.get('TORCHINDUCTOR_CACHE_DIR', Path('/tmp') / ('torchinductor_' + __import__('getpass').getuser())))
    return dict(kv_disk=paths.tier_dir('kv'), staging=paths.ROOT / '.staging',
                compile=compile_root, datasets=Path(os.environ.get('HF_DATASETS_CACHE', paths.DATASETS)))


def allocated(path):
    total = 0; seen = set()
    if path.exists():
        for root, dirs, files in os.walk(path, followlinks=False):
            dirs[:] = [d for d in dirs if not (Path(root) / d).is_symlink()]
            for name in files:
                p = Path(root) / name
                try:
                    st = p.lstat(); key = (st.st_dev, st.st_ino)
                    if not p.is_symlink() and key not in seen: total += st.st_blocks * 512; seen.add(key)
                except OSError: pass
    return total


def snapshot():
    # Size scans happen on explicit opening/refresh, in the HTTP thread pool.
    try: stats = worker_command('stats')
    except ValueError: stats = {'worker': True, 'busy': True, 'kv_hot_bytes': None, 'mlx_pool_bytes': None}
    stats = stats or dict(kv_hot_bytes=0, mlx_pool_bytes=0, worker=False)
    labels = {'kv_disk': ('Prompt KV on disk', 'Least recently used entries evicted at the disk budget'),
              'staging': ('Download staging', 'In-progress transfers; managed by Library retention'),
              'compile': ('Compile cache', 'Regenerated when compiled code is next needed'),
              'datasets': ('Dataset processing cache', 'Arrow/preprocessing scratch; original library datasets are separate')}
    caches = [dict(key=k, label=labels[k][0], path=str(p), bytes=allocated(p), policy=labels[k][1]) for k, p in cache_paths().items()]
    vals = values()
    mac_kernels.apply_settings(vals)
    kernels = mac_kernels.inventory(vals, stats.get('kernels'))
    return dict(values=vals, devices=devices(), runtimes=runtime_rows(), caches=caches, runtime=stats, kernels=kernels)


def clear_cache(key):
    if key in ('kv_hot', 'mlx_pool'):
        worker_command(key)
        return {'cleared': key}
    if key not in cache_paths() or key == 'staging': raise ValueError('Remove interrupted downloads from their Library rows; active downloads are protected')
    from .. import library, workspace
    runtime = workspace.runtime_state()
    from ..ui_host import CLIENT
    from ..train import jobs
    if CLIENT.busy or runtime.get('status') in ('loaded', 'training') or any(j.get('state') in ('preparing', 'running', 'stopping') for j in jobs.listing()):
        raise ValueError('Unload the model and finish active runs before clearing disk caches')
    if key == 'kv_disk': worker_command(key)
    p = cache_paths()[key]
    # Refuse symlink escapes or a cache path that is also a retained model/data folder.
    if p.is_symlink() or p.resolve() in (paths.ROOT.resolve(), paths.SETTINGS_DIR.resolve(), Path.home().resolve(), Path('/')):
        raise ValueError('This cache path cannot be cleared safely')
    for item in library.inventory().get('items', []):
        ref = Path(item['path']).resolve()
        if ref == p.resolve() or p.resolve() in ref.parents: raise ValueError('This cache contains a listed library item; delete its exact Library row instead')
    before = allocated(p)
    if p.exists():
        for child in p.iterdir():
            if child.is_dir() and not child.is_symlink(): shutil.rmtree(child)
            else: child.unlink(missing_ok=True)
    return {'cleared': key, 'bytes_removed': before - allocated(p)}


def api_modules(q, body):
    if set(body) - {'set', 'clear'} or 'set' in body and 'clear' in body:
        raise ValueError('Choose one module action: read, set, or clear')
    if 'set' in body:
        patch = validate(body['set'])
        from ..ui_host import CLIENT
        if CLIENT.busy: raise ValueError('Finish the current operation before saving runtime settings')
        with LOCK: paths.save_settings(**patch)
        worker_command('apply')
    if 'clear' in body: return clear_cache(body['clear'])
    return snapshot()


def install_routes(server=None):
    """Extend the host from a P7-owned file; retain the existing page-cookie policy."""
    server = server or sys.modules.get('bistro_local.lean.server')
    if server is None or getattr(server, '_p7_routes', False): return
    server._p7_routes = True
    server.ROUTES['/api/modules'] = api_modules
    server.PAGE_ONLY['/api/modules'] = api_modules
    original = server.route
    async def route(req, writer):
        if req.path != '/api/modules': return await original(req, writer)
        if req.method != 'POST':
            return await server.send(writer, 400, server._json({'error': 'Use POST for module settings'}))
        if not server.trusted(req) or not server.page_ok(req):
            return await server.send(writer, 403, server._json({'error': 'This action requires the app page'}))
        if not server.STATE['ready']:
            return await server.send(writer, 503, server._json({'error': 'The layout is still loading'}))
        import asyncio
        import json
        try:
            body = json.loads(req.body or b'{}')
            if not isinstance(body, dict): raise ValueError('Expected module settings')
            result = await asyncio.get_running_loop().run_in_executor(server.POOL, api_modules, req.query, body)
            return await server.send(writer, 200, server._json(result))
        except Exception as exc:
            return await server.send(writer, 400 if isinstance(exc, (ValueError, TypeError, KeyError)) else 500,
                server._json({'error': str(exc), 'action': 'Review the selected settings and wait for active work to finish, then retry.'}))
    server.route = route
