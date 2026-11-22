"""Remote compute sessions, budgets and the page/operator boundary (stdlib only).

RunPod quotes include 30 GB scratch at $0.10/GB/month (730 hours). They are
estimates, not provider invoices. Delete releases that scratch. A separate local
watchdog survives the page/host closing; network or host outages can delay release.
Colab defaults to free mode. Paid-unit use requires the person to enter a unit
cap and their unit price; balance changes and consumption rate drive its guard.
Sources: https://docs.runpod.io/pods/pricing and
https://research.google.com/colaboratory/faq.html .
"""
from __future__ import annotations

import copy
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from pathlib import Path

from . import paths

class _SessionLock:
    """Reentrant thread + process lock: the detached deadline worker shares this file."""
    def __init__(self):
        self.thread = threading.RLock()
        self.local = threading.local()
    def __enter__(self):
        self.thread.acquire()
        try:
            if not getattr(self.local, 'depth', 0):
                FILE.parent.mkdir(parents=True, exist_ok=True)
                self.local.file = (FILE.parent / '.compute.lock').open('a+b')
                if os.name == 'nt':
                    import msvcrt
                    self.local.file.seek(0); self.local.file.write(b'0'); self.local.file.flush(); self.local.file.seek(0)
                    msvcrt.locking(self.local.file.fileno(), msvcrt.LK_LOCK, 1)
                else:
                    import fcntl
                    fcntl.flock(self.local.file.fileno(), fcntl.LOCK_EX)
            self.local.depth = getattr(self.local, 'depth', 0) + 1
            return self
        except BaseException:
            self.thread.release()
            raise
    def __exit__(self, *_):
        self.local.depth -= 1
        if self.local.depth == 0:
            if os.name == 'nt':
                import msvcrt
                self.local.file.seek(0); msvcrt.locking(self.local.file.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl
                fcntl.flock(self.local.file.fileno(), fcntl.LOCK_UN)
            self.local.file.close()
        self.thread.release()


LOCK = _SessionLock()
FILE = paths.SETTINGS_DIR / 'compute.json'
LIVE = {'starting', 'ready', 'busy', 'stopping', 'release_failed'}
DEFAULT_CAPS = {'max_usd': 2.0, 'max_minutes': 30, 'colab_max_units': 0.0, 'colab_usd_per_unit': 0.0}
STORAGE_HR = 30 * .10 / 730
PROVIDERS: dict[str, dict] = {}
OFFERS: list[dict] = []
_MONITOR = None


def _load():
    try:
        d = json.loads(FILE.read_text())
        if not isinstance(d, dict): raise ValueError()
    except FileNotFoundError:
        d = {}
    except (OSError, ValueError) as exc:
        raise RuntimeError('The compute ledger is unreadable. Restore compute.json before allocating another machine.') from exc
    if not isinstance(d.get('sessions', []), list) or not isinstance(d.get('caps', {}), dict):
        raise RuntimeError('The compute ledger has invalid session or cap records. Restore it before allocating another machine.')
    return {'caps': {**DEFAULT_CAPS, **d.get('caps', {})}, 'sessions': d.get('sessions', [])}


def _save(d):
    FILE.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix='.compute-', dir=FILE.parent)
    try:
        with os.fdopen(fd, 'w') as f:
            json.dump(d, f, allow_nan=False)
            f.flush()
            os.fsync(f.fileno())
        os.chmod(name, 0o600)
        os.replace(name, FILE)
    finally:
        Path(name).unlink(missing_ok=True)


def _command(args, timeout=60, stdin=None):
    env = {**os.environ, 'COLAB_CLI_REQUEST_TIMEOUT': '20'}
    tool, action = Path(args[0]).name, args[1]
    if args[0] == "colab":
        command = shutil.which("colab") or str(Path.home() / ".local/bin/colab")
        args = [command, "--logtostderr", *args[1:]]
    p = subprocess.run(args, input=stdin, capture_output=True, text=True, timeout=timeout, env=env)
    if p.returncode:
        # Provider diagnostics can contain credentials and session tokens.
        raise RuntimeError(f'{tool} {action} failed (exit {p.returncode}). Check its sign-in in Terminal and reconnect.')
    return p.stdout


def _rp(*args, timeout=60):
    return json.loads(_command(['runpodctl', *args, '-o', 'json'], timeout=timeout))


def _colab_usage():
    raw = _command(['colab', 'usage'])
    balance = re.search(r'Current balance:\s*([\d.]+)', raw)
    if not balance:
        raise ValueError('Colab did not report its compute-unit balance. Run colab usage in Terminal and reconnect.')
    return _number(balance.group(1), 'Colab balance', 0, 10000000)


def _colab_info():
    raw = _command(['colab', 'usage'])
    values = []
    for label in ('Current balance:', 'Usage rate:'):
        match = re.search(re.escape(label) + r'\s*([\d.]+)', raw)
        if not match: raise ValueError('Colab usage is missing balance or consumption rate. Reconnect before starting.')
        values.append(_number(match.group(1), label, 0, 10000000))
    return values


def _number(value, name, low, high):
    if isinstance(value, bool): raise ValueError(f'{name} must be a number.')
    try: v = float(value)
    except (ValueError, TypeError): raise ValueError(f'{name} must be a number.') from None
    if not math.isfinite(v) or not low <= v <= high:
        raise ValueError(f'{name} must be between {low:g} and {high:g}.')
    return v


def _cost(s, now=None):
    now = now or time.time()
    if s.get('unit_cap'):
        elapsed = max(0, (s.get('ended') or now) - s.get('meter_at', now))
        units = s.get('units_used', 0) + elapsed / 3600 * s.get('unit_rate', 0)
        return units * s['unit_price']
    end = s.get('ended') or now
    return max(0, end - s['started']) / 3600 * s.get('price_hr', 0)


def snapshot(publish=True):
    with LOCK:
        d = _load()
        sessions = copy.deepcopy(d['sessions'])
        for s in sessions:
            s['cost_usd'] = round(_cost(s), 6)
            s['elapsed_s'] = max(0, (s.get('ended') or time.time()) - s['started'])
            s['cost_basis'] = 'elapsed time × quoted GPU + scratch rate; estimate' if s['provider'] == 'runpod' else ('account balance decrease + consumption since last reading × your USD/unit; estimate' if s.get('unit_cap') else 'free tier; paid-unit balance checked before allocation')
            s.pop('reaper_pid', None)
        out = {'caps': d['caps'], 'providers': [PROVIDERS.get(p, {'id': p, 'installed': bool(shutil.which('colab' if p == 'colab' else 'runpodctl')), 'connected': False}) for p in ('colab', 'runpod')],
               'offers': copy.deepcopy(OFFERS), 'sessions': sessions, 'targets': active_targets(d),
               'spent_usd': round(sum(_cost(s) for s in d['sessions']), 6)}
    if publish:
        from .lean.state import publish as emit
        emit('compute', out)
    return out


def active_targets(d=None):
    if d is None:
        with LOCK: d = _load()
    return [{'id': f"{s['provider']}:session/{s['id']}", 'framework': 'torch', 'device': s.get('device', 'cuda'),
             'kind': s.get('device', 'cuda'), 'remote': s['provider'], 'name': s['name'] + ' · connected',
             'memory_gb': (s.get('hardware') or {}).get('memory_gb'), 'price_hr': s['price_hr'], 'session': s['id']}
            for s in d['sessions'] if s['state'] in ('ready', 'busy') and s['deadline'] > time.time()]


def connect(provider):
    if provider not in ('runpod', 'colab'): raise ValueError('Choose Colab or RunPod.')
    exe = 'colab' if provider == 'colab' else 'runpodctl'
    if not shutil.which(exe): raise ValueError(f'Install {exe} in your command-line tools, then reconnect.')
    offers = []
    if provider == 'runpod':
        got = _rp('gpu', 'list', timeout=45)
        if isinstance(got, dict): got = got.get('gpus') or got.get('data') or []
        for g in got:
            price = g.get('securePricePerHr')
            if not g.get('available') or not g.get('secureCloud') or not price: continue
            rate = _number(price, 'GPU hourly price', .001, 1000)
            offers.append({'id': 'runpod:' + g['gpuId'], 'provider': provider, 'name': g.get('displayName') or g['gpuId'],
                           'device': 'cuda', 'memory_gb': g.get('memoryInGb'), 'price_hr': rate + STORAGE_HR,
                           'gpu_price_hr': rate, 'storage_price_hr': STORAGE_HR, 'quote_at': time.time()})
        offers.sort(key=lambda x: x['price_hr'])
        offers = offers[:16]
        info = {'id': provider, 'installed': True, 'connected': True, 'detail': 'Signed in · live Secure Cloud GPU quotes'}
    else:
        balance = _colab_usage()
        info = {'id': provider, 'installed': True, 'connected': True, 'paid_units': balance,
                'detail': f'{balance:g} paid compute units · set a unit cap and USD/unit to use them' if balance else 'Signed in · free mode'}
        offers = [{'id': 'colab:' + acc, 'provider': provider, 'name': 'Colab ' + acc, 'device': 'cpu' if acc == 'cpu' else 'cuda',
                   'memory_gb': None, 'price_hr': 0, 'quote_at': time.time(), 'free_only': True} for acc in ('cpu', 'T4', 'L4', 'A100')]
    with LOCK:
        PROVIDERS[provider] = info
        OFFERS[:] = [x for x in OFFERS if x['provider'] != provider] + offers
    _ensure_monitor()
    return snapshot()


def caps(patch):
    if set(patch) - set(DEFAULT_CAPS): raise ValueError('Unknown spending setting.')
    with LOCK:
        d = _load()
        if any(s['state'] in LIVE for s in d['sessions']):
            raise ValueError('Stop active machines before changing spending caps.')
        bounds = {'max_usd': (0, 2), 'max_minutes': (1, 120), 'colab_max_units': (0, 100), 'colab_usd_per_unit': (0, 10)}
        for k, v in patch.items():
            d['caps'][k] = _number(v, k, *bounds[k])
        if bool(d['caps']['colab_max_units']) != bool(d['caps']['colab_usd_per_unit']):
            raise ValueError('Paid Colab needs both a unit cap and a USD/unit price; use zero for both for free mode.')
        _save(d)
    return snapshot()


def quote(body, fresh=False):
    target = str(body.get('target') or '')
    provider, _, choice = target.partition(':')
    if provider not in ('runpod', 'colab') or not choice or choice.startswith('session/'):
        raise ValueError('Choose an offered machine to start.')
    if fresh or not any(x['id'] == target for x in OFFERS): connect(provider)
    offer = next((copy.deepcopy(x) for x in OFFERS if x['id'] == target), None)
    if not offer: raise ValueError('That machine is unavailable. Reconnect to read current offers.')
    with LOCK:
        d = _load()
        minutes = _number(body.get('minutes', d['caps']['max_minutes']), 'Minutes', 1, d['caps']['max_minutes'])
        spent = sum(_cost(s) for s in d['sessions'])
        # One minute reserved for provider release, including scratch charges.
        reserve = offer['price_hr'] * (minutes + 1) / 60
        unit_cap = d['caps']['colab_max_units'] if provider == 'colab' else 0
        unit_price = d['caps']['colab_usd_per_unit'] if unit_cap else 0
        if unit_cap:
            reserve = unit_cap * unit_price
            offer['free_only'] = False
        elif provider == 'colab' and choice not in ('cpu', 'T4'):
            raise ValueError('This Colab GPU needs a paid-unit cap and your USD/unit price.')
        if spent + reserve > d['caps']['max_usd'] + 1e-9:
            raise ValueError(f'This session reserves ${reserve:.3f}; ${max(0, d["caps"]["max_usd"] - spent):.3f} remains under the spending cap.')
    return {'offer': offer, 'minutes': minutes, 'reserved_usd': reserve, 'spent_usd': spent,
            'max_usd': d['caps']['max_usd'], 'unit_cap': unit_cap, 'unit_price': unit_price,
            'basis': ('unit cap × your USD/unit; consumption guard reserves one minute at the observed rate' if unit_cap else 'GPU + 30 GB scratch for selected time + one release minute; estimate'),
            'command': ['colab', 'new', '-s', '<Bistro session>'] + ([] if choice == 'cpu' else ['--gpu', choice]) if provider == 'colab'
            else ['runpodctl', 'pod', 'create', '--gpu-id', choice, '--container-disk-in-gb', '30', '--volume-in-gb', '0'],
            'free_only': provider == 'colab' and not unit_cap}


HARDWARE = """import json, os, platform, subprocess
try:
 import torch
 cuda = torch.cuda.is_available()
 hw = {'cpu': platform.processor() or platform.machine(), 'cpu_count': os.cpu_count(), 'device': 'cuda' if cuda else 'cpu', 'gpu': torch.cuda.get_device_name(0) if cuda else None, 'memory_gb': round(torch.cuda.get_device_properties(0).total_memory / 2**30, 2) if cuda else None}
 if cuda:
  hw['device_free_bytes'], hw['device_total_bytes'] = torch.cuda.mem_get_info()
except ImportError:
 hw = {'cpu': platform.machine(), 'cpu_count': os.cpu_count(), 'device': 'cpu', 'gpu': None, 'memory_gb': None}
import shutil
try:
 import psutil
 memory = psutil.virtual_memory()
 hw['host_total_bytes'], hw['host_available_bytes'] = memory.total, memory.available
except ImportError:
 pass
hw['disk_free_bytes'] = shutil.disk_usage('/').free
print('BISTRO_HW ' + json.dumps(hw))
"""


def colab_exec(name, code, timeout=120):
    # stdin keeps private Python/token values out of argv and retained source files.
    return _command(['colab', 'exec', '-s', name, '--timeout', '60'], timeout=timeout, stdin=code)


def probe(s):
    if s['provider'] == 'colab':
        raw = colab_exec(s['resource'], HARDWARE)
    else:
        from .train.remote import _ssh_target
        ssh, host = _ssh_target(s['resource'])
        raw = _command(['ssh', *ssh, '-o', 'ConnectTimeout=10', '-o', 'BatchMode=yes', host, 'python -'], timeout=60, stdin=HARDWARE)
    for ln in raw.splitlines():
        if ln.startswith('BISTRO_HW '): return json.loads(ln[10:])
    raise RuntimeError('The machine did not report its hardware. Stop it and reconnect.')


def _update(sid, **patch):
    with LOCK:
        d = _load()
        s = next(s for s in d['sessions'] if s['id'] == sid)
        s.update(patch)
        _save(d)
    snapshot()
    return copy.deepcopy(s)


def _get(sid):
    with LOCK:
        s = next((s for s in _load()['sessions'] if s['id'] == sid), None)
        if not s: raise ValueError('Unknown Bistro session. Select its exact row.')
        return copy.deepcopy(s)


def _spawn_reaper(s):
    env = dict(os.environ)
    env['PYTHONPATH'] = str(Path(__file__).resolve().parents[1])
    env['BISTRO_SETTINGS_DIR'] = str(paths.SETTINGS_DIR)
    p = subprocess.Popen([sys.executable, '-B', '-m', 'bistro_local.compute_remote', 'reap', s['id']], env=env,
                         stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
    _update(s['id'], reaper_pid=p.pid)


def start(body):
    if body.get('dry_run', True) is not False: return {'dry_run': True, 'quote': quote(body)}
    q = quote(body, fresh=True)
    if 'reserved_usd' not in body or abs(_number(body['reserved_usd'], 'Preview reservation', 0, 2) - q['reserved_usd']) > .00001:
        raise ValueError('The price changed or has not been previewed. Preview again before starting.')
    o = q['offer']
    balance = _colab_usage() if o['provider'] == 'colab' else 0
    if o['provider'] == 'colab' and not q['unit_cap'] and balance > 0:
        raise ValueError('Colab has paid compute units. Free mode cannot isolate them; use an account with zero paid units.')
    with LOCK:
        d = _load()
        if any(s['state'] in LIVE for s in d['sessions']): raise ValueError('Stop the active Bistro machine before starting another.')
        if q['minutes'] > d['caps']['max_minutes'] or sum(_cost(x) for x in d['sessions']) + q['reserved_usd'] > d['caps']['max_usd'] + 1e-9:
            raise ValueError('Spending caps changed. Preview the session again.')
        sid = uuid.uuid4().hex[:12]
        s = {'id': sid, 'provider': o['provider'], 'target': o['id'], 'name': o['name'], 'state': 'starting',
             'resource': '', 'resource_name': 'bistro-' + sid, 'device': o['device'], 'hardware': {}, 'started': time.time(),
             'deadline': time.time() + q['minutes'] * 60, 'price_hr': o['price_hr'], 'job': None, 'error': '',
             'unit_cap': q['unit_cap'], 'unit_price': q['unit_price'], 'unit_balance': balance, 'units_used': 0, 'unit_rate': 0, 'meter_at': time.time()}
        d['sessions'].append(s)
        _save(d)
    snapshot()
    _ensure_monitor()
    try:
        _spawn_reaper(s)  # persists through a host exit, even during allocation
    except Exception:
        _update(sid, state='stopped', ended=time.time(), error='Could not start the deadline watchdog; no allocation was requested.')
        raise
    threading.Thread(target=_provision, args=(s,), name='compute-start-' + sid, daemon=True).start()
    return snapshot()


def _provision(s):
    sid = s['id']
    try:
        if s['provider'] == 'runpod':
            # No --wait: persist the exact id immediately, before image/SSH startup.
            from .train.remote import RUNPOD_TEMPLATE
            got = _rp('pod', 'create', '--template-id', RUNPOD_TEMPLATE, '--gpu-id', s['target'].split(':', 1)[1],
                      '--name', s['resource_name'], '--cloud-type', 'SECURE', '--gpu-count', '1',
                      '--container-disk-in-gb', '30', '--volume-in-gb', '0', '--ports', '22/tcp', timeout=90)
            resource = got.get('id') or (got.get('pod') or {}).get('id')
            if not resource: raise RuntimeError('RunPod returned no pod id; reconnect to reconcile the named allocation.')
        else:
            resource = s['resource_name']
            _update(sid, resource=resource)  # stop can reconcile a timed-out allocation
            _command(['colab', 'new', '-s', resource] + ([] if s['device'] == 'cpu' else ['--gpu', s['target'].split(':', 1)[1]]), timeout=180)
        prior = _get(sid)
        s = _update(sid, resource=resource)
        if s['provider'] == 'runpod':
            pod = _rp('pod', 'get', resource)
            actual = pod.get('costPerHr') or pod.get('adjustedCostPerHr')
            if actual and float(actual) > s['price_hr']:
                raise ValueError('The allocated pod rate exceeds the preview. Releasing it; preview again.')
        if prior['state'] != 'starting':
            stop(sid)
            return
        while time.time() < s['deadline']:
            if _get(sid)['state'] != 'starting': return
            try:
                hw = probe(s)
                if s['device'] == 'cuda' and hw.get('device') != 'cuda':
                    raise ValueError('The requested GPU is unavailable on this machine.')
                with LOCK:
                    if _get(sid)['state'] != 'starting': return
                    _update(sid, hardware=hw, state='ready')
                if s.get('unit_cap'): _meter(sid)
                return
            except (RuntimeError, subprocess.TimeoutExpired):
                time.sleep(5)
        raise RuntimeError('The session reached its time cap during startup.')
    except Exception as exc:
        # Uncertain creates are recovered by exact unique name, never by a guessed id.
        if s['provider'] == 'runpod' and not _get(sid).get('resource'):
            try:
                pods = _rp('pod', 'list')
                if isinstance(pods, dict): pods = pods.get('pods', [])
                exact = [p for p in pods if p.get('name') == s['resource_name']]
                if len(exact) == 1: _update(sid, resource=exact[0]['id'])
            except Exception: pass
        _update(sid, error=f'{type(exc).__name__}: {exc}')
        try: stop(sid)
        except Exception: pass


def stop(sid):
    s = _get(sid)
    if s['state'] == 'stopped': return snapshot()
    _update(sid, state='stopping')
    if not s.get('resource'):
        # A create may have succeeded after its caller timed out or exited.
        # Reconcile only the unique name we generated for this session.
        try:
            pods = _rp('pod', 'list') if s['provider'] == 'runpod' else []
            if isinstance(pods, dict): pods = pods.get('pods', [])
            exact = [p for p in pods if p.get('name') == s['resource_name']]
            if len(exact) == 1:
                s = _update(sid, resource=exact[0]['id'])
            elif time.time() > max(s['deadline'], s['started'] + 180):
                _update(sid, state='stopped', ended=time.time(), job=None)
                return snapshot()
            else:
                return snapshot()
        except Exception:
            _update(sid, state='release_failed', error='The allocation could not be reconciled. Retry Stop or inspect the provider console for ' + s['resource_name'])
            raise
    try:
        if s['provider'] == 'runpod': _rp('pod', 'delete', s['resource'], timeout=45)
        else: _command(['colab', 'stop', '-s', s['resource']], timeout=60)
    except Exception as exc:
        _update(sid, state='release_failed', error=str(exc))
        raise
    _update(sid, state='stopped', ended=time.time(), job=None)
    return snapshot()


def _meter(sid):
    s = _get(sid)
    if not s.get('unit_cap') or s['state'] not in LIVE: return
    try:
        balance, rate = _colab_info()
        used = max(s.get('units_used', 0), s['unit_balance'] - balance)
        _update(sid, units_used=used, unit_rate=rate, meter_at=time.time())
        # Stop before the unit cap, allowing a full minute at the observed rate
        # for the next read and the release request. Other account activity is
        # conservatively charged against this session's allowance.
        if used + rate / 60 >= s['unit_cap']:
            stop(sid)
    except Exception:
        _update(sid, error='Colab consumption is unavailable. Releasing the machine to protect the unit cap.')
        stop(sid)


def refresh():
    with LOCK: sessions = _load()['sessions']
    for s in sessions:
        if s['state'] not in LIVE or not s.get('resource'): continue
        try:
            if s['state'] == 'release_failed' or s['deadline'] <= time.time(): stop(s['id'])
            elif s['state'] in ('ready', 'busy'): _update(s['id'], hardware=probe(s))
        except Exception:
            _update(s['id'], error='Could not reach the machine. Retry Stop or inspect its provider console.')
    return snapshot()


def _ensure_monitor():
    global _MONITOR
    with LOCK:
        if _MONITOR and _MONITOR.is_alive(): return
        def watch():
            while True:
                time.sleep(5)
                with LOCK: sessions = _load()['sessions']
                for s in sessions:
                    if s.get('unit_cap') and s['state'] in LIVE and time.time() - s.get('meter_at', 0) >= 15:
                        try: _meter(s['id'])
                        except Exception: pass
                    if s['state'] in LIVE and (s['deadline'] <= time.time() or s['state'] == 'release_failed'):
                        try: stop(s['id'])
                        except Exception: pass
                if any(s['state'] in LIVE for s in sessions): snapshot()
        _MONITOR = threading.Thread(target=watch, name='compute-budget', daemon=True)
        _MONITOR.start()


def inference_targets():
    with LOCK:
        sessions = _load()["sessions"]
    return [dict(id="remote:" + s["id"], label=s["name"], available=True, why_not="", device=s["device"],
                 unified_memory=False, session_id=s["id"], hardware=s.get("hardware", {}), deadline=s["deadline"])
            for s in sessions if s["deadline"] > time.time() and (
                s["state"] == "ready" or s.get("job") == "inference-" + s["id"] and s["state"] == "busy")]


def acquire_for_inference(sid):
    row = _get(sid)
    return acquire_for_job({"target": f"{row['provider']}:session/{sid}"}, "inference-" + sid)


def acquire_for_job(spec, job):
    target = spec['target']
    if ':session/' in target:
        sid = target.split(':session/', 1)[1]
    else:
        # Old automatic provision paths now require an explicit session in the menu.
        raise ValueError('Connect and start this machine in Agents & Compute, then choose its connected session in Runs on.')
    with LOCK:
        s = _get(sid)
        if s['provider'] != target.split(':', 1)[0] or s['state'] != 'ready' or s['deadline'] - time.time() < 10:
            raise ValueError('This machine is busy or its time cap has expired. Choose a ready session.')
        _update(sid, state='busy', job=job)
    return _get(sid)


def release_job(sid, job):
    with LOCK:
        s = _get(sid)
        if s.get('job') == job:
            _update(sid, job=None, state='ready' if s['state'] == 'busy' else s['state'])


def dispatch(action, body=None, *, person=False):
    body = body or {}
    if action == 'status':
        _ensure_monitor()
        return snapshot()
    if action == 'connect': return connect(body.get('provider'))
    if action == 'quote': return {'quote': quote(body)}
    if action == 'start':
        if not person and body.get('dry_run', True) is False:
            from .ops import config
            limits = config()
            q = quote(body)
            if q['minutes'] > float(limits['max_hours']) * 60 or q['reserved_usd'] > float(limits['max_usd']):
                raise PermissionError('This session exceeds the agent dollar or time allowance set by the person.')
        return start(body)
    if action == 'stop': return stop(str(body.get('id') or ''))
    if action == 'refresh': return refresh()
    if action == 'caps':
        if not person: raise PermissionError('Only the person on the page may change spending caps.')
        return caps(body.get('set') or {})
    raise ValueError('Unknown remote compute action.')


def install_routes(server):
    """R8 calls this once; handles POST and page-cookie checks before any action."""
    if getattr(server, '_r7_routes', False): return
    for action in ('status', 'connect', 'quote', 'start', 'stop', 'caps', 'refresh'):
        def handler(q, body, action=action): return dispatch(action, body)
        server.ROUTES['/api/compute/' + action] = handler
        server.PAGE_ONLY['/api/compute/' + action] = handler
    server._r7_routes = True
    original = server.route
    async def route(req, writer):
        if not req.path.startswith('/api/compute/'): return await original(req, writer)
        if req.method != 'POST' or not server.trusted(req) or not server.page_ok(req):
            return await server.send(writer, 403, server._json({'error': 'Use the app page to control remote compute.'}))
        import asyncio
        try:
            body = json.loads(req.body or '{}')
            if not isinstance(body, dict): raise ValueError('Expected compute settings.')
            from functools import partial
            result = await asyncio.get_running_loop().run_in_executor(server.POOL, partial(dispatch, req.path.rsplit('/', 1)[1], body, person=True))
            return await server.send(writer, 200, server._json(result))
        except Exception as exc:
            return await server.send(writer, 400, server._json({'error': str(exc), 'action': 'Review the machine, sign-in and caps, then retry.'}))
    server.route = route


if __name__ == '__main__':
    if len(sys.argv) == 3 and sys.argv[1] == 'reap':
        while True:
            s = _get(sys.argv[2])
            if s['state'] == 'stopped': break
            if s.get('unit_cap') and s['state'] in LIVE and time.time() - s.get('meter_at', 0) >= 15:
                try: _meter(s['id'])
                except Exception: pass
            if time.time() >= s['deadline']:
                try:
                    stop(s['id'])
                    if _get(s['id'])['state'] == 'stopped': break
                except Exception: pass
            time.sleep(5 if time.time() >= s['deadline'] else min(5, s['deadline'] - time.time()))
