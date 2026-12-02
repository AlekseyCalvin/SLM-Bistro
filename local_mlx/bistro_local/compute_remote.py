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
from contextlib import contextmanager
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

from . import paths, statefiles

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
DEFAULT_UNCAPPED_MINUTES = 720
DEFAULT_COLAB_USD_PER_UNIT = 0.10
DEFAULT_CAPS = {'caps_enabled': False, 'max_usd': 2.0, 'max_minutes': 30, 'colab_max_units': 0.0,
                'colab_usd_per_unit': DEFAULT_COLAB_USD_PER_UNIT, 'colab_idle_minutes': 30}
COLAB_GPUS = frozenset(('T4', 'L4', 'G4', 'A100', 'H100'))
COLAB_TPUS = frozenset(('V5E1', 'V6E1'))
# Only CPU and T4 machines come in standard and high-RAM shapes; the L4, G4, A100 and H100 have one each (owner,
# 2026-12-02; the AgenticColab probe also found `--high-mem` ignored on the L4).
COLAB_SINGLE_SHAPE = COLAB_TPUS | {'L4', 'G4', 'A100', 'H100'}
# GPU memory as nvidia-smi reports it on Colab (AgenticColab probe, google-colab-cli 0.7.5, Oct 2026). The G4 is an
# RTX PRO 6000 Blackwell Server Edition. The A100 arrives with 40 or 80 GB depending on availability, at one price
# (owner, 2026-12-02); Pro accounts seldom get the 80 GB card.
COLAB_VRAM_GIB = {'T4': 15.0, 'L4': 22.5, 'G4': 95.6, 'A100': 40.0, 'H100': 79.6, 'V5E1': 16.0, 'V6E1': 32.0}
COLAB_VRAM_ALT_GIB = {'A100': 80.0}
COLAB_CARD = {'G4': 'RTX PRO 6000 Blackwell'}
# Starting estimates of Colab compute units / hr ($0.10 each on Pro), used until the account's own billed rate has been
# seen for a machine (`_note_rate`, colab-rates.json). Google publishes no rate table, so these are measurements by
# users: McCormick (mccormickml.com, 2026-03-10), Collier (codycollier.com, 2026-07-27), the AgenticColab probe
# (github.com/jouyang4/AgenticColab, Oct 2026), and the owner (AGENTS §2.7: L4 <= $0.17/h, G4 ~ $0.90/h, H100 < $2/h).
# Users reported rates rising from late Oct 2026 (A100 40 GB near 7, G4 above 10; fastero.com/blog/colab-compute-units,
# 2026-12-01), so the account's own billed rate replaces these as soon as it is seen.
COLAB_CU_PER_HR = {
    ('cpu', 'standard'): 0.08,
    ('cpu', 'high-ram'): 0.26,
    ('T4', 'standard'): 1.19,
    ('T4', 'high-ram'): 1.27,
    ('L4', 'single'): 1.71,
    ('A100', 'single'): 5.4,
    ('G4', 'single'): 9.0,
    ('H100', 'single'): 18.05,
    ('V5E1', 'single'): 2.92,
    ('V6E1', 'single'): 4.08,
}


RATES_FILE = paths.SETTINGS_DIR / 'colab-rates.json'



class ColabError(RuntimeError):
    """A Colab refusal with the step that helps, shown as the error's action (progress.failure reads `.action`)."""

    def __init__(self, message, action, refused=False):
        super().__init__(message)
        self.action = action
        self.refused = refused  # Colab declined the request outright, so nothing was assigned and nothing needs release

def _measured_rates():
    try:
        d = json.loads(RATES_FILE.read_text())
        return d if isinstance(d, dict) else {}
    except (OSError, ValueError):
        return {}


def _cu_hr(model, shape):
    """`(units per hour, basis)`: the account's own billed rate for this machine once seen, else the estimate."""
    seen = _measured_rates().get(f'{model}:{shape}')
    if isinstance(seen, dict) and float(seen.get('cu_hr') or 0) > 0:
        return float(seen['cu_hr']), 'measured'
    return COLAB_CU_PER_HR.get((model, shape), 0.0), 'estimate'


def _assignment_rate_key(assignment):
    model = str(assignment.get('accelerator') or '').upper()
    if model == 'NONE':
        model = 'cpu'
    shape = str(assignment.get('shape') or '').upper()
    return model, ('single' if model in COLAB_SINGLE_SHAPE else 'high-ram' if shape == 'HIGH_RAM' else 'standard')


def _note_rate(rate, assignments):
    """With exactly one machine assigned to the account, the account's hourly consumption is that machine's rate."""
    if not rate or not isinstance(assignments, list) or len(assignments) != 1:
        return
    model, shape = _assignment_rate_key(assignments[0])
    if not model:
        return
    key = f'{model}:{shape}'
    d = _measured_rates()
    if (d.get(key) or {}).get('cu_hr') == rate:
        return
    d[key] = {'cu_hr': float(rate), 'at': time.time()}
    try:
        RATES_FILE.parent.mkdir(parents=True, exist_ok=True)
        RATES_FILE.write_text(json.dumps(d))
    except OSError:
        pass
COLAB_ACTIVITY_LEASE = 45
STORAGE_HR = 30 * .10 / 730
PROVIDERS: dict[str, dict] = {}
OFFERS: list[dict] = []
_MONITOR = None
_PROBE_LOCK = threading.Lock()
_COLAB_PROBES = {}
_COLAB_NO_RESOURCES = set()
_COLAB_BILLING = None
_COLAB_ASSIGNMENTS = []
_COLAB_RELEASE_REFRESH = None
_COLAB_RELEASE_LOCK = threading.Lock()
_COLAB_LOGIN = None
_COLAB_LOGIN_STATE = 'idle'
_PUBLISHED = {}
_IDLE_WARNED: dict[str, float] = {}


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
        from .colab_transport import helper_command
        args = helper_command("cli", *args[1:])
    p = subprocess.run(args, input=stdin, capture_output=True, text=True, timeout=timeout, env=env)
    if p.returncode:
        # Provider diagnostics can contain credentials and session tokens.
        raise RuntimeError(f'{tool} {action} failed (exit {p.returncode}). Check its sign-in in Terminal and reconnect.')
    return p.stdout


# Account, meter and release calls answer quickly. An assignment holds its POST open while the GPU is
# allocated: an L4 has answered in 5 s and has run past two 30 s reads. 120 s is google-auth's own
# default read for this session. Before it retries, the CLI checks by request id whether the uncertain
# POST already assigned, so the longer read and one retry cannot assign twice. Billing starts only once
# the VM is assigned, and the session's time cap still bounds the wait. Worst case: 4 reads + 1 backoff.
_FAST = {'COLAB_CLI_REQUEST_TIMEOUT': '8', 'COLAB_CLI_ASSIGN_RETRIES': '1', 'COLAB_CLI_RETRY_BACKOFF': '2'}
_ASSIGN = {'COLAB_CLI_REQUEST_TIMEOUT': '120', 'COLAB_CLI_ASSIGN_RETRIES': '1', 'COLAB_CLI_RETRY_BACKOFF': '5'}
ASSIGN_TIMEOUT = 500


def _colab_control(action, *args, timeout=30):
    from .colab_transport import helper_command
    limits = _ASSIGN if action in ('start-guarded', 'start-managed') else _FAST
    result = subprocess.run(helper_command('control', action, *args), stdin=subprocess.DEVNULL,
                            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True,
                            env={**os.environ, **limits}, timeout=timeout)
    if result.returncode:
        try:
            failed = json.loads(result.stdout)
        except ValueError:
            failed = {}
        if failed.get('reason') == 'capacity':
            # HTTP 412 on assign (the CLI's TooManyAssignmentsError): the account already holds as many machines
            # as Colab allows it right now. Colab declines before allocating anything.
            raise ColabError('Colab declined another machine: the account already has as many machines assigned as Colab allows it right now (HTTP 412).',
                             'Stop a machine you no longer use (the machines pop-up lists every assignment on the account), then retry.',
                             refused=True)
        status = failed.get('status')
        if isinstance(status, int) and 500 <= status < 600:
            # The CLI has already retried 502/503/504 within this call.
            raise ColabError(f'Colab is unavailable for now (HTTP {status}).',
                             'Retry in a few minutes, or pick another machine in the Colab pop-up; scarce GPUs fail this way first.')
        if isinstance(status, int) and 400 <= status < 500:
            raise ColabError(f'Colab returned HTTP {status}.', 'Refresh the Colab account in the pop-up, then retry.')
        kind = failed.get('kind') if isinstance(failed.get('kind'), str) and failed['kind'].isidentifier() else ''
        if kind in ('ReadTimeout', 'ConnectTimeout', 'Timeout'):
            raise RuntimeError('Colab did not answer in time. Try again in a minute.')
        raise RuntimeError(f'Colab request failed{f" ({kind})" if kind else ""}. Check the Google connection and try again.')
    return json.loads(result.stdout)


def _colab_command(offer, name):
    flags = {'cuda': '--gpu', 'tpu': '--tpu'}
    device = offer['device']
    accelerator = [flags[device], offer['accelerator']] if device in flags else []
    shape = ['--high-mem'] if offer['shape'] == 'high-ram' else []
    return ['colab', 'new', '-s', name, *accelerator, *shape]


def _colab_catalog(raw):
    tier = {'0': 'Free', '1': 'Pro', '2': 'Pro+', 'NONE': 'Free', 'PRO': 'Pro', 'PRO_PLUS': 'Pro+'}.get(
        str(raw.get('subscriptionTier', '')).removeprefix('SUBSCRIPTION_TIER_'))
    balance = _number(raw.get('paidComputeUnitsBalance', 0), 'Colab balance', 0, 10000000)
    rate = _number(raw.get('consumptionRateHourly', 0), 'Colab usage rate', 0, 10000000)
    quota = raw.get('freeCcuQuotaInfo') or {}
    free_quota = {}
    for source, dest in (('remainingTokens', 'remaining_tokens'), ('nextRefillTimestampSec', 'next_refill')):
        value = quota.get(source)
        if value is not None and str(value).isdigit():
            free_quota[dest] = str(int(value))
    paid_shape = balance > 0 or tier in ('Pro', 'Pro+')
    eligible = raw.get('eligibleAccelerators')
    offers = []

    def add(model, device, shape, label):
        suffix = ':high-ram' if shape == 'high-ram' else ''
        free_eligible = model in ('cpu', 'T4') and shape == 'standard'
        cu_hr, basis = (0.0, 'free') if (balance == 0 and free_eligible) else _cu_hr(model, shape)
        offers.append({'id': 'colab:' + model + suffix, 'provider': 'colab', 'name': label,
                       'device': device, 'accelerator': model, 'shape': shape, 'memory_gb': COLAB_VRAM_GIB.get(model),
                       'memory_alt_gb': COLAB_VRAM_ALT_GIB.get(model),
                       'estimated_cu_hr': cu_hr, 'price_basis': basis,
                       'price_hr': round(cu_hr * DEFAULT_COLAB_USD_PER_UNIT, 4) if cu_hr else 0.0,
                       'quote_at': time.time(), 'requires_paid_budget': balance > 0,
                       'free_tier': free_eligible and (balance == 0 or model == 'T4'),
                       'free_eligible': free_eligible,
                       'notebook_only': device == 'tpu' or (balance == 0 and model != 'T4')})

    if isinstance(eligible, list):
        add('cpu', 'cpu', 'standard', 'Colab CPU · Standard')
        if paid_shape:
            add('cpu', 'cpu', 'high-ram', 'Colab CPU · High-RAM')
        seen = set()
        for group in eligible:
            variant = str(group.get('variant', '')).removeprefix('VARIANT_')
            models, device = (COLAB_GPUS, 'cuda') if variant in ('GPU', '1') else (COLAB_TPUS, 'tpu') if variant in ('TPU', '2') else ((), '')
            for model in group.get('models') or ():
                model = str(model).upper()
                if model not in models or model in seen:
                    continue
                seen.add(model)
                label = 'Colab ' + ('TPU ' if device == 'tpu' else '') + model + (' · ' + COLAB_CARD[model] if model in COLAB_CARD else '')
                single = model in COLAB_SINGLE_SHAPE
                add(model, device, 'single' if single else 'standard', label + ('' if single else ' · Standard'))
                if not single and paid_shape:
                    add(model, device, 'high-ram', label + ' · High-RAM')
    return ({'id': 'colab', 'installed': True, 'connected': True, 'tier': 'Pay as you go' if tier == 'Free' and balance else tier,
             'paid_units': balance, 'rate': rate, 'free_quota': free_quota, 'eligibility': isinstance(eligible, list)}, offers)


def _sync_colab():
    try:
        raw = _colab_control('account')
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError):
        balance, rate = _colab_info()
        raw = {'paidComputeUnitsBalance': balance, 'consumptionRateHourly': rate}
    info, offers = _colab_catalog(raw)
    try:
        assignments = _colab_control('assignments')
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError):
        assignments = None
    with LOCK:
        if assignments == []:
            info['rate'] = 0.0  # the billing sample can lag a confirmed unassign
        PROVIDERS['colab'] = info
        OFFERS[:] = [x for x in OFFERS if x['provider'] != 'colab'] + offers
        if assignments is not None:
            _COLAB_ASSIGNMENTS[:] = assignments
            _note_rate(info.get('rate'), assignments)
            _end_released(assignments)
    return assignments is not None


def _end_released(assignments, grace=120):
    """End sessions whose machine Colab no longer assigns. Colab can release a machine without the app: the colab
    CLI, its own idle reclaim, a preemption. Without this the page keeps offering a machine that is gone, with its
    last metrics, and a load would be sent to it (2026-12-02: a T4 stopped from the CLI stayed "Ready")."""
    ids = {row.get('id') for row in assignments}
    names = {row.get('local_name') for row in assignments}
    now = time.time()
    for s in _load()['sessions']:
        if (s.get('provider') == 'colab' and s.get('state') in ('ready', 'busy', 'release_failed')
                and s.get('assignment_id') and s['assignment_id'] not in ids and s.get('resource') not in names
                and now - (s.get('started') or now) > grace):
            _update(s['id'], state='stopped', ended=now, job=None, release_claim_until=0,
                    error='Colab released this machine outside the app.')


def _refresh_colab():
    try:
        return _sync_colab()
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError):
        # A failed account read cannot turn a confirmed release into a failed release.
        return False


def refresh_colab_after_release(sid=None):
    # Worker and detached watchdog state is on disk; the account cache is per process.
    global _COLAB_RELEASE_REFRESH
    with _COLAB_RELEASE_LOCK:
        with LOCK:
            released = next((s['id'] for s in reversed(_load()['sessions']) if s['provider'] == 'colab'
                             and s['state'] == 'stopped' and (sid is None or s['id'] == sid)), None)
            if not released or released == _COLAB_RELEASE_REFRESH or (sid is None and 'colab' not in PROVIDERS):
                return
        if _refresh_colab():
            _COLAB_RELEASE_REFRESH = released
        else:
            with LOCK:
                if 'colab' in PROVIDERS:
                    PROVIDERS['colab'] = {**PROVIDERS['colab'], 'rate': None}


def _google_signin(code=None):
    from .colab_transport import helper_command
    global _COLAB_LOGIN, _COLAB_LOGIN_STATE
    with LOCK:
        if code is not None:
            if _COLAB_LOGIN_STATE != 'code' or not isinstance(code, str) or not re.fullmatch(r'[!-~]{1,2048}', code):
                raise ValueError('Enter the authorization code displayed by Google.')
            _COLAB_LOGIN_STATE = 'waiting'
            _COLAB_LOGIN.stdin.write(code + '\n')
            _COLAB_LOGIN.stdin.flush()
            return snapshot()
        if _COLAB_LOGIN is not None:
            return snapshot()
        _COLAB_LOGIN = process = subprocess.Popen(helper_command('login'), stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                                 stderr=subprocess.DEVNULL, text=True)
        _COLAB_LOGIN_STATE = 'waiting'

    def monitor():
        global _COLAB_LOGIN, _COLAB_LOGIN_STATE
        timer = threading.Timer(300, lambda: process.kill() if process.poll() is None else None)
        timer.start()
        receipt = 'failed'
        try:
            for line in process.stdout:
                if line.strip() == 'code':
                    with LOCK:
                        _COLAB_LOGIN_STATE = 'code'
                        snapshot()
                elif line.strip() == 'complete':
                    _sync_colab()
                    receipt = 'complete'
            process.wait()
        except (OSError, RuntimeError, ValueError, subprocess.SubprocessError):
            pass
        finally:
            timer.cancel()
            if process.poll() is None:
                process.kill()
                process.wait()
            process.stdin.close()
            process.stdout.close()
            with LOCK:
                _COLAB_LOGIN = None
                _COLAB_LOGIN_STATE = receipt
                snapshot()

    threading.Thread(target=monitor, daemon=True, name='colab-google-sign-in').start()
    _ensure_monitor()
    return snapshot()


def _rp(*args, timeout=60):
    return json.loads(_command(['runpodctl', *args, '-o', 'json'], timeout=timeout))


def _colab_usage():
    return _colab_info()[0]


def _colab_info():
    from .colab_transport import ConnectionLost, KernelLink
    global _COLAB_BILLING
    with _PROBE_LOCK:
        if _COLAB_BILLING is None:
            _COLAB_BILLING = KernelLink("", mode="billing")
        link = _COLAB_BILLING
    try:
        balance, rate, _ = json.loads(link.execute("", timeout=8))
        return _number(balance, 'Colab balance', 0, 10000000), _number(rate, 'Colab usage rate', 0, 10000000)
    except (ConnectionLost, ValueError) as exc:
        raise ValueError('Could not read the Colab balance. Select Sign in with Google and try again.') from exc


def _number(value, name, low, high):
    if isinstance(value, bool): raise ValueError(f'{name} must be a number.')
    try: v = float(value)
    except (ValueError, TypeError): raise ValueError(f'{name} must be a number.') from None
    if not math.isfinite(v) or not low <= v <= high:
        raise ValueError(f'{name} must be between {low:g} and {high:g}.')
    return v


def _idle_minutes(value):
    minutes = _number(value, 'Colab idle minutes', 0, 180)
    if not minutes.is_integer():
        raise ValueError('Colab idle minutes must be a whole number.')
    return int(minutes)


def _working(s, now):
    return max(s.get('activity', {}).values(), default=0) > now


def _idle_deadline(s, now):
    if s['provider'] != 'colab' or s['state'] not in ('starting', 'ready', 'busy') or _working(s, now):
        return None
    mins = s.get('idle_minutes', DEFAULT_CAPS['colab_idle_minutes'])
    if not mins or mins <= 0:
        return None
    last = s.get('last_compute_activity', s['started'])
    idle = last + 60 * mins
    return idle if idle < s['deadline'] else None


def _expired(s, now):
    idle = _idle_deadline(s, now)
    return now >= s['deadline'] or idle is not None and now >= idle


def touch_activity(sid):
    """Record user or engine activity on a live session so its idle window resets."""
    with LOCK:
        try:
            s = _get(sid)
        except ValueError:
            return False
        now = time.time()
        if s['state'] not in ('starting', 'ready', 'busy') or now >= s['deadline'] or _expired(s, now):
            return False
        _update(sid, last_compute_activity=now)
        _IDLE_WARNED.pop(sid, None)
        return True


def _mark_activity(sid, key, *, begin=False, done=False):
    with LOCK:
        s = _get(sid)
        now = time.time()
        if s['state'] not in ('ready', 'busy') or now >= s['deadline'] or (begin and _expired(s, now)):
            return False
        active = {k: until for k, until in s.get('activity', {}).items() if until > now}
        if done:
            active.pop(key, None)
        else:
            active[key] = now + COLAB_ACTIVITY_LEASE
        _update(sid, activity=active, last_compute_activity=now)
        _IDLE_WARNED.pop(sid, None)
        return True


@contextmanager
def colab_activity(session):
    if session['provider'] != 'colab':
        yield
        return
    sid, key = session['id'], uuid.uuid4().hex
    if not _mark_activity(sid, key, begin=True):
        raise OSError('The Colab session has expired or is being released.')
    finished = threading.Event()

    def pulse():
        while not finished.wait(COLAB_ACTIVITY_LEASE / 3):
            if not _mark_activity(sid, key):
                break

    thread = threading.Thread(target=pulse, name='colab-compute-' + sid, daemon=True)
    thread.start()
    try:
        yield
    finally:
        finished.set()
        thread.join()
        _mark_activity(sid, key, done=True)


def _release_expired(sid):
    # Claim while holding the same lock as a new task. A late task cannot enter
    # after the idle check but before the remote teardown is requested.
    s = _get(sid)
    now = time.time()
    idle = _idle_deadline(s, now)
    if s.get('notebook_only') and idle is not None and idle <= now < s['deadline']:
        # External notebook execution can continue after the Bistro host has
        # closed. Check its kernel before the detached reaper claims an idle stop.
        try:
            _sample(s)
        except (OSError, ValueError, RuntimeError, subprocess.SubprocessError):
            pass
    with LOCK:
        s = _get(sid)
        now = time.time()
        if s['state'] not in LIVE or not (_expired(s, now) or s['state'] in ('release_failed', 'stopping')):
            return
        if s['state'] != 'stopping':
            reason = 'Idle limit reached' if now < s['deadline'] and s['state'] != 'release_failed' else s.get('error', '')
            _update(sid, state='stopping', error=reason)
    stop(sid)


def _track_units(s):
    return bool(s.get('unit_cap') or s.get('track_units')
                or (s.get('provider') == 'colab' and (s.get('unit_balance') or 0) > 0))


def _awaiting_assignment(s):
    # Ledgers predating managed allocation did not store assignment_request.
    return bool(s.get('assignment_request') and not s.get('assignment_id'))


def _estimated_units(s, now):
    if _awaiting_assignment(s):
        return 0.0
    elapsed = max(0, (s.get('ended') or now) - s.get('meter_at', now))
    return max(s.get('units_used', 0), s.get('estimated_units', 0)) + elapsed / 3600 * s.get('unit_rate', 0)


def _cost(s, now=None):
    now = time.time() if now is None else now
    if _track_units(s):
        price = s.get('unit_price') or DEFAULT_COLAB_USD_PER_UNIT
        return _estimated_units(s, now) * price
    if s.get('provider') == 'colab':
        return 0.0
    end = s.get('ended') or now
    return max(0, end - s['started']) / 3600 * s.get('price_hr', 0)


def machine_status(s):
    out = {k: s[k] for k in ('id', 'name', 'provider', 'state', 'hardware', 'cost_usd', 'cost_basis', 'units',
                             'seconds_left', 'idle_seconds_left', 'idle_active')}
    out['elapsed_s'] = s.get('elapsed_s', 0)
    out['unit_rate'] = s.get('unit_rate', 0)
    return out


def snapshot(publish=True):
    with LOCK:
        now = time.time()
        d = _load()
        caps_on = bool(d['caps'].get('caps_enabled', False))
        sessions = copy.deepcopy(d['sessions'])
        for s in sessions:
            track = _track_units(s)
            price = s.get('unit_price') or (DEFAULT_COLAB_USD_PER_UNIT if track else 0.0)
            s['units'] = _estimated_units(s, now) if track else None
            s['cost_usd'] = s['units'] * price if s['units'] is not None else _cost(s, now)
            s['elapsed_s'] = max(0, (s.get('ended') or now) - s['started'])
            s['seconds_left'] = math.ceil(max(0, s['deadline'] - now)) if s['state'] in LIVE else 0
            idle_deadline = _idle_deadline(s, now)
            s['idle_seconds_left'] = math.ceil(max(0, idle_deadline - now)) if idle_deadline is not None else None
            s['idle_active'] = s['provider'] == 'colab' and _working(s, now)
            if s['provider'] == 'runpod':
                s['cost_basis'] = 'Estimated from elapsed time and the quoted GPU and scratch rate'
            elif track:
                basis = f'Live compute units from Colab balance and rate, priced at ${price:.2f}/unit'
                if s.get('unit_cap'):
                    basis += f' (cap {s["unit_cap"]:g} CU)'
                s['cost_basis'] = basis
            else:
                s['cost_basis'] = 'Free Colab tier (0 paid compute units)'
            for field in ('reaper_pid', 'assignment_request', 'activity', 'watchdog_dir'):
                s.pop(field, None)
        names = {s.get('resource') for s in sessions if s['provider'] == 'colab' and s['state'] in LIVE}
        assigned = {s.get('assignment_id') for s in sessions if s['provider'] == 'colab' and s['state'] in LIVE}
        external = [{k: row[k] for k in ('id', 'accelerator', 'shape')}
                    for row in _COLAB_ASSIGNMENTS if row.get('local_name') not in names and row['id'] not in assigned]
        probed_mem = {}
        for s in sessions:
            mem = (s.get('hardware') or {}).get('memory_gb')
            if isinstance(mem, (int, float)) and mem > 0 and s.get('target'):
                probed_mem[s['target']] = round(float(mem), 2)
        unit_price = d['caps'].get('colab_usd_per_unit') or DEFAULT_COLAB_USD_PER_UNIT
        colab_balance = PROVIDERS.get('colab', {}).get('paid_units', 0)
        offers = copy.deepcopy(OFFERS)
        for o in offers:
            if o.get('provider') == 'colab':
                if not caps_on:
                    o['requires_paid_budget'] = False
                if o['id'] in probed_mem:
                    o['memory_gb'] = probed_mem[o['id']]
                cu_hr, o['price_basis'] = _cu_hr(o.get('accelerator'), o.get('shape'))
                if colab_balance == 0 and o.get('free_eligible'):
                    o['price_hr'] = 0.0
                elif cu_hr:
                    o['price_hr'] = round(cu_hr * unit_price, 4)
        out = {'caps': d['caps'], 'providers': [PROVIDERS.get(p, {'id': p, 'installed': bool(shutil.which('colab' if p == 'colab' else 'runpodctl')), 'connected': False}) for p in ('colab', 'runpod')],
               'offers': offers, 'sessions': sessions, 'targets': active_targets(d),
               'spent_usd': round(sum(s['cost_usd'] for s in sessions), 6), 'colab_assignments': external,
               'colab_signin': _COLAB_LOGIN_STATE}
        if publish:
            from .lean.state import publish as emit, read
            engine = read(['engine'])['topics'].get('engine') or {}
            remote = (engine.get('remote') or {}).get('session_id')
            # The masthead shows the machine the chat runs on (else the newest live one) and names the others.
            live = [s for s in sessions if s['state'] in LIVE]
            active = next((s for s in live if s['id'] == remote), live[-1] if live else None)
            badge = None
            if active:
                badge = machine_status(active)
                badge['others'] = [{'id': s['id'], 'name': s['name'], 'state': s['state']} for s in live if s is not active]
            for topic, value in (('compute', out), ('remote_machine', badge)):
                if topic not in _PUBLISHED or _PUBLISHED[topic] != value:
                    _PUBLISHED[topic] = value
                    emit(topic, value)
            if remote and any(s['id'] == remote and s['state'] == 'stopped' for s in sessions):
                emit('engine', {'loaded': False})
    return out


def active_targets(d=None):
    if d is None:
        with LOCK: d = _load()
    return [{'id': f"{s['provider']}:session/{s['id']}", 'framework': 'torch', 'device': s.get('device', 'cuda'),
             'kind': s.get('device', 'cuda'), 'remote': s['provider'], 'name': s['name'] + ' · connected',
             'memory_gb': (s.get('hardware') or {}).get('memory_gb'), 'price_hr': s['price_hr'], 'session': s['id']}
            for s in d['sessions'] if s['state'] in ('ready', 'busy') and not s.get('notebook_only') and not _expired(s, time.time())]


def training_memory(target):
    provider, _, choice = str(target or '').partition(':')
    if provider not in ('colab', 'runpod'):
        return None
    with LOCK:
        if choice.startswith('session/'):
            sid = choice.split('/', 1)[1]
            session = next((s for s in _load()['sessions'] if s['provider'] == provider and s['id'] == sid), {})
        else:
            session = {}
        offer = next((o for o in OFFERS if o['id'] == session.get('target', target)), {})
    device = session.get('device') or offer.get('device')
    machine = session.get('name') or offer.get('name') or ('Colab' if provider == 'colab' else 'RunPod')
    kind = 'RAM' if device == 'cpu' else 'VRAM'
    total_key, free_key = ('host_total_bytes', 'host_available_bytes') if kind == 'RAM' else ('device_total_bytes', 'device_free_bytes')
    hw = (session.get('hardware') or {}) if session.get('state') in LIVE else {}
    total, free = hw.get(total_key), hw.get(free_key)
    quoted = offer.get('memory_gb') or session.get('offer_memory_gb')
    if not total and isinstance(quoted, (float, int)) and math.isfinite(quoted) and quoted > 0 and session.get('state') != 'stopped':
        total, free = quoted * (1 << 30), None
    measured = bool(total) and isinstance(free, (float, int)) and 0 <= free <= total
    return {'total': total, 'other': total - free if measured else None, 'reserve': 0,
            'basis': f'{machine} reported {kind}' if measured else f'{machine} {kind} capacity; available memory has not been sampled',
            'machine': machine, 'memory_kind': kind, 'device': device}


def connect(provider):
    if provider not in ('runpod', 'colab'): raise ValueError('Choose Colab or RunPod.')
    exe = 'colab' if provider == 'colab' else 'runpodctl'
    from .colab_transport import cli_path
    if not (cli_path().is_file() if provider == 'colab' else shutil.which(exe)):
        raise ValueError(f'Install {exe} in your command-line tools, then reconnect.')
    if provider == 'colab':
        _sync_colab()
        _ensure_monitor()
        return snapshot()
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
        bounds = {'max_usd': (0, 1000), 'max_minutes': (1, DEFAULT_UNCAPPED_MINUTES),
                  'colab_max_units': (0, 10000), 'colab_usd_per_unit': (0, 10)}
        for k, v in patch.items():
            if k == 'caps_enabled':
                if not isinstance(v, bool):
                    raise ValueError('caps_enabled must be true or false.')
                d['caps'][k] = v
            elif k == 'colab_idle_minutes':
                d['caps'][k] = _idle_minutes(v)
            else:
                d['caps'][k] = _number(v, k, *bounds[k])
        if d['caps'].get('caps_enabled') and bool(d['caps']['colab_max_units']) != bool(d['caps']['colab_usd_per_unit']):
            raise ValueError('Paid Colab cap needs both a unit cap and a USD/unit price; use zero for both for free mode.')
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
        caps_on = bool(d['caps'].get('caps_enabled', False))
        max_min = d['caps']['max_minutes'] if caps_on else DEFAULT_UNCAPPED_MINUTES
        raw_minutes = body.get('minutes')
        if raw_minutes in (None, '', 0):
            minutes = d['caps']['max_minutes'] if caps_on else DEFAULT_UNCAPPED_MINUTES
        else:
            minutes = _number(raw_minutes, 'Minutes', 1, max_min)
        spent = sum(_cost(s) for s in d['sessions'])
        # One minute reserved for provider release, including scratch charges.
        reserve = offer['price_hr'] * (minutes + 1) / 60
        balance = PROVIDERS.get('colab', {}).get('paid_units', 0) if provider == 'colab' else 0
        paid_colab = provider == 'colab' and (offer.get('requires_paid_budget') or balance > 0)
        unit_cap = d['caps']['colab_max_units'] if (caps_on and paid_colab) else 0
        unit_price = (d['caps']['colab_usd_per_unit'] or DEFAULT_COLAB_USD_PER_UNIT) if (paid_colab or unit_cap) else 0
        idle_minutes = _idle_minutes(body.get('idle_minutes', d['caps']['colab_idle_minutes'])) if provider == 'colab' else None
        if caps_on:
            if unit_cap:
                reserve = unit_cap * unit_price
            elif paid_colab:
                raise ValueError('Set the Colab compute-unit cap and USD per unit before previewing this machine.')
            if spent + reserve > d['caps']['max_usd'] + 1e-9:
                raise ValueError(f'This session reserves ${reserve:.3f}; ${max(0, d["caps"]["max_usd"] - spent):.3f} remains under the spending cap.')
        else:
            if provider == 'colab':
                reserve = 0.0
    basis = ('unit cap × your USD/unit; consumption guard reserves one minute at the observed rate' if unit_cap else
             f'Live Colab compute units at ${unit_price:.2f}/unit (spending caps off)' if paid_colab else
             'Free Colab quota' if provider == 'colab' else 'GPU + 30 GB scratch for selected time + one release minute; estimate')
    return {'offer': offer, 'minutes': minutes, 'idle_minutes': idle_minutes, 'reserved_usd': reserve, 'spent_usd': spent,
            'max_usd': d['caps']['max_usd'] if caps_on else None, 'caps_enabled': caps_on,
            'unit_cap': unit_cap, 'unit_price': unit_price, 'basis': basis,
            'command': _colab_command(offer, '<Bistro session>') if provider == 'colab'
            else ['runpodctl', 'pod', 'create', '--gpu-id', choice, '--container-disk-in-gb', '30', '--volume-in-gb', '0'],
            'free_only': provider == 'colab' and not paid_colab and not unit_cap}


HARDWARE = """import json, os, platform, shutil, subprocess
hw = {'cpu': platform.processor() or platform.machine(), 'cpu_count': os.cpu_count(), 'device': 'cpu'}
if shutil.which('nvidia-smi'):
 row = subprocess.run(['nvidia-smi', '--query-gpu=name,memory.used,memory.total,utilization.gpu',
                       '--format=csv,noheader,nounits'], capture_output=True, text=True, timeout=3)
 if row.returncode == 0 and row.stdout.strip():
  name, used, total, utilization = [x.strip() for x in row.stdout.splitlines()[0].split(',')]
  scale = 2**20
  hw.update(device='cuda', gpu=name, memory_gb=round(int(total)/1024, 2),
            device_total_bytes=int(total)*scale, device_free_bytes=(int(total)-int(used))*scale)
  if utilization.isdigit():
   hw['gpu_utilization'] = int(utilization) / 100
try:
 import psutil
 memory = psutil.virtual_memory()
 hw['host_total_bytes'], hw['host_available_bytes'] = memory.total, memory.available
except ImportError:
 pass
disk = shutil.disk_usage('/')
hw.update(disk_total_bytes=disk.total, disk_free_bytes=disk.free)
print('BISTRO_HW ' + json.dumps(hw))
"""


def colab_exec(name, code, timeout=120):
    from .colab_transport import KernelLink
    link = KernelLink(name)
    try:
        return link.execute(code, timeout=min(timeout, 15))
    finally:
        link.close()


def _colab_hardware(stats):
    memory = stats.get('memory') or {}
    gpu = next(iter(stats.get('gpus') or ()), {})
    filesystems = [row.get('filesystem', {}) for row in stats.get('disks') or ()]
    disk = next((row for row in filesystems if row.get('label') == 'kernel'), {})
    total = gpu.get('memoryTotalBytes')
    used = gpu.get('memoryUsedBytes')
    utilization = gpu.get('gpuUtilization')
    disk_total, disk_used = disk.get('totalBytes'), disk.get('usedBytes')
    return {'device': 'cuda' if gpu else 'cpu', 'gpu': gpu.get('name'),
            'gpu_utilization': utilization if isinstance(utilization, (int, float)) and 0 <= utilization <= 1 else None,
            'memory_gb': round(total / 2**30, 2) if total else None,
            'device_total_bytes': total, 'device_free_bytes': total - used if None not in (total, used) else None,
            'host_total_bytes': memory.get('totalBytes'), 'host_available_bytes': memory.get('freeBytes'),
            'disk_total_bytes': disk_total, 'disk_free_bytes': disk_total - disk_used if None not in (disk_total, disk_used) else None}


def _forget_colab_probes(keep):
    with _PROBE_LOCK:
        old = [_COLAB_PROBES.pop(key) for key in list(_COLAB_PROBES) if key[0] not in keep]
        _COLAB_NO_RESOURCES.intersection_update(keep)
    for link in old:
        link.close()


def probe(s):
    if s['provider'] == 'colab':
        from .colab_transport import ConnectionLost, KernelLink
        name = s['resource']
        def link_for(mode):
            key = (name, mode)
            with _PROBE_LOCK:
                if key not in _COLAB_PROBES:
                    _COLAB_PROBES[key] = KernelLink(name, mode=mode)
                return _COLAB_PROBES[key]
        if name not in _COLAB_NO_RESOURCES:
            try:
                stats = json.loads(link_for('resources').execute('notebook' if s.get('notebook_only') else '', timeout=12))
                hw = _colab_hardware(stats)
                if s.get('notebook_only'):
                    if s['device'] == 'tpu': hw['device'] = 'tpu'
                    if 'notebook_busy' in stats: hw['notebook_busy'] = stats['notebook_busy']
                if hw['host_total_bytes']:
                    if s['device'] == 'cuda' and not hw['gpu'] and s.get('hardware', {}).get('gpu'):
                        for k in ('device', 'gpu', 'memory_gb', 'device_total_bytes', 'device_free_bytes'):
                            hw[k] = s['hardware'].get(k)
                    if s['device'] != 'cuda' or hw['gpu']:
                        return hw
            except ConnectionLost as exc:
                if "HTTP 404" in str(exc):
                    with _PROBE_LOCK:
                        _COLAB_NO_RESOURCES.add(name)
            except ValueError:
                pass
        if s.get('notebook_only'):
            # The notebook page owns execution on these machines. Do not open a background kernel to sample it.
            return {'device': s['device']}
        if s['state'] != 'starting' and not _working(s, time.time()):
            return s.get('hardware', {})
        raw = link_for("kernel").execute(HARDWARE, timeout=8)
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
        if (directory := s.get('watchdog_dir')) and Path(directory).is_dir():
            statefiles.write(Path(directory) / 'session.json', s)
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
    env['BISTRO_SETTINGS_DIR'] = str(FILE.parent)
    directory = s.get('watchdog_dir')
    args = [sys.executable, '-B', '-m', 'bistro_local.compute_remote', 'reap', s['id']]
    if directory:
        args.append(directory)
    p = subprocess.Popen(args, env=env,
                         stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
    if directory:
        expires = time.monotonic() + 8
        while not (Path(directory) / 'ready').exists():
            if p.poll() is not None or time.monotonic() >= expires:
                raise RuntimeError('The Colab deadline watchdog did not become ready.')
            time.sleep(.05)
    _update(s['id'], reaper_pid=p.pid)


def _managed_colab(action, session):
    timeout = ASSIGN_TIMEOUT if action == 'start-managed' else 85
    if directory := session.get('watchdog_dir'):
        guarded = 'start-guarded' if action == 'start-managed' else 'stop-guarded'
        return _colab_control(guarded, directory, timeout=timeout)
    return _colab_control(action, str(FILE), session['id'], session['resource'], session['assignment_request'],
                          session['device'], session['accelerator'], session['shape'], timeout=timeout)


def start(body):
    if body.get('dry_run', True) is not False: return {'dry_run': True, 'quote': quote(body)}
    q = quote(body, fresh=True)
    caps_on = bool(q.get('caps_enabled'))
    if caps_on or 'reserved_usd' in body:
        if 'reserved_usd' not in body or abs(_number(body['reserved_usd'], 'Preview reservation', 0, 10000) - q['reserved_usd']) > .00001:
            raise ValueError('The price changed or has not been previewed. Preview again before starting.')
    o = q['offer']
    balance = PROVIDERS.get('colab', {}).get('paid_units', 0) if o['provider'] == 'colab' else 0
    if caps_on and o['provider'] == 'colab' and not q['unit_cap'] and balance > 0:
        raise ValueError('Colab has paid compute units. Free mode cannot isolate them; use an account with zero paid units.')
    with LOCK:
        d = _load()
        # Several machines may run at once (a T4 serving chat while an L4 trains); each surface names its own.
        if caps_on and (q['minutes'] > d['caps']['max_minutes'] or q['unit_cap'] and (
                d['caps']['colab_max_units'], d['caps']['colab_usd_per_unit']) != (q['unit_cap'], q['unit_price'])
                or sum(_cost(x) for x in d['sessions']) + q['reserved_usd'] > d['caps']['max_usd'] + 1e-9):
            raise ValueError('Spending caps changed. Preview the session again.')
        sid = uuid.uuid4().hex[:12]
        track_units = bool(o['provider'] == 'colab' and (balance > 0 or q['unit_cap']))
        s = {'id': sid, 'provider': o['provider'], 'target': o['id'], 'name': o['name'], 'state': 'starting',
             'resource': '', 'resource_name': 'bistro-' + sid, 'device': o['device'], 'hardware': {}, 'started': time.time(),
             'offer_memory_gb': o.get('memory_gb'), 'caps_enabled': caps_on, 'track_units': track_units,
             'deadline': time.time() + q['minutes'] * 60, 'price_hr': o['price_hr'], 'job': None, 'error': '',
             'unit_cap': q['unit_cap'], 'unit_price': q['unit_price'], 'unit_balance': balance, 'units_used': 0, 'unit_rate': 0, 'meter_at': time.time()}
        if o['provider'] == 'colab':
            s.update(resource=s['resource_name'], assignment_request=str(uuid.uuid4()), meter_balance=None,
                     accelerator=o['accelerator'], shape=o['shape'], idle_minutes=q['idle_minutes'],
                     notebook_only=o['notebook_only'], last_compute_activity=s['started'])
            guard = Path(tempfile.mkdtemp(prefix='bistro-colab-watchdog-')).resolve()
            if guard.is_relative_to(FILE.parent.resolve()):
                guard.rmdir()
                raise RuntimeError('The watchdog needs a temporary directory outside the app settings.')
            s['watchdog_dir'] = str(guard)
            try:
                auth = (FILE.parent / 'colab-auth-provider').read_text().strip()
            except FileNotFoundError:
                auth = 'oauth2'
            statefiles.write(guard / 'config.json', {'auth': auth, 'ledger': str(FILE)})
            statefiles.write(guard / 'session.json', s)
        d['sessions'].append(s)
        _save(d)
    snapshot()
    _ensure_monitor()
    try:
        _spawn_reaper(s)  # persists through a host exit, even during allocation
    except Exception:
        _update(sid, state='stopped', ended=time.time(), error='Could not start the deadline watchdog; no allocation was requested.')
        if directory := s.get('watchdog_dir'):
            shutil.rmtree(directory, ignore_errors=True)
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
            resource = s['resource']
            assigned = _managed_colab('start-managed', s)
            if not assigned['started']:
                return
            _update(sid, assignment_id=assigned.get('assignment_id'))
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
                if s['provider'] == 'colab' and s['device'] == 'cuda' and not re.search(
                        r'\b' + re.escape(s['accelerator']) + r'\b', str(hw.get('gpu', '')), re.I):
                    raise ValueError('Colab assigned a different GPU. Releasing this session.')
                with LOCK:
                    if _get(sid)['state'] != 'starting': return
                    _update(sid, hardware=hw, state='ready', last_compute_activity=time.time())
                if _track_units(s): _meter(sid)
                if s['provider'] == 'colab':
                    _refresh_colab()
                    snapshot()
                return
            except (OSError, RuntimeError, subprocess.TimeoutExpired):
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
        error = f'{exc} {exc.action}' if getattr(exc, 'action', None) else f'{type(exc).__name__}: {exc}'
        action = getattr(exc, 'action', None)  # the load timeline shows it as the failure's next step
        if getattr(exc, 'refused', False):
            # Nothing was assigned, so there is nothing to release; the session ends with Colab's reason.
            _update(sid, state='stopped', ended=time.time(), error=error, error_action=action, release_claim_until=0)
            snapshot()
            return
        _update(sid, error=error, error_action=action)
        try: stop(sid)
        except Exception: pass


def stop(sid):
    with LOCK:
        s = _get(sid)
        if s['state'] == 'stopped': return snapshot()
        now = time.time()
        _update(sid, state='stopping')
        managed = s['provider'] == 'colab' and bool(s.get('assignment_request'))
        if not managed:
            if max(s.get('assigning_until', 0), s.get('release_claim_until', 0)) > now:
                return snapshot()
            _update(sid, release_claim_until=now + 70)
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
                _update(sid, state='stopped', ended=time.time(), job=None, release_claim_until=0)
                return snapshot()
            else:
                _update(sid, release_claim_until=0)
                return snapshot()
        except Exception:
            _update(sid, state='release_failed', release_claim_until=0,
                    error='The allocation could not be reconciled. Retry Stop or inspect the provider console for ' + s['resource_name'])
            raise
    try:
        if s['provider'] == 'runpod': _rp('pod', 'delete', s['resource'], timeout=45)
        else:
            result = _managed_colab('stop-managed', s) if managed else _colab_control('stop-name', s['resource'], timeout=65)
            if not result['released']:
                raise RuntimeError('Colab has not confirmed release. Refresh assignments or retry Stop.')
    except Exception as exc:
        with LOCK:
            current = _get(sid)
            if current['state'] == 'stopped': return snapshot()
            # Keep why the machine stopped (a 503, an idle limit) apart from the pending release, so the reason
            # survives once a later attempt confirms the release.
            cause = current['cause'] if 'cause' in current else current.get('error') or ''
            _update(sid, state='release_failed', release_claim_until=0, error=str(exc), cause=cause)
        raise
    with LOCK:
        current = _get(sid)
        if current['state'] == 'stopped': return snapshot()
        error = current['cause'] if 'cause' in current else current.get('error') or ''
        _update(sid, state='stopped', ended=time.time(), job=None, release_claim_until=0, error=error)
    if s['provider'] == 'colab': refresh_colab_after_release(sid)
    return snapshot()


def _unit_share(sid, sessions):
    """This machine's share of the account's paid consumption among the assigned, metered Colab machines."""
    live = [s for s in sessions if s.get('provider') == 'colab' and s.get('state') in LIVE and _track_units(s)
            and (s.get('assignment_id') or s.get('id') == sid)]
    weights = {s['id']: _cu_hr(s.get('accelerator'), s.get('shape'))[0] for s in live}
    ids = {s['assignment_id'] for s in live if s.get('assignment_id')}
    names = {s['resource'] for s in live if s.get('resource')}
    external = [a for a in _COLAB_ASSIGNMENTS if a['id'] not in ids and a.get('local_name') not in names]
    count = len(live) + len(external)
    if count <= 1:
        return 1.0
    total = sum(weights.values()) + sum(_cu_hr(*_assignment_rate_key(a))[0] for a in external)
    return weights.get(sid, 0.0) / total if total > 0 else 1.0 / count


def _meter(sid):
    s = _get(sid)
    if not _track_units(s) or s['state'] not in LIVE or _awaiting_assignment(s): return
    try:
        balance, rate = _colab_info()
        with LOCK:
            s = _get(sid)
            if s['state'] not in LIVE:
                return
            now = time.time()
            # The balance and rate are the account's. With several machines live, each is charged its share of the
            # drop since its own last reading, by units per hour; alone, it is charged the whole drop as before.
            share = _unit_share(sid, _load()['sessions'])
            previous = s.get('meter_balance', s['unit_balance'])
            drop = max(0.0, previous - balance) if previous is not None else 0.0
            used = s.get('units_used', 0) + drop * share
            rate = rate * share
            estimate = max(used, _estimated_units(s, now))
            _update(sid, units_used=used, estimated_units=estimate, unit_rate=rate, meter_at=now, meter_balance=balance)
        # Stop before the unit cap when the person enabled one, allowing a full minute at the
        # observed rate for the next read and the release request.
        if s.get('unit_cap') and estimate + rate / 60 >= s['unit_cap']:
            stop(sid)
    except Exception:
        if s.get('unit_cap'):
            _update(sid, error='Colab consumption is unavailable. Releasing the machine to protect the unit cap.')
            stop(sid)


def refresh():
    with LOCK: sessions = _load()['sessions']
    for s in sessions:
        if s['state'] not in LIVE or not s.get('resource'): continue
        try:
            if s['state'] == 'release_failed' or _expired(s, time.time()): _release_expired(s['id'])
            elif s['state'] in ('ready', 'busy'): _sample(s)
        except Exception:
            _update(s['id'], error='Could not reach the machine. Retry Stop or inspect its provider console.')
    if 'colab' in PROVIDERS: _refresh_colab()
    return snapshot()


def _sample(s):
    hw = probe(s)
    with LOCK:
        current = _get(s['id'])
        if current['state'] not in ('ready', 'busy'):
            return
        if hw.get('notebook_busy'):
            _mark_activity(s['id'], 'notebook')
        elif hw.get('notebook_busy') is False and 'notebook' in current.get('activity', {}):
            _mark_activity(s['id'], 'notebook', done=True)
        util = hw.get('gpu_utilization')
        if isinstance(util, (int, float)) and util > 0.05:
            _mark_activity(s['id'], 'gpu_work')
        elif 'gpu_work' in current.get('activity', {}):
            _mark_activity(s['id'], 'gpu_work', done=True)
        if hw != current.get('hardware'):
            _update(s['id'], hardware=hw)


def _ensure_monitor():
    global _MONITOR
    with LOCK:
        if _MONITOR and _MONITOR.is_alive(): return
        def sample():
            while True:
                with LOCK: sessions = _load()['sessions']
                ready = [s for s in sessions if s['state'] in ('ready', 'busy') and s['deadline'] > time.time()]
                _forget_colab_probes({s['resource'] for s in sessions if s['provider'] == 'colab' and s['state'] in LIVE})
                for s in ready:
                    try:
                        _sample(s)
                    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError):
                        pass
                time.sleep(5)

        def watch():
            while True:
                time.sleep(5)
                with LOCK: sessions = _load()['sessions']
                now = time.time()
                for s in sessions:
                    if _track_units(s) and s['state'] in LIVE and now - s.get('meter_at', 0) >= 15:
                        try: _meter(s['id'])
                        except Exception: pass
                    if s['state'] in LIVE and (_expired(s, now) or s['state'] in ('release_failed', 'stopping')):
                        try: _release_expired(s['id'])
                        except Exception: pass
                    elif s['state'] in ('ready', 'busy') and s['provider'] == 'colab':
                        idle_at = _idle_deadline(s, now)
                        if idle_at is not None and 0 < idle_at - now <= 120 and _IDLE_WARNED.get(s['id']) != idle_at:
                            _IDLE_WARNED[s['id']] = idle_at
                            try:
                                from . import progress
                                left = int(math.ceil(idle_at - now))
                                progress.activity('remote', f"{s['name']} has been idle and will release in {left // 60}m {left % 60:02d}s unless used")
                            except Exception:
                                pass
                refresh_colab_after_release()
                snapshot()
        threading.Thread(target=sample, name='compute-resources', daemon=True).start()
        _MONITOR = threading.Thread(target=watch, name='compute-budget', daemon=True)
        _MONITOR.start()


def inference_targets():
    with LOCK:
        sessions = _load()["sessions"]
    return [dict(id="remote:" + s["id"], label=s["name"], available=True, why_not="", device=s["device"],
                 unified_memory=False, session_id=s["id"], hardware=s.get("hardware", {}), deadline=s["deadline"])
            for s in sessions if not s.get('notebook_only') and not _expired(s, time.time()) and (
                s["state"] == "ready" or s.get("job") == "inference-" + s["id"] and s["state"] == "busy")]


def acquire_for_inference(sid):
    """Attach chat inference to a live session without locking ATELIER out of sharing it."""
    with LOCK:
        s = _get(sid)
        if s.get('notebook_only'):
            raise ValueError('Open this Colab runtime in its notebook to run code.')
        job = "inference-" + sid
        usable = s['state'] == 'ready' or (s['state'] == 'busy' and s.get('job') == job)
        if not usable or _expired(s, time.time()) or s['deadline'] - time.time() < 10:
            raise ValueError('This machine is busy with training or its time cap has expired. Choose a ready session.')
        _update(sid, state='ready', job=job, last_compute_activity=time.time())
        _IDLE_WARNED.pop(sid, None)
    return _get(sid)


def acquire_for_job(spec, job):
    target = spec['target']
    if ':session/' in target:
        sid = target.split(':session/', 1)[1]
    else:
        # Old automatic provision paths now require an explicit session in the menu.
        raise ValueError('Start a remote machine from the backend picker, then choose its session in Runs on.')
    with LOCK:
        s = _get(sid)
        if s.get('notebook_only'):
            raise ValueError('Open this Colab runtime in its notebook to run code.')
        inf_job = 'inference-' + sid
        shareable = s['state'] == 'ready' or (s['state'] == 'busy' and s.get('job') == inf_job)
        if s['provider'] != target.split(':', 1)[0] or not shareable or _expired(s, time.time()) or s['deadline'] - time.time() < 10:
            raise ValueError('This machine is busy or its time cap has expired. Choose a ready session.')
        _update(sid, state='busy', job=job, last_compute_activity=time.time())
        _IDLE_WARNED.pop(sid, None)
    return _get(sid)


def release_job(sid, job):
    with LOCK:
        try:
            s = _get(sid)
        except ValueError:
            return
        if s.get('job') == job:
            _update(sid, job=None, state='ready' if s['state'] == 'busy' else s['state'],
                    last_compute_activity=time.time())
            _IDLE_WARNED.pop(sid, None)


def dispatch(action, body=None, *, person=False):
    body = body or {}
    if action == 'status':
        _ensure_monitor()
        return snapshot()
    if action == 'connect': return connect(body.get('provider'))
    if action in ('signin', 'signin-code', 'notebook', 'stop-assignment'):
        if not person: raise PermissionError('Only the person using the app may control Colab account access.')
        if action == 'signin': return _google_signin()
        if action == 'signin-code': return _google_signin(body.get('code', ''))
        if action == 'notebook':
            s = _get(str(body.get('id') or ''))
            if s['provider'] != 'colab' or s['state'] != 'ready' or not s.get('notebook_only'):
                raise ValueError('Select a ready Colab notebook session.')
            _command(['colab', 'url', '-s', s['resource'], '--open'], timeout=20)
        else:
            assignment = str(body.get('id') or '')
            if not any(row['id'] == assignment for row in snapshot(publish=False)['colab_assignments']):
                raise ValueError('Select an existing Colab assignment.')
            if not _colab_control('stop-assignment', assignment)['released']:
                raise RuntimeError('Colab has not confirmed release. Retry Stop.')
            _refresh_colab()
        return snapshot()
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
    """Register the lean page's POST and cookie checks before any provider action."""
    if getattr(server, '_r7_routes', False): return
    for action in ('status', 'connect', 'quote', 'start', 'stop', 'caps', 'refresh', 'signin', 'signin-code', 'notebook', 'stop-assignment'):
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
            return await server.send(writer, 400, server._json({'error': str(exc), 'action': getattr(exc, 'action', None) or 'Review the machine, sign-in and caps, then retry.'}))
    server.route = route


def _reap_lost_settings(s, directory):
    while True:
        now = time.time()
        wakeup = _idle_deadline(s, now) or s['deadline']
        release = now >= wakeup or s['state'] in ('release_failed', 'stopping')
        if (not release and s.get('unit_cap') and not _awaiting_assignment(s)
                and now - s.get('meter_at', 0) >= 15 and wakeup - now > 8):
            try:
                meter = _colab_control('meter-guarded', str(directory), timeout=8)
                now = time.time()
                previous = s.get('meter_balance', s['unit_balance'])
                drop = max(0.0, previous - meter['balance']) if previous is not None else 0.0
                used = s.get('units_used', 0) + drop
                estimate = max(used, _estimated_units(s, now))
                s.update(units_used=used, estimated_units=estimate, meter_at=now, unit_rate=meter['rate'],
                         meter_balance=meter['balance'])
                release = estimate + meter['rate'] / 60 >= s['unit_cap']
            except (OSError, RuntimeError, ValueError, subprocess.SubprocessError):
                release = True  # fail closed when paid consumption cannot be measured
        if release:
            try:
                if _managed_colab('stop-managed', s)['released']:
                    return
            except (OSError, RuntimeError, ValueError, subprocess.SubprocessError):
                pass
        left = wakeup - time.time()
        time.sleep(min(5, left) if left > 0 else 5)


def _reap(sid, watchdog_dir=None):
    directory = Path(watchdog_dir) if watchdog_dir else None
    s = None
    if directory:
        s = statefiles.read(directory / 'session.json')
        if s['id'] != sid:
            raise ValueError('The Colab watchdog record belongs to a different session.')
        (directory / 'ready').touch()
    while True:
        if directory:
            try:
                # Atomic reads need no ledger lock and must not recreate a
                # settings directory that was removed by the client.
                s = next(row for row in _load()['sessions'] if row['id'] == sid)
            except (StopIteration, OSError, RuntimeError):
                try:
                    latest = statefiles.read(directory / 'session.json')
                    if latest.get('id') == sid:
                        s = latest
                except (OSError, ValueError):
                    pass  # keep the last readable lease and its deadlines
                if s['state'] != 'stopped':
                    _reap_lost_settings(s, directory)
                shutil.rmtree(directory, ignore_errors=True)
                return
        else:
            s = _get(sid)
        if s['state'] == 'stopped':
            if directory:
                shutil.rmtree(directory, ignore_errors=True)
            return
        now = time.time()
        if _expired(s, now) or s['state'] in ('release_failed', 'stopping'):
            try:
                _release_expired(sid)
                if _get(sid)['state'] == 'stopped':
                    if directory:
                        shutil.rmtree(directory, ignore_errors=True)
                    return
            except Exception:
                pass
        elif s.get('unit_cap') and s['state'] in LIVE and now - s.get('meter_at', 0) >= 15:
            try:
                _meter(sid)
            except Exception:
                pass
        wakeup = _idle_deadline(s, now) or s['deadline']
        left = wakeup - time.time()
        time.sleep(min(5, left) if left > 0 else 5)


if __name__ == '__main__' and len(sys.argv) in (3, 4) and sys.argv[1] == 'reap':
    _reap(*sys.argv[2:])
