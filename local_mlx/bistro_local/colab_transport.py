"""Reuse the Colab CLI's authenticated Jupyter connection across executions.

The helper runs in the installed CLI's Python, where Google ships its client.
Only source and stdout cross the private pipe. Colab owns the VM and kernel
lifetime, and dropping the helper leaves both available for reconnection.
"""
from __future__ import annotations

from contextlib import redirect_stdout
import hashlib
import json
import logging
import os
from pathlib import Path
from queue import Empty, Queue
import shlex
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import uuid


class ConnectionLost(OSError):
    """No execution receipt was received. Replay only idempotent requests."""


def cli_path():
    return Path(shutil.which("colab") or Path.home() / ".local/bin/colab")


def helper_command(*args):
    cli = cli_path()
    if cli.suffix.lower() == ".exe":
        python = cli.parent.parent / "python.exe"
        interpreter = [str(python)]
    else:
        try:
            with cli.open("rb") as handle:
                header = handle.readline(4096).decode()
            interpreter = shlex.split(header[2:]) if header.startswith("#!") else []
        except (OSError, ValueError):
            interpreter = []
    if not interpreter or "python" not in Path(interpreter[-1]).name.lower():
        raise RuntimeError("Install Google's Colab CLI in a Python environment and reconnect.")
    return [*interpreter, "-B", str(Path(__file__).resolve()), *args]


def _auth_marker():
    return Path(os.environ.get('BISTRO_SETTINGS_DIR', str(Path.home() / '.bistro_local'))) / 'colab-auth-provider'


def _saved_auth():
    from colab_cli.auth import AuthProvider
    try:
        return AuthProvider(_auth_marker().read_text().strip())
    except (OSError, ValueError):
        return None


def _remember_auth(provider):
    file = _auth_marker()
    file.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode='w', dir=file.parent, prefix='.colab-auth-', delete=False) as staged:
        staged.write(provider.value)
    try:
        os.replace(staged.name, file)
    finally:
        Path(staged.name).unlink(missing_ok=True)


def _state(provider=None):
    from colab_cli.common import State
    state = State()
    if provider := provider or _saved_auth():
        state.auth_provider = provider
    state.config_path = os.environ.get('BISTRO_COLAB_CONFIG')
    _configure_history(state)
    return state


def _configure_history(state):
    if config := os.environ.get('BISTRO_COLAB_CONFIG'):
        from colab_cli.history import HistoryLogger
        state._history = HistoryLogger(str(Path(config).parent / 'history'))


def _no_interactive_auth(_):
    raise ConnectionLost('Sign in with Google to connect Colab.')


def _connect_account():
    from colab_cli.auth import AuthProvider

    saved = _saved_auth()
    providers = (saved,) if saved else (AuthProvider.OAUTH2, AuthProvider.ADC)
    for provider in providers:
        try:
            account = _account(_state(provider))
        except (Exception, SystemExit):
            continue
        if not saved:
            _remember_auth(provider)
        return account
    raise ConnectionLost('Sign in with Google to connect Colab.')


def _account(state):
    session = state.client.session
    headers = {'Accept': 'application/json', 'X-Colab-Client-Agent': 'colab-cli'}
    reply = session.get('https://colab.pa.googleapis.com/v1/user-info', headers=headers,
                        timeout=8, allow_redirects=False)
    if reply.status_code == 200:
        row = json.loads(reply.text.removeprefix(")]}'\n"))
    else:
        # The CLI's consumer OAuth project cannot call user-info. Its own
        # tunnel response includes eligibility before the CLI schema drops it.
        reply = session.get('https://colab.research.google.com/tun/m/ccu-info', params={'authuser': '0'},
                            headers=headers, timeout=8, allow_redirects=False)
        if reply.status_code != 200:
            raise ConnectionLost(f'Colab account information returned HTTP {reply.status_code}.')
        row = json.loads(reply.text.removeprefix(")]}'\n"))
        if 'currentBalance' in row:
            row['paidComputeUnitsBalance'] = row['currentBalance']
        if 'eligibleGpus' in row or 'eligibleTpus' in row:
            row['eligibleAccelerators'] = [{'variant': variant, 'models': row.get(key) or []}
                                            for variant, key in (('GPU', 'eligibleGpus'), ('TPU', 'eligibleTpus'))]
    keys = ('subscriptionTier', 'paidComputeUnitsBalance', 'consumptionRateHourly', 'freeCcuQuotaInfo', 'eligibleAccelerators')
    return {key: row[key] for key in keys if key in row}


def _assignment_key(endpoint):
    return hashlib.sha256(endpoint.encode()).hexdigest()[:24]


def _assignments(state):
    try:
        names = {s.endpoint: s.name for s in state.store.list().values()}
    except OSError:
        names = {}
    return [{'id': _assignment_key(a.endpoint), 'local_name': names.get(a.endpoint), 'accelerator': a.accelerator.value,
             'shape': a.machine_shape.name} for a in state.client.list_assignments()]


def _assignment_spec(device, accelerator, shape):
    from colab_cli.client import Accelerator, Shape, Variant

    return ({'cpu': Variant.DEFAULT, 'cuda': Variant.GPU, 'tpu': Variant.TPU}[device],
            Accelerator.NONE if device == 'cpu' else Accelerator(accelerator),
            Shape.HIGH_RAM if shape == 'high-ram' else None)


def _create(state, name, request, spec, *, receipt=None):
    from colab_cli.state import SessionState

    variant, accelerator, shape = spec
    result = state.client.assign(uuid.UUID(request), variant, accelerator, shape)
    if receipt is not None:
        staged = receipt.with_suffix('.tmp')
        staged.write_text(result.endpoint)
        os.replace(staged, receipt)
    proxy = result.runtime_proxy_info
    state.store.add(SessionState(name=name, endpoint=result.endpoint, url=proxy.url, token=proxy.token,
                                 token_expires_at=proxy.expires_at(), variant=variant.value,
                                 accelerator=accelerator.value, machine_shape=shape.name if shape else 'STANDARD'))
    return {'started': True, 'assignment_id': _assignment_key(result.endpoint)}


def _release(state, *, name=None, assignment=None, request=None, spec=None, endpoint=None, pending=False):
    from colab_cli.client import Assignment, ColabRequestError
    from colab_cli.runtime import ColabRuntime

    saved = None
    if name:
        try:
            saved = state.store.get(name)
        except OSError:
            if not endpoint and not request:
                raise
    if saved and endpoint and saved.endpoint != endpoint:
        saved = None
    if not endpoint and saved:
        endpoint = saved.endpoint
    if not endpoint and request:
        # GET probes this exact request hash without making a new allocation.
        endpoint = None
        for delay in (0, .5, 1, 2):
            if delay:
                time.sleep(delay)
            try:
                active = state.client._get_assignment(uuid.UUID(request), *spec)
            except ColabRequestError as exc:
                if getattr(exc.response, 'status_code', None) not in (404, 410):
                    raise
            else:
                if isinstance(active, Assignment):
                    endpoint = active.endpoint
                    break
    elif not endpoint and name:
        return {'released': not state.client.list_assignments()}
    elif not endpoint and assignment:
        endpoint = next((a.endpoint for a in state.client.list_assignments() if _assignment_key(a.endpoint) == assignment), None)
    if not endpoint and pending:
        return {'released': False}
    if endpoint:
        if saved and saved.kernel_id:
            try:
                ColabRuntime(saved.url, saved.token, kernel_id=saved.kernel_id).stop(shutdown_kernel=True)
            except Exception:
                pass
        try:
            state.client.unassign(endpoint)
        except ColabRequestError as exc:
            if getattr(exc.response, 'status_code', None) not in (404, 410):
                raise
        absent = False
        for delay in (0, .5, 1, 2, 4, 4):
            if delay:
                time.sleep(delay)
            missing = not any(a.endpoint == endpoint for a in state.client.list_assignments())
            if absent and missing:
                break
            absent = missing
        else:
            return {'released': False}
    if saved:
        try:
            state.store.remove(name)
        except OSError:
            pass  # the exact provider release was already confirmed
    return {'released': True}


def _guarded(action, directory):
    from colab_cli.auth import AuthProvider
    from colab_cli.common import State
    from filelock import FileLock

    folder = Path(directory)
    config = json.loads((folder / 'config.json').read_text())
    provider = AuthProvider(config['auth'])
    state = State()
    state.auth_provider = provider
    if action == 'meter-guarded':
        value = state.client.get_consumption_user_info()
        return {'balance': value.paid_compute_units_balance, 'rate': value.consumption_rate_hourly}

    with FileLock(str(folder / 'assignment.lock'), timeout=50):
        if (folder / 'released').exists():
            return {'started': False} if action == 'start-guarded' else {'released': True}
        row = json.loads((folder / 'session.json').read_text())
        spec = _assignment_spec(row['device'], row['accelerator'], row['shape'])
        receipt = folder / 'endpoint'
        attempted = folder / 'attempted'
        if action == 'start-guarded':
            if row['state'] != 'starting' or not Path(config['ledger']).is_file() or time.time() >= row['deadline']:
                return {'started': False}
            attempted.touch()
            return _create(_state(provider), row['resource'], row['assignment_request'], spec, receipt=receipt)

        if not attempted.exists():
            (folder / 'released').touch()
            return {'released': True}
        # Auth and the provider endpoint remain available without the settings
        # folder. Read the CLI receipt only when its directory still exists.
        store = Path(os.environ.get('BISTRO_COLAB_CONFIG') or Path.home() / '.config/colab-cli/sessions.json')
        state.config_path = str(store)
        name = row['resource'] if store.is_file() else None
        endpoint = receipt.read_text() if receipt.exists() else None
        pending = time.time() - attempted.stat().st_mtime < 90
        result = _release(state, name=name, request=row['assignment_request'], spec=spec, endpoint=endpoint, pending=pending)
        if result['released']:
            (folder / 'released').touch()
        return result


def _control(action, *args):
    if action == 'account':
        return _connect_account()
    if action in ('start-guarded', 'stop-guarded', 'meter-guarded'):
        return _guarded(action, *args)
    state = _state()
    if action == 'assignments':
        return _assignments(state)
    if action == 'stop-name':
        return _release(state, name=args[0])
    if action == 'stop-assignment':
        return _release(state, assignment=args[0])
    if action in ('start-managed', 'stop-managed'):
        from filelock import FileLock

        ledger, sid, name, request, *target = args
        spec = _assignment_spec(*target)
        lock = Path(ledger).with_name('.compute-colab-' + sid + '.lock')
        with FileLock(str(lock), timeout=50):
            if action == 'stop-managed':
                return _release(state, name=name, request=request, spec=spec)
            sessions = json.loads(Path(ledger).read_text())['sessions']
            row = next((row for row in sessions if row['id'] == sid), None)
            if row is None or row['state'] != 'starting':
                return {'started': False}
            return _create(state, name, request, spec)
    if action == 'download':
        _download(state, *args)
        return {}
    raise ValueError('Unknown Colab control operation.')


def _download(state, name, remote, local):
    import requests
    from urllib.parse import quote

    session = state.get_session(name)
    url = session.url.rstrip('/') + '/files/' + quote(remote.lstrip('/'), safe='/')
    headers = {'Authorization': 'Bearer ' + session.token, 'X-Colab-Runtime-Proxy-Token': session.token,
               'X-Colab-Client-Agent': 'colab-cli'}
    with requests.get(url, headers=headers, stream=True, timeout=(5, 25), allow_redirects=False) as reply:
        if reply.status_code != 200:
            raise ConnectionLost('The runtime could not stream the artifact.')
        with open(local, 'wb') as out:
            for block in reply.iter_content(chunk_size=1 << 20):
                out.write(block)


def _login(*, check_existing=True):
    import builtins
    from urllib.parse import urlsplit
    import webbrowser
    import typer
    from colab_cli import auth

    pipe = sys.stdout
    original_flow = auth._run_remote_flow
    url = None
    if check_existing:
        auth._run_remote_flow = _no_interactive_auth
        try:
            with redirect_stdout(sys.stderr):
                _connect_account()
        except ConnectionLost:
            pass
        else:
            print('complete', file=pipe, flush=True)
            return

    def capture(message=None, **_):
        nonlocal url
        candidate = str(message).strip()
        parsed = urlsplit(candidate)
        if (parsed.scheme == 'https' and parsed.netloc == 'accounts.google.com'
                and parsed.path.startswith('/o/oauth2/')):
            url = candidate

    def read_code(_):
        if url is None or not webbrowser.open(url):
            raise RuntimeError('The system browser could not open Google sign-in.')
        print('code', file=pipe, flush=True)
        code = sys.stdin.readline(4096).strip()
        if not code:
            raise RuntimeError('Google sign-in was cancelled.')
        return code

    def use_cli_flow(config):
        echo, read = typer.echo, builtins.input
        typer.echo, builtins.input = capture, read_code
        try:
            return original_flow(config)
        finally:
            typer.echo, builtins.input = echo, read

    auth._run_remote_flow = use_cli_flow
    with redirect_stdout(sys.stderr):
        auth.get_credentials()
    if check_existing:
        _remember_auth(auth.AuthProvider.OAUTH2)
    print('complete', file=pipe, flush=True)


class KernelLink:
    def __init__(self, name, *, command=None, mode="kernel"):
        self.name = name
        self.command = command
        self.mode = mode
        self._lock = threading.RLock()
        self._process = None
        self._messages = None

    def _open(self):
        self._process = process = subprocess.Popen(
            self.command or helper_command(self.mode, self.name),
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            text=True, encoding="utf-8",
        )
        self._messages = messages = Queue()

        def read():
            try:
                for line in process.stdout:
                    messages.put(json.loads(line))
            except (OSError, ValueError):
                pass
            finally:
                messages.put(None)

        threading.Thread(target=read, daemon=True, name="colab-kernel-pipe").start()

    def close(self):
        with self._lock:
            process, self._process = self._process, None
            if process is None:
                return
            try:
                process.stdin.close()
            except OSError:
                pass
            try:
                process.wait(timeout=.5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
            process.stdout.close()

    def stream(self, code, timeout=15):
        with self._lock:
            if self._process is None:
                self._open()
            end = time.monotonic() + timeout
            try:
                self._process.stdin.write(json.dumps({"code": code, "timeout": timeout}) + "\n")
                self._process.stdin.flush()
                while True:
                    event = self._messages.get(timeout=max(0, end - time.monotonic()))
                    if event is None or event.get("lost"):
                        detail = event.get("detail", "") if event else ""
                        raise ConnectionLost("The Colab connection was interrupted." + (" " + detail if detail else ""))
                    if "stdout" in event:
                        yield event["stdout"]
                    if event.get("error"):
                        raise RuntimeError("A command failed in the Colab kernel.")
                    if event.get("done"):
                        return
            except (Empty, OSError, GeneratorExit) as exc:
                self.close()
                if isinstance(exc, (ConnectionLost, GeneratorExit)):
                    raise
                raise ConnectionLost("The Colab kernel did not return an execution receipt.") from None

    def execute(self, code, timeout=15):
        return "".join(self.stream(code, timeout))


def _serve(name):
    from colab_cli.runtime import ColabRuntime

    pipe = sys.stdout

    def send(**event):
        print(json.dumps(event), file=pipe, flush=True)

    def output(message):
        row = message["content"]
        if message["msg_type"] == "stream" and row["name"] == "stdout":
            send(stdout=row["text"])

    runtime = None
    # Third-party diagnostics must never be included in protocol responses.
    with redirect_stdout(sys.stderr):
        try:
            state = _state()
            for line in sys.stdin:
                req = json.loads(line)
                # The CLI refreshes near expiry with a locked read/write store.
                # A renewed token takes effect on the next short execution.
                session = state.get_session(name, ignore_missing_session=True)
                if session is None:
                    send(lost=True, detail="The Colab assignment is unavailable.")
                    break
                if runtime is None or (runtime.url, runtime.token) != (session.url, session.token):
                    if runtime is not None:
                        runtime.stop()

                    def remember_kernel(kernel_id):
                        session.kernel_id = kernel_id
                        state.store.add(session)

                    runtime = ColabRuntime(session.url, session.token, kernel_id=session.kernel_id,
                                           on_kernel_started=remember_kernel)
                reply = runtime.kernel_client.execute_interactive(
                    req["code"], allow_stdin=False, store_history=False,
                    timeout=req["timeout"], output_hook=output,
                )
                status = (reply or {}).get("content", {}).get("status")
                # Kernel execution errors leave the connection usable.
                if status == "ok":
                    send(done=True)
                elif status in ("error", "abort"):
                    send(error=True)
                else:
                    send(lost=True)
                    break
        except Exception:
            send(lost=True)
        finally:
            if runtime is not None:
                runtime.stop()


def _serve_resources(name):
    """Read the same VM counters Colab's resource panel reads."""
    import requests
    state = _state()
    with requests.Session() as client:
        for line in sys.stdin:
            try:
                session = state.get_session(name, ignore_missing_session=True)
                if session is None:
                    raise ConnectionLost("Assignment missing")
                req = json.loads(line)
                limit = req['timeout']
                headers = {'X-Colab-Runtime-Proxy-Token': session.token, 'X-Colab-Client-Agent': 'colab-cli',
                           'Authorization': 'Bearer ' + session.token}
                root = session.url.rstrip('/')
                reply = client.get(
                    root + '/api/colab/resources', headers=headers,
                    timeout=min(limit, 5), allow_redirects=False,
                )
                if reply.status_code != 200:
                    print(json.dumps({"lost": True, "detail": f"Colab resource endpoint returned HTTP {reply.status_code}."}), flush=True)
                    break
                stats = json.loads(reply.text.removeprefix(")]}'\n"))
                if req.get('code') == 'notebook':
                    kernels = client.get(root + '/api/kernels', headers=headers, timeout=min(limit, 5), allow_redirects=False)
                    if kernels.ok:
                        stats['notebook_busy'] = any(row.get('execution_state') == 'busy' for row in kernels.json())
                print(json.dumps({"stdout": json.dumps(stats)}), flush=True)
                print('{"done":true}', flush=True)
            except Exception as exc:
                print(json.dumps({"lost": True, "detail": "Resource counters: " + type(exc).__name__ + "."}), flush=True)
                break


def _serve_billing():
    state = _state()
    pipe = sys.stdout
    with redirect_stdout(sys.stderr):
        for line in sys.stdin:
            try:
                value = state.client.get_consumption_user_info()
                stats = [value.paid_compute_units_balance, value.consumption_rate_hourly, value.assignments_count]
                print(json.dumps({"stdout": json.dumps(stats)}), file=pipe, flush=True)
                print('{"done":true}', file=pipe, flush=True)
            except Exception:
                print('{"lost":true}', file=pipe, flush=True)
                break


if __name__ == "__main__":
    logging.disable(logging.CRITICAL)
    mode, *args = sys.argv[1:]
    from colab_cli import auth
    if mode != 'login' and hasattr(auth, '_run_remote_flow'):
        auth._run_remote_flow = _no_interactive_auth
    if mode == "cli":
        from colab_cli import cli
        # Disable diagnostics at the boundary. This also protects installations
        # of CLI 0.7.5, whose DEBUG logger records authorization headers.
        cli.setup_logging = lambda *_: None
        cli.auto_update.run_background_check = lambda: None
        config = os.environ.get('BISTRO_COLAB_CONFIG')
        _configure_history(cli.state)
        provider = _saved_auth()
        sys.argv = ['colab', *(['--config', config] if config else []),
                    *(['--auth', provider.value] if provider else []), *args]
        cli.main()
    elif mode == 'control':
        try:
            with redirect_stdout(sys.stderr):
                result = _control(*args)
            print(json.dumps(result, allow_nan=False))
        except Exception as exc:
            response = getattr(exc, 'response', None)
            status = getattr(response, 'status_code', None)
            reason = 'capacity' if type(exc).__name__ == 'TooManyAssignmentsError' else None
            print(json.dumps({'status': status if isinstance(status, int) else None, 'reason': reason,
                              'kind': type(exc).__name__}))
            sys.exit(1)
    elif mode == 'login':
        try:
            _login()
        except Exception:
            sys.exit(1)
    elif mode == "kernel":
        _serve(*args)
    elif mode == "resources":
        _serve_resources(*args)
    elif mode == "billing":
        _serve_billing()
