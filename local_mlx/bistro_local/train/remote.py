"""Remote training on explicitly budgeted sessions: RunPod pods (runpodctl + SSH) and Google Colab VMs (the colab CLI).

A remote run ships a small bundle (Bistro's trainer, the training core, the job's spec and any local data), installs
the requested task's missing libraries, runs `python -m bistro_local.train run job` there, and streams its NDJSON
events back into the local job folder, so ATELIER, agents and the terminal follow it exactly like a local run. The
adapter comes back into the adapters folder. Both CLIs use the sign-ins already on this machine; no key passes
through the page.

Session lifecycle and spending limits live in compute_remote. A job claims exactly
one ready session, releases its claim on every exit, and leaves the machine ready
until the person stops it or its deadline expires. No job silently provisions a GPU.
"""
from __future__ import annotations

import io
import json
import os
import re
import shlex
import shutil
import subprocess
import tarfile
import threading
import time
from pathlib import Path

from .. import paths

SRC = Path(__file__).resolve().parents[2]          # local_mlx/
REPO = next((p for p in Path(__file__).resolve().parents if (p / "bistro" / "__init__.py").is_file()), SRC.parent)   # holds bistro/
# RunPod's official PyTorch template: hosts keep its image cached (a custom image tag can wait >7 min for a pull)
RUNPOD_TEMPLATE = "runpod-torch-v280"
_STOP: set[str] = set()


# ── what is available ─────────────────────────────────────────────────────────────────────────────────────────────
def targets(refresh: bool = False) -> list[dict]:
    """Only explicitly started, budgeted sessions can be offered to the trainer."""
    from ..compute_remote import active_targets
    return active_targets()


# ── job folder bookkeeping (the same records as a local run) ─────────────────────────────────────────────────────
def _record(d: Path, ev: dict) -> None:
    with (d / "events.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps(ev, ensure_ascii=False) + "\n")
    k = ev.get("kind")
    if k in ("phase", "done", "error", "stopped", "artifact", "cuda_opt"):
        st = json.loads((d / "status.json").read_text()) if (d / "status.json").exists() else {}
        if k == "phase":
            st.update(state="running", phase=ev.get("phase"))
        elif k == "artifact":
            if ev.get('role') == 'merged': st['merged'] = ev.get('path')
            else: st["artifact"] = ev.get("path")
        elif k == "cuda_opt":
            st["cuda_opt"] = ev
        else:
            st["state"] = k
            if k == "error":
                st["error"] = ev.get("text")
        st["updated"] = time.time()
        (d / "status.json").write_text(json.dumps(st))


def _note(d: Path, phase: str, text: str) -> None:
    _record(d, {"t": 0, "kind": "phase", "phase": phase, "text": text})


def _log(d: Path, text: str) -> None:
    _record(d, {"t": 0, "kind": "log", "text": text})


def _set(d: Path, **kw) -> None:
    st = json.loads((d / "status.json").read_text()) if (d / "status.json").exists() else {}
    st.update(kw, updated=time.time())
    (d / "status.json").write_text(json.dumps(st))


def _set_remote(d: Path, **patch) -> None:
    st = json.loads((d / "status.json").read_text()) if (d / "status.json").exists() else {}
    cur = dict(st.get("remote") or {})
    cur.update(patch)
    st["remote"] = cur
    st["updated"] = time.time()
    (d / "status.json").write_text(json.dumps(st))


def _session_accounting(sess: dict, spec: dict, started_at: float, now: float | None = None) -> dict:
    from .. import compute_remote as C
    t = time.time() if now is None else now
    track = C._track_units(sess)
    units = C._estimated_units(sess, t) if track else None
    price = sess.get("unit_price") or (C.DEFAULT_COLAB_USD_PER_UNIT if track else 0.0)
    cost_usd = round(float(units * price if units is not None else C._cost(sess, t)), 4)
    if sess.get("provider") == "runpod":
        cost_basis = "Estimated from elapsed time and the quoted GPU and scratch rate"
    elif track:
        cost_basis = f"Live compute units from Colab balance and rate, priced at ${price:.2f}/unit"
    else:
        cost_basis = "Free Colab tier (0 paid compute units)"
    return {
        "kind": sess.get("provider", ""),
        "session_id": sess.get("id", ""),
        "name": sess.get("name", ""),
        "gpu": (sess.get("hardware") or {}).get("gpu") or sess.get("accelerator") or sess.get("device", ""),
        "started_at": round(started_at, 2),
        "elapsed_s": round(max(0.0, t - started_at), 1),
        "seconds_left": max(0, int(float(sess.get("deadline", t)) - t)),
        "cost_usd": cost_usd,
        "units": round(float(units), 4) if units is not None else None,
        "unit_cap": sess.get("unit_cap") or 0,
        "cost_basis": cost_basis,
        "cuda_train_backend": spec.get("cuda_train_backend") or "auto",
    }


# ── the bundle ────────────────────────────────────────────────────────────────────────────────────────────────────
def bundle(d: Path, spec: dict) -> tuple[Path, dict]:
    """A .tgz with the trainer code, the job (spec rewritten for the remote paths) and local data files."""
    s = dict(spec)
    files: list[tuple[Path, str]] = []
    src = Path(str(s.get("data") or "")).expanduser()
    if s.get("data") and src.exists():
        if src.is_file():
            files.append((src, f"job/data_src/{src.name}"))
            s["data"] = f"__JOB__/data_src/{src.name}"
        else:
            for f in src.rglob("*"):
                if f.is_file() and not f.name.startswith("._"):
                    files.append((f, f"job/data_src/{src.name}/{f.relative_to(src)}"))
            s["data"] = f"__JOB__/data_src/{src.name}"
    if s.get('model_id') and '/' in str(s['model_id']) and not Path(str(s['model_id'])).exists():
        s['model'] = s['model_id']
    m = Path(str(s.get("model") or "")).expanduser()
    if s.get("model") and m.exists():
        raise ValueError("A remote run needs a Hub model id; this model is a folder on this machine. "
                         "Push it to the Hub (private is fine) or choose a Hub model.")
    for k in ("reward_file",):
        p = Path(str(s.get(k) or "")).expanduser()
        if s.get(k) and p.is_file():
            files.append((p, f"job/{k}/{p.name}"))
            s[k] = f"__JOB__/{k}/{p.name}"
    for k in ("reference", "judge", "template_repo", "resume"):
        v = s.get(k)
        if v and Path(str(v)).expanduser().exists():
            raise ValueError(f"Remote {k} needs a Hub id; local checkpoints must be uploaded first.")
    s["output_dir"] = "__JOB__/out"
    s["framework"], s["device"] = "torch", spec.get("_remote_device", "cpu" if spec.get("target") == "colab:cpu" else "cuda")
    # A remote child is an ordinary local CUDA/CPU trainer on that machine.
    s["target"] = f"torch:{s['device']}"
    # Preserve requested finish/upload behavior. Remote output paths are
    # translated back after retrieval; low-space consent is rechecked there.
    
    for k in list(s):
        if k.startswith('_') or k.lower() in ('legacy_kwargs', 'mlx_prepared_data', 'hf_token', 'token', 'api_key', 'runpod_api_key', 'openrouter_api_key'):
            s.pop(k, None)
    out = d / "bundle.tgz"
    skip = re.compile(r"(__pycache__|\.pyc$|/\._)")
    with tarfile.open(out, "w:gz") as tar:
        for f in (REPO / "bistro").rglob("*"):
            if f.is_file() and not skip.search(str(f)) and "/ui/" not in str(f.relative_to(REPO)):
                tar.add(f, arcname=f"code/{f.relative_to(REPO)}")
        bl = SRC / "bistro_local"
        # Ship the portable Python dependency closure, never runtime state,
        # web assets, credentials, environment files or machine-local settings.
        for f in bl.rglob("*.py"):
            rel = f.relative_to(bl)
            if any(x in ("__pycache__", "web", "ui") for x in rel.parts):
                continue
            tar.add(f, arcname=f"code/bistro_local/{rel}")
        for f in (bl / "train").glob('*.json'):
            tar.add(f, arcname=f"code/bistro_local/train/{f.name}")
        # bistro/__init__ imports bistro.ui lazily in places; ship an empty ui package so imports resolve
        info = tarfile.TarInfo("code/bistro/ui/__init__.py")
        info.size = 0
        tar.addfile(info, io.BytesIO(b""))
        raw = json.dumps(s).encode()
        info = tarfile.TarInfo("job/spec.json")
        info.size = len(raw)
        tar.addfile(info, io.BytesIO(raw))
        from ..remote_env import training_requirements
        req = json.dumps(training_requirements(s)).encode()
        info = tarfile.TarInfo("floors.json")
        info.size = len(req)
        tar.addfile(info, io.BytesIO(req))
        for f, arc in files:
            tar.add(f, arcname=arc)
    return out, s


SETUP = r"""set -e
export HF_XET_HIGH_PERFORMANCE=1
export TOKENIZERS_PARALLELISM=false
mkdir -p "$B" && tar xzf "$B/../bundle.tgz" -C "$B"
cd "$B"
python - <<'PY'
import json, os
p = "job/spec.json"; s = json.load(open(p)); root = os.path.abspath("job")
s = json.loads(json.dumps(s).replace("__JOB__", root)); json.dump(s, open(p, "w"))
PY
# a throwaway machine: pip may write into the image's Python (Ubuntu 24.04 marks it externally managed). The image's
# Python and CUDA torch stay; remote_env installs only what it lacks. Its notes go to stderr, the job's stdout is NDJSON.
python -B code/bistro_local/remote_env.py floors.json 1>&2
"""


def _run_lines(cmd, d: Path, stdin: str = "", job_id: str = "", on_line=None) -> int:
    """Run a command, feeding NDJSON lines into the job record and others into the log."""
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    if stdin:
        p.stdin.write(stdin)
    p.stdin.close()
    for line in p.stdout:
        line = line.rstrip("\n")
        if job_id in _STOP and on_line:
            on_line("__stop__")
        if line.startswith('{"t"'):
            try:
                ev = json.loads(line)
                if on_line:
                    on_line(ev)
                if ev.get("kind") not in ("done", "error", "stopped", "artifact"):   # the end is recorded locally
                    _record(d, ev)
                continue
            except ValueError:
                pass
        if line.strip():
            _log(d, line[-2000:])
    return p.wait()


# ── RunPod ────────────────────────────────────────────────────────────────────────────────────────────────────────
def _rp(*args, timeout=900) -> dict:
    from ..compute_remote import _rp as call
    return call(*args, timeout=timeout)


def _ssh_target(pod_id: str) -> tuple[list[str], str]:
    # `pod get` reports the container and its SSH address first; `ssh info` and `pod list` lag behind it by minutes
    got = _rp("pod", "get", pod_id, timeout=60)
    ssh = got.get("ssh") or {}
    if got.get("runtimeStatus") == "running" and ssh.get("ssh_command"):
        text = json.dumps({"cmd": ssh["ssh_command"]})
    else:
        try:
            text = json.dumps(_rp("ssh", "info", pod_id, timeout=60))
        except RuntimeError as e:
            raise RuntimeError(f"pod not ready: {e}") from e
    hm = re.search(r"([A-Za-z0-9_-]+)@(\d{1,3}(?:\.\d{1,3}){3}|[\w.-]+\.[a-z]{2,})", text)
    pm = re.search(r"-p\s+(\d+)", text) or re.search(r'"port"\s*:\s*"?(\d+)', text)
    km = re.search(r"-i\s+([^\s\"]+)", text) or re.search(r'"(?:key|key_path|identity)"\s*:\s*"([^"]+)"', text)
    if not (hm and pm):
        raise RuntimeError(f"No SSH address for pod {pod_id} yet: {text[:300]}")
    user, host, port, key = hm.group(1), hm.group(2), pm.group(1), km.group(1) if km else None
    base = ["-p", port, "-o", "StrictHostKeyChecking=accept-new", "-o", "ServerAliveInterval=30",
            "-o", f"UserKnownHostsFile={paths.SETTINGS_DIR / 'runpod_known_hosts'}"]
    if key:
        base += ["-i", os.path.expanduser(key)]
    return base, f"{user}@{host}"


def _runpod(d: Path, spec: dict, tgz: Path, rspec: dict) -> None:
    from .. import compute_remote as C
    sess = spec['_remote_session']
    pod = sess['resource']
    ssh, host = _ssh_target(pod)
    limit = max(1, int(sess['deadline'] - time.time()) - 5)
    _set_remote(d, kind="runpod", pod=pod, session_id=sess['id'], price_hr=sess['price_hr'])
    _note(d, "uploading", "Sending the trainer and the job")
    run_sh = d / "run.sh"
    run_sh.write_text("read -r HF_TOKEN; export HF_TOKEN; [ -n \"$HF_TOKEN\" ] || unset HF_TOKEN\n"
                      "export B=/root/b; rm -rf /root/b\n" + SETUP +
                      f"cd $B/code && PYTHONPATH=$B/code timeout {limit}s python -m bistro_local.train run $B/job </dev/null\n")
    scp = ["scp", *[("-P" if x == "-p" else x) for x in ssh]]
    C._command([*scp, str(tgz), str(run_sh), f"{host}:/root/"], timeout=300)
    end: dict = {}
    def seen(ev):
        if ev == "__stop__":
            _cancel(sess)
            return
        _collect_end(d, end, ev)
    rc = _run_lines(["ssh", *ssh, host, "bash /root/run.sh"], d, stdin=_token() + "\n", job_id=d.name, on_line=seen)
    for artifact in end.pop('artifacts', {}).values():
        art = artifact['path']
        _validate_artifact(art, '/root/b/job/')
        _note(d, 'downloading', 'Bringing ' + artifact.get('role', 'adapter') + ' back')
        local = _artifact_dir(spec, artifact.get('role', 'adapter'))
        C._command([*scp, '-r', f'{host}:{art}/.', str(local)], timeout=300)
        _received(d, spec, artifact, local)
    end.pop('selected_checkpoint', None)
    _record(d, {'t': 0, 'kind': 'stopped', 'text': 'Remote run stopped'} if d.name in _STOP else
            end if end.get('kind') else {'t': 0, 'kind': 'error', 'text': f'Remote trainer exited without a result (exit {rc})'})


def _validate_artifact(art, prefix):
    if not str(art).startswith(prefix) or '..' in Path(str(art)).parts:
        raise ValueError('The remote artifact path is outside this job.')


def _collect_end(d, end, ev):
    k = ev.get('kind')
    if k in ('done', 'error', 'stopped'): end.update(ev)
    elif k == 'artifact': end.setdefault('artifacts', {})[ev.get('role', 'adapter')] = ev
    elif k == 'selected_checkpoint': end['selected_checkpoint'] = ev
    elif k == 'merge_pending':
        from ..statefiles import write
        write(d / 'merge-result.json', {'state': 'needs_confirmation', 'space': ev.get('space'), 'remote': True})
    elif k == 'warning' and str(ev.get('text', '')).startswith('Training saved; output preparation failed'):
        from ..statefiles import write
        write(d / 'merge-result.json', {'state': 'error', 'error': ev['text'], 'remote': True})


def _received(d, spec, artifact, local):
    from ..statefiles import write
    paths.clean_appledouble(local)
    event = {**artifact, 'path': str(local)}
    _record(d, event)
    if artifact.get('role') == 'merged':
        write(d / 'merge-result.json', {'state': 'ready', 'path': str(local), 'precision': artifact.get('precision'),
              'recommendation': artifact.get('recommendation'), 'remote': True,
              'name': str(spec.get('model_id') or spec['model']).rstrip('/').split('/')[-1] + ' + ' + spec['name']})


def _artifact_dir(spec, role='adapter'):
    name = str(spec.get('name') or 'remote-adapter')
    if Path(name).name != name or name in ('.', '..'):
        raise ValueError('Choose an adapter name without path separators.')
    parent = paths.EXPORTS if role == 'merged' else paths.ADAPTERS
    local = parent / (name + ('-merged' if role == 'merged' else ''))
    if local.exists():
        local = parent / (local.name + '-' + str(time.time_ns()))
    local.mkdir(parents=True)
    return local


def _cancel(sess):
    from .. import compute_remote as C
    if sess['provider'] == 'colab':
        C.colab_exec(sess['resource'],
                     "import subprocess\n"
                     "for pat in ('bistro_local.train run', 'remote_env.py floors.json', '/content/run.sh'):\n"
                     " subprocess.run(['pkill', '-TERM', '-f', pat])\n")
    else:
        ssh, host = _ssh_target(sess['resource'])
        # pkill returns 1 if the trainer already exited, which is harmless.
        subprocess.run(['ssh', *ssh, host, "pkill -TERM -f '[b]istro_local.train run' || pkill -TERM -f '[r]emote_env.py floors.json' || true"],
                       capture_output=True, timeout=30)


def _token() -> str:
    tok = os.environ.get("HF_TOKEN", "")
    if not tok:
        try:
            from .. import account
            account.apply()
            tok = os.environ.get("HF_TOKEN", "")
        except Exception:
            tok = ""
    return tok


# ── Colab ─────────────────────────────────────────────────────────────────────────────────────────────────────────
POLL = """import json, os
p = '/content/b/job/events.jsonl'
d = open(p, 'rb').read()[{off}:] if os.path.exists(p) else b''
d = d[:d.rfind(b'\\n') + 1]
lg = open('/content/run.log', 'rb').read()[{loff}:] if os.path.exists('/content/run.log') else b''
print(d.decode('utf-8', 'replace'), end='')
ex = open('/content/exit').read().strip() if os.path.exists('/content/exit') else ''
print('BISTRO_POLL ' + json.dumps({{'n': len(d), 'ln': len(lg), 'exit': ex,
      'log': lg.decode('utf-8', 'replace')[-4000:] if not d else ''}}))
"""


def _cx(d: Path, link, code: str, tries: int = 3, env: bool = False):
    from ..colab_transport import ConnectionLost
    if env and (token := _token()):
        # The private pipe and the no-history kernel call carry the job environment.
        # Restore the kernel's environment once the detached trainer inherits it.
        code = ("import os\n_bistro_previous_token = os.environ.get('HF_TOKEN')\n"
                f"try:\n os.environ['HF_TOKEN'] = {token!r}\n exec({code!r})\n"
                "finally:\n if _bistro_previous_token is None: os.environ.pop('HF_TOKEN', None)\n"
                " else: os.environ['HF_TOKEN'] = _bistro_previous_token\n del _bistro_previous_token\n")
    for i in range(tries):
        try:
            return link.execute(code)
        except (ConnectionLost, RuntimeError):
            if i + 1 == tries:
                _log(d, 'Colab execution is unreachable; use Stop machine if it remains unavailable.')
                return None
            time.sleep(1 + i)


def _colab_artifact(d, link, name, art, local, *, deadline=None):
    from hashlib import file_digest
    from tempfile import TemporaryDirectory
    from ..compute_remote import _colab_control, _command

    archive = '/content/bistro-artifact-' + d.name + '-' + local.name + '.tar'
    header = f'from pathlib import Path\np=Path({archive!r})\n'
    pack = f"""import hashlib, json, os, subprocess, sys
from pathlib import Path
p=Path(sys.argv[1])
status=p.with_suffix('.result')
try:
    subprocess.run(['tar', 'cf', str(p), '-C', {str(Path(art).parent)!r}, {Path(art).name!r}], check=True)
    with p.open('rb') as stream:
        result=[p.stat().st_size, hashlib.file_digest(stream, 'sha256').hexdigest()]
except Exception:
    result=None
staged=status.with_suffix('.tmp')
staged.write_text(json.dumps(result))
os.replace(staged, status)
"""
    _cx(d, link, header + f"""import subprocess, sys
marker=p.with_suffix('.packing')
if not marker.exists():
    subprocess.Popen([sys.executable, '-B', '-c', {pack!r}, str(p)], stdin=subprocess.DEVNULL,
                     stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
    marker.touch()
""")
    marker = 'BISTRO_ARCHIVE '
    wait_until = min(deadline or float('inf'), time.time() + 180)
    row = None
    while time.time() < wait_until:
        receipt = _cx(d, link, header + "r=p.with_suffix('.result')\nif r.exists(): print('BISTRO_ARCHIVE '+r.read_text())", tries=1)
        result = next((line[len(marker):] for line in (receipt or '').splitlines() if line.startswith(marker)), None)
        if result is not None:
            row = json.loads(result)
            break
        time.sleep(.8)
    if not row:
        raise RuntimeError('The Colab worker did not finish packing the artifact.')
    size, digest = row
    tmp = d / 'out.tgz'

    def complete():
        if not tmp.exists() or tmp.stat().st_size != size:
            return False
        with tmp.open('rb') as stream:
            return file_digest(stream, 'sha256').hexdigest() == digest

    try:
        try:
            _colab_control('download', name, archive, str(tmp), timeout=180)
        except (OSError, RuntimeError, subprocess.SubprocessError):
            pass
        if not complete():
            # The single-response Contents download can truncate large files.
            # Read bounded pieces and verify the complete archive before extraction.
            piece = archive + '.part'
            chunk = 4 << 20
            part = d / 'out.part'
            with tmp.open('wb') as out:
                for offset in range(0, size, chunk):
                    amount = min(chunk, size - offset)
                    made = _cx(d, link, header + f"""with p.open('rb') as stream:
    stream.seek({offset})
    Path({piece!r}).write_bytes(stream.read({amount}))
print('BISTRO_PIECE_READY')
""")
                    if 'BISTRO_PIECE_READY' not in (made or ''):
                        raise RuntimeError('The Colab artifact transfer stopped before all pieces were ready.')
                    for _ in range(2):
                        part.unlink(missing_ok=True)
                        try:
                            _command(['colab', 'download', '-s', name, piece, str(part)], timeout=30)
                        except (OSError, RuntimeError, subprocess.SubprocessError):
                            continue
                        if part.is_file() and part.stat().st_size == amount:
                            break
                    else:
                        raise RuntimeError('A Colab artifact piece was incomplete.')
                    with part.open('rb') as inp:
                        shutil.copyfileobj(inp, out)
            if not complete():
                raise RuntimeError('The Colab artifact did not match its source checksum.')
        with TemporaryDirectory(prefix='.colab-artifact-', dir=local.parent) as staged:
            with tarfile.open(tmp) as tar:
                tar.extractall(staged, filter='data')
            root = Path(staged) / Path(art).name
            root.replace(local)
        _cx(d, link, header + "for f in (p,p.with_name(p.name+'.part'),p.with_suffix('.result'),p.with_suffix('.packing')): f.unlink(missing_ok=True)", tries=1)
    except Exception:
        if local.exists() and not any(local.iterdir()):
            local.rmdir()
        raise
    finally:
        tmp.unlink(missing_ok=True)
        (d / 'out.part').unlink(missing_ok=True)


def _colab(d: Path, spec: dict, tgz: Path, rspec: dict) -> None:
    from ..colab_transport import KernelLink

    sess = spec['_remote_session']
    name = sess['resource']
    link = KernelLink(name)
    limit = max(1, int(sess['deadline'] - time.time()) - 5)
    try:
        _set_remote(d, kind="colab", session=name, session_id=sess['id'])
        _note(d, "uploading", "Sending the trainer and the job")
        from ..compute_remote import _command
        _command(["colab", "upload", "-s", name, str(tgz), "/content/bundle.tgz"], timeout=300)
        # The run is detached on the VM and read back with short polls: one long `colab exec` dies when its
        # connection drops ("Connection was lost"), a short one is simply tried again
        script = ("rm -rf /content/b; rm -f /content/exit /content/run.log\nexport B=/content/b\n" + SETUP +
                  f"cd $B/code && PYTHONPATH=$B/code timeout {limit}s python -m bistro_local.train run $B/job\n")
        marker = '/content/bistro-launch-' + re.sub(r'[^A-Za-z0-9_-]', '-', d.name)
        launch_code = ("import subprocess, os\n" + f"marker = {marker!r}\n" +
            "if not os.path.exists(marker):\n" +
            f" script = {script!r}\n" +
            " open('/content/run.sh', 'w').write(script)\n" +
            " proc = subprocess.Popen(['bash', '-c', 'bash /content/run.sh > /content/run.log 2>&1; echo $? > /content/exit'], start_new_session=True)\n" +
            " open(marker, 'w').write(str(proc.pid))\n" +
            "print('BISTRO_STARTED')")
        launched = _cx(d, link, launch_code, env=True)
        if not launched or 'BISTRO_STARTED' not in launched:
            raise RuntimeError('Could not start the remote trainer.')
        _note(d, "setup", "Checking the libraries this run needs")
        end: dict = {}
        off = loff = 0
        t_end = sess["deadline"]
        stopping = False
        while time.time() < t_end:
            time.sleep(5)
            if d.name in _STOP and not stopping:
                stopping = True
                _cx(d, link, "import subprocess\nsubprocess.run(['pkill', '-TERM', '-f', 'bistro_local.train run'])")
            got = _cx(d, link, POLL.format(off=off, loff=loff), tries=4)
            if got is None:
                continue
            info = {}
            for line in got.splitlines():
                if line.startswith("BISTRO_POLL "):
                    info = json.loads(line[12:])
                elif line.startswith("{"):
                    try:
                        ev = json.loads(line)
                    except ValueError:
                        continue
                    if ev.get("kind") not in ("done", "error", "stopped", "artifact"):   # the end is recorded locally
                        _record(d, ev)
                    _collect_end(d, end, ev)
            off += info.get("n", 0)
            loff += info.get("ln", 0)
            for ln in (info.get("log") or "").splitlines()[-40:]:
                if ln.strip():
                    _log(d, ln[-300:])
            if info.get("exit") not in (None, ""):
                break
        for artifact in end.pop('artifacts', {}).values():
            _note(d, "downloading", "Bringing " + artifact.get('role', 'adapter') + " back")
            art = str(artifact['path']).rstrip("/")
            _validate_artifact(art, '/content/b/job/')
            local = _artifact_dir(spec, artifact.get('role', 'adapter'))
            _colab_artifact(d, link, name, art, local, deadline=sess['deadline'])
            _received(d, spec, artifact, local)
            if end.get('kind') == 'done':
                end['text'] = f'Adapter in {local}'
        end.pop('selected_checkpoint', None)
        _record(d, {"t": 0, "kind": "stopped", "text": "Remote run stopped"} if d.name in _STOP else end if end.get("kind") else {"t": 0, "kind": "error", "text": "The Colab run ended without a result"})
    except Exception as e:
        _record(d, {"t": 0, "kind": "error", "text": f"{type(e).__name__}: {e}"})
    finally:
        link.close()


_ACTIVE: dict[str, dict] = {}


def _unload_inference_on_session(d: Path, target: str) -> None:
    """Free GPU VRAM held by chat inference on the target session without stopping the VM."""
    if ':session/' not in str(target or ''):
        return
    sid = str(target).split(':session/', 1)[1]
    from .. import compute_remote as C
    try:
        cur = C._get(sid)
    except ValueError:
        return
    needs_unload = cur.get('job') == 'inference-' + sid
    if not needs_unload:
        try:
            from ..lean.state import read
            eng = read(['engine']).get('topics', {}).get('engine') or {}
            needs_unload = (eng.get('remote') or {}).get('session_id') == sid
        except Exception:
            pass
    if not needs_unload:
        return
    _note(d, 'setup', 'Unloading the chat model on the remote GPU before training')
    try:
        from ..ui_host import CLIENT
        for _ in CLIENT.rpc('engine.unload', {}):
            pass
    except Exception as exc:
        _log(d, f'Could not unload chat model before training ({exc}); continuing')


def run_job(d: Path) -> None:
    from .. import compute_remote as C
    spec = json.loads((d / 'spec.json').read_text())
    tgz, sess, launched = None, None, False
    started_at = time.time()
    try:
        if d.name in _STOP:
            _record(d, {'t': 0, 'kind': 'stopped', 'text': 'Stopped before the remote run started'})
            return
        _unload_inference_on_session(d, spec.get('target', ''))
        sess = C.acquire_for_job(spec, d.name)
        _ACTIVE[d.name] = sess
        spec['_remote_session'] = sess
        spec['_remote_device'] = sess.get('device', 'cuda')
        _set(d, state='provisioning', remote=_session_accounting(sess, spec, started_at, started_at))
        with C.colab_activity(sess):
            tgz, rspec = bundle(d, spec)
            _log(d, f'bundle {tgz.stat().st_size / 1e6:.1f} MB · PyTorch {rspec["device"]}')
            launched = True
            (_runpod if sess['provider'] == 'runpod' else _colab)(d, spec, tgz, rspec)
    except Exception as exc:
        _record(d, {'t': 0, 'kind': 'stopped' if d.name in _STOP else 'error', 'text': str(exc)})
    finally:
        if tgz: tgz.unlink(missing_ok=True)
        _ACTIVE.pop(d.name, None)
        _STOP.discard(d.name)
        if sess:
            try:
                latest_sess = C._get(sess['id'])
                _set_remote(d, **_session_accounting(latest_sess, spec, started_at))
            except Exception:
                _set_remote(d, elapsed_s=round(max(0.0, time.time() - started_at), 1))
            status = json.loads((d / 'status.json').read_text())
            # Release the training claim while keeping the Compute session alive for further runs or chat.
            C.release_job(sess['id'], d.name)
            if status.get('artifact') and status.get('state') in ('done', 'stopped'):
                try:
                    from .jobs import _finish
                    _finish(d)
                except Exception as exc:
                    _log(d, 'Adapter retrieval finished; local registration needs attention: ' + str(exc))
        try:
            from ..lean.state import publish
            from .jobs import listing
            publish('jobs', listing(40))
        except Exception: pass


def stop_job(d: Path) -> None:
    _STOP.add(d.name)
    _set(d, state='stopping')
    sess = _ACTIVE.get(d.name)
    if sess:
        # Cancel the remote trainer process without releasing the Compute machine.
        def cancel():
            try:
                _cancel(sess)
            except Exception as exc:
                _log(d, f'Could not signal the remote trainer to stop ({exc}).')
        threading.Thread(target=cancel, daemon=True, name='remote-stop').start()
