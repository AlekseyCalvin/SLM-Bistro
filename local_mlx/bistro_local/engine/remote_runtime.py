"""Adapter between Menu inference and an explicitly started Compute session."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import base64
import json
from pathlib import Path
import shlex
import subprocess
import tarfile
import tempfile
import time
import uuid

from .. import compute_remote, progress
from ..rpc import RpcError

_PREFIX = "BISTRO_INFERENCE "
_KEYS = frozenset(("load", "generate", "tokens"))


def _bundle(path):
    from ..train.remote import REPO, SRC

    with tarfile.open(path, "w:gz") as archive:
        for source, target in ((REPO / "bistro", "bistro"), (SRC / "bistro_local", "bistro_local")):
            for file in source.rglob("*.py"):
                rel = file.relative_to(source)
                if not file.is_symlink() and not any(part.startswith(".") or part in ("__pycache__", "web") for part in rel.parts):
                    archive.add(file, str(Path(target) / rel), recursive=False)
        # Some settings and fallback model recipes are static package data.
        for file in (SRC / "bistro_local" / "train").glob("*.json"):
            archive.add(file, str(Path("bistro_local/train") / file.name), recursive=False)
        # The floors the app's code needs; the machine keeps its image and installs only what is missing or older.
        import io
        from ..remote_env import floors
        raw = floors().encode()
        info = tarfile.TarInfo("floors.json")
        info.size = len(raw)
        archive.addfile(info, io.BytesIO(raw))


class Transport:
    def __init__(self, session):
        self.session = session
        self.sid = session["id"]
        self.colab = session["provider"] == "colab"
        self.resource = session["resource"]
        self.root = Path("/content" if self.colab else "/tmp") / f"bistro-inference-{self.sid}"
        self.deadline = session["deadline"]
        self.job = "inference-" + self.sid
        self.closed = False
        if not self.colab:
            from ..train.remote import _ssh_target
            flags, host = _ssh_target(self.resource)
            self.ssh = ["ssh", *flags, "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", host]

    def poll(self, snippet, timeout=90):
        """A read that may be repeated: a slow round trip (the machine busy installing, a slow kernel attach)
        is retried until the session deadline instead of failing the load."""
        while True:
            try:
                return self.execute(snippet, timeout=timeout)
            except subprocess.TimeoutExpired:
                if time.time() >= self.deadline:
                    raise TimeoutError("The Compute session reached its inference deadline")
                progress.activity("remote", "Waiting on the Compute machine (a slow round trip; retrying)")

    def execute(self, snippet, timeout=90):
        # Snippets use only serialized request parameters. No session secrets go into their source.
        if time.time() >= self.deadline:
            raise TimeoutError("The Compute session reached its inference deadline")
        if self.colab:
            return compute_remote.colab_exec(self.resource, snippet, timeout=timeout)
        return compute_remote._command([*self.ssh, "python -"], timeout=timeout, stdin=snippet)

    def upload(self, file):
        if self.colab:
            compute_remote._command(["colab", "upload", "-s", self.resource, str(file),
                                     str(self.root / "code.tgz")], timeout=120)
        else:
            remote = shlex.quote(str(self.root / "code.tgz"))
            with file.open("rb") as inp:
                subprocess.run([*self.ssh, "cat > " + remote], stdin=inp, check=True, timeout=120,
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    def boot(self, stop):
        prefix = f"from pathlib import Path\np=Path({str(self.root)!r})\n"
        probe = self.poll(prefix + f"print({_PREFIX!r}+str((p/'ready').is_file()))")
        if _PREFIX + "True" in probe:
            return
        progress.activity("remote", "Preparing the inference worker on the Compute machine")
        self.poll(prefix + "p.mkdir(mode=0o700,parents=True,exist_ok=True)")
        with tempfile.TemporaryDirectory(prefix="bistro-inference-package-") as temp:
            file = Path(temp) / "code.tgz"
            _bundle(file)
            if stop is not None and stop.is_set():
                raise InterruptedError("Remote setup cancelled")
            self.upload(file)
        # The image's Python and CUDA torch stay as they are; remote_env installs only what the image lacks.
        from ..remote_env import INSTALL, PROBE
        setup = """set -eu
echo "Unpacking the code"
tar -xzf code.tgz
echo "Checking the image's libraries"
""" + INSTALL + """
export PYTHONPATH="$PWD" BISTRO_NO_MLX=1 BISTRO_SETTINGS_DIR="$PWD/settings" BISTRO_LOCAL_ROOT="$PWD/data"
export BISTRO_FAST_DIR="$PWD/fast" BISTRO_LLAMACPP_PORT=7888
echo "Starting the worker"
exec python -B -m bistro_local.engine.remote_worker "$PWD" "$1"
"""
        # The wrapper records the setup's exit status, so a failed install or a worker that dies at import is
        # reported with its log at once instead of being waited on until the session deadline.
        boot = prefix + f"""import subprocess
if not (p/'launched').exists():
    (p/'start.sh').write_text({setup!r})
    proc=subprocess.Popen(['bash','-c','bash start.sh "$0"; echo $? > exit_status',{str(self.deadline)!r}],
                          cwd=p,stdin=subprocess.DEVNULL,stdout=(p/'log.txt').open('a'),
                          stderr=subprocess.STDOUT,start_new_session=True)
    (p/'launched').write_text(str(proc.pid))
"""
        self.poll(boot)   # safe to repeat: the 'launched' marker starts the setup once
        state = prefix + PROBE + f"""import json, os
tail=''
if (p/'log.txt').is_file():
    with (p/'log.txt').open('rb') as r:
        r.seek(0,2); n=r.tell(); r.seek(max(0,n-6000)); tail=r.read().decode('utf-8','replace')
x=p/'exit_status'
alive=None
try:
    os.kill(int((p/'launched').read_text()), 0); alive=True
except (OSError, ValueError):
    alive=False
print({_PREFIX!r}+json.dumps(dict(ready=(p/'ready').is_file(),exit=x.read_text().strip() if x.is_file() else None,
                                  tail=tail,alive=alive,machine=_machine(str(p)))))
"""
        shown, lines = None, []
        while not (stop and stop.wait(.75)):
            try:
                raw = self.poll(state)
            except TimeoutError as exc:
                raise RpcError(str(exc) + " before its inference worker was ready",
                               "\n".join(lines[-25:]) or "The worker wrote no log.") from exc
            row = next((json.loads(x[len(_PREFIX):]) for x in raw.splitlines() if x.startswith(_PREFIX)), None)
            if row is None:
                raise OSError("The Compute machine did not report the inference worker's state")
            if row["ready"]:
                return
            lines = [x.strip() for x in row["tail"].replace("\r", "\n").splitlines() if x.strip()]
            if row["exit"] is not None:
                raise RpcError("The inference worker on the Compute machine stopped during setup "
                               f"(exit status {row['exit']})", "\n".join(lines[-25:]) or "Its log is empty.")
            if row.get("alive") is False:
                raise RpcError("The inference worker's setup on the Compute machine ended without a status",
                               "\n".join(lines[-25:]) or "Its log is empty.")
            now = " · ".join(x for x in (lines[-1][:140] if lines else "", row.get("machine") or "") if x)
            if now and now != shown:
                shown = now
                progress.activity("remote", "Compute machine: " + now)
            if stop is None:
                time.sleep(1)
        raise InterruptedError("Remote setup cancelled")

    def request(self, name, payload, stop=None):
        if name not in _KEYS or self.closed:
            raise ValueError("The Compute inference worker is disconnected")
        rid = uuid.uuid4().hex
        folder = str(self.root / rid)
        encoded = base64.b64encode(json.dumps(dict(name=name, payload=payload)).encode()).decode()
        prefix = f"from pathlib import Path\np=Path({folder!r})\n"
        launch = prefix + f"""import base64
p.mkdir(mode=0o700,exist_ok=True)
if not any((p/n).exists() for n in ('request.json','running.json','finished')):
    f=p/'pending.json'
    f.write_bytes(base64.b64decode({encoded!r}))
    f.replace(p/'request.json')
"""
        self.poll(launch)   # safe to repeat: a request already placed or taken is not written again
        cursor = 0
        finished = cancelled = False
        terminal = None
        has_terminal = False
        try:
            while not finished:
                if stop and stop.is_set() and not cancelled:
                    self.execute(prefix + "(p/'cancel').touch()")
                    cancelled = True
                poll = prefix + f"""import base64,json
f=p/'events.jsonl'
text=b''
if f.is_file():
    with f.open('rb') as r:
        r.seek({cursor})
        text=r.read(1<<20)
    text=text[:text.rfind(b'\\n')+1]
print({_PREFIX!r}+json.dumps([base64.b64encode(text).decode(), (p/'finished').is_file()]))
"""
                reply = self.poll(poll)
                line = next((x[len(_PREFIX):] for x in reply.splitlines() if x.startswith(_PREFIX)), None)
                if line is None:
                    raise OSError("The Compute inference worker returned no event cursor")
                encoded_lines, remote_finished = json.loads(line)
                data = base64.b64decode(encoded_lines)
                cursor += len(data)
                for line in data.splitlines():
                    row = json.loads(line)
                    if row["event"] == "error":
                        raise RpcError(row["value"])
                    if row["event"] == "end":
                        terminal, has_terminal = row["value"], True
                    else:
                        yield row["event"], row["value"]
                if remote_finished and has_terminal:
                    finished = True
                    yield "end", terminal
                elif remote_finished and not data:
                    raise OSError("The Compute inference request ended without a receipt")
                elif not data:
                    time.sleep(.5)
        finally:
            # Terminal data is local now. On an abandoned reader the worker still sees cancellation.
            try:
                self.execute(prefix + ("import shutil\nshutil.rmtree(p)\n" if finished else "(p/'cancel').touch()\n"))
            except (OSError, RuntimeError, subprocess.SubprocessError):
                pass

    def disconnect(self):
        if self.closed:
            return
        compute_remote.stop(self.sid)
        self.closed = True


@dataclass
class RemoteBundle:
    repo_id: str
    runtime: str
    _engine_context: int
    transport: Transport
    receipt: dict
    tokenizer: object = None

    def summary(self):
        return f"{self.repo_id} · {self.runtime}"


def load(settings, stop, transport=None):
    sid = settings.backend.removeprefix("remote:")
    session = transport.session if transport is not None else compute_remote.acquire_for_inference(sid)
    try:
        transport = transport or Transport(session)
        transport.boot(stop)
        spec = asdict(settings)
        if Path(spec["repo"]).expanduser().is_absolute():
            raise RpcError("This Compute model needs a Hub checkpoint ID", "Choose a Hub model from the Menu.")
        use_gguf = bool(settings.gguf_file or str(settings.repo).lower().endswith(".gguf"))
        spec["backend"] = (("llama.cpp-cuda" if session["device"] == "cuda" else "llama.cpp-cpu") if use_gguf
                           else "torch-cuda" if session["device"] == "cuda" else "torch-cpu")
        result = None
        for event, value in transport.request("load", spec, stop):
            if event == "end":
                result = value
        if not result or not result.get("loaded"):
            raise InterruptedError("Remote load ended before the model was ready")
        gpu = session.get("hardware", {}).get("gpu") or session["name"]
        device = str(gpu if isinstance(gpu, str) else session["name"])
        result["remote"] = dict(session_id=sid, backend=result["backend"], device=device,
                                hardware=session.get("hardware", {}), deadline=session["deadline"])
        result["backend"], result["spec"] = settings.backend, asdict(settings)
        result["effective"]["backend"] = settings.backend
        return RemoteBundle(settings.repo, device, result.get("context") or 0, transport, result)
    except BaseException:
        if transport:
            transport.disconnect()
        else:
            compute_remote.stop(sid)
        raise
