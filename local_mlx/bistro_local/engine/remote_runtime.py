"""Adapter between Menu inference and an explicitly started Compute session."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import base64
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import tarfile
import tempfile
import time
import uuid

from .. import compute_remote, progress
from ..colab_transport import ConnectionLost, KernelLink
from ..rpc import RpcError
from . import compile_cache

_PREFIX = "BISTRO_INFERENCE "
_ANSI = re.compile(r"\x1b\[[0-9;?]*[ -/]*[@-~]")
_VLLM_LOG_PREFIX = re.compile(
    r"^(?:\([^)]*pid=\d+\)\s+)*(?:INFO|WARNING|ERROR|DEBUG)\s+\d{2}-\d{2}\s+\d{2}:\d{2}:\d{2}\s+"
)
_KEYS = frozenset(("load", "unload", "generate", "tokens", "vllm_measure", "vllm_parity", "vllm_cache_export",
                   "vllm_env_export", "compile_key", "compile_pack"))


def _log_dedup_key(text: str) -> str:
    return _VLLM_LOG_PREFIX.sub("", text).strip()


def inline_local_media(messages: list[dict]) -> list[dict]:
    """Convert local image file paths in chat messages to base64 data URLs before sending to a remote VM."""
    from .. import media

    if not media.has_media(messages):
        return messages
    import copy
    import mimetypes

    out = copy.deepcopy(messages)
    for msg in out:
        content = msg.get("content")
        if not isinstance(content, list):
            continue
        for part in content:
            if not isinstance(part, dict):
                continue
            for key in ("image", "image_url", "url", "path"):
                val = part.get(key)
                if isinstance(val, dict) and isinstance(val.get("url"), str):
                    src = val["url"]
                    if not src.startswith(("data:", "http://", "https://")):
                        p = Path(src).expanduser()
                        if p.is_file() and p.stat().st_size <= (64 << 20):
                            mime = mimetypes.guess_type(p.name)[0] or "image/png"
                            val["url"] = f"data:{mime};base64," + base64.b64encode(p.read_bytes()).decode("ascii")
                elif isinstance(val, str) and not val.startswith(("data:", "http://", "https://")):
                    p = Path(val).expanduser()
                    if p.is_file() and p.stat().st_size <= (64 << 20):
                        mime = mimetypes.guess_type(p.name)[0] or "image/png"
                        part[key] = f"data:{mime};base64," + base64.b64encode(p.read_bytes()).decode("ascii")
    return out


def _hf_token() -> str:
    """Resolve the person's Hugging Face token in memory; never log, write to disk, or send to the page."""
    try:
        from .. import account
        return (account.token_in_memory() or "").strip()
    except Exception:
        return os.environ.get("HF_TOKEN", "").strip()


def _cache_archive(repo):
    from .. import paths

    return paths.SETTINGS_DIR / "cuda-compile" / (hashlib.sha256(repo.encode()).hexdigest() + ".tgz")


def _triton_archive(repo, revision, gpu):
    from .. import paths

    key = hashlib.sha256(json.dumps([repo, revision, gpu]).encode()).hexdigest()
    return paths.SETTINGS_DIR / "vllm-triton" / (key + ".tgz")


def _terminal(events):
    result = None
    for event, value in events:
        if event == "end":
            result = value
    return result


def _bundle(path):
    from ..train.remote import REPO, SRC

    entries = []
    for source, target in ((REPO / "bistro", "bistro"), (SRC / "bistro_local", "bistro_local")):
        for file in source.rglob("*.py"):
            rel = file.relative_to(source)
            if not file.is_symlink() and not any(part.startswith(".") or part in ("__pycache__", "web") for part in rel.parts):
                entries.append((str(Path(target) / rel), file))
    # Some settings and fallback model recipes are static package data.
    for file in (SRC / "bistro_local" / "train").glob("*.json"):
        entries.append((str(Path("bistro_local/train") / file.name), file))
    for name in ("faturing", "fp8-w8a16-turing", "mtp-input"):
        source = SRC / "kernels" / name / "torch-ext"
        for file in source.rglob("*.py"):
            if not file.is_symlink() and "__pycache__" not in file.relative_to(source).parts:
                entries.append((str(file.relative_to(source)), file))
    entries.sort(key=lambda item: item[0])
    digest = hashlib.sha256()
    with tarfile.open(path, "w:gz") as archive:
        for arcname, file in entries:
            digest.update(arcname.encode("utf-8"))
            digest.update(b"\0")
            digest.update(file.read_bytes())
            digest.update(b"\0")
            archive.add(file, arcname, recursive=False)
    return digest.hexdigest()[:16]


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
        self.compile_caches = {}
        self.compile_cache_exports = {}
        self.vllm_cache = None
        self._log_cursor = 0
        self._log_pending = b""
        self._recent_logs: set[str] = set()
        self._cast_warned = False
        self.link = KernelLink(self.resource) if self.colab else None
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
            except (ConnectionLost, subprocess.TimeoutExpired):
                if time.time() >= self.deadline:
                    raise TimeoutError("The Compute session reached its inference deadline")
                progress.activity("remote", "Reconnecting to the remote machine")
                time.sleep(.25)

    def session_stopped(self):
        try:
            current = compute_remote._get(self.sid)
        except ValueError:
            return False
        if current["state"] not in ("ready", "busy"):
            return True
        if current["state"] == "busy" and current.get("job") not in (None, self.job):
            return True
        return False

    def remaining(self):
        if self.session.get("job") == self.job:
            try:
                current = compute_remote._get(self.sid)
            except ValueError:
                current = None
            if current is not None and (current["state"] not in ("ready", "busy")
                                        or (current["state"] == "busy" and current.get("job") != self.job)):
                if self.link is not None:
                    self.link.close()
                raise OSError("The remote session was stopped.")
        return self.deadline - time.time()

    def execute(self, snippet, timeout=90):
        # Snippets use only serialized request parameters. No session secrets go into their source.
        timeout = min(timeout, self.remaining())
        if timeout <= 0:
            raise TimeoutError("The Compute session reached its inference deadline")
        if self.link is not None:
            return self.link.execute(snippet, timeout=min(timeout, 15))
        return compute_remote._command([*self.ssh, "python -"], timeout=timeout, stdin=snippet)

    def upload(self, file, name="code.tgz"):
        remote_path = str(self.root / name)
        timeout = min(120, self.remaining())
        if timeout <= 0:
            raise TimeoutError("The Compute session reached its inference deadline")
        if self.colab:
            compute_remote._command(["colab", "upload", "-s", self.resource, str(file),
                                     remote_path], timeout=timeout)
        else:
            remote = shlex.quote(remote_path)
            with file.open("rb") as inp:
                subprocess.run([*self.ssh, "cat > " + remote], stdin=inp, check=True, timeout=timeout,
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    def _download_cache(self, name, dest):
        remote = str(self.root / name)
        timeout = self.remaining()
        if timeout <= 0:
            raise TimeoutError("The Compute session reached its inference deadline")
        if self.colab:
            compute_remote._colab_control("download", self.resource, remote, str(dest), timeout=timeout)
        else:
            with dest.open("wb") as stream:
                subprocess.run([*self.ssh, "cat " + shlex.quote(remote)], stdout=stream,
                               stderr=subprocess.DEVNULL, check=True, timeout=timeout)

    def prepare_compile_cache(self, spec, stop):
        revision = spec.get("revision")
        if not compile_cache.checkpoint_commit(revision):
            from huggingface_hub import model_info
            from httpx import HTTPError

            try:
                revision = model_info(spec["repo"], revision=revision or None, timeout=8).sha
            except HTTPError:
                return
        if not compile_cache.checkpoint_commit(revision) or (stop is not None and stop.is_set()):
            return
        # Pin the load and the cache lookup to the same resolved checkpoint.
        spec["revision"] = revision
        key = _terminal(self.request("compile_key", {"repo": spec["repo"], "revision": revision, "chat": True,
                                                     "precision": spec.get("precision", "keep"),
                                                     "attention": spec.get("attention", "auto")}, stop))
        if not compile_cache.is_key(key):
            return
        archive = _cache_archive(spec["repo"])
        if not archive.is_file():
            return
        try:
            matches = compile_cache.manifest(archive)["key"] == key
        except (ValueError, OSError, tarfile.TarError):
            matches = False
        if not matches:
            archive.unlink(missing_ok=True)
            return
        self.upload(archive, f"compile-in-{key}.tgz")
        spec["_compile_cache_import"] = key

    def _save_compile_caches(self):
        # Cache export is optional. Stop normally and keep the hard cap in
        # force even if the worker or network has already gone away.
        deadline = self.deadline
        self.deadline = min(deadline, time.time() + 30)
        try:
            for repo, key in self.compile_caches.items():
                row = _terminal(self.request("compile_pack", {"key": key}))
                if not row or row["key"] != key:
                    continue
                dest = _cache_archive(repo)
                dest.parent.mkdir(parents=True, exist_ok=True)
                with tempfile.TemporaryDirectory(prefix=".download-", dir=dest.parent) as stage:
                    downloaded = Path(stage) / "cache.tgz"
                    self._download_cache(f"compile-out-{key}.tgz", downloaded)
                    with downloaded.open("rb") as stream:
                        digest = hashlib.file_digest(stream, "sha256").hexdigest()
                    if (downloaded.stat().st_size != row["archive_bytes"] or digest != row["sha256"]
                            or compile_cache.manifest(downloaded)["key"] != key):
                        raise ValueError("Compile cache transfer failed verification")
                    downloaded.chmod(0o600)
                    downloaded.replace(dest)
                saved = {**row, "archive_allocated_bytes": dest.stat().st_blocks * 512}
                self.compile_cache_exports[repo] = saved
                progress.activity("remote", f"Saved CUDA compile cache · {saved['archive_allocated_bytes']:,} allocated bytes")
        finally:
            self.deadline = deadline

    def _record_remote_activity(self, text: str) -> bool:
        clipped = text[:240]
        key = _log_dedup_key(clipped)
        if key in self._recent_logs:
            return False
        self._recent_logs.add(key)
        progress.activity("remote", clipped)
        return True

    def _emit_worker_log(self, raw: bytes) -> None:
        if not raw:
            return
        self._log_cursor += len(raw)
        rows = (self._log_pending + raw).replace(b"\r", b"\n").split(b"\n")
        self._log_pending = rows.pop()
        for line in rows:
            text = _ANSI.sub("", line.decode("utf-8", "replace")).strip()
            if not text or text.startswith("[BISTRO Activity]"):
                continue
            # Collapse per-tensor dtype cast warnings into one Activity summary; full lines stay in log.txt.
            if "Attempted to load weight " in text and " into parameter with dtype " in text:
                if not self._cast_warned:
                    self._cast_warned = True
                    self._record_remote_activity("Casting checkpoint weights to GPU dtype (per-tensor details in worker log)")
                continue
            self._record_remote_activity(text)

    def _events(self, prefix, cursor, watch):
        # Short windows stream flushed batches via IOPub and piggyback new worker log lines
        # with zero extra round trips, leaving regular opportunities to deliver cancellation.
        log_path = str(self.root / "log.txt")
        snippet = prefix + f"""import base64,json,time
f=p/'events.jsonl'
lf=Path({log_path!r})
cursor={cursor}
lcursor={self._log_cursor}
end=time.monotonic()+{1.0 if watch else 0}
while True:
    text=b''
    if f.is_file():
        with f.open('rb') as r:
            r.seek(cursor)
            text=r.read(64<<10)
    cursor+=len(text)
    ltext=b''
    if lf.is_file():
        with lf.open('rb') as r:
            r.seek(lcursor)
            ltext=r.read(16<<10)
    lcursor+=len(ltext)
    finished=(p/'finished').is_file() and (not f.is_file() or cursor>=f.stat().st_size)
    if text or ltext or finished or not {watch!r}:
        print({_PREFIX!r}+json.dumps([base64.b64encode(text).decode(),finished,base64.b64encode(ltext).decode()]),flush=True)
    if finished or time.monotonic()>=end:
        break
    time.sleep(.04)
"""
        if not watch:
            frames = (self.poll(snippet),)
        else:
            timeout = min(15, self.remaining())
            if timeout <= 0:
                raise TimeoutError("The Compute session reached its inference deadline")
            frames = self.link.stream(snippet, timeout=timeout)
        pending = ""
        for frame in frames:
            pending += frame
            while "\n" in pending:
                line, pending = pending.split("\n", 1)
                if line.startswith(_PREFIX):
                    decoded = json.loads(line[len(_PREFIX):])
                    encoded, ended = decoded[0], decoded[1]
                    log_chunk = base64.b64decode(decoded[2]) if len(decoded) > 2 and decoded[2] else b""
                    yield base64.b64decode(encoded), ended, log_chunk

    def boot(self, stop):
        prefix = f"from pathlib import Path\np=Path({str(self.root)!r})\n"
        token = _hf_token()
        want_token = bool(token)
        with tempfile.TemporaryDirectory(prefix="bistro-inference-package-") as temp:
            file = Path(temp) / "code.tgz"
            bundle_sha = _bundle(file)
            probe = self.poll(prefix + f"""import json, os
ready = (p/'ready').is_file()
sha = (p/'bundle.sha').read_text().strip() if (p/'bundle.sha').is_file() else ''
has_token = (p/'has_token').is_file()
log_size = (p/'log.txt').stat().st_size if (p/'log.txt').is_file() else 0
alive = False
try:
    os.kill(int((p/'launched').read_text()), 0); alive = True
except (OSError, ValueError):
    alive = False
print({_PREFIX!r} + json.dumps(dict(ready=ready, sha=sha, alive=alive, has_token=has_token, log_size=log_size)))
""")
            state_row = next((json.loads(x[len(_PREFIX):]) for x in probe.splitlines() if x.startswith(_PREFIX)), {})
            token_ok = (not want_token) or bool(state_row.get("has_token"))
            if state_row.get("ready") and state_row.get("alive") and state_row.get("sha") == bundle_sha and token_ok:
                self._log_cursor = int(state_row.get("log_size") or 0)
                return
            if state_row.get("alive") or state_row.get("ready"):
                progress.activity("remote", "Updating the inference worker on the Compute machine")
                self.poll(prefix + """import os, signal, time
try:
    pid = int((p/'launched').read_text())
    os.killpg(pid, signal.SIGTERM)
    time.sleep(.4)
except (OSError, ValueError):
    pass
for name in ('launched', 'ready', 'exit_status', 'bundle.sha', 'has_token'):
    (p/name).unlink(missing_ok=True)
""")
            else:
                progress.activity("remote", "Preparing the inference worker on the Compute machine")
            self.poll(prefix + "p.mkdir(mode=0o700,parents=True,exist_ok=True)")
            if stop is not None and stop.is_set():
                raise InterruptedError("Remote setup cancelled")
            self.upload(file)
            self.poll(prefix + f"(p/'bundle.sha').write_text({bundle_sha!r})\n")
        from ..remote_env import PROBE
        setup = """set -eu
echo "Unpacking the code"
tar -xzf code.tgz
export PYTHONPATH="$PWD" BISTRO_NO_MLX=1 BISTRO_SETTINGS_DIR="$PWD/settings" BISTRO_LOCAL_ROOT="$PWD/data"
export BISTRO_FAST_DIR="$PWD/fast" BISTRO_WORK_DIR="$PWD/work" BISTRO_LLAMACPP_PORT=7888
export BISTRO_CUDA_COMPILE_ROOT="$(dirname "$PWD")/bistro-cuda-compile"
echo "Starting the worker"
exec python -B -m bistro_local.engine.remote_worker "$PWD" "$1"
"""
        # The wrapper records the setup's exit status, so a failed install or a worker that dies at import is
        # reported with its log at once instead of being waited on until the session deadline.
        # HF_TOKEN is passed only via the detached worker's process env (never written to start.sh or logs).
        token_env = f"env = dict(os.environ, HF_TOKEN={token!r})\n" if token else "env = dict(os.environ)\n"
        token_mark = "(p/'has_token').write_text('1')\n" if token else "(p/'has_token').unlink(missing_ok=True)\n"
        boot = prefix + f"""import os, subprocess
if not (p/'launched').exists():
    (p/'start.sh').write_text({setup!r})
    {token_env}    proc=subprocess.Popen(['bash','-c','bash start.sh "$0"; echo $? > exit_status',{str(self.deadline)!r}],
                          cwd=p,env=env,stdin=subprocess.DEVNULL,stdout=(p/'log.txt').open('a'),
                          stderr=subprocess.STDOUT,start_new_session=True)
    del env
    (p/'launched').write_text(str(proc.pid))
    {token_mark}"""
        self.poll(boot)   # safe to repeat: the 'launched' marker starts the setup once
        state = prefix + PROBE + f"""import json, os
tail=''
log_size=0
if (p/'log.txt').is_file():
    with (p/'log.txt').open('rb') as r:
        r.seek(0,2); log_size=r.tell(); r.seek(max(0,log_size-6000)); tail=r.read().decode('utf-8','replace')
x=p/'exit_status'
alive=None
try:
    os.kill(int((p/'launched').read_text()), 0); alive=True
except (OSError, ValueError):
    alive=False
print({_PREFIX!r}+json.dumps(dict(ready=(p/'ready').is_file(),exit=x.read_text().strip() if x.is_file() else None,
                                  tail=tail,log_size=log_size,alive=alive,machine=_machine(str(p)))))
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
                self._log_cursor = int(row.get("log_size") or 0)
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
        in_ledger = False
        if self.colab:
            try:
                compute_remote._get(self.sid)
                in_ledger = True
            except ValueError:
                in_ledger = False
        if in_ledger:
            with compute_remote.colab_activity(self.session):
                yield from self._request(name, payload, stop)
        else:
            yield from self._request(name, payload, stop)

    def _request(self, name, payload, stop):
        if name not in _KEYS or self.closed:
            raise ValueError("The Compute inference worker is disconnected")
        if name == "load":
            self._cast_warned = False
            self._recent_logs.clear()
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
        cursor = 0
        finished = cancelled = False
        terminal = None
        has_terminal = False
        pending = b""
        try:
            self.poll(launch)  # retry by the same request ID
            while not finished:
                if stop and stop.is_set() and not cancelled:
                    self.poll(prefix + "(p/'cancel').touch()")
                    cancelled = True
                watch = self.colab and name == "generate" and not cancelled
                received = False
                try:
                    for data, remote_finished, log_chunk in self._events(prefix, cursor, watch):
                        if log_chunk:
                            self._emit_worker_log(log_chunk)
                        received = received or bool(data) or bool(log_chunk)
                        cursor += len(data)
                        rows = (pending + data).split(b"\n")
                        pending = rows.pop()
                        for line in rows:
                            row = json.loads(line)
                            if row["event"] == "error":
                                raise RpcError(row["value"])
                            if row["event"] == "end":
                                terminal, has_terminal = row["value"], True
                            else:
                                yield row["event"], row["value"]
                        if remote_finished:
                            if not has_terminal or pending:
                                raise OSError("The Compute inference request ended without a receipt")
                            finished = True
                except ConnectionLost:
                    progress.activity("remote", "Reconnecting to the remote machine")
                    if time.time() >= self.deadline:
                        raise TimeoutError("The Compute session reached its inference deadline") from None
                    time.sleep(.25)
                if not received and not watch and not finished:
                    time.sleep(.12 if self.colab else .5)
            yield "end", terminal
        finally:
            # Terminal data is local now. On an abandoned reader the worker still sees cancellation.
            try:
                self.execute(prefix + ("import shutil\nshutil.rmtree(p)\n" if finished else "(p/'cancel').touch()\n"))
            except (OSError, RuntimeError, subprocess.SubprocessError):
                pass

    def detach(self, *, save_caches=True):
        """Unload the model on the remote worker and detach without stopping the Compute machine."""
        if self.closed:
            return
        deadline = self.deadline
        self.deadline = min(deadline, time.time() + 25)
        try:
            if save_caches:
                try:
                    if self.vllm_cache:
                        self._save_vllm_cache()
                        self.vllm_cache = None
                    if self.compile_caches:
                        self._save_compile_caches()
                        self.compile_caches.clear()
                except (RpcError, OSError, RuntimeError, ValueError, tarfile.TarError, subprocess.SubprocessError):
                    progress.activity("remote", "The CUDA compile cache could not be saved before unload")
            try:
                _terminal(self.request("unload", {}))
            except (RpcError, OSError, RuntimeError, ValueError, TimeoutError, subprocess.SubprocessError):
                pass
        finally:
            self.deadline = deadline
            try:
                if self.link is not None:
                    self.link.close()
            finally:
                compute_remote.release_job(self.sid, self.job)
                self.closed = True

    def disconnect(self):
        if self.closed:
            return
        try:
            if self.vllm_cache:
                self._save_vllm_cache()
            if self.compile_caches:
                self._save_compile_caches()
        except (RpcError, OSError, RuntimeError, ValueError, tarfile.TarError, subprocess.SubprocessError):
            progress.activity("remote", "The CUDA compile cache could not be saved before release")
        finally:
            try:
                if self.link is not None:
                    self.link.close()
            finally:
                compute_remote.stop(self.sid)
                self.closed = True

    def _save_vllm_cache(self):
        dest, key = self.vllm_cache
        row = _terminal(self.request("vllm_cache_export", {"key": key}))
        if not row:
            return
        dest.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix=".vllm-cache-", dir=dest.parent) as folder:
            stage = Path(folder) / dest.name
            self._download_cache("vllm-triton-out.tgz", stage)
            with stage.open("rb") as stream:
                digest = hashlib.file_digest(stream, "sha256").hexdigest()
            if (row["sha256"] != digest or row["archive_bytes"] != stage.stat().st_size
                    or compile_cache.manifest(stage)["key"] != key):
                raise ValueError("The vLLM Triton cache transfer failed validation")
            stage.chmod(0o600)
            stage.replace(dest)

    def save_vllm_environment(self, dest, stop):
        row = _terminal(self.request("vllm_env_export", {}, stop))
        if not row or not compile_cache.is_key(row["key"]):
            raise ValueError("The worker has no vLLM environment to export")
        dest.mkdir(parents=True, exist_ok=True)
        path = dest / f"environment-{row['key']}.tgz"
        with tempfile.TemporaryDirectory(prefix=".vllm-env-", dir=dest) as folder:
            stage = Path(folder) / path.name
            self._download_cache("vllm-env-out.tgz", stage)
            with stage.open("rb") as stream:
                digest = hashlib.file_digest(stream, "sha256").hexdigest()
            if row["sha256"] != digest or row["archive_bytes"] != stage.stat().st_size:
                raise ValueError("The vLLM environment transfer failed validation")
            stage.chmod(0o600)
            stage.replace(path)
        return {**row, "path": str(path)}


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


def _stage_remote_adapters(transport, adapters, stop):
    """Upload any local adapter folders to the VM and return a normalized remote adapters spec."""
    from .execution import _adapter_rows

    rows, method, merge = _adapter_rows(adapters)
    if not rows:
        return []
    staged = {}
    for idx, row in enumerate(rows):
        source = row["path"]
        local_dir = Path(source).expanduser()
        if local_dir.is_dir():
            files = sorted(p for p in local_dir.rglob("*") if p.is_file()
                           and not any(part.startswith("._") or part == "__pycache__" for part in p.relative_to(local_dir).parts))
            if not files:
                raise RpcError(f"Adapter folder is empty: {source}", "Choose a valid LoRA/PEFT adapter folder.")
            digest = hashlib.sha256()
            for f in files:
                rel = f.relative_to(local_dir).as_posix()
                digest.update(rel.encode("utf-8") + b"\0" + str(f.stat().st_size).encode("ascii") + b"\0")
                with f.open("rb") as stream:
                    digest.update(stream.read(1 << 20))
            sha = digest.hexdigest()[:16]
            remote_dir = transport.root / "adapters" / sha
            check = transport.poll(f"from pathlib import Path\nprint({_PREFIX!r}+str((Path({str(remote_dir)!r})/'adapter_config.json').is_file()))")
            if _PREFIX + "True" not in check:
                if stop is not None and stop.is_set():
                    raise InterruptedError("Adapter upload cancelled")
                progress.activity("remote", f"Uploading adapter {local_dir.name} to the Compute machine")
                with tempfile.TemporaryDirectory(prefix="bistro-adapter-") as tmp:
                    tgz = Path(tmp) / f"adapter-{sha}.tgz"
                    with tarfile.open(tgz, "w:gz") as archive:
                        for f in files:
                            archive.add(f, f.relative_to(local_dir).as_posix(), recursive=False)
                    transport.upload(tgz, name=f"adapter-{sha}.tgz")
                transport.poll(f"""import tarfile
from pathlib import Path
dst = Path({str(remote_dir)!r})
dst.mkdir(parents=True, exist_ok=True)
arc = Path({str(transport.root / f'adapter-{sha}.tgz')!r})
with tarfile.open(arc, 'r:gz') as tar:
    tar.extractall(dst, filter='data')
arc.unlink(missing_ok=True)
""")
            staged[str(idx)] = {"path": str(remote_dir), "weight": row["w"], "label": local_dir.name}
        else:
            staged[str(idx)] = {"path": source, "weight": row["w"], "label": source}
    staged["merge"] = merge
    staged["method"] = method
    return staged


def load(settings, stop, transport=None):
    sid = settings.backend.removeprefix("remote:")
    session = transport.session if transport is not None else compute_remote.acquire_for_inference(sid)
    try:
        transport = transport or Transport(session)
        with compute_remote.colab_activity(session):
            transport.boot(stop)
        spec = asdict(settings)
        if Path(spec["repo"]).expanduser().is_absolute():
            raise RpcError("This Compute model needs a Hub checkpoint ID", "Choose a Hub model from the Menu.")
        if spec.get("adapters"):
            with compute_remote.colab_activity(session):
                spec["adapters"] = _stage_remote_adapters(transport, spec["adapters"], stop)
        use_gguf = bool(settings.gguf_file or str(settings.repo).lower().endswith(".gguf"))
        spec["backend"] = (("llama.cpp-cuda" if session["device"] == "cuda" else "llama.cpp-cpu") if use_gguf
                           else "torch-cuda" if session["device"] == "cuda" else "torch-cpu")
        if not use_gguf:
            from .host import facts
            model = facts(settings.repo, settings.revision or None)
            spec["_checkpoint_scheme"] = str((model.get("quantized") or {}).get("scheme") or "").lower()
        gpu = session.get("hardware", {}).get("gpu") or session["name"]
        if spec["backend"] == "torch-cuda":
            from . import spec_auto
            raw_spec = dict(spec.get("speculative") or {})
            if str(raw_spec.get("mode") or "auto").strip().lower() == "auto":
                pair = spec_auto.dflash_pair(settings.repo) if not use_gguf else None
                learned = spec_auto.resolve_remote(
                    settings.repo, settings.revision or "", str(gpu),
                    tokens=int(raw_spec.get("tokens") or 4),
                    mtp=bool(model.get("mtp")) if not use_gguf else False,
                    dflash=str(getattr(pair, "draft_ref", "") or ""),
                )
                spec["speculative"] = {**raw_spec, **learned}
        archive = _triton_archive(settings.repo, settings.revision, gpu)
        if spec["backend"] == "torch-cuda" and archive.is_file():
            try:
                transport.upload(archive, name="vllm-triton-in.tgz")
            except (RpcError, OSError, RuntimeError, ValueError, subprocess.SubprocessError):
                progress.activity("remote", "The saved vLLM Triton cache could not be transferred")
        result, relay = None, {}
        for event, value in transport.request("load", spec, stop):
            if event == "end":
                result = value
            elif event == "load_progress":
                progress.relay_model_load(value, relay)
            elif event == "activity":
                stage = value.get("stage")
                if not relay and stage in ("setup", "download", "weights"):
                    progress.stage(stage, detail=value["text"])
                else:
                    transport._record_remote_activity(value["text"])
            elif not relay and event == "stage" and value.get("stage") == "load":
                progress.stage("weights", detail=value.get("detail") or "Initialize the serving engine and run its startup checks")
        if not result or not result.get("loaded"):
            raise InterruptedError("Remote load ended before the model was ready")
        key = result.get("execution", {}).get("compile_cache", {}).get("key")
        if compile_cache.is_key(key):
            transport.compile_caches[settings.repo] = key
        triton = result.get("execution", {}).get("vllm", {}).get("triton_cache")
        if triton and compile_cache.is_key(triton.get("key")):
            transport.vllm_cache = archive, triton["key"]
        device = str(gpu if isinstance(gpu, str) else session["name"])
        if result.get("backend") == "vllm-cuda":
            from . import spec_auto
            spec_rep = (result.get("execution") or {}).get("speculative") or {}
            if spec_rep.get("auto"):
                spec_auto.record_choice(
                    settings.repo, settings.revision or "", "vllm-cuda",
                    rung=str(spec_rep.get("rung") or "lookup"),
                    mode=str(spec_rep.get("mode") or "prompt lookup"),
                    reason=str(spec_rep.get("reason") or ""),
                    best=str((spec.get("speculative") or {}).get("best") or spec_rep.get("rung") or "lookup"),
                    candidates=tuple((spec.get("speculative") or {}).get("candidates") or ("lookup", "off")),
                    scope=spec_auto.remote_scope(device),
                )
        result["remote"] = dict(session_id=sid, backend=result["backend"], device=device,
                                label=session['name'].removesuffix(' · Standard'),
                                hardware=session.get("hardware", {}), deadline=session["deadline"])
        if "chooser" in result:
            result["remote"]["chooser"] = result["chooser"]
            result.setdefault("execution", {})["cuda_chooser"] = result["chooser"]
        result["backend"], result["spec"] = settings.backend, asdict(settings)
        result["effective"]["backend"] = settings.backend
        return RemoteBundle(settings.repo, device, result.get("context") or 0, transport, result)
    except BaseException:
        if transport is not None:
            transport.detach(save_caches=False)
        else:
            compute_remote.release_job(sid, "inference-" + sid)
        raise
