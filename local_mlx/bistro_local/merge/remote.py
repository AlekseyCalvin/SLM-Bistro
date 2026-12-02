"""Run ATHANOR adapter merges on a running remote GPU (Google Colab via `colab` CLI).

Reuses the active Compute session (`compute_remote`) without starting a new VM:
unloads any chat model holding VRAM on that session, claims the session, runs
`bistro_local.merge.adapter_merge` detached on the remote machine, streams its
NDJSON events into the local ATHANOR job folder (`events.jsonl`), optionally
uploads the merged checkpoint directly from the remote VM to Hugging Face Hub
(private by default), and releases the session claim while keeping the VM alive.
"""
from __future__ import annotations

import io
import json
import os
import re
import shutil
import subprocess
import tarfile
import threading
import time
from pathlib import Path

from .. import paths

_ACTIVE: dict[str, dict] = {}
_STOP: set[str] = set()

_POLL_CODE = """import json, os
p = "/content/athanor.log"
ep = "/content/athanor.exit"
off = {off}
out = {{"n": 0, "lines": [], "exit": None}}
if os.path.exists(p):
    with open(p, "rb") as f:
        f.seek(off)
        data = f.read(262144)
    if data:
        nl = data.rfind(b"\\n")
        if nl >= 0:
            chunk = data[:nl + 1]
            out["n"] = len(chunk)
            out["lines"] = chunk.decode("utf-8", errors="replace").splitlines()
if os.path.exists(ep):
    try:
        out["exit"] = int(open(ep).read().strip())
    except Exception:
        out["exit"] = 1
print("BISTRO_ATH_POLL " + json.dumps(out))
"""


def session_id_of(target: str) -> str:
    s = str(target or "").strip()
    if s.startswith("remote:"):
        return s.split(":", 1)[1].strip()
    if ":session/" in s:
        return s.split(":session/", 1)[1].strip()
    return ""


def is_remote(spec: dict) -> bool:
    return bool(session_id_of(spec.get("target") or spec.get("device") or ""))


def targets() -> list[dict]:
    """Return active remote compute sessions formatted for ATHANOR's target selector."""
    from ..compute_remote import active_targets
    out = []
    for t in active_targets():
        sid = session_id_of(t.get("id") or "")
        if not sid:
            continue
        out.append({
            "id": f"remote:{sid}",
            "session_id": sid,
            "label": t.get("label") or f"Colab · {sid}",
            "gpu": t.get("gpu") or "",
            "provider": t.get("provider") or "colab",
            "state": t.get("state") or "ready",
        })
    return out


def _emit(d: Path, kind: str, **kw) -> None:
    if kind == "artifact":
        from .. import workspace
        target = kw.get("path") or kw.get("hub_repo") or ""
        if target and not kw.get("registered"):
            name = Path(target).name if kw.get("path") else target.split("/")[-1]
            extra = {k: kw[k] for k in ("hub_repo", "hub_private", "base", "dtype", "adapters", "remote") if k in kw}
            try:
                entry = workspace.add(target, "model", name=name, metadata={"athanor": {"job": d.name, **extra}})
                kw["registered"] = entry["id"]
            except Exception:
                pass
    with (d / "events.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps({"t": time.time(), "kind": kind, **kw}, default=str) + "\n")


def _token() -> str:
    from .. import account
    return account.token_in_memory() or os.environ.get("HF_TOKEN") or ""


def _unload_inference_on_session(d: Path, sid: str) -> None:
    from .. import compute_remote as C
    try:
        cur = C._get(sid)
    except ValueError:
        return
    needs_unload = cur.get("job") == "inference-" + sid
    if not needs_unload:
        try:
            from ..lean.state import read
            eng = read(["engine"]).get("topics", {}).get("engine") or {}
            needs_unload = (eng.get("remote") or {}).get("session_id") == sid
        except Exception:
            pass
    if not needs_unload:
        return
    _emit(d, "stage", text="unloading the active chat model on the remote GPU before merging")
    try:
        from ..ui_host import CLIENT
        for _ in CLIENT.rpc("engine.unload", {}):
            pass
    except Exception as exc:
        _emit(d, "log", text=f"Could not unload chat model before merge ({exc}); continuing")


def _build_bundle(d: Path, spec: dict) -> tuple[Path, dict]:
    """Pack minimal merge runner + job spec + any local adapter directories."""
    s = dict(spec)
    s["output_dir"] = "__JOB__/out"
    s["device"] = "cuda"
    keep_local = bool(spec.get("keep_local", not bool(spec.get("push"))))
    s["cleanup_after_upload"] = bool(spec.get("push")) and not keep_local
    files: list[tuple[Path, str]] = []

    adapters = []
    for idx, row in enumerate(spec.get("adapters") or []):
        r = dict(row) if isinstance(row, dict) else {"path": str(row), "weight": 1.0}
        ap = str(r.get("path") or r.get("adapter") or r.get("repo") or "").strip()
        p = Path(ap).expanduser()
        if ap and p.exists():
            if p.is_dir():
                for f in p.rglob("*"):
                    if f.is_file() and not f.name.startswith("._"):
                        files.append((f, f"job/adapters/a{idx}/{f.relative_to(p)}"))
                r["path"] = f"__JOB__/adapters/a{idx}"
            else:
                raise ValueError(f"Local adapter {ap} must be a folder")
        adapters.append(r)
    s["adapters"] = adapters
    for k in list(s):
        if k.startswith("_") or k.lower() in ("hf_token", "token", "api_key"):
            s.pop(k, None)

    src_file = Path(__file__).resolve().parent / "adapter_merge.py"
    out = d / "bundle.tgz"
    with tarfile.open(out, "w:gz") as tar:
        for arc, content in [
            ("code/bistro_local/__init__.py", b""),
            ("code/bistro_local/merge/__init__.py", b""),
        ]:
            info = tarfile.TarInfo(arc)
            info.size = len(content)
            tar.addfile(info, io.BytesIO(content))
        tar.add(src_file, arcname="code/bistro_local/merge/adapter_merge.py")
        raw = json.dumps(s, indent=1).encode("utf-8")
        info = tarfile.TarInfo("job/spec.json")
        info.size = len(raw)
        tar.addfile(info, io.BytesIO(raw))
        for f, arc in files:
            tar.add(f, arcname=arc)
    return out, s


def _cx(link, code: str, *, env: bool = False, tries: int = 3) -> str | None:
    tok = _token() if env else ""
    env_map = {"HF_TOKEN": tok} if tok else None
    for i in range(tries):
        try:
            return link.exec(code, env=env_map)
        except Exception:
            if i + 1 >= tries:
                return None
            time.sleep(1 + i)
    return None


def _run_colab(d: Path, spec: dict, sess: dict) -> None:
    from ..colab_transport import KernelLink
    from ..compute_remote import _command
    from ..train.remote import _colab_artifact
    from .jobs import _out

    name = sess["resource"]
    link = KernelLink(name)
    tgz: Path | None = None
    keep_local = bool(spec.get("keep_local", not bool(spec.get("push"))))
    limit = max(60, int(sess["deadline"] - time.time()) - 10)
    try:
        _emit(d, "stage", text=f"sending merge bundle to {sess.get('name') or name}")
        tgz, _ = _build_bundle(d, spec)
        _command(["colab", "upload", "-s", name, str(tgz), "/content/athanor-bundle.tgz"], timeout=300)

        setup_and_run = (
            "set -e\n"
            "export HF_XET_HIGH_PERFORMANCE=1\n"
            "export TOKENIZERS_PARALLELISM=false\n"
            "rm -rf /content/ath /content/athanor.exit /content/athanor.log\n"
            "mkdir -p /content/ath && tar xzf /content/athanor-bundle.tgz -C /content/ath\n"
            "cd /content/ath\n"
            "python3 - <<'PY'\n"
            "import json, os\n"
            "p = 'job/spec.json'; s = json.load(open(p)); root = os.path.abspath('job')\n"
            "s = json.loads(json.dumps(s).replace('__JOB__', root)); json.dump(s, open(p, 'w'))\n"
            "PY\n"
            "python3 - <<'PY'\n"
            "import importlib.util, shutil, subprocess, sys\n"
            "need = [m for m in ('peft', 'accelerate', 'safetensors', 'huggingface_hub') if importlib.util.find_spec(m) is None]\n"
            "if need:\n"
            "    uv = shutil.which('uv')\n"
            "    cmd = ([uv, 'pip', 'install', '--python', sys.executable, '--break-system-packages', '--quiet', '--only-binary', ':all:']\n"
            "           if uv else [sys.executable, '-m', 'pip', 'install', '-q', '--only-binary=:all:']) + need\n"
            "    subprocess.run(cmd, check=True)\n"
            "PY\n"
            f"cd /content/ath/code && PYTHONPATH=/content/ath/code timeout {limit}s python3 -B -m bistro_local.merge.adapter_merge /content/ath/job/spec.json\n"
        )
        marker = "/content/bistro-ath-" + re.sub(r"[^A-Za-z0-9_-]", "-", d.name)
        launch_code = (
            "import os, subprocess\n"
            f"marker = {marker!r}\n"
            "if not os.path.exists(marker):\n"
            f"    open('/content/athanor.sh', 'w').write({setup_and_run!r})\n"
            "    p = subprocess.Popen(['bash', '-c', 'bash /content/athanor.sh > /content/athanor.log 2>&1; echo $? > /content/athanor.exit'], start_new_session=True)\n"
            "    open(marker, 'w').write(str(p.pid))\n"
            "print('BISTRO_ATH_STARTED')\n"
        )
        launched = _cx(link, launch_code, env=True, tries=3)
        if not launched or "BISTRO_ATH_STARTED" not in launched:
            raise RuntimeError("Could not start the remote merge worker on Colab.")
        _emit(d, "stage", text="running adapter merge on Colab GPU")

        off = 0
        stopping = False
        terminal: dict = {}
        remote_artifact: dict | None = None
        uploaded_ev: dict | None = None
        t_end = sess["deadline"]
        while time.time() < t_end:
            time.sleep(3)
            if d.name in _STOP and not stopping:
                stopping = True
                _cx(link, "import subprocess\nsubprocess.run(['pkill', '-TERM', '-f', 'bistro_local.merge.adapter_merge'])", tries=1)
            got = _cx(link, _POLL_CODE.format(off=off), tries=3)
            if not got:
                continue
            info = None
            for line in got.splitlines():
                if line.startswith("BISTRO_ATH_POLL "):
                    try:
                        info = json.loads(line[16:])
                    except ValueError:
                        pass
            if not info:
                continue
            off += int(info.get("n") or 0)
            for raw_ln in info.get("lines") or []:
                s = raw_ln.strip()
                if not s:
                    continue
                if s.startswith("{"):
                    try:
                        ev = json.loads(s)
                    except ValueError:
                        _emit(d, "log", text=s[-500:])
                        continue
                    k = ev.get("kind")
                    if k == "artifact":
                        remote_artifact = ev
                    elif k == "uploaded":
                        uploaded_ev = ev
                        _emit(d, "uploaded", **{kk: vv for kk, vv in ev.items() if kk not in ("t", "kind")})
                    elif k in ("done", "error", "stopped"):
                        terminal = ev
                    else:
                        _emit(d, k or "log", **{kk: vv for kk, vv in ev.items() if kk not in ("t", "kind")})
                else:
                    _emit(d, "log", text=s[-500:])
            if info.get("exit") is not None:
                break

        if d.name in _STOP:
            _emit(d, "stopped", text="Stopped by the person")
            return
        if terminal.get("kind") == "error":
            _emit(d, "error", text=terminal.get("text") or "Remote merge failed")
            return
        if not remote_artifact:
            _emit(d, "error", text="Remote merge ended without producing a checkpoint")
            return

        local_path = ""
        if keep_local:
            out = _out(spec["name"])
            _emit(d, "stage", text=f"downloading merged checkpoint to {out}")
            _colab_artifact(d, link, name, str(remote_artifact["path"]), out, deadline=sess["deadline"])
            local_path = str(out)
            # Clean up the remote temporary folder after downloading
            _cx(link, "import shutil\nshutil.rmtree('/content/ath', ignore_errors=True)", tries=1)
        else:
            _cx(link, "import shutil\nshutil.rmtree('/content/ath', ignore_errors=True)", tries=1)

        art_payload = {
            "path": local_path,
            "base": remote_artifact.get("base") or spec.get("base") or "",
            "dtype": remote_artifact.get("dtype") or spec.get("dtype") or "bfloat16",
            "adapters": remote_artifact.get("adapters") or spec.get("adapters") or [],
            "size_bytes": remote_artifact.get("size_bytes") or 0,
            "hub_repo": (uploaded_ev or {}).get("repo") or remote_artifact.get("hub_repo") or "",
            "hub_private": (uploaded_ev or {}).get("private", True),
            "remote": True,
            "session_id": sess["id"],
        }
        _emit(d, "artifact", **art_payload)
        _emit(d, "done", text="finished")
    finally:
        if tgz:
            tgz.unlink(missing_ok=True)
        link.close()


def run_job(d: Path, spec: dict) -> None:
    """Thread entry point for a remote ATHANOR job."""
    from .. import compute_remote as C

    sid = session_id_of(spec.get("target") or spec.get("device") or "")
    sess = None
    try:
        if not sid:
            raise ValueError("Choose a running Colab session to run the merge remotely.")
        _unload_inference_on_session(d, sid)
        sess = C.acquire_for_job({"target": f"colab:session/{sid}"}, f"athanor-{d.name}")
        _ACTIVE[d.name] = sess
        with C.colab_activity(sess):
            _run_colab(d, spec, sess)
    except BaseException as exc:
        _emit(d, "stopped" if d.name in _STOP else "error", text=f"{type(exc).__name__}: {exc}")
    finally:
        _ACTIVE.pop(d.name, None)
        _STOP.discard(d.name)
        if sess:
            try:
                C.release_job(sess["id"], f"athanor-{d.name}")
            except Exception:
                pass
        (d / "finalized").touch()


def start_remote(d: Path, spec: dict) -> None:
    t = threading.Thread(target=run_job, args=(d, spec), daemon=True, name=f"athanor-remote-{d.name}")
    t.start()
    _ACTIVE[d.name] = {"thread": t}


def is_alive(job: str) -> bool:
    rec = _ACTIVE.get(job)
    if not rec:
        return False
    t = rec.get("thread")
    return bool(t and t.is_alive()) or ("id" in rec)


def stop_remote(job: str) -> None:
    _STOP.add(job)
