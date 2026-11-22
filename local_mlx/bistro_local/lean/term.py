"""The in-app terminal: login shells in pseudo-terminals, for signing in to remote machines and watching what runs.

Each session is zsh without rc files or its line editor (the page edits the line), with the app's venv, Homebrew and
~/.local/bin first on PATH, so `hf`, `runpodctl` and `colab` resolve as the app resolves them. Output stays in memory
(a 512 KB ring per session) and is never written to disk: sign-in prompts pass through it. The page reads with a
long poll and learns when the shell has turned echo off (a password prompt), so it masks what is typed.

Only the app's own page may open a session (the page cookie, `server.page_ok`); the operator API never reaches it.
"""
from __future__ import annotations

import fcntl
import os
import pty
import secrets
import signal
import struct
import subprocess
import sys
import termios
import threading
import time
from pathlib import Path

CAP = 512 * 1024
SRC = Path(__file__).resolve().parents[2]   # local_mlx/, which holds bistro_local
_SESS: dict[str, "Term"] = {}
_LOCK = threading.Lock()


def _path() -> str:
    venv = str(Path(sys.executable).parent)
    extra = [venv, str(Path.home() / ".local" / "bin"), "/opt/homebrew/bin", "/usr/local/bin"]
    seen, out = set(), []
    for p in extra + os.environ.get("PATH", "").split(os.pathsep):
        if p and p not in seen:
            seen.add(p)
            out.append(p)
    return os.pathsep.join(out)


class Term:
    def __init__(self, cwd: str | None = None, cols: int = 120, rows: int = 32):
        self.id = secrets.token_hex(6)
        self.created = time.time()
        self.buf = bytearray()
        self.base = 0          # stream offset of buf[0]
        self.cond = threading.Condition()
        m, s = pty.openpty()
        self.fd = m
        self.resize(cols, rows)
        env = {k: v for k, v in os.environ.items() if not k.startswith(("GRADIO_", "BISTRO_PARENT"))}
        env.update(TERM="dumb", PATH=_path(), PS1="%F{yellow}%1~%f %# ", HISTFILE="", PAGER="cat", GIT_PAGER="cat",
                   CLICOLOR="1", PYTHONUNBUFFERED="1",
                   PYTHONPATH=os.pathsep.join([str(SRC), str(SRC.parent), os.environ.get("PYTHONPATH", "")]).rstrip(os.pathsep))
        shell = "/bin/zsh" if Path("/bin/zsh").exists() else "/bin/bash"
        args = [shell, "-f", "-i", "+Z", "+o", "promptsp", "+o", "promptcr"] if shell.endswith("zsh") else [shell, "--norc", "-i"]
        home = str(Path(cwd).expanduser()) if cwd and Path(cwd).expanduser().is_dir() else str(Path.home())
        self.proc = subprocess.Popen(args, stdin=s, stdout=s, stderr=s, env=env, cwd=home, start_new_session=True,
                                     close_fds=True)
        os.close(s)
        threading.Thread(target=self._pump, daemon=True, name=f"term-{self.id}").start()

    def _pump(self):
        while True:
            try:
                chunk = os.read(self.fd, 65536)
            except OSError:
                chunk = b""
            with self.cond:
                if chunk:
                    self.buf += chunk
                    if len(self.buf) > CAP:
                        cut = len(self.buf) - CAP
                        del self.buf[:cut]
                        self.base += cut
                self.cond.notify_all()
            if not chunk:
                break

    @property
    def alive(self) -> bool:
        return self.proc.poll() is None

    def echo(self) -> bool:
        try:
            return bool(termios.tcgetattr(self.fd)[3] & termios.ECHO)
        except (OSError, termios.error):
            return True

    def read(self, since: int, wait: float) -> dict:
        end = time.time() + wait
        with self.cond:
            while self.base + len(self.buf) <= since and self.alive and time.time() < end:
                self.cond.wait(min(1.0, max(0.05, end - time.time())))
            start = max(since, self.base)
            data = bytes(self.buf[start - self.base:])
            off = self.base + len(self.buf)
        return {"data": data.decode("utf-8", "replace"), "offset": off, "lost": start > since, "alive": self.alive,
                "echo": self.echo(), "code": self.proc.returncode}

    def write(self, data: str) -> None:
        os.write(self.fd, data.encode())

    def resize(self, cols: int, rows: int) -> None:
        try:
            fcntl.ioctl(self.fd, termios.TIOCSWINSZ, struct.pack("HHHH", max(2, rows), max(20, cols), 0, 0))
        except OSError:
            pass

    def close(self) -> None:
        try:
            os.killpg(self.proc.pid, signal.SIGHUP)
        except OSError:
            pass
        try:
            self.proc.wait(2)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(self.proc.pid, signal.SIGKILL)
            except OSError:
                pass
        try:
            os.close(self.fd)
        except OSError:
            pass


def _get(body_or_q) -> Term:
    tid = body_or_q.get("id")
    tid = tid[0] if isinstance(tid, list) else tid
    t = _SESS.get(str(tid or ""))
    if t is None:
        raise ValueError("No such terminal (it was closed or the app restarted).")
    return t


def t_open(q, body):
    with _LOCK:
        for k in [k for k, t in _SESS.items() if not t.alive]:
            _SESS.pop(k).close()
        if len(_SESS) >= 6:
            raise ValueError("Six terminals are open; close one first.")
        t = Term(body.get("cwd"), int(body.get("cols") or 120), int(body.get("rows") or 32))
        _SESS[t.id] = t
    if body.get("run"):
        t.write(str(body["run"]) + "\n")
    return {"id": t.id}


def t_read(q, body):
    try:
        t = _get(q if q.get("id") else body)
    except ValueError:   # closed, or the app restarted: the page starts a new shell
        return {"data": "", "offset": 0, "alive": False, "gone": True, "echo": True, "code": None}
    since = int((q.get("since") or [body.get("since", 0)])[0] or 0)
    wait = min(float((q.get("wait") or [body.get("wait", 15)])[0] or 0), 20.0)
    return t.read(since, wait)


def t_write(q, body):
    _get(body).write(str(body.get("data", "")))
    return {"ok": True}


def t_signal(q, body):
    t = _get(body)
    sig = {"int": signal.SIGINT, "term": signal.SIGTERM, "kill": signal.SIGKILL}.get(body.get("sig", "int"), signal.SIGINT)
    try:   # the foreground job of the terminal, not the shell itself
        os.killpg(os.tcgetpgrp(t.fd), sig)
    except OSError:
        t.write("\x03")
    return {"ok": True}


def t_resize(q, body):
    _get(body).resize(int(body.get("cols") or 120), int(body.get("rows") or 32))
    return {"ok": True}


def t_close(q, body):
    with _LOCK:
        t = _SESS.pop(str(body.get("id") or ""), None)
    if t:
        t.close()
    return {"ok": True}


def t_list(q, body):
    return {"terms": [{"id": t.id, "alive": t.alive, "created": t.created} for t in _SESS.values()]}


def close_all() -> None:
    for t in list(_SESS.values()):
        t.close()
    _SESS.clear()


ROUTES = {"/api/term/open": t_open, "/api/term/read": t_read, "/api/term/write": t_write, "/api/term/signal": t_signal,
          "/api/term/resize": t_resize, "/api/term/close": t_close, "/api/term/list": t_list}
