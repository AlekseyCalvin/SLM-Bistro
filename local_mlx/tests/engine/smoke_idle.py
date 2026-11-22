"""Observe the real page RPC over loopback and the execution worker's idle exit."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from http.cookiejar import CookieJar
import json
import os
from pathlib import Path
import re
import signal
from statistics import median
import subprocess
import sys
import time
from urllib.error import URLError
from urllib.request import HTTPCookieProcessor, Request, build_opener

import psutil


def gpu():
    text = subprocess.check_output(["/usr/sbin/ioreg", "-r", "-d", "1", "-c", "IOAccelerator"], text=True)
    cells = re.findall(r'"Device Utilization %"=(\d+)', text)
    if not cells:
        raise RuntimeError("IOAccelerator returned no device utilization")
    return int(cells[0])


def readings(n):
    values = []
    for i in range(n):
        if i:
            time.sleep(1)
        values.append(gpu())
    return values


@contextmanager
def host(port, root):
    with (root / "lean.log").open("w") as log:
        p = subprocess.Popen([sys.executable, "-B", "-m", "bistro_local.lean.server"],
                             env=dict(os.environ, PORT=str(port), BISTRO_OPEN_BROWSER="0"),
                             stdout=log, stderr=subprocess.STDOUT)
        try:
            yield p
        except Exception:
            print((root / "lean.log").read_text()[-5000:])
            raise
        finally:
            if p.poll() is None:
                p.send_signal(signal.SIGINT)
                try:
                    p.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    p.terminate()
                    p.wait(timeout=5)
            if p.returncode:
                print((root / "lean.log").read_text()[-5000:])


def run(port, root, model, backend):
    opener = build_opener(HTTPCookieProcessor(CookieJar()))
    addr = f"http://127.0.0.1:{port}"

    def rpc(name, **kw):
        payload = json.dumps({"name": name, "args": kw}).encode()
        with opener.open(Request(addr + "/api/rpc", data=payload, headers={"Content-Type": "application/json"}),
                         timeout=180) as resp:
            events = [json.loads(line) for line in resp if line.strip()]
        assert events[-1]["event"] == "end", events
        return events[-1]["value"], events[:-1]

    baseline = readings(5)
    with host(port, root):
        for _ in range(90):
            try:
                with opener.open(addr + "/api/health", timeout=1) as resp:
                    info = json.load(resp)
                if info["error"]:
                    raise RuntimeError(info["error"])
                if info["ready"]:
                    with opener.open(addr + "/", timeout=2) as resp:
                        assert resp.status == 200
                    break
            except URLError:
                pass
            time.sleep(1)
        else:
            raise RuntimeError("Lean host never answered the page request")
        live, _ = rpc("engine.load", spec={"repo": model, "backend": backend})
        assert live["loaded"] and live["backend"] == backend, live
        pid = rpc("engine.ping")[0]["pid"]
        worker = psutil.Process(pid)
        reply, events = rpc("harness.chat.send", message="What is the capital of France?",
                            settings={"system": "Answer briefly.", "repo": model,
                                      "tools_enabled": False,
                                      "gen": {"temperature": 0, "max_new_tokens": 16}})
        deltas = [e["data"].get("delta", "") for e in events if e["data"].get("type") == "text"]
        assert "Paris" in "".join(deltas), (reply, events)
        assert rpc("engine.ping")[0]["pid"] == pid
        unloaded, _ = rpc("engine.unload")
        assert not unloaded["loaded"] and not rpc("engine.status")[0]["loaded"]
        at = time.monotonic()
        early = readings(5)
        while worker.is_running() and time.monotonic() - at < 36:
            time.sleep(1)
        elapsed = time.monotonic() - at
        assert not worker.is_running(), f"Worker {pid} was still running after {elapsed:.1f}s"
        after = readings(5)
        print(f"{backend}: worker {pid} exited in {elapsed:.1f}s, GPU percent baseline {baseline}, "
              f"immediately after unload {early}, after exit {after}", flush=True)
        assert median(after) <= median(baseline) + 5, "System GPU utilization did not return to measured baseline"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("model")
    p.add_argument("--backend", default="mlx")
    p.add_argument("--port", type=int, default=7884, choices=range(7880, 7890))
    args = p.parse_args()
    root = Path("/Volumes/soonRICO/bistro_local/_test/sol")
    for key in ("BISTRO_SETTINGS_DIR", "BISTRO_LOCAL_ROOT", "BISTRO_FAST_DIR", "BISTRO_WORK_DIR"):
        assert Path(os.environ[key]).resolve().is_relative_to(root)
    run(args.port, Path(os.environ["BISTRO_SETTINGS_DIR"]).parent, args.model, args.backend)


if __name__ == "__main__":
    main()
