#!/usr/bin/env python3
"""Live Chromium proof for the signed-in, active-only OpenRouter quota readout.

The key is read into the child app environment only. The real popover module is
mounted against the live app because the headless full page can remain on its boot
splash; the driver records that distinction rather than claiming a full-page pass.
"""
from __future__ import annotations

import argparse
import http.cookiejar
import json
import os
from pathlib import Path
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request

ROOT = Path(__file__).resolve().parents[2]
PYTHON = ROOT / "local_mlx" / ".venv" / "bin" / "python"
APPROVED = Path("/private/var/folders/tf/_j_mcw0d25q0chsg8hnwpp380000gp/T/opencode")
MODEL = "openrouter:nvidia/nemotron-3.5-lightning:free"


def port_free(port: int) -> bool:
    with socket.socket() as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            sock.bind(("127.0.0.1", port))
            return True
        except OSError:
            return False


def wait_http(url: str, timeout: float = 90) -> dict:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=2) as response:
                value = json.load(response)
            if value.get("ready"):
                return value
        except Exception:
            pass
        time.sleep(.25)
    raise RuntimeError("app did not become ready")


def stop(proc):
    if proc is None or proc.poll() is not None:
        return
    try:
        os.killpg(proc.pid, signal.SIGTERM)
        proc.wait(timeout=12)
    except (ProcessLookupError, subprocess.TimeoutExpired):
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        proc.wait(timeout=5)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--key-file", default=str(ROOT / "or.txt"))
    ap.add_argument("--port", type=int, default=7879)
    ap.add_argument("--receipt", default=str(ROOT / "scratchpad" / "runs" / "or-a-browser-audit.json"))
    args = ap.parse_args()
    if not 7863 <= args.port <= 7899 or not port_free(args.port):
        raise RuntimeError("choose a free test port in 7863–7899")
    browser = shutil.which("agent-browser")
    if not browser:
        raise RuntimeError("agent-browser is required for the Chromium receipt")
    key = Path(args.key_file).read_text().strip()
    if not key:
        raise RuntimeError("the key file is empty")
    APPROVED.mkdir(parents=True, exist_ok=True)
    scratch = Path(tempfile.mkdtemp(prefix="or-a-browser-", dir=APPROVED))
    base = f"http://127.0.0.1:{args.port}"
    env = dict(os.environ, PYTHONPATH=str(ROOT / "local_mlx"), PYTHONDONTWRITEBYTECODE="1", BISTRO_NO_MLX="1",
               BISTRO_OPEN_BROWSER="0", GRADIO_ANALYTICS_ENABLED="False", PORT=str(args.port),
               GRADIO_SERVER_NAME="127.0.0.1", BISTRO_SETTINGS_DIR=str(scratch / "settings"),
               BISTRO_LOCAL_ROOT=str(scratch / "root"), BISTRO_WORK_DIR=str(scratch / "work"),
               OPENROUTER_API_KEY=key)
    app = None
    session = "or-a-browser-live"
    receipt = {"ok": False, "port": args.port}
    try:
        log = (scratch / "app.log").open("w")
        app = subprocess.Popen([str(PYTHON), "-B", "-m", "bistro_local.app"], cwd=ROOT, env=env,
                               stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        wait_http(base + "/api/health")
        jar = http.cookiejar.CookieJar()
        opener = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(jar))
        with opener.open(base + "/", timeout=10):
            pass

        def post(path, body):
            req = urllib.request.Request(base + path, data=json.dumps(body).encode(),
                                         headers={"Content-Type": "application/json"})
            with opener.open(req, timeout=60) as response:
                return json.load(response)

        def rpc(name, args):
            req = urllib.request.Request(base + "/api/rpc", data=json.dumps({"name": name, "args": args}).encode(),
                                         headers={"Content-Type": "application/json"})
            with opener.open(req, timeout=90) as response:
                rows = [json.loads(line) for line in response.read().decode().splitlines() if line.strip()]
            return next(row["value"] for row in rows if row.get("event") == "end")

        post("/api/model/register", {"model": MODEL, "kind": "model", "select": True})
        loaded = rpc("engine.load", {"spec": {"repo": MODEL, "backend": "remote", "precision": "keep"}})
        if not loaded.get("loaded") or loaded.get("backend") != "remote":
            raise RuntimeError("engine.load did not select the remote backend")

        def browser_cmd(*parts, stdin=None):
            proc = subprocess.run([browser, "--session", session, *parts], input=stdin, text=True,
                                  capture_output=True, timeout=45)
            if proc.returncode:
                raise RuntimeError(proc.stderr.strip() or proc.stdout.strip())
            return proc.stdout.strip()

        browser_cmd("open", base + "/")
        active_js = """
(async () => {
  document.querySelector('#or-a-popover-test')?.remove();
  const or = await import('/web/js/openrouter.js');
  const host = document.createElement('div'); host.id = 'or-a-popover-test'; document.body.append(host);
  or.mountOpenRouterPopover(host, { add() {}, watch() {} });
  await new Promise(r => setTimeout(r, 7000));
  const q = host.querySelector('.nx-or-quota');
  return { button: host.querySelector('button')?.textContent || '', quota_text: q?.textContent || '',
           quota_hidden: Boolean(q?.hidden), full_page_boot: Boolean(document.querySelector('#boot')) };
})()
"""
        active = json.loads(browser_cmd("eval", "--stdin", stdin=active_js))
        if active["quota_hidden"] or "free request" not in active["quota_text"] or active["button"] != "Free Models":
            raise RuntimeError("active OpenRouter quota did not render")
        rpc("engine.unload", {})
        after_js = """
(async () => {
  const host = document.querySelector('#or-a-popover-test');
  const deadline = Date.now() + 25000;
  while (Date.now() < deadline) {
    const q = host?.querySelector('.nx-or-quota');
    if (q?.hidden && !q.textContent) break;
    await new Promise(r => setTimeout(r, 250));
  }
  const q = host?.querySelector('.nx-or-quota');
  return { quota_text: q?.textContent || '', quota_hidden: Boolean(q?.hidden) };
})()
"""
        after = json.loads(browser_cmd("eval", "--stdin", stdin=after_js))
        if not after["quota_hidden"] or after["quota_text"]:
            raise RuntimeError("quota did not hide after engine.unload")
        receipt.update(ok=True, active=active, after_unload=after)
        browser_cmd("close")
    finally:
        subprocess.run([browser, "--session", session, "close"], capture_output=True, timeout=15)
        stop(app)
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline and not port_free(args.port):
            time.sleep(.1)
        shutil.rmtree(scratch, ignore_errors=True)
        receipt.update(server_stopped=True, browser_closed=True, port_closed_after=port_free(args.port),
                       scratch_removed=True)
    target = Path(args.receipt)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(receipt, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(receipt, ensure_ascii=False))
    return 0 if receipt["ok"] and receipt["port_closed_after"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
