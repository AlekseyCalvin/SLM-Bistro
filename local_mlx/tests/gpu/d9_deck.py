#!/usr/bin/env python3
"""Live receipt for D9's speed deck: Automatic speculation, its chosen method and live acceptance.

Starts the real lean app on a test port, loads the cached MLX model with
`speculative.mode = auto`, runs one page chat through `harness.chat.send` (the
same RPC the composer uses), then opens the deck in Chromium and checks:

  * the Speculative decoding control selects Automatic;
  * the readout under it names the chosen route and carries the measured acceptance;
  * its hover note resolves from web/notes.json (core, body, source);
  * a screenshot of the deck is saved.

Receipt: scratchpad/runs/d9-deck.json. Ports 7863-7899, scratch removed after.
"""
from __future__ import annotations

import argparse
import http.cookiejar
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
PYTHON = ROOT / "local_mlx" / ".venv" / "bin" / "python"
MODEL = "/Volumes/soonRICO/bistro_local/quantized/Spark-X2.6_ThreeJS_v2_1.7B_r32_2epochs-fcc9bd9e8114"


def port_free(port: int) -> bool:
    with socket.socket() as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            sock.bind(("127.0.0.1", port))
            return True
        except OSError:
            return False


def wait_http(url: str, timeout: float = 120) -> dict:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=3) as response:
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
        proc.wait(timeout=20)
    except (ProcessLookupError, subprocess.TimeoutExpired):
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        proc.wait(timeout=5)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--port", type=int, default=7891)
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--receipt", default=str(ROOT / "scratchpad" / "runs" / "d9-deck.json"))
    ap.add_argument("--shot", default=str(ROOT / "scratchpad" / "runs" / "d9-deck.png"))
    args = ap.parse_args()
    if not 7863 <= args.port <= 7899 or not port_free(args.port):
        raise RuntimeError("choose a free test port in 7863-7899")
    browser = shutil.which("agent-browser")
    if not browser:
        raise RuntimeError("agent-browser is required for the deck receipt")
    scratch = Path(tempfile.mkdtemp(prefix="bistro-d9-deck-", dir="/private/tmp"))
    base = f"http://127.0.0.1:{args.port}"
    env = dict(os.environ, PYTHONPATH=str(ROOT / "local_mlx"), PYTHONDONTWRITEBYTECODE="1",
               BISTRO_OPEN_BROWSER="0", BISTRO_SETTINGS_DIR=str(scratch / "settings"),
               BISTRO_LOCAL_ROOT=str(scratch / "root"), BISTRO_WORK_DIR=str(scratch / "work"),
               PORT=str(args.port), GRADIO_SERVER_NAME="127.0.0.1", GRADIO_ANALYTICS_ENABLED="False")
    app = None
    session = "d9-deck-live"
    receipt = {"ok": False, "port": args.port, "model": args.model}
    try:
        log = (scratch / "app.log").open("w")
        app = subprocess.Popen([str(PYTHON), "-B", "-m", "bistro_local.app"], cwd=ROOT, env=env,
                               stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        wait_http(base + "/api/health")
        jar = http.cookiejar.CookieJar()
        opener = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(jar))
        with opener.open(base + "/", timeout=15):
            pass

        def post(path, body, timeout=60):
            req = urllib.request.Request(base + path, data=json.dumps(body).encode(),
                                         headers={"Content-Type": "application/json"})
            with opener.open(req, timeout=timeout) as response:
                return json.load(response)

        def rpc(name, params, timeout=1200):
            req = urllib.request.Request(base + "/api/rpc", data=json.dumps({"name": name, "args": params}).encode(),
                                         headers={"Content-Type": "application/json"})
            data, end = [], None
            with opener.open(req, timeout=timeout) as response:
                for line in response:
                    line = line.decode().strip()
                    if not line:
                        continue
                    row = json.loads(line)
                    if row.get("event") == "data":
                        data.append(row["data"])
                    elif row.get("event") == "end":
                        end = row.get("value")
                    elif row.get("event") == "error":
                        raise RuntimeError(f"{name}: {row.get('message')} {row.get('action')}")
            return end, data

        post("/api/model/register", {"model": args.model, "kind": "model", "select": True})
        loaded, _ = rpc("engine.load", {"spec": {"repo": args.model, "backend": "mlx", "precision": "keep",
                                                  "speculative": {"mode": "auto", "tokens": 4}}})
        spec = (loaded.get("execution") or {}).get("speculative") or {}
        receipt["load"] = {k: spec.get(k) for k in ("mode", "rung", "auto", "repo", "pending", "reason", "candidates")}
        if not spec.get("auto") or spec.get("mode") != "prompt lookup":
            raise RuntimeError(f"auto did not resolve to prompt lookup: {spec}")
        chat, events = rpc("harness.chat.send", {
            "session_id": None, "message": "Repeat this line: one two three four five.",
            "attachments": [], "settings": {"temperature": 0, "max_new_tokens": 48, "reasoning": "off",
                                            "tools_enabled": False, "max_rounds": 1}}, timeout=900)
        text = "".join(str(e.get("delta") or "") for e in events if isinstance(e, dict) and e.get("type") == "text")
        usage = next((e for e in events if isinstance(e, dict) and e.get("type") == "usage"), {})
        receipt["chat"] = {"chars": len(text), "usage": usage, "events": len(events)}
        status, _ = rpc("engine.spec_status", {"repo": args.model, "backend": "mlx"})
        receipt["status"] = {k: status.get(k) for k in
                             ("rung", "label", "mode", "samples", "acceptance", "tok_s", "plain_tok_s",
                              "drafted", "accepted", "reason", "lost", "guard", "chosen")}
        if not (status.get("chosen") or {}).get("auto"):
            raise RuntimeError("the engine state does not carry the automatic choice")

        def browser_cmd(*parts, stdin=None):
            proc = subprocess.run([browser, "--session", session, *parts], input=stdin, text=True,
                                  capture_output=True, timeout=90)
            if proc.returncode:
                raise RuntimeError(proc.stderr.strip() or proc.stdout.strip())
            return proc.stdout.strip()

        browser_cmd("open", base + "/")
        deck_js = """
(async () => {
  const deadline = Date.now() + 60000;
  while (!document.querySelector('#bar-model button') && Date.now() < deadline)
    await new Promise(r => setTimeout(r, 250));
  const buttons = [...document.querySelectorAll('#bar-model button')];
  const setup = buttons.find(b => /^(model|setup)\\b/i.test(b.textContent.trim()));
  setup?.click();
  const panel = document.querySelector('#mpanel');
  for (let i = 0; i < 120 && (panel?.hidden || !panel.querySelector('.dl-seg')); i++)
    await new Promise(r => setTimeout(r, 250));
  const specSeg = panel.querySelector('.dk-spec .dl-seg');
  const checked = specSeg?.querySelector('[aria-checked="true"]')?.textContent.trim() || '';
  const readout = panel.querySelector('[data-note="bistro.speculation-live"]');
  const notes = await import('/web/js/notes.js');
  await notes.loadNotes();
  const resolved = readout ? notes.noteFor(readout) : null;
  return { buttons: buttons.map(b => b.textContent.trim()).slice(0, 12), checked,
           readout: readout?.textContent || '', note: resolved ? { core: resolved.core, body: resolved.body,
           source: resolved.source } : null, hidden: Boolean(panel?.hidden) };
})()
"""
        deck = json.loads(browser_cmd("eval", "--stdin", stdin=deck_js))
        receipt["deck"] = deck
        if deck.get("checked") != "Automatic":
            raise RuntimeError(f"the deck does not select Automatic: {deck.get('checked')!r}")
        readout = deck.get("readout", "")
        if "prompt lookup" not in readout or not ("% accepted" in readout or "acceptance pending" in readout):
            raise RuntimeError(f"the readout does not name the chosen route with its acceptance: {readout!r}")
        if not deck.get("note") or not deck["note"].get("core") or not deck["note"].get("source"):
            raise RuntimeError("the readout's hover note did not resolve from notes.json")
        Path(args.shot).parent.mkdir(parents=True, exist_ok=True)
        shot = browser_cmd("screenshot", args.shot)
        receipt["screenshot"] = str(args.shot)
        browser_cmd("close")
        receipt["ok"] = True
    finally:
        subprocess.run([browser, "--session", session, "close"], capture_output=True, timeout=20)
        stop(app)
        deadline = time.monotonic() + 8
        while time.monotonic() < deadline and not port_free(args.port):
            time.sleep(.1)
        shutil.rmtree(scratch, ignore_errors=True)
        receipt.update(server_stopped=True, port_closed_after=port_free(args.port),
                       scratch_removed=not scratch.exists())
    target = Path(args.receipt)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(receipt, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(receipt, ensure_ascii=False, indent=2))
    return 0 if receipt["ok"] and receipt["port_closed_after"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
