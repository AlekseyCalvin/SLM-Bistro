#!/usr/bin/env python3
"""Browser proof for the real proxy chat component against a running live proxy session."""
from __future__ import annotations

import argparse
import http.cookiejar
import json
from pathlib import Path
import subprocess
import time
import urllib.request


def _browser(*args: str, stdin: str | None = None) -> str:
    proc = subprocess.run(["agent-browser", "--session", "or-b-proxy-live", *args], input=stdin,
                          capture_output=True, text=True, timeout=60)
    if proc.returncode:
        raise RuntimeError(proc.stderr.strip() or proc.stdout.strip())
    return proc.stdout.strip()


def _proxy_status(page, base):
    req = urllib.request.Request(base + "/api/proxy-agent", data=b"{}", headers={"Content-Type": "application/json"})
    try:
        with page.open(req, timeout=10) as response:
            return json.load(response).get("session")
    except urllib.error.HTTPError as exc:
        if exc.code == 503:
            return None
        raise


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--port", type=int, default=7881)
    ap.add_argument("--receipt", default="scratchpad/runs/or-b-proxy-browser-live.json")
    ap.add_argument("--screenshot", default="scratchpad/runs/or-b-proxy-browser-live.png")
    args = ap.parse_args(argv)
    base = f"http://127.0.0.1:{args.port}"
    jar = http.cookiejar.CookieJar()
    page = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(jar))
    ready = time.monotonic() + 1200
    while True:
        try:
            with page.open(base + "/", timeout=10):
                pass
            break
        except Exception:
            if time.monotonic() >= ready:
                raise
            time.sleep(0.5)
    anonymous = urllib.request.build_opener()
    try:
        anonymous.open(urllib.request.Request(base + "/api/proxy-agent", data=b"{}",
                                              headers={"Content-Type": "application/json"}), timeout=10)
        anonymous_ok = False
    except urllib.error.HTTPError as exc:
        anonymous_ok = exc.code == 403
    deadline = time.monotonic() + 300
    session = None
    while time.monotonic() < deadline:
        current = _proxy_status(page, base)
        if current:
            session = current
        if session and session.get("state") in {"running", "paused", "awaiting_approval", "done"}:
            break
        time.sleep(0.5)
    if not session:
        raise RuntimeError("no live proxy session appeared")
    progress_deadline = time.monotonic() + 300
    while time.monotonic() < progress_deadline:
        current = _proxy_status(page, base)
        if current:
            session = current
        if not session or session.get("state") not in {"running", "paused", "awaiting_approval"} or session.get("jobs"):
            break
        time.sleep(0.5)
    _browser("open", base + "/")
    _browser("eval", "--stdin", stdin="""(async () => {
      const old = document.getElementById('or-b-live-chat');
      if (old) old.remove();
      const chat = document.createElement('div');
      chat.id = 'or-b-live-chat';
      document.body.replaceChildren(chat);
      const mod = await import('/web/js/proxy_agent.js');
      window.__orBProxyCleanup = mod.mountProxyProgress(chat);
      return 'mounted';
    })()""")
    _browser("wait", "#nx-proxy-agent:not([hidden])")
    text = _browser("get", "text", "#nx-proxy-agent")
    _browser("eval", "window.__orBProxyInitial = document.querySelector('#nx-proxy-agent')?.textContent")
    _browser("wait", "--fn", "document.querySelector('#nx-proxy-agent')?.textContent !== window.__orBProxyInitial")
    after = _browser("get", "text", "#nx-proxy-agent")
    transition = after != text
    raw_jobs = _browser("eval", "--stdin", stdin="JSON.stringify(Array.from(document.querySelectorAll('#nx-proxy-agent .pa-job')).map(n => n.textContent))")
    jobs = json.loads(raw_jobs or "[]")
    if isinstance(jobs, str):
        jobs = json.loads(jobs)
    Path(args.screenshot).parent.mkdir(parents=True, exist_ok=True)
    null_raw = _browser("eval", "Array.from(document.querySelector('#nx-proxy-agent').childNodes).some(n => n.nodeType === 3 && n.textContent === 'null')")
    null_value = json.loads(null_raw)
    null_text = null_value is True or str(null_value).lower() == "true"
    _browser("screenshot", str(Path(args.screenshot).resolve()))
    _browser("close")
    import re
    host_path_visible = bool(re.search(r"/(?:Users|private|var|tmp|Volumes|home)/", text + after))
    ok = bool("Proxy agent" in text and session.get("jobs") and not null_text
              and transition and anonymous_ok and not host_path_visible)
    receipt = {"ok": ok, "port": args.port, "session_id": session.get("id"), "state": session.get("state"),
               "anonymous_control_rejected": anonymous_ok, "host_path_visible": host_path_visible,
               "activity": session.get("activity"), "jobs": jobs, "text": text, "after": after,
               "dom_transition": transition, "null_text_node": null_text, "screenshot": args.screenshot}
    target = Path(args.receipt)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(receipt, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"ok": ok, "receipt": str(target), "jobs": receipt["jobs"]}, ensure_ascii=False))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
