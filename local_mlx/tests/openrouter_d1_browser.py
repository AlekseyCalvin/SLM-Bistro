#!/usr/bin/env python3
"""Live Chromium acceptance for D1's catalog, account/routing, embeddings and notes."""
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
PYTHON = ROOT / "local_mlx/.venv/bin/python"
RECEIPT = ROOT / "scratchpad/runs/or-d1-browser.json"


def port_free(port: int) -> bool:
    with socket.socket() as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            sock.bind(("127.0.0.1", port)); return True
        except OSError:
            return False


def wait_http(url: str, timeout: float = 90) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=2) as response:
                if json.load(response).get("ready"):
                    return
        except Exception:
            pass
        time.sleep(.25)
    raise RuntimeError("app did not become ready")


def stop(proc) -> None:
    if proc is None or proc.poll() is not None:
        return
    try:
        os.killpg(proc.pid, signal.SIGTERM); proc.wait(timeout=12)
    except (ProcessLookupError, subprocess.TimeoutExpired):
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        proc.wait(timeout=5)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--key-file", default=str(ROOT / "or.txt"))
    ap.add_argument("--port", type=int, default=7877)
    args = ap.parse_args()
    if not 7863 <= args.port <= 7899 or not port_free(args.port):
        raise RuntimeError("choose a free test port in 7863–7899")
    browser = shutil.which("agent-browser")
    if not browser:
        raise RuntimeError("agent-browser is required")
    key = Path(args.key_file).read_text().strip()
    if not key:
        raise RuntimeError("the key file is empty")
    scratch = Path(tempfile.mkdtemp(prefix="bistro-or-d1-browser-", dir="/private/tmp"))
    base = f"http://127.0.0.1:{args.port}"
    env = dict(os.environ, PYTHONPATH=str(ROOT / "local_mlx"), PYTHONDONTWRITEBYTECODE="1", BISTRO_NO_MLX="1",
               BISTRO_OPEN_BROWSER="0", GRADIO_ANALYTICS_ENABLED="False", PORT=str(args.port),
               GRADIO_SERVER_NAME="127.0.0.1", BISTRO_SETTINGS_DIR=str(scratch / "settings"),
               BISTRO_LOCAL_ROOT=str(scratch / "root"), BISTRO_WORK_DIR=str(scratch / "work"),
               OPENROUTER_API_KEY=key)
    app = None
    session = "or-d1-browser-live"
    receipt = {"ok": False, "port": args.port}
    log = None
    try:
        log = (scratch / "app.log").open("w")
        app = subprocess.Popen([str(PYTHON), "-B", "-m", "bistro_local.lean.server"], cwd=ROOT, env=env,
                               stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        wait_http(base + "/api/health")
        jar = http.cookiejar.CookieJar()
        opener = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(jar))
        with opener.open(base + "/", timeout=10):
            pass

        def post(path, body):
            req = urllib.request.Request(base + path, data=json.dumps(body).encode(),
                                         headers={"Content-Type": "application/json"})
            with opener.open(req, timeout=90) as response:
                return json.load(response)

        def rpc(name, args):
            req = urllib.request.Request(base + "/api/rpc", data=json.dumps({"name": name, "args": args}).encode(),
                                         headers={"Content-Type": "application/json"})
            with opener.open(req, timeout=120) as response:
                rows = [json.loads(line) for line in response.read().decode().splitlines() if line.strip()]
            return next(row["value"] for row in rows if row.get("event") == "end")

        def cmd(*parts, stdin=None):
            proc = subprocess.run([browser, "--session", session, *parts], input=stdin, text=True,
                                  capture_output=True, timeout=180)
            if proc.returncode:
                raise RuntimeError(proc.stderr.strip() or proc.stdout.strip())
            return proc.stdout.strip()

        def js(code):
            return json.loads(cmd("eval", "--stdin", stdin=code))

        cmd("set", "viewport", "1440", "900")
        cmd("open", base + "/")
        boot = js("""
        (async () => {
          const deadline = Date.now() + 30000;
          while (Date.now() < deadline && !document.querySelector('[data-pop="or"]')) await new Promise(r => setTimeout(r, 100));
          const reveal = Date.now() + 5000;
          while (Date.now() < reveal && document.querySelector('#boot')) await new Promise(r => setTimeout(r, 100));
          return {ready: !!document.querySelector('[data-pop="or"]'), boot: !!document.querySelector('#boot')};
        })()
        """)
        if not boot["ready"] or boot["boot"]:
            raise RuntimeError(f"full page did not boot: {boot}")
        receipt["boot"] = boot

        opened = js("""
        (async () => {
          document.querySelector('[data-pop="or"]').click();
          await new Promise(r => setTimeout(r, 250));
          const button = [...document.querySelectorAll('button')].find(x => x.textContent.trim().toLowerCase() === 'catalog and account');
          if (!button) return {opened:false};
          button.click();
          const deadline = Date.now() + 30000;
          while (Date.now() < deadline && !document.querySelector('.or-search')) await new Promise(r => setTimeout(r, 100));
          return {opened: !!document.querySelector('.or-search')};
        })()
        """)
        if not opened["opened"]:
            raise RuntimeError("catalog dialog did not open")

        search = js("""
        (async () => {
          const input = document.querySelector('.or-search'); input.value = 'particle'; input.dispatchEvent(new Event('input', {bubbles:true}));
          const deadline = Date.now() + 30000;
          while (Date.now() < deadline) {
            if (document.querySelectorAll('.or-result').length === 2) break;
            await new Promise(r => setTimeout(r, 100));
          }
          return {rows: document.querySelectorAll('.or-result').length, count: document.querySelector('.or-result-count')?.textContent,
                  value: input.value};
        })()
        """)
        if search["rows"] != 2 or search["value"] != "particle":
            raise RuntimeError(f"catalog search failed: {search}")
        receipt["search"] = search

        detail = js("""
        (async () => {
          document.querySelector('.or-result[data-model="particle-ai/particle-1:free"]').click();
          const deadline = Date.now() + 30000;
          while (Date.now() < deadline && !document.querySelector('.or-detail h3')) await new Promise(r => setTimeout(r, 100));
          await new Promise(r => setTimeout(r, 500));
          return {title: document.querySelector('.or-detail h3')?.textContent,
                  actions: [...document.querySelectorAll('.or-detail .or-actions button')].map(x => x.textContent),
                  endpointRows: document.querySelectorAll('.or-detail .or-table-wrap')[1]?.querySelectorAll('tbody tr').length,
                  retention: document.querySelector('.or-detail')?.textContent.includes('Zero data retention'),
                  pricing: document.querySelector('.or-detail')?.textContent.includes('Token prices per million')};
        })()
        """)
        if detail["title"] != "Particle AI: Particle-1" or "Chat" not in detail["actions"] or "Decisions" not in detail["actions"]:
            raise RuntimeError(f"model detail failed: {detail}")
        receipt["model_detail"] = detail
        cmd("screenshot", str(ROOT / "scratchpad/runs/or-d1-catalog.png"))

        account = js("""
        (async () => {
          document.querySelectorAll('.or-tabs button')[1].click();
          const deadline = Date.now() + 30000;
          while (Date.now() < deadline && !document.querySelector('.or-account .or-facts')) await new Promise(r => setTimeout(r, 100));
          const selects = [...document.querySelectorAll('.or-account select')];
          if (selects.length < 2) return {loaded:false, error:document.querySelector('.or-account')?.textContent};
          selects[0].value = 'deny'; selects[1].value = 'latency';
          const checks = [...document.querySelectorAll('.or-account input[type=checkbox]')]; checks[0].checked = false;
          [...document.querySelectorAll('.or-account button')].find(x => x.textContent === 'Save routing').click();
          let routing = {}; const saved = Date.now() + 8000;
          while (Date.now() < saved) {
            routing = await (await fetch('/api/openrouter/routing')).json();
            if (routing.sort === 'latency' && routing.data_collection === 'deny') break;
            await new Promise(r => setTimeout(r, 100));
          }
          await fetch('/api/openrouter/routing?save=1', {method:'POST', headers:{'Content-Type':'application/json'},
            body:JSON.stringify({provider_order:[], allow_fallbacks:true, zdr:false, data_collection:'allow', sort:'auto', models:[]})});
          return {loaded:true, text:document.querySelector('.or-account')?.textContent.slice(0,700), routing,
                  controls:document.querySelectorAll('.or-account input,.or-account select,.or-account button').length};
        })()
        """)
        if not account["loaded"] or account["routing"].get("sort") != "latency" or account["routing"].get("data_collection") != "deny":
            raise RuntimeError(f"account/routing failed: {account}")
        receipt["account"] = account
        cmd("screenshot", str(ROOT / "scratchpad/runs/or-d1-account.png"))

        live_receipt = json.loads((ROOT / "scratchpad/runs/or-d1-live.json").read_text())
        gid = live_receipt["generation"]["runtime"]["generation"]["id"]
        generation = js("""
        (async () => {
          const gid = %s;
          document.querySelectorAll('.or-tabs button')[2].click();
          await new Promise(r => setTimeout(r, 200));
          const input = document.querySelector('.or-generations input'); input.value = gid;
          [...document.querySelectorAll('.or-generations button')][0].click();
          const deadline = Date.now() + 30000;
          while (Date.now() < deadline && !document.querySelector('.or-generation-detail a')) await new Promise(r => setTimeout(r, 100));
          return {text: document.querySelector('.or-generation-detail')?.textContent,
                  link: document.querySelector('.or-generation-detail a')?.href};
        })()
        """ % json.dumps(gid))
        if not generation["link"] or gid not in generation["link"] or "200.000 s" in generation["text"]:
            raise RuntimeError(f"generation lookup failed: {generation}")
        receipt["generation"] = generation

        embedding_search = js("""
        (async () => {
          const deadline = Date.now() + 30000;
          while (Date.now() < deadline && !document.querySelector('.or-tabs button')) await new Promise(r => setTimeout(r, 100));
          document.querySelectorAll('.or-tabs button')[0].click();
          while (Date.now() < deadline && !document.querySelector('.or-search')) await new Promise(r => setTimeout(r, 100));
          const input = document.querySelector('.or-search'); input.value = 'nemotron-3.5-embed-1b'; input.dispatchEvent(new Event('input', {bubbles:true}));
          while (Date.now() < deadline && !document.querySelector('.or-result[data-model="nvidia/nemotron-3.5-embed-1b:free"]')) await new Promise(r => setTimeout(r, 100));
          return {found: !!document.querySelector('.or-result[data-model="nvidia/nemotron-3.5-embed-1b:free"]'),
                  count: document.querySelector('.or-result-count')?.textContent};
        })()
        """)
        if not embedding_search["found"]:
            raise RuntimeError(f"embedding model search failed: {embedding_search}")
        embedding_open = js("""
        (async () => {
          const deadline = Date.now() + 30000;
          document.querySelector('.or-result[data-model="nvidia/nemotron-3.5-embed-1b:free"]').click();
          while (Date.now() < deadline && ![...document.querySelectorAll('.or-detail .or-actions button')].some(x => x.textContent === 'Embeddings')) await new Promise(r => setTimeout(r, 100));
          const button = [...document.querySelectorAll('.or-detail .or-actions button')].find(x => x.textContent === 'Embeddings');
          if (!button) return {opened:false}; button.click();
          while (Date.now() < deadline && !document.querySelector('.or-textarea')) await new Promise(r => setTimeout(r, 100));
          return {opened: !!document.querySelector('.or-textarea')};
        })()
        """)
        if not embedding_open["opened"]:
            raise RuntimeError("embedding workbench did not open")
        embedding = js("""
        (async () => {
          const text = document.querySelector('.or-textarea'); text.value = 'A cat sleeps.\\nA database stores records.';
          [...document.querySelectorAll('[data-eid="nx-or-embeddings-dialog"] button')].find(x => x.textContent === 'Embed texts').click();
          const end = Date.now() + 30000;
          while (Date.now() < end && !document.querySelector('.or-embed-output')?.textContent.includes('Vectors2')) await new Promise(r => setTimeout(r, 100));
          return {output: document.querySelector('.or-embed-output')?.textContent};
        })()
        """)
        if "Vectors2" not in (embedding["output"] or "") or "2048" not in embedding["output"]:
            raise RuntimeError(f"embedding workbench failed: {embedding}")
        receipt["embedding"] = {**embedding_search, **embedding_open, **embedding}

        notes = js("""
        (async () => {
          const {loadNotes} = await import('/web/js/notes.js'); await loadNotes();
          const label = document.querySelector('.or-embed-form .or-label');
          label.dispatchEvent(new MouseEvent('mouseover', {bubbles:true}));
          await new Promise(r => setTimeout(r, 700));
          const sizes = [...document.querySelectorAll('.or-embed-form input,.or-embed-form button,.or-embed-form .or-label')]
            .map(x => parseFloat(getComputedStyle(x).fontSize));
          return {core: document.querySelector('#nx-info-core')?.textContent,
                  title: document.querySelector('#nx-info-title')?.textContent,
                  minFont: Math.min(...sizes), rawJson: !!document.querySelector('.or-embed-form textarea.code')};
        })()
        """)
        if not notes["core"] or notes["minFont"] < 15.75 or notes["rawJson"]:
            raise RuntimeError(f"hover/typography contract failed: {notes}")
        receipt["notes"] = notes

        free = js("""
        (async () => {
          document.querySelector('[data-eid="nx-or-embeddings-dialog"] button[aria-label="Close"]').click();
          document.querySelector('[data-pop="or"]').click(); await new Promise(r => setTimeout(r, 200));
          [...document.querySelectorAll('button')].find(x => x.textContent.trim().toLowerCase() === 'free models').click();
          const deadline = Date.now() + 30000;
          while (Date.now() < deadline && !document.querySelector('.or-search')) await new Promise(r => setTimeout(r, 100));
          while (Date.now() < deadline && document.querySelectorAll('.or-result').length < 20) await new Promise(r => setTimeout(r, 100));
          return {view: document.querySelector('.or-filters select')?.value, rows: document.querySelectorAll('.or-result').length,
                  title: document.querySelector('.nx-dlg-t')?.textContent};
        })()
        """)
        if free["view"] != "free-pinned" or free["rows"] < 20:
            raise RuntimeError(f"Free Models explorer view failed: {free}")
        receipt["free_view"] = free

        renderers = js("""
        (async () => {
          const catalog = await import('/web/js/openrouter_catalog.js');
          const turn = await import('/web/js/openrouter_turn.js');
          const host = document.createElement('div'); document.body.append(host);
          host.append(catalog.renderOpenRouterModelActions(host, {repo:'openrouter:particle-ai/particle-1:free'}));
          host.append(turn.renderOpenRouterTurnUsage({runtime:{generation_id:'gen-fixture-123', provider:'Vendor', cost:0.0001,
            reasoning_tokens:3, cached_tokens:5}}));
          await new Promise(r => setTimeout(r, 900));
          const result = {actions: [...host.querySelectorAll('.or-model-page-actions button')].map(x => x.textContent),
                          usage: host.querySelector('.hx-or-usage')?.textContent,
                          link: host.querySelector('.hx-or-usage-link')?.href};
          host.remove(); return result;
        })()
        """)
        if "Chat" not in renderers["actions"] or "Decisions" not in renderers["actions"] or "generation=gen-fixture-123" not in (renderers["link"] or ""):
            raise RuntimeError(f"model/turn renderers failed: {renderers}")
        receipt["renderers"] = renderers
        receipt.update(ok=True)
        cmd("close")
    finally:
        subprocess.run([browser, "--session", session, "close"], capture_output=True, timeout=20)
        stop(app)
        if log:
            log.close()
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline and not port_free(args.port):
            time.sleep(.1)
        log_text = (scratch / "app.log").read_text(errors="replace") if (scratch / "app.log").exists() else ""
        receipt.update(server_stopped=True, browser_closed=True, port_closed_after=port_free(args.port),
                       scratch_removed=True, key_leaked=(key in json.dumps(receipt) or key in log_text))
        shutil.rmtree(scratch, ignore_errors=True)
    RECEIPT.parent.mkdir(parents=True, exist_ok=True)
    RECEIPT.write_text(json.dumps(receipt, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"ok": receipt["ok"], "receipt": str(RECEIPT), "port_closed": receipt["port_closed_after"],
                      "key_leaked": receipt["key_leaked"]}, indent=2))
    return 0 if receipt["ok"] and receipt["port_closed_after"] and not receipt["key_leaked"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
