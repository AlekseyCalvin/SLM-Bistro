"""Scoring one-shot Three.js scenes: a generated answer must hold one complete HTML file that uses only the allowed
Three.js core module, parses, runs without errors and draws something.

Checks, each 0 or 1 (all are reported; `score` is 1 only when every gate passes):
  html        a complete document was found (fenced or bare, `<html … </html>`)
  imports     every module specifier, import map entry and script src is an allowed URL (default: the cdnjs core
              module of three.js 0.160.0) or the bare `three` mapped to one
  syntax      `node --check` accepts every inline script (skipped, counted as passing, without Node)
  runs        in headless Chromium: no uncaught error or rejected promise, a canvas exists, animation frames ran (3 s of real time)
  drawn       the screenshot is not one flat colour (more than 3 % of pixels away from the dominant colour)
  no_loop     the raw answer does not end in a repeated loop and repeats few 20-word spans
  finished    generation stopped on its own (not at the token limit, not cut by the loop guard)

The page is served from 127.0.0.1 with the allowed module URL answered from a local copy (fetched once from that
URL), so rendering needs no network after the first run. Without a Chromium-family browser, `runs` and `drawn`
are skipped and reported as such. Writes `<name>.html`, `<name>.png` and `<name>.json` when given a folder.
"""
from __future__ import annotations

import functools
import http.server
import json
import os
import re
import shutil
import subprocess
import tempfile
import threading
import urllib.request
from pathlib import Path

THREE_URL = "https://cdnjs.cloudflare.com/ajax/libs/three.js/0.160.0/three.module.min.js"
GATES = ("html", "imports", "syntax", "runs", "drawn", "no_loop", "finished")
_SPECIAL = re.compile(r"<\|[^|]*\|>")


# ── extraction ───────────────────────────────────────────────────────────────────────────────────────────────

def strip_thinking(text: str) -> tuple[str, bool]:
    """Text after the reasoning block, and whether a reasoning block was left open."""
    if "</think>" in text:
        return text.split("</think>", 1)[1], False
    if "<think>" in text:
        return "", True
    return text, False


def extract_html(text: str) -> str:
    text, _ = strip_thinking(text)
    text = _SPECIAL.sub("", text)
    for m in re.finditer(r"```(?:html|HTML)?[ \t]*\n(.*?)```", text, re.S):
        body = m.group(1).strip()
        if "<html" in body.lower() or "<!doctype" in body.lower():
            return body
    low = text.lower()
    starts = [i for i in (low.find("<!doctype html"), low.find("<html")) if i >= 0]
    if not starts:
        return ""
    body = text[min(starts):]
    end = body.lower().rfind("</html>")
    return body[:end + 7] if end >= 0 else ""


# ── static checks ────────────────────────────────────────────────────────────────────────────────────────────

_SCRIPT = re.compile(r"<script\b([^>]*)>(.*?)</script\s*>", re.S | re.I)
_SPEC = re.compile(r"""(?:\bimport\s*(?:[\w*{}\s,$]+\s*from\s*)?|\bimport\s*\(\s*|\bexport\s*[\w*{}\s,$]*\s*from\s*)['"]([^'"]+)['"]""")


def scripts(html: str) -> list[tuple[str, str]]:
    """(attributes, body) of every script element."""
    return [(m.group(1), m.group(2)) for m in _SCRIPT.finditer(html)]


def import_targets(html: str) -> list[str]:
    """Every URL or specifier the page loads code from."""
    out = []
    for attrs, body in scripts(html):
        src = re.search(r"""\bsrc\s*=\s*['"]([^'"]+)['"]""", attrs, re.I)
        if src:
            out.append(src.group(1))
        if re.search(r"""type\s*=\s*['"]importmap['"]""", attrs, re.I):
            try:
                imports = json.loads(body).get("imports", {})
                out += [f"importmap:{k}={v}" for k, v in imports.items()]
            except ValueError:
                out.append("importmap:<invalid json>")
        else:
            out += _SPEC.findall(body)
    return out


def imports_ok(html: str, allowed: list[str]) -> tuple[bool, list[str]]:
    mapped = {}
    bad = []
    for t in import_targets(html):
        if t.startswith("importmap:"):
            k, _, v = t[len("importmap:"):].partition("=")
            mapped[k] = v
            if v not in allowed:
                bad.append(t)
    for t in import_targets(html):
        if t.startswith("importmap:"):
            continue
        if t in allowed or (t in mapped and mapped[t] in allowed):
            continue
        bad.append(t)
    return not bad, bad


def node_bin() -> str | None:
    try:
        from .. import js
        rt = js.runtime()
        exe = rt.get("path") if rt.get("kind") == "node" else None
        if exe and Path(exe).exists():
            return exe
    except Exception:
        pass
    return shutil.which("node")


def syntax_ok(html: str) -> tuple[bool | None, str]:
    node = node_bin()
    if not node:
        return None, "no node"
    with tempfile.TemporaryDirectory(prefix="bistro-3js-") as d:
        for i, (attrs, body) in enumerate(scripts(html)):
            if re.search(r"\bsrc\s*=", attrs, re.I) or not body.strip():
                continue
            if re.search(r"""type\s*=\s*['"](importmap|application/json|x-shader/[\w-]+|text/plain)['"]""", attrs, re.I):
                continue
            module = re.search(r"""type\s*=\s*['"]module['"]""", attrs, re.I)
            f = Path(d) / (f"s{i}.mjs" if module else f"s{i}.js")
            f.write_text(body)
            r = subprocess.run([node, "--check", str(f)], capture_output=True, text=True, timeout=30)
            if r.returncode != 0:
                lines = [ln for ln in r.stderr.splitlines() if ln.strip()]
                return False, " | ".join(lines[-3:])[:400]
    return True, ""


def repetition(text: str) -> dict:
    """Share of distinct 20-word spans, and whether the tail is a loop (a span of 24+ characters repeated 6+ times
    back to back in the last 4,000 characters)."""
    words = text.split()
    grams = [" ".join(words[i:i + 20]) for i in range(max(0, len(words) - 20))]
    distinct = len(set(grams)) / len(grams) if len(grams) >= 30 else 1.0
    tail = text[-4000:]
    loop = bool(re.search(r"(.{24,400}?)\1{5,}", tail, re.S))
    return {"distinct_20gram": round(distinct, 3), "tail_loop": loop}


# ── rendering ────────────────────────────────────────────────────────────────────────────────────────────────

def browser() -> str | None:
    """A Chromium-family binary with headless mode: env BISTRO_CHROME, installed browsers, Playwright's shell."""
    env = os.environ.get("BISTRO_CHROME")
    if env and Path(env).exists():
        return env
    home = Path.home()
    cands = [Path("/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"),
             Path("/Applications/Chromium.app/Contents/MacOS/Chromium"),
             Path("/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge"),
             Path("/Applications/Brave Browser.app/Contents/MacOS/Brave Browser"),
             Path("/Applications/Brave Browser Beta.app/Contents/MacOS/Brave Browser Beta")]
    for base in (home / "Library/Caches/ms-playwright", home / ".cache/ms-playwright"):
        cands += sorted(base.glob("chromium_headless_shell-*/chrome-headless-shell-*/chrome-headless-shell"), reverse=True)
        cands += sorted(base.glob("chromium-*/chrome-mac*/Chromium.app/Contents/MacOS/Chromium"), reverse=True)
    for name in ("chromium", "google-chrome", "chrome-headless-shell"):
        w = shutil.which(name)
        if w:
            cands.append(Path(w))
    return next((str(c) for c in cands if c.exists()), None)


def local_module(url: str = THREE_URL) -> Path:
    """A local copy of an allowed module URL (downloaded on first use)."""
    from .. import paths
    base = Path(getattr(paths, "SETTINGS_DIR", Path.home() / ".bistro_local")) / "js" / "assets"
    name = re.sub(r"[^A-Za-z0-9._-]+", "_", url.split("://", 1)[-1])
    f = base / name
    if not f.is_file() or f.stat().st_size < 1000:
        f.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(url, timeout=60) as r:
            data = r.read()
        tmp = f.with_suffix(".part")
        tmp.write_bytes(data)
        tmp.replace(f)
    return f


PROBE = """<script>
(function(){var E=[],F=0;function s(){var d=document.documentElement,c=document.querySelectorAll('canvas'),gl=0;
c.forEach(function(x){try{if(x.getContext('webgl2')||x.getContext('webgl'))gl++}catch(e){}});
d.setAttribute('data-bistro-errors',JSON.stringify(E.slice(0,8)));d.setAttribute('data-bistro-frames',F);
d.setAttribute('data-bistro-canvas',c.length);}
addEventListener('error',function(e){E.push(String(e.message||e.type)+(e.filename?' @'+e.filename.split('/').pop()+':'+e.lineno:''));s()},true);
addEventListener('unhandledrejection',function(e){E.push('unhandled rejection: '+String(e.reason&&e.reason.message||e.reason));s()});
var ce=console.error;console.error=function(){E.push('console.error: '+Array.prototype.join.call(arguments,' ').slice(0,200));s();return ce.apply(console,arguments)};
var r=window.requestAnimationFrame.bind(window);window.requestAnimationFrame=function(cb){return r(function(t){F++;cb(t)})};
setInterval(s,100);addEventListener('load',s);})();
</script>"""


class _Server:
    """A loopback HTTP server for one folder."""

    def __init__(self, root: Path):
        handler = functools.partial(_Quiet, directory=str(root))
        self.httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
        self.port = self.httpd.server_address[1]
        self.t = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self.t.start()

    def close(self):
        self.httpd.shutdown()
        self.httpd.server_close()


class _Quiet(http.server.SimpleHTTPRequestHandler):
    def log_message(self, *a):
        pass


class _CDP:
    """Headless Chromium over the DevTools protocol (websockets' sync client): navigate, collect exceptions and
    console errors as they happen, read page state, take a screenshot."""

    def __init__(self, exe: str):
        import time
        self.prof = tempfile.mkdtemp(prefix="bistro-chrome-")
        flags = ["--headless", "--no-first-run", "--no-default-browser-check", "--hide-scrollbars", "--mute-audio",
                 "--use-angle=swiftshader", "--enable-unsafe-swiftshader", "--ignore-gpu-blocklist",
                 "--window-size=960,640", "--remote-debugging-port=0", f"--user-data-dir={self.prof}", "about:blank"]
        self.proc = subprocess.Popen([exe, *flags], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        port_file = Path(self.prof) / "DevToolsActivePort"
        t0 = time.time()
        while not port_file.is_file() or not port_file.read_text().strip():
            if time.time() - t0 > 20 or self.proc.poll() is not None:
                self.close()
                raise RuntimeError("headless browser did not start")
            time.sleep(0.05)
        port = int(port_file.read_text().split()[0])
        pages, t1 = [], time.time()
        while not pages:   # the first page target can appear a moment after the port file
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/json/list", timeout=10) as r:
                pages = [t for t in json.loads(r.read()) if t.get("type") == "page"]
            if pages:
                break
            if time.time() - t1 > 10:
                req = urllib.request.Request(f"http://127.0.0.1:{port}/json/new?about:blank", method="PUT")
                with urllib.request.urlopen(req, timeout=10) as r:
                    pages = [json.loads(r.read())]
                break
            time.sleep(0.1)
        from websockets.sync.client import connect
        self.ws = connect(pages[0]["webSocketDebuggerUrl"], max_size=64 * 2**20, open_timeout=10)
        self.n, self.events = 0, []

    def call(self, method: str, params: dict | None = None, timeout: float = 30):
        self.n += 1
        mid = self.n
        self.ws.send(json.dumps({"id": mid, "method": method, "params": params or {}}))
        while True:
            msg = json.loads(self.ws.recv(timeout=timeout))
            if msg.get("id") == mid:
                if "error" in msg:
                    raise RuntimeError(f"{method}: {msg['error'].get('message')}")
                return msg.get("result", {})
            self.events.append(msg)

    def pump(self, seconds: float):
        import time
        end = time.time() + seconds
        while (left := end - time.time()) > 0:
            try:
                self.events.append(json.loads(self.ws.recv(timeout=left)))
            except TimeoutError:
                break

    def errors(self) -> list[str]:
        out = []
        for e in self.events:
            m, p = e.get("method"), e.get("params", {})
            if m == "Runtime.exceptionThrown":
                d = p.get("exceptionDetails", {})
                ex = d.get("exception", {})
                out.append((ex.get("description") or d.get("text") or "exception").splitlines()[0][:240])
            elif m == "Runtime.consoleAPICalled" and p.get("type") == "error":
                out.append("console.error: " + " ".join(str(a.get("value", a.get("description", ""))) for a in p.get("args", []))[:240])
            elif m == "Log.entryAdded" and p.get("entry", {}).get("level") == "error":
                en = p["entry"]
                if en.get("source") in ("network", "javascript"):
                    out.append(f"{en.get('source')}: {en.get('text', '')[:200]} {en.get('url', '')[-60:]}".strip())
        return out

    def close(self):
        try:
            self.ws.close()
        except Exception:
            pass
        if self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.proc.kill()
        shutil.rmtree(self.prof, ignore_errors=True)


def drawn_share(png: Path) -> float:
    """Share of pixels farther than 12 levels (any channel) from the most common colour."""
    from PIL import Image
    im = Image.open(png).convert("RGB")
    im.thumbnail((320, 320))
    px = list(im.getdata())
    if not px:
        return 0.0
    from collections import Counter
    mode = Counter(p for p in px).most_common(1)[0][0]
    off = sum(1 for p in px if max(abs(p[0] - mode[0]), abs(p[1] - mode[1]), abs(p[2] - mode[2])) > 12)
    return off / len(px)


def render(html: str, allowed: list[str], png: Path | None = None, budget_ms: int = 3000) -> dict:
    exe = browser()
    if not exe:
        return {"render": "skipped: no Chromium-family browser found (set BISTRO_CHROME)"}
    with tempfile.TemporaryDirectory(prefix="bistro-3js-page-") as d:
        root = Path(d)
        page = html
        for i, url in enumerate(allowed):
            try:
                local = local_module(url)
            except Exception as e:
                return {"render": f"skipped: could not fetch {url}: {type(e).__name__}"}
            name = f"_m{i}_{local.name}"
            shutil.copyfile(local, root / name)
            page = page.replace(url, "/" + name)
        page = re.sub(r"(<head\b[^>]*>)", r"\1" + PROBE.replace("\\", "\\\\"), page, count=1, flags=re.I) \
            if re.search(r"<head\b", page, re.I) else PROBE + page
        (root / "index.html").write_text(page)
        srv = _Server(root)
        cdp = None
        try:
            cdp = _CDP(exe)
            for dom in ("Page", "Runtime", "Log"):
                cdp.call(f"{dom}.enable")
            cdp.call("Page.navigate", {"url": f"http://127.0.0.1:{srv.port}/index.html"})
            cdp.pump(budget_ms / 1000)   # setup, then a few seconds of animation frames
            state = cdp.call("Runtime.evaluate", {"expression": "[document.documentElement.getAttribute('data-bistro-frames'),"
                                                  "document.querySelectorAll('canvas').length]", "returnByValue": True})
            frames, canvases = (state.get("result", {}).get("value") or [0, 0])
            out = {"errors": [e for e in cdp.errors() if "favicon.ico" not in e][:8], "frames": int(frames or 0),
                   "canvases": int(canvases or 0), "probe": True}
            if png is not None:
                import base64
                shot = cdp.call("Page.captureScreenshot", {"format": "png"})
                png.write_bytes(base64.b64decode(shot["data"]))
                out["drawn_share"] = round(drawn_share(png), 4)
            return out
        except Exception as e:
            return {"errors": [f"render harness: {type(e).__name__}: {e}"[:240]], "frames": 0, "canvases": 0,
                    "probe": False, "harness_error": True}
        finally:
            if cdp is not None:
                cdp.close()
            srv.close()


# ── the scorer ───────────────────────────────────────────────────────────────────────────────────────────────

def score(text: str, finish: str = "", allowed: list[str] | None = None, out_dir: str | Path | None = None,
          name: str = "sample", render_page: bool = True) -> dict:
    allowed = list(allowed or [THREE_URL])
    body, open_think = strip_thinking(text or "")
    html = extract_html(text or "")
    rep = repetition(text or "")
    res = {"chars": len(text or ""), "html_chars": len(html), "open_thinking": open_think, **rep,
           "finish": finish or "?"}
    g = {k: 0.0 for k in GATES}
    g["html"] = float(bool(html) and "</html>" in html.lower())
    g["finished"] = float(finish not in ("length", "loop"))
    if finish == "loop":
        rep["tail_loop"] = True
        res["tail_loop"] = True
    g["no_loop"] = float(not rep["tail_loop"] and rep["distinct_20gram"] >= 0.5)
    if html:
        ok, bad = imports_ok(html, allowed)
        g["imports"] = float(ok)
        res["bad_imports"] = bad[:6]
        syn, why = syntax_ok(html)
        g["syntax"] = 1.0 if syn is None else float(syn)
        res["syntax_note"] = why
        if render_page and g["html"] and g["syntax"]:
            png = None
            if out_dir:
                Path(out_dir).mkdir(parents=True, exist_ok=True)
                png = Path(out_dir) / f"{name}.png"
            r = render(html, allowed, png)
            res.update(r)
            if "render" in r and "errors" not in r:
                res["render_skipped"] = True
            else:
                g["runs"] = float(not r.get("errors") and r.get("canvases", 0) > 0 and r.get("frames", 0) > 0)
                g["drawn"] = float(r.get("drawn_share", 0.0) > 0.03)
    res.update({k: v for k, v in g.items()})
    gates = [k for k in GATES if not (res.get("render_skipped") and k in ("runs", "drawn"))]
    res["score"] = float(all(g[k] for k in gates))
    res["gates_passed"] = sum(int(g[k]) for k in gates)
    res["gates"] = len(gates)
    res["_metric_keys"] = list(gates)
    if out_dir:
        d = Path(out_dir)
        d.mkdir(parents=True, exist_ok=True)
        if html:
            (d / f"{name}.html").write_text(html)
        (d / f"{name}.txt").write_text(text or "")
        (d / f"{name}.json").write_text(json.dumps(res, indent=1))
    return res
