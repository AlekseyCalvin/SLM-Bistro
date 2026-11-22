"""Model cards for the page (`/api/card`): the README.md and config.json of a Hub repo, or of a folder on this Mac.

Standard library only. A Hub id is read from huggingface.co with `HF_TOKEN` as a bearer when it is set; redirects to any
other host are refused so the token never leaves Hugging Face. Only a plain `owner/name` id or an existing local path
is accepted; results are cached in memory."""
from __future__ import annotations

import os
import re
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

TTL = 600.0
LIMIT = 600_000
FILES = ("README.md", "config.json")
_ID = re.compile(r"^[A-Za-z0-9][\w.-]{0,95}/[\w.-]{1,96}$")
_cache: dict[str, tuple[float, dict]] = {}
_lock = threading.Lock()


class _SameSite(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        host = urllib.parse.urlsplit(newurl).hostname or ""
        if host != "huggingface.co" and not host.endswith((".huggingface.co", ".hf.co")):
            return None
        return super().redirect_request(req, fp, code, msg, headers, newurl)


_OPEN = urllib.request.build_opener(_SameSite)


def _get(url: str) -> tuple[int, str | None]:
    head = {"User-Agent": "slm-bistro"}
    if os.environ.get("HF_TOKEN"):
        head["Authorization"] = "Bearer " + os.environ["HF_TOKEN"]
    try:
        with _OPEN.open(urllib.request.Request(url, headers=head), timeout=15) as r:
            return 200, r.read(LIMIT + 1)[:LIMIT].decode("utf-8", "replace")
    except urllib.error.HTTPError as exc:
        return exc.code, None
    except (urllib.error.URLError, OSError) as exc:
        raise ConnectionError(f"could not reach huggingface.co: {getattr(exc, 'reason', exc)}")


def _hub(repo: str) -> dict:
    got: dict[str, tuple[int, str | None]] = {}

    def one(name):
        try:
            got[name] = _get(f"https://huggingface.co/{repo}/raw/main/{name}")
        except ConnectionError as exc:
            got[name] = (0, str(exc))
    ts = [threading.Thread(target=one, args=(n,)) for n in FILES]
    [t.start() for t in ts]
    [t.join() for t in ts]
    out = {"repo": repo, "source": "hub", "url": f"https://huggingface.co/{repo}",
           "readme": got["README.md"][1] if got["README.md"][0] == 200 else None,
           "config": got["config.json"][1] if got["config.json"][0] == 200 else None}
    if out["readme"] is None and out["config"] is None:
        codes = {c for c, _ in got.values()}
        if 0 in codes:
            out["error"] = next(t for c, t in got.values() if c == 0)
        elif codes & {401, 403}:
            out["error"] = "Private or gated: no access with the current HF_TOKEN."
        else:
            out["error"] = "No README.md or config.json on the Hub for this id."
    return out


def _local(path: Path) -> dict:
    d = path if path.is_dir() else path.parent
    out = {"repo": str(path), "source": "local", "url": "", "readme": None, "config": None}
    for name, key in (("README.md", "readme"), ("config.json", "config")):
        try:
            out[key] = (d / name).read_bytes()[:LIMIT].decode("utf-8", "replace")
        except OSError:
            pass
    if out["readme"] is None and out["config"] is None:
        out["error"] = f"No README.md or config.json in {d}."
    return out


def card(repo: str) -> dict:
    repo = (repo or "").strip()
    if repo.startswith(("/", "~", "./", "../")):
        p = Path(repo).expanduser()
        return _local(p) if p.exists() else {"repo": repo, "error": "That path does not exist."}
    if not _ID.match(repo):
        return {"repo": repo, "error": "Not a Hub id (owner/name) or a path on this Mac."}
    with _lock:
        hit = _cache.get(repo)
    if hit and time.time() - hit[0] < TTL:
        return hit[1]
    out = _hub(repo)
    if not out.get("error"):
        with _lock:
            _cache[repo] = (time.time(), out)
    return out


def api_card(q, body):
    return card(str((q.get("repo") or [body.get("repo", "")])[0]))


ROUTES = {"/api/card": api_card}
