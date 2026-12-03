"""Packs: optional components (runtimes, formats, evaluation harnesses, tools) that can be added and removed while the
app runs, with their real on-disk size, and the inventory of everything installed.

Sizes are allocated bytes (`st_blocks * 512`) over each distribution's RECORD files. Answers come from
`importlib.metadata` and `uv`, never from importing a heavy library.

A plan lists what an install adds and what it changes, and each change is judged on what it does: whether it breaks a
requirement of something installed, and whether it touches a library the app is built on (`CORE`). Catalog entries are
components this project chose and tested, so their plans are refused only when a requirement would break. Something
a person adds by name (`plan_requirement`, the extension path) may never downgrade or remove a core library, and may
upgrade only the few in `USER_UPGRADABLE`."""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from importlib import metadata as md
from pathlib import Path

from . import paths
from .lean import state

CATALOG: list[dict] = [
    {"id": "onnx", "title": "ONNX Runtime", "kind": "runtime", "about": "Run .onnx models.",
     "requires": ["onnxruntime>=1.31"], "probe": ["onnxruntime"], "provides": ["format:onnx"],
     "license": "MIT", "source": "https://pypi.org/project/onnxruntime/", "installer": None},
    {"id": "hf-kernels", "title": "Hugging Face Kernels", "kind": "runtime",
     "about": "Load compatible kernels from the Hugging Face Hub.",
     "requires": ["kernels>=0.19.0,<0.21.0"], "probe": ["kernels"], "provides": ["kernel:hugging-face"],
     "license": "Apache-2.0", "source": "https://github.com/huggingface/kernels", "installer": None},
    {"id": "helion", "title": "Helion", "kind": "runtime",
     "about": "Compile Helion kernels for supported GPUs, including experimental Apple Metal.",
     "requires": ["helion==1.6.0"], "probe": ["helion"], "provides": ["kernel:helion"],
     "license": "BSD-3-Clause", "source": "https://github.com/pytorch/helion", "installer": None},
    {"id": "llamacpp", "title": "llama.cpp", "kind": "runtime", "about": "Run GGUF models with the official build.",
     "requires": [], "probe": [], "provides": ["format:gguf"],
     "license": "MIT", "source": "https://github.com/ggml-org/llama.cpp", "installer": "llamacpp"},
    {"id": "llamacpp-turboquant", "title": "llama.cpp TurboQuant+", "kind": "runtime",
     "about": "A llama.cpp build with TurboQuant cache types (turbo2, turbo3, turbo4) for GGUF models.",
     "requires": [], "probe": [], "provides": ["kv:turboquant-gguf"],
     "license": "MIT", "source": "https://github.com/TheTom/llama-cpp-turboquant", "installer": "llamacpp_turbo"},
    {"id": "lm-eval", "title": "lm-evaluation-harness", "kind": "harness", "about": "EleutherAI benchmark tasks.",
     "requires": ["lm-eval>=0.4.13"], "probe": ["lm-eval"], "provides": ["harness:lm-eval"],
     "license": "MIT", "source": "https://pypi.org/project/lm-eval/", "installer": None},
    {"id": "lighteval", "title": "LightEval", "kind": "harness", "about": "Hugging Face benchmark suite.",
     "requires": ["lighteval>=0.13"], "probe": ["lighteval"], "provides": ["harness:lighteval"],
     "license": "MIT", "source": "https://pypi.org/project/lighteval/", "installer": None},
    {"id": "inspect-evals", "title": "Inspect Evals", "kind": "harness", "about": "UK AISI evaluation collection.",
     "requires": ["inspect-evals>=0.28"], "probe": ["inspect-evals"], "provides": ["harness:inspect"],
     "license": "MIT", "source": "https://pypi.org/project/inspect-evals/", "installer": None},
    {"id": "calliope", "title": "Calliope-ts", "kind": "tool", "about": "Scansion of English verse (meter scorer).",
     "requires": ["calliope-ts"], "probe": [], "provides": ["tool:scansion"],
     "license": "Apache-2.0", "source": "https://www.npmjs.com/package/calliope-ts", "installer": "js"},
    {"id": "mergekit", "title": "mergekit", "kind": "tool", "about": "Merge model weights.",
     "requires": ["mergekit>=0.1.5"], "probe": ["mergekit"], "provides": ["tool:merge"],
     "license": "LGPL-3.0", "source": "https://pypi.org/project/mergekit/", "installer": None},
]
BY_ID = {p["id"]: p for p in CATALOG}
# The libraries the app is built on.
CORE = frozenset("""torch torchvision torchaudio transformers tokenizers huggingface-hub safetensors numpy scipy pandas
pyarrow datasets peft trl accelerate optimum-quanto mlx mlx-lm mlx-vlm mlx-lm-lora mlx-audio mlx-embeddings mlx-metal
pydantic pydantic-core jinja2 pillow grpcio fastapi uvicorn sentencepiece protobuf""".split())
USER_UPGRADABLE = frozenset("huggingface-hub tokenizers safetensors datasets peft accelerate".split())
PLAN_TTL = 600.0
_lock = threading.RLock()
_op_lock = threading.Lock()
_sizes: dict[tuple[str, str], int] = {}
_plans: dict[str, tuple[float, dict]] = {}
_op: dict = {"id": None}
_thread: threading.Thread | None = None


def _norm(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def _file() -> Path:
    return paths.SETTINGS_DIR / "packs.json"


def _records() -> dict:
    try:
        return json.loads(_file().read_text())
    except (OSError, ValueError):
        return {}


def _save(rec: dict) -> None:
    f = _file()
    f.parent.mkdir(parents=True, exist_ok=True)
    tmp = f.with_suffix(".tmp")
    tmp.write_text(json.dumps(rec, indent=1, sort_keys=True))
    os.replace(tmp, f)


# ── installed distributions ───────────────────────────────────────────────────
def _dists() -> dict[str, md.Distribution]:
    out: dict[str, md.Distribution] = {}
    for d in md.distributions():
        n = d.metadata["Name"]
        if n:
            out.setdefault(_norm(n), d)
    return out


def _bytes(d: md.Distribution) -> int:
    key = (_norm(d.metadata["Name"]), d.version)
    if key not in _sizes:
        total = 0
        for f in d.files or []:
            try:
                total += os.lstat(d.locate_file(f)).st_blocks * 512
            except OSError:
                pass
        _sizes[key] = total
    return _sizes[key]


def _requires(d: md.Distribution) -> set[str]:
    """Names this distribution needs here (extras off, markers evaluated)."""
    from packaging.requirements import InvalidRequirement, Requirement
    out = set()
    for r in d.requires or []:
        try:
            q = Requirement(r)
        except InvalidRequirement:
            continue
        if q.marker is None or q.marker.evaluate({"extra": ""}):
            out.add(_norm(q.name))
    return out


def _requirers(dists: dict) -> dict[str, set[str]]:
    rev: dict[str, set[str]] = {}
    for n, d in dists.items():
        for r in _requires(d):
            rev.setdefault(r, set()).add(n)
    return rev


def _closure(roots, dists: dict) -> set[str]:
    seen, todo = set(), [r for r in roots if r in dists]
    while todo:
        n = todo.pop()
        if n not in seen:
            seen.add(n)
            todo += [r for r in _requires(dists[n]) if r in dists]
    return seen


# ── llama.cpp builds (the app's own installs; the installer lives in llama_local, which is heavy to import) ─────────
# ── the TurboQuant+ fork: its own folder, so the official build stays the default runtime ────────────────────────────
TURBO_REPO = "TheTom/llama-cpp-turboquant"


def _turbo_root():
    return paths.SETTINGS_DIR / "llamacpp-turboquant"


def _turbo_asset() -> str | None:
    import platform
    m, sysname = platform.machine().lower(), platform.system()
    return {("Darwin", "arm64"): "macos-arm64-metal", ("Linux", "x86_64"): "linux-x64-cpu",
            ("Windows", "amd64"): "windows-x64-cuda12.4"}.get((sysname, m))


def _turbo_builds() -> list[dict]:
    root = _turbo_root()
    out = []
    for d in sorted(root.iterdir()) if root.is_dir() else []:
        srv = next(d.rglob("llama-server"), None) if d.is_dir() else None
        if srv:
            out.append({"name": d.name, "path": str(d), "server": str(srv), "bytes": _tree_bytes(d)})
    return out


def _turbo_install() -> str:
    import tarfile
    import urllib.request
    asset = _turbo_asset()
    if not asset:
        raise RuntimeError("the TurboQuant+ fork publishes no build for this machine")
    with urllib.request.urlopen(f"https://api.github.com/repos/{TURBO_REPO}/releases?per_page=5", timeout=20) as r:
        rel, a = next(((rel, a) for rel in json.load(r) for a in rel.get("assets", [])
                       if a["name"].endswith(f"-{asset}.tar.gz")), (None, None))
    if not rel:
        raise RuntimeError("no recent TurboQuant+ release has a build for this machine")
    dest = _turbo_root() / rel["tag_name"]
    if not next(dest.rglob("llama-server"), None) if dest.is_dir() else True:
        dest.mkdir(parents=True, exist_ok=True)
        part = dest.parent / (dest.name + ".tar.gz.part")
        _publish(f"downloading {a['name']} ({a['size'] / 2**20:.1f} MB)")
        urllib.request.urlretrieve(a["browser_download_url"], part)
        with tarfile.open(part) as t:
            t.extractall(dest, filter="data")
        part.unlink()
        for f in dest.rglob("*"):
            if f.is_file() and (f.name.startswith("llama-") or f.suffix == ".dylib"):
                f.chmod(0o755)
        paths.clean_appledouble(dest)
    srv = next(dest.rglob("llama-server"), None)
    if srv:   # the first launch of a new binary can wait on the system's signature check; warm it before reading --help
        try: subprocess.run([str(srv), "--version"], capture_output=True, timeout=90)
        except (OSError, subprocess.TimeoutExpired): pass
    from .kv_formats import _llama_caps
    caps = _llama_caps(str(srv), srv.stat().st_mtime_ns) if srv else {}
    if not srv or not caps.get("help"):
        shutil.rmtree(dest, ignore_errors=True)
        raise RuntimeError(f"the {rel['tag_name']} archive did not give a working llama-server")
    paths.save_settings(llamacpp_turboquant_bin=str(srv))
    return f"llama.cpp TurboQuant+ {rel['tag_name']} installed in {dest}"


def _llama_builds() -> list[dict]:
    root = paths.SETTINGS_DIR / "llamacpp"
    rows = []
    for d in sorted(root.glob("b*")) if root.is_dir() else []:
        if next(d.rglob("llama-server"), None):
            rows.append({"name": d.name, "path": str(d), "bytes": _tree_bytes(d)})
    return rows


def _tree_bytes(root: Path) -> int:
    total = 0
    for dp, dn, fn in os.walk(root):
        for f in fn + dn:
            try:
                total += os.lstat(os.path.join(dp, f)).st_blocks * 512
            except OSError:
                pass
    return total


# ── status and inventory ──────────────────────────────────────────────────────
def _adopt(rec: dict, dists: dict) -> bool:
    """Record packs that are already installed but unrecorded (their probe distributions only)."""
    changed = False
    for p in CATALOG:
        if p["id"] not in rec and p["probe"] and all(_norm(n) in dists for n in p["probe"]):
            rec[p["id"]] = {"dists": {n: dists[n].version for n in map(_norm, p["probe"])}, "adopted": True,
                            "t": time.time()}
            changed = True
    return changed


def status(check: bool = False) -> list[dict]:
    """Every pack with install state and size. `check=True` also runs the missing install plans."""
    with _lock:
        rec, dists = _records(), _dists()
        if _adopt(rec, dists):
            _save(rec)
        rev = _requirers(dists)
    if check:
        todo = [p["id"] for p in CATALOG if not _installed(p, rec, dists) and _cached(p["id"]) is None]
        ts = [threading.Thread(target=plan, args=(i,)) for i in todo]
        [t.start() for t in ts]
        [t.join() for t in ts]
    return [_row(p, rec, dists, rev) for p in CATALOG]


def _installed(p: dict, rec: dict, dists: dict) -> bool:
    if p["installer"] == "llamacpp":
        return bool(_llama_builds())
    if p["installer"] == "llamacpp_turbo":
        return bool(_turbo_builds())
    if p["installer"] == "js":
        from . import js
        return all(js.installed(n) for n in p["requires"])
    return p["id"] in rec and all(n in dists for n in rec[p["id"]]["dists"])


def _row(p: dict, rec: dict, dists: dict, rev: dict) -> dict:
    row = {k: p[k] for k in ("id", "title", "kind", "about", "requires", "provides", "license", "source", "installer")}
    row |= {"installed": _installed(p, rec, dists), "version": None, "bytes": 0, "removable": False, "needed_by": []}
    if row["installed"] and p["installer"] == "llamacpp":
        b = _llama_builds()
        row |= {"version": ", ".join(x["name"] for x in b), "bytes": sum(x["bytes"] for x in b), "removable": True,
                "builds": b}
    elif row["installed"] and p["installer"] == "llamacpp_turbo":
        b = _turbo_builds()
        row |= {"version": ", ".join(x["name"] for x in b), "bytes": sum(x["bytes"] for x in b), "removable": True}
    elif row["installed"] and p["installer"] == "js":
        from . import js
        row |= {"version": js.installed(p["requires"][0]), "bytes": js.size(), "removable": True}
    elif row["installed"]:
        own = set(rec[p["id"]]["dists"])
        mine = [dists[n] for n in own if n in dists]
        keep = _kept(own, dists, rev, rec, p["id"])
        row |= {"version": next((dists[_norm(n)].version for n in p["probe"] if _norm(n) in dists), None),
                "bytes": sum(_bytes(d) for d in mine),
                "needed_by": sorted(set().union(*[rev.get(n, set()) - (own - keep) for n in keep] or [set()])),
                "removable": bool(own & set(dists) - keep), "dists": sorted(own),
                "adopted": bool(rec[p["id"]].get("adopted"))}
    elif _op.get("id") == p["id"]:
        row["busy"] = _op.get("kind")
    c = _cached(p["id"])
    if c and not row["installed"]:
        row["plan"] = {k: c[k] for k in ("verdict", "message", "blocking", "changes") if k in c}
    return row


def inventory() -> dict:
    """Every installed distribution with allocated bytes, largest first, grouped core / pack:<id> / other."""
    dists, rec = _dists(), _records()
    owner = {n: f"pack:{i}" for i, r in rec.items() for n in r["dists"] if n in dists}
    root = next((n for n in ("slm-bistro",) if n in dists), None)
    core = _closure([root], dists) if root else set()
    rows = [{"name": n, "version": d.version, "bytes": _bytes(d),
             "group": owner.get(n) or ("core" if n in core and n != root else "other")} for n, d in dists.items()]
    rows.sort(key=lambda r: -r["bytes"])
    groups: dict[str, int] = {}
    for r in rows:
        groups[r["group"]] = groups.get(r["group"], 0) + r["bytes"]
    return {"total": sum(r["bytes"] for r in rows), "groups": groups, "dists": rows}


# ── plans ─────────────────────────────────────────────────────────────────────
def _uv() -> list[str]:
    return os.environ.get("BISTRO_UV", "").split() or [sys.executable, "-m", "uv"]


_LINE = re.compile(r"^\s*([+-])\s+(\S+?)==(\S+)")


def _cached(pid: str) -> dict | None:
    hit = _plans.get(pid)
    return hit[1] if hit and time.time() - hit[0] < PLAN_TTL else None


def _ver(v: str):
    from packaging.version import InvalidVersion, Version
    try:
        return Version(v)
    except InvalidVersion:
        return None


def _breaks(name: str, to: str | None, dists: dict, leaving: set) -> list[str]:
    """Installed distributions whose requirement on `name` the new version (None = removed) would not meet."""
    from packaging.requirements import InvalidRequirement, Requirement
    out = []
    for n, d in dists.items():
        if n == name or n in leaving:
            continue
        for line in d.requires or []:
            try:
                r = Requirement(line)
            except InvalidRequirement:
                continue
            if _norm(r.name) != name or (r.marker is not None and not r.marker.evaluate({"extra": ""})):
                continue
            if to is None or not r.specifier.contains(to, prereleases=True):
                out.append(f"{n} requires {r.name}{r.specifier}")
    return out


def judge(plus: dict, minus: dict, user: bool) -> dict:
    """Weigh an install plan (`plus` name → new version, `minus` name → version leaving).

    changes: every installed distribution that would change, with its direction, whether it is a core library, and the
    installed requirements the change would break. verdict: "blocked" when a requirement breaks; for something a
    person adds (`user`), also when a core library would be downgraded or removed, or upgraded outside
    USER_UPGRADABLE."""
    dists = _dists()
    leaving = {n for n in minus if n not in plus}
    changes, why = [], []
    for n, old in minus.items():
        new = plus.get(n)
        a, b = _ver(old), _ver(new) if new else None
        direction = "remove" if new is None else "down" if (a and b and b < a) else "up"
        c = {"name": n, "from": old, "to": new, "direction": direction, "core": n in CORE,
             "breaks": _breaks(n, new, dists, set(minus))}
        changes.append(c)
        if c["breaks"]:
            why.append(f"{n} {old} to {new or 'removed'} breaks " + "; ".join(c["breaks"][:3]))
        elif user and c["core"] and (direction != "up" or n not in USER_UPGRADABLE):
            why.append(f"{n} is a core library and would be " + {"down": f"downgraded to {new}", "remove": "removed",
                                                                 "up": f"upgraded to {new}"}[direction])
    add = [{"name": n, "version": v} for n, v in plus.items() if n not in minus]
    msg = f"adds {len(add)} packages"
    if changes:
        msg += " · changes " + ", ".join(f"{c['name']} {c['from']} → {c['to'] or 'removed'}" for c in changes)
    return {"add": add, "changes": changes, "blocking": [c for c in changes if c["breaks"]] if not user else
            [c for c in changes if c["breaks"] or (c["core"] and (c["direction"] != "up" or c["name"] not in USER_UPGRADABLE))],
            "verdict": "blocked" if why else "ok", "message": "; ".join(why) if why else msg}


def _dry(requires: list[str]) -> tuple[dict, dict] | str:
    r = subprocess.run(_uv() + ["pip", "install", "--python", sys.executable, "--dry-run", *requires],
                       capture_output=True, text=True)
    if r.returncode:
        return (r.stderr.strip().splitlines() or ["uv failed"])[-1][:300]
    plus, minus = {}, {}
    for line in (r.stderr + r.stdout).splitlines():
        m = _LINE.match(line)
        if m:
            (plus if m[1] == "+" else minus)[_norm(m[2])] = m[3]
    return plus, minus


def plan_requirement(requirement: str) -> dict:
    """The plan for something a person names (a PyPI requirement or a git URL), judged by the user rules."""
    got = _dry([requirement])
    if isinstance(got, str):
        return {"id": requirement, "verdict": "error", "add": [], "changes": [], "blocking": [], "message": got}
    return {"id": requirement} | judge(*got, user=True)


def plan(pid: str) -> dict:
    """What installing the pack would do. verdict: ok | blocked | installed | error."""
    p = BY_ID.get(pid)
    if p is None:
        return {"id": pid, "verdict": "error", "message": f"no pack named {pid}"}
    rec, dists = _records(), _dists()
    none = {"add": [], "changes": [], "blocking": []}
    if _installed(p, rec, dists):
        return {"id": pid, "verdict": "installed", "message": "already installed"} | none
    if p["installer"] == "llamacpp":
        return {"id": pid, "verdict": "ok", "message": "downloads the official build"} | none
    if p["installer"] == "llamacpp_turbo":
        return ({"id": pid, "verdict": "ok", "message": "downloads the fork's release build into its own folder; the official build stays the default"}
                if _turbo_asset() else {"id": pid, "verdict": "error", "message": "the fork publishes no build for this machine"}) | none
    if p["installer"] == "js":
        from . import js
        ok = bool(js.runtime()["installer"])
        return {"id": pid, "verdict": "ok" if ok else "error",
                "message": "an npm package in the app's JavaScript folder; no Python package changes" if ok
                else "needs Node 20 or newer, or Bun"} | none
    got = _dry(p["requires"])
    out = ({"id": pid, "verdict": "error", "message": got} | none) if isinstance(got, str) else {"id": pid} | judge(*got, user=False)
    _plans[pid] = (time.time(), out)
    return out


# ── install and remove ────────────────────────────────────────────────────────
def _publish(line: str = "", state_: str = "running") -> None:
    op = None if _op.get("id") is None else {k: _op.get(k) for k in ("id", "kind")} | {"state": state_, "line": line}
    state.publish("packs", {"op": op, "packs": status()})


def _begin(pid: str, kind: str, work) -> dict:
    global _thread
    if not _op_lock.acquire(blocking=False):
        return {"error": f"busy with {_op.get('kind')} {_op.get('id')}"}
    _op.update(id=pid, kind=kind)
    _plans.pop(pid, None)

    def run():
        try:
            work()
            _publish("done", "done")
        except Exception as exc:
            _publish(str(exc)[:300], "error")
        finally:
            _plans.clear()
            _op.update(id=None, kind=None)
            _op_lock.release()
            state.publish("packs", {"op": None, "packs": status()})
    _thread = threading.Thread(target=run, name=f"packs-{kind}", daemon=True)
    _thread.start()
    return {"started": True, "id": pid, "kind": kind}


def _uv_run(args: list[str]) -> None:
    proc = subprocess.Popen(_uv() + args, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    tail = []
    for line in proc.stdout:
        line = line.strip()
        if line:
            tail.append(line)
            _publish(line)
    if proc.wait():
        raise RuntimeError(tail[-1] if tail else "uv failed")


def install(pid: str) -> dict:
    p = BY_ID.get(pid)
    if p is None:
        return {"error": f"no pack named {pid}"}
    pl = plan(pid)
    if pl["verdict"] != "ok":
        return {"error": pl["message"], "verdict": pl["verdict"], "blocking": pl.get("blocking", [])}

    def work():
        if p["installer"] == "llamacpp":
            from . import llama_local
            _publish("looking for the newest build")
            _publish(llama_local.install(progress=_publish))
            return
        if p["installer"] == "llamacpp_turbo":
            _publish(_turbo_install())
            return
        if p["installer"] == "js":
            from . import js
            _publish(f"installed {p['requires'][0]} {js.add(p['requires'][0])}")
            return
        before = {n: d.version for n, d in _dists().items()}
        _uv_run(["pip", "install", "--python", sys.executable, *p["requires"]])
        md.MetadataPathFinder.invalidate_caches()
        after = {n: d.version for n, d in _dists().items()}
        added = {n: v for n, v in after.items() if n not in before}
        changed = {n: [before[n], v] for n, v in after.items() if n in before and before[n] != v}
        with _lock:
            rec = _records()
            rec[pid] = {"dists": added, "changed": changed, "t": time.time()}
            _save(rec)
    return _begin(pid, "install", work)


def _kept(own: set, dists: dict, rev: dict, rec: dict, pid: str) -> set:
    """Of the pack's installed distributions, those that must stay: required by something outside the removal set,
    or recorded by another pack."""
    other = {n for i, r in rec.items() if i != pid for n in r["dists"]}
    gone = set(own) & set(dists)
    while True:
        keep = {n for n in gone if n in other or rev.get(n, set()) - gone}
        if not keep:
            return (set(own) & set(dists)) - gone
        gone -= keep


def remove(pid: str) -> dict:
    p = BY_ID.get(pid)
    if p is None:
        return {"error": f"no pack named {pid}"}
    rec, dists = _records(), _dists()
    if not _installed(p, rec, dists):
        return {"error": "not installed"}
    if p["installer"] == "llamacpp":
        def work():
            freed = 0
            for b in _llama_builds():
                freed += b["bytes"]
                shutil.rmtree(b["path"], ignore_errors=True)
            _publish(f"freed {freed} bytes")
        return _begin(pid, "remove", work)
    if p["installer"] == "llamacpp_turbo":
        def work():
            freed = 0
            for b in _turbo_builds():
                freed += b["bytes"]
                shutil.rmtree(b["path"], ignore_errors=True)
            paths.save_settings(llamacpp_turboquant_bin="")
            _publish(f"freed {freed} bytes")
        return _begin(pid, "remove", work)
    if p["installer"] == "js":
        def work():
            from . import js
            before = js.size()
            for n in p["requires"]:
                js.remove(n)
            _publish(f"freed {before - js.size()} bytes")
        return _begin(pid, "remove", work)
    own = set(rec[pid]["dists"])
    keep = _kept(own, dists, _requirers(dists), rec, pid)
    gone = (own & set(dists)) - keep
    if not gone:
        needed = sorted(set().union(*[_requirers(dists).get(n, set()) for n in own]) - own)
        return {"error": "still needed by " + ", ".join(needed or ["another pack"])}

    def work():
        freed = sum(_bytes(dists[n]) for n in gone if n in dists)
        _uv_run(["pip", "uninstall", "--python", sys.executable, *sorted(gone)])
        md.MetadataPathFinder.invalidate_caches()
        with _lock:
            rec2 = _records()
            left = {n: v for n, v in rec2[pid]["dists"].items() if n not in gone}
            if left:
                rec2[pid]["dists"] = left
            else:
                rec2.pop(pid, None)
            _save(rec2)
        _publish(f"freed {freed} bytes")
    out = _begin(pid, "remove", work)
    return out | {"dists": sorted(gone), "kept": sorted(keep)} if out.get("started") else out


def need(capability: str) -> str | None:
    """The pack that provides a capability such as "format:onnx", for "this model needs ONNX: add it?" offers."""
    return next((p["id"] for p in CATALOG if capability in p["provides"]), None)


def wait() -> None:
    """Block until the running install or remove ends (for the command line and tests)."""
    t = _thread
    if t:
        t.join()


# ── routes ────────────────────────────────────────────────────────────────────
def _arg(q, body, key="id") -> str:
    return str((q.get(key) or [body.get(key, "")])[0])


ROUTES = {
    "/api/packs/status": lambda q, b: {"packs": status(check=bool((q.get("check") or [b.get("check")])[0])),
                                       "op": {k: _op.get(k) for k in ("id", "kind")}},
    "/api/packs/inventory": lambda q, b: inventory(),
    "/api/packs/plan": lambda q, b: plan(_arg(q, b)),
    "/api/packs/install": lambda q, b: install(_arg(q, b)),
    "/api/packs/remove": lambda q, b: remove(_arg(q, b)),
}


def main(argv: list[str]) -> int:
    cmd, arg = (argv + ["", ""])[:2]
    if cmd == "status":
        out = status(check="--check" in argv)
    elif cmd == "inventory":
        out = inventory()
    elif cmd == "plan" and arg:
        out = plan(arg)
    elif cmd in ("install", "remove") and arg:
        out = (install if cmd == "install" else remove)(arg)
        if out.get("started"):
            wait()
            out = next(r for r in status() if r["id"] == arg) | {"done": cmd}
    else:
        print("usage: python -m bistro_local.packs status [--check] | inventory | plan <id> | install <id> | remove <id>"[:118])
        return 2
    print(json.dumps(out, indent=1, default=str))
    return 1 if isinstance(out, dict) and out.get("error") else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
