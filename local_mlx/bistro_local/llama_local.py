"""llama.cpp on this machine: the Space's backend (`bistro.llamacpp`: GGUF lookup, conversion, `llama-server`, the
OpenAI-style chat stream) with the newest `llama-server` found here, the flags that build actually has, and every
layer on the GPU (Metal on Apple silicon).

Builds come from SETTINGS (a pinned folder), the app's own installs (`~/.bistro_local/llamacpp/b<N>`, official
release archives), Homebrew or PATH; the highest build number wins unless one is pinned. Flags are read from that
binary's `--help`, so an older build (for example Homebrew's) gets its own spellings. GGUF files go through the Hub
cache like any download; the binaries stay on the internal disk."""
from __future__ import annotations

import atexit
import json
import os
import platform
import re
import shutil
import signal
import subprocess
import tarfile
import time
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

from bistro import llamacpp as L
from bistro.chat import STOP_EVENT, rebuild_display_history
from bistro.engine import ReasoningCapability
from bistro.telemetry import log_space

from . import macmon, paths
from . import tools as TL

ROOT = paths.SETTINGS_DIR / "llamacpp"
METAL = platform.system() == "Darwin" and platform.machine() == "arm64"
LABEL = "llama.cpp · Metal (GGUF)" if METAL else "llama.cpp (GGUF)"
ASSET = {("Darwin", "arm64"): "macos-arm64", ("Darwin", "x86_64"): "macos-x64",
         ("Linux", "x86_64"): "ubuntu-x64"}.get((platform.system(), platform.machine()))
GB = 1 << 30
KV_OPTIONS = {}
LORAS: list[tuple[str, float]] = []   # (GGUF adapter, scale) for the next server start


def lora_gguf(path: str, token: str | None = None) -> str:
    """A LoRA in llama.cpp's format: a .gguf adapter as it is; a PEFT LoRA converted once with llama.cpp's own
    convert_lora_to_gguf.py from the source archive of the running build (cached by the adapter's files)."""
    import hashlib
    import sys
    from . import adapters
    p = Path(path).expanduser()
    if p.suffix.lower() == ".gguf" and p.is_file():
        return str(p)
    info = adapters.inspect(path, token=token)
    if info.get("type") != "lora" or info.get("format") == "mlx":
        raise ValueError(f"llama.cpp runs LoRA adapters; {info.get('label') or 'this adapter'} needs the Torch or MLX backend.")
    local = Path(info.get("path") or path)
    if not local.is_dir():
        from huggingface_hub import snapshot_download
        repo, _, sub = str(path).partition("::")
        local = Path(snapshot_download(repo, token=token, allow_patterns=[(sub + "/" if sub else "") + "adapter_*"]))
        local = local / sub if sub else local
    files = sorted(local.glob("adapter_*"))
    stamp = hashlib.sha256(repr([(f.name, f.stat().st_size, f.stat().st_mtime_ns) for f in files]).encode()).hexdigest()[:24]
    out = paths.FAST / "llama-lora" / f"{stamp}.gguf"
    if out.is_file():
        return str(out)
    binaries()   # sets the build whose converter matches the binaries
    script, gguf_py = L._converter()
    script = os.path.join(os.path.dirname(script), "convert_lora_to_gguf.py")
    out.parent.mkdir(parents=True, exist_ok=True)
    part = out.with_suffix(".part.gguf")
    base = info.get("base_model") or ""
    cmd = [sys.executable, script, "--outfile", str(part), "--outtype", "f16", str(local)]
    if base and Path(base).expanduser().is_dir():
        cmd[2:2] = ["--base", str(Path(base).expanduser())]
    env = dict(os.environ, PYTHONPATH=gguf_py + os.pathsep + os.environ.get("PYTHONPATH", ""))
    if token:
        env["HF_TOKEN"] = token
    r = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=1800)
    if r.returncode or not part.is_file():
        part.unlink(missing_ok=True)
        tail = (r.stderr or r.stdout).strip().splitlines()[-1:] or ["no output"]
        raise RuntimeError("llama.cpp could not convert this LoRA: " + tail[0][:240])
    part.replace(out)
    log_space("LLAMACPP", f"Converted LoRA {path} to {out}")
    return str(out)
GPU = {"layers": -1}             # -1: every layer on the GPU; 0: CPU only
PREFER = ["Q4_K_M", "Q4_K_S", "Q5_K_M", "Q4_0", "IQ4_XS", "Q5_K_S", "Q6_K", "Q8_0", "Q3_K_M", "IQ3_M", "F16", "BF16"]
_INFO: dict[tuple[str, float], dict] = {}
_GGUF_REPO: dict[str, bool] = {}
LAST: dict = {}

L.ROOT = str(ROOT)
L.LLAMA.log_path = str(ROOT / "server.log")
L.CPU_THREADS = macmon.N_P or os.cpu_count() or 4


def is_mode(load_mode: str) -> bool:
    return str(load_mode or "").startswith("llama.cpp")


# ── binaries ──────────────────────────────────────────────────────────────────
def _candidates() -> list[tuple[str, str]]:
    """(llama-server path, where it came from): a pinned folder, the app's installs, Homebrew, PATH."""
    out: list[tuple[str, str]] = []
    pin = str(paths.settings().get("llamacpp_bin", "") or "").strip()
    if pin:
        p = Path(pin).expanduser()
        out.append((str(p / "llama-server" if p.is_dir() else p), "pinned in PREFS"))
    for d in sorted(ROOT.glob("b*"), key=lambda d: int(re.sub(r"\D", "", d.name) or 0), reverse=True):
        hit = next(d.rglob("llama-server"), None)
        if hit:
            out.append((str(hit), "app install"))
    for s in ("/opt/homebrew/bin/llama-server", "/usr/local/bin/llama-server", shutil.which("llama-server") or ""):
        if s:
            out.append((s, "Homebrew" if "/homebrew/" in s or s.startswith("/usr/local/bin") else "PATH"))
    seen, good = set(), []
    for p, w in out:
        rp = os.path.realpath(p)
        if rp not in seen and os.path.isfile(rp) and os.access(rp, os.X_OK):
            seen.add(rp)
            good.append((p, w))
    return good


def info(server: str) -> dict:
    """Build number and flag spellings of one llama-server, read from the binary itself (cached per file)."""
    key = (os.path.realpath(server), os.path.getmtime(server))
    if key not in _INFO:
        def run(*a):
            try:
                r = subprocess.run([server, *a], capture_output=True, text=True, timeout=30)
                return r.stdout + r.stderr
            except Exception:
                return ""
        v, h = run("--version"), run("--help")
        # "version: 6100 (65c797c4)" up to mid 2026, then "version: 0.8.0-dev (build 12064, commit …)"
        m = re.search(r"build (\d+)", v) or re.search(r"version:\s*(\d+)\s*\(", v)
        fa = next((ln for ln in h.splitlines() if "--flash-attn" in ln), "")
        _INFO[key] = {"build": int(m.group(1)) if m else 0, "ok": bool(h),
                      "flags": {"fa_value": "auto" in fa or "[on|off" in fa, "ngl": "--n-gpu-layers" in h,
                                "jinja": "--jinja" in h, "reasoning": "--reasoning-format" in h,
                                "no_webui": "--no-webui" in h, "ngld": "--n-gpu-layers-draft" in h,
                                "fit": "--fit-target" in h, "cache_reuse": "--cache-reuse" in h,
                                "cache_ram": "--cache-ram" in h, "slot_save": "--slot-save-path" in h,
                                "mtp": "--spec-type" in h and "draft-mtp" in h,
                                "ngram": "--spec-type" in h and "ngram-simple" in h and "--spec-ngram-simple-size-n" in h,
                                "spec_n_max": "--spec-draft-n-max" in h,
                                "draft_p_min": "--spec-draft-p-min" in h,
                                "no_shift": "--no-context-shift" in h, "device": "--device <" in h,
                                "lora_pairs": "FNAME:SCALE" in h}}
    return _INFO[key]


def choose() -> dict | None:
    """Use the TurboQuant pack only for a requested fork codec."""
    if any(str(KV_OPTIONS.get(side, "")).startswith("turbo") for side in ("k", "v")):
        from .kv_formats import turbo_llama_build
        row = turbo_llama_build()
        if row:
            return {**row, **info(row["server"])}
    rows = [dict(server=p, source=w, **info(p)) for p, w in _candidates()]
    rows = [r for r in rows if r["ok"]]
    pinned = [r for r in rows if r["source"].startswith("pinned")]
    return (pinned or sorted(rows, key=lambda r: -r["build"]) or [None])[0]


def binaries() -> dict[str, str]:
    c = choose()
    if c is None:
        raise RuntimeError("llama.cpp is not installed. ◉ PREFS → runtimes → Install llama.cpp (the official build), "
                           "or `brew install llama.cpp`.")
    d = os.path.dirname(c["server"])
    L.BUILD = f"b{c['build']}"   # the converter archive must match the binaries
    return {f: os.path.join(d, f) for f in os.listdir(d) if f.startswith("llama-")}


L.binaries = binaries


def latest_release() -> tuple[str, str, int]:
    """(tag, download URL, bytes) of the newest official build for this machine."""
    if not ASSET:
        raise RuntimeError(f"no official llama.cpp build for {platform.system()} {platform.machine()}")
    with urllib.request.urlopen("https://api.github.com/repos/ggml-org/llama.cpp/releases?per_page=10", timeout=20) as r:
        for rel in json.load(r):
            for a in rel.get("assets", []):
                if a["name"] == f"llama-{rel['tag_name']}-bin-{ASSET}.tar.gz":
                    return rel["tag_name"], a["browser_download_url"], int(a["size"])
    raise RuntimeError("no release with a build for this machine among the last ten")


def install(progress=None) -> str:
    """Download and unpack the newest official build into ~/.bistro_local/llamacpp/<tag>."""
    tag, url, size = latest_release()
    dest = ROOT / tag
    if next(dest.rglob("llama-server"), None) if dest.is_dir() else None:
        return f"llama.cpp {tag} is already installed in {dest}"
    ROOT.mkdir(parents=True, exist_ok=True)
    tgz = ROOT / f"{tag}.tar.gz.part"
    if progress:
        progress(f"downloading {url} ({size / 2**20:.1f} MB)")
    urllib.request.urlretrieve(url, tgz)
    with tarfile.open(tgz) as t:
        t.extractall(dest, filter="data")
    tgz.unlink()
    for p in dest.rglob("*"):
        if p.is_file() and (p.name.startswith("llama-") or p.suffix == ".dylib"):
            p.chmod(0o755)
    srv = next(dest.rglob("llama-server"), None)
    if srv is None or not info(str(srv))["ok"]:
        shutil.rmtree(dest, ignore_errors=True)
        raise RuntimeError(f"the {tag} archive did not give a working llama-server")
    log_space("LLAMACPP", f"Installed llama.cpp {tag} in {dest}")
    return f"✓ llama.cpp {tag} installed ({info(str(srv))['build']}) in {dest}"


def status() -> list[list[str]]:
    """Rows for SETTINGS: every llama-server found, the one in use first."""
    use = choose()
    rows = []
    for p, w in _candidates():
        i = info(p)
        rows.append(["● in use" if use and os.path.realpath(p) == os.path.realpath(use["server"]) else "",
                     f"b{i['build']}" if i["build"] else "?", w, p.replace(str(Path.home()), "~", 1)])
    return sorted(rows, key=lambda r: r[0] == "")


# ── GGUF detection and choice ─────────────────────────────────────────────────
def wants(repo: str, gguf_file: str, token: str | None) -> bool:
    """True when the model is a GGUF: a file was named, a local .gguf path, or a Hub repo of GGUF files only."""
    if (gguf_file or "").strip() or str(repo).lower().endswith(".gguf"):
        return True
    if os.path.isdir(repo):
        files = os.listdir(repo)
    else:
        if repo in _GGUF_REPO:
            return _GGUF_REPO[repo]
        try:
            from huggingface_hub import HfApi
            files = HfApi(token=token or None).list_repo_files(repo)
        except Exception:
            return False
    # GGUF hosts often ship a config.json too; what matters is that the GGUFs are the only weights
    is_gguf = any(f.lower().endswith(".gguf") for f in files) and not any(
        f.endswith((".safetensors", ".bin", ".pt", ".pth", ".npz")) for f in files)
    _GGUF_REPO[repo] = is_gguf
    return is_gguf


_pick_exact = L._pick


def _pick(files: list[str], quant: str, explicit: str = "") -> str | None:
    """The requested quant, else the closest one the repo has (a GGUF repo rarely carries every type)."""
    hit = _pick_exact(files, quant, explicit)
    if hit or explicit:
        return hit
    order = [quant] + [q for q in PREFER if q != quant]
    for q in order:
        hit = _pick_exact(files, q)
        if hit:
            return hit
    return None


L._pick = _pick


# ── server ────────────────────────────────────────────────────────────────────
def _free_port(start: int = 8089) -> int:
    import socket
    configured = os.environ.get("BISTRO_LLAMACPP_PORT")
    ports = [int(configured)] if configured else range(start, start + 40)
    for p in ports:
        with socket.socket() as s:
            s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                s.bind(("127.0.0.1", p))
                return p
            except OSError:
                continue
    raise OSError("No free llama.cpp port")


def _reap_stale() -> None:
    """A llama-server this app started before it was killed outright still holds memory and a port."""
    f = ROOT / "server.pid"
    try:
        pid = int(f.read_text())
        name = subprocess.run(["ps", "-o", "comm=", "-p", str(pid)], capture_output=True, text=True).stdout
        if "llama-server" in name:
            os.kill(pid, signal.SIGTERM)
            log_space("LLAMACPP", f"Stopped a llama-server left from an earlier run (pid {pid})")
    except Exception:
        pass
    f.unlink(missing_ok=True)


class LocalLlamaServer(L.LlamaServer):
    def __init__(self):
        super().__init__()
        self.build, self.where, self.gpu, self.mem_note = 0, "", False, ""
        self.specular = ""

    def args(self, bins, path, rope_mode, rope_factor, draft_repo, spec_tokens, token):
        from . import headroom
        gpu = GPU["layers"] != 0
        need, room, _ = headroom.describe_load(f"llama.cpp {os.path.basename(str(path))}",
                                               {"GGUF": os.path.getsize(path)}, gpu=gpu)
        c = choose()
        fl = c["flags"]
        self.build, self.where = c["build"], c["source"]
        kv = KV_OPTIONS.get("k", L.LSET.kv_type)
        vv = KV_OPTIONS.get("v", L.LSET.kv_type)
        n = str(int(L.CPU_THREADS))
        a = [bins["llama-server"], "-m", path, "--host", "127.0.0.1", "--port", str(L.PORT), "-t", n, "-tb", n,
             "-c", str(L.LSET.ctx), "-np", "1"]
        a += ["--jinja"] if fl["jinja"] else []
        a += ["--reasoning-format", "deepseek"] if fl["reasoning"] else []
        a += ["--no-webui"] if fl["no_webui"] else []
        self.gpu = fl["ngl"] and GPU["layers"] != 0
        if GPU["layers"] == 0 and fl["device"]:
            a += ["--device", "none"]
        self.mem_note = ""
        if GPU["layers"] < 0 and fl.get("fit") and headroom.mode() == "fit":
            # llama.cpp fits GPU layers and MoE expert placement itself (--fit adjusts only unset arguments, so
            # no -ngl). Its margin is set so the GPU part stays within the headroom; the rest is mmapped from disk.
            rec = headroom.working_set()
            margin = max(1024, (rec - room) >> 20) if rec else 1024
            a += ["--fit", "on", "--fit-target", str(int(margin))]
            if need > room:
                self.mem_note = (f"⚙ fitted by llama.cpp --fit (needs {need / GB:.1f} GB, {max(room, 0) / GB:.1f} GB free: "
                                 f"the rest is read from the mmapped file)")
        elif fl["ngl"]:
            a += ["-ngl", "all" if GPU["layers"] < 0 and fl.get("fit") else "999" if GPU["layers"] < 0 else str(GPU["layers"])]
            if need > room:
                self.mem_note = f"⚠ needs ~{need / GB:.1f} GB, {max(room, 0) / GB:.1f} GB free: macOS will compress or swap other apps"
        quantized_v = vv not in ("f16", "bf16", "f32")
        if fl["fa_value"]:
            a += ["-fa", "on" if quantized_v else "auto"]
        elif quantized_v or self.gpu:
            a += ["-fa"]
        a += ["--cache-type-k", kv, "--cache-type-v", vv]
        if KV_OPTIONS and fl["no_shift"]:
            a += ["--no-context-shift"]
        if fl["cache_reuse"] and KV_OPTIONS.get("reuse"):
            a += ["--cache-reuse", "256"]
        if KV_OPTIONS and fl["cache_ram"]:
            a += ["--cache-ram", str(KV_OPTIONS.get("hot_mb", 0) if KV_OPTIONS.get("reuse") else 0)]
        if fl["slot_save"] and KV_OPTIONS.get("reuse") and KV_OPTIONS.get("cold_gb"):
            from hashlib import sha256
            p = Path(path)
            stamp = p.stat()
            identity = (str(p.resolve()), stamp.st_size, stamp.st_mtime_ns, self.build, kv, vv, rope_mode, rope_factor)
            self.slot_root = paths.FAST / "kv" / "llama" / sha256(repr(identity).encode()).hexdigest()[:32]
            self.slot_root.mkdir(parents=True, exist_ok=True)
            a += ["--slot-save-path", str(self.slot_root)]
        else:
            self.slot_root = None
        if fl["mtp"] and KV_OPTIONS.get("mtp"):
            a += ["--spec-type", "draft-mtp"]
            a += ["--spec-draft-n-max", str(int(KV_OPTIONS["mtp"]))] if fl.get("spec_n_max") else ["--draft-max", str(int(KV_OPTIONS["mtp"]))]
            self.specular = f"MTP k≤{int(KV_OPTIONS['mtp'])}"
        elif fl.get("ngram") and KV_OPTIONS.get("ngram"):
            # the build's own n-gram sizes (lookup 12, draft 48) measured 3.1x on a repetitive prompt;
            # narrowing the draft length below the default disabled drafting entirely, so the page's
            # draft-token dial is not applied here.
            a += ["--spec-type", KV_OPTIONS["ngram"]]
            self.specular = "n-gram"
        else:
            self.specular = ""

        if LORAS and fl.get("lora_pairs"):   # newer builds: one flag, FNAME:SCALE pairs joined by commas
            a += ["--lora-scaled", ",".join(f"{lora}:{float(scale)}" for lora, scale in LORAS)]
        else:
            for lora, scale in LORAS:
                a += ["--lora-scaled", lora, str(float(scale))]
        if rope_mode in ("linear", "yarn", "dynamic") and float(rope_factor) > 1.0:
            a += ["--rope-scaling", "linear" if rope_mode == "linear" else "yarn", "--rope-scale", str(float(rope_factor))]
        self.draft = ""
        if draft_repo:
            dpath, dsrc = L.resolve(draft_repo, "Q8_0", "", token)
            a += ["-md", dpath, "--draft-max", str(int(spec_tokens) or 8), "--draft-min", "1", "-cd", str(L.LSET.ctx)]
            a += ["-ngld", "999"] if (fl["ngld"] and self.gpu) else ["-td", n]
            self.draft = dsrc
        return a

    def load(self, *a, **k):
        self._load_args, self._load_kwargs = a, k
        config = (dict(KV_OPTIONS), GPU["layers"], tuple(LORAS))
        if self.running and getattr(self, "_cache_config", None) != config:
            self.stop()
        if not self.running:
            _reap_stale()
            L.PORT = _free_port()
        out = super().load(*a, **k)
        self._cache_config = config
        if self.proc is not None:
            (ROOT / "server.pid").write_text(str(self.proc.pid))
        return out

    def ensure_context(self, needed, ceiling):
        if needed <= L.LSET.ctx:
            return
        if needed > ceiling:
            raise ValueError(f"This server can hold {ceiling:,} tokens in its current placement. "
                             "Choose a smaller cache format or shorten this turn.")
        previous = L.LSET.ctx
        L.LSET.ctx = min(ceiling, max(needed, previous * 2))
        try:
            self.load(*self._load_args, **self._load_kwargs)
        except BaseException:
            L.LSET.ctx = previous
            raise

    def stop(self) -> None:
        self._active_slot = None
        super().stop()
        (ROOT / "server.pid").unlink(missing_ok=True)

    def footprint_gb(self) -> float:
        return macmon.process_usage(self.proc.pid)["footprint_gb"] if self.running else 0.0

    def summary(self) -> str:
        if not self.running:
            return "llama.cpp: no model loaded"
        d = f" · draft {self.draft}" if self.draft else ""
        sp = f" · spec {self.specular}" if getattr(self, "specular", "") else ""
        where = ("Metal" if METAL else "CUDA" if KV_OPTIONS.get("device") == "cuda" else "GPU") if self.gpu else f"CPU {L.CPU_THREADS} threads"
        return (f"{self.repo} [llama.cpp b{self.build} · {where} · {self.where}] · {self.source} · {self.describe()}"
                f" · server {self.footprint_gb():.2f}G{d}{sp}")

    def describe(self) -> str:
        """The served file's type and the cache types the server runs with (`LSET.describe()` names the conversion
        target for Hub checkpoints, which is not the type of a GGUF file served as it is)."""
        args = list(getattr(self.proc, "args", None) or [])
        flag = lambda f: args[args.index(f) + 1] if f in args[:-1] else None
        model = flag("-m") or self.repo
        quant = _file_type(model) or (self.quant if self.quant and "On-Load" not in self.quant else "")
        k, v = flag("--cache-type-k") or L.LSET.kv_type, flag("--cache-type-v") or L.LSET.kv_type
        kv = k if k == v else f"{k} keys, {v} values"
        return f"GGUF{' ' + quant if quant else ''} · KV {kv} · context {flag('-c') or L.LSET.ctx}"


_FILE_TYPE = re.compile(r"(?i)(?<![a-z0-9])(iq[1-4]_(?:xxs|xs|s|m|nl)|q[2-8]_k(?:_[sml])?|q[4-8]_[01]|tq[12]_0|mxfp4|bf16|f16|f32)(?![a-z0-9])")


def _file_type(path) -> str:
    found = _FILE_TYPE.findall(os.path.basename(str(path or "")))
    return found[-1].upper() if found else ""


LLAMA = L.LLAMA = LocalLlamaServer()
atexit.register(LLAMA.stop)


@dataclass
class LlamaBundle:
    """What the BISTRO tab reads from a loaded model, for one served by llama-server."""
    repo_id: str
    key: str
    load_s: float = 0.0
    modality: str = "text"
    runtime: str = LABEL
    n_params: int = 0
    model: object = None
    tokenizer: object = None
    reasoning: ReasoningCapability = field(default_factory=lambda: ReasoningCapability(
        supported=True, mechanism="template_kwarg:enable_thinking",
        note="llama.cpp applies the GGUF's own chat template; Reasoning Mode on/off sets its enable_thinking flag."))

    def summary(self) -> str:
        return LLAMA.summary()


CURRENT: dict[str, LlamaBundle | None] = {"b": None}


def current() -> LlamaBundle | None:
    b = CURRENT["b"]
    return b if b is not None and LLAMA.running else None


def load(repo: str, quant_choice: str, gguf_file: str, rope_mode: str, rope_factor: float, token: str | None) -> LlamaBundle:
    t0 = time.perf_counter()
    # An explicit GGUF type from the deck is the type to convert to; setting it here also keeps gguf_type() from
    # mapping it through the generic on-load names.
    q = (quant_choice or "").upper()
    from .quant_formats import GGUF_BPW
    if not gguf_file and not os.path.isfile(repo) and q in GGUF_BPW:
        L.LSET.gguf_quant = q
    LLAMA.load(repo, quant_choice, gguf_file, rope_mode, rope_factor, (token or "").strip() or None)
    b = CURRENT["b"]
    if b is None or b.key != LLAMA.key:
        device = ("Metal" if METAL else "CUDA" if KV_OPTIONS.get("device") == "cuda" else "GPU") if LLAMA.gpu else "CPU"
        b = CURRENT["b"] = LlamaBundle(repo_id=repo, key=LLAMA.key, load_s=time.perf_counter() - t0,
                                       runtime=f"llama.cpp · {device}")
        b.mem_note = LLAMA.mem_note
    try:
        if not os.path.isfile(repo):
            paths.clean_appledouble(Path(os.environ.get("HF_HUB_CACHE", paths.HUB)))
    except Exception:
        pass
    return b


def unload(why: str = "") -> str:
    running = LLAMA.running
    repo = LLAMA.repo
    if LLAMA.proc is not None:
        LLAMA.stop()
    CURRENT["b"] = None
    return (f"llama.cpp: unloaded {repo}" + (f" ({why})" if why else "")) if running else ""


# ── chat ──────────────────────────────────────────────────────────────────────
_THINK = re.compile(r"<think>.*?</think>\s*", re.S)


def request(path: str, body: dict, stop_event=None):
    """Stream the JSON chunks (`data:` lines) of a llama-server endpoint."""
    req = urllib.request.Request(f"http://127.0.0.1:{L.PORT}{path}", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=3600) as resp:
        for raw in resp:
            if stop_event is not None and stop_event.is_set():
                break
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            try:
                yield json.loads(data)
            except Exception:
                continue


def post(path: str, body: dict) -> dict:
    req = urllib.request.Request(f"http://127.0.0.1:{L.PORT}{path}", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as resp:
        return json.loads(resp.read().decode("utf-8", "replace") or "{}")


def _messages(raw_history, user_message, system_prompt, max_turns) -> list[dict]:
    """Chat history for llama-server. Tool calls kept as Hermes text in the history go back as structured calls,
    and tool turns carry the id of the call they answer (the GGUF's own template renders both)."""
    hist = raw_history[:-1] if (raw_history and raw_history[-1].get("role") == "user") else raw_history
    turns, pending = [], []
    for m in hist:
        role, c = m.get("role"), m.get("content")
        if role not in ("user", "assistant", "tool") or not isinstance(c, str):
            continue
        if role == "assistant":
            sp = TL.Splitter(TL.HERMES, None, any_call=True)
            sp.feed(_THINK.sub("", c))
            sp.finish()
            t = {"role": "assistant", "content": sp.text.strip()}
            if sp.calls:
                t["tool_calls"] = [{"id": x["id"], "type": "function",
                                    "function": {"name": x["name"], "arguments": TL.args_json(x["arguments"])}} for x in sp.calls]
                pending = [x["id"] for x in sp.calls]
            turns.append(t)
        elif role == "tool":
            t = {"role": "tool", "content": c}
            if pending:
                t["tool_call_id"] = pending.pop(0)
            turns.append(t)
        else:
            turns.append({"role": "user", "content": c})
    if int(max_turns) > 0:
        turns = turns[-2 * int(max_turns):]
        while turns and turns[0]["role"] == "tool":   # a result whose call was cut off
            turns.pop(0)
    sysm = [{"role": "system", "content": system_prompt.strip()}] if (system_prompt or "").strip() else []
    return sysm + turns + ([{"role": "user", "content": user_message}] if user_message is not None else [])


def _stat_line(t: dict) -> str:
    n, tps = int(t.get("predicted_n", 0)), float(t.get("predicted_per_second", 0) or 0)
    pre_n, pre_ms = int(t.get("prompt_n", 0)), float(t.get("prompt_ms", 0) or 0)
    reuse = int(t.get("cache_n", 0) or 0)
    dn, da = int(t.get("draft_n", 0) or 0), int(t.get("draft_n_accepted", 0) or 0)
    sp = f" · draft accepted {da}/{dn}" if dn else ""
    kv = f" · KV reused {reuse} tok" if reuse else ""
    return (f"✓ {tps:.1f} tok/s · {n} tok · TTFT {pre_ms / 1000:.2f}s (prefill {pre_n} tok){kv}{sp} · "
            f"llama-server {LLAMA.footprint_gb():.2f}G")


def stream(b: LlamaBundle, kw: dict):
    """BISTRO chat on llama-server, with the yields of `bistro.chat.stream_response`."""
    tele = macmon.telemetry_html
    raw_history, show = kw["raw_history"], kw["show_reasoning"]
    if kw.get("image_path") or kw.get("audio_path") or kw.get("video_path"):
        msg = ("⚠️ Media input runs on the torch runtime: set **Execution Backend** to `torch · MPS` and pick a VLM or "
               "speech model.")
        new_raw = raw_history + [{"role": "assistant", "content": msg}]
        yield rebuild_display_history(new_raw, show), new_raw, b.summary(), tele(b.repo_id)
        return
    STOP_EVENT.clear()
    msgs = _messages(raw_history, kw["user_message"], kw["system_prompt"], kw["max_history_turns"])
    stops = [s.strip() for s in (kw.get("stop_strings_str") or "").split(",") if s.strip()]
    params = L.request_params(kw["do_sample"], kw["temperature"], kw["top_p"], kw["top_k"], kw["min_p"], kw["typical_p"],
                              kw["repetition_penalty"], kw["max_new_tokens"], kw["seed"], stops, kw["reasoning_mode"])
    ignored = L.ignored_options(kw["num_beams"], kw["penalty_alpha"], kw["dola_layers"], kw["guidance_scale"],
                                kw["no_repeat_ngram_size"], kw["min_new_tokens"], kw["prompt_lookup_num_tokens"],
                                kw["template_mode"], False)
    note = f" · ignored on llama.cpp: {', '.join(ignored)}" if ignored else ""
    log_space("GEN", f"llama.cpp generation on `{b.repo_id}` ({len(msgs)} messages, max_new_tokens={kw['max_new_tokens']})")
    text, think, timings, t0, t_last, n = "", "", None, time.perf_counter(), 0.0, 0
    summary = b.summary()

    def shown() -> str:
        return (f"<think>{think}</think>\n\n" if think else "") + text

    body = dict(params, messages=msgs, stream=True, cache_prompt=True, timings_per_token=False)
    tools = TL.active()
    if tools:
        body["tools"] = tools
    calls: dict[int, dict] = {}
    try:
        for obj in request("/v1/chat/completions", body, STOP_EVENT):
            d = ((obj.get("choices") or [{}])[0] or {}).get("delta") or {}
            c, r = d.get("content") or "", d.get("reasoning_content") or ""
            for tc in d.get("tool_calls") or []:
                x = calls.setdefault(int(tc.get("index", len(calls))), {"name": "", "arguments": ""})
                x["name"] += (tc.get("function") or {}).get("name") or ""
                x["arguments"] += (tc.get("function") or {}).get("arguments") or ""
            text, think, n = text + c, think + r, n + (1 if (c or r or d.get("tool_calls")) else 0)
            from .progress import update as progress_update
            progress_update(phase='Generating',completed=n,total=0,unit='stream chunks',detail=f'{len(text)+len(think):,} characters received')
            timings = obj.get("timings") or timings
            now = time.perf_counter()
            if now - t_last >= 0.06:
                t_last = now
                new_raw = raw_history + [{"role": "assistant", "content": shown()}]
                yield (rebuild_display_history(new_raw, show), new_raw, summary,
                       tele(b.repo_id, f"⚡ {n / max(0.01, now - t0):.1f} tok/s · {n} tok", active=True))
    except Exception as e:
        log_space("ERROR", f"llama.cpp generation error on `{b.repo_id}`: {type(e).__name__}: {e}")
        if not text:
            text = f"⚠️ llama.cpp error on `{b.repo_id}`: `{type(e).__name__}: {str(e)[:300]}`"
    if calls:   # kept as Hermes text, like the other runtimes' tool calls
        text = (text.rstrip() + "\n" if text.strip() else "") + "\n".join(
            TL.hermes_call_text({"name": x["name"], "arguments": TL.args_dict(x["arguments"])}) for _, x in sorted(calls.items()))
    line = (_stat_line(timings) if timings else "generation stopped") + note
    LAST.clear()
    LAST.update(repo=b.repo_id, line=line)
    log_space("GEN", f"{line} on `{b.repo_id}` [llama.cpp b{LLAMA.build}]")
    if timings:
        from .engine import spec_auto
        spec = getattr(b, "_engine_speculation", {}) or {}
        revision = str((getattr(b, "_engine_spec", {}) or {}).get("revision") or "")
        tps = float(timings.get("predicted_per_second") or 0)
        produced = int(timings.get("predicted_n") or 0)
        drafted = int(timings.get("draft_n") or 0)
        accepted = int(timings.get("draft_n_accepted") or 0)
        if str(spec.get("mode") or "off") == "off":
            spec_auto.observe_plain("llama.cpp", b.repo_id, revision, tok_s=tps, tokens=produced)
        else:
            change = spec_auto.observe("llama.cpp", b.repo_id, revision, spec, tok_s=tps, tokens=produced,
                                       drafted=drafted, accepted=accepted)
            if change.get("changed"):
                line += f" · automatic → {change.get('mode')}"
    final_raw = raw_history + [{"role": "assistant", "content": shown()}]
    yield rebuild_display_history(final_raw, show), final_raw, b.summary(), tele(b.repo_id, line)


from .library import wrap_unloader as _library_unloader
unload = _library_unloader(unload,current)
