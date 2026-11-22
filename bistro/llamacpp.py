"""llama.cpp execution backend: the official CPU build's `llama-server`, driven over its HTTP API.

On the Space's 2-vCPU Xeon, Qwen3-1.7B decodes at 13.4 tok/s in Q4_0 and 9.3 in Q8_0 (torch int4 5.5, int8 7.3).

A model gets its GGUF from the first source that has one:
  1. `.gguf` files in the selected repo (the GGUF File box picks one);
  2. a GGUF sibling repo on the Hub (`<repo>-GGUF`, then ggml-org / unsloth / bartowski / lmstudio-community);
  3. conversion on the Space with llama.cpp's own `convert_hf_to_gguf.py` and `llama-quantize` (cached on disk).

The chat sends the conversation to `/v1/chat/completions`; the server applies the GGUF's own chat template (`--jinja`),
splits reasoning from the answer and reuses the KV cache of the shared prompt prefix across turns. Torch-only
decoding options (beam search, contrastive, DoLa, CFG, steering hooks) are reported as ignored, not silently dropped.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tarfile
import time
import urllib.request
from dataclasses import dataclass

from .config import CPU_THREADS, WORK_DIR
from .telemetry import log_space

BUILD = os.environ.get("BISTRO_LLAMACPP_BUILD", "b12032")
ROOT = os.path.join(WORK_DIR, "llamacpp")
GGUF_DIR = os.path.join(WORK_DIR, "gguf")
PORT = int(os.environ.get("BISTRO_LLAMACPP_PORT", "8089"))
BACKEND_LABEL = "llama.cpp (GGUF)"
GGUF_QUANTS = ["Q4_K_M", "Q4_0", "Q5_K_M", "Q6_K", "Q8_0", "F16", "BF16", "from On-Load Quantization"]
KV_TYPES = ["f16", "q8_0", "q4_0"]
GGUF_HOSTS = ("ggml-org", "unsloth", "bartowski", "lmstudio-community")


def is_backend(load_mode: str) -> bool:
    return "llama.cpp" in (load_mode or "").lower()


@dataclass
class LlamaSettings:
    gguf_quant: str = "Q4_K_M"
    kv_type: str = "f16"
    ctx: int = 4096

    def set(self, gguf_quant, kv_type, ctx) -> str:
        self.gguf_quant = gguf_quant or "Q4_K_M"
        self.kv_type = kv_type or "f16"
        self.ctx = int(ctx or 4096)
        return self.describe()

    def describe(self) -> str:
        return f"GGUF {self.gguf_quant} · KV {self.kv_type} · context {self.ctx}"


LSET = LlamaSettings()


def gguf_type(quant_choice: str) -> str:
    if LSET.gguf_quant != "from On-Load Quantization":
        return LSET.gguf_quant
    q = (quant_choice or "").lower()
    if "int4" in q or "nf4" in q:
        return "Q4_K_M"
    if "int8" in q:
        return "Q8_0"
    if "bf16" in q or "bfloat16" in q:
        return "BF16"
    return "F16"


# ── binaries ──────────────────────────────────────────────────────────────────

def _fetch(url: str, dest: str) -> str:
    if not os.path.exists(dest):
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        tmp = dest + ".part"
        urllib.request.urlretrieve(url, tmp)
        os.replace(tmp, dest)
    return dest


def binaries() -> dict[str, str]:
    """Download and unpack the official Linux x64 CPU build once (22 MB; its CPU backend picks the best ISA at run time)."""
    base = os.path.join(ROOT, BUILD)
    bins = {f: os.path.join(d, f) for d, _, fs in os.walk(base) for f in fs if f.startswith("llama-")} if os.path.isdir(base) else {}
    if "llama-server" in bins:
        return bins
    os.makedirs(base, exist_ok=True)
    log_space("LLAMACPP", f"Fetching llama.cpp {BUILD} CPU build...")
    tgz = _fetch(f"https://github.com/ggml-org/llama.cpp/releases/download/{BUILD}/llama-{BUILD}-bin-ubuntu-x64.tar.gz",
                 os.path.join(ROOT, f"llama-{BUILD}.tar.gz"))
    with tarfile.open(tgz) as t:
        t.extractall(base, filter="data")
    bins = {f: os.path.join(d, f) for d, _, fs in os.walk(base) for f in fs if f.startswith("llama-")}
    for p in bins.values():
        os.chmod(p, 0o755)
    return bins


def _env(bins: dict) -> dict:
    return dict(os.environ, LD_LIBRARY_PATH=os.path.dirname(bins["llama-server"]) + os.pathsep + os.environ.get("LD_LIBRARY_PATH", ""))


def _converter() -> tuple[str, str]:
    """llama.cpp's converter and its bundled gguf-py, from the source archive of the same build."""
    src = os.path.join(ROOT, f"src-{BUILD}")
    script = os.path.join(src, f"llama.cpp-{BUILD}", "convert_hf_to_gguf.py")
    if not os.path.exists(script):
        tgz = _fetch(f"https://github.com/ggml-org/llama.cpp/archive/refs/tags/{BUILD}.tar.gz",
                     os.path.join(ROOT, f"src-{BUILD}.tar.gz"))
        with tarfile.open(tgz) as t:
            t.extractall(src, filter="data")
    return script, os.path.join(os.path.dirname(script), "gguf-py")


# ── GGUF resolution ───────────────────────────────────────────────────────────

def _pick(files: list[str], quant: str, explicit: str = "") -> str | None:
    ggufs = [f for f in files if f.lower().endswith(".gguf") and "mmproj" not in f.lower()]
    if explicit:
        hit = [f for f in ggufs if f == explicit or os.path.basename(f) == explicit]
        return hit[0] if hit else None
    q = quant.lower().replace("_", "")
    hits = [f for f in ggufs if q in os.path.basename(f).lower().replace("_", "").replace("-", "")]
    hits = [f for f in hits if "-of-" not in f or "00001-of-" in f]
    return sorted(hits, key=len)[0] if hits else None


def _cached_files(repo: str) -> list[str]:
    """File names of a repo's cached snapshots (huggingface_hub cache layout), newest snapshot first."""
    try:
        from huggingface_hub.constants import HF_HUB_CACHE
        snaps = os.path.join(HF_HUB_CACHE, "models--" + repo.replace("/", "--"), "snapshots")
        out: list[str] = []
        for d in sorted(os.listdir(snaps), key=lambda x: -os.path.getmtime(os.path.join(snaps, x))):
            root = os.path.join(snaps, d)
            for base, _, names in os.walk(root):
                out += [os.path.relpath(os.path.join(base, n), root) for n in names if not n.startswith("._")]
        return list(dict.fromkeys(out))
    except OSError:
        return []


def find_gguf(repo: str, quant: str, explicit: str = "", token: str | None = None) -> tuple[str, str] | None:
    from huggingface_hub import HfApi

    api = HfApi(token=token or None)
    org, _, name = repo.partition("/")
    cands = [repo, f"{repo}-GGUF"] + [f"{h}/{name}-GGUF" for h in GGUF_HOSTS] + [f"bartowski/{org}_{name}-GGUF"]
    seen = set()
    for c in cands:
        if c in seen or "/" not in c:
            continue
        seen.add(c)
        try:
            files = api.list_repo_files(c)
        except Exception:
            files = _cached_files(c)   # offline, or the Hub unreachable: the GGUFs already in the Hub cache
            if not files:
                continue
        f = _pick(files, quant, explicit if c == repo else "")
        if f:
            return c, f
    return None


def convert(repo: str, quant: str, token: str | None = None) -> str:
    """HF checkpoint → GGUF with llama.cpp's converter (f16 / bf16 / q8_0 directly, other types via llama-quantize)."""
    from huggingface_hub import snapshot_download

    os.makedirs(GGUF_DIR, exist_ok=True)
    local = os.path.isdir(repo)   # a checkpoint folder already on disk (a library entry or a Hub snapshot)
    if local:
        import hashlib
        key = f"local__{os.path.basename(os.path.normpath(repo))}__{hashlib.sha1(os.path.abspath(repo).encode()).hexdigest()[:10]}"
    else:
        key = repo.replace('/', '__')
    out = os.path.join(GGUF_DIR, f"{key}.{quant}.gguf")
    if os.path.exists(out):
        return out
    t0 = time.perf_counter()
    snap = repo if local else snapshot_download(repo, token=token or None,
                             allow_patterns=["*.json", "*.safetensors", "*.model", "*.tiktoken", "*.txt", "tokenizer*", "*.jinja"])
    script, gguf_py = _converter()
    direct = {"F16": "f16", "BF16": "bf16", "Q8_0": "q8_0"}
    mid = out if quant in direct else os.path.join(GGUF_DIR, f"{key}.F16.gguf")
    log_space("LLAMACPP", f"Converting `{repo}` to GGUF ({direct.get(quant, 'f16')})...")
    env = dict(os.environ, PYTHONPATH=gguf_py + os.pathsep + os.environ.get("PYTHONPATH", ""))
    r = subprocess.run([sys.executable, script, snap, "--outfile", mid, "--outtype", direct.get(quant, "f16")],
                       capture_output=True, text=True, env=env, timeout=3600)
    if r.returncode != 0:
        tail = " | ".join(ln for ln in (r.stdout + r.stderr).strip().splitlines()[-4:])
        raise RuntimeError(f"llama.cpp cannot convert `{repo}` ({tail[:400]}); use a torch backend for this model")
    if mid != out:
        bins = binaries()
        r = subprocess.run([bins["llama-quantize"], mid, out, quant, str(CPU_THREADS)], capture_output=True, text=True,
                           env=_env(bins), timeout=3600)
        if r.returncode != 0:
            raise RuntimeError(f"llama-quantize {quant} failed: {(r.stdout + r.stderr).strip()[-300:]}")
        if os.path.exists(out) and os.path.exists(mid):
            os.remove(mid)
    log_space("LLAMACPP", f"Converted `{repo}` → {quant} GGUF in {time.perf_counter() - t0:.0f}s ({os.path.getsize(out) / 2**30:.2f} GiB)")
    return out


def resolve(repo: str, quant: str, explicit: str = "", token: str | None = None) -> tuple[str, str]:
    """Local GGUF path and where it came from."""
    from huggingface_hub import hf_hub_download

    if os.path.isfile(repo) and repo.endswith(".gguf"):
        return repo, "local file"
    hit = find_gguf(repo, quant, explicit, token)
    if hit:
        src, fname = hit
        path = hf_hub_download(src, fname, token=token or None)
        if "-00001-of-" in fname:  # split GGUF: fetch the other shards next to the first
            from huggingface_hub import HfApi
            stem = fname.split("-00001-of-")[0]
            for f in HfApi(token=token or None).list_repo_files(src):
                if f.startswith(stem) and f != fname:
                    hf_hub_download(src, f, token=token or None)
        return path, f"{src}/{fname}"
    if explicit:
        raise ValueError(f"`{explicit}` is not a GGUF file in `{repo}`")
    return convert(repo, quant, token), f"converted from {repo}"


# ── server ────────────────────────────────────────────────────────────────────

class LlamaServer:
    def __init__(self):
        self.proc: subprocess.Popen | None = None
        self.key = ""
        self.repo = ""
        self.source = ""
        self.quant = ""
        self.draft = ""
        self.log_path = os.path.join(ROOT, "server.log")

    @property
    def running(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def stop(self) -> None:
        if self.proc is not None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.proc.kill()
            log_space("LLAMACPP", f"Stopped llama-server for `{self.repo}`")
        self.proc, self.key = None, ""

    def summary(self) -> str:
        if not self.running:
            return "llama.cpp: no model loaded"
        d = f" · draft {self.draft}" if self.draft else ""
        return f"{self.repo} [llama.cpp {BUILD}] · {self.source} · {LSET.describe()} · {CPU_THREADS} threads{d}"

    def args(self, bins: dict, path: str, rope_mode: str, rope_factor: float, draft_repo: str, spec_tokens: int,
             token: str | None) -> list[str]:
        """llama-server's command line for this build (the local edition overrides it for GPU builds)."""
        args = [bins["llama-server"], "-m", path, "--host", "127.0.0.1", "--port", str(PORT), "-t", str(CPU_THREADS),
                "-tb", str(CPU_THREADS), "-c", str(LSET.ctx), "-np", "1", "--jinja", "--reasoning-format", "deepseek",
                "--no-webui", "-fa", "on" if LSET.kv_type != "f16" else "auto",
                "--cache-type-k", LSET.kv_type, "--cache-type-v", LSET.kv_type]
        if rope_mode in ("linear", "yarn", "dynamic") and float(rope_factor) > 1.0:
            # llama.cpp has linear and YaRN scaling; dynamic NTK maps to YaRN, its closest equivalent
            args += ["--rope-scaling", "linear" if rope_mode == "linear" else "yarn", "--rope-scale", str(float(rope_factor))]
        self.draft = ""
        if draft_repo:
            dpath, dsrc = resolve(draft_repo, "Q8_0", "", token)
            args += ["-md", dpath, "--draft-max", str(int(spec_tokens) or 8), "--draft-min", "1",
                     "-td", str(CPU_THREADS), "-cd", str(LSET.ctx)]
            self.draft = dsrc
        return args

    def load(self, repo: str, quant_choice: str = "", gguf_file: str = "", rope_mode: str = "none", rope_factor: float = 1.0,
             token: str | None = None) -> str:
        from .accel import ACCEL

        quant = gguf_type(quant_choice)
        draft_repo = ACCEL.spec_repo if ACCEL.spec_mode == "draft model" else ""
        key = json.dumps([repo, quant, gguf_file, rope_mode, rope_factor, LSET.kv_type, LSET.ctx, draft_repo, ACCEL.spec_tokens])
        if self.running and key == self.key:
            return self.summary()
        self.stop()
        bins = binaries()
        path, self.source = resolve(repo, quant, (gguf_file or "").strip(), token)
        args = self.args(bins, path, rope_mode, rope_factor, draft_repo, ACCEL.spec_tokens, token)
        os.makedirs(ROOT, exist_ok=True)
        log = open(self.log_path, "w")
        t0 = time.perf_counter()
        self.proc = subprocess.Popen(args, stdout=log, stderr=subprocess.STDOUT, env=_env(bins))
        while time.perf_counter() - t0 < 300:
            if self.proc.poll() is not None:
                tail = open(self.log_path, errors="replace").read().strip().splitlines()[-6:]
                self.proc = None
                raise RuntimeError("llama-server exited: " + " | ".join(tail)[-600:])
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=2) as r:
                    if r.status == 200:
                        break
            except Exception:
                pass
            time.sleep(0.3)
        else:
            self.stop()
            raise RuntimeError("llama-server did not become ready in 300 s")
        self.key, self.repo, self.quant = key, repo, quant
        log_space("LLAMACPP", f"llama-server ready in {time.perf_counter() - t0:.1f}s · {self.summary()}")
        return self.summary()

    def chat(self, messages: list[dict], params: dict, stop_event=None):
        """Stream (content delta, reasoning delta, final timings or None) from /v1/chat/completions."""
        body = dict(params, messages=messages, stream=True, cache_prompt=True, timings_per_token=False)
        req = urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/chat/completions", data=json.dumps(body).encode(),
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
                    obj = json.loads(data)
                except Exception:
                    continue
                ch = (obj.get("choices") or [{}])[0]
                delta = ch.get("delta") or {}
                yield delta.get("content") or "", delta.get("reasoning_content") or "", obj.get("timings")


LLAMA = LlamaServer()


def request_params(do_sample, temperature, top_p, top_k, min_p, typical_p, repetition_penalty, max_new_tokens, seed,
                   stop, reasoning_mode) -> dict:
    p = {"max_tokens": int(max_new_tokens), "seed": int(seed) if int(seed) >= 0 else -1,
         "temperature": float(temperature) if do_sample else 0.0, "top_p": float(top_p), "top_k": int(top_k),
         "min_p": float(min_p), "typical_p": float(typical_p), "repeat_penalty": float(repetition_penalty)}
    if stop:
        p["stop"] = stop[:4]  # the OpenAI endpoint takes at most 4 stop strings
    if reasoning_mode in ("on", "off"):
        p["chat_template_kwargs"] = {"enable_thinking": reasoning_mode == "on"}
    return p


def ignored_options(num_beams, penalty_alpha, dola_layers, guidance_scale, no_repeat_ngram, min_new_tokens,
                    prompt_lookup, template_mode, has_media) -> list[str]:
    out = []
    if int(num_beams) > 1:
        out.append("beam search")
    if float(penalty_alpha) > 0:
        out.append("contrastive search")
    if dola_layers and dola_layers not in ("none", ""):
        out.append("DoLa")
    if float(guidance_scale) > 1.0:
        out.append("CFG")
    if int(no_repeat_ngram) > 0:
        out.append("no-repeat n-gram")
    if int(min_new_tokens) > 0:
        out.append("min new tokens")
    if int(prompt_lookup) > 0:
        out.append("prompt lookup")
    if template_mode and "custom" in str(template_mode).lower():
        out.append("custom template (the GGUF's own template is used)")
    if has_media:
        out.append("image/audio inputs")
    try:
        from .interp.steering import STEER
        if STEER.items:
            out.append("steering")
    except Exception:
        pass
    return out


def clear_converted() -> str:
    n = sum(os.path.getsize(os.path.join(GGUF_DIR, f)) for f in os.listdir(GGUF_DIR)) if os.path.isdir(GGUF_DIR) else 0
    shutil.rmtree(GGUF_DIR, ignore_errors=True)
    return f"removed {n / 2**30:.2f} GiB of converted GGUFs"
