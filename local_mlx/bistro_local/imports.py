"""Local weights, adapters and datasets: what a path holds, and how each runtime loads it.

Any field that takes a repo id also takes a folder or file on this Mac (typed, pasted, dragged as text, or chosen with
the field's picker). `inspect` reads only headers and small JSON files. `loadable` hands the runtimes something they
already load:
- a complete folder (config, weights, tokenizer) loads as it is;
- a folder or file missing its config or tokenizer, or with weight files under other names, gets a prepared folder in
  `~/.bistro_local/imports`: symlinks to the weights (nothing is copied) plus the config and tokenizer of a source the
  user names, or that the weights' own metadata names;
- a GGUF loads on llama.cpp, an Ollama blob too (linked under a .gguf name);
- an adapter folder loads its base model and attaches itself: PEFT on torch, and on MLX converted to mlx-lm's LoRA
  layout against the live model (`attach_mlx`), where two adapters mix exactly (their low-rank factors concatenated).

The library (`library`, `menu`) is the list of local models the BISTRO menu shows: each path used once, plus what
`scan` finds in other apps' model folders (Hugging Face caches, LM Studio, Ollama, Jan, GPT4All, llama.cpp) and the
folders the user adds."""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import shutil
import struct
import subprocess
import time
import urllib.parse
from dataclasses import dataclass, field
from pathlib import Path

from . import IS_MAC, paths

IMPORTS = paths.SETTINGS_DIR / "imports"
WEIGHT_EXT = (".safetensors", ".bin", ".pt", ".pth", ".ckpt")
DATA_EXT = (".json", ".jsonl", ".csv", ".tsv", ".parquet", ".txt", ".arrow")
TOK_FILES = ("tokenizer.json", "tokenizer.model", "tokenizer_config.json", "special_tokens_map.json", "vocab.json",
             "merges.txt", "vocab.txt", "spiece.model", "added_tokens.json", "chat_template.jinja", "chat_template.json")
CFG_FILES = ("config.json", "generation_config.json", "preprocessor_config.json", "processor_config.json")
ADAPTER_FILES = ("adapter_model.safetensors", "adapter_model.bin", "adapters.safetensors")
GB = 1 << 30


# ------------------------------------------------------------------------------------------------ paths
def clean(text) -> str:
    """A path as people paste it: quotes, `file://` URLs, shell-escaped spaces and `~` are undone."""
    s = str(text or "").strip()
    if len(s) > 1 and s[0] == s[-1] and s[0] in "'\"":
        s = s[1:-1]
    if s.startswith("file://"):
        s = urllib.parse.unquote(s[7:])
    s = s.replace("\\ ", " ")
    return os.path.expanduser(s) if s.startswith("~") else s


def looks_local(text) -> bool:
    s = clean(text)
    return bool(s) and (s.startswith(("/", "./", "../")) or str(text or "").strip().startswith(("~", "file://")))


def _has(d: Path, names) -> bool:
    return any((d / n).is_file() for n in names)


def _tokenizer(d: Path) -> bool:
    return _has(d, ("tokenizer.json", "tokenizer.model", "vocab.json", "spiece.model", "vocab.txt"))


def _template(d: Path) -> bool:
    if _has(d, ("chat_template.jinja", "chat_template.json")):
        return True
    try:
        return bool(json.loads((d / "tokenizer_config.json").read_text()).get("chat_template"))
    except Exception:
        return False


def _visible(d: Path) -> list[Path]:
    try:
        return sorted(p for p in d.iterdir() if not p.name.startswith("."))
    except OSError:
        return []


def _real(p: Path) -> int:
    try:
        return paths.real_bytes(Path(p).resolve())   # Hub snapshots hold symlinks into blobs/
    except Exception:
        return 0


# ------------------------------------------------------------------------------------------------ headers
def _st_header(f: Path) -> dict:
    with open(f, "rb") as fh:
        n = struct.unpack("<Q", fh.read(8))[0]
        if n > 64 << 20:
            raise ValueError("not a safetensors file")
        return json.loads(fh.read(n))


def _st_facts(files: list[Path]) -> tuple[int, str]:
    """(parameter count, the most common dtype) from safetensors headers; nothing else is read."""
    n, by = 0, {}
    for f in files:
        try:
            h = _st_header(f)
        except Exception:
            continue
        for k, t in h.items():
            if k == "__metadata__":
                continue
            c = math.prod(t["shape"])
            n += c
            by[t["dtype"]] = by.get(t["dtype"], 0) + c
    return n, (max(by, key=by.get) if by else "")


def is_gguf(f: Path) -> bool:
    try:
        with open(f, "rb") as fh:
            return fh.read(4) == b"GGUF"
    except OSError:
        return False


_FTYPE = {0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 7: "Q8_0", 8: "Q5_0", 9: "Q5_1", 10: "Q2_K", 11: "Q3_K_S",
          12: "Q3_K_M", 13: "Q3_K_L", 14: "Q4_K_S", 15: "Q4_K_M", 16: "Q5_K_S", 17: "Q5_K_M", 18: "Q6_K",
          19: "IQ2_XXS", 20: "IQ2_XS", 21: "Q2_K_S", 22: "IQ3_XS", 23: "IQ3_XXS", 24: "IQ1_S", 25: "IQ4_NL",
          26: "IQ3_S", 27: "IQ3_M", 28: "IQ2_S", 29: "IQ2_M", 30: "IQ4_XS", 31: "IQ1_M", 32: "BF16", 36: "TQ1_0",
          37: "TQ2_0"}
_GG_SIZE = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}


def gguf_meta(f: Path, max_keys: int = 64) -> dict:
    """Read bounded GGUF architecture metadata and any reachable tokenizer template."""
    out: dict = {}
    try:
        with open(f, "rb") as fh:
            if fh.read(4) != b"GGUF":
                return out
            ver = struct.unpack("<I", fh.read(4))[0]
            if ver < 2:
                return out
            _nt, nkv = struct.unpack("<QQ", fh.read(16))

            def s():
                n = struct.unpack("<Q", fh.read(8))[0]
                if n > 2_000_000:
                    raise ValueError("Oversized GGUF string")
                return fh.read(n).decode("utf-8", "replace")

            def val(t, key):
                if t == 8:
                    return s()
                if t == 9:
                    it, n = struct.unpack("<IQ", fh.read(12))
                    if key == "tokenizer.ggml.tokens":
                        out["tokenizer_vocab_size"] = n
                    if it == 8:
                        for _ in range(n):
                            fh.seek(struct.unpack("<Q", fh.read(8))[0], 1)
                    else:
                        fh.seek(_GG_SIZE.get(it, 4) * n, 1)
                    return None
                fmt = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q",
                       12: "<d"}[t]
                return struct.unpack(fmt, fh.read(struct.calcsize(fmt)))[0]

            for _ in range(min(nkv, max_keys)):
                k = s()
                t = struct.unpack("<I", fh.read(4))[0]
                v = val(t, k)
                if k.startswith("general.") or k.endswith((".context_length", ".block_count", ".embedding_length",
                        ".head_count", ".head_count_kv", ".key_length", ".value_length", ".sliding_window",
                        ".kv_lora_rank", ".rope.dimension_count", ".vocab_size")):
                    out[k] = v
                elif k == "tokenizer.chat_template" and isinstance(v, str):
                    out["chat_template"] = v
    except Exception:
        pass
    if "general.architecture" in out:
        out["arch"] = out["general.architecture"]
    if "general.file_type" in out:
        out["quant"] = _FTYPE.get(out["general.file_type"], str(out["general.file_type"]))
    return out


# ------------------------------------------------------------------------------------------------ inspect
@dataclass
class Found:
    path: str
    kind: str                      # model · gguf · adapter · weights · dataset · missing · unknown
    name: str = ""
    runtime: str = ""              # mlx · torch · llama.cpp (what auto mode picks)
    fmt: str = ""                  # adapters: peft · mlx; models: mlx (MLX-quantized)
    base: str = ""                 # an adapter's base, or what the weights' metadata names as their source
    files: list = field(default_factory=list)   # weight files (or GGUFs)
    needs: list = field(default_factory=list)   # config · tokenizer
    facts: list = field(default_factory=list)
    warn: str = ""

    def line(self) -> str:
        head = {"model": "model folder", "gguf": "GGUF", "adapter": f"{self.fmt.upper() or 'LoRA'} adapter",
                "weights": "weights without a config", "dataset": "dataset (use it in ◉ ATELIER)",
                "missing": "nothing at this path", "unknown": "no weights found here"}.get(self.kind, self.kind)
        bits = [f"📁 {head}"] + self.facts
        if self.runtime:
            bits.append(f"auto → {self.runtime}")
        if self.needs:
            bits.append("needs " + " + ".join(self.needs) + ": name a source in Base Model or Config Source")
        if self.warn:
            bits.append("⚠ " + self.warn)
        return " · ".join(bits)


_CACHE: dict[tuple, Found] = {}


def _mtime(p: Path) -> float:
    try:
        return p.stat().st_mtime
    except OSError:
        return 0.0


def inspect(path: str) -> Found:
    p = Path(clean(path))
    key = (str(p), _mtime(p))
    if key not in _CACHE:
        _CACHE[key] = _inspect(p)
    return _CACHE[key]


def _latest_checkpoint(d: Path) -> Path | None:
    cks = [c for c in d.glob("checkpoint-*") if c.is_dir() and c.name.split("-")[-1].isdigit()]
    return max(cks, key=lambda c: int(c.name.split("-")[-1])) if cks else None


def _hf_snapshot(d: Path) -> Path | None:
    ref = d / "refs" / "main"
    if ref.is_file() and (d / "snapshots" / ref.read_text().strip()).is_dir():
        return d / "snapshots" / ref.read_text().strip()
    snaps = sorted((d / "snapshots").glob("*"), key=_mtime) if (d / "snapshots").is_dir() else []
    return snaps[-1] if snaps else None


def _inspect(p: Path) -> Found:
    if not p.exists():
        return Found(str(p), "missing", name=p.name)
    if p.is_file():
        if p.name in ADAPTER_FILES:
            return _inspect(p.parent)
        if is_gguf(p):
            return _gguf_found(p, [p])
        if p.suffix.lower() in WEIGHT_EXT:
            if (p.parent / "config.json").is_file() and len([f for f in _visible(p.parent) if f.suffix in WEIGHT_EXT]) == 1:
                return _inspect(p.parent)
            return _weights_found(p, [p])
        if p.suffix.lower() in DATA_EXT:
            return Found(str(p), "dataset", name=p.name, facts=[_size(_real(p))])
        return Found(str(p), "unknown", name=p.name)
    if p.name.startswith("models--") and (p / "snapshots").is_dir():
        snap = _hf_snapshot(p)
        if snap is not None:
            f = _inspect(snap)
            f.name = p.name.removeprefix("models--").replace("--", "/")
            return f
    if (p / "adapter_config.json").is_file():
        return _adapter_found(p)
    files = _visible(p)
    weights = [f for f in files if f.is_file() and f.suffix.lower() in WEIGHT_EXT and f.name not in ADAPTER_FILES]
    ggufs = [f for f in files if f.is_file() and (f.suffix.lower() == ".gguf" or (not f.suffix and is_gguf(f)))]
    if (p / "config.json").is_file() and weights:
        return _model_found(p, weights)
    if ggufs and not weights:
        return _gguf_found(p, ggufs)
    if weights:
        return _weights_found(p, weights)
    ck = _latest_checkpoint(p)
    if ck is not None:
        f = _inspect(ck)
        f.facts.append(f"latest of {len(list(p.glob('checkpoint-*')))} checkpoints: {ck.name}")
        return f
    if _has(p, ("dataset_info.json", "state.json", "dataset_dict.json")) or any(
            f.suffix.lower() in DATA_EXT and f.name not in ("config.json",) for f in files if f.is_file()):
        return Found(str(p), "dataset", name=p.name, facts=[_size(_real(p))])
    return Found(str(p), "unknown", name=p.name)


def _size(n: int) -> str:
    return f"{n / GB:.2f} GB" if n >= GB / 10 else f"{n / 2**20:.0f} MB"


def _params(n: int) -> str:
    return f"{n / 1e9:.2f}B params" if n >= 1e9 else f"{n / 1e6:.0f}M params"


def _model_found(p: Path, weights: list[Path]) -> Found:
    try:
        cfg = json.loads((p / "config.json").read_text())
    except Exception:
        cfg = {}
    st = [w for w in weights if w.suffix == ".safetensors"]
    n, dt = _st_facts(st)
    mlx_q = "quantization" in cfg and "quantization_config" not in cfg
    qm = (cfg.get("quantization_config") or {}).get("quant_method", "")
    facts = [str(cfg.get("model_type") or "unknown type")]
    if n:
        facts.append(_params(n))
    if mlx_q:
        facts.append(f"MLX {cfg['quantization'].get('bits')}-bit")
    elif qm:
        facts.append(str(qm))
    elif dt:
        facts.append(dt.lower())
    facts.append(_size(sum(_real(w) for w in weights)))
    tok = _tokenizer(p)
    facts.append("tokenizer ✓" if tok else "tokenizer —")
    facts.append("chat template ✓" if _template(p) else "no chat template")
    needs = [] if tok else ["tokenizer"]
    runtime = "torch"
    try:
        from . import HAS_MLX
        if HAS_MLX and st and "model_type" in cfg:
            from mlx_lm.utils import _get_classes
            _get_classes(cfg)
            runtime = "MLX"
    except Exception:
        pass
    if mlx_q:
        runtime = "MLX"
    return Found(str(p), "model", name=_name_of(p, cfg), runtime=runtime, fmt="mlx" if mlx_q else "", files=weights,
                 needs=needs, facts=facts, base=str(cfg.get("_name_or_path") or ""))


def _name_of(p: Path, cfg: dict | None = None) -> str:
    if p.parent.name == "snapshots" and p.parent.parent.name.startswith("models--"):
        return p.parent.parent.name.removeprefix("models--").replace("--", "/")
    if p.name.startswith("checkpoint-") and p.parent.name:
        return f"{p.parent.name}/{p.name}"
    return p.name


def _gguf_found(p: Path, ggufs: list[Path]) -> Found:
    m = gguf_meta(ggufs[0])
    name = (p.stem if p.is_file() and p.suffix.lower() == ".gguf" else m.get("general.name")) or p.name
    facts = [str(m.get("general.architecture") or "gguf")]
    if m.get("general.size_label"):
        facts.append(str(m["general.size_label"]))
    if len(ggufs) == 1 and m.get("quant"):
        facts.append(m["quant"])
    elif len(ggufs) > 1:
        facts.append(f"{len(ggufs)} files")
    ctx = next((v for k, v in m.items() if k.endswith(".context_length")), None)
    if ctx:
        facts.append(f"ctx {ctx}")
    facts.append(_size(sum(_real(g) for g in ggufs[:1] if len(ggufs) == 1) or sum(_real(g) for g in ggufs)))
    return Found(str(p), "gguf", name=str(name), runtime="llama.cpp", files=ggufs, facts=facts)


def _weights_found(p: Path, weights: list[Path]) -> Found:
    d = p if p.is_dir() else p.parent
    st = [w for w in weights if w.suffix == ".safetensors"]
    n, dt = _st_facts(st)
    meta = {}
    if st:
        try:
            meta = _st_header(st[0]).get("__metadata__") or {}
        except Exception:
            pass
    base = str(meta.get("base_model") or meta.get("modelspec.architecture") or meta.get("source") or "")
    facts = [f"{len(weights)} file{'s' if len(weights) > 1 else ''}"]
    if n:
        facts.append(_params(n))
    if dt:
        facts.append(dt.lower())
    facts.append(_size(sum(_real(w) for w in weights)))
    has_cfg = (d / "config.json").is_file()
    needs = ([] if has_cfg else ["config"]) + ([] if _tokenizer(d) else ["tokenizer"])
    generic = {"weights", "model", "consolidated", "pytorch_model", "checkpoint", "last", "final", "best"}
    name = (f"{p.parent.name}/{p.stem}" if p.stem.lower() in generic else p.stem) if p.is_file() else p.name
    return Found(str(p), "weights", name=name, runtime="torch", files=weights,
                 needs=needs, facts=facts, base=base)


def _adapter_found(p: Path) -> Found:
    try:
        cfg = json.loads((p / "adapter_config.json").read_text())
    except Exception:
        cfg = {}
    if "lora_parameters" in cfg or "fine_tune_type" in cfg:
        fmt, base = "mlx", str(cfg.get("model") or "")
        lp = cfg.get("lora_parameters") or {}
        facts = [cfg.get("fine_tune_type", "lora"), f"rank {lp.get('rank', '?')}", f"{cfg.get('num_layers', '?')} layers"]
    else:
        fmt, base = "peft", str(cfg.get("base_model_name_or_path") or "")
        tm = cfg.get("target_modules")
        tm = ", ".join(sorted(tm)) if isinstance(tm, list) else str(tm or "")
        facts = [str(cfg.get("peft_type", "LORA")).lower(), f"r {cfg.get('r', '?')} · α {cfg.get('lora_alpha', '?')}"]
        if tm:
            facts.append(tm[:60])
        if cfg.get("use_dora"):
            facts.append("DoRA")
    f = Found(str(p), "adapter", name=_name_of(p), fmt=fmt, base=base, facts=facts,
              files=[p / n for n in ADAPTER_FILES if (p / n).is_file()])
    if base:
        f.facts.insert(0, f"base {base}")
        b = clean(base)
        if looks_local(base) and not Path(b).exists():
            f.needs = ["base model"]
            f.warn = f"its base {base} is not on this Mac"
    else:
        f.needs = ["base model"]
    f.runtime = "MLX or torch" if fmt == "peft" else "MLX"
    return f


# ------------------------------------------------------------------------------------------------ library
def library() -> list[dict]:
    return [e for e in (paths.settings().get("local_models") or []) if isinstance(e, dict) and e.get("path")]


def _save_library(items: list[dict]) -> None:
    paths.save_settings(local_models=items[:200])


def entry(path: str) -> dict | None:
    p = clean(path)
    return next((e for e in library() if e["path"] == p), None)


def donor_for(path: str) -> str:
    e = entry(path)
    return (e or {}).get("donor", "")


def remember(path: str, donor: str | None = None, source: str = "", name: str = "", repo: str = "",
             touch: bool = True) -> dict | None:
    """Add (or refresh) a local model in the library; `donor` is its config / tokenizer / base source, `repo` the
    Hub id of a Hub-cache entry (the menu loads those by id, from the cache)."""
    p = clean(path)
    f = inspect(p)
    if f.kind in ("missing", "unknown", "dataset"):
        return None
    items = library()
    old = next((e for e in items if e["path"] == p), {})
    e = {"path": p, "name": name or old.get("name") or f.name, "kind": f.kind, "added": old.get("added") or time.time(),
         "used": time.time() if touch or not old else old.get("used", 0), "source": source or old.get("source", "")}
    if repo or old.get("repo"):
        e["repo"] = repo or old["repo"]
    d = old.get("donor", "") if donor is None else donor.strip()
    if d:
        e["donor"] = d
    _save_library([e] + [x for x in items if x["path"] != p])
    return e


def set_donor(path: str, donor: str) -> None:
    """Save the config / tokenizer / base source for a local path (blank clears it)."""
    d = (donor or "").strip()
    if d and (clean(d) == clean(path) or clean(d) == inspect(path).path):
        raise ValueError("The source is the path itself: name the model these weights come from")
    if d and looks_local(d) and not Path(clean(d)).exists():
        raise ValueError(f"Nothing at {clean(d)}")
    if (path or "").strip():
        remember(path, donor=d)


def forget(paths_: list[str]) -> int:
    gone = {clean(p) for p in paths_}
    items = library()
    _save_library([e for e in items if e["path"] not in gone])
    return len(items) - len(library())


def label(e: dict) -> str:
    tag = {"gguf": " · GGUF", "adapter": " · LoRA"}.get(e.get("kind", ""), "")
    src = f" · {e['source']}" if e.get("source") and e["source"] not in ("picked", "typed") else ""
    return f"📁 {e.get('name') or Path(e['path']).name}{tag}{src}"


def menu() -> dict[str, str]:
    """Library labels → paths, newest use first; a label shared by two paths gets its parent folder."""
    out: dict[str, str] = {}
    for e in sorted(library(), key=lambda x: -float(x.get("used") or 0)):
        lab = label(e)
        if lab in out:
            lab = f"{lab} · {Path(e['path']).parent.name}"
        out[lab] = e.get("repo") or e["path"]
    return out


# ------------------------------------------------------------------------------------------------ scan
KNOWN = [   # other apps' model folders, scanned only when the user asks
    ("LM Studio", "~/.lmstudio/models"), ("LM Studio", "~/.cache/lm-studio/models"), ("Jan", "~/jan/models"),
    ("Jan", "~/Library/Application Support/Jan/data/models"), ("GPT4All", "~/Library/Application Support/nomic.ai/GPT4All"),
    ("llama.cpp", "~/Library/Caches/llama.cpp"), ("llama.cpp", "~/.cache/llama.cpp"),
]


def model_folders() -> list[str]:
    return [f for f in (paths.settings().get("model_folders") or []) if isinstance(f, str)]


def add_model_folder(folder: str) -> str:
    f = clean(folder)
    if not Path(f).is_dir():
        raise ValueError(f"{f} is not a folder")
    fs = model_folders()
    if f not in fs:
        paths.save_settings(model_folders=fs + [f])
    return f


def _walk(root: Path, depth: int = 4):
    """Model candidates under `root`: folders with weights or an adapter, and GGUF files."""
    try:
        kids = _visible(root)
    except OSError:
        return
    names = {k.name for k in kids}
    if "adapter_config.json" in names or ("config.json" in names and any(n.endswith(WEIGHT_EXT) for n in names)):
        yield root
        return
    for k in kids:
        if k.is_file() and k.suffix.lower() == ".gguf" and "mmproj" not in k.name.lower():
            yield k
        elif k.is_dir() and depth > 0 and not k.name.startswith(("blobs", ".")):
            yield from _walk(k, depth - 1)


def _ollama() -> list[tuple[str, Path]]:
    """Ollama models as (name:tag, GGUF blob) from its manifests."""
    root = Path("~/.ollama/models").expanduser()
    out = []
    for man in (root / "manifests").glob("*/*/*/*"):
        try:
            layers = json.loads(man.read_text()).get("layers") or []
        except Exception:
            continue
        for lay in layers:
            if lay.get("mediaType") == "application/vnd.ollama.image.model":
                blob = root / "blobs" / str(lay.get("digest", "")).replace(":", "-")
                if blob.is_file() and is_gguf(blob):
                    ns = man.parent.parent.name
                    out.append((f"{'' if ns == 'library' else ns + '/'}{man.parent.name}:{man.name}", blob))
    return out


_GEN = ("CausalLM", "ConditionalGeneration", "LMHeadModel", "Seq2SeqLM", "ImageTextToText", "Vision2Seq")


def _generative(snap: Path) -> bool:
    """A cached repo the chat can run (text generation), not an embedding model, VAE or classifier."""
    try:
        cfg = json.loads((snap / "config.json").read_text())
    except Exception:
        return any(snap.glob("*.gguf"))
    arch = " ".join(cfg.get("architectures") or [])
    return any(g in arch for g in _GEN) or ("quantization" in cfg and "model_type" in cfg)


def scan() -> tuple[int, list[str]]:
    """Add what other apps and the user's model folders hold to the library; returns (new entries, places read)."""
    before = {e["path"] for e in library()}
    places = []
    for name, blob in _ollama():
        remember(str(blob), source="Ollama", name=name, touch=False)
    if (Path("~/.ollama/models").expanduser() / "manifests").is_dir():
        places.append("Ollama")
    for app, folder in KNOWN + [("folder", f) for f in model_folders()]:
        root = Path(folder).expanduser()
        if not root.is_dir():
            continue
        places.append(app if app != "folder" else root.name)
        for c in _walk(root):
            remember(str(c), source=app if app != "folder" else "", touch=False)
    for cache in {Path(c) for c in paths.hub_caches()} | {paths.DEFAULT_HF_HUB}:
        if not cache.is_dir():
            continue
        places.append(f"Hub cache {cache.parent.name}/{cache.name}" if cache != paths.DEFAULT_HF_HUB else "Hub cache")
        for repo in cache.glob("models--*"):
            snap = _hf_snapshot(repo)
            if snap is not None and _generative(snap) and any(
                    w.exists() for w in list(snap.glob("*.safetensors")) + list(snap.glob("*.gguf"))):
                remember(str(repo), source="Hub cache", repo=repo.name.removeprefix("models--").replace("--", "/"),
                         touch=False)
    return len({e["path"] for e in library()} - before), places


# ------------------------------------------------------------------------------------------------ loadable
def _slug(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "-", s).strip("-")[:48] or "import"


def _link(src: Path, dst: Path) -> None:
    if dst.is_symlink() or dst.exists():
        dst.unlink()
    dst.symlink_to(src.resolve())


def _fetch_from(donor: str, d: Path, names, token: str | None) -> list[str]:
    """Copy the files in `names` that `d` lacks from a donor folder or Hub repo (configs and tokenizers: KB-sized)."""
    got = []
    dn = clean(donor)
    if looks_local(donor) or Path(dn).is_dir():
        src = Path(dn)
        if src.name.startswith("models--"):
            src = _hf_snapshot(src) or src
        for n in names:
            if (src / n).is_file() and not (d / n).exists():
                shutil.copyfile(src / n, d / n)
                got.append(n)
        return got
    from huggingface_hub import HfApi, hf_hub_download
    try:
        files = set(HfApi(token=token).list_repo_files(dn))
    except Exception as e:
        raise ValueError(f"Could not read {dn} on the Hub ({type(e).__name__}); check the id, or name a local folder") from e
    for n in names:
        if n in files and not (d / n).exists():
            shutil.copyfile(hf_hub_download(dn, n, token=token), d / n)
            got.append(n)
    return got


def _shard_index(d: Path, shards: list[str]) -> None:
    wm = {}
    total = 0
    for s in shards:
        h = _st_header(d / s)
        for k, t in h.items():
            if k != "__metadata__":
                wm[k] = s
                total += (t["data_offsets"][1] - t["data_offsets"][0])
    (d / "model.safetensors.index.json").write_text(json.dumps({"metadata": {"total_size": total}, "weight_map": wm}))


def _standard(f: Found) -> bool:
    """Weights named the way transformers and mlx-lm look for them, with an index for shards."""
    names = [Path(w).name for w in f.files]
    d = Path(f.path)
    st = [n for n in names if n.endswith(".safetensors")]
    if st:
        if not all(n.startswith("model") for n in st):
            return False
        return len(st) == 1 or (d / "model.safetensors.index.json").is_file()
    bins = [n for n in names if n.endswith(".bin")]
    return bool(bins) and all(n.startswith("pytorch_model") for n in bins) and (
        len(bins) == 1 or (d / "pytorch_model.bin.index.json").is_file())


def _convert_pickle(w: Path) -> Path:
    """A .pt / .pth / .ckpt state dict as safetensors in the work folder (on the root disk, not the internal one)."""
    import torch
    from safetensors.torch import save_file
    out = paths.WORK / "imports" / f"{_slug(w.stem)}-{hashlib.sha1(str(w).encode()).hexdigest()[:8]}.safetensors"
    if out.is_file() and _mtime(out) >= _mtime(w):
        return out
    out.parent.mkdir(parents=True, exist_ok=True)
    sd = torch.load(w, map_location="cpu", weights_only=True)
    for k in ("state_dict", "model_state_dict", "model", "module"):
        if isinstance(sd, dict) and isinstance(sd.get(k), dict):
            sd = sd[k]
    sd = {k: v.contiguous() for k, v in sd.items() if hasattr(v, "contiguous")}
    save_file(sd, str(out), metadata={"format": "pt", "source": str(w)})
    paths.clean_appledouble(out.parent)
    return out


def prepare(f: Found, donor: str = "", token: str | None = None) -> str:
    """A folder the runtimes load: symlinks to `f`'s weights and files, plus what `donor` supplies."""
    src = Path(f.path)
    d0 = src if src.is_dir() else src.parent
    key = hashlib.sha1(json.dumps([f.path, donor, [str(_mtime(Path(w))) for w in f.files]]).encode()).hexdigest()[:10]
    d = IMPORTS / f"{_slug(f.name)}-{key}"
    if (d / ".ready").is_file():
        return str(d)
    if d.exists():
        shutil.rmtree(d)
    d.mkdir(parents=True)
    weights = [Path(w) for w in f.files]
    keep = None if src.is_dir() else set(CFG_FILES + TOK_FILES)   # a lone file: only its config and tokenizer
    for x in _visible(d0):
        if (x.is_file() and x not in weights and x.suffix.lower() not in WEIGHT_EXT + (".gguf",)
                and (keep is None or x.name in keep)):
            _link(x, d / x.name)
    pickles = [w for w in weights if w.suffix.lower() in (".pt", ".pth", ".ckpt")]
    weights = [w for w in weights if w not in pickles] + [_convert_pickle(w) for w in pickles]
    st = [w for w in weights if w.suffix == ".safetensors"]
    bins = [w for w in weights if w.suffix == ".bin"]
    if st:
        if len(st) == 1:
            _link(st[0], d / "model.safetensors")
        else:
            names = [f"model-{i + 1:05d}-of-{len(st):05d}.safetensors" for i in range(len(st))]
            for w, n in zip(sorted(st), names):
                _link(w, d / n)
            _shard_index(d, names)
    elif len(bins) == 1:
        _link(bins[0], d / "pytorch_model.bin")
    elif bins:
        raise ValueError("Several .bin files without an index: convert them to safetensors first")
    got = []
    if donor:
        got = _fetch_from(donor, d, CFG_FILES + TOK_FILES, token)
    (d / "bistro_import.json").write_text(json.dumps({"source": f.path, "donor": donor, "added": got}, indent=1))
    (d / ".ready").write_text("")
    return str(d)


def _gguf_path(f: Found, quant: str = "", explicit: str = "") -> str:
    """One GGUF of a folder (the named one, else the requested quant, else the first), linked as .gguf if needed."""
    ggufs = [Path(g) for g in f.files]
    pick = ggufs[0]
    if explicit:
        hit = [g for g in ggufs if g.name == Path(clean(explicit)).name]
        if not hit:
            raise ValueError(f"{explicit} is not among the GGUFs in {f.path}")
        pick = hit[0]
    elif len(ggufs) > 1:
        from .llama_local import _pick
        name = _pick([g.name for g in ggufs], quant or "")
        pick = next((g for g in ggufs if g.name == name), ggufs[0])
    if pick.suffix.lower() == ".gguf":
        return str(pick)
    d = IMPORTS / "gguf"
    d.mkdir(parents=True, exist_ok=True)
    link = d / f"{_slug(f.name)}-{pick.name[-12:]}.gguf"
    if not link.is_symlink():
        _link(pick, link)
    return str(link)


def loadable(path: str, quant: str = "", gguf_file: str = "", token: str | None = None) -> str:
    """What the runtimes load for a local path (see the module docstring); raises with what is missing."""
    f = inspect(path)
    if f.kind == "missing":
        raise ValueError(f"Nothing at {f.path}: check the path (or pick it with the 📁 in the field)")
    if f.kind == "dataset":
        raise ValueError(f"{f.path} holds a dataset: use it in ◉ ATELIER → Hub Dataset ID or Local Path")
    if f.kind == "unknown":
        raise ValueError(f"No weights, GGUF or adapter in {f.path}")
    if f.kind == "gguf":
        return _gguf_path(f, quant, gguf_file)
    if f.kind == "adapter":
        return f.path
    donor = donor_for(f.path) or (donor_for(path) if clean(path) != f.path else "")
    if f.kind == "model" and not f.needs and _standard(f):
        return f.path
    if f.needs and not donor and f.base and not looks_local(f.base) and "/" in f.base:
        donor = f.base   # the weights name their source repo
    if f.needs and not donor:
        raise ValueError(f"{f.name} has no {' or '.join(f.needs)}: name a Hub repo or folder that has them in "
                         "Base Model or Config Source (usually the model these weights were trained from)")
    return prepare(f, donor, token)


def shown(repo_id: str) -> str:
    """How a loaded model is named on screen: a prepared folder by the file or folder it was made from."""
    r = str(repo_id or "")
    if r.startswith(str(IMPORTS)):
        try:
            d = Path(r) if Path(r).is_dir() else None
            src = json.loads((d / "bistro_import.json").read_text())["source"] if d else ""
            return src or r
        except Exception:
            return r
    return r


def adapter_base(f: Found) -> str:
    """The base model an adapter attaches to: the user's override, else its own config's."""
    return donor_for(f.path) or f.base


# ------------------------------------------------------------------------------------------------ MLX adapters
def _peft_tensors(d: Path) -> dict:
    import mlx.core as mx
    if (d / "adapter_model.safetensors").is_file():
        return mx.load(str(d / "adapter_model.safetensors"))
    import torch
    sd = torch.load(d / "adapter_model.bin", map_location="cpu", weights_only=True)
    return {k: mx.array(v.float().numpy()) for k, v in sd.items()}


def _module_index(model) -> tuple[dict, str]:
    """MLX Linear modules by (layer, path in the layer) and by top-level name, and the layers' prefix."""
    from mlx.utils import tree_flatten
    names = [k for k, _ in tree_flatten(model.parameters())]
    mods = sorted({k.rsplit(".", 1)[0] for k in names if k.endswith(".weight")})
    pre = ""
    for m in mods:
        hit = re.match(r"(.*?\blayers)\.\d+\.", m)
        if hit:
            pre = hit.group(1)
            break
    return {m: m for m in mods}, pre


def attach_mlx(model, spec: str):
    """Apply an adapter spec to a loaded mlx-lm model: an mlx-lm adapter folder, a PEFT folder, or
    `mix:[{"path":…, "w":…}, …]` (PEFT and/or MLX adapters, weighted). PEFT LoRA factors are converted against the
    model's own module names and written as one mlx-lm adapter (cached), so the delta equals PEFT's
    (scale·w·B·A per module; several adapters concatenate their ranks, which sums their deltas exactly)."""
    import mlx.core as mx
    from mlx_lm.tuner.utils import load_adapters

    items = json.loads(spec[4:]) if spec.startswith("mix:") else [{"path": spec, "w": 1.0}]
    items = [dict(it, path=clean(it["path"])) for it in items]
    if len(items) == 1 and float(items[0].get("w", 1.0)) == 1.0 and inspect(items[0]["path"]).fmt == "mlx":
        return load_adapters(model, items[0]["path"])
    key = hashlib.sha1(json.dumps([[it["path"], float(it.get("w", 1)), _mtime(Path(it["path"]))] for it in items]).encode()).hexdigest()[:12]
    out = IMPORTS / "mlx-adapters" / key
    if not (out / "adapters.safetensors").is_file():
        _convert_for_mlx(model, items, out)
    return load_adapters(model, str(out))


def _convert_for_mlx(model, items: list[dict], out: Path) -> None:
    import mlx.core as mx

    mods, pre = _module_index(model)
    parts: dict[str, list] = {}       # mlx module -> [(A (r, in), sB (out, r))]
    skipped: set[str] = set()
    for it in items:
        d = Path(it["path"])
        w = float(it.get("w", 1.0))
        f = inspect(str(d))
        if f.kind != "adapter":
            raise ValueError(f"{d} is not an adapter folder")
        cfg = json.loads((d / "adapter_config.json").read_text())
        if f.fmt == "mlx":
            t = mx.load(str(d / "adapters.safetensors"))
            scale = float((cfg.get("lora_parameters") or {}).get("scale", 1.0))
            for k, a in t.items():
                if k.endswith(".lora_a"):
                    m = k[: -len(".lora_a")]
                    parts.setdefault(m, []).append((a.T, (scale * w * t[m + ".lora_b"]).T))
            continue
        if cfg.get("use_dora"):
            raise ValueError(f"{d.name} is a DoRA adapter: attach it on torch (Execution Backend torch · MPS)")
        r0, a0 = float(cfg.get("r", 8)), float(cfg.get("lora_alpha", cfg.get("r", 8)))
        rp, ap = cfg.get("rank_pattern") or {}, cfg.get("alpha_pattern") or {}
        t = _peft_tensors(d)
        for k in t:
            if ".lora_A" not in k or not k.endswith(".weight"):
                if "modules_to_save" in k or "lora_embedding" in k or "lora_magnitude" in k:
                    skipped.add(k.split(".modules_to_save")[0].split(".lora_")[0])
                continue
            hf = k.split(".lora_A")[0]
            bk = k.replace(".lora_A", ".lora_B")
            if bk not in t:
                continue
            rel = hf.removeprefix("base_model.model.")
            target = _match(rel, mods, pre)
            if target is None:
                skipped.add(rel)
                continue
            short = rel.rsplit(".", 1)[-1]
            r = float(next((v for p, v in rp.items() if rel.endswith(p) or short == p), r0))
            al = float(next((v for p, v in ap.items() if rel.endswith(p) or short == p), a0))
            s = al / (math.sqrt(r) if cfg.get("use_rslora") else r)
            parts.setdefault(target, []).append((t[k], s * w * t[bk]))
    if not parts:
        raise ValueError("No adapter module matches this model's layers: is it the adapter's base model?"
                         + (f" (unmatched: {', '.join(sorted(skipped)[:4])})" if skipped else ""))
    R = max(sum(a.shape[0] for a, _ in v) for v in parts.values())
    tensors, keys, top = {}, set(), set()
    for m, v in parts.items():
        A = mx.concatenate([a for a, _ in v], axis=0)          # (r, in)
        B = mx.concatenate([b for _, b in v], axis=1)          # (out, r)
        if A.shape[0] < R:
            A = mx.concatenate([A, mx.zeros((R - A.shape[0], A.shape[1]), dtype=A.dtype)], axis=0)
            B = mx.concatenate([B, mx.zeros((B.shape[0], R - B.shape[1]), dtype=B.dtype)], axis=1)
        tensors[m + ".lora_a"] = A.T.astype(mx.float32)
        tensors[m + ".lora_b"] = B.T.astype(mx.float32)
        hit = re.match(re.escape(pre) + r"\.\d+\.(.+)", m) if pre else None
        (keys if hit else top).add(hit.group(1) if hit else m)
    out.mkdir(parents=True, exist_ok=True)
    mx.save_safetensors(str(out / "adapters.safetensors"), tensors)
    n_layers = len(model.layers)
    (out / "adapter_config.json").write_text(json.dumps({
        "fine_tune_type": "lora", "num_layers": n_layers,
        "lora_parameters": {"rank": int(R), "scale": 1.0, "dropout": 0.0, "keys": sorted(keys | top)},
        "bistro_sources": [it["path"] for it in items], "bistro_skipped": sorted(skipped)}, indent=1))


def _match(rel: str, mods: dict, pre: str) -> str | None:
    """The MLX module for a PEFT module path: the same path, or the same `layers.N.…` tail under the MLX prefix."""
    if rel in mods:
        return rel
    hit = re.search(r"\blayers\.(\d+)\.(.+)$", rel)
    if hit and pre and f"{pre}.{hit.group(1)}.{hit.group(2)}" in mods:
        return f"{pre}.{hit.group(1)}.{hit.group(2)}"
    tail = rel.split(".")[-1]
    cands = [m for m in mods if m.endswith("." + tail) and "layers." not in m] if not hit else []
    return cands[0] if len(cands) == 1 else None


def mix_spec(a1: str, w1: float, a2: str = "", w2: float = 0.0) -> str:
    items = [{"path": clean(a1), "w": float(w1)}] + ([{"path": clean(a2), "w": float(w2)}] if (a2 or "").strip() else [])
    if len(items) == 1 and items[0]["w"] == 1.0:
        return items[0]["path"]
    return "mix:" + json.dumps(items)


# ------------------------------------------------------------------------------------------------ datasets
def load_local_dataset(path: str, split: str = "train"):
    """A dataset from a local file or folder: data files, a `save_to_disk` folder, or a folder of data files."""
    from datasets import DatasetDict, load_dataset, load_from_disk
    p = Path(clean(path))
    if not p.exists():
        raise ValueError(f"Nothing at {p}")
    sp = re.sub(r"\[.*\]$", "", (split or "train").strip()) or "train"
    if p.is_dir() and _has(p, ("dataset_info.json", "state.json", "dataset_dict.json")):
        ds = load_from_disk(str(p))
        if isinstance(ds, DatasetDict):
            ds = ds[sp] if sp in ds else ds[next(iter(ds))]
        return ds
    if p.is_file():
        ext = p.suffix.lower()
        kind = {".json": "json", ".jsonl": "json", ".csv": "csv", ".tsv": "csv", ".parquet": "parquet",
                ".txt": "text", ".arrow": "arrow"}.get(ext)
        if kind is None:
            raise ValueError(f"{p.name}: use .json, .jsonl, .csv, .tsv, .parquet, .arrow or .txt")
        kw = {"delimiter": "\t"} if ext == ".tsv" else {}
        return load_dataset(kind, data_files=str(p), split="train", **kw)
    return load_dataset(str(p), split=sp)


# ------------------------------------------------------------------------------------------------ picker
_PICK_JS = r"""
ObjC.import('AppKit');
function run(argv) {
  var app = $.NSApplication.sharedApplication;
  app.setActivationPolicy($.NSApplicationActivationPolicyAccessory);
  app.activateIgnoringOtherApps(true);
  var p = $.NSOpenPanel.openPanel;
  var mode = argv[0];
  p.canChooseFiles = mode !== 'folder';
  p.canChooseDirectories = mode !== 'file';
  p.allowsMultipleSelection = false;
  p.treatsFilePackagesAsDirectories = true;
  p.canCreateDirectories = mode === 'folder';
  p.message = $(argv[1] || '');
  p.prompt = $('Use');
  if (argv[2]) p.directoryURL = $.NSURL.fileURLWithPath($(argv[2]));
  if (p.runModal != $.NSModalResponseOK) return '';
  return ObjC.unwrap(p.URL.path);
}
"""


def pick(mode: str = "any", message: str = "", start: str = "") -> str:
    """The macOS open panel (files and folders, or only one of them); '' when cancelled. The path is used where it
    is: nothing is uploaded or copied."""
    if not IS_MAC:
        raise ValueError("The file picker needs macOS: type or paste the path instead")
    s = clean(start)
    sd = s if Path(s).is_dir() else (str(Path(s).parent) if s and Path(s).parent.is_dir() else "")
    if not sd:
        last = paths.settings().get("last_pick_dir") or ""
        sd = last if Path(last).is_dir() else str(Path.home())
    try:
        r = subprocess.run(["osascript", "-l", "JavaScript", "-e", _PICK_JS, mode, message, sd], capture_output=True,
                           text=True, timeout=900)
    except subprocess.TimeoutExpired:
        return ""
    out = r.stdout.strip()
    if out:
        paths.save_settings(last_pick_dir=str(Path(out).parent if Path(out).is_file() else Path(out)))
    return out


# ------------------------------------------------------------------------------------------------ offline
def set_offline(on: bool) -> None:
    """Hub offline mode: every load uses what is already on this Mac (huggingface_hub reads the flag per call)."""
    import huggingface_hub.constants as C
    C.HF_HUB_OFFLINE = bool(on)
    if on:
        os.environ["HF_HUB_OFFLINE"] = "1"
    else:
        os.environ.pop("HF_HUB_OFFLINE", None)
    try:
        import transformers.utils.hub as TH
        if hasattr(TH, "_is_offline_mode"):
            TH._is_offline_mode = bool(on)
    except Exception:
        pass


def adapter_dir(ref: str, token: str | None = None) -> str:
    """A local folder for an adapter reference: the path itself, or the adapter files of a Hub repo (`repo::sub`
    for a subfolder; a repo of checkpoint-N folders gives its latest), downloaded once into the Hub cache."""
    ref = (ref or "").strip()
    if looks_local(ref) or Path(clean(ref)).is_dir():
        f = inspect(ref)
        if f.kind != "adapter":
            raise ValueError(f"{f.path} is not an adapter folder (no adapter_config.json)")
        return f.path
    from huggingface_hub import snapshot_download

    from bistro.quant_peft import _resolve_adapter_source
    repo, kw = _resolve_adapter_source(ref, token)
    sub = kw.get("subfolder", "")
    pats = [f"{sub}/{n}" if sub else n for n in ("adapter_config.json",) + ADAPTER_FILES]
    snap = Path(snapshot_download(repo, allow_patterns=pats, token=token))
    paths.clean_appledouble(snap.parent.parent)
    return str(snap / sub) if sub else str(snap)
