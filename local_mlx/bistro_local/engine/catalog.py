"""The picker inventory. Only filesystem receipts and checkpoint headers are read here."""
from __future__ import annotations

from collections import defaultdict
from copy import deepcopy
from pathlib import Path
import re
import threading

from .. import library, paths, quant_store, statefiles
from ..model_facts import components
from . import history, host
from .settings import model_context


_LOCK = threading.Lock()
_CACHED = None
_WEIGHTS = (".safetensors", ".bin", ".pt", ".pth", ".gguf", ".onnx")
_FLOAT = {"F64": "fp64", "F32": "fp32", "F16": "fp16", "BF16": "bf16",
          "float64": "fp64", "float32": "fp32", "float16": "fp16", "bfloat16": "bf16"}
_STAGING = {"staging", "temporary", "interrupted"}


def _models_in(container, watch, levels):
    watch.add(container)
    try:
        children = [p for p in container.iterdir() if not p.name.startswith(".")]
    except OSError:
        return
    weights = [p for p in children if p.is_file() and p.suffix.lower() in _WEIGHTS]
    if weights:
        if not (container / "adapter_config.json").is_file():
            yield container
        return
    if levels:
        for child in children:
            if child.is_dir() and not child.is_symlink():
                yield from _models_in(child, watch, levels - 1)


def _stamp(p):
    try:
        s = p.stat()
        return (s.st_dev, s.st_ino, s.st_ctime_ns, s.st_mtime_ns, s.st_size)
    except OSError:
        return None


def _state_path():
    from ..frame_rpc import _status

    st = host.status()
    if st["loaded"]:
        return st["path"] or st["repo"], st["repo"]
    legacy = _status()
    if legacy.get("status") == "loaded":
        return legacy.get("path") or legacy.get("repo"), legacy.get("repo")
    return "", ""


def _formats(files):
    kinds = {Path(f["name"]).suffix.lower() for f in files}
    return (kinds & set(_WEIGHTS)) - {".gguf", ".onnx"}, ".gguf" in kinds


def _model_module(package, family):
    import importlib.util

    spec = importlib.util.find_spec(package)
    if not isinstance(family, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", family) or not spec or not spec.submodule_search_locations:
        return False
    modules = Path(next(iter(spec.submodule_search_locations))) / "models"
    file = modules / family.replace("-", "_")
    if file.with_suffix(".py").is_file() or (file / "__init__.py").is_file():
        return True
    if package == "mlx_lm":
        from ..mlx_models import has_model
        return has_model(family)
    return False


def available():
    return {r["id"] for r in host.backends() if r["available"]} - {"auto"}


def backends(cfg, files, precision, installed, *, library_name=""):
    """Installed routes consistent with the advertised format and architecture."""
    dense, gguf = _formats(files)
    text = cfg.get("text_config") or cfg
    family = cfg.get("model_type") or text.get("model_type") or ""
    vlm = any(cfg.get(k) for k in ("vision_config", "vision_tower", "audio_config", "audio_encoder_config"))
    native = bool(cfg.get("model_file"))
    method = (precision or {}).get("format", "").lower()
    mlx_only = native or library_name in ("mlx", "mlx-lm", "mlx-vlm") or (
        cfg.get("quantization") and cfg.get("quantization_config") in (None, cfg["quantization"]))
    accelerator_quant = {
        "nf4": "bitsandbytes", "bitsandbytes": "bitsandbytes", "bitsandbytes_4bit": "bitsandbytes",
        "bitsandbytes_8bit": "bitsandbytes", "gptq": "gptqmodel", "awq": "awq",
    }
    cpu_quant = method.startswith(("quanto", "dynamic_int", "int4_weight", "int8_weight", "plan:"))
    result = []
    if "mlx" in installed and (
        native or (".safetensors" in dense and
                   (_model_module("mlx_vlm" if vlm else "mlx_lm", family)
                    or library_name in ("mlx", "mlx-lm", "mlx-vlm")) and (mlx_only or not (precision or {}).get("quantized")))
    ):
        result.append("mlx")
    if dense and not mlx_only and (family or cfg.get("architectures") or library_name == "transformers"):
        allowed = {"torch-cpu"} if cpu_quant else {"torch-mps", "torch-cuda", "torch-cpu"}
        if method in accelerator_quant:
            import importlib.util
            allowed = {"torch-cuda"} if importlib.util.find_spec(accelerator_quant[method]) else set()
        elif method == "packed/unknown":
            allowed = set()
        result.extend(b for b in ("torch-mps", "torch-cuda", "torch-cpu") if b in installed & allowed)
    if gguf and "llama.cpp" in installed:
        result.append("llama.cpp")
    return result


def precision(cfg, quant, gg, dtypes=(), saved=None):
    scheme = str(saved or (quant or {}).get("scheme") or "")
    bits = (quant or {}).get("bits")
    if scheme and scheme.upper() not in ("F32", "F16", "BF16"):
        if not isinstance(bits, (int, float)):
            match = re.search(r"(?:int|fp|float|mlx q[ -]?)([0-9]+)", scheme)
            bits = int(match[1]) if match else None
        return {"format": scheme, "bits": bits, "quantized": True if scheme != "GGUF" else None}
    text = cfg.get("text_config") or cfg
    values = [_FLOAT.get(d, d) for d in dtypes if d]
    known = set(values)
    dtype = next(iter(known)) if len(known) == 1 else (
        "mixed" if len(known) > 1 else _FLOAT.get(gg.get("quant")) or
        _FLOAT.get(text.get("dtype") or text.get("torch_dtype")))
    if not dtype:
        return None
    return {"format": dtype, "bits": int(dtype.lstrip("bfp")) if dtype != "mixed" and
            dtype.lstrip("bfp").isdigit() else None, "quantized": False}


def _parameter_count(cfg, gg):
    for name in ("num_parameters", "n_parameters", "parameter_count"):
        value = cfg.get(name) or gg.get("general." + name)
        if isinstance(value, int) and value > 0:
            return value
    # GGUF size_label is a rounded label, so it cannot supply an exact count.
    return None


def _fact_fields(cfg, files, p, gg, parameters, installed, *, library_name=""):
    text = cfg.get("text_config") or cfg
    arch = gg.get("arch")
    return dict(family=cfg.get("model_type") or text.get("model_type") or arch,
                parameters=parameters or _parameter_count(cfg, gg),
                context=model_context(cfg) or gg.get(f"{arch}.context_length"),
                stored_precision=p, backends=backends(cfg, files, p, installed, library_name=library_name))


def _candidates(roots, watch):
    collected = []
    indexes = (library._index(), paths.SETTINGS_DIR / "library.json", paths.SETTINGS_DIR / "settings.json",
               quant_store._index_file())
    watch.update(indexes)
    collected.extend(library._entries())
    for e in statefiles.read(indexes[1]).get("items", []) + list(paths.settings().get("local_models") or []):
        if not isinstance(e, dict):
            continue
        path = e.get("path") or e.get("id") or ""
        if Path(path).is_absolute():
            collected.append(dict(e, id=e.get("id") or path, path=path, kind="model", source="imported"))
    for root in roots:
        for folder in ("models", "lms", "vlms", "mlx", "quantized"):
            base = paths.library_folder(folder, root)
            for p in _models_in(base, watch, 2):
                identifier = str(p.relative_to(base)) if folder == "models" else p.name
                collected.append(dict(id=identifier, path=str(p), kind="model", source="local", root=str(root)))
    for cache in paths.hub_caches():
        watch.add(cache)
        for repo in cache.glob("models--*"):
            watch.add(repo / "snapshots")
    collected.extend(dict(e, source="legacy-cache") for e in library.legacy() if e.get("revision"))
    for item in statefiles.read(indexes[3]).values():
        if item.get("path"):
            p = Path(item["path"])
            collected.append(dict(id=p.name, path=str(p), kind="model", source="quantized", revision=item.get("revision")))
    return collected


def _receipt_used(identifier):
    return statefiles.read(history._file(identifier)).get("loaded_at") or 0


def _build(roots, installed):
    watch, seen, rows, copies = set(), set(), [], defaultdict(list)
    for entry in _candidates(roots, watch):
        if entry.get("kind") not in ("model", "gguf") or entry.get("status") in _STAGING:
            continue
        p = Path(entry["path"]).expanduser().resolve()
        if p in seen or not p.exists():
            continue
        if p.is_dir() and (p / "adapter_config.json").exists():
            continue
        seen.add(p)
        files = [p] if p.is_file() else [f for f in p.rglob("*") if f.is_file()]
        watch.update([p, *files, *(f.parent for f in files)])
        if not any(f.suffix.lower() in _WEIGHTS for f in files):
            continue
        allocated, apparent, inodes = 0, 0, set()
        for file in files:
            try:
                s = file.stat()
            except OSError:
                continue
            if (s.st_dev, s.st_ino) not in inodes:
                inodes.add((s.st_dev, s.st_ino))
                allocated += paths._alloc(s)
                apparent += s.st_size
        try:
            mc = components(str(p), refresh=True)
            cfg, gg = mc["raw_config"], mc["gguf"]
            if gg and not mc["totals"]["params"]:
                from .gguf import read
                candidates = sorted(f for f in files if f.suffix.lower() == ".gguf" and "mmproj" not in f.name.lower())
                if candidates:
                    with candidates[0].open("rb") as stream:
                        gg = gg | read(stream)
            saved = mc.get("saved_precision")
            prec = precision(cfg, mc["quant"], gg, (r.get("weight_dtype") for r in mc["modules"]), saved)
            fields = _fact_fields(cfg, mc["files"], prec, gg, mc["totals"]["params"] or gg.get("parameters"), installed)
            name = entry.get("name") or gg.get("general.name") or host.short_name(str(p))
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            fields = _fact_fields({}, [{"name": f.name} for f in files], None, {}, None, installed)
            name = entry.get("name") or host.short_name(str(p))
        root = entry.get("root") or next((str(r) for r in sorted(roots, key=lambda x: -len(x.parts))
                                         if p.is_relative_to(r)), str(p) if p.is_dir() else str(p.parent))
        key = str(p)
        row = dict(id=entry["id"], name=name, path=key, root=root, source=entry.get("source", "local"),
                   revision=entry.get("revision"), **fields, size_on_disk=allocated, size_bytes=apparent,
                   saved_copies=[], last_used=entry.get("last_used") or None, loaded=False,
                   gguf_files=sorted(str(f.relative_to(p if p.is_dir() else p.parent))
                                     for f in files if f.suffix.lower() == ".gguf"))
        rows.append(row)
        if p.is_dir():
            meta = statefiles.read(p / "bistro_complete.json")
            source = meta.get("source") or entry.get("quantized_from")
            if source and row["stored_precision"]:
                copies[source].append(dict(path=key, format=row["stored_precision"]["format"],
                                            bits=row["stored_precision"]["bits"], size_on_disk=row["size_on_disk"],
                                            revision=meta.get("revision")))
    for row in rows:
        matches = {copy["path"]: copy for key in (row["id"], row["path"]) for copy in copies[key]}
        row["saved_copies"] = [{k: v for k, v in copy.items() if k != "revision"}
                               for copy in matches.values() if copy["path"] != row["path"] and
                               not (copy["revision"] and row["revision"] and copy["revision"] != row["revision"])]
    return rows, {p: _stamp(p) for p in watch}


def inventory():
    """One row per physical model path, with current residency and successful load time."""
    global _CACHED
    roots = paths.library_roots()
    installed = available()
    with _LOCK:
        if (_CACHED is None or _CACHED[:2] != (roots, installed) or
                any(_stamp(p) != old for p, old in _CACHED[3].items())):
            rows, stamps = _build(roots, installed)
            _CACHED = (roots, installed, rows, stamps)
        rows = deepcopy(_CACHED[2])
    loaded, repo = _state_path()
    loaded_path = Path(loaded).expanduser().resolve() if loaded and Path(loaded).is_absolute() else None
    if loaded_path is not None:
        candidates = [row for row in rows if loaded_path.is_relative_to(row["path"])]
        selected = max(candidates, key=lambda row: len(row["path"]), default=None)
    else:
        selected = next((row for row in rows if repo and row["id"] == repo), None)
    for row in rows:
        row["loaded"] = row is selected
        identifiers = {row["id"], row["path"]}
        if row is selected:
            identifiers.update(v for v in (repo, str(loaded_path or "")) if v)
        row["last_used"] = max((_receipt_used(identifier) for identifier in identifiers), default=0) or row["last_used"]
    order = {str(root): i for i, root in enumerate(roots)}
    rows.sort(key=lambda r: (order.get(r["root"], len(order)), r["root"], r["family"] or "", r["name"].casefold(), r["path"]))
    return rows
