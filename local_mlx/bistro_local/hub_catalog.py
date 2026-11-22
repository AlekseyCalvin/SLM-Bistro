"""Metadata-only Hub discovery and independent local bookmarks.

Search/inspection fetch metadata, never weight files. A favorite is independent of the download cache and survives
model eviction. Adapters are model repositories on the Hub; their local kind stays distinct for UI routing.
"""
from __future__ import annotations

import time
from dataclasses import asdict, dataclass
from pathlib import Path

from huggingface_hub import HfApi

from . import paths, statefiles


@dataclass
class Search:
    query: str = ""
    kind: str = "model"
    task: str = ""
    author: str = ""
    tags: str = ""
    format: str = "all"
    sort: str = "trending_score"
    limit: int = 30
    min_parameters_b: float = 0
    max_parameters_b: float = 0
    library: str = ""
    family: str = ""
    relation: str = ""
    base_model: str = ""
    quantization: str = ""
    languages: str = ""
    dataset: str = ""
    max_download_gb: float = 0


def _api():
    return HfApi()  # common HF sign-in / HF_TOKEN, never a token sent from the browser


def _formats(siblings, tags: list[str], library: str) -> tuple[str, list[str]]:
    names = [str(getattr(f, "rfilename", "") or (f.get("name", "") if isinstance(f, dict) else f)) for f in siblings]
    fmts: list[str] = []
    if any(n.endswith(".gguf") for n in names) or "gguf" in tags:
        fmts.append("gguf")
    if "mlx" in tags or library in ("mlx", "mlx-lm", "mlx-vlm"):
        fmts.append("mlx")
    if any(n.endswith(".onnx") for n in names) or "onnx" in tags or library == "onnxruntime":
        fmts.append("onnx")
    if any(n.endswith(".safetensors") for n in names) or "safetensors" in tags:
        fmts.append("safetensors")
    if any(n.endswith((".bin", ".pt", ".pth")) for n in names) and "safetensors" not in fmts:
        fmts.append("pytorch")
    primary = fmts[0] if fmts else "unknown"
    if "gguf" in fmts:
        primary = "gguf"
    elif "mlx" in fmts:
        primary = "mlx"
    elif "onnx" in fmts and "safetensors" not in fmts:
        primary = "onnx"
    return primary, fmts


def _quant_from_meta(item_id: str, tags: list[str]) -> tuple[dict | None, float | None]:
    import re
    quant_tags = [t for t in tags if ":" not in t and any(x in t.lower() for x in (
        "quant", "gptq", "awq", "fp8", "mxfp", "nvfp", "int4", "int8", "4bit", "8bit", "4-bit", "8-bit", "compressed-tensors"
    ))]
    match = re.search(r"(?i)(?:[-_]q|[-_])(\d+(?:\.\d+)?)(?:bits?|bpw|(?:_[a-z])|\b)", item_id)
    bits = float(match[1]) if match else (4.0 if any("4bit" in t.lower() or "4-bit" in t.lower() or "gptq" in t.lower() or "awq" in t.lower() for t in tags)
                                           else 8.0 if any("8bit" in t.lower() or "8-bit" in t.lower() or "fp8" in t.lower() for t in tags) else None)
    if not (quant_tags or match):
        return None, None
    return {"scheme": next(iter(quant_tags), "mlx" if "mlx" in tags else "unknown"),
            "bits": bits, "basis": "tags/name estimate; select to resolve headers"}, bits


def _iter_siblings(item) -> list:
    raw = getattr(item, "siblings", None)
    return list(raw) if isinstance(raw, (list, tuple)) else []


def search(options: Search) -> list[dict]:
    api = _api()
    filters = [t.strip() for t in options.tags.split(",") if t.strip()]
    if options.kind == "adapter":
        filters.append("peft")
    if options.format.lower() in ("mlx", "gguf", "safetensors", "onnx"):
        filters.append(options.format.lower())
    filters.extend(x.strip() for x in options.languages.split(",") if x.strip())
    if options.library:
        filters.append(options.library)
    if options.family:
        filters.append(options.family)
    if options.dataset:
        filters.append("dataset:" + options.dataset)
    if options.base_model:
        filters.append("base_model:" + options.base_model)
    filters=list(dict.fromkeys(filters))
    postfilter = any((options.min_parameters_b, options.max_parameters_b, options.relation,
                      options.quantization, options.max_download_gb))
    kw = dict(search=options.query or None, author=options.author or None, filter=filters or None,
              sort=options.sort, limit=max(1, min(300, int(options.limit) * (4 if postfilter else 1))))
    if options.kind == "dataset":
        found = api.list_datasets(**kw, task_categories=options.task or None)
    elif options.kind in ("model", "adapter"):
        found = api.list_models(**kw, pipeline_tag=options.task or None,
                               expand=["pipeline_tag", "tags", "downloads", "likes", "lastModified",
                                       "library_name", "safetensors", "gated", "cardData", "siblings"])
    else:
        raise ValueError("Search kind must be model, adapter or dataset")
    out = []
    for item in found:
        safe = getattr(item, "safetensors", None)
        parameters = safe.get("total", 0) if isinstance(safe, dict) else getattr(safe, "total", 0)
        parameters_source='safetensors metadata'
        tags = getattr(item, "tags", None) or []
        if not parameters or any(t in tags for t in ('mlx','gguf','awq','gptq','compressed-tensors')):
            match = __import__('re').search(r"(?i)(\d+(?:\.\d+)?)[-_ ]?([bm])(?:\b|[-_])", item.id)
            if match:
                parameters = int(float(match[1]) * (1e9 if match[2].lower() == "b" else 1e6))
                parameters_source='repository-name estimate'
        if options.min_parameters_b and parameters < options.min_parameters_b * 1e9:
            continue
        if options.max_parameters_b and (not parameters or parameters > options.max_parameters_b * 1e9):
            continue
        card = getattr(item, "card_data", None)
        card = card.to_dict() if hasattr(card, "to_dict") else card or {}
        base = card.get("base_model", "")
        relation=card.get('base_model_relation','')
        relation_source='model card' if relation else 'tags/name inference'
        if not relation:
            evidence=' '.join([item.id,*tags]).lower()
            relation=('adapter' if 'peft' in tags else 'merge' if any('merge' in t.lower() for t in tags) else
                      'quantized' if any('quant' in t or 'gguf' in t for t in tags) or __import__('re').search(r'(?i)(?:\d[-_ ]?bits?|[-_]q[2-8](?:_|\b))',item.id) else
                      'fine-tune' if base or __import__('re').search(r'(?:instruct|finetun|fine-tun|\bsft\b|\bdpo\b|\brlhf\b|\bchat\b)',evidence) else
                      'base' if 'base' in tags or __import__('re').search(r'(?i)[-_]base(?:$|[-_])',item.id) else 'unknown')
        if options.relation and options.relation.lower().replace("fine-tune", "finetune") not in str(relation).lower().replace("fine-tune", "finetune"):
            continue
        haystack = (item.id + " " + " ".join(tags)).lower()
        if options.quantization and options.quantization.lower() not in haystack:
            continue
        siblings = _iter_siblings(item)
        if options.max_download_gb and (not siblings or any(getattr(f, "size", None) is None for f in siblings)):
            try:
                detailed = api.repo_info(item.id, repo_type="dataset" if options.kind == "dataset" else "model", files_metadata=True)
                siblings = list(getattr(detailed, "siblings", None) or [])
            except Exception:
                continue
        download_bytes = sum(getattr(f, "size", 0) or 0 for f in siblings)
        if options.max_download_gb and (not download_bytes or download_bytes > options.max_download_gb * 1e9):
            continue
        from .registration import fit
        tags_list = list(tags) if isinstance(tags, (list, tuple)) else []
        lib = getattr(item, "library_name", "") or ""
        primary_fmt, all_fmts = _formats(siblings, tags_list, lib)
        if options.format != "all" and primary_fmt != "unknown" and options.format.lower() not in all_fmts:
            continue
        quantization, quant_bits = _quant_from_meta(item.id, tags_list)
        known_size = bool(siblings) and all(getattr(f, "size", None) is not None for f in siblings)
        est_bytes = download_bytes if known_size else (int(parameters * ((quant_bits or (4.5 if primary_fmt in ("mlx", "gguf") else 16.0)) / 8.0)) if parameters else None)
        fit_row = fit(est_bytes)
        if not known_size and est_bytes:
            fit_row["basis"] = "estimated from parameter count and format; select to inspect exact file sizes"
            fit_row["estimated"] = True
        author = item.id.split("/", 1)[0] if "/" in item.id else (getattr(item, "author", "") or "")
        out.append({"source": "hub", "size_bytes": download_bytes if known_size else None, "estimated_bytes": est_bytes,
                    "format": primary_fmt, "formats": all_fmts,
                    "quantization": quantization, "fits": fit_row,
                    "id": item.id, "author": author, "name": item.id.split("/", 1)[-1],
                    "kind": options.kind, "task": getattr(item, "pipeline_tag", "") or "",
                    "library": lib, "parameters": parameters or 0,
                    "downloads": getattr(item, "downloads", 0) or 0, "likes": getattr(item, "likes", 0) or 0,
                    "updated": str(getattr(item, "last_modified", "") or ""),
                    "tags": tags_list, "base_model": base, "relation": relation, "relation_source": relation_source,
                    "download_bytes": download_bytes,
                    "parameters_source": parameters_source, "gated": getattr(item, "gated", False),
                    "files": [{"name": getattr(f, "rfilename", ""), "bytes": getattr(f, "size", None)} for f in siblings[:40]]})
        if len(out) >= int(options.limit):
            break
    return out


def _cached_facts(model_id: str) -> dict:
    import hashlib
    p = paths.SETTINGS_DIR / "registration" / (hashlib.sha256((str(model_id).strip() + "@None").encode()).hexdigest() + ".json")
    return statefiles.read(p) or {}


def local_catalog(options: Search | None = None) -> list[dict]:
    """Local folders and files in the same row shape as Hub search, without network or weight loading."""
    import datetime as _dt
    import json
    from . import library as L, workspace as W
    from .registration import fit
    opt = options or Search()
    q = (opt.query or "").strip().lower()
    want_fmt = (opt.format or "all").lower()
    want_task = (opt.task or "").strip().lower()
    want_author = (opt.author or "").strip().lower()
    want_quant = (opt.quantization or "").strip().lower()
    want_kind = (opt.kind or "model").lower()
    seen: set[str] = set()
    rows: list[dict] = []

    inv = L.inventory().get("items", [])
    lib = W.library()
    candidates = []
    for it in inv:
        p = str(it.get("path") or it.get("id") or "").strip()
        if p and p not in seen:
            seen.add(p)
            candidates.append(it)
    for it in lib:
        p = str(it.get("id") or it.get("name") or "").strip()
        if not p or p in seen:
            continue
        ep = Path(p).expanduser()
        if ep.exists() or p.startswith(("/", "~")):
            seen.add(p)
            candidates.append({"id": p, "name": it.get("name") or ep.name, "kind": it.get("kind", "model"),
                               "path": str(ep), "source": "workspace", "bytes": 0, "updated": it.get("added", 0)})

    for it in candidates:
        kind = str(it.get("kind") or "model")
        if kind == "dataset" and want_kind != "dataset":
            continue
        if want_kind == "adapter" and kind != "adapter":
            continue
        path_str = str(it.get("path") or it.get("id") or "")
        p = Path(path_str).expanduser()
        name = str(it.get("name") or p.name or path_str)
        facts = _cached_facts(path_str)
        cfg = {}
        if not facts and p.is_dir() and (p / "config.json").is_file():
            try:
                cfg = json.loads((p / "config.json").read_text())
            except (OSError, ValueError):
                cfg = {}
        fmt = str(it.get("format") or facts.get("format") or "")
        files = facts.get("files") or []
        if not files and p.is_dir():
            try:
                files = [{"name": f.name, "bytes": f.stat().st_size} for f in sorted(p.iterdir())[:40] if f.is_file() and not f.name.startswith(".")]
            except OSError:
                files = []
        elif not files and p.is_file():
            try:
                files = [{"name": p.name, "bytes": p.stat().st_size}]
            except OSError:
                files = []
        names = [f["name"] for f in files]
        fmts: list[str] = []
        if fmt == "gguf" or any(n.endswith(".gguf") for n in names):
            fmts.append("gguf")
        if fmt == "mlx" or (facts.get("runtime", "").startswith("mlx") and facts.get("quantization")) or "mlx" in str(it.get("source", "")).lower():
            fmts.append("mlx")
        if fmt == "onnx" or any(n.endswith(".onnx") for n in names):
            fmts.append("onnx")
        if fmt == "safetensors" or any(n.endswith(".safetensors") for n in names):
            fmts.append("safetensors")
        if not fmts:
            fmts = [fmt or "local"]
        primary_fmt = fmts[0]
        if want_fmt != "all" and want_fmt not in fmts and primary_fmt != want_fmt:
            continue
        params = int(facts.get("parameters") or 0)
        if opt.min_parameters_b and params < opt.min_parameters_b * 1e9:
            continue
        if opt.max_parameters_b and (not params or params > opt.max_parameters_b * 1e9):
            continue
        size_bytes = int(it.get("bytes") or facts.get("weight_bytes") or facts.get("size_bytes") or 0)
        if not size_bytes and files:
            size_bytes = sum(int(f.get("bytes") or 0) for f in files)
        quant = facts.get("quantization") or ({"scheme": "mlx", "bits": (cfg.get("quantization") or {}).get("bits"), "basis": "config.json"} if cfg.get("quantization") else None)
        quant_text = (quant.get("scheme", "") + " " + str(quant.get("bits", ""))).lower() if quant else ""
        if want_quant and want_quant not in (quant_text + " " + name.lower()):
            continue
        task = str(it.get("task") or cfg.get("pipeline_tag") or ("image-text-to-text" if any(k in cfg for k in ("vision_config", "vision_tower")) else "text-generation" if cfg or facts else ""))
        if want_task and want_task not in task.lower():
            continue
        if want_author and want_author not in ("local", path_str.lower(), name.lower()):
            continue
        if q and q not in f"{name} {path_str} {primary_fmt} {task}".lower():
            continue
        mtime = float(it.get("updated") or (p.stat().st_mtime if p.exists() else 0) or 0)
        updated_iso = _dt.datetime.fromtimestamp(mtime, _dt.timezone.utc).isoformat() if mtime else ""
        fits = facts.get("fits") or fit(size_bytes or None)
        rows.append({
            "source": "local",
            "id": path_str,
            "path": path_str,
            "author": "local",
            "name": name,
            "kind": kind,
            "task": task,
            "library": str(it.get("library") or facts.get("runtime") or cfg.get("model_type") or ""),
            "parameters": params,
            "parameters_source": "weight headers" if params else "select to resolve",
            "size_bytes": size_bytes or None,
            "download_bytes": size_bytes,
            "estimated_bytes": size_bytes or None,
            "format": primary_fmt,
            "formats": fmts,
            "quantization": quant,
            "fits": fits,
            "downloads": None,
            "likes": None,
            "updated": updated_iso,
            "tags": ["local", str(it.get("source") or "folder"), *fmts],
            "base_model": "",
            "relation": "adapter" if kind == "adapter" else ("quantized" if quant else "local"),
            "relation_source": "local inventory",
            "gated": False,
            "files": files[:40],
        })
    if opt.sort in ("last_modified", "created_at"):
        rows.sort(key=lambda r: r.get("updated") or "", reverse=True)
    else:
        rows.sort(key=lambda r: r.get("name", "").lower())
    return rows[: max(1, int(opt.limit or 30))]


def inspect(repo_id: str, kind: str = "model") -> dict:
    from . import registration as R
    target = str(repo_id).strip()
    p = Path(target).expanduser()
    if p.exists():
        d = p if p.is_dir() else p.parent
        files = []
        if p.is_file():
            files = [{"name": p.name, "bytes": p.stat().st_size}]
        else:
            for x in sorted(d.rglob("*")):
                if x.is_file() and not any(part.startswith(".") for part in x.relative_to(d).parts):
                    files.append({"name": str(x.relative_to(d)), "bytes": x.stat().st_size})
                    if len(files) >= 200:
                        break
        readme = ""
        for cand in ("README.md", "readme.md"):
            rp = d / cand
            if rp.is_file():
                try:
                    readme = rp.read_text(encoding="utf-8", errors="replace")[:65536]
                except OSError:
                    pass
                break
        cfg = {}
        if (d / "config.json").is_file():
            try:
                cfg = __import__("json").loads((d / "config.json").read_text())
            except (OSError, ValueError):
                cfg = {}
        facts = R.resolve(str(p)) if kind != "dataset" else None
        return {
            "id": str(p),
            "author": "local",
            "name": p.name,
            "source": "local",
            "kind": kind,
            "revision": (facts or {}).get("revision"),
            "task": (facts or {}).get("runtime") or cfg.get("pipeline_tag"),
            "config": cfg,
            "card": None,
            "readme": readme,
            "files": files,
            "facts": facts,
            "url": "",
        }
    repo_type = "dataset" if kind == "dataset" else "model"
    info = _api().repo_info(target, repo_type=repo_type, files_metadata=True)
    card = getattr(info, "card_data", None)
    card = card.to_dict() if hasattr(card, "to_dict") else card
    readme = ""
    if repo_type == "model":
        try:
            from .lean.card import fetch
            readme = fetch(target).get("readme") or ""
        except Exception:
            readme = ""
    facts = None
    if repo_type == "model":
        try:
            facts = R.resolve(target, revision=info.sha)
        except Exception:
            facts = None
    return {
        "id": info.id,
        "author": info.id.split("/", 1)[0] if "/" in info.id else "",
        "name": info.id.split("/", 1)[-1],
        "source": "hub",
        "kind": kind,
        "revision": info.sha,
        "task": getattr(info, "pipeline_tag", None),
        "library": getattr(info, "library_name", None),
        "config": getattr(info, "config", None),
        "card": card,
        "readme": readme,
        "files": [{"name": f.rfilename, "bytes": f.size or 0} for f in info.siblings or []],
        "facts": facts,
        "url": f"https://huggingface.co/{'datasets/' if repo_type == 'dataset' else ''}{target}",
    }


def favorites_path() -> Path:
    return paths.SETTINGS_DIR / "favorites.json"


def favorites(kind: str = "all") -> list[dict]:
    items = statefiles.read(favorites_path()).get("items", [])
    return [i for i in items if kind == "all" or i["kind"] == kind]


def favorite(repo_id: str, kind: str = "model", note: str = "", tags: list[str] | None = None) -> dict:
    if kind not in ("model", "adapter", "dataset", "space") or not repo_id.strip():
        raise ValueError("A favorite needs an id/path and kind (model, adapter, dataset or space)")
    entry = {"id": repo_id.strip(), "kind": kind, "note": note, "tags": tags or [], "saved_at": time.time()}
    def put(c):
        items = c.get("items", [])
        old = next((i for i in items if (i["id"], i["kind"]) == (entry["id"], kind)), None)
        if old:
            entry["saved_at"] = old["saved_at"]
        return {"items": [i for i in items if (i["id"], i["kind"]) != (entry["id"], kind)] + [entry]}
    statefiles.update(favorites_path(), put)
    return entry


def unfavorite(repo_id: str, kind: str = "model") -> None:
    statefiles.update(favorites_path(), lambda c: {"items": [i for i in c.get("items", []) if
                                                              (i["id"], i["kind"]) != (repo_id, kind)]})


def sync_collection(slug: str, entries: list[dict] | None = None) -> int:
    """User-invoked additive sync. Never deletes or rewrites other collection items."""
    api, count = _api(), 0
    for e in entries if entries is not None else favorites():
        if Path(e["id"]).exists() or e["id"].startswith(("/", "~")):
            continue  # local paths are never uploaded
        api.add_collection_item(slug, item_id=e["id"], item_type="model" if e["kind"] == "adapter" else e["kind"],
                                note=e.get("note") or None, exists_ok=True)
        count += 1
    return count


def create_collection(title: str, private: bool = True) -> str:
    return _api().create_collection(title, private=private, exists_ok=True).slug


def import_collection(slug: str) -> int:
    collection = _api().get_collection(slug)
    for it in collection.items:
        note = it.note.text if hasattr(it.note, "text") else str(it.note or "")
        favorite(it.item_id, it.item_type, note, ["collection:" + slug])
    return len(collection.items)
