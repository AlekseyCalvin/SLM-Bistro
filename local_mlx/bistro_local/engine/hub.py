"""Cancellable, metadata-only Hub picker and explicit repository downloads."""
from __future__ import annotations

import asyncio
from collections import OrderedDict
from hashlib import sha256
import json
import math
from pathlib import Path, PurePosixPath
from queue import Empty, Queue
import struct
import threading
import time
from urllib.parse import quote

try:
    import httpx
except ImportError:  # Recent huggingface_hub installs its own HTTPX distribution.
    import httpx2 as httpx

from .. import library, paths, progress
from ..model_facts import quant_facts
from ..rpc import RpcError
from . import catalog, storage


_HUB = "https://huggingface.co"
_TTL = 300
_CACHE = OrderedDict()
_LOCK = threading.Lock()
_CONFIG_LIMIT = 2_000_000
_HEADER_LIMIT = 8 << 20


class Cancelled(RpcError):
    def __init__(self):
        super().__init__("Cancelled.")


def _check(ctx):
    if ctx is not None and ctx.cancelled.is_set():
        raise Cancelled()


async def _cancellable(work, ctx):
    async def watch():
        while True:
            _check(ctx)
            await asyncio.sleep(.05)

    task = asyncio.create_task(work)
    watcher = asyncio.create_task(watch())
    try:
        done, _ = await asyncio.wait((task, watcher), return_when=asyncio.FIRST_COMPLETED)
        if watcher in done:
            await watcher
        return await task
    finally:
        for waiting in (task, watcher):
            waiting.cancel()
        await asyncio.gather(task, watcher, return_exceptions=True)


def _client(headers):
    # HTTPX drops Authorization on cross-origin redirects to Hub storage.
    # Identity encoding keeps local files and progress in true repository bytes.
    return httpx.AsyncClient(headers=dict(headers, **{"Accept-Encoding": "identity"}), follow_redirects=True,
                             timeout=httpx.Timeout(10, read=30))


def _auth():
    from huggingface_hub.utils import build_hf_headers

    token_header = build_hf_headers().get("authorization")
    return {"authorization": token_header} if token_header else {}


def _url(repo, filename, revision):
    from huggingface_hub import hf_hub_url

    return hf_hub_url(repo, filename, revision=revision, endpoint=_HUB)


async def _json_get(client, url, *, params=None):
    response = await client.get(url, params=params)
    response.raise_for_status()
    return response.json()


async def _prefix(client, url, size, start=0):
    """Read at most the requested bytes, even when a server ignores Range."""
    async with client.stream("GET", url, headers={"Range": f"bytes={start}-{start + size - 1}"}) as r:
        r.raise_for_status()
        if start and r.status_code != 206:
            raise ValueError("Hub storage did not honor the metadata range.")
        if r.status_code == 206 and not r.headers.get("Content-Range", "").startswith(f"bytes {start}-"):
            raise ValueError("Unexpected metadata range.")
        raw = bytearray()
        async for chunk in r.aiter_bytes():
            raw.extend(chunk[:size - len(raw)])
            if len(raw) >= size:
                break
        return bytes(raw)


async def _small_json(client, url):
    raw = await _prefix(client, url, _CONFIG_LIMIT + 1)
    if len(raw) > _CONFIG_LIMIT:
        raise ValueError("Checkpoint configuration is too large for the picker.")
    value = json.loads(raw)
    return value if isinstance(value, dict) else {}


async def _metadata(client, repo, revision):
    path = f"{_HUB}/api/models/{quote(repo, safe='/')}"
    if revision:
        path += "/revision/" + quote(revision, safe="")
    return await _json_get(client, path, params={"blobs": "true"})


def _files(info):
    return [dict(name=s["rfilename"], bytes=s.get("size")) for s in info.get("siblings", [])]


async def _safetensors(client, url):
    raw = await _prefix(client, url, 8)
    length = int.from_bytes(raw, "little")
    if len(raw) != 8 or not 2 <= length <= _HEADER_LIMIT:
        raise ValueError("Invalid or oversized safetensors header.")
    raw = await _prefix(client, url, length, start=8)
    if len(raw) != length:
        raise ValueError("Incomplete safetensors header.")
    return json.loads(raw)


async def _gguf(client, url):
    from io import BytesIO
    from .gguf import read

    raw = await _prefix(client, url, 2 << 20)
    value = read(BytesIO(raw))
    if value and not value.get("parameters") and len(raw) == 2 << 20:
        try:
            tail = await _prefix(client, url, 6 << 20, start=len(raw))
            value |= read(BytesIO(raw + tail))
        except (httpx.HTTPError, ValueError):
            pass
    return value


def _repo_row(info, files):
    card = info.get("cardData") or {}
    tags = info.get("tags") or []
    licence = card.get("license") or next((t.split(":", 1)[1] for t in tags if t.startswith("license:")), None)
    sizes = [f["bytes"] for f in files]
    return dict(id=info.get("id") or info.get("modelId"), name=info.get("id", "").rsplit("/", 1)[-1],
                root=None, path=None, source="hub", revision=info.get("sha"), size_on_disk=None,
                size_bytes=sum(sizes) if sizes and all(isinstance(n, int) for n in sizes) else None,
                saved_copies=[], last_used=None, loaded=False, license=licence, gated=info.get("gated", False),
                gguf_files=[])


def _tensor_count(tensors, cfg):
    quant = cfg.get("quantization") or cfg.get("quantization_config") or {}
    if not isinstance(quant, dict):
        return None
    total = 0
    for name, t in tensors.items():
        module, _, suffix = name.rpartition(".")
        if suffix in ("scales", "biases", "qzeros", "zeros", "weight_scale", "weight_zero_point"):
            continue
        count = math.prod(t["shape"])
        if t.get("dtype") in ("U32", "I32") and suffix in ("weight", "qweight"):
            bits = (quant.get(module) or quant).get("bits")
            if not isinstance(bits, int) or not 1 <= bits <= 32:
                return None
            count = count * 32 // bits
        total += count
    return total or None


async def _facts(client, entry, installed):
    repo, rev = entry.get("id") or entry["modelId"], entry.get("sha")
    try:
        info = entry | await _metadata(client, repo, rev)
    except httpx.HTTPError:
        info = entry
    rev = info.get("sha") or rev
    files = _files(info)
    names = {f["name"] for f in files}
    cfg, saved, tensors, gg = info.get("config") or {}, {}, {}, {}
    row = _repo_row(info, files)
    if "config.json" in names:
        try:
            cfg = await _small_json(client, _url(repo, "config.json", rev)) or cfg
        except (httpx.HTTPError, ValueError):
            pass
    if "bistro_quant.json" in names:
        try:
            saved = await _small_json(client, _url(repo, "bistro_quant.json", rev))
        except (httpx.HTTPError, ValueError):
            pass
    safes = sorted(n for n in names if "/" not in n and n.endswith(".safetensors"))
    ggufs = sorted(n for n in names if n.lower().endswith(".gguf") and "mmproj" not in Path(n).name.lower())
    row["gguf_files"] = ggufs
    parameter_count, dtypes = None, ()
    summary = info.get("safetensors") or {}
    if safes:
        first = "model.safetensors" if "model.safetensors" in safes else safes[0]
        try:
            tensors = {k: v for k, v in (await _safetensors(client, _url(repo, first, rev))).items()
                       if k != "__metadata__" and isinstance(v, dict)}
        except (httpx.HTTPError, ValueError):
            pass
        quant = quant_facts(cfg, tensors, saved=saved)
        dtypes = summary.get("parameters") or {t.get("dtype") for t in tensors.values()}
        if not quant:
            parameter_count = summary.get("total")
        if not parameter_count and 1 <= len(safes) <= 4 and tensors:
            try:
                for shard in (n for n in safes if n != first):
                    header = await _safetensors(client, _url(repo, shard, rev))
                    tensors.update({k: v for k, v in header.items() if k != "__metadata__" and isinstance(v, dict)})
                parameter_count = _tensor_count(tensors, cfg)
            except (httpx.HTTPError, ValueError, TypeError, KeyError, AttributeError):
                pass
    elif ggufs:
        primary = min(ggufs, key=lambda n: ("q4_k_m" not in n.lower(), n))
        try:
            gg = await _gguf(client, _url(repo, primary, rev))
        except (httpx.HTTPError, ValueError):
            pass
        parameter_count = gg.get("parameters")
        quant = quant_facts(cfg, {}, gguf=gg) if gg else None
    else:
        quant = quant_facts(cfg, {})
    if not cfg.get("model_type"):
        cfg = dict(cfg, model_type=next((tag.split(":", 1)[1] for tag in (info.get("tags") or [])
                                        if isinstance(tag, str) and tag.startswith("model_type:")), None))
    p = catalog.precision(cfg, quant, gg, dtypes)
    if gg and gg.get("general.name"):
        row["name"] = gg["general.name"]
    row.update(catalog._fact_fields(cfg, files, p, gg, parameter_count, installed,
                                    library_name=info.get("library_name") or ""))
    return row


async def _search(query, limit, headers, installed):
    async with _client(headers) as client:
        fields = ["sha", "tags", "gated", "cardData", "siblings", "config", "safetensors", "library_name"]
        name = query.split("/", 1)
        params = [("limit", limit), ("search", name[-1]), *(("expand", field) for field in fields)]
        if len(name) == 2:
            params.append(("author", name[0]))
        entries = await _json_get(client, _HUB + "/api/models", params=params)
        gate = asyncio.Semaphore(6)

        async def one(entry):
            async with gate:
                return await _facts(client, entry, installed)

        return await asyncio.gather(*(one(item) for item in entries[:limit]))


def search(query, limit=12, ctx=None):
    from copy import deepcopy

    _check(ctx)
    if not isinstance(query, str) or len(query) > 256:
        raise ValueError("Enter a Hub model name or repository ID.")
    query = query.strip()
    limit = int(limit)
    if not 1 <= limit <= 30:
        raise ValueError("Hub search limit must be between 1 and 30.")
    if not query or query.endswith("/"):
        return []
    headers = _auth()
    installed = catalog.available()
    key = (query, limit, frozenset(installed), sha256(headers.get("authorization", "").encode()).digest())
    with _LOCK:
        item = _CACHE.get(key)
        if item and time.monotonic() - item[0] < _TTL:
            _CACHE.move_to_end(key)
            return deepcopy(item[1])
    try:
        rows = asyncio.run(_cancellable(_search(query, limit, headers, installed), ctx))
    except httpx.HTTPError as exc:
        raise RpcError("Could not search the Hugging Face Hub.", "Check your connection or Hub sign-in.") from exc
    _check(ctx)
    with _LOCK:
        _CACHE[key] = (time.monotonic(), deepcopy(rows))
        _CACHE.move_to_end(key)
        while len(_CACHE) > 64:
            _CACHE.popitem(last=False)
    return rows


def _manifest(info):
    files = _files(info)
    for f in files:
        raw, size = f["name"], f["bytes"]
        name = PurePosixPath(raw)
        if (not name.parts or name.is_absolute() or ".." in name.parts or "\\" in raw or
                str(name) != raw or raw.split("/", 1)[0] in (".cache", ".git") or
                any(part.startswith("._") for part in name.parts)):
            raise ValueError("The repository contains a reserved or unsafe filename.")
        if not isinstance(size, int) or size < 0:
            raise ValueError("The Hub did not provide a size for every repository file.")
    if not files:
        raise ValueError("The repository has no files.")
    return {f["name"]: f["bytes"] for f in files}


def _existing(lease, root):
    for e in library._entries():
        p = Path(e["path"])
        if (e["id"] != lease.repo or e.get("revision") != lease.revision or e.get("status") != "kept" or
                (root is not None and not p.is_relative_to(paths.library_folder(library.KINDS[lease.kind], root)))):
            continue
        try:
            library._verify(p, lease.manifest)
        except (OSError, ValueError):
            continue
        return p
    return None


async def _transfer(client, lease, report):
    """Use the E1 staging transaction with HTTP body reads that can be cancelled mid-file."""
    completed, total = 0, sum(lease.manifest.values())
    report(completed, total)
    for name, size in lease.manifest.items():
        path = lease.stage / name
        path.parent.mkdir(parents=True, exist_ok=True)
        done = 0
        async with client.stream("GET", _url(lease.repo, name, lease.revision)) as r:
            r.raise_for_status()
            with path.open("xb") as out:
                async for chunk in r.aiter_bytes(chunk_size=256 << 10):
                    done += len(chunk)
                    if done > size:
                        raise ValueError(f"Hub file exceeds its manifest size: {name}")
                    out.write(chunk)
                    report(completed + done, total, name, done, size)
        library._verify(lease.stage, {name: size})
        completed += done
    return total


async def _download(repo, revision, root, ctx, report):
    async with _client(_auth()) as client:
        info = await _metadata(client, repo, revision)
        lease = library.Lease(repo, revision=revision)
        lease.revision = info["sha"]
        lease.manifest = _manifest(info)
        if "adapter_config.json" in lease.manifest:
            lease.kind = "adapter"
        lease.keep = "after_success"
        try:
            with library._index_locked():
                prior = _existing(lease, root)
                if not prior:
                    with storage.prefer_root(root):
                        lease._stage_download()
            if prior:
                total = sum(lease.manifest.values())
                return dict(repo=repo, revision=lease.revision, path=str(prior), root=next(
                    (str(r) for r in paths.library_roots()
                     if prior.is_relative_to(paths.library_folder(library.KINDS[lease.kind], r))), None),
                            completed=total, total=total, unit="bytes", reused=True)
            total = await _transfer(client, lease, report)
            paths.clean_appledouble(lease.stage)
            _check(ctx)
            with library._index_locked():
                prior = _existing(lease, lease.root)
                if prior:
                    output = prior
                else:
                    if library.target(repo, lease.kind, lease.root).exists():
                        # Prior E1 model-only and full snapshots can coexist without
                        # replacing the user's existing files or open mmap readers.
                        lease.requested_revision = revision or lease.revision
                        lease.gguf_file = "full-repository"
                    output = lease.commit()
                    for entry in library._entries():
                        if entry["path"] == str(output):
                            library._record(dict(entry, last_used=None, active_load=False))
                            break
            return dict(repo=repo, revision=lease.revision, path=str(output), root=str(lease.root),
                        completed=total, total=total, unit="bytes", reused=prior is not None)
        finally:
            with progress.without_load_updates():
                lease.fail()


def download(repo, revision=None, root=None, ctx=None):
    from huggingface_hub.utils import validate_repo_id

    validate_repo_id(repo)
    if len(repo.split("/")) != 2:
        raise ValueError("Choose a Hub repository in owner/name form.")
    root = Path(root).expanduser() if root else None
    if root is not None and (not root.is_absolute() or root.resolve() not in paths.library_roots()):
        raise ValueError("Choose a mounted library root from MANAGER.")
    root = root.resolve() if root else None
    if not ctx:
        from ..rpc import Ctx
        ctx = Ctx()
    events = Queue()
    last = 0.0
    latest = {}

    def report(completed, total, file=None, file_completed=0, file_total=None):
        nonlocal last
        _check(ctx)
        if completed != total and time.monotonic() - last < .2 and file is not None:
            return
        last = time.monotonic()
        payload = dict(stage="download", completed=completed, total=total, unit="bytes",
                       file=file, file_completed=file_completed, file_total=file_total)
        latest.update(completed=completed, total=total, unit="bytes")
        events.put(("data", payload))
        progress.activity("download", f"Downloading {repo}", model=repo, **{
            k: payload[k] for k in ("completed", "total", "unit")
        })

    def run():
        progress.activity("download", f"Preparing {repo}", model=repo)
        try:
            _check(ctx)
            result = asyncio.run(_cancellable(_download(repo, revision, root, ctx, report), ctx))
        except Exception as exc:
            cancelled = isinstance(exc, Cancelled) or ctx.cancelled.is_set()
            progress.activity("download", f"{'Cancelled' if cancelled else 'Could not download'} {repo}", model=repo,
                              done=True, level="done" if cancelled else "error", **latest)
            if isinstance(exc, httpx.HTTPError):
                exc = RpcError("The Hub could not deliver this repository.", "Check your connection or Hub access, then retry.")
            events.put(("error", exc))
        else:
            progress.activity("download", f"Downloaded {repo}" if not result["reused"] else f"Already downloaded {repo}",
                              model=repo, done=True, **{k: result[k] for k in ("completed", "total", "unit")})
            events.put(("end", result))

    thread = threading.Thread(target=run, daemon=True, name="bistro-picker-download")
    thread.start()
    try:
        while True:
            try:
                event, value = events.get(timeout=.1)
            except Empty:
                _check(ctx)
                continue
            if event == "error":
                raise value
            if event == "end":
                return value
            yield value
    finally:
        if thread.is_alive():
            ctx.cancelled.set()
            thread.join()
