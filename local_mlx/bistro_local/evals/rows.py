"""Rows for a task: a seeded subsample of a Hub split read through the dataset viewer API (no download), `datasets`
streaming when the viewer cannot serve it, or a local JSONL / JSON / CSV / TSV file. The same seed picks the same rows on
every backend. Stdlib only (`datasets` is imported only for the fallback).
"""
from __future__ import annotations

import csv
import json
import random
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

VIEWER = "https://datasets-server.huggingface.co"
PAGE = 100          # the viewer returns at most this many rows per request
MAX_PAGES = 30      # more distinct pages than this and the sample is drawn from a seeded subset of pages
STREAM_HEAD = 5000  # fallback: sample from the first rows of a streamed split


def _get(url: str, token: str | None = None, tries: int = 6) -> dict:
    h = {"User-Agent": "slm-bistro", **({"Authorization": f"Bearer {token}"} if token else {})}
    for i in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=h), timeout=30) as r:
                return json.loads(r.read())
        except urllib.error.HTTPError as e:
            if e.code not in (429, 500, 502, 503, 504) or i == tries - 1:
                raise
        except (urllib.error.URLError, TimeoutError):
            if i == tries - 1:
                raise
        time.sleep(2.5 * (i + 1))
    raise RuntimeError("unreachable")


def _local(path: str, base: Path | None = None) -> list[dict]:
    p = Path(path).expanduser()
    if not p.is_absolute() and base is not None:
        p = base / p
    if not p.exists():
        raise ValueError(f"No file at {p}.")
    suf = p.suffix.lower()
    text = p.read_text(encoding="utf-8")
    if suf in (".jsonl", ".ndjson"):
        return [json.loads(ln) for ln in text.splitlines() if ln.strip()]
    if suf == ".json":
        d = json.loads(text)
        return d if isinstance(d, list) else d.get("rows") or d.get("data") or [d]
    if suf in (".csv", ".tsv"):
        return list(csv.DictReader(text.splitlines(), delimiter="\t" if suf == ".tsv" else ","))
    raise ValueError(f"{p.name}: use a .jsonl, .json, .csv or .tsv file.")


def _viewer_total(repo: str, config: str, split: str, token) -> int:
    sz = _get(f"{VIEWER}/size?dataset={urllib.parse.quote(repo)}", token)
    for s in sz.get("size", {}).get("splits", []):
        if s.get("config") == config and s.get("split") == split:
            return int(s["num_rows"])
    raise ValueError(f"The dataset viewer has no split `{split}` in config `{config}` of {repo}.")


def _viewer_pages(repo, config, split, pages: list[int], token) -> dict[int, list[dict]]:
    q = urllib.parse.quote

    def one(pg):
        j = _get(f"{VIEWER}/rows?dataset={q(repo)}&config={q(config)}&split={q(split)}&offset={pg * PAGE}&length={PAGE}", token)
        return pg, [r["row"] for r in j.get("rows", [])]
    with ThreadPoolExecutor(max_workers=3) as ex:
        return dict(ex.map(one, pages))


def _pick(total: int, limit: int | None, seed: int) -> list[int]:
    if not limit or limit >= total:
        return list(range(total))
    rng = random.Random(seed)
    idx = sorted(rng.sample(range(total), limit))
    pages = sorted({i // PAGE for i in idx})
    if len(pages) > MAX_PAGES:   # keep the request count bounded: draw from a seeded subset of pages
        keep = set(random.Random(seed + 1).sample(pages, MAX_PAGES))
        pool = [i for i in range(total) if i // PAGE in keep]
        idx = sorted(rng.sample(pool, min(limit, len(pool))))
    return idx


def sample(path: str, config: str, split: str, limit: int | None, seed: int, token=None, local: str = "",
           base: Path | None = None) -> dict:
    """{"rows": [...], "total": rows in the split, "source": where they came from}. Each row gets `__idx`."""
    if local:
        rows = _local(local, base)
        idx = _pick(len(rows), limit, seed)
        return {"rows": [{**rows[i], "__idx": i} for i in idx], "total": len(rows), "source": f"file {Path(local).name}"}
    cfg = config or "default"
    try:
        total = _viewer_total(path, cfg, split, token)
        idx = _pick(total, limit, seed)
        got = _viewer_pages(path, cfg, split, sorted({i // PAGE for i in idx}), token)
        rows = [{**got[i // PAGE][i % PAGE], "__idx": i} for i in idx if i % PAGE < len(got[i // PAGE])]
        return {"rows": rows, "total": total, "source": "dataset viewer"}
    except Exception as viewer_error:
        try:
            from datasets import load_dataset
            ds = load_dataset(path, config or None, split=split, streaming=True, token=token)
            head = []
            for i, r in enumerate(ds):
                head.append({**r, "__idx": i})
                if i + 1 >= STREAM_HEAD:
                    break
            if len(head) < STREAM_HEAD:   # the whole split was read: the same rows the viewer path would pick
                rows = [head[i] for i in _pick(len(head), limit, seed)]
            else:
                rows = sorted(random.Random(seed).sample(head, min(limit or len(head), len(head))), key=lambda r: r["__idx"])
            return {"rows": rows, "total": len(head), "source": f"datasets streaming (first {len(head)} rows); viewer: {viewer_error}"}
        except Exception as e:
            raise ValueError(f"Could not read {path} ({config or 'default'}/{split}): {viewer_error}; streaming: {e}") from None


def load(t: dict, limit: int | None, seed: int, nfs: int, token=None) -> dict:
    """Test rows and a few-shot pool for a resolved task: {"docs", "pool", "total", "split", "source"}."""
    b = t.get("bistro") or {}
    base = Path(t.get("_file") or ".").parent
    lim = limit or b.get("limit") or None
    local = b.get("local_file") or ""
    split = t.get("test_split") or t.get("validation_split") or t.get("training_split") or ""
    got = sample(t.get("dataset_path", ""), t.get("dataset_name") or "", split, lim, seed, token, local, base)
    pool = []
    if nfs:
        fs = t.get("fewshot_split")
        if fs and not local:
            pool = sample(t["dataset_path"], t.get("dataset_name") or "", fs, 64, seed + 7, token)["rows"]
        elif not local and t.get("training_split") and t["training_split"] != split:
            pool = sample(t["dataset_path"], t.get("dataset_name") or "", t["training_split"], 64, seed + 7, token)["rows"]
        else:
            pool = got["rows"]
    return {"docs": got["rows"], "pool": pool, "total": got["total"], "split": split or "file", "source": got["source"]}
