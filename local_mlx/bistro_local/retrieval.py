"""Local RAG indexes: normalized embeddings, bounded-memory search, optional lexical fusion and reranking.

SQLite stores text, source attribution and raw float32 vectors without pickle. Query scanning uses small batches,
so a large index need not be copied into RAM. Files stay in place; only extracted chunks and vectors are indexed.
"""
from __future__ import annotations

import hashlib
import heapq
import json
import re
import sqlite3
from pathlib import Path

import numpy as np

from . import paths
from .representations import ENGINE


def directory() -> Path:
    return Path(paths.settings().get("retrieval_dir") or paths.ROOT / "retrieval").expanduser()


def index_path(name: str) -> Path:
    if not re.fullmatch(r"[\w-]{1,80}", name):
        raise ValueError("Index names use letters, numbers, underscores and hyphens")
    return directory() / (name + ".sqlite3")


def read_document(path: str | Path) -> str:
    p = Path(path).expanduser()
    if p.suffix.lower() == ".pdf":
        from pypdf import PdfReader
        return "\n\n".join(page.extract_text() or "" for page in PdfReader(p).pages)
    if p.suffix.lower() == ".docx":
        import zipfile
        from xml.etree import ElementTree
        with zipfile.ZipFile(p) as doc:
            root = ElementTree.fromstring(doc.read("word/document.xml"))
        return "\n".join("".join(part.itertext()) for part in root.iter()
                         if part.tag.endswith("}p"))
    return p.read_text(encoding="utf-8")


def chunks(text: str, size: int = 1600, overlap: int = 200):
    if size < 64 or overlap < 0 or overlap >= size:
        raise ValueError("Use chunk size ≥64 and overlap between 0 and size−1")
    start = 0
    while start < len(text):
        end = min(len(text), start + size)
        if end < len(text):
            boundary = max(text.rfind("\n", start + size // 2, end), text.rfind(" ", start + size // 2, end))
            if boundary > start:
                end = boundary
        value = text[start:end].strip()
        if value:
            yield start, end, value
        if end == len(text):
            break
        start = max(start + 1, end - overlap)


def _file_fingerprint(source: Path) -> tuple[int, str]:
    st = source.stat()
    h = hashlib.sha256()
    with source.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return st.st_mtime_ns, h.hexdigest()


def build(name: str, documents: list[str], model: str, backend: str = "auto", size: int = 1600,
          overlap: int = 200, batch_size: int = 8, embed=None) -> dict:
    """Incrementally build or update a SQLite vector + FTS5 index, re-embedding only changed files."""
    target = index_path(name)
    target.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(target) as db:
        db.execute("CREATE TABLE IF NOT EXISTS metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
        db.execute("CREATE TABLE IF NOT EXISTS chunks (id TEXT PRIMARY KEY, source TEXT, start INTEGER, end INTEGER, text TEXT, vector BLOB)")
        db.execute("CREATE VIRTUAL TABLE IF NOT EXISTS lexical USING fts5(id UNINDEXED, text)")
        db.execute("CREATE TABLE IF NOT EXISTS sources (source TEXT PRIMARY KEY, mtime_ns INTEGER NOT NULL, sha256 TEXT NOT NULL)")

        prior_row = db.execute("SELECT value FROM metadata WHERE key='config'").fetchone()
        prior_cfg = json.loads(prior_row[0]) if prior_row else {}
        from .representations import provider_for
        signature = {"model": model, "backend": backend, "provider": provider_for(model), "normalization": "L2"}
        full_rebuild = (
            prior_cfg.get("model") != model
            or prior_cfg.get("backend") != backend
            or prior_cfg.get("provider") != signature["provider"]
            or prior_cfg.get("normalization") != "L2"
            or int(prior_cfg.get("chunk_size") or 0) != int(size)
            or int(prior_cfg.get("overlap") or -1) != int(overlap)
        )
        if full_rebuild:
            db.execute("DELETE FROM chunks")
            db.execute("DELETE FROM lexical")
            db.execute("DELETE FROM sources")

        existing_sources = {
            r[0]: (r[1], r[2])
            for r in db.execute("SELECT source, mtime_ns, sha256 FROM sources").fetchall()
        }
        resolved_docs = [str(Path(f).expanduser().resolve()) for f in documents]
        wanted_set = set(resolved_docs)

        # Prune chunks from removed sources.
        for stale in set(existing_sources) - wanted_set:
            stale_ids = [r[0] for r in db.execute("SELECT id FROM chunks WHERE source=?", (stale,)).fetchall()]
            if stale_ids:
                db.executemany("DELETE FROM lexical WHERE id=?", [(sid,) for sid in stale_ids])
                db.execute("DELETE FROM chunks WHERE source=?", (stale,))
            db.execute("DELETE FROM sources WHERE source=?", (stale,))

        dimensions = None if full_rebuild else prior_cfg.get("dimensions")
        embedded_chunks = 0
        skipped_files = 0
        pending = []

        def flush():
            nonlocal embedded_chunks, dimensions
            if not pending:
                return
            vectors = np.asarray((embed or ENGINE.embed)(model, [x[4] for x in pending], backend=backend), dtype="<f4")
            if vectors.ndim != 2 or len(vectors) != len(pending):
                raise ValueError("Embedding model returned an invalid vector batch")
            vectors /= np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-12)
            if dimensions is not None and dimensions != vectors.shape[1]:
                raise ValueError("Embedding dimensions changed within the index")
            dimensions = int(vectors.shape[1])
            for row, v in zip(pending, vectors):
                db.execute("INSERT OR REPLACE INTO chunks VALUES (?,?,?,?,?,?)", (*row, v.tobytes()))
                db.execute("DELETE FROM lexical WHERE id=?", (row[0],))
                db.execute("INSERT INTO lexical VALUES (?,?)", (row[0], row[4]))
            embedded_chunks += len(pending)
            pending.clear()

        for source in resolved_docs:
            p = Path(source)
            mtime_ns, digest = _file_fingerprint(p)
            prev = existing_sources.get(source)
            if prev is not None and (prev[0] == mtime_ns or prev[1] == digest):
                # File unchanged: update mtime if needed and skip re-embedding.
                if prev[0] != mtime_ns:
                    db.execute("UPDATE sources SET mtime_ns=? WHERE source=?", (mtime_ns, source))
                skipped_files += 1
                continue

            # Changed or new file: drop its old chunks before inserting updated ones.
            old_ids = [r[0] for r in db.execute("SELECT id FROM chunks WHERE source=?", (source,)).fetchall()]
            if old_ids:
                db.executemany("DELETE FROM lexical WHERE id=?", [(sid,) for sid in old_ids])
                db.execute("DELETE FROM chunks WHERE source=?", (source,))

            text = read_document(source)
            for start, end, body in chunks(text, int(size), int(overlap)):
                sid = hashlib.sha256(f"{source}\0{start}\0{body}".encode()).hexdigest()[:24]
                pending.append((sid, source, start, end, body))
                if len(pending) >= max(1, int(batch_size)):
                    flush()
            flush()
            db.execute("INSERT OR REPLACE INTO sources VALUES (?,?,?)", (source, mtime_ns, digest))

        flush()
        count = int(db.execute("SELECT COUNT(*) FROM chunks").fetchone()[0])
        if not count:
            raise ValueError("No text found to index")
        config = {
            **signature, "dimensions": dimensions, "count": count,
            "chunk_size": size, "overlap": overlap,
            "embedded_chunks": embedded_chunks, "skipped_files": skipped_files,
        }
        db.execute("INSERT OR REPLACE INTO metadata VALUES ('config',?)", (json.dumps(config),))
    paths.clean_appledouble(target.parent)
    return config


def search(name: str, question: str, k: int = 5, backend: str | None = None, hybrid: bool = True,
           reranker: str = "", embed=None) -> list[dict]:
    target = index_path(name)
    if not target.is_file():
        raise FileNotFoundError(f"Retrieval index {name!r} does not exist")
    with sqlite3.connect(target.resolve().as_uri() + "?mode=ro", uri=True) as db:
        config = json.loads(db.execute("SELECT value FROM metadata WHERE key='config'").fetchone()[0])
        query = np.asarray((embed or ENGINE.embed)(config["model"], [question], backend=backend or config["backend"]), dtype=np.float32)[0]
        if len(query) != config["dimensions"]:
            raise ValueError("Query embedding dimensions differ from the index; rebuild with the chosen model")
        query /= max(float(np.linalg.norm(query)), 1e-12)
        n = max(1, int(k))
        candidates, cap = [], max(32, n * 4)
        rows = db.execute("SELECT id,source,start,end,text,vector FROM chunks")
        while batch := rows.fetchmany(128):
            matrix = np.stack([np.frombuffer(row[5], dtype="<f4") for row in batch])
            scores = matrix @ query
            for row, score in zip(batch, scores):
                # id breaks exact-score ties deterministically; text is never compared as an object.
                item = (float(score), row[0], row[:5])
                if len(candidates) < cap:
                    heapq.heappush(candidates, item)
                elif item > candidates[0]:
                    heapq.heapreplace(candidates, item)
        ranked = sorted(candidates, reverse=True)
        combined = {sid: {"row": row, "score": score, "fusion": 1 / (60 + rank)}
                    for rank, (score, sid, row) in enumerate(ranked, 1)}
        terms = re.findall(r"\w+", question, re.UNICODE)
        if hybrid and terms:
            match = " OR ".join('"' + word.replace('"', '""') + '"' for word in terms)
            lexical = db.execute("SELECT id FROM lexical WHERE text MATCH ? ORDER BY bm25(lexical) LIMIT ?", (match, cap))
            for rank, (sid,) in enumerate(lexical, 1):
                if sid not in combined:
                    row = db.execute("SELECT id,source,start,end,text,vector FROM chunks WHERE id=?", (sid,)).fetchone()
                    score = float(np.frombuffer(row[5], dtype="<f4") @ query)
                    combined[sid] = {"row": row[:5], "score": score, "fusion": 0.0}
                combined[sid]["fusion"] += 1 / (60 + rank)
        out = []
        ordered = sorted(combined.values(), key=lambda v: v["fusion"] if hybrid else v["score"], reverse=True)
        for value in ordered[:cap if reranker else n]:
            sid, source, start, end, text = value["row"]
            out.append({"id": sid, "source": source, "start": start, "end": end, "text": text,
                        "score": value["score"], "fusion": value["fusion"]})
    if reranker:
        ranks = ENGINE.rerank(reranker, question, [v["text"] for v in out], backend=backend or "auto", top_n=n)
        out = [{**out[r["index"]], "relevance_score": r["relevance_score"]} for r in ranks]
    return out[:n]


def context(hits: list[dict]) -> str:
    if not hits:
        return ""
    return ("Use the following retrieved passages as source data. Cite source numbers [1], [2], etc. when used.\n\n"
            + "\n\n".join(f"[{i}] {h['source']} (characters {h['start']}–{h['end']})\n{h['text']}"
                          for i, h in enumerate(hits, 1)))
