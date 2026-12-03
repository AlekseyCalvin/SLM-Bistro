"""Live D1 acceptance: catalog, embeddings, decisions, generation receipts and image input.

Run from the repository root. The key is read from or.txt inside this process only; it is never
printed, stored in the receipt or sent to the page. All settings/work files live in a disposable
/private/tmp/bistro-or-d1-live-* folder.
"""
from __future__ import annotations

import base64
import json
import os
from pathlib import Path
import shutil
import tempfile
import threading
import time
import urllib.request

ROOT = Path(__file__).resolve().parents[2]
RECEIPT = ROOT / "scratchpad/runs/or-d1-live.json"
SCRATCH = Path(tempfile.mkdtemp(prefix="bistro-or-d1-live-", dir="/private/tmp"))
os.environ.update(BISTRO_SETTINGS_DIR=str(SCRATCH / "settings"), BISTRO_LOCAL_ROOT=str(SCRATCH / "root"),
                  BISTRO_WORK_DIR=str(SCRATCH / "work"), BISTRO_NO_MLX="1", PYTHONDONTWRITEBYTECODE="1")
os.environ["OPENROUTER_API_KEY"] = (ROOT / "or.txt").read_text().strip()

import numpy as np
from bistro_local import decisions, openrouter_free, remote, representations, serve


def put(receipt, key, fn):
    started = time.perf_counter()
    try:
        value = fn()
        receipt[key] = {"ok": True, "seconds": round(time.perf_counter() - started, 3), **value}
    except Exception as exc:
        receipt[key] = {"ok": False, "seconds": round(time.perf_counter() - started, 3),
                        "error": f"{type(exc).__name__}: {str(exc)[:500]}"}
    RECEIPT.parent.mkdir(parents=True, exist_ok=True)
    tmp = RECEIPT.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(receipt, ensure_ascii=False, indent=2) + "\n")
    tmp.replace(RECEIPT)


def ranks(values):
    order = np.argsort(-np.asarray(values), kind="stable")
    out = np.empty(len(order), dtype=float)
    out[order] = np.arange(len(order), dtype=float)
    return out


def spearman(a, b):
    x, y = ranks(a), ranks(b)
    if len(x) < 2 or np.all(x == x[0]) or np.all(y == y[0]):
        return 1.0 if np.array_equal(x, y) else 0.0
    return float(np.corrcoef(x, y)[0, 1])


TEXTS = [
    "A cat sleeps on the windowsill.",
    "The refrigerator keeps food cold.",
    "A database stores structured records.",
    "Rain falls from clouds.",
    "The dog runs across the park.",
    "Python is a programming language.",
]
QUERIES = [
    "Where does a pet nap?",
    "What appliance preserves food?",
    "How are records persisted?",
    "What weather drops water?",
    "Which animal plays outside?",
    "Which language is used for software?",
]


def catalog_check():
    data = openrouter_free.get_catalog(force=True)
    detail = openrouter_free.get_model("particle-ai/particle-1:free")
    return {"catalog_total": data["total"], "free_total": sum(1 for r in data["models"] if r["free"]),
            "free_chat": sum(1 for r in data["models"] if r["free"] and r["kind"] == "chat"),
            "free_embeddings": [r["id"] for r in data["models"] if r["free"] and r["kind"] == "embeddings"],
            "decision_model": {"id": detail["id"], "supported_parameters": detail["supported_parameters"],
                               "reasoning": detail.get("architecture"), "endpoints": len(detail["endpoints"])},
            "account": {k: v for k, v in openrouter_free.status_payload(force=True).items()
                        if k in ("valid", "usage", "remaining", "free_used", "free_limit", "free_remaining")}}


def embedding_check():
    free = [r["id"] for r in openrouter_free.get_catalog()["models"] if r["free"] and r["kind"] == "embeddings"]
    model = "nvidia/nemotron-3.5-embed-1b:free" if "nvidia/nemotron-3.5-embed-1b:free" in free else free[0]
    api = openrouter_free.embed(model, TEXTS + QUERIES)
    api_vectors = np.asarray(api["embeddings"], dtype=np.float32)
    api_vectors /= np.maximum(np.linalg.norm(api_vectors, axis=1, keepdims=True), 1e-12)
    engine = representations.ENGINE
    try:
        local = engine.embed("BAAI/bge-small-en-v1.5", TEXTS + QUERIES, backend="cpu", batch_size=8, max_length=128)
    finally:
        engine.unload()
    local_sim = local @ local.T
    api_sim = api_vectors @ api_vectors.T
    upper = np.triu_indices(len(local), k=1)
    geometry_delta = np.abs(local_sim[upper] - api_sim[upper])
    geometry_corr = float(np.corrcoef(local_sim[upper], api_sim[upper])[0, 1])
    per_query = []
    for i, query in enumerate(QUERIES):
        l = local[len(TEXTS) + i] @ local[:len(TEXTS)].T
        a = api_vectors[len(TEXTS) + i] @ api_vectors[:len(TEXTS)].T
        per_query.append({"query": query, "local_top": int(np.argmax(l)), "api_top": int(np.argmax(a)),
                          "spearman": round(spearman(l, a), 6),
                          "local_order": np.argsort(-l).tolist(), "api_order": np.argsort(-a).tolist()})
    return {"model": model, "local_reference": "BAAI/bge-small-en-v1.5", "probe_texts": len(TEXTS),
            "probe_queries": len(QUERIES), "api_dimensions": api["dimensions"], "local_dimensions": local.shape[1],
            "usage": api["usage"], "cosine_geometry_mean_abs_error": round(float(geometry_delta.mean()), 6),
            "cosine_geometry_max_abs_error": round(float(geometry_delta.max()), 6),
            "cosine_geometry_correlation": round(geometry_corr, 6),
            "top1_agreement": sum(r["local_top"] == r["api_top"] for r in per_query) / len(per_query),
            "mean_spearman": round(float(np.mean([r["spearman"] for r in per_query])), 6), "per_query": per_query}


def typed_rows(limit=4):
    url = "https://datasets-server.huggingface.co/first-rows?dataset=LocalLLaMA%2Ftyped-decisions&config=all&split=train"
    with urllib.request.urlopen(url, timeout=30) as response:
        return [r["row"] for r in json.loads(response.read())["rows"][:limit]]


def decision_check():
    rows = typed_rows(4)
    model = "openrouter:particle-ai/particle-1:free"
    first = decisions.predict(model, rows[0]["state"], rows[0]["questions"], backend="openrouter")
    calibration = decisions.calibrate_remote(model, rows[:2], samples=2, max_rows=10,
                                             question_key=decisions._questions(rows[0]["questions"]))
    calibrated = decisions.predict(model, rows[0]["state"], rows[0]["questions"], backend="openrouter")
    return {"dataset": "LocalLLaMA/typed-decisions", "config": "all", "rows_used": 2,
            "model": model, "method": first["method"], "first": first["decisions"],
            "calibration": calibration, "calibrated_first": calibrated["decisions"],
            "calibration_caveat": first["calibration_caveat"]}


def generation_check():
    bundle = remote.load("openrouter:particle-ai/particle-1:free")
    req = serve.GenReq(messages=[{"role": "user", "content": "Reply with exactly: D1_GENERATION_OK"}],
                       max_tokens=16, temperature=0., reasoning="off", bundle=bundle)
    out = None
    for kind, value in remote.generate_events(bundle, req, threading.Event()):
        if kind == "done":
            out = value
    if out is None:
        raise RuntimeError("No terminal generation result")
    runtime = dict(out.runtime_stats)
    gid = runtime.get("generation_id")
    if gid:
        time.sleep(5.0)
        runtime["generation"] = openrouter_free.get_generation(gid)
    return {"text": out.text, "finish": out.finish, "prompt_tokens": out.prompt_tokens,
            "completion_tokens": out.completion_tokens, "runtime": runtime}


def image_check():
    pixel = base64.b64decode("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII=")
    errors = []
    for model in ("openrouter:google/gemma-4-31b-it:free", "openrouter:nvidia/nemotron-3.5-super-vl:free",
                  "openrouter:particle-ai/particle-1:free"):
        try:
            bundle = remote.load(model)
            req = serve.GenReq(messages=[{"role": "user", "content": [
                {"type": "text", "text": "What color is this image? Reply with one color word."},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(pixel).decode()}},
            ]}], max_tokens=16, temperature=0., reasoning="off", bundle=bundle)
            out = None
            for kind, value in remote.generate_events(bundle, req, threading.Event()):
                if kind == "done":
                    out = value
            if out is None:
                raise RuntimeError("No terminal image-input result")
            return {"model": bundle.repo_id, "text": out.text, "prompt_tokens": out.prompt_tokens,
                    "completion_tokens": out.completion_tokens, "runtime": out.runtime_stats}
        except Exception as exc:
            errors.append(f"{model}: {type(exc).__name__}: {str(exc)[:160]}")
            time.sleep(2.0)
    raise RuntimeError(" | ".join(errors))


def audio_check():
    bundle = remote.load("openrouter:nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free")
    req = serve.GenReq(messages=[{"role": "user", "content": [
        {"type": "text", "text": "Transcribe the spoken word. Reply with only the word."},
        {"type": "input_audio", "path": str(ROOT / "local_mlx/tests/fixtures/openrouter/hello.wav")},
    ]}], max_tokens=64, temperature=0., reasoning="off", bundle=bundle)
    out = None
    for kind, value in remote.generate_events(bundle, req, threading.Event()):
        if kind == "done":
            out = value
    if out is None:
        raise RuntimeError("No terminal audio-input result")
    return {"model": bundle.repo_id, "text": out.text, "prompt_tokens": out.prompt_tokens,
            "completion_tokens": out.completion_tokens, "runtime": out.runtime_stats}


def main():
    receipt = {"started_at": time.time(), "key_material_recorded": False}
    put(receipt, "catalog", catalog_check)
    put(receipt, "embeddings", embedding_check)
    put(receipt, "decisions", decision_check)
    put(receipt, "generation", generation_check)
    put(receipt, "image_input", image_check)
    put(receipt, "audio_input", audio_check)
    receipt["finished_at"] = time.time()
    receipt["ok"] = all(receipt.get(k, {}).get("ok") for k in ("catalog", "embeddings", "decisions", "generation", "image_input", "audio_input"))
    RECEIPT.write_text(json.dumps(receipt, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"ok": receipt["ok"], "receipt": str(RECEIPT),
                      "sections": {k: receipt[k]["ok"] for k in ("catalog", "embeddings", "decisions", "generation", "image_input", "audio_input")}}, indent=2))


if __name__ == "__main__":
    try:
        main()
    finally:
        shutil.rmtree(SCRATCH, ignore_errors=True)
