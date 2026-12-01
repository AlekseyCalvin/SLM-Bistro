"""D9 receipt: speculative decoding on by default, lossless, on every local runtime.

Three arms, each under the shared GPU lock:

  * MLX — the cached Spark 1.7B 4/6-bit quantization, plain `generate_step` against
    `mlx_engine.spec_generate` (the automatic lookup route), greedy identity and tok/s;
    then the app's own load and chat on `speculative.mode=auto`, against the same chat
    with speculation off.
  * torch MPS — SmolLM2-360M-Instruct, plain `model.generate` against prompt lookup and
    the self-speculation (`skip_view`) route, greedy identity and tok/s, then the app's
    torch load receipt (`ACCEL` wired from the resolved rung).
  * llama.cpp — `llama-server` on a small Qwen2.5-0.5B GGUF, plain against
    `--spec-type ngram-simple`: identical greedy tokens, server timings and acceptance.

Run (one arm at a time while other agents may hold the lock):

    PYTHONPATH=local_mlx:. local_mlx/.venv/bin/python -B local_mlx/tests/gpu/d9_spec.py --arm mlx
    ... --arm torch
    ... --arm llama --gguf /private/tmp/bistro-d9/hub/.../qwen2.5-0.5b-instruct-q4_k_m.gguf

The receipt merges into scratchpad/runs/d9-spec.json after each arm.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import signal
import socket
import statistics
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

try:
    from p1_matrix import REPO, lock
except ImportError:
    from local_mlx.tests.gpu.p1_matrix import REPO, lock

SPARK = "/Volumes/soonRICO/bistro_local/quantized/Spark-X2.6_ThreeJS_v2_1.7B_r32_2epochs-fcc9bd9e8114"
SPARK_REPO = "AlekseyCalvin/Spark-X2.6_ThreeJS_v2_1.7B_r32_2epochs"
SMOL = "/Volumes/soonRICO/bistro_local/models/HuggingFaceTB/SmolLM2-360M-Instruct"
RECEIPT = Path("/Users/SOON/Free_SLM_Bistro/scratchpad/runs/d9-spec.json")
PROMPT = (
    "Continue the ledger in the same wording and rhythm, without commentary.\n\n"
    + ("The lantern keeper counted the boats twice, then counted them again: one, two, three, four, five. " * 12)
    + "\nThe lantern keeper counted the boats twice, then counted them again:"
)


def _save(arm: str, row: dict) -> None:
    data = {}
    try:
        data = json.loads(RECEIPT.read_text())
    except (OSError, ValueError):
        pass
    data.setdefault("arms", {})[arm] = row
    data["updated"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    RECEIPT.parent.mkdir(parents=True, exist_ok=True)
    RECEIPT.write_text(json.dumps(data, indent=1))


# ── MLX ─────────────────────────────────────────────────────────────────────────────────────────────────────────

def _mlx_prefill(model, ids):
    import mlx.core as mx

    cache = model.make_cache()
    rest = list(ids[:-1])
    while len(rest) > 1:
        n = min(2048, len(rest) - 1)
        model(mx.array(rest[:n])[None], cache=cache)
        mx.eval([c.state for c in cache])
        rest = rest[n:]
    return cache


def _mlx_plain(model, ids, max_new):
    import mlx.core as mx
    from mlx_lm.generate import generate_step
    from mlx_lm.sample_utils import make_sampler

    cache = _mlx_prefill(model, ids)
    sampler = make_sampler(temp=0.0)
    out, first = [], None
    t0 = time.perf_counter()
    for tok, _lp in generate_step(mx.array(ids[-1:]), model, max_tokens=max_new, sampler=sampler, prompt_cache=cache):
        first = first or time.perf_counter()
        out.append(int(tok))
        if len(out) >= max_new:
            break
    end = time.perf_counter()
    return out, ((len(out) - 1) / max(1e-9, end - first)) if len(out) > 1 else 0.0


def _mlx_spec(model, ids, max_new, k):
    import mlx.core as mx

    from bistro_local.engine.speculation import LookupGate
    from bistro_local.mlx_engine import _lookup, spec_generate

    cache = _mlx_prefill(model, ids)
    stats: dict = {}
    gate = LookupGate(ids, _lookup)
    out, first = [], None
    t0 = time.perf_counter()
    for tok, _flag in spec_generate(model, cache, list(ids), k, None, [], max_new, lambda: False, gate,
                                    stats_out=stats):
        first = first or time.perf_counter()
        out.append(int(tok))
        if len(out) >= max_new:
            break
    end = time.perf_counter()
    tps = ((len(out) - 1) / max(1e-9, end - first)) if len(out) > 1 else 0.0
    return out, tps, stats


def arm_mlx(args) -> dict:
    sys.path[:0] = [str(REPO / "local_mlx"), str(REPO)]
    import mlx.core as mx
    from mlx_lm import load

    row = {"model": args.model, "max_new": args.max_new, "draft_k": args.k, "rounds": []}
    lease = lock()
    try:
        t0 = time.perf_counter()
        model, tok = load(args.model)
        row["load_s"] = round(time.perf_counter() - t0, 2)
        model.set_dtype(mx.float16)
        mx.eval(model.parameters())
        ids = tok.encode(PROMPT)
        row["prompt_tokens"] = len(ids)
        plain_tps, spec_tps, plain_ref, stat_rows = [], [], None, []
        for rep in range(args.reps):
            order = ("plain", "spec") if rep % 2 == 0 else ("spec", "plain")
            for arm in order:
                if arm == "plain":
                    toks, tps = _mlx_plain(model, ids, args.max_new)
                    plain_ref = toks if plain_ref is None else plain_ref
                    assert toks == plain_ref, "plain decode is not deterministic"
                    plain_tps.append(tps)
                else:
                    toks, tps, st = _mlx_spec(model, ids, args.max_new, args.k)
                    assert plain_ref is not None and toks == plain_ref, "automatic lookup changed greedy tokens"
                    spec_tps.append(tps)
                    stat_rows.append(st)
                    row.setdefault("tokens", toks)
            row["rounds"].append({"plain": round(plain_tps[-1], 3), "lookup": round(spec_tps[-1], 3)})
        row.update(tokens_identical=True,
                   plain_tps=round(statistics.median(plain_tps), 3),
                   lookup_tps=round(statistics.median(spec_tps), 3),
                   ratio=round(statistics.median(spec_tps) / statistics.median(plain_tps), 3),
                   draft_stats=stat_rows,
                   acceptance=round(sum(s.get("accepted", 0) for s in stat_rows)
                                    / max(1, sum(s.get("drafted", 0) for s in stat_rows)), 4))
        # leave a vetted verdict for the app: this machine's plain rate and this method's measurement
        from bistro_local.engine import spec_auto
        draft = sum(s.get("drafted", 0) for s in stat_rows)
        acc = sum(s.get("accepted", 0) for s in stat_rows)
        for name in (args.model, SPARK_REPO):
            spec_auto.observe_plain("mlx", name, "", tok_s=row["plain_tps"], tokens=args.max_new * args.reps)
            spec = {"auto": True, "mode": "prompt lookup", "rung": "lookup", "candidates": ["lookup"]}
            spec_auto.observe("mlx", name, "", spec, tok_s=row["lookup_tps"], tokens=args.max_new * args.reps,
                              drafted=draft, accepted=acc, plain_tok_s=row["plain_tps"])
        del model
        mx.clear_cache()
    finally:
        lease.rmdir()
    return row


def _chat_kwargs(repo: str, max_new: int, history: list) -> dict:
    return dict(user_message=(
        "Continue the ledger in the same wording and rhythm, without commentary.\n"
        + "The lantern keeper counted the boats twice, then counted them again: one, two, three, four, five. " * 6),
        raw_history=history, show_reasoning=False, model_choice="", custom_repo=repo, dtype_choice="keep",
        quant_choice="none", load_mode="in RAM", attn_impl="auto", rope_mode="none", rope_factor=1.0,
        trust_remote_code=True, gguf_file="", hf_token="", system_prompt="", max_history_turns=2,
        template_mode="auto", custom_template="", reasoning_mode="auto", add_gen_prompt=True,
        continue_final=False, max_new_tokens=max_new, min_new_tokens=0, max_input_tokens=4096, do_sample=False,
        temperature=0.0, top_p=1.0, top_k=0, min_p=0.0, typical_p=1.0, repetition_penalty=1.0,
        no_repeat_ngram_size=0, length_penalty=1.0, num_beams=1, penalty_alpha=0.0, dola_layers="none",
        guidance_scale=1.0, negative_prompt="", cache_impl="auto", use_cache=True,
        prompt_lookup_num_tokens=0, seed=17, stop_strings_str="", skip_special_tokens=True)


def _app_chat(prompt: str, max_new: int, seed: int = 17) -> dict:
    """The page's own generation path (harness -> engine.generate -> serve), greedy."""
    from bistro_local.engine.generate import stream as gen_stream
    from bistro_local.engine.settings import GenSettings

    text, stats = "", {}
    settings = GenSettings(temperature=0.0, top_p=1.0, top_k=0, min_p=0.0, max_new_tokens=max_new,
                           seed=seed, repetition_penalty=1.0)
    for kind, value in gen_stream([{"role": "user", "content": prompt}], settings):
        if kind == "text":
            text += str(value)
        elif kind == "stats":
            stats = dict(value)
    return {"content": text, "completion_tokens": stats.get("completion_tokens"), "tps": stats.get("tps"),
            "finish": stats.get("finish"), "stats": stats,
            "runtime_stats": dict(stats.get("runtime") or {})}


def _mlx_app_chat(repo: str, mode: str, max_new: int) -> dict:
    prompt = ("Continue the ledger in the same wording and rhythm, without commentary.\n"
              + "The lantern keeper counted the boats twice, then counted them again: one, two, three, four, five. " * 6)
    row = _app_chat(prompt, max_new)
    runtime = row.pop("runtime_stats")
    row.update({"from_draft": runtime.get("from_draft"), "pld": runtime.get("pld"),
                "draft_src": runtime.get("draft_src"), "spec": runtime.get("spec"),
                "spec_rung": runtime.get("spec_rung"), "spec_auto": runtime.get("spec_auto")})
    return row


def arm_mlx_app(args) -> dict:
    sys.path[:0] = [str(REPO / "local_mlx"), str(REPO)]
    from bistro_local.engine.rpc import LoadSpec, _load_model
    from bistro_local.dual import DUAL

    row = {}
    auto = _load_model(LoadSpec(repo=args.model, backend="mlx", precision="keep",
                                speculative={"mode": "auto", "tokens": args.k}))
    row["auto_receipt"] = {key: auto.get("execution", {}).get("speculative", {}).get(key)
                           for key in ("mode", "rung", "auto", "reason", "repo", "pending", "candidates")}
    row["auto_chat"] = _mlx_app_chat(args.model, "auto", args.max_new)
    DUAL.unload_all()
    off = _load_model(LoadSpec(repo=args.model, backend="mlx", precision="keep", speculative={"mode": "off"}))
    row["off_receipt"] = {key: off.get("execution", {}).get("speculative", {}).get(key) for key in ("mode", "rung")}
    row["off_chat"] = _mlx_app_chat(args.model, "off", args.max_new)
    row["app_tokens_identical"] = (row["auto_chat"]["content"] == row["off_chat"]["content"]
                                   and row["auto_chat"]["completion_tokens"] == row["off_chat"]["completion_tokens"])
    row["auto_engaged"] = bool(row["auto_chat"].get("draft_src") == "lookup"
                              and int(row["auto_chat"].get("pld") or 0) > 0)
    row["speedup"] = (round(float(row["auto_chat"]["tps"]) / float(row["off_chat"]["tps"]), 3)
                      if row["auto_chat"].get("tps") and row["off_chat"].get("tps") else None)
    DUAL.unload_all()
    return row


# ── torch MPS ─────────────────────────────────────────────────────────────────────────────────────────────────

def _torch_generate(model, tok, prompt, max_new, **extra):
    import torch

    ids = tok(prompt, return_tensors="pt").to(model.device)
    kw = dict(max_new_tokens=max_new, do_sample=False, use_cache=True, pad_token_id=tok.eos_token_id or 0, **extra)
    t0 = time.perf_counter()
    with torch.inference_mode():
        out = model.generate(**ids, **kw)
    elapsed = time.perf_counter() - t0
    new = out[0, ids["input_ids"].shape[1]:].tolist()
    return new, (len(new) / max(1e-9, elapsed))


def arm_torch(args) -> dict:
    sys.path[:0] = [str(REPO / "local_mlx"), str(REPO)]
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from bistro import speculative

    row = {"model": args.torch_model, "max_new": args.max_new}
    lease = lock()
    try:
        tok = AutoTokenizer.from_pretrained(args.torch_model)
        model = AutoModelForCausalLM.from_pretrained(args.torch_model, dtype=torch.float16).to("mps").eval()
        # self-speculation: the first (1-fraction) blocks propose, the full model verifies
        probe = torch.tensor([tok.encode(PROMPT)[-48:]], device="mps")
        skip = speculative.pick_skip(model, probe, 0.4, "self · early exit")
        view = speculative.skip_view(model, set(skip), speculative.block_kinds(model, probe))
        view.generation_config.num_assistant_tokens = args.k
        view.generation_config.num_assistant_tokens_schedule = "constant"
        arms = {"plain": {}, "lookup": {"prompt_lookup_num_tokens": args.k, "max_matching_ngram_size": 3},
                "self": {"assistant_model": view}}
        rows, ref = {}, None
        for name, extra in arms.items():
            toks, tps = _torch_generate(model, tok, PROMPT, args.max_new, **extra)
            ref = toks if ref is None else ref
            rows[name] = {"tps": round(tps, 3), "identical": toks == ref, "tokens": toks[:8]}
        row["arms"] = rows
        row["skip_blocks"] = len(skip)
        row["plain_tps"] = rows["plain"]["tps"]
        for name in ("lookup", "self"):
            row[name + "_ratio"] = round(rows[name]["tps"] / max(1e-9, rows["plain"]["tps"]), 3)
        from bistro_local.engine import spec_auto
        for name in (args.torch_model,):
            spec_auto.observe_plain("torch", name, "", tok_s=row["plain_tps"], tokens=args.max_new)
        del view, model
        torch.mps.empty_cache()
    finally:
        lease.rmdir()
    return row


def arm_torch_app(args) -> dict:
    sys.path[:0] = [str(REPO / "local_mlx"), str(REPO)]
    from bistro_local.engine.rpc import LoadSpec, _load_model
    from bistro_local.dual import DUAL
    from bistro_local.mlx_chat import stream_response

    row = {}
    auto = _load_model(LoadSpec(repo=args.torch_model, backend="torch-mps", precision="keep",
                                speculative={"mode": "auto", "tokens": args.k}))
    spec = auto.get("execution", {}).get("speculative", {})
    row["auto_receipt"] = {key: spec.get(key) for key in ("mode", "rung", "auto", "reason", "candidates")}
    from bistro.accel import ACCEL
    row["accel_spec_mode"] = ACCEL.spec_mode
    prompt = ("Continue the ledger in the same wording and rhythm, without commentary.\n"
              + "The lantern keeper counted the boats twice, then counted them again: one, two, three, four, five. " * 6)
    reply = _app_chat(prompt, args.max_new)
    runtime = reply.pop("runtime_stats")
    row["auto_reply"] = reply["content"][:200]
    row["auto_reply_chars"] = len(reply["content"])
    row["auto_tps"] = reply.get("tps")
    row["auto_tokens"] = reply.get("completion_tokens")
    row["runtime_stats"] = {k: runtime.get(k) for k in ("from_draft", "reused", "prefill_tok") if k in runtime}
    DUAL.unload_all()
    off = _load_model(LoadSpec(repo=args.torch_model, backend="torch-mps", precision="keep",
                               speculative={"mode": "off"}))
    row["off_receipt"] = {key: (off.get("execution", {}).get("speculative", {}) or {}).get(key)
                          for key in ("mode", "rung", "auto")}
    reply_off = _app_chat(prompt, args.max_new)
    reply_off.pop("runtime_stats", None)
    row["off_tps"] = reply_off.get("tps")
    row["off_tokens"] = reply_off.get("completion_tokens")
    row["app_tokens_identical"] = (reply["content"] == reply_off["content"]
                                   and reply.get("completion_tokens") == reply_off.get("completion_tokens"))
    row["speedup"] = (round(float(reply["tps"]) / float(reply_off["tps"]), 3)
                      if reply.get("tps") and reply_off.get("tps") else None)
    DUAL.unload_all()
    return row


# ── llama.cpp ────────────────────────────────────────────────────────────────────────────────────────────────

def _free_port(start=7863):
    for port in range(start, start + 30):
        with socket.socket() as s:
            s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                s.bind(("127.0.0.1", port))
                return port
            except OSError:
                continue
    raise OSError("no free port")


def _wait_server(base, timeout=180):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        try:
            with urllib.request.urlopen(base + "/health", timeout=2) as r:
                if json.load(r).get("status") == "ok":
                    return True
        except Exception:
            pass
        time.sleep(0.5)
    return False


def _post(base, path, body):
    req = urllib.request.Request(base + path, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        return json.load(r)


def arm_llama(args) -> dict:
    from bistro_local import llama_local as LL

    row = {"gguf": args.gguf, "max_new": args.max_new}
    lease = lock()
    server = LL.choose()
    if not server:
        lease.rmdir()
        raise RuntimeError("no llama-server")
    row["build"] = server["build"]
    row["flags"] = {k: server["flags"].get(k) for k in ("ngram", "mtp", "draft_p_min")}
    base_args = [server["server"], "-m", args.gguf, "--host", "127.0.0.1", "-c", "2048", "-ngl", "999",
                 "-fa", "on", "-np", "1", "--no-webui", "-t", "8"]
    spec_args = ["--spec-type", "ngram-simple"]
    prompt = ("Repeat this ledger exactly.\n" + "one two three four five. " * 24 + "\none two three four")
    results = {}
    try:
        for name, extra in (("plain", []), ("ngram", spec_args)):
            port = _free_port()
            base = f"http://127.0.0.1:{port}"
            args_ = base_args + ["--port", str(port)] + extra
            proc = subprocess.Popen(args_, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
            try:
                if not _wait_server(base):
                    raise RuntimeError(f"llama-server did not start for {name}")
                _post(base, "/completion", {"prompt": "warmup", "n_predict": 4, "temperature": 0})
                body = {"prompt": prompt, "n_predict": args.max_new, "temperature": 0, "top_k": 1,
                        "return_tokens": True, "cache_prompt": True}
                out = _post(base, "/completion", body)
                timings = out.get("timings") or {}
                results[name] = {"tokens": out.get("tokens"), "content": out.get("content"),
                                 "tps": round(float(timings.get("predicted_per_second") or 0), 3),
                                 "predicted_n": timings.get("predicted_n"),
                                 "draft_n": timings.get("draft_n"), "draft_accepted": timings.get("draft_n_accepted")}
            finally:
                try:
                    os.killpg(proc.pid, signal.SIGTERM)
                    proc.wait(timeout=15)
                except Exception:
                    try:
                        os.killpg(proc.pid, signal.SIGKILL)
                    except Exception:
                        pass
        row["arms"] = results
        row["tokens_identical"] = results["plain"]["tokens"] == results["ngram"]["tokens"]
        row["ngram_ratio"] = round(results["ngram"]["tps"] / max(1e-9, results["plain"]["tps"]), 3)
        row["acceptance"] = round((results["ngram"]["draft_accepted"] or 0)
                                  / max(1, results["ngram"]["draft_n"] or 0), 4)
        from bistro_local.engine import spec_auto
        spec_auto.observe_plain("llama.cpp", args.gguf, "", tok_s=results["plain"]["tps"],
                                tokens=int(results["plain"]["predicted_n"] or 0))
        spec = {"auto": True, "mode": "prompt lookup", "rung": "lookup", "candidates": ["lookup", "off"]}
        spec_auto.observe("llama.cpp", args.gguf, "", spec, tok_s=results["ngram"]["tps"],
                          tokens=int(results["ngram"]["predicted_n"] or 0),
                          drafted=int(results["ngram"]["draft_n"] or 0),
                          accepted=int(results["ngram"]["draft_accepted"] or 0),
                          plain_tok_s=results["plain"]["tps"])
    finally:
        lease.rmdir()
    return row


def arm_llama_app(args) -> dict:
    sys.path[:0] = [str(REPO / "local_mlx"), str(REPO)]
    from bistro_local.engine.rpc import LoadSpec, _load_model
    from bistro_local.dual import DUAL
    from bistro_local import llama_local as LL

    if not Path(args.gguf).is_file():
        raise SystemExit("--gguf must be a local file for the app arm")
    prompt = ("Continue the ledger in the same wording and rhythm, without commentary.\n"
              + "The lantern keeper counted the boats twice, then counted them again: one, two, three, four, five. " * 6)
    row = {}
    auto = _load_model(LoadSpec(repo=args.gguf, backend="llama.cpp", speculative={"mode": "auto"}))
    spec = (auto.get("execution") or {}).get("speculative") or {}
    row["auto_receipt"] = {k: spec.get(k) for k in ("mode", "rung", "auto", "reason", "candidates")}
    row["server_specular"] = LL.LLAMA.specular
    reply = _app_chat(prompt, args.max_new)
    reply.pop("runtime_stats", None)
    row["auto_reply"] = reply["content"][:200]
    row["auto_tps"] = reply.get("tps")
    row["auto_tokens"] = reply.get("completion_tokens")
    DUAL.unload_all()
    off = _load_model(LoadSpec(repo=args.gguf, backend="llama.cpp", speculative={"mode": "off"}))
    row["off_receipt"] = {k: (off.get("execution", {}).get("speculative", {}) or {}).get(k)
                          for k in ("mode", "rung", "auto")}
    row["off_server_specular"] = LL.LLAMA.specular
    reply_off = _app_chat(prompt, args.max_new)
    reply_off.pop("runtime_stats", None)
    row["off_tps"] = reply_off.get("tps")
    row["off_tokens"] = reply_off.get("completion_tokens")
    row["app_tokens_identical"] = (reply["content"] == reply_off["content"]
                                   and reply.get("completion_tokens") == reply_off.get("completion_tokens"))
    row["speedup"] = (round(float(reply["tps"]) / float(reply_off["tps"]), 3)
                      if reply.get("tps") and reply_off.get("tps") else None)
    DUAL.unload_all()
    return row


def main() -> int:
    global RECEIPT
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=["mlx", "mlx-app", "torch", "torch-app", "llama", "llama-app", "all"], default="all")
    ap.add_argument("--model", default=SPARK)
    ap.add_argument("--torch-model", default=SMOL)
    ap.add_argument("--gguf", default=os.environ.get("BISTRO_D9_GGUF", ""))
    ap.add_argument("--max-new", type=int, default=64)
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--json", default=str(RECEIPT))
    args = ap.parse_args()
    RECEIPT = Path(args.json)
    if args.arm in ("mlx", "all"):
        _save("mlx", arm_mlx(args))
        print("MLX arm done", flush=True)
    if args.arm in ("mlx-app", "all"):
        _save("mlx_app", arm_mlx_app(args))
        print("MLX app arm done", flush=True)
    if args.arm in ("torch", "all"):
        _save("torch", arm_torch(args))
        print("torch arm done", flush=True)
    if args.arm in ("torch-app", "all"):
        _save("torch_app", arm_torch_app(args))
        print("torch app arm done", flush=True)
    if args.arm in ("llama", "all"):
        if not args.gguf:
            raise SystemExit("--gguf is required for the llama arm")
        _save("llama", arm_llama(args))
        print("llama arm done", flush=True)
    if args.arm in ("llama-app", "all"):
        if not args.gguf:
            raise SystemExit("--gguf is required for the llama app arm")
        _save("llama_app", arm_llama_app(args))
        print("llama app arm done", flush=True)
    print(json.dumps(json.loads(RECEIPT.read_text()), indent=1)[:4000] if RECEIPT.is_file() else "{}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
