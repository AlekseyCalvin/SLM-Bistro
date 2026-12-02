#!/usr/bin/env python3
"""Live receipt: Automatic speculation on a Colab GPU against Off and pinned prompt lookup.

Starts the real lean app on a test port, starts a Colab machine through the pop-up's own endpoint
(`/api/colab/launch`), then loads one model per arm through `engine.load` on `remote:<sid>` and sends
three prompt types through `harness.chat.send` (the composer's RPC):

  * prose: a short open-ended paragraph (little to copy, drafting should stay out of the way);
  * repeat: a code block repeated with one rename (drafting should win by a wide margin);
  * long: a ~1,800-token technical passage summarised in two sentences (long prefill, plain decode).

Arms: auto, off, prompt lookup (3-gram and 4-gram floors), then auto again to show what Automatic learned from the earlier arms.
Each prompt runs once to warm, then `--runs` times; the receipt keeps every run and the medians.
The machine is stopped at the end and `colab usage` is read back.

Usage (from the repo root):
  local_mlx/.venv/bin/python local_mlx/tests/remote/spec_auto_colab.py --settings /private/tmp/bistro-x-settings

`--settings` must hold a signed-in Colab account (colab-auth-provider). Receipt: scratchpad/runs/spec-auto-<gpu>.json.
"""
from __future__ import annotations

import argparse
import http.cookiejar
import json
import os
import signal
import socket
import statistics
import subprocess
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
PYTHON = ROOT / "local_mlx" / ".venv" / "bin" / "python"

PROSE = ("Write one paragraph of about 100 words on how a lighthouse keeper's working day changes "
         "from midsummer to midwinter.")
CODE = '''def summarize(rows):
    total = 0
    count = 0
    largest = None
    for row in rows:
        value = row.get("value")
        if value is None:
            continue
        total += value
        count += 1
        if largest is None or value > largest:
            largest = value
    mean = total / count if count else 0.0
    return {"total": total, "count": count, "mean": mean, "largest": largest}
'''
REPEAT = "Repeat this Python function exactly, renaming the variable `total` to `acc` everywhere:\n\n" + CODE


def long_prompt() -> str:
    source = (ROOT / "docs" / "reference" / "local-technical-notes.md").read_text()
    return ("Here is a technical document.\n\n" + source[:7200] +
            "\n\nIn two sentences, what is this document about?")


PROMPTS = (("prose", PROSE, 128), ("repeat", REPEAT, 160), ("long", None, 64))

# --vary: the warm-up and every timed run get a different variant of each prompt, so a cross-request corpus
# (suffix decoding's default) meets similar tasks, never the identical prompt whose greedy reply it already holds.
VARIANTS = {
    "prose": [PROSE] + [PROSE.replace("a lighthouse keeper's", who) for who in
                        ("a ferry captain's", "a mountain hut warden's", "a fire lookout's", "a canal lock keeper's")],
    "repeat": [REPEAT] + [REPEAT.replace("`total` to `acc`", f"`{old}` to `{new}`") for old, new in
                          (("count", "n"), ("largest", "peak"), ("value", "item"), ("rows", "records"))],
}


def long_variant(i: int) -> str:
    source = (ROOT / "docs" / "reference" / "local-technical-notes.md").read_text()
    start = (i * 4000) % max(1, len(source) - 7200)
    return ("Here is a technical document.\n\n" + source[start:start + 7200] +
            "\n\nIn two sentences, what is this document about?")
ARMS = (("auto", {"mode": "auto", "tokens": 4}), ("off", {"mode": "off"}),
        ("lookup", {"mode": "prompt lookup", "tokens": 4}),
        ("lookup4", {"mode": "prompt lookup", "tokens": 4, "min_n": 4}),
        ("auto-again", {"mode": "auto", "tokens": 4}),
        ("suffix8", {"mode": "suffix", "tokens": 8}), ("suffix16", {"mode": "suffix", "tokens": 16}),
        # The default suffix corpus keeps earlier responses, so a repeated prompt replays its last answer;
        # the solo arm matches only within each request, which is the fair comparison with n-gram lookup.
        ("suffix16-solo", {"mode": "suffix", "tokens": 16, "corpus": False}),
        # Model-based drafters for Qwen3-8B (trained against the unquantized target; the AWQ target may accept less).
        ("dflash", {"mode": "dflash", "repo": "z-lab/Qwen3-8B-DFlash-b16", "tokens": 15}),
        ("eagle3", {"mode": "eagle", "repo": "AngelSlim/Qwen3-8B_eagle3", "tokens": 4}),
        # Cache arms (third item: further load fields). KV800 runs eager, so "eager" is its like-for-like baseline.
        # Triton attention supports full CUDA graphs at every batch shape, so steps where a variable-length
        # proposer drafts nothing stay on a graph (on FLASH_ATTN they fall back to eager).
        ("off-triton", {"mode": "off"}, {"attention": "triton"}),
        ("lookup-triton", {"mode": "prompt lookup", "tokens": 4}, {"attention": "triton"}),
        ("suffix16-triton", {"mode": "suffix", "tokens": 16}, {"attention": "triton"}),
        ("suffix16-solo-triton", {"mode": "suffix", "tokens": 16, "corpus": False}, {"attention": "triton"}),
        ("eager", {"mode": "off"}, {"cuda_graphs": "off"}),
        ("kv800", {"mode": "off"}, {"kv": {"format": "lfm3-kv800"}}))


def port_free(port: int) -> bool:
    with socket.socket() as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            sock.bind(("127.0.0.1", port))
            return True
        except OSError:
            return False


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--settings", required=True, help="settings folder with a signed-in Colab account")
    ap.add_argument("--port", type=int, default=7897)
    ap.add_argument("--target", default="colab:T4", help="offer id from the Colab pop-up, e.g. colab:T4 or colab:L4")
    ap.add_argument("--model", default="Qwen/Qwen3-8B-AWQ")
    ap.add_argument("--runs", type=int, default=2)
    ap.add_argument("--arms", default="auto,off,lookup,lookup4,auto-again")
    ap.add_argument("--receipt", default="")
    ap.add_argument("--vary", action="store_true", help="a different variant of each prompt per run (see VARIANTS)")
    args = ap.parse_args()
    if not 7863 <= args.port <= 7899 or not port_free(args.port):
        raise RuntimeError("choose a free test port in 7863-7899")
    base = f"http://127.0.0.1:{args.port}"
    gpu = args.target.split(":", 1)[1].replace(":", "-")
    receipt_path = Path(args.receipt or ROOT / "scratchpad" / "runs" / f"spec-auto-{gpu}.json")
    env = dict(os.environ, PYTHONPATH=str(ROOT / "local_mlx"), PYTHONDONTWRITEBYTECODE="1",
               BISTRO_OPEN_BROWSER="0", BISTRO_SETTINGS_DIR=args.settings, PORT=str(args.port))
    receipt = {"ok": False, "target": args.target, "model": args.model, "runs": args.runs, "vary": args.vary,
               "started": time.strftime("%Y-%m-%d %H:%M:%S"), "arms": {}}
    log_path = Path(f"/private/tmp/bistro-spec-auto-{args.port}.log")
    app = subprocess.Popen([str(PYTHON), "-B", "-m", "bistro_local.lean.server"], cwd=ROOT / "local_mlx", env=env,
                           stdout=log_path.open("w"), stderr=subprocess.STDOUT, start_new_session=True)
    sid = ""
    jar = http.cookiejar.CookieJar()
    opener = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(jar))

    def post(path, body, timeout=120):
        req = urllib.request.Request(base + path, data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        with opener.open(req, timeout=timeout) as response:
            return json.load(response)

    def rpc(name, params, timeout=1800):
        req = urllib.request.Request(base + "/api/rpc", data=json.dumps({"name": name, "args": params}).encode(),
                                     headers={"Content-Type": "application/json"})
        data, end = [], None
        with opener.open(req, timeout=timeout) as response:
            for line in response:
                line = line.decode().strip()
                if not line:
                    continue
                row = json.loads(line)
                if row.get("event") == "data":
                    data.append(row["data"])
                elif row.get("event") == "end":
                    end = row.get("value")
                elif row.get("event") == "error":
                    raise RuntimeError(f"{name}: {row.get('message')} {row.get('action')}")
        return end, data

    def chat(message, max_tokens):
        _, events = rpc("harness.chat.send", {
            "session_id": None, "message": message, "attachments": [],
            "settings": {"temperature": 0, "max_new_tokens": max_tokens, "reasoning": "off",
                         "tools_enabled": False, "max_rounds": 1}})
        usage = next((e for e in events if isinstance(e, dict) and e.get("type") == "usage"), {})
        text = "".join(str(e.get("delta") or "") for e in events if isinstance(e, dict) and e.get("type") == "text")
        return {k: v for k, v in usage.items() if k != "type"}, text

    try:
        deadline = time.monotonic() + 240
        while time.monotonic() < deadline:
            try:
                with urllib.request.urlopen(base + "/api/health", timeout=5) as response:
                    if json.load(response).get("ready"):
                        break
            except Exception:
                pass
            time.sleep(1)
        else:
            raise RuntimeError(f"app did not become ready on {args.port}; see {log_path}")
        with opener.open(base + "/", timeout=30):
            pass
        post("/api/model/register", {"model": args.model, "kind": "model", "select": True})
        started = time.monotonic()
        launch = post("/api/colab/launch", {"target": args.target, "model": args.model}, timeout=300)
        sid = launch.get("id") or ""
        print("machine", sid, flush=True)
        while True:
            state = post("/api/colab/launch-state", {"id": sid})
            if state.get("state") == "ready":
                break
            if state.get("state") == "failed":
                raise RuntimeError(f"machine failed: {state.get('error')}")
            if time.monotonic() - started > 1500:
                raise RuntimeError("machine not ready after 25 minutes")
            time.sleep(5)
        receipt["machine"] = {"id": sid, "ready_s": round(time.monotonic() - started, 1),
                              "hardware": state.get("hardware")}
        print("ready", receipt["machine"], flush=True)
        prompts = [(name, text or long_prompt(), n) for name, text, n in PROMPTS]
        wanted = [a.strip() for a in args.arms.split(",") if a.strip()]
        for arm, speculative, *extra in ARMS:
            if arm not in wanted:
                continue
            t0 = time.monotonic()
            loaded, _ = rpc("engine.load", {"spec": {"repo": args.model, "backend": f"remote:{sid}",
                                                      "precision": "keep", "speculative": speculative,
                                                      **(extra[0] if extra else {})}})
            execution = loaded.get("execution") or {}
            chosen = execution.get("speculative") or {}
            row = {"load_s": round(time.monotonic() - t0, 1), "chosen": chosen, "prompts": {},
                   "kv": loaded.get("kv") or execution.get("kv_cache_dtype"), "cuda_graph": execution.get("cuda_graph")}
            for name, text, max_tokens in prompts:
                def variant(i):
                    if not args.vary:
                        return text
                    return long_variant(i) if name == "long" else VARIANTS[name][i % len(VARIANTS[name])]
                chat(variant(0), max_tokens)  # warm
                runs = []
                for i in range(args.runs):
                    usage, reply = chat(variant(i + 1), max_tokens)
                    runs.append(dict(usage, chars=len(reply), text=reply[:800]))  # compare greedy outputs across arms
                rates = [r.get("tok_s") or r.get("tps") for r in runs if isinstance(r.get("tok_s") or r.get("tps"), (int, float))]
                row["prompts"][name] = {"median_tok_s": round(statistics.median(rates), 2) if rates else None,
                                        "runs": runs}
                print(arm, name, row["prompts"][name]["median_tok_s"], flush=True)
            status, _ = rpc("engine.spec_status", {"repo": args.model, "backend": f"remote:{sid}"})
            row["status"] = status
            receipt["arms"][arm] = row
            receipt_path.parent.mkdir(parents=True, exist_ok=True)
            receipt_path.write_text(json.dumps(receipt, indent=2, ensure_ascii=False) + "\n")
        receipt["ok"] = True
    finally:
        if sid:
            try:
                post("/api/compute/stop", {"id": sid}, timeout=180)
            except Exception as exc:
                receipt["stop_error"] = str(exc)
        try:
            os.killpg(app.pid, signal.SIGTERM)
            app.wait(timeout=20)
        except Exception:
            pass
        usage = subprocess.run(["colab", "usage"], capture_output=True, text=True, timeout=120)
        receipt["colab_usage_after"] = usage.stdout.strip()
        receipt["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
        receipt_path.parent.mkdir(parents=True, exist_ok=True)
        receipt_path.write_text(json.dumps(receipt, indent=2, ensure_ascii=False) + "\n")
        print(json.dumps({k: receipt.get(k) for k in ("ok", "machine", "colab_usage_after")}, indent=1))
    return 0 if receipt["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
