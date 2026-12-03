"""Run and grade checkable_prompts.json against any loaded SLM Bistro model (local or remote).

Uses the app's own `harness.chat.send` RPC (the same path the BISTRO composer uses),
obtaining a page session cookie from `GET /` on the running server.

Examples:
    # Grade against the currently loaded model on http://127.0.0.1:7895:
    local_mlx/.venv/bin/python local_mlx/tests/remote/check_prompts.py \\
        --url http://127.0.0.1:7895 --temperature 0 --thinking off --out /tmp/arm.json

    # Re-grade a saved JSON result file offline:
    local_mlx/.venv/bin/python local_mlx/tests/remote/check_prompts.py --grade /tmp/arm.json
"""
from __future__ import annotations

import argparse
import ast
import http.cookiejar
import json
import math
import re
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
DEFAULT_PROMPTS = HERE / "checkable_prompts.json"

_ANSWER_RE = re.compile(
    r"(?:^|\n)\s*(?:#{1,6}\s+|[-*]\s+)?(?:\*\*|`)?answer(?:\*\*|`)?\s*:\s*(?:\*\*|`)?(.+)",
    re.IGNORECASE,
)
_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)


def strip_thinking(text: str) -> str:
    """Remove any inline <think>...</think> blocks if present."""
    return _THINK_RE.sub("", text or "").strip()


def extract_answer(reply: str) -> str:
    """Extract the final `Answer: ...` payload, falling back to the last non-empty line."""
    clean = strip_thinking(reply)
    matches = _ANSWER_RE.findall(clean)
    if matches:
        raw = matches[-1].strip()
    else:
        lines = [ln.strip() for ln in clean.splitlines() if ln.strip()]
        raw = lines[-1] if lines else ""
    # Strip trailing markdown emphasis, backticks, or sentence-ending period
    raw = raw.strip().strip("`*_").strip()
    if raw.endswith(".") and not re.search(r"\d\.$", raw):
        raw = raw[:-1].strip()
    return raw


def _parse_number(s: str) -> float | None:
    s = s.replace(",", "").replace("$", "").strip()
    # Accept a leading numeric literal (possibly negative, decimal) even if followed by a unit
    m = re.match(r"^([+-]?\d+(?:\.\d+)?)\b", s)
    if not m:
        m = re.search(r"([+-]?\d+(?:\.\d+)?)", s)
    if not m:
        return None
    try:
        return float(m.group(1))
    except ValueError:
        return None


def check_answer(item: dict[str, Any], reply: str) -> tuple[bool, str]:
    """Return (passed, extracted_answer) for one checkable prompt item."""
    extracted = extract_answer(reply)
    expected = str(item["expected"]).strip()
    kind = item.get("kind", "exact_ci")

    if not extracted:
        return False, ""

    if kind == "number":
        got = _parse_number(extracted)
        want = _parse_number(expected)
        if got is None or want is None:
            return False, extracted
        return math.isclose(got, want, rel_tol=1e-6, abs_tol=1e-6), extracted

    if kind == "choice_letter":
        m = re.search(r"\b([A-D])\b", extracted.upper())
        return (m is not None and m.group(1) == expected.upper()), extracted

    if kind == "pair_ci":
        norm_got = [p.strip().lower() for p in re.split(r"[,/&]+|\band\b", extracted) if p.strip()]
        norm_want = [p.strip().lower() for p in expected.split(",") if p.strip()]
        return (norm_got == norm_want or sorted(norm_got) == sorted(norm_want)), extracted

    if kind == "py_list":
        try:
            got_v = ast.literal_eval(extracted)
            want_v = ast.literal_eval(expected)
            return got_v == want_v, extracted
        except Exception:
            return re.sub(r"\s+", "", extracted) == re.sub(r"\s+", "", expected), extracted

    if kind == "tokens":
        got_t = re.sub(r"\s+", " ", extracted).strip()
        want_t = re.sub(r"\s+", " ", expected).strip()
        return got_t == want_t, extracted

    # default: exact_ci (case-insensitive, collapsed whitespace)
    got_s = re.sub(r"\s+", " ", extracted).strip().lower()
    want_s = re.sub(r"\s+", " ", expected).strip().lower()
    return got_s == want_s, extracted


class BistroClient:
    """Minimal HTTP client for SLM Bistro's page-authenticated `/api/rpc` stream."""

    def __init__(self, base_url: str = "http://127.0.0.1:7895"):
        self.base_url = base_url.rstrip("/")
        self.cj = http.cookiejar.CookieJar()
        self.opener = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(self.cj))
        # Fetch `/` once to obtain the SameSite page cookie.
        with self.opener.open(f"{self.base_url}/", timeout=15) as resp:
            resp.read(256)

    def rpc_stream(self, name: str, args: dict[str, Any], timeout: float = 300.0):
        payload = json.dumps({
            "name": name,
            "args": args,
            "rid": f"chk-{int(time.time() * 1000)}-{id(args) & 0xffff:x}",
        }).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base_url}/api/rpc",
            data=payload,
            headers={
                "Content-Type": "application/json",
                "Origin": self.base_url,
            },
            method="POST",
        )
        with self.opener.open(req, timeout=timeout) as resp:
            for raw in resp:
                line = raw.decode("utf-8", errors="replace").strip()
                if not line:
                    continue
                msg = json.loads(line)
                if msg.get("event") == "error":
                    raise RuntimeError(msg.get("message") or "RPC error")
                yield msg

    def rpc(self, name: str, args: dict[str, Any] | None = None, timeout: float = 300.0) -> Any:
        result = None
        for msg in self.rpc_stream(name, args or {}, timeout=timeout):
            if msg.get("event") == "end":
                result = msg.get("value")
        return result


def run_prompt(
    client: BistroClient,
    prompt: str,
    *,
    temperature: float = 0.0,
    thinking: str = "off",
    max_tokens: int = 512,
    system: str = "You are a precise, concise assistant. Solve the problem cleanly and end with the exact requested `Answer: ...` line.",
) -> dict[str, Any]:
    """Send one isolated prompt via `harness.chat.send` and measure TTFT and tok/s."""
    t0 = time.perf_counter()
    ttft: float | None = None
    answer_chunks: list[str] = []
    reasoning_chunks: list[str] = []
    usage: dict[str, Any] = {}
    session_id = None
    done_meta: dict[str, Any] = {}

    gen_settings: dict[str, Any] = {
        "temperature": float(temperature),
        "max_new_tokens": int(max_tokens),
        "reasoning": thinking,  # "on" | "off" | "auto"
    }
    if temperature == 0:
        gen_settings["top_p"] = 1.0

    args = {
        "session_id": None,
        "message": prompt,
        "attachments": [],
        "settings": {
            "system": system,
            "gen": gen_settings,
            "tools_enabled": False,
            "max_rounds": 1,
        },
    }

    for msg in client.rpc_stream("harness.chat.send", args, timeout=300.0):
        ev = msg.get("event")
        if ev == "data":
            d = msg.get("data") or {}
            dtype = d.get("type")
            if dtype == "session" and d.get("id"):
                session_id = d["id"]
            elif dtype == "text":
                if ttft is None:
                    ttft = time.perf_counter() - t0
                answer_chunks.append(str(d.get("delta") or ""))
            elif dtype == "reasoning":
                if ttft is None:
                    ttft = time.perf_counter() - t0
                reasoning_chunks.append(str(d.get("delta") or ""))
            elif dtype == "usage":
                usage = d
            elif dtype == "done":
                done_meta = d
                if isinstance(d.get("usage"), dict):
                    usage = d["usage"]
        elif ev == "end":
            val = msg.get("value")
            if isinstance(val, dict):
                if isinstance(val.get("usage"), dict):
                    usage = val["usage"]
                if not session_id and val.get("session_id"):
                    session_id = val["session_id"]

    elapsed = time.perf_counter() - t0
    reply = "".join(answer_chunks)
    reasoning = "".join(reasoning_chunks)
    if usage.get("ttft") is not None:
        ttft = float(usage["ttft"])
    out_tokens = int(
        usage.get("completion_tokens")
        or usage.get("output_tokens")
        or done_meta.get("output_tokens")
        or 0
    )
    tok_s = float(usage.get("tps") or usage.get("tok_s") or done_meta.get("tok_s") or 0.0)
    if tok_s <= 0 and out_tokens > 0 and elapsed > 0:
        gen_time = max(0.001, elapsed - (ttft or 0.0))
        tok_s = out_tokens / gen_time

    return {
        "session_id": session_id,
        "reply": reply,
        "reasoning": reasoning,
        "ttft_s": round(ttft, 4) if ttft is not None else None,
        "elapsed_s": round(elapsed, 4),
        "output_tokens": out_tokens,
        "tok_s": round(tok_s, 2),
        "usage": usage,
    }


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    total = len(rows)
    passed = sum(1 for r in rows if r["passed"])
    by_cat: dict[str, dict[str, int]] = {}
    for r in rows:
        c = by_cat.setdefault(r["category"], {"passed": 0, "total": 0})
        c["total"] += 1
        if r["passed"]:
            c["passed"] += 1
    tok_rates = [r["tok_s"] for r in rows if r.get("tok_s", 0) > 0]
    ttfts = [r["ttft_s"] for r in rows if r.get("ttft_s") is not None]
    total_tokens = sum(int(r.get("output_tokens") or 0) for r in rows)
    total_gen_s = sum(max(0.0, float(r.get("elapsed_s") or 0) - float(r.get("ttft_s") or 0)) for r in rows)
    weighted_tok_s = (total_tokens / total_gen_s) if total_gen_s > 0 and total_tokens > 0 else (
        sum(tok_rates) / len(tok_rates) if tok_rates else 0.0
    )
    speculation = [r["speculative"] for r in rows if r.get("speculative")]
    drafted = sum(s["drafted"] for s in speculation)
    accepted = sum(s["accepted"] for s in speculation)
    return {
        "passed": passed,
        "total": total,
        "accuracy": round(passed / total, 4) if total else 0.0,
        "mean_tok_s": round(sum(tok_rates) / len(tok_rates), 2) if tok_rates else 0.0,
        "weighted_tok_s": round(weighted_tok_s, 2),
        "mean_ttft_s": round(sum(ttfts) / len(ttfts), 4) if ttfts else None,
        "total_output_tokens": total_tokens,
        "speculative": {
            "methods": sorted({s["method"] for s in speculation}),
            "requests": len(speculation),
            "drafted": drafted,
            "accepted": accepted,
            "acceptance": round(accepted / drafted, 4) if drafted else None,
        } if speculation else None,
        "by_category": by_cat,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Run and grade checkable_prompts.json against a loaded Bistro model.")
    ap.add_argument("--prompts", type=Path, default=DEFAULT_PROMPTS)
    ap.add_argument("--url", default="http://127.0.0.1:7895")
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--thinking", choices=["on", "off", "auto"], default="off")
    ap.add_argument("--max-tokens", type=int, default=None)
    ap.add_argument("--limit", type=int, default=0, help="Run only the first N prompts (0 = all)")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--grade", type=Path, default=None, help="Re-grade an existing output JSON offline")
    args = ap.parse_args(argv)

    data = json.loads(args.prompts.read_text(encoding="utf-8"))
    items = data["prompts"]
    if args.limit > 0:
        items = items[: args.limit]

    if args.grade:
        saved = json.loads(args.grade.read_text(encoding="utf-8"))
        by_id = {p["id"]: p for p in data["prompts"]}
        rows = []
        for r in saved["results"]:
            item = by_id[r["id"]]
            ok, ext = check_answer(item, r["reply"])
            rows.append({**r, "passed": ok, "extracted": ext})
        summ = summarize(rows)
        print(json.dumps(summ, indent=2))
        return 0

    max_tok = args.max_tokens if args.max_tokens is not None else (2048 if args.thinking == "on" else 768)
    client = BistroClient(args.url)
    status = client.rpc("engine.status")
    if not status or not status.get("loaded"):
        print("ERROR: No model is currently loaded on", args.url, file=sys.stderr)
        return 2

    rows: list[dict[str, Any]] = []
    for idx, item in enumerate(items, 1):
        res = run_prompt(
            client,
            item["prompt"],
            temperature=args.temperature,
            thinking=args.thinking,
            max_tokens=max_tok,
        )
        ok, ext = check_answer(item, res["reply"])
        row = {
            "id": item["id"],
            "category": item["category"],
            "expected": item["expected"],
            "extracted": ext,
            "passed": ok,
            "ttft_s": res["ttft_s"],
            "elapsed_s": res["elapsed_s"],
            "output_tokens": res["output_tokens"],
            "tok_s": res["tok_s"],
            "reply": res["reply"],
            "reasoning_len": len(res["reasoning"]),
            "speculative": res["usage"].get("speculative"),
            "session_id": res["session_id"],
        }
        rows.append(row)
        mark = "PASS" if ok else "FAIL"
        print(
            f"[{idx:02d}/{len(items)}] {item['id']:10s} {mark} "
            f"got={ext!r:18s} want={item['expected']!r:14s} "
            f"tok={res['output_tokens']:4d} {res['tok_s']:5.1f} tok/s ttft={res['ttft_s']}",
            flush=True,
        )

    summ = summarize(rows)
    report = {
        "model": status.get("repo"),
        "backend": status.get("backend"),
        "execution": status.get("execution"),
        "effective": status.get("effective"),
        "remote": status.get("remote"),
        "arm": {
            "temperature": args.temperature,
            "thinking": args.thinking,
            "max_tokens": max_tok,
        },
        "summary": summ,
        "results": rows,
    }
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("\n=== SUMMARY ===")
    print(json.dumps(summ, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
