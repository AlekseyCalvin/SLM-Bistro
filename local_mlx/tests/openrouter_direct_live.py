#!/usr/bin/env python3
"""Live proof that a direct shared OpenRouter stream refreshes quota.

The key is read from an untracked file into this process only. It is never printed,
stored in the receipt, or sent to a page. Ports and model settings are not needed.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import tempfile
import threading
import types

ROOT = Path(__file__).resolve().parents[2]
APPROVED = Path("/private/var/folders/tf/_j_mcw0d25q0chsg8hnwpp380000gp/T/opencode")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--key-file", default=str(ROOT / "or.txt"))
    ap.add_argument("--model", default="openrouter:nvidia/nemotron-3.5-lightning:free")
    ap.add_argument("--receipt", default=str(ROOT / "scratchpad" / "runs" / "or-a-direct-stream.json"))
    ap.add_argument("--proxy-seam", action="store_true", help="exercise proxy_agent.runtime.shared_complete in the idle host")
    args = ap.parse_args()
    key = Path(args.key_file).read_text().strip()
    if not key:
        raise RuntimeError("the key file is empty")
    APPROVED.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="or-a-direct-", dir=APPROVED) as td:
        os.environ.update(BISTRO_SETTINGS_DIR=str(Path(td) / "settings"), BISTRO_LOCAL_ROOT=str(Path(td) / "root"),
                          BISTRO_WORK_DIR=str(Path(td) / "work"), PYTHONDONTWRITEBYTECODE="1",
                          OPENROUTER_API_KEY=key)
        if args.proxy_seam:
            cfg = types.ModuleType("bistro.config")
            cfg.DEVICE, cfg.BF16_DECODE_SLOWER = "cpu", False
            sys.modules["bistro.config"] = cfg
        from bistro_local import account, progress, remote

        published = []
        original = progress.publish
        progress.publish = lambda topic, value: published.append((topic, value))
        try:
            before = float(account.openrouter_status(force=True).get("checked") or 0)
            bundle = remote.load(args.model)
            request = remote._Request(max_tokens=24, temperature=0., top_p=1., reasoning="off")
            messages = [{"role": "user", "content": "Reply with exactly OR_A_DIRECT_STREAM_OK and nothing else."}]
            if args.proxy_seam:
                from bistro_local.proxy_agent import runtime
                reply = runtime.shared_complete(args.model, messages, [], threading.Event())
                text = reply.get("content") or ""
            else:
                body, extra = remote._openai_body(bundle, messages, request, [])
                text = "".join(row[0] for row in remote._openai_stream(
                    remote.client("openrouter"), body, extra, threading.Event()))
            after = float(account.openrouter_status().get("checked") or 0)
            quota = [value for topic, value in published if topic == "openrouter"]
            heavy = [name for name in ("torch", "transformers", "mlx.core", "openai",
                                       "bistro.chat", "bistro.engine", "bistro.telemetry") if name in sys.modules]
            forbidden = [name for name in heavy if name != "openai"]
            receipt = {"ok": "OR_A_DIRECT_STREAM_OK" in text and after > before and bool(quota)
                       and (not forbidden if args.proxy_seam else True),
                       "model": bundle.repo_id, "text": text, "quota_refreshed": after > before,
                       "proxy_seam": args.proxy_seam, "heavy_modules": heavy,
                       "topics": [topic for topic, _ in published],
                       "quota_remaining": quota[-1].get("free_remaining") if quota else None,
                       "quota_checked": quota[-1].get("checked") if quota else None}
        finally:
            progress.publish = original
    target = Path(args.receipt)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps(receipt))
    return 0 if receipt["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
