"""Persistent OpenRouter turn worker for the idle lean host.

The host sends one JSON request per line. This clean process imports Bistro's shared remote client once, so the
idle host never imports Torch/Transformers and no second provider mapper is created. Protocol output uses the
original stdout; provider logs are redirected to stderr.
"""
from __future__ import annotations

import contextlib
import json
import sys
import threading

from .runtime import shared_complete


def main() -> int:
    protocol = sys.stdout
    for raw in sys.stdin:
        try:
            request = json.loads(raw)
            with contextlib.redirect_stdout(sys.stderr):
                reply = shared_complete(str(request["model"]), request.get("messages") or [],
                                        request.get("schemas") or [], threading.Event())
            protocol.write(json.dumps(reply, ensure_ascii=False, default=str) + "\n")
        except Exception as exc:
            quota = None
            try:
                from bistro_local import openrouter_free
                quota = openrouter_free.status_payload()
            except Exception:
                pass
            protocol.write(json.dumps({"error": f"{type(exc).__name__}: {exc}", "quota": quota},
                                      ensure_ascii=False) + "\n")
        protocol.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
