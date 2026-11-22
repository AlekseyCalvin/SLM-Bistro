"""Check the E0 contract through rpc.call without writing to the owner's settings."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model", help="Existing local checkpoint or Hugging Face repo")
    parser.add_argument("--backend", default="torch-cpu")
    parser.add_argument("--precision", default="keep")
    parser.add_argument("--host-only", action="store_true")
    args = parser.parse_args()

    test_root = Path("/Volumes/soonRICO/bistro_local/_test/sol").resolve()
    for key in ("BISTRO_SETTINGS_DIR", "BISTRO_LOCAL_ROOT", "BISTRO_FAST_DIR", "BISTRO_WORK_DIR"):
        value = os.environ.get(key)
        if not value or not Path(value).resolve().is_relative_to(test_root):
            parser.error(f"{key} must live within {test_root}")

    from bistro_local import rpc as r
    from bistro_local.lean.state import read

    def invoke(name, **kw):
        events = list(r.call(name, kw, r.Ctx()))
        assert events[-1][0] == "end", events
        return events[-1][1]

    assert not r.load_modules("host")
    facts = invoke("engine.facts", repo=args.model)
    assert facts["max_context"] and facts["params"] and facts["parts"], facts
    assert all(part["bytes"] > 0 for part in facts["parts"])
    opts = invoke("engine.options", repo=args.model, backend=args.backend)
    assert {"backend", "precision", "context"} <= {o["key"] for o in opts}
    assert args.backend in {o["id"] for o in invoke("engine.backends")}
    fields = {field["key"]: field for field in invoke("engine.generation_fields", repo=args.model, backend=args.backend)}
    assert fields["max_new_tokens"]["max"] == facts["max_context"]
    assert invoke("engine.status")["loaded"] is False
    assert not {"torch", "mlx", "transformers", "scipy"} & set(sys.modules)
    print(f"host OK: {facts['short_name']}, {facts['params']:,} params, context {facts['max_context']:,}, "
          f"{len(fields)} generation fields", flush=True)
    if args.host_only:
        return

    assert not r.load_modules("worker")
    ping = list(r.call("engine.ping", dict(echo="sol", count=2), r.Ctx()))
    assert [value for kind, value in ping if kind == "data"] == [{"tick": 0}, {"tick": 1}]
    assert ping[-1][1]["echo"] == "sol"
    # Exercise publishing's validation without creating a repository or transmitting a file.
    try:
        invoke("engine.publish", path="/nonexistent-bistro-test-checkpoint", repo_id="test/invalid")
    except r.RpcError as exc:
        assert "checkpoint folder" in str(exc)
    else:
        raise AssertionError("invalid publish succeeded")

    from bistro_local.engine.generate import GenSettings, context_window, count_tokens, stream

    messages = [{"role": "system", "content": "Answer briefly."},
                {"role": "user", "content": "What is the capital of France?"}]
    spec = dict(repo=args.model, backend=args.backend, precision=args.precision)
    try:
        live = invoke("engine.load", spec=spec)
        assert live["loaded"] and live["backend"] == args.backend, live
        assert invoke("engine.status") == live
        assert invoke("engine.load", spec=spec) == live
        assert context_window() == live["context"]
        assert count_tokens("Paris") > 0
        n = count_tokens(messages)
        settings = GenSettings(max_new_tokens=16, temperature=0)
        events = list(stream(messages, settings))
        assert events[0] == ("prefill", {"tokens": n}), events
        out = events[-1][1]
        assert events[-1][0] == "done" and out.completion_tokens > 0 and out.text, events
        print(f"{live['backend']} OK: {out.prompt_tokens} prompt tokens, {out.completion_tokens} generated, "
              f"{out.tps:.1f} tok/s, answer {out.text!r}", flush=True)
    finally:
        assert invoke("engine.unload")["loaded"] is False
        assert invoke("engine.status")["loaded"] is False
    try:
        next(stream(messages, GenSettings()))
    except r.RpcError as exc:
        assert str(exc) == "No model is loaded" and exc.action == "Load one from the Menu."
    else:
        raise AssertionError("generation was allowed without a model")
    activity = read(["activity"])["topics"]["activity"]
    assert {"generation.start", "generation.stats", "generate", "unload"} <= {event["kind"] for event in activity}


if __name__ == "__main__":
    main()
