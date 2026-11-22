"""Compare cold and reused prefixes on the live engine, including a packed cache."""
from __future__ import annotations

import argparse
import os
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model")
    parser.add_argument("--backend", default="mlx")
    args = parser.parse_args()
    root = Path("/Volumes/soonRICO/bistro_local/_test/sol")
    for key in ("BISTRO_SETTINGS_DIR", "BISTRO_LOCAL_ROOT", "BISTRO_FAST_DIR", "BISTRO_WORK_DIR"):
        assert Path(os.environ[key]).resolve().is_relative_to(root)

    from bistro_local import rpc
    from bistro_local.engine.generate import GenSettings, stream

    assert not rpc.load_modules("worker")

    def call(name, **kw):
        return list(rpc.call(name, kw, rpc.Ctx()))[-1][1]

    spec = dict(repo=args.model, backend=args.backend, attention="sdpa" if args.backend == "torch-cpu" else "auto")
    content = "The story starts on a railway platform. A red train waits at the platform. " * 48
    prompt = [{"role": "user", "content": content + "Continue the story."}]
    settings = GenSettings(temperature=0, max_new_tokens=32)
    options = [("resident", dict(reuse=False)), ("hot", dict(reuse=True))]
    if args.backend == "mlx":
        options += [("cold gzip", dict(reuse=True, hot_mb=0, cold_gb=1, compression="gzip")),
                    ("packed", dict(reuse=False, bits=8, start=64, group=64)),
                    ("rotating", dict(reuse=False, window=256))]
    else:
        options += [("packed", dict(reuse=False, bits=4, start=64, group=64))]
    plain = None
    try:
        for name, kv in options:
            live = call("engine.load", spec=dict(spec, kv=kv))
            assert live["loaded"], live
            first = list(stream(prompt, settings))[-1][1]
            if name == "resident":
                plain = first.text
            elif name not in ("packed", "rotating"):
                assert first.text == plain, (name, first.text, plain)
            if kv.get("reuse"):
                second_prompt = [{"role": "user", "content": content + "Continue the railway story."}]
                second = list(stream(second_prompt, settings))[-1][1]
                assert second.runtime_stats["reused"] > 500, second.runtime_stats
                if args.backend == "mlx":
                    assert second.runtime_stats["tier"] == ("cold" if name == "cold gzip" else "hot")
                print(f"{args.backend} {name}: reused {second.runtime_stats['reused']} / {second.prompt_tokens} tokens, "
                      f"TTFT {first.ttft:.3f}s cold / {second.ttft:.3f}s reused", flush=True)
                repeat = list(stream(prompt, settings))[-1][1]
                assert repeat.text == plain, (name, repeat.text, plain)
            if kv.get("bits"):
                assert live["kv"]["bits"] == kv["bits"], live
            stats = first.runtime_stats
            if name == "rotating":
                assert live["kv"]["fidelity"]["window"] == "lossy"
                assert 0 < stats["kv_mb"] < 20, stats
            print(f"{args.backend} {name}: {first.prompt_tokens} prompt tokens, {first.completion_tokens} generated, "
                  f"{first.tps:.1f} tok/s, KV {stats.get('kv_mb', 'n/a')} MiB", flush=True)
            call("engine.unload")
        live = call("engine.load", spec=dict(spec, kv={"reuse": False},
                                           speculative={"mode": "prompt lookup", "tokens": 4}))
        assert live["loaded"]
        proposed = list(stream(prompt, settings))[-1][1]
        assert proposed.text == plain, (proposed.text, plain)
        print(f"{args.backend} prompt lookup: {proposed.tps:.1f} tok/s, greedy output identical, "
              f"drafts accepted {proposed.runtime_stats.get('from_draft', 'n/a')}", flush=True)
    finally:
        assert call("engine.unload")["loaded"] is False


if __name__ == "__main__":
    main()
