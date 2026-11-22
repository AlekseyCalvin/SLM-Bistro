"""Run with isolated Bistro settings and a read-only checkpoint path."""

import argparse
from dataclasses import replace
from pathlib import Path

from bistro_local import paths, rpc


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model")
    parser.add_argument("backend", choices=("mlx", "torch-cpu", "llama.cpp"))
    args = parser.parse_args()
    assert paths.SETTINGS_DIR.is_relative_to(Path("/tmp")) or "_test/sol" in str(paths.SETTINGS_DIR)
    assert not rpc.load_modules("worker")

    from bistro_local.engine.generate import stream
    from bistro_local.engine.settings import GenSettings
    from bistro_local.engine.history import measured, remembered

    def call(name, **kw):
        return list(rpc.call(name, kw, rpc.Ctx()))[-1][1]

    message = [{"role": "user", "content": "What is the capital of France? Answer directly."}]
    plain = GenSettings(seed=43, temperature=.7, max_new_tokens=12, top_k=32)
    changed = replace(plain, dynatemp_range=.2, min_keep=4, sampler_lens=True, ignore_eos=True)
    if args.backend != "llama.cpp":
        changed = replace(changed, banned_strings=("Paris",), smoothing_factor=.15, top_a=.2, tfs=.95,
                          epsilon_cutoff=.0003, eta_cutoff=.0003, temperature_last=False)
    try:
        request = {"repo": args.model, "backend": args.backend, "context": 1024,
                   "attention": "sdpa" if args.backend == "torch-cpu" else "auto"}
        reply = call("engine.load", spec=request)
        assert reply["loaded"], reply
        assert remembered(args.model)["context"] == 1024
        normal = list(stream(message, plain))
        reading = measured(args.model, request, args.backend)
        assert reading and reading["tok_s"] > 0 and reading["prompt_tokens"] == normal[-1][1].prompt_tokens
        sampled = list(stream(message, changed))
        assert all(kind != "candidates" for kind, _ in normal)
        [lens] = [value for kind, value in sampled if kind == "candidates"]
        assert 1 <= len(lens["candidates"]) <= 40 and 0 < lens["shown_mass"] <= 1.0001, lens
        outcome = sampled[-1][1]
        assert outcome.completion_tokens == changed.max_new_tokens, outcome
        print(f"{outcome.runtime}: {outcome.completion_tokens} tokens, {outcome.tps:.1f} tok/s. "
              f"{len(lens['candidates'])} candidates, mass {lens['shown_mass']:.6f}.")
    finally:
        call("engine.unload")


if __name__ == "__main__":
    main()
