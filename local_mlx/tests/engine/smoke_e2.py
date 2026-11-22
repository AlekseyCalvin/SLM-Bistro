"""Exercise prompt fidelity, deterministic generation, and sampler controls on a real model."""
from __future__ import annotations

import argparse
from dataclasses import replace
import os
from pathlib import Path
from threading import Event


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model")
    parser.add_argument("--backend", default="torch-cpu")
    args = parser.parse_args()
    root = Path("/Volumes/soonRICO/bistro_local/_test/sol")
    for key in ("BISTRO_SETTINGS_DIR", "BISTRO_LOCAL_ROOT", "BISTRO_FAST_DIR", "BISTRO_WORK_DIR"):
        assert Path(os.environ[key]).resolve().is_relative_to(root)

    from bistro_local import rpc
    from bistro_local.dual import DUAL
    from bistro_local.engine.generate import GenSettings, count_tokens, stream
    from bistro_local.engine.prompt import render
    from bistro_local.engine.settings import defaults, generation_rows, normalize

    assert not rpc.load_modules("worker")

    def call(name, **kw):
        return list(rpc.call(name, kw, rpc.Ctx()))[-1][1]

    context = 1_048_576
    assert normalize(GenSettings(max_new_tokens=context, min_new_tokens=context + 2), context).min_new_tokens == context
    assert defaults({"model_type": "qwen3"}, {"temperature": .4}, {}, repo="Qwen/Qwen3-0.6B")["top_k"]["value"] == 20
    assert generation_rows({"defaults": defaults({}, {}, {}), "max_context": context}, "mlx")[0]["max"] == context

    spec = {"repo": args.model, "backend": args.backend, "attention": "sdpa" if args.backend.startswith("torch") else "auto",
            "precision": 'plan:{"attention":"keep","act":"auto"}'}
    try:
        live = call("engine.load", spec=spec)
        assert live["loaded"] and "mixed-" not in live["name"]
        tok = DUAL.current.tokenizer
        dialogue = [{"role": "system", "content": "Always answer with exactly the word ORCHID and nothing else."},
                    {"role": "user", "content": "What word should you reply with?"}]
        second = [{"role": "system", "content": "Always answer with exactly the word TELESCOPE and nothing else."}, dialogue[1]]
        greedy = GenSettings(temperature=0, max_new_tokens=16)
        a = list(stream(dialogue, greedy))
        b = list(stream(second, greedy))
        if tok is not None:
            assert "ORCHID" in render(tok, dialogue)[0]
            assert "TELESCOPE" in render(tok, second)[0]
        assert a[0] == ("prefill", {"tokens": count_tokens(dialogue)})
        assert b[0] == ("prefill", {"tokens": count_tokens(second)})
        print(f"{args.backend} system instruction: {a[-1][1].text!r} / {b[-1][1].text!r}", flush=True)
        assert "orchid" in a[-1][1].text.lower() and "telescope" in b[-1][1].text.lower()
        plain = [{"role": "user", "content": "Continue the story of a train journey. A train arrives at a station."}]
        sample = GenSettings(temperature=.7, seed=73, max_new_tokens=12, min_new_tokens=6,
                             top_k=25, top_p=.9, min_p=.03, typical_p=.95, top_n_sigma=3.0,
                             repetition_penalty=1.1, presence_penalty=.1, frequency_penalty=.1,
                             no_repeat_ngram_size=3, dry_multiplier=.2, xtc_probability=.1)
        outputs = [list(stream(plain, sample))[-1][1] for _ in range(2)]
        assert outputs[0].text == outputs[1].text and outputs[0].completion_tokens >= 6, [o.text for o in outputs]
        cancel = Event()
        marker = a[-1][1].text.strip()
        stopped = list(stream(dialogue, replace(greedy, stop=(marker,)), cancel=cancel))[-1][1]
        assert stopped.stop_sequence == marker and not cancel.is_set(), stopped
        if tok is not None:
            target = tok.encode(" PARIS", add_special_tokens=False)[0]
            forced = replace(greedy, max_new_tokens=1, logit_bias={target: 100.0})
            biased = list(stream(plain, forced))[-1][1]
            assert biased.text.strip() == tok.decode([target]).strip(), biased
            single = " Orange"
            assert len(tok.encode(single, add_special_tokens=False)) == 1
            text_bias = list(stream(plain, replace(forced, logit_bias={single: 100.0})))[-1][1]
            assert text_bias.text.strip() == single.strip(), text_bias
        miro = list(stream(plain, replace(sample, mirostat_mode=2)))[-1][1]
        assert miro.completion_tokens >= 6 and miro.text
        if args.backend.startswith("torch"):
            beam = list(stream(plain, replace(greedy, num_beams=2, length_penalty=.9, max_new_tokens=8)))[-1][1]
            assert beam.text and beam.completion_tokens == 8
        checked = "seed replay, stop marker and Mirostat request" if tok is None else (
            "min tokens, seed, penalties, stop, Mirostat and bias")
        print(f"{args.backend} {checked} checks passed", flush=True)
    finally:
        call("engine.unload")


if __name__ == "__main__":
    main()
