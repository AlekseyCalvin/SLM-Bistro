#!/usr/bin/env python3
"""Verify the real Setup load, cached reload and guarded speculative replay on MPS."""
from __future__ import annotations

import argparse
import gc
import os
import shutil
import sys
import tempfile
import traceback
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from threading import Event
from types import SimpleNamespace
from unittest.mock import patch

from sol_k2_perf import _configure
from sol_k2_published import _write


def _run(args, report):
    import bistro
    bistro.prepare_torchvision()
    import torch
    from bistro import speculative
    from bistro_local import dual, serve
    from bistro_local.engine import rpc, state
    from bistro_local.kernels import gdn_decode, metal_candidates
    from mps_block_drafter_check import Collect, PROMPTS

    spec = rpc.LoadSpec(repo=str(args.model.resolve()), backend="torch-mps", precision="fp16", context=1024,
                        attention="sdpa", kv={"format": "full", "reuse": False, "disk": False})
    observed_calls = Counter()
    load_kernel = gdn_decode._load

    def observed_package(snapshot):
        package = load_kernel(snapshot)

        def observed(layer, hidden, cache):
            observed_calls[int(hidden.shape[1])] += 1
            return package.gated_delta_net_step(layer, hidden, cache)

        return SimpleNamespace(supports=package.supports, gated_delta_net_step=observed)

    def load(policy):
        spec.kernel_policy = policy
        list(rpc.load(asdict(spec)))
        receipt = state.read()
        assert receipt["loaded"] and receipt["backend"] == "torch-mps", receipt["backend"]
        return receipt

    def unload():
        list(rpc.unload())
        gc.collect()
        torch.mps.empty_cache()

    def served(bundle, prompt):
        captured = []
        normal_generate = bundle.model.generate

        def observe(*args, **kw):
            result = normal_generate(*args, **kw)
            sequences = getattr(result, "sequences", result)
            ids = kw.get("input_ids")
            ids = ids if ids is not None else args[0]
            captured.extend(sequences[0, ids.shape[-1]:].detach().cpu().tolist())
            return result

        seen = observed_calls[1]
        req = serve.GenReq(bundle=bundle, prompt=prompt, temperature=0, max_tokens=16, endpoint="K2 GDN engine")
        with patch.object(bundle.model, "generate", observe), rpc._load_lock():
            events = list(serve.generate(req, Event()))
        assert captured and any(kind == "done" for kind, _ in events)
        return captured, observed_calls[1] - seen

    def block_inputs(bundle, prompt):
        token = bundle.tokenizer
        text = token.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False,
                                         add_generation_prompt=True, enable_thinking=False)
        return token(text, return_tensors="pt").input_ids.to("mps")

    def ordinary(bundle, prompt):
        ids = block_inputs(bundle, prompt)
        with rpc._load_lock(), torch.inference_mode():
            result = bundle.model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), do_sample=False,
                                           min_new_tokens=16, max_new_tokens=16,
                                           pad_token_id=bundle.tokenizer.eos_token_id)
        return result[0, ids.shape[-1]:].tolist()

    def block_checks(bundle, expected):
        files = {p.name: str(p) for p in args.draft.iterdir() if p.is_file()}
        with patch("huggingface_hub.list_repo_files", return_value=list(files)), patch(
            "huggingface_hub.hf_hub_download", side_effect=lambda _, name, **kw: files[name]
        ), rpc._load_lock():
            draft = speculative.BlockDrafter("satgeze/Qwen3.5-0.8B-DSpark::v03", bundle.model)
        # The layer itself keeps its hook. Its submodule hooks would instead
        # make that layer delegate to the built-in path.
        layer = next(module for module in bundle.model.modules()
                     if "forward" in vars(module) and hasattr(module, "in_proj_qkv"))
        shapes = Counter()

        def record(_, positional, kw):
            value = positional[0] if positional else kw["hidden_states"]
            shapes[int(value.shape[1])] += 1

        rows = []
        hook = layer.register_forward_pre_hook(record, with_kwargs=True)
        try:
            for prompt, plain in zip(PROMPTS, expected):
                shapes.clear()
                before = observed_calls.copy()
                ids = block_inputs(bundle, prompt)
                tokens = Collect()
                stats = speculative.SpecStats()
                with rpc._load_lock():
                    speculative.block_generate(bundle.model, draft, {
                        "input_ids": ids, "attention_mask": torch.ones_like(ids),
                        "min_new_tokens": 16, "max_new_tokens": 16, "streamer": tokens,
                        "do_sample": False,
                    }, stats)
                fused = observed_calls - before
                rows.append({"prompt": prompt, "exact_tokens": tokens.rows == plain,
                             "layer_entry_widths": dict(shapes), "fused_entry_widths": dict(fused),
                             "drafted": stats.drafted, "accepted": stats.accepted})
        finally:
            hook.remove()
        return rows

    held = ("Describe a way to preserve rhyme in translation.", "Explain a blue sky to a child.")
    try:
        plain = load("builtin")
        assert plain["execution"]["kernel_choice"]["winner"] == "builtin"
        expected = [served(dual.DUAL.current, prompt)[0] for prompt in held]
        expected_block = [ordinary(dual.DUAL.current, prompt) for prompt in PROMPTS]
        unload()
        with patch.object(gdn_decode, "_load", side_effect=observed_package):
            first = load("auto")
            choice = first["execution"]["kernel_choice"]
            report.update(initial=choice, settings=os.environ["BISTRO_SETTINGS_DIR"])
            _write(args.out, report)
            assert choice["winner"] == gdn_decode.ID and not choice["cached"], choice.get("reason")
            bundle = dual.DUAL.current
            results = [served(bundle, prompt) for prompt in held]
            report["generation"] = [{"prompt": prompt, "exact_tokens": tokens == left, "fused_calls": calls}
                                    for prompt, left, (tokens, calls) in zip(held, expected, results)]
            report["block"] = block_checks(bundle, expected_block)
            del bundle
            _write(args.out, report)
            unload()
            with patch.object(metal_candidates, "_run", side_effect=AssertionError("Cached load remeasured kernels")):
                second = load("auto")["execution"]["kernel_choice"]
            report["reload"] = {"cached": second["cached"], "winner": second["winner"], "version": second["version"]}
        assert all(row["exact_tokens"] and row["fused_calls"] > 0 for row in report["generation"])
        assert all(row["exact_tokens"] and row["drafted"] and
                   any(1 < width < max(row["layer_entry_widths"]) for width in row["layer_entry_widths"])
                   and set(row["fused_entry_widths"]) <= {1} for row in report["block"])
        assert second["winner"] == choice["winner"] and second["version"] == choice["version"] and second["cached"]
    finally:
        unload()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--draft", type=Path, required=True)
    parser.add_argument("--kernels-site", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    root = args.root.resolve()
    _configure(root)
    os.environ["BISTRO_NO_MLX"] = "1"
    sys.path.insert(0, str(args.kernels_site.resolve()))
    fresh = Path(tempfile.mkdtemp(prefix="gdn-engine-", dir=root / "k2"))
    old_facts = root / "k2" / "settings" / "machine-facts"
    if old_facts.is_dir():
        shutil.copytree(old_facts, fresh / "machine-facts")
    os.environ["BISTRO_SETTINGS_DIR"] = str(fresh)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    report = {"status": "running"}
    try:
        _run(args, report)
        report["status"] = "measured"
    except Exception as exc:
        report.update(status="failed", error=f"{type(exc).__name__}: {exc}", traceback=traceback.format_exc())
    _write(args.out, report)
    print(f"K2 GDN engine · {report['status']} · {report.get('error', report.get('reload'))}")
    print(args.out)
    return int(report["status"] != "measured")


if __name__ == "__main__":
    raise SystemExit(main())
