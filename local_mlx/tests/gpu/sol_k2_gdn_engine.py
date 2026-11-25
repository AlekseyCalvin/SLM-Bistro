#!/usr/bin/env python3
"""Verify the packed GDN engine, chat, interpretation hooks and SALON on MPS."""
from __future__ import annotations

import argparse
import gc
import json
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
    from bistro.interp.hooks import SITES, HookSet, add_edit_hook, capture, locate
    from bistro.interp.steering import STEER, Intervention
    from bistro_local import dual, serve
    from bistro_local.engine.launch_plan import plan
    from bistro_local.engine.torch_cache import build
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

    def served(bundle, prompt, *, chat=False):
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
        content = (dict(messages=[{"role": "user", "content": prompt}],
                        template_kwargs={"enable_thinking": False}) if chat else {"prompt": prompt})
        req = serve.GenReq(bundle=bundle, temperature=0, max_tokens=16, endpoint="K2 GDN engine", **content)
        with patch.object(bundle.model, "generate", observe), rpc._load_lock():
            events = list(serve.generate(req, Event()))
        assert captured and any(kind == "done" for kind, _ in events)
        stats = next(out.runtime_stats for kind, out in events if kind == "done")
        return captured, observed_calls[1] - seen, stats

    def bank_geometry(bundle):
        layers = [layer for layer in bundle.model.modules() if hasattr(layer, "in_proj_qkv")]
        groups = [{w.untyped_storage()._cdata: w.untyped_storage().nbytes()
                   for w in gdn_decode._projections(layer)} for layer in layers]
        extra = sum(t.numel() * 4 for layer in layers for t in (layer.A_log, layer.dt_bias)
                    if t.dtype == torch.float16)
        return {"layers": len(layers), "allocations": sum(len(row) for row in groups),
                "projection_bytes": sum(sum(row.values()) for row in groups), "fp32_gate_bytes": extra}

    def projection_export(bundle):
        from safetensors.torch import load_file, save_file

        layer = next(layer for layer in bundle.model.modules() if hasattr(layer, "in_proj_qkv"))
        weights = {name: w.detach() for name, w in zip(gdn_decode._PROJECTIONS, gdn_decode._projections(layer))}
        with tempfile.TemporaryDirectory(dir=os.environ["BISTRO_SETTINGS_DIR"]) as tmp, rpc._load_lock():
            checkpoint = str(Path(tmp) / "projections.safetensors")
            save_file(weights, checkpoint)
            restored = load_file(checkpoint)
            return {name: torch.equal(weight.cpu(), restored[name]) for name, weight in weights.items()}

    def hooked_forward(bundle, prompt):
        model, tok = bundle.model, bundle.tokenizer
        sites = locate(model)
        layer = max(i for i, block in enumerate(sites.blocks) if getattr(block, "self_attn", None) is not None)
        ids = tok(prompt, return_tensors="pt").input_ids.to("mps")
        held = {}
        seen = observed_calls[1]
        with rpc._load_lock(), torch.inference_mode():
            direct, _, _ = capture(model, tok, [prompt], [(site, layer) for site in SITES])
            for site in SITES:
                cache = build(bundle, bundle._engine_kv)
                model(ids, past_key_values=cache, use_cache=True, logits_to_keep=1)
                activations = []

                def edit(h):
                    activations.append(h.detach().cpu())
                    return h + .03125

                with HookSet() as scope:
                    add_edit_hook(model, layer, site, edit, scope)
                    out = model(ids[:, -1:], past_key_values=cache, use_cache=True, logits_to_keep=1)
                held[site] = (direct[site, layer].cpu(), activations[0], out.logits.cpu())
        assert observed_calls[1] == seen
        return held

    def steered_chat(bundle, prompt):
        sites = locate(bundle.model)
        STEER.items = [Intervention("vector", sites.n_layers - 1, "resid_pre",
                                    vector=torch.full((sites.d_model,), .03125), positions="generated")]
        try:
            # The engine must sync the pending intervention at chat entry.
            return served(bundle, prompt, chat=True)
        finally:
            STEER.clear()

    def salon(receipt, prompts):
        from contextlib import nullcontext
        from bistro_local.evals import runner, tasks
        from bistro_local.evals.engines import TorchEngine

        work = Path(os.environ["BISTRO_SETTINGS_DIR"]) / "salon"
        work.mkdir()
        (work / "rows.jsonl").write_text("".join(json.dumps({"prompt": p}) + "\n" for p in prompts))
        (work / "gdn-replay.yaml").write_text(
            "task: gdn-replay\noutput_type: generate_until\ndoc_to_text: '{{ prompt }}'\ndoc_to_target: ''\n"
            "bistro: {scorer: exact, local_file: rows.jsonl, chat: false}\n"
        )
        eval_spec = dict(model=spec.repo, framework="torch", device="mps", max_new_tokens=16,
                         temperature=0, tasks=[{"task": "gdn-replay"}])
        activate_recipe = TorchEngine._activate_measurement
        rows = {}
        for mode in ("builtin", "measured"):
            job = work / mode
            job.mkdir()
            tokens = []

            def observe(engine, live):
                activate_recipe(engine, live)
                model_generate = engine.model.generate

                def generate(*a, **kw):
                    out = model_generate(*a, **kw)
                    ids = kw["input_ids"]
                    tokens.append(out[0, ids.shape[-1]:].cpu().tolist())
                    return out

                engine.model.generate = generate

            selector = (patch.object(metal_candidates, "evaluation_candidate", return_value=([], None))
                        if mode == "builtin" else nullcontext())
            # The engine receipt is the worker's only connection to the live
            # model. Replay it after unload so both models needn't fit at once.
            with patch.object(state, "read", return_value=receipt), patch.object(tasks, "user_dir", return_value=work), \
                    patch.object(TorchEngine, "_activate_measurement", observe), selector, rpc._load_lock():
                runner.run(eval_spec, job)
            results = json.loads((job / "results.json").read_text())
            rows[mode] = {"tokens": tokens, "selection": results["kernel_choice"],
                          "active": results["active_kernel_choice"], "rows": results["tasks"]["gdn-replay"]["n"]}
        assert rows["builtin"]["tokens"] and rows["builtin"]["tokens"] == rows["measured"]["tokens"]
        assert rows["measured"]["active"]["winner"] == gdn_decode.ID
        assert rows["measured"]["selection"]["winner"] == gdn_decode.ID
        assert rows["measured"]["selection"]["cached_decode_calls"] > 0
        return rows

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
        plain_bank = bank_geometry(dual.DUAL.current)
        expected_hooks = hooked_forward(dual.DUAL.current, held[0])
        expected_steer = steered_chat(dual.DUAL.current, held[0])[0]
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
                                    for prompt, left, (tokens, calls, _) in zip(held, expected, results)]
            packed_bank = bank_geometry(bundle)
            launch = plan(spec.repo, asdict(spec))
            report["memory"] = {"built_in": plain_bank, "packed": packed_bank, "resident_bytes": choice["resident_bytes"],
                                "aliased_bytes": choice["aliased_bytes"], "plan_bytes": launch["weights"]["parts"]["kernel"]}
            assert packed_bank["allocations"] == packed_bank["layers"] > 0
            assert packed_bank["projection_bytes"] == plain_bank["projection_bytes"] == choice["aliased_bytes"]
            assert choice["resident_bytes"] == packed_bank["fp32_gate_bytes"] == report["memory"]["plan_bytes"]
            assert first["memory"]["kernel_resident_bytes"] == choice["resident_bytes"]
            report["projection_export"] = projection_export(bundle)
            assert all(report["projection_export"].values())
            actual_hooks = hooked_forward(bundle, held[0])
            report["hook_exact"] = {site: all(torch.equal(a, b) for a, b in zip(expected_hooks[site], actual_hooks[site]))
                                    for site in SITES}
            tokens, calls, stats = steered_chat(bundle, held[0])
            report["steering"] = {"exact_tokens": tokens == expected_steer, "fused_calls": calls,
                                  "reused": stats.get("reused", 0)}
            assert all(report["hook_exact"].values())
            assert tokens == expected_steer and calls == 0 and report["steering"]["reused"] == 0
            report["block"] = block_checks(bundle, expected_block)
            del bundle
            _write(args.out, report)
            unload()
            with patch.object(metal_candidates, "_run", side_effect=AssertionError("Cached load remeasured kernels")):
                second = load("auto")["execution"]["kernel_choice"]
            report["reload"] = {"cached": second["cached"], "winner": second["winner"], "version": second["version"]}
            unload()
            report["salon"] = salon(first, held)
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
    if report["status"] == "measured":
        m = report["memory"]
        calls = report["salon"]["measured"]["selection"]["cached_decode_calls"]
        print(f"{m['aliased_bytes']:,} bank bytes reused · {m['resident_bytes']:,} extra bytes · "
              f"{len(report['hook_exact'])} exact hook sites · {calls} SALON fused calls")
    print(args.out)
    return int(report["status"] != "measured")


if __name__ == "__main__":
    raise SystemExit(main())
