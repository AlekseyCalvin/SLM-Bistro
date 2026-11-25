"""Trace the app's native chat and seed each candidate's own compiler cache."""
from __future__ import annotations

from contextlib import ExitStack
from dataclasses import asdict
from functools import wraps
from importlib.metadata import version
import io
import json
import os
from pathlib import Path
import shutil
from statistics import median
import subprocess
import sys
import threading
import time
from unittest.mock import patch

from l4_driver_k3 import NEW_TOKENS, REPO, artifact_facts
from l4_driver_k3_setup import DISK_ARCHIVE, capture_compiler
from l4_driver_h2 import SHORT_PROMPT


CANDIDATES = ("layout", "inputs")


def _tensor_facts(value):
    if value is None:
        return None
    return {"shape": list(value.shape), "stride": list(value.stride()), "inference": value.is_inference()}


def _cache_facts(cache):
    layers = getattr(cache, "layers", ())
    if not layers:
        return {}
    return {name: _tensor_facts(getattr(layers[0], name, None)) for name in ("keys", "values")}


def _cache_update(original):
    def update(layer, *args, **kwargs):
        fresh = not layer.is_initialized
        keys, values = original(layer, *args, **kwargs)
        if fresh:
            # Preserve the prefill SDPA's operands. Only the stored cache
            # handed to the next forward needs the decode layout.
            layer.keys, layer.values = keys.contiguous(), values.contiguous()
        return keys, values

    return update


def _inference_inputs(kw):
    import torch

    for name in ("input_ids", "attention_mask", "position_ids"):
        tensor = kw.get(name)
        if isinstance(tensor, torch.Tensor) and not tensor.is_inference():
            kw[name] = tensor.clone(memory_format=torch.contiguous_format)


def _chat(model, variant, max_new=NEW_TOKENS):
    import torch
    from transformers.cache_utils import DynamicLayer
    from bistro_local.engine import remote_worker
    from bistro_local.engine.settings import GenSettings

    generate = model.generate
    records = []
    calls = []

    @wraps(generate)
    def measured_generate(**kw):
        forward = model.forward
        forward_count = 0
        prompt = kw["input_ids"][0].tolist()
        if variant == "inputs":
            if not torch.is_inference_mode_enabled():
                raise RuntimeError("The actual chat generation thread should be in inference mode")
            _inference_inputs(kw)

        @wraps(forward)
        def observed_forward(*args, **kwargs):
            nonlocal forward_count
            call = None
            if forward_count < 3:
                tensors = {name: _tensor_facts(kwargs.get(name)) for name in ("input_ids", "attention_mask", "position_ids")}
                call = dict(index=forward_count, names=sorted(kwargs), tensors=tensors,
                            cache_before=_cache_facts(kwargs.get("past_key_values")))
            forward_count += 1
            result = forward(*args, **kwargs)
            if call is not None:
                call["cache_after"] = _cache_facts(kwargs.get("past_key_values"))
                calls.append(call)
            return result

        with ExitStack() as observations:
            observations.enter_context(patch.object(model, "forward", observed_forward))
            if variant == "layout":
                observations.enter_context(patch.object(DynamicLayer, "update", _cache_update(DynamicLayer.update)))
            result, compiler = capture_compiler(lambda: generate(**kw))
        sequences = result.sequences if hasattr(result, "sequences") else result
        tokens = sequences[0, len(prompt):].tolist()
        records.append(dict(prompt_ids=prompt, token_ids=tokens, forward_calls=calls, **compiler))
        return result

    settings = GenSettings(temperature=0, ignore_eos=True, max_new_tokens=max_new, reasoning="off")
    request = {"name": "generate", "payload": {"messages": [{"role": "user", "content": SHORT_PROMPT}],
                                               "settings": asdict(settings)}}
    with io.StringIO() as stream, patch.object(model, "generate", measured_generate):
        remote_worker._request(request, stream, threading.Event())
        events = [json.loads(line) for line in stream.getvalue().splitlines()]
    stats, = (row["value"] for row in events if row["event"] == "stats")
    if len(records) != 1 or stats["completion_tokens"] != max_new:
        raise ValueError("The normal chat route did not return one complete fixed-length request")
    observation = records[0]
    if len(observation["token_ids"]) != max_new or len(observation["forward_calls"]) < 2 or not observation["prompt_ids"]:
        raise ValueError("The real forward or final token stream was not observed")
    return dict(observation, chat=stats, compile_mode=getattr(model, "_bistro_compiled", "off"))


def _candidate_evidence(request):
    guards = "\n".join(request["recompiles"])
    before, after = request["forward_calls"][:2]
    dispatch = [name for name, first in before["tensors"].items()
                if first and after["tensors"][name] and not first["inference"] and after["tensors"][name]["inference"]]
    candidates = {}
    if "stride mismatch" in guards and "past_key_values" in guards:
        candidates["layout"] = "A cache tensor's stride changed across generation"
    if dispatch:
        candidates["inputs"] = f"Initial chat tensors change dispatch key set across forwards: {', '.join(dispatch)}"
    return candidates


def _load(args):
    from bistro_local import dual, paths
    from bistro_local.engine import compile_cache, remote_worker
    from bistro_local.engine.rpc import LoadSpec

    stock_carried = args.phase == "as-shipped"
    root = compile_cache.worker_root(paths.SETTINGS_DIR) / args.key
    incoming = args.work / f"compile-in-{args.key}.tgz"
    spec = asdict(LoadSpec(REPO, backend="torch-cuda", revision=args.revision, precision="bf16", context=1024,
                          compile=True, attention="sdpa", kv={"format": "full", "reuse": False, "disk": False}))
    if args.archive:
        shutil.copyfile(args.archive, incoming)
        spec["_compile_cache_import"] = args.key
    initial = None
    configure = remote_worker._configure_compile_cache

    def observe_cache(load_spec, transfer):
        nonlocal initial
        info = configure(load_spec, transfer)
        if version("transformers") != "5.22.1":
            raise ValueError("Comparing the prior receipts requires Transformers 5.22.1")
        initial = compile_cache.allocated_bytes(root)
        if not info or info["key"] != args.key or bool(args.archive) != info["carried"] or bool(initial) != bool(args.archive):
            raise ValueError("Unexpected disk-cache hydration")
        return info

    # For the first row preserve the shipped load probe. In self-seeded arms
    # let the native chat request own the first compiled invocation instead.
    with io.StringIO() as stream, ExitStack() as hooks:
        hooks.enter_context(patch.object(remote_worker, "_configure_compile_cache", observe_cache))
        if not stock_carried:
            hooks.enter_context(patch.object(remote_worker, "_measure_cuda_compile",
                                             lambda *_: {"status": "deferred_to_chat"}))
        remote_worker._request({"name": "load", "payload": spec}, stream, threading.Event())
        receipt = json.loads(stream.getvalue().splitlines()[-1])["value"]
    if not receipt["loaded"] or receipt["execution"]["compile"] != "inductor":
        raise ValueError("The app failed to arm Compile")
    if stock_carried and receipt["execution"]["compile_measurement"]["status"] != "measured":
        raise ValueError("The shipped load probe did not complete")
    return dual.DUAL.current.model, receipt, root, initial


def _worker(args):
    import torch
    from bistro_local import cuda_candidates
    from bistro_local.engine import compile_cache

    if ("L4" not in torch.cuda.get_device_name() or torch.cuda.get_device_capability() != (8, 9)
            or torch.__version__.split("+")[0] != "2.14.1"
            or compile_cache.worker_key(REPO, args.revision, "inductor") != args.key):
        raise ValueError("Expected the pinned Torch 2.14.1 L4 runtime")
    model, load, root, before = _load(args)
    runs = []
    for repeat in range(2 if args.phase == "as-shipped" else 4):
        run = _chat(model, args.variant)
        if run["compile_mode"] != "inductor":
            raise ValueError("Chat fell back from Compile during the measured request")
        runs.append(run)
    receipt = {"variant": args.variant, "phase": args.phase, "load": load, "runs": runs,
               "versions": cuda_candidates.cuda_environment(model)["versions"],
               "cache_before_allocated_bytes": before, "cache_after_allocated_bytes": compile_cache.allocated_bytes(root)}
    if args.phase == "cold":
        archived = compile_cache.pack(root, args.work / DISK_ARCHIVE, args.key)
        if not archived:
            raise ValueError("The cold arm produced no compiler files")
        receipt["export"] = archived
    if args.phase == "warm":
        receipt["import"] = artifact_facts(args.archive)
        if args.variant == "stock":
            with patch.object(model, "forward", model._bistro_eager_forward), patch.object(model, "_bistro_compiled", "off"):
                receipt["eager_chat"] = _chat(model, "stock")
    args.out.write_text(json.dumps(receipt, indent=2, allow_nan=False))


def _summary(row, reference):
    first, *steady = row["runs"]
    stats = first["chat"]
    counts = [sum(bool(f.get("frame_key")) and not f.get("is_runtime") for f in run["frames"])
              for run in row["runs"]]
    rates = [run["chat"]["tps"] for run in steady]
    if first["prompt_ids"] != reference["prompt_ids"]:
        raise ValueError("The experiment changed the rendered chat prompt")
    departures = [next((i for i, (a, b) in enumerate(zip(run["token_ids"], reference["token_ids"])) if a != b), None)
                  for run in row["runs"]]
    return {"first_request_s": stats["total_s"], "first_ttft_s": stats["ttft"],
            "first_tracing_s": first["wall_seconds"]["dynamo_tracing"], "frames_per_request": counts,
            "first_guards": list(first["recompiles"]), "steady_decode_tok_s": median(rates),
            "steady_samples_tok_s": rates, "matches_stock": all(i is None for i in departures),
            "first_departure_by_request": departures}


def vm(args):
    from bistro_local.engine import compile_cache

    work = args.out.resolve().parent
    key = args.artifact_key
    root = Path(os.environ["BISTRO_CUDA_COMPILE_ROOT"]) / key
    deadline = float(os.environ["K3_DEADLINE"])
    seed = work / DISK_ARCHIVE
    report = {"revision": args.revision, "key": key, "arms": {}}

    def arm(variant, phase, archive=None):
        name = f"{variant}-{phase}"
        stage = work / f"chat-{name}"
        stage.mkdir()
        dest, log_path = stage / "arm.json", stage / "arm.log"
        env = dict(os.environ, BISTRO_SETTINGS_DIR=str(stage / "settings"), CUDA_CACHE_PATH=str(stage / "cuda-jit"),
                   TORCH_EXTENSIONS_DIR=str(stage / "extensions"), TORCH_CACHING_PRECOMPILE="0",
                   TORCH_STRICT_PRECOMPILE="0")
        argv = [sys.executable, "-B", __file__, "--variant", variant, "--phase", phase,
                "--key", key, "--revision", args.revision, "--work", str(stage), "--out", str(dest)]
        if archive:
            argv.extend(["--archive", str(archive)])
        timeout = min(380, deadline - time.time() - 100)
        print(f"Compile chat · starting {name}", flush=True)
        if timeout < 25:
            raise TimeoutError(f"Insufficient time for {name} within the assignment")
        try:
            with log_path.open("w") as log:
                subprocess.run(argv, env=env, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=timeout)
            row = json.loads(dest.read_text())
        except (OSError, ValueError, subprocess.SubprocessError) as exc:
            with log_path.open("rb") as log:
                log.seek(max(0, log_path.stat().st_size - 4300))
                report["arms"][name] = {"status": "error", "error": str(exc), "log_tail": log.read().decode(errors="replace")}
            raise
        finally:
            if root.exists():
                root.rename(stage / "used-compiler-cache")
        report["arms"][name] = row
        args.out.write_text(json.dumps(report, indent=2, allow_nan=False))
        print(f"Compile chat · {name} · {row['runs'][0]['chat']['total_s']:.1f}s", flush=True)
        return row, stage / DISK_ARCHIVE

    def paired(variant):
        cold, archive = arm(variant, "cold")
        warm, _ = arm(variant, "warm", archive)
        if any(warm["import"][f] != cold["export"][f] for f in ("archive_bytes", "sha256")):
            raise ValueError(f"{variant} warm arm loaded another seed")
        return cold, warm

    try:
        if not compile_cache.is_key(key) or root.exists() or compile_cache.manifest(seed)["key"] != key:
            raise ValueError("Expected an empty compiler cache root and the prior keyed archive")
        report["shipped_disk_seed"] = artifact_facts(seed)
        shipped, _ = arm("stock", "as-shipped", seed)
        cold, warm = paired("stock")
        scheduled = report["candidate_evidence"] = _candidate_evidence(cold["runs"][0])
        errors = {}
        for variant in CANDIDATES:
            if variant in scheduled:
                try:
                    paired(variant)
                except (OSError, ValueError, subprocess.SubprocessError) as exc:
                    errors[variant] = f"{type(exc).__name__}: {exc}"
        reference = warm["runs"][0]
        report["comparison"] = {name: _summary(row, reference) for name, row in report["arms"].items() if "runs" in row}
        report["load_probe_comparison"] = {
            "shipped_probe": shipped["load"]["execution"]["compile_measurement"],
            "shipped_chat": report["comparison"]["stock-as-shipped"],
            "chat_probe_with_chat_seed": report["comparison"]["stock-warm"],
            "eager_chat_decode_tok_s": warm["eager_chat"]["chat"]["tps"],
            "eager_chat_tokens_match": warm["eager_chat"]["token_ids"] == reference["token_ids"],
        }
        report.update(status="partial" if errors else "measured", candidate_errors=errors)
    except Exception as exc:
        report.update(status="error", error=f"{type(exc).__name__}: {exc}")
        print(report["error"], flush=True)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False))
    return int(report["status"] != "measured")


def dry_run():
    from types import SimpleNamespace
    import torch
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from transformers import PreTrainedTokenizerFast, Qwen3Config, Qwen3ForCausalLM
    from bistro_local.engine import generate
    from bistro_local.engine.execution import KVSettings

    # On the candidate's cache boundary the original prefill attention
    # operands still alias their original data, while stored K/V are contiguous.
    projected = torch.arange(6 * 2 * 16).reshape(1, 6, 2, 16).transpose(1, 2)
    layer = SimpleNamespace(is_initialized=False)
    operands = _cache_update(lambda *_: (projected, projected))(layer)
    assert operands[0] is projected and layer.keys.is_contiguous() and layer.values.is_contiguous()
    assert torch.equal(layer.keys, projected)

    torch.manual_seed(17)
    config = Qwen3Config(vocab_size=128, hidden_size=64, num_hidden_layers=1, num_attention_heads=4,
                         num_key_value_heads=2, head_dim=16, intermediate_size=96)
    config._attn_implementation = "sdpa"
    model = Qwen3ForCausalLM(config).eval()
    words = ["[PAD]", "[UNK]", "Explain", "why", "the", "sky", "is", "blue", "in", "three", "sentences", "."]
    vocab = {word: i for i, word in enumerate(words)}
    vocab.update({str(i): i for i in range(len(vocab), 128)})
    encoder = Tokenizer(WordLevel(vocab, unk_token="[UNK]"))
    encoder.pre_tokenizer = Whitespace()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=encoder, unk_token="[UNK]", pad_token="[PAD]")
    tokenizer.chat_template = "{% for m in messages %}{{ m.content }}{% endfor %}"
    kv = KVSettings(format="full", reuse=False, disk=False).describe()
    bundle = SimpleNamespace(model=model, tokenizer=tokenizer, config=config, repo_id="fixture/qwen3",
                             runtime="torch · cpu", _engine_context=64, _engine_kv=kv)
    model.forward = torch.compile(model.forward, backend="eager", dynamic=True)
    with patch.object(generate, "_bundle", return_value=bundle):
        stock, layout, inputs = (_chat(model, variant, max_new=5) for variant in ("stock", *CANDIDATES))
    assert stock["token_ids"] == layout["token_ids"] == inputs["token_ids"]
    for call in stock["forward_calls"][:2]:
        assert call["tensors"]["input_ids"]["inference"] and call["tensors"]["attention_mask"] is None
    ordinary = torch.ones((1, 4), dtype=torch.long)
    with torch.inference_mode():
        payload = {"attention_mask": ordinary, "input_ids": ordinary.clone()}
        original_ids = payload["input_ids"]
        _inference_inputs(payload)
        assert payload["input_ids"] is original_ids and payload["attention_mask"].is_inference()
        assert torch.equal(payload["attention_mask"], ordinary)
    assert stock["frames"] and stock["chat"]["completion_tokens"] == 5
    return {"status": "dry_ok", "route": "remote_worker generate", "token_exact": True,
            "stock_candidates": _candidate_evidence(stock),
            "stock_frames": sum(bool(row.get("frame_key")) for row in stock["frames"])}


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", choices=("stock", *CANDIDATES), required=True)
    parser.add_argument("--phase", choices=("as-shipped", "cold", "warm"), required=True)
    for key in ("key", "revision"):
        parser.add_argument(f"--{key}", required=True)
    for path in ("work", "out"):
        parser.add_argument(f"--{path}", type=Path, required=True)
    parser.add_argument("--archive", type=Path)
    _worker(parser.parse_args())
