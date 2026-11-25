"""Isolate two Qwen3 compile guards and test stock Torch 2.14 Dynamo persistence."""
from __future__ import annotations

from contextlib import ExitStack
from importlib.metadata import version
import json
import os
from pathlib import Path
import shutil
from statistics import median
import subprocess
import sys
import time
from unittest.mock import patch

import l4_driver_k3_setup as setup
from l4_driver_k3 import artifact_facts


ARMS = ("stock", "layout", "kwargs", "precompile-producer", "precompile-consumer")


def _tensor_facts(tensor):
    return {"shape": list(tensor.shape), "stride": list(tensor.stride())} if tensor is not None else None


def _kv_facts(cache):
    layer = cache.layers[0]
    return {name: _tensor_facts(getattr(layer, name, None)) for name in ("keys", "values")}


def _contiguous_kv(cache):
    copied = 0
    for layer in cache.layers:
        for name in ("keys", "values"):
            data = getattr(layer, name)
            if not data.is_contiguous():
                copied += data.numel() * data.element_size()
                setattr(layer, name, data.contiguous())
    return copied


class _ObserveForward:
    """Observe outside Dynamo; pass the real model's forward through unchanged."""

    def __init__(self, model, variant, length):
        self.model = model
        self.variant = variant
        self.length = length
        self.index = 0
        self.calls = []

    def __getattr__(self, name):
        return getattr(self.model, name)

    def __call__(self, **kw):
        cache = kw["past_key_values"]
        index = self.index
        self.index += 1
        if self.variant == "kwargs":
            # Qwen3 5.22.1 uses position_ids or the cache's length. Its SDPA
            # ignores cache_position in **kwargs, including for prefill.
            kw.pop("cache_position", None)
        sample = None
        if index < 3 or index == self.length - 1:
            sample = {"call": index, "input_shape": list(kw["input_ids"].shape),
                      "kwargs": sorted(kw), "cache_before": _kv_facts(cache)}
        result = self.model(**kw)
        if sample is not None:
            sample["cache_after_forward"] = _kv_facts(cache)
        if self.variant == "layout" and index == 0:
            sample["canonicalization_bytes"] = _contiguous_kv(cache)
            sample["cache_after_canonicalization"] = _kv_facts(cache)
        if sample is not None:
            self.calls.append(sample)
        return result


def _catalog(root):
    # Artifact names and hashes prove that the fresh consumer read the
    # producer's packages. Only this experiment's own outputs are copied.
    return {str(path.relative_to(root)): artifact_facts(path) for path in sorted(root.glob("*/entry"))
            if path.is_file() and not path.is_symlink()}


def _observed_capture(variant, capture, cuda, run, package_scope):
    original = cuda.replay_plain
    calls = []

    def probe(model, ids, **kw):
        observer = _ObserveForward(model, variant, kw["max_new_tokens"])
        package_scope["replay"] = len(calls)
        try:
            result = original(observer, ids, **kw)
        finally:
            package_scope["replay"] = None
        calls.append(observer.calls)
        return result

    with patch.object(cuda, "replay_plain", probe):
        result, rows = capture(cuda, run)
    for row, recorded in zip(rows, calls, strict=True):
        row["forward_calls"] = recorded
    return result, rows


def _worker(args):
    import torch
    from torch._dynamo import config as torch_config
    from bistro_local import paths
    from bistro_local.engine import compile_cache as cache, remote_worker as worker

    if torch.__version__.split("+")[0] != "2.14.1":
        raise ValueError("The guard study requires the receipt's Torch 2.14.1")
    variant = args.arm
    precompile = variant.startswith("precompile-")
    if torch_config.caching_precompile != precompile or torch_config.strict_precompile:
        raise ValueError("Unexpected Dynamo precompile configuration")
    root = cache.worker_root(paths.SETTINGS_DIR) / args.key
    dynamo_root = root / "inductor" / "dynamo"
    source = args.work.parent / "guards-precompile-producer" / "used-compiler-cache" / "inductor" / "dynamo"
    configure = worker._configure_compile_cache
    hydration = {}
    package_scope = {"replay": None}
    package_events = []

    def timed_package(name, target):
        def call(*args, **kwargs):
            phase = package_scope["replay"]
            started = time.perf_counter()
            try:
                return target(*args, **kwargs)
            finally:
                package_events.append({"operation": name, "replay": phase, "seconds": time.perf_counter() - started})

        return call

    def restore(spec, transfer_key):
        # The worker installs inference requirements before it configures caches.
        if version("transformers") != "5.22.1":
            raise ValueError("The guard study requires the receipt's Transformers 5.22.1")
        info = configure(spec, transfer_key)
        if variant == "precompile-consumer":
            expected = _catalog(source)
            if not expected or (dynamo_root.exists() and any(dynamo_root.iterdir())):
                raise ValueError("No isolated Dynamo seed available")
            began = time.perf_counter()
            shutil.copytree(source, dynamo_root, dirs_exist_ok=True)
            actual = _catalog(dynamo_root)
            if actual != expected:
                raise ValueError("Dynamo seed changed during transfer")
            hydration.update(seconds=time.perf_counter() - began, entries=actual)
        if precompile:
            from torch._dynamo.package import CompilePackage, DynamoCache

            hooks.enter_context(patch.object(DynamoCache, "load", timed_package("read", DynamoCache.load)))
            hooks.enter_context(patch.object(CompilePackage, "install", timed_package("install", CompilePackage.install)))
        return info

    capture = setup._capture_replays
    with ExitStack() as hooks:
        hooks.enter_context(patch.object(setup, "_capture_replays", lambda cuda, run:
                                        _observed_capture(variant, capture, cuda, run, package_scope)))
        hooks.enter_context(patch.object(worker, "_configure_compile_cache", restore))
        # All arms begin with the same disk-cache seed. The public API below
        # flushes packages to disk after measurement when precompile is enabled.
        args.arm = "disk"
        setup._worker(args)
    row = json.loads(args.out.read_text())
    row.update(phase=variant, dynamo_hydration=hydration)
    if precompile:
        from torch._dynamo.utils import counters

        row.update(dynamo_counters=dict(counters["dynamo_cache"]), dynamo_package_events=package_events)
        if variant == "precompile-producer":
            began = time.perf_counter()
            exported = {"seconds": None}
            try:
                saved = torch.compiler.save_cache_artifacts()
                exported["artifact_kinds"] = setup._info(saved[1]) if saved else None
            except (ValueError, RuntimeError, AttributeError, OSError) as exc:
                exported["error"] = f"{type(exc).__name__}: {exc}"
            exported["seconds"] = time.perf_counter() - began
            exported["entries"] = _catalog(dynamo_root)
            row["dynamo_export"] = exported
    args.out.write_text(json.dumps(row, indent=2, allow_nan=False))


def _compiler_frames(replay):
    return [row for row in replay["frames"] if row.get("frame_key") and not row.get("is_runtime")]


def _first_difference(left, right):
    if len(left) != len(right):
        return {"left_length": len(left), "right_length": len(right)}
    return next(({"index": i, "stock": old, "trial": new}
                 for i, (old, new) in enumerate(zip(left, right)) if old != new), None)


def _compare(arms):
    stock = arms["stock"]
    if "replays" not in stock:
        raise ValueError("Missing the stock reference")
    compared = {}
    stock_rate = median(r["metrics"]["decode_tok_s"] for r in stock["replays"][2:5])
    for name, row in arms.items():
        if "replays" not in row:
            compared[name] = {"outcome": row["status"]}
            continue
        replays = row["replays"]
        if (len(replays) < 5 or row["runtime"] != stock["runtime"]
                or replays[1]["prompt_ids"] != stock["replays"][1]["prompt_ids"]):
            raise ValueError(f"Request or runtime mismatch in {name}")
        frames = _compiler_frames(replays[1])
        differences = [_first_difference(a["token_ids"], b["token_ids"])
                       for a, b in zip(stock["replays"][:5], replays[:5], strict=True)]
        rates = [r["metrics"]["decode_tok_s"] for r in replays[2:5]]
        compared[name] = {
            "first_request_s": replays[1]["seconds"],
            "tracing_s": replays[1]["wall_seconds"]["dynamo_tracing"],
            "frames": len(frames), "guards": [f["recompile_reason"] for f in frames if f.get("recompile_reason")],
            "steady_decode_tok_s": median(rates), "steady_samples_tok_s": rates,
            "steady_decode_ratio_vs_stock": median(rates) / stock_rate,
            "matches_stock": all(d is None for d in differences), "differences_from_stock": differences,
        }
        if name == "precompile-consumer":
            outside = sum(event["seconds"] for event in row["dynamo_package_events"] if event["replay"] != 1)
            compensated = replays[1]["seconds"] + outside + row["dynamo_hydration"]["seconds"]
            compared[name].update(first_request_plus_precompile_load_s=compensated,
                                  matched_package_count=row["dynamo_counters"].get("dynamo_cache_hit", 0),
                                  package_errors=row["dynamo_counters"].get("dynamo_cache_error", 0))
    return compared


def vm(args):
    from bistro_local.engine import compile_cache as cache

    work = args.out.resolve().parent
    key = args.artifact_key
    report = {"revision": args.revision, "key": key, "arms": {}}
    root = Path(os.environ["BISTRO_CUDA_COMPILE_ROOT"]) / key
    try:
        if not cache.is_key(key) or root.exists():
            raise ValueError("The guard study requires a fresh worker cache root")
        seed = work / setup.DISK_ARCHIVE
        if cache.manifest(seed)["key"] != key:
            raise ValueError("Wrong disk archive for this runtime")
        report["disk_seed"] = artifact_facts(seed)
        for arm in ARMS:
            arms = report["arms"]
            if arm == "precompile-consumer" and not arms["precompile-producer"].get("dynamo_export", {}).get("entries"):
                arms[arm] = {"status": "no_precompile_entries"}
                continue
            stage = work / f"guards-{arm}"
            stage.mkdir()
            dest, log_path = stage / "arm.json", stage / "arm.log"
            env = dict(os.environ, BISTRO_SETTINGS_DIR=str(stage / "settings"), CUDA_CACHE_PATH=str(stage / "cuda-jit"),
                       TORCH_EXTENSIONS_DIR=str(stage / "extensions"),
                       TORCH_CACHING_PRECOMPILE="1" if arm.startswith("precompile-") else "0", TORCH_STRICT_PRECOMPILE="0")
            print(f"Compile guards · starting {arm}", flush=True)
            with log_path.open("w") as log:
                try:
                    subprocess.run([sys.executable, "-B", __file__, "--arm", arm, "--revision", args.revision,
                                    "--key", key, "--work", str(stage), "--out", str(dest)],
                                   env=env, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=310)
                    row = json.loads(dest.read_text())
                except (subprocess.SubprocessError, OSError, ValueError) as exc:
                    row = {"status": "error", "error": f"{type(exc).__name__}: {exc}"}
                arms[arm] = row
            if root.exists():
                root.rename(stage / "used-compiler-cache")
            with log_path.open("rb") as log:
                log.seek(max(0, log_path.stat().st_size - 4500))
                row["log_tail"] = log.read().decode(errors="replace")
            if arm == "stock" and "replays" not in row:
                raise RuntimeError(row["log_tail"] or row["error"])
            if "replays" in row:
                print(f"Compile guards · {arm} · {row['replays'][1]['seconds']:.1f}s", flush=True)
            else:
                print(f"Compile guards · {arm} · {row['status']}", flush=True)
            args.out.write_text(json.dumps(report, indent=2, allow_nan=False))
        report.update(status="measured", comparison=_compare(report["arms"]))
    except Exception as exc:
        report.update(status="error", error=f"{type(exc).__name__}: {exc}")
        print(report["error"], flush=True)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False))
    return int(report["status"] != "measured")


def dry_run():
    from types import SimpleNamespace
    import torch
    from transformers import Qwen3Config, Qwen3ForCausalLM
    from bistro_local import cuda_candidates as cuda

    # Replay the observed storage transition and prove conversion moves only
    # layout, leaving values and later concatenation exact.
    transposed = torch.arange(23 * 8 * 128).reshape(1, 23, 8, 128).transpose(1, 2)
    layer = SimpleNamespace(keys=transposed, values=transposed)
    cache = SimpleNamespace(layers=[layer])
    assert _kv_facts(cache)["keys"]["stride"][1] == 128
    one = torch.zeros_like(layer.keys[:, :, :1, :])
    grown = torch.cat((transposed, one), dim=2)
    assert grown.stride(1) == 3072
    assert _contiguous_kv(cache) == 2 * transposed.numel() * transposed.element_size()
    assert layer.keys.stride(1) == 2944 and torch.equal(layer.keys, transposed)
    assert torch.equal(torch.cat((layer.keys, one), dim=2), grown)

    torch.manual_seed(17)
    config = Qwen3Config(vocab_size=128, hidden_size=64, num_hidden_layers=1, num_attention_heads=4,
                         num_key_value_heads=2, head_dim=16, intermediate_size=96)
    config._attn_implementation = "sdpa"
    model = Qwen3ForCausalLM(config).eval()
    ids = torch.tensor([[1, 4, 9, 6]])
    plain = cuda.replay_plain(model, ids, max_new_tokens=5)
    for mode in ("stock", "layout", "kwargs"):
        proxy = _ObserveForward(model, mode, 5)
        trial = cuda.replay_plain(proxy, ids, max_new_tokens=5)
        assert torch.equal(trial.tokens, plain.tokens) and torch.equal(trial.outputs, plain.outputs)
        if mode == "kwargs":
            assert proxy.calls[0]["kwargs"] == proxy.calls[1]["kwargs"]
        elif mode == "stock":
            assert set(proxy.calls[0]["kwargs"]) - set(proxy.calls[1]["kwargs"]) == {"cache_position"}
    model.forward = torch.compile(model.forward, backend="eager", dynamic=True)
    trial, rows = _observed_capture("kwargs", setup._capture_replays, cuda,
                                    lambda: cuda.replay_plain(model, ids, max_new_tokens=5), {"replay": None})
    assert torch.equal(trial.tokens, plain.tokens)
    observed = rows[0]["forward_calls"]
    assert observed[0]["kwargs"] == observed[1]["kwargs"] and _compiler_frames(rows[0])
    return {"status": "dry_ok", "model": "Qwen3 CPU fixture", "synthetic_stride": [128, 2944, 3072],
            "same_tokens_and_logits": True}


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=ARMS, required=True)
    for argument in ("revision", "key"):
        parser.add_argument(f"--{argument}", required=True)
    for argument in ("work", "out"):
        parser.add_argument(f"--{argument}", required=True, type=Path)
    _worker(parser.parse_args())
