"""Paired KV quality and synchronized throughput on one loaded checkpoint.

Run on the intended hardware with the local Bistro venv. Each invocation
makes an isolated cache, loads once through engine.load, and removes its files
on exit. Run once on each of the GQA and hybrid/sliding checkpoints.
"""
from __future__ import annotations

import argparse
from contextlib import nullcontext
import json
import math
import os
import platform
from pathlib import Path
import tempfile
import time

import numpy as np


PROMPTS = (
    "Write a short explanation of how a reference counting file system stores a new block.",
    "A gardener planted peas in rows of seven. Explain what changes when two rows are removed.",
    "Translate this instruction into French. Keep the unit and number intact: measure four meters.",
)


def options():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--backend", required=True, choices=["mlx", "torch-cpu", "torch-mps", "torch-cuda"])
    cli.add_argument("--model", required=True, help="A public, pinned fixture or an existing local checkpoint")
    cli.add_argument("--revision", default="")
    cli.add_argument("--precision", default="keep", choices=("keep", "fp16", "fp32", "bf16"))
    cli.add_argument("--corpus", type=Path, help="Optional local WikiText-2 raw test text")
    cli.add_argument("--format", action="append", dest="formats", help="Repeat a registry ID to select a subset")
    cli.add_argument("--length", nargs="+", type=int, default=[4096, 32768])
    cli.add_argument("--decodes", type=int, default=16)
    cli.add_argument("--repeats", type=int, default=2)
    cli.add_argument("--ppl-tokens", type=int, default=768)
    cli.add_argument("--boundary-layers", type=int, default=2,
                     help="Number of first and last KV-carrying layers to protect")
    cli.add_argument("--tiers", action="store_true", help="Also run exact SSD spill and a changing-prefix trace")
    return cli.parse_args()


def corpus(path):
    if path:
        return path.read_text(encoding="utf-8")
    from huggingface_hub import hf_hub_download
    from pyarrow.parquet import ParquetFile

    file = hf_hub_download("Salesforce/wikitext", "wikitext-2-raw-v1/test-00000-of-00001.parquet",
                           repo_type="dataset", revision="b08601e", token=False)
    batch = next(ParquetFile(file).iter_batches(batch_size=200, columns=["text"]))
    return "\n".join(batch.column(0).to_pylist())


def consume(events):
    while True:
        try:
            next(events)
        except StopIteration as end:
            return end.value


def saved_platform(backend):
    from importlib import metadata
    names = ("torch", "transformers") if backend.startswith("torch") else ("mlx", "mlx-lm")
    return {name: metadata.version(name) for name in names}


def engine_fns(bundle, backend, boundary):
    model = bundle.model
    if backend == "mlx":
        import mlx.core as mx
        from mlx_lm.models.cache import make_prompt_cache
        from bistro_local.engine.mlx_cache import build

        def new(fmt, resident_tokens=None, prefix=False):
            return build(model, make_prompt_cache(model), dict(backend=backend, format=fmt, start=0, reuse=prefix,
                         boundary_layers=boundary, group=64, window=0, resident_tokens=resident_tokens,
                         cold_gb=1 if prefix else 0))

        def forward(ids, cache, all_logits=False):
            out = model(mx.array(ids)[None], cache=cache)[0]
            out = out if all_logits else out[-1:]
            mx.eval(out, [layer.state for layer in cache])
            return np.array(out.astype(mx.float32))

        def close(cache):
            disks = [layer.disk for layer in cache if getattr(layer, "disk", None)]
            for disk in disks:
                disk.close()
            return dict(kv_ssd_read_bytes=sum(d.read for d in disks), kv_ssd_written_bytes=sum(d.written for d in disks))

        return new, forward, mx.synchronize, mx.get_peak_memory, mx.reset_peak_memory, close, nullcontext
    import torch
    from bistro_local.engine.torch_cache import build, close

    dev = next(model.parameters()).device
    synchronize = torch.cuda.synchronize if dev.type == "cuda" else torch.mps.synchronize if dev.type == "mps" else lambda: None
    used = torch.cuda.max_memory_allocated if dev.type == "cuda" else torch.mps.current_allocated_memory if dev.type == "mps" else lambda: None
    reset = torch.cuda.reset_peak_memory_stats if dev.type == "cuda" else lambda: None

    def new(fmt, resident_tokens=None):
        return build(bundle, dict(format=fmt, start=0, group=64, window=0, boundary_layers=boundary,
                                  disk=resident_tokens is not None, resident_tokens=resident_tokens),
                     pages=resident_tokens is not None)

    def forward(ids, cache, all_logits=False):
        model_kwargs = dict(input_ids=torch.tensor([ids], device=dev), past_key_values=cache, use_cache=True)
        if "logits_to_keep" in __import__("inspect").signature(model.forward).parameters:
            model_kwargs["logits_to_keep"] = 0 if all_logits else 1
        output = model(**model_kwargs).logits[0]
        return (output if all_logits else output[-1:]).float().cpu().numpy()

    return new, forward, synchronize, used, reset, close, torch.inference_mode


def prefill(ids, forward, cache, step=512):
    for i in range(0, len(ids), step):
        last = forward(ids[i:i + step], cache)
    return last


def throughput(ids, fmt, decodes, fns, resident_tokens=None):
    new, forward, sync, used, reset, close, _ = fns
    cache = new(fmt, resident_tokens)
    try:
        reset()
        sync()
        t0 = time.perf_counter()
        logits = prefill(ids, forward, cache)
        sync()
        prefill_s = time.perf_counter() - t0
        start = time.perf_counter()
        greedy = []
        for _ in range(decodes):
            token = int(logits[-1].argmax())
            greedy.append(token)
            logits = forward([token], cache)
        sync()
        decode_s = time.perf_counter() - start
        layers = getattr(cache, "layers", None)
        if layers is None:
            payload = sum(int(getattr(layer, "nbytes", 0)) for layer in cache)
        else:
            payload = sum(t.numel() * t.element_size() for layer in layers for page in getattr(layer, "pages", ())
                          for t in (page.arrays or {}).values())
        metric = dict(packed_page_ram_bytes=payload, prefill_s=prefill_s, prefill_tok_s=len(ids) / prefill_s, decode_s=decode_s,
                      decode_tok_s=decodes / decode_s, memory_sample_bytes=used(), tokens=greedy)
    finally:
        disk = close(cache)
    return metric | disk


def log_probs(logits):
    logits = logits.astype(np.float64)
    centered = logits - logits.max(axis=-1, keepdims=True)
    return centered - np.log(np.exp(centered).sum(axis=-1, keepdims=True))


def quality(bundle, ids, fmt, fns):
    new, forward, _, _, _, close, _ = fns
    cache = new(fmt)
    losses = []
    try:
        for i in range(0, len(ids) - 1, 128):
            end = min(i + 128, len(ids) - 1)
            lp = log_probs(forward(ids[i:end], cache, all_logits=True))
            losses.extend((-lp[np.arange(end - i), ids[i + 1:end + 1]]).tolist())
    finally:
        close(cache)
    outputs = []
    for prompt in PROMPTS:
        tokens = bundle.tokenizer.encode(prompt)
        short = new(fmt)
        try:
            outputs.append(log_probs(forward(tokens, short, all_logits=True)[-8:]))
        finally:
            close(short)
    return outputs, np.asarray(losses)


def quality_row(base, sample):
    p0, loss0 = base
    p, loss = sample
    kl = np.concatenate([np.sum(np.exp(a) * (a - b), axis=-1) for a, b in zip(p0, p)])
    same = np.concatenate([a.argmax(axis=-1) == b.argmax(axis=-1) for a, b in zip(p0, p)])
    delta = loss - loss0
    segments = [x.mean() for x in np.array_split(delta, min(24, len(delta)))]
    rng = np.random.default_rng(42)
    ci = np.quantile(rng.choice(segments, (3000, len(segments)), replace=True).mean(axis=1), [.025, .975]).tolist()
    return dict(kl_nats=float(kl.mean()), kl_p95_nats=float(np.quantile(kl, .95)), kl_positions=len(kl),
                greedy_agreement=float(same.mean()), ppl=math.exp(loss.mean()), ppl_reference=math.exp(loss0.mean()),
                ppl_delta=math.exp(loss.mean()) - math.exp(loss0.mean()), nll_delta_nats=float(delta.mean()),
                paired_segment_nll_ci=ci, ppl_tokens=len(loss))


def trace(bundle, ids, fns):
    from bistro_local.engine.torch_cache import acquire, close, save
    import torch

    old = bundle._engine_kv
    bundle._engine_kv = dict(old, format="full", reuse=True, cold_gb=1, start=0, boundary_layers=0)
    records = []
    try:
        cold = ids[:4096]
        changed = cold[:-96] + cold[-96:][::-1]
        for label, tokens in (("cold", changed), ("different branch", cold), ("warm", changed)):
            kw = dict(max_new_tokens=1, do_sample=False)
            t0 = time.perf_counter()
            reused = acquire(bundle, tokens, None, kw)
            cache = kw["past_key_values"]
            try:
                result = bundle.model.generate(torch.tensor([tokens], device=next(bundle.model.parameters()).device), **kw)
                fns[2]()
                elapsed = time.perf_counter() - t0
                records.append(dict(turn=label, ttft_s=elapsed, reused_tokens=reused,
                                    uncached_prefill_tok_s=(len(tokens) - reused) / elapsed))
                save(bundle, tokens, result, 0)
            finally:
                close(cache)
    finally:
        bundle._engine_kv = old
    return records


def mlx_trace(ids, fns):
    from bistro_local.kv_tiers import KVTiers

    new, forward, sync, _, _, close, _ = fns
    store = KVTiers()
    store.hot_cap = 0
    recent = ids[:4096]
    shifted = recent[:-96] + recent[-96:][::-1]
    results = []
    for name, tokens in (("cold", shifted), ("different branch", recent), ("warm", shifted)):
        start = time.perf_counter()
        cache, reused, tier = store.fetch("mlx-bench", tokens)
        if cache is None:
            cache = new("full", prefix=True)
        try:
            _ = prefill(tokens[reused:], forward, cache)
            sync()
            elapsed = time.perf_counter() - start
            results.append(dict(turn=name, ttft_s=elapsed, reused_tokens=reused, tier=tier,
                                uncached_prefill_tok_s=(len(tokens) - reused) / elapsed))
            store.insert("mlx-bench", tokens, cache)
        finally:
            close(cache)
    return results


def run(args):
    from bistro_local import kv_formats
    from bistro_local.dual import DUAL
    from bistro_local.engine.rpc import load, unload

    spec = dict(repo=args.model, backend=args.backend, revision=args.revision, precision=args.precision, kv={"format": "full"})
    receipt = consume(load(spec))
    bundle = DUAL.current
    if receipt["backend"] != args.backend:
        consume(unload())
        raise RuntimeError(f"Requested {args.backend}, loaded {receipt['backend']}")
    print(json.dumps(dict(model=args.model, revision=args.revision, backend=args.backend,
                          versions=saved_platform(args.backend), platform=platform.platform(), loaded_precision=receipt["precision"],
                          boundary_layers=args.boundary_layers), ensure_ascii=False),
          flush=True)
    formats = list(dict.fromkeys(["full", *(args.formats or [f.id for f in kv_formats.formats(args.backend)])]))
    try:
        document = corpus(args.corpus)
        ids = bundle.tokenizer.encode(document, verbose=False)
        if len(ids) <= args.ppl_tokens:
            raise ValueError("The selected corpus slice is too short")
    except BaseException:
        consume(unload())
        raise
    fns = engine_fns(bundle, args.backend, args.boundary_layers)
    prefix = (ids * (1 + max(args.length) // len(ids)))[:max(args.length)]

    def benchmark():
        with fns[-1]():
            reference = quality(bundle, ids[:args.ppl_tokens + 1], "full", fns)
            reference_decode = {}
            for fmt in formats:
                try:
                    fmt_quality = reference if fmt == "full" else quality(bundle, ids[:args.ppl_tokens + 1], fmt, fns)
                    print(json.dumps(dict(format=fmt, quality=quality_row(reference, fmt_quality))), flush=True)
                    throughput(prefix[:256], fmt, 2, fns)
                    for n in args.length:
                        for trial in range(args.repeats):
                            data = throughput(prefix[:n], fmt, args.decodes, fns)
                            if fmt == "full":
                                previous = reference_decode.setdefault(n, data["tokens"])
                                assert previous == data["tokens"]
                            print(json.dumps(dict(format=fmt, length=n, trial=trial, **data)), flush=True)
                except (RuntimeError, ValueError, NotImplementedError, ImportError) as exc:
                    print(json.dumps(dict(format=fmt, error=f"{type(exc).__name__}: {exc}")), flush=True)
            if args.tiers:
                for ratio in (.25, .50, .90):
                    for n in args.length:
                        data = throughput(prefix[:n], "full", args.decodes, fns, int(n * (1 - ratio)))
                        assert data["tokens"] == reference_decode[n], (n, ratio)
                        if not data.get("kv_ssd_written_bytes"):
                            raise AssertionError("The spill fixture did not write SSD pages")
                        print(json.dumps(dict(spill_target_fraction=ratio, length=n, **data)), flush=True)
                reuse_trace = trace(bundle, prefix, fns) if args.backend.startswith("torch") else mlx_trace(prefix, fns)
                print(json.dumps(dict(prefix_trace=reuse_trace)), flush=True)

    try:
        if args.backend == "mlx":
            from bistro_local.mlx_engine import on_mlx
            on_mlx(benchmark)
        else:
            benchmark()
    finally:
        consume(unload())


if __name__ == "__main__":
    args = options()
    with tempfile.TemporaryDirectory(prefix="bistro-sol4-bench-") as tmp:
        os.environ.update(BISTRO_SETTINGS_DIR=tmp, BISTRO_LOCAL_ROOT=tmp + "/data", BISTRO_FAST_DIR=tmp + "/fast",
                          HF_HUB_CACHE=tmp + "/hub", HF_DATASETS_CACHE=tmp + "/datasets",
                          BISTRO_LLAMACPP_PORT="7888")
        run(args)
