"""Interleave stock MLX-LM, upstream DFlash, and Bistro's actual decode job.

Use the same cached snapshots and full KV. This script owns the GPU lock and
does not write automatic-selection verdicts.
"""
from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
from queue import Queue
import re
import subprocess
from threading import Event, Thread
import time
from unittest.mock import patch

from mlx_dflash import PROMPT, TARGET
from p1_matrix import lock


ARMS = ("stock", "upstream", "bistro-plain", "bistro-dflash")


def command(*args):
    try:
        result = subprocess.run(args, capture_output=True, text=True)
    except FileNotFoundError:
        return f"{args[0]} unavailable"
    return (result.stdout or result.stderr).strip()


def machine_snapshot():
    processes = command("ps", "-axo", "pid,pcpu,rss,comm").splitlines()
    print("\n".join(line for line in processes if any(
        name in line.lower() for name in ("pid", "python", "mlx", "bistro")
    )), flush=True)
    print(command("powermetrics", "--samplers", "gpu_power", "-i", "200", "-n", "1"), flush=True)
    driver = command("ioreg", "-r", "-c", "IOAccelerator", "-d", "1")
    for key in ("fLastSubmissionPID", "Device Utilization %"):
        match = re.search(fr'"{key}"=(\d+)', driver)
        if match:
            print(f"Metal {key}: {match[1]}", flush=True)
    print(command("sysctl", "vm.swapusage"), flush=True)


def compare(args):
    import mlx.core as mx
    from mlx.utils import tree_flatten
    from dflash_mlx.engine.events import SummaryEvent, TokenEvent
    from dflash_mlx.runtime import stream_dflash_generate
    from dflash_mlx.runtime.bundle import load_runtime_bundle
    from dflash_mlx.runtime.context import build_offline_runtime_context
    from mlx_lm import load, stream_generate
    from mlx_lm.sample_utils import make_sampler

    from bistro_local import mlx_chat
    from bistro_local.engine import spec_auto
    from bistro_local.mlx_engine import MLXBundle, MS
    from bistro_local.mlx_fast import dflash

    draft_repo = dflash.find_pair(TARGET).draft_ref
    rev, draft_path = spec_auto.snapshot(TARGET), spec_auto.snapshot(draft_repo)
    if rev is None or draft_path is None:
        raise RuntimeError("Cache the target and draft snapshots before running this comparison")
    quant = json.loads((rev / "config.json").read_text())["quantization"]
    context = build_offline_runtime_context(prefill_step_size=512)
    meta = dict(target=TARGET, target_revision=rev.name, draft=draft_repo, draft_revision=draft_path.name,
                prompt=PROMPT, runtime=spec_auto._dflash_machine(), memory=mx.device_info()["memory_size"])
    print(json.dumps(meta), flush=True)
    default_pool = mx.set_cache_limit(MS.cache_limit_mb << 20)

    def run(arm, n):
        bundle = model = draft = None
        if arm == "upstream":
            # The local path still identifies the pair, and both revisions are pinned.
            bundle = load_runtime_bundle(model_ref=rev, draft_ref=str(draft_path),
                                         verify_config=context.verify, lazy=False)
            tok = bundle.tokenizer
        else:
            model, tok = load(rev)
            if arm == "bistro-dflash":
                draft = dflash.load(model, TARGET, draft_repo, draft_path)
        ids = tok.apply_chat_template([{"role": "user", "content": PROMPT}],
                                      add_generation_prompt=True, tokenize=True)
        mx.synchronize()
        mx.reset_peak_memory()
        swap = [command("sysctl", "vm.swapusage")]
        finished = Event()

        def sample_swap():
            while not finished.wait(2):
                swap.append(command("sysctl", "vm.swapusage"))

        observer = Thread(target=sample_swap, daemon=True)
        observer.start()
        try:
            tps, ttft, stats, tokens = decode(arm, n, ids, tok, model, draft, bundle)
        finally:
            finished.set()
            observer.join()
        swap.append(command("sysctl", "vm.swapusage"))
        observed = [float(match[1]) for line in swap if (match := re.search(r"used = ([\d.]+)M", line))]
        widths = stats.get("verify_widths")
        if widths is not None:
            assert stats["rounds"] == sum(widths.values())
            proposals = sum((width - 1) * count for width, count in widths.items())
            assert stats.get("drafted", proposals) == proposals
            stats["drafted"] = proposals
            committed = n if arm == "upstream" else n - 1
            stats["tokens_per_verify"] = committed / stats["rounds"]
        row = dict(arm=arm, tokens=n, prompt_tokens=len(ids), tok_s=round(tps, 3), ttft=round(ttft, 3),
                   peak_gib=round(mx.get_peak_memory() / (1 << 30), 3), swap_before=swap[0], swap_after=swap[-1],
                   max_swap_mib=max(observed, default=None), **stats)
        assert len(tokens) == n, (arm, len(tokens), n)
        print(json.dumps(row), flush=True)
        return row, tokens

    def decode(arm, n, ids, tok, model, draft, bundle):
        t0 = time.perf_counter()
        first = None
        tokens, stats = [], {}
        if arm == "stock":
            tok.eos_token_ids.clear()
            for row in stream_generate(model, tok, ids, max_tokens=n, prefill_step_size=512):
                tokens.append(int(row.token))
                if first is None:
                    first = time.perf_counter()
        elif arm == "upstream":
            for event in stream_dflash_generate(
                target_model=bundle.target_model, target_ops=bundle.target_ops,
                tokenizer=tok, draft_model=bundle.draft_model, draft_backend=bundle.draft_backend,
                prompt_tokens_override=ids, max_new_tokens=n, stop_token_ids=[], runtime_context=context,
            ):
                if isinstance(event, TokenEvent):
                    tokens.append(int(event.token_id))
                    if first is None:
                        first = time.perf_counter()
                elif isinstance(event, SummaryEvent):
                    assert tuple(tokens) == event.generated_token_ids
                    stats = dict(accepted=event.accepted_from_draft, rounds=event.cycles_completed,
                                 block_tokens=event.block_tokens, verify_cap=event.verify_len_cap,
                                 verify_widths={int(k): v for k, v in event.adaptive_metrics["cycles_by_block"].items()},
                                 copy_proposals=event.copyspec_tokens)
        else:
            b = MLXBundle(TARGET, model, tok, wrapper=tok, path=rev,
                          weight_bytes=sum(v.nbytes for _, v in tree_flatten(model.parameters())),
                          quant_mode=f"stored {quant.get('mode', 'affine')} {quant['bits']}-bit g{quant['group_size']}")
            b._engine_speculation = {"mode": "off"}
            if arm == "bistro-dflash":
                b._engine_dflash = draft
                b._engine_speculation = {"mode": "dflash", "dflash_repo": draft_repo, "dflash_state": "loaded"}
            q = Queue()
            g = dict(max_new=n, stop=Event(), eos=[], sampler=make_sampler(temp=0), procs=[],
                     greedy=True, pld=0, plain=arm == "bistro-plain")
            with (patch.object(MS, "kv_tiers", False),
                  patch.object(spec_auto, "get", return_value={}),
                  patch.object(spec_auto, "observe_dflash", return_value={}),
                  patch.object(spec_auto, "observe_plain", return_value={})):
                mlx_chat._decode_job(b, ids, g, q)
            while not q.empty():
                kind, value = q.get_nowait()
                if kind == "tok":
                    tokens.append(value)
                elif kind == "end":
                    tps, ttft = value["tps"], value["ttft"]
                    if "dflash" in value:
                        stats = {**value["dflash"], "verify_cap": value["dflash"]["block_tokens"]}
                elif kind == "error":
                    raise value
        end = time.perf_counter()
        if not arm.startswith("bistro"):
            tps, ttft = (len(tokens) - 1) / (end - first), first - t0
        return tps, ttft, stats, tokens

    rows = []
    for i in range(args.repeats):
        if args.cooldown:
            time.sleep(args.cooldown)
        machine_snapshot()
        arms = args.arms if i % 2 == 0 else reversed(args.arms)
        outputs = {}
        for arm in arms:
            if outputs and args.cooldown:
                time.sleep(args.cooldown)
            mx.set_cache_limit(default_pool)
            row, outputs[arm] = run(arm, args.tokens)
            rows.append(row)
            gc.collect()
            mx.clear_cache()
            if args.receipt:
                args.receipt.write_text(json.dumps(dict(meta, runs=rows), indent=2) + "\n")
        for left, right in (("stock", "bistro-plain"), ("stock", "upstream"), ("bistro-plain", "bistro-dflash")):
            if left in outputs and right in outputs:
                diff = next((j for j, (a, b) in enumerate(zip(outputs[left], outputs[right])) if a != b), None)
                print(f"{left} vs {right} first mismatch: {diff}", flush=True)
                if args.tokens == 256 and left == "bistro-plain":
                    assert diff is None, f"First greedy mismatch: {diff}"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokens", type=int, default=1024)
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--cooldown", type=float,
                        help="Seconds of idle time between arms (default 45 for runs of 1,024 tokens or more)")
    parser.add_argument("--arms", nargs="+", choices=ARMS, default=ARMS)
    parser.add_argument("--receipt", type=Path)
    args = parser.parse_args()
    if args.cooldown is None:
        args.cooldown = 45 if args.tokens >= 1024 else 0
    lease = lock()
    try:
        compare(args)
    finally:
        lease.rmdir()
