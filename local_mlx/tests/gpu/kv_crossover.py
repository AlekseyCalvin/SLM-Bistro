"""Compare packed caches against exact with alternating teacher-forced steps."""
from __future__ import annotations

import argparse
import gc
import json
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT / "local_mlx"), str(ROOT)]

from local_mlx.tests.gpu.p1_matrix import lock

PREFIX = (
    "The archive opened onto a narrow street where the lamps were still lit. A clerk counted the sheets "
    "twice, then wrote the number in a ledger. The river carried the sound of the market past the bridge, "
    "and the clock above the station kept its slow agreement with the evening. Later, when the rain began, "
    "the windows of the reading room turned into small, bright rooms of their own. "
    "In 1848 the surveyor measured the north wall at 37 metres and recorded a fault in the third course of "
    "stone; the repair held for two generations. Sailors preferred the eastern channel because the current "
    "turned an hour earlier there, though the charts disagreed until the lighthouse was rebuilt. "
    "A good broth needs time rather than heat: simmer the bones slowly, skim the surface, and add the "
    "vegetables only in the last half hour. The recipe survives in three hand-written versions, each with a "
    "different quantity of salt and the same warning about the fire. "
    "When the telescope was pointed at the cluster, the brighter stars resolved first, then a faint haze "
    "that no catalogue had listed. The observer noted the position in pencil, checked it against the almanac, "
    "and wrote to the society the following morning. "
)
GOLD = "The answer arrived by post a week later, folded inside a letter about the weather and the price of coal. "


def compare(model, tokenizer, backend, candidate, length, boundary, start):
    import mlx.core as mx
    from mlx_lm.models.cache import make_prompt_cache
    from bistro_local import kv_formats
    from bistro_local.engine.mlx_cache import build

    exact = make_prompt_cache(model)
    fmt = kv_formats.get(candidate)
    if fmt is None or backend not in fmt.backends:
        raise ValueError(f"{candidate} is unavailable on {backend}")
    packed = build(model, make_prompt_cache(model), dict(
        backend=backend, format=candidate, group=fmt.group or 64, start=start, window=0,
        boundary_layers=boundary,
    ))
    prompt = tokenizer.encode(PREFIX)
    prompt = (prompt * -(-length // len(prompt)))[:length]
    continuation = tokenizer.encode(GOLD, add_special_tokens=False)

    def forward(ids, cache):
        result = model(ids, cache=cache)
        return getattr(result, "logits", result)[0, -1].astype(mx.float32)

    for cache in (exact, packed):
        for at in range(0, length, 512):
            mx.eval(forward(mx.array([prompt[at:at + 512]]), cache))
    samples = [[], []]
    times = [[], []]
    arms = (exact, packed)
    for i, token in enumerate(continuation):
        arr = mx.array([[token]])
        for j in (range(2) if i % 2 == 0 else range(1, -1, -1)):
            before = time.perf_counter()
            out = forward(arr, arms[j])
            mx.eval(out)
            if i >= 2:
                times[j].append(time.perf_counter() - before)
                samples[j].append(out)
    p, q = [mx.stack(rows) for rows in samples]
    p -= mx.logsumexp(p, axis=-1, keepdims=True)
    q -= mx.logsumexp(q, axis=-1, keepdims=True)
    kl = mx.maximum(0, (mx.exp(p) * (p - q)).sum(-1))
    return dict(exact=1 / statistics.median(times[0]), compressed=1 / statistics.median(times[1]),
                kl_mean=kl.mean().item(), kl_row=kl.max().item(), rows=len(times[0]),
                top1=(mx.argmax(p, axis=-1) == mx.argmax(q, axis=-1)).mean().item(),
                exact_bytes=sum(c.nbytes for c in exact), compressed_bytes=sum(c.nbytes for c in packed))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path, help="Existing local checkpoint. The probe does not download weights.")
    parser.add_argument("--backend", choices=["mlx", "mlx-vlm"], default="mlx")
    parser.add_argument("--format", default="fused_k8v4_v2")
    parser.add_argument("--contexts", default="4096,8192")
    parser.add_argument("--protect", type=int, default=2)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--record-repo", help="Write the results to the active settings directory for this exact repo ID.")
    parser.add_argument("--revision", default="main")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if not args.path.is_dir() or not any(args.path.glob("*.safetensors")):
        parser.error("Supply a local folder containing the checkpoint weights.")

    lease = lock()
    try:
        import mlx.core as mx
        from bistro_local import kv_verdicts

        if args.backend == "mlx":
            from mlx_lm import load
            model, tokenizer = load(str(args.path))
        else:
            from mlx_vlm import load
            from bistro_local.native_worker import patch_layer_aliases, patch_lfm3_head
            patch_layer_aliases()
            patch_lfm3_head()
            model, processor = load(str(args.path))
            model = model.language_model
            tokenizer = getattr(processor, "tokenizer", processor)

        mx.set_cache_limit(256 << 20)
        row = dict(repo=args.record_repo or str(args.path), revision=args.revision, backend=args.backend,
                   machine=kv_verdicts.machine_key(), runtime=kv_verdicts.runtime_version(args.backend),
                   precision="keep", boundary_layers=args.protect, format=args.format, start=args.start,
                   source="measured", decode={})
        for n in map(int, args.contexts.split(",")):
            result = compare(model, tokenizer, args.backend, args.format, n, args.protect, args.start)
            row["decode"][str(n)] = result
            print(json.dumps({"tokens": n, **result}), flush=True)
            gc.collect()
            mx.clear_cache()
        if args.out:
            args.out.write_text(json.dumps(row, indent=2) + "\n")
        if args.record_repo:
            print(kv_verdicts.record([row]))
    finally:
        lease.rmdir()


if __name__ == "__main__":
    main()
