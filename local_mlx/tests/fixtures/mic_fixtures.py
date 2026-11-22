"""Tiny random-weight fixtures of current model families, run through Bistro's loaders and caches.

The fixtures are Hugging Face's MIC checkpoints (huggingface.co/huggingface-mic; huggingface.co/blog/transformers-mic).
Each one is a 2-50 MB model built from a real checkpoint's config, with random weights, the real tokenizer, a runnable
contract (`integrations/transformers/usage.md`) and the outputs that contract recorded on each platform. Per fixture:

  reference  the contract under plain Transformers against its recorded outputs (separates upstream from our bugs)
  engine     the same contract with the model loaded through engine.load (torch-cpu, stored dtype)
  cache      greedy tokens on a 640-token prompt: exact cache, paged cache spilled to disk, two lossy formats
  mlx        next-token logits through the MLX backend where mlx-lm has the family, against torch on the same weights
  plan       engine.plan on the real checkpoint the fixture covers (safetensors headers only, no weights)

Every fixture downloads into a fresh folder under --work, deleted afterwards. Steps run one after another, each in its
own process, so two models (or two GPU jobs) never overlap.

    .venv/bin/python tests/fixtures/mic_fixtures.py --work DIR [--only NAME ...] [--steps reference,engine,cache,mlx,plan]
    .venv/bin/python tests/fixtures/mic_fixtures.py --pin        # refresh mic_manifest.json from the Hub
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]                      # local_mlx
MANIFEST = HERE / "mic_manifest.json"
ORG = "huggingface-mic"

# Families people run now (HF trending, 2026-11), with a few long-standing baselines. Names are fixture repos in ORG.
FIXTURES = [
    "DeepSeek-V4-Flash-0731-mic", "DeepSeek-V3.2-mic", "DeepSeek-R1-mic",
    "Qwen3.8-Flash-Next-mic", "Qwen3.8-1.0B-A0.6B-mic", "Qwen3.5-35B-A3B-mic", "Qwen3.5-0.8B-text-only-mic",
    "Qwen3.5-0.8B-mic", "Qwen3-Next-80B-A3B-Instruct-mic", "Qwen3-30B-A3B-mic", "Qwen3-0.6B-mic",
    "gpt_oss-mic", "GLM-5.3-mic", "GLM-5.3-Flash-mic", "GLM-4.7-Flash-mic", "GLM-4.5-Air-mic",
    "Kimi-K2.5-mic", "MiniMax-M2.5-mic", "gemma-4-E2B-it-mic", "gemma-4-12B-it-mic", "gemma3-mic",
    "LFM2.5-230M-Base-mic", "LFM2-8B-A1B-mic", "granite-4.0-h-350m-mic", "NVIDIA-Nemotron-3-Nano-4B-BF16-mic",
    "Falcon-H1-Tiny-90M-Instruct-mic", "Jamba-tiny-dev-mic", "mamba-130m-hf-mic", "Llama-4-Scout-17B-16E-Instruct-mic",
    "Hy-MT2-30B-A3B-mic", "Seed-OSS-36B-Instruct-mic", "Olmo-3-7B-Instruct-mic", "SmolLM3-3B-mic",
    "ERNIE-4.5-21B-A3B-PT-mic", "Mixtral-8x7B-Instruct-v0.1-mic", "Ministral-3-3B-Instruct-2512-mic", "llama-mic",
    "flint-mic", "Inkling-mic", "Beam-1.0-501B-A23B-mic", "Laguna-XS.2-mic", "Muse-Glimmer-30B-mic",
]
STEPS = ("reference", "engine", "cache", "mlx", "plan")
PROMPTS = ["The capital of France is", "def fibonacci(n):\n    return"]
LONG = ("A gardener planted peas in rows of seven and counted them each morning. " * 64)
CACHE_FORMATS = (("full", None), ("full", 256), ("torch-affine-k8-v8", None), ("turbo-k8-v4", None))


# ---------------------------------------------------------------------------------------------------- contract files

def contract(snapshot: Path):
    """The fixture's integration record and its runnable scripts (blocks sharing a name, in order)."""
    integration = json.loads((snapshot / "integration.json").read_text())
    tf = integration["integrations"]["transformers"]
    text = (snapshot / tf["entry_point"]).read_text()
    groups: dict[str, list] = {}
    for name, index, code in re.findall(r"```py runnable:([\w-]+)(?::(\d+))?\n(.*?)```", text, re.S):
        groups.setdefault(name, []).append((int(index or 1), code))
    return integration, {name: "\n".join(code for _, code in sorted(blocks)) for name, blocks in groups.items()}


def platform_name():
    if platform.system() == "Darwin" and platform.machine() == "arm64":
        return "cpu-arm64"
    return "cpu-x86_64-bf16" if platform.machine() in ("x86_64", "AMD64") else "cpu-" + platform.machine()


def expectation(snapshot: Path):
    folder = snapshot / "integrations" / "transformers" / "expectations" / platform_name()
    for path in sorted(folder.glob("*.json")) if folder.is_dir() else ():
        record = json.loads(path.read_text())
        meta = record.get("recorded_with", {})
        if meta.get("variant", "default") == "default" and meta.get("kind", "fixture") == "fixture":
            return record
    return None


def _get(tree, dotted):
    for key in dotted.split("."):
        tree = tree[key]
    return tree


def _flat(values):
    if isinstance(values, dict):
        values = list(values.values())
    if isinstance(values, (list, tuple)):
        return [x for v in values for x in _flat(v)]
    return [values]


def compare(rules, got, want, loose=None):
    """One row per output rule: (key, passed, detail). `loose` replaces allclose tolerances when the runtime differs."""
    import numpy as np

    rows = []
    for key, rule in rules.items():
        try:
            g = _get(got, key)
        except (KeyError, TypeError):
            rows.append((key, False, "missing from output"))
            continue
        how = rule.get("compare")
        if how in ("all_true", "true"):
            ok = all(bool(x) for x in _flat(g))
            rows.append((key, ok, "" if ok else f"got {g}"))
            continue
        try:
            w = _get(want, key)
        except (KeyError, TypeError):
            rows.append((key, False, "missing from expectation"))
            continue
        if how == "exact":
            rows.append((key, g == w, "" if g == w else f"got {g}, recorded {w}"))
        elif how == "allclose":
            a, b = np.asarray(g, dtype=float), np.asarray(w, dtype=float)
            if a.shape != b.shape:
                rows.append((key, False, f"shape {a.shape} vs {b.shape}"))
                continue
            atol, rtol = (loose or (rule.get("atol", 1e-8), rule.get("rtol", 1e-5)))
            diff = float(np.max(np.abs(a - b))) if a.size else 0.0
            rows.append((key, bool(np.allclose(a, b, atol=atol, rtol=rtol)), f"max diff {diff:.2e}"))
        else:
            rows.append((key, False, f"unknown rule {how}"))
    return rows


# ---------------------------------------------------------------------------------------------------- worker side

def _records(text):
    out = {}
    for line in text.splitlines():
        line = line.strip()
        if line.startswith("{") and line.endswith("}"):
            try:
                row = json.loads(line)
            except ValueError:
                continue
            if isinstance(row, dict) and ("next_token_ids" in row or "runtime" in row):
                out.update(row)
    return out


def _run_contract(scripts, snapshot, transformers_module=None):
    """Runs every runnable script of the contract in this process and returns the merged result record.
    `transformers_module` replaces what the scripts get from `import transformers` (and only for them)."""
    import builtins
    import contextlib
    import io

    os.environ.update(MIC_MODEL=str(snapshot), MIC_RUNNER="1", MIC_MODEL_KWARGS="{}")
    names = {"__name__": "__main__"}
    if transformers_module is not None:
        real = builtins.__import__

        def guarded(name, globals=None, locals=None, fromlist=(), level=0):
            if name == "transformers" and level == 0:
                return transformers_module
            return real(name, globals, locals, fromlist, level)

        names["__builtins__"] = dict(vars(builtins), __import__=guarded)
    record = {}
    for name, code in scripts.items():
        buffer = io.StringIO()
        with contextlib.redirect_stdout(buffer):
            exec(compile(code, f"<{snapshot.name}:{name}>", "exec"), dict(names))
        record.update(_records(buffer.getvalue()))
    return record


def _consume(events):
    try:
        while True:
            next(events)
    except StopIteration as stop:
        return stop.value


def _engine_env(work: Path):
    os.environ.update(BISTRO_SETTINGS_DIR=str(work / "settings"), BISTRO_LOCAL_ROOT=str(work / "data"),
                      BISTRO_FAST_DIR=str(work / "fast"))
    sys.path.insert(0, str(ROOT))


PRECISION = {"bfloat16": "bf16", "float16": "fp16", "float32": "fp32"}


def _recorded_precision(snapshot):
    """The dtype the contract was recorded in, as a load precision (the engine's own choice can differ: on Arm it
    loads unquantized bf16 checkpoints in float32)."""
    want = expectation(Path(snapshot)) or {}
    return PRECISION.get(((want.get("outputs") or {}).get("runtime") or {}).get("dtype"), "keep")


def _engine_load(repo, backend, precision="keep"):
    from bistro_local.dual import DUAL
    from bistro_local.engine.rpc import load

    receipt = _consume(load(dict(repo=str(repo), backend=backend, precision=precision, kv={"format": "full"})))
    return DUAL.current, receipt


def worker_reference(snapshot, work):
    _, scripts = contract(snapshot)
    return dict(record=_run_contract(scripts, snapshot))


def worker_engine(snapshot, work, steps):
    """The contract with the Auto classes routed through engine.load, then the cache comparison on that model."""
    _engine_env(work)
    import torch
    import transformers

    import types

    loaded = {}

    precision = _recorded_precision(snapshot)

    def through_engine(model_id, *args, **kwargs):
        if "bundle" not in loaded:
            loaded["bundle"], loaded["receipt"] = _engine_load(model_id, "torch-cpu", precision)
            loaded["bundle"].model.requires_grad_(True)   # the engine loads for inference; the contract also trains
        return loaded["bundle"].model

    class Auto:   # the contract's AutoModel* classes; the engine's own imports keep the real ones
        def __init__(self, real):
            self._real = real

        def from_pretrained(self, model_id, *args, **kwargs):
            return through_engine(model_id, *args, **kwargs)

        def __getattr__(self, name):
            return getattr(self._real, name)

    shim = types.ModuleType("transformers")
    shim.__getattr__ = lambda name: Auto(getattr(transformers, name)) if name.startswith("AutoModel") else getattr(transformers, name)
    out = {}
    _, scripts = contract(snapshot)
    if "engine" in steps:
        try:
            out["record"] = _run_contract(scripts, snapshot, shim)
        except Exception as error:   # the record stays partial; the cache step can still run on the loaded model
            out["error"] = f"{type(error).__name__}: {error}"[:600]
    if "bundle" not in loaded:
        loaded["bundle"], loaded["receipt"] = _engine_load(snapshot, "torch-cpu", precision)
    receipt = loaded["receipt"] or {}
    out["receipt"] = {k: receipt.get(k) for k in ("runtime", "precision", "attention", "kv") if k in receipt}
    if "cache" in steps:
        out["cache"] = cache_rows(loaded["bundle"])
    return out


def cache_rows(bundle):
    import torch
    from bistro_local.engine.torch_cache import build, close

    model, tokenizer = bundle.model, bundle.tokenizer
    model.eval()
    ids = tokenizer(LONG, return_tensors="pt")["input_ids"][0][:640].tolist()
    rows, reference = [], None
    for fmt, resident in CACHE_FORMATS:
        label = fmt + (f" paged, {resident} resident" if resident else "")
        try:
            cache = build(bundle, dict(format=fmt, start=0, group=64, window=0, boundary_layers=0,
                                       disk=resident is not None, resident_tokens=resident), pages=resident is not None)
        except Exception as error:
            rows.append(dict(format=label, error=f"{type(error).__name__}: {error}"[:300]))
            continue
        tokens = []
        try:
            with torch.inference_mode():
                logits = None
                for start in range(0, len(ids), 256):
                    logits = model(input_ids=torch.tensor([ids[start:start + 256]]), past_key_values=cache,
                                   use_cache=True).logits[0, -1]
                for _ in range(12):
                    tokens.append(int(logits.argmax()))
                    logits = model(input_ids=torch.tensor([[tokens[-1]]]), past_key_values=cache,
                                   use_cache=True).logits[0, -1]
            usage = close(cache)
        except Exception as error:
            rows.append(dict(format=label, error=f"{type(error).__name__}: {error}"[:300]))
            continue
        reference = reference or (tokens if fmt == "full" and resident is None else None)
        same = None if reference is None else sum(a == b for a, b in zip(tokens, reference)) / len(tokens)
        layers = sorted({type(layer).__name__ for layer in getattr(cache, "layers", [])}) or [type(cache).__name__]
        rows.append(dict(format=label, tokens=tokens, agreement=same, layers=layers,
                         spilled_bytes=usage.get("kv_ssd_written_bytes")))
    return rows


def worker_mlx(snapshot, work):
    """MLX next-token logits for the first prompt against plain torch on the same weights and dtype."""
    _engine_env(work)
    import numpy as np
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    config = json.loads((snapshot / "config.json").read_text())
    try:   # mlx-lm's own resolver, with its remapping (minimax_m2 → minimax, gemma4_unified → gemma4, …)
        from mlx_lm.utils import _get_classes
        _get_classes(config)
    except Exception as error:
        return dict(skipped=f"mlx-lm has no {config.get('model_type')} model ({type(error).__name__})")
    tokenizer = AutoTokenizer.from_pretrained(snapshot)
    ids = tokenizer(PROMPTS[0])["input_ids"]
    torch_model = AutoModelForCausalLM.from_pretrained(snapshot).eval()
    with torch.no_grad():
        want = torch_model(input_ids=torch.tensor([ids])).logits[0, -1].float().numpy()
    dtype = str(torch_model.dtype).removeprefix("torch.")
    del torch_model
    import mlx.core as mx

    bundle, receipt = _engine_load(snapshot, "mlx", _recorded_precision(snapshot))
    got = np.array(bundle.model(mx.array(ids)[None])[0, -1].astype(mx.float32))
    spread = float(want.max() - want.min()) or 1.0
    diff = float(np.max(np.abs(got - want)))
    top_want, top_got = np.argsort(-want)[:5].tolist(), np.argsort(-got)[:5].tolist()
    return dict(torch_dtype=dtype, runtime=(receipt or {}).get("runtime"), same_top=top_got[0] == top_want[0],
                top5_overlap=len(set(top_want) & set(top_got)), max_diff=diff, relative=diff / spread,
                passed=top_got[0] == top_want[0] and diff / spread < 0.05)


def worker_plan(snapshot, work):
    _engine_env(work)
    from bistro_local.engine.launch_plan import plan

    integration, _ = contract(snapshot)
    record = next(iter(integration.get("fixtures", {}).values()), {})
    source = record.get("built_from") or next(iter(integration.get("checkpoints", {})), "")
    if not source:
        return dict(skipped="no source checkpoint named")
    result = plan(source, {})
    fit = result.get("fit") or {}
    return dict(source=source, fit=fit.get("status"), detail={k: fit.get(k) for k in ("verdict", "backend", "reason",
                "weights_gb", "total_gb") if k in fit}, precisions=len(result.get("precisions") or []))


# ---------------------------------------------------------------------------------------------------- runner side

def pin():
    from huggingface_hub import HfApi

    api, rows = HfApi(), []
    for name in FIXTURES:
        try:
            info = api.model_info(f"{ORG}/{name}", expand=["sha", "config"])
        except Exception as error:
            print(f"skip {name}: {type(error).__name__}", flush=True)
            continue
        config = info.config or {}
        rows.append(dict(fixture=name, revision=info.sha, model_type=config.get("model_type")))
    MANIFEST.write_text(json.dumps(rows, indent=1) + "\n")
    print(f"pinned {len(rows)} fixtures in {MANIFEST}")


def download(row, cache):
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(f"{ORG}/{row['fixture']}", revision=row["revision"], cache_dir=str(cache)))


def run_worker(kind, snapshot, work, steps, timeout):
    # the plan step reads the Hub; anything else a worker fetches lands in this fixture's own cache
    env = dict(os.environ, HF_HUB_CACHE=str(snapshot.parents[2]), TOKENIZERS_PARALLELISM="false", PYTHONUNBUFFERED="1")
    cmd = [sys.executable, str(Path(__file__)), "--worker", kind, "--snapshot", str(snapshot), "--work", str(work),
           "--steps", ",".join(steps)]
    started = time.time()
    try:
        done = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, env=env, cwd=str(ROOT))
    except subprocess.TimeoutExpired:
        return dict(error=f"timed out after {timeout} s"), time.time() - started
    for line in reversed(done.stdout.splitlines()):
        if line.startswith("RESULT "):
            return json.loads(line[7:]), time.time() - started
    tail = (done.stderr or done.stdout).strip().splitlines()[-6:]
    return dict(error="\n".join(tail)[-900:] or f"exit {done.returncode}"), time.time() - started


def judge(snapshot, result, loose=False):
    integration, _ = contract(snapshot)
    want = expectation(snapshot)
    if want is None:
        return dict(status="no recorded outputs for " + platform_name())
    got = result.get("record") or {}
    tolerance = (2e-2, 2e-2) if loose and got.get("runtime") != want["outputs"].get("runtime") else None
    rows = compare(integration.get("outputs", {}), got, want["outputs"], loose=tolerance)
    import transformers

    recorded = (want.get("recorded_with") or {}).get("environment") or {}
    return dict(passed=all(ok for _, ok, _ in rows), rows=rows, loose=bool(tolerance),
                runtime=got.get("runtime"), recorded_runtime=want["outputs"].get("runtime"),
                transformers=transformers.__version__, recorded_transformers=recorded.get("transformers"),
                recorded_torch=recorded.get("torch"))


def main():
    cli = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    cli.add_argument("--work", type=Path)
    cli.add_argument("--only", nargs="*", default=[])
    cli.add_argument("--steps", default=",".join(STEPS))
    cli.add_argument("--out", type=Path)
    cli.add_argument("--timeout", type=int, default=900)
    cli.add_argument("--keep", action="store_true", help="keep each fixture's download and work folders")
    cli.add_argument("--pin", action="store_true")
    cli.add_argument("--worker", choices=("reference", "engine", "mlx", "plan"))
    cli.add_argument("--snapshot", type=Path)
    args = cli.parse_args()
    steps = [s for s in args.steps.split(",") if s]

    if args.pin:
        return pin()
    if args.worker:
        snapshot, work = args.snapshot, args.work
        try:
            if args.worker == "reference":
                result = worker_reference(snapshot, work)
            elif args.worker == "engine":
                result = worker_engine(snapshot, work, steps)
            elif args.worker == "mlx":
                result = worker_mlx(snapshot, work)
            else:
                result = worker_plan(snapshot, work)
        except Exception as error:
            import traceback

            result = dict(error=f"{type(error).__name__}: {error}"[:900], where=traceback.format_exc()[-1200:])
        print("RESULT " + json.dumps(result, default=str), flush=True)
        return

    rows = json.loads(MANIFEST.read_text())
    if args.only:
        rows = [r for r in rows if any(o.lower() in r["fixture"].lower() for o in args.only)]
    base = Path(tempfile.mkdtemp(prefix="mic-", dir=args.work))
    out = args.out or (args.work / "mic_results.jsonl")
    print(f"{len(rows)} fixtures · steps {','.join(steps)} · {platform_name()} · results → {out}", flush=True)
    for row in rows:
        folder = base / row["fixture"]
        report = dict(fixture=row["fixture"], revision=row["revision"], model_type=row["model_type"])
        try:
            snapshot = download(row, folder / "hub")
        except Exception as error:
            report["download"] = f"{type(error).__name__}: {error}"[:300]
            snapshot = None
        if snapshot is not None:
            reference = None
            if "reference" in steps:
                result, seconds = run_worker("reference", snapshot, folder / "w-ref", steps, args.timeout)
                reference = result.get("record")
                report["reference"] = dict(judge(snapshot, result) if "record" in result else result, seconds=round(seconds, 1))
            if "engine" in steps or "cache" in steps:
                result, seconds = run_worker("engine", snapshot, folder / "w-eng", steps, args.timeout)
                if "record" in result:
                    report["engine"] = dict(judge(snapshot, result, loose=True), receipt=result.get("receipt"),
                                            error=result.get("error"), seconds=round(seconds, 1))
                    if reference:   # same library, same weights: anything but identical is the engine's doing
                        rows = compare(contract(snapshot)[0].get("outputs", {}), result["record"], reference)
                        report["engine"]["same_as_reference"] = all(ok for _, ok, _ in rows)
                        report["engine"]["vs_reference"] = [r for r in rows if not r[1]]
                else:
                    report["engine"] = dict(result, seconds=round(seconds, 1))
                if "cache" in result:
                    report["cache"] = result["cache"]
            for kind in ("mlx", "plan"):
                if kind in steps:
                    result, seconds = run_worker(kind, snapshot, folder / f"w-{kind}", steps, args.timeout)
                    report[kind] = dict(result, seconds=round(seconds, 1))
        with out.open("a") as handle:
            handle.write(json.dumps(report, default=str) + "\n")
        print(summary_line(report), flush=True)
        if not args.keep:
            shutil.rmtree(folder, ignore_errors=True)
    if not args.keep:
        shutil.rmtree(base, ignore_errors=True)


def summary_line(report):
    def mark(part):
        if part is None:
            return "·"
        if part.get("skipped"):
            return "skip"
        if part.get("error") and not part.get("rows"):
            return "ERR"
        if part.get("same_as_reference") is True and not part.get("passed"):
            return "=ref"   # the engine reproduces plain Transformers; the recording differs (library drift)
        if "passed" in part:
            return "ok" if part["passed"] else "FAIL"
        return part.get("fit") or part.get("status") or "?"

    cache = report.get("cache") or []
    exact = [c for c in cache if c.get("format", "").startswith("full ")]
    cache_mark = "·" if not cache else "ERR" if any("error" in c for c in cache) else (
        "ok" if all(c.get("agreement") == 1.0 for c in exact) else "DIFF")
    return (f"{report['fixture']:<40} {str(report.get('model_type')):<20} ref {mark(report.get('reference')):<5}"
            f" engine {mark(report.get('engine')):<5} cache {cache_mark:<5} mlx {mark(report.get('mlx')):<5}"
            f" plan {mark(report.get('plan'))}")


if __name__ == "__main__":
    main()
