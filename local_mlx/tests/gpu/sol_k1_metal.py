"""Run K1 candidates in isolated Metal workers and write a receipt after each row."""
from __future__ import annotations

import argparse
import fcntl
import json
import os
import platform
import statistics
import subprocess
import sys
import time
import traceback
from importlib import metadata
from pathlib import Path
from types import SimpleNamespace


ORACLES = {
    "ggml-org/ggml-attn": "eager masked GQA, causal prefill and cached decode",
    "ggml-org/ggml-gated-delta-net": "sequential delta rule and final recurrent state",
    "tarekziade/gguf-mm-metal": "independently unpacked q2_0 expert weights and grouped dense matmul",
    "ggml-org/ggml-quantization": "reference GGML block encoder and decoder, exact packed layout",
    "kernels-community/bitsandbytes-mps": "reference NF4/FP4 codebook and dequantized eager linear",
    "kernels-community/activation": "eager Torch activation at identical dtype and rounding",
    "kernels-community/metal-flash-sdpa": "eager FP32 masked score/softmax/value with matching native output",
    "kernels-community/paged-attention": "eager SDPA over KV gathered by the page table and real lengths",
    "kernels-community/mlx-rmsnorm": "mx.fast.rms_norm and mx.compile of the same operation",
    "kernels-community/relu": "torch.relu",
    "kernels-community/mlx-quantization-metal-kernels": "mx.quantized_matmul and affine dequantized matmul",
    "marcsun13/topk": "torch.topk on distinct scores, exact expert indices",
    "tarekziade/gated-delta-net-decode-metal": "Transformers Qwen3.5 cached step and both final cache states",
    "tarekziade/gdn-scan-metal": "independent sequential delta rule and final FP32 recurrent state",
    "tarekziade/qsa-decode-metal": "explicit selected-token plus tail gather and FP32 attention",
    "tarekziade/gated-rms-norm-metal": "Qwen3.5 norm-before-SiLU formula with matching rounding",
    "tarekziade/hyper-connection-metal": "unfused stream RMSNorm, low-rank projections and gated mix/injection",
    "ArthurZ/metal-moe-decode": "dense dequantized routed SwiGLU and weighted expert reduction",
    "ArthurZ/mps-events": "same returned tensor and exact producer-before-consumer ordering",
    "erikkaum/maxsim": "masked FP32 dotted token pairs, max over doc tokens and sum over query tokens",
    "kernels-community/einops": "PyTorch reshape and transpose with exact elements",
}
HELION = {
    "rms_norm": "Torch eager RMSNorm",
    "rms_norm_quick": "Torch eager RMSNorm and the same Helion op without autotuning",
    "softmax": "Torch eager softmax over the last axis",
    "layer_norm": "Torch eager biased-variance LayerNorm",
    "matmul": "Torch eager mm",
    "gated_rms_norm": "Qwen3.5 norm, weight and SiLU with the same casts",
}


def _save(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def _timed(fn, args, sync, steps):
    sync()
    start = time.perf_counter()
    # MLX evaluates only live graphs. Keep every result until this batch syncs.
    values = [fn(*args) for _ in range(steps)]
    enqueued = time.perf_counter()
    sync(values)
    end = time.perf_counter()
    return values[-1], {"seconds": (end - start) / steps, "enqueue_s": (enqueued - start) / steps,
                        "completion_wait_s": (end - enqueued) / steps}


def _bench(reference, arms, args, sync, lower_bound, bandwidth, *, steps=15, exact=False):
    from bistro_local.tuner import BIT_EXACT, STANDARD, admit, compare_outputs

    expected, baseline_first = _timed(reference, args, sync, 1)
    functions = {"builtin": reference}
    rows = {"builtin": {"first": baseline_first, "samples": []}}
    for name, fn in arms.items():
        try:
            result, first = _timed(fn, args, sync, 1)
            observation = compare_outputs(expected, result)
            ok, reason = admit(observation, BIT_EXACT if exact else STANDARD)
            rows[name] = {"first": first, "samples": [], "oracle": observation.to_dict(), "admitted": ok, "reason": reason}
            if ok:
                functions[name] = fn
        except Exception as exc:
            rows[name] = {"error": f"{type(exc).__name__}: {exc}"}
    order = tuple(functions)
    for repeat in range(5):
        for name in order if repeat % 2 == 0 else reversed(order):
            if "error" in rows[name]:
                continue
            try:
                _, sample = _timed(functions[name], args, sync, steps)
                rows[name]["samples"].append(sample)
            except Exception as exc:
                rows[name]["error"] = f"{type(exc).__name__}: {exc}"
    baseline = [row["seconds"] for row in rows["builtin"]["samples"]]
    for row in rows.values():
        seconds = [sample["seconds"] for sample in row.get("samples", ())]
        if seconds:
            row["median_ms"] = 1e3 * statistics.median(seconds)
            row["speedup"] = statistics.median(a / b for a, b in zip(baseline, seconds))
    return {"rows": rows, "minimum_bytes": lower_bound, "copy_bytes_per_s": bandwidth,
            "bandwidth_floor_s": lower_bound / bandwidth if lower_bound and bandwidth else None}


def _mps_sync(_value=None):
    import torch
    torch.mps.synchronize()


def _mps_bandwidth():
    import torch
    src = torch.ones(8 * 1024 * 1024, dtype=torch.float32, device="mps")
    dst = torch.empty_like(src)
    _timed(dst.copy_, (src,), _mps_sync, 2)
    _, timing = _timed(dst.copy_, (src,), _mps_sync, 8)
    return (src.nbytes + dst.nbytes) / timing["seconds"]


def _hub(root, name):
    from kernels import VariantAccepted, get_kernel, get_kernel_variants
    from sol_k1_cases import hub_cases

    inventory = json.loads((root / "metadata" / (name.replace("/", "--") + ".json")).read_text())
    pin = inventory["revision"]
    row = {"repo": name, "revision": pin, "oracle": ORACLES[name], "cases": {}}
    start = time.perf_counter()
    trace = get_kernel_variants(name, revision=pin, backend="metal")
    row["variant_lookup_s"] = time.perf_counter() - start
    row["accepted"] = [d.variant.variant_str for d in trace if isinstance(d, VariantAccepted)]
    row["rejections"] = {d.variant.variant_str: str(d.reason) for d in trace if not isinstance(d, VariantAccepted)
                         and ("metal" in d.variant.variant_str or "mlx" in d.variant.variant_str)}
    if not row["accepted"]:
        row["status"] = "no compatible build"
        return row
    start = time.perf_counter()
    try:
        kernel = get_kernel(name, revision=pin, backend="metal", trust_remote_code=[name])
    except Exception as exc:
        return {**row, "status": "load failed", "load_s": time.perf_counter() - start,
                "error": f"{type(exc).__name__}: {exc}"}
    row["setup_s"] = time.perf_counter() - start
    bandwidth = _mps_bandwidth()
    for shape, reference, arms, args, bytes_ in hub_cases(name, kernel):
        row["cases"][shape] = _bench(reference, arms, args, _mps_sync, bytes_, bandwidth,
                                     steps=3 if "gdn-scan" in name else 12, exact=name.endswith("/einops"))
    row["status"] = "measured" if row["cases"] else "loaded; operation adapter pending"
    return row


def _helion(root, name):
    from sol_k1_cases import helion_cases
    row = {"oracle": HELION[name], "cases": {}, "status": "measured"}
    bandwidth = _mps_bandwidth()
    for shape, reference, arms, args, bytes_ in helion_cases(name):
        row["cases"][shape] = _bench(reference, arms, args, _mps_sync, bytes_, bandwidth)
    return row


def _mlx(root, name):
    import mlx.core as mx

    def sync(values=None):
        if values is not None:
            mx.eval(*values)
        else:
            mx.synchronize()

    mx.set_default_device(mx.gpu)
    mx.random.seed(297)
    w = mx.random.normal((1024, 896)).astype(mx.float16)
    scale = mx.ones(896, dtype=mx.float16)
    model = mx.quantize(w, group_size=64, bits=4)
    mx.eval(model, scale)
    rows = {}
    for count in (1, 256):
        x = mx.random.normal((count, 896)).astype(mx.float16)
        mx.eval(x)
        if name == "mlx-rms":
            def reference(v):
                return mx.fast.rms_norm(v, scale, 1e-6)
            lower = 2 * x.nbytes + scale.nbytes
        else:
            def reference(v):
                return mx.quantized_matmul(v, *model, transpose=True, group_size=64, bits=4)
            lower = x.nbytes + sum(t.nbytes for t in model) + count * w.shape[0] * 2
        rows[str(count)] = _bench(reference, {"mx.compile": mx.compile(reference)}, (x,), sync, lower, None)
    return {"status": "measured", "cases": rows,
            "oracle": "mx.fast.rms_norm" if name == "mlx-rms" else "mx.quantized_matmul (MLX affine 4-bit)"}


def _model(root, name):
    import torch
    from huggingface_hub import snapshot_download
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from bistro_local.kernel_chooser import Candidate, Case, ModelKey, Replay, choose
    from bistro_local.kernels.helion_metal import rms_norm

    # Use one real checkpoint-sized specimen after the isolated operator tests.
    repo = "HuggingFaceTB/SmolLM2-135M-Instruct"
    start = time.perf_counter()
    local = Path(snapshot_download(repo, allow_patterns=["*.safetensors", "*.json", "*.model", "*.txt"],
                                   token=False))
    download = time.perf_counter() - start
    start = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(local, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(local, local_files_only=True, torch_dtype=torch.float16).to("mps").eval()
    _mps_sync()
    load = time.perf_counter() - start
    layers = [m for m in model.modules() if type(m).__name__ == "LlamaRMSNorm"]
    if not layers:
        raise ValueError("Checkpoint has no LlamaRMSNorm modules to replace")

    def installer(root_model):
        def wrapper(layer):
            def call(x):
                return rms_norm(x.reshape(-1, x.shape[-1]), layer.weight, float(layer.variance_epsilon)).reshape_as(x)
            return call

        forwards = [vars(layer).get("forward") for layer in layers]
        for layer in layers:
            layer.forward = wrapper(layer)

        def restore():
            for layer, previous in zip(layers, forwards):
                if previous is None:
                    vars(layer).pop("forward", None)
                else:
                    layer.forward = previous
        return restore

    # Patch only leaf forwards, keeping the normalization and every enclosing
    # layer's __call__ intact. The CPU chooser test exercises the generic guard.
    arm = Candidate("helion-rms", "Helion Metal RMSNorm", metadata.version("helion"), installer,
                    hook_safe=True)
    cases = []
    for length in (96, 512):
        content = "A translator carries a poem from one language to another. " * length
        ids = tokenizer(content, truncation=True, max_length=length, return_tensors="pt").input_ids.to("mps")

        def run(target, input_ids=ids):
            _mps_sync()
            start = time.perf_counter()
            output = target(input_ids, use_cache=True)
            prefill_logits = output.logits[:, -1, :]
            next_token = prefill_logits.argmax(-1, keepdim=True)
            _mps_sync()
            ttft = time.perf_counter() - start
            tokens = [next_token]
            for _ in range(23):
                output = target(next_token, use_cache=True, past_key_values=output.past_key_values)
                next_token = output.logits[:, -1, :].argmax(-1, keepdim=True)
                tokens.append(next_token)
            enqueued = time.perf_counter()
            _mps_sync()
            elapsed = time.perf_counter() - start
            return Replay((prefill_logits, output.logits[:, -1, :]), torch.cat(tokens, dim=1), elapsed, len(tokens),
                          {"ttft_s": ttft, "decode_s": elapsed - ttft,
                           "final_sync_s": time.perf_counter() - enqueued,
                           "mps_allocated_bytes": torch.mps.current_allocated_memory(),
                           "mps_driver_bytes": torch.mps.driver_allocated_memory()})

        cases.append(Case(f"context-{length}", run))
    key = ModelKey(repo, local.name, "mps:" + platform.machine(),
                   {dep: metadata.version(dep) for dep in ("torch", "transformers", "helion")},
                   {"dtype": "float16", "lengths": [96, 512], "new_tokens": 24})
    decision = choose(model, key, [arm], cases)
    hook_calls = []
    handle = layers[0].register_forward_hook(lambda *_: hook_calls.append("normalization"))
    restore = installer(model)
    hook_error = None
    try:
        probe = torch.ones(1, 1, layers[0].weight.numel(), device="mps", dtype=torch.float16)
        layers[0](probe)
        _mps_sync()
    except Exception as exc:
        hook_error = f"{type(exc).__name__}: {exc}"
    finally:
        restore()
        handle.remove()
    if hook_calls != ["normalization"] and decision["winner"] == arm.id:
        decision.update(winner="builtin", label="Built-in", version="", hook_error=hook_error or "Forward hook absent")
    return {"status": "measured", "oracle": "unmodified Transformers Llama forwards and exact greedy stream",
            "download_or_cache_s": download, "model_load_s": load,
            "bytes_per_token_floor": sum(p.nbytes for p in model.parameters()),
            "replacement_hook_calls": hook_calls, "replacement_hook_error": hook_error, "decision": decision}


def _hybrid_fixture(device="mps"):
    import torch
    from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForCausalLM
    from bistro_local.engine.execution import KVSettings
    from bistro_local.engine.rpc import LoadSpec

    torch.manual_seed(17)
    cfg = Qwen3_5TextConfig(hidden_size=256, intermediate_size=384, vocab_size=256,
                           num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
                           head_dim=64, layer_types=["linear_attention", "full_attention"],
                           linear_key_head_dim=128, linear_value_head_dim=128,
                           linear_num_key_heads=1, linear_num_value_heads=2)
    model = Qwen3_5ForCausalLM(cfg).eval().to(device=device, dtype=torch.float16)

    def tokenizer(prompt, *, max_length, **_):
        ids = [4 + n % 251 for n, _ in enumerate(prompt.split())][:max_length]
        return SimpleNamespace(input_ids=torch.tensor([ids], dtype=torch.long))

    bundle = SimpleNamespace(model=model, modality="text", runtime=f"torch · {device}", config=cfg,
                             tokenizer=tokenizer, _engine_context=640)
    cache = KVSettings(format="full", reuse=False, disk=False)
    spec = LoadSpec("fixture/qwen3.5", backend=f"torch-{device}", precision="fp16", kernel_policy="auto")
    ids = torch.arange(8, 40, device=device).view(1, -1)
    return bundle, cache, spec, ids


def _engine_integration(root, name):
    import torch
    from bistro_local.engine.execution import _attach_kernel_choice, release_kernel_choice
    from bistro_local.kernels import metal_candidates

    bundle, cache, spec, ids = _hybrid_fixture()
    model = bundle.model
    expected = metal_candidates._run(model, bundle, cache.describe(), ids, None)
    try:
        _attach_kernel_choice(bundle, "torch", cache, {"mode": "off"}, spec, None)
        decision = bundle._engine_kernel_choice
        reports = decision.get("rows", [])
        if not any(row["id"] == "helion-gated-rms" for row in reports):
            raise AssertionError(f"Helion candidate not exercised: {decision.get('reason') or decision.get('rows')}")
        seen = []
        norm = model.model.layers[0].linear_attn.norm
        handle = norm.register_forward_hook(lambda *_: seen.append("gated_norm"))
        try:
            measured = metal_candidates._run(model, bundle, cache.describe(), ids, None)
        finally:
            handle.remove()
        tokens_match = bool(torch.equal(expected.tokens, measured.tokens))
        return {"status": "measured" if tokens_match and seen else "failed",
                "oracle": "same synthetic Qwen3.5 architecture, built-in cache, exact greedy tokens and norm hook",
                "decision": decision, "held_out_tokens_match": tokens_match, "norm_hook_calls": len(seen)}
    finally:
        release_kernel_choice(bundle)


def _maxsim(root, name):
    import torch
    from bistro_local.representations import maxsim_scores
    from sol_k1_cases import rand

    q, d = rand(2, 24, 128), rand(2, 64, 96, 128)
    ql, dl = [21, 24], [[91] * 64, [96] * 63 + [0]]
    dr, qr = torch.tensor(dl, device="mps"), torch.tensor(ql, device="mps")
    positions = torch.arange(96, device="mps")
    qmask = torch.arange(24, device="mps") < qr[:, None]

    def reference():
        dots = torch.einsum("bqd,bktd->bkqt", q.float(), d.float())
        return dots.masked_fill(positions >= dr[..., None, None], -torch.inf).amax(-1).masked_fill(
            ~qmask[:, None, :], 0).sum(-1).masked_fill(dr == 0, -torch.inf)

    row = _bench(reference, {"direct": lambda: maxsim_scores(q, d, ql, dl)}, (), _mps_sync,
                 q.nbytes + d.nbytes, _mps_bandwidth())
    return {"status": "measured", "oracle": ORACLES["erikkaum/maxsim"], "cases": {"masked": row}}


def _overlay_env(root):
    environment = os.environ.copy()
    paths = [root / "overlay", Path(__file__).resolve().parents[2]]
    environment["PYTHONPATH"] = os.pathsep.join(str(p) for p in paths)
    for key, path in {"HF_HOME": "hf", "HF_HUB_CACHE": "hf/hub", "HF_XET_CACHE": "hf/xet",
                      "TRANSFORMERS_CACHE": "hf/hub", "BISTRO_SETTINGS_DIR": "bistro/settings",
                      "BISTRO_LOCAL_ROOT": "bistro/root", "BISTRO_FAST_DIR": "bistro/fast",
                      "BISTRO_WORK_DIR": "bistro/work", "TORCHINDUCTOR_CACHE_DIR": "inductor",
                      "HELION_CACHE_DIR": "helion", "XDG_CACHE_HOME": "cache",
                      "TMPDIR": "tmp"}.items():
        folder = root / path
        folder.mkdir(parents=True, exist_ok=True)
        environment[key] = str(folder)
    environment.update(HF_HUB_DISABLE_IMPLICIT_TOKEN="1", PYTHONDONTWRITEBYTECODE="1",
                       PYTORCH_ENABLE_MPS_FALLBACK="0", HELION_AUTOTUNE_CACHE="LocalAutotuneCache",
                       HELION_AOT_MODE="evaluate")
    return environment


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--suite", choices=("hub", "helion", "mlx", "model", "integration"), required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--only", help="Run one candidate from the suite")
    parser.add_argument("--worker", help=argparse.SUPPRESS)
    args = parser.parse_args()
    root = args.root.resolve()
    if args.worker:
        try:
            trial = {"hub": _hub, "helion": _helion, "mlx": _mlx, "model": _model,
                     "integration": _engine_integration if args.worker == "chooser" else _maxsim}[args.suite]
            if args.suite == "mlx":
                record = trial(root, args.worker)
            else:
                import torch
                if not torch.backends.mps.is_available():
                    raise RuntimeError("Metal is unavailable to this process")
                torch.manual_seed(329)
                with torch.inference_mode():
                    record = trial(root, args.worker)
        except Exception:
            record = {"status": "error", "error": traceback.format_exc()}
        _save(args.out, record)
        return

    env = _overlay_env(root)
    names = tuple({"hub": ORACLES, "helion": HELION, "mlx": ("mlx-rms", "mlx-quant"), "model": ("llama-rms",),
                   "integration": ("chooser", "maxsim")}[args.suite])
    if args.only and args.only not in names:
        parser.error("--only must name a candidate in the selected suite")
    if args.only:
        names = (args.only,)
    packages = sorted(metadata.distributions(path=[str(root / "overlay")]), key=lambda d: d.metadata["Name"])
    try:
        setup = json.loads((root / "metadata" / "setup.json").read_text())
    except OSError:
        setup = {}
    report = {"suite": args.suite, "host": platform.platform(), "scratch_setup": setup,
              "overlay": {d.metadata["Name"]: d.version for d in packages},
              "runtime": {name: metadata.version(name) for name in ("torch", "mlx", "transformers")},
              "timing": "completion wait measures host synchronization, including GPU work. It is not a GPU trace.",
              "results": {}}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    child = root / ("worker-" + args.suite + ".json")
    with Path("/tmp/bistro-gpu.lock").open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        for name in names:
            child.unlink(missing_ok=True)
            command = [sys.executable, "-B", __file__, "--root", str(root), "--suite", args.suite,
                       "--worker", name, "--out", str(child)]
            start = time.perf_counter()
            try:
                process = subprocess.run(command, capture_output=True, text=True, env=env,
                                         timeout=300 if args.suite == "model" else 125)
                row = (json.loads(child.read_text()) if process.returncode == 0 and child.is_file() else
                       {"status": "worker aborted", "exit": process.returncode, "stderr": process.stderr[-4000:]})
            except subprocess.TimeoutExpired:
                row = {"status": "worker timed out"}
            row["wall_s"] = time.perf_counter() - start
            row.setdefault("oracle", ORACLES.get(name) or HELION.get(name))
            report["results"][name] = row
            _save(args.out, report)
            print(f"{name}: {row['status']} ({row['wall_s']:.1f}s)", flush=True)
    print(f"{len(report['results'])} rows -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
