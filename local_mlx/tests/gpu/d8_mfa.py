"""D8: Universal Metal Flash Attention on this Mac's Metal GPU.

Checks, in order:
  probe   the isolated child check passes for this Torch/OS/build and the
          extension loads; `is_available()` is a cached read, not a probe.
  parity  UMFA against PyTorch's own SDPA on decode (GQA), causal prefill,
          left-padded bool and additive masks, bf16 and fp32, plus a check
          that the process-wide aten override matches a direct call.
  stress  32K prefill (no mask), 2K decode with a left-padded mask, a mask
          past the expansion cap (must fall back, not OOM), memory and time.
  model   SmolLM2-135M (9 query / 3 KV heads) greedy decode with and without
          UMFA in separate processes: greedy tokens, teacher-forced KL,
          time to first token, decode tok/s, MPS memory.

Every measured arm runs under the shared GPU lock (`p1_matrix.lock()`).
Run with `local_mlx/.venv/bin/python -B local_mlx/tests/gpu/d8_mfa.py`.
Writes the receipt to `scratchpad/runs/d8-mfa.json`.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
LOCAL = REPO / "local_mlx"
sys.path[:0] = [str(LOCAL), str(REPO)]

SCRATCH = Path("/private/tmp/bistro-mfa")
MODEL = "HuggingFaceTB/SmolLM2-135M"
MODEL_HUB = SCRATCH / "hub"
PY = sys.executable


def _env() -> dict:
    return dict(
        os.environ,
        PYTHONPATH=os.pathsep.join([str(LOCAL), str(REPO)]),
        HF_HUB_CACHE=str(MODEL_HUB),
        TOKENIZERS_PARALLELISM="false",
        PYTHONDONTWRITEBYTECODE="1",
    )


def _run(args: list[str], *, timeout: float = 900) -> dict:
    import subprocess

    t0 = time.perf_counter()
    proc = subprocess.run([PY, "-B", str(Path(__file__).resolve()), *args],
                          capture_output=True, text=True, env=_env(), timeout=timeout)
    out = {"returncode": proc.returncode, "elapsed_s": round(time.perf_counter() - t0, 2),
           "stderr_tail": (proc.stderr or "").strip().splitlines()[-6:]}
    for line in reversed((proc.stdout or "").splitlines()):
        if line.startswith("__D8__:"):
            out.update(json.loads(line[len("__D8__:"):]))
            break
    return out


# ----------------------------------------------------------------------------------------------- stages
def stage_probe(out: Path) -> dict:
    """Use the app's own settings so MANAGER reads the same verdict."""
    import torch
    from bistro_local.kernels import mfa

    t0 = time.perf_counter()
    before = mfa.status()
    verdict = mfa.probe_safe(force=True)
    probe_s = time.perf_counter() - t0
    available = mfa.is_available()
    after = mfa.status()
    # is_available() is now a cached read: time 2,000 calls.
    t1 = time.perf_counter()
    for _ in range(2000):
        mfa.is_available()
    per_call_us = (time.perf_counter() - t1) / 2000 * 1e6
    return {
        "before": before, "verdict": verdict, "probe_s": round(probe_s, 2),
        "available": available, "after": after,
        "is_available_us": round(per_call_us, 3),
        "mps": bool(torch.backends.mps.is_available()),
    }


def _parity_cases(torch, dt):
    def rnd(*s):
        return torch.randn(*s, device="mps", dtype=dt)

    qd = torch.randn(1, 9, 1, 64, device="mps", dtype=dt)
    kd = torch.randn(1, 3, 512, 64, device="mps", dtype=dt)
    vd = torch.randn(1, 3, 512, 64, device="mps", dtype=dt)
    qp = torch.randn(1, 9, 512, 64, device="mps", dtype=dt)
    kp = torch.randn(1, 3, 512, 64, device="mps", dtype=dt)
    vp = torch.randn(1, 3, 512, 64, device="mps", dtype=dt)
    qc = torch.randn(1, 4, 64, 64, device="mps", dtype=dt)
    kc = torch.randn(1, 2, 512, 64, device="mps", dtype=dt)
    vc = torch.randn(1, 2, 512, 64, device="mps", dtype=dt)
    mask_b = torch.zeros(1, 1, 64, 512, dtype=torch.bool, device="mps")
    mask_b[..., 448:] = True
    mask_a = torch.full((1, 1, 64, 512), -65504.0, dtype=dt, device="mps")
    mask_a[..., 448:] = 0
    return {
        "decode-gqa-1x512": (qd, kd, vd, dict(is_causal=False, enable_gqa=True)),
        "prefill-causal-512": (qp, kp, vp, dict(is_causal=True, enable_gqa=True)),
        "cross-short-q": (qc, kc, vc, dict(enable_gqa=True)),
        "left-padded-bool": (qc, kc, vc, dict(attn_mask=mask_b, enable_gqa=True)),
        "left-padded-additive": (qc, kc, vc, dict(attn_mask=mask_a, enable_gqa=True)),
        "plain-mha-64": (rnd(1, 2, 64, 64), rnd(1, 2, 64, 64), rnd(1, 2, 64, 64), dict(is_causal=True)),
    }


def stage_parity(out: Path) -> dict:
    import torch
    import torch.nn.functional as F

    torch.manual_seed(0)
    # References first: loading the extension replaces aten's MPS SDPA for the
    # whole process, so every native reference is materialised before it loads.
    dtypes = (("fp16", torch.float16), ("bf16", torch.bfloat16), ("fp32", torch.float32))
    cases = {label: _parity_cases(torch, dt) for label, dt in dtypes}
    refs = {label: {n: F.scaled_dot_product_attention(q, k, v, **kw) for n, (q, k, v, kw) in cs.items()}
            for label, cs in cases.items()}
    torch.mps.synchronize()

    from bistro_local.kernels import mfa
    assert mfa.is_available(), "probe did not admit UMFA"
    import metal_sdpa_extension as ext

    result = {"cases": {}}
    for label, _ in dtypes:
        row, tol = {}, (1e-4 if label == "fp32" else 0.02)
        for n, (q, k, v, kw) in cases[label].items():
            got = ext.metal_scaled_dot_product_attention(q, k, v, **kw)
            aten = F.scaled_dot_product_attention(q, k, v, **kw)
            torch.mps.synchronize()
            diff = (got.float() - refs[label][n].float()).abs()
            rel = float(diff.mean() / refs[label][n].float().abs().mean().clamp_min(1e-6))
            rms = float(diff.pow(2).mean().sqrt() / refs[label][n].float().pow(2).mean().sqrt().clamp_min(1e-6))
            row[n] = {"rel_mean": round(rel, 6), "rel_rms": round(rms, 6),
                      "max_abs": round(float(diff.max()), 6), "finite": bool(torch.isfinite(got).all()),
                      "ok": bool(torch.isfinite(got).all() and rel <= tol and rms <= tol),
                      "direct_equals_aten": bool(torch.equal(got, aten))}
        result["cases"][label] = row
    result["dispatch"] = ext.get_dispatch_stats()
    result["ok"] = all(c["ok"] for rows in result["cases"].values() for c in rows.values())
    return result


def _stress_call(torch, impl: str, kind: str) -> dict:
    dt = torch.float16
    H, K = 9, 3
    if kind == "prefill-32k":
        # One head keeps the native reference's transient score matrix
        # bounded; head counts are covered at 512 and by the real model.
        L = 32768
        q = torch.randn(1, 1, L, 64, device="mps", dtype=dt)
        k = torch.randn(1, 1, L, 64, device="mps", dtype=dt)
        v = torch.randn(1, 1, L, 64, device="mps", dtype=dt)
        fn = lambda: torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=True)
    elif kind == "decode-2k-leftpad":
        L = 2048
        q = torch.randn(1, H, 1, 64, device="mps", dtype=dt)
        k = torch.randn(1, K, L, 64, device="mps", dtype=dt)
        v = torch.randn(1, K, L, 64, device="mps", dtype=dt)
        m = torch.zeros(1, 1, 1, L, dtype=torch.bool, device="mps")
        m[..., 1024:] = True
        fn = lambda: torch.nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=m, enable_gqa=True)
    elif kind == "mask-past-cap":
        L = 4096
        H2 = 9
        q = torch.randn(1, H2, L, 64, device="mps", dtype=dt)
        k = torch.randn(1, H2, L, 64, device="mps", dtype=dt)
        v = torch.randn(1, H2, L, 64, device="mps", dtype=dt)
        m = torch.zeros(1, 1, L, L, dtype=torch.bool, device="mps")
        m[..., L // 2:] = True
        fn = lambda: torch.nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=m)
    else:
        raise ValueError(kind)
    if impl == "umfa":
        from bistro_local.kernels import mfa
        assert mfa.is_available()
    # Warm the kernel/pipeline first: a first call pays Metal compilation, which
    # is not what this stage measures.
    fn()
    torch.mps.synchronize()
    base = torch.mps.driver_allocated_memory()
    t0 = time.perf_counter()
    o = fn()
    torch.mps.synchronize()
    sec = time.perf_counter() - t0
    peak = torch.mps.driver_allocated_memory()
    out = {"impl": impl, "kind": kind, "seconds": round(sec, 3),
           "driver_delta_gb": round((peak - base) / (1 << 30), 3),
           "driver_after_gb": round(peak / (1 << 30), 3),
           "finite": bool(torch.isfinite(o).all()), "shape": list(o.shape)}
    if impl == "umfa":
        import metal_sdpa_extension as ext
        out["dispatch"] = ext.get_dispatch_stats()
    return out


def stage_stress(out: Path, kind: str, impl: str) -> dict:
    import torch
    return _stress_call(torch, impl, kind)


PROMPT = ("A refrigerator does not make cold; it moves heat from the food to the room. "
          "The compressor squeezes a refrigerant gas until it is hot, and the coils at the "
          "back of the cabinet shed that heat into the air. The cooled liquid then passes "
          "through a narrow valve into the evaporator, where the pressure drops and it boils.")


def stage_model(out: Path, arm: str) -> dict:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.manual_seed(0)
    if arm == "umfa":
        from bistro_local.kernels import mfa
        assert mfa.is_available(), "probe did not admit UMFA"
        import metal_sdpa_extension as ext
    path = MODEL_HUB / ("models--" + MODEL.replace("/", "--"))
    snap = next((path / "snapshots").glob("*"), None)
    if snap is None:   # benchmark download into scratch, never into the library
        from huggingface_hub import snapshot_download
        snap = Path(snapshot_download(MODEL, cache_dir=str(MODEL_HUB),
                                      allow_patterns=["*.json", "*.safetensors", "*.txt"]))
    tok = AutoTokenizer.from_pretrained(str(snap), local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        str(snap), dtype=torch.float16, attn_implementation="sdpa", local_files_only=True
    ).eval().to("mps")
    ids = tok(PROMPT, return_tensors="pt", add_special_tokens=False).input_ids[:, :64].to("mps")
    with torch.inference_mode():
        torch.mps.synchronize()
        t0 = time.perf_counter()
        o = model(ids, use_cache=True)
        torch.mps.synchronize()
        ttft = time.perf_counter() - t0
        past, nxt = o.past_key_values, o.logits[:, -1].argmax(-1, keepdim=True)
        tokens = [int(nxt)]
        t1 = time.perf_counter()
        for _ in range(63):
            o = model(nxt, past_key_values=past, use_cache=True)
            past = o.past_key_values
            nxt = o.logits[:, -1].argmax(-1, keepdim=True)
            tokens.append(int(nxt))
        torch.mps.synchronize()
        decode_s = time.perf_counter() - t1
        # teacher-forced logits over a fixed continuation, identical in both
        # arms, so the KL compares the same positions even if greedy departs at
        # a near-tie.
        fixed = tok(PROMPT + " The thermostat switches the compressor off once the cabinet is cold enough, "
                    "and back on when it warms.", return_tensors="pt", add_special_tokens=False).input_ids
        logits = model(fixed[:, :96].to("mps")).logits.float().cpu()
    result = {
        "arm": arm, "ttft_s": round(ttft, 3), "decode_s": round(decode_s, 3),
        "decode_tok_s": round(63 / decode_s, 2), "tokens": tokens,
        "driver_after_gb": round(torch.mps.driver_allocated_memory() / (1 << 30), 3),
        "logits": str(out.with_suffix(f".{arm}.pt")),
        "params_m": round(sum(p.numel() for p in model.parameters()) / 1e6, 1),
    }
    torch.save(logits, result["logits"])
    if arm == "umfa":
        result["dispatch"] = ext.get_dispatch_stats()
    return result


# ---------------------------------------------------------------------------------------------- parent
def compare_arms(nat: dict, umfa: dict) -> dict:
    import torch

    a = torch.load(nat["logits"], map_location="cpu")
    b = torch.load(umfa["logits"], map_location="cpu")
    lp_a, lp_b = a.log_softmax(-1), b.log_softmax(-1)
    kl = (lp_a.exp() * (lp_a - lp_b)).sum(-1)  # KL(native || umfa), per row
    top_a, top_b = a.argmax(-1), b.argmax(-1)
    first = next((i for i, (x, y) in enumerate(zip(top_a[0].tolist(), top_b[0].tolist())) if x != y), None)
    margin = None
    if first is not None:
        row = a[0, first].topk(2).values
        margin = float(row[0] - row[1])
    return {
        "kl_mean": round(float(kl.mean()), 5),
        "kl_max_row": round(float(kl.max()), 5),
        "top1_agree": round(float((top_a == top_b).float().mean()), 4),
        "first_departure": first,
        "departure_margin": margin,
        "greedy_identical": nat["tokens"] == umfa["tokens"],
        "speed_ratio_umfa_over_sdpa": round(umfa["decode_tok_s"] / nat["decode_tok_s"], 3),
        "ttft_ratio": round(umfa["ttft_s"] / nat["ttft_s"], 3),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["probe", "parity", "stress", "model"], default=None)
    ap.add_argument("--kind", default="prefill-32k")
    ap.add_argument("--impl", default="umfa")
    ap.add_argument("--arm", default="umfa")
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args()

    if a.stage:
        if a.stage == "probe":
            payload = stage_probe(a.out)
        elif a.stage == "parity":
            payload = stage_parity(a.out)
        elif a.stage == "stress":
            payload = stage_stress(a.out, a.kind, a.impl)
        else:
            payload = stage_model(a.out, a.arm)
        print("__D8__:" + json.dumps(payload))
        return

    SCRATCH.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    try:
        from p1_matrix import lock  # noqa: E402
    except ImportError:
        from local_mlx.tests.gpu.p1_matrix import lock  # noqa: E402
    lease = lock()
    try:
        receipt = {"when": time.strftime("%Y-%m-%dT%H:%M:%S"), "python": sys.version.split()[0],
                   "torch": None, "release": None}
        import torch
        receipt["torch"] = torch.__version__
        import platform
        receipt["release"] = platform.platform()

        receipt["probe"] = _run(["--stage", "probe"])
        receipt["parity"] = _run(["--stage", "parity"])

        receipt["stress"] = {}
        for kind in ("prefill-32k", "decode-2k-leftpad", "mask-past-cap"):
            for impl in ("sdpa", "umfa"):
                key = f"{kind}/{impl}"
                receipt["stress"][key] = _run(["--stage", "stress", "--kind", kind, "--impl", impl])

        receipt["model"] = {}
        for arm in ("native", "umfa"):
            shot = SCRATCH / f"d8-{arm}"
            receipt["model"][arm] = _run(["--stage", "model", "--arm", arm, "--out", str(shot)])
        if all("logits" in receipt["model"][x] for x in ("native", "umfa")):
            receipt["compare"] = compare_arms(receipt["model"]["native"], receipt["model"]["umfa"])

        out = REPO / "scratchpad" / "runs" / "d8-mfa.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(receipt, indent=2) + "\n")
        print(f"receipt {out}")
        def ok(stage):
            return stage.get("returncode") == 0 and stage.get("ok", True) not in (False,)
        probe_ok = receipt["probe"].get("returncode") == 0 and bool(receipt["probe"].get("available"))
        parity_ok = receipt["parity"].get("ok") is True
        stress_ok = all(v.get("returncode") == 0 and v.get("finite") for v in receipt["stress"].values())
        model_ok = all(v.get("returncode") == 0 for v in receipt["model"].values())
        cmp = receipt.get("compare") or {}
        align_ok = bool(cmp) and cmp.get("kl_mean", 1) <= 0.08 and cmp.get("kl_max_row", 1) <= 1.0
        print(f"probe={probe_ok} parity={parity_ok} stress={stress_ok} model={model_ok} align={align_ok}")
        if not (probe_ok and parity_ok and stress_ok and model_ok and align_ok):
            raise SystemExit(1)
    finally:
        lease.rmdir()


if __name__ == "__main__":
    main()
