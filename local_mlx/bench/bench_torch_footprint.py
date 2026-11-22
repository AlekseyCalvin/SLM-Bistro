"""Exercise a complete, optionally APFS-compressed Torch copy without model downloads.

Run in fresh processes, using PYTHONPATH to select the package under test. This
checks representative capabilities; identical file hashes establish that the
compression itself has removed no operators, headers, source or debug tools.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import statistics
import time


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--expect-root", type=Path, required=True)
    args = parser.parse_args()
    t = time.perf_counter()
    import torch
    import torch.nn.functional as F
    import torch.utils.cpp_extension as cpp

    result = {
        "torch": torch.__version__, "path": torch.__file__,
        "import_s": time.perf_counter() - t, "checks": {}, "values": {},
        "cuda": torch.version.cuda, "hip": torch.version.hip,
        "distributed_built": torch.distributed.is_available(),
    }
    assert Path(torch.__file__).resolve().is_relative_to(args.expect_root.resolve())
    torch.set_num_threads(4)
    torch.manual_seed(371)

    def check(name, fn):
        t0 = time.perf_counter()
        try:
            result["values"][name] = fn()
            result["checks"][name] = {"ok": True, "s": time.perf_counter() - t0}
        except Exception as exc:
            result["checks"][name] = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
        print(name, result["checks"][name], flush=True)
        args.out.write_text(json.dumps(result, indent=2) + "\n")

    def train(dev):
        torch.manual_seed(371)
        model = torch.nn.Sequential(torch.nn.Linear(16, 32), torch.nn.GELU(), torch.nn.Linear(32, 4)).to(dev)
        x, y = torch.randn(8, 16).to(dev), torch.randn(8, 4).to(dev)
        seen = []
        hook = model[0].register_forward_hook(lambda m, a, o: seen.append(tuple(o.shape)))
        opt = torch.optim.AdamW(model.parameters(), lr=0.01)
        losses = []
        with torch.autograd.detect_anomaly():
            for _ in range(3):
                opt.zero_grad()
                loss = F.mse_loss(model(x), y)
                loss.backward()
                opt.step()
                losses.append(loss.item())
        hook.remove()
        assert len(seen) == 3 and losses[-1] < losses[0]
        return losses

    check("cpu_adamw_autograd_hooks_anomaly", lambda: train("cpu"))
    check("mps_adamw_autograd_hooks_anomaly", lambda: train("mps"))

    def attention():
        torch.manual_seed(372)
        q = torch.randn(1, 4, 32, 64, device="cpu").to("mps").requires_grad_()
        k = torch.randn(1, 2, 32, 64, device="cpu").to("mps").requires_grad_()
        v = torch.randn(1, 2, 32, 64, device="cpu").to("mps").requires_grad_()
        out = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
        out.square().mean().backward()
        assert all(torch.isfinite(a.grad).all().item() for a in (q, k, v))
        return [out[0, 0, 0, :4].tolist(), q.grad[0, 0, 1, :4].tolist()]

    check("mps_sdpa_gqa_backward", attention)

    def quant():
        from bistro_local.cpu_quant import Int4DynamicLinear, available
        assert available(), "KleidiAI unavailable"
        torch.manual_seed(373)
        lin = Int4DynamicLinear.from_linear(torch.nn.Linear(128, 64))
        y = lin(torch.randn(1, 128))
        assert torch.isfinite(y).all()
        return y[0, :8].tolist()

    check("cpu_kleidiai_dynamic_int4", quant)

    def compiler():
        x = torch.linspace(-1, 1, 256)
        fn = lambda a: (a * a).sin() + a
        compiled = torch.compile(fn, fullgraph=True)
        out = compiled(x)
        torch.testing.assert_close(out, fn(x))
        return out[:8].tolist()

    check("cpu_torch_compile_inductor", compiler)

    def shader():
        lib = torch.mps.compile_shader(
            "kernel void inc(device float* x, uint i [[thread_position_in_grid]]) { x[i] += 2.0f; }")
        x = torch.ones(16, device="mps")
        lib.inc(x)
        torch.mps.synchronize()
        assert x.cpu().tolist() == [3.0] * 16
        return x[:4].tolist()

    check("mps_custom_metal_shader", shader)

    def extension():
        lib = cpp.load_inline(
            name="bistro_footprint_op",
            cpp_sources='''
at::Tensor bistro_inc(const at::Tensor& x) { return x + 1; }
TORCH_LIBRARY(bistro_footprint, m) { m.def("inc(Tensor x) -> Tensor"); }
TORCH_LIBRARY_IMPL(bistro_footprint, CPU, m) { m.impl("inc", bistro_inc); }
''',
            functions=None, with_cuda=False, is_python_module=False,
            extra_cflags=["-O1"], verbose=False,
        )
        x = torch.arange(8, dtype=torch.float32)
        out = torch.ops.bistro_footprint.inc(x)
        assert torch.equal(out, x + 1)
        return out.tolist()

    check("custom_cpp_extension_headers_linking", extension)

    def profiler():
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU], record_shapes=True) as prof:
            with torch.profiler.record_function("bistro_footprint_probe"):
                torch.randn(16, 16).square().sum()
        keys = [e.key for e in prof.key_averages()]
        assert "bistro_footprint_probe" in keys and "aten::sum" in keys
        return sorted(keys)

    check("cpu_profiler", profiler)

    def timing(dev):
        torch.manual_seed(374)
        x, w = torch.randn(256, 256).to(dev), torch.randn(256, 256).to(dev)
        sync = torch.mps.synchronize if dev == "mps" else lambda: None
        for _ in range(5):
            x @ w
        sync()
        samples = []
        for _ in range(7):
            start = time.perf_counter()
            for _ in range(20):
                x @ w
            sync()
            samples.append((time.perf_counter() - start) / 20 * 1000)
        return {"median_ms": statistics.median(samples), "samples_ms": samples}

    check("cpu_warm_mm", lambda: timing("cpu"))
    check("mps_warm_mm", lambda: timing("mps"))
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    if not all(c["ok"] for c in result["checks"].values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
