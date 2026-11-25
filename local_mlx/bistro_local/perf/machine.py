"""Bounded machine probes. Rates are cached by device, runtime and volume."""
from __future__ import annotations

import fcntl
import hashlib
import json
import os
import platform
import sys
import tempfile
import time
from functools import lru_cache
from importlib import metadata
from pathlib import Path

from . import topology
from .measurement import Measurement
from .trace import number

RATE_KEYS = ("memory_Bps", "disk_Bps", "page_cache_Bps", "launch_s", "round_trip_s", "fence_s")
DTYPES = ("float16", "bfloat16", "float32")
MPS_PACKED = {"mps_int4": 64, "mps_int4-g32": 32, "mps_int4-g128": 128}
MLX_PACKED = {"affine4": ("affine", 4, 64), "affine8": ("affine", 8, 64),
              "mxfp4": ("mxfp4", 4, 32), "mxfp8": ("mxfp8", 8, 32), "nvfp4": ("nvfp4", 4, 16)}
MIB = 1 << 20


def rate(value, source):
    return {"value": number(value, "rate"), "source": source}


@lru_cache(maxsize=16)
def _version(package):
    try:
        return metadata.version(package)
    except metadata.PackageNotFoundError:
        return ""


def _identity(backend, storage, probe_version):
    from .. import macmon

    chip = macmon.CHIP if sys.platform == "darwin" else platform.processor() or platform.machine()
    torch = sys.modules.get("torch")
    if backend == "cuda" and torch is not None:
        chip = torch.cuda.get_device_name() if torch.cuda.is_available() else chip
    versions = {"system": platform.platform(), "runtime": _version("mlx" if backend == "mlx" else "torch"),
                "probe": probe_version}
    try:
        volume = os.stat(storage).st_dev
    except OSError:
        volume = None
    return {"schema": 1, "device": f"{backend}:{chip}", "versions": versions, "storage_device": volume}


def _memory(backend):
    from ..headroom import host

    data = host()
    cap, spare = data["total"], max(0, data["headroom"])
    source = "Bistro host headroom after reserve"
    try:
        if backend == "mps" and (torch := sys.modules.get("torch")) and torch.mps.is_available():
            cap = torch.mps.recommended_max_memory()
            spare = min(spare, max(0, cap - torch.mps.driver_allocated_memory()))
            source += " and remaining Metal recommended working set"
        elif backend == "mlx" and (mx := sys.modules.get("mlx.core")) and mx.metal.is_available():
            cap = mx.device_info().get("max_recommended_working_set_size") or cap
            spare = min(spare, max(0, cap - mx.get_active_memory()))
            source += " and remaining MLX recommended working set"
        elif backend == "cuda":
            torch = sys.modules.get("torch")
            if torch is not None and torch.cuda.is_available():
                spare, cap = torch.cuda.mem_get_info()
                source = "CUDA cudaMemGetInfo"
            else:
                return dict(capacity_bytes=None, available_bytes=None, source="CUDA memory sample unavailable")
    except (RuntimeError, AttributeError):
        pass
    return dict(capacity_bytes=cap or None, available_bytes=spare, source=source)


def _location(backend, storage, cache_dir, probe_version="4"):
    if cache_dir is None:
        from ..paths import SETTINGS_DIR

        cache_dir = SETTINGS_DIR / "machine-facts"
    identity = _identity(backend, storage, probe_version)
    key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:24]
    return identity, Path(cache_dir) / f"{key}.json"


def _empty_rates():
    return dict.fromkeys(RATE_KEYS) | {"matmul_Fps": {}}


def _candidate_states(backend):
    if backend != "mps":
        return {}
    from ..kernels import mfa

    return {"umfa": mfa.status()}


def load(backend, storage, cache_dir=None):
    """Read prior measurements without importing a device runtime or running a probe."""
    identity, _ = _location(backend, storage, cache_dir)
    rates = _empty_rates()
    graph = topology.describe(backend, identity["storage_device"])
    found = False
    for version in ("4", "3"):
        expected, path = _location(backend, storage, cache_dir, version)
        try:
            cache = json.loads(path.read_text())
            if not all(cache.get(k) == v for k, v in expected.items()):
                continue
            stored = cache["rates"]
            rates.update({key: stored[key] for key in rates})
            if cache.get("topology", {}).get("schema") == 1:
                graph = cache["topology"]
            identity, found = expected, True
            break
        except (OSError, ValueError, TypeError, KeyError, AttributeError):
            continue
    return dict(identity, rates=rates, topology=graph, memory=_memory(backend),
                candidates=_candidate_states(backend), cached=found)


def _calibrate(work, sync, source, *, batch=1, traffic=None, warm_s=0., prepare=lambda: None):
    """Record synchronized wall measurements and their finite-look uncertainty."""
    def run():
        for _ in range(batch):
            work()
        sync()

    end = time.perf_counter() + warm_s
    run()
    while time.perf_counter() < end:
        run()
    samples = []
    plan = Measurement()
    deadline = time.perf_counter() + plan.budget_s
    for look in plan.looks:
        while len(samples) < look and time.perf_counter() < deadline:
            run()  # Untimed lead for the same path.
            prepare()
            start = time.perf_counter()
            run()
            seconds = (time.perf_counter() - start) / batch
            samples.append(seconds if traffic is None else traffic / seconds)
        interval = plan.interval(samples)
        if interval["resolved"] or time.perf_counter() >= deadline:
            break
    status = "resolved" if interval["resolved"] else "budget_expired" if len(samples) < plan.looks[-1] else "unresolved"
    return dict(rate(interval["median"], source), interval=interval, status=status,
                timed_batch=batch, clock="unverified" if warm_s else None)


def _disk(directory):
    length = 64 * MIB
    block = 4 * MIB
    with tempfile.NamedTemporaryFile(dir=directory) as scratch:
        if sys.platform == "darwin":
            # XNU bsd/sys/fcntl.h. Bypass the file cache on this descriptor.
            fcntl.fcntl(scratch.fileno(), getattr(fcntl, "F_NOCACHE", 48), 1)
        for _ in range(length // block):
            scratch.write(os.urandom(block))
        scratch.flush()
        os.fsync(scratch.fileno())

        def read(fd):
            for offset in range(0, length, block):
                if len(os.pread(fd, block, offset)) != block:
                    raise OSError("Short sequential read")

        disk = None
        if sys.platform == "darwin":
            disk = _calibrate(lambda: read(scratch.fileno()), lambda: None,
                              "64 MiB sequential pread, Darwin F_NOCACHE", traffic=length)
        elif hasattr(os, "posix_fadvise"):
            def evict():
                os.posix_fadvise(scratch.fileno(), 0, length, os.POSIX_FADV_DONTNEED)

            disk = _calibrate(lambda: read(scratch.fileno()), lambda: None,
                              "64 MiB sequential pread after POSIX_FADV_DONTNEED advisory",
                              traffic=length, prepare=evict)
        with open(scratch.name, "rb") as warm:
            page = _calibrate(lambda: read(warm.fileno()), lambda: None,
                              "64 MiB warmed sequential pread into userspace", traffic=length)
        return disk, page


def _matmuls(rates, errors, setup, sync, source, formats, warm_s):
    for dtype in formats:
        for phase, rows in (("decode", 1), ("prefill", 128)):
            key = f"{dtype}:{phase}"
            try:
                fn, label = setup(dtype, rows)
                rates[key] = _calibrate(fn, sync, f"{source} {label}, {rows}×1024×2048, synchronized batch",
                                        batch=5, traffic=2 * rows * 1024 * 2048, warm_s=warm_s)
            except (RuntimeError, ValueError, AttributeError, TypeError, NotImplementedError) as exc:
                rates[key] = None
                errors[key] = str(exc)


def _torch(backend, rates, errors):
    import torch

    if backend != "cpu" and not getattr(torch, backend).is_available():
        raise RuntimeError(f"{backend} device unavailable")
    sync = getattr(torch, backend).synchronize if backend != "cpu" else lambda: None
    warm_s = .15 if backend != "cpu" else 0.
    with torch.inference_mode():
        n = 32 * MIB
        src = torch.ones(n, dtype=torch.uint8, device=backend)
        dest = torch.empty_like(src)
        rates["memory_Bps"] = _calibrate(lambda: dest.copy_(src), sync,
                                        f"Torch {backend} 32 MiB copy, read plus write",
                                        batch=4, traffic=2 * n, warm_s=warm_s)
        del src, dest

        def matmul(dtype, rows):
            if dtype in MPS_PACKED:
                from ..kernels.mps_int4 import Int4Linear

                x = torch.randn(rows, 1024, dtype=torch.float16, device=backend)
                linear = torch.nn.Linear(1024, 2048, bias=False, dtype=x.dtype, device=backend)
                packed = Int4Linear(linear, group=MPS_PACKED[dtype], search=False)
                operation = "GEMV" if rows == 1 else "dequantize + dense"
                return lambda: packed(x), f"Bistro INT4 g{packed.group} {operation}"
            kind = getattr(torch, dtype)
            x = torch.randn(rows, 1024, dtype=kind, device=backend)
            w = torch.randn(2048, 1024, dtype=kind, device=backend)
            return lambda: x @ w.T, dtype

        formats = DTYPES + (tuple(MPS_PACKED) if backend == "mps" else ())
        _matmuls(rates["matmul_Fps"], errors, matmul, sync, f"Torch {backend}", formats, warm_s)
        if backend != "cpu":
            rates["fence_s"] = _calibrate(sync, lambda: None, f"Torch {backend} idle queue fence", batch=32)
        if backend == "mps":
            try:
                shader = torch.mps.compile_shader("""
                    #include <metal_stdlib>
                    using namespace metal;
                    kernel void empty_op(uint i [[thread_position_in_grid]]) {}
                    kernel void tiny(device uint* out [[buffer(0)]]) { out[0] = 1u; }
                """)
                scalar = torch.zeros(1, dtype=torch.int32, device=backend)
                rates["launch_s"] = _calibrate(lambda: shader.empty_op(threads=1), sync,
                                               "MPS empty shader, amortized end fence", batch=128, warm_s=warm_s)
                rates["round_trip_s"] = _calibrate(lambda: (shader.tiny(scalar, threads=1), scalar.item()), sync,
                                                   "MPS one shader, scalar read to host", warm_s=warm_s)
            except (RuntimeError, AttributeError, TypeError) as exc:
                errors["dispatch"] = str(exc)
        elif backend == "cuda":
            scalar = torch.ones(1, device=backend)
            rates["round_trip_s"] = _calibrate(lambda: (scalar.add_(1), scalar.item()), sync,
                                               "CUDA scalar increment and read to host", warm_s=warm_s)


def _mlx(rates, errors):
    import mlx.core as mx

    if not mx.metal.is_available():
        raise RuntimeError("MLX Metal unavailable")
    with mx.stream(mx.gpu):
        _mlx_metal(mx, rates, errors)


def _mlx_metal(mx, rates, errors):
    n = 8 * MIB
    src = mx.ones((n,), dtype=mx.float32)
    mx.eval(src)
    copy = mx.fast.metal_kernel(name="bistro_probe_copy", input_names=["src"], output_names=["dst"],
                               source="uint i = thread_position_in_grid.x; dst[i] = src[i];")
    pending = []

    def dispatch():
        pending.append(copy(inputs=[src], grid=(n, 1, 1), threadgroup=(256, 1, 1),
                            output_shapes=[src.shape], output_dtypes=[src.dtype])[0])

    def drain():
        mx.eval(*pending)
        pending.clear()

    rates["memory_Bps"] = _calibrate(dispatch, drain, "MLX Metal 32 MiB copy, read plus write",
                                    batch=4, traffic=2 * n * 4, warm_s=.15)
    tiny = mx.fast.metal_kernel(name="bistro_probe_tiny", input_names=["src"], output_names=["dst"],
                               source="dst[0] = src[0];")
    empty = mx.fast.metal_kernel(name="bistro_probe_empty", input_names=["src"], output_names=["dst"],
                                source="(void)thread_position_in_grid.x;")
    scalar = mx.ones((1,))
    mx.eval(scalar)

    def queue(shader):
        return shader(inputs=[scalar], grid=(1, 1, 1), threadgroup=(1, 1, 1),
                      output_shapes=[(1,)], output_dtypes=[scalar.dtype])[0]

    rates["launch_s"] = _calibrate(lambda: pending.append(queue(empty)), drain,
                                   "MLX empty Metal kernel, graph evaluation and amortized fence", batch=128, warm_s=.15)
    rates["round_trip_s"] = _calibrate(lambda: queue(tiny).item(), lambda: None,
                                       "MLX one Metal kernel, scalar read to host", warm_s=.15)
    rates["fence_s"] = _calibrate(mx.synchronize, lambda: None, "MLX idle GPU stream fence", batch=32)

    def matmul(dtype, rows):
        kind = mx.float16 if dtype in MLX_PACKED else getattr(mx, dtype)
        x = mx.random.normal((rows, 1024)).astype(kind)
        w = mx.random.normal((2048, 1024)).astype(kind)
        if dtype in MLX_PACKED:
            mode, bits, group = MLX_PACKED[dtype]
            weights = mx.quantize(w, bits=bits, group_size=group, mode=mode)
            mx.eval(x, *weights)
            return (lambda: pending.append(mx.quantized_matmul(x, *weights, transpose=True, bits=bits,
                                                              group_size=group, mode=mode)), f"{mode} q{bits} g{group}")
        rhs = w.T
        mx.eval(x, rhs)
        return lambda: pending.append(x @ rhs), dtype

    _matmuls(rates["matmul_Fps"], errors, matmul, drain, "MLX Metal", DTYPES + tuple(MLX_PACKED), .15)


def probe(backend, directory, *, cache_dir=None, refresh=False):
    """Run short in-process probes on the named backend with isolated disk I/O."""
    from ..tuner import _atomic_write_bytes

    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    row = load(backend, directory, cache_dir)
    if row["cached"] and row["versions"]["probe"] == "4" and not refresh:
        return row
    device_probe = _mlx if backend == "mlx" else lambda rates, errors: _torch(backend, rates, errors)
    rates, errors = _empty_rates(), {}
    try:
        device_probe(rates, errors)
    except (RuntimeError, OSError, TypeError, AttributeError, ImportError) as exc:
        errors["device"] = str(exc)
    try:
        rates["disk_Bps"], rates["page_cache_Bps"] = _disk(directory)
    except OSError as exc:
        errors["disk"] = str(exc)
    graph, error = topology.probe(backend, directory)
    if error:
        errors["topology"] = error
    identity, path = _location(backend, directory, cache_dir)
    row.update(identity, rates=rates, errors=errors, topology=graph, cached=False,
               memory=_memory(backend), candidates=_candidate_states(backend))
    if "device" not in errors and rates["memory_Bps"]:
        path.parent.mkdir(parents=True, exist_ok=True)
        _atomic_write_bytes(path, json.dumps(dict(identity, rates=rates, topology=graph), allow_nan=False).encode())
    return row
