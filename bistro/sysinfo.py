"""Hardware profile of the machine the Space landed on, plus an opt-in kernel/thread probe (`BISTRO_PROBE=1`).

`log_profile()` runs at startup: CPU model and ISA flags, caches, visible vs cgroup-granted cores, memory limit, THP
mode, VM product name, compilers and library versions, one short log line each. `probe()` times thread scaling on a
GEMM (with the cgroup's throttle counters) and the CPU matmul kernels each quantization scheme dispatches to, so the
Space reports which ones pay off on its own silicon."""
from __future__ import annotations

import os
import platform
import shutil
import subprocess
import time

import torch

from .telemetry import log_space

FLAG_KEYS = ("avx2", "fma", "avx512f", "avx512bw", "avx512vl", "avx512_vnni", "avx512_bf16", "avx512_fp16", "avx_vnni",
             "amx_tile", "amx_bf16", "amx_int8", "vaes", "gfni", "hypervisor")


def _read(path: str, n: int = 4096) -> str:
    try:
        with open(path) as f:
            return f.read(n).strip()
    except OSError:
        return ""


def _cpuinfo() -> dict:
    info = _read("/proc/cpuinfo", 1 << 16)
    first = info.split("\n\n")[0]
    kv = {}
    for line in first.splitlines():
        if ":" in line:
            k, v = line.split(":", 1)
            kv[k.strip()] = v.strip()
    flags = set(kv.get("flags", "").split())
    return {
        "model": kv.get("model name") or platform.processor() or platform.machine(),
        "family/model/stepping": f"{kv.get('cpu family', '?')}/{kv.get('model', '?')}/{kv.get('stepping', '?')}",
        "microcode": kv.get("microcode", "?"),
        "mhz": kv.get("cpu MHz", "?"),
        "flags": [k for k in FLAG_KEYS if k in flags],
        "missing": [k for k in FLAG_KEYS[:-1] if k not in flags],
        "siblings": kv.get("siblings", "?"),
        "cores_per_socket": kv.get("cpu cores", "?"),
    }


def _caches() -> str:
    out = []
    base = "/sys/devices/system/cpu/cpu0/cache"
    for i in range(6):
        lvl, typ, size = (_read(f"{base}/index{i}/{k}") for k in ("level", "type", "size"))
        if lvl:
            out.append(f"L{lvl}{'d' if typ == 'Data' else 'i' if typ == 'Instruction' else ''}={size}")
    return " ".join(out) or "?"


def _cgroup() -> dict:
    g = {k: _read(f"/sys/fs/cgroup/{k}") for k in ("cpu.max", "cpu.max.burst", "cpu.weight", "cpuset.cpus.effective",
                                                    "memory.max", "memory.high")}
    g["cpu.max writable"] = os.access("/sys/fs/cgroup/cpu.max", os.W_OK)
    return g


def throttle() -> tuple[int, int]:
    """(nr_throttled, throttled_usec) from cgroup v2 cpu.stat; (0, 0) elsewhere."""
    st = dict(line.split() for line in _read("/sys/fs/cgroup/cpu.stat").splitlines() if len(line.split()) == 2)
    return int(st.get("nr_throttled", 0)), int(st.get("throttled_usec", 0))


def _compiler() -> str:
    for cc in ("g++", "c++", "clang++"):
        p = shutil.which(cc)
        if p:
            try:
                return subprocess.run([p, "--version"], capture_output=True, text=True, timeout=5).stdout.splitlines()[0]
            except Exception:
                return p
    return "none"


def profile() -> dict:
    cpu = _cpuinfo()
    try:
        aff = len(os.sched_getaffinity(0))
    except AttributeError:
        aff = os.cpu_count() or 0
    try:
        cap = torch.backends.cpu.get_cpu_capability()
    except Exception:
        cap = "?"
    try:
        import transformers
        tf = transformers.__version__
    except Exception:
        tf = "?"
    return {
        "cpu": cpu,
        "caches": _caches(),
        "logical_cpus": os.cpu_count(),
        "affinity": aff,
        "cgroup": _cgroup(),
        "thp": _read("/sys/kernel/mm/transparent_hugepage/enabled"),
        "vm": " ".join(x for x in (_read("/sys/class/dmi/id/sys_vendor"), _read("/sys/class/dmi/id/product_name")) if x) or "?",
        "kernel": platform.release(),
        "libc": " ".join(platform.libc_ver()),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "transformers": tf,
        "torch_isa": cap,
        "quant_engines": list(getattr(torch.backends.quantized, "supported_engines", [])),
        "quant_engine": getattr(torch.backends.quantized, "engine", "?"),
        "compiler": _compiler(),
    }


def log_profile() -> dict:
    p = profile()
    c, g = p["cpu"], p["cgroup"]
    log_space("HW", f"{c['model']} · fam/model/step {c['family/model/stepping']} · µcode {c['microcode']} · {c['mhz']} MHz")
    log_space("HW", f"ISA {' '.join(c['flags'])} · lacks {' '.join(c['missing']) or '-'} · torch ISA {p['torch_isa']}")
    log_space("HW", f"caches {p['caches']} · logical {p['logical_cpus']} · affinity {p['affinity']} · "
                    f"siblings {c['siblings']} · cores/socket {c['cores_per_socket']}")
    log_space("HW", f"cgroup cpu.max={g['cpu.max'] or '?'} burst={g['cpu.max.burst'] or '-'} weight={g['cpu.weight'] or '-'} "
                    f"cpuset={g['cpuset.cpus.effective'] or '-'} writable={g['cpu.max writable']} · "
                    f"mem.max={g['memory.max'] or '?'} high={g['memory.high'] or '-'}")
    log_space("HW", f"vm {p['vm']} · kernel {p['kernel']} · {p['libc']} · THP {p['thp'] or '?'} · cc {p['compiler']}")
    log_space("HW", f"python {p['python']} · torch {p['torch']} · transformers {p['transformers']} · "
                    f"qengines {','.join(p['quant_engines'])} (active {p['quant_engine']})")
    return p


def _time(fn, secs: float = 0.6, min_iter: int = 3) -> float:
    """Median-free mean ms per call over ~`secs` of wall time after one warm-up call."""
    fn()
    n, t0 = 0, time.perf_counter()
    while n < min_iter or time.perf_counter() - t0 < secs:
        fn()
        n += 1
    return (time.perf_counter() - t0) / n * 1000.0


@torch.inference_mode()
def probe(threads0: int) -> None:
    """Thread scaling against the cgroup quota, then per-scheme matmul kernels at decode shape (M=1) and M=8."""
    aff = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 2)
    a = torch.randn(1024, 1024)
    b = torch.randn(1024, 1024)
    big = torch.empty(64 * 1024 * 1024 // 4)  # 64 MB, well past L3
    for n in [t for t in (1, 2, 3, 4, 8, 16) if t <= aff]:
        torch.set_num_threads(n)
        thr0, us0, w0, c0 = *throttle(), time.perf_counter(), time.process_time()
        ms = _time(lambda: a @ b, secs=1.5)
        thr1, us1, w1, c1 = *throttle(), time.perf_counter(), time.process_time()
        gb = 2 * big.numel() * 4 / 1e9 / (_time(lambda: big.clone(), secs=0.8) / 1000.0)
        log_space("PROBE", f"threads={n:2d} · GEMM 1024³ {2 * 1024 ** 3 / ms / 1e6:6.1f} GFLOP/s · copy {gb:5.1f} GB/s · "
                           f"cpu/wall {(c1 - c0) / max(1e-6, w1 - w0):4.2f} · throttled +{thr1 - thr0} periods "
                           f"(+{(us1 - us0) / 1000:.0f} ms)")
    torch.set_num_threads(threads0)
    _memory_probe(threads0)

    K, N = 2048, 8192
    w = torch.randn(N, K) * 0.02
    rows = []

    def add(name, fn_by_m):
        for m in (1, 8):
            try:
                rows.append((name, m, _time(fn_by_m(m))))
            except Exception as e:
                rows.append((name, m, f"{type(e).__name__}: {str(e)[:90]}"))

    xs = {m: torch.randn(m, K) for m in (1, 8)}
    add("fp32 linear", lambda m: (lambda: torch.nn.functional.linear(xs[m], w)))
    wb = w.to(torch.bfloat16)
    add("bf16 linear", lambda m: (lambda: torch.nn.functional.linear(xs[m].bfloat16(), wb)))
    lin = torch.nn.Linear(K, N, bias=False)
    lin.weight.data.copy_(w)
    for eng in [e for e in ("x86", "fbgemm", "onednn") if e in torch.backends.quantized.supported_engines]:
        try:
            torch.backends.quantized.engine = eng
            from torch.ao.quantization import default_dynamic_qconfig, per_channel_dynamic_qconfig
            for tag, qc in (("tensor", default_dynamic_qconfig), ("channel", per_channel_dynamic_qconfig)):
                q = torch.ao.quantization.quantize_dynamic(torch.nn.Sequential(lin), {torch.nn.Linear: qc}, dtype=torch.qint8)
                add(f"ao dynamic int8 [{eng}/{tag}]", lambda m, q=q: (lambda: q(xs[m])))
        except Exception as e:
            rows.append((f"ao dynamic int8 [{eng}]", 0, f"{type(e).__name__}: {str(e)[:90]}"))
    torch.backends.quantized.engine = "x86" if "x86" in torch.backends.quantized.supported_engines else torch.backends.quantized.engine

    from .cpu_kernels import Int4WeightOnlyLinear, Int8DynamicLinear, Int8WeightOnlyLinear
    for cls in (Int8DynamicLinear, Int8WeightOnlyLinear, Int4WeightOnlyLinear):
        for dt in (torch.float32, torch.bfloat16):
            try:
                mod = cls.from_linear(lin, act_dtype=dt)
                add(f"{cls.LABEL} [{str(dt)[6:]} act]", lambda m, mod=mod, dt=dt: (lambda: mod(xs[m].to(dt))))
            except Exception as e:
                rows.append((f"{cls.LABEL} [{str(dt)[6:]}]", 0, f"{type(e).__name__}: {str(e)[:90]}"))
    if hasattr(torch, "_dyn_quant_matmul_4bit"):
        try:
            from .cpu_kernels import dyn_quant_4bit_pack
            packed = dyn_quant_4bit_pack(w, 32)
            add("torch._dyn_quant_matmul_4bit (8da4w)", lambda m: (lambda: torch._dyn_quant_matmul_4bit(xs[m], packed, 32, K, N)))
        except Exception as e:
            rows.append(("torch._dyn_quant_matmul_4bit", 0, f"{type(e).__name__}: {str(e)[:90]}"))
    base = {m: ms for name, m, ms in rows if name == "fp32 linear" and isinstance(ms, float)}
    for name, m, ms in rows:
        if isinstance(ms, float):
            log_space("PROBE", f"{name:40s} M={m}  {ms:7.3f} ms  ({base.get(m, ms) / ms:4.2f}x fp32)")
        else:
            log_space("PROBE", f"{name:40s} M={m}  {ms}")


def _cpus_of_threads() -> list[int]:
    """Logical CPU each of this process's threads last ran on (/proc/self/task/*/stat field 39)."""
    out = []
    for tid in os.listdir("/proc/self/task") if os.path.isdir("/proc/self/task") else []:
        f = _read(f"/proc/self/task/{tid}/stat").rsplit(")", 1)[-1].split()
        if len(f) > 36 and f[0] == "R":
            out.append(int(f[36]))
    return out


def _hugepage_tensor(n: int) -> torch.Tensor:
    """Float tensor whose pages are madvise(MADV_HUGEPAGE)d before first touch (what THP_MEM_ALLOC_ENABLE=1 does)."""
    import ctypes
    t = torch.empty(n + (4 << 20) // 4)
    libc = ctypes.CDLL(None, use_errno=True)
    start = (t.data_ptr() + (2 << 20) - 1) & ~((2 << 20) - 1)
    libc.madvise(ctypes.c_void_p(start), ctypes.c_size_t(n * 4 - (2 << 20)), 14)
    t.normal_()
    return t[:n]


@torch.inference_mode()
def _memory_probe(threads0: int) -> None:
    """Weight-streaming bandwidth (what bounds decoding), hyperthread placement and transparent huge pages."""
    n = 128 * 1024 * 1024 // 4 * 4  # 512 MB of float32, far past L3
    x = torch.randn(n)
    for t in (1, threads0):
        torch.set_num_threads(t)
        ms = _time(lambda: x.sum(), secs=1.0)
        log_space("PROBE", f"read bandwidth threads={t}: {n * 4 / 1e9 / (ms / 1000):5.1f} GB/s (sum over 512 MB)")
    torch.set_num_threads(threads0)
    w = x.view(16384, -1)                                      # [16384, 8192] float32 weight
    v = torch.randn(1, w.shape[1])
    ms = _time(lambda: torch.nn.functional.linear(v, w), secs=1.0)
    log_space("PROBE", f"GEMV 8192→16384 fp32 (512 MB weight): {ms:6.2f} ms = {w.numel() * 4 / 1e9 / (ms / 1000):5.1f} GB/s")
    try:
        wh = _hugepage_tensor(w.numel()).view_as(w)
        msh = _time(lambda: torch.nn.functional.linear(v, wh), secs=1.0)
        huge = next((ln.split()[1] for ln in _read("/proc/self/smaps_rollup").splitlines() if ln.startswith("AnonHugePages")), "?")
        log_space("PROBE", f"same GEMV on madvise(MADV_HUGEPAGE) weight: {msh:6.2f} ms ({ms / msh:4.2f}x) · AnonHugePages {huge} kB")
        del wh
    except Exception as e:
        log_space("PROBE", f"hugepage test failed: {type(e).__name__}: {e}")
    # where do the two compute threads run while busy? siblings of one physical core share its FMA units and L1/L2
    import threading
    seen: dict[int, int] = {}
    stop = time.perf_counter() + 1.5
    def sample():
        while time.perf_counter() < stop:
            for c in _cpus_of_threads():
                seen[c] = seen.get(c, 0) + 1
            time.sleep(0.01)
    th = threading.Thread(target=sample, daemon=True)
    th.start()
    a = torch.randn(2048, 2048)
    while time.perf_counter() < stop:
        a @ a
    th.join()
    sib = {c: _read(f"/sys/devices/system/cpu/cpu{c}/topology/thread_siblings_list").strip() for c in seen}
    log_space("PROBE", "busy threads ran on logical CPUs " + ", ".join(f"{c} (core {sib[c]}) ×{k}" for c, k in
                                                                       sorted(seen.items(), key=lambda kv: -kv[1])[:6]))
    # A/B: every thread pinned to one logical CPU on each of `threads0` distinct physical cores (no sibling sharing)
    try:
        cores: dict[str, int] = {}
        for c in sorted(os.sched_getaffinity(0)):
            cores.setdefault(_read(f"/sys/devices/system/cpu/cpu{c}/topology/thread_siblings_list").strip(), c)
        pick = set(list(cores.values())[:threads0])
        tids = [int(t) for t in os.listdir("/proc/self/task")]
        before = {t: os.sched_getaffinity(t) for t in tids}
        g0 = _time(lambda: a @ a, secs=1.0)
        v0 = _time(lambda: torch.nn.functional.linear(v, w), secs=1.0)
        for t in tids:
            os.sched_setaffinity(t, pick)
        g1 = _time(lambda: a @ a, secs=1.0)
        v1 = _time(lambda: torch.nn.functional.linear(v, w), secs=1.0)
        for t, m in before.items():
            try:
                os.sched_setaffinity(t, m)
            except OSError:
                pass
        log_space("PROBE", f"pinned to CPUs {sorted(pick)} (distinct cores): GEMM 2048² {g0:.2f} → {g1:.2f} ms · "
                           f"GEMV 512 MB {v0:.2f} → {v1:.2f} ms")
    except Exception as e:
        log_space("PROBE", f"pinning test failed: {type(e).__name__}: {e}")


LLAMACPP_BUILD = "b12032"


def _llamacpp_probe(threads0: int) -> None:
    """Reference point for the same 2 vCPUs: llama.cpp's official CPU build (llama-bench) on Qwen3-1.7B at f16 / Q8_0 /
    Q4_K_M, plus its classic draft-model speculation (Qwen3-0.6B Q8_0). Lab diagnostic only (BISTRO_PROBE_LLAMACPP=1)."""
    import subprocess
    import tarfile
    import urllib.request
    from huggingface_hub import hf_hub_download

    root = os.path.join(os.environ.get("BISTRO_WORK_DIR", "/tmp/bistro_workspace"), "llamacpp")
    os.makedirs(root, exist_ok=True)
    tgz = os.path.join(root, f"llama-{LLAMACPP_BUILD}.tar.gz")
    url = (f"https://github.com/ggml-org/llama.cpp/releases/download/{LLAMACPP_BUILD}/"
           f"llama-{LLAMACPP_BUILD}-bin-ubuntu-x64.tar.gz")
    if not os.path.exists(tgz):
        urllib.request.urlretrieve(url, tgz)
    with tarfile.open(tgz) as t:
        t.extractall(root, filter="data")
    bins = {f: os.path.join(d, f) for d, _, fs in os.walk(root) for f in fs if f.startswith("llama-")}
    env = dict(os.environ, LD_LIBRARY_PATH=os.path.dirname(bins["llama-bench"]))

    def run(args, tail=12):
        t0 = time.perf_counter()
        r = subprocess.run(args, capture_output=True, text=True, env=env, timeout=900)
        out = (r.stdout + "\n" + r.stderr).strip().splitlines()
        keep = [ln for ln in out if "|" in ln or "t/s" in ln or "accept" in ln or "drafted" in ln or "error" in ln.lower()]
        for ln in (keep or out)[-tail:]:
            log_space("LLAMACPP", ln.strip()[:240])
        log_space("LLAMACPP", f"({time.perf_counter() - t0:.0f}s, exit {r.returncode})")

    models = {q: hf_hub_download("ggml-org/Qwen3-1.7B-GGUF", f"Qwen3-1.7B-{q}.gguf") for q in ("f16", "Q8_0", "Q4_K_M")}
    models["Q4_0"] = hf_hub_download("unsloth/Qwen3-1.7B-GGUF", "Qwen3-1.7B-Q4_0.gguf")
    for q, path in models.items():
        log_space("LLAMACPP", f"llama-bench Qwen3-1.7B {q} · {threads0} threads")
        run([bins["llama-bench"], "-m", path, "-t", str(threads0), "-p", "64", "-n", "128", "-r", "2"])
    draft = hf_hub_download("Qwen/Qwen3-0.6B-GGUF", "Qwen3-0.6B-Q8_0.gguf")
    spec = bins.get("llama-speculative-simple") or bins.get("llama-speculative")
    log_space("LLAMACPP", f"binaries: {' '.join(sorted(bins))[:400]}")
    if spec:
        prompt = "<|im_start|>user\nA train travels 120 km in 1.5 hours, then 200 km in 2.5 hours. What is its average speed?<|im_end|>\n<|im_start|>assistant\n"
        log_space("LLAMACPP", f"{os.path.basename(spec)} Qwen3-1.7B Q8_0 + Qwen3-0.6B Q8_0 draft · greedy · 128 tokens")
        run([spec, "-m", models["Q8_0"], "-md", draft, "-t", str(threads0), "-td", str(threads0), "-p", prompt,
             "-n", "128", "--temp", "0", "--draft-max", "6", "-c", "2048"], tail=16)


QUANT_PROBE_PKGS = ["sinq==0.2.0", "auto-round==0.16.1", "auto-round-lib==0.16.0", "py-cpuinfo", "termcolor",
                    "setuptools", "wheel", "ninja", "openvino==2026.4.1", "openvino-telemetry", "openvino-tokenizers==2026.4.1.0",
                    "openvino-genai==2026.4.1.0"]
TORCHAO_SRC = "git+https://github.com/pytorch/ao.git@v0.18.0"   # pip clones submodules; the tarball has none


def _quant_probe(threads0: int) -> None:
    """Lab diagnostic (BISTRO_PROBE_QUANT=1): install candidate 4-bit CPU backends into a side folder, then time each at
    decode shape and on Qwen3-1.7B. torchao's x86 da8w4 kernel (int8 per-token activations x int4 weights, AVX512-VNNI
    path without AMX) is absent from both PyPI wheels, so it is compiled here with USE_CPU_KERNELS=1."""
    import subprocess
    import sys

    work = os.environ.get("BISTRO_WORK_DIR", "/tmp/bistro_workspace")
    ext = os.path.join(work, "pyext")
    os.makedirs(ext, exist_ok=True)

    def pip(args, env=None, label=""):
        t0 = time.perf_counter()
        r = subprocess.run([sys.executable, "-m", "pip", "install", "--no-deps", "--target", ext, *args],
                           capture_output=True, text=True, env=env, timeout=3600)
        tail = [t for t in (r.stdout + r.stderr).strip().splitlines() if t.strip()][-14:]
        log_space("QPROBE", f"pip {label or ' '.join(args)[:80]} → exit {r.returncode} in {time.perf_counter() - t0:.0f}s"
                  + ("" if r.returncode == 0 else " · " + " | ".join(t[:160] for t in tail)))
        return r.returncode == 0

    pip(QUANT_PROBE_PKGS, label="sinq auto-round auto-round-lib")
    env = dict(os.environ, USE_CPP="1", USE_CPU_KERNELS="1", USE_CUDA="0", MAX_JOBS=str(max(2, threads0)),
               PYTHONPATH=ext + os.pathsep + os.environ.get("PYTHONPATH", ""), PATH=os.path.join(ext, "bin") + os.pathsep + os.environ.get("PATH", ""))
    pip(["--no-build-isolation", f"torchao @ {TORCHAO_SRC}"], env=env, label="torchao 0.18.0 (source, CPU kernels)")
    sys.path.insert(0, ext)
    import torch.nn as nn

    torch.manual_seed(0)
    have_da8w4 = False
    try:
        import torchao  # noqa: F401
        have_da8w4 = "CPU" in torch._C._dispatch_dump("torchao::da8w4_linear_cpu")
    except Exception as e:
        log_space("QPROBE", f"torchao import: {type(e).__name__}: {e}")
    log_space("QPROBE", f"torchao da8w4_linear_cpu kernel available: {have_da8w4}")

    def ao(cfg_fn):
        def make(lin):
            from torchao.quantization import quantize_
            m = nn.Sequential(lin)
            quantize_(m, cfg_fn())
            return m[0]
        return make

    def cfg_da8w4(sym=False):
        from torchao.prototype.quantization.int4 import Int8DynamicActivationInt4WeightConfig
        from torchao.quantization.quant_primitives import MappingType
        return lambda: Int8DynamicActivationInt4WeightConfig(
            group_size=128, act_mapping_type=MappingType.SYMMETRIC if sym else MappingType.ASYMMETRIC)

    def cfg_int4wo():
        from torchao.quantization import Int4WeightOnlyConfig
        return Int4WeightOnlyConfig(group_size=128, int4_packing_format="plain_int32")

    def cfg_int8wo():
        from torchao.quantization import Int8WeightOnlyConfig
        return Int8WeightOnlyConfig()

    def cfg_int8dyn():
        from torchao.quantization import Int8DynamicActivationInt8WeightConfig
        return Int8DynamicActivationInt8WeightConfig()

    from .cpu_kernels import Int4WeightOnlyLinear, dynamic_fp16_inplace, dynamic_int8_inplace

    def dyn(fn):
        def make(lin):
            m = nn.Sequential(lin)
            fn(m)
            return m[0]
        return make

    cands = [("fp32 dense", lambda l: l, torch.float32), ("bf16 dense", lambda l: l.to(torch.bfloat16), torch.bfloat16),
             ("fbgemm dyn int8 (per-tensor act)", dyn(dynamic_int8_inplace), torch.float32),
             ("fbgemm dyn fp16", dyn(dynamic_fp16_inplace), torch.float32),
             ("tinygemm int4 W4A16 (ours)", lambda l: Int4WeightOnlyLinear.from_linear(l), torch.float32)]
    if have_da8w4:
        cands += [("torchao da8w4 asym (per-token act)", ao(cfg_da8w4(False)), torch.float32),
                  ("torchao da8w4 sym", ao(cfg_da8w4(True)), torch.float32),
                  ("torchao da8w4 asym, bf16 act", ao(cfg_da8w4(False)), torch.bfloat16)]
    cands += [("torchao int4wo plain_int32", ao(cfg_int4wo), torch.bfloat16),
              ("torchao int8wo", ao(cfg_int8wo), torch.bfloat16),
              ("torchao int8 dyn act", ao(cfg_int8dyn), torch.float32)]
    with torch.inference_mode():
        for K, N in ((2048, 6144), (6144, 2048)):
            base = nn.Linear(K, N, bias=False)
            for M in (1, 4):
                x = torch.randn(M, K)
                ref = base(x)
                for name, make, adt in cands:
                    try:
                        lin = nn.Linear(K, N, bias=False)
                        lin.load_state_dict(base.state_dict())
                        q = make(lin.to(adt))
                        xi = x.to(adt)
                        y = q(xi).float()
                        err = ((y - ref).norm() / ref.norm()).item()
                        ms = _time(lambda: q(xi))
                        log_space("QPROBE", f"{K}->{N} M={M}  {name:36s} {ms:7.3f} ms  rel.err {err:.4f}")
                    except Exception as e:
                        log_space("QPROBE", f"{K}->{N} M={M}  {name:36s} failed: {type(e).__name__}: {str(e)[:140]}")
    _quant_model_probe(have_da8w4, ext)


def _quant_model_probe(have_da8w4: bool, ext: str) -> None:
    """Qwen3-1.7B, greedy 48 tokens per scheme: tok/s and the opening words (coherence check)."""
    import gc

    from transformers import AutoModelForCausalLM, AutoTokenizer

    from .telemetry import release_process_ram

    repo = "Qwen/Qwen3-1.7B"
    tok = AutoTokenizer.from_pretrained(repo)
    msgs = [{"role": "user", "content": "A train travels 120 km in 1.5 hours. What is its speed? Answer briefly."}]
    ids = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt", enable_thinking=False)
    if not torch.is_tensor(ids):
        ids = ids["input_ids"]

    def run(label, model):
        with torch.inference_mode():
            model.generate(ids, max_new_tokens=4, do_sample=False)
            t0 = time.perf_counter()
            out = model.generate(ids, max_new_tokens=48, min_new_tokens=48, do_sample=False)
            dt = time.perf_counter() - t0
        text = tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True).replace("\n", " ")
        log_space("QPROBE", f"MODEL {label:34s} {48 / dt:5.2f} tok/s · {text[:90]!r}")

    def ao_model(label, cfg, dtype):
        from torchao.quantization import quantize_
        m = AutoModelForCausalLM.from_pretrained(repo, dtype=dtype).eval()
        quantize_(m, cfg, filter_fn=lambda mod, fqn: isinstance(mod, torch.nn.Linear) and "lm_head" not in fqn)
        run(label, m)
        del m
        gc.collect()
        release_process_ram()

    tests = []
    if have_da8w4:
        from torchao.prototype.quantization.int4 import Int8DynamicActivationInt4WeightConfig
        tests += [("torchao da8w4 g128 (fp32 act)", lambda: ao_model("torchao da8w4 g128 (fp32 act)",
                   Int8DynamicActivationInt4WeightConfig(group_size=128), torch.float32)),
                  ("torchao da8w4 g128 (bf16 act)", lambda: ao_model("torchao da8w4 g128 (bf16 act)",
                   Int8DynamicActivationInt4WeightConfig(group_size=128), torch.bfloat16))]

    def sinq_model():
        from transformers import SinqConfig
        m = AutoModelForCausalLM.from_pretrained(repo, dtype=torch.bfloat16, device_map="cpu",
                                                 quantization_config=SinqConfig(nbits=4, group_size=64,
                                                                                modules_to_not_convert=["lm_head"]))
        run("SINQ 4-bit g64", m.eval())

    def autoround_model():
        from transformers import AutoRoundConfig
        m = AutoModelForCausalLM.from_pretrained("MilyaShams/Qwen3-1.7B-AutoRound_W4A16", device_map="cpu",
                                                 quantization_config=AutoRoundConfig(backend="ark"))
        run("AutoRound W4A16 ckpt (ark)", m.eval())

    def sinq_ckpt():
        m = AutoModelForCausalLM.from_pretrained("huawei-csl/Qwen3-1.7B-4bit-SINQ", device_map="cpu")
        run("SINQ 4-bit ckpt (huawei-csl)", m.eval())

    def openvino_genai():
        import openvino_genai as ov_genai
        from huggingface_hub import snapshot_download
        prompt = msgs[0]["content"]
        for q in ("int4", "int8", "fp16"):
            path = snapshot_download(f"OpenVINO/Qwen3-1.7B-{q}-ov")
            pipe = ov_genai.LLMPipeline(path, "CPU", INFERENCE_NUM_THREADS=torch.get_num_threads())
            cfg = ov_genai.GenerationConfig(max_new_tokens=48, min_new_tokens=48, do_sample=False)
            pipe.generate(prompt, ov_genai.GenerationConfig(max_new_tokens=4))
            t0 = time.perf_counter()
            res = pipe.generate(prompt, cfg)
            dt = time.perf_counter() - t0
            pm = getattr(res, "perf_metrics", None)
            tps = f"{1000.0 / pm.get_tpot().mean:5.2f} tok/s decode" if pm is not None else ""
            log_space("QPROBE", f"MODEL OpenVINO GenAI {q:4s}            {48 / dt:5.2f} tok/s wall {tps} · {str(res)[:90]!r}")
            del pipe
            gc.collect()

    # SINQ quantizes on load at ~1.7 s per tensor on this CPU and has no CPU kernel (gemlite is GPU-only): run it last
    tests = [("OpenVINO GenAI", openvino_genai)] + tests + [("AutoRound", autoround_model), ("SINQ ckpt", sinq_ckpt)]
    for name, fn in tests:
        try:
            fn()
        except Exception as e:
            log_space("QPROBE", f"MODEL {name} failed: {type(e).__name__}: {str(e)[:220]}")
        gc.collect()
        release_process_ram()


def maybe_probe(threads0: int) -> None:
    if os.environ.get("BISTRO_PROBE", "").strip() in ("1", "true", "yes"):
        try:
            probe(threads0)
        except Exception as e:
            log_space("PROBE", f"probe failed: {type(e).__name__}: {e}")
    on = lambda k: os.environ.get(k, "").strip() in ("1", "true", "yes")  # noqa: E731
    if on("BISTRO_PROBE_LLAMACPP") or on("BISTRO_PROBE_QUANT"):
        import threading

        def go():  # in the background so the app comes up meanwhile; one after the other so they don't share the cores
            for k, fn, tag in (("BISTRO_PROBE_LLAMACPP", _llamacpp_probe, "LLAMACPP"), ("BISTRO_PROBE_QUANT", _quant_probe, "QPROBE")):
                if on(k):
                    try:
                        fn(threads0)
                    except Exception as e:
                        log_space(tag, f"probe failed: {type(e).__name__}: {e}")
        threading.Thread(target=go, daemon=True).start()
