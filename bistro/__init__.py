"""Small LM Bistro — Sophisticated CPU Small Language & Multimodal Model Inference, Quantization, PEFT & TRL Studio."""
import math
import os
import sys
from pathlib import Path


def detect_effective_cpu_cores() -> tuple[int, float, int]:
    """Return (optimal_threads, cgroup_cores_float, host_logical_cores) for container-aware CPU execution."""
    host_cores = os.cpu_count() or 2
    cg_cores: float | None = None
    # cgroup v2
    try:
        p = Path("/sys/fs/cgroup/cpu.max")
        if p.exists():
            parts = p.read_text().strip().split()
            if len(parts) == 2 and parts[0] != "max":
                cg_cores = int(parts[0]) / max(1, int(parts[1]))
    except Exception:
        pass
    # cgroup v1 fallback
    if cg_cores is None:
        try:
            q_p = Path("/sys/fs/cgroup/cpu/cpu.cfs_quota_us")
            p_p = Path("/sys/fs/cgroup/cpu/cpu.cfs_period_us")
            if q_p.exists() and p_p.exists():
                q_val = int(q_p.read_text().strip())
                p_val = int(p_p.read_text().strip())
                if q_val > 0 and p_val > 0:
                    cg_cores = q_val / p_val
        except Exception:
            pass

    eff_float = round(cg_cores, 1) if (cg_cores is not None and cg_cores > 0) else float(host_cores)
    opt_threads = max(1, int(math.ceil(eff_float))) if cg_cores is not None else max(2, min(8, host_cores))
    return opt_threads, eff_float, host_cores


_OPT_THREADS, _EFF_CORES, _HOST_CORES = detect_effective_cpu_cores()

# Configure OpenMP / MKL / OneDNN / Tokenizers BEFORE importing torch or torchvision!
os.environ["OMP_NUM_THREADS"] = str(_OPT_THREADS)
os.environ["MKL_NUM_THREADS"] = str(_OPT_THREADS)
os.environ["OPENBLAS_NUM_THREADS"] = str(_OPT_THREADS)
os.environ["VECLIB_MAXIMUM_THREADS"] = str(_OPT_THREADS)
os.environ["NUMEXPR_NUM_THREADS"] = str(_OPT_THREADS)
os.environ["OMP_WAIT_POLICY"] = "PASSIVE"
os.environ["KMP_BLOCKTIME"] = "0"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
# PyTorch's CPU allocator madvises allocations ≥ 2 MB for transparent huge pages (the kernel's THP mode is `madvise`):
# fewer TLB misses while decoding streams every weight once per token (Space probe: 512 MB GEMV 1.14x faster)
os.environ.setdefault("THP_MEM_ALLOC_ENABLE", "1")


def _one_cpu_per_core() -> None:
    """Keep this process (and the compute threads torch starts later) on one logical CPU per physical core, so the
    scheduler cannot put both of our threads on the two hyperthreads of one core (Space probe: 2048² GEMM 17% and a
    weight-streaming GEMV 5% faster on distinct cores). Only when siblings exist and enough cores remain for the quota."""
    if os.environ.get("BISTRO_ONE_CPU_PER_CORE", "1") in ("0", "false", "no") or not hasattr(os, "sched_setaffinity"):
        return
    try:
        cur = os.sched_getaffinity(0)
        first: dict[str, int] = {}
        for c in sorted(cur):
            sib = Path(f"/sys/devices/system/cpu/cpu{c}/topology/thread_siblings_list").read_text().strip()
            first.setdefault(sib, c)
        keep = set(first.values())
        if len(keep) < len(cur) and len(keep) >= max(2, math.ceil(_EFF_CORES)):
            os.sched_setaffinity(0, keep)
    except Exception:
        pass


_one_cpu_per_core()

def prepare_torchvision():
    try:
        import torchvision.io  # noqa: F401
    except Exception:
        # If torchvision is missing or partially broken, let transformers fall back to PIL cleanly.
        sys.modules["torchvision"] = None  # type: ignore


# A native MLX-only worker may inspect model metadata without importing Torch.
# Before that worker ever loads Torch/Transformers model code it calls the guard.
if os.environ.get("BISTRO_LAZY_TORCHVISION") != "1":
    prepare_torchvision()

__version__ = "2.1.0"
