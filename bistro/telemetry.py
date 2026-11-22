"""Compute resource telemetry (CPU, cgroup-aware RAM, Space container logger, and seeding)."""
import ctypes
import gc
import os
import random
import shutil
import time
from pathlib import Path
from typing import Any

import numpy as np
import psutil
import torch

from .config import EFFECTIVE_CORES, HOST_CORES

_PROC = psutil.Process(os.getpid())
# Prime process CPU counter once at import time
try:
    _PROC.cpu_percent(interval=None)
except Exception:
    pass


def release_process_ram():
    """Run Python GC and invoke glibc `malloc_trim(0)` on Linux to return freed heap arenas to the OS kernel."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    if torch.backends.mps.is_available():   # Apple GPU (local edition); never true on the Space
        torch.mps.empty_cache()
    try:
        libc = ctypes.CDLL("libc.so.6")
        if hasattr(libc, "malloc_trim"):
            libc.malloc_trim(0)
    except Exception:
        pass


def log_space(stage: str, message: str):
    """Write a structured, timestamped entry to the Hugging Face Space container logs immediately."""
    ts = time.strftime("%H:%M:%S")
    print(f"[BISTRO {ts} | {stage}] {message}", flush=True)


def _cgroup_memory_gb() -> tuple[float | None, float | None]:
    """Return (used_gb, limit_gb) from Linux cgroup v2 or v1 if running inside a container (e.g. HF Spaces)."""
    for lim_p, cur_p in (
        ("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory.current"),
        ("/sys/fs/cgroup/memory/memory.limit_in_bytes", "/sys/fs/cgroup/memory/memory.usage_in_bytes"),
    ):
        try:
            lim_raw = Path(lim_p).read_text().strip()
            if lim_raw == "max" or int(lim_raw) > (1 << 50):
                continue
            lim_bytes = int(lim_raw)
            used_bytes = int(Path(cur_p).read_text().strip())
            try:
                stat_file = Path(cur_p).parent / "memory.stat"
                if stat_file.exists():
                    st = dict(
                        line.split()[:2]
                        for line in stat_file.read_text().splitlines()
                        if len(line.split()) >= 2
                    )
                    if "anon" in st:
                        # cgroup v2: anon + shmem is actual non-reclaimable process RAM (excludes page cache)
                        used_bytes = int(st.get("anon", 0)) + int(st.get("shmem", 0))
                    else:
                        reclaimable = int(st.get("inactive_file", st.get("total_inactive_file", 0))) + int(
                            st.get("active_file", st.get("total_active_file", 0))
                        )
                        used_bytes = max(0, used_bytes - reclaimable)
            except Exception:
                pass
            used_bytes = max(0, used_bytes)
            return round(used_bytes / (1024 ** 3), 2), round(lim_bytes / (1024 ** 3), 2)
        except Exception:
            continue
    return None, None


def ram_telemetry() -> dict[str, float]:
    """Return process RSS, container/system used, available, and total RAM in GB."""
    vm = psutil.virtual_memory()
    proc_rss = _PROC.memory_info().rss / (1024 ** 3)
    cg_used, cg_lim = _cgroup_memory_gb()
    if cg_lim is not None and cg_used is not None:
        total_gb = cg_lim
        used_gb = max(proc_rss, cg_used)
        avail_gb = max(0.0, round(total_gb - used_gb, 2))
    else:
        total_gb = round(vm.total / (1024 ** 3), 2)
        avail_gb = round(vm.available / (1024 ** 3), 2)
        used_gb = round(total_gb - avail_gb, 2)
    return {
        "rss_gb": round(proc_rss, 2),
        "used_gb": round(used_gb, 2),
        "avail_gb": round(avail_gb, 2),
        "total_gb": round(total_gb, 2),
        "percent": round(min(100.0, (used_gb / max(0.1, total_gb)) * 100.0), 1),
    }


def cpu_telemetry(active: bool = False) -> dict[str, Any]:
    """Return container vCPU count, normalized process CPU load percentage, and PyTorch thread/mkldnn configuration.
    Never uses host-wide `psutil.cpu_percent()` (which on shared 16-core HF Space nodes includes other tenants' containers).
    When `active=False` (idle or after an action completes), flushes stale cumulative history and takes a fresh 30ms sample.
    """
    try:
        if active:
            proc_pct = _PROC.cpu_percent(interval=None)
        else:
            # Flush cumulative CPU delta from the action that just finished, then sample instantaneous idle state
            _PROC.cpu_percent(interval=None)
            proc_pct = _PROC.cpu_percent(interval=0.03)
        norm_pct = min(100.0, max(0.0, proc_pct / max(1.0, EFFECTIVE_CORES)))
    except Exception:
        norm_pct = 0.0
    mkldnn_on = bool(getattr(torch.backends, "mkldnn", None) and torch.backends.mkldnn.is_available())
    return {
        "cores": EFFECTIVE_CORES,
        "host_cores": HOST_CORES,
        "cpu_percent": round(norm_pct, 1),
        "torch_threads": torch.get_num_threads(),
        "mkldnn": mkldnn_on,
    }


def hf_cache_dir() -> Path:
    """Resolve the active Hugging Face Hub cache directory."""
    env_cache = os.environ.get("HF_HUB_CACHE") or os.environ.get("HUGGINGFACE_HUB_CACHE")
    if env_cache:
        return Path(env_cache)
    hf_home = os.environ.get("HF_HOME")
    if hf_home:
        return Path(hf_home) / "hub"
    return Path.home() / ".cache" / "huggingface" / "hub"


def clear_hf_disk_cache(keep_repo_id: str = "") -> str:
    """Purge downloaded model blobs from HF Hub cache on disk when explicitly requested."""
    release_process_ram()
    cache_p = hf_cache_dir()
    keep_slug = f"models--{keep_repo_id.replace('/', '--')}" if keep_repo_id else ""
    removed = 0
    if cache_p.exists():
        for item in cache_p.iterdir():
            if item.is_dir() and item.name.startswith("models--"):
                if keep_slug and item.name == keep_slug:
                    continue
                try:
                    shutil.rmtree(item, ignore_errors=True)
                    removed += 1
                except Exception:
                    pass
    msg = f"Pruned {removed} cached repo(s) from Hub disk cache."
    log_space("CACHE", msg)
    return msg


def format_telemetry_html(active_model_str: str = "no model loaded", last_gen_stats: str = "", active: bool = False) -> str:
    """Render a compact, high-signal Constructivist instrument bar showing live CPU & RAM compute usage."""
    ram = ram_telemetry()
    cpu = cpu_telemetry(active=active)
    ram_bar_w = min(100, max(2, int(ram["percent"])))
    cpu_bar_w = min(100, max(2, int(cpu["cpu_percent"])))
    gen_pill = f'<span class="nx-t-pill nx-t-gen">{last_gen_stats}</span>' if last_gen_stats else ""
    return (
        f'<div class="nx-telem-bar">'
        f'  <span class="nx-t-item" title="Active container vCPUs, PyTorch OpenMP threads &amp; Intel OneDNN status">'
        f'    <b>CPU</b> {cpu["cores"]}c · {cpu["torch_threads"]}thr · {"OneDNN" if cpu["mkldnn"] else "std"} '
        f'    <span class="nx-t-meter"><i style="width:{cpu_bar_w}%"></i></span> {cpu["cpu_percent"]:.0f}%'
        f'  </span>'
        f'  <span class="nx-t-sep">·</span>'
        f'  <span class="nx-t-item" title="Process RSS / Container RAM used vs available (16GB Free Space target)">'
        f'    <b>RAM</b> {ram["rss_gb"]:.2f}G rss · {ram["used_gb"]:.2f}/{ram["total_gb"]:.1f}G ({ram["avail_gb"]:.2f}G free) '
        f'    <span class="nx-t-meter"><i style="width:{ram_bar_w}%"></i></span>'
        f'  </span>'
        f'  <span class="nx-t-sep">·</span>'
        f'  <span class="nx-t-model">{active_model_str}</span>'
        f'  {gen_pill}'
        f'</div>'
    )


def seed_everything(seed: int):
    if seed is not None and int(seed) >= 0:
        s = int(seed) % (2 ** 32)
        random.seed(s)
        np.random.seed(s)
        torch.manual_seed(s)
