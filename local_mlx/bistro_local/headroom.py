"""Host-memory headroom, after Splash's memory governor (incoai/splash, runtime/engine/MemoryGovernor.cpp and
MemoryPlan.hpp), and the room a load may take.

- available = free + file-backed + purgeable pages + what compressing app pages would free (at most half of them,
  nothing at critical pressure); spare counts half of that compression credit.
- Caches (the hot KV tier, MLX's buffer pool) are kept only while spare memory holds `spare_reserve` (7 % of RAM,
  2–7 GiB) plus a 1 GiB margin. Once short, they wait for a 2 GiB margin before growing again.
- `room`: available memory less the floor (min(RAM / 10, 2 GiB)), within the GPU budget (the recommended working set
  less max(2 %, 1 GiB)) for GPU loads. A load that needs more is fitted, never refused: MLX streams blocks or caches
  experts (`offload`), torch switches to disk offload, llama.cpp fits its GPU layers. PREFS → compute → Oversize
  Loads sets fit · as set."""
from __future__ import annotations

import time

import sys


def log_space(stage, message):
    telemetry = sys.modules.get("bistro.telemetry")
    if telemetry is not None:
        telemetry.log_space(stage, message)
    else:
        print(f"[BISTRO {time.strftime('%H:%M:%S')} | {stage}] {message}", flush=True)

from . import macmon, paths

GiB = 1 << 30
GB = macmon.GB
WARN_MARGIN = 1 * GiB
RECOVERY_MARGIN = 2 * GiB
RUNWAY_TOKENS = 4096
MODES = ["fit", "as set"]
_CACHE: dict = {"t": 0.0, "h": None}
_SHORT = [False]


def floor_bytes(total: int) -> int:
    """Available memory a load never takes (Splash: hostAvailableReserveBytes)."""
    return min(total // 10, 2 * GiB)


def spare_reserve(total: int) -> int:
    """Spare memory caches leave to other apps (Splash: hostSpareReserveBytes)."""
    return min(max(total * 7 // 100, 2 * GiB), 7 * GiB)


def _savings(anon: int, compressor: int, compressed: int) -> int:
    """What compressing the app pages would free: the share the compressor does not keep, at most half."""
    if not compressor or compressed // 2 >= compressor:
        return anon // 2
    if compressed <= compressor:
        return 0
    return anon - anon * compressor // compressed


def host(max_age: float = 1.0) -> dict:
    """Byte counts: total, available, spare, floor, reserve, headroom (spare above the reserve), wired, pressure."""
    if _CACHE["h"] is not None and time.monotonic() - _CACHE["t"] < max_age:
        return _CACHE["h"]
    if sys.platform != "darwin":
        import psutil
        vmem = psutil.virtual_memory()
        total, available = vmem.total, vmem.available
        try:
            from pathlib import Path
            cgroup = Path("/sys/fs/cgroup")
            limit = int((cgroup / "memory.max").read_text())
            stat = dict(line.split() for line in (cgroup / "memory.stat").read_text().splitlines())
            charge = int(stat.get("anon", 0)) + int(stat.get("shmem", 0))
            if 0 < limit < total:
                total, available = limit, min(available, max(0, limit - charge))
        except (OSError, ValueError):
            pass
        reserve = spare_reserve(total)
        h = dict(total=total, available=available, spare=available, floor=floor_bytes(total),
                 reserve=reserve, wired=0, pressure=4 if available <= floor_bytes(total) else 1,
                 headroom=available-reserve)
        _CACHE.update(t=time.monotonic(), h=h)
        return h
    v = macmon._vm_stat()   # bytes; vm_stat's "Pages free" already leaves out the speculative pages it counts as file-backed
    lvl = macmon._int(macmon._sysctl("kern.memorystatus_vm_pressure_level"), 1)
    base = v.get("Pages free", 0) + v.get("File-backed pages", 0) + v.get("Pages purgeable", 0)
    credit = 0 if lvl >= 4 else _savings(v.get("Anonymous pages", 0), v.get("Pages occupied by compressor", 0),
                                         v.get("Pages stored in compressor", 0))
    total = macmon.TOTAL_RAM
    h = {"total": total, "available": base + credit, "spare": base + credit // 2, "floor": floor_bytes(total),
         "reserve": spare_reserve(total), "wired": v.get("Pages wired down", 0), "pressure": lvl}
    h["headroom"] = h["spare"] - h["reserve"]
    _CACHE.update(t=time.monotonic(), h=h)
    return h


def constrained(h: dict | None = None) -> bool:
    """Caches may not grow: spare memory is within the margin above the reserve (2 GiB once short), or pressure is
    critical."""
    h = h or host()
    margin = RECOVERY_MARGIN if _SHORT[0] else WARN_MARGIN
    _SHORT[0] = h["headroom"] < margin or h["pressure"] >= 4
    return _SHORT[0]


def below_floor(h: dict | None = None) -> bool:
    h = h or host()
    return h["available"] <= h["floor"] or h["pressure"] >= 4


def describe(h: dict | None = None) -> str:
    h = h or host()
    state = "caches held back" if constrained(h) else "caches may grow"
    return (f"available {h['available'] / GB:.1f} · spare {h['spare'] / GB:.1f} · reserve {h['reserve'] / GB:.1f} + "
            f"{(RECOVERY_MARGIN if _SHORT[0] else WARN_MARGIN) / GB:.0f} margin · floor {h['floor'] / GB:.1f} GB · {state}")


def working_set() -> int:
    """The GPU's recommended working set (Metal recommendedMaxWorkingSetSize), 0 when unknown."""
    try:
        import mlx.core as mx
        return int(mx.device_info().get("max_recommended_working_set_size", 0))
    except Exception:
        try:
            import torch
            return int(torch.mps.recommended_max_memory()) if torch.backends.mps.is_available() else 0
        except Exception:
            return 0


def gpu_budget() -> int:
    """The GPU's recommended working set less max(2 %, 1 GiB) (Splash: hardBudgetBytes)."""
    rec = working_set()
    return rec - max(rec * 2 // 100, GiB) if rec else 0


def kv_bytes_per_token(cfg: dict, kv_bits: int = 0) -> int:
    """Full-attention KV per token from a config; hybrid and sliding-window models need less."""
    c = cfg.get("text_config") or cfg
    layers = int(c.get("num_hidden_layers") or c.get("n_layer") or 0)
    heads = int(c.get("num_attention_heads") or c.get("n_head") or 0)
    kv = int(c.get("num_key_value_heads") or heads)
    d = int(c.get("head_dim") or ((c.get("hidden_size") or c.get("n_embd") or 0) // heads if heads else 0))
    per = 2 * layers * kv * d
    return int(per * (kv_bits / 8 + 4 / 64)) if kv_bits else 2 * per


def runway_bytes(cfg, *, dtype_bytes=2, backend="mlx", kv=None, tokens=RUNWAY_TOKENS):
    from .engine.execution import KVSettings
    from .engine.kv_geometry import layout, model_from_config

    c = cfg.get("text_config") or cfg.get("llm_config") or cfg
    state = layout(model_from_config(c), backend, dtype_bytes, kv or KVSettings())
    return state.peak(tokens) if state.known else tokens * kv_bytes_per_token(cfg) * dtype_bytes // 2


def room(gpu: bool = True) -> int:
    """Bytes a load (or a loaded model) may still take: available memory less the floor, and for GPU loads what is
    left of the GPU budget beside MLX's own allocations."""
    h = host(max_age=0)
    r = h["available"] - h["floor"]
    if gpu and sys.platform != "darwin":
        try:
            import torch
            if torch.cuda.is_available():
                free, total = torch.cuda.mem_get_info()
                return min(r, free - max(256 << 20, total // 50))
        except (ImportError, RuntimeError):
            pass
    b = gpu_budget() if gpu else 0
    if b:
        try:
            import mlx.core as mx
            b -= int(mx.get_active_memory())
        except Exception:
            pass
    return min(r, b) if b else r


def mode() -> str:
    """fit (default): an oversize load is fitted by offloading; as set: it loads as the settings say."""
    m = str(paths.settings().get("preflight", "fit"))
    return "as set" if m in ("as set", "off") else "fit"


def describe_load(what: str, parts: dict[str, int], gpu: bool) -> tuple[int, int, str]:
    """(bytes needed, room, log detail) for a load, logged as a [MEMORY] line."""
    need = sum(parts.values())
    r = room(gpu)
    detail = " + ".join(f"{k} {v / GB:.2f}" for k, v in parts.items() if v)
    log_space("MEMORY", f"{what}: ~{need / GB:.2f} GB ({detail}) · {r / GB:.2f} GB free for it")
    return need, r, detail


class TrainingPressure(RuntimeError):
    """A safe step boundary reached the OS reserve; checkpoint before resizing."""


class TrainingGovernor:
    """Training-specific limits and measured counters; framework imports stay in the child.

    Allocator counters and RSS overlap and are reported separately. Swap delta is
    whole-machine movement since this run began, not memory attributed to this run.
    """
    def __init__(self, backend: str):
        import psutil
        self.backend = backend
        self.swap_start = psutil.swap_memory().used
        self.limit = 0
        self.observed_peak = 0
        h = self.host()
        self.reserve = max(h['floor'], min(2 * GiB, h['total'] // 6))
        self.available = h['available']
        if backend == 'mlx':
            import mlx.core as mx
            rec = int(mx.device_info().get('max_recommended_working_set_size', h['total']))
            self.limit = max(64 << 20, min(rec, int(mx.get_active_memory()) + h['available'] - self.reserve))
            mx.set_memory_limit(self.limit)
            mx.set_cache_limit(128 << 20)
            mx.set_wired_limit(0)
        elif backend == 'mps':
            import torch
            if torch.backends.mps.is_available():
                rec = torch.mps.recommended_max_memory()
                self.limit = max(64 << 20, min(int(rec * .9), torch.mps.current_allocated_memory() + h['available'] - self.reserve))
                torch.mps.set_per_process_memory_fraction(min(.9, self.limit / rec))
                # MPS has no peak-allocation API. Sample the real allocator during
                # forward/backward as well as at boundaries, and label the result
                # as an observed lower bound rather than an exact allocator peak.
                import threading
                self._sampling_done = threading.Event()
                def sample_peak():
                    while not self._sampling_done.wait(.005):
                        self.observed_peak = max(self.observed_peak, torch.mps.current_allocated_memory())
                self._sampler = threading.Thread(target=sample_peak, daemon=True, name='training-memory')
                self._sampler.start()

    def sample(self, clear: bool = False) -> dict:
        import psutil
        h = self.host()
        result = {'backend': self.backend, 'active_bytes': None, 'peak_bytes': None, 'cache_bytes': None,
                  'rss_bytes': psutil.Process().memory_info().rss, 'swap_delta_bytes': psutil.swap_memory().used - self.swap_start,
                  'wired_bytes': h['wired'], 'available_bytes': h['available'], 'reserve_bytes': self.reserve,
                  'limit_bytes': self.limit or None}
        if self.backend == 'mlx':
            import mlx.core as mx
            mx.synchronize()
            result.update(active_bytes=int(mx.get_active_memory()), peak_bytes=int(mx.get_peak_memory()),
                          cache_bytes=int(mx.get_cache_memory()))
            if clear:
                mx.clear_cache()
        elif self.backend == 'mps':
            import torch
            torch.mps.synchronize()
            active, driver = torch.mps.current_allocated_memory(), torch.mps.driver_allocated_memory()
            self.observed_peak = max(self.observed_peak, active)
            result.update(active_bytes=active, peak_bytes=self.observed_peak,
                          peak_basis='observed at 5 ms intervals; lower bound', cache_bytes=max(0, driver - active))
            # MPS exposes no peak counter; process high-water RSS is distinct.
            if clear:
                torch.mps.empty_cache()
        return result

    @staticmethod
    def host():
        if sys.platform == 'darwin':
            return host(max_age=0)
        import psutil
        v = psutil.virtual_memory()
        return {'total': v.total, 'available': v.available, 'floor': floor_bytes(v.total), 'wired': 0}

    def check(self, clear: bool = True) -> dict:
        sample = self.sample(clear)
        if sample['available_bytes'] < self.reserve or (self.limit and (sample['active_bytes'] or 0) > self.limit):
            raise TrainingPressure('The training run reached the OS memory reserve.')
        return sample
