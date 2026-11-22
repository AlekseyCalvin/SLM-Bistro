"""Live macOS diagnostics without sudo: memory pressure, swap, wired / compressed / app memory, process footprint,
MLX active / peak / cache, P- vs E-core load, GPU utilization (IOAccelerator), thermal state and free space per volume."""
from __future__ import annotations

import ctypes
import ctypes.util
import os
import shutil
import subprocess
import sys
import threading
import time
from collections import deque
from typing import Any

import psutil

from . import paths
from .engine import darwin_metrics

_PROC = psutil.Process(os.getpid())
GB = 1024 ** 3


def _sysctl(name: str) -> str:
    return darwin_metrics.sysctl(name)


def _int(s: str, default: int = 0) -> int:
    try:
        return int(s)
    except Exception:
        return default


N_P = _int(_sysctl("hw.perflevel0.logicalcpu"), 0)
N_E = _int(_sysctl("hw.perflevel1.logicalcpu"), 0)
CHIP = _sysctl("machdep.cpu.brand_string") or "Apple silicon"
TOTAL_RAM = _int(_sysctl("hw.memsize"), psutil.virtual_memory().total)
# Apple silicon numbers the efficiency cluster first: a busy loop at background QoS (E-cores only) loads CPUs 0..N_E-1
E_IDX = list(range(N_E))
P_IDX = list(range(N_E, N_E + N_P))


# ── memory ──────────────────────────────────────────────────────────────────────

def _vm_stat() -> dict[str, int]:
    return darwin_metrics.vm_stat()


def _swap() -> tuple[float, float]:
    used, total = darwin_metrics.swap()
    return used / GB, total / GB


PRESSURE = {1: "normal", 2: "warn", 4: "critical"}


class _RUsage(ctypes.Structure):
    _fields_ = [("uuid", ctypes.c_uint8 * 16)] + [(n, ctypes.c_uint64) for n in (
        "user_time", "system_time", "pkg_idle_wkups", "interrupt_wkups", "pageins", "wired_size", "resident_size",
        "phys_footprint", "proc_start_abstime", "proc_exit_abstime", "child_user_time", "child_system_time",
        "child_pkg_idle_wkups", "child_interrupt_wkups", "child_pageins", "child_elapsed_abstime",
        "diskio_bytesread", "diskio_byteswritten")]


try:
    _LIBPROC = ctypes.CDLL(ctypes.util.find_library("proc") or "/usr/lib/libproc.dylib")
except Exception:
    _LIBPROC = None

# WebKit helpers belong to launchd, rather than to the window's ordinary process
# tree. Resolve Apple's optional responsibility query at runtime; never count a
# helper merely because its name contains WebKit (it could belong to Notes, etc.).
try:
    _RESPONSIBILITY = _LIBPROC.responsibility_get_pid_responsible_for_pid
    _RESPONSIBILITY.argtypes = [ctypes.c_int]
    _RESPONSIBILITY.restype = ctypes.c_int
except (AttributeError, TypeError):
    _RESPONSIBILITY = None


def process_usage(pid: int | None = None) -> dict[str, Any]:
    """Footprint (what Activity Monitor calls Memory; it includes MLX's Metal buffers), RSS, wired, and disk bytes read."""
    pid = pid or os.getpid()
    r = _RUsage()
    if _LIBPROC is not None and _LIBPROC.proc_pid_rusage(pid, 2, ctypes.byref(r)) == 0:
        return {"footprint_gb": r.phys_footprint / GB, "rss_gb": r.resident_size / GB, "wired_gb": r.wired_size / GB,
                "read_gb": r.diskio_bytesread / GB, "written_gb": r.diskio_byteswritten / GB, "pageins": r.pageins,
                "footprint_known": True, "io_known": True, "source": "macOS proc_pid_rusage"}
    rss = psutil.Process(pid).memory_info().rss / GB
    # Retain the numeric compatibility field for older runtime callers, but the
    # monitor must not present resident bytes as a measured memory charge.
    return {"footprint_gb": rss, "rss_gb": rss, "wired_gb": 0.0, "read_gb": 0.0, "written_gb": 0.0, "pageins": 0,
            "footprint_known": False, "io_known": False, "source": "psutil resident-memory fallback"}


def memory() -> dict[str, float]:
    v = _vm_stat()
    used_swap, total_swap = _swap()
    app = v.get("Anonymous pages", 0) - v.get("Pages purgeable", 0)
    wired = v.get("Pages wired down", 0)
    comp = v.get("Pages occupied by compressor", 0)
    cached = v.get("File-backed pages", 0) + v.get("Pages purgeable", 0)
    free = v.get("Pages free", 0) + v.get("Pages speculative", 0)
    lvl = _int(_sysctl("kern.memorystatus_vm_pressure_level"), 1)
    return {
        "total_gb": TOTAL_RAM / GB,
        "used_gb": (app + wired + comp) / GB,
        "app_gb": app / GB,
        "wired_gb": wired / GB,
        "compressed_gb": comp / GB,
        "cached_gb": cached / GB,
        "free_gb": free / GB,
        "swap_used_gb": used_swap,
        "swap_total_gb": total_swap,
        "pressure": PRESSURE.get(lvl, str(lvl)),
        "free_pct": _int(_sysctl("kern.memorystatus_level"), 0),
        "swap_in_bytes": v.get("Swapins", 0),
        "swap_out_bytes": v.get("Swapouts", 0),
    }


def mlx_memory() -> dict[str, float] | None:
    from . import HAS_MLX

    if not HAS_MLX:
        return None
    native = sys.modules.get("bistro_local.native")
    if native is not None and native.current() is not None:
        sample = dict(native.WORKER.metrics)
        return dict(sample, source="native worker", age_s=max(0.0, time.time() - sample["sampled_at"])) if sample else None
    mx = sys.modules.get("mlx.core")
    if mx is None:
        from . import statefiles
        value=statefiles.read(paths.SETTINGS_DIR/'execution-metrics.json')
        if value.get('mlx') and time.time()-value.get('sampled_at',0)<6:
            try:
                os.kill(int(value['pid']),0)
                return dict(value['mlx'],source='execution runtime',age_s=max(0,time.time()-value['sampled_at']))
            except (OSError,ValueError,KeyError):pass
        return None
    try:
        g = mx if hasattr(mx, "get_active_memory") else mx.metal
        return {"active_gb": g.get_active_memory() / GB, "peak_gb": g.get_peak_memory() / GB,
                "cache_gb": g.get_cache_memory() / GB}
    except Exception:
        return None


_PROCESS_CPU = {}  # keyed by (PID, creation time), never PID alone
_DISCOVERY = {"t": 0.0, "key": None, "members": [], "scope": {}}
_WEBKIT_ROLES = {
    "com.apple.WebKit.WebContent": ("Web page renderer", "Draws the interface and keeps its HTML, controls, fonts and conversation display."),
    "com.apple.WebKit.GPU": ("Web graphics helper", "Composites the interface; this is separate from a model's MLX or MPS calculations."),
    "com.apple.WebKit.Networking": ("Web network helper", "Handles the window's local web connection and web resource requests."),
}


def _desktop_parent():
    """Only accept the declared native launcher when it is our actual parent."""
    try:
        pid = int(os.environ.get("BISTRO_PARENT_PID", "0"))
        if pid <= 0 or pid != _PROC.ppid():
            return None
        parent = psutil.Process(pid)
        exe = parent.exe()
        return parent if exe.endswith((".app/Contents/MacOS/SLMBistro", ".app/Contents/MacOS/BistroNative")) else None
    except (ValueError, psutil.Error, OSError):
        return None


def _members():
    parent = _desktop_parent()
    key = (parent.pid, parent.create_time()) if parent is not None else None
    if time.monotonic() - _DISCOVERY["t"] < 5 and _DISCOVERY["key"] == key:
        return _DISCOVERY["members"]
    members = {}
    def add(proc, role=None, purpose=None):
        try:
            members[proc.pid] = (proc.create_time(), role, purpose)
        except (psutil.Error, OSError):
            pass
    native_ui = bool(parent and getattr(parent,"exe",lambda: "")().endswith("/BistroNative"))
    if os.environ.get("BISTRO_METRICS_ONLY"):
        add(_PROC, "Monitor collector", "Samples process and system counters while the monitor is open.")
    elif native_ui:
        add(_PROC, "Model / analysis runtime", "Executes inference, training and analysis handlers.")
    else:
        add(_PROC, "Python interface", "Runs the local interface, saved UI state, account callbacks and this monitor. Model frameworks run on demand in separate workers.")
    try:
        children = (parent if native_ui else _PROC).children(recursive=True)
    except (psutil.Error, OSError):
        children = []
    for proc in children:
        if proc.pid != _PROC.pid:add(proc)
    scope = {"desktop": parent is not None, "web_helpers": "not applicable", "owner_pid": None}
    if parent is not None:
        add(parent, "Native interface" if native_ui else "Native app window", "AppKit controls, graphics, menus and file panels." if native_ui else "The macOS window, menus, file panels and launcher; it hosts the web renderer.")
        scope.update(owner_pid=parent.pid, web_helpers="unavailable")
        if native_ui:
            scope["web_helpers"] = "not applicable"
        elif _RESPONSIBILITY is not None:
            try:
                if _RESPONSIBILITY(parent.pid) == parent.pid:
                    for info in psutil.process_iter(["pid", "name"]):
                        role = _WEBKIT_ROLES.get(info.info["name"])
                        if role and _RESPONSIBILITY(info.pid) == parent.pid:
                            add(info, *role)
                    scope["web_helpers"] = "attributed"
                else:
                    # A shell started directly by a terminal/debugger may inherit
                    # that tool's responsibility. Counting all its WebKit helpers
                    # would also count other windows owned by the tool.
                    scope["web_helpers"] = "shared owner"
            except (psutil.Error, OSError):
                scope["web_helpers"] = "incomplete"
    _DISCOVERY.update(t=time.monotonic(), key=key, members=list(members.items()), scope=scope)
    return _DISCOVERY["members"]


def process_scope():
    return dict(_DISCOVERY["scope"])


def _worker_role(proc):
    arguments = proc.cmdline()  # inspect privately; never send arguments or environments to the page
    command = " ".join(arguments)
    if arguments and os.path.basename(arguments[0]) in ("sysctl", "vm_stat", "ioreg", "system_profiler"):
        return "Monitor system query", "A short-lived read-only query for this monitor's memory, GPU or connection readings."
    if ("bistro_local.ui_host" in command and "--worker" in command) or "bistro_local.native_ui_worker" in command:
        return "Model / analysis runtime", "Loads model frameworks for inference, training or analysis. It may stay alive to preserve active work."
    if "bistro_local.native_metrics" in command:
        return "Monitor collector", "Samples process and system counters while the monitor is open."
    if "native_worker" in command or "native_bootstrap" in command:
        return "MLX multimodal runtime", "Runs model inference and media processing through the native MLX environment."
    if "llama-server" in command:
        return "llama.cpp model server", "Holds the GGUF model, attention state and native inference buffers."
    return "Bistro helper", "A child process started by Bistro, such as a training job, conversion or tool server."


def process_tree():
    """Owned Python workers, native shell, and responsibility-attributed WebKit helpers."""
    now, rows, live = time.monotonic(), [], set()
    for pid, (created, role, purpose) in _members():
        try:
            proc = psutil.Process(pid)
            if proc.create_time() != created:
                continue  # cached PID has been reused by a different app
            identity = (pid, created)
            live.add(identity)
            usage = process_usage(pid)
            times = proc.cpu_times()
            total = times.user + times.system
            previous = _PROCESS_CPU.get(identity)
            elapsed = max(0.001, now - previous[0]) if previous else 1
            cpu = max(0.0, (total - previous[1]) / elapsed) if previous else None
            read = max(0.0, (usage["read_gb"] - previous[2]) * GB / 1e6 / elapsed) if previous and usage["io_known"] else None
            written = max(0.0, (usage["written_gb"] - previous[3]) * GB / 1e6 / elapsed) if previous and usage["io_known"] else None
            _PROCESS_CPU[identity] = (now, total, usage["read_gb"], usage["written_gb"])
            if role is None:
                role, purpose = _worker_role(proc)
            rows.append(dict(usage, pid=pid, created=created, role=role, purpose=purpose,
                             cpu_pct=100 * cpu / max(1, os.cpu_count() or 1) if cpu is not None else None,
                             read_mbps=read, write_mbps=written))
        except psutil.NoSuchProcess:
            continue
        except (psutil.Error, OSError):
            if psutil.pid_exists(pid):
                rows.append({"pid": pid, "created": created, "role": role or "Bistro helper",
                             "purpose": purpose or "An owned process whose counters macOS did not allow this sampler to read.",
                             "footprint_known": False, "io_known": False, "footprint_gb": 0,
                             "rss_gb": None, "read_gb": 0, "written_gb": 0, "cpu_pct": None,
                             "read_mbps": None, "write_mbps": None})
    for identity in list(_PROCESS_CPU):
        if identity not in live:
            _PROCESS_CPU.pop(identity, None)
    return rows


def app_usage(rows, scope=None):
    """Memory charge is summed once per owned process. RSS/GPU counters are not added."""
    known = [p for p in rows if p.get("footprint_known", True)]
    scope = scope if scope is not None else process_scope()
    complete = bool(rows) and len(known) == len(rows) and (not scope.get("desktop") or scope.get("web_helpers") in ("attributed", "not applicable"))
    return {"footprint_gb": sum(p["footprint_gb"] for p in known), "complete": complete,
            "count": len(rows), "known_count": len(known), "cpu_pct": sum(p.get("cpu_pct") or 0 for p in rows),
            "cpu_ready": bool(rows) and all(p.get("cpu_pct") is not None for p in rows),
            "read_mbps": sum(p.get("read_mbps") or 0 for p in rows),
            "write_mbps": sum(p.get("write_mbps") or 0 for p in rows),
            "io_ready": bool(rows) and all(p.get("read_mbps") is not None for p in rows)}


# ── compute ─────────────────────────────────────────────────────────────────────

def cpu() -> dict[str, Any]:
    per = psutil.cpu_percent(percpu=True)
    e = [per[i] for i in E_IDX if i < len(per)]
    p = [per[i] for i in P_IDX if i < len(per)]
    return {"per": per, "e_pct": sum(e) / max(1, len(e)), "p_pct": sum(p) / max(1, len(p)),
            "total_pct": sum(per) / max(1, len(per)),
            "proc_pct": _PROC.cpu_percent(interval=None) / max(1, len(per))}


def gpu() -> dict[str, float] | None:
    """Device utilization and in-use bytes from IOAccelerator."""
    sample = darwin_metrics.GPU.sample()
    if sample is None:
        return None
    utilization, memory = sample
    return {"util_pct": float(utilization), "in_use_gb": memory / GB if memory is not None else 0.0}


_THERMAL = ["nominal", "fair", "serious", "critical"]


def _thermal_state() -> str:
    """NSProcessInfo.thermalState through the Objective-C runtime (no pyobjc)."""
    try:
        objc = ctypes.cdll.LoadLibrary(ctypes.util.find_library("objc"))
        ctypes.cdll.LoadLibrary("/System/Library/Frameworks/Foundation.framework/Foundation")
        objc.objc_getClass.restype = ctypes.c_void_p
        objc.sel_registerName.restype = ctypes.c_void_p
        send = objc.objc_msgSend
        send.restype = ctypes.c_void_p
        send.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        info = send(objc.objc_getClass(b"NSProcessInfo"), objc.sel_registerName(b"processInfo"))
        send.restype = ctypes.c_long
        st = send(info, objc.sel_registerName(b"thermalState"))
        return _THERMAL[st] if 0 <= st < 4 else str(st)
    except Exception:
        return "unknown"


def volumes() -> list[dict[str, Any]]:
    out = [{"name": "Macintosh HD", "path": "/", "internal": True}]
    out += [{"name": os.path.basename(v), "path": v, "internal": False} for v in paths.external_volumes()]
    for d in out:
        try:
            u = shutil.disk_usage("/System/Volumes/Data" if d["path"] == "/" else d["path"])
            d.update(total_gb=u.total / GB, free_gb=u.free / GB)
        except OSError:
            d.update(total_gb=0.0, free_gb=0.0)
    return out


# ── sampler: one background thread, the UI reads the latest sample ─────────────

class Monitor:
    def __init__(self, period: float = 2.0, keep: int = 90):
        self.period = period
        self.hist: dict[str, deque] = {k: deque(maxlen=keep) for k in
                                       ("used", "swap", "mlx", "foot", "app_total", "p", "e", "gpu")}
        self.last: dict[str, Any] = {}
        self._lock = threading.Lock()
        self._sample_lock = threading.Lock()
        self._t: threading.Thread | None = None
        self._last_io = None
        self._last_swap = None

    def sample(self) -> dict[str, Any]:
        with self._sample_lock:
            return self._sample()

    def _sample(self) -> dict[str, Any]:
        s: dict[str, Any] = {"t": time.time()}
        for k, fn in (("mem", memory), ("cpu", cpu), ("gpu", gpu), ("mlx", mlx_memory), ("proc", process_usage),
                      ("vol", volumes), ("processes", process_tree)):
            try:
                s[k] = fn()
            except Exception:
                s[k] = None
        s["thermal"] = _thermal_state()
        s["scope"] = process_scope()
        s["app"] = app_usage(s.get("processes") or [], s["scope"])
        s["host_frameworks"] = [name for name in ("torch", "transformers", "mlx.core", "scipy", "trl") if name in sys.modules]
        pr = s.get("proc") or {}
        if pr.get("io_known"):
            if self._last_io is not None:
                t0, r0, w0 = self._last_io
                elapsed = max(1e-3, s["t"] - t0)
                s["read_mbps"] = max(0.0, (pr["read_gb"] - r0) * GB / 1e6 / elapsed)
                s["write_mbps"] = max(0.0, (pr["written_gb"] - w0) * GB / 1e6 / elapsed)
            self._last_io = (s["t"], pr["read_gb"], pr["written_gb"])
        m = s.get("mem") or {}
        if "swap_in_bytes" in m and "swap_out_bytes" in m:
            if self._last_swap is not None:
                t0, i0, o0 = self._last_swap
                elapsed = max(1e-3, s["t"] - t0)
                s["swap_in_mbps"] = max(0, (m["swap_in_bytes"] - i0) / 1e6 / elapsed)
                s["swap_out_mbps"] = max(0, (m["swap_out_bytes"] - o0) / 1e6 / elapsed)
            self._last_swap = (s["t"], m["swap_in_bytes"], m["swap_out_bytes"])
        with self._lock:
            self.last = s
            m, c, g, x = s.get("mem") or {}, s.get("cpu") or {}, s.get("gpu") or {}, s.get("mlx") or {}
            self.hist["used"].append(m.get("used_gb", 0))
            self.hist["swap"].append(m.get("swap_used_gb", 0))
            self.hist["mlx"].append(x.get("active_gb", 0))
            self.hist["foot"].append(pr.get("footprint_gb", 0))
            self.hist["app_total"].append(s["app"]["footprint_gb"])
            self.hist["p"].append(c.get("p_pct", 0))
            self.hist["e"].append(c.get("e_pct", 0))
            self.hist["gpu"].append(g.get("util_pct", 0))
        return s

    def start(self):
        if self._t and self._t.is_alive():
            return
        def loop():
            while True:
                try:
                    self.sample()
                except Exception:
                    pass
                time.sleep(self.period)
        self._t = threading.Thread(target=loop, daemon=True, name="bistro-macmon")
        self._t.start()

    def snapshot(self) -> tuple[dict[str, Any], dict[str, list]]:
        if not self.last:
            self.sample()
        with self._lock:
            return dict(self.last), {k: list(v) for k, v in self.hist.items()}


MON = Monitor()


# ── drop-ins for bistro.telemetry (same signatures, same CSS classes) ─────────────────────────────────────────────

def ram_telemetry() -> dict[str, float]:
    """Keys of bistro.telemetry.ram_telemetry, from macOS counters: used = app + wired + compressed."""
    m = memory()
    pu = process_usage()
    return {"rss_gb": round(pu["footprint_gb"], 2), "used_gb": round(m["used_gb"], 2),
            "avail_gb": round(max(0.0, m["total_gb"] - m["used_gb"]), 2), "total_gb": round(m["total_gb"], 2),
            "percent": round(min(100.0, m["used_gb"] / max(0.1, m["total_gb"]) * 100), 1)}


def telemetry_html(active_model_str: str = "no model loaded", last_gen_stats: str = "", active: bool = False) -> str:
    from html import escape
    from . import statefiles
    s, _ = MON.snapshot()
    m, c, g, x, pr = (s.get(k) or {} for k in ("mem", "cpu", "gpu", "mlx", "proc"))
    used, tot = m.get("used_gb", 0), m.get("total_gb", TOTAL_RAM/GB)
    ram_w = min(100, max(0, int(used / max(.1, tot) * 100)))
    p_w, e_w = c.get("p_pct", 0), c.get("e_pct", 0)
    cpu_pct = c.get("total_pct", 0)
    metrics=statefiles.read(paths.SETTINGS_DIR/'execution-metrics.json')
    from .workspace import runtime_state
    runtime=runtime_state()
    live=metrics if metrics.get('sampled_at',0)>time.time()-8 and metrics.get('runtime') and psutil.pid_exists(metrics.get('pid',-1)) else runtime
    if runtime.get('status')=='training':live=runtime
    if live.get('repo'):active_model_str=live['repo']
    raw=live.get('runtime','') if live.get('repo') else ''
    framework={'mlx':'MLX · Apple GPU','torch':'PyTorch','torch · MPS':'PyTorch · MPS','torch · CPU':'PyTorch · CPU'}.get(raw,raw)
    if not framework:framework='runtime idle'
    gpu_s=f' · <b>GPU</b> {g.get("util_pct",0):.0f}%' if g else ''
    gen=f'<span class="nx-t-pill nx-t-gen">{last_gen_stats}</span>' if last_gen_stats else ''
    hint=f'{N_P} performance cores: {p_w:.0f}% · {N_E} efficiency cores: {e_w:.0f}%' if N_P+N_E else f'{os.cpu_count() or 1} logical CPU cores · average utilization'
    app = s.get('app') or app_usage(s.get('processes') or [], s.get('scope') or {})
    app_label = 'Bistro' if (s.get('scope') or {}).get('desktop') and app.get('complete') else 'Bistro processes' if app.get('complete') else 'Bistro subtotal'
    app_size = f'{app["footprint_gb"]*1024:.0f} MiB' if app.get('known_count') else 'unavailable'
    memory_hint = ('Mac RAM covers every app plus system and compressed memory. '
                   'Bistro is the sum of identified process memory charges; open the monitor for component names, coverage and definitions. '
                   'A separate browser is excluded; native WebKit helpers are included when macOS identifies their owner. '
                   'Swap is whole-Mac memory on disk, not extra RAM used by Bistro. 1 GiB = 1,024 MiB.')
    return (f'<div class="nx-telem-bar"><span class="nx-t-item" title="{escape(hint)}">'
            f'<b>{escape(CHIP)}</b> · <b>CPU</b> {cpu_pct:.0f}%{gpu_s}</span><span class="nx-t-sep">·</span>'
            f'<span class="nx-t-item" title="{escape(memory_hint)}">'
            f'<b>Mac RAM</b> {used:.1f}/{tot:.0f} GiB <span class="nx-t-meter"><i style="width:{ram_w}%"></i></span>'
            f' · {app_label} {app_size} · swap {m.get("swap_used_gb",0):.1f} GiB</span>'
            f'<span class="nx-t-sep">·</span><span class="nx-t-item">{escape(framework)}</span>'
            f'<span class="nx-t-sep">·</span><span class="nx-t-model">{escape(active_model_str)}</span>{gen}</div>')


def usb_links() -> list[tuple[str, str]]:
    """(device, negotiated link speed) for USB devices, e.g. an NVMe enclosure stuck at 480 Mb/s (USB 2.0)."""
    import json as _json
    try:
        d = _json.loads(subprocess.run(["system_profiler", "-json", "SPUSBHostDataType"], capture_output=True,
                                       text=True, timeout=10).stdout)
    except Exception:
        return []
    out = []

    def walk(x):
        if isinstance(x, dict):
            if "USBDeviceKeyLinkSpeed" in x:
                out.append((str(x.get("_name", "?")), str(x["USBDeviceKeyLinkSpeed"])))
            for v in x.values():
                walk(v)
        elif isinstance(x, list):
            for v in x:
                walk(v)
    walk(d)
    return out
