"""Compact process and system readings with hover definitions."""
from __future__ import annotations

try:
    import fcntl
except ImportError:
    fcntl=None
import os
import time
import threading
import sys
import tempfile
from html import escape

from ..lean import registry as gr

from bistro.ui.common import ctl, out, split, sub

from .. import HAS_MLX, macmon, paths
from . import telemetry_dom

HINTS = {
    "◉ MANAGER": "Live unified-memory, CPU, GPU, thermal and disk state of this computer, sampled every 2 s without sudo.",
    "Refresh (s)": "Seconds between monitor redraws.",
    "Probe Disk Speed": "Write then read a temporary 128 MiB test file in each configured storage location, bypassing the page cache where supported. The test file is removed afterwards; locations do not change automatically.",
}

GB = 1 << 30


def _spark(vals: list[float], hi: float, color: str, w: int = 220, h: int = 34) -> str:
    if not vals:
        return ""
    hi = max(hi, max(vals), 1e-6)
    n = max(1, len(vals) - 1)
    pts = " ".join(f"{i * w / n:.1f},{h - v / hi * (h - 2) - 1:.1f}" for i, v in enumerate(vals))
    return (f'<svg width="{w}" height="{h}" viewBox="0 0 {w} {h}" style="display:block" role="img" '
            'aria-label="Recent trend, oldest on the left and newest on the right. The current reading is written beside this graph.">'
            f'<polyline points="{pts}" fill="none" stroke="{color}" stroke-width="1.6"/></svg>')


def _meter(frac: float) -> str:
    return f'<span class="nx-t-meter"><i style="width:{max(2, min(100, int(frac * 100)))}%"></i></span>'


def probe_speed(folder: str, mb: int = 128) -> tuple[float, float]:
    os.makedirs(folder, exist_ok=True)
    handle, p = tempfile.mkstemp(prefix=".bistro-speedprobe-", dir=folder)
    os.close(handle)
    fd=None
    try:
        buf = os.urandom(8 << 20)
        fd = os.open(p, os.O_WRONLY | os.O_TRUNC)
        if fcntl is not None and hasattr(fcntl,'F_NOCACHE'):fcntl.fcntl(fd, fcntl.F_NOCACHE, 1)
        t = time.perf_counter();written=0
        for _ in range(max(1,mb // 8)):
            view=memoryview(buf)
            while view:
                n=os.write(fd,view);written+=n;view=view[n:]
        os.fsync(fd);os.close(fd);fd=None
        w = written/1e6 / (time.perf_counter() - t)
        fd = os.open(p, os.O_RDONLY)
        if fcntl is not None and hasattr(fcntl,'F_NOCACHE'):fcntl.fcntl(fd, fcntl.F_NOCACHE, 1)
        t = time.perf_counter();read=0
        while chunk:=os.read(fd,8 << 20):read+=len(chunk)
        r = read/1e6 / (time.perf_counter() - t)
        return w,r
    finally:
        if fd is not None:os.close(fd)
        os.unlink(p)
        from pathlib import Path
        twin=Path(p).with_name('._'+Path(p).name)
        twin.unlink(missing_ok=True)


# Explanations live beside the readings, rather than in a separate manual.
_HELP = {
    "charge": "macOS physical footprint: private memory, compressed pages and charged graphics buffers. Overlaps RSS and MLX counters.",
    "resident": "Pages currently in physical RAM, including shared libraries. Summed RSS can count shared pages more than once.",
    "cpu": "Process CPU time as a share of all logical cores. One busy core on an eight-core Mac is 12.5%.",
    "io": "Change in process disk counters, MB/s. Includes no per-file attribution; RAM cache hits may avoid disk reads.",
    "pressure": "macOS memory pressure: normal, warning or critical, based on compression, paging and available memory.",
    "used": "All applications + wired memory + the compressed store. Covers the whole Mac.",
    "apps": "Estimated working memory of all applications on this computer.",
    "wired": "System and driver memory kept in physical RAM.",
    "compressed": "Physical RAM occupied by compressed pages.",
    "cached": "Recently read files retained in RAM; macOS can reclaim these pages.",
    "swap": "Memory stored on the startup disk. It can remain after pressure passes.",
    "paging": "Whole-Mac swap-in and swap-out page rates between samples, before compression.",
    "gpu": "Whole-Mac GPU activity and driver memory. Unified memory overlaps the process and RAM readings.",
    "pool": "Freed MLX buffers retained for reuse, within the runtime footprint.",
    "budget": "Disk limit; space is allocated as files are written. Occupancy uses allocated bytes, including exFAT overhead.",
}


def _help(label: str, definition: str, key: str) -> str:
    return (f'<span class="nx-mon-help" tabindex="0" aria-describedby="nx-mon-tip-{escape(key)}">'
            f'{escape(label)}<span class="nx-mon-question" aria-hidden="true">?</span>'
            f'<span class="nx-mon-tip" role="tooltip" id="nx-mon-tip-{escape(key)}">{escape(definition)}</span></span>')


def _size(gb) -> str:
    if gb is None:
        return "unavailable"
    if 0 < abs(gb) * 1024 < 1:
        return "&lt;1 MiB"
    return f"{gb * 1024:,.0f} MiB" if abs(gb) < 1 else f"{gb:,.2f} GiB"


def _rate(value) -> str:
    return "sampling…" if value is None else f"{value:.2f}"


def _section(title: str, content: str, key: str, note: str = "") -> str:
    return (f'<section class="nx-mon-section" data-mon-key="{key}" aria-labelledby="nx-mon-{key}">'
            f'<h3 id="nx-mon-{key}">{escape(title)}</h3>'
            + (f'<p class="nx-mon-note">{note}</p>' if note else "") + content + '</section>')


def _detail(title: str, content: str, key: str) -> str:
    return (f'<details class="nx-mon-details" data-mon-key="{key}"><summary>{escape(title)}</summary>'
            f'<div class="nx-mon-detail-body">{content}</div></details>')


def monitor_html(details: bool = True) -> str:
    if details:
        _request_details()
    s, h = macmon.MON.snapshot()
    m, c, g, x = (s.get(k) or {} for k in ("mem", "cpu", "gpu", "mlx"))
    processes = s.get("processes") or []
    app = s.get("app") or macmon.app_usage(processes, s.get("scope") or {})
    stamp = time.strftime("%H:%M:%S", time.localtime(s["t"])) if s.get("t") else "sampling"
    stale = time.time() - s.get("t", 0) > max(8, macmon.MON.period * 3)
    def metric(label, value, key, trend=None, hi=100):
        return (f'<div class="nx-mon-metric">{_help(label, _HELP.get(key, key), key)}'
                f'<strong>{value}</strong>' + (_spark(trend, hi, "#3ecfe0", h=22) if trend else "") + '</div>')
    charge = _size(app.get("footprint_gb")) if app.get("known_count") else "unavailable"
    cpu = f'{app["cpu_pct"]:.1f}%' if app.get("cpu_ready") else "sampling…"
    top = '<div class="nx-mon-grid">'
    top += metric("Bistro" if app.get("complete") else "Bistro subtotal", charge, "charge", h.get("app_total"), max(1, app.get("footprint_gb", 0)))
    top += metric("Memory", f'{_size(m.get("used_gb"))} / {m.get("total_gb", macmon.TOTAL_RAM / GB):g} GiB', "used", h.get("used"), macmon.TOTAL_RAM / GB)
    top += metric("Swap", _size(m.get("swap_used_gb")), "swap", h.get("swap"), max(1, m.get("swap_total_gb", 1)))
    top += '</div>'
    top += '<div class="nx-mon-breakdown">'
    for label, key, value in (("CPU", "cpu", cpu), ("Pressure", "pressure", m.get("pressure", "unavailable")),
            ("Apps", "apps", _size(m.get("app_gb"))), ("Wired", "wired", _size(m.get("wired_gb"))),
            ("Compressed", "compressed", _size(m.get("compressed_gb"))), ("File cache", "cached", _size(m.get("cached_gb")))):
        top += f'<span>{_help(label, _HELP[key], "strip-"+key)} <b>{value}</b></span>'
    top += '</div>'
    rows = []
    for p in processes:
        pid = int(p["pid"])
        io = f'{_rate(p.get("read_mbps"))} / {_rate(p.get("write_mbps"))}' if p.get("io_known", True) else "unavailable"
        tip = p.get("purpose", "Bistro process") + f' PID {pid}.'
        if p.get("io_known"):
            tip += f' Total read {_size(p.get("read_gb"))}; written {_size(p.get("written_gb"))}.'
        rows.append(f'<tr data-mon-key="process-{pid}-{p.get("created", 0)}"><th>{_help(p["role"], tip, "pid-"+str(pid))}'
                    f'</th><td>{_size(p.get("footprint_gb")) if p.get("footprint_known", True) else "unavailable"}</td>'
                    f'<td>{_size(p.get("rss_gb"))}</td><td>{f'{p["cpu_pct"]:.1f}%' if p.get("cpu_pct") is not None else "sampling…"}</td><td>{io}</td></tr>')
    headers = '<th>Process</th>' + ''.join('<th>'+_help(label, _HELP[key], 'col-'+key)+'</th>' for label,key in
        (("Footprint", "charge"), ("RSS", "resident"), ("CPU", "cpu"), ("Read / write · MB/s", "io")))
    table = '<div class="nx-mon-table-scroll"><table class="nx-mon-table"><thead><tr>'+headers+'</tr></thead><tbody>'+''.join(rows)+'</tbody></table></div>'
    per = c.get("per", [])
    compute = '<div class="nx-mon-breakdown">'
    compute += f'<span title="Whole-Mac CPU activity">P cores <b>{c.get("p_pct", 0):.0f}%</b> · E cores <b>{c.get("e_pct", 0):.0f}%</b></span>'
    compute += f'<span>{_help("GPU", _HELP["gpu"], "gpu")} <b>{g.get("util_pct", 0):.0f}% · {_size(g.get("in_use_gb"))}</b></span>'
    compute += f'<span title="macOS thermal state">Thermal <b>{escape(s.get("thermal", "unavailable"))}</b></span>'
    compute += f'<span>{_help("Swap in / out", _HELP["paging"], "paging")} <b>{_rate(s.get("swap_in_mbps"))} / {_rate(s.get("swap_out_mbps"))} MB/s</b></span></div>'
    compute += '<div class="nx-mon-breakdown">'+''.join(f'<span>Core {i+1} <b>{v:.0f}%</b></span>' for i,v in enumerate(per))+'</div>'
    for label, field, key in (("MLX active", "active_gb", "charge"), ("MLX pool", "cache_gb", "pool"), ("MLX peak", "peak_gb", "charge")):
        if x: compute += f'<span class="nx-mon-runtime">{_help(label, _HELP[key], "runtime-"+field)} <b>{_size(x.get(field))}</b> </span>'
    storage = []
    settings = paths.settings()
    for kind,base,label in (("root",paths.ROOT,"Library"),("fast",paths.FAST,"Work cache")):
        used = _DETAILS.get(kind)
        budget = paths.budget(kind)
        speed = settings.get("disk_speed",{}).get(paths.volume_of(base))
        speed_text = f'R {speed[1]:.0f} / W {speed[0]:.0f} MB/s' if speed else "speed pending"
        tip = str(base) + ". " + _HELP["budget"]
        if speed and len(speed)>2: tip += " Speed sample " + time.strftime("%H:%M:%S", time.localtime(speed[2])) + "; temporary 32 MiB test."
        storage.append(f'<tr><th>{_help(label,tip,"disk-"+kind)}</th><td>{_size(used/GB) if used is not None else "sampling…"}</td>'
                       f'<td>{f"{budget:g} GiB" if budget else "unlimited"}</td><td>{speed_text}</td></tr>')
    for v in s.get("vol") or []:
        storage.append(f'<tr><th>{escape(v["name"])}</th><td colspan="3">{_size(v.get("free_gb"))} free / {_size(v.get("total_gb"))}</td></tr>')
    disk = '<table class="nx-mon-table"><thead><tr><th>Storage</th><th>Allocated</th><th>Limit</th><th>Sequential speed</th></tr></thead><tbody>'+''.join(storage)+'</tbody></table>'
    extra = '<div class="nx-mon-breakdown">'+''.join(f'<span>{escape(n)} <b>{escape(str(v))}</b></span>' for n,v in _DETAILS.get("links",[]))+'</div>'
    try:
        from .. import headroom
        fit = headroom.host()
        fields = (("Load headroom", "available"), ("Cache headroom", "spare"), ("Safety allowance", "reserve"), ("Load floor", "floor"))
        content = '<div class="nx-mon-breakdown">'+''.join(f'<span>{_help(label, "Memory-fitting estimate; these values overlap.", "fit-"+key)} <b>{_size(fit[key]/GB)}</b></span>' for label,key in fields)+'</div>'
        content += '<div class="nx-mon-breakdown">'+''.join(f'<span>{escape(label)} <code>{escape(str(paths.folder(kind)))}</code></span>' for kind,label in paths.FOLDERS.items())+'</div>'
        extra += _detail("Fit estimates · folders", content, "fit-folders")
    except (OSError, KeyError, ValueError):
        pass
    return ('<div class="nx-monitor nx-monitor-compact"><div class="nx-mon-stamp">'+escape(macmon.CHIP)+' · '+stamp+(' · stale' if stale else '')+'</div>'
            +top+table+compute+disk+extra+'</div>')


_DETAILS = {"t": 0.0, "errors": {}}
_DETAIL_LOCK = threading.Lock()
_PROBE_LOCK = threading.Lock()
_LAST_PROBE = [0.0]
_PROBE_ERRORS = {}


def request_speed_probe():
    """On opening the monitor, probe stale readings in one bounded background job."""
    if time.monotonic() - _LAST_PROBE[0] < 60 or not _PROBE_LOCK.acquire(blocking=False):
        return
    def run():
        results = dict(paths.settings().get("disk_speed", {}))
        try:
            seen = set()
            for folder in (paths.ROOT, paths.FAST):
                volume = paths.volume_of(folder)
                if volume in seen:
                    continue
                seen.add(volume)
                try:
                    write, read = probe_speed(str(folder), mb=32)
                    results[volume] = [write, read, time.time()]
                    _PROBE_ERRORS.pop(volume, None)
                except OSError as e:
                    _PROBE_ERRORS[volume] = e.strerror or type(e).__name__
                    continue
            paths.save_settings(disk_speed=results)
        finally:
            _LAST_PROBE[0] = time.monotonic()
            _PROBE_LOCK.release()
    threading.Thread(target=run, daemon=True, name="bistro-disk-probe").start()


def _request_details():
    # Filesystem traversal and system_profiler never run on a render/request thread. One sample per 60 seconds.
    if time.monotonic() - _DETAILS["t"] < 60 or not _DETAIL_LOCK.acquire(blocking=False):
        return
    def collect():
        try:
            for kind in ("root", "fast"):
                try:
                    _DETAILS[kind] = paths.usage(kind)
                    _DETAILS["errors"].pop(kind, None)
                except OSError as e:
                    _DETAILS[kind] = None
                    _DETAILS["errors"][kind] = e.strerror or type(e).__name__
            _DETAILS["links"] = macmon.usb_links()
        finally:
            _DETAILS["t"] = time.monotonic()
            _DETAIL_LOCK.release()
    threading.Thread(target=collect, daemon=True, name="bistro-storage-sample").start()


def build_monitor_tab(telem_bar) -> None:
    macmon.MON.start()
    with gr.Tab("◉ MANAGER"):
        with split():
            with ctl():
                sub("sampling")
                period = gr.Slider(1, 10, value=2, step=1, label="Refresh (s)")
                probe = gr.Button("Probe Disk Speed", variant="secondary")
                probe_out = gr.Textbox(label="Disk Probe", interactive=False, lines=3, elem_classes=["nx-status"])
            with out():
                panel = gr.HTML(monitor_html(details=False), elem_id="nx-monitor-live")
                sample = gr.Textbox(visible=False)
                visible = gr.Checkbox(value=False, visible=False)
        timer = gr.Timer(2.0)
        timer.tick(lambda shown: monitor_html() if shown else gr.skip(), visible, sample,
                   js=telemetry_dom.VISIBLE, queue=False, show_progress="hidden", api_name=False).then(
                       None, sample, None, js=telemetry_dom.UPDATE, queue=False, api_name=False)
        period.change(lambda p: gr.Timer(float(p)), period, timer, queue=False, api_name=False)

        def do_probe():
            res = dict(paths.settings().get("disk_speed", {}))
            lines = []
            for base in (paths.ROOT, paths.FAST):
                try:
                    w, r = probe_speed(str(base))
                    res[paths.volume_of(base) if paths.volume_of(base) != "/" else "/"] = [w, r, time.time()]
                    lines.append(f"{base}: write {w:.0f} MB/s · read {r:.0f} MB/s (uncached)")
                except Exception as e:
                    lines.append(f"{base}: {type(e).__name__}: {e}")
            paths.save_settings(disk_speed=res)
            return "\n".join(lines)

        probe.click(do_probe, None, probe_out, api_name="probe_disks")
