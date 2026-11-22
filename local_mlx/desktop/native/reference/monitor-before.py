"""Global live monitor: owned app processes, whole-Mac conditions and explained storage readings."""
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

import gradio as gr

from bistro.ui.common import ctl, out, split, sub

from .. import HAS_MLX, macmon, paths
from . import telemetry_dom

HINTS = {
    "◉ MANAGER": "Live unified-memory, CPU, GPU, thermal and disk state of this Mac, sampled every 2 s without sudo.",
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
    "charge": "macOS physical footprint: memory charged to this process, including its private working data, compressed app-owned pages and charged graphics buffers. Read-only library and file pages that macOS can reload are mostly excluded. It is an accounting figure, not just bytes currently sitting in RAM. Do not add it to resident memory or to MLX's allocation counters.",
    "resident": "Resident Set Size (RSS): pages this process currently has in physical RAM, including some shared libraries and data loaded from files. Compressed or swapped-out pages are not resident. RSS and memory charge answer different questions; they overlap and must not be added. Summed RSS can count shared pages more than once.",
    "cpu": "Share of all logical CPU cores, averaged between samples. 100% means the whole machine's CPU capacity; on an eight-core Mac, one fully occupied core is about 12.5%. This is Bistro's measured process CPU time, not every app's activity.",
    "io": "Read / write throughput from macOS process I/O counters between samples, in decimal megabytes per second (MB/s). These are not download speeds. Reads served from RAM and data accessed through memory-mapped files or the GPU are not a complete per-file I/O trace. An unavailable counter is shown as unavailable, rather than zero.",
    "pressure": "macOS memory pressure describes how hard the system is working to supply RAM, considering reclaimable pages, compression and paging. Normal is comfortable; warning means growing contention; critical means serious strain. A high used-memory number alone does not diagnose a problem.",
    "used": "Whole-Mac estimate: application data + system memory that must stay in RAM + the RAM occupied by compressed data. It includes every app, not just Bistro. Reclaimable file cache and unused pages are shown separately; all these diagnostic counters need not form a perfectly additive partition.",
    "apps": "Estimated RAM holding the working data of applications across the entire Mac: their objects, buffers and other live data. This is not Bistro's individual memory charge and not a sum of the process table's RSS values.",
    "wired": "RAM kept resident by macOS, drivers and device allocations; it cannot simply be compressed or moved to disk. This reading covers the whole system.",
    "compressed": "The RAM occupied by macOS's compressed memory store. macOS packs less-active application data to make room. This is the compressed store's physical size, not the original size of the pages it contains.",
    "cached": "Recently read files kept in RAM so they can be opened again quickly. macOS can reclaim this file cache when applications need memory. It is not the on-disk work cache shown below and is not automatically wasted RAM.",
    "swap": "Less-active memory stored on the Mac's startup disk instead of RAM. Existing swap can remain after earlier pressure has passed. Its size alone does not prove current slowdown or identify Bistro as the cause. Live page movement below helps distinguish old swap from current activity; attribution to a particular app is unavailable here.",
    "paging": "Change in vm_stat swap-in / swap-out page counters between samples, for the whole Mac. Rates express memory-page bytes before compression, not measured SSD traffic. Reading brings memory back from swap; writing sends memory to swap. These counters cannot say which app caused the movement.",
    "gpu": "GPU activity and graphics-driver memory reported by macOS for all apps, including window drawing, video and other models. Unified memory is shared with the CPU; do not add this memory figure to system RAM used or to Bistro's process charge.",
    "pool": "MLX retains freed allocation buffers for reuse to avoid allocating them again. Active buffers and this reusable pool are parts of runtime memory, not extra amounts to add to the process charge. A limit is a ceiling, not a reservation; empty means no retained buffers.",
    "budget": "An upper limit for files Bistro stores here, not space already reserved or RAM already allocated. Occupancy counts filesystem-allocated bytes, including exFAT's per-file allocation cost. The scan covers this exact folder; separately redirected folders and other applications' caches are not included.",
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
    scope = s.get("scope") or {}
    app = s.get("app") or macmon.app_usage(processes, scope)
    total = m.get("total_gb", macmon.TOTAL_RAM / GB)
    sampled = s.get("t", 0)
    stale = time.time() - sampled > max(8, macmon.MON.period * 3)
    stamp = time.strftime("%H:%M:%S", time.localtime(sampled)) if sampled else "pending"
    out = []

    # The same state the compact strip reads; this does not import a model framework.
    from .. import statefiles
    runtime = statefiles.read(paths.SETTINGS_DIR / "runtime-state.json")
    execution = statefiles.read(paths.SETTINGS_DIR / "execution-metrics.json")
    if execution.get("sampled_at", 0) > time.time() - 8 and any(p["pid"] == execution.get("pid") for p in processes):
        runtime = execution
    model = runtime.get("repo") or "No model loaded"
    engine = runtime.get("runtime") or "Model runtime idle"
    cpu_text = f'{app["cpu_pct"]:.1f}%' if app.get("cpu_ready") else "sampling…"
    charge_label = "Bistro · tracked memory charge" if app.get("complete") else "Bistro · measured subtotal"
    measured_charge = _size(app["footprint_gb"]) if app.get("known_count") else "unavailable"
    coverage = ("Includes the Python interface, native window and WebKit helpers attributed to this window, plus its model/tool workers. "
                if scope.get("desktop") and scope.get("web_helpers") == "attributed" else
                "Includes the Python interface and its workers. Your browser is shared with other pages and is excluded. "
                if not scope.get("desktop") else
                "Includes the Python interface, native window and identified workers. WebKit ownership could not be fully measured; this is a subtotal. ")
    if any(not p.get("footprint_known", True) for p in processes):
        coverage += "A memory-charge counter is unavailable for one or more processes; those are excluded from the subtotal. "
    coverage += "Each process is counted once. Shared OS services and other apps are excluded."
    hero = (f'<div class="nx-mon-overview"><div class="nx-mon-primary">'
            f'{_help(charge_label, _HELP["charge"], "total-charge")}<strong>{measured_charge}</strong>'
            f'<span>{app["count"]} identified component processes</span>'
            f'{_spark(h.get("app_total", []), max(1, app["footprint_gb"]), "#d3ac66")}</div>'
            f'<div class="nx-mon-context"><b>{escape(str(model))}</b><span>{escape(str(engine))}</span>'
            f'<span>{_help("Bistro CPU", _HELP["cpu"], "app-cpu")} <b>{cpu_text}</b></span>'
            f'<small>{"Reading is stale · " if stale else ""}Sample {stamp} · updates about every {macmon.MON.period:g} seconds</small></div></div>')
    out.append(_section("Bistro now", hero, "bistro", escape(coverage)))

    headers = ''.join(f'<th scope="col">{_help(label, _HELP[key], "col-" + key)}</th>' for label, key in (
        ("Memory charge", "charge"), ("In RAM now · RSS", "resident"), ("CPU share", "cpu"), ("Read / write now", "io")))
    rows, cumulative = [], []
    for p in processes:
        pid = int(p["pid"])
        charge = _size(p.get("footprint_gb")) if p.get("footprint_known", True) else "unavailable"
        cpu = f'{p["cpu_pct"]:.1f}%' if p.get("cpu_pct") is not None else "sampling…"
        io = (f'{_rate(p.get("read_mbps"))} / {_rate(p.get("write_mbps"))}<small>MB/s</small>'
              if p.get("io_known", True) else "unavailable")
        rows.append(f'<tr data-mon-key="process-{pid}-{p.get("created", 0)}"><th scope="row">'
                    f'{_help(p["role"], p.get("purpose", "A process belonging to Bistro."), "pid-" + str(pid))}'
                    f'<small>Process ID {pid}</small></th><td>{charge}</td><td>{_size(p.get("rss_gb"))}</td><td>{cpu}</td><td>{io}</td></tr>')
        lifetime = (f'{_size(p.get("read_gb"))} read · {_size(p.get("written_gb"))} written'
                    if p.get("io_known", True) else "I/O counters unavailable")
        cumulative.append(f'<li><b>{escape(p["role"])}</b> · {pid}: {lifetime}</li>')
    table = ('<div class="nx-mon-table-scroll"><table class="nx-mon-table"><thead><tr><th scope="col">Component</th>'
             + headers + '</tr></thead><tbody>' + ''.join(rows) + '</tbody></table></div>')
    expl = ('<p>Memory charge is the app-owned accounting figure; RSS is what is resident in RAM right now. '
            '<b>They overlap. Do not add them together.</b> The table measures processes, not a guessed breakdown of Python objects or individual panels.</p>')
    frameworks = s.get("host_frameworks")
    if frameworks is not None:
        expl += ('<p>Model frameworks imported in the <b>Python interface process</b>: '
                 + (escape(', '.join(frameworks)) if frameworks else 'none of Torch, Transformers, MLX, SciPy or TRL')
                 + '. Separate runtime workers are listed above when running.</p>')
    io_detail = ('<p>At startup, Python reads libraries and the window reads UI assets. Model workers may then read weights, datasets, '
                 'attention caches or offloaded layers. The OS counters below measure activity, <b>not the names or causes of individual reads</b>; '
                 'a file-cache hit may avoid a physical disk read. Network downloads are a different measurement. Totals cover each process’s lifetime, '
                 'which may start before this monitor opened. While this monitor is open, its automatic speed check can add a 32 MiB temporary-file '
                 'write and read per configured volume each minute; that is monitor activity, not a model download.</p><ul>' + ''.join(cumulative) + '</ul>')
    jobs = []
    if _PROBE_LOCK.locked():
        jobs.append("The automatic disk-speed check is currently reading/writing its temporary test file.")
    if _DETAIL_LOCK.locked():
        jobs.append("The background storage scan is currently reading directory metadata to measure occupied disk space.")
    io_detail += ('<p>' + escape(' '.join(jobs)) + '</p>') if jobs else '<p>No disk self-test or storage-size scan is currently running.</p>'
    out.append(_section("Where Bistro’s memory goes", table + expl + _detail("What is being read or written?", io_detail, "io-detail"), "components"))

    pressure = m.get("pressure", "unknown")
    pressure_text = {"normal": "Comfortable · normal memory pressure", "warn": "Under strain · memory pressure warning", "critical": "Critical memory pressure"}.get(pressure, "Memory pressure unavailable")
    def metric(label, value, definition, key, extra=""):
        return f'<div class="nx-mon-metric">{_help(label, definition, key)}<strong>{value}</strong>{extra}</div>'
    system = '<div class="nx-mon-grid">'
    system += metric("Memory pressure", escape(pressure_text), _HELP["pressure"], "pressure")
    system += metric("Mac RAM in use", f'{_size(m.get("used_gb"))} / {total:g} GiB', _HELP["used"], "used", _spark(h.get("used", []), total, "#d65b55"))
    swap_note = "Measuring current page movement…"
    if s.get("swap_in_mbps") is not None:
        incoming, outgoing = s["swap_in_mbps"], s["swap_out_mbps"]
        swap_note = ("No swap pages moved in the last sample." if not incoming and not outgoing else
                     f'Back to RAM {incoming:.2f} MB/s · to disk {outgoing:.2f} MB/s (memory-page bytes).')
    system += metric("Memory on disk · swap", _size(m.get("swap_used_gb")), _HELP["swap"], "swap",
                     f'<small>{_help(swap_note, _HELP["paging"], "paging")}</small>'
                     + _spark(h.get("swap", []), max(1, m.get("swap_total_gb", 1)), "#d3ac66"))
    system += '</div><div class="nx-mon-breakdown">'
    for label, key, field in (("All applications", "apps", "app_gb"), ("System / locked RAM", "wired", "wired_gb"),
                              ("Compressed store", "compressed", "compressed_gb"), ("Reclaimable file cache", "cached", "cached_gb")):
        system += f'<span>{_help(label, _HELP[key], key)} <b>{_size(m.get(field))}</b></span>'
    system += f'<span>{_help("Unused / read-ahead RAM", "Unused memory, including pages macOS has read ahead in case a file is needed soon. These are operating-system page counters; the operating system also reclaims file caches and compresses pages, so this is not the sole measure of capacity available to an app.", "free")} <b>{_size(m.get("free_gb"))}</b></span></div>'
    per = c.get("per", [])
    cpu_value = sum(per) / len(per) if per else 0
    cpu_detail = f'All CPU cores {cpu_value:.0f}% busy' if per else 'CPU reading unavailable'
    if macmon.N_P or macmon.N_E:
        cpu_detail += f' · {macmon.N_P} performance cores {c.get("p_pct", 0):.0f}% · {macmon.N_E} efficiency cores {c.get("e_pct", 0):.0f}%'
    compute = f'<p>{_help(cpu_detail, "Whole-Mac CPU activity. Performance cores prioritize speed; efficiency cores handle work at lower power. These percentages cover all apps and are averaged over the cores in each group.", "system-cpu")}</p>'
    compute += '<p>' + _help(f'GPU {g["util_pct"]:.0f}% busy · {_size(g.get("in_use_gb"))} driver-reported memory' if g else 'GPU reading unavailable', _HELP["gpu"], "gpu") + '</p>'
    thermal = s.get("thermal", "unknown")
    thermal_plain = {"nominal": "Normal temperature", "fair": "Slightly warm", "serious": "Hot · macOS may reduce speed", "critical": "Very hot · substantial speed reduction possible"}.get(thermal, "Temperature status unavailable")
    compute += '<p>' + _help(thermal_plain, "macOS's thermal state, not a temperature in degrees. When heat rises, the system can reduce CPU/GPU clock speeds. This is system-wide and need not be caused by Bistro.", "thermal") + '</p>'
    compute += '<div class="nx-mon-breakdown">'
    for label, hist_key, value, color in (("Performance cores", "p", c.get("p_pct"), "#86b7a2"),
                                           ("Efficiency cores", "e", c.get("e_pct"), "#d3ac66"),
                                           ("All-app GPU activity", "gpu", g.get("util_pct"), "#7cc9ce")):
        if value is not None:
            compute += f'<span>{label} · {value:.0f}% busy' + _spark(h.get(hist_key, []), 100, color) + '</span>'
    compute += '</div><p>' + escape(' · '.join(f'Core {i + 1}: {value:.0f}%' for i, value in enumerate(per))) + '</p>'
    out.append(_section("Your whole Mac", system + _detail("CPU, graphics and temperature", compute, "compute"), "mac", f'{escape(macmon.CHIP)} · these readings include every app and macOS, not just Bistro.'))

    try:
        from .. import headroom
        hh = headroom.host()
        margin = headroom.RECOVERY_MARGIN if headroom._SHORT[0] else headroom.WARN_MARGIN
        short = hh["headroom"] < margin or hh["pressure"] >= 4  # read-only: opening the monitor does not change the policy
        status = ('Reusable memory caches are being limited to leave room for other apps.' if short else
                  'Reusable memory caches are allowed while the safety allowance remains.')
        policy = ('<p>' + status + ' This concerns saved attention state and freed MLX buffers in <b>RAM</b>; '
                  'it does not download models or reserve disk space. Caches save repeated work and can be discarded and rebuilt.</p>')
        estimates = '<dl class="nx-mon-definitions">'
        for label, key, definition in (
            ("Estimated memory a load could reclaim", "available", "Free RAM plus cached file data macOS can discard, plus an estimate of space that further memory compression could save. Reclaiming it can require work; it is not all physically free RAM. Potential compression savings are ignored when pressure is critical."),
            ("More cautious cache-growth estimate", "spare", "A more conservative version of the load estimate: it assumes only half as much help from further memory compression. It decides whether retaining optional caches would leave enough space for other apps."),
            ("Cache safety allowance", "reserve", "A policy allowance left to the operating system and other apps: 7% of RAM, clamped between 2 and 7 GiB. It is not an allocated buffer."),
            ("Minimum load safety allowance", "floor", "The fitter keeps this amount out of its estimated load budget: the smaller of 10% of RAM or 2 GiB. Larger models use offloading in fit mode, rather than being refused.")):
            estimates += f'<dt>{_help(label, definition, "fit-" + key)}</dt><dd>{_size(hh[key] / GB)}</dd>'
        estimates += ('<dt>Extra buffer before retaining caches</dt><dd>' + _size(margin / GB) + '</dd></dl>'
                      '<p>The extra buffer is 1 GiB normally; after a shortage it waits for 2 GiB before allowing growth again, '
                      'to avoid repeatedly releasing and rebuilding the same cache. These estimates overlap; do not add them together. '
                      'This is a memory-fitting policy adapted from the Splash project, not a second measurement of installed RAM.</p>')
        estimates += ('<p>Oversize-load behavior: ' + ('fit the model by streaming layers or experts when needed.' if headroom.mode() == 'fit' else
                      'use the explicit runtime settings; automatic fitting is not selected.') + '</p>')
        if x:
            policy += '<div class="nx-mon-breakdown">'
            policy += f'<span>{_help("MLX active buffers", "Model arrays and current calculation buffers allocated by MLX. These are within the runtime process charge, not an extra amount to add to it.", "mlx-active")} <b>{_size(x.get("active_gb"))}</b></span>'
            policy += f'<span>{_help("MLX reusable pool", _HELP["pool"], "mlx-pool")} <b>{_size(x.get("cache_gb"))}</b></span>'
            policy += f'<span>{_help("MLX peak since reset", "Highest MLX allocation counter since its last reset. It is historical, not current use, and not the peak footprint of the entire app.", "mlx-peak")} <b>{_size(x.get("peak_gb"))}</b></span></div>'
        else:
            policy += '<p>No live MLX allocation sample is available. This does not imply that other runtimes use no memory; their processes appear above.</p>'
        out.append(_section("Leaving room for other apps", policy + _detail("How the memory-fitting estimates work", estimates, "fit-detail"), "fitting"))
    except (OSError, KeyError, ValueError):
        out.append(_section("Leaving room for other apps", '<p>Memory-fitting estimates are temporarily unavailable; measured process and system readings are separate.</p>', "fitting"))

    settings = paths.settings()
    storage = []
    for kind, base, title in (("root", paths.ROOT, "Library and output folder"), ("fast", paths.FAST, "Rebuildable work cache")):
        budget, used = paths.budget(kind), _DETAILS.get(kind)
        occupied = _size(used / GB) if used is not None else "measuring files…"
        error = _DETAILS.get("errors", {}).get(kind)
        if error:
            occupied = "unavailable · " + escape(error)
        ceiling = f'{budget:g} GiB limit' if budget else 'no configured limit'
        empty = ' <b>Empty:</b> no cache files currently occupy space here.' if used == 0 and kind == "fast" else ''
        purpose = ('Persistent downloads, datasets, conversions, adapters and exports. Separately redirected folders are outside this count.' if kind == "root" else
                   'Optional saved attention state (KV cache, reused prompt calculations) and prepared streamed-weight copies, when routed here. '
                   'These files trade some disk space for reuse or lower RAM use. They can be rebuilt; an empty cache is normal before a feature needs it.')
        routed = []
        for setting_key, label in (("kv_location", "saved attention"), ("stream_location", "streamed weight copies")):
            if settings.get(setting_key, "fast") == kind:
                routed.append(label)
        storage.append(f'<div class="nx-mon-storage"><h4>{escape(title)}</h4><code>{escape(str(base))}</code>'
                       f'<p><b>{occupied}</b> occupied · {_help(ceiling, _HELP["budget"], "budget-" + kind)}{empty}</p>'
                       f'<p>{purpose}</p><p>Cache routes here: {escape(", ".join(routed)) if routed else "none of the two cache tiers"}.</p></div>')
    same = paths.volume_of(paths.ROOT) == paths.volume_of(paths.FAST)
    speed_expl = ('The setting historically called “fast folder” is a <b>cache location</b>, not a faster edition of Bistro. '
                  'A different disk only helps if its measured speed and latency are better. '
                  + ('Both folders are on the same volume, so this split provides no faster disk tier. ' if same else 'The two folders are on different volumes. ')
                  + 'The limits shown above do not preallocate space and consume no RAM. Set locations and limits in MANAGER → folders.')
    storage_html = '<div class="nx-mon-storage-grid">' + ''.join(storage) + '</div><p>' + speed_expl + '</p>'
    speed_rows = []
    speeds = settings.get("disk_speed", {})
    for v in s.get("vol") or []:
        sp = speeds.get(v["path"])
        if sp:
            age = f'{max(0, time.time() - sp[2]) / 60:.0f} min ago' if len(sp) > 2 else 'time not recorded'
            speed = f'read {sp[1]:.0f} MB/s · write {sp[0]:.0f} MB/s · {age}'
        else:
            speed = ('measuring automatically…' if _PROBE_LOCK.locked() and v['path'] in (paths.volume_of(paths.ROOT), paths.volume_of(paths.FAST)) else 'not measured in this monitor session')
        probe_error = _PROBE_ERRORS.get(v["path"])
        if probe_error:
            speed += ' · last check failed: ' + probe_error
        speed_rows.append(f'<tr><th scope="row">{escape(v["name"])}</th><td>{_size(v.get("free_gb"))} free / {_size(v.get("total_gb"))}</td><td>{escape(speed)}</td></tr>')
    storage_html += '<div class="nx-mon-table-scroll"><table class="nx-mon-table"><thead><tr><th>Disk</th><th>Space on disk</th><th>Measured sequential speed</th></tr></thead><tbody>' + ''.join(speed_rows) + '</tbody></table></div>'
    storage_html += '<p class="nx-mon-note">Opening this monitor automatically runs a short 32 MiB write/read check in the two configured folders, at most once a minute per volume. The test file is removed afterwards. This is a speed sample, not the current I/O rate or a promise of model speed.</p>'
    links = _DETAILS.get("links", [])
    extra = '<p>File occupancy is scanned in the background, at most once a minute. Overlapping folders are not additive. The scan counts allocated bytes, including exFAT’s small-file overhead.</p>'
    extra += '<ul>' + ''.join(f'<li>{escape(label)}: <code>{escape(str(paths.folder(kind)))}</code></li>' for kind, label in paths.FOLDERS.items()) + '</ul>'
    if links:
        extra += '<p>USB connections report negotiated link speed, not actual file throughput:</p><ul>' + ''.join(f'<li>{escape(n)}: {escape(sp)}' + (' · USB 2.0 link; this can limit an SSD even when the drive itself is fast.' if str(sp).startswith('480') else '') + '</li>' for n, sp in links) + '</ul>'
    storage_html += _detail("Folder destinations and connection details", extra, "folder-detail")
    out.append(_section("Storage · files, not RAM", storage_html, "storage"))
    units = ('<p class="nx-mon-units">Memory and file sizes use binary units (GiB and MiB, the binary forms of GB and MB): 1 GiB = 1,024 MiB; 1 MiB = 1,048,576 bytes. Speed uses decimal MB/s (1,000,000 bytes per second). '
             'Graphs show recent trends (up to three minutes), oldest left and newest right; written values are the current readings. '
             'Hover or focus a label with <span class="nx-mon-question">?</span> for its definition. “Sampling…” means a second reading is needed; “unavailable” means the counter could not be read.</p>')
    return '<div class="nx-monitor">' + ''.join(out) + units + '</div>'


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
