"""Actual operation/download progress shared with the lightweight UI; no framework imports."""
from __future__ import annotations

import contextlib
from collections import deque
from contextvars import ContextVar
import html
import json
import os
import sys
from pathlib import Path
import threading
import time
import uuid

from . import paths, statefiles

_LOCK = threading.RLock()
_VALUE = {}
_THREAD = None
_DIRTY = threading.Event()
_CLOSED = threading.Event()
_BARS = {}
_ACTIVITY = deque(maxlen=160)
_LOAD_UPDATES = ContextVar("bistro_load_updates", default=True)
_MODEL_LOAD = ContextVar("bistro_model_load", default=False)
_LOAD_OBSERVER = ContextVar("bistro_load_observer", default=None)
SINK = None  # execution process -> host NDJSON; host publishes directly to lean.state
STAGE_LABELS = {
    "resolve": "Resolve", "wait": "Wait for accelerator", "download": "Download",
    "config": "Read configuration", "build": "Build model", "weights": "Load weights",
    "placement": "Place weights in memory", "quantize": "Quantize", "convert": "Convert",
    "attention": "Attention", "draft": "Speculative draft", "kernel": "Kernels", "warmup": "Warm-up", "ready": "Ready",
    "measure": "Measure", "setup": "Prepare runtime", "execution": "Configure execution",
    "machine": "Start machine",
}
STAGES = tuple(STAGE_LABELS)
_COUNTERS = ("completed", "total", "unit", "file", "speed_bps", "file_completed", "file_total")


def file():
    return paths.SETTINGS_DIR / "operation.json"


def _writer():
    while True:
        _DIRTY.wait()
        if _CLOSED.is_set():return
        time.sleep(.15)
        if _CLOSED.is_set():return
        with _LOCK:
            value = dict(_VALUE)
            _DIRTY.clear()
            try:
                statefiles.write(file(), value)
            except OSError:
                pass


def publish(topic, value):
    if SINK is not None:
        SINK(topic, value)
    else:
        from .lean.state import publish as emit
        emit(topic, value)


def receive(topic, value, *, relay=False):
    """Host side of the worker pipe. No timers or framework imports."""
    from .lean.state import publish as emit
    if topic == 'activity':
        if relay and SINK is not None:
            SINK(topic, value)
            return
        with _LOCK:
            _ACTIVITY.append(value)
            emit(topic, list(_ACTIVITY))
            try:
                log = paths.SETTINGS_DIR / "activity.log"
                log.parent.mkdir(parents=True, exist_ok=True)
                if log.exists() and log.stat().st_size >= 2 << 20:
                    log.replace(log.with_suffix(".log.1"))
                fd = os.open(log, os.O_APPEND | os.O_CREAT | os.O_WRONLY, 0o600)
                with os.fdopen(fd, "a", encoding="utf-8") as stream:
                    stream.write(json.dumps(value, ensure_ascii=False, default=str) + "\n")
            except OSError:
                pass
        return
    if topic == 'load':
        with _LOCK:
            _VALUE.clear()
            _VALUE.update(value)
        statefiles.write(file(), value)
    elif topic == 'runtime':
        statefiles.write(paths.SETTINGS_DIR/'runtime-state.json', value)
    if relay and SINK is not None:SINK(topic,value)
    else:emit(topic, value)


def activity(kind, text, **fields):
    """Add an event to the host's bounded activity history and the application log."""
    event = dict(fields, id=uuid.uuid4().hex, kind=kind, text=str(text), time=time.time())
    if SINK is not None:
        SINK("activity", event)
    else:
        receive("activity", event)
    print("[BISTRO Activity] " + json.dumps(event, ensure_ascii=False, default=str), file=sys.stderr, flush=True)
    return event


@contextlib.contextmanager
def without_load_updates():
    """Use shared lease cleanup for background downloads without touching the load panel."""
    token = _LOAD_UPDATES.set(False)
    try:
        yield
    finally:
        _LOAD_UPDATES.reset(token)


def update(**values):
    global _THREAD
    if not _LOAD_UPDATES.get():
        return
    with _LOCK:
        now = time.time()
        _VALUE.update(values, updated=now, pid=os.getpid())
        _VALUE["elapsed_s"] = max(0, now - _VALUE.get("started", now))
        key = _VALUE.get("stage")
        stages = _VALUE.setdefault("stages", [])
        if key:
            entry = stages[-1] if stages and stages[-1]["id"] == key else None
            if entry is None:
                entry = {"id": key, "started": now}
                stages.append(entry)
            entry.update({k: _VALUE.get(k) for k in (*_COUNTERS, "detail")})
            entry["status"] = _VALUE.get("status")
            if entry["status"] != "running":
                entry.setdefault("ended", now)
        value = json.loads(json.dumps(_VALUE))
        if _THREAD is None:
            _THREAD = threading.Thread(target=_writer, daemon=True, name="bistro-progress")
            _THREAD.start()
        publish("load", value)
        observer = _LOAD_OBSERVER.get()
        if observer is not None:
            observer(value)
        _DIRTY.set()


def stage(name, **values):
    if not _LOAD_UPDATES.get():
        return
    with _LOCK:
        old = _VALUE.get("stage")
        changed = old != name
        if changed:
            for entry in _VALUE.get("stages", []):
                if entry.get("status") == "running":
                    entry.update(status="done", ended=time.time())
            defaults = dict.fromkeys((*_COUNTERS, "detail"))
        else:
            defaults = {}
        update(**(defaults | {"stage": name, "phase": STAGE_LABELS.get(name, name)} | values))
        now = time.monotonic()
        if changed or now - _VALUE.get("_activity_at", 0) >= .5 or (
                values.get("total") is not None and values.get("completed") == values["total"]):
            _VALUE["_activity_at"] = now
            info = {k: _VALUE.get(k) for k in ("model", *_COUNTERS, "detail")}
            label = str(_VALUE["phase"])
            if name == "download" and info["file"]:
                label += " " + info["file"]
            activity(name, label, done=name == "ready", **info)


def managed_load():
    return _MODEL_LOAD.get()


@contextlib.contextmanager
def model_load(repo, backend, *, observer=None):
    """Keep the foreground operation open through runtime setup and receipt publication."""
    token = _MODEL_LOAD.set(True)
    watching = _LOAD_OBSERVER.set(observer)
    try:
        start("Load model", model=repo, runtime=backend, phase="Resolve")
        yield
    except Exception as error:
        failure(error)
        raise
    finally:
        _LOAD_OBSERVER.reset(watching)
        _MODEL_LOAD.reset(token)


def relay_model_load(snapshot, relay):
    """Put the worker's observed stages into the local job's timeline."""
    remote = [row for row in snapshot.get("stages", []) if row["id"] != "ready"]
    if not remote or not managed_load():
        return
    with _LOCK:
        if not relay:
            boundary = time.time()
            relay.update(offset=boundary - snapshot["updated"],
                         prefix=[dict(row, status="done", ended=boundary) if row["status"] == "running" else row
                                 for row in _VALUE.get("stages", [])])
        offset = relay["offset"]
        stages = [dict(row, started=row["started"] + offset,
                       **({"ended": row["ended"] + offset} if row.get("ended") is not None else {}))
                  for row in remote]
        active = stages[-1]
        key = active["id"]
        update(stages=relay["prefix"] + stages, stage=key, phase=STAGE_LABELS.get(key, key),
               **{k: active.get(k) for k in (*_COUNTERS, "detail")})


def ready(detail=""):
    stage("ready", detail=detail, status="done")
    flush()


def failure(error):
    message = str(error)[:1000] or type(error).__name__
    lower = message.lower()
    watchdog = "commandbuffercallbackerrortimeout" in lower or "gpu timeout" in lower
    # Whole words only: a staging folder's hash once contained "401" and the advice said to sign in (2026-12-01).
    import re
    missing = re.search(r"pip install ([\w.\-\[\]]+)", message)
    action = ('See the Convert stage in Activity for the last completed weight group.' if watchdog else
              f'This checkpoint needs the {missing.group(1)} library in the runtime that loads it.' if missing else
              'Sign in to Hugging Face with access to this repository.' if re.search(r"\b(401|403)\b|gated repo|unauthorized|access to model", lower) else
              'Free space in Files, then retry.' if re.search(r"no space left|disk full|\bbudget\b", lower) else
              'Reconnect to the network, then retry.' if any(x in lower for x in ('connection','timeout','network')) else
              'Choose a runtime that supports this checkpoint in model settings.' if any(x in lower for x in ('architecture','model type','not supported','unsupported')) else
              'Check the checkpoint files and model settings, then retry.')
    action = getattr(error, "action", None) or action
    update(status='error',phase='Failed',error={'message':message,'action':action},detail=message)
    activity('gpu.watchdog' if watchdog else 'error', message, action=action, level="error", done=True)
    flush()


def carry(model):
    """Keep the finished stages (a remote machine's start) for the next load of `model`, which may run in another
    process, so its timeline begins with them."""
    with _LOCK:
        stages = [dict(row) for row in _VALUE.get("stages", [])]
    statefiles.write(paths.SETTINGS_DIR / "operation-carry.json", {"model": model, "stages": stages, "at": time.time()})


def _carried(model):
    path = paths.SETTINGS_DIR / "operation-carry.json"
    saved = statefiles.read(path)
    if not saved:
        return []
    path.unlink(missing_ok=True)
    fresh = time.time() - float(saved.get("at") or 0) < 900
    return saved.get("stages") or [] if fresh and saved.get("model") == model else []


def start(label, destination="", phase="Preparing", *, model="", source="", runtime="", foreground=True):
    if not model:
        from .workspace import active
        state=active();model=state.get('id','');runtime=runtime or state.get('runtime_options',{}).get('load_mode','')
    if model and not source:
        source=('Local folder' if Path(model).expanduser().exists() else 'Hugging Face · '+model)
    with _LOCK:
        _VALUE.clear()
        _BARS.clear()
    update(id=uuid.uuid4().hex, label=label, phase=phase, destination=str(destination),model=model,source=source,runtime=runtime,foreground=bool(foreground),
           started=time.time(), status="running", completed=0, total=None, unit="steps", detail="", stage="resolve",
           stages=_carried(model) if label == "Load model" else [], error=None)
    activity('load.start', label, model=model, backend=runtime)
    return _VALUE['id']


def current():
    with _LOCK:
        return json.loads(json.dumps(_VALUE)) if _VALUE else statefiles.read(file())


def flush():
    """Persist the final state before an idle execution process exits."""
    with _LOCK:
        if _VALUE:
            statefiles.write(file(),dict(_VALUE))


@contextlib.contextmanager
def operation(label, destination="", **context):
    start(label, destination,**context)
    try:
        yield
    except BaseException as e:
        failure(e)
        raise
    else:
        update(status="done", phase="Complete")


def download_tqdm():
    from tqdm.auto import tqdm
    class Progress(tqdm):
        def __init__(self, *args, **kwargs):
            kwargs["disable"] = True
            super().__init__(*args, **kwargs)
            self.unit=kwargs.get('unit','it');self.desc=kwargs.get('desc','')
            self._done = float(self.n or 0)
            self._origin = self._done
            self._started_at = time.monotonic()
            self._key=uuid.uuid4().hex
            self._lane = 'reconstruct' if 'reconstruct' in self.desc.lower() else 'transfer' if 'downloading bytes' in self.desc.lower() else 'file'
            if not _VALUE or _VALUE.get("status") != "running":
                start("Download", paths.HUB)
            self.publish()
        def publish(self):
            unit = "bytes" if self.unit in ("B", "byte", "bytes") else "files"
            with _LOCK:
                _BARS[self._key]=(self._done,float(self.total or 0),unit,self._lane,max(.001,time.monotonic()-self._started_at),self._origin)
                byte_bars=[v for v in _BARS.values() if v[2]=='bytes']
                aggregate=[v for v in byte_bars if v[3]=='reconstruct']
                bars=aggregate or [v for v in byte_bars if v[3]!='transfer'] or byte_bars
                network=[v for v in byte_bars if v[3]=='transfer'] or [v for v in byte_bars if v[3]=='file']
                network_speed=sum((v[0]-v[5])/v[4] for v in network) if network else None
                reconstruction_speed=sum((v[0]-v[5])/v[4] for v in aggregate) if aggregate else None
            if unit=='files' and bars:return
            transferred = sum(v[0] for v in bars) if bars else self._done
            expected = _VALUE.get("download_total") if unit=="bytes" else None
            stage("download", completed=transferred,
                   total=expected or (sum(v[1] for v in bars) if bars else self.total), unit=unit, file=_VALUE.get('file') if self._lane!='file' else str(self.desc or ""),
                   speed_bps=network_speed if unit=="bytes" else None, reconstruction_speed_bps=reconstruction_speed,
                   detail=str(self.desc or "")+' · transfer bytes (cached files are reused)')
        @property
        def format_dict(self):
            # Disabled tqdm omits display internals. Xet still reads its public rate/count API.
            elapsed=max(.001,time.monotonic()-getattr(self,'_started_at',time.monotonic()))
            done=getattr(self,'_done',0)
            return {'n':done,'total':getattr(self,'total',None),'elapsed':elapsed,
                    'rate':(done-getattr(self,'_origin',0))/elapsed,'unit':getattr(self,'unit','it')}
        def __iter__(self):
            if self.iterable is None:return
            for item in self.iterable:
                yield item
                self.update(1)
        def update(self, n=1):
            self._done += n
            result = super().update(n)
            self.n = self._done
            self.publish()
            return result
        def close(self):
            if hasattr(self, "_key"):
                self.publish()
            super().close()
    return Progress


def file_download_tqdm(filename, size, before, total):
    """Feed one file's byte counter into the repository's verified byte total."""
    from tqdm.auto import tqdm

    class FileProgress(tqdm):
        def __init__(self, *args, **kwargs):
            kwargs["disable"] = False
            kwargs["file"] = _DISCARD_PROGRESS
            self._bytes = kwargs.get("unit") == "B" and "transfer" not in str(kwargs.get("desc", "")).lower()
            super().__init__(*args, **kwargs)

        def display(self, *args, **kwargs):
            if self._bytes:
                done = min(size, int(self.n))
                rate = self.format_dict.get("rate")
                if not rate and done > self.initial:
                    rate = (done - self.initial) / max(.001, self._time() - self.start_t)
                stage("download", file=filename, file_completed=done, file_total=size,
                      completed=before + done, total=total, unit="bytes", detail=filename, speed_bps=rate)

    return FileProgress


class _DiscardProgress:
    def write(self, value):
        pass

    def flush(self):
        pass


_DISCARD_PROGRESS = _DiscardProgress()


def render(value=None):
    v = current() if value is None else value
    if not v:
        return '<div class="nx-operation-empty">Operations appear here when started.</div>'
    done, total = float(v.get("completed") or 0), float(v.get("total") or 0)
    percent = min(100, max(0, done / total * 100)) if total else None
    unit = v.get("unit", "steps")
    percent_label=(f'{percent:.1f}%'+(' of token budget' if unit=='tokens' else '')) if percent is not None else ''
    elapsed=max(0,(v.get('updated',time.time()) if v.get('status')!='running' else time.time())-v.get('started',time.time()))
    amount = (f"{done / 1e6:,.1f} / {total / 1e6:,.1f} MB" if total else f"{done / 1e6:,.1f} MB transferred") if unit == "bytes" else f"{done:,.0f} / {total:,.0f} {unit}" if total else f"{elapsed:.1f} s elapsed" if not done else f"{done:,.0f} {unit}"
    esc = lambda text: html.escape(str(text or ""))
    details=''.join(f'<dt>{label}</dt><dd>{esc(v.get(key))}</dd>' for label,key in [('Source','source'),('Runtime','runtime'),('Destination','destination')] if v.get(key))
    return (f'<div class="nx-operation" data-job="{esc(v.get("id"))}" data-status="{esc(v.get("status"))}" data-started="{v.get("started",0)}" data-foreground="{str(v.get("foreground",True)).lower()}">'
            f'<div class="nx-operation-heading"><b>{esc(v.get("label"))}</b><strong>{percent_label}</strong></div>'
            + (f'<div class="nx-operation-subject">{esc(v.get("model"))}</div>' if v.get('model') else '')
            + f'<dl>{details}</dl>') + (
            '<svg class="nx-helix" viewBox="0 0 600 54" role="img" aria-label="Operation progress">'
            '<defs><linearGradient id="nx-helix-g"><stop stop-color="#c1272d"/><stop offset=".5" stop-color="#c9a227"/>'
            '<stop offset="1" stop-color="#3ecfe0"/></linearGradient></defs>'
            '<g stroke="url(#nx-helix-g)" fill="none" stroke-width="2">'
            '<path class="nx-strand-a" d="M0 27Q25 0 50 27T100 27T150 27T200 27T250 27T300 27T350 27T400 27T450 27T500 27T550 27T600 27"/>'
            '<path class="nx-strand-b" d="M0 27Q25 54 50 27T100 27T150 27T200 27T250 27T300 27T350 27T400 27T450 27T500 27T550 27T600 27"/>'
            + ''.join(f'<path class="nx-helix-rung" style="animation-delay:-{i * .13}s" d="M{x} 8V46"/>' for i, x in enumerate(range(12,600,25))) + '</g></svg>'
            + f'<div class="nx-progress-track {"nx-indeterminate" if percent is None else ""}" role="progressbar" aria-label="{esc(v.get("phase"))}"'+(f' aria-valuemin="0" aria-valuemax="100" aria-valuenow="{percent:.1f}"' if percent is not None else '')+'><div class="nx-progress-fill"'+(f' style="width:{percent:.3f}%"' if percent is not None else '')+'></div></div>'
            f'<div class="nx-operation-meta"><span>{esc(v.get("phase"))}</span><span>{esc(amount)}</span></div><p>{esc(v.get("detail"))}</p></div>')


def verified_output(output):
    p=Path(output)
    weights = [w for w in p.glob("*.safetensors") if not w.name.startswith(".")] if p.is_dir() else []
    if not weights or any(w.is_symlink() for w in weights) or not (p/'config.json').is_file() or not (p/'bistro_complete.json').is_file():
        return None
    index=p/'model.safetensors.index.json'
    recorded = None
    if index.exists():
        recorded = json.loads(index.read_text()).get('weight_map', {})
        expected = set(recorded.values())
        if any(not (p/name).is_file() or (p/name).is_symlink() or not (p/name).resolve().is_relative_to(p.resolve()) for name in expected):return False
    from safetensors import SafetensorError, safe_open
    actual = {}
    try:
        for w in weights:
            with safe_open(str(w), framework="numpy") as f:
                keys = list(f.keys())
                if not keys or actual.keys() & set(keys):
                    return False
                actual.update(dict.fromkeys(keys, w.name))
    except (SafetensorError, OSError):
        return False
    return recorded is None or actual == recorded


def pending_delete(source, output):
    from .workspace import add
    p=Path(output)
    if not verified_output(p):return None
    token = uuid.uuid4().hex
    statefiles.write(paths.SETTINGS_DIR / "quantization-deletion.json", {"token": token, "source": str(source), "output": str(p), "status": "pending"})
    add(str(p), "model", metadata={"quantized_from": str(source)})
    return token


def delete_original(accept=False):
    f = paths.SETTINGS_DIR / "quantization-deletion.json"
    intent = statefiles.read(f)
    if intent.get("status") != "pending":
        return "No completed quantization awaiting a decision"
    if not accept:
        statefiles.write(f, dict(intent, status="kept"))
        return "Original checkpoint kept"
    source, output = intent["source"], Path(intent["output"]).resolve()
    if source == str(output) or not verified_output(output):
        raise ValueError("A separate completed quantized output is required")
    from . import storage
    local_source=Path(source).expanduser()
    items = [i for i in storage.scan() if i.name == source or str(i.path) == source or (local_source.exists() and Path(i.path).resolve()==local_source.resolve())]
    if len(items) != 1:
        raise ValueError("Original cache entry is ambiguous; use MANAGER's exact storage selection")
    if Path(items[0].path).resolve() == output or output.is_relative_to(Path(items[0].path).resolve()):
        raise ValueError("Quantized output depends on the original location")
    import sys
    dual=sys.modules.get('bistro_local.dual')
    if dual is not None:
        # Streamers and mmap readers must release their source before its deletion.
        dual.DUAL.unload_all()
    result = storage.delete(items)
    from .workspace import select
    select(str(output))
    statefiles.write(f, dict(intent, status="deleted"))
    return str(result)


def install_transformers():
    """Read actual tensor and shard counts from the Transformers progress hook."""
    from transformers.utils import logging
    if getattr(logging,'_bistro_progress',False):
        return
    previous = getattr(logging,'_tqdm_hook',None)
    def hook(factory, args, kwargs):
        desc = str(kwargs.get('desc','')).lower()
        writing = "writing" in desc and "shard" in desc and _VALUE.get("stage") == "convert"
        reading = "load" in desc and any(word in desc for word in ("weight", "checkpoint"))
        if not (reading or writing):
            return previous(factory, args, kwargs) if previous else factory(*args, **kwargs)
        phase = "convert" if writing else "weights"
        iterable = args[0] if args else kwargs.get('iterable')
        total = kwargs.get('total')
        if total is None and hasattr(iterable,'__len__'):
            total = len(iterable)
        bar = factory(*args,**kwargs)
        unit = 'shards' if 'shard' in desc or 'checkpoint' in desc else 'tensors'
        class Tracked:
            def __iter__(self):
                stage(phase, completed=0, total=total, unit=unit)
                for i,item in enumerate(bar,1):
                    yield item
                    stage(phase, completed=i, total=total, unit=unit)
            def __getattr__(self,key):
                return getattr(bar,key)
            def __enter__(self):
                return self
            def __exit__(self,*args):
                bar.close()
        return Tracked()
    if hasattr(logging,'set_tqdm_hook'):
        logging.set_tqdm_hook(hook)
        logging._bistro_progress = True


def close_writer():
    """Stop the optional disk mirror before an isolated host/test root is removed."""
    global _THREAD
    _CLOSED.set();_DIRTY.set()
    if _THREAD is not None:
        _THREAD.join(timeout=2)
    _THREAD = None
    _DIRTY.clear();_CLOSED.clear()
