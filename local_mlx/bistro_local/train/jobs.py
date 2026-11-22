"""Training jobs: each run is a folder (`spec.json`, `events.jsonl`, `status.json`, `stdout.log`) and a process.

Local runs share the machine's accelerator, so they run one at a time and later ones wait in a queue. Remote runs
(`runpod:` / `colab:` targets) run beside them. Job folders outlive the app; a restart lists them again and marks
runs whose process is gone. Stdlib only, so the light host can manage jobs without importing a framework.
SQLite holds the durable run/event index; the files are the child's live protocol.
STOP reads that protocol directly and never waits for SQLite or artifact hashing.
"""
from __future__ import annotations

import json
import os
import shutil
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path
from contextlib import contextmanager

from .. import paths

ROOT = paths.SETTINGS_DIR / "jobs"
SRC = Path(__file__).resolve().parents[2]   # local_mlx/, which holds bistro_local
_LOCK = threading.Lock()
_PROCS: dict[str, subprocess.Popen] = {}
_WATCH = {"thread": None}
LIVE = ("queued", "start", "running", "load", "data", "train", "stopping", "provisioning", "uploading")


@contextmanager
def _job_lock():
    """The idle host and a compatibility caller may both watch the same queue."""
    with _LOCK:
        ROOT.mkdir(parents=True,exist_ok=True)
        with (ROOT/'.host.lock').open('a+b') as lock:
            try:import fcntl
            except ImportError:fcntl=None
            if fcntl:fcntl.flock(lock,fcntl.LOCK_EX)
            try:yield
            finally:
                if fcntl:fcntl.flock(lock,fcntl.LOCK_UN)


def _read(p: Path, default=None):
    try:
        return json.loads(p.read_text())
    except (OSError, ValueError):
        return default


def _status(d: Path) -> dict:
    st = _read(d / "status.json", {}) or {}
    spec = _read(d / "spec.json", {}) or {}
    st.update(id=d.name, method=spec.get("method"), model=spec.get('model_id') or spec.get("model"), data=spec.get("data"),
              name=spec.get("name"), target=spec.get("target"), framework=spec.get("framework"),
              device=spec.get("device"), target_label=spec.get("target_label"), created=st.get("created") or d.stat().st_mtime,
              parent=spec.get("parent"), fork_step=spec.get("fork_step"), max_steps=spec.get("max_steps"),
              kind=spec.get("kind") or "train")
    return st


def _safe(name: str) -> str:   # the folder name Bistro's trainer gives a run
    return "".join(c if c.isalnum() or c in "-_" else "_" for c in name)


def free_name(name: str, stem_sep: str = "-") -> str:
    """`name`, or `name-2`, `name-3` … : a run never lands in the folder of an earlier one."""
    names = {j.get("name") for j in listing(400)}

    def taken(n):
        return n in names or (paths.ADAPTERS / n).exists() or (paths.ADAPTERS / _safe(n)).exists()
    if not taken(name):
        return name
    for i in range(2, 500):
        if not taken(f"{name}{stem_sep}{i}"):
            return f"{name}{stem_sep}{i}"
    return f"{name}{stem_sep}{time.strftime('%H%M%S')}"


def checkpoints(job_id: str) -> list[dict]:
    """A run's saved checkpoints from its events: step, path, whether the optimizer state was saved, and whether the
    files are on this machine."""
    out: dict[int, dict] = {}
    from ..store import default_store
    s = default_store()
    try:d = _dir(job_id)
    except ValueError:d = None
    if d:s.index_run(d)
    row = s.row('run',job_id)
    if not row:raise ValueError(f'No job {job_id}')
    rid = row['id']
    for row in s.list('run_event', parent=rid):
        e = row['data']['event']
        if e.get('kind') != 'checkpoint':
            continue
        out[int(e.get("step") or 0)] = {"step": int(e.get("step") or 0), "path": str(e.get("path") or ""),
                                      "optimizer": bool(e.get("optimizer")),
                                      "here": os.path.exists(str(e.get("path") or ""))}
    return [out[k] for k in sorted(out)]


def _write_status(d: Path, **kw) -> None:
    st = _read(d / "status.json", {}) or {}
    st.update(kw, updated=time.time())
    from ..statefiles import write
    write(d / "status.json", st)


def _birth(pid) -> str:
    try:
        return subprocess.run(['ps', '-p', str(int(pid)), '-o', 'lstart='], capture_output=True, text=True, timeout=1).stdout.strip()
    except (OSError, ValueError, TypeError, subprocess.TimeoutExpired):
        return ''


def _alive(pid, birth=None) -> bool:
    try:
        os.kill(int(pid), 0)
        return birth is None or _birth(pid) == birth
    except (OSError, TypeError, ValueError):
        return False


def _release_lease(st):
    from .process import LEASE as lock
    try:
        if st.get('gpu_lease_inode') and lock.stat().st_ino == st['gpu_lease_inode']:
            lock.rmdir()
    except FileNotFoundError:
        pass


def _launch(d: Path) -> None:
    spec = _read(d / 'spec.json', {}) or {}
    if not _remote(spec):
        from .subject import release
        from .. import ui_host
        if ui_host.CLIENT.busy:return  # keep this run queued until the current inference call closes
        from ..statefiles import write
        write(paths.SETTINGS_DIR / 'training-reservation.json', {'job': str(d)})
        try:
            saved = release()
            if saved:
                from ..statefiles import write
                write(d / 'restore-subject.json', saved)
        except Exception as exc:
            _write_status(d, state='error', error=str(exc))
            _finish(d)
            return
    env = dict(os.environ, PYTHONUNBUFFERED="1", TOKENIZERS_PARALLELISM="false", BISTRO_JOB=d.name,
               PYTHONPATH=os.pathsep.join([str(SRC), str(SRC.parent), os.environ.get("PYTHONPATH", "")]))
    log = (d / "stdout.log").open("ab")
    pkg = "bistro_local.evals" if (_read(d / "spec.json", {}) or {}).get("kind") == "eval" else "bistro_local.train"
    p = subprocess.Popen([sys.executable, "-B", "-m", pkg, "run", str(d)], cwd=str(SRC), env=env,
                         stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True)
    _PROCS[d.name] = p
    log.close()
    _write_status(d, state="start", pid=p.pid, pgid=p.pid, birth=_birth(p.pid), started=time.time())


def _remote(spec: dict) -> bool:
    return str(spec.get("target") or "").startswith(("runpod:", "colab:"))


def _tick() -> None:
    with _job_lock():
        running = None
        for d in sorted(ROOT.glob("*"), key=lambda x: x.name):
            if not d.is_dir():
                continue
            st = _read(d / "status.json", {}) or {}
            spec = _read(d / "spec.json", {}) or {}
            if _remote(spec):
                continue
            p = _PROCS.get(d.name)
            if p is not None and p.poll() is not None:   # the process ended; trust its own last word if it left one
                _release_lease(st)
                _PROCS.pop(d.name, None)
                if st.get("state") in LIVE:
                    _write_status(d, state="stopped" if st.get('state') == 'stopping' else "error" if p.returncode else "done",
                                  error=st.get("error") or (f"exited with code {p.returncode}" if p.returncode else None))
                _finish(d)
                continue
            if st.get("state") in LIVE and st.get("state") != "queued":
                if p is None and not _alive(st.get("pid"), st.get('birth')):
                    _release_lease(st)
                    _write_status(d, state="error", error="The run's process is gone (app restarted or it crashed).")
                    _finish(d)
                else:
                    running = d
            elif st.get('state') not in LIVE:
                if p is not None or _alive(st.get('pid'),st.get('birth')):running=d
                else:_finish(d)
        if running is None:
            nxt = next((d for d in sorted(ROOT.glob("*"), key=lambda x: x.name)
                        if d.is_dir() and (_read(d / "status.json", {}) or {}).get("state") == "queued"
                        and not _remote(_read(d / "spec.json", {}) or {})), None)
            if nxt:
                _launch(nxt)


_PUB = {"last": None}
_RELAY = {}


def _finish(d):
    st = _read(d/'status.json',{}) or {}
    if st.get('host_finished'):return
    _relay_topics(d)
    from ..library import finish_training_inputs
    finish_training_inputs(d)
    from .. import progress
    current = progress.current()
    if current.get('pid') == st.get('pid') and current.get('status')=='running':
        progress.failure(RuntimeError(st.get('error') or 'Training stopped before input preparation completed.'))
    merged = _read(d / 'merge-result.json', {}) or {}
    if st.get('artifact') and st.get('state') in ('done','stopped') and merged.get('state') != 'ready':
        from ..workspace import register_artifact
        spec = _read(d/'spec.json',{}) or {}
        entry = register_artifact(st['artifact'],spec.get('model_id') or spec.get('model',''),spec.get('framework','torch'))
        if not entry:
            _write_status(d,registration_error='The final artifact has no valid finite safetensors weights.')
        else:
            _write_status(d,registered_artifact=entry['id'])
    if merged.get('state') == 'ready' and st.get('state') == 'done':
        from ..workspace import add, finite_weights
        spec = _read(d / 'spec.json', {}) or {}
        if finite_weights(merged['path']):
            entry = add(merged['path'], 'model', name=merged['name'], metadata={
                'runtime': spec.get('framework'), 'trained': True, 'precision': merged['precision'],
                'base': spec.get('model_id') or spec.get('model'), 'job': d.name})
            _write_status(d, registered_merged=entry['id'])
    saved = _read(d / 'restore-subject.json', {})
    if saved:
        from .. import workspace
        # Adapter registration may change the selection. Restore only when the user has not selected something else.
        if workspace.active().get('id') == st.get('artifact'):
            from ..statefiles import write
            write(paths.SETTINGS_DIR / 'workspace.json', saved['selection'])
        nxt = next((p for p in sorted(ROOT.glob('*')) if p.is_dir() and p != d
                    and (_read(p / 'status.json', {}) or {}).get('state') == 'queued'
                    and not _remote(_read(p / 'spec.json', {}) or {})), None)
        if nxt and workspace.active().get('id') == saved['selection'].get('id'):
            from ..statefiles import write
            if not (nxt / 'restore-subject.json').exists(): write(nxt / 'restore-subject.json', saved)
            _write_status(d, restore_deferred_to=nxt.name)
        else:
            try:
                from .subject import restore
                restored = restore(saved)
                _write_status(d, subject_restored=bool(restored), restore_skipped=not bool(restored))
            except Exception as exc:
                _write_status(d, restore_error=str(exc))
    _write_status(d,host_finished=True)


def _relay_topics(d):
    from ..progress import receive
    p = d/'events.jsonl'
    if not p.exists():return
    offset = _RELAY.get(d.name,0)
    if p.stat().st_size == offset:return
    with p.open('rb') as stream:
        stream.seek(offset)
        while True:
            line = stream.readline()
            if not line or not line.endswith(b'\n'):break
            offset = stream.tell()
            try:event=json.loads(line)
            except ValueError:continue
            if event.get('kind')=='topic' and event.get('topic')=='load':receive('load',event['value'])
    _RELAY[d.name]=offset


def _publish() -> None:
    """Topic `jobs` (id, kind, state, name, size of events.jsonl per job), published when it changes: the page follows a
    run's progress from it instead of polling."""
    from ..lean import state
    rows = []
    for d in sorted((x for x in ROOT.iterdir() if x.is_dir()), key=lambda x: x.name, reverse=True)[:40] if ROOT.exists() else []:
        _relay_topics(d)
        st, spec = _read(d / "status.json", {}) or {}, _read(d / "spec.json", {}) or {}
        from ..store import default_store
        default_store().index_run(d)
        try:
            size = (d / "events.jsonl").stat().st_size
        except OSError:
            size = 0
        rows.append({"id": d.name, "kind": spec.get("kind") or "train", "state": st.get("state"), "name": spec.get("name"), "ev": size,
                     "finished": bool(st.get('host_finished')), "merged": st.get('registered_merged')})
    # Run state reaches the idle host without importing its trainer or talking to
    # the process that STOP may need to kill.
    live = next((d for d in ROOT.iterdir() if d.is_dir()
                 and (_read(d / 'spec.json', {}) or {}).get('kind','train') == 'train'
                 and (_read(d / 'status.json', {}) or {}).get('state') in LIVE
                 and (_read(d / 'status.json', {}) or {}).get('state') != 'queued'), None) if ROOT.exists() else None
    training = None
    if live:
        st = _status(live)
        training = {k: st.get(k) for k in ('id', 'model', 'framework', 'device', 'phase', 'state', 'pid')}
    if 'training' not in _PUB or training != _PUB.get('training'):
        _PUB['training'] = training
        state.publish('training', training)
        from ..workspace import runtime_state
        state.publish('runtime', runtime_state())
    if rows != _PUB["last"]:
        _PUB["last"] = rows
        state.publish("jobs", rows)


def _watch() -> None:
    while True:
        try:
            _tick()
            _publish()
        except Exception as e:   # never let the watcher die
            print(f"[BISTRO jobs] {type(e).__name__}: {e}", flush=True)
        time.sleep(1.5)


def ensure_watcher() -> None:
    if _WATCH["thread"] is None:
        from .subject import install
        install()
        ROOT.mkdir(parents=True, exist_ok=True)
        _WATCH["thread"] = threading.Thread(target=_watch, daemon=True, name="train-jobs")
        _WATCH["thread"].start()


def start(spec: dict) -> dict:
    """Queue a checked spec. Returns the job's status."""
    spec = dict(spec)
    if spec.get('kind','train') == 'train' and not _remote(spec):
        from ..workspace import training_source, active
        selected = active()
        original = spec['model']
        spec['model'] = training_source(original)
        spec['model_id'] = (selected['id'] if spec['model']==selected.get('id') and not selected.get('adapter')
                            else spec.get('model_id') or original)
    ensure_watcher()
    import re
    stamp = time.strftime("%Y%m%d-%H%M%S")
    with _job_lock():
        if spec.get("name") and not spec.get("output_dir") and not _remote(spec) and spec.get("kind") != "eval":
            spec["name"] = free_name(str(spec["name"]))
        slug = re.sub(r"[^\w.-]+", "-", spec.get("name") or spec.get("method") or "run")[:60]
        d = ROOT / f"{stamp}-{slug}"
        if d.exists():d=ROOT/f'{stamp}-{slug}-{time.time_ns()}'
        d.mkdir(parents=True, exist_ok=False)
        (d / "spec.json").write_text(json.dumps(spec, indent=1, default=str))
        _write_status(d, state="queued", created=time.time())
        from ..store import default_store
        default_store().index_run(d)
    if _remote(spec):
        from . import remote
        threading.Thread(target=remote.run_job, args=(d,), daemon=True, name=f"remote-{d.name}").start()
    else:
        _tick()
    return _status(d)


def listing(limit: int = 40) -> list[dict]:
    ensure_watcher()
    from ..store import default_store
    s = default_store()
    if ROOT.exists():
        for d in ROOT.iterdir():
            if d.is_dir() and not d.name.startswith('.'):
                s.index_run(d)
    rows = [_stored_status(row) for row in s.list('run')]
    return sorted(rows,key=lambda x:(x.get('created') or 0,x['id']),reverse=True)[:limit]


def _stored_status(row):
    data = row['data']
    st, spec = dict(data['status']), data['spec']
    st.update(id=row['legacy_key'], method=spec.get('method'),model=spec.get('model_id') or spec.get('model'),data=spec.get('data'),
              name=spec.get('name'),target=spec.get('target'),framework=spec.get('framework'),device=spec.get('device'),
              target_label=spec.get('target_label'),created=st.get('created') or data.get('created') or row['updated_at']/1e6,
              parent=spec.get('parent'),fork_step=spec.get('fork_step'),max_steps=spec.get('max_steps'),kind=spec.get('kind') or 'train')
    if not (ROOT/row['legacy_key']).is_dir() and st.get('state') in LIVE:
        st.update(state='unavailable',error='The run files are not on this device. Reconnect their folder to control the run.')
    return st


def _dir(job_id: str) -> Path:
    d = (ROOT / job_id).resolve()
    if ROOT.resolve() not in d.parents or not d.is_dir():
        raise ValueError(f"No job {job_id}")
    return d


def get(job_id: str, since: int = 0, limit: int = 4000) -> dict:
    """Status plus the events after byte offset `since` (pass back `offset` to continue)."""
    from ..store import default_store
    s = default_store()
    try:d = _dir(job_id)
    except ValueError:d = None
    if d:s.index_run(d)
    row = s.row('run',job_id)
    if not row:raise ValueError(f'No job {job_id}')
    out = {'status':_stored_status(row),**s.run_events(job_id,since,limit)}
    if d:
        out['finish'] = _read(d / 'merge-result.json', {}) or {}
        if out['finish']: out['finish']['registered'] = out['status'].get('registered_merged')
    if since == 0:
        out['spec'] = row['data']['spec']
    return out


def stop(job_id: str) -> dict:
    d = _dir(job_id)
    st = _status(d)
    if st.get("state") == "queued":
        _write_status(d, state="cancelled")
    elif st.get("remote"):
        from . import remote
        remote.stop_job(d)
    elif st.get("pid") and _alive(st["pid"], st.get('birth')):
        pid = int(st['pid'])
        if d.name not in _PROCS and not st.get('birth'):
            raise ValueError('This old job has no saved process identity; its PID must be inspected before stopping it.')
        # Each run was launched with start_new_session. Refuse to signal a group
        # we cannot identify as this exact run's group.
        if os.getpgid(pid) != pid:
            raise ValueError('The run no longer owns its process group; refresh its status before stopping it.')
        _write_status(d, state="stopping", stop_requested=time.time())
        try:
            os.killpg(pid, signal.SIGTERM)
        except OSError:
            pass
        def reap_group():
            time.sleep(3.5)
            if st.get('birth') and _birth(pid) not in ('', st['birth']):
                return  # PID reused after the original group already disappeared
            try:
                os.killpg(pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            p = _PROCS.get(d.name)
            if p is not None:
                try:
                    p.wait(timeout=.5)
                except subprocess.TimeoutExpired:
                    pass
            _write_status(d, state='stopped')
            _release_lease(_read(d / 'status.json', {}) or {})
            with _job_lock():_finish(d)
        threading.Thread(target=reap_group, daemon=True, name='stop-' + d.name).start()
    return _status(d)


def forget(job_id: str) -> dict:
    """Remove the job record (spec, events, logs). Adapters live elsewhere and stay."""
    from ..store import default_store
    try:d = _dir(job_id)
    except ValueError:d = None
    row = default_store().row('run',job_id)
    if not d and not row:raise ValueError(f'No job {job_id}')
    if (_status(d) if d else _stored_status(row)).get("state") in LIVE:
        raise ValueError("Stop the run first.")
    if d:shutil.rmtree(d)
    default_store().delete('run',job_id)
    return {"ok": True}


def stop_training():
    """Legacy STOP is a host action, never a request to the busy execution worker."""
    local = [j for j in listing(400) if j.get('kind')=='train' and j.get('state') in LIVE and not _remote(j)]
    current = next((j for j in local if j.get('state')!='queued'),local[0] if local else None)
    return stop(current['id']) if current else None


def follow(job_id):
    """Incremental job events for compatibility surfaces; closing a stream never kills a run."""
    offset = 0
    while True:
        result = get(job_id,offset)
        offset = result['offset']
        yield result
        if result['status'].get('state') not in LIVE:
            # Registration waits for readers to close, also when done precedes process exit.
            while not (_read(_dir(job_id)/'status.json',{}) or {}).get('host_finished'):
                _tick();time.sleep(.05)
            return
        time.sleep(.15)


def checked_start(spec):
    from .spec import check
    s,errors,_ = check(spec)
    if errors:raise ValueError('\n'.join(errors))
    return start(s)


def classic_torch(values):
    """Preserve the classic trainer's exact kwargs while using the common child runner."""
    from . import methods as M
    from ..workspace import active
    v = dict(values)
    method = next((m['id'] for m in M.METHODS if m['backends'].get('torch',{}).get('trainer_type')==v.get('trainer_type')),None)
    if method is None:raise ValueError('Choose a supported training method.')
    adapter = next((k for k,label in M.ADAPTER_TORCH.items() if label==v.get('peft_method')),None)
    if adapter is None:raise ValueError('Choose a supported adaptation type.')
    model = active().get('repo') or v.get('custom_repo') or v.get('model_choice')
    catalog = _read(paths.SETTINGS_DIR/'model-catalog.json',{}) or {}
    model = dict(catalog.get('models',[])).get(model,model)
    data = v.get('hub_dataset_id') or ''
    if v.get('upload_file') and 'hub' not in str(v.get('source_type','')).lower():
        upload=v['upload_file'];data=upload.get('path') or upload.get('name') if isinstance(upload,dict) else getattr(upload,'name',upload)
    if v.get('pasted_text') and 'paste' in str(v.get('source_type','')).lower():
        from .data import from_text,save_rows
        data=str(save_rows(from_text(v['pasted_text'])['rows'],'classic-'+str(time.time_ns()),paths.WORK/'training-inputs'))
        v.update(source_type='File Upload',upload_file=data,pasted_text='')
    s = {'method':method,'adapter':adapter,'model':model,'data':str(data),
         'target':'torch:'+paths.settings().get('train_device','cpu'),'name':v.get('run_name') or ''}
    # These govern scheduling, preflight and recovery as well as the trainer itself.
    mapping = {'num_epochs':'epochs','train_on_responses_only':'responses_only','optimizer_name':'optimizer',
               'scheduler_name':'scheduler','warmup_ratio':'warmup','grad_checkpointing':'grad_checkpoint',
               'logging_steps':'log_every','save_optimizer_state':'keep_optimizer','resume_from_checkpoint':'resume',
               'clone_template_repo':'template_repo',
               'hub_subset':'data_subset','hub_split':'data_split','eval_steps':'eval_every','eval_batch_size':'eval_batch',
               'ref_free_dpo':'ref_free','dpo_beta':'beta','dpo_loss_type':'dpo_loss','shuffle_samples':'shuffle'}
    for key in M.FIELD:
        src = next((a for a,b in mapping.items() if b==key),key)
        if src in v:s[key]=v[src]
    s['eval'] = next((k for k,label in __import__('bistro_local.train.spec',fromlist=['TORCH_EVAL']).TORCH_EVAL.items() if label==v.get('eval_mode')),'none')
    v.pop('hf_write_token',None)
    s['legacy_kwargs']=v
    st=checked_start(s)
    log=[];view='';archive=None
    for result in follow(st['id']):
        for e in result['events']:
            if e['kind']=='legacy_view':view=e.get('svg','');archive=e.get('archive')
            if e['kind'] in ('log','phase','error','done','stopped'):log.append(e.get('text',''))
        from ..workspace import runtime_state
        from ..macmon import telemetry_html
        live=runtime_state()
        yield view,'\n'.join(log[-500:]),archive,telemetry_html(live.get('repo',''),live.get('stats',''))


def classic_mlx(model,ftype,ds_id,split,n,layers,rank,scale,lr,iters,batch,seq,opt,mask,ckpt):
    from ..workspace import active
    s={'method':'sft','model':active().get('repo') or model,'data':ds_id,'data_split':split or 'train',
       'max_samples':int(n),'adapter':ftype,'target':'mlx:gpu','lora_r':int(rank),'lora_alpha':float(scale)*int(rank),
       'learning_rate':float(lr),'max_steps':int(iters),'batch_size':int(batch),'grad_accum':1,'max_length':int(seq),
       'optimizer':opt,'responses_only':bool(mask),'grad_checkpoint':bool(ckpt),'mlx_num_layers':int(layers)}
    st=checked_start(s);log=[]
    for result in follow(st['id']):
        for e in result['events']:
            if e['kind'] in ('log','phase','error','done','stopped'):log.append(e.get('text',''))
        yield result['status'].get('artifact') or '', '\n'.join(log[-500:])
