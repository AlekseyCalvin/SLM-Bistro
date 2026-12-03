"""ATHANOR jobs: each runs in its own child process (the host never imports torch) and writes one event per line to
`events.jsonl` in its folder. Kinds: edit (a weight-space program), merge (MergeKit), agent (an LLM writes programs).

Events: {"t", "kind": log | stage | compare | round | artifact | done | error, …}
"""
from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
import traceback
from pathlib import Path

from .. import paths
from . import wsl

ROOT = paths.WORK / "athanor"
_PROCS: dict = {}
_TERMINAL = {'done', 'error', 'stopped'}
_KILL = getattr(signal, 'SIGKILL', 9)


def _dir(job: str) -> Path:
    if not isinstance(job, str) or not job or Path(job).name != job or job.startswith('.'):
        raise ValueError('unknown job')
    p = ROOT / job
    if p.resolve().parent != ROOT.resolve(): raise ValueError('unknown job')
    if not (p / 'spec.json').is_file(): raise ValueError('unknown job')
    return p


def validate(spec):
    if not isinstance(spec, dict): raise ValueError('A job spec must be an object')
    kind = spec.get('kind')
    if kind not in ('edit', 'merge', 'adapter_merge', 'agent', 'prune'): raise ValueError('kind is edit, merge, adapter_merge, agent or prune')
    if kind == 'prune':
        from ..prune.registry import validate as validate_prune
        return validate_prune(spec)
    if not isinstance(spec.get('name'), str) or not spec['name'].strip(): raise ValueError('Name the output')
    if kind in ('edit', 'agent', 'adapter_merge') and not isinstance(spec.get('base'), str): raise ValueError('Choose a base model')
    if kind in ('edit', 'agent', 'adapter_merge') and not spec['base'].strip(): raise ValueError('Choose a base model')
    if kind == 'adapter_merge':
        from . import adapter_merge
        adapter_merge.normalize_adapters(spec.get('adapters'))
        dtype = str(spec.get('dtype') or 'bfloat16').strip().lower()
        if dtype not in ('bfloat16', 'float16', 'float32'):
            raise ValueError('Precision must be bfloat16, float16 or float32')
        if spec.get('push'):
            repo = str(spec.get('hub_repo') or '').strip()
            if not repo or '/' not in repo:
                raise ValueError('Hub repository must be in the form owner/name when Upload to Hub is enabled')
        return spec
    for key in ('goal_prompts', 'keep_prompts', 'donors'):
        if key in spec and (not isinstance(spec[key], list) or any(not isinstance(x, str) or not x.strip() for x in spec[key])):
            raise ValueError(f'{key} must be a list of nonempty strings')
    for key, default, hi in [('max_new_tokens', 80, 4096), ('rounds', 6, 30)]:
        n = spec.get(key, default)
        if type(n) is not int or not 1 <= n <= hi: raise ValueError(f'{key} must be an integer between 1 and {hi}')
    defs = spec.get('concepts') or {}
    if not isinstance(defs, dict): raise ValueError('concepts must be an object')
    for name, c in defs.items():
        if not isinstance(c, dict) or type(c.get('layer')) is not int or c['layer'] < 0:
            raise ValueError(f'Concept {name} needs a nonnegative block index')
        for key in ('positive', 'negative'):
            values = c.get(key, [])
            if not isinstance(values, list) or any(not isinstance(x, str) or not x.strip() for x in values):
                raise ValueError(f'Concept {name} {key} must be prompt strings')
        if not c.get('positive'): raise ValueError(f'Concept {name} needs positive prompts')
    if kind == 'edit':
        if not isinstance(spec.get('program'), str): raise ValueError('Write a program')
        rules = wsl.parse(spec['program'])
        missing = set(wsl.concepts_used(rules)) - set(defs)
        if missing: raise ValueError('Undefined concepts: ' + ', '.join(sorted(missing)))
    if kind == 'merge':
        merge = spec.get('merge')
        if not isinstance(merge, dict): raise ValueError('Choose a merge configuration')
        if merge.get('device', 'auto') not in ('auto', 'cpu', 'mps', 'cuda'):
            raise ValueError('Device is auto, cpu, mps or cuda')
        if merge.get('seed') is not None and type(merge['seed']) is not int:
            raise ValueError('Seed must be a whole number')
        if 'allow_crimes' in merge and type(merge['allow_crimes']) is not bool:
            raise ValueError('Architecture mismatch must be true or false')
    if kind == 'agent':
        if not spec.get('goal_prompts') or not spec.get('goal') or not spec.get('llm'):
            raise ValueError('The agent needs a goal, comparison prompts and an LLM')
    return spec


def _identity(pid):
    import psutil
    try: return psutil.Process(pid).create_time()
    except psutil.Error: return None


def _tree(pid):
    import psutil
    try:
        root = psutil.Process(pid)
        return [{'pid':p.pid, 'birth':p.create_time()} for p in [root, *root.children(recursive=True)]]
    except psutil.Error: return []


def _living(records):
    import psutil
    out = []
    for rec in records:
        try:
            p = psutil.Process(rec['pid'])
            if p.create_time() == rec['birth'] and p.status() != psutil.STATUS_ZOMBIE: out.append(p)
        except psutil.Error: pass
    return out


def _signal_tree(pid, sig, records):
    alive = _living(records)
    if os.name != 'nt':
        members = []
        for p in alive:
            try:
                if os.getpgid(p.pid) == pid: members.append(p)
            except ProcessLookupError: pass
        if members:
            try: os.killpg(pid, sig)
            except ProcessLookupError: pass
        alive = [p for p in alive if p not in members]
    for p in reversed(alive):
        try:
            if _identity(p.pid) == next(r['birth'] for r in records if r['pid'] == p.pid):
                p.kill() if sig == _KILL else p.terminate()
        except (OSError, __import__('psutil').Error): pass


def _alive(job, d):
    from . import remote as R
    if R.is_alive(job):
        return True
    p = _PROCS.get(job)
    if p is not None: return p.poll() is None
    try:
        pid = int((d / 'pid').read_text())
        birth = float((d / 'birth').read_text())
        return _identity(pid) == birth
    except (OSError, ValueError): return False


def _rows(d, since=0):
    if type(since) is not int or since < 0: raise ValueError('since must be a nonnegative byte offset')
    f = d / 'events.jsonl'
    if not f.is_file(): return [], 0
    rows = []
    with f.open('rb') as s:
        if since > f.stat().st_size: raise ValueError('since is beyond the event stream')
        s.seek(since)
        while True:
            at = s.tell()
            line = s.readline()
            if not line.endswith(b'\n'):
                return rows, at
            rows.append(json.loads(line))


def _state(job, d, rows):
    terminal = next((r for r in reversed(rows) if r.get('kind') in _TERMINAL), None)
    if terminal: return terminal['kind']
    return 'running' if _alive(job, d) else 'stopped'


def _finalize(job, d, code=None):
    """Recover a dead child once, including after a host restart."""
    from filelock import FileLock
    with FileLock(str(d / 'finalize.lock')):
        if (d/'finalized').exists(): return
        treefile = d/'stopping-tree.json'
        if treefile.exists():
            records = json.loads(treefile.read_text())
            _signal_tree(int((d/'pid').read_text()), _KILL, records)
            deadline = time.monotonic()+1
            while _living(records) and time.monotonic()<deadline: time.sleep(.02)
        rows, offset = _rows(d)
        f = d/'events.jsonl'
        if f.exists() and f.stat().st_size != offset:
            with f.open('r+b') as stream: stream.truncate(offset)
        if not any(r.get('kind') in _TERMINAL for r in rows):
            emit = Emit(d)
            emit('stopped' if (d/'stop').exists() else 'error', text=f'Worker exited ({code if code is not None else "disconnected"})')
            emit.close()
        lease = d/'gpu-lease'
        try:
            from ..train.process import LEASE as lock
            if lock.stat().st_ino == int(lease.read_text()): lock.rmdir()
        except (OSError, ValueError): pass
        spec = json.loads((d/'spec.json').read_text())
        _cleanup(spec, d)
        reservation = _out(spec['name']).with_name(_out(spec['name']).name+'.reservation')
        try:
            if reservation.read_text() == job: reservation.unlink()
        except FileNotFoundError: pass
        (d/'finalized').touch()


def _watch(job, d, p):
    p.wait()
    _finalize(job, d, p.returncode)


def start(spec: dict) -> dict:
    import uuid
    import threading
    from . import remote as R
    validate(spec)
    remote_job = spec.get('kind') == 'adapter_merge' and R.is_remote(spec)
    from .. import workspace
    if not remote_job and workspace.runtime_state().get('status') == 'loaded':
        raise ValueError('Unload the Menu model before starting ATHANOR so comparison can load one model at a time')
    no_local_out = (
        (spec.get('kind') == 'prune' and spec.get('mode') in ('compare', 'score'))
        or (remote_job and not bool(spec.get('keep_local', not bool(spec.get('push')))))
    )
    out = _out(spec['name']) if not no_local_out else None
    if out is not None and out.exists(): raise FileExistsError(f'{out} already exists; choose a new output name')
    if out is not None and out.with_name(out.name+'.partial').exists(): raise FileExistsError('An incomplete output already exists; choose a new name')
    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
    job = time.strftime('%Y%m%d-%H%M%S') + '-' + spec['kind'] + '-' + uuid.uuid4().hex[:8]
    reservation = None
    if out is not None:
        reservation = out.with_name(out.name + '.reservation')
        with reservation.open('x') as s: s.write(job)
    d = ROOT / job
    try:
        d.mkdir(parents=True)
        (d/'spec.json').write_text(json.dumps(spec, indent=1, allow_nan=False))
        if remote_job:
            R.start_remote(d, spec)
            return {'job': job, 'remote': True}
        env = {**os.environ, 'PYTHONDONTWRITEBYTECODE':'1'}
        env['PYTHONPATH'] = os.pathsep.join([str(Path(__file__).resolve().parents[2]), env.get('PYTHONPATH', '')])
        with (d/'child.log').open('w') as log:
            p = subprocess.Popen([sys.executable, '-B', '-m', 'bistro_local.merge.jobs', str(d)], cwd=str(d), env=env,
                                 stdout=log, stderr=subprocess.STDOUT,
                                 **({'creationflags':subprocess.CREATE_NEW_PROCESS_GROUP} if os.name == 'nt' else {'start_new_session':True}))
        (d/'pid').write_text(str(p.pid))
        (d/'birth').write_text(str(_identity(p.pid)))
        _PROCS[job] = p
        threading.Thread(target=_watch, args=(job,d,p), daemon=True).start()
    except BaseException:
        if reservation is not None: reservation.unlink(missing_ok=True)
        raise
    return {'job':job}


def events(job: str, since: int = 0) -> dict:
    d = _dir(job)
    rows, offset = _rows(d, since)
    if not _alive(job,d) and (d/'birth').exists(): _finalize(job,d)
    rows, offset = _rows(d, since)
    all_rows, _ = _rows(d)
    state = _state(job, d, all_rows)
    return {'job':job, 'spec':json.loads((d/'spec.json').read_text()), 'events':rows, 'offset':offset,
            'running':_alive(job,d), 'state':state}


def listing() -> list[dict]:
    out=[]
    if not ROOT.is_dir(): return out
    for d in sorted(ROOT.iterdir(), reverse=True):
        if d.name.startswith('.') or not d.is_dir() or not (d/'spec.json').is_file(): continue
        try:
            spec=json.loads((d/'spec.json').read_text()); rows,_=_rows(d)
        except (OSError,ValueError): continue
        last=next((r for r in reversed(rows) if r.get('kind') in _TERMINAL), {})
        artifact=next((r for r in reversed(rows) if r.get('kind')=='artifact'), {})
        out.append({'job':d.name,'kind':spec.get('kind'),'name':spec.get('name'),'state':_state(d.name,d,rows),
                    'path':artifact.get('path',''),'error':last.get('text','') if last.get('kind')=='error' else ''})
        if len(out)>=60: break
    return out


def stop(job: str) -> dict:
    from . import remote as R
    d=_dir(job)
    if R.is_alive(job):
        R.stop_remote(job)
        return {'stopped': job, 'running': R.is_alive(job)}
    records = []
    if _alive(job,d):
        (d/'stop').touch()
        pid=int((d/'pid').read_text())
        records = _tree(pid)
        (d/'stopping-tree.json').write_text(json.dumps(records))
        _signal_tree(pid, signal.SIGTERM, records)
        deadline=time.monotonic()+2.5
        while (_alive(job,d) or _living(records)) and time.monotonic()<deadline: time.sleep(.05)
        if _alive(job,d) or _living(records): _signal_tree(pid, _KILL, records)
        deadline=time.monotonic()+1
        while (_alive(job,d) or _living(records)) and time.monotonic()<deadline: time.sleep(.05)
    if not _alive(job,d) and (d/'birth').exists(): _finalize(job,d)
    return {'stopped':job,'running':_alive(job,d) or bool(_living(records))}


def _cleanup(spec, d):
    import shutil
    for p in [_out(spec['name']).with_name(_out(spec['name']).name+'.partial'), ROOT/'.scratch'/d.name,
              (ROOT/'.scratch'/d.name).with_name(d.name+'.partial')]:
        if p.is_dir(): shutil.rmtree(p, ignore_errors=True)



# ── child ──────────────────────────────────────────────────────────────────────────────────────────────────────
class Emit:
    def __init__(self, d: Path):
        self.f = (d / "events.jsonl").open("a", buffering=1)

    def __call__(self, kind: str, **kw):
        if kind == 'artifact':
            from .. import workspace
            extra = kw.pop('metadata', None) or {}
            entry = workspace.add(kw['path'], 'model', name=Path(kw['path']).name,
                                  metadata={'athanor': {'job': Path(self.f.name).parent.name}, **extra})
            kw['registered'] = entry['id']
        self.f.write(json.dumps({"t": time.time(), "kind": kind, **kw}, default=str) + "\n")

    def close(self):
        self.f.close()

    def log(self, text: str):
        print(text, flush=True)
        self("log", text=str(text))


def _out(name: str) -> Path:
    from .. import library
    safe = "".join(ch if ch.isalnum() or ch in "-_." else "-" for ch in name).strip("-.") or "edit"
    return library.target(f"athanor/{safe}")


def _concepts(model, tok, defs: dict, emit) -> dict:
    from . import probe
    out = {}
    for name, d in (defs or {}).items():
        emit("stage", text=f"measuring concept {name} at block {d.get('layer')}")
        c = probe.concept(model, tok, list(d.get("positive") or []), list(d.get("negative") or []), int(d.get("layer", 0)))
        out[name] = c
        emit.log(f"concept {name}: |u| = {c['norm']:.2f}")
    return out


def _compare(base_dir, edited_dir, goal: list[str], keep: list[str], emit, base_rows=None, max_new_tokens=80):
    from . import probe
    sets = [("goal", p) for p in goal] + [("keep", p) for p in keep]
    prompts = [p for _, p in sets]
    if not prompts:
        return None, base_rows
    if base_rows is None:
        emit("stage", text="base model answers")
        base_rows = probe.answers(base_dir, prompts, max_new_tokens=max_new_tokens)
    emit("stage", text="edited model answers")
    rows = probe.answers(edited_dir, prompts, max_new_tokens=max_new_tokens)
    kls = probe.kl(base_rows, rows)
    table = [{"set": s, "prompt": p, "base": b["text"], "text": r["text"], "kl": k}
             for (s, p), b, r, k in zip(sets, base_rows, rows, kls)]
    mean = lambda xs: sum(xs) / len(xs) if xs else 0.0
    summary = {"rows": table, "kl_goal": mean([r["kl"] for r in table if r["set"] == "goal"]),
               "kl_keep": mean([r["kl"] for r in table if r["set"] == "keep"])}
    return summary, base_rows


def _edit(spec: dict, program: str, concept_defs: dict, out: Path, emit, *, base_dir=None, cache=None):
    from . import probe
    rules = wsl.parse(program)
    base_dir = base_dir or wsl.resolve(spec["base"])
    donors = [wsl.Checkpoint(wsl.resolve(d)) for d in spec.get("donors") or [] if d]
    base = wsl.Checkpoint(base_dir)
    need = set(wsl.concepts_used(rules))
    missing = need - set(concept_defs or {})
    if missing:
        raise ValueError(f"concept {', '.join(sorted(missing))} is used but not defined")
    concepts, tok = {}, None
    cache = cache if cache is not None else {}
    want = {k: v for k, v in (concept_defs or {}).items() if k in need}
    if want or any(r.op == "inject" for r in rules):
        key = json.dumps(want, sort_keys=True)
        if key in cache:
            concepts, tok = cache[key]
        else:
            emit("stage", text="loading the base model to measure directions")
            m, tok = probe.load(base_dir)
            try:
                concepts = _concepts(m, tok, want, emit)
            finally:
                probe.free(m)
                del m
                probe.free()
            cache[key] = (concepts, tok)
    ed = wsl.Editor(base, donors, concepts, tokenizer=tok, log=emit.log)
    emit("stage", text="editing weights")
    ed.run(rules)
    emit("stage", text="writing the edited checkpoint")
    return wsl.write(ed, out, program=program, base_id=spec["base"], donor_ids=list(spec.get("donors") or []),
                     concepts=concepts, log=emit.log), base_dir



def run_edit(spec: dict, emit):
    out = _out(spec["name"])
    man, base_dir = _edit(spec, spec["program"], spec.get("concepts") or {}, out, emit)
    emit("stage", text=f"{man['changed_tensors']} tensors, {man['changed_entries_total']:,} entries changed")
    summary, _ = _compare(base_dir, out, spec.get("goal_prompts") or [], spec.get("keep_prompts") or [], emit,
                          max_new_tokens=int(spec.get("max_new_tokens") or 80))
    if summary:
        emit("compare", **summary)
    emit("artifact", path=str(out), manifest={k: man[k] for k in ("changed_tensors", "changed_entries_total")})


def run_merge(spec: dict, emit):
    from . import mk
    out = _out(spec["name"])
    tmp = out.with_name(out.name + ".partial")
    cfg = mk.run(spec["merge"], tmp, log=emit.log)
    (tmp / 'athanor_merge.json').write_text(json.dumps({
        'tool':'SLM Bistro · ATHANOR · MergeKit', 'config':cfg,
        'options':{k:spec['merge'].get(k) for k in ('seed','device','allow_crimes')}
    }, indent=1))
    if out.exists(): raise FileExistsError(f"{out} already exists")
    tmp.rename(out)
    emit("artifact", path=str(out), config=cfg)
    if spec.get("goal_prompts") or spec.get("keep_prompts"):
        base = spec["merge"].get("base_model") or (spec["merge"].get("models") or [{}])[0].get("model")
        if base:
            summary, _ = _compare(wsl.resolve(base), out, spec.get("goal_prompts") or [], spec.get("keep_prompts") or [], emit,
                                  max_new_tokens=int(spec.get('max_new_tokens') or 80))
            if summary:
                emit("compare", **summary)


def run_adapter_merge(spec: dict, emit):
    from . import adapter_merge
    out = _out(spec["name"])
    tmp = out.with_name(out.name + ".partial")
    res = adapter_merge.run(spec, tmp, emit)
    if out.exists():
        raise FileExistsError(f"{out} already exists")
    tmp.rename(out)
    emit(
        "artifact",
        path=str(out),
        base=res["base"],
        dtype=res["dtype"],
        adapters=res["adapters"],
        size_bytes=res["size_bytes"],
        hub_repo=(res.get("uploaded") or {}).get("repo", ""),
        hub_private=(res.get("uploaded") or {}).get("private", True),
    )


def run_agent(spec: dict, emit, *, ask=None):
    from . import agent
    ask = ask or agent.ask
    base_dir = wsl.resolve(spec["base"])
    goal, keep = spec.get("goal_prompts") or [], spec.get("keep_prompts") or []
    if not goal:
        raise ValueError("The agent needs at least one goal prompt to judge its edits")
    emit("stage", text="reading the weight map")
    wm = wsl.weight_map(base_dir, norms=True)
    brief = agent.model_brief(wm)
    from . import probe
    emit("stage", text="base model answers")
    base_rows = probe.answers(base_dir, goal + keep, max_new_tokens=int(spec.get("max_new_tokens") or 80))
    shown = [{"set": "goal" if i < len(goal) else "keep", "prompt": r["prompt"], "text": r["text"]} for i, r in enumerate(base_rows)]
    msgs = [{"role": "system", "content": agent.system_prompt()},
            {"role": "user", "content": agent.first_message(spec["goal"], brief, goal, keep, shown)}]
    work = ROOT / ".scratch" / Path(os.getcwd()).name
    rounds, cache, defs = [], {}, dict(spec.get("concepts") or {})
    previous = None
    for n in range(1, int(spec.get("rounds") or 6) + 1):
        emit("stage", text=f"round {n}: asking {spec['llm']}")
        reply = ask(spec["llm"], msgs)
        msgs.append({"role": "assistant", "content": reply})
        try:
            r = agent.parse_reply(reply)
        except ValueError as e:
            emit('round', n=n, error=str(e))
            previous = None
            msgs.append({"role": "user", "content": agent.feedback(n, [], 0, 0, str(e))}); continue
        if previous is not None and r['score'] is not None:
            previous['score'] = r['score']
            emit('round', n=previous['n'], score=r['score'])
        previous = None
        if r["done"] and not r["program"]:
            break
        defs.update(r["concepts"] or {})
        try:
            if not r["program"]:
                raise ValueError("no ```wsp program block")
            import shutil
            shutil.rmtree(work, ignore_errors=True)
            _edit(spec, r["program"], defs, work, emit, base_dir=base_dir, cache=cache)
            summary, _ = _compare(base_dir, work, goal, keep, emit, base_rows=base_rows,
                                  max_new_tokens=int(spec.get("max_new_tokens") or 80))
            rec = {"n": n, "program": r["program"], "concepts": dict(defs), "note": r["note"], **summary}
            rounds.append(rec)
            previous = rec
            emit("round", **rec)
            msgs.append({"role": "user", "content": agent.feedback(n, summary["rows"], summary["kl_goal"], summary["kl_keep"])})
        except Exception as e:
            emit("round", n=n, program=r["program"], error=str(e))
            msgs.append({"role": "user", "content": agent.feedback(n, [], 0, 0, str(e))})
        if r["done"]:
            break
    scored = [x for x in rounds if x.get("score") is not None] or rounds
    if not scored:
        raise ValueError("no round produced a working edit")
    best = max(scored, key=lambda x: (x.get("score") or 0, -x["kl_keep"]))
    emit("stage", text=f"keeping round {best['n']} (score {best.get('score')})")
    out = _out(spec["name"])
    _edit(spec, best["program"], best["concepts"], out, emit, base_dir=base_dir, cache=cache)
    import shutil
    shutil.rmtree(work, ignore_errors=True)
    emit("compare", rows=best["rows"], kl_goal=best["kl_goal"], kl_keep=best["kl_keep"])
    emit("artifact", path=str(out), round=best["n"], program=best["program"])


def main(d: str):
    from ..train.process import _gpu_lease
    d = Path(d)
    emit = Emit(d)
    spec = json.loads((d / "spec.json").read_text())
    def stopped(*args):
        raise InterruptedError('Stopped by the person')
    signal.signal(signal.SIGTERM, stopped)
    try:
        paths.apply_env()
        validate(spec)
        emit('stage', text='waiting for the shared model lease')
        with _gpu_lease() as inode:
            if inode: (d/'gpu-lease').write_text(str(inode))
            if spec["kind"] == "prune":
                from ..prune.job import run as run_prune
                run_prune(spec, emit)
            else:
                {"edit": run_edit, "merge": run_merge, "adapter_merge": run_adapter_merge, "agent": run_agent}[spec["kind"]](spec, emit)
        emit("done", text="finished")
    except InterruptedError as e:
        emit('stopped', text=str(e))
    except BaseException as e:
        emit("error", text=f"{type(e).__name__}: {e}")
        traceback.print_exc()
        raise SystemExit(1)
    finally:
        _cleanup(spec, d)
        emit.close()


if __name__ == "__main__":
    main(sys.argv[1])
