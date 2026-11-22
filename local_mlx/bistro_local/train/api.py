"""HTTP routes of the training core, mounted on the lean host (`/api/train/*`). The same functions back the operator
API agents use, so the page, an agent and the CLI see one set of methods, targets, jobs and recipes."""
from __future__ import annotations

import json
import os
import threading
import time

from .. import paths
from . import backends as B
from . import data as D
from . import jobs as J
from . import methods as Mt
from . import spec as SP

RECIPES = paths.SETTINGS_DIR / "train_recipes.json"
_PROBE = {"busy": False}
_DRAFT = {"v": 0, "spec": {}, "by": "page", "t": 0.0}   # the ATELIER's settings, mirrored for agents
_DRAFT_REMOTE = {}  # retain the versioned agent write until followers can consume it
_DRAFT_CHANGED = threading.Condition()

# Starting points with their sources; a recipe is a partial spec, applied over the current settings.
BUILTIN = [
    {"name": "SFT · quick LoRA check", "builtin": True, "source": "a smoke test: a few steps to see the loss fall",
     "spec": {"method": "sft", "adapter": "lora", "lora_r": 8, "lora_alpha": 16, "max_steps": 30, "batch_size": 1,
              "grad_accum": 4, "learning_rate": 2e-4, "eval": "none"}},
    {"name": "SFT · LoRA r16, one epoch", "builtin": True, "source": "Hu et al. 2021 (LoRA); QLoRA (Dettmers et al. 2023) lr 2e-4",
     "spec": {"method": "sft", "adapter": "lora", "lora_r": 16, "lora_alpha": 32, "lora_dropout": 0.05, "max_steps": 0,
              "epochs": 1, "learning_rate": 2e-4, "scheduler": "cosine", "warmup": 0.03, "eval": "holdout"}},
    {"name": "DPO · β 0.1 on LoRA", "builtin": True, "source": "Rafailov et al. 2023; Zephyr recipe (Tunstall et al. 2023)",
     "spec": {"method": "dpo", "beta": 0.1, "dpo_loss": "sigmoid", "learning_rate": 5e-5, "max_steps": 100, "warmup": 0.1}},
    {"name": "ORPO · λ 0.1", "builtin": True, "source": "Hong et al. 2024 (λ = 0.1; lr 8e-6 full, higher for LoRA)",
     "spec": {"method": "orpo", "beta": 0.1, "learning_rate": 5e-5, "max_steps": 100, "warmup": 0.1}},
    {"name": "SimPO · β 2, γ 0.5", "builtin": True, "source": "Meng et al. 2024 (β 2–2.5, γ/β ≈ 0.25–0.5; no BC term)",
     "spec": {"method": "cpo", "cpo_loss": "simpo", "beta": 2.0, "simpo_gamma": 0.5, "cpo_alpha": 0.0, "learning_rate": 1e-5}},
    {"name": "KTO · β 0.1", "builtin": True, "source": "Ethayarajh et al. 2024",
     "spec": {"method": "kto", "beta": 0.1, "kto_desirable": 1.0, "kto_undesirable": 1.0, "learning_rate": 5e-5}},
    {"name": "GRPO · answers + format", "builtin": True,
     "source": "Shao et al. 2024; KL β = 0 per Dr. GRPO (Liu et al. 2025) and DAPO (Yu et al. 2025)",
     "spec": {"method": "grpo", "rewards": ["numeric", "format"], "group_size": 4, "max_completion": 256, "kl_beta": 0.0,
              "gen_temperature": 0.9, "learning_rate": 1e-5, "max_steps": 100, "grad_accum": 4}},
    {"name": "DAPO · clip-higher, no KL", "builtin": True, "source": "Yu et al. 2025 (ε_low 0.2, ε_high 0.28)",
     "spec": {"method": "grpo", "grpo_loss": "dapo", "clip_eps": 0.2, "clip_eps_high": 0.28, "kl_beta": 0.0,
              "rewards": ["accuracy"], "group_size": 8, "learning_rate": 1e-5}},
]


def _recipes() -> list[dict]:
    try:
        saved = json.loads(RECIPES.read_text())
    except (OSError, ValueError):
        saved = []
    return BUILTIN + [r for r in saved if isinstance(r, dict)]


def _targets(refresh=False) -> dict:
    """Local devices (cached probe; a refresh runs in the background) and remote machines."""
    probe = None
    try:
        probe = json.loads(B.CACHE.read_text()) if B.CACHE.exists() else None
    except (OSError, ValueError):
        probe = None
    stale = refresh or not probe or probe.get("key") != B._key()
    if stale and not _PROBE["busy"]:
        _PROBE["busy"] = True

        def go():
            try:
                B.probe(refresh=True)
            finally:
                _PROBE["busy"] = False
        t = threading.Thread(target=go, daemon=True)
        t.start()
        if not probe:
            t.join(timeout=60)
            try:
                probe = json.loads(B.CACHE.read_text())
            except (OSError, ValueError):
                probe = {"targets": [{"id": "torch:cpu", "framework": "torch", "device": "cpu", "kind": "cpu", "name": "CPU"}]}
    from . import remote
    probe = probe or {"targets": [{"id": "torch:cpu", "framework": "torch", "device": "cpu", "kind": "cpu", "name": "CPU"}]}
    return {"local": probe.get("targets", []), "machine": probe.get("quick") or B.quick(), "versions":
            {k: probe.get(k) for k in ("torch", "mlx_lm", "trl", "transformers", "peft") if probe.get(k)},
            "remote": remote.targets(refresh), "probing": _PROBE["busy"]}


def catalog(q, body):
    return {**Mt.catalog(), "targets": _targets(), "recipes": _recipes()}


def targets(q, body):
    return _targets(refresh=bool((q.get("refresh") or [""])[0]))


def inspect(q, body):
    info = D.inspect(body.get("data", ""), body.get("subset", ""), body.get("split") or "train",
                     columns=body.get("columns") or None, n=int(body.get("n", 6)))
    m = body.get("method")
    if m and info.get("kind") and m in Mt.BY_ID:
        info["preview"] = D.preview(info, m, 3)
        info["target"] = D.target_kind(m, info["kind"])
    return info


def check(q, body):
    t = _targets()["local"]
    s, err, warn = SP.check(body.get("spec") or {}, t)
    return {"spec": s, "errors": err, "warnings": warn, "applied": SP.applied(s)}


def start(q, body):
    t = _targets()["local"]
    s, err, warn = SP.check(body.get("spec") or {}, t)
    if err:
        return {"errors": err, "warnings": warn}
    if body.get("dry"):
        return {"spec": s, "warnings": warn}
    # A client cannot smuggle a saved consent flag into a new run.
    s.pop('_merge_consent', None)
    if s.get('merge_when_done'):
        from .finish import disk_check, consent
        report = disk_check(s)
        if report['confirmation_required']:
            if body.get('confirm_low_space') is not True:
                return {'confirmation_required': True, 'space': report, 'warnings': warn}
            s['_merge_consent'] = consent(s)
    st = J.start(s)
    return {"job": st, "warnings": warn}


def fork(q, body):
    """A new timeline from one of a run's checkpoints. The parent's settings carry over with `resume` on that
    checkpoint and a name of its own (`parent-f200`, then `parent-f200-2` …), so nothing of the parent is
    overwritten. Returns the settings; with `start` the run is queued as well."""
    jid = str(body.get("id") or "")
    parent = J._read(J._dir(jid) / "spec.json", {}) or {}
    step = int(body.get("step") or 0)
    ck = next((c for c in J.checkpoints(jid) if c["step"] == step), None)
    if not ck:
        raise ValueError(f"No checkpoint at step {step} in this run.")
    if not ck["here"]:
        raise ValueError("That checkpoint's files are not on this machine.")
    spec = {k: v for k, v in parent.items() if k in Mt.FIELD or k in ("method", "data_info", "optimizer_params")}
    spec.update(body.get("spec") or {})
    if parent.get("framework") and parent.get("device") and ":" not in str(parent["device"]):
        spec["target"] = f"{parent['framework']}:{parent['device']}"   # a checkpoint continues on the trainer that wrote it
    spec.update(resume=ck["path"], name=J.free_name(f"{parent.get('name') or 'run'}-f{step}"), parent=jid,
                fork_step=step, fork_exact=ck["optimizer"])
    if not body.get("start"):
        return {"spec": spec, "checkpoint": ck}
    s, err, warn = SP.check(spec, _targets()["local"])
    if err:
        return {"errors": err, "warnings": warn, "spec": spec}
    return {"job": J.start(s), "warnings": warn, "spec": spec}


def jobs(q, body):
    return {"jobs": J.listing(int((q.get("limit") or [40])[0]))}


def job(q, body):
    jid = (q.get("id") or [body.get("id", "")])[0]
    return J.get(jid, int((q.get("since") or [body.get("since", 0)])[0] or 0))


def stop(q, body):
    return J.stop(body["id"])


def forget(q, body):
    return J.forget(body["id"])


def recipes(q, body):
    if body.get("save"):
        r = body["save"]
        name = str(r.get("name") or "").strip()
        if not name or any(b["name"] == name for b in BUILTIN):
            raise ValueError("Give the recipe a new name.")
        saved = [x for x in _recipes() if not x.get("builtin") and x["name"] != name]
        saved.append({"name": name, "spec": {k: v for k, v in (r.get("spec") or {}).items()
                                             if k in Mt.FIELD and k not in ("model", "data", "name", "target", "resume")} |
                      {"method": (r.get("spec") or {}).get("method")}, "saved": time.time()})
        RECIPES.parent.mkdir(parents=True, exist_ok=True)
        RECIPES.write_text(json.dumps(saved, indent=1))
    if body.get("delete"):
        saved = [x for x in _recipes() if not x.get("builtin") and x["name"] != body["delete"]]
        RECIPES.write_text(json.dumps(saved, indent=1))
    return {"recipes": _recipes()}


def paste(q, body):
    """Text of any common shape → a JSONL dataset in the datasets folder, then its inspection."""
    got = D.from_text(body.get("text", ""))
    if not got["rows"]:
        raise ValueError("Nothing to read in that text.")
    folder = paths.folder("datasets") / "pasted"
    p = D.save_rows(got["rows"], body.get("name") or "pasted", folder)
    paths.clean_appledouble(folder)
    info = D.inspect(str(p))
    return {"path": str(p), "shape": got["shape"], "rows": len(got["rows"]), "info": info}


def log(q, body):
    """A run's raw process output (`stdout.log`: the trainer's own prints, pip on a remote machine) from a byte offset."""
    d = J._dir((q.get("id") or [body.get("id", "")])[0])
    since = int((q.get("since") or [body.get("since", 0)])[0] or 0)
    f = d / "stdout.log"
    if not f.exists():
        return {"data": "", "offset": 0}
    size = f.stat().st_size
    since = since if 0 <= since <= size else max(0, size - 200_000)
    since = max(since, size - 400_000)
    with f.open("rb") as fh:
        fh.seek(since)
        data = fh.read()
    return {"data": data.decode("utf-8", "replace"), "offset": since + len(data), "size": size}


def arena(q, body):
    """Current optimizer versus AdamW on an analytic CPU surface; identified numeric trajectories."""
    import subprocess
    import sys
    a = {k: body[k] for k in ('opts', 'surface', 'lr', 'steps', 'fw', 'spec') if k in body}
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(J.SRC), str(J.SRC.parent), os.environ.get("PYTHONPATH", "")]))
    r = subprocess.run([sys.executable, "-B", "-m", "bistro_local.train", "arena", json.dumps(a)], capture_output=True,
                       text=True, timeout=180, cwd=str(J.SRC), env=env)
    line = next((ln for ln in reversed(r.stdout.splitlines()) if ln.startswith("{")), "")
    if r.returncode or not line:
        raise RuntimeError((r.stderr or r.stdout).strip().splitlines()[-1] if (r.stderr or r.stdout).strip() else "arena failed")
    return json.loads(line)


_SCHED: dict = {}


def schedule(q, body):
    """Actual stepped rates, cached by framework and every schedule input."""
    from .facts import worker
    key = json.dumps(body, sort_keys=True)
    if key not in _SCHED:
        if len(_SCHED) >= 24:
            _SCHED.pop(next(iter(_SCHED)))
        _SCHED[key] = worker('schedules', body)
    return _SCHED[key]


def budget(q, body):
    from .facts import budget as read
    return read(body.get('spec') or {})


def lengths(q, body):
    from .facts import worker, remember_lengths
    value = worker('lengths', body)
    remember_lengths(body, value)
    return value


def row(q, body):
    from .facts import worker
    return worker('row', body)


def splits(q, body):
    from .lengths import splits as read
    return read(str(body.get('dataset') or body.get('data') or ''))


def optimizers(q, body):
    from .optimizers import metadata
    return metadata((q.get('fw') or [body.get('fw') or 'torch'])[0])


def components(q, body):
    from ..model_facts import components as read
    return read(body.get('model') or (q.get('model') or [''])[0], refresh=bool(body.get('refresh')))


def draft(q, body):
    """The page mirrors its settings here (`put`); an agent replaces them (`set`, a new version the page applies);
    a read with `v` returns the settings only when newer, plus the newest job id so the page notices agents' runs."""
    with _DRAFT_CHANGED:
        if "set" in body:
            _DRAFT.update(v=_DRAFT["v"] + 1, spec=dict(body["set"] or {}), by=str(body.get("by") or "agent"), t=time.time())
            _DRAFT_REMOTE.clear()
            _DRAFT_REMOTE.update(_DRAFT)
            _DRAFT_CHANGED.notify_all()
            return {"v": _DRAFT["v"], "spec": _DRAFT["spec"]}
        if "put" in body:
            _DRAFT.update(spec=dict(body["put"] or {}), by="page", t=time.time())
            return {"v": _DRAFT["v"]}
        v = int((q.get("v") or [body.get("v", -1)])[0])
        wait = max(0, min(20, float((q.get("wait") or [0])[0])))
        if v >= 0 and wait:
            _DRAFT_CHANGED.wait_for(lambda: _DRAFT['v'] > v, timeout=wait)
        snapshot = dict(_DRAFT)
        remote = dict(_DRAFT_REMOTE)
    newest = J.listing(1)
    out = {"v": snapshot["v"], "job": newest[0]["id"] if newest else None}
    if v >= 0 and remote.get('v', 0) > v:
        out.update(spec=remote['spec'], by=remote['by'])
    elif v < snapshot["v"] or v < 0:
        out.update(spec=snapshot["spec"], by=snapshot["by"])
    return out


ROUTES = {f"/api/train/{fn.__name__}": fn for fn in (catalog, targets, inspect, check, start, jobs, job, stop, forget,
                                                     recipes, paste, draft, log, arena, fork, schedule, budget, lengths, splits, optimizers, row)}
ROUTES["/api/model/components"] = components


_INSTRUMENT_LOCK = threading.Lock()

def instruments(q, body):
    """Queue bounded diagnostic work in the existing training child; never load a model in the host."""
    import uuid
    from ..statefiles import write
    d = J._dir(str(body.get('id') or ''))
    st = J._status(d)
    spec = J._read(d / 'spec.json', {})
    if st.get('state') != 'running' or J._remote(spec) or spec.get('kind', 'train') != 'train':
        raise ValueError('Choose a running local training job for these measurements.')
    op = body.get('op') or 'terrain'
    value = {'id': uuid.uuid4().hex, 'op': op}
    if op == 'terrain':
        grid, radius = int(body.get('grid', 5)), float(body.get('radius', .1))
        if grid not in (5, 7, 9) or not 0 < radius <= 1:
            raise ValueError('Use a 5, 7 or 9 point grid and a radius above zero, at most one.')
        value.update(grid=grid, radius=radius, seed=int(body.get('seed', 17)) % (2**32))
    elif op == 'configure':
        every, cap = int(body.get('sample_every', 10)), int(body.get('token_cap', 128))
        if not 1 <= every <= 1000 or not 16 <= cap <= 256:
            raise ValueError('Read a row every 1–1000 updates; show 16–256 tokens.')
        value.update(sample_every=every, token_cap=cap)
    else:
        raise ValueError('Unknown run measurement request.')
    with _INSTRUMENT_LOCK:
        file = d / 'instruments-request.json'
        if file.exists():
            raise ValueError('A measurement request is already waiting for the next update.')
        write(file, value)
    return {'queued': value['id'], 'op': op, 'forwards': value.get('grid', 0)**2, 'token_cap': 256}

ROUTES['/api/train/instruments'] = instruments


def finish_run(q, body):
    from .. import statefiles
    from .finish import disk_check, consent
    d = J._dir(str(body.get('id') or ''))
    st, s = J._status(d), statefiles.read(d / 'spec.json')
    if st.get('state') != 'done' or not st.get('artifact'):
        raise ValueError('Choose a successfully finished training run.')
    if body.get('op') == 'compare':
        result = statefiles.read(d / 'merge-result.json')
        if result.get('state') != 'ready' or not st.get('registered_merged'):
            raise ValueError('Wait for the merged model to finish registration.')
        from ..evals.spec import check as eval_check
        checked = []
        for label, model in (('base', s.get('model_id') or s['model']), ('merged', result['path'])):
            value, errors, warnings = eval_check({'model': model, 'name': s['name'] + ' · ' + label,
                'target': s['framework'] + ':' + s['device'], 'tasks': body.get('tasks') or [],
                'seed': 1234, 'temperature': 0, 'max_new_tokens': 256, 'samples': 3})
            if errors: raise ValueError(' '.join(errors))
            checked.append(value)
        pair = [J.start(value)['id'] for value in checked]
        statefiles.write(d / 'comparison.json', {'jobs': pair, 'tasks': body['tasks']})
        return {'jobs': pair, 'models': [v['model'] for v in checked]}
    if body.get('op') == 'chat':
        result = statefiles.read(d / 'merge-result.json')
        if result.get('state') != 'ready' or not st.get('registered_merged'):
            raise ValueError('Wait for the merged model to finish registration.')
        from .subject import load
        mode = 'MLX only' if s['framework'] == 'mlx' else {'cuda': 'torch · CUDA', 'mps': 'torch · MPS'}.get(s['device'], 'torch · CPU')
        return {'runtime': load(result['path'], s['framework'], options={'load_mode': mode}), 'model': result['path']}
    if body.get('op') != 'merge': raise ValueError('Choose merge or chat.')
    if 'merged_precision' in body:
        if body['merged_precision'] not in {value for label, value in Mt.FIELD['merged_precision']['choices']}:
            raise ValueError('Choose a supported merged precision.')
        s['merged_precision'] = body['merged_precision']
    report = disk_check(s, d)
    if report['confirmation_required'] and body.get('confirm_low_space') is not True:
        return {'confirmation_required': True, 'space': report}
    if body.get('confirm_low_space') is True: s['_merge_consent'] = consent(s)
    s['_finish_only'] = st['artifact']
    with J._job_lock():
        statefiles.write(d / 'spec.json', s)
        J._write_status(d, state='queued', host_finished=False, error=None)
    J._tick()
    return {'job': J._status(d)}

ROUTES['/api/train/finish_run'] = finish_run
