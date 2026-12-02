"""The job process: `python -m bistro_local.train run <job_dir>` executes `<job_dir>/spec.json` and reports as NDJSON.

Every event goes to stdout and to `<job_dir>/events.jsonl`; `status.json` holds the latest state. Events:
  {"kind": "phase", "phase": "...", "text": "..."}      what the run is doing
  {"kind": "log", "text": "..."}                        a line from the trainer
  {"kind": "metric", "step": n, "loss": ..., ...}       everything the trainer logged at that step
  {"kind": "artifact", "role": "adapter", "path": ...}  a file or folder the run produced
  {"kind": "done" | "error" | "stopped", ...}           the end
The same command runs on a remote machine, so a job there reports exactly as a local one.
SIGTERM asks the trainer to stop after the current step and save; a second SIGTERM exits.
"""
from __future__ import annotations

import json
import math
import os
import re
import signal
import subprocess
import sys
import time
from pathlib import Path

_OUT = {"dir": None, "t0": time.time(), "stop": 0, "ev": None}
_SPEC: dict = {}


def portable_metadata(path, original):
    """Every advertised checkpoint carries a source identity, including before
    a forced STOP can remove never-kept input staging."""
    from ..statefiles import read, write
    p = Path(path)
    root = p if p.is_dir() else p.parent
    if not root.is_dir():
        return
    base = original.get('model_id') or original.get('model')
    if not base:
        return
    for name in ('adapter_config.json', 'bistro_train_meta.json'):
        file = root / name
        if file.is_file():
            value = read(file)
            for key in ('model', 'base_model', 'base_model_name_or_path'):
                if key in value:
                    value[key] = base
            write(file, value)
    run = root / 'bistro_run.json'
    if run.is_file():
        value = read(run)
        if isinstance(value.get('spec'), dict):
            for key in ('model', 'data', 'judge', 'reference', 'template_repo'):
                if key in original:
                    value['spec'][key] = original[key]
        write(run, value)
    write(root / 'bistro_inputs.json', {'base_model': base, 'training_source': original.get('model'),
                                      'sources': {k: original[k] for k in ('data', 'reference', 'judge', 'template_repo') if original.get(k)}})


def _own_stdout() -> None:
    """Keep stdout for events: libraries print dicts and progress bars, so their stdout goes to stderr."""
    if _OUT["ev"] is None:
        _OUT["ev"] = os.fdopen(os.dup(1), "w", buffering=1, encoding="utf-8")
        sys.stdout.flush()
        os.dup2(2, 1)


def emit(kind: str, **kw) -> None:
    if kind in ('checkpoint', 'artifact') and kw.get('path') and _OUT.get('dir'):
        original = json.loads((_OUT['dir'] / 'spec.json').read_text())
        portable_metadata(kw['path'], original)
    if kind in ('done', 'error', 'stopped'):
        _OUT['state'] = kind
    ev = {"t": round(time.time() - _OUT["t0"], 2), "kind": kind, **kw}
    line = json.dumps(ev, ensure_ascii=False, default=str)
    (_OUT["ev"] or sys.stdout).write(line + "\n")
    (_OUT["ev"] or sys.stdout).flush()
    d = _OUT["dir"]
    if d:
        with (d / "events.jsonl").open("a", encoding="utf-8") as f:
            f.write(line + "\n")
        if kind in ("phase", "done", "error", "stopped", "artifact"):
            st = {}
            try:
                st = json.loads((d / "status.json").read_text())
            except (OSError, ValueError):
                pass
            st.update(state={"phase": "running"}.get(kind, kind) if kind != "artifact" else st.get("state", "running"),
                      updated=time.time(), pid=os.getpid(), **({"phase": kw.get("phase")} if kind == "phase" else {}),
                      **({"artifact": kw.get("path")} if kind == "artifact" and kw.get("role") == "adapter" else {}),
                      **({"error": kw.get("text")} if kind == "error" else {}))
            from ..statefiles import write
            write(d / "status.json", st)
            if _SPEC and kind != "artifact":
                from .. import paths, statefiles
                runtime_file = paths.SETTINGS_DIR / 'runtime-state.json'
                if kind == 'phase':
                    statefiles.write(runtime_file, {'repo': _SPEC.get('model'), 'runtime':
                        'MLX' if _SPEC.get('framework') == 'mlx' else 'PyTorch · ' + _SPEC.get('device', '').upper(),
                        'framework': _SPEC.get('framework'), 'device': _SPEC.get('device'), 'phase': kw.get('phase'),
                        'job': d.name, 'pid': os.getpid(), 'stats': 'Training · ' + str(kw.get('phase', ''))})
                elif kind in ('done', 'error', 'stopped') and statefiles.read(runtime_file).get('job') == d.name:
                    statefiles.write(runtime_file, {})


def _num(x):
    try:
        v = float(x)
        return v if math.isfinite(v) else None
    except (TypeError, ValueError):
        return None


def _finalize(s, job, artifact):
    """Keep a successful training result recoverable when its export or upload fails."""
    from .finish import finish
    from ..statefiles import write
    def stop(*_):
        _OUT['stop'] = 1
        raise InterruptedError('Stopped during output preparation; the trained checkpoint is saved.')
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    try:
        finish(s, job, artifact, emit)
    except InterruptedError as exc:
        emit('warning', text=str(exc))
    except Exception as exc:
        write(Path(job) / 'merge-result.json', {'state': 'error', 'error': f'{type(exc).__name__}: {exc}'})
        emit('warning', text=f'Training saved; output preparation failed: {type(exc).__name__}: {exc}')


# ── torch ──────────────────────────────────────────────────────────────────────────────────────────────────────────
def run_torch(s: dict) -> None:
    from .. import paths
    paths.apply_env()
    from .. import import_hooks
    try:
        from .. import account
        account.apply()
    except Exception:
        pass
    emit("phase", phase="load", text="Loading PyTorch, TRL and the model")
    from bistro import trainer as T
    from . import torch_hooks
    from .memory import torch_ready
    from .spec import torch_extras, torch_kwargs
    import_hooks.install(adapters=False)
    torch_hooks.install()
    from .methods import install_torch_adapter_hook
    install_torch_adapter_hook(s)   # every PEFT adapter type the registry lists, not only LoRA / DoRA / IA³
    from .encoding import install_torch_policy
    install_torch_policy(s, emit)
    dev = s["device"] if s["device"] in ("cuda", "mps", "xpu", "cpu", "xla") else "cpu"
    T.TRAIN_DEVICE = dev if dev != "xla" else "xla"
    cuda_opt_mod = None
    if dev == "cuda":
        from . import cuda_opt as cuda_opt_mod
        cuda_opt_mod.install(s, emit)
    load_data0 = T.load_dataset_universal
    def input_data(**kw):
        src = str(kw.get('hub_dataset_id') or '')
        if 'hub' in str(kw.get('source_type') or '').lower() and Path(src).is_dir():
            from datasets import Dataset
            from .lengths import local_rows
            ds = Dataset.from_list(list(local_rows(src, kw.get('hub_subset') or '', kw.get('hub_split') or 'train')))
            if kw.get('shuffle_samples'):
                ds = ds.shuffle(seed=int(kw.get('seed') or 42))
            cap = int(kw.get('max_samples') or 0)
            return ds.select(range(min(cap, len(ds)))) if cap else ds
        return load_data0(**kw)
    T.load_dataset_universal = input_data
    def ready(trainer, tok):
        if cuda_opt_mod is not None:
            cuda_opt_mod.attach_trainer(trainer, s, emit)
        torch_ready(trainer, tok, emit)
        from ..statefiles import write
        from .finish import trained_precision
        fmt = trained_precision(s, _OUT['dir'])
        quant = [getattr(m, 'weight_qtype', None) for m in trainer.model.modules()]
        names = [str(q) for q in quant if q is not None]
        bnb_fmt = cuda_opt_mod.detect_bnb_quantization(trainer.model) if cuda_opt_mod is not None else None
        dtype = next((str(p.dtype).replace('torch.', '') for p in trainer.model.parameters()
                      if p.is_floating_point() and not p.requires_grad),
                     next((str(p.dtype).replace('torch.', '') for p in trainer.model.parameters() if p.is_floating_point()), 'float32'))
        if bnb_fmt is not None:
            fmt = bnb_fmt
        elif names:
            formats = {'q4' if 'int4' in q else 'q8' if 'int8' in q else q for q in names}
            fmt = {'scheme': next(iter(formats)) if len(formats) == 1 else 'mixed',
                   'dtype': dtype, 'basis': 'live Quanto training modules'}
        else:
            fmt = {'scheme': dtype, 'basis': 'live frozen training weights'}
        write(_OUT['dir'] / 'trained-precision.json', fmt)
        from .instruments_torch import install
        install(trainer, tok, emit, s, _OUT.get('dir'))
    T.RUN_HOOKS['ready'] = ready
    orig = T._LiveStreamCallback.on_log

    def on_log(self, args, state, control, logs=None, **kw):   # every number the trainer logged, not only the loss
        _OUT['last_step'] = int(state.global_step or 0)
        r = orig(self, args, state, control, logs=logs, **kw)
        if logs:
            vals = {k.replace("/", "_"): _num(v) for k, v in logs.items()}
            emit("metric", step=int(state.global_step or 0), max_steps=int(state.max_steps or 0),
                 **{k: v for k, v in vals.items() if v is not None})
        return r
    T._LiveStreamCallback.on_log = on_log
    saved0, end0, keep = T._LiveStreamCallback.on_save, T._LiveStreamCallback.on_step_end, bool(s.get("keep_optimizer"))

    def on_save(self, args, state, control, **kw):   # every checkpoint is a point a later run can continue from
        r = saved0(self, args, state, control, **kw)
        step = int(state.global_step or 0)
        d = os.path.join(args.output_dir, f"checkpoint-{step}")
        if os.path.isdir(d):
            emit("checkpoint", step=step, path=d, optimizer=os.path.exists(os.path.join(d, "optimizer.pt")))
        return r

    def on_step_end(self, args, state, control, **kw):   # the last step (or a stop) is a checkpoint too
        r = end0(self, args, state, control, **kw)
        if keep and (state.global_step >= state.max_steps or T.TRAIN_STOP_EVENT.is_set()):
            (r if r is not None else control).should_save = True
        return r
    T._LiveStreamCallback.on_save, T._LiveStreamCallback.on_step_end = on_save, on_step_end

    def stop(*_):
        _OUT["stop"] += 1
        T.TRAIN_STOP_EVENT.set()
        emit("phase", phase="stopping", text="Stopping after this step; the adapter is saved")
        if _OUT["stop"] > 1:
            emit("stopped", text="Stopped")
            os._exit(130)
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    T.TRAIN_STOP_EVENT.clear()
    kw = torch_kwargs(s)
    ex = torch_extras(s)
    applied = []
    if ex["args"]:
        import transformers
        post0 = transformers.TrainingArguments.__post_init__

        def post(self, *a, **k):
            for key, v in ex["args"].items():
                if hasattr(self, key):
                    setattr(self, key, v)
                    if key not in applied:
                        applied.append(key)
                        emit("log", text=f"✓ {key} = {v}")
            return post0(self, *a, **k)
        transformers.TrainingArguments.__post_init__ = post
    if ex["lora"]:
        import peft
        post1 = peft.LoraConfig.__post_init__

        def lpost(self, *a, **k):
            for key, v in ex["lora"].items():
                setattr(self, key, v)
                if key not in applied:
                    applied.append(key)
                    emit("log", text=f"✓ adapter {key} = {v}")
            return post1(self, *a, **k)
        peft.LoraConfig.__post_init__ = lpost
    seen = 0
    phase = "load"
    try:
        for _svg, log, _zip, _tele in T.run_cpu_training(**kw):
            lines = (log or "").splitlines()
            for line in lines[seen:]:
                emit("log", text=line)
                if phase == "load" and re.search(r"Started |step \d+/", line):
                    phase = "train"
                    emit("phase", phase="train", text="Training")
            seen = len(lines)
    finally:
        if cuda_opt_mod is not None:
            cuda_opt_mod.cleanup()
    path = T.LAST_TRAINED_ADAPTER_PATH
    if path:
        emit("artifact", role="adapter", path=path, framework="torch", step=_OUT.get('last_step', 0))
    if not _OUT['stop']:
        if not path:
            raise RuntimeError('Training ended without a saved checkpoint; merging was skipped.')
        _finalize(s, _OUT['dir'], path)
    emit("stopped" if _OUT["stop"] else "done", text=f"Adapter in {path}" if path else "Finished")


# ── mlx ────────────────────────────────────────────────────────────────────────────────────────────────────────────
def _layers(model: str) -> int:
    try:
        p = Path(model).expanduser()
        if p.is_dir():
            cfg = json.loads((p / "config.json").read_text())
        else:
            from huggingface_hub import hf_hub_download
            cfg = json.loads(Path(hf_hub_download(model, "config.json")).read_text())
        cfg = cfg.get("text_config", cfg)
        return int(cfg.get("num_hidden_layers") or cfg.get("n_layer") or cfg.get("num_layers") or 0)
    except Exception:
        return 0


def load_rows(s: dict):
    """Source rows as dicts, capped and shuffled like the torch loader (datasets, no torch)."""
    import datasets
    src = str(s["data"]).strip()
    p = Path(src).expanduser()
    split = s.get("data_split") or "train"
    cap = int(s.get("max_samples") or 0)
    if p.exists():
        from .lengths import local_rows
        rows = list(local_rows(str(p), s.get('data_subset') or '', split))
        if s.get('shuffle', True):
            import random
            random.Random(int(s.get('seed') or 42)).shuffle(rows)
        return rows[:cap] if cap else rows
    else:
        streaming = bool(s.get("streaming"))
        ds = datasets.load_dataset(src, s.get("data_subset") or None, split=split, streaming=streaming,
                                   token=os.environ.get("HF_TOKEN") or None)
        if streaming:
            # A streamed Hub dataset: cap with islice (len/select do not exist on an IterableDataset), so a
            # small row cap really reads only that many rows and nothing large downloads.
            if s.get("shuffle", True):
                ds = ds.shuffle(buffer_size=10_000, seed=int(s.get("seed") or 42))
            if cap:
                import itertools
                return list(itertools.islice(ds, cap))
            return ds
    if s.get("shuffle", True):
        ds = ds.shuffle(seed=int(s.get("seed") or 42))
    if cap:
        ds = ds.select(range(min(cap, len(ds))))
    return ds


def prepare_mlx_data(s: dict, out: Path) -> tuple[int, int, str]:
    from . import data as D
    ds = load_rows(s)
    info = s.get("data_info") or {}
    rows = [r for r in (ds if isinstance(ds, list) else ds)]
    kind, roles = info.get("kind"), info.get("roles")
    if not kind:
        d = D.detect(list(rows[0].keys()) if rows else [], rows[:8])
        kind, roles = d["kind"], d["roles"]
    target = D.target_kind(s["method"], kind)
    if not target:
        raise ValueError(f"{s['method']} cannot train on {kind} data")
    mlx_target = {"chat": "chat", "prompt_completion": "prompt_completion", "text": "text", "preference": "preference",
                  "prompt_answer": "prompt_answer", "prompt_only": "prompt_only"}.get(target, target)
    if s["method"] == "cpt":
        mlx_target = "text"
    from .encoding import shape_mlx
    shaped = shape_mlx(rows, dict(s, data_info={'kind': kind, 'roles': roles or {}}))
    if not shaped:
        raise ValueError(f"No usable rows ({kind} → {mlx_target}, columns {roles})")
    import random
    rnd = random.Random(int(s.get("seed") or 42))
    mode = s.get('eval') or 'none'
    if s.get('shuffle', True):
        rnd.shuffle(shaped)
    if mode in ('split', 'builtin'):
        candidates = [s.get('eval_split') or 'test'] if mode == 'split' else ['validation', 'valid', 'test']
        valid = None
        for split in candidates:
            try:
                valid = shape_mlx(list(load_rows(dict(s, data_split=split))), s)
                break
            except (ValueError, KeyError):
                if mode == 'split':
                    raise
        if valid is None:
            raise ValueError('This dataset has no validation, valid or test split. Choose a held-out share.')
        train = shaped
    elif mode == 'holdout':
        k = max(1, int(len(shaped) * float(s.get('eval_fraction') or .1))) if len(shaped) > 1 else 0
        valid, train = shaped[:k], shaped[k:] or shaped
    else:
        # Upstream validates at iteration one even with validation off. Reuse
        # one training row for that check, without silently holding it out.
        valid, train = [], shaped
    out.mkdir(parents=True, exist_ok=True)
    for name, part in (("train", train), ("valid", valid or train[:1])):
        with (out / f"{name}.jsonl").open("w", encoding="utf-8") as f:
            for x in part:
                f.write(json.dumps(x, ensure_ascii=False) + "\n")
    return len(train), len(valid), f"{len(train)} train · {len(valid)} validation rows ({D.DATA_KINDS[mlx_target]['label'].lower()})"


_ITER = re.compile(r"Iter\s+(\d+)\s*:\s*(.*)")
_PAIR = re.compile(r"([A-Za-z][A-Za-z /()_-]*?)\s+(-?[\d.]+(?:e[-+]?\d+)?)\s*(GB|s|%)?(?:,|$)")


def _key(k: str) -> str:
    key = re.sub(r"[^a-z0-9]+", "_", k.strip().lower()).strip("_")
    return {"train_loss": "loss", "val_loss": "eval_loss", "kl_divergence": "kl", "memory": "peak_mem"}.get(key, key)


def run_mlx(s: dict, job: Path) -> None:
    from .. import paths
    paths.apply_env()
    try:
        from .. import account
        account.apply()
    except Exception:
        pass
    import yaml
    from . import rewards as R
    from .spec import mlx_config
    emit("phase", phase="data", text="Preparing rows")
    n_train, n_valid, msg = prepare_mlx_data(s, job / "data")
    emit("log", text=f"✓ {msg}")
    out = Path(s.get("output_dir") or (paths.ADAPTERS / s["name"]))
    out.mkdir(parents=True, exist_ok=True)
    names, rfile = None, ""
    if s["method"] in ("grpo", "klpo"):
        f, names = R.mlx_file(s.get("rewards") or [], s.get("reward_file") or "", job / "rewards_mlx.py")
        rfile = str(f)
    cfg, cli = mlx_config(s, str(job / "data"), str(out), _layers(str(s["model"])), n_train, names, rfile)
    (job / 'effective_spec.json').write_text(json.dumps(s))
    (job / "mlx_config.yaml").write_text(yaml.safe_dump(cfg))
    emit("log", text=f"mlx-lm-lora · {cfg['train_mode']} · {cfg['train_type']} · {cfg['iters']} iterations")
    emit("phase", phase="load", text="Loading the model on the Apple GPU")
    from .spec import resume_files
    cmd = [sys.executable, "-m", "bistro_local.train.mlx_entry", "--config", str(job / "mlx_config.yaml"), "--train", *cli]
    keep = bool(s.get("keep_optimizer"))
    opt_state = resume_files(s)[1]
    base = int(s.get("fork_step") or 0) if s.get("resume") else 0   # a forked timeline counts on from its checkpoint
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1,
                            env=dict(os.environ, PYTHONUNBUFFERED="1", TQDM_DISABLE="1", NO_COLOR="1", TERM="dumb",
                                     BISTRO_MLX_SAVE_OPT="1" if keep else "0", BISTRO_MLX_OPT_STATE=opt_state,
                                     BISTRO_MLX_BASE_STEP=str(base), BISTRO_TRAIN_SPEC=str(job / 'effective_spec.json')))

    def stop(*_):
        _OUT["stop"] += 1
        emit("phase", phase="stopping", text="Stopping")
        proc.send_signal(signal.SIGINT if _OUT["stop"] == 1 else signal.SIGKILL)
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    ansi = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")
    accum = max(1, int(s["grad_accum"]))
    phase = "load"
    tail = []
    block = None   # GRPO-family trainers report one step as a block of `Name: value` lines

    def metric(it, vals):
        if vals:
            emit("metric", step=base + max(1, it // accum), iteration=it, max_steps=base + max(1, cfg["iters"] // accum), **vals)

    def checkpoint(it, final=False):
        f = out / ("adapters.safetensors" if final or it == cfg['iters'] else f"{it:07d}_adapters.safetensors")
        if f.exists():
            o = f.with_name(f.name[:-len("adapters.safetensors")] + "optimizer.safetensors")
            emit("checkpoint", step=base + max(1, it // accum), iteration=it, path=str(f), optimizer=o.exists(),
                 **({"final": True} if final else {}))

    for raw in proc.stdout:
        for line in ansi.sub("", raw).replace("\r", "\n").split("\n"):
            line = line.strip()
            if 'BISTRO_EVENT ' in line:
                event = json.JSONDecoder().raw_decode(line.split('BISTRO_EVENT ', 1)[1])[0]
                kind = event.pop('kind')
                emit(kind, **event)
                if kind == 'preflight':
                    phase = 'train'
                    emit('phase', phase='train', text='Training after measured preflight')
                elif kind == 'stopped':
                    _OUT['stop'] = 1
                elif kind == 'checkpoint':
                    emit('log', text=f"Saved checkpoint at step {event.get('step')} to {event.get('path')}")
                continue
            if not line or "it/s]" in line or "█" in line:
                continue
            if 'Saved adapter weights to ' in line:
                continue
            tail = (tail + [line])[-40:]
            emit("log", text=line)
            m = _ITER.search(line)
            if m:
                if phase != "train":
                    phase = "train"
                    emit("phase", phase="train", text="Training")
                if block:
                    metric(*block)
                it = int(m.group(1))
                if not m.group(2).strip():
                    block = (it, {})
                    continue
                block = None
                vals = {}
                for k, v, _u in _PAIR.findall(m.group(2) + ","):
                    key = _key(k)
                    if _num(v) is not None:
                        vals[key] = _num(v)
                if "saved" not in line.lower():
                    if 'loss' not in vals:
                        metric(it, vals)
                # Checkpoint paths and steps arrive from the actual save hook.
            elif block is not None:
                if line.startswith("====="):
                    metric(*block)
                    block = None
                    continue
                k, sep, v = line.lstrip("•· ").partition(":")
                if not sep:
                    continue
                k = _key(k)
                mu = re.search(r"μ=(-?[\d.]+)(?:.*?σ=(-?[\d.]+))?", v)
                if mu:
                    name = {"total_rewards": "reward", "group_rewards": "group_reward"}.get(k, "reward_" + k.replace("bistro_", ""))
                    block[1][name] = float(mu.group(1))
                    if mu.group(2):
                        block[1][name + "_std"] = float(mu.group(2))
                    continue
                nums = re.findall(r"-?\d+(?:\.\d+)?(?:e[-+]?\d+)?", v)
                if k == "clipping":
                    for part in re.findall(r"(\w+)=(-?[\d.]+)", v):
                        block[1][f"clip_{part[0]}"] = float(part[1])
                elif k == "speed" and nums:
                    block[1]["it_s"] = float(nums[0])
                elif nums and len(nums) == 1:
                    block[1][k] = float(nums[0])
    rc = proc.wait()
    ok = (out / "adapters.safetensors").exists() or any(out.glob("*_adapters.safetensors"))
    if ok and rc == 0:
        checkpoint(cfg["iters"], final=True)   # the finished adapter, when no numbered checkpoint landed on the last step
    if ok:
        (out / "bistro_run.json").write_text(json.dumps({"spec": {k: v for k, v in s.items() if k != "data_info"}}, indent=1, default=str))
        paths.clean_appledouble(out)   # after the last file is written: exFAT gets `._name` twins
        emit("artifact", role="adapter", path=str(out), framework="mlx")
    if _OUT["stop"]:
        emit("stopped", text="Stopped" + (f" · adapter in {out}" if ok else ""))
    elif rc == 0 and ok:
        _finalize(s, job, str(out))
        emit('stopped' if _OUT['stop'] else 'done', text=f"Adapter in {out}")
    else:
        emit("error", text=f"mlx-lm-lora exited with code {rc}", tail=tail[-12:])


def main(job_dir: str) -> int:
    global _SPEC
    job = Path(job_dir).resolve()
    _OUT["dir"] = job
    _own_stdout()
    s = json.loads((job / "spec.json").read_text())
    _SPEC = s
    emit("phase", phase="start", text=f"{s['method']} · {s.get('framework')} · {s.get('device')}")
    try:
        from .process import gpu_lease
        emit('phase', phase='waiting', text='Waiting for the accelerator lease')
        with gpu_lease() as lease_id:
            if lease_id:
                from ..statefiles import read, write
                write(job / 'status.json', {**read(job / 'status.json'), 'gpu_lease_inode': lease_id})
            try:
                from .. import account
                account.apply()
            except Exception:
                pass
            if s.get('_finish_only'):
                _finalize(s, job, s['_finish_only'])
                emit('stopped' if _OUT['stop'] else 'done', text='Run outputs ready')
            elif s.get("framework") == "mlx":
                run_mlx(s, job)
            else:
                run_torch(s)
        return 1 if _OUT.get('state') == 'error' else 0
    except Exception as e:
        from ..headroom import TrainingPressure
        if isinstance(e, TrainingPressure):
            emit('stopped', text=str(e))
            return 0
        import traceback
        tb = traceback.format_exc().strip().splitlines()
        emit("error", text=f"{type(e).__name__}: {e}", tail=tb[-14:])
        return 1
