"""An eval spec is one JSON object: the model (and optional adapter or checkpoint), the compute target, the tasks with
their limits and settings, and the generation settings. `check()` fills defaults and lists what blocks the run in plain
words; the same spec runs from the page, the command line, an agent and the job queue.

  {kind: "eval", name, model, adapter?, target, tasks: [{task, limit?, num_fewshot?, args?}], max_new_tokens,
   temperature, seed, probes: ["calibration", "depth"], samples, chat}
"""
from __future__ import annotations

import re
from pathlib import Path

from ..train import backends as B
from . import tasks as T

PROBES = ("calibration", "depth")
DEFAULTS = {"kind": "eval", "name": "", "model": "", "adapter": "", "target": "auto", "tasks": [], "max_new_tokens": 0,
            "temperature": None, "seed": 1234, "probes": [], "samples": 3, "chat": "auto",
            "quant": "none", "kv": None, "sampling": {}}
KV_SCHEMES = ("uniform", "turboquant", "kv800")


def model_label(model: str) -> str:
    """A readable name for a Hub id or a local checkpoint folder, never a snapshot hash."""
    text = str(model).strip().rstrip("/\\")
    parts = Path(text).parts
    for part in reversed(parts):
        if part.startswith("models--") and "--" in part:
            return part.split("--", 1)[1].replace("--", "/").split("/")[-1]
    name = Path(text).name
    if re.fullmatch(r"[0-9a-f]{40}", name):
        return "model"
    return name or text


def check(spec: dict, targets: list[dict] | None = None) -> tuple[dict, list[str], list[str]]:
    """(complete spec, errors, warnings). The spec gains `framework` and `device` from the chosen target."""
    s = {**DEFAULTS, **{k: v for k, v in (spec or {}).items() if v is not None}}
    s["kind"] = "eval"
    err, warn = [], []
    if not str(s["model"]).strip():
        err.append("Choose a model.")
    targets = targets if targets is not None else B.local_targets()
    tgt = str(s["target"] or "auto")
    t = B.pick(["mlx", "torch"], targets, tgt)
    if not t:
        err.append("No device here can run a model.")
        s["framework"], s["device"] = "", ""
    else:
        if tgt != "auto" and t["id"] != tgt:
            warn.append(f"{tgt} is not available; using {B.describe(t)}.")
        s["framework"], s["device"], s["target_label"] = t["framework"], t["device"], B.describe(t)
    for k, lo in (("max_new_tokens", 0), ("seed", 0), ("samples", 0)):
        try:
            s[k] = int(float(s[k]))
            if s[k] < lo:
                raise ValueError
        except (TypeError, ValueError):
            err.append(f"{k.replace('_', ' ').capitalize()} must be a whole number of at least {lo}.")
    try:
        if s["temperature"] not in (None, ""):   # empty: each task's own setting
            s["temperature"] = float(s["temperature"])
            if s["temperature"] < 0:
                raise ValueError
        else:
            s["temperature"] = None
    except (TypeError, ValueError):
        err.append("Temperature must be a number, 0 or more (0 picks the likeliest token every time).")
    q = str(s.get("quant") or "none")
    s["quant"] = q
    if q != "none":
        from ..dyn_quant import parse
        name = q.split()[-1]
        if not q.startswith("mlx ") or not (parse(name) or name in ("q8", "q6", "q5", "q4", "q3", "q2", "mxfp4", "mxfp8", "nvfp4")
                                            or name.startswith("mixed_")):
            err.append(f"Unknown weight format `{q}`; choose an `mlx …` format such as `mlx dyn6` or `mlx q6`.")
        elif s.get("framework") and s["framework"] != "mlx":
            warn.append("Weight quantization applies on MLX only; this run keeps the stored weights.")
    kv = s.get("kv") or None
    if kv:
        kv = dict(kv)
        if kv.get("scheme", "uniform") not in KV_SCHEMES:
            err.append(f"KV scheme is one of {', '.join(KV_SCHEMES)}.")
        for k in ("key_bits", "value_bits"):
            if kv.get(k) not in (None, "") and not (1 <= float(kv[k]) <= 8):
                err.append("KV key and value widths are 1 to 8 bits.")
        s["kv"] = kv
    if s["chat"] not in ("auto", True, False):
        err.append("Chat template is auto, on or off.")
    probes = [p for p in (s["probes"] or [])]
    for p in probes:
        if p not in PROBES:
            err.append(f"Unknown probe `{p}`; choose from {', '.join(PROBES)}.")
    if "depth" in probes and s["framework"] == "mlx":
        warn.append("The depth probe reads each layer through PyTorch and is skipped on MLX; choose a PyTorch device for it.")
    cat = T.all_tasks()
    if not s["tasks"]:
        err.append("Choose at least one task.")
    rows = []
    for e in s["tasks"] or []:
        e = {"task": e} if isinstance(e, str) else dict(e)
        name = e.get("task")
        t0 = cat.get(name)
        if not t0:
            err.append(f"No task named `{name}`.")
            continue
        if t0.get("needs"):
            from . import harness
            if not harness.available():
                err.append(f"{name} runs inside the lm-evaluation-harness; add it in MANAGER → Components.")
                continue
        for k in ("limit", "num_fewshot"):
            if e.get(k) in ("", None):
                e.pop(k, None)
            else:
                try:
                    e[k] = int(e[k])
                    if e[k] < 0:
                        raise ValueError
                except (TypeError, ValueError):
                    err.append(f"{name}: {k.replace('_', ' ')} must be a whole number, 0 or more.")
        try:
            T.resolve(t0, e.get("args"))
        except ValueError as ex:
            err.append(str(ex))
        e_err, _ = T.validate(t0)
        err += [f"{name}: {x}" for x in e_err]
        if not e.get("limit") and not (t0.get("bistro") or {}).get("limit") and t0.get("dataset_path"):
            warn.append(f"{name} has no limit, so every row of its split runs.")
        if "calibration" in probes and t0["output_type"] != "multiple_choice":
            warn.append(f"{name} generates text, so the calibration probe has nothing to read there.")
        rows.append(e)
    s["tasks"] = rows
    if s["adapter"]:
        from pathlib import Path
        from .engines import adapter_kind
        a = Path(str(s["adapter"])).expanduser()
        kind = adapter_kind(str(a))
        if not a.exists():
            err.append(f"No adapter at {a}.")
        elif not kind:
            err.append(f"{a} does not hold an adapter (adapters.safetensors or adapter_model.safetensors).")
        elif s["framework"] and kind != ("mlx" if s["framework"] == "mlx" else "peft"):
            err.append(f"That adapter was saved by {'MLX' if kind == 'mlx' else 'PyTorch'}; choose "
                       f"{'the Apple GPU (MLX)' if kind == 'mlx' else 'a PyTorch device'} to evaluate it.")
    if not s["name"]:
        s["name"] = (model_label(str(s["model"])) + (" + adapter" if s["adapter"] else "") + " · "
                     + ", ".join(e["task"] for e in rows[:3]))[:80]
    return s, err, warn
