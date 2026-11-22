"""Per-checkpoint launch setup and measured decode receipts."""

from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
import time

from .. import paths, statefiles
from .precision import canonical


def _file(repo):
    path = Path(repo).expanduser()
    name = str(path.resolve()) if path.exists() else str(repo).strip()
    return paths.SETTINGS_DIR / "engine-history" / f"{sha256(name.encode()).hexdigest()}.json"


def remembered(repo):
    return statefiles.read(_file(repo)).get("spec") if repo else None


def remember(repo, spec, opened_path=None):
    at = time.time()
    primary = _file(repo)
    statefiles.update(primary, lambda row: dict(row, spec=spec, loaded_at=at))
    if opened_path and Path(opened_path).is_absolute():
        physical = _file(opened_path)
        if physical != primary:
            statefiles.update(physical, lambda row: dict(row, loaded_at=at))


def fingerprint(spec):
    from .rpc import LoadSpec

    normalized = dict(spec)
    parts = normalized.pop("precision_plan", {})
    if normalized.get("precision") == "custom":
        normalized["precision"] = parts
    defaults = asdict(LoadSpec(**normalized))
    defaults["precision"] = canonical(defaults["precision"])
    data = json.dumps(defaults, sort_keys=True, separators=(",", ":"))
    return sha256(data.encode()).hexdigest()


def measured(repo, spec, backend):
    row = statefiles.read(_file(repo)).get("measurements", {}).get(fingerprint(spec))
    return row if row and row["backend"] == backend else None


def record(b, out):
    spec = getattr(b, "_engine_spec", None)
    if not spec or not out.completion_tokens or out.completion_tokens < 2 or out.tps <= 0:
        return
    backend = out.runtime
    if backend == "torch":
        backend = b.runtime.replace(" · ", "-")
    elif backend == "llama":
        backend = "llama.cpp"
    key = fingerprint(spec)
    receipt = dict(kind="measured", tok_s=out.tps, backend=backend, prompt_tokens=out.prompt_tokens,
                   output_tokens=out.completion_tokens, ttft_s=out.ttft, at=time.time())

    def store(row):
        runs = row.get("measurements", {})
        runs.pop(key, None)
        return dict(row, measurements=dict(list({**runs, key: receipt}.items())[-32:]))

    statefiles.update(_file(spec["repo"]), store)
