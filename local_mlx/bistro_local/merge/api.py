"""HTTP routes for ATHANOR. The host process stays light: anything that needs torch or MergeKit runs in a child."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from . import jobs, names as N, wsl

_CAT = None


def _arg(q: dict, b: dict, k: str, default=""):
    v = (b or {}).get(k)
    if v is None:
        v = (q.get(k) or [default])[0]
    return v


def catalog(q, b):
    """MergeKit's methods with their parameters, the rule language's ops, presets. MergeKit imports torch, so its
    catalogue is read once by a child process and kept."""
    global _CAT
    if _CAT is None:
        from .. import paths
        f = paths.SETTINGS_DIR / "athanor-catalog.json"
        try:
            from importlib.metadata import version
            ver = version("mergekit")
        except Exception:
            ver = None
        try: cached = json.loads(f.read_text()) if f.is_file() else {}
        except (OSError, ValueError): cached = {}
        if ver and cached.get("version") == ver and cached.get('schema') == 2:
            methods = cached["methods"]
        elif ver:
            out = subprocess.run([sys.executable, "-B", "-m", "bistro_local.merge", "catalog"], capture_output=True, text=True,
                                 timeout=180, cwd=str(Path(__file__).resolve().parents[2]))
            if out.returncode:
                raise ValueError('MergeKit catalogue failed: ' + out.stderr[-1500:])
            methods = json.loads(out.stdout.strip().splitlines()[-1])
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_text(json.dumps({"version": ver, 'schema':2, "methods": methods}))
        else:
            methods = []
        _CAT = {"mergekit": ver, "methods": methods, "ops": wsl.OPS, "presets": PRESETS,
                "prune": _prune_catalog()}
    return _CAT


def _prune_catalog() -> dict:
    """The prune registry plus the healing recipe, read once (host-safe: plain data)."""
    try:
        from ..prune import registry
        return registry.catalog()
    except Exception as e:
        return {"error": str(e)}


def prune_estimate(q, b):
    """Sizes after each pruning method at the amounts given, and whether each result fits this machine."""
    from ..prune import estimate
    repo = _arg(q, b, "base").strip()
    if not repo:
        raise ValueError("Choose a base model")
    p = _local(repo)
    survey = estimate.survey(p) if p else estimate.survey_remote(repo)
    args = {"depth_n": int(_arg(q, b, "depth_n", 6) or 6),
            "wanda_sparsity": float(_arg(q, b, "wanda_sparsity", 0.5) or 0.5),
            "depth_criterion": _arg(q, b, "depth_criterion", "block_influence")}
    keep = _arg(q, b, "expert_keep", "")
    if keep != "":
        args["expert_keep"] = int(keep)
    return estimate.estimate_from(survey, **args)


def heal_data(q, b):
    """The healing recipe's data fields: allenai/c4 (config en, streamed — the corpus Gromov et al. healed on, not
    gated, ODC-BY), with the built-in general-text corpus as the offline fallback."""
    from ..prune.corpus import healing_data
    return healing_data()


def _map_remote(repo: str) -> dict:
    """Tensor names and shapes of a Hub repository from its safetensors headers (HTTP range reads, no download)."""
    from huggingface_hub import get_safetensors_metadata, hf_hub_download
    meta = get_safetensors_metadata(repo)
    rows = []
    for fm in meta.files_metadata.values():
        for k, t in fm.tensors.items():
            c = N.canonical(k)
            n = 1
            for s in t.shape:
                n *= s
            rows.append({"name": k, "path": c, "shape": list(t.shape), "dtype": t.dtype, "layer": N.layer_of(c), "params": n})
    try:
        cfg = json.loads(Path(hf_hub_download(repo, "config.json")).read_text())
    except Exception:
        cfg = {}
    tc = cfg.get("text_config") or cfg
    h, kv, hd = wsl._heads(tc)
    rows.sort(key=lambda r: (r["layer"] if r["layer"] is not None else -1, r["path"]))
    return {"tensors": rows, "layers": 1 + max((r["layer"] for r in rows if r["layer"] is not None), default=-1),
            "heads": h, "kv_heads": kv, "head_dim": hd, "hidden": tc.get("hidden_size"), "model_type": cfg.get("model_type"),
            "float": all(r["dtype"] in ("F32", "F16", "BF16") for r in rows), "remote": True}


def _local(repo: str):
    p = Path(repo).expanduser()
    if p.is_dir():
        return p
    try:
        from .. import library
        hit = library.locate(repo)
        if hit:
            return Path(hit)
    except Exception:
        pass
    try:   # a cached Hub snapshot: its folder, found through the cached config (README and the like may be absent)
        from huggingface_hub import try_to_load_from_cache
        hit = try_to_load_from_cache(repo, "config.json")
        if isinstance(hit, str):
            d = Path(hit).parent
            if any(d.glob("*.safetensors")):
                return d
    except Exception:
        pass
    return None


def map(q, b):   # noqa: A001 (route name)
    repo = _arg(q, b, "base")
    if not isinstance(repo, str): raise ValueError('Base model must be a model id or folder')
    repo = repo.strip()
    if not repo:
        raise ValueError("Choose a base model")
    p = _local(repo)
    wm = wsl.weight_map(p) if p else _map_remote(repo)
    program = _arg(q, b, "program")
    if program:
        wm["touched"] = check({}, {"base": repo, "program": program}, wm=wm).get("touched", [])
    return wm


def check(q, b, wm=None):
    """Parse a program and list the tensors each rule touches (from the weight map alone)."""
    program = _arg(q, b, "program")
    try:
        rules = wsl.parse(program)
    except ValueError as e:
        return {"ok": False, "error": str(e), "touched": []}
    wm = wm or map(q, {"base": _arg(q, b, "base")})
    touched, problems = [], []
    paths = [t["path"] for t in wm["tensors"]]
    for r in rules:
        hit = wsl.targets(r, paths)
        if r.op == 'zero-heads':
            lo, hi = wsl._range(r.args[0])
            if not wm.get('head_dim') or not 0 <= lo <= hi < wm.get('heads', 0):
                problems.append(f'line {r.line}: heads run 0–{wm.get("heads", 0) - 1}; head size must be known')
        bad = [t['path'] for t in wm['tensors'] if t['path'] in hit and t['dtype'] not in wsl._FLOAT]
        if bad: problems.append(f'line {r.line}: edits need float weights: {", ".join(bad[:3])}')
        if not hit:
            problems.append(f"line {r.line}: `{r.selector} {r.op}` touches no tensor")
        touched.append({"line": r.line, "rule": f"{r.selector} {r.op} {' '.join(r.args)}".strip(), "paths": hit})
    return {"ok": not problems, "error": "; ".join(problems), "touched": touched, "concepts": wsl.concepts_used(rules)}


def start(q, b):
    try:
        return jobs.start(b or {})
    except FileExistsError as exc:
        raise ValueError(str(exc)) from None


def plan(q, b):
    """Validate a MergeKit configuration in a framework-isolated child, without loading weights."""
    run = subprocess.run([sys.executable, '-B', '-m', 'bistro_local.merge', 'plan', '-'],
                         input=json.dumps((b or {}).get('merge') or b or {}, allow_nan=False),
                         capture_output=True, text=True, timeout=60, cwd=str(Path(__file__).resolve().parents[2]))
    if run.returncode:
        return {'ok':False, 'error':run.stderr.strip().splitlines()[-1] if run.stderr.strip() else 'Invalid merge configuration'}
    return {'ok':True, 'config':json.loads(run.stdout.strip().splitlines()[-1])}


def job(q, b):
    since = _arg(q, b, 'since', 0)
    if isinstance(since, bool) or (isinstance(since, float) and not since.is_integer()):
        raise ValueError('since must be a nonnegative byte offset')
    return jobs.events(_arg(q, b, "id"), int(since or 0))


def history(q, b):
    return {"jobs": jobs.listing()}


def stop(q, b):
    return jobs.stop(_arg(q, b, "id"))


def targets(q, b):
    """Active remote compute sessions and signed-in Hub user for ATHANOR adapter merges."""
    from . import remote as R
    user = ""
    try:
        from .. import account
        user = str((account.STATE or {}).get("user") or "")
        if not user and account.token_in_memory():
            from huggingface_hub import HfApi
            info = HfApi(token=account.token_in_memory()).whoami()
            user = str((info or {}).get("name") or "")
    except Exception:
        user = ""
    return {"remote": R.targets(), "hf_user": user}


def upload(q, b):
    """Upload a finished ATHANOR local checkpoint to Hugging Face Hub (private by default)."""
    from . import adapter_merge
    job_id = str(_arg(q, b, "id") or "").strip()
    hub_repo = str(_arg(q, b, "hub_repo") or "").strip()
    private = bool((b or {}).get("hub_private", True))
    d = jobs._dir(job_id)
    rows, _ = jobs._rows(d)
    art = next((r for r in reversed(rows) if r.get("kind") == "artifact"), None)
    if not art or not art.get("path"):
        raise ValueError("This run has no local checkpoint folder to upload.")
    folder = Path(str(art["path"]))
    if not folder.is_dir():
        raise ValueError(f"Local checkpoint folder not found: {folder}")
    emit = jobs.Emit(d)
    try:
        res = adapter_merge.upload_folder_to_hub(folder, hub_repo, private=private, emit=emit)
        return {"ok": True, **res}
    finally:
        emit.close()


def delete(q, b):
    """Delete a finished ATHANOR run's local folder and/or its uploaded Hugging Face Hub repository."""
    import shutil
    from . import adapter_merge
    from .. import workspace
    job_id = str(_arg(q, b, "id") or "").strip()
    del_local = bool((b or {}).get("delete_local", False))
    del_hub = bool((b or {}).get("delete_hub", False))
    if not del_local and not del_hub:
        raise ValueError("Choose at least one copy to delete (local folder or Hub repository).")
    d = jobs._dir(job_id)
    rows, _ = jobs._rows(d)
    art = next((r for r in reversed(rows) if r.get("kind") == "artifact"), {})
    up = next((r for r in reversed(rows) if r.get("kind") == "uploaded"), {})
    deleted: dict = {"job": job_id, "local": "", "hub_repo": ""}
    if del_local:
        lp = str(art.get("path") or "").strip()
        if lp:
            p = Path(lp)
            if p.is_dir():
                shutil.rmtree(p)
                deleted["local"] = lp
        reg = str(art.get("registered") or "").strip()
        if reg:
            try:
                workspace.remove(reg)
            except Exception:
                pass
    if del_hub:
        repo = str(_arg(q, b, "hub_repo") or up.get("repo") or art.get("hub_repo") or "").strip()
        if not repo:
            raise ValueError("No uploaded Hub repository is recorded for this run.")
        adapter_merge.delete_hub_repo(repo)
        deleted["hub_repo"] = repo
        try:
            workspace.remove(repo)
        except Exception:
            pass
    emit = jobs.Emit(d)
    try:
        emit("deleted", local=deleted["local"], hub_repo=deleted["hub_repo"])
    finally:
        emit.close()
    return {"ok": True, **deleted}


PRESETS = [
    {"name": "Concept steering", "program": "# add a concept to every token's MLP output in a few middle blocks\nlayers.10-13 steer topic 0.5\n",
     "concepts": {"topic": {"layer": 12, "positive": ["The waves crashed against the rocky shore.", "Deep in the ocean, whales sing to each other.",
                                                       "The sea smelled of salt and seaweed.", "Sailors watched the tide roll in over the beach."],
                            "negative": ["The meeting was moved to Thursday.", "She bought bread at the corner shop.",
                                         "The train left the station late.", "He fixed the bicycle chain in the garage."]}},
     "about": "A direction measured on the model (ocean minus ordinary sentences) added to the MLP output of blocks 10–13."},
    {"name": "Remove a direction", "program": "# the selected blocks stop writing along `loop`\nlayers.14-19 ablate loop 1\n",
     "concepts": {"loop": {"layer": 16, "positive": ["Wait, let me check again. Wait, let me check again. Wait, let me check again."],
                           "negative": ["Let me check the result once and then give the answer."]}},
     "about": "Projects a measured direction out of the attention and MLP outputs, after the Astra edit of Qwen3.5-0.8B (repeat loops)."},
    {"name": "Silence heads", "program": "layers.3 zero-heads 0-1\n", "concepts": {},
     "about": "Heads 0 and 1 of block 3 write nothing: a quick test of what they carry."},
    {"name": "Skip blocks", "program": "layers.20-21 skip\n", "concepts": {},
     "about": "Blocks 20–21 become the identity on the residual stream (their attention and MLP outputs are zeroed)."},
    {"name": "Task arithmetic", "program": "# move toward the donor (1) or past it (>1); negative moves away\nlayers.* mix 0.5\nembed mix 0.5\n",
     "concepts": {}, "about": "w += a·(donor − w) for every block and the embedding: a linear merge written as a program."},
]

ROUTES = {f"/api/athanor/{fn.__name__}": fn for fn in (catalog, map, check, plan, start, job, history, stop, targets, upload, delete)}
ROUTES["/api/athanor/prune_estimate"] = prune_estimate
ROUTES["/api/athanor/heal_data"] = heal_data
