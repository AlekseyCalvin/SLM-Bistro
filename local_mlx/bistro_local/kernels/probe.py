"""Native capability checks before a candidate is allowed into a model worker."""
from __future__ import annotations

import hashlib
import json
import platform
from importlib import metadata
from pathlib import Path


def isolated(name, module, function, arguments, *, revision, artifact=None, timeout_s=25., paths=(), cache=None):
    """Run a named entry point in a fresh interpreter and preserve a fatal signal."""
    import bistro
    import bistro_local
    import torch
    from ..tuner import KernelCache, run_capability_probe

    digest = hashlib.sha256()
    if artifact is not None:
        artifact = Path(artifact)
        manifest = artifact / "metadata.json"
        digest.update(manifest.read_bytes())
        files = json.loads(manifest.read_text()).get("digest", {}).get("files", {})
        for name_in_manifest in sorted(files):
            path = artifact / name_in_manifest
            if Path(name_in_manifest).is_absolute() or ".." in Path(name_in_manifest).parts:
                raise ValueError("Invalid path in kernel manifest")
            with path.open("rb") as contents:
                for block in iter(lambda: contents.read(1 << 20), b""):
                    digest.update(block)
    fingerprint = json.dumps((platform.platform(), torch.__version__, torch.version.git_version, revision,
                              digest.hexdigest(), arguments), sort_keys=True)
    cache = cache if cache is not None else KernelCache()
    previous = cache.load_probe(name, fingerprint)
    roots = list(dict.fromkeys([*map(str, paths), str(Path(bistro_local.__file__).resolve().parent.parent),
                               str(Path(bistro.__file__).resolve().parent.parent)]))
    code = (
        "import importlib,json,resource,sys\n"
        "resource.setrlimit(resource.RLIMIT_CORE, (0, 0))\n"
        f"sys.path[:0] = {roots!r}\n"
        "import torch\n"
        f"assert (torch.__version__, torch.version.git_version) == {(torch.__version__, torch.version.git_version)!r}\n"
        f"result = getattr(importlib.import_module({module!r}), {function!r})(**{arguments!r})\n"
        "if not isinstance(result, dict) or type(result.get('ok')) is not bool:\n"
        "    raise TypeError('The candidate smoke test needs a verdict')\n"
        "print('__BISTRO_PROBE_JSON__:' + json.dumps(result, allow_nan=False), flush=True)\n"
    )
    verdict = run_capability_probe(name, code, fingerprint=fingerprint, timeout_s=timeout_s,
                                   env_overrides={"PYTHONHOME": "", "PYTHONPATH": "", "PYTHONNOUSERSITE": "1",
                                                  "PYTHONDONTWRITEBYTECODE": "1", "HF_HUB_OFFLINE": "1"},
                                   cache=cache, force=bool(previous and previous.get("timed_out")))
    return {**verdict, "fingerprint": fingerprint}


def package_site(name):
    """Find an optional package without importing it in the parent."""
    return metadata.distribution(name).locate_file("").resolve()
