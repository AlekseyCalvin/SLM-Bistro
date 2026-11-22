"""optimum-quanto's kernel extensions against the installed torch.

quanto compiles its MPS (and ROCm) extension with `-std=c++17`, but torch 2.16's headers use C++20 `requires`
clauses, so the build fails and every quanto op on that device errors. Built with C++20, the MPS extension (its one
op is `unpack`) then traps on its first call on this torch build (SIGTRAP, as Metal Flash Attention does). So the MPS
extension module is not run: with no MPS kernel registered, quanto's default pure-torch `unpack` serves MPS. Other
extensions get C++20 and a build folder under the settings folder (quanto's own package folder is read-only in the
signed app). `install()` applies this as each module is imported; quanto itself stays a lazy import.
"""
from __future__ import annotations

import importlib.abc
import importlib.util
import sys

from . import paths

_NAMES = tuple(f"optimum.quanto.library.extensions.{n}" for n in ("mps", "hip", "cpp", "cuda"))


def _fix(mod):
    ext = getattr(mod, "ext", None)
    if ext is None or getattr(ext, "_lib", None) is not None:
        return
    ext.extra_cflags = ["-std=c++20" if f == "-std=c++17" else f for f in (ext.extra_cflags or [])]
    ext.build_directory = str(paths.SETTINGS_DIR / "torch-extensions" / ext.name)


class _Finder(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path, target=None):
        if name not in _NAMES:
            return None
        for finder in sys.meta_path:
            if finder is self or not hasattr(finder, "find_spec"):
                continue
            spec = finder.find_spec(name, path, target)
            if spec is not None and spec.loader is not None:
                if name.endswith(".mps"):   # registers no MPS kernel: the default pure-torch one serves MPS
                    spec.loader.exec_module = lambda module: module.__dict__.update(__all__=[], ext=None)
                    return spec
                run = spec.loader.exec_module

                def exec_module(module, _run=run):
                    _run(module)
                    _fix(module)

                spec.loader.exec_module = exec_module
                return spec
        return None


def install():
    for name in _NAMES:
        if name in sys.modules:
            _fix(sys.modules[name])
    if not any(isinstance(f, _Finder) for f in sys.meta_path):
        sys.meta_path.insert(0, _Finder())


def prepare():
    """For a caller about to use quanto now: fix every extension module, importing the ones not yet loaded."""
    install()
    for name in _NAMES:
        if name not in sys.modules and importlib.util.find_spec("optimum.quanto") is not None:
            try:
                importlib.import_module(name)
            except Exception:   # a backend this torch build lacks
                pass
