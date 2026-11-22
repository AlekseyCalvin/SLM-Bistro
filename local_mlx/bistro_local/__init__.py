"""Small LM Bistro, local edition: the Space's tabs on this machine's hardware, with MLX as the fast path on Apple
silicon and torch (MPS / CUDA / CPU) for everything else. Importing this package points the Hub, datasets and work
caches at the configured root before `bistro`, `huggingface_hub` or `datasets` load."""
import importlib.util as _ilu
import os as _os
import platform as _platform
import sys as _sys

# Sources remain available for debugging; avoid retaining a second, regenerable bytecode tree.
_sys.dont_write_bytecode = True
_os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

# The environment's own tools (ninja for torch C++ extensions, llama.cpp helpers, pip) come first on PATH for this
# process and every job it starts: the desktop shell launches with a bare PATH (owner, 2026-11-19: "Ninja is required").
_bin = _os.path.dirname(_sys.executable)
if _bin and _bin not in _os.environ.get("PATH", "").split(_os.pathsep):
    _os.environ["PATH"] = _bin + _os.pathsep + _os.environ.get("PATH", "/usr/bin:/bin")

# before torch loads: an op MPS lacks runs on the CPU instead of raising (custom models use odd ops)
_os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

from . import paths as _paths

_paths.apply_env()

__version__ = "2.1.0-local"

IS_MAC = _sys.platform == "darwin"
# MLX needs Apple silicon and the mlx / mlx-lm wheels; BISTRO_NO_MLX=1 runs the torch-only build anywhere
HAS_MLX = (IS_MAC and _platform.machine() == "arm64" and _os.environ.get("BISTRO_NO_MLX", "0") != "1"
           and _ilu.find_spec("mlx") is not None and _ilu.find_spec("mlx_lm") is not None)
