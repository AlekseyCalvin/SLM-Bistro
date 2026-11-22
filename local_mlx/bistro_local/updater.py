"""In-app library updates: what is installed, what PyPI has, what an upgrade would change, and the upgrade itself,
in the environment this app runs from. It uses uv when one is found ($BISTRO_UV, the app bundle, PATH) and pip
otherwise. Holds: gradio stays below 6 (the shared Space UI is written for gradio 5, which also caps
huggingface_hub below 2)."""
from __future__ import annotations

import importlib.metadata as md
import json
import os
import re
import shutil
import subprocess
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

PACKAGES = [  # (distribution, role)
    ("mlx", "Apple-silicon arrays and Metal kernels"),
    ("mlx-lm", "MLX models, generation, LoRA"),
    ("torch", "PyTorch (MPS, CPU)"),
    ("transformers", "model classes and loaders"),
    ("tokenizers", "fast tokenizers"),
    ("safetensors", "weight files"),
    ("huggingface_hub", "Hub downloads, uploads, sign-in"),
    ("hf-xet", "Hub transfer backend"),
    ("datasets", "dataset loading and streaming"),
    ("accelerate", "device placement for training"),
    ("peft", "LoRA and adapters"),
    ("trl", "SFT / DPO trainers"),
    ("optimum-quanto", "quanto quantization"),
    ("pytorch-optimizer", "optimizer zoo"),
    ("gradio", "the interface"),
    ("mcp", "MCP client and custom servers (2026-07-28 and legacy)"),
    ("jsonschema", "tool and structured-output schema validation"),
    ("xgrammar", "guided JSON, regex and EBNF decoding on MLX / torch"),
    ("apache-tvm-ffi", "native grammar compiler bindings"),
    ("mlx-embeddings", "Apple GPU text/vision embeddings and supported rerankers"),
    ("mlx-vlm", "MLX vision-language model runtime"),
    ("mlx-audio", "MLX speech and audio runtime"),
    ("pydantic", "typed schemas and MCP/Gradio shared validation"),
    ("pypdf", "PDF text extraction for local retrieval"),
    ("google-genai", "Gemini-compatible client and endpoint interoperability"),
]
HOLDS = ["gradio>=5.50,<6", "huggingface_hub<2", "pydantic>=2.12,<=2.12.3", "xgrammar<0.3"]
# Gradio 5.50 and MCP v2 share Pydantic 2.12.x. Resolve them together, retaining the existing Gradio 5 UI.


def _installed(name: str) -> str:
    try:
        return md.version(name)
    except md.PackageNotFoundError:
        return ""


def _latest(name: str) -> tuple[str, str]:
    """(newest release, newest release the holds allow); ("", "") when PyPI is unreachable."""
    try:
        with urllib.request.urlopen(f"https://pypi.org/pypi/{name}/json", timeout=10) as r:
            d = json.load(r)
    except Exception:
        return "", ""
    new = d["info"]["version"]
    hold = next((h[len(name):] for h in HOLDS if re.split(r"[<>=!~]", h)[0] == name), "")
    if not hold:
        return new, new
    from packaging.specifiers import SpecifierSet
    from packaging.version import InvalidVersion, Version

    ok = []
    for v, files in d.get("releases", {}).items():
        try:
            pv = Version(v)
        except InvalidVersion:
            continue
        if not pv.is_prerelease and files and not all(f.get("yanked") for f in files) and pv in SpecifierSet(hold):
            ok.append(pv)
    return new, str(max(ok)) if ok else ""


def uv_path() -> str | None:
    for c in (os.environ.get("BISTRO_UV"), str(Path(sys.executable).parent / "uv"), shutil.which("uv")):
        if c and Path(c).is_file() and os.access(c, os.X_OK):
            return c
    return None


def table() -> list[list[str]]:
    with ThreadPoolExecutor(8) as ex:
        latest = list(ex.map(_latest, [p for p, _ in PACKAGES]))
    rows = []
    for (name, role), (new, allowed) in zip(PACKAGES, latest):
        cur = _installed(name)
        if name == "mlx-vlm":
            from .native import installed
            cur = installed()["mlx-vlm"] or cur
            role = "native application layer (updated independently of Gradio)"
        hold = next((h for h in HOLDS if re.split(r"[<>=!~]", h)[0] == name), "")
        if not cur:
            state = "not installed"
        elif not new:
            state = "PyPI unreachable"
        elif cur == new:
            state = "current"
        elif allowed and allowed != cur:
            state = "update available" + (f" ({allowed}; {new} is beyond {hold})" if allowed != new else "")
        else:
            state = f"held ({hold})"
        rows.append([name, cur or "—", new or "?", state, role])
    return rows


def _cmd(pkgs: list[str], dry: bool) -> list[str]:
    if not dry and not (Path(sys.prefix) / "pyvenv.cfg").is_file():
        raise ValueError("Library updates require the app's dedicated environment; this interpreter is not a venv")
    uv = uv_path()
    holds = [h for h in HOLDS]
    if uv:
        return [uv, "pip", "install", "--python", sys.executable, "-U", *(["--dry-run"] if dry else []), *pkgs, *holds]
    return [sys.executable, "-m", "pip", "install", "-U", *(["--dry-run"] if dry else []), *pkgs, *holds]


def plan(pkgs: list[str]) -> str:
    """What `upgrade(pkgs)` would install or remove, from the resolver's dry run."""
    if not pkgs:
        return "Select packages first."
    from . import runtime_updates
    if runtime_updates.is_layered():
        return "\n".join(runtime_updates.update(pkgs, preview=True))[-14000:]
    if "mlx-vlm" in pkgs:
        note = "mlx-vlm updates in the native venvstacks application layer; shared compute remains pinned by its lock."
        rest = [p for p in pkgs if p != "mlx-vlm"]
        return note + ("\n\nUI environment:\n" + plan(rest) if rest else "\nPREFS → Native Multimodal Runtime shows its interpreter and build folder.")
    r = subprocess.run(_cmd(pkgs, dry=True), capture_output=True, text=True, timeout=300)
    out = (r.stdout + r.stderr).strip()
    lines = [ln.strip() for ln in out.splitlines() if re.match(r"^\s*[-+~]\s", ln) or "Would" in ln or "error" in ln.lower()]
    return "\n".join(lines) or out[-2000:] or "Nothing to change."


def upgrade(pkgs: list[str]):
    """Yield the installer's output while it upgrades `pkgs` (the running app keeps the old versions until restart)."""
    if not pkgs:
        yield "Select packages first."
        return
    from . import runtime_updates
    if runtime_updates.is_layered():
        from collections import deque
        lines = deque(maxlen=160)
        for line in runtime_updates.update(pkgs):
            lines.append(line)
            yield "\n".join(lines)
        return
    if "mlx-vlm" in pkgs:
        from .layers import build
        from collections import deque
        lines = deque(maxlen=120)
        for line in build(latest=True):
            lines.append(line)
            yield "\n".join(lines)
        pkgs = [p for p in pkgs if p != "mlx-vlm"]
        if not pkgs:
            return
    cmd = _cmd(pkgs, dry=False)
    yield "$ " + " ".join(Path(c).name if i == 0 else c for i, c in enumerate(cmd)) + "\n"
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    buf = []
    for line in p.stdout:
        buf.append(line)
        yield "".join(buf[-200:])
    p.wait()
    buf.append(f"\n{'✓ done' if p.returncode == 0 else f'✗ installer exited with {p.returncode}'}"
               " · restart the app to load the new versions.\n")
    yield "".join(buf[-200:])


def restart() -> None:
    """Replace this process with a fresh copy of itself (same command line; the desktop shell reconnects)."""
    from .native import unload
    unload()
    try:   # llama-server is a child process: exec would leave it running and holding its port
        from .llama_local import LLAMA
        LLAMA.stop()
    except Exception:
        pass
    from .mcp_runtime import MANAGER
    MANAGER.close()
    sys.stdout.flush()
    from .runtime_updates import is_layered, restart_command
    replacement = restart_command() if is_layered() else None
    if replacement:
        python, args, env = replacement
        # Preserve CLI/headless command identity as well as the GUI's port and parent watcher.
        original = list(getattr(sys, "orig_argv", []))
        if "-m" in original:
            args = [python, "-S", "-P", *original[original.index("-m"):]]
        os.execve(python, args, env)
    os.execv(sys.executable, getattr(sys, "orig_argv", None) or [sys.executable, *sys.argv])
