"""Sign-ins typed in the in-app terminal: `python -m bistro_local.lean.signin runpod | colab | hf`.

Secrets are read with echo off (the terminal masks the input) and handed to each tool's own credential store; they
are never printed or kept by Bistro.
"""
from __future__ import annotations

import getpass
import subprocess
import sys


def runpod() -> int:
    print("RunPod API key (runpod.io → Settings → API Keys); typing is hidden.")
    key = getpass.getpass("key: ").strip()
    if not key:
        print("No key given.")
        return 1
    r = subprocess.run(["runpodctl", "config", "--apiKey", key], capture_output=True, text=True)
    if r.returncode:
        print("runpodctl refused it:", (r.stderr or r.stdout).strip()[-400:])
        return r.returncode
    who = subprocess.run(["runpodctl", "pod", "list", "-o", "json"], capture_output=True, text=True)
    print("Signed in to RunPod." if who.returncode == 0 else "Saved, but listing pods failed: " + who.stderr[-300:])
    return who.returncode


def colab() -> int:
    from ..colab_transport import helper_command

    print("Colab signs in through Google in your browser; this shows your compute-unit balance once it is done.")
    return subprocess.run(helper_command("cli", "usage")).returncode


def hf() -> int:
    print("The app keeps one Hugging Face sign-in (MANAGER → Account). This checks the one the terminal sees.")
    return subprocess.run([sys.executable, "-m", "huggingface_hub.cli.hf", "auth", "whoami"]).returncode


if __name__ == "__main__":
    which = (sys.argv[1:] or ["runpod"])[0]
    fn = {"runpod": runpod, "colab": colab, "hf": hf}.get(which)
    sys.exit(fn() if fn else (print("usage: signin runpod|colab|hf") or 2))
