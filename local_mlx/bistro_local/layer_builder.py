"""venvstacks CLI with relocation setup retained and disposable bytecode compilation omitted.

Both application launchers disable bytecode writes. Compiling the entire shared framework at every export and
promotion therefore costs time and hundreds of MB without being used. The override is confined to this builder
process and its isolated postinstall child; installed venvstacks files are never modified.
"""
from __future__ import annotations

from pathlib import Path
import subprocess
import sys


def postinstall(script):
    code = ("import compileall, runpy, sys; "
            "compileall.compile_dir = lambda *args, **kwargs: True; "
            "runpy.run_path(sys.argv[1], run_name='__main__')")
    subprocess.run([sys.executable, "-I", "-B", "-c", code, str(Path(script).absolute())], check=True,
                   stdout=subprocess.DEVNULL)


def main(argv=None):
    from venvstacks import cli
    from venvstacks.stacks import LayerExportRequest
    original = LayerExportRequest._run_postinstall
    LayerExportRequest._run_postinstall = staticmethod(postinstall)
    try:
        cli.main(sys.argv[1:] if argv is None else argv)
    finally:
        LayerExportRequest._run_postinstall = staticmethod(original)


if __name__ == "__main__":
    main()
