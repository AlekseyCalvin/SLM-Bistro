"""Local app entry point. The idle UI does not import model/analysis frameworks."""
from __future__ import annotations

def create_demo(*, full=True):
    if full:
        from .app_backend import create_demo as build
    else:
        from .ui_host import create_demo as build
    return build()

def __getattr__(name):
    from . import app_backend
    return getattr(app_backend,name)

def main():
    """The lean host (stdlib server + web/ frontend) by default; BISTRO_UI=gradio runs the earlier Gradio host."""
    import os
    if os.environ.get("BISTRO_UI", "").lower() in ("gradio", "classic"):
        from .ui_host import launch
        return launch()
    from .lean.server import main as lean
    lean()

if __name__ == "__main__":
    main()
