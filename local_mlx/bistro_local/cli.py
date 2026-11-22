"""Local Bistro CLI: app, server, inference, all UI actions, skills, MCP and Hub discovery."""
from __future__ import annotations

import argparse
import asyncio
import contextlib
import dataclasses
import json
import sys
from pathlib import Path


def _load(value: str):
    return json.loads(Path(value[1:]).read_text(encoding="utf-8") if value.startswith("@") else value)


def _dump(value, out):
    print(json.dumps(value, ensure_ascii=False, default=lambda o: dataclasses.asdict(o) if dataclasses.is_dataclass(o)
                     else str(o)), file=out, flush=True)


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or (argv[0] == "app" and "--help" not in argv and "-h" not in argv):
        from .app import main as app
        app()
        return
    if argv[0] == "serve":
        from .serve import main as serve
        serve(argv[1:])
        return
    if argv[0] == "mcp-serve":
        from .mcp_runtime import main as mcp
        mcp(argv[1:])
        return
    if argv[0] == "layers":
        from .layers import main as layers
        layers(argv[1:])
        return
    parser = argparse.ArgumentParser(prog="slm-bistro", description=__doc__)
    subs = parser.add_subparsers(dest="command", required=True)
    subs.add_parser("app", help="Launch the desktop web interface (also the default with no arguments)")
    subs.add_parser("serve", help="Headless HTTP/gRPC server; serve --help lists its options")
    subs.add_parser("mcp-serve", help="Custom MCP server; mcp-serve --help lists its options")
    subs.add_parser("layers", help="Build/update portable native and UI layers; layers --help lists its options")
    actions = subs.add_parser("actions", help="Describe every app handler and its inputs, outputs and defaults")
    actions.add_argument("--filter", default="")
    call = subs.add_parser("call", help="Run any app handler headlessly, with persistent state for its output stream")
    call.add_argument("action")
    call.add_argument("--params", default="{}", help="JSON object/list, or @file.json; omitted inputs use current defaults")
    infer = subs.add_parser("generate", help="Full GenReq JSON: chat, raw completion, tools and all serving options")
    infer.add_argument("--request", required=True, help="JSON or @request.json")
    hub = subs.add_parser("discover", help="Hub metadata search; no model downloads")
    hub.add_argument("query", nargs="?", default="")
    for name, default in (("kind", "model"), ("task", ""), ("author", ""), ("tags", ""), ("format", "all"),
                          ("sort", "trending_score")):
        hub.add_argument("--" + name, default=default)
    hub.add_argument("--limit", type=int, default=30)
    skills = subs.add_parser("skills", help="Find, select, compose, read and run Agent Skills")
    skills.add_argument("operation", choices=["list", "selected", "select", "read", "run", "compose"])
    skills.add_argument("--params", default="{}")
    mcp = subs.add_parser("mcp", help="Connect to configured server, inspect a catalog, call a tool/resource/prompt")
    mcp.add_argument("server")
    mcp.add_argument("method", choices=["list_tools", "call_tool", "list_resources", "read_resource", "list_prompts",
                                        "get_prompt", "list_resource_templates"])
    mcp.add_argument("--arguments", default="{}")
    fav = subs.add_parser("favorites", help="Local favorites and explicit Hub collection sync")
    fav.add_argument("operation", choices=["list", "save", "remove", "sync", "import"])
    fav.add_argument("--params", default="{}")
    for command in ("embed", "rerank", "retrieve", "workflow", "decision", "predict"):
        cmd = subs.add_parser(command, help=f"Programmatic {command} request as JSON")
        cmd.add_argument("--request", required=True, help="JSON object or @file.json")
    a = parser.parse_args(argv)
    out = sys.stdout
    try:
        # stdout stays machine-readable even when shared Bistro modules log diagnostics on import.
        with contextlib.redirect_stdout(sys.stderr):
            if a.command in ("actions", "call"):
                from .api import Session
                session = Session()
                if a.command == "actions":
                    result = [v for v in session.actions() if a.filter.lower() in (v["name"] + v["function"]).lower()]
                    _dump(result, out)
                else:
                    async def run():
                        async for event in session.stream(a.action, _load(a.params)):
                            _dump(event, out)
                    asyncio.run(run())
            elif a.command == "generate":
                from .api import generate
                for kind, event in generate(_load(a.request)):
                    _dump({"type": kind, "data": event}, out)
            elif a.command == "discover":
                from .hub_catalog import Search, search
                _dump(search(Search(a.query, a.kind, a.task, a.author, a.tags, a.format, a.sort, a.limit)), out)
            elif a.command == "skills":
                from . import skills
                params = _load(a.params)
                methods = {"list": skills.discover, "selected": skills.selected, "select": skills.select,
                           "read": skills.read_resource, "run": skills.run_script, "compose": skills.compose}
                result = methods[a.operation](**params)
                _dump(result, out)
            elif a.command == "mcp":
                from .mcp_runtime import MANAGER
                try:
                    conn = MANAGER.connect(a.server)
                    _dump(conn.request(a.method, **_load(a.arguments)), out)
                finally:
                    MANAGER.close()
            elif a.command == "favorites":
                from . import hub_catalog as h
                methods = {"list": h.favorites, "save": h.favorite, "remove": h.unfavorite,
                           "sync": h.sync_collection, "import": h.import_collection}
                _dump(methods[a.operation](**_load(a.params)), out)
            elif a.command in ("embed", "rerank", "retrieve", "workflow", "decision", "predict"):
                from .representations import ENGINE
                try:
                    params = _load(a.request)
                    if a.command == "embed":
                        _dump({"vectors": ENGINE.embed(**params).tolist(), "stats": ENGINE.last}, out)
                    elif a.command == "rerank":
                        _dump(ENGINE.rerank(**params), out)
                    elif a.command == "retrieve":
                        from .retrieval import search
                        _dump(search(**params), out)
                    elif a.command == "decision":
                        from .workflows import decision
                        _dump(decision(**params), out)
                    elif a.command == "predict":
                        from .decisions import predict
                        _dump(predict(**params), out)
                    else:
                        from .workflows import run
                        for event in run(params):
                            _dump(event, out)
                finally:
                    ENGINE.unload()
                    from .native import unload
                    unload()
    except Exception as e:
        _dump({"error": type(e).__name__, "message": str(e)}, out)
        raise SystemExit(1) from None


if __name__ == "__main__":
    main()
