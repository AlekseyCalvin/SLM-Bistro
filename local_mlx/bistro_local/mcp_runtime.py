"""MCP v2 SDK integration: modern 2026-07-28 plus legacy negotiation, stdio and HTTP.

Each connection owns one task for its entire context-manager lifetime (AnyIO cancel scopes must exit in the task
that entered them). Synchronous UI and model workers submit commands to that task, not to a fresh event loop.
"""
from __future__ import annotations

import asyncio
import atexit
import concurrent.futures as cf
import hashlib
import json
import os
import re
import threading
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from . import paths, statefiles
from .extensions import REGISTRY, Tool


def config_path() -> Path:
    return paths.SETTINGS_DIR / "mcp.json"


def configs() -> dict:
    return statefiles.read(config_path()).get("mcpServers", {})


def parse_config(raw: str | dict) -> dict:
    obj = json.loads(raw) if isinstance(raw, str) else raw
    servers = obj.get("mcpServers", obj.get("mcp_servers", obj.get("servers", obj.get("mcp", {}).get("servers", obj))))
    if not isinstance(servers, dict):
        raise ValueError("Use an MCP servers object: {mcpServers: {name: {command, args} or {url}}}")
    out = {}
    for name, spec in servers.items():
        if not re.fullmatch(r"[A-Za-z0-9_-]{1,80}", name) or not isinstance(spec, dict):
            raise ValueError("Each MCP server needs a name and an object specification")
        s = dict(spec)
        # VS Code / OpenCode style variants.
        if isinstance(s.get("command"), list):
            s["command"], s["args"] = s["command"][0], s["command"][1:]
        if "environment" in s and "env" not in s:
            s["env"] = s.pop("environment")
        if s.get("command"):
            if not isinstance(s["command"], str) or not all(isinstance(x, str) for x in s.get("args", [])):
                raise ValueError("MCP commands use an executable and a string argv array")
            s["type"] = "stdio"
        elif str(s.get("url", "")).startswith(("http://", "https://")):
            from urllib.parse import urlsplit
            u = urlsplit(s["url"])
            if u.username or u.password:
                raise ValueError("Use headers or environment references for MCP credentials")
            s["type"] = "sse" if s.get("type") == "sse" else "http"
        else:
            raise ValueError(f"{name}: supply a command or an http(s) URL")
        out[name] = s
    return out


def save_config(raw: str | dict) -> dict:
    """Persist configs without inline header/token secrets; those go to the app's Keychain provider."""
    parsed = parse_config(raw)
    from . import account
    for name, spec in parsed.items():
        for section in ("env", "headers"):
            for key, val in list((spec.get(section) or {}).items()):
                val = str(val)
                if (section == "headers" or re.search(r"token|secret|password|api.?key", key, re.I)) and not (
                        val.startswith("keychain:") or "${" in val):
                    ref = f"mcp:{name}:{section}:{key}"
                    account.secret_set(ref, val)
                    spec[section][key] = "keychain:" + ref
    statefiles.write(config_path(), {"mcpServers": parsed})
    return parsed


def _expand(value: str) -> str:
    if value.startswith("keychain:"):
        from . import account
        result = account.secret_get(value[9:])
        if result is None:
            raise ValueError("A saved MCP credential is missing from the key store")
        return result
    def replace(m):
        key = m[1].removeprefix("env:")
        if key not in os.environ:
            raise ValueError(f"MCP environment variable {key} is not set")
        return os.environ[key]
    return re.sub(r"\$\{([^}]+)\}", replace, value)


def config_sources(home: Path | None = None, project: Path | None = None) -> list[str]:
    home, project = home or Path.home(), project or Path.cwd()
    candidates = [home / "Library/Application Support/Claude/claude_desktop_config.json",
                  home / ".cursor/mcp.json", home / ".gemini/settings.json", home / ".claude.json",
                  project / ".mcp.json", project / ".cursor/mcp.json", project / ".vscode/mcp.json",
                  home / ".config/opencode/opencode.json", home / ".codex/config.toml"]
    found = []
    for p in candidates:
        try:
            if p.is_file():
                found.append(str(p))
        except OSError:
            continue
    return found


def _json(value):
    return value.model_dump(mode="json", by_alias=True, exclude_none=True) if hasattr(value, "model_dump") else value


def tool_name(server: str, name: str) -> str:
    base = re.sub(r"[^a-zA-Z0-9_-]", "_", f"mcp__{server}__{name}")
    return base if len(base) <= 64 else base[:53] + "_" + hashlib.sha256(base.encode()).hexdigest()[:10]


@asynccontextmanager
async def _http_transport(spec):
    import httpx2
    from mcp.client.streamable_http import streamable_http_client
    from mcp.client.sse import sse_client
    headers = {k: _expand(str(v)) for k, v in spec.get("headers", {}).items()}
    if spec.get("type") == "sse":
        async with sse_client(_expand(spec["url"]), headers=headers) as streams:
            yield streams
    else:
        async with httpx2.AsyncClient(headers=headers, timeout=float(spec.get("timeout", 60))) as http:
            async with streamable_http_client(_expand(spec["url"]), http_client=http) as streams:
                yield streams


class Connection:
    def __init__(self, manager, name: str, spec):
        self.manager, self.name, self.spec = manager, name, spec
        self.commands: asyncio.Queue | None = None
        self.info: dict = {}
        self.tools: list[dict] = []
        self.enabled: set[str] = set()
        self.future: cf.Future | None = None
        self.ready: cf.Future = cf.Future()
        self.closed = threading.Event()

    async def worker(self):
        from mcp import Client
        from mcp.client.stdio import StdioServerParameters
        spec = self.spec
        if not isinstance(spec, dict):  # in-process SDK server (tests / programmatic use)
            target = spec
        elif spec.get("command"):
            target = StdioServerParameters(command=_expand(spec["command"]), args=[_expand(a) for a in spec.get("args", [])],
                      cwd=spec.get("cwd"), env={k: _expand(str(v)) for k, v in spec.get("env", {}).items()})
        else:
            target = _http_transport(spec)
        timeout = float(spec.get("timeout", 60)) if isinstance(spec, dict) else 60
        try:
            mode = spec.get("protocol", "auto") if isinstance(spec, dict) else "auto"
            async with Client(target, read_timeout_seconds=timeout, mode=mode) as client:
                self.commands = asyncio.Queue()
                self.info = {"protocol": client.protocol_version, "server": _json(client.server_info),
                             "capabilities": _json(client.server_capabilities)}
                self.tools = await self._list(client, "list_tools", "tools")
                self.ready.set_result(self.info)
                while True:
                    item = await self.commands.get()
                    if item is None:
                        break
                    method, args, result = item
                    if result.cancelled():
                        continue
                    try:
                        if method in ("list_tools", "list_resources", "list_prompts", "list_resource_templates"):
                            key = {"list_tools": "tools", "list_resources": "resources", "list_prompts": "prompts",
                                   "list_resource_templates": "resource_templates"}[method]
                            value = await asyncio.wait_for(self._list(client, method, key), timeout)
                            if method == "list_tools":
                                self.tools = value
                        else:
                            value = await asyncio.wait_for(getattr(client, method)(**args), timeout)
                            value = _json(value)
                        if not result.done():
                            result.set_result(value)
                    except Exception as e:
                        if not result.done():
                            result.set_exception(e)
        except BaseException as e:
            if not self.ready.done():
                self.ready.set_exception(e)
            raise
        finally:
            REGISTRY.replace("mcp:" + self.name, [])
            self.enabled.clear()
            if self.commands:
                while not self.commands.empty():
                    item = self.commands.get_nowait()
                    if item is not None and not item[2].done():
                        item[2].set_exception(ConnectionError("MCP connection closed"))
            self.closed.set()

    @staticmethod
    async def _list(client, method: str, key: str):
        out, cursor, seen = [], None, set()
        while True:
            page = await getattr(client, method)(cursor=cursor, cache_mode="refresh")
            out.extend(_json(v) for v in getattr(page, key))
            cursor = page.next_cursor
            if not cursor:
                return out
            if cursor in seen:
                raise ValueError("MCP server returned a repeated pagination cursor")
            seen.add(cursor)

    def request(self, method: str, **arguments):
        if self.future is None or self.future.done() or self.commands is None:
            raise ConnectionError("MCP server is not connected")
        result = cf.Future()
        self.manager.loop.call_soon_threadsafe(self.commands.put_nowait, (method, arguments, result))
        timeout = float(self.spec.get("timeout", 60)) if isinstance(self.spec, dict) else 60
        try:
            return result.result(timeout=timeout + 5)
        except cf.TimeoutError:
            result.cancel()
            raise TimeoutError("MCP request timed out") from None

    def enable(self, names: list[str]):
        known = {t["name"]: t for t in self.tools}
        if set(names) - known.keys():
            raise ValueError("Choose tools from the connected server's catalog")
        registrations = []
        for n in names:
            t = known[n]
            schema = {"type": "function", "function": {"name": tool_name(self.name, n),
                      "description": t.get("description", n), "parameters": t.get("inputSchema", {"type": "object"})}}
            registrations.append(Tool(schema, lambda a, n=n: self.request("call_tool", name=n, arguments=a),
                                      "mcp:" + self.name))
        REGISTRY.replace("mcp:" + self.name, registrations)
        self.enabled = set(names)


class Manager:
    def __init__(self):
        self.loop: asyncio.AbstractEventLoop | None = None
        self.thread: threading.Thread | None = None
        self.connections: dict[str, Connection] = {}
        self._lock = threading.RLock()

    def _start(self):
        if self.thread is None:
            self.loop = asyncio.new_event_loop()
            self.thread = threading.Thread(target=self.loop.run_forever, daemon=True, name="bistro-mcp")
            self.thread.start()

    def connect(self, name: str, spec=None) -> Connection:
        with self._lock:
            self._start()
            self.disconnect(name)
            conn = Connection(self, name, spec if spec is not None else configs()[name])
            self.connections[name] = conn
            conn.future = asyncio.run_coroutine_threadsafe(conn.worker(), self.loop)
            def ready_on_error(future):
                if not conn.ready.done():
                    try:
                        future.result()
                    except BaseException as e:
                        conn.ready.set_exception(e)
            conn.future.add_done_callback(ready_on_error)
            try:
                conn.ready.result(timeout=30)
                if isinstance(conn.spec, dict):
                    saved = conn.spec.get("enabled_tools", [])
                    conn.enable([n for n in saved if n in {t["name"] for t in conn.tools}])
            except BaseException:
                self.disconnect(name)
                raise
            return conn

    def disconnect(self, name: str):
        with self._lock:
            conn = self.connections.pop(name, None)
            if conn is None:
                return
            REGISTRY.replace("mcp:" + name, [])
            if conn.commands is not None:
                self.loop.call_soon_threadsafe(conn.commands.put_nowait, None)
            elif conn.future:
                conn.future.cancel()
            if conn.future:
                try:
                    conn.future.result(timeout=8)
                except (Exception, cf.CancelledError):
                    conn.future.cancel()
                    conn.closed.wait(timeout=3)

    def close(self):
        for name in list(self.connections):
            self.disconnect(name)
        if self.thread is not None:
            self.loop.call_soon_threadsafe(self.loop.stop)
            self.thread.join(timeout=2)
            if not self.thread.is_alive():
                self.loop.close()
                self.loop = None
            self.thread = None


MANAGER = Manager()
atexit.register(MANAGER.close)


def import_file(path: str | Path) -> dict:
    p = Path(path).expanduser()
    if p.suffix == ".toml":
        import tomllib
        data = tomllib.loads(p.read_text(encoding="utf-8"))
    else:
        data = json.loads(p.read_text(encoding="utf-8"))
    return save_config({"mcpServers": {**configs(), **parse_config(data)}})


def create_server(names: list[str] | None = None):
    """A custom server exposing chosen built-ins/skill tools, with the SDK's modern and legacy transports."""
    from mcp.server import MCPServer
    from mcp import types
    from . import skills
    from .tools import BUILTINS
    from jsonschema import Draft202012Validator
    skills.install_tools()
    registry = {n: Tool(schema, lambda a, fn=fn: fn(**a), "builtin") for n, (schema, fn) in BUILTINS.items()}
    registry.update({t.schema["function"]["name"]: t for t in REGISTRY.snapshot() if t.source == "skills"})
    names = list(registry) if names is None else names
    if set(names) - registry.keys():
        raise ValueError("Custom MCP server contains an unavailable tool binding")
    chosen = {n: registry[n] for n in names}

    class BistroMCP(MCPServer):
        async def list_tools(self):
            return [types.Tool(name=n, description=t.schema["function"].get("description", ""),
                               input_schema=t.schema["function"].get("parameters", {"type": "object"}))
                    for n, t in chosen.items()]

        async def call_tool(self, name: str, arguments: dict, context=None):
            try:
                t = chosen[name]
                Draft202012Validator(t.schema["function"].get("parameters", {})).validate(arguments)
                value = await asyncio.to_thread(t.call, arguments)
                value = value if isinstance(value, dict) else {"result": value}
                return types.CallToolResult(content=[types.TextContent(type="text", text=json.dumps(value, default=str))],
                                            structured_content=value)
            except Exception as e:
                return types.CallToolResult(content=[types.TextContent(type="text", text=f"{type(e).__name__}: {e}")],
                                            is_error=True)

    server = BistroMCP("SLM Bistro", version="2.1.0", instructions="Selected Bistro tools, skills and resources.")

    @server.resource("bistro://skills")
    def skill_catalog() -> str:
        return json.dumps([{"id": s.id, "name": s.name, "description": s.description} for s in skills.selected()])

    @server.prompt()
    def selected_skills() -> str:
        """Instructions from the skills selected in Bistro."""
        return skills.instructions() or "No skills selected."

    return server


def main(argv=None):
    import argparse
    import contextlib
    import sys
    p = argparse.ArgumentParser(description="Serve selected Bistro tools as an MCP server")
    p.add_argument("--transport", choices=["stdio", "streamable-http"], default="stdio")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8001)
    p.add_argument("--tools", nargs="*")
    opts = p.parse_args(argv)
    # Bistro's initialization diagnostics belong on stderr; stdout is JSON-RPC framing in stdio mode.
    with contextlib.redirect_stdout(sys.stderr):
        server = create_server(opts.tools)
    if opts.transport == "stdio":
        server.run("stdio")
    else:
        if opts.host not in ("localhost", "127.0.0.1", "::1"):
            p.error("Standalone MCP binds locally; configure an authenticated reverse proxy for remote clients")
        server.run("streamable-http", host=opts.host, port=opts.port)


if __name__ == "__main__":
    main()
