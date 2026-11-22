"""No model downloads. Exercise real skill files, scripts, and MCP transports/lifecycle."""
from __future__ import annotations

import json
import os
import sys
import socket
import threading
import time
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from bistro_local import skills, statefiles
from bistro_local.extensions import REGISTRY
from bistro_local import mcp_runtime as MCP


class SkillsTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.base = Path(self.temp.name)
        self.settings = patch.object(skills.paths, "SETTINGS_DIR", self.base / "state")
        self.settings.start()
        self.lib = patch.object(skills, "library", lambda: self.base / "library")
        self.lib.start()

    def tearDown(self):
        REGISTRY.replace("skills", [])
        self.settings.stop()
        self.lib.stop()
        self.temp.cleanup()

    def make(self):
        return skills.compose("sample-skill", "A test skill", "Use the helper for a precise result.",
                              {"references/guide.txt": "one resource", "scripts/echo.py":
                               "import sys\nprint('arguments:', repr(sys.argv[1:]))\n"})

    def test_discovery_selection_and_literal_script_arguments(self):
        s = self.make()
        alias = self.base / "alias"
        alias.symlink_to(Path(s.path).parent, target_is_directory=True)
        self.assertEqual(len(skills.discover([self.base / "library", alias])), 1)
        skills.select([s.path], scripts=True)
        self.assertIn("Use the helper", skills.instructions())
        self.assertEqual(skills.read_resource(s.id, "references/guide.txt"), "one resource")
        result = skills.run_script(s.id, "scripts/echo.py", ["$(touch /tmp/bistro-no)", "a b"])
        self.assertEqual(result["exit_code"], 0)
        self.assertIn("$(touch /tmp/bistro-no)", result["output"])
        self.assertEqual(REGISTRY.names() & {"skill_resource", "skill_script"}, {"skill_resource", "skill_script"})
        skills.select([], scripts=False)
        self.assertNotIn("skill_script", REGISTRY.names())

    def test_resource_boundaries_and_composer_revision(self):
        s = self.make()
        skills.select([s.path])
        with self.assertRaises(ValueError):
            skills.read_resource(s.id, "../outside")
        outside = self.base / "outside.txt"
        outside.write_text("private")
        (Path(s.path).parent / "outside-link").symlink_to(outside)
        with self.assertRaises(ValueError):
            skills.read_resource(s.id, "outside-link")
        with self.assertRaises(FileExistsError):
            skills.compose(s.name, s.description, "changed")
        skills.compose(s.name, s.description, "changed", overwrite=True)
        self.assertIn("Use the helper", Path(s.path + ".previous").read_text())
        with self.assertRaises(ValueError):
            skills.compose("escape", "escape", "body", {"../out": "bad"})

    def test_schema_validation_and_script_timeout(self):
        s = self.make()
        skills.select([s.path], scripts=True)
        with self.assertRaises(Exception):
            REGISTRY.call("skill_resource", {"skill": s.id, "path": 1})
        (Path(s.path).parent / "scripts/wait.py").write_text("import time\ntime.sleep(20)")
        result = skills.run_script(s.id, "scripts/wait.py", timeout=1)
        self.assertTrue(result["timeout"])
        self.assertNotEqual(result["exit_code"], 0)

    def test_config_variants_do_not_connect(self):
        for config in ({"mcpServers": {"x": {"command": "python", "args": ["a.py"]}}},
                       {"mcp_servers": {"x": {"url": "http://localhost:8001/mcp"}}},
                       {"mcp": {"servers": {"x": {"command": ["python", "a.py"]}}}}):
            parsed = MCP.parse_config(config)
            self.assertIn("x", parsed)
        self.assertFalse(MCP.MANAGER.connections)


class MCPTests(unittest.TestCase):
    def setUp(self):
        self.manager = MCP.Manager()

    def tearDown(self):
        self.manager.close()

    def test_modern_inprocess_tools_resources_prompts(self):
        from mcp.server import MCPServer
        server = MCPServer("fixture", version="1")
        @server.tool()
        def add(a: int, b: int) -> int:
            return a + b
        @server.resource("fixture://readme")
        def readme() -> str:
            return "a resource"
        @server.prompt()
        def describe(subject: str) -> str:
            return f"Describe {subject}"
        conn = self.manager.connect("fixture", server)
        self.assertEqual(conn.info["protocol"], "2026-07-28")
        self.assertEqual(conn.request("call_tool", name="add", arguments={"a": 2, "b": 3})["structuredContent"], {"result": 5})
        conn.enable(["add"])
        name = MCP.tool_name("fixture", "add")
        self.assertIn("5", REGISTRY.call(name, {"a": 2, "b": 3}))
        self.assertIn("fixture://readme", str(conn.request("list_resources")))
        self.assertIn("a resource", str(conn.request("read_resource", uri="fixture://readme")))
        self.assertIn("Describe test", str(conn.request("get_prompt", name="describe", arguments={"subject": "test"})))
        self.manager.disconnect("fixture")
        self.assertNotIn(name, REGISTRY.names())
        with self.assertRaises(ConnectionError):
            conn.request("call_tool", name="add", arguments={"a": 1, "b": 1})

    def test_real_stdio_subprocess_and_cleanup(self):
        with tempfile.TemporaryDirectory() as tmp:
            f = Path(tmp) / "server.py"
            f.write_text("from mcp.server import MCPServer\n"
                         "s = MCPServer('stdio-fixture')\n"
                         "@s.tool()\ndef echo(text: str) -> str:\n    return text\n"
                         "s.run()\n")
            conn = self.manager.connect("stdio", {"command": sys.executable, "args": [str(f)]})
            self.assertEqual(conn.info["protocol"], "2026-07-28")
            self.assertIn("round trip", str(conn.request("call_tool", name="echo", arguments={"text": "round trip"})))
            self.manager.disconnect("stdio")
            self.assertTrue(conn.future.done())

    def test_http_transport_current_spec_and_legacy(self):
        from mcp.server import MCPServer
        import uvicorn
        import httpx
        server = MCPServer("http-fixture")
        @server.tool()
        def double(value: int) -> int:
            return value * 2
        sock = socket.socket()
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
        app = server.streamable_http_app()
        runner = uvicorn.Server(uvicorn.Config(app, log_level="error"))
        thread = threading.Thread(target=runner.run, kwargs={"sockets": [sock]}, daemon=True)
        thread.start()
        try:
            deadline = time.monotonic() + 5
            while not runner.started and time.monotonic() < deadline:
                time.sleep(0.02)
            self.assertTrue(runner.started)
            url = f"http://127.0.0.1:{port}/mcp"
            conn = self.manager.connect("http", {"url": url})
            self.assertEqual(conn.info["protocol"], "2026-07-28")
            self.assertIn("14", str(conn.request("call_tool", name="double", arguments={"value": 7})))
            self.manager.disconnect("http")
            conn = self.manager.connect("legacy", {"url": url, "protocol": "legacy"})
            self.assertEqual(conn.info["protocol"], "2025-11-25")
            self.assertIn("6", str(conn.request("call_tool", name="double", arguments={"value": 3})))
            self.manager.disconnect("legacy")
            body = {"jsonrpc": "2.0", "id": 1, "method": "server/discover", "params": {"_meta": {
                "io.modelcontextprotocol/protocolVersion": "2026-07-28",
                "io.modelcontextprotocol/clientInfo": {"name": "Bistro-test", "version": "1"},
                "io.modelcontextprotocol/clientCapabilities": {}}}}
            headers = {"MCP-Protocol-Version": "2026-07-28", "Mcp-Method": "server/discover",
                       "Accept": "application/json, text/event-stream"}
            r = httpx.post(url, json=body, headers=headers)
            self.assertEqual(r.status_code, 200, r.text)
            self.assertIn("supportedVersions", r.text)
            headers["MCP-Protocol-Version"] = "1900-01-01"
            self.assertEqual(httpx.post(url, json=body, headers=headers).status_code, 400)
        finally:
            runner.should_exit = True
            thread.join(timeout=5)
            sock.close()
        self.assertFalse(thread.is_alive())


if __name__ == "__main__":
    unittest.main()
