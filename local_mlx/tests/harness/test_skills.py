"""Tests for H6: MANAGER -> Skills host RPC, progressive agent skill context, and script permissions."""
from __future__ import annotations

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from bistro_local import skills as SK
from bistro_local.extensions import REGISTRY
from bistro_local.harness import skills_rpc as SR
from bistro_local.harness.loop import AgentLoop, EngineAdapter
from bistro_local.harness.sessions import SessionStore
from bistro_local.rpc import Ctx, RpcError


class SkillsH6Tests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.base = Path(self.tmp.name)
        self.settings_dir = self.base / "settings"
        self.lib_dir = self.base / "personal_skills"
        self.project_dir = self.base / "attached_project"
        self.project_dir.mkdir(parents=True)
        self.patches = [
            patch.object(SK.paths, "SETTINGS_DIR", self.settings_dir),
            patch.object(SK, "library", lambda: self.lib_dir),
            patch.object(SK, "_attached_project_folders", lambda: [self.project_dir]),
            patch.object(Path, "home", classmethod(lambda cls: self.base)),
        ]
        for p in self.patches:
            p.start()
        SR._UI_SCRIPT_ALLOWS.clear()
        REGISTRY.replace("skills", [])

    def tearDown(self):
        REGISTRY.replace("skills", [])
        SR._UI_SCRIPT_ALLOWS.clear()
        for p in reversed(self.patches):
            p.stop()
        self.tmp.cleanup()

    def test_host_module_has_zero_heavy_imports(self):
        code = (
            "import sys; "
            "import bistro_local.harness.skills_rpc; "
            "bad = [m for m in ('torch', 'mlx', 'transformers', 'scipy') if m in sys.modules]; "
            "assert not bad, f'heavy imports loaded on host: {bad}'"
        )
        res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
        self.assertEqual(res.returncode, 0, res.stderr)

    def test_discovery_search_immediate_toggle_and_persistence(self):
        # Create one personal skill, one attached-project skill, and one invalid skill.
        personal = SK.compose(
            "sql-helper", "Write fast SQLite queries with FTS5.",
            "Always use WAL mode and trigram tokenizers.",
            {"references/fts.txt": "CREATE VIRTUAL TABLE ...", "scripts/check.py": "import sys; print('OK', sys.argv[1:])\n"},
        )
        proj_skill_dir = self.project_dir / ".agents" / "skills" / "proj-linter"
        proj_skill_dir.mkdir(parents=True)
        (proj_skill_dir / "SKILL.md").write_text(
            "---\nname: proj-linter\ndescription: Lint project configs.\n---\n\nRun checks before commit.\n",
            encoding="utf-8",
        )
        bad_dir = self.lib_dir / "broken-skill"
        bad_dir.mkdir(parents=True)
        (bad_dir / "SKILL.md").write_text("# Missing frontmatter\nNo description here.\n", encoding="utf-8")

        listing = SR.skills_list()
        by_name = {r["name"]: r for r in listing["skills"]}
        self.assertIn("threejs-scene", by_name)
        self.assertEqual(by_name["threejs-scene"]["location"], "Bundled")
        self.assertIn("sql-helper", by_name)
        self.assertEqual(by_name["sql-helper"]["location"], "Personal")
        self.assertTrue(by_name["sql-helper"]["valid"])
        self.assertEqual(by_name["sql-helper"]["resources_count"], 1)
        self.assertEqual(by_name["sql-helper"]["scripts_count"], 1)
        self.assertIn("proj-linter", by_name)
        self.assertEqual(by_name["proj-linter"]["location"], "Project · attached_project")
        self.assertIn("broken-skill", by_name)
        self.assertFalse(by_name["broken-skill"]["valid"])

        # Search filters by name and description.
        q_res = SR.skills_list(query="FTS5")
        self.assertEqual([r["name"] for r in q_res["skills"]], ["sql-helper"])

        # Immediate on/off toggle persists to skills.json and updates extensions.REGISTRY (no Apply step).
        tog_on = SR.skills_toggle(personal.id, True)
        self.assertTrue(tog_on["enabled"])
        self.assertIn("read_skill", REGISTRY.names())
        self.assertIn("skill_resource", REGISTRY.names())
        self.assertNotIn("skill_script", REGISTRY.names())

        # Invalid skill cannot be enabled.
        with self.assertRaises(RpcError):
            SR.skills_toggle(by_name["broken-skill"]["id"], True)

        # Turn off immediately removes skill tools from REGISTRY.
        tog_off = SR.skills_toggle(personal.id, False)
        self.assertFalse(tog_off["enabled"])
        self.assertNotIn("read_skill", REGISTRY.names())

    def test_read_any_skill_and_resource_in_place_with_containment(self):
        s = SK.compose(
            "inspect-me", "Inspectable before enabling.", "## Instructions\nRead the reference.",
            {"docs/guide.md": "Guide contents"},
        )
        # Can read even while disabled!
        detail = SR.skills_read(s.id)
        self.assertFalse(detail["skill"]["enabled"])
        self.assertIn("Read the reference.", detail["body"])
        self.assertEqual([f["path"] for f in detail["files"]], ["docs/guide.md"])

        res = SR.skills_read_resource(s.id, "docs/guide.md")
        self.assertEqual(res["content"], "Guide contents")

        with self.assertRaises(RpcError):
            SR.skills_read_resource(s.id, "../../etc/passwd")

    def test_create_skill_from_plain_fields(self):
        created = SR.skills_create(
            name="My Custom Helper",
            description="Helps organize markdown notes.",
            instructions="Keep headings short and structured.",
            enable=True,
        )
        sk = created["skill"]
        self.assertEqual(sk["name"], "my-custom-helper")
        self.assertTrue(sk["valid"])
        self.assertTrue(sk["enabled"])
        self.assertTrue(Path(sk["path"]).is_file())
        raw = Path(sk["path"]).read_text(encoding="utf-8")
        self.assertTrue(raw.startswith("---\nname: my-custom-helper\n"))
        self.assertIn("Keep headings short", raw)

    def test_script_requires_toggle_and_uses_tool_permission_path(self):
        s = SK.compose(
            "runner-skill", "Has a helper script.", "Use scripts/echo.py.",
            {"scripts/echo.py": "import sys; print('RAN:' + '|'.join(sys.argv[1:]))\n"},
        )
        # Blocked while "Allow script calls" is off.
        with self.assertRaises(RpcError):
            SR.skills_run_script(s.id, "scripts/echo.py", ["hello"])

        SR.skills_set_scripts(True)

        # Denied via ctx.ask -> does NOT run!
        asks = []
        deny_ctx = Ctx(asker=lambda req: (asks.append(req) or False, False))
        denied = SR.skills_run_script(s.id, "scripts/echo.py", ["hello"], ctx=deny_ctx)
        self.assertFalse(denied["allowed"])
        self.assertEqual(len(asks), 1)
        self.assertEqual(asks[0]["tool"], "skill_script")

        # Allowed once via ctx.ask -> executes with literal argv.
        allow_ctx = Ctx(asker=lambda req: (asks.append(req) or True, False))
        ran = SR.skills_run_script(s.id, "scripts/echo.py", ["--flag", "a b"], ctx=allow_ctx)
        self.assertTrue(ran["allowed"])
        self.assertEqual(ran["exit_code"], 0)
        self.assertIn("RAN:--flag|a b", ran["output"])

        # Turning script calls back off blocks again immediately.
        SR.skills_set_scripts(False)
        with self.assertRaises(RpcError):
            SR.skills_run_script(s.id, "scripts/echo.py", ["hello"], ctx=allow_ctx)

    def test_agent_loop_sees_enabled_skills_and_reads_on_demand(self):
        s = SK.compose(
            "three-demo", "Build a compact 3D scene.", "SECRET_BODY_LINE: Use BoxGeometry only.",
            {"notes/palette.txt": "vermilion=#c1272d"},
        )
        SR.skills_toggle(s.id, True)
        # Simulate fresh worker process where REGISTRY was empty before the turn.
        REGISTRY.replace("skills", [])

        seen_prompts: list[list[dict]] = []
        seen_tool_names: list[list[str]] = []

        class _Done:
            finish = "stop"
            prompt_tokens = 30
            completion_tokens = 12
            tps = 50.0
            ttft = 0.01

        def fake_stream(messages, gen_settings, *, tools=None, cancel=None):
            seen_prompts.append(list(messages))
            seen_tool_names.append([t["function"]["name"] for t in (tools or [])])
            if len(seen_prompts) == 1:
                call_txt = '<tool_call>{"name": "read_skill", "arguments": {"skill": "three-demo"}}</tool_call>'
                yield ("text", call_txt)
                yield ("done", _Done())
            else:
                yield ("text", "Using BoxGeometry only per the skill.")
                yield ("done", _Done())

        store = SessionStore(self.base / "sessions", self.base / "state.sqlite3")
        loop = AgentLoop(
            session_store=store,
            engine=EngineAdapter(stream_fn=fake_stream, context_window_fn=lambda: 8192),
        )
        events = list(loop.run_turn(session_id=None, message="Make a 3D box", settings={"cwd": str(self.project_dir)}))

        # Round 1 system prompt has name & description, NOT full body (progressive disclosure).
        sys_msg = seen_prompts[0][0]["content"]
        self.assertIn("three-demo", sys_msg)
        self.assertIn("Build a compact 3D scene.", sys_msg)
        self.assertNotIn("SECRET_BODY_LINE", sys_msg)
        self.assertIn("read_skill", seen_tool_names[0])
        self.assertIn("skill_resource", seen_tool_names[0])
        self.assertNotIn("skill_script", seen_tool_names[0])

        # Round 2 received the on-demand read_skill tool result containing the body and file list.
        tool_results = [e["result"] for e in events if e.get("type") == "tool_result"]
        self.assertEqual(len(tool_results), 1)
        self.assertFalse(tool_results[0]["is_error"])
        self.assertIn("SECRET_BODY_LINE: Use BoxGeometry only.", tool_results[0]["content"])
        self.assertIn("notes/palette.txt", tool_results[0]["content"])


if __name__ == "__main__":
    unittest.main()
