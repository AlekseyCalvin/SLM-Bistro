"""CPU-only tests for the Course-bound OpenRouter proxy agent."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import threading
import time
import types
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from bistro_local import agent_link, ops, paths, projects
from bistro_local.extensions import REGISTRY, Tool, function
from bistro_local.proxy_agent import core, runtime, server
from bistro_local.train import jobs as train_jobs


class ProxyAgentTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="bistro-proxy-test-")
        self.root = Path(self.tmp.name)
        self.patches = [
            patch.object(paths, "SETTINGS_DIR", self.root / "settings"),
            patch.object(paths, "SETTINGS_FILE", self.root / "settings" / "settings.json"),
            patch.object(paths, "ROOT", self.root / "data"),
            patch.object(paths, "ADAPTERS", self.root / "adapters"),
            patch.object(ops, "CONFIG", self.root / "ops.json"),
            patch.object(ops, "LOG", self.root / "ops.jsonl"),
            patch.object(train_jobs, "ROOT", self.root / "jobs"),
        ]
        for item in self.patches:
            item.start()
        projects.WORKING.clear()
        projects.CONTEXTS.clear()
        projects.PENDING.clear()
        projects.CHAT_GROUPS.clear()
        core.SESSIONS.items.clear()
        core.SESSIONS.last = None
        ops.set_config({"level": "operate", "max_seconds": 30, "folders": []})
        self.course = projects.create("Proxy test", str(self.root / "courses"), autosave=True)
        self.connection = {"id": "agent-test", "model": "vendor/model:free", "task": "Run the smoke test",
                           "deadline": time.monotonic() + 30, "output": "", "cancel": threading.Event()}

    def tearDown(self):
        ops.close()
        core.SESSIONS.items.clear()
        core.SESSIONS.last = None
        projects.WORKING.clear()
        for item in reversed(self.patches):
            item.stop()
        self.tmp.cleanup()

    def session(self):
        return core.SESSIONS.register(self.connection)

    def test_requires_explicit_recording_course(self):
        projects._registry(active="")
        with self.assertRaisesRegex(ValueError, "Select a Course"):
            self.session()
        projects.open_course(self.course["id"])
        projects.set_recording(False)
        with self.assertRaisesRegex(ValueError, "Resume recording"):
            self.session()

    def test_code_requires_staged_mutations_and_plain_sandbox(self):
        core.validate_code("import bistro\nbistro.level()")
        core.validate_code("import bistro as b\nb.level()")
        core.validate_code("import bistro\ndef inspect_module(x):\n return x.level()\ninspect_module(bistro)")
        core.validate_code("import bistro, json\njson.dumps(bistro.level())")
        for code in ("import bistro\nbistro.train({})", "import os", "import bistro\ngetattr(bistro, 'train')",
                     "import bistro\nbistro._FUNCS", "import bistro as b\nb.train({})", "import bistro\nx=bistro\nx.train({})",
                     "import bistro\ndef mutate(x):\n x.train({})\nmutate(bistro)",
                     "import bistro\nmodules=[bistro]\nmodules[0].stop('x')",
                     "import bistro\ndef mutate(x=bistro):\n x.action(1)\nmutate()"):
            with self.assertRaises(PermissionError):
                core.validate_code(code)

    def test_stage_records_course_without_running(self):
        session = self.session()
        staged = core.SESSIONS.stage(session, "Five steps", {"type": "op", "name": "scan_verse",
                                   "args": {"text": "hello world"}}, "Check the sandbox", ["lines"])
        self.assertEqual(staged["state"], "pending")
        self.assertEqual(session.state, "awaiting_approval")
        actions = [e["action"] for e in self.course["events"]]
        self.assertIn("Stage", actions)
        self.assertNotIn("Run", actions)
        self.assertEqual(len(staged["sha"]), 16)

    def test_exact_approval_executes_and_logs_real_result(self):
        session = self.session()
        called = []
        fake = lambda **kw: called.append(kw) or {"lines": []}
        staged = core.SESSIONS.stage(session, "Read", {"type": "op", "name": "scan_verse",
                                   "args": {"text": "hello world"}}, "Inspect", ["lines"])
        with patch.dict(ops._FUNCS, {"scan_verse": (fake, "observe", "def scan_verse(text: str) -> dict: ...")}):
            result = {}
            thread = threading.Thread(target=lambda: result.update(core.SESSIONS.execute(session, staged["id"])))
            thread.start()
            time.sleep(0.05)
            self.assertEqual(session.state, "awaiting_approval")
            core.SESSIONS.approve(session, staged["id"])
            thread.join(3)
            self.assertFalse(thread.is_alive())
        self.assertTrue(result["ok"])
        self.assertEqual(called, [{"text": "hello world"}])
        self.assertIn("Run", [e["action"] for e in self.course["events"]])

    def test_nested_job_status_is_tracked_by_real_id(self):
        session = self.session()
        staged = core.SESSIONS.stage(session, "Train", {"type": "op", "name": "train", "args": {"spec": {}}})
        core.SESSIONS.approve(session, staged["id"])
        with patch.dict(ops._FUNCS, {"train": (lambda **kw: {"job": {"id": "job-1", "state": "queued"}},
                                                "operate", "def train(spec: dict) -> dict: ...")}):
            self.assertTrue(core.SESSIONS.execute(session, staged["id"])["ok"])
        self.assertEqual(session.jobs, ["job-1"])
        with patch.object(train_jobs, "get", return_value={"status": {"state": "done"}}) as get:
            self.assertEqual(core.SESSIONS.wait(session, {"id": "job-1"}, 1)["state"], "done")
            get.assert_called_once_with("job-1", 0, limit=0)

    def test_athanor_job_kind_wait_and_stop_use_merge_stream(self):
        from bistro_local.merge import jobs as merge_jobs
        session = self.session()
        staged = core.SESSIONS.stage(session, "Edit", {"type": "op", "name": "athanor_start",
                                    "args": {"spec": {"kind": "edit", "name": "x", "base": "/work", "program": "norm scale 2"}}})
        core.SESSIONS.approve(session, staged["id"])
        with patch.dict(ops._FUNCS, {"athanor_start": (lambda **kw: {"job": "athanor-1"},
                                                       "operate", "def athanor_start(spec: dict) -> dict: ...")}):
            self.assertTrue(core.SESSIONS.execute(session, staged["id"])["ok"])
        self.assertEqual(session.job_kinds["athanor-1"], "athanor")
        host = str(self.root / "models" / "athanor" / "x")
        got = {"job": "athanor-1", "spec": {"kind": "edit"}, "state": "done", "running": False,
               "events": [{"kind": "artifact", "path": host}], "offset": 1}
        with patch.object(merge_jobs, "events", return_value=got), patch.object(train_jobs, "get") as train_get:
            result = core.SESSIONS.wait(session, "athanor-1", 1)
        train_get.assert_not_called()
        self.assertEqual(result["state"], "done")
        self.assertNotIn(str(self.root), json.dumps(result))
        with patch.object(merge_jobs, "stop", return_value={"running": False}) as merge_stop, \
                patch.object(train_jobs, "stop") as train_stop:
            stopped = core.SESSIONS.stop_jobs(session)
        merge_stop.assert_called_once_with("athanor-1")
        train_stop.assert_not_called()
        self.assertEqual(stopped[0]["kind"], "athanor")

    def test_host_paths_are_virtualized_or_redacted_everywhere(self):
        session = self.session()
        work, work2 = self.root / "work", self.root / "work2"
        work.mkdir()
        work2.mkdir()
        ops.set_config({"level": "operate", "folders": [{"path": str(work), "write": False},
                                                          {"path": str(work2), "write": False}]})
        artifact = self.root / "adapters" / "checkpoint-5"
        outside = self.root / "private" / "weights"
        value = core.safe({"path": str(artifact), "text": f"Artifact {artifact}; secret {outside}",
                           "nested": [{"path": str(outside)}]})
        self.assertEqual(value["path"], "/artifacts/checkpoint-5")
        self.assertEqual(core.safe("/work"), "/work")
        self.assertEqual(core.safe("/work2/athanor/example"), "/work2/athanor/example")
        self.assertIn("/artifacts/checkpoint-5", value["text"])
        self.assertNotIn(str(self.root), json.dumps(value))
        staged = core.SESSIONS.stage(session, "Read", {"type": "op", "name": "scan_verse",
                                    "args": {"text": f"path {outside}"}})
        self.assertNotIn(str(outside), json.dumps(staged))
        core.SESSIONS.reject(session, staged["id"])
        core.SESSIONS.report(session, f"Saved to {artifact}, not {outside}")
        self.assertNotIn(str(self.root), json.dumps(session.public()))
        self.assertNotIn(str(self.root), json.dumps(self.course["events"]))

    def test_extension_tool_call_is_staged_and_approved(self):
        session = self.session()
        called = []
        schema = function("mcp__test__write", "Write", {"value": {"type": "string"}}, ["value"])
        REGISTRY.replace("mcp:test", [Tool(schema, lambda a: called.append(a) or "written", "mcp:test")])
        result = {}
        def dispatch():
            name, value = runtime._dispatch(session, "mcp__test__write", {"value": "x"})
            result.update(name=name, value=value)
        try:
            thread = threading.Thread(target=dispatch)
            thread.start()
            deadline = time.monotonic() + 2
            while not session.actions and time.monotonic() < deadline:
                time.sleep(0.01)
            self.assertEqual(session.actions[-1].spec["type"], "tool")
            self.assertEqual(called, [])
            core.SESSIONS.approve(session, session.actions[-1].id)
            thread.join(3)
            self.assertFalse(thread.is_alive())
        finally:
            REGISTRY.replace("mcp:test", [])
        self.assertEqual(called, [{"value": "x"}])
        self.assertEqual(result["value"], "written")
        actions = [e["action"] for e in self.course["events"]]
        self.assertIn("Stage", actions)
        self.assertIn("Run", actions)

    def test_rejection_never_executes(self):
        session = self.session()
        fake = Mock(side_effect=AssertionError("must not run"))
        staged = core.SESSIONS.stage(session, "No", {"type": "op", "name": "train", "args": {"spec": {}}})
        core.SESSIONS.reject(session, staged["id"])
        with patch.dict(ops._FUNCS, {"train": (fake, "operate", "def train(spec: dict) -> dict: ...")}):
            result = core.SESSIONS.execute(session, staged["id"])
        self.assertEqual(result["status"], "rejected")
        fake.assert_not_called()

    def test_pause_releases_wait_and_resume_preserves_approval(self):
        session = self.session()
        fake = Mock(return_value={"ok": True})
        staged = core.SESSIONS.stage(session, "Wait", {"type": "op", "name": "train", "args": {"spec": {}}})
        result = {}
        with patch.dict(ops._FUNCS, {"train": (fake, "operate", "def train(spec: dict) -> dict: ...")}):
            thread = threading.Thread(target=lambda: result.update(core.SESSIONS.execute(session, staged["id"])))
            thread.start()
            time.sleep(0.05)
            core.SESSIONS.pause(session)
            thread.join(2)
            self.assertEqual(result["status"], "paused")
            core.SESSIONS.approve(session, staged["id"])
            self.assertEqual(core.SESSIONS.execute(session, staged["id"])["status"], "paused")
            core.SESSIONS.resume(session)
            self.assertTrue(core.SESSIONS.execute(session, staged["id"])["ok"])
        fake.assert_called_once()

    def test_live_permission_is_checked_again_at_execution(self):
        session = self.session()
        fake = Mock(side_effect=AssertionError("must not run"))
        staged = core.SESSIONS.stage(session, "Denied", {"type": "op", "name": "train", "args": {"spec": {}}})
        core.SESSIONS.approve(session, staged["id"])
        ops.set_config({"level": "observe"})
        with patch.dict(ops._FUNCS, {"train": (fake, "operate", "def train(spec: dict) -> dict: ...")}):
            result = core.SESSIONS.execute(session, staged["id"])
        self.assertFalse(result["ok"])
        self.assertIn("needs the 'operate' level", result["error"])
        fake.assert_not_called()

    def test_measurements_and_report_are_course_events_and_secret_safe(self):
        session = self.session()
        core.SESSIONS.record(session, "loss", 1.25, "nats", {"step": 5})
        fake_token = "hf_" + "example" * 4
        staged = core.SESSIONS.stage(session, "Secret", {"type": "op", "name": "scan_verse",
                                   "args": {"text": fake_token}})
        self.assertNotIn(fake_token, json.dumps(staged))
        core.SESSIONS.reject(session, staged["id"])
        core.SESSIONS.report(session, "Finished five steps.")
        self.assertEqual([e["action"] for e in self.course["events"]], ["Measurement", "Stage", "Report"])
        with self.assertRaises(ValueError):
            core.SESSIONS.record(session, "bad", float("nan"))

    def test_course_links_measurement_and_run_artifacts(self):
        session = self.session()
        core.SESSIONS.record(session, "artifact", "/artifacts/checkpoint-5", "path", {"job": "job-1"})
        self.assertIn({"path": "/artifacts/checkpoint-5", "kind": "reference"}, self.course["artifacts"])
        staged = core.SESSIONS.stage(session, "Read", {"type": "op", "name": "scan_verse",
                                    "args": {"text": "hello"}})
        core.SESSIONS.approve(session, staged["id"])
        with patch.dict(ops._FUNCS, {"scan_verse": (lambda **kw: {"path": "/artifacts/result.json"},
                                                    "observe", "def scan_verse(text: str) -> dict: ...")}):
            self.assertTrue(core.SESSIONS.execute(session, staged["id"])["ok"])
        self.assertIn({"path": "/artifacts/result.json", "kind": "reference"}, self.course["artifacts"])

    def test_topic_publishes_only_changed_state(self):
        from bistro_local.lean import state
        with patch.object(state, "publish") as publish:
            session = self.session()
            self.assertEqual(publish.call_count, 1)
            core.SESSIONS.publish(session)
            self.assertEqual(publish.call_count, 1)
            core.SESSIONS.append_output(session, "hello")
            self.assertEqual(publish.call_count, 2)

    def test_shared_openrouter_events_wrapper_owns_quota_refresh(self):
        from bistro_local import remote
        bundle = types.SimpleNamespace(name="vendor/model", provider="openrouter", meta={}, unsupported={})
        seen = {}
        def events(b, messages, req, schemas, cancel):
            seen.update(bundle=b, messages=messages, req=req, schemas=schemas, cancel=cancel)
            yield "ok", "", None, None
            yield "", "", {"index": 0, "id": "call-1", "name": "bistro_run", "arguments": "{}"}, None
            yield "", "", None, {"reasoning_details": [{"type": "reasoning.text", "text": "checking"}]}
        cancel = threading.Event()
        with patch.object(remote, "load", return_value=bundle), patch.object(remote, "_events", side_effect=events):
            reply = runtime.shared_complete("openrouter:vendor/model", [{"role": "user", "content": "x"}], [], cancel)
        self.assertIs(seen["bundle"], bundle)
        self.assertIs(seen["cancel"], cancel)
        self.assertEqual(seen["req"].reasoning, "auto")
        self.assertEqual(reply["tool_calls"][0]["id"], "call-1")
        self.assertEqual(reply["reasoning_details"][0]["text"], "checking")

    def test_selected_skill_and_mcp_tools_only(self):
        schema = function("read_skill", "Read", {"skill": {"type": "string"}}, ["skill"])
        REGISTRY.replace("skills", [Tool(schema, lambda a: "ok", "skills")])
        REGISTRY.replace("mcp:test", [Tool(function("mcp__test__ping", "Ping", {}), lambda a: "pong", "mcp:test")])
        REGISTRY.replace("agent", [Tool(function("run_shell", "Shell", {}), lambda a: "no", "agent")])
        try:
            names = {t["function"]["name"] for t in runtime.tools()}
            self.assertIn("bistro_run", names)
            self.assertIn("read_skill", names)
            self.assertIn("mcp__test__ping", names)
            self.assertNotIn("run_shell", names)
        finally:
            REGISTRY.replace("skills", [])
            REGISTRY.replace("mcp:test", [])
            REGISTRY.replace("agent", [])

    def test_scripted_remote_loop_uses_real_monty_and_course_workflow(self):
        session = self.session()
        turn = 0

        def tool(reply_id, code):
            return {"content": "", "tool_calls": [{"id": reply_id, "function": {"name": "bistro_run",
                    "arguments": json.dumps({"code": code})}}]}

        def complete(messages, schemas):
            nonlocal turn
            turn += 1
            if turn == 1:
                return tool("c1", "import bistro; bistro.proxy_stage('Read text', {'type':'op','name':'scan_verse',"
                                   "'args':{'text':'hello world'}}, 'Smoke', ['lines'])")
            if session.actions and session.actions[-1].state == "pending":
                core.SESSIONS.approve(session, session.actions[-1].id)
            if turn == 2:
                return tool("c2", "import bistro; bistro.proxy_execute(" + repr(session.actions[-1].id) + ")")
            if turn == 3:
                return tool("c3", "import bistro; bistro.proxy_record('lines', 1, 'lines'); "
                                   "bistro.proxy_report('The smoke run finished.')")
            return {"content": "The smoke run finished."}

        runtime.run_connection(self.connection, complete=complete)
        self.assertEqual(session.state, "done", session.error or session.activity)
        actions = [e["action"] for e in self.course["events"]]
        for expected in ("Stage", "Run", "Measurement", "Report"):
            self.assertIn(expected, actions)
        self.assertEqual(session.measurements[-1].value, 1)
        self.assertIn("The smoke run finished.", session.output)

    def test_proxy_stop_after_stages_exact_stop_at_real_metric(self):
        session = self.session()
        got = {"status": {"state": "running"}, "events": [{"kind": "metric", "step": 2, "loss": 1.0}]}
        result = {}
        with patch.object(train_jobs, "get", return_value=got), \
                patch.dict(ops._FUNCS, {"stop": (lambda **kw: {"state": "stopped", "id": kw["id"]},
                                                  "operate", "def stop(id: str) -> dict: ...")}):
            thread = threading.Thread(target=lambda: result.update(ops.run(
                "import bistro; bistro.proxy_stop_after('job-x', 2, 1)", self.connection["id"])))
            thread.start()
            deadline = time.monotonic() + 2
            while not session.actions and time.monotonic() < deadline:
                time.sleep(0.01)
            self.assertEqual(session.actions[-1].spec["name"], "stop")
            core.SESSIONS.approve(session, session.actions[-1].id)
            thread.join(3)
            self.assertFalse(thread.is_alive())
        self.assertTrue(result["ok"], result)
        self.assertEqual(session.actions[-1].state, "done")

    def test_report_requires_every_declared_completed_step(self):
        self.connection["required_steps"] = ["train", "eval"]
        session = self.session()
        with self.assertRaisesRegex(ValueError, "eval"):
            core.SESSIONS.report(session, "Too early", ["train"])
        core.SESSIONS.report(session, "Both finished", ["train", "eval"])
        self.assertEqual(session.completed_steps, ["train", "eval"])

    def test_report_requires_real_action_and_measurement_evidence(self):
        self.connection["required_steps"] = ["train"]
        self.connection["requirements"] = {"train": {"ops": [{"name": "train"}], "measurements": ["loss"]}}
        session = self.session()
        with self.assertRaisesRegex(ValueError, "no real action/measurement evidence"):
            core.SESSIONS.report(session, "Claimed only", ["train"])
        staged = core.SESSIONS.stage(session, "Train", {"type": "op", "name": "train", "args": {"spec": {}}})
        core.SESSIONS.approve(session, staged["id"])
        with patch.dict(ops._FUNCS, {"train": (lambda **kw: {"ok": True}, "operate", "def train(spec: dict) -> dict: ...")}):
            self.assertTrue(core.SESSIONS.execute(session, staged["id"])["ok"])
        with self.assertRaisesRegex(ValueError, "no real action/measurement evidence"):
            core.SESSIONS.report(session, "Action only", ["train"])
        core.SESSIONS.record(session, "loss", 1.0, "nats", {"job": "job-1"})
        core.SESSIONS.report(session, "Evidence complete", ["train"])
        self.assertTrue(session.reported)
        with self.assertRaises(PermissionError):
            core.SESSIONS.stage(session, "Late", {"type": "op", "name": "scan_verse", "args": {"text": "x"}})

    def test_plain_final_message_does_not_finish_without_proxy_report(self):
        session = self.session()
        turn = 0
        def complete(messages, schemas):
            nonlocal turn
            turn += 1
            if turn == 1:
                return {"content": "This is not the required report."}
            if turn == 2:
                return {"content": "", "tool_calls": [{"id": "report", "function": {"name": "bistro_run",
                        "arguments": json.dumps({"code": "import bistro; bistro.proxy_report('All requested work is terminal.')"})}}]}
            return {"content": "Finished."}
        runtime.run_connection(self.connection, complete=complete)
        self.assertEqual(session.state, "done", session.error)
        self.assertIn("Report", [e["action"] for e in self.course["events"]])
        self.assertGreaterEqual(turn, 3)

    def test_proxy_ops_are_discoverable_and_sandboxed(self):
        for name in ("find_action", "proxy_status", "proxy_stage_action", "proxy_stage", "proxy_execute", "proxy_wait",
                     "proxy_stop_after", "proxy_record", "proxy_report"):
            self.assertIn(name, ops._FUNCS)
            self.assertIn(name, ops.describe()["functions"])
        got = ops.run("import bistro; bistro.proxy_status()", "missing")
        self.assertFalse(got["ok"])
        self.assertIn("No OpenRouter proxy session", got["error"])

    def test_page_controls_are_redacted_and_stop_jobs_is_explicit(self):
        session = self.session()
        staged = core.SESSIONS.stage(session, "Read", {"type": "op", "name": "scan_verse", "args": {"text": "x"}})
        self.assertEqual(server._api({}, {"op": "status", "id": session.id})["session"]["id"], session.id)
        self.assertEqual(server._api({}, {"op": "approve", "id": session.id, "action_id": staged["id"]})["action"]["state"], "approved")
        with patch.object(agent_link, "stop", return_value={"stopped_jobs": []}) as stop:
            server._api({}, {"op": "stop", "id": session.id, "stop_jobs": False})
            stop.assert_called_once_with(session.id, False)
        self.assertEqual(session.state, "stopped")

    def test_page_actions_use_saved_signin_and_map_mounted_model_paths(self):
        model = self.root / "grant" / "model"
        model.mkdir(parents=True)
        ops.set_config({"level": "operate", "folders": [{"path": str(self.root / "grant"), "write": False}]})
        schema = {"modules": [], "comps": {
            "1": {"t": "button", "p": {"label": "Probe"}},
            "2": {"t": "textbox", "p": {"type": "password", "label": "HF Token", "value": "do-not-use"}},
            "3": {"t": "textbox", "p": {"label": "Model repo", "value": ""}},
            "4": {"t": "number", "p": {"label": "Context Tokens", "value": 32}},
        }, "deps": [{"id": 7, "n": "on_probe", "in": [2, 3, 4], "out": [], "tg": [[1, "click"]], "back": True}]}
        seen = []
        host = types.SimpleNamespace(STATE={"ready": True, "runner": types.SimpleNamespace(values={"desk": {}})},
                                     page_schema=lambda: json.dumps(schema),
                                     run_stream=lambda req: seen.append(req["values"]) or iter([]))
        with patch.object(agent_link, "_HOST", host):
            agent_link.action(7, {3: "/work/model", 4: 64})
            self.assertEqual(seen, [["", str(model.resolve()), 64]])
            with self.assertRaises(PermissionError):
                agent_link.action(7, {2: "secret"})

    def test_approved_supplied_page_inputs_override_changed_defaults(self):
        session = self.session()
        schema = {"modules": [{"key": "demo", "title": "Demo", "items": [1, 2, 5]}], "comps": {
            "1": {"t": "button", "p": {"label": "Probe"}},
            "2": {"t": "textbox", "p": {"label": "Prompt", "value": "original"}},
            "5": {"t": "number", "p": {"label": "Activation Tokens", "value": 1024}},
            "6": {"t": "textbox", "p": {"type": "password", "label": "HF Token", "value": "do-not-use"}},
        }, "deps": [{"id": 7, "n": "on_probe", "in": [2, 5, 6], "out": [], "tg": [[1, "click"]], "back": True}]}
        seen = []
        host = types.SimpleNamespace(STATE={"ready": True, "runner": types.SimpleNamespace(values={"desk": {}})},
                                     ROUTES={}, page_schema=lambda: json.dumps(schema),
                                     run_stream=lambda req: seen.append(req["values"]) or iter([]))
        with patch.object(agent_link, "_HOST", host):
            staged = core.SESSIONS.stage(session, "Probe", {"type": "action", "action_id": 7,
                                                            "inputs": {"2": "bound"}})
            self.assertEqual(staged["action"]["supplied"], [2])
            core.SESSIONS.approve(session, staged["id"])
            host.STATE["runner"].values["desk"]["2"] = "changed after approval"
            result = core.SESSIONS.execute(session, staged["id"])
        self.assertTrue(result["ok"], result)
        self.assertEqual(seen, [["bound", 1024, ""]])

    def test_page_action_module_uses_callback_target_not_shared_credentials(self):
        schema = {"modules": [{"key": "bistro", "title": "Bistro", "items": [1, 2, 9]},
                              {"key": "sae", "title": "SAE", "items": [1, 3, 9]}], "comps": {
            "1": {"t": "textbox", "p": {"label": "Shared", "value": ""}},
            "2": {"t": "button", "p": {"label": "Load", "value": "Load"}},
            "3": {"t": "button", "p": {"label": "Train", "value": "Train"}},
            "9": {"t": "textbox", "p": {"type": "password", "label": "HF Token", "value": "do-not-use"}},
        }, "deps": [{"id": 7, "n": "on_train", "in": [1, 9], "out": [], "tg": [[3, "click"]], "back": True}]}
        raw = json.dumps(schema)
        host = types.SimpleNamespace(STATE={"ready": True, "runner": types.SimpleNamespace(values={"desk": {}})},
                                     page_schema=lambda: raw)
        with patch.object(agent_link, "_HOST", host):
            staged = core.SESSIONS.stage(self.session(), "Train", {"type": "action", "action_id": 7, "inputs": {}})
        self.assertEqual(staged["action"]["module"], "sae")
        self.assertEqual(staged["action"]["inputs"]["9"], "")

    def test_page_action_approval_binds_resolved_inputs_and_schema(self):
        session = self.session()
        schema = {"modules": [{"key": "demo", "title": "Demo", "items": [1, 2, 5, 6]}], "comps": {
            "1": {"t": "button", "p": {"label": "Probe"}},
            "2": {"t": "textbox", "p": {"label": "Prompt", "value": "original"}},
            "5": {"t": "textbox", "p": {"type": "password", "label": "HF Token", "value": "do-not-use"}},
            "6": {"t": "number", "p": {"label": "Activation Tokens", "value": 1024}},
            "7": {"t": "textbox", "p": {"label": None, "value": None}},
        }, "deps": [{"id": 7, "n": "on_probe", "in": [2, 5, 6, 7], "out": [], "tg": [[1, "click"]], "back": True}]}
        seen = []
        host = types.SimpleNamespace(STATE={"ready": True, "runner": types.SimpleNamespace(values={"desk": {}})},
                                     ROUTES={}, page_schema=lambda: json.dumps(schema),
                                     run_stream=lambda req: seen.append(req["values"]) or iter([]))
        with patch.object(agent_link, "_HOST", host):
            found = ops.find_action("demo", "on_probe")
            self.assertEqual(found["action"]["id"], 7)
            self.assertEqual({c["label"] for c in found["controls"]}, {"Probe", "Prompt", "Activation Tokens", None})
            labeled = ops.run("import bistro; bistro.proxy_stage_action('demo','on_probe','Labeled',{'Prompt':'bound'})",
                              self.connection["id"])
            self.assertTrue(labeled["ok"], labeled)
            self.assertEqual(session.actions[-1].spec["inputs"], {"2": "bound", "5": "", "6": 1024, "7": None})
            core.SESSIONS.reject(session, session.actions[-1].id)
            staged = core.SESSIONS.stage(session, "Probe", {"type": "action", "action_id": 7, "inputs": {}})
            self.assertEqual(staged["action"]["inputs"], {"2": "original", "5": "", "6": 1024, "7": None})
            core.SESSIONS.approve(session, staged["id"])
            host.STATE["runner"].values["desk"]["2"] = "changed after approval"
            result = core.SESSIONS.execute(session, staged["id"])
        self.assertFalse(result["ok"])
        self.assertIn("changed", result["error"])
        self.assertEqual(seen, [])

    def test_host_import_stays_framework_free(self):
        env = {**os.environ, "BISTRO_SETTINGS_DIR": str(self.root / "settings"),
               "BISTRO_LOCAL_ROOT": str(self.root / "data"), "PYTHONPATH": os.pathsep.join([str(Path.cwd() / "local_mlx"), str(Path.cwd())])}
        code = ("import sys; from bistro_local.proxy_agent import core,runtime,server; "
                "assert not any(m in sys.modules for m in ('torch','transformers','mlx.core','openai')); print('PASS')")
        proc = subprocess.run([sys.executable, "-B", "-c", code], env=env, capture_output=True, text=True, timeout=30)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("PASS", proc.stdout)


if __name__ == "__main__":
    unittest.main()
