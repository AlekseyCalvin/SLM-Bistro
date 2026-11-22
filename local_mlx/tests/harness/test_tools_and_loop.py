"""Tests for H2: built-in tools, permissions & security, web_tools, multi-family parser, compaction, and AgentLoop guards."""
from __future__ import annotations

import json
import os
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace

import httpx

LOCAL_MLX = Path(__file__).resolve().parents[2]
if str(LOCAL_MLX) not in sys.path:
    sys.path.insert(0, str(LOCAL_MLX))

from bistro_local import extensions, paths, rpc, tools as legacy_tools
from bistro_local.harness.compaction import (
    TrimConfig,
    compact_if_needed,
    drop_orphan_tool_calls,
    trim_old_tool_outputs,
)
from bistro_local.harness.loop import DEFAULT_MAX_ROUNDS, AgentLoop, EngineAdapter
from bistro_local.harness.sessions import SessionStore
from bistro_local.harness.tool_parser import (
    build_tool_call_structural_tag,
    enrich_tool_params_for_gemma4,
    parse_model_tool_calls,
)
from bistro_local.harness.tools_builtin import (
    ToolRuntime,
    default_permissions,
    folder_manifest,
    list_tools_catalog,
)
from bistro_local.harness.web_tools import (
    WebToolError,
    assert_public_host,
    html_to_markdown,
    run_fetch_url,
    run_web_search,
)


def _scripted_engine(responses: list[dict], *, context_window: int = 8192, tokenizer=None):
    """Build a deterministic fake EngineAdapter emitting scripted text/reasoning/errors."""
    calls_log: list[dict] = []
    idx = {"n": 0}

    def stream_fn(messages, settings, *, tools=None, cancel=None):
        step = idx["n"]
        idx["n"] += 1
        calls_log.append({
            "messages": [dict(m) for m in messages],
            "tools": tools,
            "settings": settings,
        })
        spec = responses[min(step, len(responses) - 1)]
        if spec.get("error"):
            raise RuntimeError(spec["error"])
        yield "prefill", {"tokens": 42}
        if spec.get("reasoning"):
            yield "reasoning", spec["reasoning"]
        text = spec.get("text", "")
        chunk_size = int(spec.get("chunk_size", 0) or 0)
        if chunk_size > 0:
            for i in range(0, len(text), chunk_size):
                if cancel is not None and cancel.is_set():
                    break
                yield "text", text[i : i + chunk_size]
        elif text:
            yield "text", text
        yield "stats", {"prompt_tokens": 42, "completion_tokens": max(1, len(text) // 4), "tps": 50.0, "ttft": 0.02}
        yield "done", SimpleNamespace(
            finish="cancelled" if (cancel is not None and cancel.is_set()) else "stop",
            prompt_tokens=42,
            completion_tokens=max(1, len(text) // 4),
            tps=50.0,
            ttft=0.02,
        )

    engine = EngineAdapter(
        stream_fn=stream_fn,
        context_window_fn=lambda: context_window,
        model_spec_fn=lambda: {"repo_id": "fake/Qwen3-0.6B-Test", "short_name": "Qwen3-0.6B-Test", "backend": "fake"},
        tokenizer_fn=lambda: tokenizer,
        supports_structural_tag=bool(tokenizer),
    )
    return engine, calls_log


class ToolsAndLoopTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory(prefix="bistro_h2_")
        self.tmp = Path(self._tmp.name)
        self.settings = self.tmp / "settings"
        self.root = self.tmp / "root"
        self.work = self.tmp / "workspace"
        for d in (self.settings, self.root, self.work):
            d.mkdir(parents=True)
        self._orig_env = {k: os.environ.get(k) for k in ("BISTRO_SETTINGS_DIR", "BISTRO_LOCAL_ROOT", "BISTRO_STATE_DB")}
        self._orig_paths = (paths.SETTINGS_DIR, paths.ROOT)
        os.environ["BISTRO_SETTINGS_DIR"] = str(self.settings)
        os.environ["BISTRO_LOCAL_ROOT"] = str(self.root)
        os.environ["BISTRO_STATE_DB"] = str(self.settings / "state.sqlite3")
        paths.SETTINGS_DIR = self.settings
        paths.ROOT = self.root
        self.ss = SessionStore(settings_dir=self.settings)

    def tearDown(self):
        extensions.REGISTRY.replace("mcp_test", [])
        extensions.REGISTRY.replace("builtins", [])
        for k, v in self._orig_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        paths.SETTINGS_DIR, paths.ROOT = self._orig_paths
        self._tmp.cleanup()

    def test_no_placeholders_and_default_tools_enabled(self):
        self.assertEqual(legacy_tools.BUILTINS, {})
        self.assertEqual(legacy_tools.ChatTools().max_rounds, 32)
        self.assertEqual(DEFAULT_MAX_ROUNDS, 32)

        perms = default_permissions()
        for bad in ("weather", "get_weather", "calculator", "current_time"):
            self.assertNotIn(bad, perms)
        for core_read in ("list_dir", "glob", "grep", "read_file", "web_search", "fetch_url"):
            self.assertEqual(perms[core_read], "allow")
        for core_ask in ("edit_file", "write_file", "run_shell"):
            self.assertEqual(perms[core_ask], "ask")

        catalog = list_tools_catalog()
        names = {c["name"] for c in catalog}
        self.assertTrue({"list_dir", "glob", "grep", "read_file", "edit_file", "write_file", "run_shell", "web_search", "fetch_url"} <= names)

    def test_extension_registry_precedence_no_collision_crash(self):
        s_mcp = extensions.function("read_file", "MCP read", {"path": {"type": "string"}}, ("path",))
        s_bi = extensions.function("read_file", "Builtin read", {"path": {"type": "string"}}, ("path",))
        extensions.REGISTRY.replace("mcp_test", [extensions.Tool(s_mcp, lambda a: "from_mcp", "mcp_test")])
        extensions.REGISTRY.replace("builtins", [extensions.Tool(s_bi, lambda a: "from_builtin", "builtins")])
        self.assertEqual(extensions.REGISTRY.call("read_file", {"path": "x"}), "from_builtin")

    def test_permissions_approvals_and_secret_guards(self):
        (self.work / "hello.txt").write_text("line1\nhello world\nline3\n", encoding="utf-8")
        outside = self.tmp / "outside.txt"
        outside.write_text("outside data", encoding="utf-8")
        secret_file = self.work / "hf2.txt"
        secret_file.write_text("hf_supersecret", encoding="utf-8")
        bistro_secret = self.settings / "secrets.json"
        bistro_secret.write_text('{"token": "nope"}', encoding="utf-8")

        asked: list[dict] = []
        answers = iter([(True, False), (True, True), (False, False)])

        def ask_fn(req):
            asked.append(req)
            return next(answers)

        rt = ToolRuntime(workspace_roots=[self.work], ask_fn=ask_fn)

        # Workspace read works immediately without asking.
        res_read = rt.execute("read_file", {"path": "hello.txt"})
        self.assertFalse(res_read.is_error)
        self.assertIn("hello world", res_read.content)
        self.assertEqual(len(asked), 0)

        # Secrets and Keychain are strictly blocked regardless of permissions.
        self.assertTrue(rt.execute("read_file", {"path": "hf2.txt"}).is_error)
        self.assertTrue(rt.execute("read_file", {"path": str(bistro_secret)}).is_error)
        self.assertTrue(rt.execute("run_shell", {"command": "security find-generic-password -s foo"}).is_error)
        self.assertTrue(rt.execute("run_shell", {"command": "cat hf2.txt"}).is_error)

        # Reading outside workspace escalates to ask (answer 1: allow once).
        res_out = rt.execute("read_file", {"path": str(outside)})
        self.assertFalse(res_out.is_error)
        self.assertEqual(len(asked), 1)

        # Write asks; answer 2 is Allow for this conversation (always=True) -> second write does NOT ask!
        res_w1 = rt.execute("write_file", {"path": "a.txt", "content": "one\n"})
        self.assertFalse(res_w1.is_error)
        self.assertEqual(len(asked), 2)
        res_w2 = rt.execute("write_file", {"path": "b.txt", "content": "two\n"})
        self.assertFalse(res_w2.is_error)
        self.assertEqual(len(asked), 2)

        # Shell asks; answer 3 is Deny.
        res_sh = rt.execute("run_shell", {"command": "echo hi"})
        self.assertTrue(res_sh.is_error)
        self.assertIn("denied", res_sh.content)
        self.assertEqual(len(asked), 3)

    def test_web_search_and_fetch_ssrf_guard(self):
        # SSRF blocks loopback, RFC1918, link-local metadata.
        for bad_ip in ("127.0.0.1", "10.0.0.5", "169.254.169.254", "::1", "192.168.1.1"):
            with self.assertRaises(WebToolError):
                assert_public_host("evil.test", resolver=lambda _h, ip=bad_ip: [ip])

        # Redirect from public host to loopback must be blocked on hop 2.
        def redir_handler(request: httpx.Request) -> httpx.Response:
            if request.url.host == "public.example":
                return httpx.Response(302, headers={"location": "http://127.0.0.1:7862/api/health"})
            return httpx.Response(200, text="secret")

        def resolver(host: str) -> list[str]:
            return ["93.184.216.34"] if host == "public.example" else ["127.0.0.1"]

        r_bad = run_fetch_url("https://public.example/start", transport=httpx.MockTransport(redir_handler), resolver=resolver)
        self.assertFalse(r_bad["ok"])
        self.assertIn("private", r_bad["error"]["message"].lower())

        # Valid HTML page fetch -> Markdown.
        html_body = "<html><head><title>T</title><style>x{}</style></head><body><h1>Hello</h1><p>Read <a href='/docs'>the docs</a>.</p><script>bad()</script></body></html>"
        r_ok = run_fetch_url(
            "https://public.example/page",
            transport=httpx.MockTransport(lambda _req: httpx.Response(200, headers={"content-type": "text/html"}, text=html_body)),
            resolver=lambda _h: ["93.184.216.34"],
        )
        self.assertTrue(r_ok["ok"])
        self.assertIn("# Hello", r_ok["content"])
        self.assertIn("[the docs](https://public.example/docs)", r_ok["content"])
        self.assertNotIn("bad()", r_ok["content"])

        # DuckDuckGo HTML search via mock transport.
        ddg_html = '<div class="result"><a class="result__a" href="https://example.org/x">Example Title</a><a class="result__snippet">Useful snippet text.</a></div>'
        r_search = run_web_search(
            "python testing",
            transport=httpx.MockTransport(lambda _req: httpx.Response(200, text=ddg_html)),
        )
        self.assertTrue(r_search["ok"])
        self.assertEqual(len(r_search["results"]), 1)
        self.assertEqual(r_search["results"][0]["title"], "Example Title")

    def test_multi_family_parsers_and_gemma4_param_rename(self):
        tools = [{
            "type": "function",
            "function": {
                "name": "create_note",
                "description": "Create a note",
                "parameters": {
                    "type": "object",
                    "properties": {"description": {"type": "string"}, "count": {"type": "integer"}},
                    "required": ["description"],
                },
            },
        }]
        enriched = enrich_tool_params_for_gemma4(tools)
        self.assertIn("param_description", enriched[0]["function"]["parameters"]["properties"])
        g4_text = '<|tool_call>call:create_note{param_description:<|"|>hello gemma<|"|>,count:3}<tool_call|>'
        cleaned, calls = parse_model_tool_calls(g4_text, None, enriched, restore_gemma4=True)
        self.assertEqual(cleaned, "")
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0]["arguments"]["description"], "hello gemma")

        qwen_text = '<tool_call><function=create_note><parameter=description>hi</parameter><parameter=count>7</parameter></function></tool_call>'
        _, qcalls = parse_model_tool_calls(qwen_text, None, tools)
        self.assertEqual(qcalls[0]["arguments"], {"description": "hi", "count": 7})

        tag = build_tool_call_structural_tag(tools)
        self.assertEqual(tag["type"], "structural_tag")

    def test_agent_loop_multi_round_and_tools_off_stops_immediately(self):
        (self.work / "note.txt").write_text("alpha = 1\nbeta = 2\n", encoding="utf-8")

        # 1. Multi-round Qwen3 XML: read_file -> edit_file (approved) -> final answer.
        engine, log = _scripted_engine([
            {"text": "<think>Need to read note.txt</think><tool_call><function=read_file><parameter=path>note.txt</parameter></function></tool_call>"},
            {"text": '<tool_call>{"name": "edit_file", "arguments": {"path": "note.txt", "edits": [{"old_text": "alpha = 1", "new_text": "alpha = 99"}]}}</tool_call>'},
            {"text": "Updated alpha to 99 in note.txt."},
        ])
        loop = AgentLoop(session_store=self.ss, engine=engine)
        gen = loop.run_turn(
            session_id=None,
            message="Update alpha to 99 in note.txt",
            settings={"cwd": str(self.work)},
            ask_fn=lambda _req: (True, False),
        )
        events = []
        while True:
            try:
                events.append(next(gen))
            except StopIteration as stop:
                out = stop.value
                break

        self.assertEqual(len(log), 3)
        self.assertEqual((self.work / "note.txt").read_text(encoding="utf-8"), "alpha = 99\nbeta = 2\n")
        self.assertEqual([e["call"]["name"] for e in events if e["type"] == "tool_call"], ["read_file", "edit_file"])
        self.assertTrue(any(e["type"] == "tool_result" and e["result"]["diff"] for e in events))
        # Verify persisted records in SessionStore.
        saved = self.ss.read(out["session_id"])
        self.assertEqual(sum(1 for r in saved["records"] if r["type"] == "tool_call"), 2)

        # 2. Turning tools OFF stops tool calls at once even if the model emits <tool_call> text!
        engine_off, log_off = _scripted_engine([
            {"text": '<tool_call>{"name": "list_dir", "arguments": {"path": "."}}</tool_call>'},
        ])
        loop_off = AgentLoop(session_store=self.ss, engine=engine_off)
        ev_off = list(loop_off.run_turn(
            session_id=out["session_id"],
            message="Just reply in text, no tools.",
            settings={"cwd": str(self.work), "tools_enabled": False},
        ))
        self.assertEqual(len(log_off), 1)
        self.assertIsNone(log_off[0]["tools"])
        self.assertEqual([e for e in ev_off if e["type"] == "tool_call"], [])

    def test_repeat_blocker_file_by_file_breaker_and_final_answer_now(self):
        for i in range(1, 8):
            (self.work / f"f{i}.txt").write_text(f"file {i}\n", encoding="utf-8")

        # Model repeats identical call, then reads f2..f6 one by one, then hits max_rounds=7 -> final answer-now round!
        engine, log = _scripted_engine([
            {"text": '<tool_call>{"name": "read_file", "arguments": {"path": "f1.txt"}}</tool_call>'},
            {"text": '<tool_call>{"name": "read_file", "arguments": {"path": "f1.txt"}}</tool_call>'},  # duplicate!
            {"text": '<tool_call>{"name": "read_file", "arguments": {"path": "f2.txt"}}</tool_call>'},
            {"text": '<tool_call>{"name": "read_file", "arguments": {"path": "f3.txt"}}</tool_call>'},
            {"text": '<tool_call>{"name": "read_file", "arguments": {"path": "f4.txt"}}</tool_call>'},  # 4th sequential -> nudge
            {"text": '<tool_call>{"name": "read_file", "arguments": {"path": "f5.txt"}}</tool_call>'},
            {"text": '<tool_call>{"name": "read_file", "arguments": {"path": "f6.txt"}}</tool_call>'},  # 6th sequential -> blocked
            {"text": "Final grounded summary without tool calls."},
        ])
        loop = AgentLoop(session_store=self.ss, engine=engine)
        events = list(loop.run_turn(
            session_id=None,
            message="Summarize folder",
            settings={"cwd": str(self.work), "max_rounds": 7},
        ))
        tool_results = [e["result"] for e in events if e["type"] == "tool_result"]
        self.assertTrue(tool_results[1]["is_error"])
        self.assertIn("Repeated identical call blocked", tool_results[1]["content"])
        self.assertIn("Stop reading files one by one", tool_results[4]["content"])
        self.assertTrue(tool_results[6]["is_error"])
        self.assertIn("File-by-file scan breaker", tool_results[6]["content"])
        # Final round ran with tools=None and produced the answer!
        self.assertIsNone(log[-1]["tools"])
        self.assertTrue(any(e["type"] == "text" and "Final grounded summary" in e["delta"] for e in events))

    def test_intra_generation_loopguard_and_compaction_overflow_retry(self):
        # 1. Loopguard stops degenerate repetition mid-stream.
        spam = "The quick brown fox jumps over the lazy dog again! " * 12
        engine_loop, _ = _scripted_engine([{"text": spam, "chunk_size": 40}])
        loop = AgentLoop(session_store=self.ss, engine=engine_loop)
        ev = list(loop.run_turn(session_id=None, message="Test loopguard", settings={"tools_enabled": False}))
        self.assertTrue(any(e["type"] == "status" and "Repetition loop detected" in e["text"] for e in ev))

        # 2. Compaction trims old tool outputs first (Stage 1) and summarizes on Stage 2 / overflow.
        msgs = [
            {"role": "user", "content": "Turn 1"},
            {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "read_file", "arguments": "{}"}}]},
            {"role": "tool", "tool_call_id": "c1", "name": "read_file", "content": "X" * 3000},
            {"role": "assistant", "content": "Done 1"},
            {"role": "user", "content": "Turn 2"},
            {"role": "assistant", "content": "Done 2"},
            {"role": "user", "content": "Turn 3"},
        ]
        trimmed, n_trim = trim_old_tool_outputs(msgs, TrimConfig(recent_turns=2, max_output_chars=500, preview_chars=120))
        self.assertEqual(n_trim, 1)
        self.assertLess(len(trimmed[2]["content"]), 400)

        compacted, payload = compact_if_needed(
            msgs,
            [{"type": "tool_call", "name": "read_file", "arguments": {"path": "a.py"}}],
            context_window=2048,
            force=True,
        )
        self.assertIsNotNone(payload)
        self.assertEqual(payload["read_files"], ["a.py"])
        self.assertIn("Earlier conversation summary:", compacted[0]["content"])

        # 3. Overflow error triggers automatic compaction + retry.
        engine_ov, log_ov = _scripted_engine([
            {"error": "Prompt exceeds context length limit"},
            {"text": "Recovered answer after compaction."},
        ], context_window=2048)
        loop_ov = AgentLoop(session_store=self.ss, engine=engine_ov)
        s = self.ss.create(title="Overflow")
        self.ss.append(s["id"], "user", {"content": "Earlier long turn " + ("word " * 200)})
        self.ss.append(s["id"], "assistant", {"content": "Earlier reply " + ("word " * 200)})
        ev_ov = list(loop_ov.run_turn(session_id=s["id"], message="Latest question", settings={"tools_enabled": False}))
        self.assertEqual(len(log_ov), 2)
        self.assertTrue(any(e["type"] == "status" and "Context overflow" in e["text"] for e in ev_ov))
        self.assertTrue(any(e["type"] == "text" and "Recovered answer" in e["delta"] for e in ev_ov))

    def test_host_tools_list_rpc(self):
        rpc.load_modules("host")
        ctx = rpc.Ctx()
        events = list(rpc.call("harness.tools.list", {}, ctx))
        self.assertEqual(events[-1][0], "end")
        names = {t["name"] for t in events[-1][1]}
        self.assertIn("read_file", names)
        self.assertIn("web_search", names)
        self.assertNotIn("calculator", names)
        self.assertNotIn("current_time", names)

    def test_bistro_js_settings_shape_and_activity_events(self):
        (self.work / "readme.md").write_text("hello bistro\n", encoding="utf-8")
        activities: list[tuple[str, str, dict]] = []
        engine, log = _scripted_engine([
            {"text": '<tool_call>{"name": "read_file", "arguments": {"path": "readme.md"}}</tool_call>'},
            {"text": "Read readme.md."},
        ])
        loop = AgentLoop(session_store=self.ss, engine=engine)
        events = list(loop.run_turn(
            session_id=None,
            message="Check readme",
            settings={
                "system": "Be brief.",
                "gen": {"temperature": 0.3, "max_new_tokens": 128},
                "tools": {"read_file": "allow", "write_file": "off"},
                "reasoning": "off",
                "agent": None,
                "cwd": str(self.work),
            },
            activity_fn=lambda kind, text, **kw: activities.append((kind, text, kw)),
        ))
        self.assertEqual(log[0]["settings"].temperature, 0.3)
        self.assertEqual(log[0]["settings"].reasoning, "off")
        self.assertEqual(log[0]["messages"][0]["role"], "system")
        self.assertIn("Be brief.", log[0]["messages"][0]["content"])
        self.assertTrue(any(k == "tool" and "read_file · readme.md" in t and kw.get("done") is True for k, t, kw in activities))
        self.assertTrue(any(e["type"] == "usage" and "tps" in e for e in events))

    def test_candidates_event_passthrough_retains_last_subturn_only(self):
        (self.work / "note.txt").write_text("alpha\n", encoding="utf-8")
        turn_idx = {"i": 0}
        cands = [
            {"stage": "sampled", "shown_mass": 0.91, "rows": [{"id": 1, "text": "<tool_call>", "probability": 0.91}]},
            {"stage": "sampled", "shown_mass": 0.96, "rows": [{"id": 2, "text": "alpha", "probability": 0.96}]},
        ]

        def fake_stream(messages, settings, tools=None, cancel=None):
            i = turn_idx["i"]
            turn_idx["i"] += 1
            if i == 0:
                yield "text", '<tool_call>{"name": "read_file", "arguments": {"path": "note.txt"}}</tool_call>'
                if settings.sampler_lens:
                    yield "candidates", cands[0]
                yield "stats", {"prompt_tokens": 10, "completion_tokens": 5, "tps": 50.0, "ttft": 0.01, "finish": "stop"}
                yield "done", SimpleNamespace(finish="stop", prompt_tokens=10, completion_tokens=5, tps=50.0, ttft=0.01)
            else:
                yield "text", "File contains alpha."
                if settings.sampler_lens:
                    yield "candidates", cands[1]
                yield "stats", {"prompt_tokens": 20, "completion_tokens": 4, "tps": 60.0, "ttft": 0.01, "finish": "stop"}
                yield "done", SimpleNamespace(finish="stop", prompt_tokens=20, completion_tokens=4, tps=60.0, ttft=0.01)

        engine = EngineAdapter(
            stream_fn=fake_stream,
            count_tokens_fn=lambda msgs: 40,
            context_window_fn=lambda: 8192,
            model_spec_fn=lambda: {"repo_id": "test/model", "short_name": "model"},
        )
        loop = AgentLoop(session_store=self.ss, engine=engine)
        # Ordinary request (sampler_lens default False): zero candidates events.
        ev_plain = list(loop.run_turn(
            session_id=None, message="Read note.txt",
            settings={"cwd": str(self.work), "tools": {"read_file": "allow"}},
        ))
        self.assertEqual([e for e in ev_plain if e["type"] == "candidates"], [])

        # With sampler_lens=True across 2 rounds: emits ONLY the final subturn's candidates event.
        turn_idx["i"] = 0
        ev_lens = list(loop.run_turn(
            session_id=None, message="Read note.txt",
            settings={"cwd": str(self.work), "tools": {"read_file": "allow"}, "gen": {"sampler_lens": True}},
        ))
        cand_events = [e for e in ev_lens if e["type"] == "candidates"]
        self.assertEqual(len(cand_events), 1)
        self.assertEqual(cand_events[0]["rows"][0]["text"], "alpha")
        self.assertAlmostEqual(cand_events[0]["shown_mass"], 0.96)


if __name__ == "__main__":
    unittest.main()
