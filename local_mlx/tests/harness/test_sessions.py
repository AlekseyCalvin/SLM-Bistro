"""Tests for H1: append-only tree JSONL session store, SQLite FTS5 index, fork, crash recovery, export, legacy import, and host RPCs."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

LOCAL_MLX = Path(__file__).resolve().parents[2]
if str(LOCAL_MLX) not in sys.path:
    sys.path.insert(0, str(LOCAL_MLX))

from bistro_local import paths, rpc, store
from bistro_local.harness.export import export_session
from bistro_local.harness.sessions import (
    OPEN_COURSE,
    TITLE_SLOT_BYTES,
    SessionStore,
    default_session_store,
    serialize_title_slot,
)


class SessionStoreTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory(prefix="bistro_h1_")
        self.tmp = Path(self._tmp.name)
        self.settings = self.tmp / "settings"
        self.root = self.tmp / "root"
        self.settings.mkdir()
        self.root.mkdir()
        (self.root / "exports").mkdir()
        self._orig_env = {k: os.environ.get(k) for k in ("BISTRO_SETTINGS_DIR", "BISTRO_LOCAL_ROOT", "BISTRO_STATE_DB")}
        self._orig_paths = (paths.SETTINGS_DIR, paths.ROOT, paths.EXPORTS)
        os.environ["BISTRO_SETTINGS_DIR"] = str(self.settings)
        os.environ["BISTRO_LOCAL_ROOT"] = str(self.root)
        os.environ["BISTRO_STATE_DB"] = str(self.settings / "state.sqlite3")
        paths.SETTINGS_DIR = self.settings
        paths.ROOT = self.root
        paths.EXPORTS = self.root / "exports"

    def tearDown(self):
        for k, v in self._orig_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        paths.SETTINGS_DIR, paths.ROOT, paths.EXPORTS = self._orig_paths
        self._tmp.cleanup()

    def test_title_slot_fixed_256_bytes_unicode(self):
        for title in ["", "Short", "A" * 400, "Привет мир 🚀 " * 30, "Line1\nLine2\tTabbed"]:
            raw = serialize_title_slot(title, source="user")
            self.assertEqual(len(raw), TITLE_SLOT_BYTES)
            self.assertTrue(raw.endswith(b"\n"))
            parsed = json.loads(raw.decode("utf-8"))
            self.assertEqual(parsed["type"], "title")
            self.assertEqual(parsed["v"], 1)
            self.assertEqual(parsed["source"], "user")

    def test_create_append_inplace_rename_and_snapshots(self):
        ss = SessionStore(settings_dir=self.settings)
        created = ss.create(
            course="",
            cwd="/tmp/proj",
            model_spec={"backend": "mlx", "repo_id": "Qwen/Qwen3-0.6B", "precision": "mlx-4bit"},
            settings={"temperature": 0.6, "max_rounds": 32, "api_key": "sk-secret-value-12345678901234567890"},
        )
        sid = created["id"]
        path = Path(created["file_path"])
        self.assertEqual(path.parent.name, OPEN_COURSE)
        self.assertTrue(path.is_file())

        u1 = ss.append(sid, "user", {"content": "Explain how attention works in small models."})
        r1 = ss.append(sid, "reasoning", {"content": "Think about scaled dot product.", "format": "think_tag"})
        a1 = ss.append(sid, "assistant", {"content": "Scaled dot-product attention weights values by query-key similarity."})

        raw_lines = path.read_bytes().splitlines(keepends=True)
        self.assertEqual(len(raw_lines[1]), TITLE_SLOT_BYTES)
        size_before = path.stat().st_size

        # In-place O(1) rename must not change file size.
        renamed = ss.rename(sid, "Attention in SLMs")
        self.assertEqual(renamed["title"], "Attention in SLMs")
        self.assertEqual(path.stat().st_size, size_before)

        ss.append_snapshots(sid, settings={"temperature": 0.2, "max_rounds": 16, "hf_token": "hf_abcdefghijklmnopqrstuvwx"})
        data = ss.read(sid)
        self.assertEqual(data["title"], "Attention in SLMs")
        self.assertEqual(data["title_source"], "user")
        self.assertEqual(data["model_spec"]["repo_id"], "Qwen/Qwen3-0.6B")
        self.assertEqual(data["settings"]["temperature"], 0.2)
        self.assertEqual(data["settings"]["hf_token"], "[redacted]")
        self.assertEqual(
            [r["id"] for r in data["records"] if r["type"] in ("user", "reasoning", "assistant")],
            [u1["id"], r1["id"], a1["id"]],
        )
        self.assertNotIn("sk-secret-value", path.read_text(encoding="utf-8"))

    def test_crash_mid_write_recovery_and_clean_append(self):
        ss = SessionStore(settings_dir=self.settings)
        created = ss.create(course="demo-course", title="Crash test")
        sid = created["id"]
        path = Path(created["file_path"])
        self.assertEqual(path.parent.name, "demo-course")

        ss.append(sid, "user", {"content": "First valid turn"})
        ss.append(sid, "assistant", {"content": "First valid reply"})

        # Simulate sudden power loss mid-JSON write.
        partial = b'{"type":"user","id":"deadbeef","parent_id":"abcd","content":"half writt'
        with path.open("ab") as f:
            f.write(partial)

        data = ss.read(sid)
        self.assertEqual(data["recovered_trailing_bytes"], len(partial))
        user_recs = [r for r in data["records"] if r["type"] == "user"]
        self.assertEqual(len(user_recs), 1)
        self.assertEqual(user_recs[0]["content"], "First valid turn")

        # Subsequent append must repair the corrupt tail and keep valid JSONL.
        u2 = ss.append(sid, "user", {"content": "Second turn after crash"})
        self.assertEqual(u2["content"], "Second turn after crash")

        for line in path.read_text(encoding="utf-8").splitlines():
            json.loads(line)

        data2 = ss.read(sid)
        self.assertEqual(data2["recovered_trailing_bytes"], 0)
        self.assertEqual(
            [r["content"] for r in data2["records"] if r["type"] == "user"],
            ["First valid turn", "Second turn after crash"],
        )

    def test_fork_from_any_entry_and_branch_isolation(self):
        ss = SessionStore(settings_dir=self.settings)
        s1 = ss.create(title="Main thread", model_spec={"repo_id": "Qwen/Qwen3.5-0.8B"})
        sid = s1["id"]

        ss.append(sid, "user", {"content": "Turn 1 question"})
        a1 = ss.append(sid, "assistant", {"content": "Turn 1 answer"})
        ss.append(sid, "user", {"content": "Turn 2 original direction"})
        ss.append(sid, "assistant", {"content": "Turn 2 original reply"})

        forked = ss.fork(sid, entry_id=a1["id"])
        fid = forked["id"]
        self.assertNotEqual(fid, sid)
        self.assertEqual(forked["parent_session"], sid)
        self.assertEqual(forked["forked_from_entry_id"], a1["id"])
        self.assertEqual(forked["turns"], 1)

        ss.append(fid, "user", {"content": "Turn 2 forked direction"})
        ss.append(fid, "assistant", {"content": "Turn 2 forked reply"})

        orig_data = ss.read(sid)
        fork_data = ss.read(fid)
        self.assertEqual(
            [r["content"] for r in orig_data["records"] if r["type"] == "user"],
            ["Turn 1 question", "Turn 2 original direction"],
        )
        self.assertEqual(
            [r["content"] for r in fork_data["records"] if r["type"] == "user"],
            ["Turn 1 question", "Turn 2 forked direction"],
        )
        self.assertEqual(fork_data["model_spec"]["repo_id"], "Qwen/Qwen3.5-0.8B")

        with self.assertRaises(ValueError):
            ss.fork(sid, entry_id="nonexistent")

    def test_search_pin_label_trash_restore_and_cold_rebuild(self):
        ss = SessionStore(settings_dir=self.settings)
        s_a = ss.create(course="physics", title="Quantum Optics")
        ss.append(s_a["id"], "user", {"content": "Derive the Jaynes-Cummings Hamiltonian."})
        u_a = ss.append(s_a["id"], "assistant", {"content": "The Jaynes-Cummings Hamiltonian models a two-level atom in a cavity."})

        s_b = ss.create(course="cooking", title="Sourdough Bread")
        ss.append(s_b["id"], "user", {"content": "Hydration ratio for rye sourdough?"})
        ss.append(s_b["id"], "assistant", {"content": "Try 75% hydration with a 20% levain."})

        hits = ss.list(query="Jaynes-Cummings")
        self.assertEqual([h["id"] for h in hits], [s_a["id"]])
        self.assertIn("Jaynes", hits[0].get("snippet", ""))

        short_hits = ss.list(query="75%")
        self.assertEqual([h["id"] for h in short_hits], [s_b["id"]])

        self.assertEqual([h["id"] for h in ss.list(course="physics")], [s_a["id"]])

        msg_hits = ss.search_messages("levain")
        self.assertEqual(len(msg_hits), 1)
        self.assertEqual(msg_hits[0]["session_id"], s_b["id"])

        ss.pin(s_a["id"], True)
        listed = ss.list()
        self.assertEqual(listed[0]["id"], s_a["id"])
        self.assertTrue(listed[0]["pinned"])
        self.assertIn(s_a["id"], json.loads((self.settings / "session-pins.json").read_text(encoding="utf-8")))

        ss.label(s_a["id"], u_a["id"], "key-derivation")
        self.assertEqual(ss.read(s_a["id"])["labels"][u_a["id"]], "key-derivation")

        ss.delete(s_b["id"])
        self.assertEqual([h["id"] for h in ss.list()], [s_a["id"]])
        self.assertEqual(ss.list(query="levain"), [])
        self.assertTrue(any(h["id"] == s_b["id"] and h["deleted"] for h in ss.list(include_deleted=True)))

        ss.restore(s_b["id"])
        self.assertEqual(len(ss.list()), 2)
        self.assertEqual(len(ss.list(query="levain")), 1)

        # Cold DB rebuild from JSONL + session-pins.json.
        for suffix in ("", "-wal", "-shm"):
            Path(str(ss.db_path) + suffix).unlink(missing_ok=True)
        ss_rebuilt = SessionStore(settings_dir=self.settings)
        rebuilt_list = ss_rebuilt.list()
        self.assertEqual(len(rebuilt_list), 2)
        self.assertEqual(rebuilt_list[0]["id"], s_a["id"])
        self.assertTrue(rebuilt_list[0]["pinned"])
        self.assertEqual(len(ss_rebuilt.list(query="Hamiltonian")), 1)

    def test_export_md_jsonl_sft_html(self):
        ss = SessionStore(settings_dir=self.settings)
        s = ss.create(
            title="Three.js Cube",
            model_spec={"short_name": "Qwen3.5-0.8B-mlx-4bit"},
            settings={"system_prompt": "Be concise."},
        )
        sid = s["id"]
        ss.append(sid, "user", {"content": "Write a tiny HTML snippet."})
        ss.append(sid, "reasoning", {"content": "Need a canvas element.", "format": "think_tag"})
        ss.append(sid, "tool_call", {"call_id": "c1", "name": "list_dir", "arguments": {"path": "."}, "round": 1})
        ss.append(sid, "tool_result", {"call_id": "c1", "name": "list_dir", "content": "index.html", "is_error": False, "truncated": False, "elapsed_ms": 4})
        ss.append(sid, "assistant", {"content": "Here it is:\n```html\n<script>alert(1)</script>\n```"})

        md = export_session(sid, "md", store_inst=ss)
        self.assertTrue(Path(md["path"]).is_file())
        self.assertIn("# Three.js Cube", md["content"])
        self.assertIn("<summary>Reasoning</summary>", md["content"])
        self.assertIn("<summary>Tool call: list_dir</summary>", md["content"])

        jl = export_session(sid, "jsonl", store_inst=ss)
        jl_lines = [json.loads(line) for line in jl["content"].splitlines()]
        self.assertEqual(jl_lines[0]["type"], "session")
        self.assertTrue(any(r["type"] == "tool_call" for r in jl_lines))

        sft = export_session(sid, "jsonl-sft", store_inst=ss)
        sft_row = json.loads(sft["content"].strip())
        self.assertEqual([m["role"] for m in sft_row["messages"]], ["system", "user", "assistant", "tool", "assistant"])

        html_out = export_session(sid, "html", store_inst=ss)
        self.assertIn("<!doctype html>", html_out["content"])
        self.assertIn("Three.js Cube", html_out["content"])
        self.assertIn("&lt;script&gt;alert(1)&lt;/script&gt;", html_out["content"])

    def test_one_time_import_legacy_chat_history(self):
        db_path = self.settings / "state.sqlite3"
        legacy_store = store.Store(db_path, settings=self.settings, root=self.root)

        msgs_1 = [
            {"role": "user", "content": "Hello old bistro"},
            {"role": "assistant", "content": "<think>greeting</think>Hello back!"},
        ]
        msgs_2 = [
            {"role": "user", "content": "Check files"},
            {"role": "assistant", "content": 'Sure <tool_call>{"name": "list_dir", "arguments": {"path": "."}}</tool_call>'},
            {"role": "tool", "name": "list_dir", "content": "app.py"},
            {"role": "assistant", "content": "Found app.py."},
        ]
        with legacy_store.transaction() as db:
            legacy_store._put(db, "conversation", "session:layout_aaa", "desk", {"layout": "aaa", "values": {}, "raw": {"1": msgs_1}})
            legacy_store._put(db, "conversation", "session:layout_bbb", "desk", {"layout": "bbb", "values": {}, "raw": {"1": msgs_1}})
            legacy_store._put(db, "conversation", "session:layout_ccc", "desk", {"layout": "ccc", "values": {}, "raw": {"1": msgs_2}})

        ss = SessionStore(settings_dir=self.settings, db_path=db_path)
        res1 = ss.import_legacy_chat()
        self.assertEqual(res1, {"imported": 2, "already_done": False})

        res2 = ss.import_legacy_chat()
        self.assertEqual(res2, {"imported": 0, "already_done": True})

        listed = ss.list()
        self.assertEqual(len(listed), 2)

        all_records = []
        for item in listed:
            all_records.extend(ss.read(item["id"])["records"])
        self.assertTrue(any(r["type"] == "reasoning" and r["content"] == "greeting" for r in all_records))
        self.assertTrue(any(r["type"] == "tool_call" and r["name"] == "list_dir" for r in all_records))
        self.assertTrue(any(r["type"] == "tool_result" and r["content"] == "app.py" for r in all_records))

    def test_host_rpc_roundtrip_and_zero_heavy_imports(self):
        code = (
            "import sys; "
            "import bistro_local.harness.sessions_rpc; "
            "heavy = [m for m in ('torch', 'mlx', 'transformers', 'scipy') if m in sys.modules]; "
            "assert not heavy, f'Heavy modules imported on host: {heavy}'; "
            "print('HOST_CLEAN')"
        )
        env = dict(os.environ, PYTHONPATH=str(LOCAL_MLX))
        proc = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True)
        self.assertIn("HOST_CLEAN", proc.stdout)

        rpc.load_modules("host")
        ctx = rpc.Ctx()

        def invoke(name, args=None):
            events = list(rpc.call(name, args or {}, ctx))
            self.assertEqual(events[-1][0], "end")
            return events[-1][1]

        created = invoke("harness.sessions.create", {"title": "RPC Talk", "course": "lab"})
        sid = created["id"]
        u1 = default_session_store().append(sid, "user", {"content": "RPC hello world"})

        listed = invoke("harness.sessions.list", {"query": "hello"})
        self.assertEqual([x["id"] for x in listed], [sid])

        renamed = invoke("harness.sessions.rename", {"id": sid, "title": "Renamed via RPC"})
        self.assertEqual(renamed["title"], "Renamed via RPC")

        pinned = invoke("harness.sessions.pin", {"id": sid, "on": True})
        self.assertTrue(pinned["pinned"])

        forked = invoke("harness.sessions.fork", {"id": sid, "entry_id": u1["id"]})
        self.assertEqual(forked["parent_session"], sid)

        exported = invoke("harness.sessions.export", {"id": sid, "fmt": "md"})
        self.assertIn("Renamed via RPC", exported["content"])

        deleted = invoke("harness.sessions.delete", {"id": sid})
        self.assertTrue(deleted["deleted"])

    def test_settings_summary_and_courses_and_workspace_peek(self):
        rpc.load_modules("host")
        ctx = rpc.Ctx()

        def invoke(name, args=None):
            events = list(rpc.call(name, args or {}, ctx))
            self.assertEqual(events[-1][0], "end")
            return events[-1][1]

        created_course = invoke("harness.courses.create", {"title": "Audio Lab", "folder": str(self.root / "courses")})
        cid = created_course["id"]
        self.assertEqual(created_course["title"], "Audio Lab")

        s = invoke("harness.sessions.create", {
            "title": "Latency Check",
            "course": cid,
            "settings": {"gen": {"temperature": 0.6, "top_p": 0.95, "max_new_tokens": 4096}, "reasoning": "on"},
        })
        self.assertIn("temp 0.6", s["settings_summary"])
        self.assertIn("think on", s["settings_summary"])

        listed_courses = invoke("harness.courses.list")
        self.assertEqual(listed_courses["active"], cid)
        self.assertTrue(any(c["id"] == cid and c["count"] == 1 for c in listed_courses["courses"]))

        sel = invoke("harness.courses.select", {"id": ""})
        self.assertEqual(sel["active"], "")

        ws = self.root / "sample_proj"
        ws.mkdir(parents=True, exist_ok=True)
        (ws / "app.py").write_text("print(1)\n", encoding="utf-8")
        (ws / "README.md").write_text("# Sample\n", encoding="utf-8")
        (ws / ".env").write_text("SECRET=1\n", encoding="utf-8")
        (ws / "hf2.txt").write_text("hf_secret\n", encoding="utf-8")
        peek = invoke("harness.workspace.peek", {"folder": str(ws)})
        names = [e["name"] for e in peek["entries"]]
        self.assertIn("app.py", names)
        self.assertIn("README.md", names)
        self.assertNotIn(".env", names)
        self.assertNotIn("hf2.txt", names)
        self.assertTrue(peek["hints"]["has_python"])
        self.assertTrue(peek["hints"]["has_readme"])

        # Talk lifecycle status derivation (pending -> done -> interrupted -> error) and move_course.
        s2 = invoke("harness.sessions.create", {"title": "Open talk", "course": ""})
        sid2 = s2["id"]
        ss = default_session_store()
        ss.append(sid2, "user", {"content": "Start"})
        self.assertEqual([x for x in invoke("harness.sessions.list") if x["id"] == sid2][0]["status"], "pending")
        ss.append(sid2, "assistant", {"content": "Finished", "finish_reason": "stop"})
        self.assertEqual([x for x in invoke("harness.sessions.list") if x["id"] == sid2][0]["status"], "done")
        ss.append(sid2, "assistant", {"content": "Stopped", "finish_reason": "cancelled"})
        self.assertEqual([x for x in invoke("harness.sessions.list") if x["id"] == sid2][0]["status"], "interrupted")
        ss.append(sid2, "tool_result", {"call_id": "c1", "name": "run_shell", "content": "err", "is_error": True})
        self.assertEqual([x for x in invoke("harness.sessions.list") if x["id"] == sid2][0]["status"], "error")

        moved = invoke("harness.sessions.move_course", {"id": sid2, "course": cid})
        self.assertEqual(moved["course"], cid)
        self.assertEqual(moved["previous_course"], "")
        self.assertEqual([x["id"] for x in invoke("harness.sessions.list", {"course": cid}) if x["id"] == sid2], [sid2])


if __name__ == "__main__":
    unittest.main()
