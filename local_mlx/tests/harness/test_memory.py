"""Tests for H3: layered MEMORY.md / AGENTS.md with hard budget, FTS5 search over notes + sessions,
memory_search / memory_write tools, global-write approval, host RPCs, and Phase 2 incremental retrieval.py."""
from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

LOCAL_MLX = Path(__file__).resolve().parents[2]
if str(LOCAL_MLX) not in sys.path:
    sys.path.insert(0, str(LOCAL_MLX))

from bistro_local import paths, retrieval, rpc
from bistro_local.harness.loop import AgentLoop, EngineAdapter
from bistro_local.harness.memory import (
    LARGE_CTX_CHAR_BUDGET,
    MAX_INDEX_LINES,
    SMALL_CTX_CHAR_BUDGET,
    MemoryStore,
)
from bistro_local.harness.sessions import SessionStore
from types import SimpleNamespace


class MemoryTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory(prefix="bistro_h3_")
        self.tmp = Path(self._tmp.name)
        self.settings = self.tmp / "settings"
        self.root = self.tmp / "root"
        self.work = self.tmp / "project_alpha"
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
        self.ms = MemoryStore(settings_dir=self.settings, session_store=self.ss)

    def tearDown(self):
        for k, v in self._orig_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        paths.SETTINGS_DIR, paths.ROOT = self._orig_paths
        self._tmp.cleanup()

    def test_hard_injection_budget_and_layered_notes(self):
        # Create huge AGENTS.md and MEMORY.md exceeding 200 lines & 8000 chars.
        (self.work / "AGENTS.md").write_text(
            "# Project Alpha Rules\n" + "\n".join(f"- Rule {i}: " + ("x" * 60) for i in range(300)),
            encoding="utf-8",
        )
        proj_idx = self.ms.project_index_path(cwd=str(self.work))
        proj_idx.parent.mkdir(parents=True, exist_ok=True)
        proj_idx.write_text(
            "# Memory Index\n" + "\n".join(f"- Fact {i}: " + ("y" * 50) for i in range(300)),
            encoding="utf-8",
        )
        self.ms.global_index_path().write_text("# Global\n- Prefer terse answers.\n", encoding="utf-8")

        # Small context (<= 16K): hard capped near SMALL_CTX_CHAR_BUDGET.
        small_block = self.ms.build_prompt_block(cwd=str(self.work), context_window=8192)
        self.assertIn("Project notes (AGENTS.md):", small_block)
        self.assertIn("Project memory (MEMORY.md):", small_block)
        self.assertLessEqual(len(small_block), SMALL_CTX_CHAR_BUDGET + 250)

        # Large context (>= 32K): gets larger budget up to LARGE_CTX_CHAR_BUDGET.
        large_block = self.ms.build_prompt_block(cwd=str(self.work), context_window=65536)
        self.assertGreater(len(large_block), len(small_block))
        self.assertLessEqual(len(large_block), LARGE_CTX_CHAR_BUDGET + 250)
        self.assertLessEqual(large_block.count("\n"), MAX_INDEX_LINES * 3)

    def test_memory_write_topic_and_fts_search_across_notes_and_sessions(self):
        # Write project index note, project topic note, and global note (with secret redaction).
        w1 = self.ms.write("Always run ruff before merging.", scope="project", cwd=str(self.work))
        self.assertTrue(w1["ok"])
        w2 = self.ms.write(
            "Use SQLite WAL with busy_timeout=5000 for concurrent readers; key=sk-secret-12345678901234567890",
            scope="project",
            topic="database",
            cwd=str(self.work),
        )
        self.assertTrue(Path(w2["path"]).name == "database.md")
        self.assertIn("[redacted]", Path(w2["path"]).read_text(encoding="utf-8"))
        # Index must link to database.md.
        self.assertIn("(database.md)", self.ms.project_index_path(cwd=str(self.work)).read_text(encoding="utf-8"))

        self.ms.write("User prefers metric units globally.", scope="global")

        # Add a past conversation in SessionStore.
        s = self.ss.create(title="Shader Debugging")
        self.ss.append(s["id"], "user", {"content": "Why did the WebGL fragment shader flicker?"})
        self.ss.append(s["id"], "assistant", {"content": "Precision mediump overflowed on large UVs; switch to highp."})

        # Search across all layers (notes + sessions).
        note_hits = self.ms.search("busy_timeout", scope="project", cwd=str(self.work))
        self.assertGreaterEqual(len(note_hits), 1)
        self.assertTrue(any(h["source"] == "note" and h["ref"].endswith("database.md") for h in note_hits))

        glob_hits = self.ms.search("metric units", scope="global")
        self.assertEqual(len(glob_hits), 1)
        self.assertEqual(glob_hits[0]["scope"], "global")

        sess_hits = self.ms.search("mediump", scope="all", cwd=str(self.work))
        self.assertTrue(any(h["source"] == "session" and h["session_id"] == s["id"] for h in sess_hits))

    def test_memory_tools_in_agent_loop_and_global_write_approval(self):
        asked: list[dict] = []
        s = self.ss.create(title="Prior Architecture Chat")
        self.ss.append(s["id"], "user", {"content": "What port does the owner app use?"})
        self.ss.append(s["id"], "assistant", {"content": "Port 7862 is reserved for the owner app."})

        step = {"n": 0}
        scripted = [
            '<tool_call>{"name": "memory_search", "arguments": {"query": "7862"}}</tool_call>',
            '<tool_call>{"name": "memory_write", "arguments": {"content": "Never touch port 7862.", "scope": "global"}}</tool_call>',
            '<tool_call>{"name": "memory_write", "arguments": {"content": "Project uses port 7891 for tests.", "scope": "project"}}</tool_call>',
            "Remembered! Port 7862 is reserved, and project tests use 7891.",
        ]

        def fake_stream(messages, settings, *, tools=None, cancel=None):
            txt = scripted[min(step["n"], len(scripted) - 1)]
            step["n"] += 1
            yield "text", txt
            yield "stats", {"prompt_tokens": 20, "completion_tokens": 10, "tps": 40.0, "ttft": 0.01}
            yield "done", SimpleNamespace(finish="stop", prompt_tokens=20, completion_tokens=10, tps=40.0, ttft=0.01)

        engine = EngineAdapter(stream_fn=fake_stream, context_window_fn=lambda: 8192)
        loop = AgentLoop(session_store=self.ss, engine=engine)

        # Deny global memory write, while project write succeeds without asking!
        def ask_fn(req):
            asked.append(req)
            return False, False

        events = list(loop.run_turn(
            session_id=None,
            message="Check our port notes and remember test port 7891.",
            settings={"cwd": str(self.work)},
            ask_fn=ask_fn,
        ))
        results = [e["result"] for e in events if e["type"] == "tool_result"]
        self.assertEqual(len(results), 3)
        self.assertIn("7862", results[0]["content"])
        self.assertTrue(results[1]["is_error"])  # global write asked & was denied
        self.assertEqual(len(asked), 1)
        self.assertEqual(asked[0]["tool"], "memory_write")
        self.assertFalse(results[2]["is_error"])  # project write succeeded without asking
        self.assertIn("7891", self.ms.project_index_path(cwd=str(self.work)).read_text(encoding="utf-8"))

    def test_host_memory_rpcs_and_zero_heavy_imports(self):
        code = (
            "import sys; "
            "import bistro_local.harness.sessions_rpc; "
            "import bistro_local.harness.memory; "
            "heavy = [m for m in ('torch', 'mlx', 'transformers', 'scipy') if m in sys.modules]; "
            "assert not heavy, f'Heavy modules imported on host: {heavy}'; "
            "print('MEM_HOST_CLEAN')"
        )
        env = dict(os.environ, PYTHONPATH=str(LOCAL_MLX))
        proc = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True)
        self.assertIn("MEM_HOST_CLEAN", proc.stdout)

        rpc.load_modules("host")
        ctx = rpc.Ctx()

        def invoke(name, args):
            evs = list(rpc.call(name, args, ctx))
            self.assertEqual(evs[-1][0], "end")
            return evs[-1][1]

        w = invoke("harness.memory.write", {"content": "RPC memory note about Qwen3.", "scope": "project", "cwd": str(self.work)})
        self.assertTrue(w["ok"])
        hits = invoke("harness.memory.search", {"query": "Qwen3", "scope": "project", "cwd": str(self.work)})
        self.assertEqual(len(hits), 1)
        ov = invoke("harness.memory.overview", {"cwd": str(self.work), "context_window": 8192})
        self.assertEqual(ov["budget_chars"], SMALL_CTX_CHAR_BUDGET)
        self.assertGreater(ov["injected_chars"], 0)

    def test_phase2_retrieval_incremental_hash_diff(self):
        f1 = self.work / "doc1.txt"
        f2 = self.work / "doc2.txt"
        f1.write_text("First document about quantum computing.", encoding="utf-8")
        f2.write_text("Second document about sourdough baking.", encoding="utf-8")

        embed_calls = []
        def fake_embed(_model, texts, backend="auto"):
            embed_calls.append(len(texts))
            # Deterministic simple bag-of-chars 8-dim vectors.
            vecs = []
            for t in texts:
                v = np.zeros(8, dtype=np.float32)
                for ch in t.lower():
                    v[ord(ch) % 8] += 1.0
                vecs.append(v)
            return np.stack(vecs)

        cfg1 = retrieval.build("inc_test", [str(f1), str(f2)], "fake-embed", embed=fake_embed)
        self.assertEqual(cfg1["count"], 2)
        self.assertEqual(cfg1["embedded_chunks"], 2)
        self.assertEqual(cfg1["skipped_files"], 0)

        # Rebuild with unchanged files: 0 chunks re-embedded!
        cfg2 = retrieval.build("inc_test", [str(f1), str(f2)], "fake-embed", embed=fake_embed)
        self.assertEqual(cfg2["count"], 2)
        self.assertEqual(cfg2["embedded_chunks"], 0)
        self.assertEqual(cfg2["skipped_files"], 2)

        # Modify f2 only: only f2 is re-embedded, f1 is skipped!
        f2.write_text("Updated second document about rye levain.", encoding="utf-8")
        cfg3 = retrieval.build("inc_test", [str(f1), str(f2)], "fake-embed", embed=fake_embed)
        self.assertEqual(cfg3["count"], 2)
        self.assertEqual(cfg3["embedded_chunks"], 1)
        self.assertEqual(cfg3["skipped_files"], 1)

        hits = retrieval.search("inc_test", "rye levain", k=2, embed=fake_embed)
        self.assertTrue(any("rye levain" in h["text"] for h in hits))


if __name__ == "__main__":
    unittest.main()
