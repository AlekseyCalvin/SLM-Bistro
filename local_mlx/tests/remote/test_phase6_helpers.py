"""Unit tests for check_prompts.py checker and ATHANOR adapter_merge / remote helpers."""
from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
LOCAL = HERE.parents[1]
if str(LOCAL) not in sys.path:
    sys.path.insert(0, str(LOCAL))
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import check_prompts as CP
from bistro_local.merge import adapter_merge, jobs, remote as merge_remote


class CheckPromptsTests(unittest.TestCase):
    def test_speculation_summary_weights_each_proposed_token(self):
        rows = [
            {"passed": True, "category": "logic", "speculative": {"method": "ngram", "drafted": 2, "accepted": 2}},
            {"passed": True, "category": "logic", "speculative": {"method": "ngram", "drafted": 8, "accepted": 2}},
            {"passed": True, "category": "logic", "speculative": {"method": "ngram", "drafted": 0, "accepted": 0}},
            {"passed": False, "category": "logic"},
        ]
        self.assertEqual(CP.summarize(rows)["speculative"], {
            "methods": ["ngram"], "requests": 3, "drafted": 10, "accepted": 4, "acceptance": 0.4,
        })
        self.assertIsNone(CP.summarize([rows[-1]])["speculative"])

    def test_prompts_json_valid(self):
        data = json.loads((HERE / "checkable_prompts.json").read_text(encoding="utf-8"))
        self.assertGreaterEqual(len(data["prompts"]), 30)
        cats = {p["category"] for p in data["prompts"]}
        self.assertTrue({"arithmetic", "date_weekday", "counting", "unit_conversion", "logic", "python_output"} <= cats)
        ids = [p["id"] for p in data["prompts"]]
        self.assertEqual(len(ids), len(set(ids)))

    def test_extract_and_check(self):
        self.assertEqual(CP.extract_answer("Reasoning...\n### Answer: Dan"), "Dan")
        self.assertEqual(CP.extract_answer("<think>abc</think>\n**Answer:** `$243$`"), "$243$")
        ok, ext = CP.check_answer({"expected": "243", "kind": "number"}, "Total is $243.\nAnswer: $243.00")
        self.assertTrue(ok, ext)
        ok, _ = CP.check_answer({"expected": "E, 7", "kind": "pair_ci"}, "Answer: 7, E")
        self.assertTrue(ok)
        ok, _ = CP.check_answer({"expected": "[25, 9, 1]", "kind": "py_list"}, "Answer: [25,9,1]")
        self.assertTrue(ok)
        ok, _ = CP.check_answer({"expected": "B", "kind": "choice_letter"}, "Answer: (B)")
        self.assertTrue(ok)
        ok, _ = CP.check_answer({"expected": "1 2 1 3", "kind": "tokens"}, "Answer: 1 2 1 4")
        self.assertFalse(ok)


class AdapterMergeTests(unittest.TestCase):
    def test_normalize_adapters(self):
        rows = adapter_merge.normalize_adapters([
            {"path": "org/a1", "weight": 1.0},
            {"path": "org/a2", "weight": 0.5},
            {"path": "", "weight": 1.0},
        ])
        self.assertEqual(rows, [{"path": "org/a1", "weight": 1.0}, {"path": "org/a2", "weight": 0.5}])
        with self.assertRaises(ValueError):
            adapter_merge.normalize_adapters([])

    def test_validate_adapter_merge_spec(self):
        spec = {
            "kind": "adapter_merge",
            "name": "qwen3-cyber",
            "base": "Qwen/Qwen3-8B",
            "adapters": [{"path": "remix3030303/cyber-qwen3-8b-agent-lora", "weight": 1.0}],
            "dtype": "bfloat16",
            "target": "remote:abc123",
            "push": True,
            "hub_repo": "AlekseyCalvin/test-merge",
            "hub_private": True,
        }
        self.assertEqual(jobs.validate(spec)["kind"], "adapter_merge")
        self.assertTrue(merge_remote.is_remote(spec))
        self.assertEqual(merge_remote.session_id_of(spec["target"]), "abc123")

        bad = {**spec, "hub_repo": "invalid-no-slash"}
        with self.assertRaises(ValueError):
            jobs.validate(bad)

    def test_athanor_routes_registered(self):
        from bistro_local.merge import api as mapi
        for route in ("/api/athanor/targets", "/api/athanor/upload", "/api/athanor/delete"):
            self.assertIn(route, mapi.ROUTES)

    def test_telemetry_quant_label_prefers_quantization(self):
        from unittest.mock import patch
        from bistro_local import frame_rpc
        fake_awq = {
            "loaded": True, "repo": "Qwen/Qwen3-8B-AWQ", "name": "Qwen3-8B-AWQ",
            "precision": "float16", "quantization": "auto_awq",
            "remote": {"label": "Colab T4"}, "backend": "remote:abc",
        }
        with patch("bistro_local.engine.state.read", return_value=fake_awq):
            st = frame_rpc._status()
        # "awq" is already in "Qwen3-8B-AWQ", so label is cleanly suppressed instead of misleading "fp16"
        self.assertEqual(st["quant_label"], "")
        self.assertEqual(st["runtime"], "Colab T4")

        fake_fp8 = {
            "loaded": True, "repo": "Qwen/Qwen3-8B", "name": "Qwen3-8B",
            "precision": "fp8", "quantization": "fp8",
            "remote": {"label": "Colab L4"}, "backend": "remote:def",
        }
        with patch("bistro_local.engine.state.read", return_value=fake_fp8):
            st2 = frame_rpc._status()
        self.assertEqual(st2["quant_label"], "fp8")

    def test_harness_loop_consumes_structured_done_calls(self):
        import tempfile
        from types import SimpleNamespace
        from bistro_local.harness.loop import AgentLoop, EngineAdapter
        from bistro_local.harness.sessions import SessionStore

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "index.txt").write_text("target=vault.txt\n", encoding="utf-8")
            (root / "vault.txt").write_text("CODE=42\n", encoding="utf-8")
            store = SessionStore(root / "sessions")
            rounds = []

            def fake_stream(messages, gen_settings, tools=None, cancel=None):
                rounds.append(len(messages))
                if len(rounds) == 1:
                    # Simulate vLLM Splitter returning tool call ONLY in done.calls (empty raw_text)
                    yield ("done", SimpleNamespace(
                        finish="tool_calls",
                        calls=[{"id": "c1", "name": "read_file", "arguments": {"path": "index.txt"}}],
                        prompt_tokens=100, completion_tokens=15, tps=30.0, ttft=0.1,
                    ))
                elif len(rounds) == 2:
                    yield ("done", SimpleNamespace(
                        finish="tool_calls",
                        calls=[{"id": "c2", "name": "read_file", "arguments": {"path": "vault.txt"}}],
                        prompt_tokens=150, completion_tokens=15, tps=30.0, ttft=0.1,
                    ))
                else:
                    yield ("text", "The code is 42.")
                    yield ("done", SimpleNamespace(
                        finish="stop", calls=[],
                        prompt_tokens=200, completion_tokens=6, tps=35.0, ttft=0.08,
                    ))

            adapter = EngineAdapter(
                stream_fn=fake_stream,
                model_spec_fn=lambda: {"repo_id": "Qwen/Qwen3-8B-AWQ", "context": 40960, "tools": True},
                tokenizer_fn=lambda: None,
            )
            loop = AgentLoop(engine=adapter, session_store=store)
            events = list(loop.run_turn(
                session_id=None,
                message="Find the code.",
                settings={"tools_enabled": True, "cwd": str(root), "max_rounds": 4, "gen": {"temperature": 0.0}},
            ))
            tc_evs = [e for e in events if e.get("type") == "tool_call"]
            tr_evs = [e for e in events if e.get("type") == "tool_result"]
            txt = "".join(e.get("delta", "") for e in events if e.get("type") == "text")
            self.assertEqual([e["call"]["name"] for e in tc_evs], ["read_file", "read_file"])
            self.assertEqual(len(tr_evs), 2)
            self.assertIn("42", txt)


if __name__ == "__main__":
    unittest.main()
