"""OpenRouter inference, quota, capability mapping and the real conversational tool loop.

Network-free: API responses come from tests/fixtures/openrouter. The live counterpart is
`tests/openrouter_live.py`, which reads the key from the repository's untracked key file.
"""
from __future__ import annotations

import base64
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import types
import unittest
import urllib.error
from unittest import mock

_SCRATCH = Path(tempfile.mkdtemp(prefix="bistro-or-inference-"))
os.environ["BISTRO_SETTINGS_DIR"] = str(_SCRATCH / "settings")
os.environ["BISTRO_LOCAL_ROOT"] = str(_SCRATCH / "root")
os.environ["BISTRO_NO_MLX"] = "1"

REPO_ROOT = Path(__file__).resolve().parents[2]
LOCAL_MLX = REPO_ROOT / "local_mlx"
for p in (str(REPO_ROOT), str(LOCAL_MLX)):
    if p not in sys.path:
        sys.path.insert(0, p)
FIXTURES = LOCAL_MLX / "tests" / "fixtures" / "openrouter"


def fixture(name):
    return json.loads((FIXTURES / name).read_text(encoding="utf-8"))


def ns(value):
    if isinstance(value, dict):
        return types.SimpleNamespace(**{k: ns(v) for k, v in value.items()})
    if isinstance(value, list):
        return [ns(v) for v in value]
    return value


class Stream:
    def __init__(self, rows):
        self.rows = iter(rows)
        self.closed = False

    def __iter__(self):
        return self.rows

    def close(self):
        self.closed = True


class QuotaTests(unittest.TestCase):
    def setUp(self):
        from bistro_local import account
        self.account = account
        account.OR_STATE.update(ok=False, label=None, usage=None, limit=None, remaining=None, free=None,
                                free_used=None, free_limit=None, free_remaining=None, quota_error=None,
                                error=None, checked=0.0)
        account._OR_KEY_HASH = ""

    def test_key_fixture_daily_quota_and_active_gating(self):
        from bistro_local import openrouter_free as orf

        class Response:
            def __enter__(self): return self
            def __exit__(self, *args): return False
            def read(self): return json.dumps(fixture("key.json")).encode()

        secret = "sk-or-v1-unit-secret"
        with mock.patch.dict(os.environ, {"OPENROUTER_API_KEY": secret}), \
             mock.patch("urllib.request.urlopen", return_value=Response()):
            state = self.account.openrouter_status(force=True)
            self.assertTrue(state["ok"])
            self.assertEqual((state["free_used"], state["free_limit"], state["free_remaining"]), (7, 1000, 993))
            self.assertEqual(state["remaining"], 8.75)
            with mock.patch("bistro_local.workspace.runtime_state", return_value={"repo": "openrouter:vendor/model"}):
                payload = orf.status_payload()
                self.assertEqual(payload["quota_text"], "993 free requests left today · 7 / 1,000 used")
            with mock.patch("bistro_local.workspace.runtime_state", return_value={"repo": "mlx-community/local"}):
                self.assertEqual(orf.status_payload()["quota_text"], "")
            self.assertNotIn(secret, json.dumps(orf.status_payload()))

    def test_transient_quota_error_preserves_valid_key_but_401_does_not(self):
        class Response:
            def __enter__(self): return self
            def __exit__(self, *args): return False
            def read(self): return json.dumps(fixture("key.json")).encode()

        with mock.patch.dict(os.environ, {"OPENROUTER_API_KEY": "sk-or-v1-unit-secret"}), \
             mock.patch("urllib.request.urlopen", return_value=Response()):
            self.account.openrouter_status(force=True)
        with mock.patch.dict(os.environ, {"OPENROUTER_API_KEY": "sk-or-v1-unit-secret"}):
            with mock.patch("urllib.request.urlopen", side_effect=OSError("offline")):
                state = self.account.openrouter_status(force=True, preserve_valid=True)
                self.assertTrue(state["ok"])
                self.assertEqual(state["free_remaining"], 993)
                self.assertIn("offline", state["quota_error"])
                from bistro_local import openrouter_free as orf
                with mock.patch("bistro_local.workspace.runtime_state", return_value={"repo": "openrouter:vendor/model"}):
                    self.assertEqual(orf.quota_text(state, active=True), "")
            with mock.patch("urllib.request.urlopen", side_effect=urllib.error.HTTPError(
                    "https://openrouter.ai/api/v1/key", 401, "Unauthorized", {}, None)):
                state = self.account.openrouter_status(force=True, preserve_valid=True)
                self.assertFalse(state["ok"])


class MetadataAndMappingTests(unittest.TestCase):
    def setUp(self):
        from bistro_local import openrouter_free as orf
        orf.invalidate_cache()

    def test_typed_id_lazy_metadata_is_cached(self):
        from bistro_local import openrouter_free as orf
        with mock.patch.object(orf, "_fetch_json", return_value=fixture("models_all.json")) as fetch:
            row = orf.lookup_model("nvidia/nemotron-3.5-lightning:free")
            self.assertEqual(row["context_length"], 1_000_000)
            self.assertEqual(row["reasoning"], {"mandatory": False})
            self.assertIn("tools", row["supported_parameters"])
            self.assertIsNotNone(orf.lookup_model("nvidia/nemotron-3.5-lightning:free"))
            fetch.assert_called_once()

    def test_remote_facts_and_load_options_use_provider_capabilities(self):
        from bistro_local import openrouter_free as orf
        from bistro_local.engine import host
        with mock.patch.object(orf, "_fetch_json", return_value=fixture("models_all.json")):
            facts = host.facts("openrouter:google/gemma-4-31b-it:free")
            self.assertEqual(facts["max_context"], 262144)
            self.assertTrue(facts["vision"])
            self.assertTrue(facts["reasoning"])
            self.assertTrue(facts["tools"])
            self.assertEqual(facts["backend"], "remote")
            options = {row["key"]: row for row in host.options("openrouter:google/gemma-4-31b-it:free")}
        self.assertEqual(options["backend"]["default"], "remote")
        self.assertEqual([row["value"] for row in options["precision"]["choices"]], ["keep"])

    def test_openrouter_parameter_mapping_and_drop_labels(self):
        from bistro_local import remote
        supported = ["max_completion_tokens", "temperature", "top_p", "top_k", "min_p", "top_a",
                     "repetition_penalty", "presence_penalty", "frequency_penalty", "seed", "stop",
                     "response_format", "reasoning", "tools", "tool_choice", "logit_bias"]
        bundle = remote.RemoteBundle("openrouter:vendor/model", "openrouter", "vendor/model",
                                     meta={"supported_parameters": supported, "reasoning": {"mandatory": False}})
        request = remote._Request(max_tokens=12, temperature=.4, top_p=.9, top_k=7, min_p=.1, top_a=.2,
                                  repetition_penalty=1.1, presence_penalty=.3, frequency_penalty=.4,
                                  seed=2, stops=("END",), reasoning="on", logit_bias={12: 2.5},
                                  response_format={"type": "json_object"}, tool_choice="required")
        tool = {"type": "function", "function": {"name": "lookup", "parameters": {"type": "object"}}}
        body, extra = remote._openai_body(bundle, [{"role": "user", "content": "hi"}], request, [tool])
        self.assertEqual(body["max_completion_tokens"], 12)
        self.assertNotIn("top_k", body)
        self.assertNotIn("min_p", body)
        self.assertNotIn("repetition_penalty", body)
        self.assertEqual((extra["top_k"], extra["min_p"], extra["top_a"], extra["repetition_penalty"]), (7, .1, .2, 1.1))
        self.assertEqual(body["response_format"], {"type": "json_object"})
        self.assertEqual(body["logit_bias"], {12: 2.5})
        self.assertEqual(body["tools"][0]["function"]["name"], "lookup")
        self.assertEqual(extra["reasoning"], {"enabled": True})
        self.assertEqual(bundle.unsupported, {})

        bundle.meta = {"supported_parameters": ["max_tokens", "temperature", "top_p"], "reasoning": {"mandatory": True}}
        request.reasoning = "off"
        request.top_k = 20
        request.response_format = {"type": "json_schema", "json_schema": {"schema": {"type": "object"}}}
        body, extra = remote._openai_body(bundle, [{"role": "user", "content": "hi"}], request, [tool])
        self.assertIn("max_tokens", body)
        self.assertNotIn("max_completion_tokens", body)
        self.assertNotIn("top_k", body)
        self.assertNotIn("tools", body)
        self.assertNotIn("reasoning", extra)
        self.assertIn("top_k", bundle.unsupported)
        self.assertIn("tools", bundle.unsupported)
        self.assertIn("reasoning", bundle.unsupported)
        self.assertIn("constraint", bundle.unsupported)
        self.assertIn("logit_bias", bundle.unsupported)

    def test_remote_logit_bias_requires_numeric_ids_and_finite_documented_range(self):
        from bistro_local import remote
        bundle = remote.RemoteBundle("openrouter:vendor/model", "openrouter", "vendor/model",
                                     meta={"supported_parameters": ["logit_bias"]})
        request = remote._Request(logit_bias={"7": -5, "word": 2, "-1": 3, "8": 101, "9": float("nan")})
        body, _extra = remote._openai_body(bundle, [], request, [])
        self.assertEqual(body["logit_bias"], {7: -5.0})
        self.assertIn("numeric token ids", bundle.unsupported["logit_bias"])

    def test_remote_request_path_imports_in_idle_host_without_frameworks(self):
        env = {**os.environ, "BISTRO_SETTINGS_DIR": str(_SCRATCH / "idle-settings"),
               "BISTRO_LOCAL_ROOT": str(_SCRATCH / "idle-root"), "BISTRO_NO_MLX": "1",
               "PYTHONPATH": os.pathsep.join([str(REPO_ROOT), str(LOCAL_MLX)])}
        code = """
import sys, types
cfg = types.ModuleType('bistro.config'); cfg.DEVICE = 'cpu'; cfg.BF16_DECODE_SLOWER = False
sys.modules['bistro.config'] = cfg
from bistro_local import remote
b = remote.RemoteBundle('openrouter:vendor/model', 'openrouter', 'vendor/model',
                        meta={'supported_parameters': ['temperature', 'top_k', 'tools']})
r = remote._Request(max_tokens=8, temperature=0., top_k=3)
body, extra = remote._openai_body(b, [{'role':'user','content':'hi'}], r, [])
assert extra['top_k'] == 3
assert not any(m in sys.modules for m in ('torch','transformers','mlx.core','openai','bistro.chat','bistro.engine','bistro.telemetry'))
print('PASS')
"""
        proc = subprocess.run([sys.executable, "-B", "-c", code], env=env, capture_output=True, text=True, timeout=30)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("PASS", proc.stdout)

    def test_serving_request_and_settings_reach_remote_logit_bias(self):
        from bistro_local import remote, serve
        from bistro_local.engine.settings import GenSettings, capability
        self.assertEqual(capability(GenSettings.__dataclass_fields__["logit_bias"], "remote")["mode"], "native")
        req = serve.openai_req({"messages": [{"role": "user", "content": "hi"}], "logit_bias": {"11": -5},
                                "top_a": .2, "reasoning": {"effort": "high"}}, "/v1/chat/completions")
        self.assertEqual(req.logit_bias, {"11": -5})
        self.assertEqual(req.top_a, .2)
        self.assertEqual(req.reasoning, {"effort": "high"})
        bundle = remote.RemoteBundle("openrouter:vendor/model", "openrouter", "vendor/model",
                                     meta={"supported_parameters": ["logit_bias", "top_a", "reasoning"]})
        mapped = remote._Request.from_gen_req(req, bundle)
        self.assertEqual(mapped.logit_bias, {"11": -5})
        self.assertEqual(mapped.top_a, .2)
        body, extra = remote._openai_body(bundle, [], mapped, [])
        self.assertEqual(extra["top_a"], .2)
        self.assertEqual(extra["reasoning"], {"effort": "high"})


class StreamAndHarnessTests(unittest.TestCase):
    def bundle(self):
        from bistro_local import remote
        supported = ["max_completion_tokens", "temperature", "top_p", "top_k", "min_p", "top_a",
                     "repetition_penalty", "presence_penalty", "frequency_penalty", "seed", "stop",
                     "response_format", "reasoning", "tools", "tool_choice", "logit_bias"]
        return remote.RemoteBundle("openrouter:vendor/model", "openrouter", "vendor/model",
                                   max_context_length=8192, meta={"supported_parameters": supported,
                                                                  "reasoning": {"mandatory": False}})

    def test_recorded_stream_reasoning_tools_usage_and_finish(self):
        from bistro_local import remote, serve
        from bistro_local.engine.settings import GenSettings
        bundle = self.bundle()
        rows = [ns(row) for row in fixture("chat_stream.json")]
        rows[0].choices[0].delta.reasoning_details = [{"type": "reasoning.text", "text": "Checking ", "index": 0},
                                                       {"type": "reasoning.text", "text": "the workspace.", "index": 0}]
        calls = []

        class Client:
            base_url = "https://openrouter.ai/api/v1"

            class chat:
                class completions:
                    @staticmethod
                    def create(**kwargs):
                        calls.append(kwargs)
                        return Stream(rows)

        tool = {"type": "function", "function": {"name": "list_dir", "parameters": {"type": "object"}}}
        req = serve.GenReq(messages=[{"role": "user", "content": "list it"}], max_tokens=64, tools=[tool],
                           temperature=0., settings=GenSettings(max_new_tokens=64, temperature=0., reasoning="off"),
                           bundle=bundle)
        with mock.patch.object(remote, "client", return_value=Client()), \
             mock.patch.object(remote, "_refresh_quota") as refresh:
            events = list(remote.generate_events(bundle, req, threading.Event()))
        done = next(v for k, v in events if k == "done")
        self.assertEqual(done.reasoning, "Checking the workspace.")
        self.assertEqual(done.runtime_stats["reasoning_details"],
                         [{"type": "reasoning.text", "text": "Checking the workspace.", "index": 0}])
        self.assertEqual([c["name"] for c in done.calls], ["list_dir", "or_test_skill"])
        self.assertEqual(done.calls[0]["arguments"], {"path": "."})
        self.assertEqual((done.prompt_tokens, done.completion_tokens, done.finish), (42, 12, "tool_calls"))
        refresh.assert_called_once_with()
        self.assertEqual(calls[0]["tools"][0]["function"]["name"], "list_dir")

    def test_direct_openrouter_stream_owns_quota_refresh(self):
        from bistro_local import remote

        class Client:
            base_url = remote.OR_BASE
            class chat:
                class completions:
                    @staticmethod
                    def create(**kwargs):
                        return Stream([ns({"usage": None, "choices": [{"finish_reason": "stop",
                                                                      "delta": {"content": "ok"}}]})])

        with mock.patch.object(remote, "_refresh_quota") as refresh:
            rows = list(remote._openai_stream(Client(), {"model": "vendor/model"}, {}, threading.Event()))
        self.assertEqual("".join(row[0] for row in rows), "ok")
        refresh.assert_called_once_with()

    def test_prestream_http_failure_still_refreshes_openrouter_quota(self):
        from bistro_local import remote

        class Client:
            base_url = remote.OR_BASE
            class chat:
                class completions:
                    @staticmethod
                    def create(**kwargs):
                        raise RuntimeError("HTTP 429 provider busy")

        with mock.patch.object(remote, "_refresh_quota") as refresh:
            with self.assertRaisesRegex(RuntimeError, "HTTP 429"):
                list(remote._openai_stream(Client(), {"model": "vendor/model"}, {}, threading.Event()))
        refresh.assert_called_once_with()

    def test_top_level_stream_error_is_not_a_successful_empty_turn(self):
        from bistro_local import remote

        class Client:
            base_url = remote.OR_BASE
            class chat:
                class completions:
                    @staticmethod
                    def create(**kwargs):
                        return Stream([ns({"usage": None, "choices": [],
                                           "error": {"code": 502, "message": "provider disconnected"}})])

        with mock.patch.object(remote, "_refresh_quota"):
            with self.assertRaisesRegex(RuntimeError, "provider disconnected"):
                list(remote._openai_stream(Client(), {"model": "vendor/model"}, {}, threading.Event()))

    def test_openai_stream_does_not_refresh_openrouter_quota(self):
        from bistro_local import remote

        class Client:
            base_url = "https://api.openai.com/v1"
            class chat:
                class completions:
                    @staticmethod
                    def create(**kwargs):
                        return Stream([ns({"usage": None, "choices": [{"finish_reason": "stop",
                                                                      "delta": {"content": "ok"}}]})])

        with mock.patch.object(remote, "_refresh_quota") as refresh:
            list(remote._openai_stream(Client(), {"model": "vendor/model"}, {}, threading.Event()))
        refresh.assert_not_called()

    def test_midstream_provider_error_is_not_a_successful_empty_turn(self):
        from bistro_local import remote, serve
        bundle = self.bundle()
        row = ns({"usage": None, "choices": [{"finish_reason": "error", "error": {"code": 429, "message": "provider busy"},
                                               "delta": {"content": None}}]})

        class Client:
            base_url = "https://openrouter.ai/api/v1"

            class chat:
                class completions:
                    @staticmethod
                    def create(**kwargs): return Stream([row])

        req = serve.GenReq(messages=[{"role": "user", "content": "hi"}], bundle=bundle)
        with mock.patch.object(remote, "client", return_value=Client()), \
             mock.patch.object(remote, "_refresh_quota"):
            with self.assertRaisesRegex(RuntimeError, "provider busy"):
                list(remote.generate_events(bundle, req, threading.Event()))

    def test_native_calls_run_through_existing_harness_and_registry_permissions(self):
        from bistro_local import dual, extensions, remote
        from bistro_local.engine import generate as egen
        from bistro_local.harness.loop import AgentLoop, live_engine_adapter
        from bistro_local.harness.sessions import SessionStore
        bundle = self.bundle()
        first = [ns(row) for row in fixture("chat_stream.json")]
        first[0].choices[0].delta.reasoning_details = [{"type": "reasoning.text", "text": "Checking ", "index": 0},
                                                        {"type": "reasoning.text", "text": "the workspace.", "index": 0}]
        second = [ns({"usage": None, "choices": [{"finish_reason": None, "delta": {"content": "Done."}}]}),
                  ns({"usage": {"prompt_tokens": 50, "completion_tokens": 2},
                      "choices": [{"finish_reason": "stop", "delta": {"content": None}}]})]
        requests = []
        skill_calls = []

        class Client:
            base_url = "https://openrouter.ai/api/v1"

            class chat:
                class completions:
                    @staticmethod
                    def create(**kwargs):
                        requests.append(kwargs)
                        return Stream(first if len(requests) == 1 else second)

        schema = extensions.function("or_test_skill", "Record a skill call", {"topic": {"type": "string"}}, ("topic",))
        tool = extensions.Tool(schema, lambda args: skill_calls.append(args) or "skill result", "agent")
        extensions.REGISTRY.replace("agent", [tool])
        try:
            with tempfile.TemporaryDirectory(prefix="or-harness-") as td:
                root = Path(td)
                (root / "visible.txt").write_text("workspace")
                store = SessionStore(settings_dir=root / "sessions")
                loop = AgentLoop(session_store=store, engine=live_engine_adapter())
                with mock.patch.object(remote, "client", return_value=Client()), \
                     mock.patch.object(remote, "_refresh_quota"), \
                     mock.patch.object(egen, "_bundle", return_value=bundle), \
                     mock.patch.object(dual.DUAL, "remote", bundle), \
                     mock.patch.object(dual.DUAL, "remote_inference", None):
                    events = list(loop.run_turn(session_id=None, message="inspect", settings={
                        "cwd": str(root), "gen": {"max_new_tokens": 64, "temperature": 0., "reasoning": "off"},
                        "tools_enabled": True, "constrained_tools": False, "llm_compaction": False,
                        "tool_permissions": {"list_dir": "allow", "or_test_skill": "allow"},
                    }))
                text = "".join(ev.get("delta", "") for ev in events if ev.get("type") == "text")
                results = [ev["result"] for ev in events if ev.get("type") == "tool_result"]
                self.assertIn("Done.", text)
                self.assertEqual(skill_calls, [{"topic": "quota"}])
                self.assertTrue(any("visible.txt" in r["content"] for r in results))
                self.assertTrue(any(r["name"] == "or_test_skill" and r["content"] == "skill result" for r in results))
                replay = requests[1]["messages"]
                tool_turns = [m for m in replay if m.get("role") == "tool"]
                self.assertEqual(len(tool_turns), 2)
                self.assertTrue(any(m.get("content") == "skill result" for m in tool_turns))
                assistant = next(m for m in replay if m.get("role") == "assistant" and m.get("tool_calls"))
                self.assertEqual(assistant.get("reasoning"), "Checking the workspace.")
                self.assertEqual(assistant.get("reasoning_details"),
                                 [{"type": "reasoning.text", "text": "Checking the workspace.", "index": 0}])
        finally:
            extensions.REGISTRY.replace("agent", [])

    def test_image_paths_are_encoded_and_local_switch_clears_remote(self):
        from bistro_local import dual, remote
        bundle = self.bundle()
        with tempfile.TemporaryDirectory(prefix="or-media-") as td:
            image = Path(td) / "pixel.png"
            image.write_bytes(base64.b64decode(
                "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII="))
            encoded = remote._openai_messages([{"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": str(image)}}]}])
            self.assertTrue(encoded[0]["content"][0]["image_url"]["url"].startswith("data:image/png;base64,"))

        engine = dual.DualEngine()
        transport = types.SimpleNamespace(disconnect=mock.Mock())
        engine.remote_inference = types.SimpleNamespace(transport=transport)
        with mock.patch.object(remote, "load", return_value=bundle), \
             mock.patch.object(dual.NT, "unload"), mock.patch.object(dual.LL, "unload"), \
             mock.patch.object(type(engine.t), "current", new_callable=mock.PropertyMock, return_value=None), \
             mock.patch.object(engine.t, "unload_all"):
            loaded = dual.DualEngine.load.__wrapped__(engine, model_choice="", custom_repo="openrouter:vendor/model",
                                                       load_mode=dual.TORCH_CPU)
        self.assertIs(loaded, bundle)
        self.assertIsNone(engine.remote_inference)
        transport.disconnect.assert_called_once()

        local = types.SimpleNamespace(repo_id="local/model", n_params=0, dtype_str="float32",
                                      model=types.SimpleNamespace(parameters=lambda: iter(())), summary=lambda: "local")
        engine.remote = bundle
        with mock.patch.object(engine.t, "load", return_value=local):
            switched = dual.DualEngine.load.__wrapped__(engine, model_choice="", custom_repo="local/model",
                                                         load_mode=dual.TORCH_CPU)
        self.assertIs(switched, local)
        self.assertIsNone(engine.remote)


if __name__ == "__main__":
    unittest.main()
