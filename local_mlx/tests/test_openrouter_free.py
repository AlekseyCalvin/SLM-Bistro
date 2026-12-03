"""Offline unit tests for OpenRouter free model catalog, retention, caching, popover status, and load path."""
from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import tempfile
import threading
import time
import types
import unittest
from unittest import mock

_SCRATCH = Path(tempfile.mkdtemp(prefix="bistro-or-test-"))
os.environ["BISTRO_SETTINGS_DIR"] = str(_SCRATCH / "settings")
os.environ["BISTRO_LOCAL_ROOT"] = str(_SCRATCH / "root")
os.environ["BISTRO_NO_MLX"] = "1"

REPO_ROOT = Path(__file__).resolve().parents[2]
LOCAL_MLX = REPO_ROOT / "local_mlx"
for p in (str(REPO_ROOT), str(LOCAL_MLX)):
    if p not in sys.path:
        sys.path.insert(0, p)

FIXTURES = LOCAL_MLX / "tests" / "fixtures" / "openrouter"


def _load_fixture(name: str) -> dict:
    return json.loads((FIXTURES / name).read_text(encoding="utf-8"))


class TestOpenRouterFreeCatalog(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.models = _load_fixture("models_all.json")
        cls.zdr = _load_fixture("zdr.json")
        cls.providers = _load_fixture("providers.json")
        cls.endpoints = {
            "google/gemma-4-31b-it:free": _load_fixture("endpoints_google_gemma-4-31b-it_free.json"),
            "inclusionai/ling-3.2-flash:free": _load_fixture("endpoints_inclusionai_ling-3.2-flash_free.json"),
            "nvidia/nemotron-3.5-super-vl:free": _load_fixture("endpoints_nvidia_nemotron-3.5-super-vl_free.json"),
        }

    def setUp(self):
        from bistro_local import openrouter_free
        openrouter_free.invalidate_cache()

    def test_fixture_counts_and_chat_filtering(self):
        from bistro_local import openrouter_free as orf

        cat = orf.build_catalog(self.models, self.zdr, self.providers, self.endpoints, fetched_at=1700000000.0)
        self.assertEqual(cat["total_free"], 22)
        self.assertEqual(cat["chat_count"], 12)
        self.assertEqual(cat["other_free_count"], 10)
        self.assertEqual(
            cat["other_free_by_kind"],
            {"decisions": 3, "embeddings": 3, "speech": 2, "image": 1, "rerank": 1},
        )
        self.assertIn("10 other free models", cat["other_free_summary"])

        ids = {m["id"] for m in cat["models"]}
        # Free router + text & VLM chat models included
        self.assertIn("openrouter/free", ids)
        self.assertIn("google/gemma-4-31b-it:free", ids)
        self.assertIn("inclusionai/ling-3.2-flash:free", ids)
        self.assertIn("nvidia/nemotron-3.5-super-vl:free", ids)
        # Non-chat free models excluded (decisions, embeddings, speech, image, rerank)
        self.assertNotIn("perplexity/pplx-decider-v1.3:free", ids)
        self.assertNotIn("nvidia/nemotron-3.5-embed-1b:free", ids)
        self.assertNotIn("heygen/heygen-voice-1-turbo:free", ids)
        self.assertNotIn("recraft/recraft-v4.1-flash-v2:free", ids)
        self.assertNotIn("nvidia/nemotron-3.5-rerank-8b:free", ids)

        # Paid zero-token-price video/image models must NOT appear in free list
        for m in self.models["data"]:
            if not (m["id"].endswith(":free") or m["id"] == "openrouter/free"):
                self.assertFalse(orf.is_free_model(m), f"paid model wrongly marked free: {m['id']}")

    def test_vlm_context_providers_and_strict_zdr_matching(self):
        from bistro_local import openrouter_free as orf

        cat = orf.build_catalog(self.models, self.zdr, self.providers, self.endpoints)
        by_id = {m["id"]: m for m in cat["models"]}

        # Gemma 4 31B:free — VLM, 262K ctx, Google AI Studio, NOT ZDR on :free (paid base slug ZDR must not leak!)
        gemma = by_id["google/gemma-4-31b-it:free"]
        self.assertEqual(gemma["load_id"], "openrouter:google/gemma-4-31b-it:free")
        self.assertTrue(gemma["is_vlm"])
        self.assertEqual(gemma["context_length"], 262144)
        self.assertEqual(gemma["context_label"], "262K")
        self.assertEqual(gemma["zdr"], "no")
        self.assertEqual([p["name"] for p in gemma["providers"]], ["Google AI Studio"])
        self.assertEqual(gemma["providers"][0]["privacy_policy_url"], "https://cloud.google.com/terms/cloud-privacy-notice")

        # Ling 3.2 Flash:free — VLM, 1M ctx, Ant Digital
        ling = by_id["inclusionai/ling-3.2-flash:free"]
        self.assertTrue(ling["is_vlm"])
        self.assertEqual(ling["context_label"], "1M")
        self.assertEqual([p["name"] for p in ling["providers"]], ["Ant Digital"])
        self.assertIn("Privacy%20Policy", ling["providers"][0]["privacy_policy_url"])
        self.assertEqual(ling["zdr"], "no")

        # Nemotron 3.5 Super VL:free — VLM, 1M ctx, Nvidia, NOT ZDR on :free
        nem = by_id["nvidia/nemotron-3.5-super-vl:free"]
        self.assertTrue(nem["is_vlm"])
        self.assertEqual(nem["context_label"], "1M")
        self.assertEqual([p["name"] for p in nem["providers"]], ["Nvidia"])
        self.assertEqual(nem["providers"][0]["privacy_policy_url"], "https://www.nvidia.com/en-us/about-nvidia/privacy-policy/")
        self.assertEqual(nem["zdr"], "no")

        # Free Models Router — varies by provider
        router = by_id["openrouter/free"]
        self.assertTrue(router["is_router"])
        self.assertEqual(router["context_label"], "200K")
        self.assertEqual(router["zdr"], "varies")
        self.assertEqual(router["policy_url"], orf.PROVIDER_LOGGING_URL)

        # Synthetic exact-:free ZDR match IS recognized as Zero data retention
        zdr_plus = {"data": [*self.zdr["data"], {"model_id": "google/gemma-4-31b-it:free", "provider_name": "Google AI Studio"}]}
        cat2 = orf.build_catalog(self.models, zdr_plus, self.providers, self.endpoints)
        gemma2 = next(m for m in cat2["models"] if m["id"] == "google/gemma-4-31b-it:free")
        self.assertEqual(gemma2["zdr"], "yes")
        self.assertEqual(gemma2["retention_label"], "Zero data retention")
        self.assertTrue(gemma2["providers"][0]["zdr"])

    def test_video_model_with_zero_token_prices_is_excluded(self):
        from bistro_local import openrouter_free as orf

        synthetic_models = {
            "data": [
                {
                    "id": "vendor/paid-video-model",
                    "name": "Vendor: Paid Video",
                    "context_length": 4096,
                    "pricing": {"prompt": "0", "completion": "0", "request": "0.25"},
                    "architecture": {"input_modalities": ["text"], "output_modalities": ["video"]},
                },
                {
                    "id": "vendor/free-video:free",
                    "name": "Vendor: Free Video (free)",
                    "context_length": 4096,
                    "pricing": {"prompt": "0", "completion": "0"},
                    "architecture": {"input_modalities": ["text"], "output_modalities": ["video"]},
                },
            ]
        }
        cat = orf.build_catalog(synthetic_models, {"data": []}, self.providers, {})
        self.assertEqual(cat["total_free"], 1)
        self.assertEqual(cat["chat_count"], 0)
        self.assertEqual(cat["other_free_count"], 1)
        self.assertEqual(cat["other_free_by_kind"], {"video": 1})

    def test_cache_ttl_refresh_and_key_never_leaks(self):
        from bistro_local import openrouter_free as orf

        secret = "sk-or-v1-secret-test-value-never-leak"
        calls: list[str] = []

        def fake_fetch(url: str, key: str = "", timeout: float = 12.0):
            calls.append(url)
            if "/models?output_modalities=all" in url:
                return self.models
            if "/endpoints/zdr" in url:
                return self.zdr
            if "/providers" in url:
                return self.providers
            for mid, payload in self.endpoints.items():
                if mid.split("/", 1)[1].replace(":", "%3A") in url:
                    return payload
            return {"data": {"endpoints": []}}

        with mock.patch.dict(os.environ, {"OPENROUTER_API_KEY": secret}, clear=False), \
             mock.patch.object(orf, "_fetch_json", side_effect=fake_fetch):
            first = orf.get_free_models(force=False)
            self.assertFalse(first["cached"])
            n_first = len(calls)
            self.assertGreaterEqual(n_first, 3)

            # Second call within 10 minutes hits cache
            second = orf.get_free_models(force=False)
            self.assertTrue(second["cached"])
            self.assertEqual(len(calls), n_first)

            # Force refresh refetches
            third = orf.get_free_models(force=True)
            self.assertFalse(third["cached"])
            self.assertGreater(len(calls), n_first)

            # Expired cache (>10 minutes) refreshes automatically on open
            with orf._LOCK:
                orf._CACHE["fetched_at"] = time.time() - (orf.CACHE_TTL + 5)
            n_before_exp = len(calls)
            fourth = orf.get_free_models(force=False)
            self.assertFalse(fourth["cached"])
            self.assertGreater(len(calls), n_before_exp)

            # Key never appears in any returned payload
            self.assertNotIn(secret, json.dumps(fourth))
            self.assertNotIn(secret, json.dumps(orf.api_fyi()))

            # Model metadata index is populated for downstream load/facts
            meta = orf.lookup_model("openrouter:google/gemma-4-31b-it:free")
            self.assertIsNotNone(meta)
            self.assertEqual(meta["context_length"], 262144)
            self.assertIn("tools", meta["supported_parameters"])
            self.assertIn("reasoning", meta)
            self.assertIn("default_parameters", meta)

    def test_valid_vs_invalid_key_status_and_chrome_icons(self):
        from bistro_local.lean import registry as gr_reg
        gr_reg.install()
        from bistro_local import account, openrouter_free as orf
        from bistro_local.ui import chrome

        # Signed out -> not valid, data-or-valid="0"
        with mock.patch.dict(os.environ, {"OPENROUTER_API_KEY": ""}, clear=False), \
             mock.patch.object(account, "refresh_status", return_value={"user": None, "error": None, "source": ""}):
            account.OR_STATE.update(ok=False, label=None, error=None, checked=0.0)
            self.assertFalse(account.openrouter_valid())
            st = orf.status_payload()
            self.assertFalse(st["valid"])
            self.assertFalse(st["has_key"])
            html = chrome.icons_html()
            self.assertIn('data-or-valid="0"', html)
            with self.assertRaises(ValueError):
                orf._api_free({}, {})

        # Key present, but /api/v1/key returns an error -> NOT valid, data-or-valid="0"
        with mock.patch.dict(os.environ, {"OPENROUTER_API_KEY": "sk-or-v1-bad"}, clear=False), \
             mock.patch.object(account, "refresh_status", return_value={"user": None, "error": None, "source": ""}), \
             mock.patch("urllib.request.urlopen", side_effect=OSError("401 Unauthorized")):
            account.OR_STATE.update(ok=False, label=None, error=None, checked=0.0)
            self.assertFalse(account.openrouter_valid(force=True))
            st = orf.status_payload()
            self.assertTrue(st["has_key"])
            self.assertFalse(st["valid"])
            self.assertIn("401", st["error"])
            self.assertIn('data-or-valid="0"', chrome.icons_html())
            self.assertIn("Key not verified", chrome._or_md())

        # Valid key -> /api/v1/key succeeds -> valid=True, data-or-valid="1"
        class _Resp:
            def __enter__(self): return self
            def __exit__(self, *a): return False
            def read(self):
                return json.dumps({"data": {"label": "sk-or-v1-abc...def", "usage": 0.0, "limit": 10.0, "limit_remaining": 10.0, "is_free_tier": False}}).encode()

        with mock.patch.dict(os.environ, {"OPENROUTER_API_KEY": "sk-or-v1-good"}, clear=False), \
             mock.patch.object(account, "refresh_status", return_value={"user": None, "error": None, "source": ""}), \
             mock.patch("urllib.request.urlopen", return_value=_Resp()):
            account.OR_STATE.update(ok=False, label=None, error=None, checked=0.0)
            self.assertTrue(account.openrouter_valid(force=True))
            st = orf.status_payload()
            self.assertTrue(st["valid"])
            # OpenRouter's default label is a masked fragment of the key; no part of the key reaches the page.
            self.assertEqual(st["label"], "key")
            self.assertNotIn("sk-or-v1", json.dumps(st))
            self.assertIn('data-or-valid="1"', chrome.icons_html())
            self.assertIn("Connected", chrome._or_md())

    def test_ui_wording_rules(self):
        from bistro_local import openrouter_free as orf

        fyi = orf.api_fyi()
        blob = json.dumps(fyi)
        # Never the word "native", no platform-specific words, no emoji
        self.assertNotRegex(blob.lower(), r"\bnative\b")
        self.assertNotRegex(blob.lower(), r"\b(macos|keychain|windows|linux)\b")
        self.assertIn("https://openrouter.ai/keys", blob)
        self.assertIn("50 requests/day", fyi["quota_note"])
        self.assertIn("1,000 requests/day", fyi["quota_note"])
        self.assertIn("$10", fyi["quota_note"])

    def test_typed_openrouter_load_and_stream_path(self):
        from bistro_local import dual, model_facts, registration, remote, serve
        from bistro_local.engine import generate as egen, host as ehost, launch_plan as elp, rpc as erpc

        repo = "openrouter:google/gemma-4-31b-it:free"
        self.assertEqual(remote.parse(repo), ("openrouter", "google/gemma-4-31b-it:free"))
        self.assertEqual(registration.resolve(repo)["runtime"], "openrouter")
        self.assertEqual(model_facts.components(repo)["basis"], "openrouter API")
        self.assertEqual(ehost.facts(repo)["backend"], "remote")
        self.assertEqual(elp.plan(repo, {})["backend"], "remote")

        # Mock OpenAI streaming completion to test full generate_events -> engine.generate.stream path
        chunk1 = types.SimpleNamespace(
            usage=None,
            choices=[types.SimpleNamespace(finish_reason=None, delta=types.SimpleNamespace(content="Hello ", reasoning="", tool_calls=None))],
        )
        chunk2 = types.SimpleNamespace(
            usage=types.SimpleNamespace(prompt_tokens=12, completion_tokens=4),
            choices=[types.SimpleNamespace(finish_reason="stop", delta=types.SimpleNamespace(content="world!", reasoning="", tool_calls=None))],
        )

        class _FakeClient:
            class chat:
                class completions:
                    @staticmethod
                    def create(**kwargs):
                        assert kwargs["model"] == "google/gemma-4-31b-it:free"
                        return iter([chunk1, chunk2])

        with mock.patch.dict(os.environ, {"OPENROUTER_API_KEY": "sk-or-v1-test"}, clear=False), \
             mock.patch.object(remote, "client", return_value=_FakeClient()), \
             mock.patch.object(remote, "_refresh_quota"):
            receipt = erpc._load_model(erpc.LoadSpec(repo=repo))
            self.assertTrue(receipt["loaded"])
            self.assertEqual(receipt["repo"], repo)
            self.assertEqual(receipt["backend"], "remote")
            self.assertIsInstance(dual.DUAL.current, remote.RemoteBundle)
            self.assertEqual(serve._kind(dual.DUAL.current), "remote")

            events = list(egen.stream([{"role": "user", "content": "Say hi"}], egen.GenSettings(max_new_tokens=32)))
            texts = "".join(v for k, v in events if k == "text")
            done = [v for k, v in events if k == "done"]
            self.assertEqual(texts, "Hello world!")
            self.assertEqual(len(done), 1)
            self.assertEqual(done[0].prompt_tokens, 12)
            self.assertEqual(done[0].completion_tokens, 4)


if __name__ == "__main__":
    unittest.main()
