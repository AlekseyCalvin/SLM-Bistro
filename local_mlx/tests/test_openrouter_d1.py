"""D1 catalog/account/routing/embedding/decision fixtures; no network and no key access."""
from __future__ import annotations

import base64
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import threading
import types
import unittest
from unittest import mock

_SCRATCH = Path(tempfile.mkdtemp(prefix="bistro-or-d1-"))
os.environ["BISTRO_SETTINGS_DIR"] = str(_SCRATCH / "settings")
os.environ["BISTRO_LOCAL_ROOT"] = str(_SCRATCH / "root")
os.environ["BISTRO_WORK_DIR"] = str(_SCRATCH / "work")
os.environ["BISTRO_NO_MLX"] = "1"
REPO = Path(__file__).resolve().parents[2]
for p in (str(REPO), str(REPO / "local_mlx")):
    if p not in sys.path:
        sys.path.insert(0, p)
FIX = REPO / "local_mlx/tests/fixtures/openrouter"


def fixture(name):
    return json.loads((FIX / name).read_text())


def fetch(url, key="", timeout=12, method="GET", body=None):
    if "/models?output_modalities=all" in url:
        return fixture("d1_catalog.json")
    if "/endpoints/zdr" in url:
        return fixture("d1_zdr.json")
    if "/providers" in url:
        return fixture("d1_providers.json")
    if url.endswith("/models/vendor/chat%3Afree/endpoints"):
        return fixture("d1_endpoints.json")
    if url.endswith("/embeddings/models"):
        return {"data": [r for r in fixture("d1_catalog.json")["data"] if r["id"] == "vendor/embed"]}
    if url.endswith("/embeddings"):
        return fixture("d1_embeddings.json")
    if url.startswith("https://openrouter.ai/api/v1/generation?"):
        return fixture("d1_generation.json")
    raise AssertionError(url)


class CatalogTests(unittest.TestCase):
    def setUp(self):
        from bistro_local import openrouter_free as orf
        self.orf = orf
        orf.invalidate_cache()

    def test_full_catalog_filters_and_model_detail(self):
        rows = self.orf.build_full_catalog(fixture("d1_catalog.json"), fixture("d1_zdr.json"),
                                           fixture("d1_providers.json"), {"vendor/chat:free": fixture("d1_endpoints.json")})["models"]
        by_id = {r["id"]: r for r in rows}
        self.assertEqual(set(by_id), {"vendor/chat:free", "vendor/embed", "vendor/image", "vendor/video"})
        chat = by_id["vendor/chat:free"]
        self.assertTrue(chat["can_chat"] and chat["can_decide"] and chat["has_audio_input"])
        self.assertEqual(chat["zdr"], "partial")
        self.assertEqual(chat["metrics"]["uptime"], 99.9)
        self.assertEqual(chat["metrics"]["throughput"], 85.2)
        self.assertEqual(chat["endpoints"][0]["supports_implicit_caching"], True)
        selected = self.orf.filter_catalog(rows, {"input_modalities": "audio", "supported_parameters": "logprobs",
                                                  "min_uptime": 99, "min_throughput": 80, "max_prompt_price": 0})
        self.assertEqual([r["id"] for r in selected], ["vendor/chat:free"])
        self.assertEqual(self.orf.filter_catalog(rows, {"free": "paid"})[0]["id"], "vendor/embed")
        self.assertNotIn("vendor/video", [r["id"] for r in self.orf.filter_catalog(rows, {"kind": "chat"})])
        self.assertEqual(self.orf.filter_catalog(rows, {"sort": "free"})[0]["id"], "vendor/chat:free")

    def test_catalog_route_data_and_free_view_use_pins(self):
        with mock.patch.object(self.orf, "_fetch_json", side_effect=fetch), \
             mock.patch.dict(os.environ, {"OPENROUTER_API_KEY": "unit-secret"}), \
             mock.patch.object(self.orf, "pinned_models", return_value=["vendor/image"]):
            data = self.orf.get_catalog()
            self.assertEqual(data["total"], 4)
            free = self.orf.get_free_models()
            self.assertEqual({r["id"] for r in free["models"]}, {"vendor/chat:free", "vendor/image"})
            self.assertTrue(next(r for r in free["models"] if r["id"] == "vendor/image")["pinned"])
            detail = self.orf.get_model("vendor/chat:free")
            self.assertEqual(len(detail["endpoints"]), 2)
            self.assertEqual(detail["pricing"]["prompt"], 0.0)

    def test_routing_is_sanitized_and_serialized(self):
        value = self.orf.save_routing({"provider_order": ["Vendor Cloud", "Vendor Cloud"], "allow_fallbacks": False,
                                       "zdr": True, "data_collection": "deny", "sort": "latency",
                                       "models": ["vendor/chat:free", "vendor/chat:free"]})
        self.assertEqual(value["provider_order"], ["Vendor Cloud"])
        self.assertEqual(value["models"], ["vendor/chat:free"])
        body = self.orf.provider_request_options()
        self.assertEqual(body["provider"]["sort"], "latency")
        self.assertFalse(body["provider"]["allow_fallbacks"])
        with self.assertRaises(ValueError):
            self.orf.save_routing({"sort": "random"})

    def test_generation_normalization_and_recent_receipt(self):
        row = self.orf.normalize_generation(fixture("d1_generation.json"))
        self.assertEqual((row["cost"], row["prompt_tokens"], row["completion_tokens"]), (0.000123, 42, 12))
        self.assertEqual((row["reasoning_tokens"], row["cached_tokens"]), (5, 8))
        self.assertEqual((row["latency"], row["generation_time"]), (1.25, 0.8))
        self.orf.remember_generation(row)
        self.assertEqual(self.orf.recent_generations()[0]["id"], "gen-fixture-123")
        self.assertNotIn("raw", self.orf.recent_generations()[0])

    def test_page_only_routes_are_installed(self):
        server = types.SimpleNamespace(ROUTES={}, PAGE_ONLY=set(), LONG_ROUTES=set())
        self.orf.install_routes(server)
        self.assertIn("/api/openrouter/catalog", server.ROUTES)
        self.assertIn("/api/openrouter/embeddings", server.PAGE_ONLY)
        self.assertIn("/api/openrouter/model", server.LONG_ROUTES)


class EmbeddingTests(unittest.TestCase):
    def test_api_client_batches_and_returns_usage(self):
        from bistro_local import openrouter_free as orf
        with mock.patch.object(orf, "api_request", return_value=fixture("d1_embeddings.json")) as call:
            row = orf.embed("vendor/embed", ["a", "b"], dimensions=2)
        self.assertEqual(row["embeddings"], [[3.0, 4.0], [0.0, 2.0]])
        self.assertEqual(row["usage"]["prompt_tokens"], 7)
        self.assertEqual(call.call_args.kwargs["body"]["dimensions"], 2)

    def test_representation_dispatch_preserves_chat_and_normalizes(self):
        import numpy as np
        from bistro_local import representations as R
        engine = R.Engine()
        meta = {"can_embed": True, "architecture": {"input_modalities": ["text"]}, "pricing": {},
                "supported_parameters": ["dimensions"]}
        with mock.patch("bistro_local.openrouter_free.get_model", return_value=meta), \
             mock.patch("bistro_local.openrouter_free.embed", side_effect=[
                 {"embeddings": [[3.0, 4.0]], "dimensions": 2, "usage": {"prompt_tokens": 3}},
                 {"embeddings": [[0.0, 2.0]], "dimensions": 2, "usage": {"prompt_tokens": 4}},
             ]) as embed, mock.patch("bistro_local.dual.DUAL.unload_all") as unload:
            values = engine.embed("openrouter:vendor/embed", ["a", "b"], batch_size=1, dimensions=2)
        self.assertEqual(embed.call_count, 2)
        unload.assert_not_called()
        np.testing.assert_allclose(values, [[0.6, 0.8], [0.0, 1.0]], atol=1e-6)
        self.assertEqual(engine.last["backend"], "openrouter")
        self.assertEqual(engine.last["prompt_tokens"], 7)
        self.assertEqual(engine.current.backend, "openrouter")


class ConsumerTests(unittest.TestCase):
    def test_course_and_retrieval_accept_api_embedding_ids(self):
        import numpy as np
        from bistro_local import course_vectors, representations, retrieval
        self.assertEqual(course_vectors.cached_source("openrouter:vendor/embed"), "openrouter:vendor/embed")
        with tempfile.TemporaryDirectory(prefix="or-d1-retrieval-") as td:
            doc = Path(td) / "doc.txt"
            doc.write_text("A cat sleeps on the windowsill.")
            def embed(model, texts, backend="auto", **kwargs):
                return np.asarray([[1.0, 0.0] for _ in texts], dtype=np.float32)
            with mock.patch.object(representations.ENGINE, "embed", side_effect=embed):
                config = retrieval.build("or-d1", [str(doc)], "openrouter:vendor/embed", backend="auto", embed=embed)
                self.assertEqual(config["provider"], "openrouter")
                hits = retrieval.search("or-d1", "cat", embed=embed)
                self.assertEqual(hits[0]["source"], str(doc.resolve()))

    def test_retrieval_rebuilds_when_requested_backend_changes(self):
        import numpy as np
        from bistro_local import representations, retrieval
        with tempfile.TemporaryDirectory(prefix="or-d1-retrieval-") as td:
            doc = Path(td) / "doc.txt"; doc.write_text("database records")
            def embed(model, texts, backend="auto", **kwargs):
                return np.asarray([[1.0, 0.0] for _ in texts], dtype=np.float32)
            with mock.patch.object(representations.ENGINE, "embed", side_effect=embed):
                first = retrieval.build("or-d1-backend", [str(doc)], "openrouter:vendor/embed", backend="auto", embed=embed)
                second = retrieval.build("or-d1-backend", [str(doc)], "openrouter:vendor/embed", backend="openrouter", embed=embed)
            self.assertEqual(first["skipped_files"], 0)
            self.assertEqual(second["backend"], "openrouter")
            self.assertGreater(second["embedded_chunks"], 0)


class DecisionTests(unittest.TestCase):
    def test_question_types_and_calibration_math(self):
        from bistro_local import decisions as D
        _p, options, kind, schema = D._question("sentiment", {"type": "choice", "criteria": ["positive", "negative"]}, "state")
        self.assertEqual((options, kind), (["positive", "negative"], "choice"))
        self.assertEqual(schema["enum"], options)
        result = D.calibrate_scores([{"scores": [2.0, 0.0], "target": 0, "type": "choice"},
                                     {"scores": [0.0, 2.0], "target": 0, "type": "choice"}])
        self.assertTrue(result["available"])
        self.assertEqual(result["n_evaluated"], 2)
        self.assertGreaterEqual(result["ece_after"], 0)
        self.assertFalse(D.calibrate_scores([])["available"])

    def test_logprobs_require_complete_option_coverage(self):
        from bistro_local import decisions as D
        scores = D._logprob_scores(["positive", "negative", "neutral"], fixture("d1_decision_logprobs.json"))
        self.assertIsNotNone(scores)
        self.assertAlmostEqual(scores[0], -0.1)
        self.assertIsNone(D._logprob_scores(["positive", "other"], fixture("d1_decision_logprobs.json")))

    def test_remote_logprob_prediction_uses_shared_stream(self):
        from bistro_local import decisions as D
        bundle = types.SimpleNamespace(meta={"supported_parameters": ["logprobs"], "top_provider": {}})
        with mock.patch("bistro_local.remote.load", return_value=bundle), \
             mock.patch("bistro_local.decisions._remote_collect", return_value=("positive", "", {"logprobs": fixture("d1_decision_logprobs.json")})):
            row = D.predict("openrouter:vendor/chat:free", "good", {"sentiment": {"type": "choice", "criteria": ["positive", "negative", "neutral"]}}, "openrouter")
        self.assertEqual(row["decisions"]["sentiment"]["answer"], "positive")
        self.assertAlmostEqual(sum(row["decisions"]["sentiment"]["probabilities"].values()), 1.0, places=3)
        self.assertEqual(row["method"], "openrouter logprobs")

    def test_structured_fallback_never_invents_confidence(self):
        from bistro_local import decisions as D
        bundle = types.SimpleNamespace(meta={"supported_parameters": ["structured_outputs"], "top_provider": {}})
        with mock.patch("bistro_local.remote.load", return_value=bundle), \
             mock.patch("bistro_local.decisions._structured_once", return_value=({"sentiment": "positive"}, {})):
            row = D.predict("openrouter:vendor/chat:free", "good", {"sentiment": {"type": "choice", "criteria": ["positive", "negative"]}}, "openrouter")
        item = row["decisions"]["sentiment"]
        self.assertEqual(item["answer"], "positive")
        self.assertIsNone(item["confidence"])
        self.assertIsNone(item["probabilities"])
        self.assertIn("uncalibrated", row["calibration_caveat"])


class MediaAndHookTests(unittest.TestCase):
    def test_audio_attachments_are_kept_out_of_text_and_detected(self):
        from bistro_local.harness import loop
        with tempfile.TemporaryDirectory(prefix="or-d1-audio-") as td:
            audio = Path(td) / "speech.wav"; audio.write_bytes(b"RIFF\x00\x00")
            norm, _folders, text = loop._prepare_attachments([{"kind": "file", "path": str(audio)}])
            self.assertEqual(norm[0]["bytes"], 6)
            self.assertEqual(text, "")
            self.assertEqual(loop._attached_audio(norm), [str(audio.resolve())])

    def test_remote_message_encoder_converts_audio_paths(self):
        from bistro_local import remote
        with tempfile.TemporaryDirectory(prefix="or-d1-audio-") as td:
            audio = Path(td) / "speech.wav"; audio.write_bytes(b"RIFFdata")
            row = remote._openai_messages([{"role": "user", "content": [
                {"type": "text", "text": "transcribe"}, {"type": "input_audio", "path": str(audio)}]}])
            part = row[0]["content"][1]
            self.assertEqual(part["type"], "input_audio")
            self.assertEqual(part["input_audio"]["format"], "wav")
            self.assertTrue(base64.b64decode(part["input_audio"]["data"]).startswith(b"RIFF"))

    def test_shared_page_hooks_are_present(self):
        talk = (REPO / "local_mlx/bistro_local/web/js/talk.js").read_text()
        form = (REPO / "local_mlx/bistro_local/web/js/jsonform.js").read_text()
        self.assertIn("UI.modelPageActions?.", talk)
        self.assertIn("UI.turnUsage?.", talk)
        self.assertIn("'bistro.openrouter-decision-samples'", form)


class RequestAndNotesTests(unittest.TestCase):
    def test_routing_logprobs_and_modalities_reach_request(self):
        from bistro_local import remote
        b = remote.RemoteBundle("openrouter:vendor/image", "openrouter", "vendor/image",
                                meta={"supported_parameters": ["logprobs", "modalities", "structured_outputs"]})
        req = remote._Request(logprobs=True, top_logprobs=20, modalities=("text", "image"),
                              image_config={"aspect_ratio": "16:9"}, provider={"zdr": True}, models=("vendor/chat:free",))
        body, extra = remote._openai_body(b, [{"role": "user", "content": "draw"}], req, [])
        self.assertTrue(body["logprobs"])
        self.assertEqual(body["top_logprobs"], 20)
        self.assertEqual(body["modalities"], ["text", "image"])
        self.assertEqual(extra["models"], ["vendor/chat:free"])
        self.assertTrue(extra["provider"]["zdr"])

    def test_chat_image_output_is_preserved_as_rendered_markdown(self):
        from bistro_local import remote, serve
        bundle = remote.RemoteBundle("openrouter:vendor/image", "openrouter", "vendor/image",
                                     meta={"supported_parameters": ["modalities"]})
        row = types.SimpleNamespace(usage=None, choices=[types.SimpleNamespace(
            finish_reason="stop", delta=types.SimpleNamespace(content=None, images=[{"image_url": {"url": "data:image/png;base64,AA=="}}]))])
        class Stream:
            def __init__(self, rows): self.rows = iter(rows)
            def __iter__(self): return self.rows
            def close(self): pass
        class Client:
            base_url = remote.OR_BASE
            class chat:
                class completions:
                    @staticmethod
                    def create(**kwargs): return Stream([row])
        req = serve.GenReq(messages=[{"role": "user", "content": "draw"}], bundle=bundle,
                           modalities=["text", "image"], max_tokens=16)
        with mock.patch.object(remote, "client", return_value=Client()), mock.patch.object(remote, "_refresh_quota"):
            events = list(remote.generate_events(bundle, req, threading.Event()))
        done = next(v for k, v in events if k == "done")
        self.assertIn("![Generated image](data:image/png;base64,AA==)", done.text)
        self.assertEqual(done.runtime_stats["images"][0]["image_url"]["url"], "data:image/png;base64,AA==")

    def test_serving_exposes_public_generation_and_logprob_metadata(self):
        from bistro_local import serve
        out = serve.GenOut(runtime_stats={"generation_id": "gen-fixture-123", "generation_url": "https://example.test/g",
                                          "cost": 0.0001, "provider": "Vendor", "reasoning_tokens": 2,
                                          "logprobs": [{"content": [{"token": "yes", "logprob": -0.1}]}]})
        self.assertEqual(serve._provider_meta(out)["generation_id"], "gen-fixture-123")
        self.assertEqual(serve._oa_logprobs(out)["content"][0]["token"], "yes")

    def test_every_new_control_has_a_compiled_note(self):
        from local_mlx.packaging import build_notes
        notes = build_notes.compile_notes()
        keys = [
            "bistro.openrouter-catalog-search", "bistro.openrouter-catalog-filters", "bistro.openrouter-model-page",
            "bistro.openrouter-model-actions", "bistro.openrouter-pin", "bistro.openrouter-account",
            "bistro.openrouter-routing-order", "bistro.openrouter-routing-fallbacks", "bistro.openrouter-routing-privacy",
            "bistro.openrouter-routing-sort", "bistro.openrouter-model-fallbacks", "bistro.openrouter-generations",
            "bistro.openrouter-generation-lookup", "bistro.openrouter-turn-receipt", "bistro.openrouter-embeddings",
            "bistro.openrouter-embedding-batch", "bistro.openrouter-embedding-dimensions",
        ]
        self.assertTrue(all(k in notes and len(notes[k]["md"]) > 80 for k in keys))


if __name__ == "__main__":
    unittest.main()
