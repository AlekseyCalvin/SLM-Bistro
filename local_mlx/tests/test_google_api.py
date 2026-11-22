import json
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

from bistro_local import google_api as G, serve as S


class GoogleTests(unittest.TestCase):
    def test_impossible_and_empty_json_schemas_are_not_discarded(self):
        from bistro_local.structured import Spec
        for value in (False, {}):
            req = G.request({"generationConfig": {"responseJsonSchema": value}}, "fixture", "google")
            self.assertEqual(Spec.parse(req.response_format).value, value)

    def test_anthropic_current_structured_format_reaches_the_same_constraint(self):
        from bistro_local.structured import Spec
        body = {"messages": [{"role": "user", "content": "test"}], "output_config": {
            "format": {"type": "json_schema", "schema": {"const": {"ok": True}}}}}
        req = S.anthropic_req(body, "/v1/messages")
        self.assertEqual(Spec.parse(req.response_format).validate('{"ok":true}'), {"ok": True})
        with self.assertRaises(S.ApiError):
            S.anthropic_req({"output_config": {"format": {"type": "text"}}}, "/v1/messages")

    def test_first_token_timing_precedes_a_buffered_word_flush(self):
        import threading
        import time
        import torch
        from transformers import GenerationConfig
        from test_structured import tokenizer
        tok = tokenizer()
        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = torch.nn.Parameter(torch.ones(1))
                self.config = SimpleNamespace(is_encoder_decoder=False)
                self.generation_config = GenerationConfig(eos_token_id=0)
            def generate(self, input_ids, streamer, **kwargs):
                streamer.put(input_ids)
                generated = tok.encode("abc", add_special_tokens=False)
                for token in generated:
                    streamer.put(torch.tensor([token]))
                    time.sleep(0.02)
                streamer.end()
                return torch.tensor([input_ids[0].tolist() + generated])
        bundle = SimpleNamespace(model=Model(), tokenizer=tok)
        out = S.GenOut()
        start = time.perf_counter()
        pieces = list(S._torch_tokens(bundle, [1], S.GenReq(temperature=0), threading.Event(), 3, out, started_at=start))
        self.assertEqual("".join(pieces), "abc")
        self.assertEqual(out.completion_tokens, 3)
        self.assertLess(out.ttft, time.perf_counter() - start - 0.04)

    def test_media_tool_result_and_recursive_schema_keep_their_semantics(self):
        body = {"systemInstruction": {"parts": [{"text": "Be exact."}]}, "contents": [
            {"role": "user", "parts": [{"text": "Look"}, {"inlineData": {"mimeType": "image/png", "data": "YQ=="}}]},
            {"role": "model", "parts": [{"functionCall": {"name": "lookup", "args": {"id": 3}, "id": "c1"}}]},
            {"role": "user", "parts": [{"functionResponse": {"name": "lookup", "response": {"ok": True}}}]}],
            "tools": [{"functionDeclarations": [{"name": "lookup", "parameters": {"type": "OBJECT",
                "properties": {"id": {"type": "INTEGER"}}}}]}],
            "toolConfig": {"functionCallingConfig": {"mode": "ANY", "allowedFunctionNames": ["lookup"]}},
            "generationConfig": {"responseMimeType": "application/json", "responseJsonSchema": {
                "type": "object", "properties": {"child": {"$ref": "#"}}}}}
        req = G.request(body, "custom/model", "google")
        self.assertEqual(req.messages[1]["content"][1], {"type": "image", "image": "data:image/png;base64,YQ=="})
        self.assertEqual(req.messages[-1]["tool_call_id"], "c1")
        self.assertEqual(req.tools[0]["function"]["parameters"]["properties"]["id"]["type"], "integer")
        self.assertEqual(req.tool_choice["function"]["name"], "lookup")
        self.assertEqual(req.response_format["json_schema"]["schema"]["properties"]["child"], {"$ref": "#"})
        with self.assertRaises(S.ApiError):
            G.request({"tools": [{"googleSearch": {}}]}, "fixture", "google")

    def test_http_dialects_streaming_candidates_auth_and_errors(self):
        seen = []
        def generate(req, stop):
            seen.append(req)
            yield "text", "answer"
            yield "tool", {"id": "c1", "name": "lookup", "arguments": {"id": 3}}
            yield "done", S.GenOut(text="answer", calls=[{"id": "c1", "name": "lookup", "arguments": {"id": 3}}],
                                     finish="tool_calls", prompt_tokens=7, completion_tokens=3, model="fixture", runtime="test")
        bundle = SimpleNamespace(repo_id="custom/model", runtime="torch")
        with patch.object(S, "resolve", return_value=bundle), patch.object(S, "generate", side_effect=generate), \
             patch.object(S, "_key", return_value="private-key"), patch.object(S, "count_tokens", return_value=7), \
             patch.object(S, "model_entries", return_value=[{"id": "custom/model", "loaded": True}]):
            client = TestClient(S.create_app())
            path = "/v1beta/models/custom/model:generateContent"
            body = {"contents": [{"role": "user", "parts": [{"text": "Q"}]}]}
            unauth = client.post(path, json=body)
            self.assertEqual(unauth.status_code, 401)
            self.assertEqual(unauth.json()["error"]["status"], "UNAUTHENTICATED")
            headers = {"x-goog-api-key": "private-key"}
            response = client.post(path, json={**body, "generationConfig": {"candidateCount": 2}}, headers=headers)
            self.assertEqual(response.status_code, 200, response.text)
            value = response.json()
            self.assertEqual(len(value["candidates"]), 2)
            self.assertEqual(value["candidates"][0]["content"]["parts"][1]["functionCall"]["args"], {"id": 3})
            self.assertEqual(value["usageMetadata"]["totalTokenCount"], 13)
            response = client.post(path.replace(":generateContent", ":streamGenerateContent") + "?alt=sse",
                                   json=body, headers=headers)
            chunks = [json.loads(line[6:]) for line in response.text.splitlines() if line.startswith("data: ")]
            self.assertEqual(chunks[0]["candidates"][0]["content"]["parts"], [{"text": "answer"}])
            self.assertIn("functionCall", chunks[1]["candidates"][0]["content"]["parts"][0])
            self.assertEqual(chunks[-1]["candidates"][0]["content"]["parts"], [])
            self.assertEqual(chunks[-1]["candidates"][0]["finishReason"], "STOP")
            result = client.post(path.replace(":generateContent", ":countTokens"), json={"generateContentRequest": body},
                                 headers=headers)
            self.assertEqual(result.json(), {"totalTokens": 7})
            self.assertEqual(client.get("/v1beta/models", headers=headers).json()["models"][0]["name"], "models/custom/model")
            self.assertEqual(client.get("/v1/models", headers=headers).json()["models"][0]["name"], "models/custom/model")
            self.assertEqual(client.get("/v1/models", headers={"Authorization": "Bearer private-key"}).json()["object"], "list")
            result = client.post(path, json={**body, "tools": [{"googleSearch": {}}]}, headers=headers)
            self.assertEqual(result.status_code, 400)
            self.assertEqual(result.json()["error"]["status"], "INVALID_ARGUMENT")


if __name__ == "__main__":
    unittest.main()
