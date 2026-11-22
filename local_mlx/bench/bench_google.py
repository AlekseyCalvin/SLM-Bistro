"""Real google-genai client against local HTTP generation with tiny random weights; no downloads."""
from __future__ import annotations

import json
from pathlib import Path
import string
from types import SimpleNamespace
from unittest.mock import patch


def fixture():
    import torch
    from transformers import GPT2Config, GPT2LMHeadModel, PreTrainedTokenizerFast
    from tokenizers import Tokenizer, models, pre_tokenizers, decoders
    vocab = {"<eos>": 0, "<unk>": 1, **{c: i + 2 for i, c in enumerate(string.printable)}}
    inner = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    inner.pre_tokenizer, inner.decoder = pre_tokenizers.Split("", behavior="isolated"), decoders.Fuse()
    tok = PreTrainedTokenizerFast(tokenizer_object=inner, eos_token="<eos>", unk_token="<unk>", pad_token="<eos>")
    tok.chat_template = "{% for m in messages %}{{m['content']}}{% endfor %}"
    torch.manual_seed(7)
    model = GPT2LMHeadModel(GPT2Config(vocab_size=len(tok), n_positions=2048, n_embd=16, n_layer=1, n_head=2,
                                     bos_token_id=1, eos_token_id=0, pad_token_id=0)).eval()
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    model.to(device)
    bundle = SimpleNamespace(model=model, tokenizer=tok, repo_id="tiny-local-test", max_context_length=2048)
    return bundle, device


def run():
    from google import genai
    from google.genai import types
    from bistro_local import serve as S
    bundle, device = fixture()
    server = S.Server()
    with patch.object(S, "resolve", return_value=bundle), patch.object(S, "_key", return_value="local-fixture"):
        try:
            server.start("127.0.0.1", 0)
            # Port zero is supported by uvicorn but the service URL uses the requested port; get its bound socket.
            port = server.server.servers[0].sockets[0].getsockname()[1]
            with genai.Client(vertexai=False, api_key="local-fixture", http_options=types.HttpOptions(
                    base_url=f"http://127.0.0.1:{port}", api_version="v1beta")) as client:
                config = types.GenerateContentConfig(temperature=0, max_output_tokens=32,
                    response_mime_type="application/json", response_json_schema={"const": {"ok": True}})
                typed = client.models.generate_content(model="tiny-local-test", contents="test", config=config)
                assert json.loads(typed.text) == {"ok": True}, typed
                chunks = list(client.models.generate_content_stream(model="tiny-local-test", contents="test", config=config))
                text = "".join(c.text or "" for c in chunks)
                assert json.loads(text) == {"ok": True}, text
                count = client.models.count_tokens(model="tiny-local-test", contents="test")
                assert count.total_tokens == 4, count
                return {"backend": device, "sdk": "google-genai", "typed": typed.text, "streamed": text,
                        "usage": typed.usage_metadata.model_dump(exclude_none=True), "count_tokens": count.total_tokens}
        finally:
            server.stop()


if __name__ == "__main__":
    result = run()
    output = Path(__file__).parent / "results/2026-11-04-google.json"
    output.write_text(json.dumps(result, indent=2))
    print(json.dumps(result))
