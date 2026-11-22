"""◉ SERVER: the loaded model behind OpenAI-, Open Responses-, Anthropic- and Ollama-compatible endpoints
(`bistro_local.serve`), optionally over gRPC too, with the request log and client set-ups for this address."""
from __future__ import annotations

import json

from types import SimpleNamespace

from ..lean import registry as gr

from bistro.ui import advisor as AD
from bistro.ui.common import guard

from .. import serve as S
from ..dual import DUAL, LOAD_MODES

HINTS = {
    "◉ SERVER": "The model in memory as a standard inference server: OpenAI `/v1/chat/completions`, `/v1/completions`, `/v1/models`; Open Responses `/v1/responses` (HTTP and WebSocket) with `/v1/responses/compact`; Anthropic `/v1/messages`; Google `/v1beta/models/{model}:generateContent`, streaming and token counting; Ollama `/api/chat`, `/api/generate`, `/api/tags`; optionally gRPC. Tool calls work on every runtime.",
    "Also Serve gRPC": "Also serve gRPC (`bistro.openresponses.v1`: Responses, ChatCompletions, Models), with health checking and reflection, so `grpcurl` lists the methods. Same key as HTTP, sent as metadata.",
    "gRPC Port": "TCP port for gRPC. 50051 is the usual default.",
    "Listen On": "`127.0.0.1`: this computer only. `0.0.0.0`: other devices on the network too (set an API key).",
    "Port": "TCP port. 8000 is vLLM's default, 11434 Ollama's (clients that only speak to Ollama's port), 8080 llama.cpp's.",
    "API Key": "Clients send it as `Authorization: Bearer <key>` (OpenAI, Ollama) or `x-api-key` (Anthropic). Kept in the Keychain; blank removes it. Press Enter to save.",
    "Start With the App": "Start serving when the app opens (also: env `BISTRO_API_PORT`).",
    "Load Models on Request": "A request naming another Hub repo or catalogue model loads it (one model stays in memory, so the current one is unloaded). Off: every request uses the loaded model.",
    "On-Request Backend": "Execution Backend for models that requests load.",
    "Default Max Tokens": "Output cap for requests that set none (`max_tokens`, `max_output_tokens`, `num_predict`).",
    "Browser Origins (CORS)": "Web pages allowed to call the API from a browser, comma-separated (`*` = any). Blank: none. Applies on the next start.",
    "Client Template": "A ready-to-paste client set-up for this server and the loaded model.",
}

COLS = ["time", "endpoint", "model", "runtime", "prompt", "output", "tok/s", "tools", "finish"]
_TOOL = {"type": "function", "function": {"name": "calculator", "description": "Evaluate an arithmetic expression",
                                          "parameters": {"type": "object", "properties": {"expression": {"type": "string"}},
                                                         "required": ["expression"]}}}


def _url() -> str:
    host = "127.0.0.1" if S.SET.host in ("0.0.0.0", "::", "") else S.SET.host
    return S.SERVER.url or f"http://{host}:{S.SET.port}"


def _model() -> str:
    cur = DUAL.current
    return cur.repo_id if cur is not None else "<model>"


def templates() -> dict[str, str]:
    u, m = _url(), _model()
    key = "<your API key>" if S._key() else "none"
    auth = f' \\\n  -H "Authorization: Bearer {key}"' if S._key() else ""
    tool = json.dumps(_TOOL)
    ws = u.replace("http://", "ws://").replace("https://", "wss://")
    ws_auth = f', additional_headers={{"Authorization": "Bearer {key}"}}' if S._key() else ""
    import sys
    gm = sys.modules.get("bistro_local.grpc_api")
    g = (gm.GRPC.address if gm is not None and gm.GRPC.running else "") or f"{u.split('//')[1].rsplit(':', 1)[0]}:{S.SET.grpc_port}"
    g_auth = f" -H 'authorization: Bearer {key}'" if S._key() else ""
    g_md = f', metadata=[("authorization", "Bearer {key}")]' if S._key() else ""
    return {
        "Swift · AnyLanguageModel": (
            "import Foundation\nimport AnyLanguageModel\n\n"
            "@Generable struct Answer { @Guide(.constant(\"red\")) var answer: String }\n"
            f"let model = OpenAILanguageModel(baseURL: URL(string: \"{u}/v1\")!, apiKey: \"{key}\", model: \"{m}\")\n"
            "let session = LanguageModelSession(model: model)\n"
            "let response = try await session.respond(to: \"Name a color.\", generating: Answer.self)\n"
            "print(response.content.answer)\n\n// Full provider/dynamic-schema example: local_mlx/swift_client/"),
        "Python · google-genai (Gemini)": (
            "from google import genai\nfrom google.genai import types\n\n"
            f"client = genai.Client(api_key={key!r}, http_options=types.HttpOptions(base_url={u!r}))\n"
            f"for chunk in client.models.generate_content_stream(model={m!r}, contents='Describe the sky.',\n"
            "    config=types.GenerateContentConfig(max_output_tokens=256)):\n    print(chunk.text or '', end='')"),
        "curl · Gemini typed generation": (
            f"curl '{u}/v1beta/models/{m}:generateContent'{auth} \\\n  -H 'Content-Type: application/json' -d '" + json.dumps({"contents": [{"role": "user", "parts": [{"text": "Name a color."}]}],
                "generationConfig": {"responseMimeType": "application/json", "responseJsonSchema": {
                    "type": "object", "properties": {"color": {"type": "string"}}, "required": ["color"]}}}) + "'"),
        "curl · OpenAI chat with a tool": (
            f"curl {u}/v1/chat/completions{auth} \\\n  -H 'Content-Type: application/json' -d '{{\n"
            f'  "model": "{m}",\n  "messages": [{{"role": "user", "content": "What is 37 * 41? Use the calculator."}}],\n'
            f'  "tools": [{tool}],\n  "stream": false\n}}\''),
        "Python · openai (Chat Completions)": (
            f"from openai import OpenAI\n\nclient = OpenAI(base_url=\"{u}/v1\", api_key=\"{key}\")\n"
            f"tools = [{tool}]\nmsgs = [{{\"role\": \"user\", \"content\": \"What is 37 * 41?\"}}]\n"
            f"r = client.chat.completions.create(model=\"{m}\", messages=msgs, tools=tools)\n"
            "call = r.choices[0].message.tool_calls[0]\n"
            "msgs += [r.choices[0].message, {\"role\": \"tool\", \"tool_call_id\": call.id, \"content\": \"1517\"}]\n"
            f"print(client.chat.completions.create(model=\"{m}\", messages=msgs, tools=tools).choices[0].message.content)"),
        "Python · openai (Responses, streaming)": (
            f"from openai import OpenAI\n\nclient = OpenAI(base_url=\"{u}/v1\", api_key=\"{key}\")\n"
            f"with client.responses.stream(model=\"{m}\", input=\"Name three prime numbers.\") as s:\n"
            "    for ev in s:\n        if ev.type == \"response.output_text.delta\":\n            print(ev.delta, end=\"\")"),
        "Python · openai (Responses, tool call + previous_response_id)": (
            f"from openai import OpenAI\n\nclient = OpenAI(base_url=\"{u}/v1\", api_key=\"{key}\")\n"
            "tools = [{\"type\": \"function\", \"name\": \"calculator\", \"description\": \"Evaluate an arithmetic expression\",\n"
            "          \"parameters\": {\"type\": \"object\", \"properties\": {\"expression\": {\"type\": \"string\"}}}}]\n"
            f"r = client.responses.create(model=\"{m}\", input=\"What is 37 * 41?\", tools=tools)\n"
            "call = next(o for o in r.output if o.type == \"function_call\")\n"
            f"r = client.responses.create(model=\"{m}\", previous_response_id=r.id, tools=tools,\n"
            "    input=[{\"type\": \"function_call_output\", \"call_id\": call.call_id, \"output\": \"1517\"}])\n"
            "print(r.output_text)"),
        "Python · Open Responses WebSocket": (
            "import asyncio, json, websockets\n\nasync def main():\n"
            f"    async with websockets.connect(\"{ws}/v1/responses\"{ws_auth}) as ws:\n"
            "        prev = None\n        for text in [\"Remember the code word: cobalt.\", \"What was the code word?\"]:\n"
            f"            await ws.send(json.dumps({{\"type\": \"response.create\", \"model\": \"{m}\", \"store\": False,\n"
            "                                      \"previous_response_id\": prev, \"input\": text}))\n"
            "            while True:\n                ev = json.loads(await ws.recv())\n"
            "                if ev[\"type\"] == \"response.output_text.delta\":\n                    print(ev[\"delta\"], end=\"\")\n"
            "                elif ev[\"type\"] in (\"response.completed\", \"response.incomplete\", \"response.failed\", \"error\"):\n"
            "                    prev = (ev.get(\"response\") or {}).get(\"id\")\n                    print()\n                    break\n\n"
            "asyncio.run(main())"),
        "grpcurl · Open Responses (gRPC)": (
            f"grpcurl -plaintext{g_auth} -d '{{\"body\": {{\"model\": \"{m}\", \"input\": \"Name three prime numbers.\"}}}}' \\\n"
            f"  {g} bistro.openresponses.v1.Responses/CreateStream\n\n"
            f"# list the services (reflection): grpcurl -plaintext {g} list\n"
            f"# health: grpcurl -plaintext {g} grpc.health.v1.Health/Check"),
        "Python · grpc (Responses stream)": (
            "import grpc\nfrom google.protobuf import struct_pb2\n"
            "from bistro_local.proto import openresponses_pb2 as pb, openresponses_pb2_grpc as pbg\n"
            "# elsewhere: generate the stubs from bistro_local/proto/openresponses.proto with grpcio-tools\n\n"
            f"stub = pbg.ResponsesStub(grpc.insecure_channel(\"{g}\"))\nbody = struct_pb2.Struct()\n"
            f"body.update({{\"model\": \"{m}\", \"input\": \"Name three prime numbers.\"}})\n"
            f"for ev in stub.CreateStream(pb.Body(body=body){g_md}):\n"
            "    if ev.type == \"response.output_text.delta\":\n        print(ev.data[\"delta\"], end=\"\")"),
        "Open Responses compliance (Bun CLI)": (
            "git clone https://github.com/openresponses/openresponses && cd openresponses && bun install\n"
            f"bun run test:compliance --base-url {u}/v1 --api-key {key} --model {m}"),
        "Python · anthropic (Messages)": (
            f"import anthropic\n\nclient = anthropic.Anthropic(base_url=\"{u}\", api_key=\"{key}\")\n"
            f"r = client.messages.create(model=\"{m}\", max_tokens=512,\n"
            "    tools=[{\"name\": \"calculator\", \"description\": \"Evaluate an arithmetic expression\",\n"
            "            \"input_schema\": {\"type\": \"object\", \"properties\": {\"expression\": {\"type\": \"string\"}}}}],\n"
            "    messages=[{\"role\": \"user\", \"content\": \"What is 37 * 41?\"}])\nprint(r.content)"),
        "curl · Ollama /api/chat": (
            f"curl {u}/api/chat{auth} -d '{{\n  \"model\": \"{m}\",\n"
            f"  \"messages\": [{{\"role\": \"user\", \"content\": \"Why is the sky blue?\"}}],\n  \"stream\": false\n}}'"),
        "Environment variables": (
            f"export OPENAI_BASE_URL={u}/v1\nexport OPENAI_API_KEY={key}\n"
            f"export ANTHROPIC_BASE_URL={u}\nexport ANTHROPIC_API_KEY={key}\nexport OLLAMA_HOST={u}"),
        "Continue · config.yaml": (
            f"models:\n  - name: Bistro · {m}\n    provider: openai\n    model: {m}\n    apiBase: {u}/v1\n"
            f"    apiKey: {key}\n    capabilities: [tool_use]"),
        "Aider · LiteLLM": (
            f"aider --openai-api-base {u}/v1 --openai-api-key {key} --model openai/{m}\n\n"
            f"# LiteLLM: model=\"openai/{m}\", api_base=\"{u}/v1\""),
    }


def _log_rows():
    return [[r.get(c, "") for c in COLS] for r in list(S.LOG)[:50]] or [[""] * len(COLS)]


def build_server_tab(B: SimpleNamespace, embedded=False) -> SimpleNamespace:
    P = SimpleNamespace()
    with (gr.Accordion("Inference server · endpoints and clients", open=False) if embedded else gr.Tab("◉ SERVER")):
        with gr.Row():
            P.host = gr.Dropdown(["127.0.0.1", "0.0.0.0"], value=S.SET.host, allow_custom_value=True, label="Listen On")
            P.port = gr.Number(value=S.SET.port, precision=0, label="Port")
            P.grpc_port = gr.Number(value=S.SET.grpc_port, precision=0, label="gRPC Port")
            P.key = gr.Textbox(value="", type="password", label="API Key",
                               placeholder="(set: type a new one, or clear and press Enter)" if S._key() else "(none)")
        with gr.Row():
            P.autostart = gr.Checkbox(value=S.SET.autostart, label="Start With the App")
            P.on_req = gr.Checkbox(value=S.SET.load_on_request, label="Load Models on Request")
            P.grpc = gr.Checkbox(value=S.SET.grpc, label="Also Serve gRPC")
            P.backend = gr.Dropdown(LOAD_MODES, value=S.SET.backend if S.SET.backend in LOAD_MODES else LOAD_MODES[0],
                                    label="On-Request Backend")
            P.max_tokens = gr.Slider(64, 32768, value=S.SET.max_tokens, step=64, label="Default Max Tokens")
        P.cors = gr.Textbox(value=S.SET.cors, label="Browser Origins (CORS)", placeholder="blank = none; * = any")
        with gr.Row():
            P.start = gr.Button("Start Server ▶", variant="primary")
            P.stop = gr.Button("Stop ■", variant="secondary")
            P.test = gr.Button("Test with openai · anthropic · ollama", variant="secondary")
        P.status = gr.Textbox(value=S.SERVER.status(), label="Server", interactive=False, elem_classes=["nx-status"])
        P.log = gr.Dataframe(value=_log_rows(), headers=COLS, label="Requests", interactive=False, wrap=True)
        with gr.Row():
            P.tpl = gr.Dropdown(list(templates()), value=next(iter(templates())), label="Client Template")
        P.code = gr.Code(value=next(iter(templates().values())), language="shell", label="Client Set-up", interactive=False)
        P.test_out = gr.Code(value="", language="json", label="Test Response", interactive=False)
        P.adv_box = gr.HTML("", elem_classes=["nx-adv-float"])

    def put(host, port, grpc, grpc_port, autostart, on_req, backend, max_tokens, cors):
        S.SET.host, S.SET.port = str(host or "127.0.0.1").strip(), int(port or 8000)
        S.SET.grpc, S.SET.grpc_port = bool(grpc), int(grpc_port or 50051)
        S.SET.autostart, S.SET.load_on_request = bool(autostart), bool(on_req)
        S.SET.backend, S.SET.max_tokens, S.SET.cors = str(backend), int(max_tokens), str(cors or "").strip()
        S.SET.save()
        running = S.SERVER.running
        return S.SERVER.status() + (" · restart to apply address, gRPC or CORS changes" if running else "")

    ins = [P.host, P.port, P.grpc, P.grpc_port, P.autostart, P.on_req, P.backend, P.max_tokens, P.cors]
    for c in ins:
        c.change(put, ins, P.status, queue=False, api_name=False)

    def save_key(v):
        S.set_api_key((v or "").strip())
        return gr.update(value="", placeholder="(set: type a new one, or clear and press Enter)" if S._key() else "(none)"), \
            S.SERVER.status()

    P.key.submit(save_key, P.key, [P.key, P.status], queue=False, api_name=False)

    @guard
    def start(*vals):
        put(*vals)
        return S.SERVER.start(S.SET.host, S.SET.port)

    P.start.click(start, ins, P.status, api_name="api_server_start")
    P.stop.click(lambda: S.SERVER.stop(), None, P.status, api_name="api_server_stop")

    @guard
    def test():
        """The calculator call through the official openai, anthropic and ollama clients, as other apps would send it."""
        if not S.SERVER.running:
            return "", "start the server first"
        import anthropic
        import ollama
        import openai
        model = _model() if DUAL.current is not None else ""
        key = S._key() or "local"
        q = "What is 37 * 41? Use the calculator tool."
        fn = _TOOL["function"]
        out = {}
        try:
            r = openai.OpenAI(base_url=S.SERVER.url + "/v1", api_key=key).chat.completions.create(
                model=model, max_tokens=512, tools=[_TOOL], messages=[{"role": "user", "content": q}])
            m = r.choices[0].message
            out["openai"] = {"finish_reason": r.choices[0].finish_reason, "content": m.content,
                             "tool_calls": [t.model_dump() for t in m.tool_calls or []]}
        except Exception as e:
            out["openai"] = f"{type(e).__name__}: {str(e)[:300]}"
        try:
            r = anthropic.Anthropic(base_url=S.SERVER.url, api_key=key).messages.create(
                model=model, max_tokens=512, messages=[{"role": "user", "content": q}],
                tools=[{"name": fn["name"], "description": fn.get("description", ""), "input_schema": fn["parameters"]}])
            out["anthropic"] = {"stop_reason": r.stop_reason, "content": [c.model_dump() for c in r.content]}
        except Exception as e:
            out["anthropic"] = f"{type(e).__name__}: {str(e)[:300]}"
        try:
            r = ollama.Client(host=S.SERVER.url, headers={"Authorization": f"Bearer {key}"}).chat(
                model=model, tools=[_TOOL], messages=[{"role": "user", "content": q}], options={"num_predict": 512})
            out["ollama"] = {"content": r.message.content,
                             "tool_calls": [{"name": t.function.name, "arguments": dict(t.function.arguments)}
                                            for t in r.message.tool_calls or []]}
        except Exception as e:
            out["ollama"] = f"{type(e).__name__}: {str(e)[:300]}"
        return json.dumps(out, indent=2, ensure_ascii=False, default=str)[:8000], S.SERVER.status()

    P.test.click(test, None, [P.test_out, P.status], api_name=False)
    P.tpl.change(lambda k: templates().get(k, ""), P.tpl, P.code, queue=False, api_name=False)

    def tick(k):
        return S.SERVER.status(), _log_rows(), templates().get(k, "")

    gr.Timer(3.0).tick(tick, P.tpl, [P.status, P.log, P.code], queue=False, show_progress="hidden", api_name=False)

    adv = AD.Advisor("server")
    adv.watch(host=P.host, cors=P.cors, on_req=P.on_req)
    _rules(adv)
    adv.wire(B.adv_mode, P.adv_box)
    return P


def _rules(adv: AD.Advisor):
    T = AD.Tip

    @adv.rule("host", "cors", sticky=True)
    def exposed(v):
        out = []
        if str(v.get("host") or "") in ("0.0.0.0", "::") and not S._key():
            out.append(T("anyone who can reach this computer on the network can use the model and load others: set an API key",
                         "vLLM docs, Security (--api-key)"))
        if str(v.get("cors") or "").strip() == "*" and not S._key():
            out.append(T("any web page you open can call the API: set an API key or list the origins",
                         "MDN, Cross-Origin Resource Sharing"))
        return out
