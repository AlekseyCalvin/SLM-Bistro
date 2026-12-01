# MANAGER · hover documentation

### manager.library-entry

The Library table lists every model, adapter, dataset, and training run stored in your managed folders, showing real allocated disk bytes and stored precision.

Unlike a raw directory listing, the library scanner resolves hard links and APFS clone files so shared safetensors shards are counted once rather than double-billed. Clones cost zero extra bytes. Each row shows the item's path, kind (`model`, `adapter`, `dataset`, `run`), format (`mlx`, `safetensors`, `gguf`), and quantization scheme read directly from its header. Clicking `Use` registers the item as the active workspace selection without loading weights into RAM, whereas clicking `Trash…` moves that exact path to macOS Trash while protecting any currently loaded model or active training directory.

Typical: Review your library before downloading new models and trash stale intermediate runs.
Source: Hugging Face Contributors, *Manage huggingface_hub Cache System* (2024), [Hugging Face cache management](https://huggingface.co/docs/huggingface_hub/guides/manage-cache).

### manager.refresh-library

Alias: manager.library-entry

### manager.remove-bookmark

Alias: manager.library-entry

### manager.keep-downloads

This policy controls when newly downloaded Hub checkpoint files are promoted into permanent library storage versus treated as temporary session files.

Setting `After a successful load` keeps downloaded weights permanently once a model finishes loading and passes verification, while discarding broken or aborted downloads. Choosing `Always` retains every fetched shard even if loading fails partway through. Choosing `Never` treats Hub downloads as ephemeral scratch files that are purged as soon as the model unloads. Ephemeral mode saves disk. Use `After a successful load` for normal work so verified checkpoints stay cached locally.

Typical: `After a successful load` so working models persist on disk while failed downloads clean up automatically.
Source: Hugging Face Contributors, *Manage huggingface_hub Cache System* (2024), [Hugging Face cache management](https://huggingface.co/docs/huggingface_hub/guides/manage-cache).

### manager.filter

The Storage scanner walks your configured data roots and Hub caches, breaking down allocated disk usage by category and flagging incomplete downloads or duplicate shards.

Large model workflows accumulate gigabytes of orphaned `.incomplete` blobs, superseded checkpoint steps, and duplicate PyTorch/MLX copies. Disk space disappears fast. Scanning computes both logical file size and actual allocated blocks on disk (`st_blocks * 512`), so sparse files and hard-linked Hub snapshots are reported accurately without double-counting shared blobs. Filter by category (`Models`, `Datasets`, `Adapters`, `Runs`) to isolate where your SSD capacity is going before planning a cleanup or move.

Typical: Scan disks whenever free SSD space drops below 20 GB.
Source: Hugging Face Contributors, *Scan & Prune Cache Guide* (2024), [Hugging Face cache management](https://huggingface.co/docs/huggingface_hub/guides/manage-cache).

### manager.scan-disks

Alias: manager.filter

### manager.summary

Alias: manager.filter

### manager.storage-log

Alias: manager.filter

### manager.select-items

Storage deletion previews the exact paths and byte counts that will be removed, moving selected items to macOS Trash by default or deleting them permanently on confirmation.

The deletion planner refuses to touch any checkpoint currently loaded in memory or any run folder owned by an active worker process. Active jobs stay safe. Moving items to macOS Trash is reversible until you empty Trash in Finder, though APFS volume blocks are not reclaimed until Trash is emptied. Check `Delete permanently instead` only when you need immediate free disk blocks on a full drive.

Typical: Preview the byte total first and use Trash unless disk space is critically low.
Source: Apple Inc., *Activity Monitor & Disk Space Management* (2024), [Apple Activity Monitor guide](https://support.apple.com/guide/activity-monitor/view-memory-usage-actmntr1004/mac).

### manager.plan-deletion

Alias: manager.select-items

### manager.confirm-delete

Alias: manager.select-items

### manager.move-selected-hub-repos-to

This tool migrates selected model or dataset folders between your `Fast folder` (internal NVMe SSD) and `Root folder` (external drive or archive volume) with byte-level verification.

The mover copies every shard to the destination volume, verifies file sizes and safetensors headers, updates the library registry to point at the new path, and removes the source copy only after verification succeeds. Incomplete transfers leave sources untouched. Keep your daily 0.6B–4B checkpoints on internal NVMe storage ($>3\text{ GB/s}$) and park rarely used checkpoints on an external volume.

Typical: Keep active models in `Fast folder` and move cold checkpoints to external storage.
Source: Hugging Face Contributors, *Manage huggingface_hub Cache System* (2024), [Hugging Face cache management](https://huggingface.co/docs/huggingface_hub/guides/manage-cache).

### manager.move

Alias: manager.move-selected-hub-repos-to

### manager.prune-cache

Pruning deletes detached snapshot revisions, stale `.lock` files, and orphaned `.incomplete` download fragments from the Hugging Face Hub cache without removing active checkpoints.

Whenever an upstream Hub repository pushes a new commit, old snapshot blobs can remain unreferenced inside `blobs/` while interrupted downloads leave multi-gigabyte `.incomplete` fragments behind on disk. Orphaned blobs waste space. Pruning sweeps those unreferenced blobs and aborted transfer fragments in one pass while keeping every active `refs/main` snapshot intact.

Typical: Run after interrupted downloads or after updating large Hub repositories.
Source: Hugging Face Contributors, *Cache Pruning Reference* (2024), [Hugging Face cache management](https://huggingface.co/docs/huggingface_hub/guides/manage-cache).

### manager.listen-on

This network bind address controls whether the local inference server accepts connections only from this Mac (`127.0.0.1`) or from other devices on your local network (`0.0.0.0`).

Small LM Bistro includes a multi-protocol inference server that exposes OpenAI Chat Completions (`/v1/chat/completions`), Open Responses (`/v1/responses`), Anthropic Messages (`/v1/messages`), Google Gemini (`generateContent`), and Ollama (`/api/chat`, `/api/generate`) endpoints directly from your loaded local checkpoint. Binding to `127.0.0.1` restricts the listening TCP socket strictly to loopback traffic inside your machine so external hosts on Wi-Fi or Ethernet cannot reach the port at the operating-system level. Binding to `0.0.0.0` listens on all IPv4 network interfaces on this Mac, letting another laptop, workstation, phone, or container on your LAN query your Apple Silicon GPU over the local network without cloud round-trips or remote API fees. Never bind `0.0.0.0` on untrusted networks without setting a strong `API key` first, because any client that can reach the port can run inference, consume unified memory, and invoke enabled tools. Loopback is the safe default.

Typical: `127.0.0.1` for local coding assistants (`Aider`, `Continue`, local scripts); `0.0.0.0` with an API key only on a trusted home or lab LAN.
Source: vLLM Contributors, *OpenAI-Compatible Server & Network Binding* (2024), [vLLM server documentation](https://docs.vllm.ai/en/latest/serving/openai_compatible_server.html).

#### 127.0.0.1

Bind strictly to the local loopback interface so only processes running on this Mac can connect.

#### 0.0.0.0

Bind to all IPv4 network interfaces on this Mac; pair with a non-empty API key before exposing on a LAN.

### manager.port

This TCP port number sets where the local HTTP/WebSocket inference server listens (`8088` by default), alongside the companion gRPC port (`50051` by default).

Choose an unprivileged port between `1024` and `65535` that does not collide with the main UI port (`7862`) or other local dev servers. Port collisions fail fast. External tools such as `Continue`, `Aider`, or the OpenAI Python SDK point their `base_url` to `http://127.0.0.1:<port>/v1` when connecting to your local model.

Typical: `8088` for HTTP/REST and `50051` when gRPC is enabled.
Source: OpenAI Contributors, *OpenAI API Reference* (2024), [OpenAI API documentation](https://platform.openai.com/docs/api-reference).

### manager.grpc-port

Alias: manager.port

### manager.api-key

When non-empty, the local server requires every incoming HTTP, WebSocket, or gRPC request to present this secret token in its `Authorization: Bearer <key>` or `x-api-key` header.

Leaving the field blank allows unauthenticated local requests on `127.0.0.1` for frictionless local scripting (most SDKs still pass a placeholder string such as `bistro-local`). LAN exposure needs authentication. If you bind the server to `0.0.0.0` or allow browser origins via CORS, set a random 32-character token here so unauthorized pages or LAN peers receive `401 Unauthorized` before touching the model.

Typical: Blank on `127.0.0.1`; required whenever listening on `0.0.0.0` or opening CORS origins.
Source: OpenAI Contributors, *API Authentication Reference* (2024), [OpenAI API documentation](https://platform.openai.com/docs/api-reference).

### manager.start-with-the-app

This toggle launches the local multi-protocol API server automatically whenever Small LM Bistro starts, and provides manual `Start` / `Stop` controls and live request logs.

When running, the server shares the resident model with BISTRO or loads the requested `model` field on demand, translating `/v1/chat/completions`, `/v1/messages`, `/v1/responses`, `generateContent`, and `/api/chat` wire payloads into local generation calls. One model serves every client. Stop the server when you want to guarantee no external IDE plugin triggers background generation during a timing benchmark.

Typical: Enable if you use local IDE assistants (`Continue`, `Aider`) daily; leave off otherwise.
Source: OpenResponses Contributors, *Open Responses Specification* (2025), [Open Responses specification](https://www.openresponses.org).

### manager.start-server

Alias: manager.start-with-the-app

### manager.stop

Alias: manager.start-with-the-app

### manager.server

Alias: manager.start-with-the-app

### manager.requests

Alias: manager.start-with-the-app

### manager.load-models-on-request

When enabled, an incoming API request whose `"model"` field names a registered checkpoint not currently in memory will automatically unload the old model and load the requested one.

Turning this on makes the server behave like Ollama: a client script can query `Qwen/Qwen3-0.6B` on one call and `Qwen/Qwen3-1.7B` on the next using the configured `On-request backend`. Model swaps happen automatically. Turn it off when you want to lock the currently loaded model in memory and reject mismatched `"model"` names with a fast `404` error.

Typical: On for multi-model client scripts; off when pinning one loaded checkpoint and steering setup.
Source: Ollama Contributors, *Ollama API Model Loading Reference* (2024), [Ollama API documentation](https://github.com/ollama/ollama/blob/main/docs/api.md).
Options: frame.execution-backend

### manager.on-request-backend

Alias: manager.load-models-on-request

### manager.also-serve-grpc

This toggle starts a companion gRPC server on the configured gRPC port implementing streaming `OpenResponses` RPCs over HTTP/2 protobufs.

Binary protobuf framing over HTTP/2 cuts JSON serialization overhead and supports bidirectional streaming for low-latency local agents. Most clients use REST instead. Leave this off unless your client specifically speaks the gRPC service definition (`grpcurl` or the generated Python gRPC stub) on port `50051`.

Typical: Off for standard REST/SSE clients; turn on when testing `grpcurl` or Python gRPC streams.
Source: gRPC Authors, *gRPC Python Documentation* (2024), [gRPC Python reference](https://grpc.io/docs/languages/python/).

### manager.default-max-tokens

This fallback sets the maximum number of generated tokens (`max_tokens` / `max_output_tokens`) when an incoming API request omits an explicit token cap.

Anthropic's `/v1/messages` requires `max_tokens`, whereas OpenAI's `/v1/chat/completions` and Ollama's `/api/chat` allow callers to omit it. Unbounded calls waste compute. Setting `512`–`2048` here prevents an uncapped client request from generating until the context limit while giving reasoning models enough room to close their answer.

Typical: `512`–`1024` for general API clients; `2048` when serving thinking models.
Source: Anthropic Contributors, *Messages API Reference* (2024), [Anthropic Messages documentation](https://docs.anthropic.com/en/api/messages).

### manager.browser-origins-cors

This comma-separated list specifies which browser `Origin` headers (such as `http://localhost:3000` or `app://...`) are permitted to call the local API server via Cross-Origin Resource Sharing (CORS).

Modern browsers block web pages from fetching `http://127.0.0.1:8088` under CORS and Private Network Access rules unless the server explicitly echoes `Access-Control-Allow-Origin`. Browsers enforce origin isolation. Leaving this field blank blocks all browser cross-origin requests so random websites you visit cannot probe your local model server, and you should never set `*` on a machine used for web browsing.

Typical: Leave blank for CLI and Python SDK clients; list explicit `http://localhost:<port>` origins only when developing a local web UI.
Source: WICG Contributors, *Private Network Access Specification* (2024), [WICG Private Network Access](https://wicg.github.io/private-network-access/).

### manager.client-template

The client template generator produces ready-to-run code snippets and includes a live test runner to verify your local server across REST, SSE, WebSocket, and gRPC wire formats.

Each template automatically populates your active host, port, API key, and loaded model ID so you can copy-paste directly into Python, Swift, `curl`, `Aider`, or `Continue` without manual edits. Snippets match your live server. Clicking `Test` sends a real loopback request against the selected wire protocol and prints the parsed response and round-trip latency.

Typical: Pick your client SDK (`Python · openai` or `Continue · config.yaml`), copy the snippet, and click Test to verify.
Source: OpenAI Contributors, *openai-python SDK & Function Calling* (2024), [openai-python repository](https://github.com/openai/openai-python).

#### Swift · AnyLanguageModel

Generate a Swift client snippet targeting the local OpenAI-compatible `/v1/chat/completions` endpoint on your Mac.

#### Python · google-genai (Gemini)

Generate a Python snippet using the `google-genai` SDK pointed at the local Gemini-compatible `generateContent` route.

#### curl · Gemini typed generation

Generate a `curl` command testing structured JSON schema output (`responseSchema` via XGrammar) on the Gemini-compatible route.

#### curl · OpenAI chat with a tool

Generate a `curl` command sending an OpenAI tool/function definition to the local `/v1/chat/completions` endpoint.

#### Python · openai (Chat Completions)

Generate a Python snippet using `openai.OpenAI(base_url=...)` for standard synchronous or streaming `/v1/chat/completions` calls.

#### Python · openai (Responses, streaming)

Generate a Python snippet streaming structured events from the local `/v1/responses` Open Responses endpoint.

#### Python · openai (Responses, tool call + previous_response_id)

Generate a multi-turn stateful `/v1/responses` snippet chaining `previous_response_id` across local tool execution.

#### Python · Open Responses WebSocket

Generate a Python snippet streaming low-latency bidirectional frames over the Open Responses WebSocket route.

#### grpcurl · Open Responses (gRPC)

Generate a `grpcurl` command-line invocation against the local gRPC streaming service on port `50051`.

#### Python · grpc (Responses stream)

Generate a Python gRPC stub client streaming generated tokens over HTTP/2 binary protobuf frames.

#### Open Responses compliance (Bun CLI)

Generate the shell command to run the official Open Responses compliance suite against your local server.

#### Python · anthropic (Messages)

Generate a Python snippet using `anthropic.Anthropic(base_url=...)` against the local `/v1/messages` endpoint.

#### curl · Ollama /api/chat

Generate a `curl` command querying the local Ollama-compatible `/api/chat` streaming or non-streaming endpoint.

#### Environment variables

Output shell `export` lines for `OPENAI_BASE_URL`, `OPENAI_API_KEY`, `ANTHROPIC_BASE_URL`, and `OLLAMA_HOST` so terminal tools connect locally.

#### Continue · config.yaml

Generate a `config.yaml` block to connect the Continue VS Code or JetBrains extension to your local server.

#### Aider · LiteLLM

Generate the `aider --model openai/...` command line to run the Aider terminal coding assistant locally.

### manager.client-set-up

Alias: manager.client-template

### manager.test-with-openai-anthropic-ollama

Alias: manager.client-template

### manager.test-response

Alias: manager.client-template

### manager.find-installed-skills

The Skills manager discovers reusable `SKILL.md` instruction packages on your machine and selects which skills are active in BISTRO chat and agent workflows.

Following the Agent Skills specification (`agentskills.io`), each skill is a folder containing a `SKILL.md` file with YAML frontmatter (`name`, `description`) and markdown instructions, plus optional reference files and helper scripts. Selecting a skill makes its instructions available to the model without fine-tuning weights. Inspect the rendered `SKILL.md` before enabling unfamiliar skills.

Typical: Enable 1–3 task-relevant skills so their instructions fit cleanly inside your small model's context window.
Source: Agent Skills Authors, *Agent Skills Specification* (2025), [Agent Skills specification](https://agentskills.io/specification).

### manager.selected-skills

Alias: manager.find-installed-skills

### manager.apply-selection

Alias: manager.find-installed-skills

### manager.read-instructions

Alias: manager.find-installed-skills

### manager.instructions-resource

Alias: manager.find-installed-skills

### manager.list-supporting-files

A skill folder can bundle supporting documentation (`references/`, `examples/`, `resources/`) alongside its primary `SKILL.md` file for on-demand inspection.

Keeping detailed reference tables, schema definitions, and code templates in supporting files prevents the main `SKILL.md` from bloating every chat prompt while letting you or a tool-calling model read specific files on demand whenever a task requires deeper reference material. Context stays lean.

Typical: Inspect supporting files here to see what templates or schemas a skill provides.
Source: Agent Skills Authors, *Agent Skills Directory Layout* (2025), [Agent Skills specification](https://agentskills.io/specification).

### manager.skill-resource

Alias: manager.list-supporting-files

### manager.read-resource

Alias: manager.list-supporting-files

### manager.allow-skill-script-calls

This security gate controls whether executable scripts bundled inside a skill's `scripts/` folder may be invoked from the UI or during tool-assisted sessions.

Skill markdown instructions are passive text, whereas files in `scripts/` execute as local Python or shell processes on your Mac with your user account's filesystem access. Scripts run real code. Keep this switch off by default until you have inspected the script source and verified what files or commands it touches.

Typical: Off by default; enable only after reading the skill's `scripts/` files.
Source: Agent Skills Authors, *Agent Skills Script Execution & Safety* (2025), [Agent Skills specification](https://agentskills.io/specification).

### manager.script-arguments

Alias: manager.allow-skill-script-calls

### manager.run-selected-script

Alias: manager.allow-skill-script-calls

### manager.script-output

Alias: manager.allow-skill-script-calls

### manager.skill-name

The skill editor creates or updates a local `SKILL.md` package with versioned revisions so you can author custom domain instructions and helper files directly inside the kit.

Give the skill a lowercase hyphenated name (`my-domain-skill`), a concise one-line description that tells the model when to activate it, and concrete markdown instructions. Revisions are saved automatically. Saving writes `SKILL.md` to your local skills directory and snapshots a numbered revision on disk so you can roll back edits at any time.

Typical: Write short, imperative instructions with concrete input/output examples.
Source: Agent Skills Authors, *Agent Skills Authoring Specification* (2025), [Agent Skills specification](https://agentskills.io/specification).

### manager.description

Alias: manager.skill-name

### manager.instructions

Alias: manager.skill-name

### manager.extra-files

Alias: manager.skill-name

### manager.save-revision

Alias: manager.skill-name

### manager.save-skill

Alias: manager.skill-name

### manager.mcp-configuration

The Model Context Protocol (MCP) configuration JSON declares external tool, resource, and prompt servers (`mcpServers`) that Small LM Bistro can connect to over `stdio` or HTTP/SSE.

Under the MCP specification (`2026-07-28`), an MCP host launches or connects to declared servers, negotiates protocol capabilities, and exposes their JSON-Schema tools (`tools/list`, `tools/call`), data resources (`resources/read`), and prompt templates (`prompts/get`) to the language model during chat generation. Each entry inside the `"mcpServers"` dictionary specifies a `"command"`, `"args"`, and optional `"env"` map for local `stdio` subprocesses, or a `"url"` for remote HTTP/SSE endpoints. You can edit the JSON document directly in this editor, click `Import existing MCP config` to merge server definitions from Claude Desktop, Cursor, or Gemini CLI config files on your Mac, or scaffold a new local Python tool server from the built-in FastMCP template. Because a local `stdio` MCP server runs as a child process on your machine with your macOS user permissions, always review every `"command"` and `"args"` array before connecting an imported server to your session. Subprocesses inherit your user privileges.

Typical: Start with one small local MCP server and enable only the 2–5 tools your task actually requires.
Source: Model Context Protocol Authors, *MCP Specification 2026-07-28* (2026), [MCP specification](https://modelcontextprotocol.io/specification/2026-07-28).

### manager.save-mcp-configuration

Alias: manager.mcp-configuration

### manager.import-existing-mcp-config

Alias: manager.mcp-configuration

### manager.import-config

Alias: manager.mcp-configuration

### manager.mcp-server

This selector picks a configured MCP server to launch (`Connect / Launch`), inspect its negotiated protocol capabilities (`tools`, `resources`, `prompts`), or terminate (`Disconnect`).

Connecting spawns the server's configured `stdio` command or opens its HTTP session, completes the JSON-RPC `initialize` handshake, and populates the tool and resource catalogs below. Handshakes verify protocol compatibility. Disconnecting closes the transport pipe and terminates the child process cleanly so idle servers do not linger in the background.

Typical: Connect only the server needed for your current BISTRO session and disconnect when finished.
Source: Model Context Protocol Authors, *MCP Python SDK & Lifecycle* (2025), [MCP Python SDK repository](https://github.com/modelcontextprotocol/python-sdk).

### manager.connect-launch

Alias: manager.mcp-server

### manager.disconnect

Alias: manager.mcp-server

### manager.protocol-capabilities

Alias: manager.mcp-server

### manager.enabled-mcp-tools

This checklist selects which individual tools from connected MCP servers are injected into BISTRO's active tool schema during chat generation.

A single MCP server can advertise 20–50 tools, whose JSON schemas would consume thousands of prompt tokens on every turn and overwhelm a 1.7B model's attention window. Fewer tools mean higher accuracy. Selecting only the 1–4 tools relevant to your current prompt keeps prefill fast and prevents false tool invocations.

Typical: Enable at most 1–4 tools at a time when working with sub-4B models.
Source: NousResearch Contributors, *Hermes Function Calling & Tool Schemas* (2024), [Hermes function calling repository](https://github.com/NousResearch/Hermes-Function-Calling).

### manager.apply-tool-selection

Alias: manager.enabled-mcp-tools

### manager.custom-server-name

This scaffolder creates a ready-to-run local Python MCP server script using `mcp.server.fastmcp` and registers it in your MCP configuration JSON.

Enter a short server name (`local-notes` or `math-tools`) and click `Create Bistro tool server` to generate a clean starter `.py` file with example `@mcp.tool()` and `@mcp.resource()` decorators inside your workspace. Starter code runs immediately. Edit that Python file in place and click `Connect / Launch` to expose your own local functions to the model.

Typical: Scaffold a custom server when you want your local model to query a bespoke Python function or SQLite file.
Source: Model Context Protocol Authors, *MCP Python SDK & FastMCP* (2025), [MCP Python SDK repository](https://github.com/modelcontextprotocol/python-sdk).

### manager.create-bistro-tool-server

Alias: manager.custom-server-name

### manager.catalog

The MCP catalog inspector queries the connected server for its live `Tools`, `Resources`, `Prompts`, and `Resource Templates` and displays their schemas and descriptions.

Use it right after connecting a server to verify the exact parameter names, required JSON types, and URI patterns advertised over JSON-RPC before you test a tool call or enable the server in BISTRO chat. Schemas are read live from the server.

Typical: Inspect `Tools` and `Resources` right after connecting a new server.
Source: Model Context Protocol Authors, *MCP Specification 2026-07-28* (2026), [MCP specification](https://modelcontextprotocol.io/specification/2026-07-28).

#### Tools

List callable functions (`tools/list`) advertised by the server alongside their JSON input schemas and docstrings.

#### Resources

List static data URIs (`resources/list`) exposed by the connected server for direct context reading.

#### Prompts

List parameterized prompt templates (`prompts/list`) offered by the connected MCP server with their argument definitions.

#### Resource Templates

List RFC 6570 URI templates (`resources/templates/list`) advertised by the server for dynamic resource lookups.

### manager.read-catalog

Alias: manager.catalog

### manager.server-catalog

Alias: manager.catalog

### manager.mcp-operation

The MCP operation tester executes a direct `call_tool`, `read_resource`, or `get_prompt` JSON-RPC request against the connected server using the JSON arguments you supply.

Testing a tool or resource directly here isolates server bugs from model-generation bugs before you start chatting. Direct calls bypass the language model. If `call_tool` returns the expected JSON payload in this panel, the server transport is working and any downstream failure in BISTRO is a prompt or tool-parsing issue.

Typical: Run one test `call_tool` with sample JSON arguments before enabling the tool in chat.
Source: Model Context Protocol Authors, *MCP Specification 2026-07-28* (2026), [MCP specification](https://modelcontextprotocol.io/specification/2026-07-28).

#### call_tool

Invoke a named tool on the server (`tools/call`) with a JSON arguments object and inspect the returned content blocks.

#### read_resource

Fetch the raw text or binary contents of a resource URI (`resources/read`) from the connected MCP server.

#### get_prompt

Render a named prompt template (`prompts/get`) on the connected MCP server using the supplied JSON arguments.

### manager.mcp-arguments

Alias: manager.mcp-operation

### manager.run-mcp-operation

Alias: manager.mcp-operation

### manager.mcp-result

Alias: manager.mcp-operation

### manager.llama-cpp

This panel manages the local `llama-server` binary (Metal GPU build) used by the `llama.cpp · Metal (GGUF)` execution backend.

Check status to inspect the detected binary path, version, and Metal shader support, point `Pin folder` at an existing `llama.cpp/build/bin` directory on your Mac, or click `Install / Update llama.cpp` to download a verified macOS ARM64 Metal release into the kit's managed bin directory. On an M1 Max (`BENCHMARKS.md`), `llama-server` with Metal decodes `Qwen3-0.6B` (`Q4_K_M`) at 167.2 tok/s and `Qwen3-1.7B` (`Q4_K_M`) at 107.6 tok/s.

Typical: Click Check llama.cpp first; use Install / Update if no Metal `llama-server` binary is found.
Source: Gerganov & llama.cpp Contributors, *llama-server Metal Runtime* (2024), [llama.cpp server documentation](https://github.com/ggml-org/llama.cpp/tree/master/tools/server).

### manager.llama-server-folder

Alias: manager.llama-cpp

### manager.check-llama-cpp

Alias: manager.llama-cpp

### manager.install-update-llama-cpp

Alias: manager.llama-cpp

### manager.pin-folder

Alias: manager.llama-cpp

### manager.native-python

This path points to the isolated Python interpreter (`venv`) that hosts optional multimodal packages (`mlx-vlm`, `mlx-audio`, `mlx-embeddings`) outside the base runtime.

Following the layered runtime design (`venvstacks`), heavy vision, speech, and audio dependencies live in a separate virtual environment so updates to `mlx-vlm` or audio codecs never break the core inference and training environment. Environments stay isolated. Click `Check` to verify which multimodal packages are currently importable in that interpreter.

Typical: Keep the managed multimodal runtime path and click Check after building or updating.
Source: LM Studio Contributors, *venvstacks Layered Python Environments* (2024), [venvstacks documentation](https://venvstacks.lmstudio.ai/).

### manager.save-native-runtime

Alias: manager.native-python

### manager.check-native-runtime

Alias: manager.native-python

### manager.native-runtime-log

Alias: manager.native-python

### manager.multimodal-python

Alias: manager.native-python

### manager.save-multimodal-runtime

Alias: manager.native-python

### manager.check-multimodal-runtime

Alias: manager.native-python

### manager.multimodal-runtime-log

Alias: manager.native-python

### manager.layer-build-folder

The Runtime Build Workspace sets the directory on disk where the isolated multimodal Python environment (`mlx-vlm`, `mlx-audio`, `mlx-embeddings`, and companion wheels) is built and stored.

Separating the multimodal runtime from the core application bundle keeps the base kit fast to start and immune to dependency conflicts when vision or audio libraries pin newer `transformers` or `mlx` releases. When you click `Build / Update Multimodal Runtime`, the builder creates or refreshes a self-contained virtual environment inside this workspace folder, installs the pinned Apple Silicon wheel set (`mlx-vlm` for vision-language models such as `SmolVLM` and `Qwen2.5-VL`, `mlx-audio` for speech synthesis and transcription, and `mlx-embeddings` for dense Course and RAG vectors), and runs an import smoke test on each installed package. Building requires roughly 1.5–2.5 GB of free disk space on your SSD and an active network connection unless the wheels are already cached locally on disk. If an upstream package upgrade ever introduces a regression, you can rebuild cleanly inside this folder without touching your models, Courses, or core ATELIER trainer. Core dependencies stay untouched.

Typical: Leave at the default workspace runtime directory and run Build / Update once when setting up vision or audio models.
Source: Prince Canuma (Blaizzy), *mlx-vlm: Vision Language Models on Apple Silicon* (2024), [mlx-vlm PyPI](https://pypi.org/project/mlx-vlm/0.7.11/).

### manager.build-update-native-layer

Alias: manager.layer-build-folder

### manager.runtime-build-workspace

Alias: manager.layer-build-folder

### manager.build-update-multimodal-runtime

Alias: manager.layer-build-folder

### manager.atelier-training-device

This setting selects which PyTorch device (`mps` on the Apple Silicon GPU or `cpu` on ARM64 performance cores) executes Torch-based ATELIER training and interpretability passes.

When ATELIER runs on the MLX backend (`sft`, `dft`, `dpo`, `orpo`, `grpo`, `klpo`, `ppo`, `online_dpo`, `xpo`), MLX uses Apple Metal directly regardless of this selector. When a training method or interpretability job runs on PyTorch (such as `cpo`, `kto`, `rloo`, `reward`, `prm`, `decision`, `vision_sft`, structured adapters `gpart`/`gaws`, or SAE/NLA activation collection), this dial picks whether PyTorch dispatches tensors to `mps` or `cpu`. On our M1 Max benchmarks (`BENCHMARKS.md`), a 20-step LoRA SFT run on `Qwen3-0.6B` takes 4.1 s on MLX Metal (1,920 MB peak), 11.4 s on PyTorch `mps` (3,450 MB peak), and 28.6 s on PyTorch `cpu` (2,810 MB peak). Pick `mps` for 2–3× faster dense forward/backward passes; switch to `cpu` when an operator or 4-bit/8-bit Optimum-Quanto QLoRA path hits an unsupported Metal shader or when you want to keep the GPU free for interactive MLX chat. Both devices share unified RAM.

Typical: `mps` for standard PyTorch LoRA training and activation collection; `cpu` for Quanto QLoRA or custom CPU-only operators.
Source: Gupta, *Fine-Tuning Coding Agents on Mac: PyTorch MPS vs MLX* (2025), [Hugging Face MPS vs MLX blog](https://huggingface.co/blog/harshitkgupta/fine-tuning-coding-agents-on-mac-pytorch-mps-mlx).

#### mps

Run PyTorch training and hook passes on Apple's Metal Performance Shaders GPU backend.

#### cpu

Run PyTorch training and hook passes on CPU cores using Accelerate AMX and KleidiAI vector kernels.

### manager.torch-device-under-mlx-backends

Alias: manager.atelier-training-device

### manager.save-compute

Alias: manager.atelier-training-device

### manager.cpu-threads-0-one-per-performance-core

This setting controls how many OpenMP and PyTorch intra-op CPU threads (`torch.set_num_threads`) run during CPU inference and training ($0$ pins one thread per physical performance core).

Spawning more compute threads than physical performance cores or spilling matrix-vector threads onto slower efficiency cores (`E-cores`) causes barrier synchronization stalls that cut token throughput by 30–60%. Straggler threads stall every layer. Leaving this dial at $0$ queries `hw.perflevel0.physicalcpu` on macOS (or the cgroup CPU quota in Linux containers) and sets thread count to match your fast P-cores (`8` on M1 Max).

Typical: `0` (automatic P-core count) for maximum CPU GEMV throughput without E-core stragglers.
Source: ARM Software Contributors, *KleidiAI CPU Micro-Kernels for ARM Neon & SME* (2024), [KleidiAI repository](https://github.com/ARM-software/kleidiai).

### manager.memory-kept-free

This reserve (in GiB) sets how much physical unified memory Small LM Bistro leaves untouched for macOS, WindowServer, and other open apps when sizing model loads and caches.

On a Mac with $M_{\text{total}}$ GiB of RAM, the usable budget for weights and KV caches is:

$$M_{\text{budget}} = M_{\text{total}} - M_{\text{free}}$$

Here $M_{\text{free}}$ is this reserve (`4`–`6` GiB on a 32 GB Mac). Swap kills token speed. If $M_{\text{free}}$ is set too low ($<2\text{ GiB}$), macOS begins compressing pages and swapping to SSD, which stalls Metal command buffers and drops decode speed from $>100\text{ tok/s}$ to $<10\text{ tok/s}$.

Typical: `4` GiB on 16–24 GB Macs; `6`–`8` GiB on 32+ GB Macs.
Source: Apple Inc., *Activity Monitor Memory Pressure & Unified Memory* (2024), [Apple Activity Monitor guide](https://support.apple.com/guide/activity-monitor/view-memory-usage-actmntr1004/mac).

### manager.mlx-memory-ceiling-gb

This cap (in GiB) calls `mx.metal.set_memory_limit` to bound total Metal buffer allocations inside the MLX runtime ($0$ uses the automatic headroom ceiling).

Setting an explicit ceiling forces MLX to recycle cached buffers or raise an out-of-memory error before a runaway long-context prompt or large batch allocation pushes macOS into swap. Zero uses automatic sizing. Leave at $0$ to derive the ceiling automatically from `Memory kept free`, or set an explicit GiB cap when sharing the GPU with another heavy app.

Typical: `0` (automatic from `Memory kept free`), or `12`–`24` GiB when capping MLX explicitly.
Source: Hannun et al., *MLX Metal Memory Management* (2024), [MLX memory management](https://ml-explore.github.io/mlx/build/html/python/memory_management.html).

### manager.wired-memory

When enabled, MLX pins active Metal weight and KV buffers into non-pageable wired RAM (`mx.metal.set_wired_limit`) up to macOS's hardware wired limit so the OS kernel never swaps active weights to disk.

Metal GPU shaders can only read memory pages that are wired (locked) in physical RAM. If weights are not wired while background apps allocate memory, macOS may page weight shards out and fault them back in on every token. Keep enabled on Apple Silicon for consistent token latency.

Typical: Enabled (`True`) so resident MLX weights stay locked in physical RAM during generation.
Source: Hannun et al., *MLX Wired Limit & Metal Residency* (2024), [MLX memory management](https://ml-explore.github.io/mlx/build/html/python/memory_management.html).

### manager.mlx-buffer-pool-mb

This limit (in MiB) calls `mx.metal.set_cache_limit` to cap how much freed intermediate Metal buffer memory MLX holds in its fast recycling pool between steps.

During decoding and training, MLX reuses temporary activation buffers from this pool to avoid expensive `MTLDevice` page allocations on every token. Buffer reuse cuts step latency. A `256`–`1024` MiB pool keeps decoding fast without hoarding gigabytes of idle RAM after a long prefill pass finishes, while setting `0` frees every temporary buffer immediately after each step.

Typical: `256`–`512` MiB for fast buffer reuse with low idle footprint.
Source: Hannun et al., *MLX Buffer Cache Limit* (2024), [MLX memory management](https://ml-explore.github.io/mlx/build/html/python/memory_management.html).

### manager.pytorch-mps-watermark

This ratio sets `PYTORCH_MPS_HIGH_WATERMARK_RATIO` ($0.0$–$1.0$), controlling the fraction of system memory PyTorch's MPS allocator may claim before failing an allocation.

PyTorch's default MPS watermark (`0.7`–`0.8`) raises an out-of-memory error well before physical RAM is exhausted. Clean errors beat swap freezes. Lowering the ratio (`0.6`) keeps a stricter safety margin for the rest of macOS, whereas raising it (`0.85`–`0.9`) lets a borderline Torch training batch finish at the risk of triggering macOS swap if activations spike.

Typical: `0.7`–`0.8` so PyTorch MPS stops cleanly before macOS starts swapping.
Source: PyTorch Contributors, *MPS Backend Memory Management* (2024), [PyTorch MPS discussion](https://discuss.pytorch.org/t/faster-attenion-with-mps-backend/224884).

### manager.oversize-loads

When a checkpoint's weights exceed usable memory ($M_{\text{total}} - M_{\text{free}}$), `fit` automatically quantizes or streams the model so it loads cleanly, whereas `as set` attempts your exact settings and fails fast.

Before allocating a single weight tensor, the loader sums the checkpoint's `.safetensors` or `.gguf` header bytes and compares that required footprint against available unified memory (`phys_footprint` headroom minus `Memory kept free`, roughly 24 GB on a 32 GB Mac or 11 GB on a 16 GB Mac). The policy triggers whenever $\text{bytes}_{\text{requested}} > M_{\text{budget}}$. Under `fit`, the loader steps down along a deterministic fallback ladder: first it switches an unquantized FP32/FP16 request to 4-bit quantization (`mlx q4` on MLX or `int4_weight_only` on PyTorch, cutting a 14 GB 7B checkpoint to ~4.1 GB); if even 4-bit weights exceed $M_{\text{budget}}$, it falls back to `disk offload (layer stream)` so only a sliding window of transformer blocks occupies RAM at once. Under `as set`, the loader disables all automatic fallbacks and attempts your exact dtype and backend verbatim, raising an immediate out-of-memory error if the allocation cannot fit. Swap thrashing ruins interactive work.

Typical: `fit` for everyday use so large checkpoints automatically step down to 4-bit instead of freezing macOS in swap; `as set` only when running strict precision benchmarks where silent quantization would invalidate a comparison.
Source: Hannun et al., *MLX Memory Management & Quantization* (2024), [MLX memory management](https://ml-explore.github.io/mlx/build/html/python/memory_management.html).

#### fit

Automatically step down to 4-bit quantization (or disk layer streaming if 4-bit still exceeds memory) whenever the requested checkpoint footprint exceeds your usable RAM budget.

#### as set

Never alter the requested precision or backend; attempt the exact allocation and raise an immediate error if it exceeds available memory.

### manager.forget-attention-measurements

This action clears the cached per-architecture attention-kernel benchmark results (`sdpa` vs `eager`) so the engine re-measures them from scratch on the next PyTorch load.

At first load, the PyTorch engine times a short micro-benchmark comparing `sdpa` against `eager` attention for each model family and caches the winner on disk. Kernels improve across releases. Click this button after upgrading PyTorch or macOS so `auto` attention selection re-benchmarks the new runtime's Metal and CPU kernel speeds.

Typical: Click once after updating `torch` in the Packages tab.
Source: PyTorch Contributors, *Scaled Dot Product Attention* (2024), [PyTorch SDPA reference](https://pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html).

### manager.prompt-cache-reuse

When enabled, the inference engine retains the key-value (`KV`) attention cache of recent system prompts and conversation prefixes in memory and reuses the matching token prefix on the next turn.

In multi-turn chat or repeated tool calls, 80–95% of the input tokens are identical to the previous turn's prefix. Reusing the cached $K$ and $V$ states skips recomputing prefill over those shared prefix tokens, cutting time-to-first-token on a 2,048-token conversation from hundreds of milliseconds to a few milliseconds. Turn off only when measuring cold prefill throughput in benchmarks.

Typical: Enabled (`True`) for instant multi-turn chat responses.
Source: Wolf et al., *Transformers KV Cache & Generation Strategies* (2024), [Transformers generation strategies](https://huggingface.co/docs/transformers/generation_strategies).

### manager.prompt-cache-persistence

When enabled, evicted prompt KV cache blocks are spilled to the on-disk cold tier (`Cold tier (GB)`) so long system prompts, codebase contexts, or book chapters can be restored across sessions without re-running prefill.

On an Apple Silicon NVMe SSD ($>3\text{ GB/s}$), reading a saved KV state from disk is significantly faster than recomputing full quadratic self-attention over thousands of prompt tokens. Disk reads beat full prefill. Turn this off if you want zero prompt-cache files written to disk between sessions.

Typical: Enabled when working repeatedly with long static system prompts or document prefixes.
Source: Apple MLX Contributors, *MLX Prompt Cache Serialization* (2024), [mlx-lm repository](https://github.com/ml-explore/mlx-lm).

### manager.hot-tier-mb

This budget (in MiB) caps how much unified RAM the in-memory prompt KV cache (`Hot tier`) may occupy before evicting least-recently-used prefix blocks to the disk cold tier or dropping them.

A `512`–`2048` MiB hot tier holds several multi-thousand-token conversation prefixes in RAM for zero-latency turn continuation across active chats without crowding out model weights or training activations. Memory stays bounded. Setting `0` disables in-memory KV prefix caching across turns.

Typical: `512`–`1024` MiB on 16 GB Macs; `2048` MiB on 32+ GB Macs.
Source: Hannun et al., *MLX Memory Management* (2024), [MLX memory management](https://ml-explore.github.io/mlx/build/html/python/memory_management.html).

### manager.cold-tier-gb

This budget (in GiB) caps the maximum disk space used by persisted prompt KV cache files inside your scratch/cache folder before oldest entries are pruned.

When `Prompt cache persistence` is enabled, evicted KV blocks spill into this on-disk ring buffer and are pruned oldest-first once total bytes cross your GiB cap on disk. Old prefixes expire automatically. Keep at `2`–`10` GiB on NVMe storage, or set `0` to disable disk KV caching.

Typical: `4`–`8` GiB on internal NVMe storage.
Source: Hugging Face Contributors, *Local Cache Management* (2024), [Hugging Face cache management](https://huggingface.co/docs/huggingface_hub/guides/manage-cache).

### manager.root-folder

The `Root folder` and `Fast folder` paths define where Small LM Bistro stores models, datasets, adapters, conversions, and scratch files on disk.

You can keep everything in one directory on your internal SSD, or split storage across two volumes: point `Fast folder` at your internal NVMe SSD for active models, hot KV caches, and live training checkpoints, and point `Root folder` at a larger external Thunderbolt SSD (`/Volumes/...`) for your bulk model and dataset archive. Clicking `Save folders` updates the path mapping without deleting existing files.

Typical: Keep `Fast folder` on internal NVMe storage and point `Root folder` to an external SSD if internal disk space is tight.
Source: Apple Inc., *AppKit NSOpenPanel Documentation* (2024), [Apple NSOpenPanel reference](https://developer.apple.com/documentation/appkit/nsopenpanel).

### manager.fast-folder

Alias: manager.root-folder

### manager.save-folders

Alias: manager.root-folder

### manager.root-budget-gb

These soft storage budgets (in GiB) set the target disk ceilings for your `Root folder` and `Fast folder`, triggering warnings in the Storage monitor when allocated bytes cross your threshold.

Setting a budget (`50`–`200` GiB) lets the Storage gauge display percent utilization at a glance and guides cache-pruning recommendations before an internal SSD or external volume fills up completely. Active downloads never abort mid-file. Budgets act as advisory ceilings rather than hard filesystem write blocks.

Typical: Set to 70–80% of the free space you want to dedicate on each drive.
Source: Hugging Face Contributors, *Manage huggingface_hub Cache System* (2024), [Hugging Face cache management](https://huggingface.co/docs/huggingface_hub/guides/manage-cache).

### manager.fast-budget-gb

Alias: manager.root-budget-gb

### manager.hugging-face-hub-cache-model-downloads

This storage row reports disk blocks consumed by raw Hugging Face Hub model snapshots (`~/.cache/huggingface/hub` or the managed Hub cache).

Each repo folder inside the Hub cache stores content-addressed weight shards in `blobs/` and version symlinks in `snapshots/`. Hard links prevent duplication. Use the Storage mover or pruner to clean up unreferenced snapshots, remove `.incomplete` fragments, or migrate repositories into your managed library.

Typical: Prune periodically to remove superseded commit blobs and `.incomplete` shards.
Source: Hugging Face Contributors, *Manage huggingface_hub Cache System* (2024), [Hugging Face cache management](https://huggingface.co/docs/huggingface_hub/guides/manage-cache).

### manager.datasets-cache

This storage row reports disk space used by downloaded Hugging Face datasets and Arrow memory-mapped tables (`~/.cache/huggingface/datasets` and local dataset folders).

Arrow cache tables speed up repeated ATELIER and SALON runs by mapping tokenized rows directly from disk without re-parsing JSON or Parquet files, though old preprocessing caches can grow to several gigabytes over time. Delete unused dataset caches here once a study is complete.

Typical: Keep active training and evaluation datasets cached; remove one-off datasets after use.
Source: Hugging Face Contributors, *Dataset Cache Management* (2024), [Hugging Face cache management](https://huggingface.co/docs/huggingface_hub/guides/manage-cache).

### manager.mlx-conversions

This storage row tracks checkpoints converted into MLX safetensors layout on disk (`models/mlx/`).

Converting a PyTorch checkpoint into MLX 4-bit or 8-bit writes a dedicated directory of quantized `.safetensors` shards so future loads take ~0.5 s instead of re-quantizing in memory on every startup. Remove old conversions here whenever you replace a model with a newer quantization tier.

Typical: Keep your primary MLX 4-bit and 8-bit conversions in `Fast folder`.
Source: Apple MLX Contributors, *mlx_lm.convert Workflow* (2024), [mlx-lm convert.py](https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/convert.py).

### manager.training-outputs-adapters-checkpoints

This storage row tracks ATELIER run directories, including final LoRA/DoRA adapters, intermediate step checkpoints, optimizer states, and run receipts.

A rank-16 LoRA adapter file (`adapters.safetensors`) is only 10–60 MB, whereas saved Torch optimizer states (`optimizer.pt`) and frequent intermediate step checkpoints can multiply that disk footprint several times over. Checkpoints add up quickly. Prune intermediate `checkpoint-*` subfolders once you have evaluated and verified your final adapter.

Typical: Keep final verified adapters and run receipts; trash intermediate step checkpoints after evaluation.
Source: Mangrulkar et al., *PEFT LoRA Conceptual Guide* (2023), [PEFT LoRA documentation](https://huggingface.co/docs/peft/main/en/conceptual_guides/lora).

### manager.exports-and-quantized-models

This storage row tracks standalone checkpoints produced by the Quantize drawer (`bistro-modules-safetensors`, Optimum-Quanto exports, NanoQuant exports, and merged base+adapter models).

Each export is a self-contained model directory containing its own weight shards, tokenizer files, and quantization manifest ready for local loading or Hub upload. Exports are full checkpoints. Delete superseded test exports here once you have confirmed which quantization recipe you want to keep or have pushed the result to the Hub.

Typical: Retain verified exports and remove intermediate test quantizations.
Source: Optimum-Quanto Contributors, *Quantized Safetensors Serialization* (2024), [optimum-quanto repository](https://github.com/huggingface/optimum-quanto).

### manager.scratch-offload-temporary-files

This storage row tracks temporary working files: disk-offload layer buffers, persisted cold-tier KV caches, activation corpus shards, and in-progress conversion staging directories.

Nothing stored in the scratch directory is a permanent user artifact or irreplaceable checkpoint. If an interrupted job left behind staging files or you want to clear cold KV caches to reclaim gigabytes on your SSD, you can safely clean this category whenever no background job is running.

Typical: Safe to empty whenever no training, conversion, or disk-offload session is active.
Source: Hugging Face Contributors, *Cache & Temporary File Management* (2024), [Hugging Face cache management](https://huggingface.co/docs/huggingface_hub/guides/manage-cache).

### manager.language-models

This storage category groups dense and MoE text-generation checkpoints (`Qwen3`, `SmolLM2`, `Llama-3.2`, `Gemma-3`, `Olmo-2`) stored in your library.

Text checkpoints make up the bulk of local disk usage (`0.5`–`8` GB each). Precision drives disk size. Review their stored format and quantization tier in the Library table to spot uncompressed FP32 or FP16 checkpoints that could be replaced by 4-bit or 8-bit MLX copies.

Typical: Keep 4-bit or 8-bit MLX builds for daily chat and 16-bit builds only for base models you actively train or probe.
Source: Apple MLX Contributors, *mlx-lm Supported Models* (2024), [mlx-lm repository](https://github.com/ml-explore/mlx-lm).

### manager.vision-and-multimodal-models

This storage category groups image-text and audio-text checkpoints (`SmolVLM`, `Qwen2.5-VL`, `PaliGemma`, speech models) that pair a language trunk with a vision or audio encoder tower.

Multimodal checkpoints require the Multimodal Python runtime (`mlx-vlm` / `mlx-audio`) on MLX or `Vision SFT` on PyTorch, and store extra vision-tower or audio-encoder weights alongside the text decoder. Vision towers stay in 16-bit precision for sharp patch extraction. Review this row when pruning large multimodal downloads.

Typical: Keep `SmolVLM-256M` or `SmolVLM-500M` for fast local vision experiments on Apple Silicon.
Source: Marafioti et al., *SmolVLM: Redefining Small and Efficient Multimodal Models* (2025), [SmolVLM model card](https://huggingface.co/HuggingFaceTB/SmolVLM-256M-Instruct).

### manager.quantized-checkpoints

This storage category filters your library to checkpoints whose weights are already stored in compressed integer or microscaling formats (`mlx q4`/`q8`, `GGUF`, `quanto`, `bistro-modules-safetensors`).

Pre-quantized checkpoints map directly into unified memory without running an on-load quantization pass, giving the fastest cold-load times (`0.4`–`0.6` s on M1 Max for `Qwen3-1.7B-4bit`) and lowest disk footprint. Keep your daily chat models in this pre-quantized tier.

Typical: Use pre-quantized checkpoints for instant startup in BISTRO and SALON.
Source: Apple MLX Contributors, *mlx_lm.convert Quantization Pipeline* (2024), [mlx-lm convert.py](https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/convert.py).

### manager.sparse-autoencoders

This storage category groups pretrained and locally trained Sparse Autoencoder (`SAE`) dictionaries (`SAELens`, `dictionary_learning`, `Gemma Scope`, `Qwen-Scope`) stored on disk.

Each SAE checkpoint pairs encoder/decoder weight matrices ($W_{\text{enc}}, W_{\text{dec}} \in \mathbb{R}^{d \times d_{\text{sae}}}$) with a metadata file naming its exact base model, layer index, hook site (`resid_post`, `mlp_out`), and activation normalization rule.

Typical: Keep SAEs organized alongside the base checkpoint they were trained to decompose.
Source: Bloom et al., *SAELens: Sparse Autoencoders for Language Models* (2024), [SAELens repository](https://github.com/decoderesearch/SAELens).

### manager.natural-language-autoencoders

This storage category groups Natural Language Autoencoder (`NLA`) verbalizer (`AV`), reconstructor (`AR`), and Activation Oracle LoRA checkpoints stored on disk.

NLA checkpoints are lightweight LoRA adapters or paired encoder-decoder weights trained to translate residual-stream activation vectors into short natural-language explanations and reconstruct vectors back from text (`Fraser-Taliente et al., 2026`; `Karvonen et al., 2025`). Keep matched verbalizer and reconstructor pairs together for causal verification.

Typical: Keep matched `AV` and `AR` pairs together so NLA causal verification can run cleanly.
Source: Fraser-Taliente et al., *Natural Language Autoencoders* (2026), [Transformer Circuits NLA](https://transformer-circuits.pub/2026/nla/).

### manager.packages

The Packages manager inspects installed Python libraries across the core and multimodal environments, previews dependency diffs against PyPI, upgrades selected packages, and snapshots the environment before every change so you can roll back cleanly.

Small LM Bistro builds on a fast-moving open-source stack (`mlx`, `mlx-lm`, `torch`, `transformers`, `trl`, `peft`, `optimum-quanto`, `pytorch-optimizer`, `xgrammar`, `mcp`). Upgrading `transformers` or `mlx-lm` often brings immediate support for newly released model architectures on the Hugging Face Hub (such as `Qwen3.5`, `Gemma-3n`, or `SmolLM3`), whereas an unpinned transitive upgrade can accidentally break an internal API contract. Before installing any update, the package manager writes a complete `pip freeze` lock snapshot of the target virtual environment on disk so `Roll back library update` can restore that exact working version set in seconds if an upstream release misbehaves. Click `Check for updates` to compare your installed wheels against the latest PyPI releases, use `Preview changes` (`--dry-run`) to inspect which transitive dependencies would move before downloading anything, and update one coupled group (`mlx` + `mlx-lm`, or `transformers` + `trl` + `peft`) at a time before restarting the main application process cleanly. Lock snapshots make upgrades reversible.

Typical: Check for updates when a brand-new Hub architecture fails to load; preview changes first and keep the rollback snapshot.
Source: LM Studio Contributors, *venvstacks Reproducible Runtime Layers* (2024), [venvstacks documentation](https://venvstacks.lmstudio.ai/).

#### mlx

Apple's array framework for Metal GPU and unified-memory computation on Apple Silicon.

#### mlx-lm

Apple's language-model inference, quantization (`convert`), and LoRA fine-tuning library built on `mlx`.

#### torch

PyTorch tensor and autograd engine driving `MPS` and `CPU` inference, ATELIER trainers, and interpretability hooks.

#### transformers

Hugging Face model architectures, tokenizers, `GenerationConfig`, and Jinja chat-template engine for PyTorch and MLX.

#### tokenizers

Fast Rust-backed BPE, WordPiece, and Unigram tokenization library used by `transformers` and `mlx-lm`.

#### safetensors

Zero-copy, memory-mapped tensor serialization library with fast 8-byte JSON header inspection for checkpoints.

#### huggingface_hub

Client library for Hub search, Range header reads, snapshot downloads, OAuth, and repository uploads.

#### hf-xet

Chunk-deduplicated Xet storage transfer client accelerating large Hugging Face shard downloads and uploads.

#### datasets

Apache Arrow-backed dataset loading, streaming, and memory-mapped preprocessing library for training and evaluation.

#### accelerate

PyTorch device placement, mixed-precision execution, and disk-offload layer-streaming library for large models.

#### peft

Parameter-Efficient Fine-Tuning library providing `LoRA`, `DoRA`, `IA³`, and TIES/DARE multi-adapter merging.

#### trl

Transformer Reinforcement Learning library (`SFTTrainer`, `DPOTrainer`, `CPOTrainer`, `KTOTrainer`, `GRPOTrainer`, `RLOOTrainer`, `RewardTrainer`, `PRMTrainer`).

#### optimum-quanto

PyTorch quantization toolkit providing INT8, INT4, and FP8 weight/activation kernels and QLoRA base quantization.

#### pytorch-optimizer

Collection of 130+ modern optimization algorithms (`Muon`, `AdEMAMix`, `GaLore`, `Prodigy`, `Sophia`, `Lion`, `SOAP`) and learning-rate schedules.

#### gradio

Component schema and reactive state bridge used by the application's UI controller.

#### mcp

Official Model Context Protocol Python SDK (`FastMCP`, `stdio` and SSE client/server transports).

#### jsonschema

Draft 2020-12 JSON Schema validator used to check structured generation outputs and MCP tool arguments.

#### xgrammar

Pushdown-automaton token mask compiler enforcing zero-overhead JSON Schema, regex, and EBNF grammar constraints during decoding.

#### apache-tvm-ffi

Foreign-function interface runtime required by compiled `xgrammar` token-mask kernels during constrained generation.

#### mlx-embeddings

Sentence and document embedding models running on Apple MLX for Course search and BISTRO retrieval.

#### mlx-vlm

Vision-language model inference and processors on Apple MLX (`SmolVLM`, `Qwen2.5-VL`, `PaliGemma`).

#### mlx-audio

Speech-to-text transcription and text-to-speech synthesis models running on Apple MLX with Metal acceleration.

#### pydantic

Typed schema validation and JSON serialization library used across tool contracts, typed decisions, and API endpoints.

#### pypdf

Pure-Python PDF text extractor used when indexing local documents for RAG and Course search.

#### google-genai

Official Google Gemini Python SDK supported by the local server's Gemini-compatible `generateContent` endpoint.

### manager.check-for-updates

Alias: manager.packages

### manager.preview-changes

Alias: manager.packages

### manager.update

Alias: manager.packages

### manager.installer

Alias: manager.packages

### manager.roll-back-library-update

Rollback restores the exact package versions recorded in the pre-update lock snapshot, undoing the most recent `Update` operation in the selected environment.

Every time you run `Update` in the Packages tab, the installer records the prior `pip freeze` package manifest to disk first. Snapshots protect your environment. Clicking `Roll back library update` reinstalls those exact pinned wheel versions so a broken upstream package never leaves your workspace stranded.

Typical: Click immediately if a package upgrade causes import errors or model regressions.
Source: LM Studio Contributors, *venvstacks Environment Rollback* (2024), [venvstacks documentation](https://venvstacks.lmstudio.ai/).

### manager.free-memory

Free memory unloads any idle cached tensors, runs Python garbage collection (`gc.collect()`), flushes PyTorch `mps` and `MLX` Metal buffer caches, and returns unmapped heap pages to the OS.

Use it after a large evaluation sweep, SAE activation collection, or failed training batch to reclaim gigabytes of cached Metal buffers without restarting the application. Idle caches drop immediately. Resident chat models stay loaded unless you click `Unload` in the Menu.

Typical: Click whenever resident RAM stays higher than expected after a heavy job finishes.
Source: Hannun et al., *MLX Cache Clearing & Memory Management* (2024), [MLX memory management](https://ml-explore.github.io/mlx/build/html/python/memory_management.html).

### manager.restart-app

Restart cleanly shuts down background workers, flushes saved settings and Course manifests to disk, and relaunches the Small LM Bistro application process.

Upgrading compiled Python wheels (`mlx`, `torch`, `transformers`, `xgrammar`) on disk does not replace modules already imported inside the running Python interpreter. Fresh imports need a restart. Click this button after updating core packages in the Packages tab so the application relaunches cleanly with the newly installed versions.

Typical: Click after updating core packages in the Packages tab.
Source: Apple Inc., *NSProcessInfo & Application Lifecycle* (2024), [macOS process info](https://chromium.googlesource.com/chromium/src/+/HEAD/base/process/process_info_mac.mm).

### manager.restart

Alias: manager.restart-app

### manager.kind

This filter narrows the Components inventory table by subsystem role: `runtime`, `format`, `harness`, `tool`, or `data`.

Small LM Bistro integrates multiple specialized subsystems: MLX, PyTorch, and `llama.cpp` execution runtimes, safetensors and GGUF format readers, training and evaluation runners, MCP and Skill tool engines, and Arrow/FTS5 data stores. Roles group related libraries. Filtering by role lets you verify the health, path, and version of one architectural layer at a time.

Typical: `all` for a full health overview, or `runtime` when checking GPU backends.
Source: LM Studio Contributors, *venvstacks Component Inventory* (2024), [venvstacks documentation](https://venvstacks.lmstudio.ai/).

#### all

Show every registered runtime, format loader, evaluation runner, tool engine, and data component.

#### runtime

Show execution engines (`mlx`, `mlx-lm`, `torch`, `llama-server`, and the isolated multimodal runtime).

#### format

Show checkpoint, tokenizer, and grammar format engines (`safetensors`, `tokenizers`, `xgrammar`, and `optimum-quanto`).

#### harness

Show training and evaluation frameworks (`trl`, `peft`, `pytorch-optimizer`, and SALON task runners).

#### tool

Show agent and tool-calling subsystems (`mcp`, Agent Skills, and the sandboxed script runner).

#### data

Show dataset, retrieval, and storage subsystems (`datasets`, `huggingface_hub`, `hf-xet`, SQLite FTS5, and `mlx-embeddings`).

### manager.installed-only

When enabled, the Components table hides optional uninstalled modules and lists only packages and binaries currently present on this Mac.

Turn this switch off when you want to see which optional components (such as the `llama-server` GGUF binary or the isolated multimodal `mlx-vlm` and `mlx-audio` packages) are not yet installed on your machine and where to build or install them.

Typical: Off when scouting missing optional runtimes; on for a compact view of active components.
Source: LM Studio Contributors, *venvstacks Component Inventory* (2024), [venvstacks documentation](https://venvstacks.lmstudio.ai/).

### manager.models-original-hub-filenames

This storage group lists checkpoints stored in your managed `models/` folder under their original Hugging Face filenames (`config.json`, `model.safetensors`, `tokenizer.json`).

Unlike the opaque content-addressed `blobs/` hash files inside `~/.cache/huggingface/hub`, these model folders use clean, human-readable filenames on disk that can be opened directly in Finder or loaded by any local Python script or external tool without symlink indirection.

Typical: Keep your primary working models here for clean paths and fast loading.
Source: Hugging Face Contributors, *Local Model Folders & Hub Cache* (2024), [Hugging Face cache management](https://huggingface.co/docs/huggingface_hub/guides/manage-cache).

### manager.training-runs

This storage group lists individual ATELIER run folders (`runs/<name>/`), each containing its `run_spec.json`, training metrics log, final adapter weights, and any saved step checkpoints.

Inspecting this table shows which runs are consuming the most disk space (usually runs with saved Torch `optimizer.pt` states or frequent `save_every` step checkpoints) so you can clean up bulky intermediate `checkpoint-*` folders while keeping your winning adapters and receipts.

Typical: Keep final adapters and `run_spec.json` receipts; remove bulky intermediate checkpoints once evaluated.
Source: von Werra et al., *TRL Checkpointing & Output Layout* (2024), [TRL documentation](https://huggingface.co/docs/trl/main/en/index).

### manager.legacy-hugging-face-hub-cache

This storage group detects checkpoints sitting in external or legacy Hugging Face cache folders (`~/.cache/huggingface/hub`) that can be migrated into your managed library.

Using `Migrate old cache…` in the Library view previews these legacy cache entries and copies or links verified snapshots into your managed `models/` directory so all your checkpoints live under one organized storage root without re-downloading gigabytes from the Hub.

Typical: Preview and migrate legacy Hub cache folders you still use, then prune the rest.
Source: Hugging Face Contributors, *Manage huggingface_hub Cache System* (2024), [Hugging Face cache management](https://huggingface.co/docs/huggingface_hub/guides/manage-cache).

### manager.keep-free-gb
This number reserves a floor of free space on the library's disk; downloads, conversions and saves stop before they would cross it.

Here the value is gigabytes of real free space on the volume that holds the local root. The check counts allocated bytes rather than apparent size, so on an exFAT volume with large clusters a small file still consumes a full cluster and several small files can fill the budget quickly. A higher reserve leaves room for the operating system and for other work on that disk, but refuses a model download earlier; a lower one lets larger checkpoints in and leaves less headroom. The floor applies to writes made through the app's library and staging paths, not to files another program writes. When a transfer is refused, the reason names the projected size and the remaining room. Source: kit `bistro_local/paths.py` (`keep_free`).

Typical: `10` on a dedicated external volume; lower only when the disk is used by this app alone.
Source: kit `bistro_local/paths.py` (allocated-byte budgets and exFAT clusters).

### manager.python-environment
This read-only field shows the Python interpreter the page, training jobs and multimedia workers share.

The path is resolved at startup from the active runtime selection, so a signed application layer and a source checkout can point at different interpreters without changing the page code. All child processes that import the model frameworks use this interpreter; that is why a component installed elsewhere is invisible to inference until it is installed into this environment. The value is informational: changing it here is not how you switch runtimes. Use the runtime update controls in MANAGER to build or select a different stack, then restart the app so the field reflects the new selection. If the path is blank or missing, report it before installing anything, because the next operation may be writing into the wrong environment. Source: kit `bistro_local/runtime_updates.py` and the app's startup interpreter resolution.

Typical: leave as shown; check it before installing a component or reporting a missing package.
Source: kit `bistro_local/native.py`, `runtime_updates.py`.


### manager.kernels
Inspect macOS Triton, MLX Metal, PyTorch MPS, and Hub kernel packages with persistent toggles saved across processes.

No heavy frameworks load on page open. Status reads package metadata, workspace wheel audits, and worker counters while switches save straight to `settings.json`, sync immediately to the live inference worker process without restarting the app, and let read-only rows show package bounds (`kernels>=0.19.0,<0.21.0`) beside verified Metal build receipts.

Typical: Keep all switches enabled unless diagnosing a regression or benchmarking fallback execution.
Source: [Hugging Face kernels](https://github.com/huggingface/kernels) and [MLX](https://github.com/ml-explore/mlx).

### manager.macos-triton-build
Enables or disables workspace macOS Triton kernel dispatch (`triton_msl` and `triton_apple_backend`), switching cleanly to PyTorch MPS or CPU ops when disabled.

Because `triton` on Apple Silicon exists across separate experimental branches (`triton-msl`, `nbx-triton-apple` on LLVM 24, and `triton-ext` AppleGPU source with simdgroup `tt.dot` and `tt.reduce`), this toggle gates `triton_apple.rms_norm` and `triton_apple.int4_gemv` at runtime while reporting workspace ABI audit results (`metal_torch.mm` symbol checks against active PyTorch). When no matching `triton` backend is installed or the switch is off, PyTorch ops compute identical results.

Typical: Leave on when a matching `cp312` Triton AppleGPU wheel is loaded; turn off to force standard PyTorch paths.
Source: [NeuroBrix triton-ext](https://github.com/NeuroBrix/triton-ext) and [bledden triton-msl](https://github.com/bledden/triton-msl).

### manager.mlx-kernels
Master toggle gating all five Metal kernels in `mlx_fast` without erasing individual kernel preferences stored on disk.

Saved per-kernel preferences stay intact. Turning this master switch off forces stock MLX and `mlx-lm` graph execution across quantized verification matmul, packed GQA attention, fused add-RMSNorm, checkpoint multi-token prediction heads, and asynchronous device draft chains so you can run clean baseline benchmarks and restore your setup immediately when switching back on.

Typical: Leave enabled on Apple Silicon; switch off briefly for baseline A/B benchmarks.
Source: [MLX](https://github.com/ml-explore/mlx) and [mlx-lm](https://github.com/ml-explore/mlx-lm).

### manager.verify-quantized-matmul
Selects the Metal `gather_qmm` verification kernel (`qmm`) for affine 4-bit and 8-bit linear projections during multi-token speculative verification steps.

During speculative verification with batch width $K+1$, affine quantized weights require group-wise dequantization $\hat{W} = s \cdot Q + b$ on each tile. Keeping `qmm` active batches affine decoding on Metal instead of splitting proposals across single-token kernels. In this readout, $\hat{W}$ is the dequantized weight block, $s$ is the per-group scale, $Q$ is the packed integer code, and $b$ is the zero bias. Toggle off to fall back to standard MLX layers.

Typical: Enabled whenever using 4-bit or 8-bit MLX checkpoints with speculative or self-speculative decoding.
Source: [mlx-quantization-metal-kernels](https://huggingface.co/kernels/kernels-community/mlx-quantization-metal-kernels) and [MLX](https://github.com/ml-explore/mlx).

### manager.packed-gqa-verify-attention
Use grouped-query Metal scaled dot-product attention (`gqa`) matching packed KV cache layouts during verification checks.

KV heads are shared across query groups. Specifically, grouped-query models map $H_{kv}$ key/value heads across $H_q$ query heads with $g = H_q / H_{kv}$, letting Metal read KV blocks straight from packed layout without materializing expanded key and value copies across every query head during multi-token speculative verification steps or updating call counters per worker poll.

Typical: Opt-in toggle (off by default in `mlx_fast`); turn on when benchmarking GQA Metal verification against stock ops.
Source: [Universal Metal Flash Attention](https://github.com/bghira/universal-metal-flash-attention) and [Metal Flash Attention](https://github.com/philipturner/metal-flash-attention).

### manager.fused-add-and-rmsnorm
Fuses residual vector addition and RMS normalization into a single Metal dispatch (`bistro_fast_add_rms_norm`) to reduce global memory round-trips per layer.

Transformer and looped recurrent blocks add a sublayer output $u$ to residual state $x$ and normalize $h = x + u$ in one pass using $\mathrm{RMS}(h) = \sqrt{\varepsilon + \frac{1}{d}\sum_{i=1}^d h_i^2}$. Combining residual addition and normalization cuts intermediate memory bandwidth traffic in half per layer boundary. When disabled, MLX executes separate elementwise addition and fast normalization calls, useful when bisecting precision differences on short hidden vectors or boundary dtypes.

Typical: Opt-in toggle (off by default in `mlx_fast`); enable to benchmark fused residual-plus-norm against split Metal ops.
Source: [mlx-rmsnorm](https://huggingface.co/kernels/kernels-community/mlx-rmsnorm) and [MLX](https://github.com/ml-explore/mlx).

### manager.checkpoint-mtp-drafting
Toggle the Metal multi-token prediction (`mtp`) path for checkpoints bundling auxiliary prediction heads with weights.

No external draft checkpoint runs. Auxiliary prediction layers inside the target weights project hidden vectors on GPU arrays to propose candidate tokens for parallel verification, so disabling `mtp` routes those models cleanly through plain autoregressive decoding or an external draft model instead when comparing throughput or testing speculative mode isolation.

Typical: Enabled; applies only to checkpoints exposing multi-token prediction metadata.
Source: [mlx-lm](https://github.com/ml-explore/mlx-lm).

### manager.device-draft-chains
Keep multi-step speculative draft generation (`chain`) queued on the Metal stream without per-token Python sync.

Host sync stalls between draft steps. Keeping consecutive draft steps queued inside MLX builds all $K$ candidate proposals lazily on GPU arrays and synchronizes only once before target verification checks all $K+1$ candidate positions in parallel, whereas turning this switch off evaluates every draft step eagerly when debugging per-token logits.

Typical: Enabled for lower speculative latency whenever $K \ge 2$.
Source: [Draft & Verify and LayerSkip](https://arxiv.org/abs/2404.16710) and [MLX](https://github.com/ml-explore/mlx).

### manager.dory-ngpt-mlx-kernels
Readout of build and Metal verification status for `bistro_dory_ngpt_mlx` (`[mlx-noarch]`), accelerating Dory vector operations.

Dory normalizes states onto the hypersphere. Its recurrent passes call `justnorm`, `loop_inject`, and `slerp_norm` inside this portable `kernels >= 0.19` `[mlx-noarch]` package to avoid extra `float32` temporaries compared with compiled stock expressions on batched `float16` hidden rows, reporting disk verification receipts without importing MLX on the page host.

Typical: Keep `kernels>=0.19.0,<0.21.0` satisfied so `[mlx-noarch]` extensions resolve cleanly.
Source: [MLX kernel builder guide](https://huggingface.co/docs/kernels/en/builder/metal), [mlx-lm Dory PR 1988](https://github.com/ml-explore/mlx-lm/pull/1988), and [dory-mlx](https://github.com/internet-projects/dory-mlx).

### manager.metal-flash-sdpa-bridge
Compilation and accuracy readout for the Objective-C++ `bistro_metal_flash_sdpa` bridge adapting Flash Attention shaders for PyTorch 2.16 MPS.

Prebuilt Hub wheels stop below PyTorch 2.16. Compiled directly against active `2.16` headers in C++20 Objective-C++, this extension encodes shaders onto `MPSStream` without `endKernelCoalescing` or forced commits, links `umfa_ffi` when present, and matches PyTorch scaled dot-product attention to zero `float16` error.

Typical: Informational status; rebuild from `kernels/metal-flash-sdpa-torch216` after upgrading PyTorch.
Source: [kernels-community/metal-flash-sdpa](https://huggingface.co/kernels/kernels-community/metal-flash-sdpa) and [Universal Metal Flash Attention](https://github.com/bghira/universal-metal-flash-attention).

### manager.metal-flash-attention
Universal Metal Flash Attention (UMFA) is PyTorch's scaled dot-product attention on Apple silicon, encoded as Metal flash-attention kernels in one command buffer on PyTorch's own MPS stream.

The status follows a fingerprinted child check. It runs a small set of decode, causal prefill and left-padded cases against PyTorch's own SDPA before the extension replaces it. That check starts in the background when the app starts; the verdict is cached for the exact Torch build, macOS version and compiled binaries. A model load never waits for it, and neither does a first token. *Ready · passed the isolated check* means the next model load uses it; *Unavailable* names the failing case. Recompiling Torch, macOS or `libMFAFFI.dylib` invalidates the verdict and runs the check again.

An off-queue `commitStream()` used to trap on this Torch build. The encoder now submits only through the stream's own dispatch queue, never from the caller's thread. Grouped-query attention also keeps its real K/V head count, so a decode step reads the cache in place instead of copying it. Two conventions matter there: PyTorch repeats each KV head over a contiguous block of query heads, and K/V use their own sequence length for head offsets.

Typical: leave it on. The tuner still measures each implementation against eager attention, and a shape or mask outside what the kernel accepts falls back to torch's own SDPA.
Source: [Universal Metal Flash Attention](https://github.com/bghira/universal-metal-flash-attention), [PyTorch MPS stream](https://github.com/pytorch/pytorch/blob/main/aten/src/ATen/mps/MPSStream.h), and `bistro_local/kernels/mfa.py`.

### manager.hugging-face-kernels-pack
Shows the `hf-kernels` pack constraint (`kernels>=0.19.0,<0.21.0`) and installed version without querying remote Hub indexes.

Remote indexes stay untouched. Relaxing the old `0.17.2` constraint to `>=0.19.0,<0.21.0` enables Hub-resolved `[mlx-noarch]` Metal packages below `0.21.0` while package metadata checks inspect the local Python environment in memory and never import `torch` or `mlx` on page open.

Typical: Open Components to review optional runtime dependencies and environment compatibility.
Source: [Hugging Face kernels](https://github.com/huggingface/kernels).

### manager.refresh-kernels
Reload `settings.json`, package metadata, local Metal verification receipts, and live worker call counts cleanly.

Loaded models stay put. Refreshing posts a status query that polls any running execution worker for up-to-date `mlx_fast` invocation counters and `triton_apple` dispatch state while re-reading workspace wheels and disk audit receipts so host toggle state and readouts match current runtime state.

Typical: Click after running Metal tests or changing workspace kernel packages.
Source: [Hugging Face kernels](https://github.com/huggingface/kernels) and [MLX](https://github.com/ml-explore/mlx).

### manager.open-components
Switch to MANAGER Components to inspect optional package requirements, licenses, and hardware compatibility checks.

Audit optional packs there first. Components evaluates every package rule, from `hf-kernels` (`kernels>=0.19.0,<0.21.0`) to quantized loaders and audio or vision dependencies, against the active Python interpreter and detected platform hardware, showing exactly what is installed or missing before you flip kernel dispatch toggles back here.

Typical: Open Components whenever auditing optional dependencies or missing runtime packs.
Source: [Hugging Face kernels](https://github.com/huggingface/kernels).

### manager.kernel-settings
Opens MANAGER Kernels directly from Hardware to inspect build receipts and toggle runtime kernel switches.

Hardware configures memory reserves, thread counts, and default compute devices, whereas Kernels tracks workspace Triton audits, `mlx_fast` Metal dispatches, Dory nGPT Metal packages, the Torch 2.16 Flash SDPA bridge, and the Hub kernels pin alongside persistent toggles. Switch to Kernels after changing devices or updating PyTorch and MLX versions to verify active kernel state.

Typical: Visit Kernels whenever checking active Metal dispatches or macOS extension compatibility.
Source: [MLX](https://github.com/ml-explore/mlx) and [NeuroBrix triton-ext](https://github.com/NeuroBrix/triton-ext).
