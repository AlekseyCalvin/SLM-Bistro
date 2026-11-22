# Small LM Bistro · local edition

The original module tabs remain **◉ BISTRO · INFERENCE**, **◉ ATELIER · TRAINING**, **◉ SAE · COANALYSIS**,
**◉ MANIFOLDS · ⁿd 𝛭⨀n∂℮** and **◉ NLA · SHOW & TELL**, followed by the single utility tab **◉ MANAGER**.
The shared **Menu** beneath this navigation owns model selection and loading; **Model…** holds runtime/precision settings. Inference, training and
interpretability use that selection. Auxiliary SAE/NLA dictionaries and embedding models keep their own controls.
On Apple silicon, inference supports MLX, Torch MPS/CPU and llama.cpp GGUF; existing training and probing paths remain.

**MANAGER** contains the local library, storage, servers, extensions, compute, folders and updates. Click the compact
telemetry strip from any tab for the full live monitor. Disk speed is measured automatically with a bounded temporary
probe when the dialog opens; readings carry timestamps. **Add model…** opens Hub search and local model import.
The navigation stays on one line, scrolling horizontally in narrow windows.

The interface runs separately from the execution process: an idle launch imports no Torch, Transformers, MLX,
SciPy or TRL. The execution process starts on demand, stays while a model/analysis/service needs it, and releases
on unload. Chat state is mirrored in the interface so a released runtime does not erase the conversation.
See [measured footprint and verification](BENCHMARKS.md#shared-workspace-and-idle-interface-2026-11-05).

### Shared model and local library

Use **Add model…** to search Hugging Face or add existing files. Filters combine parameter size (billions), repository
download size (GB), framework, family, base/fine-tune/adapter/quant/merge relation, base model, quantization, languages,
dataset association and tags. Unknown sizes are excluded when a size ceiling is set; name-based parameter estimates
are identified. **Add locally · no download** creates a bookmark without downloading weights. Local files stay in place.
**Files** opens the configured root in Finder/the default file browser from every module.

**Model…** holds the shared dtype, quantization, execution backend, attention and RoPE controls. Extra inference
parameters come from that exact checkpoint's source signatures, GenerationConfig, configs and README examples.
Hovers identify source/revision/defaults and inferred bounds. Unknown integer ranges remain editable rather than
inventing limits. Custom generation with extra controls uses its actual Torch implementation in auto mode; attention
is still measured adaptively. Explicit backend choices remain available. Zarya-1.7B's slot parameters and
ZaryaOrthrus-1.7B's use_diffusion_mode are distinct interfaces, inspected independently.

Long operations open the custom animated helix dialog with phase, actual byte/step/token counts, percentage when a
total exists, and destination. **Activity** reopens it. Chat progress stays there without covering the streamed reply. Background metadata inspection and local Recipes do not open it. Quantized outputs register in the local library;
a completed standalone checkpoint triggers **Keep Original / Delete Original**. Only the explicit deletion action
removes the source, after output validation. Training outputs register and attach to the next chat automatically.

**Conversation → dataset** beside chat exports the conversation as **SFT or CPT**, **JSONL or CSV**, with native or explicit
ChatML, Llama 3, Gemma or Mistral formatting. Template hovers describe families and methods. Structured roles, tool
names, call IDs, arguments and results are retained; the export selects the local dataset and matching format in
ATELIER. Native checkpoint templates are preferred for model-specific tool protocols.
## Skills, MCP, typed output and retrieval

**MANAGER → Extensions → Skills** finds the shared `.agents/skills` format and installed Claude, Codex, Cursor, Gemini,
Continue, OpenCode and other harness libraries. Choose skills from the searchable menu and apply the selection;
their files stay where they are. Selected instructions join the chat's system prompt. Supporting resources load
on demand. **Compose a Skill** writes a `SKILL.md` and optional extra files to the local skill library, keeping a
previous revision when updated. Scripts run from the explicit button; enabling **Allow Skill Script Calls** also
exposes them as tools. Chat's **Run Connected Tools Automatically** switch governs automatic result rounds.

**MANAGER → Extensions → MCP** imports existing JSON/TOML server configurations or accepts commands and HTTP URLs. Saving
does not launch anything: **Connect / Launch** does. Choose which discovered tools enter chat; resources and
prompts can be inspected and invoked directly. The official MCP v2 SDK negotiates the **2026-07-28** protocol
(`server/discover`, stateless request metadata and required HTTP headers) and legacy **2025-11-25** servers.
**Create Bistro Tool Server** creates a stdio server over the selected skills and built-ins. Other custom servers
can use any configured executable. Standalone HTTP serving is available with:

```bash
local_mlx/.venv/bin/slm-bistro-mcp --transport streamable-http --port 8001
```

**BISTRO → Guided Generation · Typed Workflows** accepts JSON Schema, recursive schemas, regex, EBNF and XGrammar
structural tags. MLX and torch apply token masks; completed JSON also passes independent schema validation.
Pydantic models/dataclasses work through `bistro_local.structured.json_schema`, and exported Zod JSON schemas use
the same path. Bare grammars constrain the answer from token one. The workbench uses the serving request options;
the existing main-chat controls remain available. A workflow is a `nodes` array of typed generation, selected-tool
or value nodes with dependencies and `${node#/json/pointer}` references. Cycles and missing dependencies are
checked before execution. Token-level grammar enforcement does not establish factual correctness.

With native tools and a bare final-answer schema together, the tool format is preserved and final JSON is
validated after the call/result phase. Automatic token constraints for every mixed tool/final-schema format are
still being audited; an explicit structural-tag grammar can describe the combined output format.

**BISTRO → Retrieval · Embeddings · Reranking** builds local SQLite indexes from document attachments, uses
semantic search with optional BM25 rank fusion, and can rerank the retrieved passages. Choose **auto**, **MLX**,
**MPS** or **CPU** for embeddings. Checkpoint pooling metadata is retained (including CLS and concatenated modes).
**Use Retrieval in Chat** adds numbered source passages before a turn. The embedder/reranker and chat model take
turns holding memory. Index storage is configurable; originals remain in place. TXT/Markdown and DOCX work
directly; PDF text extraction uses `pypdf` (scanned pages still need OCR).

The API adds `POST /v1/embeddings` (float/base64), `POST /v1/rerank`, and `POST /v1/bistro/retrieve`. Embeddings
were checked on BGE-small across MLX/MPS/CPU, and cross-encoder ranking on BGE-reranker-base on MPS/CPU. Other
model families, audio/video paths, batching and DFlash/MTP remain under the implementation audit
in `docs/plans/2026-11-04-local-harness.md`; their presence in upstream projects is not a claim of validation here.

## CLI and Python API

The complete local harness requires Python **3.11+** (this Mac uses its dedicated Python 3.12 venv). Running
`slm-bistro` with no arguments still opens the app. Examples:

```bash
local_mlx/.venv/bin/slm-bistro --help
local_mlx/.venv/bin/slm-bistro discover 'small experimental' --tags custom_code --sort last_modified
local_mlx/.venv/bin/slm-bistro actions --filter mlx_train
local_mlx/.venv/bin/slm-bistro call skills_select --params '{"values": [], "scripts": false}'
local_mlx/.venv/bin/slm-bistro generate --request @request.json
local_mlx/.venv/bin/slm-bistro embed --request @embedding.json
local_mlx/.venv/bin/slm-bistro workflow --request @workflow.json
```

`actions` describes every Python UI handler's exact inputs, defaults, outputs and streaming behavior. `call` uses
the same Gradio validation and state handling without starting HTTP. Password defaults are redacted. The Python
API retains state across calls:

```python
from bistro_local.api import Session

session = Session()
actions = session.actions()
result = session.call("skills_select", {"values": [], "scripts": False})
# In an existing event loop: await session.acall(...), or async for event in session.stream(...).
```

The dedicated environment now resolves Gradio **5.50.0**, Pydantic **2.12.3** and MCP **2.3.0** together. In-app
updates preserve those compatibility bounds. Native multimodal inference uses a separate **mlx-vlm 0.7.11**
application layer, while the UI's optional mlx-vlm dependency remains 0.5.0. One compute framework supplies
torch, MLX and transformers to both exported applications. MANAGER → Native Multimodal Runtime checks or updates
that layer and can select a custom interpreter. See [the layer build guide](packaging/README.md).

MLX auto inspects a checkpoint's vision/audio/decision components before choosing a text loader, including when
the checkpoint also has custom code. Native success selects MLX; otherwise auto retains the torch architecture
ladder and MPS/CPU choice. The shared serving APIs preserve image, audio and video parts on their original turns.
Image generation, guided JSON, streamed language blocks and a native decision head pass no-download tiny-model
checks; broad audio/video and pretrained-family validation is still open. `slm-bistro predict --request @q.json`
and `/v1/bistro/decisions` run scored decisions, distinct from schema-guided generated answers.

Sign-ins and keys sit in the masthead as original geometric icons with status tooltips. Hugging Face, OpenRouter
and remote endpoint keys open transient popovers. The gear contains view controls (text size, advisor, motion,
density) and a link to MANAGER. Compute, folders, history, memory and server settings have one home in MANAGER.

**Your own files.** Every field that takes a repo id also takes a path on this Mac. The 📁 inside the field opens the
macOS file panel; typing or pasting a path works too (quotes, `~` and `file://` are fine). Nothing is copied or
uploaded: the files are used where they are. What a path holds is detected and shown in the status line:
- a model folder (config, weights, tokenizer) loads as it is: on MLX when mlx-lm runs its architecture, else torch;
- a GGUF file, a folder of GGUFs, or an Ollama blob runs on llama.cpp (a folder's GGUF is picked by On-Load
  Quantization, or named in GGUF File);
- weights without a config or tokenizer (a lone `.safetensors`, `.bin`, `.pt`, or a folder of them): a **Base Model
  or Config Source** field appears under the path; name the Hub repo or folder they were trained from, and its config
  and tokenizer are borrowed (the weights are linked, never copied; `.pt` state dicts are converted to safetensors
  in the work folder);
- a LoRA adapter folder (PEFT or mlx-lm) loads its base model and attaches itself. The base comes from the adapter's
  own config; the same field overrides it.
- a Hugging Face cache folder (`models--org--name`) or a training folder of `checkpoint-N` folders (the latest is
  used).

Every local model used once enters the shared **Active Model** library. **Find Models on This Mac** in the
discovery dialog adds what Hugging Face caches, LM Studio, Ollama, Jan, GPT4All and llama.cpp already hold, plus any folder you add
there; it reads those folders only when you press it. **Forget** removes entries from the menu, never the files.
In **Co-Load & Mix LoRA / PEFT Adapters**, adapters attach to MLX models too: PEFT adapters are converted against the
loaded model (the result matches PEFT's output to 5e-5 in float32), and two adapters are summed exactly at their
weights. ATELIER's dataset field takes a local `.jsonl` / `.json` / `.csv` / `.tsv` / `.parquet` / `.txt` file, a
folder of data files, or a `save_to_disk` folder.

A **Course** is one project across the modules: conversations, training runs, SAE/manifold/NLA work, module settings,
logs and artifact references. **Course…** creates or opens one in a chosen folder. Recording starts only after you
select a Course. Pause recording independently of saving; choose automatic local saves or **Save course**. Manual
mode keeps new work in memory until saved. Reopening restores module states and the shared model selection without
loading its weights. Existing per-module JSON histories can be imported explicitly; their source files stay intact.

Each module's **Recipe** menu holds local dial sets. Picking previews its settings; **Apply** updates those dials
without loading a model. **Save as…** stores your own recipe. These are separate from tokenizer/chat formatting.

In **Course… → Recording · local saving · private backup**, turn on both the general Hub switch and this Course's
backup switch to enable periodic private dataset backups. One dataset belongs to one Course; existing public or
unrelated datasets are rejected. Choose JSONL, real embedding vectors with provenance, or both. Checkpoint uploads
are off by default and require separately opting in with verified Hugging Face Pro status. Backups include saved
work only. The interval is configurable; **Back up saved Course now** runs the same checks immediately.

Search traces locally without a model. For semantic search, choose an already cached/local embedding model and a
backend, then build the index. Consecutive searches reuse it for an 8-second idle grace period before the representation worker releases. Embedded backups refresh a stale index while compute is idle; indexing never silently
downloads weights. Select retrieved passages with **Use these passages in chat** to include them as reference context
in later conversations. Clear the **Use Course context in chat** option to stop including them. No backup is enabled
by signing in alone. Private dataset commits and Pro account fields follow the [Hub API](https://huggingface.co/docs/huggingface_hub/main/en/package_reference/hf_api)
and [account metadata](https://huggingface.co/docs/huggingface.js/main/hub/interfaces/WhoAmIUser).

## Desktop app (macOS)

Use the existing compatible runtime on this Mac:

```bash
local_mlx/desktop/build_app.sh
```

This builds `local_mlx/desktop/build/SLM Bistro.app` (about 40 MB): a native window (AppKit + WebKit) that starts
the server, shows it, and stops it on quit. It uses `local_mlx/.venv` by default, or the interpreter selected with
`--python`. Launch never installs an environment automatically. The runtime is an additional dependency and is
included when accounting for the harness footprint.

The relocatable layer prototype ran and passed its signature check. Its redundant generated builds/exports have
been removed; source, locks and measurements remain. `--layers` reports allocated payload size before copying.
The earlier roughly 1 GB installation guideline concerns files on disk. Idle RAM has a separate target of a few
dozen MiB. An experimental [AppKit client](desktop/native/README.md) removes the Python interface and WebKit from
idle launch; it is being checked for full visual and functional parity before replacing this launcher. A general
portable release, first-run setup and complete update experience remain unfinished. See the
[installation footprint investigation](docs/PYTORCH_FOOTPRINT.md).

The development native worker uses `.native`, a small dedicated overlay with mlx-vlm 0.7.11 and its newer
validation/server libraries. It inherits Torch/MLX from `.venv` without reinstalling them, leaving Gradio's
Pydantic unchanged. This is an active runtime dependency and is retained during test cleanup. To inspect or
recreate its pinned dependency differences:

```bash
local_mlx/.venv/bin/python local_mlx/packaging/native_overlay.py
local_mlx/.venv/bin/python local_mlx/packaging/native_overlay.py --install
```

| Build option | Effect |
| :--- | :--- |
| `--python PATH` | Select an existing compatible environment. |
| `--live` | Run the repo's sources in place, so edits show on the next start. |
| `--sign "Developer ID Application: …"` | Hardened-runtime signature for distribution (ad-hoc otherwise, which runs only on this Mac). |
| `--notarize PROFILE` | Notarize and staple (`xcrun notarytool store-credentials PROFILE …` once). |
| `--dmg` | Also make `SLM-Bistro-<version>.dmg` with an Applications link. |

On this Mac it was built with `--live --python local_mlx/.venv/bin/python`, so it reuses the existing venv.
**File → Show Launcher Settings File** opens
`~/Library/Application Support/SLM Bistro/launcher.json`, which can override `python`, `source`, `port`, `envDir`,
extra `env` variables for the server, and `devtools` (Inspect Element). Downloads ask where to save; links to other
sites open in the browser; **File → Show Server Log** opens `~/Library/Logs/SLM Bistro/server.log`. A restart from
MANAGER (after library updates) reconnects by itself.

**MANAGER → Server → Client Template** also includes `google-genai` and Gemini typed-generation examples. The local
`/v1beta/models/{model}:generateContent`, `:streamGenerateContent` and `:countTokens` endpoints accept media,
function call/result turns, sampling options, multiple candidates and JSON Schema output. Google Schema's
uppercase types are normalized; recursive JSON Schema references are retained. Send the local API key as
`x-goog-api-key` or Bearer authorization. Google-hosted search, code execution and private file IDs belong to
their provider; use declared local functions and accessible media instead.

## Start

```bash
./local_mlx/run.sh
```

The app opens at http://127.0.0.1:7862 using the existing `local_mlx/.venv`. If it is missing, launch reports the
required path without creating a venv or downloading packages. To use another compatible environment:

```bash
BISTRO_PYTHON=/path/to/python ./local_mlx/run.sh
```

That environment needs the package installed first (`python -m pip install -e /Users/SOON/Free_SLM_Bistro`).
`local_mlx/requirements-local.txt` pins the exact versions this was built and measured with.

Other switches:

| Variable | Effect |
| :--- | :--- |
| `PORT` | Port (default 7862). |
| `BISTRO_OPEN_BROWSER=0` | Don't open a browser tab. |
| `BISTRO_LOCAL_ROOT` | Root folder for downloads, conversions, adapters and exports (overrides the saved one). |
| `BISTRO_FAST_DIR` | Fast folder for the KV disk tier and streamed block copies. |
| `BISTRO_SETTINGS_DIR` | Where `settings.json` lives (default `~/.bistro_local`). |
| `BISTRO_NO_MLX=1` | Torch-only build, even on Apple silicon. |
| `HF_HUB_CACHE`, `HF_DATASETS_CACHE` | If you already set these, they win over the root. |

### Miniconda

Your Miniconda base has Python 3.10.0 and gradio 3.50. The app needs gradio 5.49 and current transformers, torch
and mlx-lm. Upgrading base would change packages other projects may rely on, so make a separate env instead:

```bash
conda create -n slm-bistro python=3.12 -y
```

```bash
conda run -n slm-bistro python -m pip install -r /Users/SOON/Free_SLM_Bistro/local_mlx/requirements-local.txt
```

```bash
conda run -n slm-bistro python -m pip install --no-deps -e /Users/SOON/Free_SLM_Bistro
```

```bash
BISTRO_PYTHON="$(conda run -n slm-bistro which python)" ./local_mlx/run.sh
```

Or run `slm-bistro` inside that env. This takes about 1.5 GB on the internal disk, like the venv.

## Where files go

| What | Where | Budget |
| :--- | :--- | :--- |
| Hub downloads, datasets, MLX conversions, adapters, exports | the **root**: `/Volumes/soonRICO/bistro_local` on this Mac (set in MANAGER) | 10 GB real |
| KV disk tier, streamed block copies | the **fast folder**: `~/.bistro_local/fast` (internal) | 1.5 GB |
| Python packages | `local_mlx/.venv` (internal) | about 1.5 GB |
| Settings, attention measurements | `~/.bistro_local/settings.json`, `attention.json` | |
| Sign-in and keys | macOS Keychain, service "SLM Bistro" | |

Budgets count **real** allocated bytes. On exFAT every file takes at least one 128 KB cluster, which Finder's folder
sizes and the Hub's own sizes do not show. A download that would break the budget is refused before it starts.
If the root's drive is unplugged, the app falls back to `~/.bistro_local/data` and says so in the status line.

macOS writes a `._name` twin next to every file on exFAT drives. The app removes them (`dot_clean -m`) in its own
folders. They waste a cluster each and break the Hub cache scanner.

### soonRICO is linked at USB 2.0

The global monitor dialog reads the USB tree. soonRICO's enclosure enumerates as a Realtek bridge (`0bda:9201`, "RTL9201") on
the Mac's USB 2.0 bus, at **480 Mb/s** and 500 mA. It reads and writes at about 39 MB/s, so a 1 GB model takes about
25 s to load. A USB 3 enclosure plugged straight into the Mac with a USB 3 data cable (not a charge-only cable, and
not through a USB 2 hub) usually gets 5–10 Gb/s, which is ten times faster or more. If it still shows 480 Mb/s
that way, the enclosure itself is USB 2 only. Opening the monitor dialog refreshes speed readings automatically (at most once per minute).

## The tabs

- **◉ BISTRO**: the Space's chat, with a model menu headed by ten verified MLX 4-bit repos. **Execution Backend**
  picks the runtime: `MLX (auto → torch)` (default), `MLX only`, `llama.cpp · Metal (GGUF)`, `torch · MPS`,
  `torch · CPU`, or the torch offload and pipeline modes. In auto mode a GGUF repo or file goes to llama.cpp by
  itself. The **llama.cpp · GGUF** accordion sets the GGUF type to fetch, KV cache type, context and GPU layers. The **MLX Runtime · Memory · KV Tiers** accordion holds:
  - wired memory, buffer pool and memory ceiling;
  - Resident Blocks, Expert Slots, Read-ahead and Offload Drafts, for models larger than free memory (below);
  - prefill chunk;
  - KV bits, rotating KV, and KV tiers with hot and cold budgets;
  - idle and pressure unload, which act on spare memory above a reserve (Splash's rule), not on the pressure level
    alone;
  - a draft model for speculative decoding;
  - Convert to MLX, including mlx-lm's per-layer mixed-bit recipes (`mixed_3_6` and others).

  **Models larger than free memory** load anyway (MANAGER → compute → Oversize Loads, `fit` by default). A dense
  MLX model keeps the blocks that change its hidden state most in memory and streams the rest from disk, one block
  ahead of the GPU; while it streams, the chat drafts tokens from prompt lookup or the resident blocks and verifies
  several per pass over the streamed weights. An MoE model keeps attention and routers in memory and caches its
  routed experts per layer, predicting the next layers' experts from their routers and reading them early. Outputs
  match the fully loaded model. Torch loads switch to disk offload, and llama.cpp places its GPU layers with `--fit`.
  When other apps need memory later, an idle model gives blocks or expert slots back instead of being unloaded, and
  takes them back when memory returns.

  Controls that only torch implements (beams, contrastive, DoLa, static cache) are named in the status line when
  MLX ignores them. **On-Load Quantization** offers the `mlx …` formats for MLX and the Space's torch schemes for
  torch. Picking a torch scheme loads on `torch · CPU`. On Arm CPUs it adds `dynamic_int4` (int4 weights, int8
  activations), the fastest torch-CPU scheme here: twice bf16's speed on Qwen2.5-1.5B. Use it for models MLX cannot
  run.

  **Tools · Function Calling** gives the chat functions to call on every runtime:
  - **Built-in Tools**: `calculator` and `current_time`. They run on this Mac, and their results go back to the
    model until it answers in text (**Tool Rounds**).
  - **Tool Schemas (JSON)**: OpenAI function tools of your own. Answer each of their calls with a message
    `/tool <result>`.

  The model's chat template renders the tools when it has a tool format (Qwen, Llama 3.x, Mistral, LFM2, Granite …).
  Other templates get the Hermes `<tool_call>` prompt. **Model's Call Format** shows which applies.

  **Remote models** chat through the official client libraries: type `openrouter:vendor/model`, `openai:model`,
  `anthropic:model` or `ollama:model` as the Custom Hub Repo ID. Keys come from the masthead sign-ins. History,
  the system prompt, sampling dials, stop strings, reasoning on/off and tools go with each request (Anthropic's
  current SDK takes no sampling parameters). Tool calls come back into the chat's tool loop.
- **◉ ATELIER**: every Space training mode on torch, on the Apple GPU (MPS) by default or the CPU (MANAGER →
  compute), plus **MLX Fast Path**: LoRA, QLoRA, DoRA or full
  fine-tuning through `mlx_lm lora`. Finished adapters enter the shared library and attach to the next chat automatically. Tool-calling datasets
  train as SFT on both paths: TRL / OpenAI `messages` with `tool_calls` and `tools`, xLAM (`query`, `tools`,
  `answers`), ShareGPT `function_call` / `observation` turns, and Hermes text. Rows are rendered with the model's
  own tool format, or in Hermes form when its template has none.
- **◉ SAE**, **◉ MANIFOLDS**, **◉ NLA**: existing Torch instruments use the shared model selection. A probe that
  needs Torch hooks switches the subject through the Torch loader; auxiliary SAE/NLA checkpoints remain distinct.
  MLX-only packed weights are not a guarantee of Torch-hook compatibility; select a compatible checkpoint/runtime.
- **◉ MANAGER**: local model/artifact library; storage inventory and scoped deletion/moves; server protocols and
  client templates; Skills/MCP extensions; runtime installation, compute, folders, dependency updates, history and
  app lifecycle. Full telemetry lives in the global popup, accessed by clicking the compact strip.
- **Masthead sign-ins**:
  - **Hugging Face**: one sign-in for every tab, replacing the per-tab token boxes. **Sign In with Browser** uses
    OAuth with PKCE (it needs the client ID of an OAuth app registered at huggingface.co/settings/applications/new
    with redirect URI `http://127.0.0.1:7863/callback`), or paste an access token once. A token from `hf auth login`
    or an exported `$HF_TOKEN` is used as is.
  - **OpenRouter**: **Sign In with OpenRouter** is OpenRouter's PKCE flow: the browser asks you to authorize, the
    reply comes back to `http://localhost:3000/openrouter`, and the app exchanges it for a key. Used by remote chat
    and SAE feature explanations. Pasting a key also works.
  - **Keys**: OpenAI and Anthropic keys, and the Ollama host, for remote chat.
  Every secret is kept in the macOS Keychain (service "SLM Bistro") and never reaches the page.
- **MANAGER → Compute · Folders · Updates**:
  - **Runtimes**: MLX, torch and llama.cpp, each with its version, device and what it runs. Also every
    `llama-server` found (app installs, Homebrew, PATH): the newest is used unless a folder is pinned.
    **Install / Update llama.cpp** fetches the newest official build for this machine into
    `~/.bistro_local/llamacpp`.
  - **Compute**: the training device (MPS or CPU), the torch device for interpretability tools while the chat runs
    on MLX, CPU threads, **Oversize Loads** and **Forget Attention Measurements** (see below). Every load is sized
    (weights, a 4K-token KV, prefill activations) against free memory before it reads weights. `fit` fits a load
    that needs more (streamed blocks, expert cache, torch disk offload, llama.cpp `--fit`); `as set` loads it as
    configured and notes that macOS will compress or swap other apps.
  - **Folders**: the root and its budgets, the fast folder, and one folder per kind
    (LMs, VLMs, quantized models, adapters, datasets, SAEs, NLAs, Hub cache, MLX conversions, exports, scratch). Each defaults to `<root>/<kind>`.
    Changes apply after a restart.
  - **Libraries**: installed and newest versions of mlx, mlx-lm, torch, transformers, datasets, the Hub libraries,
    peft, trl and the rest; **Preview Changes** shows what the resolver would install, **Update** installs, **Restart
    App** loads them. gradio stays below 6 and huggingface_hub below 2 (gradio 5 requires it) until the shared UI
    moves to gradio 6.

### Attention on torch

Torch loads with **Attention Kernel = auto** pick their attention by measurement, per model, dtype and device:
eager attention is the reference, and `bistro` (PyTorch's fused SDPA, with an exact blocked fallback for softcap,
attention sinks and attention weights), `sdpa` and the model's own are each run on a two-row probe with left padding.
The fastest whose next-token distributions match the reference (mean KL ≤ 0.08, every row ≤ 0.12) wins. Remote-code
models are measured like any other, so one that ignores its config's attention setting is caught. When such a
model calls its own module-level `eager_attention_forward`, a fused SDPA twin replaces it once the twin matches the
original in float32 on that model's real inputs. Results are kept in `~/.bistro_local/attention.json`.

## API server

**MANAGER → Server**, or headless:

```bash
local_mlx/.venv/bin/python -m bistro_local.serve --model mlx-community/Qwen3-0.6B-4bit --port 8000
```

An installed package also has the `slm-bistro-serve` command. Headless flags: `--backend`, `--host`, `--max-tokens`,
`--no-load-on-request`, `--cors` and `--grpc-port`; `$BISTRO_API_KEY` sets a key. One server speaks four APIs on
the same port:
- **OpenAI**: `/v1/chat/completions`, `/v1/completions`, `/v1/models`. Use base URL `http://127.0.0.1:8000/v1`.
- **Open Responses** ([openresponses.org](https://www.openresponses.org), spec 2026-04-24), which OpenAI's
  Responses clients also speak: `POST /v1/responses` (JSON or form body, streamed as SSE), WebSocket mode on
  `ws://127.0.0.1:8000/v1/responses`, and `POST /v1/responses/compact`. Also, as in OpenAI's API: `GET` and
  `DELETE /v1/responses/{id}`, `GET …/input_items`, and `POST …/cancel` for `background: true` requests.
- **Anthropic**: `/v1/messages`, `/v1/messages/count_tokens`. Use base URL `http://127.0.0.1:8000`.
- **Ollama**: `/api/chat`, `/api/generate`, `/api/tags`, `/api/show`. Use host `http://127.0.0.1:8000`.

All three stream and take tools: function tools, `tool_choice` (`auto`, `none`, `required` or a named function),
tool results in the history, and reasoning returned apart from the answer. Extra fields such as `top_k`, `min_p`,
`repetition_penalty` and `chat_template_kwargs` are accepted. Requests run one at a time on the loaded model; a
request naming another loadable model loads it (unless turned off). With no key the server listens only on
127.0.0.1. Set a key before you choose `0.0.0.0`.

On `/v1/responses`, `tool_choice` also takes `allowed_tools`, and `previous_response_id` continues a stored
response. `store: false` keeps a response out of the store; on a WebSocket it can still be continued on the same
connection. A compaction item from `/v1/responses/compact` starts a new chain with the context it holds.

**gRPC** (switch in MANAGER → Server, or `--grpc-port 50051`): package `bistro.openresponses.v1`, defined in
`bistro_local/proto/openresponses.proto`. It has `Responses` (Create, CreateStream, a bidirectional Session like the
WebSocket mode, Compact, Get, Delete, Cancel, InputItems), `ChatCompletions` and `Models`. Bodies and events are the
same JSON objects, carried as `google.protobuf.Struct`. Health checking and reflection are on, so this works without
the .proto:

```bash
grpcurl -plaintext -d '{"body": {"model": "mlx-community/Qwen3-0.6B-4bit", "input": "Hi"}}' 127.0.0.1:50051 bistro.openresponses.v1.Responses/CreateStream
```

The same key applies (metadata `authorization: Bearer …` or `x-api-key`). An error carries a gRPC status and the
Open Responses error object in the `openresponses-error` trailer.

## Speed and memory on this M3

See `BENCHMARKS.md`. On Qwen3-0.6B-4bit, the Bistro MLX path decodes as fast as plain `mlx_lm.generate` and
gives the same greedy text, using 0.5 GB of MLX memory. `DESIGN.md` maps every Space feature to its runtime and
lists the oMLX ideas taken or left.

## Other systems

The package is the same everywhere. Without Apple silicon (or without mlx installed) it runs torch only.
`torch · CUDA` shows up on a CUDA machine, and Bistro's own telemetry bar replaces the Mac one. MANAGER keeps storage and utility controls on
every system; detailed macOS monitoring uses platform-specific counters.
