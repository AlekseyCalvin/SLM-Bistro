# Small LM Bistro · local edition: design

The local edition preserves the Space's inference, training and interpretability modules, with one shared model
selection across BISTRO, ATELIER, SAE, MANIFOLDS and NLA. MANAGER is the sole utility tab. On Apple silicon,
inference can use MLX, Torch MPS/CPU or llama.cpp. Global dialogs provide discovery, live diagnostics and progress.

Local changes live in `bistro_local`; guarded shared extension hooks retain empty/CPU defaults on the Space.
The root Space entry point and deployment set are not deployed by local work.
## Layout

| Path | Role |
| :--- | :--- |
| `ui_host.py`, `app_backend.py` | Lightweight cached UI and on-demand execution process; mirrored session state, complete message snapshots across the streaming boundary. |
| `workspace.py`, `inference_metadata.py`, `conversation_data.py`, `progress.py` | Shared selection/library, repo-scoped controls, training-data exports and real operation progress. |
| `api.py`, `cli.py` | Headless UI-handler discovery/execution with shared preprocessing, state and generators; lightweight commands for inference, Hub, skills, MCP, representations and workflows. |
| `skills.py`, `extensions.py`, `mcp_runtime.py` | Selected skill instructions/resources/scripts and the shared external-tool registry; MCP SDK v2 task-owned connections, modern/legacy transports, custom server. |
| `hub_catalog.py` | Combined metadata filters and independent local bookmarks; no collection mirroring in the UI. |
| `structured.py`, `workflows.py` | XGrammar token masks, independent JSON Schema validation, Pydantic/dataclass schema conversion, typed decisions and dependency-checked DAG execution. |
| `representations.py`, `representation_api.py`, `retrieval.py` | Embedding/reranker lifecycle, checkpoint pooling, HTTP endpoints, SQLite vector/FTS indexes, optional rank fusion and source-attributed chat retrieval. |
| `pyproject.toml` (repo root) | Package `slm-bistro`: `bistro` plus `bistro_local` (from `local_mlx/bistro_local`). Console script `slm-bistro`. `mlx` and `mlx-lm` install only on `darwin`/`arm64`. Not part of the Space deploy set. |
| `local_mlx/run.sh` | One-command launch. Uses `$BISTRO_PYTHON`, else `local_mlx/.venv` (created on first run). |
| `bistro_local/__init__.py` | Points the Hub, datasets and work caches at the configured root before `bistro` loads. Sets `IS_MAC` and `HAS_MLX`; `BISTRO_NO_MLX=1` forces the torch-only build. |
| `paths.py` | Root and fast folders, per-kind folder overrides (`FOLDERS`, `folder()`), budgets in real allocated bytes, settings in `~/.bistro_local/settings.json`, exFAT AppleDouble cleaning. |
| `attention.py` | `bistro` attention (fused SDPA + exact fallback), the SDPA guard, remote-code SDPA twins, and `tune()`, which picks each model's attention by measurement. |
| `account.py` | One Hugging Face sign-in (OAuth with PKCE, or a pasted token), OpenRouter's PKCE sign-in and the other keys, in the Keychain; sets `$HF_TOKEN` and the providers' env vars. |
| `projects.py`, `course_cloud.py`, `course_vectors.py` | Cross-module Course projects, save policy, optional private backups and real embedding search. |
| `courses.py`, `ui/course_bar.py` | Legacy history import, local Recipe storage and restorable-component hooks; no per-tab Course strips. |
| `remote.py` | `provider:model` chat on the official openai / anthropic / ollama clients. |
| `llama_local.py` | llama.cpp: build discovery and install, per-build flags, Metal offload, GGUF routing and nearest-type choice, `LlamaBundle`, the chat stream. Builds on `bistro.llamacpp`. |
| `updater.py` | Library table (installed vs PyPI, respecting holds), resolver preview, upgrade through uv or pip, in-place restart. |
| `dual.py` | `DUAL`, the runtime facade the BISTRO tab calls as `ENGINE`. It also holds the torch device move (MPS / CUDA) and `torch_stream_response` for torch-only builds. |
| `mlx_engine.py` | `MLX` engine and `MS` settings: support check, load, on-load quantization, memory limits, watchdog (with rebalancing), logits processors, `spec_generate` (prompt lookup and other drafts) and `verify_pick` (the accept-or-resample rule). |
| `engine/spec_auto.py` | Automatic speculation: resolves checkpoint MTP → a matched drafter → self-speculation → n-gram lookup per model and machine, fetches a small candidate in the background while lookup runs, records acceptance/speed per reply, steps a losing method down, and keeps the verdict per machine/runtime/revision. |
| `offload.py` | Loads larger than free memory: the fit plan, layer streaming with read-ahead (`preadv` into MLX buffers), the exact MoE expert cache with router-ahead prefetch, drafting from the resident layers, rebalancing. |
| `headroom.py` | Splash's host-memory headroom, the GPU budget and `room()`, the bytes a load may take. |
| `mlx_chat.py` | `stream_response` with Bistro's signature: MLX decode job on the MLX thread; torch bundles go to Bistro's own loop. |
| `kv_tiers.py` | `KV`: prompt cache, hot in RAM and cold on disk. |
| `cpu_quant.py` | Torch-CPU schemes for Arm: `dynamic_int4` (int4 weights, int8 activations on PyTorch's KleidiAI kernels; head in int8), added to `bistro.cpu_kernels.SCHEMES` at start-up. Also sets the `qnnpack` engine, without which macOS fails `dynamic_int8` with `NoQEngine`. |
| `mlx_train.py` | MLX LoRA / QLoRA / DoRA / full fine-tuning through `mlx_lm lora`. |
| `macmon.py` | macOS readings without sudo; the telemetry bar. |
| `storage.py` | Download inventory, delete plan and execution, Hub-repo moves. |
| `sources_local.py` | Citations for the local runtime; rendered after `bistro.sources.SOURCES` in the app only. |
| `ui/` | MLX runtime and llama.cpp accordions, MLX ATELIER fast path, shared workspace and global dialogs, consolidated MANAGER, `chrome` (masthead, sign-in popovers, CSS/JS), `course_ui` (shared Course projects and local Recipes). |
| `train/`, `lean/` | The training registry, job runner and API (`train/`, see Training core), and the stdlib host: `lean/server.py` routes, `state.py` (state topics), `card.py` (model cards), `evalpage.py` (task preview), `term.py`, `agents.py`. |
| `evals/` | Benchmark tasks as YAML, scorers, the Calliope-ts meter scanner (through `js.py`), the lm-eval bridge (`harness.py`), row loading, MLX / torch engines, the job process and `/api/evals/*` (SALON). Stdlib, PyYAML and Jinja2 in the host. |
| `packs.py` | Optional components: catalog, allocated sizes, install plans, install / remove, inventory. `importlib.metadata` and `uv` only. |
| `web/` | The page: `js/` (`rx.js` signals, `core.js` store, `fields.js` registry fields, `atelier.js`, `salon.js`, `components.js`, `card.js`), `vendor/signalium.js`, CSS. |
| `desktop/` | `SLMBistro.swift` (the macOS shell), `build_app.sh` (bundle, icon, signing, notarization, DMG), `AppIcon.icns`. |
| `bench/` | `run_all.sh` / `bench_mlx.py`: the measurements in `BENCHMARKS.md`. `bench_cpu_quant.py`: torch-CPU schemes vs MLX at 7B layer shapes. `bench_mps_attention.py`: torch attention paths on MPS. |

## Native interface migration

`desktop/native/` builds an experimental AppKit client from the canonical exported layout and handler graph.
It starts as one native process; operation handlers run through `native_ui_worker.py` on demand. The existing
launcher remains the default until the native client passes complete visual/workflow parity and the RAM ceiling
through startup, navigation and return from operations. `native_metrics.py` supplies a small collector while the
native monitor is open. See `desktop/native/README.md` and `bench/results/native-ui-2026-11-06/README.md` for
measured results and unresolved gates. The earlier installation-size budget does not set an idle RAM allowance.

## Runtime routing

Local loaders always permit custom model, tokenizer, processor and config code. MLX `load_model` receives
`trust_remote_code=True`, and its tokenizer receives it in `tokenizer_config_extra`; a `model_file` checkpoint
bypasses the stock class-name precheck. `remote_code.install()` covers indirect Transformers resolutions. The shared
architecture bridge retains its registered-class recovery path through an optional context hook, empty on the Space.
The former false-valued UI switch cannot cause a local permission prompt. Registration itself parses data only.


The expanded harness audit is `docs/plans/2026-11-04-local-harness.md`. It preserves the full requested scope and
distinguishes implemented surfaces from representative tests and remaining work. The monitor keeps its table,
SVGs and cells mounted, patches changed nodes in place, and skips updates for hidden views. Filesystem allocation
and USB discovery are sampled in a background worker at most once a minute, rather than every render.

Representations share the single-model lifecycle with DUAL: loading a representation unloads a generative model;
a generative or interpretability torch load releases the representation. Embedding pooling comes from the
checkpoint, including `1_Pooling/config.json`; mlx-embeddings' default output may use a different pooling mode.
For a cross-encoder, retain its actual classification head. A native MLX model without a reranking scoring method
uses torch in auto mode. `native.py` owns a separate MLX worker and `native_worker.py` loads full multimodal
models through mlx-vlm, preserving checkpoint processors, tool formatting and grammar constraints. Component
metadata selects that path before a text loader can discard a vision/audio tower; custom code and a config can
coexist. Unsupported native architectures retain the torch ladder in auto mode. The worker uses the same exact
layer/expert offload controller, and returns all its model memory when stopped. Full family/audio/video coverage
remains under audit; a tiny LLaVA vision/language graph, guided JSON, streamed blocks and a custom decision head
are verified. Torch HTTP media preparation retains processor tensors and runs them on the model's selected device.

`packaging/venvstacks.toml` supplies a shared compute framework with separate UI and native application locks.
**Footprint correction (2026-11-05):** the generated full-stack bundles exceeded the user's storage budget and
have been deleted. Their source/locks describe a tested prototype, not a compact release. The working environment
uses lossless APFS compression; the complete Torch package measured 623 → 246 MB before regenerable-bytecode
cleanup, retaining CPU/MPS, headers, compiler and debug tools. See `docs/PYTORCH_FOOTPRINT.md` for measurements,
capability checks and the clarified storage policy. The user now accepts the baseline around 1 GB for local_mlx
with modest growth for features. Compression does not prove zero performance impact. Cleanup also removed the
only selected native 0.7.11 runtime; this was corrected with `.native`, an eight-package overlay sharing `.venv`
compute libraries. It is a retained working dependency, not a test export. Launchers no longer bootstrap full
environments implicitly; general distribution/first-run setup remains under audit.
The tested native layer has mlx-vlm 0.7.11/Pydantic 2.14.2/Starlette 1.10; the UI retains Gradio 5.50/Pydantic
2.12.3/MCP 2.3. The wheel includes theme assets and layer resources. `layers.py` stages source, builds and
exports with official venvstacks, verifies the actual artifact, then promotes it with rollback. Source hardlinks
are detached before synchronization. Launchers derive paths from relative metadata without rewriting signed
resources after a move; worker source bootstrapping imports only Bistro code, not the UI's library directory.
The native generator also retains the user's wired-memory cap instead of adopting mlx-vlm's full working set.
See the packaging
guide for signed-bundle update limitations and minimum macOS version.

MCP connections own one asynchronous task for their entire SDK context lifetime. UI/model worker calls enter a
queue on that task, so AnyIO contexts exit in the task that entered them. Discovery/import starts no process.
Selected tools are namespaced, schema-validated and removed on disconnect. The SDK handles modern discovery,
per-request metadata/headers, cache hints and legacy negotiation. Standalone custom servers expose selected
built-ins and skills, plus a skill resource and prompt; external server forwarding is deliberately explicit.

Structured decoding uses a request-local matcher per row. Before masking, matchers reconcile with actual token
histories (including rejection rollback and reordered beams); the MLX decoder accounts for its shortened
post-prefill input history. CPU/MPS use a device boolean mask; MLX uses XGrammar's Metal mask implementation.
Plain JSON responses are independently validated. Structural-tag constraints retain the text/reasoning/tool
splitter. Automatic combinations of arbitrary native tool grammars and final-answer schemas still need coverage.

`DUAL.load` resolves the repo, then picks a runtime from **Execution Backend**:

- `MLX (auto → torch)`: `check_mlx_support` reads only `config.json` and the file list. MLX takes the repo when it
  has `model*.safetensors`, a `model_type` that mlx-lm implements, and no torch-only quantization format (GPTQ,
  AWQ, bitsandbytes, quanto and similar). Otherwise the repo goes to torch on the GPU. The verdict is cached per
  session, and a torch model is unloaded only once MLX is known to take the repo.
- A **GGUF** in auto mode (a GGUF File named, a local `.gguf`, or a Hub repo whose only weights are `.gguf`
  files) goes to llama.cpp, which runs it as it is. Torch would first dequantize it to 16/32-bit weights. Without a
  llama.cpp build the status line says so, and torch takes it.
- `MLX only`: as above, but raises instead of falling back.
- `llama.cpp · Metal (GGUF)`: `bistro.llamacpp` (the Space's backend) through `llama_local`. Any repo works:
  1. its own GGUFs, taking the requested type, else the nearest one it has;
  2. a GGUF sibling repo on the Hub;
  3. a one-time conversion with llama.cpp's converter.

  `llama-server` runs with every layer on the GPU and the GGUF's own chat template, and keeps the KV cache of the
  shared prompt across turns. Controls only torch has (beams, contrastive, DoLa, CFG, steering) are named as ignored.
- A torch-CPU quantization choice (`dynamic_int4`, `int4_weight_only`, quanto …) with an MLX backend loads on
  `torch · CPU` and says so; MLX would otherwise load the model unquantized. With `MLX only` it raises. With a GPU
  backend the quantized model stays on the CPU, and the status line says that too.
- `torch · MPS` / `torch · CUDA` (only the one that exists is listed): Bistro's torch engine loads the model (the
  full §5 ladder), then `_to_device` moves text models to the GPU. fp32 becomes bf16 (fp16 on CUDA cards without
  bf16). One forward is checked, and on failure the model stays on the CPU in fp32.
- `torch · CPU`, `disk offload (layer stream)`, `transformers pipeline`: Bistro's own modes.
- Attached steering forces torch. STEER's interventions are torch forward hooks, so in auto mode a BISTRO load
  goes to torch while any intervention is attached. With `MLX only`, the chat says steering is not applied.

Only one model is in memory. A torch load anywhere (BISTRO, SAE, MANIFOLDS, NLA, oracle, trainer hot-swap)
first unloads the MLX model and stops `llama-server`, because `bistro.engine.ENGINE.load` is wrapped. An MLX load
unloads the torch model and stops `llama-server`; a llama.cpp load unloads both.

**llama.cpp builds** (`llama_local.choose`). The candidates are:
- a folder pinned in MANAGER;
- the app's own installs (`~/.bistro_local/llamacpp/b<N>`, the official release archive for this machine);
- Homebrew and PATH.

The highest build wins unless one is pinned. Each binary's `--version` and `--help` are read once, so flags follow
that build. For example `-fa on|off|auto` from mid 2025 on, a bare `-fa` before. `llama-server` is a process of
its own, so the app stops it on exit, before an in-app restart (`os.execv` would keep it running) and when the
desktop shell goes away. A server left by a killed run is stopped at the next load (`server.pid`).

## Feature map

Status: **M** measured in `BENCHMARKS.md` · **S** smoke-tested through the UI or API on this Mac · **—** wired but
not run here.

### AGENTS §6 model families

| Family | Runtime | Notes | Status |
| :--- | :--- | :--- | :---: |
| Standard causal LMs (SmolLM2, Llama-3.2, Qwen2.5/3/3.5, Granite-4, Gemma-3, LFM2/2.5, Baguettotron …) | MLX when the repo has safetensors (any dtype, or MLX-quantized); torch · MPS otherwise | Ten verified `mlx-community` 4-bit repos head the model menu. Qwen2.5-0.5B-Instruct (HF bf16) runs on MLX at 82 tok/s. | M (Qwen3), S (Qwen2.5) |
| SSM / recurrent / hybrid (Mamba, Mamba2, RWKV-7, Falcon-H1, LFM2, Granite-4-H) | MLX (`mamba`, `mamba2`, `rwkv7`, `falcon_h1`, `lfm2`, `granitemoehybrid`); RWKV-4 → torch | KV tiers reuse these only on an exact prefix (recurrent state cannot be trimmed); the engine snapshots the state at the end of the prompt. | — |
| VLMs (SmolVLM, Qwen2-VL, Moondream2, Florence-2) | native MLX where implemented; torch · MPS/CPU fallback | Full processors/towers route through mlx-vlm; custom architectures retain torch. Tiny LLaVA image + follow-up + streamed layers verified; named pretrained families remain individual capability checks. | — |
| Speech (Whisper, seq2seq) | torch · MPS / CPU | Bistro's audio path. | — |
| Remote-code and synthesized models (Circuit-Sparsity, Axiom, Aurora, PoetLM, OpenPeerLLM, Zarya) | torch: the §5 ladder, then MPS | PoetLM-29M (synthesized `UniversalCausalLM`): 69.9 tok/s on MPS bf16, loaded once. | S |
| GGUF | torch (Bistro's GGUF path) | MLX is skipped whenever a GGUF file is named. | — |

### AGENTS §9 inference controls

| Control | MLX path | Torch path |
| :--- | :--- | :--- |
| `max_new_tokens`, `min_new_tokens` | ✓ (`min_tokens_processor` masks EOS) | ✓ |
| `temperature`, `top_p`, `top_k`, `min_p` | ✓ `make_sampler`; greedy when sampling is off or T ≤ 0.011 | ✓ |
| `typical_p` | ✓ `typical_processor` (Meister et al.) | ✓ |
| `repetition_penalty` | ✓ `make_logits_processors` (context 1024) | ✓ |
| `no_repeat_ngram_size` | ✓ `no_repeat_ngram_processor` | ✓ |
| `num_beams`, `length_penalty` | torch only (named in the status line when ignored) | ✓ |
| `penalty_alpha` (contrastive) | torch only | ✓ |
| `dola_layers` | torch only | ✓ |
| `guidance_scale`, `negative_prompt` | ✓ `cfg_processor`: a second forward on its own cache per token | ✓ |
| `prompt_lookup` | ✓ `spec_generate` with lookup drafts: lossless accept-or-resample, cache trimmed on rejection; with streamed blocks, resident-layer drafts fill in (Memory) | ✓ |
| `rope_mode`, `rope_factor` | ✓ `rope_scaling` passed as `model_config` (linear, dynamic, yarn, llama3, longrope) | ✓ |
| `cache_impl` | auto / dynamic = MLX `KVCache`; static / offloaded torch only. MLX adds KV bits, rotating KV and KV tiers. | ✓ |
| `reasoning_mode` | ✓ Bistro's `build_prompt` (`enable_thinking`) | ✓ |
| Seed, stop strings, chat templates, history truncation | ✓ same rules as Bistro | ✓ |
| Speculative decoding | **Automatic by default** (`engine/spec_auto.py`): checkpoint MTP, a matched drafter, Dory loop-0, then prompt lookup; verdicts cached per machine/runtime/revision. Explicit drafts still use `speculative_generate_step` (lossless). | **Automatic by default**: MTP, a matched drafter, then n-gram lookup before self-speculation (on the D9 SmolLM2-360M MPS test, self ran at 0.37× and lookup at 2.51× of plain decode); Bistro's `bistro/speculative.py` still serves pinned UAG drafts, self-speculation and DFlash block drafters. |
| On-load torch quantization | Not on MLX: picking a torch scheme routes the load to `torch · CPU`. `dynamic_int4` is added on Arm (2× bf16 on Qwen2.5-1.5B); `dynamic_int8` works once `qnnpack` is set | ✓ (`dynamic_int4` only where KleidiAI exists: not on the Space's x86) |
| Pre-quantize panel (quanto, dynamic int8) | MLX formats instead: on-load `mlx q2`–`q8`, `mxfp4`, `mxfp8`, `nvfp4`, mlx-lm's per-layer `mixed_2_6` / `mixed_3_4` / `mixed_3_6` / `mixed_4_6`, or **Convert to MLX** to a saved folder | ✓ |
| PEFT mixer (multi-LoRA, ties/dare/svd) | torch only; MLX loads one MLX adapter (the ATELIER hot-swap) | ✓ |
| `torch.compile` accel | torch only | ✓ (CPU inductor) |

### AGENTS §10 training modes

The ATELIER is the training core (`bistro_local/train/`, see **Training core** below): 18 methods on MLX
(mlx-lm-lora) or torch (Bistro's trainer plus `METHOD_HOOKS`), on this machine or on a remote one.

| Method | MLX | torch | Verified (SmolLM2-135M, few steps) |
| :--- | :---: | :---: | :--- |
| SFT, DFT, CPT | SFT, CPT | ✓ | MLX on the M3; torch on MPS, CPU, RunPod CUDA, Colab CPU |
| DPO, ORPO | ✓ | ✓ | MLX and torch MPS |
| CPO / SimPO | — (mlx-lm-lora 5.10.2: `unordered_map::at`) | ✓ | torch MPS |
| KTO, RLOO, Reward, PRM | — | ✓ | torch MPS (KTO forces batch ≥ 2) |
| GRPO (DAPO, Dr. GRPO, GSPO …) | ✓ | ✓ | MLX and torch MPS |
| KLPO; PPO, Online DPO, XPO, RLHF-REINFORCE (judged) | ✓ | — | registry only |
| Decision, Vision SFT | — | ✓ | Space code paths |

### Interpretability tabs

All run on Bistro's torch engine (CPU), unchanged. A torch load from these tabs releases the MLX model first.

| Tab / tool | Status |
| :--- | :---: |
| SAE · COANALYSIS (Hub SAEs, evaluation, dashboards, SAE training, SAR) | S |
| QwenScope compare and steer (inside SAE) | — |
| MANIFOLDS (fit, behaviour, discover, layer scan) | S |
| NLA · SHOW & TELL (verbalize, reconstruct, scan, edit-steer) | S |
| Activation Oracle (NLA tab foot) | — |
| STEER panel (BISTRO tab foot): CAA on Qwen2.5-0.5B, chat routed to torch while attached, back to MLX after detach | S |

## Memory

The global monitor separates **Bistro's process charges**, **whole-Mac conditions** and **files on disk**. Every
reading has an in-place definition accessible by pointer or keyboard, with longer explanations inside the same
dialog. It identifies the Python interface and descendants, the validated `BISTRO_PARENT_PID` native shell, and
WebKit helpers whose optional macOS responsibility query identifies that exact shell. Helpers belonging to other
apps are excluded. Cached identities include process creation time to guard against PID reuse. Missing counters
or unavailable helper attribution produce an explicit subtotal, never a fabricated zero or a supposed full-app
total. Resident memory (RSS), MLX allocations and GPU-driver memory overlap process charges and are not added to
them. Per-process I/O counters are distinguished from download progress and file tracing. Swap movement is a
whole-Mac page-counter rate, not per-app blame. Folder limits reserve no space; occupancy counts allocated bytes,
and the historical “fast folder” is described as a configurable rebuildable work cache, without a speed claim.
Sampling keeps the existing two-second cadence and background filesystem/probe scans; dashboard updates preserve
open explanations, focused definitions and process-row identity.

The machine this was built on has 16 GB of unified memory, and other apps usually hold 11–12 GB of it plus 5 GB of
swap. Defaults therefore favour a small footprint over the last few percent of speed.

Training children use `headroom.TrainingGovernor` in addition to these inference policies: a host reserve (2 GiB on
the tested 16 GiB Mac), an MLX memory ceiling within the remaining room and recommended GPU set, a 128 MiB buffer pool,
zero requested wiring, and an MPS allocator fraction below its recommended working set. Each batch boundary clears
reclaimable accelerator cache. The longest-batch preflight, committed checkpoint recovery, and measured per-step
memory events are described under Training core. They run in killable children, outside the idle interface host.

- **Bounded reads at load.** mlx-lm loads lazily. `_materialize` then reads the weights one block at a time (the
  draft model's too); streamed blocks are parked first, and casts and on-load quantization stay lazy until each
  block is read. A first forward pass, cast or quantization over a
  whole lazy model keeps one GPU command buffer waiting on all the disk reads. From the 39 MB/s external drive, a
  1 GB model tripped the macOS GPU watchdog (`kIOGPUCommandBufferCallbackErrorTimeout`) twice, once on a q8
  conversion and once on a plain bf16 warm-up. oMLX does the same chunking (`materialize_lazy_state`, issue #3179).
  An earlier **Lazy Weights** switch was removed: it changed neither speed nor MLX peak (BENCHMARKS, memory table),
  and its lazy mode was the one that tripped the watchdog.
- **Wired memory** off by default. `mlx_lm.stream_generate` wires `max_recommended_working_set_size` (12.7 GB here)
  for every generation. The local edition drives `generate_step` itself and wires only on request: `model` wires
  the weight bytes, `recommended` wires the recommended size.
- **Buffer pool** (`mx.set_cache_limit`) 512 MB by default. oMLX pins it at RAM size, which holds freed buffers until
  an explicit clear; on a shared 16 GB machine that memory is better returned. Streamed blocks use their own ring
  buffers, so the pool does not grow with streaming.
- **Memory ceiling** (`mx.set_memory_limit`), off by default.
- **Headroom** (`headroom.py`, Splash's rule). *available* = free + file-backed + purgeable pages + what compressing
  app pages would free (at most half; nothing at *critical*); *spare* counts half of that credit. Caches (hot KV
  tier, MLX pool) are kept only while spare holds a reserve of 7 % of RAM (2–7 GiB) plus 1 GiB; once short, they wait
  for 2 GiB. The floor, min(RAM / 10, 2 GiB) of available memory, is never given up. MANAGER shows the figures.
- **Watchdog** (every 5 s): idle unload after N minutes. Below the floor or at *critical* it drops the hot KV tier
  and unloads a model idle for over a minute. When spare memory is short it drops the hot KV tier and empties the
  pool; the hot tier also stops taking entries (they go to disk only). A *warn* alone only empties the pool, because
  this Mac sits at *warn* much of the time; after 10 idle minutes at *warn* it unloads a model that cannot be
  rebalanced. In `fit` mode a shortage first streams blocks or drops expert slots (Rebalancing, below).
- **Oversize loads** (MANAGER → compute → Oversize Loads: `fit` by default, or `as set`). Nothing is refused.
  Before reading weights, each runtime sizes the load (weights, a 4K-token KV runway, prefill activations) against
  `headroom.room()`: available memory less the floor, within what is left of the GPU budget (the recommended working
  set less max(2 %, 1 GiB); 10.8 GB here). In `fit` mode a load that needs more is fitted:
  - **MLX dense**: as many blocks stay resident as fit; the others are streamed (below).
  - **MLX MoE** (mlx-lm `SwitchGLU` / `SwitchMLP` layers): attention, routers and shared experts stay resident;
    routed experts go through the expert cache (below), with as many slots per layer as fit.
  - **torch**: the load switches to Bistro's `disk offload (layer stream)` (accelerate device map, CPU + disk).
  - **llama.cpp**: `--fit on` without `-ngl`, so llama.cpp places layers and MoE experts itself; its margin
    (`--fit-target`) is the GPU working set less the room, so the GPU part stays inside the headroom and the rest
    is read from the mmapped file. Builds without `--fit` get `-ngl 999` as before.
  The status line says what was fitted (⚙) and the log has a `[MEMORY] fit:` line. `as set` loads what the settings
  say and only notes (⚠) that macOS will compress or swap other apps. Resident Blocks ≥ 0 or Expert Slots > 0 force a
  plan in either mode.
- **Layer streaming** (`offload.Streamer`). Streamed blocks keep empty placeholders. Each call binds a ring buffer,
  starts reading the next streamed block(s) into a free buffer (Read-ahead, default 1), runs the block, evaluates its
  output and cache, and parks it again. Reads are `os.preadv` from 8 threads straight into the MLX buffers' memory
  (unified memory, Metal shared storage: no copy), 19–21 GB/s from the file cache on this M3 (16–17 with 4 threads).
  They go through the macOS file cache on purpose: recently streamed blocks stay as reclaimable file pages, a free
  second tier that macOS drops under pressure. Weights come straight from the checkpoint shards when keys, shapes,
  dtypes and the first block's values match; otherwise each block is evaluated once (cast or on-load quantization
  included) and written as a copy to the stream tier (the root when the fast folder's budget is short).
- **Which blocks stay resident.** With every block streamed, one probe pass measures each block's influence
  (ShortGPT: 1 − mean cos(input, output)); the first and last blocks and then the most influential stay resident.
  Low-influence blocks are the ones a model tolerates losing most, so the resident set alone drafts usable tokens.
- **Drafting while offloaded** (Offload Drafts: auto). A pass over streamed weights costs about the same for one
  token as for eight, so with streamed blocks the chat drafts from prompt lookup, else from the resident blocks alone
  (streamed blocks pass their input through; the resident caches are trimmed back afterwards), up to 8 tokens with
  an adaptive length and a stop below p = 0.3, and `spec_generate` verifies them in one full pass (accept-or-resample:
  the output distribution equals plain decoding). MoE expert caches draft from prompt lookup only. Greedy text can
  still differ from plain decoding at an exact tie, because positions verified in one pass round differently from
  positions decoded one by one; the same drafts replayed on the resident model give the same tokens (BENCHMARKS).
- **Expert cache** (`offload.Experts`, exact). Each routed-expert layer keeps slot tables (`[slots, …]` copies of its
  stacked weights, scales and biases) and a lookup from expert id to slot. A call evaluates its router indices once,
  loads missing experts into the lowest-priority slots (LCP: frequency × 0.25^(age / 128), mlx-moe), and runs the
  switch layer on slot indices. At decode sizes, the next layers' routers (as many as Read-ahead) applied to this
  layer's input predict their experts, which are read while the GPU works (Speculating Experts, training-free). A
  chunk that needs more experts than there are slots (prefill) runs in groups of `slots` experts. Every cached call,
  whole or grouped, takes the kernels the resident call would (`offload.same_kernel`, `exact_call`, `whole_call`).
  MLX computes each (token, expert) pair alone unless the call is sorted, which mlx-lm does from 64 pairs. A sorted
  call over plain weights then batches at once, while a sorted call over quantized weights batches only from 4 pairs
  per expert row of the bank (MLX 0.32, measured 2026-11-23). Within either kernel a pair's output does not depend
  on the call's other pairs or on the bank's size. A cache bank has `slots` rows, not the model's expert count, so
  it crosses the batching start elsewhere: each call is padded with copies of its first pair or split, per
  projection, to land on the resident call's side. Unmatched, OLMoE's prefill logits moved by up to 1.2 and greedy
  output left the resident model's at token 90 (16 slots, 2026-11-22). `tests/kernels/test_expert_kernels.py`
  checks the rule on the installed MLX, so an upgrade that moves it fails there. The pooled bank's calls use the same
  helpers. Outputs match the resident model's: same greedy tokens; OLMoE's and Ling's grouped prefill logits
  bit-identical; the synthetic check after a slot resize within 8.3e-7. Experts are
  read straight from the checkpoint shards, stacked (`switch_mlp.*`) or one tensor per expert (`experts.{e}.*`,
  which mlx-lm stacks on load; Mixtral's `w1` / `w2` / `w3` included), when shapes, dtypes and values (checked on the
  first MoE layer) match; otherwise each layer is copied once to the stream tier (the root when the fast folder's
  budget is short).
- **Expert-cache router-sync default and receipt** (`expert_pool.sync_opt_enabled`, `async_overlap_enabled`,
  `expert_cache_choice_receipt`). When the environment flags are unset,
  `sync_opt` (GPU-side slot lookup, speculative windowing with exact KVCache/`ArraysCache` rollback, all-fit
  1-sync/token flush, and per-projection batched I/O) turns on at load time only in `legacy` mode when every routed
  expert fits (`cap >= E` per layer); `pooled` mode and tight pools stay off, and `async_overlap` (`mx.async_eval` on
  SwitchGLU) defaults off everywhere. Explicit `BISTRO_MOE_SYNC_OPT` and `BISTRO_MOE_ASYNC_OVERLAP` values (`1`/`0`)
  override the load-time choice. `Offload.summary()` prints the active setting (`sync_opt (all-fit)`, `sync_opt`,
  `sync_opt+async`, or `sync_opt off`). Magnitude's analytic miss share `m̄(s)` (from `E` and `k` alone) ranks slot budgets correctly on OLMoE and
  Ling at 32/16/8 slots but predicts about half the measured misses (0.11–0.58 against 0.27–0.94), so slots stay
  headroom-driven (`offload.plan`) and the model is not shipped. `Offload.choice_receipt()` reports the settings
  chosen at load, unmeasured, in the shared chooser's receipt shape as the bundle's kernel choice.
- **Rebalancing** (watchdog, between generations, at most every 20 s; `fit` mode with Resident Blocks and Expert
  Slots on auto). When the room falls under 1 GiB, blocks are streamed or slots dropped until it is back; when it
  exceeds 2 GiB plus one block, blocks and slots come back. A model loaded fully resident gets a controller on its
  first shortage if its weights sit unchanged in the shards, so a shortage streams it instead of unloading it; idle
  unload under the floor is the fallback.

## KV tiers

Hot entries are live cache objects in RAM, LRU under a byte budget. Cold entries are one `save_prompt_cache`
safetensors file each (temp file + fsync + rename, indexed in `index.json`), LRU under a byte budget, and they
survive restarts. Matching follows mlx-lm's `LRUPromptCache`:

- a shorter entry that prefixes the prompt is reused whole;
- a trimmable cache is trimmed back to the common prefix;
- a recurrent or full rotating cache is reused only on an exact prefix;
- at least one prompt token is always left to feed.

Each entry carries a signature (model files, dtype, quantization, adapter, RoPE, KV format), so a file never feeds
a model it was not made by. Caches are compacted to their offset before storage: mlx-lm keeps KV buffers
preallocated in 256-token steps, and a 100-token prompt would otherwise be stored as 256 (29 MB instead of a few).

## Storage

- **Root** (downloads, conversions, adapters, exports): `$BISTRO_LOCAL_ROOT`, else the saved root, else
  `~/.bistro_local/data`. On this Mac it is `/Volumes/soonRICO/bistro_local`, capped at 10 GB real.
- **Fast folder** (KV cold tier, streamed block copies): `~/.bistro_local/fast`, capped at 1.5 GB. The venv
  (1.5 GB) is the other internal-disk cost.
- **Real bytes.** Budgets count allocated bytes (`st_blocks × 512`). On exFAT with 128 KB clusters a 1-byte file
  takes 128 KB, so Finder's sizes and the Hub cache's own sizes both undercount. Downloads are refused before they
  start when the Hub's sizes, rounded up to clusters, would break the budget.
- **AppleDouble.** On exFAT, macOS stores each file's extended attributes in a `._name` twin (128 KB each), and
  every file this process writes carries `com.apple.provenance`, which `xattr -d` cannot remove. `dot_clean -m`
  merges the twins back, and on exFAT that rewrites them, so `paths.clean_appledouble` deletes them outright, only
  inside folders the app owns. Twins crash `huggingface_hub.scan_cache_dir` (it reads `refs/._main` as a ref), and
  they break loaders that glob a folder: NLA failed with "header too large" on `._model.safetensors`. Cleaning runs:
  - after every Hub download (`paths.install_download_cleaner` wraps `snapshot_download` and `hf_hub_download`, which
    covers Bistro's own loaders);
  - after every move, conversion and adapter save;
  - before every scan;
  - every 5 minutes over the app's folders, for writers the wrapper does not see (the `datasets` library, work
    files). A sweep of the test root took 0.4 s.
- **File library** (`library.py`): kept repositories are plain files under `models/<org>/<name>/`,
  `datasets/<org>/<name>/` and `adapters/<org>/<name>/`. The metadata index is in settings, outside those folders.
  Old `hub`, `lms/hub`, `vlms/hub` and default Hub caches remain readable; new primary loads use the file library,
  and the auxiliary compatibility downloader has one Hub cache rather than a new typed `lms/hub` copy.
- **Retention**: `keep_downloads` is `after_success` (default), `always` or `never`. Primary runtime loads fetch into
  `<root>/.staging/<operation>/` with exact Hub filenames, verify Hub sizes, and promote by same-volume rename only
  after successful construction/materialization. `always` promotes after the verified transfer even if construction
  later fails. `never` retains the source only while a runtime needs its readers; reload transfers the lease, unload
  removes it. Failure removes only new staging; existing downloads remain. Explicitly imported paths stay in place.
- **Migration is explicit**: `GET /api/library` reports old copies; `POST /api/library/migrate` previews by default,
  and only `{execute:true,sources:[exact cache-repo paths]}` moves them. Every revision is preserved: main uses the
  normal folder, older revisions use a sibling `name--revision-<commit>`. Files are copied with source links resolved,
  every destination size is checked twice before removing the cache repo, and existing conflicting files are compared
  by hash. Transient copies must fit the storage budget. Short copies, incomplete downloads, orphan blobs and conflicts retain the source. No startup migration.
- **Delete**: `POST /api/library/delete {path,trash:true}` moves an exact listed app-owned item to the volume's Trash;
  false requests permanent deletion. No permanent-delete fallback if Trash fails. Shared blob links are materialized
  before trashing so the copy can be restored independently. Loaded/training sources and outputs are protected, including
  adapters and staging. Interrupted downloads and config-only legacy entries remain visible/deletable. Allocated size
  follows file links once per inode; permanent deletion reports measured disk-free change, Trash reports zero freed.
  The older `storage.py` helpers remain for compatibility; the new Files page uses this API.
- **Training boundary**: the shared resolver reads an existing file-library model/dataset in place. New downloads made
  wholly inside `train/` need its owner to wrap the input load with `library.Lease`; processed Arrow/datasets caches
  remain scratch, rather than being presented as original Hub dataset files. The P5 contract records this handoff.

## oMLX ideas (from the source map in the shared notes)

| Idea | Verdict | Reason |
| :--- | :--- | :--- |
| Hot (RAM) + cold (SSD) KV tiers with LRU byte budgets | adopted | The core of `kv_tiers.py`. |
| Temp file + fsync + rename writes | adopted | Crash-safe cold entries. |
| Compatibility signature per cache entry | adopted | Model, dtype, quantization, adapter, RoPE and KV format. |
| Walk-back for non-trimmable caches | adopted, simplified | Exact-prefix reuse plus a prompt-end snapshot, instead of per-block snapshots. |
| 256-token paged blocks with chained hashes | rejected | One user and one model: mlx-lm's whole-prompt prefix matching reuses as much, with much less code. |
| Background writer thread for SSD writes | rejected | Writes happen after the reply is complete, and MLX arrays stay on the one MLX thread. |
| Pool pinned at RAM size (`set_cache_limit(RAM)`) | rejected | It keeps freed memory away from the other apps on a busy 16 GB machine. Default 512 MB, user-settable. |
| `mx.synchronize()` before `clear_cache` | adopted | On unload. |
| Wired limit only when the user asks | adopted | oMLX sets it only when `iogpu.wired_limit_mb` is raised; here it is the **Wired Memory** switch. |
| Memory enforcer with reserves, idle TTL and LRU eviction | adopted, reduced | One model at a time: idle unload and pressure unload replace multi-model LRU. |
| Chunked materialization of lazy weights | adopted | Same failure seen here (GPU watchdog on slow reads). |
| MoE expert offload via `pread` | adopted | The expert cache (Memory), reading experts with `preadv` into slot tables. |
| `F_NOCACHE` reads | adopted for the disk probe | Streamed blocks and experts keep the file cache on purpose: it holds recent reads as reclaimable memory. |
| Custom Metal kernels, oQ quantizer, TurboQuant KV | rejected | ABI-locked to one mlx build, or calibration pipelines out of scope; MLX's built-in quantized matmuls and KV quantization are used. |
| DFlash / MTP / SpecPrefill | implementation/evidence pending | Required by the full harness objective; torch's existing drafters do not satisfy native MLX support. |
| Continuous batching scheduler | implementation/evidence pending | Required for serving; retain the full advanced single-request path alongside continuous admission. |
| OpenAI-compatible server | adopted | `bistro_local/serve.py`, with Anthropic and Ollama routes (Server and tool calls). |

## Splash ideas (incoai/splash, read 2026-11-02)

Splash is a C++/Metal engine with per-model kernels and DFlash2 drafts. It needs macOS 26.4+ and an M3 or newer, and
serves five families, all 27B or larger (documented down to 24 GB Macs). Its docs (`docs/server.md`,
`docs/internals.md`) are mostly about fitting large models into a fixed memory budget.

| Idea | Verdict | Reason |
| :--- | :--- | :--- |
| Splash as another runtime beside llama.cpp | not now | This Mac runs macOS 26.2, and no supported family fits 16 GB. Its OpenAI-style server would fit the `LocalLlamaServer` pattern if a small family arrives. |
| Headroom from page counts, not only the pressure level | adopted | `headroom.py`, constants and formula from `MemoryGovernor.cpp` / `MemoryPlan.hpp` (see Memory). |
| Host-memory preflight before a load | adopted as fitting | Sizes every load against the room and fits it (streaming, expert cache, disk offload, llama.cpp `--fit`); nothing is refused (Memory). |
| INT8 KV by default | candidate (advisor) | Splash's default, half of bf16 KV. MLX `kv_bits` and llama.cpp's KV type exist here, off by default; an advisor rule could suggest 8-bit KV when context × KV bytes is large against headroom. |
| BF16 recurrent states | candidate (KV tiers) | Halves cached states of hybrid models (LFM2, Falcon-H1) in the cold tier. |
| Streamed MoE experts (ARC slot store, router read-ahead, `F_NOCACHE` reads) | adopted, differently | Slot tables with LCP eviction and router-ahead prefetch (Memory), through the file cache rather than around it. From this Mac's USB 2.0 root (39 MB/s) a miss costs about 40 ms per MB, so it pays from internal storage. |
| Embedding-table streaming through a row cache | noted | Splash streams a 28.8 GB per-layer n-gram table that each token reads 16 rows of. Relevant once a model with such a table (Gemma 3n's per-layer embeddings) is in scope on MLX. |
| SSD-cache write budget | noted | Splash measured about 50 GB/h of cache writes under load. The cold KV tier here writes once per reply. |
| Neural Engine prefill | rejected | Private `_ANEClient` APIs (`runtime/ane/Program.mm`). |
| Per-model Metal kernels, DFlash2 drafts | rejected for MLX | As for oMLX's kernels and DFlash. |
| Idle weights release (default 10 min) | already here | Idle Unload (default never on this Mac, where reloads come from a slow drive). |

## mlx-flash ideas (szibis/mlx-flash, read 2026-11-03)

mlx-flash runs MLX models larger than memory with an expert cache, read-ahead and memory-pressure handling, plus many
research modules. Its own `honest-benchmarks.md` separates what is wired into generation (the expert cache via
`enable_expert_streaming`) from simulations (`simulate_prefetch`, `SpeculativeExecutor.evaluate_speculation`). Its
expert cache swaps experts in only between tokens: within a token, an uncached expert either gets its routing weight
zeroed (`enable_skip_fallback`) or reads slot 0's weights, so the output is not the model's. The local edition
keeps the ideas and makes them exact.

| Idea | Verdict | Reason |
| :--- | :--- | :--- |
| Expert slot tables + lookup, `gather_qmm` on slot ids (`expert_streaming.py`) | adopted, exact | Router indices are evaluated first and misses loaded before the expert matmul (one sync per MoE layer); groups when a chunk needs more experts than slots. OLMoE-1B-7B at 32 / 16 / 8 of 64 slots: tokens identical to resident (BENCHMARKS). |
| LCP eviction, frequency × 0.25^(age/128) (from mlx-moe) | adopted | `Experts._victims`. |
| Layer-depth cache bias (FATE) | not applicable | It reorders experts across layers in a shared budget; slot tables have a fixed size per layer, so within a layer it changes nothing. |
| Residual-stream expert predictor (`speculative_experts.py`, an online SGD on the first 256 dims) | adopted as the training-free variant | The next layers' own routers on this layer's input (Speculating Experts), as many layers ahead as Read-ahead (FATE's cross-layer lookahead). OLMoE: hits 38 → 45% at 16 slots and 12 → 24% at 8, with 64–83% of prefetched experts used. |
| Forward-looking eviction (MoE-SpeQ) | adopted, partly | Experts the current call or a prediction needs are never victims. |
| Speculative expert execution (MoE-SpAc) | not adopted | On one MLX queue, running predicted experts early saves nothing beyond the prefetched read. |
| Shared-expert pinning | already the case | Shared experts are separate dense modules; only routed experts go through slots. |
| Async prefetch / phase pipelining (`pipeline.py`) | adopted | Layer read-ahead into ring buffers; synthetic 12 × 26 MB blocks from the file cache: 39.1 → 51.5 → 52.9 tok/s at read-ahead 0 / 1 / 2; Qwen3-4B with 21–23 of 36 blocks streamed: read waits 9.0 → 4.2 → 0.4 s per 96-token reply (BENCHMARKS). |
| C GCD dispatch engine (`csrc/fast_cache.m`, a bundled `.dylib`) | adopted as threads | `preadv` from 8 Python threads releases the GIL; 19–21 GB/s from the file cache. Their binary was not run. |
| Page-cache control (`madvise` on mmapped experts) | not needed | No mmap here; the file cache keeps clean, reclaimable pages. |
| Memory-pressure budget that grows and shrinks (`memory_manager.py`) | adopted | Rebalancing on Splash's headroom (Memory). |
| Wired limit to the budget (`mlx_lm_patch.py`) | already here | Wired Memory switch; off by default, and the advisor turns it off when blocks stream. |
| Layer-wise mixed quantization (first/last layers high, middle low) | adopted via mlx-lm | `mixed_*` recipes on load and in Convert to MLX. |
| StreamingLLM attention sinks | already here | Rotating KV keeps the first 4 tokens. |
| Quantized KV cache | already here | KV Bits. |
| LayerSkip / Sequoia (speculation with offloading) | adopted as resident-layer drafting | Training-free: the resident blocks, picked by influence, are the draft; verification is one pass over the streamed blocks. Qwen3-4B, code edit: 28 of 45 tokens from drafts, 1.7–2.3× tok/s; free prose: 8 of 96, no gain. Influence-picked and first-n resident sets drafted equally well. |
| DFlash / DDTree, EAGLE-3 on MLX | not adopted | mlx-flash measured DFlash at 0.49–0.51× AR on MLX; Bistro already runs DFlash-family drafters on torch. |
| Mixed precision per expert (hot 4-bit, cold 2-bit), expert merging, adaptive top-k (LExI), dynamic expert pruning, H2O / ScissorHands, token merging | not adopted | Each changes the model's output (requantizing 4-bit to 2-bit, dropping experts or tokens). |
| EntroLLM entropy coding | not adopted | Needs re-quantization with per-tensor scales (a different model). The stored 4-bit codes of Qwen3-4B-4bit carry 3.71 of 4 bits (ideal entropy coding: 7% smaller; zlib: 1.07×), and mlx-flash's own test of general compressors on 4-bit weights found 1.0×. |
| AMX dequantization, tensor-train decomposition, vertical expert splits, MatFormer | not adopted | Undocumented hardware, offline lossy compression, or models trained for it. |
| SSD thermal throttling | not needed | Reads do not wear flash; macOS throttles the SSD itself. |
| OpenAI / Ollama servers | adopted | `bistro_local/serve.py` (Server and tool calls). |
| Rust sidecar, multi-worker proxy, Prometheus, MCP server | out of scope | One user, one model, one generation at a time. |

## Torch on the Apple GPU

**Attention** (`bistro_local/attention.py`). PyTorch 2.15's MPS `scaled_dot_product_attention` is a fused kernel:
3.3 ms vs 38 ms for eager at a 2k causal prefill, and transformers 5.22 already passes `enable_gqa` on MPS. So the
adaptive part is not a new kernel; it is choosing, per model, what is both correct and fastest, because a model can
bring its own attention (remote code, with or without a config that names an implementation):

1. `install()` registers `bistro` with transformers' `AttentionInterface`: fused SDPA, and `exact()` (query blocks,
   float32 softmax, grouped heads, softcap, sinks, attention weights) wherever SDPA cannot serve the call. A guard
   around `F.scaled_dot_product_attention` sends calls the fused kernel rejects to `exact()` too.
2. `accelerate_remote(model)` finds module-level `eager_attention_forward` functions in remote code and gives each a
   fused twin, used per input signature only after it matches the original in float32 on the real call.
3. `tune(model)` measures. Reference: eager. Candidates: `bistro`, `sdpa`, the model's current one. A two-row probe
   (row 2 left-padded by a quarter) checks the next-token KL against the reference (mean ≤ 0.08, max row ≤ 0.12;
   calibrated on Qwen2.5-0.5B: correct SDPA 0.014, padding ignored 0.45, causal mask dropped 6.1), then times a
   256-token prefill plus 8 decode steps. Fastest correct wins; within 5 %, `bistro` then `sdpa`. Cached by repo,
   commit, class, device and dtype.

The engine's static rule (`needs_eager_attention`, source matching) stays the Space's behaviour; locally, the tuner
overrides its outcome by measurement. A test model whose remote code ignores the config was loaded as `sdpa` by the
static rule and leaked the future (KL 2.6); the tuner chose eager plus the verified twin, whose attention call
takes 3.4 ms where the original takes 16.6 ms at 2k tokens.

**Unified memory and the 2× copy.** Moving a model to MPS does not copy it into separate VRAM, but the source tensors'
freed pages stay with the process: macOS keeps freed anonymous memory and Metal cannot reuse it. Moving layer by layer
does not help (peak 3.46 GB for a 0.92 GB model). What helps is never making a float32 copy: GPU loads use the
checkpoint's own 16-bit dtype (`dual._ckpt_dtype`, from config.json), which safetensors memory-maps (peak 1.27–1.36
GB vs 2.98–3.86 GB through float32).

**Training.** `bistro/trainer.py` reads `TRAIN_DEVICE` (Space default `"cpu"`); the local app sets it from MANAGER
(default `mps`). On MPS the auto precision is bfloat16. `release_process_ram()` also empties the MPS cache.

## Training core

`bistro_local/train/` is one registry and one job runner shared by the page, the CLI (`python -m bistro_local.train`)
and agents (`ops.py`). Stdlib only in the host; frameworks load in the job process.

- **Registry** (`methods.py`): methods, fields, stages and data kinds. A field names its frameworks (`fw`), conditions
  (`when`, with `{"not": […]}`) and per-framework choices; named choice lists are read from Bistro's source with
  `ast`, never by importing torch. The page draws every stage from it, so a new method or field appears without UI work.
- **RunSpec**: one JSON for a run. `spec.check()` fills defaults and resolves the framework and device; a recipe is a
  partial spec. LoRA α/r is one setting on both backends (MLX `scale` = α / r); MLX iterations count micro-batches
  (steps × accumulation) while its schedules count optimizer steps; MLX validates at iteration 1, so `val_batches` ≥ 1.
  mlx-lm-lora flags with non-None argparse defaults (`gradient_accumulation_steps`, `group_size`, `epsilon`, …)
  override the YAML, so they go on its command line. MLX runs through `train/mlx_entry.py`: installed package files
  stay unchanged; entry patches supply the optimizer factory, cache reset, remote-code permission and memory controls.
  A resumed or forked run passes `resume_adapter_file`. DPO with shared trainable bias terms is rejected by `check()`
  before launch with the reason and the choices (freeze bias terms, or choose ORPO).
- **MLX optimizers** (`train/optimizers.py`): the host reads constructor definitions from installed `mlx.optimizers`
  and optional `mlx_optimizers` sources without importing Metal. The catalog contains exactly the installed choices
  (ten in the tested environment); unavailable names such as `qhadam` are errors, never silent AdamW fallbacks.
  `optimizer_params` passes each constructor's real keyword arguments, alongside the shared learning rate and supported
  weight decay. `methods.catalog()` exposes the definitions under `mlx_optimizers`, including parameter defaults.
- **Quantized bases and model code**: training children always allow remote model/tokenizer/config code, including
  references and judges. An MLX quantization config or an already-quantized Torch model keeps its weights as loaded;
  QLoRA does not quantize it again. Saved Quanto checkpoints are trainable on MPS; inference-only packed formats are
  rejected by the local loader. On macOS, entry code supplies tensor unpacking for Quanto's CPU/MPS extensions, so
  training needs neither Ninja nor a compiler at first or subsequent launch. Cache reset reconstructs each cache in
  place from its constructor settings (window, quantization, padding and recurrent state), including nested caches.
- **Data intake** (`data.py`): Hub datasets through the dataset viewer API (splits, first rows, size; no download),
  local files with the stdlib. `detect()` names the kind (chat, preference, unpaired, prompt-completion, stepwise,
  decision, classification, text …), `REACH` says which kinds each method can be reshaped from, `from_text()` turns
  pasted text of any common shape into rows.
- **Jobs** (`jobs.py`): a folder per run (`spec.json`, `events.jsonl`, `status.json`, `stdout.log`). One local run at
  a time; remote runs go beside it. `kind` in the spec picks the process (`train` → `bistro_local.train`, `eval` →
  `bistro_local.evals`), so evaluations queue behind training. The watcher publishes the `jobs` state topic when it
  changes. `free_name()` keeps a new run out of any earlier run's folder. The runner keeps stdout pure NDJSON (fd 1 →
  stderr, events on a duplicate), since HF Trainer prints dicts to stdout. The idle host handles STOP directly:
  SIGTERM to the run's dedicated process group, then SIGKILL after 3.5 s if it has not exited. A process birth check
  guards a restored job record against PID reuse. The UI worker is never needed to stop a job. Local runners take
  `/tmp/bistro-gpu.lock`, refresh its lease while running and remove only their own lease; test suites use the same lock.
  The host publishes `training` and `runtime` when the run's model, backend, phase or state changes; the child also
  writes its runtime state atomically, clearing only its own record on completion.
- **Preflight and recovery** (`train/memory.py`, `headroom.TrainingGovernor`): one optimizer update on the longest
  processed batch measures the peak before training. Trainable weights, optimizer state and random state are restored
  afterwards; the probe does not count as a training step. MLX uses a bounded memory/cache budget, no full-working-set
  wiring, and clears its pool between batches. MPS uses a per-process allocator limit and cache clearing. At the OS
  reserve, a committed checkpoint is saved, batch size is halved and accumulation doubled; the remaining optimizer
  updates still end at Max steps. Recovery stops with a checkpoint if batch one cannot fit. MLX keeps a small snapshot
  of committed adapter/optimizer state so an allocation failure cannot save a half-applied update; Torch can roll back
  to its latest committed checkpoint. Entry code installs MLX gradient-checkpoint wrappers once per block class, even
  when preflight and recovery re-enter the trainer. Recovery restarts the MLX data iterator.
- **Run measurements**: `preflight` has `basis: measured`, `longest_tokens`, `memory` and `loader`; each MLX logged
  `metric` and Torch `memory` event has counters for active/peak/cache bytes, process RSS, whole-machine swap delta,
  wired bytes, reserve and available bytes, with loader row/batch counts, batch size and accumulation. Allocator counts
  overlap RSS. MPS has no exact allocator-peak API: its `peak_bytes` is an observed lower bound sampled every 5 ms,
  explicitly labelled by `peak_basis`; MLX supplies its allocator's peak. These are measured counters, not budget estimates.
- **Checkpoints** are events of the run and a point a new run can continue from: see Checkpoints and timelines.
- **Torch methods** go through `bistro.trainer.METHOD_HOOKS` (empty on the Space): a hook supplies the dataset, model
  class and trainer; the shared trainer keeps loading, LoRA, callbacks and saving.
- **Arena** (`/api/train/arena`, Optimization stage) and **Predict** (decision runs hand their adapter to BISTRO →
  Guided → Scored Decisions) replace the old ATELIER's ARENA and PREDICT sections.

## Remote machines

The Menu's **Setup → Backend** and ATELIER's **Runs on** open dedicated Colab and RunPod pickers. Choose an offer,
preview the reservation, start it, then select the ready machine for the requested workload. The picker also
releases the exact session. It collects missing Colab unit and price settings before previewing a paid reservation.
A remote session overrides the previous backend or training target until release, when the picker restores that
choice and names it. **MANAGER → Compute** holds the shared caps, default Colab idle limit and ledger. MANAGER's
**Hardware** holds local runtime controls and **Cache** holds the prompt-reuse and sliding-window switches.
`lean/server.py` registers the page routes at startup. `compute_remote.py` owns leases, meter readings and release.
Its detached Colab watchdog applies the time and idle limits after the app closes or its settings folder is lost.

**Sign in with Google** reuses the installed Colab CLI's Keychain credentials or existing Google ADC. For first consent, the CLI's
OAuth flow opens in the system browser and the picker accepts the one-time code Google displays. The CLI owns
exchange and credential storage. Bistro keeps the sign-in URL and tokens off the page and out of its logs.
The account view uses Google's `v1/user-info` with a fallback to the raw consumer CCU response when the CLI's
OAuth project cannot use that API. Both are filtered to account status, rate, quota and eligible hardware.
Existing assignments are refreshed on open and exact releases are checked against the assignment list. The
allocation request hash, deadlines and credential source go in a private watchdog record outside the settings
folder before the request. Bistro waits for the watchdog to acknowledge that record before allocating. The
provider endpoint is recorded there before the CLI saves its runtime receipt. If that first receipt is still
pending, release looks up the exact allocation request hash. Allocate and release share a lock in the watchdog
directory that the operating system releases when a helper exits. If the app ledger becomes unreadable, the
watchdog uses its last recorded activity and deadlines and confirms release without recreating the settings folder.
Free runtimes and TPUs open in Colab's notebook. Paid CPU and GPU runtimes prepare Bistro's inference and
training workers on demand, using the packages already on the image where possible.

New Colab sessions default to 13 idle minutes. The picker accepts a whole-minute override between 1 and 90.
Release comes at the idle limit or the hard session deadline, whichever comes first. A starting allocation
also expires at the idle limit if it never becomes ready. Active inference and
training operations hold an activity lease. For notebook sessions the watchdog uses the kernel's reported busy
state. Reading resource counters or querying accounts, spend and status does not extend the idle limit.

The masthead subscribes to `remote_machine` on `/api/state`. The host samples resource counters separately from the
budget loop. The Colab profile reads `/api/colab/resources`, using the Jupyter client's bearer and proxy headers,
and the CLI library reads the account's consumption endpoint. A transient empty GPU sample keeps the previous
GPU identity and memory reading. GPU utilization is the provider's fraction of active time in the sample. The
startup fallback reads Linux and GPU counters through a reusable kernel connection. RunPod samples its machine over SSH.
The masthead fits the readout into the unoccupied space around the wordmark and right-hand controls without
changing their layout. It uses the local telemetry font size. At widths where only a compact status fits, the
same button opens the full readings and controls for that session. The disk reading is for the runtime's root
filesystem. The ledger starts with the account debit
and integrates the sampled rate between readings. When the provider debit arrives late, it retains the preceding
estimate so the readout can advance without resetting. Dollars use the same estimated units and the saved unit
price. [Colab resource handler](../colabtools-main/google/colab/_serverextension/_handlers.py) ·
[Resource counters](../colabtools-main/google/colab/_serverextension/_resource_monitor.py).

### Colab transport measurements, 2026-11-22

CLI 0.7.5 opens a Jupyter WebSocket for each `exec` and runs a working-directory cell before the requested
cell. Bistro keeps the installed CLI's Jupyter client connected using `colab_transport.py`. The helper uses the
CLI's authenticated session store and refreshes the connection on token renewal. Dropping it closes the client
channels and leaves the kernel running. Bistro disables CLI 0.7.5's debug logging and avoids storing the application
cells in CLI or Jupyter execution history. Allocation uses Google's CLI client. Training artifacts stream from
the runtime, with a bounded Contents download fallback. Bistro verifies their size and hash before extraction
and registration. Release uses the
same CLI client to shut down the kernel and unassign the exact endpoint, then verifies it is gone.
The initial CLI comparison used 0.7.5. The final L4 cold and warm load check used the approved CLI 0.8.0.
[CLI runtime](../google-colab-cli-main/src/colab_cli/runtime.py) ·
[CLI execution](../google-colab-cli-main/src/colab_cli/commands/execution.py) ·
[Google's VS Code connector](https://github.com/googlecolab/colab-vscode).

Each route sent a short request five times after attach, then delivered eight records flushed 180 ms apart.
CLI and Jupyter execution shared an L4. The SSH and Comm probes used separate L4 assignments, so absolute
latencies across those assignments include network and host variation. All timings are from the Mac.

| Route | First execution or setup | Warm median | First of eight records | Recovery |
|---|---:|---:|---:|---|
| Fresh `colab exec` | 733 ms | 731 ms | 621 ms | 734 ms for the next fresh process |
| Persistent Jupyter execution and IOPub | 487 ms | 76 ms | 75 ms | 4.53 s for the next ping after killing the helper |
| OpenSSH over Colab WebSocket and loopback HTTP | 195 ms to start the server, then 2.39 s to first HTTP reply | 182 ms | 184 ms | 2.86 s to open a new tunnel and get the first reply |
| Jupyter Comm target and custom reply | 8.65 s to attach and register the target, then 182 ms for the first ping | 188 ms | 189 ms | 1.72 s to the first new ping; the old reply stream had no replay for the new socket |

All four delivered the timed records incrementally. The persistent Jupyter execution route had the fastest warm
requests and first record in these samples. The SSH route works with a supported key and an enabled tunnel.
The direct control-plane variant shares the same Jupyter data path. On CLI 0.8.0 the billing endpoint took a
126 ms warm median over the reused HTTP client, versus 718 ms for fresh `colab usage` processes (five each).
Allocation and teardown keep the CLI's broker operations, including its session-store bookkeeping.
Google's CLI documents that some assignments return HTTP 404 and that SSH concurrency may be limited. Those
provider conditions and hour-long token expiry were reviewed in source; the billed comparisons stayed within
ten-minute limits. A cross-host gateway would still proxy the same kernel protocol. The Colab notebook port APIs
and colab-mcp depend on a browser frontend. The local-runtime mode connects Colab's frontend to hardware you
already control. [SSH access](../colab_docs/06_ssh_access.md) ·
[Jupyter Comm protocol](https://jupyter-client.readthedocs.io/en/stable/messaging.html#custom-messages) ·
[Colab's notebook port APIs](../colabtools-main/google/colab/output/_util.py) ·
[colab-mcp](https://github.com/googlecolab/colab-mcp) ·
[Colab local runtimes](https://research.google.com/colaboratory/local-runtimes.html).

Inference keeps a detached worker with a request ID, cancellation marker and append-only event file per request.
Jupyter executes bounded reads that flush new chunks over IOPub. On a drop the next read starts at the last
delivered byte and the model continues on the VM. A one-second read window leaves regular opportunities for
cancellation. On SmolLM2-135M-Instruct with the K8/V4 cache, a fresh L4 was ready 5.4 s after Start and load took
57.75 s, including model retrieval and initialization. The earlier broad-install baseline took 181 s, with
provider and cache conditions from a separate run. The live image had Transformers 5.22.1 and required zero wheel
installs for this load. The test disconnected after its first text chunk at 753 ms and received the remaining
chunks at 2.754 s. Their concatenation matched the final response (22 tokens, 15.8 tok/s on the VM). The resource
endpoint returned GPU memory, RAM and disk while a separate kernel cell was still running. Colab reported zero
active assignments after each run. In a separate uninterrupted run, the fresh load took 44.51 s and a 2,048-token
context reload on the same worker took 1.56 s. The latter reused the installed image and the warm checkpoint.
The uninterrupted run delivered 17 chunks from 0.739 to 2.035 s and ended at 22 tokens (15.6 tok/s on the VM).

`remote_env.py` derives dependency requirements from the load settings/checkpoint or the training spec and
installs required wheels only when absent or below the feature's floor. Constraints retain the image's torch,
torchvision, torchaudio and NumPy. The tested image used torch 2.14.1+cu130 and carried an incompatible torchao
0.10 add-on, which setup removed before import. The worker's unpacked code, installed libraries and model cache
survive subsequent loads on its session. `train/remote.py` bundles the same trainer with its job and returns the
adapter before the local job emits `done`. RunPod uses its existing Secure Cloud template and SSH path. Its last
live training receipt was an RTX A5000 run on 2026-11-08 (81 s, about $0.006). The Colab CPU baseline ran ten steps.
Before a paid test, unpack the bundle and run it from its own code using a clean environment.

## Terminal and operator API

- **Terminal** (`web/js/term.js`, `lean/term.py`; ⌃` or ⌁ beside the tabs): Runs (a job's events), Process (its raw
  `stdout.log`), Agents (privileges and the run log), Shell (zsh `-f +Z` in a pty, venv first on PATH; the page edits
  the line). The page masks its input while the pty has echo off, so passwords stay hidden; output lives only in a
  512 KB ring in memory. `lean/signin.py` stores a RunPod key with echo off.
- **Page-only routes** (`/api/term/*`, `/api/ops/config`) need the HttpOnly `bistro_page` cookie set on `/`.
- **Operator API** (`ops.py`): agents send Python that runs in Monty; the `bistro` external module is the only way out.
  Levels off · observe · operate · spend · admin are the person's (Terminal → Agents); each function checks the
  level live. Clients: MCP (`python -m bistro_local.ops mcp`), CLI (`ops run`), `POST /api/ops/run` with the bearer
  token. Paths cross as mount paths (`/datasets`, `/artifacts`, `/jobs`, `/work…`), kept inside their mount; a value
  the person chose on the page passes unchanged. A custom reward file is Python the trainer runs on the host, so it
  needs admin. The page mirrors its settings to `/api/train/draft`; an agent's `set_draft` bumps the version and the
  page applies it.
- Timelines, evaluation and packs reach agents as `checkpoints`, `fork` (operate; a remote target follows `train`'s
  spend and cap rules), `eval_tasks`, `evaluate` (operate), `eval_results`, `scan_verse` and `packs` (status only).
  Installing or removing a pack stays page-only. `evaluate` maps `model` and `adapter` through `_host_path`.
- Limits: training loads models with their own code (`trust_remote_code`), so an agent that may start runs may pick
  such a model. An agent with its own shell on this Mac is outside the levels.

## Checkpoints and timelines

A checkpoint is a point a later run can continue from, so a training run is a timeline that can branch. Used by the
ATELIER charts, `POST /api/train/fork` and agents (`checkpoints`, `fork`).

- **Event**: `checkpoint` with `step`, `path`, `optimizer` (state saved beside the weights), and for MLX `iteration`
  and `final`. Torch emits it from the trainer's save callback once `checkpoint-N` exists; with `keep_optimizer` the
  last step and a stop force a save. Local Torch runs also save a recovery baseline before their first update.
  MLX emits checkpoints from the actual save hook, with the final point at `adapters.safetensors`.
  Upstream log text that names a suppressed duplicate is not displayed. `jobs.checkpoints()` folds the
  events by step (the last wins) and tests that the path exists (`here`). A remote run's checkpoints stay on the
  machine, which is deleted: only its finished adapter comes home.
- **Optimizer state**: torch keeps `optimizer.pt` in the checkpoint folder. mlx-lm-lora saves weights only, so
  `mlx_entry` patches `mx.save_safetensors` to write `…optimizer.safetensors` beside every `…adapters.safetensors`
  (`$BISTRO_MLX_SAVE_OPT`) and `Optimizer.__init__` to start from `$BISTRO_MLX_OPT_STATE`. States are keyed `o{i}.` by
  construction order, and `MultiOptimizer` is skipped. Without the file the fork is weights only, and the optimizer
  and its schedule restart (`fork_exact` records which).
- **One copy per point**: local Torch runs keep the final adapter and optimizer in `checkpoint-N/`, use that directory
  as the final artifact, and do not make another root copy or an automatic export ZIP. Internal frozen `ref` adapters
  are excluded from exports. Intermediate MLX points are `NNNNNNN_adapters.safetensors` and their optimizer companion;
  the final point has only `adapters.safetensors` and `optimizer.safetensors`, without a second numbered copy at the
  same step. The writer suppresses repeated saves of unchanged state. An explicit local `output_dir` is respected on
  both backends; otherwise both use the adapters library. Training itself never writes under `lms`.
- **Fork arithmetic** (`spec.mlx_config`): `fork_step` is the step the checkpoint is at; Max steps is the step the
  timeline ends on, so MLX runs only `iters - fork_step × accum` (at least one optimizer step). With a restored
  optimizer the schedule is stretched by `fork_step`, since the state keeps its step count. Metric and checkpoint steps
  are offset by `fork_step`, so a timeline's chart continues where its parent stopped. `check()` refuses Max steps at
  or below the fork step, and a checkpoint written by the other framework (`resume_framework`).
- **A fork never writes into its parent's folder.** `api.fork` names it `parent-f<step>` through `free_name()` (then
  `-2`, `-3`), which also looks in the adapters folder; `jobs.start` repeats the check. Only registry fields carry over
  from the parent, along with `optimizer_params`. A local parent's target is reset to its own `framework:device` after the overrides are applied: a
  checkpoint continues on the trainer that wrote it, so a `target` override is ignored there.
- **MLX data order restarts on resume**: mlx-lm-lora's loaders cannot skip, so a fork sees the first rows again.
- Page: marks on the charts (filled with an optimizer), a popover with Resume from here / Resume with changes /
  Evaluate…, the run list nests forks under their parent, and ancestors and children are read through
  `/api/train/job` (ancestors up to 8 deep).
- Verify: a few steps with `save_every` and `keep_optimizer` on each backend, fork from a mid checkpoint with and
  without optimizer state, then check that the parent's files are unchanged, a second fork gets `-2`, steps continue
  from the fork step, and the log shows "Optimizer state restored" (MLX).

## State topics

`lean/state.py` replaces per-view polling: the host publishes named topics, the page subscribes to the ones it
shows through one long poll (`/api/state`, `topics`, `since`, `wait`).

- One global version counter; each topic remembers the version it last changed at; `read` returns only topics newer
  than `since`, waiting up to 25 s (the page asks for 20). A `since` beyond the current version means the host
  restarted, so everything counts as new. Nothing is persisted. Long polls run in their own thread pool
  (`LONG_POOL`), so parked readers cannot starve ordinary routes.
- Topics also include `load` (operation stages), `runtime` (actual loaded/training subject) and `workspace`
  (selection and cached registration facts). `progress.py` sends changes over the execution worker's existing NDJSON
  pipe; `ui_host.Client` publishes them immediately in the host. The multimodal worker relays through the same pipe.
  There is no progress polling timer in this path; the optional operation JSON mirror is a debounced write.
- `load` includes `id`, `model`, `runtime`, `status`, `stage`, ordered observed `stages`, `completed`, nullable `total`,
  `unit`, `file`, `speed_bps`, `elapsed_s`, `destination`, `foreground`, and `error:{message,action}|null`. Unknown totals
  stay indeterminate. MLX reports actual materialized blocks, Transformers actual loaded tensors/shards, Xet reconstruction
  bytes and network rates separately (transfer and reconstruction are not added together). `runtime` carries repo, path,
  runtime, phase, status, PID and protected paths. A `jobs` change also republishes training runtime from its status/spec.
- Topics: `packs` (running operation with progress line, and the status list) and `jobs` (id, kind, state, name and
  event-file size per job, newest 40). Following a run is done from `jobs`: its size grows when it has new events,
  and the page then reads the events. No `evals` topic exists; evaluations are jobs.
- `training` is the active job's `{id,model,framework,device,phase,state,pid}`, or null. The job host also publishes the
  corresponding `runtime` subject directly, so training does not depend on an execution worker or its inference model.
- A publisher must publish on change only (`jobs._PUB` compares the last rows), or every reader wakes on every tick.
  Keep values small: the whole value is sent whenever the topic changes.
- The page compares values by JSON before it writes a signal, adds a topic to the loop on first watch (and resets
  `since`, since a new topic needs a full read), backs off on errors and pauses while the tab is hidden.
- Verify: `tests/test_state.py` (wake on publish, only changed topics, timeout). A new topic is checked by watching it
  from the page and seeing that an idle app makes no repeated requests.

## Components (packs)

A pack is an optional component with its real size: a runtime, a file format, a harness, a tool or a data file.
`packs.py` holds the catalog; MANAGER → Components draws it; `/api/packs/*` serves it.

- Answers come from `importlib.metadata` and `uv`; no pack call imports a heavy library. Size is allocated bytes
  (`st_blocks × 512`) over each distribution's RECORD, never apparent size.
- **Each change a plan makes is judged on its effect.** `plan()` runs `uv pip install --dry-run` without `--upgrade` and `judge()` lists every installed distribution that would change: direction, whether it is a core library (`CORE`), and the installed requirements the new version would break. A component from the catalog is refused only when a requirement breaks. Something a person adds by name (`plan_requirement`) is also refused when a core library would be downgraded or removed, or upgraded outside `USER_UPGRADABLE`. Example: lm-eval moves `python-dateutil` 4.0.0 → 2.9.0.post0, which nothing installed forbids, so it installs; LightEval and Inspect Evals need `pydantic` 2.14, which Gradio's `pydantic<=2.12.3` forbids until Gradio is retired.
- `install()` snapshots installed versions, runs uv, and records what appeared or changed in `packs.json` in the
  settings folder. `remove()` uninstalls only what that pack recorded and nothing else requires (reverse-dependency
  closure, other packs' records included); if nothing can go it answers "still needed by …". One operation at a
  time, in a thread; progress goes to the `packs` topic.
- Install and remove are **page-only** routes (cookie check, as for the terminal); agents get status through `packs()`.
  The `llamacpp` pack has no pip requirement: it wraps the build installer and its size is the build folders.
- Packs already in the venv are adopted at the first status call (their probe distributions recorded, not
  reinstalled).
- Verify: `python -m bistro_local.packs status|inventory|plan <id>`; a plan that would change a pin must report
  `blocked` with the pin; after a removal, `pip check` and the other packs' status are unchanged.

## Evaluation

SALON (`evals/`, `web/js/salon.js`, `lean/evalpage.py`) scores a model, an adapter or one training checkpoint on
benchmark tasks. Runs are jobs of `kind: eval` in the training job queue (one local run at a time, events, stop,
terminal view); `python -m bistro_local.evals run|check|tasks|fetch|scan|selftest`.

- **Task** = one YAML file, readable as an lm-evaluation-harness task where fields overlap; templates are Jinja2 in a
  sandbox with strict undefined variables. Our additions sit under `bistro:` (`scorer`, `scorer_args`, `limit`,
  `local_file`, `filter`, `fewshot_target`, `chat`, `params`). A `!function` value is kept as a reference and the task
  is marked `needs`; `check()` refuses such a task whether or not the pack is installed (no harness runner exists yet). Built in: `evals/tasks/`; the person's own:
  `<root>/evals/tasks/`; `fetch` pulls from the harness repository.
- **Rows** come from the dataset viewer API (no download), a seeded subsample with the same seed on every backend;
  `datasets` streaming is the fallback and samples from the first 5000 rows only. Few-shot examples come from the
  task's own splits.
- **Scorers** return a number in [0, 1]; every text scorer is also a reward (`scorers.reward`, `train/rewards.py`).
  `choice` and `pair` use log-likelihoods, which are the same on MLX and torch only up to tokenization of the
  boundary: spaces at the end of the context move onto the continuation. Standard errors come from the per-item scores.
- **Probes** reuse the forward passes a task already makes: `calibration` (ECE over 10 bins, margin) for choice tasks,
  `depth` (logit lens) on torch only; on MLX it is skipped with a log line.
- **Meter** (`meter.py`): Calliope-ts scans verse with stanza context, through the JavaScript toolbox (`js.py`, bridge `calliope.mjs`; installed from npm on first use, no Python dependency). A row is line, meter, feet, certainty and stress pattern, and names the engine that answered. The dictionary scanner in the same file answers only where no JavaScript runtime exists.
- **Adapters**: an MLX checkpoint file is copied into a work folder with its `adapter_config.json`; torch loads PEFT
  folders. `check()` refuses an adapter saved by the other framework.
- Results: `results.json` is rewritten after each task, per-item records go to `items.jsonl`. SIGTERM finishes the row
  and keeps what was scored.
- Verify: `python -m bistro_local.evals selftest` (gold model 1.0, wrong model 0.0, for every scorer and output type)
  and `scan --canon` after a scorer or meter change; run one small task on both backends with the same seed and compare
  `n` and the metric.

## Page (signals)

The page is plain ES modules with no build step. `web/vendor/signalium.js` is Signalium 4.0.2 unmodified; `js/rx.js`
is the page's layer on it (`signal`, `reactive`, `effect`, `topic`, `el`, `each`, `bind`, `dispose`).

- **Reads after the first `await` are not tracked** without Signalium's Babel transform, which this page does not
  have. Read every signal before awaiting, or feed a signal from the async code (`topic()` does, through a relay).
- Signalium flushes dirty watchers once per macrotask, so a burst of synchronous writes re-runs an effect once; do not
  rely on an effect having run right after a write.
- `core.js`: `S.val` and `S.ov` are proxies over per-id signals made on first read, so a direct assignment still
  works and a read inside an effect is tracked. Objects always count as changed. `watch(id, fn)` stays for views not yet
  moved. `fields.js` renders any registry field list under synthetic ids (ATELIER keeps 900000 and up, `fields.js` uses
  960000 and up); `name` keeps ids across rebuilds, so two panels must not share a name.
- Nodes made by `el` update in place and own their effects: a node removed without `dispose` keeps its effects running.
- Model cards (`lean/card.py`, `js/card.js`): README and config of a Hub id or a local path; a redirect to any host
  outside huggingface.co is refused so the token never leaves it; results are cached 10 minutes.
- Verify: `web/js/tests/store.test.mjs`, then use the page: change a control and see only its views update; leave it
  idle and see no timers or repeated requests.

## Server and tool calls

**Server** (`bistro_local/serve.py`, MANAGER → Server). FastAPI under uvicorn, in a thread of the app or headless
(`python -m bistro_local.serve`). Routes:
- OpenAI: `/v1/chat/completions`, `/v1/completions`, `/v1/models`;
- Open Responses (`responses_api.py`): `/v1/responses` over HTTP and WebSocket, `/v1/responses/compact`, and
  retrieve, delete, cancel and `input_items`;
- Anthropic: `/v1/messages`, `/v1/messages/count_tokens`;
- Ollama: `/api/chat`, `/api/generate`, `/api/tags`, `/api/show`, `/api/ps`, `/api/version`.

Every route turns its request into one `GenReq` and its dialect's response or stream events from one `GenOut`.
Requests run on the model in memory, one at a time (`LOCK`); a client that disconnects stops its generation. A model
name that can load is loaded on request with the tab's backend, and any other name uses the current model.
- MLX requests run through `mlx_chat._decode_job`, so KV tiers, offload and drafting apply.
- torch requests use `generate` with a streamer.
- GGUF requests are proxied to llama-server's own `/v1/chat/completions`, which parses calls from the GGUF's
  template (`--jinja`).

The API key is kept in the Keychain (`server_api_key`), accepted as Bearer or `x-api-key`, and never sent to the page;
`/health` and `/api/version` stay open.

**Open Responses** (`bistro_local/responses_api.py`, spec 2026-04-24). One async generator, `run()`, makes every event
of a response, and every transport replays it: SSE, WebSocket, gRPC, the non-streaming result (`collect`), and
background tasks. So the event order can only be changed in one place. The order is `response.created`,
`in_progress`, then for each item `output_item.added`, `content_part.added`, deltas, the `.done` events and
`output_item.done`, and last a single terminal event. Reasoning is a `reasoning` item with a `reasoning_text` part
(`response.reasoning.delta` / `.done`). Messages get `phase` (`commentary` when calls follow). Other rules:
- Storage: `Store` is an LRU of 500 responses, which keeps the input items with ids, the output, and the chat
  context, so `previous_response_id` and `item_reference` resolve. `Scope` adds a connection-local store for
  WebSocket and gRPC `Session` turns (`Session`). That makes `store: false` chains work on that connection only. A
  turn that fails evicts the response it continued, and connections end after 60 minutes, as the spec says.
- `tool_choice`: `allowed_tools` hides the other tools from the template. A named function, or `required` with one
  eligible tool, prefills the call. Calls to tools that are not allowed, and calls past `max_tool_calls` or
  `parallel_tool_calls: false`, are dropped.
- Compaction encodes the kept messages as base64 JSON (`bistro.v1.` prefix) in `encrypted_content`. Windows over
  ~1.5k tokens keep their last two messages, and the model summarizes the rest. The text is encoded, not
  encrypted: the server keeps no secret.
- A `function_call_output` must answer a call in the chain, or the request fails with 400 `invalid_call_id`.
  Image and file parts become a note in the text (this server passes text only).
- Errors on `/v1/responses*` use the spec's object (`type` `invalid_request`, `not_found`, `server_error`, …).
  With CORS on, preflights also get `Access-Control-Allow-Private-Network`, so the browser compliance page on
  openresponses.org can call a local server.

**gRPC** (`bistro_local/grpc_api.py`, `proto/openresponses.proto`): grpc.aio on its own thread and event loop
beside uvicorn, started and stopped with it (setting `grpc`, `grpc_port`). The services call the same
`responses_api` and `serve` functions as the HTTP routes, so the two transports answer alike. Integral numbers are
read back as ints from `Struct`. Health and reflection are registered and need no key. `_Auth` refuses other calls
without the key, for every handler kind. `ApiError` maps to a status code, plus the spec error JSON in the
`openresponses-error` trailer. The stubs are generated by grpcio-tools, which the app does not need at run time,
and are checked in for protobuf 7 (regenerate them after editing the .proto: see its header).

**Tool calls** (`bistro_local/tools.py`, schema and row helpers in `bistro/tool_format.py`). `detect(tok)` reads the
call format from the chat template with mlx-lm's tool parsers, which also work on Hugging Face tokenizers: JSON in
`<tool_call>`, Qwen3-Coder XML, pythonic, Mistral, GLM and others. A template without a tool format gets the Hermes
prompt (`<tools>` in the system turn, results as `<tool_response>`). Plain JSON calls, such as Llama 3.x's
`<|python_tag|>` form, are parsed too. Other behaviour:
- `render()` falls back from native tools to a merged system turn, then to the Hermes prompt, then to ChatML.
- `tool_choice` `required` or a named function prefills the call marker (and the name), closing an open `<think>`
  first.
- `Splitter` separates text, reasoning and calls while streaming, holding back a partial marker.

The BISTRO chat gets tools through hooks in `bistro/chat.py` that stay empty on the Space: `PROMPT_HOOK` for
templates, `RAW_PROMPT_HOOK` for raw-completion prompts, and `DISPLAY_FILTERS`. `tools.with_tools` wraps the
chat's `stream_response`: calls to built-ins (`calculator`, `current_time`) run and feed back for up to *Tool Rounds*
rounds, and a message `/tool <result>` answers any other call.

**Training on tool calls.** `bistro/data_pipeline.py` reads tool rows before its chat branch:
- TRL / OpenAI `messages` with `tool_calls` and `tools`;
- xLAM `query` / `tools` / `answers`;
- ShareGPT `function_call` / `observation` turns;
- Hermes text.

They are stored in one Arrow schema (arguments as JSON text) and rendered with `tools=` when the template has a tool
format, or in Hermes form when it has none. The MLX fast path writes the same rows to its jsonl (a `tools` column
for native templates).

## Shared workspace and idle interface

`app.py` is a thin entry point. `ui_host.py` builds a signed-by-source-fingerprint layout snapshot in a temporary
execution process, then reconstructs the same Gradio handlers/components without importing model frameworks.
The snapshot contains no token values or executable callback serialization. Callback IDs, input/output counts
and source fingerprints are checked at the execution boundary. Source/Gradio/layout-setting changes rebuild it.

The host owns account callbacks, view updates, selection/bookmarks, progress, telemetry, safe storage actions and
explicit-template dataset exports. Pure UI preset callbacks and quantization-composer resolution are precomputed
from the original builders. Heavy actions start an execution process lazily. Model/analysis/MCP/server state keeps
it alive; explicit unload releases it. State values and tool schemas return to the host before release, so a
conversation survives unloading and later exporting or resuming. Only descendants of the exact owned worker are
reaped. The execution worker retains the existing inference/training/interp/API implementations.

`workspace.py` owns a single selection, runtime options, per-model custom parameters and bookmark compatibility.
`library.py` owns the file inventory and leases; kept entries also appear in the shared Menu. `registration.py` reads
configs and local/remote weight headers at add/select time: format, automatic runtime, quantization including module
overrides, stored/logical bits per weight where derivable, size, context, training capability and per-part composition.
Results are cached by local file sizes/mtimes or Hub revision with a ten-minute metadata refresh window. Unknown
quantization-kernel training support is reported as unknown, and fit is explicitly a checkpoint-byte estimate.
 UI callbacks substitute it into original base-model inputs, including MLX ATELIER and interpretability
subject loaders. Auxiliary SAE/NLA checkpoints stay separate. Completed training artifacts are validated,
registered and selected; the next inference request resolves/attaches the adapter using the existing loaders.
Changing a module does not create a second independent model selection. Torch-hook analysis still needs a
Torch-loadable checkpoint; MLX-only packing is not an implementation of Torch hooks.

`inference_metadata.py` parses small source/config/README files with AST, never importing repository code for
inspection. It distinguishes public inference signatures from architecture helpers, preserves actual defaults,
records example recommendations separately and stores repository/revision/content provenance. Probabilities may
receive an explicitly identified inferred 0..1 range; unbounded integer parameters remain numbers. The advisor's
model-card rules use this evidence instead of a hardcoded model family. Auto mode routes an observed custom
generate implementation with extra parameters through Torch; it does not force all remote code to eager.

`progress.py` publishes operation state immediately to the host and state topics (with a debounced disk mirror).
Download callbacks aggregate actual byte counters; training uses actual global_step/max_steps; generation labels its
percentage as token budget. Unknown work remains indeterminate. `quantized_artifacts.py` writes standalone
safetensors checkpoints, tokenizer/config/source files and a final completion marker. MLX writes bounded shards.
`portable_int4.py` recovers local packed CPU codes/scales with bounded identity rows and validates exact kernel
repacking. `bistro.prequant.MODULE_LOADERS` is an optional extension registry, empty on the Space. The deletion
popup rechecks completion, path independence and the scoped storage plan, then unloads file readers before the
explicit deletion. Export failure retains the original and produces no successful-deletion offer.

`conversation_data.py` preserves structured roles/tools/calls/results in SFT JSONL/CSV, renders a chosen native or
family template and makes the output available in ATELIER. CPT retains rendered text. Explicit exported templates
use the text field for subsequent training so it is not silently re-templated. Native tool protocols are preferred;
generic family rendering is not a guarantee of every fine-tune's custom delimiters. Test evidence and remaining
coverage limits are in BENCHMARKS.md; tiny random models establish wiring/correctness, not model quality.

## Frame, courses and remote chat

**Frame** (`ui/chrome.py`). The masthead keeps the Space's sigil and banner, redrawn with SVG filter shadows (CSS
`text-shadow` on SVG text renders in WebKit only, doubled against the glyph stroke) and the fonts at their real
weights (Vremena and Murena have no bold, so `font-weight: 700` gave WebKit's faux bold). Sign-ins, keys and
preferences are icons (`data-pop` buttons) that open `#nx-pop-*` groups as fixed popovers; the icons are a gr.HTML
block the page script moves into the masthead slot, so the server redraws them after a sign-in. Gradio's footer is
hidden. Icon tooltips are one fixed element on `<body>` (an `::after` inside the icon row made the HTML block grow a
scrollbar on hover). The gear's view settings (text size, advisor, motion, density) are page-side and kept in
localStorage; compute, folder, library and application settings live in MANAGER. Course recording and backup policies belong to the shared Course project. The six top tabs stay on one line with horizontal scrolling at narrow widths. Utilities share MANAGER; the gear
keeps only view controls and its MANAGER link. `ui/frame.py` preserves original tab identities, styles explicit text actions, dialog focus/close behavior,
compact layout and stable telemetry DOM updates. Discovery, detailed telemetry and operation progress are global dialogs.

**Courses** (`projects.py`, `ui/course_ui.py`). One explicit project spans the working modules. The host owns
working state; existing handler wrappers emit module snapshots and artifact events over RPC. Conversations group
successive turns into one activity; training and probes remain separate activities inside that same Course. No
handler silently creates a Course. `course.json` holds recoverable module states and shared selection; `traces.jsonl`
and optional `embeddings.jsonl` accompany it. Pause, autosave, manual save and chosen folders are independent controls.
Manual preferences do not commit unsaved activities. The host mirrors gr.State before restoring or releasing a worker.
The old `courses.py` history format remains importable without modifying the source.

**Recipes** apply compatible dial updates in the lightweight host. The selected recipe previews changes and Apply
commits the displayed values, without starting an execution process or changing the selected model. Saved custom
recipes use the existing local JSON bank. Chat/tokenizer templates remain a distinct model-formatting feature.

**Private Course backup** (`course_cloud.py`). Both general and per-Course switches default off. The scheduler uses
one dataset per Course, validates private visibility and a Course identity marker, and commits the saved manifest
plus the selected JSONL/embedded/both trace representation. Checkpoints default off and require server-verified Pro
status; only declared training artifacts and known model/tokenizer assets are eligible. API credentials are excluded.
Real cached-model embeddings retain model/backend/content-hash provenance. An automatic embedded backup refreshes a
stale index in a short-lived process only while compute is idle, with no automatic weight download. Search supports
lexical retrieval immediately, optional cosine search, and selected Course passages as reference context in chat. A loaded representation gets an 8-second idle grace period so indexing followed by search does not repeatedly import the frameworks. Backup status/errors appear in the Course overview.
Network backup behavior is tested with mock Hub calls; no user data is uploaded during development validation.

**Remote chat** (`remote.py`). `DUAL.load` returns a `RemoteBundle` for `openrouter:` / `openai:` / `anthropic:` /
`ollama:` ids without unloading the local model. `stream` converts the chat history (Hermes tool text → structured
calls), streams through the SDK and turns tool calls back into Hermes text. The SDKs read `OPENAI_BASE_URL`,
`ANTHROPIC_BASE_URL` and `OLLAMA_HOST`, which is how the tests point them at the local server.

## Local files

`imports.py`, `import_hooks.py`, `ui/pickers.py`, plus registration facts from `registration.py`. Imported paths are
listed by the file-library API with their real location; external paths are read in place and cannot be deleted through
the app-owned-library delete endpoint. A path is inspected from headers and small JSON files only
(safetensors headers for parameters and dtype, GGUF `general.*` keys, `adapter_config.json`), cached by mtime.
`loadable` turns it into something every runtime already loads, so the runtimes need no path logic of their own:
- complete folders with standard weight names load as they are;
- anything else gets a prepared folder in `~/.bistro_local/imports/` (APFS, a few KB): symlinks to the weights under
  the names transformers and mlx-lm look for (`model.safetensors`, `model-0000i-of-N.safetensors` plus an index built
  from the headers, `pytorch_model.bin`), plus the config and tokenizer files copied from the source the user names
  (or that the weights' own metadata names). The root disk is exFAT, which has no symlinks, so the prepared folders
  stay on the internal disk; `.pt` state dicts are converted into `<work>/imports` on the root disk;
- an Ollama blob (a GGUF without the extension) is linked under a `.gguf` name.

`import_hooks.install` wraps Bistro's `resolve_repo_id` in every module that imported it, so the SAE, MANIFOLDS, NLA
and ATELIER loads take paths too; `DualEngine.load` keeps the unwrapped resolver for its own routing (adapters, a
GGUF picked in its own field). It also wraps `load_dataset_universal` (local files and folders) and the BISTRO
adapter mixer. An adapter chosen as the model loads its base and attaches: PEFT on torch (detached when the base is
chosen on its own), and on MLX `attach_mlx` converts PEFT factors against the live model's module names into one
mlx-lm adapter (`lora_a = Aᵀ`, `lora_b = (s·w·B)ᵀ`, scale 1, cached by source mtimes); several adapters concatenate
their ranks, which sums their deltas exactly, and zero padding covers modules or layers an adapter lacks. DoRA, embedding
LoRA and `modules_to_save` stay on torch.

The picker is the macOS open panel through JXA (`osascript -l JavaScript`, `NSOpenPanel`, files and folders in one
panel), run by the server, which is on the same Mac; it returns a path, so nothing is uploaded. Each path field gets a
hidden Gradio button that the field's 📁 clicks (the page script looks the button up at click time: Gradio may
re-render it). A file dropped on the page outside an upload area no longer navigates the window away; dropped on a
path field it opens the panel there, since a page never learns a dropped file's path.

## Sign-in and keys

`bistro_local/account.py`. Every Bistro loader and Hub call already falls back to `$HF_TOKEN` when a tab passes no
token, so one sign-in only has to set that variable in the server process. The per-tab token boxes are hidden
(`app._single_sign_in`); the OpenRouter box is hidden too, and its blank value is replaced on the server by the saved
key. OpenRouter's sign-in is its PKCE flow (`account.openrouter_start`): a one-shot listener on
`http://localhost:3000/openrouter` (settings `openrouter_oauth_port`) exchanges the code for a key at
`/api/v1/auth/keys`, and the key goes to the Keychain. Secrets go to the Keychain through `security -i` on stdin (never on a command line); other systems get
`~/.bistro_local/secrets.json` with mode 600. Precedence: an exported `$HF_TOKEN`, then the Keychain, then
`hf auth login`. OAuth tokens that expire are refreshed at start-up.

## Desktop shell

`desktop/SLMBistro.swift`, built by `desktop/build_app.sh`. The shell owns the server process: it picks a free port
(skipping 7863, the OAuth redirect), starts `python -m bistro_local.app` with `BISTRO_PARENT_PID`, shows a start-up
page with the log tail until the server answers, and stops it on quit. The server exits by itself if the shell dies
(`app._exit_with_parent`). **Restart App** in MANAGER replaces the process in place (`os.execv`, same pid), and the
shell reloads when the port answers again. The updater uses the bundled `uv` (`$BISTRO_UV`). Not sandboxed: the
server must read model folders anywhere and run Python, which the App Sandbox forbids; distribution is by Developer ID
signing and notarization instead of the App Store.

Considered and not used: pyTauri and Electron (a Rust or Node toolchain and a second runtime for what is one web view),
pywebview (needs PyObjC in the env), and freezing Python with PyInstaller (torch and mlx are hundreds of MB of native
libraries that a freezer copies again; updating a library would mean a new app build). The shell keeps libraries
updatable through external application-support layers. The signed app's resources stay immutable: launchers
suppress bytecode/current-directory injection, Gradio's hash seed exists before signing, and UI/native environments
are derived from relative venvstacks metadata. `runtime_updates.py` resolves updates in a private build-tool venv,
builds an inactive stack, checks native versions and UI/trainer imports, then writes one atomic runtime selector.
Restart, the desktop shell and bundled CLI all follow it. Rebuild/activation failures leave the previous selection
usable. Shared compute packages stay pinned unless selected for update.

## Portability

- **Apple silicon with mlx** (any memory size): everything above.
- **Intel Mac, or `BISTRO_NO_MLX=1`**: torch only (MPS when available). The MANAGER tab and Mac telemetry stay.
- **Linux / Windows**: torch only. `torch · CUDA` appears when CUDA is available. Bistro's own telemetry bar
  (cgroup / psutil) replaces the Mac one. MANAGER retains shared storage/utilities; Windows sizes are
  apparent, since it has no `st_blocks`.
- Settings live in `~/.bistro_local/settings.json` (`$BISTRO_SETTINGS_DIR` to move them). Paths come from settings or
  environment variables, never from code.

## Known limits

- **Steering on MLX.** Interventions are torch hooks. Auto mode moves a steered chat to torch; MLX-only mode
  does not apply them.
- **Other training modes on MPS.** SFT LoRA and QLoRA-INT8 were checked on MPS against the CPU (same losses, 2× the
  speed). DPO, CPT, Decision and Vision SFT run through the same device code but were not run on MPS here.
- **Interpretability tools on MPS.** SAE, MANIFOLDS and NLA hook the model wherever the chat loaded it. Under MLX
  backends they use MANAGER → compute's torch device, which defaults to the CPU until they are checked on MPS.
- **Multimodal family coverage.** Native MLX and torch media paths exist; image and decision fixtures pass. Broad
  pretrained vision/audio/video validation and training integration remain open in the harness ledger.
- **Convert to MLX** runs mlx-lm's converter, which evaluates whole shards. From a slow disk it can hit the same GPU
  watchdog; on-load quantization is the safe path there.
