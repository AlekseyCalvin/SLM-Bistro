"""Works the local edition adds to bistro.sources.SOURCES (the Space README stays unchanged)."""
from bistro.sources import AX, GH, HF

LOCAL_SOURCES: list[tuple[str, list[tuple[str, str, str]]]] = [
    ("◉ LOCAL · MEASURED KERNEL CHOICES", [
        ("Hazy Research, Retire the Abstractions", "reference implementations, numerical tolerances and a profiled timeline as the kernel oracle",
         "https://hazyresearch.stanford.edu/blog/2026-08-05-retire-the-abstractions"),
        ("Hugging Face Kernels", "versioned Hub assets, variant resolution and Transformers integration",
         "https://huggingface.co/docs/kernels/en/builder/metal"),
        ("PyTorch Helion", "the Metal backend, bounded autotuning and ahead-of-time heuristics",
         "https://helionlang.com/deployment_autotuning.html"),
        ("PyTorch torch.compile", "compiled Torch operations compared with eager on the same checkpoint",
         "https://docs.pytorch.org/docs/stable/generated/torch.compile.html"),
        ("Khattab and Zaharia, ColBERT", "late interaction via maximum document-token similarity summed across query tokens",
         AX + "2004.12832"),
        *[(repo, use, HF + "kernels/" + repo) for repo, use in (
            ("ggml-org/ggml-attn", "GGML attention"),
            ("ggml-org/ggml-gated-delta-net", "GGML recurrent delta rule"),
            ("ggml-org/ggml-quantization", "GGML block quantization"),
            ("tarekziade/gguf-mm-metal", "packed expert prefill"),
            ("kernels-community/bitsandbytes-mps", "MPS quantization"),
            ("kernels-community/activation", "shared activation implementations"),
            ("kernels-community/metal-flash-sdpa", "Metal scaled dot-product attention"),
            ("kernels-community/paged-attention", "paged KV attention"),
            ("kernels-community/mlx-rmsnorm", "RMSNorm on Apple silicon"),
            ("kernels-community/mlx-quantization-metal-kernels", "affine quantized matrix products"),
            ("kernels-community/relu", "ReLU"),
            ("marcsun13/topk", "small-row expert top-k"),
            ("tarekziade/gated-delta-net-decode-metal", "Gated DeltaNet cached token update"),
            ("tarekziade/gdn-scan-metal", "Gated DeltaNet prefill recurrence"),
            ("tarekziade/qsa-decode-metal", "selected-block and dense-tail decode attention"),
            ("tarekziade/gated-rms-norm-metal", "gated RMSNorm"),
            ("tarekziade/hyper-connection-metal", "hyper-connection stream mixing"),
            ("ArthurZ/metal-moe-decode", "packed MoE and hybrid decode operators"),
            ("ArthurZ/mps-events", "Metal queue ordering"),
            ("erikkaum/maxsim", "padded MaxSim interface for precomputed token vectors"),
            ("kernels-community/einops", "tensor layout operations"),
        )],
    ]),
    ("◉ LOCAL · LONG ANSWERS · KV CACHE · DYNAMIC QUANTIZATION", [
        ("riceharvest/lfm3-kv800 and darioooooo0o/LFM3-1.7B-Base-KV800", "the 800h cache rule for LFM3-1.7B (2-bit K "
         "pre-RoPE per channel, 1-bit Hadamard V, windowed layers 2 and 18), packed on MLX in kv800_cache.py",
         GH + "riceharvest/lfm3-kv800"),
        ("darioooooo0o/LFM3-1.7B-Base-KV800", "model card: the author's Arc Pro B70 and Colab T4 figures for the 800h cache",
         HF + "darioooooo0o/LFM3-1.7B-Base-KV800"),
        ("Zandieh et al. 2025, TurboQuant", "rotated, codebook-quantized KV cache; mlx-vlm's turboquant scheme",
         AX + "2504.19874"),
        ("Liu et al. 2024, KIVI", "keys quantized per channel, values per token; keys need more bits", AX + "2402.02750"),
        ("mlx-lm dynamic_quant", "low/high widths with a measured per-layer sensitivity and a bits-per-weight target; "
         "dyn_quant.py measures output KL per block instead of a gradient alignment",
         GH + "ml-explore/mlx-lm/blob/main/mlx_lm/quant/dynamic_quant.py"),
        ("VeloxQuant-MLX AgeTieredKV", "position-based precision bands, adapted to resident packed storage",
         GH + "rajveer43/VeloxQuant-MLX/blob/master/docs-site/docs/algorithms/age-tiered.md"),
        ("mlx-vlm TurboQuant", "rotated codebook cache and fused MLX decode at 2, 3 and 4 bits",
         GH + "Blaizzy/mlx-vlm/blob/main/mlx_vlm/turboquant.py"),
        ("Liquid AI, LFM3 on MLX", "mlx-vlm runtime for LFM3, uniform 6-bit g64 builds, temperature 0.1 · top-k 50 · "
         "repetition penalty 1.1", "https://docs.liquid.ai/deployment/on-device/mlx"),
        ("ccore/ThreeJS-3D-Scenes", "Three.js scene requests (validation split) for the threejs_scenes evaluations",
         HF + "datasets/ccore/ThreeJS-3D-Scenes"),
    ]),
    ("◉ LOCAL · KERNELS · ATTENTION ON COMPRESSED CACHES · ADAPTERS", [
        ("TurboQuant for Llama 3.1 70B (arXiv 2604.16957)", "fused Metal attention computed on int4, PolarQuant and QJL "
         "caches with online softmax; ported to MLX (mx.fast.metal_kernel) and torch on MPS (torch.mps.compile_shader) "
         "in kernels/", AX + "2604.16957"),
        ("Han et al. 2025, PolarQuant", "KV cache quantized in polar coordinates; the fused polar4 / polar5 formats",
         AX + "2502.02617"),
        ("Zandieh et al. 2024, QJL", "1-bit Johnson–Lindenstrauss keys with an XNOR-popcount score; the fused_qjl format",
         AX + "2406.03482"),
        ("TheTom: TurboQuant+", "asymmetric K/V bits, higher-precision boundary layers, attention-gated sparse V "
         "dequantization", GH + "TheTom/turboquant_plus"),
        ("bghira: Universal Metal Flash Attention", "flash and quantized attention for torch on MPS as attention "
         "implementations umfa, umfa_int8, umfa_int4, chosen per model by measurement",
         GH + "bghira/universal-metal-flash-attention"),
        ("Philip Turner: Metal Flash Attention", "the Metal kernels Universal Metal Flash Attention builds on",
         GH + "philipturner/metal-flash-attention"),
        ("PyTorch MPS backend: MPSStream", "the dispatch queue, command-buffer handoff and commit protocol the "
         "in-stream UMFA encoder follows (no commit off the stream's queue)",
         GH + "pytorch/pytorch/blob/main/aten/src/ATen/mps/MPSStream.h"),
        ("bledden: triton-msl", "Triton kernels emitted as Metal shaders; RMSNorm, int4 GEMV and decode attention "
         "benchmarked against MPS and MLX; its int4 GEMV (MIT) is the base of kernels/mps_int4.py, the 4-bit weight "
         "format for torch on MPS", GH + "bledden/triton-msl"),
        ("triton-lang: triton-ext (AppleGPU backend)", "evaluated and set aside: elementwise and load/store only, no "
         "reductions or dot products", GH + "triton-lang/triton-ext"),
        ("Hugging Face PEFT 0.21 (every PeftType)", "adapter inspection, attachment and mixing on torch; weight-delta "
         "tuners merged into MLX weights in float32 (adapters.py)", GH + "huggingface/peft"),
        ("Magnitude (magnitudedev/magnitude, clean-room algorithmic reimplementation)",
         "storage-resolution perturbation yardstick (r = sqrt(error_power / step_power_T) <= alpha), evidence-separated "
         "atomic kernel cache with zero-retime reselect(), isolated capability probes, VFT-budgeted multi-unit "
         "tuning (tuner.py), and GQA-shared zero-dequant affine K8/V4 Metal attention with fp16(1024) mantissa byte "
         "unpack, algebraic qsum/v_bias absorption, and 4-key halving-exchange score reduction (msl_sources.py, "
         "fused_k8v4_v2)", GH + "magnitudedev/magnitude"),
    ]),
    ("◉ LOCAL · SKILLS · MCP · TYPED GENERATION · RETRIEVAL", [
        ("Agent Skills specification", "SKILL.md metadata, selected instructions, scripts and on-demand resources",
         "https://agentskills.io/specification"),
        ("Model Context Protocol, 2026-07-28 specification", "stateless per-request metadata, server/discover, HTTP headers, "
         "MRTR and legacy negotiation through SDK v2", "https://modelcontextprotocol.io/specification/2026-07-28"),
        ("MCP Python SDK v2", "stdio/HTTP clients, selected external tools, custom tool/resource/prompt servers",
         GH + "modelcontextprotocol/python-sdk"),
        ("XGrammar", "token masks for JSON Schema, recursive schemas, regex, EBNF and structural tags; rollback",
         "https://xgrammar.mlc.ai/docs/latest/start/quick_start.html"),
        ("Pydantic TypeAdapter", "Python types and dataclasses to JSON Schema",
         "https://docs.pydantic.dev/latest/concepts/type_adapter/"),
        ("MLX-Embeddings", "MLX text/vision representations and model-specific processors",
         GH + "Blaizzy/mlx-embeddings"),
        ("Sentence Transformers pooling", "CLS, mean, max, last-token, weighted and concatenated pooling metadata",
         "https://sbert.net/docs/package_reference/sentence_transformer/models.html#sentence_transformers.models.Pooling"),
        ("SQLite FTS5", "on-disk chunks, BM25 lexical retrieval and bounded vector scanning",
         "https://www.sqlite.org/fts5.html"),
        ("Cormack, Clarke & Büttcher 2009", "reciprocal rank fusion of semantic and lexical rankings, k=60",
         "https://cormack.uwaterloo.ca/cormacksigir09-rrf.pdf"),
        ("Hugging Face Hub API", "combined size/family/framework/relation/language/dataset discovery and metadata-only local bookmarks",
         "https://huggingface.co/docs/huggingface_hub/package_reference/hf_api"),
        ("Transformers chat templates and tool use", "native model templates, structured argument dictionaries and role-preserving SFT/CPT exports",
         "https://huggingface.co/docs/transformers/main/en/chat_extras"),
        ("ai-forever/Zarya-1.7B and ZaryaOrthrus-1.7B", "checkpoint-specific generation signatures, defaults and author examples; each variant inspected independently",
         HF + "ai-forever/Zarya-1.7B"),
        ("oMLX and SiliconScope", "persistent dashboard nodes, view-aware updates and slower filesystem sampling",
         GH + "jundot/omlx"),
    ]),
    ("◉ LOCAL · READABLE SYSTEM MONITOR", [
        ("Apple Activity Monitor User Guide: View memory usage", "whole-Mac memory pressure, app/wired/compressed memory, reclaimable files and swap; separate from Bistro process accounting",
         "https://support.apple.com/guide/activity-monitor/view-memory-usage-actmntr1004/mac"),
        ("Apple WWDC 2018: iOS Memory Deep Dive", "physical footprint charges dirty/compressed memory; resident mappings are a different, overlapping view",
         "https://developer.apple.com/videos/play/wwdc2018/416/"),
        ("Apple XNU: proc_info.h", "rusage_info_v2 process footprint, resident bytes and I/O counters; missing counters are not zero measurements",
         GH + "apple-oss-distributions/xnu/blob/main/bsd/sys/proc_info.h"),
        ("Chromium: process_info_mac.mm", "runtime-optional Apple process-responsibility query, used to attribute launchd-owned WebKit helpers to the exact native window; explicit subtotal when unavailable",
         "https://chromium.googlesource.com/chromium/src/+/HEAD/base/process/process_info_mac.mm"),
    ]),
    ("◉ LOCAL · MLX RUNTIME", [
        ("Hannun et al. 2023, MLX: an array framework for Apple silicon", "lazy arrays, unified memory, Metal kernels",
         GH + "ml-explore/mlx"),
        ("MLX docs, memory management", "set_memory_limit, set_wired_limit, set_cache_limit, clear_cache",
         "https://ml-explore.github.io/mlx/build/html/python/memory_management.html"),
        ("mlx-lm", "model zoo, generate_step, speculative_generate_step, KV caches, LRUPromptCache, convert, LoRA / DoRA",
         GH + "ml-explore/mlx-lm"),
        ("Hugging Face PEFT (LoraConfig, tuners/lora/layer.py)", "LoRA delta s·B·A with s = α/r (α/√r with rsLoRA), "
         "rank and alpha patterns, adapter_config.json; converted to mlx-lm LoRA layers for MLX", GH + "huggingface/peft"),
        ("mlx-lm tuner (linear_to_lora_layers, load_adapters)", "adapter layout: lora_a (in, r), lora_b (r, out), scale; "
         "keys per layer", GH + "ml-explore/mlx-lm/blob/main/mlx_lm/tuner/utils.py"),
        ("GGUF format spec (ggml docs/gguf.md)", "header key-value layout read for general.* and context keys",
         GH + "ggml-org/ggml/blob/master/docs/gguf.md"),
        ("Apple docs: NSOpenPanel", "native file and folder picker (through JXA)",
         "https://developer.apple.com/documentation/appkit/nsopenpanel"),
        ("jundot/oMLX", "hot / cold KV tiers, write-through with fsync, memory enforcer, idle unload, MoE expert offload",
         GH + "jundot/omlx"),
        ("Leviathan, Kalman & Matias 2023", "accept-or-resample for prompt-lookup drafts and loop-0 Dory self-speculation on MLX", AX + "2211.17192"),
        ("Zhang et al. 2023, Draft & Verify; Elhoushi et al. 2024, LayerSkip", "lossless early-exit / loop-0 self-speculation reusing shared prefix K/V caches (`dory_selfspec.py`)", AX + "2404.16710"),
        ("Saxena 2023, Prompt Lookup Decoding", "n-gram drafts from the context", GH + "apoorvumang/prompt-lookup-decoding"),
        ("Oliaro et al. 2024, SuffixDecoding (Snowflake Arctic Inference)", "suffix-tree drafts from the prompt and "
         "earlier replies; the `suffix` rung of Automatic speculation on Compute GPUs", AX + "2411.04975"),
        ("vLLM, suffix decoding", "speculative_config method `suffix` and its 16-32 token draft ceiling",
         "https://docs.vllm.ai/en/stable/features/speculative_decoding/suffix"),
        ("z-lab, Qwen3-8B-DFlash-b16", "DFlash draft and vLLM recipe for Qwen3-8B (15-token blocks) and the authors' "
         "reported speedups", HF + "z-lab/Qwen3-8B-DFlash-b16"),
        ("DFlash MLX benchmarks", "published greedy comparisons with MLX-LM on an M5 Max, cited in the Automatic "
         "speculation note", GH + "bstnxbt/dflash-mlx#benchmarks"),
        ("MTPLX (Apache-2.0) · Powered by MTPLX", "verify-shape affine matmul, packed GQA attention, fused add+RMSNorm, "
         "checkpoint MTP drafting and device draft chains ported to `mx.fast.metal_kernel` (`bistro_local/mlx_fast/`)",
         GH + "youssofal/mtplx"),
        ("DeepSeek-AI 2024, DeepSeek-V3 Technical Report", "the NextN MTP predictor's contract: from the trunk hidden at "
         "position q and the token at q+1, predict q+2 (`mlx_fast/mtp.py`)", AX + "2412.19437"),
        ("Meister et al. 2023, Locally Typical Sampling", "typical-p as an MLX logits processor", AX + "2202.00666"),
        ("Sanchez et al. 2023, Stay on Topic with Classifier-Free Guidance", "CFG as an MLX logits processor", AX + "2306.17806"),
        ("Hugging Face Hub cache docs", "scan_cache_dir, delete_revisions, shared blob store",
         HF + "docs/huggingface_hub/guides/manage-cache"),
        ("Apple docs: NSProcessInfo.thermalState; libproc proc_pid_rusage; vm_stat; IOAccelerator PerformanceStatistics",
         "thermal state, process footprint, memory counters, GPU utilization", "https://developer.apple.com/documentation/foundation/processinfo/thermalstate"),
        ("Arm KleidiAI", "int8-activation × int4-weight matmul micro-kernels (qai8dxp × qsi4c32p) behind dynamic_int4",
         GH + "ARM-software/kleidiai"),
        ("PyTorch _dyn_quant_pack_4bit_weight / _dyn_quant_matmul_4bit (aten/src/ATen/native/cpu/int4mm_kernel.cpp)",
         "KleidiAI only on Arm, and only with bf16 group scales; elsewhere a scalar reference that stores float32",
         GH + "pytorch/pytorch/blob/main/aten/src/ATen/native/cpu/int4mm_kernel.cpp"),
        ("ml-explore/mlx-lm PR #1988 (Paris Michalas)", "NVIDIA Dory looped nGPT architecture (`mlx_models/dory.py`) and "
         "`PreTrainedTokenizerFast` fallback when `AutoConfig` lacks a model type", GH + "ml-explore/mlx-lm/pull/1988"),
        ("internet-projects/dory-mlx (NetProjects · Apache-2.0)", "independent MLX reference forward implementation for "
         "Nemotron-Labs Dory (`dory_mlx/model.py`)", GH + "internet-projects/dory-mlx"),
    ]),
    ("◉ LOCAL · MODELS LARGER THAN MEMORY", [
        ("szibis/mlx-flash", "expert slot tables over gather_qmm, LCP eviction, read-ahead, memory-pressure budgets, "
         "layer-wise mixed quantization; made exact here (misses load before the expert matmul)", GH + "szibis/mlx-flash"),
        ("mu-hashmi/mlx-moe", "LCP expert priority, frequency × 0.25^(age / 128)", GH + "mu-hashmi/mlx-moe"),
        ("Eliseev & Mazur 2023, Fast Inference of Mixture-of-Experts Language Models with Offloading",
         "per-layer expert cache; the next layer's gate on the current hidden state predicts its experts", AX + "2312.17238"),
        ("Men et al. 2024, ShortGPT: Layers in Large Language Models are More Redundant Than You Expect",
         "block influence 1 − cos(input, output), which picks the resident blocks", AX + "2403.03853"),
        ("Svirschevski et al. 2024, SpecExec: Massively Parallel Speculative Decoding for Interactive LLM Inference "
         "on Consumer Devices", "with offloaded weights a verification pass costs about the same for many tokens",
         AX + "2406.02532"),
        ("Chen et al. 2024, Sequoia: Scalable, Robust, and Hardware-aware Speculative Decoding",
         "speculation over offloaded models", AX + "2402.12374"),
        ("Zhang et al. 2023, Draft & Verify; Xia et al. 2024, SWIFT", "self-speculation by skipping layers, no extra "
         "model: here the streamed layers are the ones skipped", AX + "2410.06916"),
        ("mlx-lm convert, mixed_quant_predicate_builder (after llama.cpp Q4_K_M; A. Barron)",
         "mixed_2_6 / 3_4 / 3_6 / 4_6 per-layer bit recipes", GH + "ml-explore/mlx-lm/blob/main/mlx_lm/convert.py"),
        ("llama.cpp server --fit / --fit-target", "llama.cpp places GPU layers and MoE experts to fit device memory",
         GH + "ggml-org/llama.cpp/blob/master/tools/server/README.md"),
        ("Magnitude (magnitudedev/magnitude, clean-room algorithmic reimplementation)",
         "cross-layer pooled MoE expert bank, 20-tracker half-life eviction race, counterfactual exclusive-catch "
         "HintGate, reserved double-buffered prefill conveyor preventing hot-cache wipes, headroom-gated direct "
         "F_NOCACHE I/O, and adaptive windowed optimistic zero-spin hit execution (expert_pool.py)",
         GH + "magnitudedev/magnitude"),
    ]),
    ("◉ LOCAL · TORCH ON THE APPLE GPU", [
        ("PyTorch docs, torch.nn.functional.scaled_dot_product_attention",
         "the fused MPS kernel and enable_gqa behind `bistro` attention",
         "https://pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html"),
        ("Transformers docs, Attention interface", "AttentionInterface / mask registry used to register `bistro`",
         HF + "docs/transformers/attention_interface"),
        ("PyTorch forums, Faster attention with MPS backend; jhurt/attention-mps-torch",
         "evaluated: a forward-only MPSGraph op that beats torch ≥ 2.13 only past ~4k tokens; not integrated",
         "https://discuss.pytorch.org/t/faster-attenion-with-mps-backend/224884"),
        ("H. K. Gupta, Fine-tuning coding agents on Mac: PyTorch MPS vs MLX (Hugging Face blog)",
         "MPS fp16 LoRA vs MLX; watermark, worker and caffeinate settings", HF + "blog/harshitkgupta/fine-tuning-coding-agents-on-mac-pytorch-mps-mlx"),
    ]),
    ("◉ LOCAL · LLAMA.CPP", [
        ("Gerganov et al., llama.cpp / ggml", "llama-server, Metal backend, GGUF format, K- and I-quants, speculative "
         "decoding with a draft model", GH + "ggml-org/llama.cpp"),
        ("llama.cpp server README", "OpenAI-style /v1/chat/completions, --jinja templates, --reasoning-format, "
         "cache_prompt, timings", GH + "ggml-org/llama.cpp/blob/master/tools/server/README.md"),
        ("GGUF specification", "file layout and tensor types", GH + "ggml-org/ggml/blob/master/docs/gguf.md"),
        ("incoai/splash (runtime/engine/MemoryGovernor.cpp, MemoryPlan.hpp)", "host headroom (available / spare "
         "pages, 7 % spare reserve, floor, 1–2 GiB margins), GPU budget and load sizing; the engine itself is not "
         "integrated (macOS 26.4+, 27B+ families)", GH + "incoai/splash"),
    ]),
    ("◉ LOCAL · SERVER & TOOL CALLS", [
        ("Hugging Face, AnyLanguageModel", "actual Swift provider clients, @Generable and dynamic schemas; "
         "SDK capability adapters and complete raw-response validation", GH + "huggingface/AnyLanguageModel"),
        ("Anthropic, structured outputs", "output_config.format JSON Schema encoding for Messages clients",
         "https://platform.claude.com/docs/en/build-with-claude/structured-outputs"),
        ("Google Gemini API: generateContent, streaming and countTokens", "content/media parts, function calls "
         "and results, schema formats, candidates, SSE and usage metadata", "https://ai.google.dev/api/generate-content"),
        ("OpenAI API reference: Chat Completions, Completions, Responses, Models", "request and response shapes, "
         "streaming chunks and Responses events, tool_calls, tool_choice, response_format",
         "https://platform.openai.com/docs/api-reference"),
        ("Open Responses specification (2026-04-24), OpenAPI and acceptance tests", "ResponseResource, items, "
         "streaming event order, WebSocket mode, /responses/compact, error objects; the test suite ported to "
         "Python for this server", "https://www.openresponses.org"),
        ("openresponses/openresponses (src/lib/compliance-tests.ts, bin/compliance-test.ts)", "the HTTP and "
         "WebSocket acceptance tests and the Bun CLI", GH + "openresponses/openresponses"),
        ("gRPC docs: Python asyncio API, health checking protocol, server reflection", "grpc.aio server and "
         "interceptors, grpc.health.v1, reflection for grpcurl", "https://grpc.io/docs/languages/python/"),
        ("WICG, Private Network Access", "the Access-Control-Allow-Private-Network preflight answer for pages that "
         "call a local server", "https://wicg.github.io/private-network-access/"),
        ("OpenAI docs, function calling", "function tools, tool turns, required / named tool_choice",
         "https://platform.openai.com/docs/guides/function-calling"),
        ("Anthropic docs, Messages API, streaming and tool use", "content blocks, tool_use / tool_result, "
         "message_start … message_stop events, count_tokens", "https://docs.anthropic.com/en/api/messages"),
        ("Ollama API docs", "/api/chat, /api/generate, /api/tags, /api/show, NDJSON streaming, tools, think, keep_alive",
         GH + "ollama/ollama/blob/main/docs/api.md"),
        ("vLLM docs, OpenAI-compatible server", "reasoning_content, chat_template_kwargs, top_k / min_p extras, "
         "--api-key", "https://docs.vllm.ai/en/latest/serving/openai_compatible_server.html"),
        ("llama.cpp docs, function calling", "llama-server's tool calls from the GGUF's own template (--jinja)",
         GH + "ggml-org/llama.cpp/blob/master/docs/function-calling.md"),
        ("mlx-lm tool parsers (mlx_lm/tool_parsers, tokenizer_utils._infer_tool_parser)", "a model's call format read "
         "from its chat template or vocab: JSON, Qwen3-Coder XML, pythonic, Mistral, GLM, Kimi, Gemma, MiniMax …",
         GH + "ml-explore/mlx-lm/tree/main/mlx_lm/tool_parsers"),
        ("Hugging Face docs, tool use in chat templates", "apply_chat_template(tools=…), structured tool_calls, the tool role",
         HF + "docs/transformers/main/en/chat_extras"),
        ("NousResearch, Hermes-Function-Calling", "the <tools> / <tool_call> / <tool_response> prompt for templates "
         "without a tool format", GH + "NousResearch/Hermes-Function-Calling"),
        ("Liu et al. 2024, APIGen: Automated Pipeline for Generating Verifiable and Diverse Function-Calling Datasets",
         "the xLAM row format (query, tools, answers) read by ATELIER", AX + "2406.18518"),
        ("TRL docs, dataset formats (tool calling)", "messages with tool_calls and a tools column for SFT",
         HF + "docs/trl/en/dataset_formats"),
        ("openai-python, anthropic-sdk-python, ollama-python (official client libraries)", "remote chat "
         "(`openrouter:` / `openai:` / `anthropic:` / `ollama:` models) and the checks of the local server",
         GH + "openai/openai-python"),
        ("OpenRouter docs, OpenAI-compatible API", "base URL, reasoning and sampling extras (top_k, min_p, "
         "repetition_penalty), /api/v1/key", "https://openrouter.ai/docs/api/reference/overview"),
        ("OpenRouter API, models and endpoints", "whole-catalog filters, architecture, pricing, limits, provider "
         "latency/uptime/throughput and ZDR discovery", "https://openrouter.ai/docs/api/api-reference/models/list-all-models-and-their-properties"),
        ("OpenRouter API, embeddings", "embedding model list, batched text input, dimensions and returned usage",
         "https://openrouter.ai/docs/api/api-reference/embeddings/submit-an-embedding-request"),
        ("OpenRouter API, generation receipts", "generation id lookup, provider, cost, latency, token and cache accounting",
         "https://openrouter.ai/docs/api/api-reference/generations/get-request-&-usage-metadata-for-a-generation"),
        ("OpenRouter docs, provider selection and model fallbacks", "provider order/fallbacks, ZDR/data collection, "
         "price/latency/throughput sorting and fallback model lists", "https://openrouter.ai/docs/guides/routing/provider-selection"),
        ("OpenRouter docs, multimodal chat", "image/audio input parts and chat-style image output",
         "https://openrouter.ai/docs/guides/overview/multimodal/image-understanding"),
        ("OpenRouter docs, structured outputs and logprobs", "strict JSON Schema and per-token candidate logprobs; "
         "missing candidate paths are not assigned zero probability", "https://openrouter.ai/docs/guides/features/structured-outputs"),
    ]),
    ("◉ LOCAL · SIGN-IN & DESKTOP APP", [
        ("Apple Technical Note TN2206: macOS Code Signing In Depth", "immutable sealed resources and scripts in "
         "Resources; build-time startup files and external runtime updates preserve the application signature",
         "https://developer.apple.com/library/archive/technotes/tn2206/"),
        ("Virtual Environment Stacks documentation", "shared runtime/framework wheels, separate application locks, "
         "portable export and postinstall relocation", "https://venvstacks.lmstudio.ai/"),
        ("MLX-VLM 0.7.11", "full multimodal processors and towers, stream generation and native decision prediction",
         "https://pypi.org/project/mlx-vlm/0.7.11/"),
        ("MLX-VLM source: decision.py and prompt_utils.py", "checkpoint-native scoring semantics and media on their "
         "originating conversation turns", GH + "Blaizzy/mlx-vlm"),
        ("Hugging Face docs, Sign in with Hugging Face (OAuth)", "authorize / token endpoints and scopes", HF + "docs/hub/oauth"),
        ("RFC 7636, Proof Key for Code Exchange", "PKCE S256 for a client without a secret", "https://www.rfc-editor.org/rfc/rfc7636"),
        ("RFC 8252, OAuth 2.0 for Native Apps", "loopback redirect on 127.0.0.1", "https://www.rfc-editor.org/rfc/rfc8252"),
        ("OpenRouter docs, OAuth PKCE", "Sign in with OpenRouter: /auth with an S256 challenge, code → key at "
         "/api/v1/auth/keys", "https://openrouter.ai/docs/guides/overview/auth/oauth"),
        ("Apple docs, WKWebView / WKDownload / WKUIDelegate", "the desktop shell's window, downloads and file panels",
         "https://developer.apple.com/documentation/webkit/wkwebview"),
        ("Apple docs, Notarizing macOS software before distribution", "Developer ID signing, notarytool, stapler",
         "https://developer.apple.com/documentation/security/notarizing-macos-software-before-distribution"),
        ("astral-sh/uv", "explicit environment installation and in-app library updates", GH + "astral-sh/uv"),
    ]),
    ("◉ LOCAL · ATELIER · TRAINING METHODS, REMOTE MACHINES, OPERATOR API", [
        ("Gülmez, mlx-lm-lora", "MLX training of SFT, DPO, ORPO, CPO, GRPO, PPO, Online DPO, XPO and RLHF-REINFORCE on Apple silicon",
         GH + "Goekdeniz-Guelmez/mlx-lm-lora"),
        ("Hong, Lee & Thorne 2024, ORPO", "odds-ratio preference term on the SFT loss, no reference model (λ = 0.1)", AX + "2403.07691"),
        ("Xu et al. 2024, CPO", "contrastive preference loss with a behaviour-cloning term", AX + "2401.08417"),
        ("Meng, Xia & Chen 2024, SimPO", "length-normalized reward with a target margin γ (β 2–2.5, γ/β ≈ 0.25–0.5)", AX + "2405.14734"),
        ("Ethayarajh et al. 2024, KTO", "unpaired desirable / undesirable answers, prospect-theoretic loss", AX + "2402.01306"),
        ("Shao et al. 2024, DeepSeekMath (GRPO)", "group-relative advantages from sampled answers, no value model", AX + "2402.03300"),
        ("Liu et al. 2025, Understanding R1-Zero-Like Training (Dr. GRPO)", "unbiased token normalization; KL β = 0", AX + "2503.20783"),
        ("Yu et al. 2025, DAPO", "clip-higher (ε_low 0.2, ε_high 0.28), dynamic sampling, token-level loss", AX + "2503.14476"),
        ("Zheng et al. 2025, GSPO", "sequence-level importance ratios for group policy optimization", AX + "2507.18071"),
        ("Ahmadian et al. 2024, Back to Basics (RLOO)", "REINFORCE with a leave-one-out baseline", AX + "2402.14740"),
        ("Schulman et al. 2017, PPO", "clipped policy-gradient updates against a reward model", AX + "1707.06347"),
        ("Guo et al. 2024, Online AI Feedback (Online DPO)", "fresh answer pairs judged during training", AX + "2402.04792"),
        ("Xie et al. 2024, XPO", "exploratory preference optimization", AX + "2405.21046"),
        ("Lightman et al. 2023, Let's Verify Step by Step", "process reward models scoring each reasoning step", AX + "2305.20050"),
        ("Wang et al. 2024, Math-Shepherd", "step-labelled data for process reward models", AX + "2312.08935"),
        ("Hugging Face dataset viewer API", "splits, first rows and sizes of Hub datasets without downloading them",
         "https://huggingface.co/docs/dataset-viewer"),
        ("RunPod CLI (runpodctl)", "pods from templates, SSH details, self-removal at the time limit", GH + "runpod/runpodctl"),
        ("Google Colab CLI", "sessions, exec, upload and download; runtime.unassign() for self-release",
         GH + "googlecolab/google-colab-cli"),
        ("Pydantic Monty", "the sandboxed Python interpreter agents' code runs in; external modules and mounted folders",
         GH + "pydantic/monty"),
    ]),
    ("◉ LOCAL · EVALUATION", [
        ("EleutherAI lm-evaluation-harness", "task YAML format (dataset_path, doc_to_text / doc_to_target / doc_to_choice, "
         "output_type, metric_list), acc and acc_norm, and the tasks `fetch` pulls", GH + "EleutherAI/lm-evaluation-harness"),
        ("Calliope-ts", "phonological scansion of English verse: the meter scorer and the Verse tool",
         "https://www.npmjs.com/package/calliope-ts"),
        ("CMU Pronouncing Dictionary", "word stress for the fallback scanner used where no JavaScript runtime exists",
         GH + "cmusphinx/cmudict"),
        ("ARC (Clark et al. 2018)", "arc_easy and arc_challenge science questions", HF + "datasets/allenai/ai2_arc"),
        ("BoolQ (Clark et al. 2019)", "boolq yes/no questions", HF + "datasets/google/boolq"),
        ("MMLU (Hendrycks et al. 2021)", "mmlu multiple-choice questions over 57 subjects", HF + "datasets/cais/mmlu"),
        ("HellaSwag (Zellers et al. 2019)", "hellaswag sentence completion", HF + "datasets/Rowan/hellaswag"),
        ("GSM8K (Cobbe et al. 2021)", "gsm8k grade-school maths", HF + "datasets/openai/gsm8k"),
        ("BLiMP (Warstadt et al. 2020)", "blimp minimal pairs, one phenomenon per run", HF + "datasets/nyu-mll/blimp"),
        ("Guo et al. 2017, On Calibration of Modern Neural Networks", "expected calibration error (10 equal-width bins)",
         "https://arxiv.org/abs/1706.04599"),
        ("nostalgebraist 2020, interpreting GPT: the logit lens", "the depth probe: each layer read through the final "
         "norm and unembedding", "https://www.lesswrong.com/posts/AcKRB8wDpdaN6v6ru/interpreting-gpt-the-logit-lens"),
    ]),
    ("◉ LOCAL · PAGE", [
        ("Signalium", "signals and memoized derivations behind the page's store and views (vendored build, ISC)",
         GH + "Signalium/signalium"),
    ]),
    ("◉ LOCAL · COURSE PROJECTS", [
        ("Hugging Face Hub API", "private per-Course datasets and explicit atomic commits", "https://huggingface.co/docs/huggingface_hub/main/en/package_reference/hf_api"),
        ("Hugging Face account metadata", "isPro verification for separately opted-in checkpoint backups", "https://huggingface.co/docs/huggingface.js/main/hub/interfaces/WhoAmIUser"),
    ]),
    ("◉ LOCAL · LETTERING & SIGILS", [
        ("Andreas Seidel / astype: Nepos Initials Flowers and Nepos Antiplex", "the SLM title: floral initials layered "
         "under the Antiplex tiles on one grid; subset to S, L, M for the local edition only", "http://www.astype.de"),
        ("Ian Lynam: Kirimomi Swash", "the BISTRO title, optically spaced swash capitals", "http://wordshape.com"),
        ("Digital Type Foundry: Hermetic (1991)", "planet, element, zodiac and Hebrew sigils for section rails and dialogs", ""),
        ("Daniel Zadorozny / Iconian Fonts: Hermetic Spellbook (2017)", "woodcut sigils for the SAE rail and agent marks",
         "https://www.iconian.com"),
        ("alchemy-symbols", "alchemical operations and vessels for the ATELIER and MANAGER rails and the start screen", ""),
        ("Vive la Rivoluzione; Pedro Medina Leandry: Deliria Sobria; Ronna Penner / Typadelic: Type Keys",
         "wordmark and page numerals, headings inside messages, keycaps in shortcut hints", ""),
        ("Roman Antique Italic; dooType: dT Jakob Variable Concept (2017) (from the owner's font library)",
         "the name of the recipe in use; group heads and the launch deck's stations", ""),
        ("Production Type: Georama (SIL Open Font License 1.1)",
         "the notes dock and its sheet, width 75–100 % and weight 300–700 kept", GH + "productiontype/georama"),
        ("Peter S. Baker: Junicode 2 Italic (SIL Open Font License 1.1)", "the chat's starter titles",
         GH + "psb1558/Junicode-font"),
    ]),
    ("◉ LOCAL · RUNTIME FOOTPRINT", [
        ("PyTorch 2.15 build configuration", "CPU/MPS retained; CUDA, ROCm and distributed are independent build "
         "options; preserve KleidiAI, OpenMP, Python and Kineto", GH +
         "pytorch/pytorch/blob/d0f2af8b66b20da4baa50644c0cd3f887a2eae2e/CMakeLists.txt"),
        ("PyTorch MPS shader linking", "both basic and Metal 4 libraries are embedded in libtorch_cpu, not "
         "disposable CUDA data", GH + "pytorch/pytorch/blob/d0f2af8b66b20da4baa50644c0cd3f887a2eae2e/caffe2/CMakeLists.txt"),
        ("Apple XNU decmpfs", "transparent compressed-file page-in; ditto --hfsCompression was measured with "
         "SHA-256, code signatures and CPU/MPS capability checks", GH + "apple-oss-distributions/xnu/blob/main/bsd/kern/decmpfs.c"),
    ]),
]

# P6: primary references linked by the local hover documentation. Kept separate from the shared Space registry.
LOCAL_SOURCES += [("◉ LOCAL · HOVER DOCUMENTATION", [
    ('Loshchilov and Hutter, AdamW', 'Definitions and tuning context in atelier hover notes; kit behaviour checked against local code',
     'https://arxiv.org/abs/1711.05101'),
    ('Fan et al.', 'Definitions and tuning context in bistro hover notes; kit behaviour checked against local code',
     'https://arxiv.org/abs/1805.04833'),
    ('Holtzman et al., nucleus sampling', 'Definitions and tuning context in bistro hover notes; kit behaviour checked against local code',
     'https://arxiv.org/abs/1904.09751'),
    ('Zhang et al., Lookahead', 'Definitions and tuning context in atelier hover notes; kit behaviour checked against local code',
     'https://arxiv.org/abs/1907.08610'),
    ('Yong et al., Gradient Centralization', 'Definitions and tuning context in atelier hover notes; kit behaviour checked against local code',
     'https://arxiv.org/abs/2004.01461'),
    ('Gururangan et al.', 'Definitions and tuning context in atelier hover notes; kit behaviour checked against local code',
     'https://arxiv.org/abs/2004.10964'),
    ('Hu et al., LoRA', 'Definitions and tuning context in atelier hover notes; kit behaviour checked against local code',
     'https://arxiv.org/abs/2106.09685'),
    ('Su et al.', 'Definitions and tuning context in bistro hover notes; kit behaviour checked against local code',
     'https://arxiv.org/abs/2202.06417'),
    ('Ouyang et al.', 'Definitions and tuning context in atelier hover notes; kit behaviour checked against local code',
     'https://arxiv.org/abs/2203.02155'),
    ('Liu et al., IA³', 'Definitions and tuning context in atelier hover notes; kit behaviour checked against local code',
     'https://arxiv.org/abs/2205.05638'),
    ('Dettmers et al., QLoRA', 'Definitions and tuning context in atelier hover notes; kit behaviour checked against local code',
     'https://arxiv.org/abs/2305.14314'),
    ('Rafailov et al.', 'Definitions and tuning context in atelier hover notes; kit behaviour checked against local code',
     'https://arxiv.org/abs/2305.18290'),
    ('Position interpolation', 'Definitions and tuning context in bistro, frame hover notes; kit behaviour checked against local code',
     'https://arxiv.org/abs/2306.15595'),
    ('Turner et al., ActAdd', 'Definitions and tuning context in bistro hover notes; kit behaviour checked against local code',
     'https://arxiv.org/abs/2308.10248'),
    ('Chuang et al., DoLa', 'Definitions and tuning context in bistro hover notes; kit behaviour checked against local code',
     'https://arxiv.org/abs/2309.03883'),
    ('Jain et al., NEFTune', 'Definitions and tuning context in atelier hover notes; kit behaviour checked against local code',
     'https://arxiv.org/abs/2310.05914'),
    ('Azar et al., IPO', 'Definitions and tuning context in atelier hover notes; kit behaviour checked against local code',
     'https://arxiv.org/abs/2310.12036'),
    ('Kalajdzievski, rsLoRA', 'Definitions and tuning context in atelier hover notes; kit behaviour checked against local code',
     'https://arxiv.org/abs/2312.03732'),
    ('Rimsky et al., CAA', 'Definitions and tuning context in bistro hover notes; kit behaviour checked against local code',
     'https://arxiv.org/abs/2312.06681'),
    ('Liu et al., DoRA', 'Definitions and tuning context in atelier hover notes; kit behaviour checked against local code',
     'https://arxiv.org/abs/2402.09353'),
    ('Rajamanoharan et al.', 'Definitions and tuning context in sae hover notes; kit behaviour checked against local code',
     'https://arxiv.org/abs/2404.16014'),
    ('Gao et al.', 'Definitions and tuning context in sae hover notes; kit behaviour checked against local code',
     'https://arxiv.org/abs/2406.04093'),
    ('Min-p sampling', 'Definitions and tuning context in bistro hover notes; kit behaviour checked against local code',
     'https://arxiv.org/abs/2407.01082'),
    ('Rajamanoharan et al.', 'Definitions and tuning context in sae hover notes; kit behaviour checked against local code',
     'https://arxiv.org/abs/2407.14435'),
    ('Bussmann et al.', 'Definitions and tuning context in sae hover notes; kit behaviour checked against local code',
     'https://arxiv.org/abs/2412.06410'),
    ('Fel et al.', 'Definitions and tuning context in sae hover notes; kit behaviour checked against local code',
     'https://arxiv.org/abs/2502.12892'),
    ('Bussmann et al.', 'Definitions and tuning context in sae hover notes; kit behaviour checked against local code',
     'https://arxiv.org/abs/2503.17547'),
    ('Wu et al.', 'Definitions and tuning context in atelier hover notes; kit behaviour checked against local code',
     'https://arxiv.org/abs/2508.05629'),
    ('Karvonen et al., Activation Oracles', 'Definitions and tuning context in nla hover notes; kit behaviour checked against local code',
     'https://arxiv.org/abs/2512.15674'),
    ('Chong et al., NanoQuant', 'Definitions and tuning context in bistro hover notes; kit behaviour checked against local code',
     'https://arxiv.org/abs/2602.06694'),
    ('Bhalla et al.', 'Definitions and tuning context in manifolds hover notes; kit behaviour checked against local code',
     'https://arxiv.org/abs/2604.28119'),
    ('Wurgaft et al.', 'Definitions and tuning context in manifolds hover notes; kit behaviour checked against local code',
     'https://arxiv.org/abs/2605.05115'),
    ('Mandica et al., GPart', 'Definitions and tuning context in atelier hover notes; kit behaviour checked against local code',
     'https://arxiv.org/abs/2605.14841'),
    ('Ma, Mei and Sala, SAE Additivity Residuals', 'Definitions and tuning context in sae hover notes; kit behaviour checked against local code',
     'https://arxiv.org/abs/2610.21261'),
    ('PyTorch optimizer reference', 'Built-in torch optimizer constructor semantics and documented defaults',
     'https://docs.pytorch.org/docs/stable/optim.html'),
    ('PyTorch checkpointing', 'Definitions and tuning context in atelier hover notes; kit behaviour checked against local code',
     'https://docs.pytorch.org/docs/stable/checkpoint.html'),
    ('PyTorch numerical accuracy', 'Definitions and tuning context in atelier, bistro, frame hover notes; kit behaviour checked against local code',
     'https://docs.pytorch.org/docs/stable/notes/numerical_accuracy.html'),
    ('PyTorch compiler', 'Definitions and tuning context in bistro hover notes; kit behaviour checked against local code',
     'https://docs.pytorch.org/docs/stable/torch.compiler.html'),
    ('Williams', 'Definitions and tuning context in atelier hover notes; kit behaviour checked against local code',
     'https://doi.org/10.1007/BF00992696'),
    ('SAELens', 'Definitions and tuning context in sae hover notes; kit behaviour checked against local code',
     'https://github.com/decoderesearch/SAELens'),
    ('llama.cpp server', 'Definitions and tuning context in bistro hover notes; kit behaviour checked against local code',
     'https://github.com/ggml-org/llama.cpp/tree/master/tools/server'),
    ('Optimum-Quanto', 'Definitions and tuning context in bistro, frame hover notes; kit behaviour checked against local code',
     'https://github.com/huggingface/optimum-quanto'),
    ('dictionary_learning', 'Definitions and tuning context in sae hover notes; kit behaviour checked against local code',
     'https://github.com/saprmarks/dictionary_learning'),
    ('SmolVLM training recipes', 'Definitions and tuning context in atelier hover notes; kit behaviour checked against local code',
     'https://huggingface.co/HuggingFaceTB/SmolVLM-256M-Instruct'),
    ('PEFT adapter documentation', 'Definitions and tuning context in atelier, bistro hover notes; kit behaviour checked against local code',
     'https://huggingface.co/docs/peft/main/en/conceptual_guides/lora'),
    ('PEFT model merging', 'Definitions and tuning context in bistro hover notes; kit behaviour checked against local code',
     'https://huggingface.co/docs/peft/main/en/developer_guides/model_merging'),
    ('Transformers chat templates', 'Definitions and tuning context in atelier, bistro hover notes; kit behaviour checked against local code',
     'https://huggingface.co/docs/transformers/main/en/chat_templating'),
    ('Transformers schedules', 'Definitions and tuning context in atelier hover notes; kit behaviour checked against local code',
     'https://huggingface.co/docs/transformers/main/en/main_classes/optimizer_schedules'),
    ('Transformers generation reference', 'Definitions and tuning context in bistro, manifolds, nla, sae, salon hover notes; kit behaviour checked against local code',
     'https://huggingface.co/docs/transformers/main/en/main_classes/text_generation'),
    ('TRL CPO trainer', 'Definitions and tuning context in atelier hover notes; kit behaviour checked against local code',
     'https://huggingface.co/docs/trl/main/en/cpo_trainer'),
    ('TRL DPO', 'Definitions and tuning context in atelier hover notes; kit behaviour checked against local code',
     'https://huggingface.co/docs/trl/main/en/dpo_trainer'),
    ('TRL trainer documentation', 'Definitions and tuning context in atelier hover notes; kit behaviour checked against local code',
     'https://huggingface.co/docs/trl/main/en/index'),
    ('TRL PRMTrainer', 'Definitions and tuning context in atelier hover notes; kit behaviour checked against local code',
     'https://huggingface.co/docs/trl/main/en/prm_trainer'),
    ('TRL RewardTrainer', 'Definitions and tuning context in atelier hover notes; kit behaviour checked against local code',
     'https://huggingface.co/docs/trl/main/en/reward_trainer'),
    ('MLX optimizer reference', 'Definitions and tuning context in atelier, sae hover notes; kit behaviour checked against local code',
     'https://ml-explore.github.io/mlx/build/html/python/optimizers.html'),
    ('pytorch-optimizer reference', 'Definitions and tuning context in atelier, sae hover notes; kit behaviour checked against local code',
     'https://pytorch-optimizers.readthedocs.io/en/latest/optimizer/'),
    ('Natural Language Autoencoders', 'Definitions and tuning context in nla hover notes; kit behaviour checked against local code',
     'https://transformer-circuits.pub/2026/nla/'),
    ]),
    ("◉ ATHANOR · MERGE & WSP", [
        ("Goddard et al. 2024 · MergeKit", "merge methods, their parameters and per-layer gradients; run on local folders",
         AX + "2403.13257"),
        ("arcee-ai/mergekit", "the method registry, per-method parameter contracts and MergeOptions used by ATHANOR",
         "https://github.com/arcee-ai/mergekit"),
        ("Mysore · webWeightSpace", "the rule language (selectors, mix, scale, zero, noise, skip, zero-heads, steer, inject), "
         "steer as a rank-one edit of mlp.down_proj, inject as value-bias least squares", GH + "vishalmysore/webWeightSpace"),
        ("Singh et al. · interpretable weight-space programming (iWSP)", "an agent writes weights, scores them and revises; "
         "the ATHANOR agent loop and command line", GH + "csinva/weight-space-programming-autoresearch"),
        ("Takehi, Teoh, Zhang & Khattab · Sparks of Weight-Space Programming", "the Astra edit: a direction subtracted from "
         "down_proj columns; the hash-checked edit manifest", "https://rikiyat.github.io/blog/weight-space-programming/"),
        ("Nusrat & Nusrat 2026", "weight-space programming for auditing and repairing small networks", AX + "2611.05341"),
        ("Turner et al. 2023 · Activation Addition", "steering by adding a difference of mean activations", AX + "2308.10248"),
        ("Arditi et al. 2024", "removing a direction from what each layer writes (directional ablation)", AX + "2406.11717"),
        ("Xiao et al. 2023 · attention sinks; Sun et al. 2024 · massive activations", "why concept means skip the first position "
         "and why the steer edit is made blind to the sink's MLP input", AX + "2309.17453"),
    ]),
    ("◉ LOCAL · ENGINE · SAMPLING", [
        ("llama.cpp · llama-sampler.cpp (MIT)", "the sampler order (penalties, DRY, top-n sigma, top-k, typical, top-p, "
         "min-p, XTC, temperature), DRY, XTC and Mirostat 2.0 as the engine runs them on every backend; the server's "
         "request fields from tools/server/server-task.cpp", GH + "ggml-org/llama.cpp/blob/master/src/llama-sampler.cpp"),
        ("Tang et al. 2024 · Top-nσ", "truncation at max logit minus n standard deviations, temperature-invariant",
         AX + "2411.07641"),
        ("Basu et al. 2021 · Mirostat", "feedback control of per-token surprise toward a target tau", AX + "2007.14966"),
        ("llama.cpp · tools/server/README.md", "entropy-scaled (dynamic) temperature, min_keep, the sampler order field and "
         "the n_probs candidate rows behind the sampler lens", GH + "ggml-org/llama.cpp/blob/master/tools/server/README.md"),
        ("oobabooga/text-generation-webui · modules/sampler_hijack.py", "quadratic and cubic smoothing, top-a and tail-free "
         "sampling", GH + "oobabooga/text-generation-webui/blob/main/modules/sampler_hijack.py"),
        ("Hewitt, Manning & Liang 2022 · Truncation Sampling as Language Model Desmoothing", "epsilon and eta sampling",
         AX + "2210.15191"),
        ("Hugging Face Transformers · generation/logits_process.py", "the epsilon and eta warpers the engine is checked "
         "against", GH + "huggingface/transformers/blob/main/src/transformers/generation/logits_process.py"),
        ("SillyTavern · Universal-Light preset", "the shape of the Balanced profile: moderate temperature with min-p doing "
         "the trimming", GH + "SillyTavern/SillyTavern"),
        ("Hugging Face Transformers · utils/chat_template_utils.py; Jinja2 AST", "reading a checkpoint's template for the "
         "variables it accepts (its own controls in PROMPT) and rendering the exact prompt", GH + "huggingface/transformers/blob/main/src/transformers/utils/chat_template_utils.py"),
        ("p-e-w · DRY sampler", "exponential penalty on tokens that extend a repeated sequence, with sequence breakers",
         GH + "oobabooga/text-generation-webui/pull/5677"),
        ("p-e-w · XTC sampler", "removing all but the least likely of the tokens above a probability threshold",
         GH + "oobabooga/text-generation-webui/pull/6335"),
        ("OpenAI API · chat completions", "presence and frequency penalties, logit bias",
         "https://platform.openai.com/docs/api-reference/chat/create"),
        ("mlx-serve (MIT) · pld_index.zig, spec/pld.zig", "the prompt and observed-yield gates that decide when prompt "
         "lookup drafts are worth verifying", GH + "ddalcu/mlx-serve"),
        ("oMLX (Apache-2.0) · utils/system_sampler.py", "the in-process IOAccelerator GPU reader behind the monitor "
         "(engine/darwin_metrics.py), replacing per-sample subprocesses", GH + "jundot/omlx"),
    ]),
    ("◉ LOCAL · ENGINE · LAUNCH PLAN", [
        ("mlx-lm (MIT) · models/cache.py; convert.py", "the KV cache layouts the plan sizes (full, quantized, rotating "
         "window) and the mixed-precision predicate behind the mixed recipes and the per-part sizes",
         GH + "ml-explore/mlx-lm"),
        ("Hugging Face Transformers · models/deepseek_v3/modeling_deepseek_v3.py", "the compressed latent (MLA) cache: "
         "one low-rank latent and one rotary key per token per layer, not full keys and values",
         GH + "huggingface/transformers/blob/main/src/transformers/models/deepseek_v3/modeling_deepseek_v3.py"),
        ("ggml · ggml-common.h (MIT)", "the Q4_0 and Q8_0 block layouts (32 weights with one fp16 scale per block) used "
         "to size GGUF files and quantized caches", GH + "ggml-org/llama.cpp/blob/master/ggml/src/ggml-common.h"),
        ("mlx-serve (MIT) · ContextSizeDisplay", "the three context values the deck keeps apart: the model's maximum, the "
         "largest that fits in memory, and the one configured", GH + "ddalcu/mlx-serve"),
        ("Hugging Face Transformers · cache_utils.py", "dynamic, sliding and quantized (Quanto, HQQ) cache classes the "
         "torch cache formats and the plan's per-layer geometry follow",
         GH + "huggingface/transformers/blob/main/src/transformers/cache_utils.py"),
        ("TheTom: llama-cpp-turboquant (MIT)", "llama.cpp fork with turbo2 / turbo3 / turbo4 cache types; the optional "
         "TurboQuant+ component, kept apart from the official build", GH + "TheTom/llama-cpp-turboquant"),
        ("rajveer43: VeloxQuant-MLX", "residual vector-quantized KV cache for MLX; its storage audit (issue 27) is why "
         "the plan counts its packed bytes, not its nominal width", GH + "rajveer43/VeloxQuant-MLX"),
        ("mlx-lm pull 1584", "the MLX Python port of rotated (TurboQuant-style) cache quantization",
         GH + "ml-explore/mlx-lm/pull/1584"),
        ("llama.cpp pull 21038", "Hadamard rotation of keys and values before cache quantization",
         GH + "ggml-org/llama.cpp/pull/21038"),
        ("llama.cpp b12064 · tools/server/README.md", "the server's cache-type, slot-save and context-shift options the "
         "llama.cpp route reads from each build's own --help", GH + "ggml-org/llama.cpp/blob/b12064/tools/server/README.md"),
        ("Badri & Shaji 2023, HQQ", "half-quadratic quantization: each group's scale and offset fitted by optimisation; "
         "the torch HQQ cache formats", GH + "mobiusml/hqq"),
        ("Salesforce: WikiText-2 (raw, test split)", "the perplexity text for the cache-format matrix",
         HF + "datasets/Salesforce/wikitext"),
    ]),
    ("◉ LOCAL · ENGINE · MODEL PICKER · DOWNLOADS", [
        ("Hugging Face Hub API (huggingface_hub · HfApi)", "model search, repository file listings with sizes, licence "
         "and gating, and the revision a download is pinned to",
         "https://huggingface.co/docs/huggingface_hub/package_reference/hf_api"),
        ("Safetensors · metadata parsing", "parameter counts and stored precision read from each file's header over "
         "HTTP Range requests, without downloading weights", "https://huggingface.co/docs/safetensors/metadata_parsing"),
        ("GGUF format specification (ggml)", "the header fields read from a GGUF prefix: architecture, context length, "
         "quantization type and parameter count", GH + "ggml-org/ggml/blob/master/docs/gguf.md"),
        ("HTTPX 0.28.1 · redirect authentication", "dropping the Authorization header when a Hub redirect leaves the "
         "Hub's origin, so the token goes only where the Hub client sends it",
         GH + "encode/httpx/blob/0.28.1/httpx/_client.py#L541-L559"),
    ]),
    ("◉ LOCAL · AGENT HARNESS · CONVERSATIONS · TOOLS · MEMORY", [
        ("oMLX (Apache-2.0)", "tool_calling.py: tool-call parsing for every model family; websearch.py: zero-key web search "
         "and SSRF-guarded page fetch; SVG and HTML hygiene for artifacts", GH + "jundot/omlx"),
        ("OpenAI Agents SDK (MIT)", "run.py and tool_execution.py: the agent loop's turn structure; tool_output_trimmer.py and "
         "session_persistence.py: trimming and compaction", GH + "openai/openai-agents-python"),
        ("Pi (MIT)", "session-manager.ts: tree JSONL conversations with forks; agent-session.ts and compaction; the read, "
         "write, edit, ls, find, grep and bash tools; the single-file HTML export", GH + "earendil-works/pi"),
        ("Oh-My-Pi (MIT)", "the fixed-width title slot and pins, approval tiers and output spilling, memory recall and "
         "retain, compaction and share export", GH + "can1357/oh-my-pi"),
        ("T3 Code (MIT)", "SQLite FTS5 trigram search over conversations; the sandboxed document frame for HTML artifacts; "
         "follow-the-end scrolling", GH + "pingdotgg/t3code"),
    ]),
    ("◉ LOCAL · ENGINE · CUDA KERNELS", [
        ("PyTorch ATen · F.rms_norm", "native fused CUDA RMSNorm invoked via cast-before-weight for dense checkpoints and zero-centered 1+w offset",
         "https://pytorch.org/docs/stable/generated/torch.nn.functional.rms_norm.html"),
        ("Hugging Face kernels + hub_kernels", "dynamic CUDA hub kernel resolution, version/revision contracts, and non-fusing `KernelConfig` patching",
         GH + "huggingface/kernels"),
        ("Hub · kernels-community/activation", "vLLM-derived fused CUDA `silu_and_mul` SwiGLU activation kernel",
         HF + "kernels/kernels-community/activation"),
        ("Hub · kernels-community/paged-attention", "paged KV decode attention kernel (`paged_attention_v1`, tensor `k_scale`/`v_scale` ABI)",
         HF + "kernels/kernels-community/paged-attention"),
        ("Hub · kernels-community/relu & einops", "multi-backend Hub `relu` (float32 CUDA) and pure-Python `einops` packages evaluated against ATen ops",
         HF + "kernels/kernels-community/relu"),
        ("Dao 2023 · FlashAttention-2 (kernels-community/flash-attn2)", "tile-fused CUDA attention via Hub `attn_implementation`",
         GH + "Dao-AILab/flash-attention"),
        ("LinkedIn · Liger-Kernel (kernels-community/liger-kernels)", "Triton RMSNorm, SwiGLU/SiLU, and RoPE reference kernels evaluated on CUDA",
         GH + "linkedin/Liger-Kernel"),
        ("NVIDIA Ada sm_89 · FP8 E4M3 (`torch._scaled_mm`)", "Ada FP8 weight-only & W8A8 tensor-core evaluation and memory-footprint profiling on L4",
         "https://pytorch.org/docs/stable/generated/torch._scaled_mm.html"),
        ("Tillet, Kung & Cox 2019 · Triton", "block-level GPU kernel DSL powering the reversible CUDA RMSNorm and SwiGLU leaf kernels",
         "https://triton-lang.org"),
        ("PyTorch Helion", "Pythonic tile-DSL compiling and autotuning to Triton kernels (`helion.kernel(backend='triton')`)",
         GH + "pytorch/helion"),
        ("PyTorch 2 · torch.compile / Inductor & StaticCache", "compiled decode graphs (`mode='default'`, `StaticCache`) vs CUDAGraph tree mutation constraints",
         "https://pytorch.org/docs/stable/torch.compiler.html"),
        ("DFlash MLX · bstnxbt", "MLX draft registry, block diffuser, target feature capture and GDN tape replay",
         GH + "bstnxbt/dflash-mlx"),
        ("MLX 0.32.4 Metal quantized matmul", "Vector and matrix dispatch for DFlash target projections",
         GH + "ml-explore/mlx/blob/v0.32.4/mlx/backend/metal/quantized.cpp"),
        ("MLX 0.32.4 Metal SDPA", "Vector and full attention dispatch for DFlash target verification",
         GH + "ml-explore/mlx/blob/v0.32.4/mlx/backend/metal/scaled_dot_product_attention.cpp"),
        ("Chen et al. · DFlash", "block diffusion for speculative decoding with parallel proposals",
         "https://arxiv.org/abs/2602.06036"),
        ("DFlash / DFlash2 · Block Diffusion Speculative Drafting", "block-parallel target-hidden speculative drafting (`Qwen3-1.7B-DFlash2` and `Qwen3.5-0.8B-DSpark`) across CUDA arms",
         HF + "rasyosef/Qwen3-1.7B-DFlash2"),
        ("NeuroBrix: triton-ext (nbx/apple)", "AppleGPU Triton backend (`nbx_triton_apple` wheel and `metal_torch.mm` MPS stream bridge)",
         GH + "NeuroBrix/triton-ext"),
        ("Unsloth AI", "optional fast CUDA LoRA and 4-bit fine-tuning backend integrated in ATELIER (`cuda_train_backend='unsloth'`)",
         GH + "unslothai/unsloth"),
        ("bitsandbytes", "CUDA 4-bit NF4 double quantization, 8-bit matrix multiplication, and paged 8-bit AdamW for QLoRA",
         GH + "bitsandbytes-foundation/bitsandbytes"),
        ("Flash Linear Attention (fla-org/flash-linear-attention)", "Triton Gated DeltaNet recurrence and fused gated RMSNorm kernels (`kernels-community/fla`)",
         GH + "fla-org/flash-linear-attention"),
    ])]

LOCAL_SOURCES.append(("◉ LOCAL · ATHANOR · PRUNING WITH HEALING", [
    ("Gromov et al. 2024, The Unreasonable Ineffectiveness of the Deeper Layers",
     "layer pruning by the angular distance d(x(ℓ), x(ℓ+n)) on the final token, the run of n layers minimizing it, the "
     "simple remove-the-deepest heuristic, and QLoRA healing (rank 64, α = rank, dropout 0.05, FFN-only, C4, batch 16, "
     "5000 steps, cosine, warm-up 100, peak LR 3e-4); MMLU flat until 40–50% removed (Llama-2), 35% (Mistral-7B), 25% "
     "(Phi-2), 20% (Qwen)",
     AX + "2403.17887"),
    ("Men et al. 2024, ShortGPT", "Block Influence — 1 − mean cosine between a block's input and output — scores each "
     "block's redundancy on calibration text; the lowest-influence blocks are removed",
     AX + "2403.03853"),
    ("Sun et al. 2023, Wanda", "pruning by |W|·‖X‖₂ per output row with no weight update; 128 calibration sequences of "
     "2048 C4 tokens; 50% unstructured and 2:4 patterns; LLaMA-2-7B WikiText-2: 5.12 → 6.42 at 50% unstructured, 11.02 at 2:4",
     AX + "2306.11695"),
    ("locuslab/wanda", "the reference implementation whose masks, calibration protocol and 2:4 grouping the app follows",
     GH + "locuslab/wanda"),
    ("Lasby et al. 2025, REAP the Experts", "router-weighted expert activation pruning: each expert scored by its router "
     "gate value times the input activation norm, dropped uniformly across layers; near-lossless at 20% on Qwen3-Coder, "
     "at 50% on Qwen3-Coder-480B and Kimi-K2",
     AX + "2510.13999"),
    ("cerebras/Qwen3-Coder-REAP-25B-A3B", "the published REAP checkpoint (128 → 103 experts) whose reindexing, router "
     "rewrite and config conventions the surgery follows",
     HF + "cerebras/Qwen3-Coder-REAP-25B-A3B"),
    ("Frantar & Alistarh 2023, SparseGPT", "one-shot second-order reconstruction pruning (open: listed as a stretch "
     "target in the round brief)",
     AX + "2301.00774"),
    ("Ma et al. 2023, LLM-Pruner; Ashkboos et al. 2024, SliceGPT; An et al. 2024, FLAP",
     "width / structured pruning with LoRA recovery, PCA rotation and fluctuation-based scoring (open: stretch targets)",
     AX + "2305.11627"),
    ("Muralidharan et al. 2024, Minitron", "width- and depth-pruning healed by distilling from the unpruned original "
     "(open: offered where the original fits beside the student, or on Colab)",
     AX + "2407.14679"),
]))
