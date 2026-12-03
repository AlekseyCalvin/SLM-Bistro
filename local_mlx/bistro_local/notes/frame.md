# frame · hover documentation

### frame.menu

The Menu lists registered checkpoints and picks which repository or local path the workspace points at next, without allocating model weights in memory.

Selecting or registering a model reads only `config.json` and safetensors tensor headers to estimate footprint and precision. Nothing enters RAM yet. No weights allocate in unified memory until you click `Load` or launch a job. That separation lets you inspect a 14B checkpoint's layer geometry while a 1.7B model stays resident for chat. Pick the smallest checkpoint that solves your task first.

Typical: Register a 0.6B–2B checkpoint for interactive work, then click Load when ready.
Source: Wolf et al., *Transformers* (2020), [Hugging Face Hub API](https://huggingface.co/docs/huggingface_hub/main/en/package_reference/hf_api).

### frame.add-model

Alias: frame.menu

### frame.use-selected-model

Alias: frame.menu

### frame.add-locally-no-download

Alias: frame.menu

### frame.load-model

Loading materializes the selected checkpoint into unified memory under the active backend and quantization plan; unloading frees those weight buffers and trims the allocator heap.

Only one primary inference bundle stays resident at a time. Before a new checkpoint loads, the engine drops the previous model, clears framework caches, and returns unmapped pages to the operating system. On an M1 Max (32 GB), loading `Qwen3-1.7B` in MLX 4-bit takes 0.56 s and 997 MB of weights; `torch · MPS` float16 takes 2.1 s and 3,288 MB. Unload first before heavy ATELIER jobs. That frees unified memory for activations and optimizer states.

Typical: Load once for interactive sessions; unload before heavy training or benchmark sweeps.
Source: Hannun et al., *MLX Memory Management* (2024), [MLX memory management](https://ml-explore.github.io/mlx/build/html/python/memory_management.html).

### frame.unload

Alias: frame.load-model

### frame.model

Open Setup to choose the backend, weight format, cache, attention and speed settings for the next model load.

The picker and the Menu open the same deck. In the Weights station, choose Float to set the dtype, or choose a quantization format from the groups available for this checkpoint and backend. Either Load button applies the saved choices. Once the load finishes, the chat header reports the runtime, dtype and quantization in use.

Typical: Start with the stored weight format. If you change a setting to compare results, reload before running the same prompt again.
Source: Bistro launch deck and engine load receipt.

### frame.files

Alias: frame.model

### frame.activity

The activity drawer lists running and finished jobs across training, evaluation, quantization, and runtime builds, with live stdout streams and stop controls.

Every long-running operation executes in an isolated worker process or tracked background task so a stalled download or training spike cannot freeze the interface. Workers run in isolation. Opening this drawer shows each job's process state, elapsed wall time, and recent log lines, and lets you send a clean termination signal. Check it whenever unified memory stays high after you leave a module.

Typical: Open during training or evaluation runs to watch step throughput and memory pressure.
Source: Apple Inc., *NSProcessInfo & Process Management* (2024), [macOS process info](https://chromium.googlesource.com/chromium/src/+/HEAD/base/process/process_info_mac.mm).

### frame.telemetry

The telemetry bar reports live unified memory footprint, thermal state, active backend, and token throughput measured directly from the operating system and inference loop.

Autoregressive decoding is memory-bandwidth bound: each generated token streams every active weight through the processor once. Bandwidth sets the ceiling. Watching resident memory (`phys_footprint`), MLX metal buffers, thermal throttling, and decode speed (`tok/s`) tells you immediately whether a run is compute-bound, bandwidth-bound, or swapping to SSD. Once resident memory crosses the wired ceiling on macOS, paging drops token speed by an order of magnitude.

Typical: Keep resident memory below 75% of physical RAM and thermal state at nominal or fair.
Source: Apple Inc., *Activity Monitor Memory Usage & ThermalState* (2024), [Apple thermal state reference](https://developer.apple.com/documentation/foundation/processinfo/thermalstate).

### frame.weights-dtype

Weights dtype selects the floating-point representation used for unquantized model parameters when loading onto PyTorch backends.

A floating-point number splits its bits into a sign, an exponent (dynamic range), and a mantissa (precision):

$$\text{bytes}_{\text{weights}} = P \times \frac{b}{8}$$

Here $P$ is the parameter count and $b \in \{16, 32\}$ is bits per weight. Every bit counts. Float32 ($b=32$, 8 exponent bits, 23 mantissa bits) doubles weight memory and halves bandwidth-bound decode speed relative to 16-bit formats. Float16 ($b=16$, 5 exponent bits, 10 mantissa bits) has finer precision than bfloat16 ($b=16$, 8 exponent bits, 7 mantissa bits) but overflows above $65{,}504$. On an M1 Max, `Qwen3-1.7B` in float16 occupies 3.29 GB and decodes at 34.0 tok/s on MPS, whereas float32 takes 6.58 GB and drops to 18.2 tok/s. When `auto` is selected, the engine benchmarks a small matrix-vector multiply at boot and picks the fastest stable 16-bit format for your chip.

Typical: Leave on `auto`; pick `bfloat16` for models with large activation spikes such as Gemma-3.
Source: PyTorch Contributors, *Numerical Accuracy in PyTorch* (2024), [PyTorch numerical accuracy](https://docs.pytorch.org/docs/stable/notes/numerical_accuracy.html).

#### auto

Benchmark the processor's 16-bit kernels and checkpoint config at load time, selecting float16 on Apple MPS and bfloat16 or float32 on CPU as supported.

#### bfloat16

Use 16-bit brain float (1 sign, 8 exponent, 7 mantissa bits). Matches float32 dynamic range, preventing overflow in deep residual streams at the cost of coarse mantissa steps.

#### float32

Use full 32-bit IEEE 754 floating point (4 bytes per parameter). Doubles memory footprint and halves memory-bandwidth ceiling; reserve for numerical debugging on tiny models.

#### float16

Use 16-bit IEEE 754 half precision (1 sign, 5 exponent, 10 mantissa bits). Fast on Apple Metal and CPU FP16 pipelines, with three extra mantissa bits over bfloat16.

### frame.on-load-quantization

On-load quantization compresses checkpoint weights into lower-bit integer or microscaling blocks as the model loads, cutting memory traffic and raising decode speed.

In batch-1 autoregressive decoding, arithmetic intensity is roughly one operation per weight byte read from RAM. Compressing a $b$-bit group of $g$ weights with a scale $s$ and zero-point $z$ maps each weight $w_i$ to a small integer code $q_i$:

$$\hat{w}_i = s \, q_i + z, \quad q_i \in \{0, \dots, 2^b - 1\}$$

Here $s$ and $z$ are shared across $g$ contiguous weights (typically $g=64$), so a 4-bit group costs 4.5 bits per parameter including FP16 scales. On our M1 Max benchmarks (`BENCHMARKS.md`), `Qwen3-1.7B` on MLX jumps from 72.1 tok/s in float16 (3,288 MB) to 112.1 tok/s in `mlx q8` (1,745 MB) and 121.0 tok/s in `mlx q4` (997 MB). On CPU, `dynamic_int8` reaches 23.1 tok/s via KleidiAI NEON kernels, while `int4_weight_only` hits 46.8 tok/s at 1,105 MB. Pick `mlx q4` or `mlx q8` for Apple Silicon chat, and `none` when collecting clean activations for SAE or manifold analysis.

Typical: `mlx q4` or `mlx q8` on Apple Silicon; `int4_weight_only` or `dynamic_int8` on CPU; `none` for interpretability work.
Source: Dettmers et al., *QLoRA: Efficient Finetuning of Quantized LLMs* (2023), [arXiv:2305.14314](https://arxiv.org/abs/2305.14314).

#### none

Load weights in their stored checkpoint format without additional compression. Best when memory is plentiful or when inspecting unmodified residual-stream geometry.

#### dynamic_int8

Quantize linear weights to per-tensor INT8 and dynamically quantize activations per call via `torch.ao`. Reaches 23.1 tok/s on M1 Max CPU (`Qwen3-1.7B`).

#### dynamic_int8_channel

Quantize linear weights to per-channel INT8 with dynamic INT8 activations. Preserves outlier channels better than per-tensor scaling at the same 1-byte weight footprint.

#### dynamic_fp16

Store linear weights in FP16 and accumulate in FP32 via dynamic CPU kernels. Keeps rows exact when per-tensor INT8 activation scaling distorts sensitive layers.

#### int8_weight_only

Pack linear weights into INT8 for PyTorch's `_weight_int8pack_mm` kernel while keeping activations in 16-bit float. Decodes `Qwen3-1.7B` at 27.6 tok/s in 1,794 MB on M1 Max CPU.

#### int4_weight_only

Pack linear weights into 4-bit groups for PyTorch's tinygemm `_weight_int4pack_mm_for_cpu` kernel. Cuts `Qwen3-1.7B` to 1,105 MB and reaches 46.8 tok/s on M1 Max CPU.

#### quanto_int8

Quantize linear modules in place with Optimum-Quanto INT8 weight tensors. Portable across PyTorch devices (`CPU` and `MPS`) and serializable to safetensors.

#### quanto_int4

Quantize linear modules with Optimum-Quanto 4-bit group weights. Halves weight memory relative to `quanto_int8`, though Python dispatch overhead limits MPS decode to ~13 tok/s.

#### quanto_float8

Quantize linear weights to 8-bit floating point (`float8_e4m3fn`) via Optimum-Quanto where supported by the active PyTorch runtime.

#### nf4 (bitsandbytes)

Use 4-bit NormalFloat quantization (`bitsandbytes`), whose quantile grid is information-theoretically optimal for zero-mean normal weights; requires CUDA or compatible bitsandbytes support.

#### dynamic_int4

Apply 4-bit weight and dynamic 8-bit activation quantization (`da8w4`) where the installed `torchao` CPU kernel is compiled in.

#### as loaded (On-Load scheme or Composer plan)

When exporting in the Quantize dialog, serialize the currently resident model with whatever on-load scheme or per-part Composer plan is active in memory.

#### bfloat16

Cast checkpoint weights to 16-bit brain float during conversion or export, using 2 bytes per parameter with full float32 exponent range.

#### float16

Cast checkpoint weights to 16-bit IEEE half precision during conversion or export, using 2 bytes per parameter.

#### nanoquant

Compress linear weights below 1 bit per parameter via NanoQuant low-rank binary decomposition (`Chong et al., ICML 2026`). Extreme compression; expect visible perplexity loss on sub-2B models.

#### mlx q2

Quantize weights on MLX to 2-bit affine groups ($g=64$). Cuts `Qwen3-1.7B` to 567 MB and decodes at 135.7 tok/s on M1 Max, with noticeable quality loss on hard reasoning.

#### mlx q3

Quantize weights on MLX to 3-bit affine groups ($g=64$). Uses 761 MB on `Qwen3-1.7B` (97.3 tok/s on M1 Max); a bridge between extreme 2-bit compression and standard 4-bit.

#### mlx q4

Quantize weights on MLX to 4-bit affine groups ($g=64$). The sweet spot on Apple Silicon: `Qwen3-1.7B` uses 997 MB and decodes at 121.0 tok/s with near-lossless chat quality.

#### mlx q5

Quantize weights on MLX to 5-bit affine groups ($g=64$). Uses 1,191 MB on `Qwen3-1.7B` (94.3 tok/s on M1 Max), tightening reconstruction error on sensitive attention projections.

#### mlx q6

Quantize weights on MLX to 6-bit affine groups ($g=64$). Uses 1,384 MB on `Qwen3-1.7B` (104.5 tok/s on M1 Max); practically indistinguishable from 16-bit on most benchmarks.

#### mlx q8

Quantize weights on MLX to 8-bit affine groups ($g=64$). Uses 1,745 MB on `Qwen3-1.7B` and decodes at 112.1 tok/s on M1 Max with negligible quantization noise.

#### mlx mxfp4

Quantize weights on MLX using OCP Microscaling FP4 (`mxfp4`, group size 32 with shared E8M0 power-of-two block scales). Reaches 115.2 tok/s in 964 MB on `Qwen3-1.7B`.

#### mlx mxfp8

Quantize weights on MLX using OCP Microscaling FP8 (`mxfp8`, group size 32 with shared E8M0 block scales). Reaches 104.1 tok/s in 1,738 MB on `Qwen3-1.7B`.

#### mlx nvfp4

Quantize weights on MLX using 4-bit floating-point groups (`nvfp4`, group size 16 with FP8 block scales). Reaches 115.6 tok/s in 1,018 MB on `Qwen3-1.7B`.

#### mlx mixed_4_6

Apply an MLX mixed-precision predicate: 6-bit weights on embeddings, `lm_head`, `v_proj`, `o_proj`, and `down_proj`, and 4-bit weights on the remaining linear layers (1,123 MB, 110.2 tok/s on `Qwen3-1.7B`).

#### mlx mixed_3_6

Apply an MLX mixed-precision predicate keeping sensitive projections and embeddings in 6-bit and compressing bulk MLP/attention projections to 3-bit.

#### mlx mixed_3_4

Apply an MLX mixed-precision predicate keeping sensitive projections and embeddings in 4-bit and compressing remaining linear projections to 3-bit.

#### mlx mixed_2_6

Apply an MLX mixed-precision predicate keeping sensitive projections and embeddings in 6-bit and compressing remaining linear projections to 2-bit.

#### nanoquant (sub-1-bit)

Export or load using NanoQuant sub-1-bit binary decomposition (`Chong et al., ICML 2026`). Preserves structural syntax at ~0.8 bits/weight (`357 MB` on `Qwen3-1.7B`), but degrades factual recall.

### frame.execution-backend

The execution backend selects which runtime engine (`MLX`, `llama.cpp · Metal`, or PyTorch `MPS` / `CPU`) executes the forward pass.

On Apple Silicon, CPU and GPU cores share a single unified memory pool, so backend choice is purely a question of kernel efficiency and architecture coverage. Decode throughput is bounded by how fast the backend streams weight bytes through the GPU or AMX units:

$$\text{tok/s}_{\max} \approx \frac{\text{BW}_{\text{mem}}}{\text{bytes}_{\text{model}}}$$

Here $\text{BW}_{\text{mem}}$ is effective memory bandwidth and $\text{bytes}_{\text{model}}$ is the active weight footprint. On an M1 Max (`BENCHMARKS.md`), `Qwen3-1.7B` decodes at 121.0 tok/s on `MLX` (Q4), 107.6 tok/s on `llama.cpp · Metal` (Q4_K_M), 46.8 tok/s on `torch · CPU` (`int4_weight_only`), and 34.0 tok/s on `torch · MPS` (float16). MLX wins on speed for standard checkpoints; `torch · MPS` and `torch · CPU` expose PyTorch forward hooks required by SAE, MANIFOLDS, NLA, and custom `trust_remote_code` architectures.

Typical: `MLX (auto → torch)` for general work; `llama.cpp · Metal (GGUF)` for `.gguf` files; `torch · MPS` when using PyTorch activation hooks.
Source: Hannun et al., *MLX: An Array Framework for Apple Silicon* (2023), [mlx-lm repository](https://github.com/ml-explore/mlx-lm).

#### MLX (auto → torch)

Load on Apple's MLX Metal backend whenever `mlx-lm` supports the architecture, and fall back to PyTorch automatically for custom or unsupported model types.

#### MLX only

Require MLX Metal execution and raise an explicit error rather than falling back to PyTorch if `mlx-lm` lacks a model implementation.

#### llama.cpp · Metal (GGUF)

Run `.gguf` checkpoints through `llama-server` with Metal GPU kernels. Reaches 167.2 tok/s on `Qwen3-0.6B` and 107.6 tok/s on `Qwen3-1.7B` (`Q4_K_M`, M1 Max).

#### torch · MPS

Execute PyTorch tensors on the Apple Metal Performance Shaders (`mps`) device. Supports every Hugging Face architecture and PyTorch forward hook at ~34 tok/s (`Qwen3-1.7B` FP16).

#### torch · CPU

Execute PyTorch on ARM64 / x86 CPU cores using OneDNN, Accelerate AMX, and KleidiAI int4/int8 kernels. Useful when GPU memory is reserved for another process.

#### torch · CUDA

Execute PyTorch on an NVIDIA CUDA GPU when running on a Linux/Windows workstation or remote container; unavailable on macOS.

#### disk offload (layer stream)

Keep only a small window of transformer blocks resident in RAM and stream remaining layers from disk via `accelerate` hooks when a checkpoint exceeds physical memory.

#### transformers pipeline

Wrap the loaded PyTorch model in a standard Hugging Face `text-generation` pipeline for compatibility testing.

### frame.default-backend

Alias: frame.execution-backend

### frame.attention-kernel

The attention kernel selects how scaled dot-product attention ($\operatorname{softmax}(QK^\top / \sqrt{d_k})V$) is computed on PyTorch backends.

PyTorch's fused `sdpa` kernel tiles queries, keys, and values in fast on-chip SRAM without materializing the full $T \times T$ attention matrix in memory. The `eager` path computes $QK^\top$ explicitly as a dense tensor, which takes $O(T^2)$ memory but is required when a model's custom remote code inspects raw attention weights or lacks v5 mask registration. Leave on `auto` so the engine probes speed and numerical parity automatically.

Typical: `auto` for all standard runs; `eager` only when debugging attention maps or legacy remote-code checkpoints.
Source: PyTorch Contributors, *Scaled Dot Product Attention* (2024), [PyTorch SDPA reference](https://pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html).

#### auto

Benchmark and verify SDPA against eager attention on the active device, caching the fastest numerically faithful kernel per architecture.

#### sdpa

Force PyTorch's fused `F.scaled_dot_product_attention` kernel for lower memory traffic and faster prefill on long prompts.

#### eager

Compute attention with explicit matrix multiplications and softmax. Slower and quadratic in sequence length, but supports raw attention-weight inspection.

### frame.use-this-plan-instead-of-on-load-quantization

This toggle activates the per-part Quantization Composer table so each anatomical group of the checkpoint loads with its own bit-width instead of one uniform scheme.

Not all parameters inside a language model are equally sensitive to quantization error. Token embeddings, the output unembedding head (`lm_head`), and attention value/output projections exert strong control over next-token log-probabilities, whereas middle-layer MLP feed-forward matrices tolerate 4-bit compression with minimal perplexity loss. When this switch is on, the loader reads your per-part choices (`keep`, `fp16`, `int8`, `int4`) for each of the eight anatomical groups plus the shared activation rule, serializes them as a `plan:{json}` specification, and dispatches each module to its matching kernel on the next load. Unquantized modules stay in 16-bit or 32-bit float without corrupting the integer scale buffers of neighboring quantized layers. On `Qwen3-1.7B`, keeping `embeddings` and `lm_head` in `fp16` or `int8 rows` while putting `mlp` and `attention` in `int4` saves nearly 2 GB over full 16-bit while avoiding vocabulary-tail degradation on rare code tokens and proper nouns. Test one group change at a time.

Typical: Turn on when building a custom mixed-precision profile (e.g. `int8` head and embeddings with `int4` MLP blocks).
Source: PyTorch AO Contributors, *torchao Quantization & Mixed-Precision Workflows* (2024), [pytorch/ao repository](https://github.com/pytorch/ao).

### frame.activations-all-quantized-linears

This control sets the activation data type fed into quantized linear layers when the Quantization Composer plan is active on PyTorch.

Every linear layer computes $Y = XW^\top + b$, where $X$ is the incoming activation tensor and $W$ is the quantized weight matrix. Even when $W$ is stored in 4-bit or 8-bit integers, the hardware kernel must multiply $X$ and $W$ in a compatible arithmetic format:

$$Y = \operatorname{dequant}(W_{\text{int}}) \, X_{\text{bf16}} \quad \text{or} \quad Y = s_x s_w (Q_x Q_w^\top)$$

Here $W_q$ is the quantized weight tensor and $x_q$ is the quantized activation; the left path is weight-only quantization (weights unpack on the fly against `bfloat16` or `float32` activations), and the right path quantizes activations $X$ to 8-bit integers (`int8 per-token` or `int8 per-tensor`) before calling an integer GEMM kernel. On Xeon and ARM CPUs, PyTorch's `_weight_int4pack_mm_for_cpu` kernel is 10–30× faster with `bfloat16` activations than with `float32`. Per-tensor dynamic INT8 (`fbgemm`) is fast on x86 but scales the entire prompt matrix with one scalar, which can corrupt outlier tokens on `SmolLM2-1.7B`; `int8 per-token` scales each row independently so token accuracy stays intact.

Typical: `auto` (which picks `bfloat16` for weight-only kernels and exact rows for INT8).
Source: PyTorch AO Contributors, *CPU Weight-Only & Dynamic Quantization Kernels* (2024), [pytorch/ao repository](https://github.com/pytorch/ao).

#### auto

Select the fastest accurate activation path for each target weight format (`bfloat16` for weight-only int4/int8; per-token or fp16 where per-tensor scaling would clip outliers).

#### float32

Keep activations in 32-bit float before quantized linear calls. Useful as a numerical reference, though 10–30× slower on tinygemm int4 CPU paths.

#### bfloat16

Feed 16-bit brain-float activations into weight-only int4 and int8 kernels, matching the fast path of PyTorch's CPU and Metal unpackers.

#### int8 per-token

Quantize each token's activation row independently to INT8 before integer matrix multiplication (`_int_mm`), preserving per-token dynamic range.

#### int8 per-tensor

Quantize the entire activation tensor with a single scale via `fbgemm` dynamic INT8. Fast on x86 AVX512_VNNI, but outlier tokens can compress the rest of the batch.

### frame.attention-projections

This Composer row sets the weight precision for query, key, value, and output projections (`q_proj`, `k_proj`, `v_proj`, `o_proj`) across all transformer blocks.

Attention projections route information between token positions and form roughly 20–30% of a dense small model's parameters. Queries and keys tolerate `int4` well because softmax normalizes their dot products, whereas `v_proj` and `o_proj` write directly into the residual stream. Value vectors carry content. If `int4` dulls multi-step reasoning, step this row up to `int8`.

Typical: `int4` for minimum memory, or `int8` when preserving sharp long-context retrieval.
Source: Dettmers et al., *QLoRA: Efficient Finetuning of Quantized LLMs* (2023), [arXiv:2305.14314](https://arxiv.org/abs/2305.14314).

#### keep

Leave attention projection weights (`q_proj`, `k_proj`, `v_proj`, `o_proj`) in their stored checkpoint precision.

#### fp16

Store attention projection matrices in 16-bit floating point (2 bytes per parameter) for unperturbed head logits.

#### int8

Quantize attention projection matrices to 8-bit integers (1 byte per parameter) with per-row or per-group scales.

#### int4

Quantize attention projections to 4-bit grouped integers (~0.56 bytes per weight with scales).

### frame.mlp-feed-forward

This Composer row sets the weight precision for the dense feed-forward network (`gate_proj`, `up_proj`, `down_proj`, or `fc1`/`fc2`) inside each transformer block.

In modern SwiGLU transformers (`Qwen3`, `Llama-3.2`, `SmolLM2`), the MLP matrices hold 60–70% of all non-embedding parameters. Most bytes live here. Because their intermediate dimension is wide ($4d$ to $\frac{8}{3}d$), quantizing this single row to `int4` delivers the largest memory and bandwidth win in the entire model with minimal accuracy loss.

Typical: `int4` or `int8`—this row dominates total weight bytes and decode speed.
Source: Dettmers et al., *QLoRA: Efficient Finetuning of Quantized LLMs* (2023), [arXiv:2305.14314](https://arxiv.org/abs/2305.14314).

#### keep

Leave MLP feed-forward matrices (`gate_proj`, `up_proj`, `down_proj`) in their stored checkpoint precision without repacking.

#### fp16

Store MLP feed-forward matrices in 16-bit floating point (2 bytes per weight) across every block.

#### int8

Quantize MLP feed-forward matrices to 8-bit integers (1 byte per weight), halving feed-forward memory traffic.

#### int4

Quantize MLP feed-forward matrices to 4-bit grouped integers for maximum bandwidth savings.

### frame.moe-experts

This Composer row sets the weight precision for routed expert feed-forward matrices in Mixture-of-Experts (MoE) checkpoints.

MoE models store many parallel expert MLPs (often 80–90% of total checkpoint bytes) while activating only a few experts per token. Inactive experts still sit in RAM. Compressing routed experts to `int4` fits large total-parameter MoE checkpoints into unified memory while keeping the router gate at full precision.

Typical: `int4` to keep total MoE resident footprint inside unified memory.
Source: Hashmi, *mlx-moe: Mixture-of-Experts on Apple Silicon* (2025), [mlx-moe repository](https://github.com/mu-hashmi/mlx-moe).

#### keep

Leave routed Mixture-of-Experts feed-forward matrices in their stored checkpoint precision without modification.

#### fp16

Store routed Mixture-of-Experts feed-forward matrices in 16-bit floating point (2 bytes per parameter).

#### int8

Quantize routed Mixture-of-Experts feed-forward matrices to 8-bit integers (1 byte per parameter) with scale buffers.

#### int4

Quantize routed Mixture-of-Experts feed-forward matrices to 4-bit grouped integers to fit total expert capacity in RAM.

### frame.output-head-lm-head

This Composer row sets the weight precision for the final vocabulary projection (`lm_head`), which maps the top residual stream to next-token logits.

Every generated token ends with $z = W_{\text{head}} h_L$, where $W_{\text{head}} \in \mathbb{R}^{V \times d}$. With a 151,936-token vocabulary (`Qwen3`), `lm_head` alone holds 150M–300M parameters. Because quantization error here perturbs every logit directly right before sampling, keeping `lm_head` at `int8` or `fp16` while the trunk uses `int4` protects rare words and code tokens. When `tie_word_embeddings` is true in `config.json`, `lm_head` shares storage with token embeddings.

Typical: `int8` or `fp16` to keep final vocabulary logits crisp.
Source: Wolf et al., *Transformers Model Outputs & Tied Weights* (2020), [Transformers generation reference](https://huggingface.co/docs/transformers/main/en/main_classes/text_generation).

#### keep

Keep the final `lm_head` projection in its stored checkpoint precision (or tied to `embed_tokens`).

#### fp16

Store the `lm_head` vocabulary projection in 16-bit floating point for unperturbed next-token logit computation.

#### int8

Quantize `lm_head` to 8-bit integers, halving head bandwidth with minimal logit drift.

#### int4

Quantize `lm_head` to 4-bit grouped integers; saves memory on 150k-vocabulary models but roughens tail logits.

### frame.vision-audio-towers

This Composer row sets the weight precision for image and audio encoder towers (`vision_tower`, `audio_tower`, multimodal projectors) in multimodal checkpoints.

Vision encoders such as SigLIP or ViT run once per image during prefill rather than on every generated token, and they represent fine spatial gradients across image patches. Prefill cost is one-shot. Keeping vision and audio towers at `fp16` or `int8` avoids patch-level visual artifacts while costing almost nothing during text decoding.

Typical: `keep` or `fp16` so visual and audio feature extraction stays sharp.
Source: Marafioti et al., *SmolVLM: Redefining Small and Efficient Multimodal Models* (2025), [SmolVLM model card](https://huggingface.co/HuggingFaceTB/SmolVLM-256M-Instruct).

#### keep

Leave vision and audio encoder tower weights in their stored checkpoint precision without quantization.

#### fp16

Store vision and audio encoder tower weights in 16-bit floating point to preserve fine patch features.

#### int8

Quantize vision and audio encoder linear layers to 8-bit integers for reduced prefill footprint.

#### int4

Quantize vision and audio encoder linear layers to 4-bit grouped integers when memory is constrained.

### frame.other-linear-ssm-adapters

This Composer row sets the weight precision for linear modules outside standard attention and MLPs, such as Mamba/SSM projections (`in_proj`, `x_proj`, `dt_proj`) or recurrent gates.

Hybrid state-space checkpoints (`Falcon-H1`, `LFM2`, `Zamba2`) interleave recurrent or convolutional mixers with attention blocks. State errors compound over time. Time-step projections (`dt_proj`) and state transitions accumulate across the entire sequence rather than getting re-normalized by softmax, so `int8` or `fp16` is much safer here than `int4`.

Typical: `int8` or `keep` for recurrent/SSM state projections.
Source: PyTorch AO Contributors, *torchao Quantization Workflows* (2024), [pytorch/ao repository](https://github.com/pytorch/ao).

#### keep

Leave non-standard linear layers and state-space model projections in their stored checkpoint precision.

#### fp16

Store non-standard linear layers and state-space projections in 16-bit floating point (2 bytes per parameter).

#### int8

Quantize non-standard linear layers and state-space projections to 8-bit integers (1 byte per parameter).

#### int4

Quantize non-standard linear layers and state-space projections to 4-bit grouped integers when memory is tight.

### frame.token-embeddings

This Composer row sets the storage format for the input token embedding lookup table (`embed_tokens` or `wte`).

During forward passes, an embedding table is a pure row lookup ($x_t = E[\text{id}_t]$) unless it is tied to `lm_head`. Lookups do zero matrix math. On sub-1B models with 128k–152k vocabularies, `embed_tokens` can account for 30–45% of the entire checkpoint (`622 MB` in FP16 on `Qwen3-0.6B`). Compressing `embed_tokens` to `int8 rows` stores one FP16 scale per token vector and cuts that table in half (`311 MB`) with virtually zero impact on perplexity.

Typical: `int8 rows` or `fp16` on large-vocabulary small models.
Source: Optimum-Quanto Contributors, *Quantized Embeddings & Linear Layers* (2024), [optimum-quanto repository](https://github.com/huggingface/optimum-quanto).

#### keep

Keep the input token embedding lookup table in its stored checkpoint precision and layout.

#### fp16

Store token embedding vectors in 16-bit IEEE half precision (2 bytes per coordinate).

#### bf16

Store token embedding vectors in 16-bit brain float (2 bytes per coordinate).

#### int8 rows

Quantize each token's embedding row to INT8 with a per-row scale (`QEmbedding`), halving embedding RAM.

### frame.per-layer-embeddings

This Composer row sets the storage format for per-layer token lookup tables (`per_layer_model_projection`, PLE) used by architectures such as Gemma-3n.

Checkpoints with Per-Layer Embeddings attach a dedicated vocabulary lookup table to every transformer layer to inject token-specific capacity without widening the main residual stream. Layer count multiplies the cost. Quantizing these tables to `int8 rows` or `fp16` reclaims hundreds of megabytes on MatFormer-style checkpoints without touching attention weights.

Typical: `int8 rows` or `fp16` when loading checkpoints with per-layer embedding tables.
Source: Wolf et al., *Transformers Model Architectures* (2024), [Transformers generation reference](https://huggingface.co/docs/transformers/main/en/main_classes/text_generation).

#### keep

Keep per-layer embedding lookup tables in their stored checkpoint precision across all layers.

#### fp16

Store per-layer embedding lookup tables in 16-bit IEEE half precision (2 bytes per coordinate).

#### bf16

Store per-layer embedding lookup tables in 16-bit brain float (2 bytes per coordinate).

#### int8 rows

Quantize each row of the per-layer embedding tables to INT8 with per-row scales.

### frame.inspect-checkpoint-modules-no-download

This action fetches only the safetensors JSON header via HTTP Range requests to break down the checkpoint's parameter count and byte size by anatomical group without downloading the weights.

Every `.safetensors` file starts with an 8-byte unsigned integer giving the byte length of its JSON header, followed immediately by tensor names, shapes, and dtypes. Headers take kilobytes, not gigabytes. Reading the first 64–256 KB over the network reveals the exact parameter budget of `attention`, `mlp`, `embeddings`, and `lm_head` in under a second. Use it before downloading a multi-gigabyte repo to see what a mixed-precision plan will save.

Typical: Click before downloading an unfamiliar checkpoint to inspect its exact module layout and byte breakdown.
Source: Hugging Face Contributors, *Safetensors Format & Hub API* (2024), [Hugging Face Hub API](https://huggingface.co/docs/huggingface_hub/main/en/package_reference/hf_api).

### frame.quantize

The Quantize drawer converts a checkpoint into a new saved safetensors copy under the chosen quantization scheme or exports the currently loaded mixed-precision model, optionally uploading it to the Hugging Face Hub.

Whereas On-Load Quantization repacks weights in RAM each time you load, saving a quantized copy writes the compressed weight codes and scale buffers directly to disk (`bistro_quant.json` + `.safetensors` or MLX quantized shards). Subsequent loads skip the quantization pass and map the compressed tensors straight into memory. Original checkpoint files are never overwritten.

Typical: Test a quantization scheme in chat first, then export a permanent safetensors copy once quality is verified.
Source: Apple MLX Contributors, *mlx_lm.convert Quantization Pipeline* (2024), [mlx-lm convert.py](https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/convert.py).

### frame.rope-context-scaling

RoPE context scaling stretches a model's rotary position embeddings ($\theta_i = b^{-2i/d}$) so it can attend across sequence lengths longer than its pretraining window.

Rotary Position Embeddings encode relative token distance $m - n$ by rotating query and key pairs at frequencies $\theta_i$. When position $m$ exceeds the trained window $L_0$, unseen rotation angles break attention scores. Scaling modifies the effective position or frequency spectrum by factor $s = L / L_0$:

$$\theta'_i = \frac{\theta_i}{s} \quad (\text{linear}), \qquad b' = b \cdot s^{\frac{d}{d-2}} \quad (\text{NTK / dynamic})$$

Here $b$ is the rotary base (`rope_theta`), $d$ is head dimension, and $s$ is the RoPE factor. Linear interpolation compresses all positions uniformly (`Chen et al., 2023`), which blurs local token resolution unless fine-tuned; `dynamic` NTK shifts the base frequency so high-frequency local features stay sharp; `yarn` (`Peng et al., 2023`) partitions frequencies by wavelength and rescales attention temperature. Keep `none` inside the model's trained context window.

Typical: `none` within trained context; `dynamic` or `yarn` with factor $2.0$–$4.0$ when extending beyond the model's nominal window.
Source: Chen et al., *Extending Context Window of Large Language Models via Positional Interpolation* (2023), [arXiv:2306.15595](https://arxiv.org/abs/2306.15595).

#### none

Use the checkpoint's unmodified rotary position embeddings (`rope_scaling` from `config.json` if present, otherwise standard RoPE).

#### linear

Divide token position indices by factor $s$ (`Position Interpolation`), mapping a $s \times L_0$ sequence back into $[0, L_0]$.

#### dynamic

Apply Dynamic NTK scaling, adjusting the RoPE base frequency $b$ on the fly once sequence length exceeds the trained context window.

#### yarn

Apply YaRN (Yet another RoPE extensioN), blending frequency interpolation across wavelength bands with attention-logit temperature scaling.

### frame.rope-factor

Alias: frame.rope-context-scaling

### frame.gguf-file

This selector picks which `.gguf` quantization variant (`Q4_K_M`, `Q8_0`, `IQ4_XS`, `F16`) to load when a repository or folder contains multiple GGUF files.

A single GGUF repository on the Hub often hosts a dozen bit-widths of the same checkpoint. Bit-width sets the speed. On an M1 Max (`BENCHMARKS.md`), `Qwen3-1.7B` in `Q4_K_M` uses 1,100 MB and decodes at 107.6 tok/s on `llama.cpp · Metal`, whereas `Q8_0` uses 1,890 MB at 78.4 tok/s. Leave on `(auto)` to pick a balanced `Q4_K_M` / `Q4_0` build automatically, or choose a specific file to compare quantization tiers.

Typical: `(auto)` or a `Q4_K_M` / `Q8_0` file for `llama.cpp · Metal`.
Source: Gerganov & llama.cpp Contributors, *llama-server & GGUF Specification* (2024), [llama.cpp server documentation](https://github.com/ggml-org/llama.cpp/tree/master/tools/server).

### frame.remote-code

This switch sets `trust_remote_code` when loading a Hugging Face checkpoint, permitting custom Python modeling and tokenizer files bundled inside the repository to execute.

Standard architectures (`qwen3`, `llama`, `gemma3`, `smollm3`) run entirely on built-in `transformers` and `mlx-lm` classes and do not need remote code. Built-in code is safer. Research checkpoints with novel layers (`Hymba`, `DiffLlama`, `Micro-Mamba`, `Zarya`) ship their own `modeling_*.py` files in the repo. Because executing repository Python has the same machine privileges as your user account, enable it only for repositories whose code you trust.

Typical: Off for built-in architectures; turn on only for verified custom research checkpoints.
Source: Wolf et al., *Transformers Custom Models & trust_remote_code* (2024), [Transformers generation strategies](https://huggingface.co/docs/transformers/generation_strategies).

### frame.search

Hub & library search queries Hugging Face repository metadata alongside your local model inventory, filtering by format, task, parameter count, and download size without downloading weights.

Typing a query or clicking Search calls the Hub metadata API and enriches top matches with safetensors header inspections so you can see parameter count, stored quantization, and whether the checkpoint fits your Mac's unified memory before transferring a single weight shard. Entering a `/path` or `~/path` registers a local folder directly.

Typical: Filter by `MLX` or `Safetensors` and `Max parameters (B)` $\le 4$ to find models that run fast on your machine.
Source: Hugging Face Contributors, *HfApi Model & Dataset Search* (2024), [Hugging Face Hub API](https://huggingface.co/docs/huggingface_hub/main/en/package_reference/hf_api).

### frame.search-metadata

Alias: frame.search

### frame.results

Alias: frame.search

### frame.result

Alias: frame.search

### frame.kind

This filter selects whether Hub search and registration query the `Models`, `Adapters`, or `Datasets` catalog.

Hugging Face hosts models and datasets in separate namespaces, while PEFT LoRA adapters live inside model repositories carrying `adapter_config.json` metadata. Catalogs stay separate. Registering a model or adapter adds it to the model chooser; registering a dataset bookmarks it for ATELIER, SAE, MANIFOLDS, and SALON.

Typical: `model` when browsing checkpoints to load; `dataset` when bookmarking training or evaluation corpora.
Source: Hugging Face Contributors, *HfApi Repository Types* (2024), [Hugging Face Hub API](https://huggingface.co/docs/huggingface_hub/main/en/package_reference/hf_api).

#### model

Search and register full base or instruction-tuned language and multimodal model checkpoints.

#### adapter

Search for PEFT and LoRA adapter repositories that attach onto a parent base checkpoint.

#### dataset

Search and bookmark training or evaluation datasets from the Hugging Face Datasets catalog.

### frame.task

Alias: frame.kind

### frame.author

Alias: frame.kind

### frame.format

This filter restricts search results to checkpoints stored in `MLX`, `GGUF`, or standard `Safetensors` layout.

Format determines which backends can load a repository directly without conversion: MLX-quantized repos load in 0.5 s on Apple Silicon via `mlx-lm`, `.gguf` files run on `llama.cpp · Metal`, and standard PyTorch `.safetensors` checkpoints work on both MLX (with on-the-fly quantization) and PyTorch (`MPS` / `CPU`).

Typical: `all` to see every match, or `mlx` / `safetensors` for Apple Silicon workflows.
Source: Hugging Face Contributors, *Hub Model Library & Format Filters* (2024), [Hugging Face Hub API](https://huggingface.co/docs/huggingface_hub/main/en/package_reference/hf_api).

#### all

Include repositories across all supported checkpoint and dataset formats (`safetensors`, `mlx`, and `gguf`).

#### mlx

Show repositories pre-converted or quantized specifically for Apple's MLX framework on Apple Silicon.

#### gguf

Show repositories containing `.gguf` single-file quantized checkpoints built for the `llama.cpp` engine.

#### safetensors

Show repositories storing standard Hugging Face `.safetensors` weight shards for PyTorch and MLX.

#### JSONL

Filter dataset repositories or local exports stored in line-delimited JSON (`JSONL`) format.

#### CSV

Filter dataset repositories or local tabular files stored as comma-separated values (`CSV`) on disk.

### frame.min-parameters-b

This filter keeps Hub results whose parameter count (in billions, $10^9$) falls inside the window you set.

The count sets how much memory the weights take at a given precision: about $N \cdot b / 8$ bytes for $N$ parameters stored at $b$ bits. An 8B model is about 16 GB in bf16, 8 GB at 8-bit and 4 to 5 GB at 4-bit. For a mixture-of-experts model the count is the total over all experts, while speed follows the parameters active per token, which the model's details list. The window only narrows the search; a model it hides can still be opened, and its fit note says how it would load on this machine.

Typical: leave the window open, or bracket the sizes your machine holds at the precision you plan to run.
Source: Hugging Face Contributors, *Hub Safetensors Metadata & Parameter Counts* (2024), [Hugging Face Hub API](https://huggingface.co/docs/huggingface_hub/main/en/package_reference/hf_api).

### frame.max-parameters-b

Alias: frame.min-parameters-b

### frame.max-download-gb

This filter hides Hub repositories whose files add up to more than the size you set, in GiB of download.

It measures disk transfer: every file in the repository, from the sizes the Hub reports. A repository that stores several quantizations, or both safetensors and GGUF, can be several times larger than the one variant you would load, and memory while running depends on the format you load, not on this total. While the filter is set, repositories whose file sizes the Hub does not report are left out. At 0 there is no limit.

Typical: 0 (no limit); set it when disk space or connection speed matters more than the choice of model.
Source: Hugging Face Contributors, *Hub file metadata* (2024), [Hugging Face Hub API](https://huggingface.co/docs/huggingface_hub/main/en/package_reference/hf_api).

### frame.library-framework

This filter narrows Hub search results by publishing library (`transformers`, `mlx`, `peft`, `gguf`), architecture family (`qwen3`, `llama`, `gemma3`), or quantization tag.

Repository tags on the Hub record which framework exported the weights and which architecture class `config.json` declares. Tags prune the search early. Filtering by `mlx` or `qwen3` cuts out unrelated model families before safetensors header inspection runs, saving network round-trips when comparing checkpoints from one release family.

Typical: Leave blank for all libraries, or filter by `mlx` / `transformers` and a target family such as `qwen3`.
Source: Hugging Face Contributors, *Hub Model Search Filters* (2024), [Hugging Face Hub API](https://huggingface.co/docs/huggingface_hub/main/en/package_reference/hf_api).

### frame.model-family

Alias: frame.library-framework

### frame.quantization

Alias: frame.library-framework

### frame.relation

This filter restricts Hub search results to repositories with a specific lineage relation (`base`, `fine-tune`, `adapter`, `quantized`, `merge`) or a specific parent `base_model`.

Model cards on the Hub record lineage links in YAML metadata. Lineage links track provenance. Filtering by `base_model` surfaces every community quantization, LoRA adapter, and instruction fine-tune derived from a specific foundation checkpoint such as `Qwen/Qwen3-1.7B-Base` so you can compare derivatives against their exact parent.

Typical: Set `base_model` to your active checkpoint when hunting for compatible LoRA adapters or GGUF quantizations.
Source: Hugging Face Contributors, *Model Card Lineage & Relation Metadata* (2024), [Hugging Face Hub API](https://huggingface.co/docs/huggingface_hub/main/en/package_reference/hf_api).

#### 

Include all matching repositories regardless of their declared model-card lineage or parent relation tag.

#### base

Show foundation checkpoints pretrained from scratch rather than derived from another repository.

#### fine-tune

Show checkpoints produced by supervised or preference fine-tuning on top of a parent base model.

#### adapter

Show parameter-efficient adapter repositories (such as LoRA or DoRA) linked to a base model.

#### quantized

Show repositories containing compressed integer or floating-point quantized derivatives of a base model.

#### merge

Show checkpoints created by merging or interpolating weights from multiple parent models.

### frame.base-model

Alias: frame.relation

### frame.languages

These metadata filters narrow Hub search results by human language code (`en`, `zh`, `fr`, `multilingual`), linked training dataset, or free-form repository tags.

Filtering by ISO language code or dataset tag helps locate domain-specific small models, bilingual corpora, or multilingual tokenizers before you inspect their weight headers. Tags cut noise fast. Combine a language tag with a parameter ceiling ($\le 2\text{B}$) when scouting compact regional checkpoints or translation specialists.

Typical: Leave blank for general search, or enter ISO language codes (`en`, `ru`, `zh`) and task tags.
Source: Hugging Face Contributors, *Hub Metadata Tags & Filters* (2024), [Hugging Face Hub API](https://huggingface.co/docs/huggingface_hub/main/en/package_reference/hf_api).

### frame.dataset-association

Alias: frame.languages

### frame.additional-tags

Alias: frame.languages

### frame.dataset

Alias: frame.languages

### frame.tags

Alias: frame.languages

### frame.family

Alias: frame.library-framework

### frame.library

Alias: frame.library-framework

### frame.sort

This control orders Hub search results by total downloads, current trending score, most recent commit, or community likes.

Sorting by `Downloads` surfaces widely tested base and instruct checkpoints (`Qwen3`, `SmolLM2`, `Gemma-3`, `Llama-3.2`). Popularity favors older models. Switching to `Trending` or `Updated` surfaces newly released research checkpoints, fresh community quantizations, and recent LoRA adapters from the past week.

Typical: `downloads` for reliable baselines; `trending_score` or `last_modified` when scouting new releases.
Source: Hugging Face Contributors, *Hub Search Sorting Parameters* (2024), [Hugging Face Hub API](https://huggingface.co/docs/huggingface_hub/main/en/package_reference/hf_api).

#### downloads

Rank matching repositories from highest to lowest total all-time download count on the Hub.

#### likes

Rank matching repositories from highest to lowest total community stars and likes on the Hub.

#### last_modified

Rank matching repositories by their most recent Git commit timestamp on the Hugging Face Hub.

#### trending_score

Rank matching repositories by recent seven-day download and community like velocity on the Hub.

### frame.find-models-on-this-mac

Local folder registration links an existing checkpoint or dataset directory on your Mac or external drive into the library without copying its bytes.

Clicking `Folder…` or `File…` opens the macOS `NSOpenPanel` picker, inspects the chosen directory's `config.json` and `.safetensors` / `.gguf` headers, and records a library reference pointing to that path in place. Files stay where they are. Use it when your weights live on an external Thunderbolt SSD (`/Volumes/...`) or an existing cache.

Typical: Point directly to existing model folders on your internal or external SSD.
Source: Apple Inc., *AppKit NSOpenPanel Documentation* (2024), [Apple NSOpenPanel reference](https://developer.apple.com/documentation/appkit/nsopenpanel).

### frame.find-models-on-this-computer

Alias: frame.find-models-on-this-mac

### frame.local-folders

Alias: frame.find-models-on-this-mac

### frame.register-folder

Alias: frame.find-models-on-this-mac

### frame.add-local-folder

Alias: frame.find-models-on-this-mac

### frame.add-model-folder

Alias: frame.find-models-on-this-mac

### frame.open-data-folder

Alias: frame.find-models-on-this-mac

### frame.keep-original

When converting a Hub checkpoint to MLX format on disk, this toggle decides whether to keep the downloaded PyTorch source shards after the MLX copy is verified.

Unchecking it deletes the intermediate PyTorch download once the converted MLX safetensors shards pass verification, avoiding duplicate multi-gigabyte copies of the same model on disk. Disk space stays clean. Keep it checked if you also plan to load the PyTorch checkpoint for SAE, MANIFOLDS, NLA, or Torch ATELIER runs.

Typical: Keep on when using both MLX and PyTorch modules; turn off when using MLX exclusively.
Source: Apple MLX Contributors, *mlx_lm.convert Workflow* (2024), [mlx-lm convert.py](https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/convert.py).

### frame.keep-original-checkpoint

Alias: frame.keep-original

### frame.convert-to-mlx

Alias: frame.keep-original

### frame.delete-original-checkpoint

Alias: frame.keep-original

### frame.training-dataset

This exporter packages your recorded BISTRO conversations into a clean JSONL dataset (`SFT` turns or `CPT` plain text) and registers it in your library for ATELIER training.

Every chat turn, tool call, and regeneration you run in the workspace is already structured supervision. Nothing needs reformatting by hand. Choosing `SFT` writes structured role messages (`messages` with optional chat-template rendering), whereas `CPT` writes raw document continuations that appear immediately in ATELIER's dataset picker.

Typical: Curate a multi-turn session in BISTRO, export as `SFT`, and open in ATELIER.
Source: von Werra et al., *TRL Dataset Formats* (2024), [TRL dataset formats](https://huggingface.co/docs/trl/en/dataset_formats).

#### SFT

Export conversations as structured multi-turn chat records (`messages`) ready for supervised fine-tuning in ATELIER.

#### CPT

Export conversations as plain-text document continuations ready for continued pretraining in ATELIER.

#### Model native

Format exported turns using the active checkpoint's own `tokenizer_config.json` Jinja chat template.

#### ChatML · Qwen / Hermes

Format exported turns with `<|im_start|>role` and `<|im_end|>` delimiters used by Qwen, SmolLM2, and Hermes models.

#### Llama 3 · header tokens

Format exported turns with `<|begin_of_text|>`, `<|start_header_id|>`, and `<|eot_id|>` markers used by Llama-3 checkpoints.

#### Gemma · turns

Format exported turns with `<start_of_turn>user` and `<start_of_turn>model` markers used by Gemma checkpoints.

#### Mistral · instruction

Format exported turns with `[INST]` and `[/INST]` instruction brackets used by Mistral checkpoints.

### frame.conversation-dataset

Alias: frame.training-dataset

### frame.method

Alias: frame.training-dataset

### frame.chat-template

Alias: frame.training-dataset

### frame.destination-folder

Alias: frame.training-dataset

### frame.create-dataset-add-to-library

Alias: frame.training-dataset

### frame.hf-token

Your Hugging Face access token authenticates requests to gated checkpoints (such as Llama or Gemma), private repositories, and Hub uploads from ATELIER or Quantize.

Public models and datasets download without a token. Entering a read token grants access to gated models whose license you have accepted on huggingface.co; a write token enables pushing trained LoRA adapters, quantized models, and private Course backups to your namespace. You can also sign in via PKCE OAuth.

Typical: Sign in via OAuth or paste a fine-grained token when accessing gated repos or pushing adapters.
Source: Hugging Face Contributors, *Hub OAuth & Access Tokens* (2024), [Hugging Face OAuth documentation](https://huggingface.co/docs/hub/oauth).

### frame.save-hf-token

Alias: frame.hf-token

### frame.sign-in-with-hugging-face

Alias: frame.hf-token

### frame.clear-hf

Alias: frame.hf-token

### frame.sign-in-with-browser

Alias: frame.hf-token

### frame.sign-out

Alias: frame.hf-token

### frame.oauth-client-id

Alias: frame.hf-token

### frame.provider-key

An OpenRouter API key enables optional cloud judge, auto-interpretation, and comparison calls when you explicitly choose a remote model endpoint.

Every core workflow in Small LM Bistro (inference, training, SAEs, manifolds, NLAs, and benchmarks) runs 100% locally on your Mac. Local runs need no key. The OpenRouter key is used only when you explicitly request an external cloud model for SAE feature auto-labeling or side-by-side comparison, via direct key entry or OAuth PKCE sign-in.

Typical: Leave blank for purely local work; add only if using external cloud auto-labeling.
Source: OpenRouter Contributors, *OpenRouter OAuth PKCE & API Reference* (2024), [OpenRouter OAuth guide](https://openrouter.ai/docs/guides/overview/auth/oauth).

### frame.save-key

Alias: frame.provider-key

### frame.sign-in-with-openrouter

Alias: frame.provider-key

### frame.clear-openrouter

Alias: frame.provider-key

### frame.model-larger-than-memory

Alias: manager.oversize-loads

### frame.if-a-model-is-larger-than-available-memory

Alias: manager.oversize-loads

### frame.hub-offline-load-only-what-is-already-on-this-mac

Offline mode sets `local_files_only=True` across all Hugging Face Hub and Datasets calls, blocking outbound network requests and resolving solely against local disk caches.

Turning this on guarantees that every model load, tokenizer lookup, dataset read, and benchmark run operates strictly from files already present on your machine. No sockets open. If a requested repository is not cached locally, the loader fails immediately with a clear local-miss message instead of waiting on a network request.

Typical: Off when browsing the Hub; turn on for air-gapped work or reproducible offline runs.
Source: Hugging Face Contributors, *Manage huggingface_hub Cache & Offline Mode* (2024), [Hugging Face cache management](https://huggingface.co/docs/huggingface_hub/guides/manage-cache).

### frame.hub-offline-local-files-only

Alias: frame.hub-offline-load-only-what-is-already-on-this-mac

### frame.remove-from-the-menu-the-files-stay

This action removes the selected bookmark from the Menu chooser without deleting any checkpoint or dataset files on disk.

Use it to declutter the Menu dropdown after testing a checkpoint you no longer need in quick rotation. Files remain on disk. Your underlying weights in the library or Hub cache stay untouched and can be re-added at any time. To delete weight files and reclaim disk space, use the Library or Storage tab in MANAGER.

Typical: Click Forget to tidy the Menu while keeping the downloaded files on disk.
Source: Hugging Face Contributors, *Local Cache & Inventory Management* (2024), [Hugging Face cache management](https://huggingface.co/docs/huggingface_hub/guides/manage-cache).

### frame.forget

Alias: frame.remove-from-the-menu-the-files-stay

### frame.course

A Course is a persistent research notebook on disk that binds your selected model, dial settings, chat transcripts, training runs, SAE features, and evaluation tables into one reproducible folder.

Interactive machine learning research usually scatters state across terminal history, temporary checkpoints, and forgotten slider positions. A Course fixes that provenance gap by storing a structured manifest (`course.json`), an append-only timeline of artifacts and run receipts (`activities.jsonl`), and full-text plus dense embedding search indexes inside a dedicated directory on disk. Switching Courses restores the exact model reference, adapter path, and module dials you were investigating, while `Record step` snapshots the current module's configuration and output into the timeline. Because every receipt records the model revision, quantization scheme, random seed, and metric output, you can compare an SFT adapter trained on Tuesday against an SAE feature steerer built on Friday without guessing which settings produced which result. You can also export a Course folder to share a complete study with a collaborator or back it up to a private Hugging Face dataset repository. Keep one Course per hypothesis or model family so experiments stay clean, self-contained, and auditable across months of iteration. Nothing gets lost between sessions.

Typical: Create one Course per research question or model family and record steps after meaningful runs.
Source: SQLite Consortium, *SQLite FTS5 Full-Text Search Extension* (2024), [SQLite FTS5 reference](https://www.sqlite.org/fts5.html).

#### 

Work in an untitled scratch session without appending activity to a saved Course folder on disk.

### frame.new-course-name

Alias: frame.course

### frame.create-course

Alias: frame.course

### frame.new-course

Alias: frame.course

### frame.record-step

Alias: frame.course

### frame.export-course

Alias: frame.course

### frame.import-course

Alias: frame.course

### frame.import-course-folder-or-json

Alias: frame.course

### frame.course-folder

This path sets the parent directory on disk where your Course folders, timelines, and search indexes are stored.

Each Course lives in its own human-readable subfolder containing `course.json` manifests, JSONL activity traces, and SQLite FTS5 indexes. Plain files make backups easy. You can track the folder with Git, mirror it to an external SSD, or inspect its receipts directly in Finder.

Typical: Keep the default workspace `courses/` folder or point to a synced project directory.
Source: Apple Inc., *AppKit NSOpenPanel Documentation* (2024), [Apple NSOpenPanel reference](https://developer.apple.com/documentation/appkit/nsopenpanel).

### frame.open-course-folder

Alias: frame.course-folder

### frame.open-folder

Alias: frame.course-folder

### frame.save-course

Saving a Course writes the current module dials, active model reference, and timeline entries to `course.json` on disk; auto-save writes after every completed activity.

When `Save after each activity` is enabled, every finished chat turn, training run, SAE evaluation, or benchmark table automatically commits a receipt into the active Course folder. Provenance stays up to date. No experimental state is lost if you switch models or close the window.

Typical: Keep automatic saving enabled while iterating inside an active Course.
Source: SQLite Consortium, *SQLite FTS5 Full-Text Search Extension* (2024), [SQLite FTS5 reference](https://www.sqlite.org/fts5.html).

### frame.save-after-each-activity

Alias: frame.save-course

### frame.save-automatically

Alias: frame.save-course

### frame.record-activities

This switch controls whether interactive chat turns, steering edits, training jobs, and evaluations are appended to the active Course timeline as you work.

Pausing recording in the current window lets you run throwaway tests, sanity checks, or scratch prompts without cluttering your Course timeline or FTS5 search index. Scratch runs stay ephemeral. Your Course's saved model and Recipe remain active while recording is paused, and you can resume recording at any moment.

Typical: Leave on during structured experiments; pause temporarily for scratch checks.
Source: SQLite Consortium, *SQLite FTS5 Full-Text Search Extension* (2024), [SQLite FTS5 reference](https://www.sqlite.org/fts5.html).

### frame.record-courses-on-this-mac-only

Alias: frame.record-activities

### frame.pause-in-this-window

Alias: frame.record-activities

### frame.original-course-json

Course import loads an existing `course.json` manifest or exported Course archive from disk and registers its timeline and recipes in your local workspace.

Importing lets you share a complete study (including exact dial presets, steering configurations, and evaluation receipts) between machines or restore a Course from backup without overwriting existing Courses in your workspace folder. Existing folders stay safe. The imported timeline is indexed immediately for FTS5 search.

Typical: Select a `course.json` file or Course folder to restore or inspect a shared study.
Source: Apple Inc., *AppKit NSOpenPanel Documentation* (2024), [Apple NSOpenPanel reference](https://developer.apple.com/documentation/appkit/nsopenpanel).

### frame.import-into-a-course

Alias: frame.original-course-json

### frame.recipe

A Recipe is a named snapshot of every control dial in the current module, letting you switch between validated hyperparameter configurations in one click.

Deep learning experiments fail silently when a single coupled hyperparameter (such as LoRA rank $r$, learning rate $\eta$, and warmup share, or sampling temperature $T$ and min-$p$) drifts between runs. Applying a Recipe sets only the current module's controls, or all modules when saved globally, without overwriting your Course timeline or unloading your resident model unless you ask it to. Built-in presets apply published literature settings: `Qwen3` thinking mode uses $T = 0.6$, $\text{top-}p = 0.95$, $\text{top-}k = 20$ because greedy decoding traps reasoning models in repetition loops, whereas `Precise · greedy` sets $T = 0$ for deterministic A/B steering comparisons and benchmark checks. In ATELIER and SAE, presets pair rank or dictionary width with matching learning rates and warmup fractions so you start from a known working point. Clicking `Save as` records your own dial state as a reusable JSON preset on disk. Human memory of slider positions is unreliable.

Typical: Start from a built-in preset, tune one dial at a time, and save winning combinations as a named Recipe.
Source: Qwen Team, *Qwen3 Model Card & Sampling Best Practices* (2025), [Qwen/Qwen3-0.6B model card](https://huggingface.co/Qwen/Qwen3-0.6B).

#### Defaults

Restore every control dial in the active module to its factory default setting.

#### Balanced chat

Set sampling for general assistant dialogue (`temperature = 0.7`, `top_p = 0.9`, `min_p = 0.05`, moderate token cap).

#### Creative writing

Widen sampling diversity (`temperature = 0.9`, `top_p = 0.95`, `min_p = 0.03`) for open-ended prose and verse generation.

#### Precise · greedy

Disable stochastic sampling (`do_sample = False`, `temperature = 0`) for deterministic coding, math verification, and steering A/B tests.

#### Reasoning · long

Raise the generation token cap and apply the Qwen3 thinking sampler (`temperature = 0.6`, `top_p = 0.95`, `top_k = 20`) for multi-step chain-of-thought traces.

#### bistro:qwen3-thinking

Set BISTRO sampling to the Qwen3 thinking recipe (`temperature = 0.6`, `top_p = 0.95`, `top_k = 20`, thinking enabled).

#### bistro:qwen3-fast

Set BISTRO sampling to the Qwen3 non-thinking fast chat recipe (`temperature = 0.7`, `top_p = 0.8`, `top_k = 20`, thinking disabled).

#### bistro:deterministic

Set BISTRO to deterministic greedy decoding (`do_sample = False`, `temperature = 0`) for reproducible comparisons.

#### atelier:sft-lora-quick

Configure ATELIER for a fast supervised LoRA baseline (`method = sft`, `lora_r = 16`, `lora_alpha = 32`, `learning_rate = 2e-4`, `cosine` schedule).

#### sae:topk-quick

Configure SAE training for a fast TopK dictionary run (`arch = topk`, $k = 32$, expansion $8\times$, AuxK revival).

### frame.apply

Alias: frame.recipe

### frame.save-as

Alias: frame.recipe

### frame.save-recipe-as

Alias: frame.recipe

### frame.save-recipe

Alias: frame.recipe

### frame.allow-private-hub-backups

This privacy gate must be explicitly enabled before a Course or conversation trace can be uploaded to a private Hugging Face dataset repository.

By default, every Course timeline, prompt, steering vector, and evaluation trace remains strictly on your local filesystem. Turning this gate on enables the `Back up` action, which serializes the active Course or exported trace in the selected format (`JSONL`, `Embeddings`, or `Both`) and uploads it to a private dataset repository under your authenticated Hugging Face account (`private=True`). If the destination repository does not exist yet, the client creates it with private visibility before uploading a single file, and refuses to push if an existing target repo is public. Even with this switch on, nothing uploads automatically in the background unless you set a positive minute interval or click `Back up saved course now`. Always verify the target `owner/repo` name, confirm your Hugging Face token has write scope for that namespace, and inspect the returned commit hash receipt after backing up. Local data stays local until you say otherwise.

Typical: Keep off for local-only work; enable only when backing up a Course to your private Hub namespace.
Source: Hugging Face Contributors, *HfApi Private Repository & Upload Controls* (2024), [Hugging Face Hub API](https://huggingface.co/docs/huggingface_hub/main/en/package_reference/hf_api).

### frame.back-up-this-course

Alias: frame.allow-private-hub-backups

### frame.back-up-saved-course-now

Alias: frame.allow-private-hub-backups

### frame.backup-hub-repo

Alias: frame.allow-private-hub-backups

### frame.push-backup

Alias: frame.allow-private-hub-backups

### frame.every-minutes

This interval sets the minimum number of minutes between automatic private Hub backups when periodic Course backup is enabled ($0$ disables periodic uploads).

Setting a positive interval commits new Course timeline entries to your configured private dataset repository at most once every $N$ minutes while you work. Zero means manual only. Leave at $0$ to trigger backups only when you click `Back up saved course now`.

Typical: `0` for manual backups only, or `30`–`60` minutes during long experiments.
Source: Hugging Face Contributors, *HfApi Commit & Upload Operations* (2024), [Hugging Face Hub API](https://huggingface.co/docs/huggingface_hub/main/en/package_reference/hf_api).

### frame.trace-backup-format

This selector chooses whether Course backups upload the raw `JSONL` activity traces, the dense vector `Embeddings` index, or `Both`.

Uploading `JSONL` preserves every readable prompt, response, and run receipt in a compact text file. Text logs are tiny. Including `Embeddings` also uploads the precomputed vector index so another machine can run semantic search immediately without recomputing embeddings from scratch.

Typical: `JSONL` for compact text backups; `Both` when syncing semantic search indexes across machines.
Source: Hugging Face Contributors, *Dataset Repository File Formats* (2024), [Hugging Face Hub API](https://huggingface.co/docs/huggingface_hub/main/en/package_reference/hf_api).

#### JSONL

Upload only the line-delimited JSON activity logs and Course manifest to your private repository.

#### Embeddings

Upload only the dense vector embedding index for the Course to your private repository.

#### Both

Upload both the JSONL activity logs and the precomputed vector embedding index.

### frame.trace-format

Alias: frame.trace-backup-format

### frame.private-dataset

This field names the private Hugging Face dataset repository (`owner/repo`) that receives your Course backups.

The backup uploader creates the dataset repository with `private=True` if it does not yet exist, checks repository visibility, and verifies that your signed-in account owns the namespace before transferring any Course files. Public repositories are rejected to protect private transcripts.

Typical: Use a dedicated private repo such as `your-username/bistro-courses-private`.
Source: Hugging Face Contributors, *HfApi Private Dataset Repositories* (2024), [Hugging Face Hub API](https://huggingface.co/docs/huggingface_hub/main/en/package_reference/hf_api).

### frame.include-training-checkpoints-pro

When enabled, Course backups also upload saved LoRA adapters and intermediate training checkpoints alongside the lightweight JSONL logs.

JSONL traces are kilobytes; training checkpoints and optimizer states range from tens of megabytes to several gigabytes. Weights dominate upload size. Enable this only when you want full weight artifacts mirrored to your private Hub repository and have sufficient upload bandwidth and storage quota.

Typical: Off for fast lightweight trace backups; turn on when archiving final trained adapters with the Course.
Source: Hugging Face Contributors, *HfApi Large Folder Uploads* (2024), [Hugging Face Hub API](https://huggingface.co/docs/huggingface_hub/main/en/package_reference/hf_api).

### frame.refresh-account-status

Alias: frame.include-training-checkpoints-pro

### frame.embedding-model

This field selects the sentence-embedding checkpoint and execution backend (`auto`, `mlx`, `mps`, or `cpu`) used to encode Course notes and chat turns into dense search vectors.

Dense embedding search complements lexical BM25 by matching paraphrased concepts even when exact keywords differ. Vectors capture semantic similarity. Choosing `auto` prefers `mlx-embeddings` on Apple Silicon when installed and falls back to PyTorch `mps` or `cpu` automatically. Keep the same embedding checkpoint within a Course so stored vector dimensions match query vectors.

Typical: Leave backend on `auto` and use a compact sentence-embedding model such as `BAAI/bge-small-en-v1.5`.
Source: Reimers & Gurevych, *Sentence-BERT & Pooling Reference* (2019), [Sentence-Transformers documentation](https://sbert.net/docs/package_reference/sentence_transformer/models.html#sentence_transformers.models.Pooling).

#### auto

Automatically select the fastest available local embedding backend (`mlx` on Apple Silicon when available, otherwise `mps` or `cpu`).

#### mlx

Encode text passages on the Apple Silicon GPU using the `mlx-embeddings` runtime in unified memory.

#### mps

Encode text passages through PyTorch on Apple's Metal Performance Shaders GPU backend.

#### cpu

Encode text passages on ARM64 or x86 CPU cores using PyTorch without allocating GPU memory.

### frame.embedding-backend

Alias: frame.embedding-model

### frame.find-within-this-course

Course search queries every recorded step, note, prompt, and run summary across your Course using hybrid lexical (SQLite FTS5 BM25) and dense embedding retrieval.

When an embedding model is configured, the search engine fuses exact keyword matches from FTS5 with cosine-similarity neighbors in embedding space via Reciprocal Rank Fusion (`Cormack et al., 2009`), surfacing both exact parameter names (`lora_r = 16`) and conceptually related notes. Exact terms and paraphrases both match. Without an embedding model, it runs fast FTS5 BM25 search out of the box.

Typical: Search by model name, method (`dpo`, `sae`), or hypothesis keyword to jump back to an earlier experiment.
Source: Cormack, Clarke & Buettcher, *Reciprocal Rank Fusion Outperforms Condorcet and Individual Rank Learning Methods* (2009), [RRF paper PDF](https://cormack.uwaterloo.ca/cormacksigir09-rrf.pdf).

### frame.search-traces

Alias: frame.find-within-this-course

### frame.semantic-search

Alias: frame.find-within-this-course

### frame.search-courses-notes-runs

Alias: frame.find-within-this-course

### frame.course-search

Alias: frame.find-within-this-course

### frame.use-course-context-in-chat

When enabled, BISTRO retrieves relevant passages from your active Course's recorded turns, notes, and runs and injects them into the chat prompt as grounded context.

Instead of pasting prior experimental results manually, turning this on runs a hybrid FTS5 + embedding query against the active Course on each user message and prepends the top matching snippets. Inspect the retrieved passages to confirm they match your question.

Typical: Turn on when asking the assistant to compare or summarize experiments recorded in the current Course.
Source: Cormack, Clarke & Buettcher, *Reciprocal Rank Fusion* (2009), [RRF paper PDF](https://cormack.uwaterloo.ca/cormacksigir09-rrf.pdf).

### frame.use-these-passages-in-chat

Alias: frame.use-course-context-in-chat

### frame.save-course-settings

This action writes the Course's backup repository, schedule, and embedding configuration to `course.json` on disk.

Edits to the backup interval, target private dataset repository, or Course embedding model remain in the form until saved. Unsaved edits stay in memory. Click `Save course settings` after editing those fields so your configuration persists across app restarts and Course switches.

Typical: Click after configuring your embedding model or private backup repo.
Source: SQLite Consortium, *SQLite FTS5 Full-Text Search Extension* (2024), [SQLite FTS5 reference](https://www.sqlite.org/fts5.html).

### frame.build-update-embeddings

This action encodes all unindexed turns, notes, and run records in the active Course using the selected local embedding model and updates the vector index on disk.

Lexical FTS5 indexing happens instantaneously on every save; dense vector indexing runs in batches when you click this button so background embedding passes never interrupt interactive chat or training. Only new or modified Course entries are encoded on each update.

Typical: Click after recording a batch of experiments when using semantic Course search.
Source: Reimers & Gurevych, *Sentence-BERT & Pooling Reference* (2019), [Sentence-Transformers documentation](https://sbert.net/docs/package_reference/sentence_transformer/models.html#sentence_transformers.models.Pooling).

### frame.embedding-model-optional

Alias: frame.build-update-embeddings

### frame.reindex

Alias: frame.build-update-embeddings

### frame.search-hub

Alias: frame.search

### frame.author-organization

Alias: frame.kind

### frame.hub-filters

Alias: frame.languages

### frame.repository

Alias: frame.menu

### frame.repository-metadata

Alias: frame.inspect-checkpoint-modules-no-download

### frame.repository-kind

Alias: frame.kind

### frame.library-entry

Alias: manager.library-entry

### frame.favorite

Favorites let you bookmark frequently used models, adapters, and datasets with custom tags and notes for one-click access in the Menu.

Pinning a checkpoint as a Favorite keeps it at the top of the model chooser with your annotation (for example, *best 1.7B base for TopK SAE*) and filter tags without duplicating weight files on disk. Bookmarks cost zero disk space.

Typical: Pin your active baseline checkpoints and datasets with a short note explaining their role.
Source: Hugging Face Contributors, *Hub Collections & Local Inventory* (2024), [Hugging Face Hub API](https://huggingface.co/docs/huggingface_hub/main/en/package_reference/hf_api).

### frame.Favorites-collections

Alias: frame.favorite

### frame.favorites-collections

Alias: frame.favorite

### frame.favorite-note

Alias: frame.favorite

### frame.favorite-tags

Alias: frame.favorite

### frame.refresh-favorites

Alias: frame.favorite

### frame.use-favorite

Alias: frame.favorite

### frame.remove-local-favorite

Alias: frame.favorite

### frame.collection-slug

Collections group related models, adapters, and datasets into named lists locally and can sync bidirectionally with Hugging Face Hub Collections.

Entering a Hub collection slug (`owner/collection-name-id`) or creating a new collection lets you import a curated list of checkpoints into your local Favorites or publish your local Favorites list to a public or private Hub Collection in one step.

Typical: Group checkpoints by project (`smol-sae-study`) and sync when sharing a benchmark suite.
Source: Hugging Face Contributors, *HfApi Collections Management* (2024), [Hugging Face Hub API](https://huggingface.co/docs/huggingface_hub/main/en/package_reference/hf_api).

### frame.collection

Alias: frame.collection-slug

### frame.new-collection-title

Alias: frame.collection-slug

### frame.private-collection

Alias: frame.collection-slug

### frame.create-collection

Alias: frame.collection-slug

### frame.sync-favorites-to-collection

Alias: frame.collection-slug

### frame.import-collection-favorites

Alias: frame.collection-slug

### frame.refresh-s

This setting controls the polling interval in seconds for the live hardware telemetry bar and Monitor tab ($0$ pauses background polling).

At the default 2–5 s cadence, sampling macOS `task_info` and `IOKit` counters takes less than 0.2 ms per tick. Overhead is negligible. Increase the interval or set it to $0$ during micro-benchmarks if you want zero background timer wakeups.

Typical: `2`–`5` seconds for live feedback; `0` during strict latency micro-benchmarks.
Source: Apple Inc., *Activity Monitor Memory Usage Guide* (2024), [Apple Activity Monitor guide](https://support.apple.com/guide/activity-monitor/view-memory-usage-actmntr1004/mac).

### frame.refresh

Alias: frame.refresh-s

### frame.probe-disk-speed

This probe writes and reads a temporary uncached buffer in your configured data folder to measure real sequential SSD throughput in MB/s.

Model loading, checkpoint saving, and disk-offload layer streaming are bounded by sequential storage speed. An internal Apple Silicon NVMe SSD typically streams at $3{,}000$–$6{,}500\text{ MB/s}$ (loading a 1 GB Q4 model in $<0.5\text{ s}$), whereas a USB-3 external drive at $400\text{ MB/s}$ turns layer streaming into a bottleneck.

Typical: Run once when configuring an external drive for your `Root folder` or `Fast folder`.
Source: Apple Inc., *Activity Monitor & Storage I/O Reference* (2024), [Apple Activity Monitor guide](https://support.apple.com/guide/activity-monitor/view-memory-usage-actmntr1004/mac).

### frame.measure-disk-speed

Alias: frame.probe-disk-speed

### frame.disk-probe

Alias: frame.probe-disk-speed

### frame.free-memory

Alias: manager.free-memory

### frame.restart

Alias: manager.restart

### frame.inspect-files-config

Alias: frame.inspect-checkpoint-modules-no-download

### frame.use-selection

Alias: frame.menu

### frame.add-to-menu

Alias: frame.menu

### frame.refresh-library

Alias: manager.library-entry

### frame.remove-bookmark

Alias: manager.library-entry

### frame.hub-offline-load-only-what-is-already-on-this-computer
This switch keeps model loads on this computer: no Hub request is made for a file that is not already cached or kept in the local library.

When it is on, a repository that has only been seen in the catalog cannot be downloaded on demand; the load fails with a message naming the missing files rather than silently reaching the network. Cached revisions, prepared import folders and models saved in the file library still open, so the switch is useful when working away from the network or when you want every load to be reproducible from local bytes. It does not disconnect the catalog or hide bookmarked models, and it does not affect a running model. Turning it on after a load leaves the loaded model in memory. Source: kit `bistro_local/ui/chrome.py` (`W.offline`) and `paths.settings()["offline"]`.

Typical: off for normal use; on when offline or when a load must use only files already on the machine.
Source: Hugging Face Hub `HF_HUB_OFFLINE` behaviour; kit `bistro_local/ui/chrome.py`.

### frame.record-courses-on-this-computer-only
This switch allows Course projects to be recorded locally while forbidding any upload of their traces or artifacts.

A Course groups chats, runs, probes and artifacts into one project. With this switch on, the project still saves its `course.json`, trace files and selected snapshots under the local root, but every backup path is disabled: no dataset is committed to the Hub and no checkpoint is published, even if a per-Course backup switch was previously set. It is the safe default for private work. Turning it off does not retroactively upload anything; each backup still needs its own explicit opt-in and visibility check. The switch changes new writes only, so an already saved local Course remains readable either way. Source: kit `bistro_local/ui/chrome.py` (`W.rec`) and `courses.recording_on()`.

Typical: on for any work you do not intend to publish; off only when you have chosen a backup explicitly.
Source: kit `bistro_local/projects.py`, `course_cloud.py` and `ui/chrome.py`.

### frame.model-picker

The model browser is where you find a model and decide whether it is the right one before any weights move. It opens as a panel under the Menu box with four places to look: **This Mac**, **Hugging Face**, **OpenRouter** and **Remote GPUs**. Choosing an entry only reads metadata, such as the repository listing, safetensors headers and the model card. Nothing is downloaded or loaded until you press **Load**.

The panel answers the questions people actually ask when choosing:
- what the model is (its card, task and architecture);
- whether it runs here (format, size and a fit estimate against this Mac's memory);
- which version to take (the Hub's model tree of quantized versions, fine-tunes, adapters and merges).

Typical: open the Menu, type a family name, switch to **Hugging Face** if nothing local matches, pick the original model, then take one of its **Ready to run here** versions.
Source: kit `bistro_local/web/js/picker.js`, `hub_catalog.py` (`search`, `tree`, `inspect`) and `library_api.py`.

### frame.picker-search

The search box follows the place you are looking. On **This Mac** it filters what is already here by name, repository id, path, family or format, and pasting a folder path offers that folder as a model to register in place, without copying it. On **Hugging Face** it queries the Hub itself after a short pause, matching repository names and authors the way huggingface.co's own search does. A query that finds nothing local offers to search the Hub for the same words, and **Enter** takes you there.

Prefixes select a hosted model directly: `openrouter:`, `openai:`, `anthropic:` and `ollama:`.

Typical: `qwen3`, `gemma 4`, `mlx-community`, or an exact id such as `Qwen/Qwen3-8B`. Press `/` to return to the box; **Escape** clears it, then closes the panel.
Source: kit `bistro_local/web/js/picker.js`; Hub search through `huggingface_hub.HfApi.list_models`.

### frame.picker-scopes

The four places differ in what a choice costs.
- **This Mac:** models already on disk, so loading costs only memory and seconds.
- **Hugging Face:** the public Hub, where a choice means a download first. The browser shows its size before anything starts.
- **OpenRouter:** hosted models that run on someone else's hardware and answer in the same chat, tools and modules. Most are paid per token; many are free within daily limits.
- **Remote GPUs:** a Colab T4 or L4, or another machine you connect, for models too large or slow for this Mac. A Colab L4 costs roughly $0.17 an hour.

The number beside each place counts what it currently shows.

Typical: look on **This Mac** first; go to **Hugging Face** for something new; keep **OpenRouter** and **Remote GPUs** for models this Mac cannot hold.
Source: kit `bistro_local/web/js/picker.js`.

### frame.picker-mac

What is on this Mac, in four groups:
- **Loaded and recent:** what you used last, newest first.
- **Library:** models you registered or downloaded through the app, wherever they live (the internal disk or an external drive).
- **Saved copies:** quantized versions the app wrote from a model you already have, listed beside their source in its details.
- **Hub cache:** repositories other tools downloaded into the shared Hugging Face cache. They load in place, with nothing copied.

Work folders are left out: staging, temporary test folders, scratch space.

Typical: **Everything** while browsing; **Saved copies** when you want the quantized version you made last week.
Source: kit `bistro_local/library.py`, `/api/library` and `engine.library`.

### frame.picker-task

Hub models are organised by the task they were published for, the same pipeline tags huggingface.co uses.
- **Text:** chat and completion models (`text-generation`).
- **Vision + text:** models that read images alongside text (`image-text-to-text`). They answer questions about a picture, a screenshot or a document scan in the same chat.
- **Embeddings:** models that turn text into vectors for search, clustering and retrieval (`feature-extraction`). The app uses them in its representation tools and for Course search.
- **Speech:** speech-to-text models (`automatic-speech-recognition`).
- **Any task** lifts the restriction.

A model published without a pipeline tag only appears under **Any task**.

Typical: **Text** for a chat model, **Vision + text** when your work involves images.
Source: Hugging Face Hub pipeline tags.

### frame.picker-format

How the weights are stored decides which runtime loads them and how much memory they take.
- **MLX** repositories are already converted for Apple silicon, usually at 4, 6 or 8 bits. They load fastest here and need no conversion. Communities such as `mlx-community` and `lmstudio-community` publish them for most popular models within days of release.
- **GGUF** files run on llama.cpp. One repository usually holds several quantization levels (`Q4_K_M`, `Q5_K_M`, `Q8_0` …), and the app lets you pick the file.
- **Safetensors** is the original release format, usually 16-bit. The app can quantize it at load, or once into a saved copy. That costs time on first use, and the full 16-bit download is about four times the size of a 4-bit version.

A 4-bit model takes about a quarter of the memory of its 16-bit original, and on Apple silicon it usually decodes faster, because decoding is limited by how many bytes are read per token. The quality loss at 4 bits is small for most models above about 3B parameters, and grows for smaller ones.

Typical: **MLX** on this Mac; **GGUF** when you want llama.cpp's quantization levels; **Safetensors** when you intend to fine-tune or quantize it your own way.
Source: MLX and llama.cpp documentation; kit `hub_catalog._formats`.

### frame.picker-size

Size here means parameter count, which sets memory and speed. In memory, a model needs roughly its parameter count times the bytes per weight, plus room for the context cache:

$$M \approx N \cdot \frac{b}{8} + M_{\text{KV}}$$

Here $N$ counts parameters, $b$ is the bits per weight, and $M_{\text{KV}}$ is the memory for the attention cache. The cache grows with context length. A typical 4-bit format uses about 4.5 bits per weight once you include its scales.

On a 16 GB Mac:
- models up to about 9B fit comfortably at 4 bits (an 8B model takes about 4.5 GB);
- 9–35B fit only at low bits or with offload;
- larger dense models belong on a remote GPU.

Mixture-of-experts models run faster than their size suggests, because only a few experts work per token, but their total weights still have to be stored somewhere: memory, or a fast SSD the app streams from.

Typical: **2 – 9B** for everyday use on a 16 GB Mac; **Up to 2B** for drafting, quick experiments and training.
Source: kit `registration.fit`.

### frame.picker-sort

The order follows the Hub's own rankings.
- **Trending:** what people are downloading and liking right now. It is the best way to find new releases and the community's current favourites.
- **Most downloaded:** the well-established models.
- **Most liked:** what people recommend.
- **Recently updated** and **Newest:** surface fresh repositories, including many personal experiments with no model card. Check the card before you download one.

Typical: **Trending** to discover, **Most downloaded** when you want something proven.
Source: Hugging Face Hub sort keys (`trendingScore`, `downloads`, `likes`, `lastModified`, `createdAt`).

### frame.picker-fits

Shows only models whose estimated size fits this Mac's free memory with room for a working context cache. The estimate comes from the repository's file sizes or, before those are read, from parameter count and format, marked with ≈. A model that does not fit can still run: the app streams the layers it cannot hold from disk, or you can choose a quantized version, but either costs speed.

Typical: turn it on when browsing on a laptop; turn it off when you plan to quantize or use a remote GPU.
Source: kit `registration.fit`.

### frame.picker-tree

The Hub records how models relate. A repository's card names its **base model** and how it was made from it:
- **quantized:** the same model compressed to fewer bits;
- **fine-tune:** further trained for a task or style;
- **adapter:** a small LoRA that changes the base when attached;
- **merge:** weights combined from several models.

The model tree shows the base model this one comes from, and how many of each kind were made from it. Click a kind to list them, most downloaded first.

This is the quickest way from "the model I've heard of" to "the version that runs on my machine". Open the original release, then its **Quantized** versions for an MLX or GGUF build. Use **Fine-tunes** to find specialised variants, and **Adapters** for LoRAs you can attach and mix in the setup deck. A count with + means more exist than the browser asked for.

Typical: from `Qwen/Qwen3-8B`, **Quantized** → `mlx-community/Qwen3-8B-4bit`.
Source: Hugging Face model tree (`base_model:<relation>:<id>` tags); kit `hub_catalog.tree`.

### frame.picker-variants

Ready-made builds of this model that run on this Mac without conversion: MLX builds first, then GGUF for llama.cpp. Each line gives the bit width and an estimated download. The estimate is the parameter count times bits per weight, plus about half a bit for the per-group scales that MLX and GGUF store; the exact size appears once you select the build and its files are read. Builds named after the model itself come first. Quantized fine-tunes that merely name it as their base come after, since they are different models.

For a model that is itself a quantized build, the list shows its siblings: the other bit widths and formats of the same base.

Typical: pick the 4-bit MLX build for everyday use, 6 or 8 bits when quality matters more than memory, 3 bits only when nothing else fits.
Source: Hugging Face model tree; kit `hub_catalog.tree`.

### frame.picker-fit

Shown when a model's weights may not fit in this machine's memory as they are stored. It never stops anything: **Load** runs the model you picked, at the size you picked. The note estimates what the weights need against what the machine has free, then lists the ways the app can make the same model lighter.

- **Quantize as it loads.** Set up offers MLX 4, 6 and 8-bit, bitsandbytes NF4, HQQ and other schemes. Four-bit weights take roughly a quarter of the memory of 16-bit ones. Decoding is usually limited by how fast weights stream from memory, so fewer bytes per weight often means faster tokens as well, when the scheme has a fused kernel for the device.
- **Stream from the SSD.** *Resident blocks* keeps some transformer blocks in memory and reads the rest from disk as each token passes through them. This trades speed for reach; a fast internal SSD makes it workable.
- **Expert slots.** In mixture-of-experts models only a few experts fire per token. Keeping the busiest experts resident and loading the rest on demand runs models many times larger than memory.
- **Ready-made builds.** When the Hub's model tree lists MLX or GGUF builds of the same model, the note points to them under *Ready to run here*. They are there for comparison, never substituted.

Many experiments start from a full-precision load on purpose: quantizing with a method of your own, measuring the original, or converting it afterwards. The note is there to inform that choice, not to second-guess it.

Typical: a 7–9B model in 16-bit needs about 14–18 GB for its weights; the same model in MLX 4-bit needs about 4–5 GB.
Source: kit `bistro_local/web/js/picker.js` (`fitNote`).

### frame.picker-detail

What a model is before you commit to it:
- parameters, weight format and bits;
- download or disk size, and context length;
- task, the runtime that will load it, architecture, licence;
- when it was last updated, and how widely it is used;
- the opening of its model card, in plain prose.

A repository without a card is flagged: with no description, intended use or evaluations, you cannot know what you are getting. Hub models also show their model tree. Local models show their saved quantized copies.

Typical: read the card's opening and check the licence before you download.
Source: Hub repository metadata, safetensors headers and README; kit `hub_catalog.inspect`.

### frame.picker-detail-actions

- **Load** selects the model and loads it with the setup deck's current choices: weights format, cache, kernels and speculation. From the Hub it downloads first, after the download check.
- **Set up** selects it and opens the deck, so you can choose how it runs before loading.
- **Delete copy** moves a local copy to the Trash.
- **Hub page** opens the repository on huggingface.co.

Double-click a row to load it; **⌘ Enter** loads the selected model.
Source: kit `bistro_local/web/js/picker.js`.

### frame.picker-delete

Deleting moves the copy to the volume's Trash rather than erasing it, so a mistake can be undone from Finder. It asks once more before acting. A loaded model cannot be deleted until it is unloaded, and the server refuses paths it does not own or that a running job is using.

Typical: delete quantized copies you no longer use; cache entries other tools share are better removed from MANAGER → STORAGE.
Source: kit `/api/library/delete`.

### frame.picker-keyboard

- **/** focuses the search box.
- **↑ ↓** move through the list and show each model's details as you go.
- **Home** and **End** jump to either end.
- **⌘ Enter** loads the selected model.
- **Escape** clears the search, then closes the panel.

Source: kit `bistro_local/web/js/picker.js`.

### frame.picker-openrouter

OpenRouter gives one account access to several hundred hosted models from many providers, free and paid. This scope lists the whole catalog here. Search matches every word you type against the name, maker, description, providers and kind, so "qwen embed" finds Qwen's embedding models. The chips narrow it by price (free or paid), by kind (chat, decisions, embeddings, image or audio output) and by order. Selecting a model opens its full page on the right:
- price per million tokens, context length and the longest reply;
- supported parameters (tools, structured output, reasoning, logprobs);
- each provider's latency, throughput, uptime and data-retention policy.

A model chosen with Chat answers in the same BISTRO chat, with the same tools, skills and agents. Decisions and Embeddings hand it to those modules the way a local model would be. Free models have daily request limits; "Account, routing and generations" shows how many you have left, your provider routing preferences, and the record of recent requests.

Typical: a free model for trying a much larger model than this Mac holds, a paid frontier model to compare against a local one, or a hosted embedding model when the local one is too slow for a big corpus.
Source: OpenRouter API (`/api/v1/models`, `/endpoints`, `/key`); kit `openrouter_catalog.js`, `openrouter_free.filter_catalog`.

### frame.picker-remote

Remote GPUs run what this Mac can't: a 9B model at full speed on a Colab T4 or L4, or a much larger one on bigger hardware. The model answers in the same chat and trains in the same ATELIER views; only the start-up happens in Compute. On Colab Pro, compute costs about $0.11–0.12 an hour for a high-RAM T4, up to about $0.17 for an L4 and about $0.90 for the 96 GB G4, and the free tier offers T4 time too.

Typical: open Compute, start a Colab session, then load the model as usual.
Source: kit `bistro_local/compute_remote.py` and `engine/remote_runtime.py`; Colab prices as recorded by the owner (AGENTS.md §2.7).
