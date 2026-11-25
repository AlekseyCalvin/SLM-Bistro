# Benchmarks · Apple M3, 16 GB · 2026-11-02

These numbers were measured in one sitting (10:58–11:08) with `local_mlx/bench/run_all.sh`, which runs one fresh
process per section. Raw rows are in `bench/results/2026-11-02.json`. Three sections were rerun at 11:07 into
`bench/results/2026-11-02-rerun.json`: memory (with a control row added), kv (with KV sizes added), and tiers (after
a KV-clear bug fix). The tables below use the rerun rows for those sections.

## Machine and method

- **Machine**: MacBook Air (Mac15,12), Apple M3 with 4 P-cores, 4 E-cores and a 10-core GPU, 16 GB. macOS 26.2,
  mlx 0.32.4, mlx-lm 0.32.2.
- **Load from other apps** throughout: 11–12.3 GB of the 16 GB used, swap 5.4 of 6 GB, thermal state "fair". The
  GPU reading at section start ranged from 0 to 99% (it includes the previous section's last work).
- **Read bandwidth**, measured as a sum over a 1 GiB fp32 array, best of 5: 90–91 GB/s. "Share" means decode
  tok/s × bytes read per token ÷ that bandwidth, so 1.0 is the memory-bound ceiling. Speculation can exceed 1.0,
  because one target pass verifies several tokens.
- **Weights** were read from soonRICO, which is linked at USB 2.0 (about 39 MB/s). Load times are mostly that link.
  The KV disk tier was on the internal SSD.
- **Decoding**: greedy, 128 new tokens after one 8-token warm-up, best of 2 runs (medians are in the JSON). The
  short prompt is "Explain why the sky is blue in three sentences." with the chat template and thinking off.
- **TTFT**: from the start of the decode job (KV lookup, prefill) to the first token. **Peak**: `mx.get_peak_memory()`
  during generation. **Footprint**: the process's `phys_footprint`, including torch and Gradio libraries (about
  0.45 GB with no model loaded).
- **Run-to-run spread**: the same Qwen3-0.6B-4bit configuration ran at 165–206 tok/s across sections (the chip
  warms, and other apps use the GPU). Compare rows only within a table; each table was measured in one process.

## Bistro MLX vs plain `mlx_lm.generate`

"Plain" means `mlx_lm.load` plus `stream_generate`, as `mlx_lm.generate` runs it (eager load, wired working set).

| Model | Path | tok/s | TTFT (s) | Peak (GB) | Share | Load (s) | Greedy text |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| Qwen3-0.6B-4bit | plain mlx_lm | 204.2 | 0.026 | 0.49 | 0.75 | 9.2 | |
| | Bistro MLX | 203.5 | 0.025 | 0.50 | 0.75 | 7.4 | identical |
| Qwen3-1.7B-4bit | plain mlx_lm | 82.2 | 0.065 | 1.41 | 0.87 | 24.6 | |
| | Bistro MLX | 81.4 | 0.056 | 1.09 | 0.86 | 21.4 | identical |
| Qwen3-0.6B-bf16 | plain mlx_lm | 67.4 | 0.051 | 2.08 | 0.88 | 30.1 | |
| | Bistro MLX | 66.5 | 0.045 | 1.18 | 0.87 | 25.6 | identical |

Decode speed is the same within 1.5%, and both reach 75–88% of the bandwidth ceiling. Bistro's peak is lower
on the larger models (1.09 vs 1.41 GB, 1.18 vs 2.08 GB); we did not trace where plain mlx-lm's extra peak comes from.

## Weight formats (Qwen3-0.6B-bf16, quantized on load)

| Format | Weights (GB) | tok/s | Peak (GB) | Load (s) |
| :--- | ---: | ---: | ---: | ---: |
| bf16 (base table) | 1.11 | 66.5 | 1.18 | 25.6 |
| `mlx q8` | 0.59 | 101.0 | 0.78 | 34.0 |
| `mlx q6` | 0.45 | 124.3 | 0.64 | 30.5 |
| `mlx q4` | 0.31 | 168.8 | 0.50 | 30.4 |
| `mlx mxfp4` | 0.29 | 181.6 | 0.48 | 30.4 |

Loads are bound by reading 1.1 GB of bf16 over USB 2.0; quantizing takes about 0.3 s of that. On-load
quantization reads the weights block by block first. Before that fix, a single lazy eval tripped the macOS GPU
watchdog (`kIOGPUCommandBufferCallbackErrorTimeout`) on this drive. The stored `mlx-community` 4-bit model ran at
203.5 tok/s in the base table, but that was a different process and GPU load, so the two 4-bit rows are not directly
comparable.

## Memory settings (Qwen3-0.6B-4bit, one process)

| Setting | tok/s | Peak (GB) | Footprint (GB) |
| :--- | ---: | ---: | ---: |
| defaults: lazy, wired off, pool 512 MB (control) | 188.5 | 0.50 | 0.92 |
| wired = model | 206.5 | 0.50 | 1.03 |
| pool 0 MB | 201.3 | 0.50 | 1.08 |
| pool 2048 MB | 185.3 | 0.50 | 1.12 |
| lazy off (weights read block by block at load) | 186.0 | 0.50 | 1.17 |

For a model this small these settings change speed within run-to-run noise (about ±10%), and the MLX peak not at
all. The footprint rises row by row because the process keeps caching as it goes. Wiring matters when other apps
push the model's pages out, which these short runs did not provoke. After these runs the lazy switch was removed,
and block-by-block reads at load (the last row) are now the only mode. The lazy mode's first forward pass tripped
the GPU watchdog when a bf16 model was read from soonRICO.

## Block streaming (Qwen3-0.6B-4bit, 48 tokens)

| Resident blocks | Streamed per pass | tok/s | MLX peak (GB) |
| :--- | ---: | ---: | ---: |
| all 28 (memory table control) | 0 | 188.5 | 0.50 |
| 14 | 118 MB | 39.6 | 0.35 |
| 4 | 203 MB | 23.8 | 0.35 |
| 0 | 236 MB | 31.7 | 0.35 |

Streamed blocks were re-read from the macOS file cache, not the drive: the process read 0 MB from disk. Streaming
cut MLX's peak by 30% at a 5–8× speed cost. The embeddings, the tied head and the KV cache stay resident. From
soonRICO at 39 MB/s each pass would take seconds, so streaming is worth it only for a model that does not fit in
memory, read from a fast disk. These rows predate read-ahead and the influence-picked resident set; the current
streamer is measured under "Models larger than free memory" below.

## Long prompt (2,307 tokens, Qwen3-0.6B-4bit)

| Setting | TTFT (s) | Prefill tok/s | Decode tok/s | Peak (GB) |
| :--- | ---: | ---: | ---: | ---: |
| prefill chunk 128 | 1.23 | 1,899 | 123.5 | 0.91 |
| prefill chunk 512 (default) | 1.07 | 2,197 | 105.2 | 1.01 |
| prefill chunk 2048 | 1.20 | 1,953 | 112.7 | 1.48 |

Larger chunks raise peak memory without making prefill faster. 512 stays the default.

| KV format | KV size | Decode tok/s | Peak (GB) | Greedy text vs fp16 KV |
| :--- | ---: | ---: | ---: | :--- |
| fp16 | 280 MB | 116.8 | 1.01 | — |
| 8-bit | 149 MB | 124.0 | 0.96 | different wording from token 1, still coherent |
| 4-bit | 79 MB | 137.2 | 1.20 | incoherent |
| rotating, 1,024 tokens | 112 MB | 163.3 | 1.28 | differs (the window drops most of the prompt) |

To rule out a bug here, plain `mlx_lm` was run with the same KV bits. Plain 8-bit KV also diverges from fp16 at
the first token, and Bistro's 8-bit run matches plain 8-bit for 46 of 52 tokens; the remaining gap comes from prefill
chunking (Bistro uses 512, mlx-lm 2048). Plain 4-bit KV degenerates too ("…is a example of the model…").
Quantized KV saves cache memory, but on these prompts the prefill peak dominates, and 4-bit is not usable on a
0.6B model.

## KV tiers (2,307-token prompt, Qwen3-0.6B-4bit)

| Lookup | TTFT (s) | Reused tokens | Peak (GB) |
| :--- | ---: | ---: | ---: |
| miss (full prefill) | 1.074 | 0 | 1.02 |
| hot (RAM) | 0.038 | 2,306 | 0.82 |
| cold (disk file, internal SSD) | 0.024 | 2,306 | 0.57 |

The entry is 268 MB on disk (compacted to the prompt length; without compaction a 100-token prompt took 29 MB).
For the cold row, the hot copy was dropped and the cache was read back from its file. The file had just been
written, so macOS served it from the file cache. From the internal SSD's 2 GB/s a truly cold read adds about 0.13 s;
from soonRICO at 39 MB/s it would add about 7 s. That is why the KV disk tier lives on the internal fast folder by
default.

## Lossless speed-ups

Prompt lookup decoding (Qwen3-0.6B-4bit, a 160-token code-edit prompt whose answer copies the input):

| Setting | tok/s | Tokens from the draft | Text |
| :--- | ---: | ---: | :--- |
| plain greedy | 193.5 | — | |
| prompt lookup k = 3 | 225.3 (1.16×) | 78 / 160 | identical |
| prompt lookup k = 6 | 166.9 (0.86×) | 86 / 160 | identical |

Draft-model speculation (Qwen3-1.7B-4bit target, Qwen3-0.6B-4bit draft, peak +0.34 GB):

| Prompt | Plain tok/s | k = 2 | k = 4 | Text |
| :--- | ---: | ---: | ---: | :--- |
| chat (short answer) | 81.0 | 76.2 (0.94×, 34/73 drafted) | 50.0 (0.62×) | identical |
| code edit | 78.2 | 108.9 (1.39×, 80/122) | 102.2 (1.31×) | identical |

Both help only when the output repeats the input (edits, extraction, code). For free chat they cost speed, so they
are off by default; the advisor names this coupling.

## Other checks

- `mx.compile` on all 28 MLP blocks: 167.4 vs 166.3 tok/s, identical text. No gain, so it is not wired.
- 4-bit matmul numerics: the last 6 prompt tokens computed in one pass and one at a time give logits that differ by
  up to 0.82, with argmax equal on 6 of 6. Batched verification (speculation, prompt lookup) therefore matches
  plain decoding in almost every case, but not by construction.
- Torch on MPS: PoetLM-29M (synthesized `UniversalCausalLM`, bf16) decodes at 69.9 tok/s with TTFT 0.21 s.

## Torch-CPU quantization and `dynamic_int4` (12:00–12:15)

Models MLX cannot run fall back to torch, and torch's quantized schemes run on the CPU. The local edition adds
`dynamic_int4`: int4 weights in groups of 32 with bf16 scales, activations quantized to int8 per row on each call,
through PyTorch's KleidiAI kernels (`torch._dyn_quant_matmul_4bit`). The output head is kept in int8.

**Why the Space has no such option.** The Space's startup probe timed `_dyn_quant_matmul_4bit` at 61 ms per decode
GEMV, against 0.65 ms for dynamic int8, so the scheme was left out. PyTorch's source (`int4mm_kernel.cpp`) shows
why. The fast kernel exists only on Arm (KleidiAI), and only when the group scales are bf16. Every other case runs a
scalar reference kernel, which also stores the packed weights as float32. The probe's packer passed float32 scales.
On the M3 the same op at 2048 → 8192 takes:

- 10.6 ms with float32 scales (reference kernel; the packed weights take 35.7 MB, more than bf16's 33.5 MB);
- 0.067 ms with bf16 scales (KleidiAI; 9.5 MB).

x86 has only the reference kernel. torchao's x86 W4A8 kernel (`da8w4_linear`) takes its fast path only on CPUs
with AMX, and the Space's Ice Lake has none. The Space's 4-bit options therefore stay `int4_weight_only` and quanto.

**Kernels at 7B layer shapes** (`bench/bench_cpu_quant.py`). Each scheme gets three distinct Llama-7B-shaped layers
(0.6–2.4 GB), so weights stream from memory, not cache. A tok/s figure is one decode pass over 32 such layers;
attention math, norms and the head are left out. MLX ran first in the same process (run after the torch rows, it
measured at half speed).

| Scheme | Weights, 7B body (GB) | Threads | GB/s | Decode tok/s | Prefill tok/s (128) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| MLX q4 (GPU) | 3.64 | — | 68.8 | 18.9 | 192 |
| MLX q8 (GPU) | 6.88 | — | 71.7 | 10.4 | 189 |
| torch bf16 | 12.95 | 4 / 8 | 64.5 / 75.3 | 5.0 / 5.8 | 9.5 / 11.3 |
| `int8_weight_only` | 6.48 | 4 / 8 | 33.6 / 41.0 | 5.2 / 6.3 | 8.1 / 10.0 |
| `int4_weight_only` | 3.44 | 4 / 8 | 12.6 / 13.7 | 3.7 / 4.0 | 3.4 / 3.9 |
| `dynamic_int8` (qnnpack) | 6.49 | 4 / 8 | 54.4 / 53.7 | 8.4 / 8.3 | 37.9 / 36.5 |
| **`dynamic_int4`** | 3.65 | 4 / 8 | 60.0 / 67.9 | **16.4 / 18.6** | 70.6 / 81.8 |

`int4_weight_only` and `int8_weight_only` are compute-bound on this CPU: with less than half of bf16's bytes, they
are no faster. `dynamic_int4` streams at bf16's bandwidth while reading 3.5× fewer bytes, and it decodes at 87% of
MLX q4's speed. MLX prefills 2.5× faster.

**End to end on Qwen2.5-1.5B-Instruct** through Bistro's own load path. Settings: 4 P-core threads, greedy, 64 new
tokens after the sky prompt. Perplexity is on a fixed 230-token passage.

| Scheme | Perplexity | Decode tok/s | TTFT (s) | Footprint (GB) | Greedy tokens equal to bf16 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| bf16 | 11.34 | 19.5 | 0.68 | 0.70 | 64 / 64 |
| `int4_weight_only` (Space scheme; head bf16) | 13.45 | 13.9 | 2.07 | 1.70 | 4 / 64 |
| `dynamic_int4`, head bf16 | 13.00 | 37.1 | 0.15 | 1.76 | 12 / 64 |
| **`dynamic_int4`, head int8 (default)** | 12.97 | **39.7** | 0.16 | 1.98 | 12 / 64 |
| `dynamic_int4`, head int4 | 14.63 | 43.8 | 0.15 | 1.91 | 12 / 64 |

- All five answers are coherent and on topic.
- The bf16 footprint is low because its weights stay memory-mapped from the safetensors file. They occupy RAM as file
  cache, which `phys_footprint` does not count.
- 8 threads gave 39.5 tok/s, no better than 4, so the app keeps one thread per P-core.
- In the app's own chat loop (streaming, 37-token reply), `MLX (auto → torch)` with `dynamic_int4` routed to `torch ·
  CPU` and ran at 30.9 tok/s.

**macOS keeps freed float32 temporaries.** The first `dynamic_int4` build converted the 233M-parameter head to int8 in
one piece and left a 4.0 GB footprint, and `malloc_zone_pressure_relief` returned nothing. Converting in chunks of
4,096 rows brought it to 1.98 GB. Bistro's `int8_weight_only` had the same problem on the Mac (4.64 GB), and its
`from_linear` now uses the same chunked builder (3.01 GB). `dynamic_int8` (4.47 GB) still converts whole matrices.

## Torch on the Apple GPU (20:15–21:10)

torch 2.15.0, transformers 5.22.1. Other apps kept 8–13 GB of the 16 GB in use.

**Attention kernels** (`bench/bench_mps_attention.py`, raw rows in `bench/results/2026-11-02-mps-attention.txt`), ms
per call in bf16, error against a float32 eager reference. `chunked` is SDPA over 512-query blocks; `flex` is
FlexAttention without `torch.compile`; attention-mps-torch was not installed.

| Case | SDPA | eager | chunked | flex |
| :--- | ---: | ---: | ---: | ---: |
| decode, 2k keys, 16 heads, D64 | 0.13 | 0.16 | 0.12 | 2.19 |
| decode, 8k keys, GQA 16/2, D128 | 0.75 (`enable_gqa` 0.47) | 0.89 | 0.78 | 5.52 |
| prefill 512 causal | 0.35 | 2.35 | 0.30 | 7.17 |
| prefill 2k causal | 3.31 | 39.3 | 7.87 | 83.0 |
| prefill 4k causal, GQA 16/4, D128 | 24.6 | 167 | 55.9 | 334 |
| prefill 2k, padding mask, batch 4 | 13.1 | 115 | 13.9 | — |
| prefill 8k causal | 24.4 | 298 | 76.4 | 655 |
| training 1k causal, fwd + bwd, batch 4 | 61.8 | 68.5 | 65.8 | no MPS backward |

SDPA is the fused kernel, 9–12× faster than eager in causal prefill. In fp16, every SDPA error was at or below
eager's own. So `bistro` attention is SDPA with an exact fallback, not a new kernel.

**Attention tuner.** KL thresholds were calibrated on Qwen2.5-0.5B-Instruct, bf16, against eager on a two-row probe
with one row left-padded:

| Attention | mean KL | worst row |
| :--- | ---: | ---: |
| SDPA, correct | 0.014 | 0.019 |
| padding mask ignored | 0.45 | 0.90 |
| causal mask dropped | 6.1 | — |

The thresholds are mean ≤ 0.08 and row ≤ 0.12. Tuner results:

| Model | Static rule | Tuner | Note |
| :--- | :--- | :--- | :--- |
| Qwen2.5-0.5B-Instruct | sdpa | `bistro` (KL 0.004) | measured once, then cached |
| test remote code that calls its own eager function | sdpa | eager (sdpa KL 2.6: future leak) | the eager function got a verified SDPA twin: 3.4 vs 16.6 ms per call at 2k tokens, GQA 8/2 |
| test remote code that dispatches through the registry | sdpa | `bistro` (KL 0.004) | twin kept for padded calls where it differed |

In the app's chat (torch · MPS, greedy), Qwen2.5-0.5B-Instruct ran at 67.7 tok/s with a 72-token reply. Its logits
under `bistro` equal plain SDPA's exactly.

**The 2× copy.** Peak process footprint while Qwen2.5-0.5B (0.92 GB in bf16) reaches the GPU:

| Path | Peak | After |
| :--- | ---: | ---: |
| bf16 load (memory-mapped) → `.to("mps")` | 1.36 GB | |
| `device_map="mps"` | 1.27 GB | |
| float32 load → bf16 → MPS | 2.98 GB | 1.97 GB |
| float32 load → MPS, as a float32 trainer would | 3.86 GB | |
| float32 load, moved module by module | 3.46 GB | |

Freed float32 pages stay with the process, so GPU loads use the checkpoint's own 16-bit dtype.

**ATELIER SFT LoRA through the app**: Qwen2.5-0.5B-Instruct, trl-lib/Capybara streamed (48 rows), r = 16, batch 2,
512 tokens, 8 steps, AdamW.

| Device | Precision | s/step (steps 2–8) | Run, start to saved adapter | Peak footprint | Loss at step 8 |
| :--- | :--- | ---: | ---: | ---: | ---: |
| MPS | bf16 (auto) | 2.00 | 27.2 s | 7.4 GB | 1.8406 |
| CPU (8 threads) | fp32 (auto) | 4.14 | 44.1 s | 9.2 GB | 1.8384 |

QLoRA-INT8 (quanto base quantization), same settings, 6 steps (so 12 rows instead of 16):

| Device | s/step (steps 2–6) | Frozen base | Losses, steps 1–6 |
| :--- | ---: | ---: | :--- |
| MPS | 2.14 | 976 → 635 MB (bf16) | 0.426 · 1.584 · 1.475 · 2.977 · 3.368 · 2.681 |
| CPU | 4.20 | 1,918 → 896 MB (fp32) | 0.427 · 1.569 · 1.473 · 2.965 · 3.327 · 2.698 |

In both tables the losses track each other step by step. Before `release_process_ram()` emptied the MPS cache, the app held 7.2 GB
after an MPS run; with the fix it holds 1.8 GB (from 0.47 GB before the run).

## Three runtimes on one model (22:11–22:14)

Qwen2.5-0.5B-Instruct through the app's chat, one load after another. The prompt was "Explain why the sky is blue
in three sentences.", with up to 128 new tokens and the default sampling. Weights were read from the USB 2.0 test root.

| Runtime (how it was chosen) | Weights | Load | tok/s | Tokens | TTFT |
| :--- | :--- | ---: | ---: | ---: | ---: |
| llama.cpp b12064, Metal (GGUF repo, auto-routed) | Q4_K_M GGUF, 469 MB | 68.7 s ¹ | 137.3 | 43 | 0.23 s ² |
| same server, second turn | | | 137.3 | 20 | 0.03 s (78 tokens of KV reused) |
| MLX (`mlx-community/…-4bit`) | affine 4-bit g64, 276 MB | 33.4 s ¹ | 243.9 | 104 | 0.28 s |
| llama.cpp b6100, Homebrew (pinned in SETTINGS) | same GGUF | 15.5 s | 130.5 | 43 | 0.04 s |
| torch · MPS (`bistro` attention) | bf16, 0.99 GB | 6.5 s | 65.3 | 72 | 0.13 s |
| llama.cpp b12064, chosen as the backend for the non-GGUF repo | sibling `-GGUF` repo's Q4_K_M | 2.2 s ³ | 157.4 | 43 | 0.05 s |

¹ The time includes the download. ² The first request after the server starts includes Metal's warm-up.
³ The GGUF was already in the page cache.

- On a model this small, MLX decodes about 1.6–1.8× faster than llama.cpp. llama.cpp is there for GGUF-only repos and
  K/I-quants, not for speed on MLX-ready models.
- The newer build b12064 is about 5% faster than b6100 (137.3 vs 130.5 tok/s, identical text). Single short replies
  are noisy, so treat 5% as indicative only.
- Each switch stopped the previous runtime: the log shows `Stopped llama-server` at the MLX and torch loads. After
  the last run exactly one llama-server was alive. Stopping the app's server took llama-server down with it.

## Models larger than free memory (2026-11-03, 05:28 and 06:13–06:50)

`bistro_local/offload.py` through the app's own decode job. To make the fit plan stream, `headroom.room()` was
replaced by a constant: the plan's margins plus a fraction of the weights. The references are the same models loaded
fully resident. Decoding was greedy, up to 96 new tokens, with two prompts:

- **explain**: "Explain in a few short paragraphs how a hash table handles collisions, with one concrete example."
  It produces 96 tokens of free prose.
- **edit**: rename a variable in a 7-line Python function and return only the code. The answer copies the prompt.
  It is 45 tokens on Qwen3 and 50 on OLMoE.

The watchdog's rebalancing was paused, so each row is the plan as loaded. Weights sat on soonRICO. At the end of
these runs the drive was on a 5 Gb/s link: iostat showed 340 MB/s on a cold load, not the 39 MB/s of 11-02.
Streamed bytes came mostly from the macOS file cache. Other apps used the Mac throughout, with 1.3–8.7 GB
available. tok/s therefore spread widely; compare tokens, hit rates and read waits first.

**Read path.** `preadv` into one MLX buffer, 1 GiB from the file cache, best of 5, in the 8 MB chunks the streamer
uses. These are the ranges over two runs:

| Threads | 1 | 2 | 4 | 8 | 12 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| GB/s | 6.5–7.3 | 11.3–12.3 | 16.4–17.0 | 18.9–21.0 | 19.4–21.4 |

**Synthetic checkpoints** (`bench/bench_offload.py`: random 4-bit qwen3 / qwen3_moe models, no download).

- **Exactness.**
  - Dense, 8 blocks: streamed with 3, 0 or 6 resident at read-ahead 0 / 1 / 2, the last-position logits max |Δ| was
    0 and the greedy tokens were identical.
  - Resident-layer drafting gave identical tokens.
  - Rebalancing to 0/8 resident and back to 6/8, and a standby controller on a resident load, gave |Δ| 0.
  - MoE, 32 experts, top-4, at 6 / 12 / 4 slots: the tokens were identical, with hits of 65–70 / 79–82 /
    43–45%. Resizing 8 → 18 slots kept them.
  - Auto plans at room for 50% and 15% of the weights: the tokens were identical. MoE logits were within 1.1e-6
    throughout, and dense logits were exact.
- **Read-ahead.** 12 blocks of 26 MB, 4 resident (0, 1, 2, 11 by influence), 32 tokens. The ranges cover two
  runs (05:28, and 06:50 after the per-expert change):

| Setting | tok/s | Read wait per 32 tokens |
| :--- | ---: | ---: |
| all 12 resident | 183.3–185.3 | — |
| read-ahead 0 | 39.1–40.3 | 0.41–0.42 s |
| read-ahead 1 | 49.4–51.5 | 0.04–0.06 s |
| read-ahead 2 | 52.9–53.8 | 0.01 s |

**Dense: Qwen3-4B-4bit** (2.11 GB, 36 blocks of 54 MB). Streamed bytes are re-read every pass, 1.1–1.7 GB per token.

| Room for | Resident blocks | Read-ahead | Drafts | explain tok/s | edit tok/s | Tokens vs resident | Read wait (explain) |
| :--- | :--- | ---: | :--- | ---: | ---: | :--- | ---: |
| all | 36 | — | — | 26.8 | 28.0 | — | — |
| 50% | 14 (0, 1, 4–14, 35) | 1 | off | 5.6 | 8.0 | identical | 4.2 s |
| 50% | 15 | 0 | off | 6.2 | 6.0 | identical | 9.0 s |
| 50% | 13 | 2 | off | 7.3 | 7.3 | identical | 0.4 s |
| 50% | 14 | 1 | auto | 6.8–8.0 ¹ | 13.5–22.3 (28/45 drafted) | edit identical, explain ² | 1.1–1.6 s |
| 25% | 4 (0, 6, 9, 35) | 1 | off | 6.4 | 6.4 | identical | 1.7 s |
| 25% | 4 | 1 | auto | 6.0 (8/96 drafted) | 14.6 (28/45) | edit identical, explain ² | 1.0 s |

¹ Twice, the first drafted reply after a load ran at 1.5–2.2 tok/s and waited 35–57 s on reads: 12 rounds took
over 50 ms, the longest 3 s. Both runs came within 20 minutes of the test download finishing on the same drive.
Afterwards the file cache (`mincore`) and the drive (`iostat`) were measured during three fresh loads. The first
replies then waited 1.1–1.4 s, like the later ones, while up to 1 GB of dropped blocks came back from the drive.
The cause was not pinned down; contention on the drive (the download, or indexing of the new files) is the likely
one.

² Identical up to token 29, then a different wording: "In chaining," against "In **chaining**,". At that position
the two candidates' logits are exactly equal (top-2 margin 0.0000). Positions verified in one pass round differently
from positions decoded one by one, so the tie broke the other way. The drafted run's verify chunks, replayed on the
fully resident model, gave the drafted tokens exactly (`bench/bench_offload_drafts.py`). So streaming changes
nothing, and the difference comes from batched verification, as with prompt lookup ("Other checks").

- **Read-ahead** cuts the read waits of a 96-token reply from 9.0 to 4.2 to 0.4 s (read-ahead 0 / 1 / 2). Each
  extra ring buffer costs one resident block (15 / 14 / 13).
- **Drafting from the resident layers** helps output that copies the prompt: 28 of 45 tokens from drafts, 1.7–2.3×
  tok/s against drafts off in the same run. On free prose 8–9 of 96 drafts were accepted, roughly break-even.
- **Influence-picked vs first-n resident blocks**: with 14 resident, at read-ahead 1 with drafts on, the sets
  accepted 8 and 9 of 96 (explain) and 28 and 28 of 45 (edit). Qwen3-4B's influence is flat: block 0 is 0.90, the
  last 0.10, the rest 0.03–0.14. The two sets share 12 of 14 blocks, so this model cannot tell them apart.

**MoE: OLMoE-1B-7B-0125-Instruct-4bit** (3.63 GB; 16 MoE layers of 64 experts, top-8, 3.3 MB per expert). With
experts cached, the chat drafts from prompt lookup: explain 3/96 tokens, edit 33/50.

| Slots per layer | Lookahead | explain tok/s · hits | edit tok/s · hits | Tokens vs resident | Prefetched (used) |
| :--- | ---: | :--- | :--- | :--- | :--- |
| 64 (resident) | — | 96.8 | 99.1 | — | — |
| 32 (auto, room for half the experts) | 1 | 17.7 · 89% | 32.4 · 79% | identical | |
| 16 | 0 | 8.0 · 40% | 15.1 · 33% | identical | — |
| 16 | 1 | 6.0 · 48% | 8.3 · 35% | identical | 2,721 (76%) |
| 16 | 2 | 7.8 · 48% | 23.6 · 35% | identical | 3,560 (64%) |
| 8 | 0 | 10.1 · 15% | 20.3 · 2% | identical | — |
| 8 | 1 | 7.2 · 30% | 18.2 · 3% | identical | 4,348 (83%) |
| 8 | 2 | 7.2 · 29% | 13.9 · 3% | identical | 4,653 (75%) |

- **Router-ahead prediction** raises hits from 38 to 45% at 16 slots and from 12 to 24% at 8 (totals over both
  prompts). The tok/s columns do not follow, because a miss read from the file cache costs about 0.2 ms. They are
  dominated by the per-layer sync on router indices and by the load from other apps.
- **Checkpoint layout.** This checkpoint stores one tensor per expert (`mlp.experts.{e}.*`), which mlx-lm stacks on
  load. The rows above copied every layer's experts to the fast folder first (3.4 GB on the internal disk). Since
  then the expert cache reads per-expert tensors straight from the shards. 16 slots at lookahead 1 gave the same
  tokens, hits (45%) and prefetches (2,721, 76% used) with no copy, at 8.7 / 20.5 tok/s. A standby controller now
  also attaches to this layout: on a faked shortage it installed 8/64 slots on a resident load, with identical
  tokens.
- **Plain decoding and grouped prefill** (2026-11-22/23). The rows above ran with prompt-lookup drafts on. Plain
  decoding (Offload Drafts off, the A1+A2 gate, `tests/gpu/neon_m1_a1a2_expert_pool.py`) left the resident text at
  token 90 of 96 on *explain* at 16 slots, on a near-tie (13.414 against 13.398). Cause: cached expert calls took
  other MLX matmul kernels than the resident call (DESIGN.md → Memory, expert cache). Every cached call now takes the
  resident call's kernels, and every row of the gate matches the resident output, OLMoE and Ling-3.0-tiny alike:
  plain decoding at 32, 16 and 8 slots and a second turn, grouped prefill under and over 64 pairs (logits
  bit-identical), drafted runs replayed on the resident model, and for Ling (18 linear-attention layers) the
  recurrent state after forced and real draft rejections (max difference 0.0). Prefetch 1, 96 tokens, explain /
  edit tok/s, median of three interleaved runs (expert cache, pooled bank, expert cache, …; 2026-11-23, after
  the pooled bank's planning and window fixes in Neon's round M2):

  | Model | Slots | Expert cache | Pooled bank (`BISTRO_EXPERT_CACHE=pooled`) | Pooled / cache |
  | :--- | :--- | :--- | :--- | :--- |
  | OLMoE | 64 (resident) | 121.5 / 120.6 · 3.76 GB | | |
  | OLMoE | 32 | 23.9 / 34.5 · hits 88% | 49.7 / 50.4 · hits 90% · 2.01 GB | 2.08 / 1.46 |
  | OLMoE | 16 | 23.8 / 23.3 · hits 83% · 2.01 GB | 26.9 / 28.5 · hits 86% · 1.16 GB | 1.13 / 1.22 |
  | OLMoE | 8 | 23.4 / 22.5 · hits 77% · 1.15 GB | 25.4 / 24.5 · hits 80% · 0.73 GB | 1.09 / 1.09 |
  | Ling-3.0-tiny | 128 (resident) | 93.3 / 93.0 · 4.26 GB | | |
  | Ling-3.0-tiny | 32 | 37.6 / 34.1 · hits 84% · 2.40 GB | 36.7 / 33.1 · hits 86% · 1.49 GB | 0.98 / 0.97 |
  | Ling-3.0-tiny | 16 | 23.8 / 29.1 · hits 78% · 1.50 GB | 30.0 / 27.9 · hits 80% · 1.03 GB | 1.26 / 0.96 |
  | Ling-3.0-tiny | 8 | 14.6 / 14.9 · hits 72% · 1.04 GB | 16.5 / 15.7 · hits 75% · 0.80 GB | 1.13 / 1.05 |

  The three runs of a row lie within a few percent of each other (interquartile range 0.1–3.7 tok/s); single runs
  the day before had moved by up to 50% with identical hits. Memory is the peak during decoding (the cache's first
  row after the resident load read 3.7 GB at OLMoE 32 slots and is left out). Per token, waiting on each layer's
  router indices is 70–75% of the time in every row (OLMoE at 32 slots: 31.8 of 41.9 ms with the cache, 15.5 of
  20.1 ms pooled), against 2–16 ms of reads and 1–7 ms of planning: the per-layer sync, not the disk, sets the pace.
  The pooled bank's 2× at 32 slots is its optimistic window running layers without that sync. Ling loads through
  `mlx_compat`: mlx-lm 0.32.2 refuses its quantized `kv_b_proj`, and the checkpoint names its stacked experts and
  short convolutions differently. Its router (a gate holding a bare weight matrix) predicts experts since round M2.

**llama.cpp `--fit`** (b12064, Qwen2.5-0.5B-Instruct Q4_K_M, 469 MB, "Count from one to ten.", 40 tokens):

| Room | Arguments | Placement (log at `-lv 4`) | tok/s |
| :--- | :--- | :--- | ---: |
| real (7.5 GB free) | `--fit on --fit-target 4445`–`5626` | "no changes needed", 25/25 layers on Metal | 134.4 |
| faked 0.15 GB | `--fit on --fit-target 11974` | device target 149 MiB, 1/25 layers on Metal | 94.7 |

The fitted run's greedy text differs from the first words ("Sure! Here are…" against "Sure, here are…"), as CPU
and Metal kernels round differently.

**EntroLLM check.** The stored 4-bit codes of Qwen3-4B-4bit `layers.7.mlp.down_proj` carry 3.709 of 4 bits.
Ideal entropy coding would make them 7.3% smaller (scales and biases not counted), and zlib-6 gives 1.068×.

## Reproduce

```bash
cd /Users/SOON/Free_SLM_Bistro && local_mlx/bench/run_all.sh
```

The offload checks run apart from `run_all.sh`. The synthetic one needs no download (about 0.4 GB of models are
built in the folder given):

```bash
cd /Users/SOON/Free_SLM_Bistro/local_mlx && .venv/bin/python bench/bench_offload.py /tmp/bistro_offload
```

The real-model checks need the three models named in their docstrings in the Hub cache (6.1 GB):

```bash
cd /Users/SOON/Free_SLM_Bistro/local_mlx && HF_HUB_OFFLINE=1 .venv/bin/python bench/bench_offload_real.py
```

```bash
cd /Users/SOON/Free_SLM_Bistro/local_mlx && HF_HUB_OFFLINE=1 .venv/bin/python bench/bench_offload_drafts.py
```

It needs `mlx-community/Qwen3-0.6B-4bit`, `Qwen3-0.6B-bf16` and `Qwen3-1.7B-4bit` in the Hub cache (about 2.3 GB),
and it writes the measured bandwidth to `settings.json` (`bw_gbs`), which the chat's share-of-ceiling readout uses.

The kernel table needs no download (arguments: layers per scheme, then thread counts):

```bash
cd /Users/SOON/Free_SLM_Bistro/local_mlx && .venv/bin/python bench/bench_cpu_quant.py 3 4 8
```

The MPS attention table needs no download either:

```bash
cd /Users/SOON/Free_SLM_Bistro/local_mlx && .venv/bin/python bench/bench_mps_attention.py
```


## Harness validation and representations (2026-11-04)

These checks use the existing BAAI checkpoints in the user's internal Hub cache, read only. No weights were
downloaded. BGE-reranker-base's missing config metadata (799 bytes) was fetched into an owned temporary folder
with symlinks to the existing weights and tokenizer. The numbers below are one warm batch of three short inputs,
measured after one warm-up, and are correctness/latency smoke checks rather than a throughput study.

| Checkpoint / backend | Warm batch latency | CPU agreement |
|---|---:|---|
| bge-small-en-v1.5 / CPU fp32 | 6.74 ms | reference |
| bge-small-en-v1.5 / MPS fp32 | 8.76 ms | max absolute vector error 2.16e-7; mean cosine 1.0 |
| bge-small-en-v1.5 / MLX fp32 | 8.67 ms | max absolute vector error 3.13e-7; mean cosine 1.0 |
| bge-reranker-base / CPU fp32 | 24.22 ms | ordering 0, 2, 1 |
| bge-reranker-base / MPS fp32 | 15.59 ms | same ordering; max score difference 4.14e-7 |

The embedding test found a real loader issue: the installed mlx-embeddings default used mean pooling, while
BGE-small's `1_Pooling/config.json` specifies CLS. Before retaining that metadata, mean vector agreement was only
0.952. The adapter now preserves checkpoint pooling; all three backends agree as shown above. This matters for
retrieval semantics and cannot be inferred from matching embedding dimensions.

A real two-document MLX RAG index ranked the relevant animal passage first for “Where do kittens sleep?”
(cosine 0.81665 versus 0.32926 for the finance passage). HTTP `/v1/embeddings` returned two 384-dimensional
vectors, and `/v1/rerank` placed the relevant passage first on MPS. These examples validate the route, scoring
head and source attribution; they do not establish retrieval quality on a held-out corpus.

The harness suite (`python -m unittest discover -s local_mlx/tests -v`) passes 20 tests, including real MCP
stdio/HTTP modern and legacy connections; skill resources/scripts/timeouts; local favorites and mocked additive
Hub sync; typed token masks on CPU/MPS/MLX; actual tiny torch/MLX constrained generation; mixed tool/final-schema
regression; stateful headless generators; DAG dependency/rollback checks; and transactional retrieval rebuilds.
Browser checks confirm the monitor keeps the same table and SVG nodes across metric changes and stops rendering
while hidden. The searchable skill menu and Hub search-to-BISTRO handoff were exercised in the browser.

Current added dependencies: Gradio 5.50.0, Pydantic 2.12.3, MCP 2.3.0, XGrammar 0.2.8, mlx-embeddings 0.1.0.
MLX 0.32.4, mlx-lm 0.32.2 and torch 2.15.0 remain the measured runtime versions. The UI/native dependency
conflict is now resolved with separate application layers as described below. Continuous batching and
DFlash/MTP still require implementation and evidence in the full harness ledger.

Raw representation results: `bench/results/2026-11-04-representations.json`.

## Native multimodal and distribution checks (2026-11-04)

`bench/bench_native.py` creates a tiny real LLaVA architecture (vision tower, projector and language layers)
with random safetensors weights and a 16 × 16 image. It downloads no checkpoint. The test validates the
processor/device/decoding boundary; its random text and latency are not model-quality or throughput results.

| Check | Measured result |
|---|---|
| Exported native runtime | mlx-vlm 0.7.11, Pydantic 2.14.2, MLX 0.32.4, mlx-lm 0.32.2 |
| Exported UI runtime | Gradio 5.50.0, Pydantic 2.12.3, MCP 2.3.0 |
| Image prompt count | 52 tokens, matching generation's processor count |
| JSON Schema and Python Pydantic class | Both produce exactly `{"answer":"red"}` under token constraints |
| Streamed vs resident language layers | Identical tokens; 20,736 bytes read from safetensors shards |
| Wired memory disabled | Native worker reports zero wired bytes |
| Same tiny LLaVA weights, CPU vs MPS | max absolute logit difference 6.52e-8; actual image generation runs on MPS |
| Native decision-head fixture | left 0.880797, right 0.119203; native probabilities retained |

The two-layer fixture fits within the streaming buffer ring, so it proves correctness and actual reads,
not a reduction in peak memory. The decision fixture is a custom scoring-head contract, not a trained
decision-quality benchmark. Audio/video families and native vision-training require broader model coverage.

The packaged CLI's runtime check confirms the native process uses mlx-vlm 0.7.11 rather than the UI layer's
older optional dependency. A native shell launch served all eleven tabs in 13.48 seconds on the first run.
That run exposed first-import writes from Gradio and the CLI's Python bootstrap; both were moved to build-time
or disabled. The corrected app opened in **13.18 seconds**, served all eleven tabs, closed with its server, and
passed `codesign --verify --strict` after use. Its bundled CLI also rebuilt a complete external UI/native stack,
verified both applications and selected it through an atomic file outside the app. No system environment or
model cache was changed by this check. The private build-tool venv costs 66 MB; compute files use APFS clones
and export hardlinks in the test workspace rather than independently installed copies.

Raw fixture results: `bench/results/2026-11-04-native.json`. The exported stack and ad-hoc app are local
validation artifacts; Developer ID notarization and a complete per-family release audit remain open.

The official **google-genai 2.8.0** client also completed typed JSON (`{"ok":true}`), SSE streaming of the same
JSON, and token counting (4 input tokens) against a local tiny GPT-2 fixture on MPS. It used the actual local HTTP
routes, tokenizer, grammar mask and model generation; no hosted inference or weights were used. HTTP fixtures
cover multiple candidates, media turns, function call/result IDs, legacy Google Schema spelling, recursive refs,
authentication and errors. Raw SDK results: `bench/results/2026-11-04-google.json`.

This test found that word-buffered torch text output could make TTFT include several generated tokens and
inflate decode speed. Serving now times the first token in the streamer's `put`, before any word buffering.
The delayed-word regression tests this directly. These tiny-fixture latencies are wiring checks, not speed claims.

## Runtime footprint, 2026-11-05

Lossless APFS compression retained all 14,010 Torch package file hashes while reducing real allocation from
623.30 to 245.65 MB. `libtorch_cpu.dylib` alone fell 421.82 → 134.98 MB with the same bytes and a valid strict
signature. After removing only regenerable bytecode with matching sources, the working Torch directory occupies
228.68 MB. CPU/MPS training, GQA/SDPA backward, KleidiAI INT4, custom C++/Metal kernels, profiling and actual
TorchInductor compilation passed. Stock and compressed installations needed the same process-local system
libc++ fallback path for the compiler check; the initial failure is retained in the results.

The full venv fell from 2.126 GB to about 0.901 GB after compression and bytecode cleanup. At that checkpoint the
entire project was about 1.94 GB, including about 0.99 GB of preserved pre-existing reference repositories.
The user subsequently clarified that local_mlx's baseline fits the intended budget, with modest growth acceptable
for features. Redundant bundle/export/build/update-test trees have been removed. The real
HTTP app assembled eleven tabs in 19.26 s from the compressed env, and its test server was reaped. Final unit
suite: 45 tests in 5.078 s; strict app/dylib signatures pass. These are disk/capability/startup measurements,
not model tok/s or cold-cache performance claims. See `docs/PYTORCH_FOOTPRINT.md` and
`bench/results/2026-11-05-footprint-checks.json` for evidence and remaining packaging work.

The subsequent goal audit found that cleanup had also removed the selected native mlx-vlm 0.7.11 export.
`packaging/native_overlay.py` restores its eight dependency differences in a dedicated 158 MB `.native` venv,
sharing the existing Torch/MLX pool while keeping the UI's Pydantic unchanged. The native image/guided/decision/
offload fixture was rerun: streamed tokens match resident, constrained JSON completes, native scoring returns
the expected probabilities, and CPU/MPS max absolute logit difference is 8.94e-8. No weights were downloaded;
fixture files and workers were removed. Raw result: `bench/results/2026-11-05-native-restored.json`.

## Shared workspace and idle interface (2026-11-05)

Measured on this M3 with the user's other applications still open. Physical footprint is macOS
`proc_pid_rusage` physical footprint; RSS is listed separately. These numbers cover the Python interface
process, not the WKWebView/browser process or a loaded model's execution process.

| Stage | Physical footprint | RSS |
|---|---:|---:|
| Gradio imported alone | 119.9 MiB | 138.8 MiB |
| Original full backend imports | 433.0 MiB | 510.2 MiB |
| Original complete idle UI | 481.9 MiB | 581.2 MiB |
| Lightweight UI after real load/chat/quantization/training tests, runtime unloaded | 208.1 MiB | 114.0 MiB |

The latter is a five-sample median with the full monitor open: about **57% less physical footprint**.
The live host confirms zero imports of Torch, Transformers, MLX, SciPy and TRL, and no execution children
remain after unload. Gradio still costs memory; this is not a claim of a zero-cost interface. Initial layout
construction runs in a short-lived builder and is cached by source/Gradio/settings fingerprint. That first
build can briefly use the former backend footprint before returning it.

Execution now starts on demand: the real protocol run's cold model actions took about 9–10 seconds, mostly
framework/UI-worker initialization; warm tiny-fixture replies and explicit-template exports were sub-second.
This exchanges idle RAM for cold-action latency. The tiny random Llama fixture (two layers, hidden size 64,
0.08M parameters, 323 KB safetensors) is a protocol/correctness test, not a throughput or language-quality
benchmark. No checkpoint or dataset weights were downloaded for these checks.

The real Gradio handler protocol verified the submit→generate chain, selected Torch-CPU retention, SFT JSONL
and CPT CSV with two turns, export after worker release, local CPU dynamic INT4 save/reload with identical
greedy text, MLX 4-bit save/reload with identical greedy text, a two-step LoRA job with automatic registration
and attachment to the next chat, and explicit original deletion retaining the standalone quantized output.
The last deletion removed the owned 334,913-byte test source only. The complete protocol contains 41 actions.

The browser pass caught a second layer of Gradio streaming deltas corrupting chat messages; Session.stream
now sends full message snapshots to the UI boundary, with one delta encoder at the outer server. Its regression
test and the complete **58-test suite** pass. Generic processing overlays are hidden; the custom helix dialog
uses real byte/step/token counters, unknown totals remain indeterminate, and final progress is flushed before
an idle worker exits. Model-specific controls were checked from the actual Zarya-1.7B and ZaryaOrthrus-1.7B
source/config/card metadata, without downloading their weights.

Raw evidence: `bench/results/2026-11-05-idle-before.json`, `2026-11-05-idle-after.json`,
`2026-11-05-workspace-protocol.json`, and `ui-2026-11-05/`. These checks preserve existing runtime features;
they do not establish universal pretrained-model coverage or zero performance cost from filesystem compression.

## Restored identity, shared Courses and progress (2026-11-06)

The original functional titles, co-titles and ◉ glyphs are retained; MANAGER is the sole utility tab. Measurements
below concern UI/state integration on the same M3, with the locally generated 82,240-parameter Llama fixture.
They establish wiring and recovery, not language quality or throughput on a trained model. No model weights or
libraries were downloaded for this work and no Course was uploaded to the Hub.

| Check | Observed result |
| :--- | :--- |
| Desktop, 1440 × 900 | All six original-titled tabs occupy one row; computed tab font 17.28 px. Send fits inside the window (bottom 858 px). |
| Narrow, 900 × 850 | Original titles stay on one horizontally scrollable row; MANAGER remains directly reachable. Conversation precedes the control column. |
| Menu polling | Typed `Qwen` filter, expanded menu and keyboard focus survive 3.5 seconds of timers. Unchanged polling returns only skips. |
| Local Recipe | Creative writing changes seven visible dials (temperature 1.0, max tokens 2048, etc.), keeps model selection, opens no progress popup and starts no execution worker. |
| Course restore | Conversation and module controls restore on opening/relaunch; a saved temperature of 0.23 returns after changing it to 0.99. No weights load during restore. |
| Cross-module protocol | 17 real handler calls pass: chat, two-step LoRA, both step checkpoints, automatic adapter registration/selection, unload/restart, real embeddings, semantic search and Course context in later chat. One conversation identity survives execution-process restarts. |
| Two-step CPU LoRA | 2.98 s through the existing trainer API, with checkpoint-1 and checkpoint-2 in the same Course as the chat and adapter. |
| Cached-model Course indexing | 8.14 s cold in the full protocol run, including framework startup; actual vectors have 64 dimensions. |
| Warm semantic search | 0.174 s after indexing, versus 7.88 s when the worker was previously released between these actions. The representation worker now has an 8-second idle grace period, then releases. |
| Transfer progress | A loopback HTTP transfer displays actual bytes/total, percentage, source, runtime, destination and a filled progress bar; 8,388,608 bytes match SHA-256. Both files are removed afterward. |
| Initial RAM reading | Shown 207 MiB versus measured host 207.1 MiB, with no ML frameworks imported. Initial telemetry now samples the host instead of replaying the full-framework layout exporter’s memory. |
| Lightweight host | `ui-host.json` reports no Torch, Transformers, MLX, SciPy or TRL imports after the protocol. Settled interface readings in browser checks were about 186–215 MiB; execution/model memory remains a separate process. |
| Focused regression tests | 34 pass: 21 project/UI/backup, 11 workspace and 2 monitor. |
| Backup tests | Mock Hub API validates both opt-ins, private visibility, Course ownership, JSONL/embedded/both, Pro-only separately opted-in checkpoints and credential exclusion. No live upload is claimed. |

The real generation path is tested in the browser; its progress stays accessible under Activity without covering
the streamed reply. Short/background metadata work and Recipes do not trigger a modal. The live runtime label
uses the model's actual Torch device when a stock loader lacks facade metadata. A stale/dead worker cannot supply
the active runtime label.

Reproduce the owned-data protocol:

```bash
local_mlx/.venv/bin/python local_mlx/bench/create_workspace_fixture.py /tmp/bistro-course-check/data/lms/tiny-fixture
BISTRO_LOCAL_ROOT=/tmp/bistro-course-check/data \
BISTRO_SETTINGS_DIR=/tmp/bistro-course-check/settings \
BISTRO_FAST_DIR=/tmp/bistro-course-check/fast \
BISTRO_OPEN_BROWSER=0 PORT=7886 local_mlx/run.sh
# In another terminal, with the same BISTRO_* variables:
local_mlx/.venv/bin/python local_mlx/bench/check_identity_courses.py --url http://127.0.0.1:7886 \
  --root /tmp/bistro-course-check --out /tmp/bistro-course-check/results.json
local_mlx/.venv/bin/python local_mlx/bench/check_transfer_progress.py --seconds 30
```

Browser proof is under `bench/results/ui-2026-11-06/`. Private Hub commits are intentionally mocked; a proper
cached embedding checkpoint is needed for useful semantic retrieval. The tiny fixture verifies real vector
computation and integration, not retrieval quality. Existing kernel/quantization benchmarks above remain separate.

Cleanup for this run removed **15.04 MiB** of owned fixture/layout files, including the earlier workspace fixture. The controlled-transfer files and disk-probe files were removed by their own cleanup handlers. No libraries or model weights were downloaded.

## Readable monitor and native idle check · 2026-11-06

The desktop total now measures the validated native window, Python UI host, its workers and WebKit helpers
attributed to that exact window by macOS. An ambiguous/debugger-owned WebKit group produces a labelled subtotal.
An unrelated Notes WebKit group was excluded during the live check. Missing process counters stay unavailable;
RSS is never substituted into a supposedly measured memory-charge total.

This exposed unnecessary idle work in the Swift shell: its once-per-second health request fetched the entire
**2,818,402-byte** root page. It now requests Gradio's **31-byte** `/gradio_api/app_id` response instead. Startup,
server restart detection and the full UI remain on the existing paths.

A normal LaunchServices launch of an isolated live-source app used the existing venv. No model was loaded, no
execution worker remained, the monitor was closed, and the extra preview browser was disconnected. Each run had
a 15-second warm-up and ten two-second CPU-rate intervals (11 memory samples). Six component processes were
identified. Neither run's Python UI host imported Torch, Transformers, MLX, SciPy or TRL.

| Native health request | Median tracked memory charge | Observed range | Mean CPU, share of all eight cores |
| :--- | ---: | ---: | ---: |
| Full interface page every second | 560.4 MiB | 521.9–589.8 MiB | 1.86% |
| Small app-ID response every second | 471.4 MiB | 445.7–512.5 MiB | 0.40% |

One end-of-run sample after the change:

| Component | macOS memory charge | Resident pages (RSS) |
| :--- | ---: | ---: |
| Python interface | 203.4 MiB | 257.9 MiB |
| Native macOS window | 30.6 MiB | 97.7 MiB |
| Web graphics helper | 13.8 MiB | 49.7 MiB |
| Web network helper | 8.9 MiB | 34.0 MiB |
| Web page renderer | 181.6 MiB | 363.2 MiB |
| Second web-content process | 7.5 MiB | 23.0 MiB |
| **Tracked memory charge** | **445.8 MiB** | **Do not sum: shared mappings can overlap** |

These are macOS process-accounting charges, including app-owned compressed memory, rather than a count of
uncompressed private RAM alone. The whole-Mac app/wired/compressor readings and swap belong to a separate scope.
The short ordered A/B shows lower idle CPU and an observed lower memory charge; compression, other apps and
allocation histories were not controlled sufficiently to establish a universal memory bound or exact saving.
Full sample data: `bench/results/2026-11-06-idle-monitor.json`.

Browser checks cover in-place keyboard/pointer definitions, explanations remaining open and focused across live
updates, explicitly separated system/app/storage readings, and the automatic temporary-file disk test. The
monitor explains that those tests themselves add file I/O; rates and cumulative counters do not identify exact
files, cache hits, download speed or which app caused system swap. No model weights or libraries were downloaded.

Cleanup removed **5.88 MiB** across 62 owned fixture files/folders. The isolated native app, Python host and
identified WebKit helpers exited; no owned test process remained. The preview was blanked/closed before stopping
the server. Only the measurement JSON and small screenshot evidence were retained.

## Unified engine smoke on M3 · 2026-11-19

SmolLM2-360M-Instruct, 802-token repeated railway prompt, maximum 32 new tokens, greedy. Timings are single
runs through `engine.generate.stream` on the local 16 GiB M3. First-token times compare the initial prompt with
an 803-token follow-up that reused 794 tokens. Decode rates exclude MLX's post-generation cache write.

| Route | First-token time, initial / reuse | Decode (tok/s) | Observed cache |
| --- | ---: | ---: | --- |
| MLX full precision | — | 101.2 | 40.0 MiB |
| MLX hot prefix | 0.266 / 0.093 s | 102.9 | 794 reused, identical greedy replay |
| MLX gzip SSD prefix on soonRICO | 0.296 / 0.996 s | 99.6 | 794 reused, identical greedy replay |
| MLX 8-bit KV, start 64 | — | 89.4 | 21.25 MiB, lossy |
| MLX gated prompt lookup | — | 226.0 | 23 draft tokens accepted, identical greedy replay |
| Torch CPU full precision | — | 39.8 | — |
| Torch CPU hot prefix | 4.771 / 0.108 s | 41.6 | 794 reused, identical greedy replay |
| Torch CPU 4-bit Quanto KV, start 64 | — | 2.7 | 27 generated tokens, lossy |
| Torch CPU gated prompt lookup | — | 75.5 | identical greedy replay |

The repeated prompt favours lookup. These numbers establish a gain on this prompt and no general speedup claim.
Gzip storage is lossless and slower to restore than recomputing this prompt on the tested external drive.
Quanto's packed cache trades substantial decode speed for reduced storage and remains opt-in.

A repeat MLX run exercised a 256-token rotating window. It generated 32 tokens at 106.2 tok/s with a
10.0 MiB cache. The full-precision unbounded cache in the same run held 40.0 MiB at 103.4 tok/s.
The window drops older positions and is marked lossy.

The quantized weight-load smoke used separate processes. SmolLM2-360M MLX Q4 held 203,614,080 tensor bytes
and produced 74.8 / 68.9 tok/s on first load / reopened artifact for the Paris answer. Torch weight-only
INT8 produced 57.8 / 53.0 tok/s. These are seven- and eight-token checks. The longer Qwen3-0.6B reference
rates in the earlier weight-format table are better suited for comparing weight precisions.

For the monitor, 30 calls sampling memory and GPU averaged 21.10 ms wall and 20.47 ms combined process and
child CPU before the in-process readers. The same loop afterwards averaged 0.064 ms wall and 0.060 ms process
CPU with zero child CPU time. The comparison is elapsed time per monitor sample.

The fixed eight-prompt `tests/engine/quant_probe.py` distribution check measured MLX Q4 at 203,614,080
tensor bytes versus 723,642,240 stored BF16 tensor bytes. Mean final-position KLD was 0.179412 nats and
the top token matched on 8/8 prompts. This checks eight next-token distributions.

Torch CPU self-speculation (early exit, draft length 3, single short Paris prompt) matched greedy output at
21.4 tok/s versus 53.2 tok/s for plain decode. Inductor compilation in this environment attempted a dynamic
library load which could not resolve `@rpath/libc++.1.dylib`. The production route retried the same turn with
eager decoding and returned the same answer. No compiled Torch throughput is reported.

## Compressed KV cache: fused K8/V4, v1 and v2 · 2026-11-23

SmolLM2-360M-Instruct, M3, `tests/gpu/neon_m1_b1_k8v4_v2.py` (results in `tests/gpu/neon_m1_b1_results.json`;
`kernels/kv.py` carries the same figures as each format's evidence). Keys at 8 bits, values at 4. Both formats
agree with fp16 on every top-1 token of the probe (KL 1e-4, MLX and MPS), and every synthetic parity shape passes the
strict check. Prefill / decode tok/s, one pass per format in the order shown (fast formats first):

| Backend | Context | fp16 | `fused_k8v4` (v1) | `fused_k8v4_fast_prefill` | `fused_k8v4_v2` |
| :--- | :--- | :--- | :--- | :--- | :--- |
| MLX | 4K | 2,769 / 64.6 | 467 / 38.6 | 2,658 / 37.4 | 2,672 / 51.5 |
| MLX | 8K | 2,196 / 52.3 | 254 / 33.3 | 2,050 / 33.3 | 2,043 / 55.0 |
| PyTorch MPS | 4K | 2,579 / 60.2 | 443 / 47.2 | 2,417 / 42.9 | 2,238 / 74.0 |
| PyTorch MPS | 8K | 1,791 / 43.7 | 226 / 38.9 | 1,458 / 32.1 | 1,489 / 64.0 |

v2 decodes faster than fp16 on MPS and level with it on MLX, with keys at half and values at a quarter of fp16's
size (plus group scales). Passes in one
process move each other's numbers: three interleaved 8K prefills on MPS gave fp16 1,997 and v2 1,956 tok/s (98%),
with spreads under 2 tok/s, where the single pass above reads 1,489 against 1,791. An earlier pass that ran v2 after
v1 read 936 against 1,995. Unpacking the cache costs 0.2 of 6.7 ms per 8K attention call (synthetic, bf16), and v2
holds 97% of fp16's attention speed from 1K to 8K. The MPS tuner chooses `fused_k8v4_v2` for every synthetic decode
shape under its strict profile.

## MoE expert cache router-sync optimization · 2026-11-24

Paired interleaved comparisons against the `37c4613` baseline on the 16 GB Apple M3 (`tests/gpu/neon_m1_a1a2_expert_pool.py`,
receipts `tests/gpu/neon_n3_{olmoe,ling}_v4_results.json`, `neon_n3_*_v5_*.json`, and `neon_n3_*_v6_*.json`). Models:
`mlx-community/OLMoE-1B-7B-0125-Instruct-4bit` (16 MoE layers, 64 experts, top-8, resident 113.1 tok/s) and
`rapid-mlx/Ling-3.0-tiny-MLX-4bit` (hybrid `bailing_hybrid`: 23 MoE layers, 128 experts, top-8, 18 linear-attention
`ArraysCache` + 6 KV layers, resident 83.2 tok/s). Each arm loads fresh, runs a 16-token untimed warm lead (or full
Turn 1 warm-up for all-hit), and times 40 greedy decode tokens in Latin-square balanced order under
`perf.measurement.Measurement` (`looks=(9, 12, 15)`, extended to `(9, 12, 15, 20, 25, 30)` for the noisy OLMoE `off`
parity rows, `relative_width=0.10`, `error=0.05`, stopping when `Measurement.decide` leaves `open`: `above` if `low > 1`,
`below` if `high < 1`, `equal` if resolved and spanning 1).

**Correctness (`oracle_failures=[]` across all v4, v5, and v6 runs):**
- Every timed decode across every slot budget (`all-hit`, `32`, `16`, `8`), cache mode (`legacy`, `pooled`), and flag
  profile matched resident greedy tokens identically.
- Grouped prefill (`< 64` total pairs and `>= 64` pairs with `< 64`-pair subgroups) had max logit diff `0.0` in all six
  modes; Ling's forced-rejection hybrid rollback matched plain resident decode bit-for-bit (`ArraysCache` max diff `0.0`
  over 18 layers); pooled prompt-lookup drafts replayed identically against the resident model on both models.

**Paired ratios vs `37c4613`** (`cand_tps / base_tps`, median `[low, high]`):

| Model · cache · slots | Profile | Decision | Median [interval] | n | Base → Cand tok/s | Syncs/tok | Receipt |
| :--- | :--- | :--- | :--- | ---: | ---: | ---: | :--- |
| OLMoE · legacy · all-hit (64) | `default` / `sync_only` | **above** ×2 | **2.555 [1.328, 3.527]** · **1.614 [1.450, 4.035]** | 9 / 9 | 32.5→95.3 · 44.8→100.8 | 16.0 → 1.0 | v6 / v5 |
| Ling · legacy · all-hit (128) | `default` / `sync_only` | **above** ×2 | **1.593 [1.167, 4.930]** · **1.621 [1.600, 1.828]** | 9 / 9 | 44.4→76.8 · 52.0→84.2 | 23.0 → 1.0 | v6 / v5 |
| OLMoE · pooled · all-hit (64) | `sync_only` / `default`† | above / equal | 1.041 [1.021, 1.081] · 1.040 [0.984, 1.062] | 9 / 9 | 104.2→108.4 · 106.7→110.9 | 1.07 → 1.0 | v5 / v6 |
| Ling · pooled · all-hit (128) | `sync_only` / `default`† | above / open | 1.047 [1.036, 1.471] · 0.929 [0.785, 1.090] | 9 / 15 | 80.0→83.7 · 74.3→69.9 | 1.05 → 1.0 | v5 / v6 |
| OLMoE · legacy · all-hit (64) | `off` | above | 1.103 [1.002, 3.007] | 9 | 44.8 → 75.1 | 16.0 → 16.0 | v5 (`v4`: equal 1.004) |
| OLMoE · pooled · all-hit (64) | `off` | equal | 0.999 [0.984, 1.047] | 9 | 104.2 → 104.2 | 1.07 → 1.07 | v5 |
| OLMoE · legacy · 32 / 16 / 8 | `off` | equal ×3 | 0.988 [0.890, 1.036] · 0.996 · 1.031 | 30 / 15 / 9 | 25.9 · 20.4 · 19.9 | 16.0 → 16.0 | v6 / v4 / v4 |
| OLMoE · pooled · 32 / 16 / 8 | `off` | equal ×3 | 1.000 [0.918, 1.045] · 1.009 [0.908, 1.068] · 0.971 | 25 / 20 / 15 | 30.8 · 21.8 · 19.2 | 16.0 → 16.0 | v6 / v6 / v5 |
| Ling · legacy · all-hit (128) | `off` | above | 1.010 [1.001, 1.096] | 12 | 52.1 → 52.6 | 23.0 → 23.0 | v5 |
| Ling · pooled · all-hit (128) | `off` | equal | 1.000 [0.956, 1.053] | 9 | 80.0 → 80.3 | 1.05 → 1.05 | v5 |
| Ling · legacy · 32 / 16 / 8 | `off` | equal ×3 | 1.001 · 0.962 · 1.032 | 15 / 12 / 9 | 32.6 · 16.6 · 13.5 | 23.0 → 23.0 | v5 / v5 / v4 |
| Ling · pooled · 32 / 16 / 8 | `off` | equal ×3 | 1.004 · 1.009 · 0.993 | 9 / 12 / 15 | 30.7 · 22.9 · 14.8 | 23.0 → 23.0 | v5 / v5 / v4 |
| OLMoE · legacy · 32 / 16 | `both` | **above** ×2 | **1.445 [1.293, 1.974]** · **1.429 [1.299, 1.545]** | 9 / 12 | 23.6→33.2 · 20.5→29.7 | 16.0 → 16.0 | v5 / v4 |
| OLMoE · legacy · 16 | `sync_only` | equal | 1.013 [0.937, 1.079] | 12 | 20.5 → 20.9 | 16.0 → 16.0 | v4 |
| Ling · legacy · 32 | `both` | **below** | **0.562 [0.527, 0.934]** | 9 | 33.1 → 18.3 | 23.0 → 23.0 | v6 |
| Ling · legacy · 16 / 8 | `both` | **above** ×2 | **1.118 [1.006, 1.332]** · **1.371 [1.314, 1.419]** | 12 / 15 | 16.8→19.0 · 13.6→18.9 | 23.0 → 23.0 | v6 / v4 |
| Ling · legacy · 8 | `sync_only` | equal | 1.048 [0.966, 1.127] | 12 | 13.6 → 14.1 | 23.0 → 23.0 | v4 |
| Ling · pooled · 8 | `sync_only` / `both` | **above** ×2 | **1.045 [1.005, 1.099]** · **1.154 [1.085, 1.182]** | 9 / 9 | 14.8→15.4 · 14.8→17.1 | 23.0 → 23.0 | v4 |
| Ling · pooled · 32 | `both` | **below** | **0.663 [0.554, 0.946]** | 15 | 28.5 → 18.9 | 23.0 → 23.0 | v4 |

†In v6, `default` briefly enabled `sync_opt` for both cache modes on all-hit; those two pooled rows decided the final legacy-only default below.

**Final load-time default:**
- **Flags-off parity holds everywhere:** every `off` row across both models, both cache modes, and all four slot budgets (`all-hit`, `32`, `16`, `8`) is decided `equal` or `above` against `37c4613`.
- **`sync_opt` defaults ON only in `legacy` mode when every routed expert fits (`cap >= E`):** across v4, v5, and v6, legacy all-hit is consistently decided `above` (`1.59–2.56×`, dropping `16`/`23` router syncs/tok to `1.0`). In `pooled` mode, `37c4613` already uses `W = L` windows (`1.05–1.07` syncs/tok), and v6 showed no decided gain (`equal` `1.040 [0.984, 1.062]` on OLMoE; `open` `0.929 [0.785, 1.090]` on Ling after `below` in v4 and `above` in v5), so `pooled` stays off unless `BISTRO_MOE_SYNC_OPT=1` is set.
- **`async_overlap` defaults OFF everywhere:** `both` is decidedly `below` on Ling at 32 slots in both `pooled` (`0.663 [0.554, 0.946]`, v4) and `legacy` (`0.562 [0.527, 0.934]`, v6), where splitting 23 fused GLA+MoE command buffers into 46 via `mx.async_eval` costs more than 32-slot I/O can overlap. Explicit `BISTRO_MOE_SYNC_OPT` / `BISTRO_MOE_ASYNC_OVERLAP` values always override.

### Analytic miss share `m̄(s)` vs measured hit rates (v4–v6 receipts)

Magnitude's zero-parameter analytic miss share `m̄(s)` (`design/icn/performance-estimation.md`, Gaussian persistence +
half-life-64 Gamma decayed counts integrated uniformly over `c ∈ (0, 1)`) and its shipped `miss_model.rs` counterpart
(`Zipf(α = 1)` water-filling) evaluated from `(E, k)` alone against the v4–v6 `flags_off` decode receipts on OLMoE
(`E = 64, k = 8, L = 16`, `3.375 MiB/expert`) and Ling (`E = 128, k = 8, L = 23`, `1.266 MiB/expert`, 41 timed decode
passes each). Because router-ahead prefetch converts ~73–83% of cold experts into demand hits while still reading them
from the page cache, `post_pf_miss = 1 − hits%` understates physical I/O; `intrinsic_miss_est` adds back the
prefetched-and-used share to match Magnitude's no-hint `m̄(s)` definition:

| Model · slots (`s`) | `m̄(s)` (spec) | `Zipf(α=1)` | Uniform `1 − s` | Post-pf miss (`1 − hits%`, leg / pool) | Decode read share (leg / pool) | Intrinsic no-pf miss (leg / pool) | `q(s)` vs `q_post_pf` (leg / pool) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| OLMoE · 32 (`0.500`) | 0.112 | 0.160 | 0.500 | 0.210 / 0.190 | 0.357 / 0.291 | **0.318 / 0.266** | 0.612 vs 0.361 / 0.317 |
| OLMoE · 16 (`0.250`) | 0.291 | 0.319 | 0.750 | 0.290 / 0.250 | 0.699 / 0.627 | **0.622 / 0.551** | 0.936 vs 0.596 / 0.542 |
| OLMoE · 8 (`0.125`) | 0.504 | 0.473 | 0.875 | 0.340 / 0.310 | 0.924 / 0.901 | **0.819 / 0.800** | 0.996 vs 0.751 / 0.718 |
| Ling · 32 (`0.250`) | 0.230 | 0.271 | 0.750 | 0.290 / 0.250 | 0.640 / 0.516 | **0.556 / 0.447** | 0.876 vs 0.589 / 0.468 |
| Ling · 16 (`0.125`) | 0.395 | 0.405 | 0.875 | 0.350 / 0.310 | 0.936 / 0.849 | **0.807 / 0.731** | 0.982 vs 0.775 / 0.703 |
| Ling · 8 (`0.0625`) | 0.577 | 0.536 | 0.938 | 0.390 / 0.360 | 1.088 / 1.081 | **0.942 / 0.936** | 0.999 vs 0.854 / 0.836 |

**Verdict — advisory lower bound only; do not cap load slots with `m̄(s)`:**
- **Where it holds:** 100% rank-preserving across every slot budget and model (`OLMoE-32 < Ling-32 ≈ OLMoE-16 < Ling-16 ≈ OLMoE-8 < Ling-8`), and strictly brackets measured intrinsic misses from below (`m̄(s) < intrinsic_miss_est ≤ 1 − s`, except Ling 8 at `0.942 ≈ 0.938`).
- **Where it fails and why:** Both `m̄(s)` and `Zipf(α = 1)` under-predict pre-prefetch intrinsic misses by **0.15–0.41 (~2× too optimistic)** because load-balanced MoEs (`OLMoE`, `Ling`) have flatter routing than Zipf `α = 1`, short decodes incur compulsory misses, and tight caches (`slots = k = 8`) thrash evictions/prefetches up to the uniform bound `1 − s`. Using `m̄(s)` to pick slots at load would declare near-saturation at 32/64 (`11.2%` predicted misses vs `31.8%` actual) and give up 3–4× decode speed; `offload.plan()` therefore keeps filling slots up to available headroom and reports `m̄(s)` only as an advisory lower bound in the load receipt. Per-layer `m̄(s)` also misses cross-layer pooling's 10–19% read reduction at 16–32 slots.
