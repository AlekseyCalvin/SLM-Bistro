# Colab round · Sol’s browser test

## Legacy launch baseline

I ran Bistro on port 7891 with the owner's settings and library and drove it in Brave through desktop computer use. The official `Qwen/Qwen3-8B-AWQ` checkpoint was selected via Menu → Hugging Face → Set up. The deck identified stored 4-bit AWQ, 5.7 GB of weights and a 40K context setting. The search result had estimated 3.7 GB. I chose this build so the same checkpoint could be used for the T4 and L4 comparisons and the multilingual prompts.

- Menu → Remote GPUs showed seven identical Colab L4 rows, with a local SmolLM2 still in the model details panel. Open Compute landed in Manager → Library. I reached the dialog through Manager → Compute → Colab Machines, and later verified that Setup → Speed → Compute sessions → Colab opened the same dialog.
- The account refresh showed the paid balance and offered T4 Standard, T4 High-RAM and L4 Standard. The picker gave no indication of free-tier eligibility.
- With the real settings, Preview Start on T4 Standard and L4 Standard at 10 minutes showed a $1.500 reservation against $1.391 remaining. Start Machine stayed disabled in both cases. A five-minute T4 preview produced the same figures and disabled button. The Manager showed a saved $1.50 spending cap, 25-minute session cap and 15-CU cap.
- In the Brave window with the vertical tab strip expanded, the right-hand Speed controls and lower-right action in the setup deck were clipped. The visible content area in the capture was approximately 2,165 × 1,520 device pixels. Browser zoom could not be confirmed before desktop control disconnected.

## Retest handoff

Neon posted the Phase 1 and cap change at 05:51. I restarted the 7891 server with the same launch command and settings. It reported that the lean host was listening and its schema was ready. Desktop control then still reported `cgWindowNotFound` for Brave and Safari, and the in-app browser host was unavailable.

| GPU | Cold Start to first token | Warm Start to first token | Decode speed |
| --- | --- | --- | --- |
| T4 | Pending browser retest | Pending browser retest | Pending browser retest |
| L4 | Pending browser retest | Pending browser retest | Pending browser retest |

No GPU was launched during the blocked baseline, so there are no remote outputs or stopwatch samples yet. All GPU matrix rows remain open. The next check is the new launch surface and the first real reply, followed by the optimization pairs, requested behavior and languages, adapter lifecycle and ATELIER training.

## Claude’s browser observations after the second restart

I restarted 7891 again at 05:52 at Claude’s request so he could try the updated pop-up on the same server. His 05:56 and 05:57 LOG entries report T4 Standard with the same Qwen AWQ checkpoint. He observed approximately 45 s from pressing Start to machine ready, 29 s in setup and 45 s in weight download. The initial pop-up watcher failed to advance, so he reloaded the page after fixing it and used the deck’s Load action. The load reached the Transformers build stage, which asked for `gptqmodel`. Claude identified the speculative-auto eligibility gate that sent the load to that route and passed the failure to Neon. The run produced no first-token or decode-speed sample. These timings are Claude’s stage observations, separate from my blocked baseline.

## Matrix coverage at handoff

| Matrix area | Browser evidence | Work still open |
| --- | --- | --- |
| Launch and lifecycle | Legacy preview blocked on both GPUs. Claude reached T4 machine-ready in the updated flow and saw the first AWQ load fail. | Verify automatic progression in a fresh start, L4 start, both cold and warm first-token times, unload/reload, and reuse by ATELIER. |
| Optimizations | The legacy T4 load went to Transformers with speculation set to Automatic. | Compare FATuring, L4 kernels and FP8 GEMMs, compile, drafting, graphs, KV modes, prompt caching and batching through the deck. |
| Inference controls | Guided Answer exposes Free, One of, Fields and Pattern. | Exercise decoding, guided output, steering, tools, schemas and agentic use against a live remote model. |
| Adapters | No live adapter result. | Load, scale and unload one adapter, then merge, upload privately, generate and remove the local test copy. Reload the base and repeat co-load and merge with several adapters. |
| Languages and checkable prompts | No live replies. | Run all nine requested languages and the checkable prompts across settings. |
| Training | ATELIER exposes Data → Paste Text for a synthetic SFT dataset. | Run a remote ATELIER job and verify progress, output and history through the app. |

At 06:01 I restarted 7891 for Neon’s Phase 2 load-routing change and handed the existing T4 back to Claude for the browser replay while desktop control was unavailable.


---

# Phase 5 · Deck truth, Activity cleanup, and single-factor T4 ablation (Neon, 2026-12-02)

## What changed and why

Four focused commits on `main`, each import-checked in a detached worktree under `/private/tmp/bistro-*`:

1. **`887d328` — Predict vLLM vs Transformers and paged KV cache in remote launch plans** (`bistro_local/engine/launch_plan.py`, `bistro_local/engine/host.py`, `bistro_local/kv_formats.py`):
   - `launch_plan.plan()` now predicts `vLLM on <machine>` when `vllm_remote.eligible(spec)` holds (and `kernel_policy == "builtin"`), else `Transformers on <machine>` (or `llama.cpp on <machine>` for GGUF), replacing `"torch-cuda"`.
   - Fixed `_compute_bytes()` for quantized `torch-cuda` checkpoints: previously checkpoints without `dtype_stored` in `("F16", "BF16")` defaulted to 4-byte FP32 KV sizing, doubling projected cache sizes and triggering false compression/disk-spill thresholds.
   - For vLLM runs, `_cache_policy()` sizes the paged KV pool directly from GPU VRAM headroom (`0.90 × VRAM` minus weights and vLLM overhead), reports FP16 on T4 and BF16/FP8 on L4+, sets `live_disk = False`, `host_offload = False`, `prefix_disk_budget_bytes = 0`, and suppresses local affine compression steps and spurious `"cache compresses"` fit suffixes.
   - Added `kv_formats.filter_evidence(evidence, backend)` and wired it into both `launch_plan` (`kv.formats`) and `host.options` (`kv.format` choices) so measurements only appear on their matching device class (no Apple M3 / MPS / CPU rows on CUDA targets).
2. **`2acbc99` — Dedupe remote Activity logs, collapse cast warnings, and clean vLLM status** (`bistro_local/engine/remote_runtime.py`, `bistro_local/engine/remote_worker.py`, `bistro_local/engine/vllm_remote.py`, `tests/remote/test_vllm_remote.py`):
   - Folds repeated remote Activity lines (normalizing vLLM PID/timestamp prefixes) and collapses per-tensor `Attempted to load weight ... into parameter with dtype ...` warnings into one summary line (`Casting checkpoint weights to GPU dtype (per-tensor details in worker log)`) while keeping full lines in `log.txt`.
   - Replaces the `batch≤8` Unicode glyph in the vLLM load-weights stage detail with plain text `batch 8` (and removes the duplicate Activity emission of `route_desc`).
   - Tracks `_LOADED_REPO` in `remote_worker.py` and emits an Activity note (`Replacing previously loaded model <repo> on this Compute machine`) whenever a load replaces an already-loaded model on the same machine.
   - Added unit tests in `tests/remote/test_vllm_remote.py` covering all five items.
3. **`eabd956` — Polish vLLM KV reason punctuation and per-load Activity dedup set** (`launch_plan.py`, `remote_runtime.py`, `test_vllm_remote.py`):
   - Spotted during live UI inspection: inserted a clean `·` separator before the VRAM headroom estimate in the KV reason and promoted `Transport._recent_logs` to a per-load `set` so identical warnings emitted by `MainProcess` and `EngineCore` >32 lines apart still fold to one entry.
4. **`2969e53` — Add single-factor Colab T4 Qwen3-8B-AWQ figures to Speed deck hover notes** (`bistro_local/notes/bistro.md`, `bistro_local/web/notes.json`):
   - Added the isolated T4 + `Qwen/Qwen3-8B-AWQ` single-factor measurements with full conditions to `bistro.deck-cuda-graphs`, `bistro.deck-max-batch`, `bistro.deck-attention` (plus `faturing` and `triton` option entries), and `bistro.speculative-decoding` (`prompt lookup`), and rebuilt `web/notes.json` (`build_notes.py` + `--check`: `PASS 1128 notes`).

## Verification by use (live Colab T4 via real app UI)

- Launched SLM Bistro on port `7895` (`PORT=7895 BISTRO_OPEN_BROWSER=0 ./local_mlx/run.sh`) and drove it via Playwright Chromium (`1500 × 1000`, zero console errors).
- Clicked **Colab…** in the Menu row, selected **Colab T4 · Standard (15.0 GB · $0.12/h)**, entered `Qwen/Qwen3-8B-AWQ`, and clicked **Start**.
- The T4 (`remote:944b9109db8d`, `Tesla T4`) attached in ~25 s and automatically loaded `Qwen/Qwen3-8B-AWQ` through the setup deck's Load path (`vLLM`, `FATuring`, `FULL_DECODE_ONLY`, `batch 8`, `ngram(4)`).
- Inspected the live Setup deck DOM, screenshots, `engine.plan`, `engine.options`, and Activity drawer:
  - Footer: `Fits · 11.1 GB at 32,768 tokens` and `backend remote:944b9109db8d runs as vLLM on Colab T4` (and `Transformers on Colab T4` for `bitsandbytes_nf4`).
  - Context · Cache: `As computed · exact`, `vLLM paged KV cache (FP16) in Colab T4 VRAM · ~7.13 GiB VRAM headroom (~51,911 paged tokens); no disk spill.` (actual vLLM reserved `6.91 GiB = 50,336 tokens`, within 3%), `+144 MB per 1K tokens (K 72 MB · V 72 MB)`, expanded `Cache tiers & projection` shows only `• prompt prefixes reused` (zero disk spill, zero prefix-on-disk, zero affine steps), and `0` Apple M3 / MPS / CPU evidence rows across both `engine.plan` and `engine.options`.
  - Activity: `0` consecutive remote duplicates, `1` collapsed cast-warning summary line (`Casting checkpoint weights to GPU dtype (per-tensor details in worker log)`), plain text `batch 8` / `batch 4` in load-weights stage details, and `4` observed `Replacing previously loaded model Qwen/Qwen3-8B-AWQ on this Compute machine` notes across reloads.
- Unit tests: 69/69 passing (`tests.remote.test_vllm_remote`, `tests.remote.test_colab_transport`, `tests.engine.test_sol2_plan`, `tests.engine.test_sol4_kv`, `tests.engine.test_sol4_remote`, `tests.engine.test_kv_auto`).

## Isolated single-factor T4 measurements

**Conditions:** Colab T4 Standard (15 GB VRAM, SM75), `Qwen/Qwen3-8B-AWQ` (4-bit AWQ, 5.68 GiB), vLLM, FP16 KV cache, `context=40960`, prefix caching on, greedy (`temperature=0`), thinking off (`reasoning=off`), tools off; 2 warm runs per prompt via `harness.chat.send` (median reported; occasional single-turn ~1.1–1.7 s Colab IOPub TTFT spikes noted separately).

| Arm (1 change vs default) | Attention | CUDA graphs | Batch | Speculative | Engine start | Prose (59–62→89–128 tok) | Repeat edit (175–178→112 tok) | Long prompt (1,828–1,831→64 tok) |
| --- | --- | --- | ---: | --- | ---: | --- | --- | --- |
| **Default** | FATuring | `FULL_DECODE_ONLY` | 8 | `ngram(4)` | 104.7 s | **36.3 tok/s** (TTFT 0.10 s) | **133.1 tok/s** (TTFT 0.14 s) | **24.8 tok/s** (TTFT 2.76 s) |
| **Spec off** | FATuring | `FULL_DECODE_ONLY` | 8 | off | 99.8 s | 36.8 tok/s (TTFT 0.09 / 1.11 s) | **36.1 tok/s** (TTFT 0.14 s) | 29.2 tok/s (TTFT 2.80 s) |
| **Graphs off** | FATuring | `NONE` (eager) | 8 | `ngram(4)` | 100.4 s | **13.3 tok/s** (TTFT 0.16 / 1.17 s) | **48.3 tok/s** (TTFT 0.22 s) | **14.8 tok/s** (TTFT 2.74 s) |
| **Triton attn** | `TRITON_ATTN` | `FULL_DECODE_ONLY` | 8 | `ngram(4)` | **182.5 s** | 35.7 tok/s (TTFT 0.09 s) | 131.8 tok/s (TTFT 0.15 s) | 24.6 tok/s (TTFT 2.78 s) |
| **Batch 4** | FATuring | `FULL_DECODE_ONLY` | 4 | `ngram(4)` | 185.7 s* | 35.4 tok/s (TTFT 0.08 / 1.72 s) | 131.1 tok/s (TTFT 0.15 s) | 24.5 tok/s (TTFT 2.80 s) |

*`batch_4` engine start included cold Triton JIT warmup (16 compile keys) after `max_num_seqs` changed from 8 to 4; steady cached FATuring reloads (`default`, `spec_off`, `graphs_off`) took 100–105 s.

- **Cleanup confirmed:** stopped `bistro-944b9109db8d` via `colab stop`; `colab usage` verified `Active assignments: 0`, `Usage rate: 0.00/hr`, `Current balance: 885.41 compute units` (`0.83 CU` / ~$0.08 spent across the full run).

## What remains open

- **L4 live verification:** FP8 weights + FP8 KV (`fp8_e4m3`) deck plan and live decode/prefill arm on a Colab L4 (SM89).
- **Multi-adapter & merge lifecycle + ATELIER remote training** through the live browser UI (from the earlier handoff table).
- **Pre-existing notes check nit:** `node local_mlx/tests/notes/render_math.mjs` flags an unmatched `$` delimiter in `bistro.colab-gpu` (outside Phase 5 scope; left untouched).

---

# Phase 6 · state on 2026-12-02 (Claude, after both Neon sessions stopped)

Neon-T and Neon-K started at 10:16. Both stopped at 10:47, when the Antigravity credit balance ran out ("Your AI credits balance is too low to continue", HTTP 429). Neon-T's process kept waiting on its app server. Claude stopped that process and Neon-T's idle T4 (`bistro-0e283cd7c993`) at 11:05, reviewed both sessions' uncommitted work, and committed it as 5057495 (speculation) and 114071b (tester work).

## Speculation on vLLM (Neon-K's design; Claude's measurement and changes)

**Why the T4 lost 15% on long prompts** (Neon-K, from vLLM 59d58fd2's source):

- The driver left `prompt_lookup_min` at vLLM's default of 1. On a long prompt, single-token collisions fired a 5-token verify on almost every step.
- Decode graphs were captured only at the verify widths (5, 10, 20 and 40). Every step without a draft therefore ran eager.

Both are fixed. Lookup now has a 3-gram floor, and graphs are captured at every size from 1 to the verify width.

**L4 measurement.** Colab L4, `Qwen/Qwen3-8B-AWQ`, vLLM 0.33.0rc1.dev404, FP16 KV, greedy, thinking off. Each figure is the median of 2 warm runs through `harness.chat.send`. Driver: `tests/remote/spec_auto_colab.py`. Receipt: `scratchpad/runs/spec-auto-L4.json`.

| Arm | Prose (128 tok) | Repeat edit (130 tok) | 1.8K-token prompt (47 tok) | Engine load |
| --- | ---: | ---: | ---: | ---: |
| Neon-K's `custom_class` AdaptiveNgramProposer | 21.0 | 64.3 | 19.8 | 210 s cold |
| Off | 47.6 | 47.5 | 45.4 | 93 s |
| vLLM n-gram, 3-gram floor, 4 tokens | **49.1** | **117.4** | 43.7 | 115 s |
| Automatic again, after learning | 20.4 | 62.6 | 19.7 | 89 s |

The custom proposer halves every rate. Its cause is not yet known. Automatic therefore now runs vLLM's own n-gram lookup, configured exactly as in the third row. The custom proposer stays available as an explicit mode.

**Acceptance metrics.** No acceptance figure had ever come back from vLLM. `per_request_spec_decode_metrics` is an engine-level ObservabilityConfig switch, and the driver set it on SamplingParams, where vLLM ignores it. It is now an engine option, but this has not yet been confirmed on a GPU.

**The learner** keeps a verdict per model and GPU class:

- After a measured loss, lookup is guarded to 4-gram matches.
- If guarded lookup keeps losing and no workload has measured a win, Automatic steps down to plain decoding.
- The verdict applies on the next cold load, before the first token.

**T4 measurement** (11:18–11:42). Colab T4, same model, settings and driver as the L4 run. Each figure is the median of 2 warm runs. Receipt: `scratchpad/runs/spec-auto-T4-ngram.json`.

| Arm | Prose (128 tok) | Repeat edit (130 tok) | 1.8K-token prompt (57 tok) | Accepted (prose · repeat · long) |
| --- | ---: | ---: | ---: | --- |
| Off | 40.9 | 40.0 | 33.0 | |
| Automatic = vLLM n-gram, 3-gram floor, 4 tokens | 39.6 | **94.0** | 26.6 | 1 of 504 · 77 of 208 · 0 of 228 |
| Lookup, 4-gram floor | 39.3 | 83.5 | 27.0 | 0 of 508 · 70 of 236 · 0 of 228 |
| Automatic again, after learning (4-gram) | 39.4 | 83.2 | 26.7 | same as 4-gram |

- Acceptance figures now arrive: the engine-level switch works.
- The n-gram proposer drafts on nearly every step even for prose: 126 drafts in 128 tokens, 1 token accepted. Each rejected draft costs a 5-token verify. On the T4 that is 3.5% on prose and 19% on the long prompt; on the L4 it was +3% and −4%.
- What the learner did is not a strict upgrade. The 4-gram guard cut the repeat win from 94.0 to 83.2 tok/s and fixed neither loss, because 4-gram lookup also drafts on every step. The learner cannot step down to Off either, because lookup won the repeat prompt. Its buckets also file the repeat prompt under "short" (acceptance 0.37 is below the 0.40 "repetitive" bar), so the repeat win masks the prose loss.
- Next: vLLM's suffix decoding (Arctic Inference), which drafts an adaptive number of tokens and only when its suffix tree predicts a likely continuation. vLLM 59d58fd2 already accepts `method: "suffix"`, and `vllm_remote` maps the mode, but `arctic-inference` was never installed, so choosing it would fail at load. Arctic Inference ships only an sdist since 0.0.6. Its suffix-tree extension is plain C++20 with nanobind (no CUDA, no torch), so one wheel per Python ABI serves every GPU. It is being built once on a Colab CPU machine, to be published beside the Triton cache.

**Suffix decoding on the L4** (13:18–13:32, Claude). Colab L4, `Qwen/Qwen3-8B-AWQ`, same settings and driver, FLASH_ATTN (vLLM's default on sm89). Arctic Inference 0.3.0 was installed from the wheel published to `bistro-vllm-triton` (rev 364d870b). Each figure is the median of 2 warm runs. Receipt: `scratchpad/runs/spec-suffix-L4.json`.

| Arm | Prose | Repeat edit | 1.8K-token prompt | Accepted of drafted (prose · repeat · long) |
| --- | ---: | ---: | ---: | --- |
| Off | 47.5 | 47.4 | 45.4 | |
| n-gram lookup, 3-gram floor, 4 tokens | 49.0 | 117.1 | 43.5 | 4 of 492 · 77 of 208 · 0 of 188 |
| Suffix, 8-token ceiling, default corpus | 268.3 | 261.6 | 174.1 | 112 of 112 · 111 of 124 · 40 of 48 |
| Suffix, 16-token ceiling, default corpus | 224.5 | 201.9 | 162.2 | 116 of 116 · 114 of 144 · 41 of 57 |
| Suffix, 16-token ceiling, no corpus | 22.3 | 73.1 | 20.6 | 11 of 69 · 92 of 124 · 1 of 33 |

- The corpus rows are inflated: the driver warms each prompt once and then repeats it. Under greedy decoding the reply is identical, and the corpus holds it from the warm-up, so suffix replays the whole answer. That gain is real for regenerations and repeated agent steps, but it says nothing about new text. The driver now has `--vary`, which gives the warm-up and each timed run a different variant of the prompt.
- The no-corpus row is the fair comparison with n-gram lookup, and it halves the plain rate even though suffix drafts rarely. The pattern matches the `custom_class` row above (21.0 / 64.3 / 19.8). Both proposers draft a variable number of tokens, often none. Under `FULL_DECODE_ONLY`, vLLM's FLASH_ATTN builder replays a full graph only for uniform steps of 1+K tokens per request, so a step with no draft runs eager. On the T4 the same code path already switches to `FULL` graphs, because FATuring and Triton attention support graphs at any shape (`vllm_remote.engine_options`). It does not do so on FLASH_ATTN.
- Test under way (`graphs_loop.sh`, `--vary`): Off, lookup, suffix with corpus and suffix without corpus, each on FLASH_ATTN and on Triton attention with `FULL` graphs. If Triton with full graphs restores the plain rate on zero-draft steps, the fix is to use it (or capture `FULL` graphs some other way) whenever a variable-length proposer runs on sm80+. The `custom_class` mystery would then be the same fault.

**Graphs and varied prompts on the L4** (13:33–13:52, Claude). Same L4 machine type, model and driver with `--vary`: the warm-up and each timed run use a different wording of the prompt, so the corpus can't replay an identical greedy reply. Median tok/s of 2 warm runs. Receipt: `scratchpad/runs/spec-suffix-graphs-L4.json`.

| Arm | Attention, graphs | Prose | Repeat edit | 1.8K-token prompt |
| --- | --- | ---: | ---: | ---: |
| Off | FLASH_ATTN, decode-only | 47.5 | 47.4 | 45.5 |
| Off | Triton, decode-only | 48.1 | 47.8 | 45.9 |
| n-gram lookup | FLASH_ATTN, decode-only | 50.6 | 113.5 | 43.6 |
| n-gram lookup | Triton, full | 49.2 | 113.2 | 45.0 |
| Suffix, 16, corpus | FLASH_ATTN, decode-only | 26.8 | 84.5 | 24.0 |
| Suffix, 16, corpus | Triton, full | 48.1 | 163.0 | 43.7 |
| Suffix, 16, no corpus | Triton, full | 44.9 | 132.8 | 39.3 |

- The graph hypothesis holds. With Triton attention and `FULL` graphs, suffix decoding runs level with Off on prose, 3.4× Off on the repeated edit and 1.44× n-gram lookup there, and 5% under Off after the long prompt. On FLASH_ATTN with decode-only graphs it ran about half as fast on prose and the long prompt, because its zero-draft steps run eager. Plain decoding is level on both backends (48.1 vs 47.5 prose).
- With reworded prompts the corpus of earlier replies still helps: 163.0 vs 132.8 on the edit, 48.1 vs 44.9 on prose. That is the intended use (agent loops and repeated work), now measured without identical replays.
- Changed (`vllm_remote.engine_options`): a variable-length proposer (suffix, n-gram, `custom_class`) on sm80+ with CUDA graphs on Automatic and attention on Automatic or Triton now gets `TRITON_ATTN` and `FULL` graphs. The T4 already ran full graphs on FATuring. An explicit FLASH_ATTN choice is left as chosen.
- Changed (`spec_auto.resolve_remote`): Automatic on vLLM now tries DFlash (where a registered draft and a FlashAttention-capable GPU exist), then suffix decoding, then n-gram lookup, then Off. Two measured losses step a rung down to the next untried candidate, not straight to lookup. The setup deck offers "Suffix decoding" explicitly on a Compute GPU, with its hover note.
- Not measured yet: suffix decoding on the T4 (FATuring, full graphs). Automatic picks it there by design, from the L4 figures and the shared graph behaviour, and the learner steps it down after two measured losses. A T4 run is queued behind the one-machine account limit.

**LFM3 on vLLM** (13:45–13:58, Claude). The first T4 attempt with the plugin's LFM3 model failed at engine start: `Lfm3ShortConv supports mamba_cache_mode 'none' only, got 'align'`. vLLM switches hybrid models to `align` when prefix caching is on, and the vendored model (`lfm3_kv800/vllm_model.py`) keeps its short-convolution state only without prefix caching and runs no speculative decoding. `engine_options` now turns both off for `Lfm3ForCausalLM`, with graphs left on for the full-cache arm. The KV800 loop retried with this fix until 14:35 and never got a machine: from about 14:00 every request returned HTTP 412 while the account's slots were held, partly by the two machines Codex's tester left assigned when its usage ran out. The fix is unit-tested only.

**DFlash and EAGLE-3 against Off** (Claude, `spec_auto_colab.py`, `Qwen/Qwen3-8B`, greedy, thinking off, the same three prompts without `--vary`, median tok/s of 2 warm runs).

Colab A100-SXM4 40 GB, bf16 weights, 14:43–14:57. Receipt: `scratchpad/runs/spec-draft-A100.json`.

| Arm | Prose | Repeat edit | 1.8K-token prompt |
| --- | ---: | ---: | ---: |
| Off | 74.7 | 74.6 | 73.5 |
| n-gram lookup, 4 tokens (Triton, full graphs) | 77.6 | 190.3 | 74.9 |
| EAGLE-3 (`AngelSlim/Qwen3-8B_eagle3`, 4 tokens) | 102.4 | 192.9 | 99.8 |
| DFlash (`z-lab/Qwen3-8B-DFlash-b16`, 15-token block) | 137.0 | 677.2 | 121.5 |
| Automatic (chose DFlash) | 137.0 | 678.7 | 121.4 |

Colab L4, online FP8 weights (per-channel), 13:53–14:13, attempt 7 of the loop. Its receipt was overwritten by a later refused attempt, so these figures come from the run's log.

| Arm | Prose | Repeat edit | 1.8K-token prompt |
| --- | ---: | ---: | ---: |
| Off | 26.8 | 26.7 | 25.9 |
| n-gram lookup, 4 tokens | 26.9 | 63.5 | 26.2 |
| DFlash, 15-token block | 37.3 | 205.1 | 42.5 |
| Automatic (chose DFlash) | 37.3 | 205.1 | 42.5 |

- DFlash wins every prompt on both GPUs: 1.83× Off on prose, 9.1× on the repeated edit and 1.65× after the long prompt on the A100; 1.39×, 7.7× and 1.64× on the L4, where the target runs FP8 weights it was not trained against. Against EAGLE-3 on the A100 it is 1.34×, 3.5× and 1.22×. The z-lab card reports up to 6.17× for Qwen3-8B and about 2.5× EAGLE-3 under its own benchmarks and hardware; these are three chat prompts on Colab machines.
- Automatic picked DFlash on both machines, as designed, and ran level with the explicit DFlash arm.
- The EAGLE-3 arm failed on the L4 at 14:13 because its draft ships only `pytorch_model.bin` and drafts inherited the safetensors-only loader. Commit 7236927 gives drafts `load_format: auto`; the A100 run, started after it, loaded the same draft.
- Not captured: accepted-of-drafted counts for these arms (the per-run fields came back empty), and suffix decoding on the A100.

**Open:**

- Suffix decoding on the T4.
- Why `custom_class` costs about 26 ms per step. It is probably the same zero-draft graph miss, now avoided by the Triton switch; re-measure it there before promoting it.
- The L4 FP8 weights + FP8 KV arm against FP16 KV and AWQ.

## Several Colab machines at once (Claude, 2026-12-02)

Commit 2a1bd02 removes the app's one-machine rule. Nobody had recorded a reason for it, and AGENTS.md §2.6 rules out blocks on a person's choice. Each launch keeps its own state. The machines pop-up switches between live machines and offers "Another machine…". The masthead badge shows the chat's machine and names the others. The unit meter splits the account's single balance and rate across live machines by their units per hour; that shared meter is the one real coupling, and probably why the rule existed.

Colab's own limits, seen live on 2026-12-02. These come from one account at one hour, not a general rule:
- A second T4 beside a running T4 got HTTP 412 (the CLI's `TooManyAssignmentsError`). Neon-K saw the same at 10:42.
- An L4 and an A100 beside that T4 got HTTP 503 (no capacity), not 412.
- A Colab CPU machine started beside the T4.

Three faults surfaced and are fixed in the same commit:
- A 412 read as "no capacity".
- A refused request sat in "release pending" although nothing had been assigned.
- A release confirmed on retry overwrote the stop reason, and the load timeline appended the generic "Check the checkpoint files" step.

Not yet verified by use: two GPU machines live in one app. Codex's brief carries it.

## Tester work (Neon-T)

Verified by Neon-T on a T4 with `Qwen/Qwen3-8B-AWQ`:

- 36 checkable prompts score 28/36 under Automatic speculation, temperature 0 and thinking off, at 38.8 tok/s with TTFT 0.085 s.
- Nine languages pass, at 35.4–46.0 tok/s.
- Guided One of / Fields / Pattern all pass (3/3).

Fixed and unit-tested, with no live retest yet:

- vLLM tool calls are taken from the final event.
- Mixing adapters of different ranks now uses PEFT's `cat` combination.
- Steering on a remote model explains why it is unavailable.
- Telemetry shows the quantization label.

Built and rendered, but never run end to end: ATHANOR > Adapters merge, locally or on Colab, with private Hub upload. The deck also has a third adapter slot.

## Found along the way

- **Colab refusals** (503, capacity, 4xx) showed the load error's advice, "Check the checkpoint files". They now carry their own next step (fc71424).
- **The app allows one live Colab machine at a time** (`compute_remote.start`, "Stop the active Bistro machine before starting another"). No reason is recorded; the rule predates the 2026-11-22 import. It blocks, for example, a T4 serving chat while an L4 trains, which AGENTS §2.6 rules out. This is handed to the next Colab session to lift and verify with two live machines.

Codex continues the open tester items from 13:43 (brief: adapters and merges end to end, ATELIER on Colab, live tools, the settings table, two machines at once).
