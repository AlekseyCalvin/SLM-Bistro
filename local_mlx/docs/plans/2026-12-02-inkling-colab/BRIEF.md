# Brief: Inkling 2 Mini on every Colab machine, through llama.cpp with prebuilt CUDA binaries and its block draft

Owner's direction (2026-12-02, AGENTS.md §2.7 "Inkling 2 Mini first"): Inkling 2 Mini is by far the most-run model of the past two weeks and close to frontier at its size. Focusing elsewhere on Colab before it runs well would be a mistake. Every Colab machine (T4, L4, A100; not the G4) is tested on it. Speculative decoding is the basis of an effective CUDA implementation, so the model's draft is always on.

You are the Colab engineer (AGENTS.md §4). Repo `/Users/SOON/Free_SLM_Bistro`, local app in `local_mlx/` (env `local_mlx/.venv`). Run Colab commands with the `colab` CLI as earlier rounds did (see the `colab-operator` skill).

## Facts to start from (sources named)
- Model: `thinkingmachines/Inkling-2-Mini`, architecture `inkling2_loop`: 26.4B looped MoE, 24 layers, layers 6–17 run three times per token with their own KV and convolution caches, 128 routed experts with 8 active, 1M context, image input (mmproj). Reasoning effort `none … max` or 0.0–0.99, default `high` (ggml-org and ISTA-DASLab model cards).
- GGUF builds:
  - `ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF`: IQ2_S 8.98 GB, Q2_K_XL 9.79 GB, IQ3_XXS 10.61 GB, IQ3_S 11.43 GB total. The BF16 token embedding (0.93 GB) stays in system RAM, so the GPU holds 8.05, 8.86, 9.68 and 10.50 GB. IQ3_S keeps 99.2% of the base model's task average. Needs llama.cpp b12611 or newer.
  - `ggml-org/Inkling-2-Mini-GGUF`: NVFP4 17.6 GB, Q8_0 27.8 GB, IQ4_NL 17.6 GB, BF16 52.2 GB. The model was trained in NVFP4/MXFP8: KL against BF16 on wikitext-2 is 0.0029 (NVFP4) and 0.0030 (Q8_0).
  - `unsloth/Inkling-2-Mini-GGUF`: smaller builds for the T4.
  - Draft: `dspark-Inkling-2-Mini-BF16.gguf` (0.75 GB) and `-Q8_0.gguf` (0.40 GB) in the ISTA-DASLab repo, the base model's DSpark block draft. It needs llama.cpp b12720 or newer and runs with `llama-server -m <model> -md <draft> -ngl 99 -ngld 99`. The card's two-prompt test reports 65% and 36% acceptance.
- Prebuilt llama.cpp: `github.com/ai-dock/llama.cpp-cuda` releases; latest v1.1.0 (2026-11-28, llama.cpp commit 074f1f3), CUDA 12.8, `llama.cpp-v1.1.0-cuda-12.8-amd64.tar.gz`, compute capabilities 7.5 (T4), 8.0 (A100), 8.9 (L4). Confirm it includes b12720-level support for `inkling2_loop` and the DSpark draft before relying on it. If it doesn't, say so and find the nearest prebuilt that does; avoid compiling on the session.
- Owner's per-GPU plan: A100 and L4 run IQ3_S (GSQ-RCO) or NVFP4 / Q8_0 (ggml-org). The T4 (15 GB) may need Q2_K_XL. Always with the draft.

## The experience to reach
A person opens the Colab pop-up, picks a machine, and chats with Inkling 2 Mini in the same BISTRO chat, deck, logs and history as a local model (AGENTS.md §2.7 "What Colab mode looks like"). The app chooses the GGUF build that fits the assigned GPU and enables the DSpark draft by itself; the deck shows the build, the draft and its acceptance, and the person can change any of it. The deck's thinking control maps to the model's reasoning effort. llama.cpp becomes a Colab runtime beside vLLM, so other GGUF models work the same way. The adaptation targets the looped-MoE template (§2.13): what you learn about loop-aware caches and drafting belongs to the template, with Inkling as its representative checkpoint.

## Targets
Mandatory:
1. On a T4, an L4 and an A100, a cold session reaches the first chat token with no compile step on the session, using the prebuilt binaries. Record time to first token per machine.
2. DSpark speculation is on by default and measured against plain decoding on each machine, on prose, code and long-context prompt sets: tok/s, acceptance (accepted of drafted), and the build used. Use interleaved runs (§2.10). If the draft loses somewhere, say what the accounting shows and what would change it.
3. Correctness: on `local_mlx/tests/remote/checkable_prompts.json` (or a harder subset), Inkling answers match their checkable answers at the rates its published benchmarks lead you to expect. Greedy output with the draft matches greedy output without it (lossless verification, §2.9).
4. Outputs land in the same chat, logs, histories and stores as local runs.

Stretch: image input through mmproj on the L4 and A100. Reach the vLLM path too if the pinned vLLM supports `inkling2_loop` (check; don't assume). If the T4 fits IQ3_S with draft and a useful context, prefer it over Q2_K_XL.

## Where to look first
- `local_mlx/bistro_local/engine/vllm_remote.py` and `engine/compute_remote.py` (how a Colab runtime is set up, how options and speculation are routed); `engine/remote_runtime.py`, `engine/remote_worker.py`.
- `engine/gguf.py` and `engine/llama_slots.py` (the local llama.cpp path, its options and slots).
- `engine/spec_auto.py` (automatic speculation rungs and verdicts) and `engine/host.py` (deck choices).
- Earlier receipts: grep `local_mlx/docs/plans/2026-12-01-colab/RECEIPT.md` for "DFlash", "suffix" and "graphs".
- Representative upstream sources: llama.cpp's speculative server options (`-md`, `--draft-max`, `--draft-min`, `-ngld`) at the release you use.

## Working rules
- Use the Colab machines the work needs. The account may still hold an L4 (`941ae78383e4`) and a T4 (`4b45d57fd79b`) from earlier rounds; reuse or release them as suits the work. Units are no reason to cut runs short (§2.7).
- Measurement drivers that call the app's API mark their sessions as probes, `"probe": true` in the request body, so they stay out of the person's Talks. The usability round (`local_mlx/docs/plans/2026-12-02-usability/`) is adding that flag. Until it lands, run your app instance with its own `BISTRO_SETTINGS_DIR`, `BISTRO_LOCAL_ROOT` and `BISTRO_WORK_DIR` under `/private/tmp/bistro-*` when you can. If you must use the owner's settings for Colab auth, archive the sessions you create when done.
- Ports 7863–7899 only; port 7862 is the owner's app.
- Hover notes for every control you add: write them in `local_mlx/bistro_local/notes/` (a new `colab_llamacpp.md` section is fine), cite sources in `bistro_local/sources_local.py`, rebuild with `PYTHONDONTWRITEBYTECODE=1 local_mlx/.venv/bin/python local_mlx/packaging/build_notes.py` and run `--check`. Another session is improving notes across the app; touch only your own sections.
- Tests: `PYTHONPATH=local_mlx:. local_mlx/.venv/bin/python -m unittest local_mlx.tests.remote.test_vllm_remote` from the repo root, plus any you add. Commit small, reviewed commits staging only your own hunks; scan each staged diff for keys; never commit `hf2.txt`, `or.txt` or any key. End commit messages with `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.
- Keep short progress lines in `local_mlx/docs/plans/2026-12-02-inkling-colab/LOG.md` and finish with `RECEIPT.md` (what changed and why, alternatives weighed, how you verified by use, figures with their conditions, what stays open). This folder is gitignored: commit it with `git add -f`.
- If you disagree with part of this brief, write why in the LOG and proceed on your judgment.
