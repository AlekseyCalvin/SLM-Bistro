# Colab mode · tester and engineer · 2026-12-01

## What we are building, and why
Colab runs what a person's machine can't, for very little. On Colab Pro, 100 compute units cost $10; an L4 costs at most about $0.17 an hour, a high-RAM T4 about $0.11–0.12 an hour, an H100 well under $2 an hour, and the free T4 costs nothing (owner, 2026-11-30). Most people don't know this is within reach, or how to use it. Showing them is the point.

The owner's picture, in short: a person opens one elegant pop-up, picks a GPU and a model (a few settings at most), presses Start, and from then on uses the same app. The same chat, the same setup deck, the same ATELIER training view, the same Activity log, histories and stores as for a local or OpenRouter model. There are no separate Colab input or output surfaces. Everything that happens on the Colab side shows up live and unobtrusively: machine start, installs, downloads, kernel choices, speeds, worker log lines. Nobody digs through menus to set it up.

The owner has said repeatedly that nothing in the app resembles this yet. It counts as failure until a person can do the whole thing easily and reliably from the normal screens.

AGENTS.md §2.7 and §4 hold the owner's words on this; grep them if you need more. Don't read AGENTS.md or any long doc end to end.

## How the work is organized
Three of us work as one feedback loop, and talk constantly through `LOG.md` in this folder: short entries headed `HH:MM name`, newest at the bottom. Read only what's new since your last entry (`tail -n 60 LOG.md`), never the whole file, never another agent's transcript. Post when you start something, when you find something, when you need something, and when you finish. Disagree openly and work it out; nobody overrules anyone by fiat.

- **Tester (Codex `gpt-6.2-sol`, high).** Uses the real app exactly as a person would, through computer use: clicking, typing, scrolling, reading what's on screen. No API shortcuts, no scripts standing in for the interface. Reports every bug, lapse, confusing step, wrong number, missing update and ugly moment in LOG.md, with how to reproduce it. Commits nothing except, if useful, a short test report.
- **Engineer (Gemini Neon, high).** Watches the Colab side (`colab ssh -s NAME -- CMD </dev/null`, `colab log`, the worker's `events.jsonl` and `log.txt`) and Bistro's backend. Repairs, reroutes and extends how the app and Colab connect: how every dial, setting and optimization is interpreted, formatted and sent, how interim and final outputs come back, where they show, and how they're stored. Commits its own reviewed work.
- **Claude** works on the engineering side too. It owns the start pop-up and the one-call launch (below), reviews by use, and keeps the round's direction.

**File ownership** (so we don't overwrite each other; ask in LOG.md before touching someone else's):
- Claude: `web/js/compute.js`, a new `web/js/colab_start.js`, the Remote GPUs part of `web/js/picker.js`, the compute section of `web/js/model_panel.js`, and a new `bistro_local/compute_launch.py` (one call: start a machine, wait until ready, load the model through the normal load path).
- Engineer: `compute_remote.py`, `colab_transport.py`, `engine/remote_runtime.py`, `engine/remote_worker.py`, `engine/vllm_remote.py`, `engine/generate.py` (remote branch), `dual.py` (remote parts), `train/remote.py`, `serve.py` (remote bundle), and `tests/remote/`.
- Anything else: say in LOG.md what you're about to change.

## Running the app
Agents use the real app with the person's own settings and library; no temporary settings folders, no sandbox. Use ports 7890–7899 (7862 is the owner's). Start it from the repo:

```
cd /Users/SOON/Free_SLM_Bistro/local_mlx && PORT=7891 BISTRO_OPEN_BROWSER=0 .venv/bin/python -B -m bistro_local.lean.server
```

Python changes need a server restart; the engineer posts in LOG.md when one is needed, and the tester restarts it. Colab CLI commands need the network; nothing here is sandboxed. Stop machines when you're done with them, as anyone would; there is no spending cap.

## What the code does today (mapped 2026-12-01; verify anything you rely on)
- **Start** is the Machines dialog (`web/js/compute.js:72-312`): Preview start → Start machine → wait → Use this machine → then Load in the deck. Model, GPU and quantization choices live on different surfaces. `compute_remote.start` (`:756`) → `_provision` → `colab_transport` assigns the VM; the session is `ready` once a probe sees the GPU.
- **Load:** `engine/rpc.py:115-135` remote branch → `remote_runtime.load` (`:446-512`): uploads a code bundle, starts `bistro_local.engine.remote_worker`, which tries vLLM (`vllm_remote.eligible`) and otherwise runs the normal loader with torch-cuda or llama.cpp-cuda.
- **Chat** already goes through the normal chat (`dual.py:394` → `generate.py:38-60` → `transport.request("generate")`); history is stored locally like any model. **Training** goes through the normal jobs (`train/jobs.py:357` → `train/remote.py`).
- Gaps found:
  1. Not one pop-up (above).
  2. Unloading a model, loading a local one, or an OSError/RuntimeError/ValueError during generate releases the VM (`dual.py:411-413`, `remote_runtime.py:395`, `generate.py:53-58`).
  3. Chat and training can't share a session: inference marks it `busy`, ATELIER needs `ready` (`compute_remote.py:1025`, `atelier.js:771`).
  4. vLLM is eligible only with speculation off, kernels builtin and compile off (`vllm_remote.py:48-57`). The deck's default speculation is `auto`, so the default path likely never reaches vLLM.
  5. The deck can't reach FATuring, CUDA graphs (hard-coded sizes 1/2/4/8), batching (`max_num_seqs` 8), or FP8 KV. FP8 weights are applied silently on the L4. FATuring and Turing W8A16 are enabled only by test drivers (`_vllm_study`, `vllm_remote.py:563-576`).
  6. No LoRA adapter upload to the VM; adapters make vLLM ineligible.
  7. No HF token exported for remote inference (`remote_runtime.py:252-260`), so gated models fail.
  8. No images on the vLLM route.
  9. `serve.generate` (`/v1`) doesn't handle this bundle.
  10. A loaded but idle model is released after the idle window, because only load and generate count as activity.
  11. The worker log isn't streamed after load.
  12. The model browser's Remote GPUs scope only links out to Compute.
  13. Default spending caps date from the Space era ($2 and 30 minutes). Caps become an optional setting the person may turn on, off by default, with live spend always visible.

## Targets
★ marks the few that must hold; the rest are where we aim.

1. ★ One pop-up, then the normal app. From the Menu, and from the model browser's Remote GPUs scope, a person opens one pop-up, chooses a GPU (free T4, T4 high-RAM, L4, A100, H100, as the account offers) and a model (the current selection prefilled, any Hub id accepted), and presses Start. Machine start and model load show in the normal load panel as stages. When it's ready, they chat in the normal BISTRO chat, and replies, tokens per second, time to first token and logs land in the same displays and stores as for local models.
2. ★ First token: within 5 minutes of a cold start on the free T4 and on the L4, measured from pressing Start; within 30 seconds on a warm session. Stretch: 60 seconds cold (AGENTS §2.7: nothing compiles at session start, prebuilt kernels and the published Triton cache are restored).
3. ★ The deck's settings reach Colab and come back reported. Sampling, speculative decoding (vLLM's own n-gram, EAGLE or MTP drafting when the deck says auto; speculation is on by default and must not knock the session off vLLM), KV cache modes including FP8 KV on the L4, prompt caching, CUDA graphs, batched requests, FATuring on the T4 by default, FP8 weights on the L4 as a visible choice, adapters, and quantization. The load stages and the chat header say what actually runs.
4. ★ Every row of the tester's matrix runs at least once on the T4 or the L4. Each failure ends as a committed fix, or a receipt entry saying why it stays open and what it would take.
5. The session lives as long as the person wants it. Unloading, switching models and errors in a reply don't release the machine; chat and ATELIER training share one session; idle release counts any use of the session and is visible ahead of time.
6. Live updates everywhere: the worker log streams into Activity during chat as well as during load; the masthead chip shows GPU, memory, time and spend; nothing pops up or steals focus.
7. Adapters and gated models work remotely: adapters are uploaded to the VM (vLLM `enable_lora`, or the torch route), and the person's HF token reaches the worker without ever appearing in a log, the page or a commit.
8. Parity with the reference: about 90% of expected quality, 80% for the smallest quants and long contexts, under AGENTS §2.9's fair-alignment rule.
9. Stretch: images through the remote route; `/v1` serves the remote bundle; the same pop-up starts a training run.

## The tester's matrix (focal points of a larger whole; follow what a thoughtful user would try next)
Use one mid-to-large model suited to the GPU, usually pre-quantized, documented, with published evaluations and adapters on the Hub (AGENTS §3.6). A Qwen3-8B build (`Qwen/Qwen3-8B-AWQ` or `Qwen/Qwen3-8B-FP8`) covers all nine languages below and has many LoRA adapters; `Sohailhosseini/Ornith-1.5-9B-FP8` has a measured T4 path (26.8 tok/s decode, 183 tok/s at batch 8, commit f9e890c). Choose by those standards.

- **Optimizations:** FATuring on the T4 and the L4's kernels and FP8 GEMMs; compile schemes; speculative drafting; CUDA graphs; KV-cache modes; prompt caching; batched inference. Compare speeds with each on and off where the deck allows.
- **Use:** decoding parameters; guided and constrained output; steering; tools, schemas and agentic use.
- **Adapters found on the Hub:**
  1. Load one, prompt it, change its scale, unload it.
  2. Merge it, upload the merged checkpoint to the Hub (a private repo under the account configured in the app), generate with it, delete it locally.
  3. Reload the original, perhaps in another quantization.
  4. Co-load several adapters and run inference; unload them.
  5. Merge several, upload, delete.
- **Languages:** French, Spanish, Russian, Arabic, Hindi, Chinese, German, Korean, Japanese.
- **Checkable prompts:** a set with unambiguously checkable answers, harder than "the capital of France" (for example multi-step arithmetic, unit conversions, date reasoning, short code with a known output), run across settings. Adapters are tested on prompts from their own domain that aren't in their training set.
- **Training:** a subset of ATELIER training in Colab mode.

## Finishing
Leave `RECEIPT.md` in this folder when the round ends. Give it the context and the reasoning, not only the result:
- what changed and why;
- what alternatives were weighed;
- how it was verified by use;
- first-token times and speeds per GPU, with their conditions;
- what is still open and what it would take.

Use as much length as the content needs. Commit as you go: small coherent commits after reviewing your own diff, ending with the attribution line your harness uses. Never commit `or.txt`, `hf2.txt` or any key.
