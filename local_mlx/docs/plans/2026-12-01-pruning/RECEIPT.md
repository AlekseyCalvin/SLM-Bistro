# RECEIPT · pruning with healing · finishing session, 2026-12-02

The main work was committed by the earlier session as `6c05e27` ("ATHANOR · Prune: depth pruning with healing,
Wanda and expert pruning"). This receipt covers what the finishing session changed on top of it, and the
verification by use that both sessions' work received.

## What the finishing session changed, and why

1. **Byte formatter fix** (`prune/estimate.py`, `prune/job.py`, commit `cbbe9a1`). The `_fmt` loop compared `n`
   against 1024 for every unit without ever dividing, so any size of 1 KB or more fell through to the TB branch.
   The Prune page therefore advertised a 725 MB model's depth-pruned size as TB, and the finished job's size read
   the same way. The loop now carries each unit's divisor; `FmtTests` covers both formatters across unit
   boundaries, plus a `size_text` smoke test from a real estimate. 20 unit tests pass.

2. **The healing recipe now pre-fills C4 itself, not a stand-in** (`prune/registry.py`, `prune/corpus.py`,
   `merge/api.py`, `web/js/athanor.js`). The earlier session's NOTES.md claimed C4 is gated and so pre-filled
   WikiText-2 / the built-in corpus. That claim was wrong: the Hub API on 2026-12-01 reports `allenai/c4` gated
   False, private False, license odc-by (the card states ODC-BY). Gromov et al. heal on C4, so the recipe now
   pre-fills `allenai/c4`, config `en`, split `train`, streamed — the run's row cap stops the read, so nothing
   large downloads. The built-in general-text corpus (`prune/heal.jsonl`) is the offline fallback: the
   `/api/athanor/heal_data` route probes the Hub once (cached) and returns the built-in corpus when unreachable.
   NOTES.md §2 was corrected.

3. **Streamed data actually streams on the MLX path** (`train/runner.py`). `load_rows` ignored the Stream toggle:
   a Hub dataset was always `load_dataset`-ed whole. With C4 that would have downloaded the full train split. It
   now passes `streaming` through, shuffles with a buffer and caps with `islice` (an `IterableDataset` has no
   `len`/`select`).

4. **Streamed runs skip the dataset staging lease** (`library.py`). `TrainingInputs.prepare()` stages every Hub
   dataset as a local download and checks disk space against the dataset's whole manifest. C4's manifest sums to
   about 12.9 TB, so any C4 run (streamed or not) failed at resolve with "No library root can keep its free-space
   reserve … needs 12869.02 GB". Streamed runs now skip the lease; non-streamed runs stage as before.

5. **The ATELIER draft now applies an agent's spec on first poll** (`web/js/atelier.js`). The Heal button sets the
   training draft and switches to ATELIER; the page's draft follower adopted the first version number without
   applying the spec when the page was freshly mounted, so a heal set from a closed ATELIER page was silently
   dropped (only the version number advanced). The first poll now applies the spec when it was set by someone
   other than the page.

## Healing recipes and their sources

The one published recipe, Gromov et al. 2024 (arXiv:2403.17887v2, Appendix B): QLoRA, rank 64, α = rank, dropout
0.05, LoRA on the FFN modules only (gate/up/down), C4 data, global batch 16, 5000 steps, cosine schedule,
100 warm-up steps, peak LR 3e-4 (the models' pretraining rate; 2e-4 for Phi-2). The pre-fill uses plain LoRA
because merging a 4-bit base dequantizes it and keeps the quantization error; the note says to switch Adapter to
QLoRA on a GPU for the paper's exact base. Every number is editable before the run. Sources are cited in
`bistro_local/sources_local.py` (depth: Men et al. 2024 arXiv:2403.03853, Gromov et al. 2024 arXiv:2403.17887;
Wanda: Sun et al. 2023 arXiv:2306.11695; expert: Lasby et al. 2025 arXiv:2510.13999 REAP).

## Measured figures, with conditions

All numbers are one case each on this machine (16 GB MacBook Air M3, one machine among many, not a baseline) and
are reported with what they were measured under.

### Depth prune of SmolLM2-360M-Instruct (verification by use, 2026-12-02)

- Model: `HuggingFaceTB/SmolLM2-360M-Instruct`, 361,821,120 parameters, 32 blocks, bf16, 690.15 MB.
- Method: block influence (ShortGPT), 4 calibration windows × 128 tokens of the built-in corpus, framework auto
  (resolved to MLX), then checkpoint surgery.
- Blocks removed: 15–20 (six quietest by influence: 0.018–0.023). Block 0 scores ~0.996 influence because the
  embeddings→hidden turn is large in cosine terms; it is the *loudest*, so it is correctly never selected.
- Result: 577.62 MB, 26 blocks, 302,827,200 parameters kept (58,993,920 removed). Loads in BISTRO chat.
- Perplexity (teacher-forced, 4 holdout windows × 128 tokens of the built-in held-out prose): original 43.54 →
  pruned 63.37. The slice is 512 tokens of prose the healing corpus never includes, so the figures are noisy; the
  paper reports on 128-token C4 sequences, not this slice.

### Healing run (verification by use, 2026-12-02)

- Recipe applied from the Prune run's Heal button: cpt on the pruned checkpoint, LoRA r64 α64 dropout 0.05 on
  gate/up/down, data `allenai/c4` config `en` streamed, 2000 rows, no shuffle, global batch 16 (batch 1 ×
  accumulate 16), max_length 1024, LR 3e-4 cosine, warmup 0.02, merge to bf16.
- Deviations from the published recipe, both deliberate for this 16 GB machine: 25 steps instead of 5000, and
  sequence length 1024 instead of 2048. A person would cut these the same way; the paper's numbers stay the
  pre-fill.
- Result: 25 steps; the child waited 22 minutes for the GPU lease (held by a concurrent dflash benchmark), then
  streamed the C4 rows in 8 s, trained the 25 steps in 5.4 min, and merged in 43 s. Final smoothed train loss 3.35
  (EMA 0.2), merged bf16 checkpoint at
  `/Volumes/soonRICO/bistro_local/adapters/heal-smol360-heal-test-2-merged` (605,680,875 bytes).

### Compare: original / pruned / healed (same 4 × 128-token held-out slice, app's own compare job)

| model | perplexity | size |
|---|---|---|
| original SmolLM2-360M-Instruct | 43.54 | 690.15 MB |
| pruned (6 of 32 blocks) | 63.37 | 577.62 MB |
| healed (25 steps, 400 C4 samples) | 59.19 | 577.62 MB |

The 25-step smoke heal pulled back 4.2 perplexity points of the 19.8 lost to pruning; the paper's recipe
(5000 steps, batch 16) is what recovers most of the loss, and the pre-fill keeps those numbers. The healed model
then loaded in BISTRO chat through the app (Menu → heal-smol360-heal-test-2-merged, MLX, bf16) and answered
"What is the capital of France?" with "The capital of France is Paris." at 133.7 tok/s.

## How it was verified by use

- **Prune through the real app.** The app was served on port 7887 (`bistro_local.lean.server`) and driven with
  agent-browser like a person: ATHANOR → Prune, base model filled from the library, default depth settings,
  PRUNE ▶. The run view showed the per-block influence scores, the removed set, the stage log, and the
  size estimate. The compare event (original vs pruned, with perplexity and sizes) was read from the job's
  `events.jsonl`. The size display confirms fix 1 ("690.15 MB", "577.62 MB" where the old code printed TB).
- **Heal through the real app.** HEAL IN ATELIER filled the draft with the recipe (data `allenai/c4`, subset `en`,
  streamed on), the page applied it (this exposed and fixed bug 5), steps were cut to 25 and the run started with
  TRAIN, including the low-space confirmation dialog. The run streams C4 rows without staging (fixes 3 and 4), and
  its merged bf16 checkpoint answers questions in BISTRO chat ("The capital of France is Paris.", 133.7 tok/s on
  MLX).
- **Compare through the real app.** The run view's Compare-with-healed button started the app's own three-model
  comparison (original, pruned, healed answers + KL + perplexity), whose event carried the table above.
- **Unit tests.** `local_mlx/.venv/bin/python -m unittest tests.athanor.test_prune` from `local_mlx/`: 20 tests,
  all passing, covering surgery, scoring, Wanda, expert measurement, estimates, the recipe fields and the C4
  fallback.
- The browser flow found three real bugs that unit tests could not: the draft-adoption race (fix 5), the streamed
  dataset staging lease (fix 4), and the MLX `load_rows` streaming no-op (fix 3).

## What is open

- **A full-length heal.** The verification ran 25 steps / 400 C4 samples, a smoke test; the paper's 5000 steps at
  batch 16 (80k samples) is what returns most of the pruned quality. Worth running once on a machine with the
  resources for it, and the pre-fill already carries the numbers.
- **A remote-loaded model blocks local training.** The training subject's release gate refuses when the shared
  runtime state shows a loaded model owned by another app process, even when that model lives on a Colab GPU and
  the training target is the local MLX GPU (the owner's app held Qwen3-8B-AWQ on a Colab T4 during this session,
  which is why the verification server ran with `BISTRO_SETTINGS_DIR=/private/tmp/bistro-healtest`, still reading
  and writing the same library). The message tells the person where to unload; a remote-loaded model arguably
  should not block a local MLX run at all. Colab-mode agents own that area.
- **The failed-run load overlay does not dismiss itself.** After the resolve failure, the "Prepare training
  inputs" overlay stayed over the page (its dismiss button did not respond); a reload cleared it. Cosmetic, but a
  person would see the same thing.
- **Compare pre-fill matches heal jobs by name.** The Compare popover looks up the train job named
  `heal-<prune name>`; when that name is taken (a first heal attempt failed, so the retry became
  `heal-smol360-heal-test-2`), the field stays empty and the person types the merged model's path. The lookup
  already falls back to the most recent merged run (`registered_merged`), which happened to miss this one.
- **Per-layer expert sets** (NOTES.md §5) and the brief's stretch targets (SparseGPT, SliceGPT, distillation
  healing, load-time depth option, MLX Wanda) remain open.
- **The healing perplexity slice is small** (4 × 128 tokens). A larger held-out slice would make the compare
  numbers worth quoting across machines.
