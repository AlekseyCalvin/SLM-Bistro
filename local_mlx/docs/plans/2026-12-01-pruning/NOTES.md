# NOTES · pruning with healing · 2026-12-01

Reasoning where the brief met the code; Claude reads this. Updated as decisions land.

## 1. "A torch model and an MLX model" means the scoring runtime, not the file format

The brief says depth pruning must work "on a torch model and an MLX model". Once you see the code, those are the same
files: an MLX build (`mlx-community/…`) and a torch build (`HuggingFaceTB/…`) of the same architecture are both plain
safetensors + config.json + tokenizer, and `registration._runtime()` picks the loader per folder (MLX first on Apple
silicon when the weights are float). What differs is only which runtime scores the blocks. So the prune job has a
`framework` field (`auto` = the app's own runtime choice for that folder, or `torch` / `mlx`), the scoring step runs
in that framework, and the surgery — deleting whole blocks from safetensors and rewriting config.json — is the same
for both. The result is a normal checkpoint either way, and BISTRO loads it with its own runtime choice.
Target 1 is therefore verified as: the same depth-prune flow run once with `framework: torch` and once with
`framework: mlx` (auto resolves to mlx on this Mac for SmolLM2, since it is an unquantized llama-arch folder).

## 2. Healing numbers are from Gromov et al. Appendix B (arXiv:2403.17887v2)

QLoRA, rank 64, α = rank, dropout 0.05, LoRA on the FFN modules only (gate/up/down), C4 data, global batch 16,
5000 steps, cosine schedule, 100 warm-up steps, peak LR 3e-4 (the models' pretraining LR; 2e-4 for Phi-2).
The earlier note here said C4 is gated; it is not. Hub API on 2026-12-01: `allenai/c4` has gated False, private
False, license ODC-BY, and the English config streams fine. The pre-filled Data is therefore `allenai/c4`
(config `en`, split `train`, streamed, so nothing large downloads; the row cap stops the read), with the built-in
general-text corpus (`bistro_local/prune/heal.jsonl`) as the offline fallback when the Hub is unreachable.
The recipe is pre-filled with the paper's numbers and editable, as the brief asks; on this 16 GB machine a person
will typically cut the steps/batch before running.

## 3. Score-based selection and the paper's "simple" strategy

Gromov et al. remove the *run* of n layers minimizing the angular distance d(x^(ℓ), x^(ℓ+n)) on the final token,
averaged over samples (their Eq. 7, factor 1/π). ShortGPT removes the layers with the smallest Block Influence
(1 − mean cosine between a block's input and output). The paper's §4.3 finding "never drop the final layer" is
honoured: auto-selection never removes the last block. Their simple heuristic ("remove the deepest n layers,
excluding the final layer") is the third criterion; the paper's own text gives "layers (L−n) to (L−1), inclusive",
which contradicts its "excluding the final layer" wording — we implement it as removing layers L−1−n … L−2 and say
so in the hover note. An explicit `blocks` field (e.g. `18-23`) overrides any criterion, and a Score-only run shows
the scores without writing a checkpoint, so a person can see the scores and then remove exactly the blocks they
choose.

## 4. Honesty in size estimates (Wanda especially)

Unstructured/N:M sparsity stores zeros in the safetensors file, so the *file* does not shrink; the estimate says so
and reports effective parameters and the memory a sparse runtime could reach, alongside the unchanged file size.
Depth and expert pruning do shrink the file, and their estimates are exact apart from which blocks scoring will
pick (reported as a range for score-based selection, exact for "deepest").

## 5. Expert pruning drops the same expert indices in every layer

`num_experts` is a single config value in every MoE family the app loads (Qwen2MoE/OLMoE: `num_experts`, Mixtral:
`num_local_experts`), and both transformers and mlx-lm read it as a scalar. REAP prunes uniformly across layers
(its Qwen3-Coder card: 128 → 103 experts) and keeps the router rows of the survivors; we follow that: usage is
summed over all layers and tokens, the least-used set is dropped everywhere, expert tensors are reindexed and the
gate rows are rewritten. Per-layer expert sets would need runtime changes in both loaders; noted as open.

## 6. The one-line fitNote change and nothing else in picker.js

Colab-mode agents are working in the Remote GPUs part of picker.js; the only picker.js change here is inside
`fitNote`, adding pruning to the ways list plus a link that opens ATHANOR at the Prune stage with the model
pre-filled (via `store('athanor.prune-model', …)`, consumed once by the Prune section on build).

## 7. Compare-with-healed is a follow-up job in ATHANOR

ATELIER runs are their own job machinery; rather than reaching into train/finish.py (Colab agents' territory), the
prune job's run view gets a "Compare with a healed model" button. It looks up the train job named `heal-<prune
name>` (the name the Heal button pre-fills) for its registered merged model, lets the person override it, and starts
a compare-only prune job that loads original + pruned + healed and reports answers, KL and a perplexity slice side
by side.
