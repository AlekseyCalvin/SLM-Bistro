# SALON Notes

Authored control and concept notes for the SALON evaluation module.

### salon.model

Selects the base checkpoint evaluated across the active benchmark queue. Every task prompt, log-likelihood query, and generated continuation runs through this model.

When comparing checkpoints on Apple Silicon, keep the runtime and quantization scheme identical across runs. On our M3 benchmark (`BENCHMARKS.md`), Qwen3-0.6B in 4-bit MLX streams at 203.5 tok/s (`0.40 GB` active RAM) versus 66.5 tok/s in bf16 (`1.41 GB` active RAM), while 4-bit dynamic CPU quantization on 1.5B models can shift multiple-choice log-likelihood margins near decision boundaries. Load the exact checkpoint variant you plan to deploy before scoring.

Typical: The base checkpoint under test, or the parent model of an ATELIER adapter run.
Source: Kit `bistro_local/evals/engines.py`; [EleutherAI lm-evaluation-harness (2024)](https://github.com/EleutherAI/lm-evaluation-harness).

### salon.adapter

Attaches a trained LoRA or PEFT adapter on top of the selected base checkpoint before evaluation begins. Leave this blank to score the unadapted base model.

Evaluating the base model and the adapted model side by side on the same row count and seed isolates what your fine-tune actually changed. In `evals/engines.py`, the adapter weights are applied to the active engine before any task prompt is tokenized, so both multiple-choice log-likelihoods and open-ended generations reflect the adapted forward pass without writing a merged copy to disk first.

Typical: Empty for baseline runs; set to a finished ATELIER adapter directory when measuring training gains or forgetting.
Source: Kit `bistro_local/evals/engines.py`; [Hugging Face PEFT documentation (2024)](https://huggingface.co/docs/peft/main/en/conceptual_guides/lora).

### salon.adapter-from-run

Alias: salon.adapter

### salon.compare

Selects two or more finished evaluation runs and reads their task-by-task metrics in one table. A cell shows the run's mean, its standard error and, after the first column, the difference from that first run; a change is marked only when it exceeds twice the combined standard error.

The comparison holds the task list and seed differences visible, not equal: each run keeps the rows it actually scored. A difference within the combined error is marked `≈` and is not evidence of a better model. Completed runs stay on disk and the table reads their `results.json`; ticking a different set only changes the view.

Typical: Compare the unadapted base with one adapter run on the same tasks and row cap; keep the first run as the reference column.
Source: Kit `bistro_local/evals/api.py` and `web/js/salon.js`.

### salon.run-name

Names the evaluation run in the result cards, the run list and a Course. A blank name is filled from the model and the first selected tasks, so two runs with different task sets remain distinguishable.

The name is a record label, not a task id: renaming a run does not rename a task YAML. Use words that state the checkpoint and the change under test, such as `base-vs-lora-r16`. The name appears in the comparison table's column heading and in the job list, where several runs of one model are common.

Typical: A short label naming the checkpoint and the condition being tested.
Source: Kit `bistro_local/evals/runner.py` and `web/js/salon.js`.

### salon.run-on

Chooses the device the evaluation loads the model on: `Auto` picks a local target from the training registry, and an explicit MLX or PyTorch target pins the framework. The target decides the adapter kind that can run: MLX adapters need the Apple GPU, PEFT adapters need PyTorch.

The device is resolved once, in the job's own process, so a run is reproducible with its record. `Auto` prefers MLX where the model has a supported architecture and falls back to PyTorch; a chosen target that is unavailable produces a warning and a fallback rather than a silent change of numbers. Quantization choices apply on MLX only, and the depth probe needs PyTorch.

Typical: `Auto` for a first run; an explicit PyTorch target when comparing a PEFT adapter or using the depth probe.
Source: Kit `bistro_local/evals/spec.py` and `train/backends.py`.

### salon.clear

There is no separate clear action: un-tick every run in the Compare pane. Completed evaluations and their files are never removed by the comparison view.

Typical: Leave one run ticked to read its cells, or tick none to return to the prompt.
Source: Kit `web/js/salon.js`.

### salon.settings

Per-task settings passed as `name=value` pairs to the task's parameterized variables, for example `subject=anatomy` for an MMLU subset or `split=validation` where a task allows it. The task's own YAML supplies defaults; this column only overrides them for this run.

A setting that the task does not declare is rejected by `tasks.resolve`, so a typo becomes an error before any row is scored. Settings are recorded with the run and shown in its results, which keeps two subset runs distinguishable in the comparison table.

Typical: Empty for a fixed task; one pair for a parameterized task such as MMLU.
Source: Kit `bistro_local/evals/tasks.py` and `web/js/salon.js`.

### salon.selected-tasks

Selects the benchmark task definitions that SALON will execute in sequence. Each task YAML specifies its dataset split, Jinja2 prompt template, answer extraction filter, and scoring function.

In `evals/tasks.py`, a task is not just a dataset name: it binds a specific split (`test_split` or `validation_split`), a `doc_to_text` template, a `target_delimiter`, and a scorer (`choice`, `pair`, `exact`, `number`, `regex`, `contains`, or `meter`). Changing a single space in `target_delimiter` or switching `acc` to `acc_norm` changes which option wins on HellaSwag or ARC. Always inspect a rendered preview row before launching a multi-task sweep.

- Match the task type to the capability you trained: use **log-likelihood** multiple-choice tasks (ARC, MMLU, HellaSwag, BoolQ) or minimal pairs (BLiMP) to probe representation shifts, and **generation** tasks (GSM8K, verse scansion) to test multi-step decoding.
- Keep your evaluation tasks separate from any validation split used to pick checkpoints in ATELIER so your final table measures generalization rather than selection bias.

Typical: Start with 1–3 complementary tasks (such as ARC-Easy, GSM8K, and BLiMP) before running a broader suite.
Source: Kit `bistro_local/evals/tasks.py`; [Clark et al., ARC (2018)](https://huggingface.co/datasets/allenai/ai2_arc); [Cobbe et al., GSM8K (2021)](https://huggingface.co/datasets/openai/gsm8k); [EleutherAI lm-evaluation-harness (2024)](https://github.com/EleutherAI/lm-evaluation-harness).

### salon.task

Alias: salon.selected-tasks

### salon.tasks

Alias: salon.selected-tasks

### salon.rows

Caps how many dataset items each selected task evaluates, trading wall-clock runtime against the binomial standard error of the reported score.

In `evals/core.py`, `mean_stderr()` reports the sample standard error Alongside every task mean. For a binary accuracy metric with true rate $p$ over $n$ evaluated rows, the standard error scales as the square root of the sample size:

$$
\text{SE} = \sqrt{\frac{p(1 - p)}{n}}
$$

Here **$\text{SE}$** is the one-sigma standard error of the mean score, **$p$** is the observed accuracy in $[0, 1]$, and **$n$** is the number of evaluated rows. At $p = 0.50$, a 50-row smoke test has $\text{SE} \approx 7.1$ percentage points, a 200-row slice has $\text{SE} \approx 3.5$ points, and 1,000 rows tightens $\text{SE}$ to $1.6$ points.

- Use 50–100 rows during rapid iteration to catch broken chat templates, stop strings, or catastrophic adapter regressions in under a minute.
- Scale to 500+ rows (or `0` for the full split) whenever two models sit within 3–5 percentage points of each other.

Typical: 50–100 rows for fast smoke tests; 500 rows or full split (`0`) for final comparisons.
Source: Kit `bistro_local/evals/core.py`; [EleutherAI lm-evaluation-harness (2024)](https://github.com/EleutherAI/lm-evaluation-harness).

### salon.n

Alias: salon.rows

### salon.few-shot

Sets how many solved demonstration examples (`num_fewshot`) are prepended to each test prompt before the model is queried. Zero evaluates direct zero-shot performance.

In `evals/core.py`, SALON draws $k$ demonstrations per test item from the task's `fewshot_split` (excluding the test row itself) using a deterministic per-row RNG seeded with `seed * 1_000_003 + idx`. Few-shot examples teach small models the expected answer format—such as ending GSM8K arithmetic chains with `#### <number>`—without updating weights, though each added shot increases prompt length and prefill time linearly.

Typical: `0` for chat-tuned models on direct instructions; `4` or `5` for base checkpoints and strict format benchmarks like GSM8K or MMLU.
Source: Kit `bistro_local/evals/core.py`; [Hendrycks et al., MMLU (2021)](https://huggingface.co/datasets/cais/mmlu); [Cobbe et al., GSM8K (2021)](https://huggingface.co/datasets/openai/gsm8k).

### salon.chat-template

Controls whether SALON wraps each evaluation prompt in the tokenizer's chat template (`on`), sends raw plain text (`off`), or decides automatically from the shot count (`auto`).

In `evals/core.py` (`_chat_on()`), `auto` enables chat wrapping when `num_fewshot == 0` and disables it when `num_fewshot > 0`, because concatenated plain-text demonstrations clash with single-turn `<|im_start|>user` wrappers. Instruction-tuned checkpoints often lose 10–30 points on zero-shot generation tasks if their chat tags are omitted, whereas base pretrained models expect raw text continuations without role markers.

Typical: `auto` for mixed runs; `on` for zero-shot chat models; `off` for base checkpoints and multi-shot continuation tasks.
Source: Kit `bistro_local/evals/core.py`; [Hugging Face Transformers chat templating guide (2024)](https://huggingface.co/docs/transformers/main/en/chat_templating).

#### auto

Uses the task YAML's `bistro.chat` setting when specified, and otherwise applies the tokenizer chat template on zero-shot runs (`num_fewshot == 0`) while leaving multi-shot prompts as raw text.

#### on

Wraps every evaluation prompt in the tokenizer's user/assistant chat turn markers before scoring or generation, matching how instruction-tuned checkpoints are prompted in BISTRO.

#### off

Sends the rendered `doc_to_text` string directly to the model with no chat role tags, preserving exact token boundaries for base models and log-likelihood continuation benchmarks.

### salon.probes

Enables internal diagnostic instruments (`calibration` and `depth`) during multiple-choice log-likelihood evaluation so you can inspect confidence calibration and layer-by-layer answer formation alongside raw accuracy.

A model can hit 60% accuracy by guessing with 99% confidence on every item or by assigning calibrated probabilities that track its true hit rate. In `evals/core.py`, the **calibration** probe partitions normalized choice probabilities into $B = 10$ equal-width bins and computes Expected Calibration Error (Guo et al., 2017):

$$
\text{ECE} = \sum_{b=1}^{B} \frac{|I_b|}{n} \bigl|\text{acc}(I_b) - \text{conf}(I_b)\bigr|
$$

Here **$I_b$** is the set of items whose top choice probability falls into bin $b$, **$n$** is the total item count, **$\text{acc}(I_b)$** is the empirical accuracy inside bin $b$, and **$\text{conf}(I_b)$** is the mean top-choice probability in that bin, reported alongside the top-two probability margin $p_{(1)} - p_{(2)}$.

- Enable **calibration** when comparing quantized or DPO-tuned checkpoints to see whether post-training sharpened overconfidence (`ECE` rising while accuracy stays flat).
- Enable **depth** (the logit-lens probe of nostalgebraist, 2020) on local PyTorch runs to project each layer's hidden state through the final unembedding matrix and measure both `first` (the depth fraction where the gold choice first takes the lead) and `settled` (the depth fraction after which later layers stop overturning it).

Typical: Enable `calibration` on all multiple-choice sweeps; add `depth` when diagnosing which transformer layers an adapter or quantization scheme perturbs.
Source: Kit `bistro_local/evals/core.py`; [Guo et al., On Calibration of Modern Neural Networks (2017)](https://arxiv.org/abs/1706.04599); [nostalgebraist, interpreting GPT: the logit lens (2020)](https://www.lesswrong.com/posts/AcKRB8wDpdaN6v6ru/interpreting-gpt-the-logit-lens).

### salon.max-new-tokens

Sets the maximum number of completion tokens generated per item on open-ended (`generate_until`) tasks. Ignored by `multiple_choice` and `loglikelihood` tasks.

Setting this cap too low truncates chain-of-thought derivations before the final answer appears. On GSM8K (`evals/scorers.py`), the `number` scorer extracts the figure after `####`; if a 256-token cap cuts off a 300-token derivation before `####`, the item scores `0.0` even when the algebra is right. Match the cap to the longest expected reasoning chain and rely on `stop` strings (`until`) to terminate concise answers early.

Typical: `64–128` for short factual answers or verse stanzas; `256–512` for multi-step math (GSM8K) or reasoning models.
Source: Kit `bistro_local/evals/core.py`; [Cobbe et al., GSM8K (2021)](https://huggingface.co/datasets/openai/gsm8k); [Transformers generation reference (2024)](https://huggingface.co/docs/transformers/main/en/main_classes/text_generation).

### salon.max-tokens

Alias: salon.max-new-tokens

### salon.temperature

Scales raw vocabulary logits before sampling on open-ended (`generate_until`) benchmark tasks. A value of `0` runs deterministic greedy decoding.

During generation, the engine divides each token's logit by temperature before computing the softmax distribution:

$$
p_i = \frac{\exp(z_i / T)}{\sum_j \exp(z_j / T)}
$$

Here **$z_i$** is token $i$'s raw logit, **$T$** is the temperature scalar, and **$p_i$** is the resulting sampling probability. Multiple-choice (`multiple_choice`) and minimal-pair (`loglikelihood`) tasks score exact teacher-forced log-likelihoods and ignore temperature completely. For generation benchmarks, set $T = 0$ so every contender is judged by its deterministic argmax trajectory rather than sampling luck.

Typical: `0` (greedy decoding) for reproducible benchmark comparisons; `0.6–0.8` only when evaluating creative verse scansion or pass@k diversity.
Source: Kit `bistro_local/evals/core.py` and `engines.py`; [Holtzman et al., The Curious Case of Neural Text Degeneration (2020)](https://arxiv.org/abs/1904.09751).

### salon.seed

Fixes the pseudo-random number generator seed used to select dataset subsets and per-row few-shot demonstrations.

In `evals/core.py`, row $n$ draws its few-shot examples with `random.Random(seed * 1_000_003 + idx)`. Keeping `seed` at `1234` across two evaluation runs guarantees that every contender sees the exact same test rows and the exact same prepended demonstrations in the same order. Change the seed to `1235` or `42` when you want to verify that a leaderboard gain survives a fresh draw of few-shot examples.

Typical: `1234` (the harness default) held constant across all models in a comparison table.
Source: Kit `bistro_local/evals/core.py`; [EleutherAI lm-evaluation-harness (2024)](https://github.com/EleutherAI/lm-evaluation-harness).

### salon.run-evaluation

Starts scoring the active model (or the comparison queue) over all selected tasks and streams per-task metrics, standard errors, probe summaries, and sample item transcripts into the SALON workspace.

While the run is active, `score_docs()` emits progress updates every 10% of the row budget and records each item's prompt tail, predicted choice or generated text, gold target, and individual score (`0.0` or `1.0`). You can stop a long sweep mid-task; completed rows and earlier tasks remain visible for inspection.

Typical: Run a 50-row pass first to verify prompts and answer extraction, then run your full row budget.
Source: Kit `bistro_local/evals/core.py` and `runner.py`; [EleutherAI lm-evaluation-harness (2024)](https://github.com/EleutherAI/lm-evaluation-harness).

### salon.name

Sets the identifier for a custom task definition saved to `<root>/evals/tasks/<name>.yaml`. Task names accept ASCII letters, digits, underscores, hyphens, and dots (`^[A-Za-z0-9][A-Za-z0-9_.\-]{0,79}$`).

Use a descriptive slug that encodes both the domain and the evaluation regime—such as `sonnet_iambic_5ft` or `sql_schema_exact`—so results tables and ATELIER reward selectors stay self-explanatory months later. Saving a task under an existing user task name updates that YAML file in place.

Typical: A short lowercase slug with underscores, such as `medical_qa_mc` or `iambic_pentameter_4line`.
Source: Kit `bistro_local/evals/tasks.py`; [EleutherAI lm-evaluation-harness task guide (2024)](https://github.com/EleutherAI/lm-evaluation-harness).

### salon.task-name

Alias: salon.name

### salon.output

Selects the evaluation mechanism for a custom task: `generate_until` for free-form text generation, `multiple_choice` for log-likelihood ranking over candidate answers, or `loglikelihood` for minimal-pair sentence scoring.

In `evals/core.py`, `multiple_choice` tasks evaluate the teacher-forced log-likelihood $\ell_i = \log P(\text{choice}_i \mid \text{prompt})$ of each candidate continuation without running autoregressive sampling. To prevent longer strings from losing simply because they multiply more token probabilities together, length-normalized accuracy (`acc_norm`) divides by character length:

$$
s_i = \frac{\ell_i}{\max(1, |c_i|)}
$$

Here **$s_i$** is candidate $i$'s normalized score, **$\ell_i$** is the sum of token log-probabilities across candidate $c_i$, and **$|c_i|$** is its character length. Use `multiple_choice` for small models whose free-form formatting is brittle, and `generate_until` when the model must construct the answer from scratch.

Typical: `multiple_choice` for classification and discrimination benchmarks; `generate_until` for math, code, and verse generation.
Source: Kit `bistro_local/evals/core.py` and `scorers.py`; [Clark et al., ARC (2018)](https://huggingface.co/datasets/allenai/ai2_arc); [Zellers et al., HellaSwag (2019)](https://huggingface.co/datasets/Rowan/hellaswag).

### salon.output-type

Alias: salon.output

### salon.dataset

Names the Hugging Face Hub dataset repository (`dataset_path`) or local JSONL/CSV/Parquet file (`bistro.local_file`) supplying evaluation rows for a custom task.

In `evals/rows.py`, SALON loads only the requested split and row cap, caching Hub splits under your configured datasets folder. When testing a domain-specific adapter, point this field at a held-out local `.jsonl` file that was never mixed into your ATELIER training split so you measure true out-of-sample accuracy.

Typical: A Hub dataset ID such as `allenai/ai2_arc` or `openai/gsm8k`, or a local held-out `.jsonl` path.
Source: Kit `bistro_local/evals/rows.py` and `tasks.py`; [Hugging Face dataset viewer API (2024)](https://huggingface.co/docs/dataset-viewer).

### salon.dataset-hub-or-local-file

Alias: salon.dataset

### salon.config

Specifies the dataset subset or configuration name (`dataset_name` in Hugging Face `datasets`) when a single Hub repository hosts multiple sub-tasks. Leave blank for single-config datasets or local files.

Benchmarks like `allenai/ai2_arc` (`ARC-Easy` versus `ARC-Challenge`), `cais/mmlu` (57 subject subsets), and `nyu-mll/blimp` (67 linguistic paradigms) store separate schemas or subject splits under one repository ID. In `evals/tasks.py`, parameterized tasks can also template `{{subject}}` inside `dataset_name` so you can pick the subset directly in the UI.

Typical: `ARC-Easy`, `ARC-Challenge`, `main` (for `openai/gsm8k`), or empty when the dataset has only one default configuration.
Source: Kit `bistro_local/evals/tasks.py`; [Clark et al., ARC (2018)](https://huggingface.co/datasets/allenai/ai2_arc); [Warstadt et al., BLiMP (2020)](https://huggingface.co/datasets/nyu-mll/blimp).

### salon.subset-config

Alias: salon.config

### salon.split

Selects which dataset split (`test`, `validation`, or `train`) SALON reads evaluation items from.

Published benchmarks sometimes withhold test labels on the Hub (for example, HellaSwag evaluates on `validation`), while others provide a labeled `test` split (GSM8K, ARC, MMLU). If your task also uses `num_fewshot > 0`, `evals/tasks.py` draws demonstrations from `fewshot_split` (or `training_split` when present) so few-shot examples do not consume your test rows.

Typical: `test` for GSM8K, ARC, and MMLU; `validation` for HellaSwag and BoolQ.
Source: Kit `bistro_local/evals/rows.py` and `tasks.py`; [Zellers et al., HellaSwag (2019)](https://huggingface.co/datasets/Rowan/hellaswag); [Clark et al., BoolQ (2019)](https://huggingface.co/datasets/google/boolq).

### salon.prompt

Defines the sandboxed Jinja2 template (`doc_to_text`) that turns each dataset row's columns into the prompt text shown to the model.

In `evals/tasks.py`, `render()` evaluates `{{ column }}` expressions against the row dictionary with `keep_trailing_newline=True` and a custom `re_sub` filter. Small changes in phrasing, trailing whitespace, or answer cue markers (such as ending with `Answer:` versus `Solution:`) can shift a 1B model's score by 10+ points. Use the preview button to inspect the exact rendered string before saving.

Typical: A concise Jinja2 template ending with an explicit answer cue, such as `Question: {{question}}\nAnswer:`.
Source: Kit `bistro_local/evals/tasks.py`; [EleutherAI lm-evaluation-harness (2024)](https://github.com/EleutherAI/lm-evaluation-harness).

### salon.prompt-template-jinja-doc-to-text

Alias: salon.prompt

### salon.target

Defines the Jinja2 expression or column name (`doc_to_target`) that extracts the gold reference answer or correct choice index from each dataset row.

For `generate_until` tasks, `doc_to_target` yields the reference string (or list of acceptable strings) passed to the text scorer. For `multiple_choice` tasks (`evals/tasks.py:gold_index`), it resolves either to an integer index (`0`, `1`, ...) into `doc_to_choice` or to the matching label string (such as `"A"` or `"B"`). Never reference `doc_to_target` inside `doc_to_text`, or the prompt will leak the gold answer to the model.

Typical: `{{answer}}` for text generation tasks, or `{{choices.label.index(answerKey)}}` for ARC-style multiple-choice rows.
Source: Kit `bistro_local/evals/tasks.py`; [Clark et al., ARC (2018)](https://huggingface.co/datasets/allenai/ai2_arc); [EleutherAI lm-evaluation-harness (2024)](https://github.com/EleutherAI/lm-evaluation-harness).

### salon.target-doc-to-target

Alias: salon.target

### salon.choices

Defines the column name, Jinja2 expression, or literal list (`doc_to_choice`) supplying the candidate continuations for a `multiple_choice` or `pair` task.

In `evals/tasks.py`, if `doc_to_choice` is a single expression like `{{choices.text}}`, `render()` preserves its Python list value directly rather than stringifying it. Each candidate is appended to the prompt after `target_delimiter` (default `" "`) and scored by teacher-forced log-likelihood. For `pair` tasks (such as BLiMP), supply a two-element list `[{{sentence_good}}, {{sentence_bad}}]` with `doc_to_target: 0`.

Typical: `{{choices.text}}` for ARC-style dictionaries, `["no", "yes"]` for BoolQ, or `[{{sentence_good}}, {{sentence_bad}}]` for minimal pairs.
Source: Kit `bistro_local/evals/tasks.py`; [Clark et al., BoolQ (2019)](https://huggingface.co/datasets/google/boolq); [Warstadt et al., BLiMP (2020)](https://huggingface.co/datasets/nyu-mll/blimp).

### salon.choices-for-multiple-choice-one-per-line-or-column

Alias: salon.choices

### salon.scorer

Selects the rule (`bistro.scorer` in `evals/scorers.py`) that maps each model prediction and gold reference to a score in $[0, 1]$. Also callable as an RL reward function in ATELIER (`scorers.reward()`).

SALON separates **likelihood scorers** (`choice`, `pair`), which compare teacher-forced log-probabilities without generating text, from **text scorers** (`exact`, `contains`, `regex`, `number`, `meter`), which grade a generated string after stop-sequence truncation (`until`) and output filtering (`bistro.filter`). Choosing the wrong scorer turns right answers into false zeros: a chat model that replies `"The answer is 42."` scores `0.0` under `exact` against `"42"`, but `1.0` under `number`.

- Use **`choice`** (with `acc` and `acc_norm`) for multiple-choice options, **`pair`** for grammaticality or preference minimal pairs ($\log P(\text{good}) > \log P(\text{bad})$), and **`number`** for math problems where the final number (or the value after `####`) is compared with `rel_tol=1e-6`.
- Use **`meter`** to score generated poetry line-by-line via **Calliope-ts** (or the built-in CMU Pronouncing Dictionary aligner with `MIN_FIT = 0.78`), returning the fraction of lines that scan in the target meter and foot count.

Typical: `choice` for `multiple_choice` tasks; `number` for math; `exact` or `regex` for short factual generation; `meter` for verse scansion.
Source: Kit `bistro_local/evals/scorers.py` and `meter.py`; [Calliope-ts (2024)](https://www.npmjs.com/package/calliope-ts); [CMU Pronouncing Dictionary](https://github.com/cmusphinx/cmudict).

### salon.args

Passes a JSON object of keyword arguments (`bistro.scorer_args`) to the selected scorer, with Jinja2 row interpolation (`{{column}}`) supported inside string values.

In `evals/scorers.py`, each scorer accepts targeted options: `{"ignore_case": true, "strip": true}` for `exact` and `contains`; `{"pattern": "Answer:\\s*([A-D])", "group": 1}` for `regex`; `{"norm": true}` for length-normalized `choice`; and `{"meter": "iambic", "feet": 5, "lines": 4}` for `meter` scansion when the meter is fixed across the task rather than read from per-row columns.

Typical: `{}` for default scorer behavior, or `{"meter": "iambic", "feet": 5, "lines": 4}` for a fixed-form verse task.
Source: Kit `bistro_local/evals/scorers.py` and `core.py`; [Calliope-ts (2024)](https://www.npmjs.com/package/calliope-ts).

### salon.scorer-args-json

Alias: salon.args

### salon.filter

Extracts or cleans the scored span from a generated completion (`bistro.filter` in `evals/core.py`) before the text scorer runs.

Reasoning and chat models frequently prepend `<think>...</think>` traces or conversational preamble before stating their final answer. In `evals/core.py` (`apply_filter()`), setting `strip_think` removes `<think>...</think>` blocks, `first_line` takes the first non-empty line, and any other string is compiled as a regular expression whose first capture group (`m.group(1)`) is passed to the scorer.

Typical: Empty for `number` and `meter` tasks; `strip_think` for reasoning models; `first_line` or a capture regex for short-answer generation.
Source: Kit `bistro_local/evals/core.py`; [EleutherAI lm-evaluation-harness (2024)](https://github.com/EleutherAI/lm-evaluation-harness).

### salon.output-filter-regex-or-first-line-strip-think

Alias: salon.filter

### salon.stop

Defines comma-separated stop strings (`until` in the task YAML) that halt generation and truncate any trailing text on `generate_until` tasks.

Without stop sequences, a base model completing a few-shot prompt will finish answering the test question and immediately hallucinate the next `"Question:"` turn, corrupting `exact` or `number` extraction. Setting `\n\n,Question:` cuts the completion cleanly at the end of the answer and saves wasted decode tokens.

Typical: `\n\n,Question:,</s>` for few-shot completion prompts; empty when scoring full multi-stanza outputs.
Source: Kit `bistro_local/evals/core.py` and `tasks.py`; [EleutherAI lm-evaluation-harness (2024)](https://github.com/EleutherAI/lm-evaluation-harness).

### salon.stop-sequences-comma-separated

Alias: salon.stop

### salon.preview

Loads one real dataset row and renders the exact `doc_to_text` prompt, candidate `choices`, and `doc_to_target` reference without running the model.

Checking a live preview catches the three most common custom-task bugs in seconds: a misspelled dataset column name (`StrictUndefined` in `evals/tasks.py` flags it immediately), a missing space between prompt and continuation, or a `doc_to_target` expression that resolves to a string label when the `choice` scorer expects an integer index.

Typical: Always click Preview before saving a new or edited task definition.
Source: Kit `bistro_local/evals/tasks.py` and `api.py`; [EleutherAI lm-evaluation-harness (2024)](https://github.com/EleutherAI/lm-evaluation-harness).

### salon.preview-1-row

Alias: salon.preview

### salon.save-task

Validates the task fields (`evals/tasks.py:validate`) and writes the normalized YAML definition to `<root>/evals/tasks/<name>.yaml`, adding it to SALON's task selector immediately.

If validation finds a missing split, an incompatible `output_type` and `scorer` pair, or an invalid task name, `validate()` returns plain-English errors before touching disk. Once saved, the YAML file is portable and uses the same core keys (`task`, `dataset_path`, `doc_to_text`, `doc_to_target`, `doc_to_choice`, `num_fewshot`) as `lm-evaluation-harness`.

Typical: Save after `validate()` and a 1-row preview confirm the rendered prompt and target.
Source: Kit `bistro_local/evals/tasks.py`; [EleutherAI lm-evaluation-harness (2024)](https://github.com/EleutherAI/lm-evaluation-harness).

### salon.lm-eval-task-search

Searches the upstream `EleutherAI/lm-evaluation-harness` repository tree for task YAMLs by name so you can import standard community benchmarks into SALON.

In `evals/tasks.py` (`search_hub_tasks()`), SALON queries the harness repository index and caches the list locally. Tasks defined purely by data and Jinja templates import and run directly in SALON's built-in engine; tasks that rely on custom Python `!function` hooks are marked `needs: lm-eval` and run through the `lm_eval` CLI bridge (`evals/harness.py`) when installed.

Typical: Search by benchmark family prefix, such as `arc_`, `mmlu_`, `hellaswag`, `winogrande`, or `blimp_`.
Source: Kit `bistro_local/evals/tasks.py` and `harness.py`; [EleutherAI lm-evaluation-harness (2024)](https://github.com/EleutherAI/lm-evaluation-harness).

### salon.add-to-mine

Downloads the selected `lm-evaluation-harness` task YAML (along with any `include:` parent templates it inherits from), merges them into a standalone task file under `<root>/evals/tasks/`, and registers it in your task list.

Resolving `include:` chains at import time (`evals/tasks.py:fetch`) produces a single self-contained YAML file that you can inspect, preview on one row, or customize in the task editor without needing network access on future runs.

Typical: Import the specific subtasks you need rather than cloning hundreds of unused benchmark YAMLs.
Source: Kit `bistro_local/evals/tasks.py`; [EleutherAI lm-evaluation-harness (2024)](https://github.com/EleutherAI/lm-evaluation-harness).

### salon.lines

Displays the line-by-line scansion table produced by the verse meter workbench: each line's detected meter family, foot count, stress pattern (`U`/`S`), syllable count, fit score in $[0, 1]$, and whether it matches your requested form.

When **Calliope-ts** is installed in the JavaScript toolbox (`evals/meter.py`), SALON runs phonological stanza-aware scansion; otherwise the built-in CMU Pronouncing Dictionary (`cmudict.dict`) dynamic-programming aligner scores every syllable against beat costs (`P=(0.0, 0.9)` for primary stress, `W=(0.7, 0.0)` for unstressed) and requires `fit >= 0.78` (`MIN_FIT`) with a `0.02` margin (`TIE`) over competing meters.

Typical: Inspect individual failing lines to see whether a mismatch came from an extra syllable, a headless opening foot, or an inverted stress beat.
Source: Kit `bistro_local/evals/meter.py`; [Calliope-ts (2024)](https://www.npmjs.com/package/calliope-ts); [CMU Pronouncing Dictionary](https://github.com/cmusphinx/cmudict).

### salon.lines-of-verse

Alias: salon.lines

### salon.meter

Selects the target poetic foot pattern (`iambic`, `trochaic`, `anapestic`, `dactylic`, or `amphibrachic`) when testing lines in the verse scansion workbench.

In `evals/meter.py` (`UNITS`), each meter repeats a canonical weak/strong (`U`/`S`) unit: `iambic` is `US` (da-DUM), `trochaic` is `SU` (DUM-da), `anapestic` is `UUS` (da-da-DUM), `dactylic` is `SUU` (DUM-da-da), and `amphibrachic` is `USU` (da-DUM-da). Leave on `(detect only)` to see which meter each line scans as without enforcing a target.

Typical: `iambic` for English blank verse, heroic couplets, and sonnets; `(detect only)` for open scansion diagnosis.
Source: Kit `bistro_local/evals/meter.py`; [Calliope-ts (2024)](https://www.npmjs.com/package/calliope-ts); [CMU Pronouncing Dictionary](https://github.com/cmusphinx/cmudict).

#### (detect only)

Reports each line's best-fitting meter family, foot count, stress string, and fit score without grading against a fixed target form.

#### iambic

Matches binary rising rhythm (`US`, unstressed followed by stressed beat), the standard foot of English blank verse and sonnets.

#### trochaic

Matches binary falling rhythm (`SU`, stressed followed by unstressed beat), frequent in songs, chants, and catalectic verse where the final weak syllable drops.

#### anapestic

Matches ternary rising rhythm (`UUS`, two unstressed syllables followed by a stressed beat), used in comic verse, ballads, and limericks.

#### dactylic

Matches ternary falling rhythm (`SUU`, one stressed beat followed by two unstressed syllables), classical hexameter's base foot and common in English waltz-rhythm verse.

#### amphibrachic

Matches ternary rocking rhythm (`USU`, a stressed syllable flanked by two unstressed beats), often allowing catalexis at the line ending.

### salon.feet

Sets the target number of metrical feet (strong beats, `1` to `10`) per line in the verse scansion workbench.

Combined with `salon.meter`, this defines the exact line template: `iambic` + `5` feet is iambic pentameter (10 syllables in strict form, allowing headless opening feet or feminine endings in `evals/meter.py`), while `iambic` + `4` feet is tetrameter. The workbench reports the `share` of lines matching both `meter` and `feet`—the exact scalar reward ATELIER uses when training verse models with GRPO.

Typical: `5` (pentameter) for sonnets and blank verse; `4` (tetrameter) for quatrains and ballads.
Source: Kit `bistro_local/evals/meter.py` and `scorers.py`; [Calliope-ts (2024)](https://www.npmjs.com/package/calliope-ts).

### salon.scan

Runs the phonological scansion engine (`evals/meter.py:scan_text`) over the verse lines in the workbench and displays per-line stress patterns, syllable counts, detected meter, fit scores, and overall form match rate.

Use this workbench to sanity-check how the `meter` scorer reads candidate poems before launching a full SALON evaluation or an ATELIER reinforcement-learning run (`scorers.reward("meter", ...)`). The output header names whether `calliope-ts` or the built-in `cmudict` aligner answered.

Typical: Paste a 4-line or 14-line stanza and click Scan to verify stress alignment and `share` scoring.
Source: Kit `bistro_local/evals/meter.py`; [Calliope-ts (2024)](https://www.npmjs.com/package/calliope-ts); [CMU Pronouncing Dictionary](https://github.com/cmusphinx/cmudict).

### salon.weights
This selector quantizes model weights while SALON loads the subject, so an evaluation can measure a smaller checkpoint without converting it first.

`none` keeps the weights as stored. The MLX choices replace float weights with a lower-bit representation at load: `dyn6` and `dyn4` measure each block's cost and give the most sensitive blocks a higher width, while `q6` and `q8` apply a uniform width. Dynamic 6-bit at a 6/8 mix works out at about 6.75 bits per weight and dynamic 4-bit at a 4/6 mix at about 4.75. Quantization changes the scores, so a task result from a quantized load belongs to that load, not to the source checkpoint. The converted copy is kept and reused; if a source was downloaded only to produce it, the app removes the source afterward. Source: kit `web/js/salon.js`, `bistro_local/evals`.

Typical: `none` for a reference score; `mlx dyn6` when scoring the load you plan to serve.
Source: kit `web/js/salon.js`; Apple MLX, mlx-lm quantization.

### salon.kv-cache
This selector compresses the attention cache used during a SALON run, which matters when a task generates long answers.

The blank choice keeps full precision. `uniform:8:8:5000` stores eight-bit keys and values after the first five thousand tokens, which halves cache bytes for long generations while keeping early tokens exact. The TurboQuant choices rotate and code the cache at K8 / V4 or K8 / V3; keys keep more bits because softmax amplifies key error. `kv800:2:1:0` is an LFM3-derived rule used as a quality check, not a general recommendation. These formats run through the MLX path; other backends report the choice as unavailable rather than silently changing their cache. A compressed cache changes token probabilities, so compare a small task's score against full precision before treating a difference as a model effect. Source: kit `web/js/salon.js`.

Typical: blank for a reference score; `uniform:8:8:5000` when a long task needs the memory.
Source: KIVI (Liu et al. 2024, arXiv 2402.02750); kit `web/js/salon.js`.
