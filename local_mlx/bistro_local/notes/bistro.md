# BISTRO · hover documentation

### bistro.system-prompt

A system instruction is text placed before the conversation to describe the role, task or constraints you want the model to follow. It influences token probabilities through the **checkpoint**’s learned behaviour; it is not a separate rule engine. A longer instruction consumes context and prefill work on every new prefix. Contradictory instructions can make results less predictable. Inspect the rendered prompt when changing templates, because some templates combine the system text with the first user turn.

- A model trained to follow roles may respond strongly to this text, while a raw base **checkpoint** may treat the same words as ordinary continuation material. The template’s handling of the system role therefore matters as much as the visible instruction.
- Make the request concrete: specify the task, audience and important output constraints. If it conflicts with earlier turns or retrieved passages, inspect the assembled context before blaming temperature. Changing the system prompt creates a new input experiment; retain it alongside any response used for evaluation.

Typical: State the task and important constraints plainly; use a few concrete sentences.
Source: [Transformers generation reference](https://huggingface.co/docs/transformers/main/en/main_classes/text_generation)

### bistro.system-preset

A personality preset fills the system-instruction box with a prepared starting text. It changes the prompt, not the weights, sampler, saved project or training objective. Read and edit the resulting text before sending: a poet prompt can encourage a manner but cannot guarantee metre or literary quality. Raw completion removes the system instruction for continuation-style work. This differs from a template preset, which controls role markers, and a **Recipe**, which stores a module’s dial values.

- There are three different reusable objects in the frame. A **Course** files work and its history, a **Recipe** restores dial values, and this preset writes a system instruction. Applying one does not imply that the others changed.
- After selection, the editable prompt is the source of truth for the request. For a translation or formal-poetry task, include the actual source and constraints rather than relying on a role name. Check the output against those constraints independently; an authoritative-sounding persona can still produce errors.

Typical: Default Assistant for general use; Raw for deliberate continuation of a base-model prompt.

#### Default Concise Assistant

Fill the system text with the kit’s general concise-assistant instruction. It is a prompt starting point, not a different **checkpoint** or sampling recipe. Read the resulting system field and adapt it to the actual task.

#### Raw / Base Completion (No System Prompt)

Clear the system instruction for continuation-oriented work. This alone does not remove chat role markers; select the compatible raw/**template** mode separately and inspect the actual prompt suffix.

#### Avant-Garde Poet & Lyricist

Fill the system instruction for experimental poetry or lyrics. It can encourage a manner but cannot guarantee metre, formal quality or fidelity to a literary source. Retain the actual prompt and evaluate outputs in **context**.

#### Step-by-Step Analytical Reasoner

Fill an instruction asking for structured analysis. A request to explain steps is not a validation of those steps or an **activation**-level record of the model’s computation. Check substantive answers independently.

#### Bistro Sommelier of Small Models

Fill the kit-specific model-advice role. The model’s generated recommendations depend on its training and supplied **context**; repository compatibility and resource claims still need current code/metadata evidence.

#### Default Assistant

Use the general assistant instruction and inspect its resulting text. This is a personality prompt, distinct from **template** formatting or saved generation settings.

#### Poet

Use the poetry-oriented system instruction as an editable starting point. Judge formal and literary constraints from the output rather than assuming a prompt name enforces them.

#### Raw (No System Prompt)

Leave the system instruction empty. Raw token formatting remains a separate choice in the **template** control.

#### Stepwise Reasoner

Request an analytical response style. Generated steps can contain errors; keep a known-answer or independent check for substantive claims.

#### SML Sommelier

Use the kit-oriented advisory prompt. It cannot replace inspected runtime facts or measurements for choosing a model.

### bistro.history-turns

Earlier user/assistant exchanges can be included before your new message so the model has conversational **context**. This value limits recent exchanges in the current implementation; zero means a single-turn request, not unlimited history. More history uses more context, prompt processing and attention-cache memory. It can preserve useful references or carry stale instructions and errors forward. The input-token cap is another limit, so a large turn count does not guarantee every earlier token survives.

- The visible chat is a record of what happened, while the model’s context is the text actually sent on the current request. Those can differ. In the current shared prompt builder, zero suppresses earlier exchanges; it does not disable the cap by retaining everything.
- This convention needs care if a future page introduces a separate “history limit off” switch. Long tool transcripts, retrieved passages and system instructions also occupy context. Inspect the final token count and truncation result when a model unexpectedly loses an earlier **reference**.

Typical: Keep enough turns for the task; inspect long-chat context rather than assuming the whole transcript is included.

### bistro.template-mode

Alias: atelier.chat_template

### bistro.template-preset

Alias: atelier.chat_template

### bistro.custom-jinja-chat-template

Alias: atelier.chat_template

### bistro.add-generation-prompt

Many chat templates end the prompt with the assistant’s opening role marker so the next generated token belongs to an answer. This switch asks the **template** formatter to add that cue. It is not an extra user question and usually has no useful meaning for raw completion. Some templates add no text for this flag. Continuing a partially written final message is a different operation; combining the two can be invalid, so inspect the formatted suffix when changing either.

Typical: On for a new assistant reply with a compatible chat template.
Source: [Transformers generation reference](https://huggingface.co/docs/transformers/main/en/main_classes/text_generation)

### bistro.continue-final-message

An unfinished assistant message can be supplied as a prefix, such as the opening of a structured answer. This asks the formatter to continue that last message rather than closing it and starting another assistant turn. It changes the prompt boundary, not the maximum output length. The **template** must support the intended continuation. Check the final role and special tokens; adding a new generation header at the same time can conflict with this mode.

Typical: Off for ordinary conversation; on only for a deliberately unfinished final message.
Source: [Transformers generation reference](https://huggingface.co/docs/transformers/main/en/main_classes/text_generation)

### bistro.max-new-tokens

The model generates vocabulary tokens, which may be words, word pieces, punctuation or whitespace. This cap limits newly generated tokens, separate from the tokens already in the prompt. A larger allowance permits longer answers and more work, but does not force a complete or correct answer; an end-of-turn token or stop rule may finish earlier. A small cap can cut a sentence, code block or reasoning trace in half. Reasoning tokens consume the same generation allowance on supported paths.

- For example, requesting 512 new tokens after a 2,000-token prompt can require attention state for roughly 2,512 positions on an ordinary growing-**cache** path, subject to the model’s own limits and special tokens. The allowance is an upper bound, not a promise of that many tokens or that many words.
- A thinking model may spend much of it before the visible final answer. If an answer ends abruptly, inspect whether the cap, a model end marker or a custom stop string fired before increasing several length controls together.

Typical: 256–512 for a short answer; increase for code or reasoning after observing actual output.
Source: [Transformers generation reference](https://huggingface.co/docs/transformers/main/en/main_classes/text_generation)

### bistro.sweep-tokens

Alias: bistro.max-new-tokens

### bistro.temperature

Before sampling, divide each vocabulary score by temperature: 

$$
p_i\propto\exp(z_i/T)
$$

Here **zᵢ** is token i’s raw score, **T** is positive temperature, and **pᵢ** is its probability after normalization over the vocabulary. The proportionality sign means the exponentials are divided by their total so probabilities sum to one.

Lower temperatures concentrate probability on likely continuations; higher temperatures spread it across alternatives. This changes variety, not the model’s knowledge or a calibrated level of creativity. Filters such as top-p and min-p can then remove candidates, so their effects interact. Greedy decoding does not use stochastic sampling in the same way. Keep other filters simple while learning how this **checkpoint** responds.

A **logit** is a raw vocabulary score before probability normalization. Dividing scores by a lower T makes their differences larger relative to one another; it does not rank factual statements by truth.

- If two candidates had similar scores, even a small temperature change can alter which one is sampled. Greedy decoding selects the top allowed candidate without that random draw.
- Compare several seeds when evaluating sampled writing, and avoid judging a model change from one especially good continuation. The checkpoint’s own documented sampler is the right reference when reproducing an author’s result.

Typical: About 0.7–1.0 for exploratory prose; follow a checkpoint’s documented recipe when reproducing its results.
Source: [Transformers generation reference](https://huggingface.co/docs/transformers/main/en/main_classes/text_generation)

### bistro.top-p-nucleus

Nucleus sampling sorts candidates by **probability** and keeps the smallest prefix whose cumulative probability reaches p. The candidate count adapts to uncertainty: a confident next token can leave a tiny set, while an uncertain position leaves many. Lowering p excludes more tail possibilities but can make phrasing repetitive; raising it permits rarer continuations. It acts with temperature and any other filters, so aggressive settings can collapse the candidate set. A high p is not a factual-accuracy setting.

- Suppose the leading candidates carry probabilities 0.7, 0.2 and 0.05 before the remaining tail. A nucleus near 0.9 can keep the first two, while another prefix with a flatter distribution can retain many more. This adaptation is its purpose.
- Exact boundary handling follows the backend. A low threshold may remove a necessary rare name or a surprising but valid poetic word. Test factual and vocabulary-sensitive examples, not only smooth prose. Keep temperature fixed while first exploring this cutoff so two **probability**-shaping operations do not change together.

Typical: 0.9–0.95 for an initial sampling comparison; 1 removes this filter.
Source: [Holtzman et al., nucleus sampling](https://arxiv.org/abs/1904.09751)

### bistro.top-k

At each generated position, retain only the k highest-scoring vocabulary candidates before sampling. Unlike top-p, the maximum count stays fixed even when the distribution is very confident or uncertain. A small k can exclude useful rare words; a large k can leave an unhelpful **probability** tail. Zero disables this filter on the exposed path. Several filters may apply together, so top-k can silently become the tightest restriction even when top-p is high.

- A fixed-count filter treats a confident and uncertain prefix alike in one respect: it never retains more than k candidates. But the removed probability mass can be tiny in one case and substantial in another.
- In code or a quotation, the correct next token may be rare under the **checkpoint** and fall outside that set. The filter cannot recognize that situation. A practical comparison uses the same prompt and seeds with k disabled and enabled, checking constraint failures and unusual vocabulary as well as perceived fluency.

Typical: 0 for no fixed-count restriction, or 40–50 for a controlled comparison.
Source: [Fan et al.](https://arxiv.org/abs/1805.04833)

### bistro.min-p

Keep tokens whose **probability** is at least a fraction of the most likely token’s probability: 

$$
p_i\geq m\,p_{max}
$$

Here **pᵢ** is a candidate token’s probability, **pₘₐₓ** is the largest candidate probability, and **m** is the selected min-p fraction. A candidate survives only when its probability clears this relative threshold, subject to the backend’s other filters.

This makes the cutoff relative to the model’s confidence. Raising m removes more weak alternatives; lowering it allows a wider tail. It is different from keeping a fixed number of tokens or a fixed cumulative mass. Temperature and other filters change the distribution it receives. Inspect rare words and proper names as well as fluency when tuning.

- For example, if the most likely token has **probability** 0.4 and m is 0.05, the relative cutoff is 0.02. At another prefix where the best probability is 0.1, the same m gives a cutoff of 0.005.
- These numbers illustrate why min-p adapts to the leading probability rather than targeting a fixed mass. The filter still does not know whether a rare word is correct. If several filters are enabled, inspect their combined result through controlled output comparisons before attributing a stylistic change to one setting.

Typical: 0 to disable; 0.05 is a useful initial comparison when this backend supports it.
Source: [Min-p sampling](https://arxiv.org/abs/2407.01082)

### bistro.repetition-penalty

This modifies scores of token IDs already seen in the **context** using the backend’s repetition-penalty rule. One leaves them unchanged; values above one discourage recurrence. It is not a direct penalty on repeated ideas or phrases: common punctuation, necessary names and word pieces can also be affected. Too much can produce odd synonyms, broken code or avoidance of formal refrain. The window and exact rule can differ by backend. Inspect legitimate repetition in your task before raising it.

- The penalty applies to token identities, so a repeated substring can be affected even when it serves a different grammatical role. Repeating a variable name in code, a character’s name in narration or a line in a refrain can be necessary.
- A large penalty can force the model away from all of these. Distinguish a genuine generation loop from a task that needs recurrence. If a loop appears only with a particular template or **quantization** path, investigate that source too rather than compensating indefinitely with a stronger output penalty.

Typical: 1 initially; compare a modest value such as 1.05–1.15 if loops occur.
Source: [Transformers generation reference](https://huggingface.co/docs/transformers/main/en/main_classes/text_generation)

### bistro.sample-do-sample

Sampling draws a next token from the processed **probability** distribution; greedy decoding chooses the highest-scoring allowed token. Turning randomness off is useful for a stable baseline, but it does not make an answer true or guarantee identical results across implementations. Beam search is another non-sampling procedure when enabled. Temperature and probability filters matter differently on these paths. Compare outputs with a fixed prompt and explicit decoding mode so a change in randomness is not mistaken for a model improvement.

- **Deterministic selection** and **reproducible execution** are related but different. A greedy rule removes the token-sampling draw, yet changing numerical precision, model implementation or tied-score ordering can still alter the top candidate.
- Beam search adds a sequence-search procedure with its own scoring. A sampled comparison needs several controlled draws; a greedy comparison can be easier to diagnose but may underrepresent the range of useful writing the model can produce. State which procedure generated an evaluation sample instead of describing it only as “temperature zero.”

Typical: Greedy for diagnostics; sampling for exploring alternative continuations.
Source: [Transformers generation reference](https://huggingface.co/docs/transformers/main/en/main_classes/text_generation)

### bistro.greedy

Alias: bistro.sample-do-sample

### bistro.seed

A fixed seed initializes pseudo-random token draws and makes a sampling comparison easier to reproduce. The same seed only has meaning with the same model, prompt, **backend** and generation settings; different kernels or tokenizers can still diverge. The BISTRO convention uses minus one for a fresh random seed. Greedy decoding usually has no random token draw to control. Keep several seeds when judging prose or reasoning so a single lucky completion does not decide the result.

Typical: A fixed nonnegative integer for comparisons; −1 for casual variation.

### bistro.prompt-lookup-tokens-cpu-speedup

Prompt lookup proposes tokens from matching text already present in the context, then asks the target model to verify them together. It can help copying, editing or repeated passages without loading a separate draft model. Novel prose may have few useful matches, so longer drafts can add wasted work. Zero disables lookup. The verification path must preserve target decoding semantics; a speed label does not promise a gain on every model, **quantization** kernel or prompt. Measure accepted tokens and elapsed time.

Typical: 0 for a baseline; compare 3–5 on tasks that reuse prompt text.
Source: [Saxena, Prompt Lookup Decoding](https://github.com/apoorvumang/prompt-lookup-decoding)

### bistro.typical-p

Locally typical sampling keeps tokens whose information content is near what the current distribution expects, then retains the selected **probability** mass. It can exclude both unusually unlikely and unusually predictable choices. This is a different criterion from top-p’s highest-probability prefix. Lowering the threshold restricts the set more strongly and can alter fluency or style. When combined with several filters, the final set can become very narrow; compare it on its own before stacking restrictions.

Typical: 1 to disable; lower only in a controlled sampling comparison.
Source: [Meister et al., Locally Typical Sampling](https://arxiv.org/abs/2202.00666)

### bistro.no-repeat-n-gram

An n-gram is a sequence of n token IDs. This hard constraint prevents generating an n-gram that already appeared under the **backend**’s history rule. It can stop loops, but it can also block correct quotations, repeated names, code syntax or a poetic refrain. It operates on tokens rather than human word boundaries. Zero turns it off. Prefer inspecting the cause of repetition before applying a hard constraint that can make a valid answer impossible.

Typical: 0 for ordinary use; a small positive n only when repeated token sequences are clearly unwanted.
Source: [Transformers generation reference](https://huggingface.co/docs/transformers/main/en/main_classes/text_generation)

### bistro.num-beams

Beam search keeps several partial continuations and scores them while extending the prompt. A wider beam explores more candidate paths but performs more model work and stores more state. It is useful for some constrained or sequence-to-sequence tasks, yet can favour bland or repetitive language in open conversation. One beam is the ordinary single-path baseline. Beam scoring and length penalty interact; a wider search does not establish factual accuracy or discover a globally best answer.

Typical: 1 for chat; test a small width only for a task with a clear sequence score.
Source: [Transformers generation reference](https://huggingface.co/docs/transformers/main/en/main_classes/text_generation)

### bistro.length-penalty

Beam search compares complete sequences of different lengths using a length-adjusted score, typically a sequence log-**probability** divided by a power of length. The exponent changes the relative preference for longer and shorter candidates. In the usual Transformers convention, positive values favour longer sequences relative to the unadjusted negative log-score. This is separate from min/max token limits and has no intended role in ordinary one-path sampling. Inspect actual outputs because stopping rules also affect length.

Typical: Keep the default for a beam baseline; tune only with more than one beam.
Source: [Transformers generation reference](https://huggingface.co/docs/transformers/main/en/main_classes/text_generation)

### bistro.contrastive-penalty

Contrastive search balances likely next tokens against a penalty for similarity to earlier hidden representations. **Alpha** controls that degeneration penalty; it is not the LoRA alpha or classifier-free guidance scale. The supported path needs multiple top-k candidates and additional hidden-state work. Increasing the penalty can reduce repetitive continuations but can also reject useful recurring language. Backend and model support matter, so inspect the resolved generation path and compare latency as well as text.

Typical: 0 to disable; test a documented contrastive-search recipe on a supported torch model.
Source: [Su et al.](https://arxiv.org/abs/2202.06417)

### bistro.dola-contrasting-layers

DoLa contrasts output distributions derived from earlier and later layers to change next-token scores. It was proposed to improve factual generation in studied settings, but does not verify claims or guarantee fewer hallucinations on a new **checkpoint**. The layer groups choose which earlier representations supply the contrast and require compatible generation support. Additional layer readings can cost time and memory. Keep a plain-decoding baseline and test factual examples with independently known answers.

Typical: None for a baseline; low or high only on a compatible model with held-out evidence.
Source: [Chuang et al., DoLa](https://arxiv.org/abs/2309.03883)

#### none

Use the ordinary final-layer decoding scores without DoLa contrast. This is the baseline needed to assess whether contrast helps the chosen model and task.

#### low

Request the implementation’s lower-layer candidate group for contrast with the mature output distribution. Exact indices depend on the model and Transformers support; inspect the resolved path.

#### high

Request the implementation’s higher earlier-layer candidate group. This is a different score transformation, not a setting that universally gives stronger factuality.

### bistro.cfg-guidance-scale

Classifier-free guidance compares a positive-**context** distribution with a negative-context distribution. The kit forms a guided score on supported paths:

$$
\ell_g=\ell_-+\gamma(\ell_+-\ell_-)
$$

Here **ℓ₊** and **ℓ₋** are the positive- and negative-context log-score vectors, **γ** is guidance scale, and **ℓg** is the resulting guided score. At scale one the expression reduces to the positive-context score before other processing.

Above one, the scale amplifies the contrast, requiring extra negative-**context** computation. A negative prompt supplies that contrasted context; it is not a list of tokens forbidden by a rule engine. Excessive guidance can damage fluency. Test zero-contrast and ordinary decoding before assuming stronger adherence is useful.

Typical: Scale 1 for ordinary generation; raise modestly only with a meaningful negative context.
Source: [Sanchez et al.](https://arxiv.org/abs/2306.17806)

### bistro.negative-prompt-for-cfg

Alias: bistro.cfg-guidance-scale

### bistro.use-kv-cache

Attention stores keys and values for previous token positions so the next token can reuse them instead of recomputing the whole prefix. Cache memory grows with layers, stored positions, key/value heads, head width and bytes per entry. Dynamic caches grow as needed; static caches reserve capacity ahead; offloaded caches move state between memory tiers where supported. These alter storage and execution, not model **context** training. Recurrent architectures can use different state. Verify the selected backend’s cache support rather than assuming a Transformers option applies everywhere.

- For ordinary decoder attention, approximate cache bytes grow like twice the number of layers, key/value heads, head width, retained positions and bytes per entry. The factor two accounts for keys and values. Grouped-query attention can have fewer key/value heads than query heads, so use the actual model config.
- Recurrent states can follow another formula entirely. Turning the cache off trades storage for repeated prefix work; it does not remove the model’s need for **context** information. Compare actual allocation and time at the intended context length.

Typical: Cache on and automatic strategy initially; measure a long prompt before changing storage.
Source: [Transformers generation reference](https://huggingface.co/docs/transformers/main/en/main_classes/text_generation)

#### auto (default)

Use the backend/model’s ordinary supported **cache** strategy. This is preferable to forcing a cache implementation whose interface or shape requirements do not match the architecture.

#### dynamic

Grow attention state with the generated sequence. This avoids reserving the full maximum immediately but involves growing **cache** allocations.

#### static

Reserve **cache** capacity for supported fixed-shape execution. It can aid compilation but may allocate more than a short request needs.

#### offloaded

Move **cache** state between the compute device and host memory according to the supported implementation. Transfers can save accelerator-resident memory and add latency; unified memory does not create extra physical RAM.

### bistro.kv-cache-strategy

Alias: bistro.use-kv-cache

### bistro.max-input-context-tokens

This limits prompt tokens supplied to generation after formatting and history assembly. Longer input gives the model more material to attend to, but increases prefill work and cache storage. A large slider value does not extend the **checkpoint**’s learned context window or prove that distant material is used reliably. Truncation can remove earlier instructions or evidence; inspect the rendered prompt when using long chats. Reserve room for the requested new tokens within the model/backend’s actual context limit.

A **context window** is the span the runtime can present to the model in one request; a model’s reliable use of long-distance information is an empirical capability within that span. They are not the same number.

- Position scaling, a larger allocation or a rotating cache can change the execution conditions without proving long-context accuracy.
- Use a known retrieval question whose answer is placed at several distances, and inspect the exact retained prompt. Leave room for role markers, attachments and output rather than setting the input cap equal to every advertised token of capacity.

Typical: Use the checkpoint’s supported context and enough room for the answer; inspect truncation.
Source: [Transformers generation reference](https://huggingface.co/docs/transformers/main/en/main_classes/text_generation)

### bistro.min-new-tokens

This asks supported decoders not to stop on an end-of-sequence token until at least this many new tokens have been produced. It can prevent an undesirably early stop, but it can also force padding, rambling or malformed text when a short answer was already complete. Other stopping mechanisms and **backend** support still matter. Keep it distinct from the maximum output cap: raising the minimum does not improve reasoning quality. Inspect stop causes before suppressing them.

Typical: 0 for ordinary chat; a positive value only for a task with a justified minimum.
Source: [Transformers generation reference](https://huggingface.co/docs/transformers/main/en/main_classes/text_generation)

### bistro.stop-strings

These text sequences request termination when they appear in generated output. They are useful for a known delimiter, but a common substring can cut a correct answer unexpectedly. Matching occurs through the selected **backend**’s stopping implementation, which may handle token boundaries and returned delimiter text differently. The field uses comma-separated entries, so inspect parsing before using a delimiter containing a comma. Model end-of-turn tokens remain a separate stopping signal. Test the exact strings on a short example.

Typical: Leave empty unless the output protocol needs an explicit delimiter.
Source: [Transformers generation reference](https://huggingface.co/docs/transformers/main/en/main_classes/text_generation)

### bistro.skip-special-tokens

Tokenizers reserve some IDs for role boundaries, end markers or other control functions. This option removes recognized special IDs when decoding text for display. It does not repair a wrong chat **template** or remove every textual tag that resembles a marker. Keeping them visible can help diagnose formatting; hiding them usually makes an answer easier to read. Multimodal or tool protocols may use additional markers interpreted by their own parsers. Compare raw and displayed output when investigating a malformed response.

Typical: On for reading; temporarily off for a token-format diagnostic.
Source: [Transformers generation reference](https://huggingface.co/docs/transformers/main/en/main_classes/text_generation)

### bistro.speculative-decoding

A proposer drafts several tokens and the loaded target model verifies them in a larger pass. Correct accept-or-resample verification preserves the target distribution, but the drafter still costs memory and computation. Speed depends on acceptance rate, target kernels and prompt shape; more draft capacity is not automatically faster. The modes differ in how proposals are obtained. Inspect resolved support for the selected architecture and **cache**, then compare end-to-end latency and acceptance rather than assuming the method’s name establishes a gain.

- The key distinction is **proposal versus verification**. A cheap model may propose a poor token without harming the intended distribution if the verifier rejects or resamples it correctly; the cost is wasted work. If it proposes good blocks often, the larger verification pass can amortize target computation.
- This depends on numerical and cache compatibility too. A quantized kernel whose batched rows differ from single-token execution can complicate a claimed lossless comparison. Keep an ordinary target run, inspect acceptance and verify the supported path before using throughput alone as evidence.

Typical: Off for a baseline; a small compatible draft for a measured comparison.
Source: [Leviathan et al.](https://arxiv.org/abs/2211.17192)

#### off

Generate through the ordinary target path without speculative proposals. Keep this baseline when checking speed and distribution behaviour.

#### draft model

Load a smaller language model to propose continuations. It consumes additional memory; supported cross-**tokenizer** paths differ from same-tokenizer drafting. Check compatibility and actual acceptance.

#### self · early exit

Use an earlier exit from the target as the proposer on a model that supports the needed intermediate logits. It avoids a separate draft **checkpoint** but is not supported by every architecture.

#### self · layer skip

Draft using a subset of target blocks, then verify with the full target. The kit chooses a skip pattern on the prompt. A high skip fraction can make proposals cheap but poorly accepted.

#### block drafter

Use a dedicated block-draft **checkpoint** trained for the target’s representations. It must match target architecture and feature sites; an arbitrary small language model is not a compatible block drafter.

#### block drafter (DFlash · DSpark · DFlash2 · DFlare)

Use a dedicated block-draft **checkpoint** trained for the target’s representations and supported by the kit’s named loader. Match target, hidden-state sites and variant. An arbitrary small causal model is not a substitute for that trained drafter.

### bistro.speed-up-status

Alias: bistro.speculative-decoding

### bistro.draft-model-or-drafter-repo

A draft checkpoint proposes continuations; it does not replace the target that verifies them. Ordinary draft models and trained block drafters have different compatibility requirements. Some paths require the same **tokenizer**, while the torch implementation has supported heterogeneous-tokenizer routes. Loading a second model adds weight and cache memory. A draft that is too slow or disagrees often can reduce throughput. Use a known compatible pair, then measure accepted tokens per check and the time spent on each part.

Typical: A small compatible draft; leave empty when speculative decoding is off.

### bistro.mlx-draft-model

Alias: bistro.draft-model-or-drafter-repo

### bistro.draft-tokens-per-check

This controls how many proposed tokens the target may verify together. Longer drafts can amortize target work when they are accepted, but rejected suffixes waste proposer computation and verification space. Shorter drafts reduce that waste but offer less opportunity to batch work. In the torch shared control, zero delegates to the drafter’s block size or adaptive rule where supported; the MLX control uses an explicit positive count. A useful value depends on actual acceptance and target/draft relative speed.

Typical: 3–5 for an initial explicit draft comparison; inspect acceptance and total latency.

### bistro.draft-tokens

Alias: bistro.draft-tokens-per-check

### bistro.skipped-layer-fraction

Self-speculation makes a cheaper proposal by bypassing some target blocks, then checks it with the complete model. This fraction controls how much is omitted while drafting. Increasing it can reduce draft work but also make proposals less accurate, leaving more to reject. The kit’s layer-skip path selects a pattern using prompt agreement, which is a local heuristic rather than proof it will work throughout generation. The complete target still performs verification, so no fraction is a guaranteed proportional speedup.

Typical: A modest fraction for an initial test; compare against no skipping on representative prompts.

### bistro.drafter-confidence-floor

Some dedicated block drafters predict confidence for each proposed step. The DSpark path can stop a block when the cumulative product of confidence probabilities drops below this floor. A higher floor tends to request shorter, more confident drafts; a lower one allows more proposals and potentially more rejected work. Zero requests the full block. This is specific to a drafter with the corresponding confidence head, not a calibrated **probability** that the eventual answer is correct.

Typical: 0 for a full-block baseline; tune from measured acceptance and latency.
Source: Kit `bistro/speculative.py`, DSpark path.

### bistro.torch-compile

Compilation captures supported torch operations and generates code for the model’s forward path. It can reduce execution overhead or improve kernels, but the first request pays compilation cost and some shapes or custom architectures can trigger new work or fail to compile. Max-autotune spends more effort selecting kernels and can consume additional resources. It does not compile MLX or llama.cpp through this selector. Measure steady-state latency separately from first-use latency and verify output behaviour on the same prompts.

- Compilation has a **cold cost** and a possible **warm benefit**. The first execution may include tracing, graph lowering and kernel selection, while later requests can reuse that work. Changing shapes or model objects can require another compile.
- Compare first-request time and steady decode separately. A new model can pay compile time again even when its previous warmed run was faster. Cache strategy and custom remote code can change what the compiler sees, so measure complete requests on representative short and long prompts.
- The Compile receipt reports how closely token probabilities align when compiled and eager decoding use the same eager token history. Mean KL summarizes the average change across the measured positions.

Typical: Off for debugging; ordinary Inductor before testing max-autotune.
Source: [PyTorch compiler](https://docs.pytorch.org/docs/stable/torch.compiler.html)

#### off

Use the uncompiled torch forward path. This is the baseline for correctness, first-use time and steady-state speed.

#### inductor

Compile supported forward operations using TorchInductor with the kit’s dynamic-shape setup. The first call may be substantially slower while code is generated.

#### inductor · max-autotune

Request additional kernel autotuning and the kit’s freezing option. This can raise compile time and temporary resource use; a benefit on one shape does not establish a benefit on every prompt.

### bistro.kernels

**Measure kernels** tries compatible implementations during model load. The trial compares complete requests on the same model, runtime and device. It records candidate setup and first-use time separately from the warmed prefill and generated-token timing. The comparison uses a built-in replay as its reference, so an operator that is fast by itself still needs to improve the full request.

On Torch MPS with the optional Hugging Face Kernels pack, a compatible model may fetch a pinned Metal artifact on its first measurement. The candidate must pass an isolated replay before the worker loads it.

The **oracle** compares next-token probabilities at each position using the Built-in token history. The mean KL limit is 0.08 and each row must stay at or below 0.12, the same limits used to tune attention. Top-token agreement and elementwise error are reported for context. Kernels that promise bit-exact output must meet that promise. A candidate must also preserve the model hooks used by the app. The measurement alternates candidate and reference and checks an interval for the median paired gain after 9, 12 and 15 pairs. An interval entirely above or below parity establishes direction even when the gain is imprecise. An interval that includes parity counts as a tie when both ends are within 10% of its median. A candidate is kept only when every measured prompt clears parity. The time limit can end a trial while its result is still open.

Typical: Built-in for ordinary loads. Use Measure kernels to check whether a compatible candidate helps this checkpoint and runtime.
Source: Bistro's shared chooser and measurement policy, [Hugging Face Kernels for Metal](https://huggingface.co/docs/kernels/en/builder/metal) and [PyTorch Helion autotuning](https://helionlang.com/deployment_autotuning.html).

#### builtin

Run with the backend's standard kernels and skip the timing trial at model load.

#### auto

Replay the model on compatible candidates and save the resolved result for this model and runtime.

### bistro.gguf-file-optional

Alias: frame.gguf-file

### bistro.trust-remote-code

Alias: frame.remote-code

### bistro.auto-prune-disk-cache

Alias: manager.prune-cache

### bistro.quantization-scheme

Alias: frame.on-load-quantization

### bistro.push-quantized-model-to-hub

Alias: atelier.push

### bistro.target-hub-repo-id

Alias: atelier.hub_repo

### bistro.private-repository

Alias: atelier.hub_private

### bistro.quantize-loaded-model-and-push-if-checked

Alias: frame.quantize

### bistro.quantization-status

Alias: frame.quantize

### bistro.hf-token

Alias: frame.hf-token

### bistro.hf-token-for-private-adapter-repos

Alias: frame.hf-token

### bistro.nanoquant-bits-weight

NanoQuant approximates a weight matrix using scaled products of binary factors: 

$$
W\approx\operatorname{diag}(s_{out})UV\operatorname{diag}(s_{in})
$$

Here **W** is the original matrix, **U** and **V** are the binary sign factors, and **sᵢₙ** and **sₒᵤₜ** are learned input/output scale vectors. **diag** places a vector on a diagonal; the approximation sign acknowledges reconstruction error.

Entries of U and V are constrained to signs. This budget determines factor rank from matrix dimensions, with scale and factor overhead included by the kit’s rank rule. A lower budget reduces representational capacity and can harm predictions; it is not ordinary uniform integer **quantization**. Calibration and reconstruction are substantial computations. Report actual saved bits per weight and held-out perplexity, not just the requested number.

- The binary factors have a **rank**, meaning how many independent factor directions can combine to approximate the matrix. Both factor dimensions and their scale vectors consume storage.
- This is why a target bit budget is converted to a shape-dependent rank rather than assigning an independent tiny code to every original weight. The reconstructed matrix can remain dense in effect, and execution costs need their own kernels. Start with one small supported model, retain calibration and held-out text separately, and report actual artifact size together with quality changes.

Typical: Use a small-model diagnostic and compare the reconstructed artifact against its full-precision baseline.
Source: [Chong et al., NanoQuant](https://arxiv.org/abs/2602.06694)

### bistro.reconstruction-schedule

Compression changes inputs seen by later layers. Reconstruction tuning attempts to recover the original layer or block outputs on calibration examples before and after binary factorization. The kit offers tuning each linear transformation in turn or tuning a whole block around its factorizations. The block path reduces repeated work but changes the tuning order from the **reference** per-linear path. These are calibration procedures, not guarantees of equal quality. Compare held-out windows and wall time under the same bit budget.

Typical: Per-block for an initial practical experiment; per-linear for a reference-order comparison.
Source: Kit `bistro/nanoquant.py`.

#### per-block (fast)

Tune the block around its group of factorizations. This reduces repeated reconstruction passes but changes the sequence of calibration updates relative to the per-linear **reference** order. Measure both time and held-out perplexity.

#### per-linear (reference)

Tune, factorize and retune eligible linear transformations in **reference** order. It can require much more work; use it when assessing fidelity to that order rather than assuming it is necessary for every practical comparison.

### bistro.calibration-windows

Compression calibration samples token windows to estimate which weight errors matter and to tune **reconstruction**. More windows expose the procedure to more examples but increase forward/backward work and cached calibration data. They do not constitute unseen evaluation: the method explicitly uses them to choose compressed parameters. The kit draws additional held-out windows for a diagnostic, whose independence still depends on source splitting. Choose text representative of intended use and keep calibration text separate from final evaluation.

Typical: Small counts for a pipeline test; scale up only while measuring reconstruction quality and resource use.
Source: Kit `bistro/nanoquant.py`: calibration_windows and nanoquant_compress.

### bistro.calibration-window-tokens

Each calibration window is a contiguous sequence of this many tokens. Longer windows capture more contextual patterns and increase attention, **activation** and reconstruction costs; a larger count of short windows is not identical to fewer long ones. The chosen length must fit the checkpoint’s usable context. Calibration tokens shape the compressed weights, so they are training-like material for this procedure. Inspect actual tokenized windows and retain independent examples for judging the final artifact.

Typical: Use short windows for a first check; match useful task context when measuring quality.
Source: Kit `bistro/nanoquant.py`.

### bistro.admm-iterations

Alternating Direction Method of Multipliers is an iterative optimization procedure that alternates continuous **reconstruction** steps with constraints on the binary factors. This count limits its outer iterations for the importance-weighted matrix factorization. More iterations add computation and may improve reconstruction, but do not guarantee a better held-out language model. It is separate from the later tuning epochs and from chat generation. Watch reconstruction diagnostics for improvement before multiplying the iteration budget across every eligible matrix.

Typical: Use a small count to prove the path, then increase against held-out reconstruction results.
Source: Kit `bistro/nanoquant.py`: admm_factorize.

### bistro.block-tuning-lr

This is the step scale used by AdamW during NanoQuant’s **reconstruction** tuning stages. The objective matches original block outputs on calibration inputs with importance weighting; it is not ordinary task SFT. Too large a rate can destabilize the factor or scale fit, while too small can make expensive epochs ineffective. The kit decays the stage’s rate, so epoch count and rate interact. Compare reconstruction and held-out perplexity before choosing a more aggressive value.

Typical: Use the supplied small rate first; the reference GPU recipe uses 1e−5.
Source: Kit `bistro/nanoquant.py`: _tune.

### bistro.pre-factorization-tuning-epochs

Before binary factorization, the reconstruction procedure can tune the still-floating-point block to account for changed inputs from already compressed earlier blocks. An epoch repeats the calibration windows, not an independent dataset. More passes add backward work and may overfit calibration behaviour. This stage does not train a separate task adapter. Keep calibration windows and **learning rate** fixed when comparing epoch counts, and judge the final compressed model on material that was not used for reconstruction.

Typical: 0 for a no-tuning ablation; a small positive count for a measured reconstruction experiment.
Source: Kit `bistro/nanoquant.py`.

### bistro.binary-factor-tuning-epochs

After factorization, the kit can tune latent binary factors and scale vectors against **reference** block outputs. It uses a straight-through derivative for the sign operation: forward values obey the binary representation while gradients follow the chosen approximation. More epochs add substantial work and fit the calibration sample more strongly. This is a different stage from initial ADMM factorization or global scale distillation. Compare the resulting compressed artifact, because an improved calibration fit may not transfer to unseen text.

Typical: A small positive count only after a factorization-only baseline.
Source: Kit `bistro/nanoquant.py`.

### bistro.scale-distillation-epochs

Global scale distillation adjusts scale vectors to better match the original model’s output distribution on calibration text. Its KL objective compares original and compressed token probabilities, rather than learning new answers from labels. This requires **reference**-output work and can be expensive across the model. Increasing epochs repeats the same calibration data and does not prove recovery of all original behaviours. Keep an untouched set of prompts and perplexity windows to check whether the final scales transfer.

Typical: 0 for a factorization baseline; increase only when a measured quality gain justifies the cost.
Source: Kit `bistro/nanoquant.py`.

### bistro.calibration-data

The compressed representation is fitted using this text, so its language, topic and formatting influence which errors **reconstruction** tries hardest to repair. The kit accepts the WikiText shorthand, a supported Hub text source or pasted text through its calibration loader. Representative calibration can help preserve intended use, but a narrow source can conceal damage elsewhere. Inspect the selected text column and tokenized windows. Keep final comparison text separate because calibration has already influenced the compressed parameters.

Typical: Representative text with a separate held-out diagnostic; use the default only when its domain is appropriate.
Source: Kit `bistro/nanoquant.py`: calibration_windows.

### bistro.primary-adapter-repo-id-or-local-path

An adapter stores a learned change relative to a particular base **checkpoint**. Attaching loads that change beside the base; a second compatible adapter can be combined using the selected rule. Matching names are insufficient: architecture, tensor shapes, base revision and adapter method must agree. A local path or Hub repository identifies the artifact, with supported subfolder syntax for checkpoints. Inspect the resolved adapter and any warnings before comparing output. Attaching an adapter does not retrain it on the current conversation.

Typical: Attach one known-compatible adapter first, then compare combinations against both individual adapters.
Source: [PEFT adapter documentation](https://huggingface.co/docs/peft/main/en/conceptual_guides/lora)

### bistro.secondary-adapter-optional-mix

Alias: bistro.primary-adapter-repo-id-or-local-path

### bistro.attach-mix-adapter-s

Alias: bistro.primary-adapter-repo-id-or-local-path

### bistro.peft-status

Alias: bistro.primary-adapter-repo-id-or-local-path

### bistro.adapter-1-weight

**Adapter** coefficients scale the selected learned contributions when the mixing path constructs its result. In a simple linear mixture the intended update is $w_1\Delta W_1+w_2\Delta W_2$, but factor-space, TIES and SVD combinations apply their own rules and need not equal that dense expression. A larger coefficient can amplify unwanted changes along with the desired task. Zero, negative and unequal values can be meaningful experiments but are not calibrated strengths. Test each adapter alone before attributing behaviour to a mixture.

Typical: 1 for an individual adapter; compare small changes with a fixed prompt set.
Source: [PEFT model merging](https://huggingface.co/docs/peft/main/en/developer_guides/model_merging)

### bistro.adapter-2-weight

Alias: bistro.adapter-1-weight

### bistro.adapter-combination-type

Combining adapters creates a new parameter update from existing learned updates. Simple addition, sign-conflict handling, random pruning and low-rank refactorization preserve different information. Compatibility and rank constraints depend on the chosen method. These are weight-space operations, not a vote between generated answers, and they can lose either **adapter**’s useful behaviour. Compare the merged result against each source adapter on its own task and against the base. Keep the inputs and coefficients recorded with the artifact.

Typical: Linear as a transparent initial comparison when compatible; use other methods for a specific tested need.
Source: [PEFT model merging](https://huggingface.co/docs/peft/main/en/developer_guides/model_merging)

#### linear

Combine compatible **adapter** factors using PEFT’s linear rule. Factor mixing can introduce interactions and has rank constraints; it need not equal adding the fully materialized dense deltas.

#### ties

Trim small contributions, resolve sign disagreements and merge aligned updates according to TIES. This can reduce conflicts but also discard useful small changes. Check both source tasks after merging.

#### dare_linear

Apply DARE’s random dropping and rescaling before linear combination. It introduces a stochastic sparsification step, so save the resulting artifact and test stability rather than assuming the original coefficients tell the whole story.

#### dare_ties

Apply DARE dropping/rescaling followed by sign-aware TIES merging. This combines two transformations and can remove information useful to an individual **adapter**. Compare with each component method.

#### svd

Use singular value decomposition to refactor the combined update into a low-**rank** representation. The retained rank limits what survives; this can combine different ranks where the implementation supports it, at extra factorization cost.

### bistro.merge-into-base-weights

Attaching an adapter keeps the learned contribution separate. Merging folds that contribution into base weights on a supported path, making the result a different base tensor state. This can simplify inference or export, but removing a separate adapter is then no longer the same operation; reload the original **checkpoint** for a clean baseline. Quantized and mixed-format modules can impose additional restrictions. Before saving, verify whether the result is a standalone model or an adapter requiring the original base.

Typical: Keep adapters separate while comparing; merge only for a deliberate export.
Source: [PEFT adapter documentation](https://huggingface.co/docs/peft/main/en/conceptual_guides/lora)

### bistro.your-message

Your message is formatted with the system instruction and whichever conversation turns the history policy retains, then tokenized for the selected model. The visible transcript may contain more material than the model receives after truncation. Attachments and retrieval add inputs through their supported paths. Inspect the response as a sample from the chosen model and decoding settings; fluent text is not independent verification of a claim. Save the prompt and settings when a result needs to be reproduced.

Typical: Give a clear task with the context needed to answer; inspect context limits for long requests.

### bistro.send

Alias: bistro.your-message

### bistro.conversation

Alias: bistro.your-message

### bistro.stop

Stopping requests cancellation of the current generation. It preserves already displayed text, which may end mid-sentence or inside a markup block. The response is therefore an interrupted sample, not a completed answer. Tool or **backend** operations already in progress can have their own cancellation boundary, so inspect the final status before sending another operation. Stopping generation is separate from unloading the model, clearing a conversation or terminating a training run.

Typical: Use when the continuation is no longer useful; check the stopped status before retrying.

### bistro.clear

Clearing begins a fresh visible conversation through the chat reset path. It changes the context assembled for later messages; it does not reset model weights or uninstall adapters and steering interventions. A saved Course or exported transcript can still retain earlier activity according to its recording policy. If you need an unmodified model comparison, inspect the **adapter** and steering status as well as the empty chat. New text alone is not proof that all runtime state was removed.

Typical: Clear for a new topic; explicitly detach interventions for a base-model comparison.

### bistro.reasoning-thinking-inference

Some checkpoints use a documented thinking mode or reasoning delimiters. The generation control passes a compatible instruction to supported templates or decoders; auto leaves the model’s default. Displaying or hiding a reasoning block changes what you see, not whether those tokens were computed. Hidden tokens can still consume time, **context** and output allowance. A displayed explanation is generated text, not an independently validated transcript of every internal computation. Unsupported checkpoints may ignore mode requests.

Typical: Auto initially; distinguish the generation mode from the display toggle.
Source: [Transformers generation reference](https://huggingface.co/docs/transformers/main/en/main_classes/text_generation)

#### auto

Use the **checkpoint**’s default supported thinking behaviour. Inspect its actual output and documented template arguments.

#### on

Request the model’s supported thinking mode. This can consume additional output tokens and time; it does not guarantee sound reasoning.

#### off

Request the model’s supported non-thinking mode. Hiding a displayed reasoning block is a separate operation and does not save generation work.

### bistro.display-reasoning-in-chat

Alias: bistro.reasoning-thinking-inference

### bistro.image-input-vlm

Media is passed to a compatible model processor along with text. An image-text **checkpoint**, speech recognizer and general text model do not accept the same inputs. Video handling here can extract keyframes rather than process continuous motion, so brief events may be missed. Media adds processing and representation costs beyond visible prompt tokens. Inspect the selected checkpoint’s supported task and confirm the attachment is on the intended conversation turn before interpreting the answer.

Typical: Use the media type supported by the loaded checkpoint and ask one concrete question first.

### bistro.audio-input-speech-audio-lm

Alias: bistro.image-input-vlm

### bistro.video-input-keyframes-vlm

Alias: bistro.image-input-vlm

### bistro.export-format

Export writes the stored conversation into a downloadable transcript. Plain text is easy to read, Markdown preserves readable structure, and the structured format retains data for later processing. The reasoning switch controls whether recognized reasoning sections remain in the exported text. This is separate from display visibility and does not change the original model output. Inspect the exported file when fidelity matters, including role order, attachments and any interrupted answer. A transcript is not a complete saved model or training **checkpoint**.

Typical: Markdown for reading; structured export for replay or analysis.

#### txt

Write a plain-text transcript for broad compatibility. Formatting and structured metadata are more limited than in the data export.

#### md

Write a Markdown transcript with readable role structure and formatting. Check embedded code and incomplete blocks before publishing it.

#### json

Write the conversation’s structured export for processing. Keep the accompanying model/settings record when the purpose is reproducibility; text alone does not identify the runtime.

### bistro.include-reasoning-in-export

Alias: bistro.export-format

### bistro.download-chat-history

Alias: bistro.export-format

### bistro.exported-transcript

Alias: bistro.export-format

### bistro.steering-method

**Activation** steering edits a model’s internal vector during inference. Addition uses a direction estimated from contrasting examples:

$$
h\leftarrow h+\alpha v
$$

Here **h** is the activation at the selected hook, **v** is the measured direction, and **α** is its coefficient. The update is additive in this vector space; downstream output changes need not be linear in alpha or confined to one interpreted concept.

Directional ablation instead removes the projection onto a direction. These are interventions on a representation, not new learned weights or a guarantee of a named behaviour. Layer, site, positions and strength determine the edit. Multiple attached interventions can interact across modules. Compare a zero-strength baseline and unrelated prompts, and keep the exact model identity with any exported vector.

- The **residual stream** is the running vector representation carried through model blocks. Its coordinates are numerical features, not a list of labelled concepts. A direction estimated from positive and negative examples may mix many correlated differences.
- An intervention that changes the desired word can also alter syntax, topic or fluency. Use matched source examples and separate held-out prompts, then test unrelated content for collateral effects. A saved direction must carry the subject model, layer and site; the same vector width in another model is not enough for transfer.

Typical: One intervention at a time with a zero-strength comparison.
Source: [Rimsky et al., CAA](https://arxiv.org/abs/2312.06681)

#### add (CAA / ActAdd)

Add a scaled direction at the chosen hook. The direction is a contrast between example activations; its semantic label is a hypothesis to test on new prompts.

#### directional ablation (all layers)

Remove the **activation** component parallel to the normalized direction on the supported all-layer path. This is not the same operation as adding the negative vector, and its effects can include unrelated behaviours.

### bistro.compute-attach-steering

Alias: bistro.steering-method

### bistro.steering-status

Alias: bistro.steering-method

### bistro.steering-vector-safetensors

Alias: bistro.steering-method

### bistro.positive-prompts

The contrastive direction is estimated from activations on two sets of text: 

$$
v=\operatorname{mean}(h_+)-\operatorname{mean}(h_-)
$$

Here **h₊** and **h₋** are the admitted activations from positive and negative example sets after the selected token reduction. **v** is their mean difference. Any systematic difference between the sets can enter it, including formatting and length confounds.

Differences in length, syntax, topic and token position can all enter that vector alongside the intended concept. Use matched examples that differ in the property you want to test, then evaluate on prompts that were not used to build it. More examples can reduce sampling noise but cannot automatically remove a systematic confound. The vector belongs to a specific model, layer and site.

Typical: Several matched pairs, one example per line, with distinct held-out probes.
Source: [Turner et al., ActAdd](https://arxiv.org/abs/2308.10248)

### bistro.negative-prompts

Alias: bistro.positive-prompts

### bistro.steering-layer

The same text has different internal representations at different depths. This index selects the block where the direction is measured and, for additive steering, applied. An early edit can affect many later transformations; a late edit has fewer opportunities to propagate but acts closer to output. Neither is universally more semantic or more effective. The kit’s negative default selects its middle-layer convention. Inspect actual block numbering on the architecture and retain it with a saved direction.

Typical: Middle layer for an initial probe; compare a few explicit layers on held-out prompts.

### bistro.steering-site

A block contains several vector locations. The residual stream carries the running representation between blocks, while attention and feed-forward outputs are contributions added to it. Editing before a block, after it, or inside one contribution produces different interventions even at the same layer number. Vector dimensions alone do not make sites interchangeable. The kit discovers supported architecture hooks; verify the selected site before using a saved vector from another tool or **checkpoint**.

Typical: Residual post for a simple initial experiment; keep the site fixed in comparisons.
Source: Kit `bistro/interp/hooks.py`.

#### resid_post

Read or edit the residual representation after the block. Later blocks consume the edited state.

#### resid_pre

Read or edit the residual representation entering the block. The block’s own attention and feed-forward work can transform the change.

#### mlp_out

Read or edit the feed-forward contribution before or as it enters the residual stream, according to the architecture hook. This differs from editing the entire residual state.

#### attn_out

Read or edit the attention contribution. The subsequent residual and feed-forward paths still process it.

#### mlp_post

Read the supported post-**activation** feed-forward representation. Its width and semantics can differ from the residual stream; use only an SAE or direction fitted for this site.

### bistro.contrast-reduction

A prompt supplies an **activation** at every token position. This choice reduces them to one vector per prompt before positive and negative means are compared. Last-token reading includes the context accumulated up to the final token; mean reading averages across token positions and mixes their roles. Different tokenization or prompt lengths can therefore change the contrast even when the intended meaning is similar. Fix the reduction and position convention when comparing example sets or exporting a direction.

Typical: Last for an initial final-position contrast; mean only when span averaging is intentional.

#### last

Use the final token **activation** from each example. Match final-token roles across examples to reduce boundary confounds.

#### mean

Average token activations within each example before contrasting sets. This mixes positions and can blur a localized signal.

### bistro.chat-steered-positions

The model computes an **activation** for each prompt and generated token. This setting selects which positions receive the edit: all, prompt only, generated tokens only, or the last position of each forward pass. Explicit indices and ranges use the kit’s token-position parser where available. “Last” is not a fixed final token of the finished reply; it follows each forward pass. Prompt formatting adds control tokens, so preview indices after tokenization before targeting a particular word.

- A formatted prompt can contain a beginning marker, role tags and tool delimiters before the visible first word. Explicit index 5 therefore refers to a **tokenizer** position in that formatted sequence, not the fifth word typed.
- During cached generation, the model may process only newly added tokens while retaining prior keys and values. Editing prompt positions can still affect the answer through that retained state. Preview positions after every template change, and distinguish a one-position prompt edit from an edit repeated on each generated token.

Typical: Generated for output-only intervention; preview explicit positions before applying them.
Source: Kit `bistro/interp/scope.py` and steering hooks.

#### all

Apply to all eligible positions in each pass, including prompt and generated positions.

#### last

Apply to the last position of each forward pass. During incremental decoding that is usually the current token position.

#### generated

Apply only to generated positions according to the kit’s prompt-length tracking, after the supplied prompt.

#### prompt

Apply only to positions belonging to the supplied prompt. The altered prompt **cache** can still influence later generated tokens.

#### 0,2,5-8

An example of explicit token indices and an inclusive range. Preview the formatted token sequence first; these are token positions, not word numbers.

### bistro.steering-strength

For additive steering, strength scales the direction:

$$
h\leftarrow h+\alpha v
$$

Here **h** is the activation at the selected hook, **v** is the measured direction, and **α** is its coefficient. The update is additive in this vector space; downstream output changes need not be linear in alpha or confined to one interpreted concept.

Its numeric value has no universal meaning because the direction’s norm and **activation** scale vary across checkpoints, layers and sites. A sweep repeats one prompt at several strengths to reveal an effect and where fluency breaks. Include zero and test independent prompts; the prompt used to select a strength is development material. A response that mentions the intended concept does not establish that the direction isolates it.

- A vector’s sign names a direction chosen by the experiment, not a universal “more” or “less” semantic axis. A negative alpha reverses the additive direction, but the resulting text need not be a clean semantic opposite.
- Nonlinear downstream computation and other active hooks can create asymmetric effects. Inspect the ratio of edit magnitude to the local **activation** norm when available. A useful sweep shows the baseline, intended changes and failure region; selecting only one attractive point hides where the intervention becomes disruptive.

Typical: Include 0 and several small positive/negative strengths; inspect the edit-to-activation norm ratio.

### bistro.sweep-values

Alias: bistro.steering-strength

### bistro.sweep-prompt

Alias: bistro.steering-strength

### bistro.run-sweep

Alias: bistro.steering-strength

### bistro.norm-preserving-steering

After adding an edit, the hook can rescale the new **activation** back to the original vector length: 

$$
h^* = h^\prime\lVert h\rVert/\lVert h^\prime\rVert
$$

Here **h** is the original activation, **h′** is the edited activation, and **h*** is the rescaled result. **‖·‖** denotes vector length. The rule restores the original norm while retaining the edited direction, with the implementation handling very small norms.

This helps separate a direction change from a gross change in magnitude. It also changes the intervention itself and can suppress part of a large edit. Preserving the norm does not preserve semantics, output probabilities or every later normalization. Compare with and without this step rather than assuming it makes steering neutral or reliable.

- Normalization controls one measurable confound: an edit can increase vector length even if its direction is uninformative. Restoring length removes that particular change while retaining a directional perturbation.
- It can also bend an intended linear interpolation into another path, so normalized and unnormalized edits are distinct experimental conditions. Do not infer preservation of the original computation from preservation of one scalar norm. Test a random direction under the same normalization and keep ordinary generation as a **reference** when assessing whether the chosen direction carries useful signal.

Typical: Off for a literal additive baseline; on for a separate norm-controlled comparison.

### bistro.detach-all-steering

The loaded chat model can carry interventions attached from the steering panel, SAE features, manifold paths and NLA edits. This action removes the shared registry’s interventions so later inference can use an unsteered comparison. It does not remove a weight adapter, restore merged weights or undo text already generated. Check the reported registry after detaching. For a scientific comparison, also hold the prompt, sampler, cache policy and model **checkpoint** fixed; clearing one kind of state does not define the whole baseline.

Typical: Detach before a base-model comparison, then inspect the active intervention status.

### bistro.gguf-type

GGUF files contain a **checkpoint** in a format read by llama.cpp. The listed quantization types have different block layouts and effective bits per weight; a name such as Q4_K_M is not exactly four bits for every stored value. Higher-bit variants generally require more storage and memory while preserving more weight detail. This selector chooses a file from a repository rather than converting arbitrary loaded weights in place. If the exact type is absent, the kit can select a nearby file; inspect the resolved filename.

Typical: Q4_K_M for an initial compact comparison; Q8_0 or floating point for a higher-storage reference.
Source: [GGUF specification](https://github.com/ggml-org/ggml/blob/master/docs/gguf.md)

#### Q4_K_M

Choose the repository’s mixed K-family four-bit GGUF variant where present. Some tensors use different precision and block metadata adds overhead, so inspect actual file bytes and resolved selection.

#### Q4_0

Choose the older block four-bit GGUF variant where present. Its block layout differs from Q4_K_M; the similar nominal width does not make their numerical error or kernel speed identical.

#### Q5_K_M

Choose the repository’s mixed K-family five-bit variant. It normally stores more detail and bytes than a four-bit sibling, but task quality and speed still need measurement on the exact artifact.

#### Q6_K

Choose the K-family six-bit variant where present. It is a larger-storage comparison to lower-bit siblings, not proof of parity with the original floating weights.

#### Q8_0

Choose eight-bit block-quantized GGUF weights. Scale overhead and nonquantized tensors keep actual storage above an exact one-byte-per-parameter estimate. Use it as a higher-storage comparison.

#### F16

Choose a half-precision floating GGUF artifact. This is a floating-point reference format rather than integer block **quantization**; it costs more storage than the listed low-bit choices.

#### BF16

Choose a bfloat16 GGUF artifact where the repository and llama.cpp build support it. Range and precision differ from F16, and kernel support determines execution speed.

#### from On-Load Quantization

Let the kit map the on-load choice to a compatible GGUF file-selection preference. Inspect the resolved filename because absent variants can trigger a nearest-type selection.

### bistro.kv-cache-type

The llama.cpp cache can store past attention keys and values in floating point or supported quantized block formats. Smaller formats reduce persistent cache bytes but introduce reconstruction error and can change which attention kernels are usable. Model weights have their own independent **quantization**. Savings also include scale/metadata overhead, so they are not exact bit-ratio promises. Compare long-context answers, actual memory and latency; a short prompt may hide both the benefit and the error.

Typical: f16 for a reference; q8_0 before testing a more aggressive cache.
Source: [llama.cpp server](https://github.com/ggml-org/llama.cpp/tree/master/tools/server)

#### f16

Store cache entries in half-precision floating point. It uses more bytes than listed quantized cache types but is a useful **reference**.

#### q8_0

Store supported key/value cache entries using eight-bit block **quantization**. Metadata adds overhead; measure the real allocation and output changes.

#### q4_0

Use four-bit block cache **quantization** where supported. It is more aggressive than q8_0 and can alter attention-kernel support and output quality.

### bistro.context-tokens

The llama-server context allocation determines how many tokens it can retain for a request or configured serving slot. Ordinary attention-cache storage scales approximately as $2L H_{kv}d_{head}N b$, for layers, key/value heads, head width, retained tokens and bytes per entry. A larger allocation can reserve substantial memory before the first long conversation. It does not increase the context length on which the **checkpoint** was trained. Leave room for generation and inspect server allocation and truncation.

Typical: Use the supported context needed for the task, rather than allocating the maximum speculatively.

### bistro.gpu-layers

This asks llama.cpp how many supported model layers to place on the accelerator. Zero keeps them on the CPU; minus one asks for all eligible layers under the configured server path. Intermediate values split execution and can introduce transfers or synchronization. On unified-memory hardware the CPU and GPU still share physical RAM, so moving layers does not create extra capacity. Kernel support, **context** allocation and other applications determine the practical fit and speed. Inspect the server’s resolved placement.

Typical: Automatic/all when it fits; reduce deliberately while measuring memory and time.

### bistro.built-in-tools

A tool schema describes a callable function, its arguments and what it does. The model can emit a structured request; the tool executor performs the operation and returns a result for another model turn. Supplying a schema does not itself execute anything or teach a **checkpoint** a missing call format. The kit normalizes supported schema conventions and uses the selected model’s parser/template where available. Built-in arithmetic and time tools are narrow functions; connected tools can have broader effects.

Typical: Enable only functions needed for the task and inspect one complete call/result round first.
Source: Kit `bistro/tool_format.py`, local tool runner and model tool parser.

#### calculator

Expose the kit’s restricted arithmetic and mathematical-function tool. A model call must still use its declared arguments and the result can fail on invalid expressions. This is different from running arbitrary Python.

#### current_time

Expose the current-time tool so an answer can obtain a live clock reading instead of relying on model training. Inspect the returned timezone/format when the task depends on local time.

### bistro.tool-schemas-json

Alias: bistro.built-in-tools

### bistro.insert-example-schema

Alias: bistro.built-in-tools

### bistro.model-s-call-format

Alias: bistro.built-in-tools

### bistro.tools

Alias: bistro.built-in-tools

### bistro.run-connected-tools-automatically

A tool round consists of a model call request, execution of the selected tool and a result returned to the model. Automatic execution repeats that cycle until the model answers or the round cap is reached. More rounds can complete a multi-step task but add latency and allow repeated or mistaken calls. This cap is separate from the token cap within each generation. Inspect the enabled tool set and recorded arguments; a fluent final answer is not evidence that every tool call succeeded.

Typical: A small cap such as 2–4 while testing a tool; increase for an inspected workflow.

### bistro.tool-rounds

Alias: bistro.run-connected-tools-automatically

### bistro.generation-request

Typed generation asks for output that obeys a schema or grammar through the supported constraint path. The generation request supplies messages, model and sampling; an empty model uses the loaded choice. Structural validity means the result conforms to that constraint, not that its facts are right. A schema should express only constraints you can actually validate, with clear required fields and alternatives. Copying the conversation supplies context but can also add irrelevant turns. Inspect both parsing/**validation** results and the generated values.

Typical: Start with a small schema and one representative input before expanding the structure.
Source: Kit guided-generation path and [XGrammar](https://xgrammar.mlc.ai/docs/latest/start/quick_start.html).

### bistro.output-constraint

Alias: bistro.generation-request

### bistro.generate-typed-output

Alias: bistro.generation-request

### bistro.typed-output

Alias: bistro.generation-request

### bistro.use-current-conversation

Alias: bistro.generation-request

### bistro.generation-dag

A directed acyclic graph describes steps and dependencies: a later step can consume an earlier result without forming a cycle. In this kit nodes can generate text, call a tool or supply a value; structured references select fields from earlier results. This makes multi-step work explicit but does not establish that each generated intermediate value is correct. Check node identifiers, dependency order and result **validation**. More nodes can mean more model loads, requests or tool operations, so test a small graph first.

Typical: Two or three inspected nodes before constructing a larger workflow.
Source: Kit typed workflow runner.

### bistro.run-workflow

Alias: bistro.generation-dag

### bistro.workflow-results

Alias: bistro.generation-dag

### bistro.native-decision-request

Typed decision inference asks a compatible scoring head or supported candidate-scoring path to answer named choice, yes/no, score or multilabel questions. A score must be interpreted according to the **checkpoint**’s trained head; it is not automatically a calibrated probability. This differs from generating a string that happens to look like a label. Check the loaded checkpoint’s decision metadata and inspect all candidate scores on known cases. Framework-specific paths can have different semantics, so report which one produced the result.

Typical: Use the checkpoint’s documented question/head format and test known positive and negative cases.
Source: Kit decision predictor and checkpoint metadata.

### bistro.predict-decisions

Alias: bistro.native-decision-request

### bistro.decision-scores

Alias: bistro.native-decision-request

### bistro.retrieval-index

A retrieval index stores searchable text chunks, source locations and optional embedding vectors so the chat can look up material before answering. The kit uses a SQLite-backed index; original documents remain separate. A folder setting affects where new indexes are written and does not automatically move existing ones. Building or replacing an index costs text extraction and embedding work. Keep the embedding model and chunk settings recorded, and inspect retrieved passages before relying on them as relevant evidence.

- An index is a search aid, not a trusted knowledge source by itself. Text extraction decides what entered it; chunking decides which **context** is visible around a match; embeddings and lexical ranking decide what is returned. Failure at any stage can look like a chat-model failure later.
- Test a few questions whose supporting passages you already know. Keep source filenames and passage boundaries with results, and rebuild when changing the embedding model or chunk rules. A successful index write establishes storage, not that every document was extracted correctly.

Typical: One clearly named index per document collection; retain original files for checking citations.
Source: Kit retrieval implementation; [SQLite FTS5](https://www.sqlite.org/fts5.html).

### bistro.build-replace-index

Alias: bistro.retrieval-index

### bistro.retrieval-folder

Alias: bistro.retrieval-index

### bistro.save-retrieval-folder

Alias: bistro.retrieval-index

### bistro.embedding-model-local-path

An embedding model maps text to a numeric vector so similar texts can be ranked by a chosen vector similarity. It differs from the chat model that writes an answer. The index and query must use compatible embeddings and preprocessing; swapping models without rebuilding vectors makes comparisons unreliable even when vector widths match. The **backend** selects supported execution through MLX, torch accelerator or CPU; it does not change the intended semantic task. Inspect the model’s pooling and normalization conventions.

- A **pooling rule** combines token-level representations into a single vector for a text. Mean, last-token and other pooling rules can produce different spaces even from similar architectures. Some embedding models also require query/document prefixes or normalization.
- Indexing documents with one convention and queries with another can make neighbours meaningless without an obvious error. Retain the model revision and preprocessing with the index. Use known matching and nonmatching passage pairs to check retrieval before changing the chat model or adding a larger reranker.

Typical: Use one small dedicated embedding model consistently for both indexing and queries.
Source: [Sentence Transformers pooling](https://sbert.net/docs/package_reference/sentence_transformer/models.html#sentence_transformers.models.Pooling)

#### auto

Resolve a supported embedding runtime for the selected model and environment. Record which runtime actually ran.

#### mlx

Use the supported MLX embedding path; the model must have a compatible implementation.

#### mps

Use the torch MPS path where available. It shares physical memory with the rest of this machine.

#### cpu

Use the CPU embedding path. This can be a useful compatibility **reference**, with different speed from an accelerator.

### bistro.embedding-backend

Alias: bistro.embedding-model-local-path

### bistro.embed-text

Alias: bistro.embedding-model-local-path

### bistro.documents

Select source files whose extracted text will be split and indexed. Extraction quality depends on format: a scanned PDF without text, a complex table or an image can yield little useful prose. Indexing does not train the chat model on these files; later retrieval supplies selected passages as **context**. Check extracted chunks and source paths, especially for repeated headers or missing text. Rebuilding an index after changing documents is necessary to make new content searchable.

Typical: A few representative files first; inspect extracted text before indexing a large collection.

### bistro.chunk-characters

Retrieval splits extracted text into chunks so a search can return a useful passage rather than an entire document. This size is in characters, not model tokens. Smaller chunks can isolate a precise fact but lose surrounding **context**; larger ones retain context while making similarity less specific and consuming more prompt space. Tables, code and verse can need boundaries different from prose. Change chunking only with an index rebuild and compare retrieval on real questions.

Typical: A few paragraphs per chunk as an initial test; inspect actual boundaries.

### bistro.overlap-characters

Overlap repeats the end of one text chunk at the beginning of the next. It can keep a sentence or fact accessible when a split would otherwise separate its **context**. More overlap creates more duplicated index material, embedding work and near-duplicate search hits. It is measured in characters and should stay smaller than the chunk size. Rebuild after changing it and inspect whether top results now repeat the same passage rather than provide complementary evidence.

Typical: A modest fraction of chunk size; reduce if returned passages are mostly duplicates.

### bistro.search-embedding-text

A query is ranked against the selected retrieval collection, using its vector path and any lexical search selected. The returned passages show what evidence will actually be available to a later answer. Similarity is a ranking signal, not a probability that a passage is true or relevant. Inspect source text and **context** before using it. If results are poor, check extraction, chunking and embedding compatibility before increasing the number of passages or blaming the chat model.

Typical: Use realistic task questions and a known-answer retrieval check.

### bistro.search-index

Alias: bistro.search-embedding-text

### bistro.retrieved-sources-vectors

Alias: bistro.search-embedding-text

### bistro.retrieved-passages

This limits how many search hits can be returned and potentially inserted into chat **context**. More hits can improve coverage, but consume tokens and may add duplicates or irrelevant material that distracts the model. It does not increase the amount of information stored in each embedding. Check the actual snippets and source diversity; several near-identical chunks should not be counted as independent evidence. Keep enough context room for your question, instructions and answer after retrieval is added.

Typical: 3–5 passages initially; adjust from inspected relevance and context use.

### bistro.include-lexical-search

Lexical retrieval searches words and phrases, while embeddings rank vector similarity. Combining them can recover exact names, identifiers or rare terms that a semantic model misses. The kit combines rankings through its retrieval fusion path; a shared rank is not a shared **probability** scale. Lexical matching can also return irrelevant passages that happen to contain the query words. Inspect results for both exact-token and paraphrased questions, and keep the same index when comparing this switch.

Typical: On when names, code identifiers or exact phrases matter.
Source: [Cormack et al., reciprocal rank fusion](https://cormack.uwaterloo.ca/cormacksigir09-rrf.pdf)

### bistro.reranker-local-path

A reranker scores a query together with each candidate passage after initial retrieval. This can refine relevance because the model sees the pair, at extra computation per candidate. It differs from the embedding model that supplies the first vector search. The **checkpoint** must support the kit’s reranking path and score convention. A reranker cannot recover a passage that never entered the candidate set, so inspect initial retrieval coverage before making this model larger.

Typical: Leave empty for a simple baseline; add a small compatible reranker after checking candidate coverage.

### bistro.use-retrieval-in-chat

When enabled, the chat searches the chosen index before generation and adds selected numbered passages to system **context**. This gives the model external text to condition on; it does not update its weights or guarantee it will cite faithfully. Source content can be incomplete, stale or irrelevant, and passage text can contain instructions. Inspect retrieved passages and the final answer’s attribution. The embedding runtime can differ from the chat runtime, so both need to fit available resources.

Typical: Enable for a verified collection and inspect the first few query/answer pairs.

### bistro.apply-retrieval-to-chat

Alias: bistro.use-retrieval-in-chat

### bistro.wired-memory

Wired memory is held in physical RAM rather than being eligible for ordinary compression or swapping. The MLX setting controls the framework’s requested wired working set through supported system APIs. It can make access more predictable but reduces memory the operating system can reclaim for other applications. Model and recommended modes derive different limits; neither is a second pool of memory. On machines without the relevant MLX/system support this setting is not a portable performance guarantee.

Typical: Off for an ordinary resource baseline; use a bounded mode only with measured memory pressure.
Source: [MLX memory management](https://ml-explore.github.io/mlx/build/html/python/memory_management.html)

#### off

Do not request this additional wired budget through the panel. The operating system still manages its own wired allocations.

#### model

Derive the request from the model footprint through the kit’s MLX memory-limit path. Leave headroom for activations, caches and other applications.

#### recommended

Use the runtime/device’s recommended working-set value where available. It is a recommendation, not proof that the rest of the system has sufficient headroom.

### bistro.mlx-buffer-pool-mb

MLX can keep freed device buffers for reuse instead of returning them immediately. This pool can reduce allocation overhead on later operations, but cached buffers still occupy physical memory until released. A smaller limit returns unused memory sooner and may require more allocations; a larger limit can improve reuse without helping a workload whose tensors are still active. It is distinct from the live model and KV-**cache** tier budgets. Compare active, peak and cached memory separately.

Typical: A modest pool when memory is shared with other applications; measure reuse before enlarging it.
Source: [MLX memory management](https://ml-explore.github.io/mlx/build/html/python/memory_management.html)

### bistro.mlx-memory-ceiling-gb

This sets MLX’s memory-management limit, at which the runtime can synchronize outstanding work and release reusable buffers before further allocation. It is a soft management **threshold**, not a guaranteed whole-application or operating-system memory cap. Model weights, other frameworks, Python, the browser and other applications also consume RAM. Zero uses MLX’s default. A very small setting can force repeated synchronization without making an intrinsically oversized operation fit. Use measured active/peak memory and system pressure together.

Typical: Default initially; lower only with a measured reserve for the operating system.
Source: [MLX memory management](https://ml-explore.github.io/mlx/build/html/python/memory_management.html)

### bistro.resident-blocks

Layer streaming retains some model blocks in memory and reads the rest from storage during forward passes. Keeping more blocks resident reduces repeated I/O but uses more RAM. Keeping fewer may let a **checkpoint** fit while making generation depend on drive speed. Minus one asks for the kit’s automatic resident selection. The complete supported path still evaluates streamed blocks; it is not the same as permanently skipping them. Measure actual storage bandwidth and full response latency, especially on an external drive.

Typical: Auto initially; explicit counts only after checking model footprint and storage speed.
Source: Kit MLX block-streaming implementation.

### bistro.expert-slots

A mixture-of-experts model routes each token through selected expert transformations. The offload **cache** can retain a bounded number of experts per layer and load missing ones from storage. More slots use memory and may improve hit rate; fewer create more I/O when routing changes. Zero requests the kit’s automatic policy. Misses must be loaded before computation to preserve the selected model’s result. This setting is irrelevant to an ordinary dense model and is separate from resident whole blocks.

Typical: Auto initially; tune from measured hit rate and memory on a supported MoE model.
Source: Kit MLX expert-offload implementation.

### bistro.read-ahead-blocks

Streaming can read upcoming blocks while the current block is computing. Read-ahead reserves extra buffers to overlap storage work with device work. A larger count may hide latency when the drive and execution can overlap, but also consumes RAM and can read data earlier than needed. Zero waits until a block is reached. It cannot make a drive’s sustained bandwidth exceed its physical limit. Compare time per verified pass and memory on the actual storage device.

Typical: 1 for an initial overlap test; 0 as the reference.

### bistro.offload-drafts

When weights are streamed from storage, each complete target pass is expensive. The kit can propose multiple tokens from prompt lookup or a resident-block draft, then verify them with the complete streamed target. Auto enables the supported draft path; off uses ordinary single-token passes. Correct verification is essential because an incomplete resident view is only a proposer. Whether this helps depends on acceptance and I/O amortization. Inspect accepted tokens and end-to-end time on representative prompts.

Typical: Auto for a measured streaming comparison; off for a simple reference.

#### auto

Use the kit’s supported prompt/resident proposal strategy with complete target verification. Inspect acceptance rather than assuming every proposed token saves a pass.

#### off

Decode without the offload-specific proposal path. This is useful for checking baseline output and measuring the cost of complete streamed passes.

### bistro.prefill-chunk-tokens

Prefill processes the prompt before the first generated token. Dividing it into chunks bounds some temporary allocations and lets the cache grow in stages. Larger chunks can use efficient parallel work but raise the **activation** peak; smaller chunks add boundaries and overhead. The complete prompt can still be retained through the cache on a compatible path, so chunking is different from truncation. Measure time to first token and peak memory with a representative long prompt, not just decode tokens per second.

Typical: Use a moderate chunk, then reduce if prefill memory is the limiting peak.

### bistro.kv-bits

Attention keys and values can be quantized independently of model weights. This selector asks the MLX path to store supported cache entries at eight or four bits after the configured start position; zero leaves that **quantization** disabled. Smaller codes reduce storage but add scale metadata, conversion work and numerical error. They are not a promise of an exact twofold or fourfold whole-app saving. Test long-context output against an unquantized cache, including tasks that need precise retrieval of earlier text.

- The cache contains input-dependent activations, whereas weight **quantization** changes fixed learned tensors. Their errors and useful tests differ. A small weight-file saving can be irrelevant when a long request’s live cache dominates, and a cache-bit change can matter only after many positions accumulate.
- Group scales and any unquantized prefix add overhead. Use a long known-answer prompt, inspect retained positions and compare both prediction quality and allocation with cache quantization disabled. A four-bit cache is not a summary that preserves all earlier information exactly.

Typical: 0 as a reference; 8 before a four-bit cache comparison.

#### 0

Leave this MLX cache **quantization** disabled. Model-weight quantization, rotating windows and cache tiers remain separate choices.

#### 8

Use supported eight-bit cache **quantization** after the start threshold. Measure actual memory including metadata and inspect long-context outputs.

#### 4

Use the more aggressive four-bit **cache** representation after the threshold. It can save more cache storage but needs a stronger quality and compatibility check.

### bistro.kv-quant-start

The length at which the cache converts to the chosen format. Below it, keys and values stay exactly as computed; when the talk reaches it, the whole cache is converted once and grows compressed from then on. The count is in tokens. A short talk then never pays the compressed cache's slower decode, while a long one still fits. Under **Automatic** the plan sets this point itself: never, when the exact cache fits the whole limit in memory, otherwise the length where it would stop fitting. At 0 the cache is compressed from the first token. The setting does nothing while the format keeps every value exact.

Typical: Automatic; 0 to measure a format on its own.
Source: mlx-lm `quantized_kv_start` (the whole cache converts once its length passes the threshold).

### bistro.rotating-kv-tokens

A rotating attention cache retains a bounded window instead of growing indefinitely. The kit’s MLX path keeps its initial prefix convention and overwrites old positions beyond the window. This bounds stored state but changes which earlier token information attention can access; it is therefore not lossless storage offload. Zero disables the bounded window. Increasing it preserves more history and uses more RAM. A **checkpoint**’s sliding-window design and the chosen cache implementation must be compatible.

- A **sliding or rotating window** deliberately discards some old attention state. Disk offload, by contrast, can retain state elsewhere and bring it back when needed. Those are different semantic trade-offs.
- A bounded window can make a very long conversation run with stable cache size while the model loses access to details outside that retained set. Test a question requiring an early fact after the conversation exceeds the window. The visible transcript can still show that fact even though the model’s active state no longer permits reading it.

Typical: 0 when full supported context fits; a bounded window only with a deliberate long-chat trade-off.

### bistro.kv-tiers-ram-disk

Prompt-prefix reuse stores completed key/value state so an identical compatible prefix can skip repeated prefill work. A hot tier keeps reusable state in RAM; a cold tier stores it on disk and may survive restarts. These are copies for reuse, separate from the active request’s live **cache**. Matching requires the correct model and prefix; this is not a summary of earlier conversations. Clearing tiers removes reusable entries and can increase the next prompt’s processing time without changing learned weights.

- Prefix reuse requires an exact compatible cache key and token prefix. Editing the system instruction, changing an **adapter** or using a different model can invalidate the reusable state even if the visible question is similar.
- A cache hit mainly saves prompt processing; it does not make the subsequent answer free or ensure identical sampled text. Hot and cold storage budgets apply to reusable entries, while the active request still needs its own working state. Read hit/miss statistics and time to first token to decide whether these extra copies are worthwhile.

Typical: Enable when repeated prefixes are common; inspect hit/miss and stored-byte statistics.
Source: Kit `bistro_local/kv_tiers.py`.

### bistro.kv-tier-stats

Alias: bistro.kv-tiers-ram-disk

### bistro.clear-kv-tiers

Alias: bistro.kv-tiers-ram-disk

### bistro.hot-tier-mb

The hot tier holds reusable prompt-**cache** entries in RAM under this budget. A larger budget can retain more frequently reused prefixes, while leaving less memory for the active model, generation and other applications. Least-recently-used eviction removes older reusable entries when the cache needs room. This budget is not the live attention-cache size and does not guarantee an equal increase in process charge. Inspect real stored bytes and cache hits before enlarging it.

Typical: Small or zero when RAM is tight; increase only for measured prefix reuse.

### bistro.cold-tier-gb

The cold tier stores reusable prompt-**cache** entries on disk under this budget. It can retain more prefixes across sessions without holding all of them in RAM, but restoring entries costs storage I/O and transient memory. The configured fast folder determines the default location; its name does not establish actual drive speed. This is separate from model files and training checkpoints. Inspect cache hit rate, restore latency and allocated disk bytes when choosing a size.

Typical: A bounded cache on a fast available drive when repeated prefixes justify it.

### bistro.idle-unload-min

An idle model can be released after this many minutes without useful activity. Unloading frees model-related allocations that are no longer referenced, but a later request must load again and may need to rebuild its active cache. Zero disables this timed policy. It is distinct from deleting model files, clearing saved **Course** activity or stopping the whole application. Choose based on how often you return to the same model and how much RAM other work needs.

Typical: 0 during a focused session; a modest timeout when leaving the kit open between tasks.

### bistro.unload-under-pressure

The MLX pressure policy reacts to operating-system memory-pressure signals by releasing reusable buffers and, at stronger thresholds with the kit’s idle conditions, **cache** entries or an idle model. This is a resource-management policy, not a hard guarantee that any active request will fit. Reloading after an unload adds latency. Pressure reflects the whole machine, while framework allocation counters describe only part of it. Inspect the policy’s status and system pressure before interpreting a sudden reload as a missing model.

Typical: On when sharing a constrained machine with other applications.
Source: Kit MLX engine pressure-management path.

### bistro.convert-to-mlx

Conversion writes a separate checkpoint with an MLX-compatible weight layout and optional quantization. The source repository or folder supplies weights and **tokenizer**; the chosen bit mode affects the converted copy. It does not establish that every custom architecture is supported or that a quantized artifact can be trained by every method. The converter can unload the current model to make room. Inspect completion, output path and actual saved format before loading or removing an original checkpoint.

Typical: Convert one small supported checkpoint first; keep the source until the result loads successfully.
Source: [mlx-lm conversion](https://github.com/ml-explore/mlx-lm)

### bistro.convert

Alias: bistro.convert-to-mlx

### bistro.conversion-log

Alias: bistro.convert-to-mlx

### bistro.convert-bits

Conversion can quantize eligible weights into a chosen number of bits, with scales shared over the converter’s groups. Mixed recipes retain selected sensitive layers or projections at a higher bit width and use a lower width elsewhere. This changes storage, **reconstruction** error and kernel behaviour; requested bits are not the exact file bits per parameter. None writes the converter’s floating-point representation. Compare the saved artifact’s actual metadata and held-out outputs before deciding that a smaller conversion preserves the needed behaviour.

Typical: 4 for a compact comparison, 8 for a higher-storage comparison; retain an unconverted reference.
Source: [mlx-lm quantization](https://github.com/ml-explore/mlx-lm)

#### 3

Request 3-bit eligible MLX weights with the converter’s configured group size. The actual saved representation includes scales and untouched tensors. Reload and compare the output before relying on the requested bit count.

#### 4

Request 4-bit eligible MLX weights with the converter’s configured group size. The actual saved representation includes scales and untouched tensors. Reload and compare the output before relying on the requested bit count.

#### 6

Request 6-bit eligible MLX weights with the converter’s configured group size. The actual saved representation includes scales and untouched tensors. Reload and compare the output before relying on the requested bit count.

#### 8

Request 8-bit eligible MLX weights with the converter’s configured group size. The actual saved representation includes scales and untouched tensors. Reload and compare the output before relying on the requested bit count.

#### mixed_2_6

Use the converter’s mixed **recipe**: selected sensitive projections/layers at 6 bits and other eligible weights at 2. Inspect the actual predicate-selected parts and saved metadata rather than assuming every module follows one bit width.

#### mixed_3_4

Use the converter’s mixed **recipe**: selected sensitive projections/layers at 4 bits and other eligible weights at 3. Inspect the actual predicate-selected parts and saved metadata rather than assuming every module follows one bit width.

#### mixed_3_6

Use the converter’s mixed **recipe**: selected sensitive projections/layers at 6 bits and other eligible weights at 3. Inspect the actual predicate-selected parts and saved metadata rather than assuming every module follows one bit width.

#### mixed_4_6

Use the converter’s mixed **recipe**: selected sensitive projections/layers at 6 bits and other eligible weights at 4. Inspect the actual predicate-selected parts and saved metadata rather than assuming every module follows one bit width.

#### none

Write the converter’s supported floating-point representation without this additional low-bit request. It remains a new layout/artifact, so verify architecture, **tokenizer** and loading rather than assuming byte-for-byte identity with the source.

### bistro.conversation-dataset

Alias: frame.training-dataset

### bistro.recipe

Alias: frame.recipe

### bistro.apply

Alias: frame.recipe

### bistro.save-as

Alias: frame.recipe

### bistro.save-recipe-as

Alias: frame.recipe

### bistro.save-recipe

Alias: frame.recipe

### bistro.select-model

Alias: frame.menu

### bistro.custom-repo-local-path

Alias: atelier.model

### bistro.active-model-reasoning-telemetry

Alias: frame.telemetry

### bistro.base-model-or-config-source

Alias: atelier.model

### bistro.llama-cpp

Alias: manager.llama-cpp

### bistro.mlx-settings

This status reports the currently selected MLX runtime preferences, including memory management, **cache**, streaming and draft choices. Some settings apply immediately while others are read on the next model load; inspect the reported next-load note. It is a configuration summary, not a measurement that the requested memory saving or speedup occurred. Compare actual active/peak/cached allocations and generated output after applying a change. A setting saved for MLX does not automatically govern torch or llama.cpp execution.

Typical: Read resolved settings and application timing after changing one control.
Source: Kit `ui/mlx_panel.py` setters and MLX settings state.

### bistro.detach-adapters

Detaching removes separately attached supported adapters from the active model through the mixer path. It does not undo a contribution already merged into base weights or restore independently trained bias vectors. Reload the original checkpoint for the cleanest comparison when those changes were involved. This action is also separate from the **activation**-steering registry, which can still edit the same model. Inspect both PEFT and steering status before calling a later output unmodified. Existing generated text and saved adapter files remain separate artifacts.

Typical: Detach separate adapters and steering, then verify the base state before comparison.
Source: [PEFT adapter documentation](https://huggingface.co/docs/peft/main/en/conceptual_guides/lora)

### bistro.activations-all-quantized-linears

Alias: frame.activations-all-quantized-linears

### bistro.attention-kernel

Alias: frame.attention-kernel

### bistro.custom-hub-repo-id

Alias: atelier.model

### bistro.execution-backend

Alias: frame.execution-backend

### bistro.on-load-quantization

Alias: frame.on-load-quantization

### bistro.rope-context-scaling

Alias: frame.rope-context-scaling

### bistro.rope-factor

Alias: frame.rope-factor

### bistro.use-this-plan-instead-of-on-load-quantization

Alias: frame.use-this-plan-instead-of-on-load-quantization

### bistro.weights-dtype

Alias: frame.weights-dtype

### bistro.load-inspect

Alias: frame.load-model

### bistro.unload-ram

Alias: frame.unload

### bistro.prune-cache

Alias: manager.prune-cache

### bistro.inspect-checkpoint-parts-no-download

Alias: frame.inspect-checkpoint-modules-no-download

### bistro.top-n-sigma

Top-nσ truncates in logit space. With $\sigma$ the standard deviation of the finite logits $z$, it keeps exactly the tokens with $z_i \ge \max_j z_j - n\,\sigma$ and removes the rest before any other truncation. The informative tokens of a well-trained model sit in a narrow band at the top of the logit distribution, well separated from a broad noisy floor, and the rule cuts at that gap. Because temperature divides every logit by the same constant, the kept set does not change with temperature, which top-p and min-p cannot claim. Set it to $-1$ to switch it off.

- At $n = 0$ only the maximum survives, so decoding becomes greedy. Values near 1 keep a few plausible tokens; larger values approach plain sampling.
- It runs first in the truncation chain (after penalties and DRY), so top-k, typical, top-p and min-p then act on the survivors. Combining it with a tight top-p usually just repeats the same cut.

Typical: −1 (off); 1.0 as a starting point for high-temperature sampling.
Source: Tang et al., "Top-nσ: Not All Logits Are You Need" (arXiv:2411.07641, 2024); sampler order after llama.cpp `src/llama-sampler.cpp`.

### bistro.penalty-range

How many of the most recent tokens the repetition, presence and frequency penalties and the DRY sampler look back over. A token that appears outside this window is no longer penalised. Zero switches all four off at once. A wider window catches repetition across paragraphs but also penalises words the topic needs to keep using (names, technical terms), so it interacts with every penalty's strength.

Typical: 256 (the kit's default); 64 is llama.cpp's `repeat_last_n` default.
Source: Kit `bistro_local/engine/samplers.py`.

### bistro.presence-penalty

Subtracts a fixed amount from the logit of every token that has appeared at least once in the penalty range: $z_i \leftarrow z_i - \alpha_{\text{pres}}\,\mathbb{1}[c_i > 0]$, where $c_i$ counts occurrences. It is additive in logit space, so its effect on probability depends on how confident the model already is. It nudges the text toward tokens not yet used, which reads as moving on to new topics. Negative values reward reuse.

Typical: 0; 0.3–1.0 to reduce looping in long free-form text.
Source: OpenAI API reference, presence and frequency penalties.

### bistro.frequency-penalty

Like the presence penalty, but proportional to how often the token has already appeared in the penalty range: $z_i \leftarrow z_i - \alpha_{\text{freq}}\,c_i$. A word used five times is pushed down five times as hard as one used once, so it damps verbatim loops while leaving a single earlier mention nearly free. Strong values start to forbid ordinary function words; check output for missing articles or pronouns.

Typical: 0; 0.2–0.8 against repeated phrases.
Source: OpenAI API reference, presence and frequency penalties.

### bistro.dry-multiplier

DRY ("Don't Repeat Yourself") penalises the token that would continue a sequence already present in the context. If the last $n$ tokens also occurred earlier, followed there by token $t$, then $t$'s logit drops by $m \cdot b^{\,n-a}$ once $n \ge a$, where $m$ is this multiplier, $b$ the base and $a$ the allowed length. Short coincidental matches cost almost nothing, while a long verbatim repeat becomes exponentially unlikely. The ordinary repetition penalty, by contrast, punishes single tokens regardless of context. Zero switches DRY off.

- Matches never extend across a sequence breaker, so repeated structure such as `Name:` lines or dialogue quotes is not punished.
- The kit caps the exponent at 24 and only searches within the penalty range.

Typical: 0 (off); 0.8 with base 1.75 and allowed length 2 as the author's starting point.
Source: p-e-w, DRY sampler (oobabooga/text-generation-webui PR #5677, 2024); llama.cpp `src/llama-sampler.cpp`.

### bistro.dry-base

The growth factor $b$ in DRY's penalty $m \cdot b^{\,n-a}$. Each extra token of a repeated sequence multiplies the penalty by $b$, so 1.75 roughly doubles it every token and makes a ten-token verbatim copy practically impossible. Values close to 1 give a gentle, almost flat penalty.

Typical: 1.75.
Source: p-e-w, DRY sampler (text-generation-webui PR #5677).

### bistro.dry-allowed-length

The longest repeat DRY lets through unpenalised, in tokens. Matches shorter than this cost nothing; at exactly this length the penalty is the multiplier itself, then it grows by the base per token. Raise it when the text legitimately repeats short phrases (code, lists, refrains).

Typical: 2.
Source: p-e-w, DRY sampler (text-generation-webui PR #5677).

### bistro.dry-sequence-breakers

Strings that end a DRY match, one per line. Each is converted with the loaded model's tokenizer; a repeated sequence that crosses one of them stops counting there. The defaults (newline, colon, double quote, asterisk) keep DRY from punishing formatting that repeats by design, such as speaker labels, list markers or Markdown emphasis.

Typical: the defaults; add a line for any marker your format repeats.
Source: p-e-w, DRY sampler (text-generation-webui PR #5677).

### bistro.xtc-threshold

XTC ("Exclude Top Choices") works the opposite way from truncation: it removes the most likely tokens. When it fires, every token with probability at least this threshold is removed except the least likely of them, so at least one viable choice always remains. The result avoids the most predictable continuation while staying among tokens the model rates as good. A threshold above 0.5 can never have two qualifying tokens, so it does nothing.

Typical: 0.1.
Source: p-e-w, XTC sampler (oobabooga/text-generation-webui PR #6335, 2024); llama.cpp `src/llama-sampler.cpp`.

### bistro.xtc-probability

How often XTC fires: for each generated token it acts with this probability and otherwise leaves the distribution alone. Zero switches XTC off; 1 removes the top choices at every step, which quickly drifts off topic. XTC is meant for creative writing; for factual answers, code or tool calls, keep it off, since the most likely token is usually the right one there.

Typical: 0 (off); 0.5 with threshold 0.1 for creative text.
Source: p-e-w, XTC sampler (text-generation-webui PR #6335).

### bistro.mirostat-mode

Mirostat steers the surprise of the generated text instead of cutting the distribution at a fixed size. Surprise of a token is $s = -\log_2 p$. Mode 2 keeps the tokens with $s \le \mu$, samples one, measures its surprise $s$ and updates $\mu \leftarrow \mu - \eta\,(s - \tau)$, starting from $\mu = 2\tau$. Over a long text the average surprise settles near the target $\tau$, which avoids both the dull loops of low-temperature sampling and the incoherence of high temperature. While it is on, it replaces the top-nσ, top-k, typical, top-p, min-p and XTC chain; penalties and DRY still apply first.

- Mode 1 is the original algorithm, which estimates a Zipf exponent to choose $k$; only llama.cpp runs it, and other backends report it as unavailable for the turn.
- It needs a single decoding path, so it does not combine with beam search.

Typical: 0 (off); 2 for long creative text.
Source: Basu et al., "Mirostat: A Neural Text Decoding Algorithm that Directly Controls Perplexity" (ICLR 2021, arXiv:2007.14966); Mirostat 2.0 as in llama.cpp `src/llama-sampler.cpp`.

### bistro.mirostat-tau

Mirostat's target surprise $\tau$, in bits per token. Lower values give focused, predictable text; higher values give more varied text and eventually lose coherence. The useful range depends on the model and language, because a model's typical per-token surprise on good text differs.

Typical: 5.
Source: Basu et al. (arXiv:2007.14966); llama.cpp default.

### bistro.mirostat-eta

Mirostat's learning rate $\eta$: how strongly each token's observed surprise corrects the threshold $\mu$. Small values react slowly and smoothly; large values chase every token and make the threshold oscillate.

Typical: 0.1.
Source: Basu et al. (arXiv:2007.14966); llama.cpp default.

### bistro.logit-bias

Adds a fixed amount to chosen tokens' logits before any sampling: $z_t \leftarrow z_t + \beta_t$. A bias around +5 makes a token strongly preferred, around −5 rarely chosen, and −100 effectively bans it. It acts after the model and before temperature, so it applies at every step of the reply, including inside words the token happens to complete. Each row is a token and its bias. The token is either a token id or a piece of text; text is split with the model's tokenizer and every piece gets the bias, as llama.cpp's server does, so a long word may move more tokens than intended.

Typical: empty.
Source: OpenAI API reference, `logit_bias`; llama.cpp server `logit_bias`.

### bistro.template-parameters

Extra variables handed to the model's chat template (a Jinja program shipped with the checkpoint) when the conversation is turned into a prompt. Only variables the template reads have any effect, and the names are the checkpoint's own: Qwen3 reads `enable_thinking`, gpt-oss reads `reasoning_effort`, others read nothing. The values `true` and `false` are passed as booleans; anything else as text. The Reasoning switch sets the usual thinking variable for you; use rows here for what it does not cover.

Typical: empty; check the model card for the variables its template reads.
Source: Hugging Face Transformers, chat templates (`apply_chat_template` extra keyword arguments).

### bistro.kv-cache-format

How the attention cache stores its keys $K$ and values $V$ as a talk grows. Every token adds one key and one value vector per layer and key-value head, so the cache grows linearly:

$$\text{bytes per token} = L \cdot H_{kv} \cdot d \cdot (b_K + b_V)/8$$

Here $L$ counts layers, $H_{kv}$ key-value heads, $d$ is head width and $b_K$, $b_V$ are bits per element, plus one scale per group of values. **Automatic** looks for a paired decode measurement for this checkpoint, weight setup, runtime and machine. A compressed format earns the speed default when it is faster and both mean and worst-row divergence stay inside the Alignment limits. When exact fits and a compressed winner has no matching evidence, Automatic uses exact. If exact exceeds the memory budget, it chooses a smaller cache for capacity. llama.cpp chooses its storage types at load based on the space beside the weights.
**As computed** keeps every value exact.

- **Keys need more bits than values.** A key enters a dot product with every query, and its error is amplified by the softmax; a value's error is only averaged. Formats written K8 / V4 spend their bits where the error costs the most.
- **Integer** formats (affine, Quanto, HQQ) store each group of values as small integers with one scale and offset; HQQ fits that scale and offset by optimisation rather than from the group's range. **Rotated and codebook** formats (TurboQuant, PolarQuant, Velox) first spread each vector's energy evenly with a random rotation, then quantize to a codebook, which keeps more accuracy at 2–4 bits. llama.cpp offers its own block types (`q8_0`, `q4_0` and others) for keys and values separately. **Fused** formats run attention directly on the compressed cache, so it never expands back to full width.
- With torch on MPS, affine formats expand the history before each step's attention up to 8K tokens; from there a fused kernel reads the codes in place, so no full-width copy is made per step. On Qwen2.5-0.5B at 32K tokens, K8 / V8 decoded at 11.6 tok/s that way against 6.6 when expanding (the exact cache: 21); below 8K, expanding was about 10% faster.
- The engine shows each format's measured quality (KL against the exact cache) and decode speed where it has a measurement, with the model, backend and context it was measured on. A number measured on another model is a hint, not a promise.

Typical: Automatic; K8 / V4 or a rotated 4-bit format when a long talk must stay in memory.
Source: KIVI (Liu et al. 2024, arXiv 2402.02750); TurboQuant (Zandieh et al. 2025, arXiv 2504.19874); PolarQuant (arXiv 2502.02617); QJL (arXiv 2406.03482); TheTom, turboquant_plus.

### bistro.deck-cache-verdict

Why Automatic chose the exact or compressed cache for this setup.

A paired reading compares decode in tokens per second with the same model, weights, prefix and continuation. The cache must also keep token probabilities close to the exact run. The Alignment profile accepts mean KL up to 0.08 nats and worst-row KL up to 0.12 nats. A capacity choice appears when the exact cache needs more memory than this context has available. It can save memory and take longer per token. Expand the note to see the measured pairs when the current setup has them.

Typical: exact at short contexts, with a compressed format where a paired run found a repeatable gain.
Source: Bistro's Alignment profile and paired decode measurements.

### bistro.kv-format-kv800

Stores older attention state for the 1.7B LFM3 text model in 800 bytes per token across its growing layers.

Four layers pack older keys at 2 bits before rotary position encoding and values at 1 bit after Hadamard rotation. A Metal decode kernel reads those codes and applies the position rotation as it scores each token. Two other layers retain the first four tokens and the newest 256. The original layout uses 12,288 bytes per token in its growing layers. This mode trades recall and token alignment for room. The upstream recovery adapter was trained with those same windows and bit widths.

Typical: choose for context capacity and compare recall with As computed on your own passages.
Source: riceharvest/lfm3-kv800 and the LFM3-1.7B-Base-KV800 model card.

### bistro.kv-format-age

Keeps every position and assigns fewer bits to older blocks.

The newest 512 to 767 tokens stay at the model's compute precision. In 256-token blocks, older keys and values move to 4 bits, then to 2 bits as they pass the 4,096-token age boundary. The age bands save resident storage. Attention currently expands these bands, so peak memory also includes working arrays and decode can take longer than the fused formats. Try it where history can tolerate lower precision and compare distant recall against affine K8 / V4.

Typical: manually choose for compact long-context storage.
Source: VeloxQuant-MLX AgeTieredKV and KIVI, arXiv 2402.02750.

### bistro.kv-format-turbo

Rotates keys and values before storing them as 2-, 3-, or 4-bit codebook indices.

Rotation spreads large coordinates across the head. Each vector keeps a scale and indices into a table of representative values. On supported head shapes the decode kernel reads the codes directly. Four bits keeps more detail, three bits sits between, and two bits uses the least memory and changes the most token probabilities. Compare with affine K8 / V4 when keys need more precision. Model size, head shape and context determine whether fewer bytes also means faster decode.

Typical: start at 4 bits and check long-context recall before reducing precision further.
Source: TurboQuant, arXiv 2504.19874, and the mlx-vlm compressed attention kernels.

### bistro.kv-boundary-layers

How many layers at each end of the model keep an exact cache while the rest use the chosen compressed format. The first layers carry token identity and position, the last ones shape the next-token distribution directly; compressing them costs more quality per byte saved than compressing the middle. With $L$ layers and $n$ protected at each end, the compressed share of the cache is $(L - 2n)/L$, so protecting 2 + 2 layers of a 28-layer model keeps about 86% of the saving.

Typical: 2 + 2; 0 to measure the format alone.
Source: TheTom, turboquant_plus (higher-precision boundary layers); arXiv 2604.16957.

### bistro.kv-format

The storage type llama.cpp uses for attention keys and values on its device: Float16 by default, BFloat16, or the block-quantized 8-bit (`q8_0`) and 4-bit (`q4_0`) formats. `q8_0` halves the cache with an error that is rarely visible; `q4_0` quarters it and can hurt long-range recall. A quantized value cache needs flash attention in llama.cpp. MLX and PyTorch keep their own cache types, which the KV precision and group size above control instead.

Typical: Float16; 8-bit when a long context does not fit.
Source: llama.cpp `--cache-type-k` / `--cache-type-v` (`tools/server/README.md`).

### bistro.kv-group-size

When the MLX cache is quantized, consecutive elements share one scale and one offset; this is how many. Smaller groups follow the values more closely but store more metadata: with 16-bit scale and offset, each element carries an extra $32/g$ bits, so a 4-bit cache with $g = 64$ really costs 4.5 bits per element and with $g = 32$ costs 5. Group size has no effect while KV precision is full.

Typical: 64.
Source: MLX `mx.quantize` (affine quantization with per-group scales and biases); mlx-lm `QuantizedKVCache`.

### bistro.kv-disk-compression

Compresses the reusable prompt caches written to the disk tier. Gzip is lossless: a restored cache is byte-identical, so outputs do not change. It trades processor time on every save and restore for fewer bytes on disk, and the saving depends on the contents; floating-point caches compress modestly. It changes nothing in memory and nothing while the disk cache size is zero.

Typical: Off; Gzip on a slow or small disk.
Source: Kit `bistro_local/kv_tiers.py`.

### bistro.model-revision

Which version of a Hub repository to load: a branch name, a tag or a commit hash. Blank means the repository's default branch, which its authors can change at any time. A commit hash pins the exact files, so a load, a benchmark or a training run can be repeated later with the same weights and template.

Typical: blank; a commit hash for anything you want to reproduce.
Source: Hugging Face Hub, `revision` in `snapshot_download` / `from_pretrained`.

### bistro.precision-part-attention

The query, key, value and output projections of every attention layer. They carry the model's routing of information between positions, and quantizing them too coarsely shows up as lost long-range coherence before it shows up in short answers. In most decoder models they are a minority of the weights (often about a fifth to a third), so keeping them one step finer than the MLP costs little memory.

Typical: the same as the MLP, or one bit finer when the MLP is at 3 bits or below.
Source: Kit `bistro_local/engine/precision.py`; mixed-precision practice as in llama.cpp's `Q4_K_M` recipes.

### bistro.precision-part-mlp

The feed-forward (MLP) blocks: in most decoders the largest share of the weights, often around two thirds. Their precision decides most of the file size and decode speed, which is why aggressive schemes spend their lowest bit widths here. Check quality on your own task after going below 4 bits.

Typical: 4-bit, group 64.
Source: Kit `bistro_local/engine/precision.py`.

### bistro.precision-part-embeddings

The token embedding table, and in models that tie it, the output head as well. Each row is looked up once per token, so its precision barely affects speed, but in small models it can be a large share of the weights (a 32k–150k vocabulary at a few hundred dimensions). Coarse embeddings blur rare tokens first: names, code identifiers, other scripts.

Typical: keep as stored for models under 1B parameters; 6- or 8-bit otherwise.
Source: Kit `bistro_local/engine/precision.py`.

### bistro.precision-part-other

Every weight the other rows do not name: routers, convolution or state-space projections, and an untied output head. Only modules with a quantized form (linear layers and embedding tables) can change; normalisation scales and other one-dimensional vectors stay in floating point whatever this says. Routers and output heads are small and sensitive, so a coarse setting here saves little and can cost much.

Typical: keep as stored.
Source: MLX `nn.quantize` (quantizes modules that provide `to_quantized`); kit `bistro_local/engine/precision.py`.
