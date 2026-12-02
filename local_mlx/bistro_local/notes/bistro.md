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

Draft several likely tokens and let the loaded model check them together.

Decoding normally asks the full model for one token at a time. Speculation adds a cheaper proposer and verifies a block with the target model. Accepted tokens amortize the target’s weight reads and dispatches. When a proposal is rejected, the verifier resumes from that position and corrects the sample. Verification determines which tokens enter the answer. Speed depends on useful tokens per check, the cost of the proposal, and whether the target can verify several positions efficiently. Compare total decode rate against Off with the same prompt, sampling, cache and precision. Quantization and cache paths that behave differently across batch shapes need their own alignment check.

Read acceptance alongside the amount of work proposed. High acceptance on a handful of drafts can have little effect on the whole reply. If a repetitive prompt speeds up but ordinary chat loses time, try Automatic for mixed use or pin Off for that workload.

Typical: Start with Automatic. Four proposed tokens is this deck’s starting point. Use Off as the baseline and compare acceptance and tok/s on repeated and original text.

#### auto

Choose among DFlash, checkpoint MTP, a matched drafter, self-speculation, suffix decoding and prompt lookup using the model’s capabilities and measured replies.

On MLX, Automatic starts with DFlash for a checkpoint that has a registered draft. The draft reads intermediate features from the target and proposes up to 15 more tokens beside the current one. The target checks the block in one pass. At temperature zero it checks token identity. With sampling it accepts a proposed token $d$ with probability $\min(1,p(d)/q(d))$, where $p$ is the target’s sampling distribution and $q$ is the draft’s. After rejection it draws from the positive part of $p-q$. Temperature, sampling filters and the selected compatible KV format still apply.

The DFlash MLX project reports 53.80 → 182.87 tok/s for Qwen3.5-4B and 30.95 → 135.34 tok/s for Qwen3.5-9B at 1,024 generated tokens on a 64 GB Apple M5 Max. These are published greedy comparisons with stock MLX-LM. During chat, read accepted out of drafted alongside tok/s. A repeated loss against Off steps down for the same model revision, chip, memory, runtime version, sampling class and KV setup.

While the draft downloads, the next available method can answer immediately. Use Off during a comparison with the same model, prompt, sampler and cache.

On a Colab or other CUDA machine served by vLLM, Automatic also leads with the registered DFlash draft, through vLLM's own `dflash` method with a 15-token block, on GPUs whose FlashAttention backend the draft's block attention needs: the L4, A100, H100 and G4. The DFlash authors report up to 6.17× lossless for `Qwen/Qwen3-8B` with thinking off, about 2.5× faster than EAGLE-3. Their draft was trained against the unquantized model, so a pre-quantized target such as an AWQ build may accept fewer tokens. On a Colab A100 40 GB (`Qwen/Qwen3-8B` in bf16, greedy, thinking off, 2026-12-02), DFlash ran original prose at 137.0 tok/s, a repeated code edit at 677.2 and a reply after a 1,800-token prompt at 121.5, against 74.7, 74.6 and 73.5 for Off and 102.4, 192.9 and 99.8 for an EAGLE-3 draft. On an L4 with FP8 weights it ran 37.3, 205.1 and 42.5 against 26.8, 26.7 and 25.9. On a T4, and for models with no registered draft, Automatic starts with suffix decoding and steps down to vLLM's n-gram lookup, then Off. Suffix decoding matches the reply so far against suffix trees built from the prompt and from earlier replies, and drafts as many tokens as the match predicts, often none. On one Colab L4 (`Qwen/Qwen3-8B-AWQ`, greedy, thinking off, a different prompt wording each run, 2026-12-02) it ran a repeated code edit at 163.0 tok/s against 47.8 for Off and 113.2 for lookup, kept original prose level (48.1 vs 48.1) and gave up a little after a 1,800-token prompt (43.7 vs 45.9). Bistro runs it with Triton attention and full CUDA graphs, because with FlashAttention the steps that draft nothing fell off the decode graphs and the same runs dropped to 26.8, 84.5 and 24.0. Earlier, on one Colab T4, n-gram lookup ran the code edit at 94.0 tok/s against 40.0 for Off. The same learner steps any method down after two measured losses on that GPU class.
Source: [DFlash MLX benchmarks and model registry](https://github.com/bstnxbt/dflash-mlx#benchmarks) · [DFlash paper](https://arxiv.org/abs/2602.06036) · [Qwen3-8B DFlash draft and vLLM recipe](https://huggingface.co/z-lab/Qwen3-8B-DFlash-b16) · [Speculative decoding](https://arxiv.org/abs/2211.17192) · [SuffixDecoding](https://arxiv.org/abs/2411.04975) · [vLLM suffix decoding](https://docs.vllm.ai/en/stable/features/speculative_decoding/suffix/)

#### off

Run the loaded model one token at a time with no proposer or draft cache.

Use Off to establish the target’s decode rate, to avoid extra draft memory, or when most proposed tokens are rejected. It also makes comparisons easier when you change weight or cache precision.

#### prompt lookup

Propose a continuation by finding a repeated token sequence in the prompt or reply.

An n-gram lookup adds little memory and needs no second checkpoint. It often pays for copying code, quoting retrieved text, editing a document, or continuing a repeated pattern. Original prose can offer few matches. Look at both attempted and accepted proposals, since a low proposal count can indicate that the gate saved work. In a two-thread FP32 SmolLM2-135M check, a repeated prompt with four-token lookup reached 72.8 tok/s against 47.1 plain, including prefill over 48 new tokens. On a Colab T4 (15 GB, vLLM, `Qwen/Qwen3-8B-AWQ`, FP16 KV, FATuring, decode graphs, batch 8, greedy, thinking off), four-token lookup versus Off lifted a 175-token verbatim config edit (112 output tokens) from 36.1 to 133.1 tok/s at the same 0.14 s TTFT, kept a 59-token original prose reply nearly flat (36.3 vs 36.8 tok/s), and traded some decode rate on a 64-token summary after a 1,828-token prompt (24.8 vs 29.2 tok/s; TTFT 2.76 vs 2.80 s) when little text repeated. The greedy outputs matched.

#### suffix

Draft from suffix trees of the prompt and of earlier replies on the same machine (Snowflake Arctic Inference, through vLLM).

Each step looks up the longest match between the end of the reply and text the trees have seen, and proposes the continuation that followed it, up to the Draft tokens ceiling (16 by default, 32 at most). Where nothing matches, it proposes nothing and the step costs what plain decoding costs. It pays most on agent loops, code edits, structured output and anything that repeats earlier text; original prose runs about level. Earlier replies count too: with a reworded version of the same requests, keeping them lifted that L4 run from 132.8 to 163.0 tok/s on the code edit and from 44.9 to 48.1 on prose.

On one Colab L4 (`Qwen/Qwen3-8B-AWQ`, greedy, 2026-12-02) it ran a repeated code edit at 163.0 tok/s against 47.8 for Off and 113.2 for prompt lookup. Bistro pairs it with Triton attention and full CUDA graphs on the L4, A100, H100 and G4, and FATuring on the T4, so steps that draft nothing stay on a graph. Compute GPU only.
Source: [SuffixDecoding](https://arxiv.org/abs/2411.04975) · [vLLM suffix decoding](https://docs.vllm.ai/en/stable/features/speculative_decoding/suffix/)

#### draft model

Use a smaller language model to propose tokens, then verify them against the target.

The draft needs its own weights and cache. A same-tokenizer pair avoids detokenizing and aligning text between models. Cross-tokenizer drafting is viable on compatible paths but adds work and can reject more at token boundaries. Pick the smallest draft that agrees on your workload. Lower memory and higher acceptance both matter, so a larger drafter can lose even if it guesses more tokens.

#### self · early exit

Draft from an intermediate exit or an early recurrent pass of the same checkpoint.

The proposal reuses weights and avoids a second model. It still spends compute and may need extra transient cache. Use it for checkpoints trained with an intermediate exit, or a recurrent checkpoint with a supported short proposal pass. The exit must produce useful logits. Compare it with lookup on repeated text and with Off on original prompts.

#### self · layer skip

Draft with selected blocks skipped and verify with the complete target.

The setup picks a skip pattern against the prompt. Skipping more work makes each proposal cheaper but gives the verifier more chances to reject. This works best when the target’s block and cache layout allow rollback and when the prompt agreement carries into generation. It saves a second weight copy but can still use extra activations and cache. Try it when you have room for verification but little room for a separate model.

#### block drafter

Load a checkpoint trained to propose a block using the target’s intermediate states.

DFlash, DFlash2, DSpark and DFlare need the target revision, feature sites, and layout they were trained against. A block proposer can make more than one useful suggestion per check, especially when the verifier efficiently reads a batch. It adds weights, feature reads and cache. Pick a matched variant and compare accepted tokens per check and end-to-end rate. A small standalone language model belongs under Draft model.

#### block drafter (DFlash · DSpark · DFlash2 · DFlare)

Choose a trained block proposer that targets this checkpoint. Match the target revision and the features the draft consumes, then compare accepted tokens per check and the total decode rate with Off.

#### mtp

Use the checkpoint’s multi-token prediction heads to propose future tokens.

MTP reuses the target’s intermediate state and runs a trained predictor, so it usually adds less resident memory than a separate draft model. Only checkpoints and runtimes that expose the matching heads can use it. Head work and rejected tokens still cost time. Compare warmed decode after enough generated tokens to see whether additional heads pay for themselves.

Source: [Leviathan et al.](https://arxiv.org/abs/2211.17192)

### bistro.speed-up-status

Alias: bistro.speculative-decoding

### bistro.speculation-live

Shows the method automatic chose for this model, its measured acceptance and speed, and why it stepped down.

On MLX, a registered DFlash draft takes first place. While it downloads, the next available method can answer. Other candidates include checkpoint MTP, a separate draft model, self-speculation and prompt lookup. The DFlash line reports tokens accepted out of tokens drafted. Tok/s measures how the draft, target and cache work together. Use Off to measure the plain rate under the same settings. After two measured losses, Automatic steps down for that hardware, runtime, revision and workload.

Typical: Automatic; pin a method only to compare it.

Source: [Leviathan et al.](https://arxiv.org/abs/2211.17192) · [Prompt lookup decoding](https://github.com/apoorvumang/prompt-lookup-decoding)

### bistro.draft-model-or-drafter-repo

A draft checkpoint proposes continuations; it does not replace the target that verifies them. Ordinary draft models and trained block drafters have different compatibility requirements. Some paths require the same **tokenizer**, while the torch implementation has supported heterogeneous-tokenizer routes. Loading a second model adds weight and cache memory. A draft that is too slow or disagrees often can reduce throughput. Use a known compatible pair, then measure accepted tokens per check and the time spent on each part.

Typical: A small compatible draft; leave empty when speculative decoding is off.

### bistro.mlx-draft-model

Alias: bistro.draft-model-or-drafter-repo

### bistro.draft-tokens-per-check

This controls how many proposed tokens the target may verify together. Longer drafts can amortize target work when they are accepted, but rejected suffixes waste proposer computation and verification space. Shorter drafts reduce that waste but offer less opportunity to batch work. In the torch shared control, zero delegates to the drafter’s block size or adaptive rule where supported; the MLX control uses an explicit positive count. llama.cpp n-gram mode keeps the server’s own measured lookup length, because overriding its draft length disabled drafting on the tested build. A useful value depends on actual acceptance and target/draft relative speed.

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

Typical: Built-in for ordinary loads. Try Measure kernels with speculation off, a supported cache and no adapters for a clean comparison. Confirm any gain on your usual prompts.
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
- **Runtime support:** Activation steering attaches PyTorch forward hooks directly to transformer layer modules, so it requires a local PyTorch runtime. Remote Colab / vLLM sessions and remote API models (OpenRouter) do not expose layer hooks for activation steering; these controls stay visible so you can inspect settings, and attempting to attach while a remote model is loaded reports the active remote runtime instead of failing silently.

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

- Keys need more bits than values: a key enters every query's dot product and its error is amplified by the softmax, while a value's error is averaged.
- Integer formats (affine, Quanto, HQQ) store groups as small integers with a scale; rotated and codebook formats (TurboQuant, PolarQuant, Velox) spread energy before coding, which keeps more accuracy at 2–4 bits.
- With torch on MPS, affine formats expand history up to 8K tokens; beyond that a fused kernel reads codes in place. At 32K tokens K8 / V8 decoded at 11.6 tok/s against 6.6 when expanding (exact: 21).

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

On a Compute GPU it runs through the KV800 project's own vLLM plugin and its Triton kernels. That path runs without CUDA graphs and without prefix caching, so a single chat decodes no faster than with the full cache. The gain is room: on one 32 GB Intel Arc Pro B70 at 32K tokens, the author fit 398 sequences against 27, and decode across them rose from 431 to 5,124 tok/s. On a free T4 the author's check passed kernel parity and found 21 of 24 needles against 24 for the full cache, at the same 48.5 ms per token in Transformers. Pick it for many parallel sequences or long contexts, such as evaluations, agent branches and rollouts.

Typical: choose for context capacity and compare recall with As computed on your own passages.
Source: [riceharvest/lfm3-kv800](https://github.com/riceharvest/lfm3-kv800) (README and nvidia/results/t4_kaggle.json) · [LFM3-1.7B-Base-KV800 model card](https://huggingface.co/darioooooo0o/LFM3-1.7B-Base-KV800)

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

How many layers at each end of the model keep an exact cache while the rest use the chosen compressed format. Some models respond unevenly to cache compression across layers. Protect the first and last layers when a compact cache changes recall or token rankings, then compare the same prompt with protection off. With $L$ layers and $n$ protected at each end, the compressed share of the cache is $(L - 2n)/L$, so protecting 2 + 2 layers of a 28-layer model keeps about 86% of the saving.

Typical: 2 + 2; 0 to measure the format alone.
Source: TheTom, turboquant_plus (higher-precision boundary layers); arXiv 2604.16957.

### bistro.kv-format

Choose how the server stores attention keys and values.

F16 and BF16 use two bytes per element. Q8_0 is roughly half that size once block scales are included. Q4_0 saves more, but the difference can show up in key matching and long-range recall. On Bistro’s Qwen2.5-0.5B check, q4_0 keys matched the f16 top token only 52% of the time. Keep keys wider where supported, then test whether smaller value blocks free enough memory to matter. Automatic picks a compatible pair at launch from the context limit and room beside the weights.

Typical: F16 when it fits. Q8_0 to extend context. Compare recall on your longest prompts before selecting a four-bit pair.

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

### bistro.kv-scheme
This selector chooses how the MLX path represents a quantized attention cache: uniform group quantization, or separate rotated codebooks for keys and values.

The uniform scheme applies one affine quantizer with a shared group scale to both halves of the cache. The TurboQuant scheme first rotates each vector with a fixed orthogonal transform, then codes it against a learned codebook, and allows different bit widths for keys and values. Rotation spreads energy evenly, so a 3–4 bit code can retain more of the vector than plain affine quantization at the same width; decoding needs a fused kernel that reads the codes in place. The scheme only matters when KV Bits or the separate Key Bits / Value Bits controls ask for compression; with full precision both paths keep the exact cache. Check which runtime supports the chosen scheme before relying on it, since the rotated path runs through the separate multimodal worker. Source: kit `bistro_local/mlx_engine.py` (`MS.kv_scheme`) and `native_worker.py`.

Typical: `uniform` for affine KV Bits; `turboquant` with Key Bits 8 and Value Bits 4 on a long talk with a compatible runtime.
Source: Zandieh et al., TurboQuant (2025, arXiv:2504.19874); kit `bistro_local/mlx_engine.py`.

#### uniform
Store cache entries with one affine quantization scheme for keys and values, using KV Bits and the group size. This is the broadly supported path and the one that works with ordinary mlx-lm quantized caches. Source: mlx-lm `QuantizedKVCache`.

#### turboquant
Rotate each cache vector, then code it against a compact codebook with possibly different key and value widths. Keys keep more bits because softmax amplifies their error. It needs the fused decode path and is unavailable when that runtime is not loaded. Source: Zandieh et al., TurboQuant (2025).

### bistro.key-bits
This selector sets the bit width of attention keys in the separated KV scheme; zero defers to the shared KV Bits control.

$$b_K \in \{0, 8, 6, 4, 3\}$$

Here $b_K$ is the key width; zero means the shared KV Bits setting is used for both halves. Keys are multiplied by every query before softmax, so a small error in a key changes every attention weight, while the same error in a value only changes the averaged output. For that reason keys usually keep more bits than values: K8 with V4 is a common starting point, and a 3-bit key is reserved for cases where measured quality still holds. The width interacts with the scheme: under `uniform` it follows the affine group quantizer, under `turboquant` it selects the rotated codebook. Compare a known-answer long-context prompt against full precision before raising the compression. Source: kit `bistro_local/mlx_engine.py` (`kv_key_bits`) and `native_worker.py`.

Typical: `0` to follow KV Bits; `8` when pairing with a 4-bit value cache.
Source: KIVI (Liu et al. 2024, arXiv 2402.02750); kit `bistro_local/mlx_engine.py`.

#### 0
Use the shared KV Bits width for keys. This keeps the two halves matched and is the simplest setting; it is what a single cache-precision control does.

#### 8
Store keys at eight bits. This halves the key bytes with a small error that long-context checks usually tolerate, and is the recommended floor when values use fewer bits.

#### 6
Store keys at six bits. It saves more than eight with a modest accuracy cost; check retrieval of an early fact after the conversation grows.

#### 4
Store keys at four bits. The error reaches the attention weights directly, so compare top-token agreement against full precision on the same prompt before using it.

#### 3
Store keys at three bits. This is the most aggressive width offered and depends on a scheme that preserves accuracy at low rates. Use it only with a measured quality check.

### bistro.value-bits
This selector sets the bit width of attention values in the separated KV scheme; zero defers to the shared KV Bits control.

$$b_V \in \{0, 8, 6, 4, 3, 2\}$$

Here $b_V$ is the value width; zero means the shared KV Bits setting applies to both halves. A value contributes to the attention output weighted by its attention probability, so its quantization error is averaged over the retained tokens instead of steering the whole distribution. Values can therefore use fewer bits than keys: K8 / V4 is often a better trade-off than K4 / V4 at the same total bytes. A 2-bit value needs a scheme that spreads vector energy before coding, otherwise the error becomes visible in long answers. The width has no effect while the cache stays exact. Check the model's quality on a long retrieval prompt before lowering it. Source: kit `bistro_local/mlx_engine.py` (`kv_value_bits`).

Typical: `0` to follow KV Bits; `4` with Key Bits 8; `2` only with a rotated codebook and a measured check.
Source: KIVI (Liu et al. 2024, arXiv 2402.02750); kit `bistro_local/mlx_engine.py`.

#### 0
Use the shared KV Bits width for values, keeping keys and values matched. This is the default and the easiest setting to reason about.

#### 8
Store values at eight bits, halving their bytes with little visible error. Choose it when keys are already aggressive and you want to preserve the averaged output.

#### 6
Store values at six bits as a middle step between eight and four. Compare speed and quality against K8 / V4 before keeping it.

#### 4
Store values at four bits. With eight-bit keys this is the usual starting point for a compact long-context cache.

#### 3
Store values at three bits. It saves more at the cost of a larger error in the attention output; check a known-answer prompt.

#### 2
Store values at two bits. Only a rotated codebook keeps useful accuracy here, and the scheme must be available on the running path. Verify before using it on real work.

### bistro.limit-chat-history
This switch caps how many earlier conversation turns are handed to the model, instead of sending the whole visible conversation up to the context window.

Off keeps the full history. On keeps the number of previous turns set beside it; zero produces single-turn prompts because earlier messages are excluded. The visible talk is unchanged: this only affects the prompt assembled for the next reply. A shorter prompt lowers prefill work and leaves more context for the answer, but removes facts the model might need from earlier turns. Retrieval, when enabled, can supply some of that context from stored passages, but it is not a substitute for the original dialogue. Changing this switch also changes any prompt-cache prefix match, so the next request may rebuild its cache. Source: kit `bistro_local/ui/bistro_controls.py` and Bistro's shared prompt builder.

Typical: off when the whole conversation fits; on with a small number of turns for long, loosely connected chats.
Source: Hugging Face Transformers chat templates; kit `bistro_local/ui/bistro_controls.py`.

### bistro.previous-turns
This number sets how many earlier turns are kept when `Limit chat history` is on.

A turn is one user message and the assistant reply that follows it. Zero excludes every earlier turn, giving a single-turn prompt; one keeps the immediately preceding exchange. The count is applied when the prompt is assembled, so the visible transcript still shows the whole conversation. Larger values preserve more context but cost prefill time and context space, and can reintroduce the repetition that a shorter window avoided. The control has no effect while the limit switch is off. Choose the smallest value that still answers questions referring to earlier parts of the talk. Source: kit `bistro_local/ui/bistro_controls.py` (`history_value`).

Typical: `6`; `0` for a clean single-turn comparison.
Source: kit `bistro_local/ui/bistro_controls.py`.

### bistro.top-a
Top-a keeps tokens whose probability is at least this value times the square of the highest token's probability.

$$p_i \ge a\,p_{\max}^2$$

Here $p_i$ is a candidate's probability after the model's softmax, $p_{\max}$ is the largest probability and $a$ is this control. The threshold moves with the model's confidence: when one token dominates, $p_{\max}^2$ is large and the cut is strict; on a flat distribution it loosens and more tokens survive. Zero disables the filter. Unlike top-p, it does not depend on cumulative mass, and unlike top-k it does not fix a count, so it adapts to both confident and uncertain steps. It sits with the extra samplers after the penalties and before temperature, and it is one of the parameters the API cannot take on some remote providers; the status line then names it as dropped. Source: Exponential sampling literature; llama.cpp `top_a`.

Typical: `0` (off); `0.1` as a starting point for more varied text.
Source: llama.cpp sampler reference (`top_a`); kit `bistro_local/engine/sampling_math.py`.

### bistro.tail-free-sampling
Tail-free sampling cuts the ranked probability list where its cumulative curvature reaches this threshold, removing the low-probability tail without fixing a token count.

$$\sum_{k \le i} \Delta_k \ge \tau_{\text{tfs}}$$

Here $\Delta_k$ is the drop in probability between neighbouring ranked tokens and $\tau_{\text{tfs}}$ is this control. A sharp drop marks the edge of the plausible set, so the cut lands at a natural boundary instead of at an arbitrary k or p value. One means no cut; lower values truncate earlier. The filter runs among the optional samplers after penalties and before temperature. Because it depends on the shape of the ranked list, it behaves differently on a confident factual answer than on an open-ended continuation; check both before keeping it. Source: Hew et al., "Truncation Sampling as Language Model Desmoothing" (2024).

Typical: `1` (off); `0.95` for a mild tail cut.
Source: Hew et al., *Truncation Sampling as Language Model Desmoothing* (2024); llama.cpp `tfs`.

### bistro.epsilon-cutoff
Epsilon cutoff drops any token whose probability is below this absolute threshold, regardless of how the other probabilities are distributed.

$$p_i \ge \epsilon$$

Here $p_i$ is the token's probability and $\epsilon$ is this control, expressed as an absolute probability, not a fraction of the maximum. It is the simplest truncation rule: zero disables it; a small value such as `0.0003` removes only the far tail. Because the threshold is fixed, a flat distribution loses many tokens while a peaked one loses none, which is the opposite sensitivity to min-p. It applies among the optional samplers before temperature, so changing temperature afterwards does not change which tokens were removed. Use it as a gentle noise filter rather than as a way to force a shortlist. Source: llama.cpp `epsilon_cutoff`.

Typical: `0` (off); `0.0003` when a small absolute tail filter is wanted.
Source: llama.cpp sampler reference (`epsilon_cutoff`); kit `bistro_local/engine/sampling_math.py`.

### bistro.eta-cutoff
Eta cutoff drops tokens below a threshold that combines this value with the step's entropy, so the cut tightens when the model is uncertain.

$$p_i \ge \min\!\left(\eta,\ \sqrt{\eta}\,e^{-H}\right)$$

Here $p_i$ is a token's probability, $H$ is the entropy of the current distribution and $\eta$ is this control. When entropy is low, the exponential term is large and the absolute eta bound dominates; when entropy rises, the threshold shrinks and more low-probability tokens are kept, which avoids over-truncating an uncertain step. Zero disables the filter. It runs before temperature with the other optional samplers. Compared with epsilon cutoff, eta adapts to the model's confidence; compare both on the same prompts rather than assuming one is strictly better. Source: llama.cpp `eta_cutoff`.

Typical: `0` (off); `0.002` for an entropy-aware tail filter.
Source: llama.cpp sampler reference (`eta_cutoff`); kit `bistro_local/engine/sampling_math.py`.

### bistro.dynamic-temperature-range
This control sets how far temperature may move around its base value during a single reply, driven by the model's entropy at each step.

$$T_t = T_0 + u_t\,\Delta,\qquad u_t \in [-1, 1]$$

Here $T_0$ is the base temperature, $\Delta$ is this range and $u_t$ is a normalized entropy signal for step $t$. A zero range keeps temperature fixed. A positive range lets confident steps run cooler and uncertain steps run hotter, which can keep a long answer varied without raising the base temperature everywhere. The exponent control next to it shapes how entropy maps to $u_t$. The variation happens before the other samplers, so a large range can make top-p or min-p behave inconsistently across a reply. Sweep the range with a fixed base temperature before changing both. Source: llama.cpp dynamic temperature.

Typical: `0` (off); `0.5` with a moderate base temperature for long creative text.
Source: llama.cpp sampler reference (`dynatemp_range`); kit `bistro_local/engine/sampling_math.py`.

### bistro.dynamic-temperature-exponent
This control reshapes the entropy signal that dynamic temperature uses to move the temperature within its range.

$$u_t = \operatorname{clip}\!\left(\frac{H_t - H_{\min}}{H_{\max} - H_{\min}}, 0, 1\right)^{1/e}$$

Here $H_t$ is the current step's entropy, $u_t$ is the normalized signal and $e$ is this exponent. Values below one push the signal toward the extremes, so most steps get a temperature near one end of the range; values above one compress it toward the middle. It has no effect while `Dynamic temperature range` is zero. Use it to tune how often the sampler reaches the range limits, not to change the limits themselves. Source: llama.cpp `dynatemp_exponent`.

Typical: `1` (linear); lower only when the temperature change feels too rare.
Source: llama.cpp sampler reference (`dynatemp_exponent`).

### bistro.smoothing-factor
Smoothing reshapes each logit's distance from the leading logit with a polynomial before sampling, changing how sharply the distribution favours the top token.

$$z'_i = z_i - f\cdot\left(\frac{z_{\max} - z_i}{z_{\max}}\right)^{c}$$

Here $z_i$ is a logit, $z_{\max}$ is the largest one, $f$ is this factor and $c$ is the smoothing curve exponent. Zero leaves the logits untouched. Small positive values lift the middle of the distribution without changing the maximum, which can soften a model that is overconfident after fine-tuning. Large values flatten many tokens together and blur the distinction that top-p or min-p would otherwise use. The control runs with the optional samplers before temperature, so it combines with temperature scaling rather than replacing it. Compare greedy output on a short factual prompt before using it broadly. Source: llama.cpp `smoothing_factor`.

Typical: `0` (off); `0.3` with the default curve for a gentler distribution.
Source: llama.cpp sampler reference (`smoothing_factor`); kit `bistro_local/engine/sampling_math.py`.

### bistro.smoothing-curve
This control sets the polynomial exponent that shapes smoothing's rewrite of the logits, and does nothing while `Smoothing factor` is zero.

Here the exponent decides which part of the logit range receives the most change: values below one act mostly near the leading token, while values above one spread the change toward the tail. It is therefore a shape control, not a strength control; raise the factor first and use this to target where the change lands. Because both controls act on the same logits, sweep one at a time and judge on held-out text rather than a single sample. Source: llama.cpp `smoothing_curve`.

Typical: `1` (default curve); adjust only after the factor is set.
Source: llama.cpp sampler reference (`smoothing_curve`).

### bistro.openrouter-catalog-search

Search matches a model's name, identifier, description and provider names in OpenRouter's whole catalog. It is a text filter, not a semantic model search: spelling and provider names matter, and an empty box returns every model allowed by the other filters. Search runs after the catalog is fetched and combined with the free/paid, modality, capability, price and endpoint filters, so a broad query can still produce a small, relevant list.

Use a distinctive capability word when the exact model name is unknown, then narrow by input/output modality or a supported parameter. A description match says that the catalog mentions the term; it does not prove the model will perform the task well. Open the model page for the authoritative architecture, limits, pricing and endpoint measurements before selecting it.

Typical: Start with a task or provider name, then add one capability filter.
Source: OpenRouter official models API, checked 2026-11-26.

### bistro.openrouter-catalog-filters

These filters constrain the same whole-catalog view used by Free Models. The catalog view chooses free, paid or both; Kind separates chat, embeddings, decisions and media models; Sort chooses a deterministic order. Filters combine with **and**, so each additional condition can only remove rows. The result count reports how many models survive and how large the unfiltered catalog is.

Choose the task kind before comparing price. A low price on a video or image endpoint is not comparable with a text-chat token price, and a model without the required output modality cannot be made suitable by changing a sampler. Free Models is a saved view of this explorer: it includes every free chat model and any model explicitly pinned there, with paid pins still labelled as paid.

Typical: Pick the task kind first, then narrow by capability and cost.
Source: OpenRouter official models API, checked 2026-11-26.

### bistro.openrouter-catalog-refresh

Refresh asks OpenRouter for a new catalog, provider and zero-retention snapshot instead of using the ten-minute local cache. It is useful after adding credit, when a newly released model is missing, or when endpoint health has changed. Refreshing metadata does not load a model, spend inference credit or change the selected model.

The catalog is cached to avoid a network request on every open. A manual refresh replaces that cache only after the new responses arrive, so a failed request leaves the previous usable catalog intact. Endpoint measurements are short-window operational readings, not guarantees for the next request.

Typical: Refresh when current availability matters; ordinary browsing can use the cache.
Source: OpenRouter official models and endpoints APIs, checked 2026-11-26.

### bistro.openrouter-catalog-results

The result count compares the filtered list with the complete catalog, making an empty or unexpectedly small result easy to diagnose. Each row summarizes the model's kind, price tier, context, token price, modalities and providers. Selecting a row fetches that model's detailed endpoint records; it does not start inference.

A model can appear under several providers with different limits, quantization and health. The row's context and provider summary describe the catalog entry, while the detail table shows the actual alternatives. Use the detail page when provider choice matters rather than assuming every row represents one endpoint.

Typical: Read the count first, then open the model whose limits and provider fit the task.
Source: OpenRouter official models API, checked 2026-11-26.

### bistro.openrouter-catalog-tabs

The explorer has three workspaces over one account connection: Models for discovery, Account and routing for credits and request policy, and Generations for call receipts. Switching tabs does not change the loaded chat model or send an inference request. It only chooses which server-side metadata is shown.

Use Models to select a capability, Account and routing to control where requests may go, and Generations to audit what a completed call cost and which provider served it. The tabs are deliberately separate from module navigation: they are details of the OpenRouter connection, not new app modules.

Typical: Models for selection; Account and routing before a privacy-sensitive job; Generations after a paid run.
Source: OpenRouter official API reference, checked 2026-11-26.

### bistro.openrouter-context-filter

Minimum context keeps models whose advertised context length reaches the entered token count. This is a ceiling filter: a 32K minimum excludes a model advertising 8K even if a particular provider endpoint could handle a shorter prompt. Context is not the same as maximum output length, and a large advertised window does not imply that every endpoint or price tier offers it.

Choose a minimum from the real prompt plus expected output and tool results, leaving headroom for the chat template. The model page shows per-endpoint context and completion limits, which are the values to inspect before a long run.

Typical: Use the planned prompt and output size, rounded up with headroom.
Source: OpenRouter official models and endpoints APIs, checked 2026-11-26.

### bistro.openrouter-price-filter

The maximum input and output prices are US dollars per **million** tokens. The page converts OpenRouter's per-token catalog strings into this readable unit before comparing them. Input covers prompt processing and output covers generated tokens; reasoning and cached tokens can have separate prices on some endpoints. A blank maximum leaves that side unbounded.

Set both sides when a task has a known prompt/output ratio. Filtering only input price can select a model with expensive generation, while filtering only output can hide a costly long-context prefill. Request, image and audio prices are shown on the model page but are not token-price filters; inspect them separately for media workloads.

Typical: Enter both token-price ceilings for a budgeted text task.
Source: OpenRouter official models API pricing fields, checked 2026-11-26.

### bistro.openrouter-modality-filter

Input and output modality checkboxes describe what enters and leaves the model. Text input is required for an ordinary typed prompt; image and audio input enable multimodal chat; image, audio or video output selects a different API workload. All selected modalities within one side must be present, while the input and output sides are independent.

A vision model is not automatically an image generator, and a model that accepts audio is not necessarily a speech-to-text endpoint. Check the model page's architecture and endpoint paths before selecting an action. The chat action appears only for models advertising a chat-completions route, while media-only models remain discoverable without being mislabelled as text chat.

Typical: Require the modalities the task actually consumes and produces.
Source: OpenRouter official model architecture fields, checked 2026-11-26.

### bistro.openrouter-parameter-filter

Supported-parameter filters keep models that advertise tools, structured outputs, logprobs or reasoning. These are catalog capabilities, not a promise that every provider endpoint implements the same variant. The model page lists the model-level parameters and each endpoint's own supported set, so a filtered result can still be checked against the provider that will serve it.

Require **tools** for an agentic loop, **structured outputs** for a strict schema, and **logprobs** when candidate probabilities are needed. Reasoning support controls whether a request can enable, disable or budget a reasoning trace; it does not guarantee a particular quality or latency.

Typical: Require only the capabilities the workflow cannot work without.
Source: OpenRouter official model and endpoint capability fields, checked 2026-11-26.

### bistro.openrouter-provider-filter

Provider filtering matches the organizations or endpoint slugs reported by OpenRouter. It can describe a preferred host, a region or a contractual constraint, but it does not itself enforce routing. Use the provider priority list in Account and routing when order matters; the catalog filter is for finding models available through a provider.

Endpoint names may differ from the model author's name. A model can be served by several providers with separate pricing, quantization and health, so a provider match says that an alternative exists, not that it is the top-ranked route. The detail table is the place to compare those alternatives.

Typical: Filter to discover compatible providers, then set routing priority explicitly.
Source: OpenRouter official providers and model-endpoints APIs, checked 2026-11-26.

### bistro.openrouter-zdr-filter

Zero-data-retention filtering distinguishes models with at least one endpoint listed by OpenRouter as ZDR from models with no such listing. It uses the exact model identifier, including a `:free` suffix, so a paid base model's ZDR endpoint is never silently attributed to its free variant. Partial means some advertised endpoints are listed and others are not.

This is a discovery filter, not an enforcement guarantee. Account rules, safety-retention exceptions and provider behavior still apply. For a request that must be ZDR, also enable the routing requirement and read the provider's policy. A model absent from the ZDR list is labelled **not listed**, rather than declared to retain data.

Typical: Use Has zero retention for discovery and the routing ZDR switch for requests.
Source: OpenRouter official ZDR endpoint documentation, checked 2026-11-26.

### bistro.openrouter-endpoint-metrics

Endpoint uptime, TTFT and throughput are recent operational measurements. Uptime is a percentage over the stated window; TTFT is time to first token in milliseconds; throughput is generated tokens per second. The table shows the 30-minute fields returned by OpenRouter. The minimum filters keep a model when at least one active endpoint meets the threshold.

These readings vary with workload, region, queueing and provider capacity. They are useful for eliminating clearly unsuitable endpoints or choosing a starting route, but they do not predict a guaranteed speed for a particular prompt. An unavailable measurement stays blank and does not pass a minimum filter. Compare several endpoints and re-check before a latency-critical run.

Typical: Set a modest floor to remove poor endpoints, not a tight service-level guarantee.
Source: OpenRouter official endpoint fields, checked 2026-11-26.

### bistro.openrouter-model-page

The model page combines the catalog description and architecture with token/request pricing, context and output limits, supported parameters, and one row per provider endpoint. It is the evidence needed to choose a model for a particular job rather than relying on its name. Endpoint rows include quantization, ZDR context, uptime, TTFT, throughput and implicit-cache support when OpenRouter reports them.

Prices are normalized to dollars per million tokens for comparison, while request/media units remain labelled by their own key. A dash means the API did not publish a usable value; it is not zero. Actions are capability-gated, so an embeddings-only model does not offer Chat and a text model does not offer image output merely because it has a vision tower.

Typical: Inspect limits and the intended endpoint before using an action.
Source: OpenRouter official model and endpoint schemas, checked 2026-11-26.

### bistro.openrouter-model-actions

Model actions route the selected identifier through the app's existing selection and execution paths. **Chat** registers and loads the model in BISTRO. **Decisions** fills the existing Scored Decisions request with the OpenRouter backend. **Embeddings** opens the embedding workbench and can select the same model for Retrieval or Course vectors. An action appears only when the catalog advertises the matching route or capability.

Selecting an API model does not download weights. It may replace the active local inference model, while API embeddings preserve the chat model because they need no local representation weights. Tool, privacy and cost settings still apply to the request; choosing a capable model does not grant tools or override routing policy.

Typical: Choose the task action, then inspect the destination panel before running.
Source: OpenRouter official endpoint/capability fields and the app's shared model-selection path.

### bistro.openrouter-pin

Pin adds a model to the Free Models view, which is a saved explorer view rather than a second hard-coded catalog. Every free chat model appears there automatically; a paid model appears only after an explicit pin and keeps its Paid label. Unpin removes only that explicit bookmark and never hides an automatically included free model.

Pins are stored as model identifiers in local settings and do not alter OpenRouter's account, price or free-tier status. Use a pin for a frequently used paid model or a non-default free route that should remain easy to reach. Review pins when the catalog changes; a removed or renamed upstream model may no longer resolve.

Typical: Pin models used often, not every model in a broad catalog.
Source: App settings key `openrouter_pinned`; OpenRouter model identifiers.

### bistro.openrouter-account

The account readout comes from OpenRouter's `/api/v1/key` metadata endpoint. It shows credit usage and remainder, daily/weekly/monthly usage, account tier, and the documented daily free-model request counter. Values are the API's current report, not a locally invented decrement; after a response, the app rereads the endpoint because the provider counter can lag briefly.

A credit remainder is not the same as the number of free requests. The free counter applies to eligible free models and has its own used/limit/remaining values. If the quota read fails transiently, the app hides stale counts rather than presenting them as current; authentication failures mark the key unverified. OpenRouter's legacy `rate_limit` field is deprecated and may be uninformative, so the daily counter is the actionable request-budget readout.

Typical: Check both credit remainder and free requests before a long batch.
Source: OpenRouter official current-key API, checked 2026-11-26.

### bistro.openrouter-routing

Routing preferences are real request controls saved with the OpenRouter connection. They map to the provider preference object and optional model fallback list sent with generation and embedding calls. Saving them changes future requests; it does not rerun or rewrite earlier calls. Provider preferences affect endpoint choice, while model fallbacks can switch to another model after an error.

Use the narrowest policy that meets the task. Requiring ZDR or denying data collection can remove otherwise fast providers; disabling provider fallbacks makes failures visible instead of silently trying another endpoint. Model fallbacks can change the actual model used and therefore the billed price and output behavior. The generation receipt names the model and provider that actually served the call.

Typical: Keep automatic balancing unless privacy, provider or cost constraints require a fixed policy.
Source: OpenRouter official provider-selection and model-fallback guides, checked 2026-11-26.

### bistro.openrouter-routing-order

Provider priority is an ordered list of provider or endpoint slugs. OpenRouter tries the listed choices in order; a provider suffix can select a specific service variant. An empty list leaves provider choice to OpenRouter's balancing. Reordering the list changes priority, not the model's weights or the prompt.

Order takes precedence over endpoint sorting. Keep the list short and use providers whose endpoints actually appear on the model page. If none of the ordered providers can serve the request, behavior depends on the fallback switch and account policy; inspect the resulting error rather than assuming a different provider was used.

Typical: Empty for general use; list one or two approved providers for a constrained job.
Source: OpenRouter official provider-selection guide (`provider.order`), checked 2026-11-26.

### bistro.openrouter-routing-fallbacks

Provider fallbacks allow OpenRouter to try another eligible endpoint when the primary route fails, is rate limited or cannot satisfy the request. Turning it off makes the primary/top-ranked provider the only ordinary choice. This is separate from **model fallbacks**, which can change the model itself.

Fallbacks improve availability but make the serving provider less predictable. For reproducibility or a provider-specific evaluation, disable them and retain the generation receipt. For an interactive chat where availability matters more than a fixed host, leaving them on is usually the better trade-off. A fallback does not waive ZDR, data-collection or account restrictions.

Typical: On for interactive work; off when the exact provider is part of the experiment.
Source: OpenRouter official provider-selection guide (`allow_fallbacks`), checked 2026-11-26.

### bistro.openrouter-routing-privacy

The ZDR switch asks OpenRouter to restrict inference to eligible zero-data-retention endpoints, subject to account and safety-retention rules. The data-collection switch denies providers that collect or train on submitted data. They solve different problems: collection policy is not a retention guarantee, and ZDR is not a promise that no provider processes the prompt.

Enable ZDR for a request that requires no prompt retention and deny collection when training use is forbidden. Both can reduce the provider set and increase latency or failures. Read the provider policy and the account's guardrail settings; a catalog badge alone is not authorization to send sensitive material.

Typical: Off for public data; enable the required controls before sending sensitive content.
Source: OpenRouter official ZDR and provider-logging documentation, checked 2026-11-26.

### bistro.openrouter-routing-sort

Endpoint sort chooses the main preference OpenRouter uses when several eligible providers can serve the model. **Automatic** keeps OpenRouter's default balancing across price, throughput, TTFT, reliability and tool-call quality. Price, latency and throughput each make one dimension primary. Provider order, when present, takes precedence.

A price-first route can be slower, while a throughput-first route can cost more. TTFT measures the wait to the first token, not total generation time. Use the model page's endpoint table to see whether the preferred dimension differs enough to matter, and use a generation receipt to learn which route actually ran.

Typical: Automatic for mixed workloads; choose one dimension for a measured, single-objective job.
Source: OpenRouter official provider-selection guide (`provider.sort`), checked 2026-11-26.

### bistro.openrouter-model-fallbacks

Model fallbacks list other OpenRouter model identifiers to try after an error. Unlike provider fallbacks, they can change the model family, parameter count, context, price and output format. The response and generation receipt identify the model that actually served the request. Keep fallbacks compatible with the task's modalities, tools and structured-output needs.

Use a close alternative with similar behavior when availability is the goal. Avoid a fallback that silently drops a required capability; if the workflow depends on a strict schema or a specific context length, verify the fallback explicitly. The list is stored locally and sent as OpenRouter's `models` request field.

Typical: One or two compatible alternatives; none when exact model identity is required.
Source: OpenRouter official model-fallback guide, checked 2026-11-26.

### bistro.openrouter-generations

Recent generations are public receipts from completed OpenRouter calls: model, provider, cost, latency, prompt/completion tokens, reasoning tokens and cached tokens. The app keeps a bounded local list and can also look up a generation by id. The activity link opens OpenRouter's record; no prompt or completion text is downloaded into this list.

Billing can arrive after the streamed response, so the app performs the documented generation lookup when an id is available. A missing value means the receipt did not provide it yet. Use these records to compare actual provider and cost with the routing policy, especially after fallbacks or a model change.

Typical: Review after paid batches and whenever a fallback may have changed the model.
Source: OpenRouter official generation-metadata API, checked 2026-11-26.

### bistro.openrouter-generation-lookup

Generation lookup asks OpenRouter for the receipt associated with one `gen-…` identifier. The identifier is public metadata, not an API key. It returns the serving model/provider, total cost, latency, finish reason and token accounting, including separate reasoning, cached and image-token fields where reported.

Use the id from a chat turn's receipt link or from the recent list. Lookup does not retrieve the prompt or completion; OpenRouter exposes stored content through a separate endpoint, which this view does not call. A receipt may be unavailable immediately after a response, so retry later rather than treating missing data as zero cost.

Typical: Paste the generation id from the turn readout or recent list.
Source: OpenRouter official generation-metadata API, checked 2026-11-26.

### bistro.openrouter-turn-receipt

The turn receipt links a chat response to OpenRouter's generation metadata. Alongside the app's normal token and speed readout it can show the actual provider, cost, reasoning-token count and cached-token count. This distinguishes what was requested from what was served after provider or model fallback.

Reasoning tokens are part of completion usage on supporting models. Cached tokens are prompt tokens served from a provider cache and may have different pricing. A missing count is unknown, not zero. Follow the link for the full receipt, including finish reason and upstream timing; the compact chat line is only a summary.

Typical: Inspect when cost, caching or provider identity matters; otherwise use it as an audit link.
Source: OpenRouter official generation and chat-usage fields, checked 2026-11-26.

### bistro.openrouter-embeddings

The embedding workbench sends non-empty text lines to the selected OpenRouter embedding model. It reports vector count, width and provider token usage without printing raw vectors into the page. The same provider client powers Retrieval, Course vectors and `/v1/embeddings`, so a model selected here is not a separate embedding implementation.

Embedding models map text into a vector space. Cosine similarity is meaningful only between vectors produced by the same model and compatible settings. Keep the model identifier with every index, and rebuild when the model, provider, pooling or requested dimensions change. A cheap or fast embedding model is not automatically a good retriever; compare ranking on representative questions.

Typical: Use a small fixed probe set before indexing a large collection.
Source: OpenRouter official embeddings API, checked 2026-11-26.

### bistro.openrouter-embedding-batch

Batch size controls how many texts are placed in one embeddings request. Larger batches reduce request overhead but increase the chance that a single provider failure wastes more work; smaller batches cost more round trips. The workbench processes batches in order and reports real token usage from each response.

Start with a moderate size and adjust from observed latency and provider limits. The API returns one vector per input in order, and the app checks that count before accepting the batch. Batching does not change the model's pooling or vector dimensions, but provider-side tokenization and truncation can still affect long texts.

Typical: `8` as a starting point; lower it for long documents or an unreliable route.
Source: OpenRouter official embeddings request/response contract, checked 2026-11-26.

### bistro.openrouter-embedding-dimensions

Requested dimensions ask an embedding endpoint to return a shorter vector when it supports Matryoshka-style dimension selection. A blank value uses the model's default width. The response width is authoritative and is shown in the readout; the app never assumes that a requested width was honored.

Shorter vectors reduce index storage and cosine-scan cost, but can lose retrieval information. Compare nearest-neighbor ranking at the default and requested widths on a fixed probe set before using a reduced width. Vectors of different widths must not share an index, and renormalization after truncation is required before cosine similarity.

Typical: Keep the model default until a smaller width passes a ranking check.
Source: OpenRouter official embeddings `dimensions` field, checked 2026-11-26.

### bistro.openrouter-embedding-results

The result readout summarizes the completed embedding batch: number of vectors, actual dimensions and prompt-token usage. Raw vectors are intentionally not rendered as a JSON dump. They remain available to the retrieval and Course indexing paths, which store normalized float32 vectors with their model provenance.

A successful count is a wiring check, not a quality result. Verify cosine agreement and neighbor ranking against a local reference on fixed texts before trusting the model for retrieval. Token usage and latency are also useful when comparing hosted embedding models with a local model's throughput and memory cost.

Typical: Check count and width first, then run the fixed ranking probe.
Source: App representation engine and OpenRouter embeddings usage fields.

### bistro.openrouter-decision-samples

Structured samples controls how many independent schema-valid answers are requested when a decision endpoint does not provide covered option logprobs. One sample returns only the validated label. More than one sample records the frequency of each label as an empirical probability distribution, which can then enter the same temperature/ECE calibration path as local score vectors.

These frequencies measure repeatability at the provider's sampling temperature; they are not the model's exact token probabilities. A small sample count gives coarse, unstable confidence, and repeated calls cost more time and credit. Use covered logprobs when available, then increase samples only when an empirical calibration is needed and the labels are stable enough to interpret.

Typical: `1` for a single validated decision; `8–20` for an empirical distribution check.
Source: OpenRouter structured-output and logprob APIs; app `decisions.py`.

### bistro.openrouter-embedding-use

Use in Retrieval / Courses selects the hosted model in the existing embedding controls rather than creating another index format. Retrieval and Course vectors call the same representation engine, which batches requests, normalizes rows and records provider/model provenance. Their Apply/Save action commits the displayed setting.

The API path does not unload the active chat model because it loads no local weights. Switching back to a local embedding model follows the existing one-model lifecycle and releases the API binding. Existing indexes retain their original model and dimensions; rebuild them when changing embedding spaces.

Typical: Select the model, apply the destination panel's settings, then rebuild or create its index.
Source: App `representations.Engine`, Retrieval and Course vector call paths.

### bistro.deck-model

Shows the selected checkpoint and what Bistro can read from its files.

Parameters approximate the amount of learned state. Layers are the repeated compute blocks. Vocabulary counts the tokenizer’s symbols. Context is the checkpoint’s advertised limit. The fit readout accounts for the smaller budget the current setup may be able to hold. Checkpoint bytes describe what the files occupy. A conversion, memory mapping or different load format changes the working footprint.

### bistro.deck-capabilities

Flags the input types and response features identified for this checkpoint.

These flags come from model metadata, configuration and the tokenizer’s conversation template. Image and audio inputs also need a runtime that can encode them. A tool-capable template formats calls, while the tools themselves must be supplied by the chat setup. For reasoning models, keep enough generation room for both the reasoning trace and the answer.

### bistro.deck-card

Shows sampling and length values read from the checkpoint’s files.

Model authors often set temperature, truncation and output length for a particular training setup. Bistro can use those numbers as a starting point. Low temperature favors the highest-scoring continuations. Higher values keep more alternatives in play. When reproducing a run, record both the card defaults and the values actually applied in BISTRO.

### bistro.deck-fold

Collapse the setup deck and return to the work area.

Setup or Escape closes this panel. Weight, cache and speed choices stay with the checkpoint when you reopen it. The backend remains selected across checkpoints. Use Load in the deck or Load model in the Menu to apply the saved setup to the model in memory.

Typical: Fold the deck while you work in chat. Reopen it to review the next load before changing formats.
Source: The launch deck and saved model preferences.

### bistro.deck-downloads

Choose the disk for new source checkpoint downloads.

The library can open model files on either disk. During a first load, the loader verifies files against the repository manifest and retains the download according to your library settings. Internal storage is useful for models you load repeatedly or stream from disk. External storage frees internal space. Its connection sets the read limit. A 1.6 GB checkpoint, such as the stored Spark shown in the setup review, needs room for the staged files and any independent conversion.

#### internal

Store new downloads on the internal disk. Use this if loading or reading weights is limited by a slower external connection.

#### external

Store new downloads on the selected external disk. Use this for a larger library or when internal space is tight. Availability follows the connected volume.

### bistro.deck-quantized

Choose where Bistro writes reusable weight conversions.

Converting can briefly require space for both the input and the output. The saved copy is indexed by source revision and precision, so matching subsequent loads can reuse the conversion. Some formats are prepared at each load instead. Keep frequently used copies on the faster disk when weight reads dominate startup or decoding.

#### internal

Use internal storage for converted checkpoints you expect to open often.

#### external

Use external storage when capacity matters more than first-read latency.

### bistro.deck-weights

Choose the on-disk representation or change how many bits the model uses for its weights.

Weight precision affects disk size, the bytes read in a forward pass and the model’s token probabilities. Smaller formats help most when weight bandwidth or memory is the bottleneck. Scale metadata, unconverted tensors and kernel compatibility make simple bit ratios approximate. In Bistro’s Qwen3-1.7B two-core test, Q4_K_M reached 13.2 tok/s against 5.9 at f16 on llama.cpp. The same comparison cannot predict speed on a different runtime. The setup review’s Zarya weight-only estimate was 1.4 GB in 4-bit group 64 against a 3.2 GB stored checkpoint. Review token-probability drift and task results beside size and speed.

#### Stored

Keep the weight representation supplied by the checkpoint. Start here for a reference run or a checkpoint already packed for the selected runtime.

#### Float

Use floating-point weights. FP32 uses four bytes per parameter. FP16 and BF16 use two. BF16 has more exponent range, while FP16 represents nearby numbers more finely. Compare speed on the selected compute path because arithmetic support and weight bandwidth vary.

#### MLX affine

Pack weights as low-bit integers with a scale and offset for each group. Four-bit group 64 is a compact starting point. Try six or eight bits if small differences in token probabilities matter.

#### Dynamic

Select precisions during calibration from the block’s measured effect on token probabilities. This takes extra setup and is most useful when saving a copy you plan to reuse. Check the result on prompts beyond the calibration text.

#### MLX mixed

Use a preset with more bits on selected projections and fewer elsewhere. Pick it when uniform low-bit loading fits but quality on sensitive layers drifts. Compare against the same average footprint rather than against bit labels alone.

#### MLX floating formats

Use a compact floating representation. FP4 and FP8 encode magnitude differently from affine integers and use block scales. Hardware and kernel support determine whether the smaller weights also improve speed. Start with FP8 when a compatible checkpoint is available and preserving more range is important.

#### Weight-only

Pack weights while keeping activations in the runtime’s chosen precision. This reduces weight traffic and often helps single-stream decode. Exact speed depends on whether a compatible packed kernel can consume the format directly.

#### GGUF

Use a checkpoint already stored in a llama.cpp format. Check which file and preset you chose. Two four-bit variants can use different mixes across projections, which affects footprint and quality.

#### Custom

Choose one format per checkpoint part. Keep sensitive parts finer while compressing the blocks accounting for most of the weight footprint. Compare task outputs and the memory estimate against a uniform recipe.

### bistro.deck-weight-bits

Set how many code bits represent each weight in the affine format.

Lower widths shrink weight traffic and can make a previously oversized model fit. Each group still carries scale metadata and some tensors may stay at higher precision. Try four bits for a compact starting point, six or eight when rare tokens or numerical fidelity matter, and two or three only after task checks on the exact model and runtime.

### bistro.deck-weight-group

Set how many weights share a scale and offset.

Group 32 follows local weight ranges more closely. Group 128 uses fewer scale records but gives outliers more influence over their neighbors. With two 16-bit group parameters, a four-bit format costs about 5, 4.5 or 4.25 bits per represented value at groups 32, 64 or 128 before other tensors. Group 64 is a practical first comparison.

### bistro.deck-weight-experts

Choose a format for the routed feed-forward experts.

A mixture-of-experts model keeps many banks of weights but reads only the routed experts for each token. Smaller formats can reduce disk and resident memory substantially. Decode gains depend on which experts are resident and how much data each step reads. Keep a finer reference to check prompts that route to seldom used experts.

### bistro.deck-weight-output

Choose how to store the projection from the final hidden state to vocabulary logits.

This matrix can be large on a checkpoint with a broad vocabulary. Coarse packing may move close token scores enough to change spelling, punctuation or less common words. Keep it stored or use a finer setting when precise token rankings matter. Compare its saving against the larger feed-forward group.

### bistro.deck-weight-embeddings

Choose how to store the embedding tables used at individual layers.

Per-layer embeddings can account for a large share of the checkpoint even when only a few rows are read for each token. Packing them saves capacity, while a dense matrix kernel may see little speed change. Test rare tokens, multilingual prompts and exact copying before lowering them aggressively.

### bistro.deck-weight-modal

Choose the format for the image or audio side of a multimodal checkpoint.

These tensors turn media into features for the language model. Compressing them frees space and may help media prefill if the runtime consumes the packed weights directly. Text-only prompts rarely measure that gain or the quality cost. Compare the same images or clips, with the same preprocessing and prompt.

### bistro.deck-attention

Choose the implementation that computes attention over the current query and its cached history.

Eager attention expresses the steps separately. SDPA lets the runtime choose a suitable implementation of scaled dot-product attention. Fused attention can lower intermediate memory traffic, especially during long prefill. Each applies the same underlying operation on a supported model, though rounding, masking, layout and integration details can change outputs. A checkpoint with custom masks or unusual cache state may work best on Eager. A 2,048-token CPU probe on Bistro’s tiny Llama test took 9 ms with SDPA and 52 ms with Eager. On a Colab T4 (15 GB, vLLM, `Qwen/Qwen3-8B-AWQ`, FP16 KV, decode graphs, batch 8, four-token prompt lookup, greedy, thinking off), prebuilt FATuring and Triton ran within 1–2% at short-to-medium length where AWQ weight reads dominate (36.3 vs 35.7 tok/s on 59-token prose, 133.1 vs 131.8 tok/s on a 175-token repeat edit, and 2.76 vs 2.78 s TTFT on a 1,828-token prompt), while FATuring skipped Triton’s cold attention JIT warmup (105 s vs 182 s engine start). Compare full-model prefill and decode on your own setup before changing its attention path.

#### auto

Let Bistro test supported implementations on the loaded checkpoint and keep an aligned choice. On a Colab T4 vLLM run, Auto selects the prebuilt FATuring FlashAttention-2 wheel when compatible and falls back to Triton otherwise. The kernel measurement policy uses mean KL up to 0.08 and a worst row up to 0.12 as its distribution checks.

#### faturing

Use the prebuilt Turing FlashAttention-2 kernel (`FATuring`) for SM75 GPUs such as the Colab T4. In our T4 `Qwen/Qwen3-8B-AWQ` single-factor check (vLLM, FP16 KV, decode graphs, batch 8, four-token lookup, greedy), it matched or slightly edged Triton on decode (36.3 vs 35.7 tok/s prose; 133.1 vs 131.8 tok/s repeat) while starting 78 s faster by avoiding cold Triton attention JIT compilation.

#### triton

Use vLLM’s Triton attention backend. Useful as a portable CUDA fallback or reference against FATuring on T4, and required for FP8 KV caches on SM89+ GPUs such as the L4. On a cold cache, first-load Triton kernel warmup adds startup time before the first reply.

#### sdpa

Use scaled dot-product attention through the runtime’s dispatch. Try this on ordinary causal attention with supported masks and compatible cache types.

#### eager

Use the checkpoint’s explicit operations. Use this for compatibility and as a reference when comparing a fused path or diagnosing a mask.

#### bistro

Use Bistro’s attention path where the chosen model and cache expose it. Check Performance breakdown and compare the same prompt against Eager or SDPA.

### bistro.deck-cuda-graphs

Records the GPU work of one decoding step once, then replays the recording on every later step.

Without graphs, each generated token makes the CPU launch hundreds of small GPU kernels one by one. On a single chat, that launch overhead can take as long as the arithmetic itself. A CUDA graph captures the whole sequence of launches at load time, for each batch size the engine expects, and replays it with one call. Capture adds a few seconds to the load and a little GPU memory; on a Colab T4 (15 GB, vLLM, `Qwen/Qwen3-8B-AWQ`, FP16 KV, FATuring, batch 8, four-token prompt lookup, greedy, thinking off), capturing four decode sizes took 2 s and 0.04 GB and lifted decode from 13.3 to 36.3 tok/s on 59-token prose, from 48.3 to 133.1 tok/s on a 175-token repeat edit, and from 14.8 to 24.8 tok/s after a 1,828-token prompt (prefill TTFT stayed flat at 2.74 vs 2.76 s because decode graphs do not cover prefill). Applies to CUDA machines: a Colab or other Compute GPU, or a local NVIDIA card. Apple GPUs do not use it.

Typical: Decode graphs for chat; Off only to diagnose a model that misbehaves under capture.
Source: NVIDIA CUDA Programming Guide, "CUDA Graphs"; vLLM compilation config (`cudagraph_mode`).

#### auto

Capture the decoding steps (vLLM's `FULL_DECODE_ONLY`). Prefill, which processes the whole prompt at once and varies in shape, runs without a graph. This is the usual choice for chat and agents, where most of the time goes to decoding token by token.

#### full

Capture decoding whole and prefill in pieces (`FULL_AND_PIECEWISE`). Covers more of the work, so long prompts and many short requests gain too, at the cost of a longer capture during load and more graph memory.

#### off

Launch every kernel directly (eager). Slowest per token, but each step runs exactly as the model's code describes it, which makes this the reference when a captured run looks wrong.

### bistro.deck-max-batch

How many requests the engine serves at once, and the batch sizes its CUDA graphs are captured for.

One chat uses a batch of one. A larger batch lets several conversations, agent branches or API calls decode together, sharing each read of the weights, so the total tokens per second across requests rises while each request's own speed stays close to what it would get alone. Each slot reserves room in the KV cache, and graphs are captured for 1, 2, 4, 8 and so on up to this number, so a larger value costs a little memory and load time. On a Colab T4 (15 GB, vLLM, `Qwen/Qwen3-8B-AWQ`, FP16 KV, FATuring, decode graphs, four-token prompt lookup, greedy, thinking off), comparing batch 8 against batch 4 left single-stream rates within noise (36.3 vs 35.4 tok/s on 59-token prose, 133.1 vs 131.1 tok/s on a 175-token repeat edit, and 2.76 vs 2.80 s TTFT on a 1,828-token prompt) while keeping room for up to eight parallel slots with 2 s and 0.04 GB of graph capture. Applies to CUDA machines.

Typical: 8 for one person with agents or parallel tools; 1–2 when GPU memory is tight; 16–32 when serving many API clients from a large GPU.
Source: vLLM engine arguments (`max_num_seqs`, `cudagraph_capture_sizes`).

### bistro.deck-fused-attention

Metal Flash Attention groups attention work so fewer intermediate values go back to memory.

The optional candidate is checked in isolation against the loaded model’s reference token probabilities and runtime hooks. It can help most when a long prompt spends much of prefill on attention. Repeated single-token decode may be limited by weight or cache bandwidth instead. A failed isolation check leaves the working implementation in place. If selected, compare warmed prefill and decode separately. The chooser uses mean KL 0.08 and worst row 0.12 as its numerical checks, then compares paired full-request timings.

### bistro.deck-performance

Compare measured timings and estimates for the selected execution path.

Prefill processes the prompt. Decode emits new tokens. Verification checks a drafted block. A roofline estimates the best rate implied by a resource limit such as memory traffic. A timed full request includes dispatch and storage waits as well. Read the paired interval as well as the median. The chooser checks after 9, 12 and 15 pairs, and can keep Built-in when a candidate’s gain is within timing noise or an output comparison fails.

### bistro.deck-compute

Choose a compute session for loading and running the checkpoint.

Remote execution keeps the weights and cache on that session and returns the result to Bistro. First use can spend time preparing the worker and downloading the model. Consider available memory, startup and transfer time as well as steady decode. The resolved engine and kernel appear in the load receipt.

### bistro.deck-cache-growth

Shows how much new attention state accumulates per 1,024 tokens.

Each token adds keys and values for layers that keep its position. Wider cache formats and more key-value heads raise the cost. Sliding-window layers stop growing after their window fills. The two halves can grow at different rates with asymmetric precision. The setup review showed about 8 MB per 1K for Spark and 112 MB per 1K for Zarya under their respective displayed policies.

### bistro.deck-cache-policy

Shows when exact state is compressed, moved to another tier or rotated out.

The engine fits the live attention cache beside weights and runtime memory. Exact values can remain in RAM until the planned conversion point. A supported disk tier retains older blocks at the cost of read traffic. A rotating window instead releases positions outside its retained window. Prompt-prefix reuse is a separate store for matching future prompts and can save prefill, even across sessions when a compatible entry remains on disk.

### bistro.deck-cache-projection

Estimates live cache memory, disk use and decode speed at several transcript lengths.

The projection combines the architecture’s cache layout with the requested format, context and storage policy. Decode estimates use the expected bytes moved when reading historical state. They are sensitive to sharing, disk speed and which layers use a sliding window. For comparison, Bistro’s 4K Qwen2.5-0.5B cache check measured 147 tok/s exact and 115 tok/s with K8/V8.

### bistro.deck-adapter

Add an adapter trained for this checkpoint using its repository ID or local folder.

A LoRA adapter adds low-rank updates alongside the frozen weights. Rank, scale and target modules describe how much of the model it can change. Two adapters can combine useful effects if they share a base and a compatible target layout. Their objectives can also interfere. Start with one at its trained strength and compare the same prompt with the base. The type readout comes from the adapter’s configuration.

### bistro.deck-adapter-weight

Scale how strongly this adapter changes the checkpoint.

For LoRA, the runtime scales the learned low-rank update before adding it to the base projection. Weight 1 uses the trained strength, 0 leaves the base projection unchanged, and negative values reverse the update. The second slot starts at 0.5. Changing a weight scales a learned adjustment, so generated text can respond nonlinearly. Compare a short sweep on the same prompts.

### bistro.deck-adapter-merge

Fold compatible adapter updates into the model’s weights.

A merged LoRA can run without the extra update operations at every projection. Merging needs room for the resulting weights and can require a fresh conversion for packed formats. Keep adapters attached separately while comparing weights or mixing. Merge when you have settled on a fixed combination and the selected runtime supports it.

### bistro.deck-fit

Compare the setup’s weight, cache and runtime needs with available memory.

The bar includes memory already in use, weights, initial cache, runtime overhead and the reserve for the rest of the system. The cache changes as the transcript grows. The planner compares that growth with the selected context and storage route. The immediate estimate marks more than 85% of usable room as tight. A setup that streams weights or cache can fit in memory with slower decode. The review’s Zarya example planned about 5.4 GB at 32,768 tokens, although its 4-bit weights alone were about 1.4 GB.

### bistro.deck-adjustments

Shows differences between your choices and the setup the engine can run.

An alternative precision or fallback can follow from checkpoint compatibility, cache geometry, or available memory. Compare this message with the effective kernel and weight format in the load receipt before recording a benchmark. A memory or compatibility change can alter both first-use time and steady decode.

### bistro.deck-load

Load the checkpoint with the current setup.

Bistro resolves the source, reuses or downloads the files, and converts them when needed. It places weights, applies runtime settings and reports the result when ready. A matching converted copy can skip conversion. Time each stage separately when deciding whether keeping an extra copy saves enough work.

### bistro.deck-load-progress

Shows observed stages, their elapsed time and any reported work counts.

Download counts come from the file transfer and verified manifest. Weight and conversion counts come from the active loader. A stage with no known total shows elapsed time and any observed count. Ready follows runtime setup and the resulting load receipt. Failed stages keep the engine’s reason in view.

### bistro.deck-load-dismiss

Hide this progress panel.

The load continues and the Activity log retains its events. A later load opens its own progress panel.

### bistro.deck-publish

Upload a complete checkpoint folder to a Hub repository you can write to.

Pick a repository name and visibility. Bistro checks for configuration and weight files, stages them, and commits them to the selected repository. Large transfers depend on connection speed and reusable upstream blobs. Review the chosen folder and visibility before clicking Upload.

### bistro.deck-publish-private

Choose who can access a newly created Hub repository.

Keep Private checked while testing a checkpoint or sharing it only with authorized collaborators. Uncheck it to create a public repository. An existing repository keeps its own visibility settings.

### bistro.quant-affine

Integer weights with one scale and one bias for each small group along the input dimension.

Affine quantization maps a float weight to a small signed integer, then reconstructs it as $w \approx s\,q + b$ with a scale $s$ and a bias $b$ shared by a group of consecutive values. The group is what makes it work: one scale for a whole row would be dominated by its largest value, while groups of 32 to 128 values follow the local range. Smaller groups are more faithful because each scale sees fewer values, and they cost more metadata: with 16-bit scale and bias, each weight carries an extra $32/g$ bits, so a 4-bit format at group 64 really costs 4.5 bits per weight and at group 32 costs 5. The format only covers a matrix whose input width is divisible by the group; the other matrices stay in float, which is why a group of 128 can look larger than group 64 on a model with a hidden width of 576.

The kernel matters as much as the width. MLX's affine matmul reads packed int4/int8 codes directly on the Metal GPU, which is why it is the fastest general format on Apple silicon. 8-bit is close to lossless and still decodes quickly; 6-bit is the usual quality-first compromise; 4-bit is the default for a reason; 3-bit and below need a quality check on your own text. On SmolLM2-135M with MLX, 4-bit group 64 measured a KL of 0.396 nats per token against the float model, 6-bit 0.020 and 8-bit 0.004; group 32 improved the 4-bit KL to 0.183 for 84 MB against 76 MB, and group 128 kept many matrices at float because the hidden width did not divide.

Typical: Start at 4-bit group 64; move to 6-bit or 8-bit when a small model must stay coherent, and to group 32 only when the extra scales fit.
Source: MLX `mx.quantize`; mlx-lm affine linear; Bistro measurements on SmolLM2-135M (2026-11-26).

### bistro.quant-mxfp

Microscaling float formats: a shared exponent for each small block and a very short mantissa.

MXFP4 stores each value as a 4-bit mantissa with one 8-bit power-of-two exponent shared by a block of 32. MXFP8 does the same at 8 bits. A shared exponent handles a block whose values span a wide range better than an affine scale, because the scale does not need to cover the largest value; the trade is that all values in the block lose precision together. MLX has fused Metal kernels for both, so they are not a compatibility compromise: they are an alternative rounding rule at the same width. MXFP4 costs about 4.25 bits per weight including its exponent; MXFP8 about 8.25.

On SmolLM2-135M, MXFP4 measured a KL of 0.944 at 71.5 MB while affine 4-bit group 64 measured 0.396 at 75.7 MB; MXFP8 measured 0.027 at 139 MB. The MXFP4 result is a reminder that a format's average error depends on the checkpoint's outliers, not only on its bit count, so compare the two on the model you intend to keep. MXFP8 is a good near-lossless choice when a 4-bit format is visibly damaging a small model.

Typical: MXFP8 for near-lossless work, MXFP4 for the smallest 4-bit copy; check the model's own KL before preferring MXFP4 over affine 4-bit.
Source: OCP Microscaling Formats; MLX `mx.quantize` (`mxfp4`, `mxfp8`); Bistro measurements on SmolLM2-135M (2026-11-26).

### bistro.quant-nvfp4

Four-bit float with 16-value blocks, an FP8 block scale and one global scale.

NVFP4 sits between MXFP4 and affine int4: its blocks are twice as fine as MXFP4 (16 values instead of 32), and its block scale is a small float rather than a power of two. That lets it follow a local range more closely, at the cost of one scale byte per 16 values, about 4.5 bits per weight. MLX has a fused kernel for it, so it decodes like the affine formats.

On SmolLM2-135M, NVFP4 measured a KL of 0.292 at 75.7 MB, between affine 4-bit group 64 (0.396) and group 32 (0.183). It is a sensible first try when a model has rare large weights that affine quantization rounds badly, and it keeps a wider exponent range than plain int4.

Typical: A 4-bit alternative to affine when affine 4-bit shows outliers; compare the two on the same prompt.
Source: NVIDIA NVFP4 format; MLX `mx.quantize` (`nvfp4`); Bistro measurements on SmolLM2-135M (2026-11-26).

### bistro.quant-mixed

One recipe that gives the sensitive layers and projections more bits and the rest fewer.

A mixed recipe is a per-module rule, not one width. mlx-lm's builder follows llama.cpp's Q4_K_M idea: the first and last transformer blocks and the value and down projections, which a change moves most, keep 6 bits; the rest use 4, 3 or 2. The result is a checkpoint whose `quantization` map names every module, so the loader does not re-derive the rule. The average width is lower than the high width and higher than the low one, and the file size follows the actual mix.

On SmolLM2-135M, mixed 4/6 measured a KL of 0.343 at 79.2 MB against 0.396 for uniform 4-bit at 75.7 MB; mixed 3/6 measured 0.991 at 64.1 MB, mixed 3/4 1.115 at 60.6 MB, and mixed 2/6 12.2 at 49.1 MB. The 4/6 recipe is the one to try first when a uniform 4-bit model loses too much; the 2/6 recipe is for fitting a tight budget and needs a task check.

Typical: `mixed_4_6` for a quality-first 4-bit copy; `mixed_3_6` when the model must be smaller and a few points of KL are acceptable.
Source: mlx-lm `mixed_quant_predicate_builder`; llama.cpp Q4_K_M recipe; Bistro measurements on SmolLM2-135M (2026-11-26).

### bistro.quant-dynamic

Widths chosen per block from the model's own next-token probabilities.

Dynamic quantization measures rather than guesses. It loads the float model, quantizes one block at a time at the low width, and records how much the model's next-token distribution moves on a small calibration set. Blocks are then raised to the high width in order of damage per weight until the bits-per-weight budget is spent. The kit's version measures the KL directly, so it needs one model in memory and no backward pass; mlx-lm's `dynamic_quant` uses a gradient-alignment proxy instead. The resulting `quantization` map is stored with the checkpoint, so a later load opens it without repeating the measurement.

On SmolLM2-135M, `dyn4` measured a KL of 0.270 at 79.3 MB and `dyn6` 0.014 at 112.9 MB; each took about six seconds to measure and quantize. The gain over uniform 4-bit (0.396) is real but smaller than on a larger model, because a 135M model has fewer blocks to reallocate and less redundancy.

Typical: `dyn4` when a uniform 4-bit model is close but not quite; `dyn6` when quality matters more than the last 20% of memory.
Source: Bistro `dyn_quant.py`; mlx-lm `dynamic_quant`; Bistro measurements on SmolLM2-135M (2026-11-26).

### bistro.quant-gptq

Calibrated rounding that compensates each layer's error in the columns still to be quantized.

GPTQ computes a Hessian of the layer's output with respect to its weights on calibration text, then rounds one column at a time and updates the remaining columns to absorb the error. The result is still an affine group format at load and decode time; the calibration only chooses better codes. It needs a forward pass over the calibration text and a Hessian per layer, so it is a one-time conversion, not a per-load choice. The kit runs the installed mlx-lm implementation on the library's own calibration text (downloaded once, then cached) and stores the per-layer plan in the checkpoint.

On SmolLM2-135M, GPTQ 4-bit group 64 measured a KL of 0.219 at 82.8 MB against 0.396 for uniform 4-bit, and it took 48 seconds to calibrate. That is the useful comparison: GPTQ buys accuracy at the same width, not a smaller file. It is worth the wait when a 4-bit model is the only one that fits and you want the best 4-bit copy.

Typical: GPTQ 4-bit group 64 for a quality-first 4-bit conversion; group 32 if the extra scales fit and the model is small.
Source: mlx-lm `quant/gptq.py`; Frantar et al. 2022, GPTQ; Bistro measurements on SmolLM2-135M (2026-11-26).

### bistro.quant-awq

Activation-aware scaling that protects the channels a layer actually uses.

AWQ looks at the calibration activations and searches a per-channel input scale so that the salient channels keep their range before the weights are rounded. It then quantizes the scaled weights and folds the scale into the preceding normalization, which is why the output is a complete checkpoint rather than a drop-in weight swap. The search is small: a grid of candidate scales per layer, one forward pass over calibration text, no Hessian. It supports the architectures mlx-lm lists (Llama, Mistral, Qwen2/3, Gemma 3 and a few others); an unknown architecture is not offered.

On SmolLM2-135M, AWQ 4-bit group 64 measured a KL of 0.155 at 77.5 MB against 0.396 for uniform 4-bit, and it took 18 seconds. That was the best 4-bit result in the matrix, ahead of GPTQ 4-bit (0.219) and NVFP4 (0.292). It is the calibration to try first when a 4-bit model is the target and the architecture is supported.

Typical: AWQ 4-bit group 64 when the architecture is supported; compare its KL with GPTQ on the same prompt.
Source: mlx-lm `quant/awq.py`; Lin et al. 2023, AWQ; Bistro measurements on SmolLM2-135M (2026-11-26).

### bistro.quant-dwq

Keep the quantized weights and tune their scales against the float model's distribution.

Distilled Weight Quantization starts from a quantized student and a float teacher, feeds both the same calibration batches, and updates only the student's scales and biases to reduce the KL between their next-token distributions. The weights stay packed; the learnable parameters are a few percent of the model. It needs both models in memory, so the deck offers it only when the machine has room for two copies. The kit's run is deliberately short (a few steps on the library calibration text); a longer run helps a larger model more than a small one.

On SmolLM2-135M, DWQ 4-bit measured a KL of 0.404 at 75.7 MB, effectively the same as uniform 4-bit (0.396) after one short run. That is not a failure of the method so much as a limit of the test: a 135M model has little redundancy for the scales to recover. On a 1B+ model the same procedure is the one to try when a 4-bit checkpoint is close but its scales are visibly wrong.

Typical: DWQ 4-bit after a uniform or GPTQ 4-bit model is close; give it more steps and a larger calibration set on a larger model.
Source: mlx-lm `quant/dwq.py`; Lee et al. 2025; Bistro measurements on SmolLM2-135M (2026-11-26).

### bistro.quant-turbo

A rotated codebook for weights: small on disk, rebuilt into float weights when loaded.

This applies the same transform the KV path uses. Every row of a matrix is multiplied by a fixed Hadamard rotation and by deterministic signs, which spreads a few large values over all coordinates; the rotated row is then coded against the Lloyd–Max levels for a unit Gaussian at 2, 3 or 4 bits, with one scale per row. The saved folder stores the packed codes and the row scales, not the matrix. Loading decodes the rows once into the model's float dtype, so inference runs on the ordinary float kernels: speed and memory match the float model, and the saving is on disk. That is the honest trade; a fused rotated matmul would be needed to save RAM as well, and this build does not have one.

On SmolLM2-135M, TurboQuant 4-bit measured a KL of 0.182 (better than affine 4-bit at 0.396), a stored folder of 114 MB against 269 MB for the float weights, and a 0.2 s reload; decode ran at 167 tok/s against about 220 for the float model in the same harness. TurboQuant 3-bit measured 0.820 and 2-bit 5.36, so 4 bits is the usable width here. The matrix rows are padded to the next power of two for the transform; the padding is not stored.

Typical: TurboQuant 4-bit when disk is the constraint and RAM is not; keep the source until you have compared the decoded model on your own prompt.
Source: TurboQuant (Zandieh et al. 2025); Bistro `engine/kv_codebook.py`, `engine/mlx_cache.py` codec, `turbo_weight.py`; Bistro measurements on SmolLM2-135M (2026-11-26).

### bistro.quant-quanto

Optimum-Quanto's portable integer weights, with per-channel scales and a small kernel surface.

Quanto replaces each Linear with a module that stores int8 or int4 codes and per-channel scales. It is portable: the same checkpoint loads on CPU, CUDA and MPS, and the saved safetensors carry the codes rather than a framework-specific opaque layout. The trade is speed. On CPU, int8 and int4 have real kernels; on MPS, int8 dequantizes each call, and the 4-bit MPS extension does not build against this torch (it is compiled as C++17 and rejects `<bit>`), so the deck offers int8 there and leaves int4 to CPU and CUDA. The deck also shows PyTorch's own CPU formats separately: dynamic int8, weight-only int4 and the KleidiAI 4-bit scheme are faster than Quanto on this machine.

On SmolLM2-135M, Quanto INT8 measured a KL of 0.0035 at 42 tok/s on CPU and 69 tok/s on MPS. INT4 measured 0.272 at 11 tok/s on CPU. Its MPS path failed to build. Quanto INT8 on MPS is an option when you need smaller weights and the built-in INT4 path is unsuitable. On CPU, PyTorch's weight-only INT8 ran faster.

Typical: Try Quanto INT8 for a smaller MPS load when built-in INT4 is unsuitable. On CPU, start with weight-only INT8.
Source: huggingface/optimum-quanto; Bistro `engine/precision.py`, `bistro/engine.py`; measurement on SmolLM2-135M (2026-11-26).

### bistro.quant-bitsandbytes

NF4 and LLM.int8() from bitsandbytes: weights quantized as the checkpoint loads, with no calibration data.

NF4 stores 4-bit NormalFloat codes, spaced to match the bell-shaped spread of trained weights, with a quantized scale per block of 64 ("double quantization"). It is the format QLoRA trains on, so an adapter trained in ATELIER on an NF4 base meets the same weights here; the QLoRA paper reports NF4 fine-tuning matching 16-bit fine-tuning on its benchmarks. LLM.int8() keeps 8-bit weights and routes the few outlier feature columns through 16-bit arithmetic. Its paper reports no loss in perplexity or zero-shot accuracy up to 175B parameters, the scale where those outliers dominate.

How fast either runs depends on the kernel bitsandbytes has for the device and on the batch: single-sequence decoding reads every weight once per token, so a 4-bit kernel that dequantizes inside the matrix multiply moves a quarter of the bytes. The deck lists the schemes the installed bitsandbytes has a backend for on each device, and the app keeps the combination that runs best for the model and machine in use.

Typical: NF4 to fit a torch-only architecture in about a quarter of its 16-bit memory, or to match a QLoRA adapter's base; LLM.int8() for an 8-bit copy of a large model whose outliers break plain int8.
Source: Dettmers et al. 2023, QLoRA (NF4, double quantization); Dettmers et al. 2022, LLM.int8(); bitsandbytes-foundation/bitsandbytes.

### bistro.quant-torchao

torchao's weight-only int8 and int4 linears: PyTorch's own quantized tensor types.

torchao replaces each linear's weight with a quantized tensor subclass that dequantizes inside the matrix multiply. Int8 weight-only halves weight memory with very small error; int4 with groups of 128 quarters it. Combined with `torch.compile`, these are the kernels behind PyTorch's published gpt-fast and torchao figures for fast single-batch decoding on CUDA. Recent torchao releases route int4 through a separate kernel package (mslk), so int4 appears where that package is installed.

A torchao-quantized checkpoint stores tensor subclasses that need a compatible torchao to reload, so the deck treats torchao as an on-load conversion; to keep a portable quantized file, save through a format such as safetensors with a scheme the loader recognises.

On an Apple GPU the app converts the model after it moves, in bfloat16: in float16 the INT8 linear overflowed and the model answered end-of-text at once. In one case on a 16 GB M3 (SmolLM2-360M-Instruct, torch 2.16 nightly, torchao 0.18.0), INT8 gave the same greedy reply as the bfloat16 model, with a teacher-forced KL of 0.0007 on average. It ran at 42.7 tok/s against 85.6, so there it halved weight memory at the cost of speed. Larger models and other chips may differ; compare against the unquantized load on your own machine.

Typical: int8 weight-only for a half-size copy with almost no quality change; int4 with torch.compile on CUDA for fast decoding.
Source: pytorch/ao (README, quantization API); PyTorch blog, "Accelerating Generative AI with PyTorch II: GPT, Fast" (2023).

### bistro.quant-hqq

Half-Quadratic Quantization: per-group scales and zero points fitted without calibration data, in seconds to minutes.

HQQ fits each group's scale and zero point by minimizing a half-quadratic objective that tolerates outlier weights, alternating between the codes and the parameters. It needs no calibration text and no pass over a dataset, which is why its authors report quantizing a 70B model in a few minutes, against hours for calibration-based methods such as GPTQ, at comparable quality for 4-bit. The deck offers 4-bit and 8-bit with groups of 64; HQQ itself also supports 1, 2 and 3 bits.

Speed depends on the inference backend. HQQ can hand its weights to fused low-bit kernels (torchao's int4 tinygemm, GemLite, BitBLAS) where the device has them; without one, each layer dequantizes before a normal matrix multiply, which saves memory but not time. The app picks the fastest backend installed for the device.

Typical: HQQ 4-bit for a quick, calibration-free quarter-size copy of any torch model; 8-bit when near-lossless output matters more than size.
Source: Badri & Shaji 2023, "Half-Quadratic Quantization of Large Machine Learning Models" (mobiusml blog); mobiusml/hqq (`hqq/utils/patching.py`, backends).

### bistro.quant-gguf

llama.cpp's block formats, either found in the repository or made with `llama-quantize`.

GGUF is llama.cpp's container and its quantized types are block formats: Q4_K_M mixes 4-bit and 6-bit blocks, Q8_0 stores 8-bit blocks with a scale, and the K-quants add a second-level scale for better range. The deck lists a type already present in the repository as stored, and offers the convertible types when a `llama-quantize` binary is installed. Choosing a type converts the safetensors checkpoint with llama.cpp's own `convert_hf_to_gguf.py`, runs `llama-quantize`, and loads the resulting file; the next load opens it directly. The conversion is a one-time cost and the file is independent of the torch/MLX copies.

On SmolLM2-135M, a Q4_K_M conversion took under a minute and produced a 105 MB file; the f16 reference was 271 MB. A `llama-perplexity --kl-divergence` pass against the f16 logits measured a mean KLD of 0.0094 (maximum 0.70) over 512-token chunks, and `llama-bench` decoded at 237 tok/s on Metal. The deck's size estimate from bits per weight is a guide, not the file size; the actual header and block layout decide it. The GGUF KL is comparable within llama.cpp but not directly with the MLX KL numbers above, which use a different prompt and tokenizer path.

Typical: Q4_K_M for a general GGUF, Q8_0 when the file is small enough to keep near-lossless, and the f16/BF16 types as the reference.
Source: ggml-org/llama.cpp `llama-quantize` and `convert_hf_to_gguf.py`; Bistro `bistro/llamacpp.py`, `llama_local.py`; measurement on SmolLM2-135M (2026-11-26).

### bistro.quant-mps-int4

Four-bit weights decoded by Bistro's Metal GEMV on the Apple GPU.

This is the torch-MPS path's own kernel: each Linear weight is packed as signed int4 in groups along the input dimension, with a float scale and zero point per group, and a Metal kernel reads the codes in place. It is applied after the model moves to MPS, so it sees the real device layout; the conversion takes seconds and no copy is written. Group 64 is the default, group 128 trades a little accuracy for fewer scales, and group 32 does the reverse; the kernel's clipping search chooses the range per group.

On Qwen2.5-0.5B-Instruct, the measured KL was 0.17 nats per token at group 64, 0.10 at group 32 and 0.20 at group 128; decode ran 1.4× fp16 at group 64, 0.84× at group 32 because the extra scales cost more than the smaller weights save. On SmolLM2-135M the same kernel measured 0.19 (group 64), 0.17 (group 32) and 0.21 (group 128), with 138–142 tok/s decode. This is the fastest 4-bit option on MPS when its quality is sufficient; otherwise use a float dtype or Quanto int8.

Typical: group 64 for a balance, group 128 when memory is tight, group 32 only when the measured quality gain is worth the slower decode.
Source: Bistro `kernels/mps_int4.py`; triton-msl int4 GEMV; `tests/gpu/claude_mps_int4.py` (2026-11-22).

### bistro.quant-torch-native

PyTorch's own CPU quantizers: dynamic int8/fp16, weight-only int8/int4 and the Arm 4-bit scheme.

The dynamic schemes quantize activations on every call and weights in blocks; the weight-only schemes keep bf16 activations and pack the weights. `dynamic_int8` is the broad fallback, `dynamic_fp16` keeps greedy outputs closer to float, and `int4_weight_only` is the smallest built-in CPU format. `dynamic_int4` is the Arm KleidiAI path: int4 weights with bf16 group scales and int8 activations per row, and it is offered only on Arm CPUs where PyTorch reports the KleidiAI backend. On SmolLM2-135M CPU the measured KL was 0.353 for dynamic int8, 0.264 for dynamic int4, 0.269 for int4 weight-only and 0.004 for int8 weight-only; decode speed moved between 24 and 97 tok/s depending on load, so compare the formats on the same run rather than across runs. The labels name the kernel each one uses.

Typical: `int4_weight_only` for the smallest native CPU copy, `dynamic_int8` for a safe default, `dynamic_int4` on Arm when KleidiAI is available.
Source: PyTorch `torch.ao.quantization`, `torch._weight_int4pack_mm_for_cpu`, KleidiAI; Bistro `cpu_quant.py`, `bistro/cpu_kernels.py`.

### bistro.colab-start

Runs a model on a Google Colab GPU from this one pop-up; everything after it happens in the normal screens.

Pick a GPU and a model and press **Start**. The app asks Colab for the machine, and the load panel shows each step as it happens: requested, assigned, connecting, GPU attached. Then the model loads on that machine through the same setup deck and load timeline as a local load, with the deck's choices (precision, speculative decoding, cache, adapters) carried across. From then on the model answers in the BISTRO chat, its speed and logs land in the usual places, and ATELIER can train on the same machine.

Several machines can run at once. Starting another while one runs leaves the first up, so a T4 can keep serving chat while an L4 trains in ATELIER, or the chat can move to a new machine while the old one finishes a merge. The masthead shows the machine the chat uses and names the others; its machines pop-up switches between them and starts another. Each ATELIER, ATHANOR or SALON target names the machine it runs on. Colab reports one balance and one hourly rate for the whole account, so with paid units each machine's meter takes its share of the drop in proportion to its hourly rate.

On Colab Pro, 100 compute units cost $10. Rates measured in 2026 put a T4 at about $0.12 an hour, an L4 at about $0.17, an A100 at about $0.54, the 96 GB G4 at about $0.90 and an H100 at about $1.80. The free-tier T4 costs nothing. A 7–9B model in 8-bit or 4-bit fits comfortably on a T4's 15 GB or an L4's 22.5 GB.

Typical: free T4 for 7–9B quantized chat; L4 for FP8 and faster prefill; A100, G4 or H100 for 30B-class and large mixture-of-experts models, or training.
Source: kit `bistro_local/web/js/colab_start.js`, `bistro_local/compute_launch.py`; prices from the owner (AGENTS.md §2.7) and users' measurements (Chris McCormick, March 2026; Cody Collier, July 2026).

### bistro.colab-gpu

The GPUs your Colab account can start right now, each with its memory and hourly price.

A price marked "about" is an estimate: Colab bills in compute units ($10 buys 100) and publishes no rate table. Once you have run a machine on its own, the app reads the hourly rate your account was actually billed and shows that figure from then on, without the "about".

The list comes from Colab itself, so it follows your tier and what Colab has free at the moment. The free tier usually offers a T4. Pro adds the L4 and the A100, and the G4 and H100 when Colab has one to spare, which is rare. Only the CPU and the T4 come in a high-RAM version, which adds system memory and cores to the same GPU. The A100 arrives with 40 or 80 GB depending on availability, at the same price. The G4 is an RTX PRO 6000 Blackwell with 96 GB, enough for a 70B model in 8-bit or a large mixture-of-experts model in 4-bit. Memory decides what fits: a model's weights plus its KV cache must sit in GPU memory. In 16-bit a model needs about 2 GB per billion parameters; in 8-bit about 1 GB; in 4-bit about 0.55 GB. The T4 (Turing) runs float16 with the app's FlashAttention-2 port; the L4 (Ada) adds fast FP8 matrix multiplies.

Typical: T4 · 15 GB for up to ~13B in 4-bit; L4 · 22.5 GB for 8B in FP8 with long context; A100 · 40 GB for 30B-class in 4-bit; G4 · 96 GB or H100 · 80 GB for 70B quantized and large mixture-of-experts models.
Source: Colab machine offers read through the colab CLI; NVIDIA T4, L4, A100, H100 and RTX PRO 6000 Blackwell datasheets; memory as reported on Colab by the AgenticColab probe (October 2026).

### bistro.colab-model

The Hugging Face repository the machine will load, prefilled with the model selected in the Menu.

Any Hub id works, including gated models you have access to: your Hugging Face sign-in travels to the machine without appearing in logs or on the page. Pre-quantized checkpoints (AWQ, GPTQ, FP8, bitsandbytes) load fastest because nothing is converted on the machine. Local folders don't upload; publish them to the Hub first, or pick the Hub version.

Typical: `Qwen/Qwen3-8B-AWQ` on a T4; `Qwen/Qwen3-8B-FP8` on an L4.
Source: kit `bistro_local/compute_launch.py`.

### bistro.colab-idle

Release the machine after this many minutes with no chat, load or training on it.

A released machine stops using compute units at once; the next start takes a few minutes again. Any use of the session counts as activity, and the masthead chip shows the time left before release.

Typical: 15 minutes for chat; longer while you step away during a training run.
Source: kit `bistro_local/compute_remote.py` (idle release).

### bistro.colab-account

Your Colab tier, the compute units left, and the rate the current machine is using, read from Colab.

Typical: "Pro · 887.6 compute units".
Source: kit `bistro_local/compute_remote.py` (account).
