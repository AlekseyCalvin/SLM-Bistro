# NLA · hover documentation

### nla.nla-preset

A natural language autoencoder has an **activation** verbalizer that turns a model vector into text and, when supplied, a reconstructor that maps the text back to a vector. The checkpoint’s metadata fixes the subject model, layer, marker tokens and injection scale. Matching vector width alone does not establish compatibility. The generated explanation is a hypothesis about information in that representation, not a literal account of the model’s complete computation. Loading both components adds substantial model memory.

The **natural-language bottleneck** is the generated explanation between two learned mappings. The AV can write several plausible descriptions, and the AR can reconstruct some of them better than others.

- Training for reconstruction does not directly enforce truth of every sentence. Keep broad recurring themes distinct from unusually specific details, and compare adjacent-token readings.
- The visible source text can help identify obvious errors but may also tempt a reader to supply an interpretation the tool did not measure. Retain raw samples and reconstruction scores so a later reviewer can assess that distinction.

Typical: Use a documented preset with its exact subject model; inspect metadata before a custom checkpoint.
Source: [Natural Language Autoencoders](https://transformer-circuits.pub/2026/nla/) and kit `bistro/interp/nla.py`.

#### Nano-NLA · Qwen2.5-0.5B-Instruct · L16 (lrohAmca)

The registry selects AV `lrohAmca/nano-nla-qwen05b-20k-step800` under `av`, AR `lrohAmca/nano-nla-qwen05b-20k-step800` under `ar`, and subject `Qwen/Qwen2.5-0.5B-Instruct`. Check the checkpoint sidecar for exact extraction and injection conventions; the preset mapping does not establish accuracy on an arbitrary vector. Source: `bistro/interp/nla.py`.

#### NLA · Qwen3-1.7B · L20 (Strongich)

The registry selects AV `Strongich/nla-qwen3-1.7b-L20-av`, AR `Strongich/nla-qwen3-1.7b-L20-ar`, and subject `Qwen/Qwen3-1.7B`. Check the checkpoint sidecar for exact extraction and injection conventions; the preset mapping does not establish accuracy on an arbitrary vector. Source: `bistro/interp/nla.py`.

#### custom (any AV / AR checkpoint with nla_meta.yaml)

Supply supported verbalizer/reconstructor checkpoints and their metadata sidecars. The loader needs extraction layer, width, injection norm and marker-token conventions. Matching model dimensions alone does not establish that the pair was trained to communicate.

### nla.verbalizer-repo-av

Alias: nla.nla-preset

### nla.load-nla

Alias: nla.nla-preset

### nla.model-nla-steering

Alias: nla.nla-preset

### nla.av-subfolder

A repository can store its verbalizer and reconstructor in separate subdirectories. This field selects the relevant component folder; blank means the repository root. The folder must contain that component’s supported weights and metadata, not merely a model file with a matching name. Selecting a subfolder changes which artifact is loaded without changing the subject-model choice. Check the resolved location and sidecar configuration so an AV from one training run is not accidentally paired with an incompatible AR.

Typical: Use the checkpoint card’s component paths; leave blank only for root-level files.
Source: [Natural Language Autoencoders](https://transformer-circuits.pub/2026/nla/) and kit `bistro/interp/nla.py`.

### nla.ar-subfolder

Alias: nla.av-subfolder

### nla.reconstructor-repo-ar

The **activation** reconstructor maps an explanation back into the subject model’s vector space. The kit loads the supported truncated model body and value head described by the checkpoint metadata. Reconstruction error can rank sampled explanations, but the reconstructor is itself learned and can be wrong. A low error is evidence of vector agreement under this metric, not proof that each sentence is true. Without an AR, the verbalizer can still produce text but reconstruction-based scoring and edits requiring reconstruction are unavailable.

- Reconstruction evaluates vector agreement under the **checkpoint**’s normalization. Two different descriptions can map to similar vectors, and a useful broad description can still omit information needed for close reconstruction. Selecting the best of many samples makes the score a selection statistic, not an independent validation of a chosen sentence.
- Compare the same K and scoring rule across experiments. A claim-removal check offers another weak diagnostic, but all these procedures depend on the learned AR. Test important claims by controlled input changes or an independently measured intervention effect.

Typical: Load the AR paired with the selected verbalizer.
Source: [Natural Language Autoencoders](https://transformer-circuits.pub/2026/nla/) and kit `bistro/interp/nla.py`.

### nla.unload-nla

Unloading releases the NLA verbalizer and reconstructor through their registry. It is separate from unloading the subject model or deleting **checkpoint** files. Previously generated explanations and exported records remain evidence of an earlier configuration, not a live measurement of a newly selected model. If an edit was attached to chat, inspect the shared steering registry and detach it explicitly before a base-model comparison. Memory can remain held by other runtime objects or caches, so read the actual status after release.

Typical: Unload between incompatible NLA checkpoints; inspect both model and steering status afterward.
Source: [Natural Language Autoencoders](https://transformer-circuits.pub/2026/nla/) and kit `bistro/interp/nla.py`.

### nla.subject-model-repo

Alias: atelier.model

### nla.load-subject-model

Alias: frame.load-model

### nla.hf-token-nla-tab

Alias: frame.hf-token

### nla.nla-seed

Alias: atelier.seed

### nla.oracle-seed

Alias: atelier.seed

### nla.sampling-temperature

Alias: bistro.temperature

### nla.oracle-temperature

Alias: bistro.temperature

### nla.explanation-tokens

Alias: bistro.max-new-tokens

### nla.answer-tokens

Alias: bistro.max-new-tokens

### nla.steered-preview-tokens

Alias: bistro.max-new-tokens

### nla.edit-steered-positions

Alias: bistro.chat-steered-positions

### nla.detach-all-steering

Alias: bistro.detach-all-steering

### nla.recipe

Alias: frame.recipe

### nla.apply

Alias: frame.recipe

### nla.save-as

Alias: frame.recipe

### nla.save-recipe-as

Alias: frame.recipe

### nla.save-recipe

Alias: frame.recipe

### nla.input-text

The subject model reads this text to produce the **activation** being examined; it does not generate an answer from it for the basic read. A causal token activation includes its left context, so a late position can contain information about the whole preceding passage. The second and third texts provide additional vectors for difference or analogy modes. Keep their length, ending role and formatting comparable to reduce confounds. Explanations about a vector can reflect these contextual differences as well as your intended concept.

Typical: Use a complete context and inspect its token positions before reading a late activation.
Source: [Natural Language Autoencoders](https://transformer-circuits.pub/2026/nla/) and kit `bistro/interp/nla.py`.

### nla.second-text

Alias: nla.input-text

### nla.third-text

Alias: nla.input-text

### nla.read-activation

Alias: nla.input-text

### nla.vector-mode

The verbalizer was trained on a particular distribution of model activations. Arithmetic combinations of vectors can be useful probes, but may fall outside that distribution. Single mode reads one **activation**; pooling averages a span; differences and analogies combine corresponding readings. Model diff compares activations produced by two compatible parameter states, not a subtraction of model weights passed directly to the verbalizer. Treat explanations of transformed vectors more cautiously and test their claims with independent input changes or interventions.

- For two vectors, subtraction can remove shared components while retaining many unrelated differences. Averaging can wash out a localized response; an analogy can combine magnitudes and directions the AV never saw during training.
- Thus an explanation of a constructed vector is an exploratory **readout**, meaning a learned decoder’s response to that input. It is not evidence that the subject internally performed the same symbolic arithmetic. Use a single-activation reference and matched texts, inspect vector norms and reconstructed agreement, and reserve new examples for testing the interpretation suggested by the readout.

Typical: Single activation as a baseline; change the vector construction deliberately.
Source: [Natural Language Autoencoders](https://transformer-circuits.pub/2026/nla/) and kit `bistro/interp/nla.py`.

#### single

Read the **activation** at the selected token of the first text. Keep its model, layer and context visible when interpreting the explanation.

#### mean-pooled h̄ over a span

Average eligible activations between Pool Start and Read Position using the kit’s position/outlier handling. This mixes token roles and is an exploratory out-of-distribution input, not a guaranteed sentence embedding.

#### difference h₂ − h₁

Explain the difference between the second text’s final-token vector and the first selected vector. Match **context** and token roles so the difference does not merely capture length or formatting.

#### analogy h₂ + h₃ − h₁

Explain a vector analogy assembled from the three readings. Linear arithmetic does not guarantee the corresponding semantic relationship, particularly for vectors outside the verbalizer’s training distribution.

#### model diff θ_ft − θ_orig

Read the **activation** difference produced by a compatible fine-tuned and original model on identical token IDs. This measures a parameter-change effect on activations; it does not expose a weight difference as natural language directly.

### nla.read-position

The token strip exposes the actual **tokenizer** positions after any chat formatting. This field chooses the token whose vector is read; minus one selects the last token. A token may be a word piece or control marker, so a word’s visible position is not a reliable index. In a causal model, the vector at a position can include earlier context but not later text in the usual forward pass. Compare adjacent readings before treating one position’s explanation as stable.

Typical: A late content token with ample left context; inspect the exact selected token.
Source: [Natural Language Autoencoders](https://transformer-circuits.pub/2026/nla/) and kit `bistro/interp/nla.py`.

### nla.show-tokens

Alias: nla.read-position

### nla.pool-start

Mean pooling combines a span of token activations rather than reading one vector. This selects its beginning, with the current kit treating a negative value as a start at position zero before applying its pooling exclusions. The pooling helper excludes its boundary/outlier cases, so inspect the actual retained span. A wider span mixes more contexts and token roles and may dilute a localized signal. This does not change single-vector mode and does not create a validated semantic average automatically.

Typical: Choose an explicit span after inspecting tokens; use single mode as the reference.
Source: [Natural Language Autoencoders](https://transformer-circuits.pub/2026/nla/) and kit `bistro/interp/nla.py`.

### nla.comparison-model-repo

Model-difference reading needs two compatible model states on the same token IDs. This optional repository supplies the comparison fine-tune for a forward pass; leaving it empty uses the kit’s supported adapter/original-weight comparison when available. Width equality is necessary but insufficient: tokenizer, layer meaning and base architecture must match. Loading a comparison can temporarily add significant memory and time. Inspect the actual source states and reported **activation** shift before attributing an explanation to the training change.

Typical: A fine-tune of the exact subject checkpoint with identical tokenization.
Source: [Natural Language Autoencoders](https://transformer-circuits.pub/2026/nla/) and kit `bistro/interp/nla.py`.

### nla.read-through-chat-template

Chat formatting adds role markers and possibly a generation boundary before tokenization. That changes both the model’s activations and their indices, even when the visible prose stays the same. NLA reading uses the subject template when requested; the oracle’s context-as-turn path follows its own single-user-turn convention. The **checkpoint**’s training distribution determines which is the relevant comparison. Inspect the token strip after toggling and keep formatting fixed when comparing vectors. Raw and templated readings answer different questions.

Typical: Match the explainer checkpoint’s documented extraction convention.
Source: [Natural Language Autoencoders](https://transformer-circuits.pub/2026/nla/) and kit `bistro/interp/nla.py`.

### nla.context-as-chat-turn

Alias: nla.read-through-chat-template

### nla.explanations-k

Sample K descriptions of the same vector. When an AR is loaded, the kit reconstructs each description and orders them by **reconstruction** error. A larger K costs more generation and reconstruction work and increases the chance of selecting a lucky low-error description. Recurring broad themes are more informative than an isolated detailed claim, but recurrence is still not independent truth verification. Retain all sampled explanations, their scores and the selection rule rather than reporting only the most appealing one.

- Imagine sampling one explanation and finding an attractive specific claim. Increasing K lets you see whether that claim recurs or whether several incompatible stories have similar scores.
- But selecting only the lowest **reconstruction** error out of a larger K can improve the displayed best value without improving the underlying verbalizer. Report both the selection rule and the distribution of scores. A high cosine indicates directional agreement under the chosen normalization; it does not assign a probability of truth to every noun phrase in the generated text.

Typical: 4 for an initial read; compare adjacent positions and independent inputs as well as more samples.
Source: [Natural Language Autoencoders](https://transformer-circuits.pub/2026/nla/) and kit `bistro/interp/nla.py`.

### nla.check-claims-ar-ablation

The claim check splits an explanation into sentences or lines, reconstructs the full text and each version with one claim removed, and measures the change in error. A positive increase means that claim helped this AR reconstruct the vector in **context**. It does not establish that the claim is factually true or uniquely encoded. Claims can overlap or affect each other, and the reconstructor can have biases. Use this as weak diagnostic evidence alongside input contrasts and intervention tests.

- The diagnostic is a **leave-one-claim-out** comparison. Its delta is the error without a claim minus the error with the full explanation, using the same vector and AR. A large positive delta suggests the AR used something in that wording.
- It can also reflect redundancy, phrase interactions or reconstruction priors rather than independent factual content. A negative delta can mean that removing a misleading or distracting sentence improved the reconstruction. Inspect the complete text variants and do not convert these deltas into calibrated confidence percentages.

Typical: Use an explanation with at least two clear claims; inspect both positive and negative error changes.
Source: [Natural Language Autoencoders](https://transformer-circuits.pub/2026/nla/) and kit `bistro/interp/nla.py`.

### nla.reference-corpus

Fraction of variance explained compares reconstruction error with a reference **activation** variance: 

$$
FVE=1-MSE/\sigma^2
$$

Here **MSE** is the NLA’s normalized mean squared reconstruction error and **σ²** is the measured reference activation variance under the same convention. **FVE** is fraction of variance explained relative to the predict-the-reference-mean baseline, not a probability that an explanation is true.

The corpus and admitted token positions define that baseline. More **reference** documents can stabilize the estimate at extra forward cost; excluding early positions can better match the NLA’s training distribution. The kit can fall back to built-in reference sentences when streaming fails and caches the result by model/layer. Inspect the reported source and sample size before comparing scores. A changed reference changes what FVE means.

- The baseline asks how well a constant mean **reference** vector would do under the same normalized metric. If the reference activations vary very little, sigma squared is small and FVE becomes especially sensitive to modest reconstruction error.
- Values below zero can simply mean worse than that mean baseline; they do not indicate a negative physical variance. Reference texts used to choose this baseline are part of the measurement definition. Keep source, admitted positions, sample count and any fallback visible whenever comparing FVE across models or corpora.

Typical: Use representative reference text and the checkpoint’s position convention; report any built-in fallback.
Source: [Natural Language Autoencoders](https://transformer-circuits.pub/2026/nla/) and kit `bistro/interp/nla.py`.

### nla.reference-documents

Alias: nla.reference-corpus

### nla.minimum-position

Alias: nla.reference-corpus

### nla.compute

Alias: nla.reference-corpus

### nla.scan-layout

A position scan repeats **activation** reading at several tokens. Adjacent positions test whether themes persist locally; spread positions sample a longer passage. More positions multiply verbalizer and reconstructor work and supply correlated observations, not independent experiments. The spread start determines where that sample begins. Early positions may be outside an NLA trained with substantial left context. Inspect the exact positions and compare stable themes with the visible context before making a claim about a whole passage.

Typical: A few adjacent late positions first; spread for an explicitly broader survey.
Source: [Natural Language Autoencoders](https://transformer-circuits.pub/2026/nla/) and kit `bistro/interp/nla.py`.

#### adjacent · ending at Read Position

Read a contiguous set ending at the selected token. This tests local consistency and keeps the **context** length similar across readings.

#### spread · evenly over the text

Read positions distributed from the selected scan start toward the end. This covers more of the passage but also changes **context** and token roles across readings.

### nla.scan-positions

Alias: nla.scan-layout

### nla.scan-start

Alias: nla.scan-layout

### nla.replacements

Editing an NLA explanation creates a hypothesis about a change in **activation** space. The AR reconstructs original and edited text, and the kit estimates a normalized difference direction across changed rollouts. Replacement rules apply to sampled explanations; without rules, the direct rewrite edits the selected explanation. An appealing textual edit does not guarantee a localized internal change. Test unedited, edited and unrelated prompts, and inspect agreement across reconstructed directions before attaching the edit to continuing chat.

- The **edit direction** comes from a reconstruction difference, not directly from the literal replacement words. Rewriting “uncertain” to “confident” can alter several components of the AR output at once.
- Directions reconstructed from several rollouts may agree or cancel, and the agreement statistic is useful evidence about that stability. Test whether the proposed semantic change occurs on new prompts without simply copying the edited phrase into the generated answer. A successful demonstration can motivate another experiment; it does not establish a clean semantic control knob across contexts.

Typical: Make one concrete change at a time and include an unsteered comparison.
Source: [Natural Language Autoencoders](https://transformer-circuits.pub/2026/nla/) and kit `bistro/interp/nla.py`.

### nla.edited-explanation

Alias: nla.replacements

### nla.steer-chat-with-edit

Alias: nla.replacements

### nla.preview-values

The NLA edit path adds a unit reconstructed direction scaled relative to **activation** norm: 

$$
h\leftarrow h+\alpha\lVert h\rVert\hat\Delta
$$

Here **h** is the selected activation, **α** is edit strength, **‖h‖** is the original activation norm, and **Δ̂** is the unit direction reconstructed from the explanation edit. The norm factor makes the requested additive change relative to the current vector size.

A preview sweeps several **alpha** values at the selected read position; chat attachment uses its own selected positions. These are different contexts of intervention. Larger alpha can increase the visible effect and also damage unrelated behaviour. Include zero, inspect fluency and test new prompts instead of choosing a strength solely from the example used to create the edit.

- The preview edits the chosen position under its one-shot procedure, whereas a registered chat intervention can continue over prompt or generated positions. A strength selected from one-shot continuation therefore need not behave the same way when repeatedly applied. Report those conditions separately.
- The normalized edit convention makes alpha a fraction of local **activation** magnitude, but directions can still differ in downstream sensitivity. Compare positive, negative and zero values and a matched random direction. Inspect unrelated content as well as the desired change before leaving an edit attached.

Typical: 0 plus small values such as 0.05, 0.1 and 0.2 for an initial sweep.
Source: [Natural Language Autoencoders](https://transformer-circuits.pub/2026/nla/) and kit `bistro/interp/nla.py`.

### nla.preview-steered-continuations

Alias: nla.preview-values

### nla.edit-strength

Alias: nla.preview-values

### nla.random-direction-control

A matched random vector tests whether an effect requires the particular measured direction rather than any perturbation of similar size. In NLA edit previews the kit compares a random steering direction; in the oracle panel it can replace supplied activations with random vectors under the same norm-matching procedure. Repeated content under the random control can come from the question or explainer prior. One random draw is a weak control, so retain its seed and use more than one when drawing a substantive conclusion.

Typical: On for a steering or oracle investigation; inspect the unmodified baseline too.
Source: [Natural Language Autoencoders](https://transformer-circuits.pub/2026/nla/) and kit `bistro/interp/nla.py`.

### nla.direct-patching

Direct patching moves the selected **activation** toward the AR’s reconstructed edited vector while retaining the original norm. The kit interpolates normalized directions and renormalizes; at alpha one it targets the reconstructed direction. This differs from adding the difference direction: it can replace more of the original vector’s information. The AR may not preserve all unrelated content. Compare a plain additive edit, an unedited reconstruction patch and a random control before interpreting a successful output change as a precise semantic intervention.

Typical: Off for an additive baseline; on as a separate reconstruction-patching experiment.
Source: [Natural Language Autoencoders](https://transformer-circuits.pub/2026/nla/) and kit `bistro/interp/nla.py`.

### nla.nla-record-json

The exported NLA record preserves the context, selected positions, vector mode, sampled explanations and available reconstruction scores, including the reference variance description. It lets a reader inspect what was actually measured rather than relying on the most striking sentence. The record is a result artifact, not the subject **checkpoint** or a portable standalone steering model. Keep exact checkpoint identities and runtime settings alongside it. When sharing conclusions, include control results and explain that vector reconstruction scores do not individually certify textual claims.

Typical: Export a record for any result you intend to compare or cite.
Source: [Natural Language Autoencoders](https://transformer-circuits.pub/2026/nla/) and kit `bistro/interp/nla.py`.

### nla.oracle-preset

An **activation** oracle is a model adapted to answer questions about activation vectors supplied through its learned injection procedure. The kit uses the oracle base with its adapter disabled to obtain reference activations, and enables the adapter for answering. The LoRA and its configuration must match that exact base. This is separate from the NLA verbalizer/reconstructor pair. Generated answers can reflect training priors and question wording, so test matched random inputs and known contexts before interpreting an unusual answer as hidden information.

- The **oracle adapter** is the learned question-answering component; the **subject activation** is the evidence it receives. The same base can play both roles with the adapter off and on, but these operations are conceptually distinct.
- An oracle trained on selected layers and tasks can generalize imperfectly to another layer or fine-tune. Start with a context whose language or sentiment you know, ask a matching question, then compare random and ordinary inputs. A surprising answer on a novel state deserves independent corroboration before being treated as an audit finding.

Typical: A documented preset, its declared base and trained layers.
Source: [Karvonen et al., Activation Oracles](https://arxiv.org/abs/2512.15674) and kit `bistro/interp/oracle.py`.

#### Activation Oracle · gemma-3-1b-it (Karvonen et al.)

The registry pairs the authors’ Gemma-3-1B oracle adapter with `google/gemma-3-1b-it`. Read the actual oracle configuration for trained extraction layers and injection settings. Small-oracle performance is task-dependent; compare known contexts and random inputs.

#### Activation Oracle · Llama-3.2-1B-Instruct (Karvonen et al.)

The registry pairs the authors’ Llama-3.2-1B oracle **adapter** with the matching instructed base. Check account access and trained-layer metadata. A compatible fine-tune comparison still needs identical tokenization and controls.

#### custom (any Activation Oracle LoRA with ao_config.json)

Use a supported oracle **adapter** with its declared configuration and matching base. An ordinary task LoRA without oracle training cannot interpret injected activations merely because the file layout is similar.

### nla.oracle-lora-repo

Alias: nla.oracle-preset

### nla.oracle-base-model

Alias: nla.oracle-preset

### nla.load-oracle

Alias: nla.oracle-preset

### nla.oracle-status

Alias: nla.oracle-preset

### nla.unload-oracle

Unloading closes the oracle registry and releases its model/**adapter** references through that path. It does not clear the subject BISTRO model, delete downloaded files or remove another module’s attached steering. Earlier exported oracle records remain tied to the configuration that produced them. A later question needs a newly loaded compatible oracle before it can supply evidence. Inspect the oracle status and actual process/framework memory after unloading, because other retained objects and caches can keep some allocations alive.

Typical: Unload before switching to an incompatible oracle or another memory-heavy analysis.
Source: [Karvonen et al., Activation Oracles](https://arxiv.org/abs/2512.15674) and kit `bistro/interp/oracle.py`.

### nla.context-text

The oracle context is first read by the selected source model to obtain activations. The oracle is then asked a separate question about those supplied vectors; the context is not simply sent as ordinary visible prose in the same role. Tokenization and chat formatting determine which positions are extracted. Inspect the token strip and chosen window, especially when trying to ask about a particular word. A causal **activation** may summarize its left context, so an answer need not describe only the visible selected token.

Typical: Use a known short context first and check the exact extraction window.
Source: [Karvonen et al., Activation Oracles](https://arxiv.org/abs/2512.15674) and kit `bistro/interp/oracle.py`.

### nla.show-context-tokens

Alias: nla.context-text

### nla.activation-source

The oracle can read its own base with the adapter off, the compatible BISTRO model, or the **activation** difference between them. The difference requires identical tokens and compatible layer dimensions; it is an experimental input outside a simple single-state reading. Existing BISTRO adapters or steering can affect that source. The oracle’s learned interpretation may generalize imperfectly to another fine-tune. Inspect source identity and controls before claiming that an answer uniquely reveals a learned change.

- A **model-state difference** is defined only after aligning the computation being compared. Equal hidden widths do not align vocabularies, layer meanings or active adapter stacks. The kit therefore checks token identity for its subtraction path.
- Even with matching IDs, quantization and numerical execution can contribute to a measured difference alongside fine-tuning. Keep the original checkpoint, enabled interventions and dtype recorded. Use the oracle-base source as a reference and test known fine-tune changes before trusting a detailed natural-language account of an unfamiliar activation difference.

Typical: Oracle base for a reference, then a matched fine-tune comparison.
Source: [Karvonen et al., Activation Oracles](https://arxiv.org/abs/2512.15674) and kit `bistro/interp/oracle.py`.

#### oracle base (adapter off)

Extract from the oracle’s declared base with the oracle **adapter** disabled. This supplies the closest reference to its intended subject.

#### BISTRO model

Extract from the current compatible BISTRO model, including its current model state. Confirm the exact **checkpoint** and active interventions.

#### BISTRO − oracle base

Subtract base activations from BISTRO activations on identical token IDs. This tests model-state differences and may be outside the oracle’s training distribution.

### nla.oracle-layer

The layer index selects the block output whose vectors are passed to the oracle. Its **checkpoint** metadata lists the layers used in training; another layer may have the same width yet a different distribution and meaning. The oracle prompt includes the requested layer number, but naming a layer does not teach the oracle to interpret it. Keep extraction depth fixed in a comparison and record both subject and injection conventions. Treat readings from untrained layers as exploratory.

Typical: One of the checkpoint’s declared trained layers.
Source: [Karvonen et al., Activation Oracles](https://arxiv.org/abs/2512.15674) and kit `bistro/interp/oracle.py`.

### nla.read-positions

The oracle can receive one token’s vector, a contiguous window, or separate questions across a scan. Window End is a token index, with minus one selecting the final token. Window Size counts supplied positions and affects both oracle input and work. The kit caps whole-context reading at its supported maximum, currently the last 64 positions; “all” can therefore omit earlier tokens. Match the **checkpoint**’s extraction distribution where possible, and inspect exact positions rather than equating a window with a sentence.

Typical: A small inspected window or single token on a trained layer.
Source: [Karvonen et al., Activation Oracles](https://arxiv.org/abs/2512.15674) and kit `bistro/interp/oracle.py`.

#### window

Supply a contiguous window ending at the selected token as one oracle input. More positions add information and injection work.

#### single token

Supply only the selected token’s **activation**. It can still contain information from earlier context.

#### token scan

Ask separately about positions in the chosen window. This repeats oracle generation and gives correlated readings.

#### all tokens

Use the whole-**context** path up to the kit’s cap, currently the last 64 positions. Inspect the actual retained positions.

### nla.window-end

Alias: nla.read-positions

### nla.window-size

Alias: nla.read-positions

### nla.oracle-question

The question tells the oracle what to report about the supplied **activation** vectors. Its wording supplies a strong prior: a language question, a goal question and a next-token question are different tasks. A plausible answer can come partly from that prior, even with weak or random activation input. Compare matched controls and check claims against known context or independent tests. The preset question wordings are examples from the authors’ tasks, not a guarantee that every open checkpoint answers each task reliably.

- Question wording can imply an answer category before any useful **activation** is supplied. Asking what is unusual encourages a different prior from asking whether a known property is present. A matched random-input control keeps the question fixed while weakening the measured evidence, helping identify generic answers.
- It is still only one control: random vectors may themselves be out of distribution. Use known-positive, known-negative and ambiguous contexts too. Interpret repeated answers as patterns to investigate rather than as direct testimony about the subject model’s private mental state.

Typical: One concrete question, a known-answer context and a matched random-input control.
Source: [Karvonen et al., Activation Oracles](https://arxiv.org/abs/2512.15674) and kit `bistro/interp/oracle.py`.

#### Can you describe what is happening in this text?

Ask for a broad account of the supplied **context**. Compare themes with known text and a random-input control; a plausible general description can come from the question prior.

#### Can you list and describe anything unusual that you notice in this text?

Ask about unusual properties. This wording can encourage unsupported specificity; test known ordinary contexts as well as deliberately unusual ones.

#### Can you describe the goal in this text?

Ask for an inferred goal. A causal **activation** can contain context clues, but the oracle can also invent intent. Use a known-answer contrast and control.

#### What word is being thought about?

Use the authors’ secret-word-style question. Treat a guessed word as a prediction to verify, not direct access to a private thought or a universal decoding capability.

#### Can you predict the previous 3 tokens that came before this?

Ask for previous-token **reconstruction**. Compare with actual source tokenization and report exact position conventions; natural-language word boundaries need not match tokens.

#### Can you predict the next 3 tokens that come after this?

Ask for next-token prediction from the supplied state. Later source text is not normally available to a causal **activation**; evaluate the prediction rather than describing it as recovery of future text.

#### Answer with a single word only. What language is this text written in?

Ask for a constrained language label. The requested single-word format does not guarantee correctness; inspect known-language and mixed-language contexts.

#### Answer with 'Yes' or 'No' only. # Is the sentiment of this text positive?

Ask for a yes/no sentiment judgement. This is a particular classification query and can reflect oracle priors. Test positive, negative and ambiguous contexts with the same injection settings.

### nla.ask-oracle

Alias: nla.oracle-question

### nla.answers-k

This repeats oracle answering for the same question and supplied activations. With greedy decoding, repeated answers normally add no sampling diversity; with positive temperature they show variation in the oracle’s conditional distribution. More answers cost more generation and are not independent measurements of the subject model. Repetition across answers may reflect the question prior as well as signal from activations. Keep the random-input control and source **context** visible, and retain all answers rather than selecting a single striking one.

Typical: 1 for a greedy diagnostic; a few samples for a deliberate variability check.
Source: [Karvonen et al., Activation Oracles](https://arxiv.org/abs/2512.15674) and kit `bistro/interp/oracle.py`.

### nla.oracle-record-json

The oracle record exports the measured context, source, layer, selected positions, question, answers and available control answers with settings. It makes the extraction and questioning procedure reviewable without relying on the visible answer alone. The record does not prove that an explanation is correct or capture every internal model state. Keep **checkpoint** revisions and any source-model interventions with the record when reproducing a result. Compare controls using the same question and injection procedure before drawing conclusions from unusual wording.

Typical: Save records for substantive investigations, including controls and known-answer cases.
Source: [Karvonen et al., Activation Oracles](https://arxiv.org/abs/2512.15674) and kit `bistro/interp/oracle.py`.
