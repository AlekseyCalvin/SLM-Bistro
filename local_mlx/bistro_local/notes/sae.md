# SAE · hover documentation

### sae.sae-preset

A sparse autoencoder represents a model **activation** as a small set of active dictionary features, then reconstructs it from learned decoder directions. A pretrained SAE belongs to a particular model, layer, site and normalization convention. Matching widths alone does not make it interchangeable with another checkpoint. The kit reads supported layouts and resolves conventions, but reconstruction and splice tests are still needed. Feature labels are interpretations of learned directions, not guaranteed isolated concepts or canonical units of meaning.

- A **dictionary atom** is one decoder direction; its code says how strongly that direction contributes to a reconstruction. Sparsity means most codes are zero on a given token, not that the language model itself uses only a few neurons. Different training seeds and sparsity budgets can split or combine patterns differently.
- Begin by checking reconstruction on matching held-out activations and behaviour after a splice. Only then inspect examples and form a tentative label. A recognizable cluster of top examples alone does not establish a unique causal unit.

Typical: Use a documented preset with its exact base and hook, then collect and evaluate activations.
Source: Kit `bistro/interp/sae.py`, `sae_ops.py` and [SAELens](https://github.com/decoderesearch/SAELens).

#### GPT-2 small · L0–11 resid_pre · ReLU 24k (jbloom res-jb)

This kit preset resolves to `jbloom/GPT2-Small-SAEs-Reformatted` with base `openai-community/gpt2` and initial SAE ID `blocks.6.hook_resid_pre`. The configuration supplies the actual hook, width and normalization; the menu label alone is not a compatibility test. Inspect metadata and splice evaluation before interpreting features. Source: `bistro/interp/sae_hub.py`.

#### Pythia-70M · L3 MLP neurons · ReLU 8k (lovish)

This kit preset resolves to `lovish/SAE-pythia-70m-L3-6` with base `EleutherAI/pythia-70m`. The loader must resolve its supported SAE entry. The configuration supplies the actual hook, width and normalization; the menu label alone is not a compatibility test. Inspect metadata and splice evaluation before interpreting features. Source: `bistro/interp/sae_hub.py`.

#### Pythia-70M · L5 MLP neurons · ReLU 8k (lovish)

This kit preset resolves to `lovish/SAE-pythia-70m-L5-110` with base `EleutherAI/pythia-70m`. The loader must resolve its supported SAE entry. The configuration supplies the actual hook, width and normalization; the menu label alone is not a compatibility test. Inspect metadata and splice evaluation before interpreting features. Source: `bistro/interp/sae_hub.py`.

#### Pythia-160M-deduped · L8 resid · TopK k30 4k (XiangPan)

This kit preset resolves to `XiangPan/pythia-160m-deduped-saes` with base `EleutherAI/pythia-160m-deduped` and initial SAE ID `top_k/k-30_dict_size-4096_diversity_type-decoder_reg_diversity_scale-10.0_seed-4`. The configuration supplies the actual hook, width and normalization; the menu label alone is not a compatibility test. Inspect metadata and splice evaluation before interpreting features. Source: `bistro/interp/sae_hub.py`.

#### TinyStories-2L-33M · L1 MLP neurons · 16k (lovish)

This kit preset resolves to `lovish/SAE-tiny-stories-2L-33M-L1-291` with base `roneneldan/TinyStories-2Layers-33M`. The loader must resolve its supported SAE entry. The configuration supplies the actual hook, width and normalization; the menu label alone is not a compatibility test. Inspect metadata and splice evaluation before interpreting features. Source: `bistro/interp/sae_hub.py`.

#### Qwen2.5-0.5B-Instruct · L12 resid · ReLU 14k (aditya123579)

This kit preset resolves to `aditya123579/qwen25-05b-sae-l12` with base `Qwen/Qwen2.5-0.5B-Instruct`. The loader must resolve its supported SAE entry. The configuration supplies the actual hook, width and normalization; the menu label alone is not a compatibility test. Inspect metadata and splice evaluation before interpreting features. Source: `bistro/interp/sae_hub.py`.

#### Qwen3-0.6B · L18 resid · ReLU 16k (aditya123579)

This kit preset resolves to `aditya123579/qwen3-06b-sae-l18` with base `Qwen/Qwen3-0.6B`. The loader must resolve its supported SAE entry. The configuration supplies the actual hook, width and normalization; the menu label alone is not a compatibility test. Inspect metadata and splice evaluation before interpreting features. Source: `bistro/interp/sae_hub.py`.

#### Qwen3-0.6B · L7/14/21 resid · BatchTopK 8k (japhba)

This kit preset resolves to `japhba/qwen3-0.6b-saes` with base `Qwen/Qwen3-0.6B` and initial SAE ID `saes_Qwen_Qwen3-0.6B_batch_top_k/resid_post_layer_14/trainer_0`. The configuration supplies the actual hook, width and normalization; the menu label alone is not a compatibility test. Inspect metadata and splice evaluation before interpreting features. Source: `bistro/interp/sae_hub.py`.

#### Qwen3-0.6B · L0–27 resid · TopK k16 32k (gzxiong)

This kit preset resolves to `gzxiong/sae-qwen3-0.6b` with base `Qwen/Qwen3-0.6B` and initial SAE ID `layers.14`. The configuration supplies the actual hook, width and normalization; the menu label alone is not a compatibility test. Inspect metadata and splice evaluation before interpreting features. Source: `bistro/interp/sae_hub.py`.

#### Qwen3.5-0.8B · L5/11/17 resid · BatchTopK-Matryoshka 65k (decoderesearch)

This kit preset resolves to `decoderesearch/qwen-3.5-saes` with base `Qwen/Qwen3.5-0.8B` and initial SAE ID `qwen-3.5-0.8b/btk-mat-layer-11-k-100`. The configuration supplies the actual hook, width and normalization; the menu label alone is not a compatibility test. Inspect metadata and splice evaluation before interpreting features. Source: `bistro/interp/sae_hub.py`.

#### Qwen3-1.7B · L7/14/21 resid · BatchTopK 16k (Karvonen)

This kit preset resolves to `adamkarvonen/qwen3-1.7b-saes` with base `Qwen/Qwen3-1.7B` and initial SAE ID `saes_Qwen_Qwen3-1.7B_batch_top_k/resid_post_layer_14/trainer_0`. The configuration supplies the actual hook, width and normalization; the menu label alone is not a compatibility test. Inspect metadata and splice evaluation before interpreting features. Source: `bistro/interp/sae_hub.py`.

#### Qwen3-1.7B-Base · L0–27 resid · TopK k100 32k (Qwen SAE-Res)

This kit preset resolves to `Qwen/SAE-Res-Qwen3-1.7B-Base-W32K-L0_100` with base `Qwen/Qwen3-1.7B-Base` and initial SAE ID `layer14.sae.pt`. The configuration supplies the actual hook, width and normalization; the menu label alone is not a compatibility test. Inspect metadata and splice evaluation before interpreting features. Source: `bistro/interp/sae_hub.py`.

#### Qwen3.5-2B-Base · L0–23 resid · TopK k50 32k (Qwen SAE-Res)

This kit preset resolves to `Qwen/SAE-Res-Qwen3.5-2B-Base-W32K-L0_50` with base `Qwen/Qwen3.5-2B-Base` and initial SAE ID `layer12.sae.pt`. The configuration supplies the actual hook, width and normalization; the menu label alone is not a compatibility test. Inspect metadata and splice evaluation before interpreting features. Source: `bistro/interp/sae_hub.py`.

#### Qwen3.5-2B · L0–23 resid · TopK k100 32k (Qwen SAE-Res, the QwenScope demo pairing)

This kit preset resolves to `Qwen/SAE-Res-Qwen3.5-2B-Base-W32K-L0_100` with base `Qwen/Qwen3.5-2B` and initial SAE ID `layer12.sae.pt`. The configuration supplies the actual hook, width and normalization; the menu label alone is not a compatibility test. Inspect metadata and splice evaluation before interpreting features. Source: `bistro/interp/sae_hub.py`.

#### custom (any Hub repo or local folder)

Load an explicitly specified supported SAE layout. Supply an unambiguous entry and matching base/hook; a tensor of the right width alone is not a compatible trained **dictionary**. Inspect conventions and splice evaluation.

### sae.sae-repo-or-local-folder

Alias: sae.sae-preset

### sae.load-sae

Alias: sae.sae-preset

### sae.model-sae-steering

Alias: sae.sae-preset

### sae.sae-id

A repository may contain separate autoencoders for several layers, widths or **sparsity** targets. Listing enumerates the supported entries; the ID chooses one file or folder, with the kit accepting an unambiguous suffix where supported. This is different from the base-model repository. Check the selected entry’s layer, hook and latent count before interpreting a feature number. Two SAEs can both have feature 100 without that index referring to the same direction or concept.

Typical: Choose an explicit listed entry and keep its full identifier with exported results.
Source: Kit `bistro/interp/sae.py`, `sae_ops.py` and [SAELens](https://github.com/decoderesearch/SAELens).

#### blocks.6.hook_resid_pre

This initial preset ID names GPT-2 block 6’s residual input dictionary. It is one repository-specific identifier; use List SAEs for the selected repository instead of carrying this ID into an unrelated **checkpoint**.

### sae.list-saes

Alias: sae.sae-id

### sae.base-model-repo

Alias: atelier.model

### sae.load-base-model

Alias: frame.load-model

### sae.hf-token-sae-tab

Alias: frame.hf-token

### sae.openrouter-api-key

Alias: frame.provider-key

### sae.steered-positions

Alias: bistro.chat-steered-positions

### sae.norm-preserving

Alias: bistro.norm-preserving-steering

### sae.detach-all-steering

Alias: bistro.detach-all-steering

### sae.thinking-mode

Alias: bistro.reasoning-thinking-inference

### sae.greedy

Alias: bistro.sample-do-sample

### sae.generated-tokens

Alias: bistro.max-new-tokens

### sae.steering-temperature

Alias: bistro.temperature

### sae.train-site

Alias: bistro.steering-site

### sae.sae-optimizer

Alias: atelier.optimizer

### sae.sae-seed

Alias: atelier.seed

### sae.sar-seed

Alias: atelier.seed

### sae.private-repository

Alias: atelier.hub_private

### sae.sae-hub-repo

Alias: atelier.hub_repo

### sae.push-last-trained-sae-to-hub

Alias: atelier.push

### sae.output-name

Alias: atelier.name

### sae.stop

Alias: bistro.stop

### sae.recipe

Alias: frame.recipe

### sae.apply

Alias: frame.recipe

### sae.save-as

Alias: frame.recipe

### sae.save-recipe-as

Alias: frame.recipe

### sae.save-recipe

Alias: frame.recipe

### sae.corpus

The **activation** corpus is a collection of internal vectors produced when the loaded model reads text at the selected SAE hook. The text source determines which features have a chance to fire. The kit accepts supported dataset shorthands, a Hub text source or pasted documents. These vectors are used for feature statistics, training and some later geometry tools. A narrow corpus can make useful features appear dead or create misleading similarities. Inspect source text and retain separate material for evaluation.

- A corpus dominated by one genre can make features of that genre appear common while leaving other useful directions unobserved. Neighbouring token activations are also correlated, so a thousand tokens from one passage are not a thousand independent contexts.
- Report both token and document coverage. If this corpus trains an SAE, reserve held-out documents for testing and use another source when claiming transfer. More stored rows improve coverage only when they add relevant variation; duplicating or repeatedly truncating the same beginnings can increase counts without improving evidence.

Typical: A representative source with diverse examples; use a small inspected corpus before scaling up.
Source: Kit `bistro/interp/sae.py`, `sae_ops.py` and [SAELens](https://github.com/decoderesearch/SAELens).

### sae.collect-activations-evaluate

Alias: sae.corpus

### sae.documents

This limits how many source documents are read for **activation** collection. More documents can cover more topics and reduce dependence on one passage, but add tokenization and model-forward work. A document count is not a token count: short lines and long articles contribute different numbers of retained positions. The context-per-document and total-activation caps also apply. Inspect the actual retained sample and source distribution rather than using the requested count as the denominator for every reported feature rate.

Typical: Enough varied documents to cover intended use, with reported actual tokens and documents.
Source: Kit `bistro/interp/sae.py`, `sae_ops.py` and [SAELens](https://github.com/decoderesearch/SAELens).

### sae.context-tokens

Each document is tokenized and admitted up to this context length for **activation** collection. Longer context can expose features that depend on earlier text, but costs more attention and intermediate memory. A short limit can overrepresent beginnings and miss later discourse. This does not extend the checkpoint’s supported context or choose how many activation rows are ultimately stored. Keep the extraction length fixed when comparing feature statistics, because changing it changes both context and the mix of positions.

Typical: A manageable representative context within the checkpoint’s supported window.
Source: Kit `bistro/interp/sae.py`, `sae_ops.py` and [SAELens](https://github.com/decoderesearch/SAELens).

### sae.activation-tokens

The stored corpus matrix has one **activation** vector per retained token position. This cap bounds its row count, which directly affects RAM and the amount of data used by feature statistics and training. Approximately N times activation width times bytes per value describes the dense matrix alone; feature-code and analysis buffers add more. A larger cap improves coverage only if the source is diverse. Report the actual retained count and any sampling policy when comparing activation rates.

Typical: A bounded first corpus, enlarged after measuring matrix and analysis memory.
Source: Kit `bistro/interp/sae.py`, `sae_ops.py` and [SAELens](https://github.com/decoderesearch/SAELens).

### sae.splice-eval-documents

Splice evaluation replaces the selected model **activation** with its SAE reconstruction and measures the resulting downstream loss or distribution change. A normalized recovery score compares this with both the original and a zero-ablation baseline, for example:

$$
(CE_0-CE_{SAE})/(CE_0-CE_{orig})
$$

Here **CEₒᵣᵢg** is original next-token cross-entropy, **CE₀** uses zero ablation at the hook, and **CEₛₐₑ** uses the reconstruction. The ratio measures recovery relative to the damage caused by zeroing, so a small denominator needs particular care.

It asks how much behaviour the **reconstruction** preserves on these documents. It is not a score of feature interpretability, and unstable baseline denominators can make ratios misleading. Use text distinct from training and report raw losses alongside normalized scores.

- **Cross-entropy** measures how much probability the model assigns to the observed next tokens; a reconstruction can look close in Euclidean distance yet damage those predictions. The zero-ablation baseline asks what happens if the hook contribution is removed.
- Recovery compares how much damage reconstruction avoids relative to that baseline. If the original and zeroed losses are nearly equal, the denominator is small and a normalized ratio can fluctuate dramatically. Retain raw original, zeroed and reconstructed losses, along with actual held-out documents and token counts, before comparing recovery numbers.

Typical: Several independent held-out documents; inspect both recovery and raw loss differences.
Source: Kit `bistro/interp/sae.py`, `sae_ops.py` and [SAELens](https://github.com/decoderesearch/SAELens).

### sae.feature

A feature index selects one learned latent coordinate in the current SAE. The dashboard shows where it activates in the collected corpus and how its decoder direction affects output-related measures. “Alive” means observed activity in this sample, not universal usefulness. Ranking by density, peak or rarity emphasizes different evidence and can miss features absent from the corpus. Indices have meaning only within this exact SAE; changing checkpoints or retraining can permute or change them.

A high **activation** is evidence that this encoder coordinate responds under these conditions. Its decoder direction is a separate object that can affect downstream computation when added.

- The two roles need not isolate one human concept perfectly. Check ordinary counterexamples: if the hypothesis is a language, test other languages, names, punctuation and scripts that may have co-occurred in top examples.
- If the hypothesis is a grammatical relation, match vocabulary and sentence length. Save the SAE identity and evidence, because another training run can assign a different feature number to a related pattern.

Typical: Inspect top activating examples plus counterexamples before assigning a semantic label.
Source: Kit `bistro/interp/sae.py`, `sae_ops.py` and [SAELens](https://github.com/decoderesearch/SAELens).

#### by index

Read the exact latent number. Retain the SAE identifier because an index is not portable across dictionaries.

#### random alive

Sample among features with observed nonzero activity. This avoids deliberate peak selection but still depends on the corpus.

#### densest

Choose by the fraction of sampled positions with activity. Common firing can reflect broad syntax or artifacts rather than a clean concept.

#### strongest

Choose by the observed **activation** magnitude rule. A large peak can come from one outlier, so inspect multiple examples.

#### rarest alive

Choose an infrequently active observed feature. Its interpretation may rest on very few examples; report the actual support count.

### sae.show-feature

Alias: sae.feature

### sae.pick

Alias: sae.feature

### sae.explainer-model

Automatic feature explanation sends selected **activation** examples and context through the configured external explainer. That model proposes a verbal interpretation; it does not prove the feature’s causal role or see every possible input. Top examples alone can encourage an overly specific story. Inspect low-activation counterexamples, alternative hypotheses and new prompts, and use intervention evidence separately. The selected external provider can receive the supplied snippets through this path, so choose source material suitable for that intended request.

Typical: A small set of clear examples with contrasting cases; treat the returned label as a hypothesis.
Source: Kit `bistro/interp/sae.py`, `sae_ops.py` and [SAELens](https://github.com/decoderesearch/SAELens).

### sae.explain-feature

Alias: sae.explainer-model

### sae.feature-steering-mode

A feature direction can be added to an **activation**, adjusted toward a target code value, or used for projection removal. These are different interventions. The kit scales addition and clamping by the largest observed activation when available; before collection that scale defaults differently. Ablation here removes the projection onto the decoder direction rather than simply setting the SAE code to zero. Decoder directions need not be orthogonal, so an edit can affect other features and downstream behaviour.

- A decoder reconstructs by adding contributions, but the decoder directions are generally not an orthogonal basis. Removing one projection can therefore remove components used by several codes; clamping one inferred code can also perturb other inferred codes after re-encoding.
- This is a reason to test **specificity**, meaning whether the intended effect occurs without large unrelated changes. Compare no edit, the selected edit and matched controls on new prompts. Record the exact mode and peak-scaling convention rather than summarizing all three interventions as “turning a feature up.”

Typical: One feature and a zero-strength comparison before combining interventions.
Source: Kit `bistro/interp/sae.py`, `sae_ops.py` and [SAELens](https://github.com/decoderesearch/SAELens).

#### add

Add a multiple of the selected decoder direction, scaled by the kit’s observed-peak convention. It changes the residual even when the feature was not naturally active.

#### clamp

Adjust along the decoder direction by the difference between a target scaled code value and the measured SAE code. Correlated directions mean this does not independently set every latent.

#### ablate

Remove the **activation**’s projection onto the normalized decoder direction. This geometric projection removal differs from editing only one sparse code and decoding it.

### sae.steer-chat-with-feature

Alias: sae.feature-steering-mode

### sae.steering-strength

The feature edit uses a numeric coefficient together with a decoder direction and its observed scale. The Light/Medium/Strong presets use the kit’s QwenScope-derived rate-gap rule when comparison data exist, with fallback strengths otherwise. Their names are not universal behavioural intensities. A large coefficient can damage unrelated outputs, and a tiny corpus can underestimate the natural peak. Inspect the resolved **alpha** and norm ratio, include an unsteered run and try prompts outside the selection examples.

An **activation**-rate gap is the difference in how often a code is positive across two sampled texts. It is not a difference in causal influence or a calibrated probability that a feature is responsible for the texts’ meaning.

- A preset based on that gap is a convenience rule for choosing a coefficient, with a fallback when the comparison is absent. Inspect actual rates, retained-position counts and the resolved alpha.
- A large edit based on a tiny denominator can be especially misleading. Include a numeric custom sweep before drawing a broader conclusion.

Typical: Custom small strengths first; inspect the resolved value whenever applying a preset.
Source: Kit `bistro/interp/scope.py`: strength.

#### Custom

Use the numeric coefficient supplied by the user. Its effect still depends on direction norm, observed peak and hook.

#### Light

Use the kit’s smallest preset multiplier, based on comparison rate gap where available and fallback scale otherwise. Read the resolved value.

#### Medium

Use the middle preset multiplier. It is a convenience rule derived from the comparison, not a measured guarantee of moderate behavioural change.

#### Strong

Use the largest preset multiplier. Inspect fluency and unrelated prompts; large internal edits can swamp the original representation.

### sae.feature-strength

Alias: sae.steering-strength

### sae.also-steer-generated-tokens

Explicit token indices normally refer to fixed positions in the formatted sequence. This switch additionally includes generated positions so the feature edit continues as the reply grows. It therefore changes an input-position intervention into a continuing output intervention. The later tokens can reflect both an altered prompt **cache** and repeated new edits. Preview the token selection first, then compare with the fixed-position-only run. This switch does not increase the maximum generated-token allowance or change the feature direction itself.

Typical: Off for a localized position experiment; on only when continuing intervention is intended.
Source: Kit `bistro/interp/sae.py`, `sae_ops.py` and [SAELens](https://github.com/decoderesearch/SAELens).

### sae.steering-prompt

The comparison runs the same prompt with and without the selected feature edit. Formatting determines token indices and can change the model’s behaviour before steering. Greedy decoding gives a useful stable baseline; sampling requires controlled seeds and repeated runs to separate random variation from an edit effect. The position preview shows where hooks will act after templating. Inspect token probabilities and complete text, including undesirable changes. A single favourable example is a demonstration, not a general efficacy evaluation.

Typical: A small set of held-out prompts, zero intervention and explicit positions.
Source: Kit `bistro/interp/sae.py`, `sae_ops.py` and [SAELens](https://github.com/decoderesearch/SAELens).

### sae.apply-chat-template

Alias: sae.steering-prompt

### sae.preview-positions

Alias: sae.steering-prompt

### sae.generate-original-vs-steered

Alias: sae.steering-prompt

### sae.text-a

The two-text comparison measures how often each feature is active across retained token positions in A and B. A rate gap $|r_A-r_B|$ highlights differential firing, not a causal explanation of the texts’ difference. Length, syntax, token identities and **context** positions can confound the comparison. Matching the texts on irrelevant properties helps; exclusions change the denominator and therefore the question. Inspect examples and actual retained counts before treating the highest-ranked feature as a concept detector.

Typical: Matched texts differing in one intended property, followed by new examples.
Source: Kit `bistro/interp/sae.py`, `sae_ops.py` and [SAELens](https://github.com/decoderesearch/SAELens).

### sae.text-b

Alias: sae.text-a

### sae.compare-texts

Alias: sae.text-a

### sae.comparison-layers

An SAE is fitted to a particular layer. Comparing several layers may require loading corresponding sibling SAEs from the same repository, using supported naming conventions. This field accepts explicit indices or ranges; empty uses the loaded layer. A higher layer number is not automatically more semantic, and features cannot be matched by index alone across layers. More layers add loading and forward/encoding work. Inspect each resolved SAE and sample count so a missing sibling is not mistaken for an absent concept.

Typical: The loaded layer first, then a small explicit list of supported sibling layers.
Source: Kit `bistro/interp/sae.py`, `sae_ops.py` and [SAELens](https://github.com/decoderesearch/SAELens).

### sae.top-k-per-layer

This limits how many features are retained from each layer after ranking the two-text **activation**-rate gaps. It changes the displayed candidate set, not the SAE encoder’s internal TopK sparsity. Raising it exposes more weak differences and makes chance patterns easier to find; lowering it can hide useful alternatives. Inspect actual rate values and support counts rather than only rank. Features selected on these texts should be tested on other examples before assigning a stable interpretation.

Typical: A small list such as 8–16 per layer for inspection.
Source: Kit `bistro/interp/sae.py`, `sae_ops.py` and [SAELens](https://github.com/decoderesearch/SAELens).

### sae.skip-first-token

These exclusions change which positions enter the two-text rate comparison. Dropping the first token can reduce beginning-of-sequence artifacts; removing shared tokens or a shared prefix emphasizes nonshared text. The remaining denominators can become small or unequal, and removing common words can remove a meaningful contextual difference as well. These are analysis choices, not automatic confound removal. Report retained counts and compare with exclusions off before claiming a feature separates the intended concept.

Typical: Inspect the retained tokens under each exclusion; change one rule at a time.
Source: Kit `bistro/interp/sae.py`, `sae_ops.py` and [SAELens](https://github.com/decoderesearch/SAELens).

### sae.remove-common-tokens

Alias: sae.skip-first-token

### sae.remove-shared-prefix

Alias: sae.skip-first-token

### sae.behaviour

SAR tests whether selected feature contributions combine additively in a specific downstream behaviour. The behaviour here is a target-minus-foil next-token logit difference:

$$
g=z_{target}-z_{foil}
$$

Here **zₜₐᵣgₑₜ** and **zfₒᵢₗ** are the raw next-token scores of the selected target and comparison token. **g** is their difference, the scalar behaviour replayed under feature coalitions. It is a logit difference rather than an answer-level semantic score.

A prompt and two correctly tokenized alternatives define that measurement; multi-token strings require care because the readout is token-based. Preset prompts supply examples, not universal language tests. SAR then replays keep/remove coalitions and fits low-order predictors. A low residual applies to this intervention set and readout, not to all semantic effects.

- An **additive predictor** models the readout as an intercept plus separate effects of each retained contribution. A pairwise predictor also allows products of two keep indicators. SAR measures what those fits miss on held-out coalitions, normalized by held-out variation in the readout.
- This is an intervention experiment inside a selected subspace, not an ordinary prediction benchmark over unmodified texts. If the readout barely varies, normalized residuals are unstable. Check the affine-readout sanity control and raw variance before interpreting a low or high SAR as a property of SAE semantics.

Typical: Use a known prompt with single-token target and foil, including the tokenizer’s space convention.
Source: [Ma, Mei and Sala, SAE Additivity Residuals](https://arxiv.org/abs/2610.21261) and kit `sar.py`.

#### copying · A B A → B vs C (SAR paper)

Use the kit’s name-copying prompts and target/foil alternatives from the SAR example set. Check that names map to the intended single tokens in the selected **tokenizer** before comparing feature coalitions.

#### subject–verb agreement

Measure the selected agreement-token contrast on the supplied prompts. This is a specific next-token readout, not an exhaustive grammar evaluation or an isolated agreement mechanism.

#### gendered pronoun

Use the preset pronoun logit contrasts. Names, stereotypes and wording can confound a reading; retain the exact prompts and do not generalize this small test into a complete account of gender representation.

#### indirect object (IOI)

Use the supplied indirect-object name contrasts. Check tokenization and the intended recipient in each prompt. A small IOI **template** set does not cover all coreference or semantic-role behaviour.

#### custom

Define the exact prompt and target-minus-foil token readout in the fields below. Inspect token IDs and unmodified logits before spending the coalition-replay budget.

### sae.sar-prompt

Alias: sae.behaviour

### sae.target-token

Alias: sae.behaviour

### sae.foil-token

Alias: sae.behaviour

### sae.measure-sar

Alias: sae.behaviour

### sae.selected-features-k

SAR varies K selected feature contributions while keeping unselected contributions and the **reconstruction** error in place. A first-order fit needs an intercept and K terms; a pairwise fit needs $1+K+K(K-1)/2$ coefficients. Increasing K grows the pairwise problem quadratically and requires more informative coalitions to avoid a poorly determined fit. It also changes the intervention set, so scores at different K do not describe precisely the same question. Inspect held-out variance and fit rank.

For K=8, the pairwise design has one intercept, eight first-order terms and twenty-eight pair terms, thirty-seven coefficients in total. A fitting set smaller than that cannot identify a generic full-**rank** pairwise fit, and correlated or repeated masks can make the effective rank smaller still.

- More coefficients can reduce training error without improving held-out ordering.
- Keep enough masks unseen during fitting, inspect design rank and compare pairwise improvement with its added complexity. Changing K also changes which contributions are perturbed, so it is not merely a more precise estimate of the same experiment.

Typical: Start near K=8 with more fitting coalitions than pairwise coefficients.
Source: [Ma, Mei and Sala, SAE Additivity Residuals](https://arxiv.org/abs/2610.21261) and kit `sar.py`.

### sae.task-prompts

The summary averages SAR measurements over this many prompts from the selected behaviour set. More prompts can reveal whether a result depends on a single lexical example, at extra model-replay cost for every coalition. Prompts drawn from the same **template** are still related observations. Keep target/foil tokenization and feature-selection rules consistent, and inspect per-prompt results before reporting an average. A summary over copying examples does not establish compositionality on unrelated behaviours or natural conversation.

Typical: Several prompts with visible per-prompt results, then expand for a substantive comparison.
Source: [Ma, Mei and Sala, SAE Additivity Residuals](https://arxiv.org/abs/2610.21261) and kit `sar.py`.

### sae.coalitions-m

A coalition is a sampled keep/remove mask over the selected feature contributions. Some masks fit the first-order and pairwise models; the rest test their predictions. More masks add replay computation and can stabilize estimates. The fitting count must stay below the total and be adequate for the coefficient count, while the held-out portion must be large enough to measure error. Reusing test masks to choose settings makes them development material. Inspect fit **rank** and held-out behaviour variance before interpreting normalized residuals.

Typical: For K=8, the paper demo uses 104 fitting masks out of 144; larger K needs more.
Source: [Ma, Mei and Sala, SAE Additivity Residuals](https://arxiv.org/abs/2610.21261) and kit `sar.py`.

### sae.fitting-coalitions

Alias: sae.coalitions-m

### sae.keep-probability-p

Each selected contribution is independently retained with **probability** p when drawing a coalition. At one half, masks explore a balanced mix of presence and absence. Values near zero or one concentrate on mostly removed or mostly retained sets and leave less evidence for many interactions. Changing p changes the distribution over which SAR is measured, so residuals across probabilities answer different questions. Keep the mask seed and fit/held-out split recorded, and avoid degenerate readouts with almost no variance.

Typical: 0.5 for a balanced baseline.
Source: [Ma, Mei and Sala, SAE Additivity Residuals](https://arxiv.org/abs/2610.21261) and kit `sar.py`.

### sae.prepend-bos

Some checkpoints expect a beginning-of-sequence marker before ordinary text. The SAR reference setup prepends that marker, or its configured substitute where needed, before measuring the last-token behaviour. This changes token positions and can affect activations even when the visible prompt is identical. It is separate from chat templating. Match the **checkpoint** and reference procedure, inspect token IDs, and keep the setting fixed across the SAE and rotation controls so a formatting difference does not masquerade as a compositionality effect.

Typical: Follow the tested checkpoint convention and inspect the actual prefix.
Source: [Ma, Mei and Sala, SAE Additivity Residuals](https://arxiv.org/abs/2610.21261) and kit `sar.py`.

### sae.rotation-control

The SAR rotation control mixes the selected contributions through a random transformation that preserves their span and total sum. The unmodified combined representation is preserved, while the coordinate system used for keep/remove interventions changes. This helps distinguish properties of learned SAE coordinates from properties of downstream computation on that subspace. It does not turn one random rotation into a universal null distribution. Keep seeds and compare the affine-readout sanity check; repeat controls for conclusions beyond a demonstration.

- The rotation is **sum-preserving**: the total selected contribution remains the same when every rotated component is included. However, retaining only a subset creates different intermediate edits because the coordinates have changed. This makes the control more informative than comparing a completely unrelated subspace.
- If learned coordinates yield lower residuals than rotated ones, that supports a statement about compositionality under this readout and sampling distribution. It does not prove each coordinate has a single semantic meaning. Repeat random seeds and inspect per-prompt outcomes before generalizing the comparison.

Typical: On for an interpretable SAR comparison, with the same prompts and coalition settings.
Source: [Ma, Mei and Sala, SAE Additivity Residuals](https://arxiv.org/abs/2610.21261) and kit `sar.py`.

### sae.probe-text

A probe text produces per-token SAE codes using the loaded model and hook. Colour shows the selected feature’s **activation** under this dictionary; a token’s strongest feature can be inspected separately. This lets you test a proposed interpretation on examples beyond the collected top activations. A zero code on one wording does not prove the model lacks the concept, and high activity does not prove the feature represents only that concept. Try controlled paraphrases, counterexamples and unrelated text.

Typical: Several positive examples and matched counterexamples after forming a feature hypothesis.
Source: Kit `bistro/interp/sae.py`, `sae_ops.py` and [SAELens](https://github.com/decoderesearch/SAELens).

### sae.probe

Alias: sae.probe-text

### sae.atlas-geometry

The atlas draws a low-dimensional view of feature similarities. Decoder geometry compares learned direction cosines; co-**activation** compares firing patterns in the collected corpus. These are different notions of closeness, and a projection can distort either. Nearby points are candidates for inspection, not proof of a shared semantic mechanism. The corpus can make unrelated directions co-fire or leave meaningful features absent. Inspect original similarities and examples before assigning meaning to a visible cluster or path.

Typical: Compare both views on a fixed corpus and selected feature set.
Source: Kit `bistro/interp/sae.py`, `sae_ops.py` and [SAELens](https://github.com/decoderesearch/SAELens).

#### decoder geometry

Compare normalized decoder directions by cosine similarity. This is weight-space geometry and need not predict when features co-activate.

#### co-activation

Compare feature firing patterns over sampled activations. Similarity depends on the corpus, retained positions and sparse-code selection.

### sae.build-atlas

Alias: sae.atlas-geometry

### sae.atlas-features

The atlas includes a bounded set of observed features, initially prioritizing alive/dense candidates through the kit’s selection rule. More points can improve coverage but increase similarity computation, graph work and visual crowding. Features absent from the selected set have not been shown to be unrelated to the displayed clusters. Keep the selection policy and corpus fixed when comparing geometries. A sparse map is a view of an admitted sample, not the full latent **dictionary**’s canonical organization.

Typical: A few hundred inspectable features before increasing the map size.
Source: Kit `bistro/interp/sae.py`, `sae_ops.py` and [SAELens](https://github.com/decoderesearch/SAELens).

### sae.graph-neighbours-k

A similarity graph connects each selected feature to a bounded number of neighbours. This count affects graph connectivity and the geometry used by downstream layout or analysis. Too few neighbours can fragment the graph; too many can join weakly related regions and obscure local structure. It is separate from encoder **sparsity** and the number of displayed features. Inspect connected components and original similarities before interpreting the projected distance between clusters as a meaningful separation.

Typical: A modest local neighbourhood; compare nearby counts for layout stability.
Source: Kit `bistro/interp/sae.py`, `sae_ops.py` and [SAELens](https://github.com/decoderesearch/SAELens).

### sae.atlas-clusters

K-means groups the selected feature representation into this many clusters for colouring. It imposes a partition even when no natural discrete groups exist. Increasing the count creates smaller regions; decreasing it merges them. The answer depends on geometry, scaling, sampled features and initialization, so colour should guide inspection rather than serve as a semantic label. Check representative activating examples and whether clusters remain stable across reasonable settings before drawing a conclusion about the **dictionary**.

Typical: A small readable number, tested against nearby values and both atlas geometries.
Source: Kit `bistro/interp/sae.py`, `sae_ops.py` and [SAELens](https://github.com/decoderesearch/SAELens).

### sae.sae-recipe

A training recipe fills several coupled SAE settings from an identified implementation or published configuration. **Sparsity** coefficients depend on normalization, architecture and token budget; copying only lambda or k is not an equivalent recipe. The kit’s small local run can test a procedure without reproducing a large published training result. Inspect every changed field, input hook, actual sample size and held-out reconstruction. The None entry retains current settings and is distinct from resetting every dial or loading a saved module Recipe.

Typical: Use one coherent sourced configuration, then record any departures.
Source: Kit `bistro/interp/sae_train.py`; [SAELens](https://github.com/decoderesearch/SAELens) and [dictionary_learning](https://github.com/saprmarks/dictionary_learning).

#### SAELens tutorial · standard L1 (TinyStories-1L mlp_out)

The local recipe sets arch = relu; expansion = 16; lam = 5.0; lr = 5e-05; normalize = expected_average_only_in; batch = 4096. Zero learning rate requests the architecture’s automatic rule. These are coupled configuration values, not evidence that a small local run reproduces a published large-token result. Inspect changed fields and evaluate actual held-out sparsity/reconstruction. Source: `bistro/interp/sae_recipes.py` and its cited library implementations.

#### SAELens · BatchTopK (SOTA, easy)

The local recipe sets arch = batchtopk; expansion = 16; k = 100; lr = 0.0; normalize = expected_average_only_in. Zero learning rate requests the architecture’s automatic rule. These are coupled configuration values, not evidence that a small local run reproduces a published large-token result. Inspect changed fields and evaluate actual held-out sparsity/reconstruction. Source: `bistro/interp/sae_recipes.py` and its cited library implementations.

#### dictionary_learning · BatchTopK (demo default)

The local recipe sets arch = batchtopk; expansion = 16; k = 80; lr = 0.0; normalize = unit_mean_squared_norm. Zero learning rate requests the architecture’s automatic rule. These are coupled configuration values, not evidence that a small local run reproduces a published large-token result. Inspect changed fields and evaluate actual held-out sparsity/reconstruction. Source: `bistro/interp/sae_recipes.py` and its cited library implementations.

#### dictionary_learning · TopK (Gao et al.)

The local recipe sets arch = topk; expansion = 16; k = 80; lr = 0.0; normalize = unit_mean_squared_norm. Zero learning rate requests the architecture’s automatic rule. These are coupled configuration values, not evidence that a small local run reproduces a published large-token result. Inspect changed fields and evaluate actual held-out sparsity/reconstruction. Source: `bistro/interp/sae_recipes.py` and its cited library implementations.

#### dictionary_learning · Matryoshka BatchTopK

The local recipe sets arch = matryoshka; expansion = 16; k = 80; lr = 0.0; normalize = unit_mean_squared_norm. Zero learning rate requests the architecture’s automatic rule. These are coupled configuration values, not evidence that a small local run reproduces a published large-token result. Inspect changed fields and evaluate actual held-out sparsity/reconstruction. Source: `bistro/interp/sae_recipes.py` and its cited library implementations.

#### Anthropic Jan-2025 · JumpReLU tanh (SAELens)

The local recipe sets arch = jumprelu; expansion = 16; lam = 5.0; lr = 0.0; normalize = expected_average_only_in; jump_mode = tanh; bandwidth = 2.0; theta0 = 0.1. Zero learning rate requests the architecture’s automatic rule. These are coupled configuration values, not evidence that a small local run reproduces a published large-token result. Inspect changed fields and evaluate actual held-out sparsity/reconstruction. Source: `bistro/interp/sae_recipes.py` and its cited library implementations.

#### DeepMind · JumpReLU step (SAELens)

The local recipe sets arch = jumprelu; expansion = 16; lam = 5.0; lr = 0.0; normalize = expected_average_only_in; jump_mode = step; bandwidth = 0.01; theta0 = 0.01. Zero learning rate requests the architecture’s automatic rule. These are coupled configuration values, not evidence that a small local run reproduces a published large-token result. Inspect changed fields and evaluate actual held-out sparsity/reconstruction. Source: `bistro/interp/sae_recipes.py` and its cited library implementations.

#### Gemma Scope 2 · JumpReLU quadratic L0 (SAELens)

The local recipe sets arch = jumprelu; expansion = 16; k = 30; lam = 5.0; lr = 0.0; normalize = expected_average_only_in; jump_mode = quadratic; bandwidth = 0.01; theta0 = 0.01. Zero learning rate requests the architecture’s automatic rule. These are coupled configuration values, not evidence that a small local run reproduces a published large-token result. Inspect changed fields and evaluate actual held-out sparsity/reconstruction. Source: `bistro/interp/sae_recipes.py` and its cited library implementations.

#### dictionary_learning · JumpReLU (target L0)

The local recipe sets arch = jumprelu; expansion = 16; k = 80; lam = 1.0; lr = 7e-05; normalize = unit_mean_squared_norm; jump_mode = target; bandwidth = 0.001; theta0 = 0.001; beta1 = 0.0. Zero learning rate requests the architecture’s automatic rule. These are coupled configuration values, not evidence that a small local run reproduces a published large-token result. Inspect changed fields and evaluate actual held-out sparsity/reconstruction. Source: `bistro/interp/sae_recipes.py` and its cited library implementations.

#### Anthropic Apr-2024 · standard L1 (dictionary_learning)

The local recipe sets arch = relu; expansion = 16; lam = 0.03; lr = 5e-05; normalize = unit_mean_squared_norm. Zero learning rate requests the architecture’s automatic rule. These are coupled configuration values, not evidence that a small local run reproduces a published large-token result. Inspect changed fields and evaluate actual held-out sparsity/reconstruction. Source: `bistro/interp/sae_recipes.py` and its cited library implementations.

#### Rajamanoharan 2024 · gated (dictionary_learning)

The local recipe sets arch = gated; expansion = 16; lam = 0.024; lr = 5e-05; normalize = unit_mean_squared_norm. Zero learning rate requests the architecture’s automatic rule. These are coupled configuration values, not evidence that a small local run reproduces a published large-token result. Inspect changed fields and evaluate actual held-out sparsity/reconstruction. Source: `bistro/interp/sae_recipes.py` and its cited library implementations.

#### none (keep current settings)

Keep current SAE training controls rather than applying a published recipe. This is distinct from restoring module Defaults or a saved user Recipe. Inspect the current normalization and architecture before reusing a **sparsity** coefficient.

### sae.training-data

SAE training can learn from original model activations, from the reconstruction residual of an existing SAE, or from an existing **dictionary**’s decoder directions. These are different data spaces. A residual stack learns what the first SAE missed; a meta-SAE studies structure in its dictionary rather than ordinary token activations. Matching dimensions does not make their feature meanings interchangeable. Keep the upstream SAE and corpus fixed, and evaluate the complete stack or analysis target rather than only the newly trained component.

Typical: Original model activations for a first SAE.
Source: Kit `bistro/interp/sae_train.py`; [SAELens](https://github.com/decoderesearch/SAELens) and [dictionary_learning](https://github.com/saprmarks/dictionary_learning).

#### model activations (layer · site)

Encode real token activations from the selected model hook. Their corpus and normalization define the training distribution.

#### residual stack (x − SAE(x) of the loaded SAE)

Train on errors left by the loaded SAE. Evaluate the sum of the first reconstruction and the residual reconstruction; the second **dictionary** alone represents a different space.

#### meta-SAE (decoder rows of the loaded SAE)

Train on the loaded **dictionary**’s decoder directions. This studies dictionary structure, not the same distribution as token activations; retain upstream feature identities.

### sae.sae-architecture

The encoder maps an **activation** x to sparse codes f, and the decoder reconstructs the original vector:

$$
\hat x=fD+b
$$

Here **x̂** is the reconstructed activation, **f** is the sparse code vector, **D** contains decoder directions, and **b** is the decoder bias. Each nonzero code contributes its scaled direction to the reconstruction.

Architectures differ in how codes become sparse and which auxiliary losses train them. **Sparsity** is a trade-off with reconstruction fidelity, not a guarantee of interpretable features. Compare held-out reconstruction, active-code count and downstream splice effects at matched sparsity. Keep normalization and corpus fixed; a lower reconstruction error from a denser representation is not automatically a better sparse explanation.

- The central trade-off can be plotted as **reconstruction versus sparsity**. Fraction of variance unexplained describes the reconstruction side, while mean L0 counts active codes per token. One architecture may reconstruct better simply because it uses more active codes.
- Compare at similar measured L0 and retain dead-feature counts, not only a nominal target. Downstream splice evaluation adds another question: whether the approximation preserves useful model behaviour. Feature interpretation and causal specificity need further tests beyond both curves, even when the dictionary has a plausible architecture name.

Typical: BatchTopK or a simple ReLU baseline, with a small measured corpus.
Source: Kit `bistro/interp/sae_train.py`; [SAELens](https://github.com/decoderesearch/SAELens) and [dictionary_learning](https://github.com/saprmarks/dictionary_learning).

#### relu

Use rectified linear codes and a decoder-norm-weighted L1 penalty: 

$$
L=\lVert x-\hat x\rVert^2+\lambda\sum_i f_i\lVert d_i\rVert
$$

Here **x** is the original activation, **x̂** its reconstruction, **fᵢ** a nonnegative code, **dᵢ** its decoder direction, and **λ** the sparsity coefficient. The first term penalizes reconstruction error and the second penalizes weighted code activity.

Lambda controls a reconstruction/**sparsity** trade-off, so actual active count must be measured. Source: SAELens and Anthropic April-2024 recipe.

#### gated

Separate the decision to activate a feature from its positive magnitude, with an auxiliary **reconstruction** path. This aims to reduce shrinkage from directly penalizing feature magnitudes, but adds parameters and a coupled objective. Compare at matched active-code count. Source: [Rajamanoharan et al.](https://arxiv.org/abs/2404.16014).

#### topk

Keep the k largest eligible feature activations per token and train reconstruction, with the kit’s AuxK and optional k annealing. This directly controls per-token **sparsity** during training, subject to actual positive activations. It does not by itself prove features are monosemantic. Source: [Gao et al.](https://arxiv.org/abs/2406.04093).

#### batchtopk

Keep a shared budget of approximately batch-size times k activations across a batch. Individual tokens can therefore use different counts. The saved inference form uses the learned **threshold** convention, so inference counts need not be exactly k per token. Source: [Bussmann et al.](https://arxiv.org/abs/2412.06410).

#### matryoshka

Train nested **dictionary** prefixes with reconstruction losses at multiple widths. Smaller prefixes must remain useful while larger ones add capacity. This changes the objective and can encourage feature hedging; inspect every prefix rather than only the full dictionary. Source: [Bussmann et al.](https://arxiv.org/abs/2503.17547).

#### jumprelu

Use thresholded positive codes:

$$
f_i=z_i H(z_i-\theta_i)
$$

Here **zᵢ** is a feature’s pre-activation, **θᵢ** its learned threshold, and **H** is zero below the threshold and one above it. **fᵢ** is the resulting code. The trainer supplies a surrogate derivative for learning through this hard switch.

The thresholds are learned and nonnegative. The discontinuous threshold is trained using a specified surrogate **gradient**, and the chosen sparsity loss controls activity. Bandwidth, threshold initialization and normalization are coupled. Source: [Rajamanoharan et al.](https://arxiv.org/abs/2407.14435).

#### archetypal

Constrain decoder atoms near a convex combination of fixed **activation** centroids, with a bounded relaxation term. This anchors dictionary geometry differently from a free decoder and adds centroid construction work. The relaxation dial controls how far atoms may depart. Source: [Fel et al.](https://arxiv.org/abs/2502.12892).

### sae.latents-d-sae

Dictionary width is the number M of available feature directions, not how many fire on a token. Larger widths can split patterns into more specialized directions but increase encoder/decoder weights, **optimizer state** and code-computation costs. A wider dictionary can also contain more inactive or redundant features when the corpus is small. Keep active-code budget k or measured L0 visible when comparing widths, and measure held-out reconstruction and downstream splice effects rather than counting named features.

- A model activation of width d can be represented using a dictionary wider than d, called **overcomplete** because it has more candidate directions than the input has coordinates. Sparsity chooses a small subset for each example. Width therefore increases the choices available without making all of them active together.
- It can also encourage redundant or rarely used directions if token coverage is weak. Track actual nonzero codes and top examples on held-out documents. A larger dictionary and a larger active count are two distinct increases in representational freedom.

Typical: A modest expansion for a first local run; increase only with enough diverse tokens.
Source: Kit `bistro/interp/sae_train.py`; [SAELens](https://github.com/decoderesearch/SAELens) and [dictionary_learning](https://github.com/saprmarks/dictionary_learning).

### sae.active-latents-k

This is the **sparsity** budget for TopK-family training, or the target active count for supported JumpReLU losses. Per-token TopK and batch-wide TopK enforce different rules: batch methods let some tokens use more codes and others fewer. Increasing k usually improves reconstruction while making the representation less sparse. It also changes the number of contributions used by later feature analyses. Report measured mean active count L0 on held-out tokens, because a requested target and actual inference sparsity can differ.

- The notation **L0** counts nonzero coordinates; despite its name it is a count, not an ordinary smooth norm. A target k=32 means roughly thirty-two admitted contributions under the relevant rule, not thirty-two model tokens or layers. Batch-wide selection can allocate many more codes to one difficult activation than to another.
- At inference a thresholded form may only approximate the training average. Inspect its distribution across tokens, not only the mean, especially if a few outliers use most of the budget. Keep these differences explicit when comparing TopK with JumpReLU.

Typical: 32–100 as an exploration range, assessed at fixed dictionary width and corpus.
Source: Kit `bistro/interp/sae_train.py`; [SAELens](https://github.com/decoderesearch/SAELens) and [dictionary_learning](https://github.com/saprmarks/dictionary_learning).

### sae.sparsity-coefficient

Lambda weighs the penalty that encourages sparse codes. ReLU/gated losses use decoder-norm-weighted L1 terms; JumpReLU uses the selected L0-related penalty; TopK-family sparsity is controlled by k instead. A larger lambda can reduce activity but worsen reconstruction or leave many dead features. Its numeric scale depends strongly on **activation** normalization, so copying lambda alone from another recipe is misleading. Compare reconstruction and actual L0 together, and retain the full loss formula and normalization with the result.

A **sparsity** penalty competes with reconstruction: suppressing a code can save penalty while losing information needed to rebuild x. Decoder-norm weighting matters because a code’s numeric magnitude can be traded against its decoder direction’s scale.

- An unweighted comparison can reward a rescaling rather than a truly sparser explanation. The appropriate coefficient therefore belongs with normalization, decoder constraints and architecture.
- A useful sweep examines held-out L0 and reconstruction together, then checks whether interesting features remain supported by enough examples to interpret. Do not select the largest penalty merely because it makes the map look cleaner.

Typical: Use the value from the chosen coherent recipe, not a cross-architecture default.
Source: Kit `bistro/interp/sae_train.py`; [SAELens](https://github.com/decoderesearch/SAELens) and [dictionary_learning](https://github.com/saprmarks/dictionary_learning).

### sae.sae-learning-rate

This sets the peak step scale for training the **dictionary** and encoder. Zero requests the kit’s architecture-dependent default: its TopK-family rule scales with dictionary width, while other architectures have their stated defaults. A larger rate can learn faster or destabilize features and thresholds; a smaller rate may require more token exposure. The selected scheduler modifies it over updates. Compare held-out reconstruction and dead-feature rates rather than choosing the rate that gives the steepest initial training-loss drop.

Typical: 0 for the supplied architecture rule; record the resolved numeric rate.
Source: Kit `bistro/interp/sae_train.py`; [SAELens](https://github.com/decoderesearch/SAELens) and [dictionary_learning](https://github.com/saprmarks/dictionary_learning).

### sae.batch-tokens

An SAE training row is an **activation** vector from one token position. This batch count determines how many such vectors contribute to each optimizer update. It differs from language-model training batches of whole sequences. Larger batches need more feature-code memory and can change BatchTopK allocation because its sparse budget is shared across the batch. Smaller batches make gradient and sparsity statistics noisier. Keep token exposure and update count recorded when changing this dial so the comparison does not silently change duration.

Typical: A batch that fits the selected dictionary width; measure code-buffer memory before increasing it.
Source: Kit `bistro/interp/sae_train.py`; [SAELens](https://github.com/decoderesearch/SAELens) and [dictionary_learning](https://github.com/saprmarks/dictionary_learning).

### sae.epochs-over-tokens

An epoch repeats the stored training **activation** rows once. More epochs mean more updates on the same sample, not more varied language-model contexts. A small corpus can become well reconstructed while unseen activations remain poor, especially with a wide dictionary. Reserve held-out rows through the trainer’s split and inspect whether reconstruction and sparsity transfer. For a meaningful distribution test, also reserve whole documents or sources because neighbouring token vectors in one passage are strongly related.

Typical: One short run first; prefer more diverse data over many repetitions of a tiny sample.
Source: Kit `bistro/interp/sae_train.py`; [SAELens](https://github.com/decoderesearch/SAELens) and [dictionary_learning](https://github.com/saprmarks/dictionary_learning).

### sae.activation-normalization

**Activation** scale changes both reconstruction loss and the effective sparsity penalty. The kit can rescale inputs so the mean vector norm is $\sqrt d$, or so mean squared norm is one, and folds the learned scale into saved weights. These are population normalizations, not per-vector unit normalization in every use. Their lambda scales differ; a value copied between them does not define the same objective. Keep the convention fixed when comparing architectures, widths or published recipes.

- The expectation symbol E denotes an average over the admitted training sample. It does not force every token **activation** to have the same norm. A few large activations can therefore still matter after a population scale is applied.
- Changing the source sample can change the estimated scaling constant, even with the same named normalization. Retain that constant and the checkpoint’s convention when reloading or comparing a published recipe. A normalized training matrix and a per-vector unit-direction metric used by another module are different transformations and should not be mixed casually.

Typical: Use the normalization paired with the selected recipe.
Source: Kit `bistro/interp/sae_train.py`; [SAELens](https://github.com/decoderesearch/SAELens) and [dictionary_learning](https://github.com/saprmarks/dictionary_learning).

#### expected_average_only_in

Rescale by the training sample’s average norm to target E‖x‖=√d. This is the SAELens/Anthropic convention used by the supplied recipes.

#### unit_mean_squared_norm

Rescale so E‖x‖²=1 over the training sample. **Sparsity** coefficients must be interpreted on this smaller scale.

#### none

Train on the incoming **activation** scale without this population rescaling. Loss coefficients then depend directly on the selected hook’s scale.

### sae.jumprelu-sparsity-loss

JumpReLU learns a threshold deciding which pre-activations become nonzero codes. Its sparsity loss can penalize activity directly or push the mean active count toward k. These objectives differ even if they produce the same mean L0, because they weight individual tokens and features differently. The coefficient, bandwidth, threshold start and **activation** normalization work together. Compare measured held-out sparsity and reconstruction instead of transferring one recipe’s lambda to another loss form.

- The **Heaviside step** H is zero below a threshold and one above it. Its discontinuity means ordinary differentiation cannot directly supply the threshold-learning rule used here; the trainer defines a surrogate.
- A smooth tanh penalty, a token-level squared count error and a batch-mean target can all prefer different code allocations even at equal average activity. Use the complete option recipe, then compare whether the desired sparsity is reached on held-out data. A reported target alone does not establish convergence or a usable distribution of active features.

Typical: Use one complete published/implemented recipe before changing the sparsity formula.
Source: Kit `bistro/interp/sae_train.py`; [SAELens](https://github.com/decoderesearch/SAELens) and [dictionary_learning](https://github.com/saprmarks/dictionary_learning).

#### step

Penalize the count of active codes with a step-function L0 term. The **threshold** learns through the configured surrogate derivative; a zero ordinary derivative would not train it.

#### tanh

Use the smooth activity surrogate λΣtanh(4 fᵢ‖dᵢ‖), with the kit’s optional pre-**activation** and input-gradient settings. This is a different recipe from the direct count penalty.

#### quadratic

Penalize each token’s deviation from k using the kit’s scaled quadratic active-count term. It pushes counts toward a target rather than simply preferring fewer activations.

#### target

Penalize the batch mean active count relative to k with λ(E L0/k−1)². Tokens can differ substantially even when the batch mean meets the target.

### sae.jumprelu-bandwidth

A hard threshold has no useful ordinary derivative at its jump. The kit substitutes a rectangular surrogate around the threshold; epsilon controls that band’s width. A narrow band updates thresholds from fewer nearby samples with larger local scale, while a wide band spreads the surrogate over more values. This changes optimization, not the forward threshold rule. Its appropriate size depends on **activation** normalization and threshold initialization, so retain the complete recipe and inspect whether activity actually approaches its target.

Typical: Use the bandwidth paired with the selected JumpReLU recipe.
Source: Kit `bistro/interp/sae_train.py`; [SAELens](https://github.com/decoderesearch/SAELens) and [dictionary_learning](https://github.com/saprmarks/dictionary_learning).

### sae.initial-threshold

JumpReLU starts each learned **activation** threshold at this value and keeps it nonnegative during training. A larger start can silence more features before learning; a small start can begin with dense activity. The subsequent path depends on bandwidth, loss coefficient and data scale, so these controls cannot be tuned independently by numeric intuition alone. Monitor active counts and dead features early. A threshold that never receives useful surrogate-gradient samples can stay unhelpful even when reconstruction loss is falling.

Typical: Use the selected recipe’s threshold together with its normalization and bandwidth.
Source: Kit `bistro/interp/sae_train.py`; [SAELens](https://github.com/decoderesearch/SAELens) and [dictionary_learning](https://github.com/saprmarks/dictionary_learning).

### sae.pre-activation-loss

A feature whose pre-**activation** stays below its threshold can remain inactive and receive little useful learning signal. The optional JumpReLU term pushes designated dead-latent pre-activations toward the threshold using the kit’s decoder-norm-weighted rule. Raising its coefficient can revive activity but also compete with the intended sparse solution. It is separate from AuxK’s residual reconstruction and from the main sparsity penalty. Inspect actual dead-feature counts and held-out reconstruction before adding more pressure.

Typical: 0 unless following a recipe that includes it.
Source: Kit `bistro/interp/sae_train.py`; [SAELens](https://github.com/decoderesearch/SAELens) and [dictionary_learning](https://github.com/saprmarks/dictionary_learning).

### sae.ste-to-input

A straight-through estimator substitutes a chosen **gradient** for an otherwise discontinuous operation. The JumpReLU path can send its threshold-surrogate contribution back to input pre-activations as well as to the thresholds. Enabling it changes how encoder parameters learn, even though the forward thresholded values follow the same rule. This is part of the supplied tanh-style recipe, not a universal accuracy improvement. Compare complete recipes or change this alone while keeping normalization, bandwidth and loss fixed.

Typical: Use the value in the selected JumpReLU recipe.
Source: Kit `bistro/interp/sae_train.py`; [SAELens](https://github.com/decoderesearch/SAELens) and [dictionary_learning](https://github.com/saprmarks/dictionary_learning).

### sae.auxk-coefficient

AuxK gives inactive features a training signal by asking selected dead latents to reconstruct the residual that the main sparse code missed. The kit normalizes that auxiliary loss by residual variance and scales it by this alpha and its eligible-dead-count convention. Too little can leave unused capacity; too much can compete with the main representation. This does not guarantee dead features will become interpretable. Track held-out **reconstruction**, activity and dead-feature counts when assessing the effect.

A **dead latent** is one that has not fired under the trainer’s activity criterion, not proof that its decoder direction could never be useful. Without a special signal, a hard sparse selection can leave such a latent outside all chosen sets.

- AuxK exposes some of those candidates to the remaining reconstruction error. That can improve capacity use, but its activity definition and residual normalization matter.
- Inspect how many features are eligible and how the dead count changes over token exposure. A smaller dead count is useful evidence only alongside reconstruction and specificity.

Typical: 1/32 for the supplied TopK-family recipe; 0 for an explicit no-AuxK ablation.
Source: Kit `bistro/interp/sae_train.py`; [SAELens](https://github.com/decoderesearch/SAELens) and [dictionary_learning](https://github.com/saprmarks/dictionary_learning).

### sae.lr-warm-up-fraction

The SAE schedule can increase the rate gradually during an initial share of updates. This lets the new encoder/decoder and threshold statistics settle before receiving the peak step size. It is a fraction of optimizer steps, not a fraction of documents. Different recipe durations turn the same fraction into different counts, and very short runs can round heavily. Warm-up affects the learning-rate path separately from **sparsity** warm-up and k annealing, which change the objective or code budget.

Typical: Use the selected recipe; inspect discrete counts on a short diagnostic.
Source: Kit `bistro/interp/sae_train.py`; [SAELens](https://github.com/decoderesearch/SAELens) and [dictionary_learning](https://github.com/saprmarks/dictionary_learning).

### sae.lr-decay-fraction

The kit’s SAE schedule holds the rate after warm-up, then decreases it linearly to zero over this final share of updates. A longer decay spends more of the budget making smaller changes; a shorter one retains the peak rate longer. This field applies to the SAE-specific schedule, while other schedulers follow their own construction. It is separate from weight decay and does not directly encourage sparse codes. Inspect the resolved schedule rather than inferring it from the word decay.

Typical: 0.2 for the supplied SAE schedule recipes.
Source: Kit `bistro/interp/sae_train.py`; [SAELens](https://github.com/decoderesearch/SAELens) and [dictionary_learning](https://github.com/saprmarks/dictionary_learning).

### sae.sparsity-warm-up-fraction

A new dictionary can first learn reconstruction while its sparsity coefficient rises from zero toward the requested value. This fraction controls that ramp on supported penalty-based architectures. It changes the objective during the run, not the **learning rate**. A long ramp may leave a short run mostly dense; an abrupt strong penalty can silence features before they learn useful directions. Its interpretation depends on normalization and loss form. TopK-family sparsity is controlled through k and its separate annealing rule.

Typical: Use the recipe’s coupled ramp; inspect L0 throughout training.
Source: Kit `bistro/interp/sae_train.py`; [SAELens](https://github.com/decoderesearch/SAELens) and [dictionary_learning](https://github.com/saprmarks/dictionary_learning).

### sae.k-anneal-fraction

TopK-family training can begin with a larger active-code budget and reduce it toward the requested k over the first share of updates. This gives more features an early opportunity to learn before sparsity tightens. It changes how many codes participate, unlike a learning-rate schedule. A long anneal can leave a short diagnostic far from its final sparsity. Compare the final held-out L0, not only the requested k, and retain the same annealing rule when comparing **dictionary** widths.

Typical: About the supplied first one percent for the relevant recipe; 0 for an explicit no-anneal comparison.
Source: Kit `bistro/interp/sae_train.py`; [SAELens](https://github.com/decoderesearch/SAELens) and [dictionary_learning](https://github.com/saprmarks/dictionary_learning).

### sae.adam

Adam’s first-moment average smooths gradients over updates: 

$$
m_t=\beta_1 m_{t-1}+(1-\beta_1)g_t
$$

Here **mₜ** is the first-moment buffer after update t, **gₜ** is the current gradient, and **β₁** controls how much old history is retained. A beta of zero uses the current gradient directly in this first-moment statistic.

A high beta gives a longer memory of past gradients; zero removes that smoothing while retaining Adam’s second-moment adaptation. Some JumpReLU recipes deliberately use zero, so changing it alters the **recipe** rather than simply making training more stable. The field applies where the SAE optimizer construction passes a supported beta parameter; inspect the resolved optimizer before assuming it affects a non-Adam method.

Typical: 0.9 for the ordinary supplied Adam path; 0 only for the recipe that specifies it.
Source: Kit `bistro/interp/sae_train.py`; [SAELens](https://github.com/decoderesearch/SAELens) and [dictionary_learning](https://github.com/saprmarks/dictionary_learning).

### sae.sae-scheduler

The SAE-specific schedule combines an initial linear warm-up, a constant phase and a final linear decay. Other entries use the shared scheduler factory and its explicit compatibility errors. Changing schedule can also change which extra fraction controls have an effect. Keep the resolved update curve with the run, especially for short runs whose fractions round to only a few steps. A lower final training loss under a longer high-rate phase is not by itself evidence of better features.

Typical: The SAE-specific schedule for a sourced SAE recipe.
Source: Kit `bistro/interp/sae_train.py`; [SAELens](https://github.com/decoderesearch/SAELens) and [dictionary_learning](https://github.com/saprmarks/dictionary_learning).
Options: atelier.scheduler

#### sae · warm-up → constant → linear decay

Use the local SAE schedule with the separately selected warm-up and final-decay fractions. The rate is held between them and decays to zero at the end. This uses the SAE-specific phase fractions rather than the other schedule families’ construction.

### sae.archetypal-relaxation

A relaxed archetypal decoder atom is a convex combination of fixed data centroids plus a bounded offset. Delta limits the norm of that offset: zero confines atoms to the convex hull, while a larger value permits more departure. This trades an explicit data-geometry constraint against freedom to fit **reconstruction**. It does not guarantee that centroids or atoms correspond to human concepts. The centroid sample and normalization also matter, so keep them fixed when comparing the bound.

Typical: 0 for the strict constraint; increase deliberately while measuring held-out reconstruction.
Source: Kit `bistro/interp/sae_train.py`; [SAELens](https://github.com/decoderesearch/SAELens) and [dictionary_learning](https://github.com/saprmarks/dictionary_learning).

### sae.start-from-loaded-sae

Instead of initializing a new dictionary, training can start from the currently loaded SAE when architecture and dimensions are compatible. This can continue fitting on more data, but a changed corpus or normalization can alter feature meanings and indices. It is not automatically a restoration of optimizer and scheduler state. Retain the original **checkpoint** for comparison, inspect the resolved initialization and evaluate before and after on the same held-out activations. A familiar feature number may drift during continued training.

Typical: Off for a fresh baseline; on only with a known compatible starting dictionary.
Source: Kit `bistro/interp/sae_train.py`; [SAELens](https://github.com/decoderesearch/SAELens) and [dictionary_learning](https://github.com/saprmarks/dictionary_learning).

### sae.sweep-values

A sweep trains one SAE per supplied **sparsity** value: k for the relevant TopK/target-count path or lambda for penalty-based sparsity. It compares the trade-off between active-code count L0 and fraction of variance unexplained, rather than selecting a winner by reconstruction alone. Each run costs training time and saves an artifact. Keep data, width, normalization, optimizer and exposure fixed. Use the resulting frontier to identify useful regimes, then validate interpretability or downstream preservation separately.

Typical: A few well-separated values around the selected recipe, not a dense expensive grid.
Source: Kit `bistro/interp/sae_train.py`; [SAELens](https://github.com/decoderesearch/SAELens) and [dictionary_learning](https://github.com/saprmarks/dictionary_learning).

### sae.train-sae

Training fits an encoder and dictionary to the selected activation-space data. It does not fine-tune the subject language model through this action. Peak memory includes stored activation rows, dense dictionary parameters, gradients, **optimizer state** and intermediate codes; a wide dictionary can dominate even for a small subject model. The saved result must include its hook, normalization and source identity. Inspect held-out reconstruction, measured sparsity and downstream splice effects before interpreting any feature labels or publishing the dictionary.

Typical: One small complete run with saved metadata and held-out checks before a sweep.
Source: Kit `bistro/interp/sae_train.py`; [SAELens](https://github.com/decoderesearch/SAELens) and [dictionary_learning](https://github.com/saprmarks/dictionary_learning).

### sae.sae-bundle-zip

The SAE bundle packages its supported configuration, safetensors weights, **sparsity** information, local metadata and model card. This lets another loader identify the subject hook and normalization as well as the learned matrices. It is different from exporting a picture of the atlas or a single steering direction. Inspect archive contents and reload the saved SAE on the matching subject before sharing it. A successful archive write establishes packaging, not feature quality or recovery of model behaviour.

Typical: Reload one saved bundle and compare a small activation batch before distribution.
Source: Kit `bistro/interp/sae_train.py`; [SAELens](https://github.com/decoderesearch/SAELens) and [dictionary_learning](https://github.com/saprmarks/dictionary_learning).

### sae.train-layer

This index selects the subject-model block from which training activations are collected. The SAE learns to reconstruct vectors at that layer and the separately selected hook site; it is not a request to fine-tune that model block. Minus one uses the SAE-training path’s middle-layer convention. Layers can share a width while having different distributions, so a **dictionary** trained at one layer is not automatically valid at another. Retain the resolved index, model revision and site with the saved SAE.

Typical: An explicit inspected layer, with minus one only when the middle-layer default is intended.
Source: Kit `bistro/ui/sae_tab.py` and activation collection.
