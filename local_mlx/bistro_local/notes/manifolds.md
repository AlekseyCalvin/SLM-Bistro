# MANIFOLDS · hover documentation

### manifolds.model-repo-manifolds-tab

Alias: atelier.model

### manifolds.load-model

Alias: frame.load-model

### manifolds.manifold-site

Alias: bistro.steering-site

### manifolds.path-positions

Alias: bistro.chat-steered-positions

### manifolds.detach-all-steering

Alias: bistro.detach-all-steering

### manifolds.preview-tokens

Alias: bistro.max-new-tokens

### manifolds.recipe

Alias: frame.recipe

### manifolds.apply

Alias: frame.recipe

### manifolds.save-as

Alias: frame.recipe

### manifolds.save-recipe-as

Alias: frame.recipe

### manifolds.save-recipe

Alias: frame.recipe

### manifolds.concept-family

A concept family supplies prompts whose labels or numeric values vary in a controlled way. The kit collects activations, reduces them to a principal-component subspace and fits a curve or surface through value-group centroids. This is an estimated geometry under those prompts and modelling choices. A smooth picture does not establish a complete semantic manifold or its causal role. Inspect prompt correctness, label coverage and held-out variants before steering, especially when the model cannot already answer the underlying task.

A **manifold model** is a fitted low-dimensional structure inside a much higher-dimensional activation space. The selected family supplies the variable and topology to investigate.

- A weekday circle, for example, can reflect a cyclic task design, token co-occurrence, answer computation or a mixture of these. Compare alternate prompt phrasings and the unmodified task readout before assigning a mechanism.
- The fitted curve can interpolate smoothly through a region with few real examples. Keep sample coverage and original centroids visible so the line drawing does not become stronger evidence than the data supporting it.

Typical: A small known-answer family such as weekdays, with an unsteered accuracy check first.
Source: Kit `bistro/interp/manifolds.py`; [Bhalla et al.](https://arxiv.org/abs/2604.28119) and [Wurgaft et al.](https://arxiv.org/abs/2605.05115).

#### Weekdays · day arithmetic (Wurgaft)

Compute a resulting weekday after an offset; labels represent the result, not merely the day mentioned. Inspect baseline answer **probability** before fitting a cyclic path.

#### Months · month arithmetic (Wurgaft)

Compute a resulting month after an offset. Month order is cyclic by task construction; verify the model actually performs the task before steering through the fitted centroids.

#### Letters · alphabet increments (Wurgaft)

Use alphabet-increment prompts with an open sequence of result letters. Token identities and letter frequency can confound geometry; test alternate phrasings.

#### Ages · age arithmetic (Wurgaft)

Use age-arithmetic prompts labelled by the result. Behaviour reading needs the intended numerical alternatives to have supported tokenization; inspect actual token IDs.

#### Days × times · 7 × 8 grid (Bhalla)

Vary weekday and time-of-day in the supplied grid prompts. The two axes and periodic day convention are imposed task variables, not a discovered explanation by themselves.

#### Temperature °F (Bhalla)

Vary stated Fahrenheit temperatures and read the supplied temperature-description task. Binning and adjective-token choices affect the apparent relation; inspect raw probabilities.

#### Age in years (Bhalla)

Vary a stated age and its supplied age-description suffix. Labels and bins are modelling choices; a smooth curve can also reflect numeric token structure.

#### Years 1800–1998 · helix (Bhalla)

Vary years in the supplied date prompts. Decimal-token and digit cycles can shape the geometry. A helix in a projection needs original-distance and alternate-format checks.

#### Colors · hex hue ring (Bhalla)

Vary hexadecimal colour prompts derived from hue/tone settings. Hue is periodic by construction, but text-token structure and colour-name readouts can confound the fitted ring.

#### Geography · latitude & longitude (Bhalla)

Use the supplied city coordinates and country labels. Geographic coverage is a finite hand-built sample; country names and coordinate formatting affect behaviour probabilities.

#### Formality (Bhalla · pavlick-formality-scores)

Read the configured sentence/formality-score dataset. The numeric score is an annotation under that source, and topic or sentence length can covary with it. Inspect actual admitted rows.

#### Sentence length (Bhalla · wikitext)

Use the dataset loader’s word-count proxy for sentence length. Despite the internal #tokens label, it is not **tokenizer** length. Check punctuation and segmentation before interpreting a length-related geometry.

#### custom · values × templates

Construct controlled prompts from explicit ordered values and templates. The topology and label order are your assumptions; reserve alternate phrasings for **validation**.

#### custom · Hub dataset (repo:text_column:value_column)

Build the family from an inspected text/value dataset specification. Numeric bins and categorical order determine the estimated geometry; check confounds and label coverage.

### manifolds.fit-manifold

Alias: manifolds.concept-family

### manifolds.model-manifold-steering

Alias: manifolds.concept-family

### manifolds.concept-values

Custom values define the ordered labels you want to compare; templates generate prompts by replacing the {x} marker with those values. Multiple templates can expose wording dependence, but systematic differences in token count or syntax can also shape the fitted geometry. Without templates the kit accepts its documented label/prompt form. Check every generated prompt and the corresponding label, including answer-token position, before fitting. A user-specified order supplies a modelling assumption; it does not prove the model represents that order.

Typical: Several matched phrasings per value, with separate unseen phrasings for validation.
Source: Kit `bistro/interp/manifolds.py`; [Bhalla et al.](https://arxiv.org/abs/2604.28119) and [Wurgaft et al.](https://arxiv.org/abs/2605.05115).

### manifolds.prompt-templates

Alias: manifolds.concept-values

### manifolds.custom-topology

Topology states how values are connected before a curve is fitted. A cyclic family joins its ends, as for days of a week; a sequential family leaves an open ordered curve. Choosing a periodic spline imposes an end-to-start connection even if the observed activations do not support it. This changes paths and distances as well as the display. Keep the topology explicit and compare the fit with the original centroids rather than treating a smooth closure as a discovery.

Typical: Cyclic only for a justified periodic variable; sequential for an ordered open range.
Source: Kit `bistro/interp/manifolds.py`; [Bhalla et al.](https://arxiv.org/abs/2604.28119) and [Wurgaft et al.](https://arxiv.org/abs/2605.05115).

#### cyclic

Fit a periodic closed curve. Endpoints are neighbours by construction; inspect whether data support that assumption.

#### sequential

Fit an open ordered curve. Its ends are not forced to meet, and paths do not wrap across the boundary.

### manifolds.dataset-spec

A dataset specification tells the custom loader where text and concept values are stored: repository, text column, value column and optional configuration. Numeric values can be binned, while nonnumeric values become categories. The special token-count request currently uses the loader’s word-count proxy, so do not report it as **tokenizer** length. Inspect real rows and generated value groups before fitting. Dataset labels can encode source, topic or style confounds alongside the intended variable, especially when different sources supply different ranges.

Typical: Use a small inspected dataset with a clear measured value column.
Source: Kit `bistro/interp/manifolds.py`; [Bhalla et al.](https://arxiv.org/abs/2604.28119) and [Wurgaft et al.](https://arxiv.org/abs/2605.05115).

### manifolds.pca-dimensions

Principal component analysis chooses directions that retain large variance in the collected activations. This count bounds the subspace used for fitting and supported manifold edits; it is different from the three display coordinates. More components can retain task signal and nuisance variation, at greater fitting and path-computation cost. Too few can flatten a meaningful structure. PCA does not know which variance is semantic. Inspect explained variance and stability across nearby dimensions, using prompts not used to choose the value where possible.

- PCA ranks directions by sample variance. A direction with low variance can still be crucial for a label, while a high-variance direction can reflect punctuation or prompt length. Keeping sixty-four components is a modelling choice linked to a **reference** procedure, not a universal intrinsic dimension.
- Compare fitted behaviour at nearby component counts and inspect held-out prompt variants. The three-dimensional display can use another projection, so its apparent circle or gap need not describe all fitted coordinates. Retain original-space or subspace distances when making a geometric comparison.

Typical: 64 for a paper-linked baseline when the sample supports it; compare smaller dimensions on local data.
Source: Kit `bistro/interp/manifolds.py`; [Bhalla et al.](https://arxiv.org/abs/2604.28119) and [Wurgaft et al.](https://arxiv.org/abs/2605.05115).

### manifolds.value-bins

Continuous labels are grouped into intervals so the kit can estimate mean **activation** locations and tuning curves. More bins reveal finer variation but leave fewer examples in each centroid, making the fit noisier. Fewer bins smooth detail and can hide nonlinear changes. Equal-width intervals can be very unevenly populated when the source distribution is skewed. Inspect counts and coverage for every bin and keep edges fixed when comparing layers or methods. Binning is an analysis choice, not a discovered category boundary.

Typical: 5–10 well-populated bins for an initial continuous-value experiment.
Source: Kit `bistro/interp/manifolds.py`; [Bhalla et al.](https://arxiv.org/abs/2604.28119) and [Wurgaft et al.](https://arxiv.org/abs/2605.05115).

### manifolds.answer-token-reading

The reading position determines what the model is representing. Appending the family’s question suffix can make the final **activation** a position about to predict the concept answer, rather than the concept word itself. This changes the task and can produce a different geometry. It matters especially for arithmetic families, where recognizing a mentioned day differs from computing a resulting day. Inspect the full formatted prompt, suffix and answer-token probability before comparing reading modes. Neither setting is universally more semantic.

Typical: On for the supplied answer-prediction task; compare with the concept-position reading deliberately.
Source: Kit `bistro/interp/manifolds.py`; [Bhalla et al.](https://arxiv.org/abs/2604.28119) and [Wurgaft et al.](https://arxiv.org/abs/2605.05115).

### manifolds.max-prompts

This caps the examples used to estimate centroids and fit geometry, with the kit’s value-balanced sampling where supported. More examples can reduce dependence on one wording but increase model-forward work and stored activations. A requested cap is not the final number per label; inspect actual admitted rows and bins. Sparse or missing values can leave a smooth interpolant unsupported over parts of its path. Keep a distinct wording/source set for testing whether a fitted relation transfers.

Typical: Enough matched examples for every value, then scale from measured coverage and stability.
Source: Kit `bistro/interp/manifolds.py`; [Bhalla et al.](https://arxiv.org/abs/2604.28119) and [Wurgaft et al.](https://arxiv.org/abs/2605.05115).

### manifolds.output-distribution

The behaviour manifold is fitted from model output probabilities associated with concept tokens. The kit can retain an “other” bucket for all remaining vocabulary **probability** or condition on the concepts alone. Conditioning makes relative concept preferences visible even when all concepts have little absolute mass, but can conceal task failure. Auto currently conditions when the other mass exceeds its threshold. Hellinger-space geometry is a representation of these chosen probabilities, not the full meaning of generated text. Inspect raw concept and other mass alongside distances.

- The **Hellinger representation** uses square roots of probabilities to compare distributions geometrically. Pooling the unused vocabulary into one “other” category loses distinctions among those tokens; conditioning on concept tokens discards their total mass.
- Both can be useful summaries, but they answer different questions. A conditional weekday distribution can look very decisive even if the model assigns almost all probability to a non-weekday continuation. Report the raw concept mass and selected mode with any distance correlation or steering claim so the reader can distinguish relative preference from actual task success.

Typical: Full distribution first; conditional only with its changed denominator reported.
Source: Kit `bistro/interp/manifolds.py`; [Bhalla et al.](https://arxiv.org/abs/2604.28119) and [Wurgaft et al.](https://arxiv.org/abs/2605.05115).

#### auto

Use the kit’s **threshold** rule, currently switching to conditional concept probabilities when raw other mass exceeds 0.3. Inspect which mode resolved.

#### full softmax (+ other)

Keep concept-token probabilities from the full softmax and pool the remaining mass in an other bucket. This preserves evidence that the model predicts something outside the task labels.

#### conditional on concepts

Renormalize over the selected concept tokens. This answers which concept is preferred conditional on being in that set, not whether the model gives the set substantial **probability**.

### manifolds.fit-behaviour-manifold

Alias: manifolds.output-distribution

### manifolds.from-label

Endpoints choose the concept values connected by a steering comparison. The fitted path follows the selected family’s topology; cyclic families can use a short arc rather than traversing every label. Endpoint centroids are estimated from the admitted examples, so changing sampling or wording can move them. A successful path between two endpoints does not establish good coverage elsewhere. Inspect their unsteered distributions and compare intermediate waypoints, because failures can appear between endpoints even when both ends look plausible.

Typical: Two well-supported values with known unsteered behaviour.
Source: Kit `bistro/interp/manifolds.py`; [Bhalla et al.](https://arxiv.org/abs/2604.28119) and [Wurgaft et al.](https://arxiv.org/abs/2605.05115).

### manifolds.to-label

Alias: manifolds.from-label

### manifolds.waypoints

The path comparison evaluates a fitted nonlinear route and a linear endpoint route at several positions, averaging over selected base prompts. More waypoints resolve intermediate behaviour and cost more forward passes; more prompts test wording dependence and multiply that work. The kit’s manifold edit changes PCA coordinates, while its linear comparison uses its stated centroid-replacement rule, so inspect the exact interventions before attributing all differences to curvature. Naturalness energy and distance agreement describe this measured output trajectory, not a universal semantic guarantee.

A **linear chord** joins endpoint centroids directly, while a fitted path follows the chosen curve or surface parameterization. Equal t increments need not correspond to equal path length or equal changes in output.

- More waypoints can expose sharp transitions that endpoints miss, but do not add independent training examples to the fit.
- Compare the exact intervention rules: replacing a whole centroid and changing only PCA coordinates preserve different residual information. A lower trajectory energy under one construction is evidence about that comparison, not proof that all nonlinear paths are more natural.

Typical: A modest path grid on several independent prompts before a dense paper-scale comparison.
Source: Kit `bistro/interp/manifolds.py`; [Bhalla et al.](https://arxiv.org/abs/2604.28119) and [Wurgaft et al.](https://arxiv.org/abs/2605.05115).

### manifolds.base-prompts

Alias: manifolds.waypoints

### manifolds.compare-manifold-vs-linear-paths

Alias: manifolds.waypoints

### manifolds.steering-path

A manifold edit moves the **activation**’s selected PCA coordinates toward a fitted curve point while retaining its orthogonal component: 

$$
h^\prime=h+\alpha V(s(t)-V^T(h-\mu))
$$

Here **h** is the activation, **μ** the fitted centre, **V** the retained PCA directions, **s(t)** the path target in PCA coordinates, and **α** strength. **Vᵀ** projects into those coordinates; multiplying by V maps the coordinate change back to activation space.

The linear path uses the kit’s endpoint-centroid interpolation rule and can replace a different part of the representation. These are interventions estimated from task data. They can alter unrelated output even when the displayed point lies on a smooth curve. Inspect zero-strength baselines, actual probabilities and new prompt variants.

- The columns of V span the retained PCA directions, mu is the fitted centre, and s(t) is a target location in those coordinates. Subtracting the current coordinates and mapping the difference back through V leaves the orthogonal residual unchanged in this rule.
- That algebraic preservation is narrower than behavioural preservation: later nonlinear layers can mix the components again. A linear full-centroid replacement is therefore not a perfectly matched curvature-only control. Keep this limitation visible and test independent prompts before interpreting the path as an isolated concept change.

Typical: Compare both paths with the same endpoints and explicit hook.
Source: Kit `bistro/interp/manifolds.py`; [Bhalla et al.](https://arxiv.org/abs/2604.28119) and [Wurgaft et al.](https://arxiv.org/abs/2605.05115).

#### manifold

Move the selected PCA coordinates toward the fitted path point. The orthogonal residual is preserved by this edit rule; that does not guarantee preservation of unrelated behaviour.

#### linear

Use the linear centroid path defined by the kit. Its full-**activation** replacement differs from the PCA-only nonlinear edit, so read the comparison as these two specified interventions.

### manifolds.steer-chat-along-path

Alias: manifolds.steering-path

### manifolds.path-position-t

The path parameter t runs from the chosen start value at zero to the end value at one. It is a position on the fitted path, not a calibrated amount of semantic change. Equal parameter steps need not have equal **activation** distance, behavioural distance or human meaning. Clicking a curve point can set this value through the page. Inspect intermediate output probabilities and generated text, especially across a cyclic boundary or a sparsely sampled region. The strength dial separately controls how far the current activation moves toward the target.

Typical: A small evenly spaced grid including both endpoints and the middle.
Source: Kit `bistro/interp/manifolds.py`; [Bhalla et al.](https://arxiv.org/abs/2604.28119) and [Wurgaft et al.](https://arxiv.org/abs/2605.05115).

### manifolds.path-strength

This coefficient controls how far the **activation** moves toward the selected path point under the chosen edit. For the PCA-only manifold rule, alpha one sets those coordinates to the target; zero leaves the activation unchanged. It does not necessarily replace the whole residual vector or preserve all unrelated features. Larger or negative values extrapolate away from the fitted comparison and can be out of distribution. Keep t fixed while testing strength, then compare independent prompts before attaching a persistent chat edit.

Typical: 0 and 1 as clear baselines; intermediate values for a deliberate interpolation test.
Source: Kit `bistro/interp/manifolds.py`; [Bhalla et al.](https://arxiv.org/abs/2604.28119) and [Wurgaft et al.](https://arxiv.org/abs/2605.05115).

### manifolds.preview-prompt

The preview continues one prompt at several path positions with the selected intervention. It helps inspect whether the intended concept changes smoothly and where fluency or unrelated content degrades. More positions and output tokens add repeated generation work. The displayed point on a curve does not certify that the full **activation** lies on a valid data manifold. Keep an unsteered continuation, compare target probabilities and repeat on prompts that were not used to fit or select the path.

Typical: A short known-answer prompt and a few positions before longer continuations.
Source: Kit `bistro/interp/manifolds.py`; [Bhalla et al.](https://arxiv.org/abs/2604.28119) and [Wurgaft et al.](https://arxiv.org/abs/2605.05115).

### manifolds.preview-steps

Alias: manifolds.preview-prompt

### manifolds.preview-along-path

Alias: manifolds.preview-prompt

### manifolds.tuning-atoms

The SAE reading plots how selected feature codes change across concept values and measures how **dictionary** directions capture the fitted geometry. A feature’s tuning curve can be broad, localized or confounded by wording. The SAE must match the model, layer and site; dimension equality is not enough. More displayed atoms reveal alternatives but also more chance patterns. Inspect original examples and compare the geometric readout with actual downstream interventions before treating an atom group as a faithful concept representation.

Typical: A small inspectable atom set with matched SAE and held-out prompt variants.
Source: Kit `bistro/interp/manifolds.py`; [Bhalla et al.](https://arxiv.org/abs/2604.28119) and [Wurgaft et al.](https://arxiv.org/abs/2605.05115).

### manifolds.read-manifold-with-loaded-sae

Alias: manifolds.tuning-atoms

### manifolds.max-directions-k

Restricted R² asks how well a limited set of SAE directions captures the selected **activation** geometry, compared with the kit’s PCA/random and greedy baselines. This sets the largest direction budget on that curve. More directions can fit more variance and cost more selection work; improvement at a larger budget is therefore not a free gain in interpretability. Selection on the same sample can overfit its geometry. Keep dictionary width, prompt sample and baseline construction visible when comparing curves.

- A **restricted readout** limits which directions may contribute to a fit. The R² score compares explained variation with a baseline total under the stated sample and evaluation rule. Increasing the direction budget usually makes the fit more flexible, so compare complete curves and simple baselines rather than only the largest budget.
- Greedy feature selection can use the same data that later appears in a visualization, creating selection optimism. Check the implementation’s held-out/cross-validation procedure and retain the sample definition. Geometric capture does not by itself establish faithful semantic or causal decomposition.

Typical: A modest budget such as 16–32, inspected across the whole curve rather than only its endpoint.
Source: Kit `bistro/interp/manifolds.py`; [Bhalla et al.](https://arxiv.org/abs/2604.28119) and [Wurgaft et al.](https://arxiv.org/abs/2605.05115).

### manifolds.candidate-atoms

Unsupervised discovery first admits a bounded set of observed SAE atoms using the kit’s activity and density rules. This count controls the candidate pool for grouping, not all features in the model. Larger pools can increase coverage but raise pairwise statistics or Ising fitting costs and include weakly supported atoms. A small pool can exclude a useful group before clustering begins. Inspect the corpus, minimum support and admitted feature IDs; the discovered groups are conditional on these choices.

Typical: A few hundred supported atoms, with actual activity counts reported.
Source: Kit `bistro/interp/manifolds.py`; [Bhalla et al.](https://arxiv.org/abs/2604.28119) and [Wurgaft et al.](https://arxiv.org/abs/2605.05115).

### manifolds.grouping-metric

Feature grouping can use similarity of firing patterns or an Ising model fitted to binary activity. Co-**activation** measures association under the corpus. Ising pseudo-likelihood estimates conditional couplings under a simplified model and regularization; it does not prove causal interaction or semantic unity. Both depend on support counts and source distribution. Inspect representative examples, signed couplings and sensitivity to sampling before naming a discovered group. More computation cannot repair a corpus that never varies the intended concept independently.

- An **Ising model** represents binary variables with individual tendencies and pairwise couplings. Here the binary variables indicate whether admitted SAE features fired in sampled token activations. **Pseudo-likelihood** fits conditional prediction problems as a practical approximation to fitting their joint distribution.
- The regularizer can shrink weak couplings, and sparse counts can make signs unstable. These statistical relationships remain observational under the chosen corpus. Compare with co-activation and inspect supports before using a group in a new intervention experiment; an attractive cluster label does not establish a common underlying mechanism.

Typical: Co-activation as a transparent first view; Ising as a separate conditional-association analysis.
Source: Kit `bistro/interp/manifolds.py`; [Bhalla et al.](https://arxiv.org/abs/2604.28119) and [Wurgaft et al.](https://arxiv.org/abs/2605.05115).

#### co-activation

Group from similarity of observed feature firing patterns. Common topic or formatting can cause association without a shared mechanism.

#### Ising PLM

Fit regularized pseudo-likelihood couplings on binarized codes. These are model-dependent conditional associations; inspect fit support and signs before interpretation.

### manifolds.discover-groups

Alias: manifolds.grouping-metric

### manifolds.layers

A layer scan repeats concept-related readouts at several depths. The kit accepts all, explicit indices or a supported range/step expression. More layers cost additional collection and analysis, and many correlated comparisons make it easier to find a favourable pattern by chance. Layer width and index are architecture-specific; a fraction of depth is only a rough cross-model alignment. Inspect per-layer task accuracy and held-out readout behaviour before claiming where a concept is represented or computed.

Typical: A few explicit layers, then a full scan only when the diagnostic question needs it.
Source: Kit `bistro/interp/manifolds.py`; [Bhalla et al.](https://arxiv.org/abs/2604.28119) and [Wurgaft et al.](https://arxiv.org/abs/2605.05115).

### manifolds.scan-layers

Alias: manifolds.layers

### manifolds.map-view

The map can show **activation** PCA, approximate geodesic-distance embedding, output-distribution embedding, SAE receptive fields or a discovered group’s projection. Each view applies a different representation and dimension reduction, so apparent distance and shape are not interchangeable measurements. Axes can rotate or flip without a substantive change. Inspect original distances, admitted samples and reconstruction before interpreting a loop or cluster. A three-dimensional display is a guide to inspect a higher-dimensional estimate, not the complete manifold itself.

Typical: Compare views while retaining the same fitted data and visible metric definitions.
Source: Kit `bistro/interp/manifolds.py`; [Bhalla et al.](https://arxiv.org/abs/2604.28119) and [Wurgaft et al.](https://arxiv.org/abs/2605.05115).

#### activation manifold · PCA

Project **activation** geometry into displayed principal components. Variance retention is not semantic relevance, and omitted dimensions can change apparent shape.

#### activation manifold · geodesic MDS

Display an embedding of approximate along-manifold distances. The fit, sampling and graph/path assumptions determine those distances; the display is not an exact isometry.

#### behaviour manifold · MDS

Embed distances between the chosen output-**probability** representations. Conditional concept probabilities and full probabilities produce different spaces.

#### receptive fields · SAE argmax

Colour the fitted concept locations using the selected SAE’s strongest-response convention. The winning index is a view of that **dictionary**, not proof of a unique concept unit.

#### discovered group · decoder-subspace projection

Project using the selected discovered group’s decoder subspace. Group membership depends on the admitted features and corpus; inspect original supports and similarities.

### manifolds.manifold-layer

This selects the block whose activations define the fitted concept geometry and receive supported manifold edits. The negative default uses the loaded SAE’s layer when available, otherwise the kit’s roughly seventy-percent-depth convention. It is therefore not the same default as the steering panel’s middle layer. Depth affects both what information is available and what later computation can transform. Inspect unsteered task accuracy, resolved hook and a few explicit layers before attributing path behaviour to a concept representation.

Typical: An explicit task-relevant layer with a checked answer readout.
Source: Kit manifold-tab layer resolution and `bistro/interp/manifolds.py`.
