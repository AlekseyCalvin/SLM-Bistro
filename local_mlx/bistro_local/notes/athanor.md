# ATHANOR · hover documentation

ATHANOR edits weights without an optimizer. **Merge** combines whole checkpoints with MergeKit; **Program** applies a
small rule language directly to a checkpoint's safetensors; **Agent** lets a remote model write, score and revise those
programs; **Map** shows every tensor of the base model and which ones a program writes. Every job runs as a child
process (`merge/jobs.py`), holds the shared accelerator lease, writes one event per line, and registers its finished
output in the library.

ATHANOR refuses to start while the Menu has a model loaded (`merge/jobs.py:start`). Both sides load a full checkpoint
to measure directions or answer comparison prompts, and this app keeps one model in memory.

### athanor.method

How MergeKit combines the input checkpoints. Each method declares its own parameters, which appear below the selector;
the parameter names, defaults and descriptions come from MergeKit's `MergeMethodSpec` registry (`merge/mk.py:catalog`),
so a method added by a MergeKit release appears here without code. The method's reference URL is shown under the
selector.

The methods fall into four families:

- **Interpolation** (`linear`, `slerp`, `multislerp`, `nuslerp`, `nearswap`, `karcher`) mixes model weights directly.
  They assume the checkpoints share a lineage and tensor layout; they do not reason about what fine-tuning changed.
- **Task arithmetic** (`task_arithmetic`, `ties`, `dare_linear`, `dare_ties`, `della`, `della_linear`, `breadcrumbs`,
  `breadcrumbs_ties`, `sce`) works on task vectors, the difference between a fine-tune and the base model. They need
  a base model, and most have a sparsity or density control that keeps only part of each task vector.
- **Routing and reconstruction** (`model_stock`, `arcee_fusion`, `ram`, `ramplus_tl`) compute an architecture- or
  geometry-aware combination rather than a fixed coefficient.
- **Composition** (`passthrough`) stacks layer ranges from several models, producing a frankenmerge.

A method name is not evidence that its result is useful. A merge of unrelated fine-tunes can average away both skills;
task-vector methods can keep a capability but damage the base model's general behaviour. Compare the result with the
inputs on held-out prompts, and keep the MergeKit configuration (ATHANOR writes it to `athanor_merge.json`).

Typical: `slerp` for two checkpoints of one lineage; `task_arithmetic` with a small weight for one fine-tune's skill;
`ties` when several task vectors conflict.
Source: Kit `merge/mk.py`; MergeKit's own method registry and [MergeKit](https://github.com/arcee-ai/mergekit).

#### slerp

Spherical linear interpolation follows the short arc between the two weight vectors instead of the straight chord.
It is the usual choice for two checkpoints of the same model. `t = 0` returns the first model in the field order,
`t = 1` the second; intermediate values mix direction and length, which keeps weight norms closer to the endpoints
than a plain linear mix at the same coefficient. The base model field is required but not blended into the output.

#### linear

Weighted arithmetic mean of the inputs: $w = \sum_i \lambda_i w_i$ with the model weights as coefficients. It is
transparent and cheap, and it destroys scale when the inputs point in different directions. The optional `normalize`
rescales the weights to sum to one.

#### task_arithmetic

Applies each input's task vector, $w = w_{\text{base}} + \sum_i \lambda_i (w_i - w_{\text{base}})$. A coefficient
above one extrapolates past a fine-tune; a negative coefficient moves away from it. The base model is required and is
not a row in `models`. `density` keeps only the largest part of each task vector before adding it, and `lambda`
scales the kept part.

#### ties

Trim, Elect Sign and Merge: each task vector is trimmed to its top `density`, the per-coordinate sign is chosen by
the summed magnitudes, and only the agreeing coordinates are averaged. It reduces interference when several
fine-tunes disagree. Work on task vectors presumes a shared base; it is not a generic model blender.

#### dare_linear / dare_ties

DARE randomly drops a fraction of each task-vector coordinate and rescales the survivors by $1/(1-p)$ before the
merge (`density` sets the retained fraction, `int8_mask` quantizes the random mask). The expectation is preserved,
but the result is a different point for every seed. Set `Seed` when you compare two runs.

#### della / della_linear

DELLA prunes task-vector coordinates by magnitude with a data-dependent rule before merging: `density` is the
retained fraction, `epsilon` controls the magnitude threshold, and `rescale` restores the expected scale. The
linear variant averages, the plain variant takes the TIES-style sign consensus.

#### model_stock

Combines fine-tunes by their geometric relationship to the base, weighting each model by its distance so one
outlier cannot dominate. `filter_wise` computes the weights per tensor rather than once for the whole model. It
works best when the inputs are several LoRA or full fine-tunes of one base.

#### arcee_fusion

Arcee's fusion method combines a base model with one or more fine-tunes using a learned/derived coefficient per
model. With one input it passes the model through; it is not the same as a plain weighted average.

#### breadcrumbs / breadcrumbs_ties

Model Breadcrumbs keeps the coordinates whose task-vector magnitude exceeds a threshold, then merges the kept
parts; `gamma` sets the threshold, `density` the share retained. The TIES variant adds sign consensus. These are
useful when a fine-tune's delta is sparse and a dense average would wash it out.

#### passthrough

Stacks layer ranges from the listed models in order; the `slices` table is the output's block order. Each range is
`[from, to)` and the tokenizer comes from the first slice unless a tokenizer source is chosen. A frankenmerge can
load and answer while being structurally unlike any input; it is a composition experiment, not a quality claim.

#### nearswap

NearSwap interpolates toward the second model only in coordinates where the two weights are already close, using
`t` as the switching point. It is designed to graft a localized change without moving unrelated weights.

#### multislerp

Multi-SLERP generalizes spherical interpolation to more than two models by weighting each model's direction.
`normalize_weights` makes the coefficients sum to one; `eps` guards near-parallel directions.

#### nuslerp

NuSLERP is a non-uniform spherical interpolation that can operate row-wise (`nuslerp_row_wise`) or on flattened
tensors (`nuslerp_flatten`). Row-wise keeps each output row's direction; flatten treats the whole tensor as one
vector. They produce different geometry even with the same `t`.

#### karcher

The Karcher mean is the point on the manifold that minimizes the sum of squared geodesic distances to the inputs.
`max_iter` and `tol` control that iterative solve. It is symmetric and needs no base model, but it can be slow on
large checkpoints.

#### sce

SCE selects the top-k coordinates by a shared criterion before averaging: `select_topk` is the coordinate count and
`int8_mask` reduces the mask's memory. Selection is per tensor, so a coordinate kept in one block is not
automatically kept in another.

#### ram / ramplus_tl

Reinforced Agent Merging derives per-layer coefficients from the models' behaviour rather than a single global
weight; the Plus tensor-local variant uses a separate coefficient (`r`, `alpha`) for each tensor. `epsilon` is the
stability guard. Treat the derived coefficients as part of the result and keep the manifest.

### athanor.base-model

The checkpoint every task vector is measured against, or the reference the method names as required. It is not
automatically one of the merged models: pass it in `models` too when the output should contain its weights. Merge
configuration validation rejects a missing required base before the job starts. The field disappears for methods whose
registry contract ignores a base.


Typical: A base checkpoint that every input was fine-tuned from.
Source: Kit `merge/mk.py` and MergeKit's method contract.
### athanor.program-base

The checkpoint a weight program reads, edits and writes. It must store float weights (bf16, fp16 or fp32): a
quantized checkpoint's codes and scales are not a linear basis, and a rule that adds a direction would corrupt them.
Blank uses the Menu's current model. The program never edits the source folder; ATHANOR writes a new checkpoint under
`athanor/<output name>`.


Typical: A float-weight checkpoint of the architecture the concepts were measured on.
Source: Kit `merge/wsl.py` and `merge/jobs.py`.
### athanor.models

The checkpoints merged by the selected method. Each row carries that method's per-model parameters; a value may be a
single number or a comma-separated gradient such as `0, 0.5, 1`, which MergeKit interpolates across the model's
blocks. Row order matters for methods that name a first and second model (SLERP's `t`) and for layer stacking.


Typical: The fine-tunes or checkpoints that contain the change, with the base passed separately when the method needs it.
Source: Kit `merge/mk.py` and MergeKit's model rows.
### athanor.layer-ranges

For a passthrough merge, each row contributes the blocks `[From, To)` of one model, in the order listed. A range
outside a checkpoint's depth, an inverted range (`From >= To`), or a gap in the intended block structure is rejected
by MergeKit's contract before any weight is read.


Typical: A first model's blocks 0–9, then a second model's blocks 12–23.
Source: Kit `merge/mk.py` (passthrough).
### athanor.precision

The dtype of the written tensors: `bfloat16` (the usual choice for large models), `float16` (smaller, more prone to
overflow) or `float32` (largest, and the reference when checking a numerical change). Precision does not change the
mathematics of the method; it changes rounding, file size and the memory MergeKit needs.


Typical: `bfloat16` for a large merge, `float32` when checking a numerical change.
Source: Kit `merge/mk.py` and MergeKit `MergeOptions`.
### athanor.tokenizer

Which tokenizer the merged folder receives. `First model` uses the first input's tokenizer; `Base model` uses the
base's; `Union of all` builds one vocabulary containing every input's tokens and fills the new embedding rows from
the models that have them. A union changes token IDs, so an adapter trained against the original vocabulary no longer
lines up.


Typical: First model unless the inputs have different vocabularies and the union is intended.
Source: Kit `merge/mk.py` and MergeKit's tokenizer source.
### athanor.device

The device MergeKit's child process uses. `Automatic` takes CUDA when present, else the Apple GPU, else the CPU;
CPU is the safe option for a checkpoint whose layers do not fit the GPU. A device that the machine lacks is refused
before the merge starts.


Typical: Automatic on a machine with one usable accelerator; CPU when the merge does not fit the GPU.
Source: Kit `merge/mk.py` device rules.
### athanor.seed

Fixes MergeKit's random choices (DARE's coordinate masks, near-swap decisions and any method that samples) and the
pruning calibration's corpus windows. Blank lets MergeKit seed itself; two runs then differ. Keep the seed in the job
manifest when a comparison must be repeatable.


Methods that sample need a fixed seed for a fair comparison; methods that do not sample ignore it. The job manifest records the value, and two runs with different seeds are different experiments even when every other field matches.

Typical: One fixed seed per comparison so a DARE or near-swap difference is not sampling noise.
Source: Kit `merge/mk.py` and MergeKit `random_seed`.
### athanor.architecture-mismatch

MergeKit refuses checkpoints whose tensor names or shapes do not line up, because a silent mismatch produces a file
that cannot load. This switch passes `allow_crimes=True` to MergeKit for deliberate experiments across architectures.
The result is not validated for you: load it, answer a prompt and compare it with the inputs before publishing.


Typical: Off for normal merges; on only for a deliberate cross-architecture experiment with a load check afterwards.
Source: Kit `merge/mk.py` and MergeKit `allow_crimes`.
### athanor.donor

A second checkpoint for the `mix` rule. It must have the same shapes as the base; `mix a` moves every selected tensor
toward the donor, `a = 1` replaces it, and values outside $[0, 1]$ extrapolate or reverse. Donors are separate from
merge inputs: a program can use a donor without merging the whole model.


Typical: A related fine-tune with the same shapes, for `layers.* mix 0.5`-style programs.
Source: Kit `merge/wsl.py` and `merge/probe.py`.
### athanor.start-from

A named example of the rule language. Choosing one replaces the Program text and the Concepts table; it does not run
anything. The examples are starting points for editing, not recipes whose result is guaranteed.


A preset is a worked example of the selector grammar and of a concept definition, not a tested recipe. Read its rules, replace the concept prompts with your own contrast, and check the map before running it.

Typical: A preset close to the experiment, then edit its rules rather than starting from a blank program.
Source: Kit `merge/api.py` PRESETS.
### athanor.program

The weight program: one rule per line, `<selector> <op> [args]`, applied in order. A selector matches canonical
tensor paths segment by segment (`*`, `embed`, `head`, `norm`, `layers.10-13`, `layers.*.mlp`,
`layers.12.mlp.down_proj`). The ops are listed under the field's hover text; each is a deterministic edit except
`noise`, which uses its seed.

The program is applied to the original checkpoint each run; lines do not accumulate across jobs. The output keeps
`athanor_edit.json` with the program, its inputs, and for every changed tensor the changed-entry count, relative
change and base/edited SHA-256. `Map` resolves each rule against the real tensors before the job starts.

Typical: two or three rules on a named part, then a comparison prompt and a keep prompt.
Source: Kit `merge/wsl.py`; after webWeightSpace's weight-space programs.

#### mix

`mix a [donor]` moves the selected weights toward a donor: $w \leftarrow w + a(d - w)$. Use it for task arithmetic
inside a program, or to blend one part (say `embed`) without touching the rest.

#### scale

`scale k` multiplies the selected tensors by a constant. It changes the model's scale as well as its direction;
a small value is a blunt but useful ablation.

#### zero

`zero` sets the selected tensors to zero. On an output projection this removes that part's contribution; on `embed`
it removes the input embedding and usually breaks the model.

#### noise

`noise s [seed]` multiplies each weight by $1 + sN(0,1)$. It is a perturbation experiment, not a merge: output
quality falls quickly as `s` grows.

#### skip

`skip` makes a block the identity on the residual stream by zeroing its attention and MLP output projections (and
their biases). The block still runs; its contribution is removed.

#### zero-heads

`zero-heads a-b` zeroes the input columns of the output projection for heads `a` through `b`, so those heads write
nothing. The head range and head size come from the checkpoint's config; a model whose head layout is unknown is
refused.

#### steer

`steer concept c` adds $c u$ to every token's MLP output in the selected blocks by a rank-one edit of
`mlp.down_proj`. `u` is measured by the concept's positive minus negative prompts at the concept's block. The edit
uses the mean MLP input to turn an output-space direction into a weight update; a few adjacent middle blocks with
`c` around 0.5–2 is a usual start.

#### ablate

`ablate concept [k]` removes the projection onto the concept direction from the selected output projections:
$W \leftarrow W - k \hat u \hat u^\top W$. It is a geometric removal, not a guarantee that the concept disappears
from later computation.

#### inject

`inject word c` changes the value projection's bias so attention adds $c$ times the unit embedding of `word` at
every position. It needs a model with a value-projection bias; models without one are refused.

### athanor.concepts

Directions measured on the base model. Each row names a concept, the block whose residual state is read, and two
sets of prompts separated by `|`: examples that carry the concept and near-neighbour examples that do not. The
direction is the mean residual after that block on the first set minus the mean on the second, so the contrast, not
the absolute sentences, defines it.

The edit assumes the measured residual direction can stand in for the concept at the edited layers. For `steer`, the
mean MLP input on neutral text converts the direction to a weight-space update; for `ablate`, the direction is
projected out. Neither operation proves a single semantic unit. Inspect the positive and negative prompts, then test
held-out prompts.


Typical: One concept with four or more positive prompts and the same number of near neighbours.
Source: Kit `merge/probe.py`; after webWeightSpace's `make_steer_vector.py`.
### athanor.prompts-to-compare

Prompts answered greedily by the base and the edited model, side by side. The KL shown for each is the mean
next-token divergence $\mathrm{KL}(p_{\text{base}}\,\|\,p_{\text{edited}})$ over the prompt positions; 0 means the
two distributions agree. These are the prompts the edit is supposed to change, so a useful edit raises their KL
without raising the keep prompts' KL.


Typical: Two or three prompts whose answers should show the change.
Source: Kit `merge/jobs.py` and `merge/probe.py`.
### athanor.prompts-that-should-not-change

The control set. A large KL here means the edit moved unrelated behaviour. Keep these prompts varied (ordinary prose,
code, a question in another language, a refusal) and compare them before deciding the edit is specific.


Choose prompts that exercise different behaviour rather than paraphrases of the goal: ordinary prose, a code question, a refusal, a factual question in another language. If the edit raises their KL, it moved something general, not only the target skill.

Typical: Several ordinary, code and refusal prompts as the control set.
Source: Kit `merge/jobs.py` and `merge/probe.py`.
### athanor.answer-length

Greedy tokens generated for every comparison prompt, base and edited. Longer answers expose delayed damage; shorter
ones make the comparison cheap. This does not change the edit or the KL measurement's definition.


Every prompt is answered greedily, so the same seed and weights give the same text. The KL is measured over the prompt's next-token distributions, not the generated answer; a long answer therefore adds comparison cost without changing that number's meaning.

Typical: Around 80 tokens for a first comparison; longer only after the short runs separate.
Source: Kit `merge/jobs.py`.
### athanor.output-name

The name of the result under the library's `athanor/` folder. The folder receives the checkpoint, the manifest and
the tokenizer; a name that already exists is refused rather than overwritten. An edit manifest includes the program
and hashes, so an output can be audited later.


Typical: A name that says the method, inputs and round, such as `ocean-steer-b12`; never reuse a previous output.
Source: Kit `merge/jobs.py` and `library.target`.
### athanor.model-that-programs

The remote model that writes programs in Agent mode. Any provider id the app knows works (for example
`openrouter:vendor/model`, `openai:…`, `anthropic:…` or `ollama:…`); keys come from the masthead sign-ins. The model
sees the goal, the weight map, the base answers and each round's result. A free OpenRouter model can run the loop;
a stronger model usually writes more careful programs.


Typical: A free OpenRouter model for a first loop; a stronger model for a harder edit.
Source: Kit `merge/agent.py` and `remote.py`.
### athanor.goal

The behaviour the edited model should show, in plain words. The agent uses it when scoring and revising; it is not
parsed as a program. Write it as an observable change ("answer in French when asked in French", "stop repeating the
same clause") rather than an internal mechanism.


Typical: One observable change, such as `answer in French when the question is French`.
Source: Kit `merge/agent.py`.
### athanor.rounds

How many write–edit–compare rounds the agent may take. Each round is one program, one full edited checkpoint and one
comparison pass, so the cost grows with the round count and the answer length. The agent can stop earlier with
`VERDICT: done`; otherwise the best scored round is kept.


Typical: Six rounds for a first run, with a goal and keep prompt that expose over-editing.
Source: Kit `merge/agent.py`; after iWSP (Singh et al.).
### athanor.param-weight

The coefficient for one model in an interpolation or task-vector method. A list interpolates across the blocks
(`0, 0.5, 1` ends at the model's own value at the last block). The meaning depends on the method: a mixing coefficient
for `linear`/`slerp`, a task-vector scale for `task_arithmetic`, and a per-model weight for `ties` and its relatives.


Typical: A small value for a first task-vector merge, then a sweep across the weights.
Source: MergeKit parameter registry and kit `merge/mk.py`.
### athanor.param-density

The fraction of each task vector kept before merging. Lower values keep only the largest changes and reduce
interference; too low a value discards the fine-tune. It is a fraction, not a count, and it interacts with the
method's `lambda` or `gamma` threshold.


Typical: Start near 0.5 and compare the result with a denser merge at the same weight.
Source: MergeKit parameter registry; DARE/TIES method definitions.
### athanor.param-lambda

The scale applied to a task vector or to a sparsity penalty, depending on the method. In task-vector merges it
multiplies $(w_i-w_{\text{base}})$; in DARE/TIES it scales the kept coordinates. A larger value can preserve a skill
but also import the fine-tune's damage to the base.


Typical: Scale the task vector rather than the whole model; sweep one value at a time.
Source: MergeKit parameter registry.
### athanor.param-gamma

The magnitude threshold used by Model Breadcrumbs. Coordinates whose task-vector magnitude falls below the
threshold are dropped before the merge; the surviving set is what the method actually averages.


It is a magnitude cutoff, not a fraction: coordinates whose task-vector entry falls below it are removed before the merge. Raising it makes the result sparser and more dependent on the few largest changes; lowering it approaches the unpruned merge.

Typical: A threshold near the task vector's median magnitude, then inspect the kept fraction.
Source: Model Breadcrumbs and MergeKit's parameter registry.
### athanor.param-epsilon

A numerical guard or a threshold, depending on the method. DELLA uses it in its magnitude rule; RAM uses it to keep
the derived coefficients stable. It is not a learning rate.


In DELLA it is compared with a task-vector magnitude before a coordinate is kept; in RAM it keeps a derived coefficient away from a singularity. Both meanings are method-specific, so read the method's own documentation rather than carrying one value across methods.

Typical: Leave the method default until a numerical failure or an unstable coefficient appears.
Source: MergeKit parameter registry.
### athanor.param-scale

A per-model multiplier for passthrough slices. It scales the stacked block's contribution; the default leaves the
slice as it is.


A passthrough merge copies blocks as they are; this multiplier scales a slice's contribution instead. Values other than one are an intervention on the stacked model, so compare the result with the unscaled stack before attributing a change to the layer order.

Typical: Leave the default for a clean stack; use a scale only to match a block's contribution.
Source: Kit `merge/mk.py` and MergeKit's passthrough contract.
### athanor.param-int8-mask

Stores the method's selection mask as int8 instead of a wider type. It reduces memory during a large merge and does
not change which coordinates the mask selects.


The selection itself is unchanged; only the stored mask is narrower. On a large model the mask can be as large as the task vector, so this is a memory choice, and it is safe to leave on when the method offers it.

Typical: On when a dense mask would double the merge's memory.
Source: MergeKit parameter registry.
### athanor.param-normalize

Rescales the method's coefficients to sum to one before applying them. It changes the output's overall scale, not
the relative weighting of the inputs.


Without it, the coefficients are used as written, so a set that sums to two doubles the merged magnitude. Normalization divides by the sum and leaves the relative shares unchanged; it does not normalize each tensor's weights.

Typical: On when the coefficients express relative importance rather than exact shares.
Source: MergeKit parameter registry.
### athanor.param-normalize-weights

Normalizes the per-model weights in Multi-SLERP. It is useful when the coefficients were chosen as relative
importance rather than as exact shares.


Multi-SLERP's coefficients express how much each model should pull the result. Normalizing them makes the pull comparable across runs with different coefficient scales; it does not make the models equally similar or equally useful.

Typical: On when the weights were chosen as relative importance.
Source: MergeKit parameter registry.
### athanor.param-rescale

Restores the expected magnitude of coordinates after DARE-style dropout, so removing a fraction of a task vector
does not shrink the result. Turn it off only when the smaller magnitude is the intended effect.


Dropping a fraction of a task vector shrinks its expected norm. Rescaling by the inverse keep probability restores the original scale on average, so a DARE merge is not simply a weaker version of the dense one; turn it off when the shrinkage is the intended ablation.

Typical: On for DARE-style dropout when the expected magnitude should be preserved.
Source: MergeKit parameter registry and DARE.
### athanor.param-select-topk

The number of coordinates SCE keeps per tensor before averaging. A small value makes the merge sparse and local; a
large value approaches a plain average.


SCE keeps the top coordinates by its selection score, then averages the survivors. The count is per tensor, not per model, so a large MLP projection and a small norm can retain different numbers of coordinates relative to their size.

Typical: A small top-k for a local edit, a large one to approach a plain average.
Source: MergeKit parameter registry; SCE.
### athanor.param-filter-wise

Computes Model Stock's combination weights per tensor rather than once for the model. It follows the tensor
structure, so a block with a different scale is not forced to share one coefficient.


A single coefficient assumes every tensor contributes on the same scale. Filter-wise weighting computes one per tensor, which matters when attention and MLP projections have different norms, or when a fine-tune changed only one part of the block.

Typical: On for a model whose per-tensor scales differ; off for a uniform average.
Source: Model Stock and MergeKit's parameter registry.
### athanor.param-max-iter

The iteration cap for Karcher mean's geodesic solve. More iterations can improve the mean; they also make the merge
slower, and a value that never converges is no better than a smaller one with `tol` set honestly.


Karcher mean solves an iterative geodesic average; this caps the number of steps. Compare the returned point at two caps before trusting a tight tolerance: a solve that hits the cap has not converged, and a larger cap only helps if the input geometry needs it.

Typical: Leave the default for a first merge; raise it only if `tol` shows the solve stopped early.
Source: MergeKit parameter registry; Karcher mean.
### athanor.param-tol

The convergence tolerance for Karcher mean. The solve stops when successive estimates move less than this; too
loose a value stops before the mean is stable.


The solve stops when the estimate moves less than this between iterations. Too loose a tolerance returns a point that is not the mean; too tight a one spends iterations on numerical noise. Pair it with `max-iter` and inspect convergence.

Typical: A loose tolerance for a quick check, a tighter one before publishing.
Source: MergeKit parameter registry; Karcher mean.
### athanor.param-eps

A small numerical guard for Multi-SLERP or NuSLERP when directions are nearly parallel. It prevents division by a
near-zero denominator without changing well-conditioned inputs.


A denominator guard matters most when two inputs are nearly parallel or a row has almost no variation; without it the interpolation direction can be dominated by rounding. It does not tune the geometric result on well-conditioned tensors.

Typical: Leave the default unless two inputs are nearly parallel.
Source: MergeKit parameter registry; Multi-SLERP.
### athanor.param-row-wise

NuSLERP's row-wise mode treats each output row as a separate direction. It preserves per-row geometry; the flattened
mode treats the whole tensor as one vector and can rotate unrelated rows together.


Each row has its own norm and direction, and a row-wise arc keeps them separate. Flattened interpolation can trade magnitude between rows; inspect a small matrix when the distinction matters, because the two modes share a name and a `t`.

Typical: On when each output row has its own direction; off for one global arc.
Source: MergeKit parameter registry; NuSLERP.
### athanor.param-flatten

Flattens the tensors before NuSLERP's interpolation. It is the counterpart of row-wise: one global arc rather than
many row-local arcs.


Row-wise NuSLERP preserves each output row's own direction; flattening treats the whole matrix as one vector. On a square attention projection the two modes can rotate different rows together, so the same `t` is not the same intervention.

Typical: On for one global interpolation; off for row-local geometry.
Source: MergeKit parameter registry; NuSLERP.
### athanor.param-r

The ratio parameter of RAM Plus's tensor-local weighting. It controls how strongly a tensor's derived coefficient
may depart from the model-wide one.


In RAM Plus it controls how far a tensor-local coefficient may move from the global one. A small ratio keeps the merge close to the model-wide solution; a large ratio lets one tensor dominate on its own evidence.

Typical: Leave the default for a first RAM Plus merge; change it only with a fixed seed.
Source: MergeKit parameter registry; RAM Plus.
### athanor.param-alpha

The blend or damping coefficient in RAM Plus. It sets how much of the tensor-local estimate is applied; zero falls
back toward the global merge.


RAM Plus uses it as a damping factor between a tensor's own derived coefficient and the model-wide one: large values follow the local estimate, zero keeps the global merge. It is not SLERP's `t` and does not set a task-vector scale.

Typical: Zero is the global fallback; raise it only after the comparison shows a local benefit.
Source: MergeKit parameter registry; RAM Plus.
### athanor.param-t

The interpolation position for SLERP and NearSwap. `t = 0` keeps the first model, `t = 1` the second, and values outside that range extrapolate. NearSwap uses it as the closeness threshold rather than a global mix.


SLERP moves along the spherical arc between the two weight vectors: zero is the first model, one the second, and intermediate values mix direction and magnitude. NearSwap uses the same name for a closeness threshold, so read the method before copying a value.

Typical: 0 and 1 first, then intermediate values for a specific blend.
Source: MergeKit parameter registry; SLERP and NearSwap.
#### Concept steering

The preset measures an "ocean" direction at block 12 from sea sentences against ordinary sentences, then adds it to
the MLP output of blocks 10–13. It is an example of `steer` with a contrast that is easy to inspect; the result is a
demonstration, not a claim that the direction is the model's only ocean feature.

#### Remove a direction

The preset measures a repetitive-loop direction at block 16 and projects it out of blocks 14–19. Use it to see how an
ablation changes continuation style; keep the ordinary control prompts, because removing a direction can also remove
useful repetition.

#### Silence heads

The preset zeroes heads 0 and 1 of block 3. It is the smallest readable `zero-heads` experiment: the model still
runs, and the comparison shows what those heads contributed on the chosen prompts.

#### Skip blocks

The preset makes blocks 20–21 the identity. It tests how much of the answer survives without those layers; a large
KL on keep prompts is expected, not a failure of the program.

#### Task arithmetic

The preset mixes every block and the embedding halfway toward a donor. It is the weight-program form of a linear
merge; choose a donor with the same architecture and a related fine-tune.
### athanor.prune-method

What the prune removes: whole blocks, individual weights, or mixture-of-experts experts. Pruning removes the parts
of a model that contribute least, measured on calibration text, and then a short healing run restores most of the
quality. Every method writes a new safetensors checkpoint into the library, which loads in BISTRO chat like any
other model. Pick by what your model is and what you need: depth for almost any model, Wanda for the finest-grained
sparsity, experts for MoE checkpoints.

#### Depth · drop blocks

Removes the blocks that change the hidden state least. Score each block on calibration text, remove the quietest,
then heal with a short LoRA run. This is the classic layer-pruning recipe.

Typical: MMLU accuracy stays flat until 40–50% of layers removed for Llama-2, 35% for Mistral-7B, 25% for Phi-2 and
20% for Qwen, then falls to random; perplexity heals back near the original.
Source: Gromov et al. 2024, arXiv:2403.17887 (angular distance + QLoRA healing); Men et al. 2024, arXiv:2403.03853 (block influence).

#### Wanda · sparse weights

Zeros the smallest |W|·‖X‖₂ weights per output row, to a chosen sparsity or a 2:4 pattern, with no weight update.
The saved file keeps its size (the zeros are stored); the win comes from sparse runtimes and the headroom for
compressed formats.

Typical: on LLaMA-2-7B, 50% unstructured costs about 1.3 perplexity on WikiText-2 (5.12 → 6.42); 2:4 costs more
(11.02) but runs on hardware 2:4 kernels; 4:8 lands between (7.97).
Source: Sun et al. 2023, arXiv:2306.11695 (ICLR 2024); numbers from the paper's LLaMA-2 table.

#### Experts · MoE

Measures each expert's router-weighted use on calibration text, drops the least-used set in every layer, reindexes
the survivors and rewrites the router. REAP's published Qwen3-Coder checkpoint prunes 128 experts to 103 (20%
lighter) near-losslessly.

Typical: near-lossless at 20% expert pruning on Qwen3-Coder; the paper reports near-lossless code generation even
at 50% on Qwen3-Coder-480B and Kimi-K2.
Source: Lasby et al. 2025, arXiv:2510.13999 (REAP); cerebras/Qwen3-Coder-REAP-25B-A3B model card.
### athanor.prune-framework

Which runtime measures the scores. PyTorch and MLX models are the same files; this only chooses the loader.
Automatic uses the app's own choice for the checkpoint — MLX on Apple silicon when the weights are float and MLX
knows the architecture, PyTorch otherwise. The saved checkpoint is plain safetensors either way, and BISTRO loads
it with its own runtime choice.

#### Automatic
#### PyTorch
#### MLX

The PyTorch scorer runs on the chosen Device; the MLX scorer always uses the Apple GPU. Wanda and expert pruning
score with PyTorch, so pick PyTorch there. The scores are the same recipe in both runtimes (block influence and
angular distance), measured with the runtime's own numerics.
### athanor.prune-criterion

How the blocks to remove are chosen, and what the Blocks number means. All criteria never remove the final block
before the output head: the papers find it is almost never redundant.

#### Block influence

ShortGPT's metric: for each block, one minus the mean cosine between its input and output over the calibration
tokens. A block that barely changes the state scores near zero and is the safest to remove. Removes the n blocks
with the lowest influence, anywhere in the stack.

Typical: ShortGPT removes 10–25% of layers with small benchmark drops; its paper finds higher layers more redundant.
Source: Men et al. 2024, arXiv:2403.03853.

#### Angular distance · run

Gromov et al.'s metric: the angular distance between the state before block ℓ and after block ℓ+n, on the final
token, averaged over the calibration windows. The contiguous run of n blocks with the smallest distance is removed
— the paper's principal algorithm.

Typical: the paper's Figure 1: distances fall toward the deeper layers, so the chosen run usually sits there; the
final layer always shows near-maximal distance.
Source: Gromov et al. 2024, arXiv:2403.17887, eq. 7.

#### Deepest · simple

Removes the deepest n blocks above the final one, no scoring at all: the paper's simple heuristic, which needs a
load of nothing but the weights. It performs near the similarity-informed run once healed.

Source: Gromov et al. 2024, arXiv:2403.17887 §4.4.
### athanor.prune-blocks

How many blocks to remove. For Block influence, the n quietest; for Angular distance, the best run of n; for
Deepest, the deepest n above the final block. Keep at least one block, and keep in mind the paper's numbers:
small models tolerate less removal than large ones.

Typical: 10–25% of layers for a first experiment; Gromov et al. hold MMLU flat to 40–50% removed on Llama-2 and to
20–25% on Phi-2 and Qwen.
Source: arXiv:2403.17887; arXiv:2403.03853.
### athanor.prune-choose

Exact block indexes to remove, overriding the criterion — for when you have seen the scores and want to pick the
blocks yourself. Write them as indices and ranges: `4,7` or `10-14`. Run Score only first to see the per-block
influence, then remove exactly what you choose.
### athanor.prune-sparsity

The share of each weight matrix that Wanda zeroes: 50% keeps the top half of every output row's
|weight| × input-activation scores. The paper's headline setting is 50% unstructured; higher sparsity costs more
perplexity, and 2:4 patterns need exactly half.

Typical: LLaMA-2-7B at 50% unstructured: 5.12 → 6.42 WikiText-2 perplexity; magnitude pruning reaches 14.89 at the
same sparsity.
Source: Sun et al. 2023, arXiv:2306.11695 (Table, LLaMA-2).
### athanor.prune-pattern

The shape of the sparsity Wanda leaves behind. Unstructured keeps the best weights anywhere in each row; 2:4 keeps
the two largest scores in each group of four consecutive input features, the pattern NVIDIA GPUs since Ampere
accelerate in hardware (and the reason 2:4 matters for Colab). 2:4 is always exactly 50%.

#### Unstructured
#### 2:4

The paper's 2:4 results cost more perplexity than unstructured at the same 50% (11.02 vs 6.42 on LLaMA-2-7B
WikiText-2), but only 2:4 turns sparsity into faster, smaller computation on supported hardware.
Source: Sun et al. 2023; PyTorch semi-structured sparsity.
### athanor.prune-keep

How many experts survive per layer after dropping the least-used ones. Usage is the router's softmax weight for the
expert times the norm of the input it receives, summed over the calibration tokens and all layers (REAP). The same
expert indexes are dropped in every layer, so the checkpoint stays loadable by every runtime. At least the model's
experts-per-token must stay — the app refuses less.

Typical: REAP's Qwen3-Coder keeps 103 of 128 experts (20% lighter) with benchmark scores equal or better on
HumanEval and MBPP; at most half can usually go before quality falls.
Source: Lasby et al. 2025, arXiv:2510.13999; cerebras/Qwen3-Coder-REAP-25B-A3B model card.
### athanor.prune-calibration

The text the scores are measured on: windows of general prose from the app's built-in corpus. More samples smooth
the scores; the papers used large C4 slices (Wanda: 128 sequences of 2048 tokens; Gromov et al.: 10k samples for
the distance plots). A few hundred tokens is enough for a first read on a small model.

Typical: 4 samples of 128 tokens for a quick score; raise both for large models or when two blocks score nearly
equally.
Source: arXiv:2306.11695; arXiv:2403.17887.
### athanor.prune-score-only

Measure and show the scores without writing a checkpoint: the per-block influence, the angular distances, the
expert usage or the sparsity report. Read the scores, then either run the prune as set or type your own blocks in
Choose blocks. No model is written and nothing is registered in the library.

### athanor.adapters-base

The unquantized float base checkpoint (`bfloat16`, `float16`, or `float32`) into which one or more LoRA adapters are
folded. Quantized checkpoints (AWQ, GPTQ, 4-bit) cannot be merged in place; choose the matching float base such as
`Qwen/Qwen3-8B` and, if you want a smaller inference build afterwards, quantize on load in BISTRO.

Typical: `Qwen/Qwen3-8B` in `bfloat16` on a Colab L4 (22 GB VRAM).
Source: Kit `merge/adapter_merge.py`.

### athanor.adapters-list

One or more PEFT LoRA adapters (Hub repo IDs or local folders) and their linear scaling weights. Each adapter $i$ is
scaled by $w_i \cdot \alpha_i / r_i$ and folded sequentially into the float base with `merge_and_unload(safe_merge=True)`:

$$
W_{\text{merged}} = W_0 + \sum_{i} w_i \,\frac{\alpha_i}{r_i}\, B_i A_i
$$

Sequential exact scaling handles adapters with different ranks ($r_i$) or different target-module sets without SVD
approximation error and without holding more than one adapter in GPU memory at once. A weight of `1.0` applies the
adapter as trained; `0.5` halves its delta; negative weights move away from the adapter.

Typical: `1.0` for a single domain adapter; `0.5`–`0.7` each when combining two or three adapters so their deltas do not saturate the base weights.
Source: Kit `merge/adapter_merge.py`; PEFT `merge_and_unload`.

### athanor.adapters-target

Where the merge executes. Choose a local device (`Automatic`, `CPU`, `Apple GPU`, `CUDA`) or any running remote
Compute session (such as a Colab L4 or A100 started from the Menu's `Colab…` button). When a remote session is chosen,
ATHANOR unloads any active chat model on that machine to free VRAM, streams live progress into the same ATHANOR run
view, and releases the session back to `ready` when finished without stopping the machine.

Typical: A Colab L4 for 7–9B `bfloat16` merges (~16 GB weights).
Source: Kit `merge/remote.py`.

### athanor.adapters-push

Upload the finished merged safetensors checkpoint and generated model card directly to the signed-in Hugging Face
account (`HfApi.create_repo` + `upload_folder`). When running on a remote Colab GPU, the upload streams straight from
the remote machine's network without downloading gigabytes to your laptop first. Requires a write-capable Hugging Face
sign-in from the masthead.

Typical: On when merging an 8B+ checkpoint on Colab so you can immediately load the merged repo on any GPU or quantize it on load.
Source: Kit `merge/adapter_merge.py`; Hugging Face Hub `HfApi.upload_folder`.

### athanor.adapters-hub-repo

Target Hugging Face repository in `owner/name` format (for example `your-handle/qwen3-8b-merged`). Created
automatically if it does not yet exist; updated in place if it does.

### athanor.adapters-hub-private

Controls repository visibility on Hugging Face Hub. Defaults to **on (private)** so experimental merges stay visible
only to your signed-in account until you explicitly publish them.

### athanor.adapters-keep-local

When merging on a remote GPU and uploading to the Hub, leave this off to skip transferring the full multi-gigabyte
merged checkpoint back to this machine's disk; the remote staging directory is removed once the Hub upload finishes,
and **Open in BISTRO** loads directly from your private Hub repository. Turn it on when you also want a local folder
copy under `athanor/<name>`.
