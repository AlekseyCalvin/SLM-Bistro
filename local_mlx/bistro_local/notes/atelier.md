# Atelier Notes


### atelier.model
This field selects the base or instruction checkpoint that ATELIER adapts or fine-tunes during the run; leaving it blank uses the model currently selected in the Menu.

Every fine-tuning run inherits the vocabulary, positional encoding, residual-stream geometry, and pretraining priors of its parent checkpoint. A LoRA or DoRA adapter trained on one checkpoint (`Qwen/Qwen3-0.6B`) is a set of low-rank delta matrices $\Delta W \in \mathbb{R}^{d_{\text{out}} \times d_{\text{in}}}$ bound to that exact hidden dimension, layer count, and tokenizer vocabulary; it cannot attach to a different model family or parameter size. Choose a base checkpoint (`Qwen3-0.6B-Base`, `SmolLM2-360M`) when teaching a new domain format or chat template from scratch, and choose an instruction-tuned checkpoint (`Qwen3-0.6B`, `SmolLM2-1.7B-Instruct`) when sharpening an existing assistant on tool calls, reasoning traces (`DFT`), or preference pairs (`DPO`, `ORPO`, `GRPO`). On our M1 Max (`BENCHMARKS.md`), a 20-step LoRA SFT run on `Qwen3-0.6B` completes in 4.1 s on MLX Metal (1,920 MB peak RAM) and 8.9 s on `Qwen3-1.7B` (3,680 MB peak RAM). Keep the parent checkpoint and revision fixed whenever you compare two training methods. Changing the base changes the experiment.

Typical: Start with a 0.6B–1.7B checkpoint (`Qwen/Qwen3-0.6B` or `HuggingFaceTB/SmolLM2-1.7B-Instruct`) and keep its revision fixed across ablations.
Source: Hu et al., *LoRA: Low-Rank Adaptation of Large Language Models* (2021), [arXiv:2106.09685](https://arxiv.org/abs/2106.09685).

### atelier.adapter
This selector chooses whether ATELIER updates a parameter-efficient adapter (`lora`, `dora`, `qlora4`, `qlora8`, `ia3`, `gpart`, `gaws`, `gaws_d`) beside frozen weights or updates `full` dense weights.

Full fine-tuning updates every weight matrix $W \in \mathbb{R}^{m \times n}$ in the model, requiring full-sized gradient tensors and two fp32 AdamW state buffers ($8$ bytes per parameter) alongside the weights. Parameter-efficient adapters freeze $W$ and learn a compact parameterization $\Delta W$ instead:

$$W' = W_0 + \Delta W(\theta)$$

Here $W_0$ is the frozen base weight matrix and $\theta$ is the small trainable parameter vector (`LoRA` low-rank factors $B A$, `DoRA` directional-magnitude decomposition, `IA³` multiplicative activation vectors, or `GPart`/`GAWS` Kronecker and partition structures). Freezing $W_0$ cuts optimizer state memory by $>98\%$ and prevents catastrophic forgetting on small datasets. On a 2-core CPU Space or 16 GB Mac, `qlora4` and `qlora8` also compress the frozen base $W_0$ to 4-bit or 8-bit integer blocks while keeping adapter gradients in floating point. On MLX Metal, built-in 4-bit checkpoints (`mlx-community/Qwen3-1.7B-4bit`) train `lora` or `dora` adapters directly on top of the 4-bit base without dequantizing the whole trunk in RAM. Adapters keep the base model intact.

Typical: `lora` for standard adaptation; `dora` when rank-16 LoRA plateaus; `qlora4` on PyTorch when unified memory is tight.
Source: Mangrulkar et al., *PEFT LoRA Conceptual Guide* (2023), [PEFT adapter documentation](https://huggingface.co/docs/peft/main/en/conceptual_guides/lora).

#### lora

Learn two thin matrices beside each selected weight matrix: $W x + (\alpha/r)BAx$. The base stays frozen. This is a compact, reversible way to learn a task or style, but its low rank restricts the possible update. Choose rank, alpha and target modules together. Start with rank 16 and alpha 32, then compare held-out examples before increasing capacity. Source: [Hu et al., LoRA](https://arxiv.org/abs/2106.09685).

#### dora

Separate a weight update into direction and magnitude: the low-rank adapter learns direction, while a magnitude parameter learns column or row norms according to the implementation. This can express changes that ordinary LoRA misses, with extra parameters and normalization work. It remains an adapter method, so the base is frozen. Compare against LoRA at the same rank and data rather than assuming an improvement. Source: [Liu et al., DoRA](https://arxiv.org/abs/2402.09353).

#### qlora4

Train adapters while the base weights are stored at about four bits per weight, plus scales and metadata. Adapter arithmetic and activations use higher precision. This saves base-weight memory but introduces quantization error and dequantization work. The kit uses backend-specific quantization; this name does not promise the NF4 and double-quantization recipe of the original paper. Retain a compatible already quantized checkpoint. Source: [Dettmers et al., QLoRA](https://arxiv.org/abs/2305.14314).

#### qlora8

Train adapters with an eight-bit base. The extra base storage compared with four bits can preserve weight detail, at a higher memory cost. Neither bit width guarantees a faster backward pass: kernels and device matter. Keep the existing quantized checkpoint when the selected runner supports adapter gradients through it. Compare held-out loss and peak memory with four-bit training on the same examples.

#### ia3

Learn vectors that multiply internal attention keys, values and feed-forward activations. These are scale changes, rather than the additive matrix update learned by LoRA. The parameter count is small, but the permitted change is also constrained and the architecture must expose supported modules. Use it for a compact task adaptation; compare with LoRA when the new task requires a larger change. Source: [Liu et al., IA³](https://arxiv.org/abs/2205.05638).

#### gpart

Tie many otherwise separate weight updates to entries in one shared parameter vector. A fixed partition assigns each weight to a group; all weights in that group receive a related update. This trades a very small trainable state for a strong constraint on the update. Group count, partition seed and scaling determine that constraint. This is the local structured-adapter implementation, not a low-rank factorization. Source: `bistro/structured_adapters.py`.

#### gaws

Learn one smaller matrix per adapted layer and repeat it across diagonal blocks: 

$$
\Delta W=I_s\otimes G
$$

Here $\Delta W$ is the added weight update, $s$ is the number of groups, Iₛ is an identity matrix, G is the learned shared block, and ⊗ denotes a Kronecker product: repeating/scaling blocks according to the other factor.

Splits reduce independent parameters by sharing the same transformation across groups. It is a block-structured update rather than a global random partition. Inspect each layer's compatible split count and compare held-out performance at a matched parameter budget. Source: `bistro/structured_adapters.py`.

#### gaws_d

Learn a small matrix that mixes groups while repeating its coefficients across within-group coordinates: 

$$
\Delta W=D\otimes I_m
$$

Here $\Delta W$ is the added update, D is the learned group-mixing matrix, Iₘ is an identity over within-group coordinates, and ⊗ is the Kronecker product. This is a different sharing pattern from repeating one learned block on the diagonal.

The kit requires compatible equal split widths and optionally multiplies by a learned diagonal gain. This is distinct from GAWS's repeated block matrix and from GPart's global vector. Inspect supported layers before comparing capacity. Source: `bistro/structured_adapters.py`.

#### full

Update all trainable model weights instead of placing a small adapter beside them. This permits a broader change but needs gradients and optimizer state for far more parameters, and can overwrite useful prior behaviour. Quantized inference weights usually cannot be treated as ordinary full-precision trainable parameters. Begin with a much lower learning rate than an adapter run, a small model and a measured memory check.

#### adalora

Allocate the adapter budget adaptively instead of fixing one rank for every layer. It starts near the requested rank, scores singular directions by their importance to the loss and prunes the least useful ones as training proceeds, approaching the target rank by the end of the run. ATELIER sets the initial rank to `max(2, Rank r)`, the target to about half of it and the schedule to the run's step count. Use it when you do not know which layers need capacity; compare final validation loss against a fixed-rank LoRA at the same parameter count. Source: Zhang et al., "AdaLoRA" (ICLR 2023); PEFT 0.21 tuner documentation.

#### adamss

Train several low-rank subspaces in parallel and allocate more subspaces to the layers that use them most. The adaptive subspace allocation callback updates that allocation during the run, so the effective budget moves toward useful layers rather than staying uniform. ATELIER passes the shared rank and target modules to PEFT's AdamSS tuner. Because it adds state and scheduling, run a few steps first and compare against plain LoRA before committing to a long job. Source: PEFT 0.21 `adamss` tuner configuration.

#### adaption_prompt

Train a small recurrent prompt adapter inserted into a subset of transformer blocks. Each block prepends learned prompt tokens whose length comes from `Virtual tokens`; the rest of the model stays frozen. The approach is compact and touches attention keys and values rather than weight matrices, so it suits a task that can be described by a fixed instruction. ATELIER caps the number of adapted blocks at the model's depth. Compare with prompt tuning before choosing it. Source: Li and Liang, "Prefix-Tuning" (ACL 2021); PEFT 0.21 `adaption_prompt` tuner.

#### beft

Train a binary or sparsely gated set of adapter entries selected by a learned mask. The frozen base weights are combined with a compact set of trainable parameters whose support can change during training, so only a fraction of the adapter is active at any moment. ATELIER builds PEFT's BeFT configuration from the shared rank and target modules. Treat it as an experimental tuner: check that trainable parameters stay small and that validation loss improves before using it on a longer run. Source: PEFT 0.21 `beft` tuner configuration.

#### boft

Butterfly orthogonal fine-tuning: constrain each update to products of small orthogonal rotation blocks, which preserves the norm of the transformed features. ATELIER derives `boft_block_size` from `Block size` by rounding down to a divisor of the hidden width, and forwards `Dropout` as the BOFT dropout. Orthogonality can stabilize training when the update must not rescale activations, but the structured rotations cost more than a plain low-rank product. Compare step time as well as loss with OFT and LoRA. Source: Liu et al., "BOFT" (ICLR 2024); PEFT 0.21 `boft` tuner.

#### c3a

Use circular or convolution-structured low-rank adapters: a small kernel is reused across positions or channels, sharing parameters more aggressively than independent per-layer matrices. ATELIER sets the tuner's block size from `Block size` (clamped to a divisor of the hidden dimension) and passes `Rank r` where the constructor accepts it. That sharing reduces trainable state but restricts which weight changes can be expressed. Try it on a small model first and inspect the reported trainable-parameter count. Source: PEFT 0.21 `c3a` tuner configuration.

#### cartridge

Train a compact retrieval-style adapter that learns a small bank of token-level corrections and a router selecting among them. It is a prompt-adjacent method: trainable state is stored outside the frozen weight matrices and looked up per token. ATELIER supplies `Virtual tokens` where the constructor expects a token count. Because routing is discrete, compare its loss curve with a smoother prompt-tuning baseline on the same data. Source: PEFT 0.21 `cartridge` tuner configuration.

#### cpt

Context prompt tuning trains a set of continuous prompt tokens attached to specified token ids, with masks deciding which positions and token types are trainable. ATELIER defaults the token ids to the first three vocabulary entries and builds matching masks, then uses `Virtual tokens` for the prompt length. It is useful when the task can be steered by a learned prefix without touching weights. Keep the token ids stable across runs, since a different tokenizer changes what they mean. Source: Li and Liang, "Prefix-Tuning" (ACL 2021); PEFT 0.21 `cpt` tuner.

#### deft

Decompose a weight update into a frozen projection and a trainable complement: the weights are projected out of a low-rank subspace, and small matrices learn what that subspace would have contributed. ATELIER passes `Rank r` as the projection rank and the shared target modules. The construction can preserve more of the base model's behaviour than an unconstrained additive update. Verify that the resulting adapter can be saved and loaded by the same PEFT version before relying on it for deployment. Source: PEFT 0.21 `deft` tuner configuration.

#### delora

Constrain the adapter's update norm by normalizing the low-rank product against a learned boundary, so the magnitude of the change stays bounded during training. ATELIER passes `Rank r`, dropout and the target modules to PEFT's DeLoRA tuner. The bound can prevent early logit spikes on small datasets, at the cost of an extra scalar to tune. Compare with LoRA at the same rank before assuming a quality gain. Source: PEFT 0.21 `delora` tuner configuration.

#### fourierft

Train low-rank updates whose basis functions are fixed Fourier frequencies rather than learned matrices: only spectral coefficients are trainable. ATELIER sets the coefficient count from `Frequencies`, clamped to a divisor-safe size derived from the hidden width. Frequency bases are cheap to store and can capture periodic structure, but may underfit tasks needing arbitrary directions. Sweep the frequency count on a small validation set before raising it. Source: PEFT 0.21 `fourierft` tuner configuration.

#### frod

Use a fixed random-orientation decomposition for the adapter update, training only the small coefficients on top of it. Random bases remove the cost of learning directions and keep trainable state compact. ATELIER passes `Rank r`, dropout and the target modules to PEFT's FRoD tuner. Because the bases are random, seed and rank matter more than with LoRA; repeat short runs with different seeds before trusting a single result. Source: PEFT 0.21 `frod` tuner configuration; FRoD (AAAI 2026).

#### glora

Apply one multiplier update and one additive update to every chosen weight, each of which may be parameterized as a vector, a scalar or a low-rank matrix. This lets a small parameter budget touch both the scale and the offset of a projection. ATELIER passes `Rank r` where the constructor uses low-rank factors and initializes the adapter as a no-op where the tuner supports it. More parameterizations mean more hyperparameters; start with the default split. Source: PEFT 0.21 `glora` tuner configuration.

#### gralora

Split the low-rank factors into several smaller blocks so the same parameter count buys more expressivity through a block-diagonal structure. ATELIER passes `Rank r` and `Alpha α`, scaling by `α / (r + hybrid_r)` when a hybrid vanilla-LoRA branch is present. The block count must divide the rank, so adjust rank and block count together. Compare against LoRA at equal trainable parameters. Source: PEFT 0.21 `gralora` tuner configuration.

#### hira

Combine a low-rank branch with a Hadamard product against the frozen weight, giving a high-rank effective update from a small low-rank factorization. ATELIER passes `Rank r`, dropout and the target modules; its default initialization leaves the adapter a no-op before training. Because the update is elementwise-gated by the base weights, its effect depends on the checkpoint's weight distribution. Check the first-step loss to confirm the adapter is active. Source: PEFT 0.21 `hira` tuner configuration.

#### hra

Parameterize the update with Householder reflections, which are norm-preserving orthogonal transformations composed into a low-rank change. ATELIER forwards the shared rank, alpha and dropout to PEFT's HRA tuner. Orthogonal structure can avoid the magnitude drift of unconstrained factors, but adds construction work per step. Measure step time before choosing it over LoRA at the same budget. Source: PEFT 0.21 `hra` tuner configuration.

#### lily

Share the down-projection across several adjacent layers while keeping per-layer up-projections, trading rank for parameter savings. PEFT's documentation recommends a rank two to four times a usual LoRA rank when using that sharing pattern. ATELIER passes `Rank r`, alpha and dropout; the sharing itself is internal to the tuner. Inspect the trainable-parameter count: a large rank with broad sharing can still be cheaper than a small per-layer LoRA. Source: PEFT 0.21 `lily` tuner configuration.

#### ln_tuning

Train scale and bias parameters inside layer normalization modules while every matrix stays frozen. ATELIER discovers normalization module names from the model's own weight headers when available, falling back to common Qwen-style names. It is the cheapest choice here and only shifts activation statistics, so it cannot learn new directions; use it for very small calibration-style adjustments. Source: QA LST and PEFT 0.21 `ln_tuning` tuner.

#### loha

LoHa replaces the rank-$r$ product with the Hadamard product of two low-rank factors, so its effective rank is roughly $r^2$ at a comparable parameter cost. ATELIER passes `Rank r` and `Alpha α`, with alpha scaled by the rank in the tuner's own convention. The richer update is useful when LoRA at the same parameter count underfits, but it is slower and less portable. Check that the deployment loader understands LoHa weights. Source: Fedorov et al., "LoHa" (CVPRW 2023); PEFT 0.21 tuner documentation.

#### lokr

LoKr uses a Kronecker product of two small factors for each update, sharing structure across the input and output dimensions of a weight matrix. ATELIER passes `Rank r` and `Alpha α` to PEFT's LoKr tuner. Kronecker factorization is compact and can be faster than dense low-rank products at large widths, but is restricted to the subspace spanned by its factors. Compare validation loss and step time against LoHa and LoRA. Source: Fedorov et al., "LoKr" (CVPRW 2023); PEFT 0.21 tuner documentation.

#### miss

MiSS constrains the low-rank factors with a structured mask derived from the weight matrix's dimensions, reducing storage while keeping a full-rank pattern of updates. ATELIER rounds the requested rank to the largest divisor of the hidden width and passes it to the tuner. Divisor rounding means the effective rank may differ from the dial; read the run's logged configuration before comparing experiments. Source: PEFT 0.21 `miss` tuner configuration.

#### multitask_prompt_tuning

Learn separate soft prompts for several tasks in one run, with a low-rank decomposition shared across them. ATELIER supplies `Virtual tokens` for the prompt length, `Rank r` for the shared rank, and a task count from the spec's `num_tasks`. Use it when one adapter must serve distinct prompt families; a single-task run is simpler and usually better for one objective. Source: Wang et al., "Multitask Prompt Tuning" (ICLR 2023); PEFT 0.21 tuner.

#### oft

Orthogonal fine-tuning rotates feature spaces with block-orthogonal matrices instead of adding a low-rank delta. ATELIER clamps `Block size` to a divisor of the hidden width and feeds it as `oft_block_size`, with `Dropout` applied as module dropout. Smaller blocks are cheaper but constrain the rotation; larger blocks approach a full orthogonal matrix. Compare the change in feature norms as well as validation loss. Source: Qiu et al., "OFT" (ICLR 2023); PEFT 0.21 tuner.

#### osf

Preserve the top singular directions of a frozen weight as a high subspace and train a complementary low-rank correction. ATELIER passes the shared rank as `effective_rank` and the chosen target modules to PEFT's OSF tuner. Keeping the high subspace fixed protects the model's strongest directions while adapting the rest. Check how the tuner reports parameter count before comparing with LoRA. Source: PEFT 0.21 `osf` tuner configuration.

#### p_tuning

Train a small LSTM-style prompt encoder that produces continuous prefix tokens from learned embeddings. ATELIER supplies `Virtual tokens` for the prefix length and leaves the base model frozen. The encoder adds parameters and sequential work, but can be more expressive than a plain learned prefix on short prompts. Use it when prompt tuning's fixed learned tokens are too restrictive. Source: Liu et al., "P-Tuning v2" (ACL 2022); PEFT 0.21 tuner.

#### peanut

PEANuT inserts small adapter branches between the input and output projections of chosen layers and scales their contribution by a learned scalar. ATELIER passes `Rank r`, alpha and dropout where the tuner accepts them. The extra hidden layers add nonlinearity that a plain low-rank product cannot express, with a modest parameter cost. Start with the default hidden-layer count and vary rank before changing depth. Source: PEFT 0.21 `peanut` tuner configuration.

#### poly

Train a shared pool of skill adapters and a router that selects a small subset per task or input. ATELIER supplies `Rank r` and `Alpha α`; the tuner's own `n_tasks`, `n_skills` and `n_splits` settings decide how many skills exist. It is designed for multitask runs where tasks benefit from both shared and specialized updates. For a single task, a single LoRA is easier to reason about. Source: PEFT 0.21 `poly` tuner configuration.

#### prefix_tuning

Prepend learned continuous vectors to the keys and values of every chosen attention layer while the base weights stay frozen. ATELIER passes `Virtual tokens` for the prefix length and uses the model's tokenizer only for the prompt itself. Attention sees the prefix on every token, so it can influence generation more than an input-only soft prompt. Keep the prefix short on small models to avoid consuming context. Source: Li and Liang, "Prefix-Tuning" (ACL 2021); PEFT 0.21 tuner.

#### prompt_tuning

Learn a short continuous prefix at the input only, with no change to attention keys and values inside the blocks. ATELIER forwards `Virtual tokens` to PEFT's prompt tuner. It is the smallest trainable state in this list and loads quickly, but it has limited influence on deep behavior. Increase the prefix length gradually and check time to first token, since every generated token attends to it. Source: Lester et al., "The Power of Scale for Parameter-Efficient Prompt Tuning" (EMNLP 2021).

#### psoft

Insert an orthogonal rotation between two fixed low-rank subspaces and train that rotation rather than the factors themselves. ATELIER passes `Rank r` and `Alpha α` to PEFT's PSOFT tuner. The fixed subspaces keep parameter count low while the rotation changes how they combine. Initialization of the subspaces matters; keep the tuner's default until you have a baseline. Source: PEFT 0.21 `psoft` tuner configuration.

#### pvera

A prompt-aware variant of VeRA that shares random projections across layers and trains only small scaling vectors, with a prompt-conditioned component. ATELIER uses larger rank values than LoRA, as the PEFT documentation recommends for shared-project methods. Trainable state stays very small, but the random basis and seed matter. Confirm the saved adapter includes everything needed to reconstruct the shared projections. Source: PEFT 0.21 `pvera` tuner configuration.

#### randlora

Freeze a shared random low-rank basis and train only per-layer scaling coefficients on top of it. ATELIER passes `Rank r`, alpha and dropout; PEFT's own scaling convention is typically much larger than the rank. Because the basis is random, results vary with the seed and the chosen sparsity flags. Run a short baseline before trusting one configuration. Source: PEFT 0.21 `randlora` tuner configuration.

#### road

Rotate the decomposition basis across layers so each layer's adapter sees a differently oriented update while sharing the underlying parameters. ATELIER rounds `Block size` to a valid divisor and passes it as the tuner's group size. The rotation spreads capacity across depth, which can help when early and late layers need different directions. Inspect the actual group size in the run log before comparing ranks. Source: PEFT 0.21 `road` tuner configuration.

#### shadow

Place a small trainable parallel network beside frozen decoder blocks and inject a scaled correction into the block input. ATELIER passes `Rank r` and dropout to PEFT's ShadowPEFT tuner and leaves the wrapping to the tuner. Because it operates on whole blocks rather than single projections, it changes computation differently from LoRA. Check the injected strength and step time on a tiny run first. Source: PEFT 0.21 `shadow` tuner configuration.

#### shira

Sparse high-rank adaptation updates a small number of weight entries directly, with the trainable count matched to a rank-$r$ LoRA budget but no low-rank constraint. ATELIER passes `Rank r`, dropout and the target modules. The sparse support can target precise weights, but the saved delta is structured differently from portable LoRA factors. Verify that your inference path accepts the saved format. Source: PEFT 0.21 `shira` tuner configuration.

#### supertuning

Freeze the base weight and train only a sparse support of scalar entries, optionally adding low-rank factors for a hybrid variant. ATELIER passes `Rank r` when the hybrid mode is selected and forwards `Alpha α` and dropout where the tuner uses them. The sparse form is very compact and was reported to work at small parameter budgets, but different support-selection rules give different results. Keep the default scoring until you have a baseline. Source: PEFT 0.21 `supertuning` tuner configuration.

#### tinylora

SVD-decompose a frozen weight and train a tiny vector in the projected subspace, keeping U and V fixed. ATELIER passes `Rank r`, dropout and the target modules; the reference recommends a very small SVD rank. The trainable count can be a few dozen parameters, so it is useful for probing rather than large behavior changes. Do not expect LoRA-level capacity from it. Source: PEFT 0.21 `tinylora` tuner configuration; "Learning to Reason in 13 Parameters" (2026).

#### trainable_tokens

Mark selected embedding rows as trainable while all other weights stay frozen. ATELIER discovers embedding modules from the weight headers and defaults the trainable indices to the first four positions. It changes what specific token ids mean to the model and is best for adding a small number of new control tokens, not for general adaptation. Choose indices that match tokens actually present in your data. Source: PEFT 0.21 `trainable_tokens` tuner configuration.

#### unilora

Fold several low-rank variants into one unified update so one adapter can express multiple adaptation modes. ATELIER forwards the shared rank, alpha and dropout and applies it to linear layers except the output head when `all-linear` is selected. The unified construction is compact but less widely deployed than LoRA. Test a save-and-reload round trip before using it outside this app. Source: PEFT 0.21 `unilora` tuner configuration.

#### vera

Freeze a pair of random projection matrices shared across layers and train only tiny per-layer scaling vectors. ATELIER passes `Rank r` and dropout; PEFT recommends larger rank values here because the random projections carry no trainable parameters. The saved adapter is very small and quick to load. Its quality depends on the random seed, so compare a few short runs. Source: PEFT 0.21 `vera` tuner configuration.

#### vblora

Draw a small vector from a learned bank per layer and use it to scale a fixed low-rank update. ATELIER sets the vector length from a divisor of the hidden width and the number of vectors from the rank, then passes dropout. The shared bank keeps parameters low while allowing per-layer variation. Top-k selection in the tuner affects the saved size; inspect it before exporting. Source: PEFT 0.21 `vblora` tuner configuration.

#### waveft

Like FourierFT but uses a wavelet basis for the fixed spectral functions, training only coefficients. ATELIER sets the coefficient count from `Frequencies`, clamped to a size derived from the hidden width. Wavelets localize in both scale and position, which can suit signals that change over a sequence. Sweep the coefficient count on a validation set; more coefficients increase work without guaranteeing a better fit. Source: PEFT 0.21 `waveft` tuner configuration.

#### xlora

Stack several LoRA adapters and learn a router that mixes them per token, so the run can learn which specialist to use where. ATELIER supplies the hidden size and the adapter dictionary from the spec; other adapters must be named there. The router adds parameters and inference cost but can outperform one adapter on mixed-domain data. Start with two small adapters before growing the stack. Source: PEFT 0.21 `xlora` tuner configuration.

### atelier.lora_r
LoRA rank $r$ sets the bottleneck dimension of the trainable low-rank update matrices $A \in \mathbb{R}^{r \times n}$ and $B \in \mathbb{R}^{m \times r}$ attached to each target layer.

Instead of updating a dense weight matrix $W_0 \in \mathbb{R}^{m \times n}$ with $m n$ parameters, Low-Rank Adaptation (`Hu et al., 2021`) constrains the learned change to a rank-$r$ product scaled by $\alpha / r$:

$$\Delta W = \frac{\alpha}{r} B A$$

Here $\Delta W \in \mathbb{R}^{m \times n}$ is the weight update, $r$ is this rank control, $\alpha$ is `lora_alpha`, $A \in \mathbb{R}^{r \times n}$ is initialized with Kaiming/Gaussian noise, and $B \in \mathbb{R}^{m \times r}$ is initialized to zero so $\Delta W = 0$ at step $0$. A single projection with $m = 3072$ and $n = 1024$ holds $3{,}145{,}728$ dense weights, whereas rank $r = 16$ trains only $r(m + n) = 65{,}536$ adapter parameters ($2.1\%$ of dense); doubling $r$ from $16$ to $32$ doubles trainable parameters and optimizer state memory, but on datasets under 5,000 rows a higher rank often memorizes surface phrasing rather than improving held-out validation loss. Rank sets subspace width. For formatting, style, or tool-calling SFT, $r \in \{8, 16\}$ captures the full update subspace; raise to $r \in \{32, 64\}$ (paired with `rslora`) only for continued pretraining or dense factual injection.

Typical: `16` (paired with `lora_alpha = 32`) for SFT and preference tuning; `32`–`64` for continued pretraining.
Source: Hu et al., *LoRA: Low-Rank Adaptation of Large Language Models* (2021), [arXiv:2106.09685](https://arxiv.org/abs/2106.09685).

### atelier.lora_alpha
LoRA alpha ($\alpha$) scales the magnitude of the learned adapter output before it is added back into the frozen base layer's residual stream.

During the forward pass of an adapted linear layer, the low-rank branch multiplies the input $x$ by $B A$ and scales the result by the ratio of $\alpha$ to rank $r$ (or $\sqrt{r}$ when `rslora` is enabled):

$$h = W_0 x + \frac{\alpha}{r} B A x$$

Here $W_0 x$ is the frozen base output, $\alpha$ is this scaling constant, $r$ is `lora_r`, and $B A x$ is the adapter contribution. Changing $\alpha$ does not add a single trainable parameter or byte of memory; it is a gain knob on the adapter relative to the pretrained trunk. At the first few steps after $B$ moves away from zero, doubling $\alpha$ has a similar effect to doubling the adapter's effective learning rate. Consequently, if you keep $\alpha = 2r$ (for example, $r = 16, \alpha = 32$, giving multiplier $\alpha / r = 2.0$), your tuned learning rate $\eta$ transfers cleanly when you sweep $r$ from $8$ to $32$. Scale couples with learning rate. Setting $\alpha$ too high ($\alpha > 4r$) without lowering `learning_rate` causes early logit spikes and degrades pretrained capabilities.

Typical: Set `lora_alpha` to $2 \times r$ (`32` when `lora_r = 16`) or $1 \times r$ (`16` when `lora_r = 16`).
Source: Hu et al., *LoRA: Low-Rank Adaptation of Large Language Models* (2021), [arXiv:2106.09685](https://arxiv.org/abs/2106.09685).

### atelier.lora_dropout
LoRA dropout randomly zeros this fraction $p \in [0, 1)$ of the adapter branch's input activations on each training step to regularize against small-dataset overfitting.

Before the low-rank down-projection $A$ multiplies the input vector $x$ during training, a Bernoulli mask $m \sim \text{Bernoulli}(1 - p)$ zeros out a fraction $p$ of coordinates and rescales survivors by $\frac{1}{1 - p}$:

$$\tilde{x} = \frac{m \odot x}{1 - p}, \qquad h = W_0 x + \frac{\alpha}{r} B A \tilde{x}$$

Here $p$ is `lora_dropout`, $W_0 x$ is the unperturbed frozen trunk path, and $\tilde{x}$ is the dropped-out input fed only into the adapter $B A$. During evaluation and inference, dropout is disabled ($\tilde{x} = x$) so predictions are deterministic. When you fine-tune on a small dataset (100–1,000 examples) for multiple epochs, an unregularized rank-16 adapter can drive training loss toward zero while validation loss climbs as specific co-adapted rank directions memorize individual prompt-response pairs. Setting $p = 0.05$ breaks that co-adaptation at almost zero compute cost. Short single-epoch runs over large corpora rarely overfit the adapter bottleneck and can set $p = 0.0$. Small corpora benefit most.

Typical: `0.05` for multi-epoch fine-tuning on small datasets; `0.0` for single-epoch runs or short RL/DPO sweeps.
Source: Mangrulkar et al., *PEFT LoRA Conceptual Guide* (2023), [PEFT adapter documentation](https://huggingface.co/docs/peft/main/en/conceptual_guides/lora).

### atelier.target_modules
This selector chooses which linear projection matrices inside each transformer block (`all-linear`, attention-only, or `q_proj, v_proj`) receive trainable adapter branches.

Each transformer block in a modern small language model (`Qwen3`, `Llama-3.2`, `SmolLM2`, `Gemma-3`) contains four attention projections (`q_proj`, `k_proj`, `v_proj`, `o_proj`) and three SwiGLU feed-forward projections (`gate_proj`, `up_proj`, `down_proj`). The original LoRA paper adapted only `q_proj` and `v_proj` to save memory, but Dettmers et al. (`QLoRA, 2023`) demonstrated that adapting `all-linear` layers (both attention and MLP projections) matches full fine-tuning quality far more closely than raising rank $r$ on attention alone. Much of a transformer's factual and lexical routing lives inside the MLP `gate_proj`, `up_proj`, and `down_proj` matrices. On `Qwen3-0.6B` ($r = 16$), switching from `q_proj, v_proj` to `all-linear` increases trainable parameters from ~2.3M to ~10.1M (only ~40 MB of extra adapter + AdamW state) while noticeably improving instruction following and code formatting. Pick `all-linear` on Apple Silicon (`MLX` or `MPS`); drop back to `q_proj, v_proj (Fast CPU)` only when running on a 2-core CPU where backward GEMMs through wide MLP layers dominate step time. MLP layers carry real capacity.

Typical: `all-linear` for best adaptation quality on MLX and MPS; `q_proj, v_proj (Fast CPU)` for rapid CPU smoke tests.
Source: Dettmers et al., *QLoRA: Efficient Finetuning of Quantized LLMs* (2023), [arXiv:2305.14314](https://arxiv.org/abs/2305.14314).

#### all-linear

Attach to supported linear transformations throughout the model. This usually includes attention and feed-forward projections and therefore trains more adapter parameters than an attention-only selection. PEFT handles exclusions such as the output head according to model type. Inspect the resulting trainable-module list; the phrase does not promise adapters on embeddings, convolutions or every custom matrix.

#### q_proj, k_proj, v_proj, o_proj (Attention)

Adapt the query, key, value and output projections in architectures that use these names. This changes how attention reads and combines tokens while leaving feed-forward projections frozen. It uses fewer adapter parameters than all-linear. It is a naming preset, so a different architecture may require different module names.

#### q_proj, v_proj (Fast CPU)

Restrict adapters to the query and value projections where those names exist. This reduces trainable parameters and adapter work relative to all attention projections. The label is historical: it is not a measured speed guarantee for the current device or model. Compare quality, peak memory and time with a broader target set.

### atelier.layers
This control restricts which transformer block indices receive adapters (`all`, `top-half`, `top-quarter`, or a custom slice such as `12-23`), freezing earlier layers completely.

In a transformer with $L$ stacked blocks ($L = 28$ on `Qwen3-0.6B` and `Qwen3-1.7B`), gradient backpropagation must walk backward from block $L-1$ down to the lowest block that contains a trainable parameter; if you attach adapters to `all` blocks, the backward pass computes activation gradients through all $L$ blocks. If you restrict adapters to `top-half` (blocks $L/2 \dots L-1$) or `top-quarter` (blocks $3L/4 \dots L-1$), PyTorch and MLX stop backpropagating once they pass the lowest adapted block! Early blocks stay completely out of the backward graph. Because lower transformer blocks mainly extract token syntax and local n-gram features while upper blocks shape task semantics and output formatting, adapting `top-half` cuts activation memory and backward compute by ~40–50% while retaining most of the gains on style or formatting tasks. Use `all` when teaching multi-step reasoning, tool schemas, or new domain knowledge; use `top-half` or `top-quarter` when memory is tight or when you want surgical upper-layer behavioral edits.

Typical: `all` for full task adaptation; `top-half` when cutting activation memory and step time on long contexts.
Source: Apple MLX Contributors, *mlx-lm LoRA Layer Tuner* (2024), [mlx-lm tuner utilities](https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/tuner/utils.py).

#### all

Place the selected adaptation in every eligible block. This gives it access to early and late processing and costs the most adapter state among these choices. It does not imply full fine-tuning: the adapter type still controls which parameters change.

#### top-half

Adapt the last half of the blocks. This narrows both update capacity and training work. It is useful for a controlled resource comparison; inspect the actual layer indices because odd-depth models require rounding.

#### top-quarter

Adapt the last quarter of the blocks. This is the narrowest listed region and may miss changes that need earlier processing. Compare against all blocks at the same rank before concluding that rank alone explains a quality difference.

### atelier.module_mask
The module cell matrix lets you toggle individual `(layer, projection)` cells on or off, overriding the global `Target modules` and `Layers` rules with surgical per-block exceptions.

While `target_modules` and `layers` define a rectangular grid of adapted matrices across the network, interpretability findings (`SAE`, `MANIFOLDS`, `NLA`) often point to specific layers and sub-modules; for instance, adapting `down_proj` only in middle layers $10\dots 18$ while keeping `q_proj` and `v_proj` active across all layers; each entry in `module_mask` records a per-cell override in the visual `Layer × Module` grid (`q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj` across blocks $0 \dots L-1$). Clicking a cell toggles its state relative to the base selection, and clicking it a second time (or resetting exceptions) restores the default grid rule. Use this matrix when testing mechanistic hypotheses; such as restricting an adapter to the exact layer interval where an activation oracle or concept manifold localized a behavior; without writing custom PEFT regexes.

Typical: Leave empty (`[]`) for uniform adapter placement, or toggle specific layer/projection cells for targeted surgical runs.
Source: Mangrulkar et al., *PEFT Target Modules & Layer Targeting* (2023), [PEFT adapter documentation](https://huggingface.co/docs/peft/main/en/conceptual_guides/lora).

### atelier.rslora
Rank-Stabilized LoRA (`rsLoRA`) replaces the standard $\alpha / r$ adapter scaling factor with $\alpha / \sqrt{r}$ so gradient norms stay stable when you increase rank $r$.

In standard LoRA (`Hu et al., 2021`), scaling the low-rank product $B A$ by $\frac{\alpha}{r}$ causes the variance of the adapter output and its backpropagated gradients to shrink as $1 / r$ when $r$ grows large ($r \ge 32$). Kalajdzievski (`2023`) proved that dividing by $\sqrt{r}$ instead preserves the expected forward activation norm and gradient magnitude across every rank:

$$\Delta W = \frac{\alpha}{\sqrt{r}} B A$$

Here $\Delta W$ is the effective weight update, $\alpha$ is `lora_alpha`, $r$ is `lora_r`, and $B, A$ are the low-rank adapter factors. Without `rslora`, raising $r$ from $8$ to $64$ at fixed $\alpha = 16$ shrinks the multiplier from $2.0$ to $0.25$, slowing early learning so severely that $r = 64$ can underperform $r = 8$ unless you retune the learning rate from scratch. With `rslora` enabled, the $\frac{1}{\sqrt{r}}$ normalization matches the central-limit scaling of summing $r$ independent rank-1 outer products. High ranks stay well-conditioned. Enable `rslora` whenever you compare multiple ranks ($r \in \{8, 16, 32, 64\}$) or train with $r \ge 32$.

Typical: Off for standard $r \le 16$ recipes; turn on (`True`) whenever $r \ge 32$ or when sweeping across ranks.
Source: Kalajdzievski, *A Rank Stabilization Scaling Factor for Fine-Tuning with LoRA* (2023), [arXiv:2312.03732](https://arxiv.org/abs/2312.03732).

### atelier.lora_bias
This setting controls whether existing additive bias vectors $b \in \mathbb{R}^{m}$ in the checkpoint are kept frozen (`none`), trained alongside LoRA layers (`lora_only`), or trained everywhere (`all`).

Most modern transformer families (`Qwen3`, `Llama-3.2`, `SmolLM2`, `Gemma-3`) omit additive biases on MLP projections (`bias=False`) and include biases at most on attention query/key/value projections (`qkv_bias=True` in Qwen architectures). Training biases (`lora_only` or `all`) adds only $O(d)$ parameters per layer, which is tiny in byte terms, but mutating base bias vectors means the checkpoint's behavior is no longer isolated inside the $B A$ low-rank matrices alone. If a downstream deployment engine (`mlx-lm` or `llama.cpp`) loads only `lora_A` and `lora_B` tensors from `adapters.safetensors` without applying bias deltas, any behavior learned inside bias vectors will be silently dropped at inference time. Portable adapters keep `none`. Leave `lora_bias` on `none` so 100% of the learned adaptation resides inside the portable low-rank matrices, and switch to `lora_only` only when staying strictly inside PyTorch PEFT workflows. In addition, keeping `lora_bias = none` guarantees that you can hot-swap multiple LoRA adapters on top of the exact same in-RAM base model in BISTRO (`quant_peft.py`) or blend them via `linear`, `ties`, and `dare_ties` without bias vector collisions.

Typical: `none` for maximum adapter portability across MLX, PEFT, and merged exports.
Source: Mangrulkar et al., *PEFT LoRA Bias Configuration* (2023), [PEFT adapter documentation](https://huggingface.co/docs/peft/main/en/conceptual_guides/lora).

#### none

Keep bias vectors frozen. The learned change stays in the adapter parameters, making adapter removal a cleaner comparison with the base checkpoint. This is the simplest starting point for preference training with a reference.

#### lora_only

Train biases belonging to layers that receive LoRA. This adds expressive freedom without training every bias. PEFT constrains multiple adapters with bias; the preference runner must provide a compatible reference strategy. Do not treat this as identical to a fully frozen base.

#### all

Train all bias vectors that the PEFT configuration includes. The learned result then depends on base bias changes as well as adapter matrices. Use this only when that extra change is intentional and saved with the result; compare against frozen bias on held-out data.

### atelier.train_embeddings
When enabled, ATELIER unfreezes the token embedding table (`embed_tokens`) and output projection (`lm_head`) alongside your adapter so token vectors can shift during training.

In parameter-efficient fine-tuning (`LoRA`, `DoRA`), the input lookup table $E \in \mathbb{R}^{V \times d}$ and output projection $W_{\text{head}} \in \mathbb{R}^{V \times d}$ are normally frozen so the vocabulary geometry stays anchored to pretraining. Unfreezing them makes all $V \times d$ embedding coordinates trainable (or $2 V d$ when untied). On `Qwen3-0.6B` ($V = 151{,}936, d = 1024$), `embed_tokens` holds $155.6\text{M}$ parameters; more than $15\times$ the size of an `all-linear` rank-16 LoRA adapter! Consequently, enabling `train_embeddings` adds ~1.2 GB of AdamW state buffers and can cause rare vocabulary tokens to drift if trained with a high adapter learning rate. Unfreeze embeddings only when doing Continued Pretraining (`CPT`) on a new language or domain script, or when training a model to emit newly added special or tool-call tokens (`<tool_call>`, `<think>`). Always pair `train_embeddings = True` with a dedicated, much smaller `embedding_lr` ($10^{-5}$ to $5 \times 10^{-5}$). Vocabulary tables need gentle steps.

Typical: Off (`False`) for standard SFT, DPO, and GRPO; turn on only for CPT or new special tokens with a conservative `embedding_lr`.
Source: Gururangan et al., *Don't Stop Pretraining: Adapt Language Models to Domains and Tasks* (2020), [arXiv:2004.10964](https://arxiv.org/abs/2004.10964).

### atelier.embedding_lr
This field sets a separate, smaller learning rate $\eta_{\text{emb}}$ for `embed_tokens` and `lm_head` parameter groups when `train_embeddings` is enabled ($0$ reuses the main learning rate).

Low-rank adapter factors ($B A$) tolerate relatively large learning rates ($10^{-4}$ to $5 \times 10^{-4}$) because their rank bottleneck constrains the update subspace and $B$ starts at zero. Dense token embeddings $E \in \mathbb{R}^{V \times d}$ and `lm_head` rows, by contrast, feed directly into the first residual layer and final softmax logits without a low-rank bottleneck:

$$\eta_{\text{emb}} \approx 0.1 \times \eta_{\text{adapter}}$$

Here $\eta_{\text{emb}}$ is this embedding learning rate and $\eta_{\text{adapter}}$ is the main `learning_rate`. Applying a full LoRA learning rate ($2 \times 10^{-4}$) directly to `embed_tokens` or `lm_head` causes large one-step logit shifts on frequent tokens that destabilize cross-entropy and KL objectives in the first 20 steps. Setting `embedding_lr` to $10^{-5}$–$3 \times 10^{-5}$ lets new special tokens or domain vocabulary adapt smoothly while the LoRA trunk learns at $2 \times 10^{-4}$. Never leave this at $0$ when `train_embeddings` is on with a high LoRA learning rate. Dense tables require dense-scale step sizes.

Typical: `1e-5` to `3e-5` (roughly $5\times$–$10\times$ lower than `learning_rate`) whenever `train_embeddings` is enabled.
Source: Hu et al., *LoRA: Low-Rank Adaptation of Large Language Models* (2021), [arXiv:2106.09685](https://arxiv.org/abs/2106.09685).

### atelier.struct_d
This parameter sets the number of trainable scalar groups $d$ in a `GPart` structured adapter (`Mandica et al., 2026`), controlling the total trainable parameter budget across the model.

Unlike LoRA, which attaches two low-rank matrices $B A$ to every adapted layer, Group Partitioning (`GPart`) partitions all target weight coordinates across the network into $d$ disjoint groups and learns a single shared scalar delta $v_g$ per group (`bistro/structured_adapters.py`):

$$\Delta W_{ij} = s_{ij} \cdot v_{\pi(i,j)}, \qquad v \in \mathbb{R}^{d}$$

Here $d$ is `struct_d`, $\pi(i,j) \in \{0, \dots, d-1\}$ is the fixed group assignment (`random` or `signed_magnitude`), $s_{ij}$ is the optional isometric scale, and $v \in \mathbb{R}^{d}$ is the entire trainable parameter vector. Because the trainable state is literally one vector of length $d$, setting `struct_d = 4096` or `16384` trains only $4{,}096$ to $16{,}384$ scalars total ($16$–$64\text{ KB}$ of weights and optimizer state!), orders of magnitude smaller than even a rank-1 LoRA adapter. Raising $d$ gives the partition finer granularity to separate weight updates; lowering $d$ enforces extreme parameter sharing for ultra-low-memory task adaptation on CPU or MPS. Tiny budgets resist overfitting.

Typical: `4096` to `32768` depending on how tightly you want to cap total trainable scalars.
Source: Mandica et al., *GPart: Group Partitioning for Ultra-Compact Parameter-Efficient Fine-Tuning* (2026), [arXiv:2605.14841](https://arxiv.org/abs/2605.14841).

### atelier.struct_grouping
This selector chooses how `GPart` assigns base weight coordinates $(i, j)$ into the $d$ shared update groups: uniformly at `random` or bucketed by pretrained `signed_magnitude`.

In `GPart`, the partition map $\pi(i, j) \in \{0, \dots, d-1\}$ is frozen before step $1$ and determines which coordinates move together when group scalar $v_g$ updates; choosing `random` hashes coordinates pseudorandomly using `struct_seed` so each group contains a uniform mix of weight positions. Choosing `signed_magnitude` sorts base weights $W_{0, ij}$ by sign and magnitude quantiles so weights of similar pretrained value share the same learned scalar delta $v_g$. Magnitude bucketing groups functionally similar weights together. Compare both on a 50-step validation slice when testing ultra-low-parameter `gpart` runs.

Typical: `signed_magnitude` when preserving weight-scale structure; `random` for an unbiased baseline partition.
Source: Mandica et al., *GPart: Group Partitioning for Ultra-Compact Fine-Tuning* (2026), [arXiv:2605.14841](https://arxiv.org/abs/2605.14841).

#### random

Assign weight entries using the seeded random partition. The sharing pattern does not depend on the training examples, and it stays fixed during optimization. Keep the seed with the artifact.

#### signed_magnitude

Use the kit's weight-aware grouping rule, which incorporates sign and magnitude of the starting weights. This changes which entries share an update; it does not mean that group membership is learned during training.

### atelier.struct_isometric
When enabled on `GPart` or `GAWS`, isometric scaling normalizes each group or Kronecker block update by its membership size so every trainable parameter has uniform gradient scale.

When $N_g$ weight entries share a single trainable scalar $v_g$, the backpropagated gradient $\frac{\partial \mathcal{L}}{\partial v_g}$ sums $N_g$ partial derivatives, scaling its variance by $N_g$. Enabling `struct_isometric` multiplies the forward contribution by $1 / \sqrt{N_g}$ so the Frobenius norm of the induced weight change $\|\Delta W\|_F$ equals $\|v\|_2$ regardless of layer width or group size. Normalization stabilizes step size. Keep enabled so one learning rate works cleanly across layers of different dimensions.

Typical: Enabled (`True`) so gradient norms remain invariant to layer width and group count.
Source: Mandica et al., *GPart: Group Partitioning for Ultra-Compact Fine-Tuning* (2026), [arXiv:2605.14841](https://arxiv.org/abs/2605.14841).

### atelier.struct_splits
This integer $s$ sets how many equal block partitions (`splits`) each adapted matrix dimension is divided into for Kronecker-structured `GAWS` and `GAWS-D` adapters.

Group-Affine Weight Sharing (`GAWS` and `GAWS-D` in `bistro/structured_adapters.py`) replaces LoRA's low-rank sum $B A$ with a full-rank Kronecker product that tiles a smaller learned matrix across $s$ equal splits of a $m \times n$ weight matrix:

$$\Delta W_{\text{GAWS}} = I_s \otimes G, \qquad \Delta W_{\text{GAWS-D}} = D \otimes I_m$$

Here $s$ is `struct_splits`, $\otimes$ is the Kronecker product, $G \in \mathbb{R}^{(m/s) \times (n/s)}$ is the shared sub-block learned in `gaws` (reducing parameters by $1 / s^2$), and $D \in \mathbb{R}^{s \times s}$ is the inter-group mixing matrix learned in `gaws_d` ($s^2$ parameters per layer). Unlike rank-$r$ LoRA, which has rank at most $r$, $I_s \otimes G$ can have full rank $\min(m, n)$ while using only $\frac{m n}{s^2}$ parameters! Because $s$ must divide the layer's output and input dimensions ($m, n$ are typically multiples of $64$ or $128$), pick $s$ as a power of two ($4, 8, 16, 32$). Larger $s$ shrinks `gaws` block $G$ and grows `gaws_d` mixer $D$. Powers of two divide clean transformer widths.

Typical: `8` or `16` (choose a power of two that divides the model's hidden and intermediate dimensions).
Source: Mandica et al., *Structured & Group-Shared Adapters* (2026), [arXiv:2605.14841](https://arxiv.org/abs/2605.14841).

### atelier.struct_init
This selector sets the initial parameter distribution (`zero`, `kaiming`, or `none`) for structured adapter weights (`gpart`, `gaws`, `gaws_d`) at step 0.

Initializing the structured delta parameters to `zero` guarantees that $\Delta W = 0$ at step $0$, so the adapted model starts with the exact logits and loss of the unmodified base checkpoint. Choosing `kaiming` draws small scaled random values when a multiplicative gate requires non-zero symmetry breaking; `none` keeps the module's default constructor state. Zero init protects step 0. Keep `zero` for additive structured adapters so the first gradient step begins on the true base distribution.

Typical: `zero` so the adapted checkpoint starts identical to the frozen base model at step 0.
Source: Mandica et al., *GPart: Group Partitioning for Ultra-Compact Fine-Tuning* (2026), [arXiv:2605.14841](https://arxiv.org/abs/2605.14841).

#### zero

Initialize the learned block matrix to zero, so the additive branch initially contributes no change. This gives a clear initial comparison with the base checkpoint.

#### kaiming

Use Kaiming uniform initialization on the learned block matrix with the constructor's configured gain. This is a nonzero initial perturbation, so check the initial loss before training.

#### none

Despite its name, this option fills the learned block matrix from a normal distribution with standard deviation 0.02. It does not leave the adapter absent or uninitialized. The registry label needs correction.

### atelier.data
This field specifies the training dataset source: a Hugging Face Hub dataset ID (`owner/repo`), a bookmarked library dataset, or a local `.jsonl`, `.json`, `.parquet`, or `.csv` path.

Before training starts, ATELIER's universal data pipeline (`bistro/data_pipeline.py` and `bistro_local/train/data.py`) inspects the dataset's columns and normalizes rows into the schema required by your chosen `method`: conversational `messages` or `prompt`/`completion` for `SFT` and `DFT`, plain `text` for `CPT`, paired `prompt`/`chosen`/`rejected` for `DPO`, `CPO`, and `ORPO`, binary feedback `label` for `KTO`, or verifiable `prompt`/`answer` for `GRPO`, `RLOO`, and `KLPO`. Tool-calling schemas (OpenAI `tool_calls`, xLAM, ShareGPT `function_call`, Hermes) are also parsed automatically. Always click `Preview` in the Data stage before launching a run to verify that turns, masks, and answers were mapped to the right columns. Bad column mapping ruins runs silently.

Typical: Pick a clean domain JSONL or Hub dataset and inspect the rendered preview table before starting training.
Source: von Werra et al., *TRL Dataset Formats & Preprocessing* (2024), [TRL dataset formats](https://huggingface.co/docs/trl/en/dataset_formats).

### atelier.data_subset
This field names the specific configuration or subset (`config_name`) to load when a Hugging Face dataset repository hosts multiple sub-datasets.

Many benchmark and instruction repositories on the Hugging Face Hub (such as `allenai/ai2_arc` with `ARC-Easy` and `ARC-Challenge`, or `openai/gsm8k` with `main` and `socratic`) bundle several distinct dataset configurations inside one repository. Leaving this blank selects the repository's default configuration, or you can enter the exact subset name shown in the dataset's Hub card. Local `.jsonl` and `.parquet` files ignore this field.

Typical: Leave blank for single-config datasets, or enter the subset name (such as `main`) for multi-config Hub repos.
Source: Hugging Face Contributors, *Dataset Viewer & Subset Configurations* (2024), [Hugging Face dataset viewer API](https://huggingface.co/docs/dataset-viewer).

### atelier.data_split
This field selects which split of the dataset (`train`, `train[:2000]`, `validation`, or `test`) feeds the training loop.

Standard Hugging Face datasets partition rows into `train`, `validation`, and `test` splits, and the `datasets` loader also accepts slice notation such as `train[:1000]` or `train[10%:90%]` when `streaming` is off. Never train on the same split you plan to score later in SALON. Keep `train` here and reserve `validation` or `test` for held-out evaluation.

Typical: `train` for full training runs, or `train[:500]` for a fast subset smoke test.
Source: Hugging Face Contributors, *Dataset Splits & Slicing API* (2024), [Hugging Face dataset viewer API](https://huggingface.co/docs/dataset-viewer).

### atelier.max_samples
This cap limits how many rows are drawn from the training split ($0$ uses every available row in the split).

On small language models, data quality beats raw row volume: 500–2,000 carefully formatted domain examples often outperform 50,000 noisy rows while finishing in minutes on Apple Silicon; setting `max_samples = 200` lets you run a fast back-to-back check of your chat template, response mask, and validation loss curve before committing to a multi-thousand-row run. Pair with `shuffle = True` so a capped slice samples uniformly across the whole dataset rather than taking only the first $N$ sorted rows.

Typical: `200`–`1000` for rapid hyperparameter iteration; `0` when training on the full curated split.
Source: von Werra et al., *TRL Trainer Documentation* (2024), [TRL trainer documentation](https://huggingface.co/docs/trl/main/en/index).

### atelier.shuffle
When enabled, ATELIER pseudorandomly permutes the training rows using your run `seed` before batching so sequential ordering biases in the file do not skew gradients.

Raw datasets on disk or the Hub are frequently sorted by topic, source document, difficulty, or prompt length. Training without shuffling feeds hundreds of examples from one category in a row, causing the optimizer's momentum buffers to oscillate wildly from topic to topic across an epoch. Sorted batches destabilize momentum. Keep `shuffle = True` for almost all runs; turn it off only when you have intentionally ordered rows into a difficulty curriculum.

Typical: Enabled (`True`) so minibatches sample identically distributed rows across the dataset.
Source: von Werra et al., *TRL Trainer Documentation* (2024), [TRL trainer documentation](https://huggingface.co/docs/trl/main/en/index).

### atelier.streaming
When enabled, the dataset loader streams rows on the fly over HTTP or from disk (`streaming=True`) without downloading or memory-mapping the entire Arrow table upfront.

A multi-gigabyte pretraining or instruction corpus on the Hugging Face Hub can take several minutes and gigabytes of disk space to download and convert into a local Arrow table when you only plan to train for 500 steps (`max_samples = 500`); streaming fetches parquet/JSONL shards lazily as batches are consumed, starting step 1 in seconds with near-zero disk footprint. Leave `streaming = False` for small datasets (< 50k rows) that you iterate on repeatedly so Arrow memory-mapping caches them locally.

Typical: Off (`False`) for local or compact datasets you reuse; turn on (`True`) for huge Hub corpora.
Source: Hugging Face Contributors, *Dataset Streaming & Viewer API* (2024), [Hugging Face dataset viewer API](https://huggingface.co/docs/dataset-viewer).

### atelier.chat_template
This selector chooses the Jinja chat template used to serialize multi-turn `system`, `user`, `assistant`, and `tool` messages into token IDs during training.

An instruction-tuned model recognizes turn boundaries through exact special token sequences learned during its own post-training: `ChatML` uses `<|im_start|>user\n...<|im_end|>\n<|im_start|>assistant\n`, `Llama-3` uses `<|start_header_id|>user<|end_header_id|>`, and `Gemma` uses `<start_of_turn>user`. Training with a mismatched chat template forces the adapter to waste its entire capacity unlearning the base model's turn delimiters, and causes the model to ramble past stop tokens in BISTRO chat when loaded back with its original tokenizer! Template mismatches break generation immediately. When `auto` is selected, ATELIER inspects the checkpoint's `tokenizer_config.json` and uses its built-in `chat_template` if present, falling back to `ChatML` only for raw base checkpoints that lack one. Use `clone` with `template_repo` when adapting a raw base model (`Qwen3-0.6B-Base`) to match a specific instruct sibling's template. Always verify the rendered token preview before training. In ATELIER's dataset inspector, clicking Preview renders the exact tokenized sequence with special control tokens highlighted so you can confirm `<|im_start|>`, `<|im_end|>`, and assistant response masks align before launching a single gradient step.

Typical: `auto` so instruct models keep their exact `tokenizer_config.json` template; `ChatML` or `clone` when instructing a raw base model.
Source: Wolf et al., *Transformers Chat Templating Guide* (2024), [Transformers chat templates](https://huggingface.co/docs/transformers/main/en/chat_templating).

#### auto

Use the base tokenizer's own chat template, with the kit's ChatML fallback where the loading path supplies one. This is the first choice for a known checkpoint. Inspect formatted roles and target masks because an absent template is not proof that the model was trained with ChatML.

#### auto (Model Native or ChatML)

Use the base tokenizer's own chat template, with the kit's ChatML fallback where the loading path supplies one. This is the first choice for a known checkpoint. Inspect formatted roles and target masks because an absent template is not proof that the model was trained with ChatML.

#### ChatML / Qwen (<|im_start|>role...<|im_end|>)

Use ChatML-style start/end role markers. These delimit system, user and assistant turns in compatible Qwen/Hermes-style checkpoints. Similar model family names do not guarantee identical end-of-turn or tool formats, so inspect an example with the actual tokenizer.

#### Llama-3 (<|start_header_id|>role<|end_header_id|>)

Use the Llama 3 header-token convention. It differs from the bracketed instruction format used by Llama 2. Only use it with a tokenizer/checkpoint trained for those header and turn-ending IDs; a textual resemblance is insufficient.

#### Gemma (<start_of_turn>user / model<end_of_turn>)

Use Gemma's start-of-turn and end-of-turn convention, including its model role name. Some Gemma checkpoints handle system instructions through the first user turn rather than a separate system role. Inspect the actual formatted conversation and final answer boundary.

#### Zephyr (<|system|> / <|user|> / <|assistant|>)

Use the Zephyr role-token convention for system, user and assistant turns. Match the checkpoint's end-of-sequence behaviour and check that these markers are special tokens where expected. Do not substitute it for ChatML merely because both label speakers.

#### Alpaca (### Instruction / ### Response)

Use textual instruction/response headings from the Alpaca convention. These are a formatting recipe for matching training examples, not a new instruction-following capability. Verify where the answer starts when response-only masking is enabled.

#### ShareGPT / Vicuna (USER: / ASSISTANT:)

Use the USER/ASSISTANT dialogue-heading convention supplied by this preset. A ShareGPT dataset's column structure and a Vicuna prompt's formatting are different concepts. Inspect the rendered string rather than assuming the dataset name determines the correct template.

#### Llama-2 / Mistral ([INST] ... [/INST])

Use the bracketed instruction convention associated with compatible Llama 2 or Mistral checkpoints. Token endings and system-message handling still vary by checkpoint. This is different from Llama 3 header tokens; verify a complete multi-turn example before training.

#### Raw Completion / CPT (append EOS token)

Write completion text with the configured end-of-sequence handling rather than conversational role markers. This suits document continuation or a base model trained on raw text. It does not make an instruction checkpoint forget its training conventions.

#### clone

Copy formatting from the repository named in Template from repo. The donor's weights and vocabulary are not copied. Use a donor only after checking that its special role and turn-ending tokens have the intended IDs in the base tokenizer.

#### auto (model template)

Use the tokenizer's supported chat formatting. Inspect the rendered roles, end markers and assistant suffix on the selected checkpoint.

#### raw completion (no chat tags)

Bypass conversational role markers for raw continuation on the supported generation path. This is a text-format choice, not simply an empty system instruction.

#### native (model's own)

Clear the custom override and use the checkpoint's own supported tokenizer template. The legacy label refers to template ownership; it does not identify a framework or device.

### atelier.template_repo
When `chat_template` is set to `clone`, this field names the Hugging Face repository (`owner/repo`) or local path whose `tokenizer_config.json` chat template is copied onto your model.

Foundation base checkpoints (`Qwen/Qwen3-0.6B-Base`, `HuggingFaceTB/SmolLM2-1.7B`) often ship without an assistant chat template in `tokenizer_config.json`; setting `chat_template = clone` and pointing `template_repo` at the official instruct sibling (`Qwen/Qwen3-0.6B` or `HuggingFaceTB/SmolLM2-1.7B-Instruct`) copies its exact Jinja template and stop tokens so your fine-tune is 100% wire-compatible with the instruct family.

Typical: Point to the official `-Instruct` sibling repo when `chat_template` is set to `clone`; leave blank otherwise.
Source: Wolf et al., *Transformers Chat Templating Guide* (2024), [Transformers chat templates](https://huggingface.co/docs/transformers/main/en/chat_templating).

### atelier.responses_only
When enabled (`CompletionOnlyDataCollator`), cross-entropy loss is computed strictly on assistant completion tokens while system and user prompt tokens are masked with label $-100$.

In standard causal language modeling over a serialized conversation $x = (x_1, \dots, x_T)$, computing cross-entropy on every position forces the adapter to predict the user's question and the fixed system prompt alongside the assistant's answer. With `responses_only = True`, the collator sets target labels $y_t = -100$ on every non-assistant token so the loss averages only over the assistant's response positions $\mathcal{R}$:

$$\mathcal{L}_{\text{resp}} = -\frac{1}{|\mathcal{R}|} \sum_{t \in \mathcal{R}} \log p_\theta(x_t \mid x_{<t})$$

Here $\mathcal{R} \subset \{1, \dots, T\}$ is the set of assistant token indices and $x_{<t}$ is the full preceding prompt and conversation history. Note that user and system tokens still participate in the forward pass ($x_{<t}$) and populate the attention keys and values; only their loss terms are masked out! On short answers attached to long system prompts or tool schemas, masking prompts prevents the 90% prompt prefix from drowning out the 10% assistant completion gradients. Keep `responses_only = True` for SFT and DFT instruction tuning; turn it off only for Continued Pretraining (`CPT`) where there are no user/assistant roles.

Typical: Enabled (`True`) for all instruction, chat, and tool-calling SFT/DFT runs; off (`False`) only for raw document CPT.
Source: Ouyang et al., *Training Language Models to Follow Instructions with Human Feedback* (2022), [arXiv:2203.02155](https://arxiv.org/abs/2203.02155).

### atelier.response_tag
This optional delimiter string overrides automatic template detection to mark the exact token boundary where the assistant response begins for `responses_only` loss masking.

Normally `CompletionOnlyDataCollator` detects the assistant header automatically from the active chat template (`<|im_start|>assistant\n`, `<|start_header_id|>assistant<|end_header_id|>\n\n`, or `<start_of_turn>model\n`). If you are training on a custom plain-text format (for example, `### Answer:\n`), enter that exact header string here so tokens before it receive label $-100$ and tokens after it receive active loss gradients. Leave blank for standard chat templates.

Typical: Leave blank for automatic template header detection; set a custom delimiter only for bespoke plain-text formats.
Source: von Werra et al., *TRL CompletionOnly Collator* (2024), [TRL trainer documentation](https://huggingface.co/docs/trl/main/en/index).

### atelier.eval
This selector controls how ATELIER constructs a held-out validation set during training (`none`, `holdout` slice from train, `builtin` dataset validation split, or custom `split`).

Training loss alone cannot distinguish genuine generalization from rote memorization: a rank-32 LoRA adapter on 300 rows will happily drive training cross-entropy toward $0.1$ while its held-out perplexity and generation quality degrade after epoch 2. Validation catches overfitting early. Choosing `holdout` carves out `eval_fraction` (for example, $10\%$) of your loaded training rows using a deterministic seed before training begins, guaranteeing that validation rows share the exact domain distribution and chat template as your training set without leaking into gradient updates. Choosing `builtin` loads the repository's standard `validation` or `test` split if present, while `split` lets you name an explicit split string in `eval_split` (such as `test[:200]`). Choosing `none` skips periodic validation passes completely to save forward-pass compute on short smoke tests. Always enable `holdout` or `builtin` when tuning learning rate, rank, or epoch count. On our M1 Max (`BENCHMARKS.md`), evaluating 10 validation batches every 25 steps adds less than 1.5 seconds of wall-clock overhead while giving you an immediate visual divergence check on the live SVG loss chart.

Typical: `holdout` (with `eval_fraction = 0.1`) when your dataset has only a `train` split; `builtin` when an official validation split exists.
Source: von Werra et al., *TRL Trainer Evaluation & Checkpointing* (2024), [TRL trainer documentation](https://huggingface.co/docs/trl/main/en/index).

#### none

Skip scheduled validation. This saves time but removes an early indication of overfitting. A short pipeline check can use it; keep held-out evaluation before choosing a final adapter.

#### holdout

Reserve a share of the admitted data before training. Ensure related or duplicated rows do not straddle the split. A random row split is inadequate when the intended test is a new author, source or time period.

#### builtin

Use the loader's available evaluation split. Inspect which split was chosen and what its rows represent; a repository's label does not guarantee it is independent of training.

#### split

Read the split named in the adjacent field. This is useful for repositories with custom split names. Confirm its configuration, columns and overlap with the training source.

### atelier.eval_fraction
When `eval` is set to `holdout`, this fraction $f \in (0, 0.5]$ sets the proportion of loaded rows reserved strictly for held-out validation rather than gradient updates.

Carving out $f = 0.05$ to $0.10$ ($5\%$–$10\%$) of a 1,000-row dataset gives 50–100 held-out examples; enough to render a smooth validation loss curve every `eval_every` steps while keeping 90–95% of your data for training; the split is seeded by `seed`, so two runs with the same seed evaluate on the exact same held-out rows.

Typical: `0.1` ($10\%$) for datasets under 2,000 rows; `0.05` ($5\%$) for larger datasets.
Source: von Werra et al., *TRL Trainer Documentation* (2024), [TRL trainer documentation](https://huggingface.co/docs/trl/main/en/index).

### atelier.eval_split
When `eval` is set to `split`, this string specifies the exact dataset split or slice expression (such as `validation`, `test`, or `test[:200]`) used for periodic evaluation.

Use this field when a Hugging Face dataset uses a non-standard split name (such as `dev` or `validation_matched`) or when you want to cap validation to a deterministic slice (`validation[:100]`) so evaluation passes finish in a couple of seconds.

Typical: `validation` or `test[:200]` when `eval` is set to `split`.
Source: Hugging Face Contributors, *Dataset Splits & Slicing API* (2024), [Hugging Face dataset viewer API](https://huggingface.co/docs/dataset-viewer).

### atelier.eval_every
This interval sets how many optimizer update steps elapse between validation passes during training ($0$ runs validation only at epoch boundaries or end of run).

Running validation too frequently (such as every 2 steps) spends more wall time computing held-out forward passes than training gradients; running it too rarely misses the exact step where validation loss bottoms out before overfitting begins; set `eval_every` to roughly $1/5$ to $1/10$ of your total `max_steps` (for example, `20`–`50` on a 200-step run) so the live SVG dashboard plots 5–10 clean validation checkpoints.

Typical: `20`–`50` steps on medium runs, or `10` steps on short 50–100 step experiments.
Source: von Werra et al., *TRL Trainer Documentation* (2024), [TRL trainer documentation](https://huggingface.co/docs/trl/main/en/index).

### atelier.eval_batch
This setting controls the per-step minibatch size used during validation forward passes ($0$ reuses the training `batch_size`).

Because evaluation runs under `torch.no_grad()` (or without `mx.value_and_grad` in MLX), it does not allocate backward activation graphs or parameter gradients; you can safely set `eval_batch` to $2\times$ your training `batch_size` (`4` or `8`) to speed up validation passes without increasing peak memory.

Typical: `2`–`4` (or `0` to match the training `batch_size`).
Source: von Werra et al., *TRL Trainer Documentation* (2024), [TRL trainer documentation](https://huggingface.co/docs/trl/main/en/index).

### atelier.val_batches
This cap limits how many validation minibatches are evaluated on each periodic check ($0$ or $-1$ evaluates the entire validation split).

If your held-out split contains 2,000 examples, evaluating all 2,000 rows every 25 training steps would dominate wall-clock runtime; setting `val_batches = 10` or `25` scores a fixed deterministic prefix of validation batches on each periodic check so you get a fast, low-variance loss curve while training stays fast.

Typical: `10`–`25` batches for fast periodic checks during training; `0` to score the full validation set.
Source: Apple MLX Contributors, *mlx-lm LoRA Evaluation Loop* (2024), [mlx-lm tuner utilities](https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/tuner/utils.py).

### atelier.packing
Sequence packing concatenates multiple short training examples into a single sequence of length `max_length` separated by EOS tokens, eliminating wasted `<pad>` computation.

Instruction datasets often have a wide length distribution: a batch with one 1,024-token example and three 120-token examples forces standard padded batching to pad all four rows to 1,024 tokens, spending 65% of attention FLOPs on masked `<pad>` positions! With `packing = True`, tokenized examples are concatenated back-to-back into dense blocks of length $L = \text{max\_length}$:

$$[\text{row}_1, \langle\text{eos}\rangle, \text{row}_2, \langle\text{eos}\rangle, \text{row}_3 \dots] \in \{1, \dots, V\}^{L}$$

Here $L$ is `max_length`; each packed row fills nearly 100% of the $L$-token window with real training tokens, increasing effective token throughput per step by $2\times$–$4\times$ on short-turn corpora. However, when standard causal attention runs over a packed sequence without block-diagonal position resets, later examples in the pack can attend to tokens from earlier examples across the `<eos>` boundary. Packing trades cross-example isolation for raw token density. Enable `packing` for Continued Pretraining (`CPT`) and large SFT corpora where throughput dominates; keep `packing = False` (and use `group_by_length = True` instead) when training delicate multi-turn chat or strict response-masked formatting on small datasets.

Typical: On (`True`) for CPT and high-throughput SFT over short rows; off (`False`) for strict per-conversation isolation.
Source: von Werra et al., *TRL ConstantLengthDataset & Sequence Packing* (2024), [TRL trainer documentation](https://huggingface.co/docs/trl/main/en/index).

### atelier.neftune
NEFTune (`Jain et al., 2023`) injects uniform random noise scaled by $\alpha_{\text{noise}} / \sqrt{L d}$ into token embeddings during training to prevent overfitting and improve conversational fluency.

Immediately after looking up input token embeddings $e_t \in \mathbb{R}^{d}$ during a training forward pass, NEFTune adds an independent uniform noise vector $\varepsilon_t \sim \mathcal{U}(-1, 1)^d$ scaled inversely by the square root of sequence length $L$ and embedding width $d$:

$$\tilde{e}_t = e_t + \frac{\alpha_{\text{noise}}}{\sqrt{L \cdot d}} \, \varepsilon_t, \qquad \varepsilon_t \sim \mathcal{U}(-1, 1)^d$$

Here $\alpha_{\text{noise}}$ is this `neftune` parameter ($0$ disables noise), $L$ is the active sequence length, and $d$ is the model's hidden dimension (`hidden_size`). Dividing by $\sqrt{L d}$ keeps the expected Euclidean perturbation norm $\|\tilde{E} - E\|_F$ controlled across sequence lengths and model widths. Jain et al. (`2023`) showed that setting $\alpha_{\text{noise}} = 5$ during SFT prevents small and medium models from memorizing exact surface phrasing in the training set, yielding fuller, less repetitive conversational responses on held-out prompts. Noise vanishes at inference time. Keep $\alpha_{\text{noise}} = 5.0$ for general dialogue SFT; set to $0.0$ when training exact syntax tasks such as JSON Schema tool calling or formal code generation where token-level precision is paramount.

Typical: `5.0` for conversational and creative SFT; `0.0` (disabled) for strict code, math, or JSON tool-call formatting.
Source: Jain et al., *NEFTune: Noisy Embeddings Improve Instruction Finetuning* (2023), [arXiv:2310.05914](https://arxiv.org/abs/2310.05914).

### atelier.beta
Preference $\beta$ controls the inverse-temperature KL penalty strength in `DPO`, `ORPO`, `CPO`, and `KTO`, governing how far the policy $\pi_\theta$ may drift from the reference model $\pi_{\text{ref}}$.

In Direct Preference Optimization (`Rafailov et al., 2023`), the implicit reward of a completion $y$ given prompt $x$ is scaled by $\beta$ around the log-probability ratio between the trainable policy $\pi_\theta$ and frozen reference policy $\pi_{\text{ref}}$:

$$\mathcal{L}_{\text{DPO}}(\theta) = -\mathbb{E}_{(x, y_w, y_l)}\!\left[\log \sigma\!\left(\beta \log \frac{\pi_\theta(y_w \mid x)}{\pi_{\text{ref}}(y_w \mid x)} - \beta \log \frac{\pi_\theta(y_l \mid x)}{\pi_{\text{ref}}(y_l \mid x)}\right)\right]$$

Here $\beta$ is this control, $y_w$ is the preferred (`chosen`) response, $y_l$ is the dispreferred (`rejected`) response, and $\sigma(z) = (1 + e^{-z})^{-1}$ is the logistic sigmoid. A large $\beta$ ($0.3$–$0.5$) amplifies small log-ratio differences so the sigmoid saturates quickly, anchoring $\pi_\theta$ tightly near $\pi_{\text{ref}}$; a small $\beta$ ($0.05$–$0.1$) requires a wider log-probability separation before the loss saturates, pushing $\pi_\theta$ harder away from $y_l$ at the risk of length exploitation or mode collapse if trained too long. In `ORPO` (`Hong et al., 2024`), $\beta$ weights the reference-free log-odds ratio penalty alongside the SFT negative log-likelihood. Start at $\beta = 0.1$ for DPO/CPO/KTO and $\beta = 0.1$–$0.2$ for ORPO.

Typical: `0.1` for standard DPO, CPO, and KTO; `0.2`–`0.5` when the policy drifts or degenerates on noisy preference pairs.
Source: Rafailov et al., *Direct Preference Optimization: Your Language Model is Secretly a Reward Model* (2023), [arXiv:2305.18290](https://arxiv.org/abs/2305.18290).

### atelier.precompute_ref
When enabled in reference-based preference trainers (`DPO`, `KTO`), the frozen reference model's log-probabilities $\log \pi_{\text{ref}}(y \mid x)$ are computed once upfront and cached before step 1.

Standard DPO and KTO evaluate four forward passes per preference pair on every step: $(x, y_w)$ and $(x, y_l)$ through the trainable policy $\pi_\theta$, plus $(x, y_w)$ and $(x, y_l)$ through the frozen reference policy $\pi_{\text{ref}}$; because $\pi_{\text{ref}}$ never changes during training, its sequence log-probabilities $\log \pi_{\text{ref}}(y_w \mid x)$ and $\log \pi_{\text{ref}}(y_l \mid x)$ are fixed constants for each dataset row! Enabling `precompute_ref` runs one no-grad pass over the dataset at the start of the job, stores those reference log-probabilities alongside the tokenized dataset, and skips all $\pi_{\text{ref}}$ forward passes during the training loop. Reference forward passes drop to zero during training. On a 2-epoch DPO run, precomputing reference log-probs cuts training step time by ~35–45% and eliminates the need to keep a second full copy of the model resident in memory when training dense weights (`adapter = full`). Keep enabled whenever your dataset fits comfortably in local memory.

Typical: Enabled (`True`) to cut DPO/KTO step time and memory by caching frozen reference log-probabilities once.
Source: Hugging Face TRL Contributors, *TRL DPOTrainer Reference Log-Prob Caching* (2024), [TRL DPO documentation](https://huggingface.co/docs/trl/main/en/dpo_trainer).

### atelier.ref_free
When enabled in `DPO`, the trainer drops the frozen reference policy $\pi_{\text{ref}}$ from the margin and optimizes the direct log-probability difference $\log \pi_\theta(y_w \mid x) - \log \pi_\theta(y_l \mid x)$.

Setting `ref_free = True` replaces the KL-anchored implicit reward $\beta \log(\pi_\theta / \pi_{\text{ref}})$ with the unanchored log-likelihood margin $\beta (\log \pi_\theta(y_w \mid x) - \log \pi_\theta(y_l \mid x))$. Dropping $\pi_{\text{ref}}$ halves forward-pass compute per step without needing a precomputation pass, making it equivalent to the preference margin term of `CPO` (`Xu et al., 2024`) without CPO's auxiliary SFT anchor. However, without either $\pi_{\text{ref}}$ or an SFT cross-entropy anchor (`cpo_alpha > 0`), pushing $\log \pi_\theta(y_l \mid x) \to -\infty$ over many steps can drive both chosen and rejected probabilities down and cause the model to emit gibberish. Unanchored margins drift fast. If you want reference-free preference tuning that stays stable across a full epoch, prefer `method = cpo` (with `cpo_loss = simpo`) or `method = orpo` over bare reference-free DPO. When you must run `DPO` with `ref_free = True` on memory-constrained hardware, lower the learning rate to `1e-5`, cap the run at $\le 1$ epoch, and monitor held-out response length so completion probabilities do not collapse.

Typical: Off (`False`) for standard DPO; use `method = cpo` or `orpo` when you want a stable reference-free objective.
Source: Xu et al., *Contrastive Preference Optimization* (2024), [arXiv:2401.08417](https://arxiv.org/abs/2401.08417).

### atelier.reward_scaling
This multiplier scales scalar reward values $r(x, y)$ before policy-gradient or advantage computation in RL trainers (`PPO`, `RLOO`, `REINFORCE`).

Different reward sources; such as binary exact-match verifiers ($r \in \{0, 1\}$) versus unbounded log-odds reward models ($r \in [-10, 10]$); span wildly different numeric ranges; scaling rewards by a constant factor adjusts the magnitude of the advantage signal relative to the KL penalty $\beta_{\text{KL}}$ when reward normalization is disabled. Keep at $1.0$ when group normalization (`GRPO`) or reward centering is active.

Typical: `1.0` for standard runs; adjust only when balancing unnormalized scalar rewards against `kl_beta`.
Source: Schulman et al., *Proximal Policy Optimization Algorithms* (2017), [arXiv:1707.06347](https://arxiv.org/abs/1707.06347).

### atelier.cpo_alpha
In Contrastive Preference Optimization (`CPO`), $\alpha_{\text{CPO}}$ weights the supervised negative log-likelihood term on the chosen response $y_w$ alongside the reference-free preference loss.

Because `CPO` (`Xu et al., 2024`) drops the frozen reference model $\pi_{\text{ref}}$ to save 50% of forward-pass compute, optimizing the preference margin alone would allow the policy to decrease $\log \pi_\theta(y_w \mid x)$ as long as $\log \pi_\theta(y_l \mid x)$ falls even faster. To anchor the policy on high-likelihood fluent text without a reference model, CPO adds a weighted SFT cross-entropy term on the preferred completion $y_w$:

$$\mathcal{L}_{\text{CPO}}(\theta) = \mathcal{L}_{\text{pref}}(\theta; y_w, y_l) - \alpha_{\text{CPO}} \, \frac{1}{|y_w|} \sum_{t=1}^{|y_w|} \log \pi_\theta(y_{w,t} \mid x, y_{w,<t})$$

Here $\alpha_{\text{CPO}}$ is this `cpo_alpha` dial and $\mathcal{L}_{\text{pref}}$ is the chosen preference loss (`sigmoid`, `simpo`, `hinge`, or `ipo`).

Setting $\alpha_{\text{CPO}} = 1.0$ gives standard CPO (joint SFT + preference optimization). Setting $\alpha_{\text{CPO}} = 0.0$ with `cpo_loss = simpo` recovers pure SimPO (`Meng et al., 2024`), which relies on length-normalized log-probabilities and target margin $\gamma$ instead. Positive $\alpha_{\text{CPO}}$ prevents likelihood collapse on small models.

Typical: `1.0` for standard CPO; `0.0`–`0.5` when using `cpo_loss = simpo` on an already SFT-tuned checkpoint.
Source: Xu et al., *Contrastive Preference Optimization: Pushing the Boundaries of LLM Performance* (2024), [arXiv:2401.08417](https://arxiv.org/abs/2401.08417).

### atelier.simpo_gamma
In SimPO (`cpo_loss = simpo`), $\gamma > 0$ sets the target reward margin by which the length-normalized log-likelihood of the chosen response $y_w$ must exceed the rejected response $y_l$.

Simple Preference Optimization (`Meng, Xia & Chen, 2024`) replaces DPO's reference model with the average per-token log-probability of each completion and demands that the chosen completion beat the rejected completion by at least a positive margin $\gamma$:

$$\mathcal{L}_{\text{SimPO}}(\theta) = -\mathbb{E}_{(x, y_w, y_l)}\!\left[\log \sigma\!\left(\frac{\beta}{|y_w|} \log \pi_\theta(y_w \mid x) - \frac{\beta}{|y_l|} \log \pi_\theta(y_l \mid x) - \gamma\right)\right]$$

Here $\gamma$ is `simpo_gamma` (in reward-scaled units, or $\gamma / \beta$ in raw per-token log-probability units), $\beta$ is `beta`, and $|y_w|, |y_l|$ are completion token lengths. Dividing by $|y|$ matches the length-normalized log-likelihood that beam search and low-temperature sampling actually optimize at inference time, preventing the verbosity bias where standard DPO inflates response length just to accumulate margin. Subtracting $\gamma > 0$ keeps gradients active until the average per-token log-probability gap reaches $\gamma / \beta$. Meng et al. (`2024`) found that $\beta \in [2.0, 2.5]$ with $\gamma \in [0.5, 1.5]$ works best for SimPO. Margin $\gamma$ drives separation.

Typical: `0.5`–`1.0` (paired with `beta = 2.0`) when `cpo_loss` is set to `simpo`.
Source: Meng, Xia & Chen, *SimPO: Simple Preference Optimization with a Reference-Free Reward* (2024), [arXiv:2405.14734](https://arxiv.org/abs/2405.14734).

### atelier.kto_desirable
In Kahneman-Tversky Optimization (`KTO`), $\lambda_D$ weights the loss on positive (`desirable`, `label = True`) examples relative to negative (`undesirable`) examples.

Unlike DPO, which requires paired $(y_w, y_l)$ completions for the same prompt, `KTO` (`Ethayarajh et al., 2024`) learns directly from unpaired binary feedback $(x, y, \text{label} \in \{\text{True}, \text{False}\})$ such as thumbs-up / thumbs-down chat logs. For each example, KTO compares the implied KL-scaled reward $r_\theta(x, y) = \beta \log \frac{\pi_\theta(y \mid x)}{\pi_{\text{ref}}(y \mid x)}$ against a batch reference point $z_0 = \text{KL}(\pi_\theta \,\|\, \pi_{\text{ref}})$ using separate loss weights $\lambda_D$ and $\lambda_U$:

$$\mathcal{L}_{\text{KTO}} = \mathbb{E}_{x,y}\!\left[\lambda_y \bigl(1 - v(r_\theta(x, y) - z_0)\bigr)\right], \qquad \lambda_y = \begin{cases} \lambda_D & y \text{ desirable} \\ \lambda_U & y \text{ undesirable} \end{cases}$$

Here $\lambda_D$ is `kto_desirable`, $\lambda_U$ is `kto_undesirable`, and $v(\cdot)$ is the logistic value function. When your dataset has an unequal number of positive and negative examples ($N_D \neq N_U$), set the ratio $\frac{\lambda_D N_D}{\lambda_U N_U} \in [1, \frac{4}{3}]$ so the smaller class is not drowned out in minibatch gradients. Equal counts use $1.0$.

Typical: `1.0` when positive and negative examples are balanced; scale inversely to class frequency when imbalanced.
Source: Ethayarajh et al., *KTO: Model Alignment as Prospect Theoretic Optimization* (2024), [arXiv:2402.01306](https://arxiv.org/abs/2402.01306).

### atelier.kto_undesirable
In Kahneman-Tversky Optimization (`KTO`), $\lambda_U$ weights the loss penalty on negative (`undesirable`, `label = False`) completions.

Prospect theory (`Kahneman & Tversky, 1979`) observes that humans weight losses more heavily than equivalent gains ($\lambda_U > \lambda_D$). In `KTO`, raising `kto_undesirable` relative to `kto_desirable` penalizes toxic, hallucinated, or malformed completions more aggressively, whereas setting $\lambda_U$ too high ($> 2.0$) on a balanced dataset makes the model overly cautious or terse. Keep both $\lambda_D = 1.0$ and $\lambda_U = 1.0$ (or $\lambda_U = 1.33$) on balanced binary feedback sets, and raise $\lambda_U$ when negative examples are rare ($N_U \ll N_D$). Balance class gradients first.

$$w(y) = \begin{cases} \lambda_D & \text{if } y \text{ is desirable } (\text{label}=1) \\ \lambda_U & \text{if } y \text{ is undesirable } (\text{label}=0) \end{cases}$$

Here $\lambda_D$ (`kto_desirable`) and $\lambda_U$ (`kto_undesirable`) scale the positive and negative value functions around the KL reference point $z_0$. When your production logs contain $90\%$ thumbs-up examples and only $10\%$ thumbs-down examples, setting $\lambda_U \in [2.0, 4.0]$ prevents the minority negative class from being drowned out in each minibatch.

Typical: `1.0` to `1.33` on balanced thumbs-up/thumbs-down datasets; scale by $N_D / N_U$ when negatives are scarce.
Source: Ethayarajh et al., *KTO: Model Alignment as Prospect Theoretic Optimization* (2024), [arXiv:2402.01306](https://arxiv.org/abs/2402.01306).

### atelier.group_size
In group-based RL trainers (`GRPO`, `RLOO`, `KLPO`, `Online DPO`, `XPO`), $G$ sets how many independent completions $y_1, \dots, y_G \sim \pi_{\theta_{\text{old}}}(\cdot \mid x)$ are sampled per prompt on each step.

Instead of training a separate critic value network $V_\phi(x)$ (which doubles model memory in PPO), Group Relative Policy Optimization (`Shao et al., 2024`) and Leave-One-Out REINFORCE (`RLOO`, `Ahmadian et al., 2024`) estimate the baseline reward directly from a group of $G$ completions sampled for the same prompt $x$:

$$A_i = \frac{r_i - \operatorname{mean}(r_1, \dots, r_G)}{\operatorname{std}(r_1, \dots, r_G) + \varepsilon} \quad (\text{GRPO}), \qquad A_i = r_i - \frac{1}{G - 1}\sum_{j \neq i} r_j \quad (\text{RLOO})$$

Here $G$ is `group_size`, $r_i = R(x, y_i)$ is the verifier reward of completion $i$, and $A_i$ is its relative advantage. Notice what happens if $G$ is too small ($G = 2$) on a binary math or code verifier ($r_i \in \{0, 1\}$): whenever both completions fail ($0, 0$) or both succeed ($1, 1$), every advantage $A_i = 0$ and the step produces zero policy gradient! Raising $G$ from $4$ to $8$ markedly increases the probability that a group contains both passing and failing rollouts, giving a clean contrast signal at the cost of $G\times$ rollout decoding tokens per prompt. On Apple Silicon MLX, $G \in \{4, 8\}$ is the sweet spot.

Typical: `4`–`8` completions per prompt (`4` for fast local iteration; `8` when binary verifier pass rates are low).
Source: Shao et al., *DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models* (2024), [arXiv:2402.03300](https://arxiv.org/abs/2402.03300).

### atelier.max_completion
In online RL and preference trainers (`GRPO`, `RLOO`, `KLPO`, `PPO`, `Online DPO`, `XPO`), this cap sets the maximum number of tokens generated per rollout completion $y_i$.

Online RL training spends 70–85% of its wall-clock step time autoregressively decoding $G$ rollout completions per prompt before running a single backward pass. If a reasoning prompt (`GSM8K` or `ARC`) requires 180 tokens of `<think>...</think>` scratchpad before emitting `\boxed{42}`, setting `max_completion = 64` truncates every rollout mid-thought, causing the accuracy verifier to score $r_i = 0$ across the entire group ($A_i = 0$, zero learning signal!). Truncated thoughts score zero. Conversely, setting `max_completion = 1024` when your tasks only need 150 tokens wastes $6\times$ rollout time and fills unified memory during the policy gradient backward pass. Inspect 3–5 sample completions in BISTRO first, measure their token length, and set `max_completion` to $1.5\times$ that typical answer length (`128`–`256` for short math/classification, `384`–`512` for chain-of-thought reasoning). If you see every rollout hitting the exact `max_completion` ceiling in the live training log without closing its `</think>` or `</answer>` tag, raise `max_completion` by $50\%$–$100\%$ and include the `length` or `format` verifier in `rewards`.

Typical: `128`–`256` tokens for direct-answer tasks; `384`–`512` tokens when training `<think>` reasoning traces.
Source: Liu et al., *Understanding R1-Zero-Like Training: A Critical Perspective (Dr. GRPO)* (2025), [arXiv:2503.20783](https://arxiv.org/abs/2503.20783).

### atelier.gen_temperature
This sampling temperature $T > 0$ scales rollout logits ($z / T$) when generating on-policy candidate completions in `GRPO`, `RLOO`, `KLPO`, `PPO`, `Online DPO`, and `XPO`.

During rollout generation, the current policy $\pi_\theta$ samples $G$ candidate completions per prompt from the temperature-scaled softmax distribution:

$$p_T(y_t \mid x, y_{<t}) = \frac{\exp(z_t / T)}{\sum_{v=1}^{V} \exp(z_v / T)}$$

Here $T$ is `gen_temperature` and $z_t$ is the model's unnormalized logit for token $t$. Group-relative RL (`GRPO`, `RLOO`) depends entirely on within-group variance: if all $G$ sampled completions for prompt $x$ are identical ($y_1 = \dots = y_G$), their verifier rewards are identical ($r_1 = \dots = r_G$), all advantages $A_i = 0$, and the optimizer step does nothing! Setting $T$ too low ($T < 0.5$) collapses rollout diversity so all $G$ samples repeat the greedy path. Setting $T$ too high ($T > 1.2$) breaks syntax and tool-call formatting so all $G$ samples fail verification. A temperature of $T \in [0.7, 1.0]$ keeps completions grammatically coherent while exploring distinct reasoning paths across the $G$ rollouts. Exploration requires variance.

Typical: `0.8`–`1.0` so the $G$ sampled rollouts per prompt explore distinct, valid solution paths.
Source: Shao et al., *DeepSeekMath & GRPO Rollout Sampling* (2024), [arXiv:2402.03300](https://arxiv.org/abs/2402.03300).

### atelier.kl_beta
In online RL trainers (`GRPO`, `RLOO`, `KLPO`, `PPO`, `RLHF`), $\beta_{\text{KL}}$ sets the coefficient of the Kullback-Leibler divergence penalty keeping the policy $\pi_\theta$ close to $\pi_{\text{ref}}$.

When a policy optimizes a rule-based verifier or learned reward model $R(x, y)$ without restraint, it rapidly discovers degenerate reward hacks; such as repeating keywords, emitting broken formatting, or collapsing entropy onto a single phrase. Adding a KL divergence penalty against the frozen reference checkpoint $\pi_{\text{ref}}$ regularizes the update:

$$\mathcal{J}_{\text{RL}}(\theta) = \mathbb{E}_{x, y \sim \pi_\theta}\!\left[R(x, y) - \beta_{\text{KL}} \, \mathbb{D}_{\text{KL}}\bigl(\pi_\theta(\cdot \mid x) \,\big\|\, \pi_{\text{ref}}(\cdot \mid x)\bigr)\right]$$

Here $\beta_{\text{KL}}$ is `kl_beta`, inserted either directly into the loss (via the Schulman non-negative estimator $k_3 = \frac{\pi_{\text{ref}}}{\pi_\theta} - \log\frac{\pi_{\text{ref}}}{\pi_\theta} - 1$ in `GRPO`) or subtracted from the token/sequence reward in `RLOO` and `PPO`. Recent verifiable-reward studies (`DAPO`, `Dr. GRPO`, `Yu et al., 2025`) note that on clean math or code verifiers over short runs, a very small $\beta_{\text{KL}} \in [0.0, 0.04]$ lets the model reshape its reasoning trace freely while `clip_eps` prevents catastrophic single-step jumps. Raise $\beta_{\text{KL}}$ to $0.05$–$0.1$ whenever optimizing softer format, length, or learned reward models.

Typical: `0.01`–`0.04` for verifiable math/code GRPO; `0.05`–`0.1` when optimizing soft or learned rewards.
Source: Shao et al., *DeepSeekMath: GRPO Per-Token KL Regularization* (2024), [arXiv:2402.03300](https://arxiv.org/abs/2402.03300).

### atelier.clip_eps
This symmetric (or lower-bound) clipping epsilon $\varepsilon$ bounds the importance-sampling ratio $\rho_t(\theta) = \frac{\pi_\theta(y_t \mid x, y_{<t})}{\pi_{\theta_{\text{old}}}(y_t \mid x, y_{<t})}$ in `GRPO` and `PPO`.

Clipped policy-gradient objectives (`PPO`, `GRPO`) prevent a single high-advantage rollout from moving the policy distribution too far in one update step by clipping the probability ratio $\rho_t(\theta)$ to $[1 - \varepsilon, 1 + \varepsilon_{\text{high}}]$:

$$\mathcal{L}_{\text{clip}}(\theta) = -\min\!\Bigl(\rho_t(\theta) \hat{A}_t, \; \operatorname{clip}\bigl(\rho_t(\theta), \, 1 - \varepsilon, \, 1 + \varepsilon_{\text{high}}\bigr) \hat{A}_t\Bigr)$$

Here $\varepsilon$ is `clip_eps`, $\varepsilon_{\text{high}}$ is `clip_eps_high` (which defaults to $\varepsilon$ when set to $0$), and $\hat{A}_t$ is the normalized advantage. When $\hat{A}_t < 0$ (a failed rollout), the lower bound $1 - \varepsilon$ stops the gradient once the token's probability has dropped by fraction $\varepsilon$, preventing the policy from zeroing out generally useful vocabulary tokens that happened to appear in a wrong answer. Standard PPO and GRPO use $\varepsilon = 0.2$ ($20\%$ per-step ratio trust region). Tighten to $0.1$ if policy entropy collapses; pair with `clip_eps_high = 0.28` (`DAPO`) when encouraging rare reasoning tokens.

Typical: `0.2` (standard 20% trust-region clip bound).
Source: Schulman et al., *Proximal Policy Optimization Algorithms* (2017), [arXiv:1707.06347](https://arxiv.org/abs/1707.06347).

### atelier.clip_eps_high
This upper clipping bound $\varepsilon_{\text{high}}$ (`Clip-Higher` from `DAPO`, `Yu et al., 2025`) sets an asymmetric upper ceiling $1 + \varepsilon_{\text{high}}$ on positive-advantage probability ratios ($0$ uses symmetric `clip_eps`).

In symmetric clipping ($\varepsilon = \varepsilon_{\text{high}} = 0.2$), a high-probability token ($p_{\text{old}} = 0.8$) can grow to $\min(1.0, 1.2 \times 0.8) = 0.96$ in one step, whereas a rare exploratory reasoning token ($p_{\text{old}} = 0.01$) is capped at $1.2 \times 0.01 = 0.012$! Over hundreds of steps, symmetric clipping starves low-probability exploratory tokens and causes premature entropy collapse (`Yu et al., 2025`). Decoupling the bounds (`DAPO` *Clip-Higher*) keeps the lower bound tight at $\varepsilon = 0.2$ (so negative-advantage steps cannot wipe out token probabilities) while raising the upper bound to $\varepsilon_{\text{high}} = 0.28$:

$$\operatorname{clip}\bigl(\rho_t(\theta), \; 1 - \varepsilon, \; 1 + \varepsilon_{\text{high}}\bigr), \qquad \varepsilon = 0.20, \; \varepsilon_{\text{high}} = 0.28$$

Here $\varepsilon_{\text{high}}$ is `clip_eps_high`. That extra upward headroom lets newly discovered winning reasoning steps gain probability mass before the trust region cuts off their gradient. Set `0.28` (with `clip_eps = 0.2`) for `dapo` or reasoning `grpo`; leave at `0.0` for symmetric clipping.

Typical: `0.28` (paired with `clip_eps = 0.2`) for DAPO/GRPO reasoning runs; `0.0` for symmetric clipping.
Source: Yu et al., *DAPO: An Open-Source LLM Reinforcement Learning System at Scale* (2025), [arXiv:2503.14476](https://arxiv.org/abs/2503.14476).

### atelier.importance_level
This selector chooses whether `GRPO` computes the importance-sampling ratio $\rho(\theta)$ separately at each `token` position or once across the whole `sequence` (`GSPO`, `Zheng et al., 2025`).

Standard `GRPO` (`token` level) assigns the sequence-level advantage $A_i$ to every token $t$ in completion $y_i$ and multiplies it by the per-token probability ratio $\rho_{i,t}(\theta) = \frac{\pi_\theta(y_{i,t} \mid x, y_{i,<t})}{\pi_{\theta_{\text{old}}}(y_{i,t} \mid x, y_{i,<t})}$. Group Sequence Policy Optimization (`GSPO`, `Zheng et al., 2025`) observes that because reward $r_i$ is measured on the whole sequence $y_i$, importance sampling is mathematically consistent when computed at the `sequence` level using the geometric-mean (length-normalized) sequence likelihood ratio:

$$\rho_i^{\text{seq}}(\theta) = \exp\!\left(\frac{1}{|y_i|}\sum_{t=1}^{|y_i|} \log \frac{\pi_\theta(y_{i,t} \mid x, y_{i,<t})}{\pi_{\theta_{\text{old}}}(y_{i,t} \mid x, y_{i,<t})}\right)$$

Here $|y_i|$ is completion length and $\rho_i^{\text{seq}}(\theta)$ is clipped as a single sequence weight. Sequence-level ratios eliminate high-variance single-token ratio spikes on long chain-of-thought completions and stabilize training when doing multiple gradient updates per rollout batch. Use `token` for standard DeepSeekMath GRPO; switch to `sequence` (`GSPO`) when long completions show noisy gradient norms.

Typical: `token` for standard GRPO/DAPO; `sequence` (`GSPO`) for lower-variance updates on long completions.
Source: Zheng et al., *Group Sequence Policy Optimization (GSPO)* (2025), [arXiv:2507.18071](https://arxiv.org/abs/2507.18071).

#### token

Compute the update's importance ratio at individual token positions. This preserves local differences but can create highly variable weights across a long answer. Keep generation and normalization settings fixed in a comparison.

#### sequence

Aggregate token log-ratios into a sequence-level ratio, as in GSPO-style weighting. This changes the surrogate objective rather than merely averaging displayed metrics. Check the selected loss's requirements before using it.

### atelier.reward_weights
This comma-separated list of floats ($w_1, w_2, \dots, w_K$) scales each selected verifier in `rewards` before summing them into the total rollout reward $R(x, y)$.

When you enable multiple reward functions in `rewards`; for example, `accuracy` (task correctness) plus `format` (`<think>...</think><answer>...</answer>` tag compliance) plus `repetition` (n-gram penalty); the trainer computes the composite reward for each rollout $y_i$ as a weighted linear combination:

$$R(x, y_i) = \sum_{k=1}^{K} w_k \, r_k(x, y_i)$$

Here $w_k$ is the $k$-th entry in `reward_weights` (listed in the same order as `rewards`) and $r_k(x, y_i)$ is the $k$-th verifier's score. If you weight a soft formatting reward ($w_{\text{format}} = 1.0$) equally with a hard math accuracy reward ($w_{\text{accuracy}} = 1.0$), the policy quickly learns to collect easy format points with empty `<think>ok</think>` tags while ignoring the hard math problem! Task correctness must dominate. Set the primary correctness verifier weight to $1.0$ or $2.0$ and keep auxiliary format, length, and repetition weights between $0.1$ and $0.25$ so shaping rewards break ties without overshadowing the true answer.

Typical: `1.0, 0.2` (giving $5\times$ weight to task accuracy over auxiliary format or length shaping).
Source: Shao et al., *DeepSeekMath & Multi-Reward Verifier Shaping* (2024), [arXiv:2402.03300](https://arxiv.org/abs/2402.03300).

### atelier.reward_file
This optional path points to a local Python script defining custom `reward_*` verifier functions (`def reward_fn(completions, prompts, **kwargs) -> list[float]`) for RL training.

Built-in verifiers (`accuracy`, `numeric`, `format`, `score_regex`, `score_meter`) cover math, classification, pattern matching, and poetic scansion out of the box. When your task requires domain-specific verification; such as checking whether generated SQL parses, whether a JSON payload satisfies custom business rules, or scoring chemical SMILES strings; point `reward_file` at a local `.py` file exporting your function. Custom verifiers run in isolated sandboxes (`Pydantic Monty` or local worker) on each rollout batch.

Typical: Leave blank to use built-in verifiers in `rewards`; point to a local `.py` file for custom domain verifiers.
Source: Pydantic Contributors, *Monty Sandboxed Python Interpreter* (2025), [Pydantic Monty repository](https://github.com/pydantic/monty).

### atelier.klpo_route
In `KLPO` (KL-Regularized Policy Optimization), this selector chooses whether the closed-form optimal policy targets `token`-level logit tilted distributions or `sequence`-level path weights.

KL-Regularized Policy Optimization (`KLPO`) exploits the analytical solution of the KL-constrained reward maximization problem $\pi^*(y \mid x) \propto \pi_{\text{ref}}(y \mid x) \exp(R(x, y) / \beta)$; under the `token` route, KLPO updates next-token logits at each step along the trajectory using a local partition-function estimator (`klpo_estimator` = `mc`, `topk`, `binary`, or `full`). Under the `sequence` route, KLPO treats each sampled rollout $y_i$ as a complete trajectory and matches the empirical sequence log-ratios across the sampled group of size $G$. Token routing shapes step-by-step decisions; sequence routing matches whole-completion returns without per-step partition overhead. Start with `sequence` for fast group-rollout runs or `token` with `topk` when shaping local token transitions.

$$\pi^*(y \mid x) = \frac{1}{Z(x)} \pi_{\text{ref}}(y \mid x) \exp\!\left(\frac{R(x, y)}{\beta}\right)$$

Here $Z(x)$ is the partition normalizer, $R(x, y)$ is the verifier reward, and $\beta$ is the KL temperature (`kl_beta`). Sequence routing matches this exact distribution across the $G$ sampled completions in each rollout group, whereas token routing pushes the credit assignment down to individual reasoning tokens.

Typical: `sequence` for fast trajectory-level KL matching; `token` (paired with `topk` or `mc`) for per-token logit tilting.
Source: Rafailov et al., *Direct Preference Optimization & KL-Constrained Optimal Policies* (2023), [arXiv:2305.18290](https://arxiv.org/abs/2305.18290).

#### token

Apply the trainer's token-level route to the sampled prefixes. Use it with a checked KL estimator; it is not the same choice as tokenization or answer masking.

#### sequence

Use the trainer's sequence route to aggregate the answer-level update. Compare generated lengths and reward spread with the token route because the weighting unit has changed.

### atelier.klpo_estimator
When `klpo_route = token`, this selector chooses how `KLPO` estimates the intractable vocabulary partition function $Z(x, y_{<t}) = \sum_{v \in V} \pi_{\text{ref}}(v \mid x, y_{<t}) \exp(Q(v) / \beta)$.

At each token position $t$, normalizing the KL-tilted target policy over a 151,936-token vocabulary (`Qwen3`) requires estimating the log-partition function $\log Z_t$:

$$Z_t = \mathbb{E}_{v \sim \pi_{\text{ref}}(\cdot \mid x, y_{<t})}\!\left[\exp\!\left(\frac{A_t(v)}{\beta}\right)\right]$$

Here $Z_t$ is the local normalizer and $A_t(v)$ is the token advantage under inverse temperature $\beta$. Choosing `mc` approximates $Z_t$ via Monte Carlo importance sampling over `klpo_mc_samples` draws from $\pi_{\text{ref}}$; `topk` sums exactly over the top-$K$ highest-probability reference tokens (`klpo_top_k`, which typically cover $>99\%$ of probability mass) and estimates the tail; `binary` reduces the vocabulary at position $t$ to the two-element partition $\{\text{sampled token } y_t, \, \text{all other tokens}\}$; and `full` sums across all $V$ logits directly when $V$ is small. Use `topk` (`klpo_top_k = 64`) or `binary` for low-variance estimates on large-vocabulary small models. On `Qwen3-0.6B` ($V = 151,936$), `topk` with $K = 64$ captures over $99.5\%$ of the reference next-token distribution at less than $0.1\%$ of the compute cost of a full-vocabulary sum.

Typical: `topk` (with `klpo_top_k = 64`) or `binary` for low-variance partition estimation.
Source: Azar et al., *A General Theoretical Paradigm to Understand Learning from Human Preferences* (2023), [arXiv:2310.12036](https://arxiv.org/abs/2310.12036).

#### mc

Estimate using Monte Carlo draws at each visited prefix. More draws reduce sampling noise at extra cost; fix the seed for a controlled comparison.

#### topk

Keep an explicit head of likely tokens and pool the tail probability. A larger head costs more but discards less detail. It remains an approximation to the full distribution.

#### binary

Use the trainer's binary probability partition. This is a coarse, cheaper view of distribution change, not an exact vocabulary-wide KL measurement.

#### full

Read the full vocabulary distribution at visited prefixes. This avoids the sampling or head approximation, at higher memory and arithmetic cost; it still measures only the prefixes actually visited.

### atelier.klpo_mc_samples
When `klpo_estimator = mc`, this integer sets the number of Monte Carlo token draws $M$ sampled from $\pi_{\text{ref}}$ at each position to estimate the local partition function $Z_t$.

Because these draws sample directly from the already-computed reference logit vector $z_{\text{ref}} \in \mathbb{R}^{V}$ rather than running extra transformer forward passes, increasing $M$ from $8$ to $32$ reduces Monte Carlo estimator variance at minimal compute cost.

Typical: `16`–`32` samples when `klpo_estimator` is set to `mc`.
Source: Azar et al., *General Preference Optimization & Partition Estimation* (2023), [arXiv:2310.12036](https://arxiv.org/abs/2310.12036).

### atelier.klpo_top_k
When `klpo_estimator = topk`, this integer $K$ sets how many top reference-probability tokens are summed exactly when computing the local partition function $Z_t$.

In peaked language model distributions, the top $K = 32$ to $64$ tokens under $\pi_{\text{ref}}(\cdot \mid x, y_{<t})$ capture $>99\%$ of total probability mass; summing those $K$ terms deterministically eliminates nearly all Monte Carlo sampling noise without evaluating all $151{,}936$ vocabulary items.

Typical: `32`–`64` tokens when `klpo_estimator` is set to `topk`.
Source: Holtzman et al., *The Curious Case of Neural Text Degeneration* (2019), [arXiv:1904.09751](https://arxiv.org/abs/1904.09751).

### atelier.sft_loss
This selector chooses how supervised cross-entropy is evaluated over the vocabulary logits: standard full-tensor `nll` or memory-saving `chunked_nll` along the token dimension.

In supervised fine-tuning (`SFT`, `DFT`, `CPT`), the final linear head `lm_head` projects hidden states $H \in \mathbb{R}^{(B \cdot L) \times d}$ onto vocabulary logits $Z = H W_{\text{head}}^\top \in \mathbb{R}^{(B \cdot L) \times V}$ to compute negative log-likelihood:

$$\mathcal{L}_{\text{NLL}}(\theta) = -\frac{1}{|\mathcal{T}|} \sum_{t \in \mathcal{T}} \log \frac{\exp(z_{t, y_t})}{\sum_{v=1}^{V} \exp(z_{t, v})}$$

Here $\mathcal{T}$ is the set of unmasked target positions ($y_t \neq -100$), $z_{t, v}$ is the logit for token $v$ at position $t$, and $V$ is vocabulary size. On small models with huge vocabularies (`Qwen3-0.6B` has $d = 1024$ but $V = 151{,}936$!), materializing the full float32 logit tensor $Z$ and its backward gradient $\nabla_Z \mathcal{L}$ at $B = 2, L = 2048$ allocates $2 \times 4096 \times 151{,}936 \times 4 \approx 4.98\text{ GB}$; more than twice the size of the entire model! Choosing `chunked_nll` slices the sequence into chunks of `chunk_size` tokens and computes `lm_head` + log-softmax one slice at a time, producing the exact same loss and gradients in $<350\text{ MB}$ of logit RAM. Chunking cures vocabulary OOMs.

Typical: `nll` for short sequences ($L \le 512$); `chunked_nll` whenever $L \ge 1024$ or on 128k–152k vocabulary models.
Source: PyTorch Contributors, *Memory-Efficient Cross-Entropy & Activation Checkpointing* (2024), [PyTorch checkpointing documentation](https://docs.pytorch.org/docs/stable/checkpoint.html).

#### nll

Score the target tokens with ordinary negative log-likelihood. This is the standard supervised objective, subject to the selected target mask. Inspect the number of unmasked tokens before comparing losses.

#### chunked_nll

Compute the same output-head negative log-likelihood in chunks. Use it to reduce the peak vocabulary-score allocation on long examples; compare numerical loss on a short batch before measuring memory savings.

### atelier.judge
In `Online DPO` and `XPO`, this field selects the judge model or rule-based scorer that ranks pairs of on-policy completions $(y_1, y_2)$ into $(y_w, y_l)$ on each step.

Unlike offline `DPO`, which trains on a static dataset of pre-recorded $(y_w, y_l)$ pairs (which quickly goes off-policy as $\pi_\theta$ moves), `Online DPO` (`Guo et al., 2024`) and `XPO` (`Xie et al., 2024`) sample fresh completions $y_1, y_2 \sim \pi_\theta(\cdot \mid x)$ on every step and ask a `judge` to decide which completion is better ($y_w \succ y_l$). You can point `judge` at a local reward model checkpoint trained in ATELIER (`method = reward`), a second instruction checkpoint, or leave it blank to score completions using your selected verifiable `rewards` functions (`accuracy`, `format`, `length`, `repetition`). Using verifiable `rewards` as the judge turns Online DPO into a critic-free, reward-hack-resistant online preference loop with zero extra model memory. Verifiable judges cost zero RAM. When you point `judge` at a neural reward checkpoint (`method = reward`), ATELIER loads the judge in evaluation mode and scores each pair $(y_1, y_2)$ in a single batched forward pass before computing the online DPO log-ratio update.

Typical: Leave blank to rank completions with your selected `rewards` verifiers, or enter a local reward-model checkpoint path.
Source: Guo et al., *Direct Language Model Alignment from Online AI Feedback (Online DPO)* (2024), [arXiv:2402.04792](https://arxiv.org/abs/2402.04792).

### atelier.ppo_eps
In `PPO`, this clipping epsilon $\varepsilon_{\text{PPO}}$ bounds both the policy probability ratio $\rho_t(\theta) \in [1 - \varepsilon, 1 + \varepsilon]$ and the value-head regression step.

Proximal Policy Optimization (`Schulman et al., 2017`) takes multiple epoch updates over a rollout buffer by clipping the importance ratio $\rho_t(\theta) = \frac{\pi_\theta(y_t \mid s_t)}{\pi_{\theta_{\text{old}}}(y_t \mid s_t)}$ to the interval $[1 - \varepsilon_{\text{PPO}}, 1 + \varepsilon_{\text{PPO}}]$:

$$\mathcal{L}_{\text{PPO}}(\theta) = -\mathbb{E}_t\!\left[\min\!\Bigl(\rho_t(\theta) \hat{A}_t, \; \operatorname{clip}\bigl(\rho_t(\theta), \, 1 - \varepsilon_{\text{PPO}}, \, 1 + \varepsilon_{\text{PPO}}\bigr) \hat{A}_t\Bigr)\right]$$

Here $\varepsilon_{\text{PPO}}$ is `ppo_eps` and $\hat{A}_t$ is the advantage estimated against the learned value head $V_\phi(s_t)$. If $\varepsilon_{\text{PPO}}$ is too wide ($> 0.3$), reusing rollouts across multiple sub-steps pushes $\pi_\theta$ outside the region where $\pi_{\theta_{\text{old}}}$ is a valid importance sampler, causing KL spikes and policy collapse. If $\varepsilon_{\text{PPO}}$ is too narrow ($< 0.05$), nearly every token clips on the first pass and learning stalls. Keep `ppo_eps = 0.2` for standard PPO runs, or tighten to `0.1` when fine-tuning small 0.6B–1.7B models that shift logits rapidly.

Typical: `0.2` for standard PPO trust-region updates; `0.1` if KL divergence spikes early.
Source: Schulman et al., *Proximal Policy Optimization Algorithms* (2017), [arXiv:1707.06347](https://arxiv.org/abs/1707.06347).

### atelier.center_rewards
When enabled in `Reward` model training (`method = reward`), ATELIER adds a small squared penalty $\eta_{\text{center}} (r_\theta(x, y_w) + r_\theta(x, y_l))^2$ to keep scalar reward outputs centered near zero.

A Bradley-Terry reward model (`Ouyang et al., 2022`) optimizes only the difference between chosen and rejected scores, $\mathcal{L}_{\text{BT}} = -\log \sigma(r_\theta(x, y_w) - r_\theta(x, y_l))$. Because $\mathcal{L}_{\text{BT}}$ is shift-invariant; adding $+100$ to both $r_\theta(x, y_w)$ and $r_\theta(x, y_l)$ leaves their difference unchanged; unregularized reward heads often drift to large positive or negative offsets over training, which later destabilizes `PPO` value heads and `RLOO` baselines. Enabling `center_rewards` adds a zero-mean anchor penalty so chosen scores settle cleanly above $0$ and rejected scores settle below $0$ without sacrificing ranking accuracy. Centered scores stabilize downstream RL.

$$\mathcal{L}_{\text{Reward}}(\theta) = -\log \sigma\!\left(r_\theta(x, y_w) - r_\theta(x, y_l)\right) + \eta_{\text{center}}\left(r_\theta(x, y_w) + r_\theta(x, y_l)\right)^2$$

Here $r_\theta(x, y)$ is the scalar reward head output for prompt $x$ and completion $y$, and $\eta_{\text{center}} \approx 0.01$ is the centering penalty weight. Without this quadratic anchor, drifting reward baselines force downstream `PPO` and `GRPO` runs to waste early steps recalibrating value and advantage scales.

Typical: Enabled (`True`) whenever training a scalar `reward` model intended for downstream PPO, RLOO, or Online DPO.
Source: Hugging Face TRL Contributors, *TRL RewardTrainer & Center Rewards Regularization* (2024), [TRL RewardTrainer documentation](https://huggingface.co/docs/trl/main/en/reward_trainer).

### atelier.step_separator
In Process Reward Model training (`method = prm`), this string delimiter (`\n\n` or `\n`) defines the boundary between consecutive reasoning steps where step-level labels are scored.

Whereas an outcome reward model (`reward`) emits a single scalar at the final `<eos>` token, a Process Reward Model (`Lightman et al., 2023`; `Wang et al., 2024`) scores the correctness of every intermediate deduction step $s_1, s_2, \dots, s_K$ inside a solution trace; when the dataset supplies a multi-step string alongside an array of step labels, `PRMTrainer` locates the token index at the end of each `step_separator` (`\n\n`) and computes token-level cross-entropy on those boundary positions.

Typical: `\n\n` (double newline) or `\n` matching the step delimiter in your PRM dataset.
Source: Hugging Face TRL Contributors, *TRL PRMTrainer Step Separator Reference* (2024), [TRL PRMTrainer documentation](https://huggingface.co/docs/trl/main/en/prm_trainer).

### atelier.max_steps
This integer sets the exact number of optimizer parameter updates (`step = 1 ... max_steps`) the training run executes before stopping ($0$ defers to `epochs`).

One optimizer step (`1 step`) processes `batch_size * grad_accum` training examples; not a single dataset row! When both `max_steps > 0` and `epochs > 0` are set, `max_steps` is the hard stop ceiling and determines the exact horizon $T$ used by learning-rate decay schedules (`cosine`, `linear`, `wsd`). On a 500-row SFT dataset with `batch_size = 2` and `grad_accum = 4` ($8$ examples per step), one full pass over the dataset is $\lceil 500 / 8 \rceil = 63$ steps. On our M1 Max (`BENCHMARKS.md`), 50 steps of MLX LoRA SFT on `Qwen3-0.6B` finish in ~10 seconds; 100–300 steps are typically enough to adapt a 0.6B–1.7B model to a new task or style without overfitting. Set an explicit `max_steps` (`50`–`300`) when comparing optimizers or hyperparameters so every run executes the exact same number of gradient updates. Setting `max_steps = 0` disables the fixed step ceiling so `epochs` controls the total run duration instead.

Typical: `50`–`100` steps for fast ablations; `200`–`500` steps for full LoRA task adaptation (or `0` to train by `epochs`).
Source: von Werra et al., *TRL TrainingArguments & Step Horizon* (2024), [TRL trainer documentation](https://huggingface.co/docs/trl/main/en/index).

### atelier.epochs
This number sets how many full passes over the training split the trainer runs when `max_steps` is set to $0$.

Given $N$ loaded training examples and an effective batch size $B_{\text{eff}} = \text{batch\_size} \times \text{grad\_accum}$, running for $E$ epochs executes $T = E \times \lceil N / B_{\text{eff}} \rceil$ optimizer updates; on instruction SFT datasets, $1$ to $3$ epochs is the standard ceiling: by epoch 4, even a small 0.6B model begins memorizing exact prompt continuations and losing zero-shot reasoning diversity. On preference datasets (`DPO`, `ORPO`, `CPO`, `KTO`), $1$ epoch is almost always best because a second pass over the same $(y_w, y_l)$ pairs over-saturates the log-ratio margin and degrades calibration. Note that if `max_steps` is set to a positive integer (such as the default `60`), the trainer stops at `max_steps`; set `max_steps = 0` whenever you want `epochs` to govern the run length. On small domain-adaptation corpora ($200$–$1,000$ rows), watch the held-out validation curve (`eval = holdout`): the moment validation loss flattens while training loss keeps dropping, further epochs are fitting surface phrasing rather than task structure. One to two clean epochs beat five memorized passes.

Typical: `1`–`3` epochs for SFT/DFT; `1` epoch for DPO, ORPO, CPO, and KTO (with `max_steps = 0`).
Source: Rafailov et al., *Direct Preference Optimization Epoch Guidelines* (2023), [arXiv:2305.18290](https://arxiv.org/abs/2305.18290).

### atelier.batch_size
Per-device `batch_size` ($B_{\text{micro}}$) sets how many sequences are packed into a single forward and backward pass in unified memory before gradients are accumulated.

During a training pass, model weights and optimizer states have a fixed byte size, whereas intermediate layer activations scale linearly with $B_{\text{micro}} \times L$ (and attention score matrices scale with $B_{\text{micro}} \times H \times L^2$ under eager attention). Doubling `batch_size` from $2$ to $4$ doubles activation RAM! Meanwhile, changing `batch_size` while keeping $B_{\text{eff}} = B_{\text{micro}} \times k_{\text{accum}}$ constant via `grad_accum` ($k_{\text{accum}}$) does not change the mathematical gradient update at all; it only trades peak unified memory against GPU kernel utilization. On an M1 Max (32 GB) or M3 (16 GB), `batch_size = 2` or `4` at $L = 512$–$1024$ saturates Apple Metal cores cleanly; on a 2-core CPU or when $L \ge 2048$, drop `batch_size` to `1` and raise `grad_accum` to `8` or `16` so activations never spill into macOS swap. Keep micro-batches small and accumulate. In our M1 Max benchmarks (`BENCHMARKS.md`), `batch_size = 2` with `grad_accum = 4` ($B_{\text{eff}} = 8$) reaches 380–520 tok/s on `Qwen3-0.6B` while keeping peak Metal memory under 2.4 GB.

Typical: `2`–`4` on Apple Silicon MLX/MPS for $L \le 1024$; `1` (paired with `grad_accum = 8`) for long contexts or CPU runs.
Source: PyTorch Contributors, *Memory Management & Batch Sizing* (2024), [PyTorch checkpointing documentation](https://docs.pytorch.org/docs/stable/checkpoint.html).

### atelier.grad_accum
Gradient accumulation ($k_{\text{accum}}$) sums gradients over $k_{\text{accum}}$ consecutive micro-batches before taking one optimizer step, simulating a larger effective batch size in fixed RAM.

When you set per-step `batch_size` to $B_{\text{micro}}$ and `grad_accum` to $k_{\text{accum}}$, the trainer runs $k_{\text{accum}}$ forward-backward passes sequentially (freeing each micro-batch's intermediate activations as soon as its backward pass finishes) and averages their parameter gradients before calling `optimizer.step()`:

$$B_{\text{eff}} = B_{\text{micro}} \times k_{\text{accum}}, \qquad \bar{g} = \frac{1}{k_{\text{accum}}} \sum_{i=1}^{k_{\text{accum}}} \nabla_\theta \mathcal{L}_i(\theta)$$

Here $B_{\text{eff}}$ is the effective batch size per optimizer update and $\bar{g}$ is the accumulated gradient vector. Because linear layer gradients are additive across examples, $B_{\text{micro}} = 1, k_{\text{accum}} = 8$ produces the exact same gradient $\bar{g}$ as a single micro-batch of $B_{\text{micro}} = 8, k_{\text{accum}} = 1$, while using only $1/8$ of the peak activation memory! Small effective batch sizes ($B_{\text{eff}} = 1$ or $2$) inject high gradient noise that destabilizes DPO margins and cosine schedules. Target $B_{\text{eff}} \in [8, 32]$ by pairing `batch_size = 2` with `grad_accum = 4` or `8`.

Typical: `4`–`8` (giving an effective batch size $B_{\text{eff}} = 8$–$32$ when `batch_size` is `2` or `4`).
Source: von Werra et al., *TRL Gradient Accumulation & Effective Batch Size* (2024), [TRL trainer documentation](https://huggingface.co/docs/trl/main/en/index).

### atelier.max_length
This token cap $L_{\max}$ sets the maximum sequence length (prompt plus completion) passed into the transformer during training; longer rows are handled according to `truncation`.

Sequence length $L_{\max}$ is the single largest lever on training memory and step speed; during backpropagation, the trainer must retain intermediate hidden states at every transformer layer for all $L$ tokens so backward matrix multiplies can compute weight gradients $\nabla_W \mathcal{L} = \nabla_Y \mathcal{L}^\top X$; raising `max_length` from $512$ to $2048$ multiplies activation memory and per-step compute by $4\times$ on linear layers and up to $16\times$ on unchunked attention maps; always inspect the token-length histogram of your dataset in the Data preview before setting `max_length`. If 95% of your training conversations are under 480 tokens, setting `max_length = 512` instead of `2048` makes training $3\times$–$4\times$ faster without losing data. When you genuinely need $L_{\max} \ge 2048$, enable `grad_checkpoint = True` and `sft_loss = chunked_nll` so peak memory stays flat. On a 16 GB Apple Silicon Mac, `max_length = 512` or `1024` allows fast `batch_size = 2`–`4` LoRA training in unified memory, whereas `max_length = 4096` requires `batch_size = 1` and `long_context = True`.

Typical: `512`–`1024` for standard SFT and DPO; `2048`–`4096` (with `grad_checkpoint` and `chunked_nll`) for long-context or tool traces.
Source: PyTorch Contributors, *Activation Memory & Checkpointing* (2024), [PyTorch checkpointing documentation](https://docs.pytorch.org/docs/stable/checkpoint.html).

### atelier.truncation
This policy (`keep_end`, `keep_start`, or `drop`) decides how the data pipeline handles tokenized examples whose length exceeds `max_length`.

When a serialized conversation or preference pair is longer than $L_{\max} = \text{max\_length}$, naive right-truncation (`keep_start`, keeping the first $L_{\max}$ tokens) slices off the end of the sequence; which is where the assistant's final answer, `<|im_end|>` stop token, or `\boxed{}` solution lives! Under `responses_only = True`, slicing off the assistant turn at the end can leave a row with 100% masked prompt tokens ($y_t = -100$ everywhere, producing a zero or `NaN` loss) or teach the model to stop mid-sentence without emitting `<|im_end|>`. Choosing `keep_end` (left-truncation) drops the oldest prefix tokens while preserving the most recent user turn and the complete assistant response intact. Choosing `drop` filters out any example longer than `max_length` before training begins so the model never sees a cut sequence. Prefer `keep_end` or `drop` for instruction and reasoning runs. In ATELIER's dataset preview table, each row displays its exact token count alongside `max_length` so you can see immediately how many examples would be clipped or dropped before starting the run.

Typical: `keep_end` or `drop` for multi-turn chat and reasoning so assistant answers and stop tokens are never cut off.
Source: von Werra et al., *TRL Tokenization & Truncation Modes* (2024), [TRL trainer documentation](https://huggingface.co/docs/trl/main/en/index).

#### keep_end

Retain the end of an over-length sequence, cutting token-aligned fields together. This can preserve target answer tokens while discarding the question or system instruction that gives them meaning. Inspect the resulting target mask and context.

#### keep_start

Retain the opening portion of an over-length sequence. This can preserve instructions while cutting target answers or closing markers. Check that admitted answer targets survive, especially for answer-only SFT.

#### drop

Remove a whole row when a model-input sequence exceeds the limit. For a preference example, remove the entire pair. This preserves the integrity of retained examples but changes dataset coverage and size; inspect the reported losses and outlier content.

### atelier.group_by_length
When enabled (`packing = False`), the batch sampler groups examples of similar token length into the same minibatch to minimize `<pad>` tokens within each step.

Without length bucketing, a random minibatch of 4 examples with lengths $[980, 110, 85, 140]$ pads all four rows to $980$ tokens ($66\%$ wasted padding compute); enabling `group_by_length` sorts a window of examples by length before forming minibatches so long examples batch with long examples and short examples batch with short examples, cutting padding waste by 40–60% without concatenating unrelated documents across `<eos>` boundaries like `packing` does.

Typical: Enabled (`True`) whenever `packing` is off and `batch_size` is $2$ or larger.
Source: von Werra et al., *TRL Length-Grouped Sampling* (2024), [TRL trainer documentation](https://huggingface.co/docs/trl/main/en/index).

### atelier.learning_rate
Peak learning rate $\eta_{\max}$ sets the step size multiplier applied to optimizer update directions after warmup completes.

Every parameter update scales the preconditioned gradient direction $u_t$ (such as AdamW's $\hat{m}_t / (\sqrt{\hat{v}_t} + \epsilon)$) by the scheduled learning rate $\eta_t \le \eta_{\max}$:

$$\theta_{t+1} = (1 - \eta_t \lambda)\theta_t - \eta_t u_t$$

Here $\eta_t$ peaks at `learning_rate` ($\eta_{\max}$) and $\lambda$ is `weight_decay`. The right order of magnitude for $\eta_{\max}$ depends on two structural choices: whether you are updating low-rank adapters (`lora` / `dora`) versus `full` weights, and whether your loss is supervised (`SFT` / `DFT`) versus contrastive/RL (`DPO` / `ORPO` / `GRPO`). Low-rank adapters need roughly $10\times$ higher learning rates than full dense weights because their update passes through a narrow rank-$r$ bottleneck: use $10^{-4}$ to $3 \times 10^{-4}$ for LoRA SFT, versus $10^{-5}$ to $2 \times 10^{-5}$ for full-weight SFT. Preference and RL methods (`DPO`, `CPO`, `ORPO`, `GRPO`) require another $10\times$–$20\times$ reduction ($5 \times 10^{-6}$ to $2 \times 10^{-5}$ for LoRA, $5 \times 10^{-7}$ to $2 \times 10^{-6}$ for full weights) because large steps on log-probability ratios cause immediate policy collapse. Always scale $\eta_{\max}$ to the method and adapter.

Typical: `2e-4` for LoRA SFT/DFT; `1e-5`–`2e-5` for LoRA DPO/ORPO; `5e-6`–`1e-5` for LoRA GRPO/RLOO.
Source: Loshchilov & Hutter, *Decoupled Weight Decay Regularization (AdamW)* (2017), [arXiv:1711.05101](https://arxiv.org/abs/1711.05101).

### atelier.min_lr
Minimum learning rate ($\eta_{\min}$) sets the lower floor that decay schedules (`cosine`, `linear`, `wsd`, `rex`) approach at the end of training, in the same units as `learning_rate`.

After the warmup phase reaches the peak learning rate $\eta_{\max}$, a decay schedule interpolates the step size $\eta_t$ down toward this lower endpoint $\eta_{\min}$ as normalized decay progress $u_t \in [0, 1]$ advances toward the final step:

$$\eta_t = \eta_{\min} + (\eta_{\max} - \eta_{\min})(1 - u_t) \quad (\text{linear}), \qquad \eta_t = \eta_{\min} + \frac{1}{2}(\eta_{\max} - \eta_{\min})(1 + \cos(\pi u_t)) \quad (\text{cosine})$$

Here $\eta_t$ is the learning rate at step $t$, $\eta_{\min}$ is this `min_lr` control, $\eta_{\max}$ is `learning_rate`, and $u_t = \frac{t - T_{\text{warm}}}{T - T_{\text{warm}}}$ is progress through the post-warmup horizon. Setting $\eta_{\min} = 0.0$ decays the step size all the way toward zero so final steps make tiny settling adjustments; setting $\eta_{\min}$ to $0.1 \times \eta_{\max}$ (for example, `2e-5` when `learning_rate = 2e-4`) follows the standard Chinchilla / Llama pretraining convention (`10%` floor), keeping late-run batches active when training over streaming corpora or multi-stage curricula. Constant and cyclic schedules ignore this floor. Inspect the live schedule preview curve before launching.

Typical: `0.0` for short single-stage SFT/DPO runs; $0.1 \times \eta_{\max}$ (`2e-5` at peak `2e-4`) for longer CPT or multi-stage runs.
Source: Loshchilov & Hutter, *SGDR: Stochastic Gradient Descent with Warm Restarts & Cosine Decay* (2016), [Transformers schedules reference](https://huggingface.co/docs/transformers/main/en/main_classes/optimizer_schedules).

### atelier.optimizer
This selector picks the optimization algorithm that converts raw parameter gradients $g_t = \nabla_\theta \mathcal{L}(\theta_t)$ into weight updates across 133 PyTorch and 16 MLX optimizers.

Modern deep-learning optimizers differ in how they precondition gradients and how much state memory they allocate per trainable parameter. Standard `AdamW` (`Loshchilov & Hutter, 2017`) tracks two fp32 buffers per parameter; first moment $m_t$ (momentum) and second moment $v_t$ (per-coordinate RMS variance); requiring $8$ bytes of state per parameter. On Apple Silicon MLX, `mlx:adamw` and `mlx:muon` run directly in unified Metal memory. On PyTorch (`MPS` and `CPU`), ATELIER exposes 133 algorithms (`bistro/optimizers.py`): quantized-state `CPUBlockwiseQuantizedAdamW` (`8-bit` and `4-bit` dynamic blockwise quantiles, cutting optimizer RAM by 50–75%), sparse-gradient `CPUMicroAdam` (storing only top-$1\%$ gradient coordinates in a ring buffer), second-order diagonal Hessian `CPUSophiaG`, sign-momentum `Lion` (1 state buffer, 4 bytes/param), orthogonalized matrix-momentum `Muon` and `SOAP`/`CPUCOSMOS`, low-rank gradient projection `GaLore`, and parameter-free `Prodigy` / `DAdaptAdam`. Use the Optimizer Arena preview to compare trajectory behavior before switching away from `AdamW`. Start with `AdamW` or `Muon`. When training on CPU or tight unified memory, `CPUBlockwiseQuantizedAdamW` (`8-bit`) and `Lion` deliver near-identical validation loss to fp32 `AdamW` at half the optimizer state footprint.

Typical: `AdamW (Default)` (`mlx:adamw` on MLX) as the gold-standard baseline; `Muon`, `AdEMAMix`, or `8-bit AdamW` when tuning convergence or state memory.
Source: Loshchilov & Hutter, *Decoupled Weight Decay Regularization* (2017), [arXiv:1711.05101](https://arxiv.org/abs/1711.05101).

#### a2grad

Adaptive accelerated stochastic gradient descent with three averaging variants.

Its beta and rho control the adaptive/averaging construction, not the two Adam moments. The three variants share a name but change the update statistics. Compare a selected variant at its own rate scale, especially on a short run where averaging has little history.

Its installed constructor defaults include beta = 10.0; rho = 0.5. Source: installed `pytorch_optimizer/optimizer/a2grad.py`; [pytorch-optimizer reference](https://pytorch-optimizers.readthedocs.io/en/latest/optimizer/).

#### accsgd

Accelerated SGD with coupled short and long steps.

The short and long iterate histories combine an immediate response with a more persistent direction. This is an acceleration construction, not ordinary SGD with a bigger learning rate. Keep its averaging coefficients fixed while first checking whether the chosen rate gives stable held-out progress.

Its installed constructor defaults include weight_decay = 0.0. Source: installed `pytorch_optimizer/optimizer/sgd.py`; [pytorch-optimizer reference](https://pytorch-optimizers.readthedocs.io/en/latest/optimizer/).

#### adabelief

Adaptive updates based on gradient prediction error.

The second statistic measures how surprising the current gradient is relative to its momentum prediction. A consistent direction and an erratic direction can therefore receive different scaling even at similar raw magnitude. Its epsilon and decay convention matter; carrying an Adam rate across is a comparison point, not an equivalence.

Its installed constructor defaults include betas = (0.9, 0.999); weight_decay = 0.0; eps = 1e-16. Source: installed `pytorch_optimizer/optimizer/adabelief.py`; [pytorch-optimizer reference](https://pytorch-optimizers.readthedocs.io/en/latest/optimizer/).

#### adabound

Adam updates with learning rate bounds that converge to SGD.

Bounds gradually restrict the coordinate-specific adaptive rates toward a final SGD-like scale. The final rate and bound-transition controls determine when that happens. A run too short to reach the transition mainly tests the early adaptive regime; inspect the whole resolved schedule before attributing a result to the late regime.

Its installed constructor defaults include betas = (0.9, 0.999); weight_decay = 0.0; eps = 1e-08. Source: installed `pytorch_optimizer/optimizer/adabound.py`; [pytorch-optimizer reference](https://pytorch-optimizers.readthedocs.io/en/latest/optimizer/).

#### adadelta

Adaptive updates based on accumulated squared gradients and updates.

Two running squared-magnitude statistics relate recent updates to recent gradients. Rho controls their memory and epsilon stabilizes their ratio. This differs from accumulating all history as AdaGrad does. Check the framework-specific learning-rate convention and compare stable progress before changing several averaging constants.

Its installed constructor defaults include rho = 0.9; weight_decay = 0.0; eps = 1e-06. Source: installed `pytorch_optimizer/optimizer/adadelta.py`; [pytorch-optimizer reference](https://pytorch-optimizers.readthedocs.io/en/latest/optimizer/). On MLX this name selects its own implementation; its inspected defaults include rho = 0.9; eps = 1e-06. These do not inherit the torch constructor's defaults. Source: [MLX optimizer reference](https://ml-explore.github.io/mlx/build/html/python/optimizers.html).

#### adafactor

Factored adaptive updates with the BigVision AdaFactor variant. Factoring stores smaller row/column statistics instead of an independent full-size second-moment table.

That saves persistent state by approximating how gradient magnitudes vary; it does not shrink the base model or the activation graph.

The relative_step option can calculate a time-dependent internal rate, and scale_parameter can multiply it by the parameter's root-mean-square size. An external learning-rate curve may therefore not be the whole effective rate. Inspect those flags when reproducing an absolute-rate experiment; factorization and rate adaptation are separate choices.

Its installed constructor defaults include betas = (0.9, 0.999); decay_rate = -0.8; weight_decay = 0.0. Source: installed `pytorch_optimizer/optimizer/adafactor.py`; [pytorch-optimizer reference](https://pytorch-optimizers.readthedocs.io/en/latest/optimizer/). On MLX this name selects its own implementation; its inspected defaults include eps = [1e-30, 0.001]; clip_threshold = 1.0; decay_rate = -0.8. These do not inherit the torch constructor's defaults. Source: [MLX optimizer reference](https://ml-explore.github.io/mlx/build/html/python/optimizers.html).

#### adagc

Adam with adaptive gradient clipping for stable training.

Its internal adaptive clipping uses a running gradient-scale criterion rather than simply reusing the page's one global norm threshold. Enabling both introduces two clipping mechanisms. Check which one actually activates and keep the plain Adam baseline so a change in clipping is not mistaken for a different model capacity.

Its installed constructor defaults include betas = (0.9, 0.999); beta = 0.98; weight_decay = 0.1. Source: installed `pytorch_optimizer/optimizer/adagc.py`; [pytorch-optimizer reference](https://pytorch-optimizers.readthedocs.io/en/latest/optimizer/).

#### adago

Orthogonal momentum updates with AdaGrad step size adaptation. The matrix transformation reshapes the update directions so one large singular direction does not dominate in the same way.

It costs extra matrix operations and needs suitable tensor shapes. Orthogonalizing an update is different from forcing the model's weight matrix to be orthogonal.

Use the matrix-update group for suitable hidden weights and the AdamW group for embeddings, biases or gains, as its constructor documents. Flattening a higher-dimensional tensor into a matrix is an implementation choice that affects the update geometry. A single optimizer label does not automatically establish the intended parameter grouping.

Its installed constructor defaults include momentum = 0.95; weight_decay = 0.0; eps = 0.0005. Source: installed `optimizer/muon/adago.py`; [pytorch-optimizer reference](https://pytorch-optimizers.readthedocs.io/en/latest/optimizer/).

#### adagrad

Accumulate squared gradients to reduce the step size along frequently updated coordinates. This gives rarely updated parameters relatively larger steps, but the accumulated denominator can grow until learning becomes slow. MLX constructs this optimizer directly with the chosen learning rate and its documented defaults. Source: [MLX optimizer reference](https://ml-explore.github.io/mlx/build/html/python/optimizers.html). On MLX this name selects its own implementation; its inspected defaults include eps = 1e-08. These do not inherit the torch constructor's defaults. Source: [MLX optimizer reference](https://ml-explore.github.io/mlx/build/html/python/optimizers.html).

#### adahessian

Adaptive second-order updates using Hutchinson Hessian estimates. Curvature describes how the gradient changes as parameters move.

Estimating it requires more information than an ordinary first-order gradient, with extra work and assumptions. Its estimate can be noisy, so the required refresh procedure matters as much as the optimizer name.

The installed class requests backward(create_graph=True) for its own estimator, or explicitly supplied Hessian estimates at step time. Ordinary backward does not provide that graph. A successful constructor is insufficient: the training protocol must supply the required curvature information before this is an admitted experiment.

Its installed constructor defaults include betas = (0.9, 0.999); weight_decay = 0.0; eps = 1e-16. This method needs Hessian information; the ordinary first-order trainer loop does not establish that requirement is satisfied. Source: installed `pytorch_optimizer/optimizer/adahessian.py`; [pytorch-optimizer reference](https://pytorch-optimizers.readthedocs.io/en/latest/optimizer/).

#### adai

SGD with gradient dependent momentum and optional stable weight decay. Momentum is a running history of gradients that smooths or combines directions across updates.

It is stored numerical state, not physical momentum. Longer history can reduce short-term noise and respond more slowly when the useful direction changes.

Its gradient-dependent momentum changes how strongly history influences each coordinate. This can make the response different from a fixed-momentum SGD run even with the same nominal rate. Inspect the two beta controls in the constructor; they do not have the same interpretation as Adam's standard first/second moments.

Its installed constructor defaults include betas = (0.1, 0.99); weight_decay = 0.0; eps = 0.001. Source: installed `pytorch_optimizer/optimizer/adai.py`; [pytorch-optimizer reference](https://pytorch-optimizers.readthedocs.io/en/latest/optimizer/).

#### adalite

Adaptive updates with factored moments and tensor wise trust ratios. Factoring stores smaller row/column statistics instead of an independent full-size second-moment table.

That saves persistent state by approximating how gradient magnitudes vary; it does not shrink the base model or the activation graph.

A trust ratio compares a tensor's scale with its proposed update scale. Factored moments save state, while tensor-wise scaling changes how differently sized layers move. Check both ingredients when comparing with Adam; state savings alone do not establish equivalent step sizes or equal memory for temporary operations.

Its installed constructor defaults include betas = (0.9, 0.999); weight_decay = 0.01. Source: installed `pytorch_optimizer/optimizer/adalite.py`; [pytorch-optimizer reference](https://pytorch-optimizers.readthedocs.io/en/latest/optimizer/).

#### adalomo

Factored adaptive updates fused into backward. Factoring stores smaller row/column statistics instead of an independent full-size second-moment table. That saves persistent state by approximating how gradient magnitudes vary; it does not shrink the base model or the activation graph.

The optimizer expects the model and performs its update through a fused backward procedure. This avoids retaining all gradients for a later ordinary optimizer step. It requires a matching trainer protocol, so selecting its name in a generic first-order loop does not by itself enable the intended memory-saving procedure.

Its installed constructor defaults include weight_decay = 0.0; decay_rate = -0.8. Its fused-backward protocol needs trainer integration; constructing the optimizer alone is insufficient. Source: installed `pytorch_optimizer/optimizer/lomo.py`; [pytorch-optimizer reference](https://pytorch-optimizers.readthedocs.io/en/latest/optimizer/).

#### adam

Implements Adam algorithm. A running gradient-magnitude estimate gives different coordinates different effective step sizes.

The stabilizing epsilon prevents division by a very small scale. These statistics add state for the learned parameters and do not remove the need to choose a useful global rate.

The first average smooths gradient direction and the second tracks squared gradient magnitude. Betas control the two memories; bias correction compensates for their zero initialization when enabled. Distinguish Adam's coupled weight penalty from AdamW's separate shrinkage. MLX's inspected bias-correction default differs from torch, so compare resolved settings.

Its installed constructor defaults include betas = (0.9, 0.999); eps = 1e-08; weight_decay = 0. Source: installed `torch/optim/adam.py`; [pytorch-optimizer reference](https://pytorch-optimizers.readthedocs.io/en/latest/optimizer/). On MLX this name selects its own implementation; its inspected defaults include betas = [0.9, 0.999]; eps = 1e-08; bias_correction = False. These do not inherit the torch constructor's defaults. Source: [MLX optimizer reference](https://ml-explore.github.io/mlx/build/html/python/optimizers.html).

#### adamax

Adam with an exponentially weighted infinity norm denominator. A running gradient-magnitude estimate gives different coordinates different effective step sizes.

The stabilizing epsilon prevents division by a very small scale. These statistics add state for the learned parameters and do not remove the need to choose a useful global rate.

The denominator tracks an exponentially weighted maximum absolute gradient, an infinity-norm construction, instead of the square-root second moment used by Adam. That changes how a recent large coordinate affects future steps. Keep its own defaults and retune rate rather than assuming identical behaviour from the shared beta names.

Its installed constructor defaults include betas = (0.9, 0.999); weight_decay = 0.0; eps = 1e-08. Source: installed `pytorch_optimizer/optimizer/adamax.py`; [pytorch-optimizer reference](https://pytorch-optimizers.readthedocs.io/en/latest/optimizer/). On MLX this name selects its own implementation; its inspected defaults include betas = [0.9, 0.999]; eps = 1e-08. These do not inherit the torch constructor's defaults. Source: [MLX optimizer reference](https://ml-explore.github.io/mlx/build/html/python/optimizers.html).

#### adamc

Adam with weight decay scaled by the learning rate in normalization layers.

The documented normalized parameter-group flag identifies normalization layers whose weight decay uses the method's adjusted rule. LayerNorm and ordinary projection matrices need not belong to the same group. Check actual grouping; choosing the class name alone does not infer every architecture-specific normalization parameter.

Its installed constructor defaults include betas = (0.9, 0.999); weight_decay = 0.0; eps = 1e-08. Source: installed `pytorch_optimizer/optimizer/adamc.py`; [pytorch-optimizer reference](https://pytorch-optimizers.readthedocs.io/en/latest/optimizer/).

#### adamg

Parameter free adaptive updates with gradient dependent scaling.

The extra averaging/scaling coefficients implement its adaptive global step construction. Parameter-free is a claim about that construction, not absence of constructor settings or independence from data scale. Compare the resolved effective update and stability; its three beta values should not be read as ordinary Adam's two-value pair.

Its installed constructor defaults include betas = (0.95, 0.999, 0.95); weight_decay = 0.0; eps = 1e-08. Source: installed `pytorch_optimizer/optimizer/adamg.py`; [pytorch-optimizer reference](https://pytorch-optimizers.readthedocs.io/en/latest/optimizer/).

#### adammini

Adam with shared second moment estimates within parameter blocks.

Sharing a second-moment estimate within a block saves a full coordinate-wise table, but assumes the chosen block is a useful unit for scaling. The installed constructor includes model-structure assumptions. Check parameter names and attention grouping before expecting the advertised memory pattern on an unfamiliar architecture.

Its installed constructor defaults include betas = (0.9, 0.999); weight_decay = 0.1; eps = 1e-08. Source: installed `pytorch_optimizer/optimizer/adam_mini.py`; [pytorch-optimizer reference](https://pytorch-optimizers.readthedocs.io/en/latest/optimizer/).

#### adamod

Adam with bounds from a moving average of adaptive learning rates.

A running average bounds unusually large adaptive learning rates. It acts on the coordinate scaling produced by the moments, separately from the page's global schedule. The additional averaging coefficient controls how quickly that bound adapts; inspect early updates because the intended bound is most relevant during transients.

Its installed constructor defaults include betas = (0.9, 0.99, 0.9999); weight_decay = 0.0; eps = 1e-08. Source: installed `pytorch_optimizer/optimizer/adamod.py`; [pytorch-optimizer reference](https://pytorch-optimizers.readthedocs.io/en/latest/optimizer/).

#### adamp

Adam with projected updates for scale invariant weights.

For suitable scale-invariant weights, projection removes a radial update component that mainly changes weight norm. It does not force weights onto an orthogonal basis. Projection eligibility and decay rules matter, so inspect admitted tensor shapes and compare with Adam on the same trainable parameters.

Its installed constructor defaults include betas = (0.9, 0.999); weight_decay = 0.0; nesterov = False. Source: installed `pytorch_optimizer/optimizer/adamp.py`; [pytorch-optimizer reference](https://pytorch-optimizers.readthedocs.io/en/latest/optimizer/).

#### adams

Adam with stable weight decay.

The method changes how weight decay is normalized using adaptive statistics. The same decay number can therefore mean a different shrinkage strength than AdamW. Separate a comparison of the optimizer from a comparison of regularization by inspecting resolved decay and held-out performance.

Its installed constructor defaults include betas = (0.9, 0.999); weight_decay = 0.0001; eps = 1e-08. Source: installed `pytorch_optimizer/optimizer/adams.py`; [pytorch-optimizer reference](https://pytorch-optimizers.readthedocs.io/en/latest/optimizer/).

#### adamuon

Adaptive momentum updates with Newton-Schulz matrix orthogonalization. The matrix transformation reshapes the update directions so one large singular direction does not dominate in the same way.

It costs extra matrix operations and needs suitable tensor shapes. Orthogonalizing an update is different from forcing the model's weight matrix to be orthogonal.

The matrix branch combines adaptive momentum with an approximate orthogonalization using Newton–Schulz iteration, a sequence of matrix operations. Other parameter groups need its documented AdamW branch. Check eligible shapes and group flags; extra matrix work can dominate a small adapter update even when its persistent state is modest.

Its installed constructor defaults include betas = (0.9, 0.95); weight_decay = 0.0; eps = 1e-10. Source: installed `optimizer/muon/adamuon.py`; [pytorch-optimizer reference](https://pytorch-optimizers.readthedocs.io/en/latest/optimizer/).

#### adamw

Implements AdamW algorithm, where weight decay does not accumulate in the momentum nor variance. Momentum is a running history of gradients that smooths or combines directions across updates.

It is stored numerical state, not physical momentum. Longer history can reduce short-term noise and respond more slowly when the useful direction changes.

Decay multiplies parameters by a shrinkage factor separately from the moment-based update. This makes its regularization distinct from adding a weight penalty into Adam's gradient. It is a useful transparent baseline; inspect exclusions and parameter-group rates before attributing every difference to the two beta settings.

Its installed constructor defaults include betas = (0.9, 0.999); eps = 1e-08; weight_decay = 0.01. Source: installed `torch/optim/adamw.py`; [pytorch-optimizer reference](https://pytorch-optimizers.readthedocs.io/en/latest/optimizer/). On MLX this name selects its own implementation; its inspected defaults include betas = [0.9, 0.999]; eps = 1e-08; weight_decay = 0.01. These do not inherit the torch constructor's defaults. Source: [MLX optimizer reference](https://ml-explore.github.io/mlx/build/html/python/optimizers.html).

#### adamw_4bit_cpu

The kit's blockwise AdamW stores moment buffers in four-bit codes with block scales. This is more aggressive compression of optimizer state than eight bits, not four-bit model training. Repeated reconstruction can add quantization error; compare stability and actual peak memory with eight-bit and ordinary AdamW. Source: `bistro/optimizers.py`.

#### adamw_8bit_cpu

The kit's blockwise AdamW stores first and second moments as eight-bit codes with block scales, reconstructing them for each update. It reduces persistent moment storage while adding conversion work; gradients and trainable weights are not eight-bit. Compare loss and update time with float-state AdamW. Source: `bistro/optimizers.py`.

#### adamwsn

AdamW with subset norm and subspace momentum scaling. Momentum is a running history of gradients that smooths or combines directions across updates.

It is stored numerical state, not physical momentum. Longer history can reduce short-term noise and respond more slowly when the useful direction changes.

Subset norm and subspace momentum scaling modify how an AdamW-style update is sized within the selected parameter subsets. Those subsets define the method's normalization units. Check the installed grouping controls rather than assuming a whole model, a layer and a LoRA factor receive the same trust scaling.

Its installed constructor defaults include betas = (0.9, 0.999); weight_decay = 0.0; eps = 1e-08. Source: installed `pytorch_optimizer/optimizer/snsm.py`; [pytorch-optimizer reference](https://pytorch-optimizers.readthedocs.io/en/latest/optimizer/).

#### adan

Adaptive updates with gradient difference momentum. Momentum is a running history of gradients that smooths or combines directions across updates.

It is stored numerical state, not physical momentum. Longer history can reduce short-term noise and respond more slowly when the useful direction changes.

It tracks a change between successive gradients in addition to gradient history. That extra statistic can respond to how the local direction is evolving, with another persistent buffer and beta. A three-beta Adan configuration is not the same as Adam with an arbitrary third smoothing parameter.

Its installed constructor defaults include betas = (0.98, 0.92, 0.99); weight_decay = 0.0; eps = 1e-08. Source: installed `pytorch_optimizer/optimizer/adan.py`; [pytorch-optimizer reference](https://pytorch-optimizers.readthedocs.io/en/latest/optimizer/).

#### adanorm

Adam with adaptive gradient norm correction.

A running estimate of gradient norm adjusts the incoming gradient before the Adam-style statistics are applied. Norm correction changes the effective update even when the global rate is unchanged. Inspect this correction separately from page-level clipping or centralization; several transformations can act on the same gradient.

Its installed constructor defaults include betas = (0.9, 0.99); weight_decay = 0.0; eps = 1e-08. Source: installed `pytorch_optimizer/optimizer/adanorm.py`; [pytorch-optimizer reference](https://pytorch-optimizers.readthedocs.io/en/latest/optimizer/).

#### adapnm

Adam with positive negative momentum. Momentum is a running history of gradients that smooths or combines directions across updates.

It is stored numerical state, not physical momentum. Longer history can reduce short-term noise and respond more slowly when the useful direction changes.

Positive and negative momentum histories are combined to alter the noise and persistence of the direction estimate. This is more than the one conventional momentum buffer in SGD. Keep the alternating-history settings with a checkpoint, and compare on enough updates for the history mechanism to operate.

Its installed constructor defaults include betas = (0.9, 0.999, 1.0); weight_decay = 0.0; eps = 1e-08. Source: installed `pytorch_optimizer/optimizer/adapnm.py`; [pytorch-optimizer reference](https://pytorch-optimizers.readthedocs.io/en/latest/optimizer/).

#### adashift

Adaptive updates with temporally decorrelated gradient moments.

It deliberately separates the gradients used in an update from those used to build its adaptive scale, using a time window. That aims to reduce temporal correlation between numerator and denominator. The window adds history and changes early-step behaviour; a very short smoke run does not characterize the steady regime.

Its installed constructor defaults include betas = (0.9, 0.999); eps = 1e-10. Source: installed `pytorch_optimizer/optimizer/adashift.py`; [pytorch-optimizer reference](https://pytorch-optimizers.readthedocs.io/en/latest/optimizer/).

#### adasmooth

Adaptive updates with effective ratio smoothing.

An effective ratio measures movement over time relative to accumulated movement and adjusts smoothing. A persistent direction and a zigzagging trajectory can therefore get different statistics. Inspect its averaging controls and compare against an ordinary adaptive baseline before treating its responsiveness as a stability guarantee.

Its installed constructor defaults include betas = (0.5, 0.99); weight_decay = 0.0; eps = 1e-06. Source: installed `pytorch_optimizer/optimizer/adasmooth.py`; [pytorch-optimizer reference](https://pytorch-optimizers.readthedocs.io/en/latest/optimizer/).

#### adatam

Adam with gradient momentum alignment scaling. Momentum is a running history of gradients that smooths or combines directions across updates.

It is stored numerical state, not physical momentum. Longer history can reduce short-term noise and respond more slowly when the useful direction changes.

Alignment between the current gradient and momentum changes the contribution of that gradient. The adaptive denominator is an additional ingredient beyond the corresponding TAM rule. Direction agreement is a numerical statistic, not evidence that a gradient points toward better held-out answers.

Its installed constructor defaults include betas = (0.9, 0.999); decay_rate = 0.9; weight_decay = 0.0. Source: installed `pytorch_optimizer/optimizer/tam.py`; [pytorch-optimizer reference](https://pytorch-optimizers.readthedocs.io/en/latest/optimizer/).

#### ademamix

Adam with a mixture of fast and slow gradient momentum. Momentum is a running history of gradients that smooths or combines directions across updates.

It is stored numerical state, not physical momentum. Longer history can reduce short-term noise and respond more slowly when the useful direction changes.

Separate fast and slow momentum averages are mixed before scaling the update. The slow history and its mixing coefficient can take time to become useful, while costing another buffer. Do not interpret a short initial loss drop as a test of the mature slow-momentum regime.

Its installed constructor defaults include betas = (0.9, 0.999, 0.9999); weight_decay = 0.0; alpha = 5.0. Source: installed `pytorch_optimizer/optimizer/ademamix.py`; [pytorch-optimizer reference](https://pytorch-optimizers.readthedocs.io/en/latest/optimizer/).

#### adopt

Adaptive updates using the previous second moment and gradient clipping.

Its update uses the previous second-moment statistic when normalizing the new gradient, with clipping in the update construction. That timing differs from Adam's current-gradient denominator. Inspect initialization and clipping controls; adding external clipping changes a separate part of the procedure.

Its installed constructor defaults include betas = (0.9, 0.9999); weight_decay = 0.0; eps = 1e-06. Source: installed `pytorch_optimizer/optimizer/adopt.py`; [pytorch-optimizer reference](https://pytorch-optimizers.readthedocs.io/en/latest/optimizer/).

#### aggmo

SGD with aggregated momentum buffers at multiple decay rates. Momentum is a running history of gradients that smooths or combines directions across updates.

It is stored numerical state, not physical momentum. Longer history can reduce short-term noise and respond more slowly when the useful direction changes.

Several momentum buffers with different decay rates combine short and long histories. This costs more persistent state than one momentum SGD buffer. The list of decay rates defines the mix, so it is a real model-update choice rather than a cosmetic synonym for momentum 0.9.

Its installed constructor defaults include betas = (0.0, 0.9, 0.99); weight_decay = 0.0. Source: installed `pytorch_optimizer/optimizer/aggmo.py`; [pytorch-optimizer reference](https://pytorch-optimizers.readthedocs.io/en/latest/optimizer/).

#### aida

Adaptive updates using alternating gradient and momentum projections. Momentum is a running history of gradients that smooths or combines directions across updates.

It is stored numerical state, not physical momentum. Longer history can reduce short-term noise and respond more slowly when the useful direction changes.

Alternating projections modify the gradient and momentum information used for adaptation. A projection is a geometric transformation of a vector, not a restriction of which examples train. Keep the projection settings explicit and inspect update stability rather than assuming that all Adam-like beta defaults imply equivalent scaling.

Its installed constructor defaults include betas = (0.9, 0.999); weight_decay = 0.0; eps = 1e-08. Source: installed `pytorch_optimizer/optimizer/aida.py`; [pytorch-optimizer reference](https://pytorch-optimizers.readthedocs.io/en/latest/optimizer/).

#### alice

Adaptive subspace updates with full rank gradient compensation. A subspace update represents a matrix gradient using fewer independent directions, then maps it back.

This can reduce optimizer work or state but discards or approximates some directions. It is different from choosing LoRA, which changes the trainable parameterization itself.

A lower-dimensional subspace handles part of the adaptive update while a full-rank compensation retains information outside it. Rank and subspace refresh affect both memory and computation. Compare with the same trainable tensor shapes; reducing an internal state rank does not reduce the frozen base or activation memory.

Its installed constructor defaults include betas = (0.9, 0.9, 0.999); alpha = 0.3; weight_decay = 0.0. Source: installed `pytorch_optimizer/optimizer/racs.py`; [pytorch-optimizer reference](https://pytorch-optimizers.readthedocs.io/en/latest/optimizer/).

#### alig

Gradient steps scaled by loss with an optional learning rate cap.

The loss value participates directly in choosing a step, with an optional cap. Its optimizer step needs the closure/loss interface documented by the class. A generic trainer that only supplies gradients is insufficient, and arbitrary rescaling of the training loss is part of the method's behaviour.

Its installed constructor defaults include momentum = 0.0. Its loss/closure or repeated-evaluation requirements need a compatible trainer loop; a successful constructor does not establish support. Source: installed `pytorch_optimizer/optimizer/alig.py`; [pytorch-optimizer reference](https://pytorch-optimizers.readthedocs.io/en/latest/optimizer/).

#### also

The kit's ALSO uses a negative-momentum gradient update plus Adam-style state. Where the trainer supplies indexed per-row losses, it also learns row weights by mirror ascent with a pull toward uniform. Without that integration it uses only the parameter-update part. Inspect the log before claiming adaptive sample weighting. Source: `bistro/optimizers.py`.

#### amos

Adaptive updates with weight decay toward a target parameter scale.

Decay moves parameters toward a specified target scale instead of serving only as uniform shrinkage toward zero. That scale depends on parameter role and shape under the method's assumptions. Verify the constructor's scale rules for the model before transferring a configuration from a different architecture.

Its installed constructor defaults include beta = 0.999; momentum = 0.0; eps = 1e-18. Source: installed `pytorch_optimizer/optimizer/amos.py`; [pytorch-optimizer reference](https://pytorch-optimizers.readthedocs.io/en/latest/optimizer/).

#### ano

Ano optimizer with adaptive momentum and sign based updates. A sign component retains whether a coordinate should rise or fall while discarding that particular estimate's amplitude.

The selected rate and remaining scale terms therefore become important. Do not reuse an AdamW rate and decay merely because both methods accept those argument names.

It combines adaptive momentum with a sign-based update, so the final direction need not retain the raw gradient magnitudes coordinate by coordinate. Its averaging and decay controls still matter. Compare rate and update norms with a sign-method baseline; a shared learning-rate number does not imply an equal-sized step.

Its installed constructor defaults include betas = (0.92, 0.99); weight_decay = 0.0; eps = 1e-08. Source: installed `pytorch_optimizer/optimizer/ano.py`; [pytorch-optimizer reference](https://pytorch-optimizers.readthedocs.io/en/latest/optimizer/).

#### apollo

AdamW with low rank gradient projection and norm based update scaling. A subspace update represents a matrix gradient using fewer independent directions, then maps it back.

This can reduce optimizer work or state but discards or approximates some directions. It is different from choosing LoRA, which changes the trainable parameterization itself.

A low-rank projected gradient supplies adaptive scaling, which is mapped back to the full parameter. Rank and projection refresh are parameter-group settings, so the intended reduction needs those groups configured. This is optimizer-state projection, distinct from restricting the learned weight update to a LoRA branch.

Its installed constructor defaults include betas = (0.9, 0.999); weight_decay = 0.0; eps = 1e-06. Source: installed `pytorch_optimizer/optimizer/apollo.py`; [pytorch-optimizer reference](https://pytorch-optimizers.readthedocs.io/en/latest/optimizer/).

#### apollodqn

Adaptive updates with a diagonal quasi-Newton preconditioner. Preconditioning changes the scale and direction of the gradient before the step.

Matrix-based versions estimate relationships between coordinates rather than scaling each one independently. Those estimates can add substantial state and matrix computation; measure them at the actual adapter or weight shapes.

A diagonal quasi-Newton estimate approximates curvature using update history without storing a full Hessian matrix. It changes coordinate scaling and has its own stability controls. Compare the actual estimated scales and a stable baseline; the word second-order does not guarantee an exact curvature calculation.

Its installed constructor defaults include beta = 0.9; weight_decay = 0.0; eps = 0.0001. Source: installed `pytorch_optimizer/optimizer/apollo.py`; [pytorch-optimizer reference](https://pytorch-optimizers.readthedocs.io/en/latest/optimizer/).

#### asgd

Adaptive SGD with estimation of the local smoothness (curvature).

This registry ID selects the installed adaptive-SGD class that estimates local smoothness. It is different from torch's averaged SGD, available as torch_asgd. Verify the resolved class and step-size rule before applying advice intended for the other algorithm; the shared acronym is ambiguous.

Its installed constructor defaults include weight_decay = 0.0; eps = 1e-05. Source: installed `pytorch_optimizer/optimizer/sgd.py`; [pytorch-optimizer reference](https://pytorch-optimizers.readthedocs.io/en/latest/optimizer/).

#### avagrad

Adaptive updates with a lagged second moment preconditioner. Preconditioning changes the scale and direction of the gradient before the step.

Matrix-based versions estimate relationships between coordinates rather than scaling each one independently. Those estimates can add substantial state and matrix computation; measure them at the actual adapter or weight shapes.

The adaptive denominator uses a lagged second-moment estimate rather than the current one, changing the coupling between new gradient and scaling. Its global normalization and epsilon affect scale invariance. Retune rate for this construction rather than assuming a drop-in identity with Adam.

Its installed constructor defaults include betas = (0.9, 0.999); weight_decay = 0.0; eps = 0.1. Source: installed `pytorch_optimizer/optimizer/avagrad.py`; [pytorch-optimizer reference](https://pytorch-optimizers.readthedocs.io/en/latest/optimizer/).

#### bcos

Stochastic approximation with block coordinate optimal step sizes.

A block is treated as a unit for selecting a coordinate-wise optimal step in the method's stochastic approximation. Block definition and internal scaling therefore matter alongside the global rate. Inspect the selected parameter grouping and held-out behaviour; optimal refers to the local surrogate, not guaranteed task performance.

Its installed constructor defaults include beta = 0.9; weight_decay = 0.1; eps = 1e-06. Source: installed `pytorch_optimizer/optimizer/bcos.py`; [pytorch-optimizer reference](https://pytorch-optimizers.readthedocs.io/en/latest/optimizer/).

#### bsam

Bayesian sharpness-aware minimization with noisy parameter perturbations.

Noisy perturbations are used to evaluate a sharpness-aware update rather than simply stepping once from the current weights. That needs a matching multi-evaluation protocol. The ordinary one-backward/one-step trainer is not sufficient, and an internal noise scale adds another experimental variable.

Its installed constructor defaults include betas = (0.9, 0.999); weight_decay = 0.0001; rho = 0.05. Its loss/closure or repeated-evaluation requirements need a compatible trainer loop; a successful constructor does not establish support. Source: installed `pytorch_optimizer/optimizer/sam.py`; [pytorch-optimizer reference](https://pytorch-optimizers.readthedocs.io/en/latest/optimizer/).

#### came

Factored adaptive updates with confidence weighted momentum. Factoring stores smaller row/column statistics instead of an independent full-size second-moment table.

That saves persistent state by approximating how gradient magnitudes vary; it does not shrink the base model or the activation graph.

Factorization reduces the second-moment storage, while a confidence statistic changes how momentum contributes. The confidence is numerical consistency in the optimizer, not calibrated confidence in an answer. Check the extra beta and factorized tensor shapes when comparing memory or rate with AdamW.

Its installed constructor defaults include betas = (0.9, 0.999, 0.9999); weight_decay = 0.0. Source: installed `pytorch_optimizer/optimizer/came.py`; [pytorch-optimizer reference](https://pytorch-optimizers.readthedocs.io/en/latest/optimizer/).

#### conda

Adam with gradient projection in a basis derived from momentum. A subspace update represents a matrix gradient using fewer independent directions, then maps it back.

This can reduce optimizer work or state but discards or approximates some directions. It is different from choosing LoRA, which changes the trainable parameterization itself.

A basis derived from momentum is used to project gradient information. The basis and its refresh control which directions receive the adaptive treatment. This changes geometry as well as state, so compare a fixed tensor grouping and report any projection settings rather than treating it as ordinary Adam.

Its installed constructor defaults include betas = (0.9, 0.999); weight_decay = 0.0; eps = 1e-08. Source: installed `pytorch_optimizer/optimizer/conda.py`; [pytorch-optimizer reference](https://pytorch-optimizers.readthedocs.io/en/latest/optimizer/).

#### cosmos

The local COSMOS-labelled optimizer blends an Adam-style update with Newton–Schulz orthogonalization on eligible matrices, and uses an adaptive update for other tensors. It retains first and second moments. This is the kit's own implementation, so its name does not establish paper-level equivalence or a smaller state. Source: `bistro/optimizers.py`.

#### dadaptadagrad

AdaGrad with D-Adaptation. Its update rule is applied to the parameters admitted by the chosen adaptation type.

Optimizer state is separate from the frozen base and activations. Use the constructor's documented controls and a held-out comparison; a distinctive update rule is not evidence of a universal improvement. Its installed constructor defaults include momentum = 0.0; weight_decay = 0.0; eps = 0.0. The kit passes the selected learning rate and supported decay to its factory. Compare at its own learning-rate scale; a larger drop on a toy surface does not establish a better language-model update. Source: installed `pytorch_optimizer/optimizer/dadapt.py`; [pytorch-optimizer reference](https://pytorch-optimizers.readthedocs.io/en/latest/optimizer/).

#### dadaptadam

Adam with D-Adaptation V3. Its update rule is applied to the parameters admitted by the chosen adaptation type.

Optimizer state is separate from the frozen base and activations. Use the constructor's documented controls and a held-out comparison; a distinctive update rule is not evidence of a universal improvement. Its installed constructor defaults include betas = (0.9, 0.999); weight_decay = 0.0; eps = 1e-08. The kit passes the selected learning rate and supported decay to its factory. Compare at its own learning-rate scale; a larger drop on a toy surface does not establish a better language-model update. Source: installed `pytorch_optimizer/optimizer/dadapt.py`; [pytorch-optimizer reference](https://pytorch-optimizers.readthedocs.io/en/latest/optimizer/).

#### dadaptadan

Adan with D-Adaptation. Its update rule is applied to the parameters admitted by the chosen adaptation type.

Optimizer state is separate from the frozen base and activations. Use the constructor's documented controls and a held-out comparison; a distinctive update rule is not evidence of a universal improvement. Its installed constructor defaults include betas = (0.98, 0.92, 0.99); weight_decay = 0.0; eps = 1e-08. The kit passes the selected learning rate and supported decay to its factory. Compare at its own learning-rate scale; a larger drop on a toy surface does not establish a better language-model update. Source: installed `pytorch_optimizer/optimizer/dadapt.py`; [pytorch-optimizer reference](https://pytorch-optimizers.readthedocs.io/en/latest/optimizer/).

#### dadaptlion

Lion with D-Adaptation V3. Its update rule is applied to the parameters admitted by the chosen adaptation type.

Optimizer state is separate from the frozen base and activations. Use the constructor's documented controls and a held-out comparison; a distinctive update rule is not evidence of a universal improvement. Its installed constructor defaults include betas = (0.9, 0.999); weight_decay = 0.0. The kit passes the selected learning rate and supported decay to its factory. Compare at its own learning-rate scale; a larger drop on a toy surface does not establish a better language-model update. Source: installed `pytorch_optimizer/optimizer/dadapt.py`; [pytorch-optimizer reference](https://pytorch-optimizers.readthedocs.io/en/latest/optimizer/).

#### dadaptsgd

SGD with D-Adaptation V3. Its update rule is applied to the parameters admitted by the chosen adaptation type.

Optimizer state is separate from the frozen base and activations. Use the constructor's documented controls and a held-out comparison; a distinctive update rule is not evidence of a universal improvement. Its installed constructor defaults include momentum = 0.9; weight_decay = 0.0. The kit passes the selected learning rate and supported decay to its factory. Compare at its own learning-rate scale; a larger drop on a toy surface does not establish a better language-model update. Source: installed `pytorch_optimizer/optimizer/dadapt.py`; [pytorch-optimizer reference](https://pytorch-optimizers.readthedocs.io/en/latest/optimizer/).

#### dash

Accelerated Shampoo with batched blocks and Newton-Denman-Beavers inverse roots.

Blockwise matrix inverse roots precondition gradients; batching equal-sized blocks changes the work organization. Block size, refresh interval and inverse-root iterations trade memory and compute against the approximation. Use measured step time for the actual adapter shapes; matrix preconditioning is not automatically economical on small factors.

Its installed constructor defaults include betas = (0.9, 0.95); weight_decay = 0.0; momentum = 0.0. Source: installed `pytorch_optimizer/optimizer/dash.py`; [pytorch-optimizer reference](https://pytorch-optimizers.readthedocs.io/en/latest/optimizer/).

#### demo

SGD with compressed distributed momentum exchange. Momentum is a running history of gradients that smooths or combines directions across updates. It is stored numerical state, not physical momentum. Longer history can reduce short-term noise and respond more slowly when the useful direction changes.

Its intended gain comes from compressed momentum communication between distributed workers. The local kit does not turn one training process into a distributed run. Communication compression should not be counted as a local memory or speed improvement without that execution setup.

Its installed constructor defaults include weight_decay = 0.0. Its distributed protocol is not established by a local single-device run. Source: installed `pytorch_optimizer/optimizer/demo.py`; [pytorch-optimizer reference](https://pytorch-optimizers.readthedocs.io/en/latest/optimizer/).

#### diffgrad

Adam updates scaled by changes between consecutive gradients.

The difference between successive gradients modulates an Adam-like update. Coordinates that change direction or magnitude can receive different scaling from steady ones. This is a local numerical change detector, not a test of label correctness; inspect its effect with a retuned rate.

Its installed constructor defaults include betas = (0.9, 0.999); weight_decay = 0.0; eps = 1e-08. Source: installed `pytorch_optimizer/optimizer/diffgrad.py`; [pytorch-optimizer reference](https://pytorch-optimizers.readthedocs.io/en/latest/optimizer/).

#### distributedmuon

Distributed momentum updates with Newton-Schulz matrix orthogonalization. The matrix transformation reshapes the update directions so one large singular direction does not dominate in the same way.

It costs extra matrix operations and needs suitable tensor shapes. Orthogonalizing an update is different from forcing the model's weight matrix to be orthogonal.

It distributes the matrix orthogonalization/update work using a configured communication group. That group and the per-matrix/AdamW parameter split are part of its protocol. A local optimizer constructor does not supply a distributed runtime, so it is not an admitted ordinary single-process choice here.

Its installed constructor defaults include momentum = 0.95; weight_decay = 0.0; nesterov = True. Its distributed protocol is not established by a local single-device run. Source: installed `optimizer/muon/distributed_muon.py`; [pytorch-optimizer reference](https://pytorch-optimizers.readthedocs.io/en/latest/optimizer/).

#### dualadam

Adam with a decaying inverse Adam update contribution.

A decaying inverse-Adam contribution is mixed with the usual adaptive direction. Its decay controls how long that extra component matters. A short run can therefore emphasize a different regime from a long one; inspect the complete internal schedule as well as the external rate curve.

Its installed constructor defaults include betas = (0.9, 0.999); weight_decay = 0.0; eps = 1e-08. Source: installed `pytorch_optimizer/optimizer/dual_adam.py`; [pytorch-optimizer reference](https://pytorch-optimizers.readthedocs.io/en/latest/optimizer/).

#### emofact

Factored adaptive updates with EmoNavi loss driven scaling. Factoring stores smaller row/column statistics instead of an independent full-size second-moment table.

That saves persistent state by approximating how gradient magnitudes vary; it does not shrink the base model or the activation graph.

Factored statistics reduce adaptive-state storage. The loss-driven scaling is enabled by supplying a loss closure to step; without that interface, the defining loss feedback is absent. Check the training protocol before claiming the complete EmoNavi-style procedure from successful construction alone.

Its installed constructor defaults include betas = (0.9, 0.999); weight_decay = 0.01; eps = 1e-08. Loss-driven behaviour requires the training loop to supply the needed loss signal; ordinary gradient-only stepping does not establish it. Source: installed `pytorch_optimizer/optimizer/emonavi.py`; [pytorch-optimizer reference](https://pytorch-optimizers.readthedocs.io/en/latest/optimizer/).

#### emolynx

Sign based momentum updates with EmoNavi loss driven scaling. A sign component retains whether a coordinate should rise or fall while discarding that particular estimate's amplitude.

The selected rate and remaining scale terms therefore become important. Do not reuse an AdamW rate and decay merely because both methods accept those argument names.

It combines sign-based momentum with loss-driven scaling. The installed class requires a loss closure to enable that scaling; ordinary gradient-only stepping does not establish the intended experiment. Sign updates also need their own learning-rate comparison rather than an unmodified Adam baseline.

Its installed constructor defaults include betas = (0.9, 0.99); weight_decay = 0.01; eps = 1e-08. Loss-driven behaviour requires the training loop to supply the needed loss signal; ordinary gradient-only stepping does not establish it. Source: installed `pytorch_optimizer/optimizer/emonavi.py`; [pytorch-optimizer reference](https://pytorch-optimizers.readthedocs.io/en/latest/optimizer/).

#### emonavi

Adam style updates with loss driven momentum scaling and optional shadow weights. Momentum is a running history of gradients that smooths or combines directions across updates.

It is stored numerical state, not physical momentum. Longer history can reduce short-term noise and respond more slowly when the useful direction changes.

Its loss-driven momentum scale can use a supplied closure, and optional shadow weights add persistent copies. Both affect what procedure is actually run and its memory. Inspect the enabled modes and trainer interface rather than assuming the class name means every published mechanism is active.

Its installed constructor defaults include betas = (0.9, 0.999); weight_decay = 0.01; eps = 1e-08. Loss-driven behaviour requires the training loop to supply the needed loss signal; ordinary gradient-only stepping does not establish it. Source: installed `pytorch_optimizer/optimizer/emonavi.py`; [pytorch-optimizer reference](https://pytorch-optimizers.readthedocs.io/en/latest/optimizer/).

#### exadam

Adam with adaptive cross moment corrections.

Corrections couple the first- and second-moment statistics instead of using them as independent Adam averages. Their scaling changes early and later updates. Retain the exact constructor settings and compare at its own stable rate; two familiar beta numbers do not make it equivalent to Adam.

Its installed constructor defaults include betas = (0.9, 0.999); weight_decay = 0.0; eps = 1e-08. Source: installed `pytorch_optimizer/optimizer/exadam.py`; [pytorch-optimizer reference](https://pytorch-optimizers.readthedocs.io/en/latest/optimizer/).

#### fadam

Natural gradient Adam using diagonal empirical Fisher information.

A diagonal empirical Fisher estimate uses gradient information to approximate a local sensitivity metric. It is not a full Fisher matrix or the Hessian of the whole language-model objective. Its stabilizer and state dtypes affect numerical behaviour and memory, especially at low precision.

Its installed constructor defaults include betas = (0.9, 0.999); weight_decay = 0.1; eps = 1e-08. Source: installed `pytorch_optimizer/optimizer/fadam.py`; [pytorch-optimizer reference](https://pytorch-optimizers.readthedocs.io/en/latest/optimizer/).

#### fira

AdamW with low rank updates and full rank gradient compensation. A subspace update represents a matrix gradient using fewer independent directions, then maps it back.

This can reduce optimizer work or state but discards or approximates some directions. It is different from choosing LoRA, which changes the trainable parameterization itself.

Low-rank gradient adaptation is supplemented by a full-rank compensation term for information outside the projected subspace. Matrix parameter groups need rank, refresh and projection settings to activate that construction. Distinguish this optimizer projection from the rank chosen for the model's LoRA parameters.

Its installed constructor defaults include betas = (0.9, 0.999); weight_decay = 0.0; eps = 1e-06. Source: installed `pytorch_optimizer/optimizer/fira.py`; [pytorch-optimizer reference](https://pytorch-optimizers.readthedocs.io/en/latest/optimizer/).

#### flashadamw

AdamW with grouped 8-bit optimizer states and optional master weight error correction.

Grouped eight-bit moments compress persistent optimizer statistics; optional master-weight error correction addresses low-precision updates. Group size and correction state affect the actual saving. This portable torch implementation does not by its name guarantee a fused accelerator kernel or a faster local step.

Its installed constructor defaults include betas = (0.9, 0.999); weight_decay = 0.01; eps = 1e-08. Source: installed `pytorch_optimizer/optimizer/flash_adamw.py`; [pytorch-optimizer reference](https://pytorch-optimizers.readthedocs.io/en/latest/optimizer/).

#### focus

Sign based updates with attraction toward the running parameter average. A sign component retains whether a coordinate should rise or fall while discarding that particular estimate's amplitude.

The selected rate and remaining scale terms therefore become important. Do not reuse an AdamW rate and decay merely because both methods accept those argument names.

The parameter's running average supplies an attraction direction alongside a sign-gradient term. It therefore uses parameter history as well as gradient history. Inspect the attraction coefficient and decay when comparing with Lion or sign SGD, because the same rate can combine different forces.

Its installed constructor defaults include betas = (0.9, 0.999); weight_decay = 0.0. Source: installed `pytorch_optimizer/optimizer/focus.py`; [pytorch-optimizer reference](https://pytorch-optimizers.readthedocs.io/en/latest/optimizer/).

#### fromage

Gradient descent scaled by the ratio of parameter and gradient norms.

The kit passes the selected learning rate and supported decay to its factory. Source: installed `pytorch_optimizer/optimizer/fromage.py`; [pytorch-optimizer reference](https://pytorch-optimizers.readthedocs.io/en/latest/optimizer/).

The update uses the ratio between parameter norm and gradient norm to scale a descent direction. That makes tensor scale part of the effective step. Check near-zero norms and eligible parameter shapes; the global rate is not directly comparable to an unnormalized SGD coordinate multiplier.

#### ftrl

Follow the Regularized Leader updates with L1 and L2 penalties.

The accumulated linear and quadratic terms define a regularized surrogate whose minimizer gives the next parameter. L1 encourages zero coordinates and L2 penalizes large magnitudes. These are part of its update construction; they should not be interpreted as identical to AdamW's decoupled decay.

Its installed constructor defaults include beta = 0.0. Source: installed `pytorch_optimizer/optimizer/ftrl.py`; [pytorch-optimizer reference](https://pytorch-optimizers.readthedocs.io/en/latest/optimizer/).

#### galore

AdamW with low rank gradient projection. A subspace update represents a matrix gradient using fewer independent directions, then maps it back.

This can reduce optimizer work or state but discards or approximates some directions. It is different from choosing LoRA, which changes the trainable parameterization itself.

Projecting a matrix gradient into a smaller subspace can reduce moment storage. The installed implementation activates projection through parameter-group rank and refresh settings. Without those groups, choosing the optimizer class is not proof that the intended low-rank state saving occurred.

Its installed constructor defaults include betas = (0.9, 0.999); weight_decay = 0.0; eps = 1e-06. Source: installed `pytorch_optimizer/optimizer/galore.py`; [pytorch-optimizer reference](https://pytorch-optimizers.readthedocs.io/en/latest/optimizer/).

#### grams

Adaptive updates combining gradient signs with momentum magnitudes. A sign component retains whether a coordinate should rise or fall while discarding that particular estimate's amplitude.

The selected rate and remaining scale terms therefore become important. Do not reuse an AdamW rate and decay merely because both methods accept those argument names.

Gradient signs set coordinate directions while momentum supplies their magnitudes. If current signs and accumulated history disagree, this differs from simply following momentum. Inspect update norms and use its own rate comparison; a sign decision is not a semantic judgement about an answer.

Its installed constructor defaults include betas = (0.9, 0.999); weight_decay = 0.0; eps = 1e-06. Source: installed `pytorch_optimizer/optimizer/grams.py`; [pytorch-optimizer reference](https://pytorch-optimizers.readthedocs.io/en/latest/optimizer/).

#### gravity

Kinematic optimization with a gradient dependent velocity update.

A velocity-like state evolves with a gradient-dependent update under its kinematic construction. The physical vocabulary describes an analogy for numerical dynamics. Inspect its time/velocity settings and compare actual convergence; it does not introduce physical information or remove sensitivity to objective scaling.

Its installed constructor defaults include alpha = 0.01; beta = 0.9. Source: installed `pytorch_optimizer/optimizer/gravity.py`; [pytorch-optimizer reference](https://pytorch-optimizers.readthedocs.io/en/latest/optimizer/).

#### grokfastadamw

AdamW with amplification of slow gradient components.

A slow gradient component is amplified before the AdamW-style update. Filter memory and amplification determine how much past direction enters the current step. The name is a research motivation, not evidence of delayed generalization in this run; assess held-out behaviour over the actual training duration.

Its installed constructor defaults include betas = (0.9, 0.99); weight_decay = 0.0; eps = 1e-08. Source: installed `pytorch_optimizer/optimizer/grokfast.py`; [pytorch-optimizer reference](https://pytorch-optimizers.readthedocs.io/en/latest/optimizer/).

#### kate

Scale invariant AdaGrad-style updates without square root normalization.

It changes AdaGrad-style normalization so the accumulated statistic is used without the usual square root. Its scale-invariance assumptions and epsilon still matter. A learning-rate value suitable for AdaGrad need not produce a comparable update here, so compare stable ranges rather than one shared number.

Its installed constructor defaults include weight_decay = 0.0; eps = 1e-08. Source: installed `pytorch_optimizer/optimizer/kate.py`; [pytorch-optimizer reference](https://pytorch-optimizers.readthedocs.io/en/latest/optimizer/).

#### kron

Preconditioned SGD with Kronecker factored preconditioners. Preconditioning changes the scale and direction of the gradient before the step.

Matrix-based versions estimate relationships between coordinates rather than scaling each one independently. Those estimates can add substantial state and matrix computation; measure them at the actual adapter or weight shapes.

Kronecker factors approximate a large preconditioning matrix as a product of smaller structured matrices. This can change both direction and scale across tensor axes. Factor sizes and refresh probability drive state and runtime; inspect actual tensor dimensions rather than estimating cost from parameter count alone.

Its installed constructor defaults include momentum = 0.9; weight_decay = 0.0. Source: installed `pytorch_optimizer/optimizer/psgd.py`; [pytorch-optimizer reference](https://pytorch-optimizers.readthedocs.io/en/latest/optimizer/).

#### lamb

Adam updates with a trust ratio for each parameter tensor.

A layer/tensor trust ratio relates weight norm to proposed Adam update norm. It changes relative movement between differently scaled tensors. Check decay exclusions and whether the ratio is enabled for each group; a large-batch recipe does not automatically transfer to a small local adapter run.

Its installed constructor defaults include betas = (0.9, 0.999); weight_decay = 0.0; eps = 1e-06. Source: installed `pytorch_optimizer/optimizer/lamb.py`; [pytorch-optimizer reference](https://pytorch-optimizers.readthedocs.io/en/latest/optimizer/).

#### laprop

Adaptive updates with momentum of preconditioned gradients. Preconditioning changes the scale and direction of the gradient before the step.

Matrix-based versions estimate relationships between coordinates rather than scaling each one independently. Those estimates can add substantial state and matrix computation; measure them at the actual adapter or weight shapes.

It normalizes the gradient before accumulating momentum, whereas Adam combines raw-gradient momentum with a separate adaptive denominator. Changing that order changes the stored history and response. Compare rates and epsilon deliberately; identical betas do not imply identical updates.

Its installed constructor defaults include betas = (0.9, 0.999); weight_decay = 0.0; eps = 1e-15. Source: installed `pytorch_optimizer/optimizer/laprop.py`; [pytorch-optimizer reference](https://pytorch-optimizers.readthedocs.io/en/latest/optimizer/).

#### lars

SGD with learning rates scaled by parameter and gradient norms.

Layer-wise scaling relates the proposed step to weight and gradient norms. The installed implementation treats scalars and vectors as ordinary SGD without its layer scaling or decay. Check parameter shapes and groups; a transformer full of small adapter factors differs from the convolutional settings behind many LARS recipes.

Its installed constructor defaults include weight_decay = 0.0; momentum = 0.9; nesterov = False. Source: installed `pytorch_optimizer/optimizer/lars.py`; [pytorch-optimizer reference](https://pytorch-optimizers.readthedocs.io/en/latest/optimizer/).

#### lbfgs

Implements L-BFGS algorithm. The method builds an approximation to curvature from recent parameter and gradient differences. It commonly reevaluates a loss through a closure during a step. Repeated evaluations add work, and the interface's ordinary gradient-only loop is not enough by itself. Its loss/closure or repeated-evaluation requirements need a compatible trainer loop; a successful constructor does not establish support. Source: installed `torch/optim/lbfgs.py`; [pytorch-optimizer reference](https://pytorch-optimizers.readthedocs.io/en/latest/optimizer/).

A closure must recompute loss and gradients as the optimizer evaluates candidate steps, sometimes several times per update. Stored curvature history can be large, and this class requires one parameter group. The ordinary language-model training loop does not provide the required closure protocol.

#### lion

Sign based updates from interpolated gradient momentum. A sign component retains whether a coordinate should rise or fall while discarding that particular estimate's amplitude.

The selected rate and remaining scale terms therefore become important. Do not reuse an AdamW rate and decay merely because both methods accept those argument names.

The update follows a sign computed from current gradient and momentum, with one persistent momentum buffer. This saves state relative to two-moment Adam but changes step geometry. Its useful rate and decay scale can differ sharply; compare a retuned range rather than swapping names at one Adam rate.

Its installed constructor defaults include betas = (0.9, 0.99); weight_decay = 0.0. Source: installed `pytorch_optimizer/optimizer/lion.py`; [pytorch-optimizer reference](https://pytorch-optimizers.readthedocs.io/en/latest/optimizer/). On MLX this name selects its own implementation; its inspected defaults include betas = [0.9, 0.99]; weight_decay = 0.0. These do not inherit the torch constructor's defaults. Source: [MLX optimizer reference](https://ml-explore.github.io/mlx/build/html/python/optimizers.html).

#### lomo

SGD updates fused into backward to reduce optimizer memory. Its fused-backward protocol needs trainer integration; constructing the optimizer alone is insufficient. Source: installed `pytorch_optimizer/optimizer/lomo.py`; [pytorch-optimizer reference](https://pytorch-optimizers.readthedocs.io/en/latest/optimizer/).

Its intended memory saving comes from applying SGD-like updates during backward instead of retaining all gradients until a later step. The constructor and fused backward method need model-specific trainer integration. A generic optimizer factory call is not the intended procedure.

#### lorarite

LoRA factor optimization with matrix preconditioning and basis corrections. Preconditioning changes the scale and direction of the gradient before the step.

Matrix-based versions estimate relationships between coordinates rather than scaling each one independently. Those estimates can add substantial state and matrix computation; measure them at the actual adapter or weight shapes.

The installed class expects alternating paired LoRA factors in a documented order. It preconditions those factors with corrections for their shared basis. Missing or misordered pairs can be skipped, so verify actual parameter ordering; successful loss computation alone does not prove every factor was updated.

Its installed constructor defaults include betas = (0.9, 0.999); eps = 1e-06; weight_decay = 0.0. Source: installed `pytorch_optimizer/optimizer/lora_rite.py`; [pytorch-optimizer reference](https://pytorch-optimizers.readthedocs.io/en/latest/optimizer/).

#### madgrad

Momentumized adaptive dual averaged gradient descent. Momentum is a running history of gradients that smooths or combines directions across updates.

It is stored numerical state, not physical momentum. Longer history can reduce short-term noise and respond more slowly when the useful direction changes.

Accumulated gradient information and a dual-averaging construction produce the parameter update, with optional momentum. This is different from normalizing only the latest gradient. Inspect its state and decay convention; compare at a stable method-specific rate and keep adaptation capacity fixed.

Its installed constructor defaults include momentum = 0.9; weight_decay = 0.0; eps = 1e-06. Source: installed `pytorch_optimizer/optimizer/madgrad.py`; [pytorch-optimizer reference](https://pytorch-optimizers.readthedocs.io/en/latest/optimizer/).

#### magma

Momentum aligned gradient masking wrapper for PyTorch optimizers. Momentum is a running history of gradients that smooths or combines directions across updates. It is stored numerical state, not physical momentum. Longer history can reduce short-term noise and respond more slowly when the useful direction changes.

This is a wrapper around another optimizer. It masks blocks of that optimizer's proposed updates and scales survivors using gradient/momentum alignment. It needs a constructed base optimizer and adds a stochastic mechanism; it cannot be treated as an ordinary standalone optimizer in the same factory protocol.

Its installed constructor defaults include . This is itself a wrapper and needs a base optimizer; verify the resolved construction. Source: installed `pytorch_optimizer/optimizer/magma.py`; [pytorch-optimizer reference](https://pytorch-optimizers.readthedocs.io/en/latest/optimizer/).

#### mars

Adaptive updates with variance reduced gradient corrections.

A correction based on consecutive gradients aims to reduce gradient-estimation variance before adaptive scaling. Its approximation settings affect what information is used. Compare with a fixed data order and seed first; a lower training-loss fluctuation alone does not demonstrate better held-out quality.

Its installed constructor defaults include betas = (0.95, 0.99); weight_decay = 0.0; eps = 1e-08. Source: installed `pytorch_optimizer/optimizer/mars.py`; [pytorch-optimizer reference](https://pytorch-optimizers.readthedocs.io/en/latest/optimizer/).

#### microadam

The local MicroAdam keeps a sparse approximation of gradients with error feedback and compressed state. The current constructor fixes density at ten percent in this interface. This trades approximation and indexing work for a smaller state; it is not identical to the full reference implementation of every MicroAdam recipe. Source: `bistro/optimizers.py`.

#### msvag

Adaptive momentum updates with gradient variance damping. Momentum is a running history of gradients that smooths or combines directions across updates. It is stored numerical state, not physical momentum. Longer history can reduce short-term noise and respond more slowly when the useful direction changes.

It estimates variability in the gradient history and damps coordinates according to that uncertainty. Here variance is a numerical statistic across updates, not uncertainty about the truth of generated text. Check momentum history and rate together, especially during the short initial period when estimates are still forming.

Its installed constructor defaults include beta = 0.9. Source: installed `pytorch_optimizer/optimizer/msvag.py`; [pytorch-optimizer reference](https://pytorch-optimizers.readthedocs.io/en/latest/optimizer/).

#### muon

Momentum updates with Newton-Schulz matrix orthogonalization. The matrix transformation reshapes the update directions so one large singular direction does not dominate in the same way.

It costs extra matrix operations and needs suitable tensor shapes. Orthogonalizing an update is different from forcing the model's weight matrix to be orthogonal.

The matrix branch approximately orthogonalizes momentum with Newton–Schulz iterations. Non-matrix roles such as embeddings, gains and biases use the documented AdamW branch. Verify the parameter split and matrix shapes; orthogonalizing an update does not constrain the final weight matrix to be orthogonal.

Its installed constructor defaults include momentum = 0.95; weight_decay = 0.0; nesterov = True. Source: installed `optimizer/muon/muon.py`; [pytorch-optimizer reference](https://pytorch-optimizers.readthedocs.io/en/latest/optimizer/). On MLX this name selects its own implementation; its inspected defaults include momentum = 0.95; weight_decay = 0.01; nesterov = True. These do not inherit the torch constructor's defaults. Source: [MLX optimizer reference](https://ml-explore.github.io/mlx/build/html/python/optimizers.html).

#### muonclip

Muon with per-head query/key weight clipping from the Kimi K2 report.

It adds query/key head clipping to Muon, requiring attention group labels and compatible head-block row layout. It is not generic gradient norm clipping. Inspect those architecture-specific labels and head counts; choosing the name alone cannot infer them for every model.

Its installed constructor defaults include momentum = 0.95; weight_decay = 0.0. Source: installed `optimizer/muon/muon_clip.py`; [pytorch-optimizer reference](https://pytorch-optimizers.readthedocs.io/en/latest/optimizer/).

#### nadam

Implements NAdam algorithm. A running gradient-magnitude estimate gives different coordinates different effective step sizes.

The stabilizing epsilon prevents division by a very small scale. These statistics add state for the learned parameters and do not remove the need to choose a useful global rate.

A Nesterov-style look-ahead contribution changes the first-moment direction before adaptive scaling. It still maintains a second-moment statistic. Check momentum-decay and bias-correction settings when comparing with Adam; its acceleration language is not a wall-time guarantee.

Its installed constructor defaults include betas = (0.9, 0.999); eps = 1e-08; weight_decay = 0. Source: installed `torch/optim/nadam.py`; [pytorch-optimizer reference](https://pytorch-optimizers.readthedocs.io/en/latest/optimizer/).

#### nero

Neuron wise adaptive updates with optional weight constraints.

Its neuron-wise normalization can enforce weight centering and norm constraints. Those constraints are assumptions about parameter roles, not appropriate for every bias, gain or adapter factor. The generic trainer does not establish that required constraint/group handling, so use its compatibility result before launching.

Its installed constructor defaults include beta = 0.999; eps = 1e-08. Source: installed `pytorch_optimizer/optimizer/nero.py`; [pytorch-optimizer reference](https://pytorch-optimizers.readthedocs.io/en/latest/optimizer/).

#### normuon

Muon updates with row wise second moment normalization.

A row-wise second-moment statistic normalizes a Muon-style matrix update. That adds adaptive scaling to the orthogonalized direction. The hidden-matrix versus AdamW group split still matters, and row orientation is part of the method rather than an interchangeable tensor view.

Its installed constructor defaults include momentum = 0.95; weight_decay = 0.0; nesterov = True. Source: installed `optimizer/muon/normuon.py`; [pytorch-optimizer reference](https://pytorch-optimizers.readthedocs.io/en/latest/optimizer/).

#### novograd

Adaptive updates with layer wise squared gradient norms.

A squared gradient norm per layer/tensor replaces a fully coordinate-wise second-moment table. Momentum then combines the normalized direction. This can reduce statistics for large tensors but changes relative scaling within them; inspect actual tensor groups before estimating saved state.

Its installed constructor defaults include betas = (0.95, 0.98); weight_decay = 0.0; eps = 1e-08. Source: installed `pytorch_optimizer/optimizer/novograd.py`; [pytorch-optimizer reference](https://pytorch-optimizers.readthedocs.io/en/latest/optimizer/).

#### padam

Partially adaptive Adam with a configurable second moment exponent.

The second-moment exponent sets how strongly coordinate magnitudes adapt: changing it moves between less and more adaptive scaling. It is not the same control as momentum beta. Compare the exponent and rate jointly, keeping the denominator epsilon and decay convention fixed.

Its installed constructor defaults include betas = (0.9, 0.999); weight_decay = 0.0; eps = 1e-08. Source: installed `pytorch_optimizer/optimizer/padam.py`; [pytorch-optimizer reference](https://pytorch-optimizers.readthedocs.io/en/latest/optimizer/).

#### pid

SGD with proportional, integral, and derivative update terms.

Proportional, integral and derivative-like terms correspond to current gradient, accumulated history and gradient change. Their coefficients determine the numerical feedback dynamics. The control-system analogy does not guarantee stability on a stochastic loss; inspect oscillation and held-out progress while varying one coefficient at a time.

Its installed constructor defaults include momentum = 0.0; weight_decay = 0.0. Source: installed `pytorch_optimizer/optimizer/pid.py`; [pytorch-optimizer reference](https://pytorch-optimizers.readthedocs.io/en/latest/optimizer/).

#### pnm

SGD with alternating positive and negative momentum. Momentum is a running history of gradients that smooths or combines directions across updates.

It is stored numerical state, not physical momentum. Longer history can reduce short-term noise and respond more slowly when the useful direction changes.

Alternating positive and negative momentum histories change the effective noise in the update. It stores more history than plain SGD. Keep the alternation and mixing settings explicit; a comparison with one momentum SGD run also changes state and the time response.

Its installed constructor defaults include betas = (0.9, 1.0); weight_decay = 0.0; eps = 1e-08. Source: installed `pytorch_optimizer/optimizer/pnm.py`; [pytorch-optimizer reference](https://pytorch-optimizers.readthedocs.io/en/latest/optimizer/).

#### prodigy

Adam with distance adaptive step sizes.

It estimates an adaptive scale related to distance travelled. The installed documentation recommends a nominal learning rate of one unless unstable; this is a different convention from a small Adam multiplier. The global schedule can still modulate that nominal value, so inspect both scales when reproducing a recipe.

Its installed constructor defaults include betas = (0.9, 0.999); weight_decay = 0.0; eps = 1e-08. Source: installed `pytorch_optimizer/optimizer/prodigy.py`; [pytorch-optimizer reference](https://pytorch-optimizers.readthedocs.io/en/latest/optimizer/).

#### qhadam

Adam with quasi-hyperbolic moment averaging.

The nu coefficients blend immediate gradient/magnitude information with exponential histories, separately from beta's memory lengths. This gives more control over the current-versus-past balance. Do not interpret nu as another learning rate; compare the blend at a stable rate and retain all four averaging settings.

Its installed constructor defaults include betas = (0.9, 0.999); weight_decay = 0.0; eps = 1e-08. Source: installed `pytorch_optimizer/optimizer/qhadam.py`; [pytorch-optimizer reference](https://pytorch-optimizers.readthedocs.io/en/latest/optimizer/).

#### qhm

SGD with quasi-hyperbolic momentum. Momentum is a running history of gradients that smooths or combines directions across updates. It is stored numerical state, not physical momentum. Longer history can reduce short-term noise and respond more slowly when the useful direction changes.

A quasi-hyperbolic blend mixes the current gradient with a conventional momentum average. Its nu controls that mixture and momentum controls the history length. These are separate levers, so two configurations with the same momentum need not have the same response.

Its installed constructor defaults include momentum = 0.0; weight_decay = 0.0. Source: installed `pytorch_optimizer/optimizer/qhm.py`; [pytorch-optimizer reference](https://pytorch-optimizers.readthedocs.io/en/latest/optimizer/).

#### racs

Row and Column Scaled SGD.

Rows and columns supply separate scaling statistics for matrix updates. Their structure can represent different scales along the two axes with less state than a fully dense preconditioner. Check which tensors use the matrix rule and how vector fallbacks are handled before comparing memory.

Its installed constructor defaults include beta = 0.9; alpha = 0.05; weight_decay = 0.0. Source: installed `pytorch_optimizer/optimizer/racs.py`; [pytorch-optimizer reference](https://pytorch-optimizers.readthedocs.io/en/latest/optimizer/).

#### radam

Rectified Adam. A running gradient-magnitude estimate gives different coordinates different effective step sizes.

The stabilizing epsilon prevents division by a very small scale. These statistics add state for the learned parameters and do not remove the need to choose a useful global rate.

Rectification changes the adaptive variance contribution during the early period when its estimate has little history. This is different from adding the page's warm-up schedule, although both affect initial updates. Inspect their combined behaviour rather than assuming rectification makes warm-up irrelevant.

Its installed constructor defaults include betas = (0.9, 0.999); weight_decay = 0.0; eps = 1e-08. Source: installed `pytorch_optimizer/optimizer/radam.py`; [pytorch-optimizer reference](https://pytorch-optimizers.readthedocs.io/en/latest/optimizer/).

#### ranger

RAdam with Lookahead and optional gradient centralization.

It already combines RAdam and Lookahead, with optional gradient centralization. Adding the page's Lookahead or centralization again can duplicate those mechanisms. Inspect the resolved stack and slow-weight settings; compare its components explicitly before treating the combined label as one indivisible improvement.

Its installed constructor defaults include betas = (0.95, 0.999); alpha = 0.5; weight_decay = 0.0. Source: installed `pytorch_optimizer/optimizer/ranger.py`; [pytorch-optimizer reference](https://pytorch-optimizers.readthedocs.io/en/latest/optimizer/).

#### ranger21

AdamW with positive negative momentum, gradient clipping, and Lookahead. Momentum is a running history of gradients that smooths or combines directions across updates.

It is stored numerical state, not physical momentum. Longer history can reduce short-term noise and respond more slowly when the useful direction changes.

It combines several mechanisms, including positive/negative momentum, clipping, Lookahead, normalization and an optional internal schedule. The external schedule and wrappers can overlap with those pieces. Inspect enabled constructor flags and total update horizon; this is a bundled recipe, not a controlled one-component replacement for AdamW.

Its installed constructor defaults include betas = (0.9, 0.999); weight_decay = 0.0001; eps = 1e-08. Source: installed `pytorch_optimizer/optimizer/ranger21.py`; [pytorch-optimizer reference](https://pytorch-optimizers.readthedocs.io/en/latest/optimizer/).

#### ranger25

The featured registry includes this name, but the installed optimizer lookup inspected for these notes does not resolve it. The current parameter-aware constructor path raises rather than substituting another optimizer; the older no-parameter path retains a fallback. Use the current metadata support report and resolved constructor, and do not claim Ranger25 ran merely because the legacy name was selected. Source: `bistro/optimizers.py` and installed optimizer lookup.

#### rmsprop

Implements RMSprop algorithm. A running gradient-magnitude estimate gives different coordinates different effective step sizes.

The stabilizing epsilon prevents division by a very small scale. These statistics add state for the learned parameters and do not remove the need to choose a useful global rate.

The running average of squared gradients sets a denominator; optional momentum smooths the resulting update, and centered changes the statistic toward a variance estimate. Alpha is the averaging coefficient here, not LoRA alpha. Compare constructor meanings rather than transferring similarly named controls across methods.

Its installed constructor defaults include alpha = 0.99; eps = 1e-08; weight_decay = 0. Source: installed `torch/optim/rmsprop.py`; [pytorch-optimizer reference](https://pytorch-optimizers.readthedocs.io/en/latest/optimizer/). On MLX this name selects its own implementation; its inspected defaults include alpha = 0.99; eps = 1e-08. These do not inherit the torch constructor's defaults. Source: [MLX optimizer reference](https://ml-explore.github.io/mlx/build/html/python/optimizers.html).

#### rose

Gradient updates scaled by row and column ranges.

The ranges along rows and columns determine scaling. A range measures spread between extrema, rather than an average square as in Adam. This makes tensor axes and outlying values relevant; inspect suitable shapes and stable rates on the actual learned factors.

Its installed constructor defaults include weight_decay = 0.0001. Source: installed `pytorch_optimizer/optimizer/rose.py`; [pytorch-optimizer reference](https://pytorch-optimizers.readthedocs.io/en/latest/optimizer/).

#### sara

AdamW updates on progressively refined masks of small magnitude weights.

Only weights below an initial magnitude threshold enter the refined update masks in this implementation. Its sparse eligibility affects both gradients and decay, while moment storage need not become proportionally sparse. Inspect masks and retained trainable roles before claiming a storage saving or an equivalent full update.

Its installed constructor defaults include betas = (0.9, 0.999); weight_decay = 0.01; eps = 1e-08. Source: installed `pytorch_optimizer/optimizer/sara.py`; [pytorch-optimizer reference](https://pytorch-optimizers.readthedocs.io/en/latest/optimizer/).

#### scalableshampoo

Shampoo with blockwise preconditioning and optional gradient grafting. Preconditioning changes the scale and direction of the gradient before the step.

Matrix-based versions estimate relationships between coordinates rather than scaling each one independently. Those estimates can add substantial state and matrix computation; measure them at the actual adapter or weight shapes.

Blocks limit the matrix size of Shampoo preconditioners; grafting borrows an update norm from another optimizer. Block size, inverse-root method and refresh interval trade matrix work against approximation. Check measured peak and step time, because preconditioner cost depends on shape, not just the count of learned values.

Its installed constructor defaults include betas = (0.9, 0.999); weight_decay = 0.0; nesterov = True. Source: installed `pytorch_optimizer/optimizer/shampoo.py`; [pytorch-optimizer reference](https://pytorch-optimizers.readthedocs.io/en/latest/optimizer/).

#### schedulefreeadamw

Schedule free AdamW with weighted parameter averaging. The method maintains related averaged parameter states rather than relying only on an externally decayed rate.

Training and evaluation can require switching which state is used. Those averages add memory and make correct trainer integration part of the method. Its installed constructor defaults include betas = (0.9, 0.999); weight_decay = 0.0; eps = 1e-08. The kit passes the selected learning rate and supported decay to its factory. It owns averaging and train/eval transitions; an external decay schedule can invalidate the intended schedule-free recipe. Source: installed `pytorch_optimizer/optimizer/schedulefree.py`; [pytorch-optimizer reference](https://pytorch-optimizers.readthedocs.io/en/latest/optimizer/).

#### schedulefreeradam

Schedule free RAdam with weighted parameter averaging. The method maintains related averaged parameter states rather than relying only on an externally decayed rate.

Training and evaluation can require switching which state is used. Those averages add memory and make correct trainer integration part of the method. Its installed constructor defaults include betas = (0.9, 0.999); weight_decay = 0.0; eps = 1e-08. The kit passes the selected learning rate and supported decay to its factory. It owns averaging and train/eval transitions; an external decay schedule can invalidate the intended schedule-free recipe. Source: installed `pytorch_optimizer/optimizer/schedulefree.py`; [pytorch-optimizer reference](https://pytorch-optimizers.readthedocs.io/en/latest/optimizer/).

#### schedulefreesgd

Schedule free SGD with weighted parameter averaging. The method maintains related averaged parameter states rather than relying only on an externally decayed rate.

Training and evaluation can require switching which state is used. Those averages add memory and make correct trainer integration part of the method. Its installed constructor defaults include momentum = 0.9; weight_decay = 0.0; eps = 1e-08. The kit passes the selected learning rate and supported decay to its factory. It owns averaging and train/eval transitions; an external decay schedule can invalidate the intended schedule-free recipe. Source: installed `pytorch_optimizer/optimizer/schedulefree.py`; [pytorch-optimizer reference](https://pytorch-optimizers.readthedocs.io/en/latest/optimizer/).

#### scion

Norm constrained updates using linear minimization oracles.

A linear minimization oracle chooses a direction compatible with a specified norm constraint. The norm choice changes the update geometry and parameter-scale assumptions. This is not ordinary gradient clipping: inspect those constraints and group roles before comparing rates with AdamW.

Its installed constructor defaults include momentum = 0.1; weight_decay = 0.0. Source: installed `pytorch_optimizer/optimizer/scion.py`; [pytorch-optimizer reference](https://pytorch-optimizers.readthedocs.io/en/latest/optimizer/).

#### scionlight

Variant of SCION that stores momentum in gradient buffers. Momentum is a running history of gradients that smooths or combines directions across updates.

It is stored numerical state, not physical momentum. Longer history can reduce short-term noise and respond more slowly when the useful direction changes.

It reuses gradient buffers to retain momentum between passes. A trainer that clears or replaces those buffers in the ordinary way can erase the intended history. Verify that lifecycle explicitly; the lighter persistent-state design depends on execution protocol, not just choosing this class.

Its installed constructor defaults include momentum = 0.1; weight_decay = 0.0. Source: installed `pytorch_optimizer/optimizer/scion.py`; [pytorch-optimizer reference](https://pytorch-optimizers.readthedocs.io/en/latest/optimizer/).

#### sgd

Implements stochastic gradient descent (optionally with momentum). Momentum is a running history of gradients that smooths or combines directions across updates.

It is stored numerical state, not physical momentum. Longer history can reduce short-term noise and respond more slowly when the useful direction changes.

Without momentum, each update follows the current gradient scaled by the rate. Momentum adds a persistent history; dampening and Nesterov alter that history's use. It is a transparent baseline, but the useful rate can differ from adaptive optimizers and gradients can vary greatly between coordinates.

Its installed constructor defaults include momentum = 0; weight_decay = 0; nesterov = False. Source: installed `torch/optim/sgd.py`; [pytorch-optimizer reference](https://pytorch-optimizers.readthedocs.io/en/latest/optimizer/). On MLX this name selects its own implementation; its inspected defaults include momentum = 0.0; weight_decay = 0.0; dampening = 0.0. These do not inherit the torch constructor's defaults. Source: [MLX optimizer reference](https://ml-explore.github.io/mlx/build/html/python/optimizers.html).

#### sgdp

SGD with projected updates for scale invariant weights.

Projection removes the radial component for eligible scale-invariant weights before an SGD-style step. It changes the update direction rather than selecting fewer trainable parameters. Inspect projection eligibility and decay rules; compare with ordinary SGD using the same momentum and rate convention.

Its installed constructor defaults include momentum = 0.0; weight_decay = 0.0; nesterov = False. Source: installed `pytorch_optimizer/optimizer/adamp.py`; [pytorch-optimizer reference](https://pytorch-optimizers.readthedocs.io/en/latest/optimizer/).

#### sgdsai

SGD with learning rate scaling from the initial gradient signal-to-noise ratio. A sign component retains whether a coordinate should rise or fall while discarding that particular estimate's amplitude.

The selected rate and remaining scale terms therefore become important. Do not reuse an AdamW rate and decay merely because both methods accept those argument names.

The initial gradient's estimated signal-to-noise ratio supplies a scale adjustment. This makes the initialization/first-batch conditions part of the optimizer experiment. Save data order and seed, and inspect how the scale is set before attributing a result to later adaptive behaviour.

Its installed constructor defaults include momentum = 0.9; weight_decay = 0.01; eps = 1e-08. Source: installed `pytorch_optimizer/optimizer/sgd.py`; [pytorch-optimizer reference](https://pytorch-optimizers.readthedocs.io/en/latest/optimizer/).

#### sgdw

SGD with optional decoupled weight decay.

The decay term is separate from the gradient/momentum history. This distinguishes it from adding an L2 penalty into SGD's gradient, especially with momentum. Keep the decay convention explicit when comparing with torch SGD or with AdamW.

Its installed constructor defaults include momentum = 0.0; weight_decay = 0.0; nesterov = False. Source: installed `pytorch_optimizer/optimizer/sgd.py`; [pytorch-optimizer reference](https://pytorch-optimizers.readthedocs.io/en/latest/optimizer/).

#### shampoo

Stochastic tensor optimization with matrix preconditioning. Preconditioning changes the scale and direction of the gradient before the step.

Matrix-based versions estimate relationships between coordinates rather than scaling each one independently. Those estimates can add substantial state and matrix computation; measure them at the actual adapter or weight shapes.

A matrix statistic along each tensor axis supplies a preconditioner, reshaping the gradient according to accumulated information. Matrix inverse roots add work and state that depend strongly on shape. Compare small factors and large projections separately rather than assuming one fixed memory cost per parameter.

Its installed constructor defaults include momentum = 0.0; weight_decay = 0.0. Source: installed `pytorch_optimizer/optimizer/shampoo.py`; [pytorch-optimizer reference](https://pytorch-optimizers.readthedocs.io/en/latest/optimizer/).

#### signsgd

Sign based SGD with optional momentum. A sign component retains whether a coordinate should rise or fall while discarding that particular estimate's amplitude.

The selected rate and remaining scale terms therefore become important. Do not reuse an AdamW rate and decay merely because both methods accept those argument names.

Only the sign of the chosen gradient or momentum direction sets each coordinate's update, so magnitudes do not scale steps as in plain SGD. The rate therefore has a different geometric meaning. Inspect zero gradients, momentum and decay, and use a retuned comparison.

Its installed constructor defaults include momentum = 0.9; weight_decay = 0.0. Source: installed `pytorch_optimizer/optimizer/sgd.py`; [pytorch-optimizer reference](https://pytorch-optimizers.readthedocs.io/en/latest/optimizer/).

#### simplifiedademamix

Adaptive updates that mix the current gradient with gradient momentum. Momentum is a running history of gradients that smooths or combines directions across updates.

It is stored numerical state, not physical momentum. Longer history can reduce short-term noise and respond more slowly when the useful direction changes.

The current gradient and an exponential history are mixed without the complete fast/slow construction of full AdEMAMix. The mixing coefficients define how immediately the method reacts. Keep the exact variant name and settings so a later comparison does not silently substitute the larger recipe.

Its installed constructor defaults include betas = (0.99, 0.95); weight_decay = 0.0; alpha = 0.0. Source: installed `pytorch_optimizer/optimizer/ademamix.py`; [pytorch-optimizer reference](https://pytorch-optimizers.readthedocs.io/en/latest/optimizer/).

#### sm3

Adaptive updates with memory efficient per dimension accumulators.

Per-axis accumulators approximate a coordinate-wise adaptive scale while avoiding a full second-moment tensor. The saving depends on tensor dimensions and any momentum buffer still stored. Check actual shapes and persistent allocations; a low-rank adapter may already have relatively small statistics.

Its installed constructor defaults include momentum = 0.0; beta = 0.0; eps = 1e-30. Source: installed `pytorch_optimizer/optimizer/sm3.py`; [pytorch-optimizer reference](https://pytorch-optimizers.readthedocs.io/en/latest/optimizer/).

#### soap

Adam updates in Shampoo preconditioner eigenbases. Preconditioning changes the scale and direction of the gradient before the step.

Matrix-based versions estimate relationships between coordinates rather than scaling each one independently. Those estimates can add substantial state and matrix computation; measure them at the actual adapter or weight shapes.

It rotates gradient information into Shampoo-derived eigenbases, performs Adam-style adaptation there, and transforms the update back. Updating those bases costs matrix work. Preconditioning frequency and dimension limits determine when that cost occurs, so compare whole-run time rather than only steady cheap steps.

Its installed constructor defaults include betas = (0.95, 0.95); weight_decay = 0.01; eps = 1e-08. Source: installed `pytorch_optimizer/optimizer/soap.py`; [pytorch-optimizer reference](https://pytorch-optimizers.readthedocs.io/en/latest/optimizer/).

#### sophiag

The kit's SophiaG-inspired optimizer uses an EMA of squared observed gradients as a curvature proxy and clips the preconditioned update. It does not run the paper's separate sampled-label Gauss–Newton refresh. Treat this as a local approximation and compare with AdamW; do not report it as an exact Sophia reproduction. Source: `bistro/optimizers.py`.

#### sophiah

Clipped second-order updates using Hutchinson Hessian estimates. Curvature describes how the gradient changes as parameters move.

Estimating it requires more information than an ordinary first-order gradient, with extra work and assumptions. Its estimate can be noisy, so the required refresh procedure matters as much as the optimizer name.

The installed class estimates curvature with Hutchinson probes, requiring a differentiable gradient graph or externally supplied Hessian estimates. Its clipped curvature-scaled update is not enabled by an ordinary backward call. The matching refresh protocol must exist before interpreting a run as Sophia-H.

Its installed constructor defaults include betas = (0.96, 0.99); weight_decay = 0.0; eps = 1e-12. This method needs Hessian information; the ordinary first-order trainer loop does not establish that requirement is satisfied. Source: installed `pytorch_optimizer/optimizer/sophia.py`; [pytorch-optimizer reference](https://pytorch-optimizers.readthedocs.io/en/latest/optimizer/).

#### spam

Adam with sparse update masks, gradient spike clipping, and momentum resets. Momentum is a running history of gradients that smooths or combines directions across updates.

It is stored numerical state, not physical momentum. Longer history can reduce short-term noise and respond more slowly when the useful direction changes.

Sparse update masks, gradient spike handling and periodic momentum resets all affect the optimizer's trajectory. Mask density does not automatically mean the base weights or all statistics become sparse. Inspect reset intervals and actual allocations, and compare answers as well as the smoothed loss curve.

Its installed constructor defaults include betas = (0.9, 0.999); weight_decay = 0.0; eps = 1e-06. Source: installed `pytorch_optimizer/optimizer/spam.py`; [pytorch-optimizer reference](https://pytorch-optimizers.readthedocs.io/en/latest/optimizer/).

#### spectralsphere

Matrix updates with a spectral tangent constraint.

The installed method accepts dense real two-dimensional matrices and uses leading singular vectors with a bisection-solved constraint. Biases, scalars and unsupported shapes need a different group. A generic all-parameter optimizer list does not establish those restrictions for the model.

Its installed constructor defaults include momentum = 0.9; weight_decay = 0.01; nesterov = True. Source: installed `pytorch_optimizer/optimizer/sso.py`; [pytorch-optimizer reference](https://pytorch-optimizers.readthedocs.io/en/latest/optimizer/).

#### splus

Adaptive updates with matrix whitening and gradient momentum. Preconditioning changes the scale and direction of the gradient before the step.

Matrix-based versions estimate relationships between coordinates rather than scaling each one independently. Those estimates can add substantial state and matrix computation; measure them at the actual adapter or weight shapes.

Matrix whitening rescales correlated directions before combining gradient momentum. It involves matrix statistics and transforms rather than only coordinate-wise denominators. Inspect admitted shapes, refresh settings and measured step time; whitening optimizer updates does not imply whitening the model's stored activations.

Its installed constructor defaults include betas = (0.9, 0.999); weight_decay = 0.01; eps = 1e-30. Source: installed `pytorch_optimizer/optimizer/splus.py`; [pytorch-optimizer reference](https://pytorch-optimizers.readthedocs.io/en/latest/optimizer/).

#### srmm

Stochastic regularized majorization-minimization with weakly convex and multi convex surrogates.

Each update minimizes a regularized surrogate constructed from stochastic information. Weakly convex and multi-convex surrogate modes make different assumptions about that local problem. Retain the exact mode and constants; minimizing a local surrogate is not proof of global optimality or better language-model answers.

Its installed constructor defaults include beta = 0.5. Its loss/closure or repeated-evaluation requirements need a compatible trainer loop; a successful constructor does not establish support. Source: installed `pytorch_optimizer/optimizer/srmm.py`; [pytorch-optimizer reference](https://pytorch-optimizers.readthedocs.io/en/latest/optimizer/).

#### stableadamw

AdamW with update clipping and optional low precision Kahan summation.

It clips the proposed adaptive update and can use Kahan summation, which tracks a compensation for rounding error in low-precision additions. The compensation costs state. This is distinct from clipping the raw gradient; inspect both when combining it with the page's norm threshold.

Its installed constructor defaults include betas = (0.9, 0.99); weight_decay = 0.01; eps = 1e-08. Source: installed `pytorch_optimizer/optimizer/adamw.py`; [pytorch-optimizer reference](https://pytorch-optimizers.readthedocs.io/en/latest/optimizer/).

#### stablespam

Adam with adaptive gradient scaling, spike clipping, and momentum resets. Momentum is a running history of gradients that smooths or combines directions across updates.

It is stored numerical state, not physical momentum. Longer history can reduce short-term noise and respond more slowly when the useful direction changes.

Adaptive gradient scaling, spike clipping and momentum resets each have their own time constants. These can smooth or suppress an observed spike without correcting a bad training row. Inspect when resets occur and compare held-out outputs, not only a calmer numeric curve.

Its installed constructor defaults include betas = (0.9, 0.999); weight_decay = 0.0; eps = 1e-08. Source: installed `pytorch_optimizer/optimizer/spam.py`; [pytorch-optimizer reference](https://pytorch-optimizers.readthedocs.io/en/latest/optimizer/).

#### swats

Adaptive updates that switch from Adam to SGD.

An adaptive criterion triggers a transition from Adam-style updates to SGD. A short run may never reach it, so inspect the actual transition event before claiming to have tested the SGD regime. Both the early adaptive phase and later momentum settings belong in the result.

Its installed constructor defaults include betas = (0.9, 0.999); weight_decay = 0.0; nesterov = False. Source: installed `pytorch_optimizer/optimizer/swats.py`; [pytorch-optimizer reference](https://pytorch-optimizers.readthedocs.io/en/latest/optimizer/).

#### tam

SGD with gradient momentum alignment scaling. Momentum is a running history of gradients that smooths or combines directions across updates.

It is stored numerical state, not physical momentum. Longer history can reduce short-term noise and respond more slowly when the useful direction changes.

Gradient–momentum alignment scales the incoming direction: agreement and disagreement are treated differently. This is a numerical history rule, not evidence about whether a training example is useful. Compare its alignment control and rate with the same SGD momentum baseline.

Its installed constructor defaults include momentum = 0.9; decay_rate = 0.9; weight_decay = 0.0. Source: installed `pytorch_optimizer/optimizer/tam.py`; [pytorch-optimizer reference](https://pytorch-optimizers.readthedocs.io/en/latest/optimizer/).

#### tiger

Sign based updates with a single gradient momentum buffer. A sign component retains whether a coordinate should rise or fall while discarding that particular estimate's amplitude.

The selected rate and remaining scale terms therefore become important. Do not reuse an AdamW rate and decay merely because both methods accept those argument names.

A single smoothed gradient buffer supplies a sign direction. It reduces moment state compared with Adam while giving a different per-coordinate step geometry. Its useful rate/decay combination should be tested separately; fewer stored buffers do not guarantee lower peak activation memory or better quality.

Its installed constructor defaults include beta = 0.965; weight_decay = 0.01. Source: installed `pytorch_optimizer/optimizer/tiger.py`; [pytorch-optimizer reference](https://pytorch-optimizers.readthedocs.io/en/latest/optimizer/).

#### vsgd

SGD with variational gradient estimates.

A variational estimate combines noisy observed gradients with maintained statistical information. The estimated gradient, rather than the latest observation alone, supplies the step. Inspect its prior/variance controls and early behaviour; that numerical uncertainty is unrelated to a model's calibrated confidence in its answers.

Its installed constructor defaults include weight_decay = 0.0; eps = 1e-08. Source: installed `pytorch_optimizer/optimizer/sgd.py`; [pytorch-optimizer reference](https://pytorch-optimizers.readthedocs.io/en/latest/optimizer/).

#### yogi

Adaptive updates with sign controlled second moment accumulation. A sign component retains whether a coordinate should rise or fall while discarding that particular estimate's amplitude.

The selected rate and remaining scale terms therefore become important. Do not reuse an AdamW rate and decay merely because both methods accept those argument names.

The sign of the discrepancy between a squared gradient and the current second-moment estimate controls how that estimate changes. This can prevent its denominator from growing in the same way as an ordinary exponential average. Compare epsilon and rate deliberately, keeping decay conventions fixed.

Its installed constructor defaults include betas = (0.9, 0.999); weight_decay = 0.0; eps = 0.001. Source: installed `pytorch_optimizer/optimizer/yogi.py`; [pytorch-optimizer reference](https://pytorch-optimizers.readthedocs.io/en/latest/optimizer/).

#### torch_adadelta

Rescale gradients using running averages of squared gradients and squared parameter updates. This reduces dependence on a single raw gradient scale, but its rate, decay coefficient and epsilon still affect learning. It stores adaptive state for learned parameters. This ID selects `torch.optim.Adadelta` directly. Inspected defaults: rho = 0.9; eps = 1e-06; weight_decay = 0. Constructor availability alone does not establish the training-loop protocol or gradient layout is supported. Source: [PyTorch optimizer reference](https://docs.pytorch.org/docs/stable/optim.html).

#### torch_adafactor

Approximate a large matrix's second-moment statistics using row and column factors, reducing persistent state relative to a full per-entry second-moment table. Torch's implementation and update clipping/rate rules differ from similarly named external implementations. This ID selects `torch.optim.Adafactor` directly. Inspected defaults: eps = [None, 0.001]; weight_decay = 0.0. Constructor availability alone does not establish the training-loop protocol or gradient layout is supported. Source: [PyTorch optimizer reference](https://docs.pytorch.org/docs/stable/optim.html).

#### torch_adagrad

Accumulate squared gradients so frequently updated coordinates receive smaller effective steps. The accumulator keeps growing, which can slow later learning. It is often relevant to sparse or unevenly updated coordinates, but the actual gradient layout must be supported. This ID selects `torch.optim.Adagrad` directly. Inspected defaults: weight_decay = 0; eps = 1e-10. Constructor availability alone does not establish the training-loop protocol or gradient layout is supported. Source: [PyTorch optimizer reference](https://docs.pytorch.org/docs/stable/optim.html).

#### torch_adam

Maintain running first- and second-moment gradient statistics and use them to scale updates coordinate by coordinate. Momentum smooths direction, while the second moment adjusts scale. Weight-decay behaviour differs from the separately named AdamW implementation. This ID selects `torch.optim.Adam` directly. Inspected defaults: betas = [0.9, 0.999]; eps = 1e-08; weight_decay = 0. Constructor availability alone does not establish the training-loop protocol or gradient layout is supported. Source: [PyTorch optimizer reference](https://docs.pytorch.org/docs/stable/optim.html).

#### torch_adamax

Use Adam-style direction averaging with an exponentially weighted infinity-norm scale instead of Adam's ordinary second-moment denominator. This changes how large gradient coordinates govern normalization. Keep its own constructor defaults when establishing a baseline. This ID selects `torch.optim.Adamax` directly. Inspected defaults: betas = [0.9, 0.999]; eps = 1e-08; weight_decay = 0. Constructor availability alone does not establish the training-loop protocol or gradient layout is supported. Source: [PyTorch optimizer reference](https://docs.pytorch.org/docs/stable/optim.html).

#### torch_adamw

Use Adam's adaptive moments with decoupled weight decay, so shrinkage is applied separately from the moment estimates. It is a clear reference for adapter training. Its state still scales with trainable parameters, even when the base checkpoint is frozen. This ID selects `torch.optim.AdamW` directly. Inspected defaults: betas = [0.9, 0.999]; eps = 1e-08; weight_decay = 0.01. Constructor availability alone does not establish the training-loop protocol or gradient layout is supported. Source: [PyTorch optimizer reference](https://docs.pytorch.org/docs/stable/optim.html).

#### torch_asgd

Use averaged stochastic gradient descent, retaining an average of parameter iterates according to torch's decay and averaging-start rules. The average can smooth trajectories but adds state. This is different from the external optimizer named ASGD, which uses a local-smoothness adaptation rule. This ID selects `torch.optim.ASGD` directly. Inspected defaults: weight_decay = 0. Constructor availability alone does not establish the training-loop protocol or gradient layout is supported. Source: [PyTorch optimizer reference](https://docs.pytorch.org/docs/stable/optim.html).

#### torch_lbfgs

Approximate inverse curvature using a history of parameter/gradient differences. Torch LBFGS needs a closure to reevaluate the objective during its step and can perform multiple evaluations. The ordinary gradient-only trainer protocol does not supply that requirement; respect the metadata support flag. This ID selects `torch.optim.LBFGS` directly. Inspected defaults: . Constructor availability alone does not establish the training-loop protocol or gradient layout is supported. Source: [PyTorch optimizer reference](https://docs.pytorch.org/docs/stable/optim.html).

#### torch_muon

Transform momentum updates for eligible matrices using Newton–Schulz orthogonalization. The transformation redistributes singular directions and adds matrix work. Torch's constructor requires suitable tensor dimensions; the shared factory's special grouping for the unprefixed Muon does not automatically apply to this distinct ID. This ID selects `torch.optim.Muon` directly. Inspected defaults: weight_decay = 0.1; momentum = 0.95; eps = 1e-07. Constructor availability alone does not establish the training-loop protocol or gradient layout is supported. Source: [PyTorch optimizer reference](https://docs.pytorch.org/docs/stable/optim.html).

#### torch_nadam

Combine Adam-style adaptive scaling with a Nesterov-related momentum construction. This changes the direction estimate rather than adding another model capability. Use the implementation's own momentum schedule and decay options in a comparison. This ID selects `torch.optim.NAdam` directly. Inspected defaults: betas = [0.9, 0.999]; eps = 1e-08; weight_decay = 0. Constructor availability alone does not establish the training-loop protocol or gradient layout is supported. Source: [PyTorch optimizer reference](https://docs.pytorch.org/docs/stable/optim.html).

#### torch_radam

Adjust Adam's early adaptive update according to the effective variance estimate of its second-moment history. This rectification changes early steps but is not a replacement for selecting a sensible rate or checking validation. This ID selects `torch.optim.RAdam` directly. Inspected defaults: betas = [0.9, 0.999]; eps = 1e-08; weight_decay = 0. Constructor availability alone does not establish the training-loop protocol or gradient layout is supported. Source: [PyTorch optimizer reference](https://docs.pytorch.org/docs/stable/optim.html).

#### torch_rmsprop

Normalize gradients using an exponential average of their squares, with optional centering and momentum under torch's constructor. These options add or change persistent state. Its epsilon convention and effective step scale can differ from other libraries' RMSprop. This ID selects `torch.optim.RMSprop` directly. Inspected defaults: eps = 1e-08; weight_decay = 0; momentum = 0. Constructor availability alone does not establish the training-loop protocol or gradient layout is supported. Source: [PyTorch optimizer reference](https://docs.pytorch.org/docs/stable/optim.html).

#### torch_rprop

Adapt a separate step size for each coordinate according to agreement or reversal of successive gradient signs. It discards gradient magnitude in that sign decision. This is a distinct update rule from SGD and can behave poorly with noisy minibatch signs. This ID selects `torch.optim.Rprop` directly. Inspected defaults: . Constructor availability alone does not establish the training-loop protocol or gradient layout is supported. Source: [PyTorch optimizer reference](https://docs.pytorch.org/docs/stable/optim.html).

#### torch_sgd

Take a step along the negative gradient, optionally using momentum and the constructor's supported Nesterov/dampening rules. It is simple and can use little state without momentum, but usually needs its own rate and schedule tuning rather than an AdamW rate. This ID selects `torch.optim.SGD` directly. Inspected defaults: momentum = 0; weight_decay = 0. Constructor availability alone does not establish the training-loop protocol or gradient layout is supported. Source: [PyTorch optimizer reference](https://docs.pytorch.org/docs/stable/optim.html).

#### torch_sparseadam

Apply masked Adam-style updates to parameters receiving supported sparse-layout gradients. This does not make dense adapter gradients sparse. The selected model and trainer must actually supply the required layout, so inspect support and run a small compatibility check. This ID selects `torch.optim.SparseAdam` directly. Inspected defaults: betas = [0.9, 0.999]; eps = 1e-08. Constructor availability alone does not establish the training-loop protocol or gradient layout is supported. Source: [PyTorch optimizer reference](https://docs.pytorch.org/docs/stable/optim.html).

### atelier.scheduler
The learning-rate scheduler shapes the trajectory $\eta_t$ across step $t = 1 \dots T$: warming up from near zero to `learning_rate` and decaying toward `min_lr`.

Applying the full peak learning rate $\eta_{\max}$ on step 1 when AdamW's second-moment buffer $v_0 = 0$ is still uncalibrated causes a large initial jump that can corrupt pretrained attention heads before momentum stabilizes. A learning-rate schedule solves both ends of the trajectory: first it ramps $\eta_t$ linearly from $0$ to $\eta_{\max}$ over the warmup fraction (`warmup`), and then it anneals $\eta_t$ down toward `min_lr` so late updates settle into a flat minimum instead of bouncing around the valley walls. `cosine` annealing decreases slowly in the middle of the run and smoothly flattens at the end, making it the default across LLM fine-tuning. `warmup_stable_decay (WSD)` (`Hu et al., 2024`) holds $\eta_t = \eta_{\max}$ constant for 80% of the run and decays rapidly in the final 20%, which is ideal when you might checkpoint and extend a run without knowing the final step count $T$ in advance. `rex (Reflected Exponential)` spends more time near peak LR than `linear` before dropping sharply at the end.

Typical: `cosine` for fixed-horizon SFT, DPO, and GRPO runs; `warmup_stable_decay (WSD)` when checkpointing along open-ended runs.
Source: Wolf et al., *Transformers Optimizer Schedules Reference* (2024), [Transformers schedules](https://huggingface.co/docs/transformers/main/en/main_classes/optimizer_schedules).

#### cosine

After the supported warm-up phase, decrease the rate along a half cosine over the planned updates. This slows the final changes smoothly. The MLX and torch factories have different construction paths, so inspect discrete update values for a short run.

#### linear

After warm-up, decrease the rate along a straight line toward its endpoint. It is an easy baseline for a fixed update budget. Changing the budget changes the slope even when the initial rate is unchanged.

#### rex (Reflected Exponential)

Use the installed reflected-exponential schedule with the selected rate as maximum and one percent of it as minimum in the current torch constructor. It changes the shape of decay over the planned updates. Construction errors are surfaced; the current factory does not silently replace it with cosine.

#### warmup_stable_decay (WSD)

Request a rise, a stable-rate phase and a final decay. The current torch factory assigns roughly the last quarter to decay and uses five percent of the maximum as its floor. Short-run rounding can materially alter these proportions; read the preview.

#### chebyshev

Use the installed fractal ordering of reciprocal Chebyshev-node multipliers. The torch factory passes the update budget through the library's num_epochs argument; it does not set the selected learning rate as a hard maximum. Multipliers can exceed one, so inspect the actual curve before using an otherwise familiar rate.

#### cosine_annealing_with_warmup

Request a cosine cycle preceded by warm-up through the library scheduler. The current factory makes the first cycle span the planned run and sets a one-percent minimum. Verify the first and final update rates on short runs.

#### cosine_annealing_with_warm_restart

Use torch cosine warm restarts, with the first period about half the planned updates and a one-percent rate floor. The current constructor does not add a separate warm-up ramp to this entry. Inspect boundary steps because a restart deliberately returns to a larger rate.

#### one_cycle

Use torch's OneCycleLR with the selected rate as its maximum and momentum cycling disabled. The rate rises and falls within the planned update budget; other phase settings follow the installed constructor defaults. Inspect the exact discrete curve, especially for very short runs.

#### poly

Request polynomial decay through the installed library, with warm-up and a one-percent minimum set by the factory. The polynomial exponent follows the library defaults. Verify the resolved endpoint and budget before comparing it with linear decay.

#### proportion

This registry entry is not a learning-rate schedule: the library's Proportion utility maps a learning rate to another value. The current torch factory rejects it with an explicit explanation. Choose a real schedule; do not treat this selection as a cosine fallback or a usable proportional decay.

#### cyclic

Use torch CyclicLR with a one-percent base rate, the selected rate as maximum, up/down spans of roughly a quarter of the run each, and momentum cycling disabled. It repeatedly changes the rate rather than only decaying it. Inspect actual update values and distinguish this from cosine restarts.

#### constant

Use the constant schedule on torch, which ignores a separate warm-up share. The MLX configuration can add its own rising warm-up before the constant portion when a nonzero share is requested. State backend and warm-up explicitly when comparing a supposedly constant-rate experiment.

#### constant_with_warmup

Increase the rate over warm-up, then retain it instead of decaying. This can separate the effect of the initial ramp from later decay. Zero warm-up is supported; inspect rounding and the resolved ramp count for a very short run.

### atelier.warmup
This parameter sets the linear warmup duration at the start of training: values in $(0, 1)$ specify a fraction of total steps $T$, while integers $\ge 1$ specify exact warmup steps.

During the first $T_{\text{warm}}$ updates of adaptive optimizers (`AdamW`, `Sophia`, `AdEMAMix`, `Lion`), the exponential moving average of squared gradients $v_t = \beta_2 v_{t-1} + (1 - \beta_2) g_t^2$ has seen only a handful of minibatches, so its bias-corrected denominator $\sqrt{\hat{v}_t}$ has high variance. Linear warmup scales the step size linearly from $0$ up to $\eta_{\max}$ over the first $T_{\text{warm}}$ steps:

$$\eta_t = \eta_{\max} \cdot \frac{t}{T_{\text{warm}}}, \qquad 1 \le t \le T_{\text{warm}}$$

Here $T_{\text{warm}} = \lfloor w \cdot T \rfloor$ when `warmup` $w \in (0, 1)$, or $T_{\text{warm}} = w$ when $w \ge 1$. Even 5–10 warmup steps give $v_t$ enough minibatch samples to calibrate per-coordinate scales before $\eta_t$ reaches peak value. On preference and RL runs (`DPO`, `ORPO`, `GRPO`), where early gradient spikes can flip log-ratio signs permanently, set `warmup = 0.05` to `0.10` ($5\%$–$10\%$ of total steps). Warmup protects early steps.

Typical: `0.03`–`0.05` ($3\%$–$5\%$ of total steps) for SFT/CPT; `0.05`–`0.10` ($5\%$–$10\%$) for DPO, ORPO, and GRPO.
Source: Loshchilov & Hutter, *Decoupled Weight Decay Regularization* (2017), [arXiv:1711.05101](https://arxiv.org/abs/1711.05101).

### atelier.weight_decay
Decoupled weight decay ($\lambda$) shrinks trainable weights toward zero by a factor of $(1 - \eta_t \lambda)$ on every optimizer step to bound parameter norms.

In decoupled weight decay (`AdamW`, `Loshchilov & Hutter, 2017`), the $L_2$ penalty is applied directly to the parameter tensor $\theta_t$ rather than added into the gradient $g_t$ before variance normalization:

$$\theta_{t+1} = \theta_t - \eta_t \!\left(\frac{\hat{m}_t}{\sqrt{\hat{v}_t} + \epsilon} + \lambda \theta_t\right)$$

Here $\lambda$ is `weight_decay` and $\eta_t$ is the current learning rate. Decoupling $\lambda \theta_t$ from $\sqrt{\hat{v}_t}$ ensures that coordinates with large historical gradients still receive the full regularization decay rate $\eta_t \lambda$; on 1D normalization scales (`RMSNorm` weights) and biases, weight decay is automatically excluded so layer norms stay near $1.0$. For LoRA adapters (where $B$ starts at zero and the run lasts only a few hundred steps), a mild $\lambda = 0.01$ keeps $B$ and $A$ norms bounded without fighting task adaptation; for `Lion` or multi-epoch full-weight runs, raise $\lambda$ to $0.05$–$0.1$ to prevent weight norm inflation. Decoupled decay bounds weight growth.

Typical: `0.01` for standard AdamW LoRA runs; `0.05`–`0.1` for Lion or multi-epoch full fine-tuning.
Source: Loshchilov & Hutter, *Decoupled Weight Decay Regularization (AdamW)* (2017), [arXiv:1711.05101](https://arxiv.org/abs/1711.05101).

### atelier.max_grad_norm
Global gradient norm clipping rescales the entire gradient vector $g$ whenever its Euclidean norm $\|g\|_2$ exceeds this threshold $\tau$ ($0$ disables clipping).

Before the optimizer takes a step, global norm clipping computes the total $L_2$ norm of all trainable parameter gradients across every adapted layer, $\|g\|_2 = \sqrt{\sum_i \|g_i\|_F^2}$, and rescales $g$ if $\|g\|_2 > \tau$:

$$g \leftarrow g \cdot \min\!\left(1, \; \frac{\tau}{\|g\|_2 + 10^{-6}}\right)$$

Here $\tau$ is `max_grad_norm` (`1.0` by default). Because the same scalar factor $\tau / \|g\|_2$ multiplies every parameter's gradient simultaneously, global norm clipping preserves the exact direction of the gradient vector in parameter space while preventing an outlier minibatch; such as a corrupted formatting row, a very short 2-token response, or a steep DPO log-ratio spike; from catapulting the weights out of the basin of attraction. Watch the live gradient norm curve in the ATELIER dashboard: if $\|g\|_2$ sits near $0.2$–$0.8$ on normal steps and occasionally spikes to $5.0$, `max_grad_norm = 1.0` catches those spikes cleanly. Keep at `1.0`.

Typical: `1.0` for SFT, CPT, and DPO; `0.5`–`1.0` for online RL (`GRPO`, `PPO`, `RLOO`).
Source: Pascanu, Mikolov & Bengio, *On the Difficulty of Training Recurrent Neural Networks* (2013), [PyTorch optimizer reference](https://docs.pytorch.org/docs/stable/optim.html).

### atelier.label_smoothing
Label smoothing ($\varepsilon_{\text{ls}} \in [0, 0.2]$) replaces the hard one-hot target distribution in supervised cross-entropy with $(1 - \varepsilon_{\text{ls}})$ on the target token and $\varepsilon_{\text{ls}} / V$ across the vocabulary.

Under standard cross-entropy ($\varepsilon_{\text{ls}} = 0$), the loss is minimized only when the target token logit $z_{y_t} \to +\infty$ relative to all other tokens, which can push a fine-tuned model toward overconfident, low-entropy distributions on small datasets. With label smoothing $\varepsilon_{\text{ls}} > 0$, the target cross-entropy mixes the point mass on $y_t$ with a uniform distribution over the $V$-token vocabulary:

$$\mathcal{L}_{\text{LS}} = (1 - \varepsilon_{\text{ls}})\bigl(-\log p_\theta(y_t \mid x_{<t})\bigr) + \frac{\varepsilon_{\text{ls}}}{V} \sum_{v=1}^{V} \bigl(-\log p_\theta(v \mid x_{<t})\bigr)$$

Here $\varepsilon_{\text{ls}}$ is `label_smoothing` and $V$ is vocabulary size.

Notice the trade-off on modern 150,000-token vocabularies (`Qwen3`): assigning $\varepsilon_{\text{ls}} = 0.1$ spreads $10\%$ of probability mass across 150,000 completely unrelated subwords and foreign-script tokens, which raises baseline perplexity and softens exact stop-token (`<|im_end|>`) and JSON delimiter probabilities! Leave `label_smoothing = 0.0` for tool calling, code, math, and standard instruction SFT; use `0.05`–`0.1` only on narrow classification or multi-epoch noisy dialogue sets where logit overconfidence is severe.

Typical: `0.0` (disabled) for general instruction SFT, code, and tool use; `0.05` only when regularizing multi-epoch noisy dialogue.
Source: Guo et al., *On Calibration of Modern Neural Networks* (2017), [arXiv:1706.04599](https://arxiv.org/abs/1706.04599).

### atelier.meta_wrapper
This selector wraps the base PyTorch optimizer inside a higher-order trajectory stabilizer: `Lookahead`, `OrthoGrad` (orthogonal gradient projection), or `TRAC` (parameter-free meta-tuner).

A meta-wrapper sits around your chosen inner optimizer (`AdamW`, `Lion`, `Muon`) and transforms either the incoming gradients before `step()` or the parameter trajectory across every $k$ inner steps. `Lookahead (k=5, α=0.5)` (`Zhang et al., 2019`) maintains a slow-moving copy of the trainable weights $\phi$ and every $k = 5$ inner steps interpolates $\phi \leftarrow \phi + 0.5(\theta - \phi)$, damping high-frequency oscillations in narrow loss valleys at the cost of one extra copy of adapter weights in RAM. `OrthoGrad` projects out the component of each layer's gradient $g$ that is parallel to the current weight vector $w$ ($g_\perp = g - \frac{\langle g, w\rangle}{\|w\|^2} w$), preventing pure radial weight-scale blowup without losing angular feature updates. `TRAC` adapts step-size scaling online using parameter-free regret bounds. Wrappers apply on the PyTorch trainer path. Leave on `none` for baseline runs, and test `Lookahead` when validation loss oscillates between checkpoints.

Typical: `none` for standard runs; `Lookahead (k=5, α=0.5)` or `OrthoGrad` when stabilizing noisy PyTorch trajectories.
Source: Zhang et al., *Lookahead Optimizer: k steps forward, 1 step back* (2019), [arXiv:1907.08610](https://arxiv.org/abs/1907.08610).

#### none

Use the base optimizer directly, with any separately selected clipping, schedule and gradient centralisation. This is the clearest reference for assessing a wrapper.

#### Lookahead (k=5, α=0.5)

Maintain slow weights alongside the base optimizer's fast weights. Every five updates, move the slow weights halfway toward the fast weights and synchronize. This adds a parameter-sized copy and can smooth trajectories, but changes the optimization dynamics. Source: [Zhang et al., Lookahead](https://arxiv.org/abs/1907.08610).

#### OrthoGrad (Orthogonal Gradients)

Remove the component of a gradient parallel to the current parameter vector and rescale according to the wrapper's rule before the base step. This changes update direction; it does not orthogonalize attention weights or replace the base optimizer. Avoid wrapping an optimizer that already performs the same transformation. Source: installed pytorch-optimizer OrthoGrad implementation.

#### TRAC (Parameter-Free Meta-Tuner)

Wrap the base optimizer with an online scale-tuning procedure. "Parameter-free" describes the tuner's construction, not an absence of a base learning rate, memory or design assumptions. It introduces state and changes the update path, so compare against the same base optimizer and schedule. Source: installed pytorch-optimizer TRAC implementation.

### atelier.grad_central
When enabled on PyTorch runs, Gradient Centralization (`Yong et al., 2020`) subtracts the row-wise mean from each 2D weight matrix gradient before the optimizer step.

For every trainable 2D weight matrix $W \in \mathbb{R}^{m \times n}$ (such as LoRA factor $A \in \mathbb{R}^{r \times n}$ or $B \in \mathbb{R}^{m \times r}$, or dense linear layers), Gradient Centralization projects each output row's gradient vector $g_i \in \mathbb{R}^{n}$ onto the zero-mean hyperplane orthogonal to the all-ones vector $\mathbf{1}$:

$$\tilde{g}_{i,j} = g_{i,j} - \frac{1}{n} \sum_{k=1}^{n} g_{i,k}$$

Here $g_{i,j}$ is the raw partial derivative $\frac{\partial \mathcal{L}}{\partial W_{i,j}}$ and $\tilde{g}_{i,j}$ is the centralized gradient handed to the optimizer. Removing the mean shift across input coordinates is a projected second-order constraint that bounds weight row sums, smooths the optimization surface, and prevents mean-drift spikes in deep residual stacks; at virtually zero extra memory or compute cost (one fast `.mean(dim=-1, keepdim=True)` subtraction per matrix). Centralization costs zero extra RAM. Turn it on when training high-rank adapters or full weights with aggressive learning rates on PyTorch.

Typical: Off (`False`) by default; turn on (`True`) to smooth gradient norms on PyTorch adapter or full-weight runs.
Source: Yong et al., *Gradient Centralization: A New Optimization Technique for Deep Neural Networks* (2020), [arXiv:2004.01461](https://arxiv.org/abs/2004.01461).

### atelier.also_pi_lr
When the optimizer is set to `ALSO (All-Layers Second-Order)`, this parameter sets the inner learning rate $\eta_\pi$ used to update the auxiliary subspace policy distribution.

In `CPUALSO` (`bistro/optimizers.py`), layer updates are guided by a lightweight second-order subspace policy $\pi$ that tracks curvature directions across training steps; this dial sets the step size $\eta_\pi$ for updating that auxiliary distribution on each step; leave at the default `1e-3` unless you are explicitly tuning `ALSO` dynamics.

Typical: `0.001` (`1e-3`) when `optimizer` is set to `ALSO (All-Layers Second-Order)`.
Source: pytorch-optimizer Contributors, *Optimizer Reference & Hyperparameters* (2024), [pytorch-optimizer documentation](https://pytorch-optimizers.readthedocs.io/en/latest/optimizer/).

### atelier.also_pi_kl
When the optimizer is set to `ALSO (All-Layers Second-Order)`, this coefficient $\tau_{\text{KL}}$ regularizes how far the auxiliary subspace policy may move on a single step.

Just as KL regularization prevents policy collapse in RL, `also_pi_kl` bounds the per-step KL divergence of `CPUALSO`'s internal curvature distribution so noisy single-batch Hessians do not flip the preconditioning axes abruptly. Keep at `0.01` when running `ALSO`. If curvature estimates fluctuate wildly on small micro-batches (`batch_size = 1`), raising `also_pi_kl` to `0.05` stiffens the subspace distribution so preconditioned step directions evolve smoothly across consecutive optimizer updates.

Typical: `0.01` when `optimizer` is set to `ALSO (All-Layers Second-Order)`.
Source: pytorch-optimizer Contributors, *Optimizer Reference & Hyperparameters* (2024), [pytorch-optimizer documentation](https://pytorch-optimizers.readthedocs.io/en/latest/optimizer/).

### atelier.precision
This selector sets the floating-point compute precision (`auto`, `bfloat16`, `float16`, or `float32`) used for forward activations and backward gradients during training.

Training precision governs memory footprint and numerical range across forward activations and backward gradients. `bfloat16` (1 sign, 8 exponent, 7 mantissa bits) matches the full exponent range of `float32` ($\sim 10^{-38}$ to $3.4 \times 10^{38}$), so deep residual streams and large attention logits avoid overflow without loss scaling while cutting activation storage in half. On Colab Tesla T4 (`sm75`), hardware `bfloat16` tensor cores do not exist; IEEE `float16` (5 exponent, 10 mantissa bits) is paired with dynamic `GradScaler` loss scaling so small gradients survive backward passes instead of underflowing to zero. Apple Silicon Metal/MPS and NVIDIA Ampere/Ada GPUs (`L4`, `sm89`) execute `bfloat16` at full speed, whereas Xeon CPUs without AVX512-BF16 emulate it slowly and run faster in `float32`. Full `float32` doubles activation memory for small parity checks. Under `auto`, ATELIER picks `float16` on `sm75` CUDA, `bfloat16` on `sm80+` CUDA and Apple Silicon, and the fastest built-in dtype on CPU while retaining master optimizer moments ($m_t, v_t$) in `float32`.

Typical: `auto` (picks `float16` on T4 `sm75`, `bfloat16` on L4 `sm89` and Apple Metal/MPS, and the fastest built-in dtype on CPU).
Source: PyTorch Contributors, *Numerical Accuracy & Mixed Precision in PyTorch* (2024), [PyTorch numerical accuracy](https://docs.pytorch.org/docs/stable/notes/numerical_accuracy.html).

#### auto

Let the kit resolve a supported dtype for the selected PyTorch device and checkpoint: `float16` on Turing GPUs (`T4`, `sm75`), `bfloat16` on Ampere/Ada GPUs (`L4`, `sm89`) and Apple Silicon, and the fastest built-in dtype on CPU.

#### bfloat16

Use two-byte `bfloat16` where the device supports it (`L4`/`sm80+` CUDA and Apple Silicon). It matches `float32` exponent range without gradient scaling, and automatically steps down to `float16` on `sm75` CUDA GPUs.

#### float16

Use two-byte IEEE `float16` with dynamic `GradScaler` loss scaling on CUDA. This is the primary half-precision format for Colab Tesla T4 (`sm75`), which lacks hardware `bfloat16` tensor cores.

#### float32

Use four-byte floating-point values on this path. This is useful for higher-precision diagnostics and small CPU runs, at roughly double the weight and activation storage of two-byte formats.

### atelier.cuda_train_backend
This selector chooses the CUDA training kernel stack (`auto`, `hub_kernels`, `unsloth`, or `builtin`) used when ATELIER trains on a local CUDA GPU, Colab T4/L4, or RunPod machine.

On a 15 GiB Colab T4 (`sm75`) or 22.5 GiB Colab L4 (`sm89`), eager PyTorch training spends substantial VRAM materialising full-vocabulary logits and intermediate norm or MLP activations:

$$
M_{\text{logits}} = B \cdot L \cdot V \cdot 4\text{ bytes}
$$

Here $B$ is micro-batch size, $L$ is sequence length, and $V$ is vocabulary size. For `Qwen3` ($V = 151{,}936$) at $B = 2, L = 1024$, an unchunked `float32` logit tensor alone uses $1.16\text{ GiB}$ before gradients. With Hub kernels enabled, ATELIER applies Triton Liger RMSNorm, zero-copy SwiGLU/GeGLU, full-dimension RoPE, and fused chunked cross-entropy (preserving TRL's Triton head when active), routes attention to `flash-attn2` on `sm80+` or `SDPA`/FATuring on `sm75`, loads `fla` and `causal-conv1d` only for hybrid Gated DeltaNet models, and pairs `bitsandbytes` NF4 QLoRA with fused AdamW. Choosing `unsloth` installs Unsloth with `--no-deps` so Colab's PyTorch and Transformers stay intact, falling back to `hub_kernels` unless strict mode is set. Leave on `auto` unless benchmarking kernels directly.

Typical: `auto` (resolves to `hub_kernels` on Colab T4, Colab L4, and RunPod CUDA GPUs).
Source: LinkedIn Liger-Kernel ([Liger-Kernel](https://github.com/linkedin/Liger-Kernel)), Hugging Face Kernels ([huggingface/kernels](https://github.com/huggingface/kernels)), Dettmers et al., *QLoRA* ([arXiv:2305.14314](https://arxiv.org/abs/2305.14314)), and [Unsloth](https://github.com/unslothai/unsloth).

#### auto

Select the verified CUDA training stack automatically. Currently resolves to `hub_kernels` (Liger Triton norms, MLP, RoPE, fused cross-entropy, FlashAttention-2 on `sm80+`, lazy FLA/Conv1d on hybrids, and `bitsandbytes` NF4 QLoRA).

#### hub_kernels

Use Hugging Face Kernels Hub Triton and CUDA operators (`liger-kernels`, `flash-attn2` on `sm80+`, and lazy `fla` plus `causal-conv1d` for hybrid Gated DeltaNet models) alongside `bitsandbytes` QLoRA and fused AdamW.

#### unsloth

Use Unsloth's `FastLanguageModel` LoRA and 4-bit training kernels, installed with `--no-deps` so the remote Colab environment keeps its pinned PyTorch and Transformers stack; falls back to `hub_kernels` if unavailable.

#### builtin

Disable Hub Triton kernels, FlashAttention-2, TF32 overrides, and fused AdamW, running plain PyTorch SDPA and standard AdamW as a clean baseline for parity checks or diagnosing kernel behaviour.

### atelier.grad_checkpoint
Gradient (activation) checkpointing discards intermediate transformer layer activations during the forward pass and recomputes them on the fly during the backward pass, trading ~25% extra compute for massive activation RAM savings.

In a standard training pass over an $L$-layer transformer, every block $l \in \{0, \dots, L-1\}$ must keep all of its internal hidden tensors (attention Q/K/V, softmax probabilities, SwiGLU intermediate states of width $d_{\text{ff}}$) in memory until the backward pass reaches block $l$. Activation memory therefore grows linearly with $L \times B_{\text{micro}} \times L_{\text{seq}}$. With `grad_checkpoint = True`, the forward pass saves only the single residual-stream input $h_l$ at the boundary of each transformer block and frees all internal block activations immediately; when the backward pass reaches block $l$, it re-runs that single block's forward pass from $h_l$ to rematerialize its internal tensors just in time:

$$\text{Memory}_{\text{act}} : O(L \cdot B \cdot L_{\text{seq}} \cdot d_{\text{ff}}) \;\longrightarrow\; O(B \cdot L_{\text{seq}} \cdot d_{\text{ff}})$$

Here $L$ is layer count and $d_{\text{ff}}$ is feed-forward width. One extra block forward pass adds ~20–30% step time while cutting activation memory by 60–80%, letting you train 2B–4B models or 2,048-token sequences comfortably inside 16–32 GB of unified memory. Enable whenever `max_length` $\ge 1024$ or unified memory is tight.

Typical: Enabled (`True`) for `max_length` $\ge 1024$ or models $\ge 1.5\text{B}$; off (`False`) for maximum speed on short sequences ($L \le 512$).
Source: PyTorch Contributors, *torch.utils.checkpoint Activation Checkpointing* (2024), [PyTorch checkpointing documentation](https://docs.pytorch.org/docs/stable/checkpoint.html).

### atelier.seed
This integer seeds Python, NumPy, PyTorch, and MLX pseudorandom number generators so dataset shuffling, holdout splits, LoRA $A$ initialization, and RL rollouts are reproducible.

When you compare two learning rates, two LoRA ranks, or two optimizers (`AdamW` vs `Muon`), leaving `seed` fixed (for example, `42`) guarantees that both runs carve out the exact same `holdout` validation rows, initialize adapter factor $A$ with the exact same Gaussian numbers, and see training minibatches in the exact same order; any difference in the validation loss curve then comes strictly from the hyperparameter you changed rather than a lucky data shuffle! To measure seed variance once you have found a winning recipe, run the same configuration across three distinct seeds (`42`, `43`, `44`) and compare their SALON benchmark scores. Reproducible science starts with a fixed seed. Note that while CPU and single-stream MLX runs are bit-for-bit deterministic under a fixed `seed`, multi-threaded atomic reductions on some GPU kernels can introduce tiny $\sim 10^{-6}$ floating-point rounding drift over hundreds of steps. Always record the active `seed` in your adapter's `README.md` or experiment log whenever reporting benchmark deltas.

Typical: `42` (keep constant across hyperparameter sweeps; vary across `42, 43, 44` when measuring run-to-run variance).
Source: von Werra et al., *TRL Reproducibility & Seeding* (2024), [TRL trainer documentation](https://huggingface.co/docs/trl/main/en/index).

### atelier.long_context
When enabled on MLX runs, long-context chunked attention/logit evaluation bounds peak Metal buffer allocations so sequences of 4,096–16,384 tokens can train without exhausting unified memory.

Even with `grad_checkpoint` enabled, a single 8,192-token forward pass through a 151,936-vocabulary `lm_head` and full-sequence attention workspace can spike peak Metal buffer allocations above a 16 GB or 32 GB Mac's wired memory limit. Enabling `long_context` activates tiled/chunked sequence processing (`chunk_size` tokens per slice) across the loss and attention bottleneck so peak working memory scales with `chunk_size` rather than full sequence length $L$. Pair `long_context = True` with `batch_size = 1`, `grad_checkpoint = True`, and `sft_loss = chunked_nll` whenever training on long multi-turn tool traces, book chapters, or extended `<think>` reasoning chains ($L \ge 2048$). Chunking keeps peak Metal memory flat.

$$\text{Peak Logit Buffer} = B_{\text{micro}} \times C_{\text{chunk}} \times V \times \text{bytes}(\text{dtype}) \ll B_{\text{micro}} \times L \times V \times \text{bytes}(\text{dtype})$$

Here $C_{\text{chunk}}$ is `chunk_size` ($512$ or $1024$), $L$ is the full sequence length ($4096$–$16384$), and $V$ is the vocabulary size. On `Qwen3-1.7B`, replacing an $L = 8192$ dense logit tensor with $C_{\text{chunk}} = 512$ shrinks the output cross-entropy workspace by $16\times$ without changing a single gradient value.

Typical: Off (`False`) for $L \le 1024$; turn on (`True`) whenever training with `max_length` $\ge 2048$.
Source: Hannun et al., *MLX Memory Management & Long-Context Execution* (2024), [MLX memory management](https://ml-explore.github.io/mlx/build/html/python/memory_management.html).

### atelier.chunk_size
This token count ($C \in [128, 2048]$) sets the slice width used by `chunked_nll` cross-entropy and `long_context` tiled evaluation.

When computing vocabulary cross-entropy over a sequence of $N = B \times L$ tokens with `sft_loss = chunked_nll` (or `long_context = True`), the trainer partitions the $N$ hidden vectors into $\lceil N / C \rceil$ slices of $C = \text{chunk\_size}$ tokens and evaluates `lm_head` plus log-softmax on one slice at a time:

$$\text{Peak Logit Buffer} = C \times V \times 4\text{ bytes}$$

Here $C$ is `chunk_size` and $V$ is vocabulary size. On `Qwen3` ($V = 151{,}936$), $C = 512$ allocates $512 \times 151{,}936 \times 4 \approx 311\text{ MB}$ of temporary logit memory, whereas $C = 128$ uses only $78\text{ MB}$! Notice that `chunk_size` does not change the mathematical loss or gradients by a single bit; every token still attends to its full causal context $x_{<t}$ in the transformer trunk; only the final token-wise vocabulary projection is tiled. Use `512` on 32 GB Macs and `256` or `128` on 16 GB Macs.

Typical: `512` tokens on 24–32+ GB Macs; `256` or `128` tokens when unified memory is tight.
Source: PyTorch Contributors, *Memory-Efficient Chunked Operations* (2024), [PyTorch checkpointing documentation](https://docs.pytorch.org/docs/stable/checkpoint.html).

### atelier.qat
Quantization-Aware Training (`QAT`) inserts simulated fake-quantization rounding (`round-to-nearest` with straight-through estimator gradients) into the forward pass during training so weights adapt to low-bit deployment.

Post-training quantization (`PTQ`) rounds already-trained fp16 weights onto a 4-bit or 2-bit integer grid in one shot, which works well at 8-bit and 4-bit (`mlx q4`) but degrades perplexity sharply at 2-bit or 3-bit (`mlx q2`, `mlx q3`) or on tiny sub-300M models. Quantization-Aware Training (`QAT`) simulates the target `qat_bits` grid and `qat_group` scale block inside the forward pass while keeping master weights in floating point, using the Straight-Through Estimator (`STE`) so gradients pass through the rounding step:

$$\hat{W} = s \cdot \operatorname{clip}\!\left(\left\lfloor \frac{W}{s} \right\rceil, \, -2^{b-1}, \, 2^{b-1}-1\right), \qquad \frac{\partial \mathcal{L}}{\partial W} \approx \frac{\partial \mathcal{L}}{\partial \hat{W}}$$

Here $b$ is `qat_bits`, $s$ is the per-group scale over `qat_group` weights, and $\hat{W}$ is the fake-quantized weight used in the forward pass. Because the model sees its own quantization error during training, downstream layers adjust to compensate before you export the final quantized checkpoint. Leave `qat = False` for standard LoRA/SFT runs; enable it when preparing a checkpoint specifically for 2–4 bit deployment.

Typical: Off (`False`) for standard adapter training; turn on (`True`) when fine-tuning a model specifically for low-bit (2–4 bit) export.
Source: Optimum-Quanto Contributors, *Quantization-Aware Training & FakeQuantize* (2024), [Optimum-Quanto repository](https://github.com/huggingface/optimum-quanto).

### atelier.qat_bits
When `qat` is enabled, this bit-width $b \in \{2, 3, 4, 6, 8\}$ sets the simulated integer quantization precision applied during forward passes.

Match `qat_bits` to the exact bit-width you plan to export after training (`4` for standard 4-bit deployment, or `2`–`3` when training extreme low-bit checkpoints); simulating 4-bit rounding during the final phase of fine-tuning recovers nearly all of the perplexity gap between 4-bit PTQ and 16-bit weights.

Typical: `4` for 4-bit deployment targets; `2` or `3` for extreme sub-4-bit compression experiments.
Source: Optimum-Quanto Contributors, *Quantization Bit-Widths* (2024), [Optimum-Quanto repository](https://github.com/huggingface/optimum-quanto).

### atelier.qat_group
When `qat` is enabled, this group size $g \in \{32, 64, 128\}$ sets how many consecutive weights share a single quantization scale factor.

Smaller group sizes (`32` or `64`) isolate outlier weights into narrower blocks at a slight metadata overhead (~0.25–0.5 bits per weight), matching MLX's standard `group_size = 64` quantization layout. Set `qat_group = 64` when targeting MLX 4-bit export. Using `qat_group = 64` aligns the simulated Straight-Through Estimator block boundaries with `mlx_lm.convert`'s default 64-weight group size so post-training quantization incurs zero block-alignment mismatch.

Typical: `64` (matching MLX's standard 64-element quantization group size) or `128`.
Source: Apple MLX Contributors, *mlx_lm.convert Group Quantization* (2024), [mlx-lm convert.py](https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/convert.py).

### atelier.qat_start
When `qat` is enabled, this step index sets when simulated quantization turns on ($0$ applies fake quantization from step 1; positive values let the model warm up in full precision first).

Turning on harsh 2-bit or 4-bit fake-quantization rounding on step 1 while the adapter or task head is still far from the target distribution can add unnecessary gradient noise during warmup; setting `qat_start` to roughly 20–30% of `max_steps` lets the model learn the task smoothly in floating point first and then spend the remaining 70–80% of steps adapting to the quantization grid.

Typical: `0` for 4-bit/8-bit QAT, or $20\%$ of `max_steps` (such as `20` on a 100-step run) for 2-bit/3-bit QAT.
Source: Optimum-Quanto Contributors, *Quantization-Aware Training Schedule* (2024), [Optimum-Quanto repository](https://github.com/huggingface/optimum-quanto).

### atelier.qat_interval
When `qat` is enabled, this interval sets how often (every $N$ steps) quantization scale factors are re-estimated or fake-quantized projections are refreshed.

Keeping `qat_interval = 1` recomputes simulated quantization on every forward pass for exact STE tracking; raising it to `2` or `4` amortizes scale re-estimation overhead on slower CPU runs; on Apple Silicon MLX and short 50–200 step adaptation runs, leave `qat_interval = 1` so every gradient update sees fresh quantization step sizes across all targeted linear projections.

Typical: `1` for exact every-step QAT simulation; `2`–`4` to reduce overhead on CPU.
Source: Optimum-Quanto Contributors, *Quantization-Aware Training* (2024), [Optimum-Quanto repository](https://github.com/huggingface/optimum-quanto).

### atelier.target
This execution target selects where the training job runs: locally on this Mac (`MLX`, PyTorch `MPS`, or `CPU`) or on a budgeted remote GPU session (`Colab` T4/L4 or `RunPod`).

Every PyTorch method in ATELIER runs the exact same `RunSpec` on local hardware and remote GPUs. Choosing `auto` sends supported methods (`sft`, `dft`, `cpt`, `dpo`, `orpo`, `grpo`, `klpo`, `ppo`, `online_dpo`, `xpo`) to the Mac's `mlx-lm` / `mlx-lm-lora` Metal trainer and Torch-only methods to PyTorch. Click `Colab…` or `RunPod…` to quote and start a time- and spend-capped remote GPU. Once started, that machine appears directly in `Runs on` beside your local devices. Selecting it enables the CUDA kernel selector (`Hub kernels`, `Unsloth`, or `Built-in PyTorch`), updates the memory strata bar for `bitsandbytes` QLoRA VRAM, bundles your `RunSpec` and local dataset, streams live loss curves into ATELIER, and downloads the finished adapter.

Typical: `auto` for local Apple Silicon runs; a started `Colab` T4/L4 or `RunPod` session for larger checkpoints or CUDA kernel training.
Source: Gülmez, [mlx-lm-lora](https://github.com/Goekdeniz-Guelmez/mlx-lm-lora), [Google Colab CLI](https://github.com/googlecolab/google-colab-cli), and [RunPod CLI](https://github.com/runpod/runpodctl).

### atelier.target_cost
This readout tracks the remote training machine's remaining session time, elapsed wall time, compute units (`CU`), and estimated dollar spend against your active Compute caps.

Remote GPUs never start silently in ATELIER. Every Colab or RunPod session stays inside the `max_minutes`, `max_usd`, and Colab `colab_max_units` / `colab_usd_per_unit` caps configured in Compute settings, plus an idle timeout that releases unattended VMs. While a session is live, this strip updates alongside the Compute monitor with the assigned GPU (`Tesla T4` or `NVIDIA L4`), countdown clock, accrued compute units, estimated USD spend, and active CUDA kernel stack (`Hub kernels`, `Unsloth`, or `Built-in PyTorch`) right below `Runs on` and in the Run header. When a remote job stops or finishes, ATELIER writes elapsed time and spend to the run record so earlier runs under `Runs` keep their cost history.

Typical: Check time left and compute-unit cap before starting a multi-epoch Colab run; release the machine from `Colab…` when done.
Source: [Google Colab CLI](https://github.com/googlecolab/google-colab-cli) and [RunPod CLI](https://github.com/runpod/runpodctl).

### atelier.name
This string sets the folder name (`runs/<name>/`) where ATELIER writes the run's `run_spec.json` receipt, live metric logs, intermediate step checkpoints, and final adapter weights.

Leaving `name` blank generates a descriptive timestamped slug automatically from your model, method, and adapter settings (such as `qwen3-0.6b-sft-lora-r16`); giving important runs an explicit name (`qwen3-tool-sft-r16-lr2e4`) makes them easy to spot in the SALON evaluation adapter picker, the BISTRO PEFT mixer, and the MANAGER storage table.

Typical: Leave blank for an automatic timestamped slug, or enter a descriptive experiment name such as `qwen3-dpo-beta01`.
Source: von Werra et al., *TRL Output Directory & Run Naming* (2024), [TRL trainer documentation](https://huggingface.co/docs/trl/main/en/index).

### atelier.save_every
This interval sets how many optimizer steps elapse between intermediate checkpoint saves (`checkpoint-<step>/`) on disk ($0$ saves only the final adapter at the end of the run).

Saving intermediate checkpoints every 50 or 100 steps lets you resume an interrupted long run (`resume`) or evaluate an earlier checkpoint in SALON if late steps overfit; on short 50–100 step runs, set `save_every = 0` or equal to `max_steps` so you only write the final adapter and avoid filling disk with intermediate `checkpoint-*` folders.

Typical: `50`–`100` steps on long runs; `0` (final checkpoint only) on short 20–60 step ablations.
Source: von Werra et al., *TRL Save Steps & Checkpointing* (2024), [TRL trainer documentation](https://huggingface.co/docs/trl/main/en/index).

### atelier.log_every
This interval sets how many optimizer steps elapse between training-loss and throughput log emissions to the live ATELIER SVG dashboard.

Logging every `1` or `2` steps gives a smooth, high-resolution loss, gradient-norm, and learning-rate curve on short 50–200 step runs with negligible overhead; on multi-thousand-step CPT runs, raise `log_every` to `5` or `10` to keep the metrics log compact.

Typical: `1`–`2` steps for responsive live dashboard plotting on short/medium runs; `5`–`10` on multi-thousand-step runs.
Source: von Werra et al., *TRL Logging Steps* (2024), [TRL trainer documentation](https://huggingface.co/docs/trl/main/en/index).

### atelier.keep_optimizer
When enabled, checkpoint saves also write the full optimizer state buffers (`optimizer.pt` or MLX optimizer state) to disk alongside the adapter weights.

A rank-16 LoRA adapter (`adapters.safetensors`) on a 0.6B–1.7B model is only 15–45 MB on disk; saving the full `AdamW` state (`exp_avg` $m_t$ and `exp_avg_sq` $v_t$ in fp32) triples each checkpoint folder's size on disk, and on `full` dense fine-tuning adds 2.4–6.8 GB per checkpoint; however, without the saved optimizer state, resuming a run (`resume`) must re-initialize momentum and variance buffers from zero, causing a brief loss bump over the first few resumed steps. Enable `keep_optimizer = True` only when running long multi-hour jobs that you actively plan to pause and resume (`resume`); keep `keep_optimizer = False` for standard local runs so your `runs/` folder stays lean and fast to write. Adapter weights alone are all BISTRO and SALON need. When training on a space-constrained local disk or a cloud workspace where you create frequent step checkpoints (`save_every = 25`), leaving `keep_optimizer = False` prevents ten intermediate checkpoints from consuming 20+ GB of storage.

Typical: Off (`False`) to keep checkpoint folders small (15–45 MB); turn on (`True`) only when you plan to `resume` a multi-stage run.
Source: PyTorch Contributors, *Saving & Loading Optimizer State Dicts* (2024), [PyTorch optimizer reference](https://docs.pytorch.org/docs/stable/optim.html).

### atelier.resume
This field enables checkpoint resumption (`auto` to resume from the latest `checkpoint-*` in the run folder, an explicit checkpoint path, or empty/off for a fresh run).

When a long training run is stopped early or interrupted, `resume` (`_resolve_resume_checkpoint` in `bistro/trainer.py`) locates the highest-numbered `checkpoint-<step>` directory containing valid adapter weights (`adapter_model.safetensors` or `adapters.safetensors`), restores the learned weights, optimizer state (if saved with `keep_optimizer`), learning-rate scheduler step counter, and random generator state, and continues training from step $t + 1$; never resume a checkpoint into a run where you changed `lora_r`, `target_modules`, or the base `model`, because the tensor shapes will not match. Leave blank (or off) whenever starting a fresh experiment so prior weights in the same output folder do not contaminate your new run. Fresh runs need clean folders. When `resume = auto` finds a matching `checkpoint-<step>` directory, the live SVG loss chart in ATELIER preserves the prior step history and appends new training steps directly from the resumed step index. Checkpoints are sorted numerically by step number so `checkpoint-150` is always chosen ahead of `checkpoint-50`, and any incomplete temporary checkpoint folder is skipped automatically.

Typical: Leave blank for fresh runs; set to `auto` or a specific `checkpoint-<step>` path when continuing an interrupted job.
Source: von Werra et al., *TRL Checkpoint Resumption* (2024), [TRL trainer documentation](https://huggingface.co/docs/trl/main/en/index).

### atelier.push
When enabled, ATELIER automatically uploads the finished adapter (or merged checkpoint) and generated model card to your Hugging Face Hub repository (`hub_repo`) once training succeeds.

Publishing a finished adapter writes `adapter_config.json`, `adapter_model.safetensors` (or MLX `adapters.safetensors`), tokenizer metadata, and a structured `README.md` model card recording your base checkpoint, training method, dataset, and hyperparameters directly to the Hugging Face Hub via `HfApi.upload_folder`. Requires an authenticated Hugging Face write token (`frame.hf-token`) and a valid `owner/repo` target in `hub_repo`. If you prefer to evaluate your adapter in SALON and chat with it in BISTRO before publishing anything externally, leave `push = False` during training and upload only after verification passes. Local verification comes first. When `push = True` completes, the trainer logs the direct `https://huggingface.co/<hub_repo>` commit URL in the ATELIER console so you can pull the adapter into BISTRO's PEFT mixer or share it across machines immediately. If the upload fails because of an expired token or network interruption, your local checkpoint inside the run output directory remains untouched on disk so zero training work is lost.

Typical: Off (`False`) during iterative tuning; turn on (`True`) with `hub_repo` set when publishing a verified adapter.
Source: Hugging Face Contributors, *HfApi Repository Upload Reference* (2024), [Hugging Face Hub API](https://huggingface.co/docs/huggingface_hub/main/en/package_reference/hf_api).

### atelier.hub_repo
When `push` is enabled, this string specifies the destination Hugging Face model repository (`username/my-lora-adapter`) that receives the trained weights.

If the named repository does not exist yet under your account, the uploader creates it automatically using the visibility chosen in `hub_private` before uploading the adapter files and model card; always include both your Hugging Face username (or organization) and a descriptive model slug (for example, `username/qwen3-0.6b-gsm8k-lora-r16`) so the Hub API routes the upload to the right namespace.

Typical: `your-username/qwen3-0.6b-my-adapter` when `push` is enabled.
Source: Hugging Face Contributors, *HfApi create_repo & upload_folder* (2024), [Hugging Face Hub API](https://huggingface.co/docs/huggingface_hub/main/en/package_reference/hf_api).

### atelier.hub_private
When `push` creates a new Hugging Face Hub repository for your trained adapter, this switch sets its visibility to `private=True` (`on`) or public (`off`).

Keeping `hub_private = True` ensures that newly created adapter repositories on the Hub are visible only to your signed-in Hugging Face account until you explicitly choose to make them public in the Hub settings; keeping experimental adapters private while you run SALON evaluations and BISTRO sanity checks prevents incomplete checkpoints or proprietary domain data artifacts from appearing in public Hub search results.

Typical: Enabled (`True`) for private experiment archiving; off (`False`) when sharing an open-source adapter.
Source: Hugging Face Contributors, *HfApi Repository Visibility* (2024), [Hugging Face Hub API](https://huggingface.co/docs/huggingface_hub/main/en/package_reference/hf_api).

### atelier.dpo_loss
This selector chooses the loss formulation (`sigmoid`, `ipo`, `hinge`, `robust`, `exo_pair`, `nca_pair`, `bco_pair`, `sppo_hard`, `apo_zero`, `apo_down`, `discopop`, `sigmoid_norm`, `dpop`) for `DPO`.

All 13 `DPO` loss variants operate on the KL-scaled implicit reward margin $u = \beta \log \frac{\pi_\theta(y_w \mid x)}{\pi_{\text{ref}}(y_w \mid x)} - \beta \log \frac{\pi_\theta(y_l \mid x)}{\pi_{\text{ref}}(y_l \mid x)}$, differing in how they shape gradients when $u$ grows large or when labels are noisy. Standard Bradley-Terry `sigmoid` (`Rafailov et al., 2023`) minimizes $-\log \sigma(u)$, which can keep pushing $u \to +\infty$ on deterministic pairs if trained for multiple epochs. Identity Preference Optimization `ipo` (`Azar et al., 2023`) replaces the logistic loss with a squared target margin $(u - \frac{1}{2}\beta^{-1})^2$, preventing over-optimization once the target gap is reached. `dpop` (DPO-Positive, `Pal et al., 2024`) adds a hinge penalty $\max(0, \log \frac{\pi_{\text{ref}}(y_w \mid x)}{\pi_\theta(y_w \mid x)})$ that stops DPO from lowering the absolute probability of the chosen response $y_w$ on edit-distance pairs (such as math or code fixes where $y_w$ and $y_l$ share 90% of their tokens). `robust` accounts for label flip noise, and `apo_zero`/`apo_down` explicitly anchor chosen likelihoods. Pick `sigmoid` for general preference data and `dpop` or `ipo` when $y_w$ and $y_l$ are nearly identical.

Typical: `sigmoid` for standard preference datasets; `dpop` when chosen and rejected responses share long identical prefixes; `ipo` to prevent margin overfitting.
Source: Hugging Face TRL Contributors, *TRL DPOTrainer Loss Types Reference* (2024), [TRL DPO documentation](https://huggingface.co/docs/trl/main/en/dpo_trainer).

#### sigmoid

Use the logistic loss:

$$
-\log\sigma(\beta\Delta)
$$

Here $\sigma$ is the logistic sigmoid, $\beta$ is the objective's margin coefficient, and Δ is the chosen/rejected score difference after the applicable reference adjustment. The negative log penalizes a small soft preference score.

Here delta is the reference-adjusted preference margin. The loss keeps pushing the chosen answer ahead but its gradient shrinks on confidently correct pairs. This is the ordinary DPO comparison point. Source: [Rafailov et al.](https://arxiv.org/abs/2305.18290).

#### hinge

Use a margin loss $\max(0,1-\beta\Delta)$. Pairs beyond the target margin contribute no further hinge penalty; beta therefore changes the required margin as well as gradient scale. Compare with sigmoid at a retuned beta. Source: TRL loss implementation.

#### ipo

Fit a finite preference-gap target with a squared error rather than allowing confidence to grow without a finite target. Length normalization follows the selected backend's implementation, so inspect actual scores before comparing torch and MLX. Beta controls the target gap. Source: [Azar et al., IPO](https://arxiv.org/abs/2310.12036).

#### robust

Correct the sigmoid preference loss for a specified rate of flipped labels. This assumes a particular label-noise model, not arbitrary unreliable annotations. The torch runner supplies label smoothing 0.1 for this variant. Inspect the dataset's actual disagreements before choosing it. Source: TRL robust-DPO implementation.

#### exo_pair

Use the paired EXO objective, which changes the divergence direction relative to ordinary DPO and requires nonzero label smoothing. The torch runner supplies 0.001 for this variant. Do not interpret it as an exact replacement for the paper's multi-sample setting. Source: TRL EXO implementation.

#### nca_pair

Use the paired noise-contrastive objective, which treats chosen and rejected scores through separate terms rather than only their difference. This changes absolute-score incentives. Compare chosen likelihood as well as ranking; a preference win alone can conceal both answers losing probability. Source: TRL NCA implementation.

#### bco_pair

Treat chosen and rejected completions as positive and negative examples in a binary-classification-style objective, with the trainer's reward baseline. The score scale and baseline differ from ordinary pairwise DPO. Inspect both class behaviour and held-out ranking. Source: TRL BCO implementation.

#### sppo_hard

Use the hard-label SPPO variant, fitting separate target shifts for chosen and rejected scores. This changes how much each side of the pair moves, rather than only asking that their gap increase. Read resolved beta and reference handling. Source: TRL SPPO implementation.

#### apo_zero

Use anchored preference optimization intended for a policy initially worse than chosen responses: increase chosen likelihood while reducing rejected likelihood. That starting-policy assumption matters. Inspect base probabilities and chosen-answer quality before selecting it. Source: TRL APO implementation.

#### apo_down

Use the anchored preference variant intended when the policy may already outperform the chosen answers. Its objective can decrease both answer likelihoods while decreasing the rejected one more. A larger ranking gap is therefore not proof of stronger imitation. Source: TRL APO implementation.

#### discopop

Blend logistic and exponential preference-loss behaviour according to the margin. This changes weighting across easy and difficult pairs. The installed trainer controls additional constants not exposed by this selector. Compare a resolved run with ordinary sigmoid before attributing a gain to the published recipe. Source: TRL DiscoPOP implementation.

#### sigmoid_norm

Apply a sigmoid preference objective to length-normalized answer scores. Normalization changes length incentives relative to summed token log-probabilities. The kit also selects this on a supported reference-free sigmoid path. Keep reference handling explicit: normalized DPO and reference-free training are separate decisions. Source: installed TRL and `bistro/trainer.py`.

#### dpop

The installed MLX DPO-positive variant adds a penalty when chosen-answer probability drops below its reference score. It addresses the possibility that a policy improves the preference gap by lowering both answers. The extra penalty uses the trainer's delta parameter. Inspect chosen likelihood and the resolved backend. Source: installed `mlx_lm_lora/trainer/dpo_trainer.py`.

### atelier.cpo_loss
This selector chooses the reference-free preference loss (`sigmoid`, `simpo`, `hinge`, `ipo`, `alphapo`, `dpop`) used by Contrastive Preference Optimization (`method = cpo`).

Because `CPO` (`Xu et al., 2024`) omits the frozen reference model $\pi_{\text{ref}}$, its preference term operates directly on the policy log-probabilities $\log \pi_\theta(y_w \mid x)$ and $\log \pi_\theta(y_l \mid x)$ alongside the `cpo_alpha`-weighted SFT cross-entropy anchor. Choosing `sigmoid` gives the original CPO Bradley-Terry objective $-\log \sigma(\beta \log \pi_\theta(y_w \mid x) - \beta \log \pi_\theta(y_l \mid x))$. Choosing `simpo` (`Meng, Xia & Chen, 2024`) divides each sequence log-probability by its token length $|y|$ and subtracts the target reward margin `simpo_gamma` ($\gamma$), eliminating length bias so shorter, crisp answers are not penalized against rambling responses. `ipo` and `hinge` bound how far the margin is pushed, while `alphapo` and `dpop` guard the chosen response likelihood from dropping. Use `sigmoid` (with `cpo_alpha = 1.0`) for joint SFT+preference tuning, or `simpo` (with `beta = 2.0, simpo_gamma = 0.5`) when refining an already instruction-tuned model without a reference copy in memory.

Typical: `sigmoid` (with `cpo_alpha = 1.0`) for standard CPO; `simpo` (with `beta = 2.0, simpo_gamma = 0.5`) for length-normalized SimPO.
Source: Hugging Face TRL Contributors, *TRL CPOTrainer & SimPO Reference* (2024), [TRL CPO trainer documentation](https://huggingface.co/docs/trl/main/en/cpo_trainer).

#### sigmoid

Use a logistic contrast between chosen and rejected policy scores, alongside the configured chosen-answer NLL term. Without a reference, the score normalization and answer lengths have a direct effect on the margin. Keep the cloning coefficient fixed in the first comparison.

#### hinge

Use a finite hinge margin for the contrast. Once a pair clears that margin its contrastive penalty vanishes, although the chosen-answer imitation term may still contribute. Beta determines the margin scale.

#### ipo

Use a squared target-gap contrast. It has a finite preferred gap and therefore behaves differently from logistic saturation. Verify score normalization in the selected CPO backend before carrying over an IPO beta.

#### simpo

Compare average per-token answer log-probabilities with a target margin gamma, as in SimPO. Beta scales the difference and gamma shifts the target. The kit's CPO configuration also controls a cloning term, so inspect that coefficient when aiming to reproduce a pure SimPO recipe. Source: [Meng et al.](https://arxiv.org/abs/2405.14734).

#### alphapo

Use the installed TRL AlphaPO score transformation, which changes how answer-probability differences contribute to the preference objective. Its additional alpha parameter follows the trainer's default in this interface. Compare the resolved configuration and answer lengths; this selector alone does not reproduce a complete paper recipe.

#### dpop

The metadata includes this MLX loss name, but the current method registry does not admit MLX CPO. It is not a usable backend promise. In the installed MLX CPO implementation the positive penalty is implemented separately from ordinary sigmoid; confirm method admission before attempting a run.

### atelier.grpo_loss
This selector chooses the policy-gradient normalization and clipping objective (`grpo`, `dr_grpo`, `dapo`, `bnpo`, `cispo`, `sapo`, `luspo`, `vespo`) used when `method = grpo`.

All eight `GRPO` loss variants sample $G$ completions per prompt and compute group-relative advantages without a critic network, but they differ in how they normalize by completion length $|y_i|$ and standard deviation $\operatorname{std}(r)$. Standard `grpo` (`Shao et al., 2024`) divides the advantage by $\operatorname{std}(r_1, \dots, r_G)$ and divides each completion's token loss sum by its own length $\frac{1}{|y_i|}$. Liu et al. (`Dr. GRPO, 2025`) proved that dividing by $|y_i|$ creates a perverse length bias: on negative-advantage (wrong) completions, dividing by $|y_i|$ gives a smaller per-token penalty to longer wrong answers, teaching the model to ramble when unsure! Choosing `dr_grpo` removes both the per-response $1 / |y_i|$ division (replacing it with a constant `max_completion` denominator) and the group standard-deviation division so easy/hard questions are not over-amplified. Choosing `dapo` (`Yu et al., 2025`) aggregates loss at the token level across the whole group and pairs with asymmetric `clip_eps_high = 0.28`. Prefer `dr_grpo` or `dapo` for clean reasoning traces.

Typical: `dr_grpo` or `dapo` to eliminate length bias and entropy collapse on reasoning tasks; `grpo` to reproduce the original DeepSeekMath objective.
Source: Liu et al., *Understanding R1-Zero-Like Training: A Critical Perspective (Dr. GRPO)* (2025), [arXiv:2503.20783](https://arxiv.org/abs/2503.20783).

#### grpo

Average token losses within answers and then across answers using the trainer's GRPO rule. This makes answer length part of weighting and uses group-relative advantages. Read the reward-scaling configuration separately; the loss name alone does not define the full recipe.

#### dr_grpo

Use a fixed global normalization related to maximum completion length instead of dividing each answer by its own length. This reduces one source of length bias. The loss selector alone does not guarantee every reward-standardization change from the Dr. GRPO paper.

#### dapo

Normalize over active tokens in the accumulated batch according to the installed trainer. Set upper clipping separately if testing clip-higher. Dynamic sampling and all other DAPO recipe details are not implied by selecting this denominator.

#### bnpo

Normalize by the number of active tokens in the local batch, rather than equally weighting each answer. This changes contributions when completion lengths differ. Local-batch and globally accumulated normalization need not coincide.

#### cispo

Use clipped importance weights with the trainer's CISPO objective instead of the usual clipped-ratio surrogate. The upper parameter has variant-specific meaning. Check the actual clipping statistics and installed implementation before reusing PPO epsilon values.

#### sapo

Use a smooth adaptive policy surrogate rather than the hard clipping of the ordinary objective. Positive and negative advantages use the installed trainer's separate temperature defaults. This can change how outlying ratios retain gradients.

#### luspo

Use length-unbiased sequence policy optimization, scaling each sequence's contribution by its length. TRL requires sequence-level importance sampling for this loss. The torch registry currently lacks a ratio-level field, so this combination needs a handoff before it is advertised as ready.

#### vespo

Use smooth asymmetric Gamma weighting on sequence-level importance weights rather than hard clipping. This changes treatment of both very low and high ratios. Verify sequence-level ratio support and the installed VESPO constants; the selector does not expose those additional parameters.

### atelier.rewards
This multi-select list picks which rule-based verifier functions (`accuracy`, `numeric`, `format`, `tagged_answer`, `length`, `repetition`, `score_exact`, `score_contains`, `score_regex`, `score_number`, `score_meter`) score rollouts in RL.

Reinforcement learning with verifiable rewards (`RLVR` in `GRPO`, `RLOO`, `KLPO`, `PPO`, `Online DPO`, `XPO`) replaces brittle neural reward models with deterministic programmatic checks that compare each generated rollout $y_i$ against the dataset's ground-truth `answer` field; task correctness verifiers (`accuracy`, `numeric`, `score_exact`, `score_number`, `score_contains`, `score_regex`, `score_meter` for poetic scansion) return $1.0$ when the extracted answer matches the ground truth and $0.0$ otherwise. Structural shaping verifiers (`format` for `<think>...</think><answer>...</answer>` tags, `tagged_answer` for non-empty `<answer>` blocks, `length` for target token budgets, and `repetition` for penalizing degenerate n-gram loops) provide smooth intermediate gradients when a base model does not yet know how to format its final answer for extraction. Combine one primary correctness verifier (`accuracy` or `numeric`) with `format` and `repetition` (weighted via `reward_weights = 1.0, 0.2, 0.2`) so the policy learns structure fast and then optimizes true task accuracy. You can also load custom domain-specific Python reward functions (`def score_*(completion, answer, **kw)`) via `reward_file` and combine them with the built-in verifiers in this list.

Typical: Combine `accuracy` (or `numeric`) with `format` and `repetition`, weighted via `reward_weights = 1.0, 0.2, 0.2`.
Source: Shao et al., *DeepSeekMath & Verifiable Reward Functions* (2024), [arXiv:2402.03300](https://arxiv.org/abs/2402.03300).

#### accuracy

Compare extracted final answers after the kit's normalization: lowercasing, stripping its whitespace/currency/comma handling and trailing period rule. This is a deterministic text rule, not semantic equivalence. Alternative correct wording can fail, while an extraction shortcut can pass. Test known correct and wrong completions. Source: `bistro_local/train/rewards.py`.

#### numeric

Compare the last extracted number in each final-answer text with the reference, using relative tolerance 1e−6 and absolute tolerance 1e−9. The helper accepts its supported decimal/fraction forms and strips commas. It does not check units or reasoning. Test multiple-number and sign cases before training. Source: `bistro_local/train/rewards.py`.

#### format

Return one when a nonempty think block is followed by non-whitespace answer content under the kit's regular expression. This scorer does not require an answer tag or assess correctness. It rewards the wrapper pattern, so keep its influence separate from a real task criterion. Source: `bistro_local/train/rewards.py`.

#### tagged_answer

Check whether the answer appears inside the expected tags. This can reward well-formed wrappers around incorrect content, so combine it with an independent answer criterion and inspect malformed examples.

#### length

Use a triangular word-count reward centred on the default target of 150 whitespace-separated words: 

$$
R=\max(0,1-|n-150|/150)
$$

Here $n$ is the generated whitespace-separated word count and R is the length reward. The absolute difference measures distance from 150 words; the maximum prevents a negative score outside the useful interval.

It reaches zero at zero or twice the target. The current registry does not expose per-reward arguments here. This rewards length, not completeness or literary quality. Source: `bistro_local/train/rewards.py`.

#### repetition

Use the fraction of unique word four-grams among all word four-grams, with reward one when none exist. It is a surface repetition score using the function's fixed default here, not a test of semantic redundancy. Legitimate refrain or code patterns can be penalized. Source: `bistro_local/train/rewards.py`.

#### score_exact

Reuse the evaluation exact-match scorer. Its normalization and answer extraction define the objective; it is not a human semantic judgement. Hold out independent examples even when training and evaluation share the same scoring code.

#### score_contains

Reward a reference string appearing in the generated answer under the evaluation scorer's containment rule. Extra or contradictory text can still contain that string. Use it only where containment is a valid success condition.

#### score_regex

Score a match to the task's regular expression. This tests a specified textual pattern, not general correctness. Check anchors, escaping and false positives on wrong and malformed answers before training.

#### score_number

Use the evaluation number scorer, including its configured extraction and tolerance rules. Inspect the task's reference and scorer settings; a numeric match does not validate the reasoning or units unless the scorer checks them.

#### score_meter

Score English verse against the dataset's meter and feet columns, with lines where supplied. This is the kit's evaluation meter scorer; the registry notes torch-only support. Formal scansion agreement is not a score of poetic quality, meaning or translation fidelity.

### atelier.method
This selector chooses the training objective across supervised (`sft`, `dft`, `cpt`, `vision_sft`), preference (`dpo`, `orpo`, `cpo`, `kto`), online RL (`grpo`, `rloo`, `klpo`, `ppo`, `online_dpo`, `xpo`, `rlhf_reinforce`), and scoring (`reward`, `prm`, `decision`) paradigms.

Choosing a training method is a decision about what supervision signal your data contains and what failure mode you are fixing. If you have clean `(prompt, response)` demonstrations of a target format, tool schema, or domain voice, start with Supervised Fine-Tuning (`sft`), or Dynamic Fine-Tuning (`dft`, `Wu et al., 2025`) when adapting an already capable model on reasoning traces without collapsing its entropy. If you have raw unlabelled domain documents, use Continued Pretraining (`cpt`). Once an SFT model produces plausible answers but occasionally slips into bad habits, verbosity, or wrong preferences, switch to offline preference optimization (`dpo`, `cpo` with `simpo`, `orpo`, or binary-feedback `kto`) using paired `(chosen, rejected)` rows. When your task has a deterministic ground-truth verifier; math, logic, code patterns, or poetic meter; use online group-relative RL (`grpo` with `dr_grpo`/`dapo`, `rloo`, or `klpo`) so the model samples its own `<think>` traces and reinforces the ones that verify! Finally, use `reward`, `prm`, or `decision` when training dedicated scalar judges, step-by-step process verifiers, or fast classification heads.

Typical: `sft` or `dft` for initial demonstration learning; `dpo`, `cpo`, or `orpo` for preference alignment; `grpo` (`dr_grpo`) for verifiable reasoning.
Source: von Werra et al., *TRL: Transformer Reinforcement Learning Overview* (2024), [TRL trainer documentation](https://huggingface.co/docs/trl/main/en/index).

#### sft

Note: atelier.method-sft

#### dft

Note: atelier.method-dft

#### cpt

Note: atelier.method-cpt

#### dpo

Note: atelier.method-dpo

#### orpo

Note: atelier.method-orpo

#### cpo

Note: atelier.method-cpo

#### kto

Note: atelier.method-kto

#### grpo

Note: atelier.method-grpo

#### rloo

Note: atelier.method-rloo

#### klpo

Note: atelier.method-klpo

#### ppo

Note: atelier.method-ppo

#### online_dpo

Note: atelier.method-online_dpo

#### xpo

Note: atelier.method-xpo

#### rlhf_reinforce

Note: atelier.method-rlhf_reinforce

#### reward

Note: atelier.method-reward

#### prm

Note: atelier.method-prm

#### decision

Note: atelier.method-decision

#### vision_sft

Note: atelier.method-vision_sft

### atelier.method-sft
Supervised Fine-Tuning (`SFT`) trains the model to minimize token-level negative log-likelihood on target assistant demonstrations given user prompts and conversation history.

Given a dataset of tokenized sequences $x = (x_1, \dots, x_T)$ with active target positions $\mathcal{R}$ (all assistant completion tokens when `responses_only = True`), SFT minimizes the average cross-entropy loss:

$$\mathcal{L}_{\text{SFT}}(\theta) = -\frac{1}{|\mathcal{R}|} \sum_{t \in \mathcal{R}} \log p_\theta(x_t \mid x_{<t})$$

Here $p_\theta(x_t \mid x_{<t})$ is the model's next-token softmax probability at position $t$. Every unmasked token receives a direct, low-variance gradient pushing its logit up and all competing $V - 1$ vocabulary logits down. Because SFT provides dense supervision at every token position ($O(|\mathcal{R}|)$ bits of gradient signal per example, compared to 1 bit per trajectory in binary RL), it is the fastest way to teach a small model a new chat template, JSON tool-call schema, or domain style. On an M1 Max (`BENCHMARKS.md`), 20 steps of MLX LoRA SFT on `Qwen3-0.6B` take 4.1 s (1,920 MB peak RAM). Watch held-out validation loss closely and stop after 1–3 epochs before rote memorization sets in.

Typical: Use for initial task adaptation, tool-calling schemas, and style transfer (`lora_r = 16`, `learning_rate = 2e-4`, `1`–`3` epochs).
Source: Ouyang et al., *Training Language Models to Follow Instructions with Human Feedback* (2022), [arXiv:2203.02155](https://arxiv.org/abs/2203.02155).

### atelier.method-dft
Dynamic Fine-Tuning (`DFT`, `Wu et al., 2025`) weights each token's supervised cross-entropy term by its stop-gradient model probability $\operatorname{sg}(p_\theta(x_t \mid x_{<t}))$ so low-probability stylistic tokens do not overwrite pretrained reasoning.

Standard SFT cross-entropy $-\log p_\theta(x_t \mid x_{<t})$ has gradient magnitude $\|1 - p_\theta(x_t \mid x_{<t})\|$: when a training example uses an arbitrary connector word or phrasing that the base model assigns $p_\theta = 10^{-4}$, SFT applies a massive gradient step to force that exact word, which can degrade the model's broader reasoning calibration (`Wu et al., 2025`). Dynamic Fine-Tuning rectifies this by multiplying each token's negative log-likelihood by its detached (stop-gradient) probability under the current policy:

$$\mathcal{L}_{\text{DFT}}(\theta) = -\frac{1}{|\mathcal{R}|} \sum_{t \in \mathcal{R}} \operatorname{sg}\!\bigl(p_\theta(x_t \mid x_{<t})\bigr) \log p_\theta(x_t \mid x_{<t})$$

Here $\operatorname{sg}(\cdot)$ is the stop-gradient operator (`detach()` / `mx.stop_gradient`). Differentiating shows that the effective token weight is $p_\theta(1 - p_\theta)$, which peaks at $p_\theta = 0.5$ (tokens on the decision boundary where the model is genuinely uncertain between plausible reasoning moves) and vanishes as $p_\theta \to 0$ (idiosyncratic noise tokens) or $p_\theta \to 1$ (already mastered tokens). Use `dft` when fine-tuning an already capable model on math, code, or chain-of-thought traces.

Typical: Use instead of `sft` when fine-tuning on reasoning traces or synthetic demonstrations where preserving base calibration matters.
Source: Wu et al., *On the Generalization of SFT: A Reinforcement Learning Perspective with Reward Rectification (DFT)* (2025), [arXiv:2508.05629](https://arxiv.org/abs/2508.05629).

### atelier.method-cpt
Continued Pretraining (`CPT`) trains next-token prediction across every token of raw unlabelled documents (`responses_only = False`) to inject domain corpus knowledge, new languages, or literary corpora.

Unlike instruction `SFT`, which masks user prompts and formats rows with chat delimiters, `CPT` (`Gururangan et al., 2020`) treats each dataset row's `text` column as a continuous document stream and minimizes causal language modeling loss across all token positions $t = 1 \dots T$:

$$\mathcal{L}_{\text{CPT}}(\theta) = -\frac{1}{T} \sum_{t=1}^{T} \log p_\theta(x_t \mid x_{<t})$$

Here $x_1, \dots, x_T$ is a packed document chunk of length `max_length`. Turn `packing = True` so short documents concatenate back-to-back with `<eos>` separators and 100% of each batch window carries real text. Because `CPT` shifts internal factual and lexical representations rather than just surface turn formatting, use a slightly higher LoRA rank (`lora_r = 32` or `64` with `rslora = True`, `target_modules = all-linear`) and a gentler learning rate (`5e-5` to `1e-4`), and unfreeze `train_embeddings` (with `embedding_lr = 1e-5`) only if the corpus introduces heavy out-of-distribution vocabulary. Follow `CPT` with a short `SFT` pass to restore conversational turn-taking.

Typical: Use on raw domain corpora with `packing = True`, `lora_r = 32` (`rslora = True`), and `learning_rate = 5e-5`–`1e-4`.
Source: Gururangan et al., *Don't Stop Pretraining: Adapt Language Models to Domains and Tasks* (2020), [arXiv:2004.10964](https://arxiv.org/abs/2004.10964).

### atelier.method-dpo
Direct Preference Optimization (`DPO`, `Rafailov et al., 2023`) aligns a policy directly on paired `(prompt, chosen, rejected)` responses using the closed-form mapping between reward functions and KL-constrained optimal policies.

Instead of fitting a separate neural reward model and running unstable actor-critic RL, `DPO` substitutes the analytical relation $r(x, y) = \beta \log \frac{\pi_\theta(y \mid x)}{\pi_{\text{ref}}(y \mid x)} + \beta \log Z(x)$ directly into the Bradley-Terry preference model, yielding a clean supervised binary cross-entropy loss over log-probability ratios:

$$\mathcal{L}_{\text{DPO}}(\theta) = -\mathbb{E}_{(x, y_w, y_l)}\!\left[\log \sigma\!\left(\beta \log \frac{\pi_\theta(y_w \mid x)}{\pi_{\text{ref}}(y_w \mid x)} - \beta \log \frac{\pi_\theta(y_l \mid x)}{\pi_{\text{ref}}(y_l \mid x)}\right)\right]$$

Here $y_w$ is the `chosen` response, $y_l$ is the `rejected` response, $\pi_{\text{ref}}$ is the frozen initial policy (or base checkpoint when training a LoRA adapter), and $\beta$ is `beta` (`0.1` by default). Note a huge memory advantage when `adapter = lora`: ATELIER does not load a second copy of the base model for $\pi_{\text{ref}}$; it evaluates $\pi_{\text{ref}}$ simply by disabling the LoRA adapter branch (or caching reference log-probs once when `precompute_ref = True`)! Always use a $10\times$ lower learning rate than SFT (`1e-5` to `2e-5` for LoRA) and train for `1` epoch.

Typical: Use on paired `(prompt, chosen, rejected)` datasets with `beta = 0.1`, `learning_rate = 1e-5`–`2e-5`, and `precompute_ref = True`.
Source: Rafailov et al., *Direct Preference Optimization: Your Language Model is Secretly a Reward Model* (2023), [arXiv:2305.18290](https://arxiv.org/abs/2305.18290).

### atelier.method-orpo
Odds Ratio Preference Optimization (`ORPO`, `Hong, Lee & Thorne, 2024`) combines supervised fine-tuning on `chosen` with a reference-free log-odds ratio penalty against `rejected` in a single pass.

Standard alignment requires two separate stages; first running `SFT` so the model learns the target domain format, and then running `DPO` with a frozen reference model $\pi_{\text{ref}}$. `ORPO` merges both stages into a single reference-free objective by adding a $\beta$-weighted log-odds ratio term directly onto the SFT negative log-likelihood of the preferred response $y_w$:

$$\mathcal{L}_{\text{ORPO}}(\theta) = \mathcal{L}_{\text{SFT}}(\theta; x, y_w) - \beta \log \sigma\!\left(\log \frac{\operatorname{odds}_\theta(y_w \mid x)}{\operatorname{odds}_\theta(y_l \mid x)}\right), \qquad \operatorname{odds}_\theta(y \mid x) = \frac{\bar{p}_\theta(y \mid x)}{1 - \bar{p}_\theta(y \mid x)}$$

Here $\bar{p}_\theta(y \mid x) = \exp\!\left(\frac{1}{|y|}\sum_{t=1}^{|y|} \log p_\theta(y_t \mid x, y_{<t})\right)$ is the geometric-mean per-token probability of completion $y$ and $\beta$ is `beta` (`0.1`–`0.2`). Because the odds ratio naturally suppresses $y_l$ most strongly when $\bar{p}_\theta(y_w \mid x)$ is still moderate while $\mathcal{L}_{\text{SFT}}$ anchors fluent generation, `ORPO` needs no reference model $\pi_{\text{ref}}$ at all. One stage cuts memory by 50%.

Typical: Use when aligning a checkpoint on `(prompt, chosen, rejected)` data in one pass (`beta = 0.1`, `learning_rate = 2e-5`–`5e-5`).
Source: Hong, Lee & Thorne, *ORPO: Monolithic Preference Optimization without Reference Model* (2024), [arXiv:2403.07691](https://arxiv.org/abs/2403.07691).

### atelier.method-cpo
Contrastive Preference Optimization (`CPO`, `Xu et al., 2024`) and `SimPO` (`Meng et al., 2024`) optimize a reference-free preference margin paired with an optional `cpo_alpha` SFT loss.

By approximating the reference policy in DPO as a uniform ideal policy, `CPO` eliminates the frozen reference model $\pi_{\text{ref}}$ and optimizes a reference-free preference loss $\mathcal{L}_{\text{pref}}$ alongside a weighted SFT cross-entropy anchor on the chosen response $y_w$:

$$\mathcal{L}_{\text{CPO}}(\theta) = -\log \sigma\!\bigl(\beta \, s_\theta(x, y_w) - \beta \, s_\theta(x, y_l) - \gamma\bigr) + \alpha_{\text{CPO}} \, \mathcal{L}_{\text{SFT}}(\theta; x, y_w)$$

Here $\alpha_{\text{CPO}}$ is `cpo_alpha`, $\gamma$ is `simpo_gamma`, and $s_\theta(x, y)$ is either the sum of log-probabilities (when `cpo_loss = sigmoid`) or the length-normalized average log-probability $\frac{1}{|y|} \log \pi_\theta(y \mid x)$ (when `cpo_loss = simpo`). Dropping $\pi_{\text{ref}}$ halves the number of forward passes per preference pair from 4 to 2! When refining an already instruction-tuned model against length bias, select `cpo_loss = simpo` with `beta = 2.0`, `simpo_gamma = 0.5`, and `cpo_alpha = 0.0`–`0.2`; when adapting a raw base model on preference pairs, keep `cpo_loss = sigmoid` with `cpo_alpha = 1.0`.

Typical: Use `cpo_loss = simpo` (`beta = 2.0, simpo_gamma = 0.5`) for length-unbiased preference tuning, or `sigmoid` (`cpo_alpha = 1.0`) for joint SFT+preference.
Source: Xu et al., *Contrastive Preference Optimization* (2024), [arXiv:2401.08417](https://arxiv.org/abs/2401.08417); Meng, Xia & Chen, *SimPO* (2024), [arXiv:2405.14734](https://arxiv.org/abs/2405.14734).

### atelier.method-kto
Kahneman-Tversky Optimization (`KTO`, `Ethayarajh et al., 2024`) aligns models from unpaired binary feedback `(prompt, completion, label)` without requiring matched `(chosen, rejected)` pairs.

Collecting paired $(y_w, y_l)$ responses for the exact same prompt $x$ is expensive; real-world interaction logs almost always consist of single completions marked with a binary thumbs-up (`label = True`) or thumbs-down (`label = False`) signal. Grounded in Kahneman & Tversky's prospect theory of human utility, `KTO` defines an implied KL reward $r_\theta(x, y) = \beta \log \frac{\pi_\theta(y \mid x)}{\pi_{\text{ref}}(y \mid x)}$, estimates a non-negative KL reference point $z_0 = \max\bigl(0, \, \mathbb{E}_{x', y'}\bigl[\log \frac{\pi_\theta(y' \mid x')}{\pi_{\text{ref}}(y' \mid x')}\bigr]\bigr)$ across mismatched batch completions, and maximizes human-perceived utility:

$$\mathcal{L}_{\text{KTO}}(\theta) = \mathbb{E}_{x, y}\!\left[\lambda_y \Bigl(1 - \sigma\bigl(s_y \cdot (r_\theta(x, y) - z_0)\bigr)\Bigr)\right]$$

Here $s_y = +1$ (with weight $\lambda_y = \text{kto\_desirable}$) when `label` is true, and $s_y = -1$ (with weight $\lambda_y = \text{kto\_undesirable}$) when `label` is false. Because $z_0$ is estimated across the minibatch, keep `batch_size` $\ge 2$ (`4` preferred) and enable `precompute_ref = True`.

Typical: Use when your dataset has unpaired binary feedback (`prompt`, `completion`, `label`) with `beta = 0.1` and `learning_rate = 1e-5`.
Source: Ethayarajh et al., *KTO: Model Alignment as Prospect Theoretic Optimization* (2024), [arXiv:2402.01306](https://arxiv.org/abs/2402.01306).

### atelier.method-grpo
Group Relative Policy Optimization (`GRPO`, `Shao et al., 2024`) samples $G$ completions per prompt, scores them with verifiable `rewards`, and updates the policy using group-normalized advantages without a critic model.

In classic RLHF (`PPO`), training a separate value network $V_\phi$ of the same size as the policy $\pi_\theta$ doubles model memory and introduces high value-estimation variance on reasoning tasks. `GRPO` eliminates the value network completely: for each prompt $x$, it samples a group of $G = \text{group\_size}$ completions $y_1, \dots, y_G \sim \pi_{\theta_{\text{old}}}(\cdot \mid x)$, scores each completion with your selected verifiable `rewards` to obtain $r_1, \dots, r_G$, and uses the group mean as the baseline:

$$\mathcal{L}_{\text{GRPO}}(\theta) = -\frac{1}{G}\sum_{i=1}^{G} \frac{1}{Z_i}\sum_{t=1}^{|y_i|} \left[\min\!\Bigl(\rho_{i,t}(\theta) \hat{A}_i, \, \operatorname{clip}(\rho_{i,t}(\theta), 1-\varepsilon, 1+\varepsilon_{\text{high}})\hat{A}_i\Bigr) - \beta_{\text{KL}} \mathbb{D}_{\text{KL}}(\pi_\theta \|\pi_{\text{ref}})\right]$$

Here $\hat{A}_i = \frac{r_i - \operatorname{mean}(r)}{\operatorname{std}(r) + 10^{-4}}$ (or unscaled $r_i - \operatorname{mean}(r)$ with constant normalizer $Z_i = L_{\max}$ when `grpo_loss = dr_grpo`). On Apple Silicon, `GRPO` runs directly in MLX Metal (`Gülmez, 2025`). Pair `grpo_loss = dr_grpo` or `dapo` with `group_size = 4`–`8`, `gen_temperature = 0.9`, and `learning_rate = 5e-6`–`1e-5`.

Typical: Use for math, logic, code, and poetic scansion with verifiable `rewards` (`grpo_loss = dr_grpo`, `group_size = 4`–`8`, `learning_rate = 5e-6`).
Source: Shao et al., *DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models* (2024), [arXiv:2402.03300](https://arxiv.org/abs/2402.03300).

### atelier.method-rloo
REINFORCE Leave-One-Out (`RLOO`, `Ahmadian et al., 2024`) is an unbiased, critic-free policy-gradient algorithm that uses the average reward of the other $G - 1$ group samples as each completion's baseline.

Ahmadian et al. (`Back to Basics, 2024`) showed that much of PPO's machinery (learned value networks, GAE bootstrapping, heuristic value clipping) is unnecessary for language models because the entire prompt $x$ is known upfront and all actions are deterministic token transitions. Given $G = \text{group\_size}$ completions $y_1, \dots, y_G \sim \pi_\theta(\cdot \mid x)$ with KL-penalized sequence returns $R_i = r(x, y_i) - \beta_{\text{KL}} \log \frac{\pi_\theta(y_i \mid x)}{\pi_{\text{ref}}(y_i \mid x)}$, `RLOO` computes each trajectory's exact unbiased leave-one-out baseline:

$$A_i^{\text{RLOO}} = R_i - \frac{1}{G - 1} \sum_{j \neq i} R_j, \qquad \mathcal{L}_{\text{RLOO}}(\theta) = -\frac{1}{G} \sum_{i=1}^{G} A_i^{\text{RLOO}} \log \pi_\theta(y_i \mid x)$$

Here $A_i^{\text{RLOO}}$ is statistically independent of $R_i$, making the policy gradient estimator $100\%$ unbiased (unlike GRPO's standard-deviation division, which slightly biases the expectation). `RLOO` requires at least $G \ge 2$ (`4`–`8` recommended) and zero critic memory. Unbiased gradients need no critic.

Typical: Use as a clean, mathematically unbiased alternative to GRPO/PPO (`group_size = 4`–`8`, `kl_beta = 0.03`, `learning_rate = 5e-6`).
Source: Ahmadian et al., *Back to Basics: Revisiting REINFORCE Style Optimization for Learning from Human Feedback in LLMs (RLOO)* (2024), [arXiv:2402.14740](https://arxiv.org/abs/2402.14740).

### atelier.method-klpo
KL-Regularized Policy Optimization (`KLPO`) fits the policy directly toward the analytical Boltzmann distribution $\pi^*(y \mid x) \propto \pi_{\text{ref}}(y \mid x) \exp(R(x, y) / \beta)$ over sampled rollouts.

Rather than taking noisy first-order policy-gradient steps (`REINFORCE`) or clipping probability ratios (`PPO`), `KLPO` minimizes the discrepancy between the log-probability ratios $\beta \log \frac{\pi_\theta(y_i \mid x)}{\pi_{\text{ref}}(y_i \mid x)}$ and the centered rewards across a group of $G$ sampled completions (or per-token tilted distributions when `klpo_route = token`):

$$\mathcal{L}_{\text{KLPO}}(\theta) = \frac{1}{G} \sum_{i=1}^{G} \left(\beta \log \frac{\pi_\theta(y_i \mid x)}{\pi_{\text{ref}}(y_i \mid x)} - (r_i - \bar{r})\right)^{\!2}$$

Here $\beta$ is `kl_beta`, $r_i = R(x, y_i)$ is the verifier score of completion $i$, and $\bar{r} = \frac{1}{G}\sum_j r_j$ is the group mean reward (estimating the log-partition constant $\beta \log Z(x)$). Because the squared regression target bounds how far $\log(\pi_\theta / \pi_{\text{ref}})$ is pushed even when $r_i - \bar{r}$ is positive, `KLPO` resists the probability-ratio runaway that plagues unclipped policy gradients.

Runs on both MLX Metal and PyTorch.

Typical: Use when you want regression-stabilized KL policy updates (`klpo_route = sequence` or `token` with `topk`, `kl_beta = 0.05`).
Source: Azar et al., *A General Theoretical Paradigm to Understand Learning from Human Preferences* (2023), [arXiv:2310.12036](https://arxiv.org/abs/2310.12036).

### atelier.method-ppo
Proximal Policy Optimization (`PPO`, `Schulman et al., 2017`) trains an actor policy $\pi_\theta$ alongside a scalar value head $V_\phi$ using clipped importance-sampling ratios and KL regularization.

In `PPO`, each rollout step generates completions from the current policy, evaluates token rewards plus a per-token KL penalty $-\beta_{\text{KL}} \log \frac{\pi_\theta(y_t \mid s_t)}{\pi_{\text{ref}}(y_t \mid s_t)}$, estimates token-level advantages $\hat{A}_t$ using the learned value head $V_\phi(s_t)$, and updates both policy and value parameters under the clipped surrogate objective:

$$\mathcal{L}_{\text{PPO}}(\theta, \phi) = -\mathbb{E}_t\!\left[\min\!\bigl(\rho_t(\theta) \hat{A}_t, \, \operatorname{clip}(\rho_t(\theta), 1-\varepsilon, 1+\varepsilon)\hat{A}_t\bigr)\right] + c_V \, \mathbb{E}_t\!\left[(V_\phi(s_t) - R_t)^2\right]$$

Here $\varepsilon$ is `ppo_eps` (`0.2`) and $V_\phi(s_t)$ predicts expected return from state $s_t$.

While a learned value head can attribute credit to individual tokens inside a completion, warming up $V_\phi$ on a small dataset takes steps and adds value-head parameters. On verifiable math, code, or format tasks with small models, critic-free `grpo` (`dr_grpo`) or `rloo` converges faster and uses less unified memory; reserve `ppo` for runs where you specifically want token-level value attribution.

Typical: Use with `ppo_eps = 0.2`, `kl_beta = 0.05`, and `learning_rate = 5e-6`; prefer `grpo` or `rloo` for faster critic-free RL.
Source: Schulman et al., *Proximal Policy Optimization Algorithms* (2017), [arXiv:1707.06347](https://arxiv.org/abs/1707.06347).

### atelier.method-online_dpo
Online DPO (`Guo et al., 2024`) eliminates offline distribution shift by sampling candidate completions live from $\pi_\theta$ on every step, ranking them with your `judge` or `rewards`, and applying a DPO update.

Offline `DPO` trains on a fixed dataset of $(y_w, y_l)$ pairs recorded before training began. After 50–100 gradient steps, the policy $\pi_\theta$ has shifted away from the distribution that generated those static pairs, so offline DPO ends up pushing down rejected strings the model would no longer emit anyway while failing to penalize new on-policy hallucinations. `Online DPO` fixes that off-policy gap: on each step $t$, it draws $G \ge 2$ fresh completions $y_1, \dots, y_G \sim \pi_\theta(\cdot \mid x)$ at `gen_temperature`, scores them with your configured `judge` or verifiable `rewards` to pick the best rollout $y_w = \arg\max_i R(x, y_i)$ and worst rollout $y_l = \arg\min_i R(x, y_i)$, and immediately takes an on-policy DPO step:

$$\mathcal{L}_{\text{OnlineDPO}}(\theta) = -\log \sigma\!\left(\beta \log \frac{\pi_\theta(y_w \mid x)}{\pi_{\text{ref}}(y_w \mid x)} - \beta \log \frac{\pi_\theta(y_l \mid x)}{\pi_{\text{ref}}(y_l \mid x)}\right), \qquad y_w, y_l \sim \pi_\theta(\cdot \mid x)$$

Here $(y_w, y_l)$ are always on-policy samples! Runs directly on both MLX Metal and PyTorch.

Typical: Use when you have prompts (plus verifiable `rewards` or a `judge`) and want on-policy DPO without static preference pairs (`beta = 0.1`, `group_size = 4`).
Source: Guo et al., *Direct Language Model Alignment from Online AI Feedback (Online DPO)* (2024), [arXiv:2402.04792](https://arxiv.org/abs/2402.04792).

### atelier.method-xpo
Exploratory Preference Optimization (`XPO`, `Xie et al., 2024`) augments `Online DPO` with an optimism bonus that actively encourages the policy to explore responses outside the reference model's support.

Standard `Online DPO` samples only from the current policy $\pi_\theta$ and penalizes KL drift from $\pi_{\text{ref}}$, which can cause the policy to stay trapped inside the narrow set of responses that $\pi_{\text{ref}}$ already considers likely (`passive exploration`). Exploratory Preference Optimization (`XPO`, `Xie et al., 2024`) adds an explicit exploration bonus $\alpha_{\text{XPO}} \log \pi_\theta(y_l \mid x)$ to the online preference objective:

$$\mathcal{L}_{\text{XPO}}(\theta) = -\log \sigma\!\left(\beta \log \frac{\pi_\theta(y_w \mid x)}{\pi_{\text{ref}}(y_w \mid x)} - \beta \log \frac{\pi_\theta(y_l \mid x)}{\pi_{\text{ref}}(y_l \mid x)}\right) + \alpha_{\text{XPO}} \log \pi_\theta(y_l \mid x)$$

Here $(y_w, y_l)$ is the judge-ranked pair drawn on-policy and $\alpha_{\text{XPO}}$ is the optimism coefficient.

That extra term forces $\pi_\theta$ to systematically test and rule out uncertain candidate trajectories rather than collapsing prematurely onto the first mediocre template that beats a bad rollout. Runs on both MLX Metal and PyTorch.

Typical: Use instead of `online_dpo` when the base checkpoint has low initial pass rates and needs broader trajectory exploration (`beta = 0.1`, `gen_temperature = 0.9`).
Source: Xie et al., *Exploratory Preference Optimization: Harnessing Implicit Q*-Approximation for Sample-Efficient RLHF (XPO)* (2024), [arXiv:2405.21046](https://arxiv.org/abs/2405.21046).

### atelier.method-rlhf_reinforce
Classic `REINFORCE` (`Williams, 1992`) updates the policy along the score-function gradient $(R(x, y) - b) \nabla_\theta \log \pi_\theta(y \mid x)$ using an exponential moving-average reward baseline $b$.

Unlike `GRPO` and `RLOO`, which sample $G \ge 4$ completions per prompt to form a multi-sample group baseline, classic `REINFORCE` (`Williams, 1992`) can run with a single sampled rollout per prompt ($G = 1$) by tracking a scalar exponential moving average $b_t = \gamma b_{t-1} + (1 - \gamma) R_t$ of recent rewards across steps:

$$\mathcal{L}_{\text{REINFORCE}}(\theta) = -\mathbb{E}_{x, y \sim \pi_\theta}\!\Bigl[\bigl(R(x, y) - \beta_{\text{KL}} \mathbb{D}_{\text{KL}}(\pi_\theta \|\pi_{\text{ref}}) - b_t\bigr) \log \pi_\theta(y \mid x)\Bigr]$$

Here $b_t$ is the running scalar baseline and $\beta_{\text{KL}}$ is `kl_beta`. Because a single global baseline $b_t$ cannot distinguish an easy prompt from a hard prompt within the same batch, `rlhf_reinforce` has higher gradient variance than `rloo` or `grpo` when prompt difficulty varies widely, but it requires only $1$ rollout per prompt when generation budget is extremely tight on CPU.

Keep `learning_rate` conservative (`2e-6`–`5e-6`).

Typical: Use when rollout budget allows only 1–2 samples per prompt (`kl_beta = 0.05`, `learning_rate = 5e-6`); prefer `rloo` or `grpo` when $G \ge 4$ is affordable.
Source: Williams, *Simple Statistical Gradient-Following Algorithms for Connectionist Reinforcement Learning* (1992), [Machine Learning 8:229–256](https://doi.org/10.1007/BF00992696).

### atelier.method-reward
Reward Model training (`RewardTrainer`) attaches a scalar linear projection head $r_\theta(x, y) \in \mathbb{R}$ onto the transformer trunk and trains it on `(prompt, chosen, rejected)` pairs via Bradley-Terry ranking loss.

Rather than generating text tokens, a scalar Reward Model (`Ouyang et al., 2022`) reads a complete `(prompt, response)` sequence, extracts the final non-padding token's hidden state $h_{\text{last}} \in \mathbb{R}^{d}$, projects it through a linear score head $w_{\text{score}}^\top h_{\text{last}} \in \mathbb{R}$, and maximizes the log-probability that the chosen response $y_w$ scores higher than the rejected response $y_l$:

$$\mathcal{L}_{\text{RM}}(\theta) = -\mathbb{E}_{(x, y_w, y_l)}\!\Bigl[\log \sigma\bigl(r_\theta(x, y_w) - r_\theta(x, y_l)\bigr)\Bigr] + \eta_{\text{center}}\bigl(r_\theta(x, y_w) + r_\theta(x, y_l)\bigr)^2$$

Here $r_\theta(x, y)$ is the scalar reward output and the second term is enabled by `center_rewards = True` so scores stay centered around $0$. Once trained, your saved reward checkpoint can be plugged directly into ATELIER's `judge` field to drive `Online DPO`, `XPO`, `PPO`, or `RLOO` on tasks that lack a programmatic rule verifier!

Train for `1` epoch with `center_rewards = True`.

Typical: Train for `1` epoch on paired preference data with `center_rewards = True` and `learning_rate = 2e-5`–`5e-5`.
Source: Hugging Face TRL Contributors, *TRL RewardTrainer Documentation* (2024), [TRL RewardTrainer documentation](https://huggingface.co/docs/trl/main/en/reward_trainer).

### atelier.method-prm
Process Reward Model training (`PRMTrainer`, `Lightman et al., 2023`) trains a token-level verifier to score the correctness of every intermediate step inside a multi-step reasoning chain.

Outcome reward models (`method = reward`) score only the final answer, which leaves multi-step reasoning credit assignment ambiguous: did a failed 10-step math proof go wrong at step 2 or step 9? A Process Reward Model (`Lightman et al., 2023`; `Wang et al., 2024`) resolves step-level credit by splitting each reasoning trace along `step_separator` (`\n\n`) and supervising the hidden state at the final token $t_k$ of each step $k = 1 \dots K$ against its step correctness label $c_k \in \{0, 1\}$:

$$\mathcal{L}_{\text{PRM}}(\theta) = -\frac{1}{K} \sum_{k=1}^{K} \Bigl[c_k \log p_\theta(+ \mid x, s_{\le k}) + (1 - c_k) \log p_\theta(- \mid x, s_{\le k})\Bigr]$$

Here $s_{\le k}$ is the reasoning prefix up to step $k$ and $c_k$ is the step label (`completions` + `labels` in the dataset). A trained PRM can rank candidate `<think>` chains by their minimum or product step score (`best-of-N` verification) and catch subtle logical fallacies inside otherwise right-looking answers.

Typical: Use on step-annotated reasoning datasets (`Math-Shepherd` or `PRM800K` format) with `step_separator = \n\n` and `learning_rate = 2e-5`.
Source: Lightman et al., *Let's Verify Step by Step* (2023), [arXiv:2305.20050](https://arxiv.org/abs/2305.20050); Wang et al., *Math-Shepherd* (2024), [arXiv:2312.08935](https://arxiv.org/abs/2312.08935).

### atelier.method-decision
The `Decision` trainer (`CPUFastDecisionModel` in `bistro/data_pipeline.py`) trains a fast multi-class classification or routing head over pooled representations for instant categorical prediction.

When your goal is fast categorical routing, sentiment/intent classification, safety filtering, or discrete rubric grading rather than open-ended text generation, autoregressively decoding tokens is $20\times$ slower than necessary. The `Decision` trainer (`bistro/data_pipeline.py:934-1207`) maps each unique string or integer label in your dataset's target column to a class index $c \in \{0, \dots, C-1\}$ and minimizes multi-class cross-entropy over class logits $z_c$:

$$\mathcal{L}_{\text{Decision}}(\theta) = -\log \frac{\exp(z_{y})}{\sum_{c=0}^{C-1} \exp(z_c)}$$

Here $y \in \{0, \dots, C-1\}$ is the ground-truth class index and $z \in \mathbb{R}^{C}$ is the classification logit vector. Training takes seconds on CPU or Apple Silicon, and once complete, the ATELIER dashboard exposes a live prediction box (`run_live_decision_prediction`) that returns the predicted class label and calibrated class probability distribution in milliseconds. Under the hood, `CPUFastDecisionModel` extracts frozen or fine-tuned token embeddings and passes pooled sentence representations through a lightweight classification projection, making it ideal for building low-latency intent routers, toxicity gates, and rubric graders that run in $< 2$ ms per query.

Typical: Use on tabular or text-classification datasets (`text` + `label` columns) when you need millisecond categorical predictions with calibrated probabilities.
Source: Guo et al., *On Calibration of Modern Neural Networks* (2017), [arXiv:1706.04599](https://arxiv.org/abs/1706.04599).

### atelier.method-vision_sft
Vision SFT (`VisionSFTDataCollator` in `bistro/data_pipeline.py`) fine-tunes multimodal vision-language checkpoints (`SmolVLM`, `Qwen2-VL`, `Qwen2.5-VL`) on paired `(image, prompt, response)` examples.

Multimodal vision-language models project image patches from a vision encoder (`SigLIP` or `ViT`) through a spatial connector into the language model's token embedding stream, interleaving visual tokens with text tokens before running causal self-attention. `Vision SFT` (`bistro/data_pipeline.py:866-930`) loads each row's image (`PIL.Image`, local path, or dataset `image`/`images` column), runs the checkpoint's `AutoProcessor` to construct `pixel_values` alongside tokenized chat messages, and masks all visual patch tokens and user prompt tokens with $-100$ so cross-entropy loss is computed strictly on the assistant's text response:

$$\mathcal{L}_{\text{VLM}}(\theta) = -\frac{1}{|\mathcal{R}|} \sum_{t \in \mathcal{R}} \log p_\theta(y_t \mid \text{Patches}(I), \, x_{\text{prompt}}, \, y_{<t})$$

Here $\text{Patches}(I)$ are the projected visual tokens from image $I$. Keep `batch_size = 1` or `2` (with `grad_accum = 4`–`8`) because high-resolution image patch grids expand each example's sequence length by hundreds of visual tokens.

Typical: Use with `HuggingFaceTB/SmolVLM-256M-Instruct` or `SmolVLM-500M-Instruct`, `lora_r = 16`, `batch_size = 1`–`2`, and `learning_rate = 1e-4`.
Source: Marafioti et al., *SmolVLM: Redefining Small and Efficient Multimodal Models* (2025), [SmolVLM model card](https://huggingface.co/HuggingFaceTB/SmolVLM-256M-Instruct).

### atelier.struct_seed
This integer seeds the deterministic coordinate partition map $\pi(i, j)$ in `GPart` structured adapters so the frozen group assignment can be reconstructed identically at load time.

Because `GPart` stores only the $d$-element parameter vector $v \in \mathbb{R}^{d}$ rather than a massive index lookup table of size $m \times n$, the loader reconstructs which weight coordinate $(i, j)$ belongs to which group $g \in \{0, \dots, d-1\}$ from `struct_seed` (`42` by default). Keep `struct_seed` fixed between training and evaluation.

Typical: `42` (keep unchanged unless comparing two independent random coordinate partitions in `GPart`).
Source: Mandica et al., *GPart: Group Partitioning for Ultra-Compact Fine-Tuning* (2026), [arXiv:2605.14841](https://arxiv.org/abs/2605.14841).

### atelier.optimizer-betas
Optimizer betas ($\beta_1, \beta_2$) set the exponential moving-average decay factors for the first moment (momentum $m_t$) and second moment (squared-gradient variance $v_t$) in Adam-family optimizers.

On each step $t$, adaptive optimizers (`AdamW`, `Sophia`, `Lion`, `AdEMAMix`, `Prodigy`) update their running gradient statistics using exponential decay weights $\beta_1, \beta_2 \in [0, 1)$:

$$m_t = \beta_1 m_{t-1} + (1 - \beta_1) g_t, \qquad v_t = \beta_2 v_{t-1} + (1 - \beta_2) g_t^2$$

Here $\beta_1$ controls momentum memory (with effective horizon $\frac{1}{1 - \beta_1}$ steps: $\beta_1 = 0.9$ averages roughly the last $10$ steps) and $\beta_2$ controls per-coordinate variance smoothing (with horizon $\frac{1}{1 - \beta_2}$: $\beta_2 = 0.999$ averages $1{,}000$ steps, while $\beta_2 = 0.95$ averages $20$ steps). In LLM training (`Llama`, `Qwen`, `SmolLM2`), lowering $\beta_2$ from PyTorch's classic default $0.999$ down to $0.95$ or $0.98$ is important on short runs (50–300 steps) or large token batches: with $\beta_2 = 0.999$, $v_t$ reacts too slowly when a sudden gradient spike hits an attention projection, whereas $\beta_2 = 0.95$ adapts the denominator $\sqrt{\hat{v}_t}$ within 20 steps to absorb the spike! For `Lion`, standard betas are $(0.9, 0.99)$ or $(0.95, 0.98)$.

Typical: `(0.9, 0.95)` or `(0.9, 0.98)` for LLM fine-tuning on short/medium horizons; `(0.9, 0.99)` for `Lion`.
Source: Loshchilov & Hutter, *Decoupled Weight Decay Regularization (AdamW)* (2017), [arXiv:1711.05101](https://arxiv.org/abs/1711.05101).

### atelier.optimizer-eps
Optimizer epsilon ($\epsilon$) is the small positive damping constant added to the denominator $\sqrt{\hat{v}_t} + \epsilon$ in adaptive optimizers to prevent division by zero when historical gradients are tiny.

In `AdamW` and related second-moment preconditioners, each coordinate's step is normalized by its root-mean-square historical gradient plus $\epsilon$:

$$\Delta \theta_t = -\eta_t \frac{\hat{m}_t}{\sqrt{\hat{v}_t} + \epsilon}$$

Here $\epsilon$ is `optimizer-eps` (`1e-8` by default). While $\epsilon = 10^{-8}$ is often treated as a purely numerical guard, it also sets the maximum amplification factor ($1 / \epsilon$) applied to coordinates whose historical gradients $\sqrt{\hat{v}_t}$ have been near zero (such as rare vocabulary rows in `embed_tokens` or freshly activated attention heads). When training in `bfloat16` or `float16` where underflow can round small squared gradients $g_t^2$ to zero, or when a noisy RL objective (`GRPO`, `PPO`) produces intermittent sparse gradients, raising $\epsilon$ from $10^{-8}$ to $10^{-6}$ or $10^{-5}$ caps the maximum per-coordinate step multiplier and prevents sudden single-step parameter jumps. Keep at `1e-8` for standard fp32-state `AdamW` and raise to `1e-6` if mixed-precision updates spike.

Typical: `1e-8` for standard fp32-master-state AdamW; `1e-6` when damping rare-coordinate spikes in mixed precision or RL.
Source: PyTorch Contributors, *torch.optim.AdamW Reference* (2024), [PyTorch optimizer reference](https://docs.pytorch.org/docs/stable/optim.html).

### atelier.optimizer-momentum
In SGD, Muon, Lion, and heavy-ball optimizers, momentum ($\mu \in [0, 1)$) sets the fraction of the previous update velocity $v_{t-1}$ carried forward into step $t$.

First-order momentum accumulates a velocity vector $v_t$ across consecutive minibatches so components that point consistently downhill accelerate while high-curvature cross-valley oscillations cancel out:

$$v_t = \mu v_{t-1} + g_t, \qquad \theta_{t+1} = \theta_t - \eta_t v_t$$

Here $\mu$ is `optimizer-momentum` (`0.9` or `0.95` by default) and $g_t$ is the current gradient (followed by Newton-Schulz matrix orthogonalization in `Muon`). Without momentum ($\mu = 0$, plain SGD), narrow ravines in transformer attention and MLP loss surfaces force tiny learning rates because gradients point across the ravine walls rather than along the valley floor. Setting $\mu = 0.9$ averages roughly $\frac{1}{1 - 0.9} = 10$ consecutive gradient directions; `Muon` typically uses $\mu = 0.95$ ($20$-step horizon) with Nesterov lookahead so the Newton-Schulz orthogonalizer acts on a low-noise velocity matrix. Lower $\mu$ to `0.85` only when minibatch size is very large and gradients change regime rapidly. Note that in `AdamW`, first-moment momentum is configured via the first entry $\beta_1$ of `optimizer-betas` (`0.9, 0.999`), whereas `optimizer-momentum` applies directly to `SGD`, `Muon`, `Nesterov`, and heavy-ball optimizer families.

Typical: `0.95` for `Muon` (`mlx:muon` / `Muon`); `0.9` for `SGD` and standard momentum optimizers.
Source: pytorch-optimizer Contributors, *Momentum & Muon Optimizer Reference* (2024), [pytorch-optimizer documentation](https://pytorch-optimizers.readthedocs.io/en/latest/optimizer/).

### atelier.optimizer_params
This JSON object passes optimizer-specific keyword overrides (such as `{"betas": [0.9, 0.95], "eps": 1e-8, "ns_steps": 5}`) directly to the selected PyTorch or MLX optimizer constructor.

With 133 PyTorch optimizers (`bistro/optimizers.py`) and 16 MLX optimizers (`bistro_local/train/optimizers.py`) available in `optimizer`, exposing a dedicated UI slider for every specialized hyperparameter (`Muon` Newton-Schulz iteration count `ns_steps`, `GaLore` projection rank `rank` and `update_proj_gap`, `AdEMAMix` slow-EMA `alpha` and `beta3`, `SophiaG` Hessian update interval `k` and clipping threshold `rho`, or `CPUMicroAdam` density fraction $k = 0.01$ and ring-buffer depth $m = 10$) would clutter the main stage; entering a JSON dictionary in `optimizer_params` merges your overrides on top of the selected optimizer's validated defaults right before construction. Any key not recognized by the chosen optimizer class is safely filtered or validated against its signature so switching from `SophiaG` back to `AdamW` does not crash the trainer. Leave as `{}` (`empty`) to use each optimizer's curated literature defaults, or override specific keys when running optimizer-research ablations. For example, passing `{"ns_steps": 6}` when `optimizer = muon` increases Newton-Schulz orthogonalization precision, while passing `{"weight_decay": 0.05}` overrides decoupled decay directly in the constructor dictionary.

Typical: Leave empty (`{}`) for curated defaults, or pass a JSON dict such as `{"betas": [0.9, 0.95]}` for targeted overrides.
Source: pytorch-optimizer Contributors, *Optimizer Constructor Signatures* (2024), [pytorch-optimizer documentation](https://pytorch-optimizers.readthedocs.io/en/latest/optimizer/).

### atelier.lora_init
This selector chooses the starting values of the LoRA factors $A$ and $B$ before training; the update is $\Delta W = (\alpha/r)BA$ and only the factors train.

$$A \in \mathbb{R}^{r \times d_{\text{in}}}, \qquad B \in \mathbb{R}^{d_{\text{out}} \times r}, \qquad \Delta W = \tfrac{\alpha}{r} B A$$

Here $r$ is Rank r, $\alpha$ is Alpha α, and the initialization decides whether the adapter starts as a no-op or already carries part of the base weight's structure. The default Kaiming draw gives $A$ random values and $B$ zero, so $\Delta W = 0$ at step zero and training begins from the untouched checkpoint. SVD-based starts such as PiSSA, EVA and LoftQ instead factor the pretrained weight itself and put its principal directions into the trainable factors; early steps then refine existing structure instead of growing an update from nothing. Those starts can converge faster on small data, but they depend on the checkpoint's weights and sometimes need extra setup time. ATELIER only applies this control to torch LoRA-family runs; MLX keeps its own initialization. Source: Hu et al. (2021); Meng et al., PiSSA (2024); PEFT `init_lora_weights` documentation.

Typical: `default` for a portable baseline; `pissa` for short SFT runs on a fixed checkpoint.
Source: Hu et al., *LoRA* (2021), [arXiv:2106.09685](https://arxiv.org/abs/2106.09685); PEFT 0.21 tuner documentation.

#### default
Use PEFT's Kaiming initialization for $A$ and zeros for $B$, so the adapter contributes nothing at step zero. This is the portable baseline: it needs no extra model passes, works with any checkpoint and is what a plain LoRA run uses. Source: PEFT `init_lora_weights="default"`.

#### gaussian
Draw the adapter factors from a Gaussian distribution instead of Kaiming uniform scaling. The update still starts near zero when $B$ is zeroed, but the variance of $A$ differs, which changes the scale of early gradients. Use it only when matching a published recipe that names Gaussian initialization. Source: PEFT 0.21 tuner documentation.

#### pissa
Initialize from a truncated SVD of the pretrained weight, putting its principal singular directions into the trainable factors and leaving the residual frozen. Training then refines the checkpoint's dominant structure from the first step. It needs a one-time decomposition of the selected target matrices and is tied to that checkpoint; a different base means a different start. Source: Meng et al., *PiSSA: Principal Singular Values and Singular Vectors Adaptation* (2024).

#### pissa_niter_4
Run four randomized SVD iterations for PiSSA's decomposition instead of the default smaller count. The extra iterations approximate the leading singular directions more accurately, at the cost of a longer setup pass over the weights. Choose it when initialization quality matters more than a few seconds of startup. Source: PEFT PiSSA initialization options.

#### olora
Factor the base weight once, keep the orthogonal part frozen and train only the low-rank residual. The update starts from a well-conditioned decomposition of the checkpoint rather than from random noise, which can stabilize early steps. It adds an SVD setup pass and is specific to the selected base. Source: Bu et al., *OLoRA* (2024); PEFT initialization options.

#### corda
Build the adapter factors from a covariance-aware decomposition of the checkpoint and its calibration data, preserving directions important to a chosen corpus. In ATELIER this is the knowledge-oriented variant, so the init needs the illustrative data the tuner expects. It costs more setup than random starts and is not portable across datasets. Source: PEFT CorDA initialization documentation.

#### eva
Use eigenvalue-based initialization: decompose the pretrained weight's covariance and start the adapter from its dominant eigen-directions. It targets the same goal as PiSSA, retaining the checkpoint's strongest structure, with a different factorization cost. Compare a short run against `default` before committing to a long one. Source: PEFT EVA initialization documentation.

#### loftq
Quantization-aware initialization that chooses low-rank factors to minimize the error introduced by a low-bit base weight. It is most useful with 4-bit or 8-bit QLoRA, where a random start can amplify weight round-off. Setup takes longer because it works layer by layer against the quantized weights. Source: Li et al., *LoftQ* (2023); PEFT initialization documentation.

### atelier.peft_block_size
This number sets the block width of structured rotation adapters such as OFT, BOFT and Road, clamped to a divisor of each target layer's hidden dimension.

$$b = \max\{\,d : d \mid d_{\text{hidden}},\ d \le b_{\text{requested}}\,\}$$

Here $b$ is the applied block size, $d_{\text{hidden}}$ is the width of the chosen weight matrix and $b_{\text{requested}}$ is this control. A small block constrains each rotation to act on a few channels, which is cheaper but expresses less; a large block approaches a full orthogonal rotation and costs more compute and parameters. ATELIER reads the real hidden widths from weight headers and rounds down to a valid divisor, so the applied value can be smaller than the dial. OFT and BOFT use it as their block width, Road as the layer-grouping width, and C3A as a structured-kernel size. Other adapters ignore it. Source: Qiu et al., OFT (ICLR 2023); Liu et al., BOFT (ICLR 2024).

Typical: `32` for a small model; `64`–`128` when the hidden width is large and step time allows.
Source: PEFT 0.21 OFT/BOFT tuner configurations; kit `train/methods.py` (`_largest_divisor`).

### atelier.peft_n_frequency
This number sets how many fixed spectral coefficients FourierFT and WaveFT train for each adapted weight, instead of learning a full low-rank matrix.

$$\Delta W = \sum_{k=1}^{n} c_k\,\Phi_k$$

Here $n$ is this control, $c_k$ are the trainable coefficients and $\Phi_k$ are fixed Fourier or wavelet basis matrices determined by the weight's shape. The basis never trains, so storage is small; expressivity is bounded by the number of frequencies kept, a limit that differs from a low-rank factor's rank even when both are called a budget. ATELIER caps the request against a size derived from the hidden dimension. It then passes the result to the tuner. Raise the number when a validation loss plateau suggests the basis is too small, or lower it when memory and step time dominate the run. Source: PEFT 0.21 FourierFT/WaveFT tuner documentation.

Typical: `1000` as a starting sweep point; increase only when the loss curve is still improving.
Source: PEFT 0.21 `fourierft` and `waveft` tuner configurations.

### atelier.num_virtual_tokens
This number sets the length of the learned continuous prefix used by prompt, prefix, P-tuning, multitask prompt and cartridge adapters.

$$P \in \mathbb{R}^{n \times d}, \qquad n = \text{this control}$$

Here $P$ is the trainable prefix, $n$ is its token count and $d$ is the model's hidden width. Every generated token attends to those prefix positions, so a longer prefix gives the adapter more room to steer attention but consumes context and adds work to each step. It has no effect on LoRA-style adapters, which change weights rather than prompts. ATELIER passes it to prompt-family tuners and uses it as the adapter length for Adaption Prompt. Start short, then increase while watching validation loss and time to first token. Source: Lester et al. (2021); Li and Liang (2021).

Typical: `16` for a prompt adapter; `64` when the task needs more learned context.
Source: Lester et al., *The Power of Scale for Parameter-Efficient Prompt Tuning* (EMNLP 2021); Li and Liang, *Prefix-Tuning* (ACL 2021).

### atelier.merge_when_done
This switch folds the trained adapter into the base weights at the end of a torch run, producing one checkpoint with no separate adapter file.

$$W_{\text{merged}} = W_0 + \tfrac{\alpha}{r} B A$$

Here $W_0$ is the frozen base matrix and $B A$ is the learned low-rank update. Merging removes PEFT dispatch from later inference, so generation follows the ordinary model path and the adapter can no longer be detached or blended with another one. It is a post-training step: the training itself still uses the adapter. Keep it off while experimenting, and turn it on when exporting a standalone model. Structured adapters and prompt-learning tuners may not be mergeable; the run reports that case instead of silently producing an incomplete model. Source: PEFT `merge_and_unload`.

Typical: off during ablations; on for an export meant to load without PEFT.
Source: Mangrulkar et al., *PEFT model merging* (2023), [PEFT model merging](https://huggingface.co/docs/peft/main/en/developer_guides/model_merging).

### atelier.merged_precision
This selector chooses the numeric dtype of the weights after an adapter is merged into the base, when `Merge into base when done` is on.

Here the request is resolved against what the run actually loaded: `trained` keeps the precision used during training, `unquantized` writes a full-precision copy when the source was quantized, and the explicit bf16, fp16 and fp32 choices force a cast. The 8-bit and 4-bit choices keep a quantized base and are only valid when the loaded checkpoint carries a compatible quantization map. A cast can round away small adapter deltas, so compare a few greedy generations after merging rather than assuming the exported model equals the peft-wrapped one. A wider dtype preserves detail but increases download size and memory. Source: PEFT merging and Optimum-Quanto serialization.

Typical: `trained` for a faithful export; `bfloat16` when the serving runtime prefers it.
Source: Hugging Face PEFT merge guide; Optimum-Quanto, [Optimum-Quanto](https://github.com/huggingface/optimum-quanto).

#### trained
Keep the dtype the model used during the run. This is the faithful default: no extra cast is applied, and the merged weights match what inference saw. Choose it when comparing the exported model against an adapter-attached checkpoint.

#### unquantized
Write a full-precision merged model even when the base was quantized during training. This maximizes compatibility with loaders that cannot read the quantization map, at the cost of a much larger checkpoint. Check that the original quantized weights are still available to reconstruct from.

#### bfloat16
Cast the merged weights to bfloat16. It keeps a wide exponent range with half the bytes of fp32 and is the usual serving choice on Apple silicon and recent accelerators. Verify that the deployment runtime handles bfloat16 before selecting it.

#### float16
Cast the merged weights to float16. It is compact and widely supported, but its narrower exponent range can overflow on models with large activations. Prefer bfloat16 when the runtime supports it.

#### float32
Keep or cast the merged weights to single precision. It preserves the most detail and is the safest reference for numerical comparisons, but doubles the file size against 16-bit formats and increases load time.

#### q8
Merge while keeping an 8-bit quantized base where the loaded checkpoint supports it. The result stays small, but adapter deltas are rounded to the base's quantization grid. Use it only when the serving path can read that format.

#### q4
Merge while keeping a 4-bit quantized base where the loaded checkpoint supports it. This gives the smallest export and the largest quantization error. Compare generated text against the unquantized merged model before publishing.

### atelier.upload_mode
This selector decides which finished artifacts a run publishes to the Hub: the adapter alone, the adapter plus a merged model, or the merged model alone.

Here `adapter` writes only the small PEFT folder and is the usual choice for reversible experiments; `both` also writes a standalone merged checkpoint into a second repository; `merged` writes only that complete model. Each mode needs the matching repository field filled before publishing. A merged artifact loses the ability to detach or blend adapters, but loads without PEFT; an adapter-only artifact is small and keeps the base reusable. The run still produces local artifacts regardless of this choice, so publishing is a separate decision from saving. Source: PEFT `save_pretrained` and Hub commit helpers.

Typical: `adapter` for experiments; `both` when one model must be shared with people who do not use adapters.
Source: Hugging Face PEFT documentation; Hugging Face Hub `create_commit`.

#### adapter
Publish only the trained adapter folder. This is small, quick to upload and keeps the base checkpoint untouched. The reader needs the same base model and PEFT to use it.

#### both
Publish the adapter and a merged standalone model in two repositories. This costs more upload time and storage but serves both workflows. Fill both repository fields; the merged one must be separate from the adapter's.

#### merged
Publish only the merged standalone model. It loads as an ordinary checkpoint without PEFT, but later runs cannot detach or reblend the adapter. Fill the merged-model repository field.

### atelier.merged_repo
This text field names a separate Hub repository for the merged model when `Upload` includes one.

Leave it blank to use the kit's default naming, or give an `owner/name` id you can write to. Blank is fine. The adapter and merged model need different repositories: writing both into one folder would mix incompatible config and weight files, so a name that looks convenient for one will corrupt the other if reused. A write-capable token is required; a read token can load models but cannot publish. The field appears only when the upload mode requests a merged artifact. Local saving works without it. Use a fresh repository for each ablation so earlier merges remain available for comparison. Source: Hugging Face Hub repository commit API.

Typical: blank for the default name; an explicit `you/model-name` when publishing a standalone merge.
Source: Hugging Face Hub, `HfApi.create_commit`.
