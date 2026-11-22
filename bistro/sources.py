"""Works the Bistro implements or follows, grouped by tab; rendered in-app (Sources & References) and in the README."""
from __future__ import annotations

import html as _html

AX = "https://arxiv.org/abs/"
GH = "https://github.com/"
HF = "https://huggingface.co/"
TC = "https://transformer-circuits.pub/"

# (area, [(citation, what it supplies, url)])
SOURCES: list[tuple[str, list[tuple[str, str, str]]]] = [
    ("◉ BISTRO · INFERENCE", [
        ("Wolf et al. 2020, Transformers; generation strategies docs", "loading, GenerationConfig, cache, DoLa usage",
         HF + "docs/transformers/generation_strategies"),
        ("Holtzman et al. 2020, The Curious Case of Neural Text Degeneration", "nucleus (top-p) sampling", AX + "1904.09751"),
        ("Fan, Lewis & Dauphin 2018, Hierarchical Neural Story Generation", "top-k sampling", AX + "1805.04833"),
        ("Nguyen et al. 2024, Turning Up the Heat: Min-p Sampling", "min-p", AX + "2407.01082"),
        ("Meister et al. 2023, Locally Typical Sampling", "typical-p", AX + "2202.00666"),
        ("Keskar et al. 2019, CTRL", "repetition penalty", AX + "1909.05858"),
        ("Su et al. 2022, A Contrastive Framework for Neural Text Generation", "contrastive search", AX + "2202.06417"),
        ("Chuang et al. 2024, DoLa: Decoding by Contrasting Layers", "DoLa", AX + "2309.03883"),
        ("Sanchez et al. 2023, Stay on Topic with Classifier-Free Guidance", "CFG for LMs", AX + "2306.17806"),
        ("Saxena 2023, Prompt Lookup Decoding", "PLD", GH + "apoorvumang/prompt-lookup-decoding"),
        ("Chen et al. 2023, Position Interpolation; Peng et al. 2023, YaRN", "RoPE scaling",
         AX + "2306.15595"),
        ("Qwen3 model card, best practices", "thinking / non-thinking sampling", HF + "Qwen/Qwen3-0.6B"),
        ("Optimum-Quanto", "int8 / int4 / float8 quantization", GH + "huggingface/optimum-quanto"),
        ("PyTorch native CPU kernels (torch.ao dynamic int8 / fp16 via fbgemm / x86; tinygemm int4 & int8 weight-only, as in torchao)",
         "dynamic_int8, dynamic_fp16, int8_weight_only, int4_weight_only", GH + "pytorch/ao"),
        ("Ansel et al. 2024, PyTorch 2 (TorchDynamo + Inductor)", "torch.compile, max-autotune C++ GEMM templates",
         "https://docs.pytorch.org/docs/stable/torch.compiler.html"),
        ("Leviathan, Kalman & Matias 2023, Fast Inference from Transformers via Speculative Decoding",
         "draft / verify, lossless accept-or-resample", AX + "2211.17192"),
        ("Chen et al. 2023, Accelerating LLM Decoding with Speculative Sampling", "speculative sampling", AX + "2302.01318"),
        ("Timor et al. 2025, Lossless Speculative Decoding for Heterogeneous Vocabularies (ICML 2025)",
         "draft models with another tokenizer (UAG in Transformers)", AX + "2502.05202"),
        ("Elhoushi et al. 2024, LayerSkip", "early-exit self-speculation", AX + "2404.16710"),
        ("Zhang et al. 2024, Draft & Verify", "layer-skip self-speculation", AX + "2309.08168"),
        ("Xia et al. 2025, SWIFT", "picking skipped layers on the fly from the prompt", AX + "2410.06916"),
        ("Chen, Liang & Liu 2026, DFlash: Block Diffusion for Flash Speculative Decoding",
         "block drafter on fused target hidden states", AX + "2602.06036"),
        ("Cheng et al. 2026, DSpark (vLLM speculators docs)", "Markov head, confidence head, anchor sampling",
         "https://docs.vllm.ai/projects/speculators/en/latest/user_guide/algorithms/dspark/"),
        ("DFlare 2026, Scaling Up Draft Capacity for Block Diffusion Speculative Decoding",
         "per-layer fusion of target hidden states", AX + "2606.02091"),
        ("vLLM speculators", "DFlash / DFlash2 / DSpark / DFlare reference code and checkpoint format",
         GH + "vllm-project/speculators"),
        ("Chong, Kim, Kim & Choi 2026, NanoQuant (ICML 2026)", "sub-1-bit quantization", AX + "2602.06694"),
        ("Yadav et al. 2023, TIES-Merging; Yu et al. 2023, DARE", "adapter mixing", AX + "2306.01708"),
        ("Turner et al. 2023, Activation Addition", "ActAdd steering", AX + "2308.10248"),
        ("Rimsky (Panickssery) et al. 2024, Contrastive Activation Addition", "CAA steering", AX + "2312.06681"),
        ("Arditi et al. 2024, Refusal Is Mediated by a Single Direction", "directional ablation", AX + "2406.11717"),
    ]),
    ("◉ ATELIER · TRAINING", [
        ("von Werra et al., TRL", "SFT / DPO trainers, packing, NEFTune hooks", GH + "huggingface/trl"),
        ("Hu et al. 2021, LoRA", "low-rank adapters", AX + "2106.09685"),
        ("Dettmers et al. 2023, QLoRA", "quantized-base adapters; r 64, α 16, dropout 0.1", AX + "2305.14314"),
        ("Liu et al. 2024, DoRA", "weight-decomposed adapters", AX + "2402.09353"),
        ("Liu et al. 2022, (IA)³ / T-Few", "activation-scaling adapters", AX + "2205.05638"),
        ("Mandica et al. 2026, GPart", "global parameter partitioning", AX + "2605.14841"),
        ("Alsuradi et al. 2026, GAWS (Findings of ACL 2026)", "grouped weight sharing", ""),
        ("Rafailov et al. 2023, Direct Preference Optimization", "DPO", AX + "2305.18290"),
        ("Tunstall et al., alignment-handbook", "DPO learning rates and warm-up", GH + "huggingface/alignment-handbook"),
        ("Jain et al. 2023, NEFTune", "embedding noise", AX + "2310.05914"),
        ("Wu et al. 2025, On the Generalization of SFT (DFT)", "Dynamic Fine-Tuning loss −sg(p)·log p; lr, schedule, LoRA r 8 α 16",
         AX + "2508.05629"),
        ("Feoktistov et al. 2025, ALSO: Aligning DRO with Practical Deep Learning Needs",
         "ALSO optimizer (Algorithm 5), α = 1, π step and KL ranges", AX + "2508.16734"),
        ("IgorFandre/ALSO-DFT, reference ALSO code (DFT fork)", "closed-form π update, default γπ / λ / τ",
         GH + "IgorFandre/ALSO-DFT"),
        ("Guo et al. 2017, On Calibration of Modern Neural Networks", "temperature scaling, ECE", AX + "1706.04599"),
        ("Kim, pytorch-optimizer", "optimizer and scheduler registry", GH + "kozistr/pytorch_optimizer"),
        ("Chen et al. 2023, Symbolic Discovery of Optimization Algorithms", "Lion lr / weight-decay scaling", AX + "2302.06675"),
        ("Jordan 2024, Muon", "orthogonalized momentum", "https://kellerjordan.github.io/posts/muon/"),
        ("Zhao et al. 2024, GaLore", "low-rank gradient projection", AX + "2403.03507"),
        ("Liu et al. 2023, Sophia", "clipped second-order steps", AX + "2305.14342"),
        ("Mishchenko & Defazio 2023, Prodigy", "learning-rate-free adaptation", AX + "2306.06101"),
        ("Defazio et al. 2024, The Road Less Scheduled", "schedule-free optimizers", AX + "2405.15682"),
        ("Pagliardini et al. 2024, AdEMAMix", "dual-EMA optimizer", AX + "2409.03137"),
        ("Hu et al. 2024, MiniCPM", "warmup-stable-decay schedule", AX + "2404.06395"),
    ]),
    ("◉ SAE · COANALYSIS", [
        ("Bloom, Tigges, Duong & Chanin, SAELens (training_saes.md, training tutorial)",
         "architectures, recipes, E‖x‖ = √d normalization, splice metrics, cfg layout", GH + "decoderesearch/SAELens"),
        ("Marks, Karvonen & Mueller, dictionary_learning; Karvonen, dictionary_learning_demo",
         "trainers, E‖x‖² = 1 normalization, schedules, sweeps", GH + "saprmarks/dictionary_learning"),
        ("Bricken et al. 2023, Towards Monosemanticity", "dictionary learning on LMs", TC + "2023/monosemantic-features"),
        ("Cunningham et al. 2023, Sparse Autoencoders Find Highly Interpretable Features", "SAEs on LMs", AX + "2309.08600"),
        ("Templeton et al. 2024, Scaling Monosemanticity", "feature clamping", TC + "2024/scaling-monosemanticity"),
        ("Anthropic Circuits Updates, April 2024 and January 2025", "decoder-norm L1 init; tanh JumpReLU recipe",
         TC + "2025/january-update"),
        ("Gao et al. 2024, Scaling and Evaluating Sparse Autoencoders", "TopK, AuxK, lr scaling", AX + "2406.04093"),
        ("Rajamanoharan et al. 2024, Gated Sparse Autoencoders", "gated SAEs", AX + "2404.16014"),
        ("Rajamanoharan et al. 2024, JumpReLU Sparse Autoencoders", "JumpReLU, step L0, STE", AX + "2407.14435"),
        ("Bussmann, Leask & Nanda 2024, BatchTopK Sparse Autoencoders", "BatchTopK", AX + "2412.06410"),
        ("Bussmann et al. 2025, Matryoshka Sparse Autoencoders", "nested dictionaries", AX + "2503.17547"),
        ("Chanin et al. 2025, Feature Hedging", "narrow-level caveat", AX + "2505.11756"),
        ("Fel et al. 2025, Archetypal SAE", "RA-SAE", AX + "2502.12892"),
        ("Leask et al. 2025, Sparse Autoencoders Do Not Find Canonical Units", "meta-SAEs", AX + "2502.04878"),
        ("Lieberum et al. 2024, Gemma Scope; Gemma Scope 2 report", "quadratic-L0 JumpReLU recipe", AX + "2408.05147"),
        ("Bills et al. 2023, Language Models Can Explain Neurons", "auto-interpretation format",
         GH + "openai/automated-interpretability"),
        ("Ma, Mei & Sala 2026, Behavioral Compositionality of SAE Representations",
         "SAR estimator, controls, behaviours", AX + "2610.21261"),
        ("OpenSAE, SAE-Behavioral-Compositionality (Use_Your_Own_SAE)", "reference SAR code",
         GH + "OpenSAE/SAE-Behavioral-Compositionality"),
        ("Heimersheim 2024, You Can Remove GPT2's LayerNorm by Fine-Tuning", "LayerNorm-free GPT-2", AX + "2409.13710"),
        ("Apollo Research, gpt2_noLN", "checkpoint", HF + "apollo-research/gpt2_noLN"),
        ("Qwen Team 2026, Qwen-Scope: Turning Sparse Features into Development Tools", "Qwen SAE-Res suites",
         AX + "2605.11887"),
        ("Qwen/QwenScope demo Space", "two-text rate-gap comparison, position syntax, strength presets, "
         "original vs steered with token probabilities", HF + "spaces/Qwen/QwenScope"),
        ("Hub SAE presets (jbloom, Karvonen, japhba, gzxiong, decoderesearch, Qwen SAE-Res, …)", "pretrained SAEs",
         HF + "jbloom/GPT2-Small-SAEs-Reformatted"),
    ]),
    ("◉ MANIFOLDS · ⁿd 𝛭⨀n∂℮", [
        ("Bhalla, Fel, … Geiger & Lubana 2026, Do Sparse Autoencoders Capture Concept Manifolds?",
         "datasets, restricted R², tuning curves, Ising cohesion regimes, discovery", AX + "2604.28119"),
        ("goodfire-ai/sae-manifold", "reference code", GH + "goodfire-ai/sae-manifold"),
        ("Wurgaft, Rager, Kowal, … Fel, Geiger & Lubana 2026, Manifold Steering",
         "activation and behaviour manifolds, isometry, manifold vs linear steering, E_BC", AX + "2605.05115"),
        ("goodfire-ai/causalab (manifold_steering)", "reference code", GH + "goodfire-ai/causalab"),
        ("Pavlick & Tetreault 2016, formality scores (osyvokon/pavlick-formality-scores)", "formality dataset",
         HF + "datasets/osyvokon/pavlick-formality-scores"),
        ("Virtanen et al. 2020, SciPy", "splines, thin-plate RBF, shortest paths", "https://scipy.org/"),
    ]),
    ("◉ NLA · SHOW & TELL", [
        ("Fraser-Taliente, Kantamneni, Ong et al. 2026, Natural Language Autoencoders",
         "AV / AR, FVE, reading discipline, steering from edits", TC + "2026/nla"),
        ("kitft, natural_language_autoencoders", "reference inference code and checkpoint layout",
         GH + "kitft/natural_language_autoencoders"),
        ("IrohAmca, Nano-NLA", "small NLA checkpoints, steering eval", GH + "IrohAmca/Nano-NLA"),
        ("Blasi Núñez et al. 2026", "vector modes, model diffing, ActShift", AX + "2610.30934"),
        ("Karvonen et al. 2025, Activation Oracles", "oracle recipe and checkpoints", AX + "2512.15674"),
        ("adamkarvonen/activation_oracles", "reference code", GH + "adamkarvonen/activation_oracles"),
    ]),
    ("Corpora", [
        ("Penedo et al. 2024, FineWeb", "reference activations", HF + "datasets/HuggingFaceFW/fineweb"),
        ("Merity et al. 2016, WikiText", "SAE corpus, sentence lengths", AX + "1609.07843"),
        ("Eldan & Li 2023, TinyStories", "SAE tutorial corpus", AX + "2305.07759"),
    ]),
]


def sources_html() -> str:
    out = ['<div class="nx-sources">']
    for area, rows in SOURCES:
        out.append(f"<h4>{_html.escape(area)}</h4><ul>")
        for cite, what, url in rows:
            c = _html.escape(cite)
            link = f'<a href="{_html.escape(url)}" target="_blank" rel="noopener">{c}</a>' if url else c
            out.append(f'<li>{link} <span class="nx-dim">· {_html.escape(what)}</span></li>')
        out.append("</ul>")
    out.append("</div>")
    return "".join(out)


def sources_markdown() -> str:
    out = []
    for area, rows in SOURCES:
        out.append(f"**{area}**\n")
        out += [f"- {f'[{cite}]({url})' if url else cite} · {what}" for cite, what, url in rows]
        out.append("")
    return "\n".join(out)
