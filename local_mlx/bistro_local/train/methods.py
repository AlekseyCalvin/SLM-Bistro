"""The training method registry: what each method needs, which backends run it, and which settings apply.

Everything here is plain data. ATELIER draws its stages from it, the job runner validates specs against it, and
agents read it through the operator API, so a new method is one `M(...)` entry plus its runner mapping.

A field applies to a run when its `fw` (framework list) contains the run's framework, and its `when` conditions hold.
`when` maps a spec key to the values it must take (`{"adapter": ["lora", "dora"]}`) or must not take
(`{"adapter": {"not": ["full"]}}`). `choices` may differ by framework (`{"torch": [...], "mlx": [...]}`).
"""
from __future__ import annotations

import ast
import json
import subprocess
import sys
from functools import lru_cache
from pathlib import Path

# The folder that holds bistro/: the repository root in development, Resources/app inside the built application.
REPO = next((p for p in Path(__file__).resolve().parents if (p / "bistro" / "__init__.py").is_file()),
            Path(__file__).resolve().parents[3])

STAGES = [
    ("method", "Method", "What the run teaches the model"),
    ("model", "Model", "Base checkpoint and what gets trained"),
    ("data", "Data", "Rows, their format, and how they become tokens"),
    ("objective", "Objective", "Settings of the chosen method's loss"),
    ("optimize", "Optimization", "Length, batch, learning rate and optimizer"),
    ("run", "Run", "Where it runs, what it saves, where it goes"),
]

FAMILIES = [
    ("supervised", "Supervised", "Learn from target text"),
    ("preference", "Preference", "Learn from better/worse answer pairs"),
    ("rl", "Reinforcement", "Generate, score, and reinforce what scores well"),
    ("reward", "Reward models", "Train a scorer for answers or reasoning steps"),
    ("special", "Task heads", "Typed decisions and vision"),
]

# data kinds: what a row must carry (roles). `detect` in train.data maps any dataset to one of these
DATA_KINDS = {
    "chat": {"label": "Conversations", "roles": ["messages"], "optional": ["tools"]},
    "prompt_completion": {"label": "Prompt → completion", "roles": ["prompt", "completion"], "optional": ["system"]},
    "text": {"label": "Plain text", "roles": ["text"]},
    "preference": {"label": "Preference pairs", "roles": ["prompt", "chosen", "rejected"], "optional": ["system"]},
    "unpaired": {"label": "Labelled completions", "roles": ["prompt", "completion", "label"]},
    "prompt_answer": {"label": "Prompt + reference answer", "roles": ["prompt", "answer"], "optional": ["system"]},
    "prompt_only": {"label": "Prompts", "roles": ["prompt"], "optional": ["system"]},
    "stepwise": {"label": "Step-labelled reasoning", "roles": ["prompt", "completions", "labels"]},
    "decision": {"label": "Typed decisions", "roles": ["state", "questions", "gold"]},
    "classification": {"label": "Text + label", "roles": ["text", "label"]},
    "vision": {"label": "Image + text", "roles": ["image", "prompt", "completion"]},
}

# which data kinds a method can use directly, and which it can be fed after a lossless reshape (see train.data)
_SFT_DATA = ["chat", "prompt_completion", "text"]
_RL_DATA = ["prompt_answer", "prompt_completion", "chat", "prompt_only"]


def M(id, label, family, summary, data, backends, objective=(), ref=False, source="", needs=None, gen=False):
    return {"id": id, "label": label, "family": family, "summary": summary, "data": list(data), "backends": backends,
            "objective": list(objective), "reference_model": ref, "source": source, "needs": needs or [],
            "generates": gen}


METHODS = [
    M("sft", "SFT", "supervised", "Imitate target answers; loss on the answer tokens only when masking is on",
      _SFT_DATA, {"torch": {"trainer_type": "SFT"}, "mlx": {"train_mode": "sft"}},
      ["packing", "neftune", "sft_loss"], source="Ouyang et al. 2022"),
    M("dft", "DFT", "supervised", "SFT with each token's loss scaled by its own probability (−sg(p)·log p)",
      _SFT_DATA, {"torch": {"trainer_type": "DFT (Dynamic Fine-Tuning)"}, "mlx": {"train_mode": "sft", "sft_loss": "dft"}}, ["packing"],
      source="Wu et al. 2025, On the Generalization of SFT"),
    M("cpt", "Continued pretraining", "supervised", "Next-token loss over raw documents, chunked to the sequence length",
      ["text", "chat", "prompt_completion"], {"torch": {"trainer_type": "CPT (Continued Pretraining)"}, "mlx": {"train_mode": "sft"}},
      ["packing"], source="Gururangan et al. 2020"),
    M("dpo", "DPO", "preference", "Raise the chosen answer's log-ratio over the rejected one against a frozen reference",
      ["preference"], {"torch": {"trainer_type": "DPO"}, "mlx": {"train_mode": "dpo"}},
      ["beta", "dpo_loss", "precompute_ref", "ref_free"], ref=True, source="Rafailov et al. 2023"),
    M("orpo", "ORPO", "preference", "SFT on the chosen answer plus an odds-ratio penalty on the rejected one; no reference model",
      ["preference"], {"torch": {"trainer_type": "ORPO"}, "mlx": {"train_mode": "orpo"}},
      ["beta", "reward_scaling"], source="Hong et al. 2024"),
    M("cpo", "CPO · SimPO", "preference", "Reference-free contrastive preference loss with a behaviour-cloning term; SimPO is its length-normalised variant",
      # mlx-lm-lora 5.10.2's CPO training step fails (`unordered_map::at`) for every loss type; torch only for now
      ["preference"], {"torch": {"trainer_type": "CPO"}},
      ["beta", "cpo_loss", "cpo_alpha", "simpo_gamma"], source="Xu et al. 2024; Meng et al. 2024 (SimPO)"),
    M("kto", "KTO", "preference", "Prospect-theoretic loss on single answers marked good or bad; pairs are split automatically",
      ["unpaired", "preference"], {"torch": {"trainer_type": "KTO"}},
      ["beta", "kto_desirable", "kto_undesirable"], ref=True, source="Ethayarajh et al. 2024"),
    M("grpo", "GRPO", "rl", "Sample a group per prompt, score with reward functions, push up answers above the group mean",
      _RL_DATA, {"torch": {"trainer_type": "GRPO"}, "mlx": {"train_mode": "grpo"}},
      ["group_size", "max_completion", "gen_temperature", "kl_beta", "grpo_loss", "clip_eps", "clip_eps_high",
       "importance_level", "rewards", "reward_weights"], source="Shao et al. 2024 (DeepSeekMath)", gen=True),
    M("rloo", "RLOO", "rl", "REINFORCE with a leave-one-out baseline across each prompt's samples",
      _RL_DATA, {"torch": {"trainer_type": "RLOO"}},
      ["group_size", "max_completion", "gen_temperature", "kl_beta", "rewards", "reward_weights"],
      source="Ahmadian et al. 2024", gen=True),
    M("klpo", "KLPO", "rl", "Critic-free policy optimisation with an explicit KL estimate per token",
      _RL_DATA, {"mlx": {"train_mode": "klpo"}},
      ["group_size", "max_completion", "gen_temperature", "kl_beta", "rewards", "reward_weights", "klpo_route",
       "klpo_estimator", "klpo_mc_samples", "klpo_top_k"],
      source="mlx-lm-lora (Gülmez)", gen=True),
    M("ppo", "PPO", "rl", "Clipped policy updates scored by a reward model (the judge)",
      ["prompt_only", "chat", "prompt_completion", "prompt_answer"], {"mlx": {"train_mode": "ppo"}},
      ["judge", "kl_beta", "ppo_eps", "max_completion", "gen_temperature"], ref=True, needs=["judge"],
      source="Schulman et al. 2017; Ouyang et al. 2022", gen=True),
    M("online_dpo", "Online DPO", "rl", "Generate two answers per prompt, let the judge pick, apply DPO on the fresh pair",
      ["prompt_only", "chat", "prompt_completion", "prompt_answer"], {"mlx": {"train_mode": "online_dpo"}},
      ["judge", "kl_beta", "max_completion", "gen_temperature"], ref=True, needs=["judge"],
      source="Guo et al. 2024", gen=True),
    M("xpo", "XPO", "rl", "Online DPO with an exploration bonus toward answers the reference finds unlikely",
      ["prompt_only", "chat", "prompt_completion", "prompt_answer"], {"mlx": {"train_mode": "xpo"}},
      ["judge", "kl_beta", "max_completion", "gen_temperature"], ref=True, needs=["judge"],
      source="Xie et al. 2024", gen=True),
    M("rlhf_reinforce", "RLHF · REINFORCE", "rl", "REINFORCE on a reward model's score with a KL penalty",
      ["prompt_only", "chat", "prompt_completion", "prompt_answer"], {"mlx": {"train_mode": "rlhf-reinforce"}},
      ["judge", "kl_beta", "max_completion", "gen_temperature"], ref=True, needs=["judge"],
      source="Williams 1992; Ahmadian et al. 2024", gen=True),
    M("reward", "Reward model", "reward", "Train a scalar scorer that ranks the chosen answer above the rejected one",
      ["preference"], {"torch": {"trainer_type": "Reward Model"}}, ["center_rewards"],
      source="Ouyang et al. 2022; TRL RewardTrainer"),
    M("prm", "Process reward model", "reward", "Label every reasoning step correct or not (token classification at step ends)",
      ["stepwise"], {"torch": {"trainer_type": "PRM"}}, ["step_separator"],
      source="Lightman et al. 2023; Wang et al. 2024 (Math-Shepherd)"),
    M("decision", "Typed decisions", "special", "Calibrated choice / yes-no / score heads over a state, with temperature calibration",
      ["decision", "classification"], {"torch": {"trainer_type": "Decision / Classification"}}, [],
      source="LocalLLaMA/typed-decisions"),
    M("vision_sft", "Vision SFT", "special", "SFT for image-text models; the vision tower stays frozen",
      ["vision"], {"torch": {"trainer_type": "Vision SFT (VLM)"}}, [], source="HF SmolVLM recipes"),
]
BY_ID = {m["id"]: m for m in METHODS}


def F(key, label, typ, default, stage, info="", group="", when=None, fw=None, choices=None, mn=None, mx=None,
      step=None, wide=False, advanced=False, placeholder=""):
    d = {"key": key, "label": label, "type": typ, "default": default, "stage": stage, "info": info, "group": group}
    for k, v in (("when", when), ("fw", fw), ("choices", choices), ("min", mn), ("max", mx), ("step", step),
                 ("placeholder", placeholder)):
        if v is not None and v != "":
            d[k] = v
    if wide:
        d["wide"] = True
    if advanced:
        d["advanced"] = True
    return d


LORA_LIKE = ["lora", "dora", "qlora4", "qlora8"]
RANK_PEFT = [
    "lora", "dora", "qlora4", "qlora8", "adalora", "loha", "lokr", "vera", "pvera",
    "hra", "miss", "randlora", "hira", "shira", "c3a", "glora", "vblora", "unilora",
    "delora", "gralora", "tinylora", "psoft", "peanut", "osf", "adamss", "frod",
    "deft", "supertuning", "lily", "poly", "shadow",
]
BLOCK_PEFT = ["oft", "boft", "road"]
FREQ_PEFT = ["fourierft", "waveft"]
PROMPT_PEFT = ["prompt_tuning", "prefix_tuning", "p_tuning", "multitask_prompt_tuning", "cpt", "cartridge"]
NON_LINEAR_TARGET_PEFT = ["full", "ln_tuning", "trainable_tokens", "adaption_prompt", "xlora"] + PROMPT_PEFT

ADAPTERS = [
    ["LoRA", "lora"],
    ["DoRA", "dora"],
    ["QLoRA · 4-bit base", "qlora4"],
    ["QLoRA · 8-bit base", "qlora8"],
    ["AdaLoRA", "adalora"],
    ["LoHa (Hadamard)", "loha"],
    ["LoKr (Kronecker)", "lokr"],
    ["OFT (Orthogonal)", "oft"],
    ["BOFT (Butterfly OFT)", "boft"],
    ["IA³", "ia3"],
    ["VeRA", "vera"],
    ["PVeRA", "pvera"],
    ["FourierFT", "fourierft"],
    ["WaveFT", "waveft"],
    ["LN Tuning", "ln_tuning"],
    ["Prompt Tuning", "prompt_tuning"],
    ["Prefix Tuning", "prefix_tuning"],
    ["P-Tuning", "p_tuning"],
    ["Multitask Prompt Tuning", "multitask_prompt_tuning"],
    ["CPT (Context Prompt)", "cpt"],
    ["Cartridge", "cartridge"],
    ["Adaption Prompt", "adaption_prompt"],
    ["X-LoRA", "xlora"],
    ["HRA (Householder)", "hra"],
    ["MiSS · Bone", "miss"],
    ["C3A", "c3a"],
    ["RandLoRA", "randlora"],
    ["Road", "road"],
    ["SHiRA", "shira"],
    ["HiRA", "hira"],
    ["Trainable Tokens", "trainable_tokens"],
    ["GLoRA", "glora"],
    ["VBLoRA", "vblora"],
    ["UniLoRA", "unilora"],
    ["DeLoRA", "delora"],
    ["GraLoRA", "gralora"],
    ["TinyLoRA", "tinylora"],
    ["PSOFT", "psoft"],
    ["Peanut", "peanut"],
    ["OSF", "osf"],
    ["AdaMSS", "adamss"],
    ["FRoD", "frod"],
    ["DeFT", "deft"],
    ["BeFT", "beft"],
    ["Lily", "lily"],
    ["Poly", "poly"],
    ["Shadow", "shadow"],
    ["Supertuning", "supertuning"],
    ["GPart · global partition", "gpart"],
    ["GAWS · grouped weight sharing", "gaws"],
    ["GAWS-D · diagonal", "gaws_d"],
    ["Full fine-tuning", "full"],
]

ADAPTER_FW = {
    aid: (["torch", "mlx"] if aid in ("lora", "dora", "qlora4", "qlora8", "full") else ["torch"])
    for _, aid in ADAPTERS
}

ADAPTER_TORCH = {
    "lora": "LoRA",
    "dora": "DoRA",
    "qlora4": "QLoRA-INT4 (Quanto)",
    "qlora8": "QLoRA-INT8 (Quanto)",
    "ia3": "IA3",
    "gpart": "GPart (global partition)",
    "gaws": "GAWS (grouped weight sharing)",
    "gaws_d": "GAWS-D (grouped weight sharing, diagonal)",
    "full": "Full Fine-Tuning (Micro SLMs)",
    **{
        aid: f"PEFT:{aid.upper()}"
        for _, aid in ADAPTERS
        if aid not in ("lora", "dora", "qlora4", "qlora8", "ia3", "gpart", "gaws", "gaws_d", "full")
    },
}

LORA_INIT_CHOICES = [
    ["Default (Kaiming)", "default"],
    ["Gaussian", "gaussian"],
    ["PiSSA", "pissa"],
    ["PiSSA (4 iters)", "pissa_niter_4"],
    ["OLoRA", "olora"],
    ["CorDA (knowledge)", "corda"],
    ["EVA", "eva"],
    ["LoftQ", "loftq"],
]
PREF = ["dpo", "orpo", "cpo", "kto"]
RL = ["grpo", "rloo", "klpo"]
JUDGED = ["ppo", "online_dpo", "xpo", "rlhf_reinforce"]
GEN = RL + JUDGED
SFT_LIKE = ["sft", "dft", "cpt"]

# reward functions the GRPO-family runners register on both backends (train.rewards); custom ones load from a file
REWARDS = [["Exact answer match", "accuracy"], ["Number matches answer", "numeric"], ["<think>/<answer> format", "format"],
           ["Answer inside tags", "tagged_answer"], ["Length near target", "length"], ["No repetition", "repetition"],
           ["Benchmark · exact", "score_exact"], ["Benchmark · contains", "score_contains"], ["Benchmark · regex", "score_regex"],
           ["Benchmark · number", "score_number"], ["Benchmark · metre", "score_meter"]]

FIELDS = [
    # ── model ─────────────────────────────────────────────────────────────────────────────────────────────────────
    F("model", "Base model", "model", "", "model", "Hub repo id or a folder on this machine; defaults to the model in the Menu",
      wide=True, placeholder="org/model or /path/to/model"),
    F("adapter", "What to train", "select", "lora", "model", "A small adapter beside frozen weights, or every weight",
      choices=ADAPTERS),
    F("lora_r", "Rank r", "slider", 16, "model", "Adapter rank: capacity of the update ΔW = BA", group="Adapter",
      when={"adapter": RANK_PEFT}, mn=1, mx=256, step=1),
    F("lora_alpha", "Alpha α", "slider", 32, "model", "Update scale α/r (MLX takes the same product as its `scale`)",
      group="Adapter", when={"adapter": LORA_LIKE + ["adalora", "loha", "lokr", "c3a", "delora", "gralora", "psoft"]}, mn=1, mx=512, step=1),
    F("lora_dropout", "Dropout", "slider", 0.05, "model", "Dropout on the adapter input", group="Adapter",
      when={"adapter": LORA_LIKE + ["adalora", "vera", "pvera", "randlora", "oft", "boft"]}, mn=0.0, mx=0.3, step=0.01),
    F("lora_init", "LoRA initialisation", "select", "default", "model", "How LoRA A/B matrices are initialised (PiSSA, OLoRA, CorDA, EVA, LoftQ, Gaussian)",
      group="Adapter", when={"adapter": LORA_LIKE}, fw=["torch"], choices=LORA_INIT_CHOICES),
    F("peft_block_size", "Block size", "number", 32, "model", "Orthogonal / rotation block size for OFT, BOFT and Road (clamped to a divisor of hidden width)",
      group="Adapter", when={"adapter": BLOCK_PEFT}, fw=["torch"], mn=4, mx=256, step=4),
    F("peft_n_frequency", "Frequencies", "number", 1000, "model", "Number of trainable spectral coefficients (FourierFT / WaveFT)",
      group="Adapter", when={"adapter": FREQ_PEFT}, fw=["torch"], mn=16, mx=10000, step=16),
    F("num_virtual_tokens", "Virtual tokens", "number", 16, "model", "Prefix / soft prompt token count (Prompt, Prefix, P-Tuning, Cartridge)",
      group="Adapter", when={"adapter": PROMPT_PEFT + ["adaption_prompt"]}, fw=["torch"], mn=1, mx=256, step=1),
    F("target_modules", "Target modules", "modules", "all-linear", "model", "Explicit module names from the model's weight headers, or all-linear",
      group="Adapter", when={"adapter": {"not": NON_LINEAR_TARGET_PEFT}},
      choices=["all-linear", "q_proj, k_proj, v_proj, o_proj (Attention)", "q_proj, v_proj (Fast CPU)"]),
    F("layers", "Blocks", "layer_range", "all", "model", "Block presets, explicit block indices, or start/end (end excluded)", group="Adapter",
      when={"adapter": {"not": ["full", "ia3"] + PROMPT_PEFT}},
      choices=[["All blocks", "all"], ["Top half", "top-half"], ["Top quarter", "top-quarter"]]),
    F("module_mask", "Module cell exceptions", "module_mask", [], "model",
      "A cell overrides the selected columns and block interval. Click it again or reset exceptions to restore the base selection.", group="Adapter"),
    F("rslora", "Rank-stabilised scale", "toggle", False, "model", "Scale the update by α/√r instead of α/r, so high ranks are not damped (rsLoRA)",
      group="Adapter", when={"adapter": LORA_LIKE}, fw=["torch"]),
    F("lora_bias", "Bias terms", "select", "none", "model", "Which bias vectors train alongside the adapter", group="Adapter",
      when={"adapter": LORA_LIKE}, fw=["torch"], choices=[["Frozen", "none"], ["Adapter layers' only", "lora_only"], ["All", "all"]]),
    F("train_embeddings", "Also train embeddings & head", "toggle", False, "model",
      "Unfreeze embed_tokens and lm_head (new vocabulary, domain shift)", group="Adapter", fw=["torch"],
      when={"method": SFT_LIKE, "adapter": {"not": ["full"]}}),
    F("embedding_lr", "Embedding learning rate", "number", 5e-6, "model", "Separate, lower rate for embeddings",
      group="Adapter", fw=["torch"], when={"train_embeddings": [True]}, step=1e-6),
    F("struct_d", "Groups d", "number", 131072, "model", "Shared parameter vector size", group="Structured adapter",
      fw=["torch"], when={"adapter": ["gpart", "gaws", "gaws_d"]}, step=1024),
    F("struct_seed", "Partition seed", "number", 42, "model", "", group="Structured adapter", fw=["torch"],
      when={"adapter": ["gpart", "gaws", "gaws_d"]}, step=1),
    F("struct_grouping", "Grouping", "select", "random", "model", "", group="Structured adapter", fw=["torch"],
      when={"adapter": ["gpart"]}, choices=["random", "signed_magnitude"]),
    F("struct_isometric", "Isometric scaling", "toggle", True, "model", "", group="Structured adapter", fw=["torch"],
      when={"adapter": ["gpart"]}),
    F("struct_splits", "Splits s", "number", 8, "model", "", group="Structured adapter", fw=["torch"],
      when={"adapter": ["gaws", "gaws_d"]}, step=1),
    F("struct_init", "Init", "select", "zero", "model", "The none option draws a normal initialization in the current implementation", group="Structured adapter", fw=["torch"],
      when={"adapter": ["gaws", "gaws_d"]}, choices=["zero", "kaiming", "none"]),

    # ── data ──────────────────────────────────────────────────────────────────────────────────────────────────────
    F("data", "Dataset", "dataset", "", "data", "Hub dataset id, a file (JSONL · JSON · CSV · TSV · Parquet · TXT), or a folder",
      wide=True, placeholder="org/dataset · /path/file.jsonl · drop a file"),
    F("data_subset", "Subset", "select", "", "data", "Choices come from the dataset's split metadata", group="Source"),
    F("data_split", "Split", "select", "train", "data", "", group="Source"),
    F("max_samples", "Row cap", "number", 0, "data", "0 uses every row", group="Source", mn=0, step=1),
    F("shuffle", "Shuffle rows", "toggle", True, "data", "", group="Source"),
    F("streaming", "Stream from the Hub", "toggle", False, "data", "Read rows without downloading the dataset",
      group="Source", fw=["torch"]),
    F("chat_template", "Chat template", "select", "auto", "data", "How turns become tokens; auto uses the model's own",
      group="Formatting", when={"method": {"not": ["cpt", "decision"]}}, choices="chat_templates"),
    F("template_repo", "Template from repo", "text", "", "data", "Copy the chat template of another Hub model",
      group="Formatting", when={"chat_template": ["clone"]}, fw=["torch"]),
    F("responses_only", "Loss on answers only", "toggle", True, "data",
      "Mask prompt and system tokens out of the loss", group="Formatting", when={"method": ["sft", "dft"]}),
    F("response_tag", "Answer starts at", "text", "", "data", "Override the detected answer marker", group="Formatting",
      when={"method": ["sft", "dft"], "responses_only": [True]}, fw=["torch"], advanced=True),
    F("eval", "Validation", "select", "none", "data", "Rows held out to measure the loss on unseen data",
      group="Validation", choices=[["None", "none"], ["Hold out a share", "holdout"], ["The dataset's own split", "builtin"],
                                   ["Named split", "split"]]),
    F("eval_fraction", "Held-out share", "slider", 0.1, "data", "", group="Validation", when={"eval": ["holdout"]},
      mn=0.02, mx=0.3, step=0.01),
    F("eval_split", "Validation split", "select", "test", "data", "", group="Validation", when={"eval": ["split"]}),
    F("eval_every", "Validate every", "number", 25, "data", "Steps between validation passes", group="Validation",
      when={"eval": {"not": ["none"]}}, mn=1, step=1),
    F("eval_batch", "Validation batch", "number", 0, "data", "Rows per validation pass; 0 uses the training batch size", group="Validation",
      when={"eval": {"not": ["none"]}}, fw=["torch"], mn=0, step=1),
    F("val_batches", "Validation batches", "number", 4, "data", "Batches read per validation pass; −1 reads the whole held-out set",
      group="Validation", when={"eval": {"not": ["none"]}}, fw=["mlx"], mn=-1, step=1),

    # ── objective (method-specific) ──────────────────────────────────────────────────────────────────────────────
    F("packing", "Pack sequences", "toggle", False, "objective", "Concatenate rows into full-length blocks (no padding)",
      fw=["torch"]),
    F("neftune", "NEFTune noise α", "slider", 0.0, "objective", "Noise on input embeddings during SFT; 0 is off",
      fw=["torch"], mn=0.0, mx=15.0, step=0.5),
    F("beta", "β", "slider", 0.1, "objective", "Strength of the preference term (DPO/CPO margin scale, ORPO λ, KTO β)",
      mn=0.01, mx=1.0, step=0.01),
    F("dpo_loss", "DPO loss", "select", "sigmoid", "objective", "Shape of the pairwise loss",
      choices={"torch": "dpo_losses", "mlx": ["sigmoid", "hinge", "ipo", "dpop"]}),
    F("precompute_ref", "Precompute reference", "toggle", False, "objective",
      "Precompute fixed reference log probabilities for reuse; memory release depends on the reference path", fw=["torch"], when={"ref_free": [False]}),
    F("ref_free", "No reference model", "toggle", False, "objective",
      "Omit the fixed reference term; the exact loss and work saved depend on the selected DPO variant", fw=["torch"]),
    F("reward_scaling", "Reward scaling", "number", 1.0, "objective", "", fw=["mlx"], step=0.1),
    F("cpo_loss", "CPO loss", "select", "sigmoid", "objective", "simpo = SimPO (length-normalised, target margin γ)",
      choices={"torch": ["sigmoid", "hinge", "ipo", "simpo", "alphapo"], "mlx": ["sigmoid", "hinge", "ipo", "dpop"]}),
    F("cpo_alpha", "Behaviour-cloning weight", "number", 1.0, "objective", "Weight of the NLL term on chosen answers",
      fw=["torch"], step=0.1),
    F("simpo_gamma", "SimPO margin γ", "number", 0.5, "objective", "", fw=["torch"], when={"cpo_loss": ["simpo"]}, step=0.1),
    F("kto_desirable", "Good-answer weight", "number", 1.0, "objective", "Raise it when good answers are rarer", step=0.1),
    F("kto_undesirable", "Bad-answer weight", "number", 1.0, "objective", "", step=0.1),
    F("group_size", "Samples per prompt", "slider", 4, "objective", "Group size G; the baseline is the group's mean reward",
      mn=2, mx=16, step=1),
    F("max_completion", "Max answer length", "number", 256, "objective", "Tokens generated per sample", mn=8, step=8),
    F("gen_temperature", "Sampling temperature", "slider", 0.8, "objective", "", mn=0.1, mx=1.5, step=0.05),
    F("kl_beta", "KL penalty β", "number", 0.0, "objective",
      "Pull toward the reference model; 0 skips the reference entirely (GRPO, RLOO)", step=0.01),
    F("grpo_loss", "GRPO variant", "select", "grpo", "objective", "dr_grpo removes length/std bias; dapo adds asymmetric clipping",
      choices={"torch": ["grpo", "dr_grpo", "dapo", "bnpo", "cispo", "sapo", "luspo", "vespo"], "mlx": ["grpo", "bnpo", "dr_grpo"]}),
    F("clip_eps", "Clip ε", "number", 0.2, "objective", "Ratio clip of the PPO-style objective", fw=["torch"], step=0.01),
    F("clip_eps_high", "Upper clip ε", "number", 0.0, "objective", "DAPO's clip-higher; 0 = same as ε", step=0.01),
    F("importance_level", "Importance ratio", "select", "token", "objective", "sequence = GSPO", fw=["mlx"],
      choices=[["Per token", "token"], ["Per sequence (GSPO)", "sequence"]]),
    F("rewards", "Reward functions", "multi", ["accuracy", "format"], "objective",
      "Scores summed per sample; answer-based ones read the reference answer column. Benchmark · * are the evaluation scorers; "
      "Benchmark · metre reads the dataset's `meter` and `feet` columns (and `lines`), PyTorch only: rewards take no arguments of their own", choices=REWARDS, wide=True),
    F("reward_weights", "Reward weights", "text", "", "objective", "Comma-separated, one per function; blank = equal",
      placeholder="1, 0.5"),
    F("reward_file", "Custom rewards file", "path", "", "objective",
      "A .py file of functions f(prompts, completions, answer, **kw) → list[float]", advanced=True),
    F("klpo_route", "KL route", "select", "token", "objective", "", fw=["mlx"], choices=["token", "sequence"]),
    F("klpo_estimator", "KL estimator", "select", "mc", "objective", "How the KL between the new and old policy is estimated at each prefix",
      fw=["mlx"], choices=[["Sampled (Monte Carlo)", "mc"], ["Top-k head", "topk"], ["Binary", "binary"], ["Exact, whole vocabulary", "full"]]),
    F("klpo_mc_samples", "KL samples", "number", 128, "objective", "Draws per visited prefix", fw=["mlx"], when={"klpo_estimator": ["mc"]}, mn=1, step=1),
    F("klpo_top_k", "KL head size", "number", 128, "objective", "Tokens kept in the head; the tail is pooled", fw=["mlx"],
      when={"klpo_estimator": ["topk"]}, mn=1, step=1),
    F("sft_loss", "Loss form", "select", "nll", "objective", "Chunked computes the same loss in pieces, for rows too long to score at once",
      fw=["mlx"], choices=[["Negative log-likelihood", "nll"], ["Chunked NLL", "chunked_nll"]]),
    F("judge", "Judge / reward model", "model", "", "objective", "The model that scores or compares generated answers",
      wide=True, placeholder="org/reward-model"),
    F("ppo_eps", "Clip ε", "number", 0.2, "objective", "", step=0.01),
    F("center_rewards", "Centre rewards", "number", 0.01, "objective", "Penalty that keeps scores near zero mean",
      step=0.005),
    F("step_separator", "Step separator", "text", "\\n", "objective", "Text placed between reasoning steps"),

    # ── optimization ──────────────────────────────────────────────────────────────────────────────────────────────
    F("max_steps", "Steps", "number", 60, "optimize", "Optimizer steps; 0 runs whole epochs instead", group="Length",
      mn=0, step=1),
    F("epochs", "Epochs", "number", 1.0, "optimize", "", group="Length", when={"max_steps": [0]}, mn=0.1, step=0.1),
    F("batch_size", "Batch", "number", 1, "optimize", "Rows per forward pass", group="Length", mn=1, step=1),
    F("grad_accum", "Accumulate", "number", 4, "optimize", "Passes per optimizer step; effective batch = batch × this",
      group="Length", mn=1, step=1),
    F("max_length", "Sequence length", "number", 1024, "optimize", "Tokens per row; keep the start, keep the end, or drop an over-length row",
      group="Length", mn=64, step=64),
    F("truncation", "Over-length rows", "select", "keep_end", "optimize", "Cut token-aligned fields, or drop a whole row (both sides of a pair)",
      group="Length", when={"method": {"not": ["vision_sft"]}},
      choices=[["Truncate · keep the end", "keep_end"], ["Truncate · keep the start", "keep_start"], ["Drop", "drop"]]),
    F("group_by_length", "Batch by length", "toggle", False, "optimize", "Put rows of similar length in the same batch: less padding, less random order",
      group="Length", fw=["torch"]),
    F("learning_rate", "Learning rate", "number", 2e-4, "optimize", "", group="Optimizer", step=1e-5),
    F("min_lr", "Minimum learning rate", "number", 0.0, "optimize",
      "**Minimum learning rate** is the lower endpoint of a decay schedule, in the same units as the peak learning rate. "
      "Raising it keeps later updates larger; lowering it lets training settle more gradually. It does not change the loss or the optimizer's momentum.\n\n"
      "For the linear schedule after warm-up,\n\n$$\\eta_t=\\eta_{\\min}+(\\eta_{\\max}-\\eta_{\\min})(1-u_t).$$\n\n"
      "Here $\\eta_t$ is the update's rate, $\\eta_{\\min}$ is this control, $\\eta_{\\max}$ is the peak, and $u_t$ is progress through the decay interval. "
      "Cosine decay replaces the final factor with a half cosine. The final *used* update may remain above the endpoint, because updates are indexed from zero.\n\n"
      "- Warm-up may start below this floor.\n- Constant and cyclic schedules do not use this decay control; its saved value remains available for another schedule.\n"
      "- For a short run, inspect the actual stepped curve rather than assuming it reaches the endpoint before the last update.\n\n"
      "Typical: zero, or a small fraction of the peak.\n\nSource: bistro_local.train.schedules, shared by the local preview and runners.",
      group="Optimizer", mn=0, step=1e-6),
    F("optimizer", "Optimizer", "combo", "adamw", "optimize", "", group="Optimizer",
      choices={"torch": "optimizers", "mlx": "mlx_optimizers"}),
    F("optimizer_params", "Optimizer settings", "optimizer_params", {}, "optimize",
      "Named constructor values from the optimizer catalog; each is rendered as its own control", group="Optimizer"),
    F("scheduler", "Schedule", "select", "cosine", "optimize", "", group="Optimizer",
      choices={"torch": "schedulers", "mlx": ["cosine", "linear", "constant"]}),
    F("warmup", "Warm-up share", "slider", 0.05, "optimize", "Share of steps with a rising learning rate",
      group="Optimizer", mn=0.0, mx=0.3, step=0.01),
    F("weight_decay", "Weight decay", "number", 0.01, "optimize", "", group="Optimizer", step=0.005),
    F("max_grad_norm", "Gradient clip", "number", 1.0, "optimize", "Gradients longer than this norm are scaled down to it; 0 turns clipping off",
      group="Optimizer", fw=["torch"], mn=0, step=0.1),
    F("label_smoothing", "Label smoothing", "slider", 0.0, "optimize", "Share of each target's probability spread over the other tokens",
      group="Optimizer", fw=["torch"], when={"method": ["sft", "cpt"]}, mn=0, mx=0.3, step=0.01),
    F("meta_wrapper", "Wrapper", "select", "none", "optimize", "Lookahead, OrthoGrad or TRAC around the optimizer",
      group="Optimizer", fw=["torch"], choices="meta_wrappers", advanced=True),
    F("grad_central", "Gradient centralisation", "toggle", False, "optimize", "", group="Optimizer", fw=["torch"],
      advanced=True),
    F("also_pi_lr", "ALSO π step", "number", 0.1, "optimize", "Mirror-ascent step on per-row weights", group="Optimizer",
      fw=["torch"], when={"optimizer": ["also"]}, step=0.01),
    F("also_pi_kl", "ALSO π KL", "number", 1.0, "optimize", "KL pull of row weights toward uniform", group="Optimizer",
      fw=["torch"], when={"optimizer": ["also"]}, step=0.1),
    F("precision", "Precision", "select", "auto", "optimize", "Auto selects a supported compute precision for the chosen device",
      group="Memory", fw=["torch"], choices=[["auto", "auto"], ["bfloat16", "bfloat16"], ["float16", "float16"], ["float32", "float32"]]),
    F("cuda_train_backend", "CUDA kernels", "select", "auto", "optimize",
      "Training kernel stack on CUDA GPUs such as Colab T4 and L4: Hub Triton/Flash kernels, Unsloth, or built-in PyTorch",
      group="Memory", fw=["torch"],
      choices=[["Auto (Hub kernels)", "auto"], ["Hub kernels (Liger · Flash · FLA)", "hub_kernels"],
               ["Unsloth (fast LoRA / 4-bit)", "unsloth"], ["Built-in PyTorch (SDPA)", "builtin"]]),
    F("grad_checkpoint", "Gradient checkpointing", "toggle", False, "optimize", "Recompute activations during backward to reduce retained memory; the time cost depends on the model and backend",
      group="Memory"),
    F("seed", "Seed", "number", 42, "optimize", "", group="Memory", step=1),
    F("long_context", "Long-context mode", "toggle", False, "optimize", "Process long rows in pieces to bound memory (experimental in mlx-lm-lora)",
      group="Memory", fw=["mlx"], when={"method": ["sft", "dft", "dpo", "cpo", "orpo"]}),
    F("chunk_size", "Chunk size", "number", 64, "optimize", "Tokens per piece in long-context mode", group="Memory", fw=["mlx"],
      when={"long_context": [True]}, mn=8, step=8),
    F("qat", "Train for quantization", "toggle", False, "optimize", "Project the trained weights onto a quantized grid as training goes, so the result survives quantization",
      group="Quantization-aware", fw=["mlx"], when={"method": ["sft", "dft"]}),
    F("qat_bits", "Bits", "number", 8, "optimize", "Bit-width of the grid", group="Quantization-aware", fw=["mlx"], when={"qat": [True]}, mn=2, mx=8, step=1),
    F("qat_group", "Group size", "number", 64, "optimize", "Weights that share one scale", group="Quantization-aware", fw=["mlx"], when={"qat": [True]}, mn=8, step=8),
    F("qat_start", "From update", "number", 1, "optimize", "First update that is projected", group="Quantization-aware", fw=["mlx"], when={"qat": [True]}, mn=1, step=1),
    F("qat_interval", "Every", "number", 1, "optimize", "Updates between projections", group="Quantization-aware", fw=["mlx"], when={"qat": [True]}, mn=1, step=1),

    # ── run ───────────────────────────────────────────────────────────────────────────────────────────────────────
    F("target", "Compute", "target", "auto", "run", "Where the run executes; auto picks the fastest supported device",
      wide=True),
    F("name", "Run name", "text", "", "run", "Folder name of the adapter; blank = method-model-time", group="Output"),
    F("save_every", "Checkpoint every", "number", 0, "run", "Steps between checkpoints; 0 saves at the end only",
      group="Output", mn=0, step=1),
    F("log_every", "Log every", "number", 1, "run", "Updates between logged readings (loss, rate, speed)", group="Output", mn=1, step=1),
    F("keep_optimizer", "Keep optimizer state", "toggle", True, "run", "Lets a later run resume exactly",
      group="Output", fw=["torch"]),
    F("resume", "Resume from", "path", "", "run", "A checkpoint folder, adapter file, or repo::checkpoint-N",
      group="Output"),
    F("merge_when_done", "Merge into base when done", "toggle", True, "run",
      "Merge the best saved checkpoint after a successful run", group="Output"),
    F("merged_precision", "Merged precision", "select", "trained", "run",
      "Trained keeps the base weight format used during training; floating choices dequantize before saving",
      group="Output", choices=[["Trained precision", "trained"], ["Unquantized", "unquantized"],
      ["BF16", "bfloat16"], ["FP16", "float16"], ["FP32", "float32"], ["8-bit", "q8"], ["4-bit", "q4"]],
      when={"merge_when_done": [True]}, wide=True),
    F("push", "Push to the Hub", "toggle", False, "run", "", group="Hub"),
    F("upload_mode", "Upload", "select", "adapter", "run", "Which finished artifacts to publish", group="Hub",
      choices=[["Adapter only", "adapter"], ["Adapter and merged model", "both"], ["Merged model only", "merged"]],
      when={"push": [True]}, wide=True),
    F("hub_repo", "Adapter repo", "text", "", "run", "", group="Hub", when={"push": [True], "upload_mode": ["adapter", "both"]}, placeholder="you/adapter-name"),
    F("merged_repo", "Merged model repo", "text", "", "run", "A separate repository for the complete model",
      group="Hub", when={"push": [True], "upload_mode": ["both", "merged"]}, placeholder="you/model-name", wide=True),
    F("hub_private", "Private", "toggle", True, "run", "", group="Hub", when={"push": [True]}),
]
# P4 presentation metadata only. Runner applicability remains defined by stage/fw/when above.
for _order, _field in enumerate(FIELDS):
    _field["order"] = _order
    _field["section"] = ("method" if _field["stage"] == "objective" else
                         {"model": "model", "data": "data", "run": "output"}.get(_field["stage"],
                         "steps" if _field["group"] == "Length" or _field["key"] in
                         ("learning_rate", "min_lr", "scheduler", "warmup") else "optimizer"))
    if _field["key"] in ("packing", "max_length", "truncation", "group_by_length"):
        _field["section"] = "data"
    elif _field["group"] in ("Memory", "Quantization-aware") or _field["key"] == "target":
        _field["section"] = "model"
    elif _field["key"] in ("eval_every", "eval_batch", "save_every", "log_every", "epochs"):
        _field["section"] = "steps"
FIELD = {f["key"]: f for f in FIELDS}
OBJECTIVE = {f["key"] for f in FIELDS if f["stage"] == "objective"}


def defaults() -> dict:
    return {f["key"]: f["default"] for f in FIELDS}


def frameworks(method: str) -> list[str]:
    return list(BY_ID[method]["backends"])


def applies(field: dict, spec: dict, fw: str) -> bool:
    """Whether a field takes part in this run: its framework, the method's objective list, and its conditions."""
    if field.get("fw") and fw not in field["fw"]:
        return False
    m = BY_ID.get(spec.get("method"))
    if field["stage"] == "objective" and (not m or field["key"] not in m["objective"]):
        return False
    for k, cond in (field.get("when") or {}).items():
        v = spec.get(k, FIELD[k]["default"] if k in FIELD else None)
        if isinstance(cond, dict):
            if v in cond.get("not", []):
                return False
        elif v not in cond:
            return False
    return True


# ── choice lists read from the shared trainer without importing torch ──────────────────────────────────────────────
def _literal(path: Path, name: str):
    tree = ast.parse(path.read_text())
    for node in tree.body:
        targets = node.targets if isinstance(node, ast.Assign) else [node.target] if isinstance(node, ast.AnnAssign) else []
        if any(getattr(t, "id", "") == name for t in targets) and node.value is not None:
            try:
                return ast.literal_eval(node.value)
            except ValueError:   # a dict whose values are not literals: its keys still are
                if isinstance(node.value, ast.Dict):
                    return {ast.literal_eval(k): None for k in node.value.keys if k is not None}
                raise
    return None


@lru_cache(maxsize=1)
def _optimizers() -> list[str]:
    """The catalog and run validator share the installed constructor inventory."""
    from .optimizers import metadata
    return [r['id'] for r in metadata('torch')]


def named_choices() -> dict:
    from .optimizers import catalog as mlx_optimizers
    tt = REPO / "bistro" / "ui" / "trainer_tab.py"
    op = REPO / "bistro" / "optimizers.py"
    cfg = REPO / "bistro" / "config.py"
    templates = []
    try:
        presets = _literal(cfg, "CHAT_TEMPLATE_PRESETS")
        templates = list(presets) if isinstance(presets, dict) else []
    except Exception:
        pass
    tpl = [["Model's own (auto)", "auto"]] + [[t, t] for t in templates if t.lower() not in ("auto",)] + \
          [["Copy from another repo", "clone"]]
    opts = _optimizers()
    opts = ["adamw"] + [o for o in opts if o != "adamw"] if "adamw" not in opts else opts
    return {"dpo_losses": _literal(tt, "DPO_LOSS_CHOICES") or ["sigmoid"],
            "schedulers": _literal(op, "SCHEDULER_CHOICES") or ["cosine", "linear", "constant"],
            "meta_wrappers": [[x.split(" (")[0], x] for x in (_literal(op, "META_WRAPPER_CHOICES") or ["none"])],
            "optimizers": opts, "mlx_optimizers": [r["id"] for r in mlx_optimizers()], "chat_templates": tpl}


def catalog() -> dict:
    """Everything a UI or agent needs to draw and validate a run, JSON-ready."""
    from .optimizers import catalog as mlx_optimizers
    return {"stages": [{"key": k, "label": l, "hint": h} for k, l, h in STAGES],
            "families": [{"key": k, "label": l, "hint": h} for k, l, h in FAMILIES],
            "data_kinds": DATA_KINDS, "methods": METHODS, "fields": FIELDS, "adapter_frameworks": ADAPTER_FW,
            "named": named_choices(), "mlx_optimizers": mlx_optimizers()}


# ── Torch PEFT adapter config builder & trainer hook (all installed PEFT tuners) ───────────────────────────────
def _largest_divisor(n: int, target: int, min_div: int = 2) -> int:
    t = max(min_div, min(int(target), int(n)))
    for cand in range(t, min_div - 1, -1):
        if n % cand == 0:
            return cand
    return min_div if (n % min_div == 0) else 1


def _discover_norm_modules(model) -> list[str]:
    names = []
    for n, m in model.named_modules():
        cls = type(m).__name__.lower()
        if "norm" in cls and hasattr(m, "weight"):
            leaf = n.split(".")[-1]
            if leaf not in names:
                names.append(leaf)
    return names or ["input_layernorm", "post_attention_layernorm"]


def _discover_embed_modules(model) -> list[str]:
    import torch.nn as nn
    names = []
    for n, m in model.named_modules():
        if isinstance(m, nn.Embedding):
            leaf = n.split(".")[-1]
            if leaf not in names:
                names.append(leaf)
    return names[:1] or ["embed_tokens"]


def build_torch_peft_config(
    adapter_id: str,
    model,
    spec: dict,
    *,
    task_type=None,
    target_modules=None,
    layers_to_transform=None,
    modules_to_save=None,
    exclude_modules=None,
):
    """Build a valid PEFT `PeftConfig` for any adapter ID in `ADAPTERS` (all installed PeftTypes)."""
    from peft import PeftType, TaskType
    from peft.mapping import PEFT_TYPE_TO_CONFIG_MAPPING

    aid = str(adapter_id or "lora").lower().removeprefix("peft:")
    if aid in ("lora", "dora", "qlora4", "qlora8"):
        pt = PeftType.LORA
    else:
        pt = PeftType[aid.upper()]
    cfg_cls = PEFT_TYPE_TO_CONFIG_MAPPING[pt]
    fields = getattr(cfg_cls, "__dataclass_fields__", {})

    mcfg = getattr(model, "config", None)
    text_cfg = mcfg.get_text_config(decoder=True) if hasattr(mcfg, "get_text_config") else mcfg
    hidden = int(getattr(text_cfg, "hidden_size", 0) or getattr(text_cfg, "n_embd", 0) or 64)
    n_layers = int(getattr(text_cfg, "num_hidden_layers", 0) or getattr(text_cfg, "n_layer", 0) or 2)

    # Smallest linear out_features among targets so block/group divisors always divide cleanly
    min_dim = hidden
    if model is not None:
        import torch.nn as nn
        dims = [
            min(m.in_features, m.out_features)
            for n, m in model.named_modules()
            if isinstance(m, nn.Linear) and (not target_modules or target_modules == "all-linear" or n.split(".")[-1] in target_modules)
        ]
        if dims:
            min_dim = min(dims)

    r = int(spec.get("lora_r", 16) or 16)
    alpha = int(spec.get("lora_alpha", 32) or 32)
    dropout = float(spec.get("lora_dropout", 0.05) or 0.0)
    blk_req = int(spec.get("peft_block_size", 32) or 32)
    blk = _largest_divisor(min_dim, blk_req, min_div=2)
    n_freq = int(spec.get("peft_n_frequency", 1000) or 1000)
    n_vtok = int(spec.get("num_virtual_tokens", 16) or 16)
    max_steps = max(10, int(spec.get("max_steps", 60) or 60))

    kw: dict = {}
    if "task_type" in fields:
        kw["task_type"] = task_type if task_type is not None else TaskType.CAUSAL_LM

    if "target_modules" in fields:
        if pt == PeftType.LN_TUNING:
            kw["target_modules"] = _discover_norm_modules(model) if model is not None else ["input_layernorm", "post_attention_layernorm"]
        elif pt == PeftType.TRAINABLE_TOKENS:
            kw["target_modules"] = _discover_embed_modules(model) if model is not None else ["embed_tokens"]
        elif target_modules is not None:
            kw["target_modules"] = target_modules
    if "feedforward_modules" in fields:
        tlist = target_modules if isinstance(target_modules, list) else []
        ff = [m for m in tlist if any(k in m for k in ("gate", "up", "down", "mlp", "fc", "ffn"))]
        kw["feedforward_modules"] = ff or tlist or ["down_proj"]

    if pt == PeftType.LORA:
        kw.update(r=r, lora_alpha=alpha, lora_dropout=dropout, use_dora=(aid == "dora"))
        if spec.get("rslora") and "use_rslora" in fields:
            kw["use_rslora"] = True
        if spec.get("lora_bias") in ("none", "lora_only", "all") and "bias" in fields:
            kw["bias"] = spec["lora_bias"]
        init_w = str(spec.get("lora_init") or "default").strip()
        if init_w and init_w != "default" and "init_lora_weights" in fields:
            kw["init_lora_weights"] = init_w
    elif pt == PeftType.ADALORA:
        kw.update(init_r=max(2, r), target_r=max(1, r // 2), lora_alpha=alpha, lora_dropout=dropout, total_step=max_steps)
    elif pt == PeftType.OFT:
        kw["oft_block_size"] = blk
        if "module_dropout" in fields:
            kw["module_dropout"] = dropout
    elif pt == PeftType.BOFT:
        kw["boft_block_size"] = blk
        if "boft_dropout" in fields:
            kw["boft_dropout"] = dropout
    elif pt == PeftType.ROAD:
        kw["group_size"] = blk
    elif pt in (PeftType.FOURIERFT, PeftType.WAVEFT):
        kw["n_frequency"] = min(n_freq, max(16, min_dim * min_dim // 2))
    elif pt == PeftType.TRAINABLE_TOKENS:
        kw["token_indices"] = list(spec.get("token_indices") or [0, 1, 2, 3])
    elif pt == PeftType.C3A:
        kw["block_size"] = blk
    elif pt == PeftType.MISS:
        kw["r"] = _largest_divisor(min_dim, r, min_div=1)
    elif pt == PeftType.VBLORA:
        kw["vector_length"] = _largest_divisor(min_dim, min(256, min_dim), min_div=1)
        kw["num_vectors"] = max(16, r * 4)
    elif pt == PeftType.CPT:
        kw["cpt_token_ids"] = list(spec.get("cpt_token_ids") or [1, 2, 3])
        kw["cpt_mask"] = [1] * len(kw["cpt_token_ids"])
        kw["cpt_tokens_type_mask"] = [1] * len(kw["cpt_token_ids"])
    elif pt == PeftType.ADAPTION_PROMPT:
        kw["adapter_layers"] = min(n_layers, max(1, int(spec.get("adapter_layers", n_layers))))
        kw["adapter_len"] = n_vtok
    elif pt == PeftType.MULTITASK_PROMPT_TUNING:
        kw["num_virtual_tokens"] = n_vtok
        kw["num_tasks"] = int(spec.get("num_tasks", 2) or 2)
        kw["num_ranks"] = max(1, r)
    elif pt == PeftType.XLORA:
        kw["hidden_size"] = hidden
        kw["adapters"] = dict(spec.get("xlora_adapters") or {})
    else:
        for rk in ("r", "rank", "effective_rank", "num_ranks"):
            if rk in fields:
                kw[rk] = min(r, min_dim)
        if "lora_alpha" in fields:
            kw["lora_alpha"] = alpha
        if "alpha" in fields:
            kw["alpha"] = alpha
        if "num_virtual_tokens" in fields:
            kw["num_virtual_tokens"] = n_vtok
        if "hidden_size" in fields and pt not in (PeftType.PROMPT_TUNING, PeftType.PREFIX_TUNING, PeftType.P_TUNING):
            kw["hidden_size"] = hidden
        if "num_layers" in fields and pt not in (PeftType.PROMPT_TUNING, PeftType.PREFIX_TUNING, PeftType.P_TUNING):
            kw["num_layers"] = n_layers

    if layers_to_transform is not None and "layers_to_transform" in fields:
        kw["layers_to_transform"] = layers_to_transform
    if modules_to_save and "modules_to_save" in fields:
        kw["modules_to_save"] = modules_to_save
    if exclude_modules and "exclude_modules" in fields:
        kw["exclude_modules"] = exclude_modules

    return cfg_cls(**kw)


def install_torch_adapter_hook(spec: dict) -> None:
    """Hook `bistro.trainer._safe_get_peft_model` so any PEFT adapter type in `ADAPTERS`
    (beyond stock LoRA/DoRA/IA³) is built via `build_torch_peft_config` during a torch run."""
    adapter_id = str(spec.get("adapter") or "lora").lower()
    if adapter_id in ("full", "gpart", "gaws", "gaws_d"):
        return
    from bistro import trainer as T

    orig = getattr(T._safe_get_peft_model, "_bistro_orig", T._safe_get_peft_model)

    def _wrapped(model, peft_cfg):
        if adapter_id in ("lora", "dora", "qlora4", "qlora8") and str(spec.get("lora_init") or "default") == "default":
            return orig(model, peft_cfg)
        cfg = build_torch_peft_config(
            adapter_id,
            model,
            spec,
            task_type=getattr(peft_cfg, "task_type", None),
            target_modules=getattr(peft_cfg, "target_modules", None),
            layers_to_transform=getattr(peft_cfg, "layers_to_transform", None),
            modules_to_save=getattr(peft_cfg, "modules_to_save", None),
            exclude_modules=getattr(peft_cfg, "exclude_modules", None),
        )
        return orig(model, cfg)

    _wrapped._bistro_orig = orig
    T._safe_get_peft_model = _wrapped
