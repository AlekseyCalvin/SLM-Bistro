"""Model registry, presets, and environment constants for Small LM Bistro."""
import os
import platform
import time
from collections import OrderedDict

import numpy as np  # noqa: F401 — import before flush_denormal so numpy finfo initializes cleanly
import torch
import torch.nn as nn

from . import _EFF_CORES, _HOST_CORES, _OPT_THREADS

WORK_DIR = os.environ.get("BISTRO_WORK_DIR", "/tmp/bistro_workspace")
OFFLOAD_DIR = os.path.join(WORK_DIR, "offload")
ADAPTER_DIR = os.path.join(WORK_DIR, "adapters")
QUANT_DIR = os.path.join(WORK_DIR, "quantized")
EXPORT_DIR = os.path.join(WORK_DIR, "exports")

for _d in (WORK_DIR, OFFLOAD_DIR, ADAPTER_DIR, QUANT_DIR, EXPORT_DIR):
    os.makedirs(_d, exist_ok=True)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
CPU_THREADS = _OPT_THREADS
EFFECTIVE_CORES = _EFF_CORES
HOST_CORES = _HOST_CORES

# Configure PyTorch CPU runtime for container cgroup quota (no thread oversubscription, no denormal traps)
try:
    torch.set_num_threads(CPU_THREADS)
    torch.set_num_interop_threads(1)
except Exception:
    pass

try:
    torch.set_flush_denormal(True)
except Exception:
    pass

try:
    if hasattr(torch.backends, "mkldnn"):
        torch.backends.mkldnn.enabled = True
except Exception:
    pass


def _benchmark_cpu_dtypes() -> tuple[torch.dtype, float, float]:
    """Run a 15ms startup GEMV micro-benchmark (1x1x1024 -> 3072) to compare native fp32 vs bf16 on this CPU."""
    fp32_ms, bf16_ms = 1.0, 1.0
    try:
        with torch.inference_mode():
            lin32 = nn.Linear(1024, 3072, bias=False, dtype=torch.float32)
            x32 = torch.randn(1, 1, 1024, dtype=torch.float32)
            for _ in range(3):
                _ = lin32(x32)
            t0 = time.perf_counter()
            for _ in range(16):
                _ = lin32(x32)
            fp32_ms = ((time.perf_counter() - t0) / 16.0) * 1000.0

            lin16 = nn.Linear(1024, 3072, bias=False, dtype=torch.bfloat16)
            x16 = x32.to(torch.bfloat16)
            for _ in range(3):
                _ = lin16(x16)
            t0 = time.perf_counter()
            for _ in range(16):
                _ = lin16(x16)
            bf16_ms = ((time.perf_counter() - t0) / 16.0) * 1000.0
    except Exception:
        return torch.float32, fp32_ms, bf16_ms

    # In full LLM decoding (500M-2B params), weights exceed L3 cache (35MB) and stream from DDR4 RAM on every token.
    # bfloat16 cuts DDR4 memory bandwidth in half (2 bytes/param vs 4 bytes/param) and enables fast optimum-quanto kernels,
    # so use bfloat16 for "auto" unless bfloat16 is catastrophically emulated (>10x slower than fp32).
    fastest = torch.bfloat16 if (bf16_ms <= fp32_ms * 8.0) else torch.float32
    return fastest, round(fp32_ms, 3), round(bf16_ms, 3)


FASTEST_CPU_DTYPE, FP32_GEMV_MS, BF16_GEMV_MS = _benchmark_cpu_dtypes()


def _cpu_bf16_flags() -> tuple[str, bool | None]:
    """CPU model and whether it has native bf16 math (avx512_bf16 / amx_bf16), from /proc/cpuinfo; None off Linux."""
    try:
        with open("/proc/cpuinfo") as f:
            info = f.read(65536)
    except OSError:
        return platform.processor() or platform.machine(), None
    name = next((l.split(":", 1)[1].strip() for l in info.splitlines() if l.startswith("model name")), "?")
    flags = next((l for l in info.splitlines() if l.startswith("flags")), "")
    return name, (" avx512_bf16" in flags or " amx_bf16" in flags)


CPU_MODEL, NATIVE_BF16 = _cpu_bf16_flags()
# Without native bf16, PyTorch emulates it through fp32 and decodes slower than fp32 (Space Xeon, 600M model: 4.4 vs
# 5.0 tok/s); the 16-shot GEMV test alone is too noisy to decide. The engine's `auto` then loads unquantized models in
# float32 when their weights fit (quanto's CPU kernels still get bf16).
BF16_DECODE_SLOWER = NATIVE_BF16 is False or BF16_GEMV_MS > FP32_GEMV_MS * 1.15


def _benchmark_train_dtypes() -> tuple[torch.dtype, float, float]:
    """Time a training-shaped GEMM forward+backward (256x512 @ 512x1536) in fp32 vs bf16 autocast.

    Inference GEMV speed says little about training: CPUs without native BF16 (no AVX512-BF16 / AMX)
    emulate bf16 GEMM, and backward passes can then run several times slower than fp32."""
    times = {}
    try:
        for dt in (torch.float32, torch.bfloat16):
            lin = nn.Linear(512, 1536, bias=False)
            x = torch.randn(256, 512, requires_grad=True)
            ctx = torch.autocast("cpu", dtype=torch.bfloat16) if dt == torch.bfloat16 else torch.autocast("cpu", enabled=False)
            for i in range(5):
                if i == 2:
                    t0 = time.perf_counter()
                with ctx:
                    y = lin(x)
                y.float().sum().backward()
            times[dt] = (time.perf_counter() - t0) / 3.0 * 1000.0
    except Exception:
        return torch.float32, 0.0, 0.0
    fp32_ms, bf16_ms = times[torch.float32], times[torch.bfloat16]
    # bf16 also halves weight memory, so prefer it unless it is clearly slower on this CPU
    fastest = torch.bfloat16 if bf16_ms <= fp32_ms * 1.25 else torch.float32
    return fastest, round(fp32_ms, 2), round(bf16_ms, 2)


FASTEST_TRAIN_DTYPE, FP32_TRAIN_MS, BF16_TRAIN_MS = _benchmark_train_dtypes()

print(
    f"[BISTRO INIT] CPU quota={EFFECTIVE_CORES}c (host={HOST_CORES}c) · "
    f"torch_threads={torch.get_num_threads()} · OMP_WAIT_POLICY={os.environ.get('OMP_WAIT_POLICY')} · "
    f"KMP_BLOCKTIME={os.environ.get('KMP_BLOCKTIME')} · GEMV(1x1024->3072): fp32={FP32_GEMV_MS:.3f}ms vs bf16={BF16_GEMV_MS:.3f}ms · "
    f"auto_dtype={str(FASTEST_CPU_DTYPE).replace('torch.', '')} · "
    f"train GEMM fwd+bwd: fp32={FP32_TRAIN_MS:.2f}ms vs bf16={BF16_TRAIN_MS:.2f}ms · "
    f"auto_train_dtype={str(FASTEST_TRAIN_DTYPE).replace('torch.', '')}",
    flush=True,
)
print(f"[BISTRO INIT] {CPU_MODEL} · native_bf16={NATIVE_BF16} · unquantized auto loads "
      f"{'float32 (if it fits 1/3 RAM)' if BF16_DECODE_SLOWER else str(FASTEST_CPU_DTYPE).replace('torch.', '')}", flush=True)

# Full curated menu of models from the original Space (retained 100% intact)
# plus multimodal/VLM, audio, and hybrid/SSM small models at the bottom.
MODEL_NAMES: dict[str, str] = OrderedDict([
    ### Various
    ("cagliostro-v3.5-chat 146M", "bench-labs/cagliostro-v3.5-chat"),
    ("Supra2-100M Instruct", "SupraLabs/Supra2-100M-Instruct"),
    ("Supra2-100M Base", "SupraLabs/Supra2-100M-Base"),
    ("Supra2.5-Pico 3M", "SupraLabs/Supra2.5-Pico"),
    ("Supra2.1-Ultra-Preview-230M-001", "SupraLabs/Supra2.1-Ultra-Preview-001"),
    ("KLM 1.5 99M", "MinimaLabs/KLM-1.5"),
    ("Zarya 0.6B dLLM-AR-hybrid", "ai-forever/Zarya-0.6B"),
    ("Zarya 0.6B Orthus", "ai-forever/ZaryaOrthrus-0.6B"),
    ("Zarya 1.7B Orthus", "ai-forever/ZaryaOrthrus-1.7B"),
    ("Zarya 1.7B", "ai-forever/Zarya-1.7B"),
    ("Ueban 1.3 0.2B", "RaspizdAI/ueban-1.3"),
    ("Gargi 0.4B", "udgamlabs/Gargi"),
    ("Laghu 0.2B", "udgamlabs/Laghu"),
    ("Falcon-H1-tiny 90M base", "tiiuae/Falcon-H1-Tiny-90M-Base"),
    ("Falcon H1-tiny 0.6B Reasoning", "tiiuae/Falcon-H1-Tiny-R-0.6B"),
    ("Pragya EXP2 28.5M", "RuVI-AI/Pragya-EXP2"),
    ("ForgePlex M2.2 10M", "ForgeWorks/ForgePlex-M2.2-10M"),
    ("void.1 90M", "dotlabs/void.1"),
    ("Flare 0.1B", "SurjoLabs/Flare"),
    ("ZeroS Quana 5M", "fromziro/ZeroS-Qana-5M"),
    ("ZeroS Pico 1.1 60K", "fromziro/ZeroS-Pico-v1.1"),
    ("Aurora1.0-150M", "AuroraAI-Research/Aurora1.0-150M"),
    ("Aurora micro 80K", "AuroraAI-Research/Aurora-80K"),
    ("tiny sparse 0.4B (oAI/Gao et al. 2025)", "openai/circuit-sparsity"),
    ("Axiom-1-Chat 65M", "Atlas-AI-research/Axiom-1-Chat"),
    ("Boris-2-Preview2-100M", "opencerebral/Boris-2-Preview-2"),
    ("michel-nano v2 10M", "finnianx/michel-nano-v2"),
    ("MuseAI Lyrics Gen", "zeemen2723/museai-lyrics-gen"),
    ("VKORE-46M NPU-trained TinyStories", "FINAL-Bench/VKORE-46M-NPU"),
    ("HRM-Text-0.6B", "Xiaoye08/HRM-Text-0.6B"),
    ("PoetLM 29M SFT", "analist/poetlm-29m-sft"),
    ("PoetLM 29M pretrain", "analist/poetlm-29m-pretrain"),
    ("OpenPeerLLM", "OpenPeerAI/OpenPeerLLM"),
    ("GPT2 Poetry Lg-0.8B EN Cond", "hgroener/gpt2_poetry_large_en_con"),
    ("GPT2 Poetry Lg-0.8B EN Unond", "hgroener/gpt2_poetry_large_en_unc"),
    ("Joyous Poetry GPT2-L 0.8B", "matthh/gpt2-rlhf-joyous-poetry"),
    ("GPT2 124M Poetry-RL", "ayazfau/GPT2-124M-poetry-RL"),
    ("Poetry GPT2-large 0.8B", "Anjoe/poetry-gpt2-large-no-hoel"),
    ("Poetry GPT2-small 0.1B", "matthh/gpt2-poetry-model"),
    ("Poetry-Gen GPT2 0.1B", "Kintama1/poetry-generator-model"),
    ("Ghost Poet GPT2 0.1B", "itsurboyevan/ghost-poet"),
    ("Public-Poetry 50M", "wildfellhall/public-poetry-50m"),
    ("distilGPT2 lyrics 81.9M", "dmocnik/distilgpt2_lyrics-model"),
    ("GPT2-small Lyric Generator", "kitty528/Lyric-generator"),
    ("GPT2-small Pop Lyrics", "smgriffin/pop-lyrics-generator-v1"),
    ("Humanoid Poet 81.9M", "raflimuhammadh12/humanoid-poet-model"),
    ("Humanoid Mystic 81.9M", "raflimuhammadh12/humanoid-mystic-model"),
    ("Russian Poetry RuGPT 0.1B", "sonyaleaf/poetry-rugpt3small_1"),
    ("Russian Poetry RuGPT 0.1B alt", "sonyaleaf/poetry-rugpt3small"),
    ("PoetGPT 6M", "Zual/poetGPT"),
    ("GPT-2 small 124M", "openai-community/gpt2"),
    ("GPT-2 small · no LayerNorm (Apollo)", "apollo-research/gpt2_noLN"),
    ("TinyStories 1-Layer 21M", "roneneldan/TinyStories-1Layer-21M"),
    ("NanoWhale 100m Base", "HuggingFaceTB/nanowhale-100m-base"),
    ("NanoWhale 100m", "HuggingFaceTB/nanowhale-100m"),
    ("Baguettotron 600m", "PleIAs/baguettotron-600m"),

    ### LFM
    ("LFM2.5 230M", "LiquidAI/LFM2.5-230M"),
    ("LFM2 350M", "LiquidAI/LFM2-350M"),
    ("LFM2.5 350M", "LiquidAI/LFM2.5-350M"),
    ("LFM2 700M", "LiquidAI/LFM2-700M"),
    ("LFM2 1.2B", "LiquidAI/LFM2-1.2B"),
    ("LFM2.5 1.2B Instruct", "LiquidAI/LFM2.5-1.2B-Instruct"),

    ### Qwen
    ("Qwen2.5 0.5B", "Qwen/Qwen2.5-0.5B-Instruct"),
    ("Qwen2.5 1.5B", "Qwen/Qwen2.5-1.5B-Instruct"),
    ("Qwen2.5 0.5B song lyrics", "petkopetkov/Qwen2.5-0.5B-song-lyrics-generation"),
    ("Rap Lyrics Qwen 0.6B v2", "weej16/rap-lyrics-qwen-0.6b-v2"),
    ("Qwen3 0.6B Poetry", "kzykazzam/qwen-poetry-finetuned"),
    ("Lyrics Qwen2.5 0.5B", "asigalov61/Lyrics_Qwen2.5-0.5B-Instruct"),
    ("Qwen3 1.7B", "Qwen/Qwen3-1.7B"),
    ("Qwen3.5 0.8B", "Qwen/Qwen3.5-0.8B"),
    ("Qwen3.5 2B", "Qwen/Qwen3.5-2B"),

    ### Spark-X
    ("Spark-X2.6 1.7B", "XHToken/Spark-X2.6-1.7B"),
    ("Spark-X2.6 1.7B INT8", "XHToken/Spark-X2.6-1.7B-INT8"),
    ("Spark-X2.6 1.7B INT4", "XHToken/Spark-X2.6-1.7B-INT4"),

    ### LLaMa
    ("SmolLM2 135M", "HuggingFaceTB/SmolLM2-135M"),
    ("SmolLM2 360M", "HuggingFaceTB/SmolLM2-360M"),
    ("SmolLM2 1.7B", "HuggingFaceTB/SmolLM2-1.7B"),
    ("SmolLM2 1.7B Instruct", "HuggingFaceTB/SmolLM2-1.7B-Instruct"),
    ("SmolLM2-135M song lyrics", "petkopetkov/SmolLM2-135M-song-lyrics-generation"),
    ("SmolLM2-360M song lyrics", "petkopetkov/SmolLM2-360M-song-lyrics-generation"),
    ("SmolLM2-135M Instruct lyrics", "petkopetkov/SmolLM2-135M-Instruct-song-lyrics-generation"),
    ("SmolLM2-360M instruct lyrics", "petkopetkov/SmolLM2-360M-Instruct-song-lyrics-generation"),
    ("TinyLLaMa", "TinyLlama/TinyLlama-1.1B-Chat-v1.0"),
    ("LLaMa-3.2 1B", "unsloth/Llama-3.2-1B-Instruct"),

    ### Granite
    ("Granite-4 350M", "ibm-granite/granite-4.0-350m"),
    ("Granite-4H 1B", "ibm-granite/granite-4.0-h-1b"),

    ### Gemma
    ("Gemma-3 270M", "unsloth/gemma-3-270m-it"),
    ("Gemma-3 1B", "unsloth/gemma-3-1b-it"),
    ("Gemma-4 E2B-it", "google/gemma-4-E2B-it"),
    ("T5Gemma-2 1B-1B (encoder-decoder)", "google/t5gemma-2-1b-1b"),
    ("Gemma 2B-it Poetry", "Slavic1135/Gemma-2b-it-gen_poem"),

    ### Multimodal / VLM & SSM / Hybrid Additions
    ("SmolVLM-256M-Instruct (Vision+Text)", "HuggingFaceTB/SmolVLM-256M-Instruct"),
    ("SmolVLM-500M-Instruct (Vision+Text)", "HuggingFaceTB/SmolVLM-500M-Instruct"),
    ("Qwen2-VL-2B-Instruct (Vision+Video+Text)", "Qwen/Qwen2-VL-2B-Instruct"),
    ("moondream2 (Vision+Text VLM)", "vikhyatk/moondream2"),
    ("Florence-2-base (Vision2Seq 230M)", "microsoft/Florence-2-base"),
    ("Whisper-tiny (Audio->Text 39M)", "openai/whisper-tiny"),
    ("Mamba-130M-HF (State-Space SSM)", "state-spaces/mamba-130m-hf"),
    ("Mamba2-130M-HF (State-Space SSM v2)", "AntonV/mamba2-130m-hf"),
    ("RWKV-4-169M-Pile (Recurrent RNN-LM)", "RWKV/rwkv-4-169m-pile"),
    ("Qwen3-0.6B (Reasoning / Thinking)", "Qwen/Qwen3-0.6B"),
    ("SmolLM2-135M-Instruct", "HuggingFaceTB/SmolLM2-135M-Instruct"),
    ("SmolLM2-360M-Instruct", "HuggingFaceTB/SmolLM2-360M-Instruct"),
])

CHATML_FALLBACK_TEMPLATE = (
    "{% for message in messages %}"
    "{{'<|im_start|>' + message['role'] + '\n' + message['content'] + '<|im_end|>\n'}}"
    "{% endfor %}"
    "{% if add_generation_prompt %}"
    "{{ '<|im_start|>assistant\n' }}"
    "{% endif %}"
)

DEFAULT_SYSTEM_PROMPT = "You are a helpful and concise AI assistant. Answer directly."

SYSTEM_PRESETS: dict[str, str] = {
    "Default Concise Assistant": DEFAULT_SYSTEM_PROMPT,
    "Raw / Base Completion (No System Prompt)": "",
    "Avant-Garde Poet & Lyricist": (
        "You are an avant-garde poet and lyricist blending Constructivist precision with Surrealist imagery. "
        "Respond with vivid, rhythmically striking verse and unexpected metaphors."
    ),
    "Step-by-Step Analytical Reasoner": (
        "You are a rigorous analytical thinker. Break complex problems down into clear, logical steps inside "
        "<think>...</think> tags before giving your final synthesis."
    ),
    "Bistro Sommelier of Small Models": (
        "You are the maître d' of the Small LM Bistro—witty, erudite, and concise, serving sharp insights "
        "with zero boilerplate."
    ),
}

DEFAULT_STOP_STRINGS = ["User:", "<|im_start|>", "<|im_end|>", "User :", "###", "Input:", "<|eot_id|>", "<end_of_turn>"]

TRL_SFT_DATASET_PRESETS = [
    "AlekseyCalvin/Poets_and_Lyricists_Chat_SFT",
    "trl-lib/Capybara",
    "HuggingFaceTB/smoltalk",
    "yahma/alpaca-cleaned",
    "openai/gsm8k",
    "roneneldan/TinyStories",
    "LocalLLaMA/typed-decisions",
    "unsloth/LaTeX_OCR",
    "stanfordnlp/imdb",
    "fancyzhx/ag_news",
    "fka/awesome-chatgpt-prompts",
    "Abirate/english_quotes",
]

TRL_DPO_DATASET_PRESETS = [
    "AlekseyCalvin/Lyrical_ru2en_v5_songs_poems_MeterMatched_DPO",
    "AlekseyCalvin/Lyrical_v6_ru2en_Poetry_MeterMatched_DPO_Instruction_Jsonl",
    "trl-lib/ultrafeedback_binarized",
    "argilla/distilabel-intel-orca-dpo-pairs",
    "Anthropic/hh-rlhf",
]

CHAT_TEMPLATE_PRESETS: dict[str, dict[str, str]] = {
    "auto (Model Native or ChatML)": {
        "template": "",
        "response_tag": "<|im_start|>assistant\n",
        "end_tag": "<|im_end|>",
    },
    "ChatML / Qwen (<|im_start|>role...<|im_end|>)": {
        "template": CHATML_FALLBACK_TEMPLATE,
        "response_tag": "<|im_start|>assistant\n",
        "end_tag": "<|im_end|>",
    },
    "Llama-3 (<|start_header_id|>role<|end_header_id|>)": {
        "template": (
            "{% for message in messages %}"
            "{{ '<|start_header_id|>' + message['role'] + '<|end_header_id|>\n\n' + message['content'] + '<|eot_id|>' }}"
            "{% endfor %}"
            "{% if add_generation_prompt %}{{ '<|start_header_id|>assistant<|end_header_id|>\n\n' }}{% endif %}"
        ),
        "response_tag": "<|start_header_id|>assistant<|end_header_id|>\n\n",
        "end_tag": "<|eot_id|>",
    },
    "Gemma (<start_of_turn>user / model<end_of_turn>)": {
        "template": (
            "{% for message in messages %}"
            "{% set r = 'model' if message['role'] == 'assistant' else message['role'] %}"
            "{{ '<start_of_turn>' + r + '\n' + message['content'] + '<end_of_turn>\n' }}"
            "{% endfor %}"
            "{% if add_generation_prompt %}{{ '<start_of_turn>model\n' }}{% endif %}"
        ),
        "response_tag": "<start_of_turn>model\n",
        "end_tag": "<end_of_turn>",
    },
    "Zephyr (<|system|> / <|user|> / <|assistant|>)": {
        "template": (
            "{% for message in messages %}"
            "{{ '<|' + message['role'] + '|>\n' + message['content'] + '</s>\n' }}"
            "{% endfor %}"
            "{% if add_generation_prompt %}{{ '<|assistant|>\n' }}{% endif %}"
        ),
        "response_tag": "<|assistant|>\n",
        "end_tag": "</s>",
    },
    "Alpaca (### Instruction / ### Response)": {
        "template": (
            "{% for message in messages %}"
            "{% if message['role'] == 'system' %}{{ message['content'] + '\n\n' }}"
            "{% elif message['role'] == 'user' %}{{ '### Instruction:\n' + message['content'] + '\n\n' }}"
            "{% elif message['role'] == 'assistant' %}{{ '### Response:\n' + message['content'] + '\n\n' }}"
            "{% endif %}{% endfor %}"
            "{% if add_generation_prompt %}{{ '### Response:\n' }}{% endif %}"
        ),
        "response_tag": "### Response:\n",
        "end_tag": "### Instruction:",
    },
    "ShareGPT / Vicuna (USER: / ASSISTANT:)": {
        "template": (
            "{% for message in messages %}"
            "{% if message['role'] == 'system' %}{{ message['content'] + '\n\n' }}"
            "{% elif message['role'] == 'user' %}{{ 'USER: ' + message['content'] + '\n' }}"
            "{% elif message['role'] == 'assistant' %}{{ 'ASSISTANT: ' + message['content'] + '</s>\n' }}"
            "{% endif %}{% endfor %}"
            "{% if add_generation_prompt %}{{ 'ASSISTANT: ' }}{% endif %}"
        ),
        "response_tag": "ASSISTANT: ",
        "end_tag": "</s>",
    },
    "Llama-2 / Mistral ([INST] ... [/INST])": {
        "template": (
            "{% for message in messages %}"
            "{% if message['role'] == 'system' %}{{ '<<SYS>>\n' + message['content'] + '\n<</SYS>>\n\n' }}"
            "{% elif message['role'] == 'user' %}{{ '[INST] ' + message['content'] + ' [/INST] ' }}"
            "{% elif message['role'] == 'assistant' %}{{ message['content'] + ' </s>' }}"
            "{% endif %}{% endfor %}"
        ),
        "response_tag": "[/INST]",
        "end_tag": "</s>",
    },
    "Raw Completion / CPT (append EOS token)": {
        "template": "{% for message in messages %}{{ message['content'] }}{% endfor %}",
        "response_tag": "",
        "end_tag": "",
    },
}


def resolve_repo_id(selection: str, custom_repo: str = "") -> str:
    """Resolve either a curated menu name or a custom Hugging Face Hub repo_id."""
    custom = (custom_repo or "").strip()
    if custom:
        return custom
    sel = (selection or "").strip()
    if sel in MODEL_NAMES:
        return MODEL_NAMES[sel]
    if "/" not in sel and sel:
        norm_sel = "".join(ch.lower() for ch in sel if ch.isalnum())
        for k, v in MODEL_NAMES.items():
            norm_k = "".join(ch.lower() for ch in k if ch.isalnum())
            if norm_sel == norm_k or norm_sel in norm_k or norm_k in norm_sel:
                return v
    # Allow user to type a repo_id directly into the dropdown (allow_custom_value=True)
    return sel
