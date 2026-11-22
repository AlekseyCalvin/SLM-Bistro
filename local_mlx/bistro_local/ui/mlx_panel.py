"""MLX runtime controls, appended to the BISTRO tab's left column: memory limits, block streaming, KV format and tiers,
speculative draft model, conversion. Each control writes to `MS` (module state, like Bistro's ACCEL)."""
from __future__ import annotations

import subprocess
import sys
from types import SimpleNamespace

from ..lean import registry as gr

from bistro.ui import advisor as AD
from bistro.ui.common import guard

from .. import cpu_quant, paths
from ..dual import TORCH_CPU, TORCH_MPS
from ..kv_tiers import KV
from ..mlx_engine import EXEC, MLX, MS, apply_memory_limits

HINTS = {
    "MLX Runtime · Memory · KV Tiers": "Apple-silicon runtime (MLX): how much of the model and its KV cache stays in unified memory, and where the rest lives.",
    "Wired Memory": "Wired buffers stay in RAM: no compression, no swap, steadier decode. `off` lets macOS reclaim them under pressure; `recommended` = the GPU working set ($\\approx 0.75\\,\\text{RAM}$).",
    "MLX Buffer Pool (MB)": "Freed Metal buffers MLX keeps for reuse. Small: memory returns to macOS sooner; large: fewer allocations.",
    "MLX Memory Ceiling (GB)": "Soft limit: above it MLX waits for running work and empties its pool before allocating. 0 = MLX default.",
    "Resident Blocks": "Transformer blocks kept in memory; the rest are read from disk for every forward pass (one block ahead of the GPU). -1 = auto: all of them, unless the model does not fit free memory, then the blocks that change the hidden state most. Streaming caps speed near $\\text{tok/s} \\approx \\text{disk MB/s} / \\text{streamed MB}$ per verified pass.",
    "Expert Slots": "MoE models: routed experts kept in memory per layer; the others are read from disk when the router picks them (exact output). 0 = auto: all, unless the model does not fit. Hit rates follow the routing's skew.",
    "Read-ahead (blocks)": "Streamed blocks read ahead of the GPU into spare buffers, so reads overlap compute. 0 reads each block when it is reached. Each step costs one block of memory.",
    "Offload Drafts": "With streamed blocks, draft tokens from prompt lookup, else from the resident blocks alone, and verify them in one pass over the streamed weights (lossless). `off` decodes one token per pass.",
    "Prefill Chunk (tokens)": "Prompt tokens per forward pass while prefilling: larger is faster to first token, smaller lowers peak activation memory.",
    "KV Bits": "Quantize keys/values to 8 or 4 bits after `KV Quant Start` tokens: $\\approx 2\\times$ / $4\\times$ less KV memory, small accuracy cost.",
    "KV Quant Start": "Tokens kept in full precision before KV quantization begins.",
    "Rotating KV (tokens)": "Cap the KV cache at $N$ tokens (keeps the first 4, overwrites the oldest): fixed memory for long chats; 0 = unbounded.",
    "KV Tiers (RAM → disk)": "Reuse the KV of a prompt prefix seen before: hot copies in RAM, cold files on disk (LRU, survive restarts). Repeated system prompts and multi-turn chats skip their prefill.",
    "Hot Tier (MB)": "RAM budget for cached prompt KV.",
    "Cold Tier (GB)": "Disk budget for cached prompt KV (the fast folder unless moved).",
    "Idle Unload (min)": "Free the model after this many idle minutes. 0 = never.",
    "Unload Under Pressure": "At macOS pressure *warn*, empty the MLX buffer pool. At *critical* (or warn with 10 idle minutes), also drop the hot KV tier and unload a model idle for over a minute.",
    "MLX Draft Model": "A small model with the same tokenizer drafts tokens the target verifies in one pass (lossless). Applies on next load.",
    "Draft Tokens": "Tokens the draft proposes per verification pass.",
    "Convert to MLX": "`mlx_lm.convert`: download a Hub checkpoint and write MLX safetensors (optionally quantized) under the root's `mlx/` folder; load it by entering that path as the repo.",
    "Convert Bits": "Weight bits for the converted copy (group size 64); `mixed_a_b` keeps the sensitive layers and projections at $b$ bits and the rest at $a$ (mlx-lm's recipes after llama.cpp's Q4_K_M); `none` keeps the float dtype.",
}

DRAFT_CHOICES = ["", "mlx-community/Qwen3-0.6B-4bit", "mlx-community/Llama-3.2-1B-Instruct-4bit",
                 "mlx-community/gemma-3-270m-it-4bit", "mlx-community/Qwen2.5-0.5B-Instruct-4bit"]


def _set(field: str, cast):
    def fn(v):
        try:
            setattr(MS, field, cast(v))
        except Exception:
            pass
        shared = {"cache_limit_mb": "mlx_cache_mb", "memory_limit_gb": "mlx_memory_gb", "wired": "mlx_wired",
                  "kv_tiers": "kv_reuse", "hot_mb": "kv_hot_mb", "cold_gb": "kv_cold_gb"}
        if field in shared:
            paths.save_settings(**{shared[field]: getattr(MS, field)})
        if field in ("cache_limit_mb", "memory_limit_gb", "wired"):
            b = MLX.current
            EXEC.submit(apply_memory_limits, b.weight_bytes if b else 0)
        if field in ("hot_mb", "cold_gb", "kv_tiers"):
            KV.hot_cap, KV.cold_cap, KV.enabled = int(MS.hot_mb) << 20, int(MS.cold_gb * (1 << 30)), MS.kv_tiers
        return MS.describe() + (" · applies on next Load" if field in ("resident_blocks", "expert_slots", "prefetch",
                                                                        "draft_repo", "num_draft") else "")
    return fn


def build_mlx_panel(B: SimpleNamespace) -> SimpleNamespace:
    P = SimpleNamespace()
    with gr.Accordion("MLX Runtime · Memory · KV Tiers", open=False):
        with gr.Row():
            P.wired = gr.Dropdown(["off", "model", "recommended"], value=MS.wired, label="Wired Memory")
        with gr.Row():
            P.cache_limit = gr.Slider(0, 4096, value=MS.cache_limit_mb, step=64, label="MLX Buffer Pool (MB)")
            P.mem_limit = gr.Slider(0, 14, value=MS.memory_limit_gb, step=0.5, label="MLX Memory Ceiling (GB)")
        with gr.Row():
            P.resident = gr.Slider(-1, 128, value=MS.resident_blocks, step=1, label="Resident Blocks")
            P.slots = gr.Slider(0, 512, value=MS.expert_slots, step=1, label="Expert Slots")
        with gr.Row():
            P.prefetch = gr.Slider(0, 3, value=MS.prefetch, step=1, label="Read-ahead (blocks)")
            P.off_draft = gr.Dropdown(["auto", "off"], value=MS.offload_draft, label="Offload Drafts")
            P.prefill = gr.Slider(64, 4096, value=MS.prefill_step, step=64, label="Prefill Chunk (tokens)")
        with gr.Row():
            P.kv_bits = gr.Dropdown([0, 8, 6, 4, 3], value=MS.kv_bits, label="KV Bits")
            P.kv_start = gr.Slider(0, 8192, value=MS.kv_start, step=64, label="KV Quant Start")
            P.max_kv = gr.Slider(0, 32768, value=MS.max_kv, step=256, label="Rotating KV (tokens)")
        with gr.Row():
            P.kv_scheme = gr.Dropdown(["uniform", "turboquant"], value=MS.kv_scheme, label="KV Scheme")
            P.kv_kbits = gr.Dropdown([0, 8, 6, 4, 3], value=MS.kv_key_bits, label="Key Bits")
            P.kv_vbits = gr.Dropdown([0, 8, 6, 4, 3, 2], value=MS.kv_value_bits, label="Value Bits")
        with gr.Row():
            P.tiers = gr.Checkbox(value=MS.kv_tiers, label="KV Tiers (RAM → disk)")
            P.hot = gr.Slider(0, 2048, value=MS.hot_mb, step=32, label="Hot Tier (MB)")
            P.cold = gr.Slider(0, 8, value=MS.cold_gb, step=0.25, label="Cold Tier (GB)")
        with gr.Row():
            P.idle = gr.Slider(0, 120, value=MS.idle_unload_min, step=1, label="Idle Unload (min)")
            P.pressure = gr.Checkbox(value=MS.pressure_unload, label="Unload Under Pressure")
        with gr.Row():
            P.draft = gr.Dropdown(DRAFT_CHOICES, value=MS.draft_repo, allow_custom_value=True, label="MLX Draft Model")
            P.num_draft = gr.Slider(1, 8, value=MS.num_draft, step=1, label="Draft Tokens")
        P.status = gr.Textbox(value=MS.describe(), label="MLX Settings", interactive=False, lines=2, elem_classes=["nx-status"])
        with gr.Row():
            P.kv_clear = gr.Button("Clear KV Tiers", variant="secondary")
            P.kv_info = gr.Button("KV Tier Stats", variant="secondary")
        with gr.Row():
            P.conv_repo = gr.Textbox(label="Convert to MLX", placeholder="owner/model (Hub safetensors checkpoint)", scale=3)
            P.conv_bits = gr.Dropdown(["4", "8", "6", "3", "mixed_4_6", "mixed_3_6", "mixed_3_4", "mixed_2_6", "none"],
                                      value="4", label="Convert Bits", scale=1)
        P.conv_btn = gr.Button("Convert ▶", variant="secondary")
        P.conv_log = gr.Textbox(label="Conversion Log", interactive=False, lines=3, elem_classes=["nx-status"])
        P.adv_box = gr.HTML("", elem_classes=["nx-adv-float"])

    for comp, field, cast in ((P.wired, "wired", str), (P.cache_limit, "cache_limit_mb", int),
                              (P.mem_limit, "memory_limit_gb", float), (P.resident, "resident_blocks", int),
                              (P.slots, "expert_slots", int), (P.prefetch, "prefetch", int),
                              (P.off_draft, "offload_draft", str),
                              (P.prefill, "prefill_step", int), (P.kv_bits, "kv_bits", int), (P.kv_start, "kv_start", int),
                              (P.kv_scheme, "kv_scheme", str), (P.kv_kbits, "kv_key_bits", float),
                              (P.kv_vbits, "kv_value_bits", float),
                              (P.max_kv, "max_kv", int), (P.tiers, "kv_tiers", bool), (P.hot, "hot_mb", int),
                              (P.cold, "cold_gb", float), (P.idle, "idle_unload_min", float),
                              (P.pressure, "pressure_unload", bool), (P.draft, "draft_repo", lambda v: str(v or "")),
                              (P.num_draft, "num_draft", int)):
        comp.change(_set(field, cast), comp, P.status, queue=False, api_name=False)

    def kv_clear():
        EXEC.submit(KV.clear, None, True).result()
        return KV.stats()

    P.kv_clear.click(kv_clear, None, P.status, api_name="kv_clear")
    P.kv_info.click(lambda: KV.stats(), None, P.status, api_name="kv_stats")

    @guard
    def convert(repo, bits):
        repo = (repo or "").strip()
        if not repo:
            yield "enter a Hub repo id"
            return
        from ..mlx_engine import repo_download_bytes
        need = repo_download_bytes(repo, None, ["*.safetensors", "*.json", "*.model", "*.txt"])
        out_dir = paths.MLX_DIR / f"{paths.slug(repo)}-{'q' + bits if bits != 'none' else 'fp'}"
        why = paths.check_budget("root", need + (need // (4 if bits in ("4", "3") or bits.startswith("mixed") else 2)
                                                 if bits != "none" else need))
        if why:
            yield f"✗ not converting: {why}"
            return
        if out_dir.exists():
            yield f"already converted: {out_dir} (enter that path as the repo to load it)"
            return
        MLX.unload("conversion needs the memory")
        cmd = [sys.executable, "-m", "mlx_lm", "convert", "--hf-path", repo, "--mlx-path", str(out_dir)]
        if bits.startswith("mixed_"):
            cmd += ["-q", "--quant-predicate", bits, "--q-group-size", "64"]
        elif bits != "none":
            cmd += ["-q", "--q-bits", bits, "--q-group-size", "64"]
        log = []
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
        for line in p.stdout:
            if line.strip() and not line.startswith("Fetching"):
                log.append(line.rstrip())
                yield "\n".join(log[-4:])
        rc = p.wait()
        paths.clean_appledouble(out_dir)
        if rc:
            raise gr.Error(f'Conversion failed (exit {rc}); original checkpoint retained.\n'+ '\n'.join(log[-6:]))
        import json
        (out_dir/'bistro_complete.json').write_text(json.dumps({'source':repo,'scheme':'mlx '+bits}))
        from ..progress import pending_delete
        pending_delete(repo,out_dir)
        yield ("\n".join(log[-3:]) + f"\n✓ converted → {out_dir} (real {paths.real_bytes(out_dir) / (1 << 30):.2f} GB)"
               if rc == 0 else "\n".join(log[-6:]) + f"\n✗ exit code {rc}")

    P.conv_btn.click(convert, [P.conv_repo, P.conv_bits], P.conv_log, api_name="mlx_convert")

    adv = AD.Advisor("mlx")
    adv.watch(resident=P.resident, prefetch=P.prefetch, off_draft=P.off_draft, wired=P.wired, cache_limit=P.cache_limit, kv_bits=P.kv_bits, kv_start=P.kv_start, kv_scheme=P.kv_scheme, kv_key_bits=P.kv_kbits,
              max_kv=P.max_kv, tiers=P.tiers, draft=P.draft, num_draft=P.num_draft, prefill=P.prefill,
              prompt_lookup=B.prompt_lookup, load_mode=B.load_mode, quant_choice=B.quant_choice)
    _rules(adv)
    adv.wire(B.adv_mode, P.adv_box)
    return P


def _rules(adv: AD.Advisor):
    T = AD.Tip

    @adv.rule("resident")
    def streaming(v):
        b = MLX.current
        if int(v.get("resident") or -1) < 0 and not (b is not None and b.stream_bytes):
            return []
        out = [T("streamed blocks are re-read every pass; wired memory would pin what streaming frees", "MLX memory docs", "wired", "off")]
        if int(v.get("prompt_lookup") or 0) == 0 and str(v.get("off_draft") or "auto") == "off":
            out.append(T("a pass over streamed weights costs about the same for 1 token or 8: drafting verifies several "
                         "per pass", "SpecExec (Svirschevski et al. 2024), Sequoia (Chen et al. 2024)", "off_draft", "auto"))
        return out

    @adv.rule("prefetch")
    def readahead(v):
        b = MLX.current
        if int(v.get("prefetch") or 0) == 0 and b is not None and b.stream_bytes:
            return [T("without read-ahead each streamed block waits for its read; one block ahead overlaps the read "
                      "with the previous block's compute", "mlx-flash pipeline.py, Splash read-ahead", "prefetch", 1)]
        return []

    @adv.rule("kv_bits")
    def kvq(v):
        out = []
        if int(v.get("kv_bits") or 0) == 4:
            out.append(T("4-bit KV made Qwen3-0.6B incoherent on a 2.3k-token prompt; 8-bit changed wording but stayed "
                         "coherent", "BENCHMARKS.md (M3)", "kv_bits", 8))
        kb = float(v.get("kv_key_bits") or 0) or float(v.get("kv_bits") or 0)
        if v.get("kv_scheme") == "turboquant" and 0 < kb < 8:
            out.append(T("softmax amplifies key error while values are averaged: keep keys at 8 bits and compress "
                         "values (K8 · V4)", "KIVI (Liu et al. 2024); TurboQuant+ asymmetric K/V", "kv_key_bits", 8))
        if int(v.get("kv_bits") or 0) and int(v.get("kv_start") or 0) > 1024:
            out.append(T("quantized KV saves memory only past KV Quant Start; mlx-lm's default 5000 suits long contexts, "
                         "a low start suits small RAM", "mlx-lm generate_step", "kv_start", 256))
        return out

    @adv.rule("max_kv")
    def rot(v):
        if int(v.get("max_kv") or 0):
            return [T("a rotating cache cannot be trimmed once full, so KV tiers reuse only exact prefixes and "
                      "drafting needs a trimmable cache", "mlx-lm cache.RotatingKVCache", "draft", "")]
        return []

    @adv.rule("draft")
    def draft(v):
        if not str(v.get("draft") or ""):
            return []
        return [T("2 draft tokens measured best (1.39× on a code edit, 0.94× on free chat; 4 was slower); drafting pays "
                  "when the answer repeats the prompt", "BENCHMARKS.md (M3), Leviathan et al. 2023", "num_draft", 2),
                T("prompt lookup and a draft model both propose tokens; use one", "Leviathan et al. 2023", "prompt_lookup", 0)]

    @adv.rule("wired", sticky=True)
    def wired(v):
        b = MLX.current
        if str(v.get("wired")) != "off" and (int(v.get("resident") or -1) >= 0 or (b is not None and b.offload is not None)):
            return [T("wiring pins buffers that block streaming is meant to release", "MLX memory docs", "wired", "off")]
        return []

    @adv.rule("quant_choice", "load_mode")
    def cpu_int4(v):
        if str(v.get("quant_choice") or "") != cpu_quant.NAME:
            return []
        mode, src = str(v.get("load_mode") or ""), "BENCHMARKS.md (M3)"
        if mode.startswith("MLX"):
            return [T("dynamic_int4 runs on the CPU (Qwen2.5-1.5B: 39.7 tok/s); MLX 4-bit ran Qwen3-1.7B at 81 tok/s on the "
                      "GPU. Keep dynamic_int4 for models MLX cannot run", src, "quant_choice", "mlx q4")]
        if mode in (TORCH_MPS, "torch · CUDA"):
            return [T("torch's quantized schemes run on the CPU, so the GPU backend is not used", src, "load_mode", TORCH_CPU)]
        return []

    @adv.rule("prefill")
    def prefill(v):
        if int(v.get("prefill") or 512) > 512:
            return [T("chunks past 512 raised peak memory (1.01 → 1.48 GB at 2048) without faster prefill",
                      "BENCHMARKS.md (M3)", "prefill", 512)]
        return []
