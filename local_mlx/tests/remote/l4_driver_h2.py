"""Round H2 Colab L4 benchmark & proof driver (with CPU --dry-run preflight).

Covers H2 Items 3, 4, and 5b:
- Session 1 (`--phase session1`):
  1. Item 3: DFlash2 BF16 tie proof on `Qwen/Qwen3-1.7B` + `rasyosef/Qwen3-1.7B-DFlash2`.
     Logs the first differing position, replays the exact accepted token prefix through the
     plain model, and reports top-1/top-2 tokens, BF16 logits, top-2 margin, and BF16 ULP.
  2. Item 5b (cold): Times cold `compile_static` and `compile_default` on `Qwen/Qwen3-1.7B`
     inside isolated Inductor & Triton cache directories, records steady tok/s and cache bytes,
     and archives `/content/bistro-h2-compile-cache.tar.gz` for Session 2 upload.
  3. Item 4: Tests `flash-linear-attention` + `causal-conv1d` wheel availability (`--only-binary=:all:`),
     structurally inspects `Qwen/Qwen3.5-0.8B` Gated DeltaNet config, and measures the accelerated
     path as a reversible paired whole-request arm via `kernel_chooser.choose` (`Measurement`),
     checking exact greedy tokens and hook safety.

- Session 2 (`--phase session2`):
  Unpacks `/content/bistro-h2-compile-cache.tar.gz` on a fresh L4 VM (no Drive) and times warm-cache
  `compile_static` and `compile_default` first-request and steady decode on `Qwen/Qwen3-1.7B`.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import subprocess
import sys
import tarfile
import time
from pathlib import Path

import torch

ROOT = Path("/content/bistro-h2-bench")
BUNDLE_TAR = Path("/content/bistro-h2-bundle.tar.gz")
CACHE_TAR = Path("/content/bistro-h2-compile-cache.tar.gz")
CACHE_ROOT = Path("/content/bistro-h2-caches")

_resolved = Path(__file__).resolve() if "__file__" in globals() else None
LOCAL_ROOT = _resolved.parents[2] if (_resolved is not None and len(_resolved.parents) > 2) else Path("/content")

SHORT_PROMPT = "Explain why the sky is blue in three sentences."


def _bootstrap_paths(dry_run: bool) -> None:
    if dry_run:
        repo_root = LOCAL_ROOT.parent
        for p in (str(LOCAL_ROOT), str(repo_root)):
            if p not in sys.path:
                sys.path.insert(0, p)
        return
    ROOT.mkdir(parents=True, exist_ok=True)
    if not (ROOT / "bistro").exists() and BUNDLE_TAR.is_file():
        with tarfile.open(BUNDLE_TAR, "r:gz") as tf:
            tf.extractall(ROOT, filter="data")
    for p in (str(ROOT / "local_mlx"), str(ROOT)):
        if p not in sys.path:
            sys.path.insert(0, p)
    os.environ["BISTRO_NO_MLX"] = "1"
    os.environ["BISTRO_SETTINGS_DIR"] = str(ROOT / "settings")
    os.environ["BISTRO_LOCAL_ROOT"] = str(ROOT / "data")
    os.environ["BISTRO_FAST_DIR"] = str(ROOT / "fast")
    for d in (os.environ["BISTRO_SETTINGS_DIR"], os.environ["BISTRO_LOCAL_ROOT"], os.environ["BISTRO_FAST_DIR"]):
        Path(d).mkdir(parents=True, exist_ok=True)
    from bistro_local import remote_env
    reqs = remote_env.inference_requirements({"backend": "torch-cuda", "kernel_policy": "builtin", "kv": {"format": "full"}})
    remote_env.install(reqs, report=lambda m: print(f"[H2 setup] {m}", flush=True))


def dir_stats(path: Path) -> dict:
    if not path.exists():
        return {"path": str(path), "exists": False, "bytes": 0, "files": 0}
    total = 0
    files = 0
    for root, _dirs, names in os.walk(path):
        for name in names:
            p = Path(root) / name
            try:
                total += p.stat().st_size
                files += 1
            except OSError:
                pass
    return {"path": str(path), "exists": True, "bytes": total, "files": files}


def format_prompt(tok, text: str) -> torch.Tensor:
    if tok is None:
        return torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8]], dtype=torch.long)
    if getattr(tok, "chat_template", None):
        msgs = [{"role": "user", "content": text}]
        try:
            rendered = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        except TypeError:
            rendered = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        return tok(rendered, return_tensors="pt").input_ids
    return tok(text, return_tensors="pt").input_ids


def bf16_tie_analysis(logits_1d: torch.Tensor, tok, plain_id: int, draft_id: int) -> dict:
    """Compute top-2 BF16 values, margin, and exact BF16 ULP at the winning logit."""
    logits_1d = logits_1d.detach().cpu()
    bf = logits_1d.to(torch.bfloat16)
    f32 = logits_1d.float()
    top2_bf = bf.topk(2)
    top2_f32 = f32.topk(2)
    id1_bf, id2_bf = int(top2_bf.indices[0]), int(top2_bf.indices[1])
    v1_bf, v2_bf = top2_bf.values[0], top2_bf.values[1]
    margin_bf_f32 = float(v1_bf.float() - v2_bf.float())
    margin_f32 = float(top2_f32.values[0] - top2_f32.values[1])
    ulp_up = float(torch.nextafter(v1_bf, torch.tensor(float("inf"), dtype=torch.bfloat16)).float() - v1_bf.float())
    ulp_dn = float(v1_bf.float() - torch.nextafter(v1_bf, torch.tensor(float("-inf"), dtype=torch.bfloat16)).float())
    # Exact BF16 exponent resolution (7 explicit mantissa bits): 2^(floor(log2(|v|)) - 7)
    av = abs(float(v1_bf.float()))
    exp_ulp = math.ldexp(1.0, math.floor(math.log2(av)) - 7) if av > 0 else 0.0

    def _dec(tid: int) -> str:
        return repr(tok.decode([tid])) if tok is not None else str(tid)

    # Also locate ranks/logits of plain_id and draft_id specifically
    p_bf = float(bf[plain_id].float())
    d_bf = float(bf[draft_id].float())
    return {
        "top1_bf16": {"id": id1_bf, "text": _dec(id1_bf), "logit": float(v1_bf.float())},
        "top2_bf16": {"id": id2_bf, "text": _dec(id2_bf), "logit": float(v2_bf.float())},
        "top1_f32": {"id": int(top2_f32.indices[0]), "text": _dec(int(top2_f32.indices[0])), "logit": float(top2_f32.values[0])},
        "top2_f32": {"id": int(top2_f32.indices[1]), "text": _dec(int(top2_f32.indices[1])), "logit": float(top2_f32.values[1])},
        "top2_margin_bf16": margin_bf_f32,
        "top2_margin_f32": margin_f32,
        "bf16_ulp_at_top1_up": ulp_up,
        "bf16_ulp_at_top1_dn": ulp_dn,
        "bf16_exp_ulp": exp_ulp,
        "plain_token": {"id": plain_id, "text": _dec(plain_id), "logit_bf16": p_bf, "logit_f32": float(f32[plain_id])},
        "draft_token": {"id": draft_id, "text": _dec(draft_id), "logit_bf16": d_bf, "logit_f32": float(f32[draft_id])},
        "plain_minus_draft_bf16": p_bf - d_bf,
        "plain_minus_draft_f32": float(f32[plain_id] - f32[draft_id]),
        "plain_matches_replayed_top1_bf16": (id1_bf == plain_id),
        "draft_is_replayed_top2_bf16": (id2_bf == draft_id),
        "margin_le_1_bf16_ulp": abs(p_bf - d_bf) <= max(ulp_up, ulp_dn) * 1.001,
    }


def run_item3_dflash2_proof(dry_run: bool) -> dict:
    from bistro.speculative import BlockDrafter, SpecStats, block_generate
    from transformers import AutoModelForCausalLM, AutoTokenizer, Qwen3Config, Qwen3ForCausalLM

    if dry_run:
        torch.manual_seed(7)
        tok = None
        model = Qwen3ForCausalLM(Qwen3Config(
            vocab_size=256, hidden_size=64, intermediate_size=128,
            num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2, head_dim=16,
        )).eval()
        p_ids = torch.tensor([[1, 2, 3, 4, 5, 6]], dtype=torch.long)
        with torch.inference_mode():
            out = model(input_ids=p_ids, use_cache=False)
            logits = out.logits[0, -1].clone()
            top2 = logits.topk(2)
            # Synthesize a 1-ULP margin tie analysis check on CPU
            tie = bf16_tie_analysis(logits, None, int(top2.indices[0]), int(top2.indices[1]))
        return {"status": "dry_ok", "tie_check_keys": sorted(tie.keys())}

    repo = "Qwen/Qwen3-1.7B"
    draft_repo = "rasyosef/Qwen3-1.7B-DFlash2"
    tok = AutoTokenizer.from_pretrained(repo)
    model = AutoModelForCausalLM.from_pretrained(repo, dtype=torch.bfloat16, device_map="cuda").eval()
    p_ids = format_prompt(tok, SHORT_PROMPT).to("cuda")
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else (tok.eos_token_id or 0)
    mask = torch.ones_like(p_ids, device="cuda")

    try:
        with torch.inference_mode():
            # Plain token-by-token generation with exact step scores
            gen = model.generate(
                input_ids=p_ids, attention_mask=mask, max_new_tokens=64, min_new_tokens=64,
                do_sample=False, eos_token_id=None, pad_token_id=pad_id,
                output_scores=True, return_dict_in_generate=True,
            )
        plain_toks = gen.sequences[0, p_ids.shape[1]:].tolist()

        # Also compare against cuda_candidates.replay_plain for exact parity
        from bistro_local import cuda_candidates
        rep = cuda_candidates.replay_plain(model, p_ids.cpu(), max_new_tokens=64, stop_on_eos=False)
        replay_toks = rep.tokens.tolist()

        drafter = BlockDrafter(draft_repo, model, None)

        class _MemStream:
            def __init__(self):
                self.chunks = []

            def put(self, val):
                self.chunks.append(val.reshape(-1).detach().cpu())

            def end(self):
                pass

        stream = _MemStream()
        stats = SpecStats()
        with torch.inference_mode():
            block_generate(
                model, drafter,
                {
                    "input_ids": p_ids, "attention_mask": mask, "max_new_tokens": 64, "min_new_tokens": 64,
                    "do_sample": False, "eos_token_id": None, "pad_token_id": pad_id, "streamer": stream,
                },
                stats,
            )
        draft_toks = torch.cat(stream.chunks[1:], dim=0).tolist()[:64]
        first_diff = next((i for i, (a, b) in enumerate(zip(plain_toks, draft_toks)) if a != b), None)
        res = {
            "repo": repo,
            "draft_repo": draft_repo,
            "prompt_tokens": int(p_ids.shape[1]),
            "plain_vs_replay_equal": (plain_toks == replay_toks),
            "first_diff": first_diff,
            "plain_head_16": plain_toks[:16],
            "draft_head_16": draft_toks[:16],
            "stats": {
                "steps": stats.steps, "drafted": stats.drafted, "accepted": stats.accepted, "passes": stats.passes,
            },
        }
        if first_diff is not None:
            accepted_prefix = draft_toks[:first_diff]
            assert accepted_prefix == plain_toks[:first_diff], "first_diff must be first mismatch"
            prefix_ids = torch.cat([p_ids, torch.tensor([accepted_prefix], device="cuda", dtype=torch.long)], dim=1)
            # Collect exact plain full-forward logits on the accepted prefix AND step-by-step generate scores[first_diff]
            # PLUS batched forward logits with the verify chunk [draft_toks[first_diff:]] (block verify window).
            with torch.inference_mode():
                full_out = model(input_ids=prefix_ids, use_cache=False)
                full_logits = full_out.logits[0, -1]
                # Step-by-step plain cache forward (same path as single-token decode):
                pre = model(input_ids=p_ids, use_cache=True)
                cache = pre.past_key_values
                step_logits = pre.logits[0, -1]
                for tid in accepted_prefix:
                    step_out = model(input_ids=torch.tensor([[tid]], device="cuda"), past_key_values=cache, use_cache=True)
                    cache = step_out.past_key_values
                    step_logits = step_out.logits[0, -1]
                # Simulated batched verify chunk including proposed tokens from block position 0 up to end of block:
                # Reconstruct a 4-token verify chunk starting at plain_toks[first_diff - 1] (last accepted anchor) if first_diff > 0.
                batched_info = {}
                if first_diff > 0:
                    anchor_pref = torch.cat([p_ids, torch.tensor([accepted_prefix[:-1]], device="cuda", dtype=torch.long)], dim=1)
                    pre_b = model(input_ids=anchor_pref, use_cache=True)
                    block_chunk = torch.tensor([accepted_prefix[-1:] + draft_toks[first_diff:first_diff + 7]], device="cuda", dtype=torch.long)
                    b_out = model(input_ids=block_chunk, past_key_values=pre_b.past_key_values, use_cache=True)
                    batched_info = bf16_tie_analysis(b_out.logits[0, 0], tok, plain_toks[first_diff], draft_toks[first_diff])

            res.update({
                "accepted_prefix_ids": accepted_prefix,
                "plain_generate_score_at_diff": bf16_tie_analysis(gen.scores[first_diff][0], tok, plain_toks[first_diff], draft_toks[first_diff]),
                "replayed_full_prefill_at_diff": bf16_tie_analysis(full_logits, tok, plain_toks[first_diff], draft_toks[first_diff]),
                "replayed_step_cache_at_diff": bf16_tie_analysis(step_logits, tok, plain_toks[first_diff], draft_toks[first_diff]),
                "simulated_batched_verify_at_diff": batched_info,
            })
        return res
    finally:
        del model
        gc.collect()
        torch.cuda.empty_cache()


def _compile_worker_subprocess(mode: str, use_static: bool, cache_dir: Path, dry_run: bool, warm_label: str) -> dict:
    """Measure cold or warm `torch.compile` in a fresh child process with explicit cache directories."""
    inductor_dir = cache_dir / "inductor"
    triton_dir = cache_dir / "triton"
    inductor_dir.mkdir(parents=True, exist_ok=True)
    triton_dir.mkdir(parents=True, exist_ok=True)
    if dry_run:
        # Verify helper command plumbing cleanly on CPU without long Inductor compile
        from bistro_local import cuda_candidates
        from transformers import Qwen3Config, Qwen3ForCausalLM
        torch.manual_seed(7)
        m = Qwen3ForCausalLM(Qwen3Config(
            vocab_size=256, hidden_size=64, intermediate_size=128,
            num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2, head_dim=16,
        )).eval()
        ids = torch.tensor([[1, 2, 3, 4, 5, 6]], dtype=torch.long)
        rep = cuda_candidates.replay_plain(m, ids, max_new_tokens=8)
        return {"status": "dry_ok", "mode": mode, "use_static": use_static, "tokens": len(rep.tokens)}

    code = f"""
import gc, json, os, sys, time
os.environ['TORCHINDUCTOR_CACHE_DIR'] = {str(inductor_dir)!r}
os.environ['TRITON_CACHE_DIR'] = {str(triton_dir)!r}
import torch
for p in ({str(ROOT / 'local_mlx')!r}, {str(ROOT)!r}):
    if p not in sys.path: sys.path.insert(0, p)
import torch._inductor.config as ic
from transformers import AutoModelForCausalLM, AutoTokenizer
from bistro_local import cuda_candidates
repo = 'Qwen/Qwen3-1.7B'
tok = AutoTokenizer.from_pretrained(repo)
t_ld = time.perf_counter()
model = AutoModelForCausalLM.from_pretrained(repo, dtype=torch.bfloat16, device_map='cuda').eval()
torch.cuda.synchronize()
load_s = round(time.perf_counter() - t_ld, 4)
msgs = [{{'role': 'user', 'content': {SHORT_PROMPT!r}}}]
try:
    rendered = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
except TypeError:
    rendered = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
ids = tok(rendered, return_tensors='pt').input_ids
plain_ref = cuda_candidates.replay_plain(model, ids, max_new_tokens=128, stop_on_eos=False)
cache_box = {{}}
inst = cuda_candidates._make_compile_installer(cache_box, mode={mode!r}, use_static_cache={bool(use_static)!r}, cache_len=1024)
t_patch0 = time.perf_counter()
undo = inst(model)
patch_s = round(time.perf_counter() - t_patch0, 4)
first = cuda_candidates.replay_plain(model, ids, max_new_tokens=128, stop_on_eos=False)
warm = [cuda_candidates.replay_plain(model, ids, max_new_tokens=128, stop_on_eos=False) for _ in range(3)]
undo()
med = sorted(warm, key=lambda r: r.seconds)[1]
# Exact-prefix vs 128-token plain reference
p_list = plain_ref.tokens.tolist()
m_list = med.tokens.tolist()
pref = 0
for a, b in zip(p_list, m_list):
    if a != b: break
    pref += 1
res = {{
    'label': {warm_label!r},
    'mode': {mode!r},
    'use_static': {bool(use_static)!r},
    'load_seconds': load_s,
    'patch_seconds': patch_s,
    'fx_graph_cache_default': bool(getattr(ic, 'fx_graph_cache', False)),
    'inductor_cache_dir': os.environ['TORCHINDUCTOR_CACHE_DIR'],
    'triton_cache_dir': os.environ['TRITON_CACHE_DIR'],
    'plain_decode_tok_s': plain_ref.metrics['decode_tok_s'],
    'first_seconds': round(first.seconds, 4),
    'first_tok_s': round(len(first.tokens) / max(1e-9, first.seconds), 2),
    'first_decode_tok_s': first.metrics['decode_tok_s'],
    'steady_seconds': round(med.seconds, 4),
    'steady_decode_tok_s': med.metrics['decode_tok_s'],
    'steady_all': [round(w.metrics['decode_tok_s'], 2) for w in warm],
    'exact_prefix_128': pref,
    'greedy_exact_128': (p_list == m_list),
}}
print('__COMPILE_JSON__' + json.dumps(res), flush=True)
"""
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=600)
    out = proc.stdout + "\n" + proc.stderr
    for line in out.splitlines():
        if line.startswith("__COMPILE_JSON__"):
            row = json.loads(line[len("__COMPILE_JSON__"):])
            row["inductor_dir_after"] = dir_stats(inductor_dir)
            row["triton_dir_after"] = dir_stats(triton_dir)
            return row
    return {"label": warm_label, "status": "error", "returncode": proc.returncode, "tail": out[-2500:]}


def run_item4_deltanet_benchmark(dry_run: bool) -> dict:
    """Test flash-linear-attention + causal-conv1d on Qwen/Qwen3.5-0.8B."""
    from bistro_local import cuda_candidates, paths, remote_env
    from bistro_local.kernel_chooser import Candidate, choose
    from bistro_local.perf import machine as perf_machine
    from bistro_local.perf.measurement import Measurement

    if dry_run:
        # Structural config check offline on synthetic config
        cfg = {
            "model_type": "qwen3_5",
            "text_config": {
                "model_type": "qwen3_5_text",
                "layer_types": ["linear_attention", "linear_attention", "linear_attention", "full_attention"],
                "linear_conv_kernel_dim": 4,
                "linear_num_key_heads": 16,
                "linear_num_value_heads": 16,
            },
        }
        return {"status": "dry_ok", "structural_sample_keys": sorted(cfg["text_config"].keys())}

    repo = "Qwen/Qwen3.5-0.8B"
    from huggingface_hub import hf_hub_download
    cfg_path = hf_hub_download(repo, "config.json")
    cfg_json = json.loads(Path(cfg_path).read_text())
    text_cfg = cfg_json.get("text_config") or cfg_json

    out: dict = {
        "repo": repo,
        "structural_config": {
            "top_keys": sorted(cfg_json.keys()),
            "model_type": cfg_json.get("model_type"),
            "text_model_type": text_cfg.get("model_type"),
            "layer_types": text_cfg.get("layer_types"),
            "linear_keys": {k: text_cfg[k] for k in sorted(text_cfg) if "linear" in k or "delta" in k or "conv" in k},
        },
        "pre_install": {
            "flash_linear_attention_version": remote_env.package_version("flash-linear-attention"),
            "causal_conv1d_version": remote_env.package_version("causal-conv1d"),
        },
    }

    # Check modeling_qwen3_5 runtime availability before install
    import transformers.models.qwen3_5.modeling_qwen3_5 as mq35
    out["pre_install"]["is_flash_linear_attention_available"] = bool(getattr(mq35, "is_flash_linear_attention_available", lambda: False)())
    out["pre_install"]["is_causal_conv1d_available"] = bool(getattr(mq35, "is_causal_conv1d_available", lambda: False)())
    out["pre_install"]["chunk_gated_delta_rule_is_torch_ref"] = getattr(
        getattr(mq35, "chunk_gated_delta_rule", None), "__name__", ""
    )

    # Step 4a: Unmodified Built-in replay before any pip install (baseline without fla/conv1d)
    pre_bench_code = f"""
import json, sys, torch
for p in ({str(ROOT / 'local_mlx')!r}, {str(ROOT)!r}):
    if p not in sys.path: sys.path.insert(0, p)
from transformers import AutoModelForCausalLM, AutoTokenizer
from bistro_local import cuda_candidates
repo = {repo!r}
tok = AutoTokenizer.from_pretrained(repo)
model = AutoModelForCausalLM.from_pretrained(repo, dtype=torch.bfloat16, device_map='cuda').eval()
msgs = [{{'role': 'user', 'content': {SHORT_PROMPT!r}}}]
try:
    rendered = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
except TypeError:
    rendered = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
p_ids = tok(rendered, return_tensors='pt').input_ids
r1 = cuda_candidates.replay_plain(model, p_ids, max_new_tokens=64, stop_on_eos=False)
r2 = cuda_candidates.replay_plain(model, p_ids, max_new_tokens=64, stop_on_eos=False)
print('__GDN_PRE__' + json.dumps({{
    'first': {{'seconds': round(r1.seconds, 4), **r1.metrics}},
    'steady': {{'seconds': round(r2.seconds, 4), **r2.metrics}},
    'tokens': r2.tokens.tolist(),
}}), flush=True)
"""
    pre_proc = subprocess.run([sys.executable, "-c", pre_bench_code], capture_output=True, text=True, timeout=240)
    for line in (pre_proc.stdout + "\n" + pre_proc.stderr).splitlines():
        if line.startswith("__GDN_PRE__"):
            out["pre_install"]["builtin_replay_64"] = json.loads(line[len("__GDN_PRE__"):])
            break
    else:
        out["pre_install"]["builtin_replay_64"] = {"err": (pre_proc.stdout + pre_proc.stderr)[-1000:]}

    # Check PyPI files for causal-conv1d & flash-linear-attention
    try:
        from urllib.request import urlopen
        pypi_info = {}
        for pkg in ("causal-conv1d", "flash-linear-attention"):
            data = json.loads(urlopen(f"https://pypi.org/pypi/{pkg}/json", timeout=15).read().decode())
            ver = data["info"]["version"]
            urls = data["releases"].get(ver, [])
            pypi_info[pkg] = {
                "latest": ver,
                "latest_files": [u["filename"] for u in urls[:20]],
                "has_cp313_wheel": any("cp313" in u["filename"] or "py3-none-any" in u["filename"] for u in urls),
                "has_any_wheel": any(u["packagetype"] == "bdist_wheel" for u in urls),
            }
        out["pypi_packages"] = pypi_info
    except Exception as exc:
        out["pypi_packages"] = {"err": f"{type(exc).__name__}: {exc}"}

    # Probe pip install (--only-binary=:all:) with CORE constraints just like remote_env.install
    install_log = []
    for pkg_set in (["flash-linear-attention", "causal-conv1d"], ["flash-linear-attention"], ["causal-conv1d"]):
        t0 = time.perf_counter()
        try:
            remote_env.install({p: None for p in pkg_set}, report=lambda m: install_log.append(f"{pkg_set}: {m}"))
            install_log.append(f"{pkg_set}: OK in {time.perf_counter() - t0:.2f}s")
        except Exception as exc:
            install_log.append(f"{pkg_set}: ERR ({type(exc).__name__}: {exc}) in {time.perf_counter() - t0:.2f}s")
    out["install_log"] = install_log
    out["post_install"] = {
        "flash_linear_attention_version": remote_env.package_version("flash-linear-attention"),
        "causal_conv1d_version": remote_env.package_version("causal-conv1d"),
    }

    # Reload modeling module cleanly or run measurement in fresh subprocess so transformers re-evaluates imports
    sub_code = f"""
import gc, importlib, inspect, json, subprocess, sys, time, torch
for p in ({str(ROOT / 'local_mlx')!r}, {str(ROOT)!r}):
    if p not in sys.path: sys.path.insert(0, p)
import transformers.models.qwen3_5.modeling_qwen3_5 as mq35
from transformers import AutoModelForCausalLM, AutoTokenizer
from bistro_local import cuda_candidates, paths
from bistro_local.kernel_chooser import Candidate, choose
from bistro_local.perf import machine as perf_machine
from bistro_local.perf.measurement import Measurement

repo = {repo!r}
mq35_imports = {{
    'is_fla': bool(getattr(mq35, 'is_flash_linear_attention_available', lambda: False)()),
    'is_conv1d': bool(getattr(mq35, 'is_causal_conv1d_available', lambda: False)()),
    'mq35_causal_conv1d_fn': repr(getattr(mq35, 'causal_conv1d_fn', None)),
    'mq35_causal_conv1d_update': repr(getattr(mq35, 'causal_conv1d_update', None)),
    'mq35_chunk_gated_delta_rule': repr(getattr(mq35, 'chunk_gated_delta_rule', None)),
    'mq35_fused_recurrent': repr(getattr(mq35, 'fused_recurrent_gated_delta_rule', None)),
    'top_src_Snippet': inspect.getsource(mq35)[:3500],
}}
tok = AutoTokenizer.from_pretrained(repo)
model = AutoModelForCausalLM.from_pretrained(repo, dtype=torch.bfloat16, device_map='cuda').eval()
msgs = [{{'role': 'user', 'content': {SHORT_PROMPT!r}}}]
try:
    rendered = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
except TypeError:
    rendered = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
p_ids = tok(rendered, return_tensors='pt').input_ids

gdn_cls = next((type(m) for m in model.modules() if type(m).__name__ == 'Qwen3_5GatedDeltaNet'), None)
gdn_fwd_src = inspect.getsource(gdn_cls.forward) if gdn_cls is not None else ''
gdn_init_src = inspect.getsource(gdn_cls.__init__) if gdn_cls is not None else ''

fast_syms = {{
    'causal_conv1d_fn': getattr(mq35, 'causal_conv1d_fn', None),
    'causal_conv1d_update': getattr(mq35, 'causal_conv1d_update', None),
    'chunk_gated_delta_rule': getattr(mq35, 'chunk_gated_delta_rule', None),
    'fused_recurrent_gated_delta_rule': getattr(mq35, 'fused_recurrent_gated_delta_rule', None),
}}
ref_syms = {{
    'causal_conv1d_fn': None,
    'causal_conv1d_update': None,
    'chunk_gated_delta_rule': getattr(mq35, 'torch_chunk_gated_delta_rule', None),
    'fused_recurrent_gated_delta_rule': getattr(mq35, 'torch_recurrent_gated_delta_rule', None),
}}
layer_info = [
    {{
        'chunk': getattr(getattr(m, 'chunk_gated_delta_rule', None), '__module__', None),
        'recur': getattr(getattr(m, 'recurrent_gated_delta_rule', None), '__module__', None),
        'conv_fn': getattr(getattr(m, 'causal_conv1d_fn', None), '__module__', None),
        'conv_upd': getattr(getattr(m, 'causal_conv1d_update', None), '__module__', None),
    }}
    for m in model.modules() if type(m).__name__ == 'Qwen3_5GatedDeltaNet'
]

# Notice why line 578 crashed earlier: check unmodified Transformers generate first, and test pure-torch ref vs fla+torch-conv1d.
unmod_err = None
unmod_metrics = None
unmod_tokens = None
try:
    rep_unmod = cuda_candidates.replay_plain(model, p_ids, max_new_tokens=64, stop_on_eos=False)
    unmod_metrics = {{'seconds': round(rep_unmod.seconds, 4), **rep_unmod.metrics}}
    unmod_tokens = rep_unmod.tokens.tolist()
except Exception as exc:
    unmod_err = f"{{type(exc).__name__}}: {{exc}}"

# Also inspect fla.modules.convolution or PyPI causal-conv1d wheel availability
fla_conv_info = {{}}
try:
    import fla
    fla_conv_info['fla_version'] = getattr(fla, '__version__', '')
    import fla.modules.convolution as fc
    fla_conv_info['fla_conv_attrs'] = [k for k in dir(fc) if 'conv' in k.lower()]
except Exception as exc:
    fla_conv_info['err'] = f"{{type(exc).__name__}}: {{exc}}"

py_env = {{
    'python': sys.version,
    'torch': torch.__version__,
    'cuda_ver': torch.version.cuda,
}}

# Inspect why line 578 hit None: is_fast_path_available checks flash_linear_attention or causal_conv1d!
orig_fast_flag = getattr(mq35, 'is_fast_path_available', None)
has_use_fast_param = 'is_fast_path_available' in gdn_fwd_src

import torch.nn.functional as F

def _torch_causal_conv1d_fn(x, weight, bias=None, activation=None, **_kw):
    # Matches causal_conv1d_fn shape (batch, dim, seqlen) with depthwise kernel (dim, width)
    dtype = x.dtype
    batch, dim, seqlen = x.shape
    w_t = weight.unsqueeze(1) if weight.ndim == 2 else weight
    k = w_t.shape[-1]
    padded = F.pad(x, (k - 1, 0))
    out_c = F.conv1d(padded, w_t, bias=bias, groups=dim)
    if activation in ('silu', 'swish'):
        out_c = F.silu(out_c)
    return out_c.to(dtype)

def _torch_causal_conv1d_update(x, conv_state, weight, bias=None, activation=None, **_kw):
    # Matches causal_conv1d_update for decode (batch, dim) or (batch, dim, seqlen)
    is_2d = (x.ndim == 2)
    x_seq = x.unsqueeze(-1) if is_2d else x
    dtype = x_seq.dtype
    seqlen = x_seq.shape[-1]
    state_len = conv_state.shape[-1]
    new_state = torch.cat([conv_state, x_seq], dim=-1)[:, :, -state_len:]
    conv_state.copy_(new_state)
    w_t = weight.unsqueeze(1) if weight.ndim == 2 else weight
    out_c = F.conv1d(new_state, w_t, bias=bias, groups=x_seq.shape[1])[:, :, -seqlen:]
    if activation in ('silu', 'swish'):
        out_c = F.silu(out_c)
    return (out_c.squeeze(-1) if is_2d else out_c).to(dtype)

def _apply_mode(m_root, mode_name: str):
    if mode_name == 'torch_ref':
        if hasattr(mq35, 'is_fast_path_available'):
            mq35.is_fast_path_available = False
        mq35.causal_conv1d_fn = None
        mq35.causal_conv1d_update = None
        mq35.chunk_gated_delta_rule = getattr(mq35, 'torch_chunk_gated_delta_rule', None)
        mq35.fused_recurrent_gated_delta_rule = getattr(mq35, 'torch_recurrent_gated_delta_rule', None)
        for mod in m_root.modules():
            if type(mod).__name__ == 'Qwen3_5GatedDeltaNet':
                mod.causal_conv1d_fn = None
                mod.causal_conv1d_update = None
                mod.chunk_gated_delta_rule = mq35.chunk_gated_delta_rule
                mod.recurrent_gated_delta_rule = mq35.fused_recurrent_gated_delta_rule
    elif mode_name == 'fla_plus_torch_conv':
        if hasattr(mq35, 'is_fast_path_available'):
            mq35.is_fast_path_available = True
        conv_fn = fast_syms['causal_conv1d_fn'] or getattr(mq35, 'torch_causal_conv1d_fallback', None) or _torch_causal_conv1d_fn
        conv_upd = fast_syms['causal_conv1d_update'] or getattr(mq35, 'torch_causal_conv1d_update', None) or _torch_causal_conv1d_update
        mq35.causal_conv1d_fn = conv_fn
        mq35.causal_conv1d_update = conv_upd
        mq35.chunk_gated_delta_rule = fast_syms['chunk_gated_delta_rule']
        mq35.fused_recurrent_gated_delta_rule = fast_syms['fused_recurrent_gated_delta_rule']
        for mod in m_root.modules():
            if type(mod).__name__ == 'Qwen3_5GatedDeltaNet':
                mod.causal_conv1d_fn = conv_fn
                mod.causal_conv1d_update = conv_upd
                mod.chunk_gated_delta_rule = fast_syms['chunk_gated_delta_rule']
                mod.recurrent_gated_delta_rule = fast_syms['fused_recurrent_gated_delta_rule']

# Measure pure torch reference baseline cleanly:
_apply_mode(model, 'torch_ref')
rep_ref = None
ref_err = None
try:
    rep_ref = cuda_candidates.replay_plain(model, p_ids, max_new_tokens=64, stop_on_eos=False)
except Exception as exc:
    ref_err = f"{{type(exc).__name__}}: {{exc}}"

# Paired Measurement() whole-request chooser run for FLA Triton GDN (+ torch conv fallback if causal_conv1d absent)
fla_res = {{}}
try:
    def _inst_fla(m):
        _apply_mode(m, 'fla_plus_torch_conv')
        return lambda: _apply_mode(m, 'torch_ref')
    arm = Candidate('gdn_fla_torchconv', 'flash-linear-attention + torch conv1d', 'fla:' + fla_conv_info.get('fla_version', ''), _inst_fla, hook_safe=True)
    _apply_mode(model, 'torch_ref')
    if rep_ref is not None and fast_syms['chunk_gated_delta_rule'] is not None:
        rep_fast1 = None
        u_tmp = arm.install(model)
        rep_fast1 = cuda_candidates.replay_plain(model, p_ids, max_new_tokens=64, stop_on_eos=False)
        rep_fast2 = cuda_candidates.replay_plain(model, p_ids, max_new_tokens=64, stop_on_eos=False)
        u_tmp()
        h_ok, h_info = cuda_candidates.verify_hooks_under_arm(model, arm, p_ids)
        mach = perf_machine.probe('cuda', Path(paths.SETTINGS_DIR) / 'machine-gdn.json')
        key = cuda_candidates.build_cuda_model_key(model, repo=repo, dtype='bfloat16', extra_workload=('gdn-fla-2',))
        case64 = cuda_candidates.build_plain_case(p_ids, max_new_tokens=64)
        fla_res = {{
            'cold': {{'seconds': round(rep_fast1.seconds, 4), **rep_fast1.metrics}},
            'warm': {{'seconds': round(rep_fast2.seconds, 4), **rep_fast2.metrics}},
            'greedy_exact_64': (rep_ref.tokens.tolist() == rep_fast2.tokens.tolist()),
            'exact_prefix_64': next((i for i, (a, b) in enumerate(zip(rep_ref.tokens.tolist(), rep_fast2.tokens.tolist())) if a != b), 64),
            'hooks_verified': {{'ok': h_ok, **h_info}},
            'chooser': choose(model, key, [arm], [case64], repeats=12, machine=mach, measurement=Measurement(budget_s=120.0)),
        }}
except Exception as exc:
    fla_res['error'] = f"{{type(exc).__name__}}: {{exc}}"

out = {{
    'mq35_imports': mq35_imports,
    'orig_fast_flag': repr(orig_fast_flag),
    'has_use_fast_param': has_use_fast_param,
    'gdn_init_src': gdn_init_src,
    'gdn_fwd_src': gdn_fwd_src,
    'layer_count': len(layer_info),
    'layer0_initial': layer_info[0] if layer_info else None,
    'unmodified_load_replay': unmod_metrics,
    'unmodified_load_error': unmod_err,
    'unmodified_tokens_head': unmod_tokens[:16] if unmod_tokens else None,
    'torch_ref_replay': ({{'seconds': round(rep_ref.seconds, 4), **rep_ref.metrics, 'tokens_head': rep_ref.tokens.tolist()[:16]}} if rep_ref is not None else ref_err),
    'fla_res': fla_res,
    'fla_conv_info': fla_conv_info,
    'py_env': py_env,
}}
print('__GDN_JSON__' + json.dumps(out), flush=True)
"""
    proc = subprocess.run([sys.executable, "-c", sub_code], capture_output=True, text=True, timeout=420)
    raw = proc.stdout + "\n" + proc.stderr
    for line in raw.splitlines():
        if line.startswith("__GDN_JSON__"):
            out["benchmark"] = json.loads(line[len("__GDN_JSON__"):])
            return out
    out["benchmark"] = {"status": "error", "returncode": proc.returncode, "tail": raw[-2500:]}
    return out


def run_item4_session3(dry_run: bool) -> dict:
    """Clean Item 4 measurement:
    1. Inspect Transformers' exact GatedDeltaNet + import checks before installing `flash-linear-attention`.
    2. Measure pure Built-in (`torch_chunk/recurrent` + torch conv1d) before any extra install.
    3. Install `flash-linear-attention` (only binary wheel on PyPI) and compare:
       - Why unmodified `Qwen3.5-0.8B` behaved differently after installing `fla`
       - Paired whole-request `Measurement()` arm: `fla` (`chunk_gated_delta_rule` +
         `fused_recurrent_gated_delta_rule` + `fla` fast conv or working torch conv1d) vs exact Built-in ref.
    """
    if dry_run:
        return {"status": "dry_ok"}

    from bistro_local import remote_env
    import transformers.models.qwen3_5.modeling_qwen3_5 as mq35
    from transformers.utils import import_utils

    out: dict = {
        "repo": "Qwen/Qwen3.5-0.8B",
        "is_fla_src": __import__("inspect").getsource(import_utils.is_flash_linear_attention_available),
        "is_conv1d_src": __import__("inspect").getsource(import_utils.is_causal_conv1d_available),
        "mq35_full_path": mq35.__file__,
        "mq35_chunk_section": "\n".join(Path(mq35.__file__).read_text().splitlines()[420:670]),
    }

    # Fresh child BEFORE installing flash-linear-attention -> true Built-in baseline
    code_before = f"""
import json, sys, torch
for p in ({str(ROOT / 'local_mlx')!r}, {str(ROOT)!r}):
    if p not in sys.path: sys.path.insert(0, p)
import transformers.models.qwen3_5.modeling_qwen3_5 as mq35
from transformers import AutoModelForCausalLM, AutoTokenizer
from bistro_local import cuda_candidates
repo = 'Qwen/Qwen3.5-0.8B'
tok = AutoTokenizer.from_pretrained(repo)
model = AutoModelForCausalLM.from_pretrained(repo, dtype=torch.bfloat16, device_map='cuda').eval()
msgs = [{{'role': 'user', 'content': {SHORT_PROMPT!r}}}]
try:
    rendered = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
except TypeError:
    rendered = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
p_ids = tok(rendered, return_tensors='pt').input_ids
r1 = cuda_candidates.replay_plain(model, p_ids, max_new_tokens=64, stop_on_eos=False)
r2 = cuda_candidates.replay_plain(model, p_ids, max_new_tokens=64, stop_on_eos=False)
print('__GDN3_PRE__' + json.dumps({{
    'first': {{'seconds': round(r1.seconds, 4), **r1.metrics}},
    'steady': {{'seconds': round(r2.seconds, 4), **r2.metrics}},
    'tokens': r2.tokens.tolist(),
    'outputs_shape': list(r2.outputs.shape),
}}), flush=True)
torch.save({{'outputs': r2.outputs.cpu(), 'tokens': r2.tokens.cpu(), 'p_ids': p_ids.cpu()}}, '/content/gdn_before_ref.pt')
"""
    p_pre = subprocess.run([sys.executable, "-c", code_before], capture_output=True, text=True, timeout=240)
    for line in (p_pre.stdout + "\n" + p_pre.stderr).splitlines():
        if line.startswith("__GDN3_PRE__"):
            out["before_install"] = json.loads(line[len("__GDN3_PRE__"):])
            break
    else:
        out["before_install"] = {"err": (p_pre.stdout + p_pre.stderr)[-1500:]}

    # Install flash-linear-attention (--only-binary=:all:)
    t0 = time.perf_counter()
    remote_env.install({"flash-linear-attention": None}, report=lambda m: print(f"[GDN3] {m}", flush=True))
    out["fla_install_s"] = round(time.perf_counter() - t0, 3)

    # Fresh child AFTER installing flash-linear-attention
    code_after = f"""
import inspect, json, sys, time, torch
for p in ({str(ROOT / 'local_mlx')!r}, {str(ROOT)!r}):
    if p not in sys.path: sys.path.insert(0, p)
import transformers.models.qwen3_5.modeling_qwen3_5 as mq35
from transformers.utils import import_utils
from transformers import AutoModelForCausalLM, AutoTokenizer
from bistro_local import cuda_candidates, paths
from bistro_local.kernel_chooser import Candidate, choose
from bistro_local.perf import machine as perf_machine
from bistro_local.perf.measurement import Measurement
from bistro_local.tuner import STANDARD, admit, compare_outputs

before = torch.load('/content/gdn_before_ref.pt', weights_only=False)
p_ids = before['p_ids']
ref_out = before['outputs']
ref_toks = before['tokens'].tolist()

repo = 'Qwen/Qwen3.5-0.8B'
tok = AutoTokenizer.from_pretrained(repo)
model = AutoModelForCausalLM.from_pretrained(repo, dtype=torch.bfloat16, device_map='cuda').eval()

# Inspect what functions Transformers bound when flash-linear-attention is installed without causal-conv1d!
syms = {{
    'is_fla': bool(import_utils.is_flash_linear_attention_available()),
    'is_conv1d': bool(import_utils.is_causal_conv1d_available()),
    'causal_conv1d_fn': repr(getattr(mq35, 'causal_conv1d_fn', None)),
    'causal_conv1d_update': repr(getattr(mq35, 'causal_conv1d_update', None)),
    'torch_chunk_gated_delta_rule': repr(getattr(mq35, 'torch_chunk_gated_delta_rule', None)),
    'torch_recurrent_gated_delta_rule': repr(getattr(mq35, 'torch_recurrent_gated_delta_rule', None)),
    'chunk_mod': getattr(getattr(mq35, 'torch_chunk_gated_delta_rule', None), '__module__', None),
    'recur_mod': getattr(getattr(mq35, 'torch_recurrent_gated_delta_rule', None), '__module__', None),
}}

# 1. Measure unmodified Transformers with fla==0.6.0 installed (notice earlier it took 44s cold + diverged at token 1!)
r_unmod_1 = cuda_candidates.replay_plain(model, p_ids, max_new_tokens=64, stop_on_eos=False)
r_unmod_2 = cuda_candidates.replay_plain(model, p_ids, max_new_tokens=64, stop_on_eos=False)
obs_unmod = compare_outputs(ref_out, r_unmod_2.outputs)
ok_unmod, reason_unmod = admit(obs_unmod, STANDARD)

# 2. Check the TRUE pure-torch baseline functions vs fla explicit functions inside fla.ops.gated_delta_rule
from fla.ops.gated_delta_rule import chunk_gated_delta_rule as fla_chunk_gdr
from fla.ops.gated_delta_rule import fused_recurrent_gated_delta_rule as fla_recur_gdr

# Find underlying unwrapped torch ref in mq35 (since @use_kernel_func_from_hub_with_fallback wraps or checks FLA):
t_chunk_wrap = mq35.torch_chunk_gated_delta_rule
t_recur_wrap = mq35.torch_recurrent_gated_delta_rule
t_chunk_orig = getattr(t_chunk_wrap, '__wrapped__', None)
t_recur_orig = getattr(t_recur_wrap, '__wrapped__', None)
if t_chunk_orig is None and hasattr(t_chunk_wrap, 'keywords'):
    t_chunk_orig = t_chunk_wrap.keywords.get('fallback')

out = {{
    'syms_after_fla': syms,
    't_chunk_wrap_attrs': {{k: repr(getattr(t_chunk_wrap, k, None)) for k in ('__name__', '__module__', '__wrapped__', 'func', 'keywords')}},
    't_chunk_src': inspect.getsource(t_chunk_orig or t_chunk_wrap)[:1500],
    't_chunk_orig': repr(t_chunk_orig),
    't_recur_orig': repr(t_recur_orig),
    'unmodified_with_fla': {{
        'first': {{'seconds': round(r_unmod_1.seconds, 4), **r_unmod_1.metrics}},
        'steady': {{'seconds': round(r_unmod_2.seconds, 4), **r_unmod_2.metrics}},
        'tokens': r_unmod_2.tokens.tolist(),
        'greedy_exact_vs_before': (ref_toks == r_unmod_2.tokens.tolist()),
        'exact_prefix': next((i for i, (a, b) in enumerate(zip(ref_toks, r_unmod_2.tokens.tolist())) if a != b), 64),
        'tuner_ok': ok_unmod,
        'tuner_ratio': round(obs_unmod.ratio, 4) if obs_unmod.ratio is not None else None,
        'tuner_reason': reason_unmod,
    }},
}}

# Test in-process paired Measurement() comparing pure-torch fallback vs FLA Triton ops if __wrapped__ exists:
if t_chunk_orig is not None and t_recur_orig is not None:
    def _set_gdn(fast: bool):
        mq35.torch_chunk_gated_delta_rule = t_chunk_wrap if fast else t_chunk_orig
        mq35.torch_recurrent_gated_delta_rule = t_recur_wrap if fast else t_recur_orig

    _set_gdn(False)
    r_pure = cuda_candidates.replay_plain(model, p_ids, max_new_tokens=64, stop_on_eos=False)

    def _install(m):
        _set_gdn(True)
        return lambda: _set_gdn(False)

    arm = Candidate('fla_only', 'flash-linear-attention (0.6.0, no causal-conv1d)', '0.6.0', _install, hook_safe=True)
    mach = perf_machine.probe('cuda', Path(paths.SETTINGS_DIR) / 'machine-gdn3.json')
    key = cuda_candidates.build_cuda_model_key(model, repo=repo, dtype='bfloat16', extra_workload=('gdn3-paired',))
    case64 = cuda_candidates.build_plain_case(p_ids, max_new_tokens=64)
    ch = choose(model, key, [arm], [case64], repeats=12, machine=mach, measurement=Measurement(budget_s=120.0))
    out['paired_torch_vs_fla'] = {{
        'pure_unwrapped_steady': {{'seconds': round(r_pure.seconds, 4), **r_pure.metrics}},
        'pure_unwrapped_exact_vs_before': (r_pure.tokens.tolist() == ref_toks),
        'chooser': ch,
    }}
print('__GDN3_POST__' + json.dumps(out), flush=True)
"""
    p_post = subprocess.run([sys.executable, "-c", code_after], capture_output=True, text=True, timeout=360)
    for line in (p_post.stdout + "\n" + p_post.stderr).splitlines():
        if line.startswith("__GDN3_POST__"):
            out["after_install"] = json.loads(line[len("__GDN3_POST__"):])
            break
    else:
        out["after_install"] = {"err": (p_post.stdout + p_post.stderr)[-2500:]}
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--phase", choices=("session1", "session2", "session3"), default="session1")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--out", type=Path, default=None)
    args, _ = ap.parse_known_args()

    _bootstrap_paths(args.dry_run)
    cache_root = Path("/tmp/bistro-h2-caches") if args.dry_run else CACHE_ROOT
    t0 = time.perf_counter()
    report: dict = {"phase": args.phase, "mode": "cpu-dry-run" if args.dry_run else "cuda-l4"}

    default_out = (
        Path(f"/tmp/bistro-h2-{args.phase}-dry.json")
        if args.dry_run
        else Path(f"/content/h2_{args.phase}_report.json")
    )
    out = args.out or default_out

    def _save():
        report["elapsed_seconds"] = round(time.perf_counter() - t0, 2)
        out.write_text(json.dumps(report, indent=2))

    if args.phase == "session3":
        try:
            report["item4_session3"] = run_item4_session3(args.dry_run)
        except Exception as exc:
            report["item4_session3"] = {"status": "error", "error": f"{type(exc).__name__}: {exc}"}
        _save()
        print(f"[H2] Done {args.phase} in {report['elapsed_seconds']}s -> {out}", flush=True)
        return 0

    if args.phase == "session1":
        if not args.dry_run and cache_root.exists():
            import shutil
            shutil.rmtree(cache_root)
        cache_root.mkdir(parents=True, exist_ok=True)
        print("[H2-S1] 1/3 DFlash2 BF16 tie proof...", flush=True)
        try:
            report["item3_dflash2_tie"] = run_item3_dflash2_proof(args.dry_run)
        except Exception as exc:
            report["item3_dflash2_tie"] = {"status": "error", "error": f"{type(exc).__name__}: {exc}"}
        _save()
        print("[H2-S1] 2/3 Cold compile_static & compile_default + cache export...", flush=True)
        c_static = _compile_worker_subprocess("default", True, cache_root, args.dry_run, "cold_compile_static")
        c_default = _compile_worker_subprocess("default", False, cache_root, args.dry_run, "cold_compile_default")
        # Record combined isolated cache bytes AND check default system cache dirs too
        tar_bytes = 0
        if not args.dry_run:
            with tarfile.open(CACHE_TAR, "w:gz") as tf:
                for sub in ("inductor", "triton"):
                    p = cache_root / sub
                    if p.exists():
                        tf.add(p, arcname=sub)
            tar_bytes = CACHE_TAR.stat().st_size if CACHE_TAR.is_file() else 0
        report["item5_cold"] = {
            "compile_static": c_static,
            "compile_default": c_default,
            "isolated_total_after": {
                "inductor": dir_stats(cache_root / "inductor"),
                "triton": dir_stats(cache_root / "triton"),
                "tar_gz_bytes": tar_bytes,
                "default_tmp_inductor": dir_stats(Path(f"/tmp/torchinductor_{os.environ.get('USER', 'root')}")),
                "default_home_triton": dir_stats(Path.home() / ".triton" / "cache"),
            },
        }
        _save()
        print("[H2-S1] 3/3 Gated DeltaNet Qwen3.5-0.8B benchmark...", flush=True)
        try:
            report["item4_gdn"] = run_item4_deltanet_benchmark(args.dry_run)
        except Exception as exc:
            report["item4_gdn"] = {"status": "error", "error": f"{type(exc).__name__}: {exc}"}
        _save()
    else:
        if not args.dry_run:
            if not CACHE_TAR.is_file():
                raise FileNotFoundError(f"Expected uploaded compile cache archive at {CACHE_TAR}")
            if cache_root.exists():
                import shutil
                shutil.rmtree(cache_root)
            cache_root.mkdir(parents=True, exist_ok=True)
            with tarfile.open(CACHE_TAR, "r:gz") as tf:
                tf.extractall(cache_root, filter="data")
        else:
            cache_root.mkdir(parents=True, exist_ok=True)
        pre_stats = {
            "inductor": dir_stats(cache_root / "inductor"),
            "triton": dir_stats(cache_root / "triton"),
            "tar_gz_bytes": CACHE_TAR.stat().st_size if (not args.dry_run and CACHE_TAR.is_file()) else 0,
        }
        print("[H2-S2] Warm-cache compile_static & compile_default on fresh VM...", flush=True)
        w_static = _compile_worker_subprocess("default", True, cache_root, args.dry_run, "warm_compile_static")
        w_default = _compile_worker_subprocess("default", False, cache_root, args.dry_run, "warm_compile_default")
        report["item5_warm"] = {
            "uploaded_cache": pre_stats,
            "compile_static": w_static,
            "compile_default": w_default,
            "final_cache": {
                "inductor": dir_stats(cache_root / "inductor"),
                "triton": dir_stats(cache_root / "triton"),
            },
        }
        _save()
        print("[H2-S2] Item 4 GDN follow-up (modeling_qwen3_5 & fla-only vs torch ref)...", flush=True)
        try:
            report["item4_gdn_followup"] = run_item4_deltanet_benchmark(args.dry_run)
        except Exception as exc:
            report["item4_gdn_followup"] = {"status": "error", "error": f"{type(exc).__name__}: {exc}"}
        _save()

    print(f"[H2] Done {args.phase} in {report['elapsed_seconds']}s -> {out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
