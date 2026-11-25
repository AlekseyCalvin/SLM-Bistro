#!/usr/bin/env python3
"""Paired whole-model trials for published Metal candidates and their real entry points."""
from __future__ import annotations

import argparse
import fcntl
import json
import sys
import time
import traceback
from collections import defaultdict
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

from sol_k2_published import _setup, _write


NEW = 16
PROMPTS = (
    "Explain why the sky appears blue during the day.",
    "How might a translator preserve meter without changing the sense of the poem? ",
)


def _scan_reference64(q, k, v, g, beta, initial):
    """Independent CPU FP64 recurrence for the exact captured operator inputs."""
    import torch

    q, k, v, g, beta = (value.detach().cpu().double() for value in (q, k, v, g, beta))
    batch, rows, heads, width = v.shape
    group = heads // q.shape[2]
    scale = q.shape[-1] ** -.5
    q = q * torch.rsqrt(q.square().sum(-1, keepdim=True) + 1e-6) * scale
    k = k * torch.rsqrt(k.square().sum(-1, keepdim=True) + 1e-6)
    q, k = (value.repeat_interleave(group, dim=2) for value in (q, k))
    shape = (batch, heads, k.shape[-1], width)
    state = torch.zeros(shape, dtype=torch.float64) if initial is None else initial.detach().cpu().double()
    outputs = []
    for i in range(rows):
        key, target = k[:, i], v[:, i]
        state = state * g[:, i, :, None, None].exp()
        error = (target - (state * key[..., None]).sum(-2)) * beta[:, i, :, None]
        state = state + key[..., None] * error[..., None, :]
        outputs.append((state * q[:, i, :, :, None]).sum(-2))
    return torch.stack(outputs, dim=1), state


def _error64(expected, actual):
    delta = actual.detach().cpu().to(expected.dtype) - expected
    return {"rmse": float(delta.square().mean().sqrt()), "max_abs": float(delta.abs().max())}


def _affine_experts(parameter, group=64):
    """Prepare W4 banks and the dense reference from exactly the stored scales and codes."""
    import torch

    if parameter.ndim != 3 or parameter.shape[-1] % group:
        raise ValueError("Expert matrices must be [experts, rows, group-aligned input width]")
    fp = parameter.detach().float().unflatten(-1, (-1, group))
    minimum, maximum = fp.amin(-1), fp.amax(-1)
    scale = ((maximum - minimum) / 15).clamp_min(torch.finfo(parameter.dtype).tiny).to(parameter.dtype)
    bias = minimum.to(parameter.dtype)
    codes = ((fp - bias.float()[..., None]) / scale.float()[..., None]).round().clamp_(0, 15).int()
    reconstructed = (codes.float() * scale.float()[..., None] + bias.float()[..., None]).flatten(-2)
    shifts = torch.arange(0, 32, 4, dtype=torch.int32)
    bank = (codes.flatten(-2).unflatten(-1, (-1, 8)) << shifts).sum(-1, dtype=torch.int32)
    with torch.no_grad():
        parameter.copy_(reconstructed)
    return bank.contiguous(), scale.contiguous(), bias.contiguous()


def _expert_reference64(hidden, banks, indices, weights, *, round_weights=False):
    """SwiGLU on the selected affine codes and the identical routed activations."""
    import torch
    from torch.nn import functional as F

    def expand(bank, scale, bias):
        select = indices.reshape(-1).long()
        bank, scale, bias = (tensor.index_select(0, select).detach().cpu() for tensor in (bank, scale, bias))
        shifts = torch.arange(0, 32, 4)
        codes = ((bank[..., None] >> shifts) & 15).flatten(-2).unflatten(-1, (-1, 64))
        dense = (codes.double() * scale.double()[..., None] + bias.double()[..., None]).flatten(-2)
        return dense.to(hidden.dtype).double() if round_weights else dense

    up, down = expand(*banks[:3]), expand(*banks[3:])
    x = hidden.detach().cpu().double().T
    gate, value = (up @ x).chunk(2, dim=1)
    projected = (down @ (F.silu(gate) * value)).squeeze(-1)
    return (projected * weights.detach().cpu().double().reshape(-1, 1)).sum(dim=0, keepdim=True)


def _kernel(repo, snapshots):
    import kernels
    import torch

    release = torch.__version__.split("+")[0]
    matches = [r for r in snapshots if r["repo"] == repo and r["ref"] == "main"
               and (r["torch"] == release or r["variant"] == "torch-metal")]
    if not matches:
        raise ValueError(f"No published build on this runtime for {repo}")
    row = matches[0]
    directory = Path(row["snapshot"])
    mod = kernels.get_local_kernel(directory, backend="metal")
    origin = Path(mod.__file__)
    if not origin.is_relative_to(directory / "build" / row["variant"]):
        raise ValueError(f"Unexpected artifact loaded for {repo}: {origin}")
    return mod, row["revision"]


def _trials(root, suite, model_path, draft_path, *, device="mps", budget=300., diagnose=False,
            diagnose_moe=False):
    import bistro
    bistro.prepare_torchvision()
    import torch
    import torch.nn.functional as F
    from transformers import (AutoModelForCausalLM, AutoTokenizer, LlamaConfig, LlamaForCausalLM,
                              OlmoeConfig, OlmoeForCausalLM)
    from bistro_local.kernel_chooser import Candidate, Case, ModelKey, Replay, choose
    from bistro_local.perf import machine, workload
    from bistro_local.perf.measurement import Measurement

    if device == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("Native MPS device required")
    sync = torch.mps.synchronize if device == "mps" else lambda: None
    torch.manual_seed(671)
    snapshots = json.loads((root / "k2/published/published-inventory.json").read_text())
    settings = root / "k2" / "settings"
    settings.mkdir(parents=True, exist_ok=True)
    facts = machine.load(device, settings)
    dtype = torch.bfloat16 if suite == "moe-real" else torch.float16
    precision = str(dtype).split(".")[-1]
    counters = {}
    loads = {}
    scan_audit = {}
    audit_window = "generation"
    target_offset = None
    fixed_trajectory = None
    moe_audit = []
    audit_step = None
    forward_index = -1
    fixture = suite in ("router", "moe", "qsa")
    packed = {}
    packing = None
    if suite == "qsa":
        # The QSA experiment has a named sparse block schedule. Existing
        # catalogue checkpoints do not request that schedule.
        cfg = LlamaConfig(vocab_size=1024, hidden_size=1024, intermediate_size=1792, num_hidden_layers=2,
                          num_attention_heads=8, num_key_value_heads=2, max_position_embeddings=2048)
        cfg._attn_implementation = "sdpa"
        model = LlamaForCausalLM(cfg)
    elif fixture:
        # Catalog OLMoE geometry, intentionally small depth and vocabulary.
        cfg = OlmoeConfig(vocab_size=1024, hidden_size=896, intermediate_size=256,
                          num_hidden_layers=1, num_attention_heads=14, num_key_value_heads=2,
                          num_experts=64, num_experts_per_tok=8, norm_topk_prob=True, eos_token_id=2)
        model = OlmoeForCausalLM(cfg)
        if suite == "moe":
            expert = model.model.layers[0].mlp.experts
            banks = []
            for parameter in (expert.gate_up_proj, expert.down_proj):
                codes = torch.randint(0, 16, parameter.shape, dtype=torch.int32)
                shifts = torch.arange(0, 32, 4, dtype=torch.int32)
                bank = (codes.unflatten(-1, (-1, 8)) << shifts).sum(-1, dtype=torch.int32)
                shape = (*bank.shape[:-1], parameter.shape[-1] // 64)
                scale = torch.full(shape, 1 / 128, dtype=dtype)
                bias = torch.full(shape, -1 / 16, dtype=dtype)
                with torch.no_grad():
                    parameter.copy_((codes - 8).float() / 128)
                banks += [tensor.to(device) for tensor in (bank, scale, bias)]
            packed[expert] = banks
    else:
        if model_path is None:
            raise ValueError("Pass the local checkpoint directory with --model")
        tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
        model = AutoModelForCausalLM.from_pretrained(model_path, local_files_only=True, dtype=dtype,
                                                     attn_implementation="sdpa")
        if suite == "moe-real":
            from transformers.models.granitemoe.modeling_granitemoe import GraniteMoeExperts

            if model.config.hidden_act != "silu" or model.config.num_experts_per_tok > 16:
                raise ValueError("Granite checkpoint does not support the published routed SwiGLU layout")
            started = time.perf_counter()
            for expert in model.modules():
                if isinstance(expert, GraniteMoeExperts):
                    banks = [*(_affine_experts(expert.gate_up_proj)), *(_affine_experts(expert.down_proj))]
                    packed[expert] = [bank.to(device) for bank in banks]
            if len(packed) != model.config.num_hidden_layers:
                raise ValueError("Each Granite layer must expose packed-compatible expert matrices")
            sync()
            packing = {"source": "Same affine group-64 weights expanded into BF16 for the built-in oracle",
                       "seconds": time.perf_counter() - started, "layers": len(packed),
                       "packed_bytes": sum(bank.nbytes for banks in packed.values() for bank in banks)}
    model = model.to(device, dtype=dtype).eval()

    def get(repo):
        start = time.perf_counter()
        package, revision = _kernel(repo, snapshots)
        loads[repo] = {"seconds": time.perf_counter() - start, "revision": revision,
                       "origin": getattr(package, "__file__", None)}
        return package, revision

    def arm(name, revision, install):
        def apply(model):
            stack = ExitStack()
            try:
                install(stack, model)
            except BaseException:
                stack.close()
                raise
            return stack.close

        return Candidate(name, name, revision, apply, hook_safe=True)

    def gdn_scan(stack, _):
        from transformers.models.qwen3_5 import modeling_qwen3_5 as qwen

        original = qwen.torch_chunk_gated_delta_rule

        def scan(q, k, v, g, beta, chunk_size=64, initial_state=None, output_final_state=False,
                 use_qk_l2norm_in_kernel=False, **kwargs):
            common = q.device.type == device and q.shape[-1] == v.shape[-1] == 128
            if not common or not use_qk_l2norm_in_kernel or kwargs.get("cu_seqlens") is not None:
                return original(q, k, v, g, beta, chunk_size, initial_state, output_final_state,
                                use_qk_l2norm_in_kernel, **kwargs)
            counters["scan"] = counters.get("scan", 0) + 1
            if initial_state is None:
                state = torch.zeros(q.shape[0], v.shape[2], 128, 128, device=q.device, dtype=torch.float32)
            else:
                # The verification schedule can reuse the input state after
                # a rejected proposal. The published scan updates in place.
                state = initial_state.float().contiguous().clone()
            qn, kn, kq = scan_pkg.prep_qk(q, k)
            out = scan_pkg.scan(qn, kn, kq, v, g, beta, state).to(q.dtype)
            signature = (audit_window, q.shape[1], initial_state is not None)
            if diagnose and suite == "gdn-block" and signature not in scan_audit:
                initial = initial_state.clone() if initial_state is not None else None
                reference, original_state = original(q, k, v, g, beta, chunk_size, initial,
                                                     True, use_qk_l2norm_in_kernel, **kwargs)
                oracle, oracle_state = _scan_reference64(q, k, v, g, beta, initial_state)
                scan_audit[signature] = {
                    "window": audit_window, "rows": q.shape[1], "shape": list(q.shape),
                    "chunk_size": chunk_size, "continued": initial_state is not None,
                    "cache_offset": target_offset,
                    "state_dtype": str(initial_state.dtype) if initial_state is not None else None,
                    "torch": {"output": _error64(oracle, reference), "state": _error64(oracle_state, original_state)},
                    "scan": {"output": _error64(oracle, out), "state": _error64(oracle_state, state)},
                }
            return out, state if output_final_state else None

        stack.enter_context(patch.object(qwen, "torch_chunk_gated_delta_rule", scan))

    def gdn_decode(stack, target):
        from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5GatedDeltaNet

        for layer in target.modules():
            if not isinstance(layer, Qwen3_5GatedDeltaNet):
                continue

            def wrap(module, original):
                def forward(hidden_states, cache_params=None, attention_mask=None, **kwargs):
                    if step_pkg.supports(module, hidden_states, cache_params, attention_mask):
                        counters["decode"] = counters.get("decode", 0) + 1
                        return step_pkg.gated_delta_net_step(module, hidden_states, cache_params)
                    return original(hidden_states, cache_params=cache_params, attention_mask=attention_mask, **kwargs)
                return forward

            stack.enter_context(patch.object(layer, "forward", wrap(layer, layer.forward)))

    def attention_patch(stack, _, candidate=True):
        from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

        registry = ALL_ATTENTION_FUNCTIONS._global_mapping
        original = registry["sdpa"]

        def forward(module, q, k, v, mask, dropout=0., scaling=None, **kwargs):
            rows, length = q.shape[2], k.shape[2]
            if suite == "flash" and candidate and q.shape[0] == 1 and rows == length and rows > 1 and (
                    mask is None and dropout == 0 and module.is_causal and q.shape[-1] in (64, 128)):
                counters["flash"] = counters.get("flash", 0) + 1
                offsets = torch.tensor((0, rows), dtype=torch.int32, device=q.device)
                packed = [t[0].transpose(0, 1).contiguous() for t in (q, k, v)]
                return flash_pkg.flash_attn_varlen_func(*packed, offsets, offsets, rows, rows,
                                                        softmax_scale=scaling, causal=True)[None], None
            if suite == "qsa" and q.shape[0] == 1 and rows == 1 and length >= 1024 and q.shape[-1] == 128:
                # Both arms implement the same selected-block semantics in this fixture.
                # Dense, unrestricted attention is not a correctness or timing reference.
                ratio, tail = 32, length - 64
                blocks = torch.tensor([1, 6, 12], device=q.device, dtype=torch.long)
                if candidate:
                    counters["qsa"] = counters.get("qsa", 0) + 1
                    result = qsa_pkg.attention(q, k, v, blocks, ratio, tail, scaling or q.shape[-1] ** -.5)
                else:
                    selected = torch.cat(((blocks[:, None] * ratio + torch.arange(ratio, device=q.device)).flatten(),
                                          torch.arange(tail, length, device=q.device)))
                    keys, values = (t.index_select(2, selected).repeat_interleave(q.shape[1] // k.shape[1], dim=1)
                                    for t in (k, v))
                    result = F.scaled_dot_product_attention(q, keys, values, scale=scaling)
                return result.transpose(1, 2).contiguous(), None
            return original(module, q, k, v, mask, dropout=dropout, scaling=scaling, **kwargs)

        stack.enter_context(patch.dict(registry, {"sdpa": forward}))

    def router_patch(stack, target):
        gate = target.model.layers[0].mlp.gate

        def forward(hidden):
            logits = F.linear(hidden.reshape(-1, gate.hidden_dim), gate.weight)
            values, indices = top_pkg.top_k(logits.float().contiguous(), gate.top_k, True)
            counters["topk"] = counters.get("topk", 0) + 1
            return logits, values.to(logits.dtype), indices.long()

        stack.enter_context(patch.object(gate, "forward", forward))

    def experts_patch(stack, target):
        def wrap(layer_number, original, banks):
            def forward(hidden, indices, weights):
                if hidden.shape[0] != 1:
                    return original(hidden, indices, weights)
                counters["moe"] = counters.get("moe", 0) + 1
                output = moe_pkg.experts_decode(hidden.contiguous(), *banks, indices.reshape(-1).int().contiguous(),
                                                weights.reshape(-1).float().contiguous(), 64)
                if forward_index == audit_step:
                    builtin = original(hidden, indices, weights)
                    exact = _expert_reference64(hidden, banks, indices, weights)
                    expanded = _expert_reference64(hidden, banks, indices, weights, round_weights=True)
                    moe_audit.append({"layer": layer_number, "route_ids": indices.reshape(-1).tolist(),
                                      "exact_w4_fp64": {"builtin": _error64(exact, builtin),
                                                       "metal": _error64(exact, output)},
                                      "bf16_weights_fp64": {"builtin": _error64(expanded, builtin),
                                                           "metal": _error64(expanded, output)}})
                return output
            return forward

        for number, (experts, banks) in enumerate(packed.items()):
            stack.enter_context(patch.object(experts, "forward", wrap(number, experts.forward, banks)))

    if suite.startswith("gdn"):
        scan_pkg, scan_rev = get("tarekziade/gdn-scan-metal")
        arms = [arm("scan", scan_rev, gdn_scan)]
        if suite == "gdn":
            step_pkg, step_rev = get("tarekziade/gated-delta-net-decode-metal")
            arms.append(arm("decode", step_rev, gdn_decode))
    elif suite == "flash":
        flash_pkg, rev = get("kernels-community/metal-flash-sdpa")
        arms = [arm("flash", rev, attention_patch)]
    elif suite == "qsa":
        qsa_pkg, rev = get("tarekziade/qsa-decode-metal")
        arms = [arm("qsa", rev, attention_patch)]
    elif suite == "router":
        top_pkg, rev = get("marcsun13/topk")
        arms = [arm("topk", rev, router_patch)]
    else:
        moe_pkg, rev = get("ArthurZ/metal-moe-decode")
        arms = [arm("moe", rev, experts_patch)]

    drafter = None
    prompts = PROMPTS
    if suite == "gdn-block":
        from bistro import speculative
        from mps_block_drafter_check import Collect, PROMPTS as draft_prompts

        if draft_path is None:
            raise ValueError("Pass the local DSpark snapshot using --draft")
        prompts = draft_prompts
        files = {p.name: str(p) for p in draft_path.iterdir() if p.is_file()}
        with patch("huggingface_hub.list_repo_files", return_value=list(files)), patch(
            "huggingface_hub.hf_hub_download", side_effect=lambda _, name, **kw: files[name]
        ):
            drafter = speculative.BlockDrafter("satgeze/Qwen3.5-0.8B-DSpark::v03", model, None)

    def replay(target, ids, *, use_draft=None):
        counters.clear()
        routes = []
        if suite == "router":
            gate = target.model.layers[0].mlp.gate
            hook = gate.register_forward_hook(lambda _, inputs, output: routes.append(output[2]))
        else:
            hook = None
        try:
            return run_request(target, ids, use_draft, routes)
        finally:
            if hook:
                hook.remove()

    def run_request(target, ids, use_draft, routes):
        nonlocal audit_window, fixed_trajectory
        audit_window = "generation"
        sync()
        start = time.perf_counter()
        with torch.inference_mode():
            mask = torch.ones_like(ids)
            if use_draft is not None:
                sink, stats = Collect(), speculative.SpecStats()
                speculative.block_generate(target, use_draft, {"input_ids": ids, "attention_mask": mask,
                                           "max_new_tokens": NEW, "min_new_tokens": NEW, "streamer": sink}, stats)
                sync()
                elapsed = time.perf_counter() - start
                tokens = torch.tensor([sink.rows], dtype=torch.long)
                seen = dict(counters)
                # A fixed, untimed trajectory supplies comparable logits
                # even when the proposed blocks and acceptances differ.
                full = torch.cat((ids, tokens.to(ids.device)), dim=-1)
                audit_window = "fixed-logit-oracle"
                fixed_trajectory = full
                out = target(full, use_cache=False, attention_mask=torch.ones_like(full), logits_to_keep=1)
                phase, attrs = "verify", dict(target_passes=stats.passes, draft_passes=stats.steps)
                metrics = dict(accepted=stats.accepted, drafted=stats.drafted)
            else:
                out = target.generate(input_ids=ids, attention_mask=mask, max_new_tokens=NEW,
                                      min_new_tokens=NEW, do_sample=False, return_dict_in_generate=True,
                                      output_logits=True, pad_token_id=0)
                sync()
                elapsed = time.perf_counter() - start
                tokens = out.sequences[:, ids.shape[-1]:]
                seen = dict(counters)
                phase, attrs, metrics = "decode", {"target_passes": NEW}, {}
            logits = out.logits if use_draft is not None else torch.stack(out.logits).to(dtype)
            outputs = {"logits": logits}
            if routes:
                outputs["expert_ids"] = torch.cat(routes)
        return Replay(outputs, tokens, elapsed, tokens.numel(), dict(metrics, hits=seen),
                      trace=dict(phase=phase, tokens=tokens.numel(), wall_s=elapsed, counts=attrs,
                                 source="Full request wall time includes prompt prefill and emission"))

    cases = []
    checkpoint = workload.torch_checkpoint(model, {}, device, precision)
    with ExitStack() as environment:
        if suite == "qsa":
            attention_patch(environment, model, candidate=False)
        for index, prompt in enumerate(prompts):
            size = (1024, 1536)[index] if suite == "qsa" else (48, 256)[index]
            if fixture:
                ids = torch.randint(0, 1024, (1, size))
            elif drafter is not None:
                formatted = tokenizer.apply_chat_template([{"role": "user", "content": prompt}],
                                                           tokenize=False, add_generation_prompt=True,
                                                           enable_thinking=False)
                ids = tokenizer(formatted, return_tensors="pt").input_ids
            else:
                ids = tokenizer(prompt * 18, truncation=True, max_length=size, return_tensors="pt").input_ids
            ids = ids.to(device)
            # Diff the verifier with the actual plain trajectory before
            # comparing any alternative against the speculative reference.
            if drafter is not None:
                plain, block = replay(model, ids), replay(model, ids, use_draft=drafter)
                if not torch.equal(plain.tokens.cpu(), block.tokens.cpu()):
                    raise ValueError(f"Block drafter differs from plain greedy at prompt {index + 1}")
            prefill = workload.checkpoint(*checkpoint, phase="prefill", tokens=ids.numel(), context=0,
                                          precision=precision, output_rows=1)
            decode = workload.checkpoint(*checkpoint, phase="decode", tokens=NEW-1, context=ids.numel(),
                                         precision=precision)
            plan = dict(phase="decode", tokens=NEW, stages=[prefill, decode],
                        source="Full request prefill plus cached generation")
            cases.append(Case(f"prompt-{index + 1}-{ids.numel()}", lambda m, ids=ids: replay(m, ids, use_draft=drafter),
                              workload=plan if drafter is None else None))
        identity = ModelKey(str(model_path or "olmoe-fixture"), model_path.name if model_path else "seed-671",
                            device, {"torch": torch.__version__}, suite)
        if diagnose_moe:
            if suite != "moe-real":
                raise ValueError("The FP64 expert diagnostic requires the real Granite checkpoint")
            from bistro_local.kernel_chooser import _compare, _trial

            case, candidate = cases[0], arms[0]
            baseline = case.run(model)
            with _trial(model, candidate, {}):
                sample = case.run(model)
            try:
                oracle = _compare(baseline, sample, case, candidate)
            except ValueError as exc:
                oracle = {"error": str(exc)}
            pair = [run.outputs["logits"].detach().cpu().double() for run in (baseline, sample)]
            errors = (pair[0] - pair[1]).square().flatten(1).mean(-1).sqrt()
            audit_step = 1 + int(errors[1:].argmax())

            def count_forward(*_):
                nonlocal forward_index
                forward_index += 1

            with _trial(model, candidate, {}), ExitStack() as observation:
                observation.callback(model.register_forward_pre_hook(count_forward).remove)
                replayed = case.run(model)
            if not torch.equal(sample.tokens, replayed.tokens) or len(moe_audit) != len(packed):
                raise RuntimeError("FP64 replay did not reproduce the captured candidate trajectory and every expert call")
            return dict(status="diagnostic", suite=suite, case=case.name, packing=packing, oracle=oracle,
                        exact_tokens=torch.equal(baseline.tokens, sample.tokens), worst_decode_step=audit_step,
                        per_token_logits_rmse=errors.tolist(), experts=moe_audit,
                        source="Same BF16 activations, routes and W4 codes in both operator arms. FP64 on CPU. "
                               "A second oracle rounds decoded weights to BF16 before FP64 arithmetic.")
        if diagnose:
            if suite not in ("gdn", "gdn-block"):
                raise ValueError("Diagnostic timing is only defined for GDN")
            from bistro_local.kernel_chooser import _compare, _trial
            from transformers.models.qwen3_5 import modeling_qwen3_5 as qwen

            def diagnostic_replay(case, candidate):
                counts = defaultdict(int)
                seconds = defaultdict(float)

                def wrap(name, original):
                    def timed(*args, **kwargs):
                        sync()
                        started = time.perf_counter()
                        output = original(*args, **kwargs)
                        sync()
                        seconds[name] += time.perf_counter() - started
                        counts[name] += 1
                        return output
                    return timed

                def record_offset(_, args, kwargs):
                    nonlocal target_offset
                    cache = kwargs.get("past_key_values")
                    target_offset = cache.get_seq_length() if cache is not None else 0
                    if hasattr(target_offset, "item"):
                        target_offset = int(target_offset.item())

                with _trial(model, candidate, {}), ExitStack() as hooks:
                    if suite == "gdn-block":
                        marker = model.register_forward_pre_hook(record_offset, with_kwargs=True)
                        hooks.callback(marker.remove)
                    for name in ("causal_conv1d_fn", "causal_conv1d_update", "torch_chunk_gated_delta_rule",
                                 "torch_recurrent_gated_delta_rule"):
                        hooks.enter_context(patch.object(qwen, name, wrap(name, getattr(qwen, name))))
                    if candidate is not None and candidate.id == "decode":
                        hooks.enter_context(patch.object(step_pkg, "gated_delta_net_step",
                                                         wrap("fused_cached_step", step_pkg.gated_delta_net_step)))
                    sample = case.run(model)
                return sample, {"wall_s": sample.seconds, "entry_s": dict(seconds), "entry_calls": dict(counts)}

            rows = {}
            for case in cases if suite == "gdn" else cases[:1]:
                base, baseline = diagnostic_replay(case, None)
                rows[case.name] = {"builtin": baseline}
                for candidate in arms:
                    sample, attribution = diagnostic_replay(case, candidate)
                    try:
                        attribution["oracle"] = _compare(base, sample, case, candidate)
                    except ValueError as exc:
                        attribution["oracle_error"] = str(exc)
                    rows[case.name][candidate.id] = attribution
                    if suite == "gdn-block" and torch.equal(base.tokens, sample.tokens):
                        def double_chunk(q, k, v, g, beta, chunk_size=64, initial_state=None,
                                         output_final_state=False, use_qk_l2norm_in_kernel=False, **kwargs):
                            if not use_qk_l2norm_in_kernel:
                                raise ValueError("The FP64 oracle expects Qwen's Q/K normalization")
                            output, state = _scan_reference64(q, k, v, g, beta, initial_state)
                            return output.to(q.dtype).to(q.device), state.float().to(q.device) if output_final_state else None

                        ids = fixed_trajectory
                        with torch.inference_mode(), patch.object(qwen, "torch_chunk_gated_delta_rule", double_chunk):
                            gold = model(ids, use_cache=False, attention_mask=torch.ones_like(ids), logits_to_keep=1).logits
                        gold = gold.detach().cpu().double()
                        rows[case.name]["fixed_logits_with_fp64_recurrence"] = {
                            "builtin": _error64(gold, base.outputs["logits"]),
                            candidate.id: _error64(gold, sample.outputs["logits"]),
                            "source": "Same fixed tokens. GDN recurrence in CPU FP64, surrounding model and "
                                      "recurrence output casts in original model precision.",
                        }
            return dict(status="diagnostic", suite=suite, cases=rows, fp64=list(scan_audit.values()),
                        source="Separately fenced entry diagnostics. In block mode, entry totals include the untimed logits replay. "
                               "Instrumentation perturbs elapsed time and never decides admission.")
        result = choose(model, identity, arms, cases, machine=facts, measurement=Measurement(budget_s=budget))
    for row in result["rows"][1:]:
        missing = [name for name, cell in row["cases"].items() if cell.get("first") and any(
            not sample["metrics"]["hits"].get(row["id"], 0) for sample in (cell["first"], *cell["samples"]))]
        if missing and row.get("outcome") not in ("failed", "contract_violated"):
            row.update(outcome="pending", reason="Candidate had no calls on " + ", ".join(missing))
            if result["winner"] == row["id"]:
                result.update(winner="builtin", label="Built-in", version="")
    return dict(status="measured", suite=suite, fixture=fixture, package_loads=loads, packing=packing, choice=result)


def _flash_smoke(root, model):
    from unittest.mock import patch
    from bistro_local.perf.measurement import Measurement

    policy = Measurement(looks=(2,), budget_s=15.)
    with patch(__name__ + ".NEW", 2), patch("bistro_local.perf.measurement.Measurement", return_value=policy):
        receipt = _trials(Path(root), "flash", Path(model), None)
    arm = receipt["choice"]["rows"][1]
    exercised = all(c.get("first", {}).get("metrics", {}).get("hits", {}).get("flash", 0)
                     for c in arm["cases"].values())
    ok = exercised and arm["outcome"] not in ("failed", "contract_violated")
    return {"ok": ok, "reason": "In-model flash replay passed" if ok else arm.get("reason", "No flash calls")}


def _guarded_trials(root, args):
    verdict = None
    if args.suite == "flash":
        from bistro_local.kernels.probe import isolated

        rows = json.loads((root / "k2/published/published-inventory.json").read_text())
        artifact = next(row for row in rows if row["repo"] == "kernels-community/metal-flash-sdpa"
                        and row["torch"] == "2.12.0")
        verdict = isolated("flash-sdpa-whole", "sol_k2_whole", "_flash_smoke",
                           {"root": str(root), "model": str(args.model)}, revision=artifact["revision"],
                           artifact=Path(artifact["snapshot"]) / "build" / artifact["variant"],
                           paths=(Path(__file__).resolve().parent,), timeout_s=90.)
        if not verdict["ok"]:
            return dict(status="probe_failed", suite=args.suite, error=verdict["reason"], probe=verdict)
    result = _trials(root, args.suite, args.model, args.draft, budget=args.budget_s, diagnose=args.diagnose_gdn,
                     diagnose_moe=args.diagnose_moe)
    if verdict is not None:
        result["probe"] = verdict
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--suite", choices=("gdn", "gdn-block", "flash", "router", "moe", "moe-real", "qsa"), required=True)
    ap.add_argument("--model", type=Path)
    ap.add_argument("--draft", type=Path)
    ap.add_argument("--kernels-site", type=Path, help="Use the scratch application-pack version")
    ap.add_argument("--budget-s", type=float, default=300.)
    ap.add_argument("--diagnose-gdn", action="store_true")
    ap.add_argument("--diagnose-moe", action="store_true")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    root = args.root.resolve()
    _setup(root)
    if args.kernels_site:
        sys.path.insert(0, str(args.kernels_site.resolve()))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with Path("/tmp/bistro-gpu.lock").open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        try:
            row = _guarded_trials(root, args)
        except Exception as exc:
            row = dict(status="failed", suite=args.suite, error=f"{type(exc).__name__}: {exc}",
                       traceback=traceback.format_exc())
    _write(args.out, row)
    print(f"K2 whole · {args.suite} · {row['status']} · {row.get('choice', {}).get('winner', row.get('error', ''))}")
    print(args.out)
    return int(row["status"] not in ("measured", "diagnostic"))


if __name__ == "__main__":
    raise SystemExit(main())
