"""A RunSpec is one JSON object: the method, the model, the data, every setting, and the compute target. It is
what ATELIER edits, what a recipe stores (as a partial spec), what an agent writes, and what the job runner executes
locally or on a remote machine. `check()` fills defaults and lists what blocks the run; `torch_kwargs()` and
`mlx_config()` translate it for each backend, so one set of settings drives both.
"""
from __future__ import annotations

import math
import re
import time
from pathlib import Path

from . import backends as B
from . import methods as Mt

VERSION = 1

TORCH_EVAL = {"none": "None (Train Only)", "holdout": "Auto Holdout Split (15%)",
              "builtin": "Dataset Built-in Split (test / validation)", "split": "Custom Eval Split"}
TORCH_LAYERS = {"all": "all", "top-half": "top-half", "top-quarter": "top-quarter"}
TORCH_PRECISION = {"auto": "auto (fastest on this CPU)", "bfloat16": "bfloat16", "float16": "float16", "float32": "float32"}


def check(spec: dict, targets: list[dict] | None = None) -> tuple[dict, list[str], list[str]]:
    """(complete spec, errors, warnings). The spec gains `framework` and `device` from the chosen target."""
    s = {**Mt.defaults(), **{k: v for k, v in (spec or {}).items() if v is not None}}
    s["version"] = VERSION
    errors, warns = [], []
    m = Mt.BY_ID.get(s.get("method"))
    if not m:
        return s, [f"Unknown method `{s.get('method')}`"], warns
    targets = targets if targets is not None else B.local_targets()
    tgt = str(s.get("target") or "auto")
    if tgt.startswith(("runpod:", "colab:")):
        fw = "torch"   # remote machines run the torch trainer (CUDA / TPU images)
        if "torch" not in m["backends"]:
            errors.append(f"{m['label']} runs on MLX only; remote machines run PyTorch.")
        s["framework"], s["device"] = fw, tgt
    else:
        backends = list(m["backends"])
        if tgt == "auto":   # an adapter that only one framework trains narrows the automatic choice to it
            fits = [b for b in backends if b in Mt.ADAPTER_FW.get(str(s.get("adapter") or "lora"), backends)]
            backends = fits or backends
        t = B.pick(backends, targets, tgt)
        if not t:
            errors.append(f"No device here runs {m['label']} (it needs {' or '.join(m['backends'])}).")
            s["framework"], s["device"] = next(iter(m["backends"])), ""
        else:
            if tgt != "auto" and t["id"] != tgt:
                warns.append(f"{tgt} does not run {m['label']}; using {B.describe(t)}.")
            s["framework"], s["device"] = t["framework"], t["device"]
            s["target_label"] = B.describe(t)
    fw = s["framework"]
    from .selection import mask_rows
    from .schedules import validate_floor, floor_supported
    try:
        mask_rows(s.get('module_mask', []))
        if s.get('module_mask') and s.get('adapter') == 'full':
            errors.append('Cell exceptions select adapters; clear them before full fine-tuning.')
        if s.get('module_mask') and s.get('adapter') in ('gpart', 'gaws', 'gaws_d'):
            errors.append('The structured-adapter checkpoint reader cannot restore individual cell exceptions. '
                          'Reset exceptions and use module columns / block ranges, or choose LoRA, DoRA or IA3.')
        if floor_supported(s['scheduler'], fw):
            validate_floor(s['learning_rate'], s.get('min_lr', 0))
        elif s.get('min_lr'):
            warns.append('This schedule does not use a decay floor; the saved minimum applies when a decay schedule is selected.')
    except (ValueError, TypeError) as exc:
        errors.append(str(exc))
    if not isinstance(s.get('optimizer_params') or {}, dict):
        errors.append('Optimizer settings must be named constructor values.')
        s['optimizer_params'] = {}
    from ..model_facts import selected_layers, target_names
    try:
        target_names(s.get('target_modules'))
        value = s.get('layers')
        if isinstance(value, (dict, list)):
            # Bounds against the actual graph are checked in the child; no
            # Hub network read on each host-side validation.
            selected_layers(value, max([int(value.get('end', 0))] if isinstance(value, dict) else value + [0]) + 1)
    except (ValueError, TypeError):
        errors.append('Choose module names and a nonempty layer range (end excluded).')
    if s.get('truncation') not in ('keep_start', 'keep_end', 'drop'):
        errors.append('Choose truncate keeping the start, truncate keeping the end, or drop long rows.')
    if s.get('scheduler') == 'proportion':
        errors.append('Proportion maps learning rate to another value; choose a learning-rate schedule.')
    if s.get("cuda_train_backend") is not None:
        cb = str(s["cuda_train_backend"]).strip().lower()
        if cb not in ("auto", "hub_kernels", "unsloth", "builtin"):
            errors.append(f"Unsupported cuda_train_backend {cb!r}; choose auto, hub_kernels, unsloth or builtin.")
        else:
            s["cuda_train_backend"] = cb
    if fw == "torch" and s["method"] == "dpo" and s.get("lora_bias") in ("all", "lora_only"):
        errors.append("DPO needs bias terms set to none: PEFT cannot keep a frozen reference adapter beside an adapter "
                      "that trains shared bias terms. Choose no bias, or use ORPO for training with bias terms.")
    if fw == "mlx":
        from .optimizers import catalog
        opts = {o["id"]: o for o in catalog()}
        op = str(s.get("optimizer") or "adamw").lower()
        if op not in opts:
            errors.append(f"MLX optimizer {op!r} is not installed. Choose " + ", ".join(opts) + ".")
        elif set(s.get("optimizer_params") or {}) - {p["key"] for p in opts[op]["params"]}:
            errors.append(f"Some optimizer settings do not belong to {op}; choose its documented settings.")
        if s.get('grad_central') or s.get('meta_wrapper') not in (None, '', 'none'):
            errors.append('This MLX optimizer factory does not apply gradient centralisation or optimizer wrappers.')
    if fw == 'torch':
        from .optimizers import metadata, supports
        op = str(s.get('optimizer') or 'adamw').lower()
        op = 'torch_adamw' if op == 'adamw_torch' else op
        row = next((r for r in metadata('torch') if r['id'] == op), None)
        if row is None:
            errors.append(f'Optimizer {op!r} is not installed.')
        else:
            params = s.get('optimizer_params') or {}
            if not isinstance(params, dict):
                errors.append('Optimizer settings must be named constructor values.')
            else:
                unknown = set(params) - {p['key'] for p in row['params']}
                if unknown:
                    errors.append(f"{row['label']} has no setting {', '.join(sorted(unknown))}.")
                # One learning rate drives the constructor and schedule.
                if 'lr' in params:
                    s['learning_rate'] = params['lr']
                    s['optimizer_params'] = {k: v for k, v in params.items() if k != 'lr'}
                missing = [p['key'] for p in row['params'] if p.get('required') and p['key'] not in params and
                           p['key'] not in ('lr', 'num_iterations', 'num_data', 'num_embeds', 'num_heads')]
                if missing:
                    errors.append('Supply required optimizer settings: ' + ', '.join(missing) + '.')
                if params.get('differentiable'):
                    errors.append('Differentiating through optimizer updates is not supported by this training loop.')
            support = supports(op, 'torch')
            if not support['train']:
                errors.append(support['reason'])
            wrapper = str(s.get('meta_wrapper') or 'none').split('(')[0].strip().lower()
            if wrapper != 'none' and wrapper not in [w.lower() for w in support['wrappers']]:
                errors.append(f'{row["label"]} does not support that wrapper in this training loop.')
    if fw not in Mt.ADAPTER_FW.get(s["adapter"], []):
        errors.append(f"{dict((v, l) for l, v in Mt.ADAPTERS)[s['adapter']]} is not available on {fw.upper()}.")
    if not str(s.get("model") or "").strip():
        errors.append("Choose a base model.")
    if not str(s.get("data") or "").strip():
        errors.append("Choose a dataset.")
    if "judge" in m["needs"] and not str(s.get("judge") or "").strip():
        errors.append(f"{m['label']} needs a judge / reward model.")
    if m["id"] in Mt.RL + ["grpo"] and not (s.get("rewards") or s.get("reward_file")):
        errors.append("Choose at least one reward function.")
    kind = (s.get("data_info") or {}).get("kind")
    if kind:
        from .data import target_kind
        if not target_kind(m["id"], kind):
            errors.append(f"{m['label']} cannot train on {Mt.DATA_KINDS.get(kind, {}).get('label', kind).lower()} data.")
    for k in ("max_steps", "batch_size", "grad_accum", "max_length"):
        try:
            s[k] = int(float(s[k]))
        except (TypeError, ValueError):
            errors.append(f"{Mt.FIELD[k]['label']} must be a number.")
    if not s.get("max_steps") and not float(s.get("epochs") or 0):
        errors.append("Set steps or epochs.")
    wrote = resume_framework(s.get("resume")) if s.get("resume") else ""
    if wrote and wrote != fw:
        errors.append(f"That checkpoint was saved by {'MLX' if wrote == 'mlx' else 'PyTorch'}; choose "
                      f"{'the Apple GPU (MLX)' if wrote == 'mlx' else 'a PyTorch device'} to continue it.")
    if s.get("resume") and s.get("fork_step") and int(s["max_steps"] or 0) and int(s["max_steps"]) <= int(s["fork_step"]):
        errors.append(f"This run continues from step {int(s['fork_step'])}; raise Max steps above it.")
    if s.get('merged_precision') not in ('trained', 'unquantized', 'bfloat16', 'float16', 'float32', 'q8', 'q4'):
        errors.append('Choose a supported merged precision.')
    if s.get('upload_mode') not in ('adapter', 'both', 'merged'):
        errors.append('Choose adapter only, adapter and model, or merged model only.')
    if s.get('push') and s.get('upload_mode') in ('both', 'merged'):
        if not s.get('merge_when_done'):
            errors.append('Enable merging to upload a merged model.')
        if not str(s.get('merged_repo') or '').strip():
            errors.append('Name the merged model repository.')
        if s.get('merged_repo') == s.get('hub_repo'):
            errors.append('The adapter and merged model need different repositories.')
    if s.get("push") and s.get('upload_mode') in ('adapter', 'both') and not str(s.get("hub_repo") or "").strip():
        errors.append("Name the Hub repo to push to.")
    if m["generates"] and fw == "torch" and s["device"] == "cpu":
        warns.append("Generation-based methods are slow on a CPU; expect minutes per step.")
    if not s.get("name"):
        model = re.sub(r"[^\w.-]+", "-", str(s.get("model") or "model").rstrip("/").split("/")[-1])
        s["name"] = f"{m['id']}-{model}-{time.strftime('%m%d-%H%M')}"
    return s, errors, warns


def resume_files(s: dict) -> tuple[str, str]:
    """(weights file, optimizer-state file or "") for an MLX resume: a numbered checkpoint, an adapter file or an
    adapter folder. The optimizer state sits beside the weights as `…optimizer.safetensors` (`mlx_entry`)."""
    r = str(s.get("resume") or "").strip()
    if not r:
        return "", ""
    p = Path(r).expanduser()
    if p.is_dir():
        p = p / "adapters.safetensors"
    tail = "adapters.safetensors"
    o = p.with_name(p.name[:-len(tail)] + "optimizer.safetensors") if p.name.endswith(tail) else None
    return str(p), (str(o) if o is not None and o.exists() else "")


def resume_framework(path: str) -> str:
    """Which trainer wrote a local checkpoint: "torch", "mlx" or "" (unknown, or not on this machine)."""
    p = Path(str(path or "")).expanduser()
    if p.is_file():
        return "mlx" if p.name.endswith("adapters.safetensors") else ""
    if p.is_dir():
        if (p / "trainer_state.json").exists() or (p / "adapter_model.safetensors").exists() or any(p.glob("checkpoint-*")):
            return "torch"
        if (p / "adapters.safetensors").exists():
            return "mlx"
    return ""


def applied(s: dict) -> dict:
    """Only the settings that take part in this run (for summaries, recipes and logs)."""
    return {f["key"]: s.get(f["key"]) for f in Mt.FIELDS if Mt.applies(f, s, s.get("framework", "torch"))}


def method_params(s: dict) -> dict:
    keys = Mt.OBJECTIVE | {"eval_fraction", "max_length"}
    p = {k: s.get(k) for k in keys if k in s}
    p.update(single_checkpoint=True, no_export_archive=True, optimizer_params=s.get('optimizer_params') or {},
             length_policy=s.get('truncation') or 'keep_end', method=s.get('method'))
    info = s.get("data_info") or {}
    if info.get("kind"):
        from .data import target_kind
        p.update(data_kind=info["kind"], roles=info.get("roles") or {}, target=target_kind(s["method"], info["kind"]))
    return p


def torch_kwargs(s: dict, data_file: str | None = None) -> dict:
    from .. import paths
    m = Mt.BY_ID[s["method"]]
    info = s.get("data_info") or {}
    roles = info.get("roles") or {}
    src = str(s["data"])
    from pathlib import Path
    is_file = Path(src).expanduser().is_file()
    upload = data_file or (str(Path(src).expanduser()) if is_file else None)
    resp_tag = s.get("response_tag") or ""
    return dict(
        model_choice="", custom_repo=str(s["model"]), trainer_type=m["backends"]["torch"]["trainer_type"],
        peft_method=Mt.ADAPTER_TORCH[s["adapter"]],
        source_type="Upload File (JSON/CSV/TSV/Parquet/TXT)" if upload else "Hugging Face Hub",
        hub_dataset_id=src, hub_subset=s.get("data_subset") or "", hub_split=s.get("data_split") or "train",
        upload_file=upload, pasted_text="", max_samples=int(s.get("max_samples") or 0),
        shuffle_samples=bool(s.get("shuffle")), streaming=bool(s.get("streaming")),
        chat_template_mode=s.get("chat_template") if s.get("chat_template") not in ("clone",) else "auto",
        clone_template_repo=s.get("template_repo") or "", train_on_responses_only=bool(s.get("responses_only")),
        response_template=resp_tag, eval_mode=TORCH_EVAL[s.get("eval") or "none"], eval_split_name=s.get("eval_split") or "test",
        eval_steps=int(s.get("eval_every") or 25), eval_batch_size=max(1, int(s.get("eval_batch") or 0) or int(s.get("batch_size") or 1)),
        prompt_col=roles.get("prompt") or roles.get("messages") or roles.get("text") or "auto",
        response_col=roles.get("completion") or roles.get("chosen") or roles.get("label") or "auto",
        rejected_col=roles.get("rejected") or "auto", system_col=roles.get("system") or "auto", custom_template_str="",
        lora_r=int(s["lora_r"]), lora_alpha=int(s["lora_alpha"]), lora_dropout=float(s["lora_dropout"]),
        target_modules_str=s.get("target_modules") or "all-linear", layers_scope=s.get("layers") or "all",
        train_embeddings_lm_head=bool(s.get("train_embeddings")) or s["method"] == "cpt",
        embedding_lr=float(s.get("embedding_lr") or 0), max_length=int(s["max_length"]),
        truncation_mode='keep_end' if s.get('truncation') == 'drop' else s.get("truncation") or "keep_end", max_steps=int(s["max_steps"]), num_epochs=float(s.get("epochs") or 1),
        batch_size=int(s["batch_size"]), grad_accum=int(s["grad_accum"]), learning_rate=float(s["learning_rate"]),
        optimizer_name=s.get("optimizer") or "adamw", scheduler_name=s.get("scheduler") or "cosine",
        weight_decay=float(s.get("weight_decay") or 0), warmup_ratio=float(s.get("warmup") or 0),
        meta_wrapper=s.get("meta_wrapper") or "none", use_gc=bool(s.get("grad_central")),
        dtype_choice=TORCH_PRECISION.get(s.get("precision"), "auto (fastest on this CPU)"),
        grad_checkpointing=bool(s.get("grad_checkpoint")), packing=bool(s.get("packing")),
        neftune_alpha=float(s.get("neftune") or 0), dpo_beta=float(s.get("beta") or 0.1),
        dpo_loss_type=s.get("dpo_loss") or "sigmoid", precompute_ref=bool(s.get("precompute_ref")),
        ref_free_dpo=bool(s.get("ref_free")), seed=int(s.get("seed") or 42), logging_steps=max(1, int(s.get("log_every") or 1)),
        save_strategy="steps" if int(s.get("save_every") or 0) > 0 else "no", save_steps=int(s.get("save_every") or 0) or 10**9,
        hub_strategy="every_save", save_optimizer_state=bool(s.get("keep_optimizer")),
        resume_from_checkpoint=s.get("resume") or "", run_name=s["name"], push_to_hub=False,
        hub_model_id=s.get("hub_repo") or "", hf_write_token="", private_repo=bool(s.get("hub_private")),
        struct_d=int(s.get("struct_d") or 131072), struct_seed=int(s.get("struct_seed") or 42),
        struct_isometric=bool(s.get("struct_isometric")), struct_grouping=s.get("struct_grouping") or "random",
        struct_splits=int(s.get("struct_splits") or 8), struct_init=s.get("struct_init") or "zero",
        struct_diag=s["adapter"] == "gaws_d", also_pi_lr=float(s.get("also_pi_lr") or 0.1),
        also_pi_kl=float(s.get("also_pi_kl") or 1.0), method_params=method_params(s),
        output_dir=str(s.get('output_dir') or paths.ADAPTERS / s['name']),
    )


def torch_extras(s: dict) -> dict:
    """Settings the shared trainer has no parameter for. The runner sets them on TrainingArguments and LoraConfig
    as each is built (their own fields, by name), so they reach every torch method."""
    args, lora = {}, {}
    if "max_grad_norm" in s and s["max_grad_norm"] is not None and float(s["max_grad_norm"]) != 1.0:
        args["max_grad_norm"] = float(s["max_grad_norm"])
    if float(s.get("label_smoothing") or 0) > 0 and s["method"] in ("sft", "cpt"):
        args["label_smoothing_factor"] = float(s["label_smoothing"])
    if s.get("group_by_length"):
        args["group_by_length"] = True
    if s.get("adapter") in Mt.LORA_LIKE:
        if s.get("rslora"):
            lora["use_rslora"] = True
        if s.get("lora_bias") in ("lora_only", "all"):
            lora["bias"] = s["lora_bias"]
    return {"args": args, "lora": lora}


# mlx-lm-lora's argparse gives these real defaults, which would override a config file; they go on the command line
MLX_CLI = {"gradient_accumulation_steps", "reward_scaling", "dpo_cpo_loss_type", "group_size", "max_completion_length",
           "epsilon", "temperature", "grpo_loss_type", "importance_sampling_level", "klpo_route", "sft_loss_type",
           "klpo_kl_estimator", "klpo_mc_samples", "klpo_top_k"}


def mlx_config(s: dict, data_dir: str, out_dir: str, n_layers: int, train_rows: int, reward_names: list[str] | None = None,
               reward_file: str = "") -> tuple[dict, list[str]]:
    m = Mt.BY_ID[s["method"]]
    mode = m["backends"]["mlx"]["train_mode"]
    iters = int(s["max_steps"]) * int(s["grad_accum"]) if int(s["max_steps"]) > 0 else \
        max(1, math.ceil(train_rows * float(s.get("epochs") or 1) / max(1, int(s["batch_size"]))))
    layers = ({"all": -1, "top-half": max(1, n_layers // 2), "top-quarter": max(1, n_layers // 4)}.get(s.get("layers"), -1)
              if isinstance(s.get('layers'), str) else -1)
    lr = float(s["learning_rate"])
    accum = max(1, int(s["grad_accum"]))
    wfile, ofile = resume_files(s)
    base = int(s.get("fork_step") or 0) if wfile else 0
    if base:   # a forked timeline: Max steps is the step it ends on, so only the rest is run
        iters = max(accum, iters - base * accum)
    steps = max(1, iters // accum)   # schedules count optimizer updates, not micro-batches
    if ofile:   # a restored optimizer keeps its step count, so its schedule spans the whole timeline
        steps += base
    warm = int(round(float(s.get("warmup") or 0) * steps))
    sched = None
    if s.get("scheduler") in ("cosine", "linear"):
        sched = {"name": "cosine_decay" if s["scheduler"] == "cosine" else "linear_schedule",
                 "arguments": [lr, max(1, steps - warm)] if s["scheduler"] == "cosine" else [lr, 0.0, max(1, steps - warm)],
                 **({"warmup": warm, "warmup_init": 0.0} if warm else {})}
    elif warm:
        sched = {"name": "linear_schedule", "arguments": [lr, lr, max(1, steps - warm)], "warmup": warm, "warmup_init": 0.0}
    cfg = {
        "model": str(s["model"]), "train": True, "data": data_dir, "train_mode": mode,
        "train_type": {"dora": "dora", "full": "full"}.get(s["adapter"], "lora"),
        "optimizer": s.get("optimizer") or "adamw",
        "num_layers": layers, "batch_size": int(s["batch_size"]), "iters": iters,
        "gradient_accumulation_steps": int(s["grad_accum"]), "learning_rate": lr, "steps_per_report": max(1, int(s.get("log_every") or 1)) * max(1, int(s["grad_accum"])),
        "steps_per_eval": max(1, int(s.get("eval_every") or 25) * int(s["grad_accum"])) if s.get("eval") != "none" else iters + 1,
        "val_batches": (int(s.get("val_batches") or 4) if s.get("eval") != "none" else 1), "adapter_path": out_dir,   # it validates at step 1 regardless
        "save_every": int(s.get("save_every") or 0) * int(s["grad_accum"]) or iters, "max_seq_length": int(s["max_length"]),
        "grad_checkpoint": bool(s.get("grad_checkpoint")), "seed": int(s.get("seed") or 42), "fuse": False,
        "mask_prompt": bool(s.get("responses_only")) and s["method"] == "sft",
        "bistro_ref_free": bool(s.get("ref_free")),
        "lora_parameters": {"rank": int(s["lora_r"]), "dropout": float(s["lora_dropout"]),
                            "scale": float(s["lora_alpha"]) / max(1, int(s["lora_r"]))},
    }
    from .optimizers import catalog
    row = next((r for r in catalog() if r["id"] == cfg["optimizer"]), {})
    params = dict(s.get("optimizer_params") or {})
    if any(p["key"] == "weight_decay" for p in row.get("params", [])):
        params.setdefault("weight_decay", float(s.get("weight_decay") or 0))
    cfg["optimizer_config"] = {cfg["optimizer"]: params}
    if sched:
        sched['bistro'] = {'name': s.get('scheduler') or 'cosine', 'steps': steps, 'warmup': warm, 'lr': lr, 'min_lr': s.get('min_lr', 0)}
        cfg["lr_schedule"] = sched
    elif s.get('scheduler') == 'constant':
        cfg['lr_schedule'] = {'bistro': {'name': 'constant', 'steps': steps, 'warmup': warm, 'lr': lr}}
    if s.get('reference'):
        cfg['reference_model_path'] = str(s['reference'])
    if mode == "sft":
        cfg["sft_loss_type"] = m["backends"]["mlx"].get("sft_loss") or (s.get("sft_loss") if s.get("sft_loss") in ("nll", "chunked_nll") else "nll")
        if s.get("qat"):
            cfg.update(qat_enable=True, qat_bits=int(s.get("qat_bits") or 8), qat_group_size=int(s.get("qat_group") or 64), qat_mode="affine",
                       qat_start_step=max(1, int(s.get("qat_start") or 1)), qat_interval=max(1, int(s.get("qat_interval") or 1)))
    if s.get("long_context") and s["method"] in ("sft", "dft", "dpo", "cpo", "orpo"):
        cfg.update(efficient_long_context=True, recurrence_chunk_size=max(8, int(s.get("chunk_size") or 64)))
    if s["adapter"] == "qlora4":
        cfg["load_in_4bits"] = True
    elif s["adapter"] == "qlora8":
        cfg["load_in_8bits"] = True
    if wfile:
        cfg["resume_adapter_file"] = wfile
    mid = s["method"]
    if mid in ("dpo", "cpo"):
        cfg.update(beta=float(s["beta"]), dpo_cpo_loss_type=s.get("dpo_loss" if mid == "dpo" else "cpo_loss") or "sigmoid")
    elif mid == "orpo":
        cfg.update(beta=float(s["beta"]), reward_scaling=float(s.get("reward_scaling") or 1.0))
    if m["generates"]:
        cfg.update(max_completion_length=int(s.get("max_completion") or 256), temperature=float(s.get("gen_temperature") or 0.8),
                   beta=float(s.get("kl_beta") or 0.0))
    if mid in ("grpo", "klpo"):
        cfg.update(group_size=int(s.get("group_size") or 4), reward_functions=",".join(reward_names or []))
        if reward_file:
            cfg["reward_functions_file"] = reward_file
        if s.get("reward_weights"):
            from .rewards import weights
            cfg["reward_weights"] = str(weights(s["reward_weights"], len(reward_names or [])))
        if mid == "grpo":
            cfg.update(grpo_loss_type=s.get("grpo_loss") or "grpo", importance_sampling_level=s.get("importance_level") or "token")
            if float(s.get("clip_eps_high") or 0) > 0:
                cfg["epsilon_high"] = float(s["clip_eps_high"])
        else:
            cfg["klpo_route"] = s.get("klpo_route") or "token"
            cfg.update(klpo_kl_estimator=s.get("klpo_estimator") or "mc", klpo_mc_samples=int(s.get("klpo_mc_samples") or 128),
                       klpo_top_k=int(s.get("klpo_top_k") or 128))
    if mid in Mt.JUDGED:
        cfg["judge"] = str(s["judge"])
        if mid == "ppo":
            cfg["epsilon"] = float(s.get("ppo_eps") or 0.2)
    cli = []
    for k in sorted(MLX_CLI & set(cfg)):
        cli += [f"--{k.replace('_', '-')}", str(cfg[k])]
    return cfg, cli
