"""Torch runners for the methods Bistro's shared trainer does not carry itself: ORPO, CPO/SimPO, KTO, GRPO, RLOO, reward
models and process reward models. `install()` registers them in `bistro.trainer.METHOD_HOOKS`, so they reuse that
trainer's model loading, adapters, quantization, optimizers, checkpointing, Hub push and saving. Each hook shapes its
own rows (through `train.data.reshape`) and builds the TRL trainer with keyword arguments filtered against the
installed TRL's signatures.
"""
from __future__ import annotations

import inspect
import math
from typing import Any

from . import data as D
from . import rewards as R


def _cfg(cls, kw: dict) -> Any:
    fields = set(getattr(cls, "__dataclass_fields__", {})) or set(inspect.signature(cls.__init__).parameters)
    return cls(**{k: v for k, v in kw.items() if k in fields and v is not None})


def _trainer(cls, ctx: dict, **kw):
    sig = inspect.signature(cls.__init__).parameters
    base = {"model": ctx["model"], "args": kw.pop("args"), "train_dataset": ctx["train_ds"], "callbacks": ctx["callbacks"]}
    if ctx.get("eval_ds") is not None:
        base["eval_dataset"] = ctx["eval_ds"]
    if ctx.get("optimizers") is not None:
        base["optimizers"] = ctx["optimizers"]
    if "processing_class" in sig:
        base["processing_class"] = ctx["tok"]
    elif "tokenizer" in sig:
        base["tokenizer"] = ctx["tok"]
    base.update(kw)
    return cls(**{k: v for k, v in base.items() if k in sig})


def _rows(raw_ds, params: dict, target: str, limit: int = 0):
    kind, roles = params.get("data_kind"), params.get("roles") or {}
    if not kind:
        cols = list(raw_ds.column_names)
        d = D.detect(cols, [raw_ds[i] for i in range(min(8, len(raw_ds)))])
        kind, roles = d["kind"], {**d["roles"], **(params.get("roles") or {})}
    out = []
    for r in raw_ds:
        out.extend(D.reshape(r, kind, roles, target))
        if limit and len(out) >= limit:
            break
    if not out:
        raise ValueError(f"No usable rows: {D.DATA_KINDS.get(kind, {}).get('label', kind)} data cannot become "
                         f"{D.DATA_KINDS[target]['label'].lower()} rows with columns {roles}.")
    return out, kind


def _split(rows, eval_mode: str, seed: int, frac: float):
    from datasets import Dataset
    import random
    ev = None
    if "holdout" in (eval_mode or "").lower() and len(rows) >= 8:
        rnd = random.Random(seed)
        rows = rows[:]
        rnd.shuffle(rows)
        k = max(2, int(len(rows) * frac))
        ev, rows = rows[:k], rows[k:]
    return Dataset.from_list(rows), (Dataset.from_list(ev) if ev else None)


def _dataset(target: str, conversational_prompt: bool = False):
    def make(raw_ds, tok=None, seed=42, eval_mode="None", params=None):
        params = params or {}
        want = params.get("target") or target
        rows, kind = _rows(raw_ds, params, want)
        if want in ("prompt_answer", "prompt_only", "prompt_completion") and conversational_prompt:
            has_tpl = bool(getattr(tok, "chat_template", None))
            for r in rows:
                if "answer" not in r and "completion" in r:   # RL reads a reference answer
                    r["answer"] = D.final_answer(r.pop("completion"))
                if has_tpl:   # TRL applies the chat template to conversational prompts
                    turns = r.pop("prompt_messages", None) or [{"role": "user", "content": r["prompt"]}]
                    if r.get("system") and not any(t["role"] == "system" for t in turns):
                        turns = [{"role": "system", "content": r["system"]}] + turns
                    r["prompt"] = turns
                r.pop("system", None)
                r.pop("prompt_messages", None)
        else:
            for r in rows:
                r.pop("prompt_messages", None)
        if conversational_prompt and params.get('length_policy') == 'drop':
            from .encoding import prompt_tokens
            token_rows = prompt_tokens(params.get('method') or 'grpo', [r['prompt'] for r in rows], tok)
            limit = int(params.get('max_length') or 1024)
            rows = [r for r, ids in zip(rows, token_rows) if len(ids) <= limit]
            if not rows:
                raise ValueError('The length policy drops every prompt. Raise the sequence length.')
        if want == "preference":
            for r in rows:   # TRL's preference trainers take the system prompt inside the prompt text
                if r.get("system"):
                    r["prompt"] = f"{r.pop('system')}\n\n{r['prompt']}"
                r.pop("system", None)
        tr, ev = _split(rows, eval_mode, seed, float(params.get("eval_fraction", 0.1)))
        msg = (f"✓ {len(rows)} {D.DATA_KINDS[want]['label'].lower()} rows from "
               f"{D.DATA_KINDS.get(kind, {}).get('label', kind).lower()} data" + (f" · {len(ev)} held out" if ev else ""))
        return tr, ev, msg
    return make


def _common(ctx, **extra):
    kw = dict(ctx["config"])
    kw.pop("evaluation_strategy", None)
    kw.update({k: v for k, v in extra.items() if v is not None})
    return kw


# ── preference ─────────────────────────────────────────────────────────────────────────────────────────────────────
def _orpo(ctx):
    from trl.experimental.orpo import ORPOConfig, ORPOTrainer
    p = ctx["params"]
    args = _cfg(ORPOConfig, _common(ctx, beta=float(p.get("beta", 0.1)), max_length=ctx["max_length"]))
    ctx["log"].append(f"✓ ORPO · λ={args.beta} · no reference model")
    return _trainer(ORPOTrainer, ctx, args=args)


def _cpo(ctx):
    from trl.experimental.cpo import CPOConfig, CPOTrainer
    p = ctx["params"]
    loss = p.get("cpo_loss", "sigmoid")
    kw = _common(ctx, beta=float(p.get("beta", 0.1)), loss_type=loss, cpo_alpha=float(p.get("cpo_alpha", 1.0)),
                 max_length=ctx["max_length"])
    if loss == "simpo":
        kw["simpo_gamma"] = float(p.get("simpo_gamma", 0.5))
    args = _cfg(CPOConfig, kw)
    ctx["log"].append(f"✓ CPO · loss={loss} · β={args.beta} · α={args.cpo_alpha}" + (f" · γ={args.simpo_gamma}" if loss == "simpo" else ""))
    return _trainer(CPOTrainer, ctx, args=args)


def _kto(ctx):
    from trl import KTOConfig, KTOTrainer
    p = ctx["params"]
    ds = ctx["train_ds"]
    good = sum(bool(x) for x in ds["label"])
    bad = len(ds) - good
    dw, uw = float(p.get("kto_desirable", 1.0)), float(p.get("kto_undesirable", 1.0))
    kw = _common(ctx, beta=float(p.get("beta", 0.1)), desirable_weight=dw, undesirable_weight=uw, max_length=ctx["max_length"])
    if int(kw.get("per_device_train_batch_size", 1)) < 2:   # KTO's KL baseline comes from mismatched pairs in a batch
        acc = int(kw.get("gradient_accumulation_steps", 1))
        kw["per_device_train_batch_size"], kw["gradient_accumulation_steps"] = 2, max(1, acc // 2)
        ctx["log"].append(f"⚙️ KTO needs ≥ 2 rows per pass: batch 2 × accumulate {kw['gradient_accumulation_steps']}")
    args = _cfg(KTOConfig, kw)
    # KTO's paper keeps (λ_D·n_D)/(λ_U·n_U) within [1, 4/3]; say so when the weights put it outside
    ratio = (dw * good) / max(uw * bad, 1e-9)
    hint = "" if 1.0 <= ratio <= 4 / 3 or not bad else f" · ⚠️ weighted good:bad = {ratio:.2f} (paper: 1–1.33)"
    ctx["log"].append(f"✓ KTO · β={args.beta} · {good} good / {bad} bad rows{hint}")
    return _trainer(KTOTrainer, ctx, args=args, ref_model=None)


# ── online RL ──────────────────────────────────────────────────────────────────────────────────────────────────────
def _reward_funcs(p: dict):
    funcs = R.resolve(p.get("rewards") or [], p.get("reward_file") or "")
    wrapped = []
    for name, f in funcs.items():
        def g(prompts, completions, _f=f, **kw):
            return [float(x) for x in _f(prompts, completions, answer=kw.pop("answer", None), **kw)]
        g.__name__ = name
        wrapped.append(g)
    return wrapped, R.weights(p.get("reward_weights", ""), len(wrapped))


def _group_batch(ctx, cfg_kw: dict, g: int):
    """Each optimizer step must hold whole groups: batch × accumulation divisible by the group size."""
    b, acc = int(cfg_kw.get("per_device_train_batch_size", 1)), int(cfg_kw.get("gradient_accumulation_steps", 1))
    if (b * acc) % g:
        acc = max(1, math.ceil(g / b)) if g >= b else acc
        if (b * acc) % g:
            b, acc = g, 1
        ctx["log"].append(f"⚙️ batch {b} × accumulate {acc} so each step holds whole groups of {g}")
    cfg_kw["per_device_train_batch_size"], cfg_kw["gradient_accumulation_steps"] = b, acc
    cfg_kw["per_device_eval_batch_size"] = g


def _grpo(ctx):
    from trl import GRPOConfig, GRPOTrainer
    p = ctx["params"]
    g = int(p.get("group_size", 4))
    funcs, w = _reward_funcs(p)
    kw = _common(ctx, num_generations=g, max_completion_length=int(p.get("max_completion", 256)),
                 beta=float(p.get("kl_beta", 0.0)), loss_type=p.get("grpo_loss", "grpo"),
                 epsilon=float(p.get("clip_eps", 0.2)), temperature=float(p.get("gen_temperature", 0.8)),
                 reward_weights=w)
    if float(p.get("clip_eps_high") or 0) > 0:
        kw["epsilon_high"] = float(p["clip_eps_high"])
    _group_batch(ctx, kw, g)
    args = _cfg(GRPOConfig, kw)
    ctx["log"].append(f"✓ GRPO · {args.loss_type} · G={g} · rewards={[f.__name__ for f in funcs]} · KL β={args.beta}")
    return _trainer(GRPOTrainer, ctx, args=args, reward_funcs=funcs)


def _rloo(ctx):
    from trl import RLOOConfig, RLOOTrainer
    p = ctx["params"]
    g = int(p.get("group_size", 4))
    funcs, w = _reward_funcs(p)
    kw = _common(ctx, num_generations=g, max_completion_length=int(p.get("max_completion", 256)),
                 beta=float(p.get("kl_beta", 0.0)), temperature=float(p.get("gen_temperature", 0.8)), reward_weights=w)
    _group_batch(ctx, kw, g)
    args = _cfg(RLOOConfig, kw)
    ctx["log"].append(f"✓ RLOO · k={g} · rewards={[f.__name__ for f in funcs]} · KL β={args.beta}")
    return _trainer(RLOOTrainer, ctx, args=args, reward_funcs=funcs)


# ── reward models ──────────────────────────────────────────────────────────────────────────────────────────────────
def _pad(ctx):
    tok, model = ctx["tok"], ctx["model"]
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    base.config.pad_token_id = tok.pad_token_id


def _reward(ctx):
    from trl import RewardConfig, RewardTrainer
    p = ctx["params"]
    _pad(ctx)
    args = _cfg(RewardConfig, _common(ctx, max_length=ctx["max_length"],
                                      center_rewards_coefficient=float(p.get("center_rewards") or 0) or None))
    ctx["log"].append("✓ Reward model · scalar head on the last token · Bradley–Terry loss")
    return _trainer(RewardTrainer, ctx, args=args)


def _prm_dataset(raw_ds, tok=None, seed=42, eval_mode="None", params=None):
    """Step-labelled rows → token-classification rows: a label on the last token of every step, -100 elsewhere."""
    params = params or {}
    rows, _ = _rows(raw_ds, params, "stepwise")
    sep = (params.get("step_separator") or "\\n").encode().decode("unicode_escape")
    max_len = int(params.get("max_length", 1024))
    out = []
    for r in rows:
        ids = tok(r["prompt"], add_special_tokens=True)["input_ids"] if r["prompt"] else []
        labels = [-100] * len(ids)
        for step, ok in zip(r["completions"], r["labels"]):
            s = tok(step + sep, add_special_tokens=False)["input_ids"]
            if not s:
                continue
            ids += s
            labels += [-100] * (len(s) - 1) + [int(bool(ok))]
        if len(ids) > max_len:
            policy = params.get('length_policy') or 'keep_end'
            if policy == 'drop':
                continue
            sl = slice(None, max_len) if policy == 'keep_start' else slice(-max_len, None)
            ids, labels = ids[sl], labels[sl]
        if any(x != -100 for x in labels):
            out.append({"input_ids": ids, "attention_mask": [1] * len(ids), "labels": labels})
    tr, ev = _split(out, eval_mode, seed, float(params.get("eval_fraction", 0.1)))
    return tr, ev, f"✓ {len(out)} step-labelled rows ({sum(l != -100 for x in out for l in x['labels'])} step labels)"


def _prm(ctx):
    from transformers import DataCollatorForTokenClassification, Trainer, TrainingArguments
    _pad(ctx)
    kw = _common(ctx)
    kw["remove_unused_columns"] = False
    args = _cfg(TrainingArguments, kw)
    ctx["log"].append("✓ Process reward model · correct/incorrect label at the end of every step")
    return _trainer(Trainer, ctx, args=args, data_collator=DataCollatorForTokenClassification(ctx["tok"]))


def install() -> None:
    from .compat import install_quanto_unpack, install_remote_code
    install_remote_code()
    install_quanto_unpack()
    from transformers import AutoModelForCausalLM
    load0 = AutoModelForCausalLM.from_pretrained
    def load(repo, *a, **kw):
        from bistro.prequant import detect_prequantized, load_prequantized
        found = detect_prequantized(str(repo), kw.get('token'))
        if found:
            if found[0] not in ('quanto', 'legacy_quanto'):
                raise ValueError('This saved quantization kernel is for inference. Choose a Quanto checkpoint to train adapters as loaded.')
            model, label = load_prequantized(str(repo), kw.get('token'))
            model._bistro_prequantized = label
            return model
        return load0(repo, *a, **kw)
    AutoModelForCausalLM.from_pretrained = load
    from bistro import trainer as T
    from transformers import AutoModelForSequenceClassification, AutoModelForTokenClassification
    heads = ["score", "classifier", "v_head"]
    T.METHOD_HOOKS.update({
        "ORPO": {"dataset": _dataset("preference"), "build": _orpo},
        "CPO": {"dataset": _dataset("preference"), "build": _cpo},
        "KTO": {"dataset": _dataset("unpaired"), "build": _kto},
        "GRPO": {"dataset": _dataset("prompt_answer", conversational_prompt=True), "build": _grpo},
        "RLOO": {"dataset": _dataset("prompt_answer", conversational_prompt=True), "build": _rloo},
        "REWARD": {"dataset": _dataset("preference"), "build": _reward, "model_cls": AutoModelForSequenceClassification,
                   "model_kw": {"num_labels": 1}, "task_type": "SEQ_CLS", "head_modules": heads},
        "PRM": {"dataset": _prm_dataset, "build": _prm, "model_cls": AutoModelForTokenClassification,
                "model_kw": {"num_labels": 2}, "task_type": "TOKEN_CLS", "head_modules": heads},
    })
