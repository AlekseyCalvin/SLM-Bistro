"""Tuning advisor, switched from the masthead (off · advise · auto) and shown as a dismissible note: when a setting changes, documented couplings either advise
(list what else should change and why) or, in `auto`, also set the coupled controls. A rule only acts on the
controls it couples to the one just changed, so a manual override is never fought back.

Each tip names its source: model cards and generation configs, the papers that introduced a method, or the
reference libraries' defaults (Transformers, TRL, PEFT, SAELens, dictionary_learning, Nano-NLA)."""
from __future__ import annotations

import re

import html as _html
import math
import time
from dataclasses import dataclass
from typing import Any, Callable

import gradio as gr

from ..config import BF16_DECODE_SLOWER, DEVICE

MODES = ["advise", "auto", "off"]
MODE_ID = "nx-adv-mode"   # hidden Textbox the masthead switch writes into (theme.HEAD)
_MODE = None


@dataclass
class Tip:
    text: str
    src: str = ""
    key: str | None = None      # control to set
    value: Any = None


class Advisor:
    """Rules see every watched value. A rule speaks after a change to one of its trigger keys (or when the mode
    switches); a `sticky` rule also flags its standing conflict when the control it couples to is edited (advice
    only: a direct edit is never overwritten). Tips already satisfied stay silent."""

    def __init__(self, name: str):
        self.name = name
        self.comps: dict[str, Any] = {}
        self.rules: list[tuple[tuple[str, ...], bool, Callable[[dict], list[Tip]]]] = []

    def watch(self, **comps):
        self.comps.update({k: c for k, c in comps.items() if c is not None})

    def rule(self, *on: str, sticky: bool = False):
        def deco(fn):
            self.rules.append((tuple(on), sticky, fn))
            return fn
        return deco

    def evaluate(self, mode: str, vals: dict[str, Any], changed: str):
        v = dict(vals)
        tips, ups = [], {}
        for on, sticky, fn in self.rules:
            hit = changed in on or changed == "__mode__"
            if not (hit or sticky):
                continue
            try:
                got = fn(v) or []
            except Exception:
                continue
            for t in got:
                if t is None or not (hit or t.key == changed):
                    continue
                settable = t.key in self.comps and t.value is not None
                if settable and _same(v.get(t.key), t.value):
                    continue
                applied, old = False, None
                if mode == "auto" and settable and changed in on and t.key != changed:
                    old = v.get(t.key)
                    v[t.key] = ups[t.key] = t.value
                    applied = True
                tips.append((t, applied, old))
        return tips, ups

    def render(self, tips) -> str:
        if not tips:
            return ""
        rows, seen = [], set()
        for t, applied, old in tips:
            sig = (t.text, t.key, str(t.value))
            if sig in seen:
                continue
            seen.add(sig)
            lab = getattr(self.comps.get(t.key), "label", None) or t.key or ""
            if applied:
                head = f"✓ <b>{_html.escape(lab)}</b> {_html.escape(_show(old))} → <b>{_html.escape(_show(t.value))}</b>"
            elif t.key and t.value is not None:
                head = f"→ <b>{_html.escape(lab)}</b> = <b>{_html.escape(_show(t.value))}</b>"
            else:
                head = "·"
            body = (" · " if head != "·" else " ") + _html.escape(t.text) if t.text else ""
            src = f' <span class="nx-dim">[{_html.escape(t.src)}]</span>' if t.src else ""
            rows.append(f"{head}{body}{src}")
        # the timestamp makes a repeated note re-render after it was dismissed
        return (f'<div class="nx-advice" data-t="{time.time():.3f}"><button class="nx-adv-x" aria-label="dismiss">×</button>'
                '<span class="nx-adv-h">advisor</span>' + "<br>".join(rows) + "</div>")

    def wire(self, mode_comp, box, extra_triggers: dict[str, tuple[Any, Callable[[], bool] | None]] | None = None):
        """One `.input` listener per watched control (user edits only, so applied values never cascade back into
        the advisor), plus optional (component, gate) triggers fired on `.change` when the gate allows."""
        keys = list(self.comps)
        comps = [self.comps[k] for k in keys]
        idle = lambda: [gr.update()] * (len(keys) + 1)

        def make(changed, gate=None):
            def fn(mode, *vals):
                # "<mode>~quiet" is the masthead restoring a saved mode on page load: adopt it without a note
                mode, _, quiet = (mode or "advise").partition("~")
                if (gate is not None and not gate()) or (quiet and changed == "__mode__"):
                    return idle()
                if mode == "off":
                    return [""] + [gr.update() for _ in keys]
                tips, ups = self.evaluate(mode, dict(zip(keys, vals)), changed)
                return [self.render(tips)] + [gr.update(value=ups[k]) if k in ups else gr.update() for k in keys]
            return fn

        kw = dict(queue=False, show_progress="hidden", api_name=False)
        for k, c in zip(keys, comps):
            ev = getattr(c, "input", None) or getattr(c, "change", None)
            if ev is not None:
                ev(make(k), [mode_comp] + comps, [box] + comps, **kw)
        for k, (c, gate) in (extra_triggers or {}).items():
            c.change(make(k, gate), [mode_comp] + comps, [box] + comps, **kw)
        mode_comp.change(make("__mode__"), [mode_comp] + comps, [box] + comps, **kw)


def _same(a, b) -> bool:
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return math.isclose(float(a), float(b), rel_tol=1e-6, abs_tol=1e-12)
    return a == b


def _show(v) -> str:
    if isinstance(v, float):
        return f"{v:.3g}"
    return str(v)


def mount():
    """The one hidden mode box every tab's advisor reads; placed once, before the tabs."""
    global _MODE
    _MODE = gr.Textbox(value="advise", elem_id=MODE_ID, elem_classes=["nx-hidden"], show_label=False, container=False)
    return _MODE


def bar():
    """(shared mode box, this tab's floating advice note): the note takes no layout and shows only while the
    tab is open and has advice."""
    return _MODE or mount(), gr.HTML("", elem_classes=["nx-adv-float"])


def model_loaded_gate():
    """True once per newly loaded model (the status box also changes on every generation)."""
    seen = {"key": None}

    def gate():
        try:
            from ..engine import ENGINE

            key = ENGINE.current_key
        except Exception:
            return False
        if not key or key == seen["key"]:
            return False
        seen["key"] = key
        return True
    return gate


# ── shared facts ─────────────────────────────────────────────────────────────

def current_repo() -> str:
    try:
        from ..engine import ENGINE

        b = ENGINE.current
        return (getattr(b, "repo_id", "") or "") if b is not None else ""
    except Exception:
        return ""


def d_model() -> int:
    try:
        from ..engine import ENGINE
        from ..interp.hooks import locate

        b = ENGINE.current
        return int(locate(b.model).d_model) if b is not None and getattr(b, "model", None) is not None else 0
    except Exception:
        return 0


def loaded_model_type() -> str:
    try:
        from ..engine import ENGINE

        return str(getattr(ENGINE.current, "model_type", "") or "").lower()
    except Exception:
        return ""


def loaded_dtype() -> str:
    try:
        from ..engine import ENGINE

        return str(getattr(ENGINE.current, "dtype_str", "") or "")
    except Exception:
        return ""


def current_quant() -> str:
    try:
        from ..engine import ENGINE

        return str(getattr(ENGINE.current, "quant_mode", "") or "")
    except Exception:
        return ""


def gen_config() -> dict[str, Any]:
    try:
        from ..engine import ENGINE

        b = ENGINE.current
        gc = getattr(getattr(b, "model", None), "generation_config", None)
        return gc.to_dict() if gc is not None else {}
    except Exception:
        return {}


def _f(v, d=0.0) -> float:
    try:
        return float(v)
    except (TypeError, ValueError):
        return d


# ── BISTRO · INFERENCE ───────────────────────────────────────────────────────

def bistro_rules(A: Advisor, model_names: dict[str, str]):
    def repo(v):
        r = (v.get("custom_repo") or "").strip()
        return r or model_names.get(v.get("model_choice") or "", "") or current_repo()

    @A.rule("__model__")
    def model_defaults(v):
        gc = gen_config()
        if not gc or "qwen3" in current_repo().lower() or loaded_model_type().startswith("qwen3"):
            return []
        tips = []
        if gc.get("do_sample") is False:
            tips.append(Tip("the model's generation config decodes greedily", "generation_config.json", "do_sample", False))
        for k, key in (("temperature", "temperature"), ("top_p", "top_p"), ("top_k", "top_k"), ("min_p", "min_p"),
                       ("repetition_penalty", "repetition_penalty")):
            val = gc.get(k)
            if val is not None and not (k == "top_k" and int(val) == 50) and not (k == "temperature" and float(val) == 1.0
                                                                                  and gc.get("do_sample") is None):
                tips.append(Tip(f"{k} recommended by the model's authors", "generation_config.json", key,
                                int(val) if k == "top_k" else round(float(val), 4)))
        return tips

    @A.rule("reasoning_mode", "__model__", "model_choice", "custom_repo")
    def qwen3(v):
        r = repo(v)
        if "qwen3" not in r.lower() and not (r == current_repo() and loaded_model_type().startswith("qwen3")):
            return []
        think = v.get("reasoning_mode") != "off"
        src = "Qwen3 model card · best practices"
        if think:
            return [Tip("thinking mode", src, "temperature", 0.6), Tip("thinking mode", src, "top_p", 0.95),
                    Tip("thinking mode", src, "top_k", 20), Tip("thinking mode (greedy decoding loops)", src, "min_p", 0.0),
                    Tip("thinking needs room before the answer (card: up to 32k tokens)", src, "max_new_tokens", 2048)
                    if _f(v.get("max_new_tokens")) < 1024 else None]
        return [Tip("non-thinking mode", src, "temperature", 0.7), Tip("non-thinking mode", src, "top_p", 0.8),
                Tip("non-thinking mode", src, "top_k", 20), Tip("non-thinking mode", src, "min_p", 0.0)]

    @A.rule("num_beams", sticky=True)
    def beams(v):
        if int(_f(v.get("num_beams"), 1)) <= 1:
            return []
        src = "Transformers · How to generate text"
        out = [Tip("plain beam search is deterministic; sampling knobs stop mattering", src, "do_sample", False),
               Tip("Length Penalty only acts with beams (> 0 favours longer outputs)", src)]
        if int(_f(v.get("no_repeat_ngram"))) == 0:
            out.append(Tip("beams repeat phrases without an n-gram block (blog uses 2)", src, "no_repeat_ngram", 2))
        return out

    @A.rule("penalty_alpha", sticky=True)
    def contrastive(v):
        if _f(v.get("penalty_alpha")) <= 0:
            return []
        src = "Su & Collier 2022 · contrastive search (α 0.6, k 4)"
        out = [Tip("contrastive search runs without beams", src, "num_beams", 1),
               Tip("contrastive search is deterministic", src, "do_sample", False)]
        if not 2 <= int(_f(v.get("top_k"))) <= 10:
            out.append(Tip("candidate set of the degeneration penalty", src, "top_k", 4))
        return out

    @A.rule("dola_layers", sticky=True)
    def dola(v):
        if (v.get("dola_layers") or "none") == "none":
            return []
        src = "Transformers docs · DoLa (Chuang et al. 2024)"
        return [Tip("DoLa is used with greedy decoding", src, "do_sample", False),
                Tip("recommended with DoLa to curb repetition", src, "repetition_penalty", 1.2),
                Tip("not recommended for small models such as GPT-2 (gains appear at ≥ 7B)", src)]

    @A.rule("min_p", sticky=True)
    def minp(v):
        if _f(v.get("min_p")) <= 0:
            return []
        src = "Nguyen et al. 2024 · min-p sampling (0.05–0.1)"
        out = [Tip("min-p replaces the other truncations", src, "top_p", 1.0),
               Tip("min-p replaces the other truncations", src, "top_k", 0)]
        if _f(v.get("temperature"), 1.0) < 0.7:
            out.append(Tip("min-p is designed for creative temperatures (≈ 1–1.5)", src, "temperature", 1.0))
        return out

    @A.rule("typical_p", sticky=True)
    def typical(v):
        if _f(v.get("typical_p"), 1.0) >= 1.0:
            return []
        src = "Meister et al. 2022 · locally typical sampling (τ ≈ 0.2–0.95)"
        return [Tip("typical sampling replaces nucleus / top-k", src, "top_p", 1.0),
                Tip("typical sampling replaces nucleus / top-k", src, "top_k", 0)]

    @A.rule("guidance_scale", sticky=True)
    def cfg(v):
        if _f(v.get("guidance_scale"), 1.0) <= 1.0:
            return []
        return [Tip("γ = 1.5 is the paper's default; each token costs two forward passes; a Negative Prompt sharpens it",
                    "Sanchez et al. 2023 · classifier-free guidance for LMs")]

    @A.rule("prompt_lookup", sticky=True)
    def pld(v):
        if int(_f(v.get("prompt_lookup"))) <= 0:
            return []
        src = "Saxena 2023 · prompt lookup decoding (Transformers default 10)"
        return [Tip("speculative drafting runs without beams", src, "num_beams", 1),
                Tip("pays off when the answer copies from the prompt (summaries, QA, code edits)", src)]

    @A.rule("spec_mode", "spec_repo", "spec_tokens", sticky=True)
    def spec(v):
        mode = v.get("spec_mode") or "off"
        if mode == "off":
            return []
        src = "Leviathan et al. 2023 · speculative decoding verifies one sequence"
        out = [Tip("speculative decoding runs without beams", src, "num_beams", 1),
               Tip("one draft source at a time", src, "prompt_lookup", 0)]
        r = (v.get("spec_repo") or "").lower()
        drafter = any(t in r for t in ("dflash", "dspark", "dflare"))
        if mode.startswith("block") and not drafter:
            out.append(Tip("block drafters are DFlash / DSpark / DFlash2 / DFlare checkpoints trained for the loaded model",
                           "vLLM speculators · DFlash-family drafters"))
        if mode == "draft model" and drafter:
            out.append(Tip("that repo is a block drafter, not a standalone LM", "vLLM speculators · DFlash-family drafters",
                           "spec_mode", "block drafter (DFlash · DSpark · DFlash2 · DFlare)"))
        q = current_quant()
        bench = "Space Xeon, math prompt, Qwen3-1.7B + DFlash2: bf16 3.2 → 1.7, dynamic_fp16 4.2 → 9.4 (identical text), dynamic_int8 7.5 → 13.4 tok/s (text differs)"
        if DEVICE == "cpu" and BF16_DECODE_SLOWER and "bfloat16" in loaded_dtype() and q in ("", "none"):
            out.append(Tip("this CPU emulates bf16, so checking k drafted tokens costs about k decode steps; fp16 weights with "
                           "float32 math verify them at about the price of one, with the exact output of plain decoding",
                           bench, "quant_choice", "dynamic_fp16"))
        if DEVICE == "cpu" and mode.startswith("block") and int(_f(v.get("spec_tokens"))) == 0:
            out.append(Tip("on CPU each extra drafted token lengthens the verification pass; past the usual accepted run it "
                           "only costs time", "Space Xeon, Qwen3-1.7B + DFlash2 (dynamic_fp16): 7 → 4 drafts, chat 4.0 → 4.3 tok/s",
                           "spec_tokens", 4))
        fbgemm_plan = q.startswith("plan[") and ("act auto" in q or "per-tensor" in q) and \
            re.search(r"(attn|mlp|moe|head|vis|other) int8", q) is not None
        if q.startswith("dynamic_int8") or fbgemm_plan:
            out.append(Tip("dynamic_int8 scales activations once per pass, so a k-token check rounds differently from k single "
                           "steps: fastest, but the text can differ from plain decoding; dynamic_fp16 keeps it exact", bench))
        return out

    @A.rule("rope_mode", sticky=True)
    def rope(v):
        if (v.get("rope_mode") or "none") == "none" or _f(v.get("rope_factor"), 1.0) > 1.0:
            return []
        return [Tip("factor = target context / trained context", "Transformers · RoPE scaling", "rope_factor", 2.0)]

    @A.rule("repetition_penalty", sticky=True)
    def rep(v):
        if _f(v.get("repetition_penalty"), 1.0) <= 1.3:
            return []
        return [Tip("penalties above ≈ 1.2 distort fluent text", "Keskar et al. 2019 · CTRL (1.2)", "repetition_penalty", 1.2)]

    @A.rule("quant_choice")
    def float8(v):
        if "float8" not in str(v.get("quant_choice") or "") or DEVICE != "cpu":
            return []
        src = "optimum-quanto qbytes_mm: CPU kernels for int8 weights only (600M model, 2 vCPU: float8 0.4 · quanto_int8 4.8 tok/s)"
        return [Tip("float8 has no CPU matmul kernel: each token converts every weight back to bf16; quanto_int8 keeps 1-byte "
                    "weights with a fused kernel", src, "quant_choice", "quanto_int8")]

    @A.rule("__model__", sticky=True)
    def noln(v):
        if "gpt2_noln" not in repo(v).lower() or v.get("dtype_choice") == "float32":
            return []
        if "gpt2_noln" in current_repo().lower() and "float32" in loaded_dtype():
            return []
        return [Tip("its LayerNorms are disabled by ε = 1e12 and gains of 1e6, which bf16 rounds; load in float32",
                    "apollo-research/gpt2_noLN card", "dtype_choice", "float32")]


# ── ATELIER · TRAINING ───────────────────────────────────────────────────────

def trainer_rules(A: Advisor):
    @A.rule("lora_r")
    def alpha(v):
        r = int(_f(v.get("lora_r"), 16))
        if "QLoRA" in str(v.get("peft_method")):
            return []
        return [Tip("α = 2r keeps the update scale α/r = 2 as r changes", "LoRA practice (Raschka 2023; Unsloth docs)",
                    "lora_alpha", int(min(128, max(4, 2 * r))))]

    @A.rule("peft_method")
    def peft(v):
        m = str(v.get("peft_method") or "")
        if m.startswith("QLoRA"):
            s = "Dettmers et al. 2023 · QLoRA (≤ 13B: r 64, α 16, dropout 0.1, lr 2e-4)"
            return [Tip("QLoRA recipe", s, "lora_r", 64), Tip("QLoRA recipe", s, "lora_alpha", 16),
                    Tip("QLoRA recipe", s, "lora_dropout", 0.1), Tip("QLoRA recipe", s, "lr", 2e-4)]
        if m.startswith("IA3"):
            return [Tip("(IA)³ rescales activations and needs a larger step", "Liu et al. 2022 · T-Few (lr 3e-3)", "lr", 3e-3)]
        if m.startswith("Full"):
            return [Tip("full fine-tuning moves every weight; keep the step small", "TRL SFTConfig default", "lr", 2e-5)]
        if m in ("LoRA", "DoRA") and _f(v.get("lr")) < 5e-5:
            return [Tip("adapters train at larger rates than full fine-tuning", "PEFT / QLoRA practice", "lr", 2e-4)]
        return []

    @A.rule("trainer_type", "peft_method")
    def method(v):
        t = str(v.get("trainer_type") or "")
        full = str(v.get("peft_method") or "").startswith("Full")
        if t == "DPO":
            return [Tip("KL strength of the implicit reward", "Rafailov et al. 2023 · DPO (β 0.1)", "dpo_beta", 0.1),
                    Tip("preference tuning uses far smaller steps than SFT",
                        "alignment-handbook Zephyr recipes (full 5e-7, adapters 5e-6)", "lr", 5e-7 if full else 5e-6),
                    Tip("warm-up for stability", "alignment-handbook", "warmup_ratio", 0.1)]
        if t.startswith("DFT"):
            s = "Wu et al. 2025 · DFT"
            return [Tip("the paper's rates", s + " (AdamW lr 5e-5, also with LoRA r 8 α 16; 1e-4 tied best in its lr sweep; "
                        "cosine, warm-up 0.1)", "lr", 5e-5 if full else 1e-4),
                    Tip("", s, "scheduler", "cosine"), Tip("", s, "warmup_ratio", 0.1),
                    Tip("loss on the answer tokens only, as in the paper's SFT setup", s, "train_on_responses_only", True),
                    Tip("gains come where many answers are valid (chain-of-thought math, code); on factual QA plain SFT won "
                        "(NQ 36.6 vs 30.1 %), since DFT reinforces what the model already finds likely", s),
                    Tip("per-token loss −p·log p peaks at p = 1/e: it sits far below SFT's and can rise while the model learns; "
                        "follow token accuracy", s)]
        if t.startswith("CPT"):
            lr = _f(v.get("lr"), 5e-5)
            return [Tip("teach new vocabulary statistics through the embeddings and head", "Unsloth · continued pretraining",
                        "train_embeddings_lm_head", True),
                    Tip("embeddings at 2–10× below the body's rate", "Unsloth · continued pretraining",
                        "embedding_lr", float(f"{lr / 10:.2g}"))]
        return []

    @A.rule("ref_free_dpo", sticky=True)
    def reffree(v):
        if not v.get("ref_free_dpo"):
            return []
        return [Tip("no reference model, nothing to precompute", "TRL DPOConfig", "precompute_ref", False)]

    @A.rule("optim")
    def optim(v):
        o = str(v.get("optim") or "").split()[0].lower()
        lr, wd = _f(v.get("lr"), 2e-4), _f(v.get("weight_decay"), 0.01)
        if o in ("lion", "tiger"):
            s = "Chen et al. 2023 · Lion (lr 3–10× smaller, weight decay 3–10× larger)"
            return [Tip("sign updates are larger than Adam's", s, "lr", float(f"{lr / 5:.2g}")),
                    Tip("keep lr · λ constant", s, "weight_decay", min(0.2, round(wd * 5, 3)))]
        if o in ("prodigy", "dadaptadam", "dadaptlion"):
            return [Tip("the step size is estimated; lr is a multiplier", "Mishchenko & Defazio 2024 · Prodigy / D-Adaptation",
                        "lr", 1.0)]
        if o.startswith("schedulefree"):
            return [Tip("schedule-free optimizers replace the LR schedule", "Defazio et al. 2024 · schedule-free",
                        "scheduler", "constant")]
        if o in ("muon", "adamuon", "normuon"):
            return [Tip("Muon orthogonalises 2-D updates (reference lr 0.02 for matrices); here one rate serves the "
                        "AdamW-updated vectors too, so stay near AdamW rates", "Jordan 2024 · Muon")]
        if o == "adafactor":
            return [Tip("fixed-rate Adafactor", "Transformers Adafactor docs (lr 1e-3, relative_step off)", "lr", 1e-3)]
        if o == "sophiag":
            return [Tip("clipped Hessian-preconditioned steps", "Liu et al. 2023 · Sophia", "lr", 2e-4)]
        if o == "also":
            s = "Feoktistov et al. 2025 · ALSO"
            out = [Tip("its decay τθ is an L2 term inside the Adam step, not decoupled",
                       s + " (α = 1; τ tuned 1e-6–1e-2, reference code 1e-3)", "weight_decay", 0.001)]
            if v.get("packing"):
                out.append(Tip("π weights whole rows; packed sequences mix them", s, "packing", False))
            if str(v.get("trainer_type") or "") == "DPO":
                out.append(Tip("on DPO only the θ step runs (π needs per-row SFT-family losses)", s))
            elif _f(v.get("num_epochs"), 1.0) <= 1.0:
                out.append(Tip("a row's weight moves only when the row comes back: give π a second epoch (Max Steps 0)", s))
            return out
        if o == "galore":
            return [Tip("low-rank projected updates are scaled down; the paper uses a larger base rate",
                        "Zhao et al. 2024 · GaLore (lr 0.01, scale 0.25)")]
        if o in ("ademamix", "simplifiedademamix"):
            return [Tip("the slow EMA needs long warm-up of α and β₃", "Pagliardini et al. 2024 · AdEMAMix")]
        return []

    @A.rule("scheduler", sticky=True)
    def sched(v):
        s = str(v.get("scheduler") or "").split()[0]
        o = str(v.get("optim") or "").lower()
        out = []
        if s == "warmup_stable_decay":
            out.append(Tip("short warm-up, long plateau, decay over the last 10–20 %", "Hu et al. 2024 · MiniCPM (WSD)",
                           "warmup_ratio", 0.02))
        if o.startswith("schedulefree") and s != "constant":
            out.append(Tip("a schedule on top of a schedule-free optimizer double-counts", "Defazio et al. 2024",
                           "scheduler", "constant"))
        return out

    @A.rule("neftune", sticky=True)
    def nef(v):
        if _f(v.get("neftune")) <= 0:
            return []
        return [Tip("embedding noise α ∈ {5, 10, 15}; 5 is the safe start", "Jain et al. 2023 · NEFTune")]

    @A.rule("packing", "train_on_responses_only", sticky=True)
    def pack(v):
        if not v.get("packing"):
            return []
        return [Tip("packed rows share one attention window unless a variable-length kernel isolates them (not on CPU "
                    "eager attention)", "TRL docs · packing")]

    @A.rule("save_steps", "max_steps", sticky=True)
    def saves(v):
        ms, ss = int(_f(v.get("max_steps"))), int(_f(v.get("save_steps")))
        if ms > 0 and ss > ms:
            return [Tip("no checkpoint would be written before the run ends", "", "save_steps", max(1, ms // 2))]
        return []


# ── SAE · COANALYSIS ─────────────────────────────────────────────────────────

def sae_rules(A: Advisor):
    from ..interp.sae_train import TOPK_FAMILY, auto_lr

    @A.rule("t_arch", "t_jump")
    def jump(v):
        if v.get("t_arch") != "jumprelu":
            return []
        m = v.get("t_jump")
        if m == "tanh":
            s = "SAELens docs · Anthropic Jan-2025 tanh recipe"
            return [Tip("tanh recipe", s, "t_bw", 2.0), Tip("tanh recipe", s, "t_theta", 0.1), Tip("tanh recipe", s, "t_lam", 5.0),
                    Tip("pre-activation loss revives dead latents", s, "t_preact", 3e-6), Tip("tanh recipe", s, "t_ste", True),
                    Tip("sparsity warm-up over all steps", s, "t_swarm", 1.0),
                    Tip("Anthropic's settings assume this scaling", s, "t_norm", "expected_average_only_in")]
        if m in ("step", "quadratic"):
            s = "SAELens docs · DeepMind step / Gemma Scope 2 quadratic"
            out = [Tip("narrow kernel", s, "t_bw", 0.01), Tip("small θ₀", s, "t_theta", 0.01), Tip("", s, "t_lam", 5.0),
                   Tip("STE to the threshold only (DeepMind)", s, "t_ste", False), Tip("", s, "t_preact", 0.0)]
            if m == "step":
                out.append(Tip("the step loss needs ≈ 2B tokens; on short CPU runs raise bandwidth and θ₀ if L0 stalls", s))
            else:
                out.append(Tip("Active Latents k is the target L0", s))
            return out
        if m == "target":
            s = "dictionary_learning JumpReluTrainer"
            return [Tip("", s, "t_bw", 0.001), Tip("", s, "t_theta", 0.001), Tip("Adam β = (0, 0.999)", s, "t_beta1", 0.0),
                    Tip("", s, "t_lam", 1.0), Tip("", s, "t_lr", 7e-5), Tip("", s, "t_norm", "unit_mean_squared_norm"),
                    Tip("Active Latents k is the target L0", s)]
        return []

    @A.rule("t_arch")
    def arch(v):
        a = v.get("t_arch")
        if a in TOPK_FAMILY:
            out = [Tip("sparsity is structural (k); λ is unused", "Gao et al. 2024; SAELens")]
            if _f(v.get("t_lr")) > 0:
                out.append(Tip(f"source rate 2e-4/√(d_sae/2¹⁴) = {auto_lr(a, int(_f(v.get('t_dsae'), 4096))):.2e} "
                               "(0 = automatic)", "dictionary_learning TopK trainer", "t_lr", 0.0))
            return out
        if a in ("relu", "gated"):
            unit = v.get("t_norm") == "unit_mean_squared_norm"
            d = d_model() or 1024
            lam = (0.03 if a == "relu" else 0.024) if unit else (5.0 if a == "relu" else round(0.024 * math.sqrt(d), 3))
            src = ("dictionary_learning_demo sweeps (E‖x‖² = 1)" if unit else
                   "SAELens tutorial (E‖x‖ = √d: λ 5)" if a == "relu" else "dictionary_learning gated λ × √d for E‖x‖ = √d")
            return [Tip("L1 coefficient for this architecture and normalization", src, "t_lam", lam),
                    Tip("source rate for L1-family SAEs", "SAELens tutorial; dictionary_learning_demo", "t_lr", 5e-5)]
        return []

    @A.rule("t_norm")
    def norm(v):
        if v.get("t_arch") not in ("relu", "gated"):
            return []
        d = d_model()
        if not d:
            return [Tip("an L1 λ under E‖x‖ = √d corresponds to λ/√d under E‖x‖² = 1", "SAELens vs dictionary_learning")]
        lam = _f(v.get("t_lam"), 1.0)
        unit = v.get("t_norm") == "unit_mean_squared_norm"
        if unit and lam > 1.0:
            return [Tip(f"rescaled for E‖x‖² = 1 (÷ √d, d = {d})", "SAELens vs dictionary_learning normalisations", "t_lam",
                        round(lam / math.sqrt(d), 4))]
        if not unit and lam < 0.5:
            return [Tip(f"rescaled for E‖x‖ = √d (× √d, d = {d})", "SAELens vs dictionary_learning normalisations", "t_lam",
                        round(lam * math.sqrt(d), 3))]
        return []

    @A.rule("t_arch", "t_dsae", sticky=True)
    def matry(v):
        if v.get("t_arch") != "matryoshka":
            return []
        inner = int(_f(v.get("t_dsae"), 4096)) // 32
        if inner < 64:
            return [Tip(f"the innermost level holds only {inner} latents; narrow levels hedge features (absorb children)",
                        "Chanin et al. 2025 · feature hedging (arXiv 2505.11756)")]
        return []

    @A.rule("t_epochs", "t_bs", "max_tok", "t_lr", sticky=True)
    def steps(v):
        n = int(_f(v.get("max_tok"), 8192) * 0.9)
        st = int(math.ceil(n / max(64, int(_f(v.get("t_bs"), 1024)))) * _f(v.get("t_epochs"), 4))
        if st < 2000:
            return [Tip(f"≈ {st} optimizer steps; the sources' rates assume 10⁴–10⁵ — raise epochs or activation tokens, "
                        "or the learning rate", "SAELens tutorial (30k steps); dictionary_learning_demo (244k)")]
        return []

    @A.rule("sar_k")
    def sar_budget(v):
        K = int(_f(v.get("sar_k"), 8))
        need = 1 + K + K * (K - 1) // 2
        if K == 8:
            fit, M = 104, 144
        elif K == 16:
            fit, M = 256, 384
        else:
            fit = int(math.ceil(1.3 * need))
            M = fit + max(40, fit // 2)
        s = "Ma, Mei & Sala 2026 (K 8: M 144 / fit 104; K 16: M 384 / fit 256)"
        return [Tip(f"the pairwise fit has {need} coefficients", s, "sar_fit", fit), Tip("held-out coalitions", s, "sar_m", M)]

    @A.rule("f_alpha", "f_mode", "f_norm", sticky=True)
    def fsteer(v):
        if v.get("f_mode") == "add" and abs(_f(v.get("f_alpha"))) > 4 and not v.get("f_norm"):
            return [Tip("large single-feature additions push small models off-manifold into repetition",
                        "Bhalla et al. 2026 · single-feature steering is brittle", "f_norm", True)]
        return []


# ── MANIFOLDS · ⁿd 𝛭⨀n∂℮ ──────────────────────────────────────────────────

def manifold_rules(A: Advisor):
    from ..interp import manifolds as MF

    @A.rule("family")
    def fam(v):
        f = MF.FAMILIES.get(v.get("family"))
        if f is None:
            return []
        out = []
        if f.suffix:
            out.append(Tip(f"answer-token reading appends “{f.suffix}” so the behaviour manifold and steering have concept "
                           "tokens to read (uncheck for the concept-token geometry studied with SAEs)",
                           "Bhalla et al. 2026 · Table 2", "suffix", True))
        if f.topology == "continuous":
            out.append(Tip("5–10 equal-width bins", "Bhalla et al. 2026 · App. B.1", "bins", 10))
        if f.label.startswith(("weekdays", "months", "letters", "ages")):
            out.append(Tip("64 PCA dimensions, splines through the centroids", "Wurgaft et al. 2026 · App. A", "k_pca", 64))
        return out

    @A.rule("layer")
    def layer(v):
        if int(_f(v.get("layer"), -1)) >= 0:
            return []
        return [Tip("−1 reads the loaded SAE's hook, else ≈ 70 % depth; geometry is complete in late layers "
                    "(Wurgaft: layer 28 of 32; Bhalla: 19 of 32)", "Wurgaft et al. 2026; Bhalla et al. 2026")]

    @A.rule("n_way", "n_base")
    def way(v):
        if int(_f(v.get("n_way"), 11)) < 50 or int(_f(v.get("n_base"), 6)) < 16:
            return [Tip("the paper averages 16 base prompts over 50 waypoints; fewer is faster and noisier",
                        "Wurgaft et al. 2026 · §4")]
        return []

    @A.rule("k_pca", "max_rows", sticky=True)
    def pca(v):
        if int(_f(v.get("k_pca"), 64)) >= int(_f(v.get("max_rows"), 420)):
            return [Tip("PCA dimensions must stay below the number of prompts", "", "k_pca",
                        max(3, int(_f(v.get("max_rows"), 420)) - 1))]
        return []

    @A.rule("dist_mode")
    def dist(v):
        if v.get("dist_mode") == "full softmax (+ other)":
            return [Tip("small models often emit a bare space or “The” first; with most mass outside the concepts, "
                        "conditional distributions show the geometry", "Wurgaft et al. 2026 use the full softmax at 8B")]
        return []


# ── NLA · SHOW & TELL ────────────────────────────────────────────────────────

def nla_rules(A: Advisor):
    @A.rule("mode")
    def mode(v):
        m = str(v.get("mode") or "")
        if m.startswith("model diff"):
            return [Tip("model-diffing explanations are sampled at 0.7", "Blasi Núñez et al. 2026", "temp", 0.7),
                    Tip("K = 4 explanations per difference", "Blasi Núñez et al. 2026", "k", 4)]
        if m.startswith("mean-pooled"):
            return [Tip("pooled vectors are off the verbalizer's training distribution (paper: early results only)",
                        "Fraser-Taliente et al. 2026", "temp", 1.0)]
        return [Tip("rollouts were sampled at T = 1", "Fraser-Taliente et al. 2026; Nano-NLA inference.py", "temp", 1.0)]

    @A.rule("max_tok", sticky=True)
    def mtok(v):
        if _f(v.get("max_tok"), 150) > 200:
            return [Tip("open-model rollouts were capped at 150 tokens; longer runs drift", "Fraser-Taliente et al. 2026",
                        "max_tok", 150)]
        return []

    @A.rule("scan_layout")
    def scan(v):
        if str(v.get("scan_layout") or "").startswith("adjacent"):
            return [Tip("claims recurring over the last ≈ 10 tokens are more often true", "Fraser-Taliente et al. 2026; "
                        "Nano-NLA confabulation eval", "scan_n", 10)]
        return []

    @A.rule("patch")
    def patch(v):
        if v.get("patch"):
            return [Tip("patching replaces the direction outright at α = 1", "Fraser-Taliente et al. 2026", "alphas",
                        "0, 0.25, 0.5, 0.75, 1")]
        return [Tip("additive edits", "Nano-NLA eval/steering.py", "alphas", "0, 0.1, 0.2, 0.3, 0.5")]

    @A.rule("alpha", sticky=True)
    def alpha(v):
        if abs(_f(v.get("alpha"))) > 0.5:
            return [Tip("edits read most clearly at α 0.2–0.3; at ≥ 0.5 the original concept tends to vanish",
                        "Nano-NLA README; Fraser-Taliente et al. 2026 (poetry)")]
        return []

    @A.rule("control", sticky=True)
    def ctrl(v):
        if not v.get("control"):
            return [Tip("without a random direction at the same α, an effect can't be told from generic disruption",
                        "Fraser-Taliente et al. 2026", "control", True)]
        return []

    @A.rule("o_temp", sticky=True)
    def oracle_temp(v):
        if _f(v.get("o_temp")) > 0:
            return [Tip("the checkpoints' generation config is greedy (the demo samples at T = 1)",
                        "Karvonen et al. 2025 · ao_config.json", "o_temp", 0.0)]
        return []

    @A.rule("o_ntok")
    def oracle_ntok(v):
        if int(_f(v.get("o_ntok"), 40)) > 40:
            return [Tip("the checkpoints were configured for 20 new tokens; long answers drift from the activation",
                        "Karvonen et al. 2025 · ao_config.json")]
        return []

    @A.rule("o_control", sticky=True)
    def octrl(v):
        if not v.get("o_control"):
            return [Tip("random vectors still get fluent, specific answers", "Karvonen et al. 2025 (observed)",
                        "o_control", True)]
        return []
