"""Model backends for evaluation: MLX (`mlx_lm`) and PyTorch (transformers, optional PEFT adapter). Frameworks are
imported only here, in the job process. Both give `loglik(ctx, conts)` (summed log-probability of each continuation
given the context, tokenized the harness's way: spaces at the end of the context move onto the continuation),
`generate(prompt, until, max_new, temperature, chat)` and, on PyTorch, `depth()` (logit lens).
"""
from __future__ import annotations

import json
import os
import shutil
from pathlib import Path


def adapter_kind(path: str) -> str:
    """`peft` (adapter_model.safetensors), `mlx` (adapters.safetensors or a numbered checkpoint file) or ''."""
    p = Path(path).expanduser()
    if p.is_file():
        return "mlx" if p.suffix == ".safetensors" and "adapters" in p.name else ""
    if (p / "adapter_model.safetensors").exists():
        return "peft"
    if (p / "adapters.safetensors").exists() or any(p.glob("*adapters.safetensors")):
        return "mlx"
    return ""


def mlx_adapter_dir(path: str, work: Path) -> str:
    """A folder `mlx_lm.load` accepts: the given folder, or one made around a checkpoint file."""
    p = Path(path).expanduser()
    if p.is_dir() and (p / "adapters.safetensors").exists():
        return str(p)
    f = p if p.is_file() else max(p.glob("*adapters.safetensors"), key=lambda x: x.stat().st_mtime)
    d = work / "adapter"
    d.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(f, d / "adapters.safetensors")
    cfg = f.parent / "adapter_config.json"
    if not cfg.exists():
        raise ValueError(f"No adapter_config.json next to {f.name}.")
    shutil.copyfile(cfg, d / "adapter_config.json")
    return str(d)


def resolve_model(model: str) -> str:
    if os.path.exists(os.path.expanduser(model)):
        from ..imports import loadable
        return loadable(os.path.expanduser(model))
    return model


class _Base:
    has_depth = False
    max_len = 4096

    def _setup(self, tok):
        self.tok = tok
        self.hf = tok._tokenizer if type(tok).__name__ == "TokenizerWrapper" else tok   # mlx_lm wraps the HF tokenizer

    def _enc(self, text: str, special: bool = True) -> list[int]:
        return list(self.hf.encode(text, add_special_tokens=special))

    def split(self, ctx: str, cont: str) -> tuple[list[int], list[int]]:
        n = len(ctx) - len(ctx.rstrip())
        if n:
            cont, ctx = ctx[len(ctx) - n:] + cont, ctx[:len(ctx) - n]
        if not ctx:
            start = self.hf.bos_token_id if self.hf.bos_token_id is not None else self.hf.eos_token_id
            c_ids, k_ids = [start], self._enc(cont, False)
        else:
            c_ids = self._enc(ctx)
            whole = self._enc(ctx + cont)
            k_ids = whole[len(c_ids):] if whole[:len(c_ids)] == c_ids else self._enc(cont, False)
        ids = c_ids + k_ids
        if len(ids) > self.max_len:   # keep the end: the question and the answer
            cut = len(ids) - self.max_len
            c_ids = c_ids[cut:] if cut < len(c_ids) else c_ids[-1:]
            ids = c_ids + k_ids
        return c_ids, k_ids

    def chat_text(self, prompt: str) -> str:
        return self.hf.apply_chat_template([{"role": "user", "content": prompt}], add_generation_prompt=True, tokenize=False)

    def prompt_ids(self, prompt: str, chat: bool) -> list[int]:
        if chat and getattr(self.hf, "chat_template", None):
            return self._enc(self.chat_text(prompt), False)
        return self._enc(prompt)

    def loglik(self, ctx: str, conts: list[str]) -> list[float]:
        return [self._ll(*self.split(ctx, c)) for c in conts]

    def close(self):
        pass


class MLXEngine(_Base):
    def __init__(self, model: str, adapter: str = "", seed: int = 1234, work: Path | None = None):
        import json
        import mlx.core as mx
        from huggingface_hub import hf_hub_download
        from mlx_lm import load
        from .. import mlx_compat
        from ..mlx_engine import local_snapshot

        self.mx = mx
        mx.random.seed(seed)
        repo = resolve_model(model)
        snap = local_snapshot(repo)
        cfg_file = (snap / "config.json") if snap is not None else Path(hf_hub_download(repo, "config.json"))
        cfg = json.loads(cfg_file.read_text()) if cfg_file.is_file() else {}
        mlx_compat.install(cfg)
        ad = mlx_adapter_dir(adapter, work or Path(".")) if adapter else None
        self.model, tok = load(repo, adapter_path=ad)
        self._setup(tok)

    def _ll(self, c_ids: list[int], k_ids: list[int]) -> float:
        mx = self.mx
        ids = c_ids + k_ids
        logits = self.model(mx.array([ids]))[0, len(c_ids) - 1:len(ids) - 1].astype(mx.float32)
        lp = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
        v = mx.take_along_axis(lp, mx.array(k_ids)[:, None], axis=1).sum()
        return float(v.item())

    def generate(self, prompt: str, until: list[str], max_new: int, temperature: float, chat: bool) -> str:
        from mlx_lm import stream_generate
        from mlx_lm.sample_utils import make_sampler
        out = ""
        for r in stream_generate(self.model, self.tok, prompt=self.prompt_ids(prompt, chat), max_tokens=max_new,
                                 sampler=make_sampler(temp=temperature)):
            out += r.text
            if any(u and u in out for u in until):
                break
        self.mx.clear_cache()
        return out

    def close(self):
        self.model = None
        self.mx.clear_cache()


class NativeEngine(_Base):
    """Models that run on the mlx-vlm runtime (vision checkpoints, and text families mlx-lm lacks, such as LFM3),
    in this process through the native worker's own load and generate functions. `quant` follows the chat's
    load-time rule: a stored quantized copy is reused, a new one is saved, and a source downloaded only for it is
    removed. `kv` = {scheme, key_bits, value_bits, start} sets the attention cache format."""

    def __init__(self, model: str, adapter: str = "", seed: int = 1234, quant: str = "none", kv: dict | None = None,
                 token=None, log=None):
        import mlx.core as mx
        from .. import native_worker as NW
        from .. import quant_store as QS
        self.mx, self.NW, self.seed = mx, NW, seed
        mx.random.seed(seed)
        self.quant = quant or "none"
        src, save_to, fresh = QS.prepare(resolve_model(model), self.quant, token, adapter=adapter or None)
        self.info = NW.load({"source": src, "adapter": adapter or None, "trust_remote_code": True, "dtype": "auto",
                             "quant": self.quant, "save_to": save_to, "cache_mb": 256,
                             "memory": {"prefill": 512, "wired": "off"}})
        QS.finish(resolve_model(model), self.quant, src, self.info.get("saved"), self.info.get("quant_plan"), fresh,
                  runtime="mlx-native", log=log)
        self.source, self.saved = src, self.info.get("saved")
        self.kv = dict(kv or {})
        if self.kv.get("scheme") == "kv800":   # the lfm3-kv800 cache rule (quality simulation, kv800_mlx.py)
            from .. import kv800_mlx
            self.kv["installed"] = kv800_mlx.install(NW.MODEL)
        tok = getattr(NW.PROCESSOR, "tokenizer", NW.PROCESSOR)
        self._setup(tok)

    def _kv_options(self) -> dict:
        kv = self.kv
        if not kv or kv.get("scheme") == "kv800" or not (kv.get("key_bits") or kv.get("bits")):
            return {}
        kb, vb = float(kv.get("key_bits") or kv.get("bits")), float(kv.get("value_bits") or kv.get("bits") or kv.get("key_bits"))
        scheme = kv.get("scheme", "uniform")
        out = {"kv_quant_scheme": scheme, "quantized_kv_start": int(kv.get("start") or 0), "kv_group_size": 64}
        if scheme == "uniform":
            out["kv_bits"] = int(max(kb, vb)) if kb != vb else int(kb)
        else:
            out.update(kv_bits=max(kb, vb), kv_key_bits=kb, kv_value_bits=vb)
        return out

    def generate_chat(self, messages: list[dict], until: list[str], max_new: int, temperature: float, gen: dict,
                      seed: int | None = None) -> tuple[str, dict]:
        gen = dict(gen or {})
        thinking = bool(gen.pop("enable_thinking", False))
        req = {"messages": messages, "max_tokens": int(max_new), "temperature": float(temperature),
               "seed": int(self.seed if seed is None else seed), "stop": [u for u in until if u],
               "template_kwargs": {"enable_thinking": thinking}, "prefill_step_size": 512, "stop_on_loop": True,
               **{k: v for k, v in gen.items() if v is not None}, **self._kv_options()}
        self.mx.random.seed(req["seed"])
        done = {}
        for event, data in self.NW.generate(req):
            if event == "done":
                done = data
        self.mx.clear_cache()
        text = (("<think>" + done["reasoning"] + "</think>") if done.get("reasoning") else "") + done.get("text", "")
        wall = max(1e-6, float(done.get("total_s", 0)) - float(done.get("ttft", 0)))
        meta = {"finish": done.get("finish", ""), "prompt_tokens": done.get("prompt_tokens", 0),
                "tokens": done.get("completion_tokens", 0), "ttft": round(float(done.get("ttft", 0)), 2),
                "seconds": round(float(done.get("total_s", 0)), 1),
                "tok_s": round(done.get("completion_tokens", 0) / wall, 1),
                "peak_gb": round(float(done.get("peak_memory", 0) or 0), 2)}
        return text, meta

    def generate(self, prompt: str, until: list[str], max_new: int, temperature: float, chat: bool) -> str:
        return self.generate_chat([{"role": "user", "content": prompt}], until, max_new, temperature, {})[0]

    def loglik(self, ctx: str, conts: list[str]) -> list[float]:
        raise NotImplementedError("Likelihood tasks run on mlx-lm or PyTorch; this model runs on the mlx-vlm runtime.")

    def close(self):
        self.NW.unload()


class TorchEngine(_Base):
    def __init__(self, model: str, adapter: str = "", device: str = "cpu", seed: int = 1234, *, live=None):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.torch, self.device = torch, device
        torch.manual_seed(seed)
        src = resolve_model(model)
        recipe = _matching_metal_load(model, src, device, adapter, live or {})
        self.kernel_choice = {"winner": "builtin", "label": "Built-in", "version": "",
                              "reason": "This evaluation uses its own Built-in model load."}
        self.cache = None
        self._undo = None
        self._decode = None
        auto = AutoModelForCausalLM
        options = {"dtype": torch.float32 if device == "cpu" else "auto"}
        if recipe:
            from bistro import prepare_torchvision
            prepare_torchvision()
            from transformers import AutoModelForImageTextToText
            from ..mlx_compat import load_config_dict_fallback

            src = recipe["path"]
            config = load_config_dict_fallback(src)
            vision_cfg = config.get("vision_config") if isinstance(config, dict) else getattr(config, "vision_config", None)
            if vision_cfg is not None:
                auto = AutoModelForImageTextToText
            options = {"dtype": torch.float16}
            if not isinstance(config, dict):
                options["config"] = config
            if attention := recipe["execution"].get("attention"):
                options["attn_implementation"] = attention
        from ..mlx_compat import load_hf_tokenizer
        tok = load_hf_tokenizer(src)
        m = auto.from_pretrained(src, **options)
        if adapter:
            from peft import PeftModel
            m = PeftModel.from_pretrained(m, str(Path(adapter).expanduser()))
        self.model = m.to(device).eval()
        self._setup(tok)
        self._depth_parts()
        if recipe:
            self._activate_measurement(recipe)

    def _activate_measurement(self, live):
        from types import SimpleNamespace

        from ..kernel_chooser import activate
        from ..kernels.metal_candidates import evaluation_candidate

        measured = live["execution"]["kernel_choice"]
        self.kernel_choice = {k: measured[k] for k in ("winner", "label", "version")}
        candidates, self._decode = evaluation_candidate(self.model, measured)
        self._undo = activate(self.model, self.kernel_choice, candidates)
        if self.kernel_choice["winner"] == "builtin":
            self._decode = None
        self.kernel_choice["precision"] = "float16"
        if self._decode:
            self.kernel_choice.update(resident_bytes=self._decode.resident_bytes, cached_decode_calls=0)
        self.cache = dict(live["kv"])
        self.cache_bundle = SimpleNamespace(model=self.model, runtime="torch · mps", config=self.model.config)

    def _depth_parts(self):
        base = self.model.get_base_model() if hasattr(self.model, "get_base_model") else self.model
        inner = getattr(base, "model", None) or getattr(base, "transformer", None)
        self.norm = next((getattr(inner, n) for n in ("norm", "final_layernorm", "ln_f", "final_norm") if inner is not None
                          and getattr(inner, n, None) is not None), None)
        self.head = base.get_output_embeddings()
        self.has_depth = self.norm is not None and self.head is not None
        self._last_normed = None

    def _ll(self, c_ids: list[int], k_ids: list[int]) -> float:
        torch = self.torch
        ids = c_ids + k_ids
        with torch.no_grad():
            logits = self.model(torch.tensor([ids], device=self.device)).logits[0, len(c_ids) - 1:len(ids) - 1].float()
            lp = logits.log_softmax(-1)
            return float(lp.gather(1, torch.tensor(k_ids, device=self.device)[:, None]).sum().item())

    def generate(self, prompt: str, until: list[str], max_new: int, temperature: float, chat: bool) -> str:
        torch = self.torch
        ids = torch.tensor([self.prompt_ids(prompt, chat)], device=self.device)
        kw = dict(do_sample=temperature > 0, max_new_tokens=max_new,
                  pad_token_id=self.hf.pad_token_id if self.hf.pad_token_id is not None else self.hf.eos_token_id)
        if temperature > 0:
            kw["temperature"] = temperature
        else:
            kw.update(temperature=None, top_p=None, top_k=None)
        if any(until):
            kw.update(stop_strings=[u for u in until if u], tokenizer=self.hf)
        if self.cache:
            from ..engine.torch_cache import build

            pages = bool(self.cache["reuse"] and self.cache["cold_gb"] and len(ids[0]) + max_new >= 256)
            kw["past_key_values"] = build(self.cache_bundle, {**self.cache, "disk": False}, pages=pages)
        with torch.no_grad():
            out = self.model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), **kw)
        if self._decode:
            self.kernel_choice["cached_decode_calls"] = self._decode.calls
        return self.hf.decode(out[0, ids.shape[1]:], skip_special_tokens=True)

    def depth(self, ctx: str, conts: list[str], gold: int) -> dict | None:
        """Logit lens: score every choice from each layer's residual stream (final norm and unembedding applied) and
        find the first layer at which the gold choice leads, and the layer from which it stays ahead."""
        from bistro.interp.hooks import HookSet

        torch = self.torch
        per_layer = None
        with torch.no_grad(), HookSet() as scope:
            scope.watch(self.model)
            for ci, cont in enumerate(conts):
                c_ids, k_ids = self.split(ctx, cont)
                ids = c_ids + k_ids
                out = self.model(torch.tensor([ids], device=self.device), output_hidden_states=True)
                hs = out.hidden_states[1:]
                if self._last_normed is None:   # whether the last entry already has the final norm applied
                    a = self.head(hs[-1][0, -1:]).float()
                    self._last_normed = bool(torch.allclose(a, out.logits[0, -1:].float(), atol=1e-2, rtol=1e-2))
                tgt = torch.tensor(k_ids, device=self.device)[:, None]
                if per_layer is None:
                    per_layer = [[0.0] * len(conts) for _ in hs]
                for li, h in enumerate(hs):
                    x = h[0, len(c_ids) - 1:len(ids) - 1]
                    if not (li == len(hs) - 1 and self._last_normed):
                        x = self.norm(x)
                    per_layer[li][ci] = float(self.head(x).float().log_softmax(-1).gather(1, tgt).sum().item())
        L = len(per_layer)
        correct = [max(range(len(r)), key=lambda i: r[i]) == gold for r in per_layer]
        first = next((i + 1 for i, c in enumerate(correct) if c), L + 1) / L
        settled = L + 1
        for i in range(L - 1, -1, -1):
            if correct[i]:
                settled = i + 1
            else:
                break
        return {"correct": correct, "first": first, "settled": settled / L}

    def close(self):
        if self._undo is not None:
            self._undo()
            self._undo = None
        self.cache = self.cache_bundle = None
        self._decode = None
        self.model = None
        if self.device == "mps":
            self.torch.mps.empty_cache()


def _matching_metal_load(model, src, device, adapter, live):
    """SALON has its own process and weights. Reuse proofs only for the same checkpoint and route."""
    if device != "mps" or adapter or not live.get("loaded") or live.get("backend") != "torch-mps":
        return None
    execution = live.get("execution") or {}
    kv = live.get("kv") or {}
    choice = execution.get("kernel_choice") or {}
    revision = choice.get("checkpoint_revision")
    path = Path(live.get("path") or "")
    if (choice.get("winner") in (None, "builtin") or not revision or not path.is_dir()
            or live.get("precision") not in ("fp16", "float16") or execution.get("adapter_details", {}).get("rows")
            or execution.get("attention") not in (None, "", "eager", "sdpa")
            or kv.get("scheme") not in ("full", "affine") or kv.get("window") or kv.get("resident_tokens") is not None):
        return None
    if model != live.get("repo") and Path(src).resolve() != path.resolve():
        return None
    from ..registration import _fingerprint

    return live if _fingerprint(path) == revision else None
