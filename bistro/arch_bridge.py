"""Architecture bridge: make as many Hub repos as possible loadable through the standard Auto* path.

Strategies (tried in order when `AutoConfig.from_pretrained` fails):
  1. Retry with `trust_remote_code=False` (a broken remote-code copy shadowing a now-native architecture, e.g. Florence-2).
  2. Discover modeling code shipped in the repo WITHOUT `auto_map` (e.g. `modeling_ypru.py`): import it, register the
     config/model classes with the Auto* registries.
  3. Fall back to `architectures[0]` as a native `transformers` class when `model_type` is missing.
Anything else raises `UnsupportedArchitecture` with an actionable explanation instead of a raw transformers error.
"""
from __future__ import annotations

from contextlib import nullcontext
import importlib.util
import inspect
import json
import os
import re
import sys
from typing import Any

import torch
import torch.nn as nn
import transformers
from transformers import AutoConfig, AutoModel, AutoModelForCausalLM, PretrainedConfig, PreTrainedModel


# Local policy can allow remote code globally while retaining the registered-class recovery path.
BUILTIN_CONFIG_CONTEXT = nullcontext


class UnsupportedArchitecture(RuntimeError):
    pass


def _patch_v4_tied_weights_keys() -> None:
    """Remote code written for transformers 4 declares `_tied_weights_keys` as a list (`["lm_head.weight"]`). v5 expects
    a {target: source} mapping and raises on the list whenever embeddings are tied, so `AutoModelForCausalLM` fails and
    the loader ends on a headless `AutoModel`. Map each listed target to the model's input embedding weight."""
    orig = getattr(PreTrainedModel, "get_expanded_tied_weights_keys", None)
    if orig is None or getattr(orig, "_bistro_v4_tied", False):
        return

    def patched(self, *args, **kwargs):
        keys = getattr(self, "_tied_weights_keys", None)
        if isinstance(keys, (list, tuple, set)):
            src = None
            try:
                w = getattr(self.get_input_embeddings(), "weight", None)
                src = next((n for n, p in self.named_parameters(remove_duplicate=False) if p is w), None)
            except Exception:
                pass
            self._tied_weights_keys = {k: src for k in keys} if src else None
        return orig(self, *args, **kwargs)

    patched._bistro_v4_tied = True
    PreTrainedModel.get_expanded_tied_weights_keys = patched


_patch_v4_tied_weights_keys()


def _patch_v4_mask_kwargs() -> None:
    """transformers 5 renamed the mask builders' `input_embeds` keyword to `inputs_embeds` and dropped `cache_position`;
    v4-era remote code (e.g. Spark-X) still passes both and every forward raises a TypeError. Rename the first and drop
    keywords the builder no longer takes. Remote code imports these names from `transformers.masking_utils` when it
    loads, after this runs."""
    import functools
    import inspect

    try:
        from transformers import masking_utils as mu
    except Exception:
        return
    for name, fn in list(vars(mu).items()):
        if not (name.startswith("create_") and "mask" in name and callable(fn)) or getattr(fn, "_bistro_v4_kw", False):
            continue
        try:
            params = inspect.signature(fn).parameters
        except (TypeError, ValueError):
            continue
        if "inputs_embeds" not in params or "input_embeds" in params:
            continue
        open_kw = any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values())

        def wrap(f, names=frozenset(params), open_kw=open_kw):
            @functools.wraps(f)
            def patched(*args, **kwargs):
                if "input_embeds" in kwargs and "inputs_embeds" not in kwargs:
                    kwargs["inputs_embeds"] = kwargs.pop("input_embeds")
                if not open_kw:
                    kwargs = {k: v for k, v in kwargs.items() if k in names}
                return f(*args, **kwargs)

            patched._bistro_v4_kw = True
            return patched

        setattr(mu, name, wrap(fn))


_patch_v4_mask_kwargs()


def _repo_files(repo_id: str, token: str | None) -> list[str]:
    if os.path.isdir(repo_id):
        return [os.path.relpath(os.path.join(r, f), repo_id) for r, _, fs in os.walk(repo_id) for f in fs]
    from huggingface_hub import HfApi

    try:
        return HfApi(token=token).list_repo_files(repo_id)
    except Exception:
        return []


def _safetensors_weight_files(repo_id: str, token: str | None) -> list[str]:
    """Local paths of the root-level `.safetensors` weights a repo ships (single file or index shards)."""
    files = [f for f in _repo_files(repo_id, token) if "/" not in f and os.sep not in f]
    if "model.safetensors" in files:
        names = ["model.safetensors"]
    elif "model.safetensors.index.json" in files:
        idx = os.path.join(repo_id, "model.safetensors.index.json") if os.path.isdir(repo_id) else None
        if idx is None:
            from huggingface_hub import hf_hub_download

            idx = hf_hub_download(repo_id, "model.safetensors.index.json", token=token)
        with open(idx, encoding="utf-8") as f:
            names = sorted(set(json.load(f).get("weight_map", {}).values()))
    else:
        names = sorted(f for f in files if f.endswith(".safetensors") and not f.startswith("adapter_"))
    if os.path.isdir(repo_id):
        return [os.path.join(repo_id, n) for n in names]
    from huggingface_hub import hf_hub_download

    return [hf_hub_download(repo_id, n, token=token) for n in names]


def _raw_config(repo_id: str, token: str | None) -> dict[str, Any]:
    try:
        if os.path.isdir(repo_id):
            p = os.path.join(repo_id, "config.json")
        else:
            from huggingface_hub import hf_hub_download

            p = hf_hub_download(repo_id, "config.json", token=token)
        with open(p, encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}


def _match_name(name_a: str, name_b: str) -> bool:
    clean_a = re.sub(r"[^a-zA-Z0-9]", "", name_a).lower()
    clean_b = re.sub(r"[^a-zA-Z0-9]", "", name_b).lower()
    return clean_a == clean_b or clean_a in clean_b or clean_b in clean_a


def _discover_repo_code(repo_id: str, token: str | None, raw_cfg: dict[str, Any]) -> tuple[type, type] | None:
    """Import `.py` files shipped in the repo (no auto_map) and return `(ConfigCls, ModelCls)` if found + registered."""
    files = [f for f in _repo_files(repo_id, token) if f.endswith(".py")]
    if not files:
        return None
    if os.path.isdir(repo_id):
        base = repo_id
    else:
        from huggingface_hub import snapshot_download

        base = snapshot_download(
            repo_id,
            allow_patterns=["*.py", "*/*.py", "**/*.py", "*.json", "*/*.json", "**/*.json"],
            token=token,
        )

    archs = set(raw_cfg.get("architectures") or [])
    mtype = raw_cfg.get("model_type")
    cfg_cls = model_cls = None

    paths_to_add = [base]
    src_dir = os.path.join(base, "src")
    if os.path.isdir(src_dir):
        paths_to_add.append(src_dir)
    for p in paths_to_add:
        if p not in sys.path:
            sys.path.insert(0, p)

    try:
        discovered_classes = []
        for rel in sorted(files, key=lambda x: (("modeling" not in x and "Inference" not in x and "model" not in x), len(x))):
            path = os.path.join(base, rel)
            if not os.path.isfile(path):
                continue
            modname = "bistro_dyn_" + rel.replace("/", "_").removesuffix(".py").replace("-", "_").replace(".", "_")
            try:
                spec = importlib.util.spec_from_file_location(modname, path)
                mod = importlib.util.module_from_spec(spec)
                sys.modules[modname] = mod
                spec.loader.exec_module(mod)  # type: ignore[union-attr]
            except Exception:
                continue
            for _, obj in inspect.getmembers(mod, inspect.isclass):
                if obj.__module__ != modname:
                    continue
                discovered_classes.append(obj)
                if model_cls is None:
                    if issubclass(obj, PreTrainedModel) and any(_match_name(obj.__name__, a) for a in archs):
                        model_cls = obj
                if cfg_cls is None:
                    if issubclass(obj, PretrainedConfig) and ((mtype and getattr(obj, "model_type", None) == mtype) or any(_match_name(obj.__name__, a) for a in archs)):
                        cfg_cls = obj

        # Second pass: flexible matching if exact arch strings differed
        if model_cls is None:
            for obj in discovered_classes:
                if issubclass(obj, nn.Module) and hasattr(obj, "forward"):
                    name = obj.__name__
                    if any(cand in name for cand in ("Model", "LM", "LLM", "GPT", "Causal", "Network", "Transformer")) or any(_match_name(name, a) for a in archs):
                        model_cls = obj
                        break
        if cfg_cls is None and model_cls is not None:
            cfg_cls = getattr(model_cls, "config_class", None)
        if cfg_cls is None:
            for obj in discovered_classes:
                name = obj.__name__
                if name.endswith("Config") or issubclass(obj, PretrainedConfig):
                    cfg_cls = obj
                    break
    finally:
        for p in paths_to_add:
            try:
                sys.path.remove(p)
            except ValueError:
                pass

    if model_cls is None:
        return None

    if cfg_cls is None and raw_cfg:
        cname = (raw_cfg.get("model_name") or (raw_cfg.get("architectures") or ["Custom"])[0]).replace("-", "").replace(".", "_") + "Config"
        cfg_cls = type(cname, (PretrainedConfig,), {
            "model_type": mtype or cname.lower().removesuffix("config"),
            "is_encoder_decoder": False,
            "__init__": lambda self, **kw: PretrainedConfig.__init__(self, **{**raw_cfg, **kw}),
        })

    if cfg_cls is not None and not issubclass(cfg_cls, PretrainedConfig):
        cfg_cls = type(cfg_cls.__name__, (cfg_cls, PretrainedConfig), {
            "model_type": mtype or cfg_cls.__name__.lower().removesuffix("config"),
            "is_encoder_decoder": False,
        })

    if cfg_cls is not None:
        _alias_config_attrs(cfg_cls)
    _shim_legacy_model_class(model_cls)
    model_cls = _ensure_generation(model_cls, cfg_cls)
    mt = mtype or (cfg_cls.model_type if cfg_cls else model_cls.__name__.lower())
    if cfg_cls is not None:
        try:
            AutoConfig.register(mt, cfg_cls, exist_ok=True)
        except Exception:
            pass
        for auto in (AutoModelForCausalLM, AutoModel):
            try:
                auto.register(cfg_cls, model_cls, exist_ok=True)
            except Exception:
                pass
    return cfg_cls, model_cls


def _shim_legacy_model_class(model_cls: type) -> None:
    """Older community modeling code predates Transformers v5 (never calls `post_init`, lacks tied-weight metadata)."""
    if getattr(model_cls, "_bistro_shimmed", False):
        return
    orig_init = model_cls.__init__
    sig = inspect.signature(orig_init)
    param_names = [p for p in sig.parameters.keys() if p != "self"]
    expects_config_first = bool(param_names and param_names[0] in ("cfg", "config", "configuration", "conf")) or len(param_names) == 1
    init_params = set(param_names)

    def _init(self, *args, **kwargs):
        cfg_obj = None
        if args and (isinstance(args[0], PretrainedConfig) or type(args[0]).__name__.endswith("Config")):
            cfg_obj = args[0]
            if not expects_config_first:
                args = args[1:]
        elif "config" in kwargs and isinstance(kwargs["config"], PretrainedConfig):
            cfg_obj = kwargs.pop("config") if not expects_config_first else kwargs["config"]

        if cfg_obj is not None and not expects_config_first:
            cfg_dict = cfg_obj.to_dict() if hasattr(cfg_obj, "to_dict") else vars(cfg_obj)
            param_aliases = {
                "depth": ["num_hidden_layers", "num_layers", "n_layers"],
                "dim": ["hidden_size", "d_model", "n_embd"],
                "heads": ["num_attention_heads", "num_heads", "n_heads"],
                "ffn_hidden": ["intermediate_size"],
                "attn_rank": ["attention_rank"],
                "subs": ["sub_tokens"],
                "window": ["attention_window"],
            }
            for p in init_params:
                if p not in kwargs:
                    if p in cfg_dict:
                        kwargs[p] = cfg_dict[p]
                    else:
                        for alias in param_aliases.get(p, []):
                            if alias in cfg_dict:
                                kwargs[p] = cfg_dict[alias]
                                break
            self.config = cfg_obj
        orig_init(self, *args, **kwargs)
        if cfg_obj is not None and not hasattr(self, "config"):
            self.config = cfg_obj
        if not hasattr(self, "all_tied_weights_keys"):
            try:
                self.post_init()
            except Exception:
                self.all_tied_weights_keys = {}
        if not hasattr(self, "all_tied_weights_keys"):
            self.all_tied_weights_keys = {}

    model_cls.__init__ = _init
    model_cls._bistro_shimmed = True


def _alias_config_attrs(cfg_cls: type) -> None:
    """Map common HF attribute names onto bespoke config names so generation/cache utilities work."""
    try:
        inst = cfg_cls()
    except Exception:
        return
    pairs = {
        "num_hidden_layers": ("num_layers", "n_layers", "n_layer", "depth"),
        "hidden_size": ("d_model", "n_embd", "dim"),
        "num_attention_heads": ("num_heads", "n_heads", "n_head"),
    }
    amap = dict(getattr(cfg_cls, "attribute_map", {}) or {})
    for alias, srcs in pairs.items():
        if hasattr(inst, alias) or alias in amap:
            continue
        for src in srcs:
            if hasattr(inst, src):
                amap[alias] = src
                break
    cfg_cls.attribute_map = amap


def _ensure_generation(model_cls: type, cfg_cls: type | None = None) -> type:
    """Community models written for old Transformers often lack `.generate`. Wrap with GenerationMixin (cache-free)."""
    from transformers import GenerationConfig, GenerationMixin

    if not hasattr(model_cls, "device"):
        @property
        def device_prop(self):
            p = next(self.parameters(), None)
            return p.device if p is not None else torch.device("cpu")
        try:
            setattr(model_cls, "device", device_prop)
        except Exception:
            pass

    if not hasattr(model_cls, "get_experts_implementation"):
        try:
            setattr(model_cls, "get_experts_implementation", lambda self: None)
        except Exception:
            pass

    if issubclass(model_cls, GenerationMixin) and hasattr(model_cls, "prepare_inputs_for_generation"):
        return model_cls

    fwd_params = set(inspect.signature(model_cls.forward).parameters)
    accepts_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in inspect.signature(model_cls.forward).parameters.values())

    orig_init = model_cls.__init__

    def _gen_init(self, *args, **kwargs):
        orig_init(self, *args, **kwargs)
        if not hasattr(self, "generation_config") or self.generation_config is None:
            m_cfg = getattr(self, "config", None)
            if m_cfg is not None and isinstance(m_cfg, PretrainedConfig):
                try:
                    self.generation_config = GenerationConfig.from_model_config(m_cfg)
                except Exception:
                    self.generation_config = GenerationConfig()
            else:
                self.generation_config = GenerationConfig()
        if hasattr(self, "generation_config") and self.generation_config is not None:
            self.generation_config.use_cache = False
            if hasattr(self, "config"):
                if getattr(self.generation_config, "pad_token_id", None) is None:
                    self.generation_config.pad_token_id = getattr(self.config, "pad_token_id", 0)
                if getattr(self.generation_config, "eos_token_id", None) is None:
                    self.generation_config.eos_token_id = getattr(self.config, "eos_token_id", 1)
        if not hasattr(self, "main_input_name"):
            self.main_input_name = "input_ids"

    @property
    def device_prop(self):
        p = next(self.parameters(), None)
        return p.device if p is not None else torch.device("cpu")

    def get_experts_implementation_method(self):
        return None

    def prepare_inputs_for_generation_method(self, input_ids, attention_mask=None, **kwargs):
        if "ids" in fwd_params and "input_ids" not in fwd_params:
            return {"ids": input_ids}
        return {"input_ids": input_ids}

    def _validate_model_kwargs_method(self, model_kwargs):
        pass

    @classmethod
    def from_pretrained_method(cls, pretrained_model_name_or_path, *model_args, **kwargs):
        cfg = kwargs.get("config")
        if cfg is None and cfg_cls is not None:
            try:
                cfg = cfg_cls.from_pretrained(pretrained_model_name_or_path, token=kwargs.get("token"))
            except Exception:
                pass
        from .telemetry import log_space
        from .universal_model import convert_weights_to_safetensors
        from safetensors.torch import load_file

        token = kwargs.get("token")
        inst = cls(cfg) if cfg is not None else cls()
        try:
            # Prefer the repo's own safetensors; convert .pt/.bin/.pth only when it ships none
            files = _safetensors_weight_files(pretrained_model_name_or_path, token)
            files = files or [convert_weights_to_safetensors(pretrained_model_name_or_path, token=token)]
            state: dict[str, torch.Tensor] = {}
            for f in files:
                state.update(load_file(f))
        except Exception as e:
            log_space("SHIM", f"⚠️ No loadable weights for `{pretrained_model_name_or_path}` ({type(e).__name__}: {e}); "
                              "weights are randomly initialized.")
            return inst
        try:
            res = inst.load_state_dict(state, strict=False)
        except Exception as e:
            log_space("SHIM", f"⚠️ Weights of `{pretrained_model_name_or_path}` do not fit {cls.__name__} ({e}).")
            return inst
        if res.missing_keys:
            log_space("SHIM", f"⚠️ `{pretrained_model_name_or_path}`: {len(res.missing_keys)}/{len(inst.state_dict())} "
                              f"weights missing from the checkpoint (e.g. {res.missing_keys[:3]}).")
        return inst

    def forward_method(self, *args, **kwargs):
        if "ids" in fwd_params and "input_ids" not in fwd_params:
            if "input_ids" in kwargs and "ids" not in kwargs:
                kwargs["ids"] = kwargs.pop("input_ids")
        if not accepts_kw:
            kwargs = {k: v for k, v in kwargs.items() if k in fwd_params}
        out = model_cls.forward(self, *args, **kwargs)
        if isinstance(out, dict):
            from transformers.modeling_outputs import CausalLMOutputWithPast

            return CausalLMOutputWithPast(**out)
        elif isinstance(out, tuple):
            if len(out) == 3 and hasattr(self, "cluster_emb") and hasattr(self, "sub_emb"):
                cl, _, h = out
                log_p_cluster = torch.nn.functional.log_softmax(cl, dim=-1)
                cond_h = h.unsqueeze(2) + self.cluster_emb.weight
                sub_logits = torch.nn.functional.linear(cond_h, self.sub_emb.weight)
                log_p_sub = torch.nn.functional.log_softmax(sub_logits, dim=-1)
                full_logits = (log_p_cluster.unsqueeze(-1) + log_p_sub).view(h.shape[0], h.shape[1], -1)
                from transformers.modeling_outputs import CausalLMOutputWithPast

                return CausalLMOutputWithPast(logits=full_logits)
            elif len(out) > 0 and isinstance(out[0], torch.Tensor):
                from transformers.modeling_outputs import CausalLMOutputWithPast

                return CausalLMOutputWithPast(logits=out[0])
        elif isinstance(out, torch.Tensor):
            from transformers.modeling_outputs import CausalLMOutputWithPast

            return CausalLMOutputWithPast(logits=out)
        return out

    wrapped = type(model_cls.__name__, (model_cls, GenerationMixin), {
        "__init__": _gen_init,
        "device": device_prop,
        "config_class": cfg_cls or getattr(model_cls, "config_class", PretrainedConfig),
        "get_experts_implementation": get_experts_implementation_method,
        "prepare_inputs_for_generation": prepare_inputs_for_generation_method,
        "_validate_model_kwargs": _validate_model_kwargs_method,
        "from_pretrained": from_pretrained_method,
        "forward": forward_method,
        "_bistro_shimmed": True,
    })
    return wrapped


def _shim_circuit_sparsity(repo_id: str, token: str | None = None) -> None:
    """openai/circuit-sparsity ships modeling code that imports `circuit_sparsity.gpt` and `circuit_sparsity.hook_utils`.
    Shim the namespace from the repo files and filter GPTConfig kwargs if not already registered."""
    if "circuit_sparsity" in sys.modules and hasattr(sys.modules["circuit_sparsity"], "gpt"):
        return
    try:
        if os.path.isdir(repo_id):
            base = repo_id
        else:
            from huggingface_hub import snapshot_download

            base = snapshot_download(repo_id, allow_patterns=["*.py"], token=token)
        gpt_path = os.path.join(base, "gpt.py")
        hook_path = os.path.join(base, "hook_utils.py")
        if not (os.path.isfile(gpt_path) and os.path.isfile(hook_path)):
            return

        import types

        cs = types.ModuleType("circuit_sparsity")
        cs.__path__ = [base]
        sys.modules["circuit_sparsity"] = cs

        spec_h = importlib.util.spec_from_file_location("circuit_sparsity.hook_utils", hook_path)
        hook_mod = importlib.util.module_from_spec(spec_h)
        sys.modules["circuit_sparsity.hook_utils"] = hook_mod
        spec_h.loader.exec_module(hook_mod)

        spec_g = importlib.util.spec_from_file_location("circuit_sparsity.gpt", gpt_path)
        gpt_mod = importlib.util.module_from_spec(spec_g)
        gpt_mod.__package__ = "circuit_sparsity"
        sys.modules["circuit_sparsity.gpt"] = gpt_mod
        spec_g.loader.exec_module(gpt_mod)

        orig_init = gpt_mod.GPTConfig.__init__

        def patched_init(self, *args, **kwargs):
            valid = getattr(self, "__dataclass_fields__", {})
            filtered = {k: v for k, v in kwargs.items() if k in valid}
            orig_init(self, *args, **filtered)

        gpt_mod.GPTConfig.__init__ = patched_init
    except Exception:
        pass


def _shim_axiom(repo_id: str, token: str | None = None) -> None:
    """Atlas-AI-research/Axiom-1-Chat uses the attention-free recurrent AXIOM architecture.
    Shim the axiom package and register AxiomConfig and wrapped LM class with Auto* registries."""
    if "axiom" in sys.modules and hasattr(sys.modules["axiom"], "lm"):
        return
    try:
        mod_dir = os.path.join(os.path.dirname(__file__), "modules")
        if mod_dir not in sys.path:
            sys.path.insert(0, mod_dir)
        import axiom.lm

        raw = _raw_config(repo_id, token)
        ax_model_cfg = raw.get("axiom_config", {}).get("model", {})

        class AxiomConfig(PretrainedConfig):
            model_type = "axiom"

            def __init__(self, **kwargs):
                super().__init__(**{**raw, **kwargs})
                self.vocab_size = ax_model_cfg.get("vocab", 16384)
                self.hidden_size = ax_model_cfg.get("d_model", 640)
                self.num_hidden_layers = ax_model_cfg.get("layers", 12)
                self.num_attention_heads = ax_model_cfg.get("heads", 10)
                self.intermediate_size = ax_model_cfg.get("d_ff", 2560)
                self.is_encoder_decoder = False
                self.use_cache = False

        AutoConfig.register("axiom", AxiomConfig, exist_ok=True)

        class WrappedLM(axiom.lm.LM):
            def __init__(self, cfg=None, **kw):
                ax_cfg = raw.get("axiom_config") or {"model": ax_model_cfg, "train": {"activation_checkpointing": False}}
                super().__init__(ax_cfg)
                self.config = cfg or AxiomConfig()

            @classmethod
            def from_pretrained(cls, pretrained_model_name_or_path, *model_args, **kwargs):
                from huggingface_hub import hf_hub_download
                from safetensors.torch import load_file

                cfg = kwargs.get("config") or AxiomConfig()
                inst = cls(cfg)
                sf_p = hf_hub_download(pretrained_model_name_or_path, "model.safetensors", token=kwargs.get("token"))
                inst.load_state_dict(load_file(sf_p), strict=False)
                return inst

        WrappedAxiom = _ensure_generation(WrappedLM, AxiomConfig)
        for auto in (AutoModelForCausalLM, AutoModel):
            auto.register(AxiomConfig, WrappedAxiom, exist_ok=True)
    except Exception:
        pass


def needs_eager_attention(repo_id: str, cfg: Any, token: str | None) -> bool:
    """Remote modeling code that calls `eager_attention_forward` itself, never dispatching through
    `ALL_ATTENTION_FUNCTIONS` / `_attn_implementation`. Transformers 5 builds masks for the configured backend, and
    under the default SDPA a plain causal mask can be None, so such code would attend to future tokens unless the
    model is loaded with `attn_implementation="eager"`."""
    auto_map = getattr(cfg, "auto_map", None) or {}
    mods = {str(v).split("--")[-1].split(".")[0] for v in auto_map.values() if isinstance(v, str) and "modeling" in str(v)}
    for mod in mods:
        try:
            if os.path.isdir(repo_id):
                path = os.path.join(repo_id, f"{mod}.py")
            else:
                from huggingface_hub import hf_hub_download

                path = hf_hub_download(repo_id, f"{mod}.py", token=token)
            src = open(path, encoding="utf-8").read()
        except Exception:
            continue
        if "eager_attention_forward(" in src and "ALL_ATTENTION_FUNCTIONS" not in src and "_attn_implementation" not in src:
            return True
    return False


def load_config_with_fallbacks(repo_id: str, token: str | None, trust_remote_code: bool = True, **kw: Any) -> tuple[Any, bool]:
    """Return `(config, trust_remote_code_effective)` or raise `UnsupportedArchitecture`."""
    if "circuit" in str(repo_id).lower():
        _shim_circuit_sparsity(repo_id, token)
    if "axiom" in str(repo_id).lower():
        _shim_axiom(repo_id, token)

    first_err: Exception | None = None
    try:
        return AutoConfig.from_pretrained(repo_id, trust_remote_code=trust_remote_code, token=token, **kw), trust_remote_code
    except Exception as e:
        first_err = e
        if "circuit_sparsity" in str(e):
            _shim_circuit_sparsity(repo_id, token)
            try:
                return AutoConfig.from_pretrained(repo_id, trust_remote_code=trust_remote_code, token=token, **kw), trust_remote_code
            except Exception as e2:
                first_err = e2

    # 1. Remote code broken / shadowing a native class
    if trust_remote_code:
        try:
            with BUILTIN_CONFIG_CONTEXT():
                return AutoConfig.from_pretrained(repo_id, trust_remote_code=False, token=token, **kw), False
        except Exception:
            pass

    raw = _raw_config(repo_id, token)
    if "axiom" in str(raw.get("architecture", "")).lower() or "axiom" in str(raw.get("architectures", "")).lower():
        _shim_axiom(repo_id, token)

    # 2. Code shipped in-repo without auto_map
    try:
        found = _discover_repo_code(repo_id, token, raw)
    except Exception:
        found = None
    if found is not None:
        cfg_cls, model_cls = found
        try:
            with BUILTIN_CONFIG_CONTEXT():
                return AutoConfig.from_pretrained(repo_id, trust_remote_code=False, token=token, **kw), False
        except Exception:
            try:
                if hasattr(cfg_cls, "from_pretrained"):
                    return cfg_cls.from_pretrained(repo_id, token=token), False
                return cfg_cls(**raw), False
            except Exception:
                pass

    from transformers.models.auto.configuration_auto import CONFIG_MAPPING

    if "axiom" in CONFIG_MAPPING and ("axiom" in str(repo_id).lower() or "axiom" in str(raw.get("architecture", "")).lower()):
        return CONFIG_MAPPING["axiom"](), False

    # 3. `architectures` names a native transformers class but `model_type` is missing/odd
    for arch in raw.get("architectures") or []:
        cls = getattr(transformers, str(arch), None)
        cfg_cls = getattr(cls, "config_class", None) if cls is not None else None
        if cfg_cls is not None:
            try:
                return cfg_cls.from_pretrained(repo_id, token=token), False
            except Exception:
                pass

    from .telemetry import log_space
    why = f"{type(first_err).__name__}: {str(first_err).splitlines()[0][:240] if str(first_err) else ''}"
    if first_err is not None and re.search(r"gated|401|403|Unauthorized|restricted|awaiting a review|authenticat", why, re.I):
        raise UnsupportedArchitecture(f"`{repo_id}` is gated or private: accept its license on the Hub and enter a read "
                                      f"token with access ({why})")
    if raw.get("model_type") in CONFIG_MAPPING:
        # a natively supported architecture that failed to configure: a synthesized stand-in would be a different model
        raise UnsupportedArchitecture(f"`{repo_id}` ({raw.get('model_type')}) failed to load its config: {why}")
    log_space("CONFIG", f"AutoConfig failed for `{repo_id}` ({why}); synthesizing a config from weight shapes")

    # 4. Programmatic Architecture Synthesis from weights metadata / components
    try:
        from .universal_model import infer_universal_config, UniversalCausalLM, UniversalConfig

        syn_cfg = infer_universal_config(repo_id, raw, token=token)
        AutoConfig.register(syn_cfg.model_type, UniversalConfig, exist_ok=True)
        for auto in (AutoModelForCausalLM, AutoModel):
            auto.register(UniversalConfig, UniversalCausalLM, exist_ok=True)
        return syn_cfg, False
    except Exception:
        pass

    raise UnsupportedArchitecture(describe_unsupported(repo_id, raw, first_err))


def describe_unsupported(repo_id: str, raw: dict[str, Any], err: Exception | None) -> str:
    mt = raw.get("model_type") or "(no `model_type` in config.json)" if raw else "(no config.json)"
    arch = raw.get("architectures") or raw.get("architecture") or "unknown"
    return (
        f"`{repo_id}` is not a Transformers-compatible checkpoint: model_type={mt}, architecture={arch}. "
        "The repo ships no loadable modeling code (`auto_map` / `modeling_*.py` for its architecture) and the "
        "architecture is not built into `transformers`, so it needs a bespoke runtime from its author. "
        f"Original error: {type(err).__name__ if err else 'n/a'}: {str(err)[:200] if err else ''}"
    )


def verify_discovered_weights(model: Any, repo_id: str, token: str | None) -> None:
    """For models built from in-repo code (no auto_map), refuse to run if the code and the weights disagree
    (random-initialized layers would silently produce garbage)."""
    if type(model).__name__ == "UniversalCausalLM":
        return
    if not getattr(type(model), "_bistro_shimmed", False):
        return
    try:
        if os.path.isdir(repo_id):
            path = os.path.join(repo_id, "model.safetensors")
        else:
            from huggingface_hub import hf_hub_download

            path = hf_hub_download(repo_id, "model.safetensors", token=token)
        from safetensors import safe_open

        with safe_open(path, "pt") as f:
            fk = set(f.keys())
    except Exception:
        return
    mk = set(model.state_dict().keys())
    missing = [k for k in mk - fk if "inv_freq" not in k and "position_ids" not in k]
    if len(missing) > max(2, 0.02 * len(mk)):
        raise UnsupportedArchitecture(
            f"`{repo_id}` ships modeling code that does not match its own weights ({len(missing)} of {len(mk)} "
            f"tensors missing, e.g. {sorted(missing)[:3]}), so it would generate garbage. "
            "The author needs to publish matching code/weights."
        )
