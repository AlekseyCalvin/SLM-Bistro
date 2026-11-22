"""Typed generation compiled to token masks, not an instruction to produce JSON.

Accept JSON Schema (including exported Zod schemas), Pydantic models, dataclasses and Python typing annotations.
xgrammar enforces JSON/regex/EBNF on MLX and torch MPS/CPU; jsonschema independently checks completed JSON.
Matchers follow the actual token history, including rollback and beam-row changes.
"""
from __future__ import annotations

import dataclasses
import json
import re
import threading
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any

import numpy as np
from jsonschema import Draft202012Validator


def json_schema(value: Any) -> dict | bool:
    if isinstance(value, (dict, bool)):
        schema = value
    elif isinstance(value, str):
        schema = json.loads(value)
    elif hasattr(value, "model_json_schema"):
        schema = value.model_json_schema()
    else:
        from pydantic import TypeAdapter
        schema = TypeAdapter(value).json_schema()
    Draft202012Validator.check_schema(schema)
    return schema


@dataclass(frozen=True)
class Spec:
    kind: str
    value: Any = None
    strict: bool = False

    @classmethod
    def parse(cls, value) -> "Spec | None":
        if value is None or value == {}:
            return None
        if isinstance(value, cls):
            return value
        if not isinstance(value, dict):
            return cls("json_schema", json_schema(value))
        kind = value.get("type")
        if kind in ("text", None) and not any(k in value for k in ("properties", "$defs", "$ref", "$schema")):
            return None
        if kind in ("json_object", "json"):
            return cls("json_schema", value["schema"]) if "schema" in value else cls("json_object")
        if kind == "json_schema":
            obj = value.get("json_schema", value)
            return cls(kind, json_schema(obj["schema"]), bool(obj.get("strict", False)))
        if kind in ("regex", "grammar", "ebnf"):
            return cls("grammar" if kind == "ebnf" else kind, value.get(kind) or value.get("grammar") or value.get("value"))
        if kind == "structural_tag":
            return cls(kind, value)
        # A bare JSON Schema object.
        return cls("json_schema", json_schema(value))

    def validate(self, text: str):
        if self.kind in ("json_schema", "json_object"):
            value = json.loads(text)
            schema = self.value if self.kind == "json_schema" else {"type": "object"}
            Draft202012Validator(schema).validate(value)
            return value
        if self.kind == "regex" and not re.fullmatch(self.value, text):
            raise ValueError("Output does not match the requested regular expression")
        return text


def _tokenizer(tokenizer):
    seen = set()
    while id(tokenizer) not in seen:
        seen.add(id(tokenizer))
        nested = getattr(tokenizer, "_tokenizer", None)
        # HF fast tokenizers own a Rust tokenizer under `_tokenizer`; keep the HF wrapper.
        if hasattr(tokenizer, "backend_tokenizer") or nested is None:
            return tokenizer
        tokenizer = nested
    return tokenizer


_COMPILERS: OrderedDict = OrderedDict()
_COMPILE_LOCK = threading.RLock()


def compile_for(tokenizer, spec: Spec, vocab_size: int | None = None):
    import xgrammar as xg
    tokenizer = _tokenizer(tokenizer)
    key = (id(tokenizer), vocab_size)
    with _COMPILE_LOCK:
        if key not in _COMPILERS:
            info = xg.TokenizerInfo.from_huggingface(tokenizer, vocab_size=vocab_size)
            _COMPILERS[key] = (tokenizer, xg.GrammarCompiler(info, max_threads=2, cache_limit_bytes=16 << 20))
            while len(_COMPILERS) > 2:
                _COMPILERS.popitem(last=False)
        _COMPILERS.move_to_end(key)
        compiler = _COMPILERS[key][1]
        if spec.kind == "json_schema":
            return compiler.compile_json_schema(spec.value, strict_mode=spec.strict, any_whitespace=False,
                                                 separators=(",", ":"))
        if spec.kind == "json_object":
            return compiler.compile_json_schema({"type": "object"}, strict_mode=False, any_whitespace=False,
                                                 separators=(",", ":"))
        if spec.kind == "regex":
            return compiler.compile_regex(spec.value)
        if spec.kind == "grammar":
            return compiler.compile_grammar(spec.value)
        if spec.kind == "structural_tag":
            return compiler.compile_structural_tag(spec.value)
        raise ValueError(f"Unknown constraint kind {spec.kind}")


class Constraint:
    def __init__(self, tokenizer, spec, prompt_length: int, vocab_size: int | None = None):
        self.spec = Spec.parse(spec)
        if self.spec is None:
            raise ValueError("Supply a JSON schema, JSON-object, regex or EBNF constraint")
        self.compiled = compile_for(tokenizer, self.spec, vocab_size)
        self.vocab_size = self.compiled.tokenizer_info.vocab_size
        self.prompt_length = int(prompt_length)
        self._rows = []

    def masks(self, histories: list[list[int]]) -> np.ndarray:
        import xgrammar as xg
        bitmap = np.full((len(histories), (self.vocab_size + 31) // 32), -1, dtype=np.int32)
        while len(self._rows) < len(histories):
            self._rows.append((xg.GrammarMatcher(self.compiled), []))
        for row, tokens in enumerate(histories):
            matcher, previous = self._rows[row]
            generated = tokens[self.prompt_length:]
            common = 0
            for a, b in zip(previous, generated):
                if a != b:
                    break
                common += 1
            if common < len(previous):
                matcher.rollback(len(previous) - common)
            for token in generated[common:]:
                if not matcher.accept_token(int(token)):
                    raise ValueError("Generation history contains a token outside the requested grammar")
            self._rows[row] = matcher, list(generated)
            if matcher.is_terminated():
                # A finished beam can stay in a batch while others decode: allow only stop ids.
                bitmap[row].fill(0)
                for token in self.compiled.tokenizer_info.stop_token_ids:
                    bitmap[row, token // 32] |= np.array(1 << (token % 32), dtype=np.uint32).view(np.int32)
            else:
                matcher.fill_next_token_bitmask(bitmap, index=row)
        return bitmap

    def __call__(self, tokens, logits):
        is_torch = type(logits).__module__.startswith("torch")
        histories = tokens.detach().cpu().tolist() if is_torch else tokens.tolist()
        if not histories or isinstance(histories[0], int):
            histories = [histories]
        masks = self.masks(histories)
        if is_torch:
            import torch
            index = np.arange(logits.shape[-1])
            allowed = ((masks.view(np.uint32)[:, index // 32] >> (index % 32)) & 1).astype(np.bool_)
            return logits.masked_fill(~torch.from_numpy(allowed).to(logits.device), float("-inf"))
        import mlx.core as mx
        from xgrammar.kernels.apply_token_bitmask_mlx import apply_token_bitmask_mlx
        return apply_token_bitmask_mlx(mx.array(masks), logits, self.vocab_size)


def model_vocab(model) -> int | None:
    config = getattr(model, "config", None) or getattr(model, "args", None)
    if isinstance(config, dict):
        return config.get("vocab_size") or config.get("text_config", {}).get("vocab_size")
    return getattr(config, "vocab_size", None) or getattr(getattr(config, "text_config", None), "vocab_size", None)
