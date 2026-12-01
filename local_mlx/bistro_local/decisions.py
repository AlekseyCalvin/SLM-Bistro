"""Typed decisions on local checkpoints or OpenRouter, without inventing probabilities.

Local checkpoints keep their existing scored-candidate/native-head paths. OpenRouter uses first-token
logprobs only when every option is covered by the returned candidate set; otherwise it uses a strict
JSON schema and labels the result uncalibrated. Repeated structured samples can supply an empirical
distribution, which goes through the same five-bin ECE and NLL temperature grid as the local trainer.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import time


def _state_text(state: Any) -> str:
    if isinstance(state, str):
        return state
    return json.dumps(state, ensure_ascii=False, default=str)


def _questions(questions: dict) -> dict:
    if isinstance(questions, str):
        try:
            questions = json.loads(questions)
        except ValueError as exc:
            raise ValueError("Decision questions must be a JSON object") from exc
    if not isinstance(questions, dict) or not questions:
        raise ValueError("Provide named decision questions")
    out = {}
    for name, spec in questions.items():
        if not isinstance(spec, dict):
            raise ValueError(f"Decision question {name!r} must be a setting group")
        q = dict(spec)
        q["type"] = "noul" if q.get("type") == "bool" else str(q.get("type", "choice")).lower()
        if q["type"] not in ("choice", "noul", "score"):
            raise ValueError(f"Decision question {name!r} has unsupported type {q['type']!r}")
        out[str(name)] = q
    return out


def _question(name: str, spec: dict, state: str) -> tuple[str, list[str], str, dict]:
    """The shared ATELIER prompt/options, kept local so API calls do not need a tokenizer."""
    q_type = spec["type"]
    instr = str(spec.get("instructions") or name).strip()
    criteria = spec.get("criteria")
    if q_type == "noul":
        options = ["false", "true"]
        lines = [f"- {k}: {criteria[k]}" for k in options if isinstance(criteria, dict) and k in criteria] or [
            "- false: No / False", "- true: Yes / True"]
        schema = {"type": "boolean"}
    elif q_type == "score":
        if isinstance(criteria, list):
            options = [str(i) for i in range(len(criteria))]
            lines = [f"- {i}: {desc}" for i, desc in enumerate(criteria)]
        elif isinstance(criteria, dict):
            options = sorted(str(k) for k in criteria)
            lines = [f"- {k}: {criteria[k]}" for k in options]
        else:
            options = ["0", "1", "2", "3"]
            lines = [f"- {k}: Level {k}" for k in options]
        if not options:
            raise ValueError(f"Decision question {name!r} has no score options")
        numeric = all(re.fullmatch(r"-?\d+", x) for x in options)
        schema = {"type": "integer", "enum": [int(x) for x in options]} if numeric else {
            "type": "string", "enum": options}
    else:
        if isinstance(criteria, dict):
            options = [str(x) for x in criteria]
            lines = [f"- {x}: {criteria[x]}" for x in criteria]
        elif isinstance(criteria, list):
            options = [str(x) for x in criteria]
            lines = [f"- {x}" for x in options]
        else:
            options = ["yes", "no"]
            lines = ["- yes", "- no"]
        if not options or len(set(options)) != len(options):
            raise ValueError(f"Decision question {name!r} needs unique, non-empty options")
        schema = {"type": "string", "enum": options}
    prompt = (f"### State:\n{state.strip()}\n\n"
              f"### Decision Question ({name} · type={q_type}):\n{instr}\n\n"
              f"### Options:\n" + "\n".join(lines) + "\n\n### Decision Answer:\n")
    return prompt, options, q_type, schema


def _softmax(scores: list[float], temperature: float = 1.0) -> list[float]:
    if not scores:
        return []
    t = max(0.05, float(temperature))
    top = max(scores) / t
    values = [math.exp((float(x) / t) - top) for x in scores]
    total = sum(values)
    return [x / total for x in values]


def _ece(confidences: list[float], corrects: list[int], n_bins: int = 5) -> float:
    """The local trainer's equal-width five-bin ECE, including its boundary convention."""
    if not confidences:
        return 0.0
    total = 0.0
    for b in range(n_bins):
        lo, hi = b / n_bins, (b + 1) / n_bins
        rows = [(c, y) for c, y in zip(confidences, corrects) if lo <= c and (c <= hi if hi == 1 else c < hi)]
        if rows:
            total += len(rows) / len(confidences) * abs(sum(y for _, y in rows) / len(rows) -
                                                        sum(c for c, _ in rows) / len(rows))
    return float(total)


def calibrate_scores(rows: list[dict]) -> dict:
    """Fit T by NLL over the same 81-point [0.1, 10] grid used by CPUFastDecisionModel."""
    usable = [r for r in rows if isinstance(r.get("scores"), list) and r["scores"] and
              isinstance(r.get("target"), int) and 0 <= r["target"] < len(r["scores"])]
    if not usable:
        return {"available": False, "temperature": None, "accuracy": None, "ece_before": None,
                "ece_after": None, "by_type": {}, "n_evaluated": 0,
                "reason": "No covered option-score vectors are available for calibration."}

    def stats(temp: float):
        nll, confs, corrs = 0.0, [], []
        for row in usable:
            probs = _softmax([float(x) for x in row["scores"]], temp)
            best = max(range(len(probs)), key=lambda i: probs[i])
            nll -= math.log(max(probs[int(row["target"])], 1e-300))
            confs.append(probs[best]); corrs.append(int(best == int(row["target"])))
        return nll, confs, corrs

    temperatures = [10 ** (-1 + 2 * i / 80) for i in range(81)]
    best = min(temperatures, key=lambda t: stats(t)[0])
    _, conf0, corr0 = stats(1.0)
    _, conf1, corr1 = stats(best)
    by_type: dict[str, list[int]] = {}
    for row, ok in zip(usable, corr1):
        by_type.setdefault(str(row.get("type") or "choice"), []).append(ok)
    return {"available": True, "temperature": round(best, 3), "accuracy": round(sum(corr1) / len(corr1), 4),
            "ece_before": round(_ece(conf0, corr0), 4), "ece_after": round(_ece(conf1, corr1), 4),
            "by_type": {k: round(sum(v) / len(v), 3) for k, v in by_type.items()}, "n_evaluated": len(usable)}


def _calibration_key(model: str, questions: dict, method: str) -> str:
    raw = json.dumps({"model": model, "questions": questions, "method": method}, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(raw.encode()).hexdigest()[:24]


def _saved_calibration(key: str) -> dict | None:
    from . import paths
    rows = paths.settings().get("openrouter_decision_calibration") or {}
    row = rows.get(key)
    return row if isinstance(row, dict) and row.get("available") else None


def _save_calibration(key: str, value: dict) -> None:
    from . import paths
    rows = dict(paths.settings().get("openrouter_decision_calibration") or {})
    rows[key] = value
    paths.save_settings(openrouter_decision_calibration=dict(sorted(rows.items())[-100:]))


def _decision_request(bundle, **values):
    from . import remote
    supported = set(bundle.meta.get("supported_parameters") or [])
    mandatory = bool((bundle.meta.get("reasoning") or {}).get("mandatory"))
    if "reasoning" in supported and not mandatory:
        values.setdefault("reasoning", "off")
    return remote._Request(**values)


def _remote_collect(bundle, messages: list[dict], request):
    from . import remote
    for attempt in range(3):
        text, reasoning, stats = "", "", {}
        try:
            for content, think, _call, usage in remote._events(bundle, messages, request, [], None):
                text += content
                reasoning += think
                if usage:
                    for key, value in usage.items():
                        if value is not None:
                            stats[key] = value
            if stats.get("generation_id"):
                from . import openrouter_free
                openrouter_free.queue_generation(str(stats["generation_id"]))
            return text, reasoning, stats
        except Exception as exc:
            # Retry only a prestream rate limit. A midstream failure must never duplicate text.
            if attempt == 2 or text or reasoning or "ratelimit" not in type(exc).__name__.lower():
                raise
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError("OpenRouter decision request failed")


def _strip_json(text: str) -> str:
    value = text.strip()
    if value.startswith("```"):
        value = re.sub(r"^```(?:json)?\s*", "", value, flags=re.I)
        value = re.sub(r"\s*```$", "", value)
    return value


def _token_label(token: Any) -> str:
    value = str(token or "").strip().lower()
    if isinstance(token, list):
        try:
            value = bytes(token).decode("utf-8", "ignore").strip().lower()
        except Exception:
            value = ""
    return re.sub(r"[^a-z0-9_-]+", "", value)


def _logprob_scores(options: list[str], payload: Any) -> list[float] | None:
    """Map a returned first-token candidate set only when it covers every option exactly once."""
    if not isinstance(payload, dict):
        return None
    rows = payload.get("content") or payload.get("refusal") or []
    if not isinstance(rows, list) or not rows:
        return None
    top = rows[0].get("top_logprobs") if isinstance(rows[0], dict) else None
    if not isinstance(top, list) or not top:
        return None
    wanted = {_token_label(x): i for i, x in enumerate(options)}
    if len(wanted) != len(options):
        return None
    found: dict[int, float] = {}
    for row in top:
        if not isinstance(row, dict):
            continue
        label = _token_label(row.get("token"))
        index = wanted.get(label)
        if index is None or index in found:
            continue
        try:
            value = float(row.get("logprob"))
        except (TypeError, ValueError):
            continue
        if math.isfinite(value):
            found[index] = value
    if len(found) != len(options):
        return None
    return [found[i] for i in range(len(options))]


def _answer(options: list[str], q_type: str, index: int) -> Any:
    raw = options[index]
    if q_type == "noul":
        return raw.lower() == "true"
    if q_type == "score":
        try:
            return int(raw)
        except ValueError:
            return raw
    return raw


def _render(options: list[str], q_type: str, probs: list[float] | None, method: str) -> dict:
    if probs is None:
        return {"type": q_type, "answer": None, "confidence": None, "probabilities": None, "method": method}
    best = max(range(len(probs)), key=lambda i: probs[i])
    return {"type": q_type, "answer": _answer(options, q_type, best), "confidence": round(probs[best], 4),
            "probabilities": {o: round(p, 4) for o, p in zip(options, probs)}, "method": method}


def _schema(questions: dict) -> tuple[dict, dict]:
    properties, meta = {}, {}
    for name, spec in questions.items():
        _prompt, options, q_type, field = _question(name, spec, "")
        properties[name] = field
        meta[name] = (options, q_type)
    return {"type": "object", "properties": properties, "required": list(properties),
            "additionalProperties": False}, meta


def _structured_once(bundle, state: str, questions: dict, request) -> tuple[dict, dict]:
    from . import remote
    from .structured import Spec
    schema, meta = _schema(questions)
    request.response_format = {"type": "json_schema", "json_schema": {"name": "typed_decisions", "strict": True,
                                                                      "schema": schema}}
    prompt = (state.strip() + "\n\nAnswer every named decision question. Return only the JSON object; "
              "use exactly the allowed option, boolean or score values.")
    text, _reasoning, stats = _remote_collect(bundle, [{"role": "user", "content": prompt}], request)
    value = Spec.parse({"type": "json_schema", "json_schema": {"schema": schema}}).validate(_strip_json(text))
    return value, stats


def _remote_predict(model: str, state: Any, questions: dict, samples: int = 1,
                    calibration_rows: list[dict] | None = None) -> dict:
    from . import remote, serve
    qs = _questions(questions)
    state = _state_text(state)
    samples = max(1, min(20, int(samples or 1)))
    bundle = remote.load(model)
    supported = set(bundle.meta.get("supported_parameters") or [])
    mandatory_reasoning = bool((bundle.meta.get("reasoning") or {}).get("mandatory"))
    has_logprobs = "logprobs" in supported and not mandatory_reasoning
    has_structured = bool(supported & {"response_format", "structured_outputs"})
    if not has_logprobs and not has_structured:
        raise ValueError("This OpenRouter model advertises neither logprobs nor structured outputs")
    method = "openrouter logprobs" if has_logprobs else "openrouter structured outputs"
    key = _calibration_key(model, qs, method)
    calibration = _saved_calibration(key)
    if calibration_rows:
        calibration = calibrate_remote(model, calibration_rows, samples=samples, question_key=qs)
    temperature = float((calibration or {}).get("temperature") or 1.0)
    decisions: dict[str, dict] = {}
    used_structured = False
    with serve.LOCK:
        for name, spec in qs.items():
            prompt, options, q_type, _field = _question(name, spec, state)
            scores = None
            if has_logprobs:
                req = _decision_request(bundle, max_tokens=4, temperature=0., logprobs=True, top_logprobs=20)
                _text, _reasoning, stats = _remote_collect(bundle, [{"role": "user", "content": prompt}], req)
                scores = _logprob_scores(options, stats.get("logprobs"))
            if scores is not None:
                probs = _softmax(scores, temperature)
                decisions[name] = _render(options, q_type, probs, "openrouter first-token logprobs")
                continue
            used_structured = True
            if not has_structured:
                raise ValueError(f"OpenRouter logprobs did not cover every option for {name!r}, and this model has no structured output")
            counts = [0] * len(options)
            last = None
            req = _decision_request(bundle, max_tokens=2048 if mandatory_reasoning else 512, temperature=0. if samples == 1 else .7,
                                  response_format={"type": "json_object"})
            for _ in range(samples):
                value, stats = _structured_once(bundle, state, {name: spec}, req)
                answer = value[name]
                raw = str(answer).lower() if q_type == "noul" else str(answer)
                if raw not in [x.lower() for x in options]:
                    raise ValueError(f"OpenRouter returned an out-of-schema answer for {name!r}")
                index = [x.lower() for x in options].index(raw)
                counts[index] += 1
                last = (answer, stats)
            probs = [c / samples for c in counts] if samples > 1 else None
            item = _render(options, q_type, probs, "openrouter structured output")
            if probs is None:
                item["answer"] = last[0] if last else None
            else:
                item["answer"] = _answer(options, q_type, max(range(len(counts)), key=lambda i: counts[i]))
            item["samples"] = samples
            decisions[name] = item

    caveat = ""
    if used_structured:
        caveat = ("Structured output is uncalibrated: it supplies a validated label, not a model probability. "
                  + (f"Probabilities are empirical frequencies from {samples} samples at provider temperature 0.7."
                     if samples > 1 else "Calibration is unavailable until covered logprobs or repeated samples are supplied."))
    return {"model": model, "backend": "openrouter", "method": method + (" with structured fallback" if used_structured else ""), "decisions": decisions,
            "calibration": calibration, "calibration_caveat": caveat,
            "provider": bundle.meta.get("top_provider") or {}}


def calibrate_remote(model: str, rows: list[dict], samples: int = 1, max_rows: int = 32,
                     question_key: dict | None = None) -> dict:
    """Score held-out typed-decision rows and fit the shared temperature/ECE grid."""
    from . import remote, serve
    if not isinstance(rows, list) or not rows:
        return calibrate_scores([])
    qs_rows = []
    for row in rows[:max_rows]:
        gold = row.get("gold") if isinstance(row.get("gold"), dict) else {}
        if isinstance(row.get("gold"), str):
            try:
                gold = json.loads(row["gold"])
            except ValueError:
                gold = {}
        for name, spec in _questions(row.get("questions") or {}).items():
            if name not in gold or not isinstance(gold[name], dict):
                continue
            prompt, options, q_type, _field = _question(name, spec, _state_text(row.get("state", "")))
            label = str(gold[name].get("label", "")).strip()
            if label not in options:
                match = next((x for x in options if x.lower() == label.lower()), None)
                label = match or ""
            if label in options:
                qs_rows.append((prompt, options, q_type, options.index(label)))
    bundle = remote.load(model)
    supported = set(bundle.meta.get("supported_parameters") or [])
    mandatory_reasoning = bool((bundle.meta.get("reasoning") or {}).get("mandatory"))
    can_logprobs = "logprobs" in supported and not mandatory_reasoning
    scored = []
    with serve.LOCK:
        for prompt, options, q_type, target in qs_rows[:max_rows]:
            scores = None
            if can_logprobs:
                req = _decision_request(bundle, max_tokens=4, temperature=0., logprobs=True, top_logprobs=20)
                _text, _reasoning, stats = _remote_collect(bundle, [{"role": "user", "content": prompt}], req)
                scores = _logprob_scores(options, stats.get("logprobs"))
            if scores is None and supported & {"response_format", "structured_outputs"} and int(samples or 1) > 1:
                counts = [0] * len(options)
                req = _decision_request(bundle, max_tokens=2048 if mandatory_reasoning else 512, temperature=.7, response_format={"type": "json_object"})
                for _ in range(max(1, min(20, int(samples)))):
                    value, _stats = _structured_once(bundle, prompt, {"answer": {"type": "choice", "criteria": options}}, req)
                    answer = str(value["answer"])
                    if answer in options:
                        counts[options.index(answer)] += 1
                if sum(counts):
                    scores = [math.log(max(c / sum(counts), 1e-300)) for c in counts]
            if scores is not None:
                scored.append({"scores": scores, "target": target, "type": q_type})
    result = calibrate_scores(scored)
    method = "openrouter logprobs" if can_logprobs else "openrouter structured outputs"
    key = _calibration_key(model, question_key or {"rows": [r.get("questions") for r in rows[:max_rows]]}, method)
    _save_calibration(key, result)
    result["model"] = model
    result["method"] = method
    result["scored"] = len(scored)
    result["requested"] = len(qs_rows[:max_rows])
    result["calibration_caveat"] = ("Temperature scales only covered logprob vectors or empirical repeated-sample "
                                    "frequencies. Single structured labels are excluded, never assigned zero probability.")
    return result


def predict(model: str, state, questions: dict, backend: str = "auto", media: dict | None = None,
            samples: int = 1, calibration_rows: list[dict] | None = None):
    from . import HAS_MLX, native, remote
    from .dual import DUAL, TORCH_MPS, TORCH_CPU, TORCH_CUDA
    from . import serve as S
    if backend not in ("auto", "torch", "mlx", "mps", "cpu", "cuda", "openrouter"):
        raise ValueError("Choose auto, torch, mlx, mps, cpu, cuda or openrouter")
    questions = _questions(questions)
    if remote.parse(model) and remote.parse(model)[0] == "openrouter":
        if media:
            raise ValueError("OpenRouter typed decisions currently accept text state; use chat for multimodal input")
        return _remote_predict(model, state, questions, samples=samples, calibration_rows=calibration_rows)
    if backend == "openrouter":
        raise ValueError("Choose an openrouter:model id for the OpenRouter decision backend")
    with S.LOCK:
        if backend in ("auto", "mlx") and HAS_MLX:
            cfg = native.config(model)
            if native.wants(cfg) or backend == "mlx":
                bundle = native.load(model)
                return {"model": model, "backend": "mlx", "method": "native decision head",
                        "decisions": native.WORKER.call("decide", {"state": state, "questions": questions,
                                                                    "media": media or {}})}
        if backend == "mlx":
            raise ValueError("This machine has no native MLX decision runtime")
        import torch
        mode = {"cpu": TORCH_CPU, "mps": TORCH_MPS, "cuda": TORCH_CUDA}.get(
            backend, TORCH_MPS if torch.backends.mps.is_available() else TORCH_CUDA if torch.cuda.is_available() else TORCH_CPU)
        bundle = DUAL.load("", model, load_mode=mode)
        if media:
            method = getattr(bundle.model, "predict", None)
            if not callable(method):
                raise ValueError("This decision checkpoint has no multimodal prediction method")
            values = method(getattr(bundle, "processor", None) or bundle.tokenizer, state, questions, **media)
            name = "checkpoint prediction method"
        else:
            from bistro.data_pipeline import CPUFastDecisionModel
            values = CPUFastDecisionModel.predict(bundle.model, bundle.tokenizer, _state_text(state), questions)
            name = "scored candidates (existing ATELIER decision method)"
        return {"model": model, "backend": str(next(bundle.model.parameters()).device), "method": name, "decisions": values}
