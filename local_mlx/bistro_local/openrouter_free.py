"""OpenRouter's catalog, account, routing, embeddings and generation receipts.

Server-side only: keys come from the environment or credential store through `bistro_local.account`
and never reach the browser. This is the one stdlib client for non-streaming OpenRouter API calls;
`remote.py` owns the OpenAI-compatible generation stream. Pure parsers accept decoded API JSON so
unit tests run offline against saved fixtures.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
import re
import threading
import time
from typing import Any
import urllib.error
import urllib.parse
import urllib.request

OR_API = "https://openrouter.ai/api/v1"
API_KEYS_URL = "https://openrouter.ai/keys"
SIGN_UP_URL = "https://openrouter.ai"
PROVIDER_LOGGING_URL = "https://openrouter.ai/docs/guides/privacy/provider-logging"
ZDR_DOCS_URL = "https://openrouter.ai/docs/guides/features/zdr"
LIMITS_DOCS_URL = "https://openrouter.ai/docs/api/reference/limits"

CACHE_TTL = 600.0  # ~10 minutes
_HTTP_TIMEOUT = 12.0
_MAX_WORKERS = 8
_GENERATION_LIMIT = 20
_EMBEDDINGS_MODELS = "/api/v1/embeddings/models"
_DEFAULT_ROUTING = {
    "provider_order": [], "allow_fallbacks": True, "zdr": False,
    "data_collection": "allow", "sort": "auto", "models": [],
}

RATE_LIMIT_NOTE = "Free models allow up to 20 requests per minute; the daily counter below is the remaining request budget."
QUOTA_NOTE = (
    "Free models allow up to 20 requests/min and 50 requests/day on new accounts. "
    "Adding $10 or more in credit permanently raises the daily limit to 1,000 requests/day, "
    "even after that credit is spent."
)

_LOCK = threading.RLock()
_FETCH_LOCK = threading.Lock()
_CACHE: dict[str, Any] = {"key_hash": "", "fetched_at": 0.0, "data": None}
_MODEL_META: dict[str, dict[str, Any]] = {}
_ALL_MODELS: dict[str, dict[str, Any]] = {}
_ALL_MODELS_AT = 0.0
_CATALOG_CACHE: dict[str, Any] = {"key_hash": "", "fetched_at": 0.0, "data": None}
_ENDPOINT_CACHE: dict[str, tuple[float, dict[str, Any]]] = {}

_FREE_SUFFIX_RE = re.compile(r"\s*\(free\)\s*$", re.IGNORECASE)
_CHAT_ENDPOINT = "/api/v1/chat/completions"
REMOTE_PROVIDERS = ("openrouter", "openai", "anthropic", "ollama")
_REMOTE_RE = re.compile(rf"^({'|'.join(REMOTE_PROVIDERS)}):(.+)$")


def parse_remote(repo: str) -> tuple[str, str] | None:
    """Parse `provider:model` without importing heavy runtime/torch modules."""
    m = _REMOTE_RE.match((repo or "").strip())
    return (m.group(1), m.group(2).strip()) if m else None


def _active_key() -> str:
    if "OPENROUTER_API_KEY" in os.environ:
        return (os.environ.get("OPENROUTER_API_KEY") or "").strip()
    try:
        from . import account
        return (account.secret_get("openrouter") or "").strip()
    except Exception:
        return ""


def _key_hash(key: str) -> str:
    return hashlib.sha256(key.encode("utf-8")).hexdigest()[:16] if key else ""


def invalidate_cache() -> None:
    global _ALL_MODELS_AT
    with _LOCK:
        _CACHE.update(key_hash="", fetched_at=0.0, data=None)
        _MODEL_META.clear()
        _ALL_MODELS.clear()
        _ALL_MODELS_AT = 0.0
        _CATALOG_CACHE.update(key_hash="", fetched_at=0.0, data=None)
        _ENDPOINT_CACHE.clear()


def is_free_model(model: dict[str, Any]) -> bool:
    """Free models are `:free` ids plus the `openrouter/free` router (zero token price alone is not enough)."""
    mid = str(model.get("id") or "").strip()
    return mid == "openrouter/free" or mid.endswith(":free")


def is_loadable_chat_model(model: dict[str, Any]) -> bool:
    """Chat models Bistro can load: text output (including VLMs), excluding embeddings/rerank/speech/image/video/decisions."""
    arch = model.get("architecture") or {}
    outputs = [str(m).lower() for m in (arch.get("output_modalities") or [])]
    if "text" not in outputs:
        return False
    endpoints = model.get("endpoints")
    if isinstance(endpoints, list) and endpoints:
        return _CHAT_ENDPOINT in endpoints
    return True


def _non_chat_kind(model: dict[str, Any]) -> str:
    arch = model.get("architecture") or {}
    outputs = [str(m).lower() for m in (arch.get("output_modalities") or []) if str(m).lower() != "text"]
    if outputs:
        return outputs[0]
    endpoints = [str(e) for e in (model.get("endpoints") or [])]
    for token, label in (
        ("embeddings", "embeddings"),
        ("rerank", "rerank"),
        ("speech", "speech"),
        ("images", "image"),
        ("video", "video"),
        ("decisions", "decisions"),
    ):
        if any(token in ep for ep in endpoints):
            return label
    return "other"


def format_context(tokens: int | None) -> str:
    if not tokens or tokens <= 0:
        return "—"
    if tokens >= 1_000_000:
        if tokens <= 1_050_000:
            return "1M"
        val = tokens / 1_000_000
        return f"{val:.1f}M".replace(".0M", "M")
    if tokens >= 1_000:
        return f"{round(tokens / 1_000)}K"
    return str(tokens)


def _clean_name(model: dict[str, Any]) -> str:
    raw = str(model.get("name") or model.get("id") or "").strip()
    cleaned = _FREE_SUFFIX_RE.sub("", raw).strip()
    return cleaned or raw


def _items_of(payload: Any) -> list[dict[str, Any]]:
    if isinstance(payload, dict):
        data = payload.get("data")
        if isinstance(data, list):
            return [x for x in data if isinstance(x, dict)]
        return []
    if isinstance(payload, list):
        return [x for x in payload if isinstance(x, dict)]
    return []


def _provider_index(providers_payload: Any) -> dict[str, dict[str, Any]]:
    idx: dict[str, dict[str, Any]] = {}
    for row in _items_of(providers_payload):
        for key in (row.get("name"), row.get("slug")):
            norm = _norm_provider(key)
            if norm and norm not in idx:
                idx[norm] = row
    return idx


def _norm_provider(name: Any) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(name or "").strip().lower())


def _lookup_provider_row(provider_name: str, prov_idx: dict[str, dict[str, Any]]) -> dict[str, Any]:
    norm = _norm_provider(provider_name)
    if norm in prov_idx:
        return prov_idx[norm]
    return {}


def _endpoints_list(raw: Any) -> list[dict[str, Any]]:
    if isinstance(raw, dict):
        data = raw.get("data")
        if isinstance(data, dict) and isinstance(data.get("endpoints"), list):
            return [e for e in data["endpoints"] if isinstance(e, dict)]
        if isinstance(raw.get("endpoints"), list):
            return [e for e in raw["endpoints"] if isinstance(e, dict)]
        if isinstance(data, list):
            return [e for e in data if isinstance(e, dict)]
    elif isinstance(raw, list):
        return [e for e in raw if isinstance(e, dict)]
    return []


def _infer_vendor_provider(model_id: str, prov_idx: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    """Fallback when per-model endpoints could not be fetched: match unambiguous vendor slug."""
    if "/" not in model_id or model_id == "openrouter/free":
        return []
    vendor = model_id.split("/", 1)[0]
    row = _lookup_provider_row(vendor, prov_idx)
    if not row:
        return []
    return [{
        "name": str(row.get("name") or vendor),
        "privacy_policy_url": str(row.get("privacy_policy_url") or row.get("terms_of_service_url") or ""),
        "zdr": False,
        "inferred": True,
    }]


def build_catalog(
    models_payload: Any,
    zdr_payload: Any,
    providers_payload: Any,
    endpoints_by_id: dict[str, Any] | None = None,
    *,
    fetched_at: float | None = None,
) -> dict[str, Any]:
    """Parse OpenRouter API JSON into the loadable free chat list and non-chat count."""
    prov_idx = _provider_index(providers_payload)
    zdr_entries = _items_of(zdr_payload)

    # Match ZDR strictly on exact free `model_id` (never strip `:free` and conflate paid ZDR endpoints).
    zdr_pairs: set[tuple[str, str]] = set()
    zdr_models: set[str] = set()
    for entry in zdr_entries:
        mid = str(entry.get("model_id") or "").strip()
        if not mid:
            continue
        zdr_models.add(mid)
        pnorm = _norm_provider(entry.get("provider_name"))
        if pnorm:
            zdr_pairs.add((mid, pnorm))

    endpoints_map = endpoints_by_id or {}
    chat_models: list[dict[str, Any]] = []
    other_counts: dict[str, int] = {}
    total_free = 0

    for model in _items_of(models_payload):
        if not is_free_model(model):
            continue
        total_free += 1
        if not is_loadable_chat_model(model):
            kind = _non_chat_kind(model)
            other_counts[kind] = other_counts.get(kind, 0) + 1
            continue

        mid = str(model.get("id") or "").strip()
        arch = model.get("architecture") or {}
        inputs = [str(x).lower() for x in (arch.get("input_modalities") or ["text"])]
        top_provider = model.get("top_provider") or {}
        ctx = model.get("context_length") or top_provider.get("context_length")

        eps = _endpoints_list(endpoints_map.get(mid))
        active_eps = [e for e in eps if e.get("status") in (0, None)] or eps
        if not ctx and active_eps:
            ctxs = [int(e["context_length"]) for e in active_eps if isinstance(e.get("context_length"), (int, float)) and e["context_length"] > 0]
            ctx = max(ctxs) if ctxs else None
        ctx_int = int(ctx) if isinstance(ctx, (int, float)) and ctx > 0 else None

        is_router = mid == "openrouter/free"
        providers: list[dict[str, Any]] = []
        seen_provs: set[str] = set()

        if is_router:
            providers.append({
                "name": "OpenRouter router",
                "privacy_policy_url": PROVIDER_LOGGING_URL,
                "zdr": False,
            })
        elif active_eps:
            for ep in active_eps:
                pname = str(ep.get("provider_name") or "").strip()
                if not pname:
                    continue
                pnorm = _norm_provider(pname)
                if pnorm in seen_provs:
                    continue
                seen_provs.add(pnorm)
                prow = _lookup_provider_row(pname, prov_idx)
                policy = str(prow.get("privacy_policy_url") or prow.get("terms_of_service_url") or "")
                is_ep_zdr = (mid, pnorm) in zdr_pairs
                providers.append({
                    "name": pname,
                    "privacy_policy_url": policy,
                    "zdr": is_ep_zdr,
                })
        else:
            inferred = _infer_vendor_provider(mid, prov_idx)
            if inferred:
                for p in inferred:
                    p["zdr"] = (mid, _norm_provider(p["name"])) in zdr_pairs or mid in zdr_models
                providers = inferred

        if is_router:
            zdr_state = "varies"
            retention_label = "Varies by routed provider"
        elif providers and all(p["zdr"] for p in providers):
            zdr_state = "yes"
            retention_label = "Zero data retention"
        elif providers and any(p["zdr"] for p in providers):
            zdr_state = "partial"
            retention_label = "Zero retention on some providers"
        elif not providers and mid in zdr_models:
            zdr_state = "yes"
            retention_label = "Zero data retention"
        else:
            zdr_state = "no"
            retention_label = "Not listed as zero retention"

        policy_url = next((p["privacy_policy_url"] for p in providers if p.get("privacy_policy_url")), "")
        if not policy_url:
            policy_url = PROVIDER_LOGGING_URL

        chat_models.append({
            "id": mid,
            "load_id": f"openrouter:{mid}",
            "name": _clean_name(model),
            "context_length": ctx_int,
            "context_label": format_context(ctx_int),
            "input_modalities": inputs,
            "is_vlm": "image" in inputs,
            "is_router": is_router,
            "providers": providers,
            "zdr": zdr_state,
            "retention_label": retention_label,
            "policy_url": policy_url,
        })

    chat_models.sort(key=lambda m: (0 if m["is_router"] else 1, m["name"].lower(), m["id"].lower()))

    other_total = sum(other_counts.values())
    ordered_kinds = sorted(other_counts.items(), key=lambda kv: (-kv[1], kv[0]))
    if other_total:
        breakdown = ", ".join(f"{n} {k}" for k, n in ordered_kinds)
        noun = "other free model" if other_total == 1 else "other free models"
        other_summary = f"{other_total} {noun} not shown here ({breakdown})."
    else:
        other_summary = ""

    ts = float(fetched_at if fetched_at is not None else time.time())
    return {
        "models": chat_models,
        "chat_count": len(chat_models),
        "other_free_count": other_total,
        "other_free_by_kind": dict(ordered_kinds),
        "other_free_summary": other_summary,
        "total_free": total_free,
        "quota_note": QUOTA_NOTE,
        "zdr_docs_url": ZDR_DOCS_URL,
        "provider_logging_url": PROVIDER_LOGGING_URL,
        "fetched_at": ts,
    }


def _fetch_json(url: str, key: str = "", timeout: float = _HTTP_TIMEOUT,
                method: str = "GET", body: Any = None) -> Any:
    headers = {
        "Accept": "application/json",
        "User-Agent": "SLM-Bistro",
        "X-Title": "SLM Bistro",
    }
    data = None
    if body is not None:
        data = json.dumps(body, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        headers["Content-Type"] = "application/json"
    if key:
        headers["Authorization"] = f"Bearer {key}"
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8", "replace"))


def api_request(path: str, *, method: str = "GET", body: Any = None,
                timeout: float = _HTTP_TIMEOUT, authenticated: bool = True) -> Any:
    """One non-streaming API request. Callers never handle the key or construct auth headers."""
    key = _active_key() if authenticated else ""
    if authenticated and not key:
        raise ValueError("Sign in to OpenRouter first.")
    if not path.startswith("/"):
        path = "/" + path
    return _fetch_json(OR_API + path, key=key, timeout=timeout, method=method, body=body)


def _model_endpoints_url(model_id: str) -> str:
    # Keep the slash between author/slug intact while encoding special characters (e.g. `:free`).
    quoted = "/".join(urllib.parse.quote(part, safe="") for part in str(model_id).split("/"))
    return f"{OR_API}/models/{quoted}/endpoints"


def _fetch_endpoints_for(model_ids: list[str], key: str) -> dict[str, Any]:
    targets = [mid for mid in model_ids if mid and mid != "openrouter/free"]
    if not targets:
        return {}

    def one(mid: str) -> tuple[str, Any]:
        try:
            return mid, _fetch_json(_model_endpoints_url(mid), key=key, timeout=_HTTP_TIMEOUT)
        except Exception:
            return mid, None

    out: dict[str, Any] = {}
    with ThreadPoolExecutor(max_workers=min(_MAX_WORKERS, len(targets)), thread_name_prefix="or-ep") as pool:
        for mid, payload in pool.map(one, targets):
            if payload is not None:
                out[mid] = payload
    return out


def normalize_model(model: dict[str, Any]) -> dict[str, Any]:
    """Small, non-secret model record used by both the light host and execution worker."""
    arch = model.get("architecture") or {}
    inputs = [str(x).lower() for x in (arch.get("input_modalities") or ["text"])]
    top = model.get("top_provider") or {}
    return {
        "id": str(model.get("id") or ""),
        "name": _clean_name(model),
        "context_length": int(model.get("context_length") or top.get("context_length") or 0) or None,
        "max_completion_tokens": int(model.get("max_completion_tokens") or top.get("max_completion_tokens") or 0) or None,
        "input_modalities": inputs,
        "output_modalities": [str(x).lower() for x in ((arch.get("output_modalities")) or ["text"])],
        "is_vlm": "image" in inputs,
        "has_audio_input": "audio" in inputs,
        "has_image_output": "image" in (arch.get("output_modalities") or []),
        "description": str(model.get("description") or ""),
        "pricing": model.get("pricing") if isinstance(model.get("pricing"), dict) else {},
        "supported_parameters": [str(x) for x in (model.get("supported_parameters") or [])],
        "reasoning": model.get("reasoning") if isinstance(model.get("reasoning"), dict) else None,
        "default_parameters": model.get("default_parameters") if isinstance(model.get("default_parameters"), dict) else {},
    }


def _number(value: Any) -> float | None:
    try:
        return float(value) if value is not None else None
    except (TypeError, ValueError):
        return None


def _model_kind(model: dict[str, Any]) -> str:
    endpoints = {str(e).lower() for e in (model.get("endpoints") or [])}
    arch = model.get("architecture") or {}
    outputs = {str(x).lower() for x in (arch.get("output_modalities") or [])}
    if any("embeddings" in e for e in endpoints):
        return "embeddings"
    if any("decisions" in e for e in endpoints):
        return "decisions"
    if any("rerank" in e for e in endpoints):
        return "rerank"
    if "image" in outputs:
        return "image"
    if "video" in outputs:
        return "video"
    if "audio" in outputs or any("speech" in e for e in endpoints):
        return "audio"
    if is_loadable_chat_model(model):
        return "chat"
    return "other"


def _endpoint_record(ep: dict[str, Any], provider: dict[str, Any] | None = None) -> dict[str, Any]:
    provider = provider or {}
    pricing = ep.get("pricing") if isinstance(ep.get("pricing"), dict) else {}
    return {
        "provider_name": str(ep.get("provider_name") or provider.get("name") or ""),
        "provider_slug": str(ep.get("provider_slug") or provider.get("slug") or ""),
        "tag": str(ep.get("tag") or ""),
        "context_length": int(ep.get("context_length") or 0) or None,
        "max_prompt_tokens": int(ep.get("max_prompt_tokens") or 0) or None,
        "max_completion_tokens": int(ep.get("max_completion_tokens") or 0) or None,
        "supported_parameters": [str(x) for x in (ep.get("supported_parameters") or [])],
        "supports_implicit_caching": bool(ep.get("supports_implicit_caching")),
        "quantization": str(ep.get("quantization") or ""),
        "status": ep.get("status"),
        "uptime_last_30m": _number(ep.get("uptime_last_30m")),
        "latency_last_30m": _number(ep.get("latency_last_30m")),
        "throughput_last_30m": _number(ep.get("throughput_last_30m")),
        "pricing": {k: _number(v) if _number(v) is not None else v for k, v in pricing.items()},
        "privacy_policy_url": str(provider.get("privacy_policy_url") or provider.get("terms_of_service_url") or ""),
        "headquarters": str(provider.get("headquarters") or ""),
        "zdr": False,
    }


def build_full_catalog(models_payload: Any, zdr_payload: Any, providers_payload: Any,
                       endpoints_by_id: dict[str, Any] | None = None) -> dict[str, Any]:
    """Normalize every catalog model, not only the free-chat compatibility view."""
    providers = _provider_index(providers_payload)
    zdr_models: set[str] = set()
    zdr_pairs: set[tuple[str, str]] = set()
    for entry in _items_of(zdr_payload):
        mid = str(entry.get("model_id") or "").strip()
        if not mid:
            continue
        zdr_models.add(mid)
        pnorm = _norm_provider(entry.get("provider_name"))
        if pnorm:
            zdr_pairs.add((mid, pnorm))
    endpoints_by_id = endpoints_by_id or {}
    rows: list[dict[str, Any]] = []
    for model in _items_of(models_payload):
        mid = str(model.get("id") or "").strip()
        if not mid:
            continue
        arch = model.get("architecture") if isinstance(model.get("architecture"), dict) else {}
        inputs = [str(x).lower() for x in (arch.get("input_modalities") or ["text"])]
        outputs = [str(x).lower() for x in (arch.get("output_modalities") or ["text"])]
        pricing_raw = model.get("pricing") if isinstance(model.get("pricing"), dict) else {}
        pricing = {k: _number(v) if _number(v) is not None else v for k, v in pricing_raw.items()}
        top = model.get("top_provider") if isinstance(model.get("top_provider"), dict) else {}
        endpoints = [_endpoint_record(e, providers.get(_norm_provider(e.get("provider_name"))))
                     for e in _endpoints_list(endpoints_by_id.get(mid))]
        for ep in endpoints:
            ep["zdr"] = (mid, _norm_provider(ep["provider_name"])) in zdr_pairs
        active = [e for e in endpoints if e.get("status") in (0, None)]
        known = active or endpoints
        provider_names = list(dict.fromkeys(e["provider_name"] for e in known if e["provider_name"]))
        if not provider_names and mid != "openrouter/free":
            inferred = _infer_vendor_provider(mid, {k: v for k, v in providers.items()})
            provider_names = [p["name"] for p in inferred if p.get("name")]
        if mid == "openrouter/free":
            zdr_state = "varies"
        elif known and all(e["zdr"] for e in known):
            zdr_state = "yes"
        elif known and any(e["zdr"] for e in known):
            zdr_state = "partial"
        elif mid in zdr_models:
            zdr_state = "yes"
        else:
            zdr_state = "no"
        metrics = {
            "uptime": max((e["uptime_last_30m"] for e in known if e["uptime_last_30m"] is not None), default=None),
            "throughput": max((e["throughput_last_30m"] for e in known if e["throughput_last_30m"] is not None), default=None),
            "latency": min((e["latency_last_30m"] for e in known if e["latency_last_30m"] is not None), default=None),
        }
        eps = [str(e).lower() for e in (model.get("endpoints") or [])]
        rows.append({
            "id": mid,
            "load_id": f"openrouter:{mid}",
            "name": _clean_name(model),
            "description": str(model.get("description") or ""),
            "created": model.get("created"),
            "free": is_free_model(model),
            "kind": _model_kind(model),
            "can_chat": _CHAT_ENDPOINT in eps,
            "can_embed": any("embeddings" in e for e in eps),
            "can_decide": any("decisions" in e for e in eps) or bool(
                set(model.get("supported_parameters") or []) & {"logprobs", "response_format"}),
            "context_length": int(model.get("context_length") or top.get("context_length") or 0) or None,
            "max_completion_tokens": int(model.get("max_completion_tokens") or top.get("max_completion_tokens") or 0) or None,
            "architecture": {**arch, "input_modalities": inputs, "output_modalities": outputs},
            "input_modalities": inputs,
            "output_modalities": outputs,
            "is_vlm": "image" in inputs,
            "has_audio_input": "audio" in inputs,
            "has_image_output": "image" in outputs,
            "pricing": pricing,
            "pricing_raw": pricing_raw,
            "per_request_limits": model.get("per_request_limits"),
            "supported_parameters": [str(x) for x in (model.get("supported_parameters") or [])],
            "default_parameters": model.get("default_parameters") if isinstance(model.get("default_parameters"), dict) else {},
            "top_provider": top,
            "endpoint_paths": list(model.get("endpoints") or []),
            "providers": provider_names,
            "provider_details": [
                {"name": name, "privacy_policy_url": str((providers.get(_norm_provider(name)) or {}).get("privacy_policy_url") or ""),
                 "headquarters": str((providers.get(_norm_provider(name)) or {}).get("headquarters") or "")}
                for name in provider_names
            ],
            "zdr": zdr_state,
            "retention_label": {"yes": "Zero data retention", "partial": "Zero retention on some providers",
                                "varies": "Varies by routed provider", "no": "Not listed as zero retention"}[zdr_state],
            "policy_url": next((p["privacy_policy_url"] for p in [
                {"privacy_policy_url": str((providers.get(_norm_provider(name)) or {}).get("privacy_policy_url") or "")}
                for name in provider_names] if p.get("privacy_policy_url")), PROVIDER_LOGGING_URL),
            "endpoints": endpoints,
            "metrics": metrics,
        })
    rows.sort(key=lambda r: r["name"].lower())
    return {
        "models": rows,
        "total": len(rows),
        "providers": list(providers.values()),
        "fetched_at": time.time(),
    }


def _values(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, (list, tuple, set)):
        return [str(x).strip() for x in value if str(x).strip()]
    return [x.strip() for x in str(value).split(",") if x.strip()]


def filter_catalog(rows: list[dict[str, Any]], filters: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    """Pure catalog filtering; endpoint-aware filters use each row's normalized endpoints."""
    f = filters or {}
    q = str(f.get("query") or "").strip().lower()
    free = str(f.get("free") or "all").lower()
    kinds = {x.lower() for x in _values(f.get("kind"))}
    inputs = {x.lower() for x in _values(f.get("input_modalities"))}
    outputs = {x.lower() for x in _values(f.get("output_modalities"))}
    params = {x.lower() for x in _values(f.get("supported_parameters"))}
    providers = {_norm_provider(x) for x in _values(f.get("provider"))}
    min_context = int(f.get("min_context") or 0)
    max_prompt = _number(f.get("max_prompt_price"))
    max_completion = _number(f.get("max_completion_price"))
    min_uptime = _number(f.get("min_uptime"))
    min_throughput = _number(f.get("min_throughput"))
    zdr = str(f.get("zdr") or "").lower()
    out = []
    for row in rows:
        if free == "free" and not row.get("free"):
            continue
        if free == "paid" and row.get("free"):
            continue
        if free == "free-pinned" and not row.get("free") and row.get("id") not in {str(x) for x in _values(f.get("pinned"))}:
            continue
        if kinds and row.get("kind") not in kinds:
            continue
        if q:
            # Every word must appear somewhere, so "qwen embed" finds Qwen's embedding models; the row's kind and
            # modalities are part of what a person searches by.
            hay = " ".join([row.get("name", ""), row.get("id", ""), row.get("description", ""), str(row.get("kind", "")),
                            *row.get("providers", []), *row.get("input_modalities", []), *row.get("output_modalities", [])]).lower()
            if not all(word in hay for word in q.split()):
                continue
        if inputs and not inputs.issubset(set(row.get("input_modalities") or [])):
            continue
        if outputs and not outputs.issubset(set(row.get("output_modalities") or [])):
            continue
        if params and not params.issubset({x.lower() for x in row.get("supported_parameters") or []}):
            continue
        if min_context and int(row.get("context_length") or 0) < min_context:
            continue
        price = row.get("pricing") or {}
        prompt = _number(price.get("prompt"))
        completion = _number(price.get("completion"))
        if max_prompt is not None and (prompt is None or prompt < 0 or prompt > max_prompt):
            continue
        if max_completion is not None and (completion is None or completion < 0 or completion > max_completion):
            continue
        eps = [e for e in row.get("endpoints") or [] if e.get("status") in (0, None)] or row.get("endpoints") or []
        if providers and not providers.intersection({_norm_provider(e.get("provider_name")) for e in eps} | {_norm_provider(x) for x in row.get("providers") or []}):
            continue
        if zdr == "yes" and row.get("zdr") not in ("yes", "partial"):
            continue
        if zdr == "no" and row.get("zdr") != "no":
            continue
        metrics = row.get("metrics") or {}
        if min_uptime is not None and (metrics.get("uptime") is None or float(metrics["uptime"]) < min_uptime):
            continue
        if min_throughput is not None and (metrics.get("throughput") is None or float(metrics["throughput"]) < min_throughput):
            continue
        out.append(row)
    sort = str(f.get("sort") or "name")
    if sort == "free":
        out.sort(key=lambda r: (0 if r.get("free") else 1, str(r.get("name") or "").lower()))
    elif sort == "context":
        out.sort(key=lambda r: int(r.get("context_length") or 0), reverse=True)
    elif sort == "price":
        def price_key(row, side):
            value = _number((row.get("pricing") or {}).get(side))
            return value if value is not None and value >= 0 else float("inf")
        out.sort(key=lambda r: (price_key(r, "prompt"), price_key(r, "completion")))
    elif sort == "uptime":
        out.sort(key=lambda r: float((r.get("metrics") or {}).get("uptime") or -1), reverse=True)
    elif sort == "throughput":
        out.sort(key=lambda r: float((r.get("metrics") or {}).get("throughput") or -1), reverse=True)
    else:
        out.sort(key=lambda r: str(r.get("name") or "").lower())
    return out


def _fetch_catalog(force: bool = False) -> dict[str, Any]:
    global _ALL_MODELS_AT
    key = _active_key()
    kh = _key_hash(key)
    now = time.time()
    with _LOCK:
        cached = _CATALOG_CACHE["data"]
        if not force and cached and _CATALOG_CACHE["key_hash"] == kh and now - float(_CATALOG_CACHE["fetched_at"]) < CACHE_TTL:
            return {**cached, "cached": True}
    with ThreadPoolExecutor(max_workers=3, thread_name_prefix="or-catalog") as pool:
        f_models = pool.submit(_fetch_json, f"{OR_API}/models?output_modalities=all", key)
        f_zdr = pool.submit(_fetch_json, f"{OR_API}/endpoints/zdr", key)
        f_provs = pool.submit(_fetch_json, f"{OR_API}/providers", key)
        models_payload = f_models.result()
        try:
            zdr_payload = f_zdr.result()
        except Exception:
            zdr_payload = {"data": []}
        try:
            providers_payload = f_provs.result()
        except Exception:
            providers_payload = {"data": []}
    catalog = build_full_catalog(models_payload, zdr_payload, providers_payload)
    rows = {str(m.get("id") or ""): normalize_model(m) for m in _items_of(models_payload) if m.get("id")}
    with _LOCK:
        _ALL_MODELS.clear(); _ALL_MODELS.update(rows)
        _MODEL_META.clear(); _MODEL_META.update(rows)
        _ALL_MODELS_AT = catalog["fetched_at"]
        _CATALOG_CACHE.update(key_hash=kh, fetched_at=catalog["fetched_at"], data=catalog)
    return {**catalog, "cached": False}


def _fetch_model_endpoints(model_id: str, force: bool = False) -> dict[str, Any]:
    if not model_id or model_id == "openrouter/free":
        return {"data": {"endpoints": []}}
    now = time.time()
    with _LOCK:
        cached = _ENDPOINT_CACHE.get(model_id)
        if not force and cached and now - cached[0] < CACHE_TTL:
            return cached[1]
    payload = _fetch_json(_model_endpoints_url(model_id), _active_key())
    with _LOCK:
        _ENDPOINT_CACHE[model_id] = (time.time(), payload)
    return payload


def get_catalog(force: bool = False, filters: dict[str, Any] | None = None) -> dict[str, Any]:
    """Search the whole catalog. Endpoint filters fetch only rows that pass the cheaper filters."""
    catalog = _fetch_catalog(force=force)
    f = dict(filters or {})
    if f.get("free") == "free-pinned":
        f["pinned"] = pinned_models()
    endpoint_filter = any(f.get(k) not in (None, "") for k in ("provider", "zdr", "min_uptime", "min_throughput"))
    rows = catalog["models"]
    if endpoint_filter:
        cheap = {k: v for k, v in f.items() if k not in ("provider", "zdr", "min_uptime", "min_throughput")}
        candidates = filter_catalog(rows, cheap)
        def one(row):
            try:
                return row["id"], _fetch_model_endpoints(row["id"], force=force)
            except Exception:
                return row["id"], {"data": {"endpoints": []}}
        with ThreadPoolExecutor(max_workers=min(_MAX_WORKERS, max(1, len(candidates))), thread_name_prefix="or-endpoints") as pool:
            endpoints = dict(pool.map(one, candidates))
        enriched = build_full_catalog(
            [{"id": r["id"], "name": r["name"], "description": r["description"], "created": r["created"],
              "context_length": r["context_length"], "max_completion_tokens": r["max_completion_tokens"],
              "architecture": r["architecture"], "pricing": r["pricing_raw"], "top_provider": r["top_provider"],
              "per_request_limits": r["per_request_limits"], "supported_parameters": r["supported_parameters"],
              "default_parameters": r["default_parameters"], "endpoints": r["endpoint_paths"]} for r in candidates],
            {"data": []}, {"data": catalog["providers"]}, endpoints,
        )
        # Preserve exact ZDR verdicts from the base catalog; the enriched pass has no ZDR payload.
        base = {r["id"]: r for r in rows}
        for row in enriched["models"]:
            row["zdr"] = base[row["id"]]["zdr"]
            row["retention_label"] = base[row["id"]]["retention_label"]
            for ep in row["endpoints"]:
                mid = row["id"]
                ep["zdr"] = any(old.get("zdr") and _norm_provider(old.get("provider_name")) == _norm_provider(ep.get("provider_name"))
                                for old in base[mid]["endpoints"])
        rows = enriched["models"]
    selected = filter_catalog(rows, f)
    return {**catalog, "models": selected, "total": len(selected), "catalog_total": len(catalog["models"]),
            "filters": f, "cached": catalog.get("cached", False)}


def get_model(model_id: str, force: bool = False) -> dict[str, Any]:
    catalog = _fetch_catalog(force=force)
    mid = (model_id or "").strip()
    if mid.startswith("openrouter:"):
        mid = mid[len("openrouter:"):]
    row = next((r for r in catalog["models"] if r["id"] == mid), None)
    if row is None:
        raise ValueError(f"OpenRouter does not list {mid}.")
    payload = _fetch_model_endpoints(mid, force=force)
    try:
        zdr_payload = api_request("/endpoints/zdr")
    except Exception:
        zdr_payload = {"data": []}
    detail = build_full_catalog([{
        "id": row["id"], "name": row["name"], "description": row["description"], "created": row["created"],
        "context_length": row["context_length"], "max_completion_tokens": row["max_completion_tokens"],
        "architecture": row["architecture"], "pricing": row["pricing_raw"], "top_provider": row["top_provider"],
        "per_request_limits": row["per_request_limits"], "supported_parameters": row["supported_parameters"],
        "default_parameters": row["default_parameters"], "endpoints": row["endpoint_paths"],
    }], zdr_payload, {"data": catalog["providers"]}, {mid: payload})["models"][0]
    detail["pinned"] = mid in pinned_models()
    return detail


def pinned_models() -> list[str]:
    from . import paths
    raw = paths.settings().get("openrouter_pinned") or []
    return [str(x) for x in raw if isinstance(x, str) and x.strip()][:100]


def set_pinned(model_id: str, pinned: bool) -> list[str]:
    from . import paths
    mid = (model_id or "").strip()
    if mid.startswith("openrouter:"):
        mid = mid[len("openrouter:"):]
    rows = pinned_models()
    rows = [x for x in rows if x != mid]
    if pinned and mid:
        rows.insert(0, mid)
    paths.save_settings(openrouter_pinned=rows[:100])
    return rows


def routing_payload() -> dict[str, Any]:
    from . import paths
    raw = paths.settings().get("openrouter_routing") or {}
    order = _values(raw.get("provider_order"))[:20]
    models = _values(raw.get("models"))[:20]
    sort = str(raw.get("sort") or "auto")
    if sort not in ("auto", "price", "latency", "throughput"):
        sort = "auto"
    collection = str(raw.get("data_collection") or "allow")
    if collection not in ("allow", "deny"):
        collection = "deny"
    return {"provider_order": list(dict.fromkeys(order)), "allow_fallbacks": bool(raw.get("allow_fallbacks", True)),
            "zdr": bool(raw.get("zdr", False)), "data_collection": collection, "sort": sort,
            "models": list(dict.fromkeys(models))}


def save_routing(value: dict[str, Any] | None) -> dict[str, Any]:
    from . import paths
    clean = routing_payload() if value is None else {
        "provider_order": _values((value or {}).get("provider_order"))[:20],
        "allow_fallbacks": bool((value or {}).get("allow_fallbacks", True)),
        "zdr": bool((value or {}).get("zdr", False)),
        "data_collection": str((value or {}).get("data_collection") or "allow"),
        "sort": str((value or {}).get("sort") or "auto"),
        "models": _values((value or {}).get("models"))[:20],
    }
    if clean["data_collection"] not in ("allow", "deny"):
        raise ValueError("Data collection must be allowed or denied.")
    if clean["sort"] not in ("auto", "price", "latency", "throughput"):
        raise ValueError("Routing sort must be automatic, price, latency or throughput.")
    clean["provider_order"] = list(dict.fromkeys(clean["provider_order"]))
    clean["models"] = list(dict.fromkeys(clean["models"]))
    paths.save_settings(openrouter_routing=clean)
    return clean


def provider_request_options() -> dict[str, Any]:
    from . import paths
    if "openrouter_routing" not in paths.settings():
        return {}
    route = routing_payload()
    provider = {k: route[k] for k in ("allow_fallbacks", "zdr", "data_collection")}
    if route["sort"] != "auto":
        provider["sort"] = route["sort"]
    if route["provider_order"]:
        provider["order"] = route["provider_order"]
    return {"provider": provider, **({"models": route["models"]} if route["models"] else {})}


def normalize_generation(payload: Any) -> dict[str, Any]:
    row = payload.get("data") if isinstance(payload, dict) and isinstance(payload.get("data"), dict) else payload
    if not isinstance(row, dict):
        return {}
    usage = row.get("usage") if isinstance(row.get("usage"), dict) else {}
    details = usage.get("completion_tokens_details") if isinstance(usage.get("completion_tokens_details"), dict) else {}
    cached = usage.get("prompt_tokens_details") if isinstance(usage.get("prompt_tokens_details"), dict) else {}
    return {
        "id": str(row.get("id") or ""), "model": str(row.get("model") or ""),
        "provider": str(row.get("provider_name") or row.get("provider") or ""),
        "created_at": row.get("created_at") or row.get("created"), "cost": _number(row.get("total_cost") if row.get("total_cost") is not None else row.get("cost")),
        "latency": (_number(row.get("latency")) / 1000.0 if _number(row.get("latency")) is not None else None),
        "generation_time": (_number(row.get("generation_time")) / 1000.0 if _number(row.get("generation_time")) is not None else None),
        "finish_reason": str(row.get("finish_reason") or ""),
        "total_tokens": int(row.get("tokens_prompt") or 0) + int(row.get("tokens_completion") or 0),
        "prompt_tokens": int(row.get("tokens_prompt") or usage.get("prompt_tokens") or 0),
        "completion_tokens": int(row.get("tokens_completion") or usage.get("completion_tokens") or 0),
        "reasoning_tokens": int(row.get("native_tokens_reasoning") or details.get("reasoning_tokens") or 0),
        "cached_tokens": int(row.get("native_tokens_cached") or cached.get("cached_tokens") or 0),
        "image_tokens": int(row.get("native_tokens_completion_images") or 0),
        "cache_discount": _number(row.get("cache_discount")),
        "upstream_cost": _number(row.get("upstream_inference_cost")), "raw": row,
    }


def recent_generations() -> list[dict[str, Any]]:
    from . import paths
    rows = paths.settings().get("openrouter_generations") or []
    return [r for r in rows if isinstance(r, dict) and r.get("id")][:_GENERATION_LIMIT]


def remember_generation(row: dict[str, Any]) -> dict[str, Any]:
    from . import paths
    clean = {k: v for k, v in (row or {}).items() if k != "raw"}
    if not clean.get("id"):
        return clean
    rows = [r for r in recent_generations() if r.get("id") != clean["id"]]
    rows.insert(0, clean)
    paths.save_settings(openrouter_generations=rows[:_GENERATION_LIMIT])
    return clean


def get_generation(generation_id: str, force: bool = True) -> dict[str, Any]:
    gid = (generation_id or "").strip()
    if not gid or len(gid) > 128 or not re.fullmatch(r"gen-[0-9A-Za-z-]+", gid):
        raise ValueError("A valid OpenRouter generation id is required.")
    payload = None
    for attempt in range(6):
        try:
            payload = api_request("/generation?" + urllib.parse.urlencode({"id": gid}), timeout=20)
            break
        except urllib.error.HTTPError as exc:
            if exc.code != 404 or attempt == 5:
                raise
            time.sleep(1.0 * (attempt + 1))
    row = normalize_generation(payload)
    if not row.get("id"):
        raise ValueError("OpenRouter returned no generation receipt.")
    return remember_generation(row)


def queue_generation(generation_id: str) -> None:
    """Fill the recent receipt asynchronously; OpenRouter can publish metadata after the stream."""
    gid = str(generation_id or "").strip()
    if not gid:
        return
    def fetch():
        try:
            get_generation(gid)
        except Exception:
            pass
    threading.Thread(target=fetch, name="or-generation-receipt", daemon=True).start()


def embedding_models() -> list[dict[str, Any]]:
    try:
        payload = api_request(_EMBEDDINGS_MODELS)
        rows = _items_of(payload)
        if rows:
            return rows
    except Exception:
        pass
    return [r for r in _fetch_catalog()["models"] if r.get("kind") == "embeddings"]


def embed(model: str, inputs: list[str], dimensions: int | None = None) -> dict[str, Any]:
    if not str(model or "").strip():
        raise ValueError("Choose an embedding model.")
    values = [str(x) for x in inputs]
    if not values or any(not x.strip() for x in values):
        raise ValueError("Embedding input must contain non-empty text.")
    body: dict[str, Any] = {"model": model, "input": values, "encoding_format": "float"}
    if dimensions is not None:
        dim = int(dimensions)
        if dim <= 0:
            raise ValueError("Embedding dimensions must be positive.")
        body["dimensions"] = dim
    route = provider_request_options()
    if route.get("provider"):
        body["provider"] = route["provider"]
    payload = api_request("/embeddings", method="POST", body=body, timeout=60)
    data = payload.get("data") if isinstance(payload, dict) else None
    if not isinstance(data, list) or len(data) != len(values):
        raise ValueError("OpenRouter returned an incomplete embedding batch.")
    vectors = []
    for row in data:
        vec = row.get("embedding") if isinstance(row, dict) else None
        if not isinstance(vec, list) or not vec:
            raise ValueError("OpenRouter returned an invalid embedding vector.")
        vectors.append([float(x) for x in vec])
    usage = payload.get("usage") if isinstance(payload, dict) and isinstance(payload.get("usage"), dict) else {}
    return {"model": model, "embeddings": vectors, "dimensions": len(vectors[0]),
            "usage": {"prompt_tokens": int(usage.get("prompt_tokens") or 0),
                      "total_tokens": int(usage.get("total_tokens") or 0)}}


def lookup_model(model_id: str) -> dict[str, Any] | None:
    """Return model metadata, lazily reading OpenRouter's catalog on a typed-id miss.

    The catalog request is stdlib-only and cached for ten minutes, so the idle host stays light.
    A catalog outage leaves the model usable with unknown capabilities rather than refusing it.
    """
    global _ALL_MODELS_AT
    mid = (model_id or "").strip()
    if mid.startswith("openrouter:"):
        mid = mid[len("openrouter:"):].strip()
    if not mid:
        return None
    with _LOCK:
        row = _MODEL_META.get(mid)
        if row:
            return dict(row)
        if time.time() - _ALL_MODELS_AT < CACHE_TTL and _ALL_MODELS:
            return None
    with _FETCH_LOCK:
        with _LOCK:
            row = _MODEL_META.get(mid)
            if row:
                return dict(row)
            if time.time() - _ALL_MODELS_AT < CACHE_TTL and _ALL_MODELS:
                return None
        try:
            payload = _fetch_json(f"{OR_API}/models?output_modalities=all", _active_key())
        except Exception:
            return None
        rows = {str(m.get("id") or ""): normalize_model(m) for m in _items_of(payload) if m.get("id")}
        with _LOCK:
            _ALL_MODELS.clear()
            _ALL_MODELS.update(rows)
            _ALL_MODELS_AT = time.time()
            _MODEL_META.update(rows)
            row = _MODEL_META.get(mid)
            return dict(row) if row else None


def get_free_models(force: bool = False) -> dict[str, Any]:
    """Compatibility view of the full explorer: every free chat model plus explicit pins."""
    key_hash = _key_hash(_active_key())
    with _LOCK:
        cached = _CACHE["data"]
        if not force and cached and _CACHE["key_hash"] == key_hash and time.time() - float(_CACHE["fetched_at"]) < CACHE_TTL:
            return {**cached, "cached": True}
    catalog = get_catalog(force=force or cached is None or _CACHE["key_hash"] != key_hash
                          or time.time() - float(_CACHE["fetched_at"]) >= CACHE_TTL)
    pins = set(pinned_models())
    free_rows = [r for r in catalog["models"] if r["free"]]
    rows = [r for r in catalog["models"] if (r["free"] and r["kind"] == "chat") or (r["id"] in pins and r["can_chat"])]
    models = [{
        "id": r["id"], "load_id": r["load_id"], "name": r["name"], "context_length": r["context_length"],
        "context_label": format_context(r["context_length"]), "input_modalities": r["input_modalities"],
        "is_vlm": r["is_vlm"], "is_router": r["id"] == "openrouter/free", "providers": r["provider_details"],
        "zdr": r["zdr"], "retention_label": r["retention_label"], "policy_url": r["policy_url"],
        "free": r["free"], "pinned": r["id"] in pins, "kind": r["kind"],
    } for r in rows]
    other = [r for r in free_rows if r["kind"] != "chat"]
    counts: dict[str, int] = {}
    for row in other:
        counts[row["kind"]] = counts.get(row["kind"], 0) + 1
    total_free = len(free_rows)
    summary = f"{len(other)} other free model{'s' if len(other) != 1 else ''} not shown here" if other else ""
    if counts:
        summary += " (" + ", ".join(f"{n} {k}" for k, n in sorted(counts.items())) + ")."
    result = {
        "models": models, "chat_count": len(models), "other_free_count": len(other),
        "other_free_by_kind": counts, "other_free_summary": summary, "total_free": total_free,
        "quota_note": QUOTA_NOTE, "zdr_docs_url": ZDR_DOCS_URL, "provider_logging_url": PROVIDER_LOGGING_URL,
        "fetched_at": catalog["fetched_at"], "cached": catalog.get("cached", False),
    }
    with _LOCK:
        _CACHE.update(key_hash=_key_hash(_active_key()), fetched_at=catalog["fetched_at"], data=result)
    return result


def api_fyi() -> dict[str, Any]:
    """Verified step-by-step setup guide for OpenRouter API keys (no key material)."""
    return {
        "title": "OpenRouter API key",
        "intro": (
            "An OpenRouter key lets Bistro load hosted models—including free models—directly in the BISTRO tab. "
            "Your key stays on this computer and is never sent to the page."
        ),
        "steps": [
            {
                "title": "Create or sign in to an OpenRouter account",
                "body": "Visit openrouter.ai and sign in. No credit card is required to use free models.",
                "link_label": "openrouter.ai",
                "link_url": SIGN_UP_URL,
            },
            {
                "title": "Fastest way: Sign In with OpenRouter",
                "body": (
                    "Press Sign In with OpenRouter in this popover. Your browser opens OpenRouter's "
                    "authorization page and sends a scoped API key back to Bistro automatically."
                ),
            },
            {
                "title": "Or create a key manually on openrouter.ai/keys",
                "body": (
                    "Open the API keys page, choose Create Key, give it a name (and an optional credit limit), "
                    "then copy the generated sk-or-v1-… key immediately—it is shown only once."
                ),
                "link_label": "openrouter.ai/keys",
                "link_url": API_KEYS_URL,
            },
            {
                "title": "Paste the key into Bistro",
                "body": (
                    "Paste the sk-or-v1-… key into the password box in this popover and press Enter. "
                    "Once Bistro verifies the key, Free Models appears here."
                ),
            },
        ],
        "quota_note": QUOTA_NOTE,
        "docs_url": LIMITS_DOCS_URL,
    }


def is_active() -> bool:
    """True only when the live inference subject is an OpenRouter model."""
    try:
        from .workspace import runtime_state
        live = runtime_state()
    except Exception:
        return False
    repo = str(live.get("repo") or "")
    runtime = str(live.get("runtime") or live.get("backend") or "")
    return repo.startswith("openrouter:") or "openrouter" in runtime.lower()


def quota_text(state: dict[str, Any] | None = None, *, active: bool | None = None) -> str:
    """Human-readable daily free-request readout; empty unless signed in and active."""
    st = state or {}
    remaining = st.get("free_remaining")
    if st.get("free_remaining") is None and isinstance(st.get("daily"), dict):
        remaining = st["daily"].get("remaining")
    if not st.get("valid") or st.get("quota_error") or not (is_active() if active is None else active) or remaining is None:
        return ""
    try:
        left = max(0, int(remaining))
    except (TypeError, ValueError):
        return ""
    used, limit = st.get("free_used"), st.get("free_limit")
    if used is None and isinstance(st.get("daily"), dict):
        used = st["daily"].get("used")
    if limit is None and isinstance(st.get("daily"), dict):
        limit = st["daily"].get("limit")
    suffix = f" · {int(used):,} / {int(limit):,} used" if used is not None and limit is not None else ""
    return f"{left:,} free request{'s' if left != 1 else ''} left today{suffix}"


def status_payload(force: bool = False) -> dict[str, Any]:
    """Public OpenRouter connection/quota status for the popover (never includes the key itself)."""
    from . import account
    has_key = account.has_key("openrouter")
    if not has_key:
        return {"has_key": False, "valid": False, "label": "", "usage": None, "limit": None, "remaining": None,
                "free_tier": None, "free_used": None, "free_limit": None, "free_remaining": None,
                "daily": None, "active": False, "quota_text": "", "quota_error": "", "error": "", "checked": 0.0}
    st = account.openrouter_status(force=force)
    valid = bool(st.get("ok") and not st.get("error"))
    daily = {"used": st.get("free_used"), "limit": st.get("free_limit"), "remaining": st.get("free_remaining")}
    payload = {
        "has_key": True,
        "valid": valid,
        "label": str(st.get("label") or ""),
        "usage": st.get("usage"),
        "usage_daily": st.get("usage_daily"),
        "usage_weekly": st.get("usage_weekly"),
        "usage_monthly": st.get("usage_monthly"),
        "rate_limit": st.get("rate_limit"),
        "rate_limit_note": RATE_LIMIT_NOTE,
        "budgets": st.get("budgets") or [],
        "limit": st.get("limit"),
        "remaining": st.get("remaining"),
        "free_tier": st.get("free"),
        "free_used": st.get("free_used"),
        "free_limit": st.get("free_limit"),
        "free_remaining": st.get("free_remaining"),
        "daily": daily,
        "active": is_active(),
        "quota_error": str(st.get("quota_error") or ""),
        "error": str(st.get("error") or ""),
        "checked": st.get("checked", 0.0),
    }
    payload["quota_text"] = quota_text(payload)
    return payload


def _api_status(q, body):
    force = str((q.get("refresh") or [""])[0]).lower() in ("1", "true", "yes") or bool((body or {}).get("refresh"))
    payload = status_payload(force=force)
    try:
        from . import progress
        progress.publish("openrouter", payload)
    except Exception:
        pass
    return payload


def _api_fyi(q, body):
    return api_fyi()


def _api_free(q, body):
    from . import account
    if not account.openrouter_valid():
        raise ValueError("Sign in to OpenRouter with a valid API key first.")
    force = str((q.get("refresh") or [""])[0]).lower() in ("1", "true", "yes") or bool((body or {}).get("refresh"))
    return get_free_models(force=force)


def _query_filters(q: dict, body: dict | None = None) -> dict:
    src = {**(body or {}), **{k: (v[-1] if isinstance(v, list) and v else v) for k, v in q.items()}}
    keys = ("query", "free", "kind", "input_modalities", "output_modalities", "min_context",
            "max_prompt_price", "max_completion_price", "supported_parameters", "provider", "zdr",
            "min_uptime", "min_throughput", "sort")
    return {k: src[k] for k in keys if k in src and src[k] not in (None, "")}


def _api_catalog(q, body):
    from . import account
    if not account.openrouter_valid():
        raise ValueError("Sign in to OpenRouter with a valid API key first.")
    force = str((q.get("refresh") or [""])[0]).lower() in ("1", "true", "yes") or bool((body or {}).get("refresh"))
    return get_catalog(force=force, filters=_query_filters(q, body))


def _api_model(q, body):
    from . import account
    if not account.openrouter_valid():
        raise ValueError("Sign in to OpenRouter with a valid API key first.")
    mid = str((q.get("id") or (body or {}).get("id") or "")[-1] if isinstance(q.get("id"), list) else (q.get("id") or (body or {}).get("id") or ""))
    force = str((q.get("refresh") or [""])[0]).lower() in ("1", "true", "yes")
    return get_model(mid, force=force)


def _api_pin(q, body):
    if not isinstance(body, dict) or not str(body.get("id") or "").strip():
        raise ValueError("A model id is required to change a Free Models pin.")
    return {"pinned": set_pinned(str(body.get("id") or ""), bool(body.get("pinned")))}


def _api_routing(q, body):
    save = (q.get("save") or [""])[0] in ("1", "true") or bool(body)
    if save:
        if not isinstance(body, dict):
            raise ValueError("Routing preferences must be submitted as settings.")
        return save_routing(body)
    return routing_payload()


def _api_generation(q, body):
    gid = (q.get("id") or (body or {}).get("id") or "")
    if isinstance(gid, list):
        gid = gid[-1] if gid else ""
    return get_generation(str(gid))


def _api_generations(q, body):
    return {"generations": recent_generations()}


def _api_embedding_models(q, body):
    return {"models": embedding_models()}


def _api_embeddings(q, body):
    value = body or {}
    return embed(str(value.get("model") or ""), list(value.get("input") or []),
                 int(value["dimensions"]) if value.get("dimensions") not in (None, "") else None)


ROUTES = {
    "/api/openrouter/status": _api_status,
    "/api/openrouter/key": _api_status,
    "/api/openrouter/fyi": _api_fyi,
    "/api/openrouter/free": _api_free,
    "/api/openrouter/catalog": _api_catalog,
    "/api/openrouter/model": _api_model,
    "/api/openrouter/pin": _api_pin,
    "/api/openrouter/routing": _api_routing,
    "/api/openrouter/generation": _api_generation,
    "/api/openrouter/generations": _api_generations,
    "/api/openrouter/embeddings/models": _api_embedding_models,
    "/api/openrouter/embeddings": _api_embeddings,
}


def install_routes(server_mod) -> None:
    server_mod.ROUTES.update(ROUTES)
    server_mod.PAGE_ONLY.update({path: ROUTES[path] for path in (
        "/api/openrouter/pin", "/api/openrouter/routing", "/api/openrouter/embeddings",
    )})
    server_mod.LONG_ROUTES.update({"/api/openrouter/catalog", "/api/openrouter/model"})
