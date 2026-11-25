"""OpenRouter free chat model catalog, caching, retention lookup and API setup guide.

Server-side only: keys come from the environment or credential store through `bistro_local.account`
and never reach the browser. Pure parsers (`build_catalog`, `is_free_model`, `is_loadable_chat_model`)
accept decoded API JSON so unit tests run offline against saved fixtures.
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
_MAX_WORKERS = 6

QUOTA_NOTE = (
    "Free models allow up to 20 requests/min and 50 requests/day on new accounts. "
    "Adding $10 or more in credit permanently raises the daily limit to 1,000 requests/day, "
    "even after that credit is spent."
)

_LOCK = threading.RLock()
_CACHE: dict[str, Any] = {"key_hash": "", "fetched_at": 0.0, "data": None}
_MODEL_META: dict[str, dict[str, Any]] = {}

_FREE_SUFFIX_RE = re.compile(r"\s*\(free\)\s*$", re.IGNORECASE)
_CHAT_ENDPOINT = "/api/v1/chat/completions"
REMOTE_PROVIDERS = ("openrouter", "openai", "anthropic", "ollama")
_REMOTE_RE = re.compile(rf"^({'|'.join(REMOTE_PROVIDERS)}):(.+)$")


def parse_remote(repo: str) -> tuple[str, str] | None:
    """Parse `provider:model` without importing heavy runtime/torch modules."""
    m = _REMOTE_RE.match((repo or "").strip())
    return (m.group(1), m.group(2).strip()) if m else None


def _active_key() -> str:
    key = (os.environ.get("OPENROUTER_API_KEY") or "").strip()
    if key:
        return key
    try:
        from . import account
        return (account.secret_get("openrouter") or "").strip()
    except Exception:
        return ""


def _key_hash(key: str) -> str:
    return hashlib.sha256(key.encode("utf-8")).hexdigest()[:16] if key else ""


def invalidate_cache() -> None:
    with _LOCK:
        _CACHE.update(key_hash="", fetched_at=0.0, data=None)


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


def _fetch_json(url: str, key: str = "", timeout: float = _HTTP_TIMEOUT) -> Any:
    headers = {
        "Accept": "application/json",
        "User-Agent": "SLM-Bistro",
        "X-Title": "SLM Bistro",
    }
    if key:
        headers["Authorization"] = f"Bearer {key}"
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8", "replace"))


def _fetch_endpoints_for(model_ids: list[str], key: str) -> dict[str, Any]:
    targets = [mid for mid in model_ids if mid and mid != "openrouter/free"]
    if not targets:
        return {}

    def one(mid: str) -> tuple[str, Any]:
        # Keep the slash between author/slug intact while encoding special characters (e.g. `:free`).
        quoted = "/".join(urllib.parse.quote(part, safe="") for part in mid.split("/"))
        url = f"{OR_API}/models/{quoted}/endpoints"
        try:
            return mid, _fetch_json(url, key=key, timeout=_HTTP_TIMEOUT)
        except Exception:
            return mid, None

    out: dict[str, Any] = {}
    with ThreadPoolExecutor(max_workers=min(_MAX_WORKERS, len(targets)), thread_name_prefix="or-ep") as pool:
        for mid, payload in pool.map(one, targets):
            if payload is not None:
                out[mid] = payload
    return out


def _index_meta(catalog: dict[str, Any]) -> None:
    with _LOCK:
        for row in catalog.get("models") or []:
            mid = str(row.get("id") or "")
            if mid:
                _MODEL_META[mid] = dict(row)


def lookup_model(model_id: str) -> dict[str, Any] | None:
    """Return cached catalog metadata for an OpenRouter model id (without the `openrouter:` prefix)."""
    mid = (model_id or "").strip()
    if mid.startswith("openrouter:"):
        mid = mid[len("openrouter:"):].strip()
    with _LOCK:
        row = _MODEL_META.get(mid)
        return dict(row) if row else None


def get_free_models(force: bool = False) -> dict[str, Any]:
    """Fetch and cache the free OpenRouter chat catalog (~10 min TTL; refreshed when expired or forced)."""
    key = _active_key()
    kh = _key_hash(key)
    now = time.time()
    with _LOCK:
        cached = _CACHE["data"]
        if (
            not force
            and cached is not None
            and _CACHE["key_hash"] == kh
            and (now - float(_CACHE["fetched_at"])) < CACHE_TTL
        ):
            return {**cached, "cached": True}

    with ThreadPoolExecutor(max_workers=3, thread_name_prefix="or-cat") as pool:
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

    free_chat_ids = [
        str(m.get("id") or "").strip()
        for m in _items_of(models_payload)
        if is_free_model(m) and is_loadable_chat_model(m)
    ]
    endpoints_by_id = _fetch_endpoints_for(free_chat_ids, key)
    catalog = build_catalog(
        models_payload,
        zdr_payload,
        providers_payload,
        endpoints_by_id,
        fetched_at=time.time(),
    )
    _index_meta(catalog)
    with _LOCK:
        _CACHE.update(key_hash=kh, fetched_at=catalog["fetched_at"], data=catalog)
    return {**catalog, "cached": False}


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


def status_payload(force: bool = False) -> dict[str, Any]:
    """Public OpenRouter connection status for the popover (never includes the key itself)."""
    from . import account
    has_key = account.has_key("openrouter")
    if not has_key:
        return {"has_key": False, "valid": False, "label": "", "usage": None, "limit": None, "remaining": None, "error": ""}
    st = account.openrouter_status(force=force)
    valid = bool(st.get("ok") and not st.get("error"))
    return {
        "has_key": True,
        "valid": valid,
        "label": str(st.get("label") or ""),
        "usage": st.get("usage"),
        "limit": st.get("limit"),
        "remaining": st.get("remaining"),
        "free_tier": st.get("free"),
        "error": str(st.get("error") or ""),
    }


def _api_status(q, body):
    force = str((q.get("refresh") or [""])[0]).lower() in ("1", "true", "yes") or bool((body or {}).get("refresh"))
    return status_payload(force=force)


def _api_fyi(q, body):
    return api_fyi()


def _api_free(q, body):
    from . import account
    if not account.openrouter_valid():
        raise ValueError("Sign in to OpenRouter with a valid API key first.")
    force = str((q.get("refresh") or [""])[0]).lower() in ("1", "true", "yes") or bool((body or {}).get("refresh"))
    return get_free_models(force=force)


ROUTES = {
    "/api/openrouter/status": _api_status,
    "/api/openrouter/fyi": _api_fyi,
    "/api/openrouter/free": _api_free,
}


def install_routes(server_mod) -> None:
    server_mod.ROUTES.update(ROUTES)
