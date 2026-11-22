"""Web search and public page fetch tools (ported from oMLX ``websearch.py``, Apache-2.0).

Zero paid keys required:
- Default search provider uses ``ddgs`` when installed, or falls back directly
  to DuckDuckGo's HTML endpoint over ``httpx`` + stdlib ``html.parser``.
- Optional user-supplied Brave Search API key or SearXNG instance URL is honored
  when configured in settings.
- ``fetch_url`` enforces a strict SSRF guard (blocks loopback, RFC1918,
  link-local 169.254.169.254, IPv6 ULA, IPv4-mapped non-global IPs) on every
  manual redirect hop (max 3), caps downloads at 2 MB / 20s, and converts HTML
  to clean Markdown (using ``markitdown`` if installed, else a stdlib HTML-to-
  Markdown converter).

Host-safe: no torch/mlx/transformers/scipy imports.
"""
from __future__ import annotations

import html
import ipaddress
import re
import socket
import urllib.parse
from html.parser import HTMLParser
from typing import Any

import httpx

DEFAULT_MAX_RESULTS = 3
MAX_RESULTS_CAP = 10
MAX_QUERY_CHARS = 300
MAX_URL_CHARS = 2048
MAX_TITLE_CHARS = 160
MAX_SNIPPET_CHARS = 500
HTTP_TIMEOUT_SECONDS = 20.0
MAX_RESPONSE_BYTES = 2 * 1024 * 1024
MAX_REDIRECTS = 3
DEFAULT_FETCH_CONTENT_CHARS = 20_000

_FETCHABLE_CONTENT_TYPES = {
    "text/html",
    "application/xhtml+xml",
    "text/plain",
    "text/markdown",
    "application/json",
    "application/xml",
    "text/xml",
}
_HTML_CONTENT_TYPES = {"", "text/html", "application/xhtml+xml"}
_REDIRECT_STATUSES = {301, 302, 303, 307, 308}
_USER_AGENT = "Mozilla/5.0 (compatible; SLMBistro/2.1; +local)"


class WebToolError(Exception):
    def __init__(self, code: str, message: str, needs_user_action: bool = False):
        super().__init__(message)
        self.code = code
        self.needs_user_action = needs_user_action


def failure_payload(code: str, message: str, needs_user_action: bool = False) -> dict[str, Any]:
    return {
        "ok": False,
        "error": {
            "code": code,
            "message": message,
            "user_action_required": needs_user_action,
        },
    }


def _error_from_status(status: int, source: str) -> WebToolError:
    if status == 401:
        return WebToolError("invalid_authentication", f"{source} rejected the credential (HTTP 401).", True)
    if status == 402:
        return WebToolError("insufficient_funds", f"{source} reported insufficient credits (HTTP 402).", True)
    if status == 403:
        return WebToolError("plan_access", f"{source} denied access (HTTP 403).", True)
    if status == 429:
        return WebToolError("rate_limited", f"{source} rate limited the request (HTTP 429).")
    if status >= 500:
        return WebToolError("provider_unavailable", f"{source} is unavailable (HTTP {status}).")
    return WebToolError("request_failed", f"{source} returned HTTP {status}.")


def sanitize_result(title: Any, url: Any, snippet: Any) -> dict[str, str] | None:
    """Normalize one raw search row; reject non-http(s) or credential-bearing URLs."""
    if not isinstance(url, str):
        return None
    url = url.strip()
    if not url or len(url) > MAX_URL_CHARS:
        return None
    try:
        parts = urllib.parse.urlsplit(url)
    except ValueError:
        return None
    if parts.scheme not in ("http", "https") or not parts.hostname:
        return None
    if parts.username or parts.password:
        return None
    clean_title = re.sub(r"\s+", " ", str(title or "")).strip()[:MAX_TITLE_CHARS] or parts.hostname
    clean_snippet = re.sub(r"\s+", " ", str(snippet or "")).strip()[:MAX_SNIPPET_CHARS]
    return {"title": clean_title, "url": url, "snippet": clean_snippet}


# ── SSRF protection ───────────────────────────────────────────────────────────────────────────────────────────────

def _resolve_host(host: str) -> list[str]:
    infos = socket.getaddrinfo(host, None, type=socket.SOCK_STREAM)
    return [info[4][0] for info in infos]


def assert_public_host(host: str, resolver=_resolve_host) -> None:
    """Refuse hosts resolving to loopback, RFC1918, link-local, ULA, or non-global IPs."""
    try:
        addresses = resolver(host)
    except (socket.gaierror, OSError) as exc:
        raise WebToolError("request_failed", f"Could not resolve host {host!r}.") from exc
    if not addresses:
        raise WebToolError("request_failed", f"Could not resolve host {host!r}.")
    for raw in addresses:
        try:
            ip = ipaddress.ip_address(raw.split("%", 1)[0])
        except ValueError as exc:
            raise WebToolError("request_failed", f"Could not resolve host {host!r}.") from exc
        mapped = getattr(ip, "ipv4_mapped", None)
        if mapped is not None:
            ip = mapped
        if not ip.is_global:
            raise WebToolError(
                "invalid_arguments",
                "Fetching private or local network addresses is not allowed.",
            )


def _validate_fetch_url(url: str) -> urllib.parse.SplitResult:
    candidate = (url or "").strip()
    if not candidate or len(candidate) > MAX_URL_CHARS:
        raise WebToolError("invalid_arguments", f"fetch_url needs an http(s) URL up to {MAX_URL_CHARS} characters.")
    try:
        parts = urllib.parse.urlsplit(candidate)
    except ValueError as exc:
        raise WebToolError("invalid_arguments", "fetch_url could not parse the URL.") from exc
    if parts.scheme not in ("http", "https"):
        raise WebToolError("invalid_arguments", "Only http and https URLs can be fetched.")
    if not parts.hostname:
        raise WebToolError("invalid_arguments", "The URL has no host.")
    if parts.username or parts.password:
        raise WebToolError("invalid_arguments", "URLs with embedded credentials are not allowed.")
    return parts


# ── HTML to Markdown converter (stdlib fallback + optional markitdown) ────────────────────────────────────────────

class _HTMLToMarkdown(HTMLParser):
    _SKIP = frozenset({"script", "style", "noscript", "svg", "iframe", "template", "head"})
    _BLOCK = frozenset({"p", "div", "section", "article", "main", "header", "footer", "blockquote", "tr", "hr"})

    def __init__(self, base_url: str = ""):
        super().__init__(convert_charrefs=True)
        self.base_url = base_url
        self._skip_depth = 0
        self._pre = False
        self._link_href: str | None = None
        self._link_buf: list[str] = []
        self._out: list[str] = []

    def _emit(self, text: str) -> None:
        if self._link_href is not None:
            self._link_buf.append(text)
        else:
            self._out.append(text)

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        t = tag.lower()
        if t in self._SKIP:
            self._skip_depth += 1
            return
        if self._skip_depth:
            return
        attr_map = dict(attrs)
        if t in ("h1", "h2", "h3", "h4", "h5", "h6"):
            self._emit(f"\n\n{'#' * int(t[1])} ")
        elif t == "br":
            self._emit("\n")
        elif t == "li":
            self._emit("\n- ")
        elif t == "pre":
            self._pre = True
            self._emit("\n\n```\n")
        elif t == "code" and not self._pre:
            self._emit("`")
        elif t == "a":
            href = (attr_map.get("href") or "").strip()
            if href and not href.startswith(("#", "javascript:", "mailto:")):
                self._link_href = urllib.parse.urljoin(self.base_url, href) if self.base_url else href
                self._link_buf = []
        elif t in ("td", "th"):
            self._emit(" | ")
        elif t in self._BLOCK:
            self._emit("\n\n")

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if t in self._SKIP:
            self._skip_depth = max(0, self._skip_depth - 1)
            return
        if self._skip_depth:
            return
        if t == "pre":
            self._pre = False
            self._emit("\n```\n\n")
        elif t == "code" and not self._pre:
            self._emit("`")
        elif t == "a" and self._link_href is not None:
            label = re.sub(r"\s+", " ", "".join(self._link_buf)).strip()
            href = self._link_href
            self._link_href = None
            self._link_buf = []
            if label and href != label:
                self._out.append(f"[{label}]({href})")
            elif label:
                self._out.append(label)
        elif t in ("h1", "h2", "h3", "h4", "h5", "h6", "p", "tr"):
            self._emit("\n")

    def handle_data(self, data: str) -> None:
        if self._skip_depth:
            return
        if self._pre:
            self._emit(data)
        else:
            collapsed = re.sub(r"[ \t\r\n]+", " ", data)
            if collapsed:
                self._emit(collapsed)

    def markdown(self) -> str:
        raw = "".join(self._out)
        lines = [line.rstrip() for line in raw.splitlines()]
        cleaned = re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()
        return cleaned


def html_to_markdown(body: bytes, url: str = "") -> str:
    try:
        import io
        from markitdown import MarkItDown  # type: ignore
        res = MarkItDown().convert_stream(io.BytesIO(body), file_extension=".html")
        text = getattr(res, "text_content", "") or ""
        if text.strip():
            return text.strip()
    except Exception:
        pass
    text = body.decode("utf-8", errors="replace")
    parser = _HTMLToMarkdown(base_url=url)
    parser.feed(text)
    parser.close()
    return parser.markdown()


# ── DuckDuckGo HTML fallback parser (zero extra dependencies) ─────────────────────────────────────────────────────

class _DDGHtmlParser(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.rows: list[dict[str, str]] = []
        self._cur: dict[str, str] | None = None
        self._in_title = False
        self._in_snippet = False
        self._buf: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attr_map = dict(attrs)
        cls = (attr_map.get("class") or "").split()
        if tag == "a" and "result__a" in cls:
            href = attr_map.get("href") or ""
            # Unwrap DDG redirect links (/l/?uddg=...)
            if "uddg=" in href:
                qs = urllib.parse.parse_qs(urllib.parse.urlsplit(href).query)
                if qs.get("uddg"):
                    href = qs["uddg"][0]
            self._cur = {"title": "", "url": href, "snippet": ""}
            self._in_title = True
            self._buf = []
        elif tag in ("a", "div", "span") and "result__snippet" in cls and self._cur is not None:
            self._in_snippet = True
            self._buf = []

    def handle_endtag(self, tag: str) -> None:
        if self._in_title and tag == "a":
            self._in_title = False
            if self._cur is not None:
                self._cur["title"] = "".join(self._buf).strip()
                self.rows.append(self._cur)
            self._buf = []
        elif self._in_snippet and tag in ("a", "div", "span"):
            self._in_snippet = False
            if self._cur is not None:
                self._cur["snippet"] = "".join(self._buf).strip()
            self._buf = []

    def handle_data(self, data: str) -> None:
        if self._in_title or self._in_snippet:
            self._buf.append(data)


def _search_ddgs_pkg(query: str, max_results: int) -> list[dict[str, Any]] | None:
    try:
        from ddgs import DDGS  # type: ignore
    except ImportError:
        return None
    try:
        with DDGS(timeout=int(HTTP_TIMEOUT_SECONDS)) as client:
            raw = client.text(query, max_results=max_results, backend="auto")
    except Exception as exc:
        if "No results found" in str(exc):
            return []
        raise WebToolError("provider_unavailable", f"DuckDuckGo search failed: {exc}") from exc
    return [
        {"title": r.get("title"), "url": r.get("href"), "snippet": r.get("body")}
        for r in (raw or [])
        if isinstance(r, dict)
    ]


def _search_ddg_html(
    query: str,
    max_results: int,
    transport: httpx.BaseTransport | None = None,
) -> list[dict[str, Any]]:
    with httpx.Client(
        timeout=HTTP_TIMEOUT_SECONDS,
        transport=transport,
        follow_redirects=True,
        headers={"User-Agent": _USER_AGENT, "Accept-Language": "en-US,en;q=0.9"},
    ) as client:
        resp = client.post("https://html.duckduckgo.com/html/", data={"q": query})
    if resp.status_code not in (200, 202):
        raise _error_from_status(resp.status_code, "DuckDuckGo")
    parser = _DDGHtmlParser()
    parser.feed(resp.text)
    parser.close()
    return parser.rows[:max_results]


def _search_brave(
    query: str,
    max_results: int,
    api_key: str,
    transport: httpx.BaseTransport | None = None,
) -> list[dict[str, Any]]:
    if not api_key:
        raise WebToolError("missing_api_key", "No Brave Search API key configured.", True)
    with httpx.Client(timeout=HTTP_TIMEOUT_SECONDS, transport=transport) as client:
        resp = client.get(
            "https://api.search.brave.com/res/v1/web/search",
            params={"q": query, "count": max_results},
            headers={"X-Subscription-Token": api_key, "Accept": "application/json"},
        )
    if resp.status_code != 200:
        raise _error_from_status(resp.status_code, "Brave Search")
    data = resp.json()
    rows = ((data.get("web") or {}).get("results") or []) if isinstance(data, dict) else []
    return [
        {"title": r.get("title"), "url": r.get("url"), "snippet": r.get("description")}
        for r in rows if isinstance(r, dict)
    ]


def _search_searxng(
    query: str,
    max_results: int,
    base_url: str,
    transport: httpx.BaseTransport | None = None,
) -> list[dict[str, Any]]:
    base = (base_url or "").strip().rstrip("/")
    if not base:
        raise WebToolError("missing_api_key", "No SearXNG base URL configured.", True)
    with httpx.Client(timeout=HTTP_TIMEOUT_SECONDS, transport=transport) as client:
        resp = client.get(
            f"{base}/search",
            params={"q": query, "format": "json"},
            headers={"Accept": "application/json"},
        )
    if resp.status_code != 200:
        raise _error_from_status(resp.status_code, "SearXNG")
    data = resp.json()
    rows = (data.get("results") or []) if isinstance(data, dict) else []
    return [
        {"title": r.get("title"), "url": r.get("url"), "snippet": r.get("content")}
        for r in rows if isinstance(r, dict)
    ]


def _web_config() -> dict[str, Any]:
    try:
        from .. import paths
        cfg = paths.settings().get("web_search") or {}
        return cfg if isinstance(cfg, dict) else {}
    except Exception:
        return {}


def run_web_search(
    query: str,
    max_results: int = DEFAULT_MAX_RESULTS,
    *,
    provider: str | None = None,
    api_key: str = "",
    searxng_url: str = "",
    transport: httpx.BaseTransport | None = None,
) -> dict[str, Any]:
    """Run live web search with zero-config default (no paid keys required)."""
    q = (query or "").strip()
    if not q:
        return failure_payload("invalid_arguments", "web_search requires a non-empty query.")
    if len(q) > MAX_QUERY_CHARS:
        q = q[:MAX_QUERY_CHARS]
    n = max(1, min(int(max_results or DEFAULT_MAX_RESULTS), MAX_RESULTS_CAP))

    cfg = _web_config()
    chosen = (provider or cfg.get("provider") or "auto").strip().lower()
    brave_key = (api_key or cfg.get("brave_api_key") or "").strip()
    sx_url = (searxng_url or cfg.get("searxng_url") or "").strip()

    try:
        if chosen == "brave" or (chosen == "auto" and brave_key):
            raw = _search_brave(q, n, brave_key, transport=transport)
            used = "brave"
        elif chosen == "searxng" or (chosen == "auto" and sx_url):
            raw = _search_searxng(q, n, sx_url, transport=transport)
            used = "searxng"
        else:
            raw = None if transport is not None else _search_ddgs_pkg(q, n)
            if raw is not None:
                used = "ddgs"
            else:
                raw = _search_ddg_html(q, n, transport=transport)
                used = "duckduckgo-html"
    except WebToolError as exc:
        return failure_payload(exc.code, str(exc), exc.needs_user_action)
    except httpx.TimeoutException:
        return failure_payload("request_failed", f"Web search timed out after {int(HTTP_TIMEOUT_SECONDS)}s.")
    except httpx.HTTPError as exc:
        return failure_payload("request_failed", f"Web search failed: {exc}")
    except Exception as exc:
        return failure_payload("unexpected_failure", f"Web search failed: {type(exc).__name__}: {exc}")

    results = []
    for row in raw:
        clean = sanitize_result(row.get("title"), row.get("url"), row.get("snippet"))
        if clean:
            results.append(clean)
        if len(results) >= n:
            break

    return {
        "ok": True,
        "provider": used,
        "query": q,
        "results": results,
    }


def run_fetch_url(
    url: str,
    *,
    max_chars: int = DEFAULT_FETCH_CONTENT_CHARS,
    transport: httpx.BaseTransport | None = None,
    resolver=_resolve_host,
) -> dict[str, Any]:
    """Fetch a public http(s) URL with SSRF protection on every hop and return readable Markdown."""
    content_type = ""
    body = b""
    body_truncated = False
    current = (url or "").strip()
    try:
        with httpx.Client(
            timeout=HTTP_TIMEOUT_SECONDS,
            transport=transport,
            follow_redirects=False,
            headers={"User-Agent": _USER_AGENT},
        ) as client:
            for _ in range(MAX_REDIRECTS + 1):
                parts = _validate_fetch_url(current)
                assert_public_host(parts.hostname or "", resolver=resolver)
                with client.stream("GET", current) as response:
                    if response.status_code in _REDIRECT_STATUSES:
                        location = response.headers.get("location")
                        if not location:
                            raise WebToolError("invalid_response", "The server redirected without a Location header.")
                        current = str(httpx.URL(current).join(location))
                        continue
                    if response.status_code != 200:
                        raise _error_from_status(response.status_code, "The web server")
                    content_type = (response.headers.get("content-type") or "").split(";", 1)[0].strip().lower()
                    if content_type and content_type not in _FETCHABLE_CONTENT_TYPES:
                        raise WebToolError(
                            "invalid_response",
                            f"Content type {content_type!r} is not supported; only HTML and plain text pages can be fetched.",
                        )
                    chunks = bytearray()
                    for chunk in response.iter_bytes():
                        chunks.extend(chunk)
                        if len(chunks) >= MAX_RESPONSE_BYTES:
                            body_truncated = True
                            break
                    body = bytes(chunks[:MAX_RESPONSE_BYTES])
                    break
            else:
                raise WebToolError("request_failed", f"Gave up after {MAX_REDIRECTS} redirects.")
    except WebToolError as exc:
        return failure_payload(exc.code, str(exc), exc.needs_user_action)
    except httpx.TimeoutException:
        return failure_payload("request_failed", f"The page did not respond within {int(HTTP_TIMEOUT_SECONDS)}s.")
    except httpx.HTTPError as exc:
        return failure_payload("request_failed", f"Fetching the page failed: {exc}")
    except Exception as exc:
        return failure_payload("unexpected_failure", f"fetch_url failed: {type(exc).__name__}: {exc}")

    if content_type in _HTML_CONTENT_TYPES:
        text = html_to_markdown(body, current)
    else:
        text = body.decode("utf-8", errors="replace")

    cap = int(max_chars or DEFAULT_FETCH_CONTENT_CHARS)
    truncated = body_truncated or (cap > 0 and len(text) > cap)
    if cap > 0:
        text = text[:cap]
    return {
        "ok": True,
        "url": current,
        "content": text,
        "truncated": truncated,
    }
