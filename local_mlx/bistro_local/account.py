"""One Hugging Face sign-in for the whole app, plus the other API keys, kept in the macOS Keychain.

The signed-in token is put in this process's `HF_TOKEN`, which every Bistro loader and every Hugging Face library
already falls back to when a tab passes no token, so the per-tab token fields are hidden (`app._single_sign_in`).
The token never reaches the browser.

Two ways in:
- **Browser** (`oauth_start`): "Sign in with Hugging Face", OAuth 2 with PKCE and a loopback redirect, no client
  secret. It needs an OAuth app registered at huggingface.co/settings/applications/new whose redirect URI is
  `redirect_uri()`; its client ID goes in settings (`hf_oauth_client_id`) or $BISTRO_HF_CLIENT_ID.
- **Access token** (`sign_in_token`): pasted once, checked with `whoami`.

A token the user exported as $HF_TOKEN, or saved with `hf auth login`, is used as is and shown as such."""
from __future__ import annotations

import base64
import hashlib
import json
import os
import secrets
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from http.server import BaseHTTPRequestHandler, HTTPServer

from . import paths

SERVICE = "SLM Bistro"
HF = "https://huggingface.co"
SCOPES = "openid profile read-repos write-repos manage-repos inference-api"
_ENV_AT_START = os.environ.get("HF_TOKEN")   # a token the user exported before launch wins over the Keychain
STATE: dict = {"user": None, "role": None, "source": None, "error": None, "checked": 0.0, "flow": None}


# ------------------------------------------------------------------------------------------------ secret store
def _security(*args: str, stdin: str | None = None) -> subprocess.CompletedProcess:
    return subprocess.run(["/usr/bin/security", *args], input=stdin, capture_output=True, text=True, timeout=15)


def _file_store() -> dict:
    try:
        return json.loads((paths.SETTINGS_DIR / "secrets.json").read_text())
    except Exception:
        return {}


def secret_get(name: str) -> str | None:
    if sys.platform == "darwin":
        r = _security("find-generic-password", "-s", SERVICE, "-a", name, "-w")
        return (r.stdout.strip() or None) if r.returncode == 0 else None
    return _file_store().get(name)


def secret_set(name: str, value: str) -> None:
    if any(c in value for c in '"\\\n'):
        raise ValueError("A key cannot contain quotes, backslashes or line breaks.")
    if sys.platform == "darwin":   # through stdin, so the secret never shows in a process list
        cmd = f'add-generic-password -U -s "{SERVICE}" -a "{name}" -w "{value}"\n'
        r = _security("-i", stdin=cmd)
        if r.returncode != 0 or secret_get(name) != value:
            raise RuntimeError(f"Keychain refused the item ({(r.stderr or r.stdout).strip()[:120]})")
        return
    d = _file_store()
    d[name] = value
    f = paths.SETTINGS_DIR / "secrets.json"
    paths.SETTINGS_DIR.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(d))
    os.chmod(f, 0o600)


def secret_del(name: str) -> None:
    if sys.platform == "darwin":
        _security("delete-generic-password", "-s", SERVICE, "-a", name)
        return
    d = _file_store()
    if d.pop(name, None) is not None:
        (paths.SETTINGS_DIR / "secrets.json").write_text(json.dumps(d))


# ------------------------------------------------------------------------------------------------ Hugging Face
def _set_env(token: str | None) -> None:
    if _ENV_AT_START:
        return
    if token:
        os.environ["HF_TOKEN"] = token
    else:
        os.environ.pop("HF_TOKEN", None)


def _cli_token() -> str | None:
    try:
        from huggingface_hub.constants import HF_TOKEN_PATH
        t = open(HF_TOKEN_PATH, encoding="utf-8").read().strip()
        return t or None
    except Exception:
        return None


def _source() -> str:
    if _ENV_AT_START:
        return "$HF_TOKEN"
    if secret_get("hf_token"):
        return "Keychain" if sys.platform == "darwin" else "settings"
    if _cli_token():
        return "hf auth login"
    return ""


def token_in_memory():
    """Server-side token resolution; callers must never serialize the result."""
    return os.environ.get('HF_TOKEN') or secret_get('hf_token') or _cli_token()


def refresh_status(force: bool = False) -> dict:
    """Ask the Hub who the active token belongs to (cached for 10 minutes)."""
    if not force and time.time() - STATE["checked"] < 600:
        return STATE
    STATE.update(user=None, role=None, pro=False, error=None, source=_source(), checked=time.time())
    if not STATE["source"]:
        return STATE
    try:
        from huggingface_hub import whoami
        w = whoami(token=token_in_memory())
        tok = (w.get("auth") or {}).get("accessToken") or {}
        STATE.update(user=w.get("name"), role=tok.get("role") or ("oauth" if w.get("type") == "user" else None),
                     fullname=w.get("fullname"), pro=bool(w.get('isPro')), orgs=[o.get("name") for o in w.get("orgs") or []])
    except Exception as e:
        STATE["error"] = f"{type(e).__name__}: {str(e)[:160]}"
    return STATE


def apply() -> None:
    """At start-up: the Keychain token (refreshed first if it was an expiring OAuth token) into $HF_TOKEN."""
    tok = secret_get("hf_token")
    exp = float(secret_get("hf_expires") or 0)
    if tok and exp and exp - time.time() < 300 and secret_get("hf_refresh"):
        try:
            tok = _token_request(grant_type="refresh_token", refresh_token=secret_get("hf_refresh"))
        except Exception as e:
            STATE["error"] = f"sign-in expired and could not be renewed ({type(e).__name__})"
    _set_env(tok)
    for name, env in KEY_ENV.items():
        key = secret_get(name)
        if key:
            # An explicitly empty variable is still unset for sign-in purposes; otherwise a saved
            # OpenRouter key would be hidden by `OPENROUTER_API_KEY=` in the launch environment.
            if name == "openrouter" and not os.environ.get(env):
                os.environ[env] = key
            else:
                os.environ.setdefault(env, key)
    threading.Thread(target=refresh_status, kwargs={"force": True}, daemon=True).start()


def sign_in_token(token: str) -> dict:
    token = (token or "").strip()
    if not token:
        raise ValueError("Paste an access token from huggingface.co/settings/tokens.")
    from huggingface_hub import whoami
    try:
        whoami(token=token)
    except Exception as e:
        raise ValueError(f"The Hub rejected this token ({type(e).__name__}).") from None
    secret_set("hf_token", token)
    for k in ("hf_refresh", "hf_expires"):
        secret_del(k)
    _set_env(token)
    return refresh_status(force=True)


def sign_out() -> dict:
    for k in ("hf_token", "hf_refresh", "hf_expires"):
        secret_del(k)
    _set_env(None)
    return refresh_status(force=True)


KEY_ENV = {"openrouter": "OPENROUTER_API_KEY", "openai": "OPENAI_API_KEY", "anthropic": "ANTHROPIC_API_KEY",
           "ollama_host": "OLLAMA_HOST"}


def set_key(name: str, value: str) -> None:
    value = (value or "").strip()
    if value:
        secret_set(name, value)
    else:
        secret_del(name)
    env = KEY_ENV.get(name)
    if env:
        if value:
            os.environ[env] = value
        else:
            os.environ.pop(env, None)
    if name == "openrouter":
        OR_STATE.update(ok=False, label=None, usage=None, limit=None, remaining=None, free=None,
                        free_used=None, free_limit=None, free_remaining=None, rate_limit=None, usage_daily=None, usage_weekly=None, usage_monthly=None, budgets=[], quota_error=None,
                        error=None, checked=0.0)
        try:
            from . import openrouter_free, progress
            openrouter_free.invalidate_cache()
            progress.publish("openrouter", openrouter_free.status_payload())
        except Exception:
            pass


def has_key(name: str) -> bool:
    if name == "openrouter":
        return bool(_openrouter_key())
    return bool(os.environ.get(KEY_ENV.get(name, ""), ""))


# ------------------------------------------------------------------------------------------------ OpenRouter
OR = "https://openrouter.ai"
OR_STATE: dict = {"ok": False, "label": None, "usage": None, "limit": None, "remaining": None, "free": None,
                  "free_used": None, "free_limit": None, "free_remaining": None, "rate_limit": None,
                  "usage_daily": None, "usage_weekly": None, "usage_monthly": None, "budgets": [], "quota_error": None,
                  "error": None, "checked": 0.0, "flow": None}
_OR_LOCK = threading.RLock()
_OR_KEY_HASH = ""


def _openrouter_key() -> str:
    if "OPENROUTER_API_KEY" in os.environ:
        return (os.environ.get("OPENROUTER_API_KEY") or "").strip()
    try:
        return (secret_get("openrouter") or "").strip()
    except Exception:
        return ""


def _number(value):
    try:
        return float(value) if value is not None else None
    except (TypeError, ValueError):
        return None


def _count(value):
    try:
        return int(value) if value is not None else None
    except (TypeError, ValueError):
        return None


def apply_openrouter_public_state(value: dict) -> None:
    """Accept a worker's public quota receipt; never accept key material or arbitrary API fields."""
    if not isinstance(value, dict):
        return
    allowed = {"ok", "label", "usage", "limit", "remaining", "free", "free_used", "free_limit",
               "free_remaining", "rate_limit", "usage_daily", "usage_weekly", "usage_monthly", "budgets",
               "quota_error", "error", "checked"}
    with _OR_LOCK:
        OR_STATE.update({k: value[k] for k in allowed if k in value})
        if "valid" in value:
            OR_STATE["ok"] = bool(value["valid"])


def openrouter_redirect() -> str:
    """OpenRouter accepts http://localhost callbacks; the port is settings `openrouter_oauth_port` (default 3000)."""
    return f"http://localhost:{int(paths.settings().get('openrouter_oauth_port', 3000))}/openrouter"


def openrouter_status(force: bool = False, *, preserve_valid: bool = False) -> dict:
    """Read `/api/v1/key`: credit usage plus the documented daily free-model request counter.

    A post-generation quota refresh must not make a working key look signed out when the quota
    endpoint has a transient failure. Authentication failures still invalidate it.
    """
    global _OR_KEY_HASH
    key = _openrouter_key()
    fingerprint = hashlib.sha256(key.encode("utf-8")).hexdigest()[:16] if key else ""
    with _OR_LOCK:
        if not key:
            _OR_KEY_HASH = ""
            OR_STATE.update(ok=False, label=None, usage=None, limit=None, remaining=None, free=None,
                            free_used=None, free_limit=None, free_remaining=None, rate_limit=None, usage_daily=None, usage_weekly=None, usage_monthly=None, budgets=[], quota_error=None,
                            error=None, checked=time.time())
            return OR_STATE
        if fingerprint != _OR_KEY_HASH:
            _OR_KEY_HASH = fingerprint
            OR_STATE.update(ok=False, label=None, usage=None, limit=None, remaining=None, free=None,
                            free_used=None, free_limit=None, free_remaining=None, rate_limit=None, usage_daily=None, usage_weekly=None, usage_monthly=None, budgets=[], quota_error=None,
                            error=None, checked=0.0)
        if not force and OR_STATE["checked"] and time.time() - OR_STATE["checked"] < 600:
            return OR_STATE
        OR_STATE.update(checked=time.time(), error=None, quota_error=None)
        try:
            req = urllib.request.Request(f"{OR}/api/v1/key", headers={"Authorization": f"Bearer {key}"})
            with urllib.request.urlopen(req, timeout=10) as r:
                d = json.loads(r.read().decode()).get("data") or {}
            daily = d.get("free_model_daily_requests") or {}
            label = str(d.get("label") or "key")
            # OpenRouter labels an unnamed key with a masked fragment of the key itself ("sk-or-v1-ff0...7e9");
            # no part of the key reaches the page, so such a label becomes the plain word.
            if (key and key in label) or label.lower().startswith("sk-"):
                label = "key"
            OR_STATE.update(ok=True, label=label, usage=_number(d.get("usage")), limit=_number(d.get("limit")),
                            remaining=_number(d.get("limit_remaining")), free=bool(d.get("is_free_tier")),
                            usage_daily=_number(d.get("usage_daily")), usage_weekly=_number(d.get("usage_weekly")),
                            usage_monthly=_number(d.get("usage_monthly")), rate_limit=d.get("rate_limit"),
                            budgets=d.get("budgets") if isinstance(d.get("budgets"), list) else [],
                            free_used=_count(daily.get("used")), free_limit=_count(daily.get("limit")),
                            free_remaining=_count(daily.get("remaining")))
        except urllib.error.HTTPError as e:
            message = f"HTTP {e.code}: {str(e)[:120]}"
            if e.code in (401, 403) or not preserve_valid:
                OR_STATE.update(ok=False, label=None, error=message)
            else:
                OR_STATE.update(quota_error=message)
        except Exception as e:
            message = f"{type(e).__name__}: {str(e)[:120]}"
            if preserve_valid and OR_STATE.get("ok"):
                OR_STATE.update(quota_error=message)
            else:
                OR_STATE.update(ok=False, label=None, error=message)
        return OR_STATE


def openrouter_refresh() -> dict:
    """Refresh after one inference request and publish only the public receipt."""
    state = openrouter_status(force=True, preserve_valid=True)
    try:
        from . import openrouter_free, progress
        progress.publish("openrouter", openrouter_free.status_payload())
    except Exception:
        pass
    return state


def openrouter_valid(force: bool = False) -> bool:
    """True only when an OpenRouter key is saved and `/api/v1/key` answered without error."""
    if not has_key("openrouter"):
        return False
    st = openrouter_status(force=force)
    return bool(st.get("ok") and not st.get("error"))


def openrouter_start() -> str:
    """PKCE sign-in: a loopback listener receives the code, exchanges it for a key, and the key goes to the
    Keychain. Returns the URL to open in the system browser."""
    verifier = secrets.token_urlsafe(48)
    challenge = base64.urlsafe_b64encode(hashlib.sha256(verifier.encode()).digest()).rstrip(b"=").decode()

    def handle(q: dict) -> tuple[bool, str]:
        if "code" not in q:
            return False, "OpenRouter sent no authorization code."
        body = json.dumps({"code": q["code"][0], "code_verifier": verifier, "code_challenge_method": "S256"}).encode()
        req = urllib.request.Request(f"{OR}/api/v1/auth/keys", data=body, method="POST",
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=20) as r:
            key = json.loads(r.read().decode()).get("key")
        if not key:
            return False, "OpenRouter returned no key."
        set_key("openrouter", key)
        openrouter_status(force=True)
        return True, "OpenRouter is connected. You can close this tab and return to SLM Bistro."

    url = openrouter_redirect()
    p = urllib.parse.urlparse(url)
    _listen(OR_STATE, p.port, p.path, handle)
    return f"{OR}/auth?" + urllib.parse.urlencode({"callback_url": url, "code_challenge": challenge,
                                                  "code_challenge_method": "S256"})


def openrouter_result() -> str | None:
    f = OR_STATE.get("flow")
    if not f or not f["done"]:
        return None
    return f["error"] or ""


def _listen(state: dict, port: int, path: str, handle) -> dict:
    """One-shot loopback HTTP listener for an OAuth redirect (gives up after 10 minutes)."""
    flow = {"done": False, "error": None}

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_GET(self):
            u = urllib.parse.urlparse(self.path)
            if u.path != path:
                self.send_response(404)
                self.end_headers()
                return
            try:
                ok, msg = handle(urllib.parse.parse_qs(u.query))
            except Exception as e:
                ok, msg = False, f"Could not finish signing in ({type(e).__name__}: {str(e)[:120]})."
            flow.update(done=True, error=None if ok else msg)
            body = _PAGE.format("Signed in" if ok else "Sign-in failed", msg).encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.end_headers()
            self.wfile.write(body)
            threading.Thread(target=self.server.shutdown, daemon=True).start()

    old = state.get("flow")
    if old and old.get("server"):
        try:
            old["server"].shutdown()
            old["server"].server_close()
        except Exception:
            pass
    try:
        srv = HTTPServer(("127.0.0.1", port), H)
    except OSError:
        raise ValueError(f"Port {port} is busy, so the sign-in reply cannot be received. Close what uses it and "
                         "try again.") from None
    flow["server"] = srv
    state["flow"] = flow
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    t = threading.Timer(600, lambda: (srv.shutdown(), srv.server_close()))
    t.daemon = True
    t.start()
    return flow


# ------------------------------------------------------------------------------------------------ OAuth (PKCE)
def client_id() -> str:
    return (os.environ.get("BISTRO_HF_CLIENT_ID") or str(paths.settings().get("hf_oauth_client_id", ""))).strip()


def redirect_uri() -> str:
    return f"http://127.0.0.1:{int(paths.settings().get('hf_oauth_port', 7863))}/callback"


def _token_request(**form) -> str:
    form.setdefault("client_id", client_id())
    req = urllib.request.Request(os.environ.get("BISTRO_HF_TOKEN_URL", f"{HF}/oauth/token"),
                                 data=urllib.parse.urlencode(form).encode(), method="POST",
                                 headers={"Content-Type": "application/x-www-form-urlencoded",
                                          "Accept": "application/json"})
    with urllib.request.urlopen(req, timeout=20) as r:
        d = json.loads(r.read().decode())
    tok = d["access_token"]
    secret_set("hf_token", tok)
    if d.get("refresh_token"):
        secret_set("hf_refresh", d["refresh_token"])
    if d.get("expires_in"):
        secret_set("hf_expires", str(time.time() + float(d["expires_in"])))
    _set_env(tok)
    return tok


_PAGE = ("<!doctype html><meta charset=utf-8><title>SLM Bistro</title><body style='font:16px system-ui;background:#121315;"
         "color:#e9e6dd;display:grid;place-items:center;height:90vh'><div><h2>{0}</h2><p>{1}</p></div>")


def oauth_start() -> str:
    """Start the loopback listener and return the authorize URL to open in the system browser."""
    cid = client_id()
    if not cid:
        raise ValueError("No OAuth client ID is set. Register an app at huggingface.co/settings/applications/new "
                         f"with redirect URI {redirect_uri()}, then enter its client ID here.")
    verifier = secrets.token_urlsafe(64)
    challenge = base64.urlsafe_b64encode(hashlib.sha256(verifier.encode()).digest()).rstrip(b"=").decode()
    state = secrets.token_urlsafe(24)
    port = int(urllib.parse.urlparse(redirect_uri()).port)
    flow = {"state": state, "verifier": verifier, "done": False, "error": None}

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_GET(self):
            q = urllib.parse.parse_qs(urllib.parse.urlparse(self.path).query)
            if not self.path.startswith("/callback"):
                self.send_response(404)
                self.end_headers()
                return
            ok, msg = False, ""
            if q.get("state", [""])[0] != flow["state"]:
                msg = "The sign-in reply did not match this request. Start again from the app."
            elif "error" in q:
                msg = f"Hugging Face said: {q.get('error_description', q['error'])[0]}"
            else:
                try:
                    _token_request(grant_type="authorization_code", code=q["code"][0], redirect_uri=redirect_uri(),
                                   code_verifier=flow["verifier"])
                    ok, msg = True, "You can close this tab and return to SLM Bistro."
                except Exception as e:
                    msg = f"Could not finish signing in ({type(e).__name__}: {str(e)[:120]})."
            flow.update(done=True, error=None if ok else msg)
            body = _PAGE.format("Signed in" if ok else "Sign-in failed", msg).encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.end_headers()
            self.wfile.write(body)
            threading.Thread(target=self.server.shutdown, daemon=True).start()

    old = STATE.get("flow")
    if old and old.get("server"):
        try:
            old["server"].shutdown()
            old["server"].server_close()
        except Exception:
            pass
    srv = HTTPServer(("127.0.0.1", port), H)
    flow["server"] = srv
    STATE["flow"] = flow
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    t = threading.Timer(600, lambda: (srv.shutdown(), srv.server_close()))   # give up after 10 minutes
    t.daemon = True
    t.start()
    return f"{HF}/oauth/authorize?" + urllib.parse.urlencode({
        "client_id": cid, "redirect_uri": redirect_uri(), "response_type": "code", "scope": SCOPES,
        "state": state, "code_challenge": challenge, "code_challenge_method": "S256"})


def oauth_result() -> str | None:
    """None while a browser sign-in is pending; '' once it succeeded; the error text if it failed."""
    f = STATE.get("flow")
    if not f or not f["done"]:
        return None
    return f["error"] or ""
