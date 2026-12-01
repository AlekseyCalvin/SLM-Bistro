"""Headless page/operator smoke for OR-B against an already running local app on a test port."""
from __future__ import annotations

import argparse
import http.cookiejar
import json
from pathlib import Path
import time
import urllib.error
import urllib.request


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--settings", type=Path, required=True)
    args = ap.parse_args(argv)
    base = f"http://127.0.0.1:{args.port}"
    jar = http.cookiejar.CookieJar()
    page = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(jar))

    def request(path, body=None, opener=page, headers=None):
        data = None if body is None else json.dumps(body).encode()
        req = urllib.request.Request(base + path, data=data, headers={"Content-Type": "application/json", **(headers or {})})
        try:
            with opener.open(req, timeout=180) as response:
                return response.status, response.read(), dict(response.headers)
        except urllib.error.HTTPError as exc:
            return exc.code, exc.read(), dict(exc.headers)

    deadline = time.monotonic() + 180
    while True:
        try:
            status, body, _ = request("/api/health")
            if status == 200:
                break
        except OSError:
            pass
        if time.monotonic() >= deadline:
            raise TimeoutError("The test app did not become ready")
        time.sleep(0.5)

    status, body, headers = request("/")
    assert status == 200 and "text/html" in headers.get("Content-Type", ""), (status, headers)
    assert any(c.name == "bistro_page" for c in jar), "The page cookie was not issued"
    status, body, _ = request("/web/js/proxy_agent.js")
    assert status == 200 and b"mountProxyProgress" in body

    status, body, _ = request("/api/proxy-agent", {})
    assert status == 200, (status, body[:500])
    assert json.loads(body) == {"session": None}
    anonymous = urllib.request.build_opener()
    status, body, _ = request("/api/proxy-agent", {}, opener=anonymous)
    assert status == 403, (status, body[:500])

    status, body, _ = request("/api/ops/config", {"set": {"level": "operate", "max_seconds": 120}})
    assert status == 200, (status, body[:500])
    token = json.loads((args.settings / "ops.json").read_text())["token"]
    auth = {"Authorization": "Bearer " + token}
    status, body, _ = request("/api/ops/describe", {}, opener=anonymous, headers=auth)
    assert status == 200, (status, body[:500])
    described = json.loads(body)
    for name in ("find_action", "proxy_status", "proxy_stage_action", "proxy_stage", "proxy_execute", "proxy_wait",
                 "proxy_stop_after", "proxy_record", "proxy_report"):
        assert name in described["functions"], name

    code = ("import bistro; "
            "a=bistro.catalog('sae'); m=bistro.catalog('manifolds'); n=bistro.catalog('nla'); "
            "print({'sae_actions':len(a['actions']),'manifold_actions':len(m['actions']),'nla_actions':len(n['actions'])})")
    status, body, _ = request("/api/ops/run", {"code": code, "client": "or-b-page-test"},
                              opener=anonymous, headers=auth)
    assert status == 200, (status, body[:1000])
    got = json.loads(body)
    assert got.get("ok"), got
    counts = got.get("output") or got.get("result")
    print(json.dumps({"ok": True, "port": args.port, "proxy_route": "page-only",
                      "operator_functions": 9, "catalog": counts}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
