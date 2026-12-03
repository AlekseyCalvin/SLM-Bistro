#!/usr/bin/env python3
"""Live OR-A proof through the real lean app and the real inference server.

The key is read from an untracked file into child-process environments only. It is never
printed, returned in the receipt, or written to settings. Ports are in the round's 7863–7899
range; every process is stopped and every scratch directory is removed on every path.
"""
from __future__ import annotations

import argparse
import http.cookiejar
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request

ROOT = Path(__file__).resolve().parents[2]
PYTHON = ROOT / "local_mlx" / ".venv" / "bin" / "python"


def port_free(port: int) -> bool:
    with socket.socket() as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            sock.bind(("127.0.0.1", port))
            return True
        except OSError:
            return False


def wait_http(url: str, timeout: float = 90) -> dict:
    deadline = time.monotonic() + timeout
    last = ""
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=2) as response:
                value = json.load(response)
            if "ready" in value and not value["ready"]:
                raise RuntimeError(value.get("error") or "layout is still preparing")
            return value
        except Exception as exc:
            last = f"{type(exc).__name__}: {exc}"
            time.sleep(.25)
    raise RuntimeError(f"server did not become ready: {last}")


def client():
    jar = http.cookiejar.CookieJar()
    return urllib.request.build_opener(urllib.request.HTTPCookieProcessor(jar))


def request(opener, base: str, path: str, body=None, *, timeout=120):
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(base + path, data=data, headers={"Content-Type": "application/json"})
    try:
        with opener.open(req, timeout=timeout) as response:
            raw = response.read().decode("utf-8", "replace")
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", "replace")[:600]
        raise RuntimeError(f"HTTP {exc.code}: {detail}") from None
    return json.loads(raw) if raw else None


def ndjson(opener, base: str, path: str, body, *, timeout=180):
    data = json.dumps(body).encode()
    req = urllib.request.Request(base + path, data=data, headers={"Content-Type": "application/json"})
    rows = []
    with opener.open(req, timeout=timeout) as response:
        for line in response.read().decode("utf-8", "replace").splitlines():
            if line.strip():
                rows.append(json.loads(line))
    errors = [row for row in rows if row.get("event") == "error" or row.get("error")]
    if errors:
        raise RuntimeError(str(errors[-1].get("message") or errors[-1].get("error"))[:500])
    return rows


def sse(opener, base: str, path: str, body, *, timeout=180):
    data = json.dumps(body).encode()
    req = urllib.request.Request(base + path, data=data, headers={"Content-Type": "application/json"})
    with opener.open(req, timeout=timeout) as response:
        lines = response.read().decode("utf-8", "replace").splitlines()
    return [json.loads(line[6:]) for line in lines if line.startswith("data: ") and line[6:].strip() != "[DONE]"]


def rpc(opener, base: str, name: str, args=None, *, timeout=180):
    return ndjson(opener, base, "/api/rpc", {"name": name, "args": args or {}}, timeout=timeout)


def stop(proc):
    if proc is None or proc.poll() is not None:
        return
    try:
        os.killpg(proc.pid, signal.SIGTERM)
        proc.wait(timeout=12)
    except (ProcessLookupError, subprocess.TimeoutExpired):
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        proc.wait(timeout=5)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--key-file", default=str(ROOT / "or.txt"))
    parser.add_argument("--model", default="openrouter:nvidia/nemotron-3.5-lightning:free")
    parser.add_argument("--app-port", type=int, default=7877)
    parser.add_argument("--serve-port", type=int, default=7878)
    parser.add_argument("--receipt", default="")
    args = parser.parse_args()
    key = Path(args.key_file).read_text().strip()
    if not key:
        raise RuntimeError("the key file is empty")
    if not (7863 <= args.app_port <= 7899 and 7863 <= args.serve_port <= 7899):
        raise RuntimeError("test ports must be in 7863–7899")
    if not port_free(args.app_port) or not port_free(args.serve_port):
        raise RuntimeError("a test port is already in use")
    scratch = Path(tempfile.mkdtemp(prefix="bistro-or-live-"))
    skill_dir = scratch / "skills" / "or-a-live"
    skill_dir.mkdir(parents=True)
    (skill_dir / "SKILL.md").write_text(
        "---\nname: or-a-live\ndescription: Read-only live integration fixture for the Bistro skill tool.\n---\n"
        "# Live integration fixture\nAfter loading this skill, reply exactly SKILL_LIVE_OK and nothing else.\n",
        encoding="utf-8")
    settings_dir = scratch / "settings"
    settings_dir.mkdir()
    (settings_dir / "skills.json").write_text(json.dumps({"selected": [str(skill_dir / "SKILL.md")],
                                                           "scripts": False, "roots": []}), encoding="utf-8")
    env = dict(os.environ, PYTHONPATH=str(ROOT / "local_mlx"), PYTHONDONTWRITEBYTECODE="1",
               BISTRO_NO_MLX="1", BISTRO_OPEN_BROWSER="0", GRADIO_ANALYTICS_ENABLED="False",
               BISTRO_SETTINGS_DIR=str(scratch / "settings"), BISTRO_LOCAL_ROOT=str(scratch / "root"),
               BISTRO_WORK_DIR=str(scratch / "work"), OPENROUTER_API_KEY=key)
    app = serve = None
    receipt = {"model": args.model, "ok": False}
    try:
        app_log = (scratch / "app.log").open("w")
        started = time.monotonic()
        app = subprocess.Popen([str(PYTHON), "-B", "-m", "bistro_local.app"], cwd=ROOT,
                               env=dict(env, PORT=str(args.app_port), GRADIO_SERVER_NAME="127.0.0.1"),
                               stdout=app_log, stderr=subprocess.STDOUT, start_new_session=True)
        base = f"http://127.0.0.1:{args.app_port}"
        health = wait_http(base + "/api/health")
        receipt["app_ready_s"] = round(time.monotonic() - started, 3)
        opener = client()
        with opener.open(base + "/", timeout=10):
            pass
        status = request(opener, base, "/api/openrouter/status?refresh=1")
        if not status.get("valid") or status.get("free_remaining") is None:
            raise RuntimeError("OpenRouter sign-in/quota status was not valid")
        receipt["quota_before"] = status["free_remaining"]
        receipt["quota_used_before"] = status["free_used"]
        receipt["quota_before_checked"] = status.get("checked")
        free = request(opener, base, "/api/openrouter/free?refresh=1")
        ids = {row["id"] for row in free.get("models", [])}
        model_id = args.model.removeprefix("openrouter:")
        if model_id not in ids:
            raise RuntimeError("the selected free model was not in the live catalog")
        receipt["catalog"] = {"free": free["total_free"], "chat": free["chat_count"], "other": free["other_free_count"]}
        registered = request(opener, base, "/api/model/register", {"model": args.model, "kind": "model", "select": True})
        receipt["registered_runtime"] = registered["facts"]["runtime"]
        rows = ndjson(opener, base, "/api/rpc", {"name": "engine.load", "args": {"spec": {
            "repo": args.model, "backend": "remote", "precision": "keep"}}})
        loaded = next(row["value"] for row in rows if row.get("event") == "end")
        if not loaded.get("loaded") or loaded.get("backend") != "remote":
            raise RuntimeError("engine.load did not select the remote backend")
        facts_rows = ndjson(opener, base, "/api/rpc", {"name": "engine.facts", "args": {"repo": args.model}})
        facts = next(row["value"] for row in facts_rows if row.get("event") == "end")
        if not facts.get("max_context"):
            raise RuntimeError("live model metadata did not reach the host")
        receipt["context"] = facts["max_context"]
        receipt["model_capabilities"] = {k: facts.get(k) for k in ("tools", "reasoning", "vision")}
        if not facts.get("tools"):
            raise RuntimeError("full live model metadata did not preserve tool capability")
        state_before = request(opener, base, "/api/state", {"topics": ["openrouter"], "since": -1, "wait": 0})
        marker = "OR_A_LIVE_CHAT_OK"
        chat_rows = ndjson(opener, base, "/api/rpc", {"name": "harness.chat.send", "args": {
            "session_id": None, "message": f"Reply with exactly {marker} and nothing else.", "attachments": [],
            "settings": {"gen": {"max_new_tokens": 32, "temperature": 0., "top_p": 1., "logit_bias": {"123": -5},
                                  "top_a": .2}, "reasoning": "off", "tools_enabled": False, "llm_compaction": False, "constrained_tools": False}}})
        chat_events = [row.get("data", row) for row in chat_rows]
        text = "".join(row["delta"] for row in chat_events if row.get("type") == "text")
        if marker not in text:
            raise RuntimeError(f"live chat did not return the marker: {text[:200]}")
        receipt["chat_text"] = text
        receipt["chat_events"] = len(chat_events)
        usage_event = next((row for row in chat_events if row.get("type") == "usage"), {})
        bias_reason = (usage_event.get("unavailable") or {}).get("logit_bias")
        top_a_reason = (usage_event.get("unavailable") or {}).get("top_a")
        if not bias_reason or not top_a_reason:
            raise RuntimeError("the live provider did not label unsupported logit_bias/top_a")
        receipt["logit_bias"] = bias_reason
        receipt["top_a"] = top_a_reason
        state_after = request(opener, base, "/api/state", {"topics": ["openrouter"],
                                                           "since": state_before["v"], "wait": 8})
        quota = state_after.get("topics", {}).get("openrouter")
        if not quota or not quota.get("valid") or quota.get("free_remaining") is None:
            raise RuntimeError("the post-request OpenRouter state topic did not arrive: "
                               + json.dumps({"topics": list(state_after.get("topics", {})), "quota": quota}, ensure_ascii=False))
        if quota["free_remaining"] > status["free_remaining"]:
            raise RuntimeError("the live daily quota did not refresh after the request")
        # OpenRouter's daily counter can settle a moment after the inference response. The
        # receipt must be a fresh `/api/v1/key` read, not a timer-derived or cached value.
        if quota["free_used"] < status["free_used"] or quota.get("checked", 0) < status.get("checked", 0):
            raise RuntimeError("the post-request quota receipt was not freshly read")
        receipt["quota_after"] = quota["free_remaining"]
        receipt["quota_used_after"] = quota["free_used"]
        receipt["quota_checked"] = quota.get("checked")
        receipt["quota_topic"] = quota.get("daily")
        status_after = request(opener, base, "/api/openrouter/status")
        receipt["quota_host_matches_topic"] = status_after.get("free_remaining") == quota["free_remaining"]

        reason_marker = "OR_A_REASONING_OK"
        reason_rows = rpc(opener, base, "harness.chat.send", {
            "session_id": None, "message": f"Reply with exactly {reason_marker} and nothing else.", "attachments": [],
            "settings": {"gen": {"max_new_tokens": 512, "temperature": 0., "top_p": 1.}, "reasoning": "on",
                         "tools_enabled": False, "llm_compaction": False, "constrained_tools": False}})
        reason_events = [row.get("data", row) for row in reason_rows]
        reason_text = "".join(row["delta"] for row in reason_events if row.get("type") == "text")
        reason_think = "".join(row["delta"] for row in reason_events if row.get("type") == "reasoning")
        reason_usage = next((row for row in reason_events if row.get("type") == "usage"), {})
        reason_details = (reason_usage.get("runtime") or {}).get("reasoning_details") or []
        if reason_marker not in reason_text:
            raise RuntimeError(f"live reasoning chat did not return the marker: {reason_text[:200]}")
        if not reason_think or not reason_details:
            raise RuntimeError("live reasoning chat did not return reasoning text/details")
        receipt["reasoning"] = {"text": reason_text, "reasoning_chars": len(reason_think),
                                "reasoning_details": len(reason_details)}

        workspace = scratch / "workspace"
        workspace.mkdir()
        (workspace / "or-a.txt").write_text("OpenRouter tool proof\n")
        permissions = {name: "off" for name in ("list_dir", "glob", "grep", "read_file", "edit_file", "write_file",
                                                 "run_shell", "web_search", "fetch_url", "run_python")}
        permissions["list_dir"] = "allow"
        live_calls, live_results, tool_text = [], [], ""
        tool_attempts = 0
        for tool_attempts in range(1, 3):
            tool_rows = ndjson(opener, base, "/api/rpc", {"name": "harness.chat.send", "args": {
                "session_id": None, "message": "You must call list_dir with path \".\" now. Do not answer before calling it. After its result, reply exactly TOOL_OK.",
                "attachments": [], "settings": {"cwd": str(workspace),
                    "gen": {"max_new_tokens": 96, "temperature": 0., "top_p": 1.}, "reasoning": "off",
                    "tools_enabled": True, "max_rounds": 2, "llm_compaction": False, "constrained_tools": False,
                    "tool_permissions": permissions}}})
            tool_events = [row.get("data", row) for row in tool_rows]
            live_calls = [ev["call"] for ev in tool_events if ev.get("type") == "tool_call"]
            live_results = [ev["result"] for ev in tool_events if ev.get("type") == "tool_result"]
            tool_text = "".join(ev.get("delta", "") for ev in tool_events if ev.get("type") == "text")
            if any(call.get("name") == "list_dir" for call in live_calls):
                break
        if not any(call.get("name") == "list_dir" for call in live_calls):
            raise RuntimeError("the live model did not request the workspace tool")
        if not any(result.get("name") == "list_dir" and not result.get("is_error") for result in live_results):
            raise RuntimeError("the live workspace tool did not execute successfully")
        if "TOOL_OK" not in tool_text:
            raise RuntimeError(f"the live tool round did not finish: {tool_text[:200]}")
        receipt["live_tools"] = {"attempts": tool_attempts, "calls": [call["name"] for call in live_calls],
                                 "results": [result["name"] for result in live_results], "text": tool_text}

        skill_permissions = {name: "off" for name in ("list_dir", "glob", "grep", "read_file", "edit_file", "write_file",
                                                       "run_shell", "web_search", "fetch_url", "run_python")}
        skill_permissions["read_skill"] = "allow"
        skill_rows = rpc(opener, base, "harness.chat.send", {
            "session_id": None, "message": "You must call read_skill with skill \"or-a-live\" now. Do not answer before calling it. After its result, reply exactly SKILL_LIVE_OK.",
            "attachments": [], "settings": {"gen": {"max_new_tokens": 96, "temperature": 0., "top_p": 1.},
                         "reasoning": "off", "tools_enabled": True, "max_rounds": 2, "llm_compaction": False,
                         "constrained_tools": False, "tool_permissions": skill_permissions}})
        skill_events = [row.get("data", row) for row in skill_rows]
        skill_calls = [ev["call"] for ev in skill_events if ev.get("type") == "tool_call"]
        skill_results = [ev["result"] for ev in skill_events if ev.get("type") == "tool_result"]
        skill_text = "".join(ev.get("delta", "") for ev in skill_events if ev.get("type") == "text")
        if not any(call.get("name") == "read_skill" for call in skill_calls):
            raise RuntimeError("the live model did not request the selected skill tool")
        if not any(result.get("name") == "read_skill" and not result.get("is_error") for result in skill_results):
            raise RuntimeError("the selected skill tool did not execute successfully")
        if "SKILL_LIVE_OK" not in skill_text:
            raise RuntimeError(f"the live skill round did not finish: {skill_text[:200]}")
        receipt["live_skill"] = {"calls": [call["name"] for call in skill_calls],
                                 "results": [result["name"] for result in skill_results], "text": skill_text}

        local_snapshot = Path.home() / ".cache/huggingface/hub/models--HuggingFaceTB--SmolLM2-135M/snapshots/93efa2f097d58c2a74874c7e644dbc9b0cee75a2"
        if not (local_snapshot / "model.safetensors").is_file():
            raise RuntimeError("the cached tiny local checkpoint is unavailable for handoff proof")
        local_rows = rpc(opener, base, "engine.load", {"spec": {"repo": str(local_snapshot), "backend": "torch-mps",
                                                                 "precision": "float32", "context": 512}})
        local_done = next(row["value"] for row in local_rows if row.get("event") == "end")
        if not local_done.get("loaded") or local_done.get("backend") != "torch-mps":
            raise RuntimeError("remote to local handoff did not load the local backend")
        remote_rows = rpc(opener, base, "engine.load", {"spec": {"repo": args.model, "backend": "remote",
                                                                  "precision": "keep"}})
        remote_done = next(row["value"] for row in remote_rows if row.get("event") == "end")
        if not remote_done.get("loaded") or remote_done.get("backend") != "remote":
            raise RuntimeError("local to remote handoff did not restore the remote backend")
        receipt["handoff"] = {"local_backend": local_done.get("backend"), "remote_backend": remote_done.get("backend")}

        serve_log = (scratch / "serve.log").open("w")
        serve = subprocess.Popen([str(PYTHON), "-B", "-m", "bistro_local.serve", "--host", "127.0.0.1",
                                  "--port", str(args.serve_port)], cwd=ROOT,
                                 env=dict(env, BISTRO_SETTINGS_DIR=str(scratch / "serve-settings"),
                                          BISTRO_LOCAL_ROOT=str(scratch / "serve-root"),
                                          BISTRO_WORK_DIR=str(scratch / "serve-work")),
                                 stdout=serve_log, stderr=subprocess.STDOUT, start_new_session=True)
        serve_base = f"http://127.0.0.1:{args.serve_port}"
        wait_http(serve_base + "/health")
        api = request(client(), serve_base, "/v1/chat/completions", {
            "model": args.model, "messages": [{"role": "user", "content": f"Reply with exactly {marker} and nothing else."}],
            "max_tokens": 64, "temperature": 0., "top_p": 1., "reasoning_effort": "none", "stream": False})
        api_text = api["choices"][0]["message"]["content"]
        if marker not in api_text:
            raise RuntimeError(f"serving API did not return the marker: {api_text[:200]}")
        receipt["serve_text"] = api_text
        receipt["serve_runtime"] = api.get("system_fingerprint")
        if receipt["serve_runtime"] != "bistro-remote":
            raise RuntimeError("the serving API did not report the remote backend")
        extra_api = request(client(), serve_base, "/v1/chat/completions", {
            "model": "openrouter:openrouter/free",
            "messages": [{"role": "user", "content": "Reply with exactly OR_A_EXTRA_OK and nothing else."}],
            "max_tokens": 512, "temperature": 0., "top_p": 1., "top_k": 5, "min_p": .1,
            "repetition_penalty": 1.05, "stream": False})
        extra_text = extra_api["choices"][0]["message"]["content"]
        if "OR_A_EXTRA_OK" not in extra_text:
            raise RuntimeError(f"OpenRouter extension parameters failed: {extra_text[:200]}")
        receipt["extra_body"] = {"model": "openrouter:openrouter/free", "text": extra_text,
                                 "runtime": extra_api.get("system_fingerprint")}

        sse_rows = sse(client(), serve_base, "/v1/chat/completions", {
            "model": args.model, "messages": [{"role": "user", "content": "Reply with exactly OR_A_SSE_OK and nothing else."}],
            "max_tokens": 64, "temperature": 0., "top_p": 1., "reasoning_effort": "none", "stream": True})
        sse_text = "".join((row.get("choices") or [{}])[0].get("delta", {}).get("content") or ""
                           for row in sse_rows if row.get("choices"))
        if "OR_A_SSE_OK" not in sse_text:
            raise RuntimeError(f"serving SSE did not return the marker: {sse_text[:200]}")
        receipt["serve_sse_text"] = sse_text

        tool_api = request(client(), serve_base, "/v1/chat/completions", {
            "model": "openrouter:openrouter/free",
            "messages": [{"role": "user", "content": "Call ping with value OR_A_TOOL_CALL."}],
            "tools": [{"type": "function", "function": {"name": "ping", "description": "Echo a value",
                        "parameters": {"type": "object", "properties": {"value": {"type": "string"}},"required": ["value"]}}}],
            "tool_choice": "required", "max_tokens": 512, "temperature": 0., "top_p": 1., "stream": False})
        tool_calls = tool_api["choices"][0]["message"].get("tool_calls") or []
        if not tool_calls or tool_calls[0]["function"]["name"] != "ping":
            raise RuntimeError("serving API did not return the requested structured tool call")
        receipt["serve_tool"] = tool_calls[0]["function"]

        responses = request(client(), serve_base, "/v1/responses", {
            "model": args.model, "input": "Reply with exactly OR_A_RESPONSES_OK and nothing else.",
            "max_output_tokens": 64, "reasoning": {"effort": "none"}, "stream": False})
        if "OR_A_RESPONSES_OK" not in responses.get("output_text", ""):
            raise RuntimeError("Open Responses dialect did not return the marker")
        receipt["responses_text"] = responses["output_text"]

        anthropic = request(client(), serve_base, "/v1/messages", {
            "model": args.model, "max_tokens": 64, "thinking": {"type": "disabled"},
            "messages": [{"role": "user", "content": "Reply with exactly OR_A_ANTHROPIC_OK and nothing else."}]})
        anthropic_text = "".join(b.get("text", "") for b in anthropic.get("content") or [] if b.get("type") == "text")
        if "OR_A_ANTHROPIC_OK" not in anthropic_text:
            raise RuntimeError("Anthropic dialect did not return the marker")
        receipt["anthropic_text"] = anthropic_text

        ollama = request(client(), serve_base, "/api/chat", {
            "model": args.model, "messages": [{"role": "user", "content": "Reply with exactly OR_A_OLLAMA_OK and nothing else."}],
            "options": {"num_predict": 64, "temperature": 0., "top_p": 1.}, "think": False, "stream": False})
        if "OR_A_OLLAMA_OK" not in ollama.get("message", {}).get("content", ""):
            raise RuntimeError("Ollama dialect did not return the marker")
        receipt["ollama_text"] = ollama["message"]["content"]

        receipt["ok"] = True
        print(json.dumps(receipt, ensure_ascii=False))
        if args.receipt:
            Path(args.receipt).parent.mkdir(parents=True, exist_ok=True)
            Path(args.receipt).write_text(json.dumps(receipt, ensure_ascii=False, indent=2) + "\n")
    finally:
        stop(serve)
        stop(app)
        for port in (args.app_port, args.serve_port):
            deadline = time.monotonic() + 5
            while time.monotonic() < deadline and not port_free(port):
                time.sleep(.1)
        import shutil
        shutil.rmtree(scratch, ignore_errors=True)


if __name__ == "__main__":
    main()
