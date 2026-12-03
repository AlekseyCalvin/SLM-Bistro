"""The OpenRouter proxy model loop, using Bistro's shared remote-model path."""
from __future__ import annotations

import json
import os
from pathlib import Path
import queue
import subprocess
import sys
import threading
import time
from typing import Callable

from .core import SESSIONS, safe, validate_code

MAX_TURNS = 100
MAX_TOOL_RESULT = 50_000

SYSTEM = """You are an OpenRouter proxy agent working inside SLM Bistro for the person.
Operate only through the bistro_run tool's Monty sandbox. The person's operator level is a hard limit. Never ask for,
print or infer credentials. Paths such as /datasets, /artifacts, /jobs and /work are the only mounted paths.

Workflow:
1. Inspect before acting: bistro.level(), draft(), methods(), fields(method), targets(), eval_tasks(),
   athanor_catalog(), jobs(), job(id), eval_results(id). For one page callback use
   bistro.find_action(module, callback_name); do not dump the full catalog. Use exact discovered ids and real settings.
2. Before every mutation, call bistro.proxy_stage(title, action, objective, measures). An action is one of:
   {"type":"op","name":"train","args":{"spec":{...}}},
   {"type":"op","name":"evaluate","args":{"spec":{...}}},
   {"type":"op","name":"athanor_start","args":{"spec":{...}}},
   {"type":"action","action_id":123,"inputs":{...}}, or
   {"type":"request","path":"/api/...","body":{...}}.
   For page callbacks, prefer bistro.proxy_stage_action(module, callback, title, values_by_live_label,
   objective, measures); it resolves the exact live input ids before staging. Staging records the experiment in
   the selected Course. Direct mutating calls are rejected.
3. Call bistro.proxy_execute(action_id). It waits for the person's exact-action approval and returns the real result.
   A rejection is final for that action: revise and stage a new one. Never retry a rejected action unchanged.
4. Watch training/eval/ATHANOR with bistro.proxy_wait(id, seconds), job(id), eval_results(id) or athanor_job(id).
   `proxy_wait` accepts both job families and publishes real activity to the chat. For deterministic training
   oversight call bistro.proxy_stop_after(id, step, seconds); it stages the exact Stop action for approval.
   Record real loss, score, KL, acceptance or other objective readings with
   bistro.proxy_record(name, value, unit, context); context must be a dict such as {"job": id}. Do not invent
   measurements or mark failed work successful.
5. Compare completed runs through their events, checkpoints and eval results. Finish with
   bistro.proxy_report(text, completed_steps=[...]): name every required completed step, then summarize what ran,
   actual measurements, job/artifact references, and what remains open. A report missing a required step is rejected.

SAE, manifold and NLA probes are discovered page actions: use find_action(module, callback_name), then stage an
action with the returned live input ids. Training, SALON and ATHANOR have dedicated operator functions; prefer those
over generic page routes.
RunSpec uses the exact keys `model` and `data` (not `base_model` or `dataset`). An eval adapter may be the
`/artifacts/.../checkpoint-N` directory returned by checkpoints; keep it as a mounted path, never a host path.
ATHANOR outputs may be returned as library references such as `athanor/<name>`; reuse those exact references.
Selected skill and MCP tools may also be called when offered. Every such call is staged with its exact arguments
and waits for the person's approval before the existing tool permission boundary runs.
"""


def _tool_schema() -> dict:
    return {"type": "function", "function": {"name": "bistro_run", "description":
            "Run Python in Bistro's Monty sandbox. Import bistro and use its operator API. "
            "Stage mutations with proxy_stage and run the exact approved action with proxy_execute.",
            "parameters": {"type": "object", "properties": {"code": {"type": "string"}},
                           "required": ["code"], "additionalProperties": False}}}


def tools() -> list[dict]:
    """One operator tool plus the person's selected skill/MCP tools; never saved-agent shell/file tools."""
    from ..extensions import REGISTRY
    out = [_tool_schema()]
    names = {"bistro_run"}
    for tool in REGISTRY.snapshot():
        if tool.source != "skills" and not tool.source.startswith("mcp:"):
            continue
        name = tool.schema["function"]["name"]
        if name not in names:
            out.append(tool.schema)
            names.add(name)
    return out


def _system_prompt(session) -> str:
    from .. import ops, skills
    chunks = [SYSTEM, f"Operator level: {ops.config()['level']}.", f"Course: {session.course_title} ({session.course_id}).",
              ops.DOC]
    try:
        instructions = skills.instructions()
    except Exception:
        instructions = ""
    if instructions:
        chunks.append("Selected skills (use the offered read_skill tool before relying on one):\n" + instructions[:24_000])
    return "\n\n".join(chunks)


def shared_complete(model: str, messages: list[dict], schemas: list[dict], cancel) -> dict:
    """Complete one turn through OR-A's shared remote client/body/event path; no SDK client is created here."""
    from .. import remote
    bundle = remote.load(model if model.startswith("openrouter:") else "openrouter:" + model)
    req = remote._Request(max_tokens=4000, temperature=0.2, top_p=0.9, top_k=0, min_p=0.0,
                          repetition_penalty=1.0, seed=None, reasoning="auto")
    text, reasoning, calls, details = "", "", {}, []
    for content, think, delta, usage in remote._events(bundle, messages, req, schemas, cancel):
        text += content or ""
        reasoning += think or ""
        if usage and usage.get("reasoning_details"):
            details = remote._merge_reasoning_details(details, usage["reasoning_details"])
        if delta:
            item = calls.setdefault(int(delta["index"]), {"id": delta.get("id") or "", "name": "", "arguments": ""})
            item["id"] = item["id"] or delta.get("id") or ""
            item["name"] += delta.get("name") or ""
            item["arguments"] += delta.get("arguments") or ""
    if schemas and (bundle.unsupported or {}).get("tools"):
        raise RuntimeError("The selected OpenRouter model does not support the tools required by the proxy agent")
    tool_calls = []
    for index, item in sorted(calls.items()):
        tool_calls.append({"id": item["id"] or f"call_{time.time_ns()}_{index}", "type": "function",
                           "function": {"name": item["name"], "arguments": item["arguments"]}})
    quota = None
    if bundle.provider == "openrouter":
        try:
            from .. import openrouter_free
            quota = openrouter_free.status_payload()
        except Exception:
            quota = None
    return {"content": text, "reasoning": reasoning, "reasoning_details": details,
            "tool_calls": tool_calls, "quota": quota}


def _assistant_message(reply: dict) -> dict:
    message = {"role": "assistant", "content": reply.get("content") or ""}
    if reply.get("reasoning"):
        message["reasoning"] = reply["reasoning"]
    if reply.get("reasoning_details"):
        message["reasoning_details"] = reply["reasoning_details"]
    if reply.get("tool_calls"):
        message["tool_calls"] = reply["tool_calls"]
    return message


def _dispatch(session, name: str, arguments: dict) -> tuple[str, object]:
    from .. import ops
    if name == "bistro_run":
        try:
            code = validate_code(str(arguments.get("code") or ""))
            result = safe(ops.run(code, session.id))
        except Exception as exc:
            result = {"ok": False, "error": safe(f"{type(exc).__name__}: {exc}"), "calls": []}
        SESSIONS.tool_result(session, name, {"calls": result.get("calls"), "ok": result.get("ok"),
                                             "error": result.get("error"), "output": result.get("output"),
                                             "result": result.get("result")})
        return name, result
    staged = SESSIONS.stage(session, f"Tool · {name}", {"type": "tool", "name": name, "args": arguments},
                            "Selected skill or MCP tool call", [])
    executed = SESSIONS.execute(session, staged["id"])
    result = executed.get("result") if executed.get("ok") else executed
    result = safe(result)
    SESSIONS.tool_result(session, name, result)
    return name, result


class _TurnWorker:
    """One clean provider process per proxy session; the idle host stays framework-free."""
    def __init__(self):
        root = Path(__file__).resolve().parents[2]
        env = dict(os.environ)
        env["PYTHONPATH"] = os.pathsep.join([str(root), env.get("PYTHONPATH", "")])
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        self.process = subprocess.Popen([sys.executable, "-B", "-m", "bistro_local.proxy_agent.turn"],
                                        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=None,
                                        text=True, bufsize=1, env=env)
        self.lines: queue.Queue = queue.Queue()
        self.reader = threading.Thread(target=self._read, name="proxy-turn-reader", daemon=True)
        self.reader.start()

    def _read(self):
        assert self.process.stdout is not None
        for line in self.process.stdout:
            self.lines.put(line)
        self.lines.put(None)

    def complete(self, payload: dict, cancel, deadline: float) -> dict:
        if self.process.poll() is not None or self.process.stdin is None:
            raise RuntimeError("The OpenRouter turn worker exited")
        self.process.stdin.write(json.dumps(payload, ensure_ascii=False, default=str) + "\n")
        self.process.stdin.flush()
        while time.monotonic() < deadline and not cancel.is_set():
            try:
                line = self.lines.get(timeout=0.25)
            except queue.Empty:
                continue
            if line is None:
                raise RuntimeError("The OpenRouter turn worker exited before replying")
            reply = json.loads(line)
            if reply.get("quota"):
                from .. import account
                from ..lean import state
                account.apply_openrouter_public_state(reply["quota"])
                state.publish("openrouter", reply["quota"])
            if reply.get("error"):
                raise RuntimeError(reply["error"])
            return reply
        self.close()
        raise PermissionError("The person stopped this proxy session, or its time limit expired")

    def close(self):
        if self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=3)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait(timeout=3)


def run_connection(connection: dict, complete: Callable | None = None) -> None:
    """Run one existing ``agent_link`` OpenRouter connection as a Course-bound proxy session."""
    from .. import agent_link
    session = SESSIONS.register(connection)
    worker = None
    if complete is None:
        worker = _TurnWorker()
        complete = lambda messages, schemas: worker.complete(
            {"model": session.model, "messages": messages, "schemas": schemas}, session.cancel, session.deadline)
    schemas = tools()
    messages = [{"role": "system", "content": _system_prompt(session)},
                {"role": "user", "content": session.task}]
    SESSIONS.set_state(session, "running", "OpenRouter connected")
    agent_link._update(connection, state="running", activity="OpenRouter proxy connected")
    try:
        for turn in range(MAX_TURNS):
            if not SESSIONS.wait_running(session):
                break
            SESSIONS.set_state(session, session.state if session.state == "awaiting_approval" else "running",
                               f"OpenRouter turn {turn + 1}/{MAX_TURNS}")
            reply = complete(messages, schemas)
            if session.cancel.is_set():
                break
            if not isinstance(reply, dict):
                raise TypeError("The remote adapter returned no completion object")
            messages.append(_assistant_message(reply))
            if reply.get("content"):
                content = safe(reply["content"])
                SESSIONS.append_output(session, content + "\n")
                agent_link._update(connection, output=(connection.get("output", "") + content + "\n")[-32_000:],
                                   activity=f"OpenRouter turn {turn + 1}")
            calls = reply.get("tool_calls") or []
            if not calls:
                text = str(reply.get("content") or "").strip()
                if text and text not in session.output[-24_000:]:
                    SESSIONS.append_output(session, text + "\n")
                if not session.reported:
                    messages.append({"role": "user", "content":
                                     "Continue the remaining requested steps. When all work is terminal, call "
                                     "bistro.proxy_report(text, completed_steps=[...]) with the real results; "
                                     "a plain final message is not a report."})
                    continue
                if any(a.state not in {"done", "error", "rejected"} for a in session.actions) or SESSIONS.live_jobs(session):
                    raise RuntimeError("The session reported before all actions and jobs were terminal")
                SESSIONS.set_state(session, "done", "Finished")
                agent_link._update(connection, state="done", activity="Finished", ended=time.time())
                return
            for call in calls:
                if not SESSIONS.wait_running(session):
                    break
                fn = call.get("function") or {}
                name = str(fn.get("name") or "")
                try:
                    arguments = json.loads(fn.get("arguments") or "{}")
                    if not isinstance(arguments, dict):
                        raise ValueError("tool arguments must be an object")
                except (TypeError, ValueError) as exc:
                    arguments, error = {}, f"{type(exc).__name__}: {exc}"
                    name = name or "invalid_tool"
                    messages.append({"role": "tool", "tool_call_id": call.get("id") or "invalid",
                                     "content": json.dumps({"ok": False, "error": error})[:MAX_TOOL_RESULT]})
                    continue
                if name not in {s["function"]["name"] for s in schemas}:
                    result = {"ok": False, "error": f"Unknown tool {name}"}
                else:
                    _name, result = _dispatch(session, name, arguments)
                messages.append({"role": "tool", "tool_call_id": call.get("id") or name,
                                 "content": json.dumps(result, ensure_ascii=False, default=str)[:MAX_TOOL_RESULT]})
            if not SESSIONS.wait_running(session):
                break
        if session.cancel.is_set() or session.state == "stopped":
            SESSIONS.set_state(session, "stopped", "Stopped by the person")
            agent_link._update(connection, state="stopped", activity="Stopped", ended=time.time())
        else:
            raise RuntimeError(f"Stopped after {MAX_TURNS} model turns; inspect the Course and continue from its record")
    except Exception as exc:
        session.error = safe(f"{type(exc).__name__}: {exc}")[-4000:]
        SESSIONS.set_state(session, "stopped" if session.cancel.is_set() else "error", session.error)
        agent_link._update(connection, state="stopped" if session.cancel.is_set() else "error", error=session.error,
                           ended=time.time())
    finally:
        if worker is not None:
            worker.close()
