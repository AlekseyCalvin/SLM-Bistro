"""A typed request/workflow workbench using the same loaded backend and serving core."""
from __future__ import annotations

import dataclasses
import json
import threading

from ..lean import registry as gr

from bistro.ui import advisor as AD
from .. import serve as S, workflows
from ..structured import Spec

HINTS = {
    "Native Decision Request": "Named choice, bool, score or multi-label questions run on a compatible checkpoint's "
                               "decision head. Torch uses ATELIER's scored-candidate method. Scores remain distinct "
                               "from probabilities; generation schemas alone do not calibrate either.",
    "Guided Generation · Typed Workflows": "Token-level JSON Schema, regular-expression and EBNF constraints. "
                                          "Pydantic and exported Zod JSON schemas use the same compiler. A bare "
                                          "grammar constrains the answer from token one; reasoning is disabled for it.",
    "Generation Request": "The serving GenReq options as JSON: messages or prompt, model, sampling, max_tokens and "
                          "response_format. Blank model uses the loaded model. No HTTP server is needed.",
    "Generation DAG": "A nodes array with unique ids, kind (generate/tool/value), dependencies and JSON-pointer "
                      "references such as ${extract#/items/0}. Nodes run in dependency order, one model at a time.",
}

EXAMPLE = {"type": "json_schema", "json_schema": {"name": "answer", "schema": {"type": "object",
    "properties": {"answer": {"type": "string"}, "tags": {"type": "array", "items": {"type": "string"}}},
    "required": ["answer", "tags"], "additionalProperties": False}}}


def _generate(raw, constraint):
    body = json.loads(raw)
    rf = json.loads(constraint)
    if Spec.parse(rf) is None:
        raise gr.Error("Supply a JSON schema, JSON-object, regex or EBNF constraint")
    req = S.GenReq(**{**body, "response_format": rf})
    req.bundle = S.resolve(req.model)
    stop = threading.Event()
    text = ""
    try:
        for kind, value in S.generate(req, stop):
            if kind == "text":
                text += value
                yield text, ("native tool format; final JSON will be checked…" if body.get("tools") and rf.get("type") != "structural_tag"
                             else "generating with token constraints…")
            elif kind == "done":
                yield value.text, f"{value.finish} · {value.completion_tokens} tokens · {value.tps:.1f} tok/s"
    finally:
        stop.set()


def build_guided_panel(B):
    with gr.Accordion("Guided Generation · Typed Workflows", open=False):
        gr.Markdown("Uses the loaded model and the serving generation core. JSON Schema constrains tokens on MLX "
                    "and torch; llama.cpp receives its native response format.")
        request = gr.Code(value=json.dumps({"messages": [{"role": "user", "content": "Explain a hash table."}],
                                           "max_tokens": 256, "temperature": 0}, indent=2),
                          language="json", label="Generation Request", lines=6)
        constraint = gr.Code(value=json.dumps(EXAMPLE, indent=2), language="json", label="Output Constraint", lines=7)
        with gr.Row():
            context = gr.Button("Use Current Conversation")
            generate = gr.Button("Generate Typed Output", variant="primary")
        text = gr.Code(language="json", label="Typed Output", interactive=False, lines=8)
        status = gr.Markdown()
        with gr.Accordion("Generation DAG", open=False):
            graph = gr.Code(value=json.dumps({"nodes": [{"id": "answer", "request": {"messages": [
                {"role": "user", "content": "Name one primary color."}], "max_tokens": 64, "temperature": 0},
                "schema": {"type": "object", "properties": {"color": {"type": "string", "enum": ["red", "blue", "yellow"]}},
                           "required": ["color"], "additionalProperties": False}}]}, indent=2),
                            language="json", label="Generation DAG", lines=10)
            run = gr.Button("Run Workflow")
            result = gr.Code(language="json", label="Workflow Results", interactive=False, lines=8)
        with gr.Accordion("Scored Decisions", open=False):
            prediction = gr.Code(value=json.dumps({"model": "", "backend": "auto", "state": "A short text to classify.",
                "questions": {"sentiment": {"type": "choice", "instructions": "Classify the sentiment.",
                    "criteria": ["positive", "neutral", "negative"]}}}, indent=2),
                language="json", label="Native Decision Request", lines=8)
            predict = gr.Button("Predict Decisions")
            decisions = gr.Code(language="json", label="Decision Scores", interactive=False, lines=8)
        tips = gr.HTML("", elem_classes=["nx-adv-float"])

    def conversation(history, system):
        messages = ([{"role": "system", "content": system}] if system else []) + list(history or [])
        return json.dumps({"messages": messages, "max_tokens": 512, "temperature": 0}, ensure_ascii=False, indent=2)
    context.click(conversation, [B.raw_history, B.system_prompt], request, api_name=False)
    generate.click(_generate, [request, constraint], [text, status], api_name="typed_generate")
    def run_graph(raw):
        results = {}
        for node in workflows.run(json.loads(raw)):
            results[node["id"]] = node
            yield json.dumps(results, ensure_ascii=False, indent=2)
    run.click(run_graph, graph, result, api_name="workflow_run")
    def predict_values(raw):
        from ..decisions import predict
        body = json.loads(raw)
        if not body.get("model") and S.DUAL.current is not None:
            body["model"] = S.DUAL.current.repo_id
        return json.dumps(predict(**body), ensure_ascii=False, indent=2)
    predict.click(predict_values, prediction, decisions, api_name="decision_predict")
    adv = AD.Advisor("guided")
    adv.watch(constraint=constraint)
    @adv.rule("constraint")
    def grammar(v):
        if v.get("constraint"):
            return [AD.Tip("A bare grammar starts with the first answer token. Raise max_tokens for nested or "
                           "recursive outputs; a length-limited reply may end before its structure is complete.",
                           "xgrammar documentation")]
        return []
    adv.wire(B.adv_mode, tips)
