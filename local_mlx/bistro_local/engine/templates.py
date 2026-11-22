"""Inspect and render checkpoint templates without loading model or tokenizer weights."""

from __future__ import annotations

from datetime import datetime
from functools import lru_cache
import json
import re

from jinja2 import TemplateError, meta, nodes
from jinja2.ext import Extension
from jinja2.sandbox import ImmutableSandboxedEnvironment

from bistro.tool_format import normalize_tools, template_messages

from .prompt import fold_system, has_system, system_texts


_RESERVED = frozenset("""
    messages tools documents functions tool_choice add_generation_prompt continue_final_message
    bos_token eos_token pad_token unk_token sep_token cls_token mask_token special_tokens
    tokenize return_dict return_assistant_tokens_mask chat_template
    content reasoning_content role name tool_calls message images image image_url video audio
""".split())
_SAMPLE = [{"role": "user", "content": "Explain why the sky looks blue."}]


class _Generation(Extension):
    tags = {"generation"}

    def parse(self, parser):
        start = next(parser.stream)
        body = parser.parse_statements(["name:endgeneration"], drop_needle=True)
        return nodes.Scope(body).set_lineno(start.lineno)


def _raise(message):
    raise TemplateError(message)


def _environment():
    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True,
                                         extensions=[_Generation, "jinja2.ext.loopcontrols"])
    env.globals.update(raise_exception=_raise, strftime_now=lambda fmt: datetime.now().strftime(fmt))
    env.filters["tojson"] = lambda value, ensure_ascii=False, **kw: json.dumps(value, ensure_ascii=ensure_ascii, **kw)
    return env


def select(template, tools=None):
    if isinstance(template, list):
        template = {row["name"]: row["template"] for row in template if isinstance(row, dict)
                    and "name" in row and "template" in row}
    if isinstance(template, dict):
        template = template.get("tool_use") if tools and "tool_use" in template else template.get("default")
    return template if isinstance(template, str) else ""


def _name(node, found, aliases=None):
    if isinstance(node, nodes.Name):
        name = (aliases or {}).get(node.name, node.name)
        return name if name in found else None
    return None


def controls(template, source, special=()):
    env = _environment()
    tree = env.parse(template)
    found = {name: dict(key=name, label=name.replace("_", " ").capitalize(), source=source)
             for name in sorted(meta.find_undeclared_variables(tree) - _RESERVED - set(special))
             if not name.startswith("_") and not name.endswith(("_token", "_token_id"))}

    aliases = {}
    for assignment in tree.find_all(nodes.Assign):
        value = assignment.node
        value = value.node if isinstance(value, nodes.Filter) and value.name in ("default", "d") else value
        if isinstance(assignment.target, nodes.Name) and (name := _name(value, found, aliases)):
            aliases[assignment.target.name] = name

    def mark_switch(node, inferred=False):
        if name := _name(node, found, aliases):
            found[name].setdefault("inferred", inferred)

    for node in tree.find_all(nodes.Filter):
        name = _name(node.node, found)
        if name and node.name in ("default", "d") and node.args and isinstance(node.args[0], nodes.Const):
            found[name]["default"] = node.args[0].value
    for test in tree.find_all(nodes.Test):
        if test.name in ("true", "false", "boolean"):
            mark_switch(test.node, test.name == "false")
    for comparison in tree.find_all(nodes.Compare):
        left = comparison.expr
        for operand in comparison.ops:
            right = operand.expr
            for variable, literal in [(left, right), (right, left)] if operand.op in ("eq", "ne") else [(left, right)]:
                name = _name(variable, found, aliases)
                if not name:
                    continue
                if isinstance(literal, nodes.Const):
                    if isinstance(literal.value, bool):
                        mark_switch(variable, not literal.value)
                    elif isinstance(literal.value, str) and operand.op in ("eq", "ne"):
                        found[name].setdefault("values", []).append(literal.value)
                if operand.op in ("in", "notin"):
                    items = (literal.value if isinstance(literal, nodes.Const) else
                             [i.value for i in literal.items if isinstance(i, nodes.Const)]
                             if isinstance(literal, (nodes.List, nodes.Tuple)) else None)
                    if isinstance(items, (list, tuple)) and all(isinstance(i, str) for i in items):
                        found[name].setdefault("values", []).extend(items)
            left = right

    def condition(node):
        if isinstance(node, (nodes.And, nodes.Or)):
            condition(node.left)
            condition(node.right)
        elif isinstance(node, nodes.Not):
            condition(node.node)
        else:
            mark_switch(node)

    for kind in (nodes.If, nodes.CondExpr):
        for test in tree.find_all(kind):
            condition(test.test)

    output_names = {name for node in tree.find_all(nodes.Output) for expr in node.nodes if not isinstance(expr, nodes.TemplateData)
                    for sub in ([expr] if isinstance(expr, nodes.Name) else expr.find_all(nodes.Name))
                    if (name := _name(sub, found))}
    structured = {name for node in tree.find_all((nodes.Getattr, nodes.Getitem, nodes.For))
                  if (name := _name(node.iter if isinstance(node, nodes.For) else node.node, found))}
    rows = []
    for name, row in found.items():
        default = row.get("default")
        inferred = row.pop("inferred", None)
        values = row.pop("values", [])
        if values:
            values = list(dict.fromkeys([*values, *([default] if isinstance(default, str) else [])]))
            row.update(type="choice", choices=[{"value": v, "label": v} for v in values], default=default)
        elif isinstance(default, bool) or inferred is not None:
            row.update(type="switch", default=default if isinstance(default, bool) else inferred)
        elif (isinstance(default, str) or default is None and name in output_names) and name not in structured:
            row.update(type="text", default=default)
        else:
            continue
        if name in ("enable_thinking", "preserve_thinking", "add_vision_id", "reasoning_effort"):
            effects = {
                "enable_thinking": "The template changes the assistant's opening for thinking or direct replies.",
                "preserve_thinking": "The template changes whether earlier thinking appears in the next prompt.",
                "add_vision_id": "The template controls whether media placeholders receive visible identifiers.",
                "reasoning_effort": "Literal level passed to the checkpoint template.",
            }
            row.update(effects=effects[name], mechanism="template")
        rows.append(row)
    return rows


@lru_cache(maxsize=16)
def _compiled(template):
    return _environment().from_string(template)


def preview(template, special, messages=None, template_kwargs=None, tools=None):
    inputs = _SAMPLE if messages is None else messages
    fields = controls(template, "chat template", special) if template else []
    permitted = {f["key"] for f in fields}
    values = {key: value for key, value in (template_kwargs or {}).items() if key in permitted}
    supplied_tools = normalize_tools(tools or [])
    native = bool(template and "tools" in meta.find_undeclared_variables(_environment().parse(template)))
    formatted = template_messages(inputs, native, supplied_tools)
    systems = system_texts(inputs)
    if template:
        args = {**special, **values, "add_generation_prompt": True}
        if native:
            args["tools"] = supplied_tools
        compiled = _compiled(template)
        try:
            result = compiled.render(messages=formatted, **args)
        except TemplateError:
            if not systems:
                raise
            result = ""
        if systems and not has_system(result, systems):
            folded = template_messages(fold_system(inputs), native, supplied_tools)
            result = compiled.render(messages=folded, **args)
            if not has_system(result, systems):
                result = "\n\n".join(systems) + "\n\n" + result
    else:
        result = "".join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in formatted)
        result += "<|im_start|>assistant\n"
    markers = list(dict.fromkeys([*special.values(), *re.findall(r"<\|[^|<>\n]+\|>|</?think>|</?tool_call>", result)]))
    return dict(prompt=result, sample=messages is None, special_tokens=[s for s in markers if s and s in result],
                tool_format="checkpoint" if native else "hermes", template_kwargs=values)
