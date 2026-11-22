"""The styles of HTML that existing handlers return (masthead, telemetry, monitor, dashboards, charts).

Handlers keep emitting their `nx-*` markup. This keeps only the rules that style that markup and drops every rule
about Gradio's own layout, inputs, dialogs and popovers, which the new frontend draws itself.
"""
from __future__ import annotations

import re

DROP = (".gradio", "gradio-app", ".block", ".form", "[data-testid", ".tab-", "button[role", ".wrap", "label",
        "textarea", "input", "fieldset", ".prose", "#component", ".svelte", "footer", ".contain", "main", ".gr-",
        ".nx-split", ".nx-ctl", ".nx-out", ".nx-pop", ".nx-dialog", ".nx-course", ".nx-recipe", ".nx-pk", "tab-nav",
        ".nx-sticky", "html.", "body", ".nx-cb-", ".nx-context", "#nx-acct", ".nx-icon-slot", ".nx-adv",
        ".nx-msg-box", ".nx-action-row", ".nx-reasoning-row", ".nx-chat", "#nx-chat", ".nx-menu", "#nx-tipbox",
        ".nx-status", ".nx-subhead", ".nx-sub-row", ".nx-bar-rule", ".nx-subbar", ".nx-hidden", "#nx-pop", ".nx-seg",
        ".nx-no-layout", ".nx-shared", "#nx-shared", "#nx-course", "#nx-model", ".nx-pickable", ".nx-tip ")


def _blocks(css: str):
    """Yield (prelude, body) for each top-level block."""
    css = re.sub(r"/\*.*?\*/", "", css, flags=re.S)
    i, n = 0, len(css)
    while i < n:
        j = css.find("{", i)
        if j < 0:
            return
        prelude = css[i:j].strip()
        depth, k = 1, j + 1
        while k < n and depth:
            if css[k] == "{":
                depth += 1
            elif css[k] == "}":
                depth -= 1
            k += 1
        yield prelude, css[j + 1:k - 1]
        i = k
        semi = prelude.rfind(";")
        if semi >= 0:   # an @import / @charset line before the block
            pass


def _keep_selector(sel: str) -> bool:
    s = sel.strip()
    return bool(s) and (".nx-" in s or "#nx-" in s or s.startswith(".ph-")) and not any(t in s for t in DROP)


def extract(css: str) -> str:
    out = []
    for prelude, body in _blocks(css or ""):
        prelude = prelude.split(";")[-1].strip()
        if prelude.startswith("@keyframes") or prelude.startswith("@-webkit-keyframes"):
            out.append(f"{prelude}{{{body}}}")
        elif prelude.startswith("@media") or prelude.startswith("@supports"):
            inner = extract(body)
            if inner:
                out.append(f"{prelude}{{{inner}}}")
        elif prelude.startswith("@"):
            continue
        else:
            sels = [s for s in prelude.split(",") if _keep_selector(s)]
            if sels:
                body = re.sub(r"\s*!important", "", body)
                out.append(f"{','.join(s.strip() for s in sels)}{{{body.strip()}}}")
    return "\n".join(out)
