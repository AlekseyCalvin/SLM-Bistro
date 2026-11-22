"""Shared UI layout helpers, lenient dial preprocessors, and error guards."""
import functools
import inspect
import traceback
from typing import Any

import gradio as gr

from .glossary import DEFS, slug


def _lenient(pre):
    """Allow user-typed numbers above slider maximums while clamping below minimums."""
    if pre is None:
        return None

    def preprocess(self, payload):
        if payload is None and isinstance(getattr(self, "value", None), (int, float)):
            payload = self.value
        if isinstance(payload, (int, float)):
            if getattr(self, "minimum", None) is not None:
                payload = max(payload, self.minimum)
            if getattr(self, "maximum", None) is not None and payload > self.maximum:
                self.maximum = payload
        return pre(self, payload)

    return preprocess


if hasattr(gr.Number, "preprocess"):
    gr.Number.preprocess = _lenient(gr.Number.preprocess)
if hasattr(gr.Slider, "preprocess"):
    gr.Slider.preprocess = _lenient(gr.Slider.preprocess)


def _fail(e: Exception):
    tb = traceback.format_exc()
    print(tb, flush=True)
    raise gr.Error(f"{type(e).__name__}: {e}")


def guard(fn):
    """Surface exceptions as clean Gradio errors while logging the full traceback."""
    if inspect.isgeneratorfunction(fn):
        @functools.wraps(fn)
        def gen(*a, **k):
            try:
                yield from fn(*a, **k)
            except gr.Error:
                raise
            except Exception as e:
                _fail(e)
        return gen

    @functools.wraps(fn)
    def wrap(*a, **k):
        try:
            return fn(*a, **k)
        except gr.Error:
            raise
        except Exception as e:
            _fail(e)
    return wrap


def _filter_kw(cls_or_fn, **kwargs) -> dict[str, Any]:
    """Pass only keyword arguments supported by the installed Gradio version."""
    try:
        major = int(str(getattr(gr, "__version__", "5")).split(".")[0])
    except Exception:
        major = 5
    if major < 5:
        for k in ("fill_width", "head", "padding", "ssr_mode"):
            kwargs.pop(k, None)
    try:
        target = inspect.unwrap(cls_or_fn)
        sig = inspect.signature(target)
        if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()):
            return kwargs
        return {k: v for k, v in kwargs.items() if k in sig.parameters}
    except Exception:
        return kwargs


def html_block(value: str = "", **kwargs) -> gr.HTML:
    return gr.HTML(value=value, **_filter_kw(gr.HTML.__init__, **kwargs))


def term(word: str, key: str = "") -> str:
    """Wrap a phrase with a dotted hover definition from DEFS."""
    k = key or word
    return f'<span class="nx-def nxk-{slug(k)}">{word}</span>' if k in DEFS else word


def bar(title: str) -> gr.HTML:
    """Constructivist section header chip + golden hairline across the row."""
    return html_block(
        f'<div class="nx-bar-row"><span class="nx-bar-title">{title}</span><span class="nx-bar-rule"></span></div>',
        elem_classes=["nx-bar"],
        padding=False,
        container=False,
    )


def sub(title: str) -> gr.HTML:
    """Group header inside a control column."""
    return html_block(
        f'<div class="nx-sub-row"><span class="nx-subbar">{title}</span><span class="nx-bar-rule"></span></div>',
        elem_classes=["nx-subhead"],
        padding=False,
        container=False,
    )


def split() -> gr.Row:
    """Two-column responsive instrument layout: controls on left, primary field on right."""
    return gr.Row(elem_classes=["nx-split"])


def ctl(*extra: str) -> gr.Column:
    return gr.Column(elem_classes=["nx-ctl", *extra], min_width=0, scale=5)


def out(*extra: str) -> gr.Column:
    return gr.Column(elem_classes=["nx-out", *extra], min_width=0, scale=9)
