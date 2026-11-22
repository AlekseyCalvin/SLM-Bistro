"""Bistro's control/event registry and callback runtime.

Builders declare ordinary Python data. The lean page consumes the historical
JSON wire schema; it does not depend on a web UI framework. ``install`` exposes
the small compatibility vocabulary used by the shared Space builders, without
importing or requiring the Gradio distribution.
"""
from __future__ import annotations

import contextvars
from collections import defaultdict
import copy
import inspect
import math
import os
from pathlib import Path
import sys
import types
import uuid

VERSION = "bistro-registry-1"
NOTES = contextvars.ContextVar("bistro_notes", default=None)
_ROOT = contextvars.ContextVar("bistro_registry", default=None)
_PARENT = contextvars.ContextVar("bistro_layout_parent", default=None)


class Error(Exception):
    def __init__(self, message="Error", *args, **kwargs):
        super().__init__(message)
        self.message = message


def update(**values):
    return dict(values, __type__="update")


def skip():
    return update()


def _note(kind):
    def emit(message="", *args, **kwargs):
        notes = NOTES.get()
        if notes is not None:
            notes.append({"kind": kind, "text": str(message)})
    return emit


Warning, Info = _note("warning"), _note("info")


class Request:
    def __init__(self, session_hash="desk", **kwargs):
        self.session_hash = session_hash
        self.headers = kwargs.get("headers", {})
        self.username = kwargs.get("username")


class LocalContext:
    request = contextvars.ContextVar("bistro_request", default=None)


class EventData:
    def __init__(self, target=None, data=None):
        self.target = target
        self._data = data or {}
        for key, value in self._data.items():
            setattr(self, key, value)


class Progress:
    def __init__(self, *args, **kwargs): pass
    def __call__(self, *args, **kwargs): pass
    def tqdm(self, iterable, *args, **kwargs): return iterable


EVENTS = {"click", "change", "input", "submit", "select", "tick", "load", "blur", "focus", "clear", "upload", "release", "stop", "edit", "like"}
CONTAINERS = {"blocks", "row", "column", "group", "form", "tabs", "tab", "accordion"}


def _list(value):
    if value is None: return []
    return list(value) if isinstance(value, (tuple, list, set)) else [value]


class Component:
    kind = "component"
    defaults = {"visible": True, "elem_classes": [], "elem_id": None, "interactive": None, "label": None,
                "value": None, "show_label": True, "info": None}

    def __init__(self, *args, **kwargs):
        props = copy.deepcopy(self.defaults)
        if self.kind in {"dropdown", "radio", "checkboxgroup"} and args:
            props["choices"] = args[0]
            if len(args) > 1: props["value"] = args[1]
        elif self.kind == "slider":
            props.update(zip(("minimum", "maximum", "value"), args))
        elif self.kind in {"tab", "tabitem", "accordion"} and args:
            props["label"] = args[0]
        elif args:
            props["value"] = args[0]
        props.update(kwargs)
        choices = props.get("choices")
        if choices is not None:
            # a choice may carry a group heading and a detail after (label, value): the page draws them (controls.js)
            props["choices"] = [(str(c[0]), c[1], *c[2:4]) if isinstance(c, (tuple, list)) else (str(c), c) for c in choices]
            if self.kind == "dropdown" and "value" not in kwargs and len(args) < 2:
                props["value"] = [] if props.get("multiselect") else props["choices"][0][1] if props["choices"] else None
        self.constructor_args = dict(props)
        for key, value in props.items(): setattr(self, key, value)
        self.parent = _PARENT.get()
        self.children = []
        self._root = _ROOT.get()
        self._id = self._root.allocate(self) if self._root else -1
        if self.parent is not None and kwargs.get("render", True): self.parent.children.append(self)

    def __enter__(self):
        self._parent_token = _PARENT.set(self)
        return self

    def __exit__(self, *args):
        _PARENT.reset(self._parent_token)
        return False

    def __getattr__(self, name):
        if name in EVENTS:
            return lambda fn=None, inputs=None, outputs=None, **kw: self._event(name, fn, inputs, outputs, **kw)
        raise AttributeError(name)

    def _event(self, event, fn=None, inputs=None, outputs=None, **kwargs):
        root = self._root or _ROOT.get()
        if root is None: raise RuntimeError("Events must be declared inside a Bistro layout")
        return root.register([(self._id, event)], fn, inputs, outputs, **kwargs)

    def render(self):
        if self.parent is None: self.parent = _PARENT.get()
        if self.parent is not None and self not in self.parent.children: self.parent.children.append(self)
        return self

    def unrender(self):
        if self.parent is not None and self in self.parent.children: self.parent.children.remove(self)
        return self

    def get_config(self):
        props = dict(self.constructor_args)
        for key in props: props[key] = getattr(self, key, props[key])
        return props

    def preprocess(self, value):
        if self.kind in {"number", "slider"}:
            if value is None: return None
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise Error(f"{self.label or self.kind}: enter a finite number")
            return int(round(value)) if getattr(self, "precision", None) == 0 else value
        if self.kind == "checkbox": return bool(value)
        if self.kind in {"dropdown", "radio", "checkboxgroup"}:
            choices = [c[1] for c in (getattr(self, "choices", None) or [])]
            values = value if getattr(self, "multiselect", False) or self.kind == "checkboxgroup" else [value]
            if value is not None and not getattr(self, "allow_custom_value", False) and any(v not in choices for v in values):
                raise Error(f"{self.label or self.kind}: choose a value from the list")
            if getattr(self, "type", None) == "index":
                return [choices.index(v) for v in values] if isinstance(value, list) else choices.index(value) if value is not None else None
        if self.kind in {"file", "uploadbutton", "image", "audio", "video"}:
            return self._media(value)
        if self.kind == "dataframe" and isinstance(value, dict):
            data = value.get("data", [])
            if getattr(self, "type", "pandas") == "pandas":
                import pandas as pd
                return pd.DataFrame(data, columns=value.get("headers") or getattr(self, "headers", None))
            return data
        return value

    def _media(self, value):
        if value is None: return None
        if isinstance(value, list) and self.kind in {"file", "uploadbutton"}: return [self._media(v) for v in value]
        if self.kind == "video" and isinstance(value, dict) and "video" in value:
            video = value["video"]
            subtitles = value.get("subtitles")
            path = video.get("path") if isinstance(video, dict) else video
            subpath = subtitles.get("path") if isinstance(subtitles, dict) else subtitles
            return (path, subpath) if path else None
        path = value.get("path") if isinstance(value, dict) else value
        if not path: return None
        if not isinstance(path, (str, os.PathLike)): return value
        if self.kind == "image":
            from PIL import Image as PILImage
            with PILImage.open(path) as image:
                image = image.convert(getattr(self, "image_mode", None) or "RGB")
                if getattr(self, "type", "numpy") == "pil": return image.copy()
                if getattr(self, "type", "numpy") == "numpy":
                    import numpy as np
                    return np.array(image)
        if self.kind == "audio" and getattr(self, "type", "numpy") == "numpy":
            import soundfile
            data, rate = soundfile.read(path)
            return rate, data
        if self.kind in {"file", "uploadbutton"} and getattr(self, "type", "filepath") == "binary": return Path(path).read_bytes()
        return str(path)

    def postprocess(self, value):
        if isinstance(value, Component): return update(**value.constructor_args)
        if isinstance(value, dict) and value.get("__type__") == "update":
            out = dict(value)
            if "choices" in out:
                out["choices"] = [(str(c[0]), c[1], *c[2:4]) if isinstance(c, (list, tuple)) else (str(c), c) for c in out["choices"]]
            if "value" in out: out["value"] = self.postprocess(out["value"])
            return out
        if value is None: return None
        if self.kind == "dataframe":
            if hasattr(value, "columns") and hasattr(value, "values"):
                return {"headers": list(value.columns), "data": value.values.tolist()}
            return value if isinstance(value, dict) else {"headers": getattr(self, "headers", []) or [], "data": value}
        if self.kind == "gallery":
            return [{"image": media_output(item[0]), "caption": item[1]} if isinstance(item, (list, tuple)) else
                    {"image": media_output(item), "caption": None} for item in value]
        if self.kind in {"file", "downloadbutton", "uploadbutton", "image", "audio", "video"}:
            return media_output(value)
        if hasattr(value, "model_dump"): return value.model_dump()
        if hasattr(value, "tolist"): return value.tolist()
        return value


def media_output(value):
    if value is None: return None
    if isinstance(value, (list, tuple)): return [media_output(v) for v in value]
    if isinstance(value, dict): return value
    if isinstance(value, (str, os.PathLike)):
        return {"path": str(value), "orig_name": Path(value).name, "meta": {"_type": "gradio.FileData"}}
    from .. import paths
    directory = paths.EXPORTS / "previews"
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / (uuid.uuid4().hex + ".png")
    if hasattr(value, "save"): value.save(target)
    else:
        from PIL import Image as PILImage
        PILImage.fromarray(value).save(target)
    return media_output(str(target))


class Function:
    def __init__(self, id, targets, fn, inputs, outputs, **kwargs):
        self._id, self.targets, self.fn = id, targets, fn
        self.inputs, self.outputs = _list(inputs), _list(outputs)
        self.name = getattr(fn, "__name__", None)
        self.api_name = kwargs.get("api_name", self.name)
        self.types_generator = bool(fn and (inspect.isgeneratorfunction(fn) or inspect.isasyncgenfunction(fn)))
        self.kwargs = kwargs
        self.inputs_as_dict = isinstance(inputs, set)
        self.trigger_after = kwargs.get("trigger_after")
        self.show_progress = kwargs.get("show_progress", "full")


class Dependency(dict):
    def __init__(self, root, fn):
        super().__init__(id=fn._id)
        self.root, self.fn = root, fn

    def then(self, fn=None, inputs=None, outputs=None, **kwargs):
        return self.root.register([(self.fn._id, "then")], fn, inputs, outputs, trigger_after=self.fn._id, **kwargs)

    def success(self, fn=None, inputs=None, outputs=None, **kwargs):
        return self.root.register([(self.fn._id, "success")], fn, inputs, outputs, trigger_after=self.fn._id, trigger_only_on_success=True, **kwargs)

    def failure(self, fn=None, inputs=None, outputs=None, **kwargs):
        return self.root.register([(self.fn._id, "failure")], fn, inputs, outputs, trigger_after=self.fn._id, trigger_only_on_failure=True, **kwargs)


class Blocks(Component):
    kind = "blocks"
    def __init__(self, **kwargs):
        self.blocks, self.fns = {}, {}
        self.state_holder = defaultdict(lambda: SessionState(self))
        self._next_id = 0
        self.css, self.head, self.theme = kwargs.get("css", ""), kwargs.get("head", ""), kwargs.get("theme") or Theme()
        self._root_token = _ROOT.set(self)
        super().__init__(**kwargs)
        self._root = self
        self._id = -1

    def allocate(self, component):
        id = self._next_id
        self._next_id += 1
        self.blocks[id] = component
        return id

    def register(self, targets, fn, inputs, outputs, **kwargs):
        bf = Function(len(self.fns), targets, fn, inputs, outputs, **kwargs)
        self.fns[bf._id] = bf
        return Dependency(self, bf)

    @classmethod
    def from_config(cls, config, functions, **kwargs):
        """Rehydrate a light proxy from the same registry wire schema."""
        types_by_kind = {c.kind: c for c in _CLASSES.values() if isinstance(c, type) and issubclass(c, Component)}
        with cls() as demo:
            demo.blocks.clear()
            demo._next_id = max(c['id'] for c in config['components']) + 1
            for spec in config["components"]:
                c = types_by_kind[spec["type"]](**dict(spec["props"], render=False))
                demo.blocks.pop(c._id, None)
                c._id = spec["id"]
                demo.blocks[c._id] = c
            demo.children = []
            def restore(node, parent):
                for child in node.get("children", []):
                    c = demo.blocks[child["id"]]
                    c.parent = parent
                    parent.children.append(c)
                    restore(child, c)
            restore(config["layout"], demo)
            for spec, fn in zip(config["dependencies"], functions):
                d = {k:v for k,v in spec.items() if k not in {"id","targets","inputs","outputs","backend_fn","types"}}
                demo.register(spec["targets"], fn, [demo.blocks[i] for i in spec["inputs"]], [demo.blocks[i] for i in spec["outputs"]], **d)
        return demo

    def __exit__(self, *args):
        super().__exit__(*args)
        _ROOT.reset(self._root_token)
        return False

    def get_config_file(self):
        def node(c): return {"id": c._id, **({"children": [node(k) for k in c.children]} if c.children else {})}
        dependencies = []
        for bf in self.fns.values():
            dependencies.append({"id": bf._id, "targets": bf.targets, "inputs": [c._id for c in bf.inputs],
                "outputs": [c._id for c in bf.outputs], "backend_fn": bf.fn is not None, "api_name": bf.api_name,
                "types": {"generator": bf.types_generator}, "trigger_after": None,
                "trigger_only_on_success": False, "trigger_only_on_failure": False, **bf.kwargs})
            dependencies[-1]["cancels"] = [x.fn._id if isinstance(x, Dependency) else x for x in _list(bf.kwargs.get("cancels"))]
            dependencies[-1]["collects_event_data"] = bool(bf.fn and any(getattr(p.annotation, "__name__", str(p.annotation)).split(".")[-1] in {"EventData", "SelectData", "LikeData"} for p in inspect.signature(bf.fn).parameters.values()))
        return {"version": VERSION, "components": [{"id": c._id, "type": c.kind, "props": c.get_config()} for c in self.blocks.values() if c is not self],
                "layout": node(self), "dependencies": dependencies, "enable_queue": False}

    async def process_api(self, fn, inputs, *, state, request=None, iterator=None, event_data=None, **kwargs):
        """Execute one callback step with isolated state and the page's media codecs."""
        request_token = LocalContext.request.set(request)
        notes = []
        note_token = NOTES.set(notes)
        try:
            if iterator is None:
                if len(inputs) != len(fn.inputs):
                    raise Error(f"{fn.name}: expected {len(fn.inputs)} inputs, received {len(inputs)}")
                values = []
                for component, value in zip(fn.inputs, inputs):
                    c = state.component(component)
                    values.append(state[c._id] if c.kind == "state" else c.preprocess(value))
                args, named, index = [], {}, 0
                signature = inspect.signature(fn.fn)
                for param in signature.parameters.values():
                    annotation = param.annotation
                    name = getattr(annotation, "__name__", str(annotation)).split(".")[-1].strip("'\"")
                    injected = request if name == "Request" else event_data if name in {"EventData", "SelectData", "LikeData"} else None
                    if name in {"Request", "EventData", "SelectData", "LikeData"}:
                        if param.kind == param.KEYWORD_ONLY: named[param.name] = injected
                        else: args.append(injected)
                    elif param.kind == param.VAR_POSITIONAL:
                        args.extend(values[index:]); index = len(values)
                    elif param.kind in (param.POSITIONAL_ONLY, param.POSITIONAL_OR_KEYWORD) and index < len(values):
                        args.append(values[index]); index += 1
                if index != len(values): raise Error(f"{fn.name}: callback signature does not accept all declared inputs")
                result = fn.fn(*args, **named)
                if inspect.isawaitable(result): result = await result
                if inspect.isgenerator(result) or inspect.isasyncgen(result): iterator = result
            generating = iterator is not None
            if iterator is not None:
                try:
                    result = await anext(iterator) if inspect.isasyncgen(iterator) else next(iterator)
                except (StopIteration, StopAsyncIteration):
                    return {"data": state.last.get(fn._id, [skip() for _ in fn.outputs]), "iterator": None, "is_generating": False, "notes": notes}
            if isinstance(result, dict) and result and all(isinstance(k, Component) for k in result):
                result = [result.get(c, skip()) for c in fn.outputs]
            elif len(fn.outputs) == 0: result = []
            elif len(fn.outputs) == 1: result = [result]
            elif result is None: result = [skip() for _ in fn.outputs]
            else: result = list(result)
            if len(result) != len(fn.outputs): raise Error(f"{fn.name}: expected {len(fn.outputs)} outputs, received {len(result)}")
            data = []
            for component, value in zip(fn.outputs, result):
                c = state.component(component)
                if c.kind == "state":
                    if not (isinstance(value, dict) and value.get("__type__") == "update"):
                        state[c._id] = value
                    data.append(None)
                    continue
                value = c.postprocess(value)
                if isinstance(value, dict) and value.get("__type__") == "update":
                    for key, v in value.items():
                        if key != "__type__": setattr(c, key, v)
                else: c.value = value
                data.append(value)
            state.last[fn._id] = data
            return {"data": data, "iterator": iterator, "is_generating": generating, "notes": notes}
        finally:
            state.notes = notes
            NOTES.reset(note_token)
            LocalContext.request.reset(request_token)


class Theme:
    def __init__(self, *args, **kwargs): self.values = kwargs
    def set(self, **kwargs): self.values.update(kwargs); return self
    def to_dict(self): return self.values


_CLASSES = {"Component": Component, "Blocks": Blocks, "Progress": Progress, "Request": Request, "EventData": EventData,
            "Error": Error, "Theme": Theme}
for _name in ("Accordion Audio Button Chatbot Checkbox CheckboxGroup Code ColorPicker Column Dataframe DownloadButton Dropdown File Form Gallery Group HTML HighlightedText Image JSON Label Markdown Model3D MultimodalTextbox Number Plot Radio Row Slider State Tab Tabs Textbox Timer UploadButton Video").split():
    _kind = _name.lower()
    _defaults = dict(Component.defaults)
    if _kind in {"textbox", "code"}: _defaults.update(value=None, lines=1, type="text")
    if _kind == "button": _defaults.update(value="Run", variant="secondary")
    if _kind == "checkbox": _defaults.update(value=False)
    if _kind == "checkboxgroup": _defaults.update(value=[], choices=[])
    if _kind == "slider": _defaults.update(value=0, minimum=0, maximum=100, step=1)
    if _kind == "state": _defaults.update(value=None)
    if _kind == "timer": _defaults.update(value=1, active=True)
    if _kind == "chatbot": _defaults.update(value=[], type="messages")
    if _kind in {"dropdown", "radio"}: _defaults.update(choices=[], allow_custom_value=False, multiselect=False)
    if _kind == "dataframe": _defaults.update(headers=[], type="pandas")
    _CLASSES[_name] = type(_name, (Component,), {"kind": _kind, "defaults": _defaults})
globals().update(_CLASSES)
Tab.kind = "tabitem"


class SessionState:
    def __init__(self, demo): self.demo, self.state_data, self.components, self.last = demo, {}, {}, {}
    def component(self, component):
        if component._id not in self.components:
            self.components[component._id] = copy.copy(component)
            self.components[component._id].constructor_args = copy.deepcopy(component.constructor_args)
        return self.components[component._id]
    def __getitem__(self, key):
        if key not in self.state_data:
            value = self.demo.blocks[key].value
            self.state_data[key] = value() if callable(value) else copy.deepcopy(value)
        return self.state_data[key]
    def __setitem__(self, key, value): self.state_data[key] = value


def install():
    """Alias shared builders' legacy imports to this registry; no third-party UI code runs."""
    current = sys.modules.get("gradio")
    if current is not None:
        if not getattr(current, "__bistro_registry__", False):
            raise RuntimeError("Bistro's local runtime must start before importing a UI framework")
        return current
    gr = types.ModuleType("gradio")
    gr.__path__, gr.__version__, gr.__bistro_registry__, gr.__bistro_stub__ = [], "5.registry", True, True
    gr.__dict__.update({**_CLASSES, "update": update, "skip": skip, "Warning": Warning, "Info": Info})
    gr.SelectData = gr.LikeData = EventData
    sys.modules["gradio"] = gr
    modules = {
        "context": {"LocalContext": LocalContext}, "state_holder": {"SessionState": SessionState},
        "components": _CLASSES, "layouts": _CLASSES, "layouts.form": {"Form": Form},
        "events": {"EventData": EventData, "SelectData": EventData},
        "themes": {"Base": Theme, "Font": Theme, "GoogleFont": Theme,
                   "colors": types.SimpleNamespace(red="red", cyan="cyan", zinc="zinc"),
                   "sizes": types.SimpleNamespace(radius_sm="sm", spacing_md="md")},
    }
    for name, attrs in modules.items():
        module = types.ModuleType("gradio." + name)
        module.__path__ = []
        module.__dict__.update(attrs)
        sys.modules[module.__name__] = module
        parent, _, child = module.__name__.rpartition(".")
        setattr(sys.modules[parent], child, module)
        if "." not in name: globals()[name] = module
    return gr
