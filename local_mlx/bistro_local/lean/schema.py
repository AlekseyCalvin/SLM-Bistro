"""The frontend schema: the app's exported control tree regrouped for a one-screen interface.

The canonical layout snapshot (`ui_host.snapshot`) holds every component and handler of the full app. This module
keeps all of them and only regroups them: each module tab becomes a rail of sections (its accordions and sub-headed
blocks), an inspector for the open section, and a stage for its results. Nothing is dropped. A component that no rule
places lands in its tab's last section, so a new control in the builders appears without editing this file.
"""
from __future__ import annotations

import html as _html
import json
import re
from pathlib import Path

from .. import paths, statefiles

# Module tabs, in order. Titles stay exactly as the tabs read.
MODULES = [("bistro", "BISTRO"), ("atelier", "ATELIER"), ("sae", "SAE"), ("manifolds", "MANIFOLDS"),
           ("nla", "NLA"), ("manager", "MANAGER")]

# Short section titles: (title, hover description). The hover keeps what the old headers spelled out.
SECTIONS = {
    "System Prompt & Chat Template": ("Prompt", "System prompt, history and chat template"),
    "Core Sampling (Temp · Top-P · Top-K · Min-P · Rep Penalty)": ("Sampling", "Temperature · top-p · top-k · min-p · repetition penalty · seed"),
    "Advanced Decoding (Beam · DoLa · CFG · Contrastive · KV Cache · PLD)": ("Decoding", "Beam search · DoLa · classifier-free guidance · contrastive search · KV cache · prompt lookup"),
    "Speed-Ups (Speculative Decoding · torch.compile)": ("Speed", "Speculative decoding · torch.compile"),
    "Pre-Quantize & Save to Hub": ("Quantize", "Quantize the loaded model and save it, optionally to the Hub"),
    "Co-Load & Mix LoRA / PEFT Adapters": ("Adapters", "Attach one LoRA / PEFT adapter or blend two"),
    "llama.cpp · GGUF": ("GGUF", "llama.cpp runtime: GGUF type and KV cache"),
    "Tools · Function Calling": ("Tools", "Built-in tools, JSON tool schemas and call rounds"),
    "Guided Generation · Typed Workflows": ("Guided", "Schema-constrained output, generation DAGs and scored decisions"),
    "Retrieval · Embeddings · Reranking": ("Retrieval", "Document index, embeddings and reranking for chat"),
    "MLX Runtime · Memory · KV Tiers": ("Memory", "MLX memory limits, KV bits, KV tiers, drafts and conversion"),
    "Export & Transcript": ("Export", "Download the conversation"),
    "Activation Steering (CAA · ActAdd · Directional Ablation)": ("Steering", "Contrastive activation addition · ActAdd · directional ablation · α sweep"),
    "Chat Templates, Response-Only Loss Masking & Column Mapping": ("Template", "Chat template, response-only loss masking and column mapping"),
    "Validation / Evaluation Split & Metrics (`eval_loss`, Perplexity, Token Acc)": ("Evaluation", "Validation split and metrics: eval_loss, perplexity, token accuracy"),
    "Upload File or Paste Custom JSONL / Text Data": ("Own data", "Upload a file or paste JSONL / text"),
    "GPart · GAWS Structured Adapters": ("GPart", "GPart · GAWS structured adapters"),
    "DPO & SFT Extras (Beta · Loss Type · Ref-Free CPU Speed · NEFTune)": ("Extras", "DPO β · loss type · reference-free DPO · NEFTune"),
    "Checkpointing, Step Saves, Optimizer State, Resume & Hub Push": ("Checkpoints", "Step saves, optimizer state, resume and Hub push"),
    "Typed Decision Model Predictor (`FastDecisionModel.predict`)": ("Predict", "Typed decision model predictor"),
    "Optimizer & Scheduler Empirical Arena (2D Trajectory & Loss Surface Visualizer)": ("Arena", "Optimizers and schedulers on 2-D loss surfaces"),
    "Visual Dataset Samples & Adapter Bundle (.zip)": ("Samples", "Image samples and the adapter bundle"),
    "MLX Fast Path (LoRA · QLoRA · DoRA · full)": ("MLX", "MLX LoRA · QLoRA · DoRA · full fine-tuning"),
    "Corpus & Evaluation": ("Corpus", "Activation corpus and splice evaluation"),
    "Feature Dashboard": ("Features", "Feature dashboard, auto-interpretation and chat steering"),
    "Feature Comparison (Two Texts)": ("Compare", "Feature activation gap between two texts"),
    "Behavioural Compositionality (SAR)": ("SAR", "SAE additivity residuals"),
    "Probe Text": ("Probe", "Feature activations for one text"),
    "Feature Atlas (3-D)": ("Atlas", "3-D feature atlas"),
    "Train SAE": ("Train", "Train a sparse autoencoder on this machine"),
    "Custom Concepts": ("Concepts", "Your own concept family"),
    "Behaviour Manifold & Isometry": ("Behaviour", "Behaviour manifold and isometry"),
    "Steer Along the Manifold": ("Steer", "Steer the chat along a manifold path"),
    "SAE Reading": ("SAE", "Read the manifold through the loaded SAE"),
    "Discover Manifolds in SAE Atoms": ("Discover", "Find manifolds among SAE atoms"),
    "Layer Scan": ("Layers", "Scan layers for the manifold"),
    "Read an Activation": ("Read", "Verbalize one activation"),
    "Reference Variance σ²": ("Variance", "Reference variance σ²"),
    "Position Scan": ("Scan", "Scan token positions"),
    "Rewrite & Steer": ("Rewrite", "Rewrite an explanation and steer with it"),
    "Activation Oracle (Karvonen et al. 2025)": ("Oracle", "Activation Oracle (Karvonen et al. 2025)"),
    "Local library · bookmarks and trained artifacts": ("Library", "Bookmarks and trained artifacts"),
    "Storage · files and downloads": ("Storage", "Files and downloads on every disk"),
    "Cache maintenance": ("Cache", "Cache maintenance"),
    "Inference server · endpoints and clients": ("Server", "OpenAI · Responses · Anthropic · Gemini · Ollama endpoints"),
    "Skills": ("Skills", "Installed and composed skills"),
    "MCP · Servers and Tools": ("MCP", "MCP servers and their tools"),
    "Compute · runtimes · folders · updates": ("Compute", "Runtimes, compute devices, folders and library updates"),
    "Application lifecycle": ("Lifecycle", "Restart and release the application"),
    "Sources & References": ("Sources", "Papers and repositories behind each method"),
}
# Sub-headed blocks outside accordions become sections too.
SUBHEADS = {
    "model & architecture": ("Model", "Model and architecture"),
    "dataset, streaming & trl preprocessing": ("Data", "Dataset, streaming and TRL preprocessing"),
    "peft, qlora, cpt & cpu speed dials": ("Adapter", "PEFT · QLoRA · CPT · sequence and batch"),
    "optimizer, scheduler & experimental laboratory": ("Optimizer", "Optimizer, scheduler and precision"),
    "base model & autoencoder": ("Load", "Base model and sparse autoencoder"),
    "concept family & model": ("Concept", "Concept family, layer and fit"),
    "autoencoder & subject model": ("Load", "Verbalizer, reconstructor and subject model"),
}
# Accordions that hold a parent's pages rather than sections of their own.
NESTED_AS_PAGES = {"Skills · MCP · extensions"}
# Sections reachable from the BISTRO composer instead of the rail.
COMPOSER_SECTIONS = {"Multimodal Inputs (Image · Audio · Video)"}
OUTPUT_TYPES = {"html", "dataframe", "gallery", "chatbot"}
KEEP = {"value", "label", "info", "visible", "interactive", "choices", "minimum", "maximum", "step", "lines",
        "max_lines", "placeholder", "multiselect", "allow_custom_value", "variant", "elem_id", "elem_classes", "type",
        "file_count", "file_types", "language", "headers", "show_label", "precision", "open", "sources",
        "latex_delimiters", "col_count", "row_count", "datatype", "max_height", "height", "columns", "format",
        "value_is_output", "every", "active", "render"}


def _text(value) -> str:
    return re.sub(r"\s+", " ", _html.unescape(re.sub(r"<[^>]+>", " ", str(value or "")))).strip()


def _classes(c) -> list:
    return c["props"].get("elem_classes") or []


def _subhead(c) -> str | None:
    if c["type"] != "html":
        return None
    v = str(c["props"].get("value") or "")
    if "nx-subhead" in _classes(c) or "nx-subbar" in v:
        m = re.search(r'class="nx-subbar"[^>]*>(.*?)</span>', v)
        return _text(m.group(1) if m else v) or None
    return None


def _trim(c) -> dict:
    p = {k: v for k, v in c["props"].items() if k in KEEP and v is not None}
    if p.get("type") == "password":
        p["value"] = ""
    if isinstance(p.get("info"), str):
        p["info"] = p["info"].strip()
    return {"t": c["type"], "p": p}


class _Builder:
    def __init__(self, payload):
        self.cfg = payload["config"]
        self.comps = {c["id"]: c for c in self.cfg["components"]}
        self.placed: set[int] = set()
        self.picker_of: dict[int, int] = {}
        self._pickers()

    # pickable textboxes carry a hidden 📁 button; the desktop shell's open panel replaces its click
    def _pickers(self):
        fns = {f["id"]: f for f in self._payload_functions()}
        for f in fns.values():
            for target, event in f.get("targets") or []:
                c = self.comps.get(target)
                if c and event == "click" and "nx-pk-go" in _classes(c) and f["outputs"]:
                    self.picker_of[f["outputs"][0]] = target

    def _payload_functions(self):
        return self.payload["functions"] if hasattr(self, "payload") else []

    def comp(self, i):
        return self.comps.get(i)

    def leaves(self, node):
        if not node.get("children"):
            return [node["id"]]
        return [x for k in node["children"] for x in self.leaves(k)]

    def find(self, pred, node=None):
        node = node or self.cfg["layout"]
        c = self.comps.get(node["id"])
        if c and pred(c):
            return node
        for k in node.get("children", []):
            r = self.find(pred, k)
            if r:
                return r
        return None


def _section(title_src: str, sid: str):
    title, hint = SECTIONS.get(title_src) or SUBHEADS.get(title_src.lower()) or (title_src.title(), title_src)
    return {"key": sid, "title": title, "hint": hint, "source": title_src, "pages": [], "outputs": []}


def _page(title=""):
    return {"title": title, "items": []}


def build(payload: dict) -> dict:
    B = _Builder(payload)
    B.payload = payload
    B._pickers()
    comps, placed = B.comps, B.placed
    fns = {f["id"]: f for f in payload["functions"]}

    def skip(c) -> bool:
        cls = _classes(c)
        return (c["type"] in ("state", "timer", "form", "row", "column", "group")
                or "nx-pk-go" in cls or "nx-hidden" in cls or "nx-context-word" in cls
                or "nx-context-label" in str(c["props"].get("value") or ""))

    def recipe_part(node_path) -> bool:
        return any("nx-recipe-row" in _classes(B.comp(n) or {"props": {}}) or "nx-recipe-save" in _classes(B.comp(n) or {"props": {}})
                   for n in node_path)

    modules = []
    tabs = B.find(lambda c: c["type"] == "tabs")
    for (key, word), tab in zip(MODULES, tabs["children"]):
        tc = comps[tab["id"]]
        mod = {"key": key, "title": tc["props"].get("label", word), "tab": tab["id"], "sections": [], "stage": [],
               "bar": [], "advice": [], "primary": [], "kind": "console" if key == "manager" else "workbench"}
        state = {"section": None, "page": None, "region": "ctl", "after_acc": False}

        def new_section(src, nid):
            s = _section(src, f"{key}-{nid}")
            mod["sections"].append(s)
            state["section"], state["page"] = s, _page()
            s["pages"].append(state["page"])
            return s

        def add(i, region, depth=0):
            c = comps[i]
            placed.add(i)
            if skip(c):
                return
            cls = _classes(c)
            if "nx-adv-float" in cls:
                mod["advice"].append(i)
                return
            if "nx-recipe-feedback" in cls:
                mod["bar"].append(i)
                return
            if region == "out":
                mod["stage"].append(i)
                return
            pr = c["props"]
            if (region == "ctl" and depth == 0 and state["after_acc"] and mod["kind"] == "workbench"
                    and ((c["type"] == "button" and pr.get("variant") in ("primary", "stop"))
                         or (pr.get("visible") is False and c["type"] in ("button", "textbox")))):
                mod["primary"].append(i)
                return
            sec = state["section"] or new_section("General", f"g{i}")
            if region == "secout" and mod["kind"] == "workbench":
                sec["outputs"].append(i)
                return
            if c["type"] in OUTPUT_TYPES and not _subhead(c) and c["props"].get("interactive") is not True:
                sec["outputs"].append(i)
            else:
                state["page"]["items"].append(i)

        def walk(node, path=(), depth_acc=0):
            c = comps.get(node["id"])
            t = c["type"] if c else None
            if c is None:
                for k in node.get("children", []):
                    walk(k, path, depth_acc)
                return
            cls = _classes(c)
            if t == "column" and "nx-out" in cls:
                prev = state["region"]
                state["region"] = "out" if depth_acc == 0 else "secout"
                for k in node.get("children", []):
                    walk(k, path + (node["id"],), depth_acc)
                state["region"] = prev
                return
            if t == "row" and ("nx-recipe-row" in cls or "nx-recipe-save" in cls):
                for i in B.leaves(node):
                    placed.add(i)
                    if not skip(comps[i]):
                        mod["bar"].append(i)
                return
            if t == "accordion":
                label = c["props"].get("label") or ""
                placed.add(node["id"])
                if label in COMPOSER_SECTIONS:
                    for i in B.leaves(node):
                        placed.add(i)
                        mod.setdefault("composer", []).append(i)
                    return
                if label in NESTED_AS_PAGES:
                    for k in node.get("children", []):
                        walk(k, path + (node["id"],), depth_acc)
                    return
                if depth_acc == 0 or (state["section"] and state["section"]["source"] in NESTED_AS_PAGES):
                    saved = dict(state)
                    region = state["region"]
                    state["region"] = "ctl"
                    sec = new_section(label, node["id"])
                    sec["origin"] = region
                    sec["accordion"] = node["id"]
                    for k in node.get("children", []):
                        walk(k, path + (node["id"],), depth_acc + 1)
                    state.update(region=region, section=saved["section"], page=saved["page"])
                    if depth_acc == 0 and region == "ctl":
                        state["after_acc"] = True
                    if saved["section"] is None:
                        state["section"] = None
                    return
                # a nested accordion is a page of the open section
                page = _page(SECTIONS.get(label, (label,))[0])
                page["accordion"] = node["id"]
                state["section"]["pages"].append(page)
                prev_page = state["page"]
                state["page"] = page
                for k in node.get("children", []):
                    walk(k, path + (node["id"],), depth_acc + 1)
                state["page"] = prev_page if prev_page is not None else page
                # following leaves continue on a fresh page of the parent
                cont = _page()
                state["section"]["pages"].append(cont)
                state["page"] = cont
                return
            sub = _subhead(c)
            if sub and state["region"] in ("ctl", "secout"):
                placed.add(node["id"])
                if depth_acc == 0:
                    new_section(sub, node["id"])
                    state["after_acc"] = False
                else:
                    page = _page(sub.capitalize())
                    state["section"]["pages"].append(page)
                    state["page"] = page
                return
            if node.get("children"):
                for k in node["children"]:
                    walk(k, path + (node["id"],), depth_acc)
                return
            add(node["id"], state["region"], depth_acc)

        for k in tab.get("children", []):
            walk(k, (tab["id"],))
        for s in mod["sections"]:
            s["pages"] = [p for p in s["pages"] if p["items"]] or [_page()]
        mod["sections"] = [s for s in mod["sections"] if any(p["items"] for p in s["pages"]) or s["outputs"]]
        # primary actions of the stage header: the visible primary buttons of the stage region
        pass
        modules.append(mod)
    # SALON · EVALUATION has no Gradio components: the page draws it natively, right after ATELIER
    at = next((i for i, m in enumerate(modules) if m["key"] == "atelier"), len(modules) - 1)
    modules.insert(at + 1, {"key": "salon", "title": "◉ SALON · EVALUATION", "tab": None, "sections": [], "stage": [], "bar": [],
                            "advice": [], "primary": [], "kind": "native"})
    # ATHANOR · MERGE & WSP is drawn natively too, after the analysis modules and before MANAGER
    mg = next((i for i, m in enumerate(modules) if m["key"] == "manager"), len(modules))
    modules.insert(mg, {"key": "athanor", "title": "◉ ATHANOR · MERGE & WSP", "tab": None, "sections": [], "stage": [],
                        "bar": [], "advice": [], "primary": [], "kind": "native"})

    # globals ----------------------------------------------------------------------------------------------
    def ids_of(pred):
        node = B.find(pred)
        return [i for i in B.leaves(node) if i in comps] if node else []

    def group(eid):
        return ids_of(lambda c: c["props"].get("elem_id") == eid)

    glob = {"dialogs": {}, "pops": {}}
    for c in payload["config"]["components"]:
        eid = c["props"].get("elem_id") or ""
        if c["type"] == "group" and "nx-dialog" in _classes(c):
            glob["dialogs"][eid] = _dialog(B, eid)
        if c["type"] == "group" and "nx-pop" in _classes(c):
            glob["pops"][eid] = _dialog(B, eid)
    model_row = B.find(lambda c: c["props"].get("elem_id") == "nx-model-chooser")
    bar_row = None
    def parent_of(target, node=None):
        node = node or payload["config"]["layout"]
        for k in node.get("children", []):
            if k["id"] == target:
                return node
            r = parent_of(target, k)
            if r:
                return r
    if model_row:
        bar_row = parent_of(model_row["id"])
    glob["model"] = [i for i in B.leaves(bar_row)] if bar_row else []
    course_row = B.find(lambda c: "nx-course-context" in _classes(c))
    glob["course"] = B.leaves(course_row) if course_row else []
    sources = B.find(lambda c: c["type"] == "accordion" and "nx-sources-acc" in _classes(c))
    if sources:
        sec = _section("Sources & References", f"manager-{sources['id']}")
        sec["pages"] = [{"title": "", "items": [i for i in B.leaves(sources) if comps[i]["type"] != "accordion"]}]
        modules[-1]["sections"].append(sec)
    for row in (glob["model"], glob["course"]):
        placed.update(row)
    for d in list(glob["dialogs"].values()) + list(glob["pops"].values()):
        placed.update(d["ids"])
    leftovers = [c["id"] for c in payload["config"]["components"] if c["id"] not in placed
                 and c["type"] not in ("form", "row", "column", "group", "tabs", "tabitem", "accordion", "state", "timer")]
    glob["loose"] = leftovers

    # handlers -------------------------------------------------------------------------------------------------
    deps = []
    for d in payload["config"]["dependencies"]:
        f = fns.get(d["id"], {})
        deps.append({"id": d["id"], "tg": d["targets"], "in": d["inputs"], "out": d["outputs"],
                     "after": d.get("trigger_after"), "succ": bool(d.get("trigger_only_on_success")),
                     "fail": bool(d.get("trigger_only_on_failure")), "js": d.get("js"),
                     "cancels": d.get("cancels") or [], "ed": bool(d.get("collects_event_data")),
                     "back": bool(d.get("backend_fn")), "n": f.get("name"), "g": bool(f.get("generator")),
                     "light": bool(f.get("local") or f.get("native_advisor")), "mod": f.get("module", "")})
    out = {"version": 2,
           "comps": {str(i): _trim(c) for i, c in comps.items() if c["type"] not in ("form", "row", "column")},
           "pickers": _picker_modes(B),
           "modules": modules, "globals": glob, "deps": deps,
           "tables": payload.get("ui_tables", {}), "qp": {"table": payload.get("qp_table", {}), "groups": payload.get("qp_groups", [])}}
    # containers matter only where something can hide them: hidden at start, or a handler's output
    driven = {o for d in payload["config"]["dependencies"] for o in d.get("outputs") or []}
    for c in payload["config"]["components"]:
        t = c["type"]
        if t == "accordion":
            out["comps"][str(c["id"])]["kids"] = [i for i in B.leaves(_node(payload, c["id"]))]
        elif t in ("row", "column", "group") and (c["props"].get("visible") is False or c["id"] in driven):
            node = _node(payload, c["id"])
            if node is None:
                continue
            out["comps"][str(c["id"])] = {"t": t, "p": {"visible": c["props"].get("visible") is not False},
                                          "kids": [i for i in B.leaves(node)]}
    return out


def _picker_modes(B) -> dict:
    """Each pickable field: what the open panel offers (files, folders or both) and whether it names a model."""
    try:
        from ..ui import pickers as P
        mode_for, model_fields = P._mode_for, P.MODEL_FIELDS
    except Exception:
        mode_for, model_fields = (lambda _l: "any"), ()
    out = {}
    for tid in B.picker_of:
        lab = str(B.comps[tid]["props"].get("label") or "")
        out[str(tid)] = {"mode": mode_for(lab) or "any", "model": lab.startswith(model_fields) if model_fields else False}
    return out


def _node(payload, target):
    def walk(n):
        if n["id"] == target:
            return n
        for k in n.get("children", []):
            r = walk(k)
            if r:
                return r
    return walk(payload["config"]["layout"])


def _dialog(B, eid):
    node = B.find(lambda c: c["props"].get("elem_id") == eid)
    pages, page = [], {"title": "", "items": []}
    pages.append(page)
    def walk(n, depth=0):
        c = B.comps.get(n["id"])
        if c and c["type"] == "accordion" and depth:
            nonlocal page
            page = {"title": c["props"].get("label") or "", "items": [], "accordion": n["id"]}
            pages.append(page)
            for k in n.get("children", []):
                walk(k, depth + 1)
            page = {"title": "", "items": []}
            pages.append(page)
            return
        if n.get("children"):
            for k in n["children"]:
                walk(k, depth + 1)
            return
        if c and c["type"] not in ("state", "timer") and "nx-pk-go" not in _classes(c):
            page["items"].append(n["id"])
    walk(node)
    return {"ids": B.leaves(node), "pages": [p for p in pages if p["items"]]}


def host_payload(payload: dict) -> dict:
    """What the host keeps of the layout snapshot: handler metadata and component props. Page-only parts (layout
    tree, API descriptions, CSS, long HTML values) are dropped and recipe field lists repeated across handlers are
    stored once, so the host parses about a fifth of the snapshot and never holds the rest."""
    comps = []
    for c in payload["config"]["components"]:
        p = c.get("props") or {}
        if c["type"] in ("html", "markdown") and isinstance(p.get("value"), str) and len(p["value"]) > 2048:
            p = {k: v for k, v in p.items() if k != "value"}
        comps.append({"id": c["id"], "type": c["type"], "props": p})
    banks: dict[str, str] = {}
    field_banks: dict[str, list] = {}
    for f in payload["functions"]:
        course = f.get("course")
        if course and isinstance(course.get("fields"), list):
            k = json.dumps(course["fields"], sort_keys=True)
            ref = banks.setdefault(k, str(len(banks)))
            field_banks.setdefault(ref, course["fields"])
            f["course"] = {**{a: b for a, b in course.items() if a != "fields"}, "fields_ref": ref}
    return {"functions": payload["functions"], "config": {"components": comps}, "course_field_banks": field_banks,
            "native_advisors": payload.get("native_advisors", {}), "ui_tables": payload.get("ui_tables", {}),
            "qp_table": payload.get("qp_table", {}), "qp_groups": payload.get("qp_groups", [])}


def _key() -> str:
    import hashlib
    from .. import ui_host
    own = hashlib.sha1(Path(__file__).read_bytes() + Path(__file__).with_name("legacy_css.py").read_bytes()).hexdigest()[:8]
    return f"{ui_host.fingerprint()}-{own}"   # a schema.py edit rebuilds the cache too


def files() -> tuple[bytes, dict, bytes]:
    """(page schema JSON, host payload, legacy CSS) for the current layout, from cache or built once from the
    snapshot. The page schema stays bytes: the page parses it, the host only serves it."""
    from .. import ui_host
    from .legacy_css import extract
    key = _key()
    d = paths.SETTINGS_DIR
    sch, host, css = d / f"lean-schema-{key}.json", d / f"lean-host-{key}.json", d / f"lean-legacy-{key}.css"
    if not (sch.is_file() and host.is_file() and css.is_file()):
        payload = ui_host.snapshot()
        data = build(payload)
        data["fingerprint"] = key
        d.mkdir(parents=True, exist_ok=True)
        compact = dict(ensure_ascii=False, separators=(",", ":"))
        for target, text in ((sch, json.dumps(data, **compact)), (css, extract(payload.get("css") or "")),
                             (host, json.dumps(host_payload(payload), **compact))):
            tmp = target.with_suffix(".tmp")
            tmp.write_text(text, encoding="utf-8")
            tmp.replace(target)
        del payload, data
        for pat in ("lean-schema-*.json", "lean-host-*.json", "lean-legacy-*.css"):
            for old in d.glob(pat):
                if old not in (sch, host, css):
                    old.unlink(missing_ok=True)
    return sch.read_bytes(), json.loads(host.read_bytes()), css.read_bytes()


def frontend() -> dict:
    """The page schema as a dict (debugging and tests)."""
    return json.loads(files()[0])


if __name__ == "__main__":
    import sys
    p = json.loads(Path(sys.argv[1]).read_text())
    d = build(p)
    for m in d["modules"]:
        print("==", m["title"], "stage", m["stage"], "bar", m["bar"], "advice", m["advice"], "composer", m.get("composer"))
        for s in m["sections"]:
            print("  ", s["key"], s["title"], "|", s["hint"][:50], "| pages", [(pg["title"], len(pg["items"])) for pg in s["pages"]], "outputs", s["outputs"], s.get("origin", ""))
    g = d["globals"]
    print("model", g["model"]); print("course", g["course"]); print("loose", g["loose"])
    for k, v in g["dialogs"].items():
        print("dialog", k, [(pg["title"], len(pg["items"])) for pg in v["pages"]])
    for k, v in g["pops"].items():
        print("pop", k, [(pg["title"], len(pg["items"])) for pg in v["pages"]])
    print(len(json.dumps(d)) // 1024, "KiB")
