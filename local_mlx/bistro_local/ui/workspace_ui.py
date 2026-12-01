"""A single model workspace, metadata discovery and global utility dialogs."""
from __future__ import annotations

import functools
import hashlib
import html
import inspect
import json
from pathlib import Path
import time
from types import SimpleNamespace

from ..lean import registry as gr
from ..lean.registry import Form

from .. import paths, workspace as W, inference_metadata as M, progress as P, statefiles
from . import frame

HINTS = {"Active Model": "One model for inference, tuning and interpretability. Library bookmarks do not download weights.",
         "Parameter Size (B)": "Billions of parameters. An unknown count is excluded when a size ceiling is set; estimates from repository names are identified as estimates.",
         "Inference Parameters": "Controls inferred from this repository's code/config/examples. Sources and inferred bounds are shown; repository code is parsed, not executed, for inspection."}


def local(kind):
    def mark(fn):
        fn._bistro_light = kind
        return fn
    return mark


SMALL_MENU = 'Eclectic small-model menu'


def choices():
    from .. import imports as IM
    result = [(i.get("name", i["id"]), i["id"]) for i in W.library() if i.get("kind") in ("model", "adapter")]
    # Importing imports.py is lightweight; existing locally registered paths are metadata, not copies.
    try:
        for i in IM.library():
            path=i.get('path','');kind=i.get('kind','model')
            if kind in ("model", "adapter") and path and not any(v == path for _, v in result):
                result.append((i.get('name',Path(path).name),path))
    except (AttributeError, TypeError):
        pass
    # The built-in list was chosen for the free CPU Space: a small, eclectic menu, shown under its own heading
    for name,repo in statefiles.read(paths.SETTINGS_DIR/'model-catalog.json').get('models',[]):
        if not any(v==repo for _,v,*_ in result):result.append((name,repo,SMALL_MENU))
    return result


def badge():
    active = W.active()
    runtime = W.runtime_state()
    import psutil
    if not runtime.get('pid') or not psutil.pid_exists(runtime['pid']):runtime={}
    if not active.get('id'):
        return ''
    state = runtime.get("runtime", "selected · not loaded") if any(ref in [runtime.get("repo"),runtime.get("path"),*runtime.get("protected_paths",[])] for ref in (active.get("repo"),active.get("id"))) else "selected · not loaded"
    title=html.escape(runtime.get('summary','One model shared across every module'),quote=True)
    return f'<div class="nx-workspace-badge" title="{title}"><strong>{html.escape(active.get("name", ""))}</strong> · {html.escape(state)} · <code>{html.escape(active.get("id", ""))}</code></div>'


def parameter_html(meta):
    fields = []
    for p in meta.get("controls", []):
        name, value = html.escape(p["name"]), p["default"]
        common = f'data-model-param="{name}" aria-label="{name}"'
        if p.get("choices"):
            control = f'<select {common}>' + ''.join(f'<option {"selected" if v == value else ""}>{html.escape(str(v))}</option>' for v in p["choices"]) + '</select>'
        elif p["kind"] == "bool":
            control = f'<input type="checkbox" {common} {"checked" if value else ""}>'
        elif p["kind"] in ("int", "float"):
            bounds = ''.join(f' {k}="{p[k]}"' for k in ("minimum", "maximum") if k in p).replace("minimum=", "min=").replace("maximum=", "max=")
            control = f'<input type="number" {common} value="{value}" step="{p.get("step", "any")}"{bounds}>'
            if 'minimum' in p and 'maximum' in p:
                control+=f'<input type="range" data-param-range="{name}" aria-label="{name} slider" min="{p["minimum"]}" max="{p["maximum"]}" step="{p.get("step",.01)}" value="{value}">'
        else:
            control = f'<input type="text" {common} value="{html.escape(str(value), quote=True)}">'
        source = html.escape(str(p["source"]) + (f':{p["line"]}' if p.get("line") else ""))
        hint = f'{meta.get("repo", "")} · {source}'
        hint+=' · code/config default: '+str(p.get('code_default',p['default']))
        if p.get('range_source'):hint+=' · '+p['range_source']
        if 'recommended' in p:hint+=' · example recommendation: '+str(p['recommended'])+' ('+p.get('recommendation_source','')+')'
        fields.append(f'<label title="{html.escape(hint, quote=True)}">{name}{control}<small>{source}</small></label>')
    recs = [f'{html.escape(k)} = {html.escape(str(v["default"]))} <small>({html.escape(v["source"])})</small>' for k,v in meta.get("recommendations", {}).items() if k in M.STANDARD]
    return ('<div class="nx-model-evidence">' + html.escape(meta.get("repo", "")) + ' · ' + html.escape(str(meta.get("revision", ""))) +
            ('<br>' + ' · '.join(recs) if recs else '') + '</div><div class="nx-param-grid">' + ''.join(fields) + '</div>')


def model_values(state, roles):
    values = []
    for role in roles:
        if role == "inference_repo": value = state.get("id", "")
        elif role == "model_name": value = state.get("repo", "")
        else: value = state.get("repo", "")
        values.append(gr.update(value=value))
    return values


def select_values(repo, roles):
    if not str(repo or '').strip():return [gr.skip()]*(len(roles)+3)
    state = W.select(repo)
    try:
        with P.operation('Inspect model metadata',paths.SETTINGS_DIR/'model_metadata',model=state['repo'],foreground=False):
            P.update(phase='Reading source, configuration and model card',detail=state['repo'])
            meta = M.inspect_repo(state["repo"])
    except Exception as exc:
        meta = {"repo": state["repo"], "controls": [], "recommendations": {}, "revision": f"Metadata unavailable: {type(exc).__name__}"}
    parameters = {p["name"]: p.get("recommended", p["default"]) for p in meta.get("controls", [])}
    parameters.update({k:v for k,v in state.get('parameters',{}).items() if k in parameters})
    W.set_parameters(parameters)
    # The rendered defaults are exactly the values that will be used, including author's README recommendations.
    for p in meta.get("controls", []):p['code_default']=p['default'];p["default"] = parameters[p["name"]]
    return [badge(), *model_values(state, roles), parameter_html(meta), json.dumps(parameters)]


def poll_values(previous, roles):
    state = W.active()
    entries = choices()
    fingerprint = hashlib.sha256(json.dumps([state.get('id'), entries], sort_keys=True).encode()).hexdigest()
    if fingerprint == previous:
        return [gr.skip() for _ in range(len(roles)+3)]
    return [gr.update(choices=entries, value=state.get("id") or None), badge(), *model_values(state, roles), fingerprint]


def search_values(values):
    from ..hub_catalog import Search, search
    keys = ["query", "kind", "task", "author", "format", "min_parameters_b", "max_parameters_b", "max_download_gb",
            "library", "family", "relation", "base_model", "quantization", "languages", "dataset", "tags", "sort", "limit"]
    options = Search(**dict(zip(keys, values)))
    with P.operation('Search Hub metadata',paths.SETTINGS_DIR):
        P.update(phase='Filtering metadata · no weights downloaded',detail=options.query)
        found = search(options)
    rows = [[e["id"], e.get("parameters",0)/1e9 or 'unknown', e.get("download_bytes",0)/1e9 or 'unknown', e.get("library",""), e.get("relation","")+' · '+e.get('relation_source',''), e.get('parameters_source',''),', '.join(e.get('tags',[])[:8])] for e in found]
    return rows, gr.update(choices=[e["id"] for e in found], value=found[0]["id"] if found else None), f'{len(found)} matching metadata entries · no weights downloaded'


def add_values(repo, kind):
    from ..hub_catalog import inspect as info
    try: metadata = info(repo, kind)
    except Exception: metadata = {}
    W.add(repo, kind, metadata=metadata)
    return gr.update(choices=choices(), value=repo if kind != "dataset" else W.active().get("id")), f"Added locally: {repo} · weights were not downloaded"


def local_models(pick=False):
    from .. import imports as IM
    if pick:
        path=IM.pick('folder','Choose a local checkpoint or adapter folder','')
        if path:
            item=IM.remember(path,source='workspace')
            if item:W.add(path,item.get('kind','model'),base=item.get('base',''))
    else:IM.scan()
    return gr.update(choices=choices()),'Local model locations indexed in place; nothing copied'


def move(comp, parent):
    old = getattr(comp, "parent", None)
    if old and comp in old.children:
        old.children.remove(comp)
    comp.parent = parent
    parent.children.append(comp)


def hide(comp):
    if comp is not None:
        comp.visible = False
        comp.constructor_args["visible"] = False


def build(bw, tw, sw, nw, aw=None,mw=None):
    ui = SimpleNamespace()
    linked = [(bw.custom_repo,"inference_repo"), (tw.custom_repo,"training_repo"), (sw.base,"subject"), (nw.base,"subject")]
    if aw is not None: linked.append((aw.model,"model_name"))
    if mw is not None:linked.append((mw.base,'subject'))
    roles = [r for _,r in linked]
    state = W.active()
    ui.linked=linked
    ui.runtime_components=[getattr(bw,key) for key in ('dtype_choice','quant_choice','load_mode','attn_impl','rope_mode','rope_factor')]
    with gr.Group(elem_id="nx-shared-model"):
        with gr.Row() as row:
            gr.HTML('<span class="nx-context-label">Menu</span>',elem_classes=['nx-context-word'])
            ui.model = gr.Dropdown(choices=choices(), value=state.get("id") or None, allow_custom_value=True,
                                  label="Menu", show_label=False, container=False,
                                  elem_id="nx-model-chooser", scale=6,min_width=260)
            ui.search = gr.Button("Add model…", elem_id="nx-search-action", min_width=90, scale=0)
            ui.add = gr.Button("Add to Menu", elem_id="nx-save-action",visible=False)
            for c, id in ((bw.load_btn,"load"),(bw.unload_btn,"unload")):
                c.elem_id = "nx-"+id+"-action"; c.elem_classes=['nx-menu-action'];c.value='Load model' if id=='load' else 'Unload'
                c.scale=0;c.min_width=100 if id=='load' else 76
                if id=='load':c.interactive=bool(state.get('id'))
                c.constructor_args.update(elem_id=c.elem_id,elem_classes=c.elem_classes,value=c.value,scale=c.scale,min_width=c.min_width,interactive=c.interactive)
                move(c,row)
            ui.details=gr.Button('Model…',elem_id='nx-setup-action',scale=0,min_width=76)
            ui.folder = gr.Button("Files", elem_id="nx-folder-action", min_width=64, scale=0)
            ui.progress = gr.Button("Activity", elem_id="nx-progress-action", min_width=72, scale=0)
        with gr.Row(elem_classes=['nx-course-context']) as ui.course_anchor:
            gr.HTML('<span class="nx-context-label">Course</span>',elem_classes=['nx-context-word'])
        ui.badge = gr.HTML('',visible=False)
        with gr.Group(elem_id='nx-model-dialog',elem_classes=['nx-dialog']) as setup:
            gr.HTML('<div class="nx-dialog-title">Model · execution settings</div><button data-nx-close class="nx-dialog-close" aria-label="Close model settings">×</button>')
            with gr.Row() as settings:
                for key in ("dtype_choice","quant_choice","load_mode","attn_impl","rope_mode","rope_factor"):
                    c=getattr(bw,key,None)
                    if c is not None: move(c,settings)
            composer=bw.qp_on.parent
            while composer is not None and not isinstance(composer,gr.Accordion):composer=composer.parent
            if composer is not None:move(composer,setup)
            ui.parameters = gr.HTML('<div class="nx-model-evidence">Choose a model from the Menu to inspect its own inference controls.</div>')
            ui.param_json = gr.Textbox(value="{}", elem_classes=["nx-hidden"],elem_id="nx-model-parameters")
    for c in (bw.model_choice,bw.custom_repo,bw.model_status,tw.model_choice,tw.custom_repo,tw.hotswap_btn,tw.hotswap_src,sw.base,sw.load_base_btn,nw.base,nw.load_base_btn): hide(c)
    old=bw.custom_repo.parent
    while old is not None and not isinstance(old,gr.Column):old=old.parent
    if old:
        for c in old.children:
            if isinstance(c,gr.HTML) and 'model &amp; architecture' in str(c.value).lower():hide(c)
            elif isinstance(c,gr.HTML) and 'model & architecture' in str(c.value).lower():hide(c)
    def empty_layout(block):
        if not isinstance(block,(gr.Row,gr.Column,Form,gr.Group)):return not getattr(block,'visible',True)
        children=getattr(block,'children',[])
        empty=all(empty_layout(c) for c in children)
        if empty:hide(block)
        return empty
    if old:
        for child in old.children:
            if isinstance(child,(gr.Row,Form)):empty_layout(child)
    if aw:
        hide(aw.model); hide(aw.swap)
    if mw:
        hide(mw.base);hide(mw.load_btn)
    for c,_ in linked:
        c.value=state.get("id" if c is bw.custom_repo else "repo","")
    ui.search.click(None,None,None,js="()=>window.bistroOpen('nx-discovery-dialog')",api_name=False)
    ui.progress.click(None,None,None,js="()=>window.bistroOpen('nx-operation-dialog')",api_name=False)
    ui.folder.click(local("folder")(W.open_storage),None,None,api_name="open_storage",show_progress="hidden")
    @local("select")
    def selected(repo):
        if not repo:return [gr.skip() for _ in range(len(roles)+3)]
        return select_values(repo,roles)
    selected._bistro_roles=roles
    ui.model.change(selected,ui.model,[ui.badge,*[c for c,_ in linked],ui.parameters,ui.param_json],api_name="workspace_select",show_progress="hidden")
    selected_event=ui.model.change(local('menu_enabled')(lambda repo:gr.update(interactive=bool(repo))),ui.model,bw.load_btn,api_name=False,show_progress='hidden',queue=False)
    ui.details.click(selected,ui.model,[ui.badge,*[c for c,_ in linked],ui.parameters,ui.param_json],api_name=False,show_progress='hidden').success(None,None,None,js="()=>window.bistroOpen('nx-model-dialog')",api_name=False,queue=False)
    ui.param_json.change(local("parameters")(W.set_parameters),ui.param_json,None,api_name="workspace_parameters",show_progress="hidden")
    runtime=[bw.dtype_choice,bw.quant_effective,bw.load_mode,bw.attn_impl,bw.rope_mode,bw.rope_factor]
    for c in runtime:
        c.change(local('runtime_options')(W.set_runtime),runtime,None,show_progress='hidden',api_name=False,queue=False)
    @local("add")
    def saved(repo): return add_values(repo,"model")[0]
    ui.add.click(saved,ui.model,ui.model,api_name="library_add",show_progress="hidden")
    last=gr.State("")
    @local("library_poll")
    def poll(previous): return poll_values(previous,roles)
    poll._bistro_roles=roles
    outputs=[ui.model,ui.badge,*[c for c,_ in linked],last]
    gr.Timer(2).tick(poll,last,outputs,queue=False,show_progress="hidden",api_name=False)
    # Metadata search belongs to the shared chooser, never a separate module tab.
    with gr.Group(elem_id="nx-discovery-dialog",elem_classes=["nx-dialog"]):
        gr.HTML('<div class="nx-dialog-title">Add to the Menu · Hugging Face and local models</div><button data-nx-close class="nx-dialog-close" aria-label="Close model browser">×</button>')
        with gr.Row():
            scan_local=gr.Button('Find models on this computer')
            pick_local=gr.Button('Add local folder…')
        with gr.Row():
            query=gr.Textbox(label="Search",placeholder="Checkpoint, specialization, author or family",scale=4)
            kind=gr.Dropdown(["model","adapter","dataset"],value="model",label="Kind",scale=1)
            task=gr.Textbox(label="Task",placeholder="text-generation / image-text-to-text",scale=2)
            author=gr.Textbox(label="Author",scale=2)
            fmt=gr.Dropdown(["all","mlx","gguf","safetensors"],value="all",label="Format",scale=1)
        with gr.Row():
            lo=gr.Number(value=0,minimum=0,label="Min parameters (B)")
            hi=gr.Number(value=0,minimum=0,label="Max parameters (B)",info="0 = no ceiling; unknown sizes excluded with a ceiling")
            size=gr.Number(value=0,minimum=0,label="Max download (GB)")
            library=gr.Textbox(label="Library / framework",placeholder="transformers / mlx / peft")
            family=gr.Textbox(label="Model family",placeholder="llama / qwen2 / zarya")
        with gr.Row():
            relation=gr.Dropdown(["","base","fine-tune","adapter","quantized","merge"],value="",label="Relation")
            base=gr.Textbox(label="Base model",placeholder="owner/base-checkpoint")
            quant=gr.Textbox(label="Quantization",placeholder="4bit / Q4_K_M / awq")
            languages=gr.Textbox(label="Languages",placeholder="en, ru")
            dataset=gr.Textbox(label="Dataset association")
        with gr.Row():
            tags=gr.Textbox(label="Additional tags",scale=3)
            sort=gr.Dropdown(["downloads","likes","last_modified","trending_score"],value="downloads",label="Sort")
            limit=gr.Number(value=30,minimum=1,maximum=100,label="Results")
            go=gr.Button("Search metadata",variant="primary")
        results=gr.Dataframe(headers=["repository","parameters B","repository GB","library","relation","size source","tags"],interactive=False,max_height=300,wrap=False)
        result=gr.Dropdown(label="Result",allow_custom_value=True)
        with gr.Row():
            use=gr.Button("Use selected model",variant="primary")
            bookmark=gr.Button("Add locally · no download")
        status=gr.Markdown()
    inputs=[query,kind,task,author,fmt,lo,hi,size,library,family,relation,base,quant,languages,dataset,tags,sort,limit]
    @local("search")
    def run_search(*values): return search_values(values)
    go.click(run_search,inputs,[results,result,status],api_name="hub_search_advanced",show_progress="hidden")
    @local("bookmark")
    def bookmark_result(repo,kind): return add_values(repo,kind)
    bookmark.click(bookmark_result,[result,kind],[ui.model,status],api_name="library_bookmark",show_progress="hidden")
    def use_result(repo,kind):
        if kind=="dataset": return gr.skip(),gr.update(value=repo),"Dataset selected in ATELIER"
        W.add(repo,kind)
        return gr.update(choices=choices(),value=repo),gr.skip(),"Shared model selected"
    use_result._bistro_light="use_result"
    use.click(use_result,[result,kind],[ui.model,tw.hub_dataset,status],api_name="library_use",show_progress="hidden")
    scan_local.click(local('local_scan')(lambda:local_models(False)),None,[ui.model,status],api_name='library_scan_local',show_progress='hidden')
    pick_local.click(local('local_pick')(lambda:local_models(True)),None,[ui.model,status],api_name='library_pick_local',show_progress='hidden')
    return ui,dict(linked)


def build_library_manager():
    with gr.Accordion('Local library · bookmarks and trained artifacts',open=False):
        table=gr.Dataframe(headers=['name','kind','id / local path','base'],interactive=False)
        selected=gr.Dropdown(label='Library entry',allow_custom_value=True)
        with gr.Row():
            refresh=gr.Button('Refresh library')
            remove=gr.Button('Remove bookmark')
        note=gr.Markdown('Bookmarks are local metadata. Removing one leaves every checkpoint untouched.')
    @local('library_list')
    def entries():
        items=W.library()
        return [[i.get('name',''),i.get('kind','model'),i['id'],i.get('base','')] for i in items],gr.update(choices=[i['id'] for i in items])
    @local('library_remove')
    def unbookmark(repo):
        W.remove(repo);rows,menu=entries();return rows,menu,'Removed local bookmark; files kept'
    refresh.click(entries,None,[table,selected],api_name='library_list',show_progress='hidden')
    remove.click(unbookmark,selected,[table,selected,note],api_name='library_remove',show_progress='hidden')


def build_dialogs(bw,tw):
    from . import monitor_tab,telemetry_dom
    from .. import macmon,conversation_data as C
    bw.chatbot.elem_id='nx-chat-canvas';bw.chatbot.constructor_args['elem_id']='nx-chat-canvas'
    bw.msg.lines=2;bw.msg.constructor_args['lines']=2
    row=bw.chatbot.parent
    while row is not None and 'nx-split' not in (getattr(row,'elem_classes',None) or []):row=getattr(row,'parent',None)
    if row is not None:
        row.elem_classes=list(row.elem_classes)+['nx-chat-split'];row.constructor_args['elem_classes']=row.elem_classes
    with gr.Group(elem_id="nx-monitor-dialog",elem_classes=["nx-dialog"]):
        gr.HTML('<div class="nx-dialog-title">Live system monitor</div><button data-nx-close class="nx-dialog-close" aria-label="Close monitor">×</button>')
        gr.HTML(monitor_tab.monitor_html(details=False),elem_id="nx-monitor-live")
        sample=gr.Textbox(visible=False)
        shown=gr.Checkbox(False,visible=False)
    @local("monitor")
    def monitor(visible):
        if not visible:return gr.skip()
        monitor_tab.request_speed_probe()
        return monitor_tab.monitor_html()
    gr.Timer(2).tick(monitor,shown,sample,js="()=>[!!document.querySelector('#nx-monitor-dialog.nx-open')&&!document.hidden]",queue=False,show_progress="hidden",api_name=False).then(None,sample,None,js=telemetry_dom.UPDATE,queue=False,api_name=False)
    with gr.Group(elem_id="nx-operation-dialog",elem_classes=["nx-dialog"]):
        gr.HTML('<div class="nx-dialog-title">Operation</div><button data-nx-close class="nx-dialog-close" aria-label="Close operation">×</button>')
        live=gr.HTML(P.render(),elem_id="nx-operation-live")
    @local("progress")
    def progress():return P.render()
    gr.Timer(.6).tick(progress,None,live,queue=False,show_progress="hidden",api_name=False)
    with gr.Group(elem_id="nx-quant-delete-dialog",elem_classes=["nx-dialog"]):
        gr.HTML('<div class="nx-dialog-title">Quantization complete</div><button data-nx-close class="nx-dialog-close" aria-label="Close checkpoint decision">×</button>')
        pending=gr.HTML(elem_id="nx-quant-delete-pending")
        with gr.Row():
            keep=gr.Button("Keep original",variant="primary")
            delete=gr.Button("Delete original checkpoint",variant="stop")
        decision=gr.Markdown()
    @local("quant_poll")
    def quant_poll():
        i=statefiles.read(paths.SETTINGS_DIR/'quantization-deletion.json')
        return ('<div data-pending-delete="'+html.escape(i['token'])+'">Verified quantized output: <code>'+html.escape(i['output'])+'</code><br>Delete original <code>'+html.escape(i['source'])+'</code>?</div>') if i.get('status')=='pending' else ''
    gr.Timer(1.5).tick(quant_poll,None,pending,queue=False,show_progress="hidden",api_name=False)
    keep.click(lambda:P.delete_original(False),None,decision,api_name="quant_keep_original",show_progress="hidden").success(None,None,None,js="()=>window.bistroClose('nx-quant-delete-dialog')",api_name=False)
    delete.click(lambda:P.delete_original(True),None,decision,api_name="quant_delete_original",show_progress="hidden").success(None,None,None,js="()=>window.bistroClose('nx-quant-delete-dialog')",api_name=False)
    # Training export is part of the conversation, with explicit template/method provenance.
    with gr.Group(elem_id="nx-dataset-dialog",elem_classes=["nx-dialog"]):
        gr.HTML('<div class="nx-dialog-title">Conversation → training dataset</div><button data-nx-close class="nx-dialog-close" aria-label="Close dataset export">×</button>')
        with gr.Row():
            method=gr.Radio(["SFT","CPT"],value="SFT",label="Method")
            fmt=gr.Radio(["JSONL","CSV"],value="JSONL",label="Format")
            template=gr.Dropdown(list(C.TEMPLATES),value="Model native",label="Chat template",info="Hover the template description below for associated families and method.")
        description=gr.Markdown(C.TEMPLATES['Model native'][1])
        dest=gr.Textbox(value=str(paths.DATASETS/'conversations'),label="Destination folder")
        export=gr.Button("Create dataset · add to library",variant="primary")
        out=gr.File(label="Training dataset")
        status=gr.Markdown()
    def export_data(history,method,fmt,template,dest,system_prompt=""):
        from ..tools import CHAT
        path,note=C.export(history,method,fmt,template,dest,tools=CHAT.tools(),system_prompt=system_prompt)
        return path,note,gr.update(value=path),*[gr.update(value=v) for v in C.training_setup(method,template)]
    export.click(export_data,[bw.raw_history,method,fmt,template,dest,bw.system_prompt],[out,status,tw.hub_dataset,tw.trainer_type,tw.source_type,tw.custom_tpl,tw.chat_template_mode],api_name="conversation_dataset",show_progress="hidden")
    template.change(local('template_description')(lambda s:C.TEMPLATES[s][1]),template,description,show_progress="hidden",api_name=False)
    target=bw.chatbot.parent; parent=target.parent
    with target:
        data_btn=gr.Button("Conversation → dataset",elem_id="nx-data-action",min_width=170,scale=0)
    target.parent=parent
    data_btn.click(None,None,None,js="()=>window.bistroOpen('nx-dataset-dialog')",api_name=False)


def install_advisor():
    from bistro.ui import advisor as A
    if getattr(A,'_local_metadata_rules',False):return
    original=A.bistro_rules
    def rules(advisor,names):
        original(advisor,names)
        advisor.rules=[r for r in advisor.rules if r[2].__name__ not in ('qwen3','model_defaults')]
        @advisor.rule('__model__','model_choice','custom_repo')
        def authors(v):
            state=W.active();repo=state.get('repo','')
            if not repo:return []
            cache=paths.SETTINGS_DIR/'model_metadata'/(hashlib.sha256(repo.encode()).hexdigest()+'.json')
            meta=statefiles.read(cache)
            if meta.get('repo')!=repo:return []
            return [A.Tip(f'{repo}: author-provided {key}',f'{e["source"]}:{e.get("line",0)}',
                          'no_repeat_ngram' if key=='no_repeat_ngram_size' else key,e['default'])
                    for key,e in meta.get('recommendations',{}).items() if key in M.STANDARD]
    A.bistro_rules=rules;A._local_metadata_rules=True


def wire_operations(demo,linked,runtime_controls=None):
    """Reuse original handlers, enforce the shared model, publish progress and register completed artifacts."""
    from ..dual import DUAL
    W.install_subject_access()
    from bistro import trainer as TR
    callback=TR._LiveStreamCallback
    if not getattr(callback,'_workspace_progress',False):
        original=callback.on_step_end
        def step(self,args,state,control,**kw):
            P.update(phase='Training',completed=state.global_step,total=state.max_steps,unit='steps',destination=args.output_dir)
            return original(self,args,state,control,**kw)
        callback.on_step_end=step;callback._workspace_progress=True
        saved=callback.on_save
        def checkpoint(self,args,state,control,**kw):
            result=saved(self,args,state,control,**kw)
            from .. import projects
            path=Path(args.output_dir)/f'checkpoint-{state.global_step}'
            if path.is_dir():projects.capture('atelier','Saved training checkpoint',{'step':state.global_step},[{'path':str(path),'kind':'checkpoint'}])
            return result
        callback.on_save=checkpoint
    original_load=DUAL.load
    if not getattr(DUAL,'_workspace_wrapped',False):
        def load(*a,**k):
            state=W.active()
            from ..library import using_inference_request
            managed=using_inference_request()
            if not managed and k.get('load_mode','').startswith('MLX (auto') and state.get('repo'):
                try:meta=M.inspect_repo(state['repo'])
                except Exception:meta={}
                if meta.get('custom_generation') and meta.get('controls'):
                    from ..dual import GPU_MODE
                    k['load_mode']=GPU_MODE
                    P.update(phase='Using checkpoint-specific generation',detail='Custom inference parameters run through the checkpoint’s Torch implementation; attention remains measured adaptively.')
            b=original_load(*a,**k);W.apply_to_bundle(b)
            if managed:return b
            W.update_runtime({name:k[name] for name in W.RUNTIME_FIELDS if name in k})
            if getattr(b,'runtime','').startswith('torch') and getattr(b,'quant_mode','none') not in ('none','') and not getattr(b,'_workspace_artifact_saved',False):
                from ..quantized_artifacts import torch_save
                try:
                    saved=torch_save(b)
                    if saved:b._workspace_artifact_saved=str(saved)
                except Exception as exc:
                    b._workspace_export_note=f'Quantized in RAM; original retained because checkpoint export failed: {type(exc).__name__}: {exc}'
                    P.update(detail=b._workspace_export_note,phase='Quantized in RAM · source retained')
            return b
        DUAL.load=load;DUAL._workspace_wrapped=True
    roles={c._id:r for c,r in linked.items()}
    runtime_roles={c._id:name for name,c in (runtime_controls or {}).items()}
    for bf in demo.fns.values():
        bf.show_progress='hidden'
        fn=bf.fn
        if fn is None or getattr(fn,'_bistro_light',None) or getattr(fn,'_workspace_action',False):continue
        name=bf.name
        long=any(k in name.lower() for k in ('on_load','on_chat_generate','run_cpu_training','convert','prequant','train','on_eval','on_probe','on_read','on_reconstruct','export_data','on_fit','on_collect','on_compare','on_scan','on_discover','on_predict','run_workflow'))
        def wrap(fn,bf,name,long):
            @functools.wraps(fn)
            def run(*args,**kwargs):
                args=list(args);state=W.active()
                if name in ('on_load_model','on_chat_generate','run_cpu_training') and not state.get('id'):
                    raise ValueError('Select a model from the Menu first.')
                if name in ('on_load_model','on_chat_generate'):
                    paths.require_download_confirmed(state.get('repo') or state.get('id'))
                if state.get('repo'):
                    for i,c in enumerate(bf.inputs):
                        if c._id in roles and i<len(args):args[i]=state.get('id' if roles[c._id]=='inference_repo' else 'repo','')
                        elif c._id in runtime_roles and i<len(args) and name!='on_load_model':
                            args[i]=state.get('runtime_options',{}).get(runtime_roles[c._id],args[i])
                from .. import projects
                course=projects.get()
                before=time.time();dest=paths.ADAPTERS if 'train' in name.lower() else paths.folder('quantized') if 'quant' in name.lower() else Path(course['folder']) if 'chat' in name.lower() and course and course.get('autosave') else paths.DATASETS/'conversations' if name=='export_data' else paths.HUB if name=='on_load_model' else ''
                labels={'on_load_model':'Load selected model','on_chat_generate':'Generate reply','run_cpu_training':'Fine-tune selected model','export_data':'Conversation → training data','on_quantize':'Quantize selected model','train':'Train on MLX','convert':'Convert / quantize model'}
                if long:P.start(labels.get(name,name.removeprefix('on_').replace('_',' ').capitalize()),dest,model=state.get('id',''),runtime=state.get('runtime_options',{}).get('load_mode',''),foreground=name!='on_chat_generate')
                try:
                    result=fn(*args,**kwargs)
                except BaseException as e:
                    if long:P.update(status='error',phase='Failed',detail=str(e)[:500])
                    raise
                def finished():
                    if 'train' in name.lower():W.trained_artifacts_since(before,state.get('repo',''),'mlx' if 'mlx' in str(fn.__module__) else 'torch')
                    if any(word in name.lower() for word in ('quantize','convert')):
                        from ..quantized_artifacts import torch_save
                        cur=DUAL.current
                        if cur and getattr(cur,'runtime','').startswith('torch'):
                            try:torch_save(cur)
                            except Exception as exc:
                                cur._workspace_export_note=f'Original retained: {type(exc).__name__}: {exc}'
                                P.update(detail=cur._workspace_export_note)
                        for root in (paths.MLX_DIR,paths.folder('quantized')):
                            for p in root.iterdir():
                                if p.is_dir() and (p/'bistro_complete.json').exists() and any(f.stat().st_mtime>=before for f in p.glob('*.safetensors')):
                                    P.pending_delete(state.get('repo',''),p)
                    cur=DUAL.current
                    runtime={'repo':getattr(cur,'repo_id',''),'runtime':W.runtime_label(cur), 'pid':__import__('os').getpid()}
                    if cur:
                        runtime['summary']=cur.summary()+'\n'+getattr(cur,'_workspace_export_note','')
                        runtime['protected_paths']=[cur.repo_id,getattr(cur,'_workspace_id',''),*getattr(cur,'active_adapters',[])]
                    import sys
                    mlx_chat=sys.modules.get('bistro_local.mlx_chat')
                    if cur and mlx_chat and mlx_chat.LAST.get('repo')==cur.repo_id:runtime['stats']=mlx_chat._stat_line(mlx_chat.LAST)
                    if cur:
                        W.publish_runtime(cur,model=getattr(cur,'_library_id','') or runtime['repo'])
                    elif 'train' not in name.lower():
                        W.publish_runtime()
                    if long:P.update(status='done',phase='Complete')
                if inspect.isgenerator(result):
                    def gen():
                        try:
                            for value in result:
                                cur=DUAL.current
                                if name=='on_chat_generate' and W.runtime_label(cur).startswith('torch'):
                                    raw=value[1] if isinstance(value,(tuple,list)) and len(value)>1 else []
                                    if isinstance(raw,list) and raw and raw[-1].get('role')=='assistant' and isinstance(raw[-1].get('content'),str):
                                        P.update(phase='Generating',completed=len(raw[-1]['content']),total=0,unit='characters',detail='Live decoded text; completion length is determined by the model and stopping rules.')
                                yield value
                            finished()
                        except BaseException as e:
                            if long:P.update(status='error',phase='Stopped' if isinstance(e,GeneratorExit) else 'Failed',detail=str(e)[:500])
                            raise
                    return gen()
                finished();return result
            if inspect.isgeneratorfunction(fn):
                @functools.wraps(fn)
                def generator(*a,**k):yield from run(*a,**k)
                result=generator
            else:result=run
            result._workspace_action=True
            return result
        bf.fn=wrap(fn,bf,name,long)
