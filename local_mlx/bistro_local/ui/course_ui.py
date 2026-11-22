"""Shared Course projects and local, atomic configuration Recipes."""
from __future__ import annotations
import copy,html,inspect,json
from pathlib import Path
from ..lean import registry as gr
from .. import projects as P,courses as LEGACY,workspace as W,paths,statefiles
from .course_bar import Bank,_tab_of,_hook


def _mark(fn,op,config):
    fn._nx_course=True
    fn._bistro_light='course_action' if op not in ('embed','semantic') else None
    fn._course_config={'op':op,**config}
    return fn


def _fields(banks):
    return [{'module':name,'id':c._id,'key':bank.keys[c._id],'kind':bank.kind[c._id],
             'type':type(c).__name__,'choices':getattr(c,'choices',None),'default':LEGACY.jsonable(getattr(c,'value',None)) if bank.kind[c._id]=='dial' else None}
            for name,bank in banks.items() for c in bank.comps]


def _modules(fields,values):
    result={}
    for f,v in zip(fields,values):result.setdefault(f['module'],{})[f['key']]=v
    return result


def _restore(fields,modules):
    result=[]
    for f in fields:
        state=modules.get(f['module'],{})
        if f['key'] not in state:result.append(gr.skip());continue
        v=state[f['key']]
        if f['type']=='Chatbot' and isinstance(v,list):
            v=copy.deepcopy(v)
            for message in v:
                content=message.get('content') if isinstance(message,dict) else None
                if isinstance(content,dict) and content.get('path') and not Path(content['path']).exists():message['content']='[Attachment unavailable: '+str(content['path'])+']'
        if f['type'] in ('Dropdown','Radio') and v is not None:
            choices=[x[1] if isinstance(x,(list,tuple)) else x for x in f.get('choices') or []]
            if not isinstance(v,list) and v not in choices:
                near=[x for x in choices if isinstance(x,str) and isinstance(v,str) and x.lower().startswith(v.lower())]
                if not near:result.append(gr.skip());continue
                v=near[0]
        result.append(v if f['type']=='State' else gr.update(value=v))
    return result


def overview():
    c=P.get()
    if not c:return '<p class="nx-course-intro">A Course groups chats, training, probes, notes and artifacts in one recoverable project. Create one to start recording.</p>'
    rows=''.join(f'<tr><td>{html.escape(a.get("module",""))}</td><td>{html.escape(a.get("kind","activity"))}</td><td>{html.escape(a.get("action",""))}</td></tr>' for a in c['activities'][-8:])
    artifacts=''.join(f'<li><strong>{html.escape(a.get("kind","file"))}</strong> · <code>{html.escape(a["path"])}</code></li>' for a in c['artifacts'])
    backup='Private backup off'
    if c['options'].get('backup') and paths.settings().get('course_hub_backup'):
        report=statefiles.read(Path(c['folder'])/'backup-status.json')
        backup=('Private backup · revision '+str(report['revision'])+' saved') if report.get('status')=='saved' else 'Private backup · '+(report.get('error') or 'waiting for the configured interval')
    return f'<div class="nx-course-summary"><h3>{html.escape(c["title"])}</h3><p>{html.escape(P.brief(c))}</p><p>Folder <code>{html.escape(c["folder"])}</code><br>{html.escape(backup)}</p><table><thead><tr><th>Module</th><th>Engagement</th><th>Activity</th></tr></thead><tbody>{rows}</tbody></table><ul>{artifacts}</ul></div>'


def hits_html(hits):
    return '<div class="nx-course-hits">'+''.join(f'<article><b>{html.escape(h["module"])} · {html.escape(h["action"])}</b><p>{html.escape(h["text"][:1800])}</p></article>' for h in hits)+'</div>' if hits else '<p>No matching saved activities.</p>'


def dispatch(config,*v):
    op=config['op'];fields=config.get('fields',[])
    if op=='view':return '',overview()
    if op=='resume':
        current=P.current_id()
        return [gr.update(choices=P.choices(),value=current),*dispatch(dict(config,op='open'),current)]
    if op=='recording':P.set_recording(v[0]);return 'Recording resumed' if v[0] else 'Recording paused',overview()
    if op=='recipe_name':return gr.update(visible=True)
    if op=='recipe_hide':return gr.update(visible=False)
    if op=='new':
        c=P.create(v[0],v[1],v[2]);P.save(modules=_modules(fields,v[3:]),workspace=W.active())
        return gr.update(choices=P.choices(),value=c['id']),P.brief(),overview()
    if op=='save':
        P.save(modules=_modules(fields,v),workspace=W.active());return P.brief(),overview()
    if op=='open':
        c=P.open_course(v[0])
        if not c:return [P.brief(),overview(),*[gr.skip() for _ in fields]]
        ws=c.get('workspace') or {}
        if ws.get('id'):
            W.select(ws['id']);statefiles.write(paths.SETTINGS_DIR/'workspace.json',ws)
        return [P.brief(),overview(),*_restore(fields,c['modules'])]
    if op=='import':
        c=P.import_project(v[0]);return gr.update(choices=P.choices(),value=c['id']),P.brief(),overview()
    if op=='legacy':
        c=P.import_legacy(v[0],v[1]);return gr.update(choices=P.choices(),value=c['id']),P.brief(),overview()
    if op=='configure':P.configure(*v);return P.brief(),overview()
    if op=='refresh':
        from ..account import refresh_status
        s=refresh_status(force=True);return f"{s.get('user') or 'Not signed in'} · {'Pro verified' if s.get('pro') else 'Pro not verified'}",gr.update(interactive=bool(s.get('pro')))
    if op=='backup':
        from ..course_cloud import backup
        return backup()
    if op in ('search','semantic'):
        if op=='search':hits=P.search(v[0])
        else:
            from ..course_vectors import query_vector
            hits=P.search(v[0],query_vector=query_vector(v[0]))
        return hits,hits_html(hits)
    if op=='pin':return P.pin_context(v[0])
    if op=='embed':
        from ..course_vectors import build
        return build()
    if op=='recipe':
        name=v[0];defaults={f['key']:f['default'] for f in fields};values=LEGACY.get_template(config['module'],name,defaults)
        if values is None:raise ValueError('Choose a saved recipe')
        restore=_restore(fields,{config['module']:values});changed=[f['key'] for f,x in zip(fields,restore) if x!={'__type__':'update'}]
        return [f"Applied {name} · {len(changed)} settings. Model selection is unchanged.",*restore]
    if op=='recipe_preview':
        values=LEGACY.get_template(config['module'],v[0],{f['key']:f['default'] for f in fields}) or {}
        names={f['key'] for f in fields}
        selected=[(key,value) for key,value in values.items() if key in names]
        return f'{len(selected)} settings ready · Apply to set '+', '.join(f'{key} → {value}' for key,value in selected[:4])+ (f' · {len(selected)-4} more' if len(selected)>4 else '')
    if op=='recipe_save':
        LEGACY.save_template(config['module'],v[0],{f['key']:x for f,x in zip(fields,v[1:])})
        return gr.update(choices=['Defaults',*LEGACY.BUILTIN.get(config['module'],{}),*LEGACY.list_templates(config['module'])],value=v[0]),'Recipe saved locally.'
    if op=='poll':
        signature=json.dumps([(x['id'],x['title']) for x in P.entries()])+str(P.current_id())
        c=P.get();dirty='1' if c and c.get('dirty') else '0'
        return (gr.update(choices=P.choices(),value=P.current_id()),signature,dirty) if v[0]!=signature else (gr.skip(),gr.skip(),dirty)
    if op=='settings':
        c=P.get() or {};o=c.get('options',{})
        from ..account import STATE
        return [c.get('recording',True),c.get('autosave',True),o.get('backup',False),o.get('interval_minutes',15),o.get('trace_format','JSONL'),o.get('repo',''),
                gr.update(value=o.get('checkpoint_backup',False),interactive=bool(STATE.get('pro'))),o.get('embedding_model',''),o.get('embedding_backend','auto'),o.get('use_in_chat',False),bool(paths.settings().get('course_hub_backup')),
                gr.update(open=not bool(c)),gr.update(open=bool(c))]
    raise ValueError('Unknown Course action')


def handler(config):
    def run(*values):return dispatch(config,*values)
    return run


def mount(demo,tabs,ui):
    tab_ids={id(t):name for name,t in tabs.items()};per={name:[] for name in tabs}
    excluded={c._id for c,_ in ui.linked}
    for blk in list(demo.blocks.values()):
        tab=_tab_of(blk,tab_ids)
        if tab and isinstance(blk,gr.components.Component) and blk._id not in excluded:
            if getattr(blk,'visible',True) is not False or isinstance(blk,gr.State):per[tab].append(blk)
    typed={cid for bf in demo.fns.values() for cid,event in bf.targets or [] if event=='submit'}
    banks={name:Bank(name,sorted(per[name],key=lambda c:c._id),typed) for name in tabs}
    fields=_fields(banks);components=[c for bank in banks.values() for c in bank.comps]
    fields.extend({'module':'workspace','id':c._id,'key':c.label,'kind':'dial','type':type(c).__name__,'choices':getattr(c,'choices',None),'default':getattr(c,'value',None)} for c in ui.runtime_components)
    components.extend(ui.runtime_components)
    _hook(demo,banks,tab_ids)
    def bind(op,inputs,outputs,target,event='click',api=None,config=None):
        cfg={'fields':fields if op in ('new','save','open','resume') else [],**(config or {})};fn=_mark(handler({'op':op,**cfg}),op,cfg)
        # Preserve readable public parameter names for fixed-size form actions.
        names={'new':['title','folder','autosave'],'open':['course_id'],'import':['folder'],'legacy':['file','folder'],
               'search':['query'],'semantic':['query'],'pin':['hits'],'recipe':['recipe'],'recipe_save':['name']}.get(op,[])
        if len(names)==len(inputs):fn.__signature__=inspect.Signature([inspect.Parameter(n,inspect.Parameter.POSITIONAL_OR_KEYWORD) for n in names])
        return getattr(target,event)(fn,inputs,outputs,api_name=api or False,queue=False,show_progress='hidden')
    # A recipe belongs to its module's control column, not to a second navigation row.
    for name,tab in tabs.items():
        bank=banks[name];dials=bank.dials;ids={c._id for c in dials};rf=[f for f in fields if f['id'] in ids]
        column=next((c for c in tab.children if isinstance(c,gr.Row)),None)
        host=next((c for c in (column.children if column else []) if isinstance(c,gr.Column)),tab)
        parent=host.parent
        with host:
            with gr.Row(elem_classes=['nx-recipe-row']) as row:
                label=gr.HTML('<span class="nx-context-label">Recipe</span>',elem_classes=['nx-context-word'])
                recipe=gr.Dropdown(['Defaults',*LEGACY.BUILTIN.get(name,{}),*LEGACY.list_templates(name)],value='Defaults',label='Recipe',container=False,show_label=False,scale=3,min_width=130)
                apply=gr.Button('Apply',scale=0,min_width=52);save_as=gr.Button('Save as…',scale=0,min_width=66)
            with gr.Row(visible=False,elem_classes=['nx-recipe-save']) as name_row:
                recipe_name=gr.Textbox(label='Save recipe as',container=False,show_label=False,placeholder='Recipe name',scale=2,min_width=120)
                save=gr.Button('Save recipe',scale=0,min_width=90)
            feedback=gr.Markdown(elem_classes=['nx-recipe-feedback'])
        host.parent=parent;host.children.remove(row);host.children.insert(0,row)
        host.children.remove(feedback);host.children.insert(1,feedback)
        host.children.remove(name_row);host.children.insert(1,name_row)
        bind('recipe',[recipe],[feedback,*dials],apply,api='recipe_'+name,config={'fields':rf,'module':name})
        bind('recipe_preview',[recipe],[feedback],recipe,event='input',config={'fields':rf,'module':name})
        bind('recipe_name',[],[name_row],save_as)
        saved=bind('recipe_save',[recipe_name,*dials],[recipe,feedback],save,api='recipe_save_'+name,config={'fields':rf,'module':name})
        cfg={'op':'recipe_hide'};saved.success(_mark(handler(cfg),'recipe_hide',{}),None,name_row,api_name=False,show_progress='hidden',queue=False)
    anchor_parent=ui.course_anchor.parent
    with ui.course_anchor:
        ui.course=gr.Dropdown(P.choices(),value=P.current_id() or '',label='Course',elem_id='nx-course-chooser',show_label=False,container=False,min_width=160,scale=3)
        ui.course_save=gr.Button('Save course',scale=0,min_width=88)
        course_btn=gr.Button('Course…',scale=0,min_width=78)
    ui.course_anchor.parent=anchor_parent
    with gr.Group(elem_id='nx-course-dialog',elem_classes=['nx-dialog']):
        gr.HTML('<div class="nx-dialog-title">Courses · a project across the Bistro</div><button data-nx-close class="nx-dialog-close" aria-label="Close Course">×</button>')
        summary=gr.HTML(overview());status=gr.Markdown()
        with gr.Accordion('New / open a Course',open=not bool(P.get())) as new_box:
            with gr.Row():
                title=gr.Textbox(label='New Course name',placeholder='Name this collection of work')
                folder=gr.Textbox(value=P.default_folder(),label='Course folder')
                auto=gr.Checkbox(True,label='Save after each activity')
                create=gr.Button('Create Course',variant='primary')
            with gr.Row():
                existing=gr.Textbox(label='Open Course folder',placeholder='Folder containing course.json');open_btn=gr.Button('Open folder')
            with gr.Accordion('Import an older module history',open=False):
                old=gr.Textbox(label='Original course JSON');import_old=gr.Button('Import into a Course')
        c=P.get();opts=c['options'] if c else {}
        with gr.Accordion('Recording · local saving · private backup',open=bool(c)) as prefs_box:
            with gr.Row():
                recording=gr.Checkbox(c.get('recording',True) if c else True,label='Record activities')
                autosave=gr.Checkbox(c.get('autosave',True) if c else True,label='Save automatically')
                allow=gr.Checkbox(bool(paths.settings().get('course_hub_backup')),label='Allow private Hub backups')
            gr.Markdown('Manual saving keeps new work in memory until **Save course**. Backups include only saved work. Enable both **Allow private Hub backups** and **Back up this Course** to upload.')
            with gr.Row():
                backup=gr.Checkbox(opts.get('backup',False),label='Back up this Course')
                interval=gr.Number(opts.get('interval_minutes',15),label='Every (minutes)',minimum=1,maximum=1440)
                fmt=gr.Radio(list(P.FORMATS),value=opts.get('trace_format','JSONL'),label='Trace backup format',info='Project manifest and module snapshots accompany every backup; choose the searchable trace representation.')
            repo=gr.Textbox(opts.get('repo',''),label='Private dataset',placeholder='Account/course-name · blank creates one dataset for this Course')
            from ..account import STATE
            weights=gr.Checkbox(opts.get('checkpoint_backup',False),label='Include training checkpoints (Pro)',interactive=bool(STATE.get('pro')),info='Off by default. Only declared training artifacts are included; Pro status is verified again before upload.')
            refresh=gr.Button('Refresh account status');account_status=gr.Markdown()
            with gr.Row():
                embedding=gr.Textbox(opts.get('embedding_model',''),label='Embedding model',placeholder='Cached model or local folder; can reuse the Retrieval model')
                emb_backend=gr.Radio(['auto','mlx','mps','cpu'],value=opts.get('embedding_backend','auto'),label='Embedding backend')
                context=gr.Checkbox(opts.get('use_in_chat',False),label='Use Course context in chat')
            save_opts=gr.Button('Save Course settings');backup_btn=gr.Button('Back up saved Course now');backup_status=gr.Markdown()
        with gr.Accordion('Search activities · embeddings · chat context',open=True):
            query=gr.Textbox(label='Find within this Course',placeholder='Question, experiment, observation or artifact')
            with gr.Row():
                search_btn=gr.Button('Search traces');semantic=gr.Button('Semantic search');embed=gr.Button('Build / update embeddings')
            hits=gr.State([]);result=gr.HTML();pin=gr.Button('Use these passages in chat');search_status=gr.Markdown()
    new_event=bind('new',[title,folder,auto,*components],[ui.course,status,summary],create,api='course_create')
    bind('save',components,[status,summary],ui.course_save,api='course_save')
    open_event=bind('open',[ui.course],[status,summary,*components],ui.course,event='input',api='course_open')
    load_event=bind('resume',[],[ui.course,status,summary,*components],demo,event='load')
    import_event=bind('import',[existing],[ui.course,status,summary],open_btn,api='course_import')
    bind('legacy',[old,folder],[ui.course,status,summary],import_old,api='course_import_legacy')
    bind('configure',[recording,autosave,backup,interval,fmt,repo,weights,embedding,emb_backend,context,allow],[status,summary],save_opts,api='course_configure')
    bind('recording',[recording],[status,summary],recording,event='input',api='course_recording')
    bind('refresh',[],[account_status,weights],refresh,api='course_account')
    bind('backup',[],[backup_status],backup_btn,api='course_backup')
    bind('search',[query],[hits,result],search_btn,api='course_search')
    bind('semantic',[query],[hits,result],semantic,api='course_semantic_search')
    bind('embed',[],[search_status],embed,api='course_build_embeddings')
    bind('pin',[hits],[search_status],pin,api='course_use_context')
    view=bind('view',[],[status,summary],course_btn)
    view.success(None,None,None,js="()=>window.bistroOpen('nx-course-dialog')",api_name=False,queue=False)
    for dependency in (new_event,open_event,import_event,view,load_event):
        dependency.success(_mark(handler({'op':'settings'}),'settings',{}),None,[recording,autosave,backup,interval,fmt,repo,weights,embedding,emb_backend,context,allow,new_box,prefs_box],api_name=False,show_progress='hidden',queue=False)
    seen=gr.State('');dirty=gr.Textbox('0',elem_id='nx-course-dirty',elem_classes=['nx-hidden'])
    bind('poll',[seen],[ui.course,seen,dirty],gr.Timer(3),event='tick')
    demo._course_banks=banks
    return banks
