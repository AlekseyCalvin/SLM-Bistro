"""Selected Agent Skills and MCP connections. Discovery and import never start a process."""
from __future__ import annotations

import json
import sys
from dataclasses import asdict
from pathlib import Path

from ..lean import registry as gr

from bistro.ui.common import ctl, out, split, sub
from bistro.ui import advisor as AD
from .. import mcp_runtime as MCP, skills, statefiles

HINTS = {
    "Selected Skills": "Selected `SKILL.md` instructions join the chat's system prompt. Resources load on demand; "
                       "installed libraries are used in place. No scripts run during discovery.",
    "Allow Skill Script Calls": "Expose a script tool for selected skills. Scripts use the app's Python, shell or "
                                "Node runner with literal arguments, a timeout and bounded output.",
    "MCP Configuration": "Claude/Cursor `mcpServers`, VS Code `servers`, OpenCode and Codex MCP configurations. "
                         "Modern 2026-07-28 discovery and legacy initialization are negotiated by the SDK. "
                         "Saving a config does not connect it.",
    "Enabled MCP Tools": "Only these tools join the chat. Enable automatic runs in Tools · Function Calling, "
                          "or answer calls manually. Disconnect removes their tools immediately.",
}


def _scan():
    entries = skills.discover()
    chosen = {s.path for s in skills.selected()}
    return (gr.update(choices=[(_skill_label(s), s.path) for s in entries], value=sorted(chosen)),
            [[s.name, s.description, s.path, s.error or "valid"] for s in entries])


def _skill_label(skill):
    origin = next((p for p in Path(skill.path).parts if p in (".agents", ".claude", ".codex", ".cursor", ".gemini")),
                  Path(skill.path).parent.parent.name)
    return f"{skill.name} · {origin}"


def _select(values, scripts):
    selected = skills.select(values or [], scripts)
    return (f"{len(selected)} skills selected" + (" · resource tool available" if selected else "")
            + (" · script calls enabled" if scripts and selected else ""))


def _preview(values):
    return "\n\n".join(Path(p).read_text(encoding="utf-8") for p in values or [])


def _save_skill(name, desc, body, extra, overwrite):
    s = skills.compose(name, desc, body, json.loads(extra or "{}"), overwrite)
    choices, table = _scan()
    return f"Saved {s.path}", choices, table


def _resources(values):
    chosen = skills.select(values or [], statefiles.read(skills.state_path()).get("scripts", False))
    return gr.update(choices=[(f"{s.name} / {r['path']}", json.dumps([s.id, r["path"]]))
                              for s in chosen for r in skills.resources(s.id)], value=None)


def _read_resource(value):
    sid, rel = json.loads(value)
    return skills.read_resource(sid, rel)


def _script(value, argv):
    sid, rel = json.loads(value)
    return json.dumps(skills.run_script(sid, rel, json.loads(argv or "[]")), ensure_ascii=False, indent=2)


def _save_mcp(raw):
    config = MCP.save_config(raw)
    return json.dumps({"mcpServers": config}, indent=2), gr.update(choices=list(config), value=None), "Configuration saved"


def _import_mcp(path):
    config = MCP.import_file(path)
    return json.dumps({"mcpServers": config}, indent=2), gr.update(choices=list(config), value=None), "Imported; no servers started"


def _connect(name):
    conn = MCP.MANAGER.connect(name)
    return (json.dumps(conn.info, indent=2),
            gr.update(choices=[(t.get("title") or t["name"], t["name"]) for t in conn.tools], value=sorted(conn.enabled)),
            json.dumps(conn.tools, indent=2))


def _enable(name, selected):
    conn = MCP.MANAGER.connections[name]
    conn.enable(selected or [])
    config = MCP.configs()
    if name in config:
        config[name]["enabled_tools"] = sorted(conn.enabled)
        statefiles.write(MCP.config_path(), {"mcpServers": config})
    return f"{len(conn.enabled)} tools enabled on {name}"


def _inspect(name, kind):
    conn = MCP.MANAGER.connections[name]
    methods = {"Tools": "list_tools", "Resources": "list_resources", "Prompts": "list_prompts",
               "Resource Templates": "list_resource_templates"}
    return json.dumps(conn.request(methods[kind]), ensure_ascii=False, indent=2)


def _request(name, method, arguments):
    if method not in ("call_tool", "read_resource", "get_prompt"):
        raise gr.Error("Choose a tool call, resource read or prompt")
    return json.dumps(MCP.MANAGER.connections[name].request(method, **json.loads(arguments or "{}")),
                      ensure_ascii=False, indent=2)


def _custom(name):
    config = MCP.configs()
    config[name] = {"command": sys.executable, "args": ["-m", "bistro_local.mcp_runtime"],
                    "env": {"BISTRO_SETTINGS_DIR": str(skills.paths.SETTINGS_DIR)}}
    return _save_mcp({"mcpServers": config})


def build_extensions_tab(bw, embedded=False):
    with (gr.Accordion("Skills · MCP · extensions", open=False) if embedded else gr.Tab("◉ EXTENSIONS")):
        with gr.Accordion("Skills", open=True):
            with split():
                with ctl():
                    sub("installed libraries")
                    scan = gr.Button("Find Installed Skills")
                    chosen = skills.selected()
                    selected = gr.Dropdown(choices=[(_skill_label(s), s.path) for s in chosen], multiselect=True,
                                           value=[s.path for s in chosen], label="Selected Skills")
                    scripts = gr.Checkbox(value=statefiles.read(skills.state_path()).get("scripts", False),
                                          label="Allow Skill Script Calls")
                    apply = gr.Button("Apply Selection", variant="primary")
                    preview = gr.Button("Read Instructions")
                    resources = gr.Button("List Supporting Files")
                    resource = gr.Dropdown(label="Skill Resource")
                    read = gr.Button("Read Resource")
                    argv = gr.Code(value="[]", language="json", label="Script Arguments")
                    run = gr.Button("Run Selected Script")
                with out():
                    table = gr.Dataframe(headers=["name", "description", "path", "validation"], interactive=False,
                                         wrap=False, max_height=300)
                    text = gr.Code(language="markdown", label="Instructions / Resource", lines=12, interactive=False)
                    script_out = gr.Textbox(label="Script Output", lines=5, interactive=False)
                    status = gr.Markdown()
            with gr.Accordion("Compose a Skill", open=False):
                name = gr.Textbox(label="Skill Name", placeholder="my-skill")
                desc = gr.Textbox(label="Description")
                body = gr.Code(language="markdown", label="Instructions", lines=10)
                extra = gr.Code(value="{}", language="json", label="Extra Files", lines=4)
                overwrite = gr.Checkbox(label="Save Revision", value=False)
                save = gr.Button("Save Skill")
        with gr.Accordion("MCP · Servers and Tools", open=False):
            with split():
                with ctl():
                    config = gr.Code(value=json.dumps({"mcpServers": MCP.configs()}, indent=2), language="json",
                                     label="MCP Configuration", lines=10)
                    save_config = gr.Button("Save MCP Configuration")
                    source = gr.Dropdown(MCP.config_sources(), label="Import Existing MCP Config", allow_custom_value=True)
                    import_config = gr.Button("Import Config")
                    server = gr.Dropdown(list(MCP.configs()), label="MCP Server")
                    with gr.Row():
                        connect = gr.Button("Connect / Launch", variant="primary")
                        stop = gr.Button("Disconnect")
                    enabled = gr.CheckboxGroup(label="Enabled MCP Tools")
                    enable = gr.Button("Apply Tool Selection")
                    sub("custom server")
                    custom_name = gr.Textbox(value="bistro-tools", label="Custom Server Name")
                    custom = gr.Button("Create Bistro Tool Server")
                    gr.Markdown("Exposes selected skills and built-in tools over stdio. Use a custom command in the "
                                "configuration for any other MCP server. HTTP: `python -m bistro_local.mcp_runtime "
                                "--transport streamable-http --port 8001`.")
                with out():
                    info = gr.Code(language="json", label="Protocol / Capabilities", interactive=False)
                    kind = gr.Radio(["Tools", "Resources", "Prompts", "Resource Templates"], value="Tools", label="Catalog")
                    inspect = gr.Button("Read Catalog")
                    catalog = gr.Code(language="json", label="Server Catalog", lines=12, interactive=False)
                    method = gr.Radio(["call_tool", "read_resource", "get_prompt"], value="call_tool", label="MCP Operation")
                    arguments = gr.Code(value='{"name":"calculator","arguments":{"expression":"2+2"}}',
                                        language="json", label="MCP Arguments")
                    request = gr.Button("Run MCP Operation")
                    result = gr.Code(language="json", label="MCP Result", lines=8, interactive=False)
                    mcp_status = gr.Markdown()
        tips = gr.HTML("", elem_classes=["nx-adv-float"])
    scan.click(_scan, None, [selected, table], api_name="skills_discover")
    apply.click(_select, [selected, scripts], status, api_name="skills_select")
    preview.click(_preview, selected, text, api_name=False)
    resources.click(_resources, selected, resource, api_name=False)
    read.click(_read_resource, resource, text, api_name="skill_resource")
    run.click(_script, [resource, argv], script_out, api_name="skill_script")
    save.click(_save_skill, [name, desc, body, extra, overwrite], [status, selected, table], api_name="skill_compose")
    save_config.click(_save_mcp, config, [config, server, mcp_status], api_name="mcp_config")
    import_config.click(_import_mcp, source, [config, server, mcp_status], api_name="mcp_import")
    connect.click(_connect, server, [info, enabled, catalog], api_name="mcp_connect")
    stop.click(lambda n: (MCP.MANAGER.disconnect(n), f"Disconnected {n}")[1], server, mcp_status, api_name="mcp_disconnect")
    enable.click(_enable, [server, enabled], mcp_status, api_name="mcp_enable")
    inspect.click(_inspect, [server, kind], catalog, api_name="mcp_catalog")
    request.click(_request, [server, method, arguments], result, api_name="mcp_request")
    custom.click(_custom, custom_name, [config, server, mcp_status], api_name="mcp_custom")
    adv = AD.Advisor("extensions")
    adv.watch(scripts=scripts)
    @adv.rule("scripts")
    def script_tip(v):
        if v.get("scripts"):
            return [AD.Tip("Selected skill scripts become callable tools. Tools · Function Calling controls "
                           "automatic rounds; resource files remain on demand.", "Agent Skills specification")]
        return []
    adv.wire(bw.adv_mode, tips)
