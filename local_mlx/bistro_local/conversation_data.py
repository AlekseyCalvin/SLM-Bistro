"""Lossless conversational training exports, with explicit method and prompt-template metadata."""
from __future__ import annotations

import csv
import copy
import json
import re
import uuid
from pathlib import Path
import time

from . import paths, workspace

TEMPLATES = {
    "Model native": ("auto", "The active tokenizer's own template; preferred for its original model family."),
    "ChatML · Qwen / Hermes": ("chatml", "Qwen/Hermes families; role boundaries and structured tool calls are retained."),
    "Llama 3 · header tokens": ("llama3", "Llama 3 instruct; start_header_id/end_header_id/eot_id boundaries."),
    "Gemma · turns": ("gemma", "Gemma instruction turns; system instructions are merged into the first user turn."),
    "Mistral · instruction": ("mistral", "Mistral instruction pairs; tools remain structured in SFT messages."),
}


def training_setup(method,template):
    presets={'ChatML · Qwen / Hermes':'ChatML / Qwen (<|im_start|>role...<|im_end|>)',
             'Llama 3 · header tokens':'Llama-3 (<|start_header_id|>role<|end_header_id|>)',
             'Gemma · turns':'Gemma (<start_of_turn>user / model<end_of_turn>)',
             'Mistral · instruction':'Llama-2 / Mistral ([INST] ... [/INST])'}
    return ('CPT (Continued Pretraining)' if method=='CPT' else 'SFT','Hugging Face Hub',
            '' if template=='Model native' else '{text}',presets.get(template,'auto (Model Native or ChatML)'))


def normalize(history):
    if isinstance(history, str):
        history = json.loads(history or "[]")
    out = []
    for turn in history or []:
        if isinstance(turn, (list, tuple)) and len(turn) == 2:
            for role, value in zip(("user", "assistant"), turn):
                if value is not None:
                    out.append({"role": role, "content": value})
        elif isinstance(turn, dict):
            raw_role=turn.get('role',turn.get('from','user'))
            role = {"human": "user", "gpt": "assistant", "model":"assistant","function_call":"assistant","observation":"tool","function": "tool"}.get(raw_role,raw_role)
            msg = {"role": role, "content": turn.get("content", turn.get('value',''))}
            for key in ("tool_calls", "tool_call_id", "name"):
                if key in turn:
                    msg[key] = copy.deepcopy(turn[key])
            if turn.get('function_call'):msg['tool_calls']=[{'type':'function','function':copy.deepcopy(turn['function_call'])}]
            out.append(msg)
    pending=[]
    for msg in out:
        if msg['role']=='assistant' and isinstance(msg.get('content'),str) and any(x in msg['content'] for x in ('<tool_call>','<|python_tag|>','[TOOL_CALLS]')) and not msg.get('tool_calls'):
            calls=[]
            def parsed(raw):
                try:
                    c=json.loads(raw);f=c.get('function',c)
                    arguments=f.get('arguments',f.get('parameters',{}))
                    calls.append({'id':c.get('id') or 'call_'+uuid.uuid4().hex[:12],'type':'function',
                                  'function':{'name':f['name'],'arguments':arguments if isinstance(arguments,str) else json.dumps(arguments,ensure_ascii=False)}})
                    return True
                except (ValueError,KeyError,TypeError):return False
            def replace(match):return '' if parsed(match[1]) else match[0]
            content=re.sub(r'<tool_call>\s*(.*?)\s*</tool_call>',replace,msg['content'],flags=re.S)
            if not calls:
                for marker in ('<|python_tag|>','[TOOL_CALLS]'):
                    if marker not in content:continue
                    raw=content.split(marker,1)[1].strip()
                    try:
                        values=json.loads(raw);values=values if isinstance(values,list) else [values]
                        if all(parsed(json.dumps(c)) for c in values):content=content.split(marker,1)[0]
                    except (ValueError,TypeError):pass
            if calls:
                msg['tool_calls']=calls
                msg['content']=content.strip()
        if msg.get('tool_calls'):
            for call in msg['tool_calls']:call.setdefault('id','call_'+uuid.uuid4().hex[:12])
            pending.extend(msg['tool_calls'])
        if msg['role']=='tool' and not msg.get('tool_call_id') and pending:
            match=next((c for c in pending if c['function'].get('name')==msg.get('name')),pending[0])
            msg['tool_call_id']=match['id'];pending.remove(match)
    return out


def render(messages, template, tokenizer=None,tools=None):
    if template == "Model native" and tokenizer is not None:
        native=copy.deepcopy(messages)
        for message in native:
            for call in message.get('tool_calls') or []:
                f=call.get('function',call)
                if isinstance(f.get('arguments'),str):f['arguments']=json.loads(f['arguments'])
        return tokenizer.apply_chat_template(native, tokenize=False, add_generation_prompt=False,**({'tools':tools} if tools else {}))
    if template=='Model native':
        from . import llama_local as LL
        if LL.current() is not None:
            import urllib.request
            request=urllib.request.Request(f'http://127.0.0.1:{LL.LLAMA.port}/apply-template',
                    json.dumps({'messages':messages,'add_generation_prompt':False,**({'tools':tools} if tools else {})}).encode(),{'Content-Type':'application/json'})
            with urllib.request.urlopen(request,timeout=30) as response:return json.load(response)['prompt']
        raise ValueError('The active tokenizer is unavailable; choose an explicit training template')
    if template.startswith('Gemma'):
        messages=[dict(m) for m in messages]
        system='\n\n'.join(str(m.get('content','')) for m in messages if m['role']=='system')
        messages=[m for m in messages if m['role']!='system']
        if system:
            if messages and messages[0]['role']=='user':messages[0]['content']=system+'\n\n'+str(messages[0].get('content',''))
            else:messages.insert(0,{'role':'user','content':system})
    parts = []
    for m in messages:
        role, text = m["role"], m.get("content") or ""
        if not isinstance(text, str):
            text = json.dumps(text, ensure_ascii=False)
        if m.get("tool_calls"):
            calls=[]
            for call in m['tool_calls']:
                f=copy.deepcopy(call.get('function',call))
                if isinstance(f.get('arguments'),str):f['arguments']=json.loads(f['arguments'])
                calls.append('<tool_call>'+json.dumps(f,ensure_ascii=False)+'</tool_call>')
            text+='\n'+'\n'.join(calls)
        if template.startswith("Llama"):
            parts.append(f"<|start_header_id|>{role}<|end_header_id|>\n\n{text}<|eot_id|>")
        elif template.startswith("Gemma"):
            parts.append(f"<start_of_turn>{'model' if role == 'assistant' else 'user' if role == 'system' else role}\n{text}<end_of_turn>\n")
        elif template.startswith("Mistral"):
            parts.append(f"[INST] {text} [/INST]" if role != "assistant" else f"{text}</s>")
        else:
            parts.append(f"<|im_start|>{role}\n{text}<|im_end|>\n")
    return ('<|begin_of_text|>' if template.startswith('Llama') else '<s>' if template.startswith('Mistral') else '')+"".join(parts)


def export(history, method="SFT", fmt="JSONL", template="Model native", destination="", tools=None, tokenizer=None, system_prompt=""):
    method,fmt=method.upper(),fmt.upper()
    if method not in ('SFT','CPT') or fmt not in ('JSONL','CSV') or template not in TEMPLATES:raise ValueError('Choose SFT/CPT, JSONL/CSV and a listed chat template')
    messages = normalize(history)
    if not messages:
        raise ValueError("This conversation has no turns to export")
    if system_prompt and str(system_prompt).strip() and not any(m['role']=='system' for m in messages):
        messages.insert(0,{'role':'system','content':str(system_prompt)})
    if template == "Model native" and tokenizer is None:
        try:
            from .dual import DUAL
            tokenizer = getattr(DUAL.current, "tokenizer", None)
            if tokenizer is None and getattr(DUAL.current,'runtime','')=='mlx-vlm':
                from transformers import AutoTokenizer
                tokenizer=AutoTokenizer.from_pretrained(DUAL.current.repo_id,local_files_only=True,trust_remote_code=True)
            if tokenizer is None and workspace.active().get('repo'):
                from transformers import AutoTokenizer
                try:tokenizer=AutoTokenizer.from_pretrained(workspace.active()['repo'],local_files_only=True,trust_remote_code=True)
                except (OSError,ValueError):pass
        except ImportError:
            pass
    if isinstance(tools,str):tools=json.loads(tools)
    state = workspace.active()
    row = {"bistro_method": method, "bistro_template": template, "base_model": state.get("repo", "")}
    if method.upper() == "CPT":
        row["text"] = render(messages, template, tokenizer,tools)
    else:
        row["messages"] = messages
        row["text"] = render(messages, template, tokenizer,tools)
        if tools:
            row["tools"] = json.loads(tools) if isinstance(tools, str) else tools
    folder = Path(destination).expanduser() if destination else paths.DATASETS / "conversations"
    folder.mkdir(parents=True, exist_ok=True)
    name = f"conversation-{method.lower()}-{time.strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:6]}.{fmt.lower()}"
    file = folder / name
    if fmt.upper() == "CSV":
        with file.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(row))
            writer.writeheader()
            writer.writerow({k: json.dumps(v, ensure_ascii=False) if isinstance(v, (dict, list)) else v for k, v in row.items()})
    else:
        file.write_text(json.dumps(row, ensure_ascii=False) + "\n", encoding="utf-8")
    from .hub_catalog import favorite
    favorite(str(file), "dataset", note=f"{method} · {template}")
    turns=sum(m['role']!='system' for m in messages)
    return str(file), f"{turns} turns · {method} · {template} · {file.stat().st_size:,} bytes · {file}"
