"""Repo-scoped generation controls and recommendations inferred without executing repository code."""
from __future__ import annotations

import ast
import hashlib
import json
import re
from pathlib import Path

from . import paths, statefiles

STANDARD = {"temperature", "top_p", "top_k", "min_p", "typical_p", "repetition_penalty", "do_sample",
            "max_new_tokens", "num_beams", "no_repeat_ngram_size", "length_penalty"}
EXCLUDE = {"self", "cls", "model", "tokenizer", "processor", "input_ids", "attention_mask", "inputs", "prompt",
           "device", "dtype", "trust_remote_code", "token", "cache_dir", "revision", "return_dict", "use_cache",
           "bos_token_id", "eos_token_id", "pad_token_id", "output_attentions", "output_hidden_states"}
EXCLUDE.update({'transformers_version','_from_model_config','from_tf','max_length','min_length','return_dict_in_generate'})
VERSION=6


def literal(node):
    try:
        value = ast.literal_eval(node)
        return value if isinstance(value, (str, int, float, bool, type(None))) else None
    except (ValueError, TypeError):
        return None


def analyze(repo, files):
    controls, recommendations = {}, {}
    custom_generation=False
    def put(name, value, source, line=0, recommended=False, annotation=None):
        if name in EXCLUDE or name.startswith("_") or value is None or not isinstance(value, (str, int, float, bool)):
            return
        entry = {"name": name, "default": value, "kind": "bool" if isinstance(value, bool) else
                 "int" if isinstance(value, int) else "float" if isinstance(value, float) else "str",
                 "source": source, "line": line, "repo": repo}
        if isinstance(annotation,ast.Name) and annotation.id=='float' and isinstance(value,(int,float)) and not isinstance(value,bool):
            entry['kind']='float'
        if annotation and isinstance(annotation, ast.Subscript) and "Literal" in ast.unparse(annotation.value):
            values = annotation.slice.elts if isinstance(annotation.slice, ast.Tuple) else [annotation.slice]
            entry["choices"] = [literal(v) for v in values]
        if isinstance(value, (float, int)) and not isinstance(value, bool):
            if any(s in name.lower() for s in ("threshold", "probability", "top_p", "min_p")) and 0 <= value <= 1:
                entry.update(minimum=0, maximum=1, step=.01, range_source="probability comparison/domain inferred from parameter")
            elif entry['kind']=='int':
                entry.update(step=1)
        if recommended:
            old=recommendations.get(name,{})
            priority=lambda s:3 if s.lower().endswith('.md') else 2 if 'generation_config.json' in s else 1
            if priority(source)>=priority(old.get('source','')):recommendations[name] = entry
        elif name not in STANDARD:
            controls.setdefault(name, entry)
    for filename, text in files.items():
        if filename.endswith(".json"):
            try:
                data = json.loads(text)
            except ValueError:
                continue
            source = f"{repo}/{filename}"
            if "generation" in filename:
                for k, v in data.items():
                    put(k, v, source, recommended=True)
            for k, v in data.items():
                if k in STANDARD or any(w in k for w in ("slot_", "token_threshold", "serial_num", "generation")):
                    put(k, v, source)
            continue
        snippets = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, re.S) if filename.lower().endswith(".md") else [text]
        for snippet in snippets:
            try:
                tree = ast.parse(snippet)
            except SyntaxError:
                continue
            parents = {child: parent for parent in ast.walk(tree) for child in ast.iter_child_nodes(parent)}
            offset = text[:text.find(snippet)].count('\n') if filename.lower().endswith('.md') else 0
            def owner(node):
                names=[]
                while node in parents:
                    node=parents[node]
                    if isinstance(node,(ast.ClassDef,ast.FunctionDef,ast.AsyncFunctionDef)):names.append(node.name.lower())
                return ' '.join(names)
            for node in ast.walk(tree):
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    if filename.endswith('.py') and node.name=='generate':custom_generation=True
                    relevant = node.name.lower() in ('generate','inference','infer','decode','sample','_sample','_generate')
                    relevant = relevant or (node.name == "__init__" and any(k in owner(node) for k in ('generationconfig','inferenceconfig','decodingconfig')))
                    if relevant:
                        args = node.args.posonlyargs + node.args.args
                        defaults = [None] * (len(args) - len(node.args.defaults)) + list(node.args.defaults)
                        for arg, default in zip(args + node.args.kwonlyargs, defaults + node.args.kw_defaults):
                            if default is not None:
                                put(arg.arg, literal(default), filename, node.lineno+offset, annotation=arg.annotation,recommended=arg.arg in STANDARD)
                if isinstance(node, ast.Call):
                    if isinstance(node.func, ast.Attribute) and node.func.attr in ("pop", "get") and len(node.args) >= 2:
                        name = literal(node.args[0])
                        scope=owner(node)
                        if isinstance(name, str) and "kwargs" in ast.unparse(node.func.value) and any(k in scope for k in ('generat','infer','decode','sample')):
                            put(name, literal(node.args[1]), filename, node.lineno+offset)
                    name = ast.unparse(node.func).lower()
                    if any(s in name for s in ("generat", "infer", "decode", "sample")):
                        for kw in node.keywords:
                            if kw.arg:
                                put(kw.arg, literal(kw.value), filename, node.lineno+offset, recommended=filename.lower().endswith(".md"))
        if filename.lower().endswith(".md"):
            # CLI generation examples, e.g. --gen_kwargs slot_size=16,serial_num_blocks=4.
            for block in re.findall(r"(?:gen_kwargs|generation_kwargs)[=\s]+([^\n]+)", text):
                for k, raw in re.findall(r"([a-zA-Z_]\w*)=([^,\s]+)", block):
                    try:
                        v = json.loads(raw.lower())
                    except ValueError:
                        continue
                    put(k, v, filename, recommended=True)
    for k, e in recommendations.items():
        if k not in STANDARD and k not in EXCLUDE:
            if k not in controls:
                controls[k] = dict(e)
            controls[k]["recommended"] = e["default"]
            controls[k]["recommendation_source"] = e["source"]
    return {"schema_version":VERSION,"custom_generation":custom_generation,"repo": repo, "controls": list(controls.values()), "recommendations": recommendations,
            "content_hash": hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()}


def inspect_repo(repo, refresh=False):
    repo = str(repo or "").strip()
    if not repo:
        return {"repo": "", "controls": [], "recommendations": {}}
    cache = paths.SETTINGS_DIR / "model_metadata" / (hashlib.sha256(repo.encode()).hexdigest() + ".json")
    if cache.exists() and not refresh:
        cached=statefiles.read(cache)
        if cached.get('schema_version')==VERSION:return cached
    files = {}
    p = Path(repo)
    revision = "local"
    if p.is_dir():
        names = [f for f in p.glob("*.py")] + [p / n for n in ("config.json", "generation_config.json", "README.md")]
        for f in names:
            if f.is_file() and f.stat().st_size < 500000:
                files[f.name] = f.read_text(errors="replace")
    elif not repo.startswith(("openai:", "openrouter:", "anthropic:", "ollama:")):
        from huggingface_hub import HfApi, hf_hub_download
        info = HfApi().model_info(repo, files_metadata=False)
        revision = info.sha
        names = [f.rfilename for f in info.siblings or [] if f.rfilename in ("config.json", "generation_config.json", "README.md")
                 or (f.rfilename.endswith(".py") and f.rfilename.count("/") <= 3)]
        names.sort(key=lambda n:(0 if n in ('config.json','generation_config.json','README.md') else 1 if any(w in n for w in ('modeling','generation','inference','configuration')) else 2,n))
        for name in names[:24]:
            try:
                f = Path(hf_hub_download(repo, name, revision=revision,cache_dir=str(paths.SETTINGS_DIR/'hub-metadata')))
                if f.stat().st_size < 500000:
                    files[name] = f.read_text(errors="replace")
            except Exception:
                continue
    result = analyze(repo, files)
    try:
        cfg=json.loads(files.get('config.json','{}'))
        result['modality']='vlms' if any(cfg.get(k) for k in ('vision_config','audio_config','vision_tower','audio_encoder_config')) else 'lms'
    except ValueError:result['modality']='lms'
    result["revision"] = revision
    statefiles.write(cache, result)
    return result
