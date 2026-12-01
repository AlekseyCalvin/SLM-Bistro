#!/usr/bin/env python3
"""Live OR-B proof: a free OpenRouter model operates every named Bistro module.

The real lean app, operator API, discovered page callbacks, training/eval/ATHANOR jobs and Course store are used.
The OpenRouter key is read into this process and the app child environment only; it is never printed or stored.
Cached SmolLM2-135M weights are used with Hub/Transformers offline. Metal work holds the shared GPU lock.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time

from openrouter_live import client, port_free, request, stop, wait_http

REPO = Path(__file__).resolve().parents[2]
LOCAL = REPO / "local_mlx"
PYTHON = LOCAL / ".venv" / "bin" / "python"
APPROVED_TMP = Path("/private/var/folders/tf/_j_mcw0d25q0chsg8hnwpp380000gp/T/opencode")
SNAPSHOT = Path.home() / ".cache/huggingface/hub/models--HuggingFaceTB--SmolLM2-135M/snapshots/93efa2f097d58c2a74874c7e644dbc9b0cee75a2"


def _gpu_lock():
    path = LOCAL / "tests" / "gpu" / "p1_matrix.py"
    spec = importlib.util.spec_from_file_location("bistro_p1_matrix", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module.lock()


def _environment(root: Path, key: str = "") -> dict[str, str]:
    env = dict(os.environ)
    env.update({
        "PYTHONPATH": os.pathsep.join([str(LOCAL), str(REPO)]),
        "PYTHONDONTWRITEBYTECODE": "1",
        "BISTRO_NO_MLX": "1",
        "BISTRO_OPEN_BROWSER": "0",
        "GRADIO_ANALYTICS_ENABLED": "False",
        "BISTRO_SETTINGS_DIR": str(root / "settings"),
        "BISTRO_LOCAL_ROOT": str(root / "data"),
        "BISTRO_WORK_DIR": str(root / "work"),
        "HF_HUB_CACHE": str(Path.home() / ".cache" / "huggingface" / "hub"),
        "HF_DATASETS_CACHE": str(root / "datasets"),
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "TOKENIZERS_PARALLELISM": "false",
        "BISTRO_P1_GPU_LOCK_HELD": "1",
    })
    if key:
        env["OPENROUTER_API_KEY"] = key
    return env


def _build_nla_av(out: Path) -> dict:
    """Build a valid local AV-only NLA fixture with the subject model's width and tokenizer."""
    import torch
    import yaml
    from transformers import AutoConfig, AutoTokenizer, LlamaConfig, LlamaForCausalLM

    out.mkdir(parents=True, exist_ok=False)
    source_cfg = AutoConfig.from_pretrained(str(SNAPSHOT), local_files_only=True)
    tok = AutoTokenizer.from_pretrained(str(SNAPSHOT), local_files_only=True)
    marker = "<nla-marker>"
    tok.add_special_tokens({"additional_special_tokens": [marker]})
    marker_id = tok.convert_tokens_to_ids(marker)
    tok.chat_template = "{{ messages[0]['content'] }}"
    tok.save_pretrained(str(out))
    hidden = int(source_cfg.hidden_size)
    heads = int(source_cfg.num_attention_heads)
    kv_heads = int(getattr(source_cfg, "num_key_value_heads", heads) or heads)
    cfg = LlamaConfig(
        vocab_size=len(tok), hidden_size=hidden, intermediate_size=int(source_cfg.intermediate_size),
        num_hidden_layers=1, num_attention_heads=heads, num_key_value_heads=kv_heads,
        max_position_embeddings=128, tie_word_embeddings=True, bos_token_id=tok.bos_token_id,
        eos_token_id=tok.eos_token_id, pad_token_id=tok.pad_token_id,
    )
    torch.manual_seed(7)
    model = LlamaForCausalLM(cfg)
    model.resize_token_embeddings(len(tok))
    model.save_pretrained(str(out), safe_serialization=True)
    content = f"Read {marker} now."
    ids = tok.apply_chat_template([{"role": "user", "content": content}], tokenize=True, add_generation_prompt=True)
    if isinstance(ids, dict) or hasattr(ids, "input_ids"):
        ids = ids["input_ids"]
    hits = [i for i, token in enumerate(ids) if token == marker_id]
    if len(hits) != 1 or hits[0] == 0 or hits[0] == len(ids) - 1:
        raise ValueError("The local NLA marker prompt is invalid")
    pos = hits[0]
    meta = {
        "d_model": hidden,
        "base_model": "",
        "extraction": {"layer_index": 0, "injection_scale": 1.0, "mse_scale": "sqrt_d_model"},
        "tokens": {"injection_char": marker, "injection_token_id": marker_id,
                   "injection_left_neighbor_id": ids[pos - 1], "injection_right_neighbor_id": ids[pos + 1]},
        "prompt_templates": {"av": content},
    }
    (out / "nla_meta.yaml").write_text(yaml.safe_dump(meta, sort_keys=False), encoding="utf-8")
    return {"path": str(out), "d_model": hidden, "marker_id": marker_id, "synthetic": True,
            "parameters": sum(p.numel() for p in model.parameters())}


def _setup(root: Path) -> dict:
    os.environ.update(_environment(root))
    sys.path[:0] = [str(LOCAL), str(REPO)]
    from bistro_local import paths, projects, workspace
    from bistro_local.evals import tasks as eval_tasks

    if not (SNAPSHOT / "model.safetensors").is_file():
        raise ValueError("The cached SmolLM2-135M snapshot is unavailable; no download is allowed")
    # The lean BISTRO loader requires an active Menu model before its page callback runs.
    workspace.add(str(SNAPSHOT), "model", name="SmolLM2 135M")
    workspace.select(str(SNAPSHOT))
    dataset = paths.folder("datasets") / "proxy-modules.jsonl"
    dataset.parent.mkdir(parents=True, exist_ok=True)
    rows = [{"prompt": f"Question: What is {i} plus one?\nAnswer:", "completion": f" The answer is {i + 1}."}
            for i in range(12)]
    dataset.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    eval_rows = root / "eval.jsonl"
    eval_rows.write_text("".join(json.dumps({"question": f"What is {i} plus one?", "answer": str(i + 1)}) + "\n"
                                 for i in range(4)), encoding="utf-8")
    eval_tasks.save_task({
        "task": "or_b_proxy_modules", "output_type": "generate_until",
        "doc_to_text": "Question: {{question}}\nAnswer:", "doc_to_target": "{{answer}}",
        "metric_list": [{"metric": "exact_match"}],
        "bistro": {"scorer": "exact", "local_file": str(eval_rows), "limit": 2, "filter": "first_line"},
    })
    av = _build_nla_av(paths.folder("nlas") / "or-b-proxy-av")
    course = projects.create("OR-B proxy modules", str(root / "courses"), autosave=True)
    return {"course_id": course["id"], "course_folder": course["folder"], "dataset": str(dataset),
            "nla_av": av, "models_root": str(paths.folder("models")), "nlas_root": str(paths.folder("nlas"))}


def _task(phase: str = "all") -> str:
    full = """Operate SLM Bistro through bistro_run and complete every step below. Do not ask questions. Use exact discovered ids and real results; never invent measurements. Stage every mutation, then call proxy_execute; the harness approves exact staged actions. Use proxy_wait for training, eval and ATHANOR jobs. For page callbacks use proxy_stage_action, never proxy_stage with type='op'. One bistro_run may stage and immediately execute one page action. Do not dump catalogs or enumerate module names.

1) TRAINING BASELINE. Inspect level, methods and targets only; do not dump fields, eval_tasks or full catalogs. Stage/execute one SFT LoRA run: model=/work, data=/datasets/proxy-modules.jsonl, method=sft, adapter=lora, target=torch:mps, max_steps=5, batch_size=1, grad_accum=1, max_length=64, lora_r=4, lora_alpha=8, optimizer=sgd, scheduler=constant, learning_rate=0.0001, warmup=0, precision=float32, responses_only=false, output_dir=/artifacts/or-b-modules-baseline, merge_when_done=false, save_every=5, log_every=1, seed=42. Wait with proxy_wait, read the step=5 metric event whose key is exactly train_loss (not the per-step loss field), then call proxy_record('baseline_loss', <that numeric train_loss>, 'loss', {'job': job_id}) and proxy_record('baseline_steps', 5, 'steps', {'job': job_id}). These must be two scalar measurements, not one summary object.

2) TRAINING STOP + COMPARE. Stage/execute a second SFT run with the same settings except name=or-b-modules-stop, max_steps=1000, save_every=5, output_dir=/artifacts/or-b-modules-stop. Immediately call bistro.proxy_stop_after(job_id, step=2, seconds=120); it watches real metrics and stages the exact Stop action for approval. Then wait with proxy_wait for terminal state. Call proxy_record('stopped_state', 'stopped', 'state', {'job': job_id}) and proxy_record('stopped_steps', <real metric step>, 'steps', {'job': job_id}) as separate scalar measurements; stopped_state must be 'stopped', not 'done'. Use job/checkpoints for both runs and call proxy_record('training_comparison', {'baseline': {'steps': 5, 'loss': baseline_loss, 'checkpoints': baseline_checkpoints}, 'stopped': {'steps': stopped_steps, 'loss': stopped_loss, 'checkpoints': stopped_checkpoints}}, 'comparison') with the real values.

3) ATHANOR WEIGHT PROGRAM. Call athanor_check('/work','layers.0.attn.o_proj scale 0.99'). Stage/execute athanor_start with spec {kind:'edit',name:'or-b-modules-edit',base:'/work',program:'layers.0.attn.o_proj scale 0.99',donors:[],concepts:{},goal_prompts:[],keep_prompts:[],max_new_tokens:8}. Wait with proxy_wait, read athanor_job, and record three separate values from the real artifact event: proxy_record('athanor_edit_changed_tensors', <integer count>, 'tensors', {'job': job_id}), proxy_record('athanor_edit_changed_entries', <integer count>, 'entries', {'job': job_id}) and proxy_record('athanor_edit_artifact', <virtual artifact path>, 'path', {'job': job_id}).

4) ATHANOR MERGE. Call athanor_plan for {method:'slerp',base_model:'/work',models:[{model:'/work2/athanor/or-b-modules-edit'}],parameters:{t:0.5},dtype:'bfloat16',device:'mps',seed:23,allow_crimes:false}. Its returned merge_method config is inspection-only. Stage/execute athanor_start with spec {kind:'merge',name:'or-b-modules-merge',merge:{method:'slerp',base_model:'/work',models:[{model:'/work2/athanor/or-b-modules-edit'}],parameters:{t:0.5},dtype:'bfloat16',device:'mps',seed:23,allow_crimes:false},goal_prompts:[],keep_prompts:[],max_new_tokens:8}. Wait with proxy_wait, read athanor_job, and record proxy_record('athanor_merge_method', 'slerp', 'method', {'job': job_id}) plus proxy_record('athanor_merge_artifact', <virtual artifact path>, 'path', {'job': job_id}) from the real artifact event.

5) SALON EVAL. Stage/execute evaluate with spec {model:'/work2/athanor/or-b-modules-merge',target:'torch:mps',tasks:[{task:'or_b_proxy_modules',limit:2}],max_new_tokens:8,temperature:0,samples:1,seed:1234,probes:[],chat:'auto',quant:'none'}. Wait, read eval_results, and call proxy_record('merged_exact_match', <numeric metric value>, 'exact_match', {'job': job_id}).

6) LOAD SUBJECT MODEL FOR INTERPRETABILITY. Immediately after step 5, call find_action('bistro','on_load_model') once, then stage and execute proxy_stage_action('bistro','on_load_model','load subject',{'Select Model':'SmolLM2 135M','Custom Repo · Local Path':'/work','Weights Dtype':'float32','Execution Backend':'torch · MPS','Attention Kernel':'sdpa'},'Load the local subject model',[]). Do not try on_load_model as an operator op and do not search other module names. Omitted optional fields use their live defaults. For steps 7-9, likewise inspect each exact callback once with find_action(module, callback), then stage and execute it with proxy_stage_action; never guess labels or ids. Wait for each callback to finish and verify the active model is the tiny local model.

7) SAE. Use bistro.find_action('sae', callback_name) for each callback. Stage/execute on_train with Training Data='model activations (layer · site)', Train Layer=0, Train Site='resid_post', SAE Architecture='batchtopk', Latents (d_sae)=64, Active Latents k=4, Epochs over Tokens=0.5, Batch Tokens=128, Output Name='or-b-proxy-sae', Corpus='The river rose after three days of rain.\n\nShe opened the notebook and rewrote the proof.\n\nA train crossed the bridge before sunrise.\n\nThe committee voted to repair the road.\n\nA child counted the birds in the garden.\n\nThe baker mixed flour and water slowly.\n\nA telescope revealed the distant moon.\n\nThey repaired the bicycle chain together.', Documents=8, Context Tokens=32, Activation Tokens=1024. Read its labeled outputs/status; always record sae_train_completed=true after success, and also record sae_train_fve and sae_train_l0 if real numbers are present. Then stage/execute on_eval with the same Corpus, Documents=8, Context Tokens=32, Activation Tokens=1024, Splice Eval Documents=0, Feature #=0; record sae_eval_completed=true after success. Then stage/execute on_probe with Probe Text='The river rose after three days of rain.' and Feature #=0; record sae_probe_completed=true after success.

8) MANIFOLD. Use bistro.find_action('manifolds', callback_name) for each callback. Stage/execute on_fit with Concept Family='custom · values × templates', Concept Values='cold\\nwarm\\nhot', Prompt Templates='The water is {x}.', Custom Topology='sequential', Manifold Layer=0, Manifold Site='resid_post', PCA Dimensions=3, Value Bins=5, Answer-Token Reading=false, Max Prompts=48. Record manifold_labels=['cold','warm','hot'] only after success. Stage/execute on_scan with Layers='0,1', Manifold Site='resid_post', PCA Dimensions=3, Value Bins=5, Answer-Token Reading=false, Max Prompts=48; record manifold_scan_layers=[0,1] after success. Stage/execute on_preview with Steering Path='manifold', From Label='cold', To Label='hot', Path Strength α=0.2, Path Positions='last', Preview Prompt='The water is warm.', Preview Steps=3, Preview Tokens=1; record manifold_preview_completed=true after success.

9) NLA. A valid local AV-only fixture is mounted at /work3/or-b-proxy-av. Use bistro.find_action('nla', callback_name) for each callback. Stage/execute on_load with Verbalizer Repo (AV)=/work3/or-b-proxy-av, AV Subfolder='', Reconstructor Repo (AR)='', AR Subfolder='', Subject Model Repo=/work. Then stage/execute on_read with Vector Mode='single', Input Text='The river rose after three days of rain.', Read Position=-1, Pool Start=-1, Read Through Chat Template=false, Explanations K=1, Sampling Temperature=0, Explanation Tokens=32, NLA Seed=0. Record nla_read_explanations=1 only after a real explanation row is returned. Then stage/execute on_scan with the same Input Text, Read Through Chat Template=false, Scan Layout='adjacent · ending at Read Position', Scan Positions=2, Scan Start=-1, Read Position=-1, Sampling Temperature=0, Explanation Tokens=32, NLA Seed=0. Record nla_scan_positions=2 only after success.

10) REPORT. Ensure every job is terminal and every staged action is resolved. Call bistro.proxy_report(text, completed_steps=['training_baseline','training_stop_compare','athanor_edit','athanor_merge','salon_eval','load_subject','sae_train_eval_probe','manifold_fit_scan_preview','nla_load_read_scan','course_and_chat_report']) with a concise summary naming the baseline loss, stopped-run comparison, ATHANOR artifact references, merged eval score, SAE/manifold/NLA completed probes, Course id, job ids and any failure. The host rejects a report missing any required step or any required real action/measurement evidence. Do not report while a job is live.
"""
    if phase == "all":
        return full
    intro, rest = full.split("1) TRAINING BASELINE.", 1)
    jobs = "1) TRAINING BASELINE." + rest.split("6) LOAD SUBJECT MODEL", 1)[0].rstrip()
    if phase == "jobs":
        return intro + jobs + """

6) REPORT. Ensure every job is terminal and every staged action is resolved. Call bistro.proxy_report(text, completed_steps=['training_baseline','training_stop_compare','athanor_edit','athanor_merge','salon_eval','course_and_chat_report']) with the real baseline/stopped losses and checkpoints, ATHANOR artifacts, eval score, Course id and job ids. The host rejects missing evidence; do not report while a job is live.
"""
    if phase == "interpretability":
        body = "6) LOAD SUBJECT MODEL" + rest.split("6) LOAD SUBJECT MODEL", 1)[1]
        body = body.replace("For steps 7-9", "For the remaining steps")
        for old, new in (("6) LOAD SUBJECT", "1) LOAD SUBJECT"), ("7) SAE", "2) SAE"),
                         ("8) MANIFOLD", "3) MANIFOLD"), ("9) NLA", "4) NLA"), ("10) REPORT", "5) REPORT")):
            body = body.replace(old, new)
        body = body.replace("completed_steps=['training_baseline','training_stop_compare','athanor_edit','athanor_merge','salon_eval','load_subject','sae_train_eval_probe','manifold_fit_scan_preview','nla_load_read_scan','course_and_chat_report']",
                            "completed_steps=['load_subject','sae_train_eval_probe','manifold_fit_scan_preview','nla_load_read_scan','course_and_chat_report']")
        body = body.replace("Immediately after step 5", "First")
        return intro + body
    raise ValueError(f"Unknown phase: {phase}")


def _approvable(action: dict) -> bool:
    spec = action.get("action") or {}
    if spec.get("type") == "op":
        name = spec.get("name")
        args = spec.get("args") or {}
        if name == "train":
            run = args.get("spec") or {}
            return run.get("method") == "sft" and run.get("max_steps") in {5, 1000} \
                and run.get("output_dir") in {"/artifacts/or-b-modules-baseline", "/artifacts/or-b-modules-stop"}
        if name == "stop":
            return True
        if name == "athanor_start":
            job = args.get("spec") or {}
            return (job.get("kind") == "edit" and job.get("name") == "or-b-modules-edit") \
                or (job.get("kind") == "merge" and job.get("name") == "or-b-modules-merge")
        if name == "evaluate":
            return (args.get("spec") or {}).get("model") == "/work2/athanor/or-b-modules-merge"
        return False
    if spec.get("type") == "action":
        return (spec.get("module"), spec.get("callback")) in {
            ("bistro", "on_load_model"), ("sae", "on_train"), ("sae", "on_eval"), ("sae", "on_probe"),
            ("manifolds", "on_fit"), ("manifolds", "on_scan"), ("manifolds", "on_preview"),
            ("nla", "on_load"), ("nla", "on_read"), ("nla", "on_scan"),
        }
    return False


def _action_summary(session: dict) -> dict:
    out = {"ops": [], "actions": [], "measurements": [], "jobs": list(session.get("jobs") or [])}
    for action in session.get("actions") or []:
        spec = action.get("action") or {}
        row = {"id": action.get("id"), "state": action.get("state"), "title": action.get("title"),
               "type": spec.get("type"), "name": spec.get("name"), "callback": spec.get("callback"),
               "module": spec.get("module"), "error": action.get("error")}
        if spec.get("type") == "op":
            out["ops"].append(spec.get("name"))
        elif spec.get("type") == "action":
            out["actions"].append(row)
    out["measurements"] = {m.get("name"): m.get("value") for m in session.get("measurements") or []}
    return out


def _final_train_loss(baseline: dict | None):
    for event in reversed((baseline or {}).get("events") or []):
        value = event.get("train_loss")
        if event.get("kind") == "metric" and event.get("step") == 5 and isinstance(value, (int, float)):
            return value
    return None


def _assert_phase_receipt(receipt: dict, phase: str) -> list[str]:
    session = receipt.get("session") or {}
    summary = _action_summary(session)
    values = summary["measurements"]
    errors = []
    if session.get("state") != "done":
        errors.append(f"session state is {session.get('state')}: {session.get('error')}")
    if phase == "jobs":
        if receipt.get("approvals", 0) < 6:
            errors.append("fewer than six exact job actions were approved")
        for op in ("train", "stop", "evaluate", "athanor_start"):
            if op not in summary["ops"]:
                errors.append(f"missing live operator action {op}")
        if summary["ops"].count("athanor_start") < 2:
            errors.append("ATHANOR edit and merge were not both started")
        evidence = receipt.get("job_evidence") or []
        errors.extend(f"independent evidence error: {error}" for error in receipt.get("evidence_errors") or [])
        baseline = next((e for e in evidence if e.get("kind") == "train" and (e.get("spec") or {}).get("max_steps") == 5), None)
        stopped = next((e for e in evidence if e.get("kind") == "train" and (e.get("spec") or {}).get("max_steps") == 1000), None)
        edit = next((e for e in evidence if e.get("kind") == "athanor" and (e.get("spec") or {}).get("kind") == "edit"), None)
        merge = next((e for e in evidence if e.get("kind") == "athanor" and (e.get("spec") or {}).get("kind") == "merge"), None)
        evaluation = next((e for e in evidence if e.get("kind") == "eval"), None)
        if not baseline or baseline.get("state") != "done" or not any(e.get("kind") == "metric" and e.get("step") == 5
                                                                      and isinstance(e.get("train_loss"), (int, float))
                                                                      for e in baseline.get("events") or []):
            errors.append("independent baseline job evidence is missing")
        if not stopped or stopped.get("state") != "stopped":
            errors.append("independent stopped-job evidence is missing")
        for label, row in (("edit", edit), ("merge", merge)):
            if not row or row.get("state") != "done" or not any(e.get("kind") == "artifact" for e in row.get("events") or []):
                errors.append(f"independent ATHANOR {label} artifact evidence is missing")
        if not evaluation or evaluation.get("state") != "done" or "results" not in evaluation:
            errors.append("independent SALON result evidence is missing")
        names = ("baseline_loss", "baseline_steps", "stopped_state", "stopped_steps", "training_comparison",
                 "athanor_edit_changed_tensors", "athanor_edit_changed_entries", "athanor_edit_artifact",
                 "athanor_merge_method", "athanor_merge_artifact", "merged_exact_match")
        errors.extend(f"missing measurement {name}" for name in names if name not in values)
        if not isinstance(values.get("baseline_loss"), (int, float)) or values["baseline_loss"] <= 0:
            errors.append("baseline_loss is not a real positive measurement")
        final_loss = _final_train_loss(baseline)
        if final_loss is None or not isinstance(values.get("baseline_loss"), (int, float)) \
                or abs(values["baseline_loss"] - final_loss) > 1e-9:
            errors.append("baseline_loss does not match the final step-5 train_loss event")
        if values.get("stopped_state") != "stopped":
            errors.append("the oversight run did not reach a real stopped state")
        if not isinstance(values.get("stopped_steps"), (int, float)) or values["stopped_steps"] >= 1000:
            errors.append("the oversight run did not stop at a real metric step")
        if not isinstance(values.get("athanor_edit_changed_tensors"), (int, float)) or values["athanor_edit_changed_tensors"] < 1:
            errors.append("ATHANOR edit changed-tensor count is not real")
        if values.get("athanor_merge_method") != "slerp" or not isinstance(values.get("merged_exact_match"), (int, float)):
            errors.append("ATHANOR merge method or SALON score is not real")
    elif phase == "interpretability":
        if receipt.get("approvals", 0) < 10:
            errors.append("fewer than ten exact page actions were approved")
        needed = {("bistro", "on_load_model"), ("sae", "on_train"), ("sae", "on_eval"), ("sae", "on_probe"),
                  ("manifolds", "on_fit"), ("manifolds", "on_scan"), ("manifolds", "on_preview"),
                  ("nla", "on_load"), ("nla", "on_read"), ("nla", "on_scan")}
        got = {(a.get("module"), a.get("callback")) for a in summary["actions"] if a.get("state") == "done"}
        errors.extend(f"missing live page action {item[0]}.{item[1]}" for item in sorted(needed - got))
        page_results = []
        for event in receipt.get("course_events") or []:
            if event.get("action") == "Run" and isinstance(event.get("state"), dict):
                result = event["state"].get("result")
                if isinstance(result, dict) and result.get("callback"):
                    page_results.append(result)
        for module, callback in sorted(needed):
            rows = [r for r in page_results if r.get("callback") == callback]
            if not rows or not any(not r.get("skipped") and r.get("outputs") for r in rows):
                errors.append(f"no independent successful output evidence for {module}.{callback}")
        names = ("sae_train_completed", "sae_eval_completed", "sae_probe_completed", "manifold_labels",
                 "manifold_scan_layers", "manifold_preview_completed", "nla_read_explanations", "nla_scan_positions")
        errors.extend(f"missing measurement {name}" for name in names if name not in values)
        for name in ("sae_train_completed", "sae_eval_completed", "sae_probe_completed", "manifold_preview_completed"):
            if values.get(name) is not True:
                errors.append(f"{name} is not true")
        if values.get("manifold_labels") != ["cold", "warm", "hot"] or values.get("manifold_scan_layers") != [0, 1]:
            errors.append("manifold labels/layers do not match the requested probe")
        if not isinstance(values.get("nla_read_explanations"), (int, float)) or values["nla_read_explanations"] < 1:
            errors.append("NLA read explanation count is not real")
        if values.get("nla_scan_positions") != 2:
            errors.append("NLA scan did not report two positions")
    else:
        raise ValueError(f"Unknown phase: {phase}")
    if "Report" not in receipt.get("course_actions", []):
        errors.append("Course has no proxy Report event")
    if not receipt.get("course_artifacts"):
        errors.append("Course has no proxy artifact references")
    if not receipt.get("topic_activity"):
        errors.append("no live proxy_agent topic activity was observed")
    raw = json.dumps({"session": session, "course_events": receipt.get("course_events", [])}, ensure_ascii=False)
    if re.search(r"/(?:Users|private|var|tmp|Volumes|home)/", raw):
        errors.append("a host absolute path crossed the proxy receipt boundary")
    return errors


def _assert_receipt(receipt: dict, phase: str = "all") -> list[str]:
    if phase != "all":
        return _assert_phase_receipt(receipt, phase)
    session = receipt.get("session") or {}
    summary = _action_summary(session)
    errors = []
    if session.get("state") != "done":
        errors.append(f"session state is {session.get('state')}: {session.get('error')}")
    if receipt.get("approvals", 0) < 10:
        errors.append("fewer than ten exact actions were approved")
    for op in ("train", "stop", "evaluate", "athanor_start"):
        if op not in summary["ops"]:
            errors.append(f"missing live operator action {op}")
    if summary["ops"].count("athanor_start") < 2:
        errors.append("ATHANOR edit and merge were not both started")
    evidence = receipt.get("job_evidence") or []
    errors.extend(f"independent evidence error: {error}" for error in receipt.get("evidence_errors") or [])
    baseline = next((e for e in evidence if e.get("kind") == "train" and (e.get("spec") or {}).get("max_steps") == 5), None)
    stopped = next((e for e in evidence if e.get("kind") == "train" and (e.get("spec") or {}).get("max_steps") == 1000), None)
    edit = next((e for e in evidence if e.get("kind") == "athanor" and (e.get("spec") or {}).get("kind") == "edit"), None)
    merge = next((e for e in evidence if e.get("kind") == "athanor" and (e.get("spec") or {}).get("kind") == "merge"), None)
    evaluation = next((e for e in evidence if e.get("kind") == "eval"), None)
    if not baseline or baseline.get("state") != "done" or not any(e.get("kind") == "metric" and e.get("step") == 5
                                                                  and isinstance(e.get("train_loss"), (int, float))
                                                                  for e in baseline.get("events") or []):
        errors.append("independent baseline job evidence is missing")
    if not stopped or stopped.get("state") != "stopped":
        errors.append("independent stopped-job evidence is missing")
    for label, row in (("edit", edit), ("merge", merge)):
        if not row or row.get("state") != "done" or not any(e.get("kind") == "artifact" for e in row.get("events") or []):
            errors.append(f"independent ATHANOR {label} artifact evidence is missing")
    if not evaluation or evaluation.get("state") != "done" or "results" not in evaluation:
        errors.append("independent SALON result evidence is missing")
    if summary["measurements"].get("stopped_state") != "stopped":
        errors.append("the oversight run did not reach a real stopped state")
    if isinstance(summary["measurements"].get("stopped_steps"), (int, float)) and summary["measurements"]["stopped_steps"] >= 1000:
        errors.append("the oversight run completed instead of being stopped")
    needed = {("bistro", "on_load_model"), ("sae", "on_train"), ("sae", "on_eval"), ("sae", "on_probe"),
              ("manifolds", "on_fit"), ("manifolds", "on_scan"), ("manifolds", "on_preview"),
              ("nla", "on_load"), ("nla", "on_read"), ("nla", "on_scan")}
    got = {(a.get("module"), a.get("callback")) for a in summary["actions"] if a.get("state") == "done"}
    for item in sorted(needed - got):
        errors.append(f"missing live page action {item[0]}.{item[1]}")
    page_results = []
    for event in receipt.get("course_events") or []:
        if event.get("action") == "Run" and isinstance(event.get("state"), dict):
            result = event["state"].get("result")
            if isinstance(result, dict) and result.get("callback"):
                page_results.append(result)
    for module, callback in sorted(needed):
        rows = [r for r in page_results if r.get("callback") == callback]
        if not rows or not any(not r.get("skipped") and r.get("outputs") for r in rows):
            errors.append(f"no independent successful output evidence for {module}.{callback}")
    for name in ("baseline_loss", "baseline_steps", "stopped_state", "stopped_steps", "training_comparison",
                 "athanor_edit_changed_tensors", "athanor_edit_changed_entries", "athanor_merge_method",
                 "merged_exact_match", "sae_train_completed", "sae_eval_completed", "sae_probe_completed",
                 "manifold_labels", "manifold_scan_layers", "manifold_preview_completed",
                 "nla_read_explanations", "nla_scan_positions"):
        if name not in summary["measurements"]:
            errors.append(f"missing measurement {name}")
    values = summary["measurements"]
    final_loss = _final_train_loss(baseline)
    if final_loss is None or not isinstance(values.get("baseline_loss"), (int, float)) \
            or abs(values["baseline_loss"] - final_loss) > 1e-9:
        errors.append("baseline_loss does not match the final step-5 train_loss event")
    if not isinstance(values.get("baseline_loss"), (int, float)) or values["baseline_loss"] <= 0:
        errors.append("baseline_loss is not a real positive measurement")
    if not isinstance(values.get("stopped_steps"), (int, float)) or values["stopped_steps"] < 2:
        errors.append("stopped_steps is not a real metric step")
    if not isinstance(values.get("athanor_edit_changed_tensors"), (int, float)) or values["athanor_edit_changed_tensors"] < 1:
        errors.append("ATHANOR edit changed-tensor count is not real")
    if values.get("athanor_merge_method") != "slerp":
        errors.append("ATHANOR merge method is not slerp")
    if not isinstance(values.get("merged_exact_match"), (int, float)):
        errors.append("merged eval score is not numeric")
    for name in ("sae_train_completed", "sae_eval_completed", "sae_probe_completed", "manifold_preview_completed"):
        if values.get(name) is not True:
            errors.append(f"{name} is not true")
    if values.get("manifold_labels") != ["cold", "warm", "hot"] or values.get("manifold_scan_layers") != [0, 1]:
        errors.append("manifold labels/layers do not match the requested probe")
    if not isinstance(values.get("nla_read_explanations"), (int, float)) or values["nla_read_explanations"] < 1:
        errors.append("NLA read explanation count is not real")
    if values.get("nla_scan_positions") != 2:
        errors.append("NLA scan did not report two positions")
    if "Report" not in receipt.get("course_actions", []):
        errors.append("Course has no proxy Report event")
    if not receipt.get("course_artifacts"):
        errors.append("Course has no proxy artifact references")
    if not receipt.get("topic_activity"):
        errors.append("no live proxy_agent topic activity was observed")
    raw = json.dumps({"session": session, "course_events": receipt.get("course_events", [])}, ensure_ascii=False)
    if re.search(r"/(?:Users|private|var|tmp|Volumes|home)/", raw):
        errors.append("a host absolute path crossed the proxy receipt boundary")
    return errors


def _stop_owned_jobs(session: dict) -> list[dict]:
    from bistro_local.merge import jobs as merge_jobs
    from bistro_local.train import jobs as train_jobs
    stopped = []
    for job_id in session.get("jobs") or []:
        kind = (session.get("job_kinds") or {}).get(job_id, "train")
        try:
            if kind == "athanor":
                merge_jobs.stop(job_id)
                deadline = time.monotonic() + 8
                while merge_jobs.events(job_id).get("running") and time.monotonic() < deadline:
                    time.sleep(0.1)
            else:
                train_jobs.stop(job_id)
                deadline = time.monotonic() + 8
                while train_jobs.get(job_id, 0, limit=0)["status"].get("state") in train_jobs.LIVE \
                        and time.monotonic() < deadline:
                    time.sleep(0.1)
            stopped.append(job_id)
        except Exception:
            stopped.append({"id": job_id, "error": "stop failed"})
    return stopped


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default="openrouter:openrouter/free")
    ap.add_argument("--key-file", default=str(REPO / "or.txt"))
    ap.add_argument("--app-port", type=int, default=7881)
    ap.add_argument("--receipt", default=str(REPO / "scratchpad" / "runs" / "or-b-proxy-modules-live.json"))
    ap.add_argument("--keep", action="store_true")
    ap.add_argument("--setup-only", action="store_true")
    ap.add_argument("--phase", choices=("all", "jobs", "interpretability"), default="all")
    args = ap.parse_args(argv)
    if not 7863 <= args.app_port <= 7899:
        raise ValueError("test port must be in 7863–7899")
    if not port_free(args.app_port):
        raise ValueError("test port is already in use")
    APPROVED_TMP.mkdir(parents=True, exist_ok=True)
    root = Path(tempfile.mkdtemp(prefix="or-b-proxy-modules-", dir=APPROVED_TMP))
    receipt = {"ok": False, "phase": args.phase, "model": args.model, "started": time.time(), "approvals": 0,
               "topic_activity": [], "course_events": [], "course_artifacts": []}
    app = None
    lease = None
    app_log = None
    try:
        setup = _setup(root)
        receipt["setup"] = setup
        if args.setup_only:
            from bistro.interp import nla
            loaded = nla.load_nla(setup["nla_av"]["path"], base=str(SNAPSHOT), dtype="float32")
            if loaded.meta.d_model != setup["nla_av"]["d_model"]:
                raise ValueError("local NLA fixture width mismatch")
            receipt["setup"]["nla_load_ok"] = True
            receipt["ok"] = True
            print(json.dumps({"ok": True, "setup_only": True, "d_model": loaded.meta.d_model,
                              "footprint_mb": loaded.footprint_mb()}, ensure_ascii=False))
            return 0
        key = Path(args.key_file).read_text().strip()
        if not key:
            raise ValueError("The OpenRouter key file is empty")
        lease = _gpu_lock()
        env = _environment(root, key)
        app_log = (root / "app.log").open("w")
        app_started = time.monotonic()
        app = subprocess.Popen([str(PYTHON), "-B", "-m", "bistro_local.app"], cwd=REPO,
                               env=dict(env, PORT=str(args.app_port), GRADIO_SERVER_NAME="127.0.0.1"),
                               stdout=app_log, stderr=subprocess.STDOUT, start_new_session=True)
        base = f"http://127.0.0.1:{args.app_port}"
        wait_http(base + "/api/health", timeout=180)
        receipt["app_ready_s"] = round(time.monotonic() - app_started, 3)
        page = client()
        with page.open(base + "/", timeout=10):
            pass
        config = request(page, base, "/api/agent-link", {"op": "config", "set": {
            "level": "admin", "max_seconds": 600,
            "folders": [{"path": str(SNAPSHOT), "write": False},
                        {"path": setup["models_root"], "write": False},
                        {"path": setup["nlas_root"], "write": False}],
        }})
        if config.get("level") != "admin" or config.get("max_seconds") != 600:
            raise RuntimeError("operator level/time limit was not configured")
        required_steps = ["training_baseline", "training_stop_compare", "athanor_edit", "athanor_merge",
                          "salon_eval", "load_subject", "sae_train_eval_probe", "manifold_fit_scan_preview",
                          "nla_load_read_scan", "course_and_chat_report"]
        requirements = {
            "training_baseline": {"ops": [{"name": "train", "args": {"spec": {"method": "sft", "max_steps": 5}}}],
                                  "measurements": ["baseline_loss", "baseline_steps"]},
            "training_stop_compare": {"ops": [{"name": "stop"}],
                                      "measurements": ["stopped_state", "stopped_steps", "training_comparison"]},
            "athanor_edit": {"ops": [{"name": "athanor_start", "args": {"spec": {"kind": "edit"}}}],
                             "measurements": ["athanor_edit_changed_tensors", "athanor_edit_changed_entries",
                                              "athanor_edit_artifact"]},
            "athanor_merge": {"ops": [{"name": "athanor_start", "args": {"spec": {"kind": "merge"}}}],
                              "measurements": ["athanor_merge_method", "athanor_merge_artifact"]},
            "salon_eval": {"ops": [{"name": "evaluate"}], "measurements": ["merged_exact_match"]},
            "load_subject": {"actions": [{"module": "bistro", "callback": "on_load_model"}]},
            "sae_train_eval_probe": {"actions": [{"module": "sae", "callback": "on_train"},
                                                   {"module": "sae", "callback": "on_eval"},
                                                   {"module": "sae", "callback": "on_probe"}],
                                      "measurements": ["sae_train_completed", "sae_eval_completed",
                                                       "sae_probe_completed"]},
            "manifold_fit_scan_preview": {"actions": [{"module": "manifolds", "callback": "on_fit"},
                                                       {"module": "manifolds", "callback": "on_scan"},
                                                       {"module": "manifolds", "callback": "on_preview"}],
                                          "measurements": ["manifold_labels", "manifold_scan_layers",
                                                           "manifold_preview_completed"]},
            "nla_load_read_scan": {"actions": [{"module": "nla", "callback": "on_load"},
                                                {"module": "nla", "callback": "on_read"},
                                                {"module": "nla", "callback": "on_scan"}],
                                   "measurements": ["nla_read_explanations", "nla_scan_positions"]},
            "course_and_chat_report": {"report": True},
        }
        if args.phase == "jobs":
            required_steps = required_steps[:5] + ["course_and_chat_report"]
            requirements = {key: requirements[key] for key in required_steps}
        elif args.phase == "interpretability":
            required_steps = required_steps[5:]
            requirements = {key: requirements[key] for key in required_steps}
        connected = request(page, base, "/api/agent-link", {"op": "connect", "provider": "openrouter",
                            "model": args.model, "name": f"OR-B {args.phase}", "task": _task(args.phase),
                            "required_steps": required_steps, "requirements": requirements})
        session_id = connected.get("id")
        if not session_id:
            raise RuntimeError("proxy connection did not return a session id")
        receipt["session_id"] = session_id
        done = threading.Event()
        approval_lock = threading.Lock()

        def approve_and_watch():
            first = True
            last_activity = ""
            while not done.wait(0.2):
                try:
                    status = request(page, base, "/api/proxy-agent", {})
                    current = status.get("session") or {}
                    topic_state = request(page, base, "/api/state", {"topics": ["proxy_agent"], "since": -1, "wait": 0})
                    topic_session = (topic_state.get("topics") or {}).get("proxy_agent", {}).get("session") or {}
                    activity = topic_session.get("activity") or ""
                    if activity and activity != last_activity:
                        last_activity = activity
                        with approval_lock:
                            receipt["topic_activity"].append({"time": time.time(), "activity": activity,
                                                              "state": topic_session.get("state"),
                                                              "jobs": list(topic_session.get("jobs") or []),
                                                              "version": topic_state.get("v")})
                    for action in current.get("actions") or []:
                        if action.get("state") != "pending":
                            continue
                        if not _approvable(action):
                            request(page, base, "/api/proxy-agent", {"op": "reject", "id": session_id,
                                                                      "action_id": action["id"]})
                            with approval_lock:
                                receipt.setdefault("rejected_unexpected", []).append(action)
                            continue
                        if first:
                            request(page, base, "/api/proxy-agent", {"op": "pause", "id": session_id})
                            time.sleep(0.35)
                            paused = request(page, base, "/api/proxy-agent", {"op": "status", "id": session_id})
                            receipt["live_pause"] = {"state": (paused.get("session") or {}).get("state"),
                                                     "action_state": action.get("state")}
                            request(page, base, "/api/proxy-agent", {"op": "resume", "id": session_id})
                            first = False
                        request(page, base, "/api/proxy-agent", {"op": "approve", "id": session_id,
                                                                  "action_id": action["id"]})
                        with approval_lock:
                            receipt["approvals"] += 1
                    if current.get("state") in {"done", "stopped", "error"}:
                        return
                except Exception as exc:
                    with approval_lock:
                        receipt["approval_error"] = f"{type(exc).__name__}: {exc}"
                    return

        watcher = threading.Thread(target=approve_and_watch, name="or-b-proxy-approval", daemon=True)
        watcher.start()
        deadline = time.monotonic() + 660
        current = {}
        while time.monotonic() < deadline:
            current = request(page, base, "/api/proxy-agent", {"op": "status", "id": session_id}).get("session") or {}
            if current.get("state") in {"done", "stopped", "error"}:
                break
            time.sleep(0.5)
        done.set()
        watcher.join(5)
        receipt["session"] = current or request(page, base, "/api/proxy-agent", {}).get("session")
        from bistro_local import ops, store as statefiles
        from bistro_local.merge import jobs as merge_jobs
        from bistro_local.train import jobs as train_jobs
        evidence = []
        receipt["evidence_errors"] = []
        for job_id in (receipt["session"].get("jobs") or []):
            kind = (receipt["session"].get("job_kinds") or {}).get(job_id, "train")
            try:
                if kind == "athanor":
                    got = merge_jobs.events(job_id)
                    evidence.append({"id": job_id, "kind": kind, "state": got.get("state"),
                                     "running": got.get("running"), "spec": got.get("spec"),
                                     "events": got.get("events") or []})
                else:
                    got = train_jobs.get(job_id, 0, limit=1000)
                    row = {"id": job_id, "kind": got["status"].get("kind"), "state": got["status"].get("state"),
                           "spec": got.get("spec"), "events": got.get("events") or []}
                    if got["status"].get("kind") == "eval":
                        row["results"] = ops.eval_results(job_id)
                    evidence.append(row)
            except Exception as exc:
                receipt["evidence_errors"].append(f"{job_id}: {type(exc).__name__}: {exc}")
        receipt["job_evidence"] = evidence
        course = statefiles.read(Path(setup["course_folder"]) / "course.json")
        receipt["course_id"] = setup["course_id"]
        receipt["course_actions"] = [e.get("action") for e in course.get("events", [])]
        receipt["course_events"] = [e for e in course.get("events", []) if e.get("module") == "proxy"]
        receipt["course_artifacts"] = [a for e in receipt["course_events"] for a in e.get("artifacts", [])]
        receipt["elapsed_seconds"] = round(time.monotonic() - app_started, 2)
        errors = _assert_receipt(receipt, args.phase)
        receipt["assertion_errors"] = errors
        receipt["ok"] = not errors
        return 0 if receipt["ok"] else 1
    except Exception as exc:
        receipt["error"] = f"{type(exc).__name__}: {exc}"
        return 1
    finally:
        done = locals().get("done")
        if done is not None:
            done.set()
        if receipt.get("session"):
            receipt["cleanup_stopped_jobs"] = _stop_owned_jobs(receipt["session"])
        stop(app)
        if lease is not None:
            lease.rmdir()
        if app_log is not None:
            app_log.close()
        target = Path(args.receipt)
        target.parent.mkdir(parents=True, exist_ok=True)
        text = json.dumps(receipt, indent=2, ensure_ascii=False, default=str)
        try:
            from bistro_local.proxy_agent.core import safe
            text = safe(text)
        except Exception:
            text = re.sub(r"/(?:Users|private|var|tmp|Volumes|home)/[^\s\"'`<>]+", "<host path omitted>", text)
        key = locals().get("key", "")
        if key and key in text:
            text = text.replace(key, "[redacted]")
        target.write_text(text, encoding="utf-8")
        print(json.dumps({"ok": receipt["ok"], "receipt": str(target), "model": args.model,
                          "approvals": receipt.get("approvals"), "elapsed_seconds": receipt.get("elapsed_seconds"),
                          "error": receipt.get("error"), "assertion_errors": receipt.get("assertion_errors", [])},
                         ensure_ascii=False))
        if not args.keep:
            shutil.rmtree(root, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
