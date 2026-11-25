"""Lifecycle and backpressure for a native MLX subprocess; its dependency layer is independent of Gradio.

No shell or network listener. A private stdin/stdout protocol carries one request at a time. Cancellation drains
that request before the next, and an abandoned worker is terminated rather than leaving an orphaned GPU model.
"""
from __future__ import annotations

import atexit
import json
import os
import queue
import subprocess
import sys
import threading
import time
import uuid
from collections import deque
from dataclasses import asdict, dataclass
from pathlib import Path

from . import HAS_MLX, paths
from .layer_environment import environment


def python() -> str:
    # Media remains a separate process for cancellation and Metal thread affinity,
    # but shares the selected application environment and its dependency versions.
    return sys.executable


def installed() -> dict:
    """Read layer metadata without starting a model process during UI construction."""
    import importlib.metadata as md
    env = Path(python()).parent.parent
    sites = list(env.glob("lib/python*/site-packages"))
    distributions = list(md.distributions(path=[str(p) for p in sites]))
    values = {d.metadata["Name"].lower().replace("_", "-"): d.version for d in distributions if d.metadata["Name"]}
    return {"python": python(), "mlx-vlm": values.get("mlx-vlm", ""), "layered": env != Path(sys.prefix)}


def config(repo: str, token: str | None = None) -> dict:
    p = Path(repo)
    if not p.is_dir():
        from huggingface_hub import hf_hub_download
        from huggingface_hub.errors import LocalEntryNotFoundError
        try:
            file = hf_hub_download(repo, "config.json", token=token, local_files_only=True)
        except LocalEntryNotFoundError:
            file = hf_hub_download(repo, "config.json", token=token)
        p = Path(file).parent
    return json.loads((p / "config.json").read_text())


def _has_model(package: str, model_type: str) -> bool:
    """Whether an installed MLX package ships a model module for this model_type, read from the file tree (no import)."""
    import importlib.util
    try:
        spec = importlib.util.find_spec(package)
    except (ImportError, ValueError):
        return False
    if spec is None or not spec.submodule_search_locations:
        return False
    name = model_type.replace("-", "_")
    for root in spec.submodule_search_locations:
        base = Path(root) / "models"
        if (base / f"{name}.py").is_file() or (base / name / "__init__.py").is_file():
            return True
    if package == "mlx_lm":
        from .mlx_models import has_model
        return has_model(name)
    return False


def wants(cfg: dict) -> bool:
    """Route by actual checkpoint components, independent of whether it also has custom code or auto_map. Text models
    that only mlx-vlm implements (LFM3 while mlx-lm lacks it) go here too."""
    mt = str(cfg.get("model_type", "")).lower()
    return bool(any(cfg.get(k) for k in ("vision_config", "vision_tower", "audio_config", "audio_encoder_config",
                                         "decision_types", "decision_config")) or any(
        word in mt for word in ("vl", "omni", "decider", "d1_")) or (
        mt and not _has_model("mlx_lm", mt) and _has_model("mlx_vlm", mt)))


class Worker:
    def __init__(self, command=None, source_mode=True):
        self.command = command
        self.source_mode = source_mode
        self.process = None
        self.lock = threading.RLock()
        self.write_lock = threading.Lock()
        self.lines = queue.Queue(maxsize=128)
        self.diagnostics = deque(maxlen=48)
        self.metrics = {}

    def start(self):
        if self.process is not None and self.process.poll() is None:
            return
        self.lines = queue.Queue(maxsize=128)
        self.metrics = {}
        interpreter = self.command[0] if self.command else python()
        env, layered = environment(interpreter)
        env.update(PYTHONUNBUFFERED="1", TOKENIZERS_PARALLELISM="false", PYTHONDONTWRITEBYTECODE="1")
        if self.command:
            command = list(self.command)
        elif self.source_mode:
            code = Path(__file__).resolve().parent
            candidates = [code.parent / "bistro", code.parent.parent / "bistro"]
            source = next((p for p in candidates if (p / "__init__.py").is_file()), None)
            command = [interpreter, str(code / "native_bootstrap.py"), "--source", str(code)]
            if source is not None:
                command += ["--bistro", str(source)]
        else:
            command = [interpreter, "-m", "bistro_local.native_worker"]
        if layered:
            command.insert(1, "-S")  # all library paths come from relative metadata; no stale sitecustomize code
        self.process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                        text=True, bufsize=1, env=env, start_new_session=os.name != "nt")
        process, output = self.process, self.lines
        def read():
            try:
                for line in process.stdout:
                    try:
                        item = json.loads(line)
                    except ValueError:
                        self.diagnostics.append(line[-400:])
                        continue
                    if item.get("event")=="topic":
                        from .progress import receive
                        receive(item["topic"],item["value"],relay=True)
                        continue
                    if isinstance(item.get("metrics"), dict) and self.process is process:
                        self.metrics = dict(item["metrics"])
                    while True:
                        try:
                            output.put(item, timeout=0.1)
                            break
                        except queue.Full:
                            if self.process is not process:
                                return
            finally:
                # Consumers also check the process status, so a full queue does not block shutdown.
                try:
                    output.put_nowait(None)
                except queue.Full:
                    pass
        def errors():
            for line in process.stderr:
                self.diagnostics.append(line.rstrip()[-400:])
        threading.Thread(target=read, daemon=True, name="bistro-native-output").start()
        threading.Thread(target=errors, daemon=True, name="bistro-native-errors").start()

    def send(self, message):
        with self.write_lock:
            self.process.stdin.write(json.dumps(message, ensure_ascii=False) + "\n")
            self.process.stdin.flush()

    def request(self, method, params=None, stop=None, timeout=300):
        with self.lock:
            self.start()
            id, complete, cancelled = uuid.uuid4().hex, False, None
            self.send({"id": id, "method": method, "params": params or {}})
            deadline = time.monotonic() + timeout
            try:
                while True:
                    if stop is not None and stop.is_set() and cancelled is None:
                        self.send({"method": "cancel"})
                        cancelled = time.monotonic()
                    if time.monotonic() > deadline or (cancelled is not None and time.monotonic() - cancelled > 15):
                        raise TimeoutError("Native worker did not finish; its process will be released")
                    try:
                        message = self.lines.get(timeout=0.05)
                    except queue.Empty:
                        if self.process.poll() is not None:
                            raise RuntimeError("Native worker exited: " + "\n".join(self.diagnostics)[-1800:])
                        continue
                    if message is None:
                        raise RuntimeError("Native worker closed its output: " + "\n".join(self.diagnostics)[-1800:])
                    if message.get("id") != id:
                        continue
                    event, data = message["event"], message.get("data")
                    if event == "end":
                        complete = True
                        break
                    if event == "error":
                        raise ValueError(f"{data['type']}: {data['message']}")
                    yield event, data
            finally:
                if not complete:
                    self.close()

    def call(self, method, params=None, **kwargs):
        result = None
        for event, data in self.request(method, params, **kwargs):
            if event == "result":
                result = data
        return result

    def close(self):
        # Unload/quit can arrive while another thread owns the streaming lock. Ask it to stop before waiting.
        if self.process is not None and self.process.poll() is None:
            try:
                self.send({"method": "cancel"})
            except (OSError, ValueError):
                pass
        with self.lock:
            p, self.process = self.process, None
            self.metrics = {}
            if p is None:
                return
            try:
                p.stdin.close()
                p.wait(timeout=2)
            except (OSError, subprocess.TimeoutExpired):
                p.terminate()
                try:
                    p.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    p.kill()
                    p.wait(timeout=3)
            for pipe in (p.stdin, p.stdout, p.stderr):
                if pipe is not None:
                    pipe.close()


WORKER = Worker()


@dataclass
class NativeBundle:
    repo_id: str
    key: str
    load_s: float
    info: dict
    runtime: str = "mlx-vlm"
    modality: str = "vision-text"
    model: object = None
    tokenizer: object = None
    n_params: int = 0

    @property
    def reasoning(self):
        from bistro.model_metadata import ReasoningCapability
        return ReasoningCapability(supported=True, mechanism="template_kwarg:enable_thinking",
                                   note="Native processor controls reasoning where supported by the checkpoint")

    @property
    def max_context_length(self):
        return int(self.info.get("context") or 0)

    def summary(self):
        return (f"✓ {self.repo_id} · MLX multimodal · {self.info.get('model_type')} · "
                f"{self.info.get('weight_bytes', 0) / 2**30:.2f}G weights · load {self.load_s:.1f}s")


CURRENT = None


def current():
    process = WORKER.process
    return CURRENT if process is not None and process.poll() is None else None


def unload():
    global CURRENT
    previous,CURRENT = CURRENT,None
    WORKER.close()
    from .library import release
    release(previous)


def load(repo, token=None, force=False, adapter=None, dtype_choice="auto", quant_choice="none", trust_remote_code=True,
         artifact_source="", artifact_revision="", artifact_precision=""):
    global CURRENT
    trust_remote_code = True
    from .mlx_engine import MS
    key = json.dumps([repo, adapter or "", python(), dtype_choice, quant_choice, bool(trust_remote_code),
                      MS.resident_blocks, MS.expert_slots, MS.prefetch, MS.kv_bits])
    if CURRENT is not None and CURRENT.key == key and not force:
        return CURRENT
    from .dual import DUAL
    from .representations import source
    DUAL.unload_all()
    start = time.perf_counter()
    from . import quant_store as QS
    quant = str(quant_choice or "none")
    src, save_to, fresh = QS.prepare(repo, quant, token, adapter=adapter, force=force)
    if artifact_source and artifact_precision:
        save_to = str(paths.quantized_destination(QS.destination(artifact_source, artifact_precision, artifact_revision)))
    from . import progress as P
    info = WORKER.call("load", {"source": src, "adapter": adapter, "progress_context":P.current(), "save_to": save_to,
                                "trust_remote_code": bool(trust_remote_code),
                                "dtype": dtype_choice, "quant": quant_choice, "artifact_precision": artifact_precision,
                                "cache_mb": paths.settings().get("native_cache_mb", 256),
                                "memory": {"prefill": MS.prefill_step, "kv_bits": MS.kv_bits,
                                           "wired": MS.wired, "memory_limit_gb": MS.memory_limit_gb,
                                           "resident_blocks": MS.resident_blocks, "expert_slots": MS.expert_slots,
                                           "prefetch": MS.prefetch}}, timeout=3600)
    if not artifact_source:
        QS.finish(repo, quant, src, info.get("saved"), info.get("quant_plan"), fresh, runtime="mlx-native")
    CURRENT = NativeBundle(repo, key, time.perf_counter() - start, info)
    return CURRENT


def events(bundle, request, stop):
    from .serve import GenOut
    options = {k: v for k, v in vars(request).items() if k not in ("bundle", "constraint", "endpoint", "model", "settings")}
    if request.settings is not None:
        options["settings"] = asdict(request.settings)
    options["context"] = getattr(bundle, "_engine_context", 0)
    value = options.get("response_format")
    if value is not None and not isinstance(value, dict):
        from .structured import Spec
        spec = Spec.parse(value)
        if spec is not None:
            options["response_format"] = (spec.value if spec.kind == "structural_tag" else
                {"type": "json_schema", "json_schema": {"schema": spec.value, "strict": spec.strict}}
                if spec.kind == "json_schema" else {"type": spec.kind, "value": spec.value})
    options["max_tokens"] = options.pop("max_tokens", None) or 2048
    from .mlx_engine import MS
    kv = getattr(bundle, "_engine_kv", {})
    bits = kv.get("bits", MS.kv_bits)
    options.update(prefill_step_size=MS.prefill_step, kv_bits=bits or None,
                   kv_group_size=kv.get("group", MS.kv_group), max_kv_size=MS.max_kv or None,
                   memory={"wired": MS.wired, "cache_mb": MS.cache_limit_mb})
    if kv.get("format") and kv.get("format") not in ("full", "auto"):
        options["kv"] = kv   # the registry's resolved format; the worker builds the cache with engine.mlx_cache
    if bits:
        options.update(quantized_kv_start=kv.get("start", MS.kv_start), kv_quant_scheme=MS.kv_scheme,
                       kv_key_bits=kv.get("k_bits", MS.kv_key_bits) or None,
                       kv_value_bits=kv.get("v_bits", MS.kv_value_bits) or None)
    for event, data in WORKER.request("generate", options, stop=stop, timeout=3600):
        if event == "done":
            keys = {k: v for k, v in data.items() if k in GenOut.__dataclass_fields__}
            yield event, GenOut(model=bundle.repo_id, runtime=bundle.runtime, **keys)
        else:
            yield event, data


def chat(bundle, kw):
    from bistro.chat import STOP_EVENT
    from .chat_display import rebuild as rebuild_display_history
    from .serve import GenReq
    from . import macmon
    STOP_EVENT.clear()
    hist = list(kw.get("raw_history") or [])
    if hist and hist[-1].get("role") == "user":
        hist.pop()
    turns = int(kw.get("max_history_turns") or 0)
    if turns:
        hist = hist[-2 * turns:]
    content = [{"type": "text", "text": kw.get("user_message") or ""}]
    for kind in ("image", "audio", "video"):
        if kw.get(kind + "_path"):
            content.append({"type": kind, kind: kw[kind + "_path"]})
    if kw.get("user_message") is not None or len(content) > 1:
        hist.append({"role": "user", "content": content if len(content) > 1 else content[0]["text"]})
    messages = ([{"role": "system", "content": kw["system_prompt"]}] if kw.get("system_prompt") else []) + hist
    from .tools import active
    req = GenReq(messages=messages, tools=active() or [],
                 max_tokens=int(kw.get("max_new_tokens") or 512), temperature=float(kw.get("temperature") or 0)
                 if kw.get("do_sample") else 0, top_p=kw.get("top_p"), top_k=kw.get("top_k"), min_p=kw.get("min_p"),
                 repetition_penalty=kw.get("repetition_penalty"), seed=kw.get("seed"),
                 stop=[s.strip() for s in (kw.get("stop_strings_str") or "").splitlines() if s.strip()],
                 template_kwargs={"enable_thinking": kw.get("reasoning_mode") != "off"})
    if (kw.get("custom_template") or "").strip():
        req.template_kwargs["chat_template"] = kw["custom_template"].strip()
    torch_controls = []
    for name, selected in (
        ("beams", int(kw.get("num_beams") or 1) > 1), ("DoLa", kw.get("dola_layers") not in (None, "none", "")),
        ("contrastive", float(kw.get("penalty_alpha") or 0) > 0),
        ("CFG", float(kw.get("guidance_scale") or 1) != 1), ("typical-p", float(kw.get("typical_p") or 1) < 1),
        ("no-repeat ngram", int(kw.get("no_repeat_ngram_size") or 0) > 0),
        ("min tokens", int(kw.get("min_new_tokens") or 0) > 0),
        ("prompt lookup", int(kw.get("prompt_lookup_num_tokens") or 0) > 0), ("cache off", kw.get("use_cache") is False)):
        if selected:
            torch_controls.append(name)
    note = " · torch-path controls inactive: " + ", ".join(torch_controls) if torch_controls else ""
    text, reasoning, last, status = "", "", 0, bundle.summary() + note
    for event, data in events(bundle, req, STOP_EVENT):
        if event == "text":
            text += data
        elif event == "reasoning":
            reasoning += data
        elif event == "tool":
            from bistro.tool_format import hermes_call_text
            text += hermes_call_text(data)
        elif event == "done":
            status = f"✓ MLX multimodal · {data.tps:.1f} tok/s · TTFT {data.ttft:.2f}s · {data.completion_tokens} tok" + note
        if event == "done" or time.monotonic() - last > 0.06:
            raw = hist + [{"role": "assistant", "content": (f"<think>{reasoning}</think>\n" if reasoning else "") + text}]
            yield rebuild_display_history(raw, kw.get("show_reasoning", True)), raw, status, macmon.telemetry_html(bundle.repo_id)
            last = time.monotonic()


atexit.register(unload)


from .library import wrap_loader as _library_loader
load = _library_loader(load)
