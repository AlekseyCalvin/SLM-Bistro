"""One capped Bistro/Colab vLLM run on Ornith or SenseNova."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
from tempfile import TemporaryDirectory
from threading import Event
import time

MODELS = {
    "ornith": ("Sohailhosseini/Ornith-1.5-9B-FP8", "d30f70d5d62c0b9d5a1d7f015b37513fc7aa0bdc"),
    "loop": ("letechlead/SenseNova-Loop-9B-FP8", "6b357f596976f3d4901c33126022dd76ad625ca7"),
    # The BF16 base: on an L4 the engine quantizes it online to FP8 (per-channel, per-token).
    "ornith-bf16": ("ornith-ai/Ornith-1.5-9B", "489cb97981b8654bcfcf30ce1f94ed1b62e07b53"),
}
REFERENCES = {
    "ornith": ("ornith-ai/Ornith-1.5-9B", "489cb97981b8654bcfcf30ce1f94ed1b62e07b53"),
    "loop": ("sensenova/SenseNova-Loop-9B", "3cc220e9c14bd7a74813c1299765e22147b1a3d5"),
    "ornith-bf16": ("ornith-ai/Ornith-1.5-9B", "489cb97981b8654bcfcf30ce1f94ed1b62e07b53"),
}
PROMPT = "Why do the tides change over the course of a day? Explain in clear, concrete steps."
REPEAT = ("The old lighthouse marks the entrance to the harbor. " * 4
          + "\nContinue repeating that exact sentence for ten more lines.")


def _dry_run():
    from bistro_local.engine.rpc import LoadSpec
    from bistro_local.engine import vllm_remote as route

    repo, revision = MODELS["ornith"]
    spec = LoadSpec(repo, backend="torch-cuda", revision=revision)
    ct = dict(architectures=["Qwen3_5ForConditionalGeneration"], quantization_config={"quant_method": "compressed-tensors"})
    assert route.eligible(spec)
    t4 = route.engine_options(spec, ct, (7, 5))
    l4 = route.engine_options(spec, ct, (8, 9))
    assert t4["dtype"] == "float16" and t4["attention_backend"] == "TRITON_ATTN"
    assert t4["kernel_config"]["linear_backend_per_quant"] == {"w8a16_fp8": "marlin"}
    assert l4["kernel_config"]["linear_backend_per_quant"] == {"fp8_w8a8": "cutlass"}
    draft = route.engine_options(spec, ct, (7, 5), study={
        "minimal_graphs": True, "speculative": {"method": "ngram", "num_speculative_tokens": 4},
    })
    assert draft["compilation_config"]["cudagraph_capture_sizes"] == [5, 40]
    assert all(x["max_model_len"] == -1 and x["compilation_config"]["mode"] == 0 for x in (t4, l4))
    assert _load_seconds("Loading weights took 6.72 seconds\nGraph capturing finished in 2 secs",
                         ) == {"weight_load_s": 6.72, "graph_capture_s": 2.}
    phases = _jit_phases([{"phase": "replay_start", "at": 1}, {"hit": True, "at": 2},
                          {"phase": "chat_end", "at": 3}])
    assert _replay_verdict(phases, "", False)["passed"]
    assert not _replay_verdict(phases, "", True)["passed"]
    print(json.dumps({"status": "dry_ok", "t4": t4, "l4": l4}))


def _load_seconds(log):
    patterns = {
        "download_s": r"Time spent downloading weights for .*: ([0-9.]+) seconds",
        "weight_load_s": r"Loading weights took ([0-9.]+) seconds",
        "graph_capture_s": r"Graph capturing finished in ([0-9.]+) secs",
        "engine_init_s": r"init engine .*? took ([0-9.]+) s",
    }
    return {name: float(hits[-1]) for name, regex in patterns.items() if (hits := re.findall(regex, log))}


def _jit_phases(events):
    phases = []
    for event in sorted(events, key=lambda e: e["at"]):
        if "phase" in event:
            phases.append(dict(phase=event["phase"], hits=0, misses=[], compile_s=0.))
        elif phases:
            row = phases[-1]
            if event["hit"]:
                row["hits"] += 1
            else:
                row["misses"].append({"name": event["name"], "hash": event["hash"]})
                times = event["times"]
                total = times["ir_initialization"] + times["store_results"] + sum(t for _, t in times["lowering_stages"])
                row["compile_s"] += total / 1_000_000
    return phases


def _replay_verdict(phases, log, ngram):
    replay = next((i for i, p in enumerate(phases) if p["phase"] == "replay_start"), len(phases))
    phases = phases[replay:]
    hits = sum(p["hits"] for p in phases)
    misses = [miss for p in phases for miss in p["misses"]]
    replay_log = log.partition("[BISTRO] vLLM artifact replay started")[2]
    reads = len(re.findall(r"\[cache\] data loaded from .*\.nbc", replay_log))
    writes = len(re.findall(r"\[cache\] data saved to .*\.nbc", replay_log))
    return dict(hits=hits, misses=misses, passed=hits > 0 and not misses
                and "chat_end" in {p["phase"] for p in phases} and (not ngram or (reads > 0 and not writes)),
                numba_cache_reads=reads, numba_cache_writes=writes)


def _read_vm(transport):
    root = str(transport.root)
    result = transport.poll(f"""
import json
from pathlib import Path
p=Path({root!r})
def text(f):
    return f.read_text(errors='replace') if f.is_file() else ''
log=text(p/'log.txt')
audit_log=''.join(line for line in log.splitlines(keepends=True) if any(marker in line for marker in (
    '[BISTRO] vLLM artifact replay started', '[cache] data loaded', '[cache] data saved', 'startup_plan.py')))
smi=[int(x.strip()) for x in text(p/'s1-smi').splitlines() if x.strip().isdigit()]
host=[int(x) for x in text(p/'s1-ram').split() if x.isdigit()]
triton=[]
for f in (p/'s1-triton').rglob('*.json'):
    try:
        d=json.loads(f.read_text())
        name=d.get('name') or f.stem
        if 'attn' in name or 'delta_rule' in name or 'solve_tril' in name:
            triton.append(dict(name=name, shared=d.get('shared'), warps=d.get('num_warps')))
    except (ValueError, OSError):
        continue
print('S1 ' + json.dumps(dict(log=log[-23000:], audit_log=audit_log, peak_vram_mib=max(smi, default=None),
                              peak_host_bytes=max(host, default=None), triton=triton[:100],
                              triton_events=[json.loads(line) for line in
                                  text(p/'s1-triton-events.jsonl').splitlines()])))
""")
    return json.loads(next(row[3:] for row in result.splitlines() if row.startswith("S1 ")))


def _upload_environment(transport, path, *, block_size=32 << 20):
    # The current Colab Contents CLI uploads one base64 JSON request per file.
    # Keep each request bounded and only expose the archive after checking it.
    final = transport.root / f"in-{path.name}"
    archive = final.with_suffix(".partial")
    fragment = final.with_suffix(".chunk")
    digest = hashlib.sha256()
    offset = 0
    with TemporaryDirectory(prefix="bistro-s1-env-") as folder, path.open("rb") as source:
        local = Path(folder) / "chunk"
        while block := source.read(block_size):
            digest.update(block)
            local.write_bytes(block)
            transport.upload(local, name=fragment.name)
            end = offset + len(block)
            transport.poll(f"""
from pathlib import Path
import shutil
archive=Path({str(archive)!r})
fragment=Path({str(fragment)!r})
size=archive.stat().st_size if archive.is_file() else 0
if size != {end}:
    if not {offset} <= size < {end} or fragment.stat().st_size != {len(block)}:
        raise ValueError('Invalid environment upload chunk')
    with archive.open('r+b' if archive.exists() else 'wb') as out, fragment.open('rb') as inp:
        out.truncate({offset})
        out.seek({offset})
        shutil.copyfileobj(inp, out)
fragment.unlink(missing_ok=True)
""")
            offset = end
    transport.poll(f"""
from pathlib import Path
import hashlib
archive=Path({str(archive)!r})
final=Path({str(final)!r})
path=archive if archive.is_file() else final
with path.open('rb') as stream:
    if path.stat().st_size != {offset} or hashlib.file_digest(stream, 'sha256').hexdigest() != {digest.hexdigest()!r}:
        raise ValueError('Environment upload checksum failed')
if path == archive:
    archive.replace(final)
""")


def _run(transport, args, report):
    from bistro_local.engine import compile_cache
    from bistro_local.engine.rpc import LoadSpec
    from bistro_local.engine.settings import GenSettings

    root, deadline = str(transport.root), transport.deadline
    stop = Event()
    boot_start = time.perf_counter()
    transport.boot(stop)
    report["worker_boot_s"] = time.perf_counter() - boot_start
    for path in args.triton_in:
        key = compile_cache.manifest(path)["key"]
        transport.upload(path, name=f"vllm-triton-in-{key}.tgz")
    if args.environment_in:
        upload_started = time.perf_counter()
        _upload_environment(transport, args.environment_in)
        report["environment_upload_s"] = time.perf_counter() - upload_started
    transport.poll(f"""
import os, subprocess, sys
from pathlib import Path
p = Path({root!r})
# Sample whole VM usage throughout download, deserialization, profiling and chat.
code = '''
from pathlib import Path
import time
while time.time() < {deadline!r}:
    for line in Path('/proc/meminfo').read_text().splitlines():
        if line.startswith('MemTotal:'): total = int(line.split()[1])
        if line.startswith('MemAvailable:'): avail = int(line.split()[1])
    print((total - avail) * 1024, flush=True)
    time.sleep(.5)
'''
if not (p/'s1-sampling').exists():
    with (p/'s1-ram').open('w') as f:
        subprocess.Popen([sys.executable, '-B', '-c', code], stdout=f, stderr=f,
                         stdin=subprocess.DEVNULL, start_new_session=True)
    with (p/'s1-smi').open('w') as f:
        subprocess.Popen(['nvidia-smi', '--query-gpu=memory.used', '--format=csv,noheader,nounits',
                          '-lms', '500'], stdout=f, stderr=f, stdin=subprocess.DEVNULL, start_new_session=True)
    (p/'s1-sampling').touch()
""")

    def request(name, payload):
        for event, value in transport.request(name, payload, stop):
            if event in ("activity", "stage"):
                print(event, value, flush=True)
            yield event, value

    repo, revision = MODELS[args.model]
    report.update(repo=repo, model_revision=revision)

    def load(checkpoint, study):
        name, rev = checkpoint
        spec = LoadSpec(name, backend="torch-cuda", revision=rev, kv={"format": "full", "reuse": True, "disk": False})
        receipt = dict(request("load", {**asdict(spec), "_vllm_study": study}))["end"]
        if receipt.get("backend") != "vllm-cuda":
            raise RuntimeError(f"Expected the vLLM worker, got {receipt.get('backend')}")
        if args.environment_in:
            environment = receipt["execution"]["vllm"]["environment"]
            if environment["origin"] not in ("carried", "session-prebuilt"):
                raise RuntimeError(f"The supplied environment layer was not loaded: {environment}")
        return receipt

    def measure(prompt, *, decode_only=False):
        return dict(request("vllm_measure", {"prompt": prompt, "tokens": 64, "decode_only": decode_only or args.decode_only,
                                              "context_probe": args.context_probe}))["end"]

    def greedy(prompt):
        return dict(request("vllm_parity", {"prompt": prompt, "tokens": 64}))["end"]

    def stream_chat(prompt=PROMPT, tokens=64):
        settings = GenSettings(temperature=0, max_new_tokens=tokens, ignore_eos=True, reasoning="off")
        chat, host_first, chunks = {}, None, 0
        started = time.perf_counter()
        for event, value in request("generate", {"messages": [{"role": "user", "content": prompt}],
                                                   "settings": asdict(settings)}):
            chat[event] = value
            if event in ("text", "reasoning") and value:
                if host_first is None:
                    host_first = time.perf_counter() - started
                chunks += 1
        result = {"stats": chat["stats"], "done": chat["done"], "host_first_delta_s": host_first,
                  "host_wall_s": time.perf_counter() - started, "stream_chunks": chunks}
        if chat["stats"]["completion_tokens"] != tokens or chat["stats"]["ttft"] <= 0:
            raise RuntimeError(f"Did not get a {tokens}-token streamed chat: {chat}")
        print(json.dumps(result, ensure_ascii=False), flush=True)
        return result

    greedy_pair = args.draft in ("mtp", "mtp-fused", "ngram")
    parity = {"greedy": True} if greedy_pair else {"parity": True, "trace": True}
    prompts = {"free_form": PROMPT, "repeat": REPEAT}
    parity_cases = (0, 16384) if args.kv_fp8 else (0,)
    if args.parity:
        checkpoint = REFERENCES[args.model] if args.parity == "bf16" else MODELS[args.model]
        started = time.perf_counter()
        report["reference_load"] = load(checkpoint, {**parity, "reference": args.parity == "bf16",
                                                     "triton_attention": args.kv_fp8, "audit": args.audit,
                                                     "minimal_graphs": args.minimal_graphs and not greedy_pair})
        report["reference_load_wall_s"] = time.perf_counter() - started
        if greedy_pair:
            report["reference_chat"] = stream_chat()
            report["reference"] = {label: greedy(prompt) for label, prompt in prompts.items()}
            report["reference_bench"] = {label: measure(prompt) for label, prompt in prompts.items()}
        else:
            report["reference"] = {
                str(n): dict(request("vllm_parity", {"prompt": PROMPT, "role": "reference", "prefix_tokens": n}))["end"]
                for n in parity_cases
            }
            if args.parity == "stock":
                report["reference_bench"] = measure(PROMPT)

    study = {"baseline": True, "audit": args.audit, "minimal_graphs": args.minimal_graphs,
             "save_environment": args.save_environment is not None}
    if args.parity:
        study.update(parity)
    if greedy_pair:
        study["triton_seed"] = report["reference_load"]["execution"]["vllm"]["triton_cache"]["key"]
    if args.faturing_wheel:
        study["faturing"] = args.faturing_wheel
    if args.turing_w8a16:
        study["turing_w8a16"] = True
    if args.kv_fp8:
        study["kv_fp8"] = True
    if args.draft == "ngram":
        study["speculative"] = {"method": "ngram", "num_speculative_tokens": 4, "prompt_lookup_max": 4}
    elif args.draft in ("mtp", "mtp-fused"):
        study["mtp"] = True
        study["mtp_fused"] = args.draft == "mtp-fused"
    elif args.draft == "dflash":
        study["speculative"] = {"method": "dflash", "num_speculative_tokens": 4,
                                "model": "z-lab/Qwen3.5-9B-DFlash", "revision": "5fc3b3d474760f18c516db87d84c37edbfd3ede6"}
    started = time.perf_counter()
    report.update(load=load((repo, revision), study), load_wall_s=time.perf_counter() - started)
    if greedy_pair:
        from bistro_local.engine.vllm_remote import _greedy_result

        report["chat"] = stream_chat()
        report["parity"] = {}
        for label, prompt in prompts.items():
            actual, expected = greedy(prompt), report["reference"][label]
            verdict = _greedy_result(expected["tokens"], actual["tokens"])
            verdict.update(prompt_exact=actual["prompt"] == expected["prompt"], speculative=actual["speculative"])
            report["parity"][label] = verdict
        if not all(r["greedy_exact"] and r["prompt_exact"] for r in report["parity"].values()):
            raise ValueError(f"Greedy verification failed: {report['parity']}")
    elif args.parity:
        report["parity"] = {
            str(n): dict(request("vllm_parity", {"prompt": PROMPT, "role": "candidate", "prefix_tokens": n,
                                               "exact": bool(args.draft)}))["end"]
            for n in parity_cases
        }
        if not all(row["passes_speed_study_oracle"] for row in report["parity"].values()):
            raise ValueError(f"Teacher-forced alignment failed: {report['parity']}")
    else:
        report["parity"] = {"status": "reference_pending",
                            "reason": "Collect paired reference and teacher-forced candidate probabilities in the parity run."}
    if greedy_pair:
        report["bench"] = {label: measure(prompt) for label, prompt in prompts.items()}
    else:
        report["chat"] = stream_chat()
        report["bench"] = measure(PROMPT)
    first = report["chat"]["host_first_delta_s"]
    if not args.parity and first is not None:
        report["load_to_first_display_s"] = report["load_wall_s"] + first
    warmup = (("short", "Hi."), ("long", (" Pack my box with five dozen liquor jugs." * 220) + PROMPT))
    if args.save_triton:
        report["cache_warmup"] = {}
        for label, prompt in warmup:
            chat = stream_chat(prompt, tokens=8)
            report["cache_warmup"][label] = chat["stats"]
    if args.save_environment:
        report["saved_environment"] = transport.save_vllm_environment(args.save_environment.resolve(), stop)
    if args.save_triton:
        key = report["load"]["execution"]["vllm"]["triton_cache"]["key"]
        transport.vllm_cache = (args.save_triton.resolve() / f"{key}.tgz", key)
        path = transport.vllm_cache[0]
        transport._save_vllm_cache()
        transport.vllm_cache = None
        if not path.is_file():
            raise RuntimeError("The worker did not export the requested Triton cache")
        report["saved_triton"] = str(path)
        with path.open("rb") as stream:
            report["triton_sha256"] = hashlib.file_digest(stream, "sha256").hexdigest()
    if args.verify_artifact:
        replay = {**study, "artifact_replay": True}
        started = time.perf_counter()
        report["artifact_replay"] = {"load": load((repo, revision), replay)}
        report["artifact_replay"]["load_wall_s"] = time.perf_counter() - started
        report["artifact_replay"]["chat"] = stream_chat()["stats"]
        report["artifact_replay"]["warmup"] = {label: stream_chat(prompt, tokens=8)["stats"] for label, prompt in warmup}
        report["artifact_replay"]["decode"] = measure(PROMPT, decode_only=True)["decode"]


def _host(args):
    args.out = args.out.resolve()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    original = Path(os.environ.get("BISTRO_SETTINGS_DIR", "~/.bistro_local")).expanduser()
    with TemporaryDirectory(prefix="bistro-s1-managed-") as folder:
        os.environ["BISTRO_SETTINGS_DIR"] = folder
        if (original / "colab-auth-provider").is_file():
            shutil.copyfile(original / "colab-auth-provider", Path(folder) / "colab-auth-provider")
        from bistro_local import compute_remote as compute
        from bistro_local.engine.remote_runtime import Transport

        report = {"status": "starting", "gpu": args.gpu, "model": args.model}
        transport = sid = None
        try:
            if compute.connect("colab")["colab_assignments"]:
                raise ValueError("Colab already has an active assignment")
            paid = bool(compute.PROVIDERS["colab"].get("paid_units"))
            compute.caps(dict(max_minutes=30, max_usd=2.0, colab_max_units=10 if paid else 0,
                              colab_usd_per_unit=.10 if paid else 0))
            request = {"target": f"colab:{args.gpu}", "minutes": 30}
            quote = compute.start(request)["quote"]
            if not 0 <= quote["reserved_usd"] <= 2 or (args.free_only and not quote["free_only"]):
                raise ValueError("The quote is outside the requested Colab budget")
            report["quote"] = {k: quote[k] for k in ("reserved_usd", "minutes", "free_only")}
            print("S1 quote", json.dumps(report["quote"]), flush=True)
            provision_started = time.perf_counter()
            session, = compute.start(dict(request, reserved_usd=quote["reserved_usd"], dry_run=False))["sessions"]
            sid = session["id"]
            report["session_id"] = sid
            while session["state"] == "starting" and time.time() < session["deadline"]:
                time.sleep(2)
                session = compute._get(sid)
            if session["state"] != "ready":
                raise RuntimeError(session.get("error") or f"Provisioning ended in {session['state']}")
            report["provision_s"] = time.perf_counter() - provision_started
            report["hardware"] = session["hardware"]
            transport = Transport(compute.acquire_for_inference(sid))
            _run(transport, args, report)
            report["status"] = "measured"
        except Exception as exc:
            report.update(status="error", error=f"{type(exc).__name__}: {exc}")
        finally:
            try:
                if transport:
                    try:
                        evidence = _read_vm(transport)
                        report.update(evidence)
                        report["load_stages"] = _load_seconds(report["log"])
                        report["startup_plan_applied"] = "Applying persisted startup plan" in report["audit_log"]
                        report["jit_phases"] = _jit_phases(report["triton_events"])
                        if args.verify_artifact:
                            verdict = _replay_verdict(report["jit_phases"], report["audit_log"], args.draft == "ngram")
                            report["artifact_verdict"] = verdict
                            if report["status"] == "measured" and not verdict["passed"]:
                                report.update(status="error", error="The exported cache did not pass first-chat replay")
                    except Exception as exc:
                        report["evidence_error"] = str(exc)
                        if args.verify_artifact and report["status"] == "measured":
                            report.update(status="error", error="Artifact replay evidence could not be retrieved")
            finally:
                try:
                    if sid:
                        if transport:
                            transport.disconnect()
                        if compute._get(sid)["state"] != "stopped":
                            compute.stop(sid)
                finally:
                    try:
                        auth = (Path(folder) / "colab-auth-provider").read_text().strip() if (
                            Path(folder) / "colab-auth-provider").is_file() else "oauth2"
                        usage = subprocess.run(["colab", f"--auth={auth}", "usage"], text=True,
                                               capture_output=True, timeout=45, check=True).stdout
                        print(usage, end="")
                        report["active_assignments"] = int(re.search(r"active assignments:\s*([0-9]+)", usage, re.I)[1])
                    except (ValueError, TypeError, OSError, subprocess.SubprocessError) as exc:
                        report["release_check_error"] = str(exc)
                    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        print(f"{report['status']} · {args.out}", flush=True)
        if report["status"] != "measured":
            print(report.get("error", "Missing measurement"), flush=True)
        return int(report["status"] != "measured" or report.get("active_assignments") != 0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--gpu", choices=("T4", "L4"))
    parser.add_argument("--model", choices=MODELS, default="ornith")
    parser.add_argument("--free-only", action="store_true")
    parser.add_argument("--kv-fp8", action="store_true")
    parser.add_argument("--context-probe", type=int, action="append", default=[])
    parser.add_argument("--parity", choices=("stock", "bf16"))
    parser.add_argument("--faturing-wheel")
    parser.add_argument("--turing-w8a16", action="store_true")
    parser.add_argument("--draft", choices=("ngram", "mtp", "mtp-fused", "dflash"))
    parser.add_argument("--out", type=Path)
    parser.add_argument("--audit", action="store_true", help="record Triton compiler hits and misses")
    parser.add_argument("--decode-only", action="store_true", help="skip the long prefill probes")
    parser.add_argument("--minimal-graphs", action="store_true", help="capture only one- and eight-request decode")
    parser.add_argument("--triton-in", type=Path, action="append", default=[],
                        help="a saved vLLM Triton cache to restore before the load; can repeat")
    parser.add_argument("--save-triton", type=Path, help="folder for the session's vLLM Triton cache")
    parser.add_argument("--verify-artifact", action="store_true", help="load exported cache into a fresh engine")
    parser.add_argument("--save-environment", type=Path, help="folder for the wheel-built environment layer")
    parser.add_argument("--environment-in", type=Path, help="environment layer produced by --save-environment")
    args = parser.parse_args()
    if args.dry_run:
        _dry_run()
        return 0
    if not args.gpu or args.out is None:
        parser.error("--gpu and --out are required")
    if args.gpu == "T4" and (args.model == "loop" or args.kv_fp8):
        parser.error("SenseNova Loop and this FP8 KV trial use the L4")
    if args.gpu == "T4" and args.parity == "bf16":
        parser.error("Use the L4 for the 9B BF16 reference")
    if args.gpu != "T4" and (args.faturing_wheel or args.turing_w8a16):
        parser.error("These extensions require the T4")
    if args.model == "loop" and args.draft:
        parser.error("SenseNova Loop's pinned fork disables speculation")
    if args.draft and args.parity != "stock":
        parser.error("Draft verification requires the identical target without a drafter")
    if args.kv_fp8 and args.parity != "stock":
        parser.error("FP8 KV verification requires the same checkpoint and attention backend with full precision KV")
    if args.environment_in and not re.fullmatch(r"environment-[a-f0-9]{64}\.tgz", args.environment_in.name):
        parser.error("--environment-in must be a named environment layer from --save-environment")
    if args.environment_in and args.save_environment:
        parser.error("Build the environment layer and verify it in separate sessions")
    if args.verify_artifact and not (args.audit and args.save_triton):
        parser.error("--verify-artifact requires --audit and --save-triton")
    inputs = args.triton_in + ([args.environment_in] if args.environment_in else [])
    if any(not path.is_file() for path in inputs):
        parser.error("Each requested input archive must exist before provisioning")
    if any(n < 1 or n > 262144 for n in args.context_probe):
        parser.error("--context-probe must be between 1 and 262144 tokens")
    return _host(args)


if __name__ == "__main__":
    raise SystemExit(main())
