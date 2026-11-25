"""One capped Bistro/Colab vLLM run on Ornith or SenseNova."""
from __future__ import annotations

import argparse
from dataclasses import asdict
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
    assert all(x["max_model_len"] == -1 and x["compilation_config"]["mode"] == 0 for x in (t4, l4))
    assert _load_seconds("Loading weights took 6.72 seconds\nGraph capturing finished in 2 secs",
                         ) == {"weight_load_s": 6.72, "graph_capture_s": 2.}
    print(json.dumps({"status": "dry_ok", "t4": t4, "l4": l4}))


def _load_seconds(log):
    patterns = {
        "download_s": r"Time spent downloading weights for .*: ([0-9.]+) seconds",
        "weight_load_s": r"Loading weights took ([0-9.]+) seconds",
        "graph_capture_s": r"Graph capturing finished in ([0-9.]+) secs",
    }
    return {name: float(hits[-1]) for name, regex in patterns.items() if (hits := re.findall(regex, log))}


def _read_vm(transport):
    root = str(transport.root)
    result = transport.poll(f"""
import json
from pathlib import Path
p=Path({root!r})
def text(f):
    return f.read_text(errors='replace') if f.is_file() else ''
log=text(p/'log.txt')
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
print('S1 ' + json.dumps(dict(log=log[-23000:], peak_vram_mib=max(smi, default=None),
                              peak_host_bytes=max(host, default=None), triton=triton[:100])))
""")
    return json.loads(next(row[3:] for row in result.splitlines() if row.startswith("S1 ")))


def _run(transport, args, report):
    from bistro_local.engine.rpc import LoadSpec
    from bistro_local.engine.settings import GenSettings

    root, deadline = str(transport.root), transport.deadline
    stop = Event()
    transport.boot(stop)
    if args.triton_in:
        transport.upload(args.triton_in, name="vllm-triton-in.tgz")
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
        return receipt

    parity = {"parity": True, "trace": True}
    parity_cases = (0, 16384) if args.kv_fp8 else (0,)
    if args.parity:
        checkpoint = REFERENCES[args.model] if args.parity == "bf16" else MODELS[args.model]
        report["reference_load"] = load(checkpoint, {**parity, "reference": args.parity == "bf16",
                                                     "triton_attention": args.kv_fp8})
        report["reference"] = {
            str(n): dict(request("vllm_parity", {"prompt": PROMPT, "role": "reference", "prefix_tokens": n}))["end"]
            for n in parity_cases
        }
        if args.parity == "stock":
            report["reference_bench"] = dict(request("vllm_measure", {"prompt": PROMPT, "tokens": 64}))["end"]

    study = {"baseline": True}
    if args.parity:
        study.update(parity)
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
    if args.parity:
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
    settings = GenSettings(temperature=0, max_new_tokens=64, ignore_eos=True, reasoning="off")
    chat, host_first, chunks = {}, None, 0
    started = time.perf_counter()
    for event, value in request("generate", {"messages": [{"role": "user", "content": PROMPT}], "settings": asdict(settings)}):
        chat[event] = value
        if event in ("text", "reasoning") and value:
            if host_first is None:
                host_first = time.perf_counter() - started
            chunks += 1
    report["chat"] = {"stats": chat["stats"], "done": chat["done"], "host_first_delta_s": host_first,
                      "host_wall_s": time.perf_counter() - started, "stream_chunks": chunks}
    if chat["stats"]["completion_tokens"] != 64 or chat["stats"]["ttft"] <= 0:
        raise RuntimeError(f"Did not get a 64-token streamed chat: {chat}")
    print(json.dumps(report["chat"], ensure_ascii=False), flush=True)
    report["bench"] = dict(request("vllm_measure", {"prompt": PROMPT, "tokens": 64,
                                                   "context_probe": args.context_probe}))["end"]
    if args.save_triton:
        key = report["load"]["execution"]["vllm"]["triton_cache"]["key"]
        transport.vllm_cache = (args.save_triton.resolve() / f"{key}.tgz", key)
        transport._save_vllm_cache()
        report["saved_triton"] = str(transport.vllm_cache[0])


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
            session, = compute.start(dict(request, reserved_usd=quote["reserved_usd"], dry_run=False))["sessions"]
            sid = session["id"]
            report["session_id"] = sid
            while session["state"] == "starting" and time.time() < session["deadline"]:
                time.sleep(2)
                session = compute._get(sid)
            if session["state"] != "ready":
                raise RuntimeError(session.get("error") or f"Provisioning ended in {session['state']}")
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
                    except Exception as exc:
                        report["evidence_error"] = str(exc)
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
    parser.add_argument("--triton-in", type=Path, help="a saved vLLM Triton cache to restore before the load")
    parser.add_argument("--save-triton", type=Path, help="folder for the session's vLLM Triton cache")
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
    if any(n < 1 or n > 262144 for n in args.context_probe):
        parser.error("--context-probe must be between 1 and 262144 tokens")
    return _host(args)


if __name__ == "__main__":
    raise SystemExit(main())
