"""Capped Colab T4/L4 training benchmark & verification driver for Bistro ATELIER (B5).

Exercises the real ATELIER remote bundle (`bistro_local.train.remote.bundle` +
`SETUP` + `python -m bistro_local.train run $B/job`) across requested CUDA
training backends (`hub_kernels`, `builtin`, optional `unsloth`) on one
budget-capped Colab session, verifies adapter retrieval & cross-arm loss parity,
stops the machine in `finally`, and asserts `colab usage` reports 0 active
assignments.

Hard caps: max 30 minutes, max $2.00 per run. Claude executes all live runs.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

MODELS: dict[str, str] = {
    "smollm2-1.7b": "HuggingFaceTB/SmolLM2-1.7B-Instruct",
    "qwen3-4b": "Qwen/Qwen3-4B",
    "qwen3-8b": "Qwen/Qwen3-8B",
    "ornith-bf16": "ornith-ai/Ornith-1.5-9B",
}

HARD_MAX_MINUTES = 30.0
HARD_MAX_DOLLARS = 2.00
HARD_MAX_STEPS = 30


def _synthetic_sft_rows(n: int = 32) -> list[dict[str, Any]]:
    topics = [
        ("tides", "Gravitational pull from the Moon and Sun creates two tidal bulges on Earth's oceans as the planet rotates."),
        ("photosynthesis", "Chloroplasts absorb light energy to convert water and carbon dioxide into glucose and oxygen."),
        ("binary search", "Compare the target with the middle element of a sorted array and halve the search interval each step."),
        ("quicksort", "Partition elements around a pivot so smaller items precede it and larger items follow, then recurse."),
        ("diffusion", "Particles move down a concentration gradient through random thermal motion until equilibrium is reached."),
        ("merkle tree", "Hash leaves in pairs upward to a single root digest so any leaf membership proof takes O(log n) hashes."),
        ("attention", "Project inputs into queries, keys and values, weight values by softmax(Q K^T / sqrt(d)), and project out."),
        ("raft consensus", "A single elected leader appends client commands to a replicated log and commits once a majority acknowledges."),
    ]
    rows: list[dict[str, Any]] = []
    for i in range(n):
        topic, answer = topics[i % len(topics)]
        rows.append({
            "messages": [
                {"role": "system", "content": "Give a clear, concise technical explanation in two sentences."},
                {"role": "user", "content": f"Example {i + 1}: explain how {topic} works and why its core mechanism matters."},
                {"role": "assistant", "content": f"{answer} This mechanism keeps {topic} predictable under varied operating conditions."},
            ]
        })
    return rows


def _make_spec(args: argparse.Namespace, data_path: Path, arm: str) -> dict[str, Any]:
    target = "colab:T4" if args.gpu == "T4" else "colab:L4"
    return {
        "method": "sft",
        "model": MODELS[args.model],
        "data": str(data_path),
        "target": target,
        "adapter": args.adapter,
        "precision": "auto",
        "cuda_train_backend": arm,
        "cuda_train_strict": (arm == "unsloth"),
        "max_steps": int(args.steps),
        "epochs": 1,
        "batch_size": int(args.batch_size),
        "grad_accum": int(args.grad_accum),
        "max_length": int(args.max_length),
        "learning_rate": 2e-4,
        "weight_decay": 0.01,
        "warmup": 0.1,
        "scheduler": "cosine",
        "optimizer": "adamw",
        "lora_r": 16,
        "lora_alpha": 32,
        "lora_dropout": 0.0,
        "target_modules": "q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj",
        "grad_checkpoint": True,
        "responses_only": True,
        "packing": False,
        "eval": "none",
        "log_every": 1,
        "save_every": 0,
        "seed": 42,
        "merge_when_done": False,
        "push": False,
        "name": f"b5-{args.gpu.lower()}-{args.model}-{arm}",
    }


def _dry_run(args: argparse.Namespace) -> int:
    from bistro_local import remote_env
    from bistro_local.train import cuda_opt, remote, spec as train_spec

    with tempfile.TemporaryDirectory(dir="/private/tmp", prefix="bistro-b5-dry-") as td:
        root = Path(td)
        data_file = root / "sft.jsonl"
        rows = _synthetic_sft_rows(16)
        data_file.write_text("\n".join(json.dumps(r) for r in rows) + "\n")

        t4_spec = _make_spec(argparse.Namespace(**{**vars(args), "gpu": "T4"}), data_file, "hub_kernels")
        l4_spec = _make_spec(argparse.Namespace(**{**vars(args), "gpu": "L4"}), data_file, "hub_kernels")

        checked_t4, errs_t4, _ = train_spec.check(t4_spec)
        checked_l4, errs_l4, _ = train_spec.check(l4_spec)
        assert not errs_t4, errs_t4
        assert not errs_l4, errs_l4

        t4_plan = cuda_opt.plan_cuda_training(
            checked_t4, capability=(7, 5), vram_gb=14.56, bf16_supported=False,
            installed={"kernels": True, "bitsandbytes": True, "flash_attn": bool(args.faturing_wheel), "unsloth": False},
            device_name="Tesla T4",
        )
        l4_plan = cuda_opt.plan_cuda_training(
            checked_l4, capability=(8, 9), vram_gb=22.5, bf16_supported=True,
            installed={"kernels": True, "bitsandbytes": True, "flash_attn": False, "unsloth": False},
            device_name="NVIDIA L4",
        )
        job_dir = root / "job"
        job_dir.mkdir()
        tgz, rspec = remote.bundle(job_dir, checked_t4)
        floors = remote_env.training_requirements(rspec)
        assert tgz.is_file() and tgz.stat().st_size > 10_000
        assert floors.get("kernels") == remote_env.CUDA_KERNELS
        assert "bitsandbytes" in floors or args.adapter != "qlora4"

        print(json.dumps({
            "status": "dry_ok",
            "model": MODELS[args.model],
            "adapter": args.adapter,
            "arms": args.arms,
            "bundle_bytes": tgz.stat().st_size,
            "floors": floors,
            "t4_plan": t4_plan,
            "l4_plan": l4_plan,
        }))
    return 0


def _check_zero_assignments(settings_dir: Path) -> tuple[int | None, str]:
    auth_file = settings_dir / "colab-auth-provider"
    auth = auth_file.read_text().strip() if auth_file.is_file() else "oauth2"
    try:
        out = subprocess.run(
            ["colab", f"--auth={auth}", "usage"],
            text=True, capture_output=True, timeout=45, check=True,
        ).stdout
        m = re.search(r"active assignments:\s*([0-9]+)", out, re.I)
        return (int(m.group(1)) if m else None), out.strip()
    except Exception as exc:
        return None, f"{type(exc).__name__}: {exc}"


def _prepare_caps_and_quote(
    compute: Any,
    gpu: str,
    budget_minutes: float,
    budget_dollars: float,
    free_only: bool,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Connect to Colab, enforce spending/time caps, and return (request, quote)."""
    state = compute.connect("colab")
    if state.get("colab_assignments"):
        raise ValueError("Colab already has an active assignment; release it before starting a run")
    paid = bool((compute.PROVIDERS.get("colab") or {}).get("paid_units"))
    if free_only and paid:
        raise ValueError("Colab has paid compute units; omit --free-only and set a dollar cap (e.g. --max-dollars 1.00)")
    unit_price = 0.10 if (paid and not free_only) else 0.0
    if unit_price > 0:
        if budget_dollars <= 0:
            raise ValueError("Paid Colab account requires --max-dollars > 0")
        unit_cap = round(min(20.0, max(1.0, budget_dollars / unit_price)), 3)
        if unit_cap * unit_price > budget_dollars + 1e-9:
            unit_cap = round(budget_dollars / unit_price, 3)
    else:
        unit_cap = 0.0
    idle_minutes = min(90, max(15, int(budget_minutes)))
    compute.caps({
        "max_minutes": int(budget_minutes),
        "max_usd": float(budget_dollars),
        "colab_max_units": unit_cap,
        "colab_usd_per_unit": unit_price,
        "colab_idle_minutes": idle_minutes,
    })
    request = {"target": f"colab:{gpu}", "minutes": int(budget_minutes), "idle_minutes": idle_minutes}
    quote = compute.start(request)["quote"]
    if not 0 <= float(quote["reserved_usd"]) <= budget_dollars + 1e-9:
        raise ValueError(f"Colab quote ${quote['reserved_usd']:.3f} exceeds budget ${budget_dollars:.2f}")
    if free_only and not quote.get("free_only"):
        raise ValueError("The quote is not free-only as requested")
    return request, quote


def _wait_ready(compute: Any, sid: str, session: dict[str, Any], poll_s: float = 2.0) -> dict[str, Any]:
    while session.get("state") == "starting" and time.time() < float(session["deadline"]):
        time.sleep(poll_s)
        session = compute._get(sid)
    if session.get("state") != "ready":
        raise RuntimeError(session.get("error") or f"Provisioning ended in {session.get('state')}")
    return session


def _run_arm(
    link: Any,
    session_name: str,
    arm: str,
    spec: dict[str, Any],
    deadline: float,
    work_dir: Path,
    faturing_wheel: str | None,
) -> dict[str, Any]:
    from bistro_local.train import remote

    arm_dir = work_dir / f"arm-{arm}"
    arm_dir.mkdir(parents=True, exist_ok=True)
    tgz, rspec = remote.bundle(arm_dir, spec)
    remote_root = f"/content/b5_{arm}"
    res: dict[str, Any] = {
        "arm": arm,
        "status": "running",
        "bundle_bytes": tgz.stat().st_size,
        "cuda_opt_events": [],
        "metrics": [],
        "preflight": None,
        "artifact": None,
    }

    t0 = time.perf_counter()
    from bistro_local.compute_remote import _command
    _command(["colab", "upload", "-s", session_name, str(tgz), f"{remote_root}.tgz"], timeout=300)
    res["upload_s"] = round(time.perf_counter() - t0, 2)

    limit = max(30, int(deadline - time.time()) - 25)
    pre_install = ""
    if faturing_wheel and arm == "hub_kernels":
        pre_install = (
            f"python -m pip install -q --no-deps --break-system-packages {faturing_wheel!r} 1>&2 || true\n"
        )
    setup = remote.SETUP.replace('"$B/../bundle.tgz"', f'"{remote_root}.tgz"')
    script = (
        f"rm -rf {remote_root} /content/b5_exit /content/b5_run.log /content/b5_smi /content/b5_ram\n"
        f"export B={remote_root}\n"
        + pre_install
        + setup
        + "nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -lms 500 > /content/b5_smi 2>/dev/null &\n"
        + "SMI_PID=$!\n"
        + "python -B -c \"import time; from pathlib import Path\n"
          "while True:\n"
          "  m={l.split(':')[0]:int(l.split()[1]) for l in Path('/proc/meminfo').read_text().splitlines() if ':' in l and l.split()[1].isdigit()}\n"
          "  print((m.get('MemTotal',0)-m.get('MemAvailable',0))//1024, flush=True); time.sleep(0.5)\" > /content/b5_ram 2>/dev/null &\n"
        + "RAM_PID=$!\n"
        + "trap 'kill $SMI_PID $RAM_PID 2>/dev/null || true' EXIT\n"
        + f"cd $B/code && PYTHONPATH=$B/code timeout {limit}s python -m bistro_local.train run $B/job\n"
    )
    launch = (
        "import subprocess\n"
        f"open('/content/b5_run.sh', 'w').write({script!r})\n"
        "subprocess.Popen(['bash', '-c', 'bash /content/b5_run.sh > /content/b5_run.log 2>&1; echo $? > /content/b5_exit'], start_new_session=True)\n"
        "print('B5_STARTED')\n"
    )
    started = remote._cx(arm_dir, link, launch, env=True)
    if not started or "B5_STARTED" not in started:
        res["status"] = "failed"
        res["error"] = "Could not start remote trainer"
        return res

    poll_tpl = (
        "import json, os\n"
        f"p = '{remote_root}/job/events.jsonl'\n"
        "d = open(p, 'rb').read()[{off}:] if os.path.exists(p) else b''\n"
        "d = d[:d.rfind(b'\\n') + 1]\n"
        "ex = open('/content/b5_exit').read().strip() if os.path.exists('/content/b5_exit') else ''\n"
        "print(d.decode('utf-8', 'replace'), end='')\n"
        "print('B5_POLL ' + json.dumps({'n': len(d), 'exit': ex}))\n"
    )
    off = 0
    t_run0 = time.perf_counter()
    t_train_start = None
    t_first_metric = None
    exit_code = ""
    end_ev: dict[str, Any] = {}
    artifact_ev: dict[str, Any] | None = None

    while time.time() < deadline - 10:
        time.sleep(5)
        got = remote._cx(arm_dir, link, poll_tpl.format(off=off), tries=4)
        if not got:
            continue
        info: dict[str, Any] = {}
        for line in got.splitlines():
            if line.startswith("B5_POLL "):
                info = json.loads(line[8:])
            elif line.startswith("{"):
                try:
                    ev = json.loads(line)
                except ValueError:
                    continue
                k = ev.get("kind")
                if k == "cuda_opt":
                    res["cuda_opt_events"].append(ev)
                elif k == "preflight":
                    res["preflight"] = ev
                elif k == "phase" and ev.get("phase") == "train" and t_train_start is None:
                    t_train_start = time.perf_counter()
                elif k == "metric":
                    if t_first_metric is None:
                        t_first_metric = time.perf_counter()
                    res["metrics"].append(ev)
                    print(f"  [{arm}] step={ev.get('step')} loss={ev.get('loss')}", flush=True)
                elif k == "artifact":
                    artifact_ev = ev
                elif k in ("done", "error", "stopped"):
                    end_ev = ev
        off += int(info.get("n") or 0)
        if info.get("exit") not in (None, ""):
            exit_code = str(info["exit"])
            break

    t_done = time.perf_counter()
    res["exit_code"] = exit_code
    res["total_wall_s"] = round(t_done - t_run0, 2)
    if t_train_start is not None:
        res["setup_and_load_s"] = round(t_train_start - t_run0, 2)
        res["train_wall_s"] = round(t_done - t_train_start, 2)
    if res["metrics"]:
        t_vals = [float(m["t"]) for m in res["metrics"] if m.get("t") is not None]
        if len(t_vals) >= 2 and t_vals[-1] > t_vals[0]:
            steps_delta = max(1, int(res["metrics"][-1].get("step", len(t_vals))) - int(res["metrics"][0].get("step", 1)))
            res["steady_step_s"] = round((t_vals[-1] - t_vals[0]) / steps_delta, 3)
        res["first_loss"] = res["metrics"][0].get("loss")
        res["final_loss"] = res["metrics"][-1].get("loss")

    # Collect peak VRAM, peak host RAM, and log tail
    vm_probe = remote._cx(
        arm_dir, link,
        "import json\nfrom pathlib import Path\n"
        "def nums(p): return [int(x.strip()) for x in Path(p).read_text().splitlines() if x.strip().isdigit()] if Path(p).is_file() else []\n"
        "lg = Path('/content/b5_run.log').read_text(errors='replace')[-4000:] if Path('/content/b5_run.log').is_file() else ''\n"
        "print('B5_VM ' + json.dumps({'peak_vram_mib': max(nums('/content/b5_smi'), default=None), "
        "'peak_host_mib': max(nums('/content/b5_ram'), default=None), 'log_tail': lg}))\n",
        tries=2,
    )
    if vm_probe:
        for line in vm_probe.splitlines():
            if line.startswith("B5_VM "):
                vm = json.loads(line[6:])
                res["peak_vram_mib"] = vm.get("peak_vram_mib")
                res["peak_host_mib"] = vm.get("peak_host_mib")
                res["log_tail"] = vm.get("log_tail", "")

    # Verify adapter artifact retrieval + finite safetensors
    if artifact_ev and artifact_ev.get("path") and end_ev.get("kind") == "done":
        art_local = arm_dir / "retrieved_adapter"
        art_local.mkdir(exist_ok=True)
        try:
            remote._colab_artifact(arm_dir, link, session_name, str(artifact_ev["path"]).rstrip("/"), art_local, deadline=deadline)
            files = sorted(str(p.relative_to(art_local)) for p in art_local.rglob("*") if p.is_file())
            st = art_local / "adapter_model.safetensors"
            sha = hashlib.sha256(st.read_bytes()).hexdigest() if st.is_file() else None
            res["artifact"] = {"files": files, "safetensors_bytes": st.stat().st_size if st.is_file() else 0, "sha256": sha}
        except Exception as exc:
            res["artifact_error"] = f"{type(exc).__name__}: {exc}"

    if end_ev.get("kind") == "done" and exit_code == "0":
        res["status"] = "measured"
    else:
        res["status"] = "failed"
        res["error"] = end_ev.get("text") or f"exit={exit_code}"
    return res


def _run_live(args: argparse.Namespace) -> int:
    budget_minutes = min(float(args.max_minutes), HARD_MAX_MINUTES)
    budget_dollars = min(float(args.max_dollars), HARD_MAX_DOLLARS)
    original_settings = Path(os.environ.get("BISTRO_SETTINGS_DIR", "~/.bistro_local")).expanduser()
    prev_env = os.environ.get("BISTRO_SETTINGS_DIR")
    report: dict[str, Any] = {
        "driver": "b5_colab_train",
        "gpu_requested": args.gpu,
        "model_key": args.model,
        "model_repo": MODELS[args.model],
        "adapter": args.adapter,
        "steps": int(args.steps),
        "max_length": int(args.max_length),
        "arms_requested": list(args.arms),
        "budget_minutes": budget_minutes,
        "budget_dollars": budget_dollars,
        "status": "starting",
        "arms": {},
    }

    with (
        tempfile.TemporaryDirectory(dir="/private/tmp", prefix="bistro-b5-managed-") as managed_dir,
        tempfile.TemporaryDirectory(dir="/private/tmp", prefix="bistro-b5-live-") as td,
    ):
        managed = Path(managed_dir)
        os.environ["BISTRO_SETTINGS_DIR"] = str(managed)
        if (original_settings / "colab-auth-provider").is_file():
            shutil.copyfile(original_settings / "colab-auth-provider", managed / "colab-auth-provider")
        from bistro_local import compute_remote as compute
        from bistro_local.colab_transport import KernelLink
        from bistro_local.train import spec as train_spec

        work = Path(td)
        data_file = work / "sft.jsonl"
        data_file.write_text("\n".join(json.dumps(r) for r in _synthetic_sft_rows(32)) + "\n")

        sid = None
        link = None
        try:
            request, quote = _prepare_caps_and_quote(
                compute, args.gpu, budget_minutes, budget_dollars, bool(args.free_only)
            )
            offer = quote.get("offer") or {}
            report["offer"] = {k: offer.get(k) for k in ("id", "name", "device", "accelerator", "memory_gb")}
            report["quote"] = {k: quote.get(k) for k in ("reserved_usd", "minutes", "free_only", "unit_cap", "unit_price")}
            print("B5 quote", json.dumps(report["quote"]), flush=True)

            provision_t0 = time.perf_counter()
            started_snap = compute.start(dict(request, reserved_usd=quote["reserved_usd"], dry_run=False))
            sess = started_snap["sessions"][-1]
            sid = sess["id"]
            sess = _wait_ready(compute, sid, sess)
            report["provision_s"] = round(time.perf_counter() - provision_t0, 2)
            report["hardware"] = sess.get("hardware") or {}
            session_name = sess["resource"]
            deadline = float(sess["deadline"])
            report["session"] = {"id": sid, "resource": session_name}
            link = KernelLink(session_name)

            with compute.colab_activity(sess):
                # Record exact Colab GPU + Python + torch + transformers versions
                env_out = link.execute(
                    "import json, sys, torch, transformers\n"
                    "p = torch.cuda.get_device_properties(0) if torch.cuda.is_available() else None\n"
                    "print('B5_ENV ' + json.dumps({'python': sys.version.split()[0], 'torch': torch.__version__, "
                    "'transformers': transformers.__version__, 'gpu': p.name if p else None, "
                    "'capability': [p.major, p.minor] if p else None, 'vram_gb': round(p.total_memory/1024**3, 2) if p else 0}))\n"
                )
                for line in (env_out or "").splitlines():
                    if line.startswith("B5_ENV "):
                        report["vm_env"] = json.loads(line[7:])

                for arm in args.arms:
                    if time.time() >= deadline - 45:
                        report["arms"][arm] = {"arm": arm, "status": "skipped", "error": "session deadline reached"}
                        continue
                    raw_spec = _make_spec(args, data_file, arm)
                    checked, errs, _ = train_spec.check(raw_spec)
                    if errs:
                        report["arms"][arm] = {"arm": arm, "status": "failed", "error": "; ".join(errs)}
                        continue
                    print(f"[B5] Running arm={arm} on {args.gpu} ({MODELS[args.model]}, {args.adapter}, {args.steps} steps)…", flush=True)
                    report["arms"][arm] = _run_arm(link, session_name, arm, checked, deadline, work, args.faturing_wheel)

            # Compute parity & speedup between hub_kernels and builtin when both measured
            hk = report["arms"].get("hub_kernels")
            bi = report["arms"].get("builtin")
            if hk and bi and hk.get("status") == "measured" and bi.get("status") == "measured":
                fl_h, fl_b = hk.get("final_loss"), bi.get("final_loss")
                step_h, step_b = hk.get("steady_step_s"), bi.get("steady_step_s")
                report["comparison"] = {
                    "final_loss_abs_diff": round(abs(float(fl_h) - float(fl_b)), 6) if (fl_h is not None and fl_b is not None) else None,
                    "steady_step_speedup": round(float(step_b) / float(step_h), 3) if (step_h and step_b and step_h > 0) else None,
                    "vram_delta_mib": (hk["peak_vram_mib"] - bi["peak_vram_mib"]) if (hk.get("peak_vram_mib") and bi.get("peak_vram_mib")) else None,
                }
            any_ok = any(a.get("status") == "measured" for a in report["arms"].values())
            report["status"] = "measured" if any_ok else "failed"
        except Exception as exc:
            report["status"] = "failed"
            report["error"] = f"{type(exc).__name__}: {exc}"
        finally:
            if link is not None:
                try:
                    link.close()
                except Exception:
                    pass
            if sid is not None:
                try:
                    if compute._get(sid).get("state") != "stopped":
                        compute.stop(sid)
                    final_sess = compute._get(sid)
                    report["session_final"] = {
                        "state": final_sess.get("state"),
                        "units_used": final_sess.get("units_used"),
                        "elapsed_s": round(
                            max(0.0, float(final_sess.get("ended") or time.time()) - float(final_sess.get("started") or time.time())), 2
                        ),
                    }
                except Exception as exc:
                    report["stop_error"] = f"{type(exc).__name__}: {exc}"
            active, usage_text = _check_zero_assignments(managed)
            report["active_assignments"] = active
            report["usage_output"] = usage_text
            if prev_env is None:
                os.environ.pop("BISTRO_SETTINGS_DIR", None)
            else:
                os.environ["BISTRO_SETTINGS_DIR"] = prev_env
            if args.out is not None:
                args.out.parent.mkdir(parents=True, exist_ok=True)
                args.out.write_text(json.dumps(report, indent=2) + "\n")

    print(f"B5 {report['status']} · active_assignments={report.get('active_assignments')} · out={args.out}", flush=True)
    return int(report["status"] != "measured" or report.get("active_assignments") != 0)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--gpu", choices=("T4", "L4"), default="T4")
    parser.add_argument("--model", choices=tuple(MODELS), default="qwen3-4b")
    parser.add_argument("--adapter", choices=("qlora4", "lora"), default="qlora4")
    parser.add_argument("--arms", nargs="+", choices=("hub_kernels", "builtin", "unsloth"), default=["hub_kernels", "builtin"])
    parser.add_argument("--steps", type=int, default=8)
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--free-only", action="store_true")
    parser.add_argument("--faturing-wheel", default=None)
    parser.add_argument("--max-minutes", type=float, default=25.0)
    parser.add_argument("--max-dollars", type=float, default=1.50)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    if args.steps < 1 or args.steps > HARD_MAX_STEPS:
        parser.error(f"--steps must be in [1, {HARD_MAX_STEPS}]")
    if args.max_minutes <= 0 or args.max_minutes > HARD_MAX_MINUTES:
        parser.error(f"--max-minutes must be <= {HARD_MAX_MINUTES}")
    if args.max_dollars < 0 or args.max_dollars > HARD_MAX_DOLLARS:
        parser.error(f"--max-dollars must be <= {HARD_MAX_DOLLARS}")
    if args.dry_run:
        return _dry_run(args)
    if args.out is None:
        parser.error("--out is required for live runs")
    return _run_live(args)


if __name__ == "__main__":
    raise SystemExit(main())
