"""K3 Gated DeltaNet source build and paired CUDA replay, launched by l4_driver_k3."""
from __future__ import annotations

from collections.abc import Mapping
from contextlib import ExitStack, contextmanager
from functools import wraps
import hashlib
import io
from importlib.util import find_spec
import json
import os
from pathlib import Path
import re
import select
import shutil
import subprocess
import sys
import tarfile
from tempfile import TemporaryDirectory
import time

from l4_driver_h2 import SHORT_PROMPT, bf16_tie_analysis, format_prompt


REPO = "Qwen/Qwen3.5-0.8B"
CONV = "1.7.0"
FLA = "0.6.0"
WHEEL_MODE = f"causal-conv1d-{CONV}-native-arch-v1"
WHEEL_SLOT = f"{REPO}::{WHEEL_MODE}"
SDIST = "https://files.pythonhosted.org/packages/f4/d1/eba27735f31bd5527d39a3c7f693e6ded7b844cab275db719a15ad37b6cd/causal_conv1d-1.7.0.tar.gz"
SOURCE_SHA = "3202758494eaa7b597ce1c282dfa188889506bfcb92cad3c407d26736bfcd32b"
CUDA_REDIST = "https://developer.download.nvidia.com/compute/cuda/redist/"
MAX_NEW = 128
WHEEL_EXPORT = "k3-wheel.tgz"


def _has_gated_delta(config):
    text = config.get("text_config", config)
    if not isinstance(text, Mapping):
        return False
    kinds = text.get("layer_types")
    if not isinstance(kinds, (list, tuple)) or "linear_attention" not in kinds:
        return False
    keys, values, kd, vd, width = (text.get(name) for name in (
        "linear_num_key_heads", "linear_num_value_heads", "linear_key_head_dim", "linear_value_head_dim",
        "linear_conv_kernel_dim",
    ))
    return (all(type(n) is int and n > 0 for n in (keys, values, kd, vd, width))
            and values % keys == 0 and width in (2, 3, 4))


def _pack_wheel(wheel, dest, key):
    from bistro_local.engine.compile_cache import MANIFEST
    from l4_driver_k3 import artifact_facts

    row = {"key": key, "allocated_bytes": wheel.stat().st_blocks * 512}
    with tarfile.open(dest, "w:gz", compresslevel=3) as archive:
        raw = json.dumps(row).encode()
        header = tarfile.TarInfo(MANIFEST)
        header.size = len(raw)
        archive.addfile(header, io.BytesIO(raw))
        archive.add(wheel, arcname=f"wheels/{wheel.name}")
    return {**row, **artifact_facts(dest)}


def _restore_wheel(source, root, key):
    from bistro_local.engine.compile_cache import MANIFEST, manifest

    if manifest(source)["key"] != key:
        return False
    with tarfile.open(source, "r:gz") as archive:
        members = [item for item in archive if item.name != MANIFEST]
        if len(members) != 1:
            raise ValueError("Expected one wheel in the Gated DeltaNet archive")
        wheel, = members
        if not wheel.isfile() or not re.fullmatch(fr"wheels/causal_conv1d-{re.escape(CONV)}-[^/]+\.whl", wheel.name):
            raise ValueError("Unexpected artifact in the Gated DeltaNet archive")
        archive.extract(wheel, root, filter="data")
    return True


def prepare_host(transport, revision):
    from bistro_local.engine import compile_cache as cache
    from bistro_local.engine.remote_runtime import _cache_archive

    raw = transport.poll(f"""
import sys
sys.path.insert(0, {str(transport.root)!r})
from bistro_local.engine.compile_cache import worker_key
print('K3_WHEEL ' + str(worker_key({REPO!r}, {revision!r}, {WHEEL_MODE!r})))
""")
    key = next((line[9:] for line in raw.splitlines() if line.startswith("K3_WHEEL ")), None)
    if not cache.is_key(key):
        raise RuntimeError("The L4 did not return a valid wheel cache key")
    archive = _cache_archive(WHEEL_SLOT)
    if archive.is_file() and cache.manifest(archive)["key"] == key:
        transport.upload(archive, f"compile-in-{key}.tgz")
    return key


def finish_host(transport, report, key):
    from bistro_local.engine.compile_cache import manifest
    from bistro_local.engine.remote_runtime import _cache_archive
    from l4_driver_k3 import download_artifact

    row = report.get("wheel_cache_export")
    if row is not None:
        dest = _cache_archive(WHEEL_SLOT)
        download_artifact(transport, WHEEL_EXPORT, dest, row)
        if manifest(dest)["key"] != key or row["key"] != key:
            raise ValueError("Gated DeltaNet archive was produced for a different key")
        row["archive_allocated_bytes"] = dest.stat().st_blocks * 512
    elif report.get("status") == "measured":
        raise RuntimeError("Gated DeltaNet measurement finished without a wheel archive")


def _target_setup(path, cc):
    """Keep the published kernels and build only the VM's CUDA architecture."""
    source = path.read_text()
    marker = "    # HACK: The compiler flag "
    if source.count(marker) != 1:
        raise ValueError("Unexpected architecture block in the pinned causal-conv1d source")
    path.write_text(source.replace(marker, f'    cc_flag = ["-gencode", "arch=compute_{cc},code=sm_{cc}"]\n' + marker))


def _download_toolkit(work):
    from urllib.request import urlopen

    with urlopen(CUDA_REDIST + "redistrib_13.0.2.json", timeout=15) as reply:
        manifest = json.load(reply)
    kit = work / "cuda"
    for name in ("cuda_nvcc", "cuda_crt", "cuda_cudart", "cuda_cccl", "libnvvm"):
        artifact = manifest[name]["linux-x86_64"]
        with TemporaryDirectory(prefix=name, dir=work) as folder:
            unpack = Path(folder)
            source = unpack / "artifact.tar.xz"
            with urlopen(CUDA_REDIST + artifact["relative_path"], timeout=40) as reply, source.open("wb") as dest:
                shutil.copyfileobj(reply, dest)
            with source.open("rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != artifact["sha256"]:
                    raise ValueError(f"NVIDIA download digest failed for {name}")
            with tarfile.open(source) as archive:
                archive.extractall(unpack, filter="data")
            files, = (p for p in unpack.iterdir() if p.is_dir())
            shutil.copytree(files, kit, dirs_exist_ok=True, symlinks=True)
    return kit


def _toolkit(cuda_version, work):
    choices = [os.environ.get("CUDA_HOME"), shutil.which("nvcc"), "/usr/local/cuda",
               *map(str, sorted(Path("/usr/local").glob("cuda-*"), reverse=True))]
    found = []
    for value in filter(None, choices):
        path = Path(value)
        nvcc = path if path.name == "nvcc" else path / "bin" / "nvcc"
        if not nvcc.is_file():
            continue
        line = subprocess.check_output([str(nvcc), "--version"], text=True, timeout=10)
        version = re.search(r"release (\d+\.\d+)", line)
        if version:
            found.append(version[1])
            # Torch's extension builder requires the same CUDA major.
            if version[1].split(".")[0] == cuda_version.split(".")[0]:
                return str(nvcc.parent.parent), version[1], "image"
    if cuda_version == "13.0":
        print(f"Staging NVIDIA CUDA 13.0.2 compiler components. Image toolkits: {sorted(set(found))}", flush=True)
        kit = _download_toolkit(work)
        subprocess.run([str(kit / "bin" / "nvcc"), "--version"], check=True, timeout=10)
        return str(kit), "13.0", "NVIDIA 13.0.2 redist"
    raise RuntimeError(f"No nvcc matching Torch CUDA {cuda_version}. Observed toolkits: {sorted(set(found))}")


def _wheel(root, *, cuda_version, cc):
    """Build once for this runtime key. Publish only a complete wheel."""
    from urllib.request import urlopen
    from bistro_local import remote_env

    wheels = root / "wheels"
    wheels.mkdir(parents=True, exist_ok=True)
    matches = list(wheels.glob(f"causal_conv1d-{CONV}-*.whl"))
    if len(matches) > 1:
        raise ValueError("Wheel cache has more than one causal-conv1d artifact")
    if matches:
        return matches[0], {"build_seconds": 0., "cache_hit": True}

    remote_env.install({"wheel": None, "ninja": None, "setuptools": "64"})
    with TemporaryDirectory(prefix="gdn-build-", dir=root) as temp:
        work = Path(temp)
        start = time.perf_counter()
        cuda_home, nvcc, toolkit_source = _toolkit(cuda_version, work)
        toolchain_seconds = time.perf_counter() - start
        source = work / "source.tgz"
        with urlopen(SDIST, timeout=30) as reply, source.open("wb") as dest:
            shutil.copyfileobj(reply, dest)
        if hashlib.sha256(source.read_bytes()).hexdigest() != SOURCE_SHA:
            raise ValueError("causal-conv1d source digest does not match PyPI")
        with tarfile.open(source) as archive:
            archive.extractall(work, filter="data")
        project = work / f"causal_conv1d-{CONV}"
        _target_setup(project / "setup.py", cc)
        env = dict(os.environ, CUDA_HOME=cuda_home, CAUSAL_CONV1D_FORCE_BUILD="TRUE",
                   CAUSAL_CONV1D_SKIP_CUDA_BUILD="FALSE", MAX_JOBS="2", PIP_BREAK_SYSTEM_PACKAGES="1")
        if toolkit_source != "image":
            import torch

            vendor = Path(torch.__file__).parent.parent / "nvidia"
            includes = [str(p) for p in vendor.glob("*/include") if p.is_dir()]
            env["CPLUS_INCLUDE_PATH"] = os.pathsep.join(filter(None, [*includes, env.get("CPLUS_INCLUDE_PATH")]))
            env["CPATH"] = os.pathsep.join(filter(None, [*includes, env.get("CPATH")]))
        start = time.perf_counter()
        subprocess.run([sys.executable, "-m", "pip", "wheel", "--no-build-isolation", "--no-deps",
                        "--wheel-dir", temp, str(project)], env=env, timeout=750, check=True)
        elapsed = time.perf_counter() - start
        complete, = work.glob(f"causal_conv1d-{CONV}-*.whl")
        wheel = wheels / complete.name
        complete.replace(wheel)
    return wheel, {"build_seconds": elapsed, "cache_hit": False, "nvcc": nvcc, "source_sha256": SOURCE_SHA,
                   "toolkit": toolkit_source, "toolchain_seconds": toolchain_seconds}


def _install_pair(wheel, overlay):
    env = dict(os.environ, PIP_BREAK_SYSTEM_PACKAGES="1")
    pip = [sys.executable, "-m", "pip", "--disable-pip-version-check", "install", "--target", str(overlay),
           "--no-deps", "--only-binary=:all:"]
    start = time.perf_counter()
    subprocess.run([*pip, str(wheel)], env=env, timeout=90, check=True)
    subprocess.run([*pip, f"flash-linear-attention=={FLA}", f"fla-core=={FLA}"], env=env, timeout=120, check=True)
    return time.perf_counter() - start


def _watch(module, name, counts):
    fn = getattr(module, name)

    @wraps(fn)
    def watched(*args, **kwargs):
        counts[name] = counts.get(name, 0) + 1
        return fn(*args, **kwargs)

    setattr(module, name, watched)


def worker(args):
    """Run one unmodified Transformers arm with a separate package environment."""
    from safetensors.torch import save_file
    import torch
    from bistro_local import cuda_candidates as cuda, remote_env

    protocol = os.fdopen(os.dup(sys.stdout.fileno()), "w", buffering=1)
    os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
    counts = {}
    if args.gdn_worker == "fast":
        import causal_conv1d as conv
        from fla.ops import gated_delta_rule as fla

        assert remote_env.package_version("causal-conv1d") == CONV
        assert remote_env.package_version("flash-linear-attention") == FLA
        for module, names in ((conv, ("causal_conv1d_fn", "causal_conv1d_update")),
                              (fla, ("chunk_gated_delta_rule", "fused_recurrent_gated_delta_rule"))):
            for name in names:
                _watch(module, name, counts)
    else:
        assert find_spec("fla") is None and find_spec("causal_conv1d") is None, "Built-in requires the clean image"

    from transformers import AutoModelForImageTextToText

    model = AutoModelForImageTextToText.from_pretrained(REPO, revision=args.revision, dtype=torch.bfloat16,
                                                       attn_implementation="sdpa", device_map="cuda").eval()
    assert _has_gated_delta(model.config.to_dict())
    device = cuda.cuda_environment(model)
    print(json.dumps({"environment": device}), file=protocol)
    for line in sys.stdin:
        options = json.loads(line)
        counts.clear()
        replay = cuda.replay_plain(model, torch.tensor([options["ids"]]), max_new_tokens=options["max_new"],
                                   forced_prefix=options.get("forced_prefix", ()))
        save_file({"outputs": replay.outputs.detach().cpu().contiguous(),
                   "tokens": replay.tokens.contiguous()}, str(args.out))
        print(json.dumps({"seconds": replay.seconds, "units": replay.units, "metrics": replay.metrics,
                          "trace": replay.trace, "calls": counts}, allow_nan=False), file=protocol)
    return 0


def _response(process, timeout):
    if not select.select([process.stdout], [], [], timeout)[0]:
        raise TimeoutError("Gated DeltaNet worker exceeded its replay limit")
    line = process.stdout.readline()
    if not line:
        raise RuntimeError(f"Gated DeltaNet worker exited ({process.poll()})")
    return json.loads(line)


@contextmanager
def _arm(path, name, revision, overlay=None):
    from safetensors.torch import load_file
    from bistro_local.kernel_chooser import Replay

    # Set the arm's import path before Transformers resolves its implementations.
    driver = Path(__file__).with_name("l4_driver_k3.py")
    env = dict(os.environ)
    if overlay is not None:
        env["PYTHONPATH"] = os.pathsep.join((str(overlay), env["PYTHONPATH"]))
    result = path / f"{name}.safetensors"
    with (path / f"{name}.log").open("w+") as log, subprocess.Popen(
            [sys.executable, "-B", str(driver), "--gdn-worker", name, "--out", str(result), "--revision", revision],
            env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log, text=True) as process:
        try:
            identity = _response(process, 240)

            def replay(ids, n=MAX_NEW, prefix=()):
                process.stdin.write(json.dumps({"ids": ids, "max_new": n, "forced_prefix": prefix}) + "\n")
                process.stdin.flush()
                row = _response(process, 180)
                tensors = load_file(str(result))
                return Replay(tensors["outputs"], tensors["tokens"], row["seconds"], row["units"],
                              dict(row["metrics"], native_calls=row["calls"]), trace=row["trace"])

            yield replay, identity["environment"]
        except Exception:
            log.flush()
            log.seek(max(0, log.tell() - 3500))
            print(log.read(), flush=True)
            raise
        finally:
            if process.poll() is None:
                process.kill()


def _first_departure(reference, candidate):
    if len(reference) != len(candidate):
        raise ValueError("Both Gated DeltaNet arms must emit the same fixed request length")
    return next((i for i, (plain, fast) in enumerate(zip(reference, candidate)) if plain != fast), None)


def _bench(work, revision, overlay):
    from transformers import AutoTokenizer
    from bistro_local.kernel_chooser import Candidate, Case, ModelKey, choose
    from bistro_local.perf.measurement import Measurement
    from l4_driver_k3 import _verdict

    tokenizer = AutoTokenizer.from_pretrained(REPO, revision=revision)
    prompts = [format_prompt(tokenizer, SHORT_PROMPT)[0].tolist(),
               format_prompt(tokenizer, ("Compare two ways to preserve cadence in a translated poem. " * 22))[0, :256].tolist()]
    reference = {}
    departures = {}
    calls = {}
    first_requests = {"builtin": {}, "fast": {}}
    candidate_active = False
    with ExitStack() as stack:
        builtin, environment = stack.enter_context(_arm(work, "builtin", revision))
        fast, accelerated_env = stack.enter_context(_arm(work, "fast", revision, overlay))
        if environment["device"] != accelerated_env["device"] or environment["versions"] != accelerated_env["versions"]:
            raise ValueError("The two arms report different CUDA environments")

        def replay(name, ids, candidate):
            row = (fast if candidate else builtin)(ids)
            tokens = row.tokens.tolist()
            first_requests["fast" if candidate else "builtin"].setdefault(
                name, {"seconds": row.seconds, "metrics": row.metrics, "token_ids": tokens})
            if candidate:
                calls[name] = row.metrics["native_calls"]
                required = {"causal_conv1d_fn", "causal_conv1d_update", "chunk_gated_delta_rule", "fused_recurrent_gated_delta_rule"}
                if not all(calls[name].get(key, 0) > 0 for key in required):
                    raise RuntimeError(f"Both packages did not run all expected prefill and decode operations: {calls[name]}")
                eager = reference[name]
                index = _first_departure(eager, tokens)
                if index is not None and departures.get(name) is None:
                    scores = builtin(ids, n=index + 1, prefix=tokens[:index]).outputs[-1]
                    departures[name] = {
                        "index": index, "verdict": _verdict(scores, eager[index], tokens[index]),
                        "eager_cached": bf16_tie_analysis(scores, tokenizer, eager[index], tokens[index]),
                    }
                departures.setdefault(name, None)
            else:
                reference[name] = tokens
            return row

        def install(_model):
            nonlocal candidate_active
            candidate_active = True

            def undo():
                nonlocal candidate_active
                candidate_active = False

            return undo

        prompt_ids = {f"prompt-{n}-{len(ids)}": ids for n, ids in enumerate(prompts, 1)}
        cases = [Case(name, lambda _, name=name, ids=ids: replay(name, ids, candidate_active))
                 for name, ids in prompt_ids.items()]
        candidate = Candidate("cuda-gdn-package-pair", "FLA + causal-conv1d", f"{FLA}:{CONV}",
                              install, hook_safe=True)
        key = ModelKey(REPO, revision, environment["device"], environment["versions"], (MAX_NEW, "bf16", "sdpa"))
        choice = choose(None, key, [candidate], cases, measurement=Measurement(budget_s=300.))
        if choice["rows"][-1]["outcome"] == "contract_violated":
            # The chooser has already rejected this candidate. Finish collecting
            # first-request diagnostics for any case skipped at the failed gate.
            for name, ids in prompt_ids.items():
                if name not in first_requests["fast"]:
                    replay(name, ids, True)
        return {"choice": choice, "environment": environment, "native_calls": calls, "departures": departures,
                "prompt_ids": prompt_ids, "first_requests": first_requests}


def vm(args):
    import torch
    from huggingface_hub import hf_hub_download
    from bistro_local import paths, remote_env
    from bistro_local.engine import compile_cache as cache

    if "L4" not in torch.cuda.get_device_name() or torch.cuda.get_device_capability() != (8, 9):
        raise ValueError("This source build and benchmark require an NVIDIA L4")
    key = cache.worker_key(REPO, args.revision, WHEEL_MODE)
    if not key or key != args.artifact_key:
        raise RuntimeError("Colab wheel key differs from the worker handshake")
    root = cache.worker_root(paths.SETTINGS_DIR) / key
    report = {"repo": REPO, "revision": args.revision, "wheel_key": key}
    try:
        remote_env.install(remote_env.inference_requirements({"backend": "torch-cuda"}) | {"einops": None})
        cfg = json.loads(Path(hf_hub_download(REPO, "config.json", revision=args.revision)).read_text())
        if not _has_gated_delta(cfg):
            raise ValueError("The pinned model has no compatible Gated DeltaNet layers")
        imported = paths.SETTINGS_DIR.parent / f"compile-in-{key}.tgz"
        carried = imported.is_file() and _restore_wheel(imported, root, key)
        wheel, build = _wheel(root, cuda_version=torch.version.cuda, cc="89")
        report["wheel"] = dict(build, carried=carried, filename=wheel.name, bytes=wheel.stat().st_size,
                               allocated_bytes=wheel.stat().st_blocks * 512,
                               sha256=hashlib.sha256(wheel.read_bytes()).hexdigest())
        report["wheel_cache_export"] = _pack_wheel(wheel, args.out.parent / WHEEL_EXPORT, key)
        print(f"causal-conv1d wheel · {build['build_seconds']:.1f} s · {wheel.stat().st_size:,} bytes", flush=True)
        with TemporaryDirectory(prefix="gdn-replay-", dir=args.out.parent) as folder:
            work = Path(folder)
            overlay = work / "packages"
            report["install_pair_seconds"] = _install_pair(wheel, overlay)
            report.update(_bench(work, args.revision, overlay))
        for row in report["choice"]["rows"]:
            if row.get("outcome") == "failed":
                raise RuntimeError(f"{row['label']}: {row['reason']}")
        report["status"] = "measured"
        candidate = report["choice"]["rows"][-1]
        print(f"Gated DeltaNet · {candidate['outcome']} · {candidate.get('reason', report['choice']['label'])}", flush=True)
    except Exception as exc:
        report.update(status="error", error=f"{type(exc).__name__}: {exc}")
        print(report["error"], flush=True)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False))
    return int(report["status"] != "measured")


def dry_run():
    from types import SimpleNamespace
    from unittest.mock import patch
    import torch
    from bistro_local.kernel_chooser import Replay

    cfg = {"text_config": dict(layer_types=["linear_attention", "full_attention"], linear_num_key_heads=2,
                               linear_num_value_heads=4, linear_key_head_dim=128, linear_value_head_dim=128,
                               linear_conv_kernel_dim=4)}
    assert _has_gated_delta(cfg)
    assert not _has_gated_delta({"model_type": "qwen3_5", "layer_types": ["full_attention"]})
    assert _first_departure([1, 2, 3], [1, 2, 3]) is None and _first_departure([1, 2], [1, 3]) == 1
    counts = {}
    fn = SimpleNamespace(decode=lambda x: x + 1)
    _watch(fn, "decode", counts)
    assert fn.decode(4) == 5 and counts == {"decode": 1}
    with TemporaryDirectory(prefix="k3-gdn-cpu-") as temp:
        root = Path(temp)
        setup = root / "setup.py"
        setup.write_text('if True:\n    cc_flag = []\n    # HACK: The compiler flag x\n')
        _target_setup(setup, "89")
        assert "arch=compute_89,code=sm_89" in setup.read_text()
        key = "a" * 64
        (root / "compiled" / "wheels").mkdir(parents=True)
        specimen = root / "compiled" / "wheels" / "causal_conv1d-1.7.0-cp313-cp313-linux_x86_64.whl"
        specimen.write_bytes(b"fixture")
        meta = _pack_wheel(specimen, root / "wheel.tgz", key)
        assert meta["allocated_bytes"] > 0 and _restore_wheel(root / "wheel.tgz", root / "fresh", key)
        wheel, receipt = _wheel(root / "fresh", cuda_version="13.0", cc="89")
        assert receipt["cache_hit"] and receipt["build_seconds"] == 0 and wheel.read_bytes() == b"fixture"
        tok = SimpleNamespace(chat_template=None, decode=lambda ids: str(ids))
        names = ("causal_conv1d_fn", "causal_conv1d_update", "chunk_gated_delta_rule", "fused_recurrent_gated_delta_rule")
        mismatch = True

        @contextmanager
        def fixture_arm(_path, name, _revision, _overlay=None):
            def replay(_ids, n=MAX_NEW, prefix=()):
                tokens = torch.ones(n, dtype=torch.long)
                if name == "fast" and mismatch:
                    tokens[2] = 2
                if prefix:
                    assert prefix == [1, 1]
                logits = torch.tensor([[0., 28.875, 28.625]] * 2, dtype=torch.bfloat16)
                elapsed = .01 if name == "fast" else .02
                return Replay(logits, tokens, elapsed, n, {"native_calls": dict.fromkeys(names, 1)})

            yield replay, {"device": "cpu", "versions": {}}

        with (
            patch(__name__ + "._arm", fixture_arm),
            patch(__name__ + ".format_prompt", return_value=torch.tensor([[1, 2, 3]])),
            patch("transformers.AutoTokenizer.from_pretrained", return_value=tok),
        ):
            rejected = _bench(root, "1" * 40, None)
            mismatch = False
            admitted = _bench(root, "1" * 40, None)
        assert rejected["choice"]["winner"] == "builtin"
        assert rejected["choice"]["rows"][-1]["outcome"] == "contract_violated", rejected["choice"]
        assert rejected["departures"].keys() == rejected["prompt_ids"].keys()
        assert all(d["index"] == 2 and d["verdict"] == "not_a_tie" for d in rejected["departures"].values())
        assert admitted["choice"]["winner"] == "cuda-gdn-package-pair", admitted["choice"]
        assert admitted["departures"] == dict.fromkeys(admitted["prompt_ids"])
    return {"status": "dry_ok", "workload": "gated-delta", "pypi_versions": [CONV, FLA]}
