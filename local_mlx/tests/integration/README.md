# P11 host integration evidence

P11 changes only `workspace.py`, `ui_host.py`, `app_backend.py`, `mlx_train.py`, `library.py`,
`train/jobs.py`, `train/process.py`, this directory and its Status block in the overhaul contract.
The three runtime entry surfaces share the job queue. Model frameworks run in training children;
classic callbacks retain their exact trainer arguments and real SVG output.

Run the framework-free regression suite:

```sh
PYTHONPATH=local_mlx local_mlx/.venv/bin/python -B local_mlx/tests/integration/test_p11.py
```

Observed: `Ran 17 tests ... OK`. It covers stray job files, phase and runtime restoration,
registration once with finite-weight validation, retained quantized selections, load-event relay,
input retention and failed/forced-transfer cleanup, tokenizer-only isolation, legacy argument and
LoRA translation, scoped STOP, and recording GPU ownership before downloads.

Run each real proof outside the sandbox, sequentially:

```sh
PYTHONPATH=local_mlx local_mlx/.venv/bin/python -B local_mlx/tests/integration/p11_host.py
PYTHONPATH=local_mlx local_mlx/.venv/bin/python -B local_mlx/tests/integration/p11_compat.py
```

Both scripts take `/tmp/bistro-gpu.lock`, start `run.sh` on 7876, use tiny SmolLM2 checkpoints,
and assert removal of their own test roots. Original data, downloads and adapters are under
`/Volumes/soonRICO/bistro_local/_test/p11-{host,compat}`; processed Arrow scratch is internal and
removed with its temporary directory. They never use 7862 or alter an existing app session.

`p11_host_results.json` contains the actual `/api/state` responses before, during and after four
HTTP runs: MLX/MPS completion and mid-training STOP. Final STOP times were 1.799 s and 2.279 s,
including checks that the leader and captured descendants were gone or zombies. Both completion
runs produced two optimizer updates, measured preflight and a registered final artifact. MLX
reported no requantization and reused its retained 4-bit checkpoint on the second run. The receipt
has SHA-256 values for all seven implementation files. Restoration uses an explicit live-PID
inference-subject fixture, with no second model allocation; it is a state/subject proof, not a
new inference-model generation or browser-visual proof.

`p11_compat_results.json` records three more real runs (six optimizer updates): classic Torch/MPS
and MLX callbacks through `/api/run`, and `run_lora` from a framework-free caller while the host
also watches the same queue. Charts and registered paths were checked; no execution worker was
started. Prepared MLX train/validation files and the exact legacy scale 0.5 were retained.

Additional regressions passed: the 24 P2 fact/input/HTTP checks, 32 P5 library checks, and all six
P1 checks, including the unresponsive-grandchild STOP test. No dependency was installed or changed.

One earlier HTTP replay used Arrow scratch on exFAT and its MPS process died with SIGBUS in
PyArrow `StringArray.__getitem_py` / `to_pylist` before preflight. The macOS report was
`Python-2026-11-12-231037.ips`. The final replay uses internal Arrow scratch. P11 does not claim
to fix the external Arrow mmap failure; its reproduction/storage investigation is handed to P2.

Internal integration additions: RunSpec `model_id`, compatibility `legacy_kwargs`,
`mlx_prepared_data`, `mlx_num_layers`, `mlx_lora_scale`; status `host_finished`,
`registered_artifact`, optional `registration_error`; `inputs.json` with original source ids,
resolved paths and usability/closure; file-index `job` and `keep`; tokenizer-only library kind
`tokenizer` at `tokenizers/<org>/<name>`. Existing state topics/endpoints retain their names.
Training `runtime` includes stable `repo`, physical `path`, aliases in `protected_paths`, backend
and phase; `runtime`'s display label includes the phase for existing Menu/telemetry consumers.
`topic/load` events relay real input preparation; legacy-only `legacy_view` events carry the
trainer's actual SVG and optional archive path. There are no new public HTTP routes.
