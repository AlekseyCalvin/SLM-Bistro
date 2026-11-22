# P2 facts and training handoff

Python-only implementation. The lean host imports no Torch, MLX, Transformers, TRL or Datasets for these routes.
Tokenization, Torch constructor inspection and stepped Torch schedules execute in short-lived CPU subprocesses.
Model components read the existing registration header reader; they never download checkpoint tensors.

Run the CPU/HTTP checks:

```sh
PYTHONPATH=local_mlx HF_DATASETS_DISABLE_PROGRESS_BARS=1 local_mlx/.venv/bin/python -B -m unittest discover -s local_mlx/tests/facts -p 'test_*.py' -q
```

Run the real checks with Metal available:

```sh
PYTHONPATH=local_mlx local_mlx/.venv/bin/python -B local_mlx/tests/facts/real_runs.py
PYTHONPATH=local_mlx local_mlx/.venv/bin/python -B local_mlx/tests/facts/calibrate.py
```

`real_runs.py` takes the shared accelerator lock, uses only `_test/p2-real`, releases the lock and removes its
inputs/outputs in `finally`. It refuses to overwrite an existing test folder. Calibration reads its compact receipt
and header facts, fits a runtime allowance on SFT/DPO and reports ORPO separately. It launches no models.

## Frontend handoff (P3/P4)

All routes are registered by `train/api.py`; the existing lean router picks them up automatically.

- `POST /api/train/budget {spec}` returns the requested budget fields, with `unit:'GiB'`, `framework`, `longest_tokens`,
  `trained_params`, `state_slots`, `spec_key`, `warnings`, `error_basis` and `offload_note`. `peak_gb` and `offload_gb`
  are null when headers are unavailable; show the warning, not a zero-size model. Parts add `runtime` and `recovery`
  to the requested components. The peak is the run's incremental requirement; total, reserve and other usage are
  separate quantities. No RSS/GPU double counting. `offload_gb` describes estimated excess, not a promise that a
  training algorithm can offload it. A returned `error_pct` is the measured calibration-set error, with its narrow
  scope in `error_basis`, not a universal uncertainty bound. `spec.preflight:{spec_key,peak_gb}` switches to measured
  only for an exact matching spec; otherwise the endpoint retains its estimate.
- `POST /api/train/lengths {dataset,subset,split,method,template,model,fw?,sample_size?,max_length?,spec?}` returns
  `n`, `tokens`, `hist`, `longest`, plus `framework`, `method`, `template`, `policy_applied:false`, `length_basis`,
  `sample:{rows_sampled,total_rows,sampled,selection,requested}` and
  `policies:{keep_start,keep_end,drop}:{rows_affected,rows_lost,tokens_lost,rows_without_target}`. Counts describe
  the measured sample. Pair lengths use the longer side for padding; token losses count both scored sides.
  Histograms are **after method formatting, before the selected cut**. Draw the sequence-length cut over them.
  A cut that removes every supervised target loses the whole row, which is counted. Vision lengths use the image
  processor and include image tokens; arbitrary token cuts are not offered for vision. Torch CPT returns its real
  document blocks. Complete measured split maxima are cached for budget estimates; sampled maxima do not lower a
  conservative maximum-length estimate.
- `POST /api/train/splits {dataset}` returns `subsets:[{name,splits:[{name,rows}]}]` and `source`. Local split JSON,
  directories, saved DatasetDict, JSONL, CSV/TSV, text, Arrow and Parquet use the same selection names as training.
- `POST /api/model/components {model,refresh?}` returns the requested shape plus `modules` (every actual path),
  `layer_indices`, `config`, `revision`, `basis`, `warnings`. `pattern` has relative names and the exact `layers`
  where each shape occurs; irregular blocks remain distinct. `extras` are outside blocks. `totals.bytes` is stored
  tensor payload, `totals.params` logical parameters (quantization scales are storage, not learned parameters).
  An opaque packing's unknown dimensions remain null; portable module maps recover original dimensions when present.
- `GET /api/train/optimizers?fw=torch|mlx` returns the requested constructor records. There are 149 Torch choices
  and ten MLX choices in the tested environment. Native Torch aliases are `torch_sgd`, `torch_adamw`, etc.; existing
  ids keep their meanings. `supports` adds `train` and `reason`. Unsupported update protocols are rejected before
  launch. `state_slots:null` means shape-dependent/uncharacterised state; budgets label their four-slot allowance.
  Bounds not encoded by a constructor remain null; do not invent slider limits. Tuple defaults need multiple numeric
  controls. `lr` uses the shared learning-rate setting. Pass constructor values as `spec.optimizer_params`.
- `POST /api/train/schedule {fw|framework?,steps,warmup,learning_rate?,spec?}` returns
  `{steps,warmup,framework,learning_rate,indices,curves,classes,errors,basis,index_basis}`. Rates are **absolute**, not
  normalised separately per curve. `indices` are zero-based optimizer updates; each value is used before the update.
  Up to 400 sampled positions preserve the actual total step count. MLX previews use the same expression as runs.
  `proportion` returns an explicit error: that library object maps LR to another quantity and is not an LR scheduler.

Registry field types `modules`, `layer_range`, `optimizer_params` need dedicated controls. `target_modules` accepts
`all-linear`, a legacy comma-separated string, or an explicit list such as `['self_attn.q_proj','self_attn.v_proj']`.
`layers` accepts existing presets, an index list, or `{start:28,end:30}` with **end excluded**. `optimizer_params`
is saved in recipes/forks and reaches both constructors. Subset/split/eval-split fields are choices populated by
`/splits`. `truncation` is `keep_start|keep_end|drop` on both text backends. Its loss counters also arrive in
`length_policy` events. Vision retains its processor-controlled image/feature alignment policy.

## P11 integration

Use the `TrainingInputs` implementation P11 added to `library.py` and `process.gpu_lease`; P2 deliberately removed
its duplicate lifecycle. P11 relays `topic/load` events and closes input leases after readers exit, including forced
STOP. P2 tests all four roles (model/data/reference/judge), the three keep policies, failure cleanup and forced-stop
cleanup. P2 additionally normalises checkpoint/final metadata **before** publishing its path and writes
`bistro_inputs.json` with the original base identity and source. Remote bundles include these runtime dependencies.
No P11-owned source was edited by P2.

## Evidence and limits

`real_results.json` records six real runs (SFT, DPO, ORPO × MLX/MPS), 18 updates, real preflight memory, policies and
adapter keys. `hub_results.json` records live split/row metadata, unquantized/8-bit headers and a 12-row sample from a
207,865-row split. The contract's suggested `mlx-community/SmolLM2-135M-Instruct-4bit` id returned 404 at verification;
4-bit header recovery is covered by a local fixture. The successful real runs reused existing cached model files;
new-download lifecycle checks use isolated mocked Hub transfers through the real Lease filesystem implementation.
`latency_results.json` records 200 calls through `api.budget` with cached real SmolLM2 headers.

Memory forecasts outside the calibration's small model/settings are unmeasured; allocator, attention, multimodal,
second-order optimizer and generation-specific workspaces can differ. MPS peak counters are sampled lower bounds.
Vision processor plumbing is tested without loading a VLM; no new end-to-end vision/generation training claim is made.
No paid remote run, full signed-app rebuild, UI work, dependency install or Space deployment was performed.
