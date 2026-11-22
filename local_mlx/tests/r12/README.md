# R12 memory accounting and verification

`facts.budget()` estimates the training/preflight memory envelope. On this Mac,
the measured target is the larger of process physical footprint and allocator
peak plus retained cache. RSS stays separate. Apple documents that process
footprint includes CPU/Metal memory charge and excludes clean mapped pages;
RSS can include those pages and omit other charged memory.
[Apple's memory-accounting explanation](https://developer.apple.com/videos/play/wwdc2022/10106/)
describes the distinction and the `proc_pid_rusage` API used by `macmon`.

This distinction matters in the actual receipts. A rank-4 MLX LoRA run had
0.515 GiB RSS while another had 0.722 GiB; their allocator envelopes were both
about 0.384 GiB. With process charge recorded, the independent six-run validation
had forecasts 3.83–11.11% above the measured charge envelopes.

| Term | Source and treatment |
| --- | --- |
| Weights | Real tensor headers and the graph the trainer loads. Qwen3.5 text training drops visual/MTP tensors. Existing packed weights keep their header payload. |
| New quantization | MLX converts Linear and Embedding with affine groups of 64. Quanto excludes embeddings and `lm_head`; Conv1d stays floating. Scale/shift bytes are counted. Selection of adapter targets does not restrict base quantization. |
| Trainable parameters | Exact selected block/module dimensions and rank; FP32 adapters, or full-model training dtype. |
| Gradients | One trainable-sized buffer; accumulation reuses it. |
| Optimizer | Installed optimizer slot counts, compressed-slot bytes where applicable, and wrapper storage. Unknown state shapes keep a labelled four-slot allowance. |
| Activations | Batch × effective length × residual/MLP widths × saved depth; checkpointing and eager attention retain their explicit terms. |
| Loss workspace | Installed TRL tile constants for supported fused heads; full logits for experimental ORPO/CPO and unknown backbones. MLX logits retain compute dtype. |
| Method | Pair tapes, a reference in its actual format, applicable judge, generation cache/group state. A stale judge field does not inflate SFT. |
| Validation | Only excess over the sequential training graph. |
| Recovery | MLX's committed parameter/optimizer snapshot. |
| Runtime/cache | Fitted process-charge residual: 0.580 GiB MLX; 1.390 GiB MPS LoRA; 1.530 GiB MPS QLoRA. This includes library/conversion/allocator overhead, not measured attribution to individual parts. |
| Host room | `TrainingGovernor.host()` availability and the same reserve. On macOS this is `headroom.host`, including file-backed/purgeable pages and its pressure-dependent compression credit. |

The owner's Qwen3.5 example did reach `adapter=qlora4`. The old 4.614 GiB forecast
already included a quantized base. Its errors included unused conditional-model
tensors, full-vocabulary logits on a tiled-head path, and a runtime allowance
calibrated against the wrong counter. The corrected text-base prediction is
1.627 GiB, within 2% of the owner's logged 1650.3 MiB Quanto model. The remaining
floating embedding is substantial. The revised full training estimate is
4.133 GiB, including the measured MPS runtime allowance; it remains an estimate
for that 2B configuration because its retained MPS jobs failed before training.

Calibration is bounded to the recorded Apple M3, 16 GiB, package versions,
SmolLM2-135M BF16 source, SFT/AdamW, batch 1, rank 4 or 8, last two q/v blocks,
and 64–128 tokens. Other settings use `basis=estimate`; a valid exact-spec
preflight can use `basis=measured`. The observed 11.11% maximum applies to twelve
complete physical-charge probes, not every architecture or optimizer. Samples
are taken at preflight/step boundaries; MPS allocator peaks remain sampled lower
bounds. Loading/conversion transients before preflight are not a separately
validated lifetime peak.

Run in the existing venv, outside the sandbox for Metal and the browser:

```sh
R12_VALIDATE=1 R12_RECEIPT=charge_validation.json PYTHONPATH=local_mlx local_mlx/.venv/bin/python -B local_mlx/tests/r12/replay.py
PYTHONPATH=local_mlx local_mlx/.venv/bin/python -B local_mlx/tests/r12/audit.py
```

The replay takes the shared GPU lease, starts one isolated host on 7879, checks
the visible strip/breakdown and starts three-update runs through the page.
Existing weights are linked; source hashes must remain unchanged. Internal
temporary Arrow cache avoids the earlier external-mmap failure. The browser,
server, scratch settings and `_test/r12` are removed in `finally`.

`probe/sitecustomize.py` is test-only instrumentation that adds physical-footprint
fields to the ordinary memory events. It is never added to the product runtime.
Canonical old logs lack these fields, so their RSS/allocator measurements cannot
be presented as measured process charge. Owner logs are read and hash-checked,
never rewritten.

Receipts: `charge_calibration.json` (rank 8 / length 128, fitting),
`charge_validation.json` (rank 4 / length 64, independent validation),
`comparison.json` (before/after and measurement basis), `host.json`, and
`environment.json`. `real.json`, `interrupted.json`, and `holdout_failed.json`
retain the earlier RSS-based trials and failed validation rather than hiding them.
