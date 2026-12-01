# macOS Triton Wheels & `triton-ext` Build Audit

Summary of every Triton macOS asset currently in `/Users/SOON/Free_SLM_Bistro`, why the prebuilt wheels cannot be paired in `local_mlx/.venv`, and how to build a working `cp312` `triton + AppleGPU` stack in an isolated venv.

## Inventory & Compatibility Matrix

| Artifact | Python ABI | LLVM ABI | Op Scope | `.venv` Compatibility |
| --- | --- | --- | --- | --- |
| `nbx_triton_apple-0.1.0-cp312-cp312-macosx_14_0_arm64.whl` | `cp312` (`macosx_14_0_arm64`) | `24.0git` (`libapplegpu_backend.24.0git.dylib`) | From `NeuroBrix/triton-ext` (`nbx/apple`, `b06cbb0d + 737d27c`) | `metal_torch.cpython-312-darwin.so` MPS C++ symbols resolve against `torch 2.16.0.dev20261109`, but requires matching `libtriton.so` (`b06cbb0d`) |
| `nbx_triton_apple-0.1.0-cp310-cp310-macosx_14_0_arm64.whl` | `cp310` | `24.0git` | Same as above | Wrong Python ABI for `.venv` (`3.12.5`) |
| `triton-3.7.0+git4da2e268-cp314-cp314-macosx_15_0_arm64.whl` | `cp314` (`Requires-Python: >=3.10,<3.15`) | `23.0git` (`libMLIRDialectPlugin.23.0git.dylib`) | `amd`, `nvidia` backends only; bundles 205 headers under `_C/include` | **Incompatible** with `.venv` (`cp312` vs `cp314`) and `nbx_triton_apple` (LLVM `23.0git` vs `24.0git`) |
| `triton-ext-main/` (`ci/triton-hash.txt = 0cf3bf6e`) | source | source (`llvm-info.json`) | Elementwise + masked load/store + `addptr` only (`backend/AppleGPU/README.md:24-26`) | Matches `bistro_local/sources_local.py:73-74` (no `tt.reduce` or `tt.dot`) |
| `triton-ext-agpu-squashed/` (`ci/triton-hash.txt = 4fd7cc5c`) | source | source (`llvm-info.json`) | Full `agpu`: **`tt.dot`** (`AppleMmaEncodingAttr` 8x8 simdgroup MMA), **`tt.reduce` / `tt.scan`** (`AgpuRegions.cpp`), atomics, `bfloat`, `fp8`, `metal_native` + `metal_torch` | Best in-repo source tree; needs `cp312` Triton built with `TRITON_EXT_ENABLED=1` + asserts LLVM |
| `triton-msl` (`local_mlx/bistro_local/kernels/triton_apple.py:20-31`) | pure Python / MSL | none | `bledden/triton-msl` repo not in workspace; its `make_int4_gemv` Metal kernel (`neon_k3_results.json`: `0.153 ms` at `4096x4096`) is already extracted zero-ABI into `bistro_local/kernels/mps_int4.py` | Active zero-ABI fallback via `torch.mps.compile_shader` |

## Rebuilding for `cp312` + `torch 2.16` (Isolated Venv Only)

Do **not** install into `local_mlx/.venv` or system/Homebrew Python (`ROUND-B.md`). Use `build_triton_apple_cp312.sh` to build `triton` (`4fd7cc5cfd0a84acfeb5dadb1578dffa409903fc`) + `triton-ext-agpu-squashed/backend/AppleGPU` inside `/tmp/triton-apple-venv` pointing at `.venv`'s `torch` headers or a cloned `torch` pin.

To audit wheel linkage and test-compile `triton-ext-agpu-squashed`'s `metal_torch.mm` directly against `local_mlx/.venv`'s `torch 2.16.0.dev20261109` headers:

```bash
PYTHONPATH=local_mlx:. local_mlx/.venv/bin/python local_mlx/kernels/apple-triton-build/audit.py --compile-metal-torch
```
