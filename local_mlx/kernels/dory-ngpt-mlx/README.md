# bistro_dory_ngpt_mlx (`kernels >= 0.19` `[mlx-noarch]`)

Portable `[mlx-noarch]` Metal kernel package targeting Apple Silicon (`backends = ["metal"]`) for the Hugging Face `kernels >= 0.19` distribution layout (`build.toml` + `mlx-ext/bistro_dory_ngpt_mlx/`).

## Operations

Implements single-pass `float32`-accumulated SIMD-group Metal kernels matching `bistro_local/mlx_models/dory.py:61-83`:

- `justnorm(x)` (`eps = 1e-6`): L2 unit-sphere normalization along the last dimension.
- `slerp_norm(res, out, alpha)`: normalizes `res` and `out`, interpolates `a + alpha * (b - a)`, and re-normalizes in a single register-resident Metal launch (`hidden_size <= 4096`, covering Dory's `hidden_size = 2560`), eliminating multi-kernel intermediate tensor writes.
- `loop_inject(state, input_h)`: fused float32 add + L2 unit-sphere normalization.

## Usage

- **Local (`PYTHONPATH`)**: add `local_mlx/kernels/dory-ngpt-mlx/mlx-ext` to `PYTHONPATH` (same pattern documented in `local_mlx/kernels/README.md`) and import `bistro_dory_ngpt_mlx`.
- **Hub (`kernels >= 0.19`)**: build/publish this directory with `kernel-builder >= 0.19` and load with `kernels.get_kernel(...)`. Note `local_mlx/bistro_local/packs.py:32-34` currently pins `hf-kernels` to `kernels==0.17.2` and needs bumping to `>=0.19.0` for Hub `[mlx-noarch]` downloads.
- **CPU / reference validation**: `ref_justnorm`, `ref_slerp_norm`, and `ref_loop_inject` run deterministically on NumPy (`float32` accumulation) without Metal.
