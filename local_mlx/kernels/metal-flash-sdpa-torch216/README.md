# `kernels-community/metal-flash-sdpa` Rebuild Plan & `torch 2.16` Bridge

## Why Upstream Hub Builds Fail on `local_mlx/.venv`

1. **PyTorch ABI variant mismatch:** Hugging Face Hub prebuilts for `kernels-community/metal-flash-sdpa` stop at `torch215-metal-aarch64-darwin` (`@main`/`@v1`: `torch29..214`; `@v2`: `torch210..215-metal-aarch64-darwin`), whereas `local_mlx/.venv` runs `torch==2.16.0.dev20261109`. Moreover `bistro_local/packs.py:32-34` pins `kernels==0.17.2` (`<0.19`).
2. **`@main`/`@v1` API gap & `@v2` availability:** `@main`/`@v1` export `flash_attn_varlen_func` without non-varlen `flash_attn_func`, and `@v2` (which added `flash_attn_func`, `head_dim=192`, `window_size`, `softcap`, and `s_aux`) had its Hub ref removed (`mac-track-research.md:139-156`).
3. **MPS stream queue trap (`SIGTRAP`):**
   - `metal-flash-sdpa@main`'s `sdpa-metal/scaled_dot_product_attention.mm:314` forces `stream->synchronize(at::mps::SyncType::COMMIT)` per call.
   - Local `universal-metal-flash-attention-main/examples/pytorch-custom-op-ffi/src/mps_utils.mm:212-245` calls `dispatch_sync(stream->queue(), ^{ stream->endKernelCoalescing(); ... })` followed by `torch::mps::commit()`, hitting an MPS stream trap (`mfa.py:212-213`).
   - By contrast, `triton-ext-agpu-squashed/backend/AppleGPU/python/triton_apple_backend/metal_torch.mm:328-337` encodes onto PyTorch's stream via `dispatch_sync(stream->queue(), ^{ stream->commandEncoder(); ... })` without calling `endKernelCoalescing()` or forcing `torch::mps::commit()`.

## What This Package Provides

1. **`src/bistro_mps_stream_ops.mm` + `rebuild.py`**:
   - Compiles cleanly against `local_mlx/.venv`'s `torch 2.16.0.dev20261109` headers (`clang++ -std=c++20 -ObjC++ -fobjc-arc`) into `local_mlx/kernels/metal-flash-sdpa-torch216/build/`.
   - Uses queue-safe `stream->commandEncoder()` inside `dispatch_sync(stream->queue(), ...)` (with `dispatch_queue_get_label` reentrancy guard and zero forced `commit()` / `endKernelCoalescing()`), plus runtime `dlopen` probe for UMFA's `libMFAFFI.dylib`.
   - `rebuild.py --upstream-dir <path>` also automates rebuilding a cloned `kernels-community/metal-flash-sdpa` tree for `torch216-metal-aarch64-darwin`, synthesizing a `flash_attn_func` shim if missing and outputting the `build/torch216-metal-aarch64-darwin/` package layout.
2. **`torch-ext/bistro_metal_flash_sdpa/`**:
   - Exposes `flash_attn_func`, `flash_attn_varlen_func` (`@v2` signature: `window_size`, `softcap`, `s_aux`, GQA, causal, `cu_seqlens`), and `register_transformers()`, routing to the rebuilt native `torch 2.16` extension when built and verified on Metal, or exact PyTorch/MPS fallback (`bistro_local.attention.exact` semantics) when running on CPU or unsupported `@v2` features.
