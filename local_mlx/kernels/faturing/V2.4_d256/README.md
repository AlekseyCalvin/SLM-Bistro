# Part IV — V2.4 D256

V2.4 adds FP16 D256 forward to the fixed-length, caller-buffer, and packed varlen APIs. It uses the fork's online softmax, GQA indexing and bottom-right causal mask. The D256 backward API raises explicitly. The contiguous decode case uses the same kernel with a one-row query and a long KV sequence. [Overlay](V23.2_to_V24_d256.patch#L5-L117) · [Existing GQA and varlen addressing](https://github.com/AlekseyCalvin/FATuring_v2_bistro/blob/7a7876f/V2.3.2_d96n128/source_overlay_v23/csrc/flash_attn/src/flash_fwd_kernel.h#L65-L112) · [Causal bounds](https://github.com/AlekseyCalvin/FATuring_v2_bistro/blob/7a7876f/V2.3.2_d96n128/source_overlay_v23/csrc/flash_attn/src/flash_fwd_kernel.h#L251-L276)

## Tile

M32×N32 uses two warps with 16 query rows apiece. With separate V, shared memory is `2 × 256 × (32 + 32 + 32) = 49,152` bytes, with output staging reusing the query tile. M64×N32 requires 65,536 bytes and M32×N64 requires 81,920 bytes. The D256 output fragment alone represents `16 × 256 ÷ 32 = 128` FP32 values per lane in all three configurations. The build and benchmark receipts determine spills, timing and whether it is worth adding a second tile or a split-KV decode candidate. [V2.4 tile](V23.2_to_V24_d256.patch#L103-L117) · [Warp layout](https://github.com/AlekseyCalvin/FATuring_v2_bistro/blob/7a7876f/V2.3.2_d96n128/source_overlay_v23/csrc/flash_attn/src/kernel_traits.h#L59-L73) · [Shared memory allocation](https://github.com/AlekseyCalvin/FATuring_v2_bistro/blob/7a7876f/V2.3.2_d96n128/source_overlay_v23/csrc/flash_attn/src/flash_fwd_launch_template.h#L58-L93)

## Linux build

Use the target Python and PyTorch build with a CUDA 13.0 toolkit, C++20 support and Ninja. The recipe pins ssiu, the fork payload and CUTLASS, sets `TORCH_CUDA_ARCH_LIST=7.5` and reuses the V2.3.2 flags. Build off Colab and install the matching wheel on Colab. [Linux recipe](build_linux.sh#L6-L10) · [Build flags and wheel command](build_linux.sh#L54-L66) · [V2.3.2 flags](https://github.com/AlekseyCalvin/FATuring_v2_bistro/blob/7a7876f/V2.3.2_d96n128/RUN_V23_BUILD.bat#L19-L36)

```sh
bash V2.4_d256/build_linux.sh --prepare-only /tmp/faturing-v24-source
PYTHON=python3.13 bash V2.4_d256/build_linux.sh --wheel-dir dist
```

The V2.0 patch expects a V1 freeze with local changes in four tracked paths. The bridge comes from reversing the published V2.0 diff against its overlay payload and checking the expected V1 hashes. The Linux replay verifies every base and overlay file listed in the V2.0 provenance. The fork's `kernel_traits.h` payload has an extra trailing CRLF, which the replay removes only when that restores the expected hash. The combined V2.3.2 overlay applies directly after V2.2. [Pinned ssiu base](https://github.com/ssiu/flash-attention-turing/commit/9ef98fcb506bb1e2fe3cece50935e2935bf6b124) · [V1 and V2.0 hashes](https://github.com/AlekseyCalvin/FATuring_v2_bistro/blob/7a7876f/V2.0/PROVENANCE.json) · [Verified replay](replay_v2.py#L12-L42) · [V2.3.2 apply](https://github.com/AlekseyCalvin/FATuring_v2_bistro/blob/7a7876f/V2.3.2_d96n128/apply_v23_overlay.py#L13-L28)

## Validation

Run the unittest suite with the V2.4 wheel installed. The benchmark checks FP16 SDPA outputs, FP32 log-sum-exp, and actual probability rows recovered using one-hot V. Its long-context KL measures 256-bucket marginals of sampled softmax rows. The full T1 driver records per-case timings and memory. [GPU tests](tests/test_d256.py#L14-L76) · [Benchmark oracle and timing](bench_d256.py#L105-L161) · [T1 driver](../../../tests/remote/t4_kernels.py)

```sh
PYTHONPATH=V2.4_d256 python -m unittest discover -s V2.4_d256/tests -v
python V2.4_d256/bench_d256.py
```

Upstream attention code and attribution are from [ssiu/flash-attention-turing](https://github.com/ssiu/flash-attention-turing) and the [FATuring V2 fork](https://github.com/AlekseyCalvin/FATuring_v2_bistro/blob/7a7876f/README.md#acknowledgements).
