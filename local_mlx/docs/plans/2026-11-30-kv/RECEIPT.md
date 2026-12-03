# KV cache round · 2026-11-30

## Outcome

Bistro can select packed KV800 for LFM3-1.7B text, TurboQuant at 2/3/4 bits, and an exact/4-bit/2-bit age-tiered cache. Automatic reads a scoped measurement table and checks the measured conversion schedule, speed, mean KL and worst-row KL. It uses exact while that fits if no measured schedule wins. The deck explains when it chooses a smaller affine cache for capacity and shows the paired decode data when available. No new speed default qualified on the measured M3 setups.

## Implementation

- The MLX affine decoder puts the packed prefix and exact tail in the same partition dispatch. One reduction merges their softmax statistics. The earlier E4 block appends, deferred conversion and state handling were required for this change and are included in the kernel commit.
- KV800 packs four growing attention layers at 200 bytes per aged token each. Their 2-bit K groups use E4M3 affine metadata and are stored before RoPE. Values use 1-bit Hadamard codes and E4M3 metadata shared across pairs of heads. Two layers retain four sink positions and the newest 256 tokens. Metal reads the packed blocks during single-token decode. Chunked prefill reconstructs one layer at a time.
- The age-tiered cache uses packed storage with a high-precision tail. Its dense attention path makes it a capacity option. The TurboQuant menu uses mlx-vlm's codebook codecs and decode paths. The earlier asymmetric TurboQuant entries remain available.
- Torch MPS already had an affine compressed decode shader through the Transformers attention registry. It is exercised by the existing route on supported families, at a single query with at least 8,192 cached tokens and resident compatible groups. No new Torch shader was needed to test the path.
- The optional `local_mlx/tests/gpu/kv_crossover.py` probe measures a local checkpoint under the GPU lock and can write a decision row to the active settings directory with `--record-repo`. The app consumes that row on subsequent loads. No probe runs during a load.

## Apple M3 16 GB measurements

MLX 0.32.4 and mlx-vlm 0.7.11. Timings are median single-token steps, alternating arms on the same teacher-forced continuation after the same context. MLX pairs use 21 scored rows, except Torch MPS uses 20. The prefix is repeated natural prose. The table is a kernel comparison on one continuation, with limited evidence about recall across other prompts. Alignment ceilings are 0.08 mean KL and 0.12 worst-row KL. Rates vary across arms and sessions, so each ratio uses its own paired exact reading.

| Checkpoint and schedule | Context | Exact tok/s | Packed tok/s | Packed / exact | Mean / worst-row KL |
| --- | ---: | ---: | ---: | ---: | ---: |
| Qwen3-1.7B 4-bit · K8/V4 from zero, two protected layers per edge | 4,096 | 41.10 | 39.11 | 0.95× | 0.00619 / 0.03267 |
| Same | 8,192 | 21.73 | 19.53 | 0.90× | 0.01187 / 0.08335 |
| Qwen3-0.6B 4-bit · K8/V4 from zero, two protected layers per edge | 4,096 | 78.26 | 82.96 | 1.06× | 0.00446 / 0.01067 |
| Same | 8,192 | 48.67 | 54.25 | 1.11× | 0.00470 / 0.01730 |
| Qwen3-0.6B 4-bit · K8/V4 deferred to 4,096, same protected layers | 4,096 | 43.34 | 37.70 | 0.87× | 0.00295 / 0.01143 |
| Same | 8,192 | 47.63 | 49.21 | 1.03× | 0.00265 / 0.00763 |
| LFM3-1.7B Base MLX 5-bit · KV800 | 4,096 | 35.25 | 29.87 | 0.85× | 0.11048 / 0.34642 |
| Same | 8,192 | 50.91 | 36.87 | 0.72× | 0.12756 / 0.31627 |
| Qwen2.5-0.5B-Instruct BF16 · Torch MPS affine K8/V4 | 8,192 | 35.75 | 17.38 | 0.49× | 0.02951 / 0.15004 |

At 8,192 tokens the LFM3 cache used 14.55 MB versus 106.75 MB as computed, including cache buffers reported by the layers. The 800-byte figure is the packed growth rate after a token ages, before temporary prefill arrays, exact tails, and window and convolution state. The Torch MPS run recorded 440 fused layer-steps. The separate Qwen3-1.7B run with no protected layers reached 1.03× at 4K and 1.12× at 8K, then 0.79× at 16K. The 4K 1/2/4/8-SIMD dispatch probe ranged from 48.11 to 51.98 tok/s against 49.03 tok/s exact. That did not support changing the dispatch geometry.

The long-context Qwen3-0.6B comparison also exercised K8/V2, 4-bit TurboQuant and age tiers. At 8K these delivered 41.79, 19.32 and 9.33 tok/s against the paired exact 40.29 tok/s. Worst-row KL was 0.309, 8.196 and 2.160 respectively. The 512-token smoke ran all three TurboQuant widths.

Source checkouts and results:

- [Local decision data](../../../bistro_local/kv_measurements.json) and [paired probe](../../../tests/gpu/kv_crossover.py). Tested Hub revisions are recorded in the data.
- [LFM3 KV800 model card](https://huggingface.co/darioooooo0o/LFM3-1.7B-Base-KV800) and [reference implementation](https://github.com/riceharvest/lfm3-kv800). Its 11.9× result is aggregate throughput at different concurrency limits on Intel Arc. It also reports a quality cost before recovery training.
- [VeloxQuant AgeTieredKV](https://veloxquant.dev/docs/algorithms/age-tiered/) and `VeloxQuant-MLX-master/age_tiered_benchmark_results.json`. The published M4 run reported 3.40 tok/s for the 8/4/2 prototype vs 8.13 exact. Bistro keeps the tiers packed but uses its own thresholds.
- `turboquant_plus-main`, `turboquant-llama3.170B-main` and `NEURONAUT_Turbo` supplied asymmetric precision and rotated codebook context. Packed GQA and split work were checked against `MTPLX-main`, `magnitude-main`, the Metal flash-attention projects and `splash-main`. LittleSpec and LittleBit focus on drafting and weight compression. The Apple Triton trees were checked as an alternative compiler route. This change uses the existing MLX Metal dispatch and reduction.

## Verification and open targets

- Used the isolated lean app on port 7881. In Brave, opened Setup, picked **LFM3 KV800**, opened **Cache tiers & projection**, and checked the first ageing threshold and the two sliding layers. Loaded the model through the deck and verified the load receipt identified `mlx-vlm` and `lfm3-kv800`. The chat endpoint prefilled 989 tokens and returned the requested `COBALT 7319`.
- The packed KV800 shader agreed with dense reconstruction of the **same packed cache** to within 0.00391 absolute output error across the tested block transitions. The model-level KL comparison above is against the **uncompressed model**.
- The focused cache and Torch suite passed 20 tests on the staged checkout. The compiled notes passed the deterministic build check. The broader notes suite in the shared worktree still reports 57 failures outside the edited KV notes.
- The two-model **1.15×** decode target at 4K and beyond remains open. The LFM3 base run failed the alignment gate, so KV800 stays selectable for capacity. Its recovery LoRA was not validated on the Mac. The compressed formats did not qualify for automatic selection in these runs. The probe is available on demand and does not yet run as an automatic background tuner.
