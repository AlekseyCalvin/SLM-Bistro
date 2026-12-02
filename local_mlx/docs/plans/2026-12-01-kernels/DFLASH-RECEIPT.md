# DFlash on MLX

Automatic speculation resolves registered MLX checkpoints to DFlash through the existing ladder. The load journal names the draft, and the reply stat line reports accepted proposals, total proposals and decode tok/s. The draft starts working when its Hub snapshot is ready. A turn can use the next available method while the draft downloads or after a measured loss in that workload. The verdict key includes Apple chip, physical RAM, MLX, MLX-LM and DFlash versions, checkpoint and revision, weight precision, task, prompt and output length classes, greedy or sampled mode, and cache format.

## Implementation choices

- DFlash MLX 0.1.10 supplies the registry, target feature capture, draft model and GDN tape kernels. Bistro uses its sampler, processors and selected KV cache around those operations. Calling the upstream generator directly would route its sampled requests through target-only decode and use upstream cache formats. The editable development install points to `dflash-mlx/` and the packaged source is pinned to upstream commit `60803233af4589e18588b9bacbb03880801c828a`. [Upstream source and benchmarks](https://github.com/bstnxbt/dflash-mlx)
- Each accepted proposal is checked against the target conditioned on the accepted prefix. Sampled verification uses the target sampler’s distribution and the recorded draft distribution. The rejection correction draws from the positive part of `p − q`. The one-pass verifier batches the stateless case and evaluates history-dependent processors in generation order. [Speculative decoding](https://arxiv.org/abs/2211.17192) · [DFlash](https://arxiv.org/abs/2602.06036)
- Full reruns of GDN layers would reprocess accepted tokens after each rejection. MTP and DFlash instead replay the recorded innovations into the prior recurrent state, with the same Q/K normalization as the installed MLX-LM trunk. Attention keeps Bistro’s ordinary rollback handles. The verifier stops blocks at delayed cache conversion and before a live disk spill. These boundaries keep an uncommitted token out of a converted cache or spilled page.

## Correctness checks

- A 12,000-draw sampled fixture measured a maximum emitted-frequency error of 0.0044, versus 0.0047 for direct sampling. Acceptance was 0.6259 versus 0.6200 from `sum(min(p, q))`. This checks the rejection rule against its specified probability law.
- On an Apple M3 with 16 GiB, MLX 0.32.4 and MLX-LM 0.32.2, both MTP and DFlash produced the same 64 greedy tokens as plain MLX-LM on a four-layer Qwen3.5 GDN/attention trunk with synthetic weights. MTP rejected 48 proposals and DFlash rejected 183. For a four-position verification, retaining 1, 2 and 4 positions matched the convolution state, recurrent state and next logits of runs that fed only the retained positions, within float32 tolerances (`atol=1e-6`, `rtol=1e-5`). The separate MTP Metal suite matched 256 greedy tokens on its attention fixture and exercised the load of a Qwen3.5 MTP fixture. A trained hybrid checkpoint remains to be checked.

## Verification in the app

On the same Mac and runtime, the real lean server on port 7888 used a copy of the saved preferences and the existing model library. In Playwright, I opened Setup, checked Automatic, and clicked Load for `mlx-community/Qwen3-4B-4bit`. The timeline recorded “Loaded DFlash draft z-lab/Qwen3-4B-DFlash-b16” and the load receipt reported the draft as loaded. I sent a new talk message through the composer at temperature 0.6, top-p 0.95 and top-k 20. The reply explained a refracting telescope and calculated 40× magnification from a 1000 mm objective and a 25 mm eyepiece.

The composer showed **147 tok · 32.9 tok/s · DFlash accepted 94/279 drafted**. The request had 76 prompt tokens, full KV, and 14,336 tokens of resident cache budget. A first pass showed 0/0 drafted because the existence of a spill limit had been disabling batched verification before any pages spilled. The updated verifier permits blocks up to the spill boundary. The test unloaded the target afterward and reused the existing weights and draft.

## Locked Qwen3-4B comparison

Apple M3 with 16 GiB, macOS 26.2, MLX 0.32.4, MLX-LM 0.32.2 and DFlash MLX 0.1.10. The target was `mlx-community/Qwen3-4B-4bit`, stored affine 4-bit group 64, revision `4dcb3d101c2a062e5c1d4bb173588c54ea6c4d25`. The draft was `z-lab/Qwen3-4B-DFlash-b16`, revision `b74e3a329c4d963783143b1e970d95b002be72bd`.

`tests/gpu/mlx_dflash.py` took `p1_matrix.lock`, loaded both checkpoints once and used a 62-token chat-template math prompt. Each arm generated 1,024 tokens with full KV. I alternated plain → DFlash and DFlash → plain, with MLX-LM `generate_step` as the baseline. Decode rate excludes time to the first token. The sampled pairs used Qwen’s temperature 0.6, top-p 0.95 and top-k 20, with seed 42 reset per arm. Sampled outputs can take different paths under the same sampling law. [Qwen3-4B generation configuration](https://huggingface.co/Qwen/Qwen3-4B/blob/main/generation_config.json)

| Sampling | Plain tok/s, pairs 1 / 2 | DFlash tok/s, pairs 1 / 2 | Median plain → DFlash | Gain |
|---|---:|---:|---:|---:|
| Greedy | 14.568 / 13.854 | 18.079 / 15.391 | 14.21 → 16.74 | 1.18× |
| Temperature 0.6 | 16.940 / 15.665 | 16.679 / 16.221 | 16.30 → 16.45 | 1.01× |

Greedy DFlash accepted 1,389 of 3,356 proposals across both arms. Sampled DFlash accepted 691 of 1,696 in each arm. The final rates missed the brief’s 2.5× greedy and 2× sampled targets. The earlier implementation measured 1.07× greedy and 0.80× sampled in two pairs on the same prompt. Rates varied between rounds, so the receipt keeps each pair and uses only the final implementation to record the verdict.

The two full-cache verdicts were saved to Bistro’s `spec-verdicts.json` for short-prompt, extended chat on this chip, memory, runtime and checkpoint revision. Neither scope saw two paired losses, so both keep DFlash as a candidate. The recorded turn-level rate is the latest pair. The table gives medians over both pairs. The scoped fallback test checks that two losses move only the measured workload to the next available method.

The full-cache comparison matched all 256 greedy tokens in the dedicated parity check, with the first difference at zero-based index 272 in both 1,024-token pairs. With affine 4-bit KV, group 64 and conversion at position 70, DFlash still accepted 155 of 397 proposals in the 256-token check. The first token difference was at index 49. Exact token identity on this compressed setup and beyond 256 tokens on this prompt remains open.

A same-prefix logit comparison located the difference within a four-position verify block in each case. With full KV, the plain top-two log-probability gap was 0.25 nats and the verify row tied those two tokens. Forward KL from the plain row to the verify row was 0.00747. With affine 4-bit KV, the plain gap was 1.25 nats and the verify row favored the other token by 0.50 nats. Forward KL was 0.33242. The compressed discrepancy is larger than a rounded tie. This comparison identifies the affected rows. It leaves the source of the compressed-state drift open.

## Checks

- `python -m unittest tests.test_mlx_dflash tests.test_spec_auto tests.test_spec_flags tests.test_mlx_dory_selfspec` from `local_mlx/` covers the ladder, scoped fallback, resident-page boundary and sampler law.
- `tests/gpu/mlx_dflash.py --hybrid-only` and `tests/gpu/mlx_fast_mtp.py` exercised Metal under the shared GPU lock.
- `packaging/build_notes.py` reported `PASS 1128 notes; deterministic JSON built`. Each commit was checked for credential patterns and imported `bistro_local` and `bistro_local.lean.server` from a detached worktree with `PYTHONPATH=.:..`.
