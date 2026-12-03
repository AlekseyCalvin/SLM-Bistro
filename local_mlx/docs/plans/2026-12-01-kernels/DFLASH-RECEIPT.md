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

## Reference parity

The four arms used the same M3, runtime versions, snapshot revisions, 62-token prompt, full KV and 1,024 greedy tokens with EOS disabled. Each decode rate excludes model load and time to first token. `tests/gpu/mlx_dflash_reference.py` invokes stock `mlx_lm.stream_generate`, `stream_dflash_generate` from the editable `dflash-mlx/` checkout, and Bistro’s actual decode job with speculation off or the attached DFlash draft. Each arm starts with an empty target cache. The benchmark reads cached checkpoints and leaves the automatic-selection verdict file alone.

| Arm | Decode tok/s, forward / reverse | Accepted / proposed, forward / reverse | Tokens per verify, forward / reverse | Block cap and most-used width | Peak MLX GiB |
|---|---:|---:|---:|---|---:|
| Stock MLX-LM | 35.25 / 16.91 | — | — | — | 2.38 |
| Upstream DFlash | 37.52 / 16.21 | 695/1,694 / 677/1,544 | 3.11 / 2.95 | 16, mostly 4 | 3.45 |
| Bistro plain | 8.53 / 15.75 | — | — | — | 2.38 |
| Bistro DFlash | 13.24 / 16.70 | 677/1,543 / 695/1,663 | 2.96 / 3.12 | 16, mostly 4 | 3.40 |

These initial runs had no cooldown. Stock and upstream themselves fell to less than half their first-pass rates as the order reversed. The first set had 4,835 MiB of system swap used at its start. Sampled endpoints declined to 4,507 MiB by the end of the reverse set. `ps` showed idle peer Bistro servers, and this experiment held the shared GPU lock. `powermetrics` required administrator access. The repeat records aggregate Metal utilization and the last submitter through IORegistry, and samples system swap every two seconds during decode.

The four-arm repeat allowed 45 seconds before the set and between arms, and restored MLX’s default allocator pool before each arm so the reference runtime did not inherit Bistro’s limit. IORegistry reported 0% GPU utilization at the start. Bistro plain used its usual wiring-off and 512 MiB pool settings.

| Arm | Decode tok/s | Accepted / proposed | Tokens per verify | Block cap and most-used width | Peak MLX GiB | Peak system swap MiB |
|---|---:|---:|---:|---|---:|---:|
| Stock MLX-LM | 30.77 | — | — | — | 2.38 | 4,467 |
| Upstream DFlash | 38.80 | 677/1,544 | 2.95 | 16, mostly 4 | 3.40 | 4,612 |
| Bistro plain | 32.89 | — | — | — | 2.38 | 4,612 |
| Bistro DFlash | 37.52 | 677/1,543 | 2.96 | 16, mostly 4 | 3.40 | 4,612 |

Bistro plain was 6.9% faster than stock in this set, and the bridge was 3.3% slower than upstream with the same number of accepted tokens. The speedup against each runtime’s own plain arm was 1.14× for Bistro and 1.26× upstream. The large initial gap depended on run conditions. GPU temperature and clocks were unavailable, so the measurements do not identify the specific system cause.

The 384-token isolation used one loaded target. Bistro plain ran at 19.25, 18.88 and 18.98 tok/s with wiring off, model-sized and recommended, respectively, at a 512 MiB pool limit. With wiring off and MLX’s default pool, it ran at 19.21 tok/s. Bare `generate_step` ran at 19.52 and 19.93 with the default and 512 MiB pools. The reverse-set slowdown also affected the reference runtime. These measurements give no basis for raising Bistro’s default wiring or buffer limits. [MLX Metal allocator](https://github.com/ml-explore/mlx/blob/v0.32.4/mlx/backend/metal/allocator.cpp)

### Draft accounting and verify width

In the initial two sets, each DFlash runtime accepted **1,372** tokens out of 2,048 emitted, or **67.0%** on upstream’s denominator. Bistro accepted **42.8%** of the proposals it made and upstream accepted **42.4%**. The README’s **86.43%** uses the emitted-token denominator on Qwen3.5-4B, a different checkpoint on a 64 GB M5 Max. [Upstream benchmark protocol and results](https://github.com/z-lab/dflash-mlx-fork#benchmarks)

Both runtimes use a 16-position block at full width. The first position is the target-selected anchor, leaving up to 15 draft proposals. When the adaptive policy chooses a four-position block, both proposal and verify widths shrink to four positions. Upstream verified 4 positions in 269/329 and 303/347 cycles. Bistro did so in 303/346 and 271/328 cycles. Bistro’s runtime stats now carry the checkpoint block cap and the histogram of positions actually verified. The reference harness checks proposal counts against that histogram. This makes both denominators and the width observable from the real decode job.

The bridge captures the same registered target layers, applies the draft’s feature projection and commits only the accepted target prefix into the next context. It materializes prompt chunks into the draft cache as they arrive. Upstream retains the projected prompt features and feeds them into its first draft call. Qwen3-4B has 36 target layers, so upstream’s verify-linear route was unavailable on this pair. Upstream’s copy-based drafter proposed 18 tokens in each initial run. Bistro’s accepted-token sum still matched upstream across the two runs.

Changing the post-verify cache barrier to asynchronous evaluation measured 19.15 versus 19.58 tok/s with wiring off and 17.25 versus 18.29 with model-sized wiring, at 768 tokens. The asynchronous variant chose different widths in one pair and the full outputs diverged. The synchronous commit was faster in both pairs.

At 768 tokens with model-sized wiring, fixed verify widths 4, 8 and 16 decoded at 15.57, 17.34 and 15.17 tok/s. Adaptive width decoded at 18.29 tok/s. Forcing width 16 increased the accepted-token count from 500 to 571 and reduced throughput in this run.

### Correctness on the reference checkpoints

The dedicated full-KV comparison matched all 256 greedy tokens through Bistro’s decode job. The three 1,024-token four-arm sets matched stock to Bistro plain throughout. Both DFlash paths first differed from plain at zero-based index 272, the rounded tie described above. The affine 4-bit KV mismatch recorded above remains open.

`tests/gpu/mlx_dflash.py --sample-law` uses the real target and draft to capture the first row of a verify block with nontrivial proposal overlap. It compares 4,000 draws from Bistro’s batched rejection path with 4,000 direct draws from the same target distribution, following the section 4b check in `tests/gpu/mlx_fast_mtp.py`. Both cases use top-p 0.95 and top-k 20. TV is total variation distance.

| Temperature | Rejection output TV | Direct draw TV | Observed acceptance | Expected acceptance | Batched vs serial target TV |
|---|---:|---:|---:|---:|---:|
| 0.6 | 0.0027 | 0.0010 | 0.2423 | 0.2383 | 0.0000 |
| 1.0 | 0.0003 | 0.0131 | 0.6435 | 0.6456 | 0.0519 |

The draws follow the batched verifier’s target law at both temperatures. The last column replays the same prefix one token at a time and then applies the same sampling filters. The temperature-1.0 case shows a difference between those two target rows. The locked hybrid test also matched 64 greedy tokens and confirmed that the new histogram accounts for every verified block and proposal.

## Checks

- `python -m unittest tests.test_mlx_dflash tests.test_spec_auto tests.test_spec_flags tests.test_mlx_dory_selfspec` from `local_mlx/` covers the ladder, scoped fallback, resident-page boundary and sampler law.
- `tests/gpu/mlx_dflash.py --hybrid-only` and `tests/gpu/mlx_fast_mtp.py` exercised Metal under the shared GPU lock.
- `packaging/build_notes.py` reported `PASS 1128 notes; deterministic JSON built`. Each commit was checked for credential patterns and imported `bistro_local` and `bistro_local.lean.server` from a detached worktree with `PYTHONPATH=.:..`.

## Correctness follow-up (Codex, 2026-12-02)

Same cached 62-token Qwen3-4B math workload and revisions as the locked comparison above. Hardware and runtime were Apple M3, 16 GiB, MLX 0.32.4, MLX-LM 0.32.2 and DFlash MLX 0.1.10.

### Affine 4-bit KV

The original check reproduced its first mismatch at generated token 49. The verifier was already quantizing both the cached prefix and the newly appended K/V before attention once the packed cache converted. Quantization groups are on the head dimension. With identical projected input rows, batched append and trim retain the same codes, scales and biases as serial append. The delayed packed-cache path lands at position 70 in a width-one call, so position 69 is the first input to read the new representation. Legacy MLX-LM conversion happens after the forward that reaches the threshold. Its block cap allows that final full-precision row and calls the stock converter on the retained cache. The append/trim fixture preserved the serial storage state at both boundaries.

The stock block changes the arithmetic that produces the next layer's K/V. The small causal SDPA dispatch and quantized weight projections can both round differently when the token axis is wider. Once those differences change the affine encoding of a retained row, the difference lives in the cache for later blocks. Keeping serial-shaped attention alone moved the first mismatch to 101. Keeping single-row quantized projections alone also moved it to 101. Both together reached 256/256 with drafts still accepted.

For stock Qwen3 with the resident, unwindowed packed affine K4/V4 cache, Bistro keeps one target layer traversal and batch-encodes its K/V writes. It gives each attention row the same causal prefix length as serial decode and groups the stock quantized vector matmuls in MLX's batch dimension, including the tied output projection when present. This route covers pre-conversion decode as well, so an early block cannot seed a different cache before conversion. Prefill uses the same shapes as plain. The decode-shape route is scoped to the target verify call. A CPU regression checks the conversion and packed append/rollback bytes for identical input K/V.

The locked generation check matched 256/256 greedy tokens under both full KV and affine K4/V4. The corrected affine run accepted 152 of 452 proposals across 103 verifies, or 1.48 accepted and 2.48 emitted tokens per verify. Bistro's actual decode job gave the same 256/256 result and acceptance counts for the affine cache. In a 16-position teacher-forced block starting at offset 70, stock batch verify changed the retained packed state in all 36 layers after keeping three rows. Its raw maximum logit delta was 2.6875 and worst-row KL was 0.22711. The corrected path matched all retained codes, scales and biases and all 16 raw logit rows exactly.

The affine route prioritizes matching serial arithmetic. Decode-shape vector matmuls forgo the stock verifier's small-batch matrix tiling. The contended decode-job run was slower than plain, and standalone timing of the corrected affine route remains open. These results cover the stock Qwen3 resident affine K4/V4 path. They do not validate different target implementations, cached representations or a wrapped sliding window.

The upstream DFlash Qwen adapter supports optional stock MLX-LM 8-bit group-64 target KV and uses its quantized SDPA route for ordinary block verify. Upstream tree verify and its target attention window exclude that mode. MLX-LM uses packed K/V directly in the score and value matmuls and trims its logical offset. Bistro's affine cache returns dequantized rows to ordinary attention. MTPLX can read compressed pages directly through its Q4 packed or Q8 paged kernels, and latches its request-level numerics route. Those paths informed the comparison. Switching Bistro's verifier alone to either of them would change what it reads relative to Bistro plain.

### Temperature 1.0 sampled law

The original filter-separated probe now reports raw-logit alignment and support membership as well as TV. Both rows had the same filter support at both temperatures. The temperature-1.0 row was the first row of a 16-position block after 66 prefix tokens. The temperature-0.6 row used width 4 after 83 prefix tokens.

| Temperature | Raw forward KL | Raw max absolute logit delta | TV before filters | TV after top-p 0.95 and top-k 20 |
|---|---:|---:|---:|---:|
| 0.6 | 1.35e-10 | 0.203125 | <1e-15 | 0 |
| 1.0 | 0.0065953 | 0.28125 | 0.0518743 | 0.0518799 |

At 1.0, top-p alone and renormalization on the shared filtered support both gave TV 0.0518799. The TV comes from changing probability mass among the same tokens. The measured row passes the tuner's mean KL ≤ 0.08 and worst-row KL ≤ 0.12. The original 4,000-draw rejection-law results reproduced.

Replaying the same serial prefix and feeding the same 16 inputs isolated dispatch from prefix differences. The stock block had KL 0.0065950 and max delta 0.3125. Changing attention alone gave KL 0.0065951 and max delta 0.28125. Changing projections alone gave KL 0.0065974 and max delta 0.3125. All three had the same filtered TV of 0.0518799. Changing both gave identical first-row logits and zero TV with the original inputs, RoPE positions and causal prefix extents. Qwen's stock attention applies RoPE at the layer cache's starting offset and adds the row position. MLX Metal sends Qwen3's width-16 affine-weight projections through quantized matrix dispatch and sends its one-token projections through vector dispatch. Stock SDPA uses full attention for width 16 and vector attention for width 1.

The full-KV sampler keeps its existing target row and filters. The measured disagreement is admitted under the requested alignment criterion, and recomputing the filters alone would leave it in place. Exact serial-equivalent sampling on the general full-KV path remains open. The sampled rejection algorithm still targets the probabilities computed from its verifier row.

### Sampled speed and saved verdict

The earlier 16.30 → 16.45 tok/s (1.01×) was the reported median over two pairs. The actual old app row retains the most recent pair, 15.665 → 16.221 tok/s (1.0355×), accepting 691 of 1,696 proposals. The owner settings still report that row.

The first locked 1,024-token attempt at temperature 0.6, top-p 0.95 and top-k 20 was interrupted before it could save a verdict. IOAccelerator repeatedly showed work from Chrome for Testing while the benchmark was active. The retry acquired the lock and cooled for 45 seconds, then failed to establish an idle start. Samples during the wait showed 29–49% device utilization, with Chrome for Testing, Claude Helper and WindowServer among the recent submitters. The hardware check observed 6,625.5 MiB of used swap after the retry. An uncontended three-pair result, synchronized 1,024-token stage timings and a new saved verdict remain open.

The driver can run just the three alternating sampled pairs, cool before each arm, check Metal occupancy, log swap and reject contaminated arms before saving the workload verdict through `observe_dflash`. It reports draft acceptance per proposal and per verify, emitted tokens per verify, and rounds with a first rejection. The optional synchronized profile separately measures proposal, target verify and rejection work. A short smoke run exercised those timers without writing a verdict.

The upstream README reports 53.80 → 182.87 tok/s (3.40×) for 1,024-token greedy Qwen3.5-4B on M5 Max with MLX 0.31.1. Its 86.43% draft share uses emitted tokens as the denominator. A comparison for this sampled Qwen3-4B workload needs both its accepted-per-proposal figure and its accepted-per-emitted figure, plus the cooled rates. The hardware, model family and sampling differ.

### Follow-up checks

- The four requested unit modules passed 43 tests. The locked hybrid test matched all 64 greedy tokens and exercised GDN rollback.
- The stock Qwen3 affine-KV decode job and the dedicated locked checkpoint test both exercised rejected and accepted draft tokens. The full-KV 256-token regression still passed.
- The runtime commit and the harness/receipt commit were checked for credential patterns and imported from detached worktrees.
