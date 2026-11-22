# ATHANOR backend verification

R9be keeps Claude's R9 module and child-job design. The tests cover the rule language, checkpoint layouts, all nine operations, stored-byte manifests, all installed MergeKit method configurations, permissions and job cleanup. Live evidence is separate from the unit fixtures.

Run from `/Users/SOON/Free_SLM_Bistro`:

```sh
PYTHONPATH=local_mlx local_mlx/.venv/bin/python -B -m unittest discover -s local_mlx/tests/athanor -p 'test_*.py' -q
PYTHONPATH=local_mlx local_mlx/.venv/bin/python -B local_mlx/tests/athanor/replay.py
```

On macOS the complete unit suite also needs process-tree access outside the sandbox for its descendant STOP cases. The replay command needs Metal and visible Chromium outside the sandbox. It acquires `/tmp/bistro-gpu.lock`, uses port 7873 (override with `R9BE_PORT`), and refuses existing scratch roots. Cached `HuggingFaceTB/SmolLM2-135M` files are linked from the owner's Hub cache; offline mode prevents downloads. Only `/Volumes/soonRICO/bistro_local/_test/r9be` and `/tmp/bistro-r9be-settings` hold temporary runtime state. Processes and temporary model outputs are removed in `finally`; source hashes are checked afterwards. Other packages' ports and the owner's app on 7862 are left alone.

`page.cjs` uses the existing controls to start an edit and a MergeKit SLERP merge. It compares actual greedy completions and waits for the page's terminal state. Initial model rows currently share a missing row key; the test uses the ordinary Remove/Add controls to create distinct rows, then supplies an explicit base. This frontend defect belongs to R9ui. `launch.py` installs R8's route bootstrap only in this private test host.

`verify_artifacts.py` checks all cached-model tensors against the merge, verifies the edit manifest hashes and library registration, and saves/reloads a tiny random Qwen2 for every operation. It then runs the agent loop on actual SmolLM2 answers with three scripted replies. The provider function raises if called. Scores are predetermined fixtures; they test selection and feedback, rather than model quality.

`mcp_replay.py` calls all eight named ops through real MCP stdio, starts and observes another edit, checks the MergeKit plan, verifies that an Operate connection cannot start an agent loop, and calls the operator CLI. The synthetic unit loop additionally includes a failed attempt, checking that its score cannot overwrite an earlier candidate.

Receipts:

- `unit.log`: complete unittest output; `red.log`: original failing regressions.
- `live.log`: real page, model, MergeKit, scripted-loop, MCP and cleanup output.
- `page.json`, `edit.png`, `merge.png`: HTTP events and inspected page captures.
- `artifacts.json`: tensor accounting, nine tiny-model forwards and actual scripted-loop feedback.
- `mcp.json`: real stdio tool and permission results.
- `source.json`: cached input hashes and the unchanged-source result.
- `final.json`: source hashes, versions, test counts and cleanup checks.

Configuration tests use the installed MergeKit registry and its input contracts. Their gradients and tokenizer settings follow [Arcee's configuration documentation](https://github.com/arcee-ai/mergekit#merge-configuration). All installed methods are validated as configurations; only SLERP is exercised as a full cached-model merge. A finite forward after an edit establishes executability, not behavioral improvement. `inject` solves a least-squares value-bias correction; grouped-query attention can leave a residual because its value space is narrower than the residual stream.

No paid model call, remote machine allocation, Hub upload, dependency install, Space deployment or desktop rebuild belongs to this replay. Linux and Windows hardware behavior is unmeasured.
