# R1 implementation plan

Goal: build and execute the local page from Bistro's own control and event registry in one Python environment.

1. Add `lean/registry.py`: component definitions, layout tree, events, request context, input/output codecs and session execution. Keep the existing exported schema. Bridge shared Space builders through a local import alias; never load the Gradio distribution or change the Space files.
2. Switch `app_backend.py`, `ui_host.py`, `lean/gr_stub.py` and local `ui/` builders to the registry. Compare component/action inventories with the current snapshot. Exercise state, generators, async callbacks, files, images and event data.
3. Clone `.venv` to a scratch runtime. Remove Gradio there, resolve the current multimedia dependencies into it, and run the real host on 7880. Verify each module through the page, then run small-model workflows while holding `/tmp/bistro-gpu.lock`.
4. Update project requirements, worker interpreter selection and packaging/update validation to one environment. Measure logical and allocated sizes. Promote the verified dependency differences to `.venv` after checking live processes.
5. Write `docs/PORTABILITY.md`, run regression checks and prose checks, and append reproducible commands, results, limits and cross-owner handoffs under `Status · R1` in the round-2 contract.

Evidence lives in `lean/r1_evidence/`; transient runtime/model data uses the required test root and internal scratch. No desktop rebuild or Space deployment belongs to R1.
