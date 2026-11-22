# One Python environment

The local page, callback worker, training children and multimedia worker use the same Python environment. Separate processes retain cancellation, model ownership and Metal thread affinity. They share installed libraries. Gradio and gradio-client are absent from the local requirements; the Space keeps its own requirements and builders.

`lean/registry.py` declares controls and events, exports the existing page schema and executes callbacks with session state and media conversion. Shared Space builders resolve their historical imports to a local compatibility vocabulary. No Gradio distribution code is loaded. Math assets ship in `lean/vendor/`.

For development, install into `local_mlx/.venv`. The old `native_overlay.py` command now prints or applies the single-environment migration. It never creates `.native`. `native.python()` always selects the application's interpreter. Saved secondary-interpreter paths no longer select a different dependency stack.

```sh
local_mlx/.venv/bin/python -B local_mlx/packaging/native_overlay.py --base local_mlx/.venv
local_mlx/.venv/bin/slm-bistro layers --work /path/to/inactive-build --lock-only --no-activate
```

`slm-bistro layers` routes to `bistro_local.lean.build_runtime`. The generated specification has one `app-ui` application layer over the common compute layer. An `app-native` directory alias in an export supports earlier Swift launchers; both names refer to the same application files. `runtime_updates.py` verifies this application and its multimedia worker before atomically selecting it. Installation and source staging stay outside signed resources.

The locks in `requirements/` were regenerated for one application. New builds generate their own locks in their working folder. The prototype remains macOS-specific; cross-platform browser operation and the remaining operating-system work are assessed in [PORTABILITY.md](../docs/PORTABILITY.md). R1 does not rebuild or sign the desktop app.
