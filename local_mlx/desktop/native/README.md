# Native interface migration

This is an experimental AppKit client. The default desktop launcher still uses the existing interface because the native client has not passed visual and functional parity checks.

Build with `local_mlx/desktop/native/build.sh`. The result is `local_mlx/desktop/native/build/SLM Bistro Native.app`. The build uses the existing Python environment and exports the current canonical control tree. The native executable starts independently of Python and WebKit. Python operations start on demand through the existing validated handler API. The small monitor collector runs while its window is open.

The export contains all 1,518 component records and 462 handler records. Native controls cover ordinary inputs, lazy accordions, module navigation, virtualized tables/chat, native file panels, callbacks, generators, mirrored backend state and chained events. Retaining a schema record does not prove its complete behavior or appearance.

Measured evidence is in `../../bench/results/native-ui-2026-11-06/`. A local random GPT-2 fixture passed selection, CPU load, submit, streamed generation and unload. Stop interrupted a 512-token request after 110 forward passes. No model was downloaded. API tests also verify table-selection event coordinates and stateful generators. The compact existing monitor has a separate browser layout/hover check.

Admission gates remain open:

- Preserve the exact layout, graphics, all animation timing and typography. CoreSVG drops custom text on this SDK; the native title is drawn using the same fonts and source baselines.
- Complete rich HTML/Markdown/math rendering, media playback/gallery presentation, chart interactions, tuning-advisor behavior and dynamic controls. Some HTML currently appears as plain text.
- Exercise actual training, SAE, manifolds, NLA, courses, authentication, MCP and serving from the native controls, including their chained updates and cancellation.
- Keep the interface within the requested RAM ceiling during startup, navigation and return from operations. Settled idle is much smaller than WebKit; transient peaks and higher tab-cycling figures still fail the strict all-times target.
- Verify cold startup and interface latency. Reusing operation handlers alone does not establish a speed improvement.

The native client is not a release replacement. No hosted Space was changed. Existing runtime dependencies, models, data and the complete working frontend are retained.
