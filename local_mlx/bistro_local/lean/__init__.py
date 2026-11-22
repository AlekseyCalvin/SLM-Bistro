"""The lean interface host: a standard-library HTTP server for the desktop frontend in `bistro_local/web`.

No Gradio, Torch, MLX or Transformers load here. Light handlers (advisor rules, selection, courses, recipes,
storage, account) use Bistro's registry in this process. Other handlers use the on-demand execution worker
(`ui_host --worker`) with the registry's input/output codecs, session state and generator execution.
"""
