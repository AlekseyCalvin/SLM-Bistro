"""Local owner policy: custom checkpoint code is always allowed. Never installed by the Space."""
from __future__ import annotations

import sys
from contextlib import contextmanager
from contextvars import ContextVar

_BUILTIN = ContextVar("bistro_builtin_config",default=False)


@contextmanager
def registered_fallback():
    token = _BUILTIN.set(True)
    try:yield
    finally:_BUILTIN.reset(token)


def install():
    """Cover Transformers' indirect config/tokenizer/processor calls, including already imported aliases.

    Indirect third-party defaults are covered too; the page's former permission switch cannot trigger a prompt.

    """
    from transformers import dynamic_module_utils as dynamic
    from .progress import install_transformers
    install_transformers()
    original = dynamic.resolve_trust_remote_code
    if getattr(original, '_bistro_always', False):
        return

    from bistro import arch_bridge
    arch_bridge.BUILTIN_CONFIG_CONTEXT = registered_fallback

    def allowed(*args, **kwargs):
        return not _BUILTIN.get()
    allowed._bistro_always = True
    for name, module in list(sys.modules.items()):
        if name.startswith('transformers') and getattr(module, 'resolve_trust_remote_code', None) is original:
            module.resolve_trust_remote_code = allowed
