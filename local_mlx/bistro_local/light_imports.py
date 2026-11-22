"""Keep Torch out of a text-only MLX session until a Torch operation is requested."""
from __future__ import annotations
import importlib
import os
import sys

_ORIGINAL = None


def activate():
    global _ORIGINAL
    if _ORIGINAL is not None:return
    if 'torch' in sys.modules:raise RuntimeError('Torch was already imported')
    os.environ['BISTRO_LAZY_TORCHVISION']='1'
    import transformers.utils as public
    import transformers.utils.import_utils as private
    _ORIGINAL=(public.is_torch_available,private.is_torch_available,
               public.is_torchvision_available,private.is_torchvision_available)
    public.is_torch_available=private.is_torch_available=lambda:False
    public.is_torchvision_available=private.is_torchvision_available=lambda:False


def promote():
    """Restore framework discovery before the existing full handler graph starts."""
    global _ORIGINAL
    if _ORIGINAL is None:return
    import transformers.utils as public
    import transformers.utils.import_utils as private
    public.is_torch_available,private.is_torch_available,public.is_torchvision_available,private.is_torchvision_available=_ORIGINAL
    _ORIGINAL=None
    import bistro
    bistro.prepare_torchvision()
    # Transformers builds conditional lazy namespaces at import time. Rebuild
    # those namespaces without replacing already-created tokenizer instances.
    names=[name for name,module in list(sys.modules.items()) if name.startswith('transformers.') and type(module).__name__=='_LazyModule']
    for name in sorted(names,key=lambda value:value.count('.')):
        module=sys.modules.get(name)
        if module is None:continue
        parent,_,child=name.rpartition('.')
        try:
            fresh=importlib.reload(module)
            if parent in sys.modules:setattr(sys.modules[parent],child,fresh)
        except (ImportError,ModuleNotFoundError,AttributeError):pass
