"""Portable symmetric INT4 codes for the local KleidiAI W4A8 kernel, without retaining a weight copy in RAM."""
from __future__ import annotations
import torch
from . import cpu_quant as Q,progress as P


def recover(module):
    """Identity rows read dequantized weights from the kernel in bounded column groups.

    Every original group has an extremum at ±7. Its bf16 scale and signed nibbles
    are recovered, then a repack must reproduce the original kernel's outputs exactly.
    """
    N,K,G=module.out_features,module.in_features,module.group
    codes=torch.empty((N,K//2),dtype=torch.uint8);scales=torch.empty((N,K//G),dtype=torch.bfloat16)
    for c in range(0,K,128):
        width=min(128,K-c)
        rows=torch.zeros((width,K));rows[:,c:c+width]=torch.eye(width)
        weight=module._mm(rows).T.contiguous().reshape(N,-1,G)
        scale=(weight.abs().amax(-1).clamp_min(1e-12)/7).to(torch.bfloat16)
        values=(weight/scale.float().unsqueeze(-1)).round().clamp(-8,7).add(8).to(torch.uint8).reshape(N,width)
        codes[:,c//2:(c+width)//2]=values[:,::2] | (values[:,1::2]<<4)
        scales[:,c//G:(c+width)//G]=scale
        P.update(phase='Exporting portable dynamic INT4',completed=c+width,total=K,unit='columns')
    packed=torch._dyn_quant_pack_4bit_weight(codes,scales,None,G,K,N)
    rng=torch.Generator().manual_seed(271828)
    for count in (1,4):
        x=torch.randn((count,K),generator=rng)
        a=module._mm(x);b=torch._dyn_quant_matmul_4bit(x,packed,G,K,N)
        if not torch.equal(a,b):raise ValueError('Dynamic INT4 portability verification failed; original checkpoint retained')
    return codes,scales


def restore(meta,tensors,name,bias):
    obj=Q.Int4DynamicLinear.__new__(Q.Int4DynamicLinear)
    K,N,G=meta['in_features'],meta['out_features'],meta['group']
    Q.CK._QLinear.__init__(obj,K,N,bias,torch.float32);obj.group=G
    codes=tensors.pop(name+'.qcodes');scales=tensors.pop(name+'.group_scales').to(torch.bfloat16)
    obj.register_buffer('qweight',torch._dyn_quant_pack_4bit_weight(codes,scales,None,G,K,N))
    return obj


def install():
    from bistro import prequant
    prequant.MODULE_LOADERS['bistro_w4a8']=restore


def append(model,out):
    from safetensors.torch import load_file,save_file
    import json
    from pathlib import Path
    out=Path(out);file=out/'model.safetensors';meta_file=out/'bistro_quant.json'
    modules=[(n,m) for n,m in model.named_modules() if isinstance(m,Q.Int4DynamicLinear)]
    if not modules:return
    tensors=load_file(str(file));meta=json.loads(meta_file.read_text())
    for name,module in modules:
        tensors.pop(name+'.qweight',None)
        codes,scale=recover(module)
        tensors[name+'.qcodes']=codes;tensors[name+'.group_scales']=scale
        if module.bias is not None:tensors[name+'.bias']=module.bias.detach().float().contiguous()
        meta['modules'][name]={'kind':'bistro_w4a8','in_features':module.in_features,'out_features':module.out_features,'group':module.group}
    save_file(tensors,str(file),metadata={'format':'pt','bistro_quant':meta['scheme']})
    meta_file.write_text(json.dumps(meta,indent=2))
