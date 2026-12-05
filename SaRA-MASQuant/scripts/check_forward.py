"""Check mixed-prefill and text-decode rounding against the released BF16 operator."""
import json
import sys
from pathlib import Path

import torch
from safetensors import safe_open
from torch import nn

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from sara.common import MODEL, NAMES, atomic_json, seed_all
from sara.core import FrozenLinear, Tokens, fixed_rank
from sara.fast_aq import verify
from sara.reference import ReferenceLinear


@torch.inference_mode()
def main():
    seed_all(2)
    config=json.loads((MODEL/"model.safetensors.index.json").read_text())["weight_map"]
    fit=ROOT/".cache/fits/upstream-w4a8-g0"
    trained=torch.load(fit/"layer-00.pt",map_location="cpu",weights_only=True)
    tokens=Tokens()
    result=dict(hardware=torch.cuda.get_device_name(),torch=str(torch.__version__),calibration="upstream-w4a8-g0",
                original_block=0,inputs="seeded BF16 mixed and text-only operator stress inputs",
                activation_elements_checked=verify(),comparisons=[])
    for name in NAMES:
        prefix="model.layers.0."+name
        def tensor(suffix):
            key=prefix+suffix
            if key not in config:
                return None
            with safe_open(MODEL/config[key],framework="pt",device="cpu") as f:
                return f.get_tensor(key).to("cuda",torch.bfloat16)
        w,b=tensor(".weight"),tensor(".bias")
        lin=nn.Linear(w.shape[1],w.shape[0],bias=b is not None,device="meta",dtype=w.dtype)
        lin.weight=nn.Parameter(w,requires_grad=False)
        if b is not None:
            lin.bias=nn.Parameter(b,requires_grad=False)
        scales=trained["scales"][name]
        rec=trained["candidates"].get(name)
        rank=fixed_rank(rec,.02,32) if rec else 0
        args=(lin,scales["st"],scales["sv"],tokens,8,rec,rank)
        ref=ReferenceLinear(*args)
        port=FrozenLinear(*args)
        port.fast_bits=8
        for batch,seq in [(1,1),(1,743),(2,285),(8,162)]:
            x=torch.randn((batch,seq,lin.in_features),device="cuda",dtype=w.dtype)
            tokens.set(torch.rand((batch,seq),device="cuda")>.31 if seq>1 else None)
            expected=ref(x)
            port.source_order=False
            first=port(x)
            port.source_order=True
            corrected=port(x)
            result["comparisons"].append(dict(module=name,batch=batch,seq=seq,rank=rank,values=expected.numel(),
                  compact_mismatches=int((expected!=first).sum()),corrected_mismatches=int((expected!=corrected).sum())))
    rows=result["comparisons"]
    result.update(values=sum(r["values"] for r in rows),compact_mismatches=sum(r["compact_mismatches"] for r in rows),
                  corrected_mismatches=sum(r["corrected_mismatches"] for r in rows))
    atomic_json(ROOT/"results/native_inference_projection.json",result)
    print("reference comparisons",len(rows),"elements",result["values"],"differences after correction",result["corrected_mismatches"])
    assert result["corrected_mismatches"]==0


if __name__=="__main__":
    main()
