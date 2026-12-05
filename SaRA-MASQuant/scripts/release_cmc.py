"""Fit the public CMC arithmetic on previously trained modality smoothing scales."""
import argparse
import ast
import hashlib
import json
import sys
import time
from pathlib import Path

import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from sara.common import NAMES, atomic_json, atomic_torch, json_hash, load_model, seed_all
from sara.core import quantizer
from sara.fit import GROUP, GROUPS, call_block, first_inputs


def verify_release_projection(weight, st, sv, cov, candidate):
    """Independently recompute one real projection using the upstream function bodies."""
    path=ROOT/"vendor/EfficientAI/masquant/quantize/svd_utils.py"
    source=path.read_text(encoding="utf8")
    # The unchanged math helpers only need torch. The upstream file also imports
    # datasets and audio packages at module scope, unused by these two functions.
    functions=[node for node in ast.parse(source).body if isinstance(node,ast.FunctionDef)
               and node.name in {"_svd","_low_rank"}]
    if {f.name for f in functions}!={"_svd","_low_rank"}:
        raise ValueError("missing published SVD helpers")
    namespace={"torch":torch}
    exec(compile(ast.Module(body=functions,type_ignores=[]),str(path),"exec"),namespace)
    basis,eigenvalues,_=torch.linalg.svd(cov.double(),full_matrices=False)
    white=(basis*eigenvalues.sqrt()).T
    stw=weight.mul(st.view(1,-1))
    smw=weight.mul(sv.view(1,-1))
    quantized=quantizer(4)(stw)
    u,s,v=namespace["_svd"](white,(smw-quantized).T)
    left,right,rank=namespace["_low_rank"](u,s,v,white,.02,torch.float64)
    reference=left.to(weight.dtype).double()@right.to(weight.dtype).double()
    actual=candidate["left"][:,:rank].to(weight.device,torch.float64)@candidate["right"][:rank].to(weight.device,torch.float64)
    error=float((white@(actual-reference)).norm()/(white@reference).norm().clamp_min(1e-30))
    if not error<1e-3:
        raise ArithmeticError(f"public CMC projection differs from upstream by {error}")
    return dict(projection="0.self_attn.k_proj",rank=rank,weighted_output_relative_l2=error,
                source_sha256_lf=hashlib.sha256(source.encode()).hexdigest(),
                functions=sorted(f.name for f in functions))


def source_factors(weight,st,sv,cov,energy,max_ratio):
    # Use the same PyTorch SVD driver selection and strides as svd_utils.
    basis,values,_=torch.linalg.svd(cov.double(),full_matrices=False)
    white=(basis*values.sqrt()).T
    base=quantizer(4)(weight*st)
    residual=((weight*sv)-base).T.double()
    u,s,vh=torch.linalg.svd(white@residual,full_matrices=False)
    count=min(len(s),max(32,int(len(s)*max_ratio)))
    left=(torch.linalg.inv(white)@u[:,:count]).clamp(-65500,65500).to(weight.dtype)
    right=(s[:count,None]*vh[:count]).clamp(-65500,65500).to(weight.dtype)
    if not torch.isfinite(left).all() or not torch.isfinite(right).all():
        raise ArithmeticError("nonfinite public CMC factors")
    return dict(d_in=weight.shape[1],d_out=weight.shape[0],energy=energy,sigma=s[:count].float().cpu(),
                left=left.cpu().contiguous(),right=right.cpu().contiguous(),
                covariance_min_singular_value=float(values[-1]),covariance_max_singular_value=float(values[0]))


@torch.inference_mode()
def compute(args):
    source=json.loads((args.fit/"fit.json").read_text())
    done=json.loads((args.fit/"complete.json").read_text())
    if done["config_hash"]!=json_hash(source) or source["gamma"] or source["qa"]:
        raise ValueError("expected a complete unweighted source fit")
    cfg=dict(source,cmc_arithmetic="released-bf16-covariance-and-residual-direct-svd",damping=0.,
             whitening_data=args.view,svd_driver="torch-default",source_fit=done["config_hash"])
    args.out.mkdir(parents=True,exist_ok=True)
    config_file=args.out/"fit.json"
    if config_file.is_file() and json.loads(config_file.read_text())!=cfg:
        raise ValueError("incompatible release CMC cache")
    atomic_json(config_file,cfg)
    seed_all(cfg["seed"])
    model,processor=load_model(torch.bfloat16)
    items=first_inputs(model,processor,cfg["n"],cfg["max_pixels"],vision_only=args.view=="vision-only")
    hidden=[row["hidden"] for row in items]
    layers=model.model.language_model.layers
    start=time.monotonic()
    for i,layer in enumerate(layers):
        path=args.out/f"layer-{i:02}.pt"
        cached=path.is_file()
        handles=[]
        if not cached:
            trained=torch.load(args.fit/path.name,map_location="cpu",weights_only=True)
            scales=trained["scales"]
            cov={}
            raw={}
            names=NAMES[:-1]
            vis_scales={n:scales[n]["sv"].cuda() for n in names}
            def capture(name):
                def hook(module,inputs):
                    x=inputs[0]
                    masked=(x/vis_scales[name])*mask[...,None]
                    adds=(masked.transpose(1,2)@masked).sum(0)
                    cov[name]=adds if name not in cov else cov[name]+adds
                    if args.view=="vision-only" and name in GROUPS:
                        vis=x[0,mask[0]].double()
                        if name in raw:
                            raw[name].addmm_(vis.T,vis)
                        else:
                            raw[name]=vis.T@vis
                return hook
            handles=[layer.get_submodule(n).register_forward_pre_hook(capture(n)) for n in names]
        outputs=[]
        try:
            for row,x in zip(items,hidden,strict=True):
                mask=row["mask"].cuda()
                outputs.append(call_block(layer,x,row["kwargs"]).cpu())
        finally:
            for h in handles:
                h.remove()
        hidden=outputs
        if not cached:
            candidates={}
            for n in names:
                weight=layer.get_submodule(n).weight
                energy=trained["candidates"][n]["energy"]
                if args.view=="vision-only":
                    w=weight.T.double()
                    energy=float(((raw[GROUP[n]]@w)*w).sum().clamp_min(1e-12))
                st=scales[n]["st"].cuda()
                covariance=cov.pop(n)
                candidates[n]=source_factors(weight,st,vis_scales[n],covariance,energy,cfg["max_ratio"])
                if i==0 and n=="self_attn.k_proj":
                    check=verify_release_projection(weight,st,vis_scales[n],covariance,candidates[n])
                    atomic_json(args.out/"upstream-projection-check.json",check)
                    print("upstream projection check",check,flush=True)
            atomic_torch(path,dict(scales=scales,candidates=candidates,losses=trained["losses"]))
        print("release CMC block",i+1,"/",len(layers),"elapsed_s",round(time.monotonic()-start,1),flush=True)
    atomic_json(args.out/"complete.json",dict(layers=len(layers),config_hash=json_hash(cfg),
                seconds=time.monotonic()-start,peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--fit",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--view",choices=["text-vision","vision-only"],required=True)
    compute(parser.parse_args())
