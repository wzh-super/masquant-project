import argparse
import gc
import json
import time
from pathlib import Path

import torch
from sara.common import (ROOT, NAMES, atomic_json, atomic_torch, calibration, encode,
                         json_hash, load_model, seed_all, to_gpu)
from sara.core import (FrozenLinear, Tokens, TrainLinear, allocate, candidate,
                       salience_weights, wm_loss)

GROUP = {n:("self_attn.q_proj" if n in NAMES[:3] else "mlp.up_proj" if n in NAMES[4:6] else n)
         for n in NAMES}
GROUPS = ("self_attn.q_proj","self_attn.o_proj","mlp.up_proj")


def put(layer,name,module):
    parent,leaf=name.split(".")
    setattr(getattr(layer,parent),leaf,module)


def move(item,device):
    if isinstance(item,torch.Tensor): return item.to(device)
    if isinstance(item,tuple): return tuple(move(v,device) for v in item)
    return item


@torch.no_grad()
def first_inputs(model,processor,count,max_pixels,vision_only=False):
    kind="inputs-v2-vision-only" if vision_only else "inputs-v2"
    cache=ROOT/".cache"/f"{kind}-{count}-px{max_pixels}-bf16.pt"
    if cache.exists():
        return torch.load(cache,weights_only=True,map_location="cpu")
    items=[]
    class Captured(Exception): pass
    current={}
    def capture(_m,args,kwargs):
        current["hidden"]=args[0].detach().cpu()
        current["kwargs"]={k:move(v,"cpu") for k,v in kwargs.items() if k in
                           ("attention_mask","position_ids","cache_position","position_embeddings")}
        raise Captured
    handle=model.model.language_model.layers[0].register_forward_pre_hook(capture,with_kwargs=True)
    try:
        for uid,imgs,prompt in calibration(count):
            inputs=encode(processor,[(imgs,prompt)],max_pixels,vision_only=vision_only)
            ids=inputs["input_ids"]
            visual=ids==model.config.image_token_id
            interval=((ids==model.config.vision_start_token_id).cumsum(1)
                      -(ids==model.config.vision_end_token_id).cumsum(1))>0
            interval &= ids!=model.config.vision_start_token_id
            assert torch.equal(visual,interval) and visual.any(), uid
            current={"id":uid,"mask":visual}
            try: model.model(**to_gpu(inputs,torch.bfloat16),use_cache=False)
            except Captured: pass
            if "hidden" not in current: raise RuntimeError("decoder capture missing")
            items.append(current)
            if len(items)%16==0: print("calibration images",len(items),"/",count,flush=True)
    finally:
        handle.remove()
    atomic_torch(cache,items)
    return items


def call_block(layer,hidden,kw):
    return layer(hidden.to("cuda"),**{k:move(v,"cuda") for k,v in kw.items()},use_cache=False)[0]


@torch.no_grad()
def teacher_pass(layer,items,fp,ema,gamma,collect,qa):
    grams={}; peaks={}; raw={n:[] for n in GROUPS}; ctx={}; handles=[]
    def attn_hook(module,args,kw):
        x=kw["hidden_states"] if "hidden_states" in kw else args[0]
        ctx["wt"],ctx["ema"]=salience_weights(module,x,kw["position_embeddings"],
                                               ctx["mask"],ctx["previous"],gamma)
    if gamma:
        handles.append(layer.self_attn.register_forward_pre_hook(attn_hook,with_kwargs=True))
    def feature(name):
        def hook(_module, args):
            x=args[0][0].detach()
            mask=ctx["mask"][0]
            vision=x[mask]; text=x[~mask]
            if name not in peaks:
                peaks[name]=[text.abs().amax(0),vision.abs().amax(0)]
            else:
                peaks[name]=[torch.maximum(a,b.abs().amax(0)) for a,b in zip(peaks[name],(text,vision))]
            wt=ctx["wt"]
            if qa: raw[name].append((vision.cpu(),wt.cpu()))
            v=vision.double()
            if name not in grams:
                grams[name]=v.T @ (wt.double()[:,None]*v)
            else:
                grams[name].addmm_(v.T,wt.double()[:,None]*v)
        return hook
    if collect:
        for n in GROUPS:
            handles.append(layer.get_submodule(n).register_forward_pre_hook(feature(n)))
    out=[]; weights=[]; next_ema=[]
    try:
        for j,item in enumerate(items):
            mask=item["mask"].to("cuda")
            ctx.update(mask=mask,previous=ema[j],ema=None,wt=torch.ones(int(item["mask"].sum()),device="cuda"))
            out.append(call_block(layer,fp[j],item["kwargs"]).cpu())
            weights.append(ctx["wt"].cpu()); next_ema.append(ctx["ema"])
    finally:
        for h in handles: h.remove()
    return out,weights,next_ema,grams,peaks,raw


def make_scales(originals,peaks):
    scales={}
    for n,lin in originals.items():
        group=GROUP[n]
        if n==NAMES[-1]:
            ones=torch.ones_like(lin.weight[0])
            scales[n]={"st":ones,"sv":ones,"unified":ones}
        else:
            # The release copies q to k/v and up to gate at initialization only.
            w=originals[group].weight.abs().amax(0).clamp_min(1e-5)
            pt,pv=peaks[group]
            scales[n]={k:(peak.clamp_min(1e-5).sqrt()/w.sqrt()).clamp_min(1e-5)
                       for k,peak in (("st",pt),("sv",pv),("unified",torch.maximum(pt,pv)))}
    return scales


def clamp_scales(modules):
    with torch.no_grad():
        for m in modules:
            for s in (m.st,m.sv):
                s.copy_(torch.where(s<0,-s.abs().clamp_min(.01),s.abs().clamp_min(.01)))


def fit(args):
    if not 0<=args.gamma<=1 or not 0<args.max_ratio<=.25 or args.epochs<0:
        raise ValueError("invalid calibration settings")
    seed_all(args.seed)
    cfg=dict(n=args.n,epochs=args.epochs,bits=args.bits,gamma=args.gamma,qa=args.qa,
             loss=args.loss,damping=args.damping,max_ratio=args.max_ratio,seed=args.seed,
             max_pixels=args.max_pixels,upstream="3d32ae427eec57166ea67f3018cd4568be84496f",
             model_revision="66285546d2b821cf421d4f5eb2576359d3770cd3",
             ids=[i for i,_,_ in calibration(args.n)],version=3 if args.qa else 2)
    training_linear=TrainLinear
    if args.loss=="release":
        cfg["loss_arithmetic"]="release-bf16-masked-sum"
    if args.backend=="upstream":
        from sara.reference import NativeTrainLinear
        training_linear=NativeTrainLinear
        cfg["training_forward"]="upstream"
    args.out.mkdir(parents=True,exist_ok=True)
    cfg_path=args.out/"fit.json"
    if cfg_path.exists() and json.loads(cfg_path.read_text(encoding="utf8"))!=cfg:
        raise ValueError("incompatible calibration cache")
    atomic_json(cfg_path,cfg)
    model,processor=load_model(torch.bfloat16)
    items=first_inputs(model,processor,args.n,args.max_pixels)
    fp=[s["hidden"] for s in items]; student=list(fp); ema=[None]*len(items)
    tokens=Tokens(); begin=time.monotonic()
    for i,layer in enumerate(model.model.language_model.layers):
        path=args.out/f"layer-{i:02}.pt"
        loaded=torch.load(path,map_location="cpu",weights_only=True) if path.exists() else None
        target,weights,ema,grams,peaks,raw=teacher_pass(layer,items,fp,ema,args.gamma,loaded is None,args.qa)
        originals={n:layer.get_submodule(n) for n in NAMES}
        scales=loaded["scales"] if loaded else make_scales(originals,peaks)
        train={}
        for n,lin in originals.items():
            st,sv=(scales[n][k].to("cuda") for k in ("st","sv"))
            train[n]=training_linear(lin,st,sv,tokens,args.bits,n==NAMES[-1])
            put(layer,n,train[n])
        if loaded is None:
            params=[v for m in train.values() for v in (m.st,m.sv) if v.requires_grad]
            optim=torch.optim.AdamW(params,lr=.05,weight_decay=0.)
            losses=[]
            for epoch in range(args.epochs):
                running=0.
                for j,item in enumerate(items):
                    tokens.set(item["mask"].to("cuda"))
                    clamp_scales(train.values())
                    optim.zero_grad(set_to_none=True)
                    pred=call_block(layer,student[j],item["kwargs"])
                    loss=wm_loss(pred,target[j].to("cuda"),tokens.visual,weights[j].to("cuda"),args.loss)
                    if not torch.isfinite(loss): raise ArithmeticError((i,epoch,j,"nonfinite MAE"))
                    loss.backward()
                    optim.step()
                    running+=float(loss.detach())
                losses.append(running/len(items))
            clamp_scales(train.values())
            del optim
        with torch.no_grad():
            for j,item in enumerate(items):
                tokens.set(item["mask"].to("cuda"))
                student[j]=call_block(layer,student[j],item["kwargs"]).cpu()
            for n,lin in originals.items(): put(layer,n,lin)
            if loaded is None:
                candidates={}
                for n,m in train.items():
                    scales[n]={k:v.detach().cpu() for k,v in dict(st=m.st,sv=m.sv,unified=scales[n]["unified"]).items()}
                    if n!=NAMES[-1]:
                        candidates[n]=candidate(originals[n].weight,m.st,m.sv,grams[GROUP[n]],
                                                args.max_ratio,args.damping,args.bits,raw[GROUP[n]] if args.qa else None)
                loaded=dict(scales=scales,candidates=candidates,losses=losses)
                atomic_torch(path,loaded)
        fp=target
        print("layer",i+1,"/",len(model.model.language_model.layers),"MAE",loaded["losses"],
              "elapsed_s",round(time.monotonic()-begin,1),flush=True)
        del loaded,train,raw,grams,peaks
    atomic_json(args.out/"complete.json",dict(layers=len(model.model.language_model.layers),
                config_hash=json_hash(cfg),seconds=time.monotonic()-begin,
                peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30))


def mount(model,folder,method,ratio,floor,block_size):
    cfg=json.loads((folder/"fit.json").read_text(encoding="utf8"))
    done=json.loads((folder/"complete.json").read_text(encoding="utf8"))
    if done["config_hash"]!=json_hash(cfg) or done["layers"]!=len(model.model.language_model.layers):
        raise ValueError("incomplete or mismatched fit")
    records={}; layers=model.model.language_model.layers
    for i in range(len(layers)):
        entry=torch.load(folder/f"layer-{i:02}.pt",map_location="cpu",weights_only=True)
        for n,rec in entry["candidates"].items():
            records[f"{i}.{n}"]={k:rec[k] for k in ("d_in","d_out","energy","sigma")}
    protected=("1.mlp.gate_proj","1.mlp.up_proj") if method=="dynamic-block1-mlp-floor" else ()
    ranks,available,used=allocate(records,ratio,block_size,floor,method.startswith("dynamic"),
                                  cover_fixed=method=="dynamic-cover-fixed",protect_fixed=protected)
    if method=="smoothquant":
        ranks=dict.fromkeys(ranks,0); used=available=0
    tokens=Tokens()
    def mask_hook(_model,args,kw):
        ids=kw.get("input_ids")
        tokens.set(ids==model.config.image_token_id if ids is not None and ids.shape[1]>1 else None)
    model.register_forward_pre_hook(mask_hook,with_kwargs=True)
    allocation={}
    implementation=FrozenLinear
    if method=="reference":
        from sara.reference import ReferenceLinear
        implementation=ReferenceLinear
    for i,layer in enumerate(layers):
        entry=torch.load(folder/f"layer-{i:02}.pt",map_location="cpu",weights_only=True)
        for n in NAMES:
            lin=layer.get_submodule(n)
            s=entry["scales"][n]
            st,sv=(s["unified"],s["unified"]) if method=="smoothquant" else (s["st"],s["sv"])
            key=f"{i}.{n}"; rank=ranks.get(key,0)
            projection=implementation(lin,st,sv,tokens,cfg["bits"],entry["candidates"].get(n),rank)
            if isinstance(projection,FrozenLinear):
                projection.source_order=cfg.get("training_forward")=="upstream"
            put(layer,n,projection)
            allocation[key]=dict(rank=rank,d_in=lin.in_features,d_out=lin.out_features)
    payload=dict(config_hash=json_hash(cfg),method=method,bits=cfg["bits"],ratio=ratio,floor=floor,
                 block_size=block_size,budget=available,used=used,modules=allocation)
    atomic_json(folder/f"ranks-{method}-r{ratio}-floor{floor}-g{block_size}.json",payload)
    route={"hash":json_hash(payload),"fit":json_hash(cfg),"bits":cfg["bits"],"budget":available,"used":used}
    if cfg.get("training_forward")=="upstream":
        route.update(training_forward="upstream",bias_order="release",cmc_gemm="visual_rows_padded_to_release_shape")
    return route


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--n",type=int,default=128); p.add_argument("--epochs",type=int,default=2)
    p.add_argument("--bits",type=int,choices=[6,8],required=True)
    p.add_argument("--gamma","--salience_gamma",type=float,default=.5)
    p.add_argument("--qa","--qa_residual",action="store_true")
    p.add_argument("--damping",type=float,default=1e-6); p.add_argument("--max-ratio",type=float,default=.25)
    p.add_argument("--loss",choices=["paper","release"],default="paper")
    p.add_argument("--backend",choices=["compact","upstream"],default="upstream")
    p.add_argument("--seed",type=int,default=2); p.add_argument("--max-pixels",type=int,default=0)
    p.add_argument("--out",type=Path,required=True)
    fit(p.parse_args())
