"""Independently refit block zero with the vendored training forward on all calibration rows."""
import hashlib
import sys
from pathlib import Path

import torch
from torch import nn

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/"vendor/EfficientAI/masquant")]
from quantize.int_linear import QuantLinear
from sara.common import NAMES, atomic_json, load_model, seed_all
from sara.core import Tokens, quantizer, wm_loss
from sara.fit import call_block, first_inputs, make_scales, put, teacher_pass


class NativeTrain(nn.Module):
    def __init__(self,lin,initial,tokens,down):
        super().__init__()
        self.down=down
        self.tokens=tokens
        aq=dict(n_bits=8,symmetric=True,dynamic_method="per_token")
        self.ref=QuantLinear(lin,dict(aq,n_bits=4),aq,support_training=not down).to("cuda")
        self.ref.use_act_quant=self.ref.use_weight_quant=True
        self.ref.inference_mode="split_scales"
        for name,key in (("text_smooth_scale","st"),("vision_smooth_scale","sv")):
            getattr(self.ref,name).data.copy_(initial[key])
        self.ref.audio_smooth_scale.requires_grad_(False)
        self.ref.all_in_one_smooth_scale.requires_grad_(False)

    def forward(self,x):
        if self.down:
            return self.ref.forward_mas_train(x,None)
        m=self.tokens.visual[...,None].expand_as(x)
        return self.ref.forward_mas_train(x,(None,m,~m))


def main():
    seed_all(2)
    model,processor=load_model(torch.bfloat16)
    items=first_inputs(model,processor,128,0)
    fp=[x["hidden"] for x in items]
    layer=model.model.language_model.layers[0]
    targets,weights,_,grams,peaks,_=teacher_pass(layer,items,fp,[None]*128,0,True,False)
    originals={n:layer.get_submodule(n) for n in NAMES}
    scales=make_scales(originals,peaks)
    ours=torch.load(ROOT/".cache/fits/w4a8-g0/layer-00.pt",map_location="cpu",weights_only=True)
    tokens=Tokens()
    native={n:NativeTrain(m,scales[n],tokens,n==NAMES[-1]) for n,m in originals.items()}
    for n,m in native.items():
        put(layer,n,m)
    params=[s for n,m in native.items() if n!=NAMES[-1] for s in
            (m.ref.text_smooth_scale,m.ref.vision_smooth_scale)]
    opt=torch.optim.AdamW(params,lr=.05,weight_decay=0.)
    def clamp():
        with torch.no_grad():
            for s in params:
                s.copy_(torch.where(s<0,-s.abs().clamp_min(.01),s.abs().clamp_min(.01)))
    losses=[]
    for epoch in range(2):
        total=0.
        for j,it in enumerate(items):
            tokens.set(it["mask"].to("cuda"))
            clamp()
            opt.zero_grad(set_to_none=True)
            pred=call_block(layer,fp[j],it["kwargs"])
            loss=wm_loss(pred,targets[j].to("cuda"),tokens.visual,weights[j].to("cuda"),"paper")
            loss.backward()
            opt.step()
            total+=loss.item()
        losses.append(total/len(items))
    clamp()
    rel=lambda a,b:float((a.double()-b.double()).norm()/b.double().norm().clamp_min(1e-15))
    changes={}
    digests={}
    for n,m in native.items():
        if n!=NAMES[-1]:
            changes[n]={key:rel(ours["scales"][n][key].to("cuda"),v.detach()) for key,v in
                        (("st",m.ref.text_smooth_scale),("sv",m.ref.vision_smooth_scale))}
            digests[n]={key:hashlib.sha256(v.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()
                        for key,v in (("st",m.ref.text_smooth_scale),("sv",m.ref.vision_smooth_scale))}
    with torch.inference_mode():
        n="self_attn.k_proj"
        st,sv=[ours["scales"][n][k].to("cuda") for k in ("st","sv")]
        w=originals[n].weight
        cov=grams["self_attn.q_proj"]/sv.double()[:,None]/sv.double()[None,:]
        ev,p=torch.linalg.eigh((cov+cov.T)*.5)
        ev=ev.clamp_min(max(float(ev[-1])*1e-6,torch.finfo(torch.float64).eps))
        t=torch.linalg.cholesky((p*ev) @ p.T).T
        delta=sv.double()[:,None]*w.double().T-quantizer(4)(w*st).double().T
        u,s,v=torch.linalg.svd(t@delta,full_matrices=False,driver="gesvd")
        rec=ours["candidates"][n]
        approx=t @ rec["left"][:,:32].to("cuda",torch.float64) @ rec["right"][:32].to("cuda",torch.float64)
        svd_rel=rel(approx,(u[:,:32]*s[:32]) @ v[:32])
    result=dict(calibration_items=128,epochs=2,block=0,loss="paper",upstream="3d32ae427eec57166ea67f3018cd4568be84496f",
                upstream_forward_mae=losses,ported_forward_mae=ours["losses"],scale_relative_l2=changes,native_scale_sha256=digests,
                key_projection_whitened_rank32_relative_error_against_direct_svd=svd_rel)
    corrected=ROOT/".cache/fits/upstream-w4a8-g0/layer-00.pt"
    if corrected.is_file():
        new=torch.load(corrected,map_location="cpu",weights_only=True)
        errors=[]
        matches=0
        for n in digests:
            for key,ref in (("st",native[n].ref.text_smooth_scale),("sv",native[n].ref.vision_smooth_scale)):
                value=new["scales"][n][key].contiguous()
                digest=hashlib.sha256(value.view(torch.uint8).numpy().tobytes()).hexdigest()
                matches+=digest==digests[n][key]
                errors.append(rel(value.to("cuda"),ref.detach()))
        result["corrected_checkpoint"]=dict(vectors=len(errors),matching_vectors=matches,max_relative_l2=max(errors),
                                            checkpoint_mae=new["losses"])
        # Repeat the released covariance and residual arithmetic at the same inputs
        # and scales. The plan uses FP64 sufficient statistics and eigenvalue damping.
        with torch.inference_mode():
            name="self_attn.k_proj"
            st,sv=(new["scales"][name][key].to("cuda") for key in ("st","sv"))
            w=originals[name].weight
            gram=None
            raws=[]
            for j,item in enumerate(items):
                x=layer.input_layernorm(fp[j].to("cuda"))
                masked=(x/sv)*item["mask"].to("cuda")[...,None]
                adds=(masked.transpose(1,2)@masked).sum(0)
                gram=adds if gram is None else gram+adds
                raws.append(masked[0,item["mask"][0]].cpu())
            basis,eigs,_=torch.linalg.svd(gram.double(),full_matrices=False,driver="gesvd")
            white=(basis*eigs.sqrt()).T.contiguous()
            diff=((w*sv)-quantizer(4)(w*st)).T.double()
            u,s,vh=torch.linalg.svd(white@diff,full_matrices=False,driver="gesvd")
            left=(torch.linalg.inv(white)@u[:,:32]).clamp(-65500,65500).to(w.dtype)
            right=(s[:32,None]*vh[:32]).clamp(-65500,65500).to(w.dtype)
            rec=new["candidates"][name]
            from_plan=rec["left"][:,:32].to("cuda",torch.float64)@rec["right"][:32].to("cuda",torch.float64)
            from_release=left.double()@right.double()
            result["release_cmc_same_inputs"]=dict(module=name,rank=32,covariance_dtype=str(gram.dtype),
                whitened_product_relative_l2=rel(white@from_plan,white@from_release),
                visual_output_relative_l2=rel(torch.cat(raws).to("cuda",torch.float64)@from_plan,
                                              torch.cat(raws).to("cuda",torch.float64)@from_release))
    atomic_json(ROOT/"results/native_calibration_block0.json",result)
    print(result,flush=True)


if __name__=="__main__":
    main()
