"""SaRA calibration math. Weights use PyTorch's (out, in) convention at the API."""
import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn
from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import apply_multimodal_rotary_pos_emb, repeat_kv
from vendor.EfficientAI.masquant.quantize.quantizer import UniformAffineQuantizer


def quantizer(bits):
    return UniformAffineQuantizer(n_bits=bits, symmetric=True, dynamic_method="per_token",
                                  per_channel_axes=[], disable_zero_point=False)


def salience_weights(attn, hidden, positions, mask, previous, gamma, beta=.5, cap=5.0):
    """One unpadded calibration item. Causal softmax includes all earlier keys."""
    vis = mask.flatten().nonzero().flatten()
    if not vis.numel():
        return hidden.new_empty(0, dtype=torch.float32), None
    image = hidden[0, vis].float()
    post = torch.arange(vis[-1] + 1, hidden.shape[1], device=hidden.device)
    if not post.numel():
        score = image.norm(dim=-1)
    else:
        q = attn.q_proj(hidden).view(1, hidden.shape[1], -1, attn.head_dim).transpose(1, 2)
        k = attn.k_proj(hidden).view(1, hidden.shape[1], -1, attn.head_dim).transpose(1, 2)
        q, k = apply_multimodal_rotary_pos_emb(q, k, *positions, attn.rope_scaling["mrope_section"])
        k = repeat_kv(k, attn.num_key_value_groups).float()
        key_ids = torch.arange(hidden.shape[1], device=hidden.device)
        score = torch.zeros_like(vis, dtype=torch.float32)
        for queries in post.split(32):
            logits = q[:, :, queries].float() @ k.transpose(-1, -2) / math.sqrt(attn.head_dim)
            logits.masked_fill_(key_ids[None, :] > queries[:, None], -torch.inf)
            score += logits.softmax(-1).index_select(-1,vis).sum((0, 1, 2))
        score /= q.shape[1] * post.numel()
    if previous is not None:
        score = beta * previous.to(score.device) + (1 - beta) * score
    mean = score.mean()
    norm = torch.where(mean > 1e-12, score / mean.clamp_min(1e-12), torch.ones_like(score))
    return (1 - gamma) + gamma * norm.clamp_max(cap), score.detach().cpu()


def wm_loss(pred, reference, mask, weights, mode):
    if mode == "release":
        difference=(pred-reference).abs()
        visual=mask[...,None].expand_as(difference)
        text_errors=difference*(~visual)
        vision_errors=difference*visual
        coefficients=torch.ones(mask.shape,device=mask.device,dtype=difference.dtype)
        coefficients[mask]=weights.to(difference.dtype)
        vision_errors=(.5*vision_errors)*coefficients[...,None]
        return (text_errors.sum()+vision_errors.sum())/(visual.sum()+(~visual).sum())
    error = (pred.float() - reference.float()).abs().mean(-1).flatten()
    vis = mask.flatten()
    visual = error[vis] * weights
    text = error[~vis]
    val = error.new_zeros(())
    if text.numel():
        val = val + text.mean()
    if visual.numel():
        val = val + visual.mean()
    return val


def fixed_rank(rec, ratio, floor):
    return min(rec["d_in"], rec["d_out"], max(floor, int(ratio*min(rec["d_in"],rec["d_out"]))))


def allocate(records, ratio, block=4, floor=1, dynamic=True, cover_fixed=False, protect_fixed=()):
    if not 0 < ratio <= .25 or block < 1 or floor < 1:
        raise ValueError("invalid rank configuration")
    costs = {n:r["d_in"]+r["d_out"] for n,r in records.items()}
    fixed = {n:fixed_rank(r, ratio, floor) for n,r in records.items()}
    budget = sum(costs[n]*v for n,v in fixed.items())
    if any(fixed[n]>len(r["sigma"]) for n,r in records.items()):
        raise ValueError("candidate cache too small for fixed rank")
    if not dynamic:
        return fixed,budget,budget
    if set(protect_fixed)-records.keys():
        raise ValueError("unknown protected projection")
    ranks=dict.fromkeys(records,0)
    pool=[]
    for name,r in records.items():
        limit=min(len(r["sigma"]),int(min(.25,4*ratio)*min(r["d_in"],r["d_out"])))
        if cover_fixed:
            limit=min(len(r["sigma"]),max(limit,math.ceil(fixed[name]/block)*block))
        if name in protect_fixed:
            ranks[name]=math.ceil(fixed[name]/block)*block
            if ranks[name]>limit:
                raise ValueError(f"fixed rank exceeds dynamic cap for {name}")
        sig=r["sigma"].double()
        for start in range(ranks[name],limit-block+1,block):
            density=float(sig[start:start+block].square().sum())/(r["energy"]*costs[name]*block)
            pool.append((-density,name,start))
    used=sum(costs[name]*rank for name,rank in ranks.items())
    if used>budget:
        raise ValueError("protected ranks exceed available budget")
    for _,name,start in sorted(pool):
        cost=block*costs[name]
        if ranks[name]==start and used+cost<=budget:
            ranks[name]+=block
            used+=cost
    assert used==sum(costs[n]*v for n,v in ranks.items()) and used<=budget
    return ranks,budget,used


@torch.no_grad()
def candidate(weight, st, sv, gram, max_ratio, damping, bits, qa_inputs=None):
    w = weight.double().T.contiguous()
    sv64 = sv.double()
    cov = gram / sv64[:, None] / sv64[None, :]
    eig, p = torch.linalg.eigh((cov + cov.T) * .5)
    largest = eig[-1].clamp_min(0.)
    # Positive token weights preserve the rank of X, not necessarily full column rank.
    threshold = max(float(largest) * damping, torch.finfo(torch.float64).eps)
    ev = eig.clamp_min(threshold)
    qbase = quantizer(4)(weight * st).double().T.contiguous()
    delta = sv64[:, None] * w - qbase
    if qa_inputs is not None:
        cross = torch.zeros_like(delta)
        qa=quantizer(bits)
        for raw, wt in qa_inputs:
            x=raw.to(weight.device)
            a=x.double()/sv64
            residual=x.double() @ w - qa((x/sv).to(weight.dtype)).double() @ qbase
            cross += a.T @ (wt.to(weight.device,torch.float64)[:,None]*residual)
        # Ridge only when fitting true output residuals; solve in the eigenbasis.
        delta = p @ ((p.T @ cross) / (eig.clamp_min(0.)+threshold)[:,None])
    mat = ev.sqrt()[:,None] * (p.T @ delta)
    # Economy SVD via the smaller symmetric Gram; only leading factors are materialized.
    di,do = w.shape
    count = min(min(di,do), max(32,int(max_ratio*min(di,do))))
    if di <= do:
        s2,u=torch.linalg.eigh(mat @ mat.T)
        u=u[:,-count:].flip((1,)).contiguous()
        sigma=s2[-count:].flip((0,)).clamp_min(0.).sqrt()
        right=u.T @ mat
    else:
        s2,v=torch.linalg.eigh(mat.T @ mat)
        v=v[:,-count:].flip((1,)).contiguous()
        sigma=s2[-count:].flip((0,)).clamp_min(0.).sqrt()
        u=(mat @ v)/sigma.clamp_min(1e-15)
        right=sigma[:,None]*v.T
    left=p @ (u/ev.sqrt()[:,None])
    energy=float(((gram @ w)*w).sum().clamp_min(1e-12))
    return dict(d_in=di,d_out=do,energy=energy,sigma=sigma.float().cpu(),
                left=left.to(dtype=weight.dtype,device="cpu").contiguous(),
                right=right.to(dtype=weight.dtype,device="cpu").contiguous(),
                clamped_eigenvalues=int((eig<threshold).sum()), damping=threshold)


@dataclass
class Tokens:
    visual: torch.Tensor | None = None
    indices: torch.Tensor | None = None

    def set(self, mask):
        ix = mask.reshape(-1).nonzero().flatten() if mask is not None else None
        self.indices = ix if ix is not None and ix.numel() else None
        self.visual = mask if self.indices is not None else None


class TrainLinear(nn.Module):
    def __init__(self, linear, st, sv, tokens, bits, down=False):
        super().__init__()
        self.register_buffer("weight",linear.weight.detach())
        self.register_buffer("bias",None if linear.bias is None else linear.bias.detach())
        self.st=nn.Parameter(st.clone(),requires_grad=not down)
        self.sv=nn.Parameter(sv.clone(),requires_grad=not down)
        self.tokens=tokens
        self.aq=quantizer(bits); self.wq=quantizer(4)
        self.down=down

    def forward(self,x):
        mask=self.tokens.visual
        if self.down:
            return F.linear(self.aq(x),self.wq(self.weight),self.bias)
        if mask is None:
            return F.linear(self.aq(x/(self.st+1e-5)),self.wq(self.weight*self.st),self.bias)
        # Each token is quantized independently. Preserve the upstream BF16 bias-add order.
        out=torch.empty((*x.shape[:-1], self.weight.shape[0]),device=x.device,dtype=x.dtype)
        out[~mask]=F.linear(self.aq(x[~mask]/(self.st+1e-5)),self.wq(self.weight*self.st),self.bias)
        visual=F.linear(self.aq(x[mask]/(self.sv+1e-5)),self.wq(self.weight*self.sv))
        out[mask]=visual if self.bias is None else visual+self.bias
        return out


class FrozenLinear(nn.Module):
    def __init__(self, linear, st, sv, tokens, bits, record=None, rank=0):
        super().__init__()
        self.aq=quantizer(bits); self.tokens=tokens
        dtype,dev=linear.weight.dtype,linear.weight.device
        self.register_buffer("st",st.to(dev,dtype))
        self.register_buffer("sv",sv.to(dev,dtype))
        self.register_buffer("base",quantizer(4)(linear.weight.detach()*self.st).detach())
        self.register_buffer("bias", None if linear.bias is None else linear.bias.detach())
        self.rank=rank
        self.fast_bits = None
        self.source_order = False
        self.register_buffer("left",record["left"][:,:rank].contiguous().to(dev,dtype) if rank else None)
        self.register_buffer("right",record["right"][:rank].contiguous().to(dev,dtype) if rank else None)

    def forward(self,x):
        mask=self.tokens.visual
        aq = self.aq
        if self.fast_bits:
            from sara.fast_aq import fake_quant
            aq = lambda a: fake_quant(a, self.fast_bits)
        if mask is None:
            return F.linear(aq(x/self.st),self.base,self.bias)
        a=x/torch.where(mask[...,None],self.sv,self.st)
        q=aq(a)
        out=F.linear(q,self.base,None)
        if self.bias is not None:
            out=out+self.bias
            if self.source_order:
                # The release fuses the bias into the text GEMM, and adds it after
                # the rounded visual GEMM. BF16 changes the result at this boundary.
                text=F.linear(q,self.base,self.bias)
                out=torch.where(mask[...,None],out,text)
        if self.rank:
            indices = self.tokens.indices
            visual = a.reshape(-1, a.shape[-1]).index_select(0, indices)
            if self.source_order:
                # Keep the release GEMM shapes. cuBLAS changes BF16 reduction
                # order with the number of rows, even for an unchanged dot product.
                # Actual text activations never enter this branch.
                rows = a.numel() // a.shape[-1]
                padded = F.pad(visual,(0,0,0,rows-indices.numel())).reshape_as(a)
                padded_out = (padded @ self.left) @ self.right
                correction = padded_out.reshape(rows,-1)[:indices.numel()]
            else:
                correction = (visual @ self.left) @ self.right
            out.view(-1, out.shape[-1]).index_add_(0, indices, correction)
        return out
