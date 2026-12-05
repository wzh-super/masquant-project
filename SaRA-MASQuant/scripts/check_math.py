"""Reference checks on CPU; independent of fitted weights and downstream accuracy."""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import torch
from torch import nn
from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import (
    Qwen2_5_VLVisionSdpaAttention, apply_multimodal_rotary_pos_emb, repeat_kv)

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "vendor/EfficientAI/masquant")]
from quantize.int_linear import QuantLinear
from sara.common import atomic_json, vision_sdpa
from sara.core import FrozenLinear, Tokens, allocate, candidate, quantizer, salience_weights, wm_loss


@torch.inference_mode()
def checks():
    torch.manual_seed(2)
    torch.set_num_threads(2)
    errs = {}
    attn = Qwen2_5_VLVisionSdpaAttention(32, 4)
    x = torch.randn(22, 32)
    cu = torch.tensor([0, 3, 6, 14, 22], dtype=torch.int32)
    phase = torch.randn(22, 4).repeat(1, 2)
    args = dict(position_embeddings=(phase.cos(), phase.sin()))
    delta = (attn(x, cu, **args) - vision_sdpa(attn, x, cu, **args)).abs().max().item()
    assert delta < 1e-6
    errs["segmented_vision_sdpa_max_abs_fp32"] = delta
    attn = SimpleNamespace(q_proj=nn.Linear(16, 32), k_proj=nn.Linear(16, 16),
                           head_dim=8, rope_scaling={"mrope_section": [2, 1, 1]}, num_key_value_groups=2)
    x = torch.randn(1, 56, 16)
    mask = torch.zeros(1, 56, dtype=torch.bool)
    mask[:, 4:14] = True
    theta = torch.randn(3, 1, 56, 4).repeat(1, 1, 1, 2)
    pos = theta.cos(), theta.sin()
    q = attn.q_proj(x).reshape(1, 56, 4, 8).transpose(1, 2)
    k = attn.k_proj(x).reshape(1, 56, 2, 8).transpose(1, 2)
    q, k = apply_multimodal_rotary_pos_emb(q, k, *pos, [2, 1, 1])
    logits = (q @ repeat_kv(k, 2).transpose(-1, -2)) / (8 ** .5)
    probs = logits.masked_fill(torch.ones(56, 56).triu(1).bool(), -torch.inf).softmax(-1)
    truth = probs[:, :, 14:, 4:14].mean((0, 1, 2))
    ones, raw = salience_weights(attn, x, pos, mask, None, 0)
    assert torch.equal(ones, torch.ones_like(ones))
    err = (raw - truth).abs().max().item()
    assert err < 1e-7
    errs["post_image_causal_gqa_max_abs_fp32"] = err
    reference = torch.randn_like(x)
    mae = (x - reference).abs().mean(-1)
    assert torch.allclose(wm_loss(x, reference, mask, ones, "paper"), mae[mask].mean() + mae[~mask].mean())
    errs["gamma0_weights_and_loss"] = True
    lin = nn.Linear(48, 36).to(torch.bfloat16)
    st = torch.rand(48).add(.5).to(torch.bfloat16)
    sv = torch.rand(48).add(.5).to(torch.bfloat16)
    a = torch.randn(360, 48).to(torch.bfloat16)
    gram = a.double().T @ a.double()
    rec = candidate(lin.weight, st, sv, gram, .25, 1e-6, 8)
    scaled = a.double() / sv
    base = quantizer(4)(lin.weight * st)
    diff = sv.double()[:, None] * lin.weight.double().T - base.double().T
    pred = scaled @ rec["left"][:, :9].double() @ rec["right"][:9].double()
    U, S, Vh = torch.linalg.svd(scaled @ diff, full_matrices=False)
    ideal = (U[:, :9] * S[:9]) @ Vh[:9]
    relative = float((pred-ideal).norm() / ideal.norm())
    assert relative < .01
    errs["truncated_whitening_vs_direct_svd_relative_frobenius_bf16_factors"] = relative
    unit = nn.Linear(7, 5, bias=False).to(torch.float64)
    a2 = torch.randn(128, 7, dtype=torch.float64)
    a2[:, -1] = a2[:, 0]
    st2 = torch.rand(7, dtype=torch.float64).add(.5)
    sv2 = torch.rand(7, dtype=torch.float64).add(.5)
    wt = torch.rand(128, dtype=torch.float64).add(.1)
    gram2 = a2.T @ (a2 * wt[:, None])
    q2 = quantizer(4)(unit.weight * st2).T
    aa = a2 / sv2
    residual = a2 @ unit.weight.T - quantizer(6)(aa) @ q2
    errors = []
    for inputs in (None, [(a2, wt)]):
        r = candidate(unit.weight, st2, sv2, gram2, .25, 1e-6, 6, inputs)
        diff2 = aa @ r["left"] @ r["right"] - residual
        assert r["clamped_eigenvalues"] and torch.isfinite(diff2).all()
        errors.append(float((diff2.square() * wt[:, None]).sum()))
    assert errors[1] <= errors[0]
    errs["activation_residual_weighted_sse_mode_A_B_rank_deficient"] = errors
    tokens = Tokens()
    wr = FrozenLinear(lin, st, sv, tokens, 8, rec, 9)
    aq = dict(n_bits=8, symmetric=True, dynamic_method="per_token")
    ref = QuantLinear(lin, dict(aq, n_bits=4), aq)
    ref.q_weight, ref.text_smooth_scale, ref.vision_smooth_scale = wr.base, st, sv
    ref.Lv, ref.Rv = wr.left, wr.right
    inp = torch.randn(2, 9, 48).to(torch.bfloat16)
    mixed = torch.rand(2, 9) > .5
    tokens.set(mixed)
    whole = mixed[..., None].expand_as(inp)
    y = wr(inp)
    upstream = ref.forward_mas_infer(inp, (None, whole, ~whole))
    rel = float((y.float()-upstream.float()).norm() / upstream.float().norm())
    assert rel < .006
    errs["vendor_quantlinear_mixed_relative_frobenius_bf16"] = rel
    tokens.set(None)
    ref.Lv, ref.Rv = None, None
    wr.left.fill_(torch.nan)
    text = wr(inp)
    assert torch.isfinite(text).all() and torch.equal(text, ref.forward_mas_infer(inp, None))
    nodapt = FrozenLinear(lin, st, sv, tokens, 8, rec, 0)
    tokens.set(mixed)
    assert nodapt.left is None and nodapt.right is None and torch.isfinite(nodapt(inp)).all()
    errs["text_only_and_rank0_skip_lowrank"] = True
    records = {str(i): dict(d_in=dim, d_out=out, energy=100. + i,
                             sigma=torch.arange(min(dim, out), 0, -1).float())
               for i, (dim,out) in enumerate([(2048, 256), (2048, 2048), (2048, 11008)])}
    for ratio in (.01, .02, .05, .08):
        for floor in (1, 32):
            ranks, budget, used = allocate(records, ratio, 4, floor)
            assert used <= budget and all(r % 4 == 0 for r in ranks.values())
            assert used == sum((records[n]["d_in"] + records[n]["d_out"]) * r for n, r in ranks.items())
    errs["strict_budget_heterogeneous_costs_all_sweeps"] = True
    reserved,cap,used=allocate(records,.02,4,32,protect_fixed=("2",))
    assert reserved["2"]>=40 and used<=cap
    assert sum((r["d_in"]+r["d_out"])*reserved[n] for n,r in records.items())==used
    errs["protected_mlp_rank_charged_to_original_budget"]=True
    return errs


if __name__ == "__main__":
    results = checks()
    atomic_json(ROOT / "results/numerical_checks.json", results)
    print(json.dumps(results, indent=2))
