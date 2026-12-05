"""Unmodified upstream mixed-token inference for a paired execution check."""
import sys

import torch
from torch import nn

from sara.common import ROOT
from sara.core import quantizer

sys.path.insert(0, str(ROOT / "vendor/EfficientAI/masquant"))
from quantize.int_linear import QuantLinear


class NativeTrainLinear(nn.Module):
    """Use the released BF16 training forward, including its masked GEMM layout."""
    def __init__(self, linear, st, sv, tokens, bits, down=False):
        super().__init__()
        self.down = down
        self.tokens = tokens
        act = dict(n_bits=bits, symmetric=True, dynamic_method="per_token")
        ref = QuantLinear(linear, dict(act,n_bits=4), act, support_training=not down)
        self.ref = ref.to(linear.weight.device)
        self.ref.use_act_quant = self.ref.use_weight_quant = True
        self.ref.inference_mode = "split_scales"
        with torch.no_grad():
            self.st.copy_(st)
            self.sv.copy_(sv)
        self.ref.audio_smooth_scale.requires_grad_(False)
        self.ref.all_in_one_smooth_scale.requires_grad_(False)

    @property
    def st(self):
        return self.ref.text_smooth_scale

    @property
    def sv(self):
        return self.ref.vision_smooth_scale

    def forward(self, x):
        mask = self.tokens.visual
        if self.down or mask is None:
            return self.ref.forward_mas_train(x, None)
        vision = mask[..., None].expand_as(x)
        return self.ref.forward_mas_train(x, (None,vision,~vision))


class ReferenceLinear(nn.Module):
    def __init__(self, linear, st, sv, tokens, bits, record, rank):
        super().__init__()
        device = linear.weight.device
        dtype = linear.weight.dtype
        act = dict(n_bits=bits, symmetric=True, dynamic_method="per_token")
        ref = QuantLinear(linear, dict(act,n_bits=4), act, mode="infer").to(device)
        ref.text_smooth_scale = st.to(device,dtype)
        ref.vision_smooth_scale = sv.to(device,dtype)
        ref.q_weight = quantizer(4)(linear.weight * ref.text_smooth_scale)
        ref.Lv = record["left"][:,:rank].contiguous().to(device,dtype) if rank else None
        ref.Rv = record["right"][:rank].contiguous().to(device,dtype) if rank else None
        # The released inference forward exclusively reads q_weight.
        ref.weight = None
        self.ref = ref
        self.tokens = tokens

    def forward(self, x):
        mask = self.tokens.visual
        masks = None
        if mask is not None:
            vision = mask[...,None].expand_as(x)
            masks = (None, vision, ~vision)
        return self.ref.forward_mas_infer(x, masks)
