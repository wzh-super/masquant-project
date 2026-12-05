# coding=utf-8 
# Copyright (c) 2025, Alibaba Cloud and its affiliates;
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at

#   http://www.apache.org/licenses/LICENSE-2.0

# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import torch
from torch.nn import functional as F
from tqdm import tqdm
from quantize.int_linear import QuantLinear
from quantize.quantizer import CMC_FACTOR_BITS_OFF, quantize_factors


def set_adapters(module, adapters, name, bits):
    def load_pair(modality):
        pair = adapters[modality][name]
        return quantize_factors(pair["L"].to(module.weight), pair["R"].to(module.weight), bits)

    module.Lv, module.Rv = load_pair("vision")
    module.La, module.Ra = load_pair("audio") if "audio" in adapters else (None, None)


@torch.no_grad()
def vision_adapter_importance(model, adapters, dataloader, image_token_id):
    device = next(model.parameters()).device
    samples = []
    remaining = 16
    for batch in dataloader:
        inputs = {key: value.to(device) for key, value in batch.items()}
        ids = inputs["input_ids"][:remaining]
        positions = torch.arange(ids.shape[1], device=device)
        last_image = torch.where(ids == image_token_id, positions, -1).amax(dim=1, keepdim=True)
        text = (last_image >= 0) & (positions > last_image) & inputs["attention_mask"][:remaining].bool()
        for attr in ("audio_token_id", "video_token_id"):
            token_id = getattr(model.config, attr, None)
            if token_id is not None:
                text &= ids != token_id
        samples.append((inputs, text))
        remaining -= ids.shape[0]
        if not remaining:
            break

    def log_probs(inputs, text):
        logits = model(**inputs, use_cache=False).logits[:text.shape[0]]
        return logits[text].log_softmax(dim=-1, dtype=torch.float64)

    reference = [log_probs(inputs, text).cpu() for inputs, text in samples]
    token_count = sum(len(probs) for probs in reference)
    if not token_count:
        raise ValueError("Dynamic CMC needs calibration text after an image token")
    importance = {}
    for name in tqdm(adapters, desc="Probing vision adapters"):
        module = model.get_submodule(name)
        left = module.Lv
        module.Lv = None
        try:
            divergence = torch.zeros((), device=device, dtype=torch.float64)
            for (inputs, text), full in zip(samples, reference):
                ablated = log_probs(inputs, text)
                divergence += F.kl_div(ablated, full.to(device), log_target=True, reduction="sum")
            importance[name] = (divergence / token_count).clamp_min(0).item()
        finally:
            module.Lv = left
    return importance


def mas_quantize_model(
        model, low_rank_adapters, text_scales, vision_scales, audio_scales, args, factor_bits=CMC_FACTOR_BITS_OFF
):
    dev = 'cuda'
    if "omni" in args.model.lower():
        layers = model.model.layers
        from models.int_qwen_omni_layer import QuantQwenDecoderLayerV2
    else:
        layers = model.model.language_model.layers
        from models.int_qwen_vl_layer import QuantQwenDecoderLayerV2

    for i in range(len(layers)):
        layer = layers[i].to(dev)
        print(f"=== Start quantize layer {i} ===")
        if "omni" in args.model.lower():
            qlayer = QuantQwenDecoderLayerV2(model.config.text_config, layer, args, layer_idx=i)
        else:
            qlayer = QuantQwenDecoderLayerV2(model.config.text_config, layer, args, layer_idx=i) #vl模型
        qlayer = qlayer.to(dev)
        qlayer.set_quant_state(weight_quant=True, act_quant=True)
        layers[i] = qlayer
    filter_modules = ['visual', 'lm_head', 'audio']
    for name, m in model.named_modules():
        #复制低秩分支
        if isinstance(m, QuantLinear) and not any(f in name for f in filter_modules):
            if name in low_rank_adapters.get("vision", {}):
                set_adapters(m, low_rank_adapters, name, factor_bits)
            m.text_smooth_scale = text_scales[name]
            m.vision_smooth_scale = vision_scales[name]
            m.audio_smooth_scale = audio_scales[name]
            target_dtype = torch.bfloat16
            cur_dtype = m.weight.dtype
            m.q_weight = m.weight_quantizer(
                (m.weight.to(target_dtype) * m.text_smooth_scale).to(cur_dtype)) #real quant
    return model
