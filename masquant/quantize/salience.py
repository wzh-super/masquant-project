"""Image-token salience for one unpadded Qwen2.5-VL calibration sample."""

import math

import torch
import torch.nn.functional as F
from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import apply_multimodal_rotary_pos_emb, repeat_kv


def normalized_weights(score, gamma):
    mean = score.mean()
    normalized = torch.where(mean > 1e-12, score / mean.clamp_min(1e-12), torch.ones_like(score))
    return (1 - gamma) + gamma * normalized.clamp_max(5)


@torch.no_grad()
def salience_weights(attn, hidden, position_embeddings, image_mask, previous, gamma):
    image = image_mask.flatten().nonzero(as_tuple=True)[0]
    if not image.numel():
        return hidden.new_empty(0, dtype=torch.float32), None

    length = hidden.shape[1]
    positions = torch.arange(length, device=hidden.device)
    queries = positions[image[-1] + 1:]
    if not queries.numel():
        score = hidden[0, image].float().norm(dim=-1)
    else:
        def project(linear):
            # Use the projection weights without triggering its whitening hook.
            x = F.linear(hidden, linear.weight, linear.bias)
            return x.view(1, length, -1, attn.head_dim).transpose(1, 2)

        q, k = apply_multimodal_rotary_pos_emb(
            project(attn.q_proj), project(attn.k_proj), *position_embeddings, attn.rope_scaling["mrope_section"]
        )
        k = repeat_kv(k, attn.num_key_value_groups).float().transpose(-1, -2)
        score = hidden.new_zeros(image.numel(), dtype=torch.float32)
        with torch.autocast(hidden.device.type, enabled=False):
            for chunk in queries.split(32):
                logits = q[:, :, chunk].float() @ k / math.sqrt(attn.head_dim)
                logits.masked_fill_(positions > chunk[:, None], -torch.inf)
                score += logits.softmax(-1).index_select(-1, image).sum((0, 1, 2))
        score /= q.shape[1] * queries.numel()

    if previous is not None:
        score = 0.5 * (previous + score)
    return normalized_weights(score, gamma), score
