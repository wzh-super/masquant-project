import math
import unittest

import torch
from torch import nn
from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import apply_multimodal_rotary_pos_emb

from quantize.salience import normalized_weights, salience_weights


class SalienceTests(unittest.TestCase):
    def test_weight_formula(self):
        scores = torch.tensor([1.] * 9 + [91.])
        torch.testing.assert_close(normalized_weights(scores, 0), torch.ones_like(scores))
        # The mean is 10. The last normalized score is capped at 5 before blending.
        torch.testing.assert_close(normalized_weights(scores, 0.5), torch.tensor([0.55] * 9 + [3.]))

    def test_attention_mass_matches_direct_softmax(self):
        torch.manual_seed(7)
        length = 44
        attn = nn.Module()
        attn.head_dim = 6
        attn.num_key_value_groups = 2
        attn.rope_scaling = {"mrope_section": [1, 1, 1]}
        attn.q_proj = nn.Linear(24, 24)
        attn.k_proj = nn.Linear(24, 12)
        hidden = torch.randn(1, length, 24)
        angles = torch.randn(3, 1, length, 3).repeat(1, 1, 1, 2)
        positions = (angles.cos(), angles.sin())
        image = torch.tensor([1, 2, 5])
        mask = torch.zeros(1, length, dtype=torch.bool)
        mask[0, image] = True

        _, score = salience_weights(attn, hidden, positions, mask, None, 1)

        q = attn.q_proj(hidden).reshape(1, length, 4, 6).transpose(1, 2)
        k = attn.k_proj(hidden).reshape(1, length, 2, 6).transpose(1, 2)
        q, k = apply_multimodal_rotary_pos_emb(q, k, *positions, attn.rope_scaling["mrope_section"])
        k = k.repeat_interleave(2, dim=1)
        logits = q @ k.transpose(-1, -2) / math.sqrt(6)
        future = torch.ones(length, length, dtype=torch.bool).triu(1)
        probabilities = logits.masked_fill(future, -torch.inf).softmax(-1)
        expected = probabilities[0, :, image[-1] + 1:].index_select(-1, image).mean((0, 1))
        torch.testing.assert_close(score, expected)
