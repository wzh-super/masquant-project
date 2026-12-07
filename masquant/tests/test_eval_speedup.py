import tempfile
import unittest
from unittest.mock import Mock, patch

import torch
from torch import nn

from models.vision_cache import VisionCache
from quantize.fast_aq import fake_quant
from quantize.quantizer import FAST_AQ_BITS, UniformAffineQuantizer


class VisionCacheTests(unittest.TestCase):
    def test_round_trip_and_key(self):
        visual = nn.Linear(4, 3).bfloat16()
        pixels = torch.arange(16, dtype=torch.bfloat16).reshape(4, 4)
        grid = torch.tensor([[1, 2, 2]])
        encode = Mock(return_value=visual(pixels))
        with tempfile.TemporaryDirectory() as directory:
            cache = VisionCache(directory, "qwen", visual, "sdpa")
            expected = cache.get_or_encode(pixels, grid, encode)
            reader = VisionCache(directory, "qwen", visual, "sdpa")
            actual = reader.get_or_encode(pixels.clone(), grid.clone(), encode)
            encode.assert_called_once()
            self.assertEqual(actual.device, expected.device)
            self.assertEqual(actual.dtype, expected.dtype)
            self.assertTrue(torch.equal(actual.view(torch.int16), expected.view(torch.int16)))

            key = reader.key(pixels, grid)
            self.assertNotEqual(reader.key(pixels + 1, grid), key)
            self.assertNotEqual(reader.key(pixels, grid.flip([-1])), key)
            self.assertNotEqual(reader.key(pixels.view(torch.float16), grid), key)
            with torch.no_grad():
                visual.bias.add_(1)
            self.assertNotEqual(VisionCache(directory, "qwen", visual, "sdpa").key(pixels, grid), key)


@unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
class FastAQTests(unittest.TestCase):
    @torch.no_grad()
    def test_decoder_activations_match_pytorch(self):
        rng = torch.Generator(device="cuda").manual_seed(21)
        x = torch.randn((1, 743, 2048), dtype=torch.bfloat16, device="cuda", generator=rng)
        for bits in FAST_AQ_BITS:
            options = dict(n_bits=bits, symmetric=True, group_size=0, dynamic_method="per_token")
            with patch.dict("os.environ", FAST_AQ="0"):
                expected = UniformAffineQuantizer(**options).eval()(x)
            with patch.dict("os.environ", FAST_AQ="1"), patch("quantize.fast_aq.fake_quant", wraps=fake_quant) as fused:
                actual = UniformAffineQuantizer(**options).eval()(x)
                fused.assert_called_once_with(x, bits)
            self.assertTrue(torch.equal(actual.view(torch.int16), expected.view(torch.int16)))
