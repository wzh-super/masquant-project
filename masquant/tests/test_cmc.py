import unittest

import torch

from quantize.quantizer import UniformAffineQuantizer, quantize_factors
from quantize.svd_utils import activation_projection, allocate_ranks, cmc_target, fixed_rank


class VisionCmcTests(unittest.TestCase):
    def test_factor_quantization(self):
        left = torch.diag(torch.tensor([1., 16., 0.]))
        right = torch.diag(torch.tensor([4., 1., 0.]))
        l16, r16 = quantize_factors(left, right, 16)
        self.assertIs(l16, left)
        self.assertIs(r16, right)

        # These columns are exactly representable at two bits, isolating the balance step.
        balanced_l, balanced_r = quantize_factors(left, right, 2)
        torch.testing.assert_close(balanced_l @ balanced_r, left @ right)
        torch.testing.assert_close(balanced_l.norm(dim=0), balanced_r.norm(dim=1))

        rng = torch.Generator().manual_seed(47)
        left = torch.randn(64, 8, generator=rng).bfloat16()
        left[0] *= 16
        right = torch.randn(8, 32, generator=rng).bfloat16()
        product = left.float() @ right.float()

        def relative_error(bits):
            lq, rq = quantize_factors(left, right, bits)
            return (lq.float() @ rq.float() - product).norm() / product.norm()

        error8 = relative_error(8)
        self.assertLess(error8, 0.04)
        self.assertLess(error8, relative_error(4))

    def test_rank_allocation(self):
        shapes = {"query": (64, 64), "key": (64, 32), "up": (64, 120)}
        costs = {name: sum(shape) for name, shape in shapes.items()}
        fixed = {name: fixed_rank(0.1, min(shape)) for name, shape in shapes.items()}
        spectra = {name: torch.ones(min(shape)) for name, shape in shapes.items()}
        importance = {"key": 1.0, "query": 0.1, "up": 0.01}
        ranks, used, budget = allocate_ranks(spectra, importance, fixed, costs)

        self.assertEqual(ranks, {"query": 64, "key": 32, "up": 8})
        self.assertEqual(budget, 32 * sum(costs.values()))
        self.assertEqual(used, sum(rank * costs[name] for name, rank in ranks.items()))
        self.assertLessEqual(used, budget)
        self.assertLess(budget - used, 4 * costs["up"])

    def setUp(self):
        rng = torch.Generator().manual_seed(47)
        self.x = torch.randn(96, 12, generator=rng, dtype=torch.float64)
        self.vision = torch.randn(8, 12, generator=rng, dtype=torch.float64)
        self.text = torch.randn(8, 12, generator=rng, dtype=torch.float64)

    def target(self, quantized):
        projection = activation_projection(self.x.T @ self.x, self.x.T @ quantized)
        return cmc_target(self.vision, self.text, projection)

    def test_identity_activations_recover_weight_target(self):
        identity = UniformAffineQuantizer(n_bits=16, dynamic_method="per_token")
        self.assertTrue(torch.equal(self.target(identity(self.x)), (self.vision - self.text).T))

    def test_activation_target_reduces_full_rank_residual(self):
        quantizer = UniformAffineQuantizer(n_bits=3, symmetric=True, dynamic_method="per_token")
        quantized = quantizer(self.x)
        residual = self.x @ self.vision.T - quantized @ self.text.T
        original = (self.vision - self.text).T
        self.assertLess((residual - self.x @ self.target(quantized)).norm(),
                        (residual - self.x @ original).norm())
