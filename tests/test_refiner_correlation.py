import unittest

import torch
import torch.nn.functional as F

from flexglue.refiner import ConvRefiner, local_correlation


class NativeCorrelationTest(unittest.TestCase):
    def test_source_only_vmap_matches_values_and_gradients(self):
        torch.manual_seed(25)
        source = torch.randn(2, 1, 3, 4, 5, dtype=torch.float64).requires_grad_()
        target = torch.randn(1, 3, 4, 5, dtype=torch.float64)
        warp = torch.rand(1, 4, 5, 2, dtype=torch.float64) - 0.5

        def correlate(value):
            return local_correlation(value, target, warp, radius=1)

        expected = torch.stack([correlate(value) for value in source])
        actual = torch.vmap(correlate)(source)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        actual_grad = torch.autograd.grad(actual.sum(), source)[0]
        expected_grad = torch.autograd.grad(expected.sum(), source)[0]
        torch.testing.assert_close(actual_grad, expected_grad, rtol=0, atol=0)
        self.assertTrue(torch.count_nonzero(actual_grad).item())

    def test_refinement_accepts_one_or_four_logit_channels(self):
        torch.manual_seed(26)
        model = ConvRefiner(2, 2, 2, radius=1, hidden_blocks=0).eval()
        features = torch.randn(1, 3, 5, 2)
        warp = torch.rand(1, 3, 5, 2) - 0.5
        logits = torch.randn(1, 3, 5, 1)
        expanded = F.pad(logits, (0, 3))
        saved = expanded.clone()
        with torch.inference_mode():
            expected = model(features, features, warp, logits, (1.0, 1.0))
            actual = model(features, features, warp, expanded, (1.0, 1.0))
        for left, right in zip(actual, expected):
            torch.testing.assert_close(left, right, rtol=0, atol=0)
        torch.testing.assert_close(expanded, saved, rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
