"""Generated CPU contracts for compiled-path allocation candidates."""
import unittest
from unittest.mock import patch

import torch

from flexglue import FlexGlue


def matcher():
    return FlexGlue(
        weights=None,
        describe=False,
        input_dim=4,
        descriptor_dim=8,
        search_dim=4,
        num_heads=2,
        n_layers=0,
        mp=None,
    ).eval()


class CompiledAllocationTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(47)
        self.model = matcher()
        self.features = torch.randn(1, 8, 2, 3)
        # Exercise the same dispatch without pretending an identity compiler is CUDA.
        with patch("torch.compile", side_effect=lambda fn, **kw: fn):
            self.model.compile(static_lengths=(4,))

    def test_compiled_buckets_own_queries_and_preserve_outputs(self):
        head = self.model.heads[0]
        real = head.compiled_forward
        for kind in ("exact", "strided", "padded"):
            with self.subTest(kind=kind):
                if kind == "exact":
                    points = torch.rand(1, 4, 2)
                elif kind == "strided":
                    points = torch.rand(1, 4, 4)[..., ::2]
                else:
                    points = torch.rand(1, 3, 2)
                with torch.no_grad():
                    # Compare the same static bucket computation as run_head,
                    # then slice to the original query count. A shorter head
                    # call can select different kernels and rounding.
                    padded = torch.nn.functional.pad(
                        points, (0, 0, 0, 4 - points.shape[1])
                    )
                    expected = tuple(
                        value[:, : points.shape[1]]
                        for value in head(padded, self.features, self.features)
                    )
                    with patch.object(head, "compiled_forward", wraps=real) as call:
                        actual = self.model.run_head(
                            0, points, self.features, self.features
                        )
                used = call.call_args.args[0]
                self.assertTrue(used.is_contiguous())
                self.assertEqual(used.shape[1], 4)
                self.assertNotEqual(used.data_ptr(), points.data_ptr())
                for left, right in zip(actual, expected):
                    torch.testing.assert_close(left, right, rtol=0, atol=0)

    def test_custom_compiled_head_can_mutate_its_exact_bucket(self):
        def shifted(_head, points, _cf_i, _cf_j):
            points.add_(1)
            return points, points[..., 0]

        model = matcher()
        head = model.heads[0]
        head.forward = shifted.__get__(head)
        real_compile = torch.compile
        with patch(
            "torch.compile",
            side_effect=lambda fn, **kw: real_compile(
                fn, backend="eager", fullgraph=kw["fullgraph"]
            ),
        ):
            model.compile(static_lengths=(4,))
        queries = torch.zeros(1, 4, 2)
        with torch.no_grad():
            positions, confidence = model.run_head(
                0, queries, self.features, self.features
            )
        torch.testing.assert_close(queries, torch.zeros_like(queries), rtol=0, atol=0)
        torch.testing.assert_close(
            positions, torch.ones_like(positions), rtol=0, atol=0
        )
        torch.testing.assert_close(
            confidence, torch.ones_like(confidence), rtol=0, atol=0
        )

    def test_exact_bucket_preserves_input_and_parameter_gradients(self):
        head = self.model.heads[0]
        p = torch.rand(1, 4, 2, requires_grad=True)
        a = self.features.detach().clone().requires_grad_()
        b = self.features.detach().clone().requires_grad_()
        params = tuple(head.parameters())
        direct = head(p, a, b)
        expected = torch.autograd.grad(
            sum(x.sum() for x in direct), (p, a, b, *params), allow_unused=True
        )
        actual = self.model.run_head(0, p, a, b)
        observed = torch.autograd.grad(
            sum(x.sum() for x in actual), (p, a, b, *params), allow_unused=True
        )
        for x, y in zip(observed, expected):
            self.assertEqual(x is None, y is None)
            if x is not None:
                torch.testing.assert_close(x, y, rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
