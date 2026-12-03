"""Exact-distance buffer reuse preserves the original sum and autodiff."""
import unittest
import warnings

import torch

from flexglue.utils import ops


def reference(x, y):
    return sum(
        (x[..., i, None] - y[..., i][:, None]).square() for i in range(x.shape[-1])
    )


class SquaredDistanceTest(unittest.TestCase):
    def test_values_and_input_ownership(self):
        torch.manual_seed(3)
        for dtype in (torch.float16, torch.bfloat16, torch.float32, torch.float64):
            for m, n, d in ((5, 7, 4), (0, 7, 4), (5, 0, 4), (5, 7, 1)):
                with self.subTest(dtype=dtype, shape=(m, n, d)):
                    x = torch.randn(2, d, m, dtype=dtype).transpose(1, 2)
                    y = torch.randn(2, d, n, dtype=dtype).transpose(1, 2)
                    x.requires_grad_()
                    y.requires_grad_()
                    before = x.clone(), y.clone()
                    actual, expected = ops.sq_dist(x, y), reference(x, y)
                    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                    torch.testing.assert_close((x, y), before, rtol=0, atol=0)
                    torch.testing.assert_close(
                        torch.autograd.grad(actual.sum(), (x, y)),
                        torch.autograd.grad(expected.sum(), (x, y)),
                        rtol=0,
                        atol=0,
                    )

    def test_empty_sum_and_special_values(self):
        self.assertEqual(ops.sq_dist(torch.empty(1, 2, 0), torch.empty(1, 3, 0)), 0)
        x = torch.tensor([[[0.0, -0.0], [float("inf"), float("nan")]]])
        y = torch.tensor([[[-0.0, 0.0], [float("inf"), 1.0]]])
        actual, expected = ops.sq_dist(x, y), reference(x, y)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0, equal_nan=True)
        torch.testing.assert_close(
            torch.signbit(actual[actual == 0]), torch.signbit(expected[expected == 0])
        )

    def test_nonzero_second_derivatives(self):
        torch.manual_seed(8)
        x = torch.randn(1, 4, 3, dtype=torch.float64, requires_grad=True)
        y = torch.randn(1, 5, 3, dtype=torch.float64, requires_grad=True)
        actual, expected = [
            torch.autograd.grad(fn(x, y).sum(), (x, y), create_graph=True)
            for fn in (ops.sq_dist, reference)
        ]
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        vx = torch.arange(1, x.numel() + 1, dtype=x.dtype).reshape_as(x) / 7
        vy = torch.arange(1, y.numel() + 1, dtype=y.dtype).reshape_as(y).square() / 13
        second = [
            torch.autograd.grad((g[0] * vx).sum() + (g[1] * vy).sum(), (x, y))
            for g in (actual, expected)
        ]
        self.assertTrue(any(bool(torch.count_nonzero(value)) for value in second[1]))
        torch.testing.assert_close(*second, rtol=0, atol=0)

    def test_vmap_jvp_and_fullgraph_eager(self):
        torch.manual_seed(9)
        x = torch.randn(3, 1, 4, 3)
        y = torch.randn(1, 5, 3)
        with warnings.catch_warnings(record=True) as seen:
            warnings.simplefilter("always")
            for inputs, dims in (((x, y), (0, None)), ((y, x), (None, 0))):
                torch.testing.assert_close(
                    torch.vmap(ops.sq_dist, in_dims=dims)(*inputs),
                    torch.vmap(reference, in_dims=dims)(*inputs),
                    rtol=0,
                    atol=0,
                )
        self.assertFalse(any("batching rule" in str(w.message).lower() for w in seen))
        tangents = torch.randn_like(x[0]), torch.randn_like(y)
        torch.testing.assert_close(
            torch.func.jvp(ops.sq_dist, (x[0], y), tangents),
            torch.func.jvp(reference, (x[0], y), tangents),
            rtol=0,
            atol=0,
        )
        compiled = torch.compile(ops.sq_dist, backend="eager", fullgraph=True)
        torch.testing.assert_close(
            compiled(x[0], y), reference(x[0], y), rtol=0, atol=0
        )
