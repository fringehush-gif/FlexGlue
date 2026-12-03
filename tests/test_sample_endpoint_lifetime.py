"""Full-materialization oracle for delayed sampled coordinates."""

import unittest
from types import SimpleNamespace

import torch

from flexglue import FlexGlue
from flexglue.utils import ops


def reference(pred, data0, data1, conf):
    data, endpoints, scores = (data0, data1), ([], []), []
    for i, j in ((0, 1), (1, 0)):
        target = pred[f"dense_p2d{i}_i{j}"]
        source = ops.denormalize_keypoints(
            ops.grid_sources(target), data[i]["image_size"]
        )
        pair = (source.flatten(1, 2), target.flatten(1, 2))
        endpoints[0].append(pair[i])
        endpoints[1].append(pair[j])
        scores.append(pred[f"dense_confidence{i}"].flatten(1))
    k0, k1 = (torch.cat(v, 1) for v in endpoints)
    scores = torch.cat(scores, 1)
    weights = scores
    if conf.kde_balance:
        weights = ops.kde_weights(
            pred["dense_p2d0_n1"], pred["dense_p2d1_n0"], scores, conf.max_num_samples
        )
    idx, xy = ops.sample_cells(weights, conf.max_num_samples)
    return ops.identity_matches(
        k0.gather(1, xy), k1.gather(1, xy), scores.gather(1, idx), conf.filter_threshold
    )


def inputs(shapes=((3, 5), (4, 7)), *, dtype=torch.float32, batch=2):
    pred, data = {}, []
    generator = torch.Generator().manual_seed(19)
    for i, (h, w) in enumerate(shapes):
        target = torch.randn(batch, h, w + 1, 2, dtype=dtype, generator=generator)
        target = target[:, :, :w]  # Row gaps block a spatial view.
        pred[f"dense_p2d{i}_i{1-i}"] = target
        pred[f"dense_p2d{i}_n{1-i}"] = target.float().clamp(-1, 1)
        pred[f"dense_confidence{i}"] = torch.linspace(
            0.05, 0.95, batch * h * w, dtype=torch.float32
        ).reshape(batch, h, w)
        size = [[1537 + 211 * i + 83 * j, 1023 + 97 * i + 39 * j] for j in range(batch)]
        data.append({"image_size": torch.tensor(size, dtype=dtype).reshape(batch, 2)})
    return pred, data


def options(kde_balance=False, max_num_samples=7):
    return SimpleNamespace(
        kde_balance=kde_balance, max_num_samples=max_num_samples, filter_threshold=0.1
    )


def sample(pred, data0, data1, conf):
    return FlexGlue.sample_matches(None, pred, data0, data1, conf)


class SampleEndpointsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        old = torch.get_num_threads()
        torch.set_num_threads(1)
        cls.addClassCleanup(torch.set_num_threads, old)

    def setUp(self):
        self.addCleanup(torch.set_rng_state, torch.get_rng_state())

    def compare(self, pred, data, conf):
        torch.manual_seed(81)
        expected = reference(pred, *data, conf)
        rng = torch.get_rng_state()
        torch.manual_seed(81)
        actual = sample(pred, *data, conf)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        self.assertTrue(torch.equal(torch.get_rng_state(), rng))
        return actual

    def test_strided_endpoints_and_capped_count(self):
        pred, data = inputs()
        out = self.compare(pred, data, options(max_num_samples=1000))
        self.assertEqual(out["matches0"].shape, (2, 43))
        self.assertTrue((out["matches0"] == -1).any())
        self.assertTrue((out["matches0"] >= 0).any())

    def test_kde_preserves_seeded_outputs_and_rng(self):
        pred, data = inputs()
        out = self.compare(pred, data, options(kde_balance=True, max_num_samples=13))
        self.assertTrue((out["matches0"] >= 0).any())

    def test_mixed_direction_dtypes(self):
        old = torch.get_default_dtype()
        self.addCleanup(torch.set_default_dtype, old)
        torch.set_default_dtype(torch.float64)
        pred, data = inputs()
        pred["dense_p2d0_i1"] = pred["dense_p2d0_i1"].to(torch.float16)
        pred["dense_p2d1_i0"] = pred["dense_p2d1_i0"].to(torch.bfloat16)
        data[0]["image_size"] = data[0]["image_size"].to(torch.int64)
        data[1]["image_size"] = data[1]["image_size"].to(torch.float64)
        self.compare(pred, data, options())

    def test_empty_direction_and_batch(self):
        for shapes in (((0, 3), (2, 5)), ((2, 3), (4, 0))):
            with self.subTest(shapes=shapes):
                pred, data = inputs(shapes)
                self.compare(pred, data, options())
        pred, data = inputs(batch=0)
        self.compare(pred, data, options())

    def test_malformed_endpoint_metadata_refuses_before_draw(self):
        for kde in (False, True):
            for missing in (False, True):
                with self.subTest(kde=kde, missing=missing):
                    pred, data = inputs()
                    if missing:
                        del data[0]["image_size"]
                        error, message = KeyError, "image_size"
                    else:
                        data[0]["image_size"] = torch.ones(2, 3)
                        error, message = RuntimeError, "shape|size"
                    rng = torch.get_rng_state()
                    with self.assertRaisesRegex(error, message):
                        sample(pred, *data, options(kde_balance=kde))
                    self.assertTrue(torch.equal(torch.get_rng_state(), rng))

    def test_gradients(self):
        pred, data = inputs(dtype=torch.float64)
        conf = options(max_num_samples=13)
        gradients = []
        for function in (reference, sample):
            p = {k: v.detach().clone().requires_grad_(True) for k, v in pred.items()}
            d = [
                {"image_size": x["image_size"].clone().requires_grad_(True)}
                for x in data
            ]
            torch.manual_seed(81)
            out = function(p, *d, conf)
            loss = sum(
                out[k].square().sum()
                for k in ("keypoints0", "keypoints1", "matching_scores0")
            )
            variables = list(p.values()) + [x["image_size"] for x in d]
            gradients.append(torch.autograd.grad(loss, variables, allow_unused=True))
        torch.testing.assert_close(gradients[0], gradients[1], rtol=1e-12, atol=1e-10)


if __name__ == "__main__":
    unittest.main()
