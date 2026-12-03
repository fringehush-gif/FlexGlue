import unittest
from types import SimpleNamespace

import torch

from flexglue import FlexGlue


class SparseDistancePolicyTest(unittest.TestCase):
    def setUp(self):
        self.model = FlexGlue(
            weights=None,
            describe=False,
            input_dim=4,
            descriptor_dim=8,
            search_dim=4,
            num_heads=2,
            n_layers=0,
            mp=None,
        ).eval()
        self.data0 = {
            "features": torch.zeros(1, 4, 2, 4),
            "image_size": torch.tensor([[128, 32]]),
            "keypoints": torch.tensor([[[32.0, 16.0]]]),
        }
        self.data1 = {
            "features": torch.zeros(1, 4, 4, 2),
            "image_size": torch.tensor([[32, 128]]),
            "keypoints": torch.tensor([[[16.0, 32.0]]]),
        }
        for data in (self.data0, self.data1):
            data["resized_size"] = self.model.resized_size(
                data["features"], data["image_size"]
            )

    def test_sparse_metric_and_strict_threshold(self):
        pred = {
            "p2d0_i1": torch.tensor([[[20.0, 32.0]]]),
            "p2d1_i0": torch.tensor([[[32.0, 16.0]]]),
            "confidence0": torch.ones(1, 1),
            "confidence1": torch.ones(1, 1),
            "valid0": torch.ones(1, 1, dtype=torch.bool),
            "valid1": torch.ones(1, 1, dtype=torch.bool),
        }
        for gemm, exact in ((True, False), (True, True), (False, False)):
            for threshold, expected in (
                (None, 0),
                (0.0, 0),
                (-1.0, 0),
                (float("nan"), 0),
                (1.0, -1),
                (1.1, 0),
                (torch.tensor(0.0), -1),
                (torch.tensor(-1.0), -1),
                (torch.tensor(float("nan")), -1),
                (torch.tensor(float("inf")), 0),
            ):
                with self.subTest(gemm=gemm, exact=exact, threshold=threshold):
                    conf = SimpleNamespace(
                        gemm_nn=gemm,
                        exact_nn=exact,
                        filter_threshold=0.0,
                        max_distance_px=threshold,
                    )
                    result = self.model.sparse_matches(
                        pred, self.data0, self.data1, conf
                    )
                    self.assertEqual(result["matches0"].item(), expected)
                    self.assertEqual(result["matches1"].item(), expected)
                    for i in (0, 1):
                        self.assertEqual(
                            result[f"matching_scores{i}"].item(), float(expected >= 0)
                        )
