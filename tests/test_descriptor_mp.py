import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from descriptor_fixture import TinyBackbone, TinyHead, descriptor_state
from torch.nn import functional as F

from flexglue import FlexGlue
from flexglue.descriptor import DINOv3Descriptor

MATCHER = dict(input_dim=8, descriptor_dim=8, search_dim=4, num_heads=2, n_layers=0)


def direct_features(descriptor, image, resident):
    normalized = (image - descriptor.mean) / descriptor.std
    if resident:
        normalized = normalized.to(descriptor.backbone.conv.weight.dtype)
    features = descriptor.head(descriptor.backbone(normalized))
    if resident:
        return features.to(descriptor.descriptor_head.weight.dtype)
    return features


class DescriptorPrecisionTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = str(Path(directory.name) / "weights.pth")
        matcher = FlexGlue(weights=None, describe=False, **MATCHER)
        state = descriptor_state()
        state.update({f"matcher.{k}": v for k, v in matcher.state_dict().items()})
        torch.save(state, self.path)
        self.image = torch.linspace(0, 1, 3 * 32 * 32).reshape(1, 3, 32, 32)
        self.keypoints = torch.tensor([[[8.5, 8.5], [24.5, 24.5]]])
        for name, module in (("ConvNeXt", TinyBackbone), ("LinearConvHead", TinyHead)):
            patcher = patch(f"flexglue.descriptor.{name}", module)
            patcher.start()
            self.addCleanup(patcher.stop)

    def build(self, mp="float16"):
        return DINOv3Descriptor(weights=self.path, resize=(32, 32), mp=mp).eval()

    def check_description(self, descriptor, image, resident):
        expected = direct_features(descriptor, image, resident)
        keypoints = self.keypoints.to(image)
        pred = descriptor.describe(image, keypoints=keypoints, resize=(32, 32))
        torch.testing.assert_close(pred["features"], expected, rtol=0, atol=0)
        # The fixture has one feature cell per pixel. Sample two cell centres.
        sampled = expected[:, :, (8, 24), (8, 24)].transpose(1, 2)
        sparse = F.normalize(descriptor.descriptor_head(sampled), dim=-1)
        torch.testing.assert_close(pred["descriptors"], sparse, rtol=0, atol=0)

    def test_matcher_loads_descriptor_in_requested_precision(self):
        for mp, dtype in ((None, torch.float32), ("float16", torch.float16)):
            with self.subTest(mp=mp):
                model = FlexGlue(weights=self.path, describe_mp=mp, **MATCHER).eval()
                descriptor = model.descriptor
                self.assertEqual(descriptor.backbone.conv.weight.dtype, dtype)
                self.assertEqual(descriptor.head.conv.weight.dtype, dtype)
                self.assertEqual(descriptor.mean.dtype, torch.float32)
                self.assertEqual(descriptor.std.dtype, torch.float32)
                self.assertEqual(descriptor.descriptor_head.weight.dtype, torch.float32)
                self.check_description(descriptor, self.image, resident=mp is not None)
        with self.assertRaisesRegex(KeyError, "Fixed at construction"):
            model.resolve_conf({"describe_mp": None})

    def test_invalid_precision_fails_for_both_constructors(self):
        with self.assertRaisesRegex(ValueError, "descriptor mp"):
            self.build("bfloat16")
        with self.assertRaisesRegex(ValueError, "describe_mp"):
            FlexGlue(weights=None, describe=False, describe_mp="bfloat16", **MATCHER)

    def test_external_autocast_preserves_default_and_resident_encode(self):
        try:
            with torch.autocast("cpu", dtype=torch.bfloat16):
                probe = F.conv2d(torch.zeros(1, 3, 2, 2), torch.zeros(4, 3, 1, 1))
        except (RuntimeError, NotImplementedError) as exc:
            self.skipTest(f"CPU bfloat16 autocast convolution unavailable: {exc}")
        if probe.dtype != torch.bfloat16:
            self.skipTest("CPU convolution did not activate bfloat16 autocast")
        for mp, dtype in ((None, torch.bfloat16), ("float16", torch.float32)):
            with self.subTest(mp=mp):
                descriptor = self.build(mp)
                with torch.autocast("cpu", dtype=torch.bfloat16):
                    actual = descriptor.encode(self.image)
                    expected = direct_features(descriptor, self.image, mp is not None)
                self.assertEqual(actual.dtype, dtype)
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_float_and_double_transforms_reach_dense_and_sparse_outputs(self):
        for transform, dtype in (("float", torch.float32), ("double", torch.float64)):
            with self.subTest(transform=transform):
                descriptor = getattr(self.build(), transform)()
                self.check_description(descriptor, self.image.to(dtype), resident=True)

    def test_half_transform_keeps_half_encode_output(self):
        image = self.image.half()
        try:
            F.conv2d(image, torch.zeros(4, 3, 1, 1, dtype=image.dtype))
        except RuntimeError as exc:
            self.skipTest(f"CPU float16 convolution unavailable: {exc}")
        descriptor = self.build().half()
        actual = descriptor.encode(image)
        self.assertEqual(actual.dtype, torch.float16)
        expected = direct_features(descriptor, image, resident=True)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
