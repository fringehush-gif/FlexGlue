import unittest

import cv2
import numpy as np
import torch

from flexglue.utils.preprocess import check_resize, resize_image, resize_tensor


class ResizeDimensionsTest(unittest.TestCase):
    def test_empty_resize_and_nonpositive_targets_are_rejected(self):
        for shape in ((0, 0), (0, 3), (3, 0)):
            with self.subTest(shape=shape):
                with self.assertRaisesRegex(ValueError, "dimensions"):
                    resize_tensor(torch.empty(1, 3, *shape), 32)
                with self.assertRaisesRegex(ValueError, "dimensions"):
                    resize_image(np.empty((*shape, 3), dtype=np.uint8), 32)
        for target in (0, -32, (0, 32), (32, -1)):
            with self.assertRaises(ValueError):
                check_resize(target)
            with self.subTest(image_target=target):
                with self.assertRaisesRegex(ValueError, "positive"):
                    resize_image(np.ones((4, 6, 3), dtype=np.uint8), target)
                with self.assertRaises(ValueError):
                    resize_tensor(torch.ones(1, 3, 4, 6), target)

    def test_scalar_resize_keeps_extreme_aspect_dimensions_positive(self):
        for shape in ((1, 4096), (4096, 1), (1, 4096, 3), (4096, 1, 3)):
            image = np.arange(np.prod(shape), dtype=np.uint8).reshape(shape)
            before = image.copy()
            for target in (1, 512):
                with self.subTest(shape=shape, target=target):
                    actual, scale = resize_image(image, target)
                    height = 1 if shape[0] == 1 else target
                    width = 1 if shape[1] == 1 else target
                    expected = cv2.resize(
                        image, (width, height), interpolation=cv2.INTER_AREA
                    )
                    np.testing.assert_array_equal(actual, expected)
                    self.assertEqual(actual.shape[:2], (height, width))
                    self.assertEqual(scale, (width / shape[1], height / shape[0]))
                    np.testing.assert_array_equal(image, before)

    def test_valid_resize_pixels_and_geometry(self):
        image = np.arange(4 * 6 * 3, dtype=np.uint8).reshape(4, 6, 3)
        for size, target in ((3, (2, 3)), ((3, 5), (3, 5)), ([3, 5], (3, 5))):
            with self.subTest(size=size):
                actual, scale = resize_image(image, size)
                h, w = target
                expected = cv2.resize(image, (w, h), interpolation=cv2.INTER_AREA)
                np.testing.assert_array_equal(actual, expected)
                self.assertEqual(scale, (w / 6, h / 4))
        tensor = torch.arange(24, dtype=torch.float32).reshape(1, 1, 4, 6)
        for size, target in ((4, (2, 4)), ((3, 5), (3, 5))):
            with self.subTest(tensor_size=size):
                actual = resize_tensor(tensor, size)
                expected = torch.nn.functional.interpolate(
                    tensor, target, mode="bilinear", align_corners=False
                )
                self.assertTrue(torch.equal(actual, expected))


if __name__ == "__main__":
    unittest.main()
