"""Owned image buffers preserve nonempty SIFT values and caller storage."""

import importlib.util
import unittest
from pathlib import Path

import cv2
import numpy as np


class ONNXImageBuffersTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if importlib.util.find_spec("onnxruntime") is None:
            raise unittest.SkipTest("optional dependency onnxruntime is unavailable")
        spec = importlib.util.spec_from_file_location(
            "flexglue_onnx_image_buffers",
            Path(__file__).resolve().parents[1] / "onnx" / "match_pair.py",
        )
        cls.example = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.example)

    def setUp(self):
        threads = cv2.getNumThreads()
        cv2.setNumThreads(1)
        self.addCleanup(cv2.setNumThreads, threads)

    def test_textured_image_keeps_keypoints_and_input_storage(self):
        rng = np.random.default_rng(20261122)
        backing = rng.integers(0, 256, (256, 320, 3), dtype=np.uint8)
        backing = backing.astype(np.float32) / 255
        image = backing[::2, ::-1]
        image.setflags(write=False)
        before = backing.copy()
        strides = image.strides

        # Reference the unchanged conversion, sorting and half-pixel convention.
        gray = cv2.cvtColor((image * 255).round().astype(np.uint8), cv2.COLOR_RGB2GRAY)
        keypoints = cv2.SIFT_create(nfeatures=32).detect(gray, None)
        keypoints = sorted(keypoints, key=lambda point: -point.response)
        expected = np.array([point.pt for point in keypoints], dtype=np.float32)
        self.assertGreater(len(expected), 0)
        _, first = np.unique(expected, axis=0, return_index=True)
        expected = expected[np.sort(first)][:32] + 0.5

        actual = self.example.detect_keypoints(image, 32)
        np.testing.assert_array_equal(actual, expected)
        self.assertEqual(actual.dtype, np.float32)
        self.assertEqual(actual.shape[1], 2)
        self.assertEqual(image.strides, strides)
        self.assertFalse(image.flags.writeable)
        np.testing.assert_array_equal(backing, before)
        self.assertEqual(self.example.detect_keypoints(image, 0).shape, (0, 2))


if __name__ == "__main__":
    unittest.main()
