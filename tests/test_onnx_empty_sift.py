"""SIFT returns an indexable xy array even when it detects no points."""

import importlib.util
import unittest
from pathlib import Path

import cv2
import numpy as np


class ONNXEmptySiftTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if importlib.util.find_spec("onnxruntime") is None:
            raise unittest.SkipTest("optional dependency onnxruntime is unavailable")
        spec = importlib.util.spec_from_file_location(
            "flexglue_onnx_empty_sift",
            Path(__file__).resolve().parents[1] / "onnx" / "match_pair.py",
        )
        cls.example = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.example)

    def setUp(self):
        threads = cv2.getNumThreads()
        cv2.setNumThreads(1)
        self.addCleanup(cv2.setNumThreads, threads)

    def test_blank_image_returns_xy_array(self):
        image = np.zeros((16, 24, 3), dtype=np.float32)
        image.setflags(write=False)
        points = self.example.detect_keypoints(image, 32)
        self.assertEqual(points.shape, (0, 2))
        self.assertEqual(points.dtype, np.float32)
        np.testing.assert_array_equal(points[:, 0], np.empty(0, np.float32))
        self.assertFalse(image.flags.writeable)
        self.assertFalse(image.any())


if __name__ == "__main__":
    unittest.main()
