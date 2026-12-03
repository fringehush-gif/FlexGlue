"""Check PNG decoding and the pixel buffer handed to native SIFT."""

import importlib.util
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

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

    def test_png_reader_returns_normalized_float32_rgb(self):
        bgr = np.array([[[0, 127, 255], [240, 1, 7]]], dtype=np.uint8)
        with tempfile.TemporaryDirectory() as tmp:
            path = str(Path(tmp) / "colors.png")
            self.assertTrue(cv2.imwrite(path, bgr))
            actual = self.example.read_image(path)
        self.assertEqual(actual.dtype, np.float32)
        np.testing.assert_array_equal(actual, bgr[..., ::-1].astype(np.float32) / 255)

    def test_sift_rounds_fractional_pixels_without_changing_caller_storage(self):
        rng = np.random.default_rng(20261122)
        backing = rng.integers(0, 255, (256, 320, 3), dtype=np.uint8).astype(np.float32)
        backing = (backing + 0.75) / 255
        image = backing[::2, ::-1]
        image.setflags(write=False)
        before = backing.copy()
        pixels = np.rint(image * 255).astype(np.uint8)
        gray = cv2.cvtColor(pixels, cv2.COLOR_RGB2GRAY)
        sift = cv2.SIFT_create(nfeatures=32)
        with patch.object(self.example.cv2, "SIFT_create") as create:
            detect = create.return_value.detect
            detect.side_effect = sift.detect
            points = self.example.detect_keypoints(image, 32)
        np.testing.assert_array_equal(detect.call_args.args[0], gray)
        self.assertGreater(len(points), 0)
        self.assertFalse(image.flags.writeable)
        np.testing.assert_array_equal(backing, before)


if __name__ == "__main__":
    unittest.main()
