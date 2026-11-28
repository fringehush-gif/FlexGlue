"""Match-image publication reports success only after a successful write."""

import contextlib
import importlib.util
import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np


class ONNXMatchWriteTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if importlib.util.find_spec("onnxruntime") is None:
            raise unittest.SkipTest("optional dependency onnxruntime is unavailable")
        spec = importlib.util.spec_from_file_location(
            "flexglue_onnx_match_write",
            Path(__file__).resolve().parents[1] / "onnx" / "match_pair.py",
        )
        cls.example = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.example)

    def draw_empty_matches(self, path):
        image0 = np.full((8, 12, 3), 0.25, dtype=np.float32)
        image1 = np.full((12, 6, 3), 0.75, dtype=np.float32)
        self.example.draw_matches(
            image0,
            image1,
            np.empty((0, 2), dtype=np.float32),
            np.empty((0, 2), dtype=np.float32),
            np.empty((0, 2), dtype=np.int64),
            np.empty(0, dtype=np.float32),
            path,
        )

    def test_failed_write_does_not_report_success_or_create_parent(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "missing" / "matches.png"
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                with self.assertRaises(OSError) as raised:
                    self.draw_empty_matches(path)
            self.assertIn(str(path), str(raised.exception))
            self.assertEqual(output.getvalue(), "")
            self.assertFalse(path.parent.exists())

    def test_native_write_exception_is_preserved(self):
        error = cv2.error("fixture encoder failure")
        output = io.StringIO()
        with patch.object(cv2, "imwrite", side_effect=error):
            with contextlib.redirect_stdout(output):
                with self.assertRaises(cv2.error) as raised:
                    self.draw_empty_matches(Path("unused.png"))
        self.assertIs(raised.exception, error)
        self.assertEqual(output.getvalue(), "")

    def test_successful_write_reports_saved_image(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "matches.png"
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                self.draw_empty_matches(path)
            decoded = cv2.imread(str(path))
            self.assertIsNotNone(decoded)
            self.assertEqual(decoded.shape, (12, 18, 3))
            np.testing.assert_array_equal(decoded[:8, :12], 64)
            np.testing.assert_array_equal(decoded[:, 12:], 191)
            np.testing.assert_array_equal(decoded[8:, :12], 0)
            self.assertEqual(output.getvalue(), f"Saved the matches to {path}\n")


if __name__ == "__main__":
    unittest.main()
