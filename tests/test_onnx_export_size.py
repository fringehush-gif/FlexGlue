"""Export sizes must preserve the requested descriptor coordinate frame."""

import contextlib
import importlib.util
import io
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from onnx_test_utils import load_export
from torch import nn

from flexglue import FlexGlue
from flexglue.descriptor import ConvNeXt, DINOv3Descriptor, LinearConvHead


def small_descriptor():
    # Use the actual encode method and spatial operations without a checkpoint.
    descriptor = DINOv3Descriptor.__new__(DINOv3Descriptor)
    nn.Module.__init__(descriptor)
    descriptor.backbone = ConvNeXt(depths=(1, 1, 1, 1), dims=(8, 16, 24, 32))
    descriptor.head = LinearConvHead(in_dims=(8, 16, 24, 32), dim=16, out_dim=256)
    descriptor.register_buffer(
        "mean", torch.tensor([0.485, 0.456, 0.406])[:, None, None]
    )
    descriptor.register_buffer(
        "std", torch.tensor([0.229, 0.224, 0.225])[:, None, None]
    )
    return descriptor


class ExportSizeTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        for name in ("onnx", "onnxscript", "onnxruntime"):
            if importlib.util.find_spec(name) is None:
                raise unittest.SkipTest(f"optional dependency {name} is unavailable")
        import onnxruntime as ort

        ort.disable_telemetry_events()
        cls.export = load_export()

    def test_invalid_sizes_refuse_before_model_or_file_changes(self):
        descriptor = nn.Identity()
        matcher = SimpleNamespace(stride=FlexGlue.stride)
        invalid = (
            (33, 40),
            (32, 41),
            (32,),
            (32, 40, 8),
            (0, 32),
            (-8, 32),
            (True, 32),
            (32.0, 40),
            None,
        )
        with (
            tempfile.TemporaryDirectory() as temporary,
            patch.object(self.export.copy, "deepcopy") as copy_model,
            patch.object(torch.onnx, "export") as write,
        ):
            path = Path(temporary) / "model.onnx"
            path.write_bytes(b"existing graph")
            for size in invalid:
                with self.subTest(size=size, export="dummy_matcher_inputs"):
                    with self.assertRaisesRegex(ValueError, "Export size"):
                        self.export.dummy_matcher_inputs(size, n0=1, n1=2)
                for export, model in (
                    (self.export.export_matcher, matcher),
                    (self.export.export_descriptor, descriptor),
                ):
                    with self.subTest(size=size, export=export.__name__):
                        with self.assertRaisesRegex(ValueError, "Export size"):
                            export(model, path, size, 18)
            copy_model.assert_not_called()
            write.assert_not_called()
            self.assertEqual(path.read_bytes(), b"existing graph")
            self.assertTrue(descriptor.training)

    def test_descriptor_rejects_sizes_below_the_backbone_minimum(self):
        descriptor = small_descriptor().train()
        with (
            tempfile.TemporaryDirectory() as temporary,
            patch.object(torch.onnx, "export") as write,
        ):
            path = Path(temporary) / "descriptor.onnx"
            for size in ((24, 40), (40, 24)):
                with self.subTest(size=size):
                    with self.assertRaisesRegex(ValueError, "at least 32"):
                        self.export.export_descriptor(descriptor, path, size, 18)
            write.assert_not_called()
            self.assertTrue(descriptor.training)
            self.assertFalse(path.exists())

    def test_matcher_refuses_stride_the_shipped_readers_do_not_support(self):
        with (
            tempfile.TemporaryDirectory() as temporary,
            patch.object(self.export.copy, "deepcopy") as copy_model,
        ):
            path = Path(temporary) / "matcher.onnx"
            for stride in (4, 16, 8.0, "8"):
                with self.subTest(stride=stride):
                    with self.assertRaisesRegex(ValueError, "descriptor stride 8"):
                        matcher = SimpleNamespace(stride=stride)
                        self.export.export_matcher(matcher, path, (32, 32), 18)
            copy_model.assert_not_called()
            self.assertFalse(path.exists())

    def test_dummy_inputs_keep_valid_rectangular_sizes(self):
        for size in (
            (16, 32),
            [32, 40],
            torch.Size((40, 48)),
            (np.int64(24), np.int32(56)),
        ):
            with self.subTest(size=size):
                values = self.export.dummy_matcher_inputs(size, n0=1, n1=2)
                frame = tuple(FlexGlue.stride * s for s in values[0].shape[-2:])
                self.assertEqual(frame, tuple(size))

    def test_cli_validates_before_loading_weights_or_creating_output(self):
        with (
            tempfile.TemporaryDirectory() as temporary,
            patch.object(FlexGlue, "__init__") as matcher,
            patch.object(DINOv3Descriptor, "__init__") as descriptor,
        ):
            destination = Path(temporary) / "not_created"
            base = ["export.py", "--output_dir", str(destination)]
            for args in (
                ["--size", "40", "48"],
                ["--matcher_only", "--size", "32", "33"],
                ["--matcher_only", "--size", "0", "32"],
            ):
                with (
                    self.subTest(args=args),
                    patch.object(sys, "argv", [*base, *args]),
                    contextlib.redirect_stderr(io.StringIO()) as stderr,
                ):
                    with self.assertRaises(SystemExit) as raised:
                        self.export.main()
                    self.assertEqual(raised.exception.code, 2)
                    self.assertIn("Export size", stderr.getvalue())
            matcher.assert_not_called()
            descriptor.assert_not_called()
            self.assertFalse(destination.exists())

    def test_cli_keeps_defaults_and_matcher_only_stride_sizes(self):
        for argv, expected in (
            ([], (512, 512)),
            (["--size", "32", "64"], (32, 64)),
            (["--matcher_only", "--size", "40", "48"], (40, 48)),
        ):
            with self.subTest(argv=argv), patch.object(
                sys, "argv", ["export.py", *argv]
            ):
                self.assertEqual(tuple(self.export.parse_args().size), expected)

    def test_rectangular_graphs_run_with_the_requested_spatial_shapes(self):
        import onnxruntime as ort

        previous = torch.get_num_threads()
        torch.set_num_threads(1)
        self.addCleanup(torch.set_num_threads, previous)
        options = ort.SessionOptions()
        options.intra_op_num_threads = options.inter_op_num_threads = 1
        with (
            tempfile.TemporaryDirectory() as temporary,
            torch.inference_mode(),
            torch.random.fork_rng(devices=[]),
        ):
            torch.manual_seed(20261122)
            matcher = FlexGlue(
                weights=None,
                describe=False,
                n_layers=1,
                descriptor_dim=8,
                search_dim=4,
                num_heads=2,
                mp=None,
            ).eval()
            descriptor = small_descriptor().eval()
            path = Path(temporary) / "descriptor.onnx"
            with contextlib.redirect_stdout(io.StringIO()):
                self.export.export_descriptor(descriptor, path, (40, 48), 18)
            session = ort.InferenceSession(
                str(path), options, providers=["CPUExecutionProvider"]
            )
            self.assertEqual(session.get_inputs()[0].shape, [1, 3, 40, 48])
            image = torch.rand(1, 3, 40, 48)
            actual = session.run(None, {"image": image.numpy()})[0]
            self.assertEqual(actual.shape, (1, 256, 5, 6))
            np.testing.assert_allclose(
                actual, descriptor.encode(image).numpy(), rtol=1e-4, atol=1e-5
            )

            h, w = size = (32, 40)
            path = Path(temporary) / "matcher.onnx"
            with contextlib.redirect_stdout(io.StringIO()):
                self.export.export_matcher(matcher, path, size, 18, fused=False)
            session = ort.InferenceSession(
                str(path), options, providers=["CPUExecutionProvider"]
            )
            self.assertEqual(session.get_inputs()[0].shape, [1, 256, h // 8, w // 8])
            values = self.export.dummy_matcher_inputs(size, n0=3, n1=5)
            feeds = dict(zip(self.export.MATCHER_INPUTS, (v.numpy() for v in values)))
            indices, scores, covisibility = session.run(None, feeds)
            self.assertEqual(indices.shape, (1, 3))
            self.assertEqual(scores.shape, (1, 3))
            self.assertTrue(np.isfinite(scores).all())
            self.assertTrue(np.isfinite(covisibility).all())


if __name__ == "__main__":
    unittest.main()
