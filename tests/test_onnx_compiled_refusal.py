"""Compiled native state must be refused before copying or writing an export."""

import importlib.util
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from onnx_test_utils import load_export

from flexglue import FlexGlue


class CompiledExportRefusalTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        for name in ("onnx", "onnxscript"):
            if importlib.util.find_spec(name) is None:
                raise unittest.SkipTest(f"optional dependency {name} is unavailable")
        cls.export = load_export()

    def test_callable_boundary_and_custom_wrapper(self):
        export = self.export
        model = FlexGlue(
            weights=None,
            describe=False,
            n_layers=1,
            descriptor_dim=8,
            input_dim=256,
            search_dim=4,
            num_heads=2,
            mp=None,
        ).eval()
        original = model.transformers[0].forward

        # A normal customization is allowed through the guard and is not unwrapped.
        def custom(*args, **kwargs):
            return original(*args, **kwargs)

        model.transformers[0].forward = custom
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "matcher.onnx"
            target.write_bytes(b"existing")
            with patch.object(
                export.copy, "deepcopy", side_effect=RuntimeError("reached copy")
            ):
                with self.assertRaisesRegex(RuntimeError, "reached copy"):
                    export.export_matcher(model, target, (32, 32), 18)
            self.assertIs(model.transformers[0].forward, custom)
            # Independently compiled transformer, or an interrupted compile(), can
            # exist while static_lengths is still None.
            model.transformers[0].forward = torch.compile(custom, backend="eager")
            with patch.object(
                export.copy, "deepcopy", side_effect=AssertionError("copied")
            ):
                with self.assertRaisesRegex(
                    ValueError, "uncompiled matcher transformer"
                ):
                    export.export_matcher(model, target, (32, 32), 18)
            self.assertEqual(target.read_bytes(), b"existing")
            self.assertIsNone(model.static_lengths)

    def test_descriptor_checks_encode_before_eval_or_write(self):
        export = self.export

        class Descriptor(torch.nn.Module):
            def encode(self, x):
                return x

        descriptor = Descriptor().train()
        descriptor.encode = torch.compile(descriptor.encode, backend="eager")
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "descriptor.onnx"
            target.write_bytes(b"existing")
            with self.assertRaisesRegex(ValueError, "uncompiled descriptor encode"):
                export.export_descriptor(descriptor, target, (32, 32), 18)
            self.assertTrue(descriptor.training)
            self.assertEqual(target.read_bytes(), b"existing")

    def test_compiled_dispatch_is_refused_before_copy_or_write(self):
        export = self.export
        model = FlexGlue(
            weights=None,
            describe=False,
            n_layers=1,
            descriptor_dim=8,
            input_dim=256,
            search_dim=4,
            num_heads=2,
            mp=None,
        ).eval()
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "matcher.onnx"
            target.write_bytes(b"existing")
            for lengths in ((512,), ()):
                with self.subTest(lengths=lengths):
                    model.compile(static_lengths=lengths)
                    with patch.object(
                        export.copy,
                        "deepcopy",
                        side_effect=AssertionError("copied compiled source"),
                    ):
                        with self.assertRaisesRegex(
                            ValueError, "uncompiled matcher; export before"
                        ):
                            export.export_matcher(model, target, (32, 32), 18)
                    self.assertEqual(model.static_lengths, lengths)
                    self.assertEqual(target.read_bytes(), b"existing")


if __name__ == "__main__":
    unittest.main()
