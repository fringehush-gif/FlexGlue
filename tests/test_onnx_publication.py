"""Only complete, checked matcher graphs replace the destination."""
import importlib.util
import stat
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from onnx_graph_fixture import fixture_model
from onnx_test_utils import load_export


class ExportPublicationTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        for name in ("onnx", "onnxscript"):
            if importlib.util.find_spec(name) is None:
                raise unittest.SkipTest(f"optional dependency {name} is unavailable")
        cls.export = load_export()

    def setUp(self):
        from flexglue import FlexGlue

        self.matcher = FlexGlue(
            weights=None,
            describe=False,
            n_layers=5,
            descriptor_dim=32,
            search_dim=8,
            num_heads=4,
            mp=None,
        ).eval()
        self.directory = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.destination = self.directory / "matcher.onnx"
        self.graph = fixture_model()
        self.enterContext(
            patch.object(self.export, "dummy_matcher_inputs", return_value=())
        )
        self.enterContext(
            patch.object(
                torch.onnx,
                "export",
                side_effect=lambda *args, **kwargs: Path(args[2]).write_bytes(
                    self.graph.SerializeToString()
                ),
            )
        )

    def export_matcher(self, destination=None, schedule=(2, 4)):
        self.export.export_matcher(
            self.matcher,
            destination or self.destination,
            (32, 32),
            18,
            early_stop_layers=schedule,
        )

    def test_partial_export_does_not_publish_or_leave_staging(self):
        def partial(*args, **kwargs):
            Path(args[2]).write_bytes(b"partial")
            raise RuntimeError("export failed")

        with patch.object(torch.onnx, "export", side_effect=partial):
            with self.assertRaisesRegex(RuntimeError, "export failed"):
                self.export_matcher()
        self.assertEqual(list(self.directory.iterdir()), [])

    def test_checker_rejection_preserves_existing_destination(self):
        self.destination.write_bytes(b"original")
        self.graph.graph.node[0].op_type = "DefinitelyNotAnOnnxOperator"
        with self.assertRaises(self.export.onnx.checker.ValidationError):
            self.export_matcher()
        self.assertEqual(self.destination.read_bytes(), b"original")
        self.assertEqual(list(self.directory.iterdir()), [self.destination])

    def test_replace_failure_preserves_existing_destination(self):
        self.destination.write_bytes(b"original")
        with patch.object(Path, "replace", side_effect=RuntimeError("replace failed")):
            with self.assertRaisesRegex(RuntimeError, "replace failed"):
                self.export_matcher()
        self.assertEqual(self.destination.read_bytes(), b"original")
        self.assertEqual(list(self.directory.iterdir()), [self.destination])

    def test_success_publishes_checked_graph_with_and_without_stops(self):
        for schedule in ((), (2, 4)):
            with self.subTest(schedule=schedule):
                self.export_matcher(schedule=schedule)
                graph = self.export.onnx.load(self.destination)
                self.export.onnx.checker.check_model(graph)
                self.assertEqual(
                    "early_stop_decay" in [x.name for x in graph.graph.input],
                    bool(schedule),
                )
                self.assertEqual(list(self.directory.iterdir()), [self.destination])

    def test_permissions_and_destination_symlink_are_preserved(self):
        self.destination.write_bytes(b"original")
        self.destination.chmod(0o600)
        mode = stat.S_IMODE(self.destination.stat().st_mode)
        self.export_matcher()
        self.assertEqual(stat.S_IMODE(self.destination.stat().st_mode), mode)
        link = self.directory / "link.onnx"
        try:
            link.symlink_to(self.destination.name)
        except OSError as error:
            if getattr(error, "winerror", None) == 1314:
                self.skipTest("Windows symlink privilege unavailable")
            raise
        self.export_matcher(link)
        self.assertTrue(link.is_symlink())
        self.export.onnx.checker.check_model(self.export.onnx.load(self.destination))
        self.assertEqual(stat.S_IMODE(self.destination.stat().st_mode), mode)
        self.assertEqual(set(self.directory.iterdir()), {self.destination, link})
