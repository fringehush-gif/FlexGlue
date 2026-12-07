"""Bounded graph postprocessing and ownership regressions."""
import importlib.util
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from onnx_graph_fixture import fixture_model
from onnx_test_utils import load_export


class ExportAllocationTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        for name in ("onnx", "onnxscript"):
            if importlib.util.find_spec(name) is None:
                raise unittest.SkipTest(f"optional dependency {name} is unavailable")
        cls.export = load_export()

    def matcher(self):
        from flexglue import FlexGlue

        return FlexGlue(
            weights=None,
            describe=False,
            n_layers=5,
            descriptor_dim=32,
            search_dim=8,
            num_heads=4,
            mp=None,
        ).eval()

    def test_one_round_trip_with_or_without_early_stopping(self):
        import onnx

        export = self.export
        raw = fixture_model().SerializeToString()
        matcher = self.matcher()

        def write(_model, _inputs, path, **_kwargs):
            Path(path).write_bytes(raw)

        for layers in (None, (2, 4)):
            with self.subTest(layers=layers), tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "matcher.onnx"
                with patch.object(
                    export, "dummy_matcher_inputs", return_value=()
                ), patch.object(torch.onnx, "export", side_effect=write), patch.object(
                    onnx, "load", wraps=onnx.load
                ) as load, patch.object(
                    onnx, "save", wraps=onnx.save
                ) as save, patch.object(
                    onnx.checker, "check_model", wraps=onnx.checker.check_model
                ) as check:
                    export.export_matcher(
                        matcher, path, (32, 32), 18, early_stop_layers=layers
                    )
                self.assertEqual(
                    (load.call_count, check.call_count, save.call_count), (1, 1, 1)
                )
                model = onnx.load(path)
                self.assertEqual(
                    {p.key: p.value for p in model.metadata_props}["flexglue.n_layers"],
                    "5",
                )
                self.assertEqual(
                    "early_stop_decay" in [x.name for x in model.graph.input],
                    bool(layers),
                )
                if layers:
                    self.assertEqual(
                        [x.name for x in model.graph.output], export.MATCHER_OUTPUTS
                    )
                self.assertEqual(list(Path(tmp).iterdir()), [path])

    def test_completed_continuations_are_not_passed_to_if_constructors(self):
        import onnx

        export = self.export
        continuation_sizes = []
        original = onnx.helper.make_node

        def make_node(op_type, *args, **kwargs):
            if op_type == "If":
                continuation = kwargs["else_branch"]
                continuation_sizes.append(
                    (len(continuation.node), len(continuation.initializer))
                )
            return original(op_type, *args, **kwargs)

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "matcher.onnx"
            path.write_bytes(fixture_model().SerializeToString())
            export.finalize_matcher_graph(path, 5, 8)
            with patch.object(onnx.helper, "make_node", side_effect=make_node):
                export.add_early_stopping(path, (2, 4), 5)
            model = onnx.load(path)

        self.assertEqual(continuation_sizes, [(0, 0), (0, 0)])
        self.assertEqual(
            {p.key: p.value for p in model.metadata_props}["flexglue.stride"], "8"
        )
        self.assertIn("early_stop_decay", [x.name for x in model.graph.input])
        graph = model.graph
        for expected in ("weight2", "weight4", "weight_final"):
            self.assertEqual([t.name for t in graph.initializer], [expected])
            conditionals = [node for node in graph.node if node.op_type == "If"]
            if conditionals:
                graph = next(
                    a.g for a in conditionals[0].attribute if a.name == "else_branch"
                )
        self.assertEqual(len(graph.initializer[0].raw_data), 4)
