"""Bounded graph ownership and descriptor lifetime regressions."""
import importlib.util
import tempfile
import unittest
import weakref
from pathlib import Path
from types import SimpleNamespace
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

    def test_one_round_trip_without_early_stopping(self):
        import onnx

        export = self.export
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "matcher.onnx"
            path.write_bytes(fixture_model().SerializeToString())
            with patch.object(onnx, "load", wraps=onnx.load) as load, patch.object(
                onnx, "save", wraps=onnx.save
            ) as save, patch.object(
                onnx.checker, "check_model", wraps=onnx.checker.check_model
            ) as check:
                export._postprocess_matcher_graph(path, 5, 8, ())
                self.assertEqual(
                    (load.call_count, check.call_count, save.call_count), (1, 1, 1)
                )
            model = onnx.load(path)
            self.assertNotIn("early_stop_decay", [x.name for x in model.graph.input])
            self.assertEqual(
                {p.key: p.value for p in model.metadata_props}["flexglue.n_layers"], "5"
            )

    def test_one_round_trip_processes_transformed_graph(self):
        import onnx

        export = self.export
        raw = fixture_model().SerializeToString()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "matcher.onnx"

            def write(*args, **kwargs):
                Path(args[2]).write_bytes(raw)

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
                    self.matcher(), path, (32, 32), 18, early_stop_layers=(2, 4)
                )
                self.assertEqual(
                    (load.call_count, check.call_count, save.call_count), (1, 1, 1)
                )
            model = onnx.load(path)
            onnx.checker.check_model(model)
            self.assertEqual(
                {p.key: p.value for p in model.metadata_props}["flexglue.n_layers"], "5"
            )
            self.assertIn("early_stop_decay", [x.name for x in model.graph.input])
            self.assertEqual(
                [x.name for x in model.graph.output], export.MATCHER_OUTPUTS
            )
            self.assertEqual(list(Path(tmp).iterdir()), [path])

    def test_completed_continuations_are_not_passed_to_if_constructors(self):
        from onnx import helper

        export = self.export
        model = fixture_model()
        constructor_payloads = []
        original = helper.make_node

        def payload_bytes(graph):
            total = sum(len(t.raw_data) for t in graph.initializer)
            for node in graph.node:
                for attr in node.attribute:
                    if attr.type == attr.GRAPH:
                        total += payload_bytes(attr.g)
            return total

        def make_node(op_type, *args, **kwargs):
            if op_type == "If":
                constructor_payloads.append(payload_bytes(kwargs["else_branch"]))
            return original(op_type, *args, **kwargs)

        with patch.object(helper, "make_node", side_effect=make_node):
            export._add_early_stopping_model(model, (2, 4), 5)
        self.assertEqual(constructor_payloads, [0, 0])
        graph = model.graph
        for expected in ("weight2", "weight4", "weight_final"):
            self.assertEqual([t.name for t in graph.initializer], [expected])
            conditionals = [node for node in graph.node if node.op_type == "If"]
            if conditionals:
                graph = next(
                    a.g for a in conditionals[0].attribute if a.name == "else_branch"
                )
        self.assertEqual(len(graph.initializer[0].raw_data), 4)

    def test_cli_releases_descriptor_after_status_before_matcher(self):
        export = self.export
        refs, events = [], []

        class Descriptor:
            def __init__(self, **kwargs):
                refs.append(weakref.ref(self))

            def eval(self):
                return self

        class Matcher:
            def __init__(self, **kwargs):
                self.assert_descriptor_released()
                events.append("matcher")

            def assert_descriptor_released(self):
                if refs[0]() is not None:
                    raise AssertionError(
                        "descriptor still alive when matcher is constructed"
                    )

            def eval(self):
                return self

        def descriptor_export(descriptor, *_):
            self.assertIs(refs[0](), descriptor)
            events.append("descriptor export")

        def status(path, _):
            if path.name == "flexglue_descriptor.onnx":
                self.assertIsNotNone(refs[0]())
                events.append("descriptor status")
            else:
                events.append("matcher status")

        with tempfile.TemporaryDirectory() as tmp:
            args = SimpleNamespace(
                size=(32, 32),
                output_dir=Path(tmp),
                matcher_only=False,
                weights=None,
                opset=18,
                matcher_name="matcher.onnx",
                fp16=False,
                no_fused_attention=True,
                early_stop_layers=[],
            )
            with patch.object(export, "parse_args", return_value=args), patch.object(
                export, "DINOv3Descriptor", Descriptor
            ), patch.object(export, "FlexGlue", Matcher), patch.object(
                export, "export_descriptor", new=descriptor_export
            ), patch.object(
                export,
                "export_matcher",
                side_effect=lambda *a, **kw: events.append("matcher export"),
            ), patch.object(
                export, "print_exported", side_effect=status
            ):
                export.main()
            self.assertEqual(
                events,
                [
                    "descriptor export",
                    "descriptor status",
                    "matcher",
                    "matcher export",
                    "matcher status",
                ],
            )

    def test_path_wrappers_remain_usable(self):
        import onnx

        export = self.export
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "matcher.onnx"
            path.write_bytes(fixture_model().SerializeToString())
            export.finalize_matcher_graph(path, 5, 8)
            export.add_early_stopping(path, (2, 4), 5)
            model = onnx.load(path)
            onnx.checker.check_model(model)
            self.assertEqual(
                {p.key: p.value for p in model.metadata_props}["flexglue.stride"], "8"
            )
            self.assertIn("early_stop_decay", [x.name for x in model.graph.input])
