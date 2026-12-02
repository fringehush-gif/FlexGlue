import unittest
from unittest.mock import patch

import torch
from torch import nn
from weight_fixture import WeightFixture

from flexglue import FlexGlue
from flexglue.utils import ops


class WeightLoadingTest(WeightFixture):
    def test_default_copy_and_preloaded_mapping(self):
        raw = {"matcher.x": torch.tensor([1.0]), "extractor.y": torch.tensor([2.0])}
        torch.save(raw, self.path)
        with patch.object(torch, "load", wraps=torch.load) as load:
            self.assertTrue(
                torch.equal(
                    ops.load_state_dict(self.path, "matcher.")["x"], raw["matcher.x"]
                )
            )
            load.assert_called_once_with(
                self.path, map_location="cpu", weights_only=True
            )
        with patch.object(torch, "load", side_effect=AssertionError("unexpected read")):
            self.assertIs(
                ops.load_state_dict(self.path, "extractor.", state_dict=raw)["y"],
                raw["extractor.y"],
            )
        self.assertEqual(set(raw), {"matcher.x", "extractor.y"})

    def test_missing_prefix_in_preloaded_mapping(self):
        with self.assertRaisesRegex(KeyError, "No weights with prefix"):
            ops.load_state_dict(self.path, "matcher.", state_dict={})

    def test_legacy_format_uses_copy_loader(self):
        torch.save(self.state, self.path, _use_new_zipfile_serialization=False)
        with patch.object(torch, "load", wraps=torch.load) as load:
            actual = FlexGlue(weights=self.path, **self.conf)
        load.assert_called_once_with(self.path, map_location="cpu", weights_only=True)
        self.assertEqual(actual.loaded_heads, {0, 1, 2})

    def test_standalone_matcher_reads_once(self):
        with patch.object(torch, "load", wraps=torch.load) as load:
            actual = self.build()
            self.assertEqual(load.call_count, 1)
            self.assertNotIn("mmap", load.call_args.kwargs)
        self.assertEqual(actual.loaded_heads, {0, 1, 2})
        for name, value in actual.state_dict().items():
            self.assertTrue(torch.equal(value, self.original.state_dict()[name]))

    def test_legacy_load_weights_overrides_receive_one_argument_before_reads(self):
        class Descriptor(nn.Module):
            def __init__(self, *, weights, state_dict, **kwargs):
                super().__init__()
                self.source = state_dict
                self.raw = ops.load_state_dict(
                    weights, "extractor.", state_dict=state_dict
                )

        base_loader = FlexGlue.load_weights
        for describe in (False, True):
            for style in ("subclass", "class"):
                with self.subTest(describe=describe, style=style):
                    state = {**self.state, "extractor.x": torch.tensor([3.0])}
                    torch.save(state, self.path)
                    calls = []
                    with patch.object(
                        ops, "_read_state_dict", wraps=ops._read_state_dict
                    ) as read:

                        def override(instance, weights):
                            calls.append((instance, weights, read.call_count))
                            return base_loader(instance, weights)

                        class Custom(FlexGlue):
                            load_weights = override

                        patcher = (
                            patch.object(FlexGlue, "load_weights", override)
                            if style == "class"
                            else patch.object(FlexGlue, "load_weights", base_loader)
                        )
                        with patcher, patch(
                            "flexglue.flexglue.DINOv3Descriptor", Descriptor
                        ):
                            cls = FlexGlue if style == "class" else Custom
                            model = cls(
                                weights=self.path,
                                **{
                                    **self.conf,
                                    "describe": describe,
                                },
                            )
                    self.assertEqual(calls, [(model, self.path, 0)])
                    self.assertEqual(read.call_count, 2 if describe else 1)
                    self.assertEqual(model.loaded_heads, {0, 1, 2})
                    for name, value in self.original.state_dict().items():
                        self.assertTrue(torch.equal(model.state_dict()[name], value))
                    if describe:
                        self.assertIsNone(model.descriptor.source)
                        self.assertTrue(
                            torch.equal(model.descriptor.raw["x"], state["extractor.x"])
                        )

    def test_original_loader_bound_to_another_instance_is_not_bypassed(self):
        other = FlexGlue(weights=None, **self.conf)
        torch.save(self.state, self.path)

        class Rebound(FlexGlue):
            def __getattribute__(self, name):
                if name == "load_weights":
                    return other.load_weights
                return super().__getattribute__(name)

        with patch.object(ops, "_read_state_dict", wraps=ops._read_state_dict) as read:
            Rebound(weights=self.path, **self.conf)
        self.assertEqual(read.call_count, 1)
        for name, value in self.original.state_dict().items():
            self.assertTrue(torch.equal(other.state_dict()[name], value))

    def test_default_constructor_copies_independent_of_checkpoint_rewrite(self):
        actual = self.build()
        before = {k: v.detach().clone() for k, v in actual.state_dict().items()}
        torch.save({k: torch.zeros_like(v) for k, v in self.state.items()}, self.path)
        for name, value in actual.state_dict().items():
            self.assertTrue(torch.equal(value, before[name]))

    def test_combined_constructor_reads_once(self):
        class Descriptor(nn.Module):
            def __init__(self, *, weights, state_dict, **kwargs):
                super().__init__()
                self.raw = ops.load_state_dict(
                    weights, "extractor.", state_dict=state_dict
                )

        state = {**self.state, "extractor.x": torch.tensor([3.0])}
        with patch("flexglue.flexglue.DINOv3Descriptor", Descriptor):
            with patch.object(torch, "load", wraps=torch.load) as load:
                actual = self.build(state, describe=True)
                self.assertEqual(load.call_count, 1)
        self.assertTrue(torch.equal(actual.descriptor.raw["x"], state["extractor.x"]))
        self.assertIsInstance(actual.conf.weights, str)
        self.assertNotIn("state_dict", vars(actual.conf))

    def test_truncated_layers(self):
        actual = self.build(n_layers=1)
        self.assertEqual(actual.loaded_heads, {0, 1})
        for name, value in actual.state_dict().items():
            self.assertTrue(torch.equal(value, self.original.state_dict()[name]))

    def test_whole_missing_head_allowed(self):
        state = {
            k: v for k, v in self.state.items() if not k.startswith("matcher.heads.1.")
        }
        actual = self.build(state)
        self.assertEqual(actual.loaded_heads, {0, 2})

    def test_partial_head_rejected(self):
        state = dict(self.state)
        del state[next(k for k in state if k.startswith("matcher.heads.1."))]
        with self.assertRaisesRegex(KeyError, "only partially"):
            self.build(state)

    def test_non_head_missing_rejected(self):
        state = dict(self.state)
        del state["matcher.input_proj.weight"]
        with self.assertRaisesRegex(KeyError, "Missing weights"):
            self.build(state)

    def test_unexpected_key_rejected(self):
        with self.assertRaisesRegex(KeyError, "Unexpected weights"):
            self.build({**self.state, "matcher.unexpected": torch.tensor(1)})

    def test_child_load_hook_migrates_keys_on_construction_and_reload(self):
        state = dict(self.state)
        state["matcher.input_proj.legacy_weight"] = state.pop(
            "matcher.input_proj.weight"
        )
        torch.save(state, self.path)
        calls = []

        def migrate(module, values, prefix, *args):
            calls.append(prefix)
            values[prefix + "weight"] = values.pop(prefix + "legacy_weight")

        class Hooked(FlexGlue):
            def load_weights(self, weights):
                with self.input_proj.register_load_state_dict_pre_hook(migrate):
                    super().load_weights(weights)

        model = Hooked(weights=self.path, **self.conf)
        model.descriptor = nn.Linear(3, 2)
        model.refiner = nn.Linear(2, 1)
        unrelated = {
            k: v.clone()
            for k, v in model.state_dict().items()
            if k.startswith(("descriptor.", "refiner."))
        }
        model.load_weights(self.path)
        self.assertEqual(calls, ["input_proj.", "input_proj."])
        self.assertTrue(
            torch.equal(model.input_proj.weight, self.original.input_proj.weight)
        )
        for key, value in unrelated.items():
            self.assertTrue(torch.equal(model.state_dict()[key], value))

    def test_child_hook_head_bookkeeping_uses_post_hook_missing_keys(self):
        torch.save(self.state, self.path)
        for remove_all in (False, True):
            with self.subTest(remove_all=remove_all):
                model = FlexGlue(weights=None, **self.conf)

                def remove(module, values, prefix, *args):
                    keys = [k for k in values if k.startswith(prefix)]
                    for key in keys if remove_all else keys[:1]:
                        del values[key]

                with model.heads[1].register_load_state_dict_pre_hook(remove):
                    if remove_all:
                        model.load_weights(self.path)
                        self.assertEqual(model.loaded_heads, {0, 2})
                    else:
                        with self.assertRaisesRegex(KeyError, "only partially"):
                            model.load_weights(self.path)

    def test_custom_load_state_dict_receives_checkpoint_before_validation(self):
        state = dict(self.state)
        state["matcher.input_proj.legacy_weight"] = state.pop(
            "matcher.input_proj.weight"
        )
        torch.save(state, self.path)
        calls = []

        class Custom(FlexGlue):
            def load_state_dict(self, values, strict=True):
                calls.append(strict)
                values = dict(values)
                values["input_proj.weight"] = values.pop("input_proj.legacy_weight")
                return super().load_state_dict(values, strict=strict)

        model = Custom(weights=self.path, **self.conf)
        self.assertEqual(calls, [False])
        self.assertTrue(
            torch.equal(model.input_proj.weight, self.original.input_proj.weight)
        )

    def test_nonmatcher_loaders_do_not_disable_matcher_preflight(self):
        model = self.build()
        model.refiner = nn.BatchNorm2d(2)
        model.descriptor = nn.Linear(3, 2)
        original = model.input_proj.weight.detach().clone()
        invalid = dict(self.state)
        invalid["matcher.input_proj.weight"] = torch.full_like(original, 17)
        del invalid["matcher.input_proj.bias"]

        def unrelated_hook(*args):
            raise AssertionError("preflight should reject before descriptor hook")

        with model.descriptor.register_load_state_dict_pre_hook(unrelated_hook):
            with self.assertRaisesRegex(KeyError, "Missing weights"):
                model.load_weights(self.path, state_dict=invalid)
        torch.testing.assert_close(model.input_proj.weight, original, rtol=0, atol=0)

    def test_custom_extra_state_uses_native_loading(self):
        class ExtraState:
            def get_extra_state(self):
                return self.extra_value

            def set_extra_state(self, value):
                self.extra_value = value
                self.extra_calls += 1

        class StatefulMatcher(ExtraState, FlexGlue):
            pass

        class StatefulLinear(ExtraState, nn.Linear):
            pass

        class Metadata(ExtraState, nn.Module):
            pass

        for location in ("root", "projection", "head_child"):
            for tensor_state in (False, True):
                with self.subTest(location=location, tensor_state=tensor_state):
                    cls = StatefulMatcher if location == "root" else FlexGlue
                    model = cls(weights=None, **self.conf)
                    if location == "projection":
                        model.input_proj = StatefulLinear(4, 8)
                        owner = model.input_proj
                    elif location == "head_child":
                        model.heads[1].metadata = Metadata()
                        owner = model.heads[1].metadata
                    else:
                        owner = model
                    owner.extra_value = (
                        torch.zeros(1) if tensor_state else {"version": 0}
                    )
                    owner.extra_calls = 0
                    state = {
                        "matcher." + key: value
                        for key, value in model.state_dict().items()
                    }
                    key = next(key for key in state if key.endswith("_extra_state"))
                    value = torch.arange(3) if tensor_state else {"version": 2}
                    state[key] = value
                    state["matcher.input_proj.bias"] = torch.full_like(
                        model.input_proj.bias, 7
                    )
                    torch.save(state, self.path)
                    owners = [id(parameter) for parameter in model.parameters()]
                    model.load_weights(self.path)
                    if tensor_state:
                        torch.testing.assert_close(owner.extra_value, value)
                    else:
                        self.assertEqual(owner.extra_value, value)
                    self.assertEqual(owner.extra_calls, 1)
                    self.assertEqual(model.loaded_heads, {0, 1, 2})
                    self.assertEqual(owners, [id(p) for p in model.parameters()])
                    torch.testing.assert_close(
                        model.input_proj.bias, state["matcher.input_proj.bias"]
                    )

    def test_empty_checkpoint_rejected(self):
        with self.assertRaisesRegex(KeyError, "No weights with prefix 'matcher.'"):
            self.build({})


if __name__ == "__main__":
    unittest.main()
