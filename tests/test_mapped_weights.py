import inspect
import mmap
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch import nn
from weight_fixture import WeightFixture

from flexglue import FlexGlue
from flexglue.utils import ops


class MappedWeightLoadingTest(WeightFixture):
    def test_opted_local_mapping(self):
        raw = {"matcher.x": torch.tensor([1.0]), "extractor.y": torch.tensor([2.0])}
        torch.save(raw, self.path)
        mapped = ops._mapped_local_checkpoint(self.path)
        with patch.object(torch, "load", wraps=torch.load) as load:
            self.assertTrue(
                torch.equal(
                    ops.load_state_dict(self.path, "matcher.", allow_mmap=True)["x"],
                    raw["matcher.x"],
                )
            )
            kwargs = {"mmap": True} if mapped else {}
            load.assert_called_once_with(
                self.path, map_location="cpu", weights_only=True, **kwargs
            )

    def test_private_mapping_and_assignment_activate_when_supported(self):
        private = getattr(mmap, "MAP_PRIVATE", None)
        options = getattr(torch.serialization, "get_default_mmap_options", None)
        default_device = getattr(torch, "get_default_device", None)
        if private is None or not callable(options) or not callable(default_device):
            self.skipTest("private mmap policy or default-device API unavailable")
        if options() != private or default_device().type != "cpu":
            self.skipTest("private mmap and default CPU device required")
        if torch.get_default_dtype() != torch.float32:
            self.skipTest("default FP32 dtype required")
        if "assign" not in inspect.signature(nn.Module.load_state_dict).parameters:
            self.skipTest("load_state_dict assignment unavailable")

        original = nn.Linear(4, 3)
        torch.save(original.state_dict(), self.path)
        try:
            torch.load(self.path, map_location="cpu", weights_only=True, mmap=True)
        except (TypeError, RuntimeError) as exc:
            self.skipTest(f"native checkpoint mapping unavailable: {exc}")
        with patch.object(torch, "load", wraps=torch.load) as load:
            checkpoint = ops._read_state_dict(self.path, allow_mmap=True)
        load.assert_called_once_with(
            self.path, map_location="cpu", weights_only=True, mmap=True
        )
        target = nn.Linear(4, 3)
        _, assigned = ops.load_into_module(
            target, checkpoint, self.path, allow_assign=True
        )
        self.assertTrue(assigned)
        self.assertEqual(target.weight.data_ptr(), checkpoint["weight"].data_ptr())
        self.assertEqual(target.bias.data_ptr(), checkpoint["bias"].data_ptr())

    def test_legacy_format_uses_copy_loader(self):
        torch.save(self.state, self.path, _use_new_zipfile_serialization=False)
        with patch.object(torch, "load", wraps=torch.load) as load:
            actual = FlexGlue(weights=self.path, mmap_weights=True, **self.conf)
        load.assert_called_once_with(self.path, map_location="cpu", weights_only=True)
        self.assertEqual(actual.loaded_heads, {0, 1, 2})

    def test_exact_module_assignment_preserves_grad_and_storage_lifetime(self):
        original = nn.Linear(4, 3)
        original.weight.requires_grad_(False)
        torch.save(original.state_dict(), self.path)
        checkpoint = ops._read_state_dict(self.path, allow_mmap=True)
        can_assign = ops._mapped_local_checkpoint(self.path) and (
            "assign" in inspect.signature(nn.Module.load_state_dict).parameters
        )
        target = nn.Linear(4, 3)
        target.weight.requires_grad_(False)
        (_, assigned) = ops.load_into_module(
            target, checkpoint, self.path, allow_assign=True
        )
        self.assertEqual(assigned, can_assign)
        self.assertEqual(
            target.weight.data_ptr() == checkpoint["weight"].data_ptr(), can_assign
        )
        self.assertFalse(target.weight.requires_grad)
        self.assertTrue(target.bias.requires_grad)
        del checkpoint
        self.assertTrue(torch.equal(target.weight, original.weight))
        self.assertTrue(torch.equal(target.bias, original.bias))

    def test_alias_or_dtype_mismatch_uses_copy(self):
        class Tied(nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = nn.Parameter(torch.zeros(3))
                self.weight_copy = self.weight

        torch.save({"weight": torch.ones(3), "weight_copy": torch.ones(3)}, self.path)
        tied = Tied()
        before = tied.weight
        (_, assigned) = ops.load_into_module(
            tied,
            ops._read_state_dict(self.path, allow_mmap=True),
            self.path,
            allow_assign=True,
        )
        self.assertFalse(assigned)
        self.assertIs(tied.weight, before)
        self.assertIs(tied.weight_copy, before)

        source = nn.Linear(4, 3)
        torch.save(source.state_dict(), self.path)
        target = nn.Linear(4, 3, dtype=torch.float64)
        (_, assigned) = ops.load_into_module(
            target,
            ops._read_state_dict(self.path, allow_mmap=True),
            self.path,
            allow_assign=True,
        )
        self.assertFalse(assigned)
        self.assertEqual(target.weight.dtype, torch.float64)
        self.assertTrue(torch.equal(target.weight, source.weight.double()))

    def test_nondefault_global_dtype_disables_mapping(self):
        torch.save(self.state, self.path)
        previous = torch.get_default_dtype()
        try:
            torch.set_default_dtype(torch.float64)
            with patch.object(torch, "load", wraps=torch.load) as load:
                ops._read_state_dict(self.path, allow_mmap=True)
            load.assert_called_once_with(
                self.path, map_location="cpu", weights_only=True
            )
        finally:
            torch.set_default_dtype(previous)

    def test_nondefault_global_device_disables_mapping(self):
        torch.save(self.state, self.path)
        with patch.object(
            torch, "get_default_device", return_value=torch.device("meta"), create=True
        ):
            with patch.object(torch, "load", wraps=torch.load) as load:
                ops._read_state_dict(self.path, allow_mmap=True)
        load.assert_called_once_with(self.path, map_location="cpu", weights_only=True)

    def test_missing_new_torch_apis_and_legacy_load_signature_use_copy(self):
        expected = nn.Linear(4, 3).state_dict()
        torch.save(expected, self.path)
        for missing in ("get_default_device", "get_default_mmap_options"):
            with self.subTest(missing=missing), patch.object(
                ops, "mmap", SimpleNamespace(MAP_PRIVATE=2)
            ), patch.object(
                torch,
                "get_default_device",
                None
                if missing == "get_default_device"
                else lambda: torch.device("cpu"),
                create=True,
            ), patch.object(
                torch.serialization,
                "get_default_mmap_options",
                None if missing == "get_default_mmap_options" else lambda: 2,
                create=True,
            ), patch.object(
                torch, "load", wraps=torch.load
            ) as load:
                state = ops._read_state_dict(self.path, allow_mmap=True)
                load.assert_called_once_with(
                    self.path, map_location="cpu", weights_only=True
                )
                for name, value in expected.items():
                    self.assertTrue(torch.equal(state[name], value))
                target = nn.Linear(4, 3)
                (_, assigned) = ops.load_into_module(
                    target, state, self.path, allow_assign=True
                )
                self.assertFalse(assigned)
                for name, value in target.state_dict().items():
                    self.assertTrue(torch.equal(value, expected[name]))

        class LegacyLinear(nn.Linear):
            def load_state_dict(self, state_dict, strict=True):
                return super().load_state_dict(state_dict, strict=strict)

        legacy = LegacyLinear(4, 3)
        (_, assigned) = ops.load_into_module(
            legacy,
            ops._read_state_dict(self.path, allow_mmap=True),
            self.path,
            allow_assign=True,
        )
        self.assertFalse(assigned)

    def test_missing_private_mapping_support_uses_ordinary_loader(self):
        torch.save(self.state, self.path)
        with patch.object(ops, "mmap", SimpleNamespace()):
            with patch.object(torch, "load", wraps=torch.load) as load:
                ops._read_state_dict(self.path, allow_mmap=True)
        load.assert_called_once_with(self.path, map_location="cpu", weights_only=True)

    def test_shared_mapping_policy_falls_back_without_mutating_checkpoint(self):
        torch.save({"weight": torch.ones(3)}, self.path)
        original_bytes = Path(self.path).read_bytes()
        # Exercise shared-policy refusal even on hosts without POSIX mmap flags.
        # Only the loader's view is mocked; torch's process-wide policy is unchanged.
        with patch.object(ops, "mmap", SimpleNamespace(MAP_PRIVATE=2)), patch.object(
            torch, "get_default_device", return_value=torch.device("cpu"), create=True
        ), patch.object(
            torch.serialization, "get_default_mmap_options", return_value=1, create=True
        ) as policy:
            with patch.object(torch, "load", wraps=torch.load) as load:
                state = ops._read_state_dict(self.path, allow_mmap=True)
            load.assert_called_once_with(
                self.path, map_location="cpu", weights_only=True
            )

            class OneWeight(nn.Module):
                def __init__(self):
                    super().__init__()
                    self.weight = nn.Parameter(torch.zeros(3))

            model = OneWeight()
            (_, assigned) = ops.load_into_module(
                model, state, self.path, allow_assign=True
            )
            self.assertFalse(assigned)
            with torch.no_grad():
                model.weight.add_(2)
            self.assertEqual(policy(), 1)
            self.assertEqual(Path(self.path).read_bytes(), original_bytes)
            self.assertTrue(torch.equal(state["weight"], torch.ones(3)))

    def test_opted_constructor_assigns_exact_state(self):
        assigned = []
        original = ops.load_into_module

        def observed(*args, **kwargs):
            result = original(*args, **kwargs)
            assigned.append(result[1])
            return result

        torch.save(self.state, self.path)
        mapped = ops._mapped_local_checkpoint(self.path)
        can_assign = mapped and (
            "assign" in inspect.signature(nn.Module.load_state_dict).parameters
        )
        with patch.object(ops, "load_into_module", side_effect=observed):
            with patch.object(torch, "load", wraps=torch.load) as load:
                actual = self.build(mmap_weights=True)
        kwargs = {"mmap": True} if mapped else {}
        load.assert_called_once_with(
            self.path, map_location="cpu", weights_only=True, **kwargs
        )
        self.assertEqual(assigned, [can_assign])
        for name, value in actual.state_dict().items():
            self.assertTrue(torch.equal(value, self.original.state_dict()[name]))

    def test_explicit_reload_preserves_parameter_owners(self):
        actual = self.build(mmap_weights=True)
        owners = {name: id(value) for name, value in actual.named_parameters()}
        optimizer = torch.optim.SGD(actual.parameters(), lr=0.01)
        optimizer_owners = [
            id(value) for group in optimizer.param_groups for value in group["params"]
        ]
        actual.load_weights(self.path)
        self.assertEqual(
            owners, {name: id(value) for name, value in actual.named_parameters()}
        )
        self.assertEqual(
            optimizer_owners,
            [
                id(value)
                for group in optimizer.param_groups
                for value in group["params"]
            ],
        )

    def test_cross_prefix_checkpoint_alias_disables_assignment(self):
        class Descriptor(nn.Module):
            def __init__(
                self,
                *,
                weights,
                state_dict,
                mmap_weights,
                _assign_source_unique,
                _assign_owned_state,
                **kwargs,
            ):
                super().__init__()
                self.assign_source_unique = _assign_source_unique

        state = {
            **self.state,
            "extractor.x": self.state["matcher.input_proj.weight"],
        }
        with patch("flexglue.flexglue.DINOv3Descriptor", Descriptor):
            actual = self.build(state, describe=True, mmap_weights=True)
        self.assertFalse(actual.descriptor.assign_source_unique)
        self.assertEqual(actual.loaded_heads, {0, 1, 2})

    def test_mmap_option_rejects_nonboolean(self):
        with self.assertRaisesRegex(ValueError, "mmap_weights"):
            FlexGlue(weights=None, describe=False, mmap_weights="yes")
        model = FlexGlue(weights=None, **self.conf)
        with self.assertRaisesRegex(KeyError, "Fixed at construction"):
            model.resolve_conf({"mmap_weights": True})

    def test_missing_head_uses_copy_with_mapping_requested(self):
        state = {
            k: v for k, v in self.state.items() if not k.startswith("matcher.heads.1.")
        }
        assigned = []
        original = ops.load_into_module

        def observed(*args, **kwargs):
            result = original(*args, **kwargs)
            assigned.append(result[1])
            return result

        with patch.object(ops, "load_into_module", side_effect=observed):
            actual = self.build(state, mmap_weights=True)
        self.assertEqual(actual.loaded_heads, {0, 2})
        self.assertEqual(assigned, [False])


if __name__ == "__main__":
    unittest.main()
