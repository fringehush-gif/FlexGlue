import inspect
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from descriptor_fixture import TinyBackbone, TinyHead, descriptor_state
from torch import nn

from flexglue.descriptor import DINOv3Descriptor
from flexglue.utils import ops


class MappedDescriptorTest(unittest.TestCase):
    def setUp(self):
        self.state = descriptor_state()

    def test_caller_supplied_state_remains_independent(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "extractor.pth"
            torch.save(self.state, path)
            with patch("flexglue.descriptor.ConvNeXt", TinyBackbone), patch(
                "flexglue.descriptor.LinearConvHead", TinyHead
            ):
                model = DINOv3Descriptor(
                    weights=str(path),
                    state_dict=self.state,
                    resize=(32, 32),
                    mmap_weights=True,
                )
            before = model.backbone.conv.weight.detach().clone()
            with torch.no_grad():
                self.state["extractor.backbone.conv.weight"].add_(1)
            self.assertTrue(torch.equal(model.backbone.conv.weight, before))

    def test_owned_standalone_checkpoint_assigns_exact_submodules(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "extractor.pth"
            torch.save(self.state, path)
            assigned = []
            can_assign = ops._mapped_local_checkpoint(str(path)) and (
                "assign" in inspect.signature(nn.Module.load_state_dict).parameters
            )
            original = ops.load_into_module

            def observed(*args, **kwargs):
                used_assignment = original(*args, **kwargs)
                assigned.append(used_assignment)
                return used_assignment

            with patch("flexglue.descriptor.ConvNeXt", TinyBackbone), patch(
                "flexglue.descriptor.LinearConvHead", TinyHead
            ), patch.object(ops, "load_into_module", side_effect=observed):
                default = DINOv3Descriptor(weights=str(path), resize=(32, 32))
                self.assertEqual(assigned, [False, False, False])
                assigned.clear()
                model = DINOv3Descriptor(
                    weights=str(path), resize=(32, 32), mmap_weights=True
                )
            self.assertEqual(assigned, [can_assign] * 3)
            self.assertTrue(
                torch.equal(default.backbone.conv.weight, model.backbone.conv.weight)
            )
            self.assertTrue(
                torch.equal(
                    model.backbone.conv.weight,
                    self.state["extractor.backbone.conv.weight"],
                )
            )


if __name__ == "__main__":
    unittest.main()
