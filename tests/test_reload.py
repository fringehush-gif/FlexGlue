import unittest

import torch
from torch import nn
from weight_fixture import WeightFixture


class ReloadTest(WeightFixture):
    def setUp(self):
        super().setUp()
        self.model = self.original
        self.model.descriptor = nn.Linear(3, 2)
        self.model.refiner = nn.Linear(2, 1)
        self.matcher_state = {
            k.removeprefix("matcher."): v.clone() for k, v in self.state.items()
        }
        self.optimizer = torch.optim.SGD(self.model.parameters(), lr=0.1)

    def save(self, state):
        torch.save({f"matcher.{k}": v for k, v in state.items()}, self.path)

    def load(self, state):
        self.save(state)
        self.model.load_weights(self.path)

    def owners(self):
        return (
            [id(p) for p in self.model.parameters()],
            [id(p) for group in self.optimizer.param_groups for p in group["params"]],
        )

    def test_rejections_do_not_copy_or_change_metadata(self):
        original = {k: v.clone() for k, v in self.model.state_dict().items()}
        owners, heads = self.owners(), self.model.loaded_heads.copy()
        key = "input_proj.weight"
        cases = {}
        missing = dict(self.matcher_state)
        del missing[key]
        cases["missing"] = missing, "Missing weights"
        partial = dict(self.matcher_state)
        del partial[next(k for k in partial if k.startswith("heads.1."))]
        cases["partial"] = partial, "only partially"
        cases["unexpected"] = (
            {**self.matcher_state, "unexpected": torch.tensor(1)},
            "Unexpected weights",
        )
        late_key = "heads.2.covisibility.weight"
        late_value = self.matcher_state[late_key]
        cases["shape"] = {
            **self.matcher_state,
            late_key: torch.zeros(1),
        }, "size mismatch"
        cases["type"] = (
            {**self.matcher_state, late_key: "invalid"},
            "Expected tensor-like weight",
        )
        for name, invalid in (
            ("meta", torch.empty_like(late_value, device="meta")),
            ("sparse", late_value.to_sparse()),
            ("quantized", torch.quantize_per_tensor(late_value, 0.1, 0, torch.qint8)),
        ):
            cases[name] = (
                {**self.matcher_state, late_key: invalid},
                "must be a materialized",
            )
        for name, (state, message) in cases.items():
            with self.subTest(name=name):
                state["input_proj.bias"] = torch.ones_like(
                    self.matcher_state["input_proj.bias"]
                )
                self.save(state)
                with self.assertRaisesRegex(
                    (KeyError, RuntimeError, TypeError), message
                ):
                    self.model.load_weights(self.path)
                self.assertEqual(self.model.loaded_heads, heads)
                self.assertEqual(self.owners(), owners)
                for k, v in self.model.state_dict().items():
                    self.assertTrue(torch.equal(v, original[k]), k)

    def test_successful_reload_preserves_owners_and_other_modules(self):
        before = {k: v.clone() for k, v in self.model.state_dict().items()}
        owners = self.owners()
        state = dict(self.matcher_state)
        # A non-contiguous dense source and different dtype remain valid.
        weight = state["input_proj.weight"]
        state["input_proj.weight"] = torch.ones(weight.shape[::-1]).t().double()
        self.assertFalse(state["input_proj.weight"].is_contiguous())
        state["heads.0.temperature"] = state["heads.0.temperature"].reshape(1)
        for _ in range(2):
            self.load(state)
        self.assertEqual(self.owners(), owners)
        self.assertEqual(self.model.loaded_heads, {0, 1, 2})
        self.assertEqual(self.model.input_proj.weight.dtype, weight.dtype)
        self.assertTrue(
            torch.equal(self.model.input_proj.weight, torch.ones_like(weight))
        )
        for k, v in self.model.state_dict().items():
            if k.startswith(("descriptor.", "refiner.")):
                self.assertTrue(torch.equal(v, before[k]), k)

    def test_whole_head_may_be_absent(self):
        state = {
            k: v for k, v in self.matcher_state.items() if not k.startswith("heads.1.")
        }
        self.load(state)
        self.assertEqual(self.model.loaded_heads, {0, 2})
        self.load(self.matcher_state)
        self.assertEqual(self.model.loaded_heads, {0, 1, 2})


if __name__ == "__main__":
    unittest.main()
