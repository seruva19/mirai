"""CPU contracts for producer replay, resource planning, and policy lineage."""

from __future__ import annotations

import unittest

import torch

from mirai.core.training.residency.tape_sac import (
    TapeSACController,
    _Edge,
    _Frozen,
    _Node,
    _Slot,
    _Tape,
    make_tape_sac_controller,
)


def _forward(controller, x):
    with controller.context((x,)) as tape:
        value = torch.sin(x) * torch.cos(x)
        tape.set_output(value)
    return value, tape


class TapeSACContracts(unittest.TestCase):
    def test_dependency_search_keeps_shared_ancestor_under_tight_budget(self):
        for groups in (3, 11):
            controller = TapeSACController(128, dependency_search=True)
            tape = _Tape(controller, (), None, None)
            for index in range(groups):
                edges = () if index == 0 else (_Edge(0, 0),)
                tape.nodes.append(_Node(func=None, args=(), kwargs={}, dependencies=(), edges=edges,
                                        safe=True, signatures=(), storages=(("cpu", index),),
                                        sizes=(64,), time_ns=50 if not index else 1))
                tape.slots.append(_Slot(_Edge(index, 0), (), ("cpu", index), 64, 0, lambda: None))
            plan = tape._solve("a" * 64, [True] * groups, list(range(groups)))
            self.assertEqual(plan.recompute_slots, tuple(range(1, groups)))
            self.assertEqual(plan.estimated_replay_ns, groups - 1)
            self.assertEqual(plan.retained_bytes + plan.transient_bytes, 128)

    def test_dependency_search_checkpoint_and_gradients(self):
        from mirai.config.schema import TrainingConfig
        from mirai.core.training.residency.selective_checkpoint import make_tape_sac_policy

        with self.assertRaisesRegex(ValueError, "dependency_search"):
            TrainingConfig.from_dict({"memory": {"tape_sac_dependency_search": True}})
        memory = TrainingConfig.from_dict({"memory": {
            "activation_checkpointing_policy": "tape_sac", "tape_sac_dependency_search": True,
            "tape_sac_budget_gib": 2048 / 1024**3,
        }}).memory
        controller = make_tape_sac_policy(memory.tape_sac_budget_gib, dependency_search=memory.tape_sac_dependency_search)
        x = torch.linspace(-1, 1, 256, requires_grad=True)
        expected = torch.sin(x) * torch.cos(x)
        expected.sum().backward()
        _forward(controller, x.detach().clone().requires_grad_())
        state = controller.state_dict()
        with self.assertRaisesRegex(ValueError, "mismatch"):
            TapeSACController(2048).load_state_dict(state)
        restored = TapeSACController(2048, dependency_search=True)
        restored.load_state_dict(state)
        sample = x.detach().clone().requires_grad_()
        actual, tape = _forward(restored, sample)
        actual.sum().backward()
        self.assertTrue(tape.plan.recompute_slots)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        torch.testing.assert_close(sample.grad, x.grad, rtol=0, atol=0)

    def test_graph_cost_frontier_prefers_expensive_producer(self):
        controller = TapeSACController(128)
        tape = _Tape(controller, (), None, None)
        for index, cost in enumerate((50, 10, 1)):
            tape.nodes.append(_Node(func=None, args=(), kwargs={}, dependencies=(), edges=(),
                                    safe=True, signatures=(), storages=(("cpu", index),),
                                    sizes=(64,), time_ns=cost))
            tape.slots.append(_Slot(_Edge(index, 0), (), ("cpu", index), 64, 0, lambda: None))
        first = tape._solve("a" * 64, [True, True, True], [0, 1, 2])
        second = tape._solve("a" * 64, [True, True, True], [0, 1, 2])
        self.assertEqual(first, second)
        self.assertEqual(first.recompute_slots, (1, 2))
        self.assertEqual((first.retained_bytes, first.transient_bytes), (64, 64))
        self.assertEqual(first.estimated_replay_ns, 11)

    def test_reference_output_and_input_and_adapter_gradients(self):
        for search in (False, True):
            with self.subTest(dependency_search=search):
                self._check_adapter_gradients(search)

    def _check_adapter_gradients(self, search):
        class Adapter(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = torch.nn.Parameter(torch.ones(256))

            def forward(self, x):
                left = torch.sin(x * self.weight)
                right = torch.cos(x * self.weight)
                return left * right

        reference = Adapter()
        candidate = Adapter()
        baseline_x = torch.linspace(-1, 1, 256, requires_grad=True)
        actual_x = baseline_x.detach().clone().requires_grad_(True)
        expected = reference(baseline_x)
        expected.square().sum().backward()
        tensor_bytes = actual_x.numel() * actual_x.element_size()
        controller = TapeSACController(5 * tensor_bytes, dependency_search=search)
        with controller.context((actual_x,), candidate) as tape:
            warm = candidate(actual_x)
            tape.set_output(warm)
        warm.square().sum().backward()
        actual_x.grad = None
        candidate.weight.grad = None
        with controller.context((actual_x,), candidate) as tape:
            actual = candidate(actual_x)
            tape.set_output(actual)
        self.assertTrue(tape.plan.recompute_slots)
        replayed = []
        replay = tape._replay

        def record_replay(slot):
            value = replay(slot)
            replayed.append(slot)
            return value

        tape._replay = record_replay
        actual.square().sum().backward()
        self.assertTrue(replayed)
        self.assertTrue(set(replayed).issubset(tape.plan.recompute_slots))
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(actual_x.grad, baseline_x.grad)
        torch.testing.assert_close(candidate.weight.grad, reference.weight.grad)

    def test_replays_demanded_saved_producer(self):
        controller = TapeSACController(2048)
        x = torch.linspace(-1, 1, 256, requires_grad=True)
        warm, _ = _forward(controller, x)
        warm.sum().backward()
        plan = next(iter(controller.plans.values()))
        self.assertTrue(plan.recompute_slots)
        x2 = x.detach().clone().requires_grad_(True)
        actual, tape = _forward(controller, x2)
        actual.sum().backward()
        torch.testing.assert_close(x2.grad, x.grad)
        self.assertTrue(any(tape.slots[i].edge is not None for i in plan.recompute_slots))

    def test_shared_producer_is_replayed_once_per_closure(self):
        controller = TapeSACController(100000)
        x = torch.randn(32, requires_grad=True)
        with controller.context((x,)) as tape:
            shared = torch.sin(x)
            pair = shared + shared
            result = torch.sin(pair)
            tape.set_output(result)
        target = next(i for i, slot in enumerate(tape.slots)
                      if slot.edge is not None and str(tape.nodes[slot.edge.node].func) == "aten.add.Tensor")
        producer = tape.nodes[tape.slots[target].edge.node].edges[0].node
        original = tape.nodes[producer].func
        calls = []

        def count(*args, **kwargs):
            calls.append(1)
            return original(*args, **kwargs)

        tape.nodes[producer].func = count
        tape._retained.clear()
        torch.testing.assert_close(tape._replay(target), pair)
        self.assertEqual(len(calls), 1)

    def test_rng_replay_restores_state_on_success_and_error(self):
        controller = TapeSACController(2048)

        def forward(x):
            with controller.context((x,)) as tape:
                value = torch.sin(x) * torch.rand_like(x) + torch.cos(x) * torch.rand_like(x)
                tape.set_output(value)
            return value, tape

        x = torch.ones(256, requires_grad=True)
        torch.manual_seed(121)
        expected = torch.sin(x) * torch.rand_like(x) + torch.cos(x) * torch.rand_like(x)
        expected.sum().backward()
        gradient = x.grad.clone()
        x.grad = None
        torch.manual_seed(121)
        warm, _ = forward(x)
        warm.sum().backward()
        x.grad = None
        torch.manual_seed(121)
        actual, tape = forward(x)
        before = torch.get_rng_state().clone()
        actual.sum().backward()
        torch.testing.assert_close(x.grad, gradient)
        self.assertTrue(torch.equal(before, torch.get_rng_state()))
        random_slot = next(i for i in tape.plan.recompute_slots
                           if tape.slots[i].edge is not None
                           and tape.nodes[tape.slots[i].edge.node].rng is not None)
        node = tape.nodes[tape.slots[random_slot].edge.node]

        def fail(*args, **kwargs):
            raise RuntimeError("replay failure")

        node.func = fail
        with self.assertRaisesRegex(RuntimeError, "replay failure"):
            tape._replay(random_slot)
        self.assertTrue(torch.equal(before, torch.get_rng_state()))

    def test_custom_autograd_saved_tensors_are_mandatory(self):
        class Opaque(torch.autograd.Function):
            @staticmethod
            def forward(ctx, value):
                hidden = torch.sin(value)
                ctx.save_for_backward(hidden)
                return value * 2

            @staticmethod
            def backward(ctx, grad):
                (hidden,) = ctx.saved_tensors
                return grad * 2 + hidden * 0

        x = torch.randn(16, requires_grad=True)
        controller = TapeSACController(100000)
        with controller.context((x,)) as tape:
            value = Opaque.apply(x)
            tape.set_output(value)
        self.assertTrue(tape.slots)
        self.assertTrue(any(not tape._eligible(slot) for slot in tape.slots))
        value.sum().backward()
        torch.testing.assert_close(x.grad, torch.full_like(x, 2))

    def test_views_charge_backing_span(self):
        x = torch.randn(8, 8, requires_grad=True)
        controller = TapeSACController(100000)
        with controller.context((x,)) as tape:
            value = torch.sin(x[:, :1])
            tape.set_output(value)
        view_slot = next(s for s in tape.slots if s.metadata[2] == (8, 1))
        self.assertEqual(view_slot.nbytes, x.untyped_storage().nbytes())

    def test_budget_and_nested_hooks_fail_closed(self):
        x = torch.randn(128, requires_grad=True)
        with self.assertRaisesRegex(RuntimeError, "budget"):
            _forward(TapeSACController(1), x)
        with self.assertRaisesRegex(ValueError, "supported byte range"):
            make_tape_sac_controller(1e308)
        identity = lambda value: value
        with torch.autograd.graph.saved_tensors_hooks(identity, identity):
            with self.assertRaisesRegex(RuntimeError, "saved-tensor hooks"):
                _forward(TapeSACController(100000), x)
        with torch.autograd.graph.disable_saved_tensors_hooks("sentinel"):
            with self.assertRaisesRegex(RuntimeError, "hooks are disabled"):
                _forward(TapeSACController(100000), x)
            self.assertEqual(torch._C._autograd._saved_tensors_hooks_get_disabled_error_message(), "sentinel")

    def test_bucket_plan_reuse_graph_change_and_checkpoint(self):
        controller = TapeSACController(100000)
        _forward(controller, torch.randn(8, requires_grad=True))
        _forward(controller, torch.randn(12, requires_grad=True))
        self.assertEqual(len(controller.plans), 2)
        restored = TapeSACController(100000)
        restored.load_state_dict(controller.state_dict())
        self.assertEqual(restored.state_dict(), controller.state_dict())
        _forward(restored, torch.randn(8, requires_grad=True))
        with self.assertRaisesRegex(ValueError, "budget mismatch"):
            TapeSACController(100001).load_state_dict(controller.state_dict())
        with self.assertRaisesRegex(RuntimeError, "contract changed"):
            with restored.context((x := torch.randn(8, requires_grad=True),)) as tape:
                value = torch.sin(x) * torch.tanh(x)
                tape.set_output(value)

    def test_frozen_bf16_weight_alias_is_weak_and_versioned(self):
        model = torch.nn.Linear(8, 8, bias=False, dtype=torch.bfloat16)
        model.weight.requires_grad_(False)
        x = torch.randn(8, requires_grad=True)
        controller = TapeSACController(100000)
        with controller.context((x,), model) as tape:
            view = model.weight.t()
            saved = tape.pack(view)
            tape.set_output(x)
        self.assertIsInstance(saved, _Frozen)
        self.assertFalse(saved.root.strong)
        torch.testing.assert_close(saved.get(), view)
        with torch.no_grad():
            model.weight.add_(1)
        with self.assertRaisesRegex(RuntimeError, "modified"):
            saved.get()
