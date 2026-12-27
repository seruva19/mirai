"""Host-pin budget invariants for block swap.

The block-swap residency pins page-locked host memory to speed H2D copies.
CPU tests enforce budget invariants. CUDA tests check transfer and gradient parity:

* the budget is ``min(free_ram - floor, cap)`` -- a huge ``available`` no
  longer yields a huge budget, the cap is configurable, the floor is kept;
* pinned vs pageable staging is numerically identical, so lowering the cap
  changes footprint only, never training outputs.
"""

from __future__ import annotations

import os
import types
import threading
import unittest
from unittest import mock

from mirai.config.schema import MemoryConfig
from mirai.core.training.residency.block_swap import (
    BlockSwapManager,
    RoutedSwapRegion,
    bounded_pin_budget_bytes,
)
from mirai.core.training.residency.memory_safety import configure_memory_safety

try:
    import torch
    import torch.nn as nn
except ModuleNotFoundError:  # pragma: no cover
    torch = None
    nn = None

_GIB = 1024**3


class CudaBatchCopyTests(unittest.TestCase):
    @unittest.skipUnless(torch is not None and torch.cuda.is_available(), "requires CUDA")
    def test_write_combined_slot_lifetime_and_transfers(self):
        from mirai.core.training.residency import tensor_residency as tr

        for batched in ("0", "1"):
            with mock.patch.dict(os.environ, MIRAI_CUDA_WRITE_COMBINED="1", MIRAI_CUDA_BATCH_COPY=batched), \
                    mock.patch.object(tr, "_release_host_slot", wraps=tr._release_host_slot) as free:
                pool = tr.PinnedHostStagingPool(3 * 4096, slots=3)
                self.assertTrue(pool.write_combined)
                self.assertEqual(pool.pinned_bytes, 12288)
                self.assertTrue(all(slot.is_pinned() for slot in pool._buffers))
                view = pool._buffers[0][32:64]
                stream = torch.cuda.Stream()
                try:
                    with torch.cuda.stream(stream):
                        src = torch.arange(9001, dtype=torch.int32)
                        dst, = pool.copy_to_device([src], device="cuda", stream=stream)
                        aligned = torch.empty(8192, dtype=torch.uint8, device="cuda")

                        def fill(buffer, offset):
                            buffer[:] = bytes([offset // 4096 + 1]) * len(buffer)

                        self.assertEqual(pool.read_aligned_into(aligned, fill, alignment=4096, stream=stream), 2)
                        self.assertEqual(free.call_count, 0)
                finally:
                    pool.close()
                self.assertEqual(free.call_count, 2)
                del view
                self.assertEqual(free.call_count, 3)
                self.assertTrue(torch.equal(src, dst.cpu()))
                self.assertEqual(aligned.cpu().tolist(), [1] * 4096 + [2] * 4096)

    def test_driver_resolution_is_opt_in(self):
        from mirai.core.training.residency import tensor_residency as tr

        with mock.patch.dict(os.environ, MIRAI_CUDA_BATCH_COPY="bad"):
            with self.assertRaisesRegex(ValueError, "MIRAI_CUDA_BATCH_COPY"):
                tr.PinnedHostStagingPool(1024)
        with mock.patch.dict(os.environ, MIRAI_CUDA_BATCH_COPY="0", MIRAI_CUDA_WRITE_COMBINED="0"), mock.patch.object(
            tr, "_cuda_batch_copy", side_effect=AssertionError,
        ), mock.patch.object(tr.torch, "empty", return_value=None):
            tr.PinnedHostStagingPool(1024).close()

    @unittest.skipUnless(torch is not None and torch.cuda.is_available(), "requires CUDA")
    def test_cuda_batch_copy_multiple_waves_and_alias_order(self):
        from mirai.core.training.residency import tensor_residency as tr

        with mock.patch.dict(os.environ, MIRAI_CUDA_BATCH_COPY="1"):
            pool = tr.PinnedHostStagingPool(4 * 256)
        try:
            if pool._batch_copy is None:
                self.skipTest("requires cuMemcpyBatchAsync")
            stream = torch.cuda.Stream()
            with torch.cuda.stream(stream):
                sources = [torch.arange(n, dtype=torch.int32) for n in (71, 0, 257, 129)]
                copies = pool.copy_to_device(sources, device="cuda", stream=stream)
                views, backing = pool.copy_coalesced_to_device(sources, device="cuda", stream=stream)
                self.assertEqual(pool.pinned_bytes, 1024)
                if pool._batch_copy is None:
                    self.skipTest("driver reported unsupported batch copies")
                self.assertGreaterEqual(pool.batch_submissions, 6)
                self.assertGreaterEqual(pool.batched_chunks, 16)
                count = pool.batch_submissions
                alias = torch.empty(12, dtype=torch.int32, device="cuda")
                pool.copy_into([torch.arange(8, dtype=torch.int32), torch.full((8,), 42, dtype=torch.int32)],
                               [alias[:8], alias[4:]], stream=stream)
                self.assertEqual(pool.batch_submissions, count)
                stream.synchronize()
                self.assertEqual(alias.tolist(), [0, 1, 2, 3] + [42] * 8)
                for src, dst, view in zip(sources, copies, views, strict=True):
                    self.assertTrue(torch.equal(src, dst.cpu()))
                    self.assertTrue(torch.equal(src, view.cpu()))
                self.assertEqual(backing.device, stream.device)
                x = torch.randn(4, 71, device="cuda", requires_grad=True)
                scale = torch.tensor(0.125, device="cuda", requires_grad=True)

                def step(weight):
                    output = (x @ weight.float()) * scale
                    loss = output.square().mean()
                    return output, loss, *torch.autograd.grad(loss, (x, scale))

                torch.testing.assert_close(step(views[0]), step(sources[0].cuda()), rtol=0, atol=0)
                with torch.inference_mode():
                    frozen = pool.copy_to_device(sources, device="cuda", stream=stream)
                    for src, dst in zip(sources, frozen, strict=True):
                        self.assertTrue(torch.equal(src, dst.cpu()))
        finally:
            pool.close()

    @unittest.skipUnless(torch is not None and torch.cuda.is_available(), "requires CUDA")
    def test_cuda_batch_copy_error_and_unsupported(self):
        from mirai.core.training.residency.tensor_residency import PinnedHostStagingPool

        pool = PinnedHostStagingPool(512, slots=2)
        try:
            stream = torch.cuda.Stream()
            with torch.cuda.stream(stream):
                source = torch.arange(513, dtype=torch.int32)
                pool._batch_copy = mock.Mock(side_effect=RuntimeError("submission failed"))
                with self.assertRaisesRegex(RuntimeError, "submission failed"):
                    pool.copy_to_device([source], device="cuda", stream=stream)
                pool._batch_copy = unsupported = mock.Mock(return_value=False)
                result, = pool.copy_to_device([source], device="cuda", stream=stream)
                stream.synchronize()
                self.assertTrue(torch.equal(result.cpu(), source))
                unsupported.assert_called_once()
                self.assertIsNone(pool._batch_copy)
                self.assertEqual(pool.batch_submissions, 0)
        finally:
            pool.close()


class BoundedBudgetMathTests(unittest.TestCase):
    def test_cap_bounds_a_huge_available(self) -> None:
        # The configured cap bounds a larger available-memory value.
        budget = bounded_pin_budget_bytes(110 * _GIB, 0, 8 * _GIB)
        self.assertEqual(budget, 8 * _GIB)

    def test_headroom_wins_when_below_cap(self) -> None:
        # Available memory above the floor is smaller than the configured cap.
        budget = bounded_pin_budget_bytes(19 * _GIB, 16 * _GIB, 8 * _GIB)
        self.assertEqual(budget, 3 * _GIB)

    def test_floor_is_respected(self) -> None:
        budget = bounded_pin_budget_bytes(20 * _GIB, 16 * _GIB, 100 * _GIB)
        self.assertEqual(budget, 4 * _GIB)

    def test_never_negative_when_floor_exceeds_available(self) -> None:
        self.assertEqual(bounded_pin_budget_bytes(4 * _GIB, 16 * _GIB, 8 * _GIB), 0)

    def test_none_cap_is_legacy_unbounded(self) -> None:
        self.assertEqual(bounded_pin_budget_bytes(110 * _GIB, 0, None), 110 * _GIB)

    def test_cap_is_configurable(self) -> None:
        self.assertEqual(bounded_pin_budget_bytes(110 * _GIB, 0, 2 * _GIB), 2 * _GIB)
        self.assertEqual(bounded_pin_budget_bytes(110 * _GIB, 0, 32 * _GIB), 32 * _GIB)


@unittest.skipIf(torch is None, "torch not installed")
class HostPinBudgetPolicyTests(unittest.TestCase):
    def tearDown(self) -> None:
        configure_memory_safety(MemoryConfig())

    def _manager_on_fake_cuda(self) -> BlockSwapManager:
        mgr = BlockSwapManager(total_blocks=4, blocks_to_swap=2)
        # _host_pin_budget_bytes only needs a device that reports type "cuda"
        # and a live torch import -- no real CUDA context is created.
        mgr._device = types.SimpleNamespace(type="cuda")
        return mgr

    def test_huge_available_is_capped_by_policy(self) -> None:
        configure_memory_safety(
            MemoryConfig(minimum_system_memory_gib=0.0, max_pinned_host_gib=8.0)
        )
        mgr = self._manager_on_fake_cuda()
        with mock.patch("psutil.virtual_memory") as vm:
            vm.return_value.available = int(110 * _GIB)
            self.assertEqual(mgr._host_pin_budget_bytes(), 8 * _GIB)

    def test_cap_follows_config(self) -> None:
        configure_memory_safety(
            MemoryConfig(minimum_system_memory_gib=0.0, max_pinned_host_gib=2.0)
        )
        mgr = self._manager_on_fake_cuda()
        with mock.patch("psutil.virtual_memory") as vm:
            vm.return_value.available = int(110 * _GIB)
            self.assertEqual(mgr._host_pin_budget_bytes(), 2 * _GIB)

    def test_floor_still_applies_under_the_cap(self) -> None:
        configure_memory_safety(
            MemoryConfig(minimum_system_memory_gib=16.0, max_pinned_host_gib=8.0)
        )
        mgr = self._manager_on_fake_cuda()
        with mock.patch("psutil.virtual_memory") as vm:
            vm.return_value.available = int(19 * _GIB)
            self.assertEqual(mgr._host_pin_budget_bytes(), 3 * _GIB)

    def test_non_cuda_device_pins_nothing(self) -> None:
        mgr = BlockSwapManager(total_blocks=4, blocks_to_swap=2)
        mgr._device = types.SimpleNamespace(type="cpu")
        self.assertEqual(mgr._host_pin_budget_bytes(), 0)

    def test_missing_psutil_falls_back_to_bounded_cap_not_unlimited(self) -> None:
        # When free RAM cannot be read, the budget remains bounded by the cap.
        import sys

        configure_memory_safety(
            MemoryConfig(minimum_system_memory_gib=0.0, max_pinned_host_gib=8.0)
        )
        mgr = self._manager_on_fake_cuda()
        with mock.patch.dict(sys.modules, {"psutil": None}):
            budget = mgr._host_pin_budget_bytes()
        self.assertIsNotNone(budget)
        self.assertEqual(budget, 8 * _GIB)


@unittest.skipIf(torch is None, "torch not installed")
class PinAmountIsNumericallyInvariantTests(unittest.TestCase):
    """Pinned vs pageable staging must be bit-identical (only H2D speed differs)."""

    def _module(self) -> "nn.Module":
        torch.manual_seed(0)
        module = nn.Sequential(nn.Linear(8, 8), nn.LayerNorm(8))
        for parameter in module.parameters():
            parameter.requires_grad_(False)
        return module

    def test_routed_swap_reserves_companion_weights_as_resident(self) -> None:
        attention, experts = nn.Linear(4, 4, bias=False), nn.Linear(4, 8, bias=False)
        entry = nn.Sequential(experts)
        block = nn.Sequential(attention, entry).requires_grad_(False)
        dense = nn.Linear(4, 4, bias=False).requires_grad_(False)
        manager = BlockSwapManager(
            total_blocks=2, blocks_to_swap=2, mode="async",
            block_swap_transfer_strategy="routed_experts",
        )
        units = [(0, block), (1, dense)]
        self.assertEqual(
            manager.estimate_device_residency_reservations(
                units, routed_units={0: RoutedSwapRegion(experts, entry)},
            ),
            {"block_resident_set": 128, "block_transfer_window": 128},
        )
        with self.assertRaisesRegex(ValueError, "descendant"):
            manager.estimate_device_residency_reservations(
                units, routed_units={0: RoutedSwapRegion(dense, entry)},
            )

    def test_routed_swap_waits_at_expert_entry_after_attention(self) -> None:
        calls = []

        class Unit:
            device = "cpu"

            def load(self, device, *, stream):
                calls.append(("load", stream))
                self.device = device.type
                return "ready"

            def record_stream(self, stream):
                calls.append(("retain", stream))

            def offload(self):
                calls.append(("offload",))
                self.device = "cpu"

        manager = BlockSwapManager(
            total_blocks=2, blocks_to_swap=2, mode="async",
            block_swap_transfer_strategy="routed_experts",
        )
        manager._device = torch.device("cuda")
        manager._transfer_stream = "transfer"
        manager._units = {0: Unit(), 1: Unit()}
        consumer = mock.Mock()
        consumer.wait_event.side_effect = lambda event: calls.append(("wait", event))
        retirement = mock.Mock()
        retirement.record.side_effect = lambda stream: calls.append(("retire", stream))
        retirement.synchronize.side_effect = lambda: calls.append(("released",))
        with mock.patch.object(torch.cuda, "current_stream", return_value=consumer), mock.patch.object(
            torch.cuda, "Event", return_value=retirement,
        ):
            manager.before_block(0)
            calls.append(("attention",))
            manager._wait_for_block(0)
            calls.append(("experts",))
            manager.after_block(0)
            self.assertEqual(manager._units[1].device, "cpu")
            manager.before_block(1)
        self.assertEqual(calls, [
            ("load", "transfer"), ("attention",), ("wait", "ready"),
            ("retain", consumer), ("experts",), ("retire", consumer), ("offload",),
            ("released",), ("load", "transfer"),
        ])

    @unittest.skipUnless(torch is not None and torch.cuda.is_available(), "requires CUDA")
    def test_routed_swap_checkpoint_recompute_matches_resident_gradients(self) -> None:
        import copy
        from torch.utils.checkpoint import checkpoint

        block = nn.Sequential(nn.Linear(8, 8), nn.SiLU(), nn.Linear(8, 8)).cuda()
        block[-1].requires_grad_(False)
        reference = copy.deepcopy(block)
        manager = BlockSwapManager(
            total_blocks=1, blocks_to_swap=1, mode="async",
            block_swap_transfer_strategy="routed_experts",
        )
        manager.bind([(0, block)], device="cuda", routed_units={0: RoutedSwapRegion(block[-1], block[-1])})
        try:
            self.assertEqual(block[0].weight.device.type, "cuda")
            self.assertEqual(block[-1].weight.device.type, "cpu")

            def run(value):
                manager.before_block(0)
                return block(value)

            source = torch.randn(3, 8, device="cuda", requires_grad=True)
            expected_input = source.detach().clone().requires_grad_()
            actual = checkpoint(run, source, use_reentrant=False)
            manager.after_block(0)
            expected = reference(expected_input)
            actual.square().sum().backward()
            expected.square().sum().backward()
            manager.finish_backward()
            torch.testing.assert_close(actual, expected)
            torch.testing.assert_close(source.grad, expected_input.grad)
            torch.testing.assert_close(block[0].weight.grad, reference[0].weight.grad)
            self.assertEqual(block[-1].weight.device.type, "cpu")
        finally:
            manager.release_device()
        self.assertFalse(block[-1]._forward_pre_hooks)

    def test_split_block_reserves_only_active_prelude_and_routed_window(self) -> None:
        # Three swapped MoE blocks (each 64 B attention + 256 B experts) plus one dense block (64 B).
        blocks = []
        routed = {}
        for idx in range(3):
            attn = nn.Linear(4, 4, bias=False)
            experts = nn.Linear(4, 16, bias=False)
            entry = nn.Sequential(experts)
            block = nn.Sequential(attn, entry).requires_grad_(False)
            blocks.append((idx, block))
            routed[idx] = RoutedSwapRegion(experts, entry)
        dense = nn.Linear(4, 4, bias=False).requires_grad_(False)
        blocks.append((3, dense))

        routed_mgr = BlockSwapManager(
            total_blocks=4, blocks_to_swap=4, mode="async",
            block_swap_transfer_strategy="routed_experts",
        )
        split_mgr = BlockSwapManager(
            total_blocks=4, blocks_to_swap=4, mode="async",
            block_swap_transfer_strategy="split_block",
        )
        routed_res = routed_mgr.estimate_device_residency_reservations(blocks, routed_units=routed)
        split_res = split_mgr.estimate_device_residency_reservations(blocks, routed_units=routed)
        # routed_experts pins all four non-expert companions (4 * 64 = 256 B) resident.
        self.assertEqual(routed_res, {"block_resident_set": 256, "block_transfer_window": 256})
        # split_block holds zero steady resident bytes and bounds transfer to 1 expert + 2 preludes.
        self.assertEqual(split_res, {"block_resident_set": 0, "block_transfer_window": 256 + 128})
        self.assertLess(split_res["block_resident_set"], routed_res["block_resident_set"])
        # Sync or disk-backed modes fail closed for split_block.
        with self.assertRaisesRegex(ValueError, "asynchronous RAM-backed"):
            BlockSwapManager(
                total_blocks=4, blocks_to_swap=2, mode="sync",
                block_swap_transfer_strategy="split_block",
            )
        with self.assertRaisesRegex(ValueError, "asynchronous RAM-backed"):
            BlockSwapManager(
                total_blocks=4, blocks_to_swap=2, mode="async",
                block_swap_transfer_strategy="split_block",
                disk_offload_dir="offload_tmp",
            )

    def test_split_block_event_order_stages_prelude_overlaps_moe_and_prefetches_next_prelude(self) -> None:
        calls: list[tuple[object, ...]] = []

        class _Unit:
            def __init__(self, label: str) -> None:
                self.label = label
                self.device = "cpu"
                self.bytes = 64
                self.backing_store_bytes = 0

            def load(self, device, *, stream=None):
                calls.append(("load", self.label, stream))
                self.device = device.type
                return f"ready:{self.label}" if stream is not None else None

            def record_stream(self, stream):
                calls.append(("retain", self.label, stream))

            def offload(self):
                calls.append(("offload", self.label))
                self.device = "cpu"

        manager = BlockSwapManager(
            total_blocks=2, blocks_to_swap=2, mode="async",
            block_swap_transfer_strategy="split_block",
        )
        manager._device = torch.device("cuda")
        manager._transfer_stream = "transfer"
        manager._prelude_units = {0: _Unit("attn0"), 1: _Unit("attn1")}
        manager._units = {0: _Unit("moe0"), 1: _Unit("moe1")}
        consumer = mock.Mock()
        consumer.wait_event.side_effect = lambda event: calls.append(("wait", event))
        retirement = mock.Mock()
        retirement.record.side_effect = lambda stream: calls.append(("retire", stream))
        retirement.synchronize.side_effect = lambda: calls.append(("released",))
        with mock.patch.object(torch.cuda, "current_stream", return_value=consumer), mock.patch.object(
            torch.cuda, "Event", return_value=retirement,
        ):
            # Block 0: stage attn0 first, launch async moe0 during Attention0,
            # wait for moe0 at entrypoint and prefetch attn1 during Experts0.
            manager.before_block(0)
            calls.append(("attention0",))
            manager._on_routed_entry(0)
            calls.append(("experts0",))
            manager.after_block(0)
            # Block 1: attn1 is already prefetched on transfer stream -> wait_event only, no blocking load!
            manager.before_block(1)
            calls.append(("attention1",))
            manager._on_routed_entry(1)
            calls.append(("experts1",))
            manager.after_block(1)

        self.assertEqual(
            calls,
            [
                ("load", "attn0", None),
                ("load", "moe0", "transfer"),
                ("attention0",),
                ("wait", "ready:moe0"),
                ("retain", "moe0", consumer),
                ("load", "attn1", "transfer"),
                ("experts0",),
                ("retire", consumer),
                ("offload", "moe0"),
                ("retire", consumer),
                ("offload", "attn0"),
                ("wait", "ready:attn1"),
                ("retain", "attn1", consumer),
                ("released",),
                ("released",),
                ("load", "moe1", "transfer"),
                ("attention1",),
                ("wait", "ready:moe1"),
                ("retain", "moe1", consumer),
                ("experts1",),
                ("retire", consumer),
                ("offload", "moe1"),
                ("retire", consumer),
                ("offload", "attn1"),
            ],
        )
        self.assertEqual(
            [(e.kind, e.block_idx) for e in manager.events],
            [
                ("prelude_swap_in", 0),
                ("prefetch", 0),
                ("swap_in", 0),
                ("prelude_prefetch", 1),
                ("swap_out", 0),
                ("prefetch_done", 0),
                ("prelude_swap_in", 1),
                ("prefetch", 1),
                ("swap_in", 1),
                ("swap_out", 1),
                ("prefetch_done", 1),
            ],
        )

    def test_split_block_backward_hooks_offload_moe_before_prelude(self) -> None:
        # Verify on CPU via mocked CUDA bind that backward offloads heavy MoE on
        # entrypoint backward before Attention/prelude offloads on block backward.
        offload_order: list[tuple[str, str]] = []

        class _Block(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.attn = nn.Linear(4, 4, bias=False)
                self.attn.weight.requires_grad_(False)
                self.attn_lora = nn.Linear(4, 4, bias=False)
                self.moe = nn.Sequential(nn.Linear(4, 4, bias=False))
                self.moe[0].weight.requires_grad_(False)

            def forward(self, x):
                h = self.attn(x) + self.attn_lora(x)
                return self.moe(h)

        block = _Block()
        manager = BlockSwapManager(
            total_blocks=1, blocks_to_swap=1, mode="async",
            block_swap_transfer_strategy="split_block",
        )
        fake_stream = mock.Mock()
        fake_event = mock.Mock()
        orig_load = None
        from mirai.core.training.residency import tensor_residency as tr

        orig_load = tr.ImmutableModuleResidency.load

        def _cpu_load(self_unit, device, *, stream=None):
            _ = device, stream
            return orig_load(self_unit, torch.device("cpu"))

        with mock.patch.object(torch.cuda, "Stream", return_value=fake_stream), mock.patch.object(
            torch.cuda, "current_stream", return_value=fake_stream
        ), mock.patch.object(torch.cuda, "Event", return_value=fake_event), mock.patch.object(
            torch.cuda, "is_available", return_value=False
        ), mock.patch.object(tr.ImmutableModuleResidency, "load", _cpu_load):
            manager.bind(
                [(0, block)],
                device="cuda",
                routed_units={0: RoutedSwapRegion(block.moe[0], block.moe)},
            )
            routed_unit = manager._units[0]
            prelude_unit = manager._prelude_units[0]
            orig_routed_offload = routed_unit.offload
            orig_prelude_offload = prelude_unit.offload

            def _track_routed_offload():
                offload_order.append(("moe_offload", prelude_unit.device))
                orig_routed_offload()

            def _track_prelude_offload():
                offload_order.append(("prelude_offload", routed_unit.device))
                orig_prelude_offload()

            routed_unit.offload = _track_routed_offload
            prelude_unit.offload = _track_prelude_offload
            try:
                # Simulate active forward -> backward without after_block offloading early.
                manager.before_block(0)
                x = torch.randn(2, 4, requires_grad=True)
                out = block(x)
                # Ensure both units are marked non-cpu so backward hooks execute offload.
                routed_unit._device = torch.device("cuda")
                prelude_unit._device = torch.device("cuda")
                out.square().sum().backward()
                self.assertEqual(
                    offload_order,
                    [("moe_offload", "cuda"), ("prelude_offload", "cpu")],
                )
                self.assertIsNotNone(block.attn_lora.weight.grad)
                self.assertIsNotNone(x.grad)
            finally:
                manager.release_device()
        self.assertFalse(block.moe._forward_pre_hooks)
        self.assertFalse(block.moe._backward_hooks)
        self.assertFalse(block._backward_hooks)

    @unittest.skipUnless(torch is not None and torch.cuda.is_available(), "requires CUDA")
    def test_split_block_checkpoint_recompute_matches_resident_gradients(self) -> None:
        import copy
        from torch.utils.checkpoint import checkpoint

        class _SplitToyBlock(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.attn = nn.Linear(8, 8, bias=False)
                self.attn.weight.requires_grad_(False)
                self.adapter = nn.Linear(8, 8, bias=False)
                self.act = nn.SiLU()
                self.experts = nn.Linear(8, 8, bias=False)
                self.experts.weight.requires_grad_(False)

            def forward(self, x):
                return self.experts(self.act(self.attn(x) + self.adapter(x)))

        torch.manual_seed(17)
        blocks = nn.ModuleList([_SplitToyBlock().cuda(), _SplitToyBlock().cuda()])
        reference = copy.deepcopy(blocks)
        manager = BlockSwapManager(
            total_blocks=2, blocks_to_swap=2, mode="async",
            block_swap_transfer_strategy="split_block",
        )
        manager.bind(
            [(0, blocks[0]), (1, blocks[1])],
            device="cuda",
            routed_units={
                0: RoutedSwapRegion(blocks[0].experts, blocks[0].experts),
                1: RoutedSwapRegion(blocks[1].experts, blocks[1].experts),
            },
        )
        try:
            # Both prelude (attn) and routed (experts) start offloaded; trainable adapter stays on CUDA.
            for idx in range(2):
                self.assertEqual(blocks[idx].attn.weight.device.type, "cpu")
                self.assertEqual(blocks[idx].experts.weight.device.type, "cpu")
                self.assertEqual(blocks[idx].adapter.weight.device.type, "cuda")

            def run_block(index, value):
                manager.before_block(index)
                return blocks[index](value)

            source = torch.randn(3, 8, device="cuda", requires_grad=True)
            expected_input = source.detach().clone().requires_grad_()
            actual = source
            expected = expected_input
            for idx in range(2):
                actual = checkpoint(run_block, idx, actual, use_reentrant=False)
                manager.after_block(idx)
                expected = reference[idx](expected)
            actual.square().sum().backward()
            expected.square().sum().backward()
            manager.finish_backward()
            torch.testing.assert_close(actual, expected)
            torch.testing.assert_close(source.grad, expected_input.grad)
            for idx in range(2):
                torch.testing.assert_close(
                    blocks[idx].adapter.weight.grad, reference[idx].adapter.weight.grad
                )
                self.assertEqual(blocks[idx].attn.weight.device.type, "cpu")
                self.assertEqual(blocks[idx].experts.weight.device.type, "cpu")
        finally:
            manager.release_device()
        self.assertFalse(blocks[0].experts._forward_pre_hooks)
        self.assertFalse(blocks[1].experts._forward_pre_hooks)

    @unittest.skipUnless(
        torch is not None and torch.cuda.is_available(),
        "pinned host allocation requires an available accelerator",
    )
    def test_staged_values_match_across_pin_budgets(self) -> None:
        from mirai.core.training.residency.tensor_residency import ImmutableModuleResidency

        pageable = ImmutableModuleResidency(self._module(), pin_budget_bytes=0)
        pinned = ImmutableModuleResidency(
            self._module(), pin_budget_bytes=64 * 1024 * 1024
        )
        # Same seed -> identical source weights; pinning must not perturb bytes.
        page_state = dict(pageable.module.state_dict())
        pin_state = dict(pinned.module.state_dict())
        self.assertEqual(page_state.keys(), pin_state.keys())
        for key in page_state:
            torch.testing.assert_close(
                page_state[key], pin_state[key], rtol=0, atol=0
            )
        # pin_budget=0 keeps everything pageable; the large budget pins.
        self.assertEqual(pageable.pinned_bytes, 0)
        self.assertGreater(pinned.pinned_bytes, 0)

    def test_cpu_load_result_is_identical(self) -> None:
        from mirai.core.training.residency.tensor_residency import ImmutableModuleResidency

        pageable = ImmutableModuleResidency(self._module(), pin_budget_bytes=0)
        pinned = ImmutableModuleResidency(
            self._module(), pin_budget_bytes=64 * 1024 * 1024
        )
        pageable.load("cpu")
        pinned.load("cpu")
        for key, value in pageable.module.state_dict().items():
            torch.testing.assert_close(
                value, pinned.module.state_dict()[key], rtol=0, atol=0
            )

    @mock.patch.dict(os.environ, MIRAI_CUDA_WRITE_COMBINED="0", MIRAI_CUDA_BATCH_COPY="0")
    def test_staging_ring_reuses_slots_after_transfer_events(self) -> None:
        from mirai.core.training.residency.tensor_residency import PinnedHostStagingPool

        class Event:
            def record(self, stream):
                self.stream = stream

            def synchronize(self):
                waits.append((self.stream, threading.get_ident()))

        waits = []
        owner = threading.get_ident()
        allocate = torch.empty
        with mock.patch.object(torch, "empty", side_effect=lambda *args, **kwargs: allocate(
            *args, **{key: value for key, value in kwargs.items() if key != "pin_memory"}
        )), mock.patch.object(torch.cuda, "Event", Event), torch.inference_mode():
            pool = PinnedHostStagingPool(11, slots=2)
            self.assertEqual(pool.pinned_bytes, 8)
            try:
                sources = [torch.arange(7, dtype=torch.bfloat16), torch.tensor(42), torch.empty(0)]
                copies = pool.copy_to_device(sources, device="cpu", stream="transfer")
                for source, copied in zip(sources, copies, strict=True):
                    torch.testing.assert_close(source, copied, rtol=0, atol=0)
                self.assertEqual(len(waits), 4)
                self.assertTrue(all(stream == "transfer" and thread != owner for stream, thread in waits))
            finally:
                pool.close()
            self.assertEqual(pool.pinned_bytes, 0)
            self.assertEqual(len(waits), 6)

    @unittest.skipUnless(torch is not None and torch.cuda.is_available(), "requires CUDA")
    def test_block_swap_staging_matches_resident_output_and_gradients(self) -> None:
        import copy

        block = self._module()
        reference = copy.deepcopy(block).to("cuda")
        block[0].bias.requires_grad_(True)
        reference[0].bias.requires_grad_(True)
        manager = BlockSwapManager(
            total_blocks=1, blocks_to_swap=1, mode="async",
            block_swap_transfer_strategy="pinned_staging",
        )
        manager.bind([(0, block)], device="cuda")
        try:
            with torch.no_grad():
                block[0].bias.data = block[0].bias.data.to("cuda")
            self.assertGreater(manager.snapshot()["host_staging_pinned_bytes"], 0)
            self.assertEqual(manager._units[0].pinned_bytes, 0)
            for _ in range(2):
                source = torch.randn(3, 8, device="cuda", requires_grad=True)
                expected_input = source.detach().clone().requires_grad_()
                manager.before_block(0)
                result = block(source)
                expected = reference(expected_input)
                result.square().sum().backward()
                expected.square().sum().backward()
                torch.testing.assert_close(result, expected)
                torch.testing.assert_close(source.grad, expected_input.grad)
                torch.testing.assert_close(block[0].bias.grad, reference[0].bias.grad)
                manager.after_block(0)
                manager.finish_backward()
        finally:
            manager.release_device()
        self.assertEqual(manager.snapshot()["host_staging_pinned_bytes"], 0)

    def test_split_block_rejects_shared_frozen_tensors_across_regions_and_blocks(self) -> None:
        from mirai.core.training.residency.block_swap import RoutedSwapRegion

        class _Block(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.attn = torch.nn.Linear(4, 4, bias=False)
                self.mlp = torch.nn.Module()
                self.mlp.experts = torch.nn.Linear(4, 4, bias=False)
                for param in self.parameters():
                    param.requires_grad_(False)

        # Cross-region alias (attention shares frozen parameter with routed experts).
        tied = _Block()
        tied.mlp.experts.weight = tied.attn.weight
        manager = BlockSwapManager(
            total_blocks=1, blocks_to_swap=1, mode="async",
            block_swap_transfer_strategy="split_block",
        )
        with self.assertRaisesRegex(ValueError, "disjoint frozen tensors"):
            manager.estimate_device_residency_reservations(
                [(0, tied)], routed_units={0: RoutedSwapRegion(tied.mlp.experts, tied.mlp)}
            )

        # Cross-block alias (two swapped blocks share a frozen prelude weight).
        b0, b1 = _Block(), _Block()
        b1.attn.weight = b0.attn.weight
        manager2 = BlockSwapManager(
            total_blocks=2, blocks_to_swap=2, mode="async",
            block_swap_transfer_strategy="split_block",
        )
        with self.assertRaisesRegex(ValueError, "disjoint frozen tensors"):
            manager2.estimate_device_residency_reservations(
                [(0, b0), (1, b1)],
                routed_units={
                    0: RoutedSwapRegion(b0.mlp.experts, b0.mlp),
                    1: RoutedSwapRegion(b1.mlp.experts, b1.mlp),
                },
            )

        # Cross-block alias in routed_experts: both directions (experts0 <-> attn1 and attn0 <-> experts1).
        for share_direction in ("experts0_to_attn1", "attn0_to_experts1"):
            rb0, rb1 = _Block(), _Block()
            if share_direction == "experts0_to_attn1":
                rb1.attn.weight = rb0.mlp.experts.weight
            else:
                rb1.mlp.experts.weight = rb0.attn.weight
            routed_mgr = BlockSwapManager(
                total_blocks=2, blocks_to_swap=2, mode="async",
                block_swap_transfer_strategy="routed_experts",
            )
            with self.assertRaisesRegex(ValueError, "disjoint frozen tensors"):
                routed_mgr.estimate_device_residency_reservations(
                    [(0, rb0), (1, rb1)],
                    routed_units={
                        0: RoutedSwapRegion(rb0.mlp.experts, rb0.mlp),
                        1: RoutedSwapRegion(rb1.mlp.experts, rb1.mlp),
                    },
                )

        # Shared submodule registered under both attention and the routed subtree (root and descendant).
        for strategy in ("split_block", "routed_experts"):
            same_root = _Block()
            same_root.attn = same_root.mlp.experts
            mgr_root = BlockSwapManager(
                total_blocks=1, blocks_to_swap=1, mode="async",
                block_swap_transfer_strategy=strategy,
            )
            with self.assertRaisesRegex(ValueError, "single path|exclusively"):
                mgr_root.estimate_device_residency_reservations(
                    [(0, same_root)],
                    routed_units={0: RoutedSwapRegion(same_root.mlp.experts, same_root.mlp)},
                )

            shared_child = _Block()
            shared_sub = torch.nn.Linear(4, 4, bias=False)
            shared_sub.weight.requires_grad_(False)
            shared_child.attn = torch.nn.Sequential(shared_sub)
            shared_child.mlp.experts = torch.nn.Sequential(shared_sub)
            mgr_child = BlockSwapManager(
                total_blocks=1, blocks_to_swap=1, mode="async",
                block_swap_transfer_strategy=strategy,
            )
            with self.assertRaisesRegex(ValueError, "single path|exclusively"):
                mgr_child.estimate_device_residency_reservations(
                    [(0, shared_child)],
                    routed_units={
                        0: RoutedSwapRegion(shared_child.mlp.experts, shared_child.mlp)
                    },
                )

    def test_split_block_retires_abandoned_prelude_prefetch_on_skipped_layers(self) -> None:
        class _Unit:
            def __init__(self, label: str) -> None:
                self.label = label
                self.device = "cpu"
                self.bytes = 64
                self.backing_store_bytes = 0

            def load(self, device, *, stream=None):
                self.device = device.type
                return f"ready:{self.label}" if stream is not None else None

            def record_stream(self, stream):
                _ = stream

            def offload(self):
                self.device = "cpu"

        class _FakeStream:
            def wait_event(self, event):
                _ = event

        class _FakeEvent:
            def record(self, stream):
                _ = stream

            def synchronize(self):
                pass

        # Default uniform/index plan keeps block 0 resident and swaps blocks 1..4.
        manager = BlockSwapManager(
            total_blocks=5, blocks_to_swap=4, mode="async",
            block_swap_transfer_strategy="split_block",
        )
        resident = set(manager.plan.resident_set)
        swapped = [idx for idx in range(5) if idx not in resident]
        self.assertEqual(resident, {0})
        self.assertEqual(swapped, [1, 2, 3, 4])
        manager._device = torch.device("cuda")
        manager._transfer_stream = "transfer"
        manager._prelude_units = {i: _Unit(f"attn{i}") for i in range(5)}
        manager._units = {i: _Unit(f"moe{i}") for i in range(5)}
        for idx in resident:
            manager._prelude_units[idx].device = "cuda"
            manager._units[idx].device = "cuda"

        peak_swapped_preludes = 0

        def _active_swapped_preludes() -> int:
            return sum(
                1 for idx in swapped if manager._prelude_units[idx].device != "cpu"
            )

        with mock.patch.object(
            torch.cuda, "current_stream", return_value=_FakeStream()
        ), mock.patch.object(torch.cuda, "Event", _FakeEvent):
            # Swapped block 1 runs and prefetches prelude 2.
            manager.before_block(1)
            manager._on_routed_entry(1)
            peak_swapped_preludes = max(peak_swapped_preludes, _active_swapped_preludes())
            manager.after_block(1)
            self.assertEqual(manager._prelude_units[2].device, "cuda")

            # Residual-cache hit skips block 2, jumping straight to block 3.
            manager.before_block(3)
            self.assertEqual(manager._prelude_units[2].device, "cpu")
            self.assertEqual(manager._prelude_units[3].device, "cuda")
            peak_swapped_preludes = max(peak_swapped_preludes, _active_swapped_preludes())
            manager._on_routed_entry(3)
            peak_swapped_preludes = max(peak_swapped_preludes, _active_swapped_preludes())
            manager.after_block(3)

            # Jumping from swapped block 1 directly to resident block 0 retires prelude 2
            # via the resident early-return path.
            manager.before_block(1)
            manager._on_routed_entry(1)
            manager.after_block(1)
            self.assertEqual(manager._prelude_units[2].device, "cuda")
            manager.before_block(0)
            self.assertEqual(manager._prelude_units[2].device, "cpu")
            self.assertEqual(manager._prelude_units[0].device, "cuda")

        self.assertLessEqual(peak_swapped_preludes, 2)

    def test_enforce_module_pin_budget_demotes_over_budget_pinned_tensors_on_rebind(self) -> None:
        from mirai.core.training.residency.block_swap import _enforce_module_pin_budget

        mod = torch.nn.Sequential(
            torch.nn.Linear(4, 4, bias=False),  # 64 bytes
            torch.nn.Linear(4, 4, bias=False),  # 64 bytes
        )
        for param in mod.parameters():
            param.requires_grad_(False)

        pinned_ptrs = {mod[1].weight.data.data_ptr()}
        demoted: list[int] = []
        orig_empty_like = torch.empty_like

        def _fake_is_pinned(tensor):
            return tensor.data_ptr() in pinned_ptrs

        def _tracking_empty_like(tensor, *args, **kwargs):
            out = orig_empty_like(tensor, *args, **kwargs)
            demoted.append(tensor.data_ptr())
            return out

        with mock.patch.object(
            torch.Tensor, "is_pinned", _fake_is_pinned
        ), mock.patch.object(torch, "empty_like", side_effect=_tracking_empty_like):
            # Budget 80 bytes fits layer 0 (64 B), so already-pinned layer 1 (64 B) must be demoted.
            _enforce_module_pin_budget(mod, 80)
        self.assertEqual(len(demoted), 1)
        self.assertNotIn(mod[1].weight.data.data_ptr(), pinned_ptrs)

    def test_pinned_staging_rebind_demotes_existing_pinned_masters_before_pool_alloc(self) -> None:
        from mirai.core.training.residency import block_swap as bs_mod

        mod = torch.nn.Sequential(
            torch.nn.Linear(4, 4, bias=False),  # 64 bytes
            torch.nn.Linear(4, 4, bias=False),  # 64 bytes
        )
        for param in mod.parameters():
            param.requires_grad_(False)

        pinned_ptrs = {
            mod[0].weight.data.data_ptr(),
            mod[1].weight.data.data_ptr(),
        }
        pool_budget_cap = 256
        pool_allocations: list[int] = []
        observed_pinned_at_pool_init: list[int] = []
        orig_empty_like = torch.empty_like

        def _fake_is_pinned(tensor):
            return tensor.data_ptr() in pinned_ptrs

        def _tracking_empty_like(tensor, *args, **kwargs):
            out = orig_empty_like(tensor, *args, **kwargs)
            if not kwargs.get("pin_memory", False):
                pinned_ptrs.discard(tensor.data_ptr())
            return out

        class _FakeStagingPool:
            def __init__(self, budget: int) -> None:
                # Existing pinned masters must already be demoted before staging pool allocation.
                observed_pinned_at_pool_init.append(len(pinned_ptrs))
                self.pinned_bytes = int(budget)
                pool_allocations.append(self.pinned_bytes)
                self.batch_submissions = 0
                self.batched_chunks = 0
                self.write_combined = False

            def close(self) -> None:
                self.pinned_bytes = 0

        manager = BlockSwapManager(
            total_blocks=1,
            blocks_to_swap=1,
            mode="async",
            block_swap_transfer_strategy="pinned_staging",
        )
        with mock.patch.object(
            torch.Tensor, "is_pinned", _fake_is_pinned
        ), mock.patch.object(
            torch, "empty_like", side_effect=_tracking_empty_like
        ), mock.patch.object(
            torch.cuda, "Stream", return_value="fake-stream"
        ), mock.patch.object(
            bs_mod, "PinnedHostStagingPool", _FakeStagingPool
        ), mock.patch.object(
            manager, "_host_pin_budget_bytes", return_value=pool_budget_cap
        ):
            manager.bind([(0, mod)], device="cuda")
            try:
                self.assertEqual(observed_pinned_at_pool_init, [0])
                self.assertEqual(len(pinned_ptrs), 0)
                self.assertEqual(manager._units[0].pinned_bytes, 0)
                total_pinned = (
                    sum(
                        int(p.numel()) * int(p.element_size())
                        for p in mod.parameters()
                        if p.data.data_ptr() in pinned_ptrs
                    )
                    + manager.snapshot()["host_staging_pinned_bytes"]
                )
                self.assertLessEqual(total_pinned, pool_budget_cap)
                self.assertEqual(pool_allocations, [pool_budget_cap])
            finally:
                manager.release_device()

    def test_intra_block_split_suppresses_external_layerwise_prefetch_within_window(self) -> None:
        class _Unit:
            def __init__(self, label: str, size: int = 1024) -> None:
                self.label = label
                self.bytes = size
                self.device = "cpu"
                self.loads = 0

            def load(self, device, *, stream=None):
                self.device = device.type
                self.loads += 1
                return f"ready:{self.label}" if stream is not None else None

            def record_stream(self, stream):
                _ = stream

            def offload(self):
                self.device = "cpu"

        class _FakeStream:
            def wait_event(self, event):
                _ = event

        class _FakeEvent:
            def record(self, stream):
                _ = stream

            def synchronize(self):
                pass

        for strategy in ("split_block", "routed_experts"):
            manager = BlockSwapManager(
                total_blocks=4,
                blocks_to_swap=4,
                mode="async",
                block_swap_transfer_strategy=strategy,
            )
            manager._device = torch.device("cuda")
            manager._transfer_stream = "transfer"
            manager._units = {i: _Unit(f"moe{i}", size=2048) for i in range(4)}
            if strategy == "split_block":
                manager._prelude_units = {i: _Unit(f"attn{i}", size=512) for i in range(4)}
            manager._backward_active = True

            peak_routed_bytes = 0
            reserved = manager.device_residency_reservations()["block_transfer_window"]

            with mock.patch.object(
                torch.cuda, "current_stream", return_value=_FakeStream()
            ), mock.patch.object(torch.cuda, "Event", _FakeEvent):
                # External layerwise lookahead prefetch before entering layer 3 must be suppressed.
                manager.prefetch_block(2)
                self.assertEqual(manager._units[2].device, "cpu")
                self.assertEqual(manager._units[2].loads, 0)
                self.assertFalse(
                    any(e.kind == "prefetch" and e.block_idx == 2 for e in manager.events)
                )

                with manager.hold_layer_residency(3):
                    # Calling external prefetch while layer 3 is held must not co-locate layer 2 routed weights.
                    manager.prefetch_block(2)
                    self.assertEqual(manager._units[2].device, "cpu")
                    active_routed = sum(
                        u.bytes for u in manager._units.values() if u.device != "cpu"
                    )
                    active_prelude = sum(
                        u.bytes for u in manager._prelude_units.values() if u.device != "cpu"
                    )
                    peak_routed_bytes = max(peak_routed_bytes, active_routed)
                    self.assertLessEqual(active_routed + active_prelude, reserved)

                self.assertEqual(manager._units[3].device, "cpu")
                self.assertEqual(peak_routed_bytes, 2048)


if __name__ == "__main__":
    unittest.main()
