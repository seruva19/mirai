"""Behavioral contract for block residency transitions."""

from __future__ import annotations

import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

from mirai.config.schema import (
    InferenceConfig,
    MemoryConfig,
    ModelConfig,
    ModelParams,
    StrategyConfig,
    TrainingConfig,
    TrainingSection,
)
from mirai.core.builtins import register_builtin_components
from mirai.core.training.residency.block_swap import BlockSwapManager
from mirai.core.training.residency.device_placement import (
    WeightResidencyExecutionMode,
    configure_inference_weight_residency,
    resolve_inference_weight_residency,
)
from mirai.core.training.residency.selective_checkpoint import (
    make_selective_checkpoint_context_fn,
)
from mirai.core.training.residency.activation_offload import (
    ActivationOffloadPolicy,
    ActivationOffloadRegion,
    SelectiveActivationOffload,
    _LayeredTensor,
    prepare_activation_offload,
)
from mirai.core.training.residency.activation_compression import (
    Int8ActivationCompression,
    LowRankActivationCompression,
)
from mirai.core.training.trainer import Trainer

try:
    import torch
except ModuleNotFoundError:  # pragma: no cover
    torch = None


class BlockSwapManagerTests(unittest.TestCase):
    @unittest.skipIf(torch is None, "torch not installed")
    def test_selective_checkpoint_preserves_output_and_gradient(self) -> None:
        import torch.utils.checkpoint as checkpoint

        weight = torch.randn(4, 4)
        reference_x = torch.randn(3, 4, requires_grad=True)
        actual_x = reference_x.detach().clone().requires_grad_(True)

        def operation(x):
            return torch.sin(x @ weight).square()

        reference = operation(reference_x)
        actual = checkpoint.checkpoint(
            operation,
            actual_x,
            use_reentrant=False,
            context_fn=make_selective_checkpoint_context_fn(),
        )
        torch.testing.assert_close(actual, reference)
        reference.sum().backward()
        actual.sum().backward()
        torch.testing.assert_close(actual_x.grad, reference_x.grad)

    def test_sync_mode_events(self) -> None:
        mgr = BlockSwapManager(total_blocks=4, blocks_to_swap=2, mode="sync")
        mgr.reset_step()
        for idx in range(4):
            mgr.before_block(idx)
            mgr.after_block(idx)
        kinds = [e.kind for e in mgr.events]
        self.assertEqual(kinds, ["swap_in", "swap_out", "swap_in", "swap_out"])

    def test_async_mode_emits_prefetch_events(self) -> None:
        mgr = BlockSwapManager(total_blocks=4, blocks_to_swap=2, mode="async")
        mgr.reset_step()
        for idx in range(4):
            mgr.before_block(idx)
            mgr.after_block(idx)
        kinds = [e.kind for e in mgr.events]
        self.assertIn("prefetch", kinds)
        self.assertIn("prefetch_done", kinds)

    @unittest.skipIf(torch is None, "torch not installed")
    def test_disk_backing_preserves_block_output(self) -> None:
        class AdapterBlock(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.frozen = torch.nn.Linear(8, 8, bias=False)
                self.frozen.weight.requires_grad_(False)
                self.adapter = torch.nn.Linear(8, 8, bias=False)

            def forward(self, inputs):
                return self.frozen(inputs) + self.adapter(inputs)

        block = AdapterBlock()
        inputs = torch.randn(3, 8)
        expected = block(inputs).square().mean()
        expected.backward()
        expected_gradient = block.adapter.weight.grad.detach().clone()
        block.adapter.weight.grad = None
        with tempfile.TemporaryDirectory() as tmp:
            manager = BlockSwapManager(
                total_blocks=1,
                blocks_to_swap=1,
                mode="sync",
                disk_offload_dir=str(Path(tmp) / "blocks"),
            )
            manager.bind([(0, block)], device=torch.device("cpu"))
            manager.before_block(0)
            actual = block(inputs).square().mean()
            actual.backward()
            manager.after_block(0)
            state = manager.snapshot()
            self.assertGreater(state["disk_backing_bytes"], 0)
            self.assertTrue((Path(tmp) / "blocks" / "block_0000.safetensors").is_file())
            torch.testing.assert_close(actual, expected)
            torch.testing.assert_close(block.adapter.weight.grad, expected_gradient)

    @unittest.skipIf(
        torch is None or not torch.cuda.is_available(), "CUDA not available"
    )
    def test_async_prefetch_records_consumer_stream(self) -> None:
        device = torch.device("cuda")
        mgr = BlockSwapManager(total_blocks=2, blocks_to_swap=2, mode="async")
        blocks = [torch.nn.Linear(8, 8) for _ in range(2)]
        for block in blocks:
            for parameter in block.parameters():
                parameter.requires_grad_(False)
        mgr.bind(list(enumerate(blocks)), device=device)
        recorded = []
        original = torch.Tensor.record_stream

        def spy(tensor, stream) -> None:
            recorded.append(stream)
            original(tensor, stream)

        torch.Tensor.record_stream = spy
        try:
            mgr.before_block(0)  # prefetches block 1 on the transfer stream
            mgr.after_block(0)
            mgr.before_block(1)  # consumes the prefetch: wait_event + record_stream
        finally:
            torch.Tensor.record_stream = original
        current = torch.cuda.current_stream(device)
        self.assertTrue(any(stream == current for stream in recorded))
        mgr.finish_backward()

    @unittest.skipIf(
        torch is None or not torch.cuda.is_available(), "CUDA not available"
    )
    def test_async_full_swap_matches_the_resident_reference(self) -> None:
        """Every block swapped, checkpointed, driven by module hooks.

        With no block held resident the first block is swapped, and its inputs
        carry no gradient, so its full backward hook releases it before its
        forward is recomputed. Async prefetch must still hand device weights to
        that recompute and reproduce the resident gradients exactly.
        """

        import torch.utils.checkpoint as checkpoint

        class Layer(torch.nn.Module):
            def __init__(self, width: int) -> None:
                super().__init__()
                self.frozen = torch.nn.Parameter(torch.randn(width, width) * 0.05)
                self.frozen.requires_grad_(False)
                self.adapter = torch.nn.Linear(width, width, bias=False)

            def forward(self, value):
                return torch.tanh(self.adapter(torch.matmul(value, self.frozen)))

        class Stack(torch.nn.Module):
            def __init__(self, width: int, depth: int) -> None:
                super().__init__()
                self.layers = torch.nn.ModuleList(
                    [Layer(width) for _ in range(depth)]
                )

            def forward(self, value):
                for layer in self.layers:
                    value = checkpoint.checkpoint(
                        lambda item, owner=layer: owner(item),
                        value,
                        use_reentrant=False,
                    )
                return value

        device = torch.device("cuda")
        width, depth = 64, 4
        torch.manual_seed(5)
        inputs = [torch.randn(16, width, device=device) for _ in range(2)]

        torch.manual_seed(3)
        reference = Stack(width, depth).to(device)
        for value in inputs:
            reference(value).square().mean().backward()
        expected = [
            parameter.grad.detach().clone()
            for parameter in reference.parameters()
            if parameter.requires_grad
        ]

        torch.manual_seed(3)
        actual = Stack(width, depth)
        for parameter in actual.parameters():
            if parameter.requires_grad:
                parameter.data = parameter.data.to(device)
        manager = BlockSwapManager(
            total_blocks=depth, blocks_to_swap=depth, mode="async"
        )
        units = list(enumerate(actual.layers))
        manager.bind(units, device=device)
        for index, layer in units:
            layer.register_forward_pre_hook(
                lambda _module, _args, idx=index: manager.before_block(idx)
            )
            layer.register_forward_hook(
                lambda _module, _args, output, idx=index: (
                    manager.after_block(idx),
                    output,
                )[1]
            )
        for value in inputs:
            actual(value).square().mean().backward()
            manager.finish_backward()
        observed = [
            parameter.grad.detach().clone()
            for parameter in actual.parameters()
            if parameter.requires_grad
        ]
        for observed_grad, expected_grad in zip(observed, expected, strict=True):
            torch.testing.assert_close(observed_grad, expected_grad)


class _RecordingStream:
    """Consumer stream stub that records the ordering primitives issued on it."""

    def __init__(self, log: list[str]) -> None:
        self._log = log

    def wait_event(self, event: object) -> None:
        self._log.append(f"wait_event:{event}")


class _StubUnit:
    """Residency unit stub with observable host/device transitions."""

    def __init__(self, index: int, log: list[str]) -> None:
        self.index = index
        self._log = log
        self._resident = False
        self.bytes = 0
        self.backing_store_bytes = 0

    @property
    def device(self) -> str:
        return "cuda" if self._resident else "cpu"

    def load(self, device: object, *, stream: object | None = None) -> object | None:
        self._resident = True
        if stream is None:
            self._log.append(f"sync_load:{self.index}")
            return None
        self._log.append(f"async_load:{self.index}")
        return f"event{self.index}"

    def record_stream(self, stream: object) -> None:
        self._log.append(f"record_stream:{self.index}")

    def offload(self) -> None:
        self._resident = False
        self._log.append(f"offload:{self.index}")


@unittest.skipIf(torch is None, "torch not installed")
class AsyncBlockSwapOrderingTests(unittest.TestCase):
    """Async prefetch must prove residency, never assume it.

    A pending transfer event is evidence that a copy was *issued*. It stops
    being evidence of residency as soon as the block is offloaded, which can
    happen before the block's forward: a module whose inputs do not require
    gradients has its full backward hook invoked when gradients with respect to
    its outputs exist, i.e. before its checkpointed forward is recomputed.
    """

    def _manager(self, log: list[str]) -> tuple[object, dict[int, _StubUnit]]:
        manager = BlockSwapManager(total_blocks=3, blocks_to_swap=3, mode="async")
        # A device that reports type "cuda" drives the async branch without
        # creating a CUDA context.
        manager._device = types.SimpleNamespace(type="cuda")
        manager._transfer_stream = object()
        units = {idx: _StubUnit(idx, log) for idx in range(3)}
        manager._units = dict(units)
        return manager, units

    def test_consumer_stream_waits_on_the_prefetch_before_the_block_runs(self) -> None:
        log: list[str] = []
        manager, _ = self._manager(log)
        with mock.patch(
            "torch.cuda.current_stream", return_value=_RecordingStream(log)
        ):
            manager.before_block(0)
            manager.after_block(0)
            manager.before_block(1)
        self.assertEqual(
            log,
            [
                "sync_load:0",
                "async_load:1",
                "offload:0",
                "wait_event:event1",
                "record_stream:1",
                "async_load:2",
            ],
        )

    def test_offload_between_prefetch_and_forward_forces_a_synchronous_load(
        self,
    ) -> None:
        log: list[str] = []
        manager, units = self._manager(log)
        with mock.patch(
            "torch.cuda.current_stream", return_value=_RecordingStream(log)
        ):
            manager.before_block(0)
            self.assertEqual(units[1].device, "cuda")
            # Stands in for the full backward hook of a block whose inputs carry
            # no gradient: it releases the block before its forward is reached.
            manager._units[1].offload()
            manager._discard_prefetch_event(1)
            manager.before_block(1)
        self.assertEqual(units[1].device, "cuda")
        self.assertIn("sync_load:1", log)
        self.assertNotIn("wait_event:event1", log)

    def test_a_released_block_never_leaves_a_consumable_transfer_record(self) -> None:
        log: list[str] = []
        manager, _ = self._manager(log)
        with mock.patch(
            "torch.cuda.current_stream", return_value=_RecordingStream(log)
        ):
            manager.before_block(0)
            self.assertIn(1, manager._prefetch_events)
            manager.after_block(1)
        self.assertNotIn(1, manager._prefetch_events)

    def test_residency_is_restored_even_if_a_stale_record_survives(self) -> None:
        log: list[str] = []
        manager, units = self._manager(log)
        with mock.patch(
            "torch.cuda.current_stream", return_value=_RecordingStream(log)
        ):
            manager.before_block(0)
            # Release the block without clearing its record, the exact state the
            # production failure reached.
            units[1].offload()
            manager.before_block(1)
        self.assertEqual(units[1].device, "cuda")
        self.assertIn("sync_load:1", log)


@unittest.skipIf(torch is None, "torch not installed")
class BlockSwapPipelineIntegrationTests(unittest.TestCase):
    def test_trainer_pipeline_records_block_swap_events(self) -> None:
        register_builtin_components()
        cfg = TrainingConfig(
            preset=None,
            model=ModelConfig(
                type="sparse_moe_test",
                path="./models/sparse_moe_test",
                dtype="bf16",
                attention_backend="auto",
                params=ModelParams(variant="tiny-video", flow_shift=3.0, vae_chunk_size=16),
            ),
            strategy=StrategyConfig(type="text_to_video", params={}),
            training=TrainingSection(
                seed=0,
                batch_size=2,
                blocks_to_swap=1,
                block_swap_mode="sync",
            ),
            memory=MemoryConfig(weight_residency_strategy="block_swap"),
        )
        trainer = Trainer(cfg)
        loss, _ = trainer.compute_loss(
            {
                "latents": torch.tensor([0.1, 0.2], dtype=torch.float32),
                "text_embeds": torch.tensor([0.3, 0.4], dtype=torch.float32),
            }
        )
        loss.backward()
        state = trainer.pipeline.get_block_swap_state()
        self.assertTrue(state["enabled"])
        self.assertTrue(any(event["kind"] == "swap_in" for event in state["events"]))


    @unittest.skipIf(torch is None, "torch not installed")
    def test_low_rank_activation_compression_reduces_saved_storage(self) -> None:
        compression = LowRankActivationCompression(rank=2, min_bytes=0, seed=3)
        left = torch.randn(16, 2)
        right = torch.randn(2, 12)
        inputs = (left @ right).requires_grad_(True)
        weight = (
            torch.randn(12, 2) @ torch.randn(2, 8)
        ).requires_grad_(True)
        reference_inputs = inputs.detach().clone().requires_grad_(True)
        reference_weight = weight.detach().clone().requires_grad_(True)
        reference_output = (reference_inputs @ reference_weight).square().sum()
        reference_output.backward()
        with compression.context():
            output = (inputs @ weight).square().sum()
        output.backward()
        self.assertGreater(compression.compressed_tensors, 0)
        self.assertLess(compression.stored_bytes, compression.original_bytes)
        torch.testing.assert_close(output, reference_output, rtol=1e-4, atol=1e-4)
        torch.testing.assert_close(
            inputs.grad, reference_inputs.grad, rtol=1e-3, atol=1e-3
        )
        torch.testing.assert_close(
            weight.grad, reference_weight.grad, rtol=1e-3, atol=1e-3
        )


@unittest.skipIf(torch is None, "torch not installed")
class Int8ActivationCompressionTests(unittest.TestCase):
    def test_adapter_backward_preserves_loss_and_bounds_gradient_error(self) -> None:
        torch.manual_seed(22)
        x = torch.randn(64, 32, dtype=torch.bfloat16)
        lora_a = torch.randn(32, 16, dtype=x.dtype, requires_grad=True)
        lora_b = torch.randn(16, 32, dtype=x.dtype, requires_grad=True)
        compression = Int8ActivationCompression(min_bytes=0)
        self.assertIs(compression._pack(lora_a), lora_a)
        view = lora_a.T
        self.assertIs(compression._pack(view), view)
        frozen = torch.randn(16, 32, dtype=x.dtype)
        self.assertIs(compression._pack(frozen), frozen)

        def loss():
            return ((x @ lora_a) @ lora_b).float().square().mean()

        expected = loss()
        reference_grads = torch.autograd.grad(expected, (lora_a, lora_b))
        with compression.context():
            actual = loss()
        gradients = torch.autograd.grad(actual, (lora_a, lora_b))
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        self.assertGreater(compression.compressed_tensors, 0)
        self.assertLess(compression.stored_bytes, compression.original_bytes * 0.55)
        for observed, reference in zip(gradients, reference_grads, strict=True):
            relative_error = (observed.float() - reference.float()).norm() / reference.float().norm()
            self.assertLess(relative_error, 0.02)

    def test_nonfinite_values_survive_padding_and_reconstruction(self) -> None:
        compression = Int8ActivationCompression(min_bytes=0)
        source = torch.ones(17, 19, requires_grad=True)
        activations = source * torch.tensor([float("nan"), -float("inf"), float("inf"), *([1.0] * 16)])
        decoded = compression._unpack(compression._pack(activations))
        torch.testing.assert_close(decoded, activations, rtol=0, atol=0, equal_nan=True)


@unittest.skipIf(torch is None, "torch not installed")
class SelectiveActivationOffloadStagingTests(unittest.TestCase):
    """Staging-buffer reuse and budget invariants for saved-activation offload.

    The pool exists so a page-locked host allocation is not paid per saved
    tensor. These CPU-only probes cover acquisition, reuse, the retained-buffer
    bound, and reservation release; device-stream ordering is covered by the
    accelerator-gated round trip below.
    """

    def _offload(self, *, max_bytes: int = 0) -> SelectiveActivationOffload:
        return SelectiveActivationOffload(
            min_bytes=0, max_bytes=max_bytes, pin_memory=False
        )

    def test_returned_buffer_is_reused_for_the_same_shape(self) -> None:
        offload = self._offload()
        probe = torch.zeros(4, 8)
        first = offload._acquire_host_buffer(probe)
        offload._return_host_buffer(first)
        self.assertGreater(offload.pooled_bytes, 0)
        second = offload._acquire_host_buffer(probe)
        self.assertIs(second, first)
        self.assertEqual(offload.pooled_bytes, 0)

    def test_distinct_shapes_do_not_share_a_buffer(self) -> None:
        offload = self._offload()
        wide = offload._acquire_host_buffer(torch.zeros(4, 8))
        offload._return_host_buffer(wide)
        narrow = offload._acquire_host_buffer(torch.zeros(2, 2))
        self.assertIsNot(narrow, wide)

    def test_retained_buffers_respect_the_host_budget(self) -> None:
        probe = torch.zeros(4, 8)
        nbytes = int(probe.numel() * probe.element_size())
        offload = self._offload(max_bytes=nbytes)
        first = offload._acquire_host_buffer(probe)
        second = offload._acquire_host_buffer(probe)
        offload._return_host_buffer(first)
        offload._return_host_buffer(second)
        # The second return would exceed the budget and is dropped rather than
        # growing pinned host residency without bound.
        self.assertEqual(offload.pooled_bytes, nbytes)

    def test_live_reservations_and_free_pool_share_one_budget(self) -> None:
        probe = torch.zeros(4, 8)
        nbytes = int(probe.numel() * probe.element_size())
        offload = self._offload(max_bytes=nbytes)
        pooled = offload._acquire_host_buffer(probe)
        offload._return_host_buffer(pooled)
        different = torch.zeros(2, 16).transpose(0, 1)
        self.assertFalse(
            offload._reserve(
                nbytes,
                reusable_key=offload._buffer_key(different),
            )
        )
        self.assertTrue(
            offload._reserve(
                nbytes,
                reusable_key=offload._buffer_key(probe),
            )
        )

    def test_last_handle_releases_the_reservation_and_pools_the_buffer(self) -> None:
        offload = self._offload()
        probe = torch.zeros(4, 8)
        nbytes = int(probe.numel() * probe.element_size())
        self.assertTrue(offload._reserve(nbytes))
        staged = offload._acquire_host_buffer(probe)
        staged.copy_(probe)
        from mirai.core.training.residency.activation_offload import _OffloadedTensor

        value = _OffloadedTensor(staged, torch.device("cpu"), nbytes, offload)
        restored = SelectiveActivationOffload.unpack(value)
        torch.testing.assert_close(restored, probe)
        torch.testing.assert_close(offload.unpack(value), probe)
        self.assertEqual(offload.pooled_bytes, 0)
        self.assertEqual(offload.reserved_bytes, nbytes)
        del value
        self.assertEqual(offload.reserved_bytes, 0)
        self.assertEqual(offload.pooled_bytes, nbytes)

    def test_non_cuda_tensors_are_passed_through_untouched(self) -> None:
        offload = self._offload()
        probe = torch.zeros(4, 8)
        self.assertIs(offload.pack(probe), probe)
        self.assertEqual(offload.reserved_bytes, 0)

    def test_defer_launches_d2h_at_the_declared_layer_distance(self) -> None:
        offload = SelectiveActivationOffload(
            min_bytes=0,
            max_bytes=1 << 20,
            pin_memory=False,
            defer_layers=1,
            layer_count=3,
        )
        source = (
            torch.arange(16, dtype=torch.float32, requires_grad=True) * 2
        ).reshape(4, 4)
        with offload.layer(0):
            packed = offload._pack_layered(source)
        self.assertIsInstance(packed, _LayeredTensor)
        storage = packed.storage
        self.assertIsNotNone(storage.source)
        self.assertFalse(storage.offload_started)
        offload.complete_forward_layer(0)
        self.assertFalse(storage.offload_started)
        offload.complete_forward_layer(1)
        self.assertTrue(storage.offload_started)
        self.assertIsNone(storage.source)
        self.assertIsNotNone(storage.host)

    def test_prefetch_restores_the_target_before_its_backward(self) -> None:
        offload = SelectiveActivationOffload(
            min_bytes=0,
            max_bytes=1 << 20,
            pin_memory=False,
            defer_layers=1,
            prefetch_layers=1,
            layer_count=3,
        )
        source = (
            torch.arange(16, dtype=torch.float32, requires_grad=True) * 2
        ).reshape(4, 4)
        with offload.layer(0):
            packed = offload._pack_layered(source)
        offload.complete_forward_layer(1)
        self.assertFalse(packed.storage.restore_started)
        offload.prefetch_before_backward(1)
        self.assertTrue(packed.storage.restore_started)
        restored = SelectiveActivationOffload.unpack(packed)
        torch.testing.assert_close(restored, source)
        torch.testing.assert_close(offload.unpack(packed), source)
        self.assertEqual(offload.pooled_bytes, 0)
        del packed
        self.assertEqual(offload.reserved_bytes, 0)

    def test_strided_slice_survives_repeated_saved_tensor_reads(self):
        offload = self._offload()
        leaf = torch.arange(16.0, requires_grad=True)
        view = (leaf * 2).reshape(4, 4)[:, ::2]
        with torch.autograd.graph.saved_tensors_hooks(offload._pack_layered, offload.unpack):
            loss = view.square().sum()
        loss.backward(retain_graph=True)
        loss.backward()
        torch.testing.assert_close(leaf.grad[::2], 16 * leaf.detach()[::2])
        self.assertEqual(offload.reserved_bytes, 0)

    def test_deferred_replay_keeps_the_saved_version(self):
        offload = SelectiveActivationOffload(
            min_bytes=0, max_bytes=0, pin_memory=False,
            defer_layers=1, layer_count=3, view_replay=True,
        )
        base = torch.ones(8, requires_grad=True) * 2
        with offload.layer(0):
            before = offload._pack_layered(base[::2])
            base.add_(1)
            after = offload._pack_layered(base[::2])
        offload.complete_forward_layer(1)
        torch.testing.assert_close(offload.unpack(before), torch.full((4,), 2.))
        torch.testing.assert_close(offload.unpack(after), torch.full((4,), 3.))

    def test_view_snapshots_distinguish_storage_identity_and_version(self):
        import weakref
        from unittest.mock import patch

        offload = SelectiveActivationOffload(
            min_bytes=0, max_bytes=0, pin_memory=False, view_replay=True
        )
        with patch.object(torch.UntypedStorage, "data_ptr", return_value=42):
            base = torch.ones(8, requires_grad=True) * 2
            ref = weakref.ref(base.untyped_storage())
            first = offload._pack_layered(base[::2])
            base.add_(1)
            second = offload._pack_layered(base[::2])
            del base
            self.assertIsNone(ref())
            third = offload._pack_layered((torch.ones(8, requires_grad=True) * 4)[::2])
        for handle, value in ((first, 2), (second, 3), (third, 4)):
            torch.testing.assert_close(offload.unpack(handle), torch.full((4,), float(value)))

    def test_view_replay_shares_base_storage_and_restores_metadata(self) -> None:
        offload = SelectiveActivationOffload(
            min_bytes=0,
            max_bytes=1 << 20,
            pin_memory=False,
            view_replay=True,
        )
        base = (
            torch.arange(36, dtype=torch.float32, requires_grad=True).reshape(6, 6)
            * 2
        )
        first = base[1:5, ::2]
        second = base.transpose(0, 1)[2:5, 1:5]
        packed_first = offload._pack_layered(first)
        packed_second = offload._pack_layered(second)
        self.assertIsInstance(packed_first, _LayeredTensor)
        self.assertIsInstance(packed_second, _LayeredTensor)
        self.assertIs(packed_first.storage, packed_second.storage)
        restored_first = SelectiveActivationOffload.unpack(packed_first)
        restored_second = SelectiveActivationOffload.unpack(packed_second)
        torch.testing.assert_close(restored_first, first)
        torch.testing.assert_close(restored_second, second)
        self.assertEqual(restored_first.stride(), first.stride())
        self.assertEqual(restored_second.stride(), second.stride())
        self.assertEqual(restored_first.storage_offset(), first.storage_offset())
        self.assertEqual(restored_second.storage_offset(), second.storage_offset())

    def test_disabled_policy_does_not_instrument_provider_regions(self) -> None:
        class Block(torch.nn.Module):
            def forward(self, value):
                return value + 1

        class Pipeline:
            def __init__(self) -> None:
                self.block = Block()

            def get_activation_offload_regions(self):
                return [ActivationOffloadRegion(name="block", owner=self.block)]

        pipeline = Pipeline()
        original = pipeline.block.forward
        session = prepare_activation_offload(
            pipeline=pipeline,
            policy=ActivationOffloadPolicy(enabled=False),
        )
        self.assertFalse(session.enabled)
        self.assertEqual(session.regions, [])
        self.assertIs(pipeline.block.forward.__func__, original.__func__)

    @unittest.skipUnless(
        torch is not None and torch.cuda.is_available(),
        "staged device-to-host offload requires an available accelerator",
    )
    def test_pinned_round_trip_preserves_values_without_a_host_sync(self) -> None:
        offload = SelectiveActivationOffload(
            min_bytes=0, max_bytes=1 << 30, pin_memory=True
        )
        source = torch.randn(64, 64, device="cuda")
        packed = offload.pack(source)
        self.assertIsNot(packed, source)
        restored = SelectiveActivationOffload.unpack(packed)
        restored_again = SelectiveActivationOffload.unpack(packed)
        torch.testing.assert_close(restored, source, rtol=0, atol=0)
        torch.testing.assert_close(restored_again, source, rtol=0, atol=0)
        self.assertEqual(offload.diagnostics()["offloaded_tensors"], 1)
        del packed
        self.assertEqual(offload.reserved_bytes, 0)

    @unittest.skipUnless(
        torch is not None and torch.cuda.is_available(),
        "device-to-host offload requires an available accelerator",
    )
    def test_pageable_round_trip_counts_the_offloaded_tensor(self) -> None:
        offload = SelectiveActivationOffload(
            min_bytes=0, max_bytes=1 << 30, pin_memory=False
        )
        source = torch.randn(64, 64, device="cuda")
        packed = offload.pack(source)
        restored = SelectiveActivationOffload.unpack(packed)
        torch.testing.assert_close(restored, source, rtol=0, atol=0)
        self.assertEqual(offload.diagnostics()["offloaded_tensors"], 1)

    @unittest.skipUnless(
        torch is not None and torch.cuda.is_available(),
        "staged device-to-host offload requires an available accelerator",
    )
    def test_backward_through_offloaded_activations_matches_reference(self) -> None:
        torch.manual_seed(0)
        inputs = torch.randn(32, 32, device="cuda", requires_grad=True)
        weight = torch.randn(32, 32, device="cuda", requires_grad=True)
        reference_inputs = inputs.detach().clone().requires_grad_(True)
        reference_weight = weight.detach().clone().requires_grad_(True)
        (reference_inputs @ reference_weight).square().sum().backward()
        offload = SelectiveActivationOffload(
            min_bytes=0, max_bytes=1 << 30, pin_memory=True
        )
        with offload.context():
            output = (inputs @ weight).square().sum()
        output.backward()
        torch.testing.assert_close(inputs.grad, reference_inputs.grad, rtol=0, atol=0)
        torch.testing.assert_close(weight.grad, reference_weight.grad, rtol=0, atol=0)
        self.assertEqual(offload.reserved_bytes, 0)

    @unittest.skipUnless(
        torch is not None and torch.cuda.is_available(),
        "layer-aware activation offload requires an available accelerator",
    )
    def test_layer_defer_prefetch_and_view_replay_match_cuda_reference(self) -> None:
        class Block(torch.nn.Module):
            def __init__(self, width: int) -> None:
                super().__init__()
                self.projection = torch.nn.Linear(width, width, bias=False)

            def forward(self, value):
                projected = torch.sin(self.projection(value))
                return projected.reshape(value.shape)

        class Pipeline(torch.nn.Module):
            def __init__(self, width: int, depth: int) -> None:
                super().__init__()
                self.blocks = torch.nn.ModuleList(
                    [Block(width) for _ in range(depth)]
                )

            def forward(self, value):
                for block in self.blocks:
                    value = block(value)
                return value

            def get_activation_offload_regions(self):
                return [
                    ActivationOffloadRegion(name=f"blocks.{idx}", owner=block)
                    for idx, block in enumerate(self.blocks)
                ]

        torch.manual_seed(11)
        device = torch.device("cuda")
        reference = Pipeline(64, 4).to(device)
        actual = Pipeline(64, 4).to(device)
        actual.load_state_dict(reference.state_dict())
        reference_input = torch.randn(
            8, 64, device=device, requires_grad=True
        )
        actual_input = reference_input.detach().clone().requires_grad_(True)
        reference.forward(reference_input).square().mean().backward()

        session = prepare_activation_offload(
            pipeline=actual,
            policy=ActivationOffloadPolicy(
                enabled=True,
                min_bytes=0,
                max_bytes=1 << 30,
                pin_memory=True,
                defer_layers=1,
                prefetch_layers=1,
                view_replay=True,
            ),
        )
        with session.context():
            actual.forward(actual_input).square().mean().backward()
        torch.cuda.synchronize()
        torch.testing.assert_close(actual_input.grad, reference_input.grad)
        for actual_parameter, reference_parameter in zip(
            actual.parameters(), reference.parameters()
        ):
            torch.testing.assert_close(
                actual_parameter.grad,
                reference_parameter.grad,
            )
        diagnostics = session.diagnostics()
        self.assertGreater(diagnostics["offloaded_tensors"], 0)
        self.assertGreater(diagnostics["prefetched_tensors"], 0)
        self.assertGreater(diagnostics["view_handles"], 0)
        self.assertEqual(diagnostics["reserved_bytes"], 0)
        session.close()

    @unittest.skipUnless(
        torch is not None and torch.cuda.is_available(),
        "activation residency accounting requires an available accelerator",
    )
    def test_layered_offload_reduces_saved_activation_residency(self) -> None:
        class Block(torch.nn.Module):
            def __init__(self, width: int) -> None:
                super().__init__()
                self.projection = torch.nn.Linear(width, width, bias=False)

            def forward(self, value):
                return torch.nn.functional.silu(self.projection(value))

        class Pipeline(torch.nn.Module):
            def __init__(self, width: int, depth: int) -> None:
                super().__init__()
                self.blocks = torch.nn.ModuleList(
                    [Block(width) for _ in range(depth)]
                )

            def forward(self, value):
                for block in self.blocks:
                    value = block(value)
                return value

            def get_activation_offload_regions(self):
                return [
                    ActivationOffloadRegion(name=f"blocks.{idx}", owner=block)
                    for idx, block in enumerate(self.blocks)
                ]

        device = torch.device("cuda")
        torch.manual_seed(17)
        reference = Pipeline(512, 5).to(device)
        actual = Pipeline(512, 5).to(device)
        actual.load_state_dict(reference.state_dict())
        reference_input = torch.randn(
            2048, 512, device=device, requires_grad=True
        )
        actual_input = reference_input.detach().clone().requires_grad_(True)

        torch.cuda.synchronize()
        reference_baseline = int(torch.cuda.memory_allocated(device))
        reference_output = reference(reference_input)
        torch.cuda.synchronize()
        reference_saved = (
            int(torch.cuda.memory_allocated(device)) - reference_baseline
        )
        reference_output.square().mean().backward()
        del reference_output
        torch.cuda.synchronize()

        session = prepare_activation_offload(
            pipeline=actual,
            policy=ActivationOffloadPolicy(
                enabled=True,
                min_bytes=0,
                max_bytes=1 << 30,
                pin_memory=True,
                defer_layers=1,
                prefetch_layers=1,
                view_replay=True,
            ),
        )
        actual_baseline = int(torch.cuda.memory_allocated(device))
        with session.context():
            actual_output = actual(actual_input)
        torch.cuda.synchronize()
        actual_saved = int(torch.cuda.memory_allocated(device)) - actual_baseline
        self.assertGreater(reference_saved, 0)
        self.assertLess(actual_saved, reference_saved)
        actual_output.square().mean().backward()
        torch.cuda.synchronize()
        self.assertEqual(session.diagnostics()["reserved_bytes"], 0)
        session.close()


class InferenceWeightResidencyContractTests(unittest.TestCase):
    """Inference-entrypoint block residency.

    The inference path reuses the one residency owner; only the preconditions
    differ, because a sampling forward builds no autograd graph that could read
    an evicted block.
    """

    def _config(
        self,
        *,
        inference_blocks_to_swap: int = 0,
        weight_residency_strategy: str = "disabled",
        block_residency_planner: str = "uniform",
        block_swap_mode: str = "sync",
    ) -> TrainingConfig:
        return TrainingConfig(
            model=ModelConfig(
                type="sparse_moe_test",
                path="./models/sparse_moe_test",
                dtype="float32",
                attention_backend="auto",
                params=ModelParams(
                    variant="tiny-video",
                    flow_shift=3.0,
                    vae_chunk_size=16,
                    num_layers=4,
                ),
            ),
            strategy=StrategyConfig(type="text_to_video", params={}),
            inference=InferenceConfig(
                blocks_to_swap=inference_blocks_to_swap,
                block_swap_mode=block_swap_mode,
            ),
            training=TrainingSection(seed=0, batch_size=2, blocks_to_swap=0),
            memory=MemoryConfig(
                weight_residency_strategy=weight_residency_strategy,
                block_residency_planner=block_residency_planner,
            ),
        )

    def test_nonzero_swap_count_requires_a_transport(self) -> None:
        with self.assertRaisesRegex(ValueError, "weight_residency_strategy"):
            resolve_inference_weight_residency(
                self._config(
                    inference_blocks_to_swap=2,
                    weight_residency_strategy="disabled",
                )
            )

    def test_phase_aware_planner_is_rejected_for_inference(self) -> None:
        # Phase pins survive the forward->backward turn; an inference run has no
        # backward, so a pinned block would never be released.
        with self.assertRaisesRegex(ValueError, "phase_aware"):
            resolve_inference_weight_residency(
                self._config(
                    inference_blocks_to_swap=2,
                    weight_residency_strategy="block_swap",
                    block_residency_planner="phase_aware",
                )
            )

    def test_default_config_resolves_to_the_resident_path(self) -> None:
        request = resolve_inference_weight_residency(self._config())
        self.assertFalse(request.enabled)
        self.assertEqual(request.strategy, "disabled")

    def test_execution_mode_rejects_an_unknown_phase(self) -> None:
        with self.assertRaisesRegex(ValueError, "execution mode"):
            WeightResidencyExecutionMode.coerce("preview")

    @unittest.skipIf(torch is None, "torch not installed")
    def test_disabled_residency_never_arms_the_owner(self) -> None:
        register_builtin_components()
        cfg = self._config()
        trainer = Trainer(cfg)
        armed = configure_inference_weight_residency(trainer.pipeline, config=cfg)
        self.assertIsNone(armed)
        self.assertIsNone(trainer.pipeline._block_swap_manager)
        self.assertFalse(trainer.pipeline.get_block_swap_state()["enabled"])

    @unittest.skipIf(torch is None, "torch not installed")
    def test_inference_config_arms_the_shared_residency_owner(self) -> None:
        register_builtin_components()
        cfg = self._config(
            inference_blocks_to_swap=2,
            weight_residency_strategy="block_swap",
            block_swap_mode="async",
        )
        trainer = Trainer(cfg)
        # The trainer resolves residency from the training keys, which an
        # inference config leaves at their defaults.
        self.assertIsNone(trainer.pipeline._block_swap_manager)
        armed = configure_inference_weight_residency(trainer.pipeline, config=cfg)
        self.assertEqual(armed, "block_swap")
        self.assertIsInstance(trainer.pipeline._block_swap_manager, BlockSwapManager)
        state = trainer.pipeline.get_block_swap_state()
        self.assertTrue(state["enabled"])
        self.assertEqual(state["blocks_to_swap"], 2)
        self.assertEqual(state["mode"], "async")
        self.assertEqual(state["weight_residency_execution_mode"], "inference")

    @unittest.skipIf(torch is None, "torch not installed")
    def test_inference_residency_requires_no_adapter_state(self) -> None:
        register_builtin_components()
        cfg = self._config(
            inference_blocks_to_swap=2,
            weight_residency_strategy="block_swap",
        )
        trainer = Trainer(cfg)
        trainer.pipeline.eval()
        configure_inference_weight_residency(trainer.pipeline, config=cfg)
        # Placement must not consult adapter or optimizer state: nothing here
        # has been trained, loaded, or merged.
        trainer.pipeline.place_offloaded_modules(
            device=torch.device("cpu"), strategy="block_swap"
        )
        self.assertTrue(trainer.pipeline.get_block_swap_state()["enabled"])

    @unittest.skipIf(torch is None, "torch not installed")
    def test_inference_placement_rejects_a_training_mode_module(self) -> None:
        register_builtin_components()
        cfg = self._config(
            inference_blocks_to_swap=2,
            weight_residency_strategy="block_swap",
        )
        trainer = Trainer(cfg)
        configure_inference_weight_residency(trainer.pipeline, config=cfg)
        trainer.pipeline.train()
        with self.assertRaisesRegex(RuntimeError, "eval"):
            trainer.pipeline.place_offloaded_modules(
                device=torch.device("cpu"), strategy="block_swap"
            )

    @unittest.skipIf(torch is None, "torch not installed")
    def test_swapped_inference_forward_matches_the_resident_forward(self) -> None:
        """Residency moves weights between hosts; it does not change the math."""

        register_builtin_components()
        generator = torch.Generator().manual_seed(5)
        latents = torch.randn(2, 4, generator=generator)
        timesteps = torch.zeros(2)
        text_embeds = {"prompt_embeds": torch.zeros(2, 4)}

        reference_trainer = Trainer(self._config())
        reference_trainer.pipeline.eval()
        with torch.no_grad():
            reference = reference_trainer.pipeline(latents, timesteps, text_embeds)

        cfg = self._config(
            inference_blocks_to_swap=3,
            weight_residency_strategy="block_swap",
        )
        swapped_trainer = Trainer(cfg)
        swapped_trainer.pipeline.load_state_dict(
            reference_trainer.pipeline.state_dict()
        )
        swapped_trainer.pipeline.eval()
        configure_inference_weight_residency(swapped_trainer.pipeline, config=cfg)
        swapped_trainer.pipeline.place_offloaded_modules(
            device=torch.device("cpu"), strategy="block_swap"
        )
        with torch.no_grad():
            actual = swapped_trainer.pipeline(latents, timesteps, text_embeds)

        state = swapped_trainer.pipeline.get_block_swap_state()
        self.assertTrue(any(event["kind"] == "swap_in" for event in state["events"]))
        torch.testing.assert_close(actual, reference, rtol=0, atol=0)


class ResidencyPlanAdaptiveSwapTests(unittest.TestCase):
    def test_residency_plan_unified_budgets_exclusive_vram_and_churn_tracker(self) -> None:
        from mirai.core.training.residency.residency_plan import (
            EvictionChurnTracker,
            build_residency_plan,
        )

        plan = build_residency_plan(
            total_blocks=8,
            blocks_to_swap=5,
            planner="phase_aware",
            prefetch_depth=2,
            host_budget_bytes=8 << 30,
            device_budget_bytes=24 << 30,
            staging_budget_bytes=2 << 30,
            joint_host_budget_bytes=12 << 30,
            exclusive_vram_ram=True,
            scan_resistant=True,
        )
        self.assertEqual(plan.total_budget_bytes, 34 << 30)
        self.assertEqual(plan.effective_host_cache_bytes, 10 << 30)
        self.assertTrue(plan.exclusive_vram_ram)
        self.assertTrue(plan.scan_resistant)
        for idx in plan.resident_blocks:
            self.assertFalse(plan.block_in_ram_cache(idx))
        for idx in plan.swap_blocks:
            self.assertTrue(plan.block_in_ram_cache(idx))

        tracker = EvictionChurnTracker(history_capacity=64)
        tracker.update_occupancy(host_bytes=4 << 20, device_bytes=8 << 20, staging_bytes=1 << 20)
        self.assertFalse(tracker.record_admission("k0", 1024))
        tracker.record_eviction("k0", 1024)
        self.assertTrue(tracker.record_admission("k0", 1024))
        tracker.record_eviction("k1", 512, exclusive=True)
        snap = tracker.snapshot()
        self.assertEqual(snap["total_residency_bytes"], 13 << 20)
        self.assertEqual(snap["admissions"], 2)
        self.assertEqual(snap["evictions"], 1)
        self.assertEqual(snap["re_admissions"], 1)
        self.assertEqual(snap["exclusive_evictions"], 1)
        self.assertAlmostEqual(snap["churn_rate"], 0.5)

    def test_adaptive_swap_hysteresis_and_disabled_baseline(self) -> None:
        from mirai.core.training.residency.residency_plan import compute_adaptive_blocks_to_swap

        disabled = BlockSwapManager(total_blocks=8, blocks_to_swap=4, mode="async")
        self.assertFalse(disabled.adapt_swap_budget(vram_free_bytes=0, avg_block_bytes=1 << 20))
        self.assertEqual(disabled.blocks_to_swap, 4)

        adaptive = BlockSwapManager(
            total_blocks=8,
            blocks_to_swap=4,
            mode="async",
            adaptive_swap=True,
            adaptive_target_free_vram_bytes=4 << 30,
            adaptive_min_blocks_to_swap=2,
            adaptive_max_blocks_to_swap=7,
            exclusive_vram_ram=True,
            scan_resistant=True,
        )
        # Below target VRAM -> increases blocks_to_swap by max_step_delta=1.
        self.assertTrue(adaptive.adapt_swap_budget(vram_free_bytes=2 << 30, avg_block_bytes=1 << 30))
        self.assertEqual(adaptive.blocks_to_swap, 5)
        self.assertEqual(adaptive.gpu_blocks, 3)
        # Within hysteresis deadband (free=4.5 GiB, target=4 GiB, avg=1 GiB) -> no change.
        self.assertFalse(adaptive.adapt_swap_budget(vram_free_bytes=int(4.5 * (1 << 30)), avg_block_bytes=1 << 30))
        self.assertEqual(adaptive.blocks_to_swap, 5)
        # Surplus VRAM + elevated churn -> decreases blocks_to_swap by 1.
        self.assertTrue(
            adaptive.adapt_swap_budget(vram_free_bytes=6 << 30, avg_block_bytes=1 << 30, churn_rate=0.25)
        )
        self.assertEqual(adaptive.blocks_to_swap, 4)
        acct = adaptive.unified_residency_accounting(host_cache_bytes=2 << 20, staging_bytes=1 << 20, churn_rate=0.25)
        self.assertTrue(acct["adaptive_swap"])
        self.assertTrue(acct["exclusive_vram_ram"])
        self.assertEqual(acct["adaptive_replans"], 2)
        self.assertEqual(acct["total_residency_bytes"], 3 << 20)
        self.assertEqual(
            compute_adaptive_blocks_to_swap(
                total_blocks=4,
                current_blocks_to_swap=2,
                vram_free_bytes=0,
                vram_target_free_bytes=4 << 30,
                avg_block_bytes=1 << 30,
                max_blocks_to_swap=3,
            ),
            3,
        )

    @unittest.skipIf(torch is None, "torch not installed")
    def test_host_cache_eviction_churn_and_exclusive_vram_no_duplication(self) -> None:
        from mirai.core.models.compressed_weights.packed.packed_stream_cache import (
            PackedStreamHostCache,
            packed_stream_cache_key,
        )

        t0 = torch.zeros(128, dtype=torch.uint8)
        t1 = torch.ones(128, dtype=torch.uint8)
        k0 = packed_stream_cache_key("w1", (0,), access="slice")
        k1 = packed_stream_cache_key("w1", (1,), access="slice")

        cache = PackedStreamHostCache(128, eviction_policy="lru", exclusive_vram=True)
        self.assertTrue(cache.put(k0, (t0,)))
        self.assertTrue(cache.put(k1, (t1,)))  # evicts k0
        self.assertTrue(cache.put(k0, (t0,)))  # re-admits k0 -> churn
        snap = cache.snapshot()
        self.assertEqual(snap["cache_admissions"], 3)
        self.assertEqual(snap["cache_evictions"], 2)
        self.assertEqual(snap["cache_churn_readmissions"], 1)
        self.assertGreater(snap["cache_churn_rate"], 0.0)

        # Marking k0 VRAM-resident evicts it from RAM and rejects duplicate re-admission.
        self.assertEqual(cache.mark_vram_resident([k0]), 1)
        self.assertEqual(cache.snapshot()["cache_resident_bytes"], 0)
        self.assertFalse(cache.put(k0, (t0,)))
        self.assertEqual(cache.snapshot()["cache_exclusive_skips"], 1)

    @unittest.skipIf(torch is None, "torch not installed")
    def test_layerwise_exclusive_vram_calibration_chunked_union_and_bf16_autograd_release(self) -> None:
        import gc
        import weakref

        from mirai.config.schema import ConfigError
        from mirai.core.models.compressed_weights.packed.packed_stream import layer_shared_tensor, reuse_packed_rows
        from mirai.core.models.magi2_preview.layerwise_adapter import Magi2LayerwiseAdapter

        # 1) Disabled config preserves default-off baseline; invalid values fail closed.
        baseline = TrainingConfig.from_dict({})
        self.assertFalse(baseline.memory.block_swap_adaptive_budget)
        self.assertEqual(baseline.memory.block_swap_adaptive_target_free_gib, 0.0)
        self.assertFalse(baseline.memory.residency_exclusive_vram_ram)
        self.assertFalse(baseline.training.layerwise_device_reuse_calibrate)
        self.assertEqual(baseline.training.layerwise_chunked_layer_union_experts, 0)

        with self.assertRaises(ConfigError):
            TrainingConfig.from_dict({"memory": {"block_swap_adaptive_target_free_gib": 2.0}})
        with self.assertRaises(ConfigError):
            TrainingConfig.from_dict({"training": {"layerwise_device_reuse_calibrate": True}})
        with self.assertRaises(ConfigError):
            TrainingConfig.from_dict({"training": {"layerwise_chunked_layer_union_experts": 4}})

        # 2) Adapter calibration + chunked layer union + exclusive VRAM/RAM non-duplication.
        adapter = Magi2LayerwiseAdapter.__new__(Magi2LayerwiseAdapter)
        adapter._reuse_bytes = 64 << 20
        adapter._calibrated_reuse_bytes = 64 << 20
        adapter._calibrate_device_reuse = True
        adapter._chunked_layer_union_experts = 3
        adapter._exclusive_vram_ram = True
        adapter._turnaround = {}

        calibrated = adapter.calibrate_device_reuse_budget(
            active_expert_count=4, bytes_per_expert=4 << 20, vram_free_bytes=128 << 20, headroom_fraction=0.25
        )
        self.assertEqual(calibrated, 16 << 20)
        chunks = adapter.chunk_layer_union(frozenset({0, 1, 2, 3, 4, 5, 6}))
        self.assertEqual(chunks, (frozenset({0, 1, 2}), frozenset({3, 4, 5}), frozenset({6})))

        marked: list[object] = []
        protected: list[object] = []

        class _FakeReader:
            def mark_vram_resident(self, keys):
                marked.extend(keys)

            def set_tail_protected_keys(self, keys):
                protected.extend(keys)

        reader = _FakeReader()
        mgr = BlockSwapManager(total_blocks=4, blocks_to_swap=2, mode="async", exclusive_vram_ram=True)
        adapter.pipeline = types.SimpleNamespace(_block_swap_manager=mgr)
        adapter._layer_fields = lambda layer_idx, active: [(types.SimpleNamespace(reader=reader, prefix=f"l{layer_idx}."), "w1", sorted(active))]
        # Layer 0 is VRAM-resident (in resident_set={0, 1}), layer 2 is swapped.
        adapter._protect_routes({0: frozenset({1, 2}), 2: frozenset({3})})
        self.assertEqual(len(marked), 2)
        self.assertEqual(len(protected), 1)
        self.assertIn(id(reader), adapter._turnaround)
        self.assertNotIn(0, adapter._turnaround[id(reader)][1])
        self.assertIn(2, adapter._turnaround[id(reader)][1])

        # 3) Frozen BF16 weights must NOT be retained by the autograd graph after backward.
        x = torch.randn(2, 8, dtype=torch.bfloat16, requires_grad=True)
        lora = torch.nn.Parameter(torch.randn(8, 8, dtype=torch.bfloat16) * 0.01)

        def _make_bf16_loss():
            frozen_bf16 = torch.randn(8, 8, dtype=torch.bfloat16)  # requires_grad=False
            ref = weakref.ref(frozen_bf16)
            with reuse_packed_rows(1 << 20):
                shared = layer_shared_tensor(frozen_bf16, device="cpu", dtype=torch.bfloat16)
                self.assertFalse(shared.requires_grad)
                self.assertIsNone(shared.grad_fn)
                y = x @ shared + x @ lora
            return y.float().square().sum(), ref

        loss, weight_ref = _make_bf16_loss()
        loss.backward()
        del loss
        gc.collect()
        self.assertIsNone(weight_ref())
        self.assertIsNotNone(x.grad)
        self.assertIsNotNone(lora.grad)

    @unittest.skipIf(torch is None, "torch not installed")
    def test_bound_adaptive_replan_transactional_migration_rollback_and_boundary(self) -> None:
        blocks = [torch.nn.Linear(8, 8, bias=False) for _ in range(4)]
        for block in blocks:
            for p in block.parameters():
                p.requires_grad_(False)
        mgr = BlockSwapManager(
            total_blocks=4,
            blocks_to_swap=2,
            mode="sync",
            adaptive_swap=True,
            adaptive_target_free_vram_bytes=4 << 30,
            adaptive_min_blocks_to_swap=1,
            adaptive_max_blocks_to_swap=3,
        )
        mgr.bind([(i, b) for i, b in enumerate(blocks)], device=torch.device("cpu"))
        try:
            # 1) Safe boundary enforcement: cannot replan while a layer is held or backward is active.
            with mgr.hold_layer_residency(2):
                with self.assertRaisesRegex(RuntimeError, "safe execution boundary"):
                    mgr.adapt_swap_budget(vram_free_bytes=1 << 30, avg_block_bytes=1 << 30)
            self.assertEqual(mgr.blocks_to_swap, 2)
            mgr._backward_active = True
            try:
                with self.assertRaisesRegex(RuntimeError, "safe execution boundary"):
                    mgr.adapt_swap_budget(vram_free_bytes=1 << 30, avg_block_bytes=1 << 30)
            finally:
                mgr._backward_active = False

            # 2) Successful bound demotion (blocks_to_swap: 2 -> 3): demoted unit offloads & gets hook.
            old_resident = set(mgr.plan.resident_blocks)
            self.assertTrue(mgr.adapt_swap_budget(vram_free_bytes=1 << 30, avg_block_bytes=1 << 30))
            self.assertEqual(mgr.blocks_to_swap, 3)
            self.assertEqual(len(mgr._backward_hooks), 3)
            demoted = old_resident - mgr.plan.resident_set
            self.assertEqual(len(demoted), 1)
            for idx in demoted:
                self.assertIsNone(mgr._units[idx]._device)
            for idx in mgr.plan.resident_set:
                self.assertIsNotNone(mgr._units[idx]._device)

            # 3) Rollback on promotion load failure: plan, budget, unit state, and hooks stay intact.
            prev_plan = mgr.plan
            prev_swap = mgr.blocks_to_swap
            prev_hooks = len(mgr._backward_hooks)
            candidate_plan = mgr._build_plan(blocks_to_swap=2)
            promoted_idx = next(iter(candidate_plan.resident_set - prev_plan.resident_set))
            orig_load = mgr._units[promoted_idx].load

            def _fail_load(_dev, **_kw):
                raise RuntimeError("simulated OOM during promotion")

            mgr._units[promoted_idx].load = _fail_load
            try:
                with self.assertRaisesRegex(RuntimeError, "simulated OOM"):
                    mgr.adapt_swap_budget(vram_free_bytes=8 << 30, avg_block_bytes=1 << 30, churn_rate=0.5)
            finally:
                mgr._units[promoted_idx].load = orig_load
            self.assertEqual(mgr.blocks_to_swap, prev_swap)
            self.assertEqual(mgr.plan, prev_plan)
            self.assertEqual(len(mgr._backward_hooks), prev_hooks)
            self.assertIsNone(mgr._units[promoted_idx]._device)
            for idx in prev_plan.resident_set:
                self.assertIsNotNone(mgr._units[idx]._device)

            # 4) Successful promotion (blocks_to_swap: 3 -> 2): promoted unit loads & drops backward hook.
            self.assertTrue(
                mgr.adapt_swap_budget(vram_free_bytes=8 << 30, avg_block_bytes=1 << 30, churn_rate=0.5)
            )
            self.assertEqual(mgr.blocks_to_swap, 2)
            self.assertEqual(len(mgr._backward_hooks), 2)
            self.assertIsNotNone(mgr._units[promoted_idx]._device)
        finally:
            mgr.release_device()

    @unittest.skipIf(torch is None, "torch not installed")
    def test_physical_residency_accounting_no_ring_double_count_and_includes_cpu_backing(self) -> None:
        from mirai.core.training.residency.h2d_ring_residency import FlatRingModuleResidency

        mgr = BlockSwapManager(total_blocks=2, blocks_to_swap=1, mode="sync")

        class _FakeResidentUnit:
            bytes = 100
            host_bytes = 100
            device_bytes = 100
            backing_store_bytes = 0
            device = "cuda:0"

        class _FakeRingPool:
            ring_size = 2
            ring_buffer_bytes = 256
            h2d_copies = 1
            h2d_bytes = 100

        ring_unit = FlatRingModuleResidency(
            _FakeRingPool(),  # type: ignore[arg-type]
            module=torch.nn.Identity(),
            rank=0,
            bindings=[],
            cpu_flat=torch.empty(128, dtype=torch.uint8),
            pinned_bytes=0,
        )
        # Simulate an active ring-backed unit loaded on GPU.
        ring_unit._device = torch.device("cuda:0")
        mgr._device = torch.device("cuda:0")
        mgr._flat_ring = _FakeRingPool()  # type: ignore[assignment]
        mgr._units = {0: _FakeResidentUnit(), 1: ring_unit}  # type: ignore[dict-item]

        snap = mgr.snapshot()
        # Ring-backed active unit MUST NOT be double-counted in resident_bytes.
        self.assertEqual(snap["resident_bytes"], 100)
        self.assertEqual(snap["ring_buffer_bytes"], 256)
        # Retained CPU backing of BOTH resident unit (100B) and ring unit (128B) is accounted for.
        self.assertEqual(snap["host_backing_bytes"], 228)
        acct = mgr.unified_residency_accounting(host_cache_bytes=50, staging_bytes=20)
        self.assertEqual(acct["device_bytes"], 356)
        self.assertEqual(acct["host_bytes"], 278)
        self.assertEqual(acct["staging_bytes"], 20)
        self.assertEqual(acct["total_residency_bytes"], 654)

    @unittest.skipIf(torch is None, "torch not installed")
    def test_layerwise_adapter_wires_exclusive_vram_calibration_and_chunked_union_prefetch(self) -> None:
        from collections import defaultdict
        from mirai.core.models.compressed_weights.packed.packed_stream_cache import (
            PackedStreamHostCache,
            packed_stream_cache_key,
        )
        from mirai.core.models.compressed_weights.packed.packed_stream_layout import PackedTensorRegion
        from mirai.core.models.compressed_weights.packed.packed_stream_prefetch import (
            _select_from_layer_fields,
            packed_prefetch_identity,
            reuse_layer_prefetches,
        )
        from mirai.core.models.magi2_preview.layerwise_adapter import Magi2LayerwiseAdapter

        # 1) Exclusive VRAM transition: entering resident layer marks & evicts host cache; demotion unmarks.
        cache = PackedStreamHostCache(4096, eviction_policy="lru", exclusive_vram=True)
        k0 = packed_stream_cache_key("l0.w1", (0,), access="slice")
        k1 = packed_stream_cache_key("l0.w1", (1,), access="slice")
        self.assertTrue(cache.put(k0, (torch.zeros(64, dtype=torch.uint8),)))
        self.assertTrue(cache.put(k1, (torch.ones(64, dtype=torch.uint8),)))

        prefetched_chunks: list[list[int]] = []

        class _MockRing:
            _generation = 1
            _depth = 2

            def __init__(self) -> None:
                self.items: dict[object, torch.Tensor] = {}
                self.reads: list[tuple[bool, bool]] = []

            def take(self, identity):
                val = self.items.pop(identity, None)
                return (val is not None), val

            def discard_many(self, identities):
                for ident in identities:
                    self.items.pop(ident, None)

            def record_layer_read(self, *, reuse: bool, gather: bool) -> None:
                self.reads.append((reuse, gather))

        ring = _MockRing()
        tensor_bank = torch.arange(24, dtype=torch.float32).reshape(6, 4)

        class _MockReader:
            def __init__(self) -> None:
                self._regions = {
                    "l0.w1": PackedTensorRegion("s.st", "F32", (6, 4), 0, 6 * 4 * 4),
                }
                self._prefetch = ring

            def mark_vram_resident(self, keys):
                return cache.mark_vram_resident(keys)

            def unmark_vram_resident(self, keys):
                cache.unmark_vram_resident(keys)

        class _MockView:
            def __init__(self, reader) -> None:
                self.reader = reader
                self.prefix = "l0."

            def prefetch_slices_to_device(self, field_name, group_ids, *, device, **_kw):
                prefetched_chunks.append(list(group_ids))
                ident = packed_prefetch_identity(self.prefix + field_name, group_ids, device=device, dtype=None)
                ring.items[ident] = tensor_bank[list(group_ids)].clone()
                return True

        mock_reader = _MockReader()
        mock_view = _MockView(mock_reader)
        mgr = BlockSwapManager(total_blocks=2, blocks_to_swap=1, mode="sync", exclusive_vram_ram=True)

        adapter = Magi2LayerwiseAdapter.__new__(Magi2LayerwiseAdapter)
        adapter.pipeline = types.SimpleNamespace(_block_swap_manager=mgr, _expert_stores={})
        adapter._reuse_bytes = 1 << 20
        adapter._calibrated_reuse_bytes = 1 << 20
        adapter._calibrate_device_reuse = True
        adapter._prefer_device = False
        adapter._return_costs = ()
        adapter._chunked_layer_union_experts = 2
        adapter._exclusive_vram_ram = True
        adapter._exclusive_vram_keys = {}
        adapter._observed_layer_reuse_bytes = {}
        adapter._packed_prefetches = defaultdict(list)
        adapter._turnaround = {}
        adapter._head_routes = {}
        adapter._head_start = -1
        adapter._scoped_weight_borrow = False
        adapter._oracle_plan = None
        adapter._history = None
        adapter._scheduled_caches = []
        adapter._first_replay_layer = 0
        adapter._layer_devices = {0: torch.device("cpu")}
        adapter.prologue_device = torch.device("cpu")
        adapter.packed_reuse_hits = 0
        adapter.packed_reuse_bytes = 0
        adapter._layer_fields = lambda idx, active, prefetch=False, order=(): [
            (mock_view, "w1", sorted(active) if active else [])
        ]

        # 2) Chunked layer union prefetch splits {0, 1, 2, 3, 4} into chunks of <=2 and serves cross-chunk selects.
        adapter.prefetch_layer(0, frozenset({0, 1, 2, 3, 4}))
        self.assertEqual(prefetched_chunks, [[0, 1], [2, 3], [4]])
        self.assertEqual(len(adapter._packed_prefetches[0]), 3)
        with reuse_layer_prefetches(adapter._packed_prefetches[0]):
            from mirai.core.models.compressed_weights.packed.packed_stream_prefetch import _layer_fields

            fields_map = _layer_fields.get()
            assert fields_map is not None
            chunk_fields = fields_map[(ring, "l0.w1", "cpu", "None")]
            self.assertEqual(len(chunk_fields), 3)
            selected = _select_from_layer_fields(chunk_fields, (0, 3, 4))
            self.assertIsNotNone(selected)
            torch.testing.assert_close(selected[0], tensor_bank[[0, 3, 4]])

        # 3) enter_layer_residency actually invokes exclusive VRAM sync AND online reuse calibration.
        with adapter.enter_layer_residency(0, frozenset({0, 1})):
            # Layer 0 is VRAM-resident in plan -> k0, k1 evicted from host RAM cache.
            self.assertEqual(cache.snapshot()["cache_resident_bytes"], 0)
            # Calibration sized reuse budget to 2 active experts * 16 bytes/expert = 32 bytes.
            self.assertEqual(adapter._calibrated_reuse_bytes, 32)
        # Demoting layer 0 (blocks_to_swap=2 -> resident_set empty) unmarks exclusive keys on re-entry.
        mgr._plan = mgr._build_plan(blocks_to_swap=2)
        with adapter.enter_layer_residency(0, frozenset({0, 1})):
            self.assertTrue(cache.put(k0, (torch.zeros(64, dtype=torch.uint8),)))
        # 4) _protect_routes registers exclusive keys in _exclusive_vram_keys so demotion unmarks them.
        mgr._plan = mgr._build_plan(blocks_to_swap=1)
        adapter._protect_routes({0: frozenset({0})})
        self.assertIn(0, adapter._exclusive_vram_keys)
        self.assertFalse(cache.put(k0, (torch.zeros(64, dtype=torch.uint8),)))
        mgr._plan = mgr._build_plan(blocks_to_swap=2)
        adapter._sync_layer_exclusive_vram(0, frozenset({0}))
        self.assertNotIn(0, adapter._exclusive_vram_keys)
        self.assertTrue(cache.put(k0, (torch.zeros(64, dtype=torch.uint8),)))

    @unittest.skipIf(torch is None, "torch not installed")
    def test_pipeline_finish_backward_offloads_invokes_adaptive_swap_via_mem_get_info(self) -> None:
        from unittest import mock
        from mirai.core.models.magi2_preview.pipeline import Magi2PreviewPipeline

        class _FakeCudaUnit:
            def __init__(self, nbytes: int, loaded: bool) -> None:
                self.bytes = nbytes
                self.host_bytes = nbytes
                self.backing_store_bytes = 0
                self._device = torch.device("cuda:0") if loaded else None
                self.offloads = 0
                self.loads = 0

            @property
            def device(self) -> str:
                return "cpu" if self._device is None else str(self._device)

            @property
            def device_bytes(self) -> int:
                return 0 if self._device is None else self.bytes

            def offload(self) -> None:
                self._device = None
                self.offloads += 1

            def load(self, device) -> None:
                self._device = torch.device(device)
                self.loads += 1

            def module(self):
                return None

        mgr = BlockSwapManager(
            total_blocks=4,
            blocks_to_swap=1,
            mode="sync",
            adaptive_swap=True,
            adaptive_target_free_vram_bytes=4 << 30,
        )
        mgr._device = torch.device("cuda:0")
        mgr._transfer_strategy = "per_tensor"
        mgr._units = {
            0: _FakeCudaUnit(1 << 30, loaded=True),
            1: _FakeCudaUnit(1 << 30, loaded=True),
            2: _FakeCudaUnit(1 << 30, loaded=True),
            3: _FakeCudaUnit(1 << 30, loaded=False),
        }
        mgr._rebuild_per_tensor_backward_hooks = lambda: None  # type: ignore[method-assign]
        mgr._synchronize_before_replan = lambda: None  # type: ignore[method-assign]

        pipe = Magi2PreviewPipeline.__new__(Magi2PreviewPipeline)
        pipe._block_swap_manager = mgr
        pipe._active_overlap_scopes = []
        pipe._active_block_swap_indices = []
        pipe._stream_mapping = None

        # Error-recovery flush_runtime_offloads MUST NOT adapt the swap budget.
        with (
            mock.patch("torch.cuda.is_available", return_value=True),
            mock.patch("torch.cuda.mem_get_info", return_value=(1 << 30, 32 << 30)) as mem_info,
        ):
            pipe.flush_runtime_offloads()
            self.assertEqual(mgr.blocks_to_swap, 1)
            self.assertEqual(mem_info.call_count, 0)

        # Normal post-step finish_backward_offloads MUST invoke adaptive replanning via mem_get_info().
        with (
            mock.patch("torch.cuda.is_available", return_value=True),
            mock.patch("torch.cuda.mem_get_info", return_value=(1 << 30, 32 << 30)) as mem_info,
        ):
            pipe.finish_backward_offloads()
            self.assertEqual(mem_info.call_count, 1)
            self.assertEqual(mgr.blocks_to_swap, 2)
            self.assertEqual(mgr.unified_residency_accounting()["adaptive_replans"], 1)

    def test_configure_inference_weight_residency_forwards_adaptive_and_exclusive_flags(self) -> None:
        from types import SimpleNamespace
        from mirai.core.training.preview.preview_runtime import _build_weight_residency_kwargs

        recorded: dict[str, object] = {}

        class _SupportingPipeline:
            def supports_weight_residency_strategy(self) -> bool:
                return True

            def set_weight_residency_strategy(
                self,
                *,
                strategy: str,
                blocks_to_swap: int,
                mode: str,
                block_swap_backward: bool = True,
                offload_dir: str | None = None,
                block_residency_planner: str = "uniform",
                block_swap_prefetch_depth: int = 1,
                block_residency_priority: str = "index",
                block_swap_transfer_strategy: str = "per_tensor",
                block_swap_adaptive_budget: bool = False,
                block_swap_adaptive_target_free_gib: float = 0.0,
                residency_exclusive_vram_ram: bool = False,
                execution_mode: object = None,
            ) -> None:
                recorded.update(
                    strategy=strategy,
                    blocks_to_swap=blocks_to_swap,
                    block_swap_adaptive_budget=block_swap_adaptive_budget,
                    block_swap_adaptive_target_free_gib=block_swap_adaptive_target_free_gib,
                    residency_exclusive_vram_ram=residency_exclusive_vram_ram,
                )

        class _LegacyPipeline:
            def supports_weight_residency_strategy(self) -> bool:
                return True

            def set_weight_residency_strategy(
                self,
                *,
                strategy: str,
                blocks_to_swap: int,
                mode: str,
                block_swap_backward: bool = True,
                offload_dir: str | None = None,
                block_residency_planner: str = "uniform",
                block_swap_prefetch_depth: int = 1,
                block_residency_priority: str = "index",
                block_swap_transfer_strategy: str = "per_tensor",
                execution_mode: object = None,
            ) -> None:
                recorded["legacy_called"] = True

        def _cfg(*, adaptive: bool, target_gib: float, exclusive: bool) -> SimpleNamespace:
            return SimpleNamespace(
                model=SimpleNamespace(type="magi2_preview"),
                inference=SimpleNamespace(blocks_to_swap=4, block_swap_mode="async"),
                memory=SimpleNamespace(
                    weight_residency_strategy="block_swap",
                    block_swap_prefetch_depth=1,
                    block_residency_priority="index",
                    block_swap_transfer_strategy="per_tensor",
                    stream_disk_direct_shards=False,
                    block_swap_adaptive_budget=adaptive,
                    block_swap_adaptive_target_free_gib=target_gib,
                    residency_exclusive_vram_ram=exclusive,
                ),
                logging=SimpleNamespace(output_dir="."),
            )

        # Default-off stays compatible with pipelines that do not expose the new kwargs.
        self.assertEqual(
            configure_inference_weight_residency(
                _LegacyPipeline(), config=_cfg(adaptive=False, target_gib=0.0, exclusive=False)
            ),
            "block_swap",
        )
        self.assertTrue(recorded.get("legacy_called"))

        # Opt-in flags forward cleanly to supporting pipelines.
        self.assertEqual(
            configure_inference_weight_residency(
                _SupportingPipeline(), config=_cfg(adaptive=True, target_gib=4.0, exclusive=True)
            ),
            "block_swap",
        )
        self.assertTrue(recorded["block_swap_adaptive_budget"])
        self.assertEqual(recorded["block_swap_adaptive_target_free_gib"], 4.0)
        self.assertTrue(recorded["residency_exclusive_vram_ram"])

        # Unsupported pipelines fail closed when opt-in flags are requested.
        with self.assertRaisesRegex(ValueError, "block_swap_adaptive_budget"):
            configure_inference_weight_residency(
                _LegacyPipeline(), config=_cfg(adaptive=True, target_gib=2.0, exclusive=False)
            )
        with self.assertRaisesRegex(ValueError, "residency_exclusive_vram_ram"):
            configure_inference_weight_residency(
                _LegacyPipeline(), config=_cfg(adaptive=False, target_gib=0.0, exclusive=True)
            )

        # Preview state restore preserves all three opt-in fields on supporting pipelines.
        restored = _build_weight_residency_kwargs(
            _SupportingPipeline(),
            {
                "block_swap_adaptive_budget": True,
                "block_swap_adaptive_target_free_gib": 3.5,
                "residency_exclusive_vram_ram": True,
            },
            strategy="block_swap",
            blocks_to_swap=4,
            mode="async",
            block_swap_backward=True,
        )
        self.assertTrue(restored["block_swap_adaptive_budget"])
        self.assertEqual(restored["block_swap_adaptive_target_free_gib"], 3.5)
        self.assertTrue(restored["residency_exclusive_vram_ram"])


class UnifiedResidencyAndChurnTests(unittest.TestCase):
    def test_unified_host_budget_single_deduction_and_first_anchor_fail_closed(self) -> None:
        from mirai.core.training.residency.residency_plan import (
            build_residency_plan,
            resolve_unified_host_budget,
        )

        # Single deduction across all reservations (no double counting of staging).
        budget = resolve_unified_host_budget(
            total_host_budget_bytes=1000,
            staging_budget_bytes=100,
            io_reserved_bytes=50,
            warm_reserved_bytes=50,
            dataset_resident_bytes=100,
            pending_snapshot_bytes=50,
            input_host_bytes=50,
            replay_host_bytes=50,
            dma_double_buffer_bytes=50,
            mandatory_first_anchor_bytes=500,
        )
        self.assertEqual(budget.total_reserved_bytes, 500)
        self.assertEqual(budget.available_bytes, 500)

        # Counterexample: 100 B budget cannot fit a 128 B mandatory first anchor -> fail closed.
        with self.assertRaisesRegex(ValueError, "mandatory first boundary anchor"):
            resolve_unified_host_budget(
                total_host_budget_bytes=100,
                mandatory_first_anchor_bytes=128,
            )

        plan = build_residency_plan(
            total_blocks=8,
            blocks_to_swap=4,
            joint_host_budget_bytes=1000,
            staging_budget_bytes=100,
            unified_boundary_budget=True,
            boundary_reserved_bytes=200,
        )
        self.assertEqual(plan.effective_host_cache_bytes, 700)
        avail = plan.available_host_budget_bytes(io_reserved_bytes=100, mandatory_first_anchor_bytes=800)
        self.assertEqual(avail.available_bytes, 800)

    def test_eviction_churn_tracker_per_layer_cold_start_hysteresis_and_persistence(self) -> None:
        from mirai.core.training.residency.residency_plan import EvictionChurnTracker

        tracker = EvictionChurnTracker()
        # Cold start: fewer than min_admissions=2 -> 0.0 score & 0.0 penalty.
        tracker.record_eviction((2, 0), 1 << 20)
        self.assertTrue(tracker.record_admission((2, 0), 1 << 20))
        self.assertEqual(tracker.layer_churn_score(2, min_admissions=2), 0.0)
        self.assertEqual(tracker.layer_traffic_penalties(4, min_admissions=2), (0.0, 0.0, 0.0, 0.0))

        # Second admission crosses cold-start threshold.
        tracker.record_eviction((2, 1), 3 << 20, layer_idx=2)
        self.assertTrue(tracker.record_admission((2, 1), 3 << 20, layer_idx=2))
        self.assertAlmostEqual(tracker.layer_churn_score(2, min_admissions=2), 1.0)
        p1 = tracker.layer_traffic_penalties(4, min_admissions=2, ms_per_mib=2.0)
        self.assertEqual(p1, (0.0, 0.0, 8.0, 0.0))

        # Hysteresis: small delta (<15%) keeps previous penalty.
        tracker.record_eviction((2, 2), int(0.4 * (1 << 20)), layer_idx=2)
        tracker.record_admission((2, 2), int(0.4 * (1 << 20)), layer_idx=2)
        p2 = tracker.layer_traffic_penalties(4, previous_penalties=p1, hysteresis_ratio=0.15, ms_per_mib=2.0)
        self.assertEqual(p2, p1)

        # Large delta (>=15%) updates penalty.
        tracker.record_eviction((2, 3), 2 << 20, layer_idx=2)
        tracker.record_admission((2, 3), 2 << 20, layer_idx=2)
        p3 = tracker.layer_traffic_penalties(4, previous_penalties=p1, hysteresis_ratio=0.15, ms_per_mib=2.0)
        self.assertGreater(p3[2], p1[2])

        # Persistence roundtrip (including recently_evicted history) and deterministic reset.
        tracker.record_eviction((1, 99), 2 << 20, layer_idx=1)
        snap = tracker.state_dict()
        restored = EvictionChurnTracker()
        restored.load_state_dict(snap)
        self.assertEqual(restored.state_dict(), snap)
        self.assertIn(2, restored.snapshot()["per_layer_churn"])
        self.assertTrue(restored.record_admission((1, 99), 2 << 20, layer_idx=1))
        restored.reset()
        self.assertEqual(restored.admissions, 0)
        self.assertEqual(restored.snapshot()["per_layer_churn"], {})


if __name__ == "__main__":
    unittest.main()
