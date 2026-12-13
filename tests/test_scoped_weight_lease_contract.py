"""CPU contracts for scoped packed-weight leases and training paged pools."""

from __future__ import annotations

import itertools
import sys
import threading
from contextlib import contextmanager, nullcontext
from copy import deepcopy
from types import SimpleNamespace
from typing import Any, Iterator
from unittest import mock

import pytest
import torch
from torch import nn

from mirai.config.schema import ConfigError, TrainingConfig
from mirai.core.models.compressed_weights.packed.fixed_cuda_arena import (
    ArenaGenerationMismatchError,
    ArenaSlotLease,
    FixedCudaArena,
    ScopedWeightBorrowScope,
    guard_scoped_saved_tensors,
    is_scoped_weight_borrow_active,
    scoped_weight_borrow_scope,
)
from mirai.core.models.compressed_weights.packed.packed_stream import StreamingPackedTensorMapping
from mirai.core.models.magi2_preview.quantized_experts import (
    Magi2Nf4ExpertStore,
    Magi2PackedExpertStore,
    PackedExpertRangeView,
)
from mirai.core.training.objectives.engine import TrainingLossResult
from mirai.core.training.residency.device_residency import DeviceResidencyPlanner
from mirai.core.training.residency.unified_paged_pool import (
    PageGenerationMismatchError,
    PageKind,
    TrainingPagedPoolManager,
    UnifiedPagedPool,
)
from mirai.core.training.runtime.execution import accumulate_training_gradients
from mirai.core.training.runtime.layerwise_microbatch import (
    LayerwiseMicrobatchConfig,
    RoutingRecord,
    execute_layerwise_microbatches,
)


class SentinelStepError(RuntimeError):
    pass


def make_stream() -> Any:
    stream = mock.Mock(name="cuda-stream")
    stream.device = torch.device("cuda:0")
    stream.cuda_stream = 17
    return stream


def make_cpu_backed_arena(*, slots: int = 2, slot_bytes: int = 4096) -> FixedCudaArena:
    cuda = SimpleNamespace(
        Device=mock.Mock(side_effect=lambda _: nullcontext()),
        ExternalStream=mock.Mock(side_effect=lambda _: nullcontext()),
        Memory=mock.Mock(return_value=SimpleNamespace(ptr=4096)),
        MemoryPointer=mock.Mock(),
    )
    cupy = SimpleNamespace(cuda=cuda, uint8=object(), ndarray=mock.Mock())
    initial_stream = SimpleNamespace(device=torch.device("cuda:0"), cuda_stream=17)
    storage = torch.zeros(slots * slot_bytes, dtype=torch.uint8)
    with mock.patch.dict(sys.modules, {"cupy": cupy}), mock.patch(
        "torch.cuda.current_stream", return_value=initial_stream
    ), mock.patch("torch.from_dlpack", return_value=storage):
        return FixedCudaArena(device="cuda:0", slots=slots, slot_bytes=slot_bytes, alignment=16)


@contextmanager
def patched_cuda_events() -> Iterator[list[Any]]:
    events = []

    def factory():
        event = mock.Mock(name=f"cuda-event-{len(events)}")
        event.query.return_value = True
        events.append(event)
        return event

    with mock.patch("torch.cuda.Event", side_effect=factory):
        yield events


def test_scoped_lease_config_defaults_and_validation() -> None:
    defaults = TrainingConfig.from_dict({})
    assert defaults.training.layerwise_scoped_weight_borrow is False
    assert defaults.memory.unified_paged_vram_pool is False
    assert defaults.memory.unified_paged_vram_pool_training is False

    accepted = TrainingConfig.from_dict({
        "training": {"grad_accum_schedule": "layerwise", "layerwise_scoped_weight_borrow": True}
    })
    assert accepted.training.layerwise_scoped_weight_borrow is True

    with pytest.raises(ConfigError, match="layerwise_scoped_weight_borrow requires"):
        TrainingConfig.from_dict({"training": {"layerwise_scoped_weight_borrow": True}})

    for invalid in (1, 0, "true", None):
        with pytest.raises(ConfigError, match="layerwise_scoped_weight_borrow must be a boolean"):
            TrainingConfig.from_dict({
                "training": {
                    "grad_accum_schedule": "layerwise",
                    "layerwise_scoped_weight_borrow": invalid,
                }
            })


def test_training_paged_pool_config_validation() -> None:
    with pytest.raises(ConfigError, match="unified_paged_vram_pool_training requires"):
        TrainingConfig.from_dict({"memory": {"unified_paged_vram_pool_training": True}})

    with pytest.raises(ConfigError, match="unified_paged_vram_direct_fp4"):
        TrainingConfig.from_dict({"memory": {
            "unified_paged_vram_pool": True,
            "unified_paged_vram_pool_training": True,
            "unified_paged_vram_direct_fp4": True,
            "unified_paged_vram_pool_gib": 1.0,
        }})

    for invalid in (1, 0, "true", None):
        with pytest.raises(ConfigError, match="unified_paged_vram_pool_training must be a boolean"):
            TrainingConfig.from_dict({"memory": {"unified_paged_vram_pool_training": invalid}})


def test_training_runtime_accepts_training_pool_only_with_explicit_training_mode() -> None:
    from mirai.core.training.runtime.contract import validate_training_runtime_config
    from mirai.core.training.trainer import Trainer

    inference_only = TrainingConfig.from_dict({"memory": {
        "unified_paged_vram_pool": True,
        "unified_paged_vram_pool_gib": 1.0,
    }})
    with pytest.raises(ValueError, match="inference-only"):
        validate_training_runtime_config(inference_only)
    with pytest.raises(ValueError, match="inference-only"):
        Trainer(inference_only)

    for schedule in ("sequential", "layerwise"):
        training = {"gradient_accumulation": 1}
        if schedule == "layerwise":
            training["grad_accum_schedule"] = "layerwise"
        config = TrainingConfig.from_dict({
            "training": training,
            "memory": {
                "unified_paged_vram_pool": True,
                "unified_paged_vram_pool_training": True,
                "unified_paged_vram_pool_gib": 1.0,
            },
        })
        validate_training_runtime_config(config)


def test_fixed_cuda_arena_generations_invalidate_reused_leases() -> None:
    arena = make_cpu_backed_arena(slots=1, slot_bytes=64)
    stream = make_stream()
    with patched_cuda_events():
        with arena.lease_checked(stream) as first:
            assert isinstance(first, ArenaSlotLease)
            assert first.slot_index == 0
            assert first.generation == 1
            assert arena.slot_generation(0) == 1
            assert arena.verify_generation(0, 1)
            assert first.is_valid()
            assert first.view_bytes(8).numel() == 8
            assert arena.active_leases == 1
        assert arena.active_leases == 0
        assert not first.is_valid()
        with pytest.raises(ArenaGenerationMismatchError):
            first.assert_valid()
        with pytest.raises(ArenaGenerationMismatchError):
            first.view_bytes(1)

        with arena.lease_checked(stream) as second:
            assert second.slot_index == first.slot_index
            assert second.generation == 2
            assert arena.slot_generation(0) == 2
            assert not arena.verify_generation(0, first.generation)
            assert not first.is_valid()
            with pytest.raises(ArenaGenerationMismatchError):
                arena.assert_generation(0, first.generation, context="reuse")
            with pytest.raises(ArenaGenerationMismatchError):
                first.assert_valid("reused")
        assert arena.active_leases == 0

    snapshot = arena.snapshot()
    assert snapshot["total_leases_issued"] == 2
    assert snapshot["active_leases"] == 0
    assert snapshot["available_slots"] == 1


@pytest.mark.parametrize("outcome", ["success", "abort", "discard", "wait_error"])
def test_packed_slot_fences_only_the_consumed_slot(outcome):
    from contextlib import ExitStack
    from mirai.core.models.compressed_weights.packed.packed_stream_prefetch import PackedCudaSlotTransfer

    arena = make_cpu_backed_arena(slots=2)
    producer, consumer = make_stream(), make_stream()
    with patched_cuda_events() as events, mock.patch("torch.cuda.current_stream", return_value=consumer):
        stack = ExitStack()
        lease = stack.enter_context(arena.lease_checked(producer, wait=False, prefer_ready=True))
        ready = mock.Mock()
        transfer = PackedCudaSlotTransfer(lease.storage, ready, producer, stack.close, lease)
        if outcome == "discard":
            transfer.release()
        elif outcome == "wait_error":
            consumer.wait_event.side_effect = SentinelStepError("wait")
            with pytest.raises(SentinelStepError), transfer.borrow():
                pytest.fail("A failed wait cannot yield the slot.")
        else:
            with pytest.raises(SentinelStepError) if outcome == "abort" else nullcontext():
                with transfer.borrow() as value:
                    assert value is lease.storage
                    if outcome == "abort":
                        raise SentinelStepError()
            consumer.wait_event.assert_called_once_with(ready)
        assert not lease.is_valid()
        events[0].record.assert_called_once_with(consumer if outcome in ("abort", "success") else producer)
        events[0].query.return_value = False
        with arena.lease_checked(producer, prefer_ready=True) as second:
            assert second.slot_index == 1
        with arena.lease_checked(producer, prefer_ready=True) as third:
            assert third.slot_index == 1
        producer.wait_event.assert_called_once_with(events[1])
        events[0].synchronize.assert_not_called()
        assert arena.active_leases == 0
        arena.synchronize()
        events[0].synchronize.assert_called_once()


def test_failed_slot_wait_preserves_prior_consumer_fence():
    arena = make_cpu_backed_arena(slots=1)
    producer, consumer = make_stream(), make_stream()
    with patched_cuda_events() as events:
        with arena.lease_checked(producer) as lease:
            lease.finish_on(consumer)
        producer.wait_event.side_effect = SentinelStepError("wait")
        with pytest.raises(SentinelStepError), arena.lease_checked(producer):
            pytest.fail("Unsafe reuse after a failed stream wait.")
        assert not arena.active_leases and len(events) == 1
        producer.wait_event.side_effect = None
        with arena.lease_checked(producer) as next_lease:
            assert next_lease.is_valid()
        assert producer.wait_event.call_args_list == [mock.call(events[0]), mock.call(events[0])]


@pytest.mark.parametrize("fatal", [False, True])
def test_packed_slot_record_failure_drains_last_consumer_or_disables_arena(fatal):
    arena = make_cpu_backed_arena(slots=1)
    producer, consumer = make_stream(), make_stream()
    if fatal:
        consumer.synchronize.side_effect = SentinelStepError("unverified")
    with mock.patch("torch.cuda.Event") as event:
        event.return_value.record.side_effect = SentinelStepError("record")
        with pytest.raises(SentinelStepError, match="unverified" if fatal else "record"):
            with arena.lease_checked(producer) as lease:
                lease.finish_on(consumer)
        consumer.synchronize.assert_called_once()
        producer.synchronize.assert_not_called()
        if fatal:
            with pytest.raises(RuntimeError, match="could not be verified"), arena.lease_checked(producer):
                pytest.fail("A failed drain cannot release an unverified slot.")
        else:
            assert arena.snapshot()["available_slots"] == 1


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("abort", [False, True])
def test_packed_slot_delayed_gpu_reader_survives_host_wrap_and_exit(tmp_path, monkeypatch, abort):
    pytest.importorskip("cupy")
    from safetensors.torch import save_file
    from mirai.core.models.compressed_weights.packed import packed_stream

    monkeypatch.setenv("MIRAI_PACKED_CUDA_ARENA", "raw")
    monkeypatch.setattr(packed_stream, "_CUDA_STAGING_SLOTS", 2)
    monkeypatch.setattr(packed_stream, "_MAX_RANGE_BYTES", 4096)
    source = torch.arange(8 * 1024, dtype=torch.float32).reshape(8, 1024)
    path = tmp_path / "slots.safetensors"
    save_file({"w": source}, path)
    device = torch.device("cuda", torch.cuda.current_device())
    consumer = torch.cuda.Stream(device=device)
    with StreamingPackedTensorMapping(
        path, cache_capacity_bytes=8192, cache_expert_slices=True, prefetch_depth=2, staging_capacity_bytes=8192,
    ) as reader:
        def upload(index):
            return reader._load_prefetched_slot("w", reader._region("w"), (index,), device, 4096)

        first = upload(0)
        with torch.cuda.stream(consumer), pytest.raises(SentinelStepError) if abort else nullcontext():
            transform = torch.eye(32, device=device).flip(1)
            torch.mm(transform, transform)
            with first.borrow() as field:
                torch.cuda._sleep(12_000_000)
                result = torch.mm(field.view(32, 32), transform)
                if abort:
                    raise SentinelStepError("abort after enqueue")
        observed = []
        for i in range(1, 8):
            transfer = upload(i)
            if i % 2:
                transfer.release()
            else:
                with transfer.borrow() as field:
                    observed.append((i, field.clone()))
        assert reader._staging_pool.pinned_bytes == 8192
        assert reader._prefetch_packed_arena.active_leases == 0
    consumer.synchronize()
    torch.testing.assert_close(result.cpu(), source[0].view(32, 32).flip(1), rtol=0, atol=0)
    for i, value in observed:
        torch.testing.assert_close(value.cpu(), source[i:i + 1], rtol=0, atol=0)


def test_fixed_cuda_arena_releases_slot_after_exception() -> None:
    arena = make_cpu_backed_arena(slots=1, slot_bytes=64)
    stream = make_stream()
    with patched_cuda_events():
        with pytest.raises(SentinelStepError, match="consumer failed"):
            with arena.lease_checked(stream) as lease:
                assert lease.is_valid()
                raise SentinelStepError("consumer failed")
    assert arena.active_leases == 0
    assert arena.snapshot()["available_slots"] == 1


def test_scoped_weight_borrow_scope_metrics_and_leak_detection() -> None:
    arena = make_cpu_backed_arena(slots=1, slot_bytes=64)
    stream = make_stream()
    with patched_cuda_events(), scoped_weight_borrow_scope() as scope:
        assert scope is not None
        assert is_scoped_weight_borrow_active()
        with arena.lease_checked(stream) as lease:
            scope.enter_lease(lease)
            scope.record_generation_check()
            assert scope.snapshot() == {
                "active_leases": 1,
                "total_borrows": 1,
                "generation_checks": 1,
                "peak_active_leases": 1,
            }
            with pytest.raises(RuntimeError, match="leaked a scoped weight lease"):
                scope.assert_no_leaks("manual")
            scope.exit_lease(lease)
            scope.assert_no_leaks("manual")
        assert scope.snapshot()["active_leases"] == 0
    assert not is_scoped_weight_borrow_active()


def test_guard_scoped_saved_tensors_fails_closed_after_slot_reuse() -> None:
    arena = make_cpu_backed_arena(slots=1, slot_bytes=64)
    stream = make_stream()
    with patched_cuda_events():
        with arena.lease_checked(stream) as lease:
            weight = lease.view_bytes(16).view(torch.float32).view(2, 2)
            weight.copy_(torch.tensor([[1.0, 2.0], [3.0, 4.0]]))
            x_valid = torch.eye(2, requires_grad=True)
            x_deferred = torch.tensor([[1.0, 0.5], [0.25, 1.0]], requires_grad=True)
            with guard_scoped_saved_tensors(lease, weight):
                valid_output = x_valid @ weight
                deferred_output = x_deferred @ weight
            valid_output.backward(torch.ones_like(valid_output))

        with arena.lease_checked(stream):
            assert not lease.is_valid()
            with pytest.raises(ArenaGenerationMismatchError):
                deferred_output.backward(torch.ones_like(deferred_output))


@pytest.mark.parametrize("arena_alias", [False, True])
def test_guard_scoped_saved_tensors_preserves_inplace_version_checks(arena_alias: bool) -> None:
    arena = make_cpu_backed_arena(slots=1, slot_bytes=64)
    with patched_cuda_events(), arena.lease_checked(make_stream()) as lease:
        weight = lease.view_bytes(16).view(torch.float32)
        saved = weight if arena_alias else torch.zeros_like(weight)
        x = torch.ones_like(weight, requires_grad=True)
        with guard_scoped_saved_tensors(lease, weight):
            output = (x * saved).sum()
            saved.add_(1)
        with pytest.raises(RuntimeError, match="modified by an inplace operation"):
            output.backward()


def test_nested_saved_tensor_guard_tracks_outer_slot_views() -> None:
    arena = make_cpu_backed_arena(slots=2, slot_bytes=64)
    stream = make_stream()
    with patched_cuda_events(), arena.lease_checked(stream) as outer:
        a = outer.view_bytes(16).view(torch.float32)
        with guard_scoped_saved_tensors(outer, a):
            with arena.lease_checked(stream) as inner:
                b = inner.view_bytes(16).view(torch.float32)
                with guard_scoped_saved_tensors(inner, b):
                    output = (torch.ones(3, requires_grad=True) * a[1:]).sum()
    with pytest.raises(ArenaGenerationMismatchError, match="backward.saved_tensor_unpack"):
        output.backward()


def make_mapping_reader(arena: FixedCudaArena, stream: Any) -> StreamingPackedTensorMapping:
    reader = StreamingPackedTensorMapping.__new__(StreamingPackedTensorMapping)
    reader._raw_staging = True
    reader._closed = False
    reader._prefetch = None
    reader._staging_lock = threading.RLock()
    reader._prefetch_dense_lock = threading.RLock()
    reader._staging_arena = arena
    reader._staging_arena_device = stream.device
    reader._prefetch_dense_arena = None
    reader._prefetch_packed_arena = None
    return reader


def test_streaming_mapping_borrow_cuda_weight_lease_tracks_scope() -> None:
    arena = make_cpu_backed_arena(slots=1, slot_bytes=128)
    stream = make_stream()
    reader = make_mapping_reader(arena, stream)
    with patched_cuda_events(), mock.patch("torch.cuda.current_stream", return_value=stream):
        with scoped_weight_borrow_scope() as scope:
            with reader.borrow_cuda_weight_lease((2, 2), dtype=torch.float32, device="cuda:0") as (tensor, lease):
                assert tensor.shape == (2, 2)
                assert tensor.dtype == torch.float32
                assert lease is not None and lease.is_valid()
                assert arena.active_leases == 1
                assert reader.active_cuda_arena_leases() == 1
            assert arena.active_leases == 0
            assert reader.active_cuda_arena_leases() == 0
            assert lease is not None and not lease.is_valid()
            assert scope is not None
            assert scope.total_borrows == 1
            assert scope.peak_active_leases == 1
            assert scope.generation_checks >= 2


class ArenaLeaseReader:
    def __init__(self, arena: FixedCudaArena, stream: Any) -> None:
        self.arena = arena
        self.stream = stream
        self.borrow_calls = 0
        self.last_lease = None

    @contextmanager
    def borrow_cuda_weight_lease(self, shape, *, dtype, device):
        self.borrow_calls += 1
        size = torch.Size(shape).numel() * torch.empty((), device="meta", dtype=dtype).element_size()
        with StreamingPackedTensorMapping._borrow_cuda_slot(
            self.arena, self.stream, context="contract-store-borrow"
        ) as (slot, lease):
            tensor = slot[:size].view(dtype).view(shape)
            self.last_lease = lease
            yield tensor, lease

    def active_cuda_arena_leases(self) -> int:
        return self.arena.active_leases


def install_fake_materialize(store: Magi2Nf4ExpertStore) -> mock.Mock:
    def fake_materialize(key, start, stop, *, dtype, device, group_ids=None, out=None):
        _ = key, device, group_ids
        _, rows, cols = store.expert_weight_shape("W_gate")
        shape = (stop - start, rows, cols)
        result = out if out is not None else torch.empty(shape, dtype=dtype)
        values = torch.arange(result.numel(), dtype=torch.float32).reshape(result.shape)
        result.copy_(values.to(dtype))
        return result

    return mock.Mock(side_effect=fake_materialize)


def make_nf4_store(reader: ArenaLeaseReader) -> Magi2Nf4ExpertStore:
    store = Magi2Nf4ExpertStore(num_groups=1)
    store._meta = SimpleNamespace(weight_dtype=torch.float32)
    store._shapes["W_gate"] = (1, 2, 2)
    store._dtypes["W_gate"] = torch.float32
    store._packed_range_reader = reader
    return store


def make_packed_store(reader: ArenaLeaseReader) -> Magi2PackedExpertStore:
    store = Magi2PackedExpertStore(num_groups=1, quant_format="int4")
    store._shapes["W_gate"] = (1, 2, 2)
    store._dtypes["W_gate"] = torch.float32
    store._packed_range_reader = reader
    return store


@pytest.mark.parametrize("store_kind", ["nf4", "packed"])
def test_expert_store_scoped_borrow_uses_generation_checked_lease_in_grad_mode(store_kind: str) -> None:
    arena = make_cpu_backed_arena(slots=1, slot_bytes=128)
    stream = make_stream()
    raw_reader = ArenaLeaseReader(arena, stream)
    reader = PackedExpertRangeView(raw_reader, "")
    store = make_nf4_store(reader) if store_kind == "nf4" else make_packed_store(reader)
    materialize = install_fake_materialize(store)
    with patched_cuda_events(), mock.patch.object(store, "materialize_segment", materialize), mock.patch(
        "mirai.core.models.magi2_preview.quantized_experts.nf4_stack_dequant_supported", return_value=True
    ):
        assert torch.is_grad_enabled()
        with scoped_weight_borrow_scope() as scope:
            with store.borrow_segment("W_gate", 0, 1, dtype=torch.float32, device="cuda:0") as borrowed:
                assert borrowed.shape == (1, 2, 2)
                assert raw_reader.borrow_calls == 1
                assert materialize.call_args.kwargs["out"] is borrowed
                assert arena.active_leases == 1
                assert raw_reader.last_lease is not None and raw_reader.last_lease.is_valid()
                assert reader.active_cuda_arena_leases() == 1
            assert arena.active_leases == 0
            assert raw_reader.last_lease is not None and raw_reader.last_lease.released
            assert reader.active_cuda_arena_leases() == 0
            assert scope is not None
            assert scope.total_borrows == 1
            assert scope.peak_active_leases == 1
            assert scope.generation_checks >= 4


def test_expert_store_grad_mode_without_scope_preserves_materialize_path() -> None:
    arena = make_cpu_backed_arena(slots=1, slot_bytes=128)
    reader = ArenaLeaseReader(arena, make_stream())
    store = make_packed_store(reader)
    materialize = install_fake_materialize(store)
    with mock.patch.object(store, "materialize_segment", materialize):
        assert torch.is_grad_enabled()
        with store.borrow_segment("W_gate", 0, 1, dtype=torch.float32, device="cuda:0") as borrowed:
            assert borrowed.shape == (1, 2, 2)
    assert reader.borrow_calls == 0
    assert "out" not in materialize.call_args.kwargs


class _BorrowedFrozenLinear(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, hidden: torch.Tensor, source: torch.Tensor, borrow: Any) -> torch.Tensor:
        ctx.source = source
        ctx.borrow = borrow
        with borrow(source) as weight:
            return hidden @ weight.T

    @staticmethod
    def backward(ctx: Any, grad_output: torch.Tensor):
        if not ctx.needs_input_grad[0]:
            return None, None, None
        with ctx.borrow(ctx.source) as weight:
            return grad_output @ weight, None, None


class ArenaSyntheticBlock(nn.Module):
    def __init__(self, dim: int, rank: int) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.empty(dim, dim), requires_grad=False)
        self.lora_a = nn.Parameter(torch.empty(rank, dim))
        self.lora_b = nn.Parameter(torch.empty(dim, rank))


class ArenaSyntheticModel(nn.Module):
    def __init__(self, *, num_layers: int = 3, dim: int = 8, rank: int = 2) -> None:
        super().__init__()
        self.blocks = nn.ModuleList(ArenaSyntheticBlock(dim, rank) for _ in range(num_layers))
        self.head_weight = nn.Parameter(torch.empty(dim, dim))
        generator = torch.Generator().manual_seed(991)
        with torch.no_grad():
            for parameter in self.parameters():
                parameter.normal_(0.0, 0.05, generator=generator)

    def forward_block(self, layer_idx: int, hidden: torch.Tensor, cond: torch.Tensor, borrow: Any) -> torch.Tensor:
        block = self.blocks[layer_idx]
        base = _BorrowedFrozenLinear.apply(hidden, block.weight, borrow)
        lora = (hidden @ block.lora_a.T) @ block.lora_b.T
        return hidden + 0.125 * torch.tanh(base + lora + cond)

    def epilogue_loss(self, hidden: torch.Tensor, cond: torch.Tensor, batch: dict[str, torch.Tensor], *, grad_accum: int):
        prediction = hidden @ self.head_weight.T + cond
        raw = (prediction - batch["target"].float()).square().mean()
        return SimpleNamespace(loss=raw / grad_accum, loss_pre_accum=raw.detach(), diagnostics={})


class ArenaLayerwiseAdapter:
    def __init__(
        self,
        model: ArenaSyntheticModel,
        arena: FixedCudaArena,
        stream: Any,
        *,
        leak_in_replay: bool = False,
    ) -> None:
        self.model = model
        self.arena = arena
        self.stream = stream
        self.leak_in_replay = leak_in_replay
        self._leaked_contexts = []
        self.release_count = 0

    @contextmanager
    def borrow_weight(self, source: torch.Tensor):
        size = source.numel() * source.element_size()
        with StreamingPackedTensorMapping._borrow_cuda_slot(
            self.arena, self.stream, context="synthetic-layerwise"
        ) as (slot, _lease):
            view = slot[:size].view(source.dtype).view(source.shape)
            view.copy_(source)
            yield view

    def num_layers(self) -> int:
        return len(self.model.blocks)

    def has_trainable_prologue(self) -> bool:
        return False

    def prologue(self, batch: dict[str, Any], *, requires_grad: bool) -> tuple[torch.Tensor, torch.Tensor]:
        _ = requires_grad
        return batch["x"].float(), batch["cond"].float()

    def forward_layer(
        self,
        layer_idx: int,
        hidden: torch.Tensor,
        cond_state: torch.Tensor,
        *,
        record_routing: bool = False,
        replay_routing: RoutingRecord | None = None,
    ) -> tuple[torch.Tensor, RoutingRecord | None]:
        _ = replay_routing
        if self.leak_in_replay and not record_routing and layer_idx == 0:
            leaked = self.borrow_weight(self.model.blocks[layer_idx].weight)
            leaked.__enter__()
            self._leaked_contexts.append(leaked)
            self.leak_in_replay = False
        output = self.model.forward_block(layer_idx, hidden, cond_state, self.borrow_weight)
        if not record_routing:
            return output, None
        return output, RoutingRecord(layer_idx=layer_idx, microbatch_idx=0)

    def epilogue_and_loss(self, hidden_last, cond_state, batch, *, grad_accum: int):
        return self.model.epilogue_loss(hidden_last, cond_state, batch, grad_accum=grad_accum)

    @contextmanager
    def enter_layer_residency(self, layer_idx: int, active_experts: frozenset[int] | None = None) -> Iterator[None]:
        _ = layer_idx, active_experts
        yield

    def prefetch_layer(self, layer_idx: int, active_experts: frozenset[int] | None = None) -> None:
        _ = layer_idx, active_experts

    def release_step_leases(self) -> None:
        while self._leaked_contexts:
            self._leaked_contexts.pop().__exit__(None, None, None)
        self.release_count += 1


def make_arena_batches(count: int, *, dim: int = 8) -> list[dict[str, torch.Tensor]]:
    batches = []
    for index in range(count):
        generator = torch.Generator().manual_seed(300 + index)
        batches.append({
            "x": torch.randn(2, dim, generator=generator),
            "cond": torch.randn(dim, generator=generator),
            "target": torch.randn(2, dim, generator=generator),
        })
    return batches


def run_arena_layerwise(
    model: ArenaSyntheticModel,
    batches: list[dict[str, torch.Tensor]],
    arena: FixedCudaArena,
    stream: Any,
    *,
    scoped: bool,
    leak_in_replay: bool = False,
):
    adapter = ArenaLayerwiseAdapter(model, arena, stream, leak_in_replay=leak_in_replay)
    with patched_cuda_events():
        result = execute_layerwise_microbatches(
            adapter=adapter,
            grad_accum=len(batches),
            build_batch=batches.__getitem__,
            params=[parameter for parameter in model.parameters() if parameter.requires_grad],
            config=LayerwiseMicrobatchConfig(window=len(batches), scoped_weight_borrow=scoped),
        )
    return adapter, result


def assert_gradients_equal(reference: nn.Module, candidate: nn.Module) -> None:
    reference_parameters = dict(reference.named_parameters())
    for name, candidate_parameter in candidate.named_parameters():
        if not candidate_parameter.requires_grad:
            assert candidate_parameter.grad is None
            continue
        reference_parameter = reference_parameters[name]
        assert reference_parameter.grad is not None, name
        assert candidate_parameter.grad is not None, name
        assert torch.equal(reference_parameter.grad, candidate_parameter.grad), name


def test_layerwise_scoped_borrow_gradient_parity_and_diagnostics() -> None:
    torch.manual_seed(71)
    reference = ArenaSyntheticModel()
    candidate = deepcopy(reference)
    batches = make_arena_batches(2)
    arena = make_cpu_backed_arena(slots=2, slot_bytes=512)
    stream = make_stream()

    _, (plain_metrics, plain_non_finite, _) = run_arena_layerwise(
        reference, batches, arena, stream, scoped=False
    )
    _, (scoped_metrics, scoped_non_finite, _) = run_arena_layerwise(
        candidate, batches, arena, stream, scoped=True
    )

    assert not plain_non_finite
    assert not scoped_non_finite
    assert plain_metrics["loss"] == scoped_metrics["loss"]
    assert "scoped_weight_borrows" not in plain_metrics["diagnostics"]
    diagnostics = scoped_metrics["diagnostics"]
    expected_borrows = len(batches) * len(reference.blocks) * 2
    assert diagnostics["scoped_weight_borrows"] == expected_borrows
    assert diagnostics["scoped_weight_generation_checks"] == expected_borrows * 2
    assert diagnostics["scoped_weight_peak_leases"] == 1
    assert_gradients_equal(reference, candidate)


def test_layerwise_scoped_borrow_fails_closed_on_leaked_arena_lease() -> None:
    torch.manual_seed(73)
    model = ArenaSyntheticModel()
    batches = make_arena_batches(1)
    arena = make_cpu_backed_arena(slots=2, slot_bytes=512)
    stream = make_stream()
    with pytest.raises(RuntimeError, match="leaked a scoped weight lease"):
        run_arena_layerwise(model, batches, arena, stream, scoped=True, leak_in_replay=True)
    assert arena.active_leases == 0


def make_pool(pages: int = 8) -> tuple[UnifiedPagedPool, DeviceResidencyPlanner]:
    planner = DeviceResidencyPlanner(pages * 4)
    pool = UnifiedPagedPool(
        planner=planner,
        owner="contract-pages",
        capacity_bytes=pages * 4,
        page_bytes=4,
    )
    return pool, planner


def write_weight(pool: UnifiedPagedPool, key: Any, values: list[int]):
    payload = torch.tensor(values, dtype=torch.uint8)
    handle, created = pool.request(key, payload.numel(), kind=PageKind.WEIGHT)
    assert created
    pool.write_reference(handle, (payload,))
    return handle


def test_paged_pool_generation_mismatch_after_eviction_reuse_and_workspace_resize() -> None:
    pool, _ = make_pool(2)
    stale = write_weight(pool, "stale", [1, 2, 3, 4])
    write_weight(pool, "resident", [5, 6, 7, 8])
    replacement = write_weight(pool, "replacement", [9, 8, 7, 6])
    assert replacement.slot == stale.slot
    assert replacement.generation > stale.generation
    with pytest.raises(PageGenerationMismatchError) as stale_error:
        pool.verify_handle_generation(stale)
    assert isinstance(stale_error.value, ValueError)
    pool.close()

    pool, _ = make_pool(4)
    workspace, created = pool.request("workspace", 4, kind=PageKind.WORKSPACE)
    assert created
    pool.verify_handle_generation(workspace)
    resized = pool.resize_workspace(workspace, 8)
    pool.verify_handle_generation(resized)
    with pytest.raises(PageGenerationMismatchError):
        pool.verify_handle_generation(workspace)
    pool.close()


def test_paged_pool_borrow_weight_lease_checks_generation_and_releases_on_exception() -> None:
    pool, _ = make_pool()
    handle = write_weight(pool, "weight", [1, 2, 3, 4])
    with mock.patch.object(pool, "verify_handle_generation", wraps=pool.verify_handle_generation) as verify:
        with pytest.raises(SentinelStepError, match="borrow body failed"):
            with pool.borrow_weight_lease(handle):
                assert pool.snapshot()["reader_leases"] == 1
                raise SentinelStepError("borrow body failed")
    assert verify.call_count == 2
    assert pool.snapshot()["reader_leases"] == 0
    with pool.borrow_weight_lease(handle):
        assert pool.snapshot()["reader_leases"] == 1
    assert pool.snapshot()["reader_leases"] == 0
    pool.invalidate(handle)
    pool.close()


@pytest.mark.parametrize("failure", ["cpu_factory", "cuda_factory", "cuda_record"])
@pytest.mark.parametrize("fail_body", [False, True])
def test_release_fence_failure_unpins_reader_and_preserves_body_exception(failure: str, fail_body: bool) -> None:
    pool, _ = make_pool()
    handle = write_weight(pool, "weight", [1, 2, 3, 4])

    def synchronize() -> None:
        assert pool.snapshot()["reader_leases"] == 1

    stream = make_stream() if failure.startswith("cuda") else None
    if stream is not None:
        pool.device = stream.device
        stream.synchronize.side_effect = synchronize
    fence_error = RuntimeError("completion fence failed")
    release_fence = None if failure == "cuda_record" else mock.Mock(side_effect=fence_error)
    body_error = SentinelStepError("borrow body failed")
    expected_error = body_error if fail_body else fence_error

    with mock.patch("torch.cuda.Event") as event, pytest.raises(type(expected_error)) as raised:
        event.return_value.record.side_effect = fence_error
        with pool.borrow_weight_lease(handle, stream=stream, release_fence=release_fence):
            assert pool.snapshot()["reader_leases"] == 1
            if fail_body:
                raise body_error
    assert raised.value is expected_error
    if stream is not None:
        stream.synchronize.assert_called_once_with()
    if failure == "cuda_record":
        event.return_value.record.assert_called_once_with(stream)
    assert pool.snapshot()["reader_leases"] == 0
    pool.invalidate(handle)
    pool.close()


def test_failed_cuda_stream_drain_quarantines_reader() -> None:
    pool, _ = make_pool()
    handle = write_weight(pool, "weight", [1, 2, 3, 4])
    stream = make_stream()
    pool.device = stream.device
    stream.synchronize.side_effect = RuntimeError("stream synchronization failed")
    release_fence = mock.Mock(side_effect=RuntimeError("completion fence failed"))
    with pytest.raises(SentinelStepError, match="body failed"):
        with pool.borrow_weight_lease(handle, stream=stream, release_fence=release_fence):
            raise SentinelStepError("body failed")
    assert pool.snapshot()["reader_leases"] == 1
    with pytest.raises(RuntimeError, match="not ready"):
        pool.acquire_ordered(handle, stream=stream)
    with pytest.raises(RuntimeError, match="outstanding"):
        pool.close()


def populate_step_pages(pool: UnifiedPagedPool, token: int) -> None:
    weight_handle, _ = pool.request(("step-weight", token), 4, kind=PageKind.WEIGHT)
    pool.write_reference(weight_handle, (torch.tensor([1, 2, 3, 4], dtype=torch.uint8),))
    with pool.borrow_weight_lease(weight_handle):
        pass
    workspace, _ = pool.request(("step-workspace", token), 4, kind=PageKind.WORKSPACE)
    writer = pool.acquire_workspace(workspace)
    writer.release()


def test_paged_pool_step_scope_cleans_normal_step_and_fails_closed_on_leak() -> None:
    pool, _ = make_pool(4)
    with pool.step_scope():
        populate_step_pages(pool, 0)
        assert pool.allocated_pages == 2
    assert pool.allocated_pages == 0
    assert pool.snapshot()["reader_leases"] == 0

    leaked = []
    with pytest.raises(RuntimeError, match="leaked state"):
        with pool.step_scope():
            handle = write_weight(pool, "leaked", [1, 2, 3, 4])
            leaked.append((handle, pool.acquire(handle)))
    handle, lease = leaked[0]
    lease.release()
    pool.invalidate(handle)
    assert pool.allocated_pages == 0
    pool.close()


class PendingFence:
    def __init__(self) -> None:
        self.done = False

    def query(self) -> bool:
        return self.done

    def synchronize(self) -> None:
        self.done = True


def test_paged_pool_step_scope_drains_pending_fences() -> None:
    pool, _ = make_pool(4)
    read_fence, write_fence, transfer_fence = (PendingFence() for _ in range(3))
    with pool.step_scope():
        handle = write_weight(pool, "weight", [1, 2, 3, 4])
        with pool.borrow_weight_lease(handle, release_fence=lambda: read_fence):
            pass
        workspace, _ = pool.request("workspace", 4, kind=PageKind.WORKSPACE)
        pool.acquire_workspace(workspace).release(write_fence)
        transfer, _ = pool.request("transfer", 4, kind=PageKind.WEIGHT)
        pool.begin_transfer(transfer, source=b"data")
        pool.finish_transfer(transfer, transfer_fence, source=b"data")
        assert pool.allocated_pages == 3
    assert all(fence.done for fence in (read_fence, write_fence, transfer_fence))
    assert pool.allocated_pages == 0
    with pool.step_scope():
        populate_step_pages(pool, 2)
    assert pool.allocated_pages == 0
    pool.close()


def test_paged_pool_step_scope_drains_retired_pages_and_reuse_fences() -> None:
    pool, _ = make_pool(2)
    stream = make_stream()
    pool.device = stream.device
    old_transfer, old_reader, new_transfer = (PendingFence() for _ in range(3))
    with pool.step_scope():
        old, _ = pool.request("old", 8, kind=PageKind.WEIGHT)
        pool.begin_transfer(old, source=b"old-data")
        pool.finish_transfer(old, old_transfer, source=b"old-data")
        pool.acquire_ordered(old, stream=stream).release(old_reader)
        new, _ = pool.request_ordered_weight("new", 4, stream=stream)
        pool.begin_transfer(new, source=b"data", stream=stream)
        pool.finish_transfer(new, new_transfer, source=b"data")
        assert pool.snapshot()["retired_pages"] == 1
        assert pool.snapshot()["retired_transfers"] == 1
    assert all(fence.done for fence in (old_transfer, old_reader, new_transfer))
    assert pool.allocated_pages == 0
    pool.close()


def test_paged_pool_step_scope_reaps_completed_failed_transfer_on_entry() -> None:
    pool, _ = make_pool()
    handle, _ = pool.request("failed-transfer", 4, kind=PageKind.WEIGHT)
    pool.begin_transfer(handle, source=b"data")
    fence = PendingFence()
    pool.fail_transfer(handle, fence)
    assert pool.allocated_pages == 1
    fence.synchronize()
    with pool.step_scope():
        assert pool.allocated_pages == 0
    pool.close()


def test_paged_pool_step_scope_exception_propagates_unmasked_and_cleans() -> None:
    pool, _ = make_pool(4)
    with pytest.raises(SentinelStepError, match="step body failed") as raised:
        with pool.step_scope():
            populate_step_pages(pool, 1)
            assert pool.allocated_pages == 2
            raise SentinelStepError("step body failed")
    assert isinstance(raised.value, SentinelStepError)
    assert not isinstance(raised.value, RuntimeError) or str(raised.value) == "step body failed"
    assert pool.allocated_pages == 0
    pool.close()


_step_key = itertools.count()


def allocate_training_step_pages(manager: TrainingPagedPoolManager) -> None:
    populate_step_pages(manager.pool, next(_step_key))
    assert manager.allocated_pages > 0


def make_pool_training_config(schedule: str) -> TrainingConfig:
    training: dict[str, Any] = {"gradient_accumulation": 1}
    if schedule == "layerwise":
        training["grad_accum_schedule"] = "layerwise"
    return TrainingConfig.from_dict({
        "training": training,
        "memory": {
            "unified_paged_vram_pool": True,
            "unified_paged_vram_pool_training": True,
            "unified_paged_vram_pool_gib": 1.0,
        },
    })


def test_trainer_training_pool_respects_shared_residency_ceiling() -> None:
    from mirai.core.training.trainer import Trainer

    planner = DeviceResidencyPlanner(16 * 1024**2)
    planner.reserve_new("model", 4096)
    pipeline = SimpleNamespace(get_device_residency_planner=lambda: planner)
    trainer = SimpleNamespace(config=make_pool_training_config("sequential"), pipeline=pipeline)
    with mock.patch("torch.empty") as allocate, pytest.raises(MemoryError, match="configured ceiling"):
        Trainer._initialize_training_paged_pool(trainer)
    allocate.assert_not_called()
    assert planner.snapshot()["reservations"] == {"model": 4096}
    assert not hasattr(pipeline, "_training_paged_pool")


class PoolSequentialTrainer:
    def __init__(self, config: TrainingConfig, manager: TrainingPagedPoolManager, *, fail: bool) -> None:
        self.config = config
        self._training_paged_pool = manager
        self.pipeline = SimpleNamespace()
        self.parameter = nn.Parameter(torch.ones(2))
        self.fail = fail

    def compute_loss_result(self, batch: dict[str, torch.Tensor]) -> TrainingLossResult:
        allocate_training_step_pages(self._training_paged_pool)
        if self.fail:
            raise SentinelStepError("sequential step failed")
        loss = (batch["x"] * self.parameter).sum()
        return TrainingLossResult(
            loss=loss,
            loss_pre_accum=loss.detach(),
            per_sample_loss=[],
            per_sample_loss_normalized=[],
            loss_weights=[],
            weighted_loss=[],
            timesteps=[],
            diagnostics={},
        )


class TinyPoolLayerwiseModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.tensor([[0.25, -0.5], [0.75, 0.5]]))


class TinyPoolLayerwiseAdapter:
    def __init__(self, model: TinyPoolLayerwiseModel, manager: TrainingPagedPoolManager, *, fail: bool) -> None:
        self.model = model
        self.manager = manager
        self.fail = fail

    def num_layers(self) -> int:
        return 1

    def has_trainable_prologue(self) -> bool:
        return False

    def prologue(self, batch: dict[str, torch.Tensor], *, requires_grad: bool):
        _ = requires_grad
        return batch["x"].float(), None

    def forward_layer(self, layer_idx: int, hidden: torch.Tensor, cond_state: Any, *, record_routing=False, replay_routing=None):
        _ = layer_idx, cond_state, replay_routing
        allocate_training_step_pages(self.manager)
        output = hidden @ self.model.weight.T
        if not record_routing:
            return output, None
        return output, RoutingRecord(layer_idx=0, microbatch_idx=0)

    def epilogue_and_loss(self, hidden_last: torch.Tensor, cond_state: Any, batch: dict[str, torch.Tensor], *, grad_accum: int):
        _ = cond_state
        if self.fail:
            raise SentinelStepError("layerwise step failed")
        raw = (hidden_last - batch["target"].float()).square().mean()
        return SimpleNamespace(loss=raw / grad_accum, loss_pre_accum=raw.detach(), diagnostics={})

    @contextmanager
    def enter_layer_residency(self, layer_idx: int, active_experts=None):
        _ = layer_idx, active_experts
        yield

    def prefetch_layer(self, layer_idx: int, active_experts=None) -> None:
        _ = layer_idx, active_experts

    def release_step_leases(self) -> None:
        pass


@pytest.mark.parametrize("schedule", ["sequential", "layerwise"])
@pytest.mark.parametrize("fail_step", [False, True])
def test_training_pool_manager_accumulate_gradients_step_lifetime(schedule: str, fail_step: bool) -> None:
    manager = TrainingPagedPoolManager(128, page_bytes=4, device="cpu")
    config = make_pool_training_config(schedule)
    batch = {"x": torch.ones(2, 2), "target": torch.zeros(2, 2)}

    if schedule == "sequential":
        trainer = PoolSequentialTrainer(config, manager, fail=fail_step)
        params = [trainer.parameter]
    else:
        model = TinyPoolLayerwiseModel()
        adapter = TinyPoolLayerwiseAdapter(model, manager, fail=fail_step)
        pipeline = SimpleNamespace(build_layerwise_microbatch_adapter=lambda _trainer: adapter)
        trainer = SimpleNamespace(config=config, pipeline=pipeline, _training_paged_pool=manager)
        params = [model.weight]

    if fail_step:
        with pytest.raises(SentinelStepError, match="step failed"):
            accumulate_training_gradients(
                trainer=trainer,
                grad_accum=1,
                build_batch=lambda _index: batch,
                params=params,
                gradient_cpu_offload=False,
            )
    else:
        result = accumulate_training_gradients(
            trainer=trainer,
            grad_accum=1,
            build_batch=lambda _index: batch,
            params=params,
            gradient_cpu_offload=False,
        )
        assert not result.non_finite_loss
    assert manager.allocated_pages == 0
    snapshot = manager.snapshot()
    assert snapshot["reader_leases"] == 0
    assert snapshot["writer_leases"] == 0
    manager.close()
