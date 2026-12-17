"""Block swap scheduling helpers."""

from __future__ import annotations

from collections import deque
from contextlib import AbstractContextManager, contextmanager
from dataclasses import dataclass
from pathlib import Path
from time import monotonic
from typing import Any, Iterator, Mapping, Sequence

from mirai.core.training.residency.tensor_residency import ImmutableModuleResidency, PinnedHostStagingPool
from mirai.core.training.residency.h2d_ring_residency import FlatRingResidencyPool
from mirai.core.training.residency.memory_safety import assert_system_memory_headroom
from mirai.core.training.residency.memory_safety import current_memory_safety_policy
from mirai.core.training.residency.residency_plan import ResidencyPlan, build_residency_plan

try:
    import torch
except ModuleNotFoundError:  # pragma: no cover
    torch = None  # type: ignore[assignment]


@dataclass
class BlockSwapEvent:
    kind: str
    block_idx: int


@dataclass(frozen=True)
class RoutedSwapRegion:
    weights: Any
    entrypoint: Any


class _ModuleSubsetProxy:
    """Expose a block's submodules excluding a routed sub-region."""

    def __init__(self, parent: Any, *, exclude: Any) -> None:
        self._parent = parent
        excluded = set(exclude.modules())
        self._owners = tuple(
            owner for owner in parent.modules() if owner not in excluded
        )

    def modules(self) -> Iterator[Any]:
        return iter(self._owners)


def bounded_pin_budget_bytes(
    available: int, floor_bytes: int, cap_bytes: int | None
) -> int:
    """Host-pin budget = ``min(available - floor, cap)``, never negative.

    ``available`` is free host RAM; ``floor_bytes`` is the system-memory guard
    that must stay unpinned; ``cap_bytes`` is the absolute pinned-host ceiling.
    ``None`` permits the full available headroom.
    """

    headroom = max(0, int(available) - int(floor_bytes))
    if cap_bytes is None:
        return headroom
    return min(headroom, max(0, int(cap_bytes)))


class BlockSwapManager:
    def __init__(
        self,
        *,
        total_blocks: int,
        blocks_to_swap: int,
        mode: str = "sync",
        block_swap_backward: bool = True,
        block_residency_planner: str = "uniform",
        block_swap_prefetch_depth: int = 1,
        block_residency_priority: str = "index",
        block_swap_transfer_strategy: str = "per_tensor",
        block_scores: Mapping[int, float] | Sequence[float] | None = None,
        disk_offload_dir: str | None = None,
        stream_disk_direct_shards: bool = False,
    ):
        self.total_blocks = max(0, int(total_blocks))
        self.blocks_to_swap = max(0, min(int(blocks_to_swap), self.total_blocks))
        self.mode = mode.strip().lower()
        if self.mode not in {"sync", "async"}:
            raise ValueError(f"Unsupported block swap mode '{mode}'.")
        self.block_swap_backward = bool(block_swap_backward)
        self._planner = str(block_residency_planner)
        self._priority = str(block_residency_priority)
        self._prefetch_depth = int(block_swap_prefetch_depth)
        self._block_scores = block_scores
        self._transfer_strategy = str(block_swap_transfer_strategy).strip().lower()
        self._stream_disk_direct_shards = bool(stream_disk_direct_shards)
        self._disk_offload_dir = (
            Path(disk_offload_dir) if str(disk_offload_dir or "").strip() else None
        )
        if self._transfer_strategy not in {
            "per_tensor",
            "flat_ring",
            "pinned_staging",
            "routed_experts",
            "split_block",
        }:
            raise ValueError(
                "block_swap_transfer_strategy must be one of: per_tensor, flat_ring, pinned_staging, routed_experts, split_block."
            )
        if self._transfer_strategy in {"routed_experts", "split_block"} and (
            self.mode != "async"
            or self._disk_offload_dir is not None
            or self._stream_disk_direct_shards
        ):
            raise ValueError(f"{self._transfer_strategy} requires asynchronous RAM-backed block swap.")
        if self._transfer_strategy == "pinned_staging" and (
            self.mode != "async" or self._disk_offload_dir is not None
        ):
            raise ValueError(
                "pinned_staging requires asynchronous RAM-backed or direct-shard block swap."
            )
        self._plan = self._build_plan()
        # ``gpu_blocks`` is the count of blocks that remain resident; the plan
        # owns their concrete indices.
        self.gpu_blocks = len(self._plan.resident_blocks)
        self.events: list[BlockSwapEvent] = []
        self._prefetch_q: deque[int] = deque()
        self._held_layers: set[int] = set()
        self._units: dict[int, ImmutableModuleResidency] = {}
        self._prelude_units: dict[int, ImmutableModuleResidency] = {}
        self._device: Any | None = None
        self._transfer_stream: Any | None = None
        self._prefetch_events: dict[int, Any] = {}
        self._prelude_prefetch_events: dict[int, Any] = {}
        self._backward_hooks: list[Any] = []
        self._routed_entry_hooks: list[Any] = []
        self._backward_active = False
        self._flat_ring: FlatRingResidencyPool | None = None
        self._host_staging_pool: PinnedHostStagingPool | None = None
        self._routed_companion_bytes = 0
        self._routed_retirement_events: list[Any] = []
        self._memory_check_policy = None
        self._last_memory_check = float("-inf")

    def _check_memory_headroom(self, context: str, *, force: bool = False) -> None:
        policy = current_memory_safety_policy()
        interval = policy.block_swap_memory_check_interval_seconds
        if interval == 0.0:
            assert_system_memory_headroom(context=context)
            return
        now = monotonic()
        if force or policy is not self._memory_check_policy or now - self._last_memory_check >= interval:
            assert_system_memory_headroom(context=context)
            self._memory_check_policy = policy
            self._last_memory_check = now

    def _build_plan(self) -> ResidencyPlan:
        return build_residency_plan(
            total_blocks=self.total_blocks,
            blocks_to_swap=self.blocks_to_swap,
            planner=self._planner,
            prefetch_depth=self._prefetch_depth,
            priority=self._priority,
            block_scores=self._block_scores,
        )

    @property
    def plan(self) -> ResidencyPlan:
        return self._plan

    @property
    def uses_routed_experts(self) -> bool:
        return self._transfer_strategy == "routed_experts"

    @property
    def uses_split_block(self) -> bool:
        return self._transfer_strategy == "split_block"

    @property
    def uses_intra_block_split(self) -> bool:
        return self._transfer_strategy in {"routed_experts", "split_block"}

    def set_block_scores(
        self, block_scores: Mapping[int, float] | Sequence[float] | None
    ) -> None:
        """Provide hot-block scores and re-plan residency (call before bind)."""
        self._block_scores = block_scores
        self._plan = self._build_plan()
        self.gpu_blocks = len(self._plan.resident_blocks)

    def _is_resident(self, idx: int) -> bool:
        return idx in self._plan.resident_set

    def _host_pin_budget_bytes(self) -> int | None:
        if torch is None or self._device is None or self._device.type != "cuda":
            return 0
        policy = current_memory_safety_policy()
        cap_gib = float(policy.max_pinned_host_gib)
        cap_bytes = int(cap_gib * (1024**3)) if cap_gib > 0.0 else None
        try:
            import psutil
        except ImportError:
            # Without a free-memory reading, retain the configured absolute cap.
            # ``None`` would represent an unbounded pinning budget.
            return cap_bytes if cap_bytes is not None else 0
        available = int(psutil.virtual_memory().available)
        floor = int(policy.minimum_system_memory_gib * (1024**3))
        return bounded_pin_budget_bytes(available, floor, cap_bytes)

    def bind(
        self, units: list[tuple[int, Any]], *, device: Any,
        routed_units: Mapping[int, RoutedSwapRegion] | None = None,
    ) -> None:
        if self.uses_intra_block_split:
            if torch.device(device).type != "cuda":
                raise ValueError(f"{self._transfer_strategy} block swap requires CUDA.")
            companion_bytes = self._routed_companions(units, routed_units)
        else:
            companion_bytes = 0
        if current_memory_safety_policy().block_swap_memory_check_interval_seconds:
            self._check_memory_headroom("block swap bind", force=True)
        if (
            self._device is not None
            or self._units
            or self._prelude_units
            or self._flat_ring is not None
        ):
            self.release_device()
        self._routed_companion_bytes = companion_bytes if self.uses_routed_experts else 0
        parent_units = [(int(index), module) for index, module in units]
        if self.uses_routed_experts and routed_units is not None:
            units = [(index, region.weights) for index, region in routed_units.items()]
        for handle in self._backward_hooks:
            handle.remove()
        self._backward_hooks.clear()
        # Rebinding re-establishes device state from scratch; records from a
        # previous binding describe transfers into tensors this call replaces.
        self._prefetch_q.clear()
        self._prefetch_events.clear()
        self._prelude_prefetch_events.clear()
        self._device = torch.device(device) if torch is not None else device
        self._transfer_stream = (
            torch.cuda.Stream(device=self._device)
            if torch is not None and self._device.type == "cuda" and self.mode == "async"
            else None
        )
        staging = self._transfer_strategy == "pinned_staging"
        direct_flat_staging = (
            self._transfer_strategy == "flat_ring"
            and self._stream_disk_direct_shards
            and self.mode == "async"
        )
        if (staging or direct_flat_staging) and self._transfer_stream is None:
            raise ValueError(f"{self._transfer_strategy} block swap requires a CUDA device.")
        if staging and not self._stream_disk_direct_shards:
            for _idx, module in units:
                _enforce_module_pin_budget(module, 0)
        remaining = self._host_pin_budget_bytes()
        if staging or direct_flat_staging:
            largest = max((
                _immutable_module_bytes(module)
                for idx, module in units if not self._is_resident(int(idx))
            ), default=0)
            if largest:
                budget = min(3 * 1024**3, 3 * largest)
                if remaining is not None:
                    budget = min(budget, remaining)
                if budget < 3:
                    raise RuntimeError("Pinned host budget is too small for the block staging pool.")
                self._host_staging_pool = PinnedHostStagingPool(budget)
        self._units = {}
        self._prelude_units = {}
        if self.uses_split_block:
            assert routed_units is not None
            for idx, parent in parent_units:
                resident = self._is_resident(idx)
                region = routed_units.get(idx)
                prelude_module = (
                    _ModuleSubsetProxy(parent, exclude=region.weights)
                    if region is not None
                    else parent
                )
                prelude_budget = 0 if resident else remaining
                _enforce_module_pin_budget(prelude_module, prelude_budget)
                prelude_unit = ImmutableModuleResidency(
                    prelude_module,
                    pin_budget_bytes=prelude_budget,
                )
                if remaining is not None and not resident:
                    remaining = max(0, remaining - prelude_unit.pinned_bytes)
                self._prelude_units[idx] = prelude_unit
                if region is not None:
                    routed_budget = 0 if resident else remaining
                    _enforce_module_pin_budget(region.weights, routed_budget)
                    routed_unit = ImmutableModuleResidency(
                        region.weights,
                        pin_budget_bytes=routed_budget,
                    )
                    if remaining is not None and not resident:
                        remaining = max(0, remaining - routed_unit.pinned_bytes)
                    self._units[idx] = routed_unit
            for idx, parent in parent_units:
                prelude_unit = self._prelude_units[idx]
                routed_unit = self._units.get(idx)
                if self._is_resident(idx):
                    prelude_unit.load(self._device)
                    if routed_unit is not None:
                        routed_unit.load(self._device)
                    continue
                prelude_unit.offload()
                if routed_unit is not None:
                    routed_unit.offload()
                    entry_module = routed_units[idx].entrypoint

                    def offload_routed_after_backward(
                        _module: Any,
                        _grad_input: Any,
                        _grad_output: Any,
                        *,
                        block_index: int = idx,
                    ) -> None:
                        self._backward_active = True
                        if (
                            block_index in self._held_layers
                            or block_index in self._plan.backward_pin_set
                        ):
                            return
                        managed = self._units.get(block_index)
                        if managed is not None and managed.device != "cpu":
                            if self._device.type == "cuda" and hasattr(managed, "mark_consumed"):
                                managed.mark_consumed(torch.cuda.current_stream(self._device))
                            self._offload_unit(block_index, managed)
                            self.events.append(
                                BlockSwapEvent(kind="backward_swap_out", block_idx=block_index)
                            )

                    self._backward_hooks.append(
                        entry_module.register_full_backward_hook(offload_routed_after_backward)
                    )
                    self._routed_entry_hooks.append(
                        entry_module.register_forward_pre_hook(
                            lambda _module, _args, i=idx: (
                                self._on_routed_entry(i)
                                if i not in self._held_layers
                                else None
                            )
                        )
                    )

                def offload_prelude_after_backward(
                    _module: Any,
                    _grad_input: Any,
                    _grad_output: Any,
                    *,
                    block_index: int = idx,
                ) -> None:
                    self._backward_active = True
                    if (
                        block_index in self._held_layers
                        or block_index in self._plan.backward_pin_set
                    ):
                        return
                    managed_routed = self._units.get(block_index)
                    if managed_routed is not None and managed_routed.device != "cpu":
                        if self._device.type == "cuda" and hasattr(managed_routed, "mark_consumed"):
                            managed_routed.mark_consumed(torch.cuda.current_stream(self._device))
                        self._offload_unit(block_index, managed_routed)
                    managed_prelude = self._prelude_units.get(block_index)
                    if managed_prelude is not None and managed_prelude.device != "cpu":
                        if self._device.type == "cuda" and hasattr(managed_prelude, "mark_consumed"):
                            managed_prelude.mark_consumed(torch.cuda.current_stream(self._device))
                        self._offload_prelude_unit(block_index, managed_prelude)
                        self.events.append(
                            BlockSwapEvent(kind="prelude_backward_swap_out", block_idx=block_index)
                        )

                self._backward_hooks.append(
                    parent.register_full_backward_hook(offload_prelude_after_backward)
                )
            return
        swap_modules: list[tuple[int, Any]] = []
        for index, module in units:
            idx = int(index)
            resident = self._is_resident(idx)
            direct_mmap = self._stream_disk_direct_shards and not resident
            if resident or self._transfer_strategy != "flat_ring":
                unit_budget = 0 if resident or staging or direct_mmap else remaining
                if not direct_mmap:
                    _enforce_module_pin_budget(module, unit_budget)
                disk_path = (
                    self._disk_offload_dir / f"block_{idx:04d}.safetensors"
                    if self._disk_offload_dir is not None and not resident and not direct_mmap
                    else None
                )
                unit = ImmutableModuleResidency(
                    module,
                    pin_budget_bytes=unit_budget,
                    disk_path=disk_path,
                    direct_mmap=direct_mmap,
                    staging_pool=None if resident else self._host_staging_pool,
                )
                if remaining is not None and not resident:
                    remaining = max(0, remaining - unit.pinned_bytes)
                self._units[idx] = unit
            else:
                swap_modules.append((idx, module))
        self._flat_ring = None
        if swap_modules:
            if self._device.type != "cuda":
                raise ValueError("flat_ring block swap requires a CUDA device.")
            self._flat_ring = FlatRingResidencyPool(
                [module for _, module in swap_modules],
                ring_size=self._prefetch_depth + 1,
                pin_budget_bytes=0 if self._stream_disk_direct_shards else remaining,
                direct_mmap=self._stream_disk_direct_shards,
                staging_pool=self._host_staging_pool,
            )
            for (idx, _), unit in zip(
                swap_modules, self._flat_ring.units, strict=True
            ):
                self._units[idx] = unit
        for index, unit in self._units.items():
            if self._is_resident(index):
                unit.load(self._device)
            else:
                unit.offload()
                module = (
                    routed_units[index].entrypoint
                    if self.uses_routed_experts and routed_units is not None else unit.module
                )

                def offload_after_backward(
                    _module: Any,
                    _grad_input: Any,
                    _grad_output: Any,
                    *,
                    block_index: int = index,
                ) -> None:
                    self._backward_active = True
                    if block_index in self._held_layers:
                        return
                    # Head swap blocks are needed first in the NEXT forward; keep
                    # them resident across the bwd->fwd (step) turn instead of
                    # evicting and immediately re-fetching.
                    if block_index in self._plan.backward_pin_set:
                        return
                    managed = self._units.get(block_index)
                    if managed is not None and managed.device != "cpu":
                        if self._device.type == "cuda" and hasattr(managed, "mark_consumed"):
                            managed.mark_consumed(torch.cuda.current_stream(self._device))
                        self._offload_unit(block_index, managed)
                        self.events.append(
                            BlockSwapEvent(kind="backward_swap_out", block_idx=block_index)
                        )

                self._backward_hooks.append(
                    module.register_full_backward_hook(offload_after_backward)
                )
                if self.uses_routed_experts:
                    self._routed_entry_hooks.append(module.register_forward_pre_hook(
                        lambda _module, _args, idx=index: self._wait_for_block(idx) if idx not in self._held_layers else None
                    ))

    def reset_step(self) -> None:
        self.finish_backward()
        self.events.clear()

    def finish_backward(self) -> None:
        for index, unit in self._units.items():
            if self._is_resident(index):
                continue
            # Head pins stay resident across the step turn for the next forward.
            if index in self._plan.backward_pin_set:
                continue
            self._offload_unit(index, unit)
        for index, prelude in self._prelude_units.items():
            if self._is_resident(index):
                continue
            if index in self._plan.backward_pin_set:
                continue
            self._offload_prelude_unit(index, prelude)
        self._prefetch_q.clear()
        # A pinned block that is still resident may carry an unconsumed
        # transfer; its event is the only thing that will order the next
        # forward behind that transfer, so it survives the phase turn.
        self._backward_active = False

    def release_device(self) -> None:
        """End the current binding and release all device-side residency state.

        This is stronger than ``finish_backward``: phase pins and permanently
        resident blocks are useful across training steps, but must not survive
        a model-stage transition.  The manager's immutable configuration and
        residency plan remain intact so a later ``bind`` can restore the stage.
        """

        self._held_layers.clear()
        device = self._device
        if (
            torch is not None
            and device is not None
            and getattr(device, "type", None) == "cuda"
            and torch.cuda.is_available()
        ):
            # Both the consumer and transfer streams may still reference a
            # streamed tensor.  Stage transitions are rare, so a device-wide
            # barrier is preferable to retaining allocator-owned references.
            torch.cuda.synchronize(device)
        for handle in self._backward_hooks:
            handle.remove()
        self._backward_hooks.clear()
        for handle in self._routed_entry_hooks:
            handle.remove()
        self._routed_entry_hooks.clear()
        for unit in self._units.values():
            unit.offload()
        for prelude in self._prelude_units.values():
            prelude.offload()
        if self._flat_ring is not None:
            self._flat_ring.release_device()
        if self._host_staging_pool is not None:
            self._host_staging_pool.close()
        self._prefetch_q.clear()
        self._prefetch_events.clear()
        self._prelude_prefetch_events.clear()
        self._units.clear()
        self._prelude_units.clear()
        self._flat_ring = None
        self._host_staging_pool = None
        self._routed_companion_bytes = 0
        self._routed_retirement_events.clear()
        self._transfer_stream = None
        self._device = None
        self._backward_active = False
        self.events.clear()

    def _discard_prefetch_event(self, idx: int) -> None:
        """Drop the in-flight H2D record for a block that is leaving the device.

        A pending event is only evidence that a transfer was *issued*; it stops
        being evidence of residency the moment the block is offloaded. Offload
        can precede the block's forward: a module whose inputs do not require
        gradients has its full backward hook invoked as soon as gradients with
        respect to its outputs exist, which is before its checkpointed forward
        is recomputed. Retaining the event would let the next ``before_block``
        accept it as proof of residency for host-side weights.
        """

        self._prefetch_events.pop(idx, None)

    def _offload_unit(self, idx: int, unit: Any) -> None:
        if self.uses_intra_block_split and unit.device != "cpu":
            # Dropping the last reference only makes a transfer allocation
            # reusable after its consumer stream finishes reading it.
            stream = torch.cuda.current_stream(self._device)
            pending = self._prefetch_events.get(idx)
            if pending is not None:
                stream.wait_event(pending)
            retired = torch.cuda.Event()
            retired.record(stream)
            self._routed_retirement_events.append(retired)
        self._discard_prefetch_event(idx)
        unit.offload()

    def _offload_prelude_unit(self, idx: int, unit: Any) -> None:
        if (
            self.uses_split_block
            and unit.device != "cpu"
            and torch is not None
            and self._device is not None
            and self._device.type == "cuda"
        ):
            stream = torch.cuda.current_stream(self._device)
            pending = self._prelude_prefetch_events.get(idx)
            if pending is not None:
                stream.wait_event(pending)
            retired = torch.cuda.Event()
            retired.record(stream)
            self._routed_retirement_events.append(retired)
        self._prelude_prefetch_events.pop(idx, None)
        unit.offload()

    def _finish_routed_retirements(self) -> None:
        for retired in self._routed_retirement_events:
            retired.synchronize()
        self._routed_retirement_events.clear()

    def _prefetch_prelude(self, nxt: int) -> None:
        if not (0 <= nxt < self.total_blocks) or self._is_resident(nxt):
            return
        if nxt in self._prelude_prefetch_events:
            return
        next_prelude = self._prelude_units.get(nxt)
        if next_prelude is not None and next_prelude.device == "cpu":
            self._finish_routed_retirements()
            self.events.append(BlockSwapEvent(kind="prelude_prefetch", block_idx=nxt))
            event = next_prelude.load(self._device, stream=self._transfer_stream)
            if event is not None:
                self._prelude_prefetch_events[nxt] = event

    def _wait_for_prelude(self, idx: int) -> None:
        prelude = self._prelude_units.get(idx)
        if prelude is not None:
            event = self._prelude_prefetch_events.pop(idx, None)
            if event is not None and torch is not None and self._device.type == "cuda":
                current = torch.cuda.current_stream(self._device)
                current.wait_event(event)
                if prelude.device != "cpu":
                    prelude.record_stream(current)
            if prelude.device == "cpu":
                self._finish_routed_retirements()
                prelude.load(self._device)
        self.events.append(BlockSwapEvent(kind="prelude_swap_in", block_idx=idx))

    def _on_routed_entry(self, idx: int) -> None:
        self._wait_for_block(idx)
        if self.uses_split_block:
            step = -1 if self._backward_active else 1
            self._prefetch_prelude(idx + step)

    def _prefetch_one(self, nxt: int) -> None:
        if not (0 <= nxt < self.total_blocks) or self._is_resident(nxt):
            return
        if nxt in self._prefetch_events:
            return
        self._prefetch_q.append(nxt)
        self.events.append(BlockSwapEvent(kind="prefetch", block_idx=nxt))
        next_unit = self._units.get(nxt)
        if next_unit is not None and next_unit.device == "cpu":
            self._finish_routed_retirements()
            event = next_unit.load(self._device, stream=self._transfer_stream)
            if event is not None:
                self._prefetch_events[nxt] = event

    def hold_layer_residency(self, block_idx: int) -> AbstractContextManager[None]:
        return self._hold_layer_residency(int(block_idx))

    @contextmanager
    def _hold_layer_residency(self, idx: int) -> Iterator[None]:
        if idx in self._held_layers:
            yield
            return
        self.before_block(idx)
        self._held_layers.add(idx)
        try:
            if (
                self.uses_intra_block_split
                and not self._is_resident(idx)
                and idx in self._units
            ):
                self._wait_for_block(idx)
            yield
        finally:
            self._held_layers.discard(idx)
            self.after_block(idx)

    def prefetch_block(self, block_idx: int) -> None:
        if self.mode == "async" and not self.uses_intra_block_split:
            self._prefetch_one(int(block_idx))

    def _retire_abandoned_preludes(self, *, keep_idx: int) -> None:
        if not (self.uses_split_block and self.block_swap_backward):
            return
        pinned = (
            self._plan.backward_pin_set
            if self._backward_active
            else self._plan.forward_pin_set
        )
        for other, prelude in self._prelude_units.items():
            if (
                other == keep_idx
                or self._is_resident(other)
                or other in self._held_layers
                or other in pinned
            ):
                continue
            if other in self._prelude_prefetch_events or prelude.device != "cpu":
                self._offload_prelude_unit(other, prelude)
                self.events.append(
                    BlockSwapEvent(kind="prelude_prefetch_retired", block_idx=other)
                )

    def before_block(self, block_idx: int) -> None:
        idx = int(block_idx)
        if idx in self._held_layers:
            return
        self._check_memory_headroom(f"block {idx} swap-in")
        if idx < 0 or idx >= self.total_blocks:
            raise IndexError(idx)
        if self.uses_split_block:
            self._retire_abandoned_preludes(keep_idx=idx)
        if self._is_resident(idx):
            return
        if self.uses_split_block:
            self._wait_for_prelude(idx)
            unit = self._units.get(idx)
            if unit is not None and unit.device == "cpu":
                self._prefetch_one(idx)
            elif unit is None:
                step = -1 if self._backward_active else 1
                self._prefetch_prelude(idx + step)
            return
        if self.uses_routed_experts:
            unit = self._units.get(idx)
            if unit is not None and unit.device == "cpu":
                self._prefetch_one(idx)
            return
        self._wait_for_block(idx)
        if self.mode == "async":
            step = -1 if self._backward_active else 1
            for depth in range(1, self._prefetch_depth + 1):
                self._prefetch_one(idx + step * depth)

    def _wait_for_block(self, idx: int) -> None:
        unit = self._units.get(idx)
        if unit is not None:
            event = self._prefetch_events.pop(idx, None)
            if event is not None and torch is not None and self._device.type == "cuda":
                # Order the consumer stream behind the prefetch transfer before
                # anything reads the block, then hand the transfer-stream
                # allocations to the consumer for allocator bookkeeping.
                current = torch.cuda.current_stream(self._device)
                current.wait_event(event)
                if unit.device != "cpu":
                    unit.record_stream(current)
            # Residency is established by observation, never inferred from a
            # consumed event: a prefetched block can be evicted before its
            # forward runs, and the compute that follows must not read host
            # tensors.
            if unit.device == "cpu":
                self._finish_routed_retirements()
                if self._host_staging_pool is None:
                    unit.load(self._device)
                else:
                    event = unit.load(self._device, stream=self._transfer_stream)
                    current = torch.cuda.current_stream(self._device)
                    current.wait_event(event)
                    unit.record_stream(current)
        self.events.append(BlockSwapEvent(kind="swap_in", block_idx=idx))

    def after_block(self, block_idx: int) -> None:
        idx = int(block_idx)
        if (
            idx in self._held_layers
            or self._is_resident(idx)
            or (self.uses_routed_experts and idx not in self._units)
            or (
                self.uses_split_block
                and idx not in self._units
                and idx not in self._prelude_units
            )
        ):
            return
        self.events.append(BlockSwapEvent(kind="swap_out", block_idx=idx))
        # Tail swap blocks are needed FIRST in backward; keep them resident
        # through the fwd->bwd turn rather than evict + immediate re-fetch. The
        # hold is a scheduling decision (independent of device binding).
        pin_hold = (
            self.block_swap_backward
            and not self._backward_active
            and idx in self._plan.forward_pin_set
        )
        if pin_hold:
            self.events.append(BlockSwapEvent(kind="phase_pin_hold", block_idx=idx))
        unit = self._units.get(idx)
        if unit is not None and self.block_swap_backward and not pin_hold:
            if self._device.type == "cuda" and hasattr(unit, "mark_consumed"):
                unit.mark_consumed(torch.cuda.current_stream(self._device))
            self._offload_unit(idx, unit)
        prelude = self._prelude_units.get(idx)
        if prelude is not None and self.block_swap_backward and not pin_hold:
            if self._device.type == "cuda" and hasattr(prelude, "mark_consumed"):
                prelude.mark_consumed(torch.cuda.current_stream(self._device))
            self._offload_prelude_unit(idx, prelude)
        if self.mode == "async" and self._prefetch_q:
            done = self._prefetch_q.popleft()
            self.events.append(BlockSwapEvent(kind="prefetch_done", block_idx=done))
        self._check_memory_headroom(f"block {idx} swap-out")

    def snapshot(self) -> dict[str, Any]:
        return {
            "total_blocks": self.total_blocks,
            "blocks_to_swap": self.blocks_to_swap,
            "mode": self.mode,
            "block_swap_backward": self.block_swap_backward,
            "gpu_blocks": self.gpu_blocks,
            "block_residency_planner": self._plan.planner,
            "block_residency_priority": self._plan.priority,
            "block_swap_prefetch_depth": self._plan.prefetch_depth,
            "block_swap_transfer_strategy": self._transfer_strategy,
            "bound_device": None if self._device is None else str(self._device),
            "disk_offload_dir": (
                None if self._disk_offload_dir is None else str(self._disk_offload_dir)
            ),
            "ring_slots": 0 if self._flat_ring is None else self._flat_ring.ring_size,
            "ring_buffer_bytes": (
                0 if self._flat_ring is None else self._flat_ring.ring_buffer_bytes
            ),
            "h2d_batch_submissions": getattr(self._host_staging_pool, "batch_submissions", 0),
            "h2d_batched_chunks": getattr(self._host_staging_pool, "batched_chunks", 0),
            "h2d_write_combined": getattr(self._host_staging_pool, "write_combined", False),
            "host_staging_pinned_bytes": (
                0 if self._host_staging_pool is None else self._host_staging_pool.pinned_bytes
            ),
            "h2d_copies": 0 if self._flat_ring is None else self._flat_ring.h2d_copies,
            "h2d_bytes": 0 if self._flat_ring is None else self._flat_ring.h2d_bytes,
            "resident_blocks": list(self._plan.resident_blocks),
            "forward_to_backward_pins": list(self._plan.forward_to_backward_pins),
            "backward_to_forward_pins": list(self._plan.backward_to_forward_pins),
            "resident_bytes": sum(
                unit.bytes for unit in self._units.values() if unit.device != "cpu"
            ) + sum(
                prelude.bytes for prelude in self._prelude_units.values() if prelude.device != "cpu"
            ) + self._routed_companion_bytes,
            "offloaded_bytes": sum(
                unit.bytes for unit in self._units.values() if unit.device == "cpu"
            ) + sum(
                prelude.bytes for prelude in self._prelude_units.values() if prelude.device == "cpu"
            ),
            "disk_backing_bytes": sum(
                unit.backing_store_bytes for unit in self._units.values()
            ) + sum(
                prelude.backing_store_bytes for prelude in self._prelude_units.values()
            ),
            "events": [{"kind": e.kind, "block_idx": e.block_idx} for e in self.events],
        }

    def device_residency_reservations(self) -> dict[str, int]:
        """Return the conservative steady/transient VRAM promises of this manager."""
        sizes = {index: int(unit.bytes) for index, unit in self._units.items()}
        if self.uses_split_block:
            prelude_sizes = {
                index: int(prelude.bytes) for index, prelude in self._prelude_units.items()
            }
            return self._device_residency_reservations_from_sizes(
                sizes, 0, prelude_sizes=prelude_sizes
            )
        return self._device_residency_reservations_from_sizes(sizes, self._routed_companion_bytes)

    def estimate_device_residency_reservations(
        self, units: Sequence[tuple[int, Any]], *, routed_units: Mapping[int, RoutedSwapRegion] | None = None,
    ) -> dict[str, int]:
        """Estimate the same promises without moving or pinning module tensors."""
        if self.uses_split_block:
            self._routed_companions(units, routed_units)
            assert routed_units is not None
            prelude_sizes = {
                int(index): _immutable_module_bytes(
                    parent,
                    exclude=routed_units[int(index)].weights if int(index) in routed_units else None,
                )
                for index, parent in units
            }
            routed_sizes = {
                int(index): _immutable_module_bytes(region.weights)
                for index, region in routed_units.items()
            }
            return self._device_residency_reservations_from_sizes(
                routed_sizes, 0, prelude_sizes=prelude_sizes
            )
        companions = self._routed_companions(units, routed_units) if self.uses_routed_experts else 0
        selected = (
            [(index, region.weights) for index, region in routed_units.items()]
            if self.uses_routed_experts and routed_units is not None else units
        )
        sizes = {int(index): _immutable_module_bytes(module) for index, module in selected}
        return self._device_residency_reservations_from_sizes(sizes, companions)

    def _routed_companions(
        self, units: Sequence[tuple[int, Any]], routed_units: Mapping[int, RoutedSwapRegion] | None,
    ) -> int:
        parents = dict(units)
        if not routed_units or not any(not self._is_resident(index) for index in routed_units):
            raise ValueError(
                f"{self._transfer_strategy} block swap requires a provider expert region in a swapped block."
            )
        if len({id(region.weights) for region in routed_units.values()}) != len(routed_units):
            raise ValueError("Each block must own its routed expert region.")
        for index, region in routed_units.items():
            parent = parents.get(index)
            if (
                parent is None or region.entrypoint is parent
                or region.entrypoint not in parent.modules()
                or region.weights not in region.entrypoint.modules()
            ):
                raise ValueError("A routed expert region must be reached through a descendant of its block.")
        global_prelude_ids: set[int] = set()
        global_routed_ids: set[int] = set()
        for index, parent in parents.items():
            region = routed_units.get(index)
            if region is not None:
                _validate_routed_region_paths(
                    parent, region, strategy=self._transfer_strategy
                )
            prelude_ids = _collect_immutable_tensor_ids(
                parent,
                exclude=region.weights if region is not None else None,
                reject_internal_aliases=self.uses_split_block,
            )
            if self.uses_split_block and (global_prelude_ids & prelude_ids):
                raise ValueError(
                    "split_block requires disjoint frozen tensors across swapped blocks."
                )
            global_prelude_ids |= prelude_ids
            if region is not None:
                routed_ids = _collect_immutable_tensor_ids(
                    region.weights,
                    reject_internal_aliases=self.uses_split_block,
                )
                if global_routed_ids & routed_ids:
                    raise ValueError(
                        f"{self._transfer_strategy} requires disjoint frozen tensors across routed regions."
                    )
                global_routed_ids |= routed_ids
        if global_prelude_ids & global_routed_ids:
            raise ValueError(
                f"{self._transfer_strategy} requires disjoint frozen tensors between prelude and routed regions."
            )
        return sum(
            _immutable_module_bytes(parent, exclude=routed_units[index].weights if index in routed_units else None)
            for index, parent in parents.items()
        )

    def _device_residency_reservations_from_sizes(
        self,
        sizes: Mapping[int, int],
        companion_bytes: int = 0,
        *,
        prelude_sizes: Mapping[int, int] | None = None,
    ) -> dict[str, int]:
        resident_bytes = companion_bytes + sum(
            int(size) for index, size in sizes.items() if self._is_resident(index)
        )
        if prelude_sizes is not None:
            resident_bytes += sum(
                int(size) for index, size in prelude_sizes.items() if self._is_resident(index)
            )
        if self._flat_ring is not None:
            transfer_bytes = int(self._flat_ring.ring_buffer_bytes)
        else:
            swap_sizes = sorted(
                (
                    int(size)
                    for index, size in sizes.items()
                    if not self._is_resident(index)
                ),
                reverse=True,
            )
            phase_pins = max(
                len(self._plan.forward_to_backward_pins),
                len(self._plan.backward_to_forward_pins),
            )
            if self.uses_split_block:
                prelude_swap_sizes = sorted(
                    (
                        int(size)
                        for index, size in (prelude_sizes or {}).items()
                        if not self._is_resident(index)
                    ),
                    reverse=True,
                )
                if self.block_swap_backward:
                    routed_slots = 1 + phase_pins
                    prelude_slots = 2 + phase_pins
                else:
                    routed_slots = len(swap_sizes)
                    prelude_slots = len(prelude_swap_sizes)
                transfer_bytes = (
                    sum(swap_sizes[:routed_slots])
                    + sum(prelude_swap_sizes[:prelude_slots])
                )
            elif self.uses_routed_experts:
                slots = 1 + phase_pins if self.block_swap_backward else len(swap_sizes)
                transfer_bytes = sum(swap_sizes[:slots])
            else:
                slots = max(1 + self._prefetch_depth, phase_pins)
                transfer_bytes = sum(swap_sizes[:slots])
        return {
            "block_resident_set": int(resident_bytes),
            "block_transfer_window": int(transfer_bytes),
        }


def _enforce_module_pin_budget(module: Any, pin_budget_bytes: int | None) -> None:
    """Demote already-pinned CPU masters to pageable storage once the budget is reached."""
    if torch is None or pin_budget_bytes is None:
        return
    budget = max(0, int(pin_budget_bytes))
    planned = 0
    exceeded = False
    for owner in module.modules():
        for parameter in owner._parameters.values():
            if parameter is None or bool(parameter.requires_grad):
                continue
            data = parameter.data
            nbytes = int(data.numel()) * int(data.element_size())
            if not exceeded and planned + nbytes <= budget:
                planned += nbytes
            else:
                exceeded = True
                if data.device.type == "cpu" and data.is_pinned():
                    parameter.data = torch.empty_like(data, pin_memory=False).copy_(data)
        for name, buffer in owner._buffers.items():
            if buffer is None or not torch.is_tensor(buffer):
                continue
            nbytes = int(buffer.numel()) * int(buffer.element_size())
            if not exceeded and planned + nbytes <= budget:
                planned += nbytes
            else:
                exceeded = True
                if buffer.device.type == "cpu" and buffer.is_pinned():
                    owner._buffers[name] = torch.empty_like(buffer, pin_memory=False).copy_(buffer)


def _validate_routed_region_paths(
    parent: Any, region: RoutedSwapRegion, *, strategy: str
) -> None:
    """Reject routed subtrees or descendants also reachable through a prelude path."""
    routed_modules = {id(mod) for mod in region.weights.modules()}
    weights_paths: list[tuple[tuple[str, ...], bool]] = []

    def _walk(
        node: Any,
        path: tuple[str, ...],
        under_entry: bool,
        ancestors: set[int],
    ) -> None:
        children = getattr(node, "_modules", None)
        if not isinstance(children, Mapping):
            return
        for name, child in children.items():
            if child is None:
                continue
            child_id = id(child)
            child_path = (*path, str(name))
            child_under_entry = under_entry or (child is region.entrypoint)
            if child is region.weights:
                weights_paths.append((child_path, child_under_entry))
                continue
            if child_id in routed_modules:
                raise ValueError(
                    f"{strategy} requires routed expert submodules to be owned exclusively by the routed region."
                )
            if child_id in ancestors:
                continue
            _walk(child, child_path, child_under_entry, ancestors | {child_id})

    if id(parent) in routed_modules:
        raise ValueError(
            "A routed expert region must be reached through a descendant of its block."
        )
    _walk(parent, (), False, {id(parent)})
    if len(weights_paths) != 1 or not weights_paths[0][1]:
        raise ValueError(
            f"{strategy} requires the routed expert region to be registered at a single path under its entrypoint."
        )


def _collect_immutable_tensor_ids(
    module: Any,
    *,
    exclude: Any | None = None,
    reject_internal_aliases: bool = False,
) -> set[int]:
    seen: set[int] = set()
    excluded = set(exclude.modules()) if exclude is not None else set()
    for owner in module.modules():
        if owner in excluded:
            continue
        for parameter in owner._parameters.values():
            if parameter is None or bool(parameter.requires_grad):
                continue
            identity = id(parameter)
            if reject_internal_aliases and identity in seen:
                raise ValueError(
                    "split_block does not support aliased frozen tensors within a residency region."
                )
            seen.add(identity)
        for buffer in owner._buffers.values():
            if buffer is None or not bool(getattr(buffer, "numel", None)):
                continue
            identity = id(buffer)
            if reject_internal_aliases and identity in seen:
                raise ValueError(
                    "split_block does not support aliased frozen tensors within a residency region."
                )
            seen.add(identity)
    return seen


def _immutable_module_bytes(module: Any, *, exclude: Any | None = None) -> int:
    seen: set[int] = set()
    total = 0
    excluded = set(exclude.modules()) if exclude is not None else set()
    for owner in module.modules():
        if owner in excluded:
            continue
        for parameter in owner._parameters.values():
            if parameter is None or bool(parameter.requires_grad):
                continue
            identity = id(parameter)
            if identity not in seen:
                seen.add(identity)
                total += int(parameter.numel()) * int(parameter.element_size())
        for buffer in owner._buffers.values():
            if buffer is None or not bool(getattr(buffer, "numel", None)):
                continue
            identity = id(buffer)
            if identity not in seen:
                seen.add(identity)
                total += int(buffer.numel()) * int(buffer.element_size())
    return total
