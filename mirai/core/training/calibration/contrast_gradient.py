"""Task-loss gradients of the pre-mix routed expert outputs."""

from __future__ import annotations

from dataclasses import dataclass
import weakref
from typing import Any

import torch


class RoutedOutputGradientObserver:
    """Accumulate the normalized second moment of actual routed-output gradients.

    The route weights are already in the gradient through the model's mixer.
    Equation 2 of https://arxiv.org/abs/2610.20353 defines the statistic.
    """

    capture_in_eval = True
    is_enabled = True

    def __init__(self, num_experts: int) -> None:
        if int(num_experts) <= 0:
            raise ValueError("Gradient calibration requires a positive expert count.")
        self.num_experts = int(num_experts)
        self.squared_sum = torch.zeros(self.num_experts, dtype=torch.float64)
        self.counts = torch.zeros(self.num_experts, dtype=torch.int64)
        self._active = False
        self._indices = None
        self._weights = None
        self._seen = None
        self._pending = 0
        self._completed = 0
        self._batch = False
        self._budget = None

    def begin_batch(self, budget: Any | None = None) -> None:
        if self._batch:
            raise RuntimeError("Gradient calibration batch is already active.")
        self._batch = True
        self._pending = self._completed = 0
        self._budget = budget

    def bind_routes(self, expert_indices: Any, routing_weights: Any) -> None:
        indices = torch.as_tensor(expert_indices).detach()
        weights = torch.as_tensor(routing_weights).detach()
        if indices.ndim != 2 or indices.shape != weights.shape or not indices.numel():
            raise ValueError("Gradient calibration routes must be aligned and nonempty.")
        if not bool(torch.isfinite(weights).all().item()) or bool((weights < 0).any().item()):
            raise ValueError("Gradient calibration route weights must be finite and nonnegative.")
        if int(indices.min().item()) < 0 or int(indices.max().item()) >= self.num_experts:
            raise ValueError("Gradient calibration expert index is out of range.")
        self._indices = indices.reshape(-1)
        self._weights = weights.reshape(-1)
        if self._budget is not None:
            self._budget.reserve(int(self._indices.numel()))
        self._seen = torch.zeros_like(self._indices, dtype=torch.bool)

    def _check_complete_routes(self) -> None:
        if self._seen is None or self._weights is None or bool(((self._weights > 0) & ~self._seen).any().item()):
            raise ValueError("Gradient calibration missed active routes.")

    def begin_routes(self, *, num_tokens: int, top_k: int, device: Any) -> None:
        del device
        if not self._batch or self._active or min(int(num_tokens), int(top_k)) <= 0:
            raise RuntimeError("Gradient calibration route capture is invalid.")
        self._active = True

    def capture_routes(self, expert_outputs: Any, route_positions: Any) -> None:
        if not self._active:
            raise RuntimeError("Gradient calibration route capture was not started.")
        self._capture(expert_outputs, route_positions)

    def capture_sorted(
        self, expert_outputs: Any, sorted_positions: Any, *, num_tokens: int, top_k: int,
    ) -> None:
        if not self._batch or self._indices is None or self._indices.numel() != int(num_tokens) * int(top_k):
            raise RuntimeError("Gradient calibration route metadata is missing or stale.")
        self._capture(expert_outputs, sorted_positions)
        self._check_complete_routes()
        self._indices = self._weights = self._seen = None

    def _capture(self, expert_outputs: Any, route_positions: Any) -> None:
        outputs = torch.as_tensor(expert_outputs)
        positions = torch.as_tensor(route_positions).detach().reshape(-1).to(torch.long)
        if self._indices is None or self._weights is None:
            raise RuntimeError("Gradient calibration route metadata was not bound.")
        if outputs.ndim != 2 or outputs.shape[0] != positions.numel() or outputs.shape[1] == 0:
            raise ValueError("Expert outputs must align with routed positions.")
        if not positions.numel():
            return
        if int(positions.min().item()) < 0 or int(positions.max().item()) >= self._indices.numel():
            raise ValueError("Gradient calibration route position is out of range.")
        if not outputs.requires_grad:
            raise ValueError("Gradient calibration requires differentiable pre-mix expert outputs.")
        if self._budget is not None:
            self._budget.reserve(int(positions.numel()) * (17 + int(outputs.shape[1]) * 8))
        positions = positions.to(self._indices.device)
        if positions.unique().numel() != positions.numel() or bool(self._seen[positions].any().item()):
            raise ValueError("Gradient calibration observed duplicate route positions.")
        self._seen[positions] = True
        ids = self._indices.index_select(0, positions).to(outputs.device)
        active = (self._weights.index_select(0, positions) > 0).to(outputs.device)
        width = int(outputs.shape[1])
        shape = tuple(outputs.shape)
        self._pending += 1

        def accumulate(gradient: torch.Tensor) -> torch.Tensor:
            if tuple(gradient.shape) != shape or not bool(torch.isfinite(gradient).all().item()):
                raise ValueError("Routed output gradients must be finite and aligned.")
            selected = ids[active]
            values = gradient.detach().to(torch.float64)[active].square().sum(dim=1) / width
            sums = torch.zeros(self.num_experts, device=gradient.device, dtype=torch.float64)
            sums.scatter_add_(0, selected, values)
            self.squared_sum += sums.cpu()
            self.counts += torch.bincount(selected, minlength=self.num_experts).cpu()
            self._completed += 1
            return gradient

        outputs.register_hook(accumulate)

    def end_routes(self) -> None:
        if not self._active:
            raise RuntimeError("Gradient calibration route capture was not started.")
        self._check_complete_routes()
        self._active = False
        self._indices = self._weights = self._seen = None

    def abort_capture(self) -> None:
        self._active = False
        self._indices = self._weights = self._seen = None

    def finish_batch(self) -> None:
        if self._active or not self._batch or not self._pending or self._pending != self._completed:
            raise ValueError("Gradient calibration encountered unused or missing routed outputs.")
        self._batch = False
        self._budget = None

    def abort_batch(self) -> None:
        self.abort_capture()
        self._batch = False
        self._budget = None

    def take_losses(self) -> list[Any]:
        return []

    def sensitivity(self) -> list[float]:
        missing = (self.counts == 0).nonzero().flatten().tolist()
        if missing:
            raise ValueError(f"Gradient calibration lacks active routes for experts {missing}.")
        values = self.squared_sum / self.counts
        if not bool(torch.isfinite(values).all().item()):
            raise ValueError("Gradient calibration produced non-finite sensitivity.")
        return [float(value) for value in values.tolist()]


@dataclass(frozen=True)
class _ResidentView:
    source: Any
    pointer: int
    version: int
    shape: tuple[int, ...]
    stride: tuple[int, ...]
    offset: int


class ResidentSavedTensorGuard:
    """Save registered resident weights as version-checked weak lineage references."""

    def __init__(self, tensors: Any, *, max_saved_bytes: int) -> None:
        if int(max_saved_bytes) <= 0:
            raise ValueError("Gradient calibration has no saved-tensor workspace.")
        self.max_saved_bytes = int(max_saved_bytes)
        self.saved_bytes = 0
        self._sources: dict[tuple[str, int, Any], Any] = {}
        for tensor in tensors:
            if tensor.device.type != "meta" and tensor.is_floating_point():
                key = (str(tensor.device), tensor.untyped_storage().data_ptr(), tensor.dtype)
                self._sources.setdefault(key, weakref.ref(tensor))

    def pack(self, tensor: torch.Tensor) -> Any:
        key = (str(tensor.device), tensor.untyped_storage().data_ptr(), tensor.dtype)
        source_ref = self._sources.get(key)
        source = None if source_ref is None else source_ref()
        if source is not None:
            return _ResidentView(source_ref, key[1], int(source._version), tuple(tensor.shape), tuple(tensor.stride()), int(tensor.storage_offset()))
        self.reserve(int(tensor.numel()) * int(tensor.element_size()))
        return tensor.detach()

    def reserve(self, size: int) -> None:
        self.saved_bytes += int(size)
        if self.saved_bytes > self.max_saved_bytes:
            raise ValueError("Gradient calibration saved tensors exceed --max-accumulator-gib.")

    @staticmethod
    def unpack(value: Any) -> torch.Tensor:
        if not isinstance(value, _ResidentView):
            return value
        source = value.source()
        if source is None or source.untyped_storage().data_ptr() != value.pointer or int(source._version) != value.version:
            raise RuntimeError("Gradient calibration resident-weight lineage changed before backward.")
        return torch.as_strided(source.detach(), value.shape, value.stride, value.offset)
