"""Bounded per-expert activation capture for offline PACT calibration."""

from __future__ import annotations

import os
from pathlib import Path
import tempfile
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from ..execution.experts import CompressedGroupedExperts


class PactExpertActivationCapture:
    """Capture one projection's direct-routed inputs and its original dense weight."""

    def __init__(self, owner: CompressedGroupedExperts, *, expert: int, projection: str,
                 source_weight: torch.Tensor, max_rows: int) -> None:
        from ..execution.experts import CompressedGroupedExperts

        if not isinstance(owner, CompressedGroupedExperts):
            raise TypeError("PACT capture requires CompressedGroupedExperts")
        if type(expert) is not int or not 0 <= expert < owner.num_experts:
            raise ValueError("PACT capture expert index is out of range")
        if projection not in owner.expert_mlp_spec.tensor_names:
            raise ValueError("PACT capture projection is unknown")
        if type(max_rows) is not int or not 1 <= max_rows <= 16384:
            raise ValueError("PACT capture max_rows must be in [1, 16384]")
        if not isinstance(source_weight, torch.Tensor) or not source_weight.is_floating_point():
            raise ValueError("PACT capture source weight must be a floating tensor")
        shape = owner.expert_weight_shape(projection)
        if (len(shape) != 3 or shape[0] != owner.num_experts
                or source_weight.ndim != 2 or tuple(source_weight.shape) != shape[1:]
                or not source_weight.numel() or shape[1] % 16 or shape[2] % 16
                or shape[2] > 4096):
            raise ValueError("PACT capture source weight does not match an aligned expert projection")
        weight = source_weight.detach().to(device="cpu", copy=True).contiguous()
        if not bool(torch.isfinite(weight).all().item()):
            raise ValueError("PACT capture source weight must be finite")
        self._owner = owner
        self._expert = expert
        self._projection = projection
        self._max_rows = max_rows
        self._weight = weight
        self._rows: list[torch.Tensor] = []
        self._row_count = 0
        self._row_dtype: torch.dtype | None = None
        self._state = "new"
        self._valid = True
        self._source_signature: tuple | None = None

    @property
    def owner(self) -> CompressedGroupedExperts:
        return self._owner

    @property
    def expert(self) -> int:
        return self._expert

    @property
    def projection(self) -> str:
        return self._projection

    @property
    def max_rows(self) -> int:
        return self._max_rows

    @property
    def row_count(self) -> int:
        return self._row_count

    def _signature(self) -> tuple:
        tensors = list(self.owner.named_parameters()) + list(self.owner.named_buffers())
        try:
            return tuple((name, id(value), int(value._version), value.untyped_storage()._cdata,
                          tuple(value.shape), tuple(value.stride()), value.storage_offset(),
                          value.dtype, value.device) for name, value in tensors)
        except RuntimeError as exc:
            raise RuntimeError("PACT capture requires versioned owner tensors") from exc

    def validate_source(self) -> None:
        if self._source_signature != self._signature():
            self.invalidate()
            raise RuntimeError("PACT capture owner tensors changed during capture")

    def validate_route(self, *, force_reference: bool) -> None:
        from mirai.core.moe.runtime.specs import get_active_moe_optimization_policy
        from .blockwise_fp8 import BLOCKWISE_FP8_FORMATS

        self.validate_source()
        owner = self.owner
        policy = get_active_moe_optimization_policy()
        chunk_size = (owner.expert_dequant_chunk_size
                      if owner.expert_weight_access in {"chunked_dequant", "fused_kernel"}
                      else 1)
        if (self._state != "active" or not self._valid or force_reference
                or not owner.is_fully_loaded() or not owner.prefers_for_loop()
                or chunk_size > 1 or owner._physical_weight_provider is not None
                or owner._packed_source is not None or owner._expert_deletion_plan is not None
                or owner.has_logical_expert_aliases() or owner.has_ragged_intermediate_widths()
                or owner._expert_rotation_keys or owner._quant_format in BLOCKWISE_FP8_FORMATS
                or owner._flexmoe_channel_mask is not None
                or getattr(owner, "_temporal_expert_run", None) is not None
                or owner._expert_device_cache.enabled
                or policy.packed_bitplane_streaming or policy.pact_nvfp4_dataflow
                or policy.moe_fused_gated_mlp or policy.sharq_activation_decomp
                or policy.quant_grid_rotation_mode != "off"
                or policy.moe_expert_autograd != "standard"
                or policy.moe_dispatch_counting_sort or policy.moe_gemm_backend != "auto"
                or policy.moe_gemm_backend_forward not in {"", "auto"}):
            raise RuntimeError("PACT capture requires resident, unaliased direct per-expert reference execution")

    def __enter__(self) -> PactExpertActivationCapture:
        if self._state != "new":
            raise RuntimeError("PACT capture contexts are single-use")
        if self.owner._pact_calibration_capture is not None:
            raise RuntimeError("A PACT activation capture is already attached")
        self._source_signature = self._signature()
        self.owner._pact_calibration_capture = self
        self._state = "active"
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> bool:
        if exc_type is not None:
            self.invalidate()
        if self.owner._pact_calibration_capture is not self:
            self.invalidate()
            self._state = "closed"
            raise RuntimeError("PACT capture attachment changed during capture")
        self.owner._pact_calibration_capture = None
        self._state = "closed"
        return False

    def invalidate(self) -> None:
        self._valid = False

    def record(self, expert: int, projections: str | tuple[str, ...],
               inputs: torch.Tensor) -> None:
        names = (projections,) if isinstance(projections, str) else projections
        if expert != self.expert or self.projection not in names or self._row_count >= self.max_rows:
            return
        if (inputs.ndim != 2 or inputs.shape[1] != self._weight.shape[1]
                or not inputs.is_floating_point()):
            raise ValueError("PACT capture activation shape or dtype does not match source weight")
        if self._row_dtype is not None and inputs.dtype != self._row_dtype:
            raise ValueError("PACT capture activation dtype changed")
        rows = inputs[:self.max_rows - self._row_count].detach().to(device="cpu", copy=True).contiguous()
        if not bool(torch.isfinite(rows).all().item()):
            raise ValueError("PACT capture activations must be finite")
        self._rows.append(rows)
        self._row_count += rows.shape[0]
        self._row_dtype = inputs.dtype

    def export(self, path: str | os.PathLike[str]) -> None:
        """Publish default CLI keys to a new safetensors file after the context exits."""
        if self._state != "closed" or not self._valid:
            raise RuntimeError("PACT capture must exit successfully before export")
        self.validate_source()
        if not self._row_count:
            raise ValueError("PACT capture has no activation rows")
        activations = torch.cat(self._rows, dim=0).contiguous()
        if not bool(torch.count_nonzero(activations).item()):
            raise ValueError("PACT capture activation rows have zero input energy")
        output = Path(path)
        if os.path.lexists(output):
            raise FileExistsError(f"PACT capture output already exists: {output}")
        from safetensors.torch import save_file

        output.parent.mkdir(parents=True, exist_ok=True)
        temporary_path = None
        try:
            with tempfile.NamedTemporaryFile(
                prefix=f".{output.name}.", suffix=".tmp", dir=output.parent, delete=False
            ) as temporary:
                temporary_path = Path(temporary.name)
            save_file({"weight": self._weight, "activations": activations}, str(temporary_path))
            os.link(temporary_path, output)
        finally:
            if temporary_path is not None:
                temporary_path.unlink(missing_ok=True)
