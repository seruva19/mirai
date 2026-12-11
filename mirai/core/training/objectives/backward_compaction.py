"""Experimental backward selection for expert projections and velocity losses.

Inspired by LRMoE (https://arxiv.org/abs/2610.37720) and Token Hypothesis
(https://arxiv.org/abs/2611.40111). This single-device reference neither
implements expert placement nor claims the papers' performance results.
"""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
import math
from typing import Iterator, Mapping

import torch
import torch.nn.functional as F

from mirai.core.moe.runtime.routed_gemm import RoutedGroupLayout


@dataclass
class BackwardCompaction:
    mode: str
    fraction: float
    warmup_steps: int = 0
    step: int = 0
    projections: int = 0
    compact_selected: bool = False
    bank_uses: dict[int, int] = field(default_factory=dict, init=False)

    def __post_init__(self) -> None:
        if self.mode not in {"off", "lrmoe", "token_hypothesis"}:
            raise ValueError("unsupported backward compaction mode")
        if not math.isfinite(self.fraction) or not 0 <= self.fraction <= 1:
            raise ValueError("backward compaction fraction must be in [0, 1]")
        if self.warmup_steps < 0 or self.step < 0:
            raise ValueError("backward compaction steps must be non-negative")

    @property
    def effective_fraction(self) -> float:
        return 1.0 if self.step < self.warmup_steps else self.fraction


_ACTIVE: ContextVar[BackwardCompaction | None] = ContextVar(
    "mirai_backward_compaction", default=None
)


@contextmanager
def active_backward_compaction(policy: BackwardCompaction) -> Iterator[None]:
    token = _ACTIVE.set(policy)
    try:
        yield
    finally:
        _ACTIVE.reset(token)


def current_backward_compaction() -> BackwardCompaction | None:
    return _ACTIVE.get()


def grouped_weight_gradient(
    activation: torch.Tensor,
    grad_output: torch.Tensor,
    layout: RoutedGroupLayout,
    fraction: float,
) -> torch.Tensor:
    """Sum retained outer products in each group, in ``[group, out, in]``.

    The score is the Frobenius norm of the actual per-row outer product.
    Equal scores prefer the lower canonical assignment slot. Dropped products
    are not rescaled. Selection is independent for each projection/factor.
    """
    layout.validate(device=activation.device)
    if not math.isfinite(fraction) or not 0 <= fraction <= 1:
        raise ValueError("fraction must be in [0, 1]")
    rows = layout.token_count * layout.top_k
    if (activation.ndim != 2 or grad_output.ndim != 2
            or activation.shape[0] != rows or grad_output.shape[0] != rows):
        raise ValueError("grouped activation and grad_output must have routed rows")
    if activation.device != grad_output.device:
        raise ValueError("projection operands must be on one device")
    result = activation.new_zeros((layout.group_count, grad_output.shape[1], activation.shape[1]))
    if not rows or fraction == 0:
        return result
    scores = (activation.detach().float().norm(dim=1)
              * grad_output.detach().float().norm(dim=1))
    start = 0
    for group, value in enumerate(layout.boundaries.detach().cpu().tolist()):
        stop = int(value)
        count = stop - start
        keep = min(count, math.ceil(count * fraction))
        if keep:
            ids = layout.assignment_rows[start:stop].to(torch.int64)
            canonical = torch.argsort(ids, stable=True)
            ranking = torch.argsort(scores[start:stop][canonical], descending=True, stable=True)
            chosen = canonical[ranking[:keep]] + start
            x = activation.index_select(0, chosen)
            dy = grad_output.index_select(0, chosen)
            result[group] = dy.transpose(0, 1) @ x
        start = stop
    return result


class _ParameterGradient(torch.autograd.Function):
    @staticmethod
    def forward(ctx, output, activation, weight, fraction):
        # Autocast chooses the operation dtype in forward; backward can run
        # outside its context and must use the same effective activation.
        ctx.save_for_backward(activation.to(dtype=output.dtype))
        ctx.weight_shape = weight.shape
        ctx.weight_dtype = weight.dtype
        ctx.fraction = fraction
        return output

    @staticmethod
    def backward(ctx, grad_output):
        (activation,) = ctx.saved_tensors
        dtype = torch.float64 if activation.dtype == torch.float64 else torch.float32
        x = activation.reshape(-1, activation.shape[-1]).to(dtype=dtype)
        dy = grad_output.reshape(-1, grad_output.shape[-1]).to(dtype=dtype)
        rows = x.shape[0]
        layout = RoutedGroupLayout(
            torch.tensor([rows], device=x.device, dtype=torch.int64),
            torch.arange(rows, device=x.device, dtype=torch.int64), rows, 1, 1,
        )
        with torch.autocast(device_type=x.device.type, enabled=False):
            grad_weight = grouped_weight_gradient(x, dy, layout, ctx.fraction)[0]
        return grad_output, None, grad_weight.reshape(ctx.weight_shape).to(ctx.weight_dtype), None


def compacted_linear(activation: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """Linear projection with full dX and independently selected parameter dW."""
    policy = current_backward_compaction()
    if policy is None or policy.mode != "lrmoe" or not torch.is_grad_enabled():
        return F.linear(activation, weight)
    policy.projections += 1
    fraction = policy.effective_fraction
    if fraction == 1 or not weight.requires_grad:
        return F.linear(activation, weight)
    output = F.linear(activation, weight.detach())
    return _ParameterGradient.apply(output, activation, weight, fraction)


@dataclass(frozen=True)
class NativeExpertBank:
    """The three physical projection parameters and optimizer-selected rows."""

    weights: tuple[torch.nn.Parameter, torch.nn.Parameter, torch.nn.Parameter]
    selected_ids: tuple[int, ...]


_GROUPED_STAGING_BYTES = 64 * 1024 * 1024
_GROUPED_BATCH_LIMIT = 16
_GROUPED_MATRIX_TILE = 512
_GROUPED_PRODUCER_TILE_ELEMENTS = 4096
_MXFP4_DW_FUSED_MAX_ROWS = 256
_MXFP4_DW_EXACT_SUM_LIMIT = 1 << 24
_MXFP4_DW_MIN_MAGNITUDE = 2.0**-30
_MXFP4_DW_MAX_MAGNITUDE = 2.0**30


def _mxfp4_bf16_row_coefficient_maxima(value: torch.Tensor) -> torch.Tensor | None:
    """Return per-row maxima of exact BF16 lattice coefficients, or reject.

    A normal BF16 value with floor exponent ``a`` is ``m * 2**(a - 7)``
    for an integer significand ``m`` in ``[128, 255]``. For a feature whose
    minimum retained exponent is ``e``, multiplying by ``2**(7 - e)`` gives
    the exact integer coefficient ``m * 2**(a - e)``. The exponent is read
    from BF16 bits, and all coefficient arithmetic stays on the operand's
    device. Feature chunks bound the temporary workspace independently of
    the projection width.
    """
    if (value.ndim != 2 or value.dtype != torch.bfloat16
            or value.shape[0] < 1 or value.shape[1] < 1):
        return None

    rows, features = value.shape
    feature_chunk = max(1, _GROUPED_PRODUCER_TILE_ELEMENTS // rows)
    row_maxima = torch.zeros((rows,), dtype=torch.float64, device=value.device)
    all_valid = torch.ones((), dtype=torch.bool, device=value.device)
    for start in range(0, features, feature_chunk):
        stop = min(features, start + feature_chunk)
        chunk = value[:, start:stop].contiguous()
        magnitude = chunk.float().abs()
        valid = torch.isfinite(magnitude) & (
            (magnitude == 0)
            | ((magnitude >= _MXFP4_DW_MIN_MAGNITUDE)
               & (magnitude <= _MXFP4_DW_MAX_MAGNITUDE))
        )
        all_valid = all_valid & valid.all()

        # All admitted nonzero values are normal. Clearing the sign bit and
        # reading the biased exponent therefore gives floor(log2(abs(value)))
        # exactly, without a floating-point log or a host-side approximation.
        magnitude_bits = chunk.view(torch.int16).to(torch.int32) & 0x7FFF
        floor_exponents = (magnitude_bits >> 7) - 127
        nonzero = magnitude != 0
        feature_has_value = nonzero.any(dim=0)
        feature_minimum = torch.where(
            nonzero, floor_exponents, torch.full_like(floor_exponents, 127),
        ).amin(dim=0)
        feature_minimum = torch.where(
            feature_has_value, feature_minimum, torch.zeros_like(feature_minimum),
        )
        scale = torch.ldexp(
            torch.ones_like(feature_minimum, dtype=torch.float64),
            7 - feature_minimum,
        )
        coefficients = magnitude.to(torch.float64) * scale[None, :]
        row_maxima = torch.maximum(row_maxima, coefficients.amax(dim=1))

    if not bool(all_valid.item()):
        return None
    return row_maxima


def _mxfp4_bf16_dw_exact_bound(x: torch.Tensor, dy: torch.Tensor) -> bool:
    """Prove every FP32 partial dW sum exact for one retained expert.

    For each feature, let ``e`` be the minimum floor binary exponent among
    its nonzero retained magnitudes. A normal BF16 magnitude is
    ``m * 2**(a - 7)`` for integer ``m`` in ``[128, 255]``; therefore its
    coefficient ``m * 2**(a - e)`` is an exact integer. The row-wise product
    of the largest x and dy coefficients bounds every coefficient product
    for every input/output pair. The sum of those nonnegative row bounds is
    computed in FP64. Each product has at most 16 significant bits, and any
    integer sum at or below ``2**24`` is exact in FP64; an integer above the
    threshold cannot round down across it. Thus the admission comparison is
    exact even when a rejected bound is too large to represent every low bit.

    For a fixed input/output pair, every product shares the lattice
    ``2**(e_x + e_dy - 14)``. If the bound is at most ``2**24``, every signed
    partial sum under any reduction order has an integer coefficient with
    magnitude at most ``2**24``. All such FP32 sums are exact, as are the
    BF16 products and multiplication by the shared power of two. The admitted
    exponent range puts every nonzero product and partial sum inside FP32's
    normal exponent range, so the power-of-two scaling cannot underflow or
    overflow. The fused GEMM therefore matches the reference single-chunk
    FP32 reduction before its BF16 leaf cast, independent of the reduction
    tree. A larger bound is rejected and uses the staged reference producer.
    """
    if (x.ndim != 2 or dy.ndim != 2 or x.shape[0] != dy.shape[0]
            or x.dtype != torch.bfloat16 or dy.dtype != torch.bfloat16
            or x.device != dy.device or x.layout != torch.strided
            or dy.layout != torch.strided or x.shape[0] < 2
            or x.shape[0] > _MXFP4_DW_FUSED_MAX_ROWS
            or not x.shape[1] or not dy.shape[1]):
        return False
    x_maxima = _mxfp4_bf16_row_coefficient_maxima(x)
    if x_maxima is None:
        return False
    dy_maxima = _mxfp4_bf16_row_coefficient_maxima(dy)
    if dy_maxima is None:
        return False
    bound = (x_maxima * dy_maxima).sum(dtype=torch.float64)
    return bool((torch.isfinite(bound) & (bound <= _MXFP4_DW_EXACT_SUM_LIMIT)).item())


def _native_rank_plan(rows, keep, row_bytes, reserved_bytes):
    """Choose a scoring chunk within the explicit score/index staging bound."""
    full_fixed = reserved_bytes + rows * 12 + keep * 8
    full_chunk = (_GROUPED_STAGING_BYTES - full_fixed) // row_bytes
    if full_chunk >= 1:
        return False, min(rows, full_chunk)

    def fits(chunk):
        selected = min(keep, chunk)
        merged = keep + selected
        # A frontier contains FP32 scores and int64 indices. Account for the
        # score sort, compact chunk, concatenated merge, merge sort, and both
        # new frontier tensors while their inputs still exist.
        peak = max(
            keep * 12 + chunk * row_bytes,
            keep * 12 + chunk * 12 + selected * 8,
            merged * 24,
            merged * 20 + keep * 8,
            merged * 12 + keep * 20,
        )
        return reserved_bytes + peak <= _GROUPED_STAGING_BYTES

    low, high = 0, rows
    while low < high:
        chunk = (low + high + 1) // 2
        if fits(chunk):
            low = chunk
        else:
            high = chunk - 1
    return (True, low) if low else None


def _rank_native_rows(activation, grad_output, keep, reserved_bytes):
    """Rank one stably routed expert while bounding explicit scoring buffers."""
    rows = activation.shape[0]
    if not keep:
        return torch.empty(0, dtype=torch.int64, device=activation.device)
    activation = activation.detach()
    grad_output = grad_output.detach()
    row_bytes = (max(activation.shape[1], grad_output.shape[1]) + 3) * 4
    plan = _native_rank_plan(rows, keep, row_bytes, reserved_bytes)
    if plan is None:
        raise ValueError("LRMoE grouped scoring exceeds the staging buffer limit")
    stream, chunk = plan
    # PyTorch's internal sort workspace is outside the explicit staging bound.
    if not stream:
        scores = torch.empty(rows, dtype=torch.float32, device=activation.device)
        for start in range(0, rows, chunk):
            stop = min(rows, start + chunk)
            scores[start:stop] = (activation[start:stop].float().norm(dim=1)
                                  * grad_output[start:stop].float().norm(dim=1))
        return torch.argsort(scores, descending=True, stable=True)[:keep].clone()

    frontier = None
    for start in range(0, rows, chunk):
        stop = min(rows, start + chunk)
        scores = (activation[start:stop].float().norm(dim=1)
                  * grad_output[start:stop].float().norm(dim=1))
        count = min(keep, stop - start)
        indices = torch.argsort(scores, descending=True, stable=True)[:count].clone()
        selected_scores = scores.index_select(0, indices)
        indices.add_(start)
        del scores
        if frontier is None:
            frontier = (selected_scores, indices)
            del selected_scores, indices
            continue

        # Previous chunks precede this chunk on ties, preserving route order.
        merged_scores = torch.cat((frontier[0], selected_scores))
        merged_indices = torch.cat((frontier[1], indices))
        del frontier, selected_scores, indices
        order = torch.argsort(merged_scores, descending=True, stable=True)[:keep].clone()
        frontier = (merged_scores.index_select(0, order), merged_indices.index_select(0, order))
        del merged_scores, merged_indices, order
    return frontier[1]


def _validated_grouped_native_operands(activations, grad_outputs, expert_ids, device):
    active = [(expert, x, dy) for expert, x, dy in zip(expert_ids, activations, grad_outputs)
              if dy is not None and x.shape[0]]
    if not active:
        return (), torch.float32, 0, 0
    in_features, out_features = active[0][1].shape[1], active[0][2].shape[1]
    if active[0][1].dtype not in (torch.float16, torch.bfloat16, torch.float32, torch.float64):
        raise ValueError("LRMoE grouped projections require a floating-point execution dtype")
    dtype = torch.float64 if active[0][1].dtype == torch.float64 else torch.float32
    if any(x.ndim != 2 or dy.ndim != 2 or x.shape[0] != dy.shape[0]
           or x.shape[1] != in_features or dy.shape[1] != out_features
           or x.dtype != active[0][1].dtype or dy.dtype != x.dtype
           or dy.device != x.device or x.device != device for _, x, dy in active):
        raise ValueError("LRMoE grouped projection operands are incompatible")
    if len({expert for expert, _, _ in active}) != len(active):
        raise ValueError("LRMoE grouped projection experts must be unique")
    return active, dtype, in_features, out_features


class _GroupedNativeGradientTileProducer:
    """Canonical row-major tiles for one grouped native weight gradient."""

    shape: tuple[int, int, int]
    device: torch.device
    dtype: torch.dtype
    replayable = True

    def __init__(self, activations, grad_outputs, expert_ids, fraction, weight_shape,
                 weight_dtype, device, selected_ids=None) -> None:
        from mirai.core.training.objectives.fp4_training_recipe import (
            _TRUSTED_LRMOE_MXFP4_PRODUCER,
        )

        shape = tuple(int(value) for value in weight_shape)
        if (len(shape) != 3 or any(value <= 0 for value in shape)
                or not isinstance(weight_dtype, torch.dtype)
                or not torch.empty((), dtype=weight_dtype).is_floating_point()
                or not isinstance(device, torch.device)):
            raise ValueError("LRMoE tile producer requires a nonempty rank-three floating gradient")
        if not math.isfinite(fraction) or not 0 <= fraction <= 1:
            raise ValueError("fraction must be in [0, 1]")
        self.shape = shape
        self.device = device
        self.dtype = weight_dtype
        self._mxfp4_single_pass_token = _TRUSTED_LRMOE_MXFP4_PRODUCER
        self.fraction = float(fraction)
        self._selected_ids = None if selected_ids is None else frozenset(selected_ids)
        self._entries, self._compute_dtype, self._in_features, self._out_features = (
            _validated_grouped_native_operands(activations, grad_outputs, expert_ids, device)
        )
        self._entries = {expert: (x, dy) for expert, x, dy in self._entries}
        self._fused_k1_rows: dict[int, torch.Tensor] | None = None
        if self._in_features and self._in_features != shape[2]:
            raise ValueError("LRMoE tile producer input width does not match the gradient")
        if self._out_features and self._out_features != shape[1]:
            raise ValueError("LRMoE tile producer output width does not match the gradient")

    @property
    def max_tile_elements(self) -> int:
        return _GROUPED_PRODUCER_TILE_ELEMENTS

    @staticmethod
    def _spans(out_features: int, in_features: int, tile_elements: int):
        if tile_elements <= 0:
            raise ValueError("LRMoE tile producer tile size must be positive")
        if in_features <= tile_elements:
            rows_per_tile = max(1, tile_elements // in_features)
            for out_start in range(0, out_features, rows_per_tile):
                out_stop = min(out_features, out_start + rows_per_tile)
                yield out_start, out_stop, 0, in_features
            return
        for out_row in range(out_features):
            for in_start in range(0, in_features, tile_elements):
                yield out_row, out_row + 1, in_start, min(in_features, in_start + tile_elements)

    def _selected_rows(self, x, dy, expert=None):
        if (expert is not None and self._fused_k1_rows is not None
                and expert in self._fused_k1_rows):
            return self._fused_k1_rows[expert]
        keep = min(x.shape[0], math.ceil(x.shape[0] * self.fraction))
        if not keep:
            chosen = torch.empty(0, dtype=torch.int64, device=self.device)
        else:
            chosen = _rank_native_rows(x, dy, keep, 0)
        if expert is not None and self._fused_k1_rows is not None:
            self._fused_k1_rows[expert] = chosen
        return chosen

    def _reference_single_chunk_fits(self, retained_rows: int = 1) -> bool:
        """Match ``_compute_span``'s direct-mm staging test for this K."""
        if retained_rows < 1:
            return True
        element_bytes = torch.empty((), dtype=self._compute_dtype).element_size()
        for out_start, out_stop, in_start, in_stop in self._spans(
            self.shape[1], self.shape[2], self.max_tile_elements,
        ):
            rows = out_stop - out_start
            width = in_stop - in_start
            output_bytes = rows * width * element_bytes
            row_bytes = (width + rows) * element_bytes
            # _compute_span reserves two outputs and the retained int64 indices
            # before deciding whether the entire selected reduction is one mm.
            available = (
                _GROUPED_STAGING_BYTES - 2 * output_bytes - retained_rows * 8
            )
            if row_bytes <= 0 or retained_rows > available // row_bytes:
                return False
        return True

    def prepare_mxfp4_fused(
        self,
    ) -> tuple[dict[int, int | None], frozenset[int]] | None:
        """Admit the whole bank before the accumulator previews randomness.

        The returned mapping retains the existing K=0/1 route: ``None`` means
        the expert contributes no selected row and ``0`` is the single-row
        kernel's row id. Experts in the second result use the exact-admitted
        multirow kernel instead. Any failed bank-wide constraint selects the
        unchanged staged producer for the entire bank.
        """
        if (self.device.type != "cuda" or self.dtype != torch.bfloat16
                or self._compute_dtype != torch.float32 or self.shape[2] % 32):
            return None
        if torch.cuda.get_device_capability(self.device) < (8, 0):
            return None
        if self._selected_ids is not None and any(
            expert not in self._selected_ids for expert in self._entries
        ):
            return None
        if any(expert < 0 or expert >= self.shape[0] for expert in self._entries):
            return None
        for x, dy in self._entries.values():
            if (x.layout != torch.strided or dy.layout != torch.strided
                    or x.dtype != torch.bfloat16 or dy.dtype != torch.bfloat16
                    or x.device != self.device or dy.device != self.device):
                return None

        self._fused_k1_rows = {}
        selected_ids: dict[int, int | None] = {
            expert: None for expert in range(self.shape[0])
        }
        block_experts: set[int] = set()
        capacity_by_rows: dict[int, bool] = {}
        lower, upper = _MXFP4_DW_MIN_MAGNITUDE, _MXFP4_DW_MAX_MAGNITUDE
        for expert, (x, dy) in self._entries.items():
            keep = min(x.shape[0], math.ceil(x.shape[0] * self.fraction))
            if keep > _MXFP4_DW_FUSED_MAX_ROWS:
                return None
            chosen = self._selected_rows(x, dy, expert)
            if chosen.numel() != keep:
                return None
            if not keep:
                continue
            # The fused kernel computes one reduction. Preserve the same
            # reference admission limit for its actual selected-row count.
            if keep not in capacity_by_rows:
                capacity_by_rows[keep] = self._reference_single_chunk_fits(keep)
            if not capacity_by_rows[keep]:
                return None

            x_selected = x.detach().index_select(0, chosen).contiguous()
            dy_selected = dy.detach().index_select(0, chosen).contiguous()
            if keep == 1:
                x_magnitude = x_selected.float().abs()
                dy_magnitude = dy_selected.float().abs()
                x_valid = torch.isfinite(x_magnitude) & (
                    (x_magnitude == 0)
                    | ((x_magnitude >= lower) & (x_magnitude <= upper))
                )
                dy_valid = torch.isfinite(dy_magnitude) & (
                    (dy_magnitude == 0)
                    | ((dy_magnitude >= lower) & (dy_magnitude <= upper))
                )
                if not bool((x_valid.all() & dy_valid.all()).item()):
                    return None
                selected_ids[expert] = 0
                continue

            if not _mxfp4_bf16_dw_exact_bound(x_selected, dy_selected):
                return None
            block_experts.add(expert)

        return selected_ids, frozenset(block_experts)

    def prepare_mxfp4_fused_k1(self) -> dict[int, int | None] | None:
        """Compatibility admission for banks that need only the K=0/1 kernel."""
        admission = self.prepare_mxfp4_fused()
        if admission is None or admission[1]:
            return None
        return admission[0]

    def mxfp4_fused_k1_operands(self, expert: int, selected_id: int | None):
        """Return contiguous, detached kernel operands without copying a bank."""
        in_features, out_features = self.shape[2], self.shape[1]
        entry = self._entries.get(expert)
        if entry is None or selected_id is None:
            return (
                torch.empty((0, in_features), device=self.device, dtype=torch.bfloat16),
                torch.empty((0, out_features), device=self.device, dtype=torch.bfloat16),
                None,
            )
        x, dy = entry
        chosen = self._fused_k1_rows.get(expert) if self._fused_k1_rows is not None else None
        if chosen is None or chosen.numel() != 1:
            raise RuntimeError("fused MXFP4 dW selection is unavailable")
        # index_select copies only the retained row, even when the saved source
        # has noncontiguous strides; the Triton ABI never receives a bank copy.
        return (
            x.detach().index_select(0, chosen).contiguous(),
            dy.detach().index_select(0, chosen).contiguous(),
            0,
        )

    def mxfp4_fused_block_operands(self, expert: int):
        """Gather exactly one expert's retained rows for the fused block ABI."""
        entry = self._entries.get(expert)
        chosen = self._fused_k1_rows.get(expert) if self._fused_k1_rows is not None else None
        if (entry is None or chosen is None
                or not 2 <= chosen.numel() <= _MXFP4_DW_FUSED_MAX_ROWS):
            raise RuntimeError("fused MXFP4 multirow dW selection is unavailable")
        x, dy = entry
        # A compact copy satisfies the kernel ABI without copying unselected rows.
        return (
            x.detach().index_select(0, chosen).contiguous(),
            dy.detach().index_select(0, chosen).contiguous(),
        )

    @torch.no_grad()
    def _compute_span(self, x, dy, chosen, out_start, out_stop, in_start, in_stop):
        rows = out_stop - out_start
        width = in_stop - in_start
        dtype = self._compute_dtype
        element_bytes = torch.empty((), dtype=dtype).element_size()
        output_bytes = rows * width * element_bytes
        row_bytes = (width + rows) * element_bytes
        available = _GROUPED_STAGING_BYTES - 2 * output_bytes - chosen.numel() * 8
        row_chunk = available // row_bytes
        if row_chunk < 1:
            raise ValueError("LRMoE tile producer exceeds the staging buffer limit")
        direct_out = (
            0 < chosen.numel() <= row_chunk
            and self.device.type in ("cpu", "cuda")
            and dtype in (torch.float32, torch.float64)
        )
        total = (torch.empty((rows, width), device=self.device, dtype=dtype)
                 if direct_out else
                 torch.zeros((rows, width), device=self.device, dtype=dtype))
        for row_start in range(0, chosen.numel(), row_chunk):
            row_stop = min(chosen.numel(), row_start + row_chunk)
            ids = chosen[row_start:row_stop]
            count = row_stop - row_start
            x_batch = torch.empty((count, width), device=self.device, dtype=dtype)
            dy_batch = torch.empty((count, rows), device=self.device, dtype=dtype)
            x_batch.copy_(x[:, in_start:in_stop].index_select(0, ids))
            dy_batch.copy_(dy[:, out_start:out_stop].index_select(0, ids))
            if direct_out:
                torch.mm(dy_batch.transpose(0, 1), x_batch, out=total)
                # The prior zero-initialized accumulation canonicalizes signed zero.
                total.add_(0.0)
            else:
                product = dy_batch.transpose(0, 1) @ x_batch
                total.add_(product)
                del product
            del x_batch, dy_batch
        return total.to(dtype=self.dtype).reshape(-1).contiguous()

    def iter_tiles(self):
        from mirai.core.training.objectives.fp4_training_recipe import CanonicalGradientTile

        out_features, in_features = self.shape[1], self.shape[2]
        for expert in range(self.shape[0]):
            entry = self._entries.get(expert)
            chosen = None
            full = None
            if entry is not None and self._selected_ids is not None and expert not in self._selected_ids:
                full = _full_native_weight_gradient(*entry, self.dtype)
            elif entry is not None:
                chosen = self._selected_rows(entry[0], entry[1], expert)
            try:
                for out_start, out_stop, in_start, in_stop in self._spans(
                    out_features, in_features, self.max_tile_elements,
                ):
                    rows = out_stop - out_start
                    width = in_stop - in_start
                    start = (expert * out_features + out_start) * in_features + in_start
                    if full is not None:
                        # Do not let a yielded view retain the full expert matrix
                        # while the next expert is computed.
                        values = full[out_start:out_stop, in_start:in_stop].reshape(-1).clone()
                    elif entry is None or chosen is None or not chosen.numel():
                        values = torch.zeros((rows * width,), device=self.device, dtype=self.dtype)
                    else:
                        x, dy = entry
                        values = self._compute_span(
                            x, dy, chosen, out_start, out_stop, in_start, in_stop,
                        )
                    yield CanonicalGradientTile(start, values)
            finally:
                del chosen, full


def _full_native_weight_gradient(activation, grad_output, weight_dtype):
    # PyTorch 2.8 mm_mat2_backward, column-major mat2 branch: forward uses
    # a contiguous weight row transposed as mat2; cast back as leaf autograd does.
    # https://github.com/pytorch/pytorch/blob/v2.8.0/torch/csrc/autograd/FunctionsManual.cpp
    return grad_output.transpose(0, 1).mm(activation).to(dtype=weight_dtype)


def _grouped_native_weight_gradient(
    activations, grad_outputs, expert_ids, fraction, weight_shape, weight_dtype, device,
):
    """Compute selected native rows with bounded, equal-length batched GEMMs."""
    result = torch.zeros(weight_shape, dtype=weight_dtype, device=device)
    if fraction == 0:
        return result
    active, dtype, in_features, out_features = _validated_grouped_native_operands(
        activations, grad_outputs, expert_ids, device,
    )
    if not active:
        return result
    buckets = {}
    for entry in active:
        keep = min(entry[1].shape[0], math.ceil(entry[1].shape[0] * fraction))
        buckets.setdefault(keep, []).append(entry)
    element_bytes = torch.empty((), dtype=dtype).element_size()
    tile_in = min(in_features, _GROUPED_MATRIX_TILE)
    tile_out = min(out_features, _GROUPED_MATRIX_TILE)
    if not tile_in or not tile_out:
        raise ValueError("LRMoE grouped projection dimensions must be nonempty")

    for keep, entries in buckets.items():
        offset = 0
        while offset < len(entries):
            size = min(_GROUPED_BATCH_LIMIT, len(entries) - offset)
            while size:
                group = entries[offset:offset + size]
                index_bytes = size * keep * 8
                product_bytes = 2 * size * tile_in * tile_out * element_bytes
                row_bytes = (size * (tile_in + tile_out) + max(tile_in, tile_out)) * element_bytes
                score_row = (max(in_features, out_features) + 3) * 4
                score_fits = all(
                    _native_rank_plan(x.shape[0], keep, score_row, (size - 1) * keep * 8)
                    is not None for _, x, _ in group
                )
                if (index_bytes + product_bytes + row_bytes <= _GROUPED_STAGING_BYTES
                        and score_fits):
                    break
                size //= 2
            if not size:
                raise ValueError("LRMoE grouped projection exceeds the staging buffer limit")
            selected = []
            for _, x, dy in group:
                selected.append(_rank_native_rows(x, dy, keep, len(selected) * keep * 8))
            # Bounded slices avoid padding experts with different retained counts.
            row_chunk = (_GROUPED_STAGING_BYTES - index_bytes - product_bytes) // row_bytes
            for out_start in range(0, out_features, tile_out):
                out_stop = min(out_features, out_start + tile_out)
                for in_start in range(0, in_features, tile_in):
                    in_stop = min(in_features, in_start + tile_in)
                    total = None
                    for row_start in range(0, keep, row_chunk):
                        row_stop = min(keep, row_start + row_chunk)
                        rows = row_stop - row_start
                        x_batch = torch.empty((size, rows, in_stop - in_start),
                                              device=device, dtype=dtype)
                        dy_batch = torch.empty((size, rows, out_stop - out_start),
                                               device=device, dtype=dtype)
                        for index, (_, x, dy) in enumerate(group):
                            chosen = selected[index][row_start:row_stop]
                            x_batch[index].copy_(x[:, in_start:in_stop].index_select(0, chosen))
                            dy_batch[index].copy_(dy[:, out_start:out_stop].index_select(0, chosen))
                            del chosen
                        product = torch.bmm(dy_batch.transpose(1, 2), x_batch)
                        if total is None:
                            total = product
                        else:
                            total.add_(product)
                        del product, x_batch, dy_batch
                    for index, (expert, _, _) in enumerate(group):
                        result[expert, out_start:out_stop, in_start:in_stop].copy_(total[index])
                    del total
            del selected
            offset += size
    return result


class _NativeGroupedGradient(torch.autograd.Function):
    @staticmethod
    def forward(ctx, weight, expert_ids, fraction, producer_eligible, *operands):
        activations, outputs = operands[::2], operands[1::2]
        ctx.save_for_backward(*(x.to(dtype=y.dtype) for x, y in zip(activations, outputs)))
        ctx.expert_ids = expert_ids
        ctx.fraction = fraction
        ctx.weight_shape = weight.shape
        ctx.weight_dtype = weight.dtype
        ctx.weight_device = weight.device
        ctx.weight = weight
        ctx.producer_registry = None
        if producer_eligible:
            from mirai.core.training.objectives.fp4_training_recipe import (
                current_fp32_gradient_producer_registry,
            )
            registry = current_fp32_gradient_producer_registry()
            if registry is not None:
                ctx.producer_registry = registry
        ctx.set_materialize_grads(False)
        return tuple(outputs)

    @staticmethod
    def backward(ctx, *grad_outputs):
        if torch.is_grad_enabled():
            raise RuntimeError("LRMoE grouped projection supports first-order backward only")
        activations = ctx.saved_tensors
        registry = ctx.producer_registry
        ticket = registry.ticket_for(ctx.weight) if registry is not None else None
        with torch.autocast(device_type=ctx.weight_device.type, enabled=False):
            if ticket is None:
                grad_weight = _grouped_native_weight_gradient(
                    activations, grad_outputs, ctx.expert_ids, ctx.fraction,
                    ctx.weight_shape, ctx.weight_dtype, ctx.weight_device,
                )
            else:
                if ctx.weight.grad is not None:
                    raise RuntimeError("FP4 tiled production requires sole ownership of the weight gradient")
                producer = _GroupedNativeGradientTileProducer(
                    activations, grad_outputs, ctx.expert_ids, ctx.fraction,
                    ctx.weight_shape, ctx.weight_dtype, ctx.weight_device,
                )
                ticket.registry.produce(ticket, producer)
                grad_weight = None
        input_grads = tuple(value for grad in grad_outputs for value in (None, grad))
        return (grad_weight, None, None, None, *input_grads)


def _unselected_squared_norm(x, dy, weight_dtype):
    # For short routes tr((D D^T)(X X^T)) avoids an [out, in] product,
    # falling back to tiled GEMM if catastrophic cancellation is detected.
    if x.shape[0] <= 64 and x.dtype == dy.dtype == weight_dtype and x.dtype in (
        torch.float32, torch.float64,
    ):
        d, a = dy.double(), x.double()
        gd, ga = d @ d.T, a @ a.T
        prod = gd * ga
        gram = prod.sum()
        abs_sum = prod.abs().sum()
        if abs_sum == 0 or (gram > 0 and abs_sum <= gram * 1e6):
            return gram.clamp_min_(0)
    total = x.new_zeros((), dtype=torch.float64)
    for d in dy.split(_GROUPED_MATRIX_TILE, dim=1):
        for a in x.split(_GROUPED_MATRIX_TILE, dim=1):
            tile = _full_native_weight_gradient(a, d, weight_dtype)
            total.add_(tile.double().square().sum())
    return total


def _store_compact_gradient(weight, ids, selected, activations, gradients, fraction):
    from mirai.core.training.optim.selected_expert_plan import CompactExpertGradient, compact_gradient

    previous = compact_gradient(weight)
    if weight.grad is not None or (previous is not None and not previous.cleared):
        raise RuntimeError("Compact expert backward requires an empty gradient slot.")
    selection = tuple(sorted(selected))
    slots = {expert: i for i, expert in enumerate(selection)}
    shape = (len(selection), *weight.shape[1:])
    other = weight.new_zeros((), dtype=torch.float64)
    entries = []
    for expert, x, dy in zip(ids, activations, gradients):
        if dy is None:
            continue
        if expert in slots:
            entries.append((slots[expert], x, dy))
        else:
            other.add_(_unselected_squared_norm(x, dy, weight.dtype))
    if fraction < 1 and weight.is_cuda and entries:
        indices, xs, dys = zip(*entries)
        values = _grouped_native_weight_gradient(
            xs, dys, indices, fraction, shape, weight.dtype, weight.device,
        )
    else:
        values = weight.new_zeros(shape) if previous is None else previous.values
        for slot, x, dy in entries:
            if fraction == 1:
                if x.dtype == weight.dtype:
                    torch.mm(dy.T, x, out=values[slot])
                else:
                    values[slot].copy_(_full_native_weight_gradient(x, dy, weight.dtype))
            elif fraction:
                chosen = _rank_native_rows(x, dy, math.ceil(len(x) * fraction), 0)
                dtype = torch.float64 if x.dtype == torch.float64 else torch.float32
                values[slot].copy_(dy[chosen].to(dtype).T @ x[chosen].to(dtype))
    weight._mirai_compact_gradient = CompactExpertGradient(selection, values, other)


class _NativeMixedGroupedGradient(torch.autograd.Function):
    @staticmethod
    def forward(ctx, weight, expert_ids, selected_ids, fraction, registry, *operands):
        activations, outputs = operands[::2], operands[1::2]
        ctx.save_for_backward(*(x.to(dtype=y.dtype) for x, y in zip(activations, outputs)))
        ctx.weight = weight
        ctx.expert_ids = expert_ids
        ctx.selected_ids = selected_ids
        ctx.fraction = fraction
        ctx.registry = registry
        ctx.policy = current_backward_compaction() if registry is None else None
        ctx.set_materialize_grads(False)
        return tuple(outputs)

    @staticmethod
    def backward(ctx, *grad_outputs):
        if torch.is_grad_enabled():
            raise RuntimeError("LRMoE grouped projection supports first-order backward only")
        activations = ctx.saved_tensors
        weight = ctx.weight
        ticket = ctx.registry.ticket_for(weight) if ctx.registry is not None else None
        with torch.autocast(device_type=weight.device.type, enabled=False):
            if ctx.policy is not None and ctx.policy.bank_uses[id(weight)] == 1:
                _store_compact_gradient(weight, ctx.expert_ids, ctx.selected_ids,
                                        activations, grad_outputs, ctx.fraction)
                grad_weight = None
            elif ticket is not None:
                if weight.grad is not None:
                    raise RuntimeError("FP4 tiled production requires sole ownership of the weight gradient")
                producer = _GroupedNativeGradientTileProducer(
                    activations, grad_outputs, ctx.expert_ids, ctx.fraction,
                    weight.shape, weight.dtype, weight.device, ctx.selected_ids,
                )
                ticket.registry.produce(ticket, producer)
                grad_weight = None
            elif ctx.fraction == 1:
                grad_weight = torch.zeros_like(weight)
                for expert, x, dy in zip(ctx.expert_ids, activations, grad_outputs):
                    if dy is not None:
                        grad_weight[expert].copy_(_full_native_weight_gradient(x, dy, weight.dtype))
            else:
                selected = [(expert, x, dy) for expert, x, dy in
                            zip(ctx.expert_ids, activations, grad_outputs)
                            if expert in ctx.selected_ids]
                grad_weight = _grouped_native_weight_gradient(
                    tuple(x for _, x, _ in selected),
                    tuple(dy for _, _, dy in selected),
                    tuple(expert for expert, _, _ in selected), ctx.fraction,
                    weight.shape, weight.dtype, weight.device,
                )
                for expert, x, dy in zip(ctx.expert_ids, activations, grad_outputs):
                    if expert not in ctx.selected_ids and dy is not None:
                        grad_weight[expert].copy_(_full_native_weight_gradient(x, dy, weight.dtype))
        input_grads = tuple(value for grad in grad_outputs for value in (None, grad))
        return (grad_weight, None, None, None, None, *input_grads)


def _mixed_native_projection_supported(weight, active):
    """Bound explicit saved casts, one full expert dW and its leaf cast."""
    out_features, in_features = weight.shape[1:]
    if (out_features <= 1 or in_features <= 1
            or weight.dtype not in (torch.float16, torch.bfloat16, torch.float32, torch.float64)
            or weight.device.type not in ("cpu", "cuda")
            or any(rows.layout != torch.strided or not rows.is_contiguous()
                   for _, rows in active)):
        return False
    # Eight bytes per element conservatively covers supported execution dtypes.
    # GEMM library workspaces and the existing FP4 accumulator are separate.
    saved_cast_bytes = sum(rows.shape[0] for _, rows in active) * in_features * 8
    matrix_bytes = 2 * out_features * in_features * 8
    tile_bytes = 2 * _GROUPED_PRODUCER_TILE_ELEMENTS * 8
    return saved_cast_bytes + matrix_bytes + tile_bytes <= _GROUPED_STAGING_BYTES


def _validate_native_weight(weight: torch.Tensor) -> None:
    if (not isinstance(weight, torch.nn.Parameter) or not weight.is_leaf
            or not weight.requires_grad or weight.ndim != 3
            or weight.layout != torch.strided or not weight.is_contiguous()
            or weight.numel() == 0 or weight.device.type == "meta"):
        raise ValueError("LRMoE requires resident contiguous trainable expert parameters")
    if getattr(weight, "_backward_hooks", None) or getattr(weight, "_post_accumulate_grad_hooks", None):
        raise ValueError("LRMoE does not support expert parameter gradient hooks")


def _storage_key(weight: torch.Tensor) -> tuple[torch.device, int]:
    return weight.device, weight.untyped_storage().data_ptr()


class NativeExpertCompaction:
    """Native loop execution with compact selected expert weight gradients."""

    requires_native_loop = True
    requires_stable_route_sort = True
    max_routed_rows = 1_048_576
    max_rows_per_expert = 131_072

    def __init__(self, bank: NativeExpertBank, *, supports_compact=False) -> None:
        self.supports_compact = supports_compact
        self.bank = bank
        self._locations = tuple((w.device, w.dtype, _storage_key(w)) for w in bank.weights)

    def _validate_owner(self, owner) -> None:
        weights = tuple(getattr(owner, name, None) for name in ("w1", "w2", "w3"))
        if any(actual is not expected for actual, expected in zip(weights, self.bank.weights)):
            raise RuntimeError("LRMoE expert parameter ownership changed")
        for weight, location in zip(weights, self._locations):
            _validate_native_weight(weight)
            if (weight.device, weight.dtype, _storage_key(weight)) != location:
                raise RuntimeError("LRMoE expert parameter residency or dtype changed")

    @staticmethod
    def _grouped_cuda(tokens):
        return tokens.device.type == "cuda"

    @staticmethod
    def _run_grouped(owner, splits, selected, fraction, *, compact=False):
        active = [(expert, rows) for expert, rows in enumerate(splits) if rows.numel()]
        if not active:
            return splits[0].new_zeros((0, owner.w2.shape[1]))
        from mirai.core.training.objectives.fp4_training_recipe import (
            current_fp32_gradient_producer_registry,
        )
        registry = current_fp32_gradient_producer_registry()
        mixed = (any(expert in selected for expert, _ in active)
                 and any(expert not in selected for expert, _ in active))
        mixed_weights = {
            id(weight) for weight in (owner.w1, owner.w2, owner.w3)
            if compact or (mixed and registry is not None and registry.ticket_for(weight) is not None
                           and _mixed_native_projection_supported(weight, active))
        }
        gates, ups = [], []
        for expert, rows in active:
            w1, w3 = owner.w1[expert], owner.w3[expert]
            if expert in selected or id(owner.w1) in mixed_weights:
                w1 = w1.detach()
            if expert in selected or id(owner.w3) in mixed_weights:
                w3 = w3.detach()
            gates.append(rows @ w1.transpose(-2, -1))
            ups.append(rows @ w3.transpose(-2, -1))

        producer_eligible = all(expert in selected for expert, _ in active)

        def bind(weight, inputs, outputs):
            mixed_weight = id(weight) in mixed_weights
            positions = [i for i, (expert, _) in enumerate(active)
                         if mixed_weight or expert in selected]
            if not positions:
                return outputs
            ids = tuple(active[i][0] for i in positions)
            operands = tuple(value for i in positions for value in (inputs[i], outputs[i]))
            if mixed_weight:
                replaced = _NativeMixedGroupedGradient.apply(
                    weight, ids, selected, fraction, registry, *operands,
                )
            else:
                replaced = _NativeGroupedGradient.apply(weight, ids, fraction, producer_eligible, *operands)
            for position, output in zip(positions, replaced):
                outputs[position] = output
            return outputs

        inputs = [rows for _, rows in active]
        gates = bind(owner.w1, inputs, gates)
        ups = bind(owner.w3, inputs, ups)
        hidden = [F.silu(gate) * up for gate, up in zip(gates, ups)]
        outputs = []
        for (expert, _), rows in zip(active, hidden):
            weight = owner.w2[expert]
            if expert in selected or id(owner.w2) in mixed_weights:
                weight = weight.detach()
            outputs.append(rows @ weight.transpose(-2, -1))
        return torch.cat(bind(owner.w2, hidden, outputs), dim=0)

    def run_for_loop(self, owner, tokens, counts, *, route_token_indices=None):
        del route_token_indices
        self._validate_owner(owner)
        if (tokens.ndim != 2 or counts.ndim != 1 or counts.device != tokens.device
                or tokens.device != self.bank.weights[0].device
                or counts.numel() != int(owner.num_experts)
                or counts.dtype not in (torch.int32, torch.int64)):
            raise ValueError("LRMoE native loop requires valid routed expert counts")
        count_list = counts.detach().cpu().tolist()
        if (any(count < 0 or count > self.max_rows_per_expert for count in count_list)
                or sum(count_list) != tokens.shape[0]
                or tokens.shape[0] > self.max_routed_rows):
            raise ValueError("LRMoE native routed row limit or counts exceeded")
        policy = current_backward_compaction()
        training = owner.training and torch.is_grad_enabled()
        if training:
            if policy is None or policy.mode != "lrmoe":
                raise RuntimeError("LRMoE native experts require the training-step context")
            policy.projections += 1
        fraction = policy.effective_fraction if training else 1.0
        selected = frozenset(self.bank.selected_ids)
        splits = torch.split(tokens, count_list, dim=0)
        if torch.is_grad_enabled() and tokens.numel():
            from mirai.core.training.objectives.fp4_training_recipe import (
                current_fp32_gradient_producer_registry,
            )
            registry = current_fp32_gradient_producer_registry()
            if registry is not None:
                for weight in self.bank.weights:
                    registry.note_projection(weight)
            elif (training and self.supports_compact and policy.compact_selected
                  and len(selected) < len(splits)):
                for weight in self.bank.weights:
                    policy.bank_uses[id(weight)] = policy.bank_uses.get(id(weight), 0) + 1
                return self._run_grouped(owner, splits, selected, fraction, compact=True)
        if training and fraction < 1 and self._grouped_cuda(tokens):
            return self._run_grouped(owner, splits, selected, fraction)

        def linear(x, weight, expert):
            row = weight[expert]
            if expert not in selected or fraction == 1:
                return x @ row.transpose(-2, -1)
            output = x @ row.detach().transpose(-2, -1)
            return _ParameterGradient.apply(output, x, row, fraction)

        outputs = []
        for expert, rows in enumerate(splits):
            if rows.numel() == 0:
                continue
            hidden = F.silu(linear(rows, owner.w1, expert))
            hidden = hidden * linear(rows, owner.w3, expert)
            outputs.append(linear(hidden, owner.w2, expert))
        return torch.cat(outputs, dim=0) if outputs else tokens.new_zeros(tokens.shape)


def bind_native_expert_compaction(
    optimizer, banks: Mapping[str, NativeExpertBank],
) -> dict[str, NativeExpertCompaction]:
    """Bind every optimizer expert region to one native bank without aliases."""
    from mirai.core.training.optim.gradient_buffer import optimizer_gradient_buffer
    from mirai.core.training.optim.selected_expert_plan import CompactExpertRegionMixin, SelectedExpertRegionOwner

    if not isinstance(optimizer, SelectedExpertRegionOwner):
        raise ValueError("LRMoE native experts require a selected-expert optimizer")
    if optimizer_gradient_buffer(optimizer) is not None:
        raise ValueError("LRMoE native experts do not support prepared gradient buffers")
    regions = optimizer.selected_expert_regions()
    region_map = {id(region.parameter): region for region in regions}
    if not banks or not regions or len(region_map) != len(regions):
        raise ValueError("LRMoE native expert optimizer regions must be unique and nonempty")
    parameters = [p for group in optimizer.param_groups for p in group["params"]]
    if len({id(parameter) for parameter in parameters}) != len(parameters):
        raise ValueError("LRMoE optimizer parameters must be unique")
    by_storage = {}
    for parameter in parameters:
        if parameter.numel() and parameter.device.type != "meta":
            key = _storage_key(parameter)
            by_storage.setdefault(key, []).append(parameter)
    seen = set()
    executors = {}
    for name, bank in banks.items():
        ids = bank.selected_ids
        if (not name or not ids or tuple(sorted(set(ids))) != ids
                or len(bank.weights) != 3):
            raise ValueError("LRMoE native bank has an invalid expert selection")
        for weight in bank.weights:
            _validate_native_weight(weight)
            region = region_map.get(id(weight))
            if (region is None or region.parameter is not weight
                    or tuple(region.expert_ids) != ids or ids[0] < 0
                    or ids[-1] >= weight.shape[0] or id(weight) in seen
                    or len(by_storage.get(_storage_key(weight), ())) != 1):
                raise ValueError("LRMoE native bank disagrees with optimizer ownership or aliases")
            seen.add(id(weight))
        if len({(weight.device, weight.dtype) for weight in bank.weights}) != 1:
            raise ValueError("LRMoE native bank parameters must share device and dtype")
        w1, w2, w3 = bank.weights
        if w1.shape != w3.shape or tuple(w2.shape) != (w1.shape[0], w1.shape[2], w1.shape[1]):
            raise ValueError("LRMoE native expert projection dimensions do not match")
        executors[name] = NativeExpertCompaction(
            bank, supports_compact=isinstance(optimizer, CompactExpertRegionMixin),
        )
    if seen != set(region_map):
        raise ValueError("LRMoE native banks must cover every optimizer expert region")
    return executors


class _TokenGradient(torch.autograd.Function):
    @staticmethod
    def forward(ctx, prediction, mask):
        ctx.save_for_backward(mask)
        return prediction

    @staticmethod
    def backward(ctx, grad_output):
        (mask,) = ctx.saved_tensors
        return torch.where(mask, grad_output, torch.zeros_like(grad_output)), None


def select_velocity_tokens(prediction: torch.Tensor, fraction: float) -> torch.Tensor:
    """Preserve the forward tensor while retaining evenly spaced loss positions."""
    if not math.isfinite(fraction) or not 0 <= fraction <= 1:
        raise ValueError("fraction must be in [0, 1]")
    if prediction.ndim < 3:
        raise ValueError("token selection requires prediction [batch, channels, ...positions]")
    if fraction == 1:
        return prediction
    positions = math.prod(prediction.shape[2:])
    keep = min(positions, math.ceil(positions * fraction))
    mask = torch.zeros((positions,), device=prediction.device, dtype=torch.bool)
    if keep:
        indices = torch.arange(keep, device=prediction.device) * positions // keep
        mask[indices] = True
    mask = mask.reshape((1, 1, *prediction.shape[2:]))
    return _TokenGradient.apply(prediction, mask)


__all__ = ["BackwardCompaction", "NativeExpertBank", "NativeExpertCompaction",
           "active_backward_compaction", "bind_native_expert_compaction", "compacted_linear",
           "current_backward_compaction", "grouped_weight_gradient", "select_velocity_tokens"]
