# SPDX-License-Identifier: Apache-2.0
"""Grouped-GEMM backend registry: a role-aware selection + probe layer that sits
BELOW ``memory.moe_dispatch``.

Where ``moe_dispatch`` picks the whole dispatch strategy (vectorized / legacy /
triton / triton_persistent), this registry names the underlying GEMM PRIMITIVE
for the three matmul roles of a routed-expert MLP independently:

* ``forward``   -- the expert weight matmul in the forward pass,
* ``dx``        -- the input-gradient matmul in backward,
* ``dw``        -- the adapter (LoRA) weight-gradient matmul.

Backends (``MOE_GEMM_BACKENDS``):

* ``bmm``           -- padded ``torch.bmm`` (device-agnostic).
* ``persistent``    -- the vendored sorted-contiguous persistent Triton kernel
                       (CUDA + Triton + SM80+).
* ``torch_grouped`` -- the public ``torch.nn.functional.grouped_mm`` op (probed;
                       falls back to the private ``torch._grouped_mm`` when the
                       public name is absent). BF16 CUDA SM80+ jagged-offset
                       contract, plus a 16-byte operand stride precondition
                       checked by :func:`grouped_mm_stride_violation` and a
                       1024-group per-call cap handled by
                       :func:`run_grouped_mm`.
* ``deepgemm_fp8``  -- native M-grouped DeepGEMM forward for block-scaled FP8
                       experts (CUDA SM90; optional external dependency).

``auto`` delegates primitive selection to ``moe_dispatch``. An explicit backend
selection validates availability on the target device and raises when its
requirements are not met. A role-specific config selection takes precedence
over the shared backend.

This module is self-contained on purpose: it depends only on ``torch`` and (lazily)
on the active :class:`MoEOptimizationPolicy` published by the trainer runtime, so
it never imports a sibling feature-owner module and never reaches up into
``mirai.config`` / ``mirai.core.models`` / ``mirai.core.training``.
"""

from __future__ import annotations

import importlib.util
from dataclasses import dataclass
from typing import Callable, Optional, Sequence

try:
    import torch
except ModuleNotFoundError:  # pragma: no cover - torch-less static analysis
    torch = None  # type: ignore[assignment]


MOE_GEMM_BACKENDS = (
    "auto", "bmm", "persistent", "torch_grouped", "deepgemm_fp8",
    "scaled_mm_fp8", "scaled_mm_fp4", "triton_nf4_w4a16", "grouped_fp8_fp4_ref", "sm120_grouped_fp8_fp4", "sm120_flashinfer_mxfp8_mxfp4", "sm120_flashinfer_nvfp4", "sharq_nvfp4_sm120", "sharq_nvfp4_dense_sm120", "sharq_nvfp4_sparse_triton_sm120", "sharq_nvfp4_cusparselt_sm120", "w4a16_triton", "sm120_fp8_dx", "sm120_nvfp4_dx",
)
FORWARD_ONLY_BACKENDS = frozenset({
    "deepgemm_fp8",
    "scaled_mm_fp8",
    "scaled_mm_fp4",
    "triton_nf4_w4a16",
    "grouped_fp8_fp4_ref",
    "sm120_grouped_fp8_fp4",
    "sm120_flashinfer_mxfp8_mxfp4",
    "sm120_flashinfer_nvfp4",
    "sharq_nvfp4_sm120",
    "sharq_nvfp4_dense_sm120",
    "sharq_nvfp4_sparse_triton_sm120",
    "sharq_nvfp4_cusparselt_sm120",
})
DX_ONLY_BACKENDS = frozenset({"w4a16_triton", "sm120_fp8_dx", "sm120_nvfp4_dx"})
MOE_GEMM_ROLES = ("forward", "dx", "dw")

_DX_KERNEL_CALL_COUNTS: dict[str, int] = {}


def record_dx_kernel_call(backend: str, count: int = 1) -> None:
    """Record a verified dX kernel dispatch for contract/probe observability."""
    name = str(backend).strip().lower()
    _DX_KERNEL_CALL_COUNTS[name] = _DX_KERNEL_CALL_COUNTS.get(name, 0) + int(count)


def get_dx_kernel_call_counts() -> dict[str, int]:
    """Return a snapshot of verified dX kernel dispatch counts."""
    return dict(_DX_KERNEL_CALL_COUNTS)


def reset_dx_kernel_call_counts() -> None:
    """Reset verified dX kernel dispatch counters."""
    _DX_KERNEL_CALL_COUNTS.clear()

# Accepted spellings that normalize onto a canonical backend name. Kept small and
# unambiguous; the canonical names themselves always round-trip.
_ALIASES = {
    "": "auto",
    "default": "auto",
    "padded": "bmm",
    "vectorized": "bmm",
    "sorted": "persistent",
    "sorted_contiguous": "persistent",
    "grouped_mm": "torch_grouped",
    "torch_grouped_mm": "torch_grouped",
    "public": "torch_grouped",
    "deepgemm": "deepgemm_fp8",
}


def normalize_moe_gemm_backend(value: str | None) -> str:
    """Normalize the MAIN backend key (``memory.moe_gemm_backend``).

    Empty / unset resolves to ``auto`` (the default dispatch behavior).
    Raises ``ValueError`` on an unknown name.
    """
    text = str(value if value is not None else "auto").strip().lower()
    text = _ALIASES.get(text, text)
    if text not in MOE_GEMM_BACKENDS:
        raise ValueError(
            "memory.moe_gemm_backend must be one of: "
            + ", ".join(MOE_GEMM_BACKENDS)
            + "."
        )
    return text


def normalize_moe_gemm_role_backend(value: str | None) -> str:
    """Normalize a PER-ROLE override key.

    An empty string means "inherit the main key" and is returned as ``""``. Any
    other value is normalized like the main key (``auto`` is allowed and pins the
    role to auto even when the main key is explicit).
    """
    text = str(value if value is not None else "").strip().lower()
    if text in ("", "inherit"):
        return ""
    text = _ALIASES.get(text, text)
    if text not in MOE_GEMM_BACKENDS:
        raise ValueError(
            "memory.moe_gemm_backend_<role> must be '' (inherit) or one of: "
            + ", ".join(MOE_GEMM_BACKENDS)
            + "."
        )
    return text


# ---------------------------------------------------------------------------
# Probes (torch build + device arch only; no vendored-kernel compile here)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class BackendProbe:
    """One backend's availability verdict plus a human-readable reason."""

    name: str
    available: bool
    reason: str


def _triton_importable() -> bool:
    return importlib.util.find_spec("triton") is not None


def _triton_gluon_importable() -> bool:
    if not _triton_importable():
        return False
    try:
        from triton.experimental import gluon  # noqa: F401
        from triton.experimental.gluon import language  # noqa: F401
    except (ImportError, OSError):
        return False
    return True


def grouped_mm_op():
    """Return the grouped-mm callable, preferring the PUBLIC name.

    ``torch.nn.functional.grouped_mm`` is the public probe target; when it is
    absent the private ``torch._grouped_mm`` is used as a fallback. Returns
    ``None`` when neither exists (older torch).
    """
    if torch is None:
        return None
    functional = getattr(getattr(torch, "nn", None), "functional", None)
    public = getattr(functional, "grouped_mm", None) if functional is not None else None
    if callable(public):
        return public
    private = getattr(torch, "_grouped_mm", None)
    return private if callable(private) else None


def torch_grouped_public_available() -> bool:
    """Whether the PUBLIC ``torch.nn.functional.grouped_mm`` name exists."""
    if torch is None:
        return False
    functional = getattr(getattr(torch, "nn", None), "functional", None)
    return callable(getattr(functional, "grouped_mm", None))


def scaled_addmm_available(device=None) -> bool:
    """Whether the optional CUDA row-scaled FP8 residual path can be attempted."""
    if torch is None or not bool(getattr(_active_policy(), "pytorch_scaled_addmm", False)):
        return False
    functional = getattr(getattr(torch, "nn", None), "functional", None)
    scaling = getattr(functional, "ScalingType", None)
    return bool(
        callable(getattr(functional, "scaled_addmm", None))
        and getattr(scaling, "RowWise", None) is not None
        and device is not None and getattr(device, "type", None) == "cuda"
        and getattr(torch.version, "hip", None) is None
        and (_cuda_capability(device) or (0, 0)) >= (9, 0)
    )


def _cuda_capability(device=None) -> Optional[tuple[int, int]]:
    if torch is None or not torch.cuda.is_available():
        return None
    try:
        index = (
            device.index
            if device is not None and getattr(device, "type", None) == "cuda"
            else None
        )
        major, minor = torch.cuda.get_device_capability(index)
        return int(major), int(minor)
    except Exception:  # pragma: no cover - defensive
        return None


def _requires_cuda_sm80(name: str, device, *, label: str) -> BackendProbe:
    """Shared availability check for the two CUDA SM80+ grouped backends."""
    if device is not None and getattr(device, "type", None) != "cuda":
        return BackendProbe(name, False, f"{label} requires a CUDA device")
    if not torch.cuda.is_available():
        return BackendProbe(name, False, f"{label} requires CUDA")
    capability = _cuda_capability(device)
    if capability is not None and capability[0] < 8:
        return BackendProbe(
            name,
            False,
            f"{label} requires SM80+, found SM{capability[0]}{capability[1]}",
        )
    return BackendProbe(name, True, label)


def probe_backend(name: str, *, device=None) -> BackendProbe:
    """Resolve whether ``name`` can run on ``device`` (or, if ``device`` is None,
    on this host in principle). Never raises; returns a :class:`BackendProbe`."""
    name = normalize_moe_gemm_backend(name)
    if torch is None:
        return BackendProbe(name, False, "torch is not importable")
    if name == "auto":
        return BackendProbe(
            "auto", True, "auto inherits the active moe_dispatch selection"
        )
    if name == "bmm":
        return BackendProbe("bmm", True, "torch.bmm padded primitive (device-agnostic)")
    if name == "grouped_fp8_fp4_ref":
        return BackendProbe(name, True, "routed MXFP8-by-FP4 reference")
    if name == "sharq_nvfp4_dense_sm120":
        if device is not None and getattr(device, "type", None) != "cuda":
            return BackendProbe(name, False, "sharq_nvfp4_dense_sm120 requires a CUDA device")
        if _cuda_capability(device) != (12, 0):
            return BackendProbe(name, False, "sharq_nvfp4_dense_sm120 requires CUDA SM120")
        if (not callable(getattr(torch, "_scaled_mm", None))
                or not all(getattr(torch, dtype, None) is not None for dtype in ("float4_e2m1fn_x2", "float8_e4m3fn"))):
            return BackendProbe(name, False, "sharq_nvfp4_dense_sm120 requires PyTorch packed E2M1 and E4M3 scaled matmul")
        return BackendProbe(name, True, "SM120 dense NVFP4 scaled matmul; operator compatibility is validated on use")
    if name == "sharq_nvfp4_sparse_triton_sm120":
        if device is not None and getattr(device, "type", None) != "cuda":
            return BackendProbe(name, False, "sharq_nvfp4_sparse_triton_sm120 requires a CUDA device")
        if _cuda_capability(device) != (12, 0):
            return BackendProbe(name, False, "sharq_nvfp4_sparse_triton_sm120 requires CUDA SM120")
        residual_probe = probe_backend("sharq_nvfp4_dense_sm120", device=device)
        if not residual_probe.available:
            return BackendProbe(
                name, False,
                "sharq_nvfp4_sparse_triton_sm120 requires the dense residual path: "
                + residual_probe.reason,
            )
        if importlib.util.find_spec("triton") is None:
            return BackendProbe(name, False, "sharq_nvfp4_sparse_triton_sm120 requires an importable triton package")
        return BackendProbe(name, True, "SM120 sparse Triton product and dense NVFP4 residual available; pair48 geometry is validated on use")
    if name == "sharq_nvfp4_cusparselt_sm120":
        if device is not None and getattr(device, "type", None) != "cuda":
            return BackendProbe(name, False, "sharq_nvfp4_cusparselt_sm120 requires a CUDA device")
        if _cuda_capability(device) != (12, 0):
            return BackendProbe(name, False, "sharq_nvfp4_cusparselt_sm120 requires CUDA SM120")
        residual_probe = probe_backend("sharq_nvfp4_dense_sm120", device=device)
        if not residual_probe.available:
            return BackendProbe(
                name, False,
                "sharq_nvfp4_cusparselt_sm120 requires the dense residual path: "
                + residual_probe.reason,
            )
        try:
            from mirai.core.models.compressed_weights.quantization.sharq_cusparselt_runtime import (
                sharq_cusparselt_status,
            )

            available, reason = sharq_cusparselt_status(
                device if device is not None else torch.device("cuda")
            )
        except Exception as exc:
            return BackendProbe(
                name,
                False,
                f"sharq_nvfp4_cusparselt_sm120 status probe failed: {exc}",
            )
        if not available:
            return BackendProbe(
                name,
                False,
                reason or "sharq_nvfp4_cusparselt_sm120 is unavailable",
            )
        return BackendProbe(
            name,
            True,
            "SM120 cuSPARSELt pair48 sparse product and dense NVFP4 residual available; geometry is validated on use",
        )
    if name == "sharq_nvfp4_sm120":
        if device is not None and getattr(device, "type", None) != "cuda":
            return BackendProbe(name, False, "sharq_nvfp4_sm120 requires a CUDA device")
        if _cuda_capability(device) != (12, 0):
            return BackendProbe(name, False, "sharq_nvfp4_sm120 requires CUDA SM120")
        if importlib.util.find_spec("mirai_sharq_provider") is None:
            return BackendProbe(
                name, False,
                "sharq_nvfp4_sm120 requires mirai_sharq_provider.prepared_nvfp4_v1 "
                "or the legacy grouped_nvfp4_v1 entrypoint; "
                "official sharq_ops fused preparation uses different activation quantization "
                "and its sparse GEMM rounds to BF16 before the residual",
            )
        return BackendProbe(name, True, "SM120 SharQ provider detected; geometry is validated on use")
    if name == "sm120_grouped_fp8_fp4":
        if device is not None and getattr(device, "type", None) != "cuda":
            return BackendProbe(name, False, "sm120_grouped_fp8_fp4 requires a CUDA device")
        if _cuda_capability(device) != (12, 0):
            return BackendProbe(name, False, "sm120_grouped_fp8_fp4 requires CUDA SM120")
        cutlass_available = importlib.util.find_spec("cutlass") is not None
        gluon_available = _triton_gluon_importable()
        if not cutlass_available and not gluon_available:
            return BackendProbe(
                name, False,
                "sm120_grouped_fp8_fp4 requires CUTLASS Operator API or Triton Gluon",
            )
        providers = "CUTLASS" if cutlass_available else "Triton Gluon"
        if cutlass_available and gluon_available:
            providers = "CUTLASS or Triton Gluon"
        return BackendProbe(
            name, True,
            f"SM120 and {providers} detected; weight-format support is validated at execution",
        )
    if name in {"sm120_flashinfer_mxfp8_mxfp4", "sm120_flashinfer_nvfp4"}:
        if device is not None and getattr(device, "type", None) != "cuda":
            return BackendProbe(name, False, f"{name} requires a CUDA device")
        if _cuda_capability(device) != (12, 0):
            return BackendProbe(name, False, f"{name} requires CUDA SM120")
        if importlib.util.find_spec("flashinfer") is None:
            return BackendProbe(name, False, f"{name} requires FlashInfer 0.7.6")
        return BackendProbe(name, True, "FlashInfer detected; version and exact operator are checked on use")
    if name in {"persistent", "triton_nf4_w4a16", "w4a16_triton"}:
        if name == "triton_nf4_w4a16":
            label = "fused Triton NF4 W4A16"
        elif name == "w4a16_triton":
            label = "fused Triton W4A16 dX backward"
        else:
            label = "vendored sorted-contiguous persistent grouped GEMM"
        probe = _requires_cuda_sm80(name, device, label=label)
        if not probe.available:
            return probe
        if not _triton_importable():
            return BackendProbe(
                name, False, f"{name} requires an importable triton"
            )
        return probe
    if name == "deepgemm_fp8":
        if importlib.util.find_spec("deep_gemm") is None:
            return BackendProbe(name, False, "deepgemm_fp8 requires an importable deep_gemm")
        if device is not None and getattr(device, "type", None) != "cuda":
            return BackendProbe(name, False, "deepgemm_fp8 requires a CUDA device")
        if not torch.cuda.is_available():
            return BackendProbe(name, False, "deepgemm_fp8 requires CUDA")
        capability = _cuda_capability(device)
        if capability is not None and capability[0] != 9:
            return BackendProbe(
                name,
                False,
                "deepgemm_fp8 requires SM90, found "
                f"SM{capability[0]}{capability[1]}",
            )
        return BackendProbe(name, True, "DeepGEMM M-grouped block-scaled FP8")
    if name == "sm120_nvfp4_dx":
        fp8 = probe_backend("sm120_fp8_dx", device=device)
        if not fp8.available:
            return BackendProbe(name, False, fp8.reason)
        if not hasattr(torch, "float4_e2m1fn_x2"):
            return BackendProbe(name, False, "SM120 NVFP4 requires PyTorch packed E2M1 support")
        return BackendProbe(name, True, "SM120 NVFP4 scaled matmul")
    if name == "sm120_fp8_dx":
        if not callable(getattr(torch, "_scaled_mm", None)) or not hasattr(torch, "float8_e4m3fn"):
            return BackendProbe(name, False, "sm120_fp8_dx requires PyTorch FP8 scaled matmul")
        if device is not None and getattr(device, "type", None) != "cuda":
            return BackendProbe(name, False, "sm120_fp8_dx requires a CUDA device")
        capability = _cuda_capability(device)
        if capability != (12, 0):
            return BackendProbe(name, False, "sm120_fp8_dx requires CUDA SM120")
        return BackendProbe(name, True, "SM120 tiled FP8 E4M3 dX with FP32 accumulation")
    if name == "scaled_mm_fp8":
        if not callable(getattr(torch, "_scaled_mm", None)) or not hasattr(torch, "float8_e4m3fn"):
            return BackendProbe(name, False, "scaled_mm_fp8 requires PyTorch FP8 scaled matmul")
        if device is not None and getattr(device, "type", None) != "cuda":
            return BackendProbe(name, False, "scaled_mm_fp8 requires a CUDA device")
        capability = _cuda_capability(device)
        if capability is None or capability < (8, 9):
            return BackendProbe(name, False, "scaled_mm_fp8 requires CUDA SM89 or newer")
        return BackendProbe(name, True, "PyTorch FP8 scaled matmul with FP32 accumulation")
    if name == "scaled_mm_fp4":
        if not callable(getattr(torch, "_scaled_mm", None)) or not hasattr(torch, "float4_e2m1fn_x2"):
            return BackendProbe(name, False, "scaled_mm_fp4 requires PyTorch packed E2M1 support")
        if device is not None and getattr(device, "type", None) != "cuda":
            return BackendProbe(name, False, "scaled_mm_fp4 requires a CUDA device")
        capability = _cuda_capability(device)
        if capability is None or capability[0] not in {10, 12}:
            return BackendProbe(name, False, "scaled_mm_fp4 requires Blackwell CUDA (SM10x or SM12x)")
        return BackendProbe(name, True, "Blackwell block-scaled FP4 matmul")
    # torch_grouped
    if grouped_mm_op() is None:
        return BackendProbe(
            name,
            False,
            "torch.nn.functional.grouped_mm / torch._grouped_mm is unavailable in "
            "this torch build",
        )
    if device is not None and getattr(device, "type", None) != "cuda":
        return BackendProbe(name, False, "torch grouped_mm requires a CUDA device")
    if not torch.cuda.is_available():
        return BackendProbe(name, False, "torch grouped_mm requires CUDA")
    # The PUBLIC torch.nn.functional.grouped_mm documents a BF16 SM80+ contract;
    # The private ``torch._grouped_mm`` surface is restricted to SM90 because it
    # has no stable public compatibility contract.
    public = torch_grouped_public_available()
    min_major = 8 if public else 9
    arch_label = "SM80+ (public grouped_mm)" if public else "SM90+ (private torch._grouped_mm)"
    capability = _cuda_capability(device)
    if capability is not None and capability[0] < min_major:
        return BackendProbe(
            name,
            False,
            f"torch grouped_mm requires {arch_label}, found "
            f"SM{capability[0]}{capability[1]}",
        )
    surface = (
        "public torch.nn.functional.grouped_mm"
        if public
        else "torch._grouped_mm (private fallback, SM90+)"
    )
    return BackendProbe(name, True, surface)


# ---------------------------------------------------------------------------
# Operand layout precondition (pure; never executes the op)
# ---------------------------------------------------------------------------


# ``torch._grouped_mm`` requires one of each operand's two innermost dimensions
# to be contiguous and the other one's stride to be a multiple of 16 BYTES, so
# the element count that satisfies it depends on the dtype (8 for BF16, 4 for
# FP32). The op raises ``RuntimeError: strides should be multiple of 16 bytes``
# when the precondition does not hold; this predicate decides it in advance.
GROUPED_MM_ALIGNMENT_BYTES = 16


@dataclass(frozen=True)
class GroupedMMOperand:
    """One operand's layout exactly as ``torch grouped_mm`` will receive it."""

    label: str
    sizes: tuple[int, ...]
    strides: tuple[int, ...]
    element_size: int


def grouped_mm_operand(tensor, *, label: str) -> GroupedMMOperand:
    """Capture ``tensor``'s layout, including a non-contiguous transposed view."""
    return GroupedMMOperand(
        label=label,
        sizes=tuple(int(value) for value in tensor.shape),
        strides=tuple(int(value) for value in tensor.stride()),
        element_size=int(tensor.element_size()),
    )


def grouped_mm_row_operand(
    *, label: str, columns: int, element_size: int
) -> GroupedMMOperand:
    """Layout of a contiguous ``[tokens, columns]`` activation operand.

    The token count never reaches the stride check: a contiguous 2-D activation
    has strides ``(columns, 1)`` for any row count, so ``columns`` alone decides
    alignment.
    """
    columns = int(columns)
    return GroupedMMOperand(
        label=label,
        sizes=(1, columns),
        strides=(columns, 1),
        element_size=int(element_size),
    )


def grouped_mm_stride_violation(operand: GroupedMMOperand) -> Optional[str]:
    """Return ``None`` when ``operand`` satisfies the stride precondition.

    Otherwise return a message naming the operand, its strides in elements and
    in bytes, and the 16-byte requirement. This mirrors the ATen check that one
    of the two innermost dimensions is unit-strided while the other carries a
    stride that is a whole number of 16-byte blocks.
    """
    sizes = operand.sizes
    strides = operand.strides
    if len(sizes) < 2 or len(strides) != len(sizes):
        return (
            f"{operand.label} must be at least 2-D for torch grouped_mm; got "
            f"sizes {sizes} and strides {strides}."
        )
    element_size = max(1, int(operand.element_size))
    alignment = max(1, GROUPED_MM_ALIGNMENT_BYTES // element_size)
    if strides[-2] == 1 and strides[-1] >= max(1, sizes[-2]):
        checked, dim = strides[-1], len(sizes) - 1
    elif strides[-1] == 1 and strides[-2] >= max(1, sizes[-1]):
        checked, dim = strides[-2], len(sizes) - 2
    else:
        return (
            f"{operand.label} with sizes {sizes} and strides {strides} has no "
            "unit-strided innermost dimension, which torch grouped_mm rejects."
        )
    if checked % alignment == 0:
        return None
    return (
        f"{operand.label} with sizes {sizes} and strides {strides} carries "
        f"stride {checked} on dim {dim}, i.e. {checked * element_size} bytes for "
        f"{element_size}-byte elements; torch grouped_mm requires every operand "
        f"stride to be a multiple of {GROUPED_MM_ALIGNMENT_BYTES} bytes "
        f"({alignment} elements for this dtype)."
    )


def grouped_mm_stride_violations(
    operands: "tuple[GroupedMMOperand, ...] | list[GroupedMMOperand]",
) -> tuple[str, ...]:
    """Every distinct precondition failure across ``operands``, in order."""
    violations: list[str] = []
    for operand in operands:
        reason = grouped_mm_stride_violation(operand)
        if reason is not None and reason not in violations:
            violations.append(reason)
    return tuple(violations)


# ---------------------------------------------------------------------------
# Group-count precondition (the op caps the number of groups per call)
# ---------------------------------------------------------------------------


# ``torch grouped_mm`` processes strictly fewer than 1024 groups in a single
# call: despite the ATen message ``RuntimeError: Can't process more than 1024
# groups``, the check rejects 1024 itself (PyTorch grouped_mm requires fewer
# than 1024 groups per call). A packed MoE layer that flattens a
# second axis onto the group axis (e.g. head * num_experts) exceeds it, so
# every call site routes through :func:`run_grouped_mm`, which splits the work
# into contiguous group segments. The limit is a property of the primitive, not
# of any one consumer, so it lives beside the primitive.
GROUPED_MM_MAX_GROUPS = 1023


@dataclass(frozen=True)
class GroupedMMSegment:
    """One contiguous group range and the sorted row range it owns.

    ``group_start``/``group_stop`` index the leading (group) axis of the packed
    weight; ``row_start``/``row_stop`` index the sorted activation rows. The two
    agree only because the jagged-offset contract requires rows to be sorted by
    group, so every group's rows are contiguous and a group range owns one row
    range.
    """

    group_start: int
    group_stop: int
    row_start: int
    row_stop: int

    @property
    def group_count(self) -> int:
        return self.group_stop - self.group_start

    @property
    def row_count(self) -> int:
        return self.row_stop - self.row_start


def grouped_mm_segments(
    boundaries: Sequence[int],
    *,
    max_groups: int = GROUPED_MM_MAX_GROUPS,
) -> tuple[GroupedMMSegment, ...]:
    """Split cumulative group ``boundaries`` into segments of ``max_groups``.

    ``boundaries[g]`` is the exclusive END row of group ``g`` in the sorted
    layout, i.e. exactly the ``offs`` tensor grouped_mm receives. A group count
    at or below the limit yields a single segment covering everything, so the
    unchunked call stays the fast path. Empty groups (repeated boundary values)
    are carried unchanged, including across a segment split.
    """
    if max_groups < 1:
        raise ValueError("max_groups must be at least 1.")
    ends = [int(value) for value in boundaries]
    previous = 0
    for index, value in enumerate(ends):
        if value < previous:
            raise ValueError(
                "grouped_mm offsets must be non-decreasing cumulative row ends; "
                f"entry {index} is {value} after {previous}."
            )
        previous = value
    segments: list[GroupedMMSegment] = []
    for start in range(0, len(ends), max_groups):
        stop = min(start + max_groups, len(ends))
        segments.append(
            GroupedMMSegment(
                group_start=start,
                group_stop=stop,
                row_start=ends[start - 1] if start > 0 else 0,
                row_stop=ends[stop - 1],
            )
        )
    return tuple(segments)


def run_grouped_mm(
    op: Callable,
    lhs,
    weight,
    offsets,
    *,
    max_groups: int = GROUPED_MM_MAX_GROUPS,
):
    """Execute ``op(lhs, weight, offs=offsets)`` within the group-count limit.

    ``weight`` is ``[groups, K, N]`` (a transposed VIEW for the dX role, which
    slicing along the group axis preserves: per-operand strides do not change,
    so the 16-byte stride precondition is decided identically for a segment and
    for the whole call). When the group count fits, ``op`` is called once and
    nothing is allocated. Otherwise each segment receives its own contiguous row
    slice of ``lhs``, its own slice of ``weight``, and its offsets rebased to
    segment-local zero; the segment outputs concatenate back into the original
    row order.
    """
    groups = int(weight.shape[0])
    if max_groups < 1:
        raise ValueError("max_groups must be at least 1.")
    if groups <= max_groups:
        return op(lhs, weight, offs=offsets)
    boundaries = offsets.detach().to(device="cpu", dtype=torch.int64).tolist()
    if len(boundaries) != groups:
        raise ValueError(
            f"grouped_mm received {len(boundaries)} offsets for {groups} packed "
            "weight groups; the jagged-offset contract requires one cumulative "
            "row end per group."
        )
    outputs = []
    for segment in grouped_mm_segments(boundaries, max_groups=max_groups):
        if segment.row_count == 0:
            # A segment whose groups are all empty contributes no output rows,
            # and the op rejects an empty problem.
            continue
        outputs.append(
            op(
                lhs[segment.row_start : segment.row_stop],
                weight[segment.group_start : segment.group_stop],
                offs=(
                    offsets[segment.group_start : segment.group_stop]
                    - segment.row_start
                ).contiguous(),
            )
        )
    if not outputs:
        return lhs.new_empty((0, int(weight.shape[-1])))
    if len(outputs) == 1:
        return outputs[0]
    return torch.cat(outputs, dim=0)


# ---------------------------------------------------------------------------
# Resolution (per-role config over main config, fail-fast on explicit)
# ---------------------------------------------------------------------------


def _active_policy():
    # Lazy import keeps this module free of a specs import cycle: specs imports the
    # normalizers above at module load, so this module must not import
    # it at top level.
    from mirai.core.moe.runtime.specs import get_active_moe_optimization_policy

    return get_active_moe_optimization_policy()


def _main_backend() -> str:
    return normalize_moe_gemm_backend(
        getattr(_active_policy(), "moe_gemm_backend", "auto")
    )


def _role_backend(role: str) -> str:
    """The per-role override, or ``""`` when the role inherits the main key."""
    return normalize_moe_gemm_role_backend(
        getattr(_active_policy(), f"moe_gemm_backend_{role}", "")
    )


def _remediation(role: str, backend: str, reason: str) -> str:
    key = (
        "memory.moe_gemm_backend"
        if role == "forward"
        else f"memory.moe_gemm_backend_{role}"
    )
    return (
        f"{key}='{backend}' was requested for the '{role}' role but is not "
        f"available: {reason}. Choose 'bmm' (device-agnostic), set it back to "
        f"'auto' (inherit moe_dispatch), or run on a torch build / device that "
        f"provides '{backend}'."
    )


def resolve_moe_gemm_backend(role: str, *, device=None) -> str:
    """Resolve the backend for ``role`` (one of ``MOE_GEMM_ROLES``).

    Precedence: per-role config > main config, with empty per-role values
    inheriting the main key. When ``device`` is provided and the
    resolved backend is an explicit (non-``auto``) choice, an unavailable backend
    raises ``RuntimeError`` with a remediation message. ``auto`` never raises.
    """
    if role not in MOE_GEMM_ROLES:
        raise ValueError("role must be one of: " + ", ".join(MOE_GEMM_ROLES) + ".")
    backend = _role_backend(role)
    if backend == "":
        backend = _main_backend()
    if backend in FORWARD_ONLY_BACKENDS and role != "forward":
        raise RuntimeError(
            f"{backend} is a forward-only backend; frozen-weight Dgrad remains "
            "high precision and adapter gradients remain in the adapter path."
        )
    if backend in DX_ONLY_BACKENDS and role != "dx":
        raise RuntimeError(
            f"{backend} is a dX-only backward backend; select it with "
            "memory.moe_gemm_backend_dx."
        )
    if backend != "auto" and device is not None:
        probe = probe_backend(backend, device=device)
        if not probe.available:
            raise RuntimeError(_remediation(role, backend, probe.reason))
    return backend


def describe(*, device=None) -> dict:
    """Diagnostic snapshot for dry-run / release-evidence surfaces.

    Reports each concrete backend's availability + reason, the grouped_mm surface
    (public vs private), and the currently-resolved role selections (without the
    fail-fast, so it is safe to call for reporting even when an explicit choice is
    unavailable on this device)."""
    return {
        "config_key": "memory.moe_gemm_backend",
        "roles": {role: resolve_moe_gemm_backend(role) for role in MOE_GEMM_ROLES},
        "backends": {
            name: {"available": probe.available, "reason": probe.reason}
            for name in MOE_GEMM_BACKENDS if name != "auto"
            for probe in (probe_backend(name, device=device),)
        },
        "grouped_mm": {
            "public": torch_grouped_public_available(),
            "any": grouped_mm_op() is not None,
        },
    }


def run_grouped_dx(
    grad_output,
    weight,
    offsets,
    *,
    backend: str,
):
    """Execute sorted-layout input-gradient GEMM with an independent backend."""
    selected = normalize_moe_gemm_backend(backend)
    if selected == "torch_grouped":
        op = grouped_mm_op()
        if op is None:
            raise RuntimeError("torch grouped_mm is unavailable for the dX role.")
        return run_grouped_mm(
            op, grad_output.contiguous(), weight.contiguous(), offsets
        )
    if selected == "persistent":
        from mirai.core.models.compressed_weights.execution.persistent import (
            grouped_gemm_expert_slice,
        )

        result = grad_output.new_empty((grad_output.shape[0], weight.shape[-1]))
        return grouped_gemm_expert_slice(
            grad_output.contiguous(),
            weight.contiguous(),
            offsets,
            result,
            expert_start=0,
            total_experts=int(weight.shape[0]),
            transpose_w=True,
        )
    if selected != "bmm":
        raise ValueError("run_grouped_dx requires an explicit grouped-GEMM backend.")
    boundaries = offsets.detach().to(device="cpu", dtype=torch.int64).tolist()
    result = grad_output.new_empty((grad_output.shape[0], weight.shape[-1]))
    start = 0
    for expert_idx, stop in enumerate(boundaries):
        stop = int(stop)
        if stop > start:
            result[start:stop] = grad_output[start:stop] @ weight[expert_idx]
        start = stop
    return result


def run_grouped_dw(activation, grad_output, offsets, *, backend: str,
                   max_groups: int = GROUPED_MM_MAX_GROUPS):
    """Return [group, output, input] gradients for sorted expert rows.

    The public 2D x 2D operator partitions the contraction dimension at the
    offsets. Older builds and unsupported layouts use the per-group reference.
    """
    selected = normalize_moe_gemm_backend(backend)
    if selected not in {"bmm", "torch_grouped"}:
        raise ValueError("run_grouped_dw requires bmm or torch_grouped.")
    if activation.ndim != 2 or grad_output.ndim != 2 or activation.shape[0] != grad_output.shape[0]:
        raise ValueError("grouped dW requires matching 2-D sorted row tensors.")
    if activation.device != grad_output.device or activation.dtype != grad_output.dtype:
        raise ValueError("grouped dW operands must share a device and dtype.")
    if offsets.ndim != 1 or offsets.dtype not in (torch.int32, torch.int64) or offsets.device != activation.device:
        raise ValueError("grouped dW offsets must be a same-device integer vector.")
    boundaries = offsets.detach().to(device="cpu", dtype=torch.int64).tolist()
    segments = grouped_mm_segments(boundaries, max_groups=max_groups)
    if not boundaries and int(activation.shape[0]):
        raise ValueError("grouped dW offsets must cover all sorted rows.")
    if boundaries and boundaries[-1] != int(activation.shape[0]):
        raise ValueError("grouped dW offsets must cover all sorted rows.")
    a = grad_output.contiguous().transpose(0, 1)
    b = activation.contiguous()
    public = (
        selected == "torch_grouped"
        and torch_grouped_public_available()
        and activation.device.type == "cuda"
        and activation.dtype in (torch.float16, torch.bfloat16, torch.float32)
        and offsets.dtype == torch.int32
        and probe_backend("torch_grouped", device=activation.device).available
        and not grouped_mm_stride_violations([
            grouped_mm_operand(a, label="dW grad_output"),
            grouped_mm_operand(b, label="dW activation"),
        ])
    )
    if public:
        op = grouped_mm_op()
        outputs = []
        for segment in segments:
            if not segment.row_count:
                outputs.append(activation.new_zeros((segment.group_count, a.shape[0], b.shape[1])))
                continue
            # Public grouped_mm documents offsets strictly below the sliced
            # extent. Add an ignored aligned tail to both contraction axes.
            alignment = max(1, GROUPED_MM_ALIGNMENT_BYTES // activation.element_size())
            tail = alignment - segment.row_count % alignment
            grad_rows = grad_output[segment.row_start:segment.row_stop]
            input_rows = activation[segment.row_start:segment.row_stop]
            padded_grad = torch.cat((grad_rows, grad_rows.new_zeros((tail, grad_rows.shape[1]))), dim=0)
            padded_input = torch.cat((input_rows, input_rows.new_zeros((tail, input_rows.shape[1]))), dim=0)
            part = op(
                padded_grad.transpose(0, 1),
                padded_input,
                offs=(offsets[segment.group_start:segment.group_stop] - segment.row_start).contiguous(),
            )
            counts = [boundaries[i] - (boundaries[i - 1] if i else 0)
                      for i in range(segment.group_start, segment.group_stop)]
            if 0 in counts:
                empty = torch.tensor(counts, device=activation.device).eq(0)
                part = part.masked_fill(empty[:, None, None], 0)
            outputs.append(part)
        return torch.cat(outputs, dim=0) if outputs else activation.new_empty((0, a.shape[0], b.shape[1]))
    result = []
    start = 0
    for stop in boundaries:
        result.append(grad_output[start:stop].transpose(0, 1) @ activation[start:stop])
        start = stop
    return torch.stack(result) if result else activation.new_empty((0, a.shape[0], b.shape[1]))
