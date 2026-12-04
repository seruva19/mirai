"""One-shot ctypes runtime for SharQ pair48 products on cuSPARSELt v0.10.0.

This module loads only an already installed cuSPARSELt library. Its ctypes ABI
is pinned to the NVIDIA 0.10.0 headers: opaque descriptors are 512 bytes with
16-byte alignment, and every native function has an explicit signature.
"""

from __future__ import annotations

import ctypes
import ctypes.util
import importlib.metadata
import os
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch

if TYPE_CHECKING:
    from .sharq_cusparselt import SharQCusparseLtOperands


_OPAQUE_SIZE = 512
_OPAQUE_ALIGNMENT = 16
_LIBRARY_VERSION = (0, 10, 0)
_CUDA_R_32F = 0
_CUDA_R_4F_E2M1 = 33
_CUSPARSE_OPERATION_NON_TRANSPOSE = 0
_CUSPARSE_OPERATION_TRANSPOSE = 1
_CUSPARSE_ORDER_ROW = 2
_CUSPARSE_SPARSITY_50_PERCENT = 0
_CUSPARSE_COMPUTE_32F = 2
_CUSPARSELT_MATMUL_MATRIX_SCALE_VEC32_UE4M3 = 2
_CUSPARSELT_MATMUL_ALG_DEFAULT = 0
_MATMUL_A_SCALE_MODE = 10
_MATMUL_B_SCALE_MODE = 11
_MATMUL_A_SCALE_POINTER = 15
_MATMUL_B_SCALE_POINTER = 16
_MAX_TEMPORARY_BYTES = 256 * 1024 * 1024
_MAX_RUNTIME_ALLOCATION_BYTES = 1024 * 1024 * 1024
_MAX_C_D_DIMENSION = 2_097_120


class _Opaque512(ctypes.Structure):
    _fields_ = [("data", ctypes.c_uint8 * _OPAQUE_SIZE)]


if ctypes.sizeof(_Opaque512) != _OPAQUE_SIZE:
    raise RuntimeError("ctypes does not provide the pinned cuSPARSELt opaque size")


class _AlignedOpaque:
    """Own exactly one aligned 512-byte descriptor view without header copies."""

    __slots__ = ("_allocation", "address", "pointer")

    def __init__(self) -> None:
        self._allocation = ctypes.create_string_buffer(_OPAQUE_SIZE + _OPAQUE_ALIGNMENT - 1)
        base = ctypes.addressof(self._allocation)
        self.address = (base + _OPAQUE_ALIGNMENT - 1) & ~(_OPAQUE_ALIGNMENT - 1)
        self.pointer = ctypes.cast(ctypes.c_void_p(self.address), ctypes.POINTER(_Opaque512))
        if (self.address % _OPAQUE_ALIGNMENT
                or ctypes.addressof(self.pointer.contents) != self.address):
            raise RuntimeError("failed to allocate a 16-byte-aligned cuSPARSELt descriptor")


class _LibraryRuntime:
    __slots__ = ("library", "library_name", "functions", "version")

    def __init__(
        self,
        library: Any,
        library_name: str,
        functions: dict[str, Any],
        version: tuple[int, int, int],
    ) -> None:
        self.library = library
        self.library_name = library_name
        self.functions = functions
        self.version = version

    def function(self, name: str) -> Any:
        return self.functions[name]


def _library_candidates() -> list[str]:
    candidates: list[str] = []
    discovered = ctypes.util.find_library("cusparseLt")
    if discovered:
        candidates.append(discovered)

    if os.name == "nt":
        package_suffixes = ("nvidia/cu13/bin/x64/cusparseLt_13.dll",)
        loader_names = ("cusparseLt_13.dll", "cusparseLt.dll", "cusparseLt64_0.dll")
    else:
        package_suffixes = ("nvidia/cu13/lib/libcusparseLt.so.0",)
        loader_names = ("libcusparseLt.so.0", "libcusparseLt.so")

    try:
        distribution = importlib.metadata.distribution("nvidia-cusparselt-cu13")
    except importlib.metadata.PackageNotFoundError:
        distribution = None
    if distribution is not None:
        for item in distribution.files or ():
            normalized = str(item).replace("\\", "/")
            if any(normalized.endswith(suffix) for suffix in package_suffixes):
                path = Path(distribution.locate_file(item))
                if path.is_file():
                    candidates.append(str(path))

    candidates.extend(loader_names)
    return list(dict.fromkeys(candidates))


def _bind(library: Any, name: str, argtypes: list[Any], restype: Any) -> Any:
    try:
        function = getattr(library, name)
    except AttributeError as exc:
        raise RuntimeError(
            f"cuSPARSELt library is missing required v0.10 ABI symbol {name}"
        ) from exc
    function.argtypes = argtypes
    function.restype = restype
    return function


def _load_one_library(candidate: str) -> _LibraryRuntime:
    loader = ctypes.WinDLL if os.name == "nt" else ctypes.CDLL
    library = loader(candidate)

    if ctypes.sizeof(ctypes.c_void_p) != 8 or ctypes.sizeof(ctypes.c_int) != 4:
        raise RuntimeError("cuSPARSELt v0.10 ABI requires a 64-bit process with 32-bit C int")

    opaque_pointer = ctypes.POINTER(_Opaque512)
    void_pointer = ctypes.c_void_p
    status_type = ctypes.c_int
    size_type = ctypes.c_size_t
    functions: dict[str, Any] = {}

    functions["get_error_name"] = _bind(
        library, "cusparseLtGetErrorName", [status_type], ctypes.c_char_p
    )
    functions["get_error_string"] = _bind(
        library, "cusparseLtGetErrorString", [status_type], ctypes.c_char_p
    )
    functions["get_property"] = _bind(
        library, "cusparseLtGetProperty", [status_type, ctypes.POINTER(status_type)], status_type
    )
    functions["init"] = _bind(library, "cusparseLtInit", [opaque_pointer], status_type)
    functions["destroy"] = _bind(library, "cusparseLtDestroy", [opaque_pointer], status_type)
    functions["dense_descriptor_init"] = _bind(
        library,
        "cusparseLtDenseDescriptorInit",
        [
            opaque_pointer,
            opaque_pointer,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_uint32,
            status_type,
            status_type,
        ],
        status_type,
    )
    functions["structured_descriptor_init"] = _bind(
        library,
        "cusparseLtStructuredDescriptorInit",
        [
            opaque_pointer,
            opaque_pointer,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_uint32,
            status_type,
            status_type,
            status_type,
        ],
        status_type,
    )
    functions["mat_descriptor_destroy"] = _bind(
        library, "cusparseLtMatDescriptorDestroy", [opaque_pointer], status_type
    )
    functions["matmul_descriptor_init"] = _bind(
        library,
        "cusparseLtMatmulDescriptorInit",
        [opaque_pointer, opaque_pointer, status_type, status_type,
         opaque_pointer, opaque_pointer, opaque_pointer, opaque_pointer, status_type],
        status_type,
    )
    functions["matmul_desc_set_attribute"] = _bind(
        library,
        "cusparseLtMatmulDescSetAttribute",
        [opaque_pointer, opaque_pointer, status_type, void_pointer, size_type],
        status_type,
    )
    functions["prune_check"] = _bind(
        library,
        "cusparseLtSpMMAPruneCheck",
        [opaque_pointer, opaque_pointer, void_pointer, void_pointer, void_pointer],
        status_type,
    )
    functions["alg_selection_init"] = _bind(
        library,
        "cusparseLtMatmulAlgSelectionInit",
        [opaque_pointer, opaque_pointer, opaque_pointer, status_type],
        status_type,
    )
    functions["alg_selection_destroy"] = _bind(
        library, "cusparseLtMatmulAlgSelectionDestroy", [opaque_pointer], status_type
    )
    functions["plan_init"] = _bind(
        library,
        "cusparseLtMatmulPlanInit",
        [opaque_pointer, opaque_pointer, opaque_pointer, opaque_pointer],
        status_type,
    )
    functions["plan_destroy"] = _bind(
        library, "cusparseLtMatmulPlanDestroy", [opaque_pointer], status_type
    )
    functions["matmul_get_workspace"] = _bind(
        library,
        "cusparseLtMatmulGetWorkspace",
        [opaque_pointer, opaque_pointer, ctypes.POINTER(size_type)],
        status_type,
    )
    functions["compressed_size"] = _bind(
        library,
        "cusparseLtSpMMACompressedSize",
        [opaque_pointer, opaque_pointer, ctypes.POINTER(size_type), ctypes.POINTER(size_type)],
        status_type,
    )
    functions["compress"] = _bind(
        library,
        "cusparseLtSpMMACompress",
        [opaque_pointer, opaque_pointer, void_pointer, void_pointer, void_pointer, void_pointer],
        status_type,
    )
    functions["matmul"] = _bind(
        library,
        "cusparseLtMatmul",
        [
            opaque_pointer,
            opaque_pointer,
            void_pointer,
            void_pointer,
            void_pointer,
            void_pointer,
            void_pointer,
            void_pointer,
            void_pointer,
            ctypes.POINTER(void_pointer),
            ctypes.c_int32,
        ],
        status_type,
    )

    version_values: list[int] = []
    for property_type in range(3):
        value = status_type()
        _check_status(
            functions,
            f"cusparseLtGetProperty({property_type})",
            functions["get_property"](property_type, ctypes.byref(value)),
        )
        version_values.append(int(value.value))
    version = tuple(version_values)
    if version != _LIBRARY_VERSION:
        raise RuntimeError(
            f"cuSPARSELt ABI version {'.'.join(map(str, version))} is unsupported; "
            f"required {'.'.join(map(str, _LIBRARY_VERSION))}"
        )
    return _LibraryRuntime(library, candidate, functions, version)


def _error_description(functions: dict[str, Any], status: int) -> str:
    details: list[str] = [f"status {status}"]
    for name in ("get_error_name", "get_error_string"):
        try:
            value = functions[name](status)
        except Exception:
            continue
        if value:
            details.append(value.decode("utf-8", errors="replace"))
    return ": ".join(details)


def _check_status(functions: dict[str, Any], operation: str, status: int) -> None:
    if int(status) != 0:
        raise RuntimeError(f"{operation} failed: {_error_description(functions, int(status))}")


@lru_cache(maxsize=1)
def _load_runtime() -> _LibraryRuntime:
    failures: list[str] = []
    for candidate in _library_candidates():
        try:
            return _load_one_library(candidate)
        except (OSError, RuntimeError, AttributeError, TypeError) as exc:
            failures.append(f"{candidate}: {exc}")
    if failures:
        detail = "; ".join(failures)
        raise RuntimeError(f"no compatible cuSPARSELt v0.10.0 library is available ({detail})")
    raise RuntimeError("cuSPARSELt v0.10.0 library is not installed or discoverable")


def _normalize_device(device: torch.device | str | int) -> torch.device:
    if isinstance(device, int):
        normalized = torch.device("cuda", device)
    else:
        normalized = torch.device(device)
    if normalized.type == "cuda" and normalized.index is None:
        normalized = torch.device("cuda", torch.cuda.current_device())
    return normalized


def sharq_cusparselt_status(device: torch.device | str | int) -> tuple[bool, str]:
    """Report availability without initializing descriptors or installing packages."""
    try:
        normalized = _normalize_device(device)
        if normalized.type != "cuda" or not torch.cuda.is_available():
            return False, "SharQ cuSPARSELt requires an available CUDA device"
        capability = torch.cuda.get_device_capability(normalized)
        if capability != (12, 0):
            return False, f"SharQ cuSPARSELt requires SM120; device capability is {capability}"
        runtime = _load_runtime()
        return True, (
            f"cuSPARSELt {'.'.join(map(str, runtime.version))} is available on "
            f"{normalized}"
        )
    except Exception as exc:
        return False, str(exc)


def _validate_operands(
    operands: SharQCusparseLtOperands,
    device: torch.device,
) -> tuple[int, int, int, int, int, int]:
    logical_m = int(operands.logical_m)
    logical_n = int(operands.logical_n)
    logical_k = int(operands.logical_k)
    padded_m = int(operands.padded_m)
    padded_n = int(operands.padded_n)
    padded_k = int(operands.padded_k)
    logical = (logical_m, logical_n, logical_k)
    padded = (padded_m, padded_n, padded_k)
    if any(value <= 0 for value in logical):
        raise ValueError("SharQ cuSPARSELt logical dimensions must be positive")
    if padded != tuple(((value + 127) // 128) * 128 for value in logical):
        raise ValueError("SharQ cuSPARSELt padded dimensions must be the exact 128-aligned extents")
    if padded_m > _MAX_C_D_DIMENSION or padded_n > _MAX_C_D_DIMENSION:
        raise ValueError("cuSPARSELt FP32 C/D dimensions exceed the documented limit")

    code_buffers = (
        ("a_codes", operands.a_codes, (padded_m, padded_k // 2)),
        ("b_codes", operands.b_codes, (padded_n, padded_k // 2)),
    )
    scale_buffers = (("a_scales", operands.a_scales), ("b_scales", operands.b_scales))
    for name, tensor, _ in code_buffers:
        if not isinstance(tensor, torch.Tensor):
            raise TypeError(f"SharQ cuSPARSELt {name} must be a torch tensor")
        if tensor.device != device:
            raise ValueError("SharQ cuSPARSELt operand tensors must share one CUDA device")
        if not tensor.is_contiguous():
            raise ValueError(f"SharQ cuSPARSELt {name} must be contiguous")
        if tensor.data_ptr() % _OPAQUE_ALIGNMENT:
            raise ValueError(f"SharQ cuSPARSELt {name} must be 16-byte aligned")
    for name, tensor in scale_buffers:
        if not isinstance(tensor, torch.Tensor):
            raise TypeError(f"SharQ cuSPARSELt {name} must be a torch tensor")
        if tensor.device != device:
            raise ValueError("SharQ cuSPARSELt operand tensors must share one CUDA device")
        if not tensor.is_contiguous():
            raise ValueError(f"SharQ cuSPARSELt {name} must be contiguous")
        if tensor.data_ptr() % _OPAQUE_ALIGNMENT:
            raise ValueError(f"SharQ cuSPARSELt {name} must be 16-byte aligned")

    for name, tensor, expected_shape in code_buffers:
        if tensor.dtype != torch.uint8:
            raise TypeError(f"SharQ cuSPARSELt {name} must contain packed uint8 E2M1 codes")
        if tuple(tensor.shape) != expected_shape:
            raise ValueError(f"SharQ cuSPARSELt {name} must have shape {expected_shape}")
    expected_scale_sizes = {
        "a_scales": padded_m * padded_k // 32,
        "b_scales": padded_n * padded_k // 32,
    }
    for name, tensor in scale_buffers:
        if tensor.dtype != torch.uint8:
            raise TypeError(f"SharQ cuSPARSELt {name} must contain raw UE4M3 scale bytes")
        if tensor.ndim != 1 or tensor.numel() != expected_scale_sizes[name]:
            raise ValueError(f"SharQ cuSPARSELt {name} does not match padded q32 scale storage")
    return logical_m, logical_n, logical_k, padded_m, padded_n, padded_k


def _device_pointer(tensor: torch.Tensor) -> ctypes.c_void_p:
    return ctypes.c_void_p(int(tensor.data_ptr()))


def _set_value_attribute(
    runtime: _LibraryRuntime,
    handle: _AlignedOpaque,
    descriptor: _AlignedOpaque,
    attribute: int,
    value: Any,
) -> None:
    pointer = ctypes.cast(ctypes.byref(value), ctypes.c_void_p)
    status = runtime.function("matmul_desc_set_attribute")(
        handle.pointer,
        descriptor.pointer,
        attribute,
        pointer,
        ctypes.sizeof(value),
    )
    _check_status(runtime.functions, "cusparseLtMatmulDescSetAttribute", status)


def _destroy_resources(
    runtime: _LibraryRuntime,
    resources: list[tuple[str, Any]],
    stream: Any,
    stream_work_submitted: bool,
) -> list[str]:
    failures: list[str] = []
    if stream_work_submitted:
        try:
            stream.synchronize()
        except BaseException as exc:
            failures.append(f"current CUDA stream synchronization failed: {exc}")
    for name, destroy in reversed(resources):
        try:
            _check_status(runtime.functions, name, destroy())
        except BaseException as exc:
            failures.append(str(exc))
    return failures


def execute_sharq_cusparselt(operands: SharQCusparseLtOperands) -> torch.Tensor:
    """Execute a row-major pair48 E2M1 product and return contiguous FP32 ``[m,n]``."""
    try:
        device = operands.a_codes.device
    except AttributeError as exc:
        raise TypeError("SharQ cuSPARSELt operands must expose the typed code buffers") from exc
    normalized_device = _normalize_device(device)
    available, reason = sharq_cusparselt_status(normalized_device)
    if not available:
        raise RuntimeError(reason)
    runtime = _load_runtime()
    logical_m, logical_n, _, padded_m, padded_n, padded_k = _validate_operands(
        operands, normalized_device
    )

    with torch.cuda.device(normalized_device):
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                "one-shot SharQ cuSPARSELt execution does not support CUDA graph capture"
            )
        stream = torch.cuda.current_stream(normalized_device)
        stream_handle = int(stream.cuda_stream)
        handle = _AlignedOpaque()
        matrix_a = _AlignedOpaque()
        matrix_b = _AlignedOpaque()
        matrix_c = _AlignedOpaque()
        matrix_d = _AlignedOpaque()
        matmul_descriptor = _AlignedOpaque()
        algorithm = _AlignedOpaque()
        plan = _AlignedOpaque()
        resources: list[tuple[str, Any]] = []
        stream_work_submitted = False

        try:
            init_status = runtime.function("init")(handle.pointer)
            _check_status(runtime.functions, "cusparseLtInit", init_status)
            resources.append((
                "cusparseLtDestroy",
                lambda: runtime.function("destroy")(handle.pointer),
            ))

            status = runtime.function("structured_descriptor_init")(
                handle.pointer,
                matrix_a.pointer,
                padded_m,
                padded_k,
                padded_k,
                _OPAQUE_ALIGNMENT,
                _CUDA_R_4F_E2M1,
                _CUSPARSE_ORDER_ROW,
                _CUSPARSE_SPARSITY_50_PERCENT,
            )
            _check_status(runtime.functions, "cusparseLtStructuredDescriptorInit(A)", status)
            resources.append((
                "cusparseLtMatDescriptorDestroy(A)",
                lambda: runtime.function("mat_descriptor_destroy")(matrix_a.pointer),
            ))

            for name, descriptor, rows, columns, leading_dimension, value_type in (
                ("B", matrix_b, padded_n, padded_k, padded_k, _CUDA_R_4F_E2M1),
                ("C", matrix_c, padded_m, padded_n, padded_n, _CUDA_R_32F),
                ("D", matrix_d, padded_m, padded_n, padded_n, _CUDA_R_32F),
            ):
                status = runtime.function("dense_descriptor_init")(
                    handle.pointer,
                    descriptor.pointer,
                    rows,
                    columns,
                    leading_dimension,
                    _OPAQUE_ALIGNMENT,
                    value_type,
                    _CUSPARSE_ORDER_ROW,
                )
                _check_status(runtime.functions, f"cusparseLtDenseDescriptorInit({name})", status)
                resources.append((
                    f"cusparseLtMatDescriptorDestroy({name})",
                    lambda descriptor=descriptor: runtime.function("mat_descriptor_destroy")(
                        descriptor.pointer
                    ),
                ))

            status = runtime.function("matmul_descriptor_init")(
                handle.pointer,
                matmul_descriptor.pointer,
                _CUSPARSE_OPERATION_NON_TRANSPOSE,
                _CUSPARSE_OPERATION_TRANSPOSE,
                matrix_a.pointer,
                matrix_b.pointer,
                matrix_c.pointer,
                matrix_d.pointer,
                _CUSPARSE_COMPUTE_32F,
            )
            _check_status(runtime.functions, "cusparseLtMatmulDescriptorInit", status)

            for mode_attribute, pointer_attribute, scales in (
                (_MATMUL_A_SCALE_MODE, _MATMUL_A_SCALE_POINTER, operands.a_scales),
                (_MATMUL_B_SCALE_MODE, _MATMUL_B_SCALE_POINTER, operands.b_scales),
            ):
                mode = ctypes.c_int(_CUSPARSELT_MATMUL_MATRIX_SCALE_VEC32_UE4M3)
                _set_value_attribute(runtime, handle, matmul_descriptor, mode_attribute, mode)
                scale_pointer = _device_pointer(scales)
                _set_value_attribute(
                    runtime,
                    handle,
                    matmul_descriptor,
                    pointer_attribute,
                    scale_pointer,
                )

            status = runtime.function("alg_selection_init")(
                handle.pointer,
                algorithm.pointer,
                matmul_descriptor.pointer,
                _CUSPARSELT_MATMUL_ALG_DEFAULT,
            )
            _check_status(runtime.functions, "cusparseLtMatmulAlgSelectionInit", status)
            resources.append((
                "cusparseLtMatmulAlgSelectionDestroy",
                lambda: runtime.function("alg_selection_destroy")(algorithm.pointer),
            ))

            status = runtime.function("plan_init")(
                handle.pointer,
                plan.pointer,
                matmul_descriptor.pointer,
                algorithm.pointer,
            )
            _check_status(runtime.functions, "cusparseLtMatmulPlanInit", status)
            resources.append((
                "cusparseLtMatmulPlanDestroy",
                lambda: runtime.function("plan_destroy")(plan.pointer),
            ))

            compressed_size = ctypes.c_size_t()
            compression_buffer_size = ctypes.c_size_t()
            status = runtime.function("compressed_size")(
                handle.pointer,
                plan.pointer,
                ctypes.byref(compressed_size),
                ctypes.byref(compression_buffer_size),
            )
            _check_status(runtime.functions, "cusparseLtSpMMACompressedSize", status)
            workspace_size = ctypes.c_size_t()
            status = runtime.function("matmul_get_workspace")(
                handle.pointer,
                plan.pointer,
                ctypes.byref(workspace_size),
            )
            _check_status(runtime.functions, "cusparseLtMatmulGetWorkspace", status)
            scratch_bytes = int(compression_buffer_size.value) + int(workspace_size.value)
            if scratch_bytes > _MAX_TEMPORARY_BYTES:
                raise RuntimeError(
                    f"cuSPARSELt requested {scratch_bytes} temporary bytes; "
                    f"limit is {_MAX_TEMPORARY_BYTES}"
                )
            if int(compressed_size.value) <= 0:
                raise RuntimeError("cuSPARSELt returned an empty compressed-A allocation size")

            logical_output_bytes = logical_m * logical_n * 4
            crop_copy_bytes = logical_output_bytes if logical_n != padded_n else 0
            total_device_bytes = (
                int(compressed_size.value)
                + scratch_bytes
                + 2 * padded_m * padded_n * 4
                + crop_copy_bytes
                + ctypes.sizeof(ctypes.c_int32)
            )
            if total_device_bytes > _MAX_RUNTIME_ALLOCATION_BYTES:
                raise RuntimeError(
                    f"cuSPARSELt runtime allocations total {total_device_bytes} bytes; "
                    f"limit is {_MAX_RUNTIME_ALLOCATION_BYTES}"
                )

            compressed_a = torch.empty(
                int(compressed_size.value), dtype=torch.uint8, device=normalized_device
            )
            compression_buffer = (
                torch.empty(
                    int(compression_buffer_size.value),
                    dtype=torch.uint8,
                    device=normalized_device,
                )
                if compression_buffer_size.value
                else None
            )
            workspace = (
                torch.empty(int(workspace_size.value), dtype=torch.uint8, device=normalized_device)
                if workspace_size.value
                else None
            )
            c_matrix = torch.zeros(
                (padded_m, padded_n), dtype=torch.float32, device=normalized_device
            )
            d_matrix = torch.empty(
                (padded_m, padded_n), dtype=torch.float32, device=normalized_device
            )
            prune_valid = torch.empty((), dtype=torch.int32, device=normalized_device)
            for name, tensor in (
                ("compressed A", compressed_a),
                ("compression buffer", compression_buffer),
                ("matmul workspace", workspace),
                ("C", c_matrix),
                ("D", d_matrix),
            ):
                if tensor is not None and tensor.data_ptr() % _OPAQUE_ALIGNMENT:
                    raise RuntimeError(f"cuSPARSELt {name} allocation is not 16-byte aligned")
            if prune_valid.data_ptr() % ctypes.alignment(ctypes.c_int32):
                raise RuntimeError("cuSPARSELt validation flag is not int32-aligned")

            stream_work_submitted = True
            status = runtime.function("prune_check")(
                handle.pointer,
                matmul_descriptor.pointer,
                _device_pointer(operands.a_codes),
                _device_pointer(prune_valid),
                ctypes.c_void_p(stream_handle),
            )
            _check_status(runtime.functions, "cusparseLtSpMMAPruneCheck", status)
            if int(prune_valid.item()) != 0:
                raise ValueError(
                    "SharQ cuSPARSELt activation codes violate paired 4:8 sparsity"
                )

            status = runtime.function("compress")(
                handle.pointer,
                plan.pointer,
                _device_pointer(operands.a_codes),
                _device_pointer(compressed_a),
                _device_pointer(compression_buffer) if compression_buffer is not None else None,
                ctypes.c_void_p(stream_handle),
            )
            _check_status(runtime.functions, "cusparseLtSpMMACompress", status)

            alpha = ctypes.c_float(1.0)
            beta = ctypes.c_float(0.0)
            stream_array = (ctypes.c_void_p * 1)(ctypes.c_void_p(stream_handle))
            status = runtime.function("matmul")(
                handle.pointer,
                plan.pointer,
                ctypes.cast(ctypes.byref(alpha), ctypes.c_void_p),
                _device_pointer(compressed_a),
                _device_pointer(operands.b_codes),
                ctypes.cast(ctypes.byref(beta), ctypes.c_void_p),
                _device_pointer(c_matrix),
                _device_pointer(d_matrix),
                _device_pointer(workspace) if workspace is not None else None,
                stream_array,
                1,
            )
            _check_status(runtime.functions, "cusparseLtMatmul", status)

            result = d_matrix[:logical_m, :logical_n].contiguous()
        except BaseException as exc:
            cleanup_errors = _destroy_resources(
                runtime, resources, stream, stream_work_submitted
            )
            if cleanup_errors:
                raise RuntimeError(
                    f"{exc}; cuSPARSELt cleanup also failed: {'; '.join(cleanup_errors)}"
                ) from exc
            raise

        cleanup_errors = _destroy_resources(runtime, resources, stream, stream_work_submitted)
        if cleanup_errors:
            raise RuntimeError(f"cuSPARSELt cleanup failed: {'; '.join(cleanup_errors)}")
        return result


__all__ = ["execute_sharq_cusparselt", "sharq_cusparselt_status"]
