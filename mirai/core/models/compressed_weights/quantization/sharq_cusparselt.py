"""Pure-Torch preparation of SharQ pair48 operands for cuSPARSELt.

cuSPARSELt represents E2M1 50% sparsity as paired 4:8 and accepts UE4M3
scales per 32 values. Its dense E2M1 descriptors require dimensions and
leading dimensions to be multiples of 16; structured E2M1 descriptors require
multiples of 32. Both descriptor alignment arguments are multiples of 16, and
matmul pointers must be 16-byte aligned. A UE4M3 scale tile covers 128 rows by
128 matrix elements. This helper uses 128-element physical extents so the
padded q32 scale grids have complete tiles; the original M/N/K remain
available in the result. This is a conservative preparation choice, not a
cuSPARSELt minimum-size requirement.

References:
https://docs.nvidia.com/cuda/cusparselt/types.html
https://docs.nvidia.com/cuda/cusparselt/functions.html
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from .native_fp4 import _swizzle_scales


_TILE = 128
_PAIR_BYTES_PER_Q32 = 8
_WEIGHT_BYTES_PER_Q16 = 8
_DEFAULT_MAX_PADDED_BYTES = 256 * 1024 * 1024


@dataclass(frozen=True)
class SharQCusparseLtOperands:
    """Four contiguous uint8 buffers plus logical and padded GEMM extents.

    ``a_codes`` and ``b_codes`` are row-major packed E2M1 matrices with shape
    ``[padded_m, padded_k / 2]`` and ``[padded_n, padded_k / 2]``. B is kept
    in its canonical ``[N, K]`` orientation for a cuSPARSELt transpose op.
    ``a_scales`` and ``b_scales`` are flattened q32 UE4M3 scale buffers in the
    physical order produced by ``native_fp4._swizzle_scales``.
    """

    logical_m: int
    logical_n: int
    logical_k: int
    padded_m: int
    padded_n: int
    padded_k: int
    a_codes: torch.Tensor
    b_codes: torch.Tensor
    a_scales: torch.Tensor
    b_scales: torch.Tensor


def _round_up(value: int, multiple: int) -> int:
    return ((value + multiple - 1) // multiple) * multiple


def _require_canonical_uint8(
    name: str,
    value: torch.Tensor,
    *,
    contiguous: bool = True,
) -> None:
    if not isinstance(value, torch.Tensor) or value.dtype != torch.uint8:
        raise ValueError(f"SharQ {name} must be a uint8 tensor.")
    if contiguous and not value.is_contiguous():
        raise ValueError(f"SharQ {name} must use contiguous canonical storage.")


def _validate_scale_codes(codes: torch.Tensor, *, name: str) -> None:
    """Require unsigned finite UE4M3 codes without copying a strided view."""
    rows = int(codes.shape[0])
    for start in range(0, rows, _TILE):
        if bool((codes[start : start + _TILE] > 0x7E).any().item()):
            raise ValueError(f"SharQ {name} must contain unsigned finite UE4M3 codes in [0, 0x7e].")


def _validate_pair_ids(pair_ids: torch.Tensor, *, rows: int) -> None:
    """Check source q32-local pair positions before using them as scatter indices."""
    expected_groups = torch.arange(4, dtype=torch.uint8, device=pair_ids.device)
    for start in range(0, rows, _TILE):
        ids = pair_ids[start : start + _TILE]
        if bool((ids > 15).any().item()):
            raise ValueError("SharQ pair IDs must be original q32-local positions in [0, 16).")
        if bool((ids[..., 1:] <= ids[..., :-1]).any().item()):
            raise ValueError("SharQ pair IDs must be unique and ascending within each q32 block.")
        groups = ids >> 2
        if (bool((groups[..., 0::2] != groups[..., 1::2]).any().item())
                or bool((groups[..., 0::2] != expected_groups).any().item())):
            raise ValueError("SharQ pair IDs must contain two original pairs from each group of four.")


def prepare_sharq_cusparselt_operands(
    activation_codes: torch.Tensor,
    pair_ids: torch.Tensor,
    activation_scale_codes_q32: torch.Tensor,
    weight_codes: torch.Tensor,
    weight_scale_codes_q32: torch.Tensor,
    *,
    max_padded_bytes: int = _DEFAULT_MAX_PADDED_BYTES,
) -> SharQCusparseLtOperands:
    """Prepare canonical compact SharQ tensors without decoding E2M1 values.

    Inputs are the five uint8 tensors accepted by the prepared SharQ provider:

    * activation pair bytes ``[M, K/32, 8]``;
    * q32-local original pair IDs ``[M, K/32, 8]``;
    * activation UE4M3 scales ``[M, K/32]``;
    * canonical NVFP4 weight bytes ``[N*(K/16), 8]``;
    * weight UE4M3 q32 scales ``[N, K/32]``.

    The logical K is therefore a positive multiple of 32. The function pads
    M/N/K to 128, scatters each compact pair byte into its original packed
    activation column, leaves all other activation pairs zero, and copies the
    canonical dense weight bytes into a zero-padded matrix. It returns inputs
    for the library compressor; it does not compress either matrix or run a
    cuSPARSELt operation.

    ``max_padded_bytes`` bounds the padded code buffers, scale buffers,
    conservative swizzle workspace, and one 128-row validation/scatter slice.
    The default cap is 256 MiB so shape padding cannot trigger an unbounded
    host or device allocation. CPU tensors are supported.
    """
    if type(max_padded_bytes) is not int or max_padded_bytes <= 0:
        raise ValueError("max_padded_bytes must be a positive integer.")

    tensors = (
        ("activation codes", activation_codes),
        ("pair IDs", pair_ids),
        ("activation q32 scales", activation_scale_codes_q32),
        ("weight codes", weight_codes),
        ("weight q32 scales", weight_scale_codes_q32),
    )
    for name, value in tensors:
        _require_canonical_uint8(
            name,
            value,
            contiguous=name != "weight q32 scales",
        )
    device = activation_codes.device
    if any(value.device != device for _, value in tensors[1:]):
        raise ValueError("SharQ cuSPARSELt input tensors must share one device.")

    if activation_codes.ndim != 3 or tuple(activation_codes.shape[2:]) != (_PAIR_BYTES_PER_Q32,):
        raise ValueError("SharQ activation codes must have compact shape [M, K/32, 8].")
    logical_m, blocks_q32, _ = (int(value) for value in activation_codes.shape)
    logical_k = blocks_q32 * 32
    if logical_m <= 0 or blocks_q32 <= 0:
        raise ValueError("SharQ cuSPARSELt preparation requires positive M and K.")
    if pair_ids.shape != activation_codes.shape:
        raise ValueError("SharQ pair IDs must match the compact activation-code shape.")
    if activation_scale_codes_q32.shape != (logical_m, blocks_q32):
        raise ValueError("SharQ activation q32 scales must have shape [M, K/32].")
    if activation_scale_codes_q32.device != device:
        raise ValueError("SharQ activation scales must share the activation device.")
    if weight_scale_codes_q32.ndim != 2 or int(weight_scale_codes_q32.shape[1]) != blocks_q32:
        raise ValueError("SharQ weight q32 scales must have shape [N, K/32].")
    logical_n = int(weight_scale_codes_q32.shape[0])
    if logical_n <= 0:
        raise ValueError("SharQ cuSPARSELt preparation requires positive N.")
    if weight_codes.ndim != 2 or weight_codes.shape != (logical_n * (logical_k // 16), _WEIGHT_BYTES_PER_Q16):
        raise ValueError("SharQ weight codes must have canonical shape [N*(K/16), 8].")
    if (not weight_scale_codes_q32.is_contiguous()
            and weight_scale_codes_q32.stride() != (logical_k // 16, 2)):
        raise ValueError("SharQ weight scales must be contiguous or the canonical stride-2 q32 view.")

    padded_m = _round_up(logical_m, _TILE)
    padded_n = _round_up(logical_n, _TILE)
    padded_k = _round_up(logical_k, _TILE)
    code_bytes = (padded_m + padded_n) * (padded_k // 2)
    scale_bytes = (padded_m + padded_n) * (padded_k // 32)
    validation_slice_bytes = _TILE * padded_k
    estimated_peak_bytes = code_bytes + 3 * scale_bytes + validation_slice_bytes
    if estimated_peak_bytes > max_padded_bytes:
        raise MemoryError(
            "SharQ cuSPARSELt padded operands exceed max_padded_bytes "
            f"({estimated_peak_bytes} > {max_padded_bytes})."
        )

    _validate_pair_ids(pair_ids, rows=logical_m)
    _validate_scale_codes(activation_scale_codes_q32, name="activation q32 scales")
    _validate_scale_codes(weight_scale_codes_q32, name="weight q32 scales")

    a_codes = torch.zeros((padded_m, padded_k // 2), dtype=torch.uint8, device=device)
    a_by_q32 = a_codes.view(padded_m, padded_k // 32, 16)
    for start in range(0, logical_m, _TILE):
        stop = min(start + _TILE, logical_m)
        target = a_by_q32[start:stop, :blocks_q32]
        compact_ids = pair_ids[start:stop]
        compact_codes = activation_codes[start:stop]
        # Scatter packed two-lane bytes directly; no E2M1 decode or nibble
        # expansion is needed, and non-selected pair slots remain zero.
        for pair_slot in range(_PAIR_BYTES_PER_Q32):
            target.scatter_(
                2,
                compact_ids[..., pair_slot].to(torch.int64).unsqueeze(-1),
                compact_codes[..., pair_slot].unsqueeze(-1),
            )

    b_codes = torch.zeros((padded_n, padded_k // 2), dtype=torch.uint8, device=device)
    weight_matrix = weight_codes.view(logical_n, logical_k // 16, _WEIGHT_BYTES_PER_Q16).reshape(
        logical_n, logical_k // 2
    )
    b_codes[:logical_n, : logical_k // 2].copy_(weight_matrix)

    a_scale_matrix = torch.zeros((padded_m, padded_k // 32), dtype=torch.uint8, device=device)
    a_scale_matrix[:logical_m, :blocks_q32].copy_(activation_scale_codes_q32)
    a_scales = _swizzle_scales(a_scale_matrix)
    del a_scale_matrix

    b_scale_matrix = torch.zeros((padded_n, padded_k // 32), dtype=torch.uint8, device=device)
    b_scale_matrix[:logical_n, :blocks_q32].copy_(weight_scale_codes_q32)
    b_scales = _swizzle_scales(b_scale_matrix)

    return SharQCusparseLtOperands(
        logical_m=logical_m,
        logical_n=logical_n,
        logical_k=logical_k,
        padded_m=padded_m,
        padded_n=padded_n,
        padded_k=padded_k,
        a_codes=a_codes,
        b_codes=b_codes,
        a_scales=a_scales,
        b_scales=b_scales,
    )


__all__ = ["SharQCusparseLtOperands", "prepare_sharq_cusparselt_operands"]
