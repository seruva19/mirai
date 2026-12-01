"""Bounded scalar-lattice HyperQuant cold-storage reference.

Tile randomized Hadamard, the Z lattice and Rice coding follow sections 3-4
of https://arxiv.org/abs/2606.23406. Higher-dimensional lattices and the
paper's rate calibration are outside this scalar reference.
"""

from __future__ import annotations

import hashlib
import math
from typing import Any, Mapping

import torch


HYPERQUANT_SCHEMA_VERSION = 1
_MAX_VALUES = 16 * 1024 * 1024
_MAX_INDEX = 32767
_MAX_STREAM_BYTES = 256 * 1024 * 1024


def _validate_geometry(count: int, tile: int, seed: int) -> None:
    if type(count) is not int or not 1 <= count <= _MAX_VALUES:
        raise ValueError("Invalid HyperQuant value count.")
    if type(tile) is not int or not 1 <= tile <= 65536 or tile & (tile - 1) or count % tile:
        raise ValueError("HyperQuant tile must be a power of two dividing the value count.")
    if type(seed) is not int or not 0 <= seed < 2**63:
        raise ValueError("HyperQuant seed must be in [0, 2**63).")


def _signs(count: int, seed: int, device: Any) -> torch.Tensor:
    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed)
    return (torch.randint(0, 2, (count,), generator=generator, dtype=torch.int8).float() * 2 - 1).to(device=device)


def _hadamard(values: torch.Tensor, tile: int) -> torch.Tensor:
    result = values.reshape(-1, tile).float()
    width = 1
    while width < tile:
        pairs = result.reshape(-1, tile // (2 * width), 2, width)
        left, right = pairs[:, :, 0, :], pairs[:, :, 1, :]
        result = torch.stack((left + right, left - right), dim=2).reshape(-1, tile)
        width *= 2
    return result / math.sqrt(tile)


def randomized_hadamard(values: torch.Tensor, *, tile: int, seed: int, inverse: bool = False) -> torch.Tensor:
    """Apply HD on encode and DH on decode, with orthonormal H."""
    if not isinstance(values, torch.Tensor) or not values.is_floating_point():
        raise ValueError("HyperQuant transform requires a floating tensor.")
    _validate_geometry(values.numel(), tile, seed)
    flat = values.reshape(-1).float()
    signs = _signs(flat.numel(), seed, flat.device)
    transformed = _hadamard(flat if inverse else flat * signs, tile).reshape(-1)
    if inverse:
        transformed = transformed * signs
    return transformed.reshape(values.shape)


def rice_encode(indices: torch.Tensor, *, k: int) -> bytes:
    """Encode signed bounded Z-lattice indices with zigzag and Rice coding."""
    if not isinstance(indices, torch.Tensor) or indices.numel() < 1 or indices.numel() > _MAX_VALUES:
        raise ValueError("Invalid Rice index count.")
    if indices.dtype not in {torch.int8, torch.int16, torch.int32, torch.int64}:
        raise ValueError("Rice indices must have a signed integer dtype.")
    if type(k) is not int or not 0 <= k <= 15:
        raise ValueError("Rice parameter must be in [0, 15].")
    values = indices.detach().to(device="cpu", dtype=torch.int64).reshape(-1).tolist()
    if any(value < -_MAX_INDEX or value > _MAX_INDEX for value in values):
        raise ValueError("Rice index exceeds the declared lattice bound.")
    total_bits = sum(((2 * value if value >= 0 else -2 * value - 1) >> k) + 1 + k for value in values)
    if (total_bits + 7) // 8 > _MAX_STREAM_BYTES:
        raise ValueError("Rice stream exceeds the allocation limit.")
    result = bytearray()
    accumulator = 0
    used = 0

    def bit(value: int) -> None:
        nonlocal accumulator, used
        accumulator |= int(value) << used
        used += 1
        if used == 8:
            result.append(accumulator)
            accumulator = 0
            used = 0

    for value in values:
        unsigned = 2 * value if value >= 0 else -2 * value - 1
        quotient, remainder = unsigned >> k, unsigned & ((1 << k) - 1)
        for _ in range(quotient):
            bit(1)
        bit(0)
        for shift in range(k):
            bit((remainder >> shift) & 1)
    if used:
        result.append(accumulator)
    return bytes(result)


def rice_decode(data: bytes, *, count: int, k: int) -> torch.Tensor:
    """Decode exactly count indices, rejecting truncated or noncanonical streams."""
    if not isinstance(data, bytes) or type(count) is not int or not 1 <= count <= _MAX_VALUES:
        raise ValueError("Invalid Rice stream or index count.")
    if type(k) is not int or not 0 <= k <= 15:
        raise ValueError("Rice parameter must be in [0, 15].")
    max_bits = count * (((2 * _MAX_INDEX) >> k) + 1 + k)
    if not data or len(data) > min(_MAX_STREAM_BYTES, (max_bits + 7) // 8):
        raise ValueError("Rice stream length exceeds the bounded index range.")
    position = 0
    total_bits = len(data) * 8
    values: list[int] = []

    def next_bit() -> int:
        nonlocal position
        if position >= total_bits:
            raise ValueError("Truncated Rice stream.")
        value = (data[position // 8] >> (position % 8)) & 1
        position += 1
        return value

    for _ in range(count):
        quotient = 0
        while next_bit():
            quotient += 1
            if quotient > (2 * _MAX_INDEX) >> k:
                raise ValueError("Rice unary quotient exceeds the lattice bound.")
        remainder = sum(next_bit() << shift for shift in range(k))
        unsigned = (quotient << k) | remainder
        value = unsigned // 2 if unsigned % 2 == 0 else -(unsigned // 2) - 1
        if value < -_MAX_INDEX or value > _MAX_INDEX:
            raise ValueError("Decoded Rice index exceeds the lattice bound.")
        values.append(value)
    if total_bits - position >= 8 or any((data[p // 8] >> (p % 8)) & 1 for p in range(position, total_bits)):
        raise ValueError("Rice stream contains trailing data or nonzero padding.")
    return torch.tensor(values, dtype=torch.int16)


def encode_hyperquant(values: torch.Tensor, *, tile: int, seed: int, scale: float, rice_k: int) -> tuple[dict[str, Any], torch.Tensor]:
    if not isinstance(values, torch.Tensor) or not values.is_floating_point():
        raise ValueError("HyperQuant requires floating weights.")
    _validate_geometry(values.numel(), tile, seed)
    if not math.isfinite(float(scale)) or float(scale) <= 0 or not bool(torch.isfinite(values).all()):
        raise ValueError("HyperQuant weights and positive scale must be finite.")
    rotated = randomized_hadamard(values.detach().cpu(), tile=tile, seed=seed)
    if not bool(torch.isfinite(rotated).all()):
        raise ValueError("HyperQuant transform exceeded its numerical range.")
    lattice = torch.round(rotated / float(scale))
    if bool((lattice.abs() > _MAX_INDEX).any()):
        raise ValueError("HyperQuant lattice indices exceed the supported bound.")
    encoded = rice_encode(lattice.to(torch.int16), k=rice_k)
    spec: dict[str, Any] = {
        "version": HYPERQUANT_SCHEMA_VERSION, "lattice": "Z", "shape": list(values.shape),
        "tile": tile, "seed": seed, "scale": float(scale), "rice_k": rice_k,
        "bytes": len(encoded), "sha256": hashlib.sha256(encoded).hexdigest(),
    }
    return spec, torch.tensor(list(encoded), dtype=torch.uint8)


def _validate_spec(spec: Mapping[str, Any]) -> tuple[list[int], int, int, float, int, int]:
    if (not isinstance(spec, Mapping) or type(spec.get("version")) is not int
            or spec.get("version") != HYPERQUANT_SCHEMA_VERSION or spec.get("lattice") != "Z"):
        raise ValueError("Unsupported HyperQuant payload version or lattice.")
    shape = spec.get("shape")
    if not isinstance(shape, list) or not shape or any(type(v) is not int or v < 1 for v in shape):
        raise ValueError("Invalid HyperQuant shape.")
    count = math.prod(shape)
    tile, seed, scale, k = spec.get("tile"), spec.get("seed"), spec.get("scale"), spec.get("rice_k")
    _validate_geometry(count, tile, seed)
    if not isinstance(scale, (int, float)) or not math.isfinite(scale) or scale <= 0:
        raise ValueError("Invalid HyperQuant scale.")
    if type(k) is not int or not 0 <= k <= 15:
        raise ValueError("Invalid HyperQuant Rice parameter.")
    length = spec.get("bytes")
    max_bytes = min(_MAX_STREAM_BYTES, (count * (((2 * _MAX_INDEX) >> k) + 1 + k) + 7) // 8)
    if type(length) is not int or not 1 <= length <= max_bytes:
        raise ValueError("Invalid HyperQuant payload length.")
    digest = spec.get("sha256")
    if not isinstance(digest, str) or len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
        raise ValueError("Invalid HyperQuant payload checksum.")
    return shape, tile, seed, float(scale), k, length


def decode_hyperquant(spec: Mapping[str, Any], payload: torch.Tensor) -> torch.Tensor:
    shape, tile, seed, scale, k, length = _validate_spec(spec)
    count = math.prod(shape)
    if not isinstance(payload, torch.Tensor) or payload.dtype != torch.uint8 or payload.ndim != 1:
        raise ValueError("Invalid HyperQuant byte field.")
    if payload.numel() != length:
        raise ValueError("HyperQuant payload length mismatch.")
    data = bytes(payload.detach().cpu().contiguous().numpy().tobytes())
    if hashlib.sha256(data).hexdigest() != spec.get("sha256"):
        raise ValueError("HyperQuant payload checksum mismatch.")
    indices = rice_decode(data, count=count, k=k)
    return randomized_hadamard(indices.float().reshape(shape) * scale, tile=tile, seed=seed, inverse=True)


def encode_hyperquant_field(
    values: torch.Tensor, *, field: str, tile: int, seed: int, scale: float, rice_k: int,
) -> tuple[dict[str, Any], dict[str, torch.Tensor]]:
    """Produce a named uint8 field for the existing safetensors packed store."""
    if not isinstance(field, str) or not field:
        raise ValueError("HyperQuant field name is required.")
    spec, payload = encode_hyperquant(values, tile=tile, seed=seed, scale=scale, rice_k=rice_k)
    spec["field"] = field
    return spec, {field: payload}


def read_hyperquant_field(source: Mapping[str, Any], spec: Mapping[str, Any]) -> torch.Tensor:
    """Read a bounded cold field through its owning packed tensor source."""
    if not isinstance(spec, Mapping):
        raise ValueError("HyperQuant cold field metadata must be an object.")
    _, _, _, _, _, length = _validate_spec(spec)
    field = spec.get("field")
    if not isinstance(field, str) or not field or field not in source:
        raise ValueError("HyperQuant cold field is missing.")
    metadata = getattr(source, "tensor_shape_dtype", None)
    if callable(metadata):
        shape, dtype = metadata(field)
        if tuple(shape) != (length,) or str(dtype) not in {"U8", "torch.uint8"}:
            raise ValueError("HyperQuant cold field geometry is invalid.")
    return decode_hyperquant(spec, source[field])
