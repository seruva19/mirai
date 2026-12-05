"""Bounded, device-resident SHA-256 for authenticated packed fields."""

from __future__ import annotations

import functools
import importlib.util

import torch


MAX_SHA256_BYTES = 1024 * 1024 * 1024
SHA256_BLOCKS_PER_LAUNCH = 128

# SHA-256 constants and compression follow FIPS 180-4, sections 4--6:
# https://csrc.nist.gov/pubs/fips/180-4/upd1/final
_ROUND_CONSTANTS = (
    0x428A2F98, 0x71374491, 0xB5C0FBCF, 0xE9B5DBA5, 0x3956C25B, 0x59F111F1, 0x923F82A4, 0xAB1C5ED5,
    0xD807AA98, 0x12835B01, 0x243185BE, 0x550C7DC3, 0x72BE5D74, 0x80DEB1FE, 0x9BDC06A7, 0xC19BF174,
    0xE49B69C1, 0xEFBE4786, 0x0FC19DC6, 0x240CA1CC, 0x2DE92C6F, 0x4A7484AA, 0x5CB0A9DC, 0x76F988DA,
    0x983E5152, 0xA831C66D, 0xB00327C8, 0xBF597FC7, 0xC6E00BF3, 0xD5A79147, 0x06CA6351, 0x14292967,
    0x27B70A85, 0x2E1B2138, 0x4D2C6DFC, 0x53380D13, 0x650A7354, 0x766A0ABB, 0x81C2C92E, 0x92722C85,
    0xA2BFE8A1, 0xA81A664B, 0xC24B8B70, 0xC76C51A3, 0xD192E819, 0xD6990624, 0xF40E3585, 0x106AA070,
    0x19A4C116, 0x1E376C08, 0x2748774C, 0x34B0BCB5, 0x391C0CB3, 0x4ED8AA4A, 0x5B9CCA4F, 0x682E6FF3,
    0x748F82EE, 0x78A5636F, 0x84C87814, 0x8CC70208, 0x90BEFFFA, 0xA4506CEB, 0xBEF9A3F7, 0xC67178F2,
)


@functools.lru_cache(maxsize=1)
def _kernel():
    from .triton_moe_gemm import ensure_cc_env

    ensure_cc_env()
    import triton

    from .bitplane_sha256_kernel import compress

    return triton, compress


def sha256_device(value: torch.Tensor) -> torch.Tensor:
    """Hash a contiguous one-dimensional CUDA byte tensor on its current stream."""
    if (not isinstance(value, torch.Tensor) or value.layout != torch.strided or value.device.type != "cuda"
            or value.dtype != torch.uint8 or value.ndim != 1 or not value.is_contiguous()):
        raise ValueError("CUDA SHA-256 requires a contiguous one-dimensional CUDA byte tensor.")
    length = value.numel()
    if length > MAX_SHA256_BYTES:
        raise ValueError("CUDA SHA-256 field exceeds the 1 GiB limit.")
    if not torch.cuda.is_available() or importlib.util.find_spec("triton") is None:
        raise RuntimeError("CUDA SHA-256 requires Triton and a supported SM80+ device.")
    try:
        supported = torch.cuda.get_device_capability(value.device)[0] >= 8
    except (AssertionError, OSError, RuntimeError, ValueError) as exc:
        raise RuntimeError("CUDA SHA-256 requires Triton and a supported SM80+ device.") from exc
    if not supported:
        raise RuntimeError("CUDA SHA-256 requires Triton and a supported SM80+ device.")

    padded = ((length + 9 + 63) // 64) * 64
    blocks = padded // 64
    with torch.cuda.device(value.device):
        stream = torch.cuda.current_stream(value.device)
        if length:
            value.record_stream(stream)
            data = value
        else:
            # Empty CUDA tensors may have a null data pointer; no byte is read.
            data = torch.empty(1, dtype=torch.uint8, device=value.device)
        constants = torch.tensor(_ROUND_CONSTANTS, dtype=torch.uint32, device=value.device)
        state = torch.empty(24, dtype=torch.uint32, device=value.device)
        digest = torch.empty(32, dtype=torch.uint8, device=value.device)
        _, kernel = _kernel()
        for start in range(0, blocks, SHA256_BLOCKS_PER_LAUNCH):
            count = min(SHA256_BLOCKS_PER_LAUNCH, blocks - start)
            kernel[(1,)](data, state, constants, digest, length, padded, start, count, num_warps=1)
    return digest
