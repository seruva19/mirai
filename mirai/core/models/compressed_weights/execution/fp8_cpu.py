"""Optional AVX-512 FP8/BF16 projection and the corresponding torch reference."""

from __future__ import annotations

import ctypes
from pathlib import Path

import torch

from mirai.core.models.compressed_weights.quantization.blockwise_fp8 import (
    BlockwiseFP8Meta,
    dequantize_blockwise_fp8_weight,
    validate_blockwise_fp8_payload,
)


def reference_fp8_matmul(inputs: torch.Tensor, codes: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    """Use MAGI-2's [K,N] weight orientation and BF16 dequantization."""
    meta = BlockwiseFP8Meta(tuple(codes.shape))
    validate_blockwise_fp8_payload(codes, scales, meta)
    weight = dequantize_blockwise_fp8_weight(codes, scales, meta, dtype=inputs.dtype, device=inputs.device)
    return inputs @ weight


class NativeCpuFp8:
    """Explicitly loaded library; unsupported CPUs use the reference path."""

    def __init__(self, path: str) -> None:
        try:
            self._library = ctypes.CDLL(str(Path(path).resolve(strict=True)))
            self._supported = self._library.mirai_fp8_avx512_supported
            self._matmul = self._library.mirai_fp8_avx512_matmul
        except (OSError, AttributeError) as exc:
            raise ValueError(f"Cannot load the FP8 CPU library: {exc}") from exc
        self._supported.argtypes = []
        self._supported.restype = ctypes.c_int
        self._matmul.argtypes = [ctypes.c_void_p] * 4 + [ctypes.c_int64] * 3
        self._matmul.restype = ctypes.c_int
        self.available = bool(self._supported())

    def matmul(self, inputs: torch.Tensor, codes: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
        if (inputs.device.type != "cpu" or codes.device.type != "cpu" or scales.device.type != "cpu"
                or inputs.ndim != 2 or codes.ndim != 2 or inputs.shape[1] != codes.shape[0]):
            raise ValueError("FP8 CPU projection expects CPU [M,K] and [K,N] matrices.")
        if torch.is_grad_enabled() and inputs.requires_grad:
            raise RuntimeError("The FP8 CPU native lane is inference-only.")
        meta = BlockwiseFP8Meta(tuple(codes.shape))
        validate_blockwise_fp8_payload(codes, scales, meta)
        if not self.available or inputs.dtype != torch.bfloat16:
            return reference_fp8_matmul(inputs, codes, scales)
        inputs, codes, scales = inputs.contiguous(), codes.contiguous(), scales.contiguous()
        result = torch.empty((inputs.shape[0], codes.shape[1]), dtype=torch.float32)
        status = self._matmul(inputs.data_ptr(), codes.data_ptr(), scales.data_ptr(), result.data_ptr(),
                              inputs.shape[0], codes.shape[0], codes.shape[1])
        if status != 0:
            raise RuntimeError(f"FP8 CPU projection failed with status {status}.")
        return result.to(inputs.dtype)
