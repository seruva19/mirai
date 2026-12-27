"""Opt-in compression of autograd-saved activation tensors.

The randomized range projection follows the online activation-compression
family introduced by LoRAct (arXiv:2509.23472). Mirai keeps an uncompressed
reference path and only accepts a factorization when it stores fewer elements.
"""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass
from functools import lru_cache, partial
from math import log10, prod, sqrt
from typing import Any

try:
    import torch
except ModuleNotFoundError:  # pragma: no cover
    torch = None  # type: ignore[assignment]


@dataclass(frozen=True)
class _LowRankSavedTensor:
    left: Any
    right: Any
    shape: tuple[int, ...]
    dtype: Any


@dataclass(frozen=True)
class _Int8SavedRows:
    codes: Any
    scales: Any
    dtype: Any
    device: Any = None
    host_ready: Any = None
    code_shape: tuple[int, ...] | None = None
    mask: Any = None


@dataclass(frozen=True)
class _Int8SavedBlocks:
    codes: Any
    scales: Any
    shape: tuple[int, ...]
    dtype: Any


@dataclass(frozen=True)
class _Fp8E4M3SavedBlocks:
    codes: Any
    scales: Any
    shape: tuple[int, ...]
    dtype: Any


class _BlockActivationCompression:
    def __init__(self, *, min_bytes: int, block_size: int = 256) -> None:
        if min_bytes < 0:
            raise ValueError("Activation compression minimum bytes must be non-negative.")
        if block_size not in {64, 128, 256}:
            raise ValueError("Activation compression block size must be 64, 128, or 256.")
        self.min_bytes = min_bytes
        self.block_size = int(block_size)
        self.compressed_tensors = 0
        self.original_bytes = 0
        self.stored_bytes = 0

    def _pack(self, tensor):
        if (
            not tensor.requires_grad or tensor.is_leaf or tensor.ndim < 2
            or tensor.dtype not in {torch.float16, torch.bfloat16, torch.float32}
            or tensor.layout != torch.strided or tensor.nbytes < self.min_bytes
        ):
            return tensor
        base = tensor._base
        if base is not None and base.is_leaf:
            return tensor
        block = self.block_size
        count = tensor.numel()
        padded = count + (-count) % block
        stored_bytes = padded + 4 * (padded // block)
        if stored_bytes >= tensor.nbytes:
            return tensor
        values = torch.nn.functional.pad(tensor.detach().reshape(-1).float(), (0, padded - count)).view(-1, block)
        packed = self._encode(values, tuple(tensor.shape), tensor.dtype)
        self.compressed_tensors += 1
        self.original_bytes += tensor.nbytes
        self.stored_bytes += stored_bytes
        return packed

    def context(self):
        return torch.autograd.graph.saved_tensors_hooks(self._pack, self._unpack)


class Int8ActivationCompression(_BlockActivationCompression):
    """Compress non-leaf activations with per-block INT8 codes and FP32 scales."""

    @staticmethod
    def _encode(values, shape, dtype):
        finite = torch.where(torch.isfinite(values), values, 0.0)
        scales = (finite.abs().amax(dim=1, keepdim=True) / 126).clamp_min_(torch.finfo(torch.float32).tiny)
        codes = (finite / scales).round_().clamp_(-126, 126).to(torch.int8)
        # Reserved codes preserve exceptional values without a device-to-host flag.
        codes.masked_fill_(torch.isnan(values), -128)
        codes.masked_fill_(torch.isneginf(values), -127)
        codes.masked_fill_(torch.isposinf(values), 127)
        return _Int8SavedBlocks(codes, scales, shape, dtype)

    @staticmethod
    def _unpack(value):
        if not isinstance(value, _Int8SavedBlocks):
            return value
        codes = value.codes
        decoded = codes.float() * value.scales
        decoded.masked_fill_(codes == -128, float("nan"))
        decoded.masked_fill_(codes == -127, -float("inf"))
        decoded.masked_fill_(codes == 127, float("inf"))
        return decoded.flatten()[:prod(value.shape)].view(value.shape).to(value.dtype)


class Fp8E4M3BlockActivationCompression(_BlockActivationCompression):
    """Compress non-leaf activations with E4M3 codes and per-block FP32 scales."""

    @staticmethod
    def _encode(values, shape, dtype):
        finite = torch.where(torch.isfinite(values), values, 0.0)
        scales = (finite.abs().amax(dim=1, keepdim=True) / 416.0).clamp_min_(torch.finfo(torch.float32).tiny)
        scaled = (finite / scales).clamp_(-416.0, 416.0)
        # Select reserved codes in FP32 before casting to E4M3.
        scaled = torch.where(torch.isposinf(values), 448.0, scaled)
        scaled = torch.where(torch.isneginf(values), -448.0, scaled)
        scaled = torch.where(torch.isnan(values), float("nan"), scaled)
        codes = scaled.to(torch.float8_e4m3fn)
        return _Fp8E4M3SavedBlocks(codes, scales, shape, dtype)

    @staticmethod
    def _unpack(value):
        if not isinstance(value, _Fp8E4M3SavedBlocks):
            return value
        raw = value.codes.float()
        decoded = raw * value.scales
        decoded = torch.where(raw == 448.0, float("inf"), decoded)
        decoded = torch.where(raw == -448.0, -float("inf"), decoded)
        return decoded.flatten()[:prod(value.shape)].view(value.shape).to(value.dtype)


@lru_cache(maxsize=None)
def training_cuda_copy_streams(device):
    return torch.cuda.Stream(device=device), torch.cuda.Stream(device=device)


def _pack_int8_saved_rows(tensor, *, offload=False, lz4=False, bitpack=False):
    if tensor.ndim != 2 or tensor.dtype not in {torch.float16, torch.bfloat16, torch.float32}:
        return tensor.detach()
    rows, width = tensor.shape
    if rows == 0 or width + 4 >= width * tensor.element_size():
        return tensor.detach()
    values = tensor.detach().float()
    scales = (values.abs().amax(dim=1, keepdim=True) / 127).clamp_min_(torch.finfo(torch.float32).tiny)
    # The row maximum carries NaN/Inf through reduction, but int8 cannot.
    scales = torch.where(torch.isfinite(scales), scales, float("nan"))
    codes = (values / scales).round_().clamp_(-127, 127).to(torch.int8)
    if offload and tensor.is_cuda:
        code_shape = None
        mask = None
        if bitpack and codes.numel() >= 65536:
            from .zero_bitpack import pack_zero_bitmap

            packed = pack_zero_bitmap(codes)
            if packed is not None:
                code_shape = tuple(codes.shape)
                codes, mask = packed
        if lz4 and codes.numel() >= 65536:
            from .nvcomp_lz4 import encode_cuda_lz4

            encoded = encode_cuda_lz4(codes)
            if encoded is not None:
                code_shape = tuple(codes.shape)
                codes = encoded
        device = tensor.device
        d2h, _ = training_cuda_copy_streams(device)
        d2h.wait_stream(torch.cuda.current_stream(device))
        with torch.cuda.stream(d2h):
            host_codes = torch.empty_like(codes, device="cpu", pin_memory=True)
            host_scales = torch.empty_like(scales, device="cpu", pin_memory=True)
            host_codes.copy_(codes, non_blocking=True)
            host_scales.copy_(scales, non_blocking=True)
            host_mask = None
            if mask is not None:
                host_mask = torch.empty_like(mask, device="cpu", pin_memory=True)
                host_mask.copy_(mask, non_blocking=True)
                mask.record_stream(d2h)
            codes.record_stream(d2h)
            scales.record_stream(d2h)
            ready = d2h.record_event()
        return _Int8SavedRows(host_codes, host_scales, tensor.dtype, device, ready, code_shape, host_mask)
    return _Int8SavedRows(codes, scales, tensor.dtype)


def _unpack_int8_saved_rows(value):
    if not isinstance(value, _Int8SavedRows):
        return value
    codes, scales = value.codes, value.scales
    mask = value.mask
    if value.host_ready is not None:
        _, h2d = training_cuda_copy_streams(value.device)
        compute = torch.cuda.current_stream(value.device)
        with torch.cuda.stream(h2d):
            h2d.wait_event(value.host_ready)
            codes = codes.to(value.device, non_blocking=True)
            scales = scales.to(value.device, non_blocking=True)
            if mask is not None:
                mask = mask.to(value.device, non_blocking=True)
            ready = h2d.record_event()
        compute.wait_event(ready)
        codes.record_stream(compute)
        scales.record_stream(compute)
        if mask is not None:
            mask.record_stream(compute)
    if mask is not None:
        from .zero_bitpack import unpack_zero_bitmap

        codes = unpack_zero_bitmap(codes, mask, value.code_shape, dtype=torch.int8)
    elif value.code_shape is not None:
        from .nvcomp_lz4 import decode_cuda_lz4

        decoded = torch.empty(value.code_shape, device=value.device, dtype=torch.int8)
        decode_cuda_lz4(codes, decoded)
        codes = decoded
    return (codes.float() * scales).to(value.dtype)


def int8_saved_rows_context(*, offload=False, lz4=False, bitpack=False):
    """Compress saved activation rows in a scope with no saved float weights."""
    if (lz4 or bitpack) and not offload or (lz4 and bitpack):
        raise ValueError("Select one activation compression codec with checkpoint offload enabled.")
    pack = partial(_pack_int8_saved_rows, offload=True, lz4=lz4, bitpack=bitpack) if offload else _pack_int8_saved_rows
    return torch.autograd.graph.saved_tensors_hooks(pack, _unpack_int8_saved_rows)


class LowRankActivationCompression:
    """Saved-tensor hook using a deterministic randomized range projection."""

    def __init__(self, *, rank: int, min_bytes: int, seed: int = 0) -> None:
        if int(rank) <= 0:
            raise ValueError("Activation compression rank must be positive.")
        if int(min_bytes) < 0:
            raise ValueError("Activation compression minimum bytes must be non-negative.")
        self.rank = int(rank)
        self.min_bytes = int(min_bytes)
        self.seed = int(seed)
        self.compressed_tensors = 0
        self.original_bytes = 0
        self.stored_bytes = 0

    def _pack(self, tensor: Any) -> Any:
        if (
            not isinstance(tensor, torch.Tensor)
            or not tensor.is_floating_point()
            or tensor.ndim < 2
            or tensor.numel() * tensor.element_size() < self.min_bytes
        ):
            return tensor
        rows = int(tensor.numel() // tensor.shape[-1])
        columns = int(tensor.shape[-1])
        rank = min(self.rank, rows, columns)
        if rank <= 0 or rank * (rows + columns) >= rows * columns:
            return tensor
        matrix = tensor.detach().reshape(rows, columns)
        generator = torch.Generator(device=matrix.device)
        generator.manual_seed(self.seed + self.compressed_tensors)
        omega = torch.randn(
            columns,
            rank,
            device=matrix.device,
            dtype=torch.float32,
            generator=generator,
        )
        left, _ = torch.linalg.qr(matrix.float() @ omega, mode="reduced")
        right = left.transpose(0, 1) @ matrix.float()
        left = left.to(dtype=tensor.dtype)
        right = right.to(dtype=tensor.dtype)
        original_bytes = tensor.numel() * tensor.element_size()
        stored_bytes = (left.numel() + right.numel()) * left.element_size()
        if stored_bytes >= original_bytes:
            return tensor
        self.compressed_tensors += 1
        self.original_bytes += int(original_bytes)
        self.stored_bytes += int(stored_bytes)
        return _LowRankSavedTensor(
            left=left,
            right=right,
            shape=tuple(int(value) for value in tensor.shape),
            dtype=tensor.dtype,
        )

    @staticmethod
    def _unpack(value: Any) -> Any:
        if not isinstance(value, _LowRankSavedTensor):
            return value
        return (value.left.float() @ value.right.float()).reshape(value.shape).to(value.dtype)

    def context(self):
        if torch is None:  # pragma: no cover
            return nullcontext()
        return torch.autograd.graph.saved_tensors_hooks(self._pack, self._unpack)


def _activation_compressor(codec: str, *, rank: int, min_bytes: int, seed: int, block_size: int):
    if codec in {"int8", "int8_block"}:
        return Int8ActivationCompression(min_bytes=min_bytes, block_size=block_size)
    if codec == "fp8_e4m3_block":
        return Fp8E4M3BlockActivationCompression(min_bytes=min_bytes, block_size=block_size)
    if codec == "low_rank":
        return LowRankActivationCompression(rank=rank, min_bytes=min_bytes, seed=seed)
    raise ValueError("Activation compression codec must be low_rank, int8, int8_block, or fp8_e4m3_block.")


def activation_compression_context(
    *,
    enabled: bool,
    rank: int,
    min_bytes: int,
    seed: int = 0,
    codec: str = "low_rank",
    block_size: int = 256,
):
    if not enabled:
        return nullcontext()
    codec_key = str(codec).strip().lower()
    return _activation_compressor(
        codec_key, rank=rank, min_bytes=min_bytes, seed=seed, block_size=block_size,
    ).context()


@dataclass(frozen=True)
class ActivationCompressionSQNR:
    codec: str
    block_size: int
    sqnr_db: float
    max_abs_err: float
    rel_l2_err: float
    original_bytes: int
    stored_bytes: int
    compression_ratio: float


def measure_activation_compression_sqnr(
    tensor,
    *,
    codecs=("low_rank", "int8_block", "fp8_e4m3_block"),
    block_size=256,
    rank=32,
    seed=0,
) -> dict[str, ActivationCompressionSQNR]:
    """Measure reconstruction error and storage for a floating activation tensor."""
    if not tensor.is_floating_point() or tensor.ndim < 2:
        raise ValueError("SQNR measurement requires a floating tensor with at least two dimensions.")
    with torch.enable_grad():
        probe = tensor.detach().clone().requires_grad_(True) * 1.0
    ref = tensor.detach().double()
    ref_nan = torch.isnan(ref)
    ref_posinf = torch.isposinf(ref)
    ref_neginf = torch.isneginf(ref)
    ref_finite = torch.isfinite(ref)
    ref_finite_vals = ref[ref_finite]
    signal_power = ref_finite_vals.square().sum().item() if ref_finite_vals.numel() else 0.0
    original_bytes = tensor.nbytes
    results = {}
    for codec in codecs:
        codec_key = str(codec).strip().lower()
        compressor = _activation_compressor(
            codec_key, rank=rank, min_bytes=0, seed=seed, block_size=block_size,
        )
        packed = compressor._pack(probe) if probe.numel() else probe
        rec = compressor._unpack(packed).detach().double()
        specials_ok = (
            bool(torch.equal(torch.isnan(rec), ref_nan))
            and bool(torch.equal(torch.isposinf(rec), ref_posinf))
            and bool(torch.equal(torch.isneginf(rec), ref_neginf))
            and bool(torch.isfinite(rec[ref_finite]).all().item())
        )
        if not specials_ok:
            sqnr_db = -float("inf")
            max_abs_err = float("inf")
            rel_l2_err = float("inf")
        else:
            finite_error = ref_finite_vals - rec[ref_finite]
            noise_power = finite_error.square().sum().item() if finite_error.numel() else 0.0
            max_abs_err = finite_error.abs().amax().item() if finite_error.numel() else 0.0
            if noise_power == 0.0:
                sqnr_db = float("inf") if signal_power > 0.0 else 0.0
                rel_l2_err = 0.0
            elif signal_power == 0.0:
                sqnr_db = -float("inf")
                rel_l2_err = float("inf")
            else:
                sqnr_db = 10.0 * log10(signal_power / noise_power)
                rel_l2_err = sqrt(noise_power / signal_power)
        stored_bytes = compressor.stored_bytes if packed is not probe else original_bytes
        results[codec_key] = ActivationCompressionSQNR(
            codec=codec_key,
            block_size=block_size,
            sqnr_db=sqnr_db,
            max_abs_err=max_abs_err,
            rel_l2_err=rel_l2_err,
            original_bytes=original_bytes,
            stored_bytes=stored_bytes,
            compression_ratio=original_bytes / max(stored_bytes, 1),
        )
    return results


INT4_BLOCK128_SIZE = 128
INT4_BLOCK128_PACKED_BYTES = 64
INT4_BLOCK128_METADATA_BYTES = 4
INT4_BLOCK128_OUTLIER_METADATA_BYTES = 12
INT4_BLOCK128_TOTAL_BYTES = INT4_BLOCK128_PACKED_BYTES + INT4_BLOCK128_METADATA_BYTES
INT4_BLOCK128_OUTLIER_TOTAL_BYTES = INT4_BLOCK128_PACKED_BYTES + INT4_BLOCK128_OUTLIER_METADATA_BYTES


@lru_cache(maxsize=16)
def _orthonormal_hadamard_128(device_str: str):
    """Build and cache the orthonormal 128x128 Walsh-Hadamard matrix (H / sqrt(128))."""
    h = torch.tensor([[1.0]], dtype=torch.float32)
    for _ in range(7):
        top = torch.cat((h, h), dim=1)
        bottom = torch.cat((h, -h), dim=1)
        h = torch.cat((top, bottom), dim=0)
    h = h * (1.0 / sqrt(float(INT4_BLOCK128_SIZE)))
    return h.to(device=torch.device(device_str))


def fwht_block128(blocks):
    """Apply the orthonormal length-128 Walsh-Hadamard transform along the last dimension."""
    if blocks.shape[-1] != INT4_BLOCK128_SIZE:
        raise ValueError(f"fwht_block128 requires last dimension {INT4_BLOCK128_SIZE}, got {blocks.shape[-1]}.")
    h = _orthonormal_hadamard_128(str(blocks.device))
    with torch.autocast(device_type=blocks.device.type, enabled=False):
        return blocks.float() @ h


def estimate_int4_block128_bytes(numel: int, *, outlier: bool = False) -> int:
    """Exact serialized host byte count for int4_block128 or int4_block128_outlier."""
    count = int(numel)
    if count < 0:
        raise ValueError("numel must be non-negative.")
    num_blocks = (count + INT4_BLOCK128_SIZE - 1) // INT4_BLOCK128_SIZE
    per_block = INT4_BLOCK128_OUTLIER_TOTAL_BYTES if outlier else INT4_BLOCK128_TOTAL_BYTES
    return num_blocks * per_block


def encode_int4_block128(tensor, *, outlier: bool = False):
    """Encode an arbitrary-shape tensor with orthonormal FWHT-128 and symmetric INT4 [-7, 7] packing.

    Fails closed on NaN or Inf values rather than silently corrupting boundary activations.
    Returns ``(packed_uint8, metadata_fp32)`` with exact total size
    ``68 * ceil(numel / 128)`` bytes (or ``76 * ceil(numel / 128)`` with ``outlier=True``).
    """
    flat = tensor.detach().reshape(-1).float()
    numel = flat.numel()
    meta_cols = 3 if outlier else 1
    if numel == 0:
        empty_packed = torch.empty((0, INT4_BLOCK128_PACKED_BYTES), dtype=torch.uint8, device=flat.device)
        empty_meta = torch.empty((0, meta_cols), dtype=torch.float32, device=flat.device)
        return empty_packed, empty_meta
    if not bool(torch.isfinite(flat).all().item()):
        raise ValueError("int4_block128 boundary codec rejects NaN or Inf activation values.")
    with torch.autocast(device_type=flat.device.type, enabled=False):
        pad = (-numel) % INT4_BLOCK128_SIZE
        if pad:
            flat = torch.nn.functional.pad(flat, (0, pad))
        blocks = flat.reshape(-1, INT4_BLOCK128_SIZE).float()
        if outlier:
            index = blocks.abs().argmax(dim=1, keepdim=True)
            peak = blocks.gather(1, index).float()
            blocks = blocks.scatter(1, index, 0.0)
        rotated = fwht_block128(blocks)
        if not bool(torch.isfinite(rotated).all().item()):
            raise ValueError("int4_block128 boundary codec overflowed during FWHT transform.")
        max_abs = rotated.abs().amax(dim=1, keepdim=True)
        scale = (max_abs / 7.0).clamp_min(torch.finfo(torch.float32).tiny).float()
        if not bool(torch.isfinite(scale).all().item()):
            raise ValueError("int4_block128 boundary codec produced non-finite block scales.")
        q = torch.round(rotated / scale).clamp(-7.0, 7.0).to(torch.int16)
        u4 = (q + 7).to(torch.uint8)
        packed = u4[:, 0::2] | (u4[:, 1::2] << 4)
        metadata = torch.cat((scale, index.float(), peak), dim=1).float() if outlier else scale.float()
    return packed.contiguous(), metadata.contiguous()


def decode_int4_block128(packed, metadata, orig_shape: tuple[int, ...], orig_dtype, device, *, outlier: bool = False):
    """Decode packed FWHT-128 INT4 boundary blocks back to ``(orig_shape, orig_dtype, device)``."""
    numel = prod(orig_shape)
    if numel == 0:
        return torch.empty(orig_shape, dtype=orig_dtype, device=device)
    target_device = torch.device(device)
    with torch.autocast(device_type=target_device.type, enabled=False):
        packed_dev = packed.to(device=target_device, non_blocking=True)
        meta_dev = metadata.to(device=target_device, non_blocking=True).to(dtype=torch.float32)
        lo = (packed_dev & 0x0F).to(torch.int16) - 7
        hi = ((packed_dev >> 4) & 0x0F).to(torch.int16) - 7
        unpacked = torch.stack((lo, hi), dim=-1).reshape(-1, INT4_BLOCK128_SIZE).to(dtype=torch.float32)
        rotated = unpacked * meta_dev[:, :1]
        restored = fwht_block128(rotated).float()
        if outlier:
            restored.scatter_(1, meta_dev[:, 1:2].long(), meta_dev[:, 2:3].float())
        if not bool(torch.isfinite(restored).all().item()):
            raise ValueError("int4_block128 boundary codec produced non-finite values during decode.")
        return restored.reshape(-1)[:numel].reshape(orig_shape).to(dtype=orig_dtype)
