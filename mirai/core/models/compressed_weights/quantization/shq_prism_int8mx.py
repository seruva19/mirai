"""Independent SHq, PrismQuant and integer-exact MXFP4 references.

SHq: https://arxiv.org/abs/2611.02966
PrismQuant: https://arxiv.org/abs/2609.32429
Integer-exact microscaling: https://arxiv.org/abs/2611.00486
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Callable

import torch
import torch.nn.functional as F

from .microscaling_quant import (
    MicroscalingMeta, _decode_e4m3, _encode_e4m3, _unpack_nibbles,
)
from .sm120_grouped_fp4 import GroupedFP4Payload, _ends


def _pack_indices(indices: torch.Tensor, bits: int) -> torch.Tensor:
    """Pack sixteen q-bit LUT indices in little-endian bit order."""
    packed = torch.zeros((*indices.shape[:-1], 2 * bits), dtype=torch.uint8, device=indices.device)
    for i in range(16):
        value = indices[..., i].to(torch.uint8)
        offset = i * bits
        byte, shift = divmod(offset, 8)
        packed[..., byte] |= value << shift
        if shift + bits > 8:
            packed[..., byte + 1] |= value >> (8 - shift)
    return packed


def _unpack_indices(packed: torch.Tensor, bits: int) -> torch.Tensor:
    indices = []
    for i in range(16):
        byte, shift = divmod(i * bits, 8)
        value = packed[..., byte].to(torch.int16) >> shift
        if shift + bits > 8:
            value |= packed[..., byte + 1].to(torch.int16) << (8 - shift)
        indices.append((value & ((1 << bits) - 1)).to(torch.uint8))
    return torch.stack(indices, dim=-1)


def shq_lut(bits: int, alpha: float, offset: float, *, placement: float = 1.0,
            device: torch.device | str = "cpu") -> torch.Tensor:
    """Return the E4M3-encoded SHq lookup table, including placement rounding."""
    if not 2 <= bits <= 6 or not math.isfinite(alpha) or not 0 < alpha <= 20:
        raise ValueError("SHq requires 2..6 bits and finite alpha in (0, 20]")
    if not math.isfinite(offset) or offset > 0:
        raise ValueError("SHq offset must be finite and nonpositive")
    if not any(math.isclose(placement, 2.0 ** (i / 4.0), rel_tol=1e-7) for i in range(4)):
        raise ValueError("SHq placement must be 1, 2**(1/4), 2**(1/2), or 2**(3/4)")
    lattice = torch.linspace(-1, 1, 1 << bits, device=device, dtype=torch.float64)
    levels = torch.sinh(alpha * lattice) + offset
    maximum = levels.abs().amax()
    if not bool(torch.isfinite(maximum).item()) or not bool((maximum > 0).item()):
        raise ValueError("SHq parameters do not define a finite nonzero grid")
    return _encode_e4m3((levels / maximum * placement).float())


@dataclass(frozen=True)
class SHQArtifact:
    """Row-blocked LUT indices, signed FP8 scales and a common multiplier."""

    indices: torch.Tensor
    scales: torch.Tensor
    lut: torch.Tensor
    multiplier: torch.Tensor
    shape: tuple[int, int]
    bits: int

    def validate(self) -> None:
        if not 2 <= self.bits <= 6 or len(self.shape) != 2 or min(self.shape) <= 0:
            raise ValueError("invalid SHq shape or bit width")
        n, k = self.shape
        blocks = (k + 15) // 16
        if (self.indices.dtype != torch.uint8 or self.scales.dtype != torch.uint8
                or self.lut.dtype != torch.uint8 or self.indices.shape != (n, blocks, 2 * self.bits)
                or self.scales.shape != (n, blocks) or self.lut.shape != (1 << self.bits,)):
            raise ValueError("invalid SHq packed payload layout")
        if self.multiplier.ndim != 0 or not self.multiplier.is_floating_point():
            raise ValueError("SHq multiplier must be a floating scalar")
        if len({t.device for t in (self.indices, self.scales, self.lut, self.multiplier)}) != 1:
            raise ValueError("SHq artifact tensors must share a device")
        if any(t.requires_grad for t in (self.indices, self.scales, self.lut, self.multiplier)):
            raise ValueError("SHq artifacts must be frozen")
        if bool(((self.scales & 0x7F) == 0x7F).any().item()) or bool(((self.lut & 0x7F) == 0x7F).any().item()):
            raise ValueError("SHq FP8 values must not contain NaNs")
        if not bool((torch.isfinite(self.multiplier) & (self.multiplier > 0)).item()):
            raise ValueError("SHq multiplier must be finite and positive")

    def state_dict(self) -> dict[str, Any]:
        self.validate()
        return {"version": 1, "indices": self.indices, "scales": self.scales, "lut": self.lut,
                "multiplier": self.multiplier, "shape": self.shape, "bits": self.bits}

    @classmethod
    def from_state_dict(cls, state: dict[str, Any]) -> "SHQArtifact":
        if set(state) != {"version", "indices", "scales", "lut", "multiplier", "shape", "bits"} or state["version"] != 1:
            raise ValueError("unsupported SHq artifact state")
        artifact = cls(state["indices"], state["scales"], state["lut"], state["multiplier"],
                       tuple(state["shape"]), int(state["bits"]))
        artifact.validate()
        return artifact


def shq_quantize(weight: torch.Tensor, *, bits: int = 4, alpha: float = 1.75,
                 offset: float = -0.1875, placement: float = 1.0,
                 channel_rms: torch.Tensor | None = None) -> SHQArtifact:
    """Search 25 scale magnitudes and both mirrors independently for each block."""
    if weight.ndim != 2 or min(weight.shape) <= 0 or not weight.is_floating_point():
        raise ValueError("SHq weights must be a nonempty floating matrix")
    if not bool(torch.isfinite(weight).all().item()):
        raise ValueError("SHq weights must be finite")
    n, k = map(int, weight.shape)
    lut = shq_lut(bits, alpha, offset, placement=placement, device=weight.device)
    levels = _decode_e4m3(lut).double()
    if channel_rms is None:
        importance = torch.ones(k, dtype=torch.float64, device=weight.device)
    else:
        if channel_rms.shape != (k,) or channel_rms.device != weight.device:
            raise ValueError("SHq channel RMS must have one value per input channel")
        importance = channel_rms.detach().double()
        if not bool((torch.isfinite(importance) & (importance >= 0)).all().item()):
            raise ValueError("SHq channel RMS must be finite and nonnegative")
    source = F.pad(weight.detach().double(), (0, (-k) % 16)).reshape(n, -1, 16)
    # Padding is not part of the weighted error, even for an asymmetric grid.
    weights = F.pad(importance.square(), (0, (-k) % 16)).reshape(1, -1, 16)
    max_level = levels.abs().amax()
    maximum = source.abs().amax()
    multiplier = torch.where(maximum > 0, maximum / 448.0 / max_level, torch.ones_like(maximum))
    base = source.abs().amax(dim=-1) / multiplier / max_level
    best_error = torch.full_like(base, float("inf"))
    best_code = torch.zeros_like(base, dtype=torch.uint8)
    best_index = torch.zeros_like(source, dtype=torch.uint8)
    for factor in torch.logspace(math.log10(0.6), math.log10(1.4), 25, device=weight.device, dtype=torch.float64):
        magnitude_code = _encode_e4m3((base * factor).float()) & 0x7F
        magnitude = _decode_e4m3(magnitude_code).double() * multiplier
        for mirror in (False, True):
            scale = -magnitude if mirror else magnitude
            distances = (source.unsqueeze(-1) - scale[..., None, None] * levels).abs()
            index = distances.argmin(dim=-1)
            error = (distances.gather(-1, index.unsqueeze(-1)).squeeze(-1).square() * weights).sum(dim=-1)
            take = error < best_error
            best_error = torch.where(take, error, best_error)
            best_code = torch.where(take, magnitude_code | (0x80 if mirror else 0), best_code)
            best_index = torch.where(take.unsqueeze(-1), index.to(torch.uint8), best_index)
    result = SHQArtifact(_pack_indices(best_index, bits), best_code, lut, multiplier, (n, k), bits)
    result.validate()
    return result


def shq_dequantize(artifact: SHQArtifact, *, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    artifact.validate()
    indices = _unpack_indices(artifact.indices, artifact.bits).long()
    values = _decode_e4m3(artifact.lut).double()[indices]
    # Decode the FP8 magnitude without the selector, then mirror the grid.
    magnitude = _decode_e4m3(artifact.scales & 0x7F).double()
    orientation = torch.where((artifact.scales & 0x80) != 0, -1.0, 1.0)
    values = values * magnitude.unsqueeze(-1) * orientation.unsqueeze(-1) * artifact.multiplier
    return values.reshape(artifact.shape[0], -1)[:, :artifact.shape[1]].to(dtype)


class SHQLinear(torch.nn.Module):
    """Explicit frozen linear adapter over a validated SHq artifact."""

    def __init__(self, artifact: SHQArtifact, bias: torch.Tensor | None = None):
        super().__init__()
        artifact.validate()
        if bias is not None and (bias.shape != (artifact.shape[0],) or bias.device != artifact.indices.device
                                 or not bias.is_floating_point() or bias.requires_grad):
            raise ValueError("SHq bias must be a frozen same-device output vector")
        self.register_buffer("indices", artifact.indices)
        self.register_buffer("scales", artifact.scales)
        self.register_buffer("lut", artifact.lut)
        self.register_buffer("multiplier", artifact.multiplier)
        self.register_buffer("shape", torch.tensor(artifact.shape, dtype=torch.int64, device=artifact.indices.device))
        self.register_buffer("bits", torch.tensor(artifact.bits, dtype=torch.int64, device=artifact.indices.device))
        self.register_buffer("bias", bias)

    @classmethod
    def from_linear(cls, source: torch.nn.Linear, artifact: SHQArtifact) -> "SHQLinear":
        if tuple(source.weight.shape) != artifact.shape or source.weight.device != artifact.indices.device:
            raise ValueError("SHq artifact must match the linear weight shape and device")
        if source.weight.requires_grad or (source.bias is not None and source.bias.requires_grad):
            raise ValueError("SHq linear only replaces frozen weights and bias")
        return cls(artifact, source.bias.detach() if source.bias is not None else None)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        shape = tuple(int(v) for v in self.shape.tolist())
        artifact = SHQArtifact(self.indices, self.scales, self.lut, self.multiplier, shape, int(self.bits.item()))
        work_dtype = torch.float32 if inputs.dtype in (torch.float16, torch.bfloat16) else inputs.dtype
        result = F.linear(inputs.to(work_dtype), shq_dequantize(artifact, dtype=work_dtype),
                          None if self.bias is None else self.bias.to(work_dtype))
        return result.to(inputs.dtype)


@dataclass(frozen=True)
class PrismRotation:
    """G = I-WY^T, followed by normalized block Hadamard mixing."""

    w: torch.Tensor
    y: torch.Tensor
    group_size: int

    def validate(self) -> None:
        if (self.w.ndim != 2 or self.y.shape != self.w.shape or self.w.device != self.y.device
                or not self.w.is_floating_point() or self.y.dtype != self.w.dtype):
            raise ValueError("invalid Prism compact factors")
        d, rank = self.w.shape
        g = self.group_size
        if g < 1 or g & (g - 1) or d == 0 or d % g or rank > d // g:
            raise ValueError("Prism requires a power-of-two group size dividing the width")
        if not bool((torch.isfinite(self.w).all() & torch.isfinite(self.y).all()).item()):
            raise ValueError("Prism factors must be finite")
        if self.w.requires_grad or self.y.requires_grad:
            raise ValueError("Prism calibration factors must be frozen")
        if rank:
            # Evaluate (I-WY^T)^T(I-WY^T)-I in the thin factor span.
            r = torch.linalg.qr(torch.cat((self.w, self.y), dim=1).double(), mode="r").R
            rw, ry = r[:, :rank], r[:, rank:]
            error = -(ry @ rw.T) - (rw @ ry.T) + ry @ (rw.T @ rw) @ ry.T
            tolerance = (5e-5 if self.w.dtype != torch.float64 else 1e-8) * math.sqrt(d)
            if not bool((torch.linalg.vector_norm(error) <= tolerance).item()):
                raise ValueError("Prism compact factors must define an orthogonal rotation")

    def state_dict(self) -> dict[str, Any]:
        self.validate()
        return {"version": 1, "w": self.w, "y": self.y, "group_size": self.group_size}

    @classmethod
    def from_state_dict(cls, state: dict[str, Any]) -> "PrismRotation":
        if set(state) != {"version", "w", "y", "group_size"} or state["version"] != 1:
            raise ValueError("unsupported Prism rotation state")
        result = cls(state["w"], state["y"], int(state["group_size"]))
        result.validate()
        return result


def prism_fit(samples: torch.Tensor, *, group_size: int, rank: int) -> PrismRotation:
    """Fit the Ky Fan alignment to an uncentered calibration second moment."""
    if samples.ndim != 2 or min(samples.shape) <= 0 or not samples.is_floating_point():
        raise ValueError("Prism calibration requires a nonempty floating matrix")
    if not bool(torch.isfinite(samples).all().item()):
        raise ValueError("Prism calibration samples must be finite")
    d = int(samples.shape[1])
    if group_size < 1 or group_size & (group_size - 1) or d % group_size or not 0 <= rank <= d // group_size:
        raise ValueError("invalid Prism group size or rank")
    source = samples.detach().double()
    moment = source.T @ source / source.shape[0]
    _, vectors = torch.linalg.eigh(moment)
    vectors = vectors[:, -rank:].flip(-1) if rank else vectors[:, :0]
    w = source.new_empty((d, 0))
    y = source.new_empty((d, 0))
    for index in range(rank):
        v = vectors[:, index]
        current = v - w @ (y.T @ v)
        anchor = torch.zeros_like(current)
        anchor[index * group_size] = 1
        delta = current - anchor
        norm = torch.linalg.vector_norm(delta)
        if float(norm.item()) < 1e-7:
            continue
        h = delta / norm
        w = torch.cat((w - 2 * h[:, None] * (h @ w)[None, :], 2 * h[:, None]), dim=1)
        y = torch.cat((y, h[:, None]), dim=1)
    state = PrismRotation(w, y, group_size)
    state.validate()
    return state


def _prism_hadamard(rows: torch.Tensor, group_size: int) -> torch.Tensor:
    shape = rows.shape
    blocks = rows.reshape(*shape[:-1], shape[-1] // group_size, group_size)
    stride = 1
    while stride < group_size:
        pairs = blocks.reshape(*blocks.shape[:-1], -1, 2, stride)
        a, b = pairs.unbind(-2)
        blocks = torch.stack((a + b, a - b), dim=-2).reshape_as(blocks)
        stride *= 2
    return (blocks / math.sqrt(group_size)).reshape(shape)


def prism_rotate(rows: torch.Tensor, state: PrismRotation, *, inverse: bool = False) -> torch.Tensor:
    """Apply R to row batches; inverse applies R^T with the correct WY order."""
    state.validate()
    if rows.ndim < 1 or rows.shape[-1] != state.w.shape[0] or rows.device != state.w.device:
        raise ValueError("Prism input width and device must match its rotation")
    source = rows.to(state.w.dtype)
    if inverse:
        source = _prism_hadamard(source, state.group_size)
        result = source - (source @ state.w) @ state.y.T
    else:
        result = source - (source @ state.y) @ state.w.T
        result = _prism_hadamard(result, state.group_size)
    return result.to(rows.dtype)


def prism_affine_int4(rows: torch.Tensor, group_size: int) -> torch.Tensor:
    """Asymmetric per-row group quantizer with a straight-through derivative."""
    if rows.ndim < 1 or group_size <= 0 or rows.shape[-1] % group_size:
        raise ValueError("Prism affine quantization requires complete groups")
    if not bool(torch.isfinite(rows).all().item()):
        raise ValueError("Prism activations must be finite")
    blocks = rows.double().reshape(*rows.shape[:-1], -1, group_size)
    lo, hi = blocks.amin(dim=-1, keepdim=True), blocks.amax(dim=-1, keepdim=True)
    scale = (hi - lo) / 15.0
    safe = torch.where(scale > 0, scale, torch.ones_like(scale))
    decoded = torch.round((blocks - lo) / safe).clamp(0, 15) * scale + lo
    return rows + (decoded.reshape_as(rows).to(rows.dtype) - rows).detach()


def prism_linear(inputs: torch.Tensor, weight: torch.Tensor, state: PrismRotation) -> torch.Tensor:
    """Rotate both operands, then asymmetrically quantize the activation groups."""
    if inputs.ndim != 2 or weight.ndim != 2 or inputs.shape[1] != weight.shape[1]:
        raise ValueError("Prism linear requires [M,K] inputs and [N,K] weights")
    x = prism_affine_int4(prism_rotate(inputs, state), state.group_size)
    rotated_weight = prism_rotate(weight, state)
    work_dtype = torch.float32 if inputs.dtype in (torch.float16, torch.bfloat16) else inputs.dtype
    return (x.to(work_dtype) @ rotated_weight.to(work_dtype).T).to(inputs.dtype)


class PrismLinear(torch.nn.Module):
    """Explicit frozen linear adapter with calibrated Prism factors."""

    def __init__(self, weight: torch.Tensor, state: PrismRotation, bias: torch.Tensor | None = None):
        super().__init__()
        state.validate()
        if (weight.ndim != 2 or not weight.is_floating_point() or weight.requires_grad
                or weight.device != state.w.device or weight.shape[1] != state.w.shape[0]):
            raise ValueError("Prism weight must be a matching frozen matrix")
        if bias is not None and (bias.shape != (weight.shape[0],) or bias.device != weight.device
                                 or not bias.is_floating_point() or bias.requires_grad):
            raise ValueError("Prism bias must be a frozen same-device output vector")
        self.register_buffer("weight", weight)
        self.register_buffer("w", state.w)
        self.register_buffer("y", state.y)
        self.register_buffer("group_size", torch.tensor(state.group_size, dtype=torch.int64, device=weight.device))
        self.register_buffer("bias", bias)

    @classmethod
    def from_linear(cls, source: torch.nn.Linear, state: PrismRotation) -> "PrismLinear":
        if source.weight.requires_grad or (source.bias is not None and source.bias.requires_grad):
            raise ValueError("Prism linear only replaces frozen weights and bias")
        return cls(source.weight.detach(), state, source.bias.detach() if source.bias is not None else None)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        state = PrismRotation(self.w, self.y, int(self.group_size.item()))
        result = prism_linear(inputs, self.weight, state)
        return result if self.bias is None else result + self.bias.to(result.dtype)


def doubled_e2m1(codes: torch.Tensor) -> torch.Tensor:
    """Decode every E2M1 nibble to its exact doubled integer, including +/-0."""
    if codes.dtype != torch.uint8 or bool((codes > 15).any().item()):
        raise ValueError("E2M1 codes must be uint8 nibbles")
    return _doubled_e2m1_unchecked(codes)


def _doubled_e2m1_unchecked(codes: torch.Tensor) -> torch.Tensor:
    table = torch.tensor((0, 1, 2, 3, 4, 6, 8, 12), dtype=torch.int8, device=codes.device)
    magnitude = table[(codes & 7).long()]
    return torch.where((codes & 8) != 0, -magnitude, magnitude)


def _decode_mx_weight(codes: torch.Tensor, scales: torch.Tensor, meta: MicroscalingMeta) -> torch.Tensor:
    n, k = meta.shape
    values = doubled_e2m1(_unpack_nibbles(codes).reshape(-1)[:n * k]).double()
    block = torch.arange(n * k, device=codes.device) // 32
    exponent = scales.reshape(-1)[block].to(torch.int32) - 127
    return torch.ldexp(values, exponent - 1).reshape(n, k)


def _int8_mx_reference(inputs: torch.Tensor, codes: torch.Tensor, scales: torch.Tensor,
                       meta: MicroscalingMeta, ends: tuple[int, ...]) -> torch.Tensor:
    n, k = meta.shape
    result = torch.zeros((inputs.shape[0], n), dtype=torch.float64, device=inputs.device)
    start = 0
    for expert, stop in enumerate(ends):
        if stop == start:
            continue
        x = inputs[start:stop].double()
        padded = F.pad(x, (0, (-k) % 32)).reshape(stop - start, -1, 32)
        xmax = padded.abs().amax(dim=-1)
        xs = xmax / 127.0
        safe = torch.where(xs > 0, xs, torch.ones_like(xs))
        qx = torch.round(padded / safe.unsqueeze(-1)).clamp(-127, 127).to(torch.int8).reshape(stop - start, -1)[:, :k]
        qw = doubled_e2m1(_unpack_nibbles(codes[expert]).reshape(-1)[:n * k]).reshape(n, k)
        ws = scales[expert].reshape(-1)
        for output in range(n):
            column = 0
            while column < k:
                wb = (output * k + column) // 32
                end = min(k, column + (32 - column % 32), column + (32 - (output * k + column) % 32))
                partial = (qx[:, column:end].to(torch.int64) * qw[output, column:end].to(torch.int64)).sum(dim=-1)
                exponent = ws[wb].to(torch.int32) - 128
                # FP64 prevents an intermediate scale product from overflowing FP32.
                result[start:stop, output] += torch.ldexp(partial.double() * xs[:, column // 32], exponent)
                column = end
        start = stop
    return result.to(inputs.dtype)


def _int8_mx_native(inputs: torch.Tensor, codes: torch.Tensor, scales: torch.Tensor,
                    meta: MicroscalingMeta, ends: tuple[int, ...]) -> torch.Tensor:
    n, k = meta.shape
    if inputs.device.type != "cuda" or torch.cuda.get_device_capability(inputs.device) not in {(8, 0), (8, 6)}:
        raise RuntimeError("INT8 MXFP4 provider requires CUDA SM80 or SM86")
    if (inputs.dtype != torch.bfloat16 or not inputs.is_contiguous() or not codes.is_contiguous()
            or not scales.is_contiguous() or k % 32 or n % 16):
        raise RuntimeError("INT8 MXFP4 provider requires contiguous BF16 input and payload, K divisible by 32 and N divisible by 16")
    try:
        import mirai_int8_mxfp4_provider as provider
    except (ImportError, OSError) as exc:
        raise RuntimeError("INT8 MXFP4 provider is not installed") from exc
    supports = getattr(provider, "supports_grouped_int8_mxfp4_v1", None)
    execute = getattr(provider, "grouped_int8_mxfp4_v1", None)
    capability = torch.cuda.get_device_capability(inputs.device)
    if not callable(supports) or not callable(execute) or supports(capability=capability, rows=inputs.shape[0],
                                                                   n=n, k=k, groups=len(ends)) is not True:
        raise RuntimeError("INT8 MXFP4 provider does not support this exact device and geometry")
    if not inputs.shape[0]:
        return inputs.new_empty((0, n))
    boundaries = torch.tensor(ends, dtype=torch.int32, device=inputs.device)
    output = execute(inputs, codes, scales, boundaries)
    if not isinstance(output, torch.Tensor) or output.shape != (inputs.shape[0], n) or output.device != inputs.device or output.dtype != inputs.dtype:
        raise RuntimeError("INT8 MXFP4 provider returned an invalid output")
    return output


def _int8_mx_torch_math(inputs: torch.Tensor, codes: torch.Tensor, scales: torch.Tensor,
                        meta: MicroscalingMeta, ends: tuple[int, ...],
                        int_mm: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
                        *, row_chunk: int = 256) -> torch.Tensor:
    """Blockwise integer dots using a PyTorch-compatible INT8 matmul callable."""
    n, k = meta.shape
    if k % 32:
        raise RuntimeError("PyTorch INT8 MXFP4 requires K divisible by 32")
    if row_chunk <= 0:
        raise ValueError("INT8 MXFP4 row chunk must be positive")
    result = torch.empty((inputs.shape[0], n), dtype=inputs.dtype, device=inputs.device)
    padded_n = (n + 15) // 16 * 16
    blocks = k // 32
    start = 0
    for expert, stop in enumerate(ends):
        if stop == start:
            continue
        expert_codes = codes[expert].reshape(n, blocks, 16)
        expert_scales = scales[expert].reshape(n, blocks)
        for row_start in range(start, stop, row_chunk):
            row_stop = min(row_start + row_chunk, stop)
            rows = row_stop - row_start
            padded_rows = max(32, (rows + 15) // 16 * 16)
            total = torch.zeros((rows, n), dtype=torch.float64, device=inputs.device)
            for block in range(blocks):
                x = inputs[row_start:row_stop, block * 32:(block + 1) * 32].double()
                xs = x.abs().amax(dim=-1) / 127.0
                safe = torch.where(xs > 0, xs, torch.ones_like(xs))
                qx = torch.round(x / safe.unsqueeze(-1)).clamp(-127, 127).to(torch.int8)
                lhs = F.pad(qx, (0, 0, 0, padded_rows - rows)).contiguous()
                qw = _doubled_e2m1_unchecked(_unpack_nibbles(expert_codes[:, block]))
                rhs = F.pad(qw, (0, 0, 0, padded_n - n)).contiguous().T
                partial = int_mm(lhs, rhs)
                if (not isinstance(partial, torch.Tensor) or partial.dtype != torch.int32
                        or partial.device != inputs.device or partial.shape != (padded_rows, padded_n)):
                    raise RuntimeError("PyTorch INT8 MXFP4 matmul returned an invalid result")
                exponent = expert_scales[:, block].to(torch.int32) - 128
                total += torch.ldexp(partial[:rows, :n].double() * xs[:, None], exponent[None, :])
            result[row_start:row_stop] = total.to(inputs.dtype)
        start = stop
    return result


def _int8_mx_torch(inputs: torch.Tensor, codes: torch.Tensor, scales: torch.Tensor,
                   meta: MicroscalingMeta, ends: tuple[int, ...]) -> torch.Tensor:
    if inputs.device.type != "cuda" or torch.cuda.get_device_capability(inputs.device) not in {(8, 0), (8, 6)}:
        raise RuntimeError("PyTorch INT8 MXFP4 requires CUDA SM80 or SM86")
    if meta.shape[1] % 32:
        raise RuntimeError("PyTorch INT8 MXFP4 requires K divisible by 32")
    int_mm = getattr(torch, "_int_mm", None)
    if not callable(int_mm):
        raise RuntimeError("PyTorch INT8 MXFP4 requires torch._int_mm")
    try:
        return _int8_mx_torch_math(inputs, codes, scales, meta, ends, int_mm)
    except torch.cuda.OutOfMemoryError:
        raise
    except (NotImplementedError, RuntimeError) as exc:
        raise RuntimeError("PyTorch INT8 MXFP4 torch._int_mm execution failed") from exc


class _Int8MX(torch.autograd.Function):
    @staticmethod
    def forward(ctx, inputs, codes, scales, meta, ends, native, torch_sm80):
        ctx.save_for_backward(codes, scales)
        ctx.meta, ctx.ends, ctx.input_dtype = meta, ends, inputs.dtype
        if native:
            return _int8_mx_native(inputs, codes, scales, meta, ends)
        if torch_sm80:
            return _int8_mx_torch(inputs, codes, scales, meta, ends)
        return _int8_mx_reference(inputs, codes, scales, meta, ends)

    @staticmethod
    def backward(ctx, grad_output):
        codes, scales = ctx.saved_tensors
        pieces = []
        start = 0
        for group, stop in enumerate(ctx.ends):
            if stop > start:
                weight = _decode_mx_weight(codes[group], scales[group], ctx.meta)
                pieces.append(grad_output[start:stop].double() @ weight)
            start = stop
        dx = torch.cat(pieces) if pieces else grad_output.new_empty((0, ctx.meta.shape[1]))
        return dx.to(ctx.input_dtype), None, None, None, None, None, None


def grouped_int8_mxfp4(inputs: torch.Tensor, payload: GroupedFP4Payload, boundaries: torch.Tensor,
                       *, native: bool = False, torch_sm80: bool = False) -> torch.Tensor:
    """Execute grouped per-block INT8 x doubled-E2M1 with activation STE."""
    if native and torch_sm80:
        raise ValueError("INT8 MXFP4 execution backends are mutually exclusive")
    payload.validate()
    if payload.meta.format != "mxfp4":
        raise ValueError("INT8 MXFP4 requires the canonical MXFP4 payload")
    if inputs.ndim != 2 or not inputs.is_floating_point() or inputs.shape[1] != payload.meta.shape[1]:
        raise ValueError("INT8 MXFP4 inputs must be floating [rows, K] matching the payload")
    if inputs.device != payload.codes.device or boundaries.device != inputs.device:
        raise ValueError("INT8 MXFP4 inputs, payload and boundaries must share a device")
    if not bool(torch.isfinite(inputs).all().item()):
        raise ValueError("INT8 MXFP4 inputs must be finite")
    layout = _ends(boundaries, rows=int(inputs.shape[0]), columns=int(inputs.shape[1]), fmt="mxfp4")
    if len(layout.ends) != payload.codes.shape[0]:
        raise ValueError("INT8 MXFP4 group count must match the payload")
    return _Int8MX.apply(inputs, payload.codes, payload.scales, payload.meta, layout.ends, native, torch_sm80)
