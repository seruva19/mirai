"""Portable FP4 training primitives and teacher-forced distillation.

References: https://arxiv.org/abs/2607.24953,
https://arxiv.org/abs/2611.39032, https://arxiv.org/abs/2610.32229,
https://arxiv.org/abs/2610.24343, https://arxiv.org/abs/2601.22813,
and https://arxiv.org/abs/2609.33601. The numerical reference operations
remain unfused; exact LRMoE dW fusion is an optional, owner-gated Triton path.
"""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
import hashlib
import math
import threading
from typing import Any, Callable, Iterator, Protocol, Sequence

import torch
import torch.nn.functional as F
from torch.autograd.function import once_differentiable

from mirai.core.models.compressed_weights.execution.pact_nvfp4_lora import PactTensor, pack_pact_tensor
from mirai.core.models.compressed_weights.quantization.microscaling_quant import (
    MicroscalingMeta,
    _decode_e2m1,
    _decode_e4m3,
    _decode_e8m0,
    _encode_e2m1,
    _encode_e4m3,
    _encode_e8m0,
    _pack_nibbles,
    _unpack_nibbles,
    dequantize_microscaling,
    quantize_microscaling,
)
from mirai.core.training.optim.philox_adamw import _name_key, _philox_words
from mirai.core.training.optim.selected_expert_plan import (
    SelectedExpertRegion,
    SelectedExpertRegionOwner,
)


@dataclass(frozen=True)
class TileFP4:
    """Row-packed E2M1 and square scale grid, never a 1D PACT payload."""

    codes: torch.Tensor
    scales: torch.Tensor
    global_scale: torch.Tensor
    shape: tuple[int, int]
    tile: int
    format: str

    def validate(self) -> None:
        rows, columns = self.shape
        if self.format not in {"mxfp4", "nvfp4"}:
            raise ValueError("unsupported tile FP4 format")
        if self.tile != (32 if self.format == "mxfp4" else 16):
            raise ValueError("tile size does not match FP4 format")
        if rows <= 0 or columns <= 0:
            raise ValueError("tile FP4 matrix must be nonempty")
        expected = (math.ceil(rows / self.tile), math.ceil(columns / self.tile))
        if tuple(self.scales.shape) != expected or self.scales.dtype != torch.uint8:
            raise ValueError("invalid tile scale grid")
        if tuple(self.codes.shape) != (rows, math.ceil(columns / 2)) or self.codes.dtype != torch.uint8:
            raise ValueError("invalid row-packed tile payload")
        if self.global_scale.shape != () or self.global_scale.dtype != torch.float32:
            raise ValueError("invalid tile global scale")
        if not (self.codes.device == self.scales.device == self.global_scale.device):
            raise ValueError("tile payload devices differ")
        if any(t.requires_grad for t in (self.codes, self.scales, self.global_scale)):
            raise ValueError("tile payload must not carry autograd state")
        if not bool(torch.isfinite(self.global_scale).item()) or not bool((self.global_scale > 0).item()):
            raise ValueError("invalid global scale")
        if self.format == "mxfp4" and (bool((self.scales == 255).any().item()) or self.global_scale.item() != 1.0):
            raise ValueError("invalid MXFP4 tile scales")
        if self.format == "nvfp4" and bool((self.scales >= 127).any().item()):
            raise ValueError("invalid NVFP4 tile scales")

    def transpose(self) -> TileFP4:
        """Transpose the exact nibbles and tile grid, including edge tiles."""
        self.validate()
        rows, columns = self.shape
        codes = _unpack_nibbles(self.codes)[:, :columns].transpose(0, 1).contiguous()
        return TileFP4(_pack_nibbles(codes), self.scales.t().contiguous(),
                       self.global_scale.clone(), (columns, rows), self.tile, self.format)

    def decode(self, *, dtype: torch.dtype = torch.float32) -> torch.Tensor:
        self.validate()
        rows, columns = self.shape
        scales = (_decode_e8m0(self.scales) if self.format == "mxfp4"
                  else _decode_e4m3(self.scales) * self.global_scale)
        expanded = scales.repeat_interleave(self.tile, 0).repeat_interleave(self.tile, 1)
        values = _decode_e2m1(_unpack_nibbles(self.codes)[:, :columns])
        return (values * expanded[:rows, :columns]).to(dtype=dtype)


def _ceil_e4m3(value: torch.Tensor) -> torch.Tensor:
    """Round non-negative finite E4M3 scales upward without saturation."""
    code = _encode_e4m3(value)
    rounded = _decode_e4m3(code)
    code = code.to(torch.int16) + (rounded < value).to(torch.int16)
    if bool((code > 126).any().item()):
        raise OverflowError("E4M3 scale cannot represent value without clipping")
    return code.to(torch.uint8)


def _nvfp4_global_scale(maximum: torch.Tensor) -> torch.Tensor:
    # One upward FP32 ULP protects the largest tile against rounding below the
    # analytically required max/(6*448), including at partial edge tiles.
    exact = (maximum.double() / (6 * 448)).clamp(min=2.0**-126)
    rounded = exact.float()
    return torch.nextafter(rounded, torch.full_like(rounded, float("inf")))


def quantize_tiles(value: torch.Tensor, *, format: str = "mxfp4") -> TileFP4:
    if value.ndim != 2 or not value.is_floating_point() or not value.numel():
        raise ValueError("tile FP4 requires a nonempty floating matrix")
    if format not in {"mxfp4", "nvfp4"}:
        raise ValueError("format must be mxfp4 or nvfp4")
    x = value.detach().float()
    if not bool(torch.isfinite(x).all().item()):
        raise ValueError("tile FP4 requires finite values")
    tile = 32 if format == "mxfp4" else 16
    rows, columns = x.shape
    padded = F.pad(x, (0, (-columns) % tile, 0, (-rows) % tile))
    blocks = padded.reshape(padded.shape[0] // tile, tile, padded.shape[1] // tile, tile)
    maxima = blocks.abs().amax(dim=(1, 3))
    if format == "mxfp4":
        scale_codes = _encode_e8m0((maxima / 6).clamp(min=2.0**-127))
        scale = _decode_e8m0(scale_codes)
        global_scale = x.new_ones(())
    else:
        global_scale = _nvfp4_global_scale(maxima.amax())
        scale_codes = _ceil_e4m3(maxima.double() / (6 * global_scale.double()))
        scale = _decode_e4m3(scale_codes).double() * global_scale.double()
    scale = scale.repeat_interleave(tile, 0).repeat_interleave(tile, 1)[:rows, :columns]
    safe = torch.where(scale > 0, scale, torch.ones_like(scale))
    return TileFP4(_pack_nibbles(_encode_e2m1(x / safe)), scale_codes,
                   global_scale, (rows, columns), tile, format)


def dequantize_weight_tiles(value: torch.Tensor, *, format: str = "mxfp4") -> torch.Tensor:
    """Quantize each last-two-dimensional matrix of a weight tensor."""
    if value.ndim < 2:
        raise ValueError("weight tile quantization requires at least two dimensions")
    matrices = value.reshape(-1, value.shape[-2], value.shape[-1])
    result = [quantize_tiles(matrix, format=format).decode() for matrix in matrices]
    return torch.stack(result).reshape(value.shape)


RNG_VERSION = 2


@dataclass(frozen=True)
class PhiloxDraw:
    """One named FP4 draw, addressed by the global row-major element index."""

    key: tuple[int, int]
    microbatch: int
    offset: int = 0

    def at(self, offset: int) -> PhiloxDraw:
        return PhiloxDraw(self.key, self.microbatch, offset)

    def tile(self, shape, device):
        indices = torch.arange(self.offset, self.offset + math.prod(shape), device=device, dtype=torch.int64)
        words, _ = _philox_words(indices, self.microbatch, self.key)
        return ((words >> 8).float() * (2.0 ** -24)).reshape(shape)


class RandomStreams:
    """Named counter streams. Save a snapshot before activation checkpointing."""

    def __init__(self, seed: int, counters: dict[str, int] | None = None) -> None:
        if not 0 <= int(seed) < 2**64:
            raise ValueError("random seed must fit uint64")
        self.seed = int(seed)
        self.microbatch: int | None = None
        self.counters = dict(counters or {})
        if any(not isinstance(k, str) or not k or type(v) is not int or not 0 <= v < 2**64
               for k, v in self.counters.items()):
            raise ValueError("invalid random stream counters")

    def state_dict(self) -> dict[str, Any]:
        return {"version": 2, "rng_version": RNG_VERSION, "seed": self.seed,
                "counters": self.counters.copy()}

    @classmethod
    def from_state_dict(cls, state: dict[str, Any]) -> RandomStreams:
        if type(state.get("rng_version")) is not int or state["rng_version"] != RNG_VERSION:
            raise ValueError("FP4 requires Philox rng_version=2. Legacy streams cannot be resumed.")
        if (state.get("version") != 2 or not isinstance(state.get("counters"), dict)
                or type(state.get("seed")) is not int):
            raise ValueError("invalid random stream checkpoint")
        return cls(state["seed"], state["counters"])

    @contextmanager
    def replay(self, state: dict[str, Any]) -> Iterator[None]:
        """Regenerate a checkpointed region without consuming its draws twice."""
        saved = self.state_dict()
        prior = RandomStreams.from_state_dict(state)
        self.seed, self.counters = prior.seed, prior.counters
        try:
            yield
        finally:
            restored = RandomStreams.from_state_dict(saved)
            self.seed, self.counters = restored.seed, restored.counters

    def uniform(self, shape: Sequence[int], *, device: torch.device, stream: str) -> torch.Tensor:
        sub_seed = self.reserve_seed(stream)
        return self._uniform_from_seed(sub_seed, shape, device=device)

    @staticmethod
    def _uniform_from_seed(
        sub_seed: int, shape: Sequence[int], *, device: torch.device,
    ) -> torch.Tensor:
        generator = torch.Generator(device=device)
        generator.manual_seed(sub_seed)
        return torch.rand(tuple(shape), device=device, generator=generator, dtype=torch.float32)

    def _seed_for_counter(self, stream: str, counter: int) -> int:
        payload = f"{self.seed}:{stream}:{counter}".encode("utf-8")
        return int.from_bytes(hashlib.blake2b(payload, digest_size=8).digest(), "little")

    def preview(self, stream: str) -> PhiloxDraw:
        if not stream:
            raise ValueError("random stream name is required")
        index = self.counters.get(stream, 0) if self.microbatch is None else self.microbatch
        if type(index) is not int or not 0 <= index < 2**64 - 1:
            raise ValueError("invalid FP4 microbatch index")
        if self.counters.get(stream, 0) > index:
            raise RuntimeError("FP4 microbatch draw has already been committed")
        return PhiloxDraw(_name_key(f"{self.seed}:{stream}"), index)

    def _commit_preview(self, stream: str, counter: int) -> None:
        """Commit a previewed draw only if its named stream is still current."""
        if (self.microbatch is None and self.counters.get(stream, 0) != counter) or (
            self.microbatch is not None and (self.microbatch != counter or self.counters.get(stream, 0) > counter)
        ):
            raise RuntimeError("random stream changed before pending draw commit")
        self.counters[stream] = counter + 1

    def reserve_seed(self, stream: str) -> int:
        """Reserve once outside a checkpointed region and replay the returned seed."""
        if not stream:
            raise ValueError("random stream name is required")
        counter = self.counters.get(stream, 0)
        sub_seed = self._seed_for_counter(stream, counter)
        self.counters[stream] = counter + 1
        return sub_seed


def stochastic_e2m1(value: torch.Tensor, random: torch.Tensor) -> torch.Tensor:
    """Round between adjacent E2M1 values without clipping."""
    levels = value.new_tensor((0, 0.5, 1, 1.5, 2, 3, 4, 6), dtype=torch.float32)
    magnitude = value.float().abs()
    if bool((magnitude > 6).any().item()):
        raise OverflowError("stochastic FP4 input exceeds representable range")
    upper = torch.searchsorted(levels, magnitude.contiguous()).clamp(max=7)
    lower = (upper - 1).clamp(min=0)
    lo, hi = levels[lower], levels[upper]
    probability = torch.where(hi > lo, (magnitude - lo) / (hi - lo), torch.zeros_like(lo))
    index = torch.where(random < probability, upper, lower).to(torch.uint8)
    return index | (torch.signbit(value).to(torch.uint8) << 3)


def quantize_gradient(value: torch.Tensor, streams: RandomStreams, *, format: str,
                      stream: str = "gradient") -> torch.Tensor:
    """Approximate one gradient before it enters the FP32 accumulator."""
    if format not in {"mxfp4", "nvfp4"} or not value.numel():
        raise ValueError("gradient format must be mxfp4 or nvfp4 and input nonempty")
    x = value.detach().float()
    if not bool(torch.isfinite(x).all().item()):
        raise FloatingPointError("non-finite gradient")
    size = 32 if format == "mxfp4" else 16
    flat = x.reshape(-1)
    padded = F.pad(flat, (0, (-flat.numel()) % size)).reshape(-1, size)
    maxima = padded.abs().amax(dim=1)
    if format == "mxfp4":
        scale = _decode_e8m0(_encode_e8m0((maxima / 6).clamp(min=2.0**-127)))
    else:
        global_scale = _nvfp4_global_scale(maxima.amax())
        local = _ceil_e4m3(maxima.double() / (6 * global_scale.double()))
        scale = _decode_e4m3(local).double() * global_scale.double()
    safe = torch.where(scale > 0, scale, torch.ones_like(scale))
    normalized = (padded / safe[:, None]).float()
    draw = streams.preview(stream)
    codes = torch.empty_like(normalized, dtype=torch.uint8)
    chunk_rows = max(1, _GRADIENT_CHUNK_ELEMENTS // size)
    for first in range(0, len(codes), chunk_rows):
        rows = normalized[first:first + chunk_rows]
        codes[first:first + len(rows)] = stochastic_e2m1(rows, draw.at(first * size).tile(rows.shape, x.device))
    result = (_decode_e2m1(codes) * scale[:, None]).reshape(-1)[:flat.numel()].reshape(x.shape).float()
    streams._commit_preview(stream, draw.microbatch)
    return result


_GRADIENT_CHUNK_ELEMENTS = 65536
_CANONICAL_TILE_ELEMENT_LIMIT = 65536


@dataclass(frozen=True)
class CanonicalGradientTile:
    """One nonempty contiguous span of a logically row-major gradient."""

    start: int
    values: torch.Tensor


class CanonicalGradientTileProducer(Protocol):
    """Replayable ordered gradient spans bounded independently of gradient size."""

    shape: tuple[int, ...]
    device: torch.device
    dtype: torch.dtype
    max_tile_elements: int
    replayable: bool

    def iter_tiles(self) -> Iterator[CanonicalGradientTile]: ...


_TRUSTED_LRMOE_MXFP4_PRODUCER = object()


def _canonical_producer_metadata(
    producer: CanonicalGradientTileProducer,
) -> tuple[tuple[int, ...], torch.device, torch.dtype, int, int]:
    shape = getattr(producer, "shape", None)
    device = getattr(producer, "device", None)
    dtype = getattr(producer, "dtype", None)
    tile_elements = getattr(producer, "max_tile_elements", None)
    replayable = getattr(producer, "replayable", None)
    if (not isinstance(shape, tuple) or not shape
            or any(type(value) is not int or value <= 0 for value in shape)):
        raise ValueError("canonical gradient producer requires a nonempty typed shape")
    if not isinstance(device, torch.device) or not isinstance(dtype, torch.dtype):
        raise ValueError("canonical gradient producer requires typed device and dtype metadata")
    if not torch.empty((), dtype=dtype).is_floating_point():
        raise ValueError("canonical gradient producer requires a floating-point dtype")
    if (type(tile_elements) is not int or tile_elements <= 0
            or tile_elements > _CANONICAL_TILE_ELEMENT_LIMIT):
        raise ValueError("canonical gradient producer tile bound is invalid")
    if replayable is not True:
        raise ValueError("exact tiled FP4 accumulation requires a replayable producer")
    return shape, device, dtype, tile_elements, math.prod(shape)


def _iter_canonical_chunks(
    producer: CanonicalGradientTileProducer,
    *,
    shape: tuple[int, ...],
    device: torch.device,
    dtype: torch.dtype,
    tile_elements: int,
    numel: int,
    size: int,
    buffer: torch.Tensor,
) -> Iterator[tuple[int, int, torch.Tensor]]:
    """Yield block-aligned FP32 rows; each view is valid until the next iteration."""
    metadata = (shape, device, dtype, tile_elements, numel)

    def validate_metadata() -> None:
        if _canonical_producer_metadata(producer) != metadata:
            raise ValueError("canonical gradient producer metadata changed")

    validate_metadata()
    expected = 0
    block_index = 0
    pending = buffer.reshape(-1)
    pending_len = 0
    for tile in producer.iter_tiles():
        if not isinstance(tile, CanonicalGradientTile) or type(tile.start) is not int:
            raise ValueError("canonical gradient producer must yield typed tiles")
        values = tile.values
        if (not torch.is_tensor(values) or values.ndim != 1 or not values.numel()
                or values.numel() > tile_elements or values.device != device
                or values.dtype != dtype or values.requires_grad or not values.is_contiguous()):
            raise ValueError("invalid canonical gradient tile payload")
        if tile.start != expected or tile.start + values.numel() > numel:
            raise ValueError("canonical gradient tiles must exactly cover row-major order")
        offset = 0
        while offset < values.numel():
            take = min(pending.numel() - pending_len, values.numel() - offset)
            stop = pending_len + take
            pending[pending_len:stop].copy_(values[offset:offset + take])
            pending_len = stop
            offset += take
            if pending_len == pending.numel():
                yield block_index, pending_len, buffer
                block_index += buffer.shape[0]
                pending_len = 0
        expected += values.numel()
    if expected != numel:
        raise ValueError("canonical gradient tiles ended before covering the gradient")
    if pending_len:
        rows = (pending_len + size - 1) // size
        pending[pending_len:rows * size].zero_()
        yield block_index, pending_len, buffer[:rows]
        block_index += rows
    if block_index != (numel + size - 1) // size:
        raise ValueError("canonical gradient tile block coverage is inconsistent")
    validate_metadata()


def _gradient_scale_from_maxima(maxima: torch.Tensor, format: str) -> torch.Tensor:
    if format == "mxfp4":
        return _decode_e8m0(_encode_e8m0((maxima / 6).clamp(min=2.0**-127)))
    global_scale = _nvfp4_global_scale(maxima.amax())
    local = _ceil_e4m3(maxima.double() / (6 * global_scale.double()))
    return _decode_e4m3(local).double() * global_scale.double()


_BF16_MAGNITUDE_LUT_SIZE = 1 << 15
_BF16_FINITE_MAGNITUDE_COUNT = 0x7F80


def _mxfp4_bf16_scale_lut(device: torch.device) -> torch.Tensor:
    """Build the canonical MXFP4 scale for every finite BF16 magnitude bit."""
    if device.type != "cuda":
        raise ValueError("fused MXFP4 dW scale LUT requires a CUDA device")
    magnitude_bits = torch.arange(
        _BF16_FINITE_MAGNITUDE_COUNT, device=device, dtype=torch.int32,
    ).to(torch.int16)
    magnitudes = magnitude_bits.view(torch.bfloat16).float()
    scales = _gradient_scale_from_maxima(magnitudes, "mxfp4")
    lut = torch.ones((_BF16_MAGNITUDE_LUT_SIZE,), device=device, dtype=torch.float32)
    lut[:_BF16_FINITE_MAGNITUDE_COUNT] = scales
    return lut


def _accumulate_canonical_gradient_tiles(
    producer: CanonicalGradientTileProducer,
    previous: torch.Tensor | None,
    draw: PhiloxDraw,
    *,
    format: str,
) -> torch.Tensor | None:
    """Quantize replayed ordered tiles without materializing their full input.

    Both passes reuse a bounded buffer of complete FP4 rows. The first pass
    performs the global scale reduction; the second recomputes and quantizes
    those rows. This is not a register-fused producer.
    """
    shape, device, dtype, tile_elements, numel = _canonical_producer_metadata(producer)
    size = 32 if format == "mxfp4" else 16
    blocks = (numel + size - 1) // size
    chunk_rows = min(blocks, max(1, _GRADIENT_CHUNK_ELEMENTS // size))
    buffer = torch.empty((chunk_rows, size), device=device, dtype=torch.float32)
    tile_reader = {
        "shape": shape,
        "device": device,
        "dtype": dtype,
        "tile_elements": tile_elements,
        "numel": numel,
        "size": size,
        "buffer": buffer,
    }
    maxima = torch.empty((blocks,), device=device, dtype=torch.float32)
    for first, _valid, rows in _iter_canonical_chunks(producer, **tile_reader):
        last = first + rows.shape[0]
        maxima[first:last] = rows.abs().amax(dim=1)
    if not bool(torch.isfinite(maxima).all().item()):
        return None
    scale = _gradient_scale_from_maxima(maxima, format)
    safe = torch.where(scale > 0, scale, torch.ones_like(scale))

    result = previous if previous is not None else torch.empty(shape, device=device, dtype=torch.float32)
    output = result.reshape(-1)
    produced = 0
    for first, valid, rows in _iter_canonical_chunks(producer, **tile_reader):
        if first != produced:
            raise RuntimeError("canonical gradient producer replay diverged")
        last = first + rows.shape[0]
        replay_ok = torch.isfinite(rows).all() & (rows.abs().amax(dim=1) == maxima[first:last]).all()
        if not bool(replay_ok.item()):
            raise RuntimeError("canonical gradient producer replay diverged")
        normalized = (rows / safe[first:last, None]).float()
        codes = stochastic_e2m1(normalized, draw.at(first * size).tile(normalized.shape, normalized.device))
        decoded = (_decode_e2m1(codes) * scale[first:last, None]).reshape(-1)[:valid].float()
        start = first * size
        destination = output[start:start + valid]
        if previous is None:
            destination.copy_(decoded)
        else:
            destination.add_(decoded)
        produced = last
    if produced != blocks:
        raise RuntimeError("canonical gradient producer replay diverged")
    return result


def _accumulate_trusted_mxfp4_gradient_tiles(
    producer: CanonicalGradientTileProducer,
    previous: torch.Tensor | None,
    draw: PhiloxDraw,
    *,
    triton_epilogue: bool = False,
) -> torch.Tensor | None:
    """Accumulate trusted LRMoE dW tiles in one pass using MXFP4 row scales."""
    epilogue: Callable[..., torch.Tensor] | None = None
    if triton_epilogue:
        # Keep Triton optional and import it only for the explicit native path.
        from mirai.core.training.objectives.fp4_gradient_epilogue_triton import (
            mxfp4_gradient_epilogue as epilogue,
        )

    shape, device, _dtype, tile_elements, numel = _canonical_producer_metadata(producer)
    size = 32
    blocks = (numel + size - 1) // size
    fused_rows = None
    fused_block_experts: frozenset[int] = frozenset()
    fused_epilogue = None
    fused_block_epilogue = None
    scale_lut = None
    prepare_fused = getattr(producer, "prepare_mxfp4_fused", None)
    prepare_fused_k1 = getattr(producer, "prepare_mxfp4_fused_k1", None)
    trusted = getattr(producer, "_mxfp4_single_pass_token", None) is _TRUSTED_LRMOE_MXFP4_PRODUCER
    if (triton_epilogue and trusted
            and (callable(prepare_fused) or callable(prepare_fused_k1))
            and (previous is None or previous.is_contiguous())):
        if callable(prepare_fused):
            admission = prepare_fused()
            if admission is not None:
                fused_rows, fused_block_experts = admission
        else:
            # This producer contract exposes only the single-row admission map.
            fused_rows = prepare_fused_k1()
        if fused_rows is not None:
            from mirai.core.training.objectives.fp4_gradient_epilogue_triton import (
                mxfp4_dw_fused_block_epilogue as fused_block_epilogue,
                mxfp4_dw_fused_k1_epilogue as fused_epilogue,
            )

            scale_lut = _mxfp4_bf16_scale_lut(device)

    result = previous if previous is not None else torch.empty(shape, device=device, dtype=torch.float32)
    output = result.reshape(-1)

    prior = None if previous is None else output
    if fused_rows is not None:
        bank_experts = set(range(shape[0]))
        if (fused_epilogue is None or scale_lut is None
                or len(fused_rows) != shape[0]
                or set(fused_rows) != bank_experts
                or not fused_block_experts.issubset(bank_experts)
                or any(fused_rows[expert] is not None for expert in fused_block_experts)
                or (fused_block_experts and fused_block_epilogue is None)):
            raise RuntimeError("fused MXFP4 dW admission did not cover the whole bank")
        in_features, out_features = shape[2], shape[1]
        expert_elements = out_features * in_features
        empty_x = torch.empty((0, in_features), device=device, dtype=torch.bfloat16)
        empty_dy = torch.empty((0, out_features), device=device, dtype=torch.bfloat16)
        for expert in range(shape[0]):
            start = expert * expert_elements
            stop = start + expert_elements
            prior_slice = None if prior is None else prior[start:stop]
            output_slice = output[start:stop].view(out_features, in_features)
            if expert in fused_block_experts:
                x, dy = producer.mxfp4_fused_block_operands(expert)
                fused_block_epilogue(
                    x,
                    dy,
                    scale_lut,
                    draw.at(start),
                    prior_slice,
                    output_slice,
                )
            else:
                selected_id = fused_rows[expert]
                if selected_id is None:
                    x, dy, selected_id = empty_x, empty_dy, None
                else:
                    x, dy, selected_id = producer.mxfp4_fused_k1_operands(
                        expert, selected_id,
                    )
                fused_epilogue(
                    x,
                    dy,
                    selected_id,
                    scale_lut,
                    draw.at(start),
                    prior_slice,
                    output_slice,
                )
        # Surface asynchronous kernel failures before consuming the preview.
        torch.cuda.current_stream(device).synchronize()
        return result

    chunk_rows = min(blocks, max(1, _GRADIENT_CHUNK_ELEMENTS // size))
    buffer = torch.empty((chunk_rows, size), device=device, dtype=torch.float32)
    tile_reader = {
        "shape": shape,
        "device": device,
        "dtype": _dtype,
        "tile_elements": tile_elements,
        "numel": numel,
        "size": size,
        "buffer": buffer,
    }
    produced = 0
    nonfinite = False
    for first, valid, rows in _iter_canonical_chunks(producer, **tile_reader):
        if first != produced:
            raise RuntimeError("canonical gradient producer block order diverged")
        last = first + rows.shape[0]
        if not bool(torch.isfinite(rows).all().item()):
            nonfinite = True
            produced = last
            continue
        maxima = rows.abs().amax(dim=1)
        scale = _gradient_scale_from_maxima(maxima, "mxfp4")
        safe = torch.where(scale > 0, scale, torch.ones_like(scale))
        start = first * size
        if epilogue is not None:
            # The fused kernel deliberately omits input range checks. Validate
            # with one maximum per row, without materializing normalized tiles.
            if bool(((maxima / safe) > 6.0).any().item()):
                raise OverflowError("stochastic FP4 input exceeds representable range")
            prior_chunk = None if prior is None else prior[start:start + valid]
            output[start:start + valid] = epilogue(
                rows,
                scale,
                draw.at(start),
                prior_chunk,
                valid=valid,
            )
        else:
            normalized = (rows / safe[:, None]).float()
            codes = stochastic_e2m1(normalized, draw.at(first * size).tile(normalized.shape, normalized.device))
            decoded = (_decode_e2m1(codes) * scale[:, None]).reshape(-1)[:valid].float()
            destination = output[start:start + valid]
            if previous is None:
                destination.copy_(decoded)
            else:
                destination.add_(decoded)
        produced = last
    if produced != blocks:
        raise RuntimeError("canonical gradient producer block coverage is inconsistent")
    if nonfinite:
        return None
    return result


def _gradient_chunk(flat: torch.Tensor, start: int, end: int, size: int) -> torch.Tensor:
    chunk = flat[start:end].float()
    return F.pad(chunk, (0, (-chunk.numel()) % size)).reshape(-1, size)


def _accumulate_gradient_chunks(gradient: torch.Tensor, previous: torch.Tensor | None,
                                draw: PhiloxDraw, *, format: str) -> torch.Tensor:
    """Quantize into the owned FP32 buffer without a full decoded gradient tensor."""
    flat = gradient.detach().reshape(-1)
    if not flat.numel():
        raise ValueError("gradient format must be mxfp4 or nvfp4 and input nonempty")
    size = 32 if format == "mxfp4" else 16
    chunk_size = max(size, (_GRADIENT_CHUNK_ELEMENTS // size) * size)
    blocks = (flat.numel() + size - 1) // size
    maxima = torch.empty((blocks,), device=flat.device, dtype=torch.float32)
    for start in range(0, flat.numel(), chunk_size):
        end = min(start + chunk_size, flat.numel())
        chunk = _gradient_chunk(flat, start, end, size)
        first = start // size
        maxima[first:first + chunk.shape[0]] = chunk.abs().amax(dim=1)
    if not bool(torch.isfinite(maxima).all().item()):
        raise FloatingPointError("non-finite gradient")
    scale = _gradient_scale_from_maxima(maxima, format)
    safe = torch.where(scale > 0, scale, torch.ones_like(scale))

    result = previous if previous is not None else torch.empty(gradient.shape, device=flat.device, dtype=torch.float32)
    output = result.reshape(-1)
    for start in range(0, flat.numel(), chunk_size):
        end = min(start + chunk_size, flat.numel())
        chunk = _gradient_chunk(flat, start, end, size)
        first = start // size
        last = first + chunk.shape[0]
        normalized = (chunk / safe[first:last, None]).float()
        codes = stochastic_e2m1(normalized, draw.at(first * size).tile(normalized.shape, normalized.device))
        decoded = (_decode_e2m1(codes) * scale[first:last, None]).reshape(-1)[:end - start].float()
        if previous is None:
            output[start:end].copy_(decoded)
        else:
            output[start:end].add_(decoded)
    return result


class FP32GradientAccumulator:
    """Own one FP32 buffer until commit or overflow; inputs are per microbatch."""

    def __init__(
        self,
        format: str,
        streams: RandomStreams,
        stream: str,
        *,
        triton_epilogue: bool = False,
    ) -> None:
        if format not in {"mxfp4", "nvfp4"} or not stream:
            raise ValueError("invalid accumulator policy")
        if type(triton_epilogue) is not bool:
            raise TypeError("triton_epilogue must be a boolean")
        if triton_epilogue and format != "mxfp4":
            raise ValueError("the Triton gradient epilogue requires MXFP4")
        self.format, self.streams, self.stream = format, streams, stream
        self.triton_epilogue = triton_epilogue
        self.buffer: torch.Tensor | None = None
        self.count = 0
        self.overflow = False
        self._transaction_version = 0

    @property
    def transaction_version(self) -> int:
        return self._transaction_version

    def _state_changed(self) -> None:
        self._transaction_version += 1

    def add(self, gradient: torch.Tensor) -> None:
        if self.overflow:
            raise RuntimeError("discard an overflowed accumulation before reuse")
        if not bool(torch.isfinite(gradient).all().item()):
            self.buffer, self.count, self.overflow = None, 0, True
            self._state_changed()
            return
        if self.buffer is not None and (self.buffer.shape != gradient.shape or self.buffer.device != gradient.device):
            raise ValueError("microbatch gradient layout changed")
        self._accumulate(_accumulate_gradient_chunks, gradient, format=self.format)

    def add_tiles(self, producer: CanonicalGradientTileProducer) -> None:
        """Accumulate a replayable canonical producer through two bounded passes."""
        if self.overflow:
            raise RuntimeError("discard an overflowed accumulation before reuse")
        shape, device, _dtype, _tile_elements, _numel = _canonical_producer_metadata(producer)
        if self.buffer is not None and (self.buffer.shape != shape or self.buffer.device != device):
            raise ValueError("microbatch gradient layout changed")
        self._accumulate(_accumulate_canonical_gradient_tiles, producer, format=self.format)

    def _add_trusted_mxfp4_tiles(self, producer: CanonicalGradientTileProducer) -> None:
        """Use the single-pass producer path only at the LRMoE owner boundary."""
        if self.format != "mxfp4":
            self.add_tiles(producer)
            return
        if self.overflow:
            raise RuntimeError("discard an overflowed accumulation before reuse")
        shape, device, _dtype, _tile_elements, _numel = _canonical_producer_metadata(producer)
        if self.buffer is not None and (self.buffer.shape != shape or self.buffer.device != device):
            raise ValueError("microbatch gradient layout changed")
        self._accumulate(_accumulate_trusted_mxfp4_gradient_tiles, producer,
                         triton_epilogue=self.triton_epilogue)

    def _accumulate(self, operation, source, **kwargs):
        # The trainer discards the entire window on error. Standalone callers
        # can retry a failed producer and require the previous bits intact.
        previous = self.buffer
        backup = previous.clone() if previous is not None and self.streams.microbatch is None else None
        draw = self.streams.preview(self.stream)
        try:
            result = operation(source, previous, draw, **kwargs)
            if result is not None and bool(torch.isfinite(result).all().item()):
                self.streams._commit_preview(self.stream, draw.microbatch)
                self.buffer = result
                self.count += 1
            else:
                self.buffer, self.count, self.overflow = None, 0, True
                if result is not None:
                    self._state_changed()
            self._state_changed()
        except BaseException:
            if backup is not None:
                previous.copy_(backup)
            raise

    def commit(self, parameter: torch.nn.Parameter) -> None:
        if self.overflow or self.buffer is None:
            raise RuntimeError("cannot commit an empty or overflowed accumulation")
        if (not parameter.is_floating_point() or parameter.shape != self.buffer.shape
                or parameter.device != self.buffer.device):
            raise ValueError("FP32 accumulator requires a matching floating optimizer parameter")
        if parameter.grad is not None:
            raise RuntimeError("parameter already owns a gradient")
        result = self.buffer.to(dtype=parameter.dtype)
        if not bool(torch.isfinite(result).all().item()):
            self.buffer, self.count, self.overflow = None, 0, True
            self._state_changed()
            raise FloatingPointError("optimizer gradient overflows parameter dtype")
        parameter.grad = result
        self.buffer, self.count = None, 0
        self._state_changed()

    def discard(self) -> None:
        self.buffer, self.count, self.overflow = None, 0, False
        self._state_changed()


@dataclass(frozen=True)
class FP32GradientProducerTarget:
    """One exact parameter/accumulator ownership pair for a backward producer."""

    parameter: torch.nn.Parameter
    accumulator: FP32GradientAccumulator

    def __post_init__(self) -> None:
        if (not isinstance(self.parameter, torch.nn.Parameter) or not self.parameter.is_leaf
                or not self.parameter.is_floating_point()):
            raise ValueError("FP4 producer targets require leaf floating-point parameters")
        if not isinstance(self.accumulator, FP32GradientAccumulator):
            raise ValueError("FP4 producer targets require an FP32 accumulator")


@dataclass(frozen=True)
class FP32GradientProducerTicket:
    """A state-versioned permission captured by one forward autograd node."""

    registry: FP32GradientProducerRegistry
    target: FP32GradientProducerTarget
    version: int


class FP32GradientProducerRegistry:
    """Serialize exact producer claims for one accumulation microbatch."""

    def __init__(self, targets: Sequence[FP32GradientProducerTarget]) -> None:
        items = tuple(targets)
        if not items or any(not isinstance(item, FP32GradientProducerTarget) for item in items):
            raise ValueError("FP4 producer registry requires typed targets")
        if len({id(item.parameter) for item in items}) != len(items):
            raise ValueError("FP4 producer registry parameters must be unique")
        if len({id(item.accumulator) for item in items}) != len(items):
            raise ValueError("FP4 producer registry accumulators must be unique")
        self._targets = {id(item.parameter): item for item in items}
        self._claimed: set[int] = set()
        self._uses: dict[int, tuple[int, int]] = {}
        self._lock = threading.Lock()
        self.open = True

    def note_projection(self, parameter: torch.nn.Parameter) -> None:
        """Count one forward use; only single-use parameters may produce exactly."""
        if not self.open:
            return
        key = id(parameter)
        with self._lock:
            if key not in self._targets:
                return
            count, version = self._uses.get(key, (0, self._targets[key].accumulator.transaction_version))
            self._uses[key] = (count + 1, version)

    def ticket_for(self, parameter: torch.nn.Parameter) -> FP32GradientProducerTicket | None:
        # Tickets stay available after close because backward runs once forward
        # counting is final; the forward-captured state version rejects
        # contributions whose accumulator moved on since the forward pass.
        key = id(parameter)
        target = self._targets.get(key)
        use = self._uses.get(key)
        if target is None or target.parameter is not parameter or use is None or use[0] != 1:
            return None
        return FP32GradientProducerTicket(self, target, use[1])

    def produce(
        self,
        ticket: FP32GradientProducerTicket,
        producer: CanonicalGradientTileProducer,
    ) -> None:
        if ticket.registry is not self or self._targets.get(id(ticket.target.parameter)) is not ticket.target:
            raise RuntimeError("FP4 producer ticket does not belong to this registry")
        key = id(ticket.target.parameter)
        with self._lock:
            if ticket.version != ticket.target.accumulator.transaction_version:
                raise RuntimeError("FP4 producer ticket is stale")
            if key in self._claimed:
                raise RuntimeError("FP4 producer permits one contribution per parameter and microbatch")
            self._claimed.add(key)
            if (ticket.target.accumulator.format == "mxfp4"
                    and getattr(producer, "_mxfp4_single_pass_token", None)
                    is _TRUSTED_LRMOE_MXFP4_PRODUCER):
                ticket.target.accumulator._add_trusted_mxfp4_tiles(producer)
            else:
                ticket.target.accumulator.add_tiles(producer)
            if key in self._uses:
                self._uses[key] = (self._uses[key][0], ticket.target.accumulator.transaction_version)

    def ensure_no_dense_contributions(self) -> None:
        """Reject dense gradients for parameters already produced in this microbatch."""
        with self._lock:
            if any(self._targets[key].parameter.grad is not None for key in self._claimed):
                raise RuntimeError("FP4 tiled production requires sole ownership of the weight gradient")

    def close(self) -> None:
        self.open = False


_ACTIVE_FP32_PRODUCER_REGISTRY: ContextVar[FP32GradientProducerRegistry | None] = ContextVar(
    "mirai_fp32_gradient_producer_registry", default=None,
)


@contextmanager
def active_fp32_gradient_producer_registry(
    registry: FP32GradientProducerRegistry,
) -> Iterator[FP32GradientProducerRegistry]:
    """Bind producers during forward; captured tickets remain state-versioned."""
    if not isinstance(registry, FP32GradientProducerRegistry) or not registry.open:
        raise ValueError("FP4 producer registry must be typed and open")
    if _ACTIVE_FP32_PRODUCER_REGISTRY.get() is not None:
        raise RuntimeError("nested FP4 producer registries are not supported")
    token = _ACTIVE_FP32_PRODUCER_REGISTRY.set(registry)
    try:
        yield registry
    finally:
        _ACTIVE_FP32_PRODUCER_REGISTRY.reset(token)
        registry.close()


def current_fp32_gradient_producer_registry() -> FP32GradientProducerRegistry | None:
    return _ACTIVE_FP32_PRODUCER_REGISTRY.get()


def randomized_hadamard(value: torch.Tensor, signs: torch.Tensor, *, inverse: bool = False) -> torch.Tensor:
    """Apply row-vector D H or H D; D is the shared random sign vector."""
    n = value.shape[-1]
    if n < 1 or n & (n - 1) or tuple(signs.shape) != (n,):
        raise ValueError("Hadamard length must be a power of two matching signs")
    if not bool(((signs == 1) | (signs == -1)).all().item()):
        raise ValueError("Hadamard signs must be +1 or -1")
    x = value.float() if inverse else value.float() * signs
    size = 1
    while size < n:
        pair = x.reshape(*x.shape[:-1], -1, 2, size)
        left, right = pair[..., 0, :], pair[..., 1, :]
        x = torch.stack((left + right, left - right), dim=-2).reshape_as(x)
        size *= 2
    x = x / math.sqrt(n)
    return x * signs if inverse else x


def _pack_rows(value: torch.Tensor, format: str) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, MicroscalingMeta]:
    size = 16 if format == "nvfp4" else 32
    padded = F.pad(value.detach(), (0, (-value.shape[-1]) % size))
    if format == "nvfp4":
        packed = pack_pact_tensor(padded)
        return *packed.tensors(), packed.meta
    return quantize_microscaling("mxfp4", padded)


def _decode_rows(codes: torch.Tensor, scales: torch.Tensor, global_scale: torch.Tensor,
                 meta: MicroscalingMeta) -> torch.Tensor:
    if meta.format == "nvfp4":
        return PactTensor(codes, scales, global_scale, meta).decode(dtype=torch.float32, device=codes.device)
    return dequantize_microscaling(codes, scales, global_scale, meta, dtype=torch.float32, device=codes.device)


def _quantize_gradient_rows(value: torch.Tensor, streams: RandomStreams, *, format: str,
                            stream: str) -> torch.Tensor:
    size = 16 if format == "nvfp4" else 32
    width = value.shape[-1]
    padded = F.pad(value, (0, (-width) % size))
    return quantize_gradient(padded, streams, format=format, stream=stream)[..., :width]


class _HybridLinear(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, activation: torch.Tensor, weight: torch.Tensor, format: str, seed: int) -> torch.Tensor:
        if (activation.ndim < 2 or weight.ndim != 2 or activation.shape[-1] != weight.shape[-1]
                or activation.device != weight.device or not activation.is_floating_point()
                or not weight.is_floating_point() or format not in {"mxfp4", "nvfp4"}):
            raise ValueError("hybrid FP4 linear requires matching floating activation and matrix weight")
        if any(size == 0 for size in (*activation.shape, *weight.shape)):
            raise ValueError("hybrid FP4 linear requires nonempty inputs")
        x = activation.reshape(-1, activation.shape[-1])
        w = quantize_tiles(weight, format=format)
        xc, xs, xg, xm = _pack_rows(x, format)
        x_quant = _decode_rows(xc, xs, xg, xm)[:, :x.shape[-1]]
        result = F.linear(x_quant, w.decode())
        ctx.save_for_backward(w.codes, w.scales, w.global_scale, xc, xs, xg)
        ctx.format, ctx.seed, ctx.xmeta = format, int(seed), xm
        ctx.wshape, ctx.xshape = tuple(weight.shape), tuple(activation.shape)
        ctx.wdtype, ctx.xdtype = weight.dtype, activation.dtype
        return result.reshape(*activation.shape[:-1], weight.shape[0]).to(activation.dtype)

    @staticmethod
    @once_differentiable
    def backward(ctx: Any, grad_output: torch.Tensor) -> tuple[Any, ...]:
        wc, ws, wg, xc, xs, xg = ctx.saved_tensors
        tile = 16 if ctx.format == "nvfp4" else 32
        w = TileFP4(wc, ws, wg, ctx.wshape, tile, ctx.format).decode()
        x = _decode_rows(xc, xs, xg, ctx.xmeta)[:, :ctx.xshape[-1]]
        dy = grad_output.reshape(-1, ctx.wshape[0]).float()
        streams = RandomStreams(ctx.seed)
        grad_x = grad_w = None
        if ctx.needs_input_grad[0]:
            q_dy = _quantize_gradient_rows(dy, streams, format=ctx.format, stream="dgrad")
            grad_x = (q_dy @ w).reshape(ctx.xshape).to(ctx.xdtype)
        if ctx.needs_input_grad[1]:
            # WGRAD contracts over token rows. Both operands use the same
            # block-orthogonal transform on that contraction dimension.
            columns = dy.shape[0]
            y_transposed = F.pad(dy.t(), (0, (-columns) % tile))
            x_transposed = F.pad(x.t(), (0, (-columns) % tile))
            signs = torch.where(streams.uniform((tile,), device=dy.device, stream="wgrad.rotation") < 0.5,
                                -1.0, 1.0)
            gy = randomized_hadamard(y_transposed.reshape(-1, tile), signs).reshape_as(y_transposed)
            gx = randomized_hadamard(x_transposed.reshape(-1, tile), signs).reshape_as(x_transposed)
            gy = _quantize_gradient_rows(gy, streams, format=ctx.format, stream="wgrad.gradient")
            pc, ps, pg, pm = _pack_rows(gx, ctx.format)
            gx = _decode_rows(pc, ps, pg, pm)[:, :gx.shape[-1]]
            grad_w = (gy @ gx.t()).to(ctx.wdtype)
        return grad_x, grad_w, None, None


def hybrid_fp4_linear(activation: torch.Tensor, weight: torch.Tensor, *, format: str,
                      seed: int) -> torch.Tensor:
    """Hybrid 1D activations/2D weights with shared-RHT stochastic backward.

    Reserve the seed before activation checkpointing and pass the same seed to
    recomputation. This PyTorch reference materializes decoded operands.
    """
    if not 0 <= int(seed) < 2**64:
        raise ValueError("hybrid FP4 seed must fit uint64")
    return _HybridLinear.apply(activation, weight, format, int(seed))


def hybrid_expert_seed(step_seed: int, microbatch: int, layer: str,
                       projection: str, expert: int) -> int:
    """Derive a stable operation key without consuming the model RNG."""
    if not 0 <= int(step_seed) < 2**64 or microbatch < 0 or expert < 0:
        raise ValueError("invalid hybrid expert seed coordinates")
    if not layer or projection not in {"w1", "w2", "w3"}:
        raise ValueError("invalid hybrid expert operation")
    stream = f"hybrid.microbatch.{microbatch}.layer.{layer}.projection.{projection}.expert.{expert}"
    return RandomStreams(int(step_seed)).reserve_seed(stream)


class HybridFP4ExpertExecutor:
    """Materialized PyTorch reference for a resident, routed expert bank."""

    requires_native_loop = True

    def __init__(self, *, format: str, layer: str, selected_ids: Sequence[int]) -> None:
        if format not in {"mxfp4", "nvfp4"} or not layer:
            raise ValueError("invalid hybrid expert format or layer")
        ids = tuple(int(value) for value in selected_ids)
        if not ids or min(ids) < 0 or len(set(ids)) != len(ids):
            raise ValueError("hybrid experts require unique non-negative selected ids")
        self.format, self.layer, self.selected_ids = format, layer, frozenset(ids)
        self._step_seed: int | None = None
        self._microbatch: int | None = None

    def set_microbatch(self, step_seed: int | None, microbatch: int | None = None) -> None:
        if step_seed is None:
            self._step_seed = self._microbatch = None
            return
        if not 0 <= int(step_seed) < 2**64 or microbatch is None or int(microbatch) < 0:
            raise ValueError("hybrid experts require a step seed and microbatch index")
        self._step_seed, self._microbatch = int(step_seed), int(microbatch)

    def linear(self, owner: Any, key: str, tokens: torch.Tensor, expert: int) -> torch.Tensor:
        weight = getattr(owner, key)[expert]
        if not owner.training:
            if torch.is_grad_enabled():
                raise RuntimeError("hybrid expert evaluation requires disabled autograd")
            return F.linear(tokens, weight)
        if self._step_seed is None or self._microbatch is None:
            raise RuntimeError("hybrid expert execution requires a training microbatch seed")
        if expert not in self.selected_ids:
            weight = weight.detach()
        seed = hybrid_expert_seed(self._step_seed, self._microbatch, self.layer, key, expert)
        return hybrid_fp4_linear(tokens, weight, format=self.format, seed=seed)

    def run_for_loop(self, owner: Any, tokens: torch.Tensor, counts: torch.Tensor, *,
                     route_token_indices: torch.Tensor | None = None) -> torch.Tensor:
        del route_token_indices
        if counts.ndim != 1 or counts.numel() != int(owner.num_experts):
            raise ValueError("hybrid expert counts do not match the expert bank")
        if max(self.selected_ids) >= int(owner.num_experts):
            raise ValueError("hybrid selected expert is outside the expert bank")
        splits = torch.split(tokens, counts.tolist(), dim=0)
        outputs = []
        for expert, rows in enumerate(splits):
            if rows.numel() == 0:
                continue
            gate = self.linear(owner, "w1", rows, expert)
            up = self.linear(owner, "w3", rows, expert)
            outputs.append(self.linear(owner, "w2", F.silu(gate) * up, expert))
        if not outputs:
            return tokens.new_zeros(tokens.shape)
        result = torch.cat(outputs, dim=0)
        if owner.training and not any(splits[index].numel() for index in self.selected_ids):
            # A routed frozen-only batch still gives each optimizer parameter a
            # zero selected-row gradient, preserving its deferred step semantics.
            zero = sum(getattr(owner, key).reshape(-1)[:0].sum() for key in ("w1", "w2", "w3"))
            result = result + zero.to(result.dtype)
        return result


def ms_eden_rotated(value: torch.Tensor, streams: RandomStreams, *, stream: str) -> tuple[PactTensor, torch.Tensor]:
    """Return MS-EDEN values in rotated coordinates and their RHT signs.

    Quartet II algorithm 1: a 128-element RHT, 16-element NVFP4 groups,
    and S=<x_rot,x_rot>/<x_rot,Q(x_rot)> folded into FP8 scales with SR.
    """
    if value.ndim < 1 or value.shape[-1] % 128:
        raise ValueError("MS-EDEN requires a 128-aligned reduction dimension")
    x = value.detach().float()
    if not bool(torch.isfinite(x).all().item()):
        raise ValueError("MS-EDEN requires finite values")
    signs = torch.where(streams.uniform((128,), device=x.device, stream=stream + ".rotation") < 0.5, -1.0, 1.0)
    rotated = randomized_hadamard(x.reshape(*x.shape[:-1], -1, 128), signs).reshape_as(x)
    groups = rotated.reshape(-1, 16)
    maximum = rotated.abs().amax()
    if not bool((maximum > 0).item()):
        return pack_pact_tensor(rotated), signs
    grid = (6 * 16 / 17) / 0.93
    global_scale = maximum / (grid * 256)
    local = groups.abs().amax(dim=-1) / (global_scale * grid)
    scale_code = _encode_e4m3(local)
    scale = _decode_e4m3(scale_code)
    safe = torch.where(scale > 0, scale * global_scale, torch.ones_like(scale))
    codes = _encode_e2m1(groups / safe[:, None])
    fp4 = _decode_e2m1(codes)
    reference = fp4 * (scale * global_scale)[:, None]
    numerator = (groups * groups).sum(dim=-1)
    denominator = (groups * reference).sum(dim=-1)
    if bool(((numerator > 0) & (denominator <= 0)).any().item()):
        raise FloatingPointError("MS-EDEN quantizer underflowed a nonzero group")
    corrected = torch.where(numerator > 0, scale * numerator / denominator.clamp_min(torch.finfo(torch.float32).tiny), scale)
    if bool((corrected > 448).any().item()):
        raise OverflowError("MS-EDEN corrected FP8 scale exceeds range")
    # Find neighboring positive E4M3 codes; only scales, not elements, use SR.
    hi = _ceil_e4m3(corrected).long()
    lo = (hi - 1).clamp(min=0)
    high = _decode_e4m3(hi.to(torch.uint8))
    low = _decode_e4m3(lo.to(torch.uint8))
    probability = torch.where(high > low, (corrected - low) / (high - low), torch.zeros_like(high))
    draw = streams.uniform(probability.shape, device=x.device, stream=stream + ".scale")
    rounded_codes = torch.where(draw < probability, hi, lo).to(torch.uint8)
    payload = PactTensor(_pack_nibbles(codes), rounded_codes, global_scale,
                         MicroscalingMeta("nvfp4", 16, tuple(x.shape), 0))
    payload.validate()
    return payload, signs


class AltoDeoscillation:
    """ALTO post-update travel-ratio snap using live optimizer parameters."""

    def __init__(self, optimizer: torch.optim.Optimizer, quantize: Callable[[torch.Tensor], torch.Tensor],
                 *, warmup: int = 2000, period: int = 200, threshold: float = 4.0,
                 selected_regions: tuple[SelectedExpertRegion, ...] | None = None) -> None:
        if warmup < 0 or period <= 0 or not math.isfinite(threshold) or threshold <= 0:
            raise ValueError("invalid ALTO de-oscillation schedule")
        self.optimizer, self.quantize = optimizer, quantize
        self.warmup, self.period, self.threshold = warmup, period, threshold
        self.step, self.within_window = 0, 0
        self._regions = selected_regions
        params = self._parameters()
        self._ids = tuple(map(id, params))
        self._topology = self._region_topology(selected_regions) if selected_regions is not None else None
        self._indices: dict[tuple[torch.device, tuple[int, ...]], torch.Tensor] = {}
        self._allocated_this_step: list[int] = []
        self._pending = False
        self._invalid = False
        self._verify_topology()
        self._states: list[dict[str, torch.Tensor] | None] = [None] * len(params)
        self._hooks: list[Any] = []

    def _parameters(self) -> list[torch.nn.Parameter]:
        return [p for group in self.optimizer.param_groups for p in group["params"]]

    @staticmethod
    def _region_topology(regions: tuple[SelectedExpertRegion, ...]) -> list[dict[str, Any]]:
        result = []
        for region in regions:
            parameter = region.parameter
            ids = region.expert_ids
            if (not region.name or parameter.ndim != 3 or not ids
                    or tuple(sorted(set(ids))) != ids or ids[0] < 0 or ids[-1] >= parameter.shape[0]):
                raise ValueError("ALTO requires named rank-3 selected expert regions")
            result.append({"name": region.name, "expert_ids": list(ids),
                           "shape": list(parameter.shape), "dtype": str(parameter.dtype)})
        if not result or len({item["name"] for item in result}) != len(result):
            raise ValueError("ALTO requires unique selected expert parameter names")
        return result

    def _verify_topology(self) -> None:
        parameters = self._parameters()
        if tuple(map(id, parameters)) != self._ids:
            raise RuntimeError("ALTO optimizer parameter topology changed")
        if self._regions is None:
            return
        if not isinstance(self.optimizer, SelectedExpertRegionOwner):
            raise ValueError("ALTO requires an optimizer with selected expert regions")
        regions = self.optimizer.selected_expert_regions()
        if tuple(id(region.parameter) for region in regions) != self._ids:
            raise ValueError("ALTO requires an optimizer containing only selected expert parameters")
        if self._region_topology(regions) != self._topology:
            raise ValueError("ALTO optimizer selected expert topology changed")

    def _index(self, i: int, parameter: torch.Tensor) -> torch.Tensor:
        assert self._regions is not None
        ids = self._regions[i].expert_ids
        key = (parameter.device, ids)
        if key not in self._indices:
            self._indices[key] = torch.tensor(ids, dtype=torch.long, device=parameter.device)
        return self._indices[key]

    def _read(self, i: int, parameter: torch.Tensor) -> torch.Tensor:
        if self._regions is None:
            return parameter.detach().float()
        return parameter.detach().index_select(0, self._index(i, parameter)).float()

    def _write(self, i: int, parameter: torch.Tensor, value: torch.Tensor) -> None:
        if self._regions is None:
            parameter.copy_(value.to(parameter.dtype))
        else:
            parameter.index_copy_(0, self._index(i, parameter), value.to(parameter.dtype))

    @property
    def state_bytes(self) -> int:
        if self._regions is None:
            return sum(16 * parameter.numel() for parameter in self._parameters() if parameter.ndim >= 2)
        return sum(16 * len(region.expert_ids) * math.prod(region.parameter.shape[1:])
                   for region in self._regions)

    @torch.no_grad()
    def before_step(self) -> None:
        if self._invalid:
            raise RuntimeError("ALTO cannot continue after a failed post-update operation")
        if self._pending:
            raise RuntimeError("ALTO before_step already pending")
        self._verify_topology()
        self._pending = True
        if self.step < self.warmup:
            return
        parameters = self._parameters()
        try:
            for i, parameter in enumerate(parameters):
                if parameter.ndim < 2 or self._states[i] is not None:
                    continue
                current = self._read(i, parameter)
                quantized = self.quantize(current).detach().float()
                self._states[i] = {"w": current.clone(), "q": quantized.clone(),
                                   "dw": torch.zeros_like(current), "dq": torch.zeros_like(current)}
                self._allocated_this_step.append(i)
        except Exception:
            self.after_step(applied=False)
            raise

    @torch.no_grad()
    def after_step(self, *, applied: bool = True) -> None:
        if not applied:
            for i in self._allocated_this_step:
                self._states[i] = None
            self._allocated_this_step.clear()
            self._pending = False
            return
        if not self._pending:
            raise RuntimeError("ALTO before_step must precede the optimizer update")
        try:
            self._after_applied_step()
        except BaseException:
            self._invalid = True
            raise

    def _after_applied_step(self) -> None:
        self._verify_topology()
        self._pending = False
        self._allocated_this_step.clear()
        self.step += 1
        if self.step <= self.warmup:
            return
        parameters = self._parameters()
        for i, parameter in enumerate(parameters):
            state = self._states[i]
            if parameter.ndim < 2:
                continue
            if state is None:
                raise RuntimeError("ALTO before_step must precede the optimizer update")
            current = self._read(i, parameter)
            quantized = self.quantize(current).detach().float()
            state["dw"].add_((current - state["w"]).abs())
            state["dq"].add_((quantized - state["q"]).abs())
            state["w"].copy_(current)
            state["q"].copy_(quantized)
            if self.within_window + 1 == self.period:
                flagged = state["dq"] > self.threshold * state["dw"]
                self._write(i, parameter, torch.where(flagged, quantized, current))
                snapped = self._read(i, parameter)
                state["w"].copy_(snapped)
                state["q"].copy_(self.quantize(snapped))
                state["dw"].zero_()
                state["dq"].zero_()
        self.within_window = (self.within_window + 1) % self.period

    def attach(self) -> None:
        if self._hooks:
            raise RuntimeError("ALTO hooks are already attached")
        self._hooks = [self.optimizer.register_step_pre_hook(lambda *_: self.before_step()),
                       self.optimizer.register_step_post_hook(lambda *_: self.after_step())]

    def close(self) -> None:
        for handle in self._hooks:
            handle.remove()
        self._hooks.clear()

    def state_dict(self) -> dict[str, Any]:
        if self._invalid:
            raise RuntimeError("ALTO cannot checkpoint after a failed post-update operation")
        if self._pending:
            raise RuntimeError("ALTO checkpoints require a completed optimizer step")
        self._verify_topology()
        value = {"version": 1 if self._regions is None else 2, "step": self.step, "within_window": self.within_window,
                "warmup": self.warmup, "period": self.period, "threshold": self.threshold,
                "states": [{k: v.detach().clone() for k, v in state.items()} if state else None
                           for state in self._states]}
        if self._regions is not None:
            value["topology"] = self._region_topology(self._regions)
        return value

    def load_state_dict(self, value: dict[str, Any]) -> None:
        if (value.get("version") != (1 if self._regions is None else 2) or value.get("warmup") != self.warmup
                or value.get("period") != self.period or value.get("threshold") != self.threshold):
            raise ValueError("ALTO checkpoint policy mismatch")
        self._verify_topology()
        if self._regions is not None and value.get("topology") != self._topology:
            raise ValueError("ALTO checkpoint selected expert topology mismatch")
        states, params = value.get("states"), self._parameters()
        step, within = value.get("step"), value.get("within_window")
        if (not isinstance(states, list) or len(states) != len(params) or type(step) is not int or step < 0
                or type(within) is not int or not 0 <= within < self.period):
            raise ValueError("invalid ALTO checkpoint topology")
        restored = []
        for i, (state, param) in enumerate(zip(states, params)):
            if state is None:
                restored.append(None)
            elif (isinstance(state, dict) and set(state) == {"w", "q", "dw", "dq"}
                  and all(isinstance(t, torch.Tensor) and t.shape == (
                      param.shape if self._regions is None else
                      (len(self._regions[i].expert_ids), *param.shape[1:]))
                          and t.dtype == torch.float32 and bool(torch.isfinite(t).all().item())
                          for t in state.values())
                  and all(bool((state[key] >= 0).all().item()) for key in ("dw", "dq"))):
                restored.append({k: t.to(device=param.device, dtype=torch.float32).clone() for k, t in state.items()})
            else:
                raise ValueError("invalid ALTO parameter state")
        if self._regions is not None and (
                within != max(0, step - self.warmup) % self.period
                or any((state is None) != (step <= self.warmup) for state in restored)):
            raise ValueError("invalid ALTO checkpoint window state")
        self.step, self.within_window, self._states = step, within, restored


def theseus_widths(blocks: int) -> tuple[int, ...]:
    if blocks <= 0:
        raise ValueError("Theseus requires at least one block")
    widths, width = [], 1
    while width < blocks:
        widths.append(width)
        width *= 2
    return (*widths, blocks)


def theseus_budgets(blocks: int, steps: int, gamma: float) -> tuple[int, ...]:
    widths = theseus_widths(blocks)
    if steps < 0 or math.isnan(gamma) or gamma < 0:
        raise ValueError("invalid Theseus schedule")
    if gamma == 0:
        return (steps, *(0 for _ in widths[1:]))
    if gamma == math.inf:
        return (*(0 for _ in widths[:-1]), steps)
    logs = [i * math.log(gamma) for i in range(len(widths))]
    weights = [math.exp(item - max(logs)) for item in logs]
    exact = [steps * item / sum(weights) for item in weights]
    result = [math.floor(item) for item in exact]
    order = sorted(range(len(exact)), key=lambda i: (-(exact[i] - result[i]), i))
    for i in order[:steps - sum(result)]:
        result[i] += 1
    return tuple(result)


class TheseusQAD:
    """Teacher-forced, binary-merge distillation over caller-owned blocks."""

    def __init__(self, teacher: Sequence[torch.nn.Module], student: Sequence[torch.nn.Module],
                 *, steps: int, layout_id: str, gamma: float = 1.0) -> None:
        if not teacher or len(teacher) != len(student):
            raise ValueError("teacher and student must expose matching blocks")
        if not layout_id:
            raise ValueError("Theseus requires a stable block-layout identifier")
        teacher_ids = {id(p) for block in teacher for p in block.parameters()}
        student_ids = {id(p) for block in student for p in block.parameters()}
        if teacher_ids & student_ids:
            raise ValueError("teacher and student parameters must be distinct")
        self.teacher, self.student = tuple(teacher), tuple(student)
        self.layout_id = layout_id
        self._teacher_ids, self._student_ids = teacher_ids, student_ids
        self._topology = tuple(
            tuple((name, tuple(param.shape), str(param.dtype)) for name, param in block.named_parameters())
            for block in (*self.teacher, *self.student)
        )
        self.widths = theseus_widths(len(teacher))
        self.budgets = theseus_budgets(len(teacher), steps, gamma)
        self.step = 0

    @property
    def width(self) -> int | None:
        cumulative = 0
        for width, budget in zip(self.widths, self.budgets):
            cumulative += budget
            if self.step < cumulative:
                return width
        return None

    def loss(self, x: torch.Tensor, *args: Any, **kwargs: Any) -> torch.Tensor:
        width = self.width
        if width is None:
            raise RuntimeError("Theseus warmup is complete; run the task objective")
        if any(module.training for block in self.teacher for module in block.modules()):
            raise ValueError("Theseus teacher blocks must be in evaluation mode")
        h = x.detach()
        losses = []
        for start in range(0, len(self.teacher), width):
            end = min(start + width, len(self.teacher))
            entry = h
            with torch.no_grad():
                for block in self.teacher[start:end]:
                    h = block(h, *args, **kwargs).detach()
            output = entry
            for block in self.student[start:end]:
                output = block(output, *args, **kwargs)
            losses.append(F.l1_loss(output.float(), h.float()))
        return torch.stack(losses).sum()

    def advance(self, *, applied: bool = True) -> None:
        if applied and self.width is not None:
            self.step += 1

    def training_step(self, optimizer: torch.optim.Optimizer, x: torch.Tensor, *args: Any,
                      task_loss: Callable[[], torch.Tensor] | None = None, **kwargs: Any) -> torch.Tensor:
        """Use the same optimizer and student parameters through both stages."""
        current = {id(p) for block in self.student for p in block.parameters()}
        bound = {id(p) for group in optimizer.param_groups for p in group["params"]}
        if current != self._student_ids or not current.issubset(bound) or bound & self._teacher_ids:
            raise ValueError("Theseus optimizer or student parameter identities changed")
        optimizer.zero_grad(set_to_none=True)
        if self.width is None:
            if task_loss is None:
                raise ValueError("Theseus task stage requires a task-loss closure")
            loss = task_loss()
        else:
            loss = self.loss(x, *args, **kwargs)
        if loss.ndim != 0 or not bool(torch.isfinite(loss).item()):
            raise FloatingPointError("Theseus requires a finite scalar loss")
        loss.backward()
        if any(p.grad is not None and not bool(torch.isfinite(p.grad).all().item())
               for group in optimizer.param_groups for p in group["params"]):
            optimizer.zero_grad(set_to_none=True)
            raise FloatingPointError("non-finite Theseus gradient")
        optimizer.step()
        self.advance()
        return loss.detach()

    def state_dict(self) -> dict[str, Any]:
        return {"version": 1, "step": self.step, "widths": self.widths, "budgets": self.budgets,
                "layout_id": self.layout_id, "topology": self._topology}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        step = state.get("step")
        if (state.get("version") != 1 or tuple(state.get("widths", ())) != self.widths
                or tuple(state.get("budgets", ())) != self.budgets
                or state.get("layout_id") != self.layout_id or state.get("topology") != self._topology
                or type(step) is not int or not 0 <= step <= sum(self.budgets)):
            raise ValueError("Theseus checkpoint schedule mismatch")
        self.step = step
