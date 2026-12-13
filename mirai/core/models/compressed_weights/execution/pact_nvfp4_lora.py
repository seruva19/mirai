"""Explicit, experimental PACT NVFP4 LoRA building blocks.

PACT's packed activation/weight flow is described in https://arxiv.org/abs/2610.25048.
The reference path uses reconstructed operands. Native execution is opt-in and
requires the existing block-scaled CUDA matmul capability.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from functools import lru_cache
import importlib.util
from math import prod
import math
from typing import Any, Callable
import weakref

import torch
import torch.nn.functional as F
from torch.autograd.function import once_differentiable

from mirai.core.models.compressed_weights.quantization.microscaling_quant import (
    MicroscalingMeta,
    _decode_e2m1,
    _decode_e4m3,
    _pack_nibbles,
    _unpack_nibbles,
    dequantize_microscaling,
    normalize_nvfp4_scale_rule,
    quantize_microscaling,
    validate_microscaling_payload,
)
from mirai.core.models.compressed_weights.quantization.sm120_grouped_fp4 import GroupedFP4Payload


@dataclass(frozen=True)
class PactRecipe:
    """The complete quantizer recipe shared by compatible consumers."""

    scale_rule: str = "standard"

    def __post_init__(self) -> None:
        if normalize_nvfp4_scale_rule(self.scale_rule) != self.scale_rule:
            raise ValueError("PACT scale rule must use its canonical spelling")


DEFAULT_PACT_RECIPE = PactRecipe()


@dataclass(frozen=True)
class PactTensor:
    codes: torch.Tensor
    scales: torch.Tensor
    global_scale: torch.Tensor
    meta: MicroscalingMeta
    recipe: PactRecipe = DEFAULT_PACT_RECIPE

    def validate(self) -> None:
        if self.meta.format != "nvfp4" or not self.meta.shape or any(n <= 0 for n in self.meta.shape):
            raise ValueError("PACT payload requires a nonempty NVFP4 tensor")
        if self.meta.shape[-1] % 16:
            raise ValueError("PACT reduction dimensions must be aligned to 16")
        if not (self.codes.device == self.scales.device == self.global_scale.device):
            raise ValueError("PACT payload tensors must share a device")
        if self.global_scale.dtype != torch.float32:
            raise ValueError("PACT tensor scale must use float32")
        if any(t.requires_grad for t in self.tensors()):
            raise ValueError("PACT payload tensors must be frozen")
        validate_microscaling_payload(*self.tensors(), self.meta)

    def tensors(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.codes, self.scales, self.global_scale

    def decode(self, *, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
        return dequantize_microscaling(*self.tensors(), self.meta, dtype=dtype, device=device)

    @property
    def nbytes(self) -> int:
        return sum(t.numel() * t.element_size() for t in self.tensors())


def pack_pact_tensor(value: torch.Tensor, recipe: PactRecipe = DEFAULT_PACT_RECIPE) -> PactTensor:
    if not value.is_floating_point() or not value.ndim or value.shape[-1] % 16 or value.numel() == 0:
        raise ValueError("PACT input must be nonempty floating point with a 16-aligned last dimension")
    return PactTensor(*quantize_microscaling("nvfp4", value, nvfp4_scale_rule=recipe.scale_rule), recipe)


def _signature(tensor: torch.Tensor) -> tuple[Any, ...]:
    try:
        return (id(tensor), int(tensor._version), tensor.untyped_storage()._cdata,
                tuple(tensor.shape), tuple(tensor.stride()), tensor.storage_offset(),
                str(tensor.dtype), str(tensor.device))
    except RuntimeError as exc:
        raise RuntimeError("PACT requires versioned tensors; inference tensors are unsupported") from exc


class PactForwardCache:
    """A byte-bounded, one-forward cache; it never retains an upstream tensor."""

    def __init__(self, capacity_bytes: int) -> None:
        if capacity_bytes <= 0:
            raise ValueError("PACT forward-cache capacity must be positive")
        self.capacity_bytes = int(capacity_bytes)
        self.resident_bytes = 0
        self._closed = False
        self._entries: OrderedDict[tuple[int, PactRecipe], tuple[Any, tuple[Any, ...], PactTensor, tuple[Any, ...]]] = OrderedDict()

    def quantize(self, value: torch.Tensor, recipe: PactRecipe = DEFAULT_PACT_RECIPE) -> PactTensor:
        if self._closed:
            raise RuntimeError("PACT forward cache is closed")
        key = (id(value), recipe)
        signature = _signature(value)
        entry = self._entries.get(key)
        if entry is not None:
            if entry[0]() is value and entry[1] == signature:
                if tuple(_signature(t) for t in entry[2].tensors()) != entry[3]:
                    raise RuntimeError("PACT cached activation payload was mutated")
                self._entries.move_to_end(key)
                return entry[2]
            self.resident_bytes -= self._entries.pop(key)[2].nbytes
        packed = pack_pact_tensor(value, recipe)
        self._remember(value, packed)
        return packed

    def _remember(self, value: torch.Tensor, packed: PactTensor) -> None:
        if self._closed:
            raise RuntimeError("PACT forward cache is closed")
        packed.validate()
        if tuple(value.shape) != packed.meta.shape or value.device != packed.codes.device:
            raise ValueError("PACT cached payload does not match the source layout")
        key = (id(value), packed.recipe)
        old = self._entries.pop(key, None)
        if old is not None:
            self.resident_bytes -= old[2].nbytes
        if packed.nbytes <= self.capacity_bytes:
            while self._entries and self.resident_bytes + packed.nbytes > self.capacity_bytes:
                self.resident_bytes -= self._entries.popitem(last=False)[1][2].nbytes
            self._entries[key] = (weakref.ref(value), _signature(value), packed,
                                  tuple(_signature(t) for t in packed.tensors()))
            self.resident_bytes += packed.nbytes

    def close(self) -> None:
        self._entries.clear()
        self.resident_bytes = 0
        self._closed = True

    def __enter__(self) -> PactForwardCache:
        if self._closed:
            raise RuntimeError("PACT forward cache is closed")
        return self

    def __exit__(self, *_args: object) -> None:
        self.close()


@dataclass(frozen=True)
class PactWeightLayouts:
    """Forward and transposed NVFP4 generations for frozen projections."""

    forward: PactTensor
    backward: PactTensor
    _generation: tuple[tuple[Any, ...], ...]
    _source_guard: Callable[[], None] | None = None

    @classmethod
    def from_forward(cls, forward: PactTensor, *, source_guard: Callable[[], None] | None = None) -> PactWeightLayouts:
        forward.validate()
        if len(forward.meta.shape) != 2 or forward.meta.shape[0] % 16:
            raise ValueError("PACT weight layouts require a matrix aligned to 16 in both dimensions")
        if forward.recipe.scale_rule == "tile16":
            rows, cols = forward.meta.shape
            grid = forward.scales.reshape(rows // 16, 16, cols // 16)
            if not torch.equal(grid, grid[:, :1].expand_as(grid)):
                raise ValueError("NVFP4 tile16 requires one shared scale per tile.")
            scales = grid[:, 0].t().repeat_interleave(16, dim=0).reshape(-1)
            codes = _unpack_nibbles(forward.codes).reshape(rows, cols)
            backward = PactTensor(
                _pack_nibbles(codes.t().reshape(-1, 16)), scales, forward.global_scale.clone(),
                MicroscalingMeta("nvfp4", 16, (cols, rows), 0), forward.recipe,
            )
        else:
            dense = forward.decode(dtype=torch.bfloat16, device=forward.codes.device)
            backward = pack_pact_tensor(dense.t().contiguous(), forward.recipe)
        generation = tuple(_signature(t) for t in (*forward.tensors(), *backward.tensors()))
        return cls(forward, backward, generation, source_guard)

    @classmethod
    def from_grouped(cls, value: GroupedFP4Payload, group: int, *,
                     source_guard: Callable[[], None] | None = None) -> PactWeightLayouts:
        value.validate()
        if value.meta.format != "nvfp4" or not 0 <= group < value.codes.shape[0]:
            raise ValueError("PACT requires an in-range NVFP4 grouped weight")
        forward = PactTensor(value.codes[group], value.scales[group], value.global_scales[group],
                             value.meta, PactRecipe(value.nvfp4_scale_rule))
        return cls.from_forward(forward, source_guard=source_guard)

    def validate(self) -> None:
        if self._source_guard is not None:
            self._source_guard()
        self.forward.validate()
        self.backward.validate()
        if self.backward.meta.shape != tuple(reversed(self.forward.meta.shape)):
            raise ValueError("PACT backward shape does not transpose the forward shape")
        if tuple(_signature(t) for t in (*self.forward.tensors(), *self.backward.tensors())) != self._generation:
            raise RuntimeError("PACT packed weight generation changed")


def _resident_signature(owner: Any, key: str) -> tuple[Any, ...]:
    buffers = tuple(getattr(owner, f"{key}_{suffix}") for suffix in ("mx", "mx_scale", "mx_global"))
    return (tuple(_signature(t) for t in buffers), owner._microscaling_meta[key],
            owner._microscaling_shapes[key], owner._quant_format, owner._nvfp4_scale_rule)


class PactResidentWeightCache:
    """Byte-bounded dual layouts for resident projection generations."""

    def __init__(self, owner: Any, capacity_bytes: int = 256 * 1024 * 1024) -> None:
        if capacity_bytes <= 0:
            raise ValueError("PACT weight cache capacity must be positive")
        self._owner = weakref.ref(owner)
        self.capacity_bytes = int(capacity_bytes)
        self.resident_bytes = 0
        self._entries: OrderedDict[tuple[str, int], tuple[tuple[Any, ...], PactWeightLayouts]] = OrderedDict()
        self._signatures: dict[str, tuple[Any, ...]] = {}

    def get(self, key: str, expert: int) -> PactWeightLayouts:
        owner = self._owner()
        if owner is None:
            raise RuntimeError("PACT resident expert owner has been released")
        signature = _resident_signature(owner, key)
        if self._signatures.get(key, signature) != signature:
            for entry_key in tuple(self._entries):
                if entry_key[0] == key:
                    self.resident_bytes -= self._entries.pop(entry_key)[1].backward.nbytes
        self._signatures[key] = signature
        cached = self._entries.get((key, expert))
        if cached is not None and cached[0] == signature:
            cached[1].validate()
            self._entries.move_to_end((key, expert))
            return cached[1]
        owner_ref = self._owner

        def guard() -> None:
            current = owner_ref()
            try:
                changed = current is None or _resident_signature(current, key) != signature
            except (AttributeError, KeyError):
                changed = True
            if changed:
                raise RuntimeError("PACT resident weight generation changed")

        grouped = GroupedFP4Payload(
            getattr(owner, f"{key}_mx"), getattr(owner, f"{key}_mx_scale"),
            getattr(owner, f"{key}_mx_global"), owner._microscaling_meta[key], owner._nvfp4_scale_rule,
        )
        layouts = PactWeightLayouts.from_grouped(grouped, expert, source_guard=guard)
        size = layouts.backward.nbytes
        if size <= self.capacity_bytes:
            while self._entries and self.resident_bytes + size > self.capacity_bytes:
                self.resident_bytes -= self._entries.popitem(last=False)[1][1].backward.nbytes
            self._entries[(key, expert)] = (signature, layouts)
            self.resident_bytes += size
        return layouts

    def clear(self) -> None:
        self._entries.clear()
        self._signatures.clear()
        self.resident_bytes = 0


@dataclass(frozen=True)
class PactCacheResidency:
    owners: int
    resident_bytes: int
    capacity_bytes: int


def pact_cache_residency(model: torch.nn.Module) -> PactCacheResidency:
    """Report aggregate persistent cache bytes; in-flight autograd is separate."""
    caches = [getattr(module, "_pact_weight_layout_cache", None) for module in model.modules()]
    caches = [cache for cache in caches if isinstance(cache, PactResidentWeightCache)]
    return PactCacheResidency(len(caches), sum(cache.resident_bytes for cache in caches),
                              sum(cache.capacity_bytes for cache in caches))


def _matmul(x: PactTensor, weight: PactTensor, *, native: bool, dtype: torch.dtype) -> torch.Tensor:
    rows = x.codes.numel() * 2 // x.meta.shape[-1]
    n, k = weight.meta.shape
    if x.meta.shape[-1] != k or x.codes.device != weight.codes.device:
        raise ValueError("PACT operands must share a device and reduction dimension")
    if not native:
        with torch.autocast(device_type=x.codes.device.type, enabled=False):
            return (x.decode(dtype=torch.float32, device=x.codes.device).reshape(rows, k)
                    @ weight.decode(dtype=torch.float32, device=x.codes.device).t()).to(dtype)
    from mirai.core.models.compressed_weights.quantization.native_fp4 import _native_payload
    from mirai.core.moe.runtime.gemm import probe_backend

    device = x.codes.device
    status = probe_backend("scaled_mm_fp4", device=device)
    if device.type != "cuda" or not status.available:
        raise RuntimeError(f"PACT native NVFP4 matmul unavailable: {status.reason}")
    if torch.cuda.get_device_capability(device) != (12, 0):
        raise RuntimeError("PACT native NVFP4 matmul requires SM120")
    if not hasattr(torch, "float4_e2m1fn_x2") or not hasattr(torch, "float8_e4m3fn"):
        raise RuntimeError("PACT native NVFP4 dtypes are unavailable")
    m_pad, n_pad, k_pad = rows + (-rows) % 32, n + (-n) % 32, k + (-k) % 128
    a, sa = _native_payload(x.codes, x.scales, rows, k, block_size=16,
                            scale_dtype=torch.float8_e4m3fn, padded_rows=m_pad, padded_columns=k_pad)
    b, sb = _native_payload(weight.codes, weight.scales, n, k, block_size=16,
                            scale_dtype=torch.float8_e4m3fn, padded_rows=n_pad, padded_columns=k_pad)
    out = torch._scaled_mm(a, b.t(), sa, sb, out_dtype=torch.float32, use_fast_accum=False)
    return (out[:rows, :n] * x.global_scale * weight.global_scale).to(dtype)


class _PactLinear(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, a, b, x_codes, x_scales, x_global, layouts, recipe, scale, native, gradient_recipe):
        layouts.validate()
        packed = PactTensor(x_codes, x_scales, x_global, MicroscalingMeta("nvfp4", 16, tuple(x.shape), 0), recipe)
        packed.validate()
        x_hat = packed.decode(dtype=x.dtype, device=x.device).reshape(-1, x.shape[-1])
        result = _matmul(packed, layouts.forward, native=native, dtype=x.dtype)
        # Reconstructed input and adapter factors are BF16 in PACT. Round the
        # low-rank intermediate to that dtype before the second GEMM.
        with torch.autocast(device_type=x.device.type, enabled=False):
            low = F.linear(x_hat.float(), a.float()).to(x.dtype)
            adapter = F.linear(low.float(), b.float()).to(x.dtype)
            result = result + adapter * scale
        ctx.save_for_backward(a, b, x_codes, x_scales, x_global, *layouts.forward.tensors(), *layouts.backward.tensors())
        ctx.layouts, ctx.recipe, ctx.scale, ctx.native = layouts, recipe, scale, native
        ctx.gradient_recipe = gradient_recipe
        ctx.shape, ctx.dtype = tuple(x.shape), x.dtype
        return result.reshape(*x.shape[:-1], b.shape[0])

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output):
        a, b, x_codes, x_scales, x_global, *_ = ctx.saved_tensors
        ctx.layouts.validate()
        x_payload = PactTensor(x_codes, x_scales, x_global, MicroscalingMeta("nvfp4", 16, ctx.shape, 0), ctx.recipe)
        x_hat = x_payload.decode(dtype=ctx.dtype, device=grad_output.device).reshape(-1, ctx.shape[-1])
        grad = grad_output.reshape(-1, grad_output.shape[-1]).to(ctx.dtype)
        q_grad = pack_pact_tensor(grad, ctx.gradient_recipe)
        base_dx = _matmul(q_grad, ctx.layouts.backward, native=ctx.native, dtype=ctx.dtype)
        with torch.autocast(device_type=grad.device.type, enabled=False):
            grad_low = (grad.float() @ b.float()).to(ctx.dtype)
            low = (x_hat.float() @ a.float().t()).to(ctx.dtype)
            dx = base_dx + (grad_low.float() @ a.float()).to(ctx.dtype) * ctx.scale
            da = ((grad_low.float().t() @ x_hat.float()) * ctx.scale).to(a.dtype)
            db = ((grad.float().t() @ low.float()) * ctx.scale).to(b.dtype)
        return dx.reshape(ctx.shape), da, db, None, None, None, None, None, None, None, None


def pact_lora_linear(x: torch.Tensor, a: torch.Tensor, b: torch.Tensor, layouts: PactWeightLayouts,
                     cache: PactForwardCache, *, scale: float = 1.0, native: bool = False,
                     recipe: PactRecipe = DEFAULT_PACT_RECIPE, gradient_recipe: PactRecipe | None = None) -> torch.Tensor:
    """Project a shared quantized input using the selected backward layout for dX."""
    layouts.validate()
    n, k = layouts.forward.meta.shape
    if (x.ndim < 2 or x.shape[-1] != k or a.ndim != 2 or b.ndim != 2
            or a.shape[1] != k or b.shape != (n, a.shape[0])
            or x.device != a.device or a.device != b.device or x.device != layouts.forward.codes.device
            or x.dtype != a.dtype or a.dtype != b.dtype or not x.is_floating_point()
            or not math.isfinite(float(scale))):
        raise ValueError("PACT LoRA input, factors and frozen weight have incompatible shapes, dtype or device")
    if not x.numel():
        return F.linear(F.linear(x, a), b) * float(scale)
    packed = cache.quantize(x, recipe)
    return _PactLinear.apply(x, a, b, *packed.tensors(), layouts, recipe, float(scale), bool(native),
                             recipe if gradient_recipe is None else gradient_recipe)


class _PactRmsNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, eps, recipe):
        inv = torch.rsqrt(x.float().square().mean(dim=-1, keepdim=True) + eps)
        result = (x.float() * inv * weight.float()).to(x.dtype)
        packed = pack_pact_tensor(result, recipe)
        ctx.save_for_backward(weight, inv, *packed.tensors())
        ctx.meta, ctx.recipe, ctx.dtype = packed.meta, recipe, x.dtype
        ctx.mark_non_differentiable(*packed.tensors())
        return result, *packed.tensors()

    @staticmethod
    @once_differentiable
    def backward(ctx, grad, _codes_grad, _scales_grad, _global_grad):
        weight, inv, codes, scales, global_scale = ctx.saved_tensors
        y = PactTensor(codes, scales, global_scale, ctx.meta, ctx.recipe).decode(
            dtype=torch.float32, device=grad.device,
        )
        gamma = weight.float()
        normalized = y / gamma
        dx = inv * (gamma * grad.float() - normalized * (y * grad.float()).mean(dim=-1, keepdim=True))
        return dx.to(ctx.dtype), None, None, None


def pact_rmsnorm(x: torch.Tensor, weight: torch.Tensor, cache: PactForwardCache, *, eps: float = 1e-6,
                 recipe: PactRecipe = DEFAULT_PACT_RECIPE) -> torch.Tensor:
    """Share the normalized NVFP4 output with compatible projection consumers."""
    if (x.ndim < 2 or not x.is_floating_point() or x.shape[-1] % 16 or x.numel() == 0
            or weight.shape != (x.shape[-1],) or weight.requires_grad or weight.device != x.device
            or not weight.is_floating_point() or not 0 < float(eps) < float("inf")):
        raise ValueError("PACT RMSNorm requires frozen matching affine weights, aligned inputs and positive finite eps")
    if not bool((torch.isfinite(weight) & (weight != 0)).all().item()):
        raise ValueError("PACT RMSNorm weights must be finite and nonzero")
    result, codes, scales, global_scale = _PactRmsNorm.apply(x, weight, float(eps), recipe)
    cache._remember(result, PactTensor(codes, scales, global_scale,
                                       MicroscalingMeta("nvfp4", 16, tuple(result.shape), 0), recipe))
    return result


def _pack_branch(mask: torch.Tensor) -> torch.Tensor:
    flat = mask.reshape(-1).to(torch.uint8)
    flat = F.pad(flat, (0, (-flat.numel()) % 8))
    shifts = torch.arange(8, device=mask.device, dtype=torch.uint8)
    return torch.sum(flat.reshape(-1, 8) << shifts, dim=-1).to(torch.uint8)


def _unpack_branch(mask: torch.Tensor, shape: tuple[int, ...]) -> torch.Tensor:
    shifts = torch.arange(8, device=mask.device, dtype=torch.uint8)
    return (((mask.unsqueeze(-1) >> shifts) & 1).flatten()[:prod(shape)]
            .reshape(shape).bool())


def _pact_nonlinear_derivative(grad, gate, up, activation, gate_active, below, above):
    """Apply the PACT surrogate derivative to decoded FP32 values and original masks."""
    if activation == "silu":
        sigmoid = torch.sigmoid(gate)
        return (grad * up * (sigmoid + gate * sigmoid * (1 - sigmoid)),
                grad * gate * sigmoid)
    gate = torch.where(gate_active, gate.clamp(max=7.0), 7.0)
    sigmoid = torch.sigmoid(1.702 * gate)
    deriv = (sigmoid + 1.702 * gate * sigmoid * (1 - sigmoid)) * gate_active
    if up is None:
        return grad * deriv, None
    up = torch.where(below, -7.0, torch.where(above, 7.0, up.clamp(-7.0, 7.0)))
    return grad * deriv * (up + 1.0), grad * gate * sigmoid * ~(below | above)


def _pact_nonlinear_decode(codes, scales, global_scale, shape):
    # Interleave the low and high nibbles from each byte in NVFP4 block order.
    values = torch.stack((codes & 0x0F, codes >> 4), dim=-1).reshape(-1, 16)
    decoded_scale = _decode_e4m3(scales) * global_scale
    return (_decode_e2m1(values) * decoded_scale.unsqueeze(-1)).reshape(shape)


def _pact_nonlinear_mask(mask, shape):
    # PACT's 16-aligned rows always fill every byte of the saved branch mask.
    shifts = torch.arange(8, device=mask.device, dtype=torch.uint8)
    return (((mask.unsqueeze(-1) >> shifts) & 1).reshape(shape).bool())


def _pact_nonlinear_tensor_backward(grad_output, gate_codes, gate_scales, gate_global,
                                    up_codes, up_scales, up_global, gate_mask, below_mask,
                                    above_mask, activation):
    shape = tuple(grad_output.shape)
    gate = _pact_nonlinear_decode(gate_codes, gate_scales, gate_global, shape)
    up = None if up_codes is None else _pact_nonlinear_decode(up_codes, up_scales, up_global, shape)
    gate_active = None if gate_mask is None else _pact_nonlinear_mask(gate_mask, shape)
    below = None if below_mask is None else _pact_nonlinear_mask(below_mask, shape)
    above = None if above_mask is None else _pact_nonlinear_mask(above_mask, shape)
    return _pact_nonlinear_derivative(grad_output.float(), gate, up, activation, gate_active, below, above)


def _require_compiled_pact_runtime(device):
    if device.type != "cuda" or torch.cuda.get_device_capability(device) != (12, 0):
        raise RuntimeError("PACT compiled backward requires an SM120 CUDA device.")
    if (not callable(getattr(torch, "compile", None)) or not hasattr(torch, "compiler")
            or not callable(getattr(torch.compiler, "is_compiling", None))
            or importlib.util.find_spec("triton") is None):
        raise RuntimeError("PACT compiled backward requires torch.compile with CUDA Triton support.")
    from torch import _dynamo

    if _dynamo.config.suppress_errors:
        raise RuntimeError("PACT compiled backward requires torch._dynamo.config.suppress_errors=False.")


@lru_cache(maxsize=3)
def _compiled_pact_nonlinear_backward(activation):
    # Separate function definitions give each activation its own Dynamo code
    # object so distinct mask/operand signatures never exhaust recompile_limit.
    if activation == "silu":
        def graph_silu(grad_output, gate_codes, gate_scales, gate_global, up_codes, up_scales,
                       up_global, gate_mask, below_mask, above_mask, output_dtype):
            if not torch.compiler.is_compiling():
                raise RuntimeError("PACT compiled backward cannot fall back to eager execution.")
            dg, du = _pact_nonlinear_tensor_backward(
                grad_output, gate_codes, gate_scales, gate_global, up_codes, up_scales,
                up_global, gate_mask, below_mask, above_mask, "silu",
            )
            return dg.to(output_dtype), None if du is None else du.to(output_dtype)

        return torch.compile(graph_silu, backend="inductor", fullgraph=True, dynamic=True)

    if activation == "gelu7":
        def graph_gelu7(grad_output, gate_codes, gate_scales, gate_global, up_codes, up_scales,
                        up_global, gate_mask, below_mask, above_mask, output_dtype):
            if not torch.compiler.is_compiling():
                raise RuntimeError("PACT compiled backward cannot fall back to eager execution.")
            dg, du = _pact_nonlinear_tensor_backward(
                grad_output, gate_codes, gate_scales, gate_global, up_codes, up_scales,
                up_global, gate_mask, below_mask, above_mask, "gelu7",
            )
            return dg.to(output_dtype), None if du is None else du.to(output_dtype)

        return torch.compile(graph_gelu7, backend="inductor", fullgraph=True, dynamic=True)

    def graph_swiglu7(grad_output, gate_codes, gate_scales, gate_global, up_codes, up_scales,
                      up_global, gate_mask, below_mask, above_mask, output_dtype):
        if not torch.compiler.is_compiling():
            raise RuntimeError("PACT compiled backward cannot fall back to eager execution.")
        dg, du = _pact_nonlinear_tensor_backward(
            grad_output, gate_codes, gate_scales, gate_global, up_codes, up_scales,
            up_global, gate_mask, below_mask, above_mask, "swiglu7",
        )
        return dg.to(output_dtype), None if du is None else du.to(output_dtype)

    return torch.compile(graph_swiglu7, backend="inductor", fullgraph=True, dynamic=True)


class _PactNonlinear(torch.autograd.Function):
    @staticmethod
    def forward(ctx, gate, up, activation, recipe, compiled_backward):
        g = gate.float()
        if activation == "silu":
            result = F.silu(g) * up.float()
        else:
            capped = g.clamp(max=7.0)
            result = capped * torch.sigmoid(1.702 * capped)
            if activation == "swiglu7":
                result = result * (up.float().clamp(-7.0, 7.0) + 1.0)
        gp = pack_pact_tensor(gate, recipe)
        up_p = pack_pact_tensor(up, recipe) if up is not None else None
        masks = []
        if activation != "silu":
            masks.append(_pack_branch(gate <= 7.0))
        if activation == "swiglu7":
            masks.extend((_pack_branch(up < -7.0), _pack_branch(up > 7.0)))
        ctx.save_for_backward(*gp.tensors(), *(up_p.tensors() if up_p is not None else ()), *masks)
        ctx.meta, ctx.recipe, ctx.activation, ctx.dtype = gp.meta, recipe, activation, gate.dtype
        ctx.compiled_backward = compiled_backward
        return result.to(gate.dtype)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output):
        saved = ctx.saved_tensors
        is_gated = ctx.activation != "gelu7"
        offset = 6 if is_gated else 3
        gate_mask = saved[offset] if ctx.activation != "silu" else None
        below = saved[offset + 1] if ctx.activation == "swiglu7" else None
        above = saved[offset + 2] if ctx.activation == "swiglu7" else None
        if ctx.compiled_backward:
            # The flag may have changed since forward; never accept an eager fallback.
            _require_compiled_pact_runtime(grad_output.device)
            up_tensors = saved[3:6] if is_gated else (None, None, None)
            try:
                dg, du = _compiled_pact_nonlinear_backward(ctx.activation)(
                    grad_output, *saved[:3], *up_tensors, gate_mask, below, above, ctx.dtype,
                )
            except Exception as exc:
                raise RuntimeError("PACT compiled nonlinear backward failed; eager fallback is disabled.") from exc
        else:
            gate = PactTensor(*saved[:3], ctx.meta, ctx.recipe).decode(dtype=torch.float32, device=grad_output.device)
            up = (PactTensor(*saved[3:6], ctx.meta, ctx.recipe).decode(dtype=torch.float32, device=grad_output.device)
                  if is_gated else None)
            dg, du = _pact_nonlinear_derivative(
                grad_output.float(), gate, up, ctx.activation,
                None if gate_mask is None else _unpack_branch(gate_mask, ctx.meta.shape),
                None if below is None else _unpack_branch(below, ctx.meta.shape),
                None if above is None else _unpack_branch(above, ctx.meta.shape),
            )
            dg = dg.to(ctx.dtype)
            du = None if du is None else du.to(ctx.dtype)
        return dg, du, None, None, None


def pact_nonlinear(gate: torch.Tensor, up: torch.Tensor | None, activation: str,
                   recipe: PactRecipe = DEFAULT_PACT_RECIPE, *, compiled_backward: bool = False) -> torch.Tensor:
    """BF16/FP32 forward with packed backward state and exact clamp-branch masks."""
    if activation not in {"silu", "swiglu7", "gelu7"}:
        raise ValueError("PACT activation must be silu, swiglu7 or gelu7")
    if (not gate.is_floating_point() or gate.ndim < 1 or gate.shape[-1] % 16
            or (activation == "gelu7") != (up is None)
            or (up is not None and (up.shape != gate.shape or up.dtype != gate.dtype or up.device != gate.device))):
        raise ValueError("PACT gate/up operands do not match the activation")
    if compiled_backward:
        if not gate.numel():
            raise ValueError("PACT compiled backward requires nonempty gate/up tensors.")
        _require_compiled_pact_runtime(gate.device)
        if (gate.ndim != 2 or gate.dtype not in (torch.float32, torch.bfloat16)
                or not gate.is_contiguous() or (up is not None and not up.is_contiguous())):
            raise ValueError("PACT compiled backward requires contiguous 2-D FP32 or BF16 gate/up tensors.")
    if not gate.numel():
        return gate if up is None else gate * up
    return _PactNonlinear.apply(gate, up, activation, recipe, bool(compiled_backward))
