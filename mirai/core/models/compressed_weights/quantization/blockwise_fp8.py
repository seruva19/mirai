"""DeepSeek-style block-scaled E4M3 reference execution.

Weights use one FP32 dequantization scale per 128x128 tile and activations use
one online scale per token and 128 input channels.  Every K tile contributes to
an FP32 accumulator.  Backward deliberately dequantizes the frozen weight and
computes input gradients in FP32; DeepSeek-V3 Appendix B.2 reports that applying
the 128x128 scheme to Dgrad is unstable.

Sources:
https://arxiv.org/abs/2412.19437
https://github.com/deepseek-ai/DeepSeek-V3
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import sys

try:
    import torch
    import torch.nn.functional as F
except ModuleNotFoundError:  # pragma: no cover
    torch = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]

from .microscaling_quant import _decode_e4m3, _encode_e4m3


BLOCKWISE_FP8_FORMATS = ("fp8",)
BLOCKWISE_FP8_BLOCK_SIZE = 128
_E4M3_MAX = 448.0


@dataclass(frozen=True)
class BlockwiseFP8Meta:
    shape: tuple[int, int]
    weight_block: tuple[int, int] = (
        BLOCKWISE_FP8_BLOCK_SIZE,
        BLOCKWISE_FP8_BLOCK_SIZE,
    )
    activation_block: int = BLOCKWISE_FP8_BLOCK_SIZE


def _require_torch() -> None:
    if torch is None:  # pragma: no cover
        raise RuntimeError("blockwise FP8 quantization requires torch.")


def _padded_shape(meta: BlockwiseFP8Meta) -> tuple[int, int]:
    out_features, in_features = meta.shape
    block_out, block_in = meta.weight_block
    return (
        math.ceil(out_features / block_out) * block_out,
        math.ceil(in_features / block_in) * block_in,
    )


def validate_blockwise_fp8_payload(
    codes: "torch.Tensor",
    scales: "torch.Tensor",
    meta: BlockwiseFP8Meta,
) -> None:
    """Validate one matrix or a leading batch of equally shaped matrices."""
    _require_torch()
    _validate_blockwise_fp8_layout(codes, scales, meta)
    if bool(((codes & 0x7F) == 0x7F).any().item()):
        raise ValueError("blockwise FP8 payload cannot contain E4M3 NaN codes.")
    if not bool((torch.isfinite(scales) & (scales > 0.0)).all().item()):
        raise ValueError("blockwise FP8 dequantization scales must be finite and positive.")


def _validate_blockwise_fp8_layout(
    codes: "torch.Tensor",
    scales: "torch.Tensor",
    meta: BlockwiseFP8Meta,
) -> None:
    if tuple(meta.weight_block) != (
        BLOCKWISE_FP8_BLOCK_SIZE,
        BLOCKWISE_FP8_BLOCK_SIZE,
    ) or int(meta.activation_block) != BLOCKWISE_FP8_BLOCK_SIZE:
        raise ValueError("blockwise FP8 metadata must use 128x128/1x128 scaling.")
    if len(meta.shape) != 2 or min(meta.shape) <= 0:
        raise ValueError("blockwise FP8 metadata must declare a positive 2D shape.")
    if codes.dtype != torch.uint8 or scales.dtype != torch.float32:
        raise ValueError("blockwise FP8 codes/scales must use uint8/float32 storage.")
    if tuple(codes.shape[-2:]) != tuple(meta.shape):
        raise ValueError("blockwise FP8 code shape does not match metadata.")
    block_out, block_in = meta.weight_block
    expected_scale_shape = (
        math.ceil(meta.shape[0] / block_out),
        math.ceil(meta.shape[1] / block_in),
    )
    if tuple(scales.shape[:-2]) != tuple(codes.shape[:-2]) or tuple(
        scales.shape[-2:]
    ) != expected_scale_shape:
        raise ValueError("blockwise FP8 scale shape does not match the code payload.")


def quantize_blockwise_fp8_weight(
    weight: "torch.Tensor",
) -> tuple["torch.Tensor", "torch.Tensor", BlockwiseFP8Meta]:
    """Encode a 2D frozen weight with FP32 128x128 dequantization scales."""
    _require_torch()
    if weight.ndim != 2:
        raise ValueError(f"blockwise FP8 expects a 2D weight, got {tuple(weight.shape)}.")
    source = weight.detach().float()
    if not bool(torch.isfinite(source).all().item()):
        raise ValueError("blockwise FP8 quantization requires finite weights.")
    meta = BlockwiseFP8Meta(tuple(int(dim) for dim in source.shape))
    padded_out, padded_in = _padded_shape(meta)
    padded = F.pad(
        source,
        (0, padded_in - meta.shape[1], 0, padded_out - meta.shape[0]),
    )
    block = BLOCKWISE_FP8_BLOCK_SIZE
    tiles = padded.reshape(padded_out // block, block, padded_in // block, block)
    amax = tiles.abs().amax(dim=(1, 3))
    scales = (amax / _E4M3_MAX).clamp(min=1e-30).to(torch.float32)
    normalized = tiles / scales[:, None, :, None]
    codes = _encode_e4m3(normalized).reshape(padded_out, padded_in)
    codes = codes[: meta.shape[0], : meta.shape[1]].contiguous()
    _validate_blockwise_fp8_layout(codes, scales, meta)
    return codes, scales.contiguous(), meta


def dequantize_blockwise_fp8_weight(
    codes: "torch.Tensor",
    scales: "torch.Tensor",
    meta: BlockwiseFP8Meta,
    *,
    dtype: "torch.dtype",
    device: "torch.device",
    out: "torch.Tensor | None" = None,
) -> "torch.Tensor":
    """Decode one matrix or a leading batch of matrices."""
    _require_torch()
    _validate_blockwise_fp8_layout(codes, scales, meta)
    target = torch.device(device)
    padded_out, padded_in = _padded_shape(meta)
    block = BLOCKWISE_FP8_BLOCK_SIZE
    stored = codes.to(device=target)
    if out is not None:
        if out.shape != codes.shape or out.dtype != dtype or out.device != stored.device or not out.is_contiguous():
            raise ValueError("FP8 output must be contiguous and match the target shape, device, and dtype.")
        scales = scales.to(device=target)
        if (
            sys.platform == "linux" and out.is_cuda and stored.is_contiguous() and scales.is_contiguous()
            and dtype in {torch.float16, torch.bfloat16, torch.float32}
        ):
            try:
                from .blockwise_fp8_triton import decode_fp8_out
            except ImportError:
                pass
            else:
                decode_fp8_out(stored, scales, out)
                return out
        for row in range(0, meta.shape[0], block):
            for col in range(0, meta.shape[1], block):
                decoded = _decode_e4m3(stored[..., row:row + block, col:col + block])
                scale = scales[..., row // block, col // block, None, None]
                torch.mul(decoded, scale, out=out[..., row:row + block, col:col + block])
        return out
    padded = F.pad(
        stored,
        (0, padded_in - meta.shape[1], 0, padded_out - meta.shape[0]),
    )
    leading = tuple(int(dim) for dim in padded.shape[:-2])
    tiles = padded.reshape(
        *leading,
        padded_out // block,
        block,
        padded_in // block,
        block,
    )
    decoded = _decode_e4m3(tiles)
    decoded = decoded * scales.to(device=target)[..., :, None, :, None]
    weight = decoded.reshape(*leading, padded_out, padded_in)
    return weight[..., : meta.shape[0], : meta.shape[1]].to(dtype=dtype)


def _quantize_activation_tiles(
    x_2d: "torch.Tensor",
    *,
    padded_in: int,
) -> tuple["torch.Tensor", "torch.Tensor"]:
    block = BLOCKWISE_FP8_BLOCK_SIZE
    padded = F.pad(x_2d.float(), (0, padded_in - int(x_2d.shape[-1])))
    tiles = padded.reshape(-1, padded_in // block, block)
    # The official reference clamps activation amax to 1e-4 before scaling.
    scales = tiles.abs().amax(dim=-1).clamp(min=1e-4) / _E4M3_MAX
    codes = _encode_e4m3(tiles / scales.unsqueeze(-1))
    return codes, scales


class _ScaledAddmmUnsupported(RuntimeError):
    pass


def _blockwise_fp8_matmul_2d(
    x_2d: "torch.Tensor",
    codes: "torch.Tensor",
    scales: "torch.Tensor",
    meta: BlockwiseFP8Meta,
    *,
    native: bool = False,
    residual: "torch.Tensor | None" = None,
) -> "torch.Tensor":
    _validate_blockwise_fp8_layout(codes, scales, meta)
    if int(x_2d.shape[-1]) != meta.shape[1]:
        raise ValueError("blockwise FP8 activation width does not match the weight.")
    if x_2d.shape[0] == 0:
        return x_2d.new_empty((0, meta.shape[0]), dtype=torch.float32)
    padded_out, padded_in = _padded_shape(meta)
    block = BLOCKWISE_FP8_BLOCK_SIZE
    activation_codes, activation_scales = _quantize_activation_tiles(
        x_2d,
        padded_in=padded_in,
    )
    weight_codes = F.pad(
        codes.to(device=x_2d.device),
        (0, padded_in - meta.shape[1], 0, padded_out - meta.shape[0]),
    )
    accumulator = torch.zeros(
        (int(x_2d.shape[0]), padded_out),
        dtype=torch.float32,
        device=x_2d.device,
    )
    output_scales = scales.to(device=x_2d.device).repeat_interleave(block, dim=-2)
    unit_scale = torch.ones(1, device=x_2d.device, dtype=torch.float32) if native else None
    if residual is not None:
        accumulator.add_(F.pad(residual.float(), (0, padded_out - meta.shape[0])))
    for k_block in range(padded_in // block):
        if native:
            left = activation_codes[:, k_block].contiguous().view(torch.float8_e4m3fn)
            right = weight_codes[:, k_block * block : (k_block + 1) * block].contiguous()
            right = right.view(torch.float8_e4m3fn).transpose(0, 1)
            if residual is not None and k_block == padded_in // block - 1:
                # The last tile can accumulate directly into the adapter residual.
                recipe = F.ScalingType.RowWise
                try:
                    accumulator = F.scaled_addmm(
                        accumulator, left, right,
                        activation_scales[:, k_block, None].contiguous(), recipe,
                        output_scales[:, k_block][None, :].contiguous(), recipe,
                        use_fast_accum=False,
                    )
                except (RuntimeError, NotImplementedError) as exc:
                    message = str(exc).lower()
                    if not isinstance(exc, NotImplementedError) and not any(
                        term in message for term in (
                            "not supported", "unsupported", "not implemented", "no available kernel",
                        )
                    ):
                        raise
                    raise _ScaledAddmmUnsupported(str(exc)) from exc
                continue
            partial = torch._scaled_mm(
                left, right, scale_a=unit_scale, scale_b=unit_scale,
                out_dtype=torch.float32, use_fast_accum=False,
            )
            partial.mul_(activation_scales[:, k_block, None])
            accumulator.addcmul_(partial, output_scales[:, k_block][None, :])
            continue
        activation = (
            _decode_e4m3(activation_codes[:, k_block])
            * activation_scales[:, k_block].unsqueeze(-1)
        )
        weight = _decode_e4m3(
            weight_codes[:, k_block * block : (k_block + 1) * block]
        ) * output_scales[:, k_block].unsqueeze(-1)
        accumulator.addmm_(activation, weight.transpose(0, 1))
    return accumulator[:, : meta.shape[0]]


if torch is not None:

    class _BlockwiseFP8Linear(torch.autograd.Function):
        @staticmethod
        def forward(ctx, inputs, codes, scales, meta, native, dx_backend):
            leading = tuple(int(dim) for dim in inputs.shape[:-1])
            output = _blockwise_fp8_matmul_2d(
                inputs.reshape(-1, inputs.shape[-1]),
                codes,
                scales,
                meta,
                native=native,
            )
            ctx.save_for_backward(codes, scales)
            ctx.meta = meta
            ctx.input_dtype = inputs.dtype
            ctx.dx_backend = dx_backend
            return output.reshape(*leading, meta.shape[0]).to(dtype=inputs.dtype)

        @staticmethod
        def backward(ctx, grad_output):
            codes, scales = ctx.saved_tensors
            if ctx.dx_backend == "sm120_fp8_dx":
                from .sm120_fp8_dx import sm120_fp8_dx_blockwise

                grad_input = sm120_fp8_dx_blockwise(
                    grad_output, codes, scales, ctx.meta, native=True
                )
                return grad_input.to(dtype=ctx.input_dtype), None, None, None, None, None
            weight = dequantize_blockwise_fp8_weight(
                codes,
                scales,
                ctx.meta,
                dtype=torch.float32,
                device=grad_output.device,
            )
            grad_input = grad_output.float() @ weight
            return grad_input.to(dtype=ctx.input_dtype), None, None, None, None, None


    class _BlockwiseFP8LinearWithResidual(torch.autograd.Function):
        @staticmethod
        def forward(ctx, inputs, codes, scales, meta, residual, dx_backend):
            leading = tuple(int(dim) for dim in inputs.shape[:-1])
            ctx.save_for_backward(codes, scales)
            ctx.meta = meta
            ctx.input_dtype = inputs.dtype
            ctx.residual_dtype = residual.dtype
            ctx.dx_backend = dx_backend
            try:
                output = _blockwise_fp8_matmul_2d(
                    inputs.reshape(-1, inputs.shape[-1]), codes, scales, meta,
                    native=True, residual=residual.reshape(-1, meta.shape[0]),
                )
            except _ScaledAddmmUnsupported:
                # Some CUDA/library builds expose the symbol without this recipe.
                output = _blockwise_fp8_matmul_2d(
                    inputs.reshape(-1, inputs.shape[-1]), codes, scales, meta, native=True,
                )
                return (output.reshape(*leading, meta.shape[0]) + residual.float()).to(dtype=inputs.dtype)
            return output.reshape(*leading, meta.shape[0]).to(dtype=inputs.dtype)

        @staticmethod
        def backward(ctx, grad_output):
            codes, scales = ctx.saved_tensors
            if ctx.dx_backend == "sm120_fp8_dx":
                from .sm120_fp8_dx import sm120_fp8_dx_blockwise

                grad_input = sm120_fp8_dx_blockwise(
                    grad_output, codes, scales, ctx.meta, native=True
                )
                return grad_input.to(ctx.input_dtype), None, None, None, grad_output.to(ctx.residual_dtype), None
            weight = dequantize_blockwise_fp8_weight(
                codes, scales, ctx.meta, dtype=torch.float32, device=grad_output.device,
            )
            grad_input = grad_output.float() @ weight
            return grad_input.to(ctx.input_dtype), None, None, None, grad_output.to(ctx.residual_dtype), None


def blockwise_fp8_linear(
    inputs: "torch.Tensor",
    codes: "torch.Tensor",
    scales: "torch.Tensor",
    meta: BlockwiseFP8Meta,
    *,
    native: bool = False,
    dx_backend: str = "auto",
) -> "torch.Tensor":
    """W8A8 reference linear with a high-precision or opt-in SM120 FP8 Dgrad."""
    _require_torch()
    from mirai.core.moe.runtime.gemm import probe_backend

    if native:
        status = probe_backend("scaled_mm_fp8", device=inputs.device)
        if not status.available:
            raise RuntimeError(status.reason)
    dx_choice = str(dx_backend or "auto").strip().lower()
    if dx_choice == "sm120_fp8_dx":
        dx_status = probe_backend("sm120_fp8_dx", device=inputs.device)
        if not dx_status.available:
            raise RuntimeError(dx_status.reason)
    return _BlockwiseFP8Linear.apply(inputs, codes, scales, meta, native, dx_choice)


def blockwise_fp8_linear_with_residual(
    inputs, codes, scales, meta, residual, *, dx_backend: str = "auto"
):
    """Use native FP8 codes to accumulate a same-shape adapter residual."""
    if residual.shape != (*inputs.shape[:-1], meta.shape[0]):
        raise ValueError("FP8 residual shape must match the linear output.")
    dx_choice = str(dx_backend or "auto").strip().lower()
    if dx_choice == "sm120_fp8_dx":
        from mirai.core.moe.runtime.gemm import probe_backend

        dx_status = probe_backend("sm120_fp8_dx", device=inputs.device)
        if not dx_status.available:
            raise RuntimeError(dx_status.reason)
    return _BlockwiseFP8LinearWithResidual.apply(inputs, codes, scales, meta, residual, dx_choice)


def blockwise_fp8_batched_linear(
    inputs: "torch.Tensor",
    codes: "torch.Tensor",
    scales: "torch.Tensor",
    meta: BlockwiseFP8Meta,
    *,
    native: bool = False,
    dx_backend: str = "auto",
) -> "torch.Tensor":
    """Apply the reference linear to matching leading expert batches."""
    _require_torch()
    if inputs.ndim != 3 or codes.ndim != 3 or scales.ndim != 3:
        raise ValueError("batched blockwise FP8 expects [E,M,K] inputs and weights.")
    if not (inputs.shape[0] == codes.shape[0] == scales.shape[0]):
        raise ValueError("batched blockwise FP8 expert axes must match.")
    return torch.stack(
        [
            blockwise_fp8_linear(
                inputs[index], codes[index], scales[index], meta,
                native=native, dx_backend=dx_backend,
            )
            for index in range(int(inputs.shape[0]))
        ],
        dim=0,
    )
