"""Bounded Triton packing for MXFP4 PNQ probability blocks.

Scale exponents remain owned by the PyTorch attention path so the existing
``log2``/``ceil`` transition semantics are preserved. Each Triton program
consumes one 32-value block and writes its 16 packed bytes and decoded values.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _mxfp4_pnq_code_and_decode(values, scale):
    magnitude = tl.minimum(tl.div_rn(tl.abs(values), scale), 6.0)
    code = (
        (magnitude > 0.25).to(tl.int32)
        + (magnitude > 0.75).to(tl.int32)
        + (magnitude > 1.25).to(tl.int32)
        + (magnitude > 1.75).to(tl.int32)
        + (magnitude > 2.5).to(tl.int32)
        + (magnitude > 3.5).to(tl.int32)
        + (magnitude > 5.0).to(tl.int32)
    )
    # Ties use nearest-even codes. At every threshold the lower code is the
    # initial choice; only odd lower codes advance to the even upper code.
    tie_up = (magnitude == 0.75) | (magnitude == 1.75) | (magnitude == 3.5)
    code += tie_up.to(tl.int32)
    level = tl.where(
        code == 0, 0.0,
        tl.where(
            code == 1, 0.5,
            tl.where(
                code == 2, 1.0,
                tl.where(
                    code == 3, 1.5,
                    tl.where(code == 4, 2.0,
                             tl.where(code == 5, 3.0,
                                      tl.where(code == 6, 4.0, 6.0))),
                ),
            ),
        ),
    )
    return code, level * scale


@triton.jit
def _pack_mxfp4_pnq_kernel(
    Probabilities,
    Scales,
    Packed,
    Decoded,
    COLUMNS: tl.constexpr,
    GROUPS: tl.constexpr,
    PADDED_COLUMNS: tl.constexpr,
):
    # Use 64-bit offsets so bounded larger callers cannot overflow address math.
    block = tl.program_id(0).to(tl.int64)
    row = block // GROUPS
    group = block % GROUPS
    pairs = tl.arange(0, 16)
    column0 = group * 32 + pairs * 2
    column1 = column0 + 1
    valid0 = column0 < COLUMNS
    valid1 = column1 < COLUMNS
    scale = tl.load(Scales + block)
    value0 = tl.load(
        Probabilities + row * COLUMNS + column0, mask=valid0, other=0.0,
    )
    value1 = tl.load(
        Probabilities + row * COLUMNS + column1, mask=valid1, other=0.0,
    )
    code0, decoded0 = _mxfp4_pnq_code_and_decode(value0, scale)
    code1, decoded1 = _mxfp4_pnq_code_and_decode(value1, scale)
    packed = code0 | (code1 << 4)
    tl.store(Packed + block * 16 + pairs, packed.to(tl.uint8))
    tl.store(Decoded + row * PADDED_COLUMNS + column0, decoded0)
    tl.store(Decoded + row * PADDED_COLUMNS + column1, decoded1)


def pack_mxfp4_pnq(
    probabilities: torch.Tensor,
    scales: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pack nonnegative FP32 probabilities with owner-computed MXFP4 scales.

    ``probabilities`` is a contiguous ``[rows, columns]`` CUDA tensor. The
    owner supplies positive finite FP32 ``scales`` with shape
    ``[rows, ceil(columns / 32)]`` after applying the reference PyTorch scale
    operation. Existing E8M0 scale-code bytes stay with the owner. The result
    is ``(packed_codes, decoded)`` where codes have shape
    ``[rows * groups, 16]`` and decoded values have shape
    ``[rows, groups * 32]``. An unpadded input's tail is quantized as zero.
    """
    if not isinstance(probabilities, torch.Tensor) or not isinstance(scales, torch.Tensor):
        raise TypeError("MXFP4 PNQ packing requires tensor inputs")
    if probabilities.ndim != 2 or probabilities.shape[0] < 1 or probabilities.shape[1] < 1:
        raise ValueError("MXFP4 PNQ probabilities must have nonempty [rows, columns] shape")
    rows, columns = (int(probabilities.shape[0]), int(probabilities.shape[1]))
    groups = (columns + 31) // 32
    padded_columns = groups * 32
    if probabilities.dtype != torch.float32 or not probabilities.is_contiguous():
        raise ValueError("MXFP4 PNQ probabilities must be contiguous FP32")
    if probabilities.device.type != "cuda":
        raise RuntimeError("MXFP4 PNQ Triton packing requires CUDA")
    if (scales.shape != (rows, groups) or scales.dtype != torch.float32
            or scales.device != probabilities.device or not scales.is_contiguous()):
        raise ValueError("MXFP4 PNQ scales must be contiguous FP32 [rows, groups] on the input device")
    capability = torch.cuda.get_device_capability(probabilities.device)
    if capability[0] != 12:
        raise RuntimeError("MXFP4 PNQ Triton packing requires an SM12x CUDA device")

    packed = torch.empty((rows * groups, 16), device=probabilities.device, dtype=torch.uint8)
    decoded = torch.empty(
        (rows, padded_columns), device=probabilities.device, dtype=torch.float32,
    )
    _pack_mxfp4_pnq_kernel[(rows * groups,)](
        probabilities,
        scales,
        packed,
        decoded,
        columns,
        groups,
        padded_columns,
        num_warps=1,
        enable_fp_fusion=False,
    )
    return packed, decoded
