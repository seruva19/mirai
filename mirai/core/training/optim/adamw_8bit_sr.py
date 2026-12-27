"""Closed-form 8-bit AdamW with Dual Stochastic Rounding.

Uses an analytical 7-decade dynamic codebook evaluated in 6 branchless
comparisons (zero shared-memory table lookups) for 8-bit first and second
moments, paired with a single Philox4x32-10 call yielding 3 independent
dithers: ``SR_STATE`` for 8-bit ``m`` and ``v`` and ``SR_WRITE`` for BF16
parameter updates.
"""

from __future__ import annotations

from contextlib import nullcontext
import hashlib
import math
import struct
from dataclasses import dataclass
from typing import Any, Iterable

import torch

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None
    tl = None


ADAMW_8BIT_SR_BLOCK_SIZE = 128
_GROUP_LIMIT = 256
_U32_MASK = (1 << 32) - 1
_INV_2_24 = 1.0 / float(1 << 24)


def routed_expert_decay(weight_decay: float, *, top_k: int, num_experts: int) -> float:
    """Scale decoupled weight decay by expected expert activation rate ``top_k / E``."""
    wd = float(weight_decay)
    if not math.isfinite(wd) or wd < 0.0:
        raise ValueError("weight_decay must be finite and non-negative.")
    if int(top_k) <= 0 or int(num_experts) <= 0 or int(top_k) > int(num_experts):
        raise ValueError("top_k and num_experts must satisfy 0 < top_k <= num_experts.")
    return wd * (float(top_k) / float(num_experts))


def _seed_name_key(seed: int, name: str) -> tuple[int, int]:
    digest = hashlib.sha256(f"{int(seed)}:{name}".encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "little"), int.from_bytes(digest[4:8], "little")


def _philox4_cpu(
    offset: torch.Tensor, step: int, key: tuple[int, int]
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """One Philox4x32-10 evaluation returning 3 independent 32-bit random words."""
    c0 = offset.to(torch.int64) & _U32_MASK
    c1 = (offset.to(torch.int64) >> 32) & _U32_MASK
    c2 = torch.full_like(c0, int(step) & _U32_MASK)
    c3 = torch.full_like(c0, (int(step) >> 32) & _U32_MASK)
    k0, k1 = int(key[0]) & _U32_MASK, int(key[1]) & _U32_MASK
    for _ in range(10):
        p0 = c0 * 0xD2511F53
        p1 = c2 * 0xCD9E8D57
        c0, c1, c2, c3 = (
            ((p1 >> 32) ^ c1 ^ k0) & _U32_MASK,
            p1 & _U32_MASK,
            ((p0 >> 32) ^ c3 ^ k1) & _U32_MASK,
            p0 & _U32_MASK,
        )
        k0 = (k0 + 0x9E3779B9) & _U32_MASK
        k1 = (k1 + 0xBB67AE85) & _U32_MASK
    return c0, c1, c2


def _stochastic_round_bf16_cpu(value: torch.Tensor, rand_u32: torch.Tensor) -> torch.Tensor:
    val = value.float().contiguous()
    bits = val.view(torch.int32)
    rand16 = (rand_u32 & 0xFFFF).to(torch.int32)
    rounded = ((bits + rand16) & -65536).view(torch.float32)
    return torch.where(torch.isfinite(val), rounded, val).to(torch.bfloat16)


def _decade_params_from_index_cpu(d: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Map decade index ``d in {0..6}`` (0 = [0.1,1], 6 = [0,1e-6]) to ``(lo, span)``."""
    lo = torch.where(
        d == 0,
        1e-1,
        torch.where(
            d == 1,
            1e-2,
            torch.where(
                d == 2,
                1e-3,
                torch.where(
                    d == 3,
                    1e-4,
                    torch.where(d == 4, 1e-5, torch.where(d == 5, 1e-6, 0.0)),
                ),
            ),
        ),
    )
    span = torch.where(
        d == 0,
        9e-1,
        torch.where(
            d == 1,
            9e-2,
            torch.where(
                d == 2,
                9e-3,
                torch.where(
                    d == 3,
                    9e-4,
                    torch.where(d == 4, 9e-5, torch.where(d == 5, 9e-6, 1e-6)),
                ),
            ),
        ),
    )
    return lo.to(torch.float32), span.to(torch.float32)


def encode_7decade_unsigned_sr(
    values: torch.Tensor, rand_u32: torch.Tensor
) -> torch.Tensor:
    """Closed-form 6-comparison unsigned 8-bit encoder with unbiased SR (``[0, 1] -> uint8``)."""
    u = values.float().clamp(0.0, 1.0)
    # Exactly 6 branchless comparisons locate the decade d in {0..6}.
    d = (
        (u < 1e-1).to(torch.int32)
        + (u < 1e-2).to(torch.int32)
        + (u < 1e-3).to(torch.int32)
        + (u < 1e-4).to(torch.int32)
        + (u < 1e-5).to(torch.int32)
        + (u < 1e-6).to(torch.int32)
    )
    lo, span = _decade_params_from_index_cpu(d)
    steps = torch.where(d == 0, 39.0, 36.0)
    base = (6 - d) * 36
    pos = ((u - lo) / span * steps).clamp(0.0, 39.0)
    idx = torch.floor(pos)
    frac = pos - idx
    u01 = ((rand_u32 >> 8) & 0xFFFFFF).to(torch.float32) * _INV_2_24
    inc = (u01 < frac).to(torch.int32)
    code = (base + idx.to(torch.int32) + inc).clamp(0, 255)
    return code.to(torch.uint8)


def decode_7decade_unsigned(codes: torch.Tensor) -> torch.Tensor:
    """Closed-form 0-LUT unsigned 8-bit decoder (``uint8 -> [0, 1]``)."""
    c = codes.to(torch.int32)
    rev = (c // 36).clamp(max=6)
    d = 6 - rev
    lo, span = _decade_params_from_index_cpu(d)
    steps = torch.where(rev == 6, 39.0, 36.0)
    base = rev * 36
    return lo + ((c - base).to(torch.float32) / steps) * span


def encode_7decade_signed_sr(
    values: torch.Tensor, rand_u32: torch.Tensor
) -> torch.Tensor:
    """Closed-form 6-comparison signed 8-bit encoder with unbiased SR (``[-1, 1] -> uint8``)."""
    v = values.float().clamp(-1.0, 1.0)
    neg = v < 0.0
    u = v.abs()
    d = (
        (u < 1e-1).to(torch.int32)
        + (u < 1e-2).to(torch.int32)
        + (u < 1e-3).to(torch.int32)
        + (u < 1e-4).to(torch.int32)
        + (u < 1e-5).to(torch.int32)
        + (u < 1e-6).to(torch.int32)
    )
    lo, span = _decade_params_from_index_cpu(d)
    steps = torch.where(d == 0, 19.0, 18.0)
    base = (6 - d) * 18
    pos = ((u - lo) / span * steps).clamp(0.0, 19.0)
    idx = torch.floor(pos)
    frac = pos - idx
    u01 = ((rand_u32 >> 8) & 0xFFFFFF).to(torch.float32) * _INV_2_24
    inc = (u01 < frac).to(torch.int32)
    mag = (base + idx.to(torch.int32) + inc).clamp(0, 127)
    sign_bit = torch.where(neg & (mag > 0), 128, 0)
    return (sign_bit | mag).to(torch.uint8)


def decode_7decade_signed(codes: torch.Tensor) -> torch.Tensor:
    """Closed-form 0-LUT signed 8-bit decoder (``uint8 -> [-1, 1]``)."""
    c = codes.to(torch.int32)
    neg = c >= 128
    mag = c & 127
    rev = (mag // 18).clamp(max=6)
    d = 6 - rev
    lo, span = _decade_params_from_index_cpu(d)
    steps = torch.where(rev == 6, 19.0, 18.0)
    base = rev * 18
    val = lo + ((mag - base).to(torch.float32) / steps) * span
    return torch.where(neg, -val, val)


if triton is not None:

    @triton.jit
    def _philox4_triton(offset, step, key0, key1):
        offset_u64 = offset.to(tl.uint64)
        c0 = offset_u64.to(tl.uint32)
        c1 = (offset_u64 >> 32).to(tl.uint32)
        zeros_i64 = tl.zeros_like(offset).to(tl.int64)
        step_u64 = (zeros_i64 + step).to(tl.uint64)
        c2 = step_u64.to(tl.uint32)
        c3 = (step_u64 >> 32).to(tl.uint32)
        k0 = (zeros_i64 + key0).to(tl.uint32)
        k1 = (zeros_i64 + key1).to(tl.uint32)
        mul0 = tl.full([], 0xD2511F53, tl.uint64)
        mul1 = tl.full([], 0xCD9E8D57, tl.uint64)
        bump0 = tl.full([], 0x9E3779B9, tl.uint32)
        bump1 = tl.full([], 0xBB67AE85, tl.uint32)
        for _ in range(10):
            p0 = c0.to(tl.uint64) * mul0
            p1 = c2.to(tl.uint64) * mul1
            c0, c1, c2, c3 = (
                ((p1 >> 32).to(tl.uint32) ^ c1 ^ k0),
                p1.to(tl.uint32),
                ((p0 >> 32).to(tl.uint32) ^ c3 ^ k1),
                p0.to(tl.uint32),
            )
            k0 = k0 + bump0
            k1 = k1 + bump1
        return c0, c1, c2

    @triton.jit
    def _stochastic_round_bf16_triton(value, rand_u32):
        bits = value.to(tl.int32, bitcast=True)
        rounded = ((bits + (rand_u32 & 65535).to(tl.int32)) & -65536).to(
            tl.float32, bitcast=True
        )
        rounded = tl.where((bits & 0x7F800000) == 0x7F800000, value, rounded)
        return rounded.to(tl.bfloat16)

    @triton.jit
    def _decade_lo_span_triton(d):
        lo = tl.where(
            d == 0,
            1e-1,
            tl.where(
                d == 1,
                1e-2,
                tl.where(
                    d == 2,
                    1e-3,
                    tl.where(
                        d == 3,
                        1e-4,
                        tl.where(d == 4, 1e-5, tl.where(d == 5, 1e-6, 0.0)),
                    ),
                ),
            ),
        )
        span = tl.where(
            d == 0,
            9e-1,
            tl.where(
                d == 1,
                9e-2,
                tl.where(
                    d == 2,
                    9e-3,
                    tl.where(
                        d == 3,
                        9e-4,
                        tl.where(d == 4, 9e-5, tl.where(d == 5, 9e-6, 1e-6)),
                    ),
                ),
            ),
        )
        return lo, span

    @triton.jit
    def _update_block(
        block_id,
        p_ptr,
        g_ptr,
        m_codes_ptr,
        m_absmax_ptr,
        v_codes_ptr,
        v_absmax_ptr,
        numel,
        step,
        key0,
        key1,
        lr,
        weight_decay,
        beta1,
        beta2,
        eps,
        bc1,
        bc2,
        BLOCK_SIZE: tl.constexpr,
        IS_BF16: tl.constexpr,
    ):
        offsets = block_id * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offsets < numel

        p = tl.load(p_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
        g = tl.load(g_ptr + offsets, mask=mask, other=0.0).to(tl.float32)

        # Decode 8-bit signed m (0 SMEM, closed-form ALU).
        mc = tl.load(m_codes_ptr + offsets, mask=mask, other=0).to(tl.int32)
        m_scale = tl.load(m_absmax_ptr + block_id).to(tl.float32)
        m_neg = mc >= 128
        m_mag = mc & 127
        m_rev = tl.minimum(m_mag // 18, 6)
        m_lo, m_span = _decade_lo_span_triton(6 - m_rev)
        m_steps = tl.where(m_rev == 6, 19.0, 18.0)
        m_val = m_lo + ((m_mag - m_rev * 18).to(tl.float32) / m_steps) * m_span
        m = tl.where(m_neg, -m_val, m_val) * m_scale

        # Decode 8-bit unsigned v (0 SMEM, closed-form ALU).
        vc = tl.load(v_codes_ptr + offsets, mask=mask, other=0).to(tl.int32)
        v_scale = tl.load(v_absmax_ptr + block_id).to(tl.float32)
        v_rev = tl.minimum(vc // 36, 6)
        v_lo, v_span = _decade_lo_span_triton(6 - v_rev)
        v_steps = tl.where(v_rev == 6, 39.0, 36.0)
        v = (v_lo + ((vc - v_rev * 36).to(tl.float32) / v_steps) * v_span) * v_scale

        # AdamW FP32 moment & parameter update.
        m_new = m * beta1 + g * (1.0 - beta1)
        v_new = v * beta2 + g * g * (1.0 - beta2)
        p_new = p * (1.0 - lr * weight_decay) - (lr / bc1) * m_new / (
            tl.sqrt(v_new / bc2) + eps
        )

        # 1 Philox4x32-10 call -> 3 independent dithers (SR_WRITE, SR_STATE_m, SR_STATE_v).
        r_w, r_m, r_v = _philox4_triton(offsets, step, key0, key1)

        # Quantize signed m_new with 6 comparisons + SR_STATE.
        m_abs = tl.where(mask, tl.abs(m_new), 0.0)
        new_m_scale = tl.max(m_abs, axis=0)
        m_norm = tl.where(new_m_scale > 0.0, m_abs / tl.maximum(new_m_scale, 1e-30), 0.0)
        m_norm = tl.minimum(tl.maximum(m_norm, 0.0), 1.0)
        dm = (
            (m_norm < 1e-1).to(tl.int32)
            + (m_norm < 1e-2).to(tl.int32)
            + (m_norm < 1e-3).to(tl.int32)
            + (m_norm < 1e-4).to(tl.int32)
            + (m_norm < 1e-5).to(tl.int32)
            + (m_norm < 1e-6).to(tl.int32)
        )
        m_elo, m_espan = _decade_lo_span_triton(dm)
        m_esteps = tl.where(dm == 0, 19.0, 18.0)
        m_ebase = (6 - dm) * 18
        m_pos = tl.minimum(tl.maximum((m_norm - m_elo) / m_espan * m_esteps, 0.0), 19.0)
        m_idx = tl.floor(m_pos)
        m_u01 = ((r_m >> 8) & 0xFFFFFF).to(tl.float32) * (1.0 / 16777216.0)
        m_qmag = tl.minimum(
            tl.maximum(m_ebase + m_idx.to(tl.int32) + (m_u01 < (m_pos - m_idx)).to(tl.int32), 0),
            127,
        )
        m_qcode = tl.where((m_new < 0.0) & (m_qmag > 0), 128 | m_qmag, m_qmag).to(tl.uint8)

        # Quantize unsigned v_new with 6 comparisons + SR_STATE.
        v_safe = tl.where(mask, tl.maximum(v_new, 0.0), 0.0)
        new_v_scale = tl.max(v_safe, axis=0)
        v_norm = tl.where(new_v_scale > 0.0, v_safe / tl.maximum(new_v_scale, 1e-30), 0.0)
        v_norm = tl.minimum(tl.maximum(v_norm, 0.0), 1.0)
        dv = (
            (v_norm < 1e-1).to(tl.int32)
            + (v_norm < 1e-2).to(tl.int32)
            + (v_norm < 1e-3).to(tl.int32)
            + (v_norm < 1e-4).to(tl.int32)
            + (v_norm < 1e-5).to(tl.int32)
            + (v_norm < 1e-6).to(tl.int32)
        )
        v_elo, v_espan = _decade_lo_span_triton(dv)
        v_esteps = tl.where(dv == 0, 39.0, 36.0)
        v_ebase = (6 - dv) * 36
        v_pos = tl.minimum(tl.maximum((v_norm - v_elo) / v_espan * v_esteps, 0.0), 39.0)
        v_idx = tl.floor(v_pos)
        v_u01 = ((r_v >> 8) & 0xFFFFFF).to(tl.float32) * (1.0 / 16777216.0)
        v_qcode = tl.minimum(
            tl.maximum(v_ebase + v_idx.to(tl.int32) + (v_u01 < (v_pos - v_idx)).to(tl.int32), 0),
            255,
        ).to(tl.uint8)

        tl.store(m_codes_ptr + offsets, m_qcode, mask=mask)
        tl.store(v_codes_ptr + offsets, v_qcode, mask=mask)
        tl.store(m_absmax_ptr + block_id, new_m_scale)
        tl.store(v_absmax_ptr + block_id, new_v_scale)
        if IS_BF16:
            tl.store(p_ptr + offsets, _stochastic_round_bf16_triton(p_new, r_w), mask=mask)
        else:
            tl.store(p_ptr + offsets, p_new.to(p_ptr.dtype.element_ty), mask=mask)


    @triton.jit
    def _adamw_8bit_sr_kernel(
        p, g, mc, ms, vc, vs, numel, step, key0, key1, lr, wd, beta1, beta2,
        eps, bc1, bc2, BLOCK_SIZE: tl.constexpr, IS_BF16: tl.constexpr,
    ):
        _update_block(
            tl.program_id(0), p, g, mc, ms, vc, vs, numel, step, key0, key1,
            lr, wd, beta1, beta2, eps, bc1, bc2, BLOCK_SIZE, IS_BF16,
        )

    @triton.jit
    def _grouped_adamw_8bit_sr_kernel(
        table, count, lr, wd, beta1, beta2, eps,
        WIDTH: tl.constexpr, BLOCK_SIZE: tl.constexpr, IS_BF16: tl.constexpr,
    ):
        program = tl.program_id(0)
        low = 0
        high = count - 1
        # Find the last tensor whose first block is at or before this program.
        for _ in range(8):
            middle = (low + high + 1) // 2
            start = tl.load(table + middle * WIDTH + 7)
            low = tl.where(start <= program, middle, low)
            high = tl.where(start <= program, high, middle - 1)
        row = table + low * WIDTH
        block_id = program - tl.load(row + 7)
        if IS_BF16:
            p = tl.load(row).to(tl.pointer_type(tl.bfloat16))
            g = tl.load(row + 1).to(tl.pointer_type(tl.bfloat16))
        else:
            p = tl.load(row).to(tl.pointer_type(tl.float32))
            g = tl.load(row + 1).to(tl.pointer_type(tl.float32))
        mc = tl.load(row + 2).to(tl.pointer_type(tl.uint8))
        ms = tl.load(row + 3).to(tl.pointer_type(tl.float32))
        vc = tl.load(row + 4).to(tl.pointer_type(tl.uint8))
        vs = tl.load(row + 5).to(tl.pointer_type(tl.float32))
        numel = tl.load(row + 6)
        step = tl.load(row + 8)
        key0 = tl.load(row + 9)
        key1 = tl.load(row + 10)
        bc1 = tl.load(row + 11).to(tl.int32).to(tl.float32, bitcast=True)
        bc2 = tl.load(row + 12).to(tl.int32).to(tl.float32, bitcast=True)
        _update_block(
            block_id, p, g, mc, ms, vc, vs, numel, step, key0, key1,
            lr, wd, beta1, beta2, eps, bc1, bc2, BLOCK_SIZE, IS_BF16,
        )


@dataclass(frozen=True)
class _Update:
    param: torch.Tensor
    grad: torch.Tensor
    state: dict[str, Any]
    key: tuple[int, int]
    bc1: float
    bc2: float

    def tensors(self) -> tuple[torch.Tensor, ...]:
        return (self.param, self.grad, self.state["m_codes"], self.state["m_absmax"],
                self.state["v_codes"], self.state["v_absmax"])


def _launch_updates(
    updates: list[_Update], block_size: int, lr: float, wd: float,
    beta1: float, beta2: float, eps: float,
) -> None:
    first = updates[0]
    device = first.param.device
    bf16 = first.param.dtype == torch.bfloat16
    if len(updates) == 1:
        n = first.param.numel()
        _adamw_8bit_sr_kernel[((n + block_size - 1) // block_size,)](
            *first.tensors(), n, first.state["step"], *first.key, lr, wd,
            beta1, beta2, eps, first.bc1, first.bc2, BLOCK_SIZE=block_size, IS_BF16=bf16,
        )
        torch.autograd.graph.increment_version(first.param)
        return

    stream = torch.cuda.current_stream(device) if device.type == "cuda" else None
    for start in range(0, len(updates), _GROUP_LIMIT):
        batch = updates[start:start + _GROUP_LIMIT]
        rows = []
        programs = 0
        for item in batch:
            tensors = item.tensors()
            if stream is not None:
                for tensor in tensors:
                    tensor.record_stream(stream)
            # Missing gradients can leave tensors in the same group at different steps.
            corrections = struct.unpack("ii", struct.pack("ff", item.bc1, item.bc2))
            n = item.param.numel()
            rows.append([*(t.data_ptr() for t in tensors), n, programs,
                         item.state["step"], *item.key, *corrections])
            programs += (n + block_size - 1) // block_size
        host = torch.tensor(rows, device="cpu", dtype=torch.int64, pin_memory=stream is not None)
        table = host.to(device=device, non_blocking=True)
        _grouped_adamw_8bit_sr_kernel[(programs,)](
            table, len(batch), lr, wd, beta1, beta2, eps,
            WIDTH=len(rows[0]), BLOCK_SIZE=block_size, IS_BF16=bf16,
        )
        torch.autograd.graph.increment_version([item.param for item in batch])


_ResumeGroups = tuple[int, list[tuple[int, ...]]]


class AdamW8BitSR(torch.optim.Optimizer):
    """8-bit AdamW with closed-form 7-decade codebook and dual Philox stochastic rounding."""

    def __init__(
        self,
        params: Iterable[Any],
        *,
        named_params: Iterable[tuple[str, Any]] | None = None,
        lr: float = 1e-3,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.0,
        seed: int = 0,
        block_size: int = ADAMW_8BIT_SR_BLOCK_SIZE,
        use_triton: bool = True,
    ) -> None:
        if not math.isfinite(lr) or lr < 0.0 or not math.isfinite(eps) or eps < 0.0:
            raise ValueError("Invalid AdamW8BitSR learning rate or epsilon.")
        if not all(math.isfinite(b) and 0.0 <= b < 1.0 for b in betas):
            raise ValueError("AdamW8BitSR betas must be finite and in [0, 1).")
        if not math.isfinite(weight_decay) or weight_decay < 0.0:
            raise ValueError("AdamW8BitSR weight_decay must be finite and non-negative.")
        if int(block_size) <= 0 or (int(block_size) & (int(block_size) - 1)) != 0:
            raise ValueError("AdamW8BitSR block_size must be a positive power of two.")
        super().__init__(params, dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay))
        self.seed = int(seed)
        self._resume_groups: _ResumeGroups | None = None
        self._philox_keys: dict[int, tuple[int, int]] = {}
        self.block_size = int(block_size)
        self.use_triton = bool(use_triton)

        params_flat = [p for group in self.param_groups for p in group["params"]]
        if any(p.dtype not in (torch.bfloat16, torch.float32) for p in params_flat):
            raise ValueError("AdamW8BitSR supports bfloat16 and float32 parameters.")
        if named_params is not None:
            named = list(named_params)
            if len(named) != len(params_flat) or {id(p) for _, p in named} != {id(p) for p in params_flat}:
                raise ValueError("AdamW8BitSR named_params must match optimizer parameters.")
            self._names = {id(p): str(name) for name, p in named}
        else:
            self._names = {id(p): f"param_{idx}" for idx, p in enumerate(params_flat)}

    def _ensure_state(self, param: torch.nn.Parameter) -> dict[str, Any]:
        state = self.state[param]
        if not state:
            numel = int(param.numel())
            blocks = max(1, math.ceil(numel / self.block_size))
            state["step"] = 0
            state["m_codes"] = torch.zeros(numel, dtype=torch.uint8, device=param.device)
            state["m_absmax"] = torch.zeros(blocks, dtype=torch.float32, device=param.device)
            state["v_codes"] = torch.zeros(numel, dtype=torch.uint8, device=param.device)
            state["v_absmax"] = torch.zeros(blocks, dtype=torch.float32, device=param.device)
        return state

    def state_dict(self) -> dict[str, Any]:
        payload = super().state_dict()
        payload["mirai_adamw_8bit_sr"] = {
            "version": 1,
            "seed": self.seed,
            "block_size": self.block_size,
            "names": [[self._names[id(p)] for p in g["params"]] for g in self.param_groups],
        }
        return payload

    def _restore_groups(
        self, names: Any, groups: Any, expected: list[list[str]],
    ) -> tuple[list[dict[str, Any]], _ResumeGroups | None]:
        if not isinstance(names, list) or not isinstance(groups, list) or len(names) != len(groups):
            raise ValueError("AdamW8BitSR invalid saved group layout.")
        by_name = {}
        ids = set()
        for index, (labels, group) in enumerate(zip(names, groups, strict=True)):
            params = group.get("params") if isinstance(group, dict) else None
            if not isinstance(labels, list) or not isinstance(params, list) or len(labels) != len(params):
                raise ValueError("AdamW8BitSR invalid saved parameter layout.")
            for name, pid in zip(labels, params, strict=True):
                if not isinstance(name, str) or name in by_name or type(pid) is not int or pid in ids:
                    raise ValueError("AdamW8BitSR invalid or duplicate parameter name or ID.")
                by_name[name] = (index, pid)
                ids.add(pid)
        flat = [name for labels in expected for name in labels]
        if len(flat) != len(by_name) or set(flat) != by_name.keys():
            raise ValueError("AdamW8BitSR state_dict metadata does not match optimizer layout.")
        if names == expected:
            return groups, None

        restored = []
        sources = []
        for labels, current in zip(expected, self.param_groups, strict=True):
            indices = tuple(dict.fromkeys(by_name[name][0] for name in labels))
            if not indices:
                raise ValueError("AdamW8BitSR cannot remap an empty parameter group.")
            sources.append(indices)
            options = [{k: v for k, v in groups[i].items()
                        if k not in {"params", "param_names", "weight_decay"}} for i in indices]
            if any(option != options[0] for option in options[1:]):
                raise ValueError("AdamW8BitSR cannot merge conflicting parameter group settings.")
            # PyTorch binds saved state IDs to current parameters in group order.
            group = {**current, **options[0], "params": [by_name[name][1] for name in labels]}
            if any("param_names" in groups[i] for i in indices):
                group["param_names"] = labels
            restored.append(group)
        return restored, (len(groups), sources)

    def remap_scheduler_state(self, state: dict[str, Any]) -> dict[str, Any]:
        if self._resume_groups is None:
            return state
        count, sources = self._resume_groups
        result = dict(state)
        for key in ("base_lrs", "_last_lr", "lr_lambdas", "min_lrs", "max_lrs",
                    "base_momentums", "max_momentums"):
            if key not in state:
                continue
            values = state[key]
            if not isinstance(values, (list, tuple)) or len(values) != count:
                raise ValueError(f"AdamW8BitSR scheduler {key} does not match saved groups.")
            if any(values[i] != values[group[0]] for group in sources for i in group[1:]):
                raise ValueError(f"AdamW8BitSR cannot merge conflicting scheduler {key}.")
            result[key] = [values[group[0]] for group in sources]
        return result

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        payload = dict(state_dict)
        meta = payload.pop("mirai_adamw_8bit_sr", None)
        expected_names = [[self._names[id(p)] for p in g["params"]] for g in self.param_groups]
        if (
            not isinstance(meta, dict)
            or meta.get("version") != 1
            or int(meta.get("block_size", -1)) != self.block_size
        ):
            raise ValueError("AdamW8BitSR state_dict metadata does not match optimizer layout.")
        raw_state = state_dict.get("state", {})
        raw_groups, resume_groups = self._restore_groups(
            meta.get("names"), payload.get("param_groups"), expected_names,
        )
        payload["param_groups"] = raw_groups
        raw_by_param: dict[int, dict[str, Any]] = {}
        if isinstance(raw_state, dict):
            for g_local, g_saved in zip(self.param_groups, raw_groups, strict=True):
                for p, pid in zip(g_local["params"], g_saved["params"], strict=True):
                    st_raw = raw_state.get(pid)
                    if isinstance(st_raw, dict):
                        numel = int(p.numel())
                        expected_blocks = math.ceil(numel / self.block_size) if numel > 0 else 0
                        m_codes = st_raw.get("m_codes")
                        v_codes = st_raw.get("v_codes")
                        m_absmax = st_raw.get("m_absmax")
                        v_absmax = st_raw.get("v_absmax")
                        if (
                            not isinstance(m_codes, torch.Tensor)
                            or not isinstance(v_codes, torch.Tensor)
                            or not isinstance(m_absmax, torch.Tensor)
                            or not isinstance(v_absmax, torch.Tensor)
                            or m_codes.ndim != 1
                            or v_codes.ndim != 1
                            or m_absmax.ndim != 1
                            or v_absmax.ndim != 1
                            or int(m_codes.numel()) != numel
                            or int(v_codes.numel()) != numel
                            or int(m_absmax.numel()) != expected_blocks
                            or int(v_absmax.numel()) != expected_blocks
                        ):
                            raise ValueError(
                                "AdamW8BitSR state_dict moment shapes do not match parameter size."
                            )
                        raw_by_param[id(p)] = st_raw
        self.seed = int(meta.get("seed", self.seed))
        self._philox_keys.clear()
        super().load_state_dict(payload)
        self._resume_groups = resume_groups
        for group in self.param_groups:
            for p in group["params"]:
                st = self.state.get(p)
                if not st:
                    continue
                src = raw_by_param.get(id(p), st)
                st["step"] = int(src["step"])
                st["m_codes"] = src["m_codes"].to(device=p.device, dtype=torch.uint8).contiguous().clone()
                st["v_codes"] = src["v_codes"].to(device=p.device, dtype=torch.uint8).contiguous().clone()
                st["m_absmax"] = src["m_absmax"].to(device=p.device, dtype=torch.float32).contiguous().clone()
                st["v_absmax"] = src["v_absmax"].to(device=p.device, dtype=torch.float32).contiguous().clone()

    @torch.no_grad()
    def step(self, closure=None):  # type: ignore[override]
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = float(group["lr"])
            beta1, beta2 = float(group["betas"][0]), float(group["betas"][1])
            eps = float(group["eps"])
            wd = float(group["weight_decay"])
            pending: dict[tuple[torch.device, torch.dtype], list[_Update]] = {}
            for param in group["params"]:
                grad = param.grad
                if grad is None:
                    continue
                if grad.is_sparse:
                    raise RuntimeError("AdamW8BitSR does not support sparse gradients.")
                numel = int(param.numel())
                if numel == 0:
                    continue
                state = self._ensure_state(param)
                step_num = int(state["step"]) + 1
                state["step"] = step_num
                bc1 = 1.0 - (beta1 ** step_num)
                bc2 = 1.0 - (beta2 ** step_num)
                pid = id(param)
                if pid not in self._philox_keys:
                    self._philox_keys[pid] = _seed_name_key(self.seed, self._names[pid])
                key0, key1 = self._philox_keys[pid]

                g_view = grad.contiguous().view(-1)
                m_codes = state["m_codes"]
                m_absmax = state["m_absmax"]
                v_codes = state["v_codes"]
                v_absmax = state["v_absmax"]

                if (
                    self.use_triton
                    and triton is not None
                    and param.is_cuda
                    and param.is_contiguous()
                ):
                    pending.setdefault((param.device, param.dtype), []).append(
                        _Update(param, g_view, state, (key0, key1), bc1, bc2)
                    )
                    continue

                p_view = param.view(-1) if param.is_contiguous() else param.contiguous().view(-1)

                # Exact CPU / eager reference using the same closed-form 7-decade codebook + Philox4x32-10.
                blocks = math.ceil(numel / self.block_size)
                pad = blocks * self.block_size - numel
                offsets = torch.arange(numel, device=param.device, dtype=torch.int64)
                r_w, r_m, r_v = _philox4_cpu(offsets, step_num, (key0, key1))

                def _expand_scales(scales: torch.Tensor, length: int = numel) -> torch.Tensor:
                    expanded = scales.repeat_interleave(self.block_size)
                    return expanded[:length]

                m_f = decode_7decade_signed(m_codes) * _expand_scales(m_absmax)
                v_f = decode_7decade_unsigned(v_codes) * _expand_scales(v_absmax)
                g_f = g_view.float()
                p_f = p_view.float()

                m_new = m_f * beta1 + g_f * (1.0 - beta1)
                v_new = v_f * beta2 + (g_f * g_f) * (1.0 - beta2)
                p_new = p_f * (1.0 - lr * wd) - (lr / bc1) * m_new / (
                    torch.sqrt(v_new / bc2) + eps
                )

                m_padded = torch.nn.functional.pad(m_new.abs(), (0, pad)) if pad else m_new.abs()
                v_padded = (
                    torch.nn.functional.pad(v_new.clamp_min(0.0), (0, pad))
                    if pad
                    else v_new.clamp_min(0.0)
                )
                new_m_absmax = m_padded.view(blocks, self.block_size).amax(dim=1)
                new_v_absmax = v_padded.view(blocks, self.block_size).amax(dim=1)
                m_absmax.copy_(new_m_absmax)
                v_absmax.copy_(new_v_absmax)

                m_denom = _expand_scales(new_m_absmax).clamp_min(1e-30)
                v_denom = _expand_scales(new_v_absmax).clamp_min(1e-30)
                m_norm = torch.where(_expand_scales(new_m_absmax) > 0.0, m_new / m_denom, 0.0)
                v_norm = torch.where(_expand_scales(new_v_absmax) > 0.0, v_new.clamp_min(0.0) / v_denom, 0.0)

                m_codes.copy_(encode_7decade_signed_sr(m_norm, r_m))
                v_codes.copy_(encode_7decade_unsigned_sr(v_norm, r_v))
                if param.dtype == torch.bfloat16:
                    updated = _stochastic_round_bf16_cpu(p_new, r_w)
                else:
                    updated = p_new.to(param.dtype)
                if param.is_contiguous():
                    p_view.copy_(updated)
                else:
                    param.copy_(updated.view(param.shape))

            for (device, _), updates in pending.items():
                with torch.cuda.device(device) if device.type == "cuda" else nullcontext():
                    _launch_updates(updates, self.block_size, lr, wd, beta1, beta2, eps)

        return loss


__all__ = [
    "ADAMW_8BIT_SR_BLOCK_SIZE",
    "AdamW8BitSR",
    "decode_7decade_signed",
    "decode_7decade_unsigned",
    "encode_7decade_signed_sr",
    "encode_7decade_unsigned_sr",
    "routed_expert_decay",
]
