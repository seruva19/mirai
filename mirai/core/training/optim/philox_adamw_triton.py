"""Grouped CUDA implementation for the opt-in BF16 optimizer."""

from __future__ import annotations

import struct

import torch

try:
    import triton
    import triton.language as tl
except ModuleNotFoundError as exc:
    raise RuntimeError("adamw_bf16_sr on CUDA requires Triton.") from exc

from mirai.core.training.optim.philox_adamw import _name_key

_WIDTH = 15
_BLOCK = 1024
_LIMIT = 256


@triton.jit
def _philox(offset, step, key0, key1):
    c0 = offset.to(tl.uint32)
    c1 = (offset.to(tl.uint64) >> 32).to(tl.uint32)
    zeros = tl.zeros_like(c0)
    c2 = zeros + step.to(tl.uint32)
    c3 = zeros + (step.to(tl.uint64) >> 32).to(tl.uint32)
    k0 = key0.to(tl.uint32)
    k1 = key1.to(tl.uint32)
    for _ in range(10):
        p0 = c0.to(tl.uint64) * 0xD2511F53
        p1 = c2.to(tl.uint64) * 0xCD9E8D57
        c0, c1, c2, c3 = (
            ((p1 >> 32).to(tl.uint32) ^ c1 ^ k0),
            p1.to(tl.uint32),
            ((p0 >> 32).to(tl.uint32) ^ c3 ^ k1),
            p0.to(tl.uint32),
        )
        k0 = k0 + 0x9E3779B9
        k1 = k1 + 0xBB67AE85
    return c0, c1


@triton.jit
def _stochastic_round(value, random_bits):
    bits = value.to(tl.int32, bitcast=True)
    rounded = ((bits + (random_bits & 65535).to(tl.int32)) & -65536).to(tl.float32, bitcast=True)
    rounded = tl.where((bits & 0x7F800000) == 0x7F800000, value, rounded)
    return rounded.to(tl.bfloat16)


@triton.jit
def _grouped_update(
    table, scale, skip, count: tl.constexpr, WIDTH: tl.constexpr, BLOCK: tl.constexpr
):
    program = tl.program_id(0)
    low = 0
    high = count - 1
    for _ in range(8):
        middle = (low + high + 1) // 2
        start = tl.load(table + middle * WIDTH + 7)
        low = tl.where(start <= program, middle, low)
        high = tl.where(start <= program, high, middle - 1)
    row = table + low * WIDTH
    start = tl.load(row + 7)
    step_ptr = tl.load(row + 4).to(tl.pointer_type(tl.int64))
    next_step_ptr = tl.load(row + 5).to(tl.pointer_type(tl.int64))
    skipped = tl.load(skip) != 0
    step = tl.load(step_ptr) + tl.where(skipped, 0, 1)
    if program == start:
        tl.store(next_step_ptr, step)
    if not skipped:
        n = tl.load(row + 6)
        offsets = (program - start) * BLOCK + tl.arange(0, BLOCK)
        mask = offsets < n
        p = tl.load(row + 0).to(tl.pointer_type(tl.bfloat16))
        g = tl.load(row + 1).to(tl.pointer_type(tl.bfloat16))
        m = tl.load(row + 2).to(tl.pointer_type(tl.bfloat16))
        v = tl.load(row + 3).to(tl.pointer_type(tl.bfloat16))
        key0 = tl.load(row + 8)
        key1 = tl.load(row + 9)
        lr = tl.load(row + 10).to(tl.int32).to(tl.float32, bitcast=True)
        decay = tl.load(row + 11).to(tl.int32).to(tl.float32, bitcast=True)
        beta1 = tl.load(row + 12).to(tl.int32).to(tl.float32, bitcast=True)
        beta2 = tl.load(row + 13).to(tl.int32).to(tl.float32, bitcast=True)
        eps = tl.load(row + 14).to(tl.int32).to(tl.float32, bitcast=True)
        gradient = tl.load(g + offsets, mask=mask, other=0).to(tl.float32) * tl.load(scale).to(
            tl.float32
        )
        first = tl.load(m + offsets, mask=mask, other=0).to(tl.float32) * beta1 + gradient * (
            1.0 - beta1
        )
        second = tl.load(v + offsets, mask=mask, other=0).to(
            tl.float32
        ) * beta2 + gradient * gradient * (1.0 - beta2)
        old = tl.load(p + offsets, mask=mask, other=0).to(tl.float32)
        correction1 = 1.0 - tl.exp(tl.log(beta1) * step.to(tl.float32))
        correction2 = 1.0 - tl.exp(tl.log(beta2) * step.to(tl.float32))
        updated = old * (1.0 - lr * decay) - lr / correction1 * first / (
            tl.sqrt(second / correction2) + eps
        )
        weight_random, variance_random = _philox(offsets, step, key0, key1)
        tl.store(m + offsets, first.to(tl.bfloat16), mask=mask)
        tl.store(v + offsets, _stochastic_round(second, variance_random), mask=mask)
        tl.store(p + offsets, _stochastic_round(updated, weight_random), mask=mask)


def _float_bits(value: float) -> int:
    return struct.unpack("<i", struct.pack("<f", float(value)))[0]


def grouped_step(optimizer, items, scale, skip) -> None:
    devices = {param.device for param, _, _ in items}
    if len(devices) != 1:
        raise ValueError("Philox AdamW grouped update requires one CUDA device.")
    device = next(iter(devices))
    scale = scale if scale is not None else torch.ones((), dtype=torch.float32, device=device)
    skip = skip if skip is not None else torch.zeros((), dtype=torch.bool, device=device)
    for start in range(0, len(items), _LIMIT):
        batch = items[start : start + _LIMIT]
        rows = []
        programs = 0
        for param, grad, group in batch:
            state = optimizer.state[param]
            key0, key1 = _name_key(optimizer._names[id(param)])
            rows.append(
                [
                    param.data_ptr(),
                    grad.data_ptr(),
                    state["exp_avg"].data_ptr(),
                    state["exp_avg_sq"].data_ptr(),
                    state["step"].data_ptr(),
                    optimizer._step_alt[id(param)].data_ptr(),
                    param.numel(),
                    programs,
                    key0,
                    key1,
                    _float_bits(group["lr"]),
                    _float_bits(group["weight_decay"]),
                    _float_bits(group["betas"][0]),
                    _float_bits(group["betas"][1]),
                    _float_bits(group["eps"]),
                ]
            )
            programs += triton.cdiv(param.numel(), _BLOCK)
        table_host = torch.tensor(rows, dtype=torch.int64, pin_memory=True)
        table = table_host.to(device=device, non_blocking=True)
        if programs:
            stream = torch.cuda.current_stream(device)
            for param, grad, _ in batch:
                state = optimizer.state[param]
                for tensor in (
                    param,
                    grad,
                    state["exp_avg"],
                    state["exp_avg_sq"],
                    state["step"],
                    optimizer._step_alt[id(param)],
                ):
                    tensor.record_stream(stream)
            for tensor in (table, scale, skip):
                tensor.record_stream(stream)
            _grouped_update[(programs,)](table, scale, skip, len(rows), _WIDTH, _BLOCK)
            for param, _, _ in batch:
                state = optimizer.state[param]
                state["step"], optimizer._step_alt[id(param)] = (
                    optimizer._step_alt[id(param)],
                    state["step"],
                )
            # External stores bypass PyTorch's mutation tracking. The device skip
            # decision is asynchronous, so skipped launches invalidate conservatively.
            torch.autograd.graph.increment_version(
                [param for param, _, _ in batch if param.numel()]
            )
