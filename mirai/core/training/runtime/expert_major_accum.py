"""Bounded sample-axis windows for token-wise grouped expert execution."""

from dataclasses import fields, is_dataclass
from itertools import chain

import torch

from mirai.core.moe.runtime.specs import (
    BUFFER_BYTES as BUFFER_BYTES,
    _ROUTED_LIMIT as _ROUTED_LIMIT,
    check_routed_buffer as check_routed_buffer,
    routed_buffer_limit as routed_buffer_limit,
)

WINDOW_LIMIT = 8


def _bytes(value):
    if torch.is_tensor(value):
        return value.nbytes
    if isinstance(value, dict):
        return sum(map(_bytes, value.values()))
    if is_dataclass(value):
        return sum(_bytes(getattr(value, f.name)) for f in fields(value))
    if isinstance(value, (tuple, list)):
        return sum(map(_bytes, value))
    return 0


def _join(values):
    first = values[0]
    if torch.is_tensor(first):
        return torch.cat(values) if first.ndim else torch.stack(values)
    if is_dataclass(first):
        return type(first)(**{f.name: _join([getattr(v, f.name) for v in values]) for f in fields(first)})
    if isinstance(first, dict):
        return {key: _join([v[key] for v in values]) for key in first}
    if isinstance(first, (tuple, list)):
        return type(first)(chain.from_iterable(values))
    if any(v != first for v in values):
        raise ValueError("Incompatible metadata in expert-major window")
    return first


def _compatible(x, y):
    if torch.is_tensor(x):
        return torch.is_tensor(y) and x.shape == y.shape and x.dtype == y.dtype and x.device == y.device
    if isinstance(x, dict):
        return x.keys() == y.keys() and all(_compatible(x[k], y[k]) for k in x)
    return isinstance(x, list) or x == y


class ExpertWindow(dict):
    def __init__(self, parts, *, reserved_bytes=0):
        super().__init__(_join(parts))
        self.parts = parts
        self.reserved_bytes = reserved_bytes

    def prepare(self, prepare_one):
        prepared = []
        size = 2 * _bytes(self) + self.reserved_bytes
        for part in self.parts:
            # Commit each random draw once. Checkpoint replay restores the
            # forward RNG independently of the next window's preparation.
            devices = [torch.cuda.current_device()] if torch.cuda.is_initialized() else []
            with torch.random.fork_rng(devices=devices):
                inputs = prepare_one(part)
                cpu = torch.get_rng_state()
                cuda = [torch.cuda.get_rng_state(d) for d in devices]
            torch.set_rng_state(cpu)
            for device, state in zip(devices, cuda):
                torch.cuda.set_rng_state(state, device)
            size += 2 * _bytes(inputs)
            if size > BUFFER_BYTES:
                raise ValueError("expert_major_grad_accum prepared activation buffer exceeds byte limit")
            prepared.append(inputs)
        try:
            return _join(prepared)
        finally:
            prepared.clear()


def training_windows(build, count, limit):
    start = 0
    parts = []
    size = 0
    for index in range(count):
        batch = build(index)
        cost = 2 * _bytes(batch)
        if parts and (size + cost > BUFFER_BYTES or not _compatible(parts[0], batch)):
            reserved = cost // 2
            if len(parts) > 1 and size + reserved <= BUFFER_BYTES:
                yield start, len(parts), ExpertWindow(parts, reserved_bytes=reserved)
            else:
                # A larger lookahead can leave no space for a concatenation.
                for offset, part in enumerate(parts):
                    yield start + offset, 1, part
                del part
            start, parts, size = index, [], 0
        parts.append(batch)
        size += cost
        del batch
        if len(parts) == limit or index + 1 == count or size + cost > BUFFER_BYTES:
            yield start, len(parts), ExpertWindow(parts) if len(parts) > 1 else parts[0]
            start, parts, size = index + 1, [], 0


def accumulate_expert_gradients(x, ids, dy, a, b, *, load_expert, gradient_accumulation,
                                window_limit=WINDOW_LIMIT, buffer_bytes=BUFFER_BYTES):
    """Reference grouped forward and recomputed dX, with frozen weights outside autograd."""
    from torch.utils.checkpoint import checkpoint

    if ids.shape != x.shape[:2] or ids.shape != dy.shape[:2] or not x.size(0):
        raise ValueError("Expected aligned [microbatch, token] expert routes")
    cost = x[0].nbytes + dy[0].nbytes + ids[0].nbytes
    width = min(gradient_accumulation, window_limit, buffer_bytes // max(1, cost))
    if width < 1:
        raise ValueError("Expert window must fit at least one microbatch")
    output, dx = torch.empty_like(dy), torch.empty_like(x)
    left, right = (v.detach().requires_grad_() for v in (a, b))
    for start in range(0, len(x), width):
        span = slice(start, start + width)
        tokens = x[span].detach().requires_grad_()
        routes = ids[span]
        result = torch.zeros_like(dy[span])
        for expert in routes.unique().tolist():
            if not 0 <= expert < len(right):
                raise ValueError("Invalid expert index")
            rows = routes == expert
            z = tokens[rows]

            def frozen(t, index=expert):
                return t @ load_expert(index).detach().T

            result[rows] = checkpoint(frozen, z, use_reentrant=False, preserve_rng_state=True) + (
                z @ left[expert].T @ right[expert].T
            )
        result.backward(dy[span] / gradient_accumulation)
        output[span], dx[span] = result.detach(), tokens.grad
    return output, dx, left.grad, right.grad
