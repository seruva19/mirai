# SPDX-License-Identifier: Apache-2.0
"""Stable expert counting sort for the device dispatch plan.

Each block writes an expert-prefix histogram. A per-expert scan combines those
histograms across blocks; a final scatter ranks equal experts by original slot.
"""

from functools import lru_cache

import torch


BLOCK_SLOTS = 128
MAX_EXPERTS = 4095
MAX_BLOCKS = 8192
MAX_SCRATCH_BYTES = 64 * 1024 * 1024


def counting_sort_blocks(num_experts: int, slots: int) -> int:
    """Validate index and temporary-storage bounds without accessing a device."""
    if not 1 <= int(num_experts) <= MAX_EXPERTS:
        raise ValueError(f"counting sort requires 1..{MAX_EXPERTS} experts.")
    if not 0 <= int(slots) < 2**31:
        raise ValueError("counting sort exceeds the int32 slot range.")
    blocks = (int(slots) + BLOCK_SLOTS - 1) // BLOCK_SLOTS
    if blocks > MAX_BLOCKS:
        raise ValueError(f"counting sort supports at most {MAX_BLOCKS * BLOCK_SLOTS} slots.")
    if (2 * int(num_experts) + 1) * blocks * 4 > MAX_SCRATCH_BYTES:
        raise ValueError("counting sort histogram scratch exceeds 64 MiB.")
    return blocks


@lru_cache(maxsize=1)
def _kernels():
    import triton
    import triton.language as tl

    @triton.jit
    def histogram(Indices, Prefix, S: tl.constexpr, E: tl.constexpr,
                  NB: tl.constexpr, B: tl.constexpr, H: tl.constexpr):
        block = tl.program_id(0)
        slot = block * B + tl.arange(0, B)
        expert = tl.load(Indices + slot, mask=slot < S, other=0)
        # Some histogram implementations wrap an out-of-range bin into bin zero.
        # Count padding in the valid sentinel bin, then remove only padded lanes.
        expert = tl.where((slot < S) & (expert >= 0) & (expert < E), expert, E)
        hist = tl.histogram(expert.to(tl.int32), H)
        cumulative = tl.cumsum(hist, axis=0)
        e = tl.arange(0, H)
        cumulative -= tl.where(e == E, tl.maximum((block + 1) * B - S, 0), 0)
        tl.store(Prefix + e * NB + block, cumulative, mask=e <= E)

    @triton.jit
    def scan(Prefix, BlockStarts, Counts, Starts, Offsets, Invalid,
             E: tl.constexpr, NB: tl.constexpr, P: tl.constexpr):
        expert = tl.program_id(0)
        block = tl.arange(0, P)
        current = tl.load(Prefix + expert * NB + block, mask=block < NB, other=0)
        previous = tl.load(Prefix + (expert - 1) * NB + block,
                           mask=(block < NB) & (expert > 0), other=0)
        local = current - previous
        expert_start = tl.sum(previous, axis=0)
        total = tl.sum(local, axis=0)
        block_start = expert_start + tl.cumsum(local, axis=0) - local
        tl.store(BlockStarts + expert * NB + block, block_start,
                 mask=(expert < E) & (block < NB))
        tl.store(Counts + expert, total, mask=expert < E)
        tl.store(Starts + expert, expert_start, mask=expert < E)
        tl.store(Offsets + expert, expert_start + total, mask=expert < E)
        tl.store(Invalid, total, mask=expert == E)

    @triton.jit
    def scatter(Indices, BlockStarts, Positions, Tokens, Inverse,
                S: tl.constexpr, E: tl.constexpr, K: tl.constexpr,
                NB: tl.constexpr, B: tl.constexpr):
        block = tl.program_id(0)
        lane = tl.arange(0, B)
        slot = block * B + lane
        expert = tl.load(Indices + slot, mask=slot < S, other=-1)
        valid = (slot < S) & (expert >= 0) & (expert < E)
        same = expert[:, None] == expert[None, :]
        preceding = lane[:, None] > lane[None, :]
        rank = tl.sum((same & preceding & (block * B + lane[None, :] < S)).to(tl.int32), axis=1)
        start = tl.load(BlockStarts + expert * NB + block, mask=valid, other=0)
        destination = start + rank
        tl.store(Positions + destination, slot, mask=valid)
        tl.store(Tokens + destination, slot // K, mask=valid)
        tl.store(Inverse + slot, destination, mask=valid)

    return triton, histogram, scan, scatter


def counting_sort_metadata(top_indices: torch.Tensor, num_experts: int):
    """Return stable metadata after three kernels, without route-data host copies."""
    if top_indices.device.type != "cuda":
        raise RuntimeError("counting sort requires CUDA SM80+ tensors.")
    capability = torch.cuda.get_device_capability(top_indices.device)
    if capability < (8, 0):
        raise RuntimeError(f"counting sort requires CUDA SM80+, found SM{capability[0]}{capability[1]}.")
    slots = int(top_indices.numel())
    blocks = counting_sort_blocks(num_experts, slots)
    device = top_indices.device
    counts = torch.empty(num_experts, device=device, dtype=torch.int64)
    starts = torch.empty_like(counts)
    offsets = torch.empty(num_experts, device=device, dtype=torch.int32)
    positions = torch.empty(slots, device=device, dtype=torch.int64)
    tokens = torch.empty_like(positions)
    inverse = torch.empty_like(positions)
    try:
        triton, histogram, scan, scatter = _kernels()
    except (ImportError, OSError) as exc:
        raise RuntimeError("counting sort requires an importable Triton installation.") from exc
    if not slots:
        counts.zero_(); starts.zero_(); offsets.zero_()
        return counts, starts, offsets, positions, tokens, inverse
    hist_size = triton.next_power_of_2(num_experts + 1)
    prefix = torch.empty((num_experts + 1, blocks), device=device, dtype=torch.int32)
    block_starts = torch.empty((num_experts, blocks), device=device, dtype=torch.int32)
    invalid = torch.empty((), device=device, dtype=torch.int32)
    indices = top_indices.reshape(-1).contiguous()
    histogram[(blocks,)](indices, prefix, slots, num_experts, blocks, BLOCK_SLOTS, hist_size)
    scan[(num_experts + 1,)](prefix, block_starts, counts, starts, offsets, invalid,
                              num_experts, blocks, triton.next_power_of_2(blocks))
    scatter[(blocks,)](indices, block_starts, positions, tokens, inverse, slots,
                        num_experts, int(top_indices.shape[1]), blocks, BLOCK_SLOTS)
    torch._assert_async(invalid == 0, "counting sort received an out-of-range expert id")
    return counts, starts, offsets, positions, tokens, inverse
