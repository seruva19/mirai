# SPDX-License-Identifier: Apache-2.0
"""Triton kernels for resident-BF16 routed grouped projections.

The blocked matrix multiplication follows Triton's public matrix-multiplication
tutorial. Routing adds optional indexed row loads and stores; group ownership is
resolved from cumulative row boundaries by a fixed-depth binary search.
"""

from __future__ import annotations

from functools import cache
from weakref import WeakKeyDictionary
from typing import Any

import torch

from .routed_gemm_autotune import (
    RoutedGemmAutotuner,
    RoutedGemmBenchmarkResult,
    RoutedGemmKernelConfig,
    build_routed_gemm_environment_fingerprint,
    build_routed_gemm_shape_key,
)


_AUTOTUNERS: dict[tuple[str, str], RoutedGemmAutotuner] = {}
_TMA_ALLOCATOR_READY = False


def _ensure_tma_allocator() -> None:
    global _TMA_ALLOCATOR_READY
    if _TMA_ALLOCATOR_READY:
        return
    import triton
    from triton.runtime import _allocation

    if type(_allocation._allocator.get()).__name__ == "NullAllocator":
        triton.set_allocator(
            lambda size, alignment, stream: torch.empty(
                int(size), device=torch.cuda.current_device(), dtype=torch.uint8
            )
        )
    _TMA_ALLOCATOR_READY = True


def _conservative_config(n_size: int) -> RoutedGemmKernelConfig:
    return RoutedGemmKernelConfig(32 if n_size <= 32 else 64, 32, 4, 2, False)


def _active_autotuner(activation: torch.Tensor, n_size: int) -> RoutedGemmAutotuner:
    from .specs import get_active_moe_optimization_policy

    policy = get_active_moe_optimization_policy()
    mode = policy.moe_routed_gemm_tuning
    path = policy.moe_routed_gemm_cache_path
    identity = (mode, path)
    tuner = _AUTOTUNERS.get(identity)
    if tuner is None:
        environment = None
        if mode != "off":
            environment = build_routed_gemm_environment_fingerprint(
                activation, kernel_abi_fingerprint="routed-grouped-mm-v2"
            )
        tuner = RoutedGemmAutotuner(
            mode=mode, environment_fingerprint=environment,
            cache_path=path or None, conservative_config=_conservative_config(n_size),
        )
        _AUTOTUNERS[identity] = tuner
    return tuner


_WARM_COUNTS: WeakKeyDictionary = WeakKeyDictionary()


def _routing_counts(boundaries: torch.Tensor, capturing: bool) -> tuple[int, ...]:
    # The tuning key includes routing distribution. Capture cannot copy CUDA counts to host.
    storage = boundaries.untyped_storage()
    version = None if boundaries.is_inference() else boundaries._version
    layout = (boundaries.storage_offset(), boundaries.shape, boundaries.dtype, version)
    if capturing:
        cached = _WARM_COUNTS.get(storage)
        if cached is None or cached[0] != layout:
            raise RuntimeError("Warm up routed GEMM boundaries before CUDA Graph capture")
        return cached[1]
    ends = boundaries.detach().cpu().tolist()
    counts = tuple(stop - start for start, stop in zip([0, *ends], ends))
    _WARM_COUNTS[storage] = (layout, counts)
    return counts


@cache
def _masked_row_grouped_mm_kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def masked_row_grouped_mm_kernel(
        x, w, boundaries, row_mask, y,
        rows: tl.constexpr, groups: tl.constexpr, local_groups: tl.constexpr,
        expert_start: tl.constexpr, k_size: tl.constexpr, n_size: tl.constexpr,
        n_tiles: tl.constexpr, SEARCH_STEPS: tl.constexpr,
        BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
    ):
        program = tl.program_id(0)
        row = program // n_tiles
        if tl.load(row_mask + row):
            lo = tl.zeros((), tl.int32)
            hi = tl.full((), groups, tl.int32)
            for _ in range(SEARCH_STEPS):
                mid = lo + (hi - lo) // 2
                active = lo < hi
                boundary = tl.load(
                    boundaries + tl.minimum(mid, groups - 1), mask=active, other=rows
                )
                take_left = row < boundary
                hi = tl.where(active & take_left, mid, hi)
                lo = tl.where(active & ~take_left, mid + 1, lo)
            group = lo
            if (group >= expert_start) & (group < expert_start + local_groups):
                block_n = program % n_tiles
                ns = block_n.to(tl.int64) * BLOCK_N + tl.arange(0, BLOCK_N)
                acc = tl.zeros((BLOCK_N,), tl.float32)
                for k0 in range(0, k_size, BLOCK_K):
                    ks = k0 + tl.arange(0, BLOCK_K).to(tl.int64)
                    xv = tl.load(
                        x + row.to(tl.int64) * k_size + ks,
                        mask=ks < k_size, other=0.0,
                    ).to(tl.float32)
                    wv = tl.load(
                        w + (group - expert_start).to(tl.int64) * n_size * k_size
                        + ns[:, None] * k_size + ks[None, :],
                        mask=(ns[:, None] < n_size) & (ks[None, :] < k_size),
                        other=0.0,
                    ).to(tl.float32)
                    acc += tl.sum(wv * xv[None, :], axis=1)
                tl.store(
                    y + row.to(tl.int64) * n_size + ns,
                    acc.to(tl.bfloat16), mask=ns < n_size,
                )

    return masked_row_grouped_mm_kernel, triton


@cache
def _kernel():
    import triton
    import triton.language as tl

    # Triton 3.4 (Torch 2.8) requires at least 16 rows for a CUDA dot.
    # Newer compilers can pad a single row internally.
    single_row_dot = tuple(map(int, triton.__version__.split(".")[:2])) >= (3, 7)

    @triton.jit
    def routed_grouped_mm(
        x, w, boundaries, row_map, out_map, y,
        stride_wg: tl.constexpr, stride_wk: tl.constexpr, stride_wn: tl.constexpr,
        rows: tl.constexpr, groups: tl.constexpr, k_size: tl.constexpr,
        n_size: tl.constexpr, gather: tl.constexpr, scatter: tl.constexpr,
        SEARCH_STEPS: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
        SINGLE_ROW_DOT: tl.constexpr,
    ):
        row = tl.program_id(0)
        block_n = tl.program_id(1)
        lo = tl.zeros((), tl.int32)
        hi = tl.full((), groups, tl.int32)
        for _ in range(SEARCH_STEPS):
            mid = (lo + hi) // 2
            active = lo < hi
            boundary = tl.load(boundaries + tl.minimum(mid, groups - 1), mask=active, other=rows)
            take_left = row < boundary
            hi = tl.where(active & take_left, mid, hi)
            lo = tl.where(active & ~take_left, mid + 1, lo)
        group = lo
        source = tl.load(row_map + row) if gather else row
        destination = tl.load(out_map + row) if scatter else row
        ns = block_n * BLOCK_N + tl.arange(0, BLOCK_N)
        acc = tl.zeros((BLOCK_N,), tl.float32)
        for k0 in range(0, k_size, BLOCK_K):
            ks = k0 + tl.arange(0, BLOCK_K)
            xv = tl.load(x + source * k_size + ks, mask=ks < k_size, other=0.0)
            wv = tl.load(
                w + group.to(tl.int64) * stride_wg + ks[:, None] * stride_wk + ns[None, :] * stride_wn,
                mask=(ks[:, None] < k_size) & (ns[None, :] < n_size), other=0.0,
            )
            if SINGLE_ROW_DOT:
                acc += tl.reshape(tl.dot(xv[None, :], wv), (BLOCK_N,))
            else:
                acc += tl.sum(xv.to(tl.float32)[:, None] * wv.to(tl.float32), axis=0)
        tl.store(y + destination * n_size + ns, acc, mask=ns < n_size)

    return routed_grouped_mm, triton, single_row_dot


@cache
def _tiled_indexed_kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def tiled_routed_grouped_mm(
        x, w, boundaries, row_map, out_map, y,
        stride_wg: tl.constexpr, stride_wk: tl.constexpr, stride_wn: tl.constexpr,
        k_size: tl.constexpr, n_size: tl.constexpr,
        gather: tl.constexpr, scatter: tl.constexpr,
        BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
    ):
        group = tl.program_id(0)
        block_m = tl.program_id(1)
        block_n = tl.program_id(2)
        start = tl.load(boundaries + group - 1, mask=group > 0, other=0)
        stop = tl.load(boundaries + group)
        row0 = start + block_m * BLOCK_M
        if row0 < stop:
            grouped_rows = row0 + tl.arange(0, BLOCK_M)
            valid_rows = grouped_rows < stop
            source_rows = (
                tl.load(row_map + grouped_rows, mask=valid_rows, other=0)
                if gather else grouped_rows
            )
            destination_rows = (
                tl.load(out_map + grouped_rows, mask=valid_rows, other=0)
                if scatter else grouped_rows
            )
            ns = block_n * BLOCK_N + tl.arange(0, BLOCK_N)
            acc = tl.zeros((BLOCK_M, BLOCK_N), tl.float32)
            for k0 in range(0, k_size, BLOCK_K):
                ks = k0 + tl.arange(0, BLOCK_K)
                xv = tl.load(
                    x + source_rows[:, None] * k_size + ks[None, :],
                    mask=valid_rows[:, None] & (ks[None, :] < k_size),
                    other=0.0,
                )
                wv = tl.load(
                    w
                    + group.to(tl.int64) * stride_wg
                    + ks[:, None] * stride_wk
                    + ns[None, :] * stride_wn,
                    mask=(ks[:, None] < k_size) & (ns[None, :] < n_size),
                    other=0.0,
                )
                acc += tl.dot(xv, wv)
            tl.store(
                y + destination_rows[:, None] * n_size + ns[None, :],
                acc,
                mask=valid_rows[:, None] & (ns[None, :] < n_size),
            )

    return tiled_routed_grouped_mm, triton


@cache
def _distribution_kernel():
    """Device-side load-dependent tile selection inspired by DA-MoE (arXiv:2607.23099)."""
    import triton
    import triton.language as tl

    @triton.jit
    def project(x, w, row_map, out_map, y, first, stop, group, column,
                WG: tl.constexpr, WK: tl.constexpr, WN: tl.constexpr,
                K: tl.constexpr, N: tl.constexpr, GATHER: tl.constexpr, SCATTER: tl.constexpr,
                M: tl.constexpr, BN: tl.constexpr):
        rows = first + tl.arange(0, M)
        mask = rows < stop
        src = tl.load(row_map + rows, mask=mask, other=0) if GATHER else rows
        dst = tl.load(out_map + rows, mask=mask, other=0) if SCATTER else rows
        cols = column * BN + tl.arange(0, BN)
        acc = tl.zeros((M, BN), tl.float32)
        for k in range(0, K, 32):
            ks = k + tl.arange(0, 32)
            a = tl.load(x + src.to(tl.int64)[:, None] * K + ks[None, :],
                        mask=mask[:, None] & (ks[None, :] < K), other=0.)
            b = tl.load(w + group.to(tl.int64) * WG + ks[:, None] * WK + cols[None, :] * WN,
                        mask=(ks[:, None] < K) & (cols[None, :] < N), other=0.)
            acc += tl.dot(a, b)
        tl.store(y + dst.to(tl.int64)[:, None] * N + cols[None, :], acc,
                 mask=mask[:, None] & (cols[None, :] < N))

    @triton.jit
    def compact(x, w, ends, tiles, row_map, out_map, y, cursor,
                WG: tl.constexpr, WK: tl.constexpr, WN: tl.constexpr,
                K: tl.constexpr, N: tl.constexpr, GATHER: tl.constexpr, SCATTER: tl.constexpr,
                GROUPS: tl.constexpr, SEARCH: tl.constexpr, BN: tl.constexpr,
                PERSISTENT: tl.constexpr):
        columns: tl.constexpr = tl.cdiv(N, BN)
        total = tl.load(tiles + GROUPS - 1)
        work = tl.program_id(0).to(tl.int64)
        if PERSISTENT:
            total *= columns
        while work < total:
            tile = work // columns if PERSISTENT else work
            column = work % columns if PERSISTENT else tl.program_id(1)
            lo = tl.zeros((), tl.int32)
            hi = tl.full((), GROUPS, tl.int32)
            for _ in range(SEARCH):
                mid = (lo + hi) // 2
                left = tile < tl.load(tiles + mid)
                hi = tl.where(left, mid, hi)
                lo = tl.where(left, lo, mid + 1)
            base = tl.load(ends + lo - 1, mask=lo > 0, other=0)
            previous = tl.load(tiles + lo - 1, mask=lo > 0, other=0)
            first = base + (tile - previous) * 64
            stop = tl.load(ends + lo)
            if stop - first <= 16:
                project(x, w, row_map, out_map, y, first, stop, lo, column, WG, WK, WN, K, N, GATHER, SCATTER, 16, BN)
            else:
                project(x, w, row_map, out_map, y, first, stop, lo, column, WG, WK, WN, K, N, GATHER, SCATTER, 64, BN)
            if PERSISTENT:
                work = tl.atomic_add(cursor, 1, sem="relaxed")
            else:
                work = total

    @triton.jit
    def prefix(ends, tiles, GROUPS: tl.constexpr, BLOCK: tl.constexpr):
        i = tl.arange(0, BLOCK)
        end = tl.load(ends + i, mask=i < GROUPS, other=0).to(tl.int64)
        start = tl.load(ends + i - 1, mask=(i > 0) & (i < GROUPS), other=0)
        tl.store(tiles + i, tl.cumsum((end - start + 63) // 64, axis=0), mask=i < GROUPS)

    return compact, prefix, triton


def distribution_tile_ends(boundaries: torch.Tensor) -> torch.Tensor:
    """Inclusive tile prefix, including repeated ends for empty experts."""
    groups = boundaries.numel()
    if boundaries.is_cuda and boundaries.is_contiguous() and 0 < groups <= 4096:
        _, prefix, triton = _distribution_kernel()
        tiles = torch.empty_like(boundaries, dtype=torch.int64)
        prefix[(1,)](boundaries, tiles, groups, triton.next_power_of_2(groups))
        return tiles
    counts = boundaries.to(torch.int64).diff(prepend=boundaries.new_zeros(1, dtype=torch.int64))
    return ((counts + 63) // 64).cumsum(0)


@cache
def _tma_kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def regular_grouped_mm_tma(
        x, w, boundaries, y,
        rows: tl.constexpr, k_size: tl.constexpr, n_size: tl.constexpr,
        groups: tl.constexpr,
        BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
    ):
        group = tl.program_id(0)
        block_m = tl.program_id(1)
        block_n = tl.program_id(2)
        start = tl.load(boundaries + group - 1, mask=group > 0, other=0)
        stop = tl.load(boundaries + group)
        row0 = start + block_m * BLOCK_M
        n0 = block_n * BLOCK_N
        x_desc = tl.make_tensor_descriptor(
            x, shape=[rows, k_size], strides=[k_size, 1],
            block_shape=[BLOCK_M, BLOCK_K],
        )
        w_desc = tl.make_tensor_descriptor(
            w, shape=[groups, k_size, n_size],
            strides=[k_size * n_size, n_size, 1],
            block_shape=[1, BLOCK_K, BLOCK_N],
        )
        acc = tl.zeros((BLOCK_M, BLOCK_N), tl.float32)
        for k0 in range(0, k_size, BLOCK_K):
            k_offset = tl.full((), k0, tl.int32)
            xv = x_desc.load([row0.to(tl.int32), k_offset])
            wv = w_desc.load([
                group.to(tl.int32), k_offset, n0.to(tl.int32)
            ]).reshape((BLOCK_K, BLOCK_N))
            acc += tl.dot(xv, wv)
        ms = row0 + tl.arange(0, BLOCK_M)
        ns = n0 + tl.arange(0, BLOCK_N)
        tl.store(
            y + ms[:, None] * n_size + ns[None, :],
            acc,
            mask=(ms[:, None] < stop) & (ms[:, None] < rows) & (ns[None, :] < n_size),
        )

    return regular_grouped_mm_tma, triton


def _regular_tma_support(
    activation: torch.Tensor,
    weight: torch.Tensor,
    *,
    gather: bool,
    scatter: bool,
    role: str,
) -> tuple[bool, str]:
    """Return whether host tensor descriptors can represent this projection."""

    if gather or scatter:
        return False, "indexed gather/scatter requires the pointer architecture"
    if role != "forward":
        return False, "the TMA specialization currently supports the forward role"
    if not activation.is_contiguous() or not weight.is_contiguous():
        return False, "TMA operands must be contiguous"
    element_bytes = activation.element_size()
    if (activation.stride(0) * element_bytes) % 16:
        return False, "TMA activation leading stride must be 16-byte aligned"
    if any((weight.stride(axis) * weight.element_size()) % 16 for axis in (0, 1)):
        return False, "TMA weight leading strides must be 16-byte aligned"
    capability = torch.cuda.get_device_capability(activation.device)
    if capability[0] != 9:
        return False, "TMA requires Hopper"
    return True, "contiguous non-indexed Hopper projection"


def _launch_regular_grouped_mm_tma(
    activation: torch.Tensor,
    weight: torch.Tensor,
    boundaries: torch.Tensor,
    rows: int,
    config: RoutedGemmKernelConfig,
    *, inspect_launch=None,
) -> torch.Tensor:
    _ensure_tma_allocator()
    groups, k_size, n_size = map(int, weight.shape)
    block_m = 32
    block_k = min(64, max(32, config.block_k))
    block_n = min(128, max(32, config.block_n))
    output = activation.new_empty((rows, n_size))
    kernel, triton = _tma_kernel()
    # Every group gets enough row tiles for the worst possible distribution.
    # The boundary mask prevents tiles from committing rows owned by a neighbor.
    compiled = kernel[(groups, triton.cdiv(rows, block_m), triton.cdiv(n_size, block_n))](
        activation, weight, boundaries, output,
        rows=rows, k_size=k_size, n_size=n_size, groups=groups,
        BLOCK_M=block_m, BLOCK_N=block_n, BLOCK_K=block_k,
        num_warps=config.num_warps, num_stages=config.num_stages,
    )
    if inspect_launch is not None:
        inspect_launch(compiled)
    return output


@cache
def _reduction_kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def weighted_reduce(grouped, grouped_to_assignment, assignment_to_token,
                        coefficients, output, rows: tl.constexpr,
                        width: tl.constexpr, BLOCK_N: tl.constexpr):
        row = tl.program_id(0)
        ns = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
        assignment = tl.load(grouped_to_assignment + row)
        token = tl.load(assignment_to_token + assignment)
        coefficient = tl.load(coefficients + assignment).to(tl.float32)
        value = tl.load(grouped + row * width + ns, mask=ns < width, other=0.0).to(tl.float32)
        tl.atomic_add(output + token * width + ns, value * coefficient, mask=ns < width)

    return weighted_reduce, triton


@cache
def _dw_kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def grouped_dw(x, dy, boundaries, gather_rows, dw,
                   k_size: tl.constexpr, n_size: tl.constexpr,
                   gather: tl.constexpr, BLOCK_M: tl.constexpr,
                   BLOCK_K: tl.constexpr, BLOCK_N: tl.constexpr):
        group = tl.program_id(0)
        ks = tl.program_id(1) * BLOCK_K + tl.arange(0, BLOCK_K)
        ns = tl.program_id(2) * BLOCK_N + tl.arange(0, BLOCK_N)
        start = tl.load(boundaries + group - 1, mask=group > 0, other=0)
        stop = tl.load(boundaries + group)
        acc = tl.zeros((BLOCK_K, BLOCK_N), tl.float32)
        for row0 in range(start, stop, BLOCK_M):
            rows = row0 + tl.arange(0, BLOCK_M)
            mask_rows = (rows >= start) & (rows < stop)
            source = tl.load(gather_rows + rows, mask=mask_rows, other=0) if gather else rows
            xv = tl.load(
                x + source[:, None] * k_size + ks[None, :],
                mask=mask_rows[:, None] & (ks[None, :] < k_size), other=0.0,
            )
            dyv = tl.load(
                dy + rows[:, None] * n_size + ns[None, :],
                mask=mask_rows[:, None] & (ns[None, :] < n_size), other=0.0,
            )
            acc += tl.dot(tl.trans(xv), dyv)
        tl.store(
            dw + group.to(tl.int64) * k_size * n_size + ks[:, None] * n_size + ns[None, :],
            acc, mask=(ks[:, None] < k_size) & (ns[None, :] < n_size),
        )

    return grouped_dw, triton


def triton_grouped_dw(
    activation: torch.Tensor,
    grad_grouped: torch.Tensor,
    boundaries: torch.Tensor,
    *,
    groups: int,
    gather_rows: torch.Tensor | None = None,
) -> torch.Tensor:
    """Grouped dW with one device launch and FP32 tensor-core accumulation."""
    k_size = int(activation.shape[1])
    n_size = int(grad_grouped.shape[1])
    if gather_rows is not None:
        gather_rows = gather_rows.contiguous()
    empty = torch.empty(0, dtype=torch.int64, device=activation.device)
    gather = gather_rows is not None
    tuner = _active_autotuner(activation, n_size)
    config = tuner.conservative_config
    if tuner.mode != "off":
        capturing = torch.cuda.is_current_stream_capturing()
        counts = _routing_counts(boundaries, capturing)
        key = build_routed_gemm_shape_key(
            activation, None, counts, implementation="indexed_sm80", role="dw",
            dw_shape=(groups, k_size, n_size),
            fusion="gather" if gather else "grouped", top_k=1,
        )

        def benchmark(candidate: RoutedGemmKernelConfig) -> RoutedGemmBenchmarkResult:
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            trial = _launch_grouped_dw(
                activation, grad_grouped, boundaries,
                gather_rows if gather else empty, groups, candidate, gather=gather,
            )
            end.record()
            end.synchronize()
            del trial
            return RoutedGemmBenchmarkResult(candidate, start.elapsed_time(end) * 1000.0, 1)

        def verify(winner: RoutedGemmBenchmarkResult) -> None:
            reference = _launch_grouped_dw(
                activation, grad_grouped, boundaries,
                gather_rows if gather else empty, groups, _conservative_config(n_size),
                gather=gather,
            )
            candidate_output = _launch_grouped_dw(
                activation, grad_grouped, boundaries,
                gather_rows if gather else empty, groups, winner.config, gather=gather,
            )
            torch.testing.assert_close(candidate_output, reference, rtol=2e-2, atol=2e-2)

        if capturing:
            config = tuner.cached_config(key)
            if config is None:
                raise RuntimeError("Warm up routed GEMM configuration before CUDA Graph capture")
        else:
            config = tuner.resolve_config(key, benchmark=benchmark, verify=verify)
    return _launch_grouped_dw(
        activation, grad_grouped, boundaries,
        gather_rows if gather else empty, groups, config, gather=gather,
    )


def _launch_grouped_dw(
    activation: torch.Tensor, grad_grouped: torch.Tensor,
    boundaries: torch.Tensor, gather_rows: torch.Tensor, groups: int,
    config: RoutedGemmKernelConfig, *, gather: bool,
) -> torch.Tensor:
    k_size = int(activation.shape[1])
    n_size = int(grad_grouped.shape[1])
    output = activation.new_empty((groups, k_size, n_size))
    kernel, triton = _dw_kernel()
    block_k = min(32, config.block_k)
    block_n = min(64, config.block_n)
    kernel[(groups, triton.cdiv(k_size, block_k), triton.cdiv(n_size, block_n))](
        activation, grad_grouped, boundaries,
        gather_rows, output,
        k_size=k_size, n_size=n_size, gather=gather,
        BLOCK_M=32, BLOCK_K=block_k, BLOCK_N=block_n,
        num_warps=config.num_warps, num_stages=config.num_stages,
    )
    return output


def _weighted_reduce(
    grouped: torch.Tensor,
    grouped_to_assignment: torch.Tensor,
    assignment_to_token: torch.Tensor,
    coefficients: torch.Tensor,
    token_rows: int,
) -> torch.Tensor:
    # FP32 atomics make accumulation order explicit and avoid BF16 loss during
    # top-k combination. Conversion follows after every routed row is reduced.
    output_fp32 = torch.zeros(
        token_rows, grouped.shape[1], device=grouped.device, dtype=torch.float32
    )
    kernel, triton = _reduction_kernel()
    block_n = 64
    kernel[(grouped.shape[0], triton.cdiv(grouped.shape[1], block_n))](
        grouped, grouped_to_assignment, assignment_to_token, coefficients.reshape(-1),
        output_fp32, rows=grouped.shape[0], width=grouped.shape[1],
        BLOCK_N=block_n, num_warps=4,
    )
    return output_fp32.to(grouped.dtype)


def masked_row_grouped_mm(
    activation: torch.Tensor,
    weight: torch.Tensor,
    boundaries: torch.Tensor,
    mask: torch.Tensor,
    output: torch.Tensor,
    *,
    expert_start: int,
) -> torch.Tensor:
    """Project selected sorted rows for one expert slice into ``output`` in place.

    Boundaries are non-decreasing inclusive cumulative row counts, with the last
    count equal to the number of rows. Their values are a caller precondition;
    validating them on the host would synchronize CUDA. Weight layout is
    ``[local_experts, output_width, input_width]``. Rows outside the slice or
    with a false mask retain their existing output values.
    """
    if activation.ndim != 2 or weight.ndim != 3:
        raise ValueError("masked projection requires rank-2 activation and rank-3 weight")
    if activation.device.type != "cuda" or any(
        tensor.device != activation.device for tensor in (weight, boundaries, mask, output)
    ):
        raise ValueError("masked projection requires all tensors on one CUDA device")
    if any(tensor.dtype != torch.bfloat16 for tensor in (activation, weight, output)):
        raise TypeError("masked projection requires BF16 activation, weight, and output")
    if not all(tensor.is_contiguous() for tensor in (activation, weight, boundaries, mask, output)):
        raise ValueError("masked projection requires contiguous tensors")
    if boundaries.ndim != 1:
        raise ValueError("masked projection boundaries must be rank-1")
    if boundaries.dtype not in (torch.int32, torch.int64):
        raise TypeError("masked projection boundaries must have int32 or int64 dtype")
    if mask.ndim != 1 or mask.shape[0] != activation.shape[0]:
        raise ValueError("masked projection mask must have one entry per row")
    if mask.dtype != torch.bool:
        raise TypeError("masked projection mask must have bool dtype")

    rows, k_size = map(int, activation.shape)
    local_groups, n_size, weight_k = map(int, weight.shape)
    groups = int(boundaries.shape[0])
    if weight_k != k_size:
        raise ValueError("masked projection reduction widths must match")
    if output.ndim != 2 or tuple(output.shape) != (rows, n_size):
        raise ValueError("masked projection output shape must be [rows, output_width]")
    if isinstance(expert_start, bool) or not isinstance(expert_start, int):
        raise TypeError("expert_start must be an integer")
    if expert_start < 0 or expert_start + local_groups > groups:
        raise ValueError("masked projection expert slice must fit within global groups")
    if rows and not groups:
        raise ValueError("non-empty masked projection requires at least one group")
    index_limit = 2**31 - 1
    if max(rows, groups, k_size, n_size) > index_limit:
        raise ValueError("masked projection dimensions exceed the supported index range")
    if not rows or not n_size or not local_groups:
        return output

    block_n, block_k = 16, 128
    n_tiles = (n_size + block_n - 1) // block_n
    programs = rows * n_tiles
    if programs > index_limit:
        raise ValueError("masked projection launch exceeds the supported grid range")
    kernel, _ = _masked_row_grouped_mm_kernel()
    kernel[(programs,)](
        activation, weight, boundaries, mask, output,
        rows=rows, groups=groups, local_groups=local_groups, expert_start=expert_start,
        k_size=k_size, n_size=n_size, n_tiles=n_tiles,
        SEARCH_STEPS=groups.bit_length(), BLOCK_N=block_n, BLOCK_K=block_k,
        num_warps=4,
    )
    return output


def triton_routed_grouped_mm(
    activation: torch.Tensor,
    weight: torch.Tensor,
    boundaries: torch.Tensor,
    *,
    gather_rows: torch.Tensor | None = None,
    scatter_rows: torch.Tensor | None = None,
    output_rows: int | None = None,
    role: str = "forward",
    top_k: int = 1,
    segmented: bool = False,
    max_group_rows: int | None = None,
    inspect_launch=None,
) -> torch.Tensor:
    """Launch the resident-BF16 routed projection on the current CUDA stream."""

    if gather_rows is not None and scatter_rows is not None:
        raise ValueError(
            "one routed projection cannot combine input gather and output scatter"
        )

    if activation.ndim != 2 or weight.ndim != 3:
        raise ValueError("routed Triton projection requires rank-2 activation and rank-3 weight")
    if activation.device.type != "cuda" or weight.device != activation.device:
        raise ValueError("routed Triton projection requires CUDA operands on one device")
    if activation.dtype != torch.bfloat16 or weight.dtype != torch.bfloat16:
        raise TypeError("routed Triton projection requires BF16 activation and weight")
    if not activation.is_contiguous():
        raise ValueError("routed Triton projection requires contiguous activations")
    if int(activation.shape[1]) != int(weight.shape[1]):
        raise ValueError("routed Triton projection reduction widths must match")
    if boundaries.ndim != 1 or int(boundaries.numel()) != int(weight.shape[0]):
        raise ValueError("routed boundaries must be rank-1 with one entry per group")
    if boundaries.dtype not in (torch.int32, torch.int64):
        raise TypeError("routed boundaries must have int32 or int64 dtype")
    if boundaries.device != activation.device or not boundaries.is_contiguous():
        raise ValueError("routed boundaries must be contiguous on the operand device")
    # Routed rows are part of the operator's shape contract.  Reading the final
    # boundary on the host would synchronize CUDA and makes this launch unsafe
    # inside torch.compile or CUDA Graph capture.
    rows = int(
        output_rows
        if output_rows is not None
        else (
            gather_rows.shape[0]
            if gather_rows is not None
            else scatter_rows.shape[0]
            if scatter_rows is not None
            else activation.shape[0]
        )
    )
    groups, k_size, n_size = map(int, weight.shape)
    if max_group_rows is not None:
        max_group_rows = int(max_group_rows)
        if max_group_rows <= 0 or max_group_rows > rows:
            raise ValueError("max_group_rows must be in [1, routed_rows]")
    if groups == 0 and rows:
        raise ValueError("non-empty routed projection requires at least one group")
    for mapping in (gather_rows, scatter_rows):
        if mapping is None:
            continue
        if mapping.ndim != 1 or int(mapping.numel()) != rows:
            raise ValueError("routed row mapping must be rank-1 with one entry per routed row")
        if mapping.dtype not in (torch.int32, torch.int64):
            raise TypeError("routed row mapping must have int32 or int64 dtype")
        if mapping.device != activation.device:
            raise ValueError("routed row mapping must share the operand device")
    if rows == 0:
        return (
            activation.new_empty((0, n_size))
            + activation.sum() * 0
            + weight.sum() * 0
        )
    torch._assert_async(boundaries[0] >= 0, "routed boundaries must be non-negative")
    if groups > 1:
        torch._assert_async(
            torch.all(boundaries[1:] >= boundaries[:-1]),
            "routed boundaries must be non-decreasing",
        )
    torch._assert_async(
        boundaries[-1] == rows,
        "terminal routed boundary must equal the routed-row count",
    )
    if max_group_rows is not None:
        starts = torch.cat((boundaries.new_zeros(1), boundaries[:-1]))
        torch._assert_async(
            torch.all(boundaries - starts <= max_group_rows),
            "max_group_rows must bound every routed group",
        )
    if gather_rows is not None:
        torch._assert_async(
            torch.all((gather_rows >= 0) & (gather_rows < int(activation.shape[0]))),
            "routed row mapping contains an out-of-range index",
        )
    if scatter_rows is not None:
        torch._assert_async(
            torch.all(
                torch.sort(scatter_rows.to(torch.int64)).values
                == torch.arange(rows, device=scatter_rows.device, dtype=torch.int64)
            ),
            "routed scatter mapping must be a permutation",
        )
    empty = torch.empty(0, dtype=torch.int64, device=activation.device)
    gather = gather_rows is not None
    scatter = scatter_rows is not None
    row_map = gather_rows.contiguous() if gather else empty
    out_map = scatter_rows.contiguous() if scatter else empty
    from .specs import get_active_moe_optimization_policy
    policy = get_active_moe_optimization_policy()
    if policy.moe_routed_gemm_architecture in {"distribution", "persistent"}:
        kernel, _, triton = _distribution_kernel()
        tiles = distribution_tile_ends(boundaries)
        output = activation.new_empty((rows, n_size))
        # Sum of ceilings is bounded without reading the final prefix back to the host.
        programs = min(rows, (rows - 1) // 64 + groups)
        block_n = min(128, max(32, triton.next_power_of_2(n_size)))
        columns = triton.cdiv(n_size, block_n)
        persistent = policy.moe_routed_gemm_architecture == "persistent"
        if persistent:
            # Each worker owns its first tile. Subsequent claims use a counter
            # private to this launch, including during CUDA graph replay.
            sms = torch.cuda.get_device_properties(activation.device).multi_processor_count
            workers = min(programs * columns, 2 * sms)
            grid = (workers,)
            cursor = torch.full((1,), workers, dtype=torch.int64, device=activation.device)
        else:
            grid = (programs, columns)
            cursor = empty
        compiled = kernel[grid](
            activation, weight, boundaries, tiles, row_map, out_map, output, cursor,
            *weight.stride(), k_size, n_size, gather, scatter, groups, groups.bit_length(), block_n,
            persistent, num_warps=4, num_stages=3,
        )
        if inspect_launch is not None:
            inspect_launch(compiled)
        return output
    tma_supported, tma_reason = _regular_tma_support(
        activation, weight, gather=gather, scatter=scatter, role=role
    )
    # Indexed routing requires pointer addressing; regular TMA accepts only
    # contiguous, non-indexed forward projections.
    use_tma = policy.moe_routed_gemm_architecture == "tma_regular"
    if policy.moe_routed_gemm_architecture == "tma_regular" and not tma_supported:
        raise RuntimeError(
            "memory.moe_routed_gemm_architecture='tma_regular' is unavailable: "
            + tma_reason
        )
    tuner = _active_autotuner(activation, n_size)
    config = tuner.conservative_config
    if tuner.mode != "off":
        capturing = torch.cuda.is_current_stream_capturing()
        counts = _routing_counts(boundaries, capturing)
        implementation = "regular_tma_sm90" if use_tma else "indexed_sm80"
        fusion = "gather" if gather else "scatter" if scatter else "grouped"
        key = build_routed_gemm_shape_key(
            activation, weight, counts, implementation=implementation,
            role=role, fusion=fusion, top_k=top_k, segmented=segmented,
        )

        def benchmark(candidate: RoutedGemmKernelConfig) -> RoutedGemmBenchmarkResult:
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            trial = (
                _launch_regular_grouped_mm_tma(
                    activation, weight, boundaries, rows, candidate
                )
                if use_tma else
                _launch_routed_grouped_mm(
                    activation, weight, boundaries, row_map, out_map, rows, candidate,
                    gather=gather, scatter=scatter, max_group_rows=max_group_rows,
                )
            )
            end.record()
            end.synchronize()
            del trial
            return RoutedGemmBenchmarkResult(candidate, start.elapsed_time(end) * 1000.0, 1)

        def verify(winner: RoutedGemmBenchmarkResult) -> None:
            reference = (
                _launch_regular_grouped_mm_tma(
                    activation, weight, boundaries, rows, _conservative_config(n_size)
                )
                if use_tma else
                _launch_routed_grouped_mm(
                    activation, weight, boundaries, row_map, out_map, rows,
                    _conservative_config(n_size), gather=gather, scatter=scatter,
                    max_group_rows=max_group_rows,
                )
            )
            candidate_output = (
                _launch_regular_grouped_mm_tma(
                    activation, weight, boundaries, rows, winner.config
                )
                if use_tma else
                _launch_routed_grouped_mm(
                    activation, weight, boundaries, row_map, out_map, rows,
                    winner.config, gather=gather, scatter=scatter,
                    max_group_rows=max_group_rows,
                )
            )
            torch.testing.assert_close(candidate_output, reference, rtol=2e-2, atol=2e-2)

        if capturing:
            config = tuner.cached_config(key)
            if config is None:
                raise RuntimeError("Warm up routed GEMM configuration before CUDA Graph capture")
        else:
            config = tuner.resolve_config(key, benchmark=benchmark, verify=verify)
    if use_tma:
        return _launch_regular_grouped_mm_tma(
            activation, weight, boundaries, rows, config, inspect_launch=inspect_launch,
        )
    return _launch_routed_grouped_mm(
        activation, weight, boundaries, row_map, out_map, rows, config,
        gather=gather, scatter=scatter, max_group_rows=max_group_rows,
        inspect_launch=inspect_launch,
    )


def _launch_routed_grouped_mm(
    activation: torch.Tensor, weight: torch.Tensor, boundaries: torch.Tensor,
    row_map: torch.Tensor, out_map: torch.Tensor, rows: int,
    config: RoutedGemmKernelConfig, *, gather: bool, scatter: bool,
    max_group_rows: int | None = None,
    inspect_launch=None,
) -> torch.Tensor:
    groups, k_size, n_size = map(int, weight.shape)
    output = activation.new_empty((rows, n_size))
    if _use_tiled_indexed_kernel(
        rows=rows, groups=groups, k_size=k_size, n_size=n_size,
        max_group_rows=max_group_rows,
    ):
        kernel, triton = _tiled_indexed_kernel()
        block_m = 64
        block_n = min(128, max(32, triton.next_power_of_2(n_size)))
        block_k = min(32, max(16, triton.next_power_of_2(k_size)))
        grid_rows = rows if max_group_rows is None else max_group_rows
        compiled = kernel[(groups, triton.cdiv(grid_rows, block_m), triton.cdiv(n_size, block_n))](
            activation, weight, boundaries, row_map, out_map, output,
            stride_wg=int(weight.stride(0)), stride_wk=int(weight.stride(1)),
            stride_wn=int(weight.stride(2)),
            k_size=k_size, n_size=n_size,
            gather=gather, scatter=scatter,
            BLOCK_M=block_m, BLOCK_N=block_n, BLOCK_K=block_k,
            num_warps=8, num_stages=3,
        )
        if inspect_launch is not None:
            inspect_launch(compiled)
        return output
    kernel, triton, single_row_dot = _kernel()
    block_n = min(config.block_n, max(32, triton.next_power_of_2(n_size)))
    compiled = kernel[(rows, triton.cdiv(n_size, block_n))](
        activation, weight, boundaries, row_map, out_map, output,
        stride_wg=int(weight.stride(0)), stride_wk=int(weight.stride(1)),
        stride_wn=int(weight.stride(2)),
        rows=rows, groups=groups, k_size=k_size, n_size=n_size,
        gather=gather, scatter=scatter, SEARCH_STEPS=max(1, groups.bit_length()),
        BLOCK_N=block_n, BLOCK_K=config.block_k,
        SINGLE_ROW_DOT=single_row_dot,
        num_warps=config.num_warps, num_stages=config.num_stages,
    )
    if inspect_launch is not None:
        inspect_launch(compiled)
    return output


def _use_tiled_indexed_kernel(
    *, rows: int, groups: int, k_size: int, n_size: int,
    max_group_rows: int | None = None,
) -> bool:
    """Select 2-D tiles when inactive group tiles remain tightly bounded."""

    return (
        1 <= groups
        and (groups <= 32 or max_group_rows is not None)
        and rows >= 64
        and k_size >= 64
        and n_size >= 64
    )


@cache
def _sorted_gather_backward_kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def sorted_gather_backward_kernel(
        grad_sorted_ptr,
        order_ptr,
        row_ends_ptr,
        out_ptr,
        stride_gm,
        stride_gd,
        stride_om,
        stride_od,
        cols: tl.constexpr,
        BLOCK_D: tl.constexpr,
        ACCUMULATE: tl.constexpr,
    ):
        src_row = tl.program_id(0)
        col_block = tl.program_id(1)
        start = tl.where(src_row == 0, 0, tl.load(row_ends_ptr + src_row - 1, mask=src_row > 0, other=0))
        end = tl.load(row_ends_ptr + src_row)
        if start >= end:
            return
        d_offs = col_block.to(tl.int64) * BLOCK_D + tl.arange(0, BLOCK_D).to(tl.int64)
        d_mask = d_offs < cols
        out_ptrs = out_ptr + src_row.to(tl.int64) * stride_om + d_offs * stride_od
        if ACCUMULATE:
            acc = tl.load(out_ptrs, mask=d_mask, other=0.0).to(tl.float32)
        else:
            acc = tl.zeros((BLOCK_D,), dtype=tl.float32)
        for pos in range(start, end):
            slot = tl.load(order_ptr + pos).to(tl.int64)
            val = tl.load(
                grad_sorted_ptr + slot * stride_gm + d_offs * stride_gd,
                mask=d_mask,
                other=0.0,
            ).to(tl.float32)
            acc += val
        tl.store(out_ptrs, acc, mask=d_mask)

    return sorted_gather_backward_kernel, triton


def sorted_gather_backward(
    grad_sorted: torch.Tensor,
    gather_rows: torch.Tensor,
    num_source_rows: int,
    *,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Atomic-free deterministic gather backward: out[gather_rows[i]] += grad_sorted[i].

    Builds a device-only inverse CSR mapping (zero host syncs) and accumulates
    each source row sequentially in a single Triton program on CUDA, avoiding
    non-deterministic CUDA atomics in ``index_add_`` / ``index_put_``.
    """
    cols = int(grad_sorted.shape[-1])
    accumulate = out is not None
    if out is None:
        out = grad_sorted.new_zeros((int(num_source_rows), cols))
    if int(grad_sorted.shape[0]) == 0 or int(num_source_rows) == 0 or cols == 0:
        return out
    gather_i64 = gather_rows.reshape(-1).to(device=grad_sorted.device, dtype=torch.int64)
    if grad_sorted.is_cuda:
        try:
            kernel, triton = _sorted_gather_backward_kernel()
        except Exception:
            kernel = triton = None
        if kernel is not None and triton is not None:
            order = gather_i64.argsort(stable=True)
            counts = torch.zeros(int(num_source_rows), device=grad_sorted.device, dtype=torch.int32)
            counts.index_add_(
                0,
                gather_i64,
                torch.ones(gather_i64.numel(), device=grad_sorted.device, dtype=torch.int32),
            )
            row_ends = counts.cumsum(0, dtype=torch.int32)
            grad_c = grad_sorted.contiguous()
            block_d = min(256, max(32, triton.next_power_of_2(cols)))
            grid = (int(num_source_rows), triton.cdiv(cols, block_d))
            with torch.cuda.device(grad_c.device):
                kernel[grid](
                    grad_c,
                    order.contiguous(),
                    row_ends,
                    out,
                    int(grad_c.stride(0)),
                    int(grad_c.stride(1)),
                    int(out.stride(0)),
                    int(out.stride(1)),
                    cols=cols,
                    BLOCK_D=block_d,
                    ACCUMULATE=accumulate,
                    num_warps=4,
                )
            return out
    out.index_add_(0, gather_i64, grad_sorted)
    return out


class _RoutedProjection(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, activation, weight, boundaries, gather_rows, scatter_rows):
        gather_rows = gather_rows.contiguous()
        ctx.save_for_backward(activation, weight, boundaries, gather_rows, scatter_rows)
        ctx.input_rows = int(activation.shape[0])
        return triton_routed_grouped_mm(
            activation, weight, boundaries,
            gather_rows=gather_rows if gather_rows.numel() else None,
            scatter_rows=scatter_rows if scatter_rows.numel() else None,
        )

    @staticmethod
    def backward(ctx: Any, grad_output):
        activation, weight, boundaries, gather_rows, scatter_rows = ctx.saved_tensors
        grouped_grad = grad_output
        if scatter_rows.numel():
            grouped_grad = grad_output.index_select(0, scatter_rows.to(torch.int64))
        grad_input = None
        if ctx.needs_input_grad[0]:
            grouped_dx = triton_routed_grouped_mm(
                grouped_grad.contiguous(), weight.transpose(-2, -1), boundaries,
                role="dx",
            )
            if gather_rows.numel():
                grad_input = sorted_gather_backward(
                    grouped_dx, gather_rows, ctx.input_rows
                )
            else:
                grad_input = grouped_dx
        grad_weight = None
        if ctx.needs_input_grad[1]:
            grad_weight = triton_grouped_dw(
                activation, grouped_grad.contiguous(), boundaries,
                groups=int(weight.shape[0]),
                gather_rows=gather_rows if gather_rows.numel() else None,
            )
        return grad_input, grad_weight, None, None, None


def routed_projection(
    activation: torch.Tensor,
    weight: torch.Tensor,
    boundaries: torch.Tensor,
    *,
    gather_rows: torch.Tensor | None = None,
    scatter_rows: torch.Tensor | None = None,
) -> torch.Tensor:
    from .routed_gemm_ops import routed_projection_op

    empty = torch.empty(0, dtype=torch.int64, device=activation.device)
    gather = gather_rows if gather_rows is not None else empty
    scatter = scatter_rows if scatter_rows is not None else empty
    rows = (
        gather.shape[0] if gather.numel() else
        scatter.shape[0] if scatter.numel() else activation.shape[0]
    )
    return routed_projection_op(
        activation, weight, boundaries,
        gather, scatter, rows,
    )


class _RoutedWeightedProjection(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any, activation, weight, boundaries, grouped_to_assignment,
        assignment_to_token, coefficients, token_rows, max_group_rows,
    ):
        grouped = triton_routed_grouped_mm(
            activation,
            weight,
            boundaries,
            max_group_rows=(None if int(max_group_rows) <= 0 else int(max_group_rows)),
        )
        output = _weighted_reduce(
            grouped, grouped_to_assignment, assignment_to_token, coefficients,
            int(token_rows),
        )
        ctx.save_for_backward(
            activation, weight, boundaries, grouped_to_assignment,
            assignment_to_token, coefficients, grouped,
        )
        ctx.max_group_rows = int(max_group_rows)
        return output

    @staticmethod
    def backward(ctx: Any, grad_output):
        (activation, weight, boundaries, grouped_to_assignment,
         assignment_to_token, coefficients, grouped) = ctx.saved_tensors
        assignment = grouped_to_assignment.to(torch.int64)
        token_for_grouped = assignment_to_token.index_select(0, assignment).to(torch.int64)
        coefficient_for_grouped = coefficients.reshape(-1).index_select(0, assignment)
        grouped_grad = grad_output.index_select(0, token_for_grouped)
        grouped_grad = grouped_grad * coefficient_for_grouped[:, None].to(grouped_grad.dtype)
        grad_input = triton_routed_grouped_mm(
            grouped_grad.contiguous(), weight.transpose(-2, -1), boundaries,
            role="dx",
            max_group_rows=(
                None if ctx.max_group_rows <= 0 else ctx.max_group_rows
            ),
        ) if ctx.needs_input_grad[0] else None
        grad_weight = None
        if ctx.needs_input_grad[1]:
            grad_weight = triton_grouped_dw(
                activation, grouped_grad.contiguous(), boundaries,
                groups=int(weight.shape[0]),
            )
        grad_coefficients = None
        if ctx.needs_input_grad[5]:
            contribution = (grouped.float() * grad_output.index_select(0, token_for_grouped).float()).sum(1)
            grad_coefficients = torch.zeros_like(coefficients).reshape(-1)
            grad_coefficients.index_copy_(0, assignment, contribution.to(coefficients.dtype))
            grad_coefficients = grad_coefficients.view_as(coefficients)
        return (
            grad_input, grad_weight, None, None, None, grad_coefficients, None, None
        )


def routed_weighted_projection(
    activation: torch.Tensor,
    weight: torch.Tensor,
    boundaries: torch.Tensor,
    *,
    grouped_to_assignment: torch.Tensor,
    assignment_to_token: torch.Tensor,
    coefficients: torch.Tensor,
    token_rows: int,
    max_group_rows: int | None = None,
) -> torch.Tensor:
    """Final projection plus routing-weighted token reduction with autograd."""
    rows = int(activation.shape[0]) if activation.ndim == 2 else -1
    if token_rows < 0:
        raise ValueError("token_rows must be non-negative")
    for name, mapping in (
        ("grouped_to_assignment", grouped_to_assignment),
        ("assignment_to_token", assignment_to_token),
    ):
        if mapping.ndim != 1:
            raise ValueError(f"{name} must be rank-1")
        if mapping.dtype not in (torch.int32, torch.int64):
            raise TypeError(f"{name} must have int32 or int64 dtype")
        if mapping.device != activation.device or not mapping.is_contiguous():
            raise ValueError(f"{name} must be contiguous on the operand device")
    if int(grouped_to_assignment.numel()) != rows:
        raise ValueError("grouped_to_assignment must contain one entry per routed row")
    if coefficients.device != activation.device:
        raise ValueError("routing coefficients must share the operand device")
    if not coefficients.is_contiguous():
        raise ValueError("routing coefficients must be contiguous")
    if int(coefficients.numel()) != int(assignment_to_token.numel()):
        raise ValueError("routing coefficients and assignment_to_token must have equal length")
    if rows:
        torch._assert_async(
            torch.all(
                (grouped_to_assignment >= 0)
                & (grouped_to_assignment < int(assignment_to_token.numel()))
            ),
            "grouped_to_assignment contains an out-of-range assignment index",
        )
    if assignment_to_token.numel():
        torch._assert_async(
            torch.all((assignment_to_token >= 0) & (assignment_to_token < token_rows)),
            "assignment_to_token contains an out-of-range token index",
        )
    return _RoutedWeightedProjection.apply(
        activation, weight, boundaries, grouped_to_assignment,
        assignment_to_token, coefficients, int(token_rows),
        0 if max_group_rows is None else int(max_group_rows),
    )
