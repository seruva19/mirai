"""Pre-run autotuning for Mirai's persistent grouped-GEMM kernels."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Iterable

if TYPE_CHECKING:
    import torch


@dataclass(frozen=True, order=True)
class GroupedGemmWarmupProblem:
    """One persistent grouped-GEMM autotune key and representative row count."""

    num_experts: int
    in_features: int
    out_features: int
    routed_rows: int

    def __post_init__(self) -> None:
        if min(self.num_experts, self.in_features, self.out_features, self.routed_rows) <= 0:
            raise ValueError("Grouped-GEMM warm-up dimensions must be positive.")


def grouped_gemm_warmup_problems(
    expert_tensor_specs: Iterable[object], *, routed_rows: int
) -> tuple[GroupedGemmWarmupProblem, ...]:
    """Derive unique forward keys from provider-owned expert tensor specs."""

    rows = int(routed_rows)
    if rows <= 0:
        raise ValueError("routed_rows must be positive.")
    problems: set[GroupedGemmWarmupProblem] = set()
    for spec in expert_tensor_specs:
        if not bool(getattr(spec, "routed", False)) or bool(getattr(spec, "router", False)):
            continue
        layout = tuple(getattr(spec, "layout", ()))
        shape = tuple(int(value) for value in getattr(spec, "shape", ()))
        if not {"expert", "out", "in"}.issubset(layout) or len(layout) != len(shape):
            continue
        dimensions = dict(zip(layout, shape))
        problems.add(
            GroupedGemmWarmupProblem(
                num_experts=dimensions["expert"],
                in_features=dimensions["in"],
                out_features=dimensions["out"],
                routed_rows=rows,
            )
        )
    return tuple(sorted(problems))


def warmup_persistent_grouped_gemm(
    problems: Iterable[GroupedGemmWarmupProblem],
    *,
    dtype=None,
    device=None,
    include_input_gradient: bool = True,
    empty_cache: bool = True,
) -> tuple[GroupedGemmWarmupProblem, ...]:
    """Populate Triton's cache before training activations consume device memory."""

    selected = tuple(dict.fromkeys(problems))
    if not selected:
        return ()

    import torch

    from mirai.vendors.qwen3_moe_fused import grouped_gemm_forward

    target = torch.device(device or "cuda")
    if target.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("Persistent grouped-GEMM warm-up requires CUDA.")
    target_dtype = dtype or torch.bfloat16
    for problem in selected:
        counts = torch.full(
            (problem.num_experts,),
            problem.routed_rows // problem.num_experts,
            device=target,
            dtype=torch.int32,
        )
        counts[: problem.routed_rows % problem.num_experts] += 1
        offsets = counts.cumsum(0, dtype=torch.int32)
        inputs = torch.empty(
            (problem.routed_rows, problem.in_features), device=target, dtype=target_dtype
        )
        weights = torch.empty(
            (problem.num_experts, problem.out_features, problem.in_features),
            device=target,
            dtype=target_dtype,
        )
        grouped_gemm_forward(inputs, weights, offsets)
        if include_input_gradient:
            output_gradient = torch.empty(
                (problem.routed_rows, problem.out_features),
                device=target,
                dtype=target_dtype,
            )
            grouped_gemm_forward(
                output_gradient,
                weights,
                offsets,
                target_dtype,
                transpose_w=True,
            )
            del output_gradient
        del counts, offsets, inputs, weights
        torch.cuda.synchronize(target)
        if empty_cache:
            torch.cuda.empty_cache()
    return selected


__all__ = [
    "GroupedGemmWarmupProblem",
    "grouped_gemm_warmup_problems",
    "warmup_persistent_grouped_gemm",
    "PackedGroupedGemmWarmupProblem",
    "build_skewed_and_sparse_ends",
    "warmup_persistent_packed_grouped_gemm",
]


PACKED_GROUPED_GEMM_FORMATS = frozenset({"nvfp4", "mxfp4", "int4", "fp8", "gguf_iq2", "gguf_iq3", "gguf_iq4"})


@dataclass(frozen=True)
class PackedGroupedGemmWarmupProblem:
    quant_format: str
    num_experts: int
    in_features: int
    out_features: int
    row_buckets: tuple[int, ...]
    include_transposed: bool = True
    transposed_storage: bool = False

    def __post_init__(self):
        if self.quant_format not in PACKED_GROUPED_GEMM_FORMATS:
            raise ValueError(f"Unsupported packed warmup format {self.quant_format!r}.")
        if min(self.num_experts, self.in_features, self.out_features) <= 0 or not self.row_buckets:
            raise ValueError("Packed warmup dimensions and row buckets must be positive.")
        if any(type(rows) is not int or rows <= 0 for rows in self.row_buckets):
            raise ValueError("Packed warmup row buckets must be positive integers.")


def build_skewed_and_sparse_ends(num_experts: int, total_rows: int, *, distribution: str, device: Any) -> torch.Tensor:
    """Build deterministic cumulative ends with a hot expert or inactive groups."""
    import torch

    if num_experts < 1 or total_rows < 0:
        raise ValueError("Expected positive expert count and nonnegative rows.")
    if distribution not in {"skewed", "sparse"}:
        raise ValueError("Packed warmup distribution must be skewed or sparse.")
    counts = [0] * num_experts
    if distribution == "sparse":
        active = min(total_rows, max(1, num_experts // 4))
        for index in range(active):
            counts[index * num_experts // active] = total_rows // active + (index < total_rows % active)
    elif num_experts == 1:
        counts[0] = total_rows
    else:
        counts[0] = (3 * total_rows + 2) // 4
        remaining = total_rows - counts[0]
        for index in range(1, num_experts - 1):
            count = (remaining + 1) // 2
            counts[index] = count
            remaining -= count
        counts[-1] = remaining
    return torch.tensor(counts, dtype=torch.int32, device=device).cumsum(0, dtype=torch.int32)


def _dummy_packed_fields(problem, device):
    import torch

    from mirai.core.models.compressed_weights.quantization.gguf_quant import GGUF_TYPE_SIZE, gguf_num_superblocks

    fmt = problem.quant_format
    elements = problem.in_features * problem.out_features
    groups = problem.num_experts
    if fmt == "fp8":
        rows, cols = problem.in_features, problem.out_features
        return (
            torch.zeros((groups, rows, cols), dtype=torch.uint8, device=device),
            torch.ones((groups, (rows + 127) // 128, (cols + 127) // 128), dtype=torch.float32, device=device),
        )
    if fmt in GGUF_TYPE_SIZE:
        return (torch.zeros((groups, gguf_num_superblocks(elements), GGUF_TYPE_SIZE[fmt]),
                            dtype=torch.uint8, device=device),)
    width = 16 if fmt == "nvfp4" else 32
    blocks = (elements + width - 1) // width
    codes = torch.zeros((groups, blocks, width // 2), dtype=torch.uint8, device=device)
    if fmt == "int4":
        return codes, torch.ones((groups, blocks), dtype=torch.float32, device=device)
    scale_code = 127 if fmt == "mxfp4" else 56
    return (codes, torch.full((groups, blocks), scale_code, dtype=torch.uint8, device=device),
            torch.ones(groups, dtype=torch.float32, device=device))


def warmup_persistent_packed_grouped_gemm(
    problems, *, distributions=("skewed", "sparse"), dtype=None, device=None, empty_cache=True, runner=None,
) -> dict[str, int]:
    """Tune persistent kernels before training, including frozen-weight transposes."""
    import torch

    problems = tuple(dict.fromkeys(problems))
    distributions = tuple(dict.fromkeys(distributions))
    if any(name not in {"skewed", "sparse"} for name in distributions):
        raise ValueError("Packed warmup distribution must be skewed or sparse.")
    stats = dict(problems=len(problems), launches=0, distributions=len(distributions))
    if not problems or not distributions:
        return stats
    target = torch.device(device or ("cpu" if runner is not None else "cuda"))
    if runner is None:
        if target.type != "cuda" or not torch.cuda.is_available():
            raise RuntimeError("Packed grouped-GEMM warmup requires CUDA.")

        from mirai.core.models.compressed_weights.quantization.grouped_fp4_triton import (
            grouped_fp4_projection,
            grouped_fp8_projection,
            grouped_gguf_projection,
            grouped_int4_projection,
        )

        def runner(problem, inputs, fields, ends, *, transposed, distribution):
            fmt = problem.quant_format
            options = dict(
                columns=problem.in_features if transposed else problem.out_features,
                max_group_rows=inputs.shape[0], persistent=True,
                tune=1 if distribution == "skewed" else 2,
            )
            if fmt in {"nvfp4", "mxfp4"}:
                return grouped_fp4_projection(
                    inputs, *fields, ends, transposed_storage=problem.transposed_storage != transposed,
                    format=fmt, **options,
                )
            if fmt == "fp8":
                return grouped_fp8_projection(inputs, *fields, ends, transposed=transposed, **options)
            if fmt == "int4":
                return grouped_int4_projection(inputs, *fields, ends, transposed=transposed, **options)
            return grouped_gguf_projection(inputs, *fields, ends, transposed=transposed, format=fmt, **options)

    for problem in problems:
        fields = _dummy_packed_fields(problem, target)
        for rows in problem.row_buckets:
            for distribution in distributions:
                ends = build_skewed_and_sparse_ends(problem.num_experts, rows, distribution=distribution, device=target)
                for transposed in ((False, True) if problem.include_transposed else (False,)):
                    width = problem.out_features if transposed else problem.in_features
                    x = torch.zeros((rows, width), device=target, dtype=dtype or torch.bfloat16)
                    runner(problem, x, fields, ends, transposed=transposed, distribution=distribution)
                    stats["launches"] += 1
        del fields
        if target.type == "cuda":
            torch.cuda.synchronize(target)
            if empty_cache:
                torch.cuda.empty_cache()
    return stats
