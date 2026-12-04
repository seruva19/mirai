"""Lease-gated synthetic low-bit attention error, latency, and memory probe."""

from __future__ import annotations

import argparse
import importlib
import json
import math
from pathlib import Path
import statistics
import time

import torch
import torch.nn.functional as F

from mirai.core.models.attention_backends import attention_backend_status, dispatch_attention
from mirai.core.models.lowbit_dit_attention import register_lowbit_attention_kernel
from mirai.core.training.residency.memory import track_resource_peaks
from mirai.core.training.runtime.gpu_lease import acquire_gpu_lease, resolve_lease_lock_path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--backend", action="append", required=True,
                        choices=("vc_fp8", "mx_fp4", "mx_fp4_native_qk", "mx_fp4_sequence_v",
                                 "mx_fp4_sequence_v_native", "mx_fp4_sequence_v_triton_pnq",
                                 "mx_fp4_sequence_v_cuda",
                                 "vc_fp8_cuda", "mx_fp4_cuda",
                                 "nvfp4_vsqa", "nvfp4_vsqa_native_qk", "qk4v8_mpfa", "qk4v8_mpfa_native",
                                 "nvfp4_vsqa_cuda", "qk4v8_mpfa_cuda", "flash4", "sage2"))
    parser.add_argument("--provider-factory", default="", help="Explicit module:factory for a kernel provider.")
    parser.add_argument("--tokens", type=int, default=512)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--dim", type=int, default=128)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--iterations", type=int, default=10)
    parser.add_argument("--seed", type=int, default=2021)
    parser.add_argument("--vsqa-grid", type=int, nargs=3, metavar=("T", "H", "W"))
    parser.add_argument("--vsqa-cube", type=int, nargs=3, default=(1, 4, 4), metavar=("T", "H", "W"))
    parser.add_argument("--vsqa-sparsity", type=float, default=.9)
    args = parser.parse_args()
    if min(args.tokens, args.heads, args.dim, args.iterations) < 1 or args.warmup < 0:
        raise ValueError("shape and iterations must be positive; warmup must be nonnegative")
    if any(name.startswith("nvfp4_vsqa") for name in args.backend):
        if args.vsqa_grid is None or math.prod(args.vsqa_grid) != args.tokens:
            raise ValueError("VSQA probe grid must contain exactly --tokens positions")
    if args.vsqa_grid is not None and min(*args.vsqa_grid, *args.vsqa_cube) < 1:
        raise ValueError("VSQA probe grid and cube extents must be positive")
    with acquire_gpu_lease(lock_path=resolve_lease_lock_path(Path.cwd()), timeout_seconds=0.0):
        if args.provider_factory:
            module_name, separator, factory_name = args.provider_factory.partition(":")
            if not separator or not module_name or not factory_name:
                raise ValueError("provider factory must have the form module:factory")
            factory = getattr(importlib.import_module(module_name), factory_name)
            register_lowbit_attention_kernel(factory())
        run_probe(args)


def run_probe(args: argparse.Namespace) -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("this probe requires CUDA")
    device = torch.device("cuda")
    for backend in args.backend:
        status = attention_backend_status(backend, device=device)
        if not status.available:
            raise RuntimeError(f"{backend} unavailable: {status.reason}")
    generator = torch.Generator(device=device).manual_seed(args.seed)
    shape = (1, args.tokens, args.heads, args.dim)
    q, k, v = [torch.randn(shape, device=device, dtype=torch.bfloat16, generator=generator)
               for _ in range(3)]
    v[:, 0, :, :] *= 20
    vsqa = None
    if args.vsqa_grid is not None:
        from mirai.core.models.nvfp4_sparse_attention import VSQALayout, VSQARequest
        cubes = math.prod((size + extent - 1) // extent for size, extent in zip(args.vsqa_grid, args.vsqa_cube))
        layout = VSQALayout(tuple(args.vsqa_grid), tuple(args.vsqa_cube), "synthetic-probe", cubes)
        vsqa = VSQARequest(layout, args.vsqa_sparsity, torch.zeros_like(v), "synthetic-probe")
    with torch.inference_mode():
        dense = F.scaled_dot_product_attention(q.float().transpose(1, 2),
                                               k.float().transpose(1, 2),
                                               v.float().transpose(1, 2)).transpose(1, 2)
        results = []
        for backend in args.backend:
            def operation(backend=backend):
                return dispatch_attention(q, k, v, backend=backend, self_attention=True,
                                          vsqa=vsqa if backend.startswith("nvfp4_vsqa") else None)

            for _ in range(args.warmup):
                operation()
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            baseline = torch.cuda.memory_allocated()
            samples = []
            with track_resource_peaks(sample_interval_seconds=.02) as tracker:
                for index in range(args.iterations):
                    started = time.perf_counter()
                    output = operation()
                    torch.cuda.synchronize()
                    samples.append((time.perf_counter() - started) * 1000)
                    if index + 1 < args.iterations:
                        del output
            peak = torch.cuda.max_memory_allocated() - baseline
            delta = output.float() - dense
            scale = dense.square().mean().sqrt().clamp_min(1e-12)
            reference_metrics = {}
            if backend == "mx_fp4_sequence_v_cuda":
                reference = dispatch_attention(q, k, v, backend="mx_fp4_sequence_v")
                reference_delta = output.float() - reference.float()
                reference_scale = reference.float().square().mean().sqrt().clamp_min(1e-12)
                reference_metrics = {
                    "oracle_backend": "mx_fp4_sequence_v",
                    "max_abs_error_vs_sequence_v_reference": float(reference_delta.abs().max()),
                    "normalized_rmse_vs_sequence_v_reference": float(
                        reference_delta.square().mean().sqrt() / reference_scale
                    ),
                }
            results.append({
                "backend": backend,
                "execution": ("eager_reference" if backend in {"vc_fp8", "mx_fp4", "mx_fp4_sequence_v", "nvfp4_vsqa", "qk4v8_mpfa"}
                              else "native_qk_eager_reference_pv" if backend == "mx_fp4_native_qk"
                              else "native_qk_pv_eager_softmax" if backend == "mx_fp4_sequence_v_native"
                              else "native_sequence_v_triton_pnq" if backend == "mx_fp4_sequence_v_triton_pnq"
                              else "native_qk_eager_vsqa" if backend == "nvfp4_vsqa_native_qk"
                              else "native_qk_pv_eager_softmax" if backend == "qk4v8_mpfa_native"
                              else "native_kernel"),
                "median_ms": statistics.median(samples), "samples_ms": samples,
                "max_abs_error_vs_fp32_dense": float(delta.abs().max()),
                "normalized_rmse_vs_fp32_dense": float(delta.square().mean().sqrt() / scale),
                "incremental_peak_cuda_allocated_bytes": peak,
                "sampled_peak_process_rss_mb": tracker.snapshot()["tracked_process_peak_rss_mb"],
                **reference_metrics,
            })
            del output, delta
            if backend == "mx_fp4_sequence_v_cuda":
                del reference, reference_delta
        report = {"device": torch.cuda.get_device_name(device),
                  "capability": list(torch.cuda.get_device_capability(device)),
                  "torch": torch.__version__, "shape": shape, "dtype": "bfloat16",
                  "seed": args.seed, "value_outlier_multiplier": 20,
                  "warmup": args.warmup,
                  "iterations": args.iterations, "vsqa_grid": args.vsqa_grid,
                  "vsqa_cube": args.vsqa_cube if vsqa is not None else None,
                  "vsqa_sparsity": args.vsqa_sparsity if vsqa is not None else None,
                  "vsqa_gate": "synthetic_zero" if vsqa is not None else None, "results": results}
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
