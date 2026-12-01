"""Synthetic CUDA retained-mass attention latency and memory probe."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import statistics
import time

import torch

from mirai.core.inference.sparse_cache_coupling import SparseCacheCoupling, SparseCachePolicy
from mirai.core.models.attention_backends import dispatch_attention
from mirai.core.models.basa_attention import BasaLayout, BasaSample
from mirai.core.training.residency.memory import track_resource_peaks
from mirai.core.training.runtime.gpu_lease import acquire_gpu_lease, resolve_lease_lock_path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tokens", type=int, default=2048)
    parser.add_argument("--heads", type=int, default=8)
    parser.add_argument("--head-dim", type=int, default=64)
    parser.add_argument("--block-size", type=int, default=128)
    parser.add_argument("--mass", type=float, default=0.99)
    parser.add_argument("--backend", default="auto")
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--iterations", type=int, default=10)
    args = parser.parse_args()
    with acquire_gpu_lease(lock_path=resolve_lease_lock_path(Path.cwd()), timeout_seconds=0.0):
        run_probe(args)


def run_probe(args):
    if not torch.cuda.is_available():
        raise RuntimeError("This probe requires a CUDA device.")
    if min(args.tokens, args.heads, args.head_dim, args.block_size, args.iterations) < 1 or args.warmup < 0:
        raise ValueError("Token, head, block and iteration counts must be positive.")
    if not 0 < args.mass < 1:
        raise ValueError("This sparse probe requires retained mass strictly between 0 and 1.")
    torch.manual_seed(29)
    device = torch.device("cuda")
    q, k, v = [torch.randn(args.tokens, args.heads, args.head_dim, device=device, dtype=torch.bfloat16)
               for _ in range(3)]
    tokens = torch.arange(args.tokens, device=device)
    empty = tokens[:0]
    layout = BasaLayout((BasaSample(tokens, empty, empty, (1, 1, args.tokens)),), args.tokens)
    policy = SparseCachePolicy(mode="losa", mass=args.mass, block_size=args.block_size)
    controller = SparseCacheCoupling(policy)

    def dense():
        return dispatch_attention(q[None], k[None], v[None], backend=args.backend).squeeze(0)

    def forward():
        result = controller.attention(q, k, v, layout=layout, layer=0, backend=args.backend)
        return dense() if result is None else result

    def anchor():
        controller.reset()
        return controller.predict("cond", forward)

    def sparse():
        return controller.predict("cond", forward)

    def measure(operation):
        for _ in range(args.warmup):
            operation()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        baseline = torch.cuda.memory_allocated()
        elapsed = []
        with track_resource_peaks(sample_interval_seconds=0.02) as tracker:
            for _ in range(args.iterations):
                start = time.perf_counter()
                operation()
                torch.cuda.synchronize()
                elapsed.append((time.perf_counter() - start) * 1000)
        return {"median_ms": statistics.median(elapsed), "samples_ms": elapsed,
                "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(),
                "incremental_peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated() - baseline,
                "sampled_peak_process_rss_mb": tracker.snapshot()["tracked_process_peak_rss_mb"]}

    with torch.inference_mode():
        dense_metrics = measure(dense)
        anchor_metrics = measure(anchor)
        reference = dense()
        candidate = sparse()
        sparse_metrics = measure(sparse)
        mask = controller._branches["cond"].masks[0]
        retained = sum(len(selected) for block in mask.blocks for selected in block.selected)
        possible = sum(len(block.keys) * len(block.selected) for block in mask.blocks)
        index_tensors = [tensor for pair in mask.indices for tensor in pair]
        index_tensors.extend(block.queries for block in mask.blocks)
        index_tensors.extend(tensor for block in mask.blocks for tensor in block.keys)
        storages = {tensor.untyped_storage().data_ptr(): tensor.untyped_storage().nbytes()
                    for tensor in index_tensors}
        result = {"device": torch.cuda.get_device_name(device), "torch": torch.__version__,
                  "tokens": args.tokens, "heads": args.heads, "head_dim": args.head_dim,
                  "block_size": args.block_size, "mass": args.mass, "backend": args.backend,
                  "warmup": args.warmup, "iterations": args.iterations,
                  "retained_blocks": retained, "possible_blocks": possible,
                  "persistent_index_tensor_bytes": sum(storages.values()),
                  "max_abs_error": float((candidate.float() - reference.float()).abs().max()),
                  "relative_l2_error": float((candidate.float() - reference.float()).norm()
                                             / reference.float().norm().clamp_min(1e-6)),
                  "dense": dense_metrics, "anchor": anchor_metrics, "sparse": sparse_metrics}
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
