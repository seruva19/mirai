"""Measure single options, then extend the non-dominated training configurations."""
import argparse
from contextlib import nullcontext
from copy import deepcopy
import json
import math
import os
from pathlib import Path
import sys
import tempfile

import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mirai.config.loader import load_config_payload, tomllib
from mirai.config.schema import TrainingConfig, canonical_muon_quantization
from mirai.config.training_stack_profile import default_cache_path, model_signature
from mirai.core.training.runtime.contract import validate_training_runtime_config
from mirai.core.training.runtime.gpu_lease import acquire_gpu_lease, resolve_lease_lock_path
from mirai.core.training.runtime.stack_workload import (
    adapter_slots, cpu_sample, measure, supports_native_backward, weight_bank_bytes,
)

FEATURES = (
    {"training.expert_major_grad_accum": True},
    {"memory.moe_tile_skip_null_experts": True},
    {"memory.moe_permutation_elision": True},
    {"adapter.moe_adapter_basis_mode": "shared_a"},
    {"training.fused_dit_block": True},
    {"training.sparse_video_attention_train_mode": "sla"},
    {"memory.frozen_weight_backward_precision": "fp8_scaled_mm"},
    {"optimizer.zenflow_async_offload": True},
    {"memory.frozen_weight_backward_precision": "nvfp4_scaled_mm"},
    {"memory.dual_orientation_packed_backward": True},
    {"training.spatiotemporal_token_merge_mode": "static_patches",
     "training.spatiotemporal_token_merge_ratio": 0.125},
    {"training.spatiotemporal_token_merge_mode": "static_patches",
     "training.spatiotemporal_token_merge_ratio": 0.25},
    {"optimizer.type": "muon_8bit", "optimizer.muon_state_quantization": "int8"},
    {"optimizer.type": "muon_q4", "optimizer.muon_state_quantization": "int4"},
    {"memory.expert_prefetch_predictor_mode": "grouter"},
    {"memory.tape_sac_reload_cost_ms_per_gb": 40.0},
)
EXACT_FEATURES = frozenset({
    "memory.dual_orientation_packed_backward", "memory.expert_prefetch_predictor_mode",
    "memory.tape_sac_reload_cost_ms_per_gb",
    "training.expert_major_grad_accum", "memory.moe_tile_skip_null_experts",
    "memory.moe_permutation_elision", "training.fused_dit_block",
})
COSTS = ("step_ms", "peak_vram_mb", "h2d_mb")


def atomic(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf8", dir=path.parent, delete=False) as file:
        json.dump(data, file, indent=2, allow_nan=False)
    os.replace(file.name, path)


def sections(options):
    result = {}
    for dotted, value in options.items():
        name, key = dotted.split(".")
        result.setdefault(name, {})[key] = value
    return result


def gradient_cosine(reference, grad):
    # FP32 norm error on long adapter vectors can exceed the exact-parity tolerance.
    xy = xx = yy = 0.0
    for x, y in zip(reference.split(65536), grad.split(65536), strict=True):
        x, y = x.double(), y.double()
        xy += x.dot(y).item()
        xx += x.dot(x).item()
        yy += y.dot(y).item()
    return xy / max(math.sqrt(xx * yy), 1e-16)


def tune(raw, shape, device, threshold, *, user_raw=None):
    locks = raw if user_raw is None else user_raw

    def resolve(options):
        if raw.get("training", {}).get("training_stack_profile") == "exact_fast" and not options.keys() <= EXACT_FEATURES:
            return None
        payload = deepcopy(raw)
        explicit = locks.copy()
        for name, table in sections(options).items():
            section = payload.setdefault(name, {})
            locked = locks.get(name, {})
            if any(key in locked and locked[key] != value for key, value in table.items()):
                return None
            section.update(table)
            explicit[name] = locked | table
        try:
            cfg = TrainingConfig.from_dict(payload, user_raw=explicit)
            validate_training_runtime_config(cfg)
        except ValueError:
            return None
        precision = cfg.memory.frozen_weight_backward_precision
        if device.type == "cuda" and precision != "bf16" and not supports_native_backward(device, precision):
            return None
        effective = {}
        for bundle in FEATURES:
            for dotted, value in bundle.items():
                section, key = dotted.split(".")
                if getattr(getattr(cfg, section), key) == value:
                    effective[dotted] = value
        if "optimizer.type" in effective:
            effective["optimizer.muon_state_quantization"] = canonical_muon_quantization(
                cfg.optimizer.type, cfg.optimizer.muon_state_quantization
            )
        memory, training = cfg.memory, cfg.training
        if training.spatiotemporal_token_merge_ratio:
            effective["training.spatiotemporal_token_merge_ratio"] = training.spatiotemporal_token_merge_ratio
            if "training.spatiotemporal_token_merge_ratio" in options and not int(
                    shape[3] * training.spatiotemporal_token_merge_ratio):
                return None
        if memory.dual_orientation_packed_backward and memory.dual_orientation_host_budget_gib:
            budget = memory.dual_orientation_host_budget_gib
            if budget * 2**30 < weight_bank_bytes(shape, device):
                return None
            effective["memory.dual_orientation_host_budget_gib"] = budget
        if "memory.tape_sac_reload_cost_ms_per_gb" in options and not memory.tape_sac_layer_profile_path:
            return None
        if memory.tape_sac_layer_profile_path:
            effective["memory.tape_sac_layer_profile_path"] = memory.tape_sac_layer_profile_path
            effective["memory.tape_sac_reload_cost_ms_per_gb"] = memory.tape_sac_reload_cost_ms_per_gb
            effective["memory.tape_sac_budget_gib"] = memory.tape_sac_budget_gib
            effective["model.type"] = cfg.model.type
        return effective

    reference = None

    def trial(options, effective):
        nonlocal reference
        calls = {}
        if device.type == "cpu":
            ms, peak, traffic, grad = cpu_sample(shape, tuple(sorted(effective.items())))
        else:
            from mirai.core.moe.runtime.gemm import get_dx_kernel_call_counts

            before = get_dx_kernel_call_counts()
            ms, peak, traffic, grad = measure(device, shape, effective)
            calls = {key: count - before.get(key, 0) for key, count in get_dx_kernel_call_counts().items()
                     if count > before.get(key, 0)}
        if reference is None:
            reference = grad
        cosine = gradient_cosine(reference, grad)
        if not math.isfinite(cosine):
            raise ValueError(f"Non-finite gradients for {options}")
        return dict(overrides=options, step_ms=ms, peak_vram_mb=peak, h2d_mb=traffic,
                    grad_cos_sim=max(-1., min(1., cosine)) if options else 1.,
                    applicable=True, native_dx_calls=calls)

    seen = set()
    measured = set()

    def evaluate(options):
        identity = tuple(sorted(options.items()))
        if identity in seen:
            return None
        seen.add(identity)
        effective = resolve(options)
        if effective is None:
            return None
        workload = tuple(sorted(effective.items()))
        if workload in measured:
            return None
        measured.add(workload)
        return trial(options, effective)

    base = evaluate({})
    if base is None:
        raise ValueError("Incompatible baseline training configuration or device")
    singles = [base]
    for bundle in FEATURES:
        if (row := evaluate(bundle)) is not None:
            singles.append(row)

    def viable(row):
        return row["applicable"] and row["grad_cos_sim"] >= threshold

    def improves(row, other):
        return any(row[k] < other[k] for k in COSTS)

    seeds = [row for row in singles[1:] if viable(row) and improves(row, base)]
    frontier = [base, *seeds]

    def extend():
        for row in sorted(frontier, key=lambda row: (row["step_ms"], row["h2d_mb"])):
            for seed in seeds:
                left, right = row["overrides"], seed["overrides"]
                if left.keys().isdisjoint(right):
                    result = evaluate(left | right)
                    if result is not None:
                        return result
        return None

    joint = []
    while len(joint) < 10:
        result = extend()
        if result is None:
            break
        joint.append(result)
        if viable(result) and all(improves(result, row) for row in frontier):
            frontier.append(result)
    rows = list(filter(viable, singles + joint))
    if not rows:
        raise ValueError("No compatible training configuration")
    points = {
        "Exact-Parity": min((row for row in rows
                             if row["overrides"].keys() <= EXACT_FEATURES and row["grad_cos_sim"] >= 0.9999),
                            key=lambda row: (row["h2d_mb"], row["step_ms"])),
        "Min-VRAM": min(rows, key=lambda row: (row["peak_vram_mb"], row["h2d_mb"], row["step_ms"])),
        "Max-Speed": min(rows, key=lambda row: row["step_ms"]),
    }
    selected_point = "Max-Speed"
    selected = points[selected_point]["overrides"]
    snippets = {
        name: "\n".join(f"{key} = {json.dumps(value)}" for key, value in row["overrides"].items())
        for name, row in points.items()
    }
    return dict(phase1=singles, phase2=joint, pareto=points, shape=shape, adapter_slots=adapter_slots(*shape[:3]),
                evidence="cpu_reference" if device.type == "cpu" else "native_cuda",
                traffic="staged host payload" if device.type == "cpu" else "explicit H2D copies",
                selected_point=selected_point, selected=selected, toml_by_point=snippets,
                toml=snippets[selected_point]), selected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--config", type=Path)
    source.add_argument("--model-shape", help="width,experts,rank,tokens[,accumulation]")
    parser.add_argument("--grad-cos-min", type=float, default=0.999)
    parser.add_argument("--save-profile", type=Path, default=default_cache_path())
    parser.add_argument("--json-out", type=Path)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    device = torch.device(args.device)
    if device.type not in ("cpu", "cuda") or not 0 <= args.grad_cos_min <= 1:
        parser.error("Expected cpu or cuda and a gradient cosine floor in [0,1]")
    user_raw = {}
    if args.config:
        user_raw = tomllib.loads(args.config.read_text(encoding="utf-8"))
        raw = load_config_payload(args.config)
        _, width, experts = model_signature(raw.get("model", {}))
        cfg = TrainingConfig.from_dict(raw, user_raw=user_raw)
        shape = (width, experts, cfg.adapter.rank, max(128, (experts + 1) // 2),
                 cfg.training.gradient_accumulation)
    else:
        shape = tuple(map(int, args.model_shape.replace("x", ",").split(",")))
        if len(shape) == 4:
            shape += (4,)
    if len(shape) != 5 or min(shape) < 1 or shape[0] % 32 or shape[1] > 2 * shape[3]:
        parser.error("Use positive dimensions, width divisible by 32 and experts <= 2 * tokens")
    if not args.config:
        raw = {"training": {"gradient_accumulation": shape[4]}}
    if args.json_out and args.json_out.resolve() == args.save_profile.resolve():
        parser.error("Choose different paths for measurements and the profile")
    cuda = device.type == "cuda"
    lease = acquire_gpu_lease(lock_path=resolve_lease_lock_path(ROOT)) if cuda else nullcontext()
    threads = torch.get_num_threads()
    with lease, torch.cuda.device(device) if cuda else nullcontext():
        try:
            if not cuda:
                torch.set_num_threads(1)
            report, options = tune(raw, shape, device, args.grad_cos_min, user_raw=user_raw)
            key = torch.cuda.get_device_name(device) if cuda else "cpu"
        finally:
            if not cuda:
                torch.set_num_threads(threads)
            else:
                torch.cuda.empty_cache()
    cache = dict(device=key, model=raw.get("model", {}), overrides=options)
    atomic(args.save_profile, cache)
    if args.json_out:
        atomic(args.json_out, dict(report, device=key))
    print(report["toml"])


if __name__ == "__main__":
    main()
