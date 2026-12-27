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
from mirai.config.schema import TrainingConfig
from mirai.config.training_stack_profile import default_cache_path
from mirai.core.training.runtime.contract import validate_training_runtime_config
from mirai.core.training.runtime.gpu_lease import acquire_gpu_lease, resolve_lease_lock_path
from mirai.core.training.runtime.stack_workload import cpu_sample, measure, supports_native_backward

FEATURES = {
    "training.expert_major_grad_accum": True,
    "memory.moe_tile_skip_null_experts": True,
    "memory.moe_permutation_elision": True,
    "adapter.moe_adapter_basis_mode": "shared_a",
    "training.fused_dit_block": True,
    "training.sparse_video_attention_train_mode": "sla",
    "memory.frozen_weight_backward_precision": "fp8_scaled_mm",
    "optimizer.zenflow_async_offload": True,
}
EXACT_FEATURES = frozenset({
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


def tune(raw, shape, device, threshold, *, user_raw=None):
    locks = raw if user_raw is None else user_raw

    def compatible(options):
        precision = options.get("memory.frozen_weight_backward_precision")
        if device.type == "cuda" and precision and not supports_native_backward(device, precision):
            return False
        payload = deepcopy(raw)
        for name, table in sections(options).items():
            section = payload.setdefault(name, {})
            explicit = locks.get(name, {})
            if any(key in explicit and explicit[key] != value for key, value in table.items()):
                return False
            section.update(table)
        try:
            validate_training_runtime_config(TrainingConfig.from_dict(payload))
        except ValueError:
            return False
        return True

    reference = None

    def trial(options):
        nonlocal reference
        if device.type == "cpu":
            ms, peak, traffic, grad = cpu_sample(shape, tuple(sorted(options.items())))
        else:
            ms, peak, traffic, grad = measure(device, shape, options)
        if reference is None:
            reference = grad
        cosine = torch.nn.functional.cosine_similarity(reference, grad, dim=0).item()
        if not math.isfinite(cosine):
            raise ValueError(f"Non-finite gradients for {options}")
        return dict(overrides=options, step_ms=ms, peak_vram_mb=peak, h2d_mb=traffic,
                    grad_cos_sim=max(-1., min(1., cosine)) if options else 1.,
                    applicable=compatible(options))

    base = trial({})
    singles = [base] + [trial({k: v}) for k, v in FEATURES.items()]

    def viable(row):
        return row["applicable"] and row["grad_cos_sim"] >= threshold

    def improves(row, other):
        return any(row[k] < other[k] for k in COSTS)

    seeds = [row for row in singles[1:] if viable(row) and improves(row, base)]
    frontier = [base, *seeds]
    seen = set()
    joint = []
    while len(joint) < 10:
        candidates = sorted(frontier, key=lambda row: (row["step_ms"], row["h2d_mb"]))
        options = next((merged for row in candidates for seed in seeds
                        if len(merged := row["overrides"] | seed["overrides"]) > 1
                        and frozenset(merged) not in seen and compatible(merged)), None)
        if not options:
            break
        seen.add(frozenset(options))
        result = trial(options)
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
    selected = points["Max-Speed"]["overrides"] or points["Exact-Parity"]["overrides"]
    snippet = "\n".join(f"{key} = {json.dumps(value)}" for key, value in selected.items())
    return dict(phase1=singles, phase2=joint, pareto=points, shape=shape,
                traffic="staged host payload" if device.type == "cpu" else "explicit H2D copies",
                toml=snippet or '[training]\ntraining_stack_profile = "off"'), selected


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
        cfg = TrainingConfig.from_dict(raw)
        params = cfg.model.params
        shape = (params.hidden_size, params.num_experts, cfg.adapter.rank, 128, cfg.training.gradient_accumulation)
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
