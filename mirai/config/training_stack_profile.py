"""Expand only absent atomic options before section parsing."""
import json
from pathlib import Path
import warnings

from .schema import ConfigError, SCALED_MM_REQUIREMENTS, SHARED_A_INCOMPATIBLE_INITS, _expect_table, _parse_model


def default_cache_path():
    return Path.home() / ".cache" / "mirai" / "training_stack.json"


def device_key():
    import torch

    return torch.cuda.get_device_name() if torch.cuda.is_available() else "cpu"


def _signature(model):
    parsed = _parse_model(model)
    return parsed.type.strip().lower(), parsed.params.hidden_size, parsed.params.num_experts


def _cached(path, model):
    file = Path(path) if path else default_cache_path()
    if not file.exists():
        if path:
            raise ConfigError(f"Profile cache missing: {file}")
        warnings.warn("No training stack cache, using exact_fast", stacklevel=3)
        return None
    try:
        data = json.loads(file.read_text(encoding="utf-8"))
        if not isinstance(data, dict) or not isinstance(data.get("model", {}), dict):
            raise ValueError("expected profile and model objects")
        cached = data.get("model")
        if data["device"] not in ("cpu", device_key()) or (
            cached and model and _signature(cached) != _signature(_expect_table("model", model))
        ):
            raise ValueError("device/model mismatch")
        options = data["overrides"]
        if not isinstance(options, dict) or not options.keys() <= CACHE_KEYS:
            raise ValueError("invalid override keys")
        return options
    except (ValueError, KeyError, TypeError, OSError) as exc:
        raise ConfigError(f"Invalid profile cache JSON: {exc}") from exc


CACHE_KEYS = {
    "training.fused_dit_block", "training.expert_major_grad_accum",
    "memory.moe_permutation_elision", "memory.moe_tile_skip_null_experts",
    "memory.frozen_weight_backward_precision", "training.sparse_video_attention_train_mode",
    "adapter.moe_adapter_basis_mode", "training.router_drift_control_weight",
    "optimizer.zenflow_async_offload",
}


def expand_profile(payload):
    t = _expect_table("training", payload.get("training", {}))
    mode = t.get("training_stack_profile", "off")
    cache = t.get("training_stack_profile_cache", "")
    if not isinstance(cache, str):
        raise ConfigError("training.training_stack_profile_cache must be a path string.")
    if mode == "off":
        return payload
    if mode not in ("exact_fast", "balanced", "max_throughput", "auto"):
        raise ConfigError("training_stack_profile must be off, exact_fast, balanced, max_throughput or auto.")
    result = payload.copy()
    for name in ("training", "adapter", "optimizer", "memory"):
        result[name] = _expect_table(name, payload.get(name, {})).copy()
    a, o, m = result["adapter"], result["optimizer"], result["memory"]
    if mode == "auto":
        options = _cached(cache, payload.get("model", {}))
        if options is not None:
            for dotted, value in options.items():
                section, key = dotted.split(".")
                result[section].setdefault(key, value)
            return result
        mode = "exact_fast"
    train = result["training"]
    train.setdefault("fused_dit_block", True)
    m.setdefault("moe_permutation_elision", True)
    m.setdefault("moe_tile_skip_null_experts", True)
    count = t.get("gradient_accumulation", 1)
    sequential = str(t.get("grad_accum_schedule", "sequential")).strip().lower() == "sequential"
    if (isinstance(count, int) and count > 1 and sequential
            and str(t.get("fp4_training_recipe", "off")).strip().lower() == "off"):
        train.setdefault("expert_major_grad_accum", True)
    if mode == "exact_fast":
        return result
    fast = mode == "max_throughput"
    quant = str(m.get("frozen_weight_quantization")).strip().lower()
    if quant in ("fp8", "nvfp4"):
        precision = "nvfp4" if fast and quant == "nvfp4" else "fp8"
        allowed = ("", "auto", "sm120_fp8_dx") if precision == "fp8" else ("", "auto")
        if (str(m.get("moe_gemm_backend_dx", "")).strip().lower() in allowed
                and all(m.get(key, required) == required for key, required in SCALED_MM_REQUIREMENTS)):
            m.setdefault("frozen_weight_backward_precision", precision + "_scaled_mm")
    optimizer = str(o.get("type", "adamw")).strip().lower()
    if (str(a.get("type")).strip().lower() != "selected_expert" and not a.get("use_lora_fa") and not a.get("use_dora")
            and str(a.get("lora_init")).strip().lower() not in SHARED_A_INCOMPATIBLE_INITS
            and not optimizer.startswith(("lora_pro", "lora_muon"))):
        a.setdefault("moe_adapter_basis_mode", "shared_a")
    if sequential and a.get("train_router") is True:
        train.setdefault("router_drift_control_weight", 0.01)
    if (t.get("optimizer_cpu_offload") and optimizer == "adamw"
            and not o.get("in_backward_expert_step") and not o.get("stochastic_rounding")):
        o.setdefault("zenflow_async_offload", True)
    if fast and not t.get("lazy_sparse_attention_backward") and not t.get("maskdit_mask_ratio"):
        train.setdefault("sparse_video_attention_train_mode", "sla")
    return result
