"""Expand only absent atomic options before section parsing."""
import json
from pathlib import Path
import warnings

from .schema import _parse_memory, dual_orientation_error, canonical_muon_quantization, token_merge_error
from .schema import ConfigError, SCALED_MM_REQUIREMENTS, SHARED_A_INCOMPATIBLE_INITS, _expect_table, _parse_model


def default_cache_path():
    return Path.home() / ".cache" / "mirai" / "training_stack.json"


def device_key():
    import torch

    return torch.cuda.get_device_name() if torch.cuda.is_available() else "cpu"


FAMILY_DEFAULT_SHAPES = {
    "magi2-preview": (3072, 256),
    "lingbot-video": (2048, 128),
    "vidu-s3": (4096, 256),
    "agnes-video": (5120, 3),
}


def model_signature(model):
    """Keep absent dimensions distinct from explicitly small benchmark shapes."""
    family = str(model.get("type", "")).strip().lower().replace("_", "-")
    if family in FAMILY_DEFAULT_SHAPES:
        width, experts = FAMILY_DEFAULT_SHAPES[family]
        params = _expect_table("model.params", model.get("params", {}))
        model = {**model, "params": {"hidden_size": width, "num_experts": experts, **params}}
    parsed = _parse_model(model)
    return family, parsed.params.hidden_size, parsed.params.num_experts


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
            cached and model and model_signature(cached) != model_signature(_expect_table("model", model))
        ):
            raise ValueError("device/model mismatch")
        options = data["overrides"]
        if not isinstance(options, dict) or not options.keys() <= CACHE_KEYS:
            raise ValueError("invalid override keys")
        if "optimizer.type" in options and options["optimizer.type"] not in ("muon_8bit", "muon_q4"):
            raise ValueError("invalid cached optimizer type")
        return options
    except (ValueError, KeyError, TypeError, OSError) as exc:
        raise ConfigError(f"Invalid profile cache JSON: {exc}") from exc


CACHE_KEYS = {
    "training.fused_dit_block", "training.expert_major_grad_accum",
    "memory.moe_permutation_elision", "memory.moe_tile_skip_null_experts",
    "memory.frozen_weight_backward_precision", "training.sparse_video_attention_train_mode",
    "adapter.moe_adapter_basis_mode", "training.router_drift_control_weight",
    "optimizer.zenflow_async_offload", "optimizer.type", "optimizer.muon_state_quantization",
    "memory.dual_orientation_packed_backward", "memory.dual_orientation_host_budget_gib",
    "training.spatiotemporal_token_merge_mode", "training.spatiotemporal_token_merge_ratio",
    "memory.tape_sac_reload_cost_ms_per_gb", "memory.tape_sac_layer_profile_path",
    "memory.expert_prefetch_predictor_mode",
}


_PAIRS = (
    ("optimizer.type", "optimizer.muon_state_quantization"),
    ("training.spatiotemporal_token_merge_mode", "training.spatiotemporal_token_merge_ratio"),
    ("memory.dual_orientation_packed_backward", "memory.dual_orientation_host_budget_gib"),
    ("memory.tape_sac_reload_cost_ms_per_gb", "memory.tape_sac_layer_profile_path"),
)


def _apply_cache(result, options, locks):
    blocked = set()
    for dotted, value in options.items():
        section, key = dotted.split(".")
        explicit = locks.get(section, {})
        if key in explicit and explicit[key] != value:
            blocked.add(dotted)
    if options.get("training.spatiotemporal_token_merge_mode") == "static_patches" and _merge_blocked(result):
        blocked.add("training.spatiotemporal_token_merge_mode")
    if options.get("memory.dual_orientation_packed_backward") and _orientation_blocked(result):
        blocked.add("memory.dual_orientation_packed_backward")
    for pair in _PAIRS:
        if blocked.intersection(pair):
            blocked.update(pair)
    for dotted, value in options.items():
        section, key = dotted.split(".")
        if dotted not in blocked and key not in locks.get(section, {}):
            result[section][key] = value


def _merge_blocked(payload):
    policies = _expect_table("training.policy_options", payload["training"].get("policy_options", {}))
    return token_merge_error(_parse_model(payload.get("model", {})).params, {
        str(name).strip().lower(): _expect_table(str(name), options) for name, options in policies.items()
    })


def _orientation_blocked(payload):
    memory = _parse_memory(payload["memory"], _parse_model(payload.get("model", {})))
    return dual_orientation_error(memory, payload["training"].get("blocks_to_swap", 0),
                                  str(payload["adapter"].get("type")).strip().lower())


def expand_profile(payload, *, user_raw=None):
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
    if mode == "auto" or (cache and mode in ("balanced", "max_throughput")):
        options = _cached(cache, payload.get("model", {}))
        if options is not None:
            _apply_cache(result, options, payload if user_raw is None else user_raw)
            if mode == "auto":
                return result
        else:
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
    quant = str(m.get("frozen_weight_quantization")).strip().lower()
    if quant in ("nf4", "int8") and "dual_orientation_packed_backward" not in m:
        if not _orientation_blocked(result):
            m["dual_orientation_packed_backward"] = True
    if mode == "exact_fast":
        return result
    fast = mode == "max_throughput"
    if (not {"spatiotemporal_token_merge_mode", "spatiotemporal_token_merge_ratio"}.intersection(train)
            and not _merge_blocked(result)):
        train.update(spatiotemporal_token_merge_mode="static_patches",
                     spatiotemporal_token_merge_ratio=0.25 if fast else 0.125)
    if quant in ("fp8", "nvfp4"):
        precision = "nvfp4" if fast and quant == "nvfp4" else "fp8"
        allowed = ("", "auto", "sm120_fp8_dx") if precision == "fp8" else ("", "auto")
        if (str(m.get("moe_gemm_backend_dx", "")).strip().lower() in allowed
                and all(m.get(key, required) == required for key, required in SCALED_MM_REQUIREMENTS)):
            m.setdefault("frozen_weight_backward_precision", precision + "_scaled_mm")
    optimizer = str(o.get("type", "adamw")).strip().lower()
    if optimizer in ("muon_8bit", "muon_q4"):
        o.setdefault("muon_state_quantization", canonical_muon_quantization(optimizer, "none"))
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
