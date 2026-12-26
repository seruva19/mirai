"""Family-owned LoRA adapters for the Vidu-S3 denoiser."""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F

from mirai.core.models.adapters.lora_initialization import (
    initialize_lora_a,
    validate_lora_initializer,
)
from mirai.core.models.adapters.lora_parameter_dropout import (
    apply_lora_parameter_dropout,
    validate_lora_parameter_dropout,
)
from mirai.core.models.compressed_weights.execution.active_expert_lora import ActiveExpertLoRA

from .backbone import ViduS3MoEBackbone, _FloatExperts
from .ops import (
    GroupedNVFP4MLP,
    NVFP4Linear,
    SignMagW4A8Linear,
    TP4EmulatedGroupedW4A8MLP,
    TP4EmulatedRouter,
    TP4EmulatedW4A8Linear,
    _FP32ScaleModule,
    _SegmentedLinear,
)

_ATTENTION = ("x_qkv", "x_proj", "c_qkv", "c_proj")
_DENSE = (*_ATTENTION, "linear_fc1", "linear_fc2")
VIDU_S3_ADAPTER_PRESETS = {
    "attention_only": _ATTENTION,
    "attention_and_dense": _DENSE,
    "all_with_experts": (*_DENSE, "experts"),
}
_LINEAGE_KEY = "__mirai_adapter_lineage__"


@dataclass(frozen=True)
class ViduS3AdapterSpec:
    rank: int
    alpha: float
    target_preset: str
    target_modules: tuple[str, ...] | None
    train_router: bool
    init: str
    use_rslora: bool
    adapter_dtype: torch.dtype | None


def _adapter_dtype(device, dtype):
    if dtype is None:
        return torch.bfloat16 if device.type == "cuda" else torch.float32
    if not isinstance(dtype, torch.dtype) or not dtype.is_floating_point:
        raise ValueError("adapter_dtype must be a floating-point torch dtype")
    return dtype


def _factors(in_features, out_features, rank, init, device, dtype):
    a = nn.Parameter(torch.empty(rank, in_features, device=device, dtype=dtype))
    initialize_lora_a(a, init)
    return a, nn.Parameter(torch.zeros(out_features, rank, device=device, dtype=dtype))


def _rank_dropout(value):
    value = float(value)
    if not 0.0 <= value <= 1.0:
        raise ValueError("rank_dropout must be in [0, 1]")
    return value


class _LoRA(_FP32ScaleModule):
    _fp32_buffers = ("lora_alpha",)

    def __init__(self, base_layer, rank, alpha, use_rslora, device):
        super().__init__()
        self.base_layer = base_layer.requires_grad_(False)
        self.rank = rank
        self.use_rslora = use_rslora
        self.runtime_scale = 1.0
        self.rank_dropout = 0.0
        self.lora_parameter_dropout = 0.0
        self.register_buffer("lora_alpha", torch.tensor(alpha, device=device, dtype=torch.float32))

    def set_lora_scale(self, scale: float):
        self.runtime_scale = float(scale)

    def set_rank_dropout(self, dropout: float):
        self.rank_dropout = _rank_dropout(dropout)

    def set_lora_parameter_dropout(self, dropout: float):
        self.lora_parameter_dropout = validate_lora_parameter_dropout(dropout)

    def _scale(self):
        divisor = math.sqrt(self.rank) if self.use_rslora else self.rank
        return self.lora_alpha * (self.runtime_scale / divisor)

    def _drop_factors(self, a, b):
        return apply_lora_parameter_dropout(
            a,
            b,
            probability=self.lora_parameter_dropout,
            training=self.training,
        )


class ViduS3LoRALinear(_LoRA):
    def __init__(
        self,
        base_layer,
        *,
        rank,
        alpha,
        init="kaiming",
        use_rslora=False,
        adapter_dtype=None,
    ):
        device = (
            base_layer.weight.device
            if isinstance(base_layer, nn.Linear)
            else next(base_layer.buffers()).device
        )
        super().__init__(base_layer, rank, alpha, use_rslora, device)
        self.tp_size = int(getattr(base_layer, "tp_size", 1))
        self.in_physical = int(base_layer.in_features)
        self.out_physical = int(base_layer.out_features)
        self.in_logical = int(getattr(base_layer, "logical_in_features", self.in_physical))
        self.out_logical = int(getattr(base_layer, "logical_out_features", self.out_physical))
        self.lora_a, self.lora_b = _factors(
            self.in_logical,
            self.out_logical,
            rank,
            init,
            device,
            _adapter_dtype(device, adapter_dtype),
        )

    @property
    def weight(self):
        return self.base_layer.weight

    def forward(self, x, *args, **kwargs):
        out = self.base_layer(x, *args, **kwargs)
        if self.runtime_scale == 0.0:
            return out
        a, b = self._drop_factors(self.lora_a, self.lora_b)
        inp = x
        if self.in_logical < self.in_physical:
            physical_shard = self.in_physical // self.tp_size
            logical_shard = self.in_logical // self.tp_size
            inp = inp.reshape(*inp.shape[:-1], self.tp_size, physical_shard)[..., :logical_shard]
            inp = inp.reshape(*x.shape[:-1], self.in_logical)
        value = F.dropout(inp.to(a.dtype), self.rank_dropout, self.training)
        delta = F.linear(F.linear(value, a), b) * self._scale()
        if self.out_logical < self.out_physical:
            physical_shard = self.out_physical // self.tp_size
            logical_shard = self.out_logical // self.tp_size
            pad_width = physical_shard - logical_shard
            delta = F.pad(
                delta.reshape(*delta.shape[:-1], self.tp_size, logical_shard),
                (0, pad_width),
            ).reshape(*delta.shape[:-1], self.out_physical)
        return out + delta.to(out.dtype)


class ViduS3RouterLoRA(_LoRA):
    def __init__(
        self,
        base_layer,
        *,
        rank,
        alpha,
        init="kaiming",
        use_rslora=False,
        adapter_dtype=None,
    ):
        proj = base_layer.proj_r[0]
        device = proj.weight.device
        super().__init__(base_layer, rank, alpha, use_rslora, device)
        dtype = _adapter_dtype(device, adapter_dtype)
        self.router_hidden = proj.out_features
        width = self.router_hidden * len(base_layer.proj_r)
        self.proj_lora_a, self.proj_lora_b = _factors(
            proj.in_features,
            width,
            rank,
            init,
            device,
            dtype,
        )
        self.gate_lora_a, self.gate_lora_b = _factors(
            width,
            base_layer.expert_bias.numel(),
            rank,
            init,
            device,
            dtype,
        )

    def forward(self, x):
        base = self.base_layer
        if self.runtime_scale == 0.0:
            return base(x)
        with torch.autocast(device_type=x.device.type, enabled=False):
            proj_a, proj_b = self._drop_factors(self.proj_lora_a, self.proj_lora_b)
            gate_a, gate_b = self._drop_factors(self.gate_lora_a, self.gate_lora_b)
            scale = self._scale()
            z_proj = F.linear(
                F.dropout(x.to(proj_a.dtype), self.rank_dropout, self.training), proj_a
            )
            logits = 0
            z_gate = 0
            for i, (proj, gate) in enumerate(zip(base.proj_r, base.gate_r)):
                part = slice(i * self.router_hidden, (i + 1) * self.router_hidden)
                h = F.linear(x.to(proj.weight.dtype), proj.weight.detach())
                delta = F.linear(z_proj, proj_b[part]).float() * scale
                act = F.gelu(h.float() + delta)
                if h.dtype != torch.float32:
                    # Preserve the rounded base activation while retaining the FP32 update.
                    base_act = F.gelu(h).float() + (act - F.gelu(h.float()))
                    act = torch.where(delta == 0, base_act, act)
                logits = logits + F.linear(act, gate.detach().float())
                value = F.dropout(act.to(gate_a.dtype), self.rank_dropout, self.training)
                z_gate = z_gate + F.linear(value, gate_a[:, part])
            logits = logits + F.linear(z_gate, gate_b).float() * scale
        scores = logits.sigmoid()
        indices = torch.topk(scores + base.expert_bias, base.top_k, dim=-1).indices
        weights = scores.gather(-1, indices)
        return indices, weights / weights.sum(dim=-1, keepdim=True).clamp_min(1e-6), logits


class ViduS3ExpertLoRA(nn.Module):
    """Share FC1 A and FC2 B across TP shards of each routed expert."""

    def __init__(
        self,
        base_layer,
        *,
        rank,
        alpha,
        init="kaiming",
        use_rslora=False,
        adapter_dtype=None,
    ):
        super().__init__()
        self.base_layer = base_layer.requires_grad_(False)
        if isinstance(base_layer, TP4EmulatedGroupedW4A8MLP):
            first = base_layer.shards[0].fc1
            experts, hidden = first.num_experts, first.in_features
            local = base_layer.logical_local_hidden
            padded_local = base_layer.padded_local_hidden
            shards, device = len(base_layer.shards), first.qweight.device
        elif isinstance(base_layer, GroupedNVFP4MLP):
            experts = base_layer.num_experts
            local = base_layer.expert_hidden_dim
            padded_local = local
            hidden = base_layer.hidden_size
            shards, device = 1, base_layer.fc1_codes.device
        else:
            experts, local, hidden = base_layer.fc1.shape
            padded_local = local
            shards, device = 1, base_layer.fc1.device
        self.local_hidden = local
        self.padded_local_hidden = padded_local
        self.fc1_lora = ActiveExpertLoRA(
            adapter_name="fc1",
            num_experts=experts,
            in_features=hidden,
            out_features=shards * local,
            rank=rank,
            alpha=alpha,
            init=init,
            use_rslora=use_rslora,
        )
        self.fc2_lora = ActiveExpertLoRA(
            adapter_name="fc2",
            num_experts=experts,
            in_features=shards * local,
            out_features=hidden,
            rank=rank,
            alpha=alpha,
            init=init,
            use_rslora=use_rslora,
        )
        dtype = _adapter_dtype(device, adapter_dtype)
        for adapter in (self.fc1_lora, self.fc2_lora):
            adapter.lora_a = nn.Parameter(adapter.lora_a.detach().to(device=device, dtype=dtype))
            adapter.lora_b = nn.Parameter(adapter.lora_b.detach().to(device=device, dtype=dtype))
            adapter.to(device=device)

    def set_lora_scale(self, scale: float):
        self.fc1_lora.set_lora_scale(scale)
        self.fc2_lora.set_lora_scale(scale)

    def set_rank_dropout(self, dropout: float):
        self.fc1_lora.set_rank_dropout(_rank_dropout(dropout))
        self.fc2_lora.set_rank_dropout(dropout)

    def set_lora_parameter_dropout(self, dropout: float):
        self.fc1_lora.set_lora_parameter_dropout(dropout)
        self.fc2_lora.set_lora_parameter_dropout(dropout)

    def forward(self, x, indices, weights, **kwargs):
        if self.fc1_lora._lora_scale == self.fc2_lora._lora_scale == 0.0:
            return self.base_layer(x, indices, weights, **kwargs)
        return self.base_layer(x, indices, weights, adapter=self._adapt, **kwargs)

    def _adapt(
        self,
        routed,
        projections,
        *,
        projection_args=(),
        host_segments=None,
        device_schedule=None,
    ):
        row_experts = None
        if device_schedule is not None:
            row_experts, *schedule = device_schedule

            def project(x, weight):
                return _SegmentedLinear.apply(x, weight, *schedule)
        else:
            ids, bounds = host_segments

            def project(x, weight):
                with torch.autocast(device_type=x.device.type, enabled=False):
                    return torch.cat(
                        [
                            F.linear(x[start:stop], weight[expert])
                            for expert, start, stop in zip(ids, bounds, bounds[1:])
                        ]
                    )

        def factors(adapter):
            return apply_lora_parameter_dropout(
                adapter.lora_a,
                adapter.lora_b,
                probability=adapter._lora_parameter_dropout,
                training=adapter.training,
            )

        def input_projection(x, a, adapter):
            value = F.dropout(x.to(a.dtype), adapter._rank_dropout, adapter.training)
            return project(value, a)

        def output_projection(z, b, adapter):
            divisor = math.sqrt(adapter.rank) if adapter.use_rslora else adapter.rank
            scale = adapter.lora_alpha * (
                adapter._lora_scale * adapter._rank_schedule_scale / divisor
            )
            out = project(z, b) * scale
            if row_experts is None:
                mask = torch.cat(
                    [
                        adapter.active_expert_mask[expert].expand(stop - start)
                        for expert, start, stop in zip(ids, bounds, bounds[1:])
                    ]
                )
            else:
                mask = adapter.active_expert_mask.index_select(0, row_experts)
            return out * mask.to(out.dtype).unsqueeze(-1)

        first, second = self.fc1_lora, self.fc2_lora
        a1, b1 = factors(first)
        a2, b2 = factors(second)
        z1 = first._apply_timestep_rank_mask(input_projection(routed, a1, first))
        result = 0
        z2 = 0
        for i, (fc1, fc2) in enumerate(projections):
            part = slice(i * self.local_hidden, (i + 1) * self.local_hidden)
            pre = fc1(routed, *projection_args)
            fc1_delta = output_projection(z1, b1[:, part], first).to(pre.dtype)
            if self.local_hidden < self.padded_local_hidden:
                padded_delta = F.pad(fc1_delta, (0, self.padded_local_hidden - self.local_hidden))
                act = F.gelu(pre + padded_delta)
                valid = act[..., : self.local_hidden]
            else:
                act = F.gelu(pre + fc1_delta)
                valid = act
            result = result + fc2(act, *projection_args)
            z2 = z2 + input_projection(valid, a2[..., part], second)
        delta = output_projection(second._apply_timestep_rank_mask(z2), b2, second)
        return result + delta.to(result.dtype)


_ADAPTER_TYPES = (ViduS3LoRALinear, ViduS3ExpertLoRA, ViduS3RouterLoRA)


def inject_vidu_s3_qlora(
    backbone: ViduS3MoEBackbone,
    *,
    rank: int = 8,
    alpha: float | None = None,
    target_preset: str = "attention_and_dense",
    target_modules: Sequence[str] | None = None,
    train_router: bool = False,
    init: str = "kaiming",
    use_rslora: bool = False,
    adapter_dtype: torch.dtype | None = None,
) -> ViduS3AdapterSpec:
    if target_preset not in VIDU_S3_ADAPTER_PRESETS:
        raise ValueError(f"Unknown Vidu-S3 adapter preset: {target_preset!r}")
    if isinstance(rank, bool) or not isinstance(rank, int) or rank <= 0:
        raise ValueError("Vidu-S3 adapter rank must be a positive integer")
    alpha = float(rank if alpha is None else alpha)
    if not math.isfinite(alpha) or not 0.0 < alpha <= torch.finfo(torch.float32).max:
        raise ValueError("Vidu-S3 adapter alpha must be positive and representable in float32")
    init = validate_lora_initializer(init)
    _adapter_dtype(torch.device("cpu"), adapter_dtype)
    if isinstance(target_modules, str):
        raise ValueError("target_modules must be a sequence of module names")
    explicit = None if target_modules is None else tuple(target_modules)
    targets = VIDU_S3_ADAPTER_PRESETS[target_preset] if explicit is None else explicit
    if not targets or any(
        not isinstance(target, str) or not all(target.split(".")) for target in targets
    ):
        raise ValueError("Vidu-S3 adapter targets must be nonempty module names")
    if any(iter_vidu_s3_adapter_modules(backbone)):
        raise ValueError("Vidu-S3 adapters have already been injected")
    matches = []
    matched_targets = set()
    for name, module in backbone.named_modules():
        selected = {t for t in targets if name == t or name.endswith("." + t)}
        if isinstance(module, TP4EmulatedRouter) and (train_router or selected):
            wrapper = ViduS3RouterLoRA
        elif selected and isinstance(module, (TP4EmulatedGroupedW4A8MLP, GroupedNVFP4MLP, _FloatExperts)):
            wrapper = ViduS3ExpertLoRA
        elif selected and isinstance(
            module, (SignMagW4A8Linear, TP4EmulatedW4A8Linear, NVFP4Linear, nn.Linear)
        ):
            wrapper = ViduS3LoRALinear
        else:
            continue
        matched_targets.update(selected)
        matches.append((name, module, wrapper))
    if not matches or (explicit is not None and set(explicit) - matched_targets):
        raise ValueError(f"Vidu-S3 adapter targets did not match supported modules: {targets!r}")
    if any(name.startswith(other + ".") for name, _, _ in matches for other, _, _ in matches):
        raise ValueError("Vidu-S3 adapter targets must not overlap")
    backbone.requires_grad_(False)
    for name, module, wrapper in matches:
        parent, _, leaf = name.rpartition(".")
        replacement = wrapper(
            module,
            rank=rank,
            alpha=alpha,
            init=init,
            use_rslora=use_rslora,
            adapter_dtype=adapter_dtype,
        )
        setattr(backbone.get_submodule(parent), leaf, replacement.train(module.training))
    return ViduS3AdapterSpec(
        rank, alpha, target_preset, explicit, train_router, init, use_rslora, adapter_dtype
    )


def iter_vidu_s3_adapter_modules(backbone):
    return (module for module in backbone.modules() if isinstance(module, _ADAPTER_TYPES))


def remove_vidu_s3_qlora(backbone: ViduS3MoEBackbone) -> None:
    wrapped = [
        (name, module)
        for name, module in backbone.named_modules()
        if isinstance(module, _ADAPTER_TYPES)
    ]
    for name, module in reversed(wrapped):
        parent, _, leaf = name.rpartition(".")
        setattr(backbone.get_submodule(parent), leaf, module.base_layer)


def set_vidu_s3_lora_scale(backbone, scale: float):
    for module in iter_vidu_s3_adapter_modules(backbone):
        module.set_lora_scale(scale)


def set_vidu_s3_adapter_runtime(
    backbone,
    *,
    rank_dropout: float = 0.0,
    lora_parameter_dropout: float = 0.0,
):
    rank_dropout = _rank_dropout(rank_dropout)
    lora_parameter_dropout = validate_lora_parameter_dropout(lora_parameter_dropout)
    for module in iter_vidu_s3_adapter_modules(backbone):
        module.set_rank_dropout(rank_dropout)
        module.set_lora_parameter_dropout(lora_parameter_dropout)


def _adapter_state(backbone):
    side = getattr(backbone, "_mirai_ladder_side", None)
    if side is not None:
        for key, tensor in side.state_dict().items():
            yield "_mirai_ladder_side." + key, tensor
    for name, module in backbone.named_modules():
        if isinstance(module, _ADAPTER_TYPES):
            for key, tensor in module.named_parameters(recurse=False):
                yield f"{name}.{key}", tensor.detach()
            for key, tensor in module.named_buffers(recurse=False):
                yield f"{name}.{key}", tensor.detach()
            if isinstance(module, ViduS3ExpertLoRA):
                for child in ("fc1_lora", "fc2_lora"):
                    for key, tensor in getattr(module, child).state_dict().items():
                        yield f"{name}.{child}.{key}", tensor


def _json(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


_FINGERPRINT_CHUNK_BYTES = 4 * 1024 * 1024


def compute_vidu_s3_checkpoint_fingerprint(backbone: nn.Module) -> str:
    adapter_keys = set(dict(_adapter_state(backbone)).keys())
    digest = hashlib.sha256()
    for name, tensor in sorted(backbone.state_dict().items()):
        if name in adapter_keys:
            continue
        normalized = name.replace(".base_layer.", ".")
        digest.update(f"{normalized}:{tuple(tensor.shape)}:{tensor.dtype}\n".encode())
        if tensor.device.type == "meta" or tensor.numel() == 0:
            continue
        flat = tensor.detach().reshape(-1)
        chunk_elems = max(1, _FINGERPRINT_CHUNK_BYTES // max(1, int(flat.element_size())))
        total = int(flat.numel())
        for start in range(0, total, chunk_elems):
            chunk = flat[start : start + chunk_elems]
            raw = chunk.to(device="cpu").contiguous().view(torch.uint8).numpy()
            digest.update(memoryview(raw))
    return digest.hexdigest()


_INFERENCE_ONLY_ARCHITECTURE_KEYS = frozenset({"kv_cache_quantization"})


def normalize_vidu_s3_lineage_architecture(architecture: Mapping[str, Any]) -> dict[str, Any]:
    """Normalize serialized backbone architecture for lineage identity checks."""
    if not isinstance(architecture, Mapping):
        raise ValueError("Invalid Vidu-S3 adapter lineage architecture")
    normalized = json.loads(_json(dict(architecture)))
    for key in _INFERENCE_ONLY_ARCHITECTURE_KEYS:
        normalized.pop(key, None)
    if normalized.get("gemm_backend") != "nvfp4":
        normalized.pop("nvfp4_scale_rule", None)
    elif not normalized.get("nvfp4_scale_rule"):
        normalized["nvfp4_scale_rule"] = "standard"
    return normalized


def compute_vidu_s3_backbone_lineage(
    backbone,
    *,
    variant: str = "vidu-s3-editing-pro",
    checkpoint_fingerprint: str = "",
) -> dict[str, Any]:
    adapter_keys = dict(_adapter_state(backbone))
    structure = sorted(
        (name.replace(".base_layer.", "."), list(tensor.shape), str(tensor.dtype))
        for name, tensor in backbone.state_dict().items()
        if name not in adapter_keys
    )
    resolved_fingerprint = (
        str(checkpoint_fingerprint)
        if checkpoint_fingerprint
        else compute_vidu_s3_checkpoint_fingerprint(backbone)
    )
    return {
        "schema_version": 1,
        "family": "vidu-s3",
        "variant": variant,
        "architecture": normalize_vidu_s3_lineage_architecture(asdict(backbone.config)),
        "structure_sha256": hashlib.sha256(_json(structure).encode()).hexdigest(),
        "checkpoint_fingerprint": resolved_fingerprint,
    }


def build_vidu_s3_adapter_lineage(
    backbone,
    spec: ViduS3AdapterSpec,
    *,
    variant: str = "vidu-s3-editing-pro",
    checkpoint_fingerprint: str = "",
) -> dict[str, Any]:
    base_lineage = compute_vidu_s3_backbone_lineage(
        backbone,
        variant=variant,
        checkpoint_fingerprint=checkpoint_fingerprint,
    )
    adapter = asdict(spec)
    adapter["adapter_dtype"] = None if spec.adapter_dtype is None else str(spec.adapter_dtype)
    base_lineage["adapter"] = json.loads(_json(adapter))
    return base_lineage


def extract_vidu_s3_adapter_state(
    backbone,
    *,
    lineage: Mapping[str, Any],
) -> dict[str, torch.Tensor]:
    state = {
        name: tensor.to(device="cpu", copy=True).contiguous()
        for name, tensor in _adapter_state(backbone)
    }
    state[_LINEAGE_KEY] = torch.tensor(list(_json(dict(lineage)).encode()), dtype=torch.uint8)
    return state


def parse_vidu_s3_adapter_lineage(payload: Mapping[str, Any]) -> dict[str, Any]:
    encoded = payload.get(_LINEAGE_KEY)
    if not isinstance(encoded, torch.Tensor) or encoded.dtype != torch.uint8 or encoded.ndim != 1:
        raise ValueError("Missing or invalid Vidu-S3 adapter lineage")
    try:
        lineage = json.loads(bytes(encoded.tolist()))
        if not isinstance(lineage, dict):
            raise ValueError
        if type(lineage["schema_version"]) is not int or lineage["schema_version"] != 1:
            raise ValueError("Unsupported Vidu-S3 adapter schema version")
        if lineage["family"] != "vidu-s3":
            raise ValueError("Invalid Vidu-S3 adapter family")
        for key in (
            "variant",
            "architecture",
            "adapter",
            "structure_sha256",
            "checkpoint_fingerprint",
        ):
            _ = lineage[key]
    except (KeyError, UnicodeError, json.JSONDecodeError) as error:
        raise ValueError("Invalid Vidu-S3 adapter lineage") from error
    return lineage


def validate_vidu_s3_adapter_payload(
    payload: Mapping[str, Any],
    *,
    expected_lineage: Mapping[str, Any],
) -> dict[str, torch.Tensor]:
    lineage = parse_vidu_s3_adapter_lineage(payload)
    try:
        expected = json.loads(_json(dict(expected_lineage)))
        for key in (
            "schema_version",
            "family",
            "variant",
            "architecture",
            "adapter",
            "structure_sha256",
            "checkpoint_fingerprint",
        ):
            actual_val = (
                normalize_vidu_s3_lineage_architecture(lineage[key])
                if key == "architecture"
                else lineage[key]
            )
            expected_val = (
                normalize_vidu_s3_lineage_architecture(expected[key])
                if key == "architecture"
                else expected[key]
            )
            if _json(actual_val) != _json(expected_val):
                raise ValueError(f"Vidu-S3 adapter lineage mismatch: {key}")
    except (KeyError, UnicodeError, json.JSONDecodeError) as error:
        raise ValueError("Invalid Vidu-S3 adapter lineage") from error
    state = {key: value for key, value in payload.items() if key != _LINEAGE_KEY}
    if not all(isinstance(value, torch.Tensor) for value in state.values()):
        raise ValueError("Vidu-S3 adapter payload contains non-tensor values")
    return state


def validate_vidu_s3_adapter_tensors(
    backbone,
    state: Mapping[str, torch.Tensor],
) -> None:
    expected = dict(_adapter_state(backbone))
    if not expected or state.keys() != expected.keys():
        raise ValueError("Vidu-S3 adapter tensor keys do not match")
    for key, tensor in state.items():
        if tensor.shape != expected[key].shape:
            raise ValueError(f"Vidu-S3 adapter tensor shape mismatch: {key}")
        if tensor.layout != torch.strided or not tensor.is_floating_point() or tensor.is_meta:
            raise ValueError(f"Invalid Vidu-S3 adapter tensor: {key}")


def load_vidu_s3_adapter_state(backbone, payload, *, expected_lineage: Mapping[str, Any]) -> None:
    state = validate_vidu_s3_adapter_payload(payload, expected_lineage=expected_lineage)
    validate_vidu_s3_adapter_tensors(backbone, state)
    backbone.load_state_dict(state, strict=False)


def save_vidu_s3_adapter_file(backbone, path: str | Path, *, lineage: Mapping[str, Any]) -> Path:
    from safetensors.torch import save_file

    path = Path(path)
    save_file(extract_vidu_s3_adapter_state(backbone, lineage=lineage), str(path))
    return path


def load_vidu_s3_adapter_file(
    backbone, path: str | Path, *, expected_lineage: Mapping[str, Any]
) -> None:
    from safetensors.torch import load_file

    load_vidu_s3_adapter_state(backbone, load_file(str(path)), expected_lineage=expected_lineage)
