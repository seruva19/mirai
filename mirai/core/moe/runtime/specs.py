"""Model-agnostic expert tensor and MoE memory policy contracts."""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
import math
from typing import Any, Iterable

from mirai.core.moe.runtime.gemm import (
    normalize_moe_gemm_backend,
    normalize_moe_gemm_role_backend,
)
from mirai.core.moe.runtime.kernels import normalize_moe_kernel_backend
from mirai.core.moe.runtime.routed_gemm import normalize_routed_gemm_mode


BUFFER_BYTES = 512 * 1024**2


_ROUTED_LIMIT = ContextVar("routed_buffer_limit", default=None)


@contextmanager
def routed_buffer_limit(limit=BUFFER_BYTES):
    token = _ROUTED_LIMIT.set(limit)
    try:
        yield
    finally:
        _ROUTED_LIMIT.reset(token)


def check_routed_buffer(tokens, fanout=1):
    """Charge both dispatched input rows and their matching cotangents."""
    limit = _ROUTED_LIMIT.get()
    if limit is not None and 2 * tokens.nbytes * fanout > limit:
        raise ValueError("expert_major_grad_accum routed activation buffer exceeds byte limit")


def validate_cache_hysteresis(ratio: float, margin: float, policy: str, capacity_gib: float) -> None:
    for name, value, minimum in (("ratio", ratio, 1.0), ("margin", margin, 0.0)):
        if type(value) not in (int, float) or not math.isfinite(value) or value < minimum:
            raise ValueError(f"memory.expert_device_cache_hysteresis_{name} must be finite and >= {minimum}.")
    if ratio > 1 or margin > 0:
        if (policy not in {"routing_frequency", "oled_temporal", "mira_hot_stage"}
                or not math.isfinite(capacity_gib) or capacity_gib < 1 / (1 << 30)):
            raise ValueError("Cache hysteresis requires a positive cache and score-based admission.")


MOE_DISPATCH_MODES = ("vectorized", "legacy", "triton", "triton_persistent")

# Select where count, offset, and stable-order dispatch preprocessing runs.
# ``host`` assembles per-chunk counts on the host; ``device`` and ``sonic`` use
# device-side planning with one allocation-size transfer.
MOE_DISPATCH_PREPROCESS_MODES = ("host", "device", "sonic")

EXPERT_TENSOR_ROLES = {
    "unknown",
    "router",
    "input",
    "gate",
    "up",
    "down",
    "shared_gate",
    "shared_up",
    "shared_down",
}

EXPERT_TENSOR_AXES = {"expert", "out", "in", "hidden", "intermediate"}

EXPERT_MLP_ACTIVATIONS = {"silu", "gelu", "relu", "identity", "swiglu7"}
EXPERT_MLP_COMBINERS = {"gated_product", "activated"}

EXPERT_WEIGHT_ACCESS_POLICIES = {
    "auto",
    "disabled",
    "full_dequant",
    "active_dequant",
    "chunked_dequant",
    "active_group_dequant",
    "fused_kernel",
}

ROUTER_QUANTIZATION_POLICIES = {"disabled", "int8_per_channel"}

PACKED_STATE_PRELOAD_MODES = ("off", "ram", "pinned")
PACKED_STREAM_BACKENDS = ("staged", "direct_io", "io_uring", "gds")
MOE_EXPERT_AUTOGRAD_MODES = ("standard", "segmented_recompute", "relay_per_expert")
MOE_ACTIVATION_BACKENDS = ("torch", "triton")

@dataclass(frozen=True)
class ExpertTensorSpec:
    """Concrete expert tensor declaration owned by a native model pipeline."""

    name: str
    owner_module: str
    tensor_name: str
    role: str
    layout: tuple[str, ...]
    shape: tuple[int, ...]
    dtype: str = ""
    quantizable: bool = True
    adapter_targetable: bool = True
    routed: bool = True
    shared: bool = False
    router: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(self, "name", str(self.name))
        object.__setattr__(self, "owner_module", str(self.owner_module))
        object.__setattr__(self, "tensor_name", str(self.tensor_name))
        object.__setattr__(self, "role", str(self.role).strip().lower())
        object.__setattr__(self, "layout", tuple(str(axis) for axis in self.layout))
        object.__setattr__(self, "shape", tuple(int(dim) for dim in self.shape))
        if not self.name:
            raise ValueError("ExpertTensorSpec.name must be non-empty.")
        if not self.tensor_name:
            raise ValueError(f"ExpertTensorSpec '{self.name}' has empty tensor_name.")
        if self.role not in EXPERT_TENSOR_ROLES:
            supported = ", ".join(sorted(EXPERT_TENSOR_ROLES))
            raise ValueError(
                f"ExpertTensorSpec '{self.name}' has unsupported role "
                f"'{self.role}'. Supported: {supported}."
            )
        if len(self.layout) != len(self.shape):
            raise ValueError(
                f"ExpertTensorSpec '{self.name}' layout rank {len(self.layout)} "
                f"does not match shape rank {len(self.shape)}."
            )
        unknown_axes = [axis for axis in self.layout if axis not in EXPERT_TENSOR_AXES]
        if unknown_axes:
            supported = ", ".join(sorted(EXPERT_TENSOR_AXES))
            raise ValueError(
                f"ExpertTensorSpec '{self.name}' has unsupported axes "
                f"{unknown_axes}. Supported: {supported}."
            )
        if any(dim <= 0 for dim in self.shape):
            raise ValueError(f"ExpertTensorSpec '{self.name}' shape must be positive.")
        if self.routed and "expert" not in self.layout and not self.router:
            raise ValueError(
                f"ExpertTensorSpec '{self.name}' is routed but has no expert axis."
            )


@dataclass(frozen=True)
class ExpertProjectionRole:
    """Bind one semantic expert-MLP role to a model-owned tensor name."""

    role: str
    tensor_name: str

    def __post_init__(self) -> None:
        role = str(self.role).strip().lower()
        tensor_name = str(self.tensor_name).strip()
        if role not in {"input", "gate", "up", "down"}:
            raise ValueError(f"Unsupported expert projection role {role!r}.")
        if not tensor_name:
            raise ValueError("Expert projection tensor_name must be non-empty.")
        object.__setattr__(self, "role", role)
        object.__setattr__(self, "tensor_name", tensor_name)


@dataclass(frozen=True)
class ExpertMLPExecutionSpec:
    """Model-owned projection layout and nonlinearity for grouped experts."""

    projections: tuple[ExpertProjectionRole, ...]
    activation: str = "silu"
    combiner: str = "gated_product"

    def __post_init__(self) -> None:
        projections = tuple(self.projections)
        roles = [projection.role for projection in projections]
        names = [projection.tensor_name for projection in projections]
        if len(roles) != len(set(roles)):
            raise ValueError("Expert MLP projection roles must be unique.")
        if len(names) != len(set(names)):
            raise ValueError("Expert MLP tensor names must be unique.")
        activation = str(self.activation).strip().lower()
        combiner = str(self.combiner).strip().lower()
        if activation not in EXPERT_MLP_ACTIVATIONS:
            raise ValueError(
                "Expert MLP activation must be one of: "
                + ", ".join(sorted(EXPERT_MLP_ACTIVATIONS))
                + "."
            )
        if combiner not in EXPERT_MLP_COMBINERS:
            raise ValueError(
                "Expert MLP combiner must be one of: "
                + ", ".join(sorted(EXPERT_MLP_COMBINERS))
                + "."
            )
        if activation == "swiglu7" and combiner != "gated_product":
            raise ValueError("SwiGLU7 requires a gated_product expert MLP.")
        required = (
            {"gate", "up", "down"}
            if combiner == "gated_product"
            else {"input", "down"}
        )
        if set(roles) != required:
            raise ValueError(
                f"Expert MLP combiner {combiner!r} requires roles "
                f"{sorted(required)}, got {sorted(roles)}."
            )
        object.__setattr__(self, "projections", projections)
        object.__setattr__(self, "activation", activation)
        object.__setattr__(self, "combiner", combiner)

    @property
    def tensor_names(self) -> tuple[str, ...]:
        return tuple(projection.tensor_name for projection in self.projections)

    @property
    def uses_gated_product(self) -> bool:
        return self.combiner == "gated_product"

    def tensor_for_role(self, role: str) -> str:
        normalized = str(role).strip().lower()
        for projection in self.projections:
            if projection.role == normalized:
                return projection.tensor_name
        raise KeyError(f"Expert MLP layout has no {normalized!r} projection.")

    @classmethod
    def from_tensor_specs(
        cls,
        specs: Iterable[ExpertTensorSpec],
        *,
        activation: str = "silu",
        combiner: str | None = None,
    ) -> "ExpertMLPExecutionSpec":
        routed = tuple(
            spec
            for spec in specs
            if spec.routed and not spec.router and spec.role in {"input", "gate", "up", "down"}
        )
        roles = {spec.role for spec in routed}
        resolved_combiner = str(combiner or "").strip().lower()
        if not resolved_combiner:
            if roles == {"gate", "up", "down"}:
                resolved_combiner = "gated_product"
            elif roles == {"input", "down"}:
                resolved_combiner = "activated"
            else:
                raise ValueError(
                    "Cannot infer expert MLP combiner from roles "
                    f"{sorted(roles)}."
                )
        return cls(
            projections=tuple(
                ExpertProjectionRole(spec.role, spec.tensor_name) for spec in routed
            ),
            activation=activation,
            combiner=resolved_combiner,
        )


CANONICAL_PACKED_EXPERT_MLP_SPEC = ExpertMLPExecutionSpec(
    projections=(
        ExpertProjectionRole("gate", "w1"),
        ExpertProjectionRole("up", "w3"),
        ExpertProjectionRole("down", "w2"),
    ),
    activation="silu",
    combiner="gated_product",
)


@dataclass(frozen=True)
class MoEOptimizationPolicy:
    """Memory/runtime policy for generic routed-expert training."""

    expert_weight_access: str = "auto"
    expert_dequant_chunk_size: int = 0
    expert_device_cache_gib: float = 0.0
    expert_device_cache_policy: str = "lru"
    expert_device_cache_hysteresis_ratio: float = field(default=1.0, kw_only=True)
    expert_device_cache_hysteresis_margin: float = field(default=0.0, kw_only=True)
    expert_device_cache_hot_fraction: float = 0.5
    expert_device_cache_cost_profile_path: str = ""
    expert_cpu_offload_policy: str = "static_tokens"
    expert_cpu_roofline_profile_path: str = ""
    expert_cpu_fp8_library_path: str = ""
    expert_transfer_profile_path: str = ""
    device_residency_budget_gib: float = 0.0
    quantize_experts_on_load: bool = False
    router_quantization: str = "disabled"
    router_quantization_calibration_path: str = ""
    kernel_backend: str = "auto"
    flashinfer_graph_max_tokens: int = 0
    packed_state_preload: str = "pinned"
    packed_stream_cache_gib: float = 0.0
    packed_stream_backend: str = "staged"
    packed_stream_prefetch_depth: int = 0
    packed_bitplane_streaming: bool = False
    # Kernel and dispatch behavior is controlled only by the typed memory config.
    moe_dispatch: str = "vectorized"
    moe_dispatch_preprocess: str = "host"
    moe_dispatch_counting_sort: bool = False
    moe_gemm_backend: str = "auto"
    moe_gemm_backend_forward: str = ""
    frozen_weight_backward_precision: str = "bf16"
    moe_permutation_elision: bool = False
    moe_tile_skip_null_experts: bool = False
    moe_gemm_backend_dx: str = ""
    moe_gemm_backend_dw: str = ""
    sharq_activation_decomp: bool = False
    sharq_selector: str = "element24"
    quant_grid_rotation_mode: str = "off"
    moe_fused_gated_mlp: bool = False
    moe_fused_gated_mlp_backend: str = "reference"
    pact_nvfp4_dataflow: bool = False
    pact_nvfp4_compiled_backward: bool = False
    pytorch_grouped_mm_dw: bool = False
    pytorch_scaled_addmm: bool = False
    moe_routed_gemm: str = "disabled"
    moe_routed_gemm_tuning: str = "off"
    moe_routed_gemm_cache_path: str = ""
    moe_routed_gemm_architecture: str = "auto"
    moe_batched_dequant: bool = True
    moe_pair_dequant: bool = True
    moe_batched_gather: bool = False
    moe_expert_autograd: str = "standard"
    moe_activation_backend: str = "torch"
    moe_packed_backward: str = "reference"
    moe_activation_quant: str = "none"
    moe_packed_autotune_warmup: bool = False
    moe_capture_packed_compute_island: bool = False
    moe_packed_graph_ring_depth: int = 1
    packed_shard_size_mb: int = 2048
    int8_workspace_mb: int = 0

    def __post_init__(self) -> None:
        value = self.moe_packed_backward
        if not isinstance(value, str) or value.strip().lower() not in {"reference", "triton_w4a16_fused"}:
            raise ValueError("memory.moe_packed_backward has an unsupported value.")
        object.__setattr__(self, "moe_packed_backward", value.strip().lower())
        value = self.moe_activation_quant
        if not isinstance(value, str) or value.strip().lower() not in {"none", "fp8_e4m3", "nvfp4"}:
            raise ValueError("memory.moe_activation_quant has an unsupported value.")
        object.__setattr__(self, "moe_activation_quant", value.strip().lower())
        if type(self.moe_packed_autotune_warmup) is not bool:
            raise ValueError("memory.moe_packed_autotune_warmup must be a bool.")
        if type(self.moe_capture_packed_compute_island) is not bool:
            raise ValueError("memory.moe_capture_packed_compute_island must be a bool.")
        if (type(self.moe_packed_graph_ring_depth) is not int or not 1 <= self.moe_packed_graph_ring_depth <= 4
                or (self.moe_packed_graph_ring_depth > 1 and not self.moe_capture_packed_compute_island)):
            raise ValueError("memory.moe_packed_graph_ring_depth requires 1..4 and compute-island capture above 1.")
        access = normalize_expert_weight_access_policy(self.expert_weight_access)
        router = normalize_router_quantization_policy(self.router_quantization)
        router_calibration_path = str(
            self.router_quantization_calibration_path
        ).strip()
        kernel_backend = normalize_moe_kernel_backend(self.kernel_backend)
        graph_tokens = self.flashinfer_graph_max_tokens
        if type(graph_tokens) is not int or not 0 <= graph_tokens <= 8192:
            raise ValueError("memory.flashinfer_graph_max_tokens must be an integer in [0, 8192].")
        if graph_tokens and kernel_backend not in {"flashinfer", "flashinfer_nvfp4", "flashinfer_nvfp4_w4a16"}:
            raise ValueError("memory.flashinfer_graph_max_tokens requires a B12x MoE backend.")
        object.__setattr__(self, "flashinfer_graph_max_tokens", graph_tokens)
        preload = normalize_packed_state_preload(self.packed_state_preload)
        stream_backend = normalize_packed_stream_backend(self.packed_stream_backend)
        dispatch = normalize_moe_dispatch_mode(self.moe_dispatch)
        dispatch_preprocess = normalize_moe_dispatch_preprocess(
            self.moe_dispatch_preprocess
        )
        if self.moe_dispatch_counting_sort and dispatch_preprocess != "device":
            raise ValueError(
                "memory.moe_dispatch_counting_sort requires "
                "memory.moe_dispatch_preprocess='device'."
            )
        gemm_backend = normalize_moe_gemm_backend(self.moe_gemm_backend)
        gemm_forward = normalize_moe_gemm_role_backend(self.moe_gemm_backend_forward)
        gemm_dx = normalize_moe_gemm_role_backend(self.moe_gemm_backend_dx)
        if self.frozen_weight_backward_precision != "bf16":
            target = {"fp8_scaled_mm": "sm120_fp8_dx", "nvfp4_scaled_mm": "sm120_nvfp4_dx"}.get(
                self.frozen_weight_backward_precision
            )
            if target is None or gemm_dx not in ("", "auto", target):
                raise ValueError("Invalid frozen_weight_backward_precision or conflicting moe_gemm_backend_dx.")
            gemm_dx = target
        gemm_dw = normalize_moe_gemm_role_backend(self.moe_gemm_backend_dw)
        from .gemm import DX_ONLY_BACKENDS

        if gemm_backend in DX_ONLY_BACKENDS:
            raise ValueError(
                f"memory.moe_gemm_backend='{gemm_backend}' is dX-only; select it with memory.moe_gemm_backend_dx."
            )
        if gemm_forward in DX_ONLY_BACKENDS:
            raise ValueError(
                f"memory.moe_gemm_backend_forward='{gemm_forward}' is dX-only; select it with memory.moe_gemm_backend_dx."
            )
        if gemm_dw in DX_ONLY_BACKENDS:
            raise ValueError(
                f"memory.moe_gemm_backend_dw='{gemm_dw}' is dX-only; select it with memory.moe_gemm_backend_dx."
            )
        sharq_selector = str(self.sharq_selector).strip().lower()
        if sharq_selector not in {"element24", "pair48"}:
            raise ValueError("memory.sharq_selector must be element24 or pair48.")
        quant_grid_rotation_mode = str(self.quant_grid_rotation_mode).strip().lower()
        if quant_grid_rotation_mode not in {"off", "int8_mxfp4_ref", "int8_mxfp4_sm80", "int8_mxfp4_torch_sm80"}:
            raise ValueError("memory.quant_grid_rotation_mode must be off, int8_mxfp4_ref, int8_mxfp4_sm80, or int8_mxfp4_torch_sm80.")
        gated_backend = str(self.moe_fused_gated_mlp_backend).strip().lower()
        if gated_backend not in {
            "reference", "cudnn", "cudnn_packed", "triton_pdl", "triton_packed_nvfp4", "triton_packed_nvfp4_pdl"
        }:
            raise ValueError(
                "memory.moe_fused_gated_mlp_backend must be reference, cudnn, "
                "cudnn_packed, triton_pdl, triton_packed_nvfp4, or triton_packed_nvfp4_pdl."
            )
        if gated_backend in {
            "cudnn", "cudnn_packed", "triton_pdl", "triton_packed_nvfp4",
            "triton_packed_nvfp4_pdl",
        } and not self.moe_fused_gated_mlp:
            raise ValueError(
                "memory.moe_fused_gated_mlp_backend='cudnn', 'cudnn_packed', "
                "'triton_pdl', 'triton_packed_nvfp4', or "
                "'triton_packed_nvfp4_pdl' requires "
                "memory.moe_fused_gated_mlp=true."
            )
        routed_gemm = normalize_routed_gemm_mode(self.moe_routed_gemm)
        routed_tuning = str(self.moe_routed_gemm_tuning).strip().lower()
        if routed_tuning not in {"off", "online", "warmup_only"}:
            raise ValueError("memory.moe_routed_gemm_tuning must be one of: off, online, warmup_only.")
        routed_cache_path = str(self.moe_routed_gemm_cache_path).strip()
        routed_architecture = str(self.moe_routed_gemm_architecture).strip().lower()
        if routed_architecture not in {"auto", "indexed", "distribution", "persistent", "tma_regular"}:
            raise ValueError("Unknown memory.moe_routed_gemm_architecture. Choose auto, indexed, distribution, persistent or tma_regular.")
        if routed_architecture in {"distribution", "persistent"} and (
            routed_gemm != "triton" or routed_tuning != "off" or routed_cache_path
        ):
            raise ValueError("Distribution routing requires moe_routed_gemm='triton', tuning off and no tuning cache.")
        if routed_tuning == "warmup_only" and not routed_cache_path:
            raise ValueError("memory.moe_routed_gemm_tuning='warmup_only' requires memory.moe_routed_gemm_cache_path.")
        chunk = int(self.expert_dequant_chunk_size)
        device_cache_gib = float(self.expert_device_cache_gib)
        device_cache_policy = str(self.expert_device_cache_policy).strip().lower()
        validate_cache_hysteresis(
            self.expert_device_cache_hysteresis_ratio, self.expert_device_cache_hysteresis_margin,
            device_cache_policy, device_cache_gib,
        )
        hot_fraction = float(self.expert_device_cache_hot_fraction)
        cost_profile_path = str(self.expert_device_cache_cost_profile_path).strip()
        cpu_offload_policy = str(self.expert_cpu_offload_policy).strip().lower()
        cpu_roofline_path = str(self.expert_cpu_roofline_profile_path).strip()
        cpu_fp8_path = str(self.expert_cpu_fp8_library_path).strip()
        if cpu_offload_policy not in {"static_tokens", "roofline"}:
            raise ValueError("memory.expert_cpu_offload_policy must be static_tokens or roofline.")
        if bool(cpu_roofline_path) != (cpu_offload_policy == "roofline"):
            raise ValueError("roofline requires a profile path; static_tokens requires an empty profile path.")
        if cpu_fp8_path and cpu_offload_policy != "roofline":
            raise ValueError("memory.expert_cpu_fp8_library_path requires roofline scheduling.")
        transfer_profile_path = str(self.expert_transfer_profile_path).strip()
        residency_budget_gib = float(self.device_residency_budget_gib)
        shard_mb = int(self.packed_shard_size_mb)
        workspace_mb = int(self.int8_workspace_mb)
        stream_cache_gib = float(self.packed_stream_cache_gib)
        stream_prefetch_depth = int(self.packed_stream_prefetch_depth)
        expert_autograd = str(self.moe_expert_autograd).strip().lower()
        if expert_autograd not in MOE_EXPERT_AUTOGRAD_MODES:
            raise ValueError(
                "memory.moe_expert_autograd must be one of: "
                + ", ".join(MOE_EXPERT_AUTOGRAD_MODES)
                + "."
            )
        activation_backend = str(self.moe_activation_backend).strip().lower()
        if activation_backend not in MOE_ACTIVATION_BACKENDS:
            raise ValueError(
                "memory.moe_activation_backend must be one of: "
                + ", ".join(MOE_ACTIVATION_BACKENDS)
                + "."
            )
        if access == "chunked_dequant" and chunk <= 0:
            raise ValueError(
                "memory.expert_dequant_chunk_size must be > 0 when "
                "memory.expert_weight_access='chunked_dequant'."
            )
        if chunk < 0:
            raise ValueError("memory.expert_dequant_chunk_size must be >= 0.")
        if device_cache_gib < 0.0:
            raise ValueError("memory.expert_device_cache_gib must be >= 0.")
        if device_cache_policy in {"oled_temporal", "mira_hot_stage"} and device_cache_gib <= 0:
            raise ValueError("Temporal admission requires a positive expert device cache capacity.")
        if not math.isfinite(hot_fraction) or not 0 < hot_fraction < 1:
            raise ValueError("memory.expert_device_cache_hot_fraction must be between 0 and 1.")
        if bool(cost_profile_path) != (device_cache_policy == "mira_hot_stage"):
            raise ValueError("mira_hot_stage requires a measured cost profile; other policies require an empty path.")
        if device_cache_policy != "mira_hot_stage" and hot_fraction != 0.5:
            raise ValueError("memory.expert_device_cache_hot_fraction requires mira_hot_stage.")
        if device_cache_policy not in {"lru", "routing_frequency", "oled_temporal", "mira_hot_stage"}:
            raise ValueError(
                "memory.expert_device_cache_policy must be one of: lru, "
                "routing_frequency, oled_temporal, mira_hot_stage."
            )
        if residency_budget_gib < 0.0:
            raise ValueError("memory.device_residency_budget_gib must be >= 0.")
        if shard_mb <= 0:
            raise ValueError("memory.packed_shard_size_mb must be > 0.")
        if workspace_mb < 0:
            raise ValueError("memory.int8_workspace_mb must be >= 0.")
        if stream_cache_gib < 0.0:
            raise ValueError("memory.packed_stream_cache_gib must be >= 0.")
        if stream_prefetch_depth < 0 or stream_prefetch_depth > 16:
            raise ValueError(
                "memory.packed_stream_prefetch_depth must be between 0 and 16."
            )
        if router_calibration_path and router != "int8_per_channel":
            raise ValueError(
                "memory.router_quantization_calibration_path requires "
                "memory.router_quantization='int8_per_channel'."
            )
        if stream_cache_gib > 0.0 and preload != "off":
            raise ValueError(
                "memory.packed_stream_cache_gib requires "
                "memory.packed_state_preload='off'."
            )
        if stream_backend != "staged" and preload != "off":
            raise ValueError(
                "memory.packed_stream_backend='gds' requires "
                "memory.packed_state_preload='off'."
            )
        if stream_backend == "gds" and stream_cache_gib > 0.0:
            raise ValueError(
                "memory.packed_stream_cache_gib must be 0 when "
                "memory.packed_stream_backend='gds'."
            )
        object.__setattr__(self, "expert_weight_access", access)
        object.__setattr__(self, "expert_dequant_chunk_size", chunk)
        object.__setattr__(self, "expert_device_cache_gib", device_cache_gib)
        object.__setattr__(self, "expert_device_cache_policy", device_cache_policy)
        object.__setattr__(self, "expert_device_cache_hot_fraction", hot_fraction)
        object.__setattr__(self, "expert_device_cache_cost_profile_path", cost_profile_path)
        object.__setattr__(self, "expert_cpu_offload_policy", cpu_offload_policy)
        object.__setattr__(self, "expert_cpu_roofline_profile_path", cpu_roofline_path)
        object.__setattr__(self, "expert_cpu_fp8_library_path", cpu_fp8_path)
        object.__setattr__(self, "expert_transfer_profile_path", transfer_profile_path)
        object.__setattr__(
            self, "device_residency_budget_gib", residency_budget_gib
        )
        object.__setattr__(self, "router_quantization", router)
        object.__setattr__(
            self,
            "router_quantization_calibration_path",
            router_calibration_path,
        )
        object.__setattr__(self, "kernel_backend", kernel_backend)
        object.__setattr__(self, "packed_state_preload", preload)
        object.__setattr__(self, "packed_stream_cache_gib", stream_cache_gib)
        object.__setattr__(self, "packed_stream_backend", stream_backend)
        object.__setattr__(
            self, "packed_stream_prefetch_depth", stream_prefetch_depth
        )
        object.__setattr__(self, "packed_bitplane_streaming", bool(self.packed_bitplane_streaming))
        object.__setattr__(self, "quantize_experts_on_load", bool(self.quantize_experts_on_load))
        object.__setattr__(self, "moe_dispatch", dispatch)
        object.__setattr__(self, "moe_dispatch_preprocess", dispatch_preprocess)
        object.__setattr__(self, "moe_dispatch_counting_sort", bool(self.moe_dispatch_counting_sort))
        object.__setattr__(self, "moe_gemm_backend", gemm_backend)
        object.__setattr__(self, "moe_gemm_backend_forward", gemm_forward)
        object.__setattr__(self, "moe_gemm_backend_dx", gemm_dx)
        object.__setattr__(self, "moe_gemm_backend_dw", gemm_dw)
        object.__setattr__(self, "sharq_activation_decomp", bool(self.sharq_activation_decomp))
        object.__setattr__(self, "sharq_selector", sharq_selector)
        object.__setattr__(self, "quant_grid_rotation_mode", quant_grid_rotation_mode)
        object.__setattr__(self, "moe_fused_gated_mlp", bool(self.moe_fused_gated_mlp))
        object.__setattr__(self, "moe_fused_gated_mlp_backend", gated_backend)
        object.__setattr__(self, "pact_nvfp4_dataflow", bool(self.pact_nvfp4_dataflow))
        object.__setattr__(self, "pact_nvfp4_compiled_backward", bool(self.pact_nvfp4_compiled_backward))
        if self.pact_nvfp4_compiled_backward and not self.pact_nvfp4_dataflow:
            raise ValueError("PACT compiled backward requires the PACT dataflow.")
        object.__setattr__(self, "moe_routed_gemm", routed_gemm)
        object.__setattr__(self, "moe_routed_gemm_tuning", routed_tuning)
        object.__setattr__(self, "moe_routed_gemm_cache_path", routed_cache_path)
        object.__setattr__(self, "moe_routed_gemm_architecture", routed_architecture)
        object.__setattr__(self, "moe_batched_dequant", bool(self.moe_batched_dequant))
        object.__setattr__(self, "moe_pair_dequant", bool(self.moe_pair_dequant))
        object.__setattr__(self, "moe_batched_gather", bool(self.moe_batched_gather))
        object.__setattr__(self, "moe_expert_autograd", expert_autograd)
        object.__setattr__(self, "moe_activation_backend", activation_backend)
        object.__setattr__(self, "packed_shard_size_mb", shard_mb)
        object.__setattr__(self, "int8_workspace_mb", workspace_mb)

    @classmethod
    def from_memory_config(cls, memory: Any) -> MoEOptimizationPolicy:
        profile_path = str(getattr(memory, "expert_transfer_profile_path", "")).strip()
        device_cache_gib = float(getattr(memory, "expert_device_cache_gib", 0.0))
        prefetch_depth = int(getattr(memory, "packed_stream_prefetch_depth", 0))
        if profile_path:
            from mirai.core.moe.runtime.expert_transfer_profile import load_expert_transfer_profile

            profile = load_expert_transfer_profile(profile_path)
            if device_cache_gib == 0.0:
                device_cache_gib = profile.recommended_device_cache_gib
            if prefetch_depth == 0:
                prefetch_depth = profile.recommended_prefetch_depth
        return cls(
            expert_weight_access=getattr(memory, "expert_weight_access", "auto"),
            expert_dequant_chunk_size=int(getattr(memory, "expert_dequant_chunk_size", 0)),
            expert_device_cache_gib=device_cache_gib,
            expert_device_cache_policy=getattr(
                memory, "expert_device_cache_policy", "lru"
            ),
            expert_device_cache_hysteresis_ratio=getattr(memory, "expert_device_cache_hysteresis_ratio", 1.0),
            expert_device_cache_hysteresis_margin=getattr(memory, "expert_device_cache_hysteresis_margin", 0.0),
            expert_device_cache_hot_fraction=float(getattr(memory, "expert_device_cache_hot_fraction", 0.5)),
            expert_device_cache_cost_profile_path=getattr(memory, "expert_device_cache_cost_profile_path", ""),
            expert_cpu_offload_policy=getattr(memory, "expert_cpu_offload_policy", "static_tokens"),
            expert_cpu_roofline_profile_path=getattr(memory, "expert_cpu_roofline_profile_path", ""),
            expert_cpu_fp8_library_path=getattr(memory, "expert_cpu_fp8_library_path", ""),
            expert_transfer_profile_path=profile_path,
            device_residency_budget_gib=float(
                getattr(memory, "device_residency_budget_gib", 0.0)
            ),
            quantize_experts_on_load=bool(getattr(memory, "quantize_experts_on_load", False)),
            router_quantization=getattr(memory, "router_quantization", "disabled"),
            router_quantization_calibration_path=getattr(
                memory,
                "router_quantization_calibration_path",
                "",
            ),
            kernel_backend=getattr(memory, "moe_kernel_backend", "auto"),
            flashinfer_graph_max_tokens=getattr(memory, "flashinfer_graph_max_tokens", 0),
            packed_state_preload=getattr(memory, "packed_state_preload", "pinned"),
            packed_stream_cache_gib=float(
                getattr(memory, "packed_stream_cache_gib", 0.0)
            ),
            packed_stream_backend=getattr(
                memory, "packed_stream_backend", "staged"
            ),
            packed_stream_prefetch_depth=prefetch_depth,
            packed_bitplane_streaming=bool(getattr(memory, "packed_bitplane_streaming", False)),
            moe_dispatch=getattr(memory, "moe_dispatch", "vectorized"),
            moe_dispatch_preprocess=getattr(
                memory, "moe_dispatch_preprocess", "host"
            ),
            moe_dispatch_counting_sort=getattr(memory, "moe_dispatch_counting_sort", False),
            moe_gemm_backend=getattr(memory, "moe_gemm_backend", "auto"),
            moe_gemm_backend_forward=getattr(
                memory, "moe_gemm_backend_forward", ""
            ),
            frozen_weight_backward_precision=getattr(memory, "frozen_weight_backward_precision", "bf16"),
            moe_permutation_elision=getattr(memory, "moe_permutation_elision", False),
            moe_tile_skip_null_experts=getattr(memory, "moe_tile_skip_null_experts", False),
            moe_gemm_backend_dx=getattr(memory, "moe_gemm_backend_dx", ""),
            moe_gemm_backend_dw=getattr(memory, "moe_gemm_backend_dw", ""),
            sharq_activation_decomp=bool(getattr(memory, "sharq_activation_decomp", False)),
            sharq_selector=getattr(memory, "sharq_selector", "element24"),
            quant_grid_rotation_mode=getattr(memory, "quant_grid_rotation_mode", "off"),
            moe_fused_gated_mlp=bool(getattr(memory, "moe_fused_gated_mlp", False)),
            moe_fused_gated_mlp_backend=getattr(memory, "moe_fused_gated_mlp_backend", "reference"),
            pytorch_grouped_mm_dw=bool(getattr(memory, "pytorch_grouped_mm_dw", False)),
            pytorch_scaled_addmm=bool(getattr(memory, "pytorch_scaled_addmm", False)),
            moe_routed_gemm=getattr(memory, "moe_routed_gemm", "disabled"),
            moe_routed_gemm_tuning=getattr(memory, "moe_routed_gemm_tuning", "off"),
            moe_routed_gemm_cache_path=getattr(memory, "moe_routed_gemm_cache_path", ""),
            moe_routed_gemm_architecture=getattr(memory, "moe_routed_gemm_architecture", "auto"),
            moe_batched_dequant=bool(getattr(memory, "moe_batched_dequant", True)),
            moe_pair_dequant=bool(getattr(memory, "moe_pair_dequant", True)),
            moe_batched_gather=bool(getattr(memory, "moe_batched_gather", False)),
            moe_expert_autograd=getattr(memory, "moe_expert_autograd", "standard"),
            moe_activation_backend=getattr(memory, "moe_activation_backend", "torch"),
            moe_packed_backward=getattr(memory, "moe_packed_backward", "reference"),
            moe_activation_quant=getattr(memory, "moe_activation_quant", "none"),
            moe_packed_autotune_warmup=getattr(memory, "moe_packed_autotune_warmup", False),
            moe_capture_packed_compute_island=getattr(memory, "moe_capture_packed_compute_island", False),
            moe_packed_graph_ring_depth=getattr(memory, "moe_packed_graph_ring_depth", 1),
            packed_shard_size_mb=int(getattr(memory, "packed_shard_size_mb", 2048)),
            int8_workspace_mb=int(getattr(memory, "int8_workspace_mb", 0)),
        )

    def requests_runtime_behavior(self) -> bool:
        return (
            self.expert_weight_access not in {"", "auto", "disabled"}
            or self.expert_device_cache_gib > 0.0
            or self.expert_cpu_offload_policy != "static_tokens"
            or bool(self.expert_transfer_profile_path)
            or self.device_residency_budget_gib > 0.0
            or self.quantize_experts_on_load
            or self.router_quantization != "disabled"
            or bool(self.router_quantization_calibration_path)
            or self.kernel_backend not in {"", "auto", "torch"}
            or self.moe_activation_backend != "torch"
            or self.moe_packed_backward != "reference"
            or self.moe_activation_quant != "none"
            or self.moe_packed_autotune_warmup
            or self.moe_capture_packed_compute_island
            or self.moe_expert_autograd == "relay_per_expert"
            or self.moe_fused_gated_mlp
            or self.sharq_activation_decomp
            or self.quant_grid_rotation_mode != "off"
            or self.packed_bitplane_streaming
            or self.pact_nvfp4_dataflow
        )


def normalize_expert_weight_access_policy(value: str | None) -> str:
    text = str(value or "auto").strip().lower()
    aliases = {
        "": "auto",
        "none": "disabled",
        "off": "disabled",
        "full": "full_dequant",
        "dequant": "full_dequant",
        "active": "active_dequant",
        "selective": "active_dequant",
        "selective_dequant": "active_dequant",
        "chunked": "chunked_dequant",
        "chunk": "chunked_dequant",
        "fused": "fused_kernel",
        "kernel": "fused_kernel",
    }
    normalized = aliases.get(text, text)
    if normalized not in EXPERT_WEIGHT_ACCESS_POLICIES:
        supported = ", ".join(sorted(EXPERT_WEIGHT_ACCESS_POLICIES))
        raise ValueError(
            "memory.expert_weight_access must be one of: "
            f"{supported}."
        )
    return normalized


def normalize_router_quantization_policy(value: str | None) -> str:
    text = str(value or "disabled").strip().lower()
    aliases = {
        "": "disabled",
        "none": "disabled",
        "off": "disabled",
        "int8": "int8_per_channel",
        "per_channel_int8": "int8_per_channel",
    }
    normalized = aliases.get(text, text)
    if normalized not in ROUTER_QUANTIZATION_POLICIES:
        supported = ", ".join(sorted(ROUTER_QUANTIZATION_POLICIES))
        raise ValueError(
            "memory.router_quantization must be one of: "
            f"{supported}."
        )
    return normalized


def normalize_moe_dispatch_mode(value: str | None) -> str:
    text = str(value if value is not None else "vectorized").strip().lower()
    if text == "":
        return "vectorized"
    if text not in MOE_DISPATCH_MODES:
        raise ValueError(
            "memory.moe_dispatch must be one of: " + ", ".join(MOE_DISPATCH_MODES) + "."
        )
    return text


def normalize_moe_dispatch_preprocess(value: str | None) -> str:
    text = str(value if value is not None else "host").strip().lower()
    if text == "":
        return "host"
    if text not in MOE_DISPATCH_PREPROCESS_MODES:
        raise ValueError(
            "memory.moe_dispatch_preprocess must be one of: "
            + ", ".join(MOE_DISPATCH_PREPROCESS_MODES)
            + "."
        )
    return text


# ---------------------------------------------------------------------------
# Active MoE performance policy
# ---------------------------------------------------------------------------
# The trainer publishes the policy parsed from ``[memory]``. Direct contract
# probes that do not construct a trainer receive the default policy.

_ACTIVE_MOE_OPTIMIZATION_POLICY: "MoEOptimizationPolicy | None" = None


def set_active_moe_optimization_policy(policy: "MoEOptimizationPolicy | None") -> None:
    global _ACTIVE_MOE_OPTIMIZATION_POLICY
    _ACTIVE_MOE_OPTIMIZATION_POLICY = policy


@contextmanager
def active_moe_optimization_policy(policy: "MoEOptimizationPolicy"):
    """Temporarily publish a policy for an isolated runtime contract probe."""

    previous = _ACTIVE_MOE_OPTIMIZATION_POLICY
    set_active_moe_optimization_policy(policy)
    try:
        yield policy
    finally:
        set_active_moe_optimization_policy(previous)


def get_active_moe_optimization_policy() -> "MoEOptimizationPolicy":
    return _ACTIVE_MOE_OPTIMIZATION_POLICY or MoEOptimizationPolicy()


def resolve_moe_dispatch_mode() -> str:
    return get_active_moe_optimization_policy().moe_dispatch


def resolve_moe_dispatch_preprocess() -> str:
    return get_active_moe_optimization_policy().moe_dispatch_preprocess


def resolve_moe_batched_dequant() -> bool:
    return get_active_moe_optimization_policy().moe_batched_dequant


def resolve_moe_pair_dequant() -> bool:
    return get_active_moe_optimization_policy().moe_pair_dequant


def resolve_moe_batched_gather() -> bool:
    return get_active_moe_optimization_policy().moe_batched_gather


def resolve_packed_shard_size_bytes() -> int:
    mb = int(get_active_moe_optimization_policy().packed_shard_size_mb)
    if mb <= 0:
        raise ValueError("memory.packed_shard_size_mb must be > 0.")
    return mb * 1024 * 1024


def resolve_quantization_workspace_bytes(default_bytes: int) -> int:
    mb = int(get_active_moe_optimization_policy().int8_workspace_mb)
    if mb < 0:
        raise ValueError("memory.int8_workspace_mb must be >= 0.")
    if mb == 0:
        return int(default_bytes)
    return mb * 1024 * 1024


def normalize_packed_state_preload(value: str | None) -> str:
    """Normalize memory.packed_state_preload (off|ram|pinned).

    ``off`` serves disk-backed packed experts from safetensors slicing; ``ram``
    preloads them into pageable CPU RAM once; ``pinned`` preloads into page-locked
    CPU RAM for asynchronous host-to-device copies.
    """
    text = str(value or "off").strip().lower()
    aliases = {
        "": "off",
        "none": "off",
        "disabled": "off",
        "false": "off",
        "0": "off",
        "disk": "off",
        "cpu": "ram",
        "pageable": "ram",
        "pin": "pinned",
        "pinned_ram": "pinned",
    }
    normalized = aliases.get(text, text)
    if normalized not in PACKED_STATE_PRELOAD_MODES:
        raise ValueError(
            "memory.packed_state_preload must be one of: "
            + ", ".join(PACKED_STATE_PRELOAD_MODES)
            + "."
        )
    return normalized


def normalize_packed_stream_backend(value: str | None) -> str:
    """Normalize the explicit packed disk reader implementation."""

    text = str(value or "staged").strip().lower()
    aliases = {"direct_range": "staged", "kvikio": "gds"}
    normalized = aliases.get(text, text)
    if normalized not in PACKED_STREAM_BACKENDS:
        raise ValueError(
            "memory.packed_stream_backend must be one of: "
            + ", ".join(PACKED_STREAM_BACKENDS)
            + "."
        )
    return normalized


def validate_expert_tensor_specs(specs: Iterable[ExpertTensorSpec]) -> tuple[ExpertTensorSpec, ...]:
    result = tuple(specs)
    names = [spec.name for spec in result]
    duplicates = sorted({name for name in names if names.count(name) > 1})
    if duplicates:
        raise ValueError(f"Duplicate expert tensor specs: {duplicates}.")
    return result


def expert_tensor_specs_by_name(
    specs: Iterable[ExpertTensorSpec],
) -> dict[str, ExpertTensorSpec]:
    return {spec.name: spec for spec in validate_expert_tensor_specs(specs)}
