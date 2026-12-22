# SPDX-License-Identifier: Apache-2.0
"""Typed shape selection for routed grouped-GEMM configurations.

This module owns semantic tuning identity and deterministic winner selection.
It deliberately has no Triton, CUDA, filesystem, or model-provider dependency.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from enum import Enum
import json
import math
from threading import Condition, RLock
from pathlib import Path
from typing import TYPE_CHECKING, Callable, Iterable, Mapping, Sequence, TypeVar

if TYPE_CHECKING:
    from mirai.core.persistence.routed_gemm_autotune import (
        RoutedGemmEnvironmentFingerprint,
    )


KERNEL_CONTRACT_VERSION = 1
BENCHMARK_PROTOCOL_VERSION = 1


class RoutedGemmTuningMode(str, Enum):
    OFF = "off"
    ONLINE = "online"
    WARMUP_ONLY = "warmup_only"


def normalize_routed_gemm_tuning_mode(value: str | None) -> str:
    text = str(value or "off").strip().lower()
    aliases = {"disabled": "off", "none": "off", "warmup": "warmup_only"}
    text = aliases.get(text, text)
    try:
        return RoutedGemmTuningMode(text).value
    except ValueError as exc:
        raise ValueError(
            "routed GEMM tuning mode must be one of: off, online, warmup_only"
        ) from exc


@dataclass(frozen=True, order=True)
class RoutedGemmKernelConfig:
    """Auditable launch configuration for one implementation."""

    block_n: int
    block_k: int
    num_warps: int
    num_stages: int
    persistent: bool = False

    def __post_init__(self) -> None:
        if self.block_n <= 0 or self.block_k <= 0:
            raise ValueError("routed GEMM block sizes must be positive")
        if self.num_warps not in {1, 2, 4, 8}:
            raise ValueError("routed GEMM num_warps must be one of: 1, 2, 4, 8")
        if self.num_stages <= 0:
            raise ValueError("routed GEMM num_stages must be positive")

    def to_dict(self) -> dict[str, object]:
        return asdict(self)

    @classmethod
    def from_dict(cls, value: Mapping[str, object]) -> "RoutedGemmKernelConfig":
        _require_exact_fields(
            value,
            {"block_n", "block_k", "num_warps", "num_stages", "persistent"},
            "kernel config",
        )
        return cls(
            block_n=_strict_int(value["block_n"], "block_n"),
            block_k=_strict_int(value["block_k"], "block_k"),
            num_warps=_strict_int(value["num_warps"], "num_warps"),
            num_stages=_strict_int(value["num_stages"], "num_stages"),
            persistent=_strict_bool(value["persistent"], "persistent"),
        )


@dataclass(frozen=True)
class RoutedGemmShapeKey:
    """Canonical semantic identity for one routed grouped-GEMM shape."""

    backend: str
    compute_capability: tuple[int, int]
    sm_count: int
    shared_memory_bytes: int
    implementation: str
    role: str
    fusion: str
    input_dtype: str
    output_dtype: str
    accumulation_dtype: str
    k_size: int
    n_size: int
    group_count: int
    routed_rows: int
    top_k: int
    nonempty_groups: int
    max_group_rows: int
    mean_group_rows_milli: int
    coefficient_of_variation_milli: int
    routing_histogram: tuple[int, ...]
    stride_class: str
    alignment_bytes: int
    segmented: bool

    def __post_init__(self) -> None:
        text_fields = (
            "backend",
            "implementation",
            "role",
            "fusion",
            "input_dtype",
            "output_dtype",
            "accumulation_dtype",
            "stride_class",
        )
        for name in text_fields:
            value = str(getattr(self, name)).strip().lower()
            if not value:
                raise ValueError(f"routed GEMM shape key {name} must be non-empty")
            object.__setattr__(self, name, value)
        capability = tuple(self.compute_capability)
        if len(capability) != 2 or any(type(part) is not int or part < 0 for part in capability):
            raise ValueError("compute_capability must contain two non-negative integers")
        object.__setattr__(self, "compute_capability", capability)
        object.__setattr__(self, "routing_histogram", tuple(self.routing_histogram))
        nonnegative = (
            "sm_count",
            "shared_memory_bytes",
            "k_size",
            "n_size",
            "group_count",
            "routed_rows",
            "nonempty_groups",
            "max_group_rows",
            "mean_group_rows_milli",
            "coefficient_of_variation_milli",
            "alignment_bytes",
        )
        if any(type(getattr(self, name)) is not int or getattr(self, name) < 0 for name in nonnegative):
            raise ValueError("routed GEMM shape dimensions and statistics must be non-negative integers")
        if type(self.top_k) is not int or self.top_k <= 0:
            raise ValueError("routed GEMM top_k must be positive")
        if self.nonempty_groups > self.group_count:
            raise ValueError("nonempty_groups cannot exceed group_count")
        if any(type(value) is not int or value < 0 for value in self.routing_histogram):
            raise ValueError("routing_histogram must contain non-negative integers")

    def to_dict(self) -> dict[str, object]:
        value = asdict(self)
        value["compute_capability"] = list(self.compute_capability)
        value["routing_histogram"] = list(self.routing_histogram)
        return value

    def canonical(self) -> str:
        return json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"))

    @classmethod
    def from_dict(cls, value: Mapping[str, object]) -> "RoutedGemmShapeKey":
        fields = set(cls.__dataclass_fields__)
        _require_exact_fields(value, fields, "shape key")
        kwargs = dict(value)
        capability = kwargs["compute_capability"]
        histogram = kwargs["routing_histogram"]
        if not isinstance(capability, list) or not isinstance(histogram, list):
            raise ValueError("shape key capability and histogram must be JSON arrays")
        kwargs["compute_capability"] = tuple(
            _strict_int(item, "compute_capability") for item in capability
        )
        kwargs["routing_histogram"] = tuple(
            _strict_int(item, "routing_histogram") for item in histogram
        )
        for name in (
            "sm_count", "shared_memory_bytes", "k_size", "n_size", "group_count",
            "routed_rows", "top_k", "nonempty_groups", "max_group_rows",
            "mean_group_rows_milli", "coefficient_of_variation_milli", "alignment_bytes",
        ):
            kwargs[name] = _strict_int(kwargs[name], name)
        kwargs["segmented"] = _strict_bool(kwargs["segmented"], "segmented")
        return cls(**kwargs)  # type: ignore[arg-type]


def routing_distribution_statistics(counts: Iterable[int]) -> dict[str, object]:
    """Return stable integer statistics without retaining raw routing vectors."""

    values = tuple(int(value) for value in counts)
    if any(value < 0 for value in values):
        raise ValueError("routing counts must be non-negative")
    nonempty = [value for value in values if value]
    total = sum(values)
    mean = total / len(values) if values else 0.0
    variance = sum((value - mean) ** 2 for value in values) / len(values) if values else 0.0
    cv = math.sqrt(variance) / mean if mean else 0.0
    # Fixed ratio-to-mean buckets: empty, <=.5x, <=1x, <=2x, and >2x.
    histogram = [0, 0, 0, 0, 0]
    for value in values:
        if value == 0:
            bucket = 0
        elif value <= mean * 0.5:
            bucket = 1
        elif value <= mean:
            bucket = 2
        elif value <= mean * 2.0:
            bucket = 3
        else:
            bucket = 4
        histogram[bucket] += 1
    return {
        "nonempty_groups": len(nonempty),
        "max_group_rows": max(values, default=0),
        "mean_group_rows_milli": round(mean * 1000),
        "coefficient_of_variation_milli": round(cv * 1000),
        "routing_histogram": tuple(histogram),
    }


@dataclass(frozen=True)
class RoutedGemmBenchmarkResult:
    config: RoutedGemmKernelConfig
    measured_us: float
    samples: int
    statistic: str = "median"

    def __post_init__(self) -> None:
        if not math.isfinite(self.measured_us) or self.measured_us < 0:
            raise ValueError("measured_us must be finite and non-negative")
        if self.samples <= 0:
            raise ValueError("benchmark samples must be positive")
        if not str(self.statistic).strip():
            raise ValueError("benchmark statistic must be non-empty")


CandidatePredicate = Callable[[RoutedGemmShapeKey, RoutedGemmKernelConfig], bool]
Benchmark = Callable[[RoutedGemmKernelConfig], RoutedGemmBenchmarkResult]


def select_tuning_winner(
    key: RoutedGemmShapeKey,
    candidates: Iterable[RoutedGemmKernelConfig],
    benchmark: Benchmark,
    *,
    predicates: Iterable[CandidatePredicate] = (),
    reset_output: Callable[[], None] | None = None,
) -> RoutedGemmBenchmarkResult:
    """Benchmark safe candidates and choose deterministically on equal timing."""

    safe = sorted(
        {
            candidate
            for candidate in candidates
            if all(predicate(key, candidate) for predicate in predicates)
        }
    )
    if not safe:
        raise RuntimeError("no safe routed GEMM tuning candidates")
    results: list[RoutedGemmBenchmarkResult] = []
    for candidate in safe:
        if reset_output is not None:
            reset_output()
        result = benchmark(candidate)
        if result.config != candidate:
            raise ValueError("benchmark result configuration does not match candidate")
        results.append(result)
    return min(results, key=lambda result: (result.measured_us, result.config))


_T = TypeVar("_T")


class RoutedGemmAutotuneMap:
    """Thread-safe exact-key map with single-flight cache-miss resolution."""

    def __init__(self, mode: str = "off") -> None:
        self.mode = normalize_routed_gemm_tuning_mode(mode)
        self._entries: dict[str, object] = {}
        self._resolving: set[str] = set()
        self._condition = Condition(RLock())

    def get(self, key: RoutedGemmShapeKey) -> object | None:
        if self.mode == "off":
            return None
        with self._condition:
            return self._entries.get(key.canonical())

    def publish(self, key: RoutedGemmShapeKey, value: _T) -> _T:
        if self.mode == "off":
            return value
        with self._condition:
            self._entries[key.canonical()] = value
            self._condition.notify_all()
        return value

    def resolve(self, key: RoutedGemmShapeKey, factory: Callable[[], _T]) -> _T:
        """Return one value, invoking ``factory`` once for concurrent misses."""

        if self.mode == "off":
            return factory()
        canonical = key.canonical()
        with self._condition:
            while canonical in self._resolving:
                self._condition.wait()
            existing = self._entries.get(canonical)
            if existing is not None:
                return existing  # type: ignore[return-value]
            if self.mode == "warmup_only":
                raise LookupError(
                    "routed GEMM warmup-only cache has no compatible entry for shape"
                )
            self._resolving.add(canonical)
        try:
            value = factory()
        except BaseException:
            with self._condition:
                self._resolving.discard(canonical)
                self._condition.notify_all()
            raise
        with self._condition:
            self._entries[canonical] = value
            self._resolving.discard(canonical)
            self._condition.notify_all()
        return value

    def snapshot(self) -> dict[str, object]:
        if self.mode == "off":
            return {}
        with self._condition:
            return dict(self._entries)


_MIRAI_CANDIDATES = (
    RoutedGemmKernelConfig(64, 32, 4, 2, False),
    RoutedGemmKernelConfig(64, 64, 4, 3, False),
    RoutedGemmKernelConfig(128, 32, 4, 3, False),
    RoutedGemmKernelConfig(128, 64, 8, 3, False),
)


def routed_gemm_candidate_registry(
    *, implementation: str, role: str
) -> tuple[RoutedGemmKernelConfig, ...]:
    """Return the finite Mirai launch space for a supported kernel role."""

    normalized_implementation = str(implementation).strip().lower()
    normalized_role = str(role).strip().lower()
    if normalized_implementation not in {"indexed_sm80", "regular_tma_sm90"}:
        raise ValueError(f"unsupported routed GEMM implementation {implementation!r}")
    if normalized_role not in {"forward", "dx", "dw", "weighted"}:
        raise ValueError(f"unsupported routed GEMM tuning role {role!r}")
    candidates = _MIRAI_CANDIDATES
    if normalized_implementation == "regular_tma_sm90":
        candidates = tuple(config for config in candidates if config.block_k >= 32)
    if normalized_role == "weighted":
        candidates = tuple(config for config in candidates if config.block_n <= 128)
    return candidates


def build_routed_gemm_environment_fingerprint(
    tensor: object,
    *,
    kernel_abi_fingerprint: str,
    compiler_target: str = "",
) -> RoutedGemmEnvironmentFingerprint:
    """Build the persistence identity at the eager CUDA execution boundary."""

    import torch

    from mirai.core.persistence.routed_gemm_autotune import (
        RoutedGemmEnvironmentFingerprint,
    )

    device = getattr(tensor, "device", None)
    if device is None or device.type != "cuda":
        raise ValueError("routed GEMM autotuning requires a CUDA tensor")
    index = device.index if device.index is not None else torch.cuda.current_device()
    properties = torch.cuda.get_device_properties(index)
    capability = torch.cuda.get_device_capability(index)
    triton_version = _module_version("triton")
    runtime = str(torch.version.cuda or "unknown")
    target = str(compiler_target).strip() or f"sm{capability[0]}{capability[1]}"
    driver = _cuda_driver_class(torch)
    return RoutedGemmEnvironmentFingerprint(
        backend="cuda",
        compute_capability=tuple(capability),
        sm_count=int(properties.multi_processor_count),
        shared_memory_bytes=int(
            getattr(properties, "shared_memory_per_block_optin", 0)
            or properties.shared_memory_per_block
        ),
        cuda_runtime_class=runtime,
        cuda_driver_class=driver,
        torch_version=str(torch.__version__),
        triton_version=triton_version,
        kernel_abi_fingerprint=str(kernel_abi_fingerprint),
        compiler_target=target,
    )


def build_routed_gemm_shape_key(
    activation: object,
    weight: object,
    counts: Sequence[int] | object,
    *,
    implementation: str,
    role: str,
    fusion: str,
    top_k: int,
    output_dtype: object | None = None,
    accumulation_dtype: str = "float32",
    segmented: bool = False,
    dw_shape: tuple[int, int, int] | None = None,
) -> RoutedGemmShapeKey:
    """Construct a provider-agnostic exact shape key from CUDA operands."""

    import torch

    activation_device = getattr(activation, "device", None)
    weight_device = getattr(weight, "device", None)
    if activation_device is None or activation_device.type != "cuda":
        raise ValueError("routed GEMM shape keys require CUDA activation")
    if dw_shape is not None:
        if role != "dw" or weight is not None:
            raise ValueError("An implicit output layout is only valid for grouped dW.")
        weight_device = activation_device
    if weight_device != activation_device:
        raise ValueError("routed GEMM activation and weight must share a CUDA device")
    if getattr(activation, "ndim", None) != 2 or (dw_shape is None and getattr(weight, "ndim", None) != 3):
        raise ValueError("routed GEMM shape key expects rank-2 activation and rank-3 weight")
    if isinstance(counts, torch.Tensor):
        if counts.ndim != 1:
            raise ValueError("routed GEMM group counts must be rank-1")
        count_values = tuple(int(value) for value in counts.detach().to("cpu").tolist())
    else:
        count_values = tuple(int(value) for value in counts)  # type: ignore[arg-type]
    groups, k_size, n_size = dw_shape or weight.shape
    if len(count_values) != int(groups):
        raise ValueError("routed GEMM group counts must match the weight group axis")
    stats = routing_distribution_statistics(count_values)
    properties = torch.cuda.get_device_properties(activation_device)
    capability = torch.cuda.get_device_capability(activation_device)
    if dw_shape is None:
        weight_strides = weight.stride()
        pointers = (int(activation.data_ptr()), int(weight.data_ptr()))
    else:
        # The contiguous dW output is allocated by the launcher with CUDA allocator alignment.
        weight_strides = (k_size * n_size, n_size, 1)
        pointers = (int(activation.data_ptr()), 128)
    strides = tuple(map(int, (*activation.stride(), *weight_strides)))
    contiguous = bool(activation.is_contiguous() and (dw_shape is not None or weight.is_contiguous()))
    alignment = _common_power_of_two_alignment(pointers, maximum=128)
    return RoutedGemmShapeKey(
        backend="cuda",
        compute_capability=tuple(capability),
        sm_count=int(properties.multi_processor_count),
        shared_memory_bytes=int(
            getattr(properties, "shared_memory_per_block_optin", 0)
            or properties.shared_memory_per_block
        ),
        implementation=implementation,
        role=role,
        fusion=fusion,
        input_dtype=str(activation.dtype).removeprefix("torch."),
        output_dtype=str(output_dtype or activation.dtype).removeprefix("torch."),
        accumulation_dtype=accumulation_dtype,
        k_size=int(k_size),
        n_size=int(n_size),
        group_count=int(groups),
        routed_rows=sum(count_values),
        top_k=int(top_k),
        stride_class="contiguous" if contiguous else "strided:" + ",".join(map(str, strides)),
        alignment_bytes=alignment,
        segmented=bool(segmented),
        **stats,
    )


Verifier = Callable[[RoutedGemmBenchmarkResult], None]


class RoutedGemmAutotuner:
    """Runtime facade for deterministic, verified, optionally persistent tuning."""

    def __init__(
        self,
        *,
        mode: str = "off",
        environment_fingerprint: RoutedGemmEnvironmentFingerprint | None = None,
        cache_path: str | Path | None = None,
        conservative_config: RoutedGemmKernelConfig | None = None,
    ) -> None:
        self.mode = normalize_routed_gemm_tuning_mode(mode)
        self.environment_fingerprint = environment_fingerprint
        self.cache_path = Path(cache_path) if cache_path is not None else None
        self.conservative_config = conservative_config or RoutedGemmKernelConfig(
            64, 32, 4, 2, False
        )
        self._map = RoutedGemmAutotuneMap(self.mode)
        self._loaded = False
        self._load_lock = RLock()
        self._persist_lock = RLock()
        self.last_cache_status = "disabled" if self.mode == "off" else "not_loaded"

    def load(self) -> str:
        """Load compatible entries once; malformed state never reaches execution."""

        if self.mode == "off":
            return "disabled"
        with self._load_lock:
            if self._loaded:
                return self.last_cache_status
            self._loaded = True
            if self.cache_path is None:
                self.last_cache_status = "miss"
                return self.last_cache_status
            if self.environment_fingerprint is None:
                raise ValueError("persistent routed GEMM tuning requires an environment fingerprint")
            from mirai.core.persistence.routed_gemm_autotune import (
                load_routed_gemm_tuning_cache,
            )

            loaded = load_routed_gemm_tuning_cache(
                self.cache_path, self.environment_fingerprint  # type: ignore[arg-type]
            )
            self.last_cache_status = loaded.status
            if loaded.artifact is not None:
                for entry in loaded.artifact.entries:
                    self._map.publish(entry.shape_key, entry)
            return self.last_cache_status

    def cached_config(self, key: RoutedGemmShapeKey) -> RoutedGemmKernelConfig | None:
        """Read an already published winner without file access or tuning."""
        entry = self._map.get(key)
        return None if entry is None else entry.config

    def resolve_config(
        self,
        key: RoutedGemmShapeKey,
        *,
        benchmark: Benchmark | None = None,
        verify: Verifier | None = None,
        predicates: Iterable[CandidatePredicate] = (),
        reset_output: Callable[[], None] | None = None,
        samples_parity_tolerance: float = 0.0,
        warmup_write: bool = False,
    ) -> RoutedGemmKernelConfig:
        """Resolve a launch config; tuning and writes occur only under policy."""

        if self.mode == "off":
            return self.conservative_config
        self.load()
        existing = self._map.get(key)
        if existing is not None:
            return existing.config  # type: ignore[no-any-return]
        if self.mode == "warmup_only" and not warmup_write:
            raise LookupError(
                "routed GEMM warmup-only cache has no compatible entry for shape"
            )
        if benchmark is None or verify is None:
            raise ValueError("an uncached routed GEMM tuning shape requires benchmark and verify callbacks")
        from mirai.core.persistence.routed_gemm_autotune import RoutedGemmTuningEntry

        def tune_entry() -> object:
            winner = select_tuning_winner(
                key,
                routed_gemm_candidate_registry(
                    implementation=key.implementation, role=key.role
                ),
                benchmark,
                predicates=predicates,
                reset_output=reset_output,
            )
            verify(winner)
            return RoutedGemmTuningEntry.create(
                shape_key=key,
                config=winner.config,
                measured_us=winner.measured_us,
                samples=winner.samples,
                parity_tolerance=samples_parity_tolerance,
                statistic=winner.statistic,
            )

        if self.mode == "online":
            entry = self._map.resolve(key, tune_entry)
        else:
            entry = self._map.publish(key, tune_entry())
        if self.cache_path is not None:
            self.persist()
        return entry.config  # type: ignore[no-any-return]

    def persist(self) -> None:
        if self.mode == "off":
            return
        if self.cache_path is None:
            return
        if self.environment_fingerprint is None:
            raise ValueError("persistent routed GEMM tuning requires an environment fingerprint")
        from mirai.core.persistence.routed_gemm_autotune import (
            RoutedGemmTuningArtifact,
            RoutedGemmTuningEntry,
            save_routed_gemm_tuning_cache,
        )

        entries = tuple(
            value
            for value in self._map.snapshot().values()
            if isinstance(value, RoutedGemmTuningEntry)
        )
        with self._persist_lock:
            save_routed_gemm_tuning_cache(
                self.cache_path,
                RoutedGemmTuningArtifact(
                    environment_fingerprint=self.environment_fingerprint,
                    entries=entries,
                ),
            )


def _module_version(name: str) -> str:
    from importlib.metadata import PackageNotFoundError, version

    try:
        return version(name)
    except PackageNotFoundError:
        return "unavailable"


def _cuda_driver_class(torch_module: object) -> str:
    cuda = getattr(torch_module, "cuda")
    driver_version = getattr(cuda, "driver_version", None)
    if callable(driver_version):
        return str(driver_version())
    getter = getattr(getattr(torch_module, "_C", object()), "_cuda_getDriverVersion", None)
    return str(getter()) if callable(getter) else "unknown"


def _common_power_of_two_alignment(values: Iterable[int], *, maximum: int) -> int:
    alignment = 1
    while alignment < maximum and all(value % (alignment * 2) == 0 for value in values):
        alignment *= 2
    return alignment


def _require_exact_fields(
    value: Mapping[str, object], expected: set[str], label: str
) -> None:
    observed = set(value)
    if observed != expected:
        missing = sorted(expected - observed)
        unknown = sorted(observed - expected)
        raise ValueError(f"invalid {label} fields: missing={missing}, unknown={unknown}")


def _strict_int(value: object, name: str) -> int:
    if type(value) is not int:
        raise ValueError(f"{name} must be an integer")
    return value


def _strict_bool(value: object, name: str) -> bool:
    if type(value) is not bool:
        raise ValueError(f"{name} must be a boolean")
    return value


_DTYPE_ELEMENT_BYTES: dict[str, int] = {
    "float8_e4m3fn": 1,
    "float8_e5m2": 1,
    "uint8": 1,
    "int8": 1,
    "float16": 2,
    "bfloat16": 2,
    "int16": 2,
    "float32": 4,
    "int32": 4,
    "float64": 8,
    "int64": 8,
}

# Exact one-sided 95% Student-t critical values (alpha = 0.05) indexed by df = n - 1.
_STUDENT_T_95_ONE_SIDED: dict[int, float] = {
    1: 6.313752,
    2: 2.919986,
    3: 2.353363,
    4: 2.131847,
    5: 2.015048,
    6: 1.943180,
    7: 1.894579,
    8: 1.859548,
    9: 1.833113,
    10: 1.812461,
    11: 1.795885,
    12: 1.782288,
    13: 1.770933,
    14: 1.761310,
    15: 1.753050,
    16: 1.745884,
    17: 1.739607,
    18: 1.734064,
    19: 1.729133,
    20: 1.724718,
    25: 1.708141,
    30: 1.697261,
}


def _t_critical_95_one_sided(df: int) -> float:
    if df <= 0:
        return float("inf")
    if df in _STUDENT_T_95_ONE_SIDED:
        return _STUDENT_T_95_ONE_SIDED[df]
    # 4-term Cornish-Fisher expansion (Abramowitz & Stegun 26.7.5), accurate to < 1e-7 for df > 20.
    z = 1.6448536269514722
    g1 = (z**3 + z) / 4.0
    g2 = (5.0 * z**5 + 16.0 * z**3 + 3.0 * z) / 96.0
    g3 = (3.0 * z**7 + 19.0 * z**5 + 17.0 * z**3 - 15.0 * z) / 384.0
    g4 = (79.0 * z**9 + 776.0 * z**7 + 1482.0 * z**5 - 1920.0 * z**3 - 945.0 * z) / 92160.0
    return z + g1 / df + g2 / (df**2) + g3 / (df**3) + g4 / (df**4)


def estimate_routed_gemm_smem_bytes(
    key: RoutedGemmShapeKey,
    config: RoutedGemmKernelConfig,
    *,
    block_m_fwd: int = 64,
    block_m_dw: int = 64,
    epilogue_overhead_bytes: int = 4096,
) -> int:
    """Estimate shared-memory footprint with separate models for fwd/dX vs dW.

    ``forward`` / ``dx`` / ``weighted`` stage (BLOCK_M x BLOCK_K) activation tiles
    and (BLOCK_K x BLOCK_N) weight tiles across ``num_stages`` pipeline buffers.
    ``dw`` contracts along the routed-token axis M, staging two activation/grad
    tiles of shapes (BLOCK_M x BLOCK_K) and (BLOCK_M x BLOCK_N) plus a wider
    reduction epilogue.
    """

    elem_bytes = _DTYPE_ELEMENT_BYTES.get(key.input_dtype, 2)
    stages = max(1, int(config.num_stages))
    if key.role == "dw":
        tile_elems = int(block_m_dw) * (int(config.block_k) + int(config.block_n))
        # dW accumulates FP32 partials across routed segments before storing.
        dw_epilogue = int(config.block_k) * int(config.block_n) * 4
        return tile_elems * elem_bytes * stages + dw_epilogue + int(epilogue_overhead_bytes)
    tile_elems = int(block_m_fwd) * int(config.block_k) + int(config.block_k) * int(config.block_n)
    return tile_elems * elem_bytes * stages + int(epilogue_overhead_bytes)


def routed_gemm_smem_predicate(
    *,
    block_m_fwd: int = 64,
    block_m_dw: int = 64,
    max_smem_fraction: float = 0.95,
    epilogue_overhead_bytes: int = 4096,
) -> CandidatePredicate:
    """Return a role-aware SMEM candidate gate (separate fwd/dX and dW bounds)."""

    if not (0.0 < max_smem_fraction <= 1.0):
        raise ValueError("max_smem_fraction must lie in (0.0, 1.0]")

    def _predicate(key: RoutedGemmShapeKey, config: RoutedGemmKernelConfig) -> bool:
        if key.shared_memory_bytes <= 0:
            return True
        budget = int(key.shared_memory_bytes * max_smem_fraction)
        needed = estimate_routed_gemm_smem_bytes(
            key,
            config,
            block_m_fwd=block_m_fwd,
            block_m_dw=block_m_dw,
            epilogue_overhead_bytes=epilogue_overhead_bytes,
        )
        return needed <= budget

    return _predicate


def seed_candidates_from_prior(
    target_key: RoutedGemmShapeKey,
    prior_entries: Iterable[tuple[RoutedGemmShapeKey, RoutedGemmKernelConfig] | object],
    base_candidates: Iterable[RoutedGemmKernelConfig],
    *,
    max_seeded: int = 4,
) -> tuple[RoutedGemmKernelConfig, ...]:
    """Order candidate configs using capture-free coefficient-prior cross-row seeding.

    Compatible prior winners (same backend, compute capability, implementation,
    role, input/output dtypes, and K/N geometry) are ranked by proximity in
    routing load shape (log routed_rows, mean_group_rows_milli, CV) and placed
    ahead of the remaining finite registry candidates without duplicates.
    """

    ranked: list[tuple[float, RoutedGemmKernelConfig]] = []
    target_rows = max(1, int(target_key.routed_rows))
    for item in prior_entries:
        if isinstance(item, tuple) and len(item) == 2:
            prior_key, prior_cfg = item
        else:
            prior_key = getattr(item, "shape_key", None)
            prior_cfg = getattr(item, "config", None)
        if not isinstance(prior_key, RoutedGemmShapeKey) or not isinstance(
            prior_cfg, RoutedGemmKernelConfig
        ):
            continue
        if (
            prior_key.backend != target_key.backend
            or prior_key.compute_capability != target_key.compute_capability
            or prior_key.implementation != target_key.implementation
            or prior_key.role != target_key.role
            or prior_key.input_dtype != target_key.input_dtype
            or prior_key.output_dtype != target_key.output_dtype
            or prior_key.k_size != target_key.k_size
            or prior_key.n_size != target_key.n_size
        ):
            continue
        prior_rows = max(1, int(prior_key.routed_rows))
        row_dist = abs(math.log2(target_rows / prior_rows))
        cv_dist = abs(target_key.coefficient_of_variation_milli - prior_key.coefficient_of_variation_milli) / 1000.0
        mean_dist = (
            abs(target_key.mean_group_rows_milli - prior_key.mean_group_rows_milli)
            / max(1000.0, float(target_key.mean_group_rows_milli))
        )
        score = row_dist + 0.5 * cv_dist + 0.25 * mean_dist
        ranked.append((score, prior_cfg))

    ranked.sort(key=lambda pair: (pair[0], pair[1]))
    ordered: list[RoutedGemmKernelConfig] = []
    seen: set[RoutedGemmKernelConfig] = set()
    for _, cfg in ranked:
        if len(ordered) >= max(0, int(max_seeded)):
            break
        if cfg not in seen:
            seen.add(cfg)
            ordered.append(cfg)
    for cfg in base_candidates:
        if cfg not in seen:
            seen.add(cfg)
            ordered.append(cfg)
    return tuple(ordered)


@dataclass(frozen=True)
class PairedBankMeasurement:
    """Interleaved AB/BA paired speedup summary on one routing trace bank."""

    bank_id: str
    baseline: RoutedGemmKernelConfig
    candidate: RoutedGemmKernelConfig
    baseline_us: tuple[float, ...]
    candidate_us: tuple[float, ...]
    median_speedup: float
    geomean_speedup: float
    ci_low: float
    samples: int

    def __post_init__(self) -> None:
        if not str(self.bank_id).strip():
            raise ValueError("bank_id must be non-empty")
        if len(self.baseline_us) != len(self.candidate_us) or len(self.baseline_us) == 0:
            raise ValueError("paired benchmark requires equal, non-empty sample tuples")
        if self.samples != len(self.baseline_us):
            raise ValueError("samples must match paired measurement count")
        if not (
            math.isfinite(self.median_speedup)
            and math.isfinite(self.geomean_speedup)
            and math.isfinite(self.ci_low)
        ):
            raise ValueError("paired benchmark statistics must be finite")

    def to_dict(self) -> dict[str, object]:
        return {
            "bank_id": self.bank_id,
            "baseline": self.baseline.to_dict(),
            "candidate": self.candidate.to_dict(),
            "median_speedup": self.median_speedup,
            "geomean_speedup": self.geomean_speedup,
            "ci_low": self.ci_low,
            "samples": self.samples,
        }


def run_interleaved_paired_benchmark(
    baseline: RoutedGemmKernelConfig,
    candidate: RoutedGemmKernelConfig,
    measure_us: Callable[[RoutedGemmKernelConfig, int], float],
    *,
    bank_id: str,
    rounds: int = 8,
    reset_output: Callable[[], None] | None = None,
) -> PairedBankMeasurement:
    """Measure ``candidate`` vs ``baseline`` using alternating AB/BA pairs.

    Alternating execution order across rounds cancels monotonic thermal/clock
    drift. ``ci_low`` is the exact one-sided 95% Student-t lower confidence
    bound on the paired geometric speedup ``baseline_us / candidate_us``.
    """

    if int(rounds) < 2:
        raise ValueError("interleaved paired benchmark requires rounds >= 2")
    base_samples: list[float] = []
    cand_samples: list[float] = []
    for round_idx in range(int(rounds)):
        if round_idx % 2 == 0:
            if reset_output is not None:
                reset_output()
            b_us = float(measure_us(baseline, round_idx))
            if reset_output is not None:
                reset_output()
            c_us = float(measure_us(candidate, round_idx))
        else:
            if reset_output is not None:
                reset_output()
            c_us = float(measure_us(candidate, round_idx))
            if reset_output is not None:
                reset_output()
            b_us = float(measure_us(baseline, round_idx))
        if not (math.isfinite(b_us) and b_us > 0.0 and math.isfinite(c_us) and c_us > 0.0):
            raise ValueError("paired benchmark timings must be finite and strictly positive")
        base_samples.append(b_us)
        cand_samples.append(c_us)

    ratios = [b / c for b, c in zip(base_samples, cand_samples, strict=True)]
    log_ratios = [math.log(r) for r in ratios]
    n = len(log_ratios)
    mean_log = sum(log_ratios) / n
    var_log = sum((lr - mean_log) ** 2 for lr in log_ratios) / (n - 1)
    se_log = math.sqrt(max(0.0, var_log) / n)
    t_crit = _t_critical_95_one_sided(n - 1)
    ci_low = math.exp(mean_log - t_crit * se_log)
    geomean = math.exp(mean_log)
    sorted_r = sorted(ratios)
    mid = n // 2
    median = sorted_r[mid] if n % 2 == 1 else 0.5 * (sorted_r[mid - 1] + sorted_r[mid])
    return PairedBankMeasurement(
        bank_id=str(bank_id).strip(),
        baseline=baseline,
        candidate=candidate,
        baseline_us=tuple(base_samples),
        candidate_us=tuple(cand_samples),
        median_speedup=median,
        geomean_speedup=geomean,
        ci_low=ci_low,
        samples=n,
    )


@dataclass(frozen=True)
class TwoBankPromotionDecision:
    """Audit decision requiring paired CI_low > threshold on two independent banks."""

    promoted: bool
    reason: str
    winner: RoutedGemmKernelConfig
    baseline: RoutedGemmKernelConfig
    candidate: RoutedGemmKernelConfig
    bank_a: PairedBankMeasurement
    bank_b: PairedBankMeasurement
    min_ci_low: float

    def to_dict(self) -> dict[str, object]:
        return {
            "promoted": self.promoted,
            "reason": self.reason,
            "winner": self.winner.to_dict(),
            "baseline": self.baseline.to_dict(),
            "candidate": self.candidate.to_dict(),
            "bank_a": self.bank_a.to_dict(),
            "bank_b": self.bank_b.to_dict(),
            "min_ci_low": self.min_ci_low,
        }


def evaluate_two_bank_promotion(
    bank_a: PairedBankMeasurement,
    bank_b: PairedBankMeasurement,
    *,
    min_ci_low: float = 1.0,
    min_samples_per_bank: int = 4,
) -> TwoBankPromotionDecision:
    """Promote ``candidate`` iff ``ci_low > min_ci_low`` strictly on both independent banks."""

    if bank_a.baseline != bank_b.baseline or bank_a.candidate != bank_b.candidate:
        raise ValueError("two-bank promotion requires matching baseline and candidate configs")
    if not math.isfinite(min_ci_low) or min_ci_low < 1.0:
        raise ValueError("min_ci_low must be finite and >= 1.0")
    if int(min_samples_per_bank) < 2:
        raise ValueError("min_samples_per_bank must be >= 2")

    baseline = bank_a.baseline
    candidate = bank_a.candidate
    if bank_a.bank_id == bank_b.bank_id:
        return TwoBankPromotionDecision(
            promoted=False,
            reason="duplicate_bank_id",
            winner=baseline,
            baseline=baseline,
            candidate=candidate,
            bank_a=bank_a,
            bank_b=bank_b,
            min_ci_low=float(min_ci_low),
        )
    if bank_a.samples < min_samples_per_bank or bank_b.samples < min_samples_per_bank:
        return TwoBankPromotionDecision(
            promoted=False,
            reason="insufficient_samples",
            winner=baseline,
            baseline=baseline,
            candidate=candidate,
            bank_a=bank_a,
            bank_b=bank_b,
            min_ci_low=float(min_ci_low),
        )

    pass_a = bank_a.ci_low > min_ci_low
    pass_b = bank_b.ci_low > min_ci_low
    if pass_a and pass_b:
        return TwoBankPromotionDecision(
            promoted=True,
            reason="promoted_two_bank",
            winner=candidate,
            baseline=baseline,
            candidate=candidate,
            bank_a=bank_a,
            bank_b=bank_b,
            min_ci_low=float(min_ci_low),
        )
    if pass_a and not pass_b:
        reason = f"single_bank_overfit:{bank_b.bank_id}"
    elif pass_b and not pass_a:
        reason = f"single_bank_overfit:{bank_a.bank_id}"
    else:
        reason = "both_banks_below_threshold"
    return TwoBankPromotionDecision(
        promoted=False,
        reason=reason,
        winner=baseline,
        baseline=baseline,
        candidate=candidate,
        bank_a=bank_a,
        bank_b=bank_b,
        min_ci_low=float(min_ci_low),
    )
