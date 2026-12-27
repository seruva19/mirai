"""Model-agnostic attention backend registry and dispatch.

FlashAttention-3 and FlashAttention-4 interfaces follow the official
Dao-AILab implementation. FA4's Hopper/Blackwell implementation accompanies
arXiv:2603.05451; performance claims from that paper require independent
measurement for each Mirai workload.
"""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass
from functools import lru_cache
import importlib
import os
from typing import TYPE_CHECKING, Any, Callable

import torch
import torch.nn.functional as F

if TYPE_CHECKING:
    from mirai.core.models.block_sparse_video_attention import SparseVideoAttentionTrainPolicy
    from mirai.core.models.nvfp4_sparse_attention import VSQARequest

try:  # torch>=2.3
    from torch.nn.attention import SDPBackend, sdpa_kernel
except Exception:  # pragma: no cover - unsupported torch build
    SDPBackend = None
    sdpa_kernel = None


@dataclass(frozen=True)
class AttentionBackendSpec:
    name: str
    engine: str
    minimum_cuda_capability: tuple[int, int] | None = None
    modules: tuple[str, ...] = ()
    function: str = ""
    varlen_function: str = ""


@dataclass(frozen=True)
class AttentionBackendStatus:
    name: str
    available: bool
    reason: str
    cuda_capability: tuple[int, int] | None


ATTENTION_BACKEND_SPECS = {
    "auto": AttentionBackendSpec("auto", "sdpa"),
    "cudnn": AttentionBackendSpec("cudnn", "sdpa"),
    "flash": AttentionBackendSpec(
        "flash",
        "sdpa",
        minimum_cuda_capability=(8, 0),
    ),
    "flash3": AttentionBackendSpec(
        "flash3",
        "external",
        minimum_cuda_capability=(9, 0),
        modules=("flash_attn_interface", "flash_attn_3.flash_attn_interface"),
        function="flash_attn_func",
        varlen_function="flash_attn_varlen_func",
    ),
    "flash4": AttentionBackendSpec(
        "flash4",
        "external",
        minimum_cuda_capability=(9, 0),
        modules=("flash_attn.cute",),
        function="flash_attn_func",
        varlen_function="flash_attn_varlen_func",
    ),
    # Public APIs from https://github.com/thu-ml/SageAttention.
    "sage": AttentionBackendSpec(
        "sage", "sage", minimum_cuda_capability=(8, 0),
        modules=("sageattention",),
        function="sageattn_qk_int8_pv_fp16_triton",
        varlen_function="sageattn_varlen",
    ),
    "sage2": AttentionBackendSpec(
        "sage2", "sage", minimum_cuda_capability=(8, 9),
        modules=("sageattention",),
        function="sageattn",
    ),
    "flashinfer_nvfp4_sm120": AttentionBackendSpec(
        "flashinfer_nvfp4_sm120", "flashinfer_dit", minimum_cuda_capability=(12, 0),
    ),
    "open_vc": AttentionBackendSpec("open_vc", "open_vc"),
    "vc_fp8": AttentionBackendSpec("vc_fp8", "lowbit_reference"),
    "mx_fp4": AttentionBackendSpec("mx_fp4", "lowbit_reference"),
    "mx_fp4_native_qk": AttentionBackendSpec("mx_fp4_native_qk", "lowbit_native_mxfp4"),
    "mx_fp4_sequence_v": AttentionBackendSpec("mx_fp4_sequence_v", "lowbit_reference"),
    "mx_fp4_sequence_v_native": AttentionBackendSpec("mx_fp4_sequence_v_native", "lowbit_native_mxfp4"),
    "mx_fp4_sequence_v_triton_pnq": AttentionBackendSpec("mx_fp4_sequence_v_triton_pnq", "lowbit_native_mxfp4"),
    "mx_fp4_sequence_v_triton_fused": AttentionBackendSpec("mx_fp4_sequence_v_triton_fused", "lowbit_native_mxfp4"),
    "mx_fp4_sequence_v_cuda": AttentionBackendSpec("mx_fp4_sequence_v_cuda", "lowbit_kernel"),
    "vc_fp8_cuda": AttentionBackendSpec("vc_fp8_cuda", "lowbit_kernel"),
    "mx_fp4_cuda": AttentionBackendSpec("mx_fp4_cuda", "lowbit_kernel"),
    "nvfp4_vsqa": AttentionBackendSpec("nvfp4_vsqa", "lowbit_reference"),
    "nvfp4_vsqa_native_qk": AttentionBackendSpec("nvfp4_vsqa_native_qk", "lowbit_native_qk"),
    "nvfp4_vsqa_compiled_efq": AttentionBackendSpec("nvfp4_vsqa_compiled_efq", "lowbit_native_compiled_efq"),
    "nvfp4_vsqa_triton_efq": AttentionBackendSpec("nvfp4_vsqa_triton_efq", "lowbit_native_triton_efq"),
    "qk4v8_mpfa": AttentionBackendSpec("qk4v8_mpfa", "lowbit_reference"),
    "qk4v8_mpfa_native": AttentionBackendSpec("qk4v8_mpfa_native", "lowbit_native_mpfa"),
    "nvfp4_vsqa_cuda": AttentionBackendSpec("nvfp4_vsqa_cuda", "lowbit_kernel"),
    "qk4v8_mpfa_cuda": AttentionBackendSpec("qk4v8_mpfa_cuda", "lowbit_kernel"),
    "flex": AttentionBackendSpec(
        "flex",
        "flex",
        modules=("torch.nn.attention.flex_attention",),
        function="flex_attention",
        varlen_function="flex_attention",
    ),
}
ALLOWED_ATTENTION_BACKENDS = frozenset(ATTENTION_BACKEND_SPECS)
VSQA_BACKENDS = frozenset({"nvfp4_vsqa", "nvfp4_vsqa_native_qk", "nvfp4_vsqa_compiled_efq", "nvfp4_vsqa_triton_efq", "nvfp4_vsqa_cuda"})
_SAGE_CAPABILITIES = {
    "sage": {(8, 0), (8, 6), (8, 9), (9, 0)},
    "sage2": {(8, 9), (9, 0), (12, 0), (12, 1)},
}
_LOWBIT_BACKENDS = frozenset({"vc_fp8", "mx_fp4", "mx_fp4_native_qk",
                              "mx_fp4_sequence_v", "mx_fp4_sequence_v_native",
                              "mx_fp4_sequence_v_triton_pnq", "mx_fp4_sequence_v_triton_fused",
                              "mx_fp4_sequence_v_cuda", "vc_fp8_cuda", "mx_fp4_cuda",
                              "nvfp4_vsqa", "nvfp4_vsqa_native_qk", "nvfp4_vsqa_compiled_efq", "nvfp4_vsqa_triton_efq",
                              "qk4v8_mpfa", "qk4v8_mpfa_native",
                              "nvfp4_vsqa_cuda", "qk4v8_mpfa_cuda"})


def _lowbit_policy(name: str, *, vsqa: VSQARequest | None = None):
    from mirai.core.models.lowbit_dit_attention import LowBitAttentionPolicy, LowBitMode

    if name in {"nvfp4_vsqa_native_qk", "nvfp4_vsqa_compiled_efq", "nvfp4_vsqa_triton_efq"}:
        mode = "nvfp4_vsqa"
    elif name == "mx_fp4_native_qk":
        mode = "mx_fp4"
    elif name in {"mx_fp4_sequence_v", "mx_fp4_sequence_v_native", "mx_fp4_sequence_v_triton_pnq", "mx_fp4_sequence_v_triton_fused", "mx_fp4_sequence_v_cuda"}:
        mode = "mx_fp4_sequence_v"
    elif name == "qk4v8_mpfa_native":
        mode = "qk4v8_mpfa"
    else:
        mode = name.removesuffix("_cuda")
    return LowBitAttentionPolicy(LowBitMode(mode), vsqa=vsqa)


def normalize_attention_backend(value: str) -> str:
    name = str(value).strip().lower()
    if name not in ATTENTION_BACKEND_SPECS:
        raise ValueError(
            "attention backend must be one of: "
            + ", ".join(ATTENTION_BACKEND_SPECS)
            + f"; got {value!r}."
        )
    return name


def _cuda_capability(device: torch.device) -> tuple[int, int] | None:
    resolved = torch.device(device)
    if resolved.type != "cuda" or not torch.cuda.is_available():
        return None
    return tuple(int(v) for v in torch.cuda.get_device_capability(resolved))


@lru_cache(maxsize=None)
def _flex_attention_api() -> tuple[Callable[..., Any], Callable[..., Any]]:
    """Return ``(flex_attention, create_block_mask)`` from the installed torch.

    FlexAttention is imported at its execution seam because the module pulls in
    the higher-order-op and compile machinery, which no other backend needs.
    """
    module = importlib.import_module("torch.nn.attention.flex_attention")
    flex = getattr(module, "flex_attention", None)
    create_block_mask = getattr(module, "create_block_mask", None)
    if not callable(flex) or not callable(create_block_mask):
        raise RuntimeError(
            "flex backend is unavailable (torch.nn.attention.flex_attention is "
            "incomplete in this torch build)."
        )
    return flex, create_block_mask


@lru_cache(maxsize=None)
def _load_external_function(name: str, *, varlen: bool) -> Callable[..., Any]:
    spec = ATTENTION_BACKEND_SPECS[name]
    symbol = spec.varlen_function if varlen else spec.function
    failures: list[str] = []
    for module_name in spec.modules:
        try:
            module = importlib.import_module(module_name)
        except Exception as exc:
            failures.append(f"{module_name}: {type(exc).__name__}")
            continue
        function = getattr(module, symbol, None)
        if callable(function):
            return function
        failures.append(f"{module_name}: missing {symbol}")
    detail = "; ".join(failures) or "no module candidates"
    raise RuntimeError(f"{name} backend is unavailable ({detail}).")


def attention_backend_status(
    name: str,
    *,
    device: torch.device,
    varlen: bool = False,
) -> AttentionBackendStatus:
    resolved = normalize_attention_backend(name)
    spec = ATTENTION_BACKEND_SPECS[resolved]
    capability = _cuda_capability(torch.device(device))
    if resolved == "auto" and not varlen:
        return AttentionBackendStatus(resolved, True, "PyTorch automatic SDPA", capability)
    if resolved == "auto":
        candidates = tuple(
            attention_backend_status(name, device=device, varlen=True)
            for name in ("flash4", "flash3")
        )
        if any(status.available for status in candidates):
            return AttentionBackendStatus(
                resolved,
                True,
                "automatic packed FA4-to-FA3 selection",
                capability,
            )
        return AttentionBackendStatus(
            resolved,
            True,
            "PyTorch SDPA packed reference fallback ("
            + "; ".join(f"{status.name}: {status.reason}" for status in candidates)
            + ")",
            capability,
        )
    if spec.engine == "lowbit_reference":
        return AttentionBackendStatus(resolved, True, "bounded eager PyTorch reference", capability)
    if spec.engine == "lowbit_native_qk":
        from mirai.core.models.nvfp4_sparse_attention import native_vsqa_qk_status

        available, reason = native_vsqa_qk_status(torch.device(device))
        if available and varlen:
            available, reason = False, "native VSQA QK requires a fixed-length video layout and learned gate"
        return AttentionBackendStatus(resolved, available, reason, capability)
    if spec.engine == "lowbit_native_compiled_efq":
        from mirai.core.models.nvfp4_sparse_attention import native_vsqa_compiled_efq_status

        available, reason = native_vsqa_compiled_efq_status(torch.device(device))
        if available and varlen:
            available, reason = False, "compiled EFQ requires a fixed-length video layout and learned gate"
        return AttentionBackendStatus(resolved, available, reason, capability)
    if spec.engine == "lowbit_native_triton_efq":
        from mirai.core.models.nvfp4_sparse_attention import native_vsqa_triton_efq_status

        available, reason = native_vsqa_triton_efq_status(torch.device(device))
        if available and varlen:
            available, reason = False, "Triton EFQ/PV requires a fixed-length video layout and learned gate"
        return AttentionBackendStatus(resolved, available, reason, capability)
    if spec.engine == "lowbit_native_mxfp4":
        from mirai.core.models.lowbit_dit_attention import native_mxfp4_attention_status

        available, reason = native_mxfp4_attention_status(torch.device(device))
        return AttentionBackendStatus(resolved, available, reason, capability)
    if spec.engine == "lowbit_native_mpfa":
        from mirai.core.models.nvfp4_sparse_attention import native_mpfa_status

        available, reason = native_mpfa_status(torch.device(device))
        return AttentionBackendStatus(resolved, available, reason, capability)
    if spec.engine == "lowbit_kernel":
        from mirai.core.models.lowbit_dit_attention import lowbit_kernel_status

        available, reason = lowbit_kernel_status(_lowbit_policy(resolved).mode, torch.device(device))
        return AttentionBackendStatus(resolved, available, reason, capability)
    if spec.engine == "flex":
        # FlexAttention has an eager reference lowering, so it is functional on
        # any device; only a fused CUDA execution needs a compiled kernel.
        try:
            _flex_attention_api()
        except Exception as exc:
            return AttentionBackendStatus(
                resolved,
                False,
                f"flex backend is unavailable ({type(exc).__name__}).",
                capability,
            )
        return AttentionBackendStatus(
            resolved, True, "PyTorch FlexAttention", capability
        )
    if spec.engine == "open_vc":
        if varlen:
            return AttentionBackendStatus(
                resolved, False, "Open-VC does not support packed variable-length attention", capability
            )
        from mirai.core.models.open_vc_attention import open_vc_status

        available, reason = open_vc_status(torch.device(device))
        return AttentionBackendStatus(resolved, available, reason, capability)
    if capability is None:
        return AttentionBackendStatus(resolved, False, "CUDA device required", None)
    if spec.engine == "flashinfer_dit":
        if capability != (12, 0):
            return AttentionBackendStatus(resolved, False, "requires SM120 (compute capability 12.0)", capability)
        try:
            from mirai.core.models.flashinfer_dit_ops import _api
            api = _api(torch.device(device), sm120=True)
            if not callable(getattr(api, "minimax_h3_sm120_varlen_attention_nvfp4", None)):
                raise RuntimeError("FlashInfer NVFP4 varlen attention is unavailable")
        except Exception as exc:
            return AttentionBackendStatus(resolved, False, str(exc), capability)
        return AttentionBackendStatus(resolved, True, "FlashInfer NVFP4 varlen attention", capability)
    minimum = spec.minimum_cuda_capability
    if minimum is not None and capability < minimum:
        return AttentionBackendStatus(
            resolved,
            False,
            f"requires compute capability {minimum[0]}.{minimum[1]} or newer",
            capability,
        )
    if resolved in _SAGE_CAPABILITIES and capability not in _SAGE_CAPABILITIES[resolved]:
        return AttentionBackendStatus(
            resolved, False, "CUDA architecture is outside the supported Sage kernel set", capability
        )
    if spec.engine == "sdpa":
        if sdpa_kernel is None or SDPBackend is None:
            return AttentionBackendStatus(
                resolved,
                False,
                "torch.nn.attention backend selection is unavailable",
                capability,
            )
        if resolved == "flash" and not torch.backends.cuda.is_flash_attention_available():
            return AttentionBackendStatus(
                resolved,
                False,
                "PyTorch Flash Attention is not compiled in",
                capability,
            )
        if resolved == "cudnn" and not torch.backends.cudnn.is_available():
            return AttentionBackendStatus(
                resolved,
                False,
                "cuDNN is unavailable",
                capability,
            )
        return AttentionBackendStatus(resolved, True, "PyTorch SDPA backend", capability)
    try:
        function = _load_external_function(resolved, varlen=varlen and resolved != "sage2")
    except RuntimeError as exc:
        return AttentionBackendStatus(resolved, False, str(exc), capability)
    if resolved == "sage2":
        # The dispatcher can import even when the architecture-specific
        # extensions were omitted from the upstream build.
        architecture = "SM90" if capability == (9, 0) else "SM89"
        if getattr(function, "__globals__", {}).get(f"{architecture}_ENABLED") is False:
            return AttentionBackendStatus(
                resolved, False, f"SageAttention was built without {architecture} kernels", capability,
            )
    return AttentionBackendStatus(resolved, True, "external kernel available", capability)


@lru_cache(maxsize=None)
def _varlen_backward_probe(name: str, device_index: int) -> tuple[bool, str]:
    """Execute one minimal packed backward and report whether it succeeded.

    A FlashAttention distribution can ship forward kernels only; its varlen
    entry point then imports and runs, and only the backward call raises. The
    presence of the symbol is therefore not evidence that the backend can train,
    and the sole deterministic evidence is running a backward once. The result
    is cached per backend and device, so the probe costs one tiny kernel launch.
    """
    try:
        function = _load_external_function(name, varlen=True)
    except RuntimeError as exc:
        return False, str(exc)
    device = torch.device("cuda", device_index)
    tokens, heads, head_dim = 8, 1, 64
    tensors = [
        torch.randn(
            tokens,
            heads,
            head_dim,
            device=device,
            dtype=torch.bfloat16,
            requires_grad=True,
        )
        for _ in range(3)
    ]
    offsets = torch.tensor([0, tokens], device=device, dtype=torch.int32)
    try:
        result = function(
            q=tensors[0],
            k=tensors[1],
            v=tensors[2],
            cu_seqlens_q=offsets,
            cu_seqlens_k=offsets,
            max_seqlen_q=tokens,
            max_seqlen_k=tokens,
            causal=False,
        )
        output = result[0] if isinstance(result, tuple) else result
        output.float().square().sum().backward()
    except Exception as exc:  # kernel, build, and dispatch failures alike
        return False, f"{name} varlen backward failed ({type(exc).__name__}: {exc})"
    if any(tensor.grad is None for tensor in tensors):
        return False, f"{name} varlen backward produced no input gradients"
    return True, "external kernel supports varlen forward and backward"


def varlen_attention_backward_status(
    name: str,
    *,
    device: torch.device,
) -> AttentionBackendStatus:
    """Availability of ``name`` for packed attention that must also backpropagate.

    Extends :func:`attention_backend_status` with the one property the registry
    cannot infer from imports. External kernels are probed by execution; engines
    with a PyTorch autograd definition are reported as their forward status.
    """
    status = attention_backend_status(name, device=device, varlen=True)
    if not status.available:
        return status
    if status.name in _SAGE_CAPABILITIES:
        return AttentionBackendStatus(status.name, False, "SageAttention is inference-only", status.cuda_capability)
    if status.name == "flashinfer_nvfp4_sm120":
        return AttentionBackendStatus(status.name, False, "FlashInfer NVFP4 attention is inference-only", status.cuda_capability)
    if status.name in _LOWBIT_BACKENDS:
        return AttentionBackendStatus(status.name, False, "low-bit attention is inference-only", status.cuda_capability)
    if ATTENTION_BACKEND_SPECS[status.name].engine != "external":
        return status
    resolved = torch.device(device)
    index = resolved.index if resolved.index is not None else torch.cuda.current_device()
    supported, reason = _varlen_backward_probe(status.name, int(index))
    return AttentionBackendStatus(
        status.name, supported, reason, status.cuda_capability
    )


def probe_attention_backends(
    *,
    device: torch.device,
    varlen: bool = False,
) -> tuple[AttentionBackendStatus, ...]:
    """Return deterministic availability evidence for every configured backend."""
    return tuple(
        attention_backend_status(name, device=device, varlen=varlen)
        for name in ATTENTION_BACKEND_SPECS
    )


def _require_backend(
    name: str,
    *,
    device: torch.device,
    varlen: bool = False,
) -> str:
    resolved = normalize_attention_backend(name)
    status = attention_backend_status(resolved, device=device, varlen=varlen)
    if not status.available:
        raise RuntimeError(f"attention backend {resolved!r} is unavailable: {status.reason}.")
    return resolved


def _sdpa_selection(name: str) -> list[Any] | None:
    if name == "auto":
        if (
            torch.are_deterministic_algorithms_enabled()
            and sdpa_kernel is not None
            and SDPBackend is not None
        ):
            return [SDPBackend.MATH]
        return None
    if sdpa_kernel is None or SDPBackend is None:
        raise RuntimeError("explicit SDPA selection requires torch.nn.attention.")
    if name == "cudnn":
        return [SDPBackend.CUDNN_ATTENTION]
    if name == "flash":
        return [SDPBackend.FLASH_ATTENTION]
    raise ValueError(f"{name!r} is not a PyTorch SDPA backend.")


def _flex_compile_enabled() -> bool:
    return callable(getattr(torch, "compile", None)) and not any(
        os.getenv(flag, "").lower() in {"1", "true", "yes", "on"}
        for flag in ("TORCH_COMPILE_DISABLE", "TORCHDYNAMO_DISABLE")
    )


@lru_cache(maxsize=1)
def _compiled_flex_attention(flex: Callable[..., Any]) -> Callable[..., Any]:
    try:
        return torch.compile(flex)
    except (ImportError, RuntimeError, NotImplementedError):
        return flex


def _dispatch_flex(query: torch.Tensor, *args: Any, **kwargs: Any) -> Any:
    flex, _ = _flex_attention_api()
    if query.device.type == "cuda" and _flex_compile_enabled():
        flex = _compiled_flex_attention(flex)
    return flex(query, *args, **kwargs)


def flex_attention_function(*, compiled: bool = False) -> Callable[..., Any]:
    """Resolve compiled FlexAttention on CUDA at call time, including during graph capture."""
    return _dispatch_flex if compiled else _flex_attention_api()[0]


def flex_document_ids(cu_seqlens: torch.Tensor, *, total: int) -> torch.Tensor:
    """Map every packed token position to the index of the sample owning it."""
    offsets = cu_seqlens.to(device=cu_seqlens.device, dtype=torch.int64)
    if offsets.ndim != 1 or offsets.numel() < 2:
        raise ValueError("Packed cumulative sequence lengths must hold at least one sample.")
    if offsets.is_cuda and torch.cuda.is_current_stream_capturing():
        torch._assert_async((offsets[0] == 0) & (offsets[-1] == total), "Invalid packed boundaries")
    elif int(offsets[0]) != 0 or int(offsets[-1]) != int(total):
        raise ValueError(
            "Packed cumulative sequence lengths must start at 0 and end at the "
            f"token count; got {int(offsets[0])}..{int(offsets[-1])} for {int(total)} tokens."
        )
    positions = torch.arange(int(total), device=offsets.device)
    # right=True places a position exactly on a boundary in the sample that
    # starts there, so token cu_seqlens[i] belongs to sample i, not i-1.
    return torch.bucketize(positions, offsets[1:], right=True)


def flex_document_block_mask(
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    *,
    query_tokens: int,
    key_tokens: int,
    device: torch.device,
    compile_mask: bool,
) -> Any:
    """Build the varlen document ``BlockMask`` that isolates packed samples.

    ``compile_mask`` selects the compiled mask construction. The eager
    construction evaluates the mask over the full ``[Q, KV]`` grid, so it is
    only appropriate for the small shapes used by reference verification.
    """
    _, create_block_mask = _flex_attention_api()
    stream = torch.cuda.current_stream(device) if device.type == "cuda" else None
    capturing = stream is not None and torch.cuda.is_current_stream_capturing()
    compile_mask = bool(compile_mask and stream is not None and _flex_compile_enabled())
    args = (create_block_mask, cu_seqlens_q, cu_seqlens_k, query_tokens, key_tokens, device)
    # CUDA inference tensors have neither a mutation counter nor a sync-free
    # value key. Captured tensors can also change on replay without a version bump.
    offsets = (cu_seqlens_q, cu_seqlens_k)
    if capturing or any(t.ndim != 1 or (t.device.type != "cpu" and t.is_inference()) for t in offsets):
        return _build_document_mask(*args, compile_mask and not capturing)
    revisions = tuple(tuple(t.tolist()) if t.device.type == "cpu" else t._version for t in offsets)
    return _cached_document_mask(*args, compile_mask, revisions, stream)


@lru_cache(maxsize=16)
def _cached_document_mask(
    create_block_mask: Callable[..., Any], q: torch.Tensor, k: torch.Tensor,
    query_tokens: int, key_tokens: int, device: torch.device, compile_mask: bool,
    revisions: tuple[Any, ...], stream: torch.cuda.Stream | None,
) -> Any:
    # Keep the originating tensors in the bounded key to prevent identity reuse.
    with torch.inference_mode(False):
        return _build_document_mask(create_block_mask, q, k, query_tokens, key_tokens, device, compile_mask)


def _build_document_mask(
    create_block_mask: Callable[..., Any], cu_seqlens_q: torch.Tensor, cu_seqlens_k: torch.Tensor,
    query_tokens: int, key_tokens: int, device: torch.device, compile_mask: bool,
) -> Any:
    query_documents = flex_document_ids(cu_seqlens_q, total=int(query_tokens)).to(device)
    key_documents = flex_document_ids(cu_seqlens_k, total=int(key_tokens)).to(device)

    def document_mask(
        batch: torch.Tensor,
        head: torch.Tensor,
        query_index: torch.Tensor,
        key_index: torch.Tensor,
    ) -> torch.Tensor:
        return query_documents[query_index] == key_documents[key_index]

    return create_block_mask(
        document_mask,
        None,
        None,
        int(query_tokens),
        int(key_tokens),
        device=str(device),
        _compile=bool(compile_mask),
    )


def _validate_sage_inputs(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    *,
    ndim: int,
    allow_empty_tokens: bool = False,
) -> None:
    tensors = (query, key, value)
    if torch.is_grad_enabled() and any(tensor.requires_grad for tensor in tensors):
        raise ValueError("SageAttention is inference-only.")
    if query.is_cuda and torch.cuda.is_current_stream_capturing():
        raise RuntimeError("SageAttention dispatch requires CUDA graph capture to be off.")
    if any(tensor.ndim != ndim or tensor.device != query.device for tensor in tensors):
        raise ValueError("SageAttention requires Q/K/V with the same rank and device.")
    if query.dtype not in {torch.float16, torch.bfloat16} or any(
        tensor.dtype != query.dtype for tensor in tensors
    ):
        raise ValueError("SageAttention requires matching FP16 or BF16 Q/K/V tensors.")
    if (
        key.shape != value.shape
        or key.shape[-2] == 0
        or query.shape[-2] == 0
        or query.shape[-2] % key.shape[-2]
        or query.shape[-1] != key.shape[-1]
        or not 0 < query.shape[-1] <= 128
        or (ndim == 4 and query.shape[0] != key.shape[0])
        or (not allow_empty_tokens and min(query.shape[-3], key.shape[-3]) == 0)
    ):
        raise ValueError("SageAttention requires compatible Q/K/V head, batch, and token dimensions.")


def _sage_offsets(
    offsets: torch.Tensor, tensor: torch.Tensor, maximum: int | None,
    host_offsets: tuple[int, ...] | None = None,
) -> tuple[int, ...]:
    """Accept an explicitly validated host mirror. LSE attention allows empty documents."""
    if (
        offsets.ndim != 1
        or offsets.numel() < 2
        or offsets.device != tensor.device
        or offsets.dtype not in {torch.int32, torch.int64}
    ):
        raise ValueError("SageAttention needs integer cumulative lengths on the Q/K/V device.")
    values = tuple(offsets.tolist()) if host_offsets is None else host_offsets
    if (
        len(values) != offsets.numel() or any(type(v) is not int for v in values)
        or values[0] != 0 or values[-1] != tensor.shape[0]
        or any(b < a if maximum is None else not 0 < b - a <= maximum for a, b in zip(values, values[1:]))
    ):
        if maximum is None:
            raise ValueError("SageAttention packed lengths must be nondecreasing and span the packed tensors.")
        raise ValueError("SageAttention packed lengths must describe nonempty sequences within max_seqlen.")
    return values


def dispatch_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    *,
    attn_mask: torch.Tensor | None = None,
    backend: str = "auto",
    self_attention: bool = False,
    lazy_sparse_backward: Any | None = None,
    training: bool = False,
    vsqa: VSQARequest | None = None,
    grid_thw: tuple[int, int, int] | None = None,
    sparse_video_attention_train_policy: SparseVideoAttentionTrainPolicy | None = None,
    cu_seqlens: torch.Tensor | None = None,
) -> torch.Tensor:
    """Execute attention for BSHD tensors through one explicit backend contract."""
    name = normalize_attention_backend(backend)
    if name in _LOWBIT_BACKENDS:
        if training or lazy_sparse_backward is not None:
            raise ValueError("low-bit attention is inference-only and does not support sparse backward")
        from mirai.core.models.lowbit_dit_attention import (
            execute_lowbit_kernel, lowbit_attention_reference,
            mxfp4_native_qk_attention, mxfp4_sequence_v_native_attention,
            mxfp4_sequence_v_triton_pnq_attention, mxfp4_sequence_v_triton_fused_attention,
        )
        if name == "nvfp4_vsqa_native_qk":
            from mirai.core.models.nvfp4_sparse_attention import native_vsqa_qk_attention
            function = native_vsqa_qk_attention
        elif name == "nvfp4_vsqa_compiled_efq":
            from mirai.core.models.nvfp4_sparse_attention import native_vsqa_compiled_efq_attention
            function = native_vsqa_compiled_efq_attention
        elif name == "nvfp4_vsqa_triton_efq":
            from mirai.core.models.nvfp4_sparse_attention import native_vsqa_triton_efq_attention
            function = native_vsqa_triton_efq_attention
        elif name == "qk4v8_mpfa_native":
            from mirai.core.models.nvfp4_sparse_attention import native_mpfa_attention
            function = native_mpfa_attention
        elif name == "mx_fp4_native_qk":
            function = mxfp4_native_qk_attention
        elif name == "mx_fp4_sequence_v_native":
            function = mxfp4_sequence_v_native_attention
        elif name == "mx_fp4_sequence_v_triton_pnq":
            function = mxfp4_sequence_v_triton_pnq_attention
        elif name == "mx_fp4_sequence_v_triton_fused":
            function = mxfp4_sequence_v_triton_fused_attention
        else:
            function = execute_lowbit_kernel if name.endswith("_cuda") else lowbit_attention_reference
        return function(query, key, value, policy=_lowbit_policy(name, vsqa=vsqa), attn_mask=attn_mask)
    if vsqa is not None:
        raise ValueError("VSQA request requires the nvfp4_vsqa backend")
    policy = sparse_video_attention_train_policy
    if training and self_attention and policy is not None and (policy.mode != "none" or cu_seqlens is not None):
        if name != "auto" or lazy_sparse_backward is not None:
            raise ValueError("Sparse training requires automatic attention without lazy sparse backward")
        from .block_sparse_video_attention import sparse_video_attention_train

        return sparse_video_attention_train(query, key, value, policy=policy, grid_thw=grid_thw,
                                            attn_mask=attn_mask, cu_seqlens=cu_seqlens)
    if name == "open_vc":
        if lazy_sparse_backward is not None:
            raise ValueError("Open-VC does not support lazy sparse backward")
        from mirai.core.models.open_vc_attention import open_vc_attention

        return open_vc_attention(
            query,
            key,
            value,
            permutation=None,
            self_attention=self_attention,
            attn_mask=attn_mask,
            training=training,
        )
    if lazy_sparse_backward is not None:
        from mirai.core.models.lazy_sparse_backward_attention import (
            LazySparseBackwardPolicy, lazy_sparse_backward_attention,
        )
        if not isinstance(lazy_sparse_backward, LazySparseBackwardPolicy):
            raise TypeError("lazy_sparse_backward must be a LazySparseBackwardPolicy.")
        return lazy_sparse_backward_attention(
            query, key, value, attn_mask=attn_mask, backend=name,
            self_attention=self_attention, policy=lazy_sparse_backward, training=training,
        )
    if attn_mask is not None and name != "auto":
        raise ValueError(
            "Explicit attention backends require maskless input; use 'auto' for "
            "masked attention."
        )
    if name == "flashinfer_nvfp4_sm120":
        if not self_attention:
            raise ValueError("FlashInfer NVFP4 requires an explicit self-attention layout declaration.")
        if query.ndim != 4 or query.shape != key.shape or query.shape != value.shape:
            raise ValueError("FlashInfer NVFP4 requires equal BSHD self-attention tensors; GQA and cross-attention are unsupported.")
        batch, length, heads, dim = query.shape
        offsets = torch.arange(batch + 1, device=query.device, dtype=torch.int32) * length
        result = dispatch_varlen_attention(
            query.reshape(-1, heads, dim), key.reshape(-1, heads, dim), value.reshape(-1, heads, dim),
            cu_seqlens_q=offsets, cu_seqlens_k=offsets, max_seqlen_q=length,
            max_seqlen_k=length, backend=name, self_attention=True,
        )
        return result.reshape(batch, length, heads, dim)
    if name in _SAGE_CAPABILITIES:
        _require_backend(name, device=query.device)
        _validate_sage_inputs(query, key, value, ndim=4)
        function = _load_external_function(name, varlen=False)
        return function(
            query.contiguous(), key.contiguous(), value.contiguous(),
            tensor_layout="NHD", is_causal=False,
        )
    if name in {"flash3", "flash4"}:
        _require_backend(name, device=query.device)
        function = _load_external_function(name, varlen=False)
        result = function(query, key, value, causal=False)
        return result[0] if isinstance(result, tuple) else result

    if name == "flex":
        _require_backend(name, device=query.device)
        output = _dispatch_flex(
            query.transpose(1, 2),
            key.transpose(1, 2),
            value.transpose(1, 2),
            enable_gqa=query.shape[2] != key.shape[2],
        )
        return output.transpose(1, 2)

    if name != "auto":
        _require_backend(name, device=query.device)
    mask = attn_mask
    if mask is not None and mask.dtype != torch.bool:
        if mask.is_floating_point():
            if mask.dtype != torch.float32 and mask.dtype != query.dtype:
                mask = mask.to(dtype=query.dtype)
        else:
            if mask.is_complex() or not bool(((mask == 0) | (mask == 1)).all()):
                raise ValueError("Integer attention masks must contain only 0 and 1.")
            mask = mask.to(torch.bool)
    selection = _sdpa_selection(name)
    context = sdpa_kernel(selection) if selection is not None else nullcontext()
    with context:
        q, k, v = (tensor.transpose(1, 2) for tensor in (query, key, value))
        if q.shape[1] > k.shape[1] == v.shape[1] > 0 and q.shape[1] % k.shape[1] == 0:
            try:
                return F.scaled_dot_product_attention(
                    q, k, v, attn_mask=mask, dropout_p=0.0, enable_gqa=True
                ).transpose(1, 2)
            except TypeError as exc:
                if "enable_gqa" not in str(exc):
                    raise
            except RuntimeError as exc:
                if "No available kernel" not in str(exc) and "No viable backend" not in str(exc):
                    raise
            group = q.shape[1] // k.shape[1]
            k, v = k.repeat_interleave(group, 1), v.repeat_interleave(group, 1)
        output = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, dropout_p=0.0)
    return output.transpose(1, 2)


def flash4_varlen_with_lse(query, key, value, *, cu_seqlens_q, cu_seqlens_k, softcap):
    """Return packed FlashAttention-4 values and natural-log LSE in token-head order."""
    _require_backend("flash4", device=query.device, varlen=True)
    function = _load_external_function("flash4", varlen=True)
    result = function(
        q=query.contiguous(), k=key.contiguous(), v=value.contiguous(),
        cu_seqlens_q=cu_seqlens_q.to(device=query.device, dtype=torch.int32).contiguous(),
        cu_seqlens_k=cu_seqlens_k.to(device=query.device, dtype=torch.int32).contiguous(),
        causal=False, softcap=max(0.0, float(softcap)), return_lse=True,
    )
    expected_lse_shape = (query.shape[1], query.shape[0])
    if (
        not isinstance(result, tuple) or len(result) != 2
        or not isinstance(result[1], torch.Tensor) or result[1].shape != expected_lse_shape
    ):
        raise RuntimeError("FlashAttention-4 must return packed LSE in heads-by-tokens layout.")
    return result[0], result[1].transpose(0, 1)


def sage2_varlen_with_lse(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    *,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    host_offsets_q: tuple[int, ...] | None = None,
    host_offsets_k: tuple[int, ...] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return packed SageAttention-2 values and natural-log LSE in token-head order."""
    _require_backend("sage2", device=query.device, varlen=True)
    _validate_sage_inputs(query, key, value, ndim=3, allow_empty_tokens=True)
    q_offsets = _sage_offsets(cu_seqlens_q, query, None, host_offsets_q)
    k_offsets = _sage_offsets(cu_seqlens_k, key, None, host_offsets_k)
    if len(q_offsets) != len(k_offsets):
        raise ValueError("SageAttention packed query and key batches must have equal size.")
    q_heads, k_heads, v_heads = (t.transpose(0, 1).contiguous() for t in (query, key, value))
    function = _load_external_function("sage2", varlen=False)
    heads_q = int(query.shape[1])
    head_dim = int(query.shape[2])
    outputs: list[torch.Tensor] = []
    lses: list[torch.Tensor] = []
    for qs, qe, ks, ke in zip(
        q_offsets[:-1], q_offsets[1:], k_offsets[:-1], k_offsets[1:], strict=True
    ):
        q_len = qe - qs
        k_len = ke - ks
        if q_len == 0:
            continue
        if k_len == 0:
            outputs.append(
                query.new_zeros((q_len, heads_q, head_dim))
            )
            lses.append(
                query.new_full((q_len, heads_q), float("-inf"), dtype=torch.float32)
            )
            continue
        q_doc = q_heads[None, :, qs:qe]
        k_doc = k_heads[None, :, ks:ke]
        v_doc = v_heads[None, :, ks:ke]
        result = function(
            q_doc,
            k_doc,
            v_doc,
            tensor_layout="HND",
            is_causal=False,
            return_lse=True,
        )
        expected_out_shape = (1, heads_q, q_len, head_dim)
        expected_lse_shape = (1, heads_q, q_len)
        if (
            not isinstance(result, tuple)
            or len(result) != 2
            or not isinstance(result[0], torch.Tensor)
            or not isinstance(result[1], torch.Tensor)
            or tuple(result[0].shape) != expected_out_shape
            or tuple(result[1].shape) != expected_lse_shape
        ):
            raise RuntimeError(
                "SageAttention-2 must return (output, lse) in HND output and "
                "[1, heads, tokens] natural-log LSE layout."
            )
        out_doc, lse_doc = result
        outputs.append(out_doc.squeeze(0).transpose(0, 1))
        lses.append(lse_doc.squeeze(0).transpose(0, 1).float())
    if not outputs:
        return (
            query.new_empty((0, heads_q, head_dim)),
            query.new_empty((0, heads_q), dtype=torch.float32),
        )
    return torch.cat(outputs, dim=0), torch.cat(lses, dim=0)


def dispatch_varlen_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    *,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    max_seqlen_q: int,
    max_seqlen_k: int,
    backend: str,
    self_attention: bool = False,
    host_offsets_q: tuple[int, ...] | None = None,
    host_offsets_k: tuple[int, ...] | None = None,
) -> torch.Tensor:
    """Execute packed THD attention through the selected backend."""
    name = normalize_attention_backend(backend)
    if name == "open_vc":
        raise ValueError("Open-VC does not support packed variable-length attention")
    if name == "nvfp4_vsqa_native_qk":
        raise ValueError("native VSQA QK requires a fixed-length video layout and learned gate")
    if name == "nvfp4_vsqa_compiled_efq":
        raise ValueError("compiled EFQ requires a fixed-length video layout and learned gate")
    if name == "nvfp4_vsqa_triton_efq":
        raise ValueError("Triton EFQ/PV requires a fixed-length video layout and learned gate")
    if name in _LOWBIT_BACKENDS:
        from mirai.core.models.lowbit_dit_attention import lowbit_varlen_attention

        kernel: bool | str = name.endswith("_cuda")
        if name == "mx_fp4_native_qk":
            kernel = "native_qk"
        elif name == "mx_fp4_sequence_v_native":
            kernel = "native_sequence_v"
        elif name == "mx_fp4_sequence_v_triton_pnq":
            kernel = "native_sequence_v_triton_pnq"
        elif name == "mx_fp4_sequence_v_triton_fused":
            kernel = "native_sequence_v_triton_fused"
        elif name == "qk4v8_mpfa_native":
            kernel = "native_mpfa"
        return lowbit_varlen_attention(
            query, key, value, cu_seqlens_q=cu_seqlens_q, cu_seqlens_k=cu_seqlens_k,
            max_seqlen_q=max_seqlen_q, max_seqlen_k=max_seqlen_k,
            policy=_lowbit_policy(name), kernel=kernel,
        )
    if name == "flashinfer_nvfp4_sm120":
        from mirai.core.models.flashinfer_dit_ops import packed_attention_flashinfer
        if not self_attention:
            raise ValueError("FlashInfer NVFP4 requires an explicit self-attention layout declaration.")
        return packed_attention_flashinfer(
            query.contiguous(), key.contiguous(), value.contiguous(),
            cu_seqlens_q, cu_seqlens_k, max_seqlen_q=max_seqlen_q, max_seqlen_k=max_seqlen_k,
        )
    if name in _SAGE_CAPABILITIES:
        _require_backend(name, device=query.device, varlen=True)
        _validate_sage_inputs(query, key, value, ndim=3)
        q_offsets = _sage_offsets(cu_seqlens_q, query, max_seqlen_q, host_offsets_q)
        k_offsets = _sage_offsets(cu_seqlens_k, key, max_seqlen_k, host_offsets_k)
        if len(q_offsets) != len(k_offsets):
            raise ValueError("SageAttention packed query and key batches must have equal size.")
        if name == "sage":
            function = _load_external_function(name, varlen=True)
            return function(
                query.contiguous(), key.contiguous(), value.contiguous(),
                cu_seqlens_q.contiguous(), cu_seqlens_k.contiguous(),
                int(max_seqlen_q), int(max_seqlen_k), is_causal=False,
            )
        function = _load_external_function(name, varlen=False)
        query, key, value = (t.contiguous() for t in (query, key, value))
        return torch.cat([
            function(
                query[qs:qe].unsqueeze(0),
                key[ks:ke].unsqueeze(0),
                value[ks:ke].unsqueeze(0),
                tensor_layout="NHD", is_causal=False,
            ).squeeze(0)
            for qs, qe, ks, ke in zip(q_offsets, q_offsets[1:], k_offsets, k_offsets[1:])
        ])
    if name == "flex":
        _require_backend(name, device=query.device, varlen=True)
        block_mask = flex_document_block_mask(
            cu_seqlens_q,
            cu_seqlens_k,
            query_tokens=int(query.shape[0]),
            key_tokens=int(key.shape[0]),
            device=query.device,
            compile_mask=query.device.type == "cuda",
        )
        output = _dispatch_flex(
            query.transpose(0, 1).unsqueeze(0),
            key.transpose(0, 1).unsqueeze(0),
            value.transpose(0, 1).unsqueeze(0),
            block_mask=block_mask,
            enable_gqa=query.shape[1] != key.shape[1],
        )
        return output.squeeze(0).transpose(0, 1)
    candidates = ("flash4", "flash3") if name == "auto" else (name,)
    if any(candidate not in {"flash3", "flash4"} for candidate in candidates):
        raise ValueError(
            "Packed variable-length attention requires flash3, flash4, or flex."
        )
    failures: list[str] = []
    for candidate in candidates:
        status = attention_backend_status(
            candidate,
            device=query.device,
            varlen=True,
        )
        if not status.available:
            failures.append(f"{candidate}: {status.reason}")
            continue
        function = _load_external_function(candidate, varlen=True)
        result = function(
            q=query,
            k=key,
            v=value,
            cu_seqlens_q=cu_seqlens_q,
            cu_seqlens_k=cu_seqlens_k,
            max_seqlen_q=int(max_seqlen_q),
            max_seqlen_k=int(max_seqlen_k),
            causal=False,
        )
        return result[0] if isinstance(result, tuple) else result
    if name == "auto":
        if query.ndim != 3 or key.ndim != 3 or value.ndim != 3:
            raise ValueError(
                "Packed attention expects THD query, key, and value tensors."
            )
        if key.shape != value.shape:
            raise ValueError("Packed attention key and value tensors must have equal shapes.")
        if query.shape[2:] != key.shape[2:] or not key.shape[1] or query.shape[1] % key.shape[1]:
            raise ValueError("Packed attention tensors must share head dimensions.")
        if cu_seqlens_q.ndim != 1 or cu_seqlens_k.ndim != 1:
            raise ValueError("Packed attention cumulative sequence lengths must be 1D.")
        if cu_seqlens_q.numel() != cu_seqlens_k.numel():
            raise ValueError("Packed query and key batches must have equal size.")
        q_offsets = tuple(int(value) for value in cu_seqlens_q.tolist())
        k_offsets = tuple(int(value) for value in cu_seqlens_k.tolist())
        if (
            not q_offsets
            or q_offsets[0] != 0
            or k_offsets[0] != 0
            or q_offsets[-1] != query.shape[0]
            or k_offsets[-1] != key.shape[0]
        ):
            raise ValueError("Packed attention cumulative sequence lengths are inconsistent.")
        outputs: list[torch.Tensor] = []
        for index in range(len(q_offsets) - 1):
            q_start, q_end = q_offsets[index : index + 2]
            k_start, k_end = k_offsets[index : index + 2]
            if q_end < q_start or k_end <= k_start:
                raise ValueError(
                    "Packed attention sequence lengths must be non-negative and "
                    "keys non-empty."
                )
            if q_end == q_start:
                continue
            outputs.append(
                dispatch_attention(
                    query[q_start:q_end].unsqueeze(0),
                    key[k_start:k_end].unsqueeze(0),
                    value[k_start:k_end].unsqueeze(0),
                    backend="auto",
                ).squeeze(0)
            )
        return torch.cat(outputs, dim=0) if outputs else query.clone()
    raise RuntimeError(
        "No packed variable-length attention backend is available ("
        + "; ".join(failures)
        + ")."
    )


__all__ = [
    "ALLOWED_ATTENTION_BACKENDS",
    "ATTENTION_BACKEND_SPECS",
    "VSQA_BACKENDS",
    "AttentionBackendSpec",
    "AttentionBackendStatus",
    "attention_backend_status",
    "dispatch_attention",
    "dispatch_varlen_attention",
    "flex_attention_function",
    "flex_document_block_mask",
    "flex_document_ids",
    "normalize_attention_backend",
    "probe_attention_backends",
    "sage2_varlen_with_lse",
    "varlen_attention_backward_status",
]
