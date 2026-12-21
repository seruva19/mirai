"""Frozen prefix GEMM reference and strict optional provider boundary."""

from __future__ import annotations

import importlib
from typing import Any, Mapping, Protocol

import torch
import torch.nn.functional as F

from mirai.core.models.compressed_weights.packed.bitplane_streaming import (
    PrefixGeometry,
    PrefixSlice,
    _ExpertPrefixReader,
    decode_prefix,
    precision_for_route,
    validate_prefix_spec,
)


class BitplaneCudaProvider(Protocol):
    """Required external and bundled CUDA provider operations."""

    def supports(self, *, device: torch.device, geometry: PrefixGeometry, depth: int) -> bool: ...

    def linear(self, inputs: torch.Tensor, payload: PrefixSlice) -> torch.Tensor: ...


class _FrozenPrefixLinear(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, x: torch.Tensor, payload: PrefixSlice) -> torch.Tensor:
        with torch.autocast(device_type=x.device.type, enabled=False):
            weight = decode_prefix(payload, device=x.device, dtype=x.dtype)
            result = F.linear(x, weight)
        ctx.geometry = payload.geometry
        ctx.depth = payload.depth
        ctx.input_dtype = x.dtype
        ctx.save_for_backward(*(p.detach().clone() for p in payload.planes), payload.codebook.detach().clone())
        return result

    @staticmethod
    def backward(ctx: Any, grad_output: torch.Tensor) -> tuple[torch.Tensor, None]:
        fields = ctx.saved_tensors
        payload = PrefixSlice(ctx.geometry, ctx.depth, tuple(fields[:-1]), fields[-1])
        with torch.autocast(device_type=grad_output.device.type, enabled=False):
            weight = decode_prefix(payload, device=grad_output.device, dtype=ctx.input_dtype)
            grad_input = grad_output.to(dtype=ctx.input_dtype) @ weight
        return grad_input, None


def prefix_linear(x: torch.Tensor, payload: PrefixSlice) -> torch.Tensor:
    """Differentiate inputs while retaining only packed, frozen weight fields."""
    if not isinstance(x, torch.Tensor) or not x.is_floating_point() or x.ndim < 1:
        raise ValueError("Prefix linear input must be a floating tensor.")
    if x.shape[-1] != payload.geometry.columns:
        raise ValueError("Prefix linear input width does not match the stored projection.")
    return _FrozenPrefixLinear.apply(x, payload)


def routed_prefix_linear(
    x: torch.Tensor,
    scores: torch.Tensor,
    experts: torch.Tensor,
    source: Mapping[str, Any],
    spec: Mapping[str, Any],
    *,
    step: int,
    steps: int,
    adapters: Mapping[int, tuple[torch.Tensor, torch.Tensor, float]] | None = None,
) -> torch.Tensor:
    """CPU routed linear reference; scores select precision and remain in the output."""
    if x.device.type != "cpu" or scores.device.type != "cpu" or experts.device.type != "cpu":
        raise ValueError("The routed prefix reference requires CPU tensors.")
    if x.ndim != 2 or scores.ndim != 2 or scores.shape != experts.shape or scores.shape[0] != x.shape[0]:
        raise ValueError("Routed prefix inputs must have [tokens, width] and matching [tokens, top_k] routes.")
    if not scores.is_floating_point() or experts.dtype not in {torch.int32, torch.int64}:
        raise ValueError("Routed prefix scores and indices have invalid dtypes.")
    shape = spec.get("shape")
    if not isinstance(shape, (list, tuple)) or len(shape) != 3:
        raise ValueError("Routed prefix projection has invalid shape.")
    requests: dict[tuple[int, int], list[tuple[int, int]]] = {}
    for token in range(scores.shape[0]):
        for slot in range(scores.shape[1]):
            expert = int(experts[token, slot])
            if not 0 <= expert < shape[0]:
                raise ValueError("Routed prefix expert index is out of range.")
            depth = precision_for_route(float(scores[token, slot].detach()), step, steps)
            requests.setdefault((expert, depth), []).append((token, slot))
    anchor = x.reshape(-1)[:0].sum() + scores.reshape(-1)[:0].sum().to(dtype=x.dtype)
    if adapters:
        for a, b, _scale in adapters.values():
            anchor = anchor + a.reshape(-1)[:0].sum().to(dtype=x.dtype) + b.reshape(-1)[:0].sum().to(dtype=x.dtype)
    output = x.new_zeros((x.shape[0], shape[1])) + anchor
    current_expert = None
    reader = None
    geometry = None
    for (expert, depth), rows in sorted(requests.items()):
        if expert != current_expert:
            if geometry is None:
                geometry = validate_prefix_spec(spec, source)
            reader = _ExpertPrefixReader(source, spec, expert, geometry=geometry)
            current_expert = expert
        token_indices = torch.tensor([row[0] for row in rows], dtype=torch.long)
        route_slots = torch.tensor([row[1] for row in rows], dtype=torch.long)
        selected = x.index_select(0, token_indices)
        payload = reader.read(depth)
        value = prefix_linear(selected, payload)
        if adapters and expert in adapters:
            a, b, scale = adapters[expert]
            value = value + F.linear(F.linear(selected, a), b) * float(scale)
        route_weights = scores[token_indices, route_slots].unsqueeze(-1)
        output = output.index_add(0, token_indices, (value * route_weights).to(dtype=output.dtype))
    return output


def routed_prefix_linear_cuda(
    x: torch.Tensor,
    scores: torch.Tensor,
    experts: torch.Tensor,
    source: Mapping[str, Any],
    spec: Mapping[str, Any],
    *,
    step: int,
    steps: int,
    lut_dtype: str = "fp32",
    adapters: Mapping[int, tuple[torch.Tensor, torch.Tensor, float]] | None = None,
) -> torch.Tensor:
    """Inference-only CUDA routed prefix linear grouped by (expert, depth)."""
    if torch.is_grad_enabled():
        raise RuntimeError("routed_prefix_linear_cuda is inference-only and requires grad disabled.")
    if x.device.type != "cuda" or scores.device != x.device or experts.device != x.device:
        raise ValueError("routed_prefix_linear_cuda requires co-located CUDA tensors.")
    if x.ndim != 2 or scores.ndim != 2 or scores.shape != experts.shape or scores.shape[0] != x.shape[0]:
        raise ValueError("Routed prefix inputs must have [tokens, width] and matching [tokens, top_k] routes.")
    if not scores.is_floating_point() or experts.dtype not in {torch.int32, torch.int64}:
        raise ValueError("Routed prefix scores and indices have invalid dtypes.")
    shape = spec.get("shape")
    if not isinstance(shape, (list, tuple)) or len(shape) != 3:
        raise ValueError("Routed prefix projection has invalid shape.")
    if not torch.cuda.is_available():
        raise RuntimeError("routed_prefix_linear_cuda requires an available CUDA device.")
    from . import bitplane_cuda_triton

    target_book_dtype = bitplane_cuda_triton.resolve_lut_dtype(lut_dtype)
    output = x.new_zeros((x.shape[0], int(shape[1])))
    if x.shape[0] == 0 or scores.shape[1] == 0:
        return output
    # Transfer route metadata once per call instead of per-(token, slot) sync.
    scores_host = scores.detach().cpu().tolist()
    experts_host = experts.detach().cpu().tolist()
    requests: dict[tuple[int, int], list[tuple[int, int]]] = {}
    for token, (row_experts, row_scores) in enumerate(zip(experts_host, scores_host, strict=True)):
        for slot, (raw_expert, raw_score) in enumerate(zip(row_experts, row_scores, strict=True)):
            expert = int(raw_expert)
            if not 0 <= expert < int(shape[0]):
                raise ValueError("Routed prefix expert index is out of range.")
            depth = precision_for_route(float(raw_score), step, steps)
            requests.setdefault((expert, depth), []).append((token, slot))
    geometry = validate_prefix_spec(spec, source)
    stream = torch.cuda.current_stream(x.device)
    current_expert: int | None = None
    reader: _ExpertPrefixReader | None = None
    for (expert, depth), rows in sorted(requests.items()):
        if not rows:
            continue
        if expert != current_expert:
            reader = _ExpertPrefixReader(source, spec, expert, geometry=geometry)
            current_expert = expert
        assert reader is not None
        token_indices = torch.tensor([row[0] for row in rows], dtype=torch.long, device=x.device)
        route_slots = torch.tensor([row[1] for row in rows], dtype=torch.long, device=x.device)
        selected = x.index_select(0, token_indices).contiguous()
        cpu_payload = reader.read(depth)
        cuda_planes = tuple(p.to(device=x.device, non_blocking=True).contiguous() for p in cpu_payload.planes)
        cuda_book = cpu_payload.codebook.to(device=x.device, dtype=target_book_dtype, non_blocking=True).contiguous()
        for t in (selected, *cuda_planes, cuda_book):
            t.record_stream(stream)
        cuda_payload = PrefixSlice(cpu_payload.geometry, cpu_payload.depth, cuda_planes, cuda_book)
        value = bitplane_cuda_triton.linear(selected, cuda_payload, lut_dtype=lut_dtype)
        if adapters and expert in adapters:
            a, b, scale = adapters[expert]
            value = value + F.linear(F.linear(selected, a.to(x.device)), b.to(x.device)) * float(scale)
        route_weights = scores[token_indices, route_slots].unsqueeze(-1)
        output = output.index_add(0, token_indices, (value * route_weights).to(dtype=output.dtype))
    return output


def require_bitplane_cuda_provider(
    *, device: torch.device, geometry: PrefixGeometry, depth: int,
) -> BitplaneCudaProvider:
    """Use an installed provider or the bundled provider for the exact request."""
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("Bitplane CUDA execution requires an available CUDA device.")
    try:
        provider = importlib.import_module("mirai_bitplane_cuda")
    except ModuleNotFoundError as exc:
        if exc.name != "mirai_bitplane_cuda":
            raise
        from . import bitplane_cuda_triton as provider
    supports = getattr(provider, "supports", None)
    linear = getattr(provider, "linear", None)
    if not callable(supports) or not callable(linear) or not supports(device=device, geometry=geometry, depth=depth):
        raise RuntimeError("The bitplane CUDA provider does not support this exact device and layout.")
    return provider


def _device_payload_contract(
    native: Any, *, device: torch.device, geometry: Any, depth: int, required: bool,
) -> tuple[bool, Any]:
    """Keep the host-payload provider ABI unless device support is explicit."""
    supports = getattr(native, "supports_device_payload", None)
    if not callable(supports):
        if required:
            raise RuntimeError("GDS prefixes require a provider supporting device-resident payloads.")
        return False, None
    accepted = supports(device=device, geometry=geometry, depth=depth)
    if type(accepted) is not bool:
        raise RuntimeError("The device-payload capability must return a boolean.")
    if required and not accepted:
        raise RuntimeError("The bitplane CUDA provider does not accept this device-resident payload.")
    verifier = getattr(native, "sha256_device", None)
    if required and not callable(verifier):
        raise RuntimeError("GDS prefixes require a CUDA SHA-256 verifier.")
    return accepted, verifier


def routed_prefix_mlp(owner: Any, tokens: torch.Tensor, scores: torch.Tensor, experts: torch.Tensor) -> torch.Tensor:
    """Execute a physical prefix provider at each route's selected precision."""
    from mirai.core.models.compressed_weights.packed.bitplane_streaming import active_bitplane_step

    step, steps = active_bitplane_step()
    provider = owner._physical_weight_provider
    if tokens.ndim != 2 or scores.shape != experts.shape or scores.ndim != 2 or scores.shape[0] != tokens.shape[0]:
        raise ValueError("Paged bitplane requires matching token and route layouts.")
    if not scores.is_floating_point() or experts.dtype not in {torch.int32, torch.int64}:
        raise ValueError("Paged bitplane route scores or indices have invalid dtypes.")
    if owner.has_logical_expert_aliases():
        raise RuntimeError("Paged bitplane does not support logical expert aliases.")
    requests: dict[tuple[int, int], list[tuple[int, int]]] = {}
    indices_cpu, scores_cpu = experts.detach().cpu(), scores.detach().cpu()
    for token in range(scores.shape[0]):
        for slot in range(scores.shape[1]):
            expert = int(indices_cpu[token, slot])
            if not 0 <= expert < owner.num_experts:
                raise ValueError("Paged bitplane expert index is out of range.")
            depth = precision_for_route(float(scores_cpu[token, slot]), step, steps)
            requests.setdefault((expert, depth), []).append((token, slot))
    anchor = tokens.reshape(-1)[:0].sum() + scores.reshape(-1)[:0].sum().to(tokens.dtype)
    for parameter in owner.expert_lora.parameters():
        anchor = anchor + parameter.reshape(-1)[:0].sum().to(tokens.dtype)
    output = tokens.new_zeros(tokens.shape) + anchor
    primary = owner.projection_for_role("gate" if owner.expert_mlp_spec.uses_gated_product else "input")
    secondary = owner.projection_for_role("up") if owner.expert_mlp_spec.uses_gated_product else None
    down = owner.projection_for_role("down")

    current_expert = None
    readers: dict[str, _ExpertPrefixReader] = {}
    for (expert, depth), rows in sorted(requests.items()):
        if expert != current_expert:
            readers = {}
            current_expert = expert
        token_indices = torch.tensor([row[0] for row in rows], dtype=torch.long, device=tokens.device)
        route_slots = torch.tensor([row[1] for row in rows], dtype=torch.long, device=tokens.device)
        selected = tokens.index_select(0, token_indices)

        def linear(
            key: str, inputs: torch.Tensor, expert: int = expert, depth: int = depth,
            readers: dict[str, _ExpertPrefixReader] = readers,
        ) -> torch.Tensor:
            if key not in readers:
                readers[key] = provider._reader(key, expert)
            if inputs.device.type == "cpu":
                payload = readers[key].read(depth)
                value = prefix_linear(inputs, payload)
            else:
                if torch.is_grad_enabled():
                    raise RuntimeError("The bitplane CUDA provider does not declare a training backward contract.")
                geometry = provider.projection_geometry(key)
                native = require_bitplane_cuda_provider(device=inputs.device, geometry=geometry, depth=depth)
                device_payload, verifier = _device_payload_contract(
                    native, device=inputs.device, geometry=geometry, depth=depth, required=provider.requires_device_read,
                )
                payload = readers[key].read(
                    depth, device=inputs.device if device_payload else None, sha256_device=verifier,
                )
                from . import bitplane_cuda_triton

                if native is not bitplane_cuda_triton:
                    payload = PrefixSlice(payload.geometry, payload.depth, tuple(p.clone() for p in payload.planes),
                                          payload.codebook, validated=payload.validated)
                value = native.linear(inputs, payload)
                if (not isinstance(value, torch.Tensor) or value.device != inputs.device or not value.is_floating_point()
                        or value.shape != (*inputs.shape[:-1], payload.geometry.rows)):
                    raise RuntimeError("The bitplane CUDA provider returned an invalid output layout.")
            adapter = owner.expert_lora[key] if key in owner.expert_lora else None
            if adapter is not None:
                value = value + adapter(inputs, expert_idx=expert)
            return value

        first = linear(primary, selected)
        second = linear(secondary, selected) if secondary is not None else None
        hidden = owner._combine_expert_inputs(first, second)
        value = linear(down, hidden)
        weighted = value * scores[token_indices, route_slots].unsqueeze(-1)
        output = output.index_add(0, token_indices, weighted.to(output.dtype))
    return output
