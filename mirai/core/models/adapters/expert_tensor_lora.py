"""Activation-space execution for LoRA-parametrized fused expert tensors.

The reference tensor parametrization forms ``B @ A`` in weight space.  This
executor uses associativity to evaluate ``(x @ A.T) @ B.T`` instead, so the
rank-3 ``[experts, out, in]`` adapter delta is never materialized.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F


class ExpertTensorLoRAExecutor:
    """Explicit host extension for native grouped-expert modules."""

    def __init__(self) -> None:
        self._routed_adapter_gate: Any | None = None

    def set_routed_adapter_gate(self, gate: Any | None) -> None:
        """Install a non-owning sample/expert route gate for the current batch."""
        self._routed_adapter_gate = gate

    def set_routed_adapter_tokens_per_sample(self, value: int) -> None:
        gate = self._routed_adapter_gate
        if gate is not None:
            gate.bind_tokens_per_sample(int(value))

    def resolve_route_gate(
        self,
        route_token_indices: torch.Tensor | None,
        counts: torch.Tensor,
    ) -> torch.Tensor | None:
        gate = self._routed_adapter_gate
        if gate is None:
            return None
        if route_token_indices is None:
            raise RuntimeError(
                "Routed native expert LoRA requires sorted token identity."
            )
        return gate.resolve_sorted(route_token_indices, counts)

    @staticmethod
    def _chain(owner: Any, key: str) -> Any:
        parametrizations = getattr(owner, "parametrizations", None)
        if parametrizations is None or not hasattr(parametrizations, key):
            raise RuntimeError(f"Expert tensor {key!r} is not parametrized for LoRA.")
        chain = getattr(parametrizations, key)
        if len(chain) != 1 or not hasattr(chain[0], "activation_factors"):
            raise RuntimeError(
                f"Expert tensor {key!r} does not expose the activation-space LoRA contract."
            )
        return chain

    @classmethod
    def _parts(
        cls, owner: Any, key: str, like: torch.Tensor, index: int | None = None
    ) -> tuple[Any, Any, Any, float]:
        chain = cls._chain(owner, key)
        weight = chain.original if index is None else chain.original[index]
        original = weight.to(device=like.device, dtype=like.dtype)
        a, b, scale = chain[0].activation_factors(like)
        return original, a, b, float(scale)

    def grouped_linear(
        self,
        owner: Any,
        key: str,
        tokens: torch.Tensor,
        *,
        offsets: torch.Tensor,
        route_gate: torch.Tensor | None = None,
    ) -> torch.Tensor:
        original, a, b, scale = self._parts(owner, key, tokens)
        grouped_mm = getattr(torch, "_grouped_mm", None)
        if not callable(grouped_mm):
            raise RuntimeError("Activation-space grouped expert LoRA is unavailable.")
        base = grouped_mm(tokens, original.transpose(-2, -1), offs=offsets)
        projected = F.linear(tokens, a) if a.ndim == 2 else grouped_mm(tokens, a.transpose(-2, -1), offs=offsets)
        b_transposed = b.transpose(-2, -1)
        # torch._grouped_mm on SM90 requires the non-unit matrix strides to be
        # 16-byte aligned. For low LoRA ranks the transposed view carries
        # ``rank * element_size`` as its output stride (rank=2 BF16 -> 4 bytes).
        # Materializing the small adapter factor keeps the grouped fast path
        # without ever forming the full expert delta ``B @ A``.
        if int(b_transposed.stride(-1)) * int(b_transposed.element_size()) % 16:
            b_transposed = b_transposed.contiguous()
        delta = grouped_mm(projected, b_transposed, offs=offsets)
        if route_gate is not None:
            if tuple(route_gate.shape) != tuple(delta.shape[:-1]):
                raise ValueError("route_gate must match every grouped route.")
            delta = delta * route_gate.to(
                device=delta.device, dtype=delta.dtype
            ).unsqueeze(-1)
        return base + delta * scale

    def linear(
        self,
        owner: Any,
        key: str,
        tokens: torch.Tensor,
        expert_index: int,
        *,
        route_gate: torch.Tensor | None = None,
    ) -> torch.Tensor:
        index = int(expert_index)
        original, a, b, scale = self._parts(owner, key, tokens, index)
        return self._linear(tokens, original, a if a.ndim == 2 else a[index], b[index], scale, route_gate)

    @staticmethod
    def _linear(tokens, original, a, b, scale, route_gate):
        base = F.linear(tokens, original)
        from mirai.core.training.objectives.backward_compaction import compacted_linear

        delta = compacted_linear(compacted_linear(tokens, a), b)
        if route_gate is not None:
            if tuple(route_gate.shape) != tuple(delta.shape[:-1]):
                raise ValueError("route_gate must match every expert route.")
            delta = delta * route_gate.to(
                device=delta.device, dtype=delta.dtype
            ).unsqueeze(-1)
        return base + delta * scale

    def run_for_loop(
        self,
        owner: Any,
        tokens: torch.Tensor,
        counts: torch.Tensor,
        *,
        route_token_indices: torch.Tensor | None = None,
    ) -> torch.Tensor:
        sizes = counts.tolist()
        splits = torch.split(tokens, sizes, dim=0)
        resolved_gate = self.resolve_route_gate(route_token_indices, counts)
        gate_splits = (
            (None,) * len(splits)
            if resolved_gate is None
            else torch.split(resolved_gate, sizes, dim=0)
        )
        if not tokens.numel():
            if not torch.is_grad_enabled():
                return tokens.new_zeros(tokens.shape)
            # Empty slices preserve zero gradients without reading factor values.
            zero = tokens.sum()
            for key in ("w1", "w3", "w2"):
                for factor in self._chain(owner, key)[0].parameters():
                    if factor.requires_grad:
                        zero = zero + factor.unsqueeze(0)[:0].sum().to(tokens)
            return tokens + zero

        if all(getattr(self._chain(owner, key)[0], "shared_lora_a", False) for key in ("w1", "w3", "w2")):
            from mirai.core.training.objectives.backward_compaction import compacted_linear

            def project_shared(key, x):
                chain = self._chain(owner, key)
                a, b, scale = chain[0].activation_factors(x)
                hidden = compacted_linear(x, a).split(sizes)
                outputs = []
                for i, piece in enumerate(x.split(sizes)):
                    if piece.numel():
                        delta = compacted_linear(hidden[i], b[i])
                        if gate_splits[i] is not None:
                            delta = delta * gate_splits[i].to(delta).unsqueeze(-1)
                        outputs.append(F.linear(piece, chain.original[i].to(x)) + delta * scale)
                return torch.cat(outputs)

            return project_shared("w2", F.silu(project_shared("w1", tokens)) * project_shared("w3", tokens))

        # Unbind once so backward stacks factor gradients once per projection.
        parts = {}
        for key in ("w1", "w3", "w2"):
            chain = self._chain(owner, key)
            a, b, scale = chain[0].activation_factors(tokens)
            parts[key] = (chain.original.unbind(), (a,) * len(sizes) if a.ndim == 2 else a.unbind(), b.unbind(), scale)

        def project(key, x, index, gate):
            originals, a, b, scale = parts[key]
            return self._linear(x, originals[index].to(x), a[index], b[index], scale, gate)

        outputs: list[torch.Tensor] = []
        for index, (x, gate) in enumerate(zip(splits, gate_splits)):
            if x.numel() == 0:
                continue
            hidden = F.silu(project("w1", x, index, gate))
            up = project("w3", x, index, gate)
            outputs.append(project("w2", hidden * up, index, gate))
        return torch.cat(outputs, dim=0)


def install_expert_tensor_lora_executor(module: Any) -> None:
    """Install the executor through the native host's explicit extension seam."""

    setter = getattr(module, "set_linear_extension", None)
    if not callable(setter):
        raise TypeError(
            f"{type(module).__name__} does not implement set_linear_extension()."
        )
    setter(ExpertTensorLoRAExecutor())
