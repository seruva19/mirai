"""Scoped in-backward updates for whole selected-expert tensors.

The batching and post-accumulation hook placement follow Sonar-MoE:
https://arxiv.org/abs/2611.03577. The existing optimizer owns all math and state.
"""

from __future__ import annotations

from bisect import bisect_right
from functools import lru_cache
from typing import Any

import torch

from mirai.core.training.optim.selected_expert_adam_mini import SelectedExpertAdamMini
from mirai.core.training.optim.selected_expert_adamw import SelectedExpertAdamW
from mirai.core.training.optim.selected_expert_muon import (
    SelectedExpertAdaMuon,
    SelectedExpertMuon,
)


@lru_cache(maxsize=256)
def _saved_tensor_fields(node_type: type) -> tuple[str, ...]:
    # Native autograd exposes a raw SavedTensor descriptor beside each
    # unpacking descriptor. Scalar metadata has no raw counterpart.
    return tuple(name[4:] for name in vars(node_type) if name.startswith("_raw_saved_"))


def _storage_region(tensor: torch.Tensor) -> tuple[tuple[str, int | None], int, int]:
    storage = tensor.untyped_storage()
    start = int(storage.data_ptr())
    return (tensor.device.type, tensor.device.index), start, start + int(storage.nbytes())


class _ExpertRegions:
    """Find overlapping byte ranges, including separately wrapped storages."""

    def __init__(self, parameters: list[torch.Tensor]) -> None:
        self._entries: dict[tuple[str, int | None], list[tuple[int, int, int]]] = {}
        self._starts: dict[tuple[str, int | None], list[int]] = {}
        for index, parameter in enumerate(parameters):
            device, start, end = _storage_region(parameter)
            if start == end:
                raise ValueError("In-backward expert tensors must have nonempty storage.")
            self._entries.setdefault(device, []).append((start, end, 1 << index))
        for device, entries in self._entries.items():
            entries.sort()
            if any(left[1] > right[0] for left, right in zip(entries, entries[1:])):
                raise ValueError("In-backward expert tensors must not share storage.")
            self._starts[device] = [entry[0] for entry in entries]

    def mask(self, tensor: torch.Tensor) -> int:
        device, start, end = _storage_region(tensor)
        if start == end or device not in self._entries:
            return 0
        entries = self._entries[device]
        index = bisect_right(self._starts[device], end - 1) - 1
        result = 0
        while index >= 0 and entries[index][1] > start:
            result |= entries[index][2]
            index -= 1
        return result


class InBackwardExpertStep:
    """One optimizer's temporary hooks and fail-closed step lifecycle."""

    def __init__(self, optimizer: Any, model: torch.nn.Module) -> None:
        if not isinstance(optimizer, (SelectedExpertAdamW, SelectedExpertAdamMini,
                                      SelectedExpertMuon, SelectedExpertAdaMuon)):
            raise ValueError("In-backward expert updates require a selected-expert optimizer.")
        if not isinstance(model, torch.nn.Module):
            raise ValueError("In-backward expert updates require an inspectable training module.")
        if optimizer.stochastic_rounding:
            raise ValueError("In-backward expert updates do not support stochastic rounding: backward order changes RNG assignment.")
        self.optimizer = optimizer
        self.model = model
        self._groups: dict[int, tuple[torch.Tensor, dict[str, Any]]] = {}
        for group in optimizer.param_groups:
            for parameter in group["params"]:
                if id(parameter) in self._groups:
                    raise ValueError("In-backward expert updates reject repeated optimizer parameters.")
                self._groups[id(parameter)] = (parameter, group)
        if not self._groups:
            raise ValueError("In-backward expert updates require expert parameters.")
        self._phase = "idle"
        self._dirty = False
        self._poisoned = False
        self.non_finite = False
        self.norms: list[float] = []
        self._updated: set[int] = set()
        self._measurements: list[torch.Tensor] = []
        self._enabled: torch.Tensor | None = None
        self._initialized: set[torch.Tensor] = set()
        self._handles: list[Any] = []
        self._validate_aliases()
        self._step_guard = optimizer.register_step_pre_hook(self._guard_outer_step)
        self._state_guard = optimizer.register_state_dict_pre_hook(self._guard_checkpoint)

    def _validate_aliases(self) -> None:
        parameters = [parameter for parameter, _group in self._groups.values()]
        for parameter in parameters:
            if not parameter.is_leaf or not parameter.is_contiguous() or parameter._base is not None:
                raise ValueError("In-backward expert updates require contiguous leaf expert tensors without views.")
        regions = _ExpertRegions(parameters)
        expected = {id(parameter): 1 << index for index, parameter in enumerate(parameters)}
        seen: set[int] = set()
        tensors = list(self.model.named_parameters(remove_duplicate=False))
        tensors += list(self.model.named_buffers(remove_duplicate=False))
        for name, tensor in tensors:
            if tensor is None or tensor.layout != torch.strided:
                continue
            mask = regions.mask(tensor)
            if not mask:
                continue
            if expected.get(id(tensor)) != mask or id(tensor) in seen:
                raise ValueError(f"In-backward expert tensor has shared or aliased model storage at '{name}'.")
            seen.add(id(tensor))
        if seen != set(self._groups):
            raise ValueError("Every in-backward expert tensor must be registered exactly once in the training model.")
        self._regions = regions

    def _validate_graph(self, loss: torch.Tensor) -> None:
        if any(parameter.device.type == "cuda" for parameter, _ in self._groups.values()):
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError("In-backward expert updates do not support CUDA graph capture.")
        if loss.grad_fn is None:
            raise ValueError("In-backward expert updates require a differentiable loss graph.")
        # Python autograd functions can retain undeclared tensor aliases in ctx.
        # Their arbitrary backward code cannot be inspected for safe mutation.
        pending = [loss.grad_fn]
        nodes: set[Any] = set()
        children: dict[Any, list[Any]] = {}
        parents: dict[Any, list[Any]] = {}
        saved_aliases: dict[Any, int] = {}
        parameter_bits = {
            id(parameter): 1 << index
            for index, (parameter, _group) in enumerate(self._groups.values())
        }
        while pending:
            node = pending.pop()
            if node in nodes:
                continue
            nodes.add(node)
            if isinstance(node, torch.autograd.function.BackwardCFunction):
                raise ValueError("In-backward expert updates do not support Python custom or reentrant autograd nodes.")
            child_nodes = [child for child, _ in node.next_functions if child is not None]
            children[node] = child_nodes
            for child in child_nodes:
                parents.setdefault(child, []).append(node)
            pending.extend(child_nodes)
            aliases = 0
            for name in _saved_tensor_fields(type(node)):
                try:
                    value = getattr(node, name)
                except RuntimeError as exc:
                    raise ValueError("In-backward expert graph contains an inaccessible saved tensor.") from exc
                values = value if isinstance(value, (tuple, list)) else (value,)
                for tensor in values:
                    if torch.is_tensor(tensor) and tensor.layout == torch.strided:
                        aliases |= self._regions.mask(tensor)
            saved_aliases[node] = aliases
        # A node retaining an expert alias must finish before that expert's
        # AccumulateGrad node. Detached uses have no such dependency.
        remaining = {node: len(children[node]) for node in nodes}
        masks = {
            node: parameter_bits.get(id(getattr(node, "variable", None)), 0)
            for node in nodes
        }
        ready = [node for node in nodes if remaining[node] == 0]
        completed = 0
        while ready:
            node = ready.pop()
            completed += 1
            if saved_aliases[node] & ~masks[node]:
                raise ValueError("In-backward expert graph has a saved expert-storage alias without a gradient dependency.")
            for parent in parents.get(node, ()):
                masks[parent] |= masks[node]
                remaining[parent] -= 1
                if remaining[parent] == 0:
                    ready.append(parent)
        if completed != len(nodes):
            raise ValueError("In-backward expert updates require an acyclic autograd graph.")

    def _guard_outer_step(self, _optimizer: Any, _args: Any, _kwargs: Any) -> None:
        if self._poisoned:
            raise RuntimeError("In-backward expert step is poisoned; restore a prior checkpoint in a new session.")
        if self._phase != "outer":
            raise RuntimeError("In-backward expert optimizer.step() is only allowed at the outer step boundary.")
        if any(parameter.grad is not None for parameter, _ in self._groups.values()):
            raise RuntimeError("In-backward expert gradient reappeared before optimizer.step(); refusing a double update.")

    def _guard_checkpoint(self, _optimizer: Any) -> None:
        if self._poisoned or self._phase != "idle":
            raise RuntimeError("In-backward expert step is incomplete or poisoned; checkpointing is unsafe.")

    def _update(self, parameter: torch.Tensor) -> None:
        if self._phase != "backward" or id(parameter) in self._updated:
            raise RuntimeError("In-backward expert hook fired outside its single-update boundary.")
        gradient = parameter.grad
        if gradient is None or gradient.is_sparse:
            raise RuntimeError("In-backward expert updates require a dense accumulated gradient.")
        try:
            finite = torch.isfinite(gradient).all()
            self._enabled = finite if self._enabled is None else self._enabled.to(finite.device) & finite
            norm_input = gradient.detach()
            if norm_input.dtype == torch.float64:
                norm_input = norm_input.float()
            norm = torch.linalg.vector_norm(norm_input, dtype=torch.float32)
            self._measurements.append(torch.stack((finite.float(), norm)))
            self._dirty = True
            _parameter, group = self._groups[id(parameter)]
            if not self.optimizer.state.get(parameter):
                self._initialized.add(parameter)
            self.optimizer.step_parameter(parameter, group, update_mask=self._enabled)
            self._updated.add(id(parameter))
        finally:
            parameter.grad = None

    def backward(self, loss: torch.Tensor) -> None:
        if self._poisoned or self._phase != "idle":
            raise RuntimeError("In-backward expert step is incomplete or poisoned.")
        self._validate_aliases()
        self._validate_graph(loss)
        self.non_finite = False
        self.norms = []
        self._updated.clear()
        self._measurements.clear()
        self._enabled = None
        self._initialized.clear()
        self._dirty = False
        self._phase = "backward"
        try:
            for parameter, _group in self._groups.values():
                if parameter.grad is not None:
                    raise RuntimeError("In-backward expert updates require empty gradients before backward.")
                self._handles.append(parameter.register_post_accumulate_grad_hook(self._update))
            loss.backward()
        except BaseException:
            for parameter, _group in self._groups.values():
                parameter.grad = None
            if self._dirty:
                self._poisoned = True
            self._phase = "idle"
            raise
        finally:
            for handle in self._handles:
                handle.remove()
            self._handles.clear()
        if self._measurements:
            device = self._measurements[0].device
            results = torch.stack([value.to(device) for value in self._measurements]).cpu().tolist()
            for finite, norm in results:
                if not finite:
                    self.non_finite = True
                    break
                self.norms.append(norm)
            self._dirty = bool(self.norms)
            if self.non_finite and not self._dirty:
                # The device mask rejected every write. Revert CPU bookkeeping.
                for key in self._updated:
                    parameter, _ = self._groups[key]
                    if parameter in self._initialized:
                        self.optimizer.state.pop(parameter, None)
                    else:
                        self.optimizer.state[parameter]["step"].sub_(1)
        if self.non_finite and self._dirty:
            self._poisoned = True
            self._phase = "idle"
            raise RuntimeError("Non-finite expert gradient after a partial in-backward update; step is poisoned and cannot be skipped.")
        self._phase = "pending"

    def enter_outer(self, *, non_finite: bool) -> None:
        if self._poisoned:
            raise RuntimeError("In-backward expert step is poisoned; restore a prior checkpoint in a new session.")
        if non_finite:
            if self._dirty:
                self._poisoned = True
                raise RuntimeError("Non-finite gradients after a partial in-backward update; step is poisoned and cannot be skipped.")
            self._phase = "idle"
            return
        if self._phase != "pending":
            raise RuntimeError("In-backward expert outer step has no completed backward.")
        self._phase = "outer"

    def commit(self) -> None:
        if self._phase != "outer" or self._poisoned:
            raise RuntimeError("In-backward expert step cannot be committed.")
        self._phase = "idle"
        self._dirty = False

    def fail(self) -> None:
        if self._dirty:
            self._poisoned = True
        if self._poisoned:
            raise RuntimeError("A partial in-backward expert update failed; step is poisoned. Restore a prior checkpoint in a new session.")
        self._phase = "idle"

    def close(self) -> None:
        for handle in self._handles:
            handle.remove()
        self._handles.clear()
        if not self._poisoned and self._phase == "idle":
            self._step_guard.remove()
            self._state_guard.remove()
