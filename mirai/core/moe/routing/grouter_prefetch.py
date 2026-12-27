"""Causal cross-layer expert forecasts for speculative reads only."""

from contextlib import ExitStack
from weakref import WeakSet

import torch


class GRouterCalibrationTracker:
    """Micro-average held-out selections and per-batch unique (head, expert) pairs."""

    def __init__(self, *, top_k: int):
        if type(top_k) is not int or top_k < 1:
            raise ValueError("top_k must be positive.")
        self.top_k = top_k
        self.samples = self.hits = self.double_hits = self.active = self.covered = 0

    @torch.no_grad()
    def update(self, predicted, truth, *, held_out: bool):
        if not held_out:
            return
        k = self.top_k
        if truth.ndim != 3 or truth.shape[-1] != k or predicted.shape[:2] != truth.shape[:2]:
            raise ValueError("Expected matching [tokens, heads, k] expert IDs.")
        matches = truth.unsqueeze(-1) == predicted[..., None, :2*k]
        self.samples += truth.numel()
        self.hits += int(matches[..., :k].any(-1).sum())
        self.double_hits += int(matches.any(-1).sum())
        for actual, forecast in zip(truth.unbind(1), predicted[..., :k].unbind(1), strict=True):
            ids = actual.unique()
            self.active += ids.numel()
            self.covered += int(torch.isin(ids, forecast.flatten()).sum())

    def metrics(self):
        return dict(samples=self.samples, hit_at_k=self.hits / max(1, self.samples),
                    hit_at_2k=self.double_hits / max(1, self.samples),
                    batch_expert_hit=self.covered / max(1, self.active))


class _Attachment(ExitStack):
    def remove(self):
        self.close()


class GRouterPrefetchPredictor:
    """Estimate next-layer expert frequencies conditional on the leading source expert."""

    _attached = WeakSet()

    def __init__(self, *, num_heads: int, num_experts: int, top_k: int):
        if not 1 <= top_k <= num_experts or num_heads < 1:
            raise ValueError("Invalid GRouter head or expert dimensions.")
        self.num_heads = num_heads
        self.num_experts = num_experts
        self.top_k = top_k
        self.calibration = GRouterCalibrationTracker(top_k=top_k)
        self._counts = {}
        self._pending = {}

    def reset_pending(self):
        self._pending.clear()

    @torch.no_grad()
    def predict(self, layer, scores, *, k=None):
        if scores.ndim != 3 or scores.shape[1:] != (self.num_heads, self.num_experts):
            raise ValueError("Expected [tokens, heads, experts] scores.")
        source = scores.argmax(-1)
        target = layer + 1
        table = self._counts.get(target)
        if table is None:
            table = scores.new_zeros((self.num_heads, self.num_experts, self.num_experts), dtype=torch.float32)
            self._counts[target] = table
        heads = torch.arange(self.num_heads, device=scores.device)
        ranking = table[heads, source].argsort(dim=-1, descending=True, stable=True)
        forecast = ranking[..., :2*self.top_k].contiguous()
        self._pending[target] = (source, forecast)
        return ranking[..., :(self.top_k if k is None else k)]

    @torch.no_grad()
    def observe(self, layer, truth, *, held_out=False):
        if layer not in self._pending:
            raise ValueError("GRouter requires a prediction before observing targets.")
        source, forecast = self._pending.pop(layer)
        if truth.shape != (*source.shape, self.top_k):
            raise ValueError("GRouter target shape mismatch.")
        if held_out:
            self.calibration.update(forecast, truth, held_out=True)
            return
        shape = (*source.shape, self.num_experts)
        x = source.new_zeros(shape, dtype=torch.float32).scatter_(-1, source.unsqueeze(-1), 1)
        y = torch.zeros_like(x).scatter_(-1, truth.long(), 1)
        self._counts[layer].add_(torch.bmm(x.permute(1, 2, 0), y.transpose(0, 1)))

    def attach(self, routers, *, prefetch, held_out=False):
        routers = tuple(routers)
        if len(set(routers)) != len(routers) or any(r in self._attached for r in routers):
            raise RuntimeError("GRouter already attached or duplicate router.")
        with _Attachment() as handles:
            handles.callback(self.reset_pending)
            for i, router in enumerate(routers):
                @torch.no_grad()
                def hook(module, inputs, scores, index=i):
                    if index:
                        self.observe(index, scores.softmax(-1).topk(self.top_k).indices, held_out=held_out)
                    if index + 1 < len(routers):
                        prefetch(index + 1, self.predict(index, scores))

                self._attached.add(router)
                handles.callback(self._attached.discard, router)
                handles.callback(router.register_forward_hook(hook).remove)
            return handles.pop_all()
