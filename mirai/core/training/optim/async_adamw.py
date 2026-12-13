"""Single-update lag for adapter AdamW on an isolated CPU worker."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy

import torch

from .flash_adamw import FlashAdamWReference


class AsyncCPUAdamW(torch.optim.Optimizer):
    """Run one private update while the next batch uses the last published weights."""

    def __init__(self, params, *, named_params, lr, weight_decay, compressed):
        super().__init__(params, dict(lr=lr, weight_decay=weight_decay))
        self._compressed = compressed
        self._dtype = torch.bfloat16 if compressed else torch.float32
        names = {id(p): name for name, p in named_params}
        self._params = tuple(p for group in self.param_groups for p in group["params"])
        self._names = tuple(names.get(id(p)) for p in self._params)
        if not self._params or not all(self._names) or len(set(self._names)) != len(self._params):
            raise ValueError("Asynchronous AdamW requires unique parameter names.")
        if any(p.dtype not in (torch.float32, torch.bfloat16, torch.float16)
               or compressed and p.dtype != torch.bfloat16 for p in self._params):
            raise ValueError("Asynchronous AdamW requires floating adapters and BF16 for compressed updates.")
        self._worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="mirai-adamw")
        self._future = self._inner = None
        self._masters = ()
        self._pending = False
        self._closed = False

    def _initialize(self, values):
        # Calibration and resume may replace the initial values before the first step.
        masters = tuple(torch.nn.Parameter(p.detach().to(device="cpu", dtype=self._dtype,
                                                         memory_format=torch.contiguous_format, copy=True))
                        for p in values)
        groups = []
        start = 0
        for group in self.param_groups:
            stop = start + len(group["params"])
            groups.append({**group, "params": list(masters[start:stop])})
            start = stop
        cls = FlashAdamWReference if self._compressed else torch.optim.AdamW
        inner = cls(groups, lr=self.defaults["lr"], weight_decay=self.defaults["weight_decay"])
        return inner, masters

    def _wait(self):
        if self._future is not None:
            self._future.result()
            self._future = None

    @torch.no_grad()
    def publish_pending_update(self):
        self._wait()
        if self._pending:
            for model, master in zip(self._params, self._masters, strict=True):
                model.copy_(master)
            self._pending = False

    def _update(self):
        try:
            self._inner.step()
        finally:
            self._inner.zero_grad(set_to_none=True)

    @torch.no_grad()
    def step(self, closure=None):
        if self._closed or closure is not None:
            raise RuntimeError("Asynchronous AdamW requires an open optimizer without a closure.")
        if self._inner is None:
            self._inner, self._masters = self._initialize(self._params)
        # All previous reads of model weights (including recompute) have ended.
        self.publish_pending_update()
        for group, private in zip(self.param_groups, self._inner.param_groups, strict=True):
            private["lr"] = float(group["lr"])
            private["weight_decay"] = float(group["weight_decay"])
        for model, master in zip(self._params, self._masters, strict=True):
            gradient = getattr(model, "_mirai_cpu_grad", None)
            if gradient is None:
                gradient = model.grad
            if gradient is not None and gradient.is_sparse:
                raise ValueError("Asynchronous AdamW requires dense gradients.")
            master.grad = None if gradient is None else gradient.detach().to(
                device="cpu", dtype=self._dtype, copy=True, memory_format=torch.contiguous_format)
        self._future = self._worker.submit(self._update)
        self._pending = True

    def supports_offloaded_gradients(self):
        return True

    def zero_grad(self, set_to_none=True):
        super().zero_grad(set_to_none=set_to_none)
        for p in self._params:
            if hasattr(p, "_mirai_cpu_grad"):
                delattr(p, "_mirai_cpu_grad")

    def state_dict(self):
        # A checkpoint waits for CPU work but never advances the model's visible version.
        self._wait()
        inner, masters = ((self._inner, self._masters) if self._inner is not None
                          else self._initialize(self._params))
        snapshot = deepcopy(inner.state_dict())
        for group, saved in zip(self.param_groups, snapshot["param_groups"], strict=True):
            saved.update(deepcopy({key: value for key, value in group.items() if key != "params"}))
        snapshot["async_adamw"] = dict(version=1, names=self._names, compressed=self._compressed,
                                       pending=self._pending, masters=[p.detach().clone() for p in masters])
        return snapshot

    def load_state_dict(self, state_dict):
        self._wait()
        meta = state_dict.get("async_adamw", {})
        values = meta.get("masters", ())
        if (meta.get("version") != 1 or tuple(meta.get("names", ())) != self._names
                or meta.get("compressed") is not self._compressed or type(meta.get("pending")) is not bool
                or len(values) != len(self._params) or any(
                    not isinstance(v, torch.Tensor) or v.shape != p.shape or v.dtype != self._dtype
                    for v, p in zip(values, self._params, strict=True))):
            raise ValueError("Asynchronous AdamW checkpoint topology or master values do not match.")
        inner, masters = self._initialize(values)
        groups = state_dict["param_groups"]
        expected = inner.state_dict()["param_groups"]
        if ([g["params"] for g in groups] != [g["params"] for g in expected]
                or not set(state_dict["state"]).issubset(range(len(masters)))):
            raise ValueError("Asynchronous AdamW checkpoint parameter groups do not match.")
        inner.load_state_dict(deepcopy({"state": state_dict["state"], "param_groups": groups}))
        super().load_state_dict({"state": {}, "param_groups": deepcopy(groups)})
        self._inner, self._masters, self._pending = inner, masters, meta["pending"]

    def owned_state_bytes_by_role(self):
        self._wait()
        states = self._inner.state.values() if self._inner is not None else ()
        return {"masters": sum(p.nbytes for p in self._masters),
                "moments_and_steps": sum(t.nbytes for s in states for t in s.values() if torch.is_tensor(t))}

    def close_async_updates(self):
        if not self._closed:
            self._closed = True
            try:
                self._wait()
            finally:
                self._worker.shutdown(wait=True)
