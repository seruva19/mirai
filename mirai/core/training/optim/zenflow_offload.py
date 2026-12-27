"""Gradient-priority delayed AdamW inspired by ZenFlow (DeepSpeed)."""
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from math import ceil, sqrt

import torch


def _host(x):
    return torch.empty_like(x, device="cpu", dtype=torch.float32, pin_memory=x.is_cuda)


def _adam(state, grad, lr, decay):
    state["updates"] += 1
    n = state["updates"]
    m, v = state["m"], state["v"]
    m.lerp_(grad, 0.1)
    v.mul_(0.999).addcmul_(grad, grad, value=0.001)
    denom = v.sqrt().div_(sqrt(1 - 0.999**n)).add_(1e-8)
    state["master"].mul_(1 - lr * decay).addcdiv_(m, denom, value=-lr / (1 - 0.9**n))


def _cold_update(event, work, pending, due):
    if event is not None:
        event.synchronize()
    changed = []
    for i, state, grad, lr, decay in work:
        if i in pending:
            grad = pending.pop(i).add_(grad)
        if due:
            _adam(state, grad, lr, decay)
            changed.append(i)
        else:
            pending[i] = grad
    return changed


class ZenFlowOffload(torch.optim.Optimizer):
    """Keep live parameters separate from CPU masters until publication."""

    def __init__(self, params, *, named_params, lr, weight_decay, fraction, interval):
        super().__init__(params, dict(lr=lr, weight_decay=weight_decay))
        names = {id(p): name for name, p in named_params}
        self._rows = []
        self._keys = []
        partitions = {}
        self._eligible = []
        for g, group in enumerate(self.param_groups):
            for p in group["params"]:
                name = names.get(id(p), str(len(self._rows)))
                prefix, marker, tail = name.partition("experts.")
                indexed = bool(marker and tail.split(".", 1)[0].isdecimal())
                expert = not names or "expert" in name or "perft_e" in name
                rows = range(len(p)) if expert and p.ndim == 3 else (None,)
                for row in rows:
                    if "router" not in name.lower() and (not names or row is not None or indexed):
                        # Keep A/B and gate/up/down factors of one routed row together.
                        if marker:
                            key = (prefix, row if row is not None else tail.split(".")[0])
                        else:
                            key = (name.rpartition(".")[0] if row is not None else name, row)
                        partitions.setdefault(key, []).append(len(self._rows))
                        self._eligible.append(len(self._rows))
                    self._keys.append((name, row))
                    self._rows.append((g, p, row))
        self._partitions = tuple(partitions.values())
        self._count = ceil(len(self._partitions) * fraction)
        self._interval = interval
        self._step = 0
        self.published_bytes = 0
        self._ema = [0.] * len(self._partitions)
        self._hot = []
        self._pending = {}
        self._states = {}
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="zenflow")
        self._future = self._stream = None
        self._closed = False

    def _value(self, i):
        _, p, row = self._rows[i]
        return p.detach() if row is None else p.detach()[row]

    def _position(self, i, hot):
        value = self._value(i)
        target = value.device if hot else torch.device("cpu")
        state = self._states.get(i)
        if state is None or state["master"].device != target:
            def move(tensor):
                if hot:
                    return tensor.to(target, dtype=torch.float32, copy=True)
                dest = _host(value)
                return dest.zero_() if tensor is None else dest.copy_(tensor)

            if state is None:
                master = move(value)
                state = dict(master=master, updates=0,
                             m=torch.zeros_like(master) if hot else move(None),
                             v=torch.zeros_like(master) if hot else move(None))
            else:
                state = {k: move(v) if torch.is_tensor(v) else v for k, v in state.items()}
            self._states[i] = state
        return state

    @torch.no_grad()
    def publish_pending_update(self):
        if self._future is not None:
            changed = self._future.result()
            self._future = None
            for i in changed:
                value = self._value(i)
                value.copy_(self._states[i]["master"], non_blocking=True)
                self.published_bytes += value.nbytes

    flush = publish_pending_update

    @torch.no_grad()
    def step(self, closure=None):
        if self._closed or closure is not None:
            raise RuntimeError("ZenFlow requires an open optimizer without a closure.")
        self.flush()
        self._step += 1
        grads = {}
        for i, (_, p, row) in enumerate(self._rows):
            grad = getattr(p, "_mirai_cpu_grad", None)
            if grad is None:
                grad = p.grad
            if grad is not None:
                grads[i] = grad.detach() if row is None else grad.detach()[row]
        by_device = {}
        for i in self._eligible:
            if i in grads:
                by_device.setdefault(grads[i].device, []).append(i)
        norms = {}
        for indices in by_device.values():
            values = torch.stack([grads[i].norm(dtype=torch.float32) for i in indices]).tolist()
            norms.update(zip(indices, values, strict=True))
        for index, members in enumerate(self._partitions):
            norm = sqrt(sum(norms.get(i, 0.)**2 for i in members))
            self._ema[index] = 0.9 * self._ema[index] + 0.1 * norm
        order = sorted(range(len(self._ema)), key=self._ema.__getitem__, reverse=True)
        self._hot = [i for index in order[:self._count] for i in self._partitions[index]]
        cold = set(self._eligible).difference(self._hot)
        due = self._step % self._interval == 0
        work = []
        event = None
        for i in sorted(cold):
            if i not in grads and not (due and i in self._pending):
                continue
            group = self.param_groups[self._rows[i][0]]
            state = self._position(i, False)
            grad = grads.get(i)
            if grad is None:
                dest = torch.zeros_like(self._pending[i])
            elif grad.is_cuda:
                if self._stream is None:
                    self._stream = torch.cuda.Stream(device=grad.device)
                if event is None:
                    self._stream.wait_stream(torch.cuda.current_stream(grad.device))
                    event = torch.cuda.Event()
                dest = _host(grad)
                with torch.cuda.stream(self._stream):
                    dest.copy_(grad, non_blocking=True)
                    grad.record_stream(self._stream)
            else:
                dest = grad.float().clone()
            work.append((i, state, dest, float(group["lr"]), float(group["weight_decay"])))
        if event is not None:
            event.record(self._stream)
        hot = []
        for i in self._hot:
            if i not in grads and i in self._pending:
                grads[i] = torch.zeros_like(self._pending[i])
        for i, grad in grads.items():
            if i in cold:
                continue
            value = self._value(i)
            grad = grad.to(value.device, dtype=torch.float32)
            if i in self._pending:
                grad = grad + self._pending.pop(i).to(value.device)
            hot.append((i, grad))
        if work:
            self._future = self._pool.submit(_cold_update, event, work, self._pending, due)
        for i, grad in hot:
            group = self.param_groups[self._rows[i][0]]
            state = self._position(i, True)
            _adam(state, grad, float(group["lr"]), float(group["weight_decay"]))
            self._value(i).copy_(state["master"])

    def state_dict(self):
        self.flush()
        return dict(super().state_dict(), step=self._step, ema_norms=self._ema.copy(),
                    hot_indices=self._hot.copy(), pending_cold_grads={
                        i: t.detach().clone() for i, t in self._pending.items()
                    },
                    zenflow_states={
                        i: {k: v.detach().clone() if torch.is_tensor(v) else v for k, v in state.items()}
                        for i, state in self._states.items()
                    },
                    zenflow_keys={key: i for i, key in enumerate(self._keys)})

    def load_state_dict(self, state_dict):
        self.flush()
        if state_dict["zenflow_keys"] != {key: i for i, key in enumerate(self._keys)}:
            raise ValueError("ZenFlow parameter layout mismatch")
        super().load_state_dict({k: state_dict[k] for k in ("state", "param_groups")})
        if len(state_dict["ema_norms"]) != len(self._partitions):
            raise ValueError("ZenFlow expert grouping mismatch")
        self._step = state_dict["step"]
        self._ema = list(state_dict["ema_norms"])
        self._hot = list(state_dict["hot_indices"])
        self._pending = {i: _host(self._value(i)).copy_(t) for i, t in state_dict["pending_cold_grads"].items()}
        self._states = {}
        for i, saved in state_dict["zenflow_states"].items():
            state = self._position(i, i in self._hot or i not in self._eligible)
            state["updates"] = deepcopy(saved["updates"])
            for key in ("master", "m", "v"):
                state[key].copy_(saved[key])

    def close(self):
        if not getattr(self, "_closed", True):
            self._closed = True
            try:
                self.flush()
            finally:
                self._pool.shutdown(wait=True)

    close_async_updates = close

    def __del__(self):
        self.close()
