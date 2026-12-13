"""Bounded cooperation between packed demand reads and background saves."""

from __future__ import annotations

import os
import threading
import time
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from dataclasses import dataclass

_changed = threading.Condition()
_active: dict[int, int] = {}


def checkpoint_delay_ms() -> int:
    delay = int(os.environ.get("MIRAI_CHECKPOINT_YIELD_MS", "0"))
    if not 0 <= delay <= 5000:
        raise ValueError("MIRAI_CHECKPOINT_YIELD_MS must be between 0 and 5000.")
    return delay


@contextmanager
def _demand(device: int):
    with _changed:
        _active[device] = _active.get(device, 0) + 1
    try:
        yield
    finally:
        with _changed:
            _active[device] -= 1
            if not _active[device]:
                del _active[device]
                _changed.notify_all()


def demand_read(device: int | None, priority: str = "high"):
    if device is None or priority != "high":
        return nullcontext()
    return _demand(device)


@dataclass
class CheckpointDelay:
    remaining: float
    waited: float = 0.0
    pauses: int = 0

    def before_io(self, path):
        if self.remaining <= 0:
            return
        device = path.parent.stat().st_dev
        with _changed:
            if not _active.get(device):
                return
            start = time.monotonic()
            _changed.wait_for(lambda: not _active.get(device), timeout=min(self.remaining, 0.05))
            elapsed = time.monotonic() - start
            self.waited += elapsed
            self.remaining = max(0.0, self.remaining - elapsed)
            self.pauses += 1


background_save: ContextVar[CheckpointDelay | None] = ContextVar("background_save", default=None)


def yield_to_reads(path):
    if (delay := background_save.get()) is not None:
        delay.before_io(path)
