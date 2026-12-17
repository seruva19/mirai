"""Shared byte-budget planning for single-device runtime residency."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from threading import RLock
from typing import Iterator, Mapping


@dataclass(frozen=True)
class DeviceResidencyReservation:
    owner: str
    bytes: int


class DeviceResidencyPlanner:
    """Atomically account independent VRAM-residency owners under one ceiling."""

    def __init__(self, capacity_bytes: int = 0) -> None:
        capacity = int(capacity_bytes)
        if capacity < 0:
            raise ValueError("Device residency capacity must be >= 0 bytes.")
        self._capacity_bytes = capacity
        self._reservations: dict[str, int] = {}
        self._peak_reserved_bytes = 0
        self._lock = RLock()
        self._loans: dict[str, str] = {}
        self._coordinators: dict[str, object | None] = {}

    @property
    def enabled(self) -> bool:
        return self._capacity_bytes > 0

    @property
    def capacity_bytes(self) -> int:
        return self._capacity_bytes

    def replace(self, owner: str, size_bytes: int) -> None:
        self.replace_many({str(owner): int(size_bytes)})

    def replace_many(self, reservations: Mapping[str, int]) -> None:
        with self._lock:
            for owner in reservations:
                self._check_unlocked(str(owner).strip())
            self._replace_many(reservations)

    def _check_unlocked(self, name: str) -> None:
        if name in self._loans or name in self._loans.values():
            raise ValueError(f"Reservation '{name}' participates in an active loan.")

    @contextmanager
    def lend_reservation(
        self, source: str, owner: str, amount: int, *, expected: int, coordinator: object | None = None,
    ) -> Iterator[None]:
        """Protect both names across the loan, including a fully lent source."""
        if (not isinstance(source, str) or not source.strip() or not isinstance(owner, str)
                or not owner.strip() or type(amount) is not int or not 0 < amount <= expected):
            raise ValueError("Invalid device reservation loan.")
        source, owner = source.strip(), owner.strip()
        with self._lock:
            self._check_unlocked(owner)
            if source in self._coordinators and (
                coordinator is None or self._coordinators[source] is not coordinator
            ):
                raise ValueError("Overlapping loans require the same cache coordinator.")
            if owner == source or owner in self._reservations or source in self._loans:
                raise ValueError("Device loan owner already reserved or source borrowed.")
            if self._reservations.get(source) != expected:
                raise ValueError("Device loan source does not match effective cache capacity.")
            self._replace_many({source: expected - amount, owner: amount})
            self._loans[owner] = source
            self._coordinators[source] = coordinator
        try:
            yield
        finally:
            with self._lock:
                restored = self._reservations.get(source, 0) + amount
                self._replace_many({source: restored, owner: 0})
                del self._loans[owner]
                if source not in self._loans.values():
                    del self._coordinators[source]

    def reserve_new(self, owner: str, size_bytes: int) -> None:
        """Reserve a previously unused owner without a check-then-act race."""
        name = str(owner).strip()
        with self._lock:
            self._check_unlocked(name)
            if name in self._reservations:
                raise ValueError(f"Device residency reservation '{name}' is already in use.")
            if int(size_bytes) <= 0:
                raise ValueError("A new device residency reservation must be positive.")
            self._replace_many({name: int(size_bytes)})

    def _replace_many(self, reservations: Mapping[str, int]) -> None:
        candidate = dict(self._reservations)
        for owner, raw_size in reservations.items():
            name = str(owner).strip()
            size = int(raw_size)
            if not name:
                raise ValueError("Device residency reservation owner must be non-empty.")
            if size < 0:
                raise ValueError(
                    f"Device residency reservation '{name}' must be >= 0 bytes."
                )
            if size == 0:
                candidate.pop(name, None)
            else:
                candidate[name] = size
        total = sum(candidate.values())
        if self.enabled and total > self._capacity_bytes:
            detail = ", ".join(
                f"{name}={size}" for name, size in sorted(candidate.items())
            )
            raise MemoryError(
                "Device residency plan exceeds its configured ceiling: "
                f"reserved={total}, capacity={self._capacity_bytes} bytes "
                f"({detail})."
            )
        self._reservations = candidate
        self._peak_reserved_bytes = max(self._peak_reserved_bytes, total)

    def release(self, owner: str) -> None:
        with self._lock:
            self._check_unlocked(str(owner).strip())
            self._reservations.pop(str(owner), None)

    def snapshot(self) -> dict[str, object]:
        with self._lock:
            reserved = sum(self._reservations.values())
            return {
                "enabled": self.enabled,
                "capacity_bytes": self._capacity_bytes,
                "reserved_bytes": reserved,
                "available_bytes": (
                    max(0, self._capacity_bytes - reserved)
                    if self.enabled
                    else 0
                ),
                "peak_reserved_bytes": self._peak_reserved_bytes,
                "reservations": dict(sorted(self._reservations.items())),
            }


__all__ = ["DeviceResidencyPlanner", "DeviceResidencyReservation"]
