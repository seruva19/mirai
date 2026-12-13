"""Optional CPU placement for dedicated streaming workers only."""

from __future__ import annotations

import os
import re
import sys
from dataclasses import dataclass
from pathlib import Path


def _cpu_list(spec: str) -> set[int]:
    cpus = set()
    for part in spec.split(","):
        if not re.fullmatch(r"[0-9]{1,5}(?:-[0-9]{1,5})?", part):
            raise ValueError(f"Invalid packed worker CPU list: {spec!r}.")
        lo, _, hi = part.partition("-")
        first, last = int(lo), int(hi or lo)
        if last < first or last > 65535:
            raise ValueError(f"Invalid packed worker CPU range: {part!r}.")
        cpus.update(range(first, last + 1))
    return cpus


def _local_cpus(devices, root: Path) -> set[int]:
    # Require consistent locality across all devices served by the pool.
    # A missing node, virtual disk or mixed sockets leaves scheduling to Linux.
    if len(list((root / "devices/system/node").glob("node[0-9]*"))) < 2:
        return set()
    common = None
    for device in set(devices):
        entry = root / "dev/block" / f"{os.major(device)}:{os.minor(device)}"
        try:
            path = entry.resolve(strict=True)
            cpus = next((p / "local_cpulist" for p in (path, *path.parents) if (p / "local_cpulist").is_file()), None)
            if cpus is None:
                return set()
            local = _cpu_list(cpus.read_text().strip())
        except (OSError, ValueError):
            return set()
        common = local if common is None else common & local
    return common or set()


def _windows_mask(cpus=None):
    import ctypes as ct

    kernel = ct.WinDLL("kernel32", use_last_error=True)
    mask = ct.c_size_t
    if cpus is None:
        kernel.GetCurrentProcess.restype = ct.c_void_p
        query = kernel.GetProcessAffinityMask
        query.argtypes = [ct.c_void_p, ct.POINTER(mask), ct.POINTER(mask)]
        query.restype = ct.c_int
        allowed, system = mask(), mask()
        if not query(kernel.GetCurrentProcess(), ct.byref(allowed), ct.byref(system)):
            raise ct.WinError(ct.get_last_error())
        return {i for i in range(8 * ct.sizeof(mask)) if allowed.value & (1 << i)}
    kernel.GetCurrentThread.restype = ct.c_void_p
    apply = kernel.SetThreadAffinityMask
    apply.argtypes = [ct.c_void_p, mask]
    apply.restype = mask
    if not apply(kernel.GetCurrentThread(), sum(1 << i for i in cpus)):
        raise ct.WinError(ct.get_last_error())


@dataclass(frozen=True)
class WorkerAffinity:
    cpus: tuple[int, ...]

    def __call__(self) -> None:
        if sys.platform == "win32":
            _windows_mask(self.cpus)
        else:
            os.sched_setaffinity(0, self.cpus)


def worker_affinity(role, *, devices=(), sysfs=Path("/sys")) -> WorkerAffinity | None:
    key = f"MIRAI_PACKED_{role}_CPUS"
    spec = os.environ.get(key, "").strip()
    if not spec:
        return None
    if spec == "local" and role == "IO":
        if sys.platform != "linux":
            return None
        requested = _local_cpus(devices, sysfs)
        if not requested:
            return None
    elif re.fullmatch(r"pci:[0-9a-fA-F]{4}:[0-9a-fA-F]{2}:[0-9a-fA-F]{2}\.[0-7]", spec):
        if sys.platform != "linux":
            raise ValueError(f"{key} PCI locality requires Linux sysfs.")
        requested = _cpu_list((sysfs / "bus/pci/devices" / spec[4:].lower() / "local_cpulist").read_text().strip())
    else:
        requested = _cpu_list(spec)
    if sys.platform == "win32":
        allowed = _windows_mask()
    elif sys.platform == "linux":
        allowed = os.sched_getaffinity(os.getpid())
    else:
        raise ValueError(f"{key} requires Linux or Windows.")
    if spec == "local" or spec.startswith("pci:"):
        requested &= allowed
        if spec == "local" and not requested:
            return None
    if not requested or not requested <= allowed:
        raise ValueError(f"{key} must select available CPUs within the process mask.")
    return WorkerAffinity(tuple(sorted(requested)))
