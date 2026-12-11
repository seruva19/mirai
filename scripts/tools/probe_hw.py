"""Opt-in user-space hardware, PCIe topology, and storage probe for Mirai.

Inspects PCIe link health from sysfs, queries Linux ``statx(STATX_DIOALIGN)``
without root privileges, benchmarks non-overlapping reads over real populated
files across one or more storage roots (solo and concurrent, plus optional
CUDA pinned H2D overlap), and emits an explicit TOML configuration snippet.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
import ctypes
from dataclasses import asdict, dataclass, field
import errno
import json
import mmap
import os
from pathlib import Path
import platform
import re
import struct
import sys
import time
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mirai.config.hardware_tiers import resolve_tier

STATX_DIOALIGN = 0x00002000
AT_FDCWD = -100
_STATX_SIZE = 256
_STATX_DIO_MEM_ALIGN_OFFSET = 152
_STATX_DIO_OFFSET_ALIGN_OFFSET = 156
_SYS_STATX_BY_MACHINE = {
    "x86_64": 332,
    "amd64": 332,
    "aarch64": 291,
    "arm64": 291,
}
_SHARD_SUFFIXES = (".safetensors", ".packed", ".bin", ".pt", ".gguf", ".dat")
_PCI_BDF_RE = re.compile(r"^[0-9a-fA-F]{4}:[0-9a-fA-F]{2}:[0-9a-fA-F]{2}\.[0-7]$")
_SPEED_RE = re.compile(r"([0-9]+(?:\.[0-9]+)?)\s*GT/s")


@dataclass(frozen=True)
class PcieDeviceInfo:
    bdf: str
    device_class: str
    role: str
    vendor_id: str
    device_id: str
    current_link_speed_gt_s: float | None
    max_link_speed_gt_s: float | None
    current_link_width: int | None
    max_link_width: int | None
    numa_node: int | None
    upstream_bridges: tuple[str, ...]
    degraded_link: bool
    degradation_reason: str | None = None


@dataclass(frozen=True)
class PcieTopologyReport:
    sysfs_available: bool
    gpus: tuple[PcieDeviceInfo, ...]
    nvme_controllers: tuple[PcieDeviceInfo, ...]
    shared_nvme_bridge_groups: tuple[tuple[str, tuple[str, ...]], ...]
    warnings: tuple[str, ...]


@dataclass(frozen=True)
class DioAlignInfo:
    path: str
    mem_align: int
    offset_align: int
    supported: bool
    source: str


@dataclass(frozen=True)
class StorageRootProbe:
    root: str
    sample_file: str
    file_size_bytes: int
    st_dev: int
    dio_align: DioAlignInfo
    solo_read_gb_s: float
    concurrent_read_gb_s: float
    bytes_read_solo: int
    bytes_read_concurrent: int
    direct_io_used: bool
    sparse_warning: bool


@dataclass(frozen=True)
class CudaProbeResult:
    available: bool
    device_name: str | None = None
    compute_capability: tuple[int, int] | None = None
    total_vram_gib: float | None = None
    exact_vram_gib: float | None = None
    async_engine_count: int | None = None
    pinned_h2d_gb_s: float | None = None
    overlap_read_gb_s: float | None = None
    overlap_h2d_gb_s: float | None = None
    matched_tier: str | None = None


@dataclass(frozen=True)
class HardwareRecommendation:
    shard_roots: tuple[str, ...]
    shard_root_weights: tuple[tuple[str, int], ...]
    shard_roots_cli: str | None
    weight_ratio_uncertainty: tuple[float, float] | None
    layerwise_microbatch_window: int
    exclusive_host_ram_budget_gib: float
    vram_budget_gib: float | None
    matched_tier: str | None
    warnings: tuple[str, ...] = field(default_factory=tuple)


@dataclass(frozen=True)
class HardwareProbeReport:
    platform: str
    total_ram_gib: float
    available_ram_gib: float
    pcie_topology: PcieTopologyReport
    storage_probes: tuple[StorageRootProbe, ...]
    aggregate_concurrent_gb_s: float
    cuda: CudaProbeResult
    recommendation: HardwareRecommendation


def _read_text(path: Path) -> str | None:
    try:
        return path.read_text(encoding="utf-8", errors="ignore").strip()
    except OSError:
        return None


def _parse_speed_gt_s(raw: str | None) -> float | None:
    if not raw:
        return None
    match = _SPEED_RE.search(raw)
    if not match:
        return None
    try:
        return float(match.group(1))
    except ValueError:
        return None


def _parse_optional_int(raw: str | None) -> int | None:
    if not raw:
        return None
    try:
        return int(raw.strip(), 0)
    except ValueError:
        return None


def _classify_pci_class(raw_class: str | None) -> str | None:
    if not raw_class:
        return None
    cleaned = raw_class.strip().lower()
    if cleaned.startswith("0x0300") or cleaned.startswith("0x0302"):
        return "gpu"
    if cleaned.startswith("0x0108"):
        return "nvme"
    return None


def _extract_upstream_bridges(device_dir: Path, bdf: str) -> tuple[str, ...]:
    try:
        resolved = device_dir.resolve()
    except OSError:
        resolved = device_dir
    bridges = [
        part
        for part in resolved.parts
        if _PCI_BDF_RE.match(part) and part.lower() != bdf.lower()
    ]
    return tuple(bridges)


def discover_pcie_topology(
    sysfs_root: Path | str = Path("/sys/bus/pci/devices"),
) -> PcieTopologyReport:
    """Inspect PCIe GPUs and NVMe controllers from sysfs without root access."""

    root = Path(sysfs_root)
    if not root.is_dir():
        return PcieTopologyReport(
            sysfs_available=False,
            gpus=(),
            nvme_controllers=(),
            shared_nvme_bridge_groups=(),
            warnings=(),
        )

    gpus: list[PcieDeviceInfo] = []
    nvmes: list[PcieDeviceInfo] = []
    warnings: list[str] = []

    for entry in sorted(root.iterdir(), key=lambda p: p.name):
        if not entry.is_dir():
            continue
        raw_class = _read_text(entry / "class")
        role = _classify_pci_class(raw_class)
        if role is None:
            continue
        cur_speed = _parse_speed_gt_s(_read_text(entry / "current_link_speed"))
        max_speed = _parse_speed_gt_s(_read_text(entry / "max_link_speed"))
        cur_width = _parse_optional_int(_read_text(entry / "current_link_width"))
        max_width = _parse_optional_int(_read_text(entry / "max_link_width"))
        numa_node = _parse_optional_int(_read_text(entry / "numa_node"))
        vendor_id = _read_text(entry / "vendor") or "unknown"
        device_id = _read_text(entry / "device") or "unknown"
        bridges = _extract_upstream_bridges(entry, entry.name)

        reasons: list[str] = []
        if cur_width is not None and max_width is not None and cur_width < max_width:
            reasons.append(f"width x{cur_width} < max x{max_width}")
        if (
            cur_speed is not None
            and max_speed is not None
            and cur_speed + 0.1 < max_speed
        ):
            reasons.append(f"speed {cur_speed:g} GT/s < max {max_speed:g} GT/s")
        degraded = bool(reasons)
        reason_text = "; ".join(reasons) if reasons else None

        info = PcieDeviceInfo(
            bdf=entry.name,
            device_class=raw_class or "unknown",
            role=role,
            vendor_id=vendor_id,
            device_id=device_id,
            current_link_speed_gt_s=cur_speed,
            max_link_speed_gt_s=max_speed,
            current_link_width=cur_width,
            max_link_width=max_width,
            numa_node=numa_node,
            upstream_bridges=bridges,
            degraded_link=degraded,
            degradation_reason=reason_text,
        )
        if role == "gpu":
            gpus.append(info)
            if degraded:
                warnings.append(
                    f"GPU {info.bdf} PCIe link is degraded ({reason_text})."
                )
        else:
            nvmes.append(info)
            if degraded:
                warnings.append(
                    f"NVMe {info.bdf} PCIe link is degraded ({reason_text})."
                )

    bridge_members: dict[str, list[str]] = {}
    for nvme in nvmes:
        if not nvme.upstream_bridges:
            continue
        root_bridge = nvme.upstream_bridges[0]
        bridge_members.setdefault(root_bridge, []).append(nvme.bdf)

    shared_groups: list[tuple[str, tuple[str, ...]]] = []
    for bridge, members in sorted(bridge_members.items()):
        if len(members) >= 2:
            shared_groups.append((bridge, tuple(sorted(members))))
            warnings.append(
                f"NVMe controllers {', '.join(sorted(members))} share upstream bridge "
                f"{bridge}; concurrent bandwidth may be capped by the shared uplink."
            )

    return PcieTopologyReport(
        sysfs_available=True,
        gpus=tuple(gpus),
        nvme_controllers=tuple(nvmes),
        shared_nvme_bridge_groups=tuple(shared_groups),
        warnings=tuple(warnings),
    )


def probe_dio_alignment(path: Path | str) -> DioAlignInfo:
    """Query Linux ``statx(STATX_DIOALIGN)`` without root, falling back to 4 KiB."""

    target = Path(path)
    if sys.platform.startswith("linux"):
        try:
            libc = ctypes.CDLL(None, use_errno=True)
            buf = ctypes.create_string_buffer(_STATX_SIZE)
            encoded = os.fsencode(str(target))
            rc = -1
            if hasattr(libc, "statx"):
                libc.statx.argtypes = [
                    ctypes.c_int,
                    ctypes.c_char_p,
                    ctypes.c_int,
                    ctypes.c_uint,
                    ctypes.c_void_p,
                ]
                libc.statx.restype = ctypes.c_int
                rc = int(libc.statx(AT_FDCWD, encoded, 0, STATX_DIOALIGN, buf))
            else:
                sysno = _SYS_STATX_BY_MACHINE.get(platform.machine().lower())
                if sysno is not None:
                    rc = int(
                        libc.syscall(
                            ctypes.c_long(sysno),
                            ctypes.c_int(AT_FDCWD),
                            ctypes.c_char_p(encoded),
                            ctypes.c_int(0),
                            ctypes.c_uint(STATX_DIOALIGN),
                            ctypes.c_void_p(ctypes.addressof(buf)),
                        )
                    )
            if rc == 0:
                raw = buf.raw
                stx_mask = struct.unpack_from("<I", raw, 0)[0]
                mem_align = struct.unpack_from("<I", raw, _STATX_DIO_MEM_ALIGN_OFFSET)[0]
                off_align = struct.unpack_from("<I", raw, _STATX_DIO_OFFSET_ALIGN_OFFSET)[0]
                if (stx_mask & STATX_DIOALIGN) and mem_align > 0 and off_align > 0:
                    return DioAlignInfo(
                        path=str(target),
                        mem_align=int(mem_align),
                        offset_align=int(off_align),
                        supported=True,
                        source="statx",
                    )
        except OSError:
            pass

    return DioAlignInfo(
        path=str(target),
        mem_align=4096,
        offset_align=4096,
        supported=False,
        source="fallback",
    )


def _select_sample_file(root_path: Path) -> Path:
    if root_path.is_file():
        return root_path
    if not root_path.is_dir():
        raise FileNotFoundError(f"Storage probe path does not exist: {root_path}")
    preferred: list[tuple[int, Path]] = []
    fallback: list[tuple[int, Path]] = []
    for candidate in root_path.rglob("*"):
        if not candidate.is_file():
            continue
        try:
            size = candidate.stat().st_size
        except OSError:
            continue
        if size <= 0:
            continue
        if candidate.suffix.lower() in _SHARD_SUFFIXES:
            preferred.append((size, candidate))
        else:
            fallback.append((size, candidate))
    pool = preferred if preferred else fallback
    if not pool:
        raise FileNotFoundError(
            f"No populated non-empty files found under storage root: {root_path}"
        )
    pool.sort(key=lambda item: (-item[0], str(item[1])))
    return pool[0][1]


def _is_sparse_file(st: os.stat_result) -> bool:
    blocks = getattr(st, "st_blocks", None)
    if blocks is None or st.st_size <= 0:
        return False
    allocated_bytes = int(blocks) * 512
    return allocated_bytes < int(st.st_size * 0.9)


def _read_non_overlapping_window(
    file_path: Path,
    *,
    start_offset: int,
    target_bytes: int,
    chunk_bytes: int,
    align_bytes: int,
    use_direct: bool,
) -> tuple[int, float, bool]:
    """Read aligned non-overlapping slices and return (bytes_read, elapsed_s, direct_used)."""

    align = max(4096, int(align_bytes))
    chunk = max(align, (int(chunk_bytes) // align) * align)
    offset = (int(start_offset) // align) * align
    flags = os.O_RDONLY | int(getattr(os, "O_BINARY", 0))
    direct_flag = getattr(os, "O_DIRECT", 0)
    direct_used = False

    if use_direct and direct_flag:
        try:
            fd = os.open(str(file_path), flags | direct_flag)
            direct_used = True
        except OSError:
            fd = os.open(str(file_path), flags)
    else:
        fd = os.open(str(file_path), flags)

    try:
        file_size = os.fstat(fd).st_size
        usable = ((file_size - offset) // align) * align if file_size > offset else 0
        if usable <= 0 and offset == 0:
            usable = file_size
        to_read = min(int(target_bytes), usable)
        if to_read <= 0:
            return 0, 0.0, direct_used

        read_total = 0
        if direct_used:
            aligned_buf = mmap.mmap(-1, chunk + align)
            raw_view = memoryview(aligned_buf)
            try:
                base_addr = ctypes.addressof(ctypes.c_char.from_buffer(raw_view))
                pad = (-base_addr) % align
                view = raw_view[pad : pad + chunk]
                try:
                    t0 = time.perf_counter()
                    pos = offset
                    while read_total < to_read:
                        step = min(chunk, to_read - read_total)
                        if step % align != 0:
                            step = (step // align) * align
                        if step <= 0:
                            break
                        if hasattr(os, "preadv"):
                            got = os.preadv(fd, [view[:step]], pos)
                        else:
                            os.lseek(fd, pos, os.SEEK_SET)
                            got = (
                                os.readv(fd, [view[:step]])
                                if hasattr(os, "readv")
                                else len(os.read(fd, step))
                            )
                        if got <= 0:
                            break
                        read_total += got
                        pos += got
                    elapsed = max(time.perf_counter() - t0, 1e-9)
                    return read_total, elapsed, True
                except OSError as exc:
                    fallback_errnos = {
                        errno.EINVAL,
                        errno.EPERM,
                        getattr(errno, "EOPNOTSUPP", errno.EINVAL),
                        getattr(errno, "ENOTSUP", errno.EINVAL),
                    }
                    if read_total > 0 or exc.errno not in fallback_errnos:
                        raise
                    os.close(fd)
                    fd = os.open(str(file_path), flags)
                    direct_used = False
                    read_total = 0
                finally:
                    view.release()
            finally:
                raw_view.release()
                aligned_buf.close()

        t0 = time.perf_counter()
        pos = offset
        while read_total < to_read:
            step = min(chunk, to_read - read_total)
            if hasattr(os, "pread"):
                data = os.pread(fd, step, pos)
            else:
                os.lseek(fd, pos, os.SEEK_SET)
                data = os.read(fd, step)
            if not data:
                break
            read_total += len(data)
            pos += len(data)
        elapsed = max(time.perf_counter() - t0, 1e-9)
        return read_total, elapsed, direct_used
    finally:
        os.close(fd)


def benchmark_storage_paths(
    paths: Sequence[Path | str],
    *,
    sample_mib: float = 64.0,
    chunk_mib: float = 4.0,
    use_direct: bool = True,
    dio_probe_fn: Callable[[Path | str], DioAlignInfo] = probe_dio_alignment,
    read_window_fn: Callable[..., tuple[int, float, bool]] = _read_non_overlapping_window,
) -> tuple[tuple[StorageRootProbe, ...], float]:
    """Benchmark each storage root solo and concurrently on non-overlapping offsets."""

    if not paths:
        return (), 0.0

    target_bytes = max(4096, int(round(float(sample_mib) * 1024 * 1024)))
    chunk_bytes = max(4096, int(round(float(chunk_mib) * 1024 * 1024)))

    prepared: list[tuple[str, Path, os.stat_result, DioAlignInfo, int, bool]] = []
    for raw_path in paths:
        root_path = Path(raw_path)
        sample_file = _select_sample_file(root_path)
        st = sample_file.stat()
        dio = dio_probe_fn(sample_file)
        align = max(dio.mem_align, dio.offset_align, 4096)
        sparse = _is_sparse_file(st)
        prepared.append((str(root_path), sample_file, st, dio, align, sparse))

    # Reserve strictly disjoint solo and concurrent windows before reading so
    # the concurrent pass never rereads offset 0 from page cache.
    window_plans: list[tuple[int, int | None, int]] = []
    for _root_str, _sample_file, st, _dio, align, _sparse in prepared:
        file_size = int(st.st_size)
        if file_size >= 2 * align:
            half_aligned = ((file_size // 2) // align) * align
            solo_budget = min(target_bytes, max(align, half_aligned))
            second_offset: int | None = solo_budget
            conc_budget = min(target_bytes, file_size - solo_budget)
        else:
            solo_budget = min(target_bytes, file_size)
            second_offset = None
            conc_budget = 0
        window_plans.append((solo_budget, second_offset, conc_budget))

    solo_results: list[tuple[int, float, bool]] = []
    for idx, (_root_str, sample_file, _st, _dio, align, _sparse) in enumerate(prepared):
        solo_budget, _second_offset, _conc_budget = window_plans[idx]
        solo_results.append(
            read_window_fn(
                sample_file,
                start_offset=0,
                target_bytes=solo_budget,
                chunk_bytes=chunk_bytes,
                align_bytes=align,
                use_direct=use_direct,
            )
        )

    def _run_concurrent(idx: int) -> tuple[int, float, bool]:
        _root_str, sample_file, _st, _dio, align, _sparse = prepared[idx]
        _solo_budget, second_offset, conc_budget = window_plans[idx]
        if second_offset is None or conc_budget <= 0:
            return 0, 0.0, False
        return read_window_fn(
            sample_file,
            start_offset=second_offset,
            target_bytes=conc_budget,
            chunk_bytes=chunk_bytes,
            align_bytes=align,
            use_direct=use_direct,
        )

    t_conc_start = time.perf_counter()
    if len(prepared) == 1:
        conc_results = [_run_concurrent(0)]
    else:
        with ThreadPoolExecutor(max_workers=len(prepared)) as pool:
            conc_results = list(pool.map(_run_concurrent, range(len(prepared))))
    wall_conc = max(time.perf_counter() - t_conc_start, 1e-9)

    probes: list[StorageRootProbe] = []
    total_conc_bytes = 0
    for idx, (root_str, sample_file, st, dio, _align, sparse) in enumerate(prepared):
        s_bytes, s_elapsed, s_direct = solo_results[idx]
        c_bytes, c_elapsed, c_direct = conc_results[idx]
        total_conc_bytes += c_bytes
        solo_gb_s = (s_bytes / 1e9) / max(s_elapsed, 1e-9) if s_bytes > 0 else 0.0
        conc_gb_s = (c_bytes / 1e9) / max(c_elapsed, 1e-9) if c_bytes > 0 else 0.0
        probes.append(
            StorageRootProbe(
                root=root_str,
                sample_file=str(sample_file),
                file_size_bytes=int(st.st_size),
                st_dev=int(st.st_dev),
                dio_align=dio,
                solo_read_gb_s=round(solo_gb_s, 3),
                concurrent_read_gb_s=round(conc_gb_s, 3),
                bytes_read_solo=int(s_bytes),
                bytes_read_concurrent=int(c_bytes),
                direct_io_used=bool(s_direct or c_direct),
                sparse_warning=sparse,
            )
        )

    agg_gb_s = (
        round((total_conc_bytes / 1e9) / wall_conc, 3)
        if total_conc_bytes > 0
        else 0.0
    )
    return tuple(probes), agg_gb_s


def detect_host_ram_gib() -> tuple[float, float]:
    """Return ``(total_ram_gib, available_ram_gib)`` without root."""

    try:
        import psutil

        vm = psutil.virtual_memory()
        return round(vm.total / 1024**3, 2), round(vm.available / 1024**3, 2)
    except Exception:
        pass

    meminfo = Path("/proc/meminfo")
    if meminfo.is_file():
        values: dict[str, int] = {}
        for line in meminfo.read_text(encoding="utf-8", errors="ignore").splitlines():
            parts = line.split()
            if len(parts) >= 2 and parts[0].endswith(":"):
                try:
                    values[parts[0][:-1]] = int(parts[1]) * 1024
                except ValueError:
                    continue
        total = values.get("MemTotal", 0) / 1024**3
        avail = values.get("MemAvailable", values.get("MemFree", 0)) / 1024**3
        if total > 0:
            return round(total, 2), round(avail, 2)
    return 0.0, 0.0


def probe_cuda_h2d(
    *,
    sample_mib: float = 64.0,
    storage_sample_file: Path | None = None,
    storage_align_bytes: int = 4096,
    use_direct: bool = True,
    skip_cuda: bool = False,
) -> CudaProbeResult:
    """Measure pinned H2D throughput and optional concurrent storage+H2D overlap."""

    if skip_cuda:
        return CudaProbeResult(available=False)
    try:
        import torch
    except ModuleNotFoundError:
        return CudaProbeResult(available=False)
    if not torch.cuda.is_available():
        return CudaProbeResult(available=False)

    idx = torch.cuda.current_device()
    props = torch.cuda.get_device_properties(idx)
    cap = tuple(int(v) for v in torch.cuda.get_device_capability(idx))
    raw_vram_gib = float(props.total_memory) / 1024**3
    total_vram_gib = round(raw_vram_gib, 2)
    tier = resolve_tier(profile=((cap[0], cap[1]), raw_vram_gib))
    tier_name = str(tier["name"]) if tier is not None else None
    async_engines = getattr(props, "async_engine_count", None)

    num_bytes = max(4 * 1024 * 1024, int(round(float(sample_mib) * 1024 * 1024)))
    host_buf = torch.empty(num_bytes, dtype=torch.uint8, pin_memory=True)
    dev_buf = torch.empty(num_bytes, dtype=torch.uint8, device="cuda")

    # Warm up H2D transfer before timing.
    dev_buf.copy_(host_buf, non_blocking=True)
    torch.cuda.synchronize(idx)
    t0 = time.perf_counter()
    iters = 4
    for _ in range(iters):
        dev_buf.copy_(host_buf, non_blocking=True)
    torch.cuda.synchronize(idx)
    h2d_elapsed = max(time.perf_counter() - t0, 1e-9)
    pinned_h2d_gb_s = round((num_bytes * iters / 1e9) / h2d_elapsed, 3)

    overlap_read_gb_s: float | None = None
    overlap_h2d_gb_s: float | None = None
    if storage_sample_file is not None and storage_sample_file.is_file():
        align_bytes = max(int(storage_align_bytes), 4096)

        def _disk_worker() -> tuple[int, float, bool]:
            return _read_non_overlapping_window(
                storage_sample_file,
                start_offset=0,
                target_bytes=num_bytes,
                chunk_bytes=4 * 1024 * 1024,
                align_bytes=align_bytes,
                use_direct=use_direct,
            )

        with ThreadPoolExecutor(max_workers=1) as pool:
            fut = pool.submit(_disk_worker)
            t1 = time.perf_counter()
            for _ in range(iters):
                dev_buf.copy_(host_buf, non_blocking=True)
            torch.cuda.synchronize(idx)
            h2d_ov = max(time.perf_counter() - t1, 1e-9)
            r_bytes, r_elapsed, _ = fut.result()
        overlap_h2d_gb_s = round((num_bytes * iters / 1e9) / h2d_ov, 3)
        if r_bytes > 0:
            overlap_read_gb_s = round((r_bytes / 1e9) / max(r_elapsed, 1e-9), 3)

    return CudaProbeResult(
        available=True,
        device_name=str(props.name),
        compute_capability=(cap[0], cap[1]),
        total_vram_gib=total_vram_gib,
        exact_vram_gib=raw_vram_gib,
        async_engine_count=int(async_engines) if async_engines is not None else None,
        pinned_h2d_gb_s=pinned_h2d_gb_s,
        overlap_read_gb_s=overlap_read_gb_s,
        overlap_h2d_gb_s=overlap_h2d_gb_s,
        matched_tier=tier_name,
    )


def _compute_shard_root_weights(
    probes: Sequence[StorageRootProbe],
    aggregate_concurrent_gb_s: float,
) -> tuple[tuple[tuple[str, int], ...], tuple[float, float] | None, list[str]]:
    warnings: list[str] = []
    if not probes:
        return (), None, warnings
    if len(probes) == 1:
        return ((probes[0].root, 1),), None, warnings

    measured = [
        (p, p.concurrent_read_gb_s if p.concurrent_read_gb_s > 0 else p.solo_read_gb_s)
        for p in probes
    ]
    max_solo = max((p.solo_read_gb_s for p in probes), default=0.0)
    if max_solo > 0 and aggregate_concurrent_gb_s > 0:
        if aggregate_concurrent_gb_s < max_solo * 1.35:
            warnings.append(
                f"Concurrent aggregate storage bandwidth ({aggregate_concurrent_gb_s:.2f} GB/s) "
                f"is less than 1.35x the fastest solo root ({max_solo:.2f} GB/s); "
                "roots may share an upstream PCIe/chipset link or physical device."
            )

    same_dev = len({p.st_dev for p in probes}) < len(probes)
    if same_dev:
        warnings.append(
            "Multiple storage roots resolved to the same filesystem device (st_dev); "
            "multi-root striping will not add physical NVMe bandwidth."
        )

    positive_bws = [bw for _p, bw in measured if bw > 0]
    min_bw = min(positive_bws) if positive_bws else 1.0
    weights: list[tuple[str, int]] = []
    ratios: list[float] = []
    for probe, bw in measured:
        ratio = (bw / min_bw) if bw > 0 else 1.0
        ratios.append(ratio)
        weights.append((probe.root, max(1, min(8, int(round(ratio))))))

    max_ratio = max(ratios) if ratios else 1.0
    uncertainty = (round(max(1.0, max_ratio * 0.85), 2), round(max_ratio * 1.15, 2))
    return tuple(weights), uncertainty, warnings


def build_hardware_recommendation(
    *,
    total_ram_gib: float,
    available_ram_gib: float | None = None,
    pcie_topology: PcieTopologyReport,
    storage_probes: Sequence[StorageRootProbe],
    aggregate_concurrent_gb_s: float,
    cuda: CudaProbeResult,
) -> HardwareRecommendation:
    """Translate measured host, PCIe, storage, and GPU facts into explicit config caps."""

    warnings = list(pcie_topology.warnings)
    for probe in storage_probes:
        if probe.sparse_warning:
            warnings.append(
                f"Sample file {probe.sample_file} appears sparse; benchmark numbers "
                "may overstate physical NVMe throughput."
            )
        if probe.bytes_read_concurrent == 0:
            warnings.append(
                f"Sample file {probe.sample_file} is too small for two disjoint aligned "
                "windows; concurrent read measurement was skipped."
            )

    weights, uncertainty, storage_warnings = _compute_shard_root_weights(
        storage_probes, aggregate_concurrent_gb_s
    )
    warnings.extend(storage_warnings)

    if cuda.async_engine_count == 1:
        warnings.append(
            "GPU reports 1 copy engine (half-duplex H2D/D2H contention); prefer "
            "activation recomputation over PCIe activation offload during weight streaming."
        )

    # Reserve OS headroom so host residency stays clear of swap/OOM.
    if total_ram_gib >= 48.0:
        host_cap = round(max(16.0, total_ram_gib - 16.0), 1)
    elif total_ram_gib > 0.0:
        host_cap = round(max(4.0, total_ram_gib * 0.75), 1)
    else:
        host_cap = 32.0

    if available_ram_gib is not None and total_ram_gib > 0:
        host_cap = min(host_cap, max(0.0, available_ram_gib - min(2.0, available_ram_gib * 0.25)))

    vram_cap: float | None = None
    effective_vram = (
        cuda.exact_vram_gib if cuda.exact_vram_gib is not None else cuda.total_vram_gib
    )
    if cuda.available and effective_vram is not None:
        frac = 0.75 if effective_vram <= 32.0 else 0.80
        vram_cap = round(effective_vram * frac, 1)

    # Recommend larger layerwise microbatch amortization when storage bandwidth is tighter.
    eff_bw = aggregate_concurrent_gb_s or max(
        (p.solo_read_gb_s for p in storage_probes), default=0.0
    )
    if eff_bw >= 18.0:
        microbatch_m = 4
    elif eff_bw > 0.0 and eff_bw < 10.0:
        microbatch_m = 8
    else:
        microbatch_m = 6

    shard_roots_cli = (
        ",".join(f"{root}:{weight}" for root, weight in weights) if weights else None
    )

    return HardwareRecommendation(
        shard_roots=tuple(p.root for p in storage_probes),
        shard_root_weights=weights,
        shard_roots_cli=shard_roots_cli,
        weight_ratio_uncertainty=uncertainty,
        layerwise_microbatch_window=microbatch_m,
        exclusive_host_ram_budget_gib=host_cap,
        vram_budget_gib=vram_cap,
        matched_tier=cuda.matched_tier,
        warnings=tuple(warnings),
    )


def _toml_escape(value: str) -> str:
    return value.replace("\\", "\\\\").replace('"', '\\"')


def render_toml_snippet(report: HardwareProbeReport) -> str:
    """Render an explicit, valid TOML snippet for user configs."""

    rec = report.recommendation
    lines = [
        "# Generated by scripts/tools/probe_hw.py (opt-in hardware recommendation)",
        "[memory]",
    ]
    if rec.matched_tier:
        lines.append(f'# matched_hardware_tier = "{_toml_escape(rec.matched_tier)}"')
    lines.append(f"# host_ram_budget_gib = {rec.exclusive_host_ram_budget_gib:.1f}")
    if rec.vram_budget_gib is not None:
        lines.append(f"device_residency_budget_gib = {rec.vram_budget_gib:.1f}")
    if rec.shard_roots_cli:
        lines.append(f'# shard_roots = "{_toml_escape(rec.shard_roots_cli)}"')
        if rec.weight_ratio_uncertainty is not None:
            lo, hi = rec.weight_ratio_uncertainty
            lines.append(f"# measured_root_ratio_band = [{lo:.2f}, {hi:.2f}]")
    lines.append("")
    lines.append("[training]")
    lines.append('# Only for grad_accum_schedule = "layerwise"')
    lines.append(f"# layerwise_microbatch_window = {rec.layerwise_microbatch_window}")
    if rec.warnings:
        lines.append("")
        for warn in rec.warnings:
            lines.append(f"# WARNING: {warn}")
    return "\n".join(lines) + "\n"


def run_hardware_probe(
    *,
    storage_paths: Sequence[Path | str] = (),
    sample_mib: float = 64.0,
    chunk_mib: float = 4.0,
    use_direct: bool = True,
    skip_cuda: bool = False,
    sysfs_root: Path | str = Path("/sys/bus/pci/devices"),
    dio_probe_fn: Callable[[Path | str], DioAlignInfo] = probe_dio_alignment,
    read_window_fn: Callable[..., tuple[int, float, bool]] = _read_non_overlapping_window,
    cuda_probe_fn: Callable[..., CudaProbeResult] = probe_cuda_h2d,
    ram_detect_fn: Callable[[], tuple[float, float]] = detect_host_ram_gib,
) -> HardwareProbeReport:
    """Run the full user-space hardware probe and build a structured report."""

    total_ram, avail_ram = ram_detect_fn()
    topology = discover_pcie_topology(sysfs_root=sysfs_root)
    probes, agg_gb_s = benchmark_storage_paths(
        storage_paths,
        sample_mib=sample_mib,
        chunk_mib=chunk_mib,
        use_direct=use_direct,
        dio_probe_fn=dio_probe_fn,
        read_window_fn=read_window_fn,
    )
    first_sample = Path(probes[0].sample_file) if probes else None
    first_align = (
        max(probes[0].dio_align.mem_align, probes[0].dio_align.offset_align, 4096)
        if probes
        else 4096
    )
    cuda = cuda_probe_fn(
        sample_mib=sample_mib,
        storage_sample_file=first_sample,
        storage_align_bytes=first_align,
        use_direct=use_direct,
        skip_cuda=skip_cuda,
    )
    rec = build_hardware_recommendation(
        total_ram_gib=total_ram,
        available_ram_gib=avail_ram,
        pcie_topology=topology,
        storage_probes=probes,
        aggregate_concurrent_gb_s=agg_gb_s,
        cuda=cuda,
    )
    return HardwareProbeReport(
        platform=sys.platform,
        total_ram_gib=total_ram,
        available_ram_gib=avail_ram,
        pcie_topology=topology,
        storage_probes=probes,
        aggregate_concurrent_gb_s=agg_gb_s,
        cuda=cuda,
        recommendation=rec,
    )


def _parse_paths(values: Sequence[str] | None) -> list[str]:
    resolved: list[str] = []
    for item in values or ():
        for part in str(item).split(","):
            cleaned = part.strip()
            if cleaned:
                resolved.append(cleaned)
    return resolved


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Probe PCIe topology, O_DIRECT alignment, storage bandwidth across "
            "existing shard roots, and optional CUDA H2D throughput without root."
        )
    )
    parser.add_argument(
        "--path",
        action="append",
        dest="paths",
        default=[],
        help="Existing shard file or directory to benchmark (repeatable or comma-separated).",
    )
    parser.add_argument(
        "--sample-mib",
        type=float,
        default=64.0,
        help="Non-overlapping bytes per pass per storage root in MiB (default: 64).",
    )
    parser.add_argument(
        "--chunk-mib",
        type=float,
        default=4.0,
        help="Read chunk size in MiB (default: 4).",
    )
    parser.add_argument(
        "--no-direct",
        action="store_true",
        help="Disable O_DIRECT even when supported by the OS.",
    )
    parser.add_argument(
        "--skip-cuda",
        action="store_true",
        help="Skip CUDA device and pinned H2D probing.",
    )
    parser.add_argument(
        "--sysfs-root",
        default="/sys/bus/pci/devices",
        help="PCI sysfs root directory (default: /sys/bus/pci/devices).",
    )
    parser.add_argument(
        "--format",
        choices=("toml", "json", "summary"),
        default="summary",
        help="Output format (default: summary with TOML snippet).",
    )
    args = parser.parse_args(argv)

    report = run_hardware_probe(
        storage_paths=_parse_paths(args.paths),
        sample_mib=args.sample_mib,
        chunk_mib=args.chunk_mib,
        use_direct=not args.no_direct,
        skip_cuda=args.skip_cuda,
        sysfs_root=args.sysfs_root,
    )

    if args.format == "json":
        print(json.dumps(asdict(report), indent=2))
        return 0
    if args.format == "toml":
        print(render_toml_snippet(report), end="")
        return 0

    print(
        f"Host RAM: {report.total_ram_gib:.1f} GiB total "
        f"({report.available_ram_gib:.1f} GiB available)"
    )
    if report.cuda.available:
        print(
            f"CUDA GPU: {report.cuda.device_name} "
            f"(sm_{report.cuda.compute_capability[0]}{report.cuda.compute_capability[1]}, "
            f"{report.cuda.total_vram_gib:.1f} GiB VRAM, "
            f"pinned H2D={report.cuda.pinned_h2d_gb_s:.2f} GB/s)"
        )
    if report.storage_probes:
        for probe in report.storage_probes:
            print(
                f"Storage [{probe.root}]: solo={probe.solo_read_gb_s:.2f} GB/s, "
                f"concurrent={probe.concurrent_read_gb_s:.2f} GB/s, "
                f"dio_align={probe.dio_align.mem_align}/{probe.dio_align.offset_align} "
                f"({probe.dio_align.source}), direct={probe.direct_io_used}"
            )
        print(f"Aggregate concurrent storage: {report.aggregate_concurrent_gb_s:.2f} GB/s")
    print()
    print(render_toml_snippet(report), end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
