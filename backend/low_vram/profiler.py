import ctypes
import logging
import os
import time
from dataclasses import asdict, dataclass
from typing import Any


logger = logging.getLogger("LampyreLowVRAMProfiler")
MIB = 1024 ** 2


@dataclass(frozen=True)
class MemorySnapshot:
    phase: str
    detail: str
    vram_allocated_mb: float
    vram_reserved_mb: float
    vram_free_mb: float
    ram_used_mb: float
    ram_available_mb: float
    pinned_ram_mb: float
    elapsed_ms: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _linux_ram_mb() -> tuple[float, float]:
    values: dict[str, int] = {}
    with open("/proc/meminfo", "r", encoding="ascii") as stream:
        for line in stream:
            key, separator, raw = line.partition(":")
            if not separator:
                continue
            try:
                values[key] = int(raw.strip().split()[0]) * 1024
            except (IndexError, ValueError):
                continue
    total = values.get("MemTotal", 0)
    available = values.get("MemAvailable", values.get("MemFree", 0))
    return max(0.0, (total - available) / MIB), available / MIB


def _windows_ram_mb() -> tuple[float, float]:
    class MemoryStatusEx(ctypes.Structure):
        _fields_ = [
            ("dwLength", ctypes.c_ulong),
            ("dwMemoryLoad", ctypes.c_ulong),
            ("ullTotalPhys", ctypes.c_ulonglong),
            ("ullAvailPhys", ctypes.c_ulonglong),
            ("ullTotalPageFile", ctypes.c_ulonglong),
            ("ullAvailPageFile", ctypes.c_ulonglong),
            ("ullTotalVirtual", ctypes.c_ulonglong),
            ("ullAvailVirtual", ctypes.c_ulonglong),
            ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
        ]

    status = MemoryStatusEx()
    status.dwLength = ctypes.sizeof(MemoryStatusEx)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
        raise ctypes.WinError()
    return (
        max(0.0, (status.ullTotalPhys - status.ullAvailPhys) / MIB),
        status.ullAvailPhys / MIB,
    )


def query_system_ram_mb() -> tuple[float, float]:
    try:
        if os.name == "nt":
            return _windows_ram_mb()
        if os.path.exists("/proc/meminfo"):
            return _linux_ram_mb()
    except Exception as exc:
        logger.warning("Télémétrie RAM indisponible: %s", exc)
    return 0.0, 0.0


class VRAMProfiler:
    def __init__(self, torch_module: Any = None, *, max_snapshots: int = 128):
        self.torch = torch_module
        self.max_snapshots = max(1, int(max_snapshots))
        self._started_at = time.perf_counter()
        self.snapshots: list[MemorySnapshot] = []

    def _vram_values(self) -> tuple[float, float, float]:
        if self.torch is None or not hasattr(self.torch, "cuda"):
            return 0.0, 0.0, 0.0
        cuda = self.torch.cuda
        try:
            if not cuda.is_available():
                return 0.0, 0.0, 0.0
            allocated = float(cuda.memory_allocated(0)) / MIB
            reserved = float(cuda.memory_reserved(0)) / MIB
            if hasattr(cuda, "mem_get_info"):
                free_bytes, _ = cuda.mem_get_info()
                free = float(free_bytes) / MIB
            else:
                free = 0.0
            return allocated, reserved, free
        except Exception as exc:
            logger.warning("Télémétrie VRAM indisponible: %s", exc)
            return 0.0, 0.0, 0.0

    def reset_clock(self) -> None:
        self._started_at = time.perf_counter()

    def snapshot(
        self,
        phase: str,
        detail: str = "",
        *,
        pinned_ram_mb: float = 0.0,
    ) -> MemorySnapshot:
        now = time.perf_counter()
        allocated, reserved, free = self._vram_values()
        ram_used, ram_available = query_system_ram_mb()
        snapshot = MemorySnapshot(
            phase=str(phase),
            detail=str(detail),
            vram_allocated_mb=round(allocated, 1),
            vram_reserved_mb=round(reserved, 1),
            vram_free_mb=round(free, 1),
            ram_used_mb=round(ram_used, 1),
            ram_available_mb=round(ram_available, 1),
            pinned_ram_mb=round(max(0.0, float(pinned_ram_mb or 0.0)), 1),
            elapsed_ms=round((now - self._started_at) * 1000.0, 1),
        )
        self.snapshots.append(snapshot)
        if len(self.snapshots) > self.max_snapshots:
            del self.snapshots[:-self.max_snapshots]
        return snapshot

    def latest(self) -> dict[str, Any] | None:
        return self.snapshots[-1].to_dict() if self.snapshots else None

    def export(self) -> list[dict[str, Any]]:
        return [snapshot.to_dict() for snapshot in self.snapshots]
