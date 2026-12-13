import logging
import os
from dataclasses import dataclass
from typing import Any, Callable


logger = logging.getLogger("LampyreLowVRAMPinning")
MIB = 1024 ** 2


@dataclass(frozen=True)
class PinnedAllocation:
    name: str
    size_bytes: int
    pinned: bool
    buffer: Any


def resolve_pinning_budget(
    ram_available_mb: float,
    settings: dict[str, Any] | None = None,
    *,
    platform: str | None = None,
) -> int:
    settings = settings if isinstance(settings, dict) else {}
    platform_name = platform or ("nt" if os.name == "nt" else "posix")
    automatic_default = 0.40 if platform_name == "nt" else 0.60
    requested = settings.get("perc_reserved_mem_max", automatic_default)
    try:
        coefficient = float(requested)
    except (TypeError, ValueError):
        coefficient = automatic_default
    maximum = 0.40 if platform_name == "nt" else 0.60
    coefficient = max(0.0, min(maximum, coefficient))
    return int(max(0.0, float(ram_available_mb)) * MIB * coefficient)


class PinningManager:
    def __init__(
        self,
        settings: dict[str, Any] | None,
        *,
        ram_available_mb: float,
        pinned_allocator: Callable[[int], Any],
        pageable_allocator: Callable[[int], Any],
        platform: str | None = None,
    ):
        settings = settings if isinstance(settings, dict) else {}
        self.mode = str(settings.get("pinned_memory", "partial"))
        self.partial = bool(settings.get("partial_pinning", True))
        self.smart = bool(settings.get("smart_pinning", True))
        self.budget_bytes = resolve_pinning_budget(
            ram_available_mb, settings, platform=platform
        )
        self.used_bytes = 0
        self._pinned_allocator = pinned_allocator
        self._pageable_allocator = pageable_allocator
        self.allocations: dict[str, PinnedAllocation] = {}
        self.failures: list[dict[str, Any]] = []
        self.synchronous_fallback = self.mode in ("off", "dynamic")

    @property
    def remaining_bytes(self) -> int:
        return max(0, self.budget_bytes - self.used_bytes)

    @property
    def pinned_mb(self) -> float:
        return self.used_bytes / MIB

    def allocate(
        self,
        name: str,
        size_bytes: int,
        *,
        required: bool = False,
    ) -> PinnedAllocation:
        size_bytes = max(0, int(size_bytes))
        if size_bytes == 0:
            allocation = PinnedAllocation(
                name, 0, False, self._pageable_allocator(0)
            )
            self.allocations[name] = allocation
            return allocation
        can_pin = (
            self.mode != "off"
            and (self.mode == "full" or self.partial or required)
            and size_bytes <= self.remaining_bytes
        )
        if can_pin:
            try:
                buffer = self._pinned_allocator(size_bytes)
                self.used_bytes += size_bytes
                allocation = PinnedAllocation(name, size_bytes, True, buffer)
                self.allocations[name] = allocation
                return allocation
            except (MemoryError, RuntimeError, OSError) as exc:
                self.failures.append(
                    {
                        "name": name,
                        "size_bytes": size_bytes,
                        "error": f"{type(exc).__name__}: {exc}",
                    }
                )
                self.synchronous_fallback = True
                logger.warning(
                    "Pinning de %s impossible (%s); buffer pageable utilisé.",
                    name,
                    exc,
                )
        allocation = PinnedAllocation(
            name, size_bytes, False, self._pageable_allocator(size_bytes)
        )
        self.allocations[name] = allocation
        return allocation

    def reserve_staging_ring(self, slot_sizes: list[int]) -> list[PinnedAllocation]:
        return [
            self.allocate(
                f"staging.{index}",
                size_bytes,
                required=True,
            )
            for index, size_bytes in enumerate(slot_sizes)
        ]

    def release(self, name: str) -> None:
        allocation = self.allocations.pop(name, None)
        if allocation is not None and allocation.pinned:
            self.used_bytes = max(0, self.used_bytes - allocation.size_bytes)

    def close(self) -> None:
        self.allocations.clear()
        self.used_bytes = 0

    def status(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "budget_mb": round(self.budget_bytes / MIB, 1),
            "used_mb": round(self.pinned_mb, 1),
            "remaining_mb": round(self.remaining_bytes / MIB, 1),
            "synchronous_fallback": self.synchronous_fallback,
            "allocations": [
                {
                    "name": allocation.name,
                    "size_bytes": allocation.size_bytes,
                    "pinned": allocation.pinned,
                }
                for allocation in self.allocations.values()
            ],
            "failures": list(self.failures),
        }
