import logging
import os
from collections.abc import MutableMapping
from typing import Any


logger = logging.getLogger("LampyreLowVRAM")
DEFAULT_FRAGMENTATION_MB = 128


def _allocator_items(raw: str) -> list[tuple[str, str]]:
    items: list[tuple[str, str]] = []
    positions: dict[str, int] = {}
    for part in (raw or "").split(","):
        if ":" not in part:
            continue
        key, value = part.split(":", 1)
        key, value = key.strip(), value.strip()
        if not key or not value:
            continue
        if key in positions:
            items[positions[key]] = (key, value)
        else:
            positions[key] = len(items)
            items.append((key, value))
    return items


def configure_allocator_environment(
    settings: dict[str, Any],
    environ: MutableMapping[str, str] | None = None,
) -> str:
    target = environ if environ is not None else os.environ
    current = target.get("PYTORCH_CUDA_ALLOC_CONF", "")
    items = _allocator_items(current)
    if bool(settings.get("low_vram_enabled", False)):
        keys = {key for key, _ in items}
        if "max_split_size_mb" not in keys:
            items.append(("max_split_size_mb", str(DEFAULT_FRAGMENTATION_MB)))
    rendered = ",".join(f"{key}:{value}" for key, value in items)
    if rendered:
        target["PYTORCH_CUDA_ALLOC_CONF"] = rendered
    return rendered


def configure_cuda_module_loading_environment(
    settings: dict[str, Any],
    environ: MutableMapping[str, str] | None = None,
) -> str | None:
    target = environ if environ is not None else os.environ
    if not bool(settings.get("low_vram_enabled", False)):
        return target.get("CUDA_MODULE_LOADING")
    target.setdefault("CUDA_MODULE_LOADING", "LAZY")
    target["LAMPYRE_LOW_VRAM_ENABLED"] = "1"
    return target["CUDA_MODULE_LOADING"]


def configure_low_vram_logging(
    settings: dict[str, Any],
    environ: MutableMapping[str, str] | None = None,
) -> int:
    target = environ if environ is not None else os.environ
    enabled = bool(settings.get("low_vram_enabled", False))
    level = logging.INFO if enabled else logging.WARNING
    target["LAMPYRE_LOW_VRAM_LOG"] = logging.getLevelName(level)
    logger.setLevel(level)
    return level


def bootstrap_low_vram(
    settings: dict[str, Any],
    environ: MutableMapping[str, str] | None = None,
) -> dict[str, Any]:
    allocator = configure_allocator_environment(settings, environ=environ)
    module_loading = configure_cuda_module_loading_environment(
        settings, environ=environ
    )
    level = configure_low_vram_logging(settings, environ=environ)
    enabled = bool(settings.get("low_vram_enabled", False))
    return {
        "enabled": enabled,
        "allocator": allocator,
        "cuda_module_loading": module_loading,
        "log_level": logging.getLevelName(level),
    }
