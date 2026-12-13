import math
from typing import Any

from backend.low_vram.config import RESOLUTION_POLICIES


PIXEL_ALIGNMENT = 16


def _positive_dimensions(width: int, height: int) -> tuple[int, int]:
    try:
        width = int(width)
        height = int(height)
    except (TypeError, ValueError) as exc:
        raise ValueError("Dimensions d'image invalides.") from exc
    if width <= 0 or height <= 0:
        raise ValueError("Les dimensions d'image doivent être positives.")
    return width, height


def aligned_resize_dimensions(
    width: int,
    height: int,
    native_work_mp: float = 1.0,
    *,
    alignment: int = PIXEL_ALIGNMENT,
) -> tuple[int, int]:
    width, height = _positive_dimensions(width, height)
    try:
        megapixels = float(native_work_mp)
    except (TypeError, ValueError) as exc:
        raise ValueError("Seuil mégapixels invalide.") from exc
    if megapixels <= 0 or alignment <= 0:
        raise ValueError("Le seuil mégapixels et l'alignement doivent être positifs.")

    native_pixels = megapixels * 1024.0 ** 2
    if width * height <= native_pixels:
        return width, height
    aspect = width / float(height)
    ideal_width_units = max(
        1, int(round(math.sqrt(native_pixels * aspect) / alignment))
    )
    candidates: list[tuple[float, int, int, int]] = []
    for width_units in range(
        max(1, ideal_width_units - 64), ideal_width_units + 65
    ):
        candidate_width = width_units * alignment
        if candidate_width >= width:
            continue
        maximum_height_units = int(native_pixels // (candidate_width * alignment))
        ideal_height_units = int(round(candidate_width / aspect / alignment))
        for height_units in {
            max(1, maximum_height_units),
            max(1, min(maximum_height_units, ideal_height_units)),
        }:
            candidate_height = height_units * alignment
            if candidate_height >= height:
                continue
            area = candidate_width * candidate_height
            ratio_error = abs((candidate_width / candidate_height) - aspect) / aspect
            candidates.append(
                (ratio_error, -area, candidate_width, candidate_height)
            )
    if not candidates:
        return alignment, alignment
    _, _, resized_width, resized_height = min(candidates)
    return resized_width, resized_height


def resolve_resolution_policy(
    settings: dict[str, Any] | None,
    explicit_policy: str = "auto",
) -> str:
    settings = settings if isinstance(settings, dict) else {}
    explicit = str(explicit_policy or "auto").strip().lower()
    if explicit in RESOLUTION_POLICIES:
        return explicit
    configured = str(settings.get("resolution_policy", "ask")).strip().lower()
    return configured if configured in RESOLUTION_POLICIES else "ask"


def build_resolution_estimate(
    width: int,
    height: int,
    settings: dict[str, Any] | None = None,
    *,
    explicit_policy: str = "auto",
) -> dict[str, Any]:
    width, height = _positive_dimensions(width, height)
    settings = settings if isinstance(settings, dict) else {}
    try:
        native_work_mp = float(settings.get("native_work_mp", 1.0))
    except (TypeError, ValueError):
        native_work_mp = 1.0
    native_work_mp = max(0.1, min(32.0, native_work_mp))
    proposal = aligned_resize_dimensions(width, height, native_work_mp)
    native_pixels = native_work_mp * 1024.0 ** 2
    input_megapixels = width * height / 1_000_000.0
    exceeded = width * height > native_pixels
    policy = resolve_resolution_policy(settings, explicit_policy)
    return {
        "native_work_mp": native_work_mp,
        "input_megapixels": round(input_megapixels, 4),
        "native_limit_exceeded": exceeded,
        "resize_proposal": list(proposal),
        "resize_policy": f"{PIXEL_ALIGNMENT}-aligned",
        "tile_policy_available": True,
        "resolution_policy": policy,
        "resolution_decision_required": exceeded and policy == "ask",
    }
