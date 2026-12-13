from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class VaeTilingDecision:
    enabled: bool
    reason: str
    cache_key: tuple[int, int, int]
    changed: bool


def _same_geometry_decision(
    previous: VaeTilingDecision | None,
    cache_key: tuple[int, int, int],
) -> bool:
    return previous is not None and previous.cache_key == cache_key


def decide_vae_tiling(
    width: int,
    height: int,
    *,
    profile: int,
    free_vram_mb: float,
    previous: VaeTilingDecision | None = None,
) -> VaeTilingDecision:
    key = (int(width), int(height), int(profile))
    area = int(width) * int(height)
    enabled = (
        profile >= 3
        or area > 768 * 768
        or (free_vram_mb > 0 and free_vram_mb < 4096)
    )
    reasons = []
    if profile >= 3:
        reasons.append("profil économique")
    if area > 768 * 768:
        reasons.append("surface de tuile élevée")
    if free_vram_mb > 0 and free_vram_mb < 4096:
        reasons.append("VRAM libre faible")
    return VaeTilingDecision(
        enabled=enabled,
        reason="; ".join(reasons) if reasons else "tuile compacte et marge suffisante",
        cache_key=key,
        changed=not _same_geometry_decision(previous, key)
        or (previous is not None and previous.enabled != enabled),
    )


def apply_vae_tiling(
    vae: Any,
    decision: VaeTilingDecision,
) -> VaeTilingDecision:
    if vae is None or not decision.changed:
        return decision
    if decision.enabled:
        if hasattr(vae, "enable_tiling"):
            vae.enable_tiling()
        if hasattr(vae, "enable_slicing"):
            vae.enable_slicing()
    else:
        if hasattr(vae, "disable_tiling"):
            vae.disable_tiling()
        if hasattr(vae, "disable_slicing"):
            vae.disable_slicing()
    return decision
