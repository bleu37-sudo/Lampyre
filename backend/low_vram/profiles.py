from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class MemoryProfile:
    index: int
    name: str
    resident_transformer_blocks: int
    prefetch_blocks: int
    pinning_mode: str
    block_streaming: bool
    use_group_offload: bool
    working_vram_mb: int
    release_text_encoder_after_prompt: bool
    resident_vae: bool
    synchronous_transfer_fallback: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


PROFILES = (
    MemoryProfile(0, "high-vram", 0, 0, "off", False, False, 4096, False, True, False),
    MemoryProfile(1, "high-performance", 8, 2, "partial", True, True, 3072, False, True, False),
    MemoryProfile(2, "balanced", 4, 1, "partial", True, True, 2304, True, False, False),
    MemoryProfile(3, "economical", 2, 1, "partial", True, True, 1792, True, False, False),
    MemoryProfile(4, "recommended-low-vram", 1, 1, "partial", True, False, 1536, True, False, True),
    MemoryProfile(5, "minimum", 0, 0, "dynamic", True, False, 1024, True, False, True),
)
PROFILE_BY_INDEX = {profile.index: profile for profile in PROFILES}


def get_profile(value: int | str) -> MemoryProfile:
    try:
        return PROFILE_BY_INDEX[int(value)]
    except (TypeError, ValueError, KeyError):
        return PROFILES[4]


def select_profile(
    settings: dict[str, Any] | None,
    *,
    total_vram_mb: float,
    free_vram_mb: float,
    ram_available_mb: float,
    bf16_supported: bool,
    quantized: bool = False,
) -> tuple[MemoryProfile, list[str]]:
    settings = settings if isinstance(settings, dict) else {}
    override = str(settings.get("low_vram_profile_override", "auto")).lower()
    requested = str(settings.get("low_vram_profile", "auto")).lower()
    for value in (override, requested):
        if value.isdigit() and int(value) in PROFILE_BY_INDEX:
            selected = get_profile(value)
            return selected, [f"profil {value} demandé explicitement"]

    effective_free = min(max(0.0, float(free_vram_mb)), float(total_vram_mb))
    if (
        total_vram_mb >= 24000
        and effective_free >= 22000
        and ram_available_mb >= 8192
    ):
        selected = 0
        reasons = ["VRAM totale et libre suffisantes pour un placement direct"]
    elif total_vram_mb >= 16000 and effective_free >= 12000:
        selected = 1
        reasons = ["VRAM adaptée au profil haute performance"]
    elif total_vram_mb >= 12000 and effective_free >= 9000:
        selected = 2
        reasons = ["VRAM adaptée au profil équilibré"]
    elif total_vram_mb >= 8000 and effective_free >= 6000:
        selected = 3
        reasons = ["VRAM limitée mais suffisante pour le streaming"]
    elif total_vram_mb >= 5500 and effective_free >= 4200:
        selected = 4
        reasons = ["profil recommandé pour 6 à 8 Go"]
    else:
        selected = 5
        reasons = ["VRAM ou RAM disponible insuffisante pour le profil 4"]
    if ram_available_mb > 0 and ram_available_mb < 4096:
        selected = max(selected, 5)
        reasons.append("RAM disponible sous 4 Go")
    if quantized:
        selected = max(0, selected - 1)
        reasons.append("checkpoint quantifié détecté")
    if not bf16_supported and selected == 0:
        selected = 1
        reasons.append("BF16 matériel indisponible")
    return get_profile(selected), reasons


def downgrade_profile(profile: MemoryProfile) -> MemoryProfile:
    return get_profile(min(5, profile.index + 1))
