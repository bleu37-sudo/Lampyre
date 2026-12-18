from contextlib import contextmanager, nullcontext
from dataclasses import asdict, dataclass
import importlib.util
import logging
import os
import re
import shutil
import subprocess
from typing import Any


logger = logging.getLogger("LampyreHardware")

LEGACY_GTX_TIERS = ("gtx_1660", "gtx_1070", "gtx_1070_ti")
MIB = 1024 ** 2
_GTX_1660_PATTERN = re.compile(r"\bgtx\s*1660\b", re.IGNORECASE)
_GTX_1070_PATTERN = re.compile(
    r"\bgtx\s*1070(?P<ti>\s*ti)?\b", re.IGNORECASE
)

# Variables réservées aux tests (scripts/check_models.py) : simulent une petite carte
# sur une grande. Elles reproduisent la mémoire et les chemins de code, pas la vitesse.
SIMULATE_VRAM_ENV = "LAMPYRE_SIMULATE_VRAM_MB"
SIMULATE_VRAM_IGNORE_ENV = "LAMPYRE_SIMULATE_VRAM_IGNORE_MB"
SIMULATE_GPU_NAME_ENV = "LAMPYRE_SIMULATE_GPU_NAME"
SIMULATE_CC_ENV = "LAMPYRE_SIMULATE_COMPUTE_CAPABILITY"


def simulated_vram_mb() -> float | None:
    raw = os.environ.get(SIMULATE_VRAM_ENV, "").strip()
    if not raw:
        return None
    try:
        value = float(raw)
    except ValueError:
        return None
    return value if value > 0 else None


def _simulated_ignored_mb() -> float:
    try:
        return max(0.0, float(os.environ.get(SIMULATE_VRAM_IGNORE_ENV, "0") or 0))
    except ValueError:
        return 0.0


def simulated_compute_capability() -> tuple[int, int] | None:
    raw = os.environ.get(SIMULATE_CC_ENV, "").strip()
    if not raw:
        return None
    try:
        major_text, _, minor_text = raw.partition(".")
        return int(major_text), int(minor_text or 0)
    except ValueError:
        return None


def apply_vram_simulation(total_mb: float, free_mb: float) -> tuple[float, float]:
    """Ramène (total, libre) à la VRAM simulée en conservant la mémoire déjà utilisée.

    LAMPYRE_SIMULATE_VRAM_IGNORE_MB retire de « l'utilisé » la VRAM des autres applications
    de la grande carte, absente d'une vraie petite carte.
    """
    simulated = simulated_vram_mb()
    if simulated is None or total_mb <= 0:
        return total_mb, free_mb
    used_mb = max(0.0, float(total_mb) - float(free_mb) - _simulated_ignored_mb())
    sim_total = min(float(simulated), float(total_mb))
    return round(sim_total, 1), round(max(0.0, sim_total - used_mb), 1)


def cuda_mem_get_info(torch_module: Any) -> tuple[int, int]:
    """`torch.cuda.mem_get_info()` (octets libres, octets totaux), simulation incluse."""
    free_bytes, total_bytes = torch_module.cuda.mem_get_info()
    if simulated_vram_mb() is None:
        return int(free_bytes), int(total_bytes)
    total_mb, free_mb = apply_vram_simulation(total_bytes / MIB, free_bytes / MIB)
    return int(free_mb * MIB), int(total_mb * MIB)


def allocator_fraction_for_cap(torch_module: Any, cap_mb: float, fraction: float) -> float:
    """Fraction à passer à `set_per_process_memory_fraction` (relative à la VRAM réelle)."""
    if simulated_vram_mb() is None:
        return fraction
    try:
        _, real_total = torch_module.cuda.mem_get_info()
    except Exception:
        return fraction
    real_total_mb = real_total / MIB
    if real_total_mb <= 0:
        return fraction
    return max(0.01, min(1.0, float(cap_mb) / real_total_mb))


@dataclass(frozen=True)
class LegacyGTXSpec:
    tier: str
    label: str
    architecture: str
    default_max_edit_side: int
    text_encoder_image_size: int
    vram_cap_ratio: float
    vram_cap_max_mb: float
    vae_resident_cuda: bool
    transformer_blocks_per_group: int
    transformer_blocks_min_free_mb: float
    prefetch_blocks: int
    pin_text_encoder: bool
    sdpa_mode: str
    allow_fp16_reduced_precision_reduction: bool
    enable_attention_slicing: bool
    supported_gpu_quantization: tuple[str, ...]
    nf4_compute_dtype: str
    sr_allow_fp16_baked_modulation: bool
    qwen_resident_vram_mb: float

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["supported_gpu_quantization"] = list(self.supported_gpu_quantization)
        return data


@dataclass(frozen=True)
class SmallVRAMTuning:
    active: bool
    profile: str
    enable_prompt_cache: bool
    pin_text_encoder: bool
    qwen_async_prefetch: bool
    qwen_resident_vram_mb: float
    transformer_pin_mode: str
    transformer_weight_format: str
    transformer_placement: str
    text_encoder_image_size: int
    resident_max_side: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


LEGACY_GTX_SPECS: dict[str, LegacyGTXSpec] = {
    "gtx_1660": LegacyGTXSpec(
        tier="gtx_1660",
        label="GTX 1660 (Turing 6 Go)",
        architecture="Turing",
        default_max_edit_side=896,
        text_encoder_image_size=512,
        vram_cap_ratio=0.86,
        vram_cap_max_mb=5350.0,
        vae_resident_cuda=False,
        transformer_blocks_per_group=1,
        transformer_blocks_min_free_mb=0.0,
        prefetch_blocks=1,
        pin_text_encoder=True,
        sdpa_mode="mem_efficient_fp16",
        allow_fp16_reduced_precision_reduction=True,
        enable_attention_slicing=False,
        supported_gpu_quantization=("bnb_nf4", "bnb_int8"),
        nf4_compute_dtype="float16",
        sr_allow_fp16_baked_modulation=True,
        qwen_resident_vram_mb=3200.0,
    ),
    "gtx_1070_ti": LegacyGTXSpec(
        tier="gtx_1070_ti",
        label="GTX 1070 Ti (Pascal 8 Go)",
        architecture="Pascal",
        default_max_edit_side=1024,
        text_encoder_image_size=512,
        vram_cap_ratio=0.92,
        vram_cap_max_mb=7200.0,
        vae_resident_cuda=False,
        transformer_blocks_per_group=1,
        transformer_blocks_min_free_mb=0.0,
        prefetch_blocks=1,
        pin_text_encoder=True,
        sdpa_mode="pascal_fp32_accumulate",
        allow_fp16_reduced_precision_reduction=False,
        enable_attention_slicing=True,
        supported_gpu_quantization=("bnb_nf4",),
        nf4_compute_dtype="float32",
        sr_allow_fp16_baked_modulation=True,
        qwen_resident_vram_mb=5200.0,
    ),
    "gtx_1070": LegacyGTXSpec(
        tier="gtx_1070",
        label="GTX 1070 (Pascal 8 Go)",
        architecture="Pascal",
        default_max_edit_side=1024,
        text_encoder_image_size=512,
        vram_cap_ratio=0.92,
        vram_cap_max_mb=7200.0,
        vae_resident_cuda=False,
        transformer_blocks_per_group=1,
        transformer_blocks_min_free_mb=0.0,
        prefetch_blocks=1,
        pin_text_encoder=True,
        sdpa_mode="pascal_fp32_accumulate",
        allow_fp16_reduced_precision_reduction=False,
        enable_attention_slicing=True,
        supported_gpu_quantization=("bnb_nf4",),
        nf4_compute_dtype="float32",
        sr_allow_fp16_baked_modulation=True,
        qwen_resident_vram_mb=4800.0,
    ),
}


def package_available(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        return False


def resolve_transformer_weight_format(
    requested: str,
    *,
    profile: str,
    bnb_available: bool | None = None,
    torchao_available: bool | None = None,
) -> str:
    value = str(requested or "auto").strip().lower()
    bnb = package_available("bitsandbytes") if bnb_available is None else bnb_available
    torchao = (
        package_available("torchao") if torchao_available is None else torchao_available
    )
    if value == "nf4":
        return "nf4" if bnb else "fp8_storage"
    if value == "int8_wo":
        return "int8_wo" if torchao else "fp8_storage"
    if value != "auto":
        return (
            value
            if value in ("native", "fp8_storage")
            else "fp8_storage"
        )
    if profile not in SMALL_VRAM_PROFILES:
        return "native"
    if profile == "24gb":
        return "native"
    # NF4 et FP8 donnent la même fidélité mesurée (SSIM 0,943 / 0,944 vs BF16) ; le NF4 se
    # recharge depuis son cache sans repasser par 15 Go de BF16 en RAM.
    if profile in ("8gb", "12gb", "16gb") and bnb:
        return "nf4"
    if profile == "16gb":
        return "fp8_storage"
    if torchao:
        return "int8_wo"
    return "fp8_storage"


def resolve_small_vram_tuning(
    settings: dict[str, Any] | None,
    *,
    device: str,
    profile: str,
    total_vram_mb: float = 0.0,
    legacy_spec: LegacyGTXSpec | None = None,
    bnb_available: bool | None = None,
    torchao_available: bool | None = None,
) -> SmallVRAMTuning | None:
    cfg = settings if isinstance(settings, dict) else {}
    if (
        device != "cuda"
        or profile not in SMALL_VRAM_PROFILES
        or float(total_vram_mb or 0.0) <= 0
        or float(total_vram_mb or 0.0) > PROFILE_24GB_MAX_MB
        or str(cfg.get("small_vram_optimizations", "auto")).strip().lower() == "off"
    ):
        return None

    weight_format = resolve_transformer_weight_format(
        str(cfg.get("transformer_weight_format", "auto")),
        profile=profile,
        bnb_available=bnb_available,
        torchao_available=torchao_available,
    )
    if profile == "6gb" and weight_format == "nf4":
        weight_format = "fp8_storage"
    pin_mode = str(cfg.get("transformer_pinning", "auto")).strip().lower()
    if pin_mode not in ("auto", "prepin", "partial", "off"):
        pin_mode = "auto"
    placement = str(cfg.get("transformer_placement", "auto")).strip().lower()
    if placement not in ("auto", "stream", "resident"):
        placement = "auto"
    if placement == "auto":
        placement = (
            "resident"
            if (weight_format == "nf4" and profile in ("8gb", "12gb", "16gb"))
            or profile in ("16gb", "24gb")
            else "stream"
        )
    # Hors 16/24 Go, seul le NF4 (4,2 Go) peut tenir en VRAM avec ses activations.
    if placement == "resident" and weight_format != "nf4" and profile not in ("16gb", "24gb"):
        placement = "stream"

    if legacy_spec is not None:
        text_encoder_image_size = int(legacy_spec.text_encoder_image_size)
        qwen_resident_vram_mb = float(legacy_spec.qwen_resident_vram_mb)
        pin_text_encoder = bool(legacy_spec.pin_text_encoder)
    else:
        text_encoder_image_size = 512 if profile == "6gb" else 768
        qwen_resident_vram_mb = {
            "6gb": 3000.0, "8gb": 5000.0, "12gb": 6000.0, "16gb": 8000.0,
        }.get(profile, 9000.0)
        pin_text_encoder = True

    return SmallVRAMTuning(
        active=True,
        profile=profile,
        enable_prompt_cache=True,
        pin_text_encoder=pin_text_encoder,
        qwen_async_prefetch=True,
        qwen_resident_vram_mb=qwen_resident_vram_mb,
        transformer_pin_mode=pin_mode,
        transformer_weight_format=weight_format,
        transformer_placement=placement,
        text_encoder_image_size=text_encoder_image_size,
    )


def resolve_transformer_pin_mode(
    requested: str,
    *,
    transformer_bytes: int,
    pin_budget_bytes: int,
) -> str:
    requested_mode = str(requested or "auto").strip().lower()
    if requested_mode == "off":
        return "on_the_fly"
    if requested_mode in ("prepin", "partial"):
        if requested_mode == "prepin" and transformer_bytes > pin_budget_bytes:
            return "partial" if pin_budget_bytes > 0 else "on_the_fly"
        return requested_mode if pin_budget_bytes > 0 else "on_the_fly"
    if transformer_bytes <= 0 or pin_budget_bytes <= 0:
        return "on_the_fly"
    return "prepin" if transformer_bytes <= pin_budget_bytes else "partial"


RESIDENT_ACTIVATION_BASE_MB = 800.0
RESIDENT_ACTIVATION_MB_PER_PIXEL = 0.0006
RESIDENT_FRAGMENTATION_MB = 1300.0
DIT_MB_PER_TOKEN = 0.04
NF4_TRANSFORMER_MB = 4150.0


def estimate_dit_activation_mb(
    width: int,
    height: int,
    reference_count: int = 1,
) -> float:
    """Pic de VRAM hors poids du transformer pour une retouche (NF4 résident, VAE tuilé 512 px).

    Ajusté sur deux mesures réelles : 768 px -> 1110 Mo, 1024 px -> 1359 Mo (marge de ~5 %).
    Chaque image de référence supplémentaire ajoute des tokens au DiT.
    """
    pixels = max(256, int(width)) * max(256, int(height))
    spatial_tokens = (max(16, int(width)) // 16) * (max(16, int(height)) // 16)
    extra_reference_tokens = spatial_tokens * max(0, int(reference_count) - 1)
    return round(
        RESIDENT_ACTIVATION_BASE_MB
        + pixels * RESIDENT_ACTIVATION_MB_PER_PIXEL
        + extra_reference_tokens * DIT_MB_PER_TOKEN,
        1,
    )


def max_resident_side(
    free_vram_mb: float,
    transformer_bytes: int,
    default_side: int,
    *,
    min_side: int = 640,
    reference_count: int = 1,
    margin_mb: float = RESIDENT_FRAGMENTATION_MB,
) -> int | None:
    """Plus grand côté de retouche (multiple de 64) compatible avec un transformer résident."""
    side = (int(default_side) // 64) * 64
    while side >= int(min_side):
        required = (
            transformer_bytes / MIB
            + estimate_dit_activation_mb(side, side, reference_count)
            + float(margin_mb)
        )
        if float(free_vram_mb) >= required:
            return side
        side -= 64
    return None


def cuda_float8_storage_supported(
    torch_module: Any,
    compute_dtype: Any,
) -> bool:
    if (
        not torch_module.cuda.is_available()
        or not hasattr(torch_module, "float8_e4m3fn")
    ):
        return False
    try:
        probe = torch_module.empty(16, device="cuda")
        probe = probe.to(torch_module.float8_e4m3fn).to(compute_dtype)
        if probe.device.type != "cuda" or probe.dtype != compute_dtype:
            return False
        del probe
        return True
    except (MemoryError, RuntimeError, TypeError, ValueError):
        return False


def resolve_transformer_placement(
    requested: str,
    *,
    weight_format: str,
    transformer_bytes: int,
    free_vram_mb: float,
    activation_mb: float,
    margin_mb: float = RESIDENT_FRAGMENTATION_MB,
) -> str:
    mode = str(requested or "auto").strip().lower()
    if mode == "stream" or weight_format not in ("nf4", "fp8_storage", "native"):
        return "stream"
    required = transformer_bytes / MIB + float(activation_mb) + float(margin_mb)
    if mode == "resident" and float(free_vram_mb) >= required:
        return "resident"
    if mode == "auto" and float(free_vram_mb) >= required:
        return "resident"
    return "stream"


def vram_before_transformer_mb(
    free_vram_mb: float,
    transformer_bytes: int,
    *,
    already_resident: bool,
) -> float:
    if not already_resident:
        return float(free_vram_mb)
    return float(free_vram_mb) + max(0, int(transformer_bytes)) / MIB


def resolve_vram_fraction(
    total_mb: float,
    free_mb: float,
    reserved_mb: float,
    *,
    ratio: float,
    max_mb: float | None,
    frac_cap: float,
    floor: float = 0.35,
    headroom_mb: float = 768.0,
) -> tuple[float, float]:
    """Calcule le plafond de l'allocateur CUDA : (cap_mb, fraction).

    La VRAM libre ne contient pas ce que ce processus détient déjà (poids NF4
    résidents, cache de l'allocateur). Le budget est donc libre + réservé, et le
    plafond ne descend jamais sous le réservé + une marge de travail : sinon
    toute nouvelle allocation échoue alors que le GPU a encore de la VRAM libre.
    """
    total = max(1.0, float(total_mb))
    reserved = max(0.0, float(reserved_mb))
    budget = max(0.0, float(free_mb)) + reserved
    cap_mb = budget * float(ratio)
    if max_mb is not None:
        cap_mb = min(cap_mb, float(max_mb))
    cap_mb = max(cap_mb, reserved + float(headroom_mb))
    cap_mb = min(cap_mb, total * float(frac_cap))
    fraction = max(float(floor), min(float(frac_cap), cap_mb / total))
    return round(cap_mb, 1), fraction


def cuda_memory_snapshot(torch_module: Any) -> dict[str, float]:
    """Instantané mémoire du GPU 0 en Mo (vide si CUDA indisponible)."""
    if not torch_module.cuda.is_available():
        return {}
    snapshot: dict[str, float] = {}
    try:
        free_bytes, total_bytes = cuda_mem_get_info(torch_module)
        snapshot["total_mb"] = round(total_bytes / MIB, 1)
        snapshot["free_mb"] = round(free_bytes / MIB, 1)
        snapshot["allocated_mb"] = round(torch_module.cuda.memory_allocated(0) / MIB, 1)
        snapshot["reserved_mb"] = round(torch_module.cuda.memory_reserved(0) / MIB, 1)
        snapshot["peak_mb"] = round(torch_module.cuda.max_memory_allocated(0) / MIB, 1)
    except Exception as exc:
        logger.debug("Instantané mémoire CUDA incomplet: %s", exc)
    return snapshot


_SIZE_PATTERN = r"([\d.]+)\s*(kib|mib|gib|bytes?)"
_UNIT_TO_MB = {
    "kib": 1 / 1024,
    "mib": 1.0,
    "gib": 1024.0,
    "byte": 1 / MIB,
    "bytes": 1 / MIB,
}
_OOM_FIELD_PATTERNS = {
    "request_mb": re.compile(r"tried to allocate\s+" + _SIZE_PATTERN, re.IGNORECASE),
    "total_mb": re.compile(r"total capacity of\s+" + _SIZE_PATTERN, re.IGNORECASE),
    "free_mb": re.compile(r"of which\s+" + _SIZE_PATTERN + r"\s+is free", re.IGNORECASE),
    "allowed_mb": re.compile(_SIZE_PATTERN + r"\s+allowed", re.IGNORECASE),
    "allocated_mb": re.compile(
        r"of the allocated memory\s+" + _SIZE_PATTERN + r"\s+is allocated", re.IGNORECASE
    ),
    "reserved_unused_mb": re.compile(
        _SIZE_PATTERN + r"\s+is reserved by pytorch but unallocated",
        re.IGNORECASE,
    ),
}


def parse_oom_state(message: str) -> dict[str, float]:
    """Extrait du message PyTorch l'état mémoire AU MOMENT de l'échec (en Mo).

    C'est la seule source fiable : une mesure prise après coup reflète un état où les
    tenseurs de l'opération échouée sont déjà libérés (voire le modèle restauré).
    """
    state: dict[str, float] = {}
    for key, pattern in _OOM_FIELD_PATTERNS.items():
        match = pattern.search(message or "")
        if match is None:
            continue
        try:
            state[key] = float(match.group(1)) * _UNIT_TO_MB[match.group(2).lower()]
        except (ValueError, KeyError):
            continue
    return state


def parse_oom_request_mb(message: str) -> float | None:
    return parse_oom_state(message).get("request_mb")


def parse_oom_allowed_mb(message: str) -> float | None:
    return parse_oom_state(message).get("allowed_mb")


def is_cap_induced_oom(message: str, snapshot: dict[str, float]) -> bool:
    """Vrai si l'allocation échoue à cause du plafond PyTorch et non de la VRAM physique."""
    state = parse_oom_state(message)
    request_mb = state.get("request_mb")
    allowed_mb = state.get("allowed_mb")
    if request_mb is None or allowed_mb is None:
        return False
    free_values = [
        value for value in (state.get("free_mb"), snapshot.get("free_mb")) if value is not None
    ]
    if not free_values:
        return False
    held_mb = state.get("allocated_mb", snapshot.get("allocated_mb", 0.0)) + state.get(
        "reserved_unused_mb", 0.0
    )
    return min(free_values) >= request_mb and held_mb + request_mb > allowed_mb


LARGE_SINGLE_ALLOCATION_MB = 1500.0


def diagnose_oom(
    message: str,
    snapshot: dict[str, float],
    cap_mb: float | None,
) -> list[str]:
    """Explique la cause probable d'un OOM CUDA (état à l'échec issu du message PyTorch)."""
    hints: list[str] = []
    state = parse_oom_state(message)
    request_mb = state.get("request_mb")
    allowed_mb = state.get("allowed_mb")
    free_values = [
        value for value in (state.get("free_mb"), snapshot.get("free_mb")) if value is not None
    ]
    free_mb = min(free_values) if free_values else None
    allocated_mb = state.get("allocated_mb", snapshot.get("allocated_mb", 0.0))
    reserved_unused_mb = state.get(
        "reserved_unused_mb",
        max(0.0, snapshot.get("reserved_mb", 0.0) - snapshot.get("allocated_mb", 0.0)),
    )
    if is_cap_induced_oom(message, snapshot):
        hints.append(
            f"Plafond de l'allocateur atteint ({allowed_mb:.0f} Mo autorisés, "
            f"{allocated_mb + reserved_unused_mb:.0f} Mo déjà occupés) alors que "
            f"{free_mb:.0f} Mo restent libres sur le GPU : le plafond est mal "
            f"dimensionné, pas la VRAM."
        )
    elif request_mb is not None and free_mb is not None and request_mb > free_mb:
        hints.append(
            f"VRAM physique insuffisante : {request_mb:.0f} Mo demandés pour "
            f"{free_mb:.0f} Mo libres. Réduisez la taille max de retouche, passez au "
            f"format FP8 ou fermez les applications qui utilisent le GPU."
        )
    if request_mb is not None and request_mb >= LARGE_SINGLE_ALLOCATION_MB:
        hints.append(
            f"Une seule allocation de {request_mb:.0f} Mo est demandée (décodage VAE ou "
            f"attention sur une image/tuile trop grande) : réduisez la taille de tuile ou "
            f"de retouche, ce n'est pas un problème de cumul mémoire."
        )
    if reserved_unused_mb > max(512.0, 0.15 * (allocated_mb + reserved_unused_mb)):
        hints.append(
            f"Fragmentation probable : {reserved_unused_mb:.0f} Mo réservés "
            f"mais inutilisés (expandable_segments n'est pas pris en charge sous Windows)."
        )
    if cap_mb is not None and allocated_mb > cap_mb:
        hints.append(
            f"Mémoire allouée ({allocated_mb:.0f} Mo) supérieure au plafond configuré "
            f"({cap_mb:.0f} Mo)."
        )
    if not hints:
        hints.append("Cause non déterminée : consultez les mesures VRAM ci-dessus.")
    return hints


# Pic mesuré du décodage VAE (AutoencoderKL FLUX.1 de l'agrandisseur) : 1024 px -> 3843 Mo en FP32,
# 2443 Mo en BF16/FP16, avec ~15 % de marge. Proportionnel au nombre de pixels.
VAE_DECODE_MB_PER_PIXEL = {4: 0.0044, 2: 0.0028}
SR_WORKING_SET_MB = 2500.0


def pick_vae_tile_side(
    budget_mb: float,
    bytes_per_element: int,
    *,
    max_side: int = 1024,
    min_side: int = 512,
    step: int = 64,
) -> int:
    """Plus grande tuile de décodage VAE (multiple de 64) dont le pic tient dans le budget."""
    coefficient = VAE_DECODE_MB_PER_PIXEL.get(int(bytes_per_element), VAE_DECODE_MB_PER_PIXEL[4])
    side = (int(max_side) // step) * step
    while side > int(min_side):
        if side * side * coefficient <= float(budget_mb):
            return side
        side -= step
    return int(min_side)


def lower_vae_tile_size(vae: Any, side: int) -> int | None:
    """Abaisse la tuile de décodage du VAE ; renvoie l'ancienne taille, ou None si inchangé.

    diffusers ne tuile que si le latent dépasse `sample_size / 8` : jusqu'à 1024 px,
    `enable_tiling()` seul est sans effet et le décodage se fait d'un bloc.
    """
    sample_min = getattr(vae, "tile_sample_min_size", None)
    latent_min = getattr(vae, "tile_latent_min_size", None)
    if not sample_min or not latent_min or int(sample_min) <= int(side):
        return None
    ratio = max(1, int(sample_min) // int(latent_min))
    vae.tile_sample_min_size = int(side)
    vae.tile_latent_min_size = max(1, int(side) // ratio)
    return int(sample_min)


def detect_legacy_gtx_tier(
    gpu_name: str,
    compute_capability: str = "",
    total_vram_mb: float = 0.0,
) -> str | None:
    name = str(gpu_name or "").strip()
    cc = str(compute_capability or "").strip()
    if not name:
        return None
    if _GTX_1660_PATTERN.search(name):
        if cc and cc != "7.5":
            return None
        if total_vram_mb > 0 and total_vram_mb > 6700.0:
            return None
        return "gtx_1660"
    match_1070 = _GTX_1070_PATTERN.search(name)
    if match_1070:
        if cc and cc != "6.1":
            return None
        if total_vram_mb > 0 and total_vram_mb > 8700.0:
            return None
        return "gtx_1070_ti" if match_1070.group("ti") else "gtx_1070"
    return None


def resolve_legacy_gtx_spec(
    settings: dict[str, Any] | None,
    *,
    device: str,
    gpu_name: str,
    compute_capability: str = "",
    total_vram_mb: float = 0.0,
) -> LegacyGTXSpec | None:
    if device != "cuda":
        return None
    cfg = settings if isinstance(settings, dict) else {}
    mode = str(cfg.get("legacy_gtx_optimizations") or "auto").strip().lower()
    if mode == "off":
        return None
    tier = detect_legacy_gtx_tier(gpu_name, compute_capability, total_vram_mb)
    if tier is None:
        return None
    return LEGACY_GTX_SPECS[tier]


@contextmanager
def legacy_cuda_math_context(
    torch_module: Any,
    legacy_spec: LegacyGTXSpec | None,
):
    if legacy_spec is None:
        yield
        return

    matmul_backend = getattr(
        getattr(getattr(torch_module, "backends", None), "cuda", None),
        "matmul",
        None,
    )
    prev_fp16_reduction = None
    has_fp16_reduction = (
        matmul_backend is not None
        and hasattr(matmul_backend, "allow_fp16_reduced_precision_reduction")
    )
    if has_fp16_reduction:
        try:
            prev_fp16_reduction = bool(
                matmul_backend.allow_fp16_reduced_precision_reduction
            )
            matmul_backend.allow_fp16_reduced_precision_reduction = bool(
                legacy_spec.allow_fp16_reduced_precision_reduction
            )
        except Exception as exc:
            logger.debug("Configuration FP16 matmul ignorée: %s", exc)
            prev_fp16_reduction = None

    sdpa_ctx = nullcontext()
    attention_mod = getattr(
        getattr(torch_module, "nn", None), "attention", None
    )
    sdpa_kernel = getattr(attention_mod, "sdpa_kernel", None)
    sdp_backend = getattr(attention_mod, "SDPBackend", None)
    if callable(sdpa_kernel) and sdp_backend is not None:
        try:
            if legacy_spec.sdpa_mode == "mem_efficient_fp16":
                backends = [
                    sdp_backend.EFFICIENT_ATTENTION,
                    sdp_backend.MATH,
                ]
            else:
                backends = [sdp_backend.MATH]
            sdpa_ctx = sdpa_kernel(backends)
        except Exception as exc:
            logger.debug("Contexte SDPA dédié ignoré: %s", exc)
            sdpa_ctx = nullcontext()

    functional_mod = getattr(
        getattr(torch_module, "nn", None), "functional", None
    )
    orig_sdpa = getattr(functional_mod, "scaled_dot_product_attention", None)
    if callable(orig_sdpa) and functional_mod is not None:
        chunk_size = 256
        always_chunk = bool(legacy_spec.enable_attention_slicing)
        float32_dtype = getattr(torch_module, "float32", None)

        def _chunked_sdpa(
            query,
            key,
            value,
            attn_mask=None,
            dropout_p=0.0,
            is_causal=False,
            scale=None,
            **kwargs,
        ):
            needs_chunk = always_chunk or (
                getattr(query, "dtype", None) == float32_dtype
                or (getattr(query, "ndim", 0) >= 1 and query.size(-1) > 256)
            )
            if (
                not needs_chunk
                or is_causal
                or dropout_p != 0.0
                or getattr(query, "ndim", 0) < 3
                or query.size(-2) <= chunk_size
            ):
                return orig_sdpa(
                    query,
                    key,
                    value,
                    attn_mask=attn_mask,
                    dropout_p=dropout_p,
                    is_causal=is_causal,
                    scale=scale,
                    **kwargs,
                )
            q_len = query.size(-2)
            outputs = []
            for start in range(0, q_len, chunk_size):
                end = min(start + chunk_size, q_len)
                q_slice = query[..., start:end, :]
                mask_slice = attn_mask
                if (
                    attn_mask is not None
                    and getattr(attn_mask, "ndim", 0) >= 2
                    and attn_mask.size(-2) == q_len
                ):
                    mask_slice = attn_mask[..., start:end, :]
                outputs.append(
                    orig_sdpa(
                        q_slice,
                        key,
                        value,
                        attn_mask=mask_slice,
                        dropout_p=dropout_p,
                        is_causal=False,
                        scale=scale,
                        **kwargs,
                    )
                )
            return torch_module.cat(outputs, dim=-2)

        functional_mod.scaled_dot_product_attention = _chunked_sdpa

    try:
        with sdpa_ctx:
            yield
    finally:
        if callable(orig_sdpa) and functional_mod is not None:
            functional_mod.scaled_dot_product_attention = orig_sdpa
        if has_fp16_reduction and prev_fp16_reduction is not None:
            try:
                matmul_backend.allow_fp16_reduced_precision_reduction = (
                    prev_fp16_reduction
                )
            except Exception:
                pass


def has_nvidia_hardware() -> tuple[bool, str]:
    smi = shutil.which("nvidia-smi")
    if smi:
        try:
            output = subprocess.check_output(
                [smi, "--query-gpu=name", "--format=csv,noheader"],
                stderr=subprocess.DEVNULL,
                text=True,
                timeout=4,
            ).strip()
            if output:
                return True, output.splitlines()[0].strip()
        except (OSError, subprocess.SubprocessError) as exc:
            logger.debug("nvidia-smi indisponible: %s", exc)
    if os.name == "nt":
        try:
            output = subprocess.check_output(
                [
                    "powershell",
                    "-NoProfile",
                    "-Command",
                    "(Get-CimInstance Win32_VideoController | "
                    "Where-Object { $_.Name -match 'NVIDIA' } | "
                    "Select-Object -First 1 -ExpandProperty Name)",
                ],
                stderr=subprocess.DEVNULL,
                text=True,
                timeout=5,
            ).strip()
            if output:
                return True, output
        except (OSError, subprocess.SubprocessError) as exc:
            logger.debug("Détection NVIDIA PowerShell indisponible: %s", exc)
    return False, ""


def query_pcie_link() -> dict[str, int] | None:
    smi = shutil.which("nvidia-smi")
    if not smi:
        return None
    try:
        output = subprocess.check_output(
            [
                smi,
                "--query-gpu=pcie.link.gen.current,pcie.link.width.current,"
                "pcie.link.gen.max,pcie.link.width.max",
                "--format=csv,noheader,nounits",
            ],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=4,
        ).strip()
    except (OSError, subprocess.SubprocessError) as exc:
        logger.debug("Lien PCIe NVIDIA indisponible: %s", exc)
        return None
    values = [value.strip() for value in output.splitlines()[0].split(",")]
    if len(values) != 4:
        return None
    try:
        current_gen, current_width, max_gen, max_width = map(int, values)
    except ValueError:
        return None
    return {
        "current_gen": current_gen,
        "current_width": current_width,
        "max_gen": max_gen,
        "max_width": max_width,
    }


def resolve_gpu_name(torch_module: Any) -> str:
    if torch_module.cuda.is_available():
        simulated_name = os.environ.get(SIMULATE_GPU_NAME_ENV, "").strip()
        if simulated_name:
            return simulated_name
        try:
            return torch_module.cuda.get_device_name(0)
        except Exception as exc:
            logger.warning("Nom du GPU CUDA indisponible: %s", exc)
            return "GPU NVIDIA (CUDA)"
    found, name = has_nvidia_hardware()
    return f"{name} (CUDA non actif)" if found else "Processeur (CPU)"


def cuda_arch_info(torch_module: Any) -> dict[str, Any]:
    info = {
        "cuda_version": torch_module.version.cuda or "",
        "compute_capability": "",
        "blackwell": False,
        "bf16_supported": False,
        "architecture": "inconnue",
        "supported": False,
    }
    if not torch_module.cuda.is_available():
        return info
    try:
        major, minor = torch_module.cuda.get_device_capability(0)
        simulated_cc = simulated_compute_capability()
        if simulated_cc is not None:
            major, minor = simulated_cc
        info["compute_capability"] = f"{major}.{minor}"
        info["blackwell"] = major >= 12
        info["supported"] = major >= 5
        if major >= 10:
            info["architecture"] = "Blackwell"
        elif major == 9:
            info["architecture"] = "Hopper"
        elif major == 8 and minor >= 9:
            info["architecture"] = "Ada Lovelace"
        elif major == 8:
            info["architecture"] = "Ampere"
        elif major == 7 and minor >= 5:
            info["architecture"] = "Turing"
        elif major == 7:
            info["architecture"] = "Volta"
        elif major == 6:
            info["architecture"] = "Pascal"
        elif major == 5:
            info["architecture"] = "Maxwell"
        if hasattr(torch_module.cuda, "is_bf16_supported"):
            info["bf16_supported"] = bool(
                torch_module.cuda.is_bf16_supported()
            ) and (simulated_cc is None or major >= 8)
    except Exception as exc:
        logger.warning("Architecture CUDA indisponible: %s", exc)
    return info


def validate_cuda_runtime(torch_module: Any) -> tuple[bool, str]:
    if not torch_module.cuda.is_available():
        return True, ""
    try:
        major, minor = torch_module.cuda.get_device_capability(0)
    except Exception as exc:
        return False, f"Impossible de déterminer la capacité CUDA de la carte: {exc}"
    cuda_version = torch_module.version.cuda or ""
    if major >= 10 and not cuda_version.startswith("12.8"):
        return (
            False,
            "PyTorch/CUDA incompatible avec cette carte Blackwell "
            f"(SM {major}.{minor}, PyTorch CUDA {cuda_version or 'inconnu'}). "
            "Redémarrez Lampyre pour réinstaller PyTorch CUDA 12.8.",
        )
    if major < 5:
        return False, f"La capacité CUDA SM {major}.{minor} est trop ancienne."
    try:
        probe = torch_module.ones(1, device="cuda") + 1
        if probe.item() != 2:
            raise RuntimeError("résultat CUDA inattendu")
    except Exception as exc:
        return (
            False,
            f"PyTorch reconnaît le GPU mais aucun noyau CUDA ne peut être exécuté "
            f"sur SM {major}.{minor}: {exc}",
        )
    return True, ""


def query_vram_mb(torch_module: Any, device: str) -> tuple[float, float]:
    if device != "cuda" or not torch_module.cuda.is_available():
        return 0.0, 0.0
    try:
        if hasattr(torch_module.cuda, "mem_get_info"):
            free_bytes, total_bytes = cuda_mem_get_info(torch_module)
            return (
                round(total_bytes / (1024 ** 2), 1),
                round(free_bytes / (1024 ** 2), 1),
            )
        properties = torch_module.cuda.get_device_properties(0)
        total = round(properties.total_memory / (1024 ** 2), 1)
        allocated = round(
            torch_module.cuda.memory_allocated(0) / (1024 ** 2), 1
        )
        return total, max(0.0, round(total - allocated, 1))
    except Exception as exc:
        logger.warning("Mesure VRAM indisponible: %s", exc)
        return 0.0, 0.0


VRAM_PROFILES = ("6gb", "8gb", "12gb", "16gb", "24gb", "high")
SMALL_VRAM_PROFILES = ("6gb", "8gb", "12gb", "16gb", "24gb")
PROFILE_12GB_MAX_MB = 12800.0
# 16 Go : le transformer BF16 (15,1 Go) ne tient pas, le FP8 stockage (7,6 Go) si.
PROFILE_16GB_MAX_MB = 20500.0
# 24 Go : le pipeline BF16 complet culmine à ~25 Go ; seul le transformer BF16 reste résident.
PROFILE_24GB_MAX_MB = 28000.0


def resolve_profile(
    settings: dict[str, Any], device: str, total_vram_mb: float
) -> str:
    requested = str(settings.get("vram_profile") or "auto").strip().lower()
    if requested in VRAM_PROFILES:
        return requested
    if device != "cuda" or total_vram_mb <= 0:
        return "6gb"
    if total_vram_mb <= 6600:
        return "6gb"
    if total_vram_mb <= 9200:
        return "8gb"
    if total_vram_mb <= PROFILE_12GB_MAX_MB:
        return "12gb"
    if total_vram_mb <= PROFILE_16GB_MAX_MB:
        return "16gb"
    if total_vram_mb <= PROFILE_24GB_MAX_MB:
        return "24gb"
    return "high"


def resolve_max_edit_side(
    settings: dict[str, Any],
    profile: str,
    legacy_spec: LegacyGTXSpec | None = None,
) -> int:
    try:
        requested = int(settings.get("max_edit_side") or 0)
    except (TypeError, ValueError):
        requested = 0
    if requested >= 256:
        return max(256, (requested // 16) * 16)
    if legacy_spec is not None:
        return int(legacy_spec.default_max_edit_side)
    return 768 if profile in ("6gb", "8gb") else 1024


def select_cuda_dtype(torch_module: Any, device: str, profile: str):
    """BF16 sur Ampere et plus récent (SM ≥ 8), FP16 avant, quel que soit le
    profil : FIBO est entraîné en BF16 et le FP16 n'apporte ni VRAM ni vitesse
    sur ces architectures, seulement un risque de débordement (image noire)."""
    del profile
    if device != "cuda":
        return torch_module.float32
    try:
        major, _ = torch_module.cuda.get_device_capability(0)
        simulated_cc = simulated_compute_capability()
        if simulated_cc is not None:
            major = simulated_cc[0]
        if (
            major >= 8
            and hasattr(torch_module.cuda, "is_bf16_supported")
            and torch_module.cuda.is_bf16_supported()
        ):
            return torch_module.bfloat16
    except Exception as exc:
        logger.warning("Choix du dtype CUDA impossible: %s", exc)
    return torch_module.float16
