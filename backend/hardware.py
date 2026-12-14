from contextlib import contextmanager, nullcontext
from dataclasses import asdict, dataclass
import logging
import os
import re
import shutil
import subprocess
from typing import Any


logger = logging.getLogger("LampyreHardware")

LEGACY_GTX_TIERS = ("gtx_1660", "gtx_1070_ti")
_GTX_1660_PATTERN = re.compile(r"\bgtx\s*1660\b", re.IGNORECASE)
_GTX_1070_TI_PATTERN = re.compile(r"\bgtx\s*1070\s*ti\b", re.IGNORECASE)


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
}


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
    if _GTX_1070_TI_PATTERN.search(name):
        if cc and cc != "6.1":
            return None
        if total_vram_mb > 0 and total_vram_mb > 8700.0:
            return None
        return "gtx_1070_ti"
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


def resolve_gpu_name(torch_module: Any) -> str:
    if torch_module.cuda.is_available():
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
            )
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
            free_bytes, total_bytes = torch_module.cuda.mem_get_info()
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


def resolve_profile(
    settings: dict[str, Any], device: str, total_vram_mb: float
) -> str:
    requested = str(settings.get("vram_profile") or "auto").strip().lower()
    if requested in ("6gb", "8gb", "high"):
        return requested
    if device != "cuda" or total_vram_mb <= 0:
        return "6gb"
    if total_vram_mb <= 6600:
        return "6gb"
    if total_vram_mb <= 9200:
        return "8gb"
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
    if device != "cuda":
        return torch_module.float32
    if profile == "6gb":
        return torch_module.float16
    try:
        major, _ = torch_module.cuda.get_device_capability(0)
        if (
            major >= 8
            and hasattr(torch_module.cuda, "is_bf16_supported")
            and torch_module.cuda.is_bf16_supported()
        ):
            return torch_module.bfloat16
    except Exception as exc:
        logger.warning("Choix du dtype CUDA impossible: %s", exc)
    return torch_module.float16
