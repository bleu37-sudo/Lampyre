import logging
import os
import shutil
import subprocess
from typing import Any


logger = logging.getLogger("LampyreHardware")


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


def resolve_max_edit_side(settings: dict[str, Any], profile: str) -> int:
    try:
        requested = int(settings.get("max_edit_side") or 0)
    except (TypeError, ValueError):
        requested = 0
    if requested >= 256:
        return max(256, (requested // 16) * 16)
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
