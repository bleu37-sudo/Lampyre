from collections import OrderedDict
from contextlib import contextmanager
import hashlib
import os
import json
import inspect
import logging
import gc
import shutil
import time
import threading
from dataclasses import replace
from functools import wraps
from typing import Any
import numpy as np
import torch
from PIL import Image
from huggingface_hub import HfApi, login, snapshot_download, get_token
import diffusers
from diffusers import DiffusionPipeline
from backend.config import (
    DATA_DIR,
    DEFAULT_SETTINGS,
    HQ_OVERLAP_CHOICES,
    load_config,
    normalize_settings,
    resolve_edit_mode,
    save_config,
)
from backend import (
    assistant, change_mask, cropping, editing, hardware, model_variants, offload, tiling,
    tiling_edit, tiling_selective, upscaling,
)
from backend.low_vram.exceptions import ResolutionPolicyRequiredError
from backend.low_vram.resolution import (
    aligned_resize_dimensions_by_side,
    build_resolution_estimate,
    resolve_resolution_policy,
)
from backend.low_vram.manager import LowVRAMManager
from backend.low_vram.dtypes import select_load_dtype
from backend.low_vram.pinning import resolve_pinning_budget
from backend.low_vram.profiler import query_system_ram_mb
from backend.low_vram.quantization import (
    build_bnb_quantization_config,
    build_torchao_quantization_config,
    resolve_gpu_quantization_mode,
    resolve_nf4_compute_dtype,
    set_bnb_compute_dtype,
)
try:
    from diffusers.hooks import apply_group_offloading
except Exception:
    apply_group_offloading = None

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("LampyreEngine")

# transformers >= 5.27 active par défaut les noyaux du Hub (liger-kernels) ; sans Triton
# (Windows), tout modèle chargé directement sur CUDA (Molmo2, text encoder NF4) échoue.
if not hardware.package_available("triton"):
    os.environ.setdefault("USE_HUB_KERNELS", "NO")

MODEL_ID = "briaai/Fibo-2.0-edit-turbo"
PIXEL_ALIGNMENT = 16
MIN_MODEL_SIDE = 512
HQ_RETRY_STEP = 128
PROMPT_CONTEXT_MAX_SIDE = 768
VRAM_6GB_FALLBACK_MB = 4200
VRAM_8GB_FALLBACK_MB = 5600
QWEN_RESIDENCY_HEADROOM_MB = 1500.0
QWEN_OOM_REDUCTION_STEP_MB = 512.0
QWEN_OOM_MAX_RETRIES = 4
# RAM laissée au système quand le transformer FIBO est temporairement déplacé en RAM.
ASSISTANT_RAM_MARGIN_MB = 3072.0

EXPECTED_MODEL_INDEX = {
    "_class_name": "BriaFibo2Pipeline",
    "_diffusers_version": "0.41.0.dev0",
    "processor": ["transformers", "Qwen3VLProcessor"],
    "scheduler": ["diffusers", "FlowMatchEulerDiscreteScheduler"],
    "text_encoder": ["transformers", "Qwen3VLForConditionalGeneration"],
    "transformer": ["diffusers", "BriaFibo2Transformer2DModel"],
    "vae": ["diffusers", "AutoencoderKLFlux2"],
}

MODELS_DIR = os.path.join(DATA_DIR, "models", "Fibo-2.0-edit-turbo")
MODELS_ROOT = os.path.dirname(MODELS_DIR)
MOLMO_OFFLOAD_DIR = os.path.join(DATA_DIR, "offload", "molmo")

def serialized_operation(method):
    @wraps(method)
    def wrapper(self, *args, **kwargs):
        with self._operation_lock:
            return method(self, *args, **kwargs)

    return wrapper


def has_nvidia_hardware() -> tuple[bool, str]:
    return hardware.has_nvidia_hardware()


def transformers_module():
    import transformers

    return transformers


class FiboTurboEngine:
    def __init__(self, log_callback=None):
        self.log_callback = log_callback
        self.pipe = None
        self.sr_pipe = None
        self.sr_low_vram_manager = None
        self.sr_offload_mode = "none"
        self._loaded_sr_low_vram_signature = None
        self.molmo_model = None
        self.molmo_processor = None
        self.molmo_model_id = None
        self._custom_hooks = []
        self.low_vram_manager = None
        self._loaded_low_vram_signature = None
        self._active_legacy_spec = None
        self._small_vram_tuning = None
        self._vram_cap_mb = None
        self._vram_fraction = None
        self._transformer_weight_format_applied = "native"
        self._transformer_pin_mode_applied = "on_the_fly"
        self._transformer_placement_applied = "stream"
        self._gpu_quantization_applied = "none"
        self._active_model_dir = MODELS_DIR
        self._model_variant_applied = "official"
        self._nf4_cache_state = "inactif"
        self._prompt_embeds_cache: OrderedDict[tuple, Any] = OrderedDict()
        # Qwen3-VL chargé seul avant FIBO (assistant prompt), repris ensuite par le pipeline.
        self._prompt_encoder: dict | None = None
        self._edit_instruction_cache: OrderedDict[str, str] = OrderedDict()
        self.last_prompt_encoder_load_ms = None
        self.last_assistant_timings_ms = None
        self._qwen_residency_reduction_mb = 0.0
        self._operation_lock = threading.RLock()
        self.loaded_dtype = None
        self.offload_mode = "none"
        self.last_inference_ms = None
        self.last_phase_timings_ms = None
        self.last_model_load_ms = None
        self.last_model_load_phase_timings_ms = None
        self.last_peak_vram_mb = None
        self.last_edit_region = None
        self.last_hq_stats = None
        self.last_vhr_global_image = None
        self._last_vae_tiling_decision = None
        self._tile_progress_callback = None
        self._vhr_mask_selection_callback = None
        self._cancel_event = threading.Event()
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.gpu_name = self._resolve_gpu_name()
        self.total_vram_mb, self.free_vram_mb = self._query_vram_mb()

    def emit_log(self, msg: str):
        logger.info(msg)
        if self.log_callback:
            try:
                self.log_callback(msg)
            except Exception:
                logger.exception("Le callback de journalisation a échoué")

    def set_tile_progress_callback(self, callback):
        self._tile_progress_callback = callback

    def emit_tile_progress(self, event: dict[str, Any]):
        if self._tile_progress_callback is None:
            return
        try:
            self._tile_progress_callback(event)
        except Exception:
            logger.exception("Le callback de progression des tuiles a échoué")

    def set_vhr_mask_selection_callback(self, callback):
        self._vhr_mask_selection_callback = callback

    def request_vhr_mask_selection(self, proposals: list[dict[str, Any]]) -> int:
        if self._vhr_mask_selection_callback is None:
            return change_mask.recommended_proposal_index(proposals)
        selected = self._vhr_mask_selection_callback(proposals)
        if not isinstance(selected, int) or not 0 <= selected < len(proposals):
            raise RuntimeError("Sélection de masque VHR invalide.")
        return selected

    def _resolve_gpu_name(self) -> str:
        return hardware.resolve_gpu_name(torch)

    def _get_cuda_arch_info(self) -> dict:
        return hardware.cuda_arch_info(torch)

    def _validate_cuda_runtime(self) -> tuple[bool, str]:
        return hardware.validate_cuda_runtime(torch)

    def _query_vram_mb(self) -> tuple[float, float]:
        return hardware.query_vram_mb(torch, self.device)

    def _resolve_legacy_gtx_spec(
        self,
        settings: dict | None = None,
        total_vram_mb: float | None = None,
    ):
        cfg = normalize_settings(settings) if settings is not None else {}
        cuda_arch = self._get_cuda_arch_info()
        vram = self.total_vram_mb if total_vram_mb is None else float(total_vram_mb)
        return hardware.resolve_legacy_gtx_spec(
            cfg,
            device=self.device,
            gpu_name=self.gpu_name,
            compute_capability=str(cuda_arch.get("compute_capability") or ""),
            total_vram_mb=vram,
        )

    def _resolve_text_encoder_image_size(
        self, target_side: int, upper_bound: int = 768
    ) -> int:
        cap = int(upper_bound)
        tuning = getattr(self, "_small_vram_tuning", None)
        if tuning is not None:
            cap = min(cap, int(tuning.text_encoder_image_size))
        else:
            legacy_spec = getattr(self, "_active_legacy_spec", None)
            if legacy_spec is not None:
                cap = min(cap, int(legacy_spec.text_encoder_image_size))
        return min(cap, max(256, int(target_side)))

    def _resolve_small_vram_tuning(
        self,
        settings: dict,
        profile: str,
        total_vram_mb: float,
        legacy_spec=None,
    ):
        return hardware.resolve_small_vram_tuning(
            settings,
            device=self.device,
            profile=profile,
            total_vram_mb=total_vram_mb,
            legacy_spec=legacy_spec,
            bnb_available=hardware.package_available("bitsandbytes"),
            torchao_available=hardware.package_available("torchao"),
        )

    def get_vram_and_model_info(self, settings: dict | None = None) -> dict:
        settings = normalize_settings(settings)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.gpu_name = self._resolve_gpu_name()
        total_now, free_now = 0.0, 0.0
        allocated_mb = 0.0
        reserved_mb = 0.0
        if self.device == "cuda" and torch.cuda.is_available():
            try:
                if hasattr(torch.cuda, "mem_get_info"):
                    free_b, total_b = hardware.cuda_mem_get_info(torch)
                    total_now = round(total_b / (1024 ** 2), 1)
                    free_now = round(free_b / (1024 ** 2), 1)
                else:
                    props = torch.cuda.get_device_properties(0)
                    total_now = round(props.total_memory / (1024 ** 2), 1)
                    free_now = total_now
                allocated_mb = round(torch.cuda.memory_allocated(0) / (1024 ** 2), 1)
                reserved_mb = round(torch.cuda.memory_reserved(0) / (1024 ** 2), 1)
            except Exception as exc:
                logger.warning("Télémetrie VRAM incomplète: %s", exc)

        self.total_vram_mb, self.free_vram_mb = total_now, free_now
        profile = self._resolve_vram_profile(settings, total_now)
        legacy_spec = self._resolve_legacy_gtx_spec(settings, total_now)
        tuning = self._resolve_small_vram_tuning(
            settings, profile, total_now, legacy_spec
        )
        pcie_link = hardware.query_pcie_link() if self.device == "cuda" else None
        max_side = self._resolve_max_edit_side(settings, profile)
        hq_settings = self._resolve_hq_settings(
            settings,
            max_side,
            free_now,
            total_vram_mb=total_now,
            direct_cuda=self.offload_mode == "cuda_direct",
            legacy_spec=legacy_spec,
        )

        components = []
        if self.pipe is not None:
            for attr in ("transformer", "unet", "vae", "text_encoder", "text_encoder_2"):
                mod = getattr(self.pipe, attr, None)
                if mod is not None:
                    try:
                        param_mb = sum(p.numel() * p.element_size() for p in mod.parameters()) / (1024 ** 2)
                        if attr in ("transformer", "text_encoder") and ("group_offload" in self.offload_mode or "async_stream" in self.offload_mode):
                            dev_str = "async_stream" if "async_stream" in self.offload_mode else "group_offload"
                        else:
                            dev_str = "offload/cpu"
                            try:
                                first_p = next(mod.parameters(), None)
                                if first_p is not None:
                                    dev_str = str(first_p.device)
                            except Exception as exc:
                                logger.debug(
                                    "Localisation du composant %s indisponible: %s",
                                    attr,
                                    exc,
                                )
                        components.append({
                            "name": attr,
                            "class": type(mod).__name__,
                            "size_mb": round(param_mb, 1),
                            "device": dev_str,
                        })
                    except Exception:
                        logger.exception(
                            "Télémetrie du composant %s indisponible", attr
                        )

        return {
            "model_id": MODEL_ID,
            "model_variant": self._model_variant_applied,
            "model_dir": self._active_model_dir,
            "nf4_cache": self._nf4_cache_state,
            "pipeline_class": type(self.pipe).__name__ if self.pipe is not None else "Non chargé",
            "loaded": self.pipe is not None,
            "downloaded": self.is_model_downloaded(),
            "device": self.device,
            "gpu_name": self.gpu_name,
            "cuda": self._get_cuda_arch_info(),
            "dtype": str(self.loaded_dtype).replace("torch.", "") if self.loaded_dtype else "auto",
            "offload_mode": self.offload_mode,
            "active_profile": profile,
            "legacy_gtx_tier": legacy_spec.tier if legacy_spec is not None else None,
            "legacy_gtx_active": legacy_spec is not None,
            "legacy_gtx_spec": legacy_spec.to_dict() if legacy_spec is not None else None,
            "small_vram_tuning": tuning.to_dict() if tuning is not None else None,
            "transformer_weight_format_applied": self._transformer_weight_format_applied,
            "transformer_pin_mode_applied": self._transformer_pin_mode_applied,
            "transformer_placement_applied": self._transformer_placement_applied,
            "available_weight_formats": {
                "fp8_storage": True,
                "int8_wo": hardware.package_available("torchao"),
                "nf4": hardware.package_available("bitsandbytes"),
            },
            "pcie_link": pcie_link,
            "gpu_quantization": self._gpu_quantization_applied,
            "effective_max_edit_side": max_side,
            "effective_hq_tile_side": hq_settings["tile_side"],
            "hq_tile_mode": "auto" if hq_settings["auto"] else "manual",
            "vram_total_mb": total_now,
            "vram_free_mb": free_now,
            "vram_allocated_mb": allocated_mb,
            "vram_reserved_mb": reserved_mb,
            "last_inference_ms": self.last_inference_ms,
            "last_phase_timings_ms": self.last_phase_timings_ms,
            "last_model_load_ms": self.last_model_load_ms,
            "last_model_load_phase_timings_ms": self.last_model_load_phase_timings_ms,
            "prompt_encoder": self.prompt_encoder_status(),
            "last_peak_vram_mb": self.last_peak_vram_mb,
            "last_edit_region": self.last_edit_region,
            "last_hq_stats": self.last_hq_stats,
            "components": components,
            "low_vram": (
                self.low_vram_manager.status()
                if self.low_vram_manager is not None
                else {"enabled": False}
            ),
            "sr_model_id": upscaling.SR_MODEL_ID,
            "sr_loaded": self.sr_pipe is not None,
            "sr_downloaded": self.is_sr_model_downloaded(),
            "sr_offload_mode": self.sr_offload_mode,
        }

    def request_cancel(self) -> bool:
        self._cancel_event.set()
        if self.pipe is not None and (
            hasattr(type(self.pipe), "interrupt")
            or hasattr(self.pipe, "_interrupt")
        ):
            self.pipe._interrupt = True
        return True

    def try_acquire_operation(self) -> bool:
        return self._operation_lock.acquire(blocking=False)

    def release_operation(self) -> None:
        self._operation_lock.release()

    @staticmethod
    def _resolve_hq_settings(
        settings: dict,
        model_max_side: int,
        free_vram_mb: float = 0.0,
        *,
        total_vram_mb: float = 0.0,
        direct_cuda: bool = False,
        legacy_spec=None,
        resident_headroom_mb: float | None = None,
    ) -> dict:
        settings = normalize_settings(settings)
        model_max_side = max(
            MIN_MODEL_SIDE,
            (int(model_max_side) // PIXEL_ALIGNMENT) * PIXEL_ALIGNMENT,
        )
        try:
            tile_side = int(settings.get("hq_tile_side", 0) or 0)
        except (TypeError, ValueError):
            tile_side = 0
        try:
            overlap_px = int(settings.get("hq_overlap_px", 96))
        except (TypeError, ValueError):
            overlap_px = 96
        auto = tile_side <= 0
        if auto:
            tile_side = FiboTurboEngine._auto_hq_tile_side(
                free_vram_mb,
                model_max_side,
                total_vram_mb=total_vram_mb,
                direct_cuda=direct_cuda,
                legacy_spec=legacy_spec,
                resident_headroom_mb=resident_headroom_mb,
            )
        else:
            tile_side = max(
                MIN_MODEL_SIDE,
                min(model_max_side, (tile_side // PIXEL_ALIGNMENT) * PIXEL_ALIGNMENT),
            )
        overlap_px = min(
            HQ_OVERLAP_CHOICES, key=lambda value: abs(value - overlap_px)
        )
        return {
            "tile_side": tile_side,
            "auto": auto,
            "model_max_side": model_max_side,
            "overlap_px": min(
                overlap_px, tile_side - PIXEL_ALIGNMENT
            ),
            "tile_batch_size": 1,
            "fallback_to_current": bool(settings.get("hq_fallback_to_current", True)),
            "selection_basis": (
                "high-vram-direct"
                if auto and direct_cuda and total_vram_mb >= 23000
                else "resident-headroom"
                if auto and resident_headroom_mb is not None and resident_headroom_mb > 0
                else "free-vram"
            ),
        }

    @staticmethod
    def _resident_tile_side(headroom_mb: float, model_max_side: int) -> int:
        """Plus grande tuile dont les activations tiennent dans la marge VRAM réelle.

        Transformer résident : ses poids sont déjà alloués, seule compte la marge
        entre le plafond de l'allocateur et la mémoire allouée.
        """
        side = (int(model_max_side) // PIXEL_ALIGNMENT) * PIXEL_ALIGNMENT
        while side > MIN_MODEL_SIDE:
            required = (
                hardware.estimate_dit_activation_mb(side, side)
                + hardware.RESIDENT_FRAGMENTATION_MB
            )
            if required <= float(headroom_mb):
                return side
            side -= HQ_RETRY_STEP
        return MIN_MODEL_SIDE

    def _resident_tile_headroom_mb(self) -> float | None:
        """Marge VRAM réelle pour les tuiles quand le transformer reste en VRAM, sinon None."""
        if (
            self.device != "cuda"
            or self._vram_cap_mb is None
            or self._transformer_placement_applied != "resident"
            or not torch.cuda.is_available()
        ):
            return None
        try:
            allocated_mb = torch.cuda.memory_allocated(0) / (1024 ** 2)
        except Exception as exc:
            logger.debug("Mémoire CUDA allouée illisible: %s", exc)
            return None
        return max(0.0, float(self._vram_cap_mb) - allocated_mb)

    @staticmethod
    def _auto_hq_tile_side(
        free_vram_mb: float,
        model_max_side: int,
        *,
        total_vram_mb: float = 0.0,
        direct_cuda: bool = False,
        legacy_spec=None,
        resident_headroom_mb: float | None = None,
    ) -> int:
        model_max_side = max(
            MIN_MODEL_SIDE,
            (int(model_max_side) // PIXEL_ALIGNMENT) * PIXEL_ALIGNMENT,
        )
        if direct_cuda and total_vram_mb >= 23000:
            return min(1024, model_max_side)
        if legacy_spec is not None and free_vram_mb > 0:
            if legacy_spec.tier in ("gtx_1070", "gtx_1070_ti") and free_vram_mb >= 5400.0:
                return min(1024, model_max_side)
            if legacy_spec.tier == "gtx_1660" and free_vram_mb >= 4200.0:
                return min(896, model_max_side)
        if resident_headroom_mb is not None and resident_headroom_mb > 0:
            return FiboTurboEngine._resident_tile_side(
                resident_headroom_mb, model_max_side
            )
        if free_vram_mb <= 0:
            return min(768, model_max_side)
        thresholds = (
            (10000.0, 1280),
            (7500.0, 1024),
            (6000.0, 896),
            (4800.0, 768),
            (3600.0, 640),
            (0.0, MIN_MODEL_SIDE),
        )
        for threshold, side in thresholds:
            if free_vram_mb >= threshold:
                return min(side, model_max_side)
        return min(MIN_MODEL_SIDE, model_max_side)

    @staticmethod
    def _hq_retry_sides(
        first_side: int, minimum_side: int = MIN_MODEL_SIDE
    ) -> list[int]:
        first_side = max(
            minimum_side,
            (int(first_side) // PIXEL_ALIGNMENT) * PIXEL_ALIGNMENT,
        )
        candidates = []
        side = first_side
        while side > minimum_side:
            candidates.append(side)
            next_side = max(minimum_side, side - HQ_RETRY_STEP)
            if next_side == side:
                break
            side = next_side
        candidates.append(minimum_side)
        return candidates

    def _resolve_vram_profile(self, settings: dict, total_vram_mb: float) -> str:
        return hardware.resolve_profile(settings, self.device, total_vram_mb)

    def _resolve_max_edit_side(self, settings: dict, profile: str) -> int:
        legacy_spec = self._resolve_legacy_gtx_spec(settings)
        side = hardware.resolve_max_edit_side(
            settings, profile, legacy_spec=legacy_spec
        )
        tuning = getattr(self, "_small_vram_tuning", None)
        try:
            user_side = int((settings or {}).get("max_edit_side") or 0) >= 256
        except (TypeError, ValueError):
            user_side = False
        if tuning is not None and tuning.resident_max_side and not user_side:
            side = min(side, int(tuning.resident_max_side))
        return side

    def _select_cuda_dtype(self, profile: str = "auto"):
        return hardware.select_cuda_dtype(torch, self.device, profile)

    def flush_vram(self, reason: str = "optimisation"):
        gc.collect()
        if torch.cuda.is_available():
            try:
                torch.cuda.empty_cache()
                if hasattr(torch.cuda, "ipc_collect"):
                    torch.cuda.ipc_collect()
            except Exception as exc:
                logger.warning("Nettoyage CUDA impossible: %s", exc)
        self.emit_log(f"[VRAM] Libération mémoire cache GPU ({reason}).")

    def _remove_custom_hooks(self) -> None:
        removed = 0
        for hook in self._custom_hooks:
            try:
                hook.remove()
                removed += 1
            except Exception as exc:
                logger.warning("Impossible de retirer un hook de modèle: %s", exc)
        self._custom_hooks.clear()
        if removed:
            self.emit_log(f"[GPU] {removed} hook(s) de déchargement retiré(s).")

    @serialized_operation
    def unload_sr_model(self):
        if self.sr_low_vram_manager is not None:
            self.sr_low_vram_manager.close()
            self.sr_low_vram_manager = None
        if self.sr_pipe is not None:
            self.sr_pipe = None
            self.sr_offload_mode = "none"
            self._loaded_sr_low_vram_signature = None
            self.flush_vram("déchargement modèle Kandinsky ImageSR")

    def is_sr_model_downloaded(self) -> bool:
        return upscaling.is_sr_model_downloaded()

    @serialized_operation
    def load_sr_model(
        self,
        hf_token: str = "",
        progress_callback=None,
        settings: dict | None = None,
    ):
        def notify(m):
            self.emit_log(m)
            if progress_callback:
                progress_callback(m)

        cfg_settings = normalize_settings(
            settings or load_config().get("settings", DEFAULT_SETTINGS)
        )
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.gpu_name = self._resolve_gpu_name()
        cuda_valid, cuda_error = self._validate_cuda_runtime()
        if not cuda_valid:
            raise RuntimeError(cuda_error)
        total_vram, free_vram = self._query_vram_mb()
        profile = self._resolve_vram_profile(cfg_settings, total_vram)
        cuda_arch = self._get_cuda_arch_info()
        legacy_spec = self._resolve_legacy_gtx_spec(cfg_settings, total_vram)
        sr_dtype = (
            torch.float16
            if (
                legacy_spec is not None
                and legacy_spec.sr_allow_fp16_baked_modulation
                and not bool(cuda_arch.get("bf16_supported"))
            )
            else torch.bfloat16
        )
        low_vram_signature = (
            bool(cfg_settings.get("low_vram_enabled", False)),
            str(cfg_settings.get("low_vram_profile", "auto")),
            str(cfg_settings.get("low_vram_profile_override", "auto")),
            str(cfg_settings.get("quantization_mode", "none")),
            str(cfg_settings.get("transformer_quantization", "none")),
            legacy_spec.tier if legacy_spec is not None else None,
            str(sr_dtype),
        )

        if self.sr_pipe is not None:
            if self._loaded_sr_low_vram_signature == low_vram_signature:
                notify("[SR MOTEUR] Kandinsky ImageSR déjà chargé en mémoire.")
                return
            self.unload_sr_model()

        if not self.is_sr_model_downloaded():
            upscaling.download_sr_model(
                self, hf_token=hf_token, progress_callback=progress_callback
            )

        sr_dtype_label = str(sr_dtype).replace("torch.", "")
        notify(
            f"[SR CHARGEMENT] Instanciation du pipeline Kandinsky ImageSR 2.0 ({sr_dtype_label})..."
        )
        self.sr_pipe = upscaling.load_sr_pipeline_from_local(
            dtype=sr_dtype,
            local_only=True,
        )
        manager, offload_mode = upscaling.apply_sr_memory_optimizations(
            self,
            self.sr_pipe,
            profile=profile,
            settings=cfg_settings,
            total_vram=total_vram,
            free_vram=free_vram,
            cuda_arch=cuda_arch,
            notify=notify,
        )
        self.sr_low_vram_manager = manager
        self.sr_offload_mode = offload_mode
        self._loaded_sr_low_vram_signature = low_vram_signature
        self.flush_vram("après chargement Kandinsky ImageSR")
        notify(
            f"[SR PRÊT] Kandinsky ImageSR 2.0 opérationnel "
            f"(profil {profile.upper()}, {self.sr_offload_mode})."
        )

    @serialized_operation
    def upscale_image(
        self,
        image: Image.Image,
        scale_factor: int = 2,
        settings: dict | None = None,
        progress_callback=None,
        defer_model_restore: bool = False,
    ) -> Image.Image:
        try:
            return upscaling.upscale_image(
                self,
                image=image,
                scale_factor=scale_factor,
                settings=settings,
                progress_callback=progress_callback,
                defer_model_restore=defer_model_restore,
            )
        finally:
            self._cancel_event.clear()

    @serialized_operation
    def unload_model(self):
        if self.low_vram_manager is not None:
            self.low_vram_manager.close()
            self.low_vram_manager = None
        self._remove_custom_hooks()
        had_resident_model = self._drop_standalone_prompt_encoder()
        molmo_released = False
        if getattr(self, "molmo_model", None) is not None:
            self.molmo_model = None
            self.molmo_processor = None
            self.molmo_model_id = None
            had_resident_model = True
            molmo_released = True
        self._prompt_embeds_cache.clear()
        self._active_legacy_spec = None
        self._small_vram_tuning = None
        self._gpu_quantization_applied = "none"
        self._transformer_weight_format_applied = "native"
        self._transformer_pin_mode_applied = "on_the_fly"
        self._transformer_placement_applied = "stream"
        self._active_model_dir = MODELS_DIR
        self._model_variant_applied = "official"
        self._nf4_cache_state = "inactif"
        if self.pipe is not None:
            self.pipe = None
            self.loaded_dtype = None
            self.offload_mode = "none"
            self.last_phase_timings_ms = None
            self._loaded_low_vram_signature = None
            had_resident_model = True
        if had_resident_model:
            self.flush_vram("déchargement modèle")
        if molmo_released:
            self._clear_molmo_offload()

    @staticmethod
    def _clear_molmo_offload() -> None:
        """Supprime les poids Molmo déportés sur disque (accelerate ne les nettoie jamais)."""
        shutil.rmtree(MOLMO_OFFLOAD_DIR, ignore_errors=True)

    def resolve_token(self, explicit_token: str = "") -> str | None:
        if explicit_token and explicit_token.strip():
            return explicit_token.strip()
        cfg = load_config()
        if cfg.get("hf_token") and cfg["hf_token"].strip():
            return cfg["hf_token"].strip()
        if os.environ.get("HF_TOKEN") and os.environ["HF_TOKEN"].strip():
            return os.environ["HF_TOKEN"].strip()
        try:
            cached = get_token()
            if cached and cached.strip():
                return cached.strip()
        except Exception as exc:
            logger.debug("Jeton Hugging Face du cache indisponible: %s", exc)
        return None

    def verify_token(self, token: str) -> tuple[bool, str]:
        t = (token or "").strip()
        if not t:
            return False, "Jeton vide."
        try:
            api = HfApi(token=t)
            info = api.whoami(token=t)
            user = info.get("name") or info.get("fullname") or "compte Hugging Face"
            return True, f"Authentifié en tant que {user}."
        except Exception as exc:
            return False, f"Jeton invalide ou rejeté par Hugging Face ({type(exc).__name__}: {exc})"

    def _ensure_valid_model_index(self) -> bool:
        """Restaure model_index.json s'il est corrompu alors que les 5 composants locaux sont présents."""
        index_path = os.path.join(MODELS_DIR, "model_index.json")
        required_keys = ("transformer", "scheduler", "vae", "text_encoder", "processor")
        has_all_dirs = all(os.path.isdir(os.path.join(MODELS_DIR, k)) for k in required_keys)

        needs_repair = False
        if not os.path.exists(index_path) or os.path.getsize(index_path) == 0:
            needs_repair = True
        else:
            try:
                with open(index_path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                if not isinstance(data, dict) or not all(k in data for k in required_keys):
                    needs_repair = True
            except Exception as exc:
                logger.warning("model_index.json illisible; réparation requise: %s", exc)
                needs_repair = True

        if needs_repair and has_all_dirs:
            try:
                with open(index_path, "w", encoding="utf-8") as f:
                    json.dump(EXPECTED_MODEL_INDEX, f, indent=2)
                self.emit_log("[CACHE] model_index.json restauré automatiquement pour BriaFibo2Pipeline.")
                return True
            except Exception as exc:
                self.emit_log(f"[CACHE AVERTISSEMENT] Impossible de réparer model_index.json : {exc}")
                return False
        return not needs_repair

    def is_model_downloaded(self) -> bool:
        if not os.path.isdir(MODELS_DIR):
            return False
        if not self._ensure_valid_model_index():
            return False

        for root, _, filenames in os.walk(MODELS_DIR):
            for fname in filenames:
                if fname.endswith((".safetensors", ".bin")):
                    fpath = os.path.join(root, fname)
                    if os.path.exists(fpath) and os.path.getsize(fpath) > 1024 * 1024:
                        return True
        return False

    def download_model(self, hf_token: str = "", progress_callback=None):
        def notify(m):
            self.emit_log(m)
            if progress_callback:
                progress_callback(m)

        if self.is_model_downloaded():
            notify(f"[CACHE OK] Modèle {MODEL_ID} déjà présent dans {MODELS_DIR} — aucun téléchargement nécessaire.")
            return

        token = self.resolve_token(hf_token)
        if not token:
            raise PermissionError(
                "Authentification requise : connectez-vous via le navigateur Hugging Face puis collez votre jeton."
            )

        try:
            login(token=token, add_to_git_credential=False)
        except Exception as exc:
            logger.debug("Connexion Hugging Face anticipée impossible: %s", exc)

        os.makedirs(MODELS_DIR, exist_ok=True)
        notify(f"[TÉLÉCHARGEMENT] Téléchargement authentifié de {MODEL_ID} vers {MODELS_DIR}...")

        dl_kwargs = {
            "repo_id": MODEL_ID,
            "local_dir": MODELS_DIR,
            "token": token,
        }
        try:
            if "resume_download" in inspect.signature(snapshot_download).parameters:
                dl_kwargs["resume_download"] = True
        except Exception as exc:
            logger.debug("Signature de snapshot_download indisponible: %s", exc)

        snapshot_download(**dl_kwargs)
        notify(f"[TÉLÉCHARGEMENT OK] Fichiers du modèle enregistrés dans {MODELS_DIR}.")

    def _attach_layer_offload(self, mod: torch.nn.Module, cuda_dev: torch.device, cpu_dev: torch.device) -> list:
        return offload.attach_layer_offload(mod, cuda_dev, cpu_dev)

    def _configure_vram_fraction(self, profile: str, notify=None, legacy_spec=None):
        """Plafonne l'allocateur PyTorch dans la VRAM dédiée pour empêcher le basculement lent vers la RAM partagée Windows (WDDM)."""
        if self.device != "cuda" or not torch.cuda.is_available():
            return
        try:
            total_mb, free_mb = self._query_vram_mb()
            if total_mb <= 0:
                return
            # Les poids déjà placés sur le GPU (ex. transformer NF4 chargé par bitsandbytes)
            # ne figurent pas dans la VRAM libre : ils doivent compter dans le budget.
            reserved_mb = torch.cuda.memory_reserved(0) / (1024 ** 2)
            if legacy_spec is not None:
                ratio, max_mb = float(legacy_spec.vram_cap_ratio), float(legacy_spec.vram_cap_max_mb)
            elif profile == "6gb":
                ratio, max_mb = 0.88, 5530.0
            elif profile == "8gb":
                ratio, max_mb = 0.88, 6400.0
            else:
                ratio, max_mb = 0.90, None
            cap_mb, frac = hardware.resolve_vram_fraction(
                total_mb,
                free_mb,
                reserved_mb,
                ratio=ratio,
                max_mb=max_mb,
                frac_cap=0.94 if legacy_spec is not None else 0.92,
            )
            torch.cuda.set_per_process_memory_fraction(
                hardware.allocator_fraction_for_cap(torch, cap_mb, frac), 0
            )
            self._vram_cap_mb = cap_mb
            self._vram_fraction = frac
            if notify:
                tag = legacy_spec.tier.upper() if legacy_spec is not None else profile.upper()
                notify(
                    f"[GPU {tag}] Plafond allocateur CUDA : {cap_mb:.0f} Mo "
                    f"({frac * 100:.0f}% VRAM dédiée) | libre={free_mb:.0f} Mo, "
                    f"déjà réservé par Lampyre={reserved_mb:.0f} Mo."
                )
        except Exception as exc:
            logger.warning("Plafond de l'allocateur CUDA ignoré: %s", exc)

    def _component_memory_report(self) -> list[str]:
        """Taille et emplacement (cuda/cpu) de chaque composant du pipeline."""
        report: list[str] = []
        for name in ("text_encoder", "transformer", "vae"):
            module = getattr(self.pipe, name, None) if self.pipe is not None else None
            if module is None or not hasattr(module, "parameters"):
                continue
            by_device: dict[str, int] = {}
            try:
                for parameter in module.parameters():
                    device = getattr(getattr(parameter, "device", None), "type", "?")
                    size = int(parameter.numel()) * int(parameter.element_size())
                    by_device[device] = by_device.get(device, 0) + size
            except Exception as exc:
                logger.debug("Rapport mémoire du composant %s indisponible: %s", name, exc)
                continue
            parts = ", ".join(
                f"{device}={size / (1024 ** 2):.0f} Mo" for device, size in sorted(by_device.items())
            )
            report.append(f"{name}: {parts or 'vide'}")
        return report

    def log_oom_diagnostics(self, exc: BaseException, context: str = "") -> None:
        """Journalise (UI + fichier) un diagnostic détaillé d'un OOM CUDA, une seule fois par exception."""
        if getattr(exc, "_lampyre_oom_logged", False):
            return
        try:
            exc._lampyre_oom_logged = True
        except Exception as mark_exc:
            logger.debug("Marquage de l'exception OOM impossible: %s", mark_exc)
        try:
            message = " ".join(str(exc).split())
            snapshot = hardware.cuda_memory_snapshot(torch) if self.device == "cuda" else {}
            where = f" pendant {context}" if context else ""
            self.emit_log(f"[OOM] Mémoire GPU insuffisante{where}.")
            self.emit_log(f"[OOM] PyTorch : {message[:400]}")
            failure = hardware.parse_oom_state(message)
            if failure:
                self.emit_log(
                    "[OOM] État à l'échec (selon PyTorch) : "
                    + " | ".join(
                        f"{label}={failure[key]:.0f} Mo"
                        for key, label in (
                            ("request_mb", "demandé"),
                            ("free_mb", "libre"),
                            ("allocated_mb", "alloué"),
                            ("reserved_unused_mb", "réservé inutilisé"),
                            ("allowed_mb", "plafond"),
                            ("total_mb", "total"),
                        )
                        if key in failure
                    )
                    + "."
                )
            if snapshot:
                reserved = snapshot.get("reserved_mb", 0.0)
                allocated = snapshot.get("allocated_mb", 0.0)
                cap = f"{self._vram_cap_mb:.0f} Mo" if self._vram_cap_mb else "non défini"
                self.emit_log(
                    f"[OOM] État actuel (après l'échec, mémoire possiblement libérée ou rechargée) : "
                    f"total={snapshot.get('total_mb', 0):.0f} Mo | "
                    f"libre={snapshot.get('free_mb', 0):.0f} Mo | allouée={allocated:.0f} Mo | "
                    f"réservée={reserved:.0f} Mo (inutilisée={reserved - allocated:.0f} Mo) | "
                    f"pic={snapshot.get('peak_mb', 0):.0f} Mo | plafond allocateur={cap}."
                )
            tuning = getattr(self, "_small_vram_tuning", None)
            sr_note = (
                f" | agrandisseur={self.sr_offload_mode}" if self.sr_pipe is not None else ""
            )
            self.emit_log(
                f"[OOM] Configuration : offload={self.offload_mode} | dtype={self.loaded_dtype} | "
                f"poids={self._transformer_weight_format_applied} | "
                f"placement={self._transformer_placement_applied} | "
                f"épinglage={self._transformer_pin_mode_applied} | "
                f"profil petites cartes={'actif' if tuning is not None else 'inactif'}{sr_note}."
            )
            components = self._component_memory_report()
            if components:
                self.emit_log("[OOM] Composants : " + " | ".join(components))
            for hint in hardware.diagnose_oom(message, snapshot, self._vram_cap_mb):
                self.emit_log(f"[OOM] Diagnostic : {hint}")
            logger.error("CUDA OOM%s", where, exc_info=exc)
        except Exception as report_exc:
            logger.warning("Diagnostic OOM incomplet: %s", report_exc)

    def _relax_vram_cap_after_oom(self, exc: BaseException) -> bool:
        """Relève le plafond de l'allocateur si c'est lui, et non la VRAM, qui a provoqué l'OOM."""
        if self.device != "cuda" or self._vram_cap_mb is None:
            return False
        snapshot = hardware.cuda_memory_snapshot(torch)
        if not hardware.is_cap_induced_oom(str(exc), snapshot):
            return False
        total_mb = snapshot.get("total_mb", 0.0)
        if total_mb <= 0:
            return False
        reserved_mb = snapshot.get("reserved_mb", 0.0)
        request_mb = hardware.parse_oom_request_mb(str(exc)) or 0.0
        new_cap_mb = min(
            total_mb * 0.94,
            reserved_mb + snapshot.get("free_mb", 0.0) * 0.90,
        )
        if new_cap_mb <= self._vram_cap_mb + request_mb * 0.5:
            return False
        try:
            torch.cuda.set_per_process_memory_fraction(
                hardware.allocator_fraction_for_cap(
                    torch, new_cap_mb, new_cap_mb / total_mb
                ),
                0,
            )
        except Exception as set_exc:
            logger.warning("Relèvement du plafond CUDA impossible: %s", set_exc)
            return False
        self.emit_log(
            f"[OOM RÉCUPÉRATION] Plafond allocateur relevé de {self._vram_cap_mb:.0f} Mo à "
            f"{new_cap_mb:.0f} Mo (VRAM libre={snapshot.get('free_mb', 0):.0f} Mo) ; "
            f"nouvelle tentative."
        )
        self._vram_cap_mb = new_cap_mb
        self._vram_fraction = new_cap_mb / total_mb
        return True

    def _qwen_residency_budget_mb(self) -> float:
        """Budget de couches Qwen3-VL gardées en VRAM, borné par le plafond de l'allocateur."""
        if self.pipe is None and getattr(self, "_prompt_encoder", None) is not None:
            # Qwen3-VL seul sur le GPU : FIBO n'occupe encore aucune VRAM.
            return max(0.0, self._available_vram_mb() - QWEN_RESIDENCY_HEADROOM_MB)
        tuning = getattr(self, "_small_vram_tuning", None)
        legacy_spec = getattr(self, "_active_legacy_spec", None)
        if tuning is not None:
            configured_mb = float(tuning.qwen_resident_vram_mb)
        elif legacy_spec is not None:
            configured_mb = float(legacy_spec.qwen_resident_vram_mb)
        else:
            return 0.0
        if self.device != "cuda" or self._vram_cap_mb is None:
            return configured_mb
        reserved_mb = torch.cuda.memory_reserved(0) / (1024 ** 2)
        # 1500 Mo : tour visuelle de Qwen3-VL (~742 Mo), deux couches préchargées (~2 x 185 Mo)
        # et activations restent à charger ; 700 Mo provoquaient des OOM mesurés (check_models).
        headroom_mb = self._vram_cap_mb - reserved_mb - QWEN_RESIDENCY_HEADROOM_MB
        return max(0.0, min(configured_mb, headroom_mb))

    def _available_vram_mb(self) -> float:
        """VRAM libre réellement allouable : bornée par le plafond de l'allocateur s'il existe."""
        if self.device != "cuda" or not torch.cuda.is_available():
            return 0.0
        _, free_mb = self._query_vram_mb()
        if self._vram_cap_mb is not None:
            free_mb = min(
                free_mb,
                self._vram_cap_mb - torch.cuda.memory_reserved(0) / (1024 ** 2),
            )
        return max(0.0, float(free_mb))

    def _upcast_vae_for_fp16(self):
        vae = getattr(self.pipe, "vae", None)
        first_param = next(vae.parameters(), None) if vae is not None else None
        if first_param is not None and first_param.dtype == torch.float16:
            vae.to(dtype=torch.float32)
            self.emit_log("[GPU] VAE Flux.2 en float32 pour éviter les sorties noires en FP16.")

    def _configure_vae_tile_size(self, side: int = 512) -> bool:
        """Abaisse la taille de tuile du VAE pour que `enable_tiling()` agisse réellement.

        Le VAE FLUX.2 ne tuile que si le latent dépasse `sample_size / 8` (1024 px par défaut) :
        jusqu'à 1024 px, `enable_tiling()` est sans effet et le décodage FP32 se fait d'un bloc
        (~650 Mo de pic sur les GPU FP16). Un seuil à 512 px réduit ce pic d'environ 4x.
        """
        vae = getattr(self.pipe, "vae", None)
        previous = hardware.lower_vae_tile_size(vae, side)
        if previous is None:
            return False
        self.emit_log(
            f"[GPU] VAE : tuiles de décodage {side}px (au lieu de {previous}px) "
            f"pour limiter le pic mémoire."
        )
        return True

    def _align_quantized_timestep_embedder(self) -> int:
        """Aligne le calcul NF4 du `t_embedder` sur le dtype du modèle.

        `BriaFibo2TimestepEmbedder` caste l'embedding de timestep vers `compute_dtype` du
        `Linear4bit` quand ses poids ne sont pas flottants. Si ce dtype diffère de celui du
        modèle (ex. FP32 voulu sur Pascal), BF16/FP16 + FP32 est promu en FP32 et l'attention
        reçoit des dtypes mélangés (« query/key/value dtype »).
        """
        transformer = getattr(self.pipe, "transformer", None)
        embedder = getattr(transformer, "t_embedder", None)
        model_dtype = getattr(transformer, "dtype", None)
        if embedder is None or model_dtype is None or not model_dtype.is_floating_point:
            return 0
        aligned = 0
        for module in embedder.modules():
            if type(module).__name__ != "Linear4bit":
                continue
            if getattr(module, "compute_dtype", None) not in (None, model_dtype):
                module.compute_dtype = model_dtype
                aligned += 1
        if aligned:
            self.emit_log(
                f"[FORMAT] {aligned} couche(s) NF4 du t_embedder alignées sur {model_dtype} "
                f"(évite la promotion FP32 des activations)."
            )
        return aligned

    def _load_prequantized_components(self, model_dir: str, variant: str, dtype, notify) -> dict:
        """Charge un par un les composants NF4 sérialisés d'une variante.

        diffusers et transformers préchauffent l'allocateur CUDA avec un bloc proportionnel au
        modèle ; chargés ensemble dans le pipeline, ces blocs (transformer + text encoder NF4)
        dépassent 12 Go. Vider le cache entre deux composants supprime ce pic (mesuré).
        """
        components: dict = {}
        transformer_cls = getattr(diffusers, EXPECTED_MODEL_INDEX["transformer"][1])
        notify(f"[VARIANTE] Chargement du transformer NF4 ({variant})...")
        components["transformer"] = transformer_cls.from_pretrained(
            os.path.join(model_dir, "transformer"), torch_dtype=dtype, local_files_only=True
        )
        self.flush_vram("après chargement du transformer NF4")
        if variant == "full_nf4":
            import transformers

            text_encoder_cls = getattr(transformers, EXPECTED_MODEL_INDEX["text_encoder"][1])
            notify("[VARIANTE] Chargement du text encoder Qwen3-VL NF4...")
            components["text_encoder"] = text_encoder_cls.from_pretrained(
                os.path.join(model_dir, "text_encoder"), dtype=dtype, local_files_only=True
            )
            self.flush_vram("après chargement du text encoder NF4")
        return components

    def _finalize_prequantized_weights(
        self,
        *,
        variant: str,
        from_cache: bool,
        cache_dir: str,
        cache_manifest: dict | None,
        legacy_spec,
        dtype,
        notify,
    ) -> None:
        """Aligne le calcul des poids NF4 sérialisés, ou crée le cache NF4 local."""
        transformer = getattr(self.pipe, "transformer", None)
        transformer_4bit = bool(getattr(transformer, "is_loaded_in_4bit", False))
        if variant != "official" or from_cache:
            self._gpu_quantization_applied = "bnb_nf4" if transformer_4bit else "none"
            if not transformer_4bit:
                notify("[FORMAT] Poids NF4 attendus mais transformer chargé non quantifié.")
                return
            nf4_dtype = resolve_nf4_compute_dtype(legacy_spec, torch, dtype)
            changed = set_bnb_compute_dtype(transformer, nf4_dtype)
            text_encoder = getattr(self.pipe, "text_encoder", None)
            if bool(getattr(text_encoder, "is_loaded_in_4bit", False)):
                changed += set_bnb_compute_dtype(text_encoder, dtype)
            if changed:
                notify(
                    f"[FORMAT] {changed} couche(s) NF4 sérialisée(s) alignée(s) sur le calcul "
                    f"{str(nf4_dtype).replace('torch.', '')}."
                )
            return
        if cache_manifest is None or not transformer_4bit:
            return
        try:
            notify(f"[CACHE NF4] Sauvegarde du transformer NF4 dans {cache_dir} (une seule fois)...")
            started = time.perf_counter()
            model_variants.write_nf4_cache(transformer, cache_dir, cache_manifest)
            self._nf4_cache_state = "créé"
            notify(f"[CACHE NF4] Cache créé en {time.perf_counter() - started:.1f} s.")
        except Exception as exc:
            logger.warning("Sauvegarde du cache NF4 impossible", exc_info=True)
            self._nf4_cache_state = "échec"
            notify(f"[CACHE NF4] Sauvegarde impossible ({exc}) ; chargement poursuivi sans cache.")

    def _place_dense_transformer_resident(
        self, transformer, tuning, settings, profile, legacy_spec, cuda_dev, notify,
    ) -> bool:
        """Transformer FP8 stockage (16 Go) ou BF16 (24 Go) entièrement en VRAM si le budget le permet.

        Le budget est la VRAM libre bornée par le plafond de l'allocateur : le pilote peut
        annoncer plus que ce que `set_per_process_memory_fraction` autorise.
        """
        transformer_bytes = sum(
            int(parameter.numel()) * int(parameter.element_size())
            for parameter in transformer.parameters()
        )
        max_side = tuning.resident_max_side or hardware.resolve_max_edit_side(
            settings or {}, profile, legacy_spec=legacy_spec
        )
        _, free_mb = self._query_vram_mb()
        if self._vram_cap_mb is not None and torch.cuda.is_available():
            free_mb = min(
                free_mb,
                self._vram_cap_mb - torch.cuda.memory_reserved(0) / (1024 ** 2),
            )
        weight_format = self._transformer_weight_format_applied
        placement = hardware.resolve_transformer_placement(
            tuning.transformer_placement,
            weight_format=weight_format,
            transformer_bytes=transformer_bytes,
            free_vram_mb=free_mb,
            activation_mb=hardware.estimate_dit_activation_mb(max_side, max_side),
        )
        size_mb = transformer_bytes / (1024 ** 2)
        if placement != "resident":
            notify(
                f"[GPU] Transformer {weight_format} ({size_mb:.0f} Mo) trop volumineux pour "
                f"rester en VRAM ({free_mb:.0f} Mo disponibles) ; streaming par blocs."
            )
            return False
        transformer.to(cuda_dev)
        self._transformer_placement_applied = "resident"
        notify(f"[GPU] Transformer {weight_format} résident en VRAM ({size_mb:.0f} Mo).")
        return True

    def _apply_transformer_weight_format(
        self,
        tuning,
        compute_dtype,
        notify,
    ) -> str:
        if tuning is None:
            self._transformer_weight_format_applied = "native"
            return "native"
        requested = str(tuning.transformer_weight_format)
        transformer = getattr(self.pipe, "transformer", None)
        if transformer is None:
            self._transformer_weight_format_applied = "native"
            return "native"
        if (
            bool(getattr(transformer, "is_loaded_in_4bit", False))
            or bool(getattr(transformer, "is_loaded_in_8bit", False))
            or self._gpu_quantization_applied in ("bnb_nf4", "bnb_int8")
        ):
            self._transformer_weight_format_applied = "nf4"
            return "nf4"
        if requested == "nf4":
            notify("[FORMAT] NF4 non appliqué au chargement ; repli FP8 stockage.")
            requested = "fp8_storage"
        if requested == "int8_wo":
            if self._gpu_quantization_applied == "int8_wo":
                self._transformer_weight_format_applied = "int8_wo"
                return "int8_wo"
            notify("[FORMAT] TorchAO INT8 indisponible ; repli FP8 stockage.")
            requested = "fp8_storage"
        if requested == "fp8_storage":
            enable_casting = getattr(transformer, "enable_layerwise_casting", None)
            storage_dtype = getattr(torch, "float8_e4m3fn", None)
            if (
                not callable(enable_casting)
                or storage_dtype is None
                or not hardware.cuda_float8_storage_supported(
                    torch, compute_dtype
                )
            ):
                notify("[FORMAT] Layerwise casting indisponible ; poids FP16/BF16 conservés.")
                self._transformer_weight_format_applied = "native"
                return "native"
            try:
                enable_casting(
                    storage_dtype=storage_dtype,
                    compute_dtype=compute_dtype,
                    non_blocking=False,
                )
            except (MemoryError, RuntimeError, TypeError, ValueError) as exc:
                logger.warning("Activation du stockage FP8 impossible: %s", exc)
                notify(f"[FORMAT] Stockage FP8 indisponible ({exc}) ; repli natif.")
                self._transformer_weight_format_applied = "native"
                return "native"
            self._transformer_weight_format_applied = "fp8_storage"
            notify(f"[FORMAT] Transformer FIBO stocké en FP8 (calcul {compute_dtype}).")
            return "fp8_storage"
        self._transformer_weight_format_applied = "native"
        return "native"

    def _apply_memory_optimizations(
        self,
        profile: str,
        notify,
        legacy_spec=None,
        settings: dict | None = None,
        tuning=None,
    ):
        if self.device != "cuda":
            self.offload_mode = "cpu"
            notify("[CPU] Aucun GPU CUDA actif : chargement sur processeur.")
            if hasattr(self.pipe, "to"):
                self.pipe.to("cpu")
            return

        # Les crops changent de dimensions d'une retouche à l'autre : désactiver cudnn.benchmark évite les re-calibrations coûteuses.
        try:
            torch.backends.cudnn.benchmark = False
        except Exception as exc:
            logger.debug("Configuration cuDNN indisponible: %s", exc)

        self._configure_vram_fraction(profile, notify=notify, legacy_spec=legacy_spec)
        self._upcast_vae_for_fp16()

        if (
            legacy_spec is not None
            and legacy_spec.enable_attention_slicing
            and hasattr(self.pipe, "enable_attention_slicing")
        ):
            try:
                self.pipe.enable_attention_slicing("auto")
                notify(f"[GPU {legacy_spec.tier.upper()}] Attention slicing activé (Pascal SM 6.1).")
            except Exception as exc:
                logger.debug("Attention slicing ignoré: %s", exc)

        try:
            if hasattr(self.pipe, "vae") and self.pipe.vae is not None:
                if hasattr(self.pipe.vae, "enable_tiling"):
                    self.pipe.vae.enable_tiling()
                if hasattr(self.pipe.vae, "enable_slicing"):
                    self.pipe.vae.enable_slicing()
        except Exception as e:
            notify(f"[GPU] Optimisation VAE ignorée ({e}).")

        # Fibo-2.0-edit-turbo pèse ~23.7 Go (transformer 15.1 Go + text_encoder 8.3 Go + VAE 0.3 Go).
        # Placement direct uniquement si VRAM >= 24 Go ; sinon streaming asynchrone CUDA compatible 6 Go VRAM.
        total_vram, free_vram = self._query_vram_mb()
        if profile == "high" and total_vram >= 23000:
            try:
                notify("[GPU HIGH >=24Go] Placement direct sur CUDA pour vitesse maximale...")
                if hasattr(self.pipe, "to"):
                    self.pipe.to("cuda")
                self.offload_mode = "cuda_direct"
                return
            except Exception as exc:
                notify(f"[GPU] Placement CUDA direct indisponible ({exc}).")

        if apply_group_offloading is not None:
            try:
                cuda_dev = torch.device("cuda")
                cpu_dev = torch.device("cpu")

                # 1. Qwen3-VL text_encoder (8.3 Go) : offload par couche (36 blocs ~185 Mo) au lieu de 713 feuilles -> ~14x plus rapide (~4.5s).
                te = getattr(self.pipe, "text_encoder", None)
                te_bnb_quantized = te is not None and (
                    bool(getattr(te, "is_loaded_in_4bit", False))
                    or bool(getattr(te, "is_loaded_in_8bit", False))
                )
                if te is not None and not te_bnb_quantized:
                    pin_budget = None
                    if tuning is not None and tuning.pin_text_encoder:
                        _, ram_avail_mb = query_system_ram_mb()
                        budget_bytes = resolve_pinning_budget(ram_avail_mb, settings)
                        if budget_bytes > 0:
                            pin_budget = offload.PinBudget(budget_bytes // 2)
                    qwen_handles = offload.attach_qwen_layer_offload(
                        te,
                        cuda_dev,
                        cpu_dev,
                        pin_budget=pin_budget,
                        enable_async_prefetch=bool(
                            tuning is not None and tuning.qwen_async_prefetch
                        ),
                    )
                    if qwen_handles is not None:
                        self._custom_hooks += qwen_handles
                        if pin_budget is not None and pin_budget.used_bytes > 0:
                            mode_tag = (
                                tuning.profile
                                if tuning is not None
                                else profile
                            )
                            notify(
                                f"[GPU {mode_tag.upper()}] Qwen3-VL épinglé en RAM : "
                                f"{pin_budget.used_bytes / (1024 ** 2):.0f} Mo."
                            )
                    else:
                        apply_group_offloading(
                            te,
                            onload_device=cuda_dev,
                            offload_device=cpu_dev,
                            offload_type="leaf_level",
                            non_blocking=True,
                            use_stream=False,
                            low_cpu_mem_usage=True,
                        )

                # 2. BriaFibo2Transformer2DModel (15.1 Go, 44 blocs) : préchargement asynchrone par flux CUDA (use_stream=True).
                # record_stream=False évite la fragmentation mémoire multi-flux tout en recouvrant transfert PCIe et calcul GPU.
                blocks_per_group = 1
                if (
                    legacy_spec is not None
                    and legacy_spec.transformer_blocks_per_group > 1
                    and free_vram >= legacy_spec.transformer_blocks_min_free_mb
                ):
                    blocks_per_group = int(legacy_spec.transformer_blocks_per_group)
                transformer = getattr(self.pipe, "transformer", None)
                if transformer is not None:
                    transformer_quantized = bool(
                        getattr(transformer, "is_loaded_in_4bit", False)
                        or getattr(transformer, "is_loaded_in_8bit", False)
                    )
                    if transformer_quantized:
                        if tuning is None:
                            raise RuntimeError(
                                "Le transformer quantifié ne peut pas être streamé par blocs."
                            )
                        transformer_bytes = sum(
                            int(parameter.data.numel())
                            * int(parameter.data.element_size())
                            for parameter in transformer.parameters()
                        )
                        max_side = tuning.resident_max_side or hardware.resolve_max_edit_side(
                            settings or {}, profile, legacy_spec=legacy_spec
                        )
                        activation_mb = hardware.estimate_dit_activation_mb(
                            max_side, max_side
                        )
                        _, current_free_vram = self._query_vram_mb()
                        transformer_already_resident = any(
                            getattr(
                                getattr(parameter, "device", None),
                                "type",
                                "cpu",
                            )
                            != "cpu"
                            for parameter in transformer.parameters()
                        )
                        placement = hardware.resolve_transformer_placement(
                            tuning.transformer_placement,
                            weight_format=tuning.transformer_weight_format,
                            transformer_bytes=transformer_bytes,
                            free_vram_mb=hardware.vram_before_transformer_mb(
                                current_free_vram,
                                transformer_bytes,
                                already_resident=transformer_already_resident,
                            ),
                            activation_mb=activation_mb,
                        )
                        if placement != "resident":
                            notify(
                                "[GPU] Avertissement : marge VRAM faible pour le transformer NF4 résident "
                                f"(libre={current_free_vram:.0f} Mo) ; en cas d'OOM, passez au format FP8 "
                                "ou réduisez la taille de retouche."
                            )
                        transformer.to(cuda_dev)
                        self._transformer_placement_applied = "resident"
                        notify("[GPU] Transformer quantifié résident en VRAM.")
                        blocks_per_group = 0
                    else:
                        self._transformer_placement_applied = "stream"
                        if tuning is not None and tuning.transformer_placement == "resident":
                            if self._place_dense_transformer_resident(
                                transformer, tuning, settings, profile, legacy_spec,
                                cuda_dev, notify,
                            ):
                                blocks_per_group = 0
                    _, ram_available_mb = query_system_ram_mb()
                    pin_budget_bytes = resolve_pinning_budget(
                        ram_available_mb, settings
                    )
                    transformer_bytes = sum(
                        int(parameter.numel()) * int(parameter.element_size())
                        for parameter in transformer.parameters()
                    )
                    pin_mode = hardware.resolve_transformer_pin_mode(
                        tuning.transformer_pin_mode if tuning is not None else "off",
                        transformer_bytes=transformer_bytes,
                        pin_budget_bytes=pin_budget_bytes,
                    )
                    self._transformer_pin_mode_applied = pin_mode
                    if (
                        not transformer_quantized
                        and self._transformer_placement_applied != "resident"
                    ):
                        apply_group_offloading(
                            transformer,
                            onload_device=cuda_dev,
                            offload_device=cpu_dev,
                            offload_type="block_level",
                            num_blocks_per_group=blocks_per_group,
                            non_blocking=True,
                            use_stream=True,
                            record_stream=False,
                            low_cpu_mem_usage=pin_mode != "prepin",
                        )

                # 3. VAE FLUX.2 (~310 Mo en BF16, ~620 Mo en FP32) : déchargé sur CPU en profil 6 Go
                # pour libérer ~620 Mo de VRAM dédiée pendant Qwen3-VL et le DiT ; résident sur CUDA dès 8 Go.
                vae_resident = (
                    bool(legacy_spec.vae_resident_cuda)
                    if legacy_spec is not None
                    else profile != "6gb"
                )
                if getattr(self.pipe, "vae", None) is not None:
                    if not vae_resident:
                        apply_group_offloading(
                            self.pipe.vae,
                            onload_device=cuda_dev,
                            offload_device=cpu_dev,
                            offload_type="leaf_level",
                            non_blocking=True,
                            use_stream=False,
                            low_cpu_mem_usage=True,
                        )
                    else:
                        self.pipe.vae.to(cuda_dev)

                mode_tag = legacy_spec.tier if legacy_spec is not None else profile
                self.offload_mode = f"async_stream_offload ({mode_tag})"
                vae_note = "VAE sur CUDA" if vae_resident else "VAE déchargé"
                notify(
                    f"[GPU {mode_tag.upper()}] Streaming asynchrone CUDA activé "
                    f"(text_encoder=couches, transformer=stream async x{blocks_per_group}, {vae_note})."
                )
                return
            except Exception as err_grp:
                self._remove_custom_hooks()
                if hasattr(self.pipe, "to"):
                    try:
                        self.pipe.to("cpu")
                    except Exception as move_exc:
                        logger.warning(
                            "Impossible de remettre tout le pipeline sur CPU avant le repli: %s",
                            move_exc,
                        )
                notify(f"[GPU] Streaming asynchrone indisponible ({err_grp}), repli sur sequential_cpu_offload...")

        try:
            notify(f"[GPU {profile.upper()}] Activation de enable_sequential_cpu_offload()...")
            self.pipe.enable_sequential_cpu_offload()
            self.offload_mode = f"sequential_cpu_offload ({profile})"
        except Exception as err_seq:
            notify(f"[GPU] sequential_cpu_offload indisponible ({err_seq}), repli sur model_cpu_offload...")
            self.pipe.enable_model_cpu_offload()
            self.offload_mode = f"model_cpu_offload ({profile})"

    def _resolve_pipeline_classes(self, source_id: str) -> list:
        candidates = []
        seen = set()

        def add_cls(cls):
            if cls is not None and id(cls) not in seen:
                seen.add(id(cls))
                candidates.append(cls)

        index_path = os.path.join(source_id, "model_index.json")
        if os.path.exists(index_path):
            try:
                with open(index_path, "r", encoding="utf-8") as f:
                    meta = json.load(f)
                if isinstance(meta, dict):
                    declared = meta.get("_class_name") or meta.get("pipeline_class")
                    if isinstance(declared, str) and hasattr(diffusers, declared):
                        add_cls(getattr(diffusers, declared))
            except Exception as exc:
                logger.debug("model_index.json de pipeline illisible: %s", exc)

        for name in (
            "BriaFibo2Pipeline",
            "AutoPipelineForImage2Image",
            "AutoPipelineForInpainting",
            "DiffusionPipeline",
        ):
            if hasattr(diffusers, name):
                add_cls(getattr(diffusers, name))

        add_cls(DiffusionPipeline)
        return candidates

    def _call_from_pretrained_with_kwargs(
        self,
        pipe_cls,
        source_id: str,
        dtype,
        token: str | None,
        local_only: bool,
        quantization_config=None,
        components: dict | None = None,
    ):
        kwargs = {
            "local_files_only": local_only,
        }
        if dtype is not None:
            kwargs["dtype"] = dtype
        if token and not local_only:
            kwargs["token"] = token
        if quantization_config is not None:
            kwargs["quantization_config"] = quantization_config
        if components:
            kwargs.update(components)

        try:
            return pipe_cls.from_pretrained(source_id, **kwargs)
        except TypeError as exc:
            retry_kwargs = dict(kwargs)
            if "dtype" in str(exc) and "dtype" in retry_kwargs:
                retry_kwargs["torch_dtype"] = retry_kwargs.pop("dtype")
            for opt_arg in ("token", "local_files_only", "quantization_config"):
                if opt_arg in str(exc) and opt_arg in retry_kwargs:
                    retry_kwargs.pop(opt_arg, None)
            return pipe_cls.from_pretrained(source_id, **retry_kwargs)

    def _load_pipeline_with_fallback(
        self,
        source_id: str,
        dtype,
        token: str | None,
        local_only: bool,
        notify,
        quantization_config=None,
        components: dict | None = None,
    ):
        pipe_classes = self._resolve_pipeline_classes(source_id)
        last_err = None

        for idx, pipe_cls in enumerate(pipe_classes):
            cls_name = getattr(pipe_cls, "__name__", str(pipe_cls))
            if idx > 0:
                notify(f"[CHARGEMENT] Essai avec {cls_name}...")
            try:
                return self._call_from_pretrained_with_kwargs(
                    pipe_cls,
                    source_id,
                    dtype,
                    token,
                    local_only,
                    quantization_config=quantization_config,
                    components=components,
                )
            except Exception as exc:
                last_err = exc
                if quantization_config is not None:
                    try:
                        notify(
                            f"[CHARGEMENT] {cls_name} : quantification GPU indisponible ({exc}), repli FP16..."
                        )
                        self._gpu_quantization_applied = "none"
                        return self._call_from_pretrained_with_kwargs(
                            pipe_cls, source_id, dtype, token, local_only
                        )
                    except Exception as exc_unquant:
                        last_err = exc_unquant
                if dtype != torch.float16 and self.device == "cuda":
                    try:
                        notify(f"[CHARGEMENT] {cls_name} : repli sur torch.float16...")
                        return self._call_from_pretrained_with_kwargs(
                            pipe_cls, source_id, torch.float16, token, local_only
                        )
                    except Exception as exc_fp16:
                        last_err = exc_fp16
                notify(f"[CHARGEMENT] {cls_name} indisponible ({type(last_err).__name__}: {last_err})")

        if last_err is not None:
            raise last_err
        raise RuntimeError("Aucune classe de pipeline diffusers n'a pu être instanciée.")

    def _qwen_components(self) -> tuple[Any, Any]:
        """Qwen3-VL et son processeur : ceux du pipeline FIBO, sinon ceux chargés seuls."""
        if self.pipe is not None:
            return (
                getattr(self.pipe, "text_encoder", None),
                getattr(self.pipe, "processor", None),
            )
        standalone = getattr(self, "_prompt_encoder", None)
        if standalone is not None:
            return standalone["text_encoder"], standalone["processor"]
        return None, None

    def is_prompt_encoder_ready(self) -> bool:
        text_encoder, processor = self._qwen_components()
        return text_encoder is not None and processor is not None

    def prompt_encoder_status(self) -> dict:
        standalone = getattr(self, "_prompt_encoder", None)
        if standalone is not None:
            placement = standalone["placement"]
        elif self.pipe is not None and getattr(self.pipe, "text_encoder", None) is not None:
            placement = "pipeline"
        else:
            placement = "none"
        return {
            "ready": self.is_prompt_encoder_ready(),
            "placement": placement,
            "load_ms": getattr(self, "last_prompt_encoder_load_ms", None),
            "last_assistant_timings_ms": getattr(self, "last_assistant_timings_ms", None),
        }

    def _prompt_encoder_load_plan(self, cfg_settings: dict) -> dict | None:
        """Paramètres du chargement anticipé de Qwen3-VL, identiques à ceux de `load_model`.

        None quand le pipeline doit charger lui-même son text encoder : Molmo choisi comme
        assistant, modèle absent du disque ou variante pré-quantifiée.
        """
        encoder = str(cfg_settings.get("prompt_encoder", "qwen3-vl"))
        if encoder.startswith("molmo2") or not self.is_model_downloaded():
            return None
        total_vram, _ = self._query_vram_mb()
        profile = self._resolve_vram_profile(cfg_settings, total_vram)
        cuda_arch = self._get_cuda_arch_info()
        legacy_spec = self._resolve_legacy_gtx_spec(cfg_settings, total_vram)
        tuning = self._resolve_small_vram_tuning(
            cfg_settings, profile, total_vram, legacy_spec
        )
        variant, _ = model_variants.resolve_effective_variant(
            str(cfg_settings.get("model_variant") or "official"),
            profile=profile,
            total_vram_mb=total_vram,
            bnb_available=hardware.package_available("bitsandbytes"),
            small_vram_active=tuning is not None,
        )
        if variant != "official":
            return None
        if cfg_settings.get("low_vram_enabled") and self.device == "cuda":
            dtype = select_load_dtype(
                torch,
                cfg_settings,
                device=self.device,
                bf16_supported=bool(cuda_arch.get("bf16_supported")),
            )
        else:
            dtype = self._select_cuda_dtype(profile)
        return {
            "profile": profile,
            "legacy_spec": legacy_spec,
            "tuning": tuning,
            "dtype": dtype,
        }

    def _place_standalone_prompt_encoder(
        self, text_encoder, plan: dict, cfg_settings: dict
    ) -> tuple[str, list]:
        """Qwen3-VL entier en VRAM s'il y tient avec sa marge, sinon streamé par couches."""
        if self.device != "cuda":
            return "cpu", []
        if not cfg_settings.get("low_vram_enabled"):
            # Le chargement de FIBO recalcule ce plafond, Qwen3-VL déchargé.
            self._configure_vram_fraction(
                plan["profile"], legacy_spec=plan["legacy_spec"]
            )
        text_encoder_mb = sum(
            int(parameter.numel()) * int(parameter.element_size())
            for parameter in text_encoder.parameters()
        ) / (1024 ** 2)
        available_mb = self._available_vram_mb()
        if available_mb >= text_encoder_mb + QWEN_RESIDENCY_HEADROOM_MB:
            text_encoder.to(torch.device("cuda"))
            return "resident", []
        # Sans épinglage : la RAM épinglée ici ne serait pas comptée dans le budget du pipeline.
        handles = offload.attach_qwen_layer_offload(
            text_encoder,
            torch.device("cuda"),
            torch.device("cpu"),
            pin_budget=None,
            enable_async_prefetch=True,
        )
        if handles is None:
            raise RuntimeError("Qwen3-VL ne peut pas être streamé par couches.")
        return "stream", handles

    @serialized_operation
    def load_prompt_encoder(
        self, progress_callback=None, settings: dict | None = None
    ) -> bool:
        """Charge Qwen3-VL seul, avant FIBO : l'assistant prompt est le premier utilisé.

        Renvoie False si ce chargement anticipé ne s'applique pas ; `load_model` charge
        alors tout le pipeline comme avant.
        """
        if self.is_prompt_encoder_ready():
            return True
        started = time.perf_counter()

        def notify(message):
            self.emit_log(message)
            if progress_callback:
                progress_callback(message)

        cfg_settings = normalize_settings(
            settings or load_config().get("settings", DEFAULT_SETTINGS)
        )
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.gpu_name = self._resolve_gpu_name()
        cuda_valid, cuda_error = self._validate_cuda_runtime()
        if not cuda_valid:
            raise RuntimeError(cuda_error)
        plan = self._prompt_encoder_load_plan(cfg_settings)
        if plan is None:
            return False
        if self.sr_pipe is not None:
            notify("[VRAM] Déchargement de Kandinsky ImageSR avant chargement de Qwen3-VL...")
            self.unload_sr_model()

        notify(f"[QWEN] Chargement prioritaire de Qwen3-VL pour l'assistant prompt ({plan['dtype']})...")
        text_encoder = None
        handles: list = []
        try:
            transformers = transformers_module()
            text_encoder_cls = getattr(transformers, EXPECTED_MODEL_INDEX["text_encoder"][1])
            processor_cls = getattr(transformers, EXPECTED_MODEL_INDEX["processor"][1])
            text_encoder = text_encoder_cls.from_pretrained(
                os.path.join(MODELS_DIR, "text_encoder"),
                dtype=plan["dtype"],
                local_files_only=True,
            )
            text_encoder.eval()
            processor = processor_cls.from_pretrained(
                os.path.join(MODELS_DIR, "processor"), local_files_only=True
            )
            placement, handles = self._place_standalone_prompt_encoder(
                text_encoder, plan, cfg_settings
            )
        except Exception as exc:
            logger.warning("Chargement anticipé de Qwen3-VL impossible", exc_info=True)
            for handle in handles:
                handle.remove()
            text_encoder = None
            self.flush_vram("échec du chargement anticipé de Qwen3-VL")
            notify(
                f"[QWEN] Chargement anticipé impossible ({exc}) ; "
                "chargement complet du moteur."
            )
            return False

        self._active_legacy_spec = plan["legacy_spec"]
        self._small_vram_tuning = plan["tuning"]
        self._qwen_residency_reduction_mb = 0.0
        self._prompt_encoder = {
            "text_encoder": text_encoder,
            "processor": processor,
            "dtype": plan["dtype"],
            "placement": placement,
            "handles": handles,
        }
        self.last_prompt_encoder_load_ms = round(
            (time.perf_counter() - started) * 1000.0, 1
        )
        placement_label = {
            "resident": "entièrement en VRAM",
            "stream": "streamé par couches (VRAM insuffisante pour le garder entier)",
            "cpu": "sur processeur",
        }[placement]
        notify(
            f"[QWEN PRÊT] Qwen3-VL opérationnel en "
            f"{self.last_prompt_encoder_load_ms / 1000.0:.1f}s ({placement_label})."
        )
        return True

    def _detach_standalone_prompt_encoder(self) -> dict | None:
        """Rend Qwen3-VL au pipeline : hooks retirés et poids sur CPU, comme un chargement neuf."""
        standalone = getattr(self, "_prompt_encoder", None)
        if standalone is None:
            return None
        self._prompt_encoder = None
        for handle in standalone["handles"]:
            try:
                handle.remove()
            except Exception as exc:
                logger.warning("Retrait d'un hook Qwen3-VL impossible: %s", exc)
        if self.device == "cuda":
            standalone["text_encoder"].to(torch.device("cpu"))
        self.flush_vram("Qwen3-VL transmis au pipeline FIBO")
        return standalone

    def _drop_standalone_prompt_encoder(self) -> bool:
        standalone = getattr(self, "_prompt_encoder", None)
        if standalone is None:
            return False
        self._prompt_encoder = None
        for handle in standalone["handles"]:
            try:
                handle.remove()
            except Exception as exc:
                logger.warning("Retrait d'un hook Qwen3-VL impossible: %s", exc)
        standalone.clear()
        return True

    @serialized_operation
    def load_model(self, hf_token: str = "", progress_callback=None, settings: dict | None = None):
        load_started_at = time.perf_counter()
        self.last_model_load_ms = None
        self.last_model_load_phase_timings_ms = {}

        def notify(m):
            self.emit_log(m)
            if progress_callback:
                progress_callback(m)

        cfg_settings = normalize_settings(
            settings or load_config().get("settings", DEFAULT_SETTINGS)
        )
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.gpu_name = self._resolve_gpu_name()
        cuda_valid, cuda_error = self._validate_cuda_runtime()
        if not cuda_valid:
            raise RuntimeError(cuda_error)
        # Avant toute mesure de VRAM : les profils et placements doivent voir Qwen3-VL hors GPU.
        standalone_prompt_encoder = (
            self._detach_standalone_prompt_encoder() if self.pipe is None else None
        )
        total_vram, free_vram = self._query_vram_mb()
        profile = self._resolve_vram_profile(cfg_settings, total_vram)
        cuda_arch = self._get_cuda_arch_info()
        legacy_spec = self._resolve_legacy_gtx_spec(cfg_settings, total_vram)
        tuning = self._resolve_small_vram_tuning(
            cfg_settings, profile, total_vram, legacy_spec
        )
        requested_variant = str(cfg_settings.get("model_variant") or "official")
        variant, variant_reason = model_variants.resolve_effective_variant(
            requested_variant,
            profile=profile,
            total_vram_mb=total_vram,
            bnb_available=hardware.package_available("bitsandbytes"),
            small_vram_active=tuning is not None,
        )
        if variant_reason:
            notify(
                f"[VARIANTE] {requested_variant} non utilisable ({variant_reason}) ; "
                f"variante {variant} utilisée."
            )
        if variant != "official":
            # Les poids pré-quantifiés NF4 ne peuvent être ni streamés par blocs ni convertis en FP8.
            tuning = replace(
                tuning,
                transformer_weight_format="nf4",
                transformer_placement="resident",
            )
        if tuning is not None and tuning.transformer_weight_format == "nf4":
            default_side = hardware.resolve_max_edit_side(
                cfg_settings, profile, legacy_spec=legacy_spec
            )
            user_side = int(cfg_settings.get("max_edit_side") or 0) >= 256
            resident_side = (
                None
                if tuning.transformer_placement == "stream"
                else hardware.max_resident_side(
                    free_vram,
                    int(hardware.NF4_TRANSFORMER_MB * (1024 ** 2)),
                    default_side,
                )
            )
            # Une taille choisie par l'utilisateur est respectée : si elle ne tient pas, on bascule en FP8.
            if resident_side is not None and user_side and resident_side != default_side:
                resident_side = None
            if resident_side is None:
                if variant != "official":
                    notify(
                        f"[VARIANTE] {variant} : transformer NF4 résident trop volumineux "
                        f"({free_vram:.0f} Mo libres) ; repli sur la variante officielle."
                    )
                    variant = "official"
                tuning = replace(
                    tuning,
                    transformer_weight_format="fp8_storage",
                    transformer_placement="stream",
                )
                notify(
                    "[FORMAT] NF4 résident trop volumineux pour la VRAM disponible "
                    f"({free_vram:.0f} Mo libres) ; repli automatique en FP8 stockage."
                )
            elif resident_side < default_side:
                tuning = replace(tuning, resident_max_side=resident_side)
                notify(
                    f"[FORMAT] NF4 résident : taille de retouche automatique limitée à "
                    f"{resident_side}px (au lieu de {default_side}px) pour tenir dans "
                    f"{free_vram:.0f} Mo de VRAM libre."
                )
        if cfg_settings.get("low_vram_enabled") and self.device == "cuda":
            dtype = select_load_dtype(
                torch,
                cfg_settings,
                device=self.device,
                bf16_supported=bool(cuda_arch.get("bf16_supported")),
            )
        else:
            dtype = self._select_cuda_dtype(profile)
        gpu_quant_mode = resolve_gpu_quantization_mode(
            cfg_settings, legacy_spec, tuning=tuning
        )
        low_vram_signature = (
            bool(cfg_settings.get("low_vram_enabled", False)),
            str(cfg_settings.get("low_vram_profile", "auto")),
            str(cfg_settings.get("low_vram_profile_override", "auto")),
            str(cfg_settings.get("quantization_mode", "none")),
            str(cfg_settings.get("transformer_quantization", "none")),
            str(cfg_settings.get("legacy_gtx_optimizations", "auto")),
            str(cfg_settings.get("small_vram_optimizations", "auto")),
            str(cfg_settings.get("transformer_weight_format", "auto")),
            str(cfg_settings.get("transformer_pinning", "auto")),
            str(cfg_settings.get("transformer_placement", "auto")),
            legacy_spec.tier if legacy_spec is not None else None,
            tuning.to_dict() if tuning is not None else None,
            gpu_quant_mode,
            requested_variant,
            str(cfg_settings.get("transformer_nf4_cache", "auto")),
        )

        if self.sr_pipe is not None:
            notify("[VRAM] Déchargement de Kandinsky ImageSR avant chargement de FIBO 2.0...")
            self.unload_sr_model()

        if self.pipe is not None:
            if (
                self.loaded_dtype == dtype
                and self._loaded_low_vram_signature == low_vram_signature
            ):
                elapsed_ms = round((time.perf_counter() - load_started_at) * 1000.0, 1)
                self.last_model_load_ms = elapsed_ms
                self.last_model_load_phase_timings_ms = {
                    "reuse_check_ms": elapsed_ms,
                    "total_ms": elapsed_ms,
                }
                notify("[MOTEUR] Modèle déjà chargé en mémoire avec la précision optimale.")
                return
            notify(f"[MOTEUR] Rechargement du modèle ({self.loaded_dtype} -> {dtype})...")
            self.unload_model()

        vram_txt = f"{total_vram:.0f} Mo total / {free_vram:.0f} Mo libres" if total_vram > 0 else "N/A"
        notify(f"[MATÉRIEL] {self.device.upper()} ({self.gpu_name}) | VRAM : {vram_txt} | Profil : {profile.upper()}")
        pcie_link = hardware.query_pcie_link() if self.device == "cuda" else None
        if pcie_link is not None:
            notify(
                f"[PCIe] Gen {pcie_link['current_gen']} x{pcie_link['current_width']} "
                f"(max Gen {pcie_link['max_gen']} x{pcie_link['max_width']})."
            )
        if legacy_spec is not None:
            notify(
                f"[OPTIMISATION DÉDIÉE] Profil matériel activé : {legacy_spec.label} "
                f"(SDPA={legacy_spec.sdpa_mode}, VLM={legacy_spec.text_encoder_image_size}px)."
            )
        if tuning is not None:
            notify(
                f"[OPTIMISATION PETITES CARTES {profile.upper()}] poids={tuning.transformer_weight_format}, "
                f"placement={tuning.transformer_placement}, "
                f"VLM={tuning.text_encoder_image_size}px."
            )
        if cuda_arch["compute_capability"]:
            notify(
                f"[CUDA] PyTorch {torch.__version__} / CUDA {cuda_arch['cuda_version'] or 'inconnu'} "
                f"| {cuda_arch['architecture']} SM {cuda_arch['compute_capability']} "
                f"| BF16 {'compatible' if cuda_arch['bf16_supported'] else 'non compatible'}"
            )

        model_dir = MODELS_DIR
        if variant != "official":
            model_dir = model_variants.variant_dir(MODELS_ROOT, variant)
            if model_variants.is_variant_complete(model_dir, variant):
                notify(f"[CACHE OK] Variante {variant} détectée sur disque ({model_dir}).")
            else:
                try:
                    notify(
                        f"[VARIANTE] Assemblage de {variant} dans {model_dir} "
                        "(fichiers officiels locaux réutilisés par lien)..."
                    )
                    counts = model_variants.materialize_variant(
                        variant,
                        model_dir,
                        official_dir=MODELS_DIR,
                        token=self.resolve_token(hf_token),
                        notify=notify,
                    )
                    notify(
                        f"[VARIANTE] {variant} prête : {counts['lien']} lien(s), "
                        f"{counts['copie']} copie(s), {counts['téléchargé']} téléchargement(s)."
                    )
                except Exception as exc:
                    logger.warning("Assemblage de la variante %s impossible", variant, exc_info=True)
                    notify(
                        f"[VARIANTE] Assemblage de {variant} impossible ({exc}) ; "
                        "repli sur la variante officielle."
                    )
                    variant = "official"
                    model_dir = MODELS_DIR

        if variant == "official":
            local_ready = self.is_model_downloaded()
            if local_ready:
                notify(f"[CACHE OK] Modèle détecté sur disque ({MODELS_DIR}). Chargement local direct sans téléchargement.")
            else:
                self.download_model(hf_token=hf_token, progress_callback=notify)
                local_ready = self.is_model_downloaded()
        else:
            local_ready = True

        token = self.resolve_token(hf_token)
        quant_config = None
        components = None
        nf4_cache_manifest = None
        nf4_cache_dir = model_variants.nf4_cache_dir(MODELS_ROOT)
        self._nf4_cache_state = "inactif"
        if variant != "official":
            # Les poids du dossier de la variante portent déjà leur quantization_config.
            self._gpu_quantization_applied = "bnb_nf4"
        elif tuning is not None and tuning.transformer_weight_format == "int8_wo":
            quant_config = build_torchao_quantization_config()
            self._gpu_quantization_applied = (
                "int8_wo" if quant_config is not None else "none"
            )
        elif gpu_quant_mode != "none":
            quant_config = build_bnb_quantization_config(
                gpu_quant_mode, legacy_spec, torch, load_dtype=dtype
            )
            self._gpu_quantization_applied = (
                gpu_quant_mode if quant_config is not None else "none"
            )
        if (
            variant == "official"
            and local_ready
            and quant_config is not None
            and gpu_quant_mode == "bnb_nf4"
            and str(cfg_settings.get("transformer_nf4_cache", "auto")) != "off"
        ):
            nf4_cache_manifest = model_variants.nf4_cache_manifest(
                MODELS_DIR,
                bitsandbytes_version=model_variants.package_version("bitsandbytes"),
                diffusers_version=str(getattr(diffusers, "__version__", "inconnue")),
            )
            transformer_cls = getattr(diffusers, "BriaFibo2Transformer2DModel", None)
            if transformer_cls is not None and model_variants.is_nf4_cache_valid(
                nf4_cache_dir, nf4_cache_manifest
            ):
                try:
                    notify(f"[CACHE NF4] Chargement du transformer NF4 depuis {nf4_cache_dir}...")
                    components = {
                        "transformer": transformer_cls.from_pretrained(
                            nf4_cache_dir, torch_dtype=dtype, local_files_only=True
                        )
                    }
                    quant_config = None
                    self._nf4_cache_state = "utilisé"
                    # Libère le bloc de préchauffage de l'allocateur réservé par diffusers.
                    self.flush_vram("après chargement du cache NF4")
                except Exception as exc:
                    logger.warning("Cache NF4 illisible", exc_info=True)
                    notify(f"[CACHE NF4] Cache illisible ({exc}) ; il sera reconstruit.")
                    shutil.rmtree(nf4_cache_dir, ignore_errors=True)
                    components = None
                    self.flush_vram("cache NF4 illisible")
        if variant != "official":
            components = self._load_prequantized_components(model_dir, variant, dtype, notify)
        components_from_cache = components is not None
        if standalone_prompt_encoder is not None:
            if variant == "official" and standalone_prompt_encoder["dtype"] == dtype:
                components = {
                    **(components or {}),
                    "text_encoder": standalone_prompt_encoder["text_encoder"],
                    "processor": standalone_prompt_encoder["processor"],
                }
                notify("[QWEN] Qwen3-VL déjà chargé : réutilisé par le pipeline FIBO.")
            standalone_prompt_encoder = None
        if quant_config is not None:
            notify(f"[CHARGEMENT] Instanciation du pipeline diffusers ({dtype}, quant={gpu_quant_mode})...")
        else:
            notify(f"[CHARGEMENT] Instanciation du pipeline diffusers ({dtype}, variante={variant})...")

        prepare_ms = round((time.perf_counter() - load_started_at) * 1000.0, 1)
        manager = None
        if cfg_settings.get("low_vram_enabled"):
            manager = LowVRAMManager(
                cfg_settings,
                torch_module=torch,
                total_vram_mb=total_vram,
                free_vram_mb=free_vram,
                bf16_supported=bool(cuda_arch.get("bf16_supported")),
                checkpoint_dir=model_dir,
                offloader=apply_group_offloading,
                cancel_check=self._check_cancelled,
                log_callback=notify,
                legacy_spec=legacy_spec,
                tuning=tuning,
            ).prepare()

        pipeline_started_at = time.perf_counter()
        self.pipe = self._load_pipeline_with_fallback(
            source_id=model_dir if local_ready else MODEL_ID,
            dtype=dtype,
            token=token,
            local_only=local_ready,
            notify=notify,
            quantization_config=quant_config,
            components=components,
        )
        pipeline_ms = round((time.perf_counter() - pipeline_started_at) * 1000.0, 1)
        self._active_model_dir = model_dir
        self._model_variant_applied = variant
        self._finalize_prequantized_weights(
            variant=variant,
            from_cache=components_from_cache,
            cache_dir=nf4_cache_dir,
            cache_manifest=nf4_cache_manifest,
            legacy_spec=legacy_spec,
            dtype=dtype,
            notify=notify,
        )
        self._active_legacy_spec = legacy_spec
        self._small_vram_tuning = tuning
        self._prompt_embeds_cache.clear()
        self._qwen_residency_reduction_mb = 0.0
        self.loaded_dtype = getattr(getattr(self.pipe, "dtype", None), "__name__", None) or dtype
        self._apply_transformer_weight_format(tuning, dtype, notify)
        self._align_quantized_timestep_embedder()
        if tuning is not None:
            self._configure_vae_tile_size()
        if manager is not None:
            self._upcast_vae_for_fp16()
            manager.attach(self.pipe).apply_load_strategy()
            self.low_vram_manager = manager
            self.offload_mode = manager.strategy
        else:
            self._apply_memory_optimizations(
                profile=profile,
                notify=notify,
                legacy_spec=legacy_spec,
                settings=cfg_settings,
                tuning=tuning,
            )
        self._loaded_low_vram_signature = low_vram_signature
        self.flush_vram("après chargement")
        total_ms = round((time.perf_counter() - load_started_at) * 1000.0, 1)
        self.last_model_load_ms = total_ms
        self.last_model_load_phase_timings_ms = {
            "prepare_ms": prepare_ms,
            "pipeline_ms": pipeline_ms,
            "post_process_ms": round(total_ms - prepare_ms - pipeline_ms, 1),
            "total_ms": total_ms,
        }
        notify(
            f"[PRÊT] Moteur FIBO 2.0 Edit Turbo opérationnel en {total_ms / 1000.0:.1f}s "
            f"(profil {profile.upper()}, {self.loaded_dtype})."
        )

    def _find_mask_component_boxes(
        self, binary_mask_l: Image.Image, orig_w: int, orig_h: int
    ) -> list[tuple[int, int, int, int]]:
        return cropping.find_mask_component_boxes(binary_mask_l, orig_w, orig_h)

    def _expand_mask_box(
        self, bbox: tuple[int, int, int, int], orig_w: int, orig_h: int, padding: int, feather_px: int
    ) -> tuple[int, int, int, int]:
        return cropping.expand_mask_box(bbox, orig_w, orig_h, padding, feather_px)

    @staticmethod
    def _merge_overlapping_boxes(
        boxes: list[tuple[int, int, int, int]], margin: int = 16
    ) -> list[tuple[int, int, int, int]]:
        return cropping.merge_overlapping_boxes(boxes, margin)

    def _compute_smart_crop_boxes(
        self, orig_w: int, orig_h: int, mask_l: Image.Image, has_mask_pixels: bool, padding: int, feather_px: int = 12
    ) -> tuple[list[tuple[int, int, int, int]], bool]:
        return cropping.compute_smart_crop_boxes(
            orig_w, orig_h, mask_l, has_mask_pixels, padding, feather_px
        )

    def _fit_target_dimensions(self, box_w: int, box_h: int, max_side: int) -> tuple[int, int]:
        w, h = box_w, box_h
        if max_side > 0 and max(w, h) > max_side:
            scale = max_side / float(max(w, h))
            w = max(64, int(round(w * scale)))
            h = max(64, int(round(h * scale)))
        tw = max(64, (w // 16) * 16)
        th = max(64, (h // 16) * 16)
        return tw, th

    def _resolve_request_edit_mode(
        self,
        settings: dict,
        *,
        width: int,
        height: int,
        adaptive_max_side: int,
        crop_boxes: list[tuple[int, int, int, int]],
    ) -> str:
        edit_mode = resolve_edit_mode(settings, width=width, height=height)
        if (
            edit_mode == "standard"
            and any(
                max(x1 - x0, y1 - y0) > adaptive_max_side
                for x0, y0, x1, y1 in crop_boxes
            )
        ):
            return "global_then_hr_tiles"
        return edit_mode

    def _resolve_adaptive_max_side(
        self,
        settings: dict,
        total_vram_mb: float,
        free_vram_mb: float,
    ) -> tuple[str, int, int]:
        profile = self._resolve_vram_profile(settings, total_vram_mb)
        max_side = self._resolve_max_edit_side(settings, profile)
        adaptive_max_side = max_side
        user_forced_side = int(settings["max_edit_side"])
        if (
            user_forced_side < 256
            and self.device == "cuda"
            and free_vram_mb > 0
        ):
            if free_vram_mb < VRAM_6GB_FALLBACK_MB:
                adaptive_max_side = min(adaptive_max_side, MIN_MODEL_SIDE)
            elif free_vram_mb < VRAM_8GB_FALLBACK_MB:
                adaptive_max_side = min(adaptive_max_side, 640)
        return profile, max_side, adaptive_max_side

    def _resolve_processing_plan(
        self,
        image: Image.Image,
        mask: Image.Image,
        settings: dict | None,
    ) -> dict:
        merged_settings = {
            **DEFAULT_SETTINGS,
            **normalize_settings(load_config().get("settings") or {}),
            **normalize_settings(settings),
        }
        original_alpha = None
        if image.mode in ("RGBA", "LA") or "transparency" in image.info:
            rgba = image.convert("RGBA")
            original_alpha = rgba.getchannel("A")
            full_rgb = Image.new("RGB", rgba.size, (255, 255, 255))
            full_rgb.paste(rgba.convert("RGB"), mask=original_alpha)
        else:
            full_rgb = image.convert("RGB")

        orig_w, orig_h = image.size
        mask_full_l = mask.convert("L").resize(
            (orig_w, orig_h), Image.Resampling.NEAREST
        )
        has_mask_pixels = bool(
            np.any(np.asarray(mask_full_l, dtype=np.uint8) > 127)
        )
        crop_padding = int(merged_settings["crop_padding"])
        feather_px = int(merged_settings["feather_px"])
        total_vram, live_free_mb = self._query_vram_mb()
        profile, max_side, adaptive_max_side = (
            self._resolve_adaptive_max_side(
                merged_settings, total_vram, live_free_mb
            )
        )
        crop_boxes, is_cropped = self._compute_smart_crop_boxes(
            orig_w=orig_w,
            orig_h=orig_h,
            mask_l=mask_full_l,
            has_mask_pixels=has_mask_pixels,
            padding=crop_padding,
            feather_px=feather_px,
        )
        return {
            "settings": merged_settings,
            "full_rgb": full_rgb,
            "original_alpha": original_alpha,
            "mask": mask_full_l,
            "has_mask_pixels": has_mask_pixels,
            "crop_boxes": crop_boxes,
            "is_cropped": is_cropped,
            "crop_padding": crop_padding,
            "feather_px": feather_px,
            "profile": profile,
            "max_side": max_side,
            "adaptive_max_side": adaptive_max_side,
            "live_free_vram_mb": live_free_mb,
            "total_vram_mb": total_vram,
        }

    @staticmethod
    def _restore_alpha(image: Image.Image, alpha: Image.Image | None) -> Image.Image:
        if alpha is None:
            return image.convert("RGB")
        rgba = image.convert("RGBA")
        rgba.putalpha(alpha.resize(rgba.size, Image.Resampling.LANCZOS))
        return rgba

    def _build_masked_overlay(
        self, img_rgb: Image.Image, mask_l: Image.Image
    ) -> Image.Image:
        return cropping.build_masked_overlay(img_rgb, mask_l)

    def _paste_back_seamlessly(
        self, full_rgb: Image.Image, edited_patch_rgb: Image.Image, crop_box: tuple[int, int, int, int], mask_crop_l: Image.Image, feather_px: int
    ) -> Image.Image:
        return cropping.paste_back_seamlessly(
            full_rgb, edited_patch_rgb, crop_box, mask_crop_l, feather_px
        )

    @staticmethod
    def _tile_axis_spans(
        length: int,
        tile_side: int,
        overlap_px: int,
        focus_center: float | None = None,
    ) -> list[tuple[int, int]]:
        return tiling.tile_axis_spans(
            length, tile_side, overlap_px, focus_center=focus_center
        )

    def build_full_resolution_tile_grid(
        self,
        crop_box: tuple[int, int, int, int],
        tile_side: int,
        overlap_px: int,
        focus_box: tuple[int, int, int, int] | None = None,
    ) -> list[dict]:
        return tiling.build_grid(
            crop_box, tile_side, overlap_px, focus_box=focus_box
        )

    def get_active_tiles(
        self,
        tiles: list[dict],
        mask_full_l: Image.Image,
        has_mask_pixels: bool,
        minimum_coverage: float = 0.0,
    ) -> list[dict]:
        return tiling.active_tiles(
            tiles, mask_full_l, has_mask_pixels, minimum_coverage
        )

    @staticmethod
    def blend_weight_map(
        width: int, height: int, overlap_px: int, neighbors: dict
    ) -> np.ndarray:
        return tiling.blend_weight_map(width, height, overlap_px, neighbors)

    @staticmethod
    def _tile_gpu_dimensions(width: int, height: int, tile_side: int) -> tuple[int, int]:
        return tiling.gpu_dimensions(width, height, tile_side)

    @staticmethod
    def _pad_tile_for_gpu(
        image: Image.Image, mask: Image.Image, gpu_width: int, gpu_height: int
    ) -> tuple[Image.Image, Image.Image]:
        return tiling.pad_for_gpu(image, mask, gpu_width, gpu_height)

    @staticmethod
    def _is_cuda_oom(exc: BaseException) -> bool:
        oom_type = getattr(torch.cuda, "OutOfMemoryError", None)
        if oom_type is not None and isinstance(exc, oom_type):
            return True
        message = str(exc).lower()
        return "out of memory" in message or "cuda oom" in message

    def _check_cancelled(self):
        if self._cancel_event.is_set():
            raise InterruptedError("Rendu annulé par l'utilisateur.")

    def run_full_resolution_edit(
        self, full_rgb: Image.Image, mask_full_l: Image.Image, crop_boxes: list[tuple[int, int, int, int]], is_cropped: bool, prompt: str, steps: int, guidance_scale: float, seed: int | None, reference_count: int, tile_side: int, overlap_px: int, has_mask_pixels: bool, feather_px: int, color_fidelity: bool = False
    ) -> tuple[Image.Image, list[str], dict]:
        return tiling_edit.run_full_resolution_edit(
            self, full_rgb, mask_full_l, crop_boxes, is_cropped, prompt, steps,
            guidance_scale, seed, reference_count, tile_side, overlap_px,
            has_mask_pixels, feather_px, color_fidelity=color_fidelity,
        )

    def run_global_then_hr_edit(
        self,
        full_rgb: Image.Image,
        mask_full_l: Image.Image,
        prompt: str,
        steps: int,
        guidance_scale: float,
        seed: int | None,
        reference_count: int,
        tile_sides: list[int],
        overlap_px: int,
        global_max_side: int,
        diff_threshold: float,
        dilation_px: int,
        mask_feather_px: int,
        tile_min_coverage: float,
        has_mask_pixels: bool,
        fallback_to_current: bool,
        auto_mask_selection: bool = False,
        user_prompt: str | None = None,
        color_fidelity: bool = True,
        auto_tile_side: bool = False,
    ) -> tuple[Image.Image, list[str], dict]:
        return tiling_selective.run_global_then_hr_edit(
            self,
            full_rgb=full_rgb,
            mask_full_l=mask_full_l,
            prompt=prompt,
            steps=steps,
            guidance_scale=guidance_scale,
            seed=seed,
            reference_count=reference_count,
            tile_sides=tile_sides,
            overlap_px=overlap_px,
            global_max_side=global_max_side,
            diff_threshold=diff_threshold,
            dilation_px=dilation_px,
            mask_feather_px=mask_feather_px,
            tile_min_coverage=tile_min_coverage,
            has_mask_pixels=has_mask_pixels,
            fallback_to_current=fallback_to_current,
            auto_mask_selection=auto_mask_selection,
            user_prompt=user_prompt,
            color_fidelity=color_fidelity,
            auto_tile_side=auto_tile_side,
        )

    def _extract_output_image(self, out) -> Image.Image:
        if hasattr(out, "images") and out.images:
            return out.images[0]
        if isinstance(out, (list, tuple)) and len(out) > 0:
            first = out[0]
            if isinstance(first, list) and first:
                return first[0]
            if isinstance(first, Image.Image):
                return first
        if isinstance(out, Image.Image):
            return out
        raise RuntimeError(f"Format de sortie inattendu du pipeline : {type(out).__name__}")

    def _get_pipe_call_params(self) -> set[str]:
        for target in (self.pipe.__call__, type(self.pipe).__call__):
            try:
                params = set(inspect.signature(target).parameters.keys())
                params.discard("self")
                if params and not (params == {"args", "kwargs"}):
                    return params
            except Exception as exc:
                logger.debug("Signature du pipeline indisponible: %s", exc)
        return {"prompt", "image", "num_inference_steps", "guidance_scale", "width", "height", "generator"}

    def _get_local_fonts(self) -> list[str]:
        candidates = ("Aileron-Regular.otf", "DejaVuSans.ttf")
        for base_dir in dict.fromkeys((getattr(self, "_active_model_dir", MODELS_DIR), MODELS_DIR)):
            fonts_dir = os.path.join(base_dir, "fonts")
            found = [
                os.path.join(fonts_dir, fname)
                for fname in candidates
                if os.path.exists(os.path.join(fonts_dir, fname))
            ]
            if found:
                return found
        return []

    @staticmethod
    def _prompt_embeds_cache_key(
        prompt: str,
        input_image: Image.Image,
        width: int,
        height: int,
        reference_count: int,
        text_encoder_image_size: Any = None,
        mask: Image.Image | None = None,
    ) -> tuple:
        img_hash = hashlib.sha256(input_image.tobytes()).hexdigest()
        # Qwen3-VL voit la zone masquée : un autre masque donne d'autres embeddings.
        mask_hash = hashlib.sha256(mask.tobytes()).hexdigest() if mask is not None else None
        return (
            prompt,
            int(width),
            int(height),
            int(reference_count),
            text_encoder_image_size,
            input_image.size,
            input_image.mode,
            img_hash,
            mask_hash,
        )

    def _text_encoder_images_like_pipeline(self, kwargs: dict, prompt: str):
        """Copies des images telles que `BriaFibo2Pipeline.__call__` les montre à Qwen3-VL.

        Le pipeline recadre les images, y marque la zone masquée et les ramène à
        `text_encoder_image_size` avant `encode_prompt` ; encoder l'image brute donnerait
        d'autres embeddings (sortie différente, mesurée). Renvoie None si ce prétraitement
        ne peut pas être reproduit à l'identique : le pipeline encode alors lui-même.
        """
        pipe = self.pipe
        preprocess = getattr(getattr(pipe, "image_processor", None), "preprocess", None)
        images = kwargs.get("image")
        if not callable(preprocess) or images is None or "width" not in kwargs or "height" not in kwargs:
            return None
        parse_prompt = getattr(pipe, "_parse_prompt", None)
        if callable(parse_prompt):
            caption, _ = parse_prompt(prompt)
            entries = caption.get("text_render") if isinstance(caption, dict) else None
            if any(isinstance(entry, dict) and entry.get("text") for entry in entries or []):
                # Images de texte rendues par le pipeline : non reproduites ici.
                return None
        try:
            default_area = (int(pipe.default_sample_size) * int(pipe.vae_scale_factor)) ** 2
            _, text_encoder_images = preprocess(
                images if isinstance(images, list) else [images],
                height=int(kwargs["height"]),
                width=int(kwargs["width"]),
                mask=kwargs.get("mask"),
                area=default_area,
                text_encoder_image_size=pipe.text_encoder_image_size,
            )
        except Exception as exc:
            logger.debug("Prétraitement Qwen3-VL du pipeline non reproductible: %s", exc)
            return None
        return text_encoder_images

    def _try_apply_cached_prompt_embeds(
        self,
        kwargs: dict,
        accepted: set[str],
        prompt: str,
        input_image: Image.Image,
        width: int,
        height: int,
        reference_count: int,
    ) -> None:
        tuning = getattr(self, "_small_vram_tuning", None)
        cache_enabled = (
            tuning is not None and tuning.enable_prompt_cache
        ) or (
            tuning is None and getattr(self, "_active_legacy_spec", None) is not None
        )
        if (
            not cache_enabled
            or "prompt_embeds" not in accepted
            or not callable(getattr(self.pipe, "encode_prompt", None))
        ):
            return
        cache_key = self._prompt_embeds_cache_key(
            prompt,
            input_image,
            width,
            height,
            reference_count,
            text_encoder_image_size=getattr(
                self.pipe, "text_encoder_image_size", None
            ),
            mask=kwargs.get("mask"),
        )
        cached = self._prompt_embeds_cache.get(cache_key)
        if cached is not None:
            self._prompt_embeds_cache.move_to_end(cache_key)
            kwargs.pop("prompt", None)
            device = torch.device(self.device)
            kwargs["prompt_embeds"] = cached["prompt_embeds"].to(device)
            if (
                "prompt_embeds_mask" in accepted
                and cached.get("prompt_embeds_mask") is not None
            ):
                kwargs["prompt_embeds_mask"] = cached["prompt_embeds_mask"].to(device)
            elif (
                "text_ids" in accepted
                and cached.get("prompt_embeds_mask") is not None
            ):
                kwargs["text_ids"] = cached["prompt_embeds_mask"].to(device)
            self.emit_log("[CACHE PROMPT] Réutilisation des embeddings Qwen3-VL (multi-variante).")
            return
        try:
            encode_sig = inspect.signature(self.pipe.encode_prompt).parameters
            encode_kwargs: dict = {}
            if "prompt" in encode_sig:
                encode_kwargs["prompt"] = prompt
            if "image" in encode_sig:
                text_encoder_images = self._text_encoder_images_like_pipeline(kwargs, prompt)
                if text_encoder_images is None:
                    return
                encode_kwargs["image"] = text_encoder_images
            if "device" in encode_sig:
                encode_kwargs["device"] = torch.device(self.device)
            if not encode_kwargs:
                return
            encoded = self.pipe.encode_prompt(**encode_kwargs)
            embeds = encoded[0] if isinstance(encoded, tuple) else encoded
            embeds_mask = (
                encoded[1]
                if isinstance(encoded, tuple) and len(encoded) > 1
                and isinstance(encoded[1], torch.Tensor)
                else None
            )
            if not isinstance(embeds, torch.Tensor):
                return
            entry = {
                "prompt_embeds": embeds.detach().to("cpu"),
                "prompt_embeds_mask": (
                    embeds_mask.detach().to("cpu") if embeds_mask is not None else None
                ),
            }
            self._prompt_embeds_cache[cache_key] = entry
            while len(self._prompt_embeds_cache) > 2:
                self._prompt_embeds_cache.popitem(last=False)
            kwargs.pop("prompt", None)
            kwargs["prompt_embeds"] = embeds
            if "prompt_embeds_mask" in accepted and embeds_mask is not None:
                kwargs["prompt_embeds_mask"] = embeds_mask
            elif "text_ids" in accepted and embeds_mask is not None:
                kwargs["text_ids"] = embeds_mask
            if self.device == "cuda" and torch.cuda.is_available():
                try:
                    torch.cuda.empty_cache()
                except Exception:
                    pass
        except Exception as exc:
            if self._is_cuda_oom(exc):
                raise
            logger.debug("Cache prompt_embeds ignoré (%s), appel standard conservé.", exc)

    def _call_pipeline_adaptively(
        self,
        prompt: str,
        img_rgb: Image.Image,
        mask_l: Image.Image,
        steps: int,
        guidance_scale: float,
        width: int,
        height: int,
        generator,
        reference_count: int = 1,
        prompt_context: str = "inférence",
    ) -> Image.Image:
        prompt_for_log = str(prompt).replace("\r", "\\r").replace("\n", "\\n")
        self.emit_log(
            f"[FIBO PROMPT | {prompt_context} | {width}x{height}] "
            f"{prompt_for_log}"
        )
        accepted = self._get_pipe_call_params()

        masked_img = self._build_masked_overlay(img_rgb, mask_l)
        has_mask_pixels = bool(np.any(np.array(mask_l, dtype=np.uint8) > 127))

        mask_param_name = None
        for candidate in ("mask_image", "mask", "inpaint_mask", "edit_mask"):
            if candidate in accepted:
                mask_param_name = candidate
                break

        input_image = img_rgb if (mask_param_name or not has_mask_pixels) else masked_img

        kwargs = {}
        if "prompt" in accepted:
            kwargs["prompt"] = prompt

        for img_key in ("image", "input_image", "init_image", "source_image"):
            if img_key in accepted:
                count = max(1, min(4, int(reference_count)))
                kwargs[img_key] = [input_image] * count if count > 1 else input_image
                break

        # Ne passer le masque natif que si l'utilisateur a réellement peint une zone.
        # Un masque entièrement noir indiquerait au pipeline de ne rien modifier lors d'une retouche globale.
        if mask_param_name and has_mask_pixels:
            kwargs[mask_param_name] = mask_l

        if "fonts" in accepted:
            local_fonts = self._get_local_fonts()
            if local_fonts:
                kwargs["fonts"] = local_fonts

        for step_key in ("num_inference_steps", "steps", "num_steps"):
            if step_key in accepted:
                kwargs[step_key] = int(steps)
                break

        for cfg_key in ("guidance_scale", "true_cfg_scale", "cfg_scale"):
            if cfg_key in accepted:
                kwargs[cfg_key] = float(guidance_scale)
                break

        if "width" in accepted:
            kwargs["width"] = int(width)
        if "height" in accepted:
            kwargs["height"] = int(height)
        if "generator" in accepted and generator is not None:
            kwargs["generator"] = generator

        step_timings_ms: list[float] = []
        step_started_at = time.perf_counter()
        if "callback_on_step_end" in accepted:
            def cancel_callback(*_args, **_kwargs):
                nonlocal step_started_at
                step_timings_ms.append(
                    round((time.perf_counter() - step_started_at) * 1000.0, 1)
                )
                step_started_at = time.perf_counter()
                self._check_cancelled()
                return {}

            kwargs["callback_on_step_end"] = cancel_callback
        elif "callback" in accepted:
            def cancel_callback(*_args, **_kwargs):
                nonlocal step_started_at
                step_timings_ms.append(
                    round((time.perf_counter() - step_started_at) * 1000.0, 1)
                )
                step_started_at = time.perf_counter()
                self._check_cancelled()

            kwargs["callback"] = cancel_callback

        def invoke_pipeline():
            with hardware.legacy_cuda_math_context(torch, self._active_legacy_spec):
                try:
                    return self.pipe(**kwargs)
                except TypeError as exc:
                    retry_kwargs = dict(kwargs)
                    changed = False
                    if "prompt_embeds" in retry_kwargs and "prompt_embeds" in str(exc):
                        retry_kwargs.pop("prompt_embeds", None)
                        retry_kwargs.pop("prompt_embeds_mask", None)
                        retry_kwargs.pop("text_ids", None)
                        if "prompt" in accepted:
                            retry_kwargs["prompt"] = prompt
                        changed = True
                    if (
                        "image" in retry_kwargs
                        and isinstance(retry_kwargs["image"], Image.Image)
                        and "list" in str(exc).lower()
                    ):
                        retry_kwargs["image"] = [retry_kwargs["image"]]
                        changed = True
                    for opt_key in ("width", "height", "fonts"):
                        if opt_key in retry_kwargs and opt_key in str(exc):
                            retry_kwargs.pop(opt_key, None)
                            changed = True
                    if not changed:
                        raise
                    return self.pipe(**retry_kwargs)

        with torch.inference_mode():
            self._check_cancelled()
            for attempt in range(2):
                try:
                    prompt_started_at = time.perf_counter()
                    self._try_apply_cached_prompt_embeds(
                        kwargs=kwargs,
                        accepted=accepted,
                        prompt=prompt,
                        input_image=input_image,
                        width=width,
                        height=height,
                        reference_count=max(1, min(4, int(reference_count))),
                    )
                    prompt_prepare_ms = round(
                        (time.perf_counter() - prompt_started_at) * 1000.0, 1
                    )
                    pipeline_started_at = time.perf_counter()
                    step_started_at = pipeline_started_at
                    if self.low_vram_manager is not None:
                        out = self.low_vram_manager.run_pipeline_call(invoke_pipeline)
                    else:
                        out = invoke_pipeline()
                    break
                except Exception as exc:
                    if not self._is_cuda_oom(exc):
                        raise
                    if attempt == 0 and self._relax_vram_cap_after_oom(exc):
                        step_timings_ms.clear()
                        gc.collect()
                        torch.cuda.empty_cache()
                        continue
                    self.log_oom_diagnostics(exc, "la retouche (inférence)")
                    raise
            self._check_cancelled()
            pipeline_ms = round(
                (time.perf_counter() - pipeline_started_at) * 1000.0, 1
            )
            self.last_phase_timings_ms = {
                "prompt_prepare_ms": prompt_prepare_ms,
                "pipeline_ms": pipeline_ms,
                "steps_ms": step_timings_ms,
            }
            self.emit_log(
                f"[TEMPS] prompt={prompt_prepare_ms:.0f} ms | "
                f"pipeline={pipeline_ms:.0f} ms"
                + (
                    f" | étapes={','.join(f'{value:.0f}' for value in step_timings_ms)} ms"
                    if step_timings_ms
                    else ""
                )
            )

        result = self._extract_output_image(out)
        self._reject_degenerate_output(img_rgb, result)
        return result

    @staticmethod
    def _reject_degenerate_output(source: Image.Image, result: Image.Image) -> None:
        """Refuse une sortie entièrement noire pour une entrée qui ne l'est pas.

        Un débordement FP16 (cartes sans BF16) donne des NaN que le VAE décode
        en noir : coller ce patch abîmerait la photo sans aucun message.
        """
        if result.convert("L").getextrema()[1] > 2:
            return
        if source.convert("L").getextrema()[1] <= 16:
            return
        raise RuntimeError(
            "Sortie FIBO invalide (image noire : débordement numérique probable "
            "en FP16). La photo n'a pas été modifiée ; réessayez avec une autre "
            "graine ou une taille de retouche plus petite."
        )

    @serialized_operation
    def edit_image(
        self, image: Image.Image, mask: Image.Image, prompt: str = "", steps: int | None = None, seed: int | None = None, reference_count: int = 1, settings: dict | None = None, resolution_policy: str = "auto"
    ) -> Image.Image:
        try:
            return editing.edit_image(
                self, image, mask, prompt, steps, seed, reference_count, settings,
                resolution_policy,
            )
        finally:
            self._cancel_event.clear()

    def estimate_processing_resolution(
        self,
        image: Image.Image,
        mask: Image.Image,
        settings: dict | None = None,
    ) -> dict:
        plan = self._resolve_processing_plan(image, mask, settings)
        merged_settings = plan["settings"]
        orig_w, orig_h = image.size
        crop_boxes = plan["crop_boxes"]
        adaptive_max_side = plan["adaptive_max_side"]
        regions = []
        needs_confirmation = False
        for x0, y0, x1, y1 in crop_boxes:
            native = (x1 - x0, y1 - y0)
            processed = self._fit_target_dimensions(
                native[0], native[1], adaptive_max_side
            )
            reduced = processed != native
            needs_confirmation = needs_confirmation or reduced
            regions.append({
                "native_size": list(native),
                "processing_size": list(processed),
                "position": [x0, y0],
                "reduced": reduced,
            })
        edit_mode = self._resolve_request_edit_mode(
            merged_settings,
            width=orig_w,
            height=orig_h,
            adaptive_max_side=adaptive_max_side,
            crop_boxes=plan["crop_boxes"],
        )
        effective_settings = dict(merged_settings)
        effective_settings["edit_mode"] = edit_mode
        return {
            "edit_mode": edit_mode,
            "hq_mode": edit_mode == "tiles",
            "vhr_mode": edit_mode == "global_then_hr_tiles",
            "needs_confirmation": needs_confirmation
            and edit_mode == "standard",
            "original_size": [orig_w, orig_h],
            "output_size": [orig_w, orig_h],
            "max_processing_side": adaptive_max_side,
            "global_processing_size": list(
                aligned_resize_dimensions_by_side(
                    orig_w,
                    orig_h,
                    min(
                        plan["max_side"],
                        int(merged_settings["hr_global_max_side"]),
                    ),
                )
            )
            if edit_mode == "global_then_hr_tiles"
            else None,
            "regions": regions,
            **build_resolution_estimate(
                orig_w, orig_h, effective_settings
            ),
        }

    def prepare_edit_resolution(
        self,
        image: Image.Image,
        mask: Image.Image,
        settings: dict | None,
        resolution_policy: str = "auto",
    ) -> tuple[Image.Image, Image.Image, dict, dict]:
        merged_settings = {
            **DEFAULT_SETTINGS,
            **normalize_settings(load_config().get("settings") or {}),
            **normalize_settings(settings),
        }
        mask_l = mask.convert("L").resize(image.size, Image.Resampling.NEAREST)
        has_mask_pixels = bool(
            np.any(np.asarray(mask_l, dtype=np.uint8) > 127)
        )
        total_vram_mb, free_vram_mb = self._query_vram_mb()
        _, _, adaptive_max_side = self._resolve_adaptive_max_side(
            merged_settings, total_vram_mb, free_vram_mb
        )
        crop_boxes, _ = self._compute_smart_crop_boxes(
            orig_w=image.width,
            orig_h=image.height,
            mask_l=mask_l,
            has_mask_pixels=has_mask_pixels,
            padding=int(merged_settings["crop_padding"]),
            feather_px=int(merged_settings["feather_px"]),
        )
        edit_mode = self._resolve_request_edit_mode(
            merged_settings,
            width=image.width,
            height=image.height,
            adaptive_max_side=adaptive_max_side,
            crop_boxes=crop_boxes,
        )
        merged_settings["edit_mode"] = edit_mode
        effective_policy = resolution_policy
        if (
            str(resolution_policy or "auto").strip().lower() == "auto"
            and edit_mode in ("tiles", "global_then_hr_tiles")
        ):
            effective_policy = "tiles"
        estimate = build_resolution_estimate(
            image.width,
            image.height,
            merged_settings,
            explicit_policy=effective_policy,
        )
        if estimate["resolution_decision_required"]:
            raise ResolutionPolicyRequiredError(estimate)

        policy = resolve_resolution_policy(merged_settings, effective_policy)
        if estimate["native_limit_exceeded"] and policy == "resize":
            width, height = estimate["resize_proposal"]
            image = image.resize((width, height), Image.Resampling.LANCZOS)
            mask = mask.convert("L").resize(
                (width, height), Image.Resampling.NEAREST
            )
            estimate["applied_size"] = [width, height]
        elif policy == "tiles":
            if edit_mode == "standard":
                edit_mode = "tiles"
            merged_settings["edit_mode"] = edit_mode
            merged_settings["hq_mode"] = edit_mode == "tiles"
            estimate["applied_size"] = [image.width, image.height]
        else:
            estimate["applied_size"] = [image.width, image.height]
        estimate["applied_policy"] = (
            policy if estimate["native_limit_exceeded"] else "native"
        )
        return image, mask, merged_settings, estimate

    def _molmo_max_memory(self, model_id: str | None = None) -> dict | None:
        """Budget `device_map="auto"` de Molmo borné par le plafond de l'allocateur Lampyre.

        accelerate se base sur la VRAM libre du pilote ; sans borne, il place sur le GPU des
        couches qui dépassent `set_per_process_memory_fraction` (FIBO NF4 résident) et l'OOM
        survient au premier forward au lieu d'un déport propre sur CPU. Les modules déportés
        repassent par le GPU à chaque forward : la plus grosse matrice (embeddings / lm_head)
        doit donc rester disponible en plus du budget.
        """
        if self.device != "cuda" or not torch.cuda.is_available():
            return None
        try:
            free_bytes, _ = hardware.cuda_mem_get_info(torch)
            budget = float(free_bytes)
            if self._vram_cap_mb is not None:
                cap_free = self._vram_cap_mb * (1024 ** 2) - torch.cuda.memory_reserved(0)
                budget = min(budget, cap_free)
            budget -= self._molmo_runtime_headroom_bytes(model_id)
            gpu_budget_mib = int(max(0.0, budget * 0.9) / (1024 ** 2))
            _, ram_available_mb = query_system_ram_mb()
            cpu_budget_mib = int(max(4096.0, ram_available_mb * 0.85))
        except Exception as exc:
            logger.debug("Budget mémoire Molmo indisponible: %s", exc)
            return None
        return {0: f"{gpu_budget_mib}MiB", "cpu": f"{cpu_budget_mib}MiB"}

    @staticmethod
    def _molmo_runtime_headroom_bytes(model_id: str | None) -> float:
        """Matrice vocabulaire x dimension en FP32 (pire cas déporté) + 512 Mo d'activations."""
        activations = 512.0 * (1024 ** 2)
        if not model_id:
            return activations + 2.5 * (1024 ** 3)
        try:
            from transformers import AutoConfig

            config = AutoConfig.from_pretrained(model_id)
            text_config = getattr(config, "text_config", config)
            vocab = int(getattr(text_config, "vocab_size", 0) or 0)
            hidden = int(getattr(text_config, "hidden_size", 0) or 0)
            if vocab > 0 and hidden > 0:
                return activations + float(vocab * hidden * 4)
        except Exception as exc:
            logger.debug("Configuration Molmo indisponible: %s", exc)
        return activations + 2.5 * (1024 ** 3)

    def _load_molmo_encoder(self, encoder_choice: str):
        model_id = assistant.model_id(encoder_choice)
        if self.molmo_model is not None and self.molmo_model_id == model_id:
            return self.molmo_processor, self.molmo_model

        if self.molmo_model is not None:
            self.molmo_model = None
            self.molmo_processor = None
            self.molmo_model_id = None
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        # Fichiers de déport laissés par un modèle précédent ou un arrêt brutal.
        self._clear_molmo_offload()

        try:
            from transformers import AutoModelForImageTextToText, AutoProcessor
        except ImportError as exc:
            raise RuntimeError(
                "Transformers ne fournit pas encore les classes Molmo2 nécessaires. "
                "Installez une version récente de transformers."
            ) from exc

        token = self.resolve_token()
        # transformers >= 5 intègre Molmo2 : le code distant du dépôt (processing_molmo2.py)
        # n'est plus compatible (« Unexpected keyword argument image_use_col_tokens »).
        native = hasattr(transformers_module(), "Molmo2ForConditionalGeneration")
        molmo_dtype = torch.float32
        if torch.cuda.is_available():
            # Molmo2-8B déborde en FP16 (logits NaN → « !!!! ») : BF16 dès qu'il est supporté.
            molmo_dtype = (
                torch.bfloat16
                if self._get_cuda_arch_info().get("bf16_supported")
                else torch.float16
            )
        kwargs = {
            "trust_remote_code": not native,
            "device_map": "auto",
            "dtype": molmo_dtype,
        }
        if native:
            # Les noyaux du Hub (liger-kernels) exigent Triton, absent sous Windows.
            kwargs["use_kernels"] = False
        max_memory = self._molmo_max_memory(model_id)
        if max_memory is not None:
            kwargs["max_memory"] = max_memory
            # Molmo2-8B (~17 Go en FP16) peut dépasser VRAM + RAM libres : accelerate exige
            # alors un dossier de déport disque au lieu d'échouer.
            kwargs["offload_folder"] = MOLMO_OFFLOAD_DIR
        if token:
            kwargs["token"] = token

        self.emit_log(
            f"[AIDE PROMPT] Chargement de {model_id} "
            f"({'implémentation transformers native' if native else 'code distant'})..."
        )
        processor = AutoProcessor.from_pretrained(
            model_id, trust_remote_code=not native, token=token
        )
        try:
            model = AutoModelForImageTextToText.from_pretrained(model_id, **kwargs)
        except TypeError:
            kwargs.pop("dtype", None)
            kwargs["torch_dtype"] = molmo_dtype
            model = AutoModelForImageTextToText.from_pretrained(model_id, **kwargs)

        model.eval()
        self.molmo_processor = processor
        self.molmo_model = model
        self.molmo_model_id = model_id
        return processor, model

    def _describe_with_molmo(
        self,
        vis_img: Image.Image,
        region_label: str,
        instruction: str,
        encoder_choice: str,
        t0: float,
        max_new_tokens: int,
    ) -> dict:
        processor, model = self._load_molmo_encoder(encoder_choice)
        messages = [{
            "role": "user",
            "content": [
                {"type": "image", "image": vis_img},
                {"type": "text", "text": instruction},
            ],
        }]

        self.emit_log(
            f"[AIDE PROMPT] Analyse Molmo2 sur {region_label} "
            f"({vis_img.width}x{vis_img.height}px)..."
        )
        inputs = processor.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_tensors="pt",
            return_dict=True,
        )
        target_dev = getattr(model, "device", torch.device("cuda" if torch.cuda.is_available() else "cpu"))
        inputs = {key: value.to(target_dev) for key, value in inputs.items()}

        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        with torch.inference_mode():
            generated_ids = model.generate(
                **inputs,
                max_new_tokens=assistant.bounded_token_count(max_new_tokens),
                do_sample=False,
            )
        prompt_length = inputs["input_ids"].size(1)
        generated_tokens = generated_ids[0, prompt_length:]
        extracted = assistant.clean_generated_text(
            processor.tokenizer.decode(
                generated_tokens, skip_special_tokens=True
            )
        )

        duration_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        peak_mb = None
        if torch.cuda.is_available():
            peak_mb = round(torch.cuda.max_memory_allocated() / (1024 ** 2), 1)

        self.emit_log(f"[AIDE PROMPT OK] Extrait avec Molmo2 en {duration_ms / 1000.0:.1f}s : {extracted}")
        return {
            "extracted_prompt": extracted,
            "region": region_label,
            "duration_ms": duration_ms,
            "peak_vram_mb": peak_mb,
        }

    def _generate_assistant_text_with_molmo(
        self,
        instruction: str,
        vis_img: Image.Image | None,
        encoder_choice: str,
        max_new_tokens: int,
    ) -> str:
        processor, model = self._load_molmo_encoder(encoder_choice)
        content = []
        if vis_img is not None:
            content.append({"type": "image", "image": vis_img})
        content.append({"type": "text", "text": instruction})
        messages = [{"role": "user", "content": content}]
        self.emit_log("[AIDE PROMPT] Amélioration du prompt avec Molmo2...")

        inputs = processor.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_tensors="pt",
            return_dict=True,
        )
        target_dev = getattr(
            model,
            "device",
            torch.device("cuda" if torch.cuda.is_available() else "cpu"),
        )
        inputs = {key: value.to(target_dev) for key, value in inputs.items()}
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        with torch.inference_mode():
            generated_ids = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
            )
        prompt_length = inputs["input_ids"].size(1)
        generated_tokens = generated_ids[0, prompt_length:]
        return assistant.clean_generated_text(
            processor.tokenizer.decode(generated_tokens, skip_special_tokens=True)
        )

    @staticmethod
    def _qwen_stop_token_ids(text_encoder, processor) -> set[int]:
        """Fins de tour Qwen3-VL : `<|im_end|>` et `<|endoftext|>` (generation_config en liste deux)."""
        tokenizer = getattr(processor, "tokenizer", None)
        candidates: list[Any] = [getattr(tokenizer, "eos_token_id", None)]
        configured = getattr(
            getattr(text_encoder, "generation_config", None), "eos_token_id", None
        )
        candidates += list(configured) if isinstance(configured, (list, tuple)) else [configured]
        convert = getattr(tokenizer, "convert_tokens_to_ids", None)
        if callable(convert):
            for token in ("<|im_end|>", "<|endoftext|>"):
                try:
                    candidates.append(convert(token))
                except Exception as exc:
                    logger.debug("Jeton %s introuvable: %s", token, exc)
        unknown = getattr(tokenizer, "unk_token_id", None)
        return {
            int(value)
            for value in candidates
            if isinstance(value, int) and value >= 0 and value != unknown
        }

    def _run_qwen_decode(
        self,
        text_encoder,
        processor,
        inputs,
        max_new_tokens: int,
        stop_text: str | None = None,
    ) -> str:
        """Décodage Qwen3-VL ; un OOM réduit les couches résidentes au lieu d'échouer.

        La réduction est conservée jusqu'au prochain chargement : la fragmentation qui
        l'a provoquée persiste d'un appel à l'autre.
        """
        streamer = getattr(text_encoder, "_lampyre_qwen_streamer", None)
        if getattr(self, "_qwen_full_residency", False):
            return self._run_qwen_decode_once(
                text_encoder, processor, inputs, max_new_tokens, stop_text, 0.0
            )
        for attempt in range(QWEN_OOM_MAX_RETRIES + 1):
            budget_mb = max(
                0.0,
                self._qwen_residency_budget_mb()
                - getattr(self, "_qwen_residency_reduction_mb", 0.0),
            )
            try:
                return self._run_qwen_decode_once(
                    text_encoder, processor, inputs, max_new_tokens, stop_text, budget_mb
                )
            except Exception as exc:
                if (
                    not self._is_cuda_oom(exc)
                    or streamer is None
                    or budget_mb <= 0
                    or attempt == QWEN_OOM_MAX_RETRIES
                ):
                    raise
                self._qwen_residency_reduction_mb = (
                    getattr(self, "_qwen_residency_reduction_mb", 0.0)
                    + QWEN_OOM_REDUCTION_STEP_MB
                )
                self.flush_vram("OOM Qwen3-VL : moins de couches résidentes")
                self.emit_log(
                    "[AIDE PROMPT] Mémoire GPU insuffisante : nouvel essai avec "
                    f"{QWEN_OOM_REDUCTION_STEP_MB:.0f} Mo de couches Qwen3-VL résidentes en moins."
                )
        raise RuntimeError("Décodage Qwen3-VL impossible.")

    def _run_qwen_decode_once(
        self,
        text_encoder,
        processor,
        inputs,
        max_new_tokens: int,
        stop_text: str | None,
        qwen_resident_vram_mb: float,
    ) -> str:
        """Décodage glouton de Qwen3-VL avec arrêt anticipé et chronométrage par phase."""
        try:
            te_params = set(inspect.signature(text_encoder.forward).parameters.keys())
        except Exception as exc:
            logger.debug(
                "Signature du text encoder indisponible; cache utilisé: %s",
                exc,
            )
            te_params = set()
        cache_kw = (
            "past_key_values" if "past_key_values" in te_params else "cache"
        )
        stop_ids = self._qwen_stop_token_ids(text_encoder, processor)
        tokenizer = processor.tokenizer
        generated_ids: list[int] = []
        stop_reason = "limit"

        legacy_spec = getattr(self, "_active_legacy_spec", None)
        qwen_streamer = getattr(text_encoder, "_lampyre_qwen_streamer", None)
        residency_ctx = (
            qwen_streamer.temporary_vram_residency(qwen_resident_vram_mb)
            if (qwen_resident_vram_mb > 0 and qwen_streamer is not None)
            else hardware.nullcontext(0)
        )
        started = time.perf_counter()
        with (
            torch.inference_mode(),
            hardware.legacy_cuda_math_context(torch, legacy_spec),
            residency_ctx as resident_count,
        ):
            residency_ms = (time.perf_counter() - started) * 1000.0
            if resident_count:
                self.emit_log(
                    f"[AIDE PROMPT] {resident_count}/{len(qwen_streamer.layers)} "
                    "couche(s) Qwen3-VL résidentes en VRAM."
                )
            prefill_started = time.perf_counter()
            prefill_kwargs = {"use_cache": True}
            if "logits_to_keep" in te_params:
                # Seul le dernier token sert : évite des logits (séquence × 152k) en VRAM.
                prefill_kwargs["logits_to_keep"] = 1
            out = text_encoder(**inputs, **prefill_kwargs)
            past = (
                out.cache
                if hasattr(out, "cache")
                else getattr(out, "past_key_values", None)
            )
            next_tok = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
            tok_id = int(next_tok.item())
            prefill_ms = (time.perf_counter() - prefill_started) * 1000.0
            decode_started = time.perf_counter()
            for _ in range(max_new_tokens):
                if tok_id in stop_ids:
                    stop_reason = "eos"
                    break
                generated_ids.append(tok_id)
                if stop_text and stop_text in tokenizer.decode(
                    generated_ids[-24:], skip_special_tokens=False
                ):
                    stop_reason = "marker"
                    break
                step_kwargs = {"input_ids": next_tok, "use_cache": True}
                if past is not None:
                    step_kwargs[cache_kw] = past
                out = text_encoder(**step_kwargs)
                past = (
                    out.cache
                    if hasattr(out, "cache")
                    else getattr(out, "past_key_values", None)
                )
                next_tok = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
                tok_id = int(next_tok.item())
            decode_ms = (time.perf_counter() - decode_started) * 1000.0

        tokens = len(generated_ids)
        tokens_per_s = tokens / (decode_ms / 1000.0) if decode_ms > 0 else 0.0
        self.last_assistant_timings_ms = {
            "residency_ms": round(residency_ms, 1),
            "prefill_ms": round(prefill_ms, 1),
            "decode_ms": round(decode_ms, 1),
            "tokens": tokens,
            "tokens_per_s": round(tokens_per_s, 2),
            "stop": stop_reason,
            "resident_layers": int(resident_count or 0),
            "placement": (
                "pipeline, FIBO cédé"
                if getattr(self, "_qwen_full_residency", False)
                else self.prompt_encoder_status()["placement"]
            ),
        }
        self.emit_log(
            f"[AIDE PROMPT] Préremplissage {prefill_ms / 1000.0:.1f}s | "
            f"{tokens} token(s) en {decode_ms / 1000.0:.1f}s ({tokens_per_s:.1f} tok/s) | "
            f"arrêt={stop_reason} | Qwen3-VL {self.last_assistant_timings_ms['placement']}."
        )
        return assistant.clean_generated_text(
            tokenizer.decode(generated_ids, skip_special_tokens=True)
        )

    def _generate_assistant_text_with_qwen(
        self,
        instruction: str,
        vis_img: Image.Image | None,
        max_new_tokens: int,
        stop_text: str | None = None,
    ) -> str:
        te, proc = self._qwen_components()
        if te is None or proc is None:
            raise RuntimeError(
                "L'encodeur vision-langage (Qwen3-VL) n'est pas disponible dans le pipeline."
            )

        image_prefix = (
            "<|vision_start|><|image_pad|><|vision_end|>"
            if vis_img is not None
            else ""
        )
        prompt_txt = (
            "<|im_start|>user\n"
            f"{image_prefix}{instruction}"
            "<|im_end|>\n<|im_start|>assistant\n"
        )
        processor_kwargs = {"text": [prompt_txt], "return_tensors": "pt"}
        if vis_img is not None:
            processor_kwargs["images"] = [vis_img]
        target_dev = (
            "cuda" if (self.device == "cuda" and torch.cuda.is_available()) else "cpu"
        )
        self.emit_log("[AIDE PROMPT] Amélioration du prompt avec Qwen3-VL...")
        if target_dev == "cuda":
            try:
                torch.cuda.reset_peak_memory_stats()
            except Exception as exc:
                logger.debug("Réinitialisation CUDA indisponible: %s", exc)

        inputs = proc(**processor_kwargs).to(target_dev)
        return self._run_qwen_decode(te, proc, inputs, max_new_tokens, stop_text)

    def _remember_edit_instruction(self, prompt: str, instruction: str) -> None:
        cache = getattr(self, "_edit_instruction_cache", None)
        if cache is None:
            cache = self._edit_instruction_cache = OrderedDict()
        key = assistant.instruction_cache_key(prompt)
        cache[key] = instruction
        cache.move_to_end(key)
        while len(cache) > 32:
            cache.popitem(last=False)

    def _cached_edit_instruction(self, prompt: str) -> str | None:
        cache = getattr(self, "_edit_instruction_cache", None)
        if not cache:
            return None
        return cache.get(assistant.instruction_cache_key(prompt))

    @staticmethod
    def _module_mb(module) -> float:
        return sum(
            int(parameter.numel()) * int(parameter.element_size())
            for parameter in module.parameters()
        ) / (1024 ** 2)

    def _fibo_vram_yield_plan(self, text_encoder) -> tuple[list, float] | None:
        """Blocs du transformer FIBO à céder à Qwen3-VL, ou None si l'échange est impossible.

        Seuls les blocs nécessaires pour garder Qwen3-VL entier en VRAM (avec sa marge)
        passent en RAM : la RAM libre limite ce déplacement sur les machines modestes.
        Exige un transformer dense résident (pas NF4/INT8 ni gestionnaire Low-VRAM) et
        Qwen3-VL offloadé par nos hooks.
        """
        transformer = getattr(self.pipe, "transformer", None) if self.pipe is not None else None
        if (
            self.device != "cuda"
            or transformer is None
            or text_encoder is None
            or self.low_vram_manager is not None
            or self._transformer_placement_applied != "resident"
            or getattr(text_encoder, "_lampyre_offload_registry", None) is None
            or bool(getattr(transformer, "is_loaded_in_4bit", False))
            or bool(getattr(transformer, "is_loaded_in_8bit", False))
            or not torch.cuda.is_available()
        ):
            return None
        blocks: list = []
        for name in ("layers", "transformer_blocks", "single_transformer_blocks"):
            container = getattr(transformer, name, None)
            if isinstance(container, torch.nn.ModuleList):
                blocks.extend(container)
        if not blocks:
            return None
        deficit_mb = (
            self._module_mb(text_encoder)
            + QWEN_RESIDENCY_HEADROOM_MB
            - self._available_vram_mb()
        )
        if deficit_mb <= 0:
            return [], 0.0
        selected: list = []
        moved_mb = 0.0
        for block in reversed(blocks):
            if moved_mb >= deficit_mb:
                break
            selected.append(block)
            moved_mb += self._module_mb(block)
        if moved_mb < deficit_mb:
            return None
        _, ram_available_mb = query_system_ram_mb()
        if ram_available_mb < moved_mb + ASSISTANT_RAM_MARGIN_MB:
            self.emit_log(
                f"[AIDE PROMPT] RAM libre insuffisante ({ram_available_mb:.0f} Mo) pour céder "
                f"{moved_mb:.0f} Mo de VRAM de FIBO : Qwen3-VL reste streamé."
            )
            return None
        return selected, moved_mb

    @contextmanager
    def _assistant_vram_session(self, text_encoder):
        """Pendant l'assistant, FIBO cède les blocs nécessaires : Qwen3-VL tourne entier sur
        le GPU au lieu de transférer ~6 Go par le PCIe à chaque token. FIBO les récupère
        à la sortie."""
        plan = (
            self._fibo_vram_yield_plan(text_encoder)
            if not getattr(self, "_qwen_full_residency", False)
            else None
        )
        if plan is None:
            yield False
            return
        blocks, moved_mb = plan
        cuda_device = torch.device("cuda")
        started = time.perf_counter()
        moved: list = []
        try:
            for block in blocks:
                block.to(torch.device("cpu"))
                moved.append(block)
            if moved:
                self.flush_vram("blocs FIBO cédés à Qwen3-VL")
            with offload.full_vram_residency(text_encoder, cuda_device) as resident_count:
                self._qwen_full_residency = True
                self.emit_log(
                    f"[AIDE PROMPT] Qwen3-VL entier sur le GPU ({resident_count} couches) ; "
                    f"FIBO a cédé {len(moved)} bloc(s) ({moved_mb:.0f} Mo en RAM) en "
                    f"{time.perf_counter() - started:.1f}s."
                )
                yield True
        finally:
            self._qwen_full_residency = False
            if moved:
                self.flush_vram("Qwen3-VL rendu à la RAM")
                restore_started = time.perf_counter()
                try:
                    for block in moved:
                        block.to(cuda_device)
                    self.emit_log(
                        f"[AIDE PROMPT] Blocs FIBO de retour en VRAM en "
                        f"{time.perf_counter() - restore_started:.1f}s."
                    )
                except Exception as exc:
                    logger.error("Retour des blocs FIBO en VRAM impossible", exc_info=True)
                    self.emit_log(
                        f"[AIDE PROMPT] Retour de FIBO en VRAM impossible ({exc}) ; "
                        "le moteur sera rechargé à la prochaine retouche."
                    )
                    self.unload_model()

    def condense_edit_prompt(
        self,
        prompt: str,
        image: Image.Image,
        mask: Image.Image | None = None,
    ) -> str | None:
        """Reformule un long prompt libre en instruction courte pour FIBO.

        Retourne ``None`` (prompt conservé) si la reformulation est impossible.
        """
        if not assistant.should_condense_prompt(prompt):
            return None
        prepared = self._cached_edit_instruction(prompt)
        if prepared:
            self.emit_log(
                "[PROMPT] Instruction courte préparée par l'assistant réutilisée "
                f"(aucune passe Qwen3-VL supplémentaire) : « {prepared} »"
            )
            return prepared
        if not self.is_prompt_encoder_ready():
            return None
        vis_img = image.convert("RGB")
        if mask is not None:
            bbox = mask.convert("L").point(
                lambda value: 255 if value >= 128 else 0
            ).getbbox()
            if bbox is not None:
                vis_img = vis_img.crop(bbox)
        vis_img.thumbnail(
            (PROMPT_CONTEXT_MAX_SIDE, PROMPT_CONTEXT_MAX_SIDE),
            Image.Resampling.LANCZOS,
        )
        try:
            generated = self._generate_assistant_text_with_qwen(
                instruction=assistant.condense_instruction(prompt),
                vis_img=vis_img,
                max_new_tokens=64,
            )
        except InterruptedError:
            raise
        except Exception as exc:
            if self._is_cuda_oom(exc):
                self.flush_vram("reformulation du prompt")
            self.emit_log(
                f"[PROMPT] Reformulation indisponible ({exc}) ; prompt d'origine conservé."
            )
            return None
        condensed = assistant.parse_condensed_prompt(generated)
        if condensed is None:
            self.emit_log("[PROMPT] Reformulation invalide ; prompt d'origine conservé.")
        return condensed

    @serialized_operation
    def enhance_prompt(
        self,
        prompt: str,
        mode: str = "detailed",
        language: str = "fr",
        image: Image.Image | None = None,
        mask: Image.Image | None = None,
        max_new_tokens: int | None = None,
        settings: dict | None = None,
    ) -> dict:
        """Analyse et améliore un prompt de retouche avec ou sans contexte visuel."""
        clean_prompt = (prompt or "").strip()
        if not clean_prompt:
            raise ValueError("Veuillez saisir un prompt à améliorer.")
        normalized_mode = (mode or "").strip().lower()
        if normalized_mode not in ("detailed", "json"):
            raise ValueError("Le mode d'amélioration doit être 'detailed' ou 'json'.")
        if normalized_mode == "json" and image is None:
            raise ValueError(
                "Une image est requise pour transformer le prompt en JSON."
            )

        started = time.perf_counter()
        encoder_choice = normalize_settings(settings).get(
            "prompt_encoder", "qwen3-vl"
        )
        self._ensure_assistant_encoder(encoder_choice, settings)
        vis_img = None
        context_label = "texte seul"
        if image is not None:
            full_rgb = image.convert("RGB")
            bbox = None
            if mask is not None:
                mask_l = mask.convert("L").resize(
                    full_rgb.size, Image.Resampling.NEAREST
                )
                bbox = mask_l.point(lambda value: 255 if value >= 128 else 0).getbbox()
            if bbox is not None:
                vis_img = full_rgb.crop(bbox)
                context_label = "crop masqué"
            else:
                vis_img = full_rgb.copy()
                context_label = "image complète"
            context_side = self._resolve_text_encoder_image_size(
                PROMPT_CONTEXT_MAX_SIDE,
                upper_bound=PROMPT_CONTEXT_MAX_SIDE,
            )
            vis_img.thumbnail(
                (context_side, context_side),
                Image.Resampling.LANCZOS,
            )

        has_image = vis_img is not None
        instruction = assistant.enhance_instruction(
            clean_prompt,
            mode=normalized_mode,
            language=language,
            has_image=has_image,
        )
        token_limit = assistant.bounded_enhance_token_count(
            max_new_tokens, normalized_mode
        )

        try:
            if encoder_choice.startswith("molmo2"):
                generated = self._generate_assistant_text_with_molmo(
                    instruction=instruction,
                    vis_img=vis_img,
                    encoder_choice=encoder_choice,
                    max_new_tokens=token_limit,
                )
                enhance_timings = None
                parsed = assistant.parse_enhancement_output(generated, normalized_mode)
            else:
                with self._assistant_vram_session(self._qwen_components()[0]):
                    generated = self._generate_assistant_text_with_qwen(
                        instruction=instruction,
                        vis_img=vis_img,
                        max_new_tokens=token_limit,
                        stop_text=assistant.enhance_stop_marker(normalized_mode),
                    )
                    enhance_timings = getattr(self, "last_assistant_timings_ms", None)
                    parsed = assistant.parse_enhancement_output(generated, normalized_mode)
                    if normalized_mode == "detailed" and has_image:
                        self._prepare_edit_instruction(parsed["enhanced_prompt"], vis_img)
            if normalized_mode == "json" and not parsed["valid_json"]:
                raise ValueError(
                    "Le modèle n'a pas renvoyé un JSON valide. Veuillez relancer l'amélioration."
                )
            duration_ms = round((time.perf_counter() - started) * 1000.0, 1)
            self.emit_log(
                f"[AIDE PROMPT OK] Prompt amélioré en mode {normalized_mode} "
                f"({context_label}) en {duration_ms / 1000.0:.1f}s."
            )
            return {
                **parsed,
                "duration_ms": duration_ms,
                "timings_ms": enhance_timings,
            }
        finally:
            self.flush_vram("fin amélioration du prompt")

    def _prepare_edit_instruction(self, prompt: str, vis_img: Image.Image) -> None:
        """Reformule le prompt amélioré tant que Qwen3-VL est chargé, pour que la retouche
        FIBO n'ait pas à relancer Qwen3-VL. Même consigne que `condense_edit_prompt`."""
        if not assistant.should_condense_prompt(prompt) or self._cached_edit_instruction(prompt):
            return
        started = time.perf_counter()
        try:
            generated = self._generate_assistant_text_with_qwen(
                instruction=assistant.condense_instruction(prompt),
                vis_img=vis_img,
                max_new_tokens=64,
            )
        except InterruptedError:
            raise
        except Exception as exc:
            if self._is_cuda_oom(exc):
                self.flush_vram("préparation de l'instruction courte")
            self.emit_log(
                f"[PROMPT] Instruction courte non préparée ({exc}) ; "
                "elle sera calculée à la retouche."
            )
            return
        condensed = assistant.parse_condensed_prompt(generated)
        if condensed is None:
            return
        self._remember_edit_instruction(prompt, condensed)
        self.emit_log(
            f"[PROMPT] Instruction courte préparée pour FIBO en "
            f"{time.perf_counter() - started:.1f}s : « {condensed} »"
        )

    def _ensure_assistant_encoder(self, encoder_choice: str, settings: dict | None) -> None:
        """Qwen3-VL seul suffit à l'assistant : FIBO n'est chargé que si c'est impossible."""
        if self.pipe is not None:
            return
        if encoder_choice.startswith("molmo2"):
            self.load_model(settings=settings)
            return
        if not self.is_prompt_encoder_ready() and not self.load_prompt_encoder(
            settings=settings
        ):
            self.load_model(settings=settings)

    @serialized_operation
    def describe_masked_region(
        self,
        image: Image.Image,
        mask: Image.Image | None = None,
        language: str = "fr",
        max_new_tokens: int = 48,
        settings: dict | None = None,
    ) -> dict:
        """Extrait un prompt descriptif uniquement à partir du crop de la zone masquée."""
        t0 = time.perf_counter()
        encoder_choice = normalize_settings(settings).get("prompt_encoder", "qwen3-vl")
        self._ensure_assistant_encoder(encoder_choice, settings)

        orig_w, orig_h = image.size
        full_rgb = image.convert("RGB")

        bbox = None
        if mask is not None:
            mask_full_l = mask.convert("L").resize((orig_w, orig_h), Image.Resampling.NEAREST)
            binary_mask = mask_full_l.point(lambda v: 255 if v >= 128 else 0)
            bbox = binary_mask.getbbox()

        if bbox is not None:
            mx0, my0, mx1, my1 = bbox
            vis_img = full_rgb.crop((mx0, my0, mx1, my1))
            region_label = f"Crop exact {mx1 - mx0}x{my1 - my0}px @ ({mx0},{my0})"
        else:
            vis_img = full_rgb.copy()
            region_label = f"Crop envoyé {orig_w}x{orig_h}px"

        vis_img.thumbnail((384, 384), Image.Resampling.LANCZOS)

        instruction = assistant.description_instruction(language)

        if encoder_choice.startswith("molmo2"):
            return self._describe_with_molmo(
                vis_img=vis_img,
                region_label=region_label,
                instruction=instruction,
                encoder_choice=encoder_choice,
                t0=t0,
                max_new_tokens=max_new_tokens,
            )

        te, proc = self._qwen_components()
        if te is None or proc is None:
            raise RuntimeError("L'encodeur vision-langage (Qwen3-VL) n'est pas disponible dans le pipeline.")

        prompt_txt = (
            "<|im_start|>user\n"
            "<|vision_start|><|image_pad|><|vision_end|>"
            f"{instruction}"
            "<|im_end|>\n<|im_start|>assistant\n"
        )

        self.emit_log(f"[AIDE PROMPT] Analyse Qwen3-VL sur {region_label} ({vis_img.width}x{vis_img.height}px)...")
        target_dev = "cuda" if (self.device == "cuda" and torch.cuda.is_available()) else "cpu"
        if target_dev == "cuda":
            try:
                torch.cuda.reset_peak_memory_stats()
            except Exception as exc:
                logger.debug("Réinitialisation CUDA indisponible: %s", exc)

        inputs = proc(text=[prompt_txt], images=[vis_img], return_tensors="pt").to(target_dev)
        with self._assistant_vram_session(te):
            extracted = self._run_qwen_decode(
                te, proc, inputs, assistant.bounded_token_count(max_new_tokens)
            )

        duration_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        peak_mb = None
        if target_dev == "cuda":
            try:
                peak_mb = round(torch.cuda.max_memory_allocated() / (1024 ** 2), 1)
            except Exception as exc:
                logger.debug("Lecture du pic VRAM assistant impossible: %s", exc)

        self.emit_log(f"[AIDE PROMPT OK] Extrait en {duration_ms / 1000.0:.1f}s : {extracted}")
        self.flush_vram("fin extraction prompt")
        return {
            "extracted_prompt": extracted,
            "region": region_label,
            "duration_ms": duration_ms,
            "peak_vram_mb": peak_mb,
        }

