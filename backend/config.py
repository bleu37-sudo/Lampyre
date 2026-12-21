import json
import logging
import os
import tempfile
import threading
from typing import Any

from backend.low_vram.config import (
    LOW_VRAM_DEFAULTS,
    normalize_low_vram_settings,
)

logger = logging.getLogger("LampyreConfig")

if os.environ.get("LAMPYRE_USER_DATA"):
    DATA_DIR = os.environ["LAMPYRE_USER_DATA"]
else:
    DATA_DIR = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "data",
    )

CONFIG_PATH = os.path.join(DATA_DIR, "config.json")

DEFAULT_SETTINGS: dict[str, Any] = {
    "vram_profile": "auto",
    "model_variant": "official",
    "transformer_nf4_cache": "auto",
    "legacy_gtx_optimizations": "auto",
    "small_vram_optimizations": "auto",
    "transformer_weight_format": "auto",
    "transformer_pinning": "auto",
    "transformer_placement": "auto",
    "prompt_encoder": "qwen3-vl",
    "edit_mode": "standard",
    "max_edit_side": 0,
    "crop_padding": 64,
    "feather_px": 12,
    "steps": 4,
    "guidance_scale": 1.0,
    "seed": None,
    "auto_unload_idle": False,
    "completion_sound": True,
    "hq_mode": False,
    "hq_tile_side": 0,
    "hq_overlap_px": 96,
    "hq_tile_batch_size": 1,
    "hq_fallback_to_current": True,
    "hr_auto_enabled": False,
    "hr_auto_threshold_mp": 16.0,
    "hr_global_max_side": 1024,
    "hr_diff_threshold": 24.0,
    "hr_dilation_px": 16,
    "hr_feather_px": 20,
    "hr_tile_min_coverage": 0.01,
    "hr_mask_selection_auto": True,
    "prompt_condense": True,
    # Fidélité colorimétrique : dominante de la retouche retirée et consigne
    # de préservation des couleurs ajoutée au prompt (hors retouche globale
    # de la couleur ou de la lumière).
    "color_fidelity": True,
    **LOW_VRAM_DEFAULTS,
}

LEGACY_HQ_SETTINGS = {
    "full_resolution_mode": "hq_mode",
    "lowvram_tile_side": "hq_tile_side",
    "lowvram_overlap_px": "hq_overlap_px",
    "lowvram_tile_batch_size": "hq_tile_batch_size",
    "lowvram_fallback_to_current": "hq_fallback_to_current",
}
HQ_OVERLAP_CHOICES = (64, 96, 128)
EDIT_MODES = ("standard", "tiles", "global_then_hr_tiles")
# Choix du masque propre à chaque utilisateur, transmis avec chaque retouche
# et jamais enregistré dans config.json.
MASK_MODES = ("auto", "semi_auto", "manual")
MODEL_VARIANTS = ("official", "hybrid_nf4", "full_nf4")
HR_SETTING_ALIASES = {
    "auto_hr_enabled": "hr_auto_enabled",
    "auto_hr_threshold_mp": "hr_auto_threshold_mp",
    "global_edit_max_side": "hr_global_max_side",
    "global_max_side": "hr_global_max_side",
    "diff_threshold": "hr_diff_threshold",
    "diff_dilation_px": "hr_dilation_px",
    "dilation_radius": "hr_dilation_px",
    "diff_feather_px": "hr_feather_px",
    "feathering": "hr_feather_px",
    "tile_min_coverage": "hr_tile_min_coverage",
}

_config_lock = threading.RLock()
_cached_config: dict[str, Any] | None = None
_cached_mtime_ns: int | None = None


def _number(
    value: Any,
    key: str,
    *,
    minimum: float,
    maximum: float,
    integer: bool,
):
    fallback = DEFAULT_SETTINGS[key]
    if isinstance(value, bool):
        return fallback
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return fallback
    if not (minimum <= parsed <= maximum):
        return fallback
    if integer:
        return int(round(parsed))
    return float(parsed)


def _boolean(value: Any, key: str) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, int) and value in (0, 1):
        return bool(value)
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in ("true", "1", "yes", "on"):
            return True
        if lowered in ("false", "0", "no", "off"):
            return False
    return DEFAULT_SETTINGS[key]


def normalize_settings(settings: dict | None) -> dict[str, Any]:
    source = dict(settings) if isinstance(settings, dict) else {}
    for legacy_key, new_key in LEGACY_HQ_SETTINGS.items():
        if new_key not in source and legacy_key in source:
            source[new_key] = source[legacy_key]
        source.pop(legacy_key, None)
    for alias, canonical in HR_SETTING_ALIASES.items():
        if canonical not in source and alias in source:
            source[canonical] = source[alias]
        source.pop(alias, None)

    normalized: dict[str, Any] = {}
    if "vram_profile" in source:
        value = str(source["vram_profile"]).strip().lower()
        normalized["vram_profile"] = (
            value if value in ("auto", "6gb", "8gb", "12gb", "16gb", "24gb", "high") else "auto"
        )
    if "model_variant" in source:
        value = str(source["model_variant"]).strip().lower()
        normalized["model_variant"] = (
            value if value in MODEL_VARIANTS else DEFAULT_SETTINGS["model_variant"]
        )
    if "transformer_nf4_cache" in source:
        value = str(source["transformer_nf4_cache"]).strip().lower()
        normalized["transformer_nf4_cache"] = (
            value if value in ("auto", "off") else "auto"
        )
    if "legacy_gtx_optimizations" in source:
        value = str(source["legacy_gtx_optimizations"]).strip().lower()
        normalized["legacy_gtx_optimizations"] = (
            value if value in ("auto", "off") else "auto"
        )
    if "small_vram_optimizations" in source:
        value = str(source["small_vram_optimizations"]).strip().lower()
        normalized["small_vram_optimizations"] = (
            value if value in ("auto", "off") else "auto"
        )
    if "transformer_weight_format" in source:
        value = str(source["transformer_weight_format"]).strip().lower()
        normalized["transformer_weight_format"] = (
            value
            if value in ("auto", "native", "fp8_storage", "int8_wo", "nf4")
            else "auto"
        )
    if "transformer_pinning" in source:
        value = str(source["transformer_pinning"]).strip().lower()
        normalized["transformer_pinning"] = (
            value
            if value in ("auto", "prepin", "partial", "off")
            else "auto"
        )
    if "transformer_placement" in source:
        value = str(source["transformer_placement"]).strip().lower()
        normalized["transformer_placement"] = (
            value
            if value in ("auto", "stream", "resident")
            else "auto"
        )
    if "prompt_encoder" in source:
        value = str(source["prompt_encoder"]).strip().lower()
        normalized["prompt_encoder"] = (
            value if value in ("qwen3-vl", "molmo2-4b", "molmo2-8b") else "qwen3-vl"
        )
    if "edit_mode" in source:
        value = str(source["edit_mode"]).strip().lower()
        aliases = {
            "tiled": "tiles",
            "tile": "tiles",
            "global_hr_tiles": "global_then_hr_tiles",
            "vhr": "global_then_hr_tiles",
        }
        value = aliases.get(value, value)
        normalized["edit_mode"] = (
            value if value in EDIT_MODES else DEFAULT_SETTINGS["edit_mode"]
        )
    elif "hq_mode" in source and _boolean(
        source["hq_mode"], "hq_mode"
    ):
        normalized["edit_mode"] = "tiles"
    for key, minimum, maximum in (
        ("max_edit_side", 0, 4096),
        ("crop_padding", 0, 512),
        ("feather_px", 0, 96),
        ("steps", 2, 12),
        ("hq_tile_side", 0, 4096),
        ("hq_tile_batch_size", 1, 8),
        ("hr_global_max_side", 512, 2048),
        ("hr_dilation_px", 0, 64),
        ("hr_feather_px", 0, 64),
    ):
        if key in source:
            normalized[key] = _number(
                source[key], key, minimum=minimum, maximum=maximum, integer=True
            )
    if "hq_overlap_px" in source:
        overlap = _number(
            source["hq_overlap_px"],
            "hq_overlap_px",
            minimum=0,
            maximum=512,
            integer=True,
        )
        normalized["hq_overlap_px"] = min(
            HQ_OVERLAP_CHOICES, key=lambda allowed: abs(allowed - overlap)
        )
    if "guidance_scale" in source:
        normalized["guidance_scale"] = _number(
            source["guidance_scale"],
            "guidance_scale",
            minimum=0.0,
            maximum=20.0,
            integer=False,
        )
    for key, minimum, maximum in (
        ("hr_auto_threshold_mp", 0.1, 64.0),
        ("hr_diff_threshold", 0.0, 255.0),
        ("hr_tile_min_coverage", 0.0, 1.0),
    ):
        if key in source:
            normalized[key] = _number(
                source[key],
                key,
                minimum=minimum,
                maximum=maximum,
                integer=False,
            )
    if "seed" in source:
        seed = source["seed"]
        if seed is None or seed == "":
            normalized["seed"] = None
        else:
            normalized["seed"] = _number(
                seed,
                "seed",
                minimum=0,
                maximum=(2 ** 63) - 1,
                integer=True,
            )
    for key in (
        "auto_unload_idle",
        "completion_sound",
        "hq_mode",
        "hq_fallback_to_current",
        "hr_auto_enabled",
        "hr_mask_selection_auto",
        "prompt_condense",
        "color_fidelity",
    ):
        if key in source:
            normalized[key] = _boolean(source[key], key)
    if "mask_mode" in source:
        value = str(source["mask_mode"]).strip().lower().replace("-", "_")
        if value in MASK_MODES:
            normalized["mask_mode"] = value
            normalized["hr_mask_selection_auto"] = value != "semi_auto"
    normalized.update(normalize_low_vram_settings(source))
    return normalized


def resolve_edit_mode(
    settings: dict[str, Any] | None,
    *,
    width: int,
    height: int,
) -> str:
    values = {**DEFAULT_SETTINGS, **normalize_settings(settings)}
    mode = str(values["edit_mode"])
    if (
        mode == "standard"
        and bool(values.get("hr_auto_enabled"))
        and width * height >= float(values["hr_auto_threshold_mp"]) * 1_000_000.0
    ):
        mode = "global_then_hr_tiles"
    return mode


def _default_config() -> dict[str, Any]:
    return {"hf_token": "", "settings": dict(DEFAULT_SETTINGS)}


def load_config() -> dict[str, Any]:
    global _cached_config, _cached_mtime_ns
    os.makedirs(DATA_DIR, exist_ok=True)
    try:
        mtime_ns = os.stat(CONFIG_PATH).st_mtime_ns
    except FileNotFoundError:
        mtime_ns = None
    except OSError as exc:
        logger.warning("Impossible de lire les métadonnées de config.json: %s", exc)
        mtime_ns = None

    with _config_lock:
        if _cached_config is not None and _cached_mtime_ns == mtime_ns:
            return json.loads(json.dumps(_cached_config))
        config = _default_config()
        if mtime_ns is not None:
            try:
                with open(CONFIG_PATH, "r", encoding="utf-8") as stream:
                    saved = json.load(stream)
                if not isinstance(saved, dict):
                    raise ValueError("la racine JSON doit être un objet")
                token = saved.get("hf_token", "")
                if isinstance(token, str):
                    config["hf_token"] = token.strip()
                settings = saved.get("settings", {})
                if isinstance(settings, dict):
                    config["settings"].update(normalize_settings(settings))
                else:
                    logger.warning(
                        "Le champ settings de config.json n'est pas un objet; valeurs par défaut utilisées."
                    )
            except (OSError, ValueError, json.JSONDecodeError) as exc:
                logger.warning(
                    "config.json illisible; valeurs par défaut utilisées (%s)", exc
                )
        _cached_config = config
        _cached_mtime_ns = mtime_ns
        return json.loads(json.dumps(config))


def save_config(config: dict[str, Any]) -> dict[str, Any]:
    global _cached_config, _cached_mtime_ns
    os.makedirs(DATA_DIR, exist_ok=True)
    settings = normalize_settings((config or {}).get("settings") or {})
    settings.pop("mask_mode", None)
    merged: dict[str, Any] = {
        "hf_token": str((config or {}).get("hf_token") or "").strip(),
        "settings": {**DEFAULT_SETTINGS, **settings},
    }
    temp_path = ""
    with _config_lock:
        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=DATA_DIR,
                prefix="config.",
                suffix=".tmp",
                delete=False,
            ) as stream:
                temp_path = stream.name
                json.dump(merged, stream, indent=2, ensure_ascii=False)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temp_path, CONFIG_PATH)
            _cached_config = merged
            _cached_mtime_ns = os.stat(CONFIG_PATH).st_mtime_ns
        except Exception:
            if temp_path and os.path.exists(temp_path):
                try:
                    os.unlink(temp_path)
                except OSError:
                    logger.exception(
                        "Impossible de supprimer le fichier temporaire %s", temp_path
                    )
            raise
    return json.loads(json.dumps(merged))
