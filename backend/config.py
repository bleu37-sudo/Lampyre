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
    "prompt_encoder": "qwen3-vl",
    "max_edit_side": 0,
    "crop_padding": 64,
    "feather_px": 12,
    "steps": 4,
    "guidance_scale": 1.0,
    "seed": None,
    "auto_unload_idle": False,
    "hq_mode": False,
    "hq_tile_side": 0,
    "hq_overlap_px": 96,
    "hq_tile_batch_size": 1,
    "hq_fallback_to_current": True,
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

    normalized: dict[str, Any] = {}
    if "vram_profile" in source:
        value = str(source["vram_profile"]).strip().lower()
        normalized["vram_profile"] = (
            value if value in ("auto", "6gb", "8gb", "high") else "auto"
        )
    if "prompt_encoder" in source:
        value = str(source["prompt_encoder"]).strip().lower()
        normalized["prompt_encoder"] = (
            value if value in ("qwen3-vl", "molmo2-4b", "molmo2-8b") else "qwen3-vl"
        )
    for key, minimum, maximum in (
        ("max_edit_side", 0, 4096),
        ("crop_padding", 0, 512),
        ("feather_px", 0, 96),
        ("steps", 2, 12),
        ("hq_tile_side", 0, 4096),
        ("hq_tile_batch_size", 1, 8),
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
        "hq_mode",
        "hq_fallback_to_current",
    ):
        if key in source:
            normalized[key] = _boolean(source[key], key)
    normalized.update(normalize_low_vram_settings(source))
    return normalized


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
