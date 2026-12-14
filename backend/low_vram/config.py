from typing import Any


LOW_VRAM_PROFILES = tuple(str(index) for index in range(6)) + ("auto",)
RESOLUTION_POLICIES = ("ask", "native", "resize", "tiles")
PINNING_MODES = ("off", "dynamic", "partial", "full")
QUANTIZATION_MODES = ("none", "auto", "qint8", "bnb_nf4", "bnb_int8")

LOW_VRAM_DEFAULTS: dict[str, Any] = {
    "low_vram_enabled": False,
    "low_vram_profile": "auto",
    "low_vram_profile_override": "auto",
    "native_work_mp": 1.0,
    "resolution_policy": "ask",
    "image_load_tile_policy": "ask",
    "vram_safety_coefficient": 0.85,
    "working_vram_mb": 1536,
    "working_vram_percent": 0.0,
    "model_vram_budgets": {"*": "auto"},
    "pinned_memory": "partial",
    "partial_pinning": True,
    "smart_pinning": True,
    "perc_reserved_mem_max": 0.40,
    "block_streaming": True,
    "async_prefetch": True,
    "prefetch_blocks": 1,
    "transfer_streams": 1,
    "record_stream": False,
    "quantization_mode": "none",
    "transformer_quantization": "none",
    "extra_models_to_quantize": [],
    "preserve_sensitive_layers": True,
    "lock_dtype": False,
    "convert_float_weights_to": "auto",
}


def _bool(value: Any, fallback: bool) -> bool:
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
    return fallback


def _number(
    value: Any,
    fallback: float | int,
    *,
    minimum: float,
    maximum: float,
    integer: bool,
) -> float | int:
    if isinstance(value, bool):
        return fallback
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return fallback
    if not minimum <= parsed <= maximum:
        return fallback
    return int(round(parsed)) if integer else float(parsed)


def _choice(value: Any, allowed: tuple[str, ...], fallback: str) -> str:
    parsed = str(value).strip().lower()
    return parsed if parsed in allowed else fallback


def _budget_map(value: Any) -> dict[str, Any]:
    if not isinstance(value, dict):
        return dict(LOW_VRAM_DEFAULTS["model_vram_budgets"])
    result: dict[str, Any] = {}
    allowed_keys = {"*", "text_encoder", "transformer", "vae", "optional"}
    for raw_key, raw_value in value.items():
        key = str(raw_key).strip()
        if key not in allowed_keys:
            continue
        if isinstance(raw_value, str) and raw_value.strip().lower() == "auto":
            result[key] = "auto"
            continue
        if isinstance(raw_value, bool):
            continue
        try:
            amount = float(raw_value)
        except (TypeError, ValueError):
            continue
        if 0.0 <= amount <= 131072.0:
            result[key] = round(amount, 3)
    return result or dict(LOW_VRAM_DEFAULTS["model_vram_budgets"])


def normalize_low_vram_settings(source: dict[str, Any] | None) -> dict[str, Any]:
    values = source if isinstance(source, dict) else {}
    normalized: dict[str, Any] = {}

    for key in (
        "low_vram_enabled",
        "partial_pinning",
        "smart_pinning",
        "block_streaming",
        "async_prefetch",
        "record_stream",
        "preserve_sensitive_layers",
        "lock_dtype",
    ):
        if key in values:
            normalized[key] = _bool(values[key], LOW_VRAM_DEFAULTS[key])

    for key in ("low_vram_profile", "low_vram_profile_override"):
        if key in values:
            normalized[key] = _choice(
                values[key], LOW_VRAM_PROFILES, LOW_VRAM_DEFAULTS[key]
            )

    for key in ("resolution_policy", "image_load_tile_policy"):
        if key in values:
            normalized[key] = _choice(
                values[key], RESOLUTION_POLICIES, LOW_VRAM_DEFAULTS[key]
            )

    if "pinned_memory" in values:
        normalized["pinned_memory"] = _choice(
            values["pinned_memory"], PINNING_MODES, LOW_VRAM_DEFAULTS["pinned_memory"]
        )

    for key in ("quantization_mode", "transformer_quantization"):
        if key in values:
            normalized[key] = _choice(
                values[key],
                QUANTIZATION_MODES,
                LOW_VRAM_DEFAULTS[key],
            )

    numeric_fields = (
        ("native_work_mp", 0.1, 32.0, False),
        ("vram_safety_coefficient", 0.5, 0.98, False),
        ("working_vram_mb", 0.0, 131072.0, True),
        ("working_vram_percent", 0.0, 0.8, False),
        ("perc_reserved_mem_max", 0.05, 0.8, False),
        ("prefetch_blocks", 0, 8, True),
        ("transfer_streams", 1, 8, True),
    )
    for key, minimum, maximum, integer in numeric_fields:
        if key in values:
            normalized[key] = _number(
                values[key],
                LOW_VRAM_DEFAULTS[key],
                minimum=minimum,
                maximum=maximum,
                integer=integer,
            )

    if "model_vram_budgets" in values:
        normalized["model_vram_budgets"] = _budget_map(
            values["model_vram_budgets"]
        )

    if "extra_models_to_quantize" in values:
        raw_models = values["extra_models_to_quantize"]
        if isinstance(raw_models, (list, tuple, set)):
            normalized["extra_models_to_quantize"] = list(
                dict.fromkeys(
                    str(item).strip()
                    for item in raw_models
                    if isinstance(item, str) and item.strip()
                )
            )
        else:
            normalized["extra_models_to_quantize"] = []

    if "convert_float_weights_to" in values:
        raw_dtype = str(values["convert_float_weights_to"]).strip().lower()
        normalized["convert_float_weights_to"] = (
            raw_dtype
            if raw_dtype in ("auto", "bf16", "fp16", "fp32")
            else LOW_VRAM_DEFAULTS["convert_float_weights_to"]
        )

    return normalized


def merged_low_vram_settings(source: dict[str, Any] | None) -> dict[str, Any]:
    return {
        **LOW_VRAM_DEFAULTS,
        "model_vram_budgets": dict(LOW_VRAM_DEFAULTS["model_vram_budgets"]),
        "extra_models_to_quantize": [],
        **normalize_low_vram_settings(source),
    }
