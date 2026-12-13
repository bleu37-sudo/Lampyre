import re
from typing import Any

from backend.low_vram.exceptions import LowVRAMConfigError


SENSITIVE_LAYER_PATTERN = re.compile(
    r"(^|\.)(norm|norm\d*|ln|ln_\d*|layernorm|embeddings?|embed_tokens|"
    r"rotary_emb|final_layer|proj_out|lm_head)($|\.)",
    re.IGNORECASE,
)


def is_sensitive_layer(name: str, module: Any) -> bool:
    if SENSITIVE_LAYER_PATTERN.search(str(name)):
        return True
    class_name = type(module).__name__.lower()
    return "norm" in class_name or "embedding" in class_name


def select_load_dtype(
    torch_module: Any,
    settings: dict[str, Any] | None,
    *,
    device: str,
    bf16_supported: bool,
):
    settings = settings if isinstance(settings, dict) else {}
    if bool(settings.get("lock_dtype", False)):
        return None
    requested = str(settings.get("convert_float_weights_to", "auto")).lower()
    if device != "cuda":
        return torch_module.float32
    if requested == "fp32":
        return torch_module.float32
    if requested == "bf16":
        if not bf16_supported:
            raise LowVRAMConfigError(
                "BF16 explicite demandé sur un matériel qui ne le supporte pas."
            )
        return torch_module.bfloat16
    if requested == "fp16":
        return torch_module.float16
    return (
        torch_module.bfloat16 if bf16_supported else torch_module.float16
    )


def restore_sensitive_float32(
    module: Any,
    torch_module: Any,
) -> int:
    converted = 0
    if not hasattr(module, "named_modules"):
        return converted
    for name, child in module.named_modules():
        if not is_sensitive_layer(name, child):
            continue
        try:
            parameters = child.parameters(recurse=False)
        except TypeError:
            parameters = child.parameters()
        for parameter in parameters:
            try:
                if (
                    parameter.dtype == torch_module.float32
                    or not parameter.is_floating_point()
                ):
                    continue
                parameter.data = parameter.data.to(dtype=torch_module.float32)
                converted += 1
            except AttributeError:
                continue
    return converted


def convert_float_parameters(
    module: Any,
    target_dtype: Any,
    *,
    preserve_sensitive: bool = True,
) -> int:
    converted = 0
    if not hasattr(module, "named_modules"):
        return converted
    for name, child in module.named_modules():
        if preserve_sensitive and is_sensitive_layer(name, child):
            continue
        if bool(getattr(child, "_lock_dtype", False)):
            continue
        if bool(getattr(child, "is_loaded_in_8bit", False)) or bool(
            getattr(child, "is_loaded_in_4bit", False)
        ):
            continue
        try:
            parameters = child.parameters(recurse=False)
        except TypeError:
            parameters = child.parameters()
        for parameter in parameters:
            try:
                if (
                    hasattr(parameter, "is_floating_point")
                    and not parameter.is_floating_point()
                ):
                    continue
                if parameter.dtype == target_dtype:
                    continue
                parameter.data = parameter.data.to(dtype=target_dtype)
                converted += 1
            except AttributeError:
                continue
    return converted


def enforce_vae_dtype(vae: Any, torch_module: Any) -> bool:
    if vae is None:
        return False
    try:
        first_parameter = next(vae.parameters())
    except (AttributeError, StopIteration):
        return False
    if getattr(first_parameter, "dtype", None) == torch_module.float16:
        vae.to(dtype=torch_module.float32)
        return True
    return False
