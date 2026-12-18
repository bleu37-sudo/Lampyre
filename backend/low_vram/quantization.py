import importlib.util
import json
import os
from dataclasses import dataclass
from typing import Any

from backend.low_vram.dtypes import is_sensitive_layer
from backend.low_vram.exceptions import LowVRAMConfigError


def is_bitsandbytes_available() -> bool:
    try:
        return importlib.util.find_spec("bitsandbytes") is not None
    except (ImportError, ValueError):
        return False


def resolve_gpu_quantization_mode(
    settings: dict[str, Any] | None,
    legacy_spec: Any = None,
    *,
    bnb_available: bool | None = None,
    tuning: Any = None,
) -> str:
    cfg = settings if isinstance(settings, dict) else {}
    requested = str(cfg.get("transformer_quantization", "none")).strip().lower()
    mode = str(cfg.get("quantization_mode", "none")).strip().lower()
    effective = requested if requested != "none" else mode
    if (
        effective == "none"
        and tuning is not None
        and getattr(tuning, "transformer_weight_format", None) == "nf4"
    ):
        effective = "auto"
    if effective not in ("auto", "bnb_nf4", "bnb_int8"):
        return "none"
    available = is_bitsandbytes_available() if bnb_available is None else bool(bnb_available)
    if effective == "auto":
        if (
            not available
            or (
                tuning is None
                and legacy_spec is None
            )
            or (
                tuning is not None
                and getattr(tuning, "transformer_weight_format", None) != "nf4"
            )
        ):
            return "none"
        return "bnb_nf4"
    if (
        legacy_spec is not None
        and effective not in getattr(legacy_spec, "supported_gpu_quantization", ())
    ):
        raise LowVRAMConfigError(
            f"La quantification {effective} n'est pas compatible avec "
            f"{getattr(legacy_spec, 'label', 'ce GPU')}."
        )
    if not available:
        return "none"
    return effective


def build_bnb_quantization_config(
    mode: str,
    legacy_spec: Any,
    torch_module: Any,
    load_dtype: Any = None,
) -> Any | None:
    if mode not in ("bnb_nf4", "bnb_int8"):
        return None
    if (
        legacy_spec is not None
        and mode not in getattr(legacy_spec, "supported_gpu_quantization", ())
    ):
        raise LowVRAMConfigError(
            f"La quantification {mode} n'est pas compatible avec "
            f"{getattr(legacy_spec, 'label', 'ce GPU')}."
        )
    try:
        from diffusers import BitsAndBytesConfig as DiffusersBnbConfig
    except Exception:
        return None
    if mode == "bnb_int8":
        bnb_cfg = DiffusersBnbConfig(load_in_8bit=True)
    else:
        compute_dtype = resolve_nf4_compute_dtype(legacy_spec, torch_module, load_dtype)
        bnb_cfg = DiffusersBnbConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=compute_dtype,
        )
    try:
        from diffusers import PipelineQuantizationConfig

        mapping = {"transformer": bnb_cfg}
        return PipelineQuantizationConfig(quant_mapping=mapping)
    except Exception:
        return bnb_cfg


def set_bnb_compute_dtype(module: Any, compute_dtype: Any) -> int:
    """Fixe `compute_dtype` de tous les `Linear4bit` (poids NF4 pré-quantifiés ou en cache).

    Un checkpoint NF4 sérialisé fige son dtype de calcul (souvent BF16) ; il doit suivre la
    même règle que la quantification à la volée (dtype legacy, sinon dtype de chargement).
    """
    if module is None or compute_dtype is None or not hasattr(module, "modules"):
        return 0
    changed = 0
    for child in module.modules():
        if type(child).__name__ != "Linear4bit":
            continue
        if getattr(child, "compute_dtype", None) != compute_dtype:
            child.compute_dtype = compute_dtype
            changed += 1
    return changed


def resolve_nf4_compute_dtype(legacy_spec: Any, torch_module: Any, load_dtype: Any) -> Any:
    if legacy_spec is not None:
        compute_name = getattr(legacy_spec, "nf4_compute_dtype", "float16")
        return getattr(torch_module, compute_name, torch_module.float16)
    # Un calcul NF4 en FP16 sur un modèle BF16 (ou l'inverse) fait promouvoir
    # les activations en FP32 et casse l'attention du DiT.
    return load_dtype if load_dtype is not None else torch_module.float16


def build_torchao_quantization_config() -> Any | None:
    try:
        from diffusers import PipelineQuantizationConfig, TorchAoConfig
        from torchao.quantization import Int8WeightOnlyConfig
    except Exception:
        return None
    try:
        return PipelineQuantizationConfig(
            quant_mapping={"transformer": TorchAoConfig(Int8WeightOnlyConfig())}
        )
    except Exception:
        return None


@dataclass(frozen=True)
class QuantizationReport:
    quantized: bool
    format: str
    evidence: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "quantized": self.quantized,
            "format": self.format,
            "evidence": list(self.evidence),
        }


def inspect_checkpoint_quantization(
    checkpoint_dir: str | None = None,
    pipe: Any = None,
) -> QuantizationReport:
    evidence: list[str] = []
    detected_format = ""
    if checkpoint_dir and os.path.isdir(checkpoint_dir):
        for root, _, filenames in os.walk(checkpoint_dir):
            for filename in filenames:
                lowered = filename.lower()
                if lowered.endswith(".gguf"):
                    detected_format = detected_format or "gguf"
                    evidence.append(f"file:{os.path.relpath(os.path.join(root, filename), checkpoint_dir)}")
                if filename in ("config.json", "quantization_config.json"):
                    path = os.path.join(root, filename)
                    try:
                        with open(path, "r", encoding="utf-8") as stream:
                            metadata = json.load(stream)
                    except (OSError, ValueError, json.JSONDecodeError):
                        continue
                    if isinstance(metadata, dict) and (
                        "quantization_config" in metadata
                        or metadata.get("quant_method")
                        or metadata.get("_is_quantized")
                    ):
                        quant = metadata.get("quantization_config") or metadata
                        if isinstance(quant, dict):
                            method = str(quant.get("quant_method") or "unknown")
                            detected_format = detected_format or method
                            evidence.append(f"metadata:{method}")
    modules = (
        (pipe,)
        + tuple(
            getattr(pipe, name, None)
            for name in ("text_encoder", "transformer", "vae")
        )
        if pipe is not None
        else ()
    )
    for module in modules:
        if module is None:
            continue
        if bool(getattr(module, "is_loaded_in_8bit", False)):
            detected_format = detected_format or "bitsandbytes-8bit"
            evidence.append(f"class:{type(module).__name__}:is_loaded_in_8bit")
        if bool(getattr(module, "is_loaded_in_4bit", False)):
            detected_format = detected_format or "bitsandbytes-4bit"
            evidence.append(f"class:{type(module).__name__}:is_loaded_in_4bit")
        class_name = type(module).__name__.lower()
        if "ggufparameter" in class_name or "torchao" in class_name:
            detected_format = detected_format or type(module).__name__
            evidence.append(f"class:{type(module).__name__}")
        parameters = getattr(module, "parameters", None)
        if parameters is not None:
            try:
                first = next(parameters())
                dtype = str(getattr(first, "dtype", "")).lower()
                if "int8" in dtype or "fp8" in dtype or "float8" in dtype:
                    detected_format = detected_format or dtype
                    evidence.append(f"dtype:{dtype}")
            except (StopIteration, TypeError, AttributeError):
                pass
    return QuantizationReport(
        quantized=bool(evidence),
        format=detected_format or "none",
        evidence=tuple(dict.fromkeys(evidence)),
    )


def has_lora_adapters(pipe: Any) -> bool:
    if pipe is None:
        return False
    if getattr(pipe, "peft_config", None):
        return True
    for component_name in ("text_encoder", "transformer"):
        component = getattr(pipe, component_name, None)
        if component is not None and (
            getattr(component, "peft_config", None)
            or getattr(component, "is_lora", False)
        ):
            return True
    return False


def quantize_dynamic_linear_qint8(
    module: Any,
    torch_module: Any,
    *,
    preserve_sensitive: bool = True,
) -> int:
    try:
        quantizer = torch_module.ao.quantization.quantize_dynamic
        linear_type = torch_module.nn.Linear
        qint8 = torch_module.qint8
    except AttributeError as exc:
        raise LowVRAMConfigError(
            "La quantification qint8 demandée n'est pas disponible dans ce backend PyTorch."
        ) from exc
    converted = 0

    def visit(parent: Any, prefix: str) -> None:
        nonlocal converted
        if not hasattr(parent, "named_children"):
            return
        for child_name, child in list(parent.named_children()):
            qualified = f"{prefix}.{child_name}" if prefix else child_name
            if list(child.children()):
                visit(child, qualified)
                continue
            if preserve_sensitive and is_sensitive_layer(qualified, child):
                continue
            if not isinstance(child, linear_type):
                continue
            replacement = quantizer(
                child, {linear_type}, dtype=qint8, inplace=False
            )
            setattr(parent, child_name, replacement)
            converted += 1

    visit(module, "")
    return converted


def apply_quantization_policy(
    pipe: Any,
    settings: dict[str, Any],
    torch_module: Any,
    report: QuantizationReport,
) -> dict[str, Any]:
    requested = str(settings.get("transformer_quantization", "none")).lower()
    mode = str(settings.get("quantization_mode", "none")).lower()
    requested = requested if requested != "none" else mode
    result = {
        "requested": requested,
        "applied": "none",
        "converted_layers": 0,
        "prequantized": report.quantized,
    }
    if report.quantized:
        result["applied"] = report.format
        return result
    if requested in ("none", "auto", "bnb_nf4", "bnb_int8"):
        return result
    if requested != "qint8":
        raise LowVRAMConfigError(
            f"Mode de quantification non pris en charge: {requested}."
        )
    if has_lora_adapters(pipe):
        raise LowVRAMConfigError(
            "La quantification qint8 à la volée est incompatible avec les adaptateurs LoRA chargés."
        )
    transformer = getattr(pipe, "transformer", None)
    if transformer is None:
        raise LowVRAMConfigError(
            "Le transformer requis pour la quantification qint8 est absent."
        )
    result["converted_layers"] = quantize_dynamic_linear_qint8(
        transformer,
        torch_module,
        preserve_sensitive=bool(settings.get("preserve_sensitive_layers", True)),
    )
    if result["converted_layers"] == 0:
        raise LowVRAMConfigError(
            "Aucune couche Linear compatible n'a été trouvée pour qint8."
        )
    result["applied"] = "qint8"
    return result
