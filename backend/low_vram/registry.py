from dataclasses import dataclass
from typing import Any, Iterable

from backend.low_vram.exceptions import LowVRAMConfigError


@dataclass(frozen=True)
class ModelRegistration:
    name: str
    module: Any
    component: str
    parameter_bytes: int
    buffer_bytes: int
    dtype: str
    blocks: tuple[Any, ...]
    repeatable: bool
    required_phases: frozenset[str]
    priority: int
    quantized: bool
    pinning_policy: str

    @property
    def total_bytes(self) -> int:
        return self.parameter_bytes + self.buffer_bytes

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "component": self.component,
            "parameter_bytes": self.parameter_bytes,
            "buffer_bytes": self.buffer_bytes,
            "dtype": self.dtype,
            "block_count": len(self.blocks),
            "repeatable": self.repeatable,
            "required_phases": sorted(self.required_phases),
            "priority": self.priority,
            "quantized": self.quantized,
            "pinning_policy": self.pinning_policy,
            "total_bytes": self.total_bytes,
        }


def _first_attribute(root: Any, paths: Iterable[str]) -> tuple[str, Any] | None:
    for path in paths:
        value = root
        found = True
        for part in path.split("."):
            if not hasattr(value, part):
                found = False
                break
            value = getattr(value, part)
        if found and value is not None:
            return path, value
    return None


def _tensors(module: Any, *, method: str) -> tuple[Any, ...]:
    if module is None or not hasattr(module, method):
        return ()
    try:
        return tuple(getattr(module, method)(recurse=True))
    except TypeError:
        return tuple(getattr(module, method)())
    except Exception:
        return ()


def module_bytes(module: Any) -> tuple[int, int, str]:
    parameter_bytes = 0
    buffer_bytes = 0
    dtype = "unknown"
    parameters = _tensors(module, method="parameters")
    buffers = _tensors(module, method="buffers")
    for parameter in parameters:
        try:
            parameter_bytes += int(parameter.numel()) * int(parameter.element_size())
            if dtype == "unknown":
                dtype = str(getattr(parameter, "dtype", "unknown"))
        except Exception:
            continue
    for buffer in buffers:
        try:
            buffer_bytes += int(buffer.numel()) * int(buffer.element_size())
        except Exception:
            continue
    return parameter_bytes, buffer_bytes, dtype


def _direct_bytes(module: Any) -> tuple[int, int, str]:
    if module is None:
        return 0, 0, "unknown"
    try:
        parameters = tuple(module.parameters(recurse=False))
    except (AttributeError, TypeError):
        parameters = _tensors(module, method="parameters")
    try:
        buffers = tuple(module.buffers(recurse=False))
    except (AttributeError, TypeError):
        buffers = ()
    parameter_bytes = sum(
        int(parameter.numel()) * int(parameter.element_size())
        for parameter in parameters
    )
    buffer_bytes = sum(
        int(buffer.numel()) * int(buffer.element_size()) for buffer in buffers
    )
    dtype = str(parameters[0].dtype) if parameters else "unknown"
    return parameter_bytes, buffer_bytes, dtype


def _blocks(module: Any) -> tuple[Any, ...]:
    if module is None:
        return ()
    if isinstance(module, (list, tuple)):
        return tuple(module)
    try:
        return tuple(module)
    except TypeError:
        return ()


def _quantized(module: Any) -> bool:
    if module is None:
        return False
    if any(
        bool(getattr(module, name, False))
        for name in ("is_loaded_in_8bit", "is_loaded_in_4bit", "_is_quantized")
    ):
        return True
    class_name = type(module).__name__.lower()
    return "bitsandbytes" in class_name or "quantized" in class_name


class ModelRegistry:
    def __init__(self, pipe: Any, *, require_text_encoder: bool = True):
        self.pipe = pipe
        self.require_text_encoder = bool(require_text_encoder)
        self.registrations: dict[str, ModelRegistration] = {}

    def _require(self, paths: Iterable[str], label: str) -> tuple[str, Any]:
        found = _first_attribute(self.pipe, paths)
        if found is None:
            raise LowVRAMConfigError(
                f"Le composant obligatoire {label} est introuvable "
                f"(attributs recherchés: {', '.join(paths)})."
            )
        return found

    def _add(
        self,
        name: str,
        module: Any,
        component: str,
        phases: frozenset[str],
        priority: int,
        *,
        blocks: tuple[Any, ...] = (),
        repeatable: bool = False,
        pinning: str = "never",
        direct: bool = False,
    ) -> None:
        parameter_bytes, buffer_bytes, dtype = (
            _direct_bytes(module) if direct else module_bytes(module)
        )
        self.registrations[name] = ModelRegistration(
            name=name,
            module=module,
            component=component,
            parameter_bytes=parameter_bytes,
            buffer_bytes=buffer_bytes,
            dtype=dtype,
            blocks=blocks,
            repeatable=repeatable,
            required_phases=phases,
            priority=priority,
            quantized=_quantized(module),
            pinning_policy=pinning,
        )

    def discover(self) -> "ModelRegistry":
        if self.require_text_encoder:
            _, processor = self._require(("processor",), "processor")
            _, text_encoder = self._require(
                ("text_encoder", "prompt_encoder"), "text_encoder"
            )
            _, visual = self._require(
                ("text_encoder.model.visual", "text_encoder.visual"), "text_encoder.visual"
            )
            _, language_layers = self._require(
                (
                    "text_encoder.model.language_model.layers",
                    "text_encoder.language_model.layers",
                ),
                "text_encoder.language_model.layers",
            )
            _, lm_head = self._require(
                ("text_encoder.lm_head", "text_encoder.model.lm_head"),
                "text_encoder.lm_head",
            )
        else:
            processor = None
            text_encoder = None
            visual = None
            language_layers = None
            lm_head = None

        _, transformer = self._require(
            ("transformer", "unet"), "transformer"
        )
        _, transformer_layers = self._require(
            (
                "transformer.layers",
                "transformer.transformer_blocks",
                "transformer.visual_transformer_blocks",
                "unet.layers",
            ),
            "transformer.layers",
        )
        noise_refiner = _first_attribute(
            self.pipe, ("transformer.noise_refiner", "transformer.context_refiner")
        )
        perceiver = _first_attribute(
            self.pipe, ("transformer.perceiver",)
        )
        final_layer = _first_attribute(
            self.pipe, ("transformer.final_layer", "transformer.proj_out")
        )
        visual_embeddings = _first_attribute(
            self.pipe, ("transformer.visual_embeddings",)
        )
        visual_rope_embeddings = _first_attribute(
            self.pipe, ("transformer.visual_rope_embeddings",)
        )
        out_layer = _first_attribute(
            self.pipe, ("transformer.out_layer",)
        )
        _, vae = self._require(("vae",), "vae")

        if processor is not None:
            self._add(
                "processor", processor, "processor", frozenset({"encode_prompt"}),
                100, pinning="none",
            )
        if text_encoder is not None:
            self._add(
                "text_encoder", text_encoder, "text_encoder",
                frozenset({"encode_prompt"}), 90,
            )
        if visual is not None:
            self._add(
                "text_encoder.visual", visual, "text_encoder",
                frozenset({"encode_prompt"}), 85, pinning="partial",
            )
        if language_layers is not None:
            language_blocks = _blocks(language_layers)
            self._add(
                "text_encoder.language_model.layers", language_layers, "text_encoder",
                frozenset({"encode_prompt"}), 80, blocks=language_blocks,
                repeatable=True, pinning="partial",
            )
        if lm_head is not None:
            self._add(
                "text_encoder.lm_head", lm_head, "text_encoder",
                frozenset({"encode_prompt"}), 75, pinning="never",
            )
        self._add(
            "transformer.persistent", transformer, "transformer",
            frozenset({"denoise"}), 70, pinning="partial", direct=True,
        )
        if noise_refiner is not None:
            _, module = noise_refiner
            self._add(
                "transformer.noise_refiner", module, "transformer",
                frozenset({"denoise"}), 65,
                blocks=_blocks(module), repeatable=True, pinning="dynamic",
            )
        if perceiver is not None:
            _, module = perceiver
            self._add(
                "transformer.perceiver", module, "transformer",
                frozenset({"denoise"}), 65, pinning="partial",
            )
        if visual_embeddings is not None:
            _, module = visual_embeddings
            self._add(
                "transformer.visual_embeddings", module, "transformer",
                frozenset({"denoise"}), 65, pinning="partial",
            )
        if visual_rope_embeddings is not None:
            _, module = visual_rope_embeddings
            self._add(
                "transformer.visual_rope_embeddings", module, "transformer",
                frozenset({"denoise"}), 65, pinning="partial",
            )
        dit_blocks = _blocks(transformer_layers)
        self._add(
            "transformer.layers", transformer_layers, "transformer",
            frozenset({"denoise"}), 60, blocks=dit_blocks,
            repeatable=True, pinning="priority",
        )
        if final_layer is not None:
            _, module = final_layer
            self._add(
                "transformer.final_layer", module, "transformer",
                frozenset({"denoise"}), 55, pinning="partial",
            )
        if out_layer is not None:
            _, module = out_layer
            self._add(
                "transformer.out_layer", module, "transformer",
                frozenset({"denoise"}), 55, pinning="partial",
            )
        self._add(
            "vae", vae, "vae", frozenset({"vae_encode", "vae_decode"}), 40,
            pinning="last",
        )
        self._discover_optional()
        return self

    def _discover_optional(self) -> None:
        optional_names = (
            "molmo_model",
            "image_encoder",
            "adapter",
            "adapters",
            "lora",
        )
        for name in optional_names:
            module = getattr(self.pipe, name, None)
            if module is None:
                continue
            self._add(
                f"optional.{name}",
                module,
                "optional",
                frozenset({"encode_prompt", "denoise"}),
                10,
                pinning="never",
            )

    def get(self, name: str) -> ModelRegistration:
        try:
            return self.registrations[name]
        except KeyError as exc:
            raise LowVRAMConfigError(
                f"Enregistrement de modèle inconnu: {name}"
            ) from exc

    @property
    def transformer_blocks(self) -> tuple[Any, ...]:
        return self.get("transformer.layers").blocks

    def to_dict(self) -> list[dict[str, Any]]:
        return [
            registration.to_dict()
            for registration in sorted(
                self.registrations.values(), key=lambda item: -item.priority
            )
        ]
