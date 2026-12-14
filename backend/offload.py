import torch


class PinBudget:
    """Budget partagé d'épinglage RAM pour les transferts CPU->GPU non bloquants."""

    def __init__(self, max_bytes: int):
        self.max_bytes = max(0, int(max_bytes))
        self.used_bytes = 0

    def try_pin(self, tensor: torch.Tensor) -> torch.Tensor:
        if self.max_bytes <= 0 or getattr(getattr(tensor, "device", None), "type", "cpu") != "cpu":
            return tensor
        is_pinned = getattr(tensor, "is_pinned", None)
        if callable(is_pinned) and is_pinned():
            return tensor
        try:
            size_bytes = int(tensor.numel()) * int(tensor.element_size())
        except (AttributeError, TypeError, ValueError):
            return tensor
        if size_bytes <= 0 or self.used_bytes + size_bytes > self.max_bytes:
            return tensor
        pin_fn = getattr(tensor, "pin_memory", None)
        if not callable(pin_fn):
            return tensor
        try:
            pinned = pin_fn()
            self.used_bytes += size_bytes
            return pinned
        except (MemoryError, RuntimeError, OSError):
            return tensor


class OffloadHandle:
    def __init__(self, remove_callback):
        self._remove_callback = remove_callback
        self._removed = False

    def remove(self) -> None:
        if not self._removed:
            self._remove_callback()
            self._removed = True


def attach_layer_offload(
    module: torch.nn.Module,
    cuda_device: torch.device,
    cpu_device: torch.device,
    pin_budget: PinBudget | None = None,
) -> list[OffloadHandle]:
    module.to(cpu_device)
    parameters = []
    for parameter in module.parameters():
        host_tensor = (
            pin_budget.try_pin(parameter.data)
            if pin_budget is not None
            else parameter.data
        )
        parameter.data = host_tensor
        parameters.append((parameter, host_tensor))
    buffers = []
    for buffer in module.buffers():
        host_tensor = (
            pin_budget.try_pin(buffer.data)
            if pin_budget is not None
            else buffer.data
        )
        buffer.data = host_tensor
        buffers.append((buffer, host_tensor))
    original_forward = module.forward

    def restore() -> None:
        for parameter, tensor in parameters:
            parameter.data = tensor
        for buffer, tensor in buffers:
            buffer.data = tensor

    def guarded_forward(*args, **kwargs):
        try:
            for parameter, tensor in parameters:
                is_pinned = getattr(tensor, "is_pinned", None)
                parameter.data = tensor.to(
                    cuda_device,
                    non_blocking=bool(is_pinned()) if callable(is_pinned) else False,
                )
            for buffer, tensor in buffers:
                is_pinned = getattr(tensor, "is_pinned", None)
                buffer.data = tensor.to(
                    cuda_device,
                    non_blocking=bool(is_pinned()) if callable(is_pinned) else False,
                )
            return original_forward(*args, **kwargs)
        finally:
            restore()

    def remove() -> None:
        restore()
        module.forward = original_forward

    module.forward = guarded_forward
    return [OffloadHandle(remove)]


def attach_qwen_layer_offload(
    text_encoder: torch.nn.Module,
    cuda_device: torch.device,
    cpu_device: torch.device,
    pin_budget: PinBudget | None = None,
) -> list[OffloadHandle] | None:
    if not (
        hasattr(text_encoder, "model")
        and hasattr(text_encoder.model, "language_model")
        and hasattr(text_encoder.model.language_model, "layers")
    ):
        return None
    handles: list[OffloadHandle] = []
    text_encoder.to(cpu_device)
    if hasattr(text_encoder.model, "visual"):
        handles += attach_layer_offload(
            text_encoder.model.visual, cuda_device, cpu_device, pin_budget=pin_budget
        )
    if hasattr(text_encoder.model.language_model, "embed_tokens"):
        handles += attach_layer_offload(
            text_encoder.model.language_model.embed_tokens,
            cuda_device,
            cpu_device,
            pin_budget=pin_budget,
        )
    if hasattr(text_encoder.model.language_model, "norm"):
        handles += attach_layer_offload(
            text_encoder.model.language_model.norm,
            cuda_device,
            cpu_device,
            pin_budget=pin_budget,
        )
    if hasattr(text_encoder, "lm_head"):
        handles += attach_layer_offload(
            text_encoder.lm_head, cuda_device, cpu_device, pin_budget=pin_budget
        )
    if hasattr(text_encoder.model.language_model, "rotary_emb"):
        text_encoder.model.language_model.rotary_emb.to(cuda_device)
    for layer in text_encoder.model.language_model.layers:
        handles += attach_layer_offload(
            layer, cuda_device, cpu_device, pin_budget=pin_budget
        )
    return handles
