import torch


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
) -> list[OffloadHandle]:
    module.to(cpu_device)
    parameters = [(parameter, parameter.data) for parameter in module.parameters()]
    buffers = [(buffer, buffer.data) for buffer in module.buffers()]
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
