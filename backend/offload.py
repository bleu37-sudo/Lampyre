from contextlib import contextmanager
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
    registry: list | None = None,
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
    if registry is not None:
        registry.append((parameters, buffers))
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


class QwenLayerStreamer:
    """Streamer de couches Qwen3-VL avec préchargement CUDA async et résidence VRAM temporaire."""

    def __init__(
        self,
        layers: list[torch.nn.Module],
        cuda_device: torch.device,
        cpu_device: torch.device,
        pin_budget: PinBudget | None = None,
        enable_async_prefetch: bool = True,
    ):
        self.layers = list(layers)
        self.cuda_device = cuda_device
        self.cpu_device = cpu_device
        self.pin_budget = pin_budget
        self._use_cuda_stream = (
            bool(enable_async_prefetch)
            and getattr(cuda_device, "type", "") == "cuda"
            and torch.cuda.is_available()
            and hasattr(torch.cuda, "Stream")
        )
        self._transfer_stream = (
            torch.cuda.Stream() if self._use_cuda_stream else None
        )
        self._host_params: dict[int, list[tuple[torch.nn.Parameter, torch.Tensor]]] = {}
        self._host_buffers: dict[int, list[tuple[torch.Tensor, torch.Tensor]]] = {}
        self._layer_sizes: dict[int, int] = {}
        self._ready_events: dict[int, object] = {}
        self._device_tensors: dict[int, list[torch.Tensor]] = {}
        self.resident_indices: set[int] = set()
        self._original_forwards: dict[int, object] = {}
        self._installed = False

    def _module_bytes(self, index: int) -> int:
        return self._layer_sizes.get(index, 0)

    def _start_transfer(self, index: int) -> None:
        if (
            index < 0
            or index >= len(self.layers)
            or index in self.resident_indices
            or index in self._ready_events
        ):
            return
        params = self._host_params.get(index, ())
        buffers = self._host_buffers.get(index, ())
        if self._transfer_stream is not None:
            with torch.cuda.stream(self._transfer_stream):
                dev_tensors: list[torch.Tensor] = []
                for parameter, host_tensor in params:
                    gpu_tensor = host_tensor.to(self.cuda_device, non_blocking=True)
                    parameter.data = gpu_tensor
                    dev_tensors.append(gpu_tensor)
                for buffer, host_tensor in buffers:
                    gpu_tensor = host_tensor.to(self.cuda_device, non_blocking=True)
                    buffer.data = gpu_tensor
                    dev_tensors.append(gpu_tensor)
                self._device_tensors[index] = dev_tensors
                event = torch.cuda.Event()
                event.record()
            self._ready_events[index] = event
        else:
            for parameter, host_tensor in params:
                is_pinned = getattr(host_tensor, "is_pinned", None)
                parameter.data = host_tensor.to(
                    self.cuda_device,
                    non_blocking=bool(is_pinned()) if callable(is_pinned) else False,
                )
            for buffer, host_tensor in buffers:
                is_pinned = getattr(host_tensor, "is_pinned", None)
                buffer.data = host_tensor.to(
                    self.cuda_device,
                    non_blocking=bool(is_pinned()) if callable(is_pinned) else False,
                )
            self._ready_events[index] = True

    def _wait_ready(self, index: int) -> None:
        event = self._ready_events.get(index)
        if event is None or event is True:
            return
        compute_stream = torch.cuda.current_stream()
        compute_stream.wait_event(event)
        for tensor in self._device_tensors.get(index, ()):
            if hasattr(tensor, "record_stream"):
                tensor.record_stream(compute_stream)

    def _restore_layer(self, index: int) -> None:
        for parameter, host_tensor in self._host_params.get(index, ()):
            parameter.data = host_tensor
        for buffer, host_tensor in self._host_buffers.get(index, ()):
            buffer.data = host_tensor
        self._device_tensors.pop(index, None)
        self._ready_events.pop(index, None)

    def _make_guarded_forward(self, index: int, original_forward):
        def guarded_forward(*args, **kwargs):
            if index in self.resident_indices:
                if index + 1 < len(self.layers) and (index + 1) not in self.resident_indices:
                    self._start_transfer(index + 1)
                try:
                    return original_forward(*args, **kwargs)
                except BaseException:
                    if index + 1 in self._ready_events:
                        if self._transfer_stream is not None:
                            try:
                                self._transfer_stream.synchronize()
                            except Exception:
                                pass
                        self._restore_layer(index + 1)
                    raise
            try:
                self._start_transfer(index)
                self._wait_ready(index)
                if index + 1 < len(self.layers) and (index + 1) not in self.resident_indices:
                    self._start_transfer(index + 1)
                return original_forward(*args, **kwargs)
            except BaseException:
                if index + 1 in self._ready_events:
                    if self._transfer_stream is not None:
                        try:
                            self._transfer_stream.synchronize()
                        except Exception:
                            pass
                    self._restore_layer(index + 1)
                raise
            finally:
                self._restore_layer(index)

        return guarded_forward

    def install(self) -> list[OffloadHandle]:
        if self._installed:
            return []
        for index, layer in enumerate(self.layers):
            layer.to(self.cpu_device)
            layer_bytes = 0
            params = []
            for parameter in layer.parameters():
                host_tensor = (
                    self.pin_budget.try_pin(parameter.data)
                    if self.pin_budget is not None
                    else parameter.data
                )
                parameter.data = host_tensor
                params.append((parameter, host_tensor))
                try:
                    layer_bytes += int(host_tensor.numel()) * int(host_tensor.element_size())
                except (AttributeError, TypeError, ValueError):
                    pass
            buffers = []
            for buffer in layer.buffers():
                host_tensor = (
                    self.pin_budget.try_pin(buffer.data)
                    if self.pin_budget is not None
                    else buffer.data
                )
                buffer.data = host_tensor
                buffers.append((buffer, host_tensor))
                try:
                    layer_bytes += int(host_tensor.numel()) * int(host_tensor.element_size())
                except (AttributeError, TypeError, ValueError):
                    pass
            self._host_params[index] = params
            self._host_buffers[index] = buffers
            self._layer_sizes[index] = layer_bytes
            self._original_forwards[index] = layer.forward
            layer.forward = self._make_guarded_forward(index, layer.forward)
        self._installed = True
        return [OffloadHandle(self.remove)]

    @contextmanager
    def temporary_vram_residency(self, budget_mb: float):
        """Garde temporairement autant de couches que possible en VRAM (assistant prompt)."""
        budget_bytes = int(max(0.0, float(budget_mb)) * (1024 ** 2))
        if (
            budget_bytes <= 0
            or not self.layers
            or getattr(self.cuda_device, "type", "") != "cuda"
        ):
            yield 0
            return
        if torch.cuda.is_available() and hasattr(torch.cuda, "mem_get_info"):
            try:
                free_bytes, _ = torch.cuda.mem_get_info()
                budget_bytes = min(budget_bytes, int(free_bytes * 0.78))
            except Exception:
                pass

        loaded_bytes = 0
        loaded_indices: list[int] = []
        try:
            for index in range(len(self.layers)):
                size = self._module_bytes(index)
                if size <= 0 or loaded_bytes + size > budget_bytes:
                    break
                try:
                    for parameter, host_tensor in self._host_params.get(index, ()):
                        parameter.data = host_tensor.to(self.cuda_device, non_blocking=False)
                    for buffer, host_tensor in self._host_buffers.get(index, ()):
                        buffer.data = host_tensor.to(self.cuda_device, non_blocking=False)
                    self.resident_indices.add(index)
                    loaded_indices.append(index)
                    loaded_bytes += size
                except (RuntimeError, MemoryError):
                    self._restore_layer(index)
                    break
            yield len(loaded_indices)
        finally:
            if self._transfer_stream is not None:
                try:
                    self._transfer_stream.synchronize()
                except Exception:
                    pass
            for index in range(len(self.layers)):
                self._restore_layer(index)
            self.resident_indices.clear()
            if torch.cuda.is_available():
                try:
                    torch.cuda.empty_cache()
                except Exception:
                    pass

    def remove(self) -> None:
        if not self._installed:
            return
        if self._transfer_stream is not None:
            try:
                self._transfer_stream.synchronize()
            except Exception:
                pass
        for index, layer in enumerate(self.layers):
            self._restore_layer(index)
            orig = self._original_forwards.get(index)
            if orig is not None:
                layer.forward = orig
        self.resident_indices.clear()
        self._installed = False


def attach_qwen_layer_offload(
    text_encoder: torch.nn.Module,
    cuda_device: torch.device,
    cpu_device: torch.device,
    pin_budget: PinBudget | None = None,
    enable_async_prefetch: bool = False,
) -> list[OffloadHandle] | None:
    if bool(getattr(text_encoder, "is_loaded_in_4bit", False)) or bool(
        getattr(text_encoder, "is_loaded_in_8bit", False)
    ):
        return None
    if not (
        hasattr(text_encoder, "model")
        and hasattr(text_encoder.model, "language_model")
        and hasattr(text_encoder.model.language_model, "layers")
    ):
        return None
    handles: list[OffloadHandle] = []
    registry: list = []
    text_encoder.to(cpu_device)
    if hasattr(text_encoder.model, "visual"):
        handles += attach_layer_offload(
            text_encoder.model.visual, cuda_device, cpu_device,
            pin_budget=pin_budget, registry=registry,
        )
    if hasattr(text_encoder.model.language_model, "embed_tokens"):
        handles += attach_layer_offload(
            text_encoder.model.language_model.embed_tokens,
            cuda_device,
            cpu_device,
            pin_budget=pin_budget,
            registry=registry,
        )
    if hasattr(text_encoder.model.language_model, "norm"):
        handles += attach_layer_offload(
            text_encoder.model.language_model.norm,
            cuda_device,
            cpu_device,
            pin_budget=pin_budget,
            registry=registry,
        )
    if hasattr(text_encoder, "lm_head"):
        handles += attach_layer_offload(
            text_encoder.lm_head, cuda_device, cpu_device,
            pin_budget=pin_budget, registry=registry,
        )
    if hasattr(text_encoder.model.language_model, "rotary_emb"):
        text_encoder.model.language_model.rotary_emb.to(cuda_device)
    layers = list(text_encoder.model.language_model.layers)
    if enable_async_prefetch:
        streamer = QwenLayerStreamer(
            layers,
            cuda_device,
            cpu_device,
            pin_budget=pin_budget,
            enable_async_prefetch=True,
        )
        handles += streamer.install()
        text_encoder._lampyre_qwen_streamer = streamer

        def _clear_attr():
            if getattr(text_encoder, "_lampyre_qwen_streamer", None) is streamer:
                text_encoder._lampyre_qwen_streamer = None

        handles.append(OffloadHandle(_clear_attr))
    else:
        for layer in layers:
            handles += attach_layer_offload(
                layer, cuda_device, cpu_device,
                pin_budget=pin_budget, registry=registry,
            )
    text_encoder._lampyre_offload_registry = registry

    def _clear_registry():
        if getattr(text_encoder, "_lampyre_offload_registry", None) is registry:
            text_encoder._lampyre_offload_registry = None

    handles.append(OffloadHandle(_clear_registry))
    return handles


@contextmanager
def full_vram_residency(text_encoder: torch.nn.Module, cuda_device: torch.device):
    """Garde tout Qwen3-VL offloadé en VRAM le temps d'une session d'assistant.

    Les hooks restent installés : leurs tenseurs « hôte » pointent temporairement vers
    des copies CUDA, si bien que chaque forward ne transfère plus rien par le PCIe.
    """
    registry = getattr(text_encoder, "_lampyre_offload_registry", None) or []
    streamer = getattr(text_encoder, "_lampyre_qwen_streamer", None)
    swapped: list[tuple[list, int, torch.Tensor, torch.Tensor]] = []
    try:
        for groups in registry:
            for group in groups:
                for index, (owner, host_tensor) in enumerate(group):
                    device_tensor = host_tensor.to(cuda_device, non_blocking=False)
                    group[index] = (owner, device_tensor)
                    owner.data = device_tensor
                    swapped.append((group, index, owner, host_tensor))
        if streamer is not None:
            layers_mb = sum(streamer._layer_sizes.values()) / (1024 ** 2) + 1.0
            with streamer.temporary_vram_residency(layers_mb) as resident_count:
                yield resident_count
        else:
            yield len(registry)
    finally:
        for group, index, owner, host_tensor in reversed(swapped):
            group[index] = (owner, host_tensor)
            owner.data = host_tensor
        if torch.cuda.is_available():
            try:
                torch.cuda.empty_cache()
            except Exception:
                pass
