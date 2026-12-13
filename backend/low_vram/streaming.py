from collections.abc import Callable
from typing import Any


class BlockStreamer:
    def __init__(
        self,
        blocks: tuple[Any, ...] | list[Any],
        *,
        start_transfer: Callable[[int, Any], Any],
        wait_transfer: Callable[[Any], None],
        release_block: Callable[[int, Any], None],
        prefetch_blocks: int = 1,
        pin_budget_bytes: int = 0,
    ):
        self.blocks = tuple(blocks)
        self.start_transfer = start_transfer
        self.wait_transfer = wait_transfer
        self.release_block = release_block
        self.prefetch_blocks = max(0, int(prefetch_blocks))
        self.active: dict[int, Any] = {}
        self.ready: set[int] = set()
        self.completed_transfers = 0

    def _transfer(self, index: int) -> None:
        if index in self.active:
            return
        self.active[index] = self.start_transfer(index, self.blocks[index])

    def _wait(self, index: int) -> None:
        if index in self.ready:
            return
        handle = self.active[index]
        self.wait_transfer(handle)
        self.ready.add(index)
        self.completed_transfers += 1

    def _release_range(self, indices: set[int]) -> None:
        for index in sorted(indices):
            if index not in self.active:
                continue
            self.release_block(index, self.blocks[index])
            del self.active[index]
            self.ready.discard(index)

    def run(
        self,
        forward: Callable[[int, Any], Any],
        *,
        cancelled: Callable[[], bool] | None = None,
    ) -> list[Any]:
        if not self.blocks:
            return []
        results: list[Any] = []
        try:
            initial_count = min(1 + self.prefetch_blocks, len(self.blocks))
            for index in range(initial_count):
                if cancelled and cancelled():
                    raise InterruptedError("Streaming annulé avant le transfert.")
                self._transfer(index)
            self._wait(0)
            for index, block in enumerate(self.blocks):
                if cancelled and cancelled():
                    raise InterruptedError("Streaming annulé avant le calcul.")
                if index >= initial_count:
                    self._transfer(index)
                self._wait(index)
                results.append(forward(index, block))
                next_index = index + initial_count
                if next_index < len(self.blocks):
                    if cancelled and cancelled():
                        raise InterruptedError(
                            "Streaming annulé avant le préchargement."
                        )
                    self._transfer(next_index)
                self._release_range({index})
            return results
        finally:
            remaining = set(self.active)
            for index in sorted(remaining):
                try:
                    self._wait(index)
                except Exception:
                    self.active.pop(index, None)
            self._release_range(remaining)


class CudaBlockStreamer:
    def __init__(
        self,
        blocks: tuple[Any, ...] | list[Any],
        *,
        torch_module: Any,
        prefetch_blocks: int = 1,
        pin_budget_bytes: int = 0,
        cancel_check: Callable[[], None] | None = None,
    ):
        self.blocks = tuple(blocks)
        self.torch = torch_module
        self.cancel_check = cancel_check
        self.prefetch_blocks = max(0, min(8, int(prefetch_blocks)))
        self.pin_budget_bytes = max(0, int(pin_budget_bytes))
        self.pinned_bytes = 0
        self.transfer_stream = torch_module.cuda.Stream()
        self.ready_events: dict[int, Any] = {}
        self.release_events: dict[int, Any] = {}
        self.handles: list[Any] = []
        self.loaded: set[int] = set()
        self.closed = False

    def _check_cancelled(self) -> None:
        if self.cancel_check:
            self.cancel_check()

    def _wait_ready(self, index: int) -> None:
        event = self.ready_events.get(index)
        if event is not None:
            event.wait()
            self.loaded.add(index)

    def _start_transfer(self, index: int) -> None:
        if index in self.ready_events or index < 0 or index >= len(self.blocks):
            return
        with self.torch.cuda.stream(self.transfer_stream):
            self.blocks[index].to("cuda", non_blocking=True)
            event = self.torch.cuda.Event()
            event.record()
        self.ready_events[index] = event

    def _prefetch_after(self, index: int) -> None:
        for offset in range(1, self.prefetch_blocks + 1):
            next_index = index + offset
            self._start_transfer(next_index)

    def _pre_hook(self, index: int):
        def hook(_module, _inputs):
            self._check_cancelled()
            self._start_transfer(index)
            self._wait_ready(index)
            self._prefetch_after(index)

        return hook

    def _post_hook(self, index: int):
        def hook(_module, _inputs, _output):
            self._check_cancelled()
            if index not in self.loaded:
                return None
            forward_done = self.torch.cuda.Event()
            forward_done.record()
            with self.torch.cuda.stream(self.transfer_stream):
                self.transfer_stream.wait_event(forward_done)
                self.blocks[index].to("cpu", non_blocking=True)
                released = self.torch.cuda.Event()
                released.record()
            self.release_events[index] = released
            self.loaded.discard(index)
            self.ready_events.pop(index, None)
            return None

        return hook

    def install(self) -> "CudaBlockStreamer":
        self._pin_host_weights()
        for index, block in enumerate(self.blocks):
            self.handles.append(
                block.register_forward_pre_hook(self._pre_hook(index))
            )
            self.handles.append(block.register_forward_hook(self._post_hook(index)))
        return self

    def _pin_host_weights(self) -> None:
        if self.pin_budget_bytes <= 0:
            return
        for block in self.blocks:
            try:
                parameters = tuple(block.parameters())
            except (AttributeError, TypeError):
                continue
            for parameter in parameters:
                if self.pinned_bytes >= self.pin_budget_bytes:
                    return
                try:
                    size_bytes = int(parameter.numel()) * int(
                        parameter.element_size()
                    )
                    if self.pinned_bytes + size_bytes > self.pin_budget_bytes:
                        continue
                    if not hasattr(parameter, "pin_memory"):
                        continue
                    parameter.data = parameter.data.pin_memory()
                    self.pinned_bytes += size_bytes
                except (MemoryError, RuntimeError, AttributeError):
                    continue

    def finish(self) -> None:
        if self.closed:
            return
        self.transfer_stream.synchronize()
        for event in tuple(self.release_events.values()):
            event.wait()
        for index in range(len(self.blocks)):
            self.blocks[index].to("cpu")
        self.ready_events.clear()
        self.release_events.clear()
        self.loaded.clear()

    def close(self) -> None:
        if self.closed:
            return
        for handle in self.handles:
            try:
                handle.remove()
            except Exception:
                continue
        self.finish()
        self.handles.clear()
        self.closed = True
