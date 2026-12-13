from contextlib import nullcontext
from types import SimpleNamespace
import unittest

from backend.low_vram.pinning import PinningManager
from backend.low_vram.streaming import BlockStreamer, CudaBlockStreamer


class PinningBudgetTests(unittest.TestCase):
    @staticmethod
    def manager(platform="nt", fail_pinned=False, mode="partial"):
        def pinned(size):
            if fail_pinned:
                raise MemoryError("pinned allocation failed")
            return ("pinned", size)

        return PinningManager(
            {
                "pinned_memory": mode,
                "partial_pinning": True,
                "smart_pinning": True,
            },
            ram_available_mb=100,
            pinned_allocator=pinned,
            pageable_allocator=lambda size: ("pageable", size),
            platform=platform,
        )

    def test_platform_budget_uses_40_percent_windows_and_60_percent_linux(self):
        windows = self.manager("nt")
        linux = self.manager("posix")
        self.assertEqual(windows.budget_bytes, int(100 * 1024 ** 2 * 0.40))
        self.assertEqual(linux.budget_bytes, int(100 * 1024 ** 2 * 0.60))

    def test_staging_is_reserved_before_optional_blocks(self):
        manager = self.manager()
        staging = manager.reserve_staging_ring([8 * 1024 ** 2])
        optional = manager.allocate("optional", 40 * 1024 ** 2)
        self.assertTrue(staging[0].pinned)
        self.assertFalse(optional.pinned)
        self.assertLessEqual(manager.used_bytes, manager.budget_bytes)

    def test_partial_pinning_falls_back_per_segment_after_failure(self):
        manager = self.manager(fail_pinned=True)
        allocation = manager.allocate("dit.block.0", 1024)
        self.assertFalse(allocation.pinned)
        self.assertTrue(manager.synchronous_fallback)
        self.assertEqual(manager.failures[0]["name"], "dit.block.0")

    def test_profile_five_can_disable_pinning(self):
        manager = self.manager(mode="off")
        allocation = manager.allocate("staging.0", 1024, required=True)
        self.assertFalse(allocation.pinned)
        self.assertTrue(manager.synchronous_fallback)


class BlockStreamingTests(unittest.TestCase):
    def make_streamer(self, count=4, forward_error=None, prefetch=1):
        events = []

        def start(index, _block):
            events.append(("start", index))
            return {"index": index, "ready": False}

        def wait(handle):
            events.append(("wait", handle["index"]))
            handle["ready"] = True

        def release(index, _block):
            events.append(("release", index))

        def forward(index, _block):
            events.append(("forward", index))
            if forward_error is not None and index == forward_error:
                raise RuntimeError("forward failed")
            return index

        streamer = BlockStreamer(
            list(range(count)),
            start_transfer=start,
            wait_transfer=wait,
            release_block=release,
            prefetch_blocks=prefetch,
        )
        return streamer, forward, events

    def test_prefetches_next_block_before_current_forward_and_waits_first(self):
        streamer, forward, events = self.make_streamer(3)
        self.assertEqual(streamer.run(forward), [0, 1, 2])
        self.assertLess(
            events.index(("start", 1)), events.index(("forward", 0))
        )
        self.assertLess(
            events.index(("wait", 0)), events.index(("forward", 0))
        )
        self.assertLess(
            events.index(("wait", 2)), events.index(("forward", 2))
        )
        self.assertLess(
            events.index(("release", 0)), events.index(("forward", 1))
        )

    def test_exception_releases_every_acquired_block(self):
        streamer, forward, events = self.make_streamer(3, forward_error=1)
        with self.assertRaisesRegex(RuntimeError, "forward failed"):
            streamer.run(forward)
        for index in range(3):
            self.assertIn(("release", index), events)

    def test_cancellation_stops_and_releases_transfers(self):
        streamer, forward, events = self.make_streamer(4)
        state = {"forwarded": 0}

        def cancel():
            state["forwarded"] += 1
            return state["forwarded"] >= 3

        with self.assertRaises(InterruptedError):
            streamer.run(forward, cancelled=cancel)
        released = {event[1] for event in events if event[0] == "release"}
        self.assertIn(0, released)
        self.assertIn(1, released)

    def test_synchronous_mode_has_no_prefetch_window(self):
        streamer, forward, events = self.make_streamer(2, prefetch=0)
        streamer.run(forward)
        self.assertLess(
            events.index(("forward", 0)), events.index(("start", 1))
        )

    def test_streamed_results_match_synchronous_order(self):
        blocks = ["a", "b", "c", "d"]
        synchronous = [str(index) + block for index, block in enumerate(blocks)]
        streamer, forward, _events = self.make_streamer(len(blocks))
        streamed = streamer.run(forward)
        self.assertEqual(streamed, list(range(len(blocks))))
        self.assertEqual(
            [str(index) + block for index, block in enumerate(blocks)],
            synchronous,
        )


class CudaBlockStreamerTests(unittest.TestCase):
    def test_restores_pinned_cpu_weights_without_gpu_to_cpu_copy_and_uses_stream_wait(self):
        transfers = []
        waits = []
        recorded_streams = []

        class FakeTensor:
            def __init__(self, name, device="cpu", pinned=False):
                self.name = name
                self.device = SimpleNamespace(type=device)
                self.pinned = pinned

            def numel(self):
                return 4

            def element_size(self):
                return 2

            def pin_memory(self):
                return FakeTensor(self.name, device="cpu", pinned=True)

            def to(self, target, non_blocking=False):
                transfers.append((self.name, self.device.type, target, non_blocking))
                return FakeTensor(self.name, device=str(target), pinned=False)

            def record_stream(self, stream):
                recorded_streams.append((self.name, stream))

        class FakeParam:
            def __init__(self, tensor):
                self.data = tensor

            def numel(self):
                return self.data.numel()

            def element_size(self):
                return self.data.element_size()

            def pin_memory(self):
                return self.data.pin_memory()

        class FakeBlock:
            def __init__(self, name):
                self.param = FakeParam(FakeTensor(name))
                self.pre_hooks = []
                self.post_hooks = []

            def parameters(self):
                return [self.param]

            def buffers(self):
                return []

            def register_forward_pre_hook(self, fn):
                self.pre_hooks.append(fn)
                return SimpleNamespace(remove=lambda: None)

            def register_forward_hook(self, fn):
                self.post_hooks.append(fn)
                return SimpleNamespace(remove=lambda: None)

            def forward(self):
                for fn in self.pre_hooks:
                    fn(self, ())
                seen_device = self.param.data.device.type
                for fn in self.post_hooks:
                    fn(self, (), None)
                return seen_device

        class FakeEvent:
            def record(self):
                return None

            def wait(self):
                waits.append("blocking_event_wait")

        class FakeStream:
            def __init__(self, label):
                self.label = label

            def wait_event(self, _event):
                waits.append(f"{self.label}.wait_event")

            def synchronize(self):
                return None

        compute_stream = FakeStream("compute")
        fake_cuda = SimpleNamespace(
            Stream=lambda: FakeStream("transfer"),
            Event=FakeEvent,
            stream=lambda _s: nullcontext(),
            current_stream=lambda: compute_stream,
        )
        fake_torch = SimpleNamespace(cuda=fake_cuda)

        blocks = [FakeBlock("b0"), FakeBlock("b1")]
        streamer = CudaBlockStreamer(
            blocks,
            torch_module=fake_torch,
            prefetch_blocks=1,
            pin_budget_bytes=1024,
            record_stream=True,
        ).install()

        pinned_refs = [block.param.data for block in blocks]
        self.assertTrue(all(ref.pinned for ref in pinned_refs))

        for _step in range(2):
            for block in blocks:
                self.assertEqual(block.forward(), "cuda")

        # Aucune copie GPU->CPU : les références CPU épinglées d'origine sont préservées.
        self.assertFalse(any(dst == "cpu" for _, _, dst, _ in transfers))
        for block, ref in zip(blocks, pinned_refs):
            self.assertIs(block.param.data, ref)
            self.assertTrue(block.param.data.pinned)

        # Synchronisation asynchrone GPU (wait_event sur le compute stream, pas event.wait bloquant).
        self.assertNotIn("blocking_event_wait", waits)
        self.assertIn("compute.wait_event", waits)
        self.assertTrue(recorded_streams)
        streamer.close()


if __name__ == "__main__":
    unittest.main()
