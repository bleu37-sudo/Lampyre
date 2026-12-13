#!/usr/bin/env python
import argparse
import os
import sys
from types import SimpleNamespace


ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from backend.low_vram.budgets import calculate_budget
from backend.low_vram.pinning import PinningManager
from backend.low_vram.profiles import get_profile, select_profile
from backend.low_vram.quantization import inspect_checkpoint_quantization
from backend.low_vram.registry import ModelRegistry
from backend.low_vram.resolution import build_resolution_estimate
from backend.low_vram.streaming import BlockStreamer


class FakeTensor:
    def __init__(self, elements):
        self.elements = elements
        self.dtype = "float16"

    def numel(self):
        return self.elements

    def element_size(self):
        return 2


class FakeModule:
    def __init__(self, elements=0):
        self.parameter = FakeTensor(elements) if elements else None

    def parameters(self, recurse=True):
        return iter((self.parameter,) if self.parameter is not None else ())

    def buffers(self, recurse=True):
        return iter(())


class FakeLayers(list):
    def parameters(self, recurse=True):
        return iter(
            parameter
            for block in self
            for parameter in block.parameters(recurse=recurse)
        )

    def buffers(self, recurse=True):
        return iter(())


def fake_pipeline():
    layers = FakeLayers(FakeModule(1024) for _ in range(44))
    language = FakeLayers(FakeModule(512) for _ in range(36))
    text_encoder = SimpleNamespace(
        model=SimpleNamespace(
            visual=FakeModule(64),
            language_model=SimpleNamespace(layers=language),
            lm_head=FakeModule(8),
        ),
        lm_head=FakeModule(8),
    )
    return SimpleNamespace(
        processor=FakeModule(),
        text_encoder=text_encoder,
        transformer=SimpleNamespace(
            layers=layers,
            noise_refiner=FakeLayers([FakeModule(4), FakeModule(4)]),
            perceiver=FakeModule(8),
            final_layer=FakeModule(8),
        ),
        vae=FakeModule(16),
    )


def cpu_checks(profile_value: str, checkpoint_dir: str | None) -> None:
    estimate = build_resolution_estimate(
        1920,
        1080,
        {"native_work_mp": 1.0, "resolution_policy": "ask"},
    )
    assert estimate["resolution_decision_required"]
    assert estimate["resize_proposal"][0] % 16 == 0
    assert estimate["resize_proposal"][1] % 16 == 0

    profile = get_profile(profile_value) if profile_value != "auto" else select_profile(
        {},
        total_vram_mb=8192,
        free_vram_mb=7000,
        ram_available_mb=12000,
        bf16_supported=True,
    )[0]
    budget = calculate_budget(
        {
            "working_vram_mb": 1536,
            "vram_safety_coefficient": 0.85,
        },
        profile,
        total_vram_mb=8192,
    )
    assert budget.working_vram_mb == 1536
    assert budget.safe_vram_mb == 8192 * 0.85

    registry = ModelRegistry(fake_pipeline()).discover()
    assert len(registry.transformer_blocks) == 44
    pinning = PinningManager(
        {"pinned_memory": "partial", "partial_pinning": True},
        ram_available_mb=12000,
        pinned_allocator=lambda size: ("pinned", size),
        pageable_allocator=lambda size: ("pageable", size),
        platform="nt",
    )
    assert pinning.reserve_staging_ring([1024])[0].pinned

    order = []
    streamer = BlockStreamer(
        [0, 1, 2],
        start_transfer=lambda index, _block: order.append(("copy", index))
        or index,
        wait_transfer=lambda handle: order.append(("wait", handle)),
        release_block=lambda index, _block: order.append(("release", index)),
    )
    assert streamer.run(
        lambda index, _block: order.append(("forward", index)) or index
    ) == [0, 1, 2]
    assert order.index(("copy", 1)) < order.index(("forward", 0))
    assert order.index(("wait", 0)) < order.index(("forward", 0))

    report = inspect_checkpoint_quantization(checkpoint_dir, fake_pipeline())
    print(
        "[CPU OK] resolution, profils, budgets, registre, pinning, streaming "
        f"et checkpoint (quantifié={report.quantized})."
    )


def cuda_checks() -> None:
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError("Le mode --cuda requiert PyTorch.") from exc
    if not torch.cuda.is_available():
        print("[CUDA IGNORÉ] CUDA indisponible sur cette machine.")
        return

    from backend.low_vram.profiler import VRAMProfiler

    stream = torch.cuda.Stream()
    event = torch.cuda.Event()
    with torch.cuda.stream(stream):
        host = torch.empty(1024, pin_memory=True)
        device = host.to("cuda", non_blocking=True)
        event.record()
    event.wait()
    torch.cuda.current_stream().wait_stream(stream)
    assert device.device.type == "cuda"
    snapshot = VRAMProfiler(torch).snapshot("verification", "cuda")
    assert snapshot.vram_free_mb >= 0
    stream.synchronize()
    print("[CUDA OK] stream, event, transfert pinned, préfetch et profiler validés.")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Vérifie les contrats Low-VRAM Lampyre."
    )
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--cuda", action="store_true")
    parser.add_argument("--checkpoint-dir")
    parser.add_argument("--profile", default="auto")
    args = parser.parse_args()
    if not args.cpu and not args.cuda:
        args.cpu = True
    if args.cpu:
        cpu_checks(args.profile, args.checkpoint_dir)
    if args.cuda:
        cuda_checks()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
