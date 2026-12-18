import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from PIL import Image

from backend import hardware
from backend.engine import FiboTurboEngine

# Message réel observé sur une carte 8 Go avec transformer NF4 résident.
USER_OOM_MESSAGE = (
    "CUDA out of memory. Tried to allocate 742.00 MiB. GPU 0 has a total capacity of "
    "8.00 GiB of which 2.87 GiB is free. 2.80 GiB allowed; Of the allocated memory "
    "3.95 GiB is allocated by PyTorch, and 186.22 MiB is reserved by PyTorch but "
    "unallocated."
)
# Mesures correspondantes : libre 2,87 GiB, alloué 3,95 GiB, réservé alloué + 186 MiB.
USER_SNAPSHOT = {
    "total_mb": 8192.0,
    "free_mb": 2939.0,
    "allocated_mb": 4045.0,
    "reserved_mb": 4231.0,
    "peak_mb": 4100.0,
}


class VramFractionTests(unittest.TestCase):
    def test_cap_accounts_for_weights_already_resident(self):
        # Ancienne formule : budget = libre seulement, plancher 35 % -> 2,8 Go < 3,95 Go alloués.
        old_cap_mb = max(0.35 * 8192.0, min(2939.0 * 0.88, 6400.0))
        self.assertLess(old_cap_mb, USER_SNAPSHOT["allocated_mb"])

        cap_mb, fraction = hardware.resolve_vram_fraction(
            8192.0,
            USER_SNAPSHOT["free_mb"],
            USER_SNAPSHOT["reserved_mb"],
            ratio=0.88,
            max_mb=6400.0,
            frac_cap=0.92,
        )
        self.assertGreater(cap_mb, USER_SNAPSHOT["reserved_mb"] + 768.0)
        self.assertAlmostEqual(cap_mb, 6309.6, delta=0.2)
        self.assertAlmostEqual(fraction * 8192.0, cap_mb, delta=1.0)

    def test_cap_never_drops_below_reserved_plus_headroom(self):
        cap_mb, _ = hardware.resolve_vram_fraction(
            8192.0, 100.0, 7000.0, ratio=0.88, max_mb=6400.0, frac_cap=0.94
        )
        self.assertGreaterEqual(cap_mb, min(7000.0 + 768.0, 8192.0 * 0.94))

    def test_empty_gpu_keeps_previous_behaviour(self):
        cap_mb, fraction = hardware.resolve_vram_fraction(
            8192.0, 7000.0, 0.0, ratio=0.88, max_mb=6400.0, frac_cap=0.92
        )
        self.assertEqual(cap_mb, 6160.0)
        self.assertAlmostEqual(fraction, 6160.0 / 8192.0)

    def test_engine_configures_fraction_from_free_plus_reserved(self):
        engine = FiboTurboEngine()
        engine.device = "cuda"
        notes = []
        with patch.object(
            engine, "_query_vram_mb", return_value=(8192.0, 2939.0)
        ), patch("torch.cuda.is_available", return_value=True), patch(
            "torch.cuda.memory_reserved", return_value=int(4231 * 1024 ** 2)
        ), patch("torch.cuda.set_per_process_memory_fraction") as set_fraction:
            engine._configure_vram_fraction("8gb", notify=notes.append)
        fraction = set_fraction.call_args.args[0]
        self.assertGreater(fraction * 8192.0, USER_SNAPSHOT["allocated_mb"] + 1500.0)
        self.assertAlmostEqual(engine._vram_cap_mb, fraction * 8192.0, delta=1.0)
        self.assertIn("déjà réservé", notes[0])


class OomDiagnosisTests(unittest.TestCase):
    def test_parsing_of_pytorch_message(self):
        self.assertAlmostEqual(hardware.parse_oom_request_mb(USER_OOM_MESSAGE), 742.0)
        self.assertAlmostEqual(hardware.parse_oom_allowed_mb(USER_OOM_MESSAGE), 2867.2)

    def test_cap_induced_oom_is_distinguished_from_physical_oom(self):
        self.assertTrue(hardware.is_cap_induced_oom(USER_OOM_MESSAGE, USER_SNAPSHOT))
        physical = dict(USER_SNAPSHOT, free_mb=300.0)
        self.assertFalse(hardware.is_cap_induced_oom(USER_OOM_MESSAGE, physical))
        hints = hardware.diagnose_oom(USER_OOM_MESSAGE, physical, 2867.0)
        self.assertTrue(any("VRAM physique insuffisante" in hint for hint in hints))

    def test_diagnosis_names_the_misconfigured_cap(self):
        hints = hardware.diagnose_oom(USER_OOM_MESSAGE, USER_SNAPSHOT, 2867.0)
        self.assertIn("Plafond de l'allocateur atteint", hints[0])
        self.assertTrue(any("supérieure au plafond" in hint for hint in hints))

    def test_engine_logs_full_oom_report_once(self):
        engine = FiboTurboEngine()
        engine.device = "cuda"
        engine._vram_cap_mb = 2867.0
        engine.offload_mode = "async_stream_offload (8gb)"
        logs = []
        engine.log_callback = logs.append
        exc = torch.cuda.OutOfMemoryError(USER_OOM_MESSAGE)
        with patch(
            "backend.hardware.cuda_memory_snapshot", return_value=USER_SNAPSHOT
        ):
            engine.log_oom_diagnostics(exc, "la retouche")
            engine.log_oom_diagnostics(exc, "la retouche")
        report = "\n".join(logs)
        self.assertEqual(report.count("[OOM] Mémoire GPU insuffisante"), 1)
        self.assertIn("libre=2939 Mo", report)
        self.assertIn("plafond allocateur=2867 Mo", report)
        self.assertIn("offload=async_stream_offload (8gb)", report)
        self.assertIn("Plafond de l'allocateur atteint", report)


class OomRecoveryTests(unittest.TestCase):
    def test_cap_is_relaxed_and_inference_retried_once(self):
        engine = FiboTurboEngine()
        engine.device = "cpu"
        engine._vram_cap_mb = 2867.0
        calls = []

        class _Pipe:
            def __call__(self, prompt=None, num_inference_steps=4, width=64, height=64):
                calls.append(prompt)
                if len(calls) == 1:
                    raise torch.cuda.OutOfMemoryError(USER_OOM_MESSAGE)
                return SimpleNamespace(images=[Image.new("RGB", (64, 64), (1, 2, 3))])

        engine.pipe = _Pipe()
        engine.device = "cuda"
        fractions = []
        with patch(
            "backend.hardware.cuda_memory_snapshot", return_value=USER_SNAPSHOT
        ), patch(
            "torch.cuda.set_per_process_memory_fraction",
            side_effect=lambda value, _device: fractions.append(value),
        ), patch("torch.cuda.empty_cache"):
            result = engine._call_pipeline_adaptively(
                "test",
                Image.new("RGB", (64, 64)),
                Image.new("L", (64, 64), 0),
                4,
                1.0,
                64,
                64,
                None,
            )
        self.assertEqual(result.size, (64, 64))
        self.assertEqual(len(calls), 2)
        self.assertEqual(len(fractions), 1)
        self.assertGreater(fractions[0] * 8192.0, 2867.0 + 1000.0)
        self.assertLessEqual(fractions[0], 0.94)

    def test_real_physical_oom_is_not_retried_and_is_diagnosed(self):
        engine = FiboTurboEngine()
        engine.device = "cuda"
        engine._vram_cap_mb = 6000.0
        logs = []
        engine.log_callback = logs.append
        physical = dict(USER_SNAPSHOT, free_mb=300.0)

        class _Pipe:
            calls = 0

            def __call__(self, prompt=None, num_inference_steps=4, width=64, height=64):
                type(self).calls += 1
                raise torch.cuda.OutOfMemoryError(USER_OOM_MESSAGE)

        engine.pipe = _Pipe()
        with patch("backend.hardware.cuda_memory_snapshot", return_value=physical):
            with self.assertRaises(torch.cuda.OutOfMemoryError):
                engine._call_pipeline_adaptively(
                    "test",
                    Image.new("RGB", (64, 64)),
                    Image.new("L", (64, 64), 0),
                    4,
                    1.0,
                    64,
                    64,
                    None,
                )
        self.assertEqual(_Pipe.calls, 1)
        report = "\n".join(logs)
        self.assertIn("[OOM] Mémoire GPU insuffisante", report)
        self.assertIn("VRAM physique insuffisante", report)

    def test_qwen_residency_is_bounded_by_allocator_cap(self):
        engine = FiboTurboEngine()
        engine.device = "cuda"
        engine._small_vram_tuning = SimpleNamespace(qwen_resident_vram_mb=5000.0)
        engine._vram_cap_mb = 6310.0
        with patch("torch.cuda.memory_reserved", return_value=int(4231 * 1024 ** 2)):
            self.assertAlmostEqual(engine._qwen_residency_budget_mb(), 579.0, delta=1.0)
        with patch("torch.cuda.memory_reserved", return_value=int(6000 * 1024 ** 2)):
            self.assertEqual(engine._qwen_residency_budget_mb(), 0.0)
        engine._small_vram_tuning = None
        engine._active_legacy_spec = None
        self.assertEqual(engine._qwen_residency_budget_mb(), 0.0)


class PromptCacheOomTests(unittest.TestCase):
    def test_oom_during_prompt_encoding_is_not_swallowed(self):
        engine = FiboTurboEngine()
        engine.device = "cpu"
        engine._small_vram_tuning = SimpleNamespace(enable_prompt_cache=True)

        class _Pipe:
            text_encoder_image_size = 512
            default_sample_size = 8
            vae_scale_factor = 8
            image_processor = SimpleNamespace(
                preprocess=lambda images, **_kwargs: (images, images)
            )

            def encode_prompt(self, prompt=None, image=None, device=None):
                raise torch.cuda.OutOfMemoryError(USER_OOM_MESSAGE)

        engine.pipe = _Pipe()
        image = Image.new("RGB", (32, 32))
        with self.assertRaises(torch.cuda.OutOfMemoryError):
            engine._try_apply_cached_prompt_embeds(
                {"prompt": "x", "image": image, "width": 32, "height": 32},
                {"prompt", "prompt_embeds"},
                "x",
                image,
                32,
                32,
                1,
            )


if __name__ == "__main__":
    unittest.main()
