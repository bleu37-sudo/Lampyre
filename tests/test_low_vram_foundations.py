import builtins
import importlib
import sys
import unittest
from types import SimpleNamespace

from backend.low_vram.bootstrap import bootstrap_low_vram
from backend.low_vram.config import normalize_low_vram_settings
from backend.low_vram.profiler import VRAMProfiler


class LowVRAMImportContractTests(unittest.TestCase):
    def test_foundation_imports_do_not_require_ml_modules(self):
        blocked = {"torch", "diffusers", "transformers"}
        original_import = builtins.__import__

        def guarded_import(name, *args, **kwargs):
            if name.split(".", 1)[0] in blocked:
                raise AssertionError(f"unexpected ML import: {name}")
            return original_import(name, *args, **kwargs)

        for module_name in (
            "backend.low_vram.bootstrap",
            "backend.low_vram.config",
            "backend.low_vram.exceptions",
            "backend.low_vram.profiler",
        ):
            sys.modules.pop(module_name, None)
        builtins.__import__ = guarded_import
        try:
            for module_name in (
                "backend.low_vram.bootstrap",
                "backend.low_vram.config",
                "backend.low_vram.exceptions",
                "backend.low_vram.profiler",
            ):
                importlib.import_module(module_name)
        finally:
            builtins.__import__ = original_import


class LowVRAMConfigTests(unittest.TestCase):
    def test_defaults_are_preserved_and_invalid_values_are_bounded(self):
        normalized = normalize_low_vram_settings(
            {
                "low_vram_enabled": "yes",
                "low_vram_profile": 4,
                "native_work_mp": 0,
                "vram_safety_coefficient": 2,
                "working_vram_mb": -1,
                "pinned_memory": "unknown",
                "prefetch_blocks": 99,
                "quantization_mode": "fp8",
                "model_vram_budgets": {"*": 4096, "transformer": "auto", "bad": 1},
            }
        )
        self.assertTrue(normalized["low_vram_enabled"])
        self.assertEqual(normalized["low_vram_profile"], "4")
        self.assertEqual(normalized["native_work_mp"], 1.0)
        self.assertEqual(normalized["vram_safety_coefficient"], 0.85)
        self.assertEqual(normalized["working_vram_mb"], 1536)
        self.assertEqual(normalized["pinned_memory"], "partial")
        self.assertEqual(normalized["prefetch_blocks"], 1)
        self.assertEqual(normalized["quantization_mode"], "none")
        self.assertEqual(
            normalized["model_vram_budgets"],
            {"*": 4096.0, "transformer": "auto"},
        )

    def test_bootstrap_is_idempotent_and_runs_before_cuda(self):
        environ = {"PYTORCH_CUDA_ALLOC_CONF": "backend:native,max_split_size_mb:64"}
        first = bootstrap_low_vram({"low_vram_enabled": True}, environ=environ)
        second = bootstrap_low_vram({"low_vram_enabled": True}, environ=environ)

        self.assertEqual(first, second)
        self.assertEqual(
            environ["PYTORCH_CUDA_ALLOC_CONF"],
            "backend:native,max_split_size_mb:64",
        )
        self.assertEqual(environ["CUDA_MODULE_LOADING"], "LAZY")
        self.assertEqual(environ["LAMPYRE_LOW_VRAM_ENABLED"], "1")


class LowVRAMProfilerTests(unittest.TestCase):
    def test_snapshot_reads_injected_cuda_provider_without_importing_torch(self):
        cuda = SimpleNamespace(
            is_available=lambda: True,
            memory_allocated=lambda _device=0: 10 * 1024 ** 2,
            memory_reserved=lambda _device=0: 20 * 1024 ** 2,
            mem_get_info=lambda: (30 * 1024 ** 2, 100 * 1024 ** 2),
        )
        profiler = VRAMProfiler(SimpleNamespace(cuda=cuda))
        snapshot = profiler.snapshot("encode", "qwen", pinned_ram_mb=12.5)

        self.assertEqual(snapshot.vram_allocated_mb, 10.0)
        self.assertEqual(snapshot.vram_reserved_mb, 20.0)
        self.assertEqual(snapshot.vram_free_mb, 30.0)
        self.assertEqual(snapshot.pinned_ram_mb, 12.5)
        self.assertEqual(profiler.latest()["phase"], "encode")

    def test_snapshot_is_nonfatal_when_cuda_telemetry_fails(self):
        cuda = SimpleNamespace(
            is_available=lambda: True,
            memory_allocated=lambda _device=0: (_ for _ in ()).throw(
                RuntimeError("driver reset")
            ),
        )
        snapshot = VRAMProfiler(SimpleNamespace(cuda=cuda)).snapshot("release")
        self.assertEqual(snapshot.vram_allocated_mb, 0.0)


if __name__ == "__main__":
    unittest.main()
