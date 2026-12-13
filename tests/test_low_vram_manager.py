import unittest
from types import SimpleNamespace

from backend.low_vram.exceptions import LowVRAMHookConflictError
from backend.low_vram.manager import LowVRAMManager, detect_hook_conflicts
from tests.test_low_vram_registry_budgets import fake_pipeline


class FakeCuda:
    @staticmethod
    def is_available():
        return False

    @staticmethod
    def synchronize():
        return None


class FakeTorch:
    cuda = FakeCuda()

    @staticmethod
    def device(value):
        return value


class LowVRAMManagerTests(unittest.TestCase):
    def manager(self, profile="4", offloader=None):
        settings = {
            "low_vram_enabled": True,
            "low_vram_profile": profile,
            "working_vram_mb": 512,
            "vram_safety_coefficient": 0.85,
        }
        return LowVRAMManager(
            settings,
            torch_module=FakeTorch,
            total_vram_mb=8192,
            free_vram_mb=7000,
            ram_available_mb=12000,
            offloader=offloader,
        )

    def test_hook_conflicts_are_detected_before_strategy_application(self):
        pipe = fake_pipeline()
        pipe.transformer._hf_hook = object()
        self.assertEqual(
            detect_hook_conflicts(pipe), {"transformer": "_hf_hook"}
        )
        manager = self.manager()
        manager.prepare()
        with self.assertRaises(LowVRAMHookConflictError):
            manager.attach(pipe)

    def test_only_manager_offloader_owns_low_vram_modules(self):
        calls = []

        def offloader(module, **kwargs):
            calls.append((module, kwargs))

        manager = self.manager(offloader=offloader)
        manager.prepare().attach(fake_pipeline()).apply_load_strategy()
        self.assertEqual(
            manager.managed_modules, {"text_encoder", "transformer", "vae"}
        )
        self.assertEqual(len(calls), 3)
        self.assertTrue(all(not call[1]["record_stream"] for call in calls))
        self.assertEqual(manager.strategy, "group_offload_profile_4")

    def test_phase_profiler_is_exported_and_cancel_checked(self):
        manager = self.manager(offloader=lambda _module, **_kwargs: None)
        manager.prepare().attach(fake_pipeline()).apply_load_strategy()
        with manager.phase("denoise"):
            pass
        status = manager.status()
        self.assertGreaterEqual(len(status["memory_history"]), 4)
        self.assertEqual(status["current_phase"], "denoise")

    def test_unload_all_rejects_unknown_keep_component(self):
        manager = self.manager(offloader=lambda _module, **_kwargs: None)
        manager.prepare().attach(fake_pipeline())
        with self.assertRaisesRegex(Exception, "inconnu|Composants"):
            manager.unload_all(("missing.component",))


if __name__ == "__main__":
    unittest.main()
