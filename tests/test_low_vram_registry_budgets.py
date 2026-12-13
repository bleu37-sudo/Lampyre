import unittest
from types import SimpleNamespace

from backend.low_vram.budgets import build_placement_plan, calculate_budget
from backend.low_vram.exceptions import LowVRAMBudgetError, LowVRAMConfigError
from backend.low_vram.profiles import downgrade_profile, get_profile, select_profile
from backend.low_vram.registry import ModelRegistry


class FakeTensor:
    def __init__(self, elements, dtype="float16"):
        self.elements = elements
        self.dtype = dtype

    def numel(self):
        return self.elements

    def element_size(self):
        return 2


class FakeModule:
    def __init__(self, elements=0):
        self.tensor = FakeTensor(elements)
        self._parameters = (self.tensor,) if elements else ()

    def parameters(self, recurse=True):
        return iter(self._parameters)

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


def fake_pipeline(block_count=44):
    layers = FakeLayers(FakeModule(1024) for _ in range(block_count))
    language_layers = FakeLayers(FakeModule(512) for _ in range(3))
    text_encoder = SimpleNamespace(
        model=SimpleNamespace(
            visual=FakeModule(100),
            language_model=SimpleNamespace(layers=language_layers),
            lm_head=FakeModule(10),
        ),
        lm_head=FakeModule(10),
    )
    transformer = SimpleNamespace(
        layers=layers,
        noise_refiner=FakeLayers([FakeModule(20), FakeModule(20)]),
        perceiver=FakeModule(30),
        final_layer=FakeModule(40),
    )
    return SimpleNamespace(
        processor=FakeModule(),
        text_encoder=text_encoder,
        transformer=transformer,
        vae=FakeModule(50),
    )


class ModelRegistryTests(unittest.TestCase):
    def test_discovers_dynamic_dit_blocks_and_required_components(self):
        registry = ModelRegistry(fake_pipeline(44)).discover()
        self.assertEqual(len(registry.transformer_blocks), 44)
        self.assertIn("text_encoder.visual", registry.registrations)
        self.assertIn("transformer.perceiver", registry.registrations)
        self.assertIn("vae", registry.registrations)
        self.assertGreater(registry.get("transformer.layers").parameter_bytes, 0)

    def test_missing_component_has_an_informative_error(self):
        pipe = fake_pipeline()
        del pipe.vae
        with self.assertRaisesRegex(LowVRAMConfigError, "vae"):
            ModelRegistry(pipe).discover()

    def test_optional_lora_component_is_registered_when_present(self):
        pipe = fake_pipeline()
        pipe.lora = FakeModule(7)
        registry = ModelRegistry(pipe).discover()
        self.assertIn("optional.lora", registry.registrations)


class ProfileBudgetTests(unittest.TestCase):
    def test_working_vram_is_prioritized_over_percent(self):
        profile = get_profile(4)
        budget = calculate_budget(
            {
                "vram_safety_coefficient": 0.85,
                "working_vram_mb": 1536,
                "working_vram_percent": 0.5,
                "model_vram_budgets": {"*": "auto", "transformer": 2048},
            },
            profile,
            total_vram_mb=8192,
        )
        self.assertEqual(budget.safe_vram_mb, 8192 * 0.85)
        self.assertEqual(budget.working_vram_mb, 1536)
        self.assertAlmostEqual(budget.weight_budget_mb, 5427.2)
        self.assertEqual(budget.component_budgets_mb["transformer"], 2048)

    def test_insufficient_safe_margin_is_rejected(self):
        with self.assertRaises(LowVRAMBudgetError):
            calculate_budget(
                {"working_vram_mb": 7000},
                get_profile(4),
                total_vram_mb=8192,
            )

    def test_auto_profiles_cover_vram_ranges_and_oom_downgrade(self):
        high, _ = select_profile(
            {},
            total_vram_mb=24576,
            free_vram_mb=23000,
            ram_available_mb=16000,
            bf16_supported=True,
        )
        low, _ = select_profile(
            {},
            total_vram_mb=6144,
            free_vram_mb=5000,
            ram_available_mb=8000,
            bf16_supported=True,
        )
        minimum, _ = select_profile(
            {},
            total_vram_mb=4096,
            free_vram_mb=3000,
            ram_available_mb=6000,
            bf16_supported=True,
        )
        self.assertEqual(high.index, 0)
        self.assertEqual(low.index, 4)
        self.assertEqual(minimum.index, 5)
        self.assertEqual(downgrade_profile(low).index, 5)

    def test_placement_plan_marks_budget_overrun_explicitly(self):
        registry = ModelRegistry(fake_pipeline(2)).discover()
        budget = calculate_budget(
            {"working_vram_mb": 512},
            get_profile(4),
            total_vram_mb=2048,
        )
        plan = build_placement_plan(
            registry,
            get_profile(4),
            budget,
            persistent_bytes=32 * 1024 ** 2,
            activation_mb=100,
        )
        self.assertIn("profile", plan.to_dict())
        self.assertTrue(plan.current_block_bytes > 0)
        self.assertTrue(plan.valid)


if __name__ == "__main__":
    unittest.main()
