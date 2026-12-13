import unittest

from backend.low_vram.tiling_adapter import apply_vae_tiling, decide_vae_tiling


class FakeVae:
    def __init__(self):
        self.tiling = 0
        self.slicing = 0
        self.untiled = 0
        self.unsliced = 0

    def enable_tiling(self):
        self.tiling += 1

    def enable_slicing(self):
        self.slicing += 1

    def disable_tiling(self):
        self.untiled += 1

    def disable_slicing(self):
        self.unsliced += 1


class VaeTilingAdapterTests(unittest.TestCase):
    def test_low_vram_profiles_enable_adaptive_vae_tiling(self):
        decision = decide_vae_tiling(
            512, 512, profile=4, free_vram_mb=6000
        )
        vae = FakeVae()
        apply_vae_tiling(vae, decision)
        self.assertTrue(decision.enabled)
        self.assertEqual(vae.tiling, 1)
        self.assertEqual(vae.slicing, 1)

    def test_compact_high_vram_tile_disables_tiling(self):
        decision = decide_vae_tiling(
            512, 512, profile=0, free_vram_mb=20000
        )
        vae = FakeVae()
        apply_vae_tiling(vae, decision)
        self.assertFalse(decision.enabled)
        self.assertEqual(vae.untiled, 1)

    def test_identical_geometry_is_not_reconfigured(self):
        first = decide_vae_tiling(
            768, 768, profile=4, free_vram_mb=5000
        )
        second = decide_vae_tiling(
            768, 768, profile=4, free_vram_mb=5000, previous=first
        )
        vae = FakeVae()
        apply_vae_tiling(vae, first)
        apply_vae_tiling(vae, second)
        self.assertFalse(second.changed)
        self.assertEqual(vae.tiling, 1)

    def test_free_vram_forces_tiling_even_for_profile_zero(self):
        decision = decide_vae_tiling(
            256, 256, profile=0, free_vram_mb=2048
        )
        self.assertTrue(decision.enabled)


if __name__ == "__main__":
    unittest.main()
