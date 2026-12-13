import unittest

from PIL import Image

from backend.tiling import active_tiles, build_grid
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

    def test_selective_tiles_respect_minimum_mask_coverage(self):
        mask = Image.new("L", (1024, 512), 0)
        mask.paste(255, (500, 10, 502, 40))
        mask.paste(255, (520, 10, 600, 310))
        grid = build_grid((0, 0, 1024, 512), 512, 96)
        self.assertEqual(len(active_tiles(grid, mask, True, 0.0)), 2)
        selected = active_tiles(grid, mask, True, 0.01)
        self.assertEqual(len(selected), 1)
        self.assertEqual(selected[0]["box"], (416, 0, 928, 512))


if __name__ == "__main__":
    unittest.main()
