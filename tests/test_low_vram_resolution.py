import unittest

from backend.low_vram.resolution import (
    aligned_resize_dimensions,
    build_resolution_estimate,
)


class ResolutionEstimateTests(unittest.TestCase):
    def test_1024_square_does_not_require_a_decision(self):
        estimate = build_resolution_estimate(
            1024, 1024, {"native_work_mp": 1.0, "resolution_policy": "ask"}
        )
        self.assertFalse(estimate["native_limit_exceeded"])
        self.assertFalse(estimate["resolution_decision_required"])

    def test_large_images_are_preserved_until_policy_is_chosen(self):
        estimate = build_resolution_estimate(
            1920, 1080, {"native_work_mp": 1.0, "resolution_policy": "ask"}
        )
        self.assertTrue(estimate["native_limit_exceeded"])
        self.assertTrue(estimate["resolution_decision_required"])
        self.assertEqual(estimate["resolution_policy"], "ask")
        self.assertEqual(len(estimate["resize_proposal"]), 2)

    def test_resize_preserves_ratio_and_uses_sixteen_pixel_alignment(self):
        for width, height in (
            (1920, 1080),
            (1080, 1920),
            (3840, 2160),
            (8000, 1000),
        ):
            resized_width, resized_height = aligned_resize_dimensions(
                width, height, 1.0
            )
            with self.subTest(source=(width, height)):
                self.assertEqual(resized_width % 16, 0)
                self.assertEqual(resized_height % 16, 0)
                self.assertLessEqual(resized_width * resized_height, 1_000_000)
                self.assertLess(
                    abs(
                        (resized_width / resized_height) - (width / height)
                    ),
                    0.02,
                )

    def test_threshold_is_configurable(self):
        for megapixels, should_exceed in (
            (0.5, True),
            (1.0, False),
            (2.0, False),
        ):
            estimate = build_resolution_estimate(
                1000,
                1000,
                {"native_work_mp": megapixels, "resolution_policy": "tiles"},
            )
            self.assertEqual(
                estimate["native_limit_exceeded"], should_exceed
            )
            self.assertFalse(estimate["resolution_decision_required"])

    def test_explicit_policy_overrides_config_for_noninteractive_api(self):
        estimate = build_resolution_estimate(
            1920,
            1080,
            {"native_work_mp": 1.0, "resolution_policy": "ask"},
            explicit_policy="tiles",
        )
        self.assertEqual(estimate["resolution_policy"], "tiles")
        self.assertFalse(estimate["resolution_decision_required"])

    def test_explicit_native_policy_preserves_selected_resolution(self):
        estimate = build_resolution_estimate(
            6000,
            4000,
            {"native_work_mp": 1.0, "resolution_policy": "ask"},
            explicit_policy="native",
        )
        self.assertEqual(estimate["resolution_policy"], "native")
        self.assertFalse(estimate["resolution_decision_required"])

    def test_global_hr_mode_preserves_large_native_resolution_without_prompting(self):
        estimate = build_resolution_estimate(
            6000,
            4000,
            {
                "edit_mode": "global_then_hr_tiles",
                "resolution_policy": "ask",
            },
        )
        self.assertEqual(estimate["edit_mode"], "global_then_hr_tiles")
        self.assertEqual(estimate["resolution_policy"], "tiles")
        self.assertFalse(estimate["resolution_decision_required"])

    def test_global_hr_mode_can_activate_automatically_above_threshold(self):
        estimate = build_resolution_estimate(
            4000,
            3000,
            {
                "edit_mode": "standard",
                "hr_auto_enabled": True,
                "hr_auto_threshold_mp": 10.0,
                "resolution_policy": "ask",
            },
        )
        self.assertEqual(estimate["edit_mode"], "global_then_hr_tiles")
        self.assertEqual(estimate["resolution_policy"], "tiles")
        self.assertFalse(estimate["resolution_decision_required"])


if __name__ == "__main__":
    unittest.main()
