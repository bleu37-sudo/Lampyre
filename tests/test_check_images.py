import os
import tempfile
import unittest

from PIL import Image

from scripts.check_images import (
    build_original_mask_overlay,
    case_edit_mask,
    case_mask_box,
    load_manifest,
    metric_reasons,
)


class CheckImagesManifestTests(unittest.TestCase):
    def test_alert_reason_describes_unmodified_target_zone(self):
        reasons = metric_reasons({
            "size_ok": True,
            "not_black": True,
            "inside_diff": 0.29,
            "inside_changed": False,
            "outside_diff": 0.0,
            "outside_preserved": True,
            "color_faithful": True,
        })

        self.assertIn("zone ciblée peu modifiée", reasons[0])
        self.assertIn("0.29", reasons[0])

    def test_original_mask_overlay_is_green_box_only(self):
        source = Image.new("RGB", (1000, 500), "white")
        case = {
            "image": "masked.jpg",
            "prompt": "test",
            "mask": [0.2, 0.3, 0.5, 0.7],
        }

        overlay = build_original_mask_overlay(source, case)

        self.assertIsNotNone(overlay)
        self.assertEqual(overlay.mode, "RGBA")
        sample = overlay.getpixel((200, 150))
        self.assertEqual(sample, (57, 255, 57, 255))

    def test_missing_mask_uses_full_metrics_box_and_empty_edit_mask(self):
        case = {"image": "full.jpg", "prompt": "change the sky"}

        self.assertEqual(case_mask_box((1920, 1080), case), (0, 0, 1920, 1080))
        mask = case_edit_mask((1920, 1080), case)
        self.assertEqual(mask.mode, "L")
        self.assertEqual(mask.getextrema(), (0, 0))

    def test_manifest_accepts_case_without_mask(self):
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "prompts.json")
            with open(path, "w", encoding="utf-8") as stream:
                stream.write(
                    '{"cases":[{"image":"full.jpg","prompt":"change the sky","type":"couleur"}]}'
                )

            cases = load_manifest(path)

        self.assertEqual(len(cases), 1)
        self.assertIsNone(cases[0].get("mask"))
