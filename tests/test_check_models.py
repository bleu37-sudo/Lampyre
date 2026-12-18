import os
import sys
import unittest

import numpy as np
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))

import check_models as cm  # noqa: E402


class SyntheticSceneAndMetricsTests(unittest.TestCase):
    def test_scene_is_deterministic_and_mask_covers_the_target(self):
        first, mask, box = cm.synthetic_scene(512)
        second, _, _ = cm.synthetic_scene(512)
        self.assertEqual(first.tobytes(), second.tobytes())
        self.assertEqual(mask.getbbox(), (box[0], box[1], box[2] + 1, box[3] + 1))

    def test_output_checks_accept_a_local_edit_and_reject_failures(self):
        source, _, box = cm.synthetic_scene(512)
        edited = source.copy()
        edited.paste((220, 30, 30), box)
        self.assertTrue(cm.output_checks(source, edited, box)["passed"])

        black = Image.new("RGB", source.size, (0, 0, 0))
        self.assertFalse(cm.output_checks(source, black, box)["not_black"])
        self.assertFalse(cm.output_checks(source, source, box)["inside_changed"])
        shifted = Image.fromarray((np.asarray(edited, dtype=np.int16) // 2).astype(np.uint8))
        self.assertFalse(cm.output_checks(source, shifted, box)["outside_preserved"])
        self.assertFalse(cm.output_checks(source, edited.resize((256, 256)), box)["passed"])

    def test_ssim_is_one_for_identical_images_and_lower_otherwise(self):
        source, _, _ = cm.synthetic_scene(256)
        self.assertAlmostEqual(cm.ssim(source, source), 1.0, places=5)
        noisy = Image.fromarray(
            np.random.default_rng(0).integers(0, 255, (256, 256, 3), dtype=np.uint8)
        )
        self.assertLess(cm.ssim(source, noisy), 0.5)


class MatrixTests(unittest.TestCase):
    def test_case_ids_are_unique_and_selection_honours_quick_and_ids(self):
        cases = cm.build_cases()
        ids = [case.case_id for case in cases]
        self.assertEqual(len(ids), len(set(ids)))
        self.assertEqual(ids[0], "F1")
        quick = cm.select_cases(cases, None, quick=True)
        self.assertTrue(all(case.quick for case in quick))
        self.assertLess(len(quick), len(cases))
        self.assertEqual([c.case_id for c in cm.select_cases(cases, "F4,S1", quick=True)], ["F4", "S1"])
        with self.assertRaises(ValueError):
            cm.select_cases(cases, "F4,ZZ", quick=False)

    def test_comparisons_reference_existing_cases(self):
        ids = {case.case_id for case in cm.build_cases()}
        for case in cm.build_cases():
            for ref in (case.compare_to, case.identical_to):
                if ref:
                    self.assertIn(ref, ids, case.case_id)

    def test_skip_rules(self):
        cases = {case.case_id: case for case in cm.build_cases()}
        kwargs = {
            "package_available": lambda name: name != "torchao",
            "hf_cached": lambda repo: repo.endswith("4B"),
            "sr_downloaded": lambda: False,
            "real_total_mb": 32607.0,
        }
        self.assertIn("torchao", cm.missing_requirements(cases["F5"], **kwargs))
        self.assertIsNone(cm.missing_requirements(cases["M1"], **kwargs))
        self.assertIn("--download", cm.missing_requirements(cases["M2"], **kwargs))
        self.assertIn("--download", cm.missing_requirements(cases["S1"], **kwargs))
        small_card = dict(kwargs, real_total_mb=8192.0)
        self.assertIn("trop petite", cm.missing_requirements(cases["F4"], **small_card))
        self.assertIn("24 Go", cm.missing_requirements(cases["F1"], **small_card))

    def test_simulated_fraction_and_expectations(self):
        self.assertEqual(cm.simulated_fraction(None, 32000.0), 1.0)
        self.assertAlmostEqual(cm.simulated_fraction(8000, 32000.0), 0.25)
        state = {"weight_format": "nf4", "placement": "resident", "pin_mode": "on_the_fly", "variant": "official"}
        self.assertEqual(cm.evaluate_expectations({"weight": "nf4", "placement": "resident"}, state), [])
        errors = cm.evaluate_expectations({"variant": "hybrid_nf4", "pin_not": "on_the_fly"}, state)
        self.assertEqual(len(errors), 2)

    def test_generated_text_must_be_meaningful(self):
        self.assertTrue(cm.meaningful_text("Un grand carré bleu profond"))
        self.assertFalse(cm.meaningful_text("!!!!!!!!!!!!!!!!!!!!!!!!"))
        self.assertFalse(cm.meaningful_text("court"))


if __name__ == "__main__":
    unittest.main()
