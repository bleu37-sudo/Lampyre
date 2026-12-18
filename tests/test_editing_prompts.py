import json
import unittest

from backend.editing import build_effective_prompt


class EffectivePromptTests(unittest.TestCase):
    def test_non_native_mask_preserves_valid_json_as_json(self):
        source = '{"edit_instruction":"Fermer les yeux","constraints":["garder la pose"]}'

        result = build_effective_prompt(
            source, has_mask_pixels=True, has_native_mask=False
        )
        structured = json.loads(result)

        self.assertEqual(structured["edit_instruction"], "Fermer les yeux")
        self.assertEqual(structured["constraints"][0], "garder la pose")
        self.assertIn("masked area", structured["constraints"][-1])

    def test_plain_text_keeps_existing_mask_instruction(self):
        result = build_effective_prompt(
            "Rendre la veste rouge",
            has_mask_pixels=True,
            has_native_mask=False,
        )

        self.assertIn("Rendre la veste rouge", result)
        self.assertIn("red-highlighted masked area", result)

    def test_empty_prompt_uses_existing_removal_instruction(self):
        result = build_effective_prompt(
            "", has_mask_pixels=True, has_native_mask=False
        )

        self.assertIn("Remove the object or content", result)

    def test_color_fidelity_clause_is_added_except_for_global_color_edits(self):
        from backend.colorimetry import PROMPT_FIDELITY_CLAUSE

        local = build_effective_prompt(
            "rends le chapeau rouge vif", has_mask_pixels=True,
            has_native_mask=True, color_fidelity=True,
        )
        self.assertIn(PROMPT_FIDELITY_CLAUSE, local)
        structured = json.loads(build_effective_prompt(
            '{"edit_instruction":"Remove the watch"}', has_mask_pixels=True,
            has_native_mask=False, color_fidelity=True,
        ))
        self.assertEqual(structured["constraints"][-1], PROMPT_FIDELITY_CLAUSE)
        for prompt in ("passe la photo en noir et blanc", "make it warmer",
                       "augmente le contraste"):
            with self.subTest(prompt=prompt):
                self.assertNotIn(PROMPT_FIDELITY_CLAUSE, build_effective_prompt(
                    prompt, has_mask_pixels=False, has_native_mask=True,
                    color_fidelity=True,
                ))
        self.assertNotIn(PROMPT_FIDELITY_CLAUSE, build_effective_prompt(
            "rends le chapeau rouge", has_mask_pixels=True, has_native_mask=True,
        ))


class ColorimetryTests(unittest.TestCase):
    def test_ciede2000_matches_reference_data(self):
        import numpy as np

        from backend.colorimetry import delta_e_2000

        # Sharma, Wu & Dalal (2005), paires 1, 13, 25 et 34.
        pairs = (
            ((50.0, 2.6772, -79.7751), (50.0, 0.0, -82.7485), 2.0425),
            ((50.0, 2.5, 0.0), (50.0, 0.0, -2.5), 4.3065),
            ((60.2574, -34.0099, 36.2677), (60.4626, -34.1751, 39.4387), 1.2644),
            ((2.0776, 0.0795, -1.135), (0.9033, -0.0636, -0.5514), 0.9082),
        )
        for first, second, expected in pairs:
            with self.subTest(expected=expected):
                self.assertAlmostEqual(
                    float(delta_e_2000(np.array(first), np.array(second))), expected, 3
                )

    def test_global_cast_is_removed_without_undoing_the_edit(self):
        import numpy as np

        from backend.colorimetry import color_fidelity, match_global_color

        rng = np.random.default_rng(3)
        height, width = 240, 320
        y, x = np.indices((height, width))
        source = np.stack((
            90 + 60 * x / width, 120 + 40 * y / height, 150 - 50 * x / width
        ), axis=-1) + rng.normal(0, 3, (height, width, 3))
        source = np.clip(source, 0, 255).astype(np.float32)
        edited = source.copy()
        edited[80:160, 120:200] = (210, 40, 40)            # retouche voulue
        edited = np.clip(edited * (1.04, 1.0, 0.95) + (3, 0, -2), 0, 255)  # dominante
        mask = np.zeros((height, width), dtype=bool)
        mask[70:170, 110:210] = True
        corrected, stats = match_global_color(source, edited, ~mask)
        self.assertTrue(stats["color_matched"])
        before = color_fidelity(source, edited, ~mask)
        after = color_fidelity(source, corrected, ~mask)
        self.assertGreater(before["delta_e_median"], 1.5)
        self.assertLess(after["delta_e_median"], 0.5)
        # Le rouge ajouté reste rouge : la correction est une petite
        # transformation globale, pas un retour à l'original.
        red = corrected[90:150, 130:190].mean(axis=(0, 1))
        self.assertGreater(red[0], 190)
        self.assertLess(red[1], 60)

    def test_strong_or_absent_drift_is_left_untouched(self):
        import numpy as np

        from backend.colorimetry import match_global_color

        rng = np.random.default_rng(4)
        source = np.clip(128 + rng.normal(0, 20, (120, 160, 3)), 0, 255).astype(np.float32)
        reference = np.ones((120, 160), dtype=bool)
        same, stats = match_global_color(source, source.copy(), reference)
        self.assertFalse(stats["color_matched"])
        np.testing.assert_array_equal(same, source)
        # Virage volontaire (sépia) : bien au-delà d'une dérive, non corrigé.
        sepia = np.clip(source * (1.2, 1.0, 0.7), 0, 255)
        kept, stats = match_global_color(source, sepia, reference)
        self.assertFalse(stats["color_matched"])
        np.testing.assert_array_equal(kept, sepia)


if __name__ == "__main__":
    unittest.main()
