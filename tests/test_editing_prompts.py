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


if __name__ == "__main__":
    unittest.main()
