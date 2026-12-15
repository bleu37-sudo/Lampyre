import json
import threading
import unittest
from unittest.mock import Mock

from PIL import Image

from backend import assistant
from backend.engine import FiboTurboEngine, PROMPT_CONTEXT_MAX_SIDE


class PromptAssistantTests(unittest.TestCase):
    def test_json_output_is_extracted_and_indented_from_fenced_text(self):
        parsed = assistant.parse_enhancement_output(
            (
                '<analysis>Le sujet doit être mieux décrit.</analysis>\n'
                '<enhanced_prompt>```json\n'
                '{"short_description":"portrait","edit_instruction":"adoucir la peau",'
                '"constraints":["garder l’identité"]}\n```</enhanced_prompt>'
            ),
            "json",
        )

        self.assertTrue(parsed["valid_json"])
        self.assertEqual(parsed["analysis"], "Le sujet doit être mieux décrit.")
        self.assertEqual(json.loads(parsed["enhanced_prompt"])["short_description"], "portrait")
        self.assertIn("\n  ", parsed["enhanced_prompt"])

    def test_invalid_json_is_reported_without_guessing_a_replacement(self):
        parsed = assistant.parse_enhancement_output(
            '<enhanced_prompt>{"short_description":</enhanced_prompt>',
            "json",
        )

        self.assertFalse(parsed["valid_json"])
        self.assertIn('"short_description"', parsed["enhanced_prompt"])

    def test_detailed_output_preserves_text_and_analysis(self):
        parsed = assistant.parse_enhancement_output(
            "<analysis>Prompt trop vague.</analysis>\n"
            "<enhanced_prompt>Remplacer la veste par une veste en cuir noir, "
            "en conservant la lumière et la pose.</enhanced_prompt>",
            "detailed",
        )

        self.assertIsNone(parsed["valid_json"])
        self.assertEqual(parsed["analysis"], "Prompt trop vague.")
        self.assertIn("veste en cuir noir", parsed["enhanced_prompt"])

    def test_enhancement_settings_have_safe_bounded_limits(self):
        self.assertEqual(assistant.bounded_enhance_token_count(None, "detailed"), 320)
        self.assertEqual(assistant.bounded_enhance_token_count(None, "json"), 640)
        self.assertEqual(assistant.bounded_enhance_token_count(1, "json"), 64)
        self.assertEqual(assistant.bounded_enhance_token_count(5000, "json"), 1024)
        with self.assertRaises(ValueError):
            assistant.enhance_instruction("test", mode="unknown")

    def test_json_instruction_uses_dedicated_template_and_user_prompt(self):
        instruction = assistant.enhance_instruction(
            "ferme les yeux",
            mode="json",
            language="fr",
            has_image=True,
        )

        self.assertIn('specialized in generating and transforming image-editing prompts', instruction)
        self.assertIn('"source_reference": "image 1"', instruction)
        self.assertNotIn("<analysis>", instruction)
        self.assertTrue(instruction.rstrip().endswith("ferme les yeux"))

    def test_json_engine_passes_reduced_image_and_template_together(self):
        engine = FiboTurboEngine.__new__(FiboTurboEngine)
        engine._operation_lock = threading.RLock()
        engine.pipe = object()
        engine.device = "cpu"
        engine.emit_log = Mock()
        engine.flush_vram = Mock()
        captured = {}

        def generate(instruction, vis_img, max_new_tokens):
            captured["instruction"] = instruction
            captured["image"] = vis_img
            captured["max_new_tokens"] = max_new_tokens
            return '{"mode":"edit","source_reference":"image 1","edit_instruction":"Close the eyes."}'

        engine._generate_assistant_text_with_qwen = generate
        result = engine.enhance_prompt(
            prompt="ferme les yeux",
            mode="json",
            image=Image.new("RGB", (1600, 1000)),
        )

        self.assertTrue(result["valid_json"])
        self.assertEqual(
            max(captured["image"].size),
            PROMPT_CONTEXT_MAX_SIDE,
        )
        self.assertIn("### Expected JSON Schema", captured["instruction"])
        self.assertIn("ferme les yeux", captured["instruction"])
        self.assertEqual(captured["max_new_tokens"], 640)
        engine.flush_vram.assert_called_once_with("fin amélioration du prompt")

    def test_json_engine_rejects_missing_image(self):
        engine = FiboTurboEngine.__new__(FiboTurboEngine)
        engine._operation_lock = threading.RLock()
        engine.pipe = object()

        with self.assertRaisesRegex(ValueError, "image est requise"):
            engine.enhance_prompt(
                prompt="ferme les yeux",
                mode="json",
            )

    def test_long_free_prompt_is_condensed_and_short_or_json_prompts_are_kept(self):
        long_prompt = (
            "Supprimez la personne floue en arrière-plan (cycliste et autres "
            "personnes assises) tout en conservant l'arrière-plan naturel et les "
            "éléments de la scène intacts, avec une lumière douce du crépuscule."
        )
        engine = FiboTurboEngine.__new__(FiboTurboEngine)
        engine.pipe = Mock(text_encoder=object(), processor=object())
        engine.emit_log = Mock()
        captured = {}

        def generate(instruction, vis_img, max_new_tokens):
            captured["instruction"] = instruction
            captured["size"] = vis_img.size
            return '"Remove the blurry cyclist and all seated people in the background."'

        engine._generate_assistant_text_with_qwen = generate
        condensed = engine.condense_edit_prompt(
            long_prompt, Image.new("RGB", (3000, 2000))
        )

        self.assertEqual(
            condensed,
            "Remove the blurry cyclist and all seated people in the background.",
        )
        self.assertIn(long_prompt, captured["instruction"])
        self.assertEqual(max(captured["size"]), PROMPT_CONTEXT_MAX_SIDE)
        self.assertIsNone(engine.condense_edit_prompt(
            "Supprimer le cycliste", Image.new("RGB", (64, 64))
        ))
        self.assertIsNone(engine.condense_edit_prompt(
            '{"edit_instruction": "' + long_prompt + '"}',
            Image.new("RGB", (64, 64)),
        ))

    def test_invalid_condensed_prompt_keeps_original(self):
        self.assertIsNone(assistant.parse_condensed_prompt(""))
        self.assertIsNone(assistant.parse_condensed_prompt('{"a": 1}'))
        self.assertIsNone(assistant.parse_condensed_prompt("x" * 500))
        self.assertEqual(
            assistant.parse_condensed_prompt("Instruction: Remove the cyclist."),
            "Remove the cyclist.",
        )


if __name__ == "__main__":
    unittest.main()
