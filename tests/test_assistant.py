import json
import threading
import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import torch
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

        def generate(instruction, vis_img, max_new_tokens, stop_text=None):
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

    def test_edit_reuses_instruction_prepared_while_qwen_was_loaded(self):
        engine = FiboTurboEngine.__new__(FiboTurboEngine)
        engine._operation_lock = threading.RLock()
        engine.pipe = object()
        engine.device = "cpu"
        engine.emit_log = Mock()
        engine.flush_vram = Mock()
        enhanced = (
            "Supprimer le cycliste flou en arrière-plan et toutes les personnes assises, "
            "en préservant la continuité naturelle du décor, la lumière douce du soir "
            "et la texture du pavé."
        )
        engine._generate_assistant_text_with_qwen = Mock(side_effect=[
            f"<analysis>Ok.</analysis><enhanced_prompt>{enhanced}</enhanced_prompt>",
            "Remove the blurry cyclist and all seated people.",
        ])

        result = engine.enhance_prompt(
            prompt="enlève le cycliste", image=Image.new("RGB", (64, 64))
        )
        enhance_call, condense_call = engine._generate_assistant_text_with_qwen.call_args_list
        self.assertEqual(enhance_call.kwargs["stop_text"], "</enhanced_prompt>")
        self.assertEqual(
            condense_call.kwargs["instruction"], assistant.condense_instruction(enhanced)
        )
        engine._generate_assistant_text_with_qwen.reset_mock()

        condensed = engine.condense_edit_prompt(
            "  " + result["enhanced_prompt"].replace(" ", "  "),
            Image.new("RGB", (64, 64)),
        )

        self.assertEqual(condensed, "Remove the blurry cyclist and all seated people.")
        engine._generate_assistant_text_with_qwen.assert_not_called()

    def test_assistant_loads_only_qwen_when_fibo_is_not_loaded(self):
        engine = FiboTurboEngine.__new__(FiboTurboEngine)
        engine._operation_lock = threading.RLock()
        engine.pipe = None
        engine.device = "cpu"
        engine.emit_log = Mock()
        engine.flush_vram = Mock()
        engine.load_model = Mock()
        engine.load_prompt_encoder = Mock(return_value=True)
        engine.is_prompt_encoder_ready = Mock(return_value=False)
        engine._generate_assistant_text_with_qwen = Mock(
            return_value="<enhanced_prompt>Lumière plus douce.</enhanced_prompt>"
        )

        engine.enhance_prompt(prompt="lumière plus douce")

        engine.load_prompt_encoder.assert_called_once()
        engine.load_model.assert_not_called()

        engine.load_prompt_encoder.return_value = False
        engine.enhance_prompt(prompt="lumière plus douce")
        engine.load_model.assert_called_once()

    def test_qwen_decode_stops_on_marker_and_on_both_end_of_turn_tokens(self):
        vocabulary = {1: "<edit_instruction>", 2: "Remove", 3: "</edit_instruction>", 4: "tail",
                      151643: "<|endoftext|>", 151645: "<|im_end|>"}

        class Tokenizer:
            eos_token_id = 151645
            unk_token_id = None

            def convert_tokens_to_ids(self, token):
                return {"<|im_end|>": 151645, "<|endoftext|>": 151643}[token]

            def decode(self, ids, skip_special_tokens=False):
                return "".join(vocabulary[i] for i in ids)

        class TextEncoder:
            def __init__(self, script):
                self.script = list(script)
                self.calls = 0

            def forward(self, input_ids=None, use_cache=True, past_key_values=None, **_):
                return None

            def __call__(self, **kwargs):
                logits = torch.zeros(1, 1, 151646)
                logits[0, -1, self.script[self.calls]] = 1.0
                self.calls += 1
                return SimpleNamespace(logits=logits, past_key_values=None)

        engine = FiboTurboEngine.__new__(FiboTurboEngine)
        engine.pipe = None
        engine.emit_log = Mock()
        engine._qwen_residency_budget_mb = Mock(return_value=0.0)
        processor = SimpleNamespace(tokenizer=Tokenizer())

        marker_encoder = TextEncoder([1, 2, 3, 4, 4])
        text = engine._run_qwen_decode(
            marker_encoder, processor, {}, 50, stop_text="</edit_instruction>"
        )
        self.assertEqual(text, "<edit_instruction>Remove</edit_instruction>")
        self.assertEqual(marker_encoder.calls, 3)
        self.assertEqual(engine.last_assistant_timings_ms["stop"], "marker")

        engine._run_qwen_decode(TextEncoder([2, 151643, 4]), processor, {}, 50)
        self.assertEqual(engine.last_assistant_timings_ms["stop"], "eos")
        self.assertEqual(engine.last_assistant_timings_ms["tokens"], 1)

    def test_qwen_decode_uses_modern_cache_without_legacy_output_access(self):
        class Tokenizer:
            eos_token_id = 9
            unk_token_id = None

            def decode(self, ids, skip_special_tokens=False):
                return "x" * len(ids)

        class Output:
            def __init__(self, token):
                self.logits = torch.zeros(1, 1, 10)
                self.logits[0, -1, token] = 1.0
                self.cache = object()

            @property
            def past_key_values(self):
                raise AssertionError("deprecated output alias was accessed")

        class TextEncoder:
            def __init__(self):
                self.calls = []

            def forward(self, input_ids=None, use_cache=True, cache=None, **_):
                return None

            def __call__(self, **kwargs):
                self.calls.append(kwargs)
                token = 1 if len(self.calls) == 1 else self.eos_token_id
                return Output(token)

            eos_token_id = 9

        engine = FiboTurboEngine.__new__(FiboTurboEngine)
        engine.pipe = None
        engine.emit_log = Mock()
        engine._qwen_residency_budget_mb = Mock(return_value=0.0)
        processor = SimpleNamespace(tokenizer=Tokenizer())
        text_encoder = TextEncoder()

        text = engine._run_qwen_decode(text_encoder, processor, {}, 3)

        self.assertEqual(text, "x")
        self.assertIn("cache", text_encoder.calls[1])
        self.assertNotIn("past_key_values", text_encoder.calls[1])

    def test_qwen_oom_retries_with_fewer_resident_layers_and_remembers_it(self):
        from contextlib import contextmanager

        budgets = []

        class Streamer:
            layers = [object()] * 36

            @contextmanager
            def temporary_vram_residency(self, budget_mb):
                budgets.append(budget_mb)
                yield int(budget_mb // 185)

        class Tokenizer:
            eos_token_id = 7
            unk_token_id = None

            def decode(self, ids, skip_special_tokens=False):
                return "ok" * len(ids)

        class TextEncoder:
            _lampyre_qwen_streamer = Streamer()

            def forward(self, input_ids=None, use_cache=True, past_key_values=None, **_):
                return None

            def __call__(self, **kwargs):
                if len(budgets) == 1:
                    raise RuntimeError("CUDA out of memory. Tried to allocate 742.00 MiB")
                logits = torch.zeros(1, 1, 8)
                logits[0, -1, 7] = 1.0
                return SimpleNamespace(logits=logits, past_key_values=None)

        engine = FiboTurboEngine.__new__(FiboTurboEngine)
        engine.pipe = None
        engine.emit_log = Mock()
        engine.flush_vram = Mock()
        engine._qwen_residency_budget_mb = Mock(return_value=3000.0)
        processor = SimpleNamespace(tokenizer=Tokenizer())

        engine._run_qwen_decode(TextEncoder(), processor, {}, 10)

        self.assertEqual(budgets[0], 3000.0)
        self.assertLess(budgets[1], budgets[0])
        engine.flush_vram.assert_called_once()
        engine._run_qwen_decode(TextEncoder(), processor, {}, 10)
        self.assertEqual(budgets[2], budgets[1])

    def test_fibo_yields_only_needed_blocks_when_ram_and_vram_allow_it(self):
        from unittest.mock import patch

        transformer = torch.nn.Module()
        transformer.layers = torch.nn.ModuleList(
            [torch.nn.Linear(512, 512) for _ in range(4)]  # 1 Mo par bloc
        )
        text_encoder = torch.nn.Linear(1024, 1024)  # 4 Mo
        text_encoder._lampyre_offload_registry = []
        engine = FiboTurboEngine.__new__(FiboTurboEngine)
        engine.pipe = SimpleNamespace(transformer=transformer)
        engine.device = "cuda"
        engine.low_vram_manager = None
        engine._transformer_placement_applied = "resident"
        engine.emit_log = Mock()

        def plan(ram_mb, free_vram_mb):
            engine._available_vram_mb = Mock(return_value=free_vram_mb)
            with (
                patch("backend.engine.torch.cuda.is_available", return_value=True),
                patch("backend.engine.query_system_ram_mb", return_value=(0.0, ram_mb)),
                patch("backend.engine.ASSISTANT_RAM_MARGIN_MB", 10.0),
                patch("backend.engine.QWEN_RESIDENCY_HEADROOM_MB", 0.0),
            ):
                return engine._fibo_vram_yield_plan(text_encoder)

        blocks, moved_mb = plan(100.0, free_vram_mb=2.0)  # déficit 2 Mo -> 2 blocs
        self.assertEqual(blocks, [transformer.layers[3], transformer.layers[2]])
        self.assertGreaterEqual(moved_mb, 2.0)
        self.assertEqual(plan(100.0, free_vram_mb=10.0), ([], 0.0))  # Qwen tient déjà
        self.assertIsNone(plan(11.0, free_vram_mb=2.0))  # RAM insuffisante
        self.assertIsNone(plan(100.0, free_vram_mb=-1.0))  # même tous les blocs ne suffisent pas
        engine._transformer_placement_applied = "stream"
        self.assertIsNone(plan(100.0, free_vram_mb=2.0))
        engine._transformer_placement_applied = "resident"
        transformer.is_loaded_in_4bit = True
        self.assertIsNone(plan(100.0, free_vram_mb=2.0))


if __name__ == "__main__":
    unittest.main()
