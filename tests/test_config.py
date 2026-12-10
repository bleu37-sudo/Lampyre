import json
import os
import tempfile
import unittest

import backend.config as config
from backend.config import DEFAULT_SETTINGS, normalize_settings


class SettingsValidationTests(unittest.TestCase):
    def test_invalid_values_fall_back_to_safe_defaults(self):
        normalized = normalize_settings(
            {
                "crop_padding": "invalid",
                "feather_px": -10,
                "max_edit_side": 999999,
                "steps": 99,
                "guidance_scale": "nan",
                "hq_overlap_px": 123,
                "prompt_encoder": "unknown",
                "vram_profile": "ultra",
                "hq_mode": "not-a-boolean",
            }
        )
        self.assertEqual(normalized["crop_padding"], DEFAULT_SETTINGS["crop_padding"])
        self.assertEqual(normalized["feather_px"], DEFAULT_SETTINGS["feather_px"])
        self.assertEqual(normalized["max_edit_side"], DEFAULT_SETTINGS["max_edit_side"])
        self.assertEqual(normalized["steps"], DEFAULT_SETTINGS["steps"])
        self.assertEqual(
            normalized["guidance_scale"], DEFAULT_SETTINGS["guidance_scale"]
        )
        self.assertIn(normalized["hq_overlap_px"], (64, 96, 128))
        self.assertEqual(normalized["prompt_encoder"], "qwen3-vl")
        self.assertEqual(normalized["vram_profile"], "auto")
        self.assertEqual(normalized["hq_mode"], DEFAULT_SETTINGS["hq_mode"])

    def test_boolean_and_integer_strings_are_normalized(self):
        normalized = normalize_settings(
            {
                "hq_mode": "true",
                "auto_unload_idle": "0",
                "steps": "6",
                "seed": "123",
            }
        )
        self.assertTrue(normalized["hq_mode"])
        self.assertFalse(normalized["auto_unload_idle"])
        self.assertEqual(normalized["steps"], 6)
        self.assertEqual(normalized["seed"], 123)


class ConfigPersistenceTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.original_data_dir = config.DATA_DIR
        self.original_path = config.CONFIG_PATH
        config.DATA_DIR = self.temp_dir.name
        config.CONFIG_PATH = os.path.join(self.temp_dir.name, "config.json")
        config._cached_config = None
        config._cached_mtime_ns = None

    def tearDown(self):
        config.DATA_DIR = self.original_data_dir
        config.CONFIG_PATH = self.original_path
        config._cached_config = None
        config._cached_mtime_ns = None
        self.temp_dir.cleanup()

    def test_save_is_normalized_and_reloaded_from_memory_and_disk(self):
        saved = config.save_config(
            {
                "hf_token": " token ",
                "settings": {"steps": 999, "crop_padding": 42},
            }
        )
        self.assertEqual(saved["hf_token"], "token")
        self.assertEqual(saved["settings"]["steps"], DEFAULT_SETTINGS["steps"])
        self.assertEqual(saved["settings"]["crop_padding"], 42)
        self.assertFalse(
            any(
                name.endswith(".tmp")
                for name in os.listdir(self.temp_dir.name)
            )
        )
        with open(config.CONFIG_PATH, "r", encoding="utf-8") as stream:
            disk = json.load(stream)
        self.assertEqual(disk, saved)
        self.assertEqual(config.load_config(), saved)

    def test_corrupt_config_uses_defaults_without_overwriting_file(self):
        with open(config.CONFIG_PATH, "w", encoding="utf-8") as stream:
            stream.write("{broken")
        loaded = config.load_config()
        self.assertEqual(loaded, {"hf_token": "", "settings": DEFAULT_SETTINGS})
        with open(config.CONFIG_PATH, "r", encoding="utf-8") as stream:
            self.assertEqual(stream.read(), "{broken")


if __name__ == "__main__":
    unittest.main()
