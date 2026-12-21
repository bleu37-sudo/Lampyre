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
                "completion_sound": "not-a-boolean",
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
        self.assertEqual(
            normalized["completion_sound"], DEFAULT_SETTINGS["completion_sound"]
        )

    def test_boolean_and_integer_strings_are_normalized(self):
        normalized = normalize_settings(
            {
                "hq_mode": "true",
                "auto_unload_idle": "0",
                "completion_sound": "off",
                "steps": "6",
                "seed": "123",
            }
        )
        self.assertTrue(normalized["hq_mode"])
        self.assertFalse(normalized["auto_unload_idle"])
        self.assertFalse(normalized["completion_sound"])
        self.assertEqual(normalized["steps"], 6)
        self.assertEqual(normalized["seed"], 123)

    def test_global_hr_mode_and_advanced_values_are_normalized(self):
        normalized = normalize_settings(
            {
                "edit_mode": "global_hr_tiles",
                "hr_auto_enabled": "yes",
                "hr_auto_threshold_mp": "12.5",
                "hr_global_max_side": "1536",
                "hr_diff_threshold": "21",
                "hr_dilation_px": "12",
                "hr_feather_px": "18",
                "hr_tile_min_coverage": "0.04",
            }
        )
        self.assertEqual(normalized["edit_mode"], "global_then_hr_tiles")
        self.assertTrue(normalized["hr_auto_enabled"])
        self.assertEqual(normalized["hr_global_max_side"], 1536)
        self.assertEqual(normalized["hr_tile_min_coverage"], 0.04)

    def test_auto_mask_and_prompt_condense_are_enabled_by_default_and_normalized(self):
        defaults = normalize_settings({})
        self.assertNotIn("hr_mask_selection_auto", defaults)
        normalized = normalize_settings(
            {"hr_mask_selection_auto": "off", "prompt_condense": "no"}
        )
        self.assertFalse(normalized["hr_mask_selection_auto"])
        self.assertFalse(normalized["prompt_condense"])
        from backend.config import DEFAULT_SETTINGS
        self.assertTrue(DEFAULT_SETTINGS["hr_mask_selection_auto"])
        self.assertTrue(DEFAULT_SETTINGS["prompt_condense"])

    def test_mask_mode_drives_vhr_mask_selection_and_is_never_saved(self):
        self.assertNotIn("mask_mode", normalize_settings({}))
        self.assertNotIn("mask_mode", normalize_settings({"mask_mode": "bogus"}))
        for mode, auto in (("auto", True), ("semi-auto", False), ("manual", True)):
            normalized = normalize_settings(
                {"mask_mode": mode, "hr_mask_selection_auto": not auto}
            )
            self.assertEqual(normalized["mask_mode"], mode.replace("-", "_"))
            self.assertIs(normalized["hr_mask_selection_auto"], auto)

    def test_legacy_hq_boolean_selects_tile_mode(self):
        normalized = normalize_settings({"hq_mode": True})
        self.assertTrue(normalized["hq_mode"])
        self.assertEqual(normalized["edit_mode"], "tiles")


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
