import unittest
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image

from backend.engine import DEFAULT_SETTINGS, FiboTurboEngine, normalize_settings


class HQGridTests(unittest.TestCase):
    def setUp(self):
        self.engine = FiboTurboEngine()
        self.engine.device = "cpu"

    def test_defaults_keep_hq_disabled(self):
        self.assertFalse(DEFAULT_SETTINGS["hq_mode"])
        self.assertEqual(DEFAULT_SETTINGS["hq_tile_side"], 0)
        self.assertEqual(DEFAULT_SETTINGS["hq_tile_batch_size"], 1)

    def test_legacy_settings_are_migrated_to_hq_names(self):
        migrated = normalize_settings({
            "full_resolution_mode": True,
            "lowvram_tile_side": 1024,
            "lowvram_overlap_px": 128,
            "lowvram_tile_batch_size": 4,
            "lowvram_fallback_to_current": False,
        })
        self.assertEqual(migrated["hq_mode"], True)
        self.assertEqual(migrated["hq_tile_side"], 1024)
        self.assertEqual(migrated["hq_overlap_px"], 128)
        self.assertEqual(migrated["hq_tile_batch_size"], 4)
        self.assertEqual(migrated["hq_fallback_to_current"], False)
        self.assertFalse(any("lowvram" in key for key in migrated))
        self.assertNotIn("full_resolution_mode", migrated)

    def test_grid_covers_crop_with_exact_requested_overlap(self):
        grid = self.engine.build_full_resolution_tile_grid(
            (10, 20, 2410, 1620), 768, 96
        )
        self.assertEqual(len(grid), 12)
        by_position = {(tile["row"], tile["col"]): tile for tile in grid}

        for col in range(1, 4):
            previous = by_position[(0, col - 1)]["box"]
            current = by_position[(0, col)]["box"]
            self.assertEqual(previous[2] - current[0], 96)
        for row in range(1, 3):
            previous = by_position[(row - 1, 0)]["box"]
            current = by_position[(row, 0)]["box"]
            self.assertEqual(previous[3] - current[1], 96)

        for tile in grid:
            x0, y0, x1, y1 = tile["box"]
            self.assertGreaterEqual(x0, 10)
            self.assertGreaterEqual(y0, 20)
            self.assertLessEqual(x1, 2410)
            self.assertLessEqual(y1, 1620)
            self.assertLessEqual(max(x1 - x0, y1 - y0), 768)

    def test_4k_and_8k_grids_never_exceed_native_bounds(self):
        for width, height in ((3840, 2160), (7680, 4320)):
            grid = self.engine.build_full_resolution_tile_grid(
                (0, 0, width, height), 768, 128
            )
            self.assertGreater(len(grid), 1)
            self.assertTrue(all(
                box[0] >= 0 and box[1] >= 0
                and box[2] <= width and box[3] <= height
                and box[2] - box[0] <= 768
                and box[3] - box[1] <= 768
                for box in (tile["box"] for tile in grid)
            ))

    def test_partial_edge_tile_is_multiple_of_sixteen_only_on_gpu(self):
        self.assertEqual(
            self.engine._tile_axis_spans(1500, 768, 96),
            [(0, 768), (672, 1440), (1344, 1500)],
        )
        self.assertEqual(self.engine._tile_gpu_dimensions(156, 768, 768), (160, 768))

    def test_weight_maps_are_partition_of_unity_in_overlap(self):
        left = self.engine.blend_weight_map(
            768, 300, 96, {"left": False, "right": True, "top": False, "bottom": False}
        )
        right = self.engine.blend_weight_map(
            768, 300, 96, {"left": True, "right": False, "top": False, "bottom": False}
        )
        np.testing.assert_allclose(left[100, -96:] + right[100, :96], 1.0, atol=1e-6)

    def test_hq_validation_clamps_to_supported_choices(self):
        resolved = self.engine._resolve_hq_settings(
            {
                "hq_tile_side": 720,
                "hq_overlap_px": 127,
                "hq_tile_batch_size": 8,
            },
            model_max_side=1280,
        )
        self.assertEqual(resolved["tile_side"], 720)
        self.assertEqual(resolved["overlap_px"], 128)
        self.assertEqual(resolved["tile_batch_size"], 1)

    def test_auto_tile_uses_free_vram_and_model_limit(self):
        auto = self.engine._resolve_hq_settings(
            {"hq_tile_side": 0},
            model_max_side=1280,
            free_vram_mb=8000,
        )
        capped = self.engine._resolve_hq_settings(
            {"hq_tile_side": 0},
            model_max_side=768,
            free_vram_mb=14000,
        )
        self.assertTrue(auto["auto"])
        self.assertEqual(auto["tile_side"], 1024)
        self.assertTrue(capped["auto"])
        self.assertEqual(capped["tile_side"], 768)

    def test_direct_high_vram_model_uses_1024_even_when_cache_leaves_little_free(self):
        resolved = self.engine._resolve_hq_settings(
            {"hq_tile_side": 0},
            model_max_side=1024,
            free_vram_mb=2594,
            total_vram_mb=32607,
            direct_cuda=True,
        )
        self.assertEqual(resolved["tile_side"], 1024)
        self.assertEqual(resolved["selection_basis"], "high-vram-direct")

    def test_low_free_vram_remains_conservative_for_offloaded_model(self):
        resolved = self.engine._resolve_hq_settings(
            {"hq_tile_side": 0},
            model_max_side=1280,
            free_vram_mb=2594,
            total_vram_mb=32607,
            direct_cuda=False,
        )
        self.assertEqual(resolved["tile_side"], 512)

    def test_manual_tile_is_capped_by_model_configuration(self):
        resolved = self.engine._resolve_hq_settings(
            {"hq_tile_side": 1280},
            model_max_side=1024,
        )
        self.assertEqual(resolved["tile_side"], 1024)
        self.assertEqual(resolved["model_max_side"], 1024)

    def test_gpu_dimensions_round_up_without_downscaling(self):
        self.assertEqual(self.engine._tile_gpu_dimensions(452, 768, 768), (464, 768))
        self.assertEqual(self.engine._tile_gpu_dimensions(1021, 1211, 1280), (1024, 1216))

    def test_gpu_padding_keeps_every_native_pixel_unchanged(self):
        image = Image.new("RGB", (13, 9), (1, 2, 3))
        mask = Image.new("L", image.size, 0)
        padded_image, padded_mask = self.engine._pad_tile_for_gpu(
            image, mask, 16, 16
        )
        self.assertEqual(padded_image.size, (16, 16))
        self.assertEqual(padded_mask.size, (16, 16))
        np.testing.assert_array_equal(
            np.asarray(padded_image)[:9, :13],
            np.asarray(image),
        )
        self.assertFalse(np.asarray(padded_mask).any())

    def test_retry_sizes_descend_from_configured_maximum(self):
        self.assertEqual(
            self.engine._hq_retry_sides(1024),
            [1024, 896, 768, 640, 512],
        )

    def test_small_mask_gets_enough_context_for_fibo(self):
        box = self.engine._expand_mask_box(
            (800, 450, 840, 490),
            1737,
            973,
            padding=64,
            feather_px=12,
        )
        self.assertGreaterEqual(box[2] - box[0], 512)
        self.assertGreaterEqual(box[3] - box[1], 512)

    def test_empty_smart_crop_uses_complete_image_without_reduction(self):
        mask = Image.new("L", (1600, 900), 0)
        boxes, cropped = self.engine._compute_smart_crop_boxes(
            1600,
            900,
            mask,
            has_mask_pixels=False,
            padding=64,
            feather_px=12,
        )
        self.assertEqual(boxes, [(0, 0, 1600, 900)])
        self.assertFalse(cropped)

    def test_edge_masks_produce_bounded_nonempty_context_boxes(self):
        size = (800, 600)
        positions = ((0, 0, 24, 24), (776, 0, 800, 24), (0, 576, 24, 600))
        for position in positions:
            with self.subTest(position=position):
                mask = Image.new("L", size, 0)
                mask.paste(255, position)
                boxes, cropped = self.engine._compute_smart_crop_boxes(
                    size[0],
                    size[1],
                    mask,
                    has_mask_pixels=True,
                    padding=64,
                    feather_px=12,
                )
                self.assertTrue(cropped)
                self.assertTrue(boxes)
                for x0, y0, x1, y1 in boxes:
                    self.assertGreaterEqual(x0, 0)
                    self.assertGreaterEqual(y0, 0)
                    self.assertLessEqual(x1, size[0])
                    self.assertLessEqual(y1, size[1])
                    self.assertGreater(x1, x0)
                    self.assertGreater(y1, y0)


class HQEditingTests(unittest.TestCase):
    def setUp(self):
        self.engine = FiboTurboEngine()
        self.engine.device = "cpu"
        self.engine.pipe = object()
        self.engine._query_vram_mb = lambda: (0.0, 0.0)
        self.engine._get_pipe_call_params = lambda: {"prompt", "image", "mask_image"}

    def test_tiled_edit_preserves_output_size_and_pixels_outside_mask(self):
        image = Image.new("RGB", (900, 700), (10, 20, 30))
        mask = Image.new("L", image.size, 0)
        mask.paste(255, (100, 250, 800, 450))
        calls = []

        def fake_pipeline(**kwargs):
            calls.append(kwargs)
            return Image.new("RGB", (kwargs["img_rgb"].width, kwargs["img_rgb"].height), (240, 230, 220))

        self.engine._call_pipeline_adaptively = fake_pipeline
        result = self.engine.edit_image(
            image=image,
            mask=mask,
            prompt="changer la zone",
            seed=123,
            settings={
                "hq_mode": True,
                "hq_tile_side": 512,
                "hq_overlap_px": 64,
                "auto_unload_idle": False,
            },
        )

        self.assertEqual(result.size, image.size)
        original = np.asarray(image)
        edited = np.asarray(result)
        selected = np.asarray(mask) > 127
        self.assertTrue(np.any(np.all(edited[selected] != original[selected], axis=1)))
        y, x = np.indices(selected.shape)
        far_from_mask = (x < 50) | (x > 850) | (y < 200) | (y > 500)
        np.testing.assert_array_equal(
            edited[far_from_mask],
            original[far_from_mask],
        )
        self.assertGreater(len(calls), 1)
        self.assertEqual(
            [call["generator"].initial_seed() for call in calls],
            list(range(123, 123 + len(calls))),
        )
        self.assertTrue(self.engine.last_hq_stats["enabled"])
        self.assertEqual(
            self.engine.last_hq_stats["output_size"],
            list(image.size),
        )
        for tile in self.engine.last_hq_stats["tiles"]:
            x0, y0, x1, y1 = tile["box"]
            gpu_w, gpu_h = tile["gpu_size"]
            self.assertGreaterEqual(gpu_w, x1 - x0)
            self.assertGreaterEqual(gpu_h, y1 - y0)

    def test_hq_blends_mask_boundary_using_configured_feather(self):
        image = Image.new("RGB", (512, 384), (10, 20, 30))
        mask = Image.new("L", image.size, 0)
        mask.paste(255, (180, 120, 332, 264))

        self.engine._call_pipeline_adaptively = lambda **kwargs: Image.new(
            "RGB", kwargs["img_rgb"].size, (240, 230, 220)
        )
        result = self.engine.edit_image(
            image=image,
            mask=mask,
            prompt="changer la zone",
            settings={
                "hq_mode": True,
                "hq_tile_side": 512,
                "feather_px": 12,
                "auto_unload_idle": False,
            },
        )

        original = np.asarray(image)
        edited = np.asarray(result)
        self.assertTrue(np.all(edited[180, 250] != original[180, 250]))
        self.assertTrue(np.all(edited[117, 250] != original[117, 250]))
        np.testing.assert_array_equal(edited[60, 250], original[60, 250])

    def test_hq_identity_pipeline_preserves_high_frequency_details_pixel_for_pixel(self):
        y, x = np.indices((307, 603))
        detail = np.stack((
            (x * 17 + y * 5) % 256,
            (x * 3 + y * 29) % 256,
            (x * 43 + y * 7) % 256,
        ), axis=-1).astype(np.uint8)
        image = Image.fromarray(detail, mode="RGB")
        mask = Image.new("L", image.size, 255)
        seen_inputs = []

        def identity_pipeline(**kwargs):
            seen_inputs.append(np.asarray(kwargs["img_rgb"]).copy())
            return kwargs["img_rgb"].copy()

        self.engine._call_pipeline_adaptively = identity_pipeline
        result = self.engine.edit_image(
            image=image,
            mask=mask,
            prompt="conserver la texture",
            settings={
                "hq_mode": True,
                "hq_tile_side": 512,
                "hq_overlap_px": 96,
                "auto_unload_idle": False,
            },
        )

        np.testing.assert_array_equal(np.asarray(result), detail)
        self.assertGreater(len(seen_inputs), 1)
        self.assertTrue(all(inp.shape[0] % 16 == 0 for inp in seen_inputs))
        self.assertTrue(all(inp.shape[1] % 16 == 0 for inp in seen_inputs))

    def test_hq_4k_identity_preserves_every_pixel_after_crop_and_padding(self):
        width, height = 3840, 2160
        x = np.arange(width, dtype=np.uint16)[None, :]
        y = np.arange(height, dtype=np.uint16)[:, None]
        detail = np.empty((height, width, 3), dtype=np.uint8)
        detail[:, :, 0] = ((x * 13) + (y * 7)) & 255
        detail[:, :, 1] = ((x * 5) + (y * 19)) & 255
        detail[:, :, 2] = ((x * 31) + (y * 3)) & 255
        image = Image.fromarray(detail, mode="RGB")
        mask = Image.new("L", image.size, 255)

        self.engine._call_pipeline_adaptively = (
            lambda **kwargs: kwargs["img_rgb"].copy()
        )
        result = self.engine.edit_image(
            image=image,
            mask=mask,
            prompt="conserver chaque détail",
            settings={
                "hq_mode": True,
                "max_edit_side": 1280,
                "hq_tile_side": 1280,
                "hq_overlap_px": 128,
                "auto_unload_idle": False,
            },
        )

        self.assertEqual(result.size, (width, height))
        np.testing.assert_array_equal(np.asarray(result), detail)

    def test_normal_resolution_estimate_reports_original_processing_and_output(self):
        image = Image.new("RGB", (3840, 2160), (10, 20, 30))
        mask = Image.new("L", image.size, 0)
        mask.paste(255, (100, 100, 3740, 2060))
        estimate = self.engine.estimate_processing_resolution(
            image=image,
            mask=mask,
            settings={
                "hq_mode": False,
                "max_edit_side": 768,
            },
        )

        self.assertTrue(estimate["needs_confirmation"])
        self.assertEqual(estimate["original_size"], [3840, 2160])
        self.assertEqual(estimate["output_size"], [3840, 2160])
        self.assertTrue(any(region["reduced"] for region in estimate["regions"]))
        for region in estimate["regions"]:
            self.assertLessEqual(max(region["processing_size"]), 768)

    def test_rgba_edit_keeps_original_transparency(self):
        image = Image.new("RGBA", (400, 300), (10, 20, 30, 0))
        image.putalpha(
            Image.linear_gradient("L").resize(image.size).transpose(
                Image.Transpose.FLIP_LEFT_RIGHT
            )
        )
        mask = Image.new("L", image.size, 0)
        mask.paste(255, (100, 100, 300, 200))
        original_alpha = np.asarray(image.getchannel("A")).copy()
        self.engine._call_pipeline_adaptively = lambda **kwargs: Image.new(
            "RGB", kwargs["img_rgb"].size, (220, 210, 200)
        )

        result = self.engine.edit_image(
            image=image,
            mask=mask,
            prompt="remplacer",
            settings={"hq_mode": False, "auto_unload_idle": False},
        )

        self.assertEqual(result.mode, "RGBA")
        np.testing.assert_array_equal(
            np.asarray(result.getchannel("A")), original_alpha
        )

    def test_layer_offload_restores_cpu_forward_after_exception(self):
        class FailingLinear(torch.nn.Linear):
            def forward(self, _inputs):
                raise RuntimeError("forward failed")

        module = FailingLinear(2, 2)
        original_forward = module.forward
        original_data = [parameter.data.clone() for parameter in module.parameters()]
        handles = self.engine._attach_layer_offload(
            module, torch.device("cpu"), torch.device("cpu")
        )
        with self.assertRaises(RuntimeError):
            module(torch.ones(1, 2))
        for parameter, data in zip(module.parameters(), original_data):
            self.assertEqual(parameter.device.type, "cpu")
            torch.testing.assert_close(parameter.data, data)
        for handle in handles:
            handle.remove()
        self.assertIs(module.forward.__func__, original_forward.__func__)
        self.assertIs(module.forward.__self__, module)

    def test_layer_offload_restores_parameters_when_transfer_fails(self):
        from backend.offload import attach_layer_offload

        class FakeStorage:
            def __init__(self, fail=False):
                self.fail = fail

            def to(self, _device, non_blocking=False):
                if self.fail:
                    raise RuntimeError("CUDA out of memory")
                return self

        class FakeParameter:
            def __init__(self, storage):
                self.data = storage

        class FakeModule:
            def __init__(self):
                self.first = FakeParameter(FakeStorage())
                self.second = FakeParameter(FakeStorage(fail=True))

            def to(self, _device):
                return self

            def parameters(self):
                return (self.first, self.second)

            def buffers(self):
                return ()

            def forward(self):
                return None

        module = FakeModule()
        first_cpu = module.first.data
        second_cpu = module.second.data
        attach_layer_offload(
            module, torch.device("cuda"), torch.device("cpu")
        )
        with self.assertRaises(RuntimeError):
            module.forward()
        self.assertIs(module.first.data, first_cpu)
        self.assertIs(module.second.data, second_cpu)

    def test_hq_estimate_never_asks_for_reduction_confirmation(self):
        image = Image.new("RGB", (3840, 2160), (10, 20, 30))
        mask = Image.new("L", image.size, 255)
        estimate = self.engine.estimate_processing_resolution(
            image=image,
            mask=mask,
            settings={
                "hq_mode": True,
                "max_edit_side": 768,
            },
        )
        self.assertFalse(estimate["needs_confirmation"])

    def test_normal_resolution_without_reduction_does_not_ask(self):
        image = Image.new("RGB", (640, 400), (10, 20, 30))
        mask = Image.new("L", image.size, 255)
        estimate = self.engine.estimate_processing_resolution(
            image=image,
            mask=mask,
            settings={
                "hq_mode": False,
                "max_edit_side": 768,
            },
        )
        self.assertFalse(estimate["needs_confirmation"])
        self.assertFalse(any(region["reduced"] for region in estimate["regions"]))

    def test_historical_path_remains_default(self):
        image = Image.new("RGB", (400, 300), (10, 20, 30))
        mask = Image.new("L", image.size, 0)
        mask.paste(255, (150, 100, 250, 200))
        called = []

        def fake_pipeline(**kwargs):
            called.append(kwargs)
            return Image.new("RGB", kwargs["img_rgb"].size, (200, 200, 200))

        self.engine._call_pipeline_adaptively = fake_pipeline
        with patch.object(
            self.engine,
            "run_full_resolution_edit",
            side_effect=AssertionError("HQ branch should stay disabled"),
        ):
            result = self.engine.edit_image(
                image=image,
                mask=mask,
                prompt="modifier",
                settings={"hq_mode": False},
            )

        self.assertEqual(result.size, image.size)
        self.assertEqual(len(called), 1)
        self.assertIsNone(self.engine.last_hq_stats)

    def test_hq_can_use_configured_1280_model_limit(self):
        image = Image.new("RGB", (1500, 900), (10, 20, 30))
        mask = Image.new("L", image.size, 0)
        mask.paste(255, (100, 100, 1400, 800))

        self.engine._call_pipeline_adaptively = lambda **kwargs: Image.new(
            "RGB", kwargs["img_rgb"].size, (180, 180, 180)
        )
        result = self.engine.edit_image(
            image=image,
            mask=mask,
            prompt="modifier",
            settings={
                "hq_mode": True,
                "max_edit_side": 1280,
                "hq_tile_side": 1280,
                "auto_unload_idle": False,
            },
        )

        self.assertEqual(result.size, image.size)
        self.assertEqual(self.engine.last_hq_stats["tile_side"], 1280)
        self.assertEqual(
            max(tile["gpu_size"][0] for tile in self.engine.last_hq_stats["tiles"]),
            1280,
        )
        for tile in self.engine.last_hq_stats["tiles"]:
            x0, y0, x1, y1 = tile["box"]
            gpu_w, gpu_h = tile["gpu_size"]
            self.assertGreaterEqual(gpu_w, x1 - x0)
            self.assertGreaterEqual(gpu_h, y1 - y0)

    def test_oom_retries_smaller_tiles_then_falls_back_explicitly(self):
        image = Image.new("RGB", (900, 700), (10, 20, 30))
        mask = Image.new("L", image.size, 0)
        mask.paste(255, (100, 250, 800, 450))

        self.engine._call_pipeline_adaptively = lambda **kwargs: Image.new(
            "RGB", kwargs["img_rgb"].size, (180, 180, 180)
        )
        with patch.object(
            self.engine,
            "run_full_resolution_edit",
            side_effect=RuntimeError("CUDA out of memory"),
        ) as tiled:
            result = self.engine.edit_image(
                image=image,
                mask=mask,
                prompt="modifier",
                settings={
                    "hq_mode": True,
                    "hq_tile_side": 768,
                    "hq_fallback_to_current": True,
                },
            )

        self.assertEqual(result.size, image.size)
        self.assertEqual(
            [call.kwargs["tile_side"] for call in tiled.call_args_list],
            [768, 640, 512],
        )
        self.assertTrue(self.engine.last_hq_stats["fallback"])
        self.assertEqual(self.engine.last_hq_stats["attempts"], [768, 640, 512])

    def test_cancel_is_applied_between_tiles(self):
        image = Image.new("RGB", (900, 700), (10, 20, 30))
        mask = Image.new("L", image.size, 0)
        mask.paste(255, (100, 250, 800, 450))
        calls = []

        def cancel_after_first_tile(**kwargs):
            calls.append(kwargs)
            self.engine.request_cancel()
            return Image.new("RGB", kwargs["img_rgb"].size, (180, 180, 180))

        self.engine._call_pipeline_adaptively = cancel_after_first_tile
        with self.assertRaises(InterruptedError):
            self.engine.edit_image(
                image=image,
                mask=mask,
                prompt="modifier",
                settings={
                    "hq_mode": True,
                    "hq_tile_side": 512,
                    "hq_fallback_to_current": True,
                },
            )

        self.assertEqual(len(calls), 1)
        self.assertTrue(self.engine.last_hq_stats["cancelled"])

    def test_cancel_is_applied_during_single_standard_pipeline_call(self):
        image = Image.new("RGB", (512, 384), (10, 20, 30))
        mask = Image.new("L", image.size, 0)
        mask.paste(255, (100, 100, 400, 280))
        calls = []

        class InterruptiblePipeline:
            @property
            def interrupt(self):
                return self._interrupt

        pipeline = InterruptiblePipeline()
        pipeline._interrupt = False
        self.engine.pipe = pipeline

        def cancel_during_pipeline(**kwargs):
            calls.append(kwargs)
            self.engine.request_cancel()
            return kwargs["img_rgb"].copy()

        self.engine._call_pipeline_adaptively = cancel_during_pipeline
        with self.assertRaisesRegex(InterruptedError, "Rendu annulé"):
            self.engine.edit_image(
                image=image,
                mask=mask,
                prompt="modifier",
                settings={"hq_mode": False, "auto_unload_idle": False},
            )

        self.assertEqual(len(calls), 1)
        self.assertTrue(pipeline.interrupt)


if __name__ == "__main__":
    unittest.main()
