import unittest
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFilter

from backend import tiling
from backend.change_mask import (
    ChangeMasks,
    compute_change_mask_proposals,
    compute_change_masks,
    recommended_proposal_index,
)
from backend.engine import DEFAULT_SETTINGS, FiboTurboEngine, normalize_settings
from backend.tiling_selective import (
    DETAIL_PROMPT,
    _analyze_tile,
    _merge_fine_details,
    estimate_noise_signature,
    run_global_then_hr_edit,
    run_selective_hr_tiles,
)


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

    def test_grid_centers_a_tile_around_the_sensitive_mask_area(self):
        focus_box = (720, 620, 820, 720)
        grid = self.engine.build_full_resolution_tile_grid(
            (0, 0, 1600, 1400),
            768,
            96,
            focus_box=focus_box,
        )

        containing = [
            tile
            for tile in grid
            if (
                tile["box"][0] <= focus_box[0]
                and tile["box"][1] <= focus_box[1]
                and tile["box"][2] >= focus_box[2]
                and tile["box"][3] >= focus_box[3]
            )
        ]
        self.assertTrue(containing)
        self.assertTrue(any(
            min(
                focus_box[0] - tile["box"][0],
                focus_box[1] - tile["box"][1],
                tile["box"][2] - focus_box[2],
                tile["box"][3] - focus_box[3],
            ) >= 200
            for tile in containing
        ))

    def test_wide_focus_box_does_not_add_redundant_centered_tile(self):
        grid = self.engine.build_full_resolution_tile_grid(
            (0, 0, 1200, 1600), 896, 96, focus_box=(40, 900, 1140, 1600)
        )
        columns = sorted({tile["box"][0] for tile in grid})
        self.assertEqual(columns, [0, 800])

    def test_focus_box_that_fits_gets_a_single_tile_even_on_an_edge(self):
        for focus_box in ((500, 400, 900, 800), (1300, 900, 1590, 1190)):
            grid = self.engine.build_full_resolution_tile_grid(
                (0, 0, 1600, 1200), 768, 96, focus_box=focus_box
            )
            self.assertEqual(len(grid), 1)
            x0, y0, x1, y1 = grid[0]["box"]
            self.assertTrue(
                x0 <= focus_box[0] and y0 <= focus_box[1]
                and x1 >= focus_box[2] and y1 >= focus_box[3]
            )

    def test_auto_tile_side_prefers_smaller_tiles_unless_larger_reduce_count(self):
        def chooser(size, selection_box):
            selection = Image.new("L", size, 0)
            ImageDraw.Draw(selection).rectangle(selection_box, fill=255)
            return tiling.choose_tile_side(
                tiling.auto_tile_side_candidates(1024),
                lambda side: tiling.active_tiles(
                    tiling.build_grid(
                        (0, 0, *size), side, 96, focus_box=selection.getbbox()
                    ),
                    selection,
                    True,
                    0.01,
                ),
                4,
            )

        side, evaluations = chooser((1200, 1600), (40, 900, 1140, 1600))
        self.assertEqual(side, 768)
        self.assertTrue(all(count == 2 for _, count, _ in evaluations))
        side, evaluations = chooser((2400, 1600), (300, 300, 2100, 1300))
        self.assertEqual(side, 1024)
        self.assertLess(
            dict((s, n) for s, n, _ in evaluations)[1024],
            dict((s, n) for s, n, _ in evaluations)[896],
        )

    def test_resident_transformer_tile_side_follows_real_vram_headroom(self):
        roomy = self.engine._resolve_hq_settings(
            {"hq_tile_side": 0},
            model_max_side=1024,
            free_vram_mb=7100,
            resident_headroom_mb=5177,
        )
        tight = self.engine._resolve_hq_settings(
            {"hq_tile_side": 0},
            model_max_side=1024,
            free_vram_mb=7100,
            resident_headroom_mb=2500,
        )
        self.assertEqual(roomy["tile_side"], 1024)
        self.assertEqual(roomy["selection_basis"], "resident-headroom")
        self.assertEqual(tight["tile_side"], 768)

    def test_full_resolution_edit_emits_grid_and_each_completed_tile(self):
        image = Image.new("RGB", (700, 400), (10, 20, 30))
        mask = Image.new("L", image.size, 255)
        events = []
        self.engine.pipe = lambda **_kwargs: None
        self.engine.set_tile_progress_callback(events.append)
        self.engine._call_pipeline_adaptively = lambda **kwargs: kwargs[
            "img_rgb"
        ].copy()

        self.engine.edit_image(
            image=image,
            mask=mask,
            prompt="conserver",
            settings={
                "edit_mode": "tiles",
                "hq_tile_side": 384,
                "hq_overlap_px": 64,
                "auto_unload_idle": False,
            },
        )

        plan = next(event for event in events if event["kind"] == "plan")
        completed = [event for event in events if event["kind"] == "tile"]
        self.assertGreater(plan["total"], 1)
        self.assertEqual(plan["total"], len(plan["tiles"]))
        self.assertEqual(plan["total"], len(completed))
        self.assertEqual(
            [event["completed"] for event in completed],
            list(range(1, len(completed) + 1)),
        )
        self.assertTrue(all(event["image"].size[0] > 0 for event in completed))

    def test_fibo_pipeline_logs_every_exact_prompt_with_context(self):
        logs = []
        self.engine.log_callback = logs.append
        self.engine.pipe = lambda **kwargs: kwargs["image"].copy()
        self.engine._get_pipe_call_params = lambda: {"prompt", "image"}
        image = Image.new("RGB", (32, 24), (10, 20, 30))
        mask = Image.new("L", image.size, 255)
        prompt = "Remove the object.\nKeep the surrounding background."

        self.engine._call_pipeline_adaptively(
            prompt=prompt,
            img_rgb=image,
            mask_l=mask,
            steps=2,
            guidance_scale=1.0,
            width=image.width,
            height=image.height,
            generator=None,
            prompt_context="VHR tuile HR 2/7 @ (64,128)",
        )

        prompt_logs = [line for line in logs if line.startswith("[FIBO PROMPT")]
        self.assertEqual(len(prompt_logs), 1)
        self.assertIn("VHR tuile HR 2/7 @ (64,128)", prompt_logs[0])
        self.assertIn("32x24", prompt_logs[0])
        self.assertIn(
            "Remove the object.\\nKeep the surrounding background.",
            prompt_logs[0],
        )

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

    def test_change_mask_ignores_global_colour_shift_and_keeps_local_edit(self):
        original = Image.new("RGB", (256, 192), (40, 80, 120))
        edited_array = np.asarray(original).astype(np.int16)
        edited_array += np.array([2, 3, -2], dtype=np.int16)
        edited_array[60:115, 90:150] = (220, 30, 40)
        edited = Image.fromarray(
            np.clip(edited_array, 0, 255).astype(np.uint8), mode="RGB"
        )

        masks = compute_change_masks(
            original,
            edited,
            diff_threshold=20,
            dilation_px=8,
            feather_px=6,
        )
        selected = np.asarray(masks.selection) > 0
        alpha = np.asarray(masks.alpha)
        self.assertTrue(selected[70, 100])
        self.assertFalse(selected[20, 20])
        self.assertGreaterEqual(masks.stats["selection_bbox"][0], 80)
        self.assertLessEqual(masks.stats["selection_bbox"][2], 160)
        self.assertTrue(np.any((alpha > 0) & (alpha < 255)))

    def test_change_mask_is_empty_for_resampling_only_difference(self):
        original = Image.new("RGB", (512, 384), (30, 40, 50))
        masks = compute_change_masks(
            original, original.copy(), diff_threshold=12, dilation_px=16
        )
        self.assertIsNone(masks.raw.getbbox())
        self.assertIsNone(masks.selection.getbbox())

    def test_change_mask_rejects_sparse_noise_but_keeps_coherent_changes(self):
        rng = np.random.default_rng(9)
        base = np.clip(
            100 + rng.normal(0, 8, (192, 256, 3)), 0, 255
        ).astype(np.uint8)
        original = Image.fromarray(base, mode="RGB")
        edited_array = base.astype(np.int16)
        edited_array[70:125, 90:170] += (0, 45, -35)
        noise_y = rng.integers(8, 184, 35)
        noise_x = rng.integers(8, 248, 35)
        edited_array[noise_y, noise_x] += (60, -55, 50)
        edited = Image.fromarray(
            np.clip(edited_array, 0, 255).astype(np.uint8), mode="RGB"
        )

        masks = compute_change_masks(
            original, edited, diff_threshold=20, dilation_px=0, feather_px=0
        )
        selected = np.asarray(masks.raw) > 0
        selected_region = selected[70:125, 90:170]
        self.assertGreater(float(selected_region.mean()), 0.95)
        outside = selected.copy()
        outside[68:127, 88:172] = False
        self.assertLess(int(outside.sum()), 20)

    def test_structural_mask_proposals_range_from_precise_to_contextual(self):
        rng = np.random.default_rng(12)
        base = np.clip(
            100 + rng.normal(0, 5, (192, 256, 3)), 0, 255
        ).astype(np.uint8)
        source = Image.fromarray(base, mode="RGB")
        edited_array = base.astype(np.int16)
        edited_array[90:165, 70:115] += (-50, 65, 25)
        edited = Image.fromarray(
            np.clip(edited_array, 0, 255).astype(np.uint8), mode="RGB"
        )

        proposals = compute_change_mask_proposals(
            source,
            edited,
            diff_threshold=24,
            dilation_px=0,
            feather_px=0,
        )

        self.assertEqual(
            [proposal.id for proposal in proposals],
            ["precise", "balanced", "context"],
        )
        coverages = [
            proposal.masks.stats["raw_coverage"] for proposal in proposals
        ]
        self.assertLess(coverages[0], 0.15)
        self.assertLessEqual(coverages[0], coverages[1])
        self.assertLessEqual(coverages[1], coverages[2])

    def test_structural_mask_proposals_follow_each_region_without_bounding_box(self):
        source = Image.new("RGB", (256, 192), (100, 120, 140))
        edited = source.copy()
        # Anneau fermé (son intérieur doit être comblé) et petit carré éloigné.
        edited.paste((20, 30, 40), (40, 40, 110, 110))
        edited.paste((100, 120, 140), (55, 55, 95, 95))
        edited.paste((20, 30, 40), (200, 150, 230, 180))

        proposals = compute_change_mask_proposals(
            source,
            edited,
            diff_threshold=24,
            dilation_px=0,
            feather_px=0,
        )

        nonempty = [
            proposal for proposal in proposals
            if proposal.masks.selection.getbbox() is not None
        ]
        self.assertTrue(nonempty)
        for proposal in nonempty:
            region = np.asarray(proposal.masks.selection) > 0
            self.assertTrue(region[75, 75])
            self.assertFalse(np.asarray(proposal.masks.raw)[75, 75])
            # Pas de rectangle englobant entre deux changements distincts.
            self.assertFalse(region[150, 120])
            self.assertFalse(region[60, 180])

    def test_auto_mask_ignores_redrawn_sharp_subject_but_keeps_removed_one(self):
        rng = np.random.default_rng(3)
        base = np.full((256, 384, 3), 90, dtype=np.int16)
        # Sujet net texturé (à conserver) et silhouette floue (supprimée).
        base[60:200, 220:300] = rng.integers(20, 230, (140, 80, 3))
        blurred_person = Image.new("RGB", (384, 256), (90, 90, 90))
        blurred_person.paste((30, 25, 20), (60, 80, 120, 200))
        blurred_person = np.asarray(
            blurred_person.filter(ImageFilter.GaussianBlur(6)), dtype=np.int16
        )
        source_array = np.where(
            base == 90, blurred_person, base
        ).astype(np.uint8)
        source = Image.fromarray(source_array, mode="RGB")
        edited_array = source_array.astype(np.int16)
        edited_array[:, :200] = 90
        edited_array[60:200, 220:300] += rng.integers(-14, 15, (140, 80, 3))
        # Bruit léger d'une passe générative sur toute l'image.
        edited_array += rng.integers(-3, 4, edited_array.shape)
        edited = Image.fromarray(
            np.clip(edited_array, 0, 255).astype(np.uint8), mode="RGB"
        )

        proposals = compute_change_mask_proposals(
            source, edited, diff_threshold=24, dilation_px=0, feather_px=0,
        )
        selection = np.asarray(
            proposals[recommended_proposal_index(proposals)].masks.selection
        ) > 0
        self.assertEqual(proposals[recommended_proposal_index(proposals)].id, "balanced")
        self.assertTrue(selection[140, 90])
        self.assertTrue(selection[205, 90])
        self.assertFalse(selection[60:200, 225:295].any())

    def test_structural_mask_proposals_remove_resolution_scaled_micro_details(self):
        source = Image.new("RGB", (1024, 688), (80, 100, 120))
        edited_array = np.asarray(source, dtype=np.int16).copy()
        edited_array[430:620, 380:650] = (205, 75, 55)
        rng = np.random.default_rng(31)
        for _ in range(180):
            y = int(rng.integers(20, 410))
            x = int(rng.integers(20, 1004))
            edited_array[y, x] = (230, 30, 20)
        edited = Image.fromarray(
            np.clip(edited_array, 0, 255).astype(np.uint8), mode="RGB"
        )

        proposals = compute_change_mask_proposals(
            source,
            edited,
            diff_threshold=24,
            dilation_px=0,
            feather_px=0,
        )

        for proposal in proposals:
            mask = np.asarray(proposal.masks.raw) > 0
            self.assertGreater(mask[430:620, 380:650].sum(), 1000)
            self.assertEqual(int(mask[:410].sum()), 0)
            self.assertGreaterEqual(
                proposal.masks.stats["adaptive_minimum_area"], 6
            )

    def test_precise_structural_mask_keeps_only_dominant_changed_objects(self):
        source = Image.new("RGB", (512, 384), (70, 90, 110))
        edited_array = np.asarray(source, dtype=np.int16).copy()
        edited_array[220:270, 300:345] = (230, 70, 50)
        edited_array[225:280, 365:405] = (220, 80, 60)
        rng = np.random.default_rng(44)
        for _ in range(80):
            y = int(rng.integers(20, 190))
            x = int(rng.integers(20, 492))
            side = int(rng.integers(3, 7))
            edited_array[y:y + side, x:x + side] = (150, 120, 90)
        edited = Image.fromarray(
            np.clip(edited_array, 0, 255).astype(np.uint8), mode="RGB"
        )

        proposals = compute_change_mask_proposals(
            source,
            edited,
            diff_threshold=20,
            dilation_px=0,
            feather_px=0,
        )
        precise = np.asarray(proposals[0].masks.raw) > 0
        self.assertGreater(precise[220:280, 300:405].sum(), 1200)
        self.assertEqual(int(precise[:190].sum()), 0)

    def test_change_mask_limit_precedes_dilation_and_feathering(self):
        original = Image.new("RGB", (64, 64), (20, 30, 40))
        edited = Image.new("RGB", original.size, (100, 110, 120))
        limit = Image.new("L", original.size, 0)
        limit.paste(255, (20, 20, 30, 30))
        masks = compute_change_masks(
            original, edited, selection_limit=limit, dilation_px=3, feather_px=2
        )
        self.assertEqual(masks.raw.getbbox(), (20, 20, 30, 30))
        self.assertEqual(masks.stats["changed_pixels"], 100)
        self.assertEqual(masks.selection.getpixel((18, 25)), 255)
        self.assertGreater(masks.alpha.getpixel((16, 25)), 0)
        self.assertEqual(masks.alpha.getpixel((0, 0)), 0)
        with self.assertRaises(ValueError):
            compute_change_masks(
                original, edited, selection_limit=Image.new("L", (1, 1))
            )

    def test_change_mask_keeps_real_global_colour_change(self):
        original = Image.new("RGB", (128, 96), (30, 40, 50))
        edited = Image.new("RGB", original.size, (80, 90, 100))
        masks = compute_change_masks(
            original, edited, diff_threshold=24, dilation_px=0, feather_px=0
        )
        selected = np.asarray(masks.selection)
        self.assertTrue(np.all(selected == 255))

    def test_change_mask_captures_thin_hr_fringe_without_bleeding_untouched_details(self):
        from PIL import ImageDraw

        rng = np.random.default_rng(7)
        width, height = 512, 512
        background = np.clip(
            180 + rng.normal(0, 5.0, (height, width, 3)), 0, 255
        ).astype(np.uint8)
        original = Image.fromarray(background, mode="RGB")
        draw = ImageDraw.Draw(original)
        # Untouched sharp detail well above the edit
        for i in range(8):
            draw.line(
                [(150 + i * 16, 110), (168 + i * 16, 90)],
                fill=(55, 55, 55),
                width=2,
            )
        # Main edited region + thin 1-2px eyelash tips extending 40px outward
        draw.ellipse([(180, 240), (300, 290)], fill=(65, 60, 55))
        tip_lines = [
            [(292, 256), (320, 232), (342, 218)],
            [(296, 264), (328, 244), (350, 232)],
        ]
        for pts in tip_lines:
            draw.line(pts, fill=(50, 50, 50), width=2)
            draw.line([pts[1], pts[2]], fill=(95, 95, 95), width=1)

        edited_clean = original.copy()
        edited_clean.paste(
            Image.fromarray(background[205:305, 170:365], mode="RGB"),
            (170, 205),
        )
        ImageDraw.Draw(edited_clean).ellipse(
            [(180, 250), (300, 290)], fill=(205, 198, 190)
        )

        # Simulate ~3.3x downscale + upscale of the VHR global pass
        work_size = (155, 155)
        reference = original.resize(
            work_size, Image.Resampling.LANCZOS
        ).resize((width, height), Image.Resampling.LANCZOS)
        edited_hr = edited_clean.resize(
            work_size, Image.Resampling.LANCZOS
        ).resize((width, height), Image.Resampling.LANCZOS)

        masks = compute_change_masks(
            original,
            edited_hr,
            comparison_reference=reference,
            diff_threshold=24.0,
            dilation_px=16,
            feather_px=20,
        )
        alpha = np.asarray(masks.alpha)
        tip_mask = Image.new("L", (width, height), 0)
        for pts in tip_lines:
            ImageDraw.Draw(tip_mask).line([pts[1], pts[2]], fill=255, width=2)
        tips = np.asarray(tip_mask) > 0
        self.assertGreater(masks.stats["fringe_pixels"], 0)
        self.assertGreaterEqual(int(alpha[tips].min()), 250)
        self.assertEqual(int(alpha[85:115, 145:295].max()), 0)

    def test_change_mask_feathering_preserves_full_opacity_on_thin_changed_line(self):
        original = Image.new("RGB", (200, 200), (180, 180, 180))
        edited = original.copy()
        edited.paste((60, 60, 60), (99, 60, 101, 140))
        masks = compute_change_masks(
            original,
            edited,
            diff_threshold=24.0,
            dilation_px=16,
            feather_px=20,
        )
        alpha = np.asarray(masks.alpha)
        self.assertGreaterEqual(int(alpha[100, 100]), 250)
        self.assertTrue(np.any((alpha > 0) & (alpha < 255)))
        self.assertEqual(int(alpha[100, 10]), 0)


class HQEditingTests(unittest.TestCase):
    def setUp(self):
        self.engine = FiboTurboEngine()
        self.engine.device = "cpu"
        self.engine.pipe = object()
        self.engine._query_vram_mb = lambda: (0.0, 0.0)
        self.engine._get_pipe_call_params = lambda: {"prompt", "image", "mask_image"}

    def test_standard_and_tiled_edits_remove_fibo_color_cast_but_keep_recolor(self):
        rng = np.random.default_rng(21)
        height, width = 600, 800
        y, x = np.indices((height, width))
        base = np.stack((80 + 80 * x / width, 110 + 50 * y / height, 160 - 40 * x / width), axis=-1)
        image = Image.fromarray(np.clip(base + rng.normal(0, 2, base.shape), 0, 255).astype(np.uint8))
        mask = Image.new("L", image.size, 0)
        mask.paste(255, (300, 200, 500, 400))

        def fake_pipeline(**kwargs):
            work = np.asarray(kwargs["img_rgb"], dtype=np.float32)
            selected = np.asarray(kwargs["mask_l"], dtype=np.uint8) > 127
            ys, xs = np.nonzero(selected)
            cy, cx = int(ys.mean()), int(xs.mean())
            # Retouche voulue : carré rouge au centre du masque.
            work[cy - 30:cy + 30, cx - 30:cx + 30] = (200, 40, 40)
            # Dominante typique d'une passe : plus chaud et plus clair partout.
            work = np.clip(work * (1.05, 1.0, 0.94) + (4, 2, -3), 0, 255)
            return Image.fromarray(work.astype(np.uint8))

        self.engine._call_pipeline_adaptively = fake_pipeline
        modes = {
            "standard": {"edit_mode": "standard"},
            "tiles": {"edit_mode": "tiles", "hq_tile_side": 384, "hq_overlap_px": 64},
        }
        original = np.asarray(image, dtype=np.float32)
        # Parties du masque que la retouche ne devait pas toucher.
        untouched = np.zeros((height, width), dtype=bool)
        untouched[220:380, 320:480] = True
        untouched[255:345, 355:445] = False
        for mode, mode_settings in modes.items():
            with self.subTest(mode=mode):
                settings = {**mode_settings, "auto_unload_idle": False}
                results = {}
                for fidelity in (False, True):
                    results[fidelity] = np.asarray(self.engine.edit_image(
                        image=image, mask=mask, prompt="ajoute un carré rouge",
                        settings={**settings, "color_fidelity": fidelity},
                    ), dtype=np.float32)
                drift = {k: float(np.abs(v[untouched] - original[untouched]).mean()) for k, v in results.items()}
                self.assertGreater(drift[False], 3.0)
                self.assertLess(drift[True], 1.5)
                if mode == "standard":
                    red = results[True][280:320, 380:420].mean(axis=(0, 1))
                    self.assertGreater(red[0], 185)
                    self.assertLess(red[1], 60)

    def test_black_fibo_output_is_rejected_instead_of_pasted(self):
        self.engine.pipe = lambda **kwargs: Image.new("RGB", kwargs["image"].size, 0)
        self.engine._get_pipe_call_params = lambda: {"prompt", "image"}
        image = Image.new("RGB", (64, 48), (120, 130, 140))
        call = dict(
            prompt="x", mask_l=Image.new("L", image.size, 255), steps=2,
            guidance_scale=1.0, width=64, height=48, generator=None,
        )
        with self.assertRaisesRegex(RuntimeError, "image noire"):
            self.engine._call_pipeline_adaptively(img_rgb=image, **call)
        # Une entrée déjà noire peut légitimement rester noire.
        self.engine._call_pipeline_adaptively(
            img_rgb=Image.new("RGB", image.size, (5, 5, 5)), **call
        )

    def test_large_feather_has_no_step_at_interior_crop_border(self):
        size = 2000
        full = Image.new("RGB", (size, size), (120, 120, 120))
        mask = Image.new("L", full.size, 0)
        mask.paste(255, (800, 800, 1300, 1300))
        boxes, _ = self.engine._compute_smart_crop_boxes(size, size, mask, True, 64, 96)
        box = boxes[0]
        self.assertGreater(box[0], 0)
        patch = Image.new("RGB", (box[2] - box[0], box[3] - box[1]), (250, 250, 250))
        out = np.asarray(
            self.engine._paste_back_seamlessly(full, patch, box, mask.crop(box), 96)
        ).astype(int)
        row = out[1050, :800, 0]
        self.assertLessEqual(int(np.abs(np.diff(row)).max()), 1)
        self.assertEqual(int(row[box[0]]), 120)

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

    def test_vhr_mask_proposals_preview_the_full_image(self):
        image = Image.new("RGB", (900, 600), (20, 30, 40))
        mask = Image.new("L", image.size, 0)
        mask.paste(255, (300, 180, 600, 420))
        captured = []

        def fake_pipeline(**kwargs):
            edited = kwargs["img_rgb"].copy()
            work_w, work_h = edited.size
            edited.paste(
                (220, 80, 50),
                (
                    work_w // 3,
                    work_h // 3,
                    (work_w * 2) // 3,
                    (work_h * 2) // 3,
                ),
            )
            return edited

        def choose_mask(proposals):
            captured.extend(proposals)
            return 0

        self.engine._call_pipeline_adaptively = fake_pipeline
        self.engine.set_vhr_mask_selection_callback(choose_mask)
        with patch(
            "backend.tiling_selective.run_selective_hr_tiles",
            return_value=(
                image.copy(),
                [],
                {"active_tiles": 0, "grid_tiles": 0, "tiles": []},
            ),
        ):
            run_global_then_hr_edit(
                self.engine,
                full_rgb=image,
                mask_full_l=mask,
                prompt="changer les couleurs",
                steps=1,
                guidance_scale=1.0,
                seed=1,
                reference_count=1,
                tile_sides=[512],
                overlap_px=64,
                global_max_side=512,
                diff_threshold=0.04,
                dilation_px=0,
                mask_feather_px=0,
                tile_min_coverage=0.0,
                has_mask_pixels=True,
                fallback_to_current=True,
            )

        self.assertEqual(len(captured), 3)
        self.assertTrue(all(
            proposal["image"].size == image.size
            and proposal["box"] == [0, 0, image.width, image.height]
            for proposal in captured
        ))

    def test_unmasked_large_edit_automatically_preserves_native_quality(self):
        image = Image.new("RGB", (1536, 1024), (20, 30, 40))
        mask = Image.new("L", image.size, 0)
        calls = []
        estimate = self.engine.estimate_processing_resolution(
            image=image,
            mask=mask,
            settings={
                "edit_mode": "standard",
                "max_edit_side": 768,
                "hq_tile_side": 512,
            },
        )
        self.assertEqual(estimate["edit_mode"], "global_then_hr_tiles")
        self.assertTrue(estimate["vhr_mode"])
        self.assertFalse(estimate["resolution_decision_required"])

        def fake_pipeline(**kwargs):
            calls.append(kwargs)
            result = kwargs["img_rgb"].copy()
            if len(calls) == 1:
                width, height = result.size
                result.paste(
                    (210, 90, 60),
                    (width // 3, height // 3, width * 2 // 3, height * 2 // 3),
                )
            return result

        self.engine._call_pipeline_adaptively = fake_pipeline
        result = self.engine.edit_image(
            image=image,
            mask=mask,
            prompt="changer la couleur centrale",
            settings={
                "edit_mode": "standard",
                "max_edit_side": 768,
                "hq_tile_side": 512,
                "hq_overlap_px": 64,
                "auto_unload_idle": False,
            },
        )

        self.assertEqual(len(calls), 1)
        self.assertEqual(self.engine.last_hq_stats["mode"], "global_then_hr_tiles")
        self.assertTrue(self.engine.last_hq_stats["enabled"])
        self.assertEqual(result.size, image.size)
        self.assertEqual(result.getpixel((10, 10)), image.getpixel((10, 10)))
        self.assertNotEqual(
            result.getpixel((image.width // 2, image.height // 2)),
            image.getpixel((image.width // 2, image.height // 2)),
        )

    def test_large_masked_edit_restores_native_details_automatically(self):
        width, height = 1536, 1024
        y, x = np.indices((height, width))
        detail = np.stack(
            (
                (x * 17 + y * 11) % 256,
                (x * 7 + y * 23) % 256,
                (x * 31 + y * 5) % 256,
            ),
            axis=-1,
        ).astype(np.uint8)
        image = Image.fromarray(detail, mode="RGB")
        mask = Image.new("L", image.size, 0)
        mask.paste(255, (160, 128, 1376, 896))
        settings = {
            "edit_mode": "standard",
            "max_edit_side": 768,
            "hq_tile_side": 512,
            "hq_overlap_px": 64,
            "auto_unload_idle": False,
        }

        estimate = self.engine.estimate_processing_resolution(
            image=image,
            mask=mask,
            settings=settings,
        )
        self.assertEqual(estimate["edit_mode"], "global_then_hr_tiles")
        self.assertFalse(estimate["needs_confirmation"])

        calls = []

        def fake_pipeline(**kwargs):
            calls.append(kwargs)
            result = kwargs["img_rgb"].copy()
            if len(calls) == 1:
                result = Image.eval(
                    result, lambda value: min(255, value // 2 + 48)
                )
            return result

        self.engine._call_pipeline_adaptively = fake_pipeline
        result = self.engine.edit_image(
            image=image,
            mask=mask,
            prompt="changer les tons de la zone",
            settings=settings,
        )

        self.assertGreater(len(calls), 1)
        self.assertEqual(result.size, image.size)
        self.assertEqual(
            self.engine.last_hq_stats["mode"], "global_then_hr_tiles"
        )
        result_array = np.asarray(result)
        original_array = np.asarray(image)
        mask_array = np.asarray(mask) > 127
        self.assertTrue(np.any(result_array[mask_array] != original_array[mask_array]))
        self.assertGreater(
            np.abs(
                result_array[500:700, 400:600].astype(np.int16)
                - np.asarray(
                    image.crop((400, 500, 600, 700)), dtype=np.int16
                )
            ).mean(),
            5,
        )
        self.assertTrue(
            np.array_equal(
                result_array[20:40, 20:40],
                original_array[20:40, 20:40],
            )
        )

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

    def test_large_masked_estimate_reports_hr_restoration_and_output(self):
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

        self.assertEqual(estimate["edit_mode"], "global_then_hr_tiles")
        self.assertTrue(estimate["vhr_mode"])
        self.assertFalse(estimate["needs_confirmation"])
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

    def test_global_hr_estimate_reports_capped_global_pass_size(self):
        image = Image.new("RGB", (3840, 2160), (10, 20, 30))
        mask = Image.new("L", image.size, 255)
        estimate = self.engine.estimate_processing_resolution(
            image=image,
            mask=mask,
            settings={
                "edit_mode": "global_then_hr_tiles",
                "max_edit_side": 768,
                "hr_global_max_side": 1536,
            },
        )
        self.assertTrue(estimate["vhr_mode"])
        self.assertFalse(estimate["needs_confirmation"])
        self.assertLessEqual(
            max(estimate["global_processing_size"]), 768
        )
        self.assertEqual(estimate["resolution_policy"], "tiles")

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

    def test_standard_masked_edit_preserves_native_pixels_without_downscaling(self):
        y, x = np.indices((203, 307))
        detail = np.stack(
            (
                (x * 17 + y * 11) % 256,
                (x * 7 + y * 23) % 256,
                (x * 31 + y * 5) % 256,
            ),
            axis=-1,
        ).astype(np.uint8)
        image = Image.fromarray(detail, mode="RGB")
        mask = Image.new("L", image.size, 0)
        mask.paste(255, (40, 30, 267, 173))
        calls = []

        def identity_pipeline(**kwargs):
            calls.append(kwargs)
            return kwargs["img_rgb"].copy()

        self.engine._call_pipeline_adaptively = identity_pipeline
        result = self.engine.edit_image(
            image=image,
            mask=mask,
            prompt="conserver chaque détail",
            settings={
                "edit_mode": "standard",
                "max_edit_side": 768,
                "auto_unload_idle": False,
            },
        )

        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0]["width"] % 16, 0)
        self.assertEqual(calls[0]["height"] % 16, 0)
        self.assertGreaterEqual(calls[0]["width"], image.width)
        self.assertGreaterEqual(calls[0]["height"], image.height)
        np.testing.assert_array_equal(np.asarray(result), detail)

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

    def test_global_hr_edit_runs_one_global_pass_then_only_active_tiles(self):
        image = Image.new("RGB", (900, 700), (10, 20, 30))
        mask = Image.new("L", image.size, 0)
        mask.paste(255, (100, 100, 270, 270))
        calls = []

        def fake_pipeline(**kwargs):
            calls.append(kwargs)
            output = kwargs["img_rgb"].copy()
            array = np.asarray(output).copy()
            if len(calls) == 1:
                x0 = int(array.shape[1] * 0.15)
                x1 = int(array.shape[1] * 0.27)
                y0 = int(array.shape[0] * 0.15)
                y1 = int(array.shape[0] * 0.27)
                array[y0:y1, x0:x1] = (190, 160, 40)
                return Image.fromarray(array, mode="RGB")
            array[:, :] = (200, 170, 50)
            return Image.fromarray(array, mode="RGB")

        self.engine._call_pipeline_adaptively = fake_pipeline
        result = self.engine.edit_image(
            image=image,
            mask=mask,
            prompt="changer une zone",
            seed=7,
            settings={
                "edit_mode": "global_then_hr_tiles",
                "max_edit_side": 768,
                "hr_global_max_side": 768,
                "hq_tile_side": 512,
                "hq_overlap_px": 96,
                "hr_diff_threshold": 30,
                "hr_dilation_px": 12,
                "hr_feather_px": 10,
                "hr_tile_min_coverage": 0.002,
                "auto_unload_idle": False,
            },
        )

        stats = self.engine.last_hq_stats
        self.assertEqual(result.size, image.size)
        self.assertEqual(stats["mode"], "global_then_hr_tiles")
        # Zone plus petite qu'une tuile : une seule tuile, centrée dessus.
        self.assertEqual(stats["active_tiles"], 1)
        self.assertEqual(stats["grid_tiles"], 1)
        # Zone uniforme : aucune régénération FIBO par tuile, donc aucun
        # fantôme possible ; seule la passe globale appelle le modèle.
        self.assertEqual(stats["generated_tiles"], 0)
        self.assertEqual(len(calls), 1)
        self.assertEqual(stats["mask_selection"], "auto")
        np.testing.assert_array_equal(
            np.asarray(result)[10, 10],
            np.asarray(image)[10, 10],
        )

    def test_partial_mask_limits_hr_tiles_even_with_global_output_drift(self):
        image = Image.new("RGB", (4096, 3072), (20, 30, 40))
        mask = Image.new("L", image.size, 0)
        mask.paste(255, (120, 120, 420, 420))
        calls = []

        def fake_pipeline(**kwargs):
            calls.append(kwargs)
            if len(calls) == 1:
                result = Image.new("RGB", kwargs["img_rgb"].size, (90, 100, 110))
                result.paste((200, 80, 60), (30, 30, 105, 105))
                return result
            return kwargs["img_rgb"].copy()

        self.engine._call_pipeline_adaptively = fake_pipeline
        result = self.engine.edit_image(
            image=image,
            mask=mask,
            prompt="modifier la zone",
            settings={
                "edit_mode": "global_then_hr_tiles",
                "max_edit_side": 1024,
                "hq_tile_side": 1024,
                "hq_overlap_px": 96,
                "hr_dilation_px": 16,
                "hr_feather_px": 20,
                "hr_tile_min_coverage": 0.01,
            },
        )
        stats = self.engine.last_hq_stats
        self.assertEqual(stats["grid_tiles"], 1)
        self.assertEqual(stats["active_tiles"], 1)
        self.assertEqual(stats["generated_tiles"], 0)
        self.assertEqual(len(calls), 1)
        self.assertEqual(result.getpixel((3000, 2000)), image.getpixel((3000, 2000)))
        self.assertNotEqual(result.getpixel((200, 200)), image.getpixel((200, 200)))

    def test_partial_mask_with_only_external_changes_skips_hr_tiles(self):
        image = Image.new("RGB", (900, 700), (20, 30, 40))
        mask = Image.new("L", image.size, 0)
        mask.paste(255, (100, 100, 300, 300))
        calls = []

        def fake_pipeline(**kwargs):
            calls.append(kwargs)
            result = kwargs["img_rgb"].copy()
            result.paste((220, 100, 80), (500, 300, 700, 500))
            return result

        self.engine._call_pipeline_adaptively = fake_pipeline
        result = self.engine.edit_image(
            image=image,
            mask=mask,
            prompt="modifier la zone",
            settings={
                "edit_mode": "global_then_hr_tiles",
                "max_edit_side": 768,
                "hq_tile_side": 512,
            },
        )
        self.assertEqual(len(calls), 1)
        self.assertTrue(self.engine.last_hq_stats["empty_mask"])
        np.testing.assert_array_equal(np.asarray(result), np.asarray(image))

    def test_global_hr_without_painted_mask_detects_changes(self):
        image = Image.new("RGB", (700, 500), (20, 30, 40))
        mask = Image.new("L", image.size, 0)
        calls = []

        def fake_pipeline(**kwargs):
            calls.append(kwargs)
            result = kwargs["img_rgb"].copy()
            if len(calls) == 1:
                result.paste((200, 80, 60), (100, 100, 300, 300))
            return result

        self.engine._call_pipeline_adaptively = fake_pipeline
        result = self.engine.edit_image(
            image=image,
            mask=mask,
            prompt="modifier l'image",
            settings={
                "edit_mode": "global_then_hr_tiles",
                "max_edit_side": 768,
                "hq_tile_side": 512,
            },
        )
        self.assertEqual(len(calls), 1)
        self.assertGreaterEqual(self.engine.last_hq_stats["active_tiles"], 1)
        self.assertFalse(self.engine.last_hq_stats["change_mask"]["limited_to_user_mask"])
        self.assertNotEqual(result.getpixel((200, 200)), image.getpixel((200, 200)))

    def test_global_hr_computes_change_mask_at_global_work_resolution(self):
        image = Image.new("RGB", (1600, 1200), (20, 30, 40))
        mask = Image.new("L", image.size, 255)
        calls = []

        def fake_pipeline(**kwargs):
            calls.append(kwargs)
            output = kwargs["img_rgb"].copy()
            if len(calls) == 1:
                output.paste(
                    (180, 90, 60),
                    (
                        output.width // 3,
                        output.height // 3,
                        output.width * 2 // 3,
                        output.height * 2 // 3,
                    ),
                )
            return output

        self.engine._call_pipeline_adaptively = fake_pipeline
        self.engine.edit_image(
            image=image,
            mask=mask,
            prompt="modifier le centre",
            settings={
                "edit_mode": "global_then_hr_tiles",
                "hr_global_max_side": 512,
                "hq_tile_side": 512,
                "hr_diff_threshold": 24,
                "hr_dilation_px": 0,
                "hr_feather_px": 0,
                "hr_tile_min_coverage": 0.0,
                "auto_unload_idle": False,
            },
        )

        stats = self.engine.last_hq_stats
        self.assertEqual(stats["change_mask"]["analysis_size"], [512, 384])
        self.assertEqual(stats["change_mask"]["global_size"], [512, 384])
        self.assertGreater(stats["global_scale_factor"], 3.0)
        self.assertLess(stats["change_mask"]["raw_coverage"], 0.25)
        bbox = stats["change_mask"]["selection_bbox"]
        # Dilatation minimale proportionnelle à l'échelle (halo des sujets flous).
        self.assertGreaterEqual(bbox[0], 470)
        self.assertGreaterEqual(bbox[1], 350)
        self.assertLessEqual(bbox[2], 1130)
        self.assertLessEqual(bbox[3], 850)

    def test_global_hr_empty_change_mask_skips_all_hr_tiles(self):
        image = Image.new("RGB", (700, 500), (12, 24, 36))
        mask = Image.new("L", image.size, 255)
        calls = []

        def identity_pipeline(**kwargs):
            calls.append(kwargs)
            return kwargs["img_rgb"].copy()

        self.engine._call_pipeline_adaptively = identity_pipeline
        result = self.engine.edit_image(
            image=image,
            mask=mask,
            prompt="ne rien changer",
            settings={
                "edit_mode": "global_then_hr_tiles",
                "max_edit_side": 768,
                "hr_global_max_side": 768,
                "hq_tile_side": 512,
                "auto_unload_idle": False,
            },
        )
        self.assertEqual(len(calls), 1)
        self.assertTrue(self.engine.last_hq_stats["empty_mask"])
        np.testing.assert_array_equal(np.asarray(result), np.asarray(image))

    def test_global_hr_emits_upstream_passes_before_tile_grid(self):
        image = Image.new("RGB", (800, 500), (12, 24, 36))
        mask = Image.new("L", image.size, 255)
        events = []
        calls = []

        def fake_pipeline(**kwargs):
            calls.append(kwargs)
            output = kwargs["img_rgb"].copy()
            output.paste(
                (180, 160, 140),
                (
                    output.width // 4,
                    output.height // 4,
                    output.width * 3 // 4,
                    output.height * 3 // 4,
                ),
            )
            return output

        self.engine._call_pipeline_adaptively = fake_pipeline
        self.engine.set_tile_progress_callback(events.append)
        self.engine.edit_image(
            image=image,
            mask=mask,
            prompt="changer le centre",
            settings={
                "edit_mode": "global_then_hr_tiles",
                "max_edit_side": 512,
                "hr_global_max_side": 512,
                "hq_tile_side": 512,
                "hq_overlap_px": 64,
                "hr_diff_threshold": 20,
                "hr_dilation_px": 0,
                "hr_feather_px": 0,
                "hr_tile_min_coverage": 0.0,
                "auto_unload_idle": False,
            },
        )

        stages = [
            event["stage"] for event in events if event["kind"] == "stage"
        ]
        self.assertLess(stages.index("global_start"), stages.index("global_complete"))
        self.assertLess(stages.index("global_complete"), stages.index("change_mask"))
        self.assertLess(
            next(
                index
                for index, event in enumerate(events)
                if event["kind"] == "stage"
                and event["stage"] == "change_mask"
            ),
            next(index for index, event in enumerate(events) if event["kind"] == "plan"),
        )
        global_preview = next(
            event
            for event in events
            if event["kind"] == "stage" and event["stage"] == "global_complete"
        )
        self.assertEqual(global_preview["box"], [0, 0, 800, 500])
        self.assertEqual(global_preview["image"].size, image.size)
        self.assertIn("VHR 1/4", global_preview["label"])
        mask_preview = next(
            event
            for event in events
            if event["kind"] == "stage" and event["stage"] == "change_mask"
        )
        mask_pixels = np.asarray(mask_preview["image"])
        self.assertTrue(
            np.any(np.all(mask_pixels == (244, 63, 94), axis=2))
        )
        self.assertEqual(stages[-1], "complete")

    def test_selective_hr_composite_has_no_tile_boundary_seam(self):
        width, height = 768, 512
        y, x = np.indices((height, width))
        original = Image.fromarray(
            np.stack(
                (x * 0.25 + 20, y * 0.35 + 30, (x + y) * 0.15 + 10), axis=-1
            ).astype(np.uint8),
            mode="RGB",
        )
        edited = original.copy()
        edited_array = np.asarray(edited).copy()
        edited_array[:, 100:700] = (
            edited_array[:, 100:700].astype(np.int16) + 45
        ).astype(np.uint8)
        edited = Image.fromarray(edited_array, mode="RGB")
        masks = compute_change_masks(
            original, edited, diff_threshold=20, dilation_px=0, feather_px=10
        )
        self.engine._call_pipeline_adaptively = (
            lambda **kwargs: kwargs["img_rgb"].copy()
        )
        progress_events = []
        self.engine.set_tile_progress_callback(progress_events.append)

        result, _regions, stats = run_selective_hr_tiles(
            self.engine,
            full_rgb=original,
            guidance_hr=edited,
            masks=ChangeMasks(
                selection=masks.selection,
                alpha=masks.alpha,
                raw=masks.raw,
                stats=masks.stats,
            ),
            steps=4,
            guidance_scale=1.0,
            seed=1,
            reference_count=1,
            tile_side=512,
            overlap_px=96,
            tile_min_coverage=0.0,
        )
        expected = Image.composite(edited, original, masks.alpha)
        difference = np.abs(
            np.asarray(result).astype(np.int16)
            - np.asarray(expected).astype(np.int16)
        )
        self.assertGreaterEqual(stats["active_tiles"], 2)
        progress_plan = next(
            event for event in progress_events if event["kind"] == "plan"
        )
        self.assertEqual(progress_plan["mode"], "global_then_hr_tiles")
        self.assertEqual(
            len([event for event in progress_events if event["kind"] == "tile"]),
            stats["active_tiles"],
        )
        # Le grain d'origine est restitué : écart maximal borné, pas de raccord.
        self.assertLessEqual(int(difference.max()), 4)
        self.assertEqual(stats["generated_tiles"], 0)
        self.assertLessEqual(float(difference[80:430, 410:520].mean()), 1.0)

    def test_hr_details_are_anchored_and_never_repeat_edit_prompt(self):
        y, x = np.indices((512, 1024))
        texture = np.where(((x // 3) + (y // 3)) % 2, 168, 88).astype(np.uint8)
        image = Image.fromarray(np.stack((texture,) * 3, axis=-1), "RGB")
        mask = Image.new("L", image.size, 255)
        calls = []

        def fake_pipeline(**kwargs):
            calls.append(kwargs)
            if len(calls) == 1:
                output = kwargs["img_rgb"].copy()
                output.paste((140, 150, 160), (150, 100, 650, 400))
                return output
            width, height = kwargs["img_rgb"].size
            ty, tx = np.indices((height, width))
            pixels = np.where((tx + ty) % 2, 250, 30).astype(np.uint8)
            return Image.fromarray(np.stack((pixels,) * 3, axis=-1), "RGB")

        self.engine._call_pipeline_adaptively = fake_pipeline
        result = self.engine.edit_image(
            image=image,
            mask=mask,
            prompt="replace the woman with a panda",
            settings={
                "edit_mode": "global_then_hr_tiles",
                "max_edit_side": 768,
                "hr_global_max_side": 768,
                "hq_tile_side": 512,
                "hq_overlap_px": 96,
                "hr_diff_threshold": 24,
                "hr_dilation_px": 0,
                "hr_feather_px": 0,
                "hr_tile_min_coverage": 0.0,
                "auto_unload_idle": False,
            },
        )
        stats = self.engine.last_hq_stats
        self.assertGreater(stats["generated_tiles"], 0)
        # Le filet de sécurité ne doit jamais masquer un défaut de l'étape
        # (agrandissement ×1,3 : l'étape n'a pas lieu d'agir ici).
        self.assertNotIn("error", stats["native_texture"])
        self.assertEqual(len(calls), stats["generated_tiles"] + 1)
        from backend.colorimetry import PROMPT_FIDELITY_CLAUSE

        self.assertEqual(
            calls[0]["prompt"],
            f"replace the woman with a panda. {PROMPT_FIDELITY_CLAUSE}",
        )
        self.assertEqual(calls[0]["prompt_context"], "VHR passe globale 1/4")
        for call in calls[1:]:
            self.assertTrue(call["prompt_context"].startswith("VHR tuile HR "))
            self.assertEqual(call["prompt"], DETAIL_PROMPT)
            self.assertNotIn("panda", call["prompt"])
            # Aucun masque natif : FIBO ne doit jamais réinventer la zone.
            self.assertIsNone(call["mask_l"].getbbox())
            self.assertEqual(call["reference_count"], 1)
        result_array = np.asarray(result, dtype=np.float32)
        inside = result_array[250:450, 350:750, 0]
        # Basses fréquences ancrées à la passe globale.
        self.assertLess(abs(float(inside.mean()) - 140.0), 12.0)
        # Détails restitués, mais jamais plus contrastés que l'original voisin
        # (±40 niveaux) malgré une sortie de tuile à ±110.
        detail = inside - np.asarray(
            Image.fromarray(inside.astype(np.uint8)).filter(
                ImageFilter.GaussianBlur(radius=6)
            ),
            dtype=np.float32,
        )
        self.assertGreater(float(detail.std()), 5.0)
        self.assertLess(float(np.abs(detail).max()), 75.0)

    def test_blurred_area_removal_never_calls_fibo_tiles_and_keeps_grain(self):
        rng = np.random.default_rng(5)
        background = Image.new("RGB", (1600, 1000), (70, 110, 60))
        draw_noise = np.clip(
            np.asarray(background, dtype=np.float32)
            + rng.normal(0.0, 2.0, (1000, 1600, 1)),
            0,
            255,
        ).astype(np.uint8)
        image = Image.fromarray(draw_noise, "RGB")
        person = Image.new("L", image.size, 0)
        person.paste(255, (600, 300, 800, 800))
        person = person.filter(ImageFilter.GaussianBlur(20))
        image = Image.composite(
            Image.new("RGB", image.size, (25, 20, 18)), image, person
        )
        calls = []

        def fake_pipeline(**kwargs):
            calls.append(kwargs)
            if len(calls) == 1:
                work = kwargs["img_rgb"].copy()
                work_array = np.asarray(work).copy()
                scale = work.width / image.width
                y0, y1 = int(250 * scale), int(850 * scale)
                x0, x1 = int(550 * scale), int(850 * scale)
                work_array[y0:y1, x0:x1] = (70, 110, 60)
                return Image.fromarray(work_array, "RGB")
            raise AssertionError("Aucune tuile FIBO attendue en zone floue.")

        self.engine._call_pipeline_adaptively = fake_pipeline
        result = self.engine.edit_image(
            image=image,
            mask=Image.new("L", image.size, 0),
            prompt="remove the blurred person",
            settings={
                "edit_mode": "global_then_hr_tiles",
                "hr_global_max_side": 512,
                "hq_tile_side": 512,
                "auto_unload_idle": False,
            },
        )
        stats = self.engine.last_hq_stats
        self.assertEqual(len(calls), 1)
        self.assertGreater(stats["deterministic_tiles"], 0)
        self.assertEqual(stats["generated_tiles"], 0)
        inside = np.asarray(result, dtype=np.float32)[450:650, 650:750]
        # Le sujet flou disparaît sans halo et le grain d'origine est restitué.
        self.assertLess(
            float(np.abs(inside.mean(axis=(0, 1)) - (70, 110, 60)).max()), 6.0
        )
        self.assertGreater(float(inside[..., 1].std()), 1.0)
        self.assertLess(float(inside[..., 1].std()), 4.0)

    def test_sharpness_is_calibrated_on_image_noise_not_absolute_level(self):
        from backend.change_mask import gaussian_blur_array

        rng = np.random.default_rng(12)
        height, width = 1000, 1600
        # Même grain photographique partout (bruit corrélé, comme un capteur).
        luma = 120.0 + 2.5 * gaussian_blur_array(
            rng.standard_normal((height, width)).astype(np.float32), 0.6
        )
        # À gauche : texture nette de faible contraste (peau), sous l'ancien
        # seuil absolu. À droite : bokeh très contrasté mais sans détail fin.
        skin = gaussian_blur_array(
            rng.standard_normal((height, width)).astype(np.float32), 1.5
        )
        bokeh = gaussian_blur_array(
            rng.standard_normal((height, width)).astype(np.float32), 14.0
        )
        luma[:, :800] += 3.0 * skin[:, :800] / skin.std()
        luma[:, 800:] += 25.0 * bokeh[:, 800:] / bokeh.std()
        image = Image.fromarray(
            np.stack((np.clip(luma, 0, 255).astype(np.uint8),) * 3, axis=-1),
            "RGB",
        )
        scale = 5.9
        noise_ratio = estimate_noise_signature(image, scale)
        results = {}
        for name, box in (("skin", (250, 350, 550, 650)), ("bokeh", (1050, 350, 1350, 650))):
            selection = Image.new("L", image.size, 0)
            selection.paste(255, box)
            tile = (box[0] - 100, box[1] - 100, box[2] + 100, box[3] + 100)
            results[name] = _analyze_tile(
                image,
                selection,
                tile,
                scale_factor=scale,
                detail_radius=17.0,
                noise_ratio=noise_ratio,
            )
        self.assertLess(results["skin"].sharp_detail, 2.5)
        self.assertTrue(results["skin"].needs_generation)
        self.assertFalse(results["bokeh"].needs_generation)

    def test_native_texture_is_borrowed_from_intact_neighbourhood(self):
        from backend.change_mask import gaussian_blur_array
        from backend.texture_restore import restore_native_texture

        rng = np.random.default_rng(4)
        height, width = 900, 1200
        _, x = np.indices((height, width))
        luma = 90.0 + 60.0 * x / width + 20.0 * gaussian_blur_array(
            rng.standard_normal((height, width)).astype(np.float32), 0.7
        )
        original = Image.fromarray(
            np.stack((np.clip(luma, 0, 255).astype(np.uint8),) * 3, axis=-1),
            "RGB",
        )
        scale = 6.0
        upscaled = original.resize(
            (width // 6, height // 6), Image.Resampling.LANCZOS
        ).resize((width, height), Image.Resampling.LANCZOS)
        box = (450, 300, 750, 600)
        alpha = Image.new("L", original.size, 0)
        alpha.paste(255, box)
        alpha = alpha.filter(ImageFilter.GaussianBlur(8))
        edited = Image.composite(upscaled, original, alpha)
        restored, stats = restore_native_texture(
            original, edited, alpha, [box], scale
        )

        def fine(image):
            values = np.asarray(image.crop((500, 350, 700, 550)), dtype=np.float32)
            luma_crop = values.mean(axis=2)
            return luma_crop - gaussian_blur_array(luma_crop, 3.0), values

        original_fine, _ = fine(original)
        edited_fine, edited_values = fine(edited)
        restored_fine, restored_values = fine(restored)
        self.assertTrue(stats["applied"])
        self.assertLess(edited_fine.std(), 0.4 * original_fine.std())
        self.assertGreater(restored_fine.std(), 0.7 * original_fine.std())
        self.assertLess(restored_fine.std(), 1.2 * original_fine.std())
        # Seule la micro-texture change : modelé et teinte restent ceux de la
        # retouche.
        low_shift = np.abs(
            gaussian_blur_array(restored_values, 6.0)
            - gaussian_blur_array(edited_values, 6.0)
        )
        self.assertLess(float(low_shift.mean()), 1.0)
        outside = np.asarray(alpha) == 0
        np.testing.assert_array_equal(
            np.asarray(restored)[outside], np.asarray(original)[outside]
        )

    def test_native_texture_adds_nothing_without_similar_source(self):
        from backend.texture_restore import restore_native_texture

        rng = np.random.default_rng(8)
        original_array = np.clip(
            128.0 + rng.normal(0.0, 6.0, (700, 900, 1)), 0, 255
        ).astype(np.uint8).repeat(3, axis=2)
        original = Image.fromarray(original_array, "RGB")
        box = (330, 230, 570, 470)
        alpha = Image.new("L", original.size, 0)
        alpha.paste(255, box)
        # Objet nouveau, clair et lisse : rien d'aussi clair alentour.
        edited = original.copy()
        edited.paste((235, 235, 235), box)
        restored, _ = restore_native_texture(
            original, edited, alpha, [box], 6.0
        )
        inside = np.asarray(restored, dtype=np.int16)[260:440, 360:540]
        self.assertLessEqual(int(np.abs(inside - 235).max()), 1)

    def test_native_detail_survives_zones_touching_every_border(self):
        from backend.texture_restore import restore_native_texture

        rng = np.random.default_rng(2)
        image = Image.fromarray(
            np.clip(128 + rng.normal(0, 8, (300, 400, 3)), 0, 255).astype(np.uint8)
        )
        boxes = (
            (100, 290, 300, 300), (390, 100, 400, 200), (380, 290, 400, 300),
            (100, 0, 300, 8), (0, 100, 8, 200), (200, 150, 206, 156),
        )
        for box in boxes:
            alpha = Image.new("L", image.size, 0)
            alpha.paste(255, box)
            for value in (None, 0, 255):
                unchanged = None if value is None else Image.new("L", image.size, value)
                with self.subTest(box=box, unchanged=value):
                    output, _ = restore_native_texture(
                        image, image, alpha, [box], 6.0, unchanged=unchanged
                    )
                    self.assertEqual(output.size, image.size)

    def test_unchanged_zone_gets_exact_native_detail_and_removal_no_halo(self):
        from backend.change_mask import gaussian_blur_array
        from backend.texture_restore import restore_native_texture

        rng = np.random.default_rng(6)
        height, width = 800, 1200
        y, x = np.indices((height, width))
        background = 120.0 + 15.0 * gaussian_blur_array(
            rng.standard_normal((height, width)).astype(np.float32), 0.7
        )
        background[:, :250] = 8.0
        disc = (y - 400) ** 2 + (x - 700) ** 2 < 90 ** 2
        original_luma = background.copy()
        original_luma[disc] = 30.0

        def rgb(values):
            return Image.fromarray(
                np.stack((np.clip(values, 0, 255).astype(np.uint8),) * 3, axis=-1)
            )

        original, target = rgb(original_luma), rgb(background)
        upscaled = target.resize((200, 133), Image.Resampling.LANCZOS).resize(
            (width, height), Image.Resampling.LANCZOS
        )
        box = (150, 150, 1000, 650)
        alpha = Image.new("L", original.size, 0)
        alpha.paste(255, box)
        alpha = alpha.filter(ImageFilter.GaussianBlur(10))
        edited = Image.composite(upscaled, original, alpha)
        changed = Image.fromarray((disc * 255).astype(np.uint8)).filter(
            ImageFilter.MaxFilter(41)
        )
        unchanged = Image.fromarray(255 - np.asarray(changed))
        restored, stats = restore_native_texture(
            original, edited, alpha, [box], 6.0, unchanged=unchanged
        )
        result = np.asarray(restored, dtype=np.float32).mean(axis=2)
        self.assertTrue(stats["applied"])
        # Intact (aplat noir et texture) : détail de l'original à l'identique.
        np.testing.assert_allclose(
            result[200:600, 170:240], background[200:600, 170:240], atol=1.0
        )
        intact = result[200:600, 300:500] - background[200:600, 300:500]
        self.assertLess(float(np.abs(intact).mean()), 1.0)
        # Objet retiré : pas de retour, pas de halo autour.
        distance = np.sqrt((y - 400) ** 2 + (x - 700) ** 2)
        ring = (distance > 115) & (distance < 170)
        halo = np.abs(
            gaussian_blur_array(result, 12.0) - gaussian_blur_array(background, 12.0)
        )[ring]
        self.assertLess(float(halo.max()), 1.5)
        self.assertLess(abs(float(result[disc].mean()) - 120.0), 3.0)

    def test_displaced_content_gets_its_own_native_detail_back(self):
        from backend.change_mask import gaussian_blur_array
        import backend.texture_restore as texture_restore

        rng = np.random.default_rng(11)
        height, width = 640, 800
        y, x = np.indices((height, width))
        # Mèches/sourcils : traits fins contrastés sur une texture de peau.
        luma = 140.0 + 6.0 * gaussian_blur_array(
            rng.standard_normal((height, width)).astype(np.float32), 0.7
        )
        for _ in range(120):
            cx, cy = rng.uniform(150, 650), rng.uniform(150, 490)
            angle = rng.uniform(0, np.pi)
            along = (x - cx) * np.cos(angle) + (y - cy) * np.sin(angle)
            across = -(x - cx) * np.sin(angle) + (y - cy) * np.cos(angle)
            luma -= 70.0 * np.exp(-(across / 0.9) ** 2) * (np.abs(along) < 25)
        luma = np.clip(luma, 0, 255)
        original = Image.fromarray(np.stack((luma.astype(np.uint8),) * 3, axis=-1))
        shift = (14, 9)
        moved = np.roll(luma, shift, axis=(0, 1))
        # La retouche déplace le contenu et perd le détail fin (×4).
        soft = Image.fromarray(moved.astype(np.uint8)).resize(
            (width // 4, height // 4), Image.Resampling.LANCZOS
        ).resize((width, height), Image.Resampling.LANCZOS)
        edited = Image.fromarray(np.stack((np.asarray(soft),) * 3, axis=-1))
        box = (100, 100, 700, 540)
        alpha = Image.new("L", original.size, 0)
        alpha.paste(255, box)
        unchanged = Image.new("L", original.size, 0)

        def fine(image):
            values = np.asarray(image, dtype=np.float32).mean(axis=2)
            return (values - gaussian_blur_array(values, 2.0))[200:440, 200:600]

        target = fine(Image.fromarray(np.stack((moved.astype(np.uint8),) * 3, axis=-1)))

        def correlation(image):
            return float(np.corrcoef(fine(image).ravel(), target.ravel())[0, 1])

        tracked, stats = texture_restore.restore_native_texture(
            original, edited, alpha, [box], 4.0, unchanged=unchanged
        )
        with patch.object(texture_restore, "align_original", return_value=None):
            borrowed, _ = texture_restore.restore_native_texture(
                original, edited, alpha, [box], 4.0, unchanged=unchanged
            )
        self.assertGreater(stats["regions"][0]["tracked_share"], 0.3)
        # Le détail d'origine revient à sa nouvelle place, pas une texture
        # empruntée ailleurs.
        self.assertGreater(correlation(tracked), 0.8)
        self.assertLess(correlation(borrowed), 0.6)
        # Modelé et teinte restent ceux de la retouche.
        low_shift = np.abs(
            gaussian_blur_array(np.asarray(tracked, dtype=np.float32), 6.0)
            - gaussian_blur_array(np.asarray(edited, dtype=np.float32), 6.0)
        )[150:490, 150:650]
        self.assertLess(float(low_shift.mean()), 1.0)

    def test_tracking_never_brings_back_a_removed_object(self):
        from backend.change_mask import _dilate_binary, gaussian_blur_array
        from backend.texture_restore import restore_native_texture

        rng = np.random.default_rng(12)
        height, width = 600, 800
        y, x = np.indices((height, width))
        background = 120.0 + 25.0 * np.sin(x / 9.0) * np.sin(y / 11.0)
        background += 4.0 * gaussian_blur_array(
            rng.standard_normal((height, width)).astype(np.float32), 0.7
        )
        disc = (y - 300) ** 2 + (x - 400) ** 2 < 70 ** 2
        # Objet à retirer : même teinte moyenne, trame fine et anneau net.
        weave = 120.0 + 40.0 * np.sign(np.sin(x * 1.4) * np.sin(y * 1.4))
        original_luma = np.where(disc, weave, background)
        ring = np.abs(np.sqrt((y - 300) ** 2 + (x - 400) ** 2) - 70) < 2
        original_luma[ring] = 20.0

        def rgb(values):
            return Image.fromarray(
                np.stack((np.clip(values, 0, 255).astype(np.uint8),) * 3, axis=-1)
            )

        shift = (6, 10)
        original = rgb(original_luma)
        edited = rgb(np.roll(background, shift, axis=(0, 1))).resize(
            (200, 150), Image.Resampling.LANCZOS
        ).resize((width, height), Image.Resampling.LANCZOS)
        box = (150, 100, 650, 500)
        alpha = Image.new("L", original.size, 0)
        alpha.paste(255, box)
        restored, _ = restore_native_texture(
            original, edited, alpha, [box], 4.0,
            unchanged=Image.new("L", original.size, 0),
        )
        values = np.asarray(restored, dtype=np.float32).mean(axis=2)
        moved_disc = np.roll(disc, shift, axis=(0, 1))
        core = moved_disc & ~_dilate_binary(~moved_disc, 6)
        fine = values - gaussian_blur_array(values, 2.0)
        background_fine = np.roll(background, shift, axis=(0, 1))
        background_fine -= gaussian_blur_array(background_fine, 2.0)
        # La trame de l'objet retiré (±40) ne revient pas : la zone garde au
        # plus le grain du fond.
        self.assertLess(float(fine[core].std()), 2.0 * float(background_fine[core].std()))
        moved_ring = np.roll(ring, shift, axis=(0, 1))
        self.assertGreater(float(values[moved_ring].mean()), 100.0)

    def test_unchanged_map_flags_erased_fine_structure_but_not_global_softening(self):
        from backend.change_mask import gaussian_blur_array
        from backend.tiling_selective import _unchanged_map

        rng = np.random.default_rng(7)
        height, width, work = 1200, 1800, (307, 205)
        background = 120.0 + 15.0 * gaussian_blur_array(
            rng.standard_normal((height, width)).astype(np.float32), 0.7
        )
        y, x = np.indices((height, width))
        # Fil fin et discret (2 px, −25) : à la résolution de la passe
        # globale, son retrait est noyé dans le bruit de l'écart brut.
        wire = (np.abs((y - 600) - 0.3 * (x - 900)) < 1.0) & (x > 1000) & (x < 1600)
        with_wire = background.copy()
        with_wire[wire] -= 25.0

        def rgb(values):
            return Image.fromarray(
                np.stack((np.clip(values, 0, 255).astype(np.uint8),) * 3, axis=-1)
            )

        def work_image(values, soften=0.0):
            array = np.asarray(
                rgb(values).resize(work, Image.Resampling.LANCZOS), dtype=np.float32
            )
            if soften:
                array = gaussian_blur_array(array, soften)
            array += rng.normal(0.0, 0.8, array.shape)
            return Image.fromarray(np.clip(array, 0, 255).astype(np.uint8))

        selection = np.zeros((work[1], work[0]), dtype=bool)
        selection[60:160, 150:290] = True
        source = rgb(with_wire).resize(work, Image.Resampling.LANCZOS)
        erased, stats = _unchanged_map(
            source, work_image(background), selection,
            diff_threshold=24.0, full_size=(width, height),
            crop_box=(0, 0, width, height),
        )
        self.assertTrue(stats["calibrated"])
        self.assertLess(
            float((np.asarray(erased, dtype=np.float32) / 255.0)[wire].mean()), 0.1
        )
        # Adoucissement général de la passe (aller-retour VAE) : rien n'est
        # pris pour un effacement, le détail natif reste rendu.
        softened, _ = _unchanged_map(
            rgb(background).resize(work, Image.Resampling.LANCZOS),
            work_image(background, soften=0.6), selection,
            diff_threshold=24.0, full_size=(width, height),
            crop_box=(0, 0, width, height),
        )
        zone = np.asarray(
            Image.fromarray(selection.astype(np.uint8) * 255).resize(
                (width, height), Image.Resampling.NEAREST
            )
        ) > 127
        self.assertGreater(
            float((np.asarray(softened, dtype=np.float32) / 255.0)[zone].mean()), 0.9
        )

    def test_unchanged_map_requires_reference_outside_selection(self):
        from backend.tiling_selective import _unchanged_map

        image = Image.new("RGB", (200, 150), (90, 90, 90))
        unchanged, stats = _unchanged_map(
            image, image, np.ones((150, 200), dtype=bool),
            diff_threshold=24.0, full_size=(200, 150), crop_box=(0, 0, 200, 150),
        )
        self.assertIsNone(unchanged)
        self.assertFalse(stats["calibrated"])

    def test_smoothing_requests_disable_native_detail(self):
        from backend.texture_restore import requests_smoothing

        for prompt in ("lisse la peau", "Adoucis le visage", "smooth the skin",
                       "airbrush her face", "débruite la photo"):
            with self.subTest(prompt=prompt):
                self.assertTrue(requests_smoothing(prompt))
        for prompt in ("supprime la montre", "supprime la personne floue",
                       "remove the blurred person and blend smoothly", "", None):
            with self.subTest(prompt=prompt):
                self.assertFalse(requests_smoothing(prompt))

    def test_native_detail_failure_keeps_edit_but_cancellation_propagates(self):
        from backend.tiling_selective import _restore_native_texture

        image = Image.new("RGB", (64, 64), (10, 20, 30))
        selection = Image.new("L", image.size, 255)
        masks = ChangeMasks(
            selection=selection, alpha=selection, raw=selection, stats={}
        )
        logs = []
        self.engine.emit_log = logs.append
        with patch(
            "backend.tiling_selective.restore_native_texture",
            side_effect=MemoryError("plus de mémoire"),
        ):
            result, stats = _restore_native_texture(
                self.engine, image, image, masks, 6.0
            )
        self.assertIs(result, image)
        self.assertFalse(stats["applied"])
        self.assertTrue(any("ignorée" in line for line in logs))
        with patch(
            "backend.tiling_selective.restore_native_texture",
            side_effect=InterruptedError(),
        ), self.assertRaises(InterruptedError):
            _restore_native_texture(self.engine, image, image, masks, 6.0)

    def test_overlapping_regions_are_processed_once_in_any_order(self):
        from backend.texture_restore import restore_native_texture

        rng = np.random.default_rng(9)
        image = Image.fromarray(
            np.clip(128 + rng.normal(0, 10, (700, 1000, 3)), 0, 255).astype(np.uint8)
        )
        boxes = [(300, 300, 420, 420), (520, 320, 640, 440)]
        alpha = Image.new("L", image.size, 0)
        for box in boxes:
            alpha.paste(255, box)
        edited = image.filter(ImageFilter.GaussianBlur(4))
        edited = Image.composite(edited, image, alpha)
        first, stats = restore_native_texture(image, edited, alpha, boxes, 6.0)
        second, _ = restore_native_texture(image, edited, alpha, boxes[::-1], 6.0)
        self.assertEqual(len(stats["regions"]), 1)
        np.testing.assert_array_equal(np.asarray(first), np.asarray(second))

    def test_changed_flat_dark_area_never_gets_neighbouring_dark_weave(self):
        from backend.texture_restore import restore_native_texture

        rng = np.random.default_rng(11)
        height, width = 900, 1200
        y, x = np.indices((height, width))
        luma = 10.0 + 0.2 * rng.standard_normal((height, width))
        # Peau claire texturée à droite, sangle tissée sombre en haut à gauche.
        skin = x >= 700
        luma[skin] = 180.0 + 6.0 * rng.standard_normal(int(skin.sum()))
        weave = (y < 300) & (x < 400)
        luma[weave] = 14.0 + 8.0 * (((x[weave] // 3) + (y[weave] // 3)) % 2)
        original = Image.fromarray(
            np.stack((np.clip(luma, 0, 255).astype(np.uint8),) * 3, axis=-1)
        )
        # Bracelet retiré : la zone devient un aplat sombre, au bord de la peau.
        box = (520, 400, 760, 640)
        edited_luma = luma.copy()
        edited_luma[400:640, 520:700] = 10.0
        edited = Image.fromarray(
            np.stack((np.clip(edited_luma, 0, 255).astype(np.uint8),) * 3, axis=-1)
        )
        alpha = Image.new("L", original.size, 0)
        alpha.paste(255, box)
        restored, _ = restore_native_texture(
            original, edited, alpha, [box], 6.0,
            unchanged=Image.new("L", original.size, 0),
        )
        dark = np.asarray(restored, dtype=np.float32).mean(axis=2)[420:620, 540:660]
        self.assertLess(float(dark.std()), 0.8)
        self.assertLess(float(np.abs(dark - 10.0).max()), 4.0)

    def test_false_seams_on_one_surface_are_reconciled_but_real_edits_kept(self):
        from backend.change_mask import gaussian_blur_array, reconcile_false_seams

        rng = np.random.default_rng(13)
        height, width = 300, 400
        y, x = np.indices((height, width))
        # Joue : modelé lisse et grain ; chapeau : disque aux bords francs.
        skin = 120.0 + 30.0 * np.sin(x / 90.0) + 2.0 * rng.standard_normal((height, width))
        hat = (y - 80) ** 2 + (x - 300) ** 2 < 50 ** 2
        source_luma = np.where(hat, 60.0, skin)
        edited_luma = source_luma + 15.0          # dérive de teinte de la passe
        edited_luma[hat] = 200.0                  # recoloration voulue
        alpha = np.zeros((height, width), dtype=np.float32)
        alpha[:, 150:] = 1.0                      # visage repris en partie seulement
        alpha[120:200, 220:300] = 0.0             # « trou » gardé d'origine

        def rgb(values):
            return Image.fromarray(
                np.stack((np.clip(values, 0, 255).astype(np.uint8),) * 3, axis=-1)
            )

        result, stats = reconcile_false_seams(rgb(source_luma), rgb(edited_luma), alpha)
        output = np.asarray(result, dtype=np.float32).mean(axis=2)
        self.assertTrue(stats["seams_reconciled"])
        # Raccord visible = marche du résidu (composé − original) à la frontière.
        before = alpha * (edited_luma - source_luma)
        after = alpha * (output - source_luma)

        def seam_step(values, rows, left, right):
            smooth = gaussian_blur_array(values, 2.0)
            return float(np.abs(smooth[rows, left] - smooth[rows, right]).mean())

        rows = slice(20, 110)
        self.assertGreater(seam_step(before, rows, 145, 155), 10.0)
        self.assertLess(seam_step(after, rows, 145, 155), 3.0)
        self.assertGreater(seam_step(before, slice(130, 190), 215, 225), 10.0)
        self.assertLess(seam_step(after, slice(130, 190), 215, 225), 3.0)
        # La recoloration bordée d'un vrai contour est conservée.
        np.testing.assert_allclose(output[hat & (alpha > 0)].mean(), 200.0, atol=4.0)
        # Un objet retiré sur un fond déjà raccord n'est pas corrigé.
        removed, _ = reconcile_false_seams(rgb(source_luma), rgb(np.where(hat, skin, source_luma)), alpha)
        removed = np.asarray(removed, dtype=np.float32).mean(axis=2)
        self.assertLess(float(np.abs(removed - np.where(hat, skin, source_luma))[hat].mean()), 2.0)

    def test_false_seam_reconciliation_ignores_painted_mask_borders(self):
        from backend.change_mask import reconcile_false_seams

        source = Image.new("RGB", (200, 160), (110, 110, 110))
        edited = Image.new("RGB", (200, 160), (150, 150, 150))
        alpha = np.zeros((160, 200), dtype=np.float32)
        alpha[40:120, 50:150] = 1.0
        limit = alpha > 0.5
        output, stats = reconcile_false_seams(source, edited, alpha, limit=limit)
        self.assertFalse(stats["seams_reconciled"])
        np.testing.assert_array_equal(np.asarray(output), np.asarray(edited))
        tiny, stats = reconcile_false_seams(
            Image.new("RGB", (8, 8)), Image.new("RGB", (8, 8)), np.ones((8, 8), np.float32)
        )
        self.assertFalse(stats["seams_reconciled"])
    def test_selective_hr_progress_only_previews_alpha_selected_pixels(self):
        original = Image.new("RGB", (512, 384), (30, 40, 50))
        selection = Image.new("L", original.size, 0)
        selection.paste(255, (180, 120, 332, 264))
        masks = ChangeMasks(
            selection=selection,
            alpha=selection.copy(),
            raw=selection.copy(),
            stats={},
        )

        def noisy_pipeline(**kwargs):
            width, height = kwargs["img_rgb"].size
            y, x = np.indices((height, width))
            noise = ((x * 29 + y * 17) % 256).astype(np.uint8)
            return Image.fromarray(
                np.stack((noise, noise, noise), axis=-1), mode="RGB"
            )

        events = []
        self.engine._call_pipeline_adaptively = noisy_pipeline
        self.engine.set_tile_progress_callback(events.append)
        guidance = Image.composite(
            Image.new("RGB", original.size, (90, 140, 60)), original, selection
        )
        run_selective_hr_tiles(
            self.engine,
            full_rgb=original,
            guidance_hr=guidance,
            masks=masks,
            steps=1,
            guidance_scale=1.0,
            seed=1,
            reference_count=1,
            tile_side=512,
            overlap_px=64,
            tile_min_coverage=0.0,
        )

        preview = next(event["image"] for event in events if event["kind"] == "tile")
        preview_array = np.asarray(preview)
        mask_array = np.asarray(selection) > 127
        np.testing.assert_array_equal(
            preview_array[~mask_array],
            np.asarray(original)[~mask_array],
        )
        self.assertTrue(np.any(preview_array[mask_array] != np.asarray(original)[mask_array]))

    def test_change_weight_keeps_sharp_unchanged_neighbour_but_removed_object(self):
        from backend.change_mask import change_weight_map

        rng = np.random.default_rng(9)
        source_array = np.full((200, 300, 3), 200, dtype=np.uint8)
        # Personne nette (texturée) qui reste, objet retiré juste à côté.
        source_array[40:180, 60:120] = rng.integers(0, 60, (140, 60, 3))
        source_array[60:180, 125:175] = (30, 30, 30)
        edited_array = source_array.copy()
        edited_array[60:180, 125:175] = 200
        weight = change_weight_map(
            Image.fromarray(source_array), Image.fromarray(edited_array),
            diff_threshold=24,
        )
        self.assertLess(float(weight[100:160, 70:110].mean()), 0.1)
        self.assertGreater(float(weight[80:170, 135:165].min()), 0.95)

    def test_local_pass_refines_sharp_removal_and_rejects_reappearance(self):
        y, x = np.indices((1400, 2100))
        texture = np.where(((x // 4) + (y // 4)) % 2, 190, 120).astype(np.uint8)
        base = np.stack((texture,) * 3, axis=-1)
        base[700:1000, 900:1050] = (20, 20, 20)
        image = Image.fromarray(base, "RGB")
        for reappear in (False, True):
            calls = []

            def fake_pipeline(**kwargs):
                calls.append(kwargs)
                output = np.asarray(kwargs["img_rgb"]).copy()
                if len(calls) == 1 or not reappear:
                    dark = output.max(axis=2) < 60
                    output[dark] = (155, 155, 155)
                return Image.fromarray(output, "RGB")

            self.engine._call_pipeline_adaptively = fake_pipeline
            self.engine.edit_image(
                image=image,
                mask=Image.new("L", image.size, 0),
                prompt="remove the post",
                seed=3,
                settings={
                    "edit_mode": "global_then_hr_tiles",
                    "hr_global_max_side": 512,
                    "hq_tile_side": 1024,
                    "auto_unload_idle": False,
                },
            )
            passes = self.engine.last_hq_stats["change_mask"]["local_passes"]
            self.assertTrue(passes)
            texture = self.engine.last_hq_stats["native_texture"]
            self.assertTrue(texture["applied"])
            self.assertNotIn("error", texture)
            self.assertTrue(calls[1]["prompt"].startswith("remove the post. "))
            self.assertIsNone(calls[1]["mask_l"].getbbox())
            self.assertEqual(
                passes[0]["status"], "rejected" if reappear else "applied"
            )

    def test_local_pass_tiles_large_sharp_recolor_at_native_resolution(self):
        from backend.change_mask import gaussian_blur_array

        y, x = np.indices((1400, 2100))
        checker = ((x // 4) + (y // 4)) % 2
        base = np.stack((np.where(checker, 190, 120),) * 3, axis=-1).astype(np.uint8)
        region = (slice(150, 1250), slice(200, 1900))
        base[region] = np.where(checker[region][..., None], (80, 40, 20), (40, 20, 10))
        image = Image.fromarray(base, "RGB")
        calls = []

        def fake_pipeline(**kwargs):
            calls.append(kwargs)
            output = np.asarray(kwargs["img_rgb"]).astype(np.int16)
            brown = output[..., 0] < 100
            output[brown] += 150
            return Image.fromarray(output.clip(0, 255).astype(np.uint8), "RGB")

        self.engine._call_pipeline_adaptively = fake_pipeline
        result = self.engine.edit_image(
            image=image,
            mask=Image.new("L", image.size, 0),
            prompt="make it blond",
            seed=3,
            settings={
                "edit_mode": "global_then_hr_tiles",
                "hr_global_max_side": 512,
                "hq_tile_side": 512,
                "auto_unload_idle": False,
            },
        )
        passes = self.engine.last_hq_stats["change_mask"]["local_passes"]
        self.assertEqual(passes[0]["status"], "applied")
        self.assertGreater(passes[0]["applied_tiles"], 1)
        local_calls = [
            call for call in calls[1:]
            if call["prompt"].startswith("make it blond")
        ]
        self.assertGreater(len(local_calls), 1)
        self.assertTrue(all(max(c["width"], c["height"]) <= 512 for c in local_calls))
        # Le damier de 4 px, perdu par la passe globale (÷4), est restitué.
        inner = np.asarray(result.convert("RGB"), dtype=np.float32)[400:1000, 500:1600, 0]
        high = inner - gaussian_blur_array(inner, 3.0)
        self.assertGreater(float(high.std()), 10.0)
        self.assertGreater(float(inner.mean()), 160.0)

    def test_merge_never_softens_an_already_sharp_tile_input(self):
        # Anneau net (contenu nouveau) dans l'ancre ; la sortie FIBO est plus
        # douce et son détail est plafonné au niveau de la peau voisine.
        y, x = np.indices((256, 256))
        radius = np.hypot(y - 128, x - 128)
        ring = (np.abs(radius - 60) < 3).astype(np.float32)
        anchor_array = 90.0 + 140.0 * ring
        anchor = Image.fromarray(np.stack((anchor_array.astype(np.uint8),) * 3, axis=-1))
        generated = anchor.filter(ImageFilter.GaussianBlur(2.5))
        merged = _merge_fine_details(
            anchor, generated, radius=6.0,
            gain=np.full((256, 256), 0.2, dtype=np.float32),
        )
        result = np.asarray(merged, dtype=np.float32)[..., 0]
        self.assertGreater(float(result[ring > 0].mean()), 215.0)
        halo = (np.abs(radius - 60) > 8) & (np.abs(radius - 60) < 14)
        self.assertLess(float(np.abs(result[halo] - 90.0).mean()), 2.0)

    def test_merge_fine_details_preserves_crisp_details_and_blocks_large_hallucinations(self):
        # Ancre floue (transition douce) + sortie HR nette (arête franche)
        anchor_arr = np.full((128, 128, 3), 120, dtype=np.uint8)
        anchor = Image.fromarray(anchor_arr, mode="RGB")
        generated_arr = np.full((128, 128, 3), 120, dtype=np.uint8)
        # Texture fine haute fréquence (rayures 2 px très contrastées)
        generated_arr[:, 40:88:2] = 220
        generated_arr[:, 41:88:2] = 20
        generated = Image.fromarray(generated_arr, mode="RGB")

        merged = _merge_fine_details(anchor, generated, radius=8.0)
        merged_arr = np.asarray(merged, dtype=np.int16)
        # Les détails fins sont transférés avec un vrai contraste (> 60 niveaux)
        self.assertGreater(int(merged_arr[64, 60, 0] - merged_arr[64, 61, 0]), 60)

        # Hallucination basse fréquence (grand bloc uniforme décalé de +110) rejetée
        hallucinated = Image.new("RGB", (128, 128), (230, 230, 230))
        merged_hallucinated = _merge_fine_details(anchor, hallucinated, radius=8.0)
        np.testing.assert_array_equal(
            np.asarray(merged_hallucinated),
            np.asarray(anchor),
        )

    def test_partial_mask_global_pass_crops_and_upscales_to_mask_resolution(self):
        width, height = 3072, 2048
        y, x = np.indices((height, width))
        # Image originale HR avec texture fine
        base = np.stack(
            ((x * 3) % 256, (y * 5) % 256, ((x + y) * 7) % 256), axis=-1
        ).astype(np.uint8)
        image = Image.fromarray(base, mode="RGB")
        mask = Image.new("L", image.size, 0)
        mask.paste(255, (900, 500, 2100, 1500))
        calls = []

        def fake_pipeline(**kwargs):
            calls.append(kwargs)
            work = kwargs["img_rgb"].copy()
            if len(calls) == 1:
                # Passe unique : remplace le centre du masque par une forme unie
                w, h = work.size
                work.paste((180, 140, 100), (w // 4, h // 4, 3 * w // 4, 3 * h // 4))
                return work
            # Passe tuile HR : synthétise des détails fins haute fréquence
            arr = np.asarray(work, dtype=np.int16).copy()
            th, tw = arr.shape[:2]
            ty, tx = np.indices((th, tw))
            fine = np.where((tx + ty) % 2 == 0, 55, -55)
            arr = np.clip(arr + fine[..., None], 0, 255).astype(np.uint8)
            return Image.fromarray(arr, mode="RGB")

        self.engine._call_pipeline_adaptively = fake_pipeline
        result = self.engine.edit_image(
            image=image,
            mask=mask,
            prompt="ajouter un panda",
            settings={
                "edit_mode": "global_then_hr_tiles",
                "max_edit_side": 768,
                "hr_global_max_side": 768,
                "hq_tile_side": 1024,
                "hq_overlap_px": 96,
                "hr_dilation_px": 8,
                "hr_feather_px": 8,
                "hr_tile_min_coverage": 0.01,
                "auto_unload_idle": False,
            },
        )
        stats = self.engine.last_hq_stats
        # Passe 1 cadrée sur la zone masquée (pas sur toute l'image 3072x2048)
        self.assertNotEqual(stats["global_crop_box"], [0, 0, width, height])
        self.assertGreater(stats["global_scale_factor"], 1.5)
        self.assertGreaterEqual(stats["active_tiles"], 1)
        # Les détails fins haute fréquence des tuiles HR sont bien présents dans le masque
        patch = np.asarray(result)[950:1050, 1450:1550, 0].astype(np.int16)
        local_contrast = float(np.abs(np.diff(patch, axis=1)).mean())
        self.assertGreater(local_contrast, 40.0)
        # L'image originale HR hors du masque est strictement intacte
        np.testing.assert_array_equal(
            np.asarray(result)[50:150, 50:150],
            np.asarray(image)[50:150, 50:150],
        )

    def test_hr_oom_fallback_does_not_repeat_global_edit(self):
        y, x = np.indices((600, 900))
        texture = np.where(((x // 3) + (y // 3)) % 2, 150, 30).astype(np.uint8)
        image = Image.fromarray(np.stack((texture,) * 3, axis=-1), "RGB")
        mask = Image.new("L", image.size, 255)
        calls = []

        def fake_pipeline(**kwargs):
            calls.append(kwargs)
            if len(calls) == 1:
                output = kwargs["img_rgb"].copy()
                output.paste((180, 160, 140), (100, 100, 350, 300))
                return output
            raise RuntimeError("CUDA out of memory")

        self.engine._call_pipeline_adaptively = fake_pipeline
        result = self.engine.edit_image(
            image=image,
            mask=mask,
            prompt="replace the woman with a panda",
            settings={
                "edit_mode": "global_then_hr_tiles",
                "max_edit_side": 768,
                "hq_tile_side": 640,
                "hq_fallback_to_current": True,
            },
        )
        self.assertEqual(result.size, image.size)
        self.assertTrue(self.engine.last_hq_stats["fallback"])
        self.assertEqual(self.engine.last_hq_stats["attempts"], [640, 512])
        self.assertEqual(
            sum("panda" in call["prompt"] for call in calls), 1
        )
        self.assertNotEqual(result.getpixel((200, 200)), image.getpixel((200, 200)))


if __name__ == "__main__":
    unittest.main()
