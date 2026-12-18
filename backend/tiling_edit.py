import gc
import tempfile
from contextlib import nullcontext

import numpy as np
import torch
from PIL import Image

from backend.editing import match_patch_color
from backend.low_vram.tiling_adapter import apply_vae_tiling, decide_vae_tiling


def run_full_resolution_edit(
    engine,
    full_rgb: Image.Image,
    mask_full_l: Image.Image,
    crop_boxes: list[tuple[int, int, int, int]],
    is_cropped: bool,
    prompt: str,
    steps: int,
    guidance_scale: float,
    seed: int | None,
    reference_count: int,
    tile_side: int,
    overlap_px: int,
    has_mask_pixels: bool,
    feather_px: int,
    color_fidelity: bool = False,
) -> tuple[Image.Image, list[str], dict]:
    del is_cropped
    final_img = full_rgb.copy()
    region_summaries = []
    all_tiles = []
    processed_tiles = 0
    peak_vram_mb = 0.0
    effective_reference_count = max(1, min(4, int(reference_count)))
    plans = []
    for crop_box in crop_boxes:
        x0, y0, x1, y1 = crop_box
        mask_bbox = (
            mask_full_l.crop(crop_box).point(
                lambda value: 255 if value >= 128 else 0
            ).getbbox()
            if has_mask_pixels
            else None
        )
        focus_box = (
            (
                x0 + mask_bbox[0],
                y0 + mask_bbox[1],
                x0 + mask_bbox[2],
                y0 + mask_bbox[3],
            )
            if mask_bbox is not None
            else None
        )
        grid = engine.build_full_resolution_tile_grid(
            crop_box, tile_side, overlap_px, focus_box=focus_box
        )
        active_tiles = engine.get_active_tiles(grid, mask_full_l, has_mask_pixels)
        plans.append((crop_box, grid, active_tiles))
    total_tiles = sum(len(active_tiles) for _, _, active_tiles in plans)
    engine.emit_tile_progress({
        "kind": "plan",
        "mode": "tiles",
        "image_size": [full_rgb.width, full_rgb.height],
        "tile_side": int(tile_side),
        "overlap_px": int(overlap_px),
        "total": total_tiles,
        "tiles": [
            {
                "index": index,
                "row": tile["row"],
                "col": tile["col"],
                "box": list(tile["box"]),
            }
            for index, tile in enumerate(
                tile for _, _, active_tiles in plans for tile in active_tiles
            )
        ],
    })

    for crop_box, grid, active_tiles in plans:
        engine._check_cancelled()
        x0, y0, x1, y1 = crop_box
        crop_w, crop_h = x1 - x0, y1 - y0
        source_crop = final_img.crop(crop_box).convert("RGB")
        mask_crop = mask_full_l.crop(crop_box)
        rows = max((tile["rows"] for tile in grid), default=1)
        cols = max((tile["cols"] for tile in grid), default=1)
        engine.emit_log(
            f"[HQ PLEINE RÉSOLUTION] Crop {crop_w}x{crop_h} -> grille "
            f"{cols}x{rows}, {len(active_tiles)} tuile(s) active(s) {tile_side}px max"
        )
        if not active_tiles:
            region_summaries.append(
                f"Crop {crop_w}x{crop_h}px @ ({x0},{y0}) -> aucune tuile masquée"
            )
            continue

        active_x0 = min(tile["box"][0] for tile in active_tiles) - x0
        active_y0 = min(tile["box"][1] for tile in active_tiles) - y0
        active_x1 = max(tile["box"][2] for tile in active_tiles) - x0
        active_y1 = max(tile["box"][3] for tile in active_tiles) - y0
        crop_start_index = processed_tiles
        active_positions = {(tile["row"], tile["col"]) for tile in active_tiles}
        tile_records = []

        with tempfile.TemporaryFile() as tile_cache:
            for tile in active_tiles:
                engine._check_cancelled()
                tx0, ty0, tx1, ty1 = tile["box"]
                native_w, native_h = tx1 - tx0, ty1 - ty0
                local_box = (tx0 - x0, ty0 - y0, tx1 - x0, ty1 - y0)
                work_img = final_img.crop(tile["box"]).convert("RGB")
                work_mask = mask_full_l.crop(tile["box"]).convert("L")
                gpu_w, gpu_h = engine._tile_gpu_dimensions(native_w, native_h, tile_side)
                img_in, mask_in = engine._pad_tile_for_gpu(
                    work_img, work_mask, gpu_w, gpu_h
                )
                manager = getattr(engine, "low_vram_manager", None)
                if manager is not None:
                    decision = decide_vae_tiling(
                        gpu_w,
                        gpu_h,
                        profile=manager.profile.index,
                        free_vram_mb=engine._query_vram_mb()[1],
                        previous=engine._last_vae_tiling_decision,
                    )
                    if decision.changed:
                        apply_vae_tiling(getattr(engine.pipe, "vae", None), decision)
                        engine.emit_log(
                            f"[LowVRAM VAE] Tiling "
                            f"{'activé' if decision.enabled else 'désactivé'} "
                            f": {decision.reason}."
                        )
                    engine._last_vae_tiling_decision = decision

                if hasattr(engine.pipe, "text_encoder_image_size"):
                    resolver = getattr(engine, "_resolve_text_encoder_image_size", None)
                    engine.pipe.text_encoder_image_size = (
                        resolver(max(gpu_w, gpu_h), upper_bound=tile_side)
                        if callable(resolver)
                        else min(tile_side, max(256, max(gpu_w, gpu_h)))
                    )

                generator = None
                tile_seed = None
                if seed is not None and str(seed).strip() != "":
                    tile_seed = int(seed) + processed_tiles
                    generator = torch.Generator(device="cpu").manual_seed(tile_seed)

                engine.emit_log(
                    f"[HQ TUILE {processed_tiles + 1}/{total_tiles or len(active_tiles)}] "
                    f"{gpu_w}x{gpu_h} @ ({tx0},{ty0}) native {native_w}x{native_h} | "
                    f"seed={tile_seed if tile_seed is not None else 'aléatoire'}"
                )
                phase_context = (
                    manager.phase("tile_step")
                    if manager is not None
                    else nullcontext()
                )
                with phase_context:
                    raw_out = engine._call_pipeline_adaptively(
                        prompt=prompt,
                        img_rgb=img_in,
                        mask_l=mask_in,
                        steps=steps,
                        guidance_scale=guidance_scale,
                        width=gpu_w,
                        height=gpu_h,
                        generator=generator,
                        reference_count=effective_reference_count,
                        prompt_context=(
                            f"HQ tuile {processed_tiles + 1}/"
                            f"{total_tiles or len(active_tiles)} "
                            f"@ ({tx0},{ty0})"
                        ),
                    )
                engine._check_cancelled()
                raw_out_rgb = raw_out if raw_out.mode == "RGB" else raw_out.convert("RGB")
                if raw_out_rgb.size != (gpu_w, gpu_h):
                    raw_out_rgb = raw_out_rgb.resize(
                        (gpu_w, gpu_h), Image.Resampling.LANCZOS
                    )
                completed_patch = raw_out_rgb.crop((0, 0, native_w, native_h))
                if has_mask_pixels and color_fidelity:
                    completed_patch = match_patch_color(
                        engine,
                        work_img,
                        completed_patch,
                        work_mask,
                        f"Tuile {processed_tiles + 1} @ ({tx0},{ty0})",
                    )
                patch_bytes = np.asarray(completed_patch, dtype=np.uint8).tobytes()
                tile_records.append({
                    "local_box": local_box,
                    "row": tile["row"],
                    "col": tile["col"],
                    "offset": tile_cache.tell(),
                })
                tile_cache.write(patch_bytes)
                processed_tiles += 1
                all_tiles.append({
                    "box": tile["box"],
                    "gpu_size": [gpu_w, gpu_h],
                    "seed": tile_seed,
                })
                engine.emit_tile_progress({
                    "kind": "tile",
                    "mode": "tiles",
                    "index": processed_tiles - 1,
                    "completed": processed_tiles,
                    "total": total_tiles,
                    "box": list(tile["box"]),
                    "image": completed_patch,
                })

                del (
                    patch_bytes,
                    completed_patch,
                    raw_out_rgb,
                    raw_out,
                    img_in,
                    mask_in,
                    work_img,
                    work_mask,
                )
                if processed_tiles % 4 == 0:
                    gc.collect()
                if (
                    processed_tiles % 4 == 0
                    and engine.device == "cuda"
                    and torch.cuda.is_available()
                ):
                    try:
                        peak_vram_mb = max(
                            peak_vram_mb,
                            torch.cuda.max_memory_allocated() / (1024 ** 2),
                        )
                        torch.cuda.empty_cache()
                        if hasattr(torch.cuda, "reset_peak_memory_stats"):
                            torch.cuda.reset_peak_memory_stats()
                    except Exception as exc:
                        engine.emit_log(
                            f"[HQ AVERTISSEMENT] Mesure/nettoyage CUDA ignoré : {exc}"
                        )

            # Fusion par bandes de 256 px afin de ne pas allouer un accumulateur float32 plein cadre.
            merged_crop = source_crop.copy()
            strip_height = 256
            active_w = active_x1 - active_x0
            for sy0 in range(active_y0, active_y1, strip_height):
                engine._check_cancelled()
                sy1 = min(active_y1, sy0 + strip_height)
                accumulator = np.zeros(
                    (sy1 - sy0, active_w, 3), dtype=np.float32
                )
                denominator = np.zeros(
                    (sy1 - sy0, active_w), dtype=np.float32
                )
                for record in tile_records:
                    lx0, ly0, lx1, ly1 = record["local_box"]
                    iy0, iy1 = max(sy0, ly0), min(sy1, ly1)
                    if iy0 >= iy1:
                        continue
                    native_w, native_h = lx1 - lx0, ly1 - ly0
                    row_bytes = native_w * 3
                    tile_cache.seek(
                        record["offset"] + (iy0 - ly0) * row_bytes
                    )
                    payload = tile_cache.read((iy1 - iy0) * row_bytes)
                    patch_rows = np.frombuffer(payload, dtype=np.uint8).reshape(
                        iy1 - iy0, native_w, 3
                    )
                    row, col = record["row"], record["col"]
                    active_neighbors = {
                        "left": (row, col - 1) in active_positions,
                        "right": (row, col + 1) in active_positions,
                        "top": (row - 1, col) in active_positions,
                        "bottom": (row + 1, col) in active_positions,
                    }
                    weight = engine.blend_weight_map(
                        native_w, native_h, overlap_px, active_neighbors
                    )[iy0 - ly0 : iy1 - ly0]
                    ax0, ax1 = lx0 - active_x0, lx1 - active_x0
                    accumulator[iy0 - sy0 : iy1 - sy0, ax0:ax1] += (
                        patch_rows.astype(np.float32) * weight[..., None]
                    )
                    denominator[iy0 - sy0 : iy1 - sy0, ax0:ax1] += weight
                base_strip = np.asarray(
                    merged_crop.crop((active_x0, sy0, active_x1, sy1)),
                    dtype=np.float32,
                ).copy()
                valid = denominator > 1e-6
                base_strip[valid] = (
                    accumulator[valid] / denominator[valid, None]
                ).clip(0, 255)
                merged_crop.paste(
                    Image.fromarray(
                        np.rint(base_strip).astype(np.uint8), mode="RGB"
                    ),
                    (active_x0, sy0),
                )
                del accumulator, denominator, base_strip

        if has_mask_pixels:
            final_img = engine._paste_back_seamlessly(
                full_rgb=final_img,
                edited_patch_rgb=merged_crop,
                crop_box=crop_box,
                mask_crop_l=mask_crop,
                feather_px=feather_px,
            )
        else:
            final_img.paste(merged_crop, (x0, y0))
        crop_processed = processed_tiles - crop_start_index
        region_summaries.append(
            f"Crop {crop_w}x{crop_h}px @ ({x0},{y0}) -> "
            f"{crop_processed} tuile(s) {tile_side}px"
        )
        del merged_crop, source_crop, mask_crop

    if processed_tiles == 0:
        raise ValueError("Aucune tuile active n'a pu être construite pour cette retouche.")
    engine._check_cancelled()
    if engine.device == "cuda" and torch.cuda.is_available():
        # Le pic n'est relevé que toutes les 4 tuiles dans la boucle : sans
        # cette mesure finale, une retouche de 1 à 3 tuiles n'aurait aucun pic.
        try:
            peak_vram_mb = max(
                peak_vram_mb, torch.cuda.max_memory_allocated() / (1024 ** 2)
            )
        except Exception as exc:
            engine.emit_log(f"[HQ AVERTISSEMENT] Pic VRAM non mesurable : {exc}")

    stats = {
        "enabled": True,
        "tile_side": int(tile_side),
        "overlap_px": int(overlap_px),
        "tile_batch_size": 1,
        "active_tiles": processed_tiles,
        "crops": len(crop_boxes),
        "peak_vram_mb": round(peak_vram_mb, 1) if peak_vram_mb else None,
        "fallback": False,
        "output_size": [full_rgb.width, full_rgb.height],
        "native_input_resampling": False,
        "padded_input_cropback": True,
        "reference_count": effective_reference_count,
        "tiles": all_tiles,
    }
    return final_img, region_summaries, stats
