import gc
import tempfile
from contextlib import nullcontext
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from PIL import Image, ImageFilter

from backend.change_mask import (
    ChangeMasks,
    compute_change_mask_proposals,
    compute_change_masks,
)
from backend.cropping import expand_mask_box
from backend.low_vram.resolution import aligned_resize_dimensions_by_side
from backend.low_vram.tiling_adapter import apply_vae_tiling, decide_vae_tiling


DETAIL_PROMPT = (
    "Refine only the masked area of this already-edited image. Preserve the current "
    "composition exactly and keep the visible result unchanged wherever possible. "
    "Blend the transition into the immediately adjacent area by matching its local "
    "color, tone, blur, perspective, and irregular photographic structure. Do not "
    "enhance sharpness, add grain, invent fine detail, or create any repeated pattern, "
    "checkerboard, texture tiling, speckle, line, graphic, text, or new object."
)
DETAIL_RADIUS = 8.0
DETAIL_RADIUS_MIN = 6.0
DETAIL_RADIUS_MAX = 20.0
MASK_PREVIEW_MAX_SIDE = 1600


@dataclass(frozen=True)
class GlobalEditResult:
    source_work: Image.Image
    edited_hr: Image.Image
    edited_work: Image.Image
    work_size: tuple[int, int]
    crop_box: tuple[int, int, int, int]
    scale_factor: float


def _phase(engine: Any, name: str):
    manager = getattr(engine, "low_vram_manager", None)
    return manager.phase(name) if manager is not None else nullcontext()


def _configure_vae(engine: Any, width: int, height: int) -> None:
    manager = getattr(engine, "low_vram_manager", None)
    if manager is None:
        return
    profile = getattr(manager.profile, "index", 0)
    decision = decide_vae_tiling(
        width,
        height,
        profile=profile,
        free_vram_mb=engine._query_vram_mb()[1],
        previous=engine._last_vae_tiling_decision,
    )
    if decision.changed:
        apply_vae_tiling(getattr(engine.pipe, "vae", None), decision)
        engine.emit_log(
            f"[VHR LowVRAM VAE] Tiling "
            f"{'activé' if decision.enabled else 'désactivé'}: "
            f"{decision.reason}."
        )
    engine._last_vae_tiling_decision = decision


def _compute_global_pass_crop_box(
    full_w: int,
    full_h: int,
    mask_full_l: Image.Image,
    has_mask_pixels: bool,
    padding: int = 64,
    feather_px: int = 12,
) -> tuple[int, int, int, int]:
    if not has_mask_pixels:
        return (0, 0, full_w, full_h)
    binary_mask = mask_full_l.point(lambda value: 255 if value >= 128 else 0)
    bbox = binary_mask.getbbox()
    if not bbox:
        return (0, 0, full_w, full_h)
    crop_box = expand_mask_box(bbox, full_w, full_h, padding, feather_px)
    crop_area = max(1, (crop_box[2] - crop_box[0]) * (crop_box[3] - crop_box[1]))
    if crop_area / max(1, full_w * full_h) > 0.92:
        return (0, 0, full_w, full_h)
    return crop_box


def _detail_radius_for_scale(scale_factor: float) -> float:
    return max(
        DETAIL_RADIUS_MIN,
        min(DETAIL_RADIUS_MAX, float(scale_factor) * 3.0),
    )


def _build_full_mask_preview(
    image: Image.Image, selection: Image.Image
) -> Image.Image:
    scale = min(
        1.0,
        MASK_PREVIEW_MAX_SIDE / float(max(image.width, image.height)),
    )
    preview_size = (
        max(1, int(round(image.width * scale))),
        max(1, int(round(image.height * scale))),
    )
    base = image.convert("RGB").resize(
        preview_size, Image.Resampling.LANCZOS
    )
    preview_selection = selection.resize(
        preview_size, Image.Resampling.NEAREST
    )
    return Image.composite(
        Image.new("RGB", preview_size, (244, 63, 94)),
        base,
        preview_selection,
    )


def run_global_edit_pass(
    engine: Any,
    *,
    full_rgb: Image.Image,
    mask_full_l: Image.Image,
    prompt: str,
    steps: int,
    guidance_scale: float,
    seed: int | None,
    reference_count: int,
    global_max_side: int,
    has_mask_pixels: bool = False,
) -> GlobalEditResult:
    engine._check_cancelled()
    crop_box = _compute_global_pass_crop_box(
        full_rgb.width,
        full_rgb.height,
        mask_full_l,
        has_mask_pixels,
    )
    cx0, cy0, cx1, cy1 = crop_box
    crop_w, crop_h = cx1 - cx0, cy1 - cy0
    is_full_frame = crop_box == (0, 0, full_rgb.width, full_rgb.height)
    source_crop = full_rgb if is_full_frame else full_rgb.crop(crop_box)
    mask_crop = mask_full_l if is_full_frame else mask_full_l.crop(crop_box)
    work_size = aligned_resize_dimensions_by_side(
        crop_w, crop_h, global_max_side
    )
    work_image = source_crop.resize(work_size, Image.Resampling.LANCZOS)
    work_mask = mask_crop.resize(work_size, Image.Resampling.NEAREST)
    global_stage_label = (
        "VHR 1/4 — passe globale basse résolution "
        f"({work_size[0]}×{work_size[1]} px)"
    )
    engine.emit_tile_progress({
        "kind": "stage",
        "mode": "global_then_hr_tiles",
        "stage": "global_start",
        "step": 1,
        "total_steps": 4,
        "percent": 5,
        "label": global_stage_label,
        "box": list(crop_box),
    })
    if is_full_frame:
        engine.emit_log(
            f"[VHR 1/4] Passe globale basse résolution {work_size[0]}x"
            f"{work_size[1]} px pour une décision unique."
        )
    else:
        engine.emit_log(
            f"[VHR 1/4] Passe unique sur la zone masquée {crop_w}x{crop_h} -> "
            f"{work_size[0]}x{work_size[1]} px, puis agrandissement à la "
            "résolution du masque."
        )
    _configure_vae(engine, *work_size)
    if hasattr(engine.pipe, "text_encoder_image_size"):
        resolver = getattr(engine, "_resolve_text_encoder_image_size", None)
        engine.pipe.text_encoder_image_size = (
            resolver(max(work_size), upper_bound=768)
            if callable(resolver)
            else min(768, max(256, max(work_size)))
        )
    generator = None
    if seed is not None and str(seed).strip() != "":
        generator = torch.Generator(device="cpu").manual_seed(int(seed))
    with _phase(engine, "global_edit_step"):
        edited_work = engine._call_pipeline_adaptively(
            prompt=prompt,
            img_rgb=work_image,
            mask_l=work_mask,
            steps=steps,
            guidance_scale=guidance_scale,
            width=work_size[0],
            height=work_size[1],
            generator=generator,
            reference_count=reference_count,
            prompt_context="VHR passe globale 1/4",
        )
    engine._check_cancelled()
    if edited_work.mode != "RGB":
        edited_work = edited_work.convert("RGB")
    if edited_work.size != work_size:
        edited_work = edited_work.resize(work_size, Image.Resampling.LANCZOS)
    edited_crop = edited_work.resize(
        (crop_w, crop_h), Image.Resampling.LANCZOS
    )
    if is_full_frame:
        edited_hr = edited_crop
    else:
        edited_hr = full_rgb.copy()
        edited_hr.paste(edited_crop, (cx0, cy0))
    engine.emit_tile_progress({
        "kind": "stage",
        "mode": "global_then_hr_tiles",
        "stage": "global_complete",
        "step": 1,
        "total_steps": 4,
        "percent": 25,
        "label": global_stage_label + " terminée",
        "box": list(crop_box),
        "image": edited_crop.copy(),
        "history_image": edited_work.copy(),
        "history_size": list(work_size),
    })
    scale_factor = max(
        crop_w / float(max(1, work_size[0])),
        crop_h / float(max(1, work_size[1])),
    )
    return GlobalEditResult(
        source_work=work_image,
        edited_hr=edited_hr,
        edited_work=edited_work,
        work_size=work_size,
        crop_box=crop_box,
        scale_factor=scale_factor,
    )


def _project_change_mask_to_full(
    masks: ChangeMasks,
    *,
    full_size: tuple[int, int],
    crop_box: tuple[int, int, int, int],
    work_size: tuple[int, int],
) -> ChangeMasks:
    x0, y0, x1, y1 = crop_box
    crop_size = (x1 - x0, y1 - y0)
    if work_size != (masks.raw.width, masks.raw.height):
        raise ValueError("Le masque VHR doit avoir les dimensions de la passe globale.")

    raw = Image.new("L", full_size, 0)
    selection = Image.new("L", full_size, 0)
    alpha = Image.new("L", full_size, 0)
    raw.paste(
        masks.raw.resize(crop_size, Image.Resampling.NEAREST),
        (x0, y0),
    )
    selection.paste(
        masks.selection.resize(crop_size, Image.Resampling.NEAREST),
        (x0, y0),
    )
    alpha.paste(
        masks.alpha.resize(crop_size, Image.Resampling.BILINEAR),
        (x0, y0),
    )

    total_pixels = max(1, full_size[0] * full_size[1])
    raw_pixels = int(np.count_nonzero(np.asarray(raw, dtype=np.uint8)))
    stats = dict(masks.stats)
    stats.update({
        "analysis_size": list(work_size),
        "global_size": list(work_size),
        "changed_pixels": raw_pixels,
        "raw_coverage": raw_pixels / float(total_pixels),
        "selection_bbox": selection.getbbox(),
        "alpha_bbox": alpha.getbbox(),
    })
    return ChangeMasks(selection=selection, alpha=alpha, raw=raw, stats=stats)


def _select_active_tiles(
    engine: Any,
    full_rgb: Image.Image,
    tile_side: int,
    overlap_px: int,
    selection_mask: Image.Image,
    minimum_coverage: float,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    grid = engine.build_full_resolution_tile_grid(
        (0, 0, full_rgb.width, full_rgb.height),
        tile_side,
        overlap_px,
        focus_box=selection_mask.getbbox(),
    )
    return grid, engine.get_active_tiles(
        grid,
        selection_mask,
        bool(selection_mask.getbbox()),
        minimum_coverage,
    )


def _merge_fine_details(
    anchor: Image.Image,
    generated: Image.Image,
    *,
    radius: float = DETAIL_RADIUS,
) -> Image.Image:
    anchor_rgb = anchor.convert("RGB")
    generated_rgb = generated.convert("RGB")
    if generated_rgb.size != anchor_rgb.size:
        raise ValueError(
            "La tuile de détails et son ancre doivent être de même taille."
        )
    blur_radius = max(1.0, float(radius))
    anchor_low = np.asarray(
        anchor_rgb.filter(ImageFilter.GaussianBlur(radius=blur_radius)),
        dtype=np.float32,
    )
    generated_low = np.asarray(
        generated_rgb.filter(ImageFilter.GaussianBlur(radius=blur_radius)),
        dtype=np.float32,
    )
    detail = np.asarray(generated_rgb, dtype=np.float32) - generated_low
    merged = anchor_low + detail
    return Image.fromarray(
        np.rint(np.clip(merged, 0.0, 255.0)).astype(np.uint8),
        mode="RGB",
    )


def run_selective_hr_tiles(
    engine: Any,
    *,
    full_rgb: Image.Image,
    guidance_hr: Image.Image,
    masks: ChangeMasks,
    steps: int,
    guidance_scale: float,
    seed: int | None,
    reference_count: int,
    tile_side: int,
    overlap_px: int,
    tile_min_coverage: float,
    detail_radius: float = DETAIL_RADIUS,
) -> tuple[Image.Image, list[str], dict[str, Any]]:
    grid, active_tiles = _select_active_tiles(
        engine,
        full_rgb,
        tile_side,
        overlap_px,
        masks.selection,
        tile_min_coverage,
    )
    if not active_tiles:
        return full_rgb.copy(), [], {
            "active_tiles": 0,
            "grid_tiles": len(grid),
            "tiles": [],
        }

    engine.emit_log(
        f"[VHR 3/4] {len(active_tiles)}/{len(grid)} tuiles HR actives, "
        f"côté={tile_side}px, couverture minimale="
        f"{float(tile_min_coverage):.3f}."
    )
    engine.emit_tile_progress({
        "kind": "plan",
        "mode": "global_then_hr_tiles",
        "image_size": [full_rgb.width, full_rgb.height],
        "tile_side": int(tile_side),
        "overlap_px": int(overlap_px),
        "total": len(active_tiles),
        "tiles": [
            {
                "index": index,
                "row": tile["row"],
                "col": tile["col"],
                "box": list(tile["box"]),
            }
            for index, tile in enumerate(active_tiles)
        ],
    })
    rendered = full_rgb.copy()
    tile_records: list[dict[str, Any]] = []
    tiles_stats = []
    active_positions = {(tile["row"], tile["col"]) for tile in active_tiles}

    with tempfile.TemporaryFile() as tile_cache:
        for tile_index, tile in enumerate(active_tiles):
            engine._check_cancelled()
            tx0, ty0, tx1, ty1 = tile["box"]
            native_w, native_h = tx1 - tx0, ty1 - ty0
            work_image = guidance_hr.crop(tile["box"]).convert("RGB")
            work_mask = masks.selection.crop(tile["box"]).convert("L")
            gpu_w, gpu_h = engine._tile_gpu_dimensions(
                native_w, native_h, tile_side
            )
            image_in, mask_in = engine._pad_tile_for_gpu(
                work_image, work_mask, gpu_w, gpu_h
            )
            _configure_vae(engine, gpu_w, gpu_h)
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
                tile_seed = int(seed) + tile_index + 1
                generator = torch.Generator(device="cpu").manual_seed(tile_seed)
            engine.emit_log(
                f"[VHR TUILE {tile_index + 1}/{len(active_tiles)}] "
                f"{native_w}x{native_h} @ ({tx0},{ty0}) -> {gpu_w}x{gpu_h}px"
            )
            with _phase(engine, "tile_step"):
                raw_out = engine._call_pipeline_adaptively(
                    prompt=DETAIL_PROMPT,
                    img_rgb=image_in,
                    mask_l=mask_in,
                    steps=steps,
                    guidance_scale=guidance_scale,
                    width=gpu_w,
                    height=gpu_h,
                    generator=generator,
                    reference_count=max(1, min(4, int(reference_count))),
                    prompt_context=(
                        f"VHR tuile HR {tile_index + 1}/"
                        f"{len(active_tiles)} @ ({tx0},{ty0})"
                    ),
                )
            engine._check_cancelled()
            if raw_out.size != (gpu_w, gpu_h):
                raw_out = raw_out.resize(
                    (gpu_w, gpu_h), Image.Resampling.LANCZOS
                )
            patch = _merge_fine_details(
                work_image,
                raw_out.convert("RGB").crop((0, 0, native_w, native_h)),
                radius=detail_radius,
            )
            progress_patch = Image.composite(
                patch,
                full_rgb.crop(tile["box"]).convert("RGB"),
                masks.alpha.crop(tile["box"]),
            )
            patch_bytes = np.asarray(patch, dtype=np.uint8).tobytes()
            record = {
                "box": tile["box"],
                "row": tile["row"],
                "col": tile["col"],
                "offset": tile_cache.tell(),
                "byte_length": len(patch_bytes),
            }
            tile_cache.write(patch_bytes)
            tile_records.append(record)
            tiles_stats.append(
                {
                    "box": list(tile["box"]),
                    "gpu_size": [gpu_w, gpu_h],
                    "seed": tile_seed,
                }
            )
            engine.emit_tile_progress({
                "kind": "tile",
                "mode": "global_then_hr_tiles",
                "index": tile_index,
                "completed": tile_index + 1,
                "total": len(active_tiles),
                "box": list(tile["box"]),
                "image": progress_patch,
            })
            del (
                raw_out,
                patch,
                progress_patch,
                image_in,
                mask_in,
                work_image,
                work_mask,
                patch_bytes,
            )
            if (tile_index + 1) % 4 == 0:
                gc.collect()
                if engine.device == "cuda" and torch.cuda.is_available():
                    torch.cuda.empty_cache()

        engine.emit_log(
            "[VHR 4/4] Fusion HR progressive en bandes, sans accumulateur plein cadre."
        )
        engine.emit_tile_progress({
            "kind": "stage",
            "mode": "global_then_hr_tiles",
            "stage": "composite",
            "step": 4,
            "total_steps": 4,
            "percent": 95,
            "label": "VHR 4/4 — fusion HR progressive en bandes",
        })
        strip_height = 256
        with _phase(engine, "hr_composite"):
            for y0 in range(0, full_rgb.height, strip_height):
                engine._check_cancelled()
                y1 = min(full_rgb.height, y0 + strip_height)
                accumulator = np.zeros(
                    (y1 - y0, full_rgb.width, 3), dtype=np.float32
                )
                denominator = np.zeros(
                    (y1 - y0, full_rgb.width), dtype=np.float32
                )
                for record in tile_records:
                    tx0, ty0, tx1, ty1 = record["box"]
                    iy0, iy1 = max(y0, ty0), min(y1, ty1)
                    if iy0 >= iy1:
                        continue
                    native_w, native_h = tx1 - tx0, ty1 - ty0
                    row_bytes = native_w * 3
                    tile_cache.seek(
                        record["offset"] + (iy0 - ty0) * row_bytes
                    )
                    payload = tile_cache.read((iy1 - iy0) * row_bytes)
                    patch_rows = np.frombuffer(payload, dtype=np.uint8).reshape(
                        iy1 - iy0, native_w, 3
                    )
                    active_neighbors = {
                        "left": (record["row"], record["col"] - 1)
                        in active_positions,
                        "right": (record["row"], record["col"] + 1)
                        in active_positions,
                        "top": (record["row"] - 1, record["col"])
                        in active_positions,
                        "bottom": (record["row"] + 1, record["col"])
                        in active_positions,
                    }
                    weight = engine.blend_weight_map(
                        native_w, native_h, overlap_px, active_neighbors
                    )[iy0 - ty0 : iy1 - ty0]
                    accumulator[iy0 - y0 : iy1 - y0, tx0:tx1] += (
                        patch_rows.astype(np.float32) * weight[..., None]
                    )
                    denominator[iy0 - y0 : iy1 - y0, tx0:tx1] += weight
                base_strip = full_rgb.crop(
                    (0, y0, full_rgb.width, y1)
                ).convert("RGB")
                base_array = np.asarray(base_strip, dtype=np.float32)
                valid = denominator > 1e-6
                base_array[valid] = (
                    accumulator[valid] / denominator[valid, None]
                ).clip(0, 255)
                blended_strip = Image.fromarray(
                    np.rint(base_array).astype(np.uint8), mode="RGB"
                )
                rendered.paste(
                    Image.composite(
                        blended_strip,
                        base_strip,
                        masks.alpha.crop((0, y0, full_rgb.width, y1)),
                    ),
                    (0, y0),
                )
                del accumulator, denominator
        final = rendered
    regions = [
        f"Tuiles VHR {tile_side}px @ sélection {tile['box'][0]},{tile['box'][1]}"
        for tile in active_tiles
    ]
    return final, regions, {
        "active_tiles": len(active_tiles),
        "grid_tiles": len(grid),
        "tiles": tiles_stats,
    }


def run_global_then_hr_edit(
    engine: Any,
    *,
    full_rgb: Image.Image,
    mask_full_l: Image.Image,
    prompt: str,
    steps: int,
    guidance_scale: float,
    seed: int | None,
    reference_count: int,
    tile_sides: list[int],
    overlap_px: int,
    global_max_side: int,
    diff_threshold: float,
    dilation_px: int,
    mask_feather_px: int,
    tile_min_coverage: float,
    has_mask_pixels: bool,
    fallback_to_current: bool,
) -> tuple[Image.Image, list[str], dict[str, Any]]:
    global_result = run_global_edit_pass(
        engine,
        full_rgb=full_rgb,
        mask_full_l=mask_full_l,
        prompt=prompt,
        steps=steps,
        guidance_scale=guidance_scale,
        seed=seed,
        reference_count=reference_count,
        global_max_side=global_max_side,
        has_mask_pixels=has_mask_pixels,
    )
    engine.emit_log(
        "[VHR 2/4] Calcul du masque de différence robuste"
        + (" limité au masque peint." if has_mask_pixels else " sur l'image entière.")
    )
    cx0, cy0, cx1, cy1 = global_result.crop_box
    crop_size = (cx1 - cx0, cy1 - cy0)
    work_w, work_h = global_result.work_size
    work_limit = (
        mask_full_l.crop(global_result.crop_box).resize(
            global_result.work_size, Image.Resampling.NEAREST
        )
        if has_mask_pixels
        else None
    )
    scale = min(
        crop_size[0] / float(max(1, work_w)),
        crop_size[1] / float(max(1, work_h)),
    )
    work_scale = max(scale, 1.0)
    with _phase(engine, "change_mask"):
        work_proposals = compute_change_mask_proposals(
            global_result.source_work,
            global_result.edited_work,
            diff_threshold=diff_threshold,
            dilation_px=max(0, int(round(dilation_px / work_scale))),
            feather_px=max(0, int(round(mask_feather_px / work_scale))),
            selection_limit=work_limit,
        )
        projected_proposals = [
            (
                proposal,
                _project_change_mask_to_full(
                    proposal.masks,
                    full_size=full_rgb.size,
                    crop_box=global_result.crop_box,
                    work_size=global_result.work_size,
                ),
            )
            for proposal in work_proposals
        ]
    engine.last_vhr_global_image = global_result.edited_work.copy()
    proposal_events = []
    for index, (proposal, projected_masks) in enumerate(projected_proposals):
        preview_bbox = (0, 0, full_rgb.width, full_rgb.height)
        preview = _build_full_mask_preview(
            global_result.edited_hr, projected_masks.selection
        )
        proposal_events.append({
            "index": index,
            "id": proposal.id,
            "label": proposal.label,
            "box": list(preview_bbox),
            "coverage": projected_masks.stats["raw_coverage"],
            "image": preview,
        })
    selected_proposal = engine.request_vhr_mask_selection(proposal_events)
    masks = projected_proposals[selected_proposal][1]
    mask_bbox = masks.selection.getbbox()
    if mask_bbox:
        mx0, my0, mx1, my1 = mask_bbox
        mask_preview = _build_full_mask_preview(
            global_result.edited_hr, masks.selection
        )
        mask_event = {
            "kind": "stage",
            "mode": "global_then_hr_tiles",
            "stage": "change_mask",
            "step": 2,
            "total_steps": 4,
            "percent": 50,
            "label": (
                "VHR 2/4 — masque de différences calculé "
                f"({mx1 - mx0}×{my1 - my0} px)"
            ),
            "box": [0, 0, full_rgb.width, full_rgb.height],
            "image": mask_preview,
        }
    else:
        mask_event = {
            "kind": "stage",
            "mode": "global_then_hr_tiles",
            "stage": "change_mask_empty",
            "step": 2,
            "total_steps": 4,
            "percent": 50,
            "label": "VHR 2/4 — aucun changement fiable détecté",
        }
    engine.emit_tile_progress(mask_event)
    if masks.raw.getbbox() is None:
        engine.emit_log(
            "[VHR MASQUE VIDE] Aucun changement fiable détecté ; "
            "image HR originale conservée."
        )
        return full_rgb.copy(), ["Masque VHR vide"], {
            "enabled": True,
            "mode": "global_then_hr_tiles",
            "global_size": list(global_result.work_size),
            "global_crop_box": list(global_result.crop_box),
            "global_scale_factor": round(global_result.scale_factor, 2),
            "active_tiles": 0,
            "change_mask": masks.stats,
            "empty_mask": True,
            "tiles": [],
            "attempts": [],
        }

    # Combine la zone retouchée agrandie avec l'image originale HR nette autour
    # afin que chaque tuile HR voie le niveau de détail réel de l'original.
    global_work_size = list(global_result.work_size)
    global_crop_box = list(global_result.crop_box)
    global_scale_factor = global_result.scale_factor
    guidance_hr = Image.composite(global_result.edited_hr, full_rgb, masks.alpha)
    del global_result
    detail_radius = _detail_radius_for_scale(global_scale_factor)
    attempts = []
    last_oom = None
    for tile_side in tile_sides:
        attempts.append(tile_side)
        try:
            final, regions, tile_stats = run_selective_hr_tiles(
                engine,
                full_rgb=full_rgb,
                guidance_hr=guidance_hr,
                masks=masks,
                steps=steps,
                guidance_scale=guidance_scale,
                seed=seed,
                reference_count=reference_count,
                tile_side=tile_side,
                overlap_px=overlap_px,
                tile_min_coverage=tile_min_coverage,
                detail_radius=detail_radius,
            )
            engine.emit_tile_progress({
                "kind": "stage",
                "mode": "global_then_hr_tiles",
                "stage": "complete",
                "step": 4,
                "total_steps": 4,
                "percent": 100,
                "label": "VHR 4/4 — fusion HR terminée",
            })
            final.info = dict(full_rgb.info)
            return final, regions, {
                "enabled": True,
                "mode": "global_then_hr_tiles",
                "global_size": global_work_size,
                "global_crop_box": global_crop_box,
                "global_scale_factor": round(global_scale_factor, 2),
                "detail_radius": round(detail_radius, 2),
                "tile_side": tile_side,
                "overlap_px": overlap_px,
                "attempts": attempts,
                "change_mask": masks.stats,
                **tile_stats,
                "fallback": False,
            }
        except Exception as exc:
            if not engine._is_cuda_oom(exc):
                raise
            last_oom = exc
            manager = getattr(engine, "low_vram_manager", None)
            if manager is not None:
                manager.downgrade_after_oom(exc)
            gc.collect()
            if engine.device == "cuda" and torch.cuda.is_available():
                torch.cuda.empty_cache()
            engine.emit_log(f"[VHR OOM] Tuile {tile_side}px : {exc}")
    if last_oom is not None:
        if fallback_to_current:
            engine.emit_log(
                "[VHR FALLBACK] Tuiles HR épuisées ; conservation de la "
                "décision globale sans relancer la retouche."
            )
            return guidance_hr, ["Passe globale VHR sans raffinement HR"], {
                "enabled": True,
                "mode": "global_then_hr_tiles",
                "global_size": global_work_size,
                "active_tiles": 0,
                "attempts": attempts,
                "change_mask": masks.stats,
                "tiles": [],
                "fallback": True,
            }
        raise last_oom
    raise RuntimeError("Aucune taille de tuile VHR n'a été essayée.")
