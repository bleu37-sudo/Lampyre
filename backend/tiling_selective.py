import gc
import tempfile
from contextlib import nullcontext
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

import numpy as np
import torch
from PIL import Image, ImageFilter

from backend.change_mask import (
    CHANGE_WEIGHT_HIGH,
    ChangeMasks,
    _dilate_binary,
    _label_components,
    change_weight_map,
    coarse_diff_radius,
    compute_change_mask_proposals,
    gaussian_blur_array,
    match_low_frequency_tone,
    normalized_fill,
    recommended_proposal_index,
    reconcile_false_seams,
)
from backend.colorimetry import match_global_color
from backend.cropping import expand_mask_box
from backend.editing import _cheapest_tile_side
from backend.low_vram.resolution import aligned_resize_dimensions_by_side
from backend.low_vram.tiling_adapter import apply_vae_tiling, decide_vae_tiling
from backend.texture_restore import requests_smoothing, restore_native_texture


# Les tuiles HR reçoivent l'image déjà retouchée SANS masque natif : un masque
# grise la zone et force FIBO à l'inventer de nouveau (personnes, textes,
# objets fantômes). La tuile ne doit que restituer la netteté photographique.
DETAIL_PROMPT = (
    "Keep this photograph exactly as it is: same composition, objects, "
    "colors, lighting and depth of field. Only restore the natural "
    "photographic sharpness of the parts that are already in focus. Do not "
    "add, remove, move or redraw anything, and do not add any text, letters, "
    "logo, pattern or person."
)
DETAIL_RADIUS = 8.0
DETAIL_RADIUS_MIN = 6.0
DETAIL_RADIUS_MAX = 20.0
MASK_PREVIEW_MAX_SIDE = 1600
# Zone nette ou floue, calibrée automatiquement sur chaque image : dans une
# zone floue (bokeh, brouillard, fond), la bande de détails perdue par la passe
# globale ne contient que du bruit, dont le rapport à la bande la plus fine est
# une signature propre à l'image (mesurée sur l'image elle-même). Une zone est
# nette lorsque cette bande dépasse nettement ce que le bruit seul y produit et
# que le détail manquant est visible. En zone floue, agrandissement + grain.
SHARP_NOISE_MARGIN = 1.3
SHARP_SIGNAL_MIN = 0.6
NOISE_RATIO_MIN = 0.1
NOISE_RATIO_MAX = 0.45
NOISE_RATIO_PERCENTILE = 10.0
NOISE_GRID = (16, 12)
NOISE_BLOCK_PX = 96
NOISE_MIN_FINE = 0.2
# Au-delà, la bande fine n'est plus du bruit de capteur mais de la structure
# (texture très fine) : la normalisation par le bruit est plafonnée.
NOISE_MAX_FINE = 6.0
NOISE_MIN_BLOCKS = 8
DETAIL_GAIN_MARGIN = 1.25
# Fusion des tuiles : le détail FIBO ne prend la main que s'il dépasse celui
# de l'ancre (pleinement à ×1,5), mesuré sur un voisinage de σ = 3 px.
MERGE_LEVEL_SIGMA = 3.0
MERGE_TAKEOVER_RATIO = 1.5
MERGE_FINE_SIGMA = 1.5
GRAIN_SIGMA = 0.6
GRAIN_BLOCK_ROWS = 256
RING_PX = 64
MIN_RING_PIXELS = 2048
# Passe locale : utile seulement si elle gagne au moins ×1,8 en résolution.
LOCAL_PASS_MIN_GAIN = 1.8
LOCAL_PASS_PAD_RATIO = 0.35
LOCAL_PASS_MIN_PAD = 96
LOCAL_PASS_CHANGE_LEVEL = 40.0
LOCAL_PASS_MAX_REAPPEAR = 0.35
LOCAL_PASS_MAX_MEDIAN_GAP = 18.0
LOCAL_PASS_BLEND_PX = 6
# Grande zone nette : passe locale en tuiles natives qui se recouvrent.
LOCAL_TILE_OVERLAP = 128
LOCAL_TILE_MIN_COVERAGE = 0.01
# Carte « inchangé » : seuil calibré sur la fidélité de la passe globale hors
# sélection (p90 de l'écart), plafonné pour qu'un retrait discret ne soit
# jamais pris pour de l'inchangé (le détail natif ferait réapparaître l'objet).
UNCHANGED_PERCENTILE = 90.0
UNCHANGED_CAP_RATIO = 0.25
UNCHANGED_MIN_LEVEL = 1.0
UNCHANGED_MIN_SAMPLES = 2000
UNCHANGED_MIN_SHARE = 0.05
# Effacement d'une structure de l'original (fil, mèche, poussière) : trop
# discret pour l'écart brut, il se lit comme une régression locale de la
# différence sur la structure d'origine (≈ −1 si effacée, ≈ 0 si intacte ou
# bruit), mesurée par rapport à l'adoucissement propre de la passe hors
# sélection.
ERASED_STRUCTURE_SIGMA = 1.5
ERASED_WINDOW_SIGMA = 2.0
ERASED_LEVEL = 0.5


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


def _with_edited_work(
    result: GlobalEditResult,
    full_rgb: Image.Image,
    edited_work: Image.Image,
) -> GlobalEditResult:
    cx0, cy0, cx1, cy1 = result.crop_box
    edited_crop = edited_work.resize(
        (cx1 - cx0, cy1 - cy0), Image.Resampling.LANCZOS
    )
    if result.crop_box == (0, 0, full_rgb.width, full_rgb.height):
        edited_hr = edited_crop
    else:
        edited_hr = full_rgb.copy()
        edited_hr.paste(edited_crop, (cx0, cy0))
    return GlobalEditResult(
        source_work=result.source_work,
        edited_hr=edited_hr,
        edited_work=edited_work,
        work_size=result.work_size,
        crop_box=result.crop_box,
        scale_factor=result.scale_factor,
    )


def _weight_alpha_by_change(
    masks: ChangeMasks,
    weight_work: np.ndarray,
    *,
    full_size: tuple[int, int],
    crop_box: tuple[int, int, int, int],
) -> ChangeMasks:
    x0, y0, x1, y1 = crop_box
    weight_crop = Image.fromarray(
        np.rint(np.clip(weight_work, 0.0, 1.0) * 255.0).astype(np.uint8), mode="L"
    ).resize((x1 - x0, y1 - y0), Image.Resampling.BILINEAR)
    weight_full = Image.new("L", full_size, 255)
    weight_full.paste(weight_crop, (x0, y0))
    alpha = Image.fromarray(
        np.rint(
            np.asarray(masks.alpha, dtype=np.float32)
            * np.asarray(weight_full, dtype=np.float32)
            / 255.0
        ).astype(np.uint8),
        mode="L",
    )
    stats = dict(masks.stats)
    stats["alpha_weighted_by_change"] = True
    return ChangeMasks(
        selection=masks.selection, alpha=alpha, raw=masks.raw, stats=stats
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
    gain: np.ndarray | None = None,
) -> Image.Image:
    """Basses fréquences de l'ancre + le plus riche des deux détails.

    Le détail plafonné de la sortie FIBO ne remplace celui de l'ancre que là
    où il est plus fort : une ancre déjà nette (passe globale peu agrandie,
    contenu nouveau aux contours francs) n'est jamais adoucie par la tuile.
    """
    anchor_rgb = anchor.convert("RGB")
    generated_rgb = generated.convert("RGB")
    if generated_rgb.size != anchor_rgb.size:
        raise ValueError(
            "La tuile de détails et son ancre doivent être de même taille."
        )
    blur_radius = max(1.0, float(radius))
    anchor_array = np.asarray(anchor_rgb, dtype=np.float32)
    anchor_low = np.asarray(
        anchor_rgb.filter(ImageFilter.GaussianBlur(radius=blur_radius)),
        dtype=np.float32,
    )
    generated_low = np.asarray(
        generated_rgb.filter(ImageFilter.GaussianBlur(radius=blur_radius)),
        dtype=np.float32,
    )
    detail = np.asarray(generated_rgb, dtype=np.float32) - generated_low
    if gain is not None:
        detail *= np.clip(gain, 0.0, 1.0)[..., None]
    anchor_detail = anchor_array - anchor_low
    merged = anchor_low.copy()
    # Choix par bande de fréquences : l'ancre garde ses contours francs, la
    # sortie FIBO apporte le grain fin là où l'ancre (agrandie) n'en a pas.
    fine = min(MERGE_FINE_SIGMA, blur_radius)
    for anchor_band, generated_band in (
        (
            anchor_detail - gaussian_blur_array(anchor_detail, fine),
            detail - gaussian_blur_array(detail, fine),
        ),
        (
            gaussian_blur_array(anchor_detail, fine),
            gaussian_blur_array(detail, fine),
        ),
    ):
        anchor_level = _local_rms(_luma(anchor_band), MERGE_LEVEL_SIGMA)
        generated_level = _local_rms(_luma(generated_band), MERGE_LEVEL_SIGMA)
        # Part du détail généré : 0 tant que l'ancre est au moins aussi
        # riche, 1 dès que la sortie FIBO apporte nettement plus.
        ratio = generated_level / np.maximum(anchor_level, 1e-3)
        use_generated = np.clip(
            (ratio - 1.0) / (MERGE_TAKEOVER_RATIO - 1.0), 0.0, 1.0
        )[..., None]
        merged += (1.0 - use_generated) * anchor_band + use_generated * generated_band
    return Image.fromarray(
        np.rint(np.clip(merged, 0.0, 255.0)).astype(np.uint8),
        mode="RGB",
    )


def _luma(array: np.ndarray) -> np.ndarray:
    return (
        array[..., 0] * 0.299 + array[..., 1] * 0.587 + array[..., 2] * 0.114
    ).astype(np.float32)


def _local_rms(values: np.ndarray, sigma: float = 8.0) -> np.ndarray:
    return np.sqrt(np.maximum(gaussian_blur_array(values * values, sigma), 0.0))


def _fill_from_ring(
    values: np.ndarray, ring: np.ndarray, sigma: float
) -> np.ndarray:
    """Interpolation depuis l'anneau, calculée à 1/4 de résolution (lisse)."""
    factor = 4
    height, width = values.shape
    small_h = max(1, (height + factor - 1) // factor)
    small_w = max(1, (width + factor - 1) // factor)
    pad_h, pad_w = small_h * factor - height, small_w * factor - width
    padded_values = np.pad(values * ring, ((0, pad_h), (0, pad_w)))
    padded_ring = np.pad(ring.astype(np.float32), ((0, pad_h), (0, pad_w)))
    ring_small = padded_ring.reshape(small_h, factor, small_w, factor).mean(
        axis=(1, 3)
    )
    values_small = padded_values.reshape(
        small_h, factor, small_w, factor
    ).sum(axis=(1, 3)) / np.maximum(ring_small * factor * factor, 1e-6)
    filled_small = normalized_fill(
        values_small, ring_small, max(1.0, sigma / factor)
    )
    return np.asarray(
        Image.fromarray(filled_small.astype(np.float32), mode="F").resize(
            (width, height), Image.Resampling.BILINEAR
        ),
        dtype=np.float32,
    )


@dataclass(frozen=True)
class TileAnalysis:
    sharp_detail: float
    needs_generation: bool
    grain_std: tuple[float, float, float]
    grain_shared: float
    detail_target: np.ndarray
    sharp_ratio: float = 0.0


def _lost_and_fine_bands(
    luma: np.ndarray, scale_factor: float
) -> tuple[np.ndarray, np.ndarray]:
    """Bande perdue par l'agrandissement de la passe globale, et bande fine."""
    fine = gaussian_blur_array(luma, 1.0)
    lost = fine - gaussian_blur_array(luma, max(2.0, 0.5 * float(scale_factor)))
    return lost, luma - fine


def estimate_noise_signature(
    full_rgb: Image.Image, scale_factor: float
) -> float:
    """Signature spectrale du bruit de l'image (bande perdue / bande fine).

    Mesurée sur une grille de blocs répartis sur toute l'image : les blocs les
    moins structurés (flou, aplats bruités) ne contiennent que du bruit et
    donnent le rapport propre à cet appareil / cette compression. Les blocs
    écrêtés ou sans bruit sont ignorés ; sans référence fiable, la valeur
    haute (prudente : moins de zones jugées nettes) est retenue.
    """
    width, height = full_rgb.size
    columns, rows = NOISE_GRID
    half = NOISE_BLOCK_PX // 2
    pad = max(8, int(np.ceil(1.5 * max(2.0, 0.5 * float(scale_factor)))))
    ratios = []
    for row in range(rows):
        for column in range(columns):
            cx = int((column + 0.5) * width / columns)
            cy = int((row + 0.5) * height / rows)
            x0, y0 = max(0, cx - half - pad), max(0, cy - half - pad)
            x1, y1 = min(width, cx + half + pad), min(height, cy + half + pad)
            if x1 - x0 <= 2 * pad or y1 - y0 <= 2 * pad:
                continue
            luma = _luma(np.asarray(
                full_rgb.crop((x0, y0, x1, y1)).convert("RGB"), dtype=np.float32
            ))
            core = (slice(pad, -pad), slice(pad, -pad))
            mean_level = float(luma[core].mean())
            if mean_level < 6.0 or mean_level > 249.0:
                continue
            lost, fine = _lost_and_fine_bands(luma, scale_factor)
            fine_rms = float(np.sqrt(np.mean(fine[core] ** 2)))
            if fine_rms < NOISE_MIN_FINE or fine_rms > NOISE_MAX_FINE:
                continue
            ratios.append(float(np.sqrt(np.mean(lost[core] ** 2))) / fine_rms)
    if len(ratios) < NOISE_MIN_BLOCKS:
        return NOISE_RATIO_MAX
    return float(np.clip(
        np.percentile(ratios, NOISE_RATIO_PERCENTILE),
        NOISE_RATIO_MIN,
        NOISE_RATIO_MAX,
    ))


def _analyze_tile(
    full_rgb: Image.Image,
    selection: Image.Image,
    box: tuple[int, int, int, int],
    *,
    scale_factor: float,
    detail_radius: float,
    noise_ratio: float = NOISE_RATIO_MAX,
) -> TileAnalysis:
    """Mesure, autour de la zone retouchée, la netteté et le grain d'origine.

    - ``sharp_detail`` : amplitude (niveaux 8 bits) des détails que la passe
      globale ne peut pas restituer, bruit déduit ;
    - ``sharp_ratio`` : énergie de cette bande rapportée à celle que le bruit
      seul y produirait (``noise_ratio`` : signature du bruit de l'image) ;
    - ``grain_std``/``grain_shared`` : bruit photographique à reproduire ;
    - ``detail_target`` : niveau de détail local autorisé, interpolé depuis le
      voisinage intact (une zone floue reste floue).
    """
    x0, y0, x1, y1 = box
    width, height = full_rgb.size
    pad = RING_PX * 2
    ex0, ey0 = max(0, x0 - pad), max(0, y0 - pad)
    ex1, ey1 = min(width, x1 + pad), min(height, y1 + pad)
    original = np.asarray(
        full_rgb.crop((ex0, ey0, ex1, ey1)).convert("RGB"), dtype=np.float32
    )
    selected = np.asarray(
        selection.crop((ex0, ey0, ex1, ey1)), dtype=np.uint8
    ) > 127
    ring = _dilate_binary(selected, RING_PX) & ~selected
    if int(ring.sum()) < MIN_RING_PIXELS:
        ring = ~selected
    if int(ring.sum()) < MIN_RING_PIXELS:
        ring = np.ones_like(selected)

    luma = _luma(original)
    lost_band, fine_band = _lost_and_fine_bands(luma, scale_factor)
    lost_level = _fill_from_ring(_local_rms(lost_band), ring, 32.0)
    noise_level = float(noise_ratio) * np.minimum(
        _fill_from_ring(_local_rms(fine_band), ring, 32.0), NOISE_MAX_FINE
    )
    del lost_band, fine_band
    detail_band = luma - gaussian_blur_array(luma, max(1.0, detail_radius))
    original_level = _local_rms(detail_band)
    # Plafond : jamais plus net que l'original à cet endroit ou autour.
    # Une zone floue reste floue ; un contour net (sujet, objet retiré au
    # premier plan) retrouve sa netteté au lieu d'un agrandissement mou.
    detail_target = np.maximum(
        _fill_from_ring(original_level, ring, 32.0),
        gaussian_blur_array(original_level, 16.0),
    )

    inner = selected[y0 - ey0:y1 - ey0, x0 - ex0:x1 - ex0]
    tile_lost = lost_level[y0 - ey0:y1 - ey0, x0 - ex0:x1 - ex0][inner]
    tile_noise = noise_level[y0 - ey0:y1 - ey0, x0 - ex0:x1 - ex0][inner]
    if inner.any():
        signal = np.sqrt(np.maximum(tile_lost ** 2 - tile_noise ** 2, 0.0))
        sharp_detail = float(np.percentile(signal, 90))
        sharp_ratio = float(np.percentile(
            tile_lost / np.maximum(tile_noise, 0.1), 90
        ))
    else:
        sharp_detail, sharp_ratio = 0.0, 0.0

    residual = original - gaussian_blur_array(original, 1.0)
    sample = residual[ring]
    sample = sample[np.all(np.abs(sample) < 12.0, axis=1)]
    if sample.shape[0] >= 64 and float(sample.std(axis=0).min()) > 1e-3:
        grain_std = tuple(float(value) for value in sample.std(axis=0))
        correlation = np.corrcoef(sample.T)
        shared = float(np.nan_to_num(np.clip(
            (correlation[0, 1] + correlation[0, 2] + correlation[1, 2]) / 3.0,
            0.0,
            1.0,
        ), nan=1.0))
    else:
        grain_std, shared = (0.0, 0.0, 0.0), 1.0
    return TileAnalysis(
        sharp_detail=sharp_detail,
        needs_generation=(
            sharp_ratio >= SHARP_NOISE_MARGIN
            and sharp_detail >= SHARP_SIGNAL_MIN
        ),
        grain_std=grain_std,
        grain_shared=shared,
        detail_target=detail_target[y0 - ey0:y1 - ey0, x0 - ex0:x1 - ex0],
        sharp_ratio=sharp_ratio,
    )


@lru_cache(maxsize=1)
def _grain_unit_ratio() -> float:
    noise = np.random.default_rng(0).standard_normal((256, 256)).astype(np.float32)
    grain = gaussian_blur_array(noise, GRAIN_SIGMA)
    grain /= grain.std()
    return float((grain - gaussian_blur_array(grain, 1.0)).std())


@lru_cache(maxsize=6)
def _grain_block(seed: int, block: int, width: int) -> np.ndarray:
    rng = np.random.default_rng([int(seed) & 0xFFFFFFFF, int(block)])
    noise = rng.standard_normal((GRAIN_BLOCK_ROWS, width, 4)).astype(np.float32)
    grain = gaussian_blur_array(noise, GRAIN_SIGMA)
    grain /= max(1e-6, float(grain.std()))
    return grain.astype(np.float16)


def _grain_field(
    box: tuple[int, int, int, int],
    image_width: int,
    seed: int,
    analysis: TileAnalysis,
) -> np.ndarray:
    """Grain photographique déterministe, identique pour deux tuiles voisines."""
    x0, y0, x1, y1 = box
    rows = []
    for block in range(y0 // GRAIN_BLOCK_ROWS, (y1 - 1) // GRAIN_BLOCK_ROWS + 1):
        data = _grain_block(seed, block, image_width)
        start = max(y0, block * GRAIN_BLOCK_ROWS) - block * GRAIN_BLOCK_ROWS
        stop = min(y1, (block + 1) * GRAIN_BLOCK_ROWS) - block * GRAIN_BLOCK_ROWS
        rows.append(data[start:stop, x0:x1].astype(np.float32))
    field = np.concatenate(rows, axis=0)
    ratio = _grain_unit_ratio()
    shared = float(np.sqrt(analysis.grain_shared))
    own = float(np.sqrt(max(0.0, 1.0 - analysis.grain_shared)))
    grain = np.empty(field.shape[:2] + (3,), dtype=np.float32)
    for channel in range(3):
        amplitude = analysis.grain_std[channel] / max(1e-6, ratio)
        grain[..., channel] = amplitude * (
            shared * field[..., 3] + own * field[..., channel]
        )
    return grain


def _selection_components(
    selection: Image.Image, *, downscale: int = 8, merge_px: int = 160
) -> list[tuple[int, int, int, int]]:
    """Boîtes pleine résolution des groupes de la sélection.

    Les fragments proches (moins de ``merge_px``) sont regroupés : une petite
    pièce isolée n'offre aucun contexte à FIBO.
    """
    small = selection.resize(
        (
            max(1, selection.width // downscale),
            max(1, selection.height // downscale),
        ),
        Image.Resampling.BOX,
    )
    small_bool = np.asarray(small, dtype=np.uint8) > 0
    grouped = _dilate_binary(small_bool, max(1, merge_px // downscale // 2))
    boxes = []
    for ys, xs in _label_components(grouped):
        member = small_bool[ys, xs]
        if not member.any():
            continue
        ys, xs = ys[member], xs[member]
        boxes.append((
            max(0, int(xs.min()) * downscale),
            max(0, int(ys.min()) * downscale),
            min(selection.width, (int(xs.max()) + 1) * downscale),
            min(selection.height, (int(ys.max()) + 1) * downscale),
        ))
    return boxes


def _local_pass_agreement(
    source: Image.Image,
    local: Image.Image,
    guidance: Image.Image,
    selected: np.ndarray,
    sigma: float,
) -> tuple[float, float]:
    """(part réapparue, écart médian) de la passe locale face à la décision
    globale, comparées à l'échelle de la passe globale."""
    local_low = gaussian_blur_array(np.asarray(local, dtype=np.float32), sigma)
    guidance_low = gaussian_blur_array(
        np.asarray(guidance, dtype=np.float32), sigma
    )
    source_low = gaussian_blur_array(np.asarray(source, dtype=np.float32), sigma)
    to_global = np.max(np.abs(local_low - guidance_low), axis=2)[selected]
    to_source = np.max(np.abs(local_low - source_low), axis=2)[selected]
    removed = np.max(np.abs(guidance_low - source_low), axis=2)[selected]
    # Réapparition : là où la décision globale a franchement retiré un
    # objet, la passe locale est restée proche de l'original (à moins d'un
    # tiers de l'écart retiré). Un simple décalage de contour ne compte pas.
    changed = removed > LOCAL_PASS_CHANGE_LEVEL
    reappeared = (
        float(np.mean(to_source[changed] < removed[changed] / 3.0))
        if changed.any()
        else 0.0
    )
    median_gap = float(np.median(to_global)) if to_global.size else 0.0
    return reappeared, median_gap


def _axis_starts(length: int, side: int, overlap: int) -> list[int]:
    if length <= side:
        return [0]
    count = int(np.ceil((length - overlap) / float(side - overlap)))
    count = max(2, count)
    step = (length - side) / float(count - 1)
    return [int(round(index * step)) for index in range(count)]


def _edge_ramp(length: int, before: int, after: int) -> np.ndarray:
    """Poids 0→1 sur le recouvrement avec la tuile voisine (somme = 1)."""
    ramp = np.ones(length, dtype=np.float32)
    position = np.arange(length, dtype=np.float32) + 0.5
    if before > 0:
        ramp = np.minimum(ramp, position / float(before))
    if after > 0:
        ramp = np.minimum(ramp, (length - position) / float(after))
    return np.clip(ramp, 0.0, 1.0)


def _refine_component_in_tiles(
    engine: Any,
    *,
    full_rgb: Image.Image,
    edited_hr: Image.Image,
    result: Image.Image,
    refined: Image.Image,
    selection: Image.Image,
    crop_box: tuple[int, int, int, int],
    component_index: int,
    prompt: str,
    steps: int,
    guidance_scale: float,
    seed: int | None,
    scale_factor: float,
    detail_radius: float,
    tile_side: int,
    noise_ratio: float,
) -> tuple[Image.Image, dict[str, Any]]:
    """Passe locale d'une grande zone nette, en tuiles à résolution native.

    Chaque tuile applique la consigne sur l'original, comme la passe locale
    simple, avec la même validation. Seules les fréquences que la passe
    globale n'a pas pu produire sont reprises : la teinte et les formes
    restent celles de la décision globale, donc identiques d'une tuile à
    l'autre, sans raccord.
    """
    cx0, cy0, cx1, cy1 = crop_box
    crop_w, crop_h = cx1 - cx0, cy1 - cy0
    side = max(256, min(int(tile_side), max(crop_w, crop_h)))
    overlap = min(LOCAL_TILE_OVERLAP, side // 4)
    xs = _axis_starts(crop_w, side, overlap)
    ys = _axis_starts(crop_h, side, overlap)
    anchor_sigma = max(1.0, float(scale_factor))
    accumulator = np.zeros((crop_h, crop_w, 3), dtype=np.float32)
    weights = np.zeros((crop_h, crop_w), dtype=np.float32)
    tiles: list[dict[str, Any]] = []
    candidates = []
    for row, ty in enumerate(ys):
        for col, tx in enumerate(xs):
            box = (
                cx0 + tx,
                cy0 + ty,
                cx0 + min(crop_w, tx + side),
                cy0 + min(crop_h, ty + side),
            )
            tile_selection = np.asarray(selection.crop(box), dtype=np.uint8) > 127
            if float(tile_selection.mean()) < LOCAL_TILE_MIN_COVERAGE:
                continue
            analysis = _analyze_tile(
                full_rgb,
                selection,
                box,
                scale_factor=scale_factor,
                detail_radius=detail_radius,
                noise_ratio=noise_ratio,
            )
            if analysis.needs_generation:
                candidates.append((row, col, box, tile_selection))
    engine.emit_log(
        f"[VHR LOCAL {component_index + 1}] Zone nette {crop_w}x{crop_h} "
        f"@ ({cx0},{cy0}) trop grande pour un seul passage : retouche en "
        f"{len(candidates)} tuile(s) natives {side}px (×1 au lieu de "
        f"×{scale_factor:.1f})."
    )
    for tile_index, (row, col, box, tile_selection) in enumerate(candidates):
        engine._check_cancelled()
        tx0, ty0, tx1, ty1 = box
        tile_w, tile_h = tx1 - tx0, ty1 - ty0
        work_size = aligned_resize_dimensions_by_side(
            tile_w, tile_h, max(tile_w, tile_h)
        )
        source_tile = full_rgb.crop(box).convert("RGB")
        guidance_tile = edited_hr.crop(box).convert("RGB")
        source_work = (
            source_tile
            if source_tile.size == work_size
            else source_tile.resize(work_size, Image.Resampling.LANCZOS)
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
            generator = torch.Generator(device="cpu").manual_seed(
                int(seed) + 1000 + 100 * component_index + tile_index
            )
        with _phase(engine, "tile_step"):
            local_out = engine._call_pipeline_adaptively(
                prompt=prompt,
                img_rgb=source_work,
                mask_l=Image.new("L", work_size, 0),
                steps=steps,
                guidance_scale=guidance_scale,
                width=work_size[0],
                height=work_size[1],
                generator=generator,
                reference_count=1,
                prompt_context=(
                    f"VHR passe locale {component_index + 1} tuile "
                    f"{tile_index + 1}/{len(candidates)}"
                ),
            )
        engine._check_cancelled()
        local_out = local_out.convert("RGB")
        if local_out.size != (tile_w, tile_h):
            local_out = local_out.resize((tile_w, tile_h), Image.Resampling.LANCZOS)
        local_out, _tone = match_low_frequency_tone(
            source_tile, local_out, tile_selection
        )
        reappeared, median_gap = _local_pass_agreement(
            source_tile, local_out, guidance_tile, tile_selection, anchor_sigma
        )
        tile_record = {
            "box": list(box),
            "reappeared_fraction": round(reappeared, 3),
            "median_gap": round(median_gap, 1),
        }
        label = (
            f"[VHR LOCAL {component_index + 1}.{tile_index + 1}/"
            f"{len(candidates)}] {tile_w}x{tile_h} @ ({tx0},{ty0})"
        )
        if (
            reappeared > LOCAL_PASS_MAX_REAPPEAR
            or median_gap > LOCAL_PASS_MAX_MEDIAN_GAP
        ):
            tile_record["status"] = "rejected"
            tiles.append(tile_record)
            engine.emit_log(
                f"{label} rejetée (réapparition {reappeared:.0%}, écart "
                f"médian {median_gap:.0f}) : restauration HR classique."
            )
            continue
        guidance_array = np.asarray(guidance_tile, dtype=np.float32)
        local_array = np.asarray(local_out, dtype=np.float32)
        anchored = gaussian_blur_array(guidance_array, anchor_sigma) + (
            local_array - gaussian_blur_array(local_array, anchor_sigma)
        )
        weight = np.outer(
            _edge_ramp(tile_h, overlap if row > 0 else 0,
                       overlap if row < len(ys) - 1 else 0),
            _edge_ramp(tile_w, overlap if col > 0 else 0,
                       overlap if col < len(xs) - 1 else 0),
        )
        ox, oy = tx0 - cx0, ty0 - cy0
        accumulator[oy:oy + tile_h, ox:ox + tile_w] += anchored * weight[..., None]
        weights[oy:oy + tile_h, ox:ox + tile_w] += weight
        tile_record["status"] = "applied"
        tiles.append(tile_record)
        engine.emit_log(
            f"{label} retouchée en natif (écart médian {median_gap:.0f})."
        )
        del local_out, local_array, guidance_array, anchored, weight
    applied = sum(1 for item in tiles if item["status"] == "applied")
    summary: dict[str, Any] = {
        "status": "tiled" if applied else "tiled_rejected",
        "tile_side": side,
        "tiles": tiles,
    }
    if not applied:
        return result, summary
    covered = np.clip(weights, 0.0, 1.0)
    values = edited_hr.crop(crop_box).convert("RGB")
    values_array = np.asarray(values, dtype=np.float32).copy()
    valid = weights > 1e-6
    values_array[valid] = accumulator[valid] / weights[valid, None]
    local_crop = Image.fromarray(
        np.rint(np.clip(values_array, 0.0, 255.0)).astype(np.uint8), mode="RGB"
    )
    selection_crop = selection.crop(crop_box)
    blend = np.minimum(
        np.asarray(
            selection_crop.filter(
                ImageFilter.MaxFilter(2 * LOCAL_PASS_BLEND_PX + 1)
            ).filter(ImageFilter.GaussianBlur(LOCAL_PASS_BLEND_PX)),
            dtype=np.float32,
        ),
        covered * 255.0,
    )
    blend_l = Image.fromarray(np.rint(blend).astype(np.uint8), mode="L")
    if result is edited_hr:
        result = edited_hr.copy()
    result.paste(
        Image.composite(local_crop, result.crop(crop_box), blend_l),
        crop_box[:2],
    )
    refined_value = np.where(
        np.asarray(selection_crop, dtype=np.uint8) > 127,
        np.rint(covered * 255.0),
        0.0,
    ).astype(np.uint8)
    refined.paste(
        Image.fromarray(
            np.maximum(np.asarray(refined.crop(crop_box)), refined_value),
            mode="L",
        ),
        crop_box[:2],
    )
    summary["status"] = "applied"
    summary["applied_tiles"] = applied
    return result, summary


def _refine_sharp_components(
    engine: Any,
    *,
    full_rgb: Image.Image,
    edited_hr: Image.Image,
    masks: ChangeMasks,
    prompt: str,
    steps: int,
    guidance_scale: float,
    seed: int | None,
    scale_factor: float,
    detail_radius: float,
    work_side: int,
    diff_threshold: float,
    noise_ratio: float = NOISE_RATIO_MAX,
) -> tuple[Image.Image, Image.Image | None, list[dict[str, Any]]]:
    """Seconde passe FIBO, à résolution quasi native, sur les zones nettes.

    La passe globale agrandie est floue : près d'un sujet net (personne au
    premier plan), la zone retouchée paraît molle. Chaque composante nette
    assez petite est retouchée de nouveau sur l'original recadré, avec la même
    consigne, puis seule la sélection de la décision globale est reprise. Le
    résultat n'est retenu que s'il concorde à basse fréquence avec cette
    décision : un objet retiré qui réapparaîtrait, ou un contenu inventé,
    entraîne le rejet.
    """
    stats: list[dict[str, Any]] = []
    if scale_factor < LOCAL_PASS_MIN_GAIN:
        return edited_hr, None, stats
    refined = Image.new("L", full_rgb.size, 0)
    result = edited_hr
    for component_index, box in enumerate(_selection_components(masks.selection)):
        engine._check_cancelled()
        analysis = _analyze_tile(
            full_rgb,
            masks.selection,
            box,
            scale_factor=scale_factor,
            detail_radius=detail_radius,
            noise_ratio=noise_ratio,
        )
        if not analysis.needs_generation:
            continue
        bx0, by0, bx1, by1 = box
        pad = max(LOCAL_PASS_MIN_PAD, int(LOCAL_PASS_PAD_RATIO * max(bx1 - bx0, by1 - by0)))
        crop_box = (
            max(0, bx0 - pad),
            max(0, by0 - pad),
            min(full_rgb.width, bx1 + pad),
            min(full_rgb.height, by1 + pad),
        )
        crop_w, crop_h = crop_box[2] - crop_box[0], crop_box[3] - crop_box[1]
        local_scale = max(1.0, max(crop_w, crop_h) / float(work_side))
        record: dict[str, Any] = {
            "box": list(crop_box),
            "local_scale": round(local_scale, 2),
        }
        if scale_factor / local_scale < LOCAL_PASS_MIN_GAIN:
            # Zone trop grande pour un seul passage (chevelure, vêtement,
            # fond entier) : sans cela elle ne serait qu'agrandie depuis la
            # passe globale. Elle est retouchée en tuiles natives.
            result, tiled = _refine_component_in_tiles(
                engine,
                full_rgb=full_rgb,
                edited_hr=edited_hr,
                result=result,
                refined=refined,
                selection=masks.selection,
                crop_box=crop_box,
                component_index=component_index,
                prompt=prompt,
                steps=steps,
                guidance_scale=guidance_scale,
                seed=seed,
                scale_factor=scale_factor,
                detail_radius=detail_radius,
                tile_side=int(work_side),
                noise_ratio=noise_ratio,
            )
            record.update(tiled)
            stats.append(record)
            continue
        work_size = aligned_resize_dimensions_by_side(
            crop_w, crop_h, min(int(work_side), max(crop_w, crop_h))
        )
        source_crop = full_rgb.crop(crop_box)
        source_work = source_crop.resize(work_size, Image.Resampling.LANCZOS)
        selection_work = masks.selection.crop(crop_box).resize(
            work_size, Image.Resampling.NEAREST
        )
        guidance_work = edited_hr.crop(crop_box).resize(
            work_size, Image.Resampling.LANCZOS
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
            generator = torch.Generator(device="cpu").manual_seed(
                int(seed) + 1000 + component_index
            )
        engine.emit_log(
            f"[VHR LOCAL {component_index + 1}] Zone nette {crop_w}x{crop_h} "
            f"@ ({crop_box[0]},{crop_box[1]}) -> {work_size[0]}x{work_size[1]} px "
            f"(×{local_scale:.1f} au lieu de ×{scale_factor:.1f})"
        )
        with _phase(engine, "tile_step"):
            # Sans masque natif : une zone grisée pousse FIBO à réinventer
            # l'objet retiré ; il voit ici l'original et applique la consigne.
            local_out = engine._call_pipeline_adaptively(
                prompt=prompt,
                img_rgb=source_work,
                mask_l=Image.new("L", work_size, 0),
                steps=steps,
                guidance_scale=guidance_scale,
                width=work_size[0],
                height=work_size[1],
                generator=generator,
                reference_count=1,
                prompt_context=f"VHR passe locale {component_index + 1}",
            )
        engine._check_cancelled()
        local_out = local_out.convert("RGB")
        if local_out.size != work_size:
            local_out = local_out.resize(work_size, Image.Resampling.LANCZOS)
        selected = np.asarray(selection_work, dtype=np.uint8) > 127
        local_out, _tone = match_low_frequency_tone(source_work, local_out, selected)
        # Concordance avec la décision globale, à l'échelle de la passe globale.
        reappeared, median_gap = _local_pass_agreement(
            source_work,
            local_out,
            guidance_work,
            selected,
            max(1.0, scale_factor / local_scale),
        )
        record["reappeared_fraction"] = round(reappeared, 3)
        record["median_gap"] = round(median_gap, 1)
        if (
            reappeared > LOCAL_PASS_MAX_REAPPEAR
            or median_gap > LOCAL_PASS_MAX_MEDIAN_GAP
        ):
            record["status"] = "rejected"
            stats.append(record)
            engine.emit_log(
                f"[VHR LOCAL {component_index + 1}] Rejetée (réapparition "
                f"{reappeared:.0%}, écart médian {median_gap:.0f}) : "
                "agrandissement conservé."
            )
            continue
        local_crop = local_out.resize((crop_w, crop_h), Image.Resampling.LANCZOS)
        blend = masks.selection.crop(crop_box).filter(
            ImageFilter.MaxFilter(2 * LOCAL_PASS_BLEND_PX + 1)
        ).filter(ImageFilter.GaussianBlur(LOCAL_PASS_BLEND_PX))
        if result is edited_hr:
            result = edited_hr.copy()
        result.paste(
            Image.composite(local_crop, result.crop(crop_box), blend),
            crop_box[:2],
        )
        refined.paste(
            Image.composite(
                Image.new("L", (crop_w, crop_h), 255),
                refined.crop(crop_box),
                masks.selection.crop(crop_box),
            ),
            crop_box[:2],
        )
        record["status"] = "applied"
        stats.append(record)
        del local_out, local_crop, source_work, guidance_work
    if not any(record.get("status") == "applied" for record in stats):
        return edited_hr, None, stats
    return result, refined, stats


def _unchanged_map(
    source_work: Image.Image,
    edited_work: Image.Image,
    work_selection: np.ndarray,
    *,
    diff_threshold: float,
    full_size: tuple[int, int],
    crop_box: tuple[int, int, int, int],
) -> tuple[Image.Image | None, dict[str, Any]]:
    """Où la passe globale a reproduit l'original (L plein cadre, 255).

    Écart mesuré à la résolution de la passe ; seuil calibré hors sélection,
    là où rien n'a été changé : il absorbe l'erreur propre de la passe
    (aller-retour VAE) sur cette image. Sans référence fiable (presque tout
    le cadre sélectionné), aucune zone n'est déclarée inchangée.
    """
    source = np.asarray(source_work.convert("RGB"), dtype=np.float32)
    edited = np.asarray(edited_work.convert("RGB"), dtype=np.float32)
    difference = np.max(
        np.abs(gaussian_blur_array(edited, 1.0) - gaussian_blur_array(source, 1.0)),
        axis=2,
    )
    radius = coarse_diff_radius(source_work.size)
    outside = ~_dilate_binary(work_selection, int(np.ceil(2.0 * radius)) + 1)
    samples = difference[outside]
    if samples.size < max(UNCHANGED_MIN_SAMPLES, UNCHANGED_MIN_SHARE * difference.size):
        return None, {"calibrated": False}
    cap = max(UNCHANGED_MIN_LEVEL, UNCHANGED_CAP_RATIO * float(diff_threshold))
    measured = float(np.percentile(samples, UNCHANGED_PERCENTILE))
    low = float(np.clip(measured, UNCHANGED_MIN_LEVEL, cap))
    high = 2.0 * low
    unchanged = np.clip((high - difference) / (high - low), 0.0, 1.0)
    # Structure de l'original effacée par la retouche, même trop discrète
    # pour l'écart brut : un retrait fin ne doit pas revenir avec le natif.
    source_luma = _luma(source)
    structure = source_luma - gaussian_blur_array(source_luma, ERASED_STRUCTURE_SIGMA)
    change = _luma(edited) - source_luma
    energy = gaussian_blur_array(structure * structure, ERASED_WINDOW_SIGMA)
    coefficient = gaussian_blur_array(
        change * structure, ERASED_WINDOW_SIGMA
    ) / (energy + low * low)
    reference = outside & (energy > 4.0 * low * low)
    baseline = (
        float(np.median(coefficient[reference]))
        if int(reference.sum()) >= UNCHANGED_MIN_SAMPLES // 4
        else 0.0
    )
    erased = (coefficient - baseline) < -ERASED_LEVEL
    unchanged[_dilate_binary(erased, 1)] = 0.0
    # Comme change_weight_map : les structures fines d'un objet retiré
    # (rayons, câbles) qui bordent un changement franc restent « modifiées ».
    strong = difference >= CHANGE_WEIGHT_HIGH * float(diff_threshold)
    unchanged[_dilate_binary(strong, max(1, int(round(2.0 * radius))))] = 0.0
    x0, y0, x1, y1 = crop_box
    full = Image.new("L", full_size, 0)
    full.paste(
        Image.fromarray(
            np.rint(unchanged * 255.0).astype(np.uint8), mode="L"
        ).resize((x1 - x0, y1 - y0), Image.Resampling.BILINEAR),
        (x0, y0),
    )
    return full, {
        "calibrated": True,
        "measured_p90": round(measured, 2),
        "threshold": round(low, 2),
        "capped": measured > cap,
        "erased_baseline": round(baseline, 3),
        "erased_share": round(float(erased.mean()), 4),
    }


def _restore_native_texture(
    engine: Any,
    full_rgb: Image.Image,
    image: Image.Image,
    masks: ChangeMasks,
    scale_factor: float,
    unchanged: Image.Image | None = None,
    borrow_texture: bool = True,
    refined_mask: Image.Image | None = None,
) -> tuple[Image.Image, dict[str, Any]]:
    """Détail natif de la zone retouchée (voir texture_restore).

    Étape d'embellissement : une erreur n'annule jamais la retouche, l'image
    est alors rendue telle quelle (l'annulation reste propagée). La zone déjà
    retouchée en natif par la passe locale garde son propre détail.
    """
    engine._check_cancelled()
    if not borrow_texture:
        engine.emit_log(
            "[VHR TEXTURE] Lissage demandé : détail natif non restitué."
        )
        return image, {"applied": False, "smoothing_requested": True}
    try:
        with _phase(engine, "hr_composite"):
            restored, stats = restore_native_texture(
                full_rgb,
                image,
                masks.alpha,
                _selection_components(masks.selection),
                scale_factor,
                unchanged=unchanged,
                check_cancelled=engine._check_cancelled,
            )
    except InterruptedError:
        raise
    except Exception as exc:
        gc.collect()
        engine.emit_log(
            f"[VHR TEXTURE] Étape ignorée ({type(exc).__name__}: {exc}) ; "
            "retouche conservée sans restitution du détail natif."
        )
        return image, {"applied": False, "error": f"{type(exc).__name__}: {exc}"}
    if refined_mask is not None and refined_mask.getbbox():
        restored = Image.composite(image, restored, refined_mask)
    if stats["applied"]:
        applied = stats["regions"]
        blocks = sum(item.get("blocks", 0) for item in applied)
        rejected = sum(item.get("rejected_blocks", 0) for item in applied)
        share = float(np.mean([item["unchanged_share"] for item in applied]))
        tracked = (1.0 - share) * float(np.mean([
            item.get("tracked_share", 0.0) for item in applied
        ]))
        engine.emit_log(
            f"[VHR TEXTURE] {share:.0%} de la zone inchangée : détail de "
            f"l'original rendu à l'identique ; {tracked:.0%} déplacée ou "
            "déformée : détail de l'original suivi jusqu'à sa nouvelle place ; "
            f"{max(0.0, 1.0 - share - tracked):.0%} nouvelle : micro-texture "
            f"empruntée ({blocks} blocs"
            + (f", dont {rejected} sans source semblable, laissés tels quels"
               if rejected else "")
            + ")."
        )
        errors = [item["tracking_error"] for item in applied if "tracking_error" in item]
        if errors:
            engine.emit_log(f"[VHR TEXTURE] Suivi du détail ignoré ({errors[0]}).")
    return restored, stats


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
    scale_factor: float = 1.0,
    refined_mask: Image.Image | None = None,
    noise_ratio: float | None = None,
    unchanged: Image.Image | None = None,
    borrow_texture: bool = True,
    analysis_cache: dict | None = None,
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
        final, texture_stats = _restore_native_texture(
            engine,
            full_rgb,
            Image.composite(guidance_hr, full_rgb, masks.alpha),
            masks,
            scale_factor,
            unchanged,
            borrow_texture,
            refined_mask,
        )
        return final, [], {
            "active_tiles": 0,
            "grid_tiles": len(grid),
            "native_texture": texture_stats,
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
    if noise_ratio is None:
        noise_ratio = estimate_noise_signature(full_rgb, scale_factor)
    tile_records: list[dict[str, Any]] = []
    tiles_stats = []
    active_positions = {(tile["row"], tile["col"]) for tile in active_tiles}
    grain_seed = int(seed) if seed is not None and str(seed).strip() != "" else 0
    generative_count = 0

    with tempfile.TemporaryFile() as tile_cache:
        for tile_index, tile in enumerate(active_tiles):
            engine._check_cancelled()
            tx0, ty0, tx1, ty1 = tile["box"]
            native_w, native_h = tx1 - tx0, ty1 - ty0
            work_image = guidance_hr.crop(tile["box"]).convert("RGB")
            cached = (analysis_cache or {}).get(tuple(tile["box"]))
            analysis = cached if cached is not None else _analyze_tile(
                full_rgb,
                masks.selection,
                tile["box"],
                scale_factor=scale_factor,
                detail_radius=detail_radius,
                noise_ratio=noise_ratio,
            )
            tile_seed = None
            gpu_w, gpu_h = native_w, native_h
            already_native = False
            if analysis.needs_generation and refined_mask is not None:
                tile_selection = np.asarray(
                    masks.selection.crop(tile["box"]), dtype=np.uint8
                ) > 127
                tile_refined = np.asarray(
                    refined_mask.crop(tile["box"]), dtype=np.uint8
                ) > 127
                already_native = bool(
                    tile_selection.any()
                    and not np.any(tile_selection & ~tile_refined)
                )
            if already_native:
                # Zone déjà retouchée à résolution native par la passe locale.
                analysis = TileAnalysis(
                    sharp_detail=analysis.sharp_detail,
                    needs_generation=False,
                    grain_std=analysis.grain_std,
                    grain_shared=analysis.grain_shared,
                    detail_target=analysis.detail_target,
                    sharp_ratio=analysis.sharp_ratio,
                )
                engine.emit_log(
                    f"[VHR TUILE {tile_index + 1}/{len(active_tiles)}] "
                    f"{native_w}x{native_h} @ ({tx0},{ty0}) | déjà restituée "
                    "en résolution native par la passe locale"
                )
                patch = work_image.copy()
            elif analysis.needs_generation:
                generative_count += 1
                gpu_w, gpu_h = engine._tile_gpu_dimensions(
                    native_w, native_h, tile_side
                )
                # Masque vide : FIBO voit le contenu déjà décidé et ne fait
                # que le restituer à la résolution native, sans rien inventer.
                image_in, mask_in = engine._pad_tile_for_gpu(
                    work_image,
                    Image.new("L", work_image.size, 0),
                    gpu_w,
                    gpu_h,
                )
                _configure_vae(engine, gpu_w, gpu_h)
                if hasattr(engine.pipe, "text_encoder_image_size"):
                    resolver = getattr(
                        engine, "_resolve_text_encoder_image_size", None
                    )
                    engine.pipe.text_encoder_image_size = (
                        resolver(max(gpu_w, gpu_h), upper_bound=tile_side)
                        if callable(resolver)
                        else min(tile_side, max(256, max(gpu_w, gpu_h)))
                    )
                generator = None
                if seed is not None and str(seed).strip() != "":
                    tile_seed = int(seed) + tile_index + 1
                    generator = torch.Generator(device="cpu").manual_seed(
                        tile_seed
                    )
                engine.emit_log(
                    f"[VHR TUILE {tile_index + 1}/{len(active_tiles)}] "
                    f"{native_w}x{native_h} @ ({tx0},{ty0}) -> {gpu_w}x{gpu_h}px "
                    f"| zone nette (détail={analysis.sharp_detail:.1f}, "
                    f"×{analysis.sharp_ratio:.1f} le bruit) : "
                    "restitution FIBO des détails, sans masque"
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
                        reference_count=1,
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
                generated = raw_out.convert("RGB").crop((0, 0, native_w, native_h))
                generated_array = np.asarray(generated, dtype=np.float32)
                generated_luma = _luma(generated_array)
                generated_level = _local_rms(
                    generated_luma
                    - gaussian_blur_array(generated_luma, max(1.0, detail_radius))
                )
                # Le détail ajouté ne dépasse jamais le niveau de l'original
                # voisin : une zone floue reste floue, aucun contour fantôme.
                gain = (
                    DETAIL_GAIN_MARGIN * analysis.detail_target
                    / np.maximum(generated_level, 1e-3)
                )
                patch = _merge_fine_details(
                    work_image, generated, radius=detail_radius, gain=gain
                )
                del raw_out, generated, generated_array, image_in, mask_in
            else:
                engine.emit_log(
                    f"[VHR TUILE {tile_index + 1}/{len(active_tiles)}] "
                    f"{native_w}x{native_h} @ ({tx0},{ty0}) | zone floue "
                    f"(détail={analysis.sharp_detail:.1f}, "
                    f"×{analysis.sharp_ratio:.1f} le bruit) : agrandissement "
                    "fidèle + grain d'origine, sans génération"
                )
                grain = _grain_field(
                    tile["box"], full_rgb.width, grain_seed, analysis
                )
                patch = Image.fromarray(
                    np.rint(np.clip(
                        np.asarray(work_image, dtype=np.float32) + grain,
                        0.0,
                        255.0,
                    )).astype(np.uint8),
                    mode="RGB",
                )
                del grain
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
                    "generated": analysis.needs_generation,
                    "sharp_detail": round(analysis.sharp_detail, 2),
                    "sharp_ratio": round(analysis.sharp_ratio, 2),
                    "grain_std": [round(value, 2) for value in analysis.grain_std],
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
                "generated": analysis.needs_generation,
            })
            del patch, progress_patch, work_image, patch_bytes, analysis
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
                # Hors tuiles actives, la sélection garde la décision globale :
                # retomber sur l'original y ferait réapparaître l'objet retiré.
                base_array = np.asarray(
                    guidance_hr.crop((0, y0, full_rgb.width, y1)).convert("RGB"),
                    dtype=np.float32,
                ).copy()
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
    final, texture_stats = _restore_native_texture(
        engine, full_rgb, final, masks, scale_factor, unchanged, borrow_texture,
        refined_mask,
    )
    regions = [
        f"Tuiles VHR {tile_side}px @ sélection {tile['box'][0]},{tile['box'][1]}"
        for tile in active_tiles
    ]
    return final, regions, {
        "active_tiles": len(active_tiles),
        "generated_tiles": generative_count,
        "deterministic_tiles": len(active_tiles) - generative_count,
        "grid_tiles": len(grid),
        "noise_ratio": round(float(noise_ratio), 3),
        "native_texture": texture_stats,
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
    auto_mask_selection: bool = False,
    user_prompt: str | None = None,
    color_fidelity: bool = True,
    auto_tile_side: bool = False,
) -> tuple[Image.Image, list[str], dict[str, Any]]:
    # L'intention se lit dans la demande d'origine : une reformulation (JSON
    # anglais) peut contenir « smoothly » sans demander de lissage.
    borrow_texture = not requests_smoothing(
        user_prompt if user_prompt is not None else prompt
    )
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
    recommended = recommended_proposal_index(work_proposals)
    for index, (proposal, projected_masks) in enumerate(projected_proposals):
        proposal_events.append({
            "index": index,
            "id": proposal.id,
            "label": proposal.label,
            "box": [0, 0, full_rgb.width, full_rgb.height],
            "coverage": projected_masks.stats["raw_coverage"],
            "recommended": index == recommended,
            "image": (
                None if auto_mask_selection
                else _build_full_mask_preview(
                    global_result.edited_hr, projected_masks.selection
                )
            ),
        })
    if auto_mask_selection:
        selected_proposal = recommended
        engine.emit_log(
            "[VHR MASQUE AUTO] Masque "
            f"« {work_proposals[selected_proposal].label} » choisi "
            "automatiquement pour les tuiles."
        )
    else:
        selected_proposal = engine.request_vhr_mask_selection(proposal_events)
    masks = projected_proposals[selected_proposal][1]
    work_selection = np.asarray(
        work_proposals[selected_proposal].masks.selection, dtype=np.uint8
    ) > 127
    unchanged = None
    unchanged_stats: dict[str, Any] = {"calibrated": False}
    if work_selection.any():
        if color_fidelity:
            # Dominante globale de la passe (balance, exposition) retirée
            # avant tout : transformation globale, aucun contenu ne revient.
            reference = ~_dilate_binary(
                work_selection,
                max(2, int(round(2.0 * coarse_diff_radius(global_result.work_size)))),
            )
            try:
                matched, color_stats = match_global_color(
                    np.asarray(global_result.source_work.convert("RGB"), dtype=np.float32),
                    np.asarray(global_result.edited_work.convert("RGB"), dtype=np.float32),
                    reference,
                )
            except Exception as exc:
                matched, color_stats = None, {
                    "color_matched": False, "reason": f"{type(exc).__name__}: {exc}"
                }
            masks.stats["color_match"] = color_stats
            if color_stats.get("color_matched"):
                global_result = _with_edited_work(
                    global_result,
                    full_rgb,
                    Image.fromarray(np.rint(np.clip(matched, 0, 255)).astype(np.uint8), mode="RGB"),
                )
                engine.emit_log(
                    "[COLORIMÉTRIE] Dominante de la passe globale retirée : ΔE00 "
                    f"{color_stats['delta_e_before']:.2f} → "
                    f"{color_stats['delta_e_after']:.2f} hors zone modifiée."
                )
            else:
                engine.emit_log(
                    "[COLORIMÉTRIE] Aucune dominante corrigée "
                    f"({color_stats.get('reason')})."
                )
        # Recale la dérive de teinte de la passe globale sur l'original autour
        # de la zone retouchée : pas de raccord visible au bord du masque.
        corrected_work, tone_stats = match_low_frequency_tone(
            global_result.source_work, global_result.edited_work, work_selection
        )
        raw_edited_work = global_result.edited_work
        masks.stats.update(tone_stats)
        global_result = _with_edited_work(global_result, full_rgb, corrected_work)
        masks = _weight_alpha_by_change(
            masks,
            change_weight_map(
                global_result.source_work,
                raw_edited_work,
                diff_threshold=diff_threshold,
            ),
            full_size=full_rgb.size,
            crop_box=global_result.crop_box,
        )
        # Raccords de teinte sur une même surface (visage repris par morceaux) :
        # la partie reprise est recalée sur l'original le long de ces bords.
        alpha_work = np.asarray(
            masks.alpha.crop(global_result.crop_box).resize(
                global_result.work_size, Image.Resampling.BILINEAR
            ),
            dtype=np.float32,
        ) / 255.0
        reconciled_work, seam_stats = reconcile_false_seams(
            global_result.source_work,
            global_result.edited_work,
            alpha_work,
            limit=(
                np.asarray(work_limit, dtype=np.uint8) > 127
                if work_limit is not None
                else None
            ),
            max_drift=2.0 * float(diff_threshold),
        )
        masks.stats.update(seam_stats)
        if seam_stats.get("seams_reconciled"):
            global_result = _with_edited_work(
                global_result, full_rgb, reconciled_work
            )
            engine.emit_log(
                "[VHR RACCORDS] Teinte de la retouche recalée sur l'original le "
                "long des raccords sans contour (correction p99 "
                f"{seam_stats['seam_correction_p99']:.1f} niveaux)."
            )
        if borrow_texture:
            unchanged, unchanged_stats = _unchanged_map(
                global_result.source_work,
                global_result.edited_work,
                work_selection,
                diff_threshold=diff_threshold,
                full_size=full_rgb.size,
                crop_box=global_result.crop_box,
            )
        masks.stats["unchanged_map"] = unchanged_stats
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
    edited_hr = global_result.edited_hr
    del global_result
    detail_radius = _detail_radius_for_scale(global_scale_factor)
    noise_ratio = estimate_noise_signature(full_rgb, global_scale_factor)
    engine.emit_log(
        f"[VHR CALIBRATION] Signature du bruit de l'image : {noise_ratio:.2f} "
        f"(auto) ; zone nette si la bande de détails dépasse "
        f"×{SHARP_NOISE_MARGIN:.1f} ce niveau."
    )
    refined_mask = None
    local_stats: list[dict[str, Any]] = []
    if tile_sides:
        try:
            edited_hr, refined_mask, local_stats = _refine_sharp_components(
                engine,
                full_rgb=full_rgb,
                edited_hr=edited_hr,
                masks=masks,
                prompt=prompt,
                steps=steps,
                guidance_scale=guidance_scale,
                seed=seed,
                scale_factor=global_scale_factor,
                detail_radius=detail_radius,
                work_side=int(tile_sides[0]),
                diff_threshold=diff_threshold,
                noise_ratio=noise_ratio,
            )
        except Exception as exc:
            if not engine._is_cuda_oom(exc):
                raise
            gc.collect()
            if engine.device == "cuda" and torch.cuda.is_available():
                torch.cuda.empty_cache()
            engine.emit_log(
                f"[VHR LOCAL OOM] Passe locale ignorée : {exc}"
            )
    masks.stats["local_passes"] = local_stats
    if unchanged is not None and refined_mask is not None:
        # Zone retouchée de nouveau par la passe locale : un retrait invisible
        # à la résolution globale ne doit pas revenir avec le détail natif.
        unchanged = Image.fromarray(np.minimum(
            np.asarray(unchanged, dtype=np.uint8),
            255 - np.asarray(refined_mask, dtype=np.uint8),
        ), mode="L")
    if unchanged_stats.get("calibrated"):
        engine.emit_log(
            "[VHR CALIBRATION] Fidélité de la passe globale hors sélection : "
            f"écart p90 {unchanged_stats['measured_p90']:.1f} niveaux ; seuil "
            f"« inchangé » {unchanged_stats['threshold']:.1f}"
            + (" (plafonné)" if unchanged_stats["capped"] else "")
            + "."
        )
    guidance_hr = Image.composite(edited_hr, full_rgb, masks.alpha)
    del edited_hr
    analysis_cache: dict[tuple[int, int, int, int], TileAnalysis] = {}
    if auto_tile_side and tile_sides:
        # Le plafond VRAM n'est qu'un maximum : à nombre de tuiles égal, une
        # tuile plus petite coûte moins cher, et une tuile floue ne passe pas
        # par FIBO. L'analyse est mise en cache pour la passe des tuiles.
        def analyze(tile):
            box = tuple(tile["box"])
            if box not in analysis_cache:
                analysis_cache[box] = _analyze_tile(
                    full_rgb,
                    masks.selection,
                    box,
                    scale_factor=global_scale_factor,
                    detail_radius=detail_radius,
                    noise_ratio=noise_ratio,
                )
            return analysis_cache[box].needs_generation

        best_side = _cheapest_tile_side(
            engine,
            int(tile_sides[0]),
            lambda side: _select_active_tiles(
                engine,
                full_rgb,
                side,
                min(overlap_px, side - 16),
                masks.selection,
                tile_min_coverage,
            )[1],
            steps,
            "VHR",
            needs_generation=analyze,
        )
        tile_sides = [best_side] + [
            side for side in tile_sides if side < best_side
        ]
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
                scale_factor=global_scale_factor,
                refined_mask=refined_mask,
                noise_ratio=noise_ratio,
                unchanged=unchanged,
                borrow_texture=borrow_texture,
                analysis_cache=analysis_cache,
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
                "mask_selection": (
                    "auto" if auto_mask_selection else "manual"
                ),
                "mask_proposal": work_proposals[selected_proposal].id,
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
            fallback, texture_stats = _restore_native_texture(
                engine,
                full_rgb,
                guidance_hr,
                masks,
                global_scale_factor,
                unchanged,
                borrow_texture,
                refined_mask,
            )
            return fallback, ["Passe globale VHR sans raffinement HR"], {
                "enabled": True,
                "mode": "global_then_hr_tiles",
                "global_size": global_work_size,
                "active_tiles": 0,
                "attempts": attempts,
                "change_mask": masks.stats,
                "native_texture": texture_stats,
                "tiles": [],
                "fallback": True,
            }
        raise last_oom
    raise RuntimeError("Aucune taille de tuile VHR n'a été essayée.")
