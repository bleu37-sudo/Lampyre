import math

import numpy as np
from PIL import Image


PIXEL_ALIGNMENT = 16
# Coût d'une tuile en « étapes 1024 px » (mesures RTX 3090, FIBO 4 étapes) :
# 768 px -> 10,0 s, 896 px -> 13,1 s, 1024 px -> 17,1 s. Une étape croît comme
# (pixels)^1,1 et chaque tuile ajoute ~0,78 étape fixe (Qwen3-VL, VAE, 1re étape).
TILE_OVERHEAD_STEPS = 0.78
# Tuile floue : agrandissement + grain, sans FIBO (analyse et fusion CPU seules).
DETERMINISTIC_TILE_STEPS = 0.15
STEP_COST_EXPONENT = 1.1
REFERENCE_TILE_PIXELS = 1024 * 1024
AUTO_TILE_SIDE_STEP = 128
AUTO_TILE_MIN_SIDE = 768


def tile_axis_spans(
    length: int,
    tile_side: int,
    overlap_px: int,
    focus_center: float | None = None,
    focus_fits: bool = False,
) -> list[tuple[int, int]]:
    length = max(1, int(length))
    tile_side = max(PIXEL_ALIGNMENT, int(tile_side))
    overlap_px = min(max(0, int(overlap_px)), tile_side - 1)
    if length <= tile_side:
        return [(0, length)]
    if focus_center is not None:
        stride = tile_side - overlap_px
        max_start = length - tile_side
        anchor = round(float(focus_center) - tile_side / 2.0)
        anchor = max(0, min(max_start, anchor))
        if focus_fits:
            # La tuile centrée contient toute la zone, même calée sur un bord :
            # ses voisines ne recouvriraient que des pixels déjà traités.
            return [(anchor, anchor + tile_side)]
        starts = {0, max_start, anchor}
        start = anchor - stride
        while start > 0:
            starts.add(start)
            start -= stride
        start = anchor + stride
        while start < max_start:
            starts.add(start)
            start += stride
        return [
            (start, min(length, start + tile_side))
            for start in sorted(starts)
        ]
    spans = []
    start = 0
    while start < length:
        end = min(length, start + tile_side)
        spans.append((start, end))
        if end == length:
            break
        start = end - overlap_px
    return spans


def build_grid(
    crop_box: tuple[int, int, int, int],
    tile_side: int,
    overlap_px: int,
    focus_box: tuple[int, int, int, int] | None = None,
) -> list[dict]:
    x0, y0, x1, y1 = crop_box
    x_focus = y_focus = None
    if focus_box is not None:
        fx0, fy0, fx1, fy1 = focus_box
        # Zone plus large qu'une tuile sur un axe : grille régulière sur cet
        # axe, une tuile centrée ne pouvant pas la contenir.
        if fx1 - fx0 <= tile_side:
            x_focus = ((fx0 + fx1) / 2.0) - x0
        if fy1 - fy0 <= tile_side:
            y_focus = ((fy0 + fy1) / 2.0) - y0
    x_spans = tile_axis_spans(
        x1 - x0, tile_side, overlap_px, focus_center=x_focus, focus_fits=True
    )
    y_spans = tile_axis_spans(
        y1 - y0, tile_side, overlap_px, focus_center=y_focus, focus_fits=True
    )
    grid = []
    for row, (local_y0, local_y1) in enumerate(y_spans):
        for column, (local_x0, local_x1) in enumerate(x_spans):
            grid.append(
                {
                    "index": len(grid),
                    "row": row,
                    "col": column,
                    "rows": len(y_spans),
                    "cols": len(x_spans),
                    "box": (
                        x0 + local_x0,
                        y0 + local_y0,
                        x0 + local_x1,
                        y0 + local_y1,
                    ),
                    "neighbors": {
                        "left": column > 0,
                        "right": column + 1 < len(x_spans),
                        "top": row > 0,
                        "bottom": row + 1 < len(y_spans),
                    },
                }
            )
    return grid


def plan_crop_tiles(
    mask_full_l: Image.Image,
    crop_boxes: list[tuple[int, int, int, int]],
    tile_side: int,
    overlap_px: int,
    has_mask_pixels: bool,
    *,
    grid_builder=None,
    active_selector=None,
) -> list[tuple[tuple[int, int, int, int], list[dict], list[dict]]]:
    """Grille et tuiles actives de chaque zone, centrées sur la sélection."""
    grid_builder = grid_builder or build_grid
    active_selector = active_selector or active_tiles
    plans = []
    for crop_box in crop_boxes:
        x0, y0, _, _ = crop_box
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
        grid = grid_builder(crop_box, tile_side, overlap_px, focus_box=focus_box)
        plans.append(
            (crop_box, grid, active_selector(grid, mask_full_l, has_mask_pixels))
        )
    return plans


def active_tiles(
    tiles: list[dict],
    mask: Image.Image,
    has_mask_pixels: bool,
    minimum_coverage: float = 0.0,
) -> list[dict]:
    if not has_mask_pixels:
        return list(tiles)
    mask_array = np.asarray(mask.convert("L"), dtype=np.uint8)
    threshold = max(0.0, min(1.0, float(minimum_coverage)))
    result = []
    for tile in tiles:
        x0, y0, x1, y1 = tile["box"]
        selected = mask_array[y0:y1, x0:x1] > 127
        if selected.any() and float(selected.mean()) >= threshold:
            result.append(tile)
    return result


def blend_weight_map(
    width: int, height: int, overlap_px: int, neighbors: dict
) -> np.ndarray:
    width, height = max(1, int(width)), max(1, int(height))
    overlap_px = max(1, int(overlap_px))
    x_weights = np.ones(width, dtype=np.float32)
    y_weights = np.ones(height, dtype=np.float32)
    x_overlap = min(overlap_px, max(1, width - 1))
    y_overlap = min(overlap_px, max(1, height - 1))
    if x_overlap > 1:
        ramp = np.sin(
            np.linspace(0.0, np.pi / 2.0, x_overlap, dtype=np.float32)
        ) ** 2
        if neighbors.get("left"):
            x_weights[:x_overlap] *= ramp
        if neighbors.get("right"):
            x_weights[-x_overlap:] *= ramp[::-1]
    if y_overlap > 1:
        ramp = np.sin(
            np.linspace(0.0, np.pi / 2.0, y_overlap, dtype=np.float32)
        ) ** 2
        if neighbors.get("top"):
            y_weights[:y_overlap] *= ramp
        if neighbors.get("bottom"):
            y_weights[-y_overlap:] *= ramp[::-1]
    return (y_weights[:, None] * x_weights[None, :]).astype(
        np.float32, copy=False
    )


def gpu_dimensions(
    width: int, height: int, tile_side: int
) -> tuple[int, int]:
    width, height = max(1, int(width)), max(1, int(height))
    tile_side = max(PIXEL_ALIGNMENT, int(tile_side))
    if max(width, height) > tile_side:
        raise ValueError(
            f"Tuile native {width}x{height} dépasse le plafond GPU {tile_side}px."
        )
    return (
        max(
            PIXEL_ALIGNMENT,
            int(math.ceil(width / float(PIXEL_ALIGNMENT))) * PIXEL_ALIGNMENT,
        ),
        max(
            PIXEL_ALIGNMENT,
            int(math.ceil(height / float(PIXEL_ALIGNMENT))) * PIXEL_ALIGNMENT,
        ),
    )


def estimate_tiles_cost(
    tiles: list[dict], tile_side: int, steps: int, needs_generation=None
) -> float:
    """Coût relatif (en étapes d'une tuile 1024 px) de la génération de ces tuiles.

    `needs_generation(tile)` permet de compter les tuiles traitées sans FIBO
    à leur coût CPU seulement.
    """
    total = 0.0
    for tile in tiles:
        if needs_generation is not None and not needs_generation(tile):
            total += DETERMINISTIC_TILE_STEPS
            continue
        x0, y0, x1, y1 = tile["box"]
        gpu_w, gpu_h = gpu_dimensions(x1 - x0, y1 - y0, tile_side)
        total += TILE_OVERHEAD_STEPS + max(1, int(steps)) * (
            (gpu_w * gpu_h) / float(REFERENCE_TILE_PIXELS)
        ) ** STEP_COST_EXPONENT
    return total


def auto_tile_side_candidates(
    max_side: int, minimum_side: int = AUTO_TILE_MIN_SIDE
) -> list[int]:
    """Tailles essayées par le choix automatique, de la plus grande à la plus petite."""
    max_side = max(PIXEL_ALIGNMENT, (int(max_side) // PIXEL_ALIGNMENT) * PIXEL_ALIGNMENT)
    candidates = [max_side]
    side = max_side - AUTO_TILE_SIDE_STEP
    while side >= minimum_side:
        candidates.append(side)
        side -= AUTO_TILE_SIDE_STEP
    return candidates


def choose_tile_side(
    candidates: list[int],
    active_tiles_for_side,
    steps: int,
    needs_generation=None,
) -> tuple[int, list[tuple[int, int, float]]]:
    """Taille de tuile la moins coûteuse pour la grille réelle de la retouche.

    Une tuile plus grande n'est rentable que si elle réduit le nombre de tuiles :
    à nombre égal, elle coûte plus cher. À coût égal (±2 %), la plus grande
    l'emporte pour garder plus de contexte autour de chaque détail.
    """
    evaluations = []
    for side in candidates:
        tiles = active_tiles_for_side(side)
        evaluations.append((
            int(side),
            len(tiles),
            estimate_tiles_cost(tiles, side, steps, needs_generation),
        ))
    best_cost = min(cost for _, _, cost in evaluations)
    best_side = max(
        side for side, _, cost in evaluations if cost <= best_cost * 1.02
    )
    return best_side, evaluations


def pad_for_gpu(
    image: Image.Image, mask: Image.Image, width: int, height: int
) -> tuple[Image.Image, Image.Image]:
    native_width, native_height = image.size
    pad_width, pad_height = width - native_width, height - native_height
    if pad_width < 0 or pad_height < 0:
        raise ValueError(
            "Les dimensions GPU doivent être supérieures aux dimensions natives."
        )
    if pad_width == 0 and pad_height == 0:
        return image.copy(), mask.convert("L").copy()
    padded_image = np.pad(
        np.asarray(image.convert("RGB"), dtype=np.uint8),
        ((0, pad_height), (0, pad_width), (0, 0)),
        mode="edge",
    )
    padded_mask = np.pad(
        np.asarray(mask.convert("L"), dtype=np.uint8),
        ((0, pad_height), (0, pad_width)),
        mode="constant",
        constant_values=0,
    )
    return (
        Image.fromarray(padded_image, mode="RGB"),
        Image.fromarray(padded_mask, mode="L"),
    )
