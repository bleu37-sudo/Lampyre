import math

import numpy as np
from PIL import Image


PIXEL_ALIGNMENT = 16


def tile_axis_spans(
    length: int,
    tile_side: int,
    overlap_px: int,
    focus_center: float | None = None,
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
        x_focus = ((fx0 + fx1) / 2.0) - x0
        y_focus = ((fy0 + fy1) / 2.0) - y0
    x_spans = tile_axis_spans(
        x1 - x0, tile_side, overlap_px, focus_center=x_focus
    )
    y_spans = tile_axis_spans(
        y1 - y0, tile_side, overlap_px, focus_center=y_focus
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
