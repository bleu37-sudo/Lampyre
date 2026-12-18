import numpy as np
from PIL import Image, ImageDraw, ImageFilter


MASK_GRID_MAX_SIDE = 160
MIN_CONTEXT_SIDE = 512
SMART_CROP_AREA_RATIO = 0.55
OVERLAY_IMAGE_WEIGHT = 0.45
OVERLAY_HIGHLIGHT_WEIGHT = 0.55


def find_mask_component_boxes(
    binary_mask_l: Image.Image,
    orig_w: int,
    orig_h: int,
) -> list[tuple[int, int, int, int]]:
    scale = min(1.0, MASK_GRID_MAX_SIDE / float(max(orig_w, orig_h)))
    grid_w = max(1, int(round(orig_w * scale)))
    grid_h = max(1, int(round(orig_h * scale)))
    small = np.array(
        binary_mask_l.resize((grid_w, grid_h), Image.Resampling.BOX),
        dtype=np.uint8,
    ) > 0
    if not np.any(small):
        return []

    visited = np.zeros_like(small, dtype=bool)
    boxes = []
    ys, xs = np.nonzero(small)
    for start_y, start_x in zip(ys.tolist(), xs.tolist()):
        if visited[start_y, start_x]:
            continue
        stack = [(start_y, start_x)]
        visited[start_y, start_x] = True
        min_y = max_y = start_y
        min_x = max_x = start_x
        while stack:
            y, x = stack.pop()
            min_y, max_y = min(min_y, y), max(max_y, y)
            min_x, max_x = min(min_x, x), max(max_x, x)
            for next_y, next_x in ((y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)):
                if (
                    0 <= next_y < grid_h
                    and 0 <= next_x < grid_w
                    and small[next_y, next_x]
                    and not visited[next_y, next_x]
                ):
                    visited[next_y, next_x] = True
                    stack.append((next_y, next_x))
        boxes.append(
            (
                max(0, int(np.floor(min_x / scale)) - 2),
                max(0, int(np.floor(min_y / scale)) - 2),
                min(orig_w, int(np.ceil((max_x + 1) / scale)) + 2),
                min(orig_h, int(np.ceil((max_y + 1) / scale)) + 2),
            )
        )
    return boxes


def expand_mask_box(
    bbox: tuple[int, int, int, int],
    orig_w: int,
    orig_h: int,
    padding: int,
    feather_px: int,
) -> tuple[int, int, int, int]:
    mask_x0, mask_y0, mask_x1, mask_y1 = bbox
    mask_w = max(1, mask_x1 - mask_x0)
    mask_h = max(1, mask_y1 - mask_y0)
    pad = max(24, int(padding), int(feather_px) * 2)
    dynamic_pad_x = max(pad, int(mask_w * 0.30))
    dynamic_pad_y = max(pad, int(mask_h * 0.30))
    x0 = max(0, mask_x0 - dynamic_pad_x)
    y0 = max(0, mask_y0 - dynamic_pad_y)
    x1 = min(orig_w, mask_x1 + dynamic_pad_x)
    y1 = min(orig_h, mask_y1 + dynamic_pad_y)

    minimum = min(MIN_CONTEXT_SIDE, orig_w, orig_h)
    if x1 - x0 < minimum:
        x0 = max(0, x0 - (minimum - (x1 - x0)) // 2)
        x1 = min(orig_w, x0 + minimum)
        x0 = max(0, x1 - minimum)
    if y1 - y0 < minimum:
        y0 = max(0, y0 - (minimum - (y1 - y0)) // 2)
        y1 = min(orig_h, y0 + minimum)
        y0 = max(0, y1 - minimum)
    return int(x0), int(y0), int(x1), int(y1)


def merge_overlapping_boxes(
    boxes: list[tuple[int, int, int, int]], margin: int = 16
) -> list[tuple[int, int, int, int]]:
    merged = list(boxes)
    changed = True
    while changed:
        changed = False
        output = []
        while merged:
            x0, y0, x1, y1 = merged.pop(0)
            index = 0
            while index < len(merged):
                other_x0, other_y0, other_x1, other_y1 = merged[index]
                if not (
                    x1 + margin < other_x0
                    or other_x1 + margin < x0
                    or y1 + margin < other_y0
                    or other_y1 + margin < y0
                ):
                    x0 = min(x0, other_x0)
                    y0 = min(y0, other_y0)
                    x1 = max(x1, other_x1)
                    y1 = max(y1, other_y1)
                    merged.pop(index)
                    changed = True
                else:
                    index += 1
            output.append((x0, y0, x1, y1))
        merged = output
    return merged


def compute_smart_crop_boxes(
    orig_w: int,
    orig_h: int,
    mask_l: Image.Image,
    has_mask_pixels: bool,
    padding: int,
    feather_px: int = 12,
) -> tuple[list[tuple[int, int, int, int]], bool]:
    if not has_mask_pixels:
        return [(0, 0, orig_w, orig_h)], False
    binary_mask = mask_l.point(lambda value: 255 if value >= 128 else 0)
    union_bbox = binary_mask.getbbox()
    if not union_bbox:
        return [(0, 0, orig_w, orig_h)], False
    union_crop = expand_mask_box(
        union_bbox, orig_w, orig_h, padding, feather_px
    )
    union_area = max(1, (union_crop[2] - union_crop[0]) * (union_crop[3] - union_crop[1]))
    component_boxes = find_mask_component_boxes(binary_mask, orig_w, orig_h)
    if 1 < len(component_boxes) <= 4:
        expanded = [
            expand_mask_box(box, orig_w, orig_h, padding, feather_px)
            for box in component_boxes
        ]
        merged = merge_overlapping_boxes(expanded, margin=24)
        if 1 < len(merged) <= 4:
            total_area = sum(
                max(1, (x1 - x0) * (y1 - y0))
                for x0, y0, x1, y1 in merged
            )
            if total_area < union_area * SMART_CROP_AREA_RATIO:
                return merged, True
    if union_area / max(1, orig_w * orig_h) > 0.92:
        return [(0, 0, orig_w, orig_h)], False
    return [union_crop], True


def build_masked_overlay(
    image: Image.Image, mask: Image.Image
) -> Image.Image:
    image_array = np.asarray(image.convert("RGB"), dtype=np.uint8)
    selected = np.asarray(mask.convert("L"), dtype=np.uint8) > 127
    if not np.any(selected):
        return image.convert("RGB")
    highlight = np.zeros_like(image_array)
    highlight[..., 0] = 255
    highlight[..., 1] = 40
    highlight[..., 2] = 40
    blended = image_array.copy()
    blended[selected] = np.rint(
        OVERLAY_IMAGE_WEIGHT * image_array[selected]
        + OVERLAY_HIGHLIGHT_WEIGHT * highlight[selected]
    ).astype(np.uint8)
    output = Image.fromarray(blended, mode="RGB")
    mask_image = Image.fromarray(
        selected.astype(np.uint8) * 255, mode="L"
    )
    bbox = mask_image.getbbox()
    if bbox:
        ImageDraw.Draw(output).rectangle(
            bbox, outline=(255, 60, 60), width=2
        )
    return output


def _taper_interior_crop_edges(
    alpha: np.ndarray,
    crop_box: tuple[int, int, int, int],
    image_size: tuple[int, int],
    ramp_px: int,
) -> None:
    """Annule l'alpha en continu sur les bords du crop internes à l'image.

    Le flou gaussien du fondu n'est nul qu'au-delà de ~3σ alors que la marge
    du crop n'en garantit que 2 : sans rampe, l'alpha résiduel serait coupé
    net au bord du crop (rectangle visible avec un grand fondu).
    """
    x0, y0, x1, y1 = crop_box
    height, width = alpha.shape
    image_w, image_h = image_size
    for axis, length, at_start, at_end in (
        (1, width, x0 > 0, x1 < image_w),
        (0, height, y0 > 0, y1 < image_h),
    ):
        if not (at_start or at_end):
            continue
        ramp = max(1, min(int(ramp_px), length // 4))
        window = np.ones(length, dtype=np.float32)
        edge = np.arange(ramp, dtype=np.float32) / float(ramp)
        if at_start:
            window[:ramp] = np.minimum(window[:ramp], edge)
        if at_end:
            window[-ramp:] = np.minimum(window[-ramp:], edge[::-1])
        alpha *= window[None, :] if axis == 1 else window[:, None]


def paste_back_seamlessly(
    full_image: Image.Image,
    edited_patch: Image.Image,
    crop_box: tuple[int, int, int, int],
    mask_crop: Image.Image,
    feather_px: int,
) -> Image.Image:
    x0, y0, x1, y1 = crop_box
    width, height = max(1, x1 - x0), max(1, y1 - y0)
    patch = edited_patch.convert("RGB").resize(
        (width, height), Image.Resampling.LANCZOS
    )
    base = full_image.crop(crop_box).convert("RGB")
    resized_mask = mask_crop.convert("L").resize(
        (width, height), Image.Resampling.BILINEAR
    )
    binary = (np.asarray(resized_mask, dtype=np.float32) > 127.0) * 255.0
    alpha = Image.fromarray(binary.astype(np.uint8), mode="L")
    alpha = alpha.filter(ImageFilter.MaxFilter(3)).filter(
        ImageFilter.GaussianBlur(radius=max(1, int(feather_px)))
    )
    alpha_array = np.asarray(alpha, dtype=np.float32) / 255.0
    _taper_interior_crop_edges(
        alpha_array, crop_box, full_image.size, max(1, int(feather_px))
    )
    alpha_array = alpha_array[..., None]
    merged = np.rint(
        np.asarray(patch, dtype=np.float32) * alpha_array
        + np.asarray(base, dtype=np.float32) * (1.0 - alpha_array)
    ).clip(0, 255).astype(np.uint8)
    output = full_image.copy()
    output.paste(Image.fromarray(merged, mode="RGB"), (x0, y0))
    return output
