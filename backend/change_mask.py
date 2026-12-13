from dataclasses import dataclass
from typing import Any

import numpy as np
from PIL import Image, ImageFilter


@dataclass(frozen=True)
class ChangeMasks:
    selection: Image.Image
    alpha: Image.Image
    raw: Image.Image
    stats: dict[str, Any]


def _sample_colour_offset(
    reference: Image.Image,
    edited: Image.Image,
) -> np.ndarray:
    sample_size = (
        max(1, min(256, reference.width)),
        max(1, min(256, reference.height)),
    )
    reference_sample = np.asarray(
        reference.resize(sample_size, Image.Resampling.BILINEAR).convert("RGB"),
        dtype=np.int16,
    )
    edited_sample = np.asarray(
        edited.resize(sample_size, Image.Resampling.BILINEAR).convert("RGB"),
        dtype=np.int16,
    )
    median_offset = np.median(
        edited_sample - reference_sample, axis=(0, 1)
    ).astype(np.float32)
    return np.clip(median_offset, -8.0, 8.0)


def compute_change_masks(
    original: Image.Image,
    edited: Image.Image,
    *,
    diff_threshold: float = 24.0,
    dilation_px: int = 16,
    feather_px: int = 20,
    strip_height: int = 256,
    comparison_reference: Image.Image | None = None,
    selection_limit: Image.Image | None = None,
) -> ChangeMasks:
    if original.size != edited.size:
        raise ValueError(
            f"Dimensions de comparaison incohérentes: {original.size} != {edited.size}."
        )
    reference_src = (
        comparison_reference if comparison_reference is not None else original
    )
    reference = (
        reference_src if reference_src.mode == "RGB" else reference_src.convert("RGB")
    )
    if reference.size != original.size:
        raise ValueError("L'image de référence doit avoir les dimensions HR.")
    if selection_limit is not None and selection_limit.size != original.size:
        raise ValueError("Le masque de sélection doit avoir les dimensions HR.")
    limit_l = (
        None
        if selection_limit is None
        else (
            selection_limit
            if selection_limit.mode == "L"
            else selection_limit.convert("L")
        )
    )
    edited_rgb = edited if edited.mode == "RGB" else edited.convert("RGB")
    colour_offset = _sample_colour_offset(reference, edited_rgb)
    raw = Image.new("L", original.size, 0)
    changed_pixels = 0
    maximum_delta = 0.0
    threshold = max(0.0, min(255.0, float(diff_threshold)))

    for y0 in range(0, original.height, max(1, int(strip_height))):
        y1 = min(original.height, y0 + max(1, int(strip_height)))
        reference_strip = np.asarray(
            reference.crop((0, y0, original.width, y1)),
            dtype=np.int16,
        )
        edited_strip = np.asarray(
            edited_rgb.crop((0, y0, original.width, y1)),
            dtype=np.int16,
        )
        delta = np.abs(
            edited_strip.astype(np.float32)
            - reference_strip.astype(np.float32)
            - colour_offset[None, None, :]
        )
        strength = np.max(delta, axis=2)
        changed = strength >= max(threshold, 1e-6)
        if limit_l is not None:
            limit_strip = np.asarray(
                limit_l.crop((0, y0, original.width, y1)), dtype=np.uint8
            )
            changed &= limit_strip > 127
        changed_pixels += int(changed.sum())
        if strength.size:
            maximum_delta = max(maximum_delta, float(strength.max()))
        raw.paste(
            Image.fromarray(changed.astype(np.uint8) * 255, mode="L"),
            (0, y0),
        )

    selection = raw
    dilation = max(0, int(dilation_px))
    if dilation:
        selection = selection.filter(ImageFilter.MaxFilter(dilation * 2 + 1))
    alpha = selection
    feather = max(0, int(feather_px))
    if feather:
        alpha = alpha.filter(ImageFilter.GaussianBlur(radius=feather))
    total_pixels = max(1, original.width * original.height)
    stats = {
        "colour_offset": [round(float(value), 2) for value in colour_offset],
        "changed_pixels": changed_pixels,
        "raw_coverage": changed_pixels / float(total_pixels),
        "selection_bbox": selection.getbbox(),
        "alpha_bbox": alpha.getbbox(),
        "diff_threshold": threshold,
        "dilation_px": dilation,
        "feather_px": feather,
        "maximum_delta": round(maximum_delta, 2),
        "limited_to_user_mask": limit_l is not None,
    }
    return ChangeMasks(selection=selection, alpha=alpha, raw=raw, stats=stats)
