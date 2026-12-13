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


def _dilate_binary(mask_bool: np.ndarray, radius: int) -> np.ndarray:
    if radius <= 0 or not mask_bool.any():
        return mask_bool
    height, width = mask_bool.shape
    padded_h = np.pad(
        mask_bool.astype(np.int32),
        ((0, 0), (radius + 1, radius)),
        mode="constant",
    )
    cs_h = np.cumsum(padded_h, axis=1)
    horiz = (cs_h[:, 2 * radius + 1 :] - cs_h[:, :width]) > 0
    padded_v = np.pad(
        horiz.astype(np.int32),
        ((radius + 1, radius), (0, 0)),
        mode="constant",
    )
    cs_v = np.cumsum(padded_v, axis=0)
    return (cs_v[2 * radius + 1 :, :] - cs_v[:height, :]) > 0


def _dilate_mask_image(mask: Image.Image, radius: int) -> Image.Image:
    if radius <= 0:
        return mask
    bbox = mask.getbbox()
    if bbox is None:
        return mask
    x0 = max(0, bbox[0] - radius)
    y0 = max(0, bbox[1] - radius)
    x1 = min(mask.width, bbox[2] + radius)
    y1 = min(mask.height, bbox[3] + radius)
    crop_arr = np.asarray(mask.crop((x0, y0, x1, y1)), dtype=np.uint8) > 0
    dilated = _dilate_binary(crop_arr, radius)
    out = Image.new("L", mask.size, 0)
    out.paste(Image.fromarray(dilated.astype(np.uint8) * 255, mode="L"), (x0, y0))
    return out


def _extend_connected_fringe(
    core: Image.Image,
    weak: Image.Image,
    *,
    max_reach: int,
    step_radius: int = 2,
) -> tuple[Image.Image, int]:
    bbox = core.getbbox()
    if bbox is None or max_reach <= 0:
        return core, 0
    x0 = max(0, bbox[0] - max_reach)
    y0 = max(0, bbox[1] - max_reach)
    x1 = min(core.width, bbox[2] + max_reach)
    y1 = min(core.height, bbox[3] + max_reach)
    core_arr = np.asarray(core.crop((x0, y0, x1, y1)), dtype=np.uint8) > 0
    weak_arr = np.asarray(weak.crop((x0, y0, x1, y1)), dtype=np.uint8) > 0
    if not np.any(weak_arr & ~core_arr):
        return core, 0
    current = core_arr.copy()
    max_steps = max(1, (max_reach + step_radius - 1) // step_radius)
    for _ in range(max_steps):
        grown = (_dilate_binary(current, step_radius) & weak_arr) | current
        if np.array_equal(grown, current):
            break
        current = grown
    added = int(current.sum() - core_arr.sum())
    if added <= 0:
        return core, 0
    out = core.copy()
    out.paste(Image.fromarray(current.astype(np.uint8) * 255, mode="L"), (x0, y0))
    return out, added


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
    has_distinct_reference = (
        comparison_reference is not None and comparison_reference is not original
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
    original_rgb = (
        original
        if original.mode == "RGB"
        else original.convert("RGB")
    ) if has_distinct_reference else reference
    edited_rgb = edited if edited.mode == "RGB" else edited.convert("RGB")
    colour_offset = _sample_colour_offset(reference, edited_rgb)
    raw = Image.new("L", original.size, 0)
    weak = Image.new("L", original.size, 0)
    changed_pixels = 0
    maximum_delta = 0.0
    threshold = max(0.0, min(255.0, float(diff_threshold)))
    low_threshold = max(0.0, min(threshold, max(6.0, threshold * 0.35)))
    hr_ref_floor = max(0.0, min(threshold, max(3.5, threshold * 0.16)))
    effective_threshold = max(threshold, 1e-6)
    effective_low_threshold = max(low_threshold, 1e-6)
    effective_hr_ref_floor = max(hr_ref_floor, 1e-6)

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
        diff_ref = (
            edited_strip.astype(np.float32)
            - reference_strip.astype(np.float32)
            - colour_offset[None, None, :]
        )
        abs_diff_ref = np.abs(diff_ref)
        strength = np.max(abs_diff_ref, axis=2)
        changed = strength >= effective_threshold
        fringe = strength >= effective_low_threshold
        if has_distinct_reference and threshold > 0.0:
            original_strip = np.asarray(
                original_rgb.crop((0, y0, original.width, y1)),
                dtype=np.int16,
            )
            diff_hr = (
                edited_strip.astype(np.float32)
                - original_strip.astype(np.float32)
                - colour_offset[None, None, :]
            )
            # Capture thin HR details (e.g. eyelash tips) attenuated by the
            # downscaled reference when the HR and reference diffs agree in sign.
            hr_residual = np.any(
                (np.abs(diff_hr) >= effective_threshold)
                & (abs_diff_ref >= effective_hr_ref_floor)
                & ((diff_hr * diff_ref) > 0.0),
                axis=2,
            )
            fringe |= hr_residual
        if limit_l is not None:
            limit_strip = np.asarray(
                limit_l.crop((0, y0, original.width, y1)), dtype=np.uint8
            )
            allowed = limit_strip > 127
            changed &= allowed
            fringe &= allowed
        changed_pixels += int(changed.sum())
        if strength.size:
            maximum_delta = max(maximum_delta, float(strength.max()))
        raw.paste(
            Image.fromarray(changed.astype(np.uint8) * 255, mode="L"),
            (0, y0),
        )
        weak.paste(
            Image.fromarray(fringe.astype(np.uint8) * 255, mode="L"),
            (0, y0),
        )

    dilation = max(0, int(dilation_px))
    feather = max(0, int(feather_px))
    fringe_pixels = 0
    if threshold > 0.0:
        max_reach = min(96, max(32, dilation * 2, feather * 2))
        raw, fringe_pixels = _extend_connected_fringe(
            raw, weak, max_reach=max_reach
        )
        changed_pixels += fringe_pixels

    selection = _dilate_mask_image(raw, dilation)
    if feather:
        # Pad outward before blurring so changed thin structures keep ~100%
        # opacity while the transition outside selection stays smooth.
        alpha_source = _dilate_mask_image(selection, feather)
        alpha = alpha_source.filter(
            ImageFilter.GaussianBlur(radius=max(1.0, feather * 0.6))
        )
    else:
        alpha = selection
    total_pixels = max(1, original.width * original.height)
    stats = {
        "colour_offset": [round(float(value), 2) for value in colour_offset],
        "changed_pixels": changed_pixels,
        "fringe_pixels": fringe_pixels,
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
