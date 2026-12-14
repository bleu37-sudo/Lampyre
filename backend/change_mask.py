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


@dataclass(frozen=True)
class ChangeMaskProposal:
    id: str
    label: str
    masks: ChangeMasks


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


def _local_peak_support(mask_bool: np.ndarray, radius: int = 1) -> np.ndarray:
    height, width = mask_bool.shape
    side = 2 * radius + 1
    padded = np.pad(
        mask_bool.astype(np.int32),
        ((radius + 1, radius), (radius + 1, radius)),
        mode="constant",
    )
    integral = np.pad(np.cumsum(np.cumsum(padded, axis=0), axis=1), ((1, 0), (1, 0)))
    sums = (
        integral[side:side + height, side:side + width]
        - integral[side:side + height, :width]
        - integral[:height, side:side + width]
        + integral[:height, :width]
    )
    return sums >= max(2, side)


def _component_filter(
    mask_bool: np.ndarray,
    minimum_area: int,
    *,
    minimum_fill_ratio: float = 0.0,
) -> np.ndarray:
    height, width = mask_bool.shape
    visited = np.zeros_like(mask_bool, dtype=bool)
    kept = np.zeros_like(mask_bool, dtype=bool)
    for start_y, start_x in zip(*np.nonzero(mask_bool)):
        if visited[start_y, start_x]:
            continue
        stack = [(int(start_y), int(start_x))]
        component = []
        visited[start_y, start_x] = True
        while stack:
            y, x = stack.pop()
            component.append((y, x))
            for ny, nx in (
                (y - 1, x - 1), (y - 1, x), (y - 1, x + 1),
                (y, x - 1), (y, x + 1),
                (y + 1, x - 1), (y + 1, x), (y + 1, x + 1),
            ):
                if (
                    0 <= ny < height
                    and 0 <= nx < width
                    and mask_bool[ny, nx]
                    and not visited[ny, nx]
                ):
                    visited[ny, nx] = True
                    stack.append((ny, nx))
        if len(component) >= minimum_area:
            ys, xs = zip(*component)
            bbox_area = (
                (max(ys) - min(ys) + 1)
                * (max(xs) - min(xs) + 1)
            )
            if len(component) / max(1, bbox_area) < minimum_fill_ratio:
                continue
            kept[np.asarray(ys), np.asarray(xs)] = True
    return kept


def _clean_adaptive_components(
    score: np.ndarray,
    threshold: float,
    *,
    minimum_area: int,
    bridge_radius: int,
) -> np.ndarray:
    candidate = score >= threshold
    if not candidate.any():
        return candidate
    support = _dilate_binary(candidate, max(0, int(bridge_radius)))
    support = _component_filter(
        support,
        max(2, int(minimum_area)),
        minimum_fill_ratio=0.012,
    )
    cleaned = candidate & _dilate_binary(support, 1)
    return cleaned & _local_peak_support(cleaned, radius=1)


def _select_salient_components(
    mask_bool: np.ndarray,
    score: np.ndarray,
    *,
    maximum_components: int,
    minimum_relative_mass: float,
    target_cumulative_mass: float,
) -> np.ndarray:
    height, width = mask_bool.shape
    visited = np.zeros_like(mask_bool, dtype=bool)
    components: list[tuple[float, list[tuple[int, int]]]] = []
    for start_y, start_x in zip(*np.nonzero(mask_bool)):
        if visited[start_y, start_x]:
            continue
        stack = [(int(start_y), int(start_x))]
        pixels = []
        visited[start_y, start_x] = True
        while stack:
            y, x = stack.pop()
            pixels.append((y, x))
            for ny, nx in (
                (y - 1, x - 1), (y - 1, x), (y - 1, x + 1),
                (y, x - 1), (y, x + 1),
                (y + 1, x - 1), (y + 1, x), (y + 1, x + 1),
            ):
                if (
                    0 <= ny < height
                    and 0 <= nx < width
                    and mask_bool[ny, nx]
                    and not visited[ny, nx]
                ):
                    visited[ny, nx] = True
                    stack.append((ny, nx))
        if pixels:
            ys, xs = zip(*pixels)
            mass = float(score[np.asarray(ys), np.asarray(xs)].sum())
            components.append((mass, pixels))

    if not components:
        return mask_bool
    components.sort(key=lambda item: item[0], reverse=True)
    largest_mass = components[0][0]
    total_mass = sum(mass for mass, _ in components)
    selected_mass = 0.0
    selected: list[tuple[int, int]] = []
    for mass, pixels in components[:maximum_components]:
        if mass < largest_mass * minimum_relative_mass:
            break
        selected.extend(pixels)
        selected_mass += mass
        if selected_mass >= total_mass * target_cumulative_mass:
            break
    result = np.zeros_like(mask_bool, dtype=bool)
    if selected:
        ys, xs = zip(*selected)
        result[np.asarray(ys), np.asarray(xs)] = True
    return result


def _build_masks_from_raw(
    raw_bool: np.ndarray,
    size: tuple[int, int],
    *,
    dilation_px: int,
    feather_px: int,
    stats: dict[str, Any],
) -> ChangeMasks:
    raw = Image.fromarray(raw_bool.astype(np.uint8) * 255, mode="L")
    dilated = _dilate_mask_image(raw, max(0, int(dilation_px)))
    selection = Image.new("L", raw.size, 0)
    region_box = dilated.getbbox()
    if region_box is not None:
        selection.paste(255, region_box)
    if feather_px > 0:
        alpha_source = _dilate_mask_image(selection, max(0, int(feather_px)))
        alpha = alpha_source.filter(
            ImageFilter.GaussianBlur(radius=max(1.0, feather_px * 0.6))
        )
    else:
        alpha = selection
    total_pixels = max(1, size[0] * size[1])
    return ChangeMasks(
        selection=selection,
        alpha=alpha,
        raw=raw,
        stats={
            **stats,
            "changed_pixels": int(raw_bool.sum()),
            "raw_coverage": int(raw_bool.sum()) / float(total_pixels),
            "selection_bbox": selection.getbbox(),
            "alpha_bbox": alpha.getbbox(),
            "dilation_px": max(0, int(dilation_px)),
            "feather_px": max(0, int(feather_px)),
        },
    )


def compute_change_mask_proposals(
    source: Image.Image,
    edited: Image.Image,
    *,
    diff_threshold: float,
    dilation_px: int,
    feather_px: int,
    selection_limit: Image.Image | None = None,
) -> list[ChangeMaskProposal]:
    if source.size != edited.size:
        raise ValueError(
            f"Dimensions de comparaison incohérentes: {source.size} != {edited.size}."
        )
    source_rgb = source.convert("RGB")
    edited_rgb = edited.convert("RGB")
    source_array = np.asarray(source_rgb, dtype=np.float32)
    edited_array = np.asarray(edited_rgb, dtype=np.float32)
    channel_offset = np.median(
        edited_array - source_array, axis=(0, 1)
    ).astype(np.float32)
    channel_offset = np.clip(channel_offset, -8.0, 8.0)
    residual = edited_array - source_array - channel_offset[None, None, :]
    colour_strength = np.max(np.abs(residual), axis=2)

    source_luma = source_rgb.convert("L")
    edited_luma = edited_rgb.convert("L")
    source_low = np.asarray(
        source_luma.filter(ImageFilter.GaussianBlur(radius=1.5)),
        dtype=np.float32,
    )
    edited_low = np.asarray(
        edited_luma.filter(ImageFilter.GaussianBlur(radius=1.5)),
        dtype=np.float32,
    )
    coarse_strength = np.abs(
        (edited_low - source_low)
        - float(np.median(edited_low - source_low))
    )
    source_high = np.asarray(source_luma, dtype=np.float32) - source_low
    edited_high = np.asarray(edited_luma, dtype=np.float32) - edited_low
    structure_strength = np.abs(edited_high - source_high)
    score = (
        colour_strength * 0.55
        + coarse_strength * 0.75
        + structure_strength * 0.7
    )
    if selection_limit is not None:
        if selection_limit.size != source.size:
            raise ValueError("Le masque de sélection doit avoir les dimensions comparées.")
        allowed = np.asarray(selection_limit.convert("L"), dtype=np.uint8) > 127
        score = np.where(allowed, score, 0.0)

    noise_sample = score[score > 0]
    noise_median = float(np.median(noise_sample)) if noise_sample.size else 0.0
    noise_mad = (
        float(np.median(np.abs(noise_sample - noise_median)))
        if noise_sample.size
        else 0.0
    )
    base_threshold = max(1.0, min(255.0, float(diff_threshold)))
    image_pixels = max(1, source.width * source.height)
    adaptive_area = max(8, int(round(image_pixels * 0.00008)))
    scale_radius = max(1, int(round(min(source.size) / 384.0)))
    profiles = (
        ("precise", "Précis", 1.0, 4.5, 92.0, 1.20, 1, 4, 0.16, 0.82),
        ("balanced", "Équilibré", 0.7, 2.8, 86.0, 0.70, 2, 8, 0.07, 0.90),
        ("context", "Avec contexte", 0.15, 0.8, 76.0, 0.35, 3, 0, 0.0, 1.0),
    )
    proposals = []
    for (
        proposal_id,
        label,
        threshold_ratio,
        mad_ratio,
        percentile,
        area_ratio,
        bridge_scale,
        maximum_components,
        minimum_relative_mass,
        target_cumulative_mass,
    ) in profiles:
        percentile_threshold = (
            float(np.percentile(noise_sample, percentile))
            if noise_sample.size
            else 0.0
        )
        threshold = max(
            base_threshold * threshold_ratio,
            noise_median + noise_mad * mad_ratio,
            percentile_threshold,
        )
        minimum_area = max(6, int(round(adaptive_area * area_ratio)))
        raw_bool = _clean_adaptive_components(
            score,
            threshold,
            minimum_area=minimum_area,
            bridge_radius=max(1, scale_radius + bridge_scale - 1),
        )
        if selection_limit is not None:
            raw_bool &= allowed
        if maximum_components > 0:
            raw_bool = _select_salient_components(
                raw_bool,
                score,
                maximum_components=maximum_components,
                minimum_relative_mass=minimum_relative_mass,
                target_cumulative_mass=target_cumulative_mass,
            )
        masks = _build_masks_from_raw(
            raw_bool,
            source.size,
            dilation_px=dilation_px,
            feather_px=feather_px,
            stats={
                "method": "multiscale_structural",
                "proposal": proposal_id,
                "colour_offset": [
                    round(float(value), 2) for value in channel_offset
                ],
                "noise_median": round(noise_median, 2),
                "noise_mad": round(noise_mad, 2),
                "score_threshold": round(threshold, 2),
                "adaptive_minimum_area": minimum_area,
                "adaptive_bridge_radius": max(
                    1, scale_radius + bridge_scale - 1
                ),
                "score_percentile": percentile,
                "selected_component_limit": maximum_components,
                "maximum_score": round(float(score.max()), 2),
                "limited_to_user_mask": selection_limit is not None,
            },
        )
        proposals.append(ChangeMaskProposal(proposal_id, label, masks))
    return proposals


def compute_change_masks(
    original: Image.Image,
    edited: Image.Image,
    *,
    diff_threshold: float = 24.0,
    dilation_px: int = 16,
    feather_px: int = 20,
    fringe_reach_px: int | None = None,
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
    strength_map = Image.new("L", original.size, 0)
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
        comparison_strength = strength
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
            comparison_strength = np.maximum(
                strength,
                hr_residual.astype(np.float32) * effective_threshold,
            )
        if strength.size:
            maximum_delta = max(maximum_delta, float(comparison_strength.max()))
        strength_map.paste(
            Image.fromarray(
                np.clip(comparison_strength, 0.0, 255.0).astype(np.uint8),
                mode="L",
            ),
            (0, y0),
        )

    dilation = max(0, int(dilation_px))
    feather = max(0, int(feather_px))
    strength_array = np.asarray(strength_map, dtype=np.float32)
    smooth_strength = np.asarray(
        strength_map.filter(ImageFilter.GaussianBlur(radius=2.0)),
        dtype=np.float32,
    )
    strong = strength_array >= effective_threshold
    soft = strength_array >= effective_low_threshold
    coherent = _local_peak_support(soft, radius=1)
    spatial_support = smooth_strength >= effective_low_threshold
    changed = strong & (coherent | spatial_support)
    weak_changed = soft & (
        coherent
        | spatial_support
        | _dilate_binary(changed, 1)
    )
    if limit_l is not None:
        allowed = np.asarray(limit_l, dtype=np.uint8) > 127
        changed &= allowed
        weak_changed &= allowed

    raw = Image.fromarray(changed.astype(np.uint8) * 255, mode="L")
    weak = Image.fromarray(weak_changed.astype(np.uint8) * 255, mode="L")
    changed_pixels = int(changed.sum())
    fringe_pixels = 0
    if threshold > 0.0:
        max_reach = (
            min(96, max(32, dilation * 2, feather * 2))
            if fringe_reach_px is None
            else max(0, int(fringe_reach_px))
        )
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
        "fringe_reach_px": max_reach if threshold > 0.0 else 0,
        "maximum_delta": round(maximum_delta, 2),
        "limited_to_user_mask": limit_l is not None,
    }
    return ChangeMasks(selection=selection, alpha=alpha, raw=raw, stats=stats)
