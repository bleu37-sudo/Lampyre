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


RECOMMENDED_PROPOSAL_ID = "balanced"
COARSE_DIFF_DIVISOR = 256.0
FILL_SIGMA_STEPS = (1.0, 3.0, 9.0, 27.0)
TEXTURE_SCORE_GAIN = 4.0
# Un pixel net (énergie de détail moyenne ≥ 4 niveaux) resté identique à la
# passe globale (écart < 30 % du seuil) n'est jamais remplacé par la dilatation.
PROTECT_SCORE_RATIO = 0.3
PROTECT_SHARPNESS = 4.0
TONE_CORRECTION_LIMIT = 12.0
CHANGE_WEIGHT_LOW = 0.5
CHANGE_WEIGHT_HIGH = 1.5
# Raccords sur surface continue (peau, ciel) entre une zone reprise de la
# passe globale et une zone gardée d'origine : propagation guidée par les
# contours (portée 8 % du côté de la passe), arrêtée par tout contour
# dépassant 3× le gradient médian de l'image.
SEAM_SPATIAL_RATIO = 0.08
SEAM_RANGE = 12.0
SEAM_EDGE_MULTIPLIER = 3.0
SEAM_BAND_PX = 2
SEAM_LIMIT_MARGIN_PX = 3
SEAM_SMOOTH_GRADIENT = 3.0
SEAM_INTERIOR_WEIGHT = 0.01
SEAM_MIN_SIDE = 16


def recommended_proposal_index(proposals: list[Any]) -> int:
    """Index unique de la proposition recommandée (par identifiant)."""
    for index, proposal in enumerate(proposals):
        proposal_id = (
            proposal.get("id") if isinstance(proposal, dict)
            else getattr(proposal, "id", None)
        )
        if proposal_id == RECOMMENDED_PROPOSAL_ID:
            return index
    return 0 if not proposals else min(1, len(proposals) - 1)


def coarse_diff_radius(size: tuple[int, int]) -> float:
    return max(1.0, min(size) / COARSE_DIFF_DIVISOR)


def _texture_energy(luma: np.ndarray, radius: float) -> np.ndarray:
    high = luma - gaussian_blur_array(luma, 1.0)
    return np.sqrt(np.maximum(gaussian_blur_array(high * high, 2.0 * radius), 0.0))


def _luma_array(rgb: np.ndarray) -> np.ndarray:
    return (
        rgb[..., 0] * 0.299 + rgb[..., 1] * 0.587 + rgb[..., 2] * 0.114
    ).astype(np.float32)


def _box_blur(array: np.ndarray, radius: int) -> np.ndarray:
    out = array.astype(np.float32, copy=False)
    if radius <= 0:
        return out
    width = 2 * radius + 1
    for axis in (0, 1):
        length = out.shape[axis]
        pad = [(0, 0)] * out.ndim
        if radius <= 4:
            pad[axis] = (radius, radius)
            padded = np.pad(out, pad, mode="edge")
            total = np.zeros_like(out)
            for offset in range(width):
                window = [slice(None)] * out.ndim
                window[axis] = slice(offset, offset + length)
                total += padded[tuple(window)]
            out = total / np.float32(width)
            continue
        pad[axis] = (radius + 1, radius)
        cumulative = np.cumsum(
            np.pad(out, pad, mode="edge"), axis=axis, dtype=np.float32
        )
        upper = [slice(None)] * out.ndim
        lower = [slice(None)] * out.ndim
        upper[axis] = slice(width, width + length)
        lower[axis] = slice(0, length)
        out = (
            cumulative[tuple(upper)] - cumulative[tuple(lower)]
        ) / np.float32(width)
    return out


def gaussian_blur_array(array: np.ndarray, sigma: float) -> np.ndarray:
    """Flou gaussien approché (trois flous boîte) sur tableau float."""
    if sigma <= 0.0:
        return array.astype(np.float32, copy=False)
    if sigma < 1.0:
        # Noyau 3 points [a, 1-2a, a] de même variance que la gaussienne.
        side = np.float32(sigma * sigma / 2.0)
        out = array.astype(np.float32, copy=False)
        for axis in (0, 1):
            pad = [(0, 0)] * out.ndim
            pad[axis] = (1, 1)
            padded = np.pad(out, pad, mode="edge")
            length = out.shape[axis]
            before = [slice(None)] * out.ndim
            centre = [slice(None)] * out.ndim
            after = [slice(None)] * out.ndim
            before[axis] = slice(0, length)
            centre[axis] = slice(1, length + 1)
            after[axis] = slice(2, length + 2)
            out = (
                padded[tuple(centre)] * (np.float32(1.0) - 2 * side)
                + (padded[tuple(before)] + padded[tuple(after)]) * side
            )
        return out
    radius = max(1, int(round((np.sqrt(4.0 * sigma * sigma + 1.0) - 1.0) / 2.0)))
    out = array.astype(np.float32, copy=False)
    for _ in range(3):
        out = _box_blur(out, radius)
    return out


def normalized_fill(
    values: np.ndarray,
    weights: np.ndarray,
    base_sigma: float,
) -> np.ndarray:
    """Interpole des valeurs connues (poids > 0) vers les zones inconnues.

    Convolution normalisée multi-échelle : purement déterministe, elle ne peut
    produire que des transitions lisses issues du voisinage.
    """
    weights = np.clip(weights.astype(np.float32, copy=False), 0.0, 1.0)
    expand = (lambda arr: arr[..., None]) if values.ndim == 3 else (lambda arr: arr)
    if float(weights.sum()) <= 1e-6:
        return np.zeros_like(values, dtype=np.float32)
    numerator = np.zeros_like(values, dtype=np.float32)
    denominator = np.zeros(weights.shape, dtype=np.float32)
    weighted = values.astype(np.float32) * expand(weights)
    for factor in FILL_SIGMA_STEPS:
        sigma = max(1.0, float(base_sigma) * factor)
        numerator += gaussian_blur_array(weighted, sigma)
        denominator += gaussian_blur_array(weights, sigma)
    fallback = (
        weighted.reshape(-1, values.shape[-1]).sum(axis=0)
        if values.ndim == 3 else weighted.sum()
    ) / max(1e-6, float(weights.sum()))
    filled = numerator / np.maximum(expand(denominator), 1e-6)
    missing = denominator <= 1e-4
    if np.any(missing):
        filled[missing] = fallback
    return filled


def _erode_binary(mask_bool: np.ndarray, radius: int) -> np.ndarray:
    if radius <= 0 or not mask_bool.any():
        return mask_bool
    padded = np.pad(~mask_bool, radius + 1, mode="constant", constant_values=False)
    return ~_dilate_binary(padded, radius)[radius + 1:-radius - 1, radius + 1:-radius - 1]


def _label_components(mask_bool: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
    height, width = mask_bool.shape
    visited = np.zeros_like(mask_bool, dtype=bool)
    components = []
    for start_y, start_x in zip(*np.nonzero(mask_bool)):
        if visited[start_y, start_x]:
            continue
        stack = [(int(start_y), int(start_x))]
        visited[start_y, start_x] = True
        ys: list[int] = []
        xs: list[int] = []
        while stack:
            y, x = stack.pop()
            ys.append(y)
            xs.append(x)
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
        components.append((np.asarray(ys), np.asarray(xs)))
    return components


def _fill_component_holes(mask_bool: np.ndarray) -> np.ndarray:
    """Comble les trous enclos de chaque composante, sans rectangle englobant."""
    result = mask_bool.copy()
    for ys, xs in _label_components(mask_bool):
        y0, y1 = int(ys.min()), int(ys.max()) + 1
        x0, x1 = int(xs.min()), int(xs.max()) + 1
        component = np.zeros((y1 - y0, x1 - x0), dtype=bool)
        component[ys - y0, xs - x0] = True
        left = np.maximum.accumulate(component, axis=1)
        right = np.maximum.accumulate(component[:, ::-1], axis=1)[:, ::-1]
        top = np.maximum.accumulate(component, axis=0)
        bottom = np.maximum.accumulate(component[::-1], axis=0)[::-1]
        result[y0:y1, x0:x1] |= left & right & top & bottom
    return result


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
    close_radius: int = 0,
    protected: np.ndarray | None = None,
) -> ChangeMasks:
    raw = Image.fromarray(raw_bool.astype(np.uint8) * 255, mode="L")
    # Chaque région détectée garde sa propre forme : un rectangle englobant
    # unique engloberait les sujets intacts situés entre deux changements.
    shaped = raw_bool
    if close_radius > 0 and shaped.any():
        shaped = _erode_binary(
            _dilate_binary(shaped, close_radius), close_radius
        ) | shaped
    if shaped.any():
        shaped = _fill_component_holes(shaped)
    shaped_image = Image.fromarray(shaped.astype(np.uint8) * 255, mode="L")
    selection = _dilate_mask_image(shaped_image, max(0, int(dilation_px)))
    keep = None
    if protected is not None and protected.any():
        # La dilatation et le fondu ne doivent pas déborder sur un contenu net
        # resté identique (bord d'une personne voisine) : l'agrandissement de
        # la passe globale y remplacerait l'original par une version floue.
        keep = ~(np.asarray(protected, dtype=bool) & ~raw_bool)
        selection = Image.fromarray(
            ((np.asarray(selection, dtype=np.uint8) > 127) & keep).astype(np.uint8)
            * 255,
            mode="L",
        )
    if feather_px > 0:
        alpha_source = _dilate_mask_image(selection, max(0, int(feather_px)))
        alpha = alpha_source.filter(
            ImageFilter.GaussianBlur(radius=max(1.0, feather_px * 0.6))
        )
        if keep is not None:
            soft_keep = gaussian_blur_array(keep.astype(np.float32), 1.0)
            alpha = Image.fromarray(
                np.rint(
                    np.asarray(alpha, dtype=np.float32)
                    * np.maximum(soft_keep, raw_bool.astype(np.float32))
                ).astype(np.uint8),
                mode="L",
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
    # Comparaison à basse fréquence : une passe globale FIBO redessine souvent
    # les textures fines des sujets intacts (tissus, cheveux) sans les modifier
    # réellement ; seuls les changements de couleur/forme à l'échelle de la
    # scène doivent piloter le masque automatique.
    coarse_radius = coarse_diff_radius(source.size)
    source_array = gaussian_blur_array(
        np.asarray(source_rgb, dtype=np.float32), coarse_radius
    )
    edited_array = gaussian_blur_array(
        np.asarray(edited_rgb, dtype=np.float32), coarse_radius
    )
    channel_offset = np.median(
        edited_array - source_array, axis=(0, 1)
    ).astype(np.float32)
    channel_offset = np.clip(channel_offset, -8.0, 8.0)
    residual = edited_array - source_array - channel_offset[None, None, :]
    score = np.max(np.abs(residual), axis=2)
    # Énergie de texture locale : un vrai changement de contraste ou de
    # matière la modifie fortement, un simple redessin FIBO presque pas.
    source_luma_full = np.asarray(source_rgb.convert("L"), dtype=np.float32)
    edited_luma_full = np.asarray(edited_rgb.convert("L"), dtype=np.float32)
    texture_strength = np.abs(
        _texture_energy(edited_luma_full, coarse_radius)
        - _texture_energy(source_luma_full, coarse_radius)
    )
    score = np.maximum(score, TEXTURE_SCORE_GAIN * texture_strength)
    allowed = None
    if selection_limit is not None:
        if selection_limit.size != source.size:
            raise ValueError("Le masque de sélection doit avoir les dimensions comparées.")
        allowed = np.asarray(selection_limit.convert("L"), dtype=np.uint8) > 127
        score = np.where(allowed, score, 0.0)

    noise_sample = score[allowed] if allowed is not None else score.ravel()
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
    # Netteté locale de l'original : une passe globale redessine les sujets
    # nets (tissus, cheveux) avec de légers écarts ; ces zones exigent un
    # changement nettement plus fort pour entrer dans le masque automatique.
    source_luma = source_luma_full
    sharpness = gaussian_blur_array(
        np.abs(source_luma - gaussian_blur_array(source_luma, 1.0)),
        2.0 * coarse_radius,
    )
    protected = (score < PROTECT_SCORE_RATIO * base_threshold) & (
        sharpness >= PROTECT_SHARPNESS
    )
    profiles = (
        ("precise", "Précis", 1.0, 4.5, 92.0, 1.20, 1, 4, 0.16, 0.82, 1.8),
        ("balanced", "Équilibré", 0.7, 2.8, 86.0, 0.70, 2, 0, 0.0, 1.0, 1.6),
        ("context", "Avec contexte", 0.15, 0.8, 76.0, 0.35, 3, 0, 0.0, 1.0, 1.2),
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
        core_ratio,
    ) in profiles:
        percentile_threshold = (
            float(np.percentile(noise_sample, percentile))
            if noise_sample.size
            else 0.0
        )
        # La part adaptative (bruit de fond) est plafonnée : si le changement
        # couvre l'essentiel de la zone analysée, ses propres valeurs ne
        # doivent pas devenir le « bruit » qui l'exclurait du masque.
        threshold = max(
            base_threshold * threshold_ratio,
            min(
                max(noise_median + noise_mad * mad_ratio, percentile_threshold),
                base_threshold * 2.0,
            ),
        )
        minimum_area = max(6, int(round(adaptive_area * area_ratio)))
        raw_bool = _clean_adaptive_components(
            score,
            threshold,
            minimum_area=minimum_area,
            bridge_radius=max(1, scale_radius + bridge_scale - 1),
        )
        if allowed is not None:
            raw_bool &= allowed
        rejected_components = 0
        if raw_bool.any():
            strong = np.zeros_like(raw_bool)
            for ys, xs in _label_components(raw_bool):
                required = max(threshold, base_threshold * (
                    core_ratio
                    + min(1.0, 0.05 * float(sharpness[ys, xs].mean()))
                ))
                if float(np.percentile(score[ys, xs], 98)) >= required:
                    strong[ys, xs] = True
                else:
                    rejected_components += 1
            raw_bool = strong
        if maximum_components > 0:
            raw_bool = _select_salient_components(
                raw_bool,
                score,
                maximum_components=maximum_components,
                minimum_relative_mass=minimum_relative_mass,
                target_cumulative_mass=target_cumulative_mass,
            )
        # Prolonge chaque région dans sa frange faible connexe (halo flou d'un
        # sujet supprimé) pour ne pas laisser de contour fantôme ; la frange ne
        # s'étend pas dans un sujet net simplement redessiné.
        fringe_reach = max(2, int(np.ceil(3.0 * coarse_radius)))
        weak = score >= base_threshold * 0.25 * (1.0 + 0.1 * sharpness)
        fringe_pixels = 0
        if raw_bool.any():
            before = int(raw_bool.sum())
            for _ in range(fringe_reach):
                grown = (_dilate_binary(raw_bool, 1) & weak) | raw_bool
                if np.array_equal(grown, raw_bool):
                    break
                raw_bool = grown
            fringe_pixels = int(raw_bool.sum()) - before
        masks = _build_masks_from_raw(
            raw_bool,
            source.size,
            dilation_px=max(
                int(dilation_px), int(np.ceil(2.5 * coarse_radius))
            ),
            feather_px=feather_px,
            close_radius=max(1, int(round(2.0 * coarse_radius))),
            protected=protected,
            stats={
                "method": "coarse_structural",
                "proposal": proposal_id,
                "colour_offset": [
                    round(float(value), 2) for value in channel_offset
                ],
                "coarse_radius": round(coarse_radius, 2),
                "fringe_pixels": fringe_pixels,
                "rejected_weak_components": rejected_components,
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


def edge_aware_filter(
    values: np.ndarray,
    cost_x: np.ndarray,
    cost_y: np.ndarray,
    sigma: float,
    iterations: int = 3,
) -> np.ndarray:
    """Filtre récursif à transformée de domaine (Gastal & Oliveira, 2011).

    ``cost_x``/``cost_y`` (≥ 1) allongent la distance entre pixels voisins :
    un contour coûteux arrête la diffusion. ``values`` est (H, W, C).
    """
    out = values.astype(np.float32, copy=True)
    for index in range(iterations):
        sigma_h = (
            float(sigma) * np.sqrt(3.0) * 2.0 ** (iterations - index - 1)
            / np.sqrt(4.0 ** iterations - 1.0)
        )
        decay = np.exp(-np.sqrt(2.0) / max(sigma_h, 1e-3))
        weight_x = np.power(decay, cost_x)[..., None].astype(np.float32)
        weight_y = np.power(decay, cost_y)[..., None].astype(np.float32)
        for x in range(1, out.shape[1]):
            out[:, x] += weight_x[:, x - 1] * (out[:, x - 1] - out[:, x])
        for x in range(out.shape[1] - 2, -1, -1):
            out[:, x] += weight_x[:, x] * (out[:, x + 1] - out[:, x])
        for y in range(1, out.shape[0]):
            out[y] += weight_y[y - 1] * (out[y - 1] - out[y])
        for y in range(out.shape[0] - 2, -1, -1):
            out[y] += weight_y[y] * (out[y + 1] - out[y])
    return out


def reconcile_false_seams(
    source: Image.Image,
    edited: Image.Image,
    alpha: np.ndarray,
    *,
    limit: np.ndarray | None = None,
    max_drift: float = 48.0,
) -> tuple[Image.Image, dict[str, Any]]:
    """Supprime les raccords de teinte sur une surface continue.

    Le masque de changements peut ne reprendre qu'une partie d'une même
    surface (visage dont la passe globale a dérivé de teinte) : chaque bord
    entre partie reprise et partie gardée d'origine qui traverse une zone sans
    contour devient une marche visible. L'écart mesuré juste à l'intérieur de
    ces bords est diffusé dans la partie reprise en suivant la surface et
    retranché ; un vrai contour (bord d'un objet recoloré, d'un bijou) arrête
    la diffusion, et un bord où la retouche se raccorde déjà (objet retiré sur
    un fond reproduit) n'apporte aucune correction. Les bords du masque peint
    sont des choix de l'utilisateur : ils ne sont pas corrigés.
    """
    source_array = np.asarray(source.convert("RGB"), dtype=np.float32)
    edited_array = np.asarray(edited.convert("RGB"), dtype=np.float32)
    height, width = alpha.shape
    if (
        source_array.shape[:2] != alpha.shape
        or edited_array.shape != source_array.shape
        or min(height, width) < SEAM_MIN_SIDE
    ):
        return edited.convert("RGB"), {"seams_reconciled": False}
    adopted = alpha >= 0.5
    kept = ~adopted
    if limit is not None:
        kept &= _erode_binary(np.asarray(limit, dtype=bool), SEAM_LIMIT_MARGIN_PX)
    band = _dilate_binary(kept, SEAM_BAND_PX) & adopted
    if not band.any():
        return edited.convert("RGB"), {"seams_reconciled": False}

    def gradient(array: np.ndarray) -> np.ndarray:
        rows, columns = np.gradient(gaussian_blur_array(_luma_array(array), 1.0))
        return np.hypot(rows, columns)

    band &= np.maximum(gradient(source_array), gradient(edited_array)) < SEAM_SMOOTH_GRADIENT
    difference = gaussian_blur_array(edited_array - source_array, 1.5)
    # Un écart franc au bord n'est pas une dérive de teinte mais une retouche
    # (recoloration) : il ne sert jamais de référence de raccord.
    band &= np.max(np.abs(difference), axis=2) < float(max_drift)
    if not band.any():
        return edited.convert("RGB"), {"seams_reconciled": False}
    guide = np.concatenate(
        (gaussian_blur_array(source_array, 1.5), gaussian_blur_array(edited_array, 1.5)),
        axis=2,
    )
    step_x = np.abs(np.diff(guide, axis=1)).sum(axis=2)
    step_y = np.abs(np.diff(guide, axis=0)).sum(axis=2)
    # Seuil relatif à l'image : modelé et grain de peau ne sont pas des
    # contours ; un bord d'objet l'est.
    edge_level = SEAM_EDGE_MULTIPLIER * float(
        np.median(np.concatenate((step_x.ravel(), step_y.ravel())))
    )
    spatial = SEAM_SPATIAL_RATIO * max(height, width)
    stretch = spatial / SEAM_RANGE
    cost_x = 1.0 + stretch * np.maximum(step_x - edge_level, 0.0)
    cost_y = 1.0 + stretch * np.maximum(step_y - edge_level, 0.0)
    del guide, step_x, step_y
    band_weight = band.astype(np.float32)
    filtered = edge_aware_filter(
        np.concatenate(
            (
                difference * band_weight[..., None],
                band_weight[..., None],
                adopted[..., None].astype(np.float32),
            ),
            axis=2,
        ),
        cost_x,
        cost_y,
        spatial,
    )
    # Normalisation par la masse reprise atteignable : loin de tout raccord
    # (intérieur d'un objet recoloré, isolé par ses contours), la
    # correction s'éteint au lieu d'être extrapolée.
    correction = filtered[..., :3] / np.maximum(
        filtered[..., 3] + SEAM_INTERIOR_WEIGHT * filtered[..., 4], 1e-6
    )[..., None]
    correction *= np.clip(alpha / 0.5, 0.0, 1.0)[..., None]
    corrected = np.clip(edited_array - correction, 0.0, 255.0)
    magnitude = np.max(np.abs(correction), axis=2)
    return (
        Image.fromarray(np.rint(corrected).astype(np.uint8), mode="RGB"),
        {
            "seams_reconciled": True,
            "seam_pixels": int(band.sum()),
            "seam_correction_p99": round(float(np.percentile(magnitude[adopted], 99)), 2)
            if adopted.any() else 0.0,
        },
    )


def match_low_frequency_tone(
    source: Image.Image,
    edited: Image.Image,
    changed: np.ndarray,
    *,
    sigma: float | None = None,
) -> tuple[Image.Image, dict[str, Any]]:
    """Recale la dérive de teinte basse fréquence de la passe globale.

    Le décalage mesuré hors des zones modifiées est interpolé à l'intérieur,
    ce qui supprime les raccords visibles sans toucher au contenu retouché.
    """
    if source.size != edited.size:
        raise ValueError("La correction de ton exige des images de même taille.")
    radius = coarse_diff_radius(source.size)
    sigma = float(sigma) if sigma is not None else 6.0 * radius
    source_array = np.asarray(source.convert("RGB"), dtype=np.float32)
    edited_array = np.asarray(edited.convert("RGB"), dtype=np.float32)
    protected = _dilate_binary(
        np.asarray(changed, dtype=bool), max(1, int(round(2.0 * radius)))
    )
    weights = (~protected).astype(np.float32)
    if float(weights.mean()) < 0.02:
        return edited.convert("RGB"), {"tone_correction": False}
    # Les contours nets (légèrement redessinés par la passe globale) donnent
    # des écarts trompeurs : ils pèsent peu dans l'estimation de la dérive.
    source_luma = _luma_array(source_array)
    edge_energy = gaussian_blur_array(
        np.abs(source_luma - gaussian_blur_array(source_luma, 1.0)), radius
    )
    weights *= 1.0 / (1.0 + (edge_energy / 3.0) ** 2)
    offset = gaussian_blur_array(source_array, radius) - gaussian_blur_array(
        edited_array, radius
    )
    correction = normalized_fill(offset, weights, sigma)
    # Seule une légère dérive est corrigée ; un écart franc hors sélection est
    # une retouche voulue (recolorisation), qu'il ne faut pas annuler.
    magnitude = np.max(np.abs(correction), axis=2, keepdims=True)
    correction *= np.clip(
        (2.0 * TONE_CORRECTION_LIMIT - magnitude) / TONE_CORRECTION_LIMIT,
        0.0,
        1.0,
    )
    corrected = np.clip(edited_array + correction, 0.0, 255.0)
    return (
        Image.fromarray(np.rint(corrected).astype(np.uint8), mode="RGB"),
        {
            "tone_correction": True,
            "tone_offset_mean": round(float(np.abs(correction).mean()), 2),
        },
    )


def change_weight_map(
    source: Image.Image,
    edited: Image.Image,
    *,
    diff_threshold: float,
) -> np.ndarray:
    """Poids 0..1 de remplacement par la passe globale.

    Là où l'original est net et que la passe globale ne l'a pas réellement
    modifié (contour d'une personne simplement redessiné), le poids tombe à 0 :
    l'original HR reste visible au lieu d'une version agrandie floue. En zone
    floue, le poids reste à 1 pour effacer tout le halo d'un sujet supprimé.
    """
    radius = coarse_diff_radius(source.size)
    source_array = np.asarray(source.convert("RGB"), dtype=np.float32)
    edited_array = np.asarray(edited.convert("RGB"), dtype=np.float32)
    change = np.max(
        np.abs(
            gaussian_blur_array(edited_array, 1.0)
            - gaussian_blur_array(source_array, 1.0)
        ),
        axis=2,
    )
    threshold = max(1.0, float(diff_threshold))
    weight = np.clip(
        (change - CHANGE_WEIGHT_LOW * threshold)
        / ((CHANGE_WEIGHT_HIGH - CHANGE_WEIGHT_LOW) * threshold),
        0.0,
        1.0,
    )
    # Les structures fines d'un objet retiré (rayons, câbles) restent couvertes
    # lorsqu'elles bordent un changement franc.
    strong = weight >= 0.999
    weight = np.maximum(
        weight,
        _dilate_binary(strong, max(1, int(round(2.0 * radius)))).astype(np.float32),
    )
    weight = gaussian_blur_array(weight, 1.0)
    luma = _luma_array(source_array)
    sharpness = gaussian_blur_array(
        np.abs(luma - gaussian_blur_array(luma, 1.0)), 2.0 * radius
    )
    sharp = np.clip(
        (sharpness - PROTECT_SHARPNESS * 0.5) / PROTECT_SHARPNESS, 0.0, 1.0
    )
    return np.clip(np.maximum(weight, 1.0 - sharp), 0.0, 1.0).astype(np.float32)
