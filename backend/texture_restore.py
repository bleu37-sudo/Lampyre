"""Détail natif dans la zone retouchée en VHR.

La passe globale est agrandie ×4 à ×8 : le détail fin (pores, poils, grain,
fibres, contours nets) a disparu et FIBO, qui ne voit que cet agrandissement,
ne le recrée pas. Chaque pixel de la zone active est traité selon une carte
« inchangé » ``u`` (1 = la passe globale a reproduit l'original) :

- **inchangé** : l'original est la vérité. Ses hautes fréquences sont rendues
  à leur place exacte ; les basses fréquences de la retouche (teinte recalée,
  halo effacé) sont conservées par une correction calculée sur l'inchangé
  seul, sans déborder du bord d'un objet retiré ;
- **déplacé ou déformé** (sourire, regard, tête qui pivote) : l'original est
  recalé sur la retouche par flux optique (``detail_alignment``) ; là où le
  recalage est sûr, son détail est rendu à sa nouvelle place, avec la même
  composition que l'inchangé ;
- **modifié** (contenu nouveau) : la micro-texture est empruntée à l'original
  intact voisin, par assemblage de blocs (« quilting ») :
  - chaque bloc emprunte au bloc de l'original le plus semblable alentour :
    même forme et teinte à basse fréquence, même niveau de détail que celui
    attendu à cet endroit, au plus près ;
  - il prolonge la texture déjà posée par ses voisins (coût de raccord) ;
  - sans source semblable, rien n'est ajouté ;
  - seule l'énergie manquante est ajoutée, plafonnée pixel par pixel au
    niveau attendu : un aplat ne reçoit pas de motif.
"""

import re
import unicodedata
from functools import lru_cache
from typing import Any, Callable

import numpy as np
from PIL import Image

from backend.change_mask import _dilate_binary, gaussian_blur_array, normalized_fill
from backend.detail_alignment import align_original

# FIBO lisse le grain même sans agrandissement : le détail natif est rendu
# dès que la passe travaille sous la résolution d'origine.
MIN_SCALE = 1.05
BLOCK = 64
OVERLAP = 16
STEP = BLOCK - OVERLAP
CELL = 8
COARSE_STRIDE = 16
TOP_K = 16
REFINE_RADIUS = 8
REFINE_STRIDE = 2
SEARCH_MIN_PX = 256
SEARCH_MAX_PX = 512
SEARCH_RATIO = 0.6
# Coûts en niveaux² (écart quadratique moyen de luminance basse fréquence,
# pente d'éclairage retirée ; la teinte moyenne est comparée à part).
TONE_COST = 0.5
DISTANCE_COST = 9.0
LEVEL_COST = 40.0
SEAM_COST = 20.0
# Pics isolés (cheveu, fibre, poussière) : pénalisés au-delà de ×1,5 le pic
# attendu, pour ne jamais semer un élément étranger dans la zone.
PEAK_COST = 80.0
PEAK_TOLERANCE = 1.5
PEAK_CELL = 16
PEAK_SIGMA = 2.0
LEVEL_SIGMA = 8.0
# Confiance d'un emprunt selon son coût : sans source vraiment semblable
# alentour (zone isolée), la micro-texture n'est pas ajoutée plutôt que
# d'importer une matière étrangère.
CONFIDENT_COST = 120.0
REJECT_COST = 260.0
# Niveau attendu selon la teinte : tranches de 8 niveaux, échantillons sur
# une grille 4×4, au moins 256 pixels par tranche.
TONE_BIN = 8.0
TONE_BINS = 32
TONE_SAMPLE_STEP = 4
TONE_MIN_SAMPLES = 256
LEVEL_GRID = 8
ALPHA_MIN = 0.004
# Le détail natif s'applique pleinement dès que la zone active pèse 5 %.
NATIVE_ALPHA_FULL = 0.05
CHANGED_MIN = 0.02
CANCEL_CHECK_BLOCKS = 64

# Demande de lissage : le détail natif ou emprunté annulerait la retouche.
# « flou(e) » est exclu : « supprime la personne floue » n'est pas un lissage.
SMOOTHING_PATTERN = re.compile(
    r"\b("
    r"liss(e|es|er|ez|age|ee|ees)|adouci(r|s|t|ssez|ssement)"
    r"|flout(e|er|ez|age)|debruit(e|er|ez|age)"
    r"|smooth(en|ens|ing|er|ed)?|soften(s|ing|ed)?|airbrush(es|ing|ed)?"
    r"|blur|denois(e|es|ing|ed)"
    r")\b"
)


def requests_smoothing(text: str | None) -> bool:
    """La demande de l'utilisateur vise-t-elle à lisser ou adoucir ?"""
    if not text:
        return False
    plain = "".join(
        char for char in unicodedata.normalize("NFKD", str(text).lower())
        if not unicodedata.combining(char)
    )
    return SMOOTHING_PATTERN.search(plain) is not None


def _luma(array: np.ndarray) -> np.ndarray:
    return (
        array[..., 0] * 0.299 + array[..., 1] * 0.587 + array[..., 2] * 0.114
    ).astype(np.float32)


def _local_rms(values: np.ndarray, sigma: float) -> np.ndarray:
    return np.sqrt(np.maximum(gaussian_blur_array(values * values, sigma), 0.0))


def _integral(values: np.ndarray, dtype: type = np.float64) -> np.ndarray:
    out = np.zeros((values.shape[0] + 1, values.shape[1] + 1), dtype=dtype)
    out[1:, 1:] = np.cumsum(np.cumsum(values, axis=0, dtype=dtype), axis=1)
    return out


def _box_sum(
    integral: np.ndarray, ys: np.ndarray, xs: np.ndarray, size: int
) -> np.ndarray:
    return (
        integral[ys + size, xs + size]
        - integral[ys, xs + size]
        - integral[ys + size, xs]
        + integral[ys, xs]
    )


def _descriptors(
    cell_integral: np.ndarray, ys: np.ndarray, xs: np.ndarray
) -> np.ndarray:
    """Moyennes de luminance basse fréquence sur une grille de cellules."""
    cells = BLOCK // CELL
    offsets = np.arange(cells) * CELL
    cy = np.broadcast_to(
        ys[:, None, None] + offsets[None, :, None], (len(ys), cells, cells)
    ).reshape(len(ys), -1)
    cx = np.broadcast_to(
        xs[:, None, None] + offsets[None, None, :], (len(xs), cells, cells)
    ).reshape(len(xs), -1)
    return (_box_sum(cell_integral, cy, cx, CELL) / float(CELL * CELL)).astype(
        np.float32
    )


def _structure(vectors: np.ndarray, side: int) -> tuple[np.ndarray, np.ndarray]:
    """Sépare d'un bloc aplati sa teinte moyenne et sa structure.

    La pente d'éclairage (plan) est retirée : un modelé doux n'a pas à être
    identique pour prêter sa micro-texture, un contour si.
    """
    basis = _plane_basis(side)
    coefficients = vectors @ basis
    residual = vectors - coefficients @ basis.T
    return residual.astype(np.float32), coefficients[:, 0] / float(side)


@lru_cache(maxsize=4)
def _plane_basis(side: int) -> np.ndarray:
    v, u = np.mgrid[0:side, 0:side].astype(np.float64)
    design = np.stack(
        (np.ones(side * side), u.ravel() - u.mean(), v.ravel() - v.mean()), axis=1
    )
    basis, _ = np.linalg.qr(design)
    if basis[0, 0] < 0:
        basis[:, 0] = -basis[:, 0]
    return basis.astype(np.float32)


def _gather(values: np.ndarray, ys: np.ndarray, xs: np.ndarray) -> np.ndarray:
    """Blocs BLOCK×BLOCK sous-échantillonnés ×2 aux positions données."""
    offsets = np.arange(0, BLOCK, 2)
    rows = ys[:, None] + offsets[None, :]
    cols = xs[:, None] + offsets[None, :]
    return values[rows[:, :, None], cols[:, None, :]]


def _window() -> np.ndarray:
    ramp = 0.5 - 0.5 * np.cos(np.pi * (np.arange(OVERLAP) + 0.5) / OVERLAP)
    line = np.ones(BLOCK, dtype=np.float32)
    line[:OVERLAP] = ramp
    line[-OVERLAP:] = ramp[::-1]
    return np.outer(line, line).astype(np.float32)


def _expected_level(level: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Niveau de micro-texture attendu, interpolé depuis le voisinage intact."""
    height, width = level.shape
    factor = LEVEL_GRID
    small_h, small_w = -(-height // factor), -(-width // factor)
    pad = ((0, small_h * factor - height), (0, small_w * factor - width))
    weights = np.pad(valid.astype(np.float32), pad).reshape(
        small_h, factor, small_w, factor
    ).mean(axis=(1, 3))
    sums = np.pad(level * valid, pad).reshape(
        small_h, factor, small_w, factor
    ).sum(axis=(1, 3))
    values = sums / np.maximum(weights * factor * factor, 1e-6)
    filled = normalized_fill(values, weights, 32.0 / factor)
    return np.asarray(
        Image.fromarray(filled.astype(np.float32), mode="F").resize(
            (width, height), Image.Resampling.BILINEAR
        ),
        dtype=np.float32,
    )


def _tone_expected_level(
    source_low: np.ndarray,
    source_level: np.ndarray,
    valid: np.ndarray,
    target_low: np.ndarray,
) -> np.ndarray:
    """Niveau de micro-texture typique de l'original à chaque teinte.

    Médiane par tranche de luminance basse fréquence sur l'intact de la
    région (robuste aux contours, minoritaires) ; tranche trop pauvre →
    interpolée depuis les tranches voisines. Sans échantillon : aucune
    contrainte.
    """
    step = TONE_SAMPLE_STEP
    tones = source_low[::step, ::step][valid[::step, ::step]]
    levels = source_level[::step, ::step][valid[::step, ::step]]
    if tones.size < TONE_MIN_SAMPLES:
        return np.full(target_low.shape, np.inf, dtype=np.float32)
    bins = np.clip((tones / TONE_BIN).astype(np.int32), 0, TONE_BINS - 1)
    order = np.argsort(bins, kind="stable")
    bins, levels = bins[order], levels[order]
    edges = np.searchsorted(bins, np.arange(TONE_BINS + 1))
    centers, medians = [], []
    for index in range(TONE_BINS):
        start, stop = edges[index], edges[index + 1]
        if stop - start >= TONE_MIN_SAMPLES:
            centers.append((index + 0.5) * TONE_BIN)
            medians.append(float(np.median(levels[start:stop])))
    if not centers:
        return np.full(target_low.shape, np.inf, dtype=np.float32)
    return np.interp(target_low, centers, medians).astype(np.float32)


def _peak_maps(
    detail_luma: np.ndarray, valid: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Pics de micro-texture par cellule : maximum couvrant un bloc depuis son
    coin, et pic attendu interpolé depuis les cellules intactes."""
    height, width = detail_luma.shape
    cell = PEAK_CELL
    cells_h, cells_w = -(-height // cell), -(-width // cell)
    pad = ((0, cells_h * cell - height), (0, cells_w * cell - width))
    local = np.pad(_local_rms(detail_luma, PEAK_SIGMA), pad)
    peaks = local.reshape(cells_h, cell, cells_w, cell).max(axis=(1, 3))
    clean = np.pad(valid, pad).reshape(cells_h, cell, cells_w, cell).all(axis=(1, 3))
    span = BLOCK // cell + 1
    padded = np.pad(peaks, ((0, span), (0, span)), mode="edge")
    block_max = np.lib.stride_tricks.sliding_window_view(
        padded, (span, span)
    )[:cells_h, :cells_w].max(axis=(2, 3))
    expected = normalized_fill(peaks, clean.astype(np.float32), 32.0 / cell)
    padded = np.pad(expected, ((0, span), (0, span)), mode="edge")
    expected_max = np.lib.stride_tricks.sliding_window_view(
        padded, (span, span)
    )[:cells_h, :cells_w].max(axis=(2, 3))
    return block_max.astype(np.float32), expected_max.astype(np.float32)


def _usable_blocks_exist(excluded: np.ndarray) -> bool:
    """Existe-t-il au moins un bloc source entièrement hors zone exclue ?"""
    height, width = excluded.shape
    if height < BLOCK or width < BLOCK:
        return False
    counts = _integral(excluded.astype(np.int32), np.int32)
    ys, xs = np.meshgrid(
        np.arange(0, height - BLOCK + 1, COARSE_STRIDE),
        np.arange(0, width - BLOCK + 1, COARSE_STRIDE),
        indexing="ij",
    )
    return bool(np.any(_box_sum(counts, ys.ravel(), xs.ravel(), BLOCK) == 0))


def _grid(start: int, stop: int, limit: int) -> np.ndarray:
    # Bornée des deux côtés : une zone collée au bord bas/droit ne doit
    # jamais placer un bloc hors de l'image.
    start = min(max(0, start), limit)
    stop = max(start, min(limit, stop))
    return np.unique(np.r_[np.arange(start, stop + 1, STEP), stop])


def _borrow_texture(
    original: np.ndarray,
    edited: np.ndarray,
    target_zone: np.ndarray,
    sigma: float,
    search_px: int,
    check_cancelled: Callable[[], None] | None = None,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]] | None:
    """Micro-texture empruntée et gain par pixel pour la zone modifiée."""
    height, width = target_zone.shape
    if height < BLOCK or width < BLOCK or not target_zone.any():
        return None
    zone = target_zone
    excluded = _dilate_binary(zone, int(np.ceil(2.0 * sigma)) + 2)
    # Aucune source possible (zone couvrant la région) : rien à emprunter,
    # sans allouer les cartes pleine région.
    if not _usable_blocks_exist(excluded):
        return None
    original_low = gaussian_blur_array(original, sigma)
    detail = original - original_low
    source_low = _luma(original_low)
    del original_low
    detail_luma = _luma(detail)
    edited_low = gaussian_blur_array(edited, sigma)
    target_low = _luma(edited_low)
    edited_detail_luma = _luma(edited - edited_low)
    del edited_low

    original_luma = _luma(original)
    # Les aplats et pixels écrêtés comptent pour « peu de texture attendue »
    # mais ne servent pas de source.
    forbidden = excluded | (original_luma <= 1.0) | (original_luma >= 254.0)
    del original_luma
    invalid_integral = _integral(forbidden.astype(np.int32), np.int32)
    source_level = _local_rms(detail_luma, LEVEL_SIGMA)
    level_integral = _integral(source_level)
    # Niveau attendu : interpolation spatiale, plafonnée par ce que l'original
    # montre à la même teinte (un aplat sombre voisin d'une trame sombre ne
    # reçoit pas la trame).
    expected_map = np.minimum(
        _expected_level(source_level, ~excluded),
        _tone_expected_level(source_low, source_level, ~excluded, target_low),
    )
    expected_integral = _integral(expected_map)
    del source_level
    block_peak, expected_peak = _peak_maps(detail_luma, ~forbidden)
    del forbidden
    peak_floor = np.log(PEAK_TOLERANCE)

    def peak_cost(
        py: np.ndarray, px: np.ndarray, ty: np.ndarray, tx: np.ndarray
    ) -> np.ndarray:
        ratio = block_peak[py // PEAK_CELL, px // PEAK_CELL] / np.maximum(
            expected_peak[ty // PEAK_CELL, tx // PEAK_CELL], 1e-3
        )
        excess = np.maximum(np.log(np.maximum(ratio, 1e-3)) - peak_floor, 0.0)
        return PEAK_COST * excess * excess

    def usable(ys: np.ndarray, xs: np.ndarray) -> np.ndarray:
        inside = (ys >= 0) & (xs >= 0) & (ys + BLOCK <= height) & (xs + BLOCK <= width)
        result = np.zeros(ys.shape, dtype=bool)
        if inside.any():
            result[inside] = _box_sum(
                invalid_integral, ys[inside], xs[inside], BLOCK
            ) == 0
        return result

    cand_y, cand_x = np.meshgrid(
        np.arange(0, height - BLOCK + 1, COARSE_STRIDE),
        np.arange(0, width - BLOCK + 1, COARSE_STRIDE),
        indexing="ij",
    )
    cand_y, cand_x = cand_y.ravel(), cand_x.ravel()
    keep = usable(cand_y, cand_x)
    cand_y, cand_x = cand_y[keep], cand_x[keep]
    if cand_y.size == 0:
        return None

    ys, xs = np.nonzero(zone)
    tgt_y, tgt_x = np.meshgrid(
        _grid(int(ys.min()) - BLOCK // 2, int(ys.max()) + 1 - BLOCK // 2, height - BLOCK),
        _grid(int(xs.min()) - BLOCK // 2, int(xs.max()) + 1 - BLOCK // 2, width - BLOCK),
        indexing="ij",
    )
    tgt_y, tgt_x = tgt_y.ravel(), tgt_x.ravel()
    touches = _box_sum(_integral(zone.astype(np.float32)), tgt_y, tgt_x, BLOCK) > 0
    tgt_y, tgt_x = tgt_y[touches], tgt_x[touches]
    if tgt_y.size == 0:
        return None

    area = float(BLOCK * BLOCK)
    cand_level = np.maximum(
        _box_sum(level_integral, cand_y, cand_x, BLOCK) / area, 1e-3
    ).astype(np.float32)
    tgt_level = np.maximum(
        _box_sum(expected_integral, tgt_y, tgt_x, BLOCK) / area, 1e-3
    ).astype(np.float32)
    source_desc, source_tone = _structure(
        _descriptors(_integral(source_low), cand_y, cand_x), BLOCK // CELL
    )
    target_desc, target_tone = _structure(
        _descriptors(_integral(target_low), tgt_y, tgt_x), BLOCK // CELL
    )
    source_norm = np.sum(source_desc * source_desc, axis=1)
    dims = float(source_desc.shape[1])
    radius_sq = float(search_px * search_px)
    top_k = min(TOP_K, cand_y.size)
    shortlist = np.empty((tgt_y.size, top_k), dtype=np.int64)
    for start in range(0, tgt_y.size, 64):
        stop = min(tgt_y.size, start + 64)
        chunk = target_desc[start:stop]
        cost = (
            np.sum(chunk * chunk, axis=1)[:, None]
            + source_norm[None, :]
            - 2.0 * chunk @ source_desc.T
        ) / dims
        cost += TONE_COST * (
            target_tone[start:stop, None] - source_tone[None, :]
        ) ** 2
        cost += DISTANCE_COST * (
            (tgt_y[start:stop, None] - cand_y[None, :]) ** 2
            + (tgt_x[start:stop, None] - cand_x[None, :]) ** 2
        ).astype(np.float32) / radius_sq
        cost += LEVEL_COST * np.log(
            cand_level[None, :] / tgt_level[start:stop, None]
        ) ** 2
        cost += peak_cost(
            cand_y[None, :], cand_x[None, :],
            tgt_y[start:stop, None], tgt_x[start:stop, None],
        )
        shortlist[start:stop] = np.argpartition(cost, top_k - 1, axis=1)[:, :top_k]

    window = _window()
    window_sq = window * window
    accumulated = np.zeros_like(edited)
    accumulated_luma = np.zeros(zone.shape, dtype=np.float32)
    weight_sq = np.zeros(zone.shape, dtype=np.float32)
    trust = np.zeros(zone.shape, dtype=np.float32)
    rejected = 0
    refine = np.arange(-REFINE_RADIUS, REFINE_RADIUS + 1, REFINE_STRIDE)
    refine_y, refine_x = (axis.ravel() for axis in np.meshgrid(refine, refine, indexing="ij"))
    previous_in_row: tuple[tuple[int, int], tuple[int, int]] | None = None
    row_above: dict[int, tuple[tuple[int, int], tuple[int, int]]] = {}
    current_row: dict[int, tuple[tuple[int, int], tuple[int, int]]] = {}
    current_y = None
    total_cost = 0.0

    for index in range(tgt_y.size):
        if check_cancelled is not None and index % CANCEL_CHECK_BLOCKS == 0:
            check_cancelled()
        ty, tx = int(tgt_y[index]), int(tgt_x[index])
        if ty != current_y:
            row_above, current_row, current_y = current_row, {}, ty
            previous_in_row = None
        expected_sq = max(float(tgt_level[index]) ** 2, 0.25)
        target_block, target_mean = _structure(
            target_low[ty:ty + BLOCK:2, tx:tx + BLOCK:2].reshape(1, -1), BLOCK // 2
        )
        overlap_weight = weight_sq[ty:ty + BLOCK:2, tx:tx + BLOCK:2]
        overlap = overlap_weight > 1e-6
        placed = np.zeros_like(overlap_weight)
        placed[overlap] = (
            accumulated_luma[ty:ty + BLOCK:2, tx:tx + BLOCK:2][overlap]
            / np.sqrt(overlap_weight[overlap])
        )

        def evaluate(py: np.ndarray, px: np.ndarray) -> np.ndarray:
            blocks, tones = _structure(
                _gather(source_low, py, px).reshape(len(py), -1), BLOCK // 2
            )
            cost = np.mean((blocks - target_block) ** 2, axis=1)
            cost += TONE_COST * (tones - target_mean[0]) ** 2
            cost += DISTANCE_COST * ((py - ty) ** 2 + (px - tx) ** 2) / radius_sq
            level = np.maximum(_box_sum(level_integral, py, px, BLOCK) / area, 1e-3)
            cost += LEVEL_COST * np.log(level / float(tgt_level[index])) ** 2
            cost += peak_cost(py, px, np.array(ty), np.array(tx))
            if overlap.any():
                seam = (_gather(detail_luma, py, px) - placed[None]) ** 2
                cost += SEAM_COST * seam[:, overlap].mean(axis=1) / expected_sq
            return cost

        pos_y = [cand_y[shortlist[index]]]
        pos_x = [cand_x[shortlist[index]]]
        # Prolonger la source d'un voisin donne une texture continue.
        for neighbour in (previous_in_row, row_above.get(tx)):
            if neighbour is not None:
                (ny, nx), (sy, sx) = neighbour
                pos_y.append(np.array([sy + ty - ny]))
                pos_x.append(np.array([sx + tx - nx]))
        pos_y, pos_x = np.concatenate(pos_y), np.concatenate(pos_x)
        valid = usable(pos_y, pos_x)
        pos_y, pos_x = pos_y[valid], pos_x[valid]
        costs = evaluate(pos_y, pos_x)
        best = int(np.argmin(costs))
        sy, sx = int(pos_y[best]), int(pos_x[best])
        fine_y, fine_x = sy + refine_y, sx + refine_x
        valid = usable(fine_y, fine_x)
        fine_y, fine_x = fine_y[valid], fine_x[valid]
        fine_costs = evaluate(fine_y, fine_x)
        best = int(np.argmin(fine_costs))
        sy, sx = int(fine_y[best]), int(fine_x[best])
        block_cost = float(fine_costs[best])
        total_cost += block_cost
        confidence = float(np.clip(
            (REJECT_COST - block_cost) / (REJECT_COST - CONFIDENT_COST), 0.0, 1.0
        ))
        rejected += confidence <= 0.0

        accumulated[ty:ty + BLOCK, tx:tx + BLOCK] += (
            window[..., None] * detail[sy:sy + BLOCK, sx:sx + BLOCK]
        )
        accumulated_luma[ty:ty + BLOCK, tx:tx + BLOCK] += (
            window * detail_luma[sy:sy + BLOCK, sx:sx + BLOCK]
        )
        weight_sq[ty:ty + BLOCK, tx:tx + BLOCK] += window_sq
        trust[ty:ty + BLOCK, tx:tx + BLOCK] += window_sq * confidence
        link = ((ty, tx), (sy, sx))
        previous_in_row = link
        current_row[tx] = link

    covered = weight_sq > 1e-4
    # Normalisation à variance constante : deux textures mélangées dans un
    # raccord ne perdent pas de contraste.
    borrowed = np.zeros_like(edited)
    borrowed[covered] = accumulated[covered] / np.sqrt(weight_sq[covered])[:, None]
    del accumulated, accumulated_luma

    borrowed_level = _local_rms(_luma(borrowed), LEVEL_SIGMA)
    edited_level = _local_rms(edited_detail_luma, LEVEL_SIGMA)
    # Seule l'énergie manquante par rapport au niveau attendu est ajoutée :
    # une zone déjà aussi détaillée que l'original voisin (sortie FIBO)
    # n'en reçoit pas, et un bloc à cheval sur un contour ne porte pas sa
    # texture sur l'aplat voisin.
    target_level = np.minimum(borrowed_level, expected_map)
    missing = np.sqrt(np.maximum(target_level ** 2 - edited_level ** 2, 0.0))
    gain = np.where(
        covered,
        missing / np.maximum(borrowed_level, 1e-3)
        * trust / np.maximum(weight_sq, 1e-6),
        0.0,
    ).astype(np.float32)
    return borrowed, gain, {
        "blocks": int(tgt_y.size),
        "rejected_blocks": int(rejected),
        "candidates": int(cand_y.size),
        "mean_cost": round(total_cost / max(1, tgt_y.size), 2),
        "mean_gain": round(float(gain[zone].mean()), 3),
    }


def _compose_region(
    original: np.ndarray,
    edited: np.ndarray,
    alpha: np.ndarray,
    unchanged: np.ndarray,
    sigma: float,
    sigma_native: float,
    search_px: int,
    borrow: bool,
    check_cancelled: Callable[[], None] | None,
) -> tuple[np.ndarray, dict[str, Any]] | None:
    zone = alpha > ALPHA_MIN
    if not zone.any():
        return None
    # Hors zone active, la retouche vaut l'original : inchangé par définition.
    u = np.where(zone, np.clip(unchanged, 0.0, 1.0), 1.0).astype(np.float32)
    weight = np.clip(alpha / NATIVE_ALPHA_FULL, 0.0, 1.0).astype(np.float32)
    result = edited.copy()
    stats: dict[str, Any] = {
        "unchanged_share": round(float(np.mean(u[zone] >= 0.5)), 3),
    }
    if np.any(zone & (u > 0.0)):
        # Correction basse fréquence alimentée par l'inchangé seul : la
        # différence d'un objet retiré ne déborde pas sur ses voisins intacts.
        # Canal par canal pour limiter la mémoire sur les grandes zones.
        support = np.maximum(gaussian_blur_array(u, sigma_native), 1e-3)
        native_weight = weight * u
        for channel in range(edited.shape[2]):
            difference = edited[..., channel] - original[..., channel]
            delta = gaussian_blur_array(difference * u, sigma_native) / support
            result[..., channel] += native_weight * (delta - difference)
        del support, native_weight, difference, delta
    changed = zone & (u < 1.0 - CHANGED_MIN)
    if borrow and changed.any():
        try:
            aligned = align_original(
                original, edited, changed, sigma, check_cancelled
            )
        except InterruptedError:
            raise
        except Exception as exc:  # Suivi facultatif : l'emprunt prend le relais.
            aligned = None
            stats["tracking_error"] = f"{type(exc).__name__}: {exc}"
        if aligned is not None:
            warped, reliability = aligned
            # Contenu déplacé (sourire, regard) : le détail de l'original est
            # suivi jusqu'à sa nouvelle place, même composition que l'inchangé.
            tracked = (1.0 - u) * reliability
            stats["tracked_share"] = round(
                float(np.mean(reliability[changed] >= 0.5)), 3
            )
            if np.any(tracked > 0.0):
                support = np.maximum(gaussian_blur_array(tracked, sigma_native), 1e-3)
                tracked_weight = weight * tracked
                for channel in range(edited.shape[2]):
                    difference = edited[..., channel] - warped[..., channel]
                    delta = gaussian_blur_array(difference * tracked, sigma_native) / support
                    result[..., channel] += tracked_weight * (delta - difference)
                del support, tracked_weight, difference, delta
            del warped, reliability, tracked
    if borrow and changed.any():
        # Le manque est mesuré sur le résultat : le détail suivi compte, le
        # complément ne comble que l'énergie qui manque encore.
        borrowed = _borrow_texture(
            original, result, changed, sigma, search_px, check_cancelled
        )
        if borrowed is not None:
            texture, gain, borrow_stats = borrowed
            # Delta pondéré par alpha : la retouche déjà composée n'est jamais
            # recomposée contre l'original.
            result += (weight * (1.0 - u) * alpha * gain)[..., None] * texture
            stats.update(borrow_stats)
    return result, stats


def _has_work(
    alpha: np.ndarray, unchanged: np.ndarray, borrow: bool, sigma: float
) -> bool:
    """Contrôle peu coûteux avant de convertir la région en flottants."""
    zone = alpha > ALPHA_MIN
    if not zone.any():
        return False
    if np.any(zone & (unchanged > 0.0)):
        return True
    changed = zone & (unchanged < 1.0 - CHANGED_MIN)
    return bool(
        borrow
        and changed.any()
        and _usable_blocks_exist(
            _dilate_binary(changed, int(np.ceil(2.0 * sigma)) + 2)
        )
    )


def _search_regions(
    boxes: list[tuple[int, int, int, int]], width: int, height: int
) -> list[tuple[tuple[int, int, int, int], int]]:
    """Régions de recherche ; celles qui se chevauchent sont fusionnées pour
    qu'aucun pixel ne soit traité deux fois."""
    regions = []
    for x0, y0, x1, y1 in boxes:
        # Marge bornée : une grande zone trouve ses sources dans ses propres
        # parties intactes, sans traiter toute l'image en mémoire.
        search_px = min(
            SEARCH_MAX_PX,
            max(SEARCH_MIN_PX, int(SEARCH_RATIO * max(x1 - x0, y1 - y0))),
        )
        regions.append(([
            max(0, x0 - search_px),
            max(0, y0 - search_px),
            min(width, x1 + search_px),
            min(height, y1 + search_px),
        ], search_px))
    merged = True
    while merged:
        merged = False
        for index, (first, first_px) in enumerate(regions):
            for other_index in range(index + 1, len(regions)):
                second, second_px = regions[other_index]
                if (
                    first[0] < second[2] and second[0] < first[2]
                    and first[1] < second[3] and second[1] < first[3]
                ):
                    regions[index] = ([
                        min(first[0], second[0]), min(first[1], second[1]),
                        max(first[2], second[2]), max(first[3], second[3]),
                    ], max(first_px, second_px))
                    del regions[other_index]
                    merged = True
                    break
            if merged:
                break
    return [(tuple(box), search_px) for box, search_px in regions]


def restore_native_texture(
    original: Image.Image,
    edited: Image.Image,
    alpha: Image.Image,
    boxes: list[tuple[int, int, int, int]],
    scale_factor: float,
    *,
    unchanged: Image.Image | None = None,
    borrow: bool = True,
    check_cancelled: Callable[[], None] | None = None,
) -> tuple[Image.Image, dict[str, Any]]:
    """Rend le détail natif à la zone retouchée.

    ``unchanged`` (L, 255 = la passe globale a reproduit l'original) désigne
    où le détail de l'original est rendu à l'identique ; ailleurs, la
    micro-texture est empruntée (``borrow``). Sans carte, tout est traité
    comme modifié.
    """
    if float(scale_factor) < MIN_SCALE or not boxes:
        return edited, {"applied": False, "regions": []}
    sigma = max(2.0, 0.5 * float(scale_factor))
    sigma_native = max(2.0, float(scale_factor))
    width, height = original.size
    source = edited.convert("RGB")
    output = source.copy()
    regions = []
    for region, search_px in _search_regions(boxes, width, height):
        if check_cancelled is not None:
            check_cancelled()
        alpha_region = np.asarray(alpha.crop(region), dtype=np.float32) / 255.0
        if not np.any(alpha_region > ALPHA_MIN):
            continue
        unchanged_region = (
            np.asarray(unchanged.crop(region), dtype=np.float32) / 255.0
            if unchanged is not None
            else np.zeros(alpha_region.shape, dtype=np.float32)
        )
        if not _has_work(alpha_region, unchanged_region, borrow, sigma):
            continue
        composed = _compose_region(
            np.asarray(original.crop(region).convert("RGB"), dtype=np.float32),
            np.asarray(source.crop(region), dtype=np.float32),
            alpha_region,
            unchanged_region,
            sigma,
            sigma_native,
            search_px,
            borrow,
            check_cancelled,
        )
        if composed is None:
            continue
        result, stats = composed
        output.paste(
            Image.fromarray(
                np.rint(np.clip(result, 0.0, 255.0)).astype(np.uint8), mode="RGB"
            ),
            region[:2],
        )
        regions.append({"box": list(region), "status": "applied", **stats})
    return output, {
        "applied": bool(regions),
        "sigma": round(sigma, 2),
        "regions": regions,
    }
