"""Colorimétrie : mesure CIEDE2000 et correspondance globale des couleurs.

FIBO déplace légèrement la balance des couleurs de toute la zone qu'il
redessine (dominante de 1 à 3 ΔE00, visible au bord d'un masque et sur le
contenu nouveau). La dérive est mesurée sur les pixels que la retouche ne
devait pas changer, puis retranchée par une transformation **globale** (gain
et décalage par canal sRGB, le modèle qui décrit le mieux la dérive du VAE
sur les sorties réelles) : comme la commande « Correspondance de la couleur »
d'un logiciel de retouche, elle ne peut faire réapparaître aucune forme,
contrairement à une correction locale.
"""

import re
import unicodedata
from typing import Any

import numpy as np

from backend.change_mask import _dilate_binary, gaussian_blur_array

D65 = np.array([0.95047, 1.0, 1.08883], dtype=np.float32)
RGB_TO_XYZ = np.array(
    [
        [0.4124564, 0.3575761, 0.1804375],
        [0.2126729, 0.7151522, 0.0721750],
        [0.0193339, 0.1191920, 0.9503041],
    ],
    dtype=np.float32,
)

MATCH_BLUR = 1.5
MATCH_MIN_REFERENCE = 0.02
MATCH_MIN_PIXELS = 400
MATCH_ITERATIONS = 4
# Résidu (niveaux sRGB) au-delà duquel un pixel de référence est jugé
# réellement modifié.
MATCH_TUKEY = 12.0
MATCH_MAX_GAIN = 0.12
# Au-delà de 6 ΔE00 imposés à une palette de contrôle, l'écart n'est plus
# une dérive mais une retouche (virage, exposition voulue) : non corrigé.
MATCH_MAX_STRENGTH = 6.0
MATCH_MIN_SHIFT = 0.3
TRUSTED_DELTA_E = 6.0
REFERENCE_MARGIN_RATIO = 0.01

# Retouche globale de la couleur ou de la lumière : l'utilisateur veut que
# la balance change, elle ne doit être ni corrigée ni « préservée » au prompt.
GLOBAL_COLOR_PATTERN = re.compile(
    r"\b("
    r"noir (et|&) blanc|n ?& ?b|monochrome|niveaux de gris|sepia|desatur\w*"
    r"|balance des blancs|temperature de couleur|etalonn\w*|colorimetri\w*"
    r"|(plus|moins) (chaud|chaude|chaudes|chauds|froid|froide|froides|froids"
    r"|lumineu\w*|sombre|sombres|clair|claire|claires|clairs|contraste\w*"
    r"|sature\w*|vif|vive|vives|vifs)"
    r"|exposition|luminosite|contraste|saturation|vibrance|teinte generale"
    r"|tons? (chaud|froid|pastel|sepia)\w*|vintage|filtre|look|ambiance"
    r"|eclairci\w* (l'image|la photo|l'ensemble|tout)"
    r"|assombri\w* (l'image|la photo|l'ensemble|tout)"
    r"|black (and|&) white|b ?& ?w|grayscale|greyscale|desaturat\w*"
    r"|white balance|color grad\w*|colour grad\w*|colou?r correct\w*"
    r"|warmer|cooler|exposure|brightness|contrast|saturation"
    r"|brighten the (image|photo|picture)|darken the (image|photo|picture)"
    r"|tone curve|film look|cinematic"
    r")\b"
)

PROMPT_FIDELITY_CLAUSE = (
    "Keep the exact colors, white balance, exposure, contrast and skin tones "
    "of the original photo everywhere the edit does not require a change."
)


def _plain(text: str) -> str:
    return "".join(
        char for char in unicodedata.normalize("NFKD", str(text).lower())
        if not unicodedata.combining(char)
    )


def requests_global_color_change(text: str | None) -> bool:
    """La demande vise-t-elle la couleur ou la lumière de toute l'image ?"""
    return bool(text) and GLOBAL_COLOR_PATTERN.search(_plain(text)) is not None


def srgb_to_lab(rgb: np.ndarray) -> np.ndarray:
    """sRGB 8 bits (float, 0..255) → CIELAB D65."""
    c = np.clip(rgb.astype(np.float32) / 255.0, 0.0, 1.0)
    linear = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    xyz = (linear @ RGB_TO_XYZ.T) / D65
    f = np.where(xyz > 216.0 / 24389.0, np.cbrt(xyz), (24389.0 / 27.0 * xyz + 16.0) / 116.0)
    return np.stack(
        (116.0 * f[..., 1] - 16.0, 500.0 * (f[..., 0] - f[..., 1]), 200.0 * (f[..., 1] - f[..., 2])),
        axis=-1,
    ).astype(np.float32)


def delta_e_2000(lab1: np.ndarray, lab2: np.ndarray) -> np.ndarray:
    """Écart de couleur CIEDE2000 (kL = kC = kH = 1)."""
    l1, a1, b1 = (lab1[..., i].astype(np.float64) for i in range(3))
    l2, a2, b2 = (lab2[..., i].astype(np.float64) for i in range(3))
    c_mean = (np.hypot(a1, b1) + np.hypot(a2, b2)) / 2.0
    g = 0.5 * (1.0 - np.sqrt(c_mean ** 7 / (c_mean ** 7 + 25.0 ** 7)))
    a1p, a2p = (1.0 + g) * a1, (1.0 + g) * a2
    c1p, c2p = np.hypot(a1p, b1), np.hypot(a2p, b2)
    h1p = np.degrees(np.arctan2(b1, a1p)) % 360.0
    h2p = np.degrees(np.arctan2(b2, a2p)) % 360.0
    zero = c1p * c2p == 0.0
    dh = h2p - h1p
    dh = np.where(dh > 180.0, dh - 360.0, np.where(dh < -180.0, dh + 360.0, dh))
    dh = np.where(zero, 0.0, dh)
    d_hue = 2.0 * np.sqrt(c1p * c2p) * np.sin(np.radians(dh / 2.0))
    l_mean, cp_mean = (l1 + l2) / 2.0, (c1p + c2p) / 2.0
    h_sum = h1p + h2p
    h_mean = np.where(np.abs(h1p - h2p) > 180.0, (h_sum + 360.0) / 2.0, h_sum / 2.0)
    h_mean = np.where(zero, h_sum, h_mean) % 360.0
    t = (
        1.0 - 0.17 * np.cos(np.radians(h_mean - 30.0)) + 0.24 * np.cos(np.radians(2.0 * h_mean))
        + 0.32 * np.cos(np.radians(3.0 * h_mean + 6.0)) - 0.20 * np.cos(np.radians(4.0 * h_mean - 63.0))
    )
    s_l = 1.0 + 0.015 * (l_mean - 50.0) ** 2 / np.sqrt(20.0 + (l_mean - 50.0) ** 2)
    s_c = 1.0 + 0.045 * cp_mean
    s_h = 1.0 + 0.015 * cp_mean * t
    r_t = -2.0 * np.sqrt(cp_mean ** 7 / (cp_mean ** 7 + 25.0 ** 7)) * np.sin(
        np.radians(60.0 * np.exp(-(((h_mean - 275.0) / 25.0) ** 2)))
    )
    d_l, d_c = (l2 - l1) / s_l, (c2p - c1p) / s_c
    d_h = d_hue / s_h
    return np.sqrt(d_l ** 2 + d_c ** 2 + d_h ** 2 + r_t * d_c * d_h).astype(np.float32)


def _robust_fit(
    edited: np.ndarray, source: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Par canal sRGB : source ≈ gain·edited + offset (moindres carrés Tukey)."""
    weights = np.ones(edited.shape[0], dtype=np.float64)
    gains, offsets = np.ones(3), np.zeros(3)
    for _ in range(MATCH_ITERATIONS):
        total = max(float(weights.sum()), 1e-9)
        mean_e = (weights[:, None] * edited).sum(axis=0) / total
        mean_s = (weights[:, None] * source).sum(axis=0) / total
        centred = edited - mean_e
        variance = (weights[:, None] * centred * centred).sum(axis=0)
        covariance = (weights[:, None] * centred * (source - mean_s)).sum(axis=0)
        gains = np.where(variance > 1e-6, covariance / np.maximum(variance, 1e-6), 1.0)
        offsets = mean_s - gains * mean_e
        residual = np.linalg.norm(edited * gains + offsets - source, axis=1)
        weights = np.where(
            residual < MATCH_TUKEY, (1.0 - (residual / MATCH_TUKEY) ** 2) ** 2, 0.0
        )
        if float(weights.sum()) < MATCH_MIN_PIXELS:
            break
    return gains, offsets


def _transform_strength(gains: np.ndarray, offsets: np.ndarray) -> float:
    """ΔE00 moyen imposé par la correction à une palette de contrôle."""
    levels = np.linspace(20.0, 235.0, 6)
    palette = np.concatenate((
        np.stack((levels,) * 3, axis=1),
        np.array([[200, 60, 50], [60, 160, 70], [50, 80, 190], [220, 180, 140], [90, 60, 40]], dtype=np.float64),
    ))
    moved = np.clip(palette * gains + offsets, 0.0, 255.0)
    return float(delta_e_2000(srgb_to_lab(palette), srgb_to_lab(moved)).mean())


def match_global_color(
    source: np.ndarray,
    edited: np.ndarray,
    reference: np.ndarray,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Retire de ``edited`` la dominante globale mesurée sur ``reference``.

    ``source`` et ``edited`` : RGB float 0..255 de même taille ; ``reference``
    : pixels que la retouche ne devait pas modifier (hors masque). Aucun
    changement si la référence est insuffisante, si la dérive est
    négligeable, trop forte pour être une dérive (retouche voulue) ou si la
    correction n'améliore pas la référence.
    """
    stats: dict[str, Any] = {"color_matched": False}
    if source.shape != edited.shape or reference.shape != source.shape[:2]:
        return edited, {**stats, "reason": "dimensions"}
    height, width = reference.shape
    margin = max(1, int(round(REFERENCE_MARGIN_RATIO * max(height, width))))
    blurred_source = gaussian_blur_array(source, MATCH_BLUR)
    blurred_edited = gaussian_blur_array(edited, MATCH_BLUR)
    usable = reference & ~_dilate_binary(~reference, margin)
    usable &= (blurred_source.min(axis=2) > 3.0) & (blurred_source.max(axis=2) < 252.0)
    count = int(usable.sum())
    if count < max(MATCH_MIN_PIXELS, MATCH_MIN_REFERENCE * usable.size):
        return edited, {**stats, "reason": "référence insuffisante"}
    step = max(1, int(np.sqrt(count / 60000.0)))
    sample = np.flatnonzero(usable.ravel())[::step * step]
    flat_e = blurred_edited.reshape(-1, 3)[sample].astype(np.float64)
    flat_s = blurred_source.reshape(-1, 3)[sample].astype(np.float64)
    gains, offsets = _robust_fit(flat_e, flat_s)
    strength = _transform_strength(gains, offsets)
    stats.update(
        gains_rgb=[round(float(value), 4) for value in gains],
        offsets_rgb=[round(float(value), 2) for value in offsets],
        strength_delta_e=round(strength, 2),
    )
    if strength > MATCH_MAX_STRENGTH or np.any(np.abs(gains - 1.0) > MATCH_MAX_GAIN):
        # Une dérive de VAE est petite : au-delà, c'est une retouche voulue.
        return edited, {**stats, "reason": "écart trop fort pour une dérive"}
    if strength < MATCH_MIN_SHIFT:
        return edited, {**stats, "reason": "dérive négligeable"}
    corrected_sample = np.clip(flat_e * gains + offsets, 0.0, 255.0)
    lab_s = srgb_to_lab(flat_s)
    before = delta_e_2000(lab_s, srgb_to_lab(flat_e))
    after = delta_e_2000(lab_s, srgb_to_lab(corrected_sample))
    trusted = before < TRUSTED_DELTA_E
    if not trusted.any() or float(np.median(after[trusted])) >= float(np.median(before[trusted])):
        return edited, {**stats, "reason": "aucune amélioration"}
    corrected = np.clip(edited * gains.astype(np.float32) + offsets.astype(np.float32), 0.0, 255.0)
    # Les pixels saturés restent saturés : pas de blanc pur grisé.
    clipped = (edited >= 254.5) | (edited <= 0.5)
    corrected = np.where(clipped, edited, corrected)
    stats.update(
        color_matched=True,
        delta_e_before=round(float(np.median(before[trusted])), 2),
        delta_e_after=round(float(np.median(after[trusted])), 2),
        reference_pixels=count,
    )
    return corrected.astype(np.float32), stats


def color_fidelity(
    source: np.ndarray, result: np.ndarray, region: np.ndarray
) -> dict[str, float]:
    """ΔE00 (médiane, p95) et dominante moyenne (ΔL, Δa, Δb) sur ``region``."""
    if not region.any():
        return {}
    lab_s = srgb_to_lab(gaussian_blur_array(source, MATCH_BLUR))[region]
    lab_r = srgb_to_lab(gaussian_blur_array(result, MATCH_BLUR))[region]
    difference = delta_e_2000(lab_s, lab_r)
    shift = np.median(lab_r - lab_s, axis=0)
    return {
        "delta_e_median": round(float(np.median(difference)), 2),
        "delta_e_p95": round(float(np.percentile(difference, 95)), 2),
        "cast_l": round(float(shift[0]), 2),
        "cast_a": round(float(shift[1]), 2),
        "cast_b": round(float(shift[2]), 2),
    }
