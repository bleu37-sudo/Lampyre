"""Original aligné sur la retouche, pour suivre le détail natif déplacé.

Une retouche qui déplace ou déforme un sujet (sourire, regard, tête qui
pivote) laisse le même contenu à quelques dizaines de pixels de sa place :
pixel à pixel il est « modifié », alors que ses cils, sourcils, cheveux ou
pores existent dans l'original. Le flux optique dense (DIS) retrouve où
chaque pixel de la retouche se trouve dans l'original ; l'original est
recalé dessus et une carte de confiance dit où ce recalage est sûr :

- aller-retour cohérent (le flux retour ramène au point de départ), exigé là
  où une structure est à placer ; dans un aplat (peau lisse), le flux est
  indéterminé mais la texture y est homogène ;
- même structure à moyenne échelle dans la retouche et l'original recalé,
  au même contraste : un objet retiré (montre, verre) ou un œil fermé n'a
  plus cette structure dans la retouche et n'est jamais recopié, et une
  retouche qui atténue ou accentue un relief n'est pas défaite ;
- même teinte locale, à un modelé près : une autre matière (objet retiré
  remplacé par la peau ou le fond) ne prête pas son détail ;
- source à l'intérieur de la région analysée ;
- déplacement réel : sur place, la carte « inchangé » a déjà tranché.

Sans OpenCV ou sans contenu à suivre, rien n'est fait.
"""

from typing import Callable

import numpy as np

from backend.change_mask import _dilate_binary, gaussian_blur_array

try:  # Dépendance déclarée ; son absence désactive seulement le suivi.
    import cv2
except ImportError:  # pragma: no cover - dépend de l'installation
    cv2 = None

# Le flux est calculé sous ce côté (rééchantillonné au-delà) : il est lisse et
# le détail est ensuite prélevé à pleine résolution.
FLOW_MAX_SIDE = 2048
# Marge de contexte autour de la zone : déplacement maximal suivi.
FLOW_MARGIN_RATIO = 0.15
FLOW_MIN_MARGIN = 32
# Écart aller-retour (px pleine résolution) : confiance totale / nulle.
ROUND_TRIP_FULL = 1.0
ROUND_TRIP_ZERO = 2.5
# Déplacement (px) : nul en dessous de MOTION_MIN, suivi total au-delà.
MOTION_MIN = 0.5
MOTION_FULL = 1.5
# Corrélation de forme sur une bande moyenne : nulle / totale.
STRUCTURE_ZERO = 0.5
STRUCTURE_FULL = 0.8
# Terme de contraste (SSIM) : 0,95 ≈ contrastes à ×1,4 près ; 0,85 ≈ ×1,75.
CONTRAST_ZERO = 0.85
CONTRAST_FULL = 0.95
# Constante de stabilité (niveaux²) : deux zones lisses se ressemblent.
STRUCTURE_C = 4.0
# Énergie (niveaux²) à partir de laquelle une structure exige un aller-retour
# précis du flux.
STRUCTURE_PRESENCE = 4.0
# Écart de teinte locale (niveaux, canal le plus écarté) : confiance totale /
# nulle. Absorbe un modelé changé (sourire) ; refuse une autre matière.
TONE_FULL = 12.0
TONE_ZERO = 24.0
MIN_PIXELS = 256


def available() -> bool:
    return cv2 is not None


def _luma(array: np.ndarray) -> np.ndarray:
    return (
        array[..., 0] * 0.299 + array[..., 1] * 0.587 + array[..., 2] * 0.114
    ).astype(np.float32)


def _flow_image(luma: np.ndarray, sigma: float, factor: int) -> np.ndarray:
    soft = gaussian_blur_array(luma, sigma)
    if factor > 1:
        height, width = soft.shape
        soft = cv2.resize(
            soft,
            (max(8, -(-width // factor)), max(8, -(-height // factor))),
            interpolation=cv2.INTER_AREA,
        )
    return np.clip(np.rint(soft), 0, 255).astype(np.uint8)


def _full_flow(flow: np.ndarray, factor: int, shape: tuple[int, int]) -> np.ndarray:
    if factor == 1:
        return flow
    height, width = shape
    return cv2.resize(
        flow, (width, height), interpolation=cv2.INTER_LINEAR
    ) * np.float32(factor)


def align_original(
    original: np.ndarray,
    edited: np.ndarray,
    zone: np.ndarray,
    sigma: float,
    check_cancelled: Callable[[], None] | None = None,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Original recalé sur la retouche et confiance par pixel (0 hors zone).

    ``original``/``edited`` : RGB float32 de même taille ; ``zone`` : pixels
    à suivre ; ``sigma`` : échelle (px) sous laquelle la retouche a perdu son
    détail. Renvoie ``None`` si le suivi est impossible.
    """
    if cv2 is None or int(zone.sum()) < MIN_PIXELS:
        return None
    height, width = zone.shape
    ys, xs = np.nonzero(zone)
    span = max(int(ys.max() - ys.min()), int(xs.max() - xs.min())) + 1
    margin = max(FLOW_MIN_MARGIN, int(FLOW_MARGIN_RATIO * span))
    y0, y1 = max(0, int(ys.min()) - margin), min(height, int(ys.max()) + 1 + margin)
    x0, x1 = max(0, int(xs.min()) - margin), min(width, int(xs.max()) + 1 + margin)
    del ys, xs
    window = (slice(y0, y1), slice(x0, x1))
    box_h, box_w = y1 - y0, x1 - x0
    factor = max(1, -(-max(box_h, box_w) // FLOW_MAX_SIDE))

    edited_luma = _luma(edited[window])
    original_luma = _luma(original[window])
    prepare_sigma = max(1.0, 0.6 * float(sigma))
    edited_small = _flow_image(edited_luma, prepare_sigma, factor)
    original_small = _flow_image(original_luma, prepare_sigma, factor)
    solver = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    forward = solver.calc(edited_small, original_small, None)
    if check_cancelled is not None:
        check_cancelled()
    backward = solver.calc(original_small, edited_small, None)
    small_h, small_w = edited_small.shape
    grid_x, grid_y = np.meshgrid(
        np.arange(small_w, dtype=np.float32), np.arange(small_h, dtype=np.float32)
    )
    returned = cv2.remap(
        backward,
        grid_x + forward[..., 0],
        grid_y + forward[..., 1],
        cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )
    round_trip = np.hypot(
        forward[..., 0] + returned[..., 0], forward[..., 1] + returned[..., 1]
    ) * np.float32(factor)
    del backward, returned, grid_x, grid_y
    trust = np.clip(
        (ROUND_TRIP_ZERO - round_trip) / (ROUND_TRIP_ZERO - ROUND_TRIP_FULL),
        0.0,
        1.0,
    ).astype(np.float32)
    if factor > 1:
        trust = cv2.resize(trust, (box_w, box_h), interpolation=cv2.INTER_LINEAR)
    flow = _full_flow(forward, factor, (box_h, box_w))
    del forward, round_trip
    # Sur place, la carte « inchangé » a déjà tranché (écart, structure
    # effacée, contraste changé) : le suivi ne vaut que pour un déplacement.
    trust *= np.clip(
        (np.hypot(flow[..., 0], flow[..., 1]) - MOTION_MIN) / (MOTION_FULL - MOTION_MIN),
        0.0,
        1.0,
    )

    map_x, map_y = np.meshgrid(
        np.arange(x0, x1, dtype=np.float32), np.arange(y0, y1, dtype=np.float32)
    )
    map_x += flow[..., 0]
    map_y += flow[..., 1]
    del flow
    # Une source hors de la région n'a pas été vue : aucune confiance.
    trust *= (
        (map_x >= 0.0) & (map_x <= width - 1.0)
        & (map_y >= 0.0) & (map_y <= height - 1.0)
    )
    warped = original.copy()
    warped[window] = cv2.remap(
        np.ascontiguousarray(original, dtype=np.float32),
        map_x,
        map_y,
        cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REFLECT,
    )
    del map_x, map_y
    if check_cancelled is not None:
        check_cancelled()

    # Structure à l'échelle que la retouche conserve (au-dessus de sigma).
    low, high = float(sigma), 3.0 * float(sigma)
    warped_luma = _luma(warped[window])
    edited_band = gaussian_blur_array(edited_luma, low) - gaussian_blur_array(
        edited_luma, high
    )
    warped_band = gaussian_blur_array(warped_luma, low) - gaussian_blur_array(
        warped_luma, high
    )
    del edited_luma, original_luma, warped_luma
    local = 2.0 * float(sigma)
    edited_energy = gaussian_blur_array(edited_band * edited_band, local)
    warped_energy = gaussian_blur_array(warped_band * warped_band, local)
    covariance = gaussian_blur_array(edited_band * warped_band, local)
    del edited_band, warped_band
    edited_spread = np.sqrt(np.maximum(edited_energy, 0.0))
    warped_spread = np.sqrt(np.maximum(warped_energy, 0.0))
    product = edited_spread * warped_spread
    # Contraste et forme séparés (termes de la SSIM) : une retouche qui
    # adoucit ou accentue une structure (contraste réduit) ne doit pas être
    # défaite par le détail de l'original, même parfaitement aligné.
    contrast = (2.0 * product + STRUCTURE_C) / (
        edited_energy + warped_energy + STRUCTURE_C
    )
    correlation = (covariance + 0.5 * STRUCTURE_C) / (product + 0.5 * STRUCTURE_C)
    del covariance, edited_spread, warped_spread, product, warped_energy
    # Preuve positive : la retouche montre une structure (sourcil, cil,
    # mèche, contour) que l'original recalé reproduit, au même endroit à
    # l'aller-retour près. Un aplat ne prouve aucune correspondance : il
    # reçoit la micro-texture empruntée, plafonnée au niveau attendu.
    trust *= edited_energy / (edited_energy + STRUCTURE_PRESENCE)
    del edited_energy
    trust *= np.clip(
        (correlation - STRUCTURE_ZERO) / (STRUCTURE_FULL - STRUCTURE_ZERO), 0.0, 1.0
    )
    trust *= np.clip(
        (contrast - CONTRAST_ZERO) / (CONTRAST_FULL - CONTRAST_ZERO), 0.0, 1.0
    )
    del correlation, contrast
    # Même matière : une teinte très différente (objet retiré remplacé par
    # autre chose) ne prête pas son détail, même sans structure visible.
    tone_gap = np.max(np.abs(
        gaussian_blur_array(edited[window], high)
        - gaussian_blur_array(warped[window], high)
    ), axis=2)
    trust *= np.clip((TONE_ZERO - tone_gap) / (TONE_ZERO - TONE_FULL), 0.0, 1.0)
    del tone_gap
    # Confiance lissée : pas de pixel isolé, transitions sans couture.
    trust = np.clip(gaussian_blur_array(trust, float(sigma)), 0.0, 1.0)
    reliability = np.zeros(zone.shape, dtype=np.float32)
    reliability[window] = trust
    reliability *= _dilate_binary(zone, int(np.ceil(float(sigma))))
    return warped, reliability
