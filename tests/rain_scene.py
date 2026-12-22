"""Une scène de pluie inventée pour les tests : des averses rondes qui se déplacent, sur la grille radar de la métropole (500 m)."""

import numpy as np

from app.radar_grid import PIXEL_M, SIZE, TOP_M, project
from app.radar_scale import codes_from_mm_h

EPOCH = 1_797_940_800  # 2026-12-22 12:00 UTC
# latitude, longitude, rayon (km), intensité (mm/h), vitesse vers l'est et vers le nord (km en 5 min)
SHOWERS = (
    (47.2, 1.0, 40, 6.0, 5.0, 1.5),
    (45.9, 3.2, 25, 12.0, 4.0, 2.0),
    (48.6, -1.5, 60, 2.5, 5.5, 0.5),
    (44.1, 0.4, 15, 20.0, 3.5, 2.5),
    (49.3, 4.6, 90, 1.2, 5.0, 1.0),
)


def codes(minutes: int) -> np.ndarray:
    """L'image, en codes d'intensité, `minutes` après `EPOCH`."""
    out = np.zeros((SIZE, SIZE), np.uint8)
    for lat, lon, radius, peak, east, north in SHOWERS:
        x, y = project(np.array(lat), np.array(lon))
        row = (TOP_M - float(y)) / PIXEL_M - north * 2 * minutes / 5
        col = float(x) / PIXEL_M + east * 2 * minutes / 5
        reach = 6 * radius
        r0, c0 = int(row) - reach, int(col) - reach
        rows, cols = np.arange(max(r0, 0), min(r0 + 2 * reach, SIZE)), np.arange(max(c0, 0), min(c0 + 2 * reach, SIZE))
        distance = np.hypot(rows[:, None] - row, cols[None, :] - col) / (2 * radius)
        # Un bord net et un relief en vagues, pour que le mouvement se voie.
        rain = peak * np.exp(-(distance**2)) * (1 + 0.4 * np.sin(rows[:, None] / 9 - 0) * np.cos((cols[None, :] - 2 * east * minutes / 5) / 11))
        window = out[rows[0] : rows[-1] + 1, cols[0] : cols[-1] + 1]
        np.maximum(window, codes_from_mm_h(np.where(rain > 0.1, rain, 0).astype(np.float32)), out=window)
    return out


def covered() -> np.ndarray:
    """La zone mesurée : tout, sauf un coin au nord-ouest."""
    out = np.ones((SIZE, SIZE), bool)
    out[:1100, :700] = False
    return out
