"""Rendu en tuiles PNG Web Mercator de la pluie dans l'heure PIAF (Météo-France).

Les cartes PIAF (`LatLonGrid`, pas de 0,01°, cumul sur 5 min en mm) sont déjà gardées en mémoire
par `MeteoFranceNowcastCollector`. Ce module les projette en tuiles PNG 256 px (zooms 3 à 10)
avec exactement la même échelle d'intensité et la même palette que la mosaïque radar
(`app/radar_grid.py`), sans requête Météo-France en plus ; les tuiles sont gardées sur disque
par `app/tile_store.py` (pré-rendues jusqu'au zoom 7 après chaque run).
"""

from __future__ import annotations

import numpy as np

from app.collectors.grib2 import LatLonGrid
from app.radar_grid import (
    MAX_ZOOM,
    MIN_ZOOM,
    MM_5MIN_TO_MM_H,
    THRESHOLDS_MM_H,
    TILE,
    TRANSPARENT_TILE,
    encode_png,
)

# Limite physique d'un cumul PIAF de 5 min valide (identique à `piaf_mm_5min` dans meteofrance.py).
_MAX_VALID_MM_5MIN = 500.0
_MIN_WET_MM_5MIN = np.float32(0.0083)
# Échelle log1p(mm/h / 0,1) de l'interpolation bilinéaire des zooms fins (la pluie varie plutôt en rapport qu'en écart).
_LOG_THRESHOLDS = np.log1p(np.asarray(THRESHOLDS_MM_H, dtype=np.float32) * np.float32(10.0))
# Rayon (en mailles) autour du centre d'un pic local isolé où l'on garde au moins la classe du pic.
_PEAK_CORE_RADIUS_SQ = np.float32(0.35 * 0.35)


def grid_bounds(grid: LatLonGrid) -> tuple[float, float, float, float]:
    """Boîte (ouest, sud, est, nord) en degrés WGS84 [-180, 180] couverte par la grille."""
    nj, ni = grid.values.shape
    west = ((grid.lon0 + 180.0) % 360.0) - 180.0
    east = west + (ni - 1) * grid.dlon
    south = grid.lat0
    north = grid.lat0 + (nj - 1) * grid.dlat
    return (round(west, 6), round(south, 6), round(east, 6), round(north, 6))


def classify_mm_5min(values: np.ndarray) -> np.ndarray:
    """Classes d'intensité (0..9) d'un tableau de cumuls 5 min en mm : 0 = sec ou invalide, 1..9 = palette radar."""
    thresholds = np.asarray(THRESHOLDS_MM_H, dtype=np.float32)
    valid = np.isfinite(values) & (values >= 0.0) & (values <= _MAX_VALID_MM_5MIN)
    mm_h = np.where(valid, values.astype(np.float32) * np.float32(MM_5MIN_TO_MM_H), np.float32(0.0))
    classes = np.searchsorted(thresholds, mm_h, side="right").astype(np.uint8)
    classes[~valid] = 0
    return classes


def piaf_tile_png(grid: LatLonGrid, z: int, x: int, y: int) -> bytes:
    """La tuile (z, x, y) Web Mercator d'une grille PIAF : PNG 256 px à palette + transparence, transparent sans pluie."""
    if not (MIN_ZOOM <= z <= MAX_ZOOM) or not (0 <= x < 2**z) or not (0 <= y < 2**z):
        raise ValueError("tuile hors de la carte")

    n = 2**z
    edges = np.arange(TILE + 1, dtype=np.float64) / TILE
    lon_edges = (x + edges) / n * 360.0 - 180.0
    lat_edges = np.degrees(np.arctan(np.sinh(np.pi * (1.0 - 2.0 * (y + edges) / n))))

    tile_west, tile_east = float(lon_edges[0]), float(lon_edges[-1])
    tile_north, tile_south = float(lat_edges[0]), float(lat_edges[-1])

    nj, ni = grid.values.shape
    grid_west = ((grid.lon0 + 180.0) % 360.0) - 180.0
    grid_east = grid_west + (ni - 1) * grid.dlon
    grid_south = grid.lat0
    grid_north = grid.lat0 + (nj - 1) * grid.dlat

    half_lat = grid.dlat * 0.5
    half_lon = grid.dlon * 0.5
    if (
        tile_north < grid_south - half_lat
        or tile_south > grid_north + half_lat
        or tile_east < grid_west - half_lon
        or tile_west > grid_east + half_lon
    ):
        return TRANSPARENT_TILE

    steps = (np.arange(TILE, dtype=np.float64) + 0.5) / TILE
    lon = (x + steps) / n * 360.0 - 180.0
    lat = np.degrees(np.arctan(np.sinh(np.pi * (1.0 - 2.0 * (y + steps) / n))))

    px_dlat = (tile_north - tile_south) / TILE
    px_dlon = (tile_east - tile_west) / TILE

    # Zooms fins (pixel jusqu'à 1,5 maille, z >= 7) : interpolation bilinéaire entre les nœuds, en log1p(mm/h / 0,1), puis classes.
    # Un nœud invalide (NaN, négatif, > 500 mm) compte comme sec ; la valeur ne dépasse jamais le plus fort des quatre nœuds voisins.
    if px_dlat <= 1.5 * grid.dlat and px_dlon <= 1.5 * grid.dlon:
        fj = (lat - grid.lat0) / grid.dlat
        fi = (lon - grid_west) / grid.dlon
        valid_j = (fj >= -0.5) & (fj <= nj - 0.5)
        valid_i = (fi >= -0.5) & (fi <= ni - 0.5)
        if not (valid_j.any() and valid_i.any()):
            return TRANSPARENT_TILE

        rj = np.flatnonzero(valid_j)
        ci = np.flatnonzero(valid_i)
        fj_sub = np.clip(fj[rj], 0.0, nj - 1.0)
        fi_sub = np.clip(fi[ci], 0.0, ni - 1.0)
        j0 = np.floor(fj_sub).astype(np.int64)
        j1 = np.minimum(j0 + 1, nj - 1)
        i0 = np.floor(fi_sub).astype(np.int64)
        i1 = np.minimum(i0 + 1, ni - 1)

        ja, jb = int(j0.min()), int(j1.max()) + 1
        ia, ib = int(i0.min()), int(i1.max()) + 1
        sub = grid.values[ja:jb, ia:ib]
        valid = np.isfinite(sub) & (sub >= 0.0) & (sub <= _MAX_VALID_MM_5MIN)
        if not np.any(valid & (sub >= _MIN_WET_MM_5MIN)):
            return TRANSPARENT_TILE

        clean_mm_h = np.where(valid, sub.astype(np.float32) * np.float32(MM_5MIN_TO_MM_H), np.float32(0.0))
        log_sub = np.log1p(clean_mm_h * np.float32(10.0))

        wy = (fj_sub - j0).astype(np.float32)[:, None]
        wx = (fi_sub - i0).astype(np.float32)[None, :]
        li0 = i0 - ia
        li1 = i1 - ia
        lj0 = j0 - ja
        lj1 = j1 - ja

        # Deux interpolations linéaires séparées (v0 + w * (v1 - v0)) : une zone uniforme garde exactement sa valeur.
        h_left = log_sub[:, li0]
        horiz = h_left + wx * (log_sub[:, li1] - h_left)
        v_top = horiz[lj0]
        bilin_log = v_top + wy * (horiz[lj1] - v_top)

        # Garde le cœur des pics locaux isolés (nœud 1x1 ou noyau 1x2) sans recréer d'escalier sur les bords ni les plateaux.
        # On teste d'abord `is_peak` sur le petit sous-tableau pour ne rien payer sur les tuiles sans pic local.
        pa, pb = max(0, ja - 1), min(nj, jb + 1)
        qa, qb = max(0, ia - 1), min(ni, ib + 1)
        raw_pad = grid.values[pa:pb, qa:qb]
        valid_pad = np.isfinite(raw_pad) & (raw_pad >= 0.0) & (raw_pad <= _MAX_VALID_MM_5MIN)
        mm_h_pad = np.where(valid_pad, raw_pad.astype(np.float32) * np.float32(MM_5MIN_TO_MM_H), np.float32(0.0))
        log_pad = np.log1p(mm_h_pad * np.float32(10.0))
        log_pad = np.pad(
            log_pad,
            ((1 if ja == pa else 0, 1 if pb == jb else 0), (1 if ia == qa else 0, 1 if qb == ib else 0)),
            mode="constant",
        )
        bh, bw = jb - ja, ib - ia
        center = log_pad[1 : 1 + bh, 1 : 1 + bw]
        up = log_pad[0:bh, 1 : 1 + bw]
        down = log_pad[2 : 2 + bh, 1 : 1 + bw]
        left = log_pad[1 : 1 + bh, 0:bw]
        right = log_pad[1 : 1 + bh, 2 : 2 + bw]
        is_peak = (
            (center > _LOG_THRESHOLDS[0])
            & (center >= up)
            & (center >= down)
            & (center >= left)
            & (center >= right)
            & (((center > up).astype(np.uint8) + (center > down) + (center > left) + (center > right)) >= 3)
        )
        if is_peak.any():
            jn = np.clip(np.rint(fj_sub).astype(np.int64), 0, nj - 1)
            in_ = np.clip(np.rint(fi_sub).astype(np.int64), 0, ni - 1)
            ljn = jn - ja
            lin = in_ - ia
            peak_hit = is_peak[np.ix_(ljn, lin)]
            if peak_hit.any():
                d2 = (fj_sub - jn).astype(np.float32)[:, None] ** 2 + (fi_sub - in_).astype(np.float32)[None, :] ** 2
                peak_mask = peak_hit & (d2 <= _PEAK_CORE_RADIUS_SQ)
                if peak_mask.any():
                    nn_vals = center[np.ix_(ljn, lin)]
                    bilin_log = np.where(peak_mask, np.maximum(bilin_log, nn_vals), bilin_log)

        classes_sub = np.searchsorted(_LOG_THRESHOLDS, bilin_log, side="right").astype(np.uint8)
        if not classes_sub.any():
            return TRANSPARENT_TILE
        image = np.zeros((TILE, TILE), dtype=np.uint8)
        image[np.ix_(rj, ci)] = classes_sub
        return encode_png(image)

    # Zooms larges (un pixel couvre plusieurs nœuds) : classe maximale du pixel pour ne pas effacer une averse.
    j_lo = np.ceil((lat_edges[1:] - grid.lat0) / grid.dlat).astype(np.int64)
    j_hi = np.floor((lat_edges[:-1] - grid.lat0) / grid.dlat).astype(np.int64)
    j_c = np.rint((lat - grid.lat0) / grid.dlat).astype(np.int64)
    empty_j = j_lo > j_hi
    j_lo = np.where(empty_j, j_c, j_lo)
    j_hi = np.where(empty_j, j_c, j_hi)
    valid_r = (j_lo < nj) & (j_hi >= 0)
    j_lo = np.clip(j_lo, 0, nj - 1)
    j_hi = np.clip(j_hi, 0, nj - 1)

    i_lo = np.ceil((lon_edges[:-1] - grid_west) / grid.dlon).astype(np.int64)
    i_hi = np.floor((lon_edges[1:] - grid_west) / grid.dlon).astype(np.int64)
    i_c = np.rint((lon - grid_west) / grid.dlon).astype(np.int64)
    empty_i = i_lo > i_hi
    i_lo = np.where(empty_i, i_c, i_lo)
    i_hi = np.where(empty_i, i_c, i_hi)
    valid_c = (i_lo < ni) & (i_hi >= 0)
    i_lo = np.clip(i_lo, 0, ni - 1)
    i_hi = np.clip(i_hi, 0, ni - 1)

    if not (valid_r.any() and valid_c.any()):
        return TRANSPARENT_TILE

    r_idx = np.flatnonzero(valid_r)
    c_idx = np.flatnonzero(valid_c)
    j0 = int(j_lo[r_idx].min())
    j1 = int(j_hi[r_idx].max()) + 1
    i0 = int(i_lo[c_idx].min())
    i1 = int(i_hi[c_idx].max()) + 1

    sub_cls = classify_mm_5min(grid.values[j0:j1, i0:i1])
    if not sub_cls.any():
        return TRANSPARENT_TILE

    row_reduced = np.empty((len(r_idx), i1 - i0), dtype=np.uint8)
    for out_r, r in enumerate(r_idx):
        row_reduced[out_r] = sub_cls[j_lo[r] - j0 : j_hi[r] - j0 + 1].max(axis=0)

    tile_sub = np.empty((len(r_idx), len(c_idx)), dtype=np.uint8)
    for out_c, c in enumerate(c_idx):
        tile_sub[:, out_c] = row_reduced[:, i_lo[c] - i0 : i_hi[c] - i0 + 1].max(axis=1)

    if not tile_sub.any():
        return TRANSPARENT_TILE

    image = np.zeros((TILE, TILE), dtype=np.uint8)
    image[np.ix_(r_idx, c_idx)] = tile_sub
    return encode_png(image)
