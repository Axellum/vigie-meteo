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
    TILE,
    TRANSPARENT_TILE,
    SmoothSample,
    _isolated_peak_mask,
    encode_png,
    smooth_codes,
)
from app.radar_scale import CLASS_TO_LOG, CODE_TO_CLASS, THRESHOLDS_MM_H, TileStyle, codes_from_mm_h, edge_of
from app.radar_scale import LOG_THRESHOLDS as _LOG_THRESHOLDS

# Limite physique d'un cumul PIAF de 5 min valide (identique à `piaf_mm_5min` dans meteofrance.py).
_MAX_VALID_MM_5MIN = 500.0
_MIN_WET_MM_5MIN = np.float32(0.0083)
# Cœur (en mailles) et rayon extérieur du cône amorti autour d'un nœud local isolé aux zooms fins (z >= 7).
_PEAK_CORE_RADIUS_SQ = np.float32(0.18 * 0.18)
_PEAK_CONE_RADIUS = 0.65


def grid_bounds(grid: LatLonGrid) -> tuple[float, float, float, float]:
    """Boîte (ouest, sud, est, nord) en degrés WGS84 [-180, 180] couverte par la grille."""
    nj, ni = grid.values.shape
    west = ((grid.lon0 + 180.0) % 360.0) - 180.0
    east = west + (ni - 1) * grid.dlon
    south = grid.lat0
    north = grid.lat0 + (nj - 1) * grid.dlat
    return (round(west, 6), round(south, 6), round(east, 6), round(north, 6))


def _valid_mm_h(values: np.ndarray) -> np.ndarray:
    """Les cumuls 5 min en mm/h ; une valeur invalide (NaN, négative, > 500 mm) compte comme sèche."""
    valid = np.isfinite(values) & (values >= 0.0) & (values <= _MAX_VALID_MM_5MIN)
    return np.where(valid, values.astype(np.float32) * np.float32(MM_5MIN_TO_MM_H), np.float32(0.0))


def classify_mm_5min(values: np.ndarray) -> np.ndarray:
    """Classes d'intensité (0..9) d'un tableau de cumuls 5 min en mm : 0 = sec ou invalide, 1..9 = palette radar."""
    return np.searchsorted(np.asarray(THRESHOLDS_MM_H, dtype=np.float32), _valid_mm_h(values), side="right").astype(np.uint8)


def piaf_tile_png(grid: LatLonGrid, z: int, x: int, y: int, style: TileStyle = "classes") -> bytes:
    """La tuile (z, x, y) Web Mercator d'une grille PIAF : PNG 256 px à palette + transparence, transparent sans pluie.

    Le rendu `smooth` colore les mêmes pixels que `classes` : l'interpolation, qui part des mm du modèle, est la même."""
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

    # Zooms fins (z >= 7, pixel jusqu'à 1,5 maille) : interpolation bilinéaire entre les nœuds, en log1p(mm/h / 0,1), puis classes.
    # Un nœud invalide (NaN, négatif, > 500 mm) compte comme sec ; la valeur ne dépasse jamais le plus fort des quatre nœuds voisins.
    if z >= 7 and px_dlat <= 1.5 * grid.dlat and px_dlon <= 1.5 * grid.dlon:
        fj = (lat - grid.lat0) / grid.dlat
        fi = (lon - grid_west) / grid.dlon
        valid_j = (fj >= -0.5) & (fj <= nj - 0.5)
        valid_i = (fi >= -0.5) & (fi <= ni - 0.5)
        if not (valid_j.any() and valid_i.any()):
            return TRANSPARENT_TILE

        rj = np.flatnonzero(valid_j)
        ci = np.flatnonzero(valid_i)
        fj_raw = fj[rj]
        fi_raw = fi[ci]
        fj_sub = np.clip(fj_raw, 0.0, nj - 1.0)
        fi_sub = np.clip(fi_raw, 0.0, ni - 1.0)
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
        def bilinear(logs: np.ndarray) -> np.ndarray:
            h_left = logs[:, li0]
            horiz = h_left + wx * (logs[:, li1] - h_left)
            v_top = horiz[lj0]
            return v_top + wy * (horiz[lj1] - v_top)

        bilin_log = bilinear(log_sub)

        # Garde le cœur des pics isolés (1x1 ou doublet 8-connexe, classe native >= 2) avec un profil conique amorti
        # vers le bilinéaire (anneaux 6-7-8 autour du 9) et une boîte cœur calée sur le pas pixel à z=7/8, uniquement
        # sur les pixels déjà humides (`bilin_log >= _LOG_THRESHOLDS[0]`) et avant écrêtage des coordonnées.
        pa, pb = max(0, ja - 2), min(nj, jb + 2)
        qa, qb = max(0, ia - 2), min(ni, ib + 2)
        cls_ext = classify_mm_5min(grid.values[pa:pb, qa:qb])
        bh, bw = jb - ja, ib - ia
        if int(cls_ext.max()) >= 2:
            pad_top, pad_bottom = 2 - (ja - pa), 2 - (pb - jb)
            pad_left, pad_right = 2 - (ia - qa), 2 - (qb - ib)
            cls_pad = (
                np.pad(cls_ext, ((pad_top, pad_bottom), (pad_left, pad_right)), mode="constant")
                if (pad_top or pad_bottom or pad_left or pad_right)
                else cls_ext
            )
            is_peak = _isolated_peak_mask(cls_pad, 2, 2 + bh, 2, 2 + bw)
            if is_peak is not None:
                # Les pics sont rares : seules les lignes et les colonnes de pixels qui en touchent un lisent le masque.
                peak_rows = is_peak.any(axis=1)
                peak_cols = is_peak.any(axis=0)
                near_y = np.flatnonzero(peak_rows[lj0] | peak_rows[lj1])
                near_x = np.flatnonzero(peak_cols[li0] | peak_cols[li1])
                p00 = is_peak[np.ix_(lj0[near_y], li0[near_x])]
                p01 = is_peak[np.ix_(lj0[near_y], li1[near_x])]
                p10 = is_peak[np.ix_(lj1[near_y], li0[near_x])]
                p11 = is_peak[np.ix_(lj1[near_y], li1[near_x])]
                wet_mask = bilin_log[np.ix_(near_y, near_x)] >= _LOG_THRESHOLDS[0]
                any_peak = (p00 | p01 | p10 | p11) & wet_mask
                if any_peak.any():
                    hit_y, hit_x = np.nonzero(any_peak)
                    hy, hx = near_y[hit_y], near_x[hit_x]
                    r_core = float(np.sqrt(float(_PEAK_CORE_RADIUS_SQ)))
                    r_cone = max(_PEAK_CONE_RADIUS, r_core + 1e-6)
                    sx = float(px_dlon / grid.dlon)
                    sy_all = np.abs(lat_edges[rj] - lat_edges[rj + 1]) / grid.dlat
                    sy_h = sy_all[hy]
                    fj_h = fj_raw[hy]
                    fi_h = fi_raw[hx]
                    base_h = bilin_log[hy, hx]
                    best_h = base_h.copy()
                    for pm, r_idx, lj_c, c_idx, li_c in (
                        (p00, j0, lj0, i0, li0),
                        (p01, j0, lj0, i1, li1),
                        (p10, j1, lj1, i0, li0),
                        (p11, j1, lj1, i1, li1),
                    ):
                        m_sub = pm[hit_y, hit_x]
                        if not m_sub.any():
                            continue
                        # Unclipped distance (fj_raw, fi_raw) so border clamping never widens the cone outside the grid.
                        dy = np.abs(fj_h - r_idx[hy])
                        dx = np.abs(fi_h - c_idx[hx])
                        dist = np.hypot(dx, dy)
                        in_px_box = (dx <= 0.505 * sx) & (dy <= 0.505 * sy_h)
                        w = np.clip((r_cone - dist) / (r_cone - r_core), 0.0, 1.0)
                        w = np.where(in_px_box, 1.0, w).astype(np.float32)
                        peak_vals = log_sub[lj_c[hy], li_c[hx]]
                        cand = base_h + w * (peak_vals - base_h)
                        best_h = np.where(m_sub, np.maximum(best_h, cand), best_h)
                    bilin_log[hy, hx] = best_h

        classes_sub = np.searchsorted(_LOG_THRESHOLDS, bilin_log, side="right").astype(np.uint8)
        if not classes_sub.any():
            return TRANSPARENT_TILE
        image = np.zeros((TILE, TILE), dtype=np.uint8)
        if style == "smooth":
            edge = image.copy()
            image[np.ix_(rj, ci)] = smooth_codes(bilin_log, classes_sub > 0)
            edge[np.ix_(rj, ci)] = edge_of(bilinear(CLASS_TO_LOG[classify_mm_5min(sub)]))
            return SmoothSample(image, edge, image > 0).png()
        image[np.ix_(rj, ci)] = classes_sub
        return encode_png(image)

    # Zooms larges (un pixel couvre plusieurs nœuds) : intensité maximale du pixel pour ne pas effacer une averse.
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

    sub = _valid_mm_h(grid.values[j0:j1, i0:i1])
    if float(sub.max()) < THRESHOLDS_MM_H[0]:
        return TRANSPARENT_TILE

    row_reduced = np.empty((len(r_idx), i1 - i0), dtype=np.float32)
    for out_r, r in enumerate(r_idx):
        row_reduced[out_r] = sub[j_lo[r] - j0 : j_hi[r] - j0 + 1].max(axis=0)

    reduced = np.empty((len(r_idx), len(c_idx)), dtype=np.float32)
    for out_c, c in enumerate(c_idx):
        reduced[:, out_c] = row_reduced[:, i_lo[c] - i0 : i_hi[c] - i0 + 1].max(axis=1)

    tile_sub = codes_from_mm_h(reduced)
    if not tile_sub.any():
        return TRANSPARENT_TILE

    image = np.zeros((TILE, TILE), dtype=np.uint8)
    image[np.ix_(r_idx, c_idx)] = tile_sub
    if style == "smooth":
        return SmoothSample(image, None, image > 0).png()
    return encode_png(CODE_TO_CLASS[image])
