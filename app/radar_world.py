"""Radar hors de France : le composite européen OPERA (EUMETNET) et la mosaïque nord-américaine d'ECCC (GeoMet), dans la même
chaîne que les mosaïques de Météo-France (classes d'intensité, images gardées, tuiles PNG de `app/radar_grid.py`).

**OPERA** (fichiers lus le 30/11/2026 par l'API Open Radar Data de MeteoGate) : le composite `DBZH` (production CIRRUS,
réflectivité **maximale** de la colonne, en dBZ) est le seul à 1 km et toutes les 5 minutes ; la pluie de surface (`RATE`,
NIMBUS) n'est qu'à 2 km et toutes les 15 minutes, publiée ~12 min après. Fichier ODIM HDF5 « H5rad 2.4 » de 2,2 Mo : une image
`dataset1/data1/data` de 4 400 x 3 800 réels 64 bits, `nodata` = -9 999 000 (hors couverture, ~48 %), `undetect` = -8 888 000
(rien de mesuré), en projection azimutale équivalente de Lambert (`+proj=laea +lat_0=55 +lon_0=10 +x_0=1950000 +y_0=-2100000`),
pixels de 1 km, coin haut-gauche à (0 ; 0) : la formule ci-dessous reproduit les quatre coins du fichier au millimètre
(`tests/test_radar_world.py`). Les dBZ deviennent des classes de pluie par la relation de Marshall-Palmer Z = 200 R^1,6 (celle du
`RATE` d'OPERA, `zr_a` et `zr_b` de son fichier), et rien n'est dessiné sous **15 dBZ** (~0,34 mm/h) : mesuré sur 6 instants des
29 et 30/11/2026, la réflectivité maximale dès 7 dBZ (0,1 mm/h) mouillait 10,4 % de la zone couverte contre 5,4 % pour le `RATE`
d'OPERA ; dès 15 dBZ, 5,9 % et 97,0 % d'accord avec lui. Là où les deux pleuvent, la classe tirée de la réflectivité maximale
dépasse celle du `RATE` de 0,6 à 1,1 classe : c'est la pluie la plus forte de la colonne, pas celle qui touche le sol.

**GeoMet** (couche WMS `RADAR_1KM_RRAI`, lue le 30/11/2026) : la mosaïque nord-américaine d'ECCC à 1 km, toutes les 6 minutes,
radars canadiens et américains (jusqu'à 180), en mm/h de pluie. GeoMet ne sert que des images (WCS refusé, aucun composite brut
sur le Datamart) : la passerelle en demande une image entière par pas, en Web Mercator alignée sur les pixels de la carte au
zoom 6 (5 477 x 3 394, ~1,7 km au sol à 45° N), avec le style discret `Radar-Rain_Dis-14colors`, dont chaque couleur est une
tranche de mm/h de la légende ; la tranche donne la classe par son minimum (0,1-1 mm/h = classe 1 : la classe 0,5-1 n'existe
donc pas en Amérique du Nord). La couche de neige (`RADAR_1KM_RSNO`) couvre les mêmes échos convertis autrement (491 901 pixels de
pluie sur 491 942 aussi en neige le 30/11 à 09 h 36) : la pluie seule montre donc toutes les précipitations.
"""

from __future__ import annotations

import io
import math
from datetime import UTC, datetime
from typing import Any

import numpy as np

from app.radar_grid import _H5_LOCK, RadarArea, RadarFrame
from app.radar_scale import CODE_LEVELS_MM_H, THRESHOLDS_MM_H, codes_from_mm_h

# ------------------------------------------------------------------------------------------------ OPERA (Europe)

OPERA_ROWS = 4400
OPERA_COLS = 3800
OPERA_PIXEL_M = 1000.0
OPERA_NODATA = -9999000.0
OPERA_UNDETECT = -8888000.0
# Marshall-Palmer, comme le `RATE` d'OPERA : Z = A R^B (Z en mm^6/m^3, R en mm/h).
ZR_A = 200.0
ZR_B = 1.6
# Sous ce seuil, rien n'est dessiné (mesure du 30/11/2026 contre le `RATE` d'OPERA, voir plus haut).
MIN_DBZ = 15.0
# Le début des paliers de `radar_scale` (mm/h) en dBZ.
DBZ_LEVELS = 10.0 * np.log10(ZR_A * CODE_LEVELS_MM_H**ZR_B)
# Lignes lues à la fois (la hauteur d'un bloc compressé du fichier) : 760 x 3 800 réels = 23 Mo au plus, pas 134 Mo d'un coup.
OPERA_BAND_ROWS = 760

_A = 6378137.0
_F = 1 / 298.257223563
_E2 = 2 * _F - _F * _F
_E = _E2**0.5


def _q(phi: Any) -> Any:
    s = np.sin(phi)
    return (1 - _E2) * (s / (1 - _E2 * s * s) - (1 / (2 * _E)) * np.log((1 - _E * s) / (1 + _E * s)))


_QP = _q(np.pi / 2)
_LAT0 = np.radians(55.0)
_LON0 = np.radians(10.0)
_B1 = np.arcsin(_q(_LAT0) / _QP)
_RQ = _A * np.sqrt(_QP / 2)
_D = _A * (np.cos(_LAT0) / np.sqrt(1 - _E2 * np.sin(_LAT0) ** 2)) / (_RQ * np.cos(_B1))
_OPERA_X0 = 1950000.0
_OPERA_Y0 = -2100000.0


def laea(lat: Any, lon: Any) -> tuple[Any, Any]:
    """(x, y) en mètres dans le repère du fichier OPERA (coin haut-gauche à (0 ; 0), y négatif vers le bas)."""
    phi = np.radians(lat)
    lam = np.radians(lon) - _LON0
    beta = np.arcsin(np.clip(_q(phi) / _QP, -1.0, 1.0))
    b = _RQ * np.sqrt(2 / (1 + np.sin(_B1) * np.sin(beta) + np.cos(_B1) * np.cos(beta) * np.cos(lam)))
    x = _OPERA_X0 + b * _D * np.cos(beta) * np.sin(lam)
    y = _OPERA_Y0 + (b / _D) * (np.cos(_B1) * np.sin(beta) - np.sin(_B1) * np.cos(beta) * np.cos(lam))
    return x, y


def project_opera(lat: Any, lon: Any) -> tuple[Any, Any]:
    """Le même point dans le repère commun de `radar_grid` : coin bas-gauche à (0 ; 0), coin haut-gauche à (0 ; hauteur)."""
    x, y = laea(lat, lon)
    return x, y + OPERA_ROWS * OPERA_PIXEL_M


EUROPE = RadarArea(
    slug="europe",
    dpradar="",  # pas une mosaïque de DPRadar
    rows=OPERA_ROWS,
    cols=OPERA_COLS,
    # La boîte (ouest, sud, est, nord) qui contient la grille, calculée en projetant une grille de 0,01° : le bord haut, courbe,
    # monte à 73,9° N au centre, plus haut que ses coins.
    bounds=(-39.54, 31.74, 57.82, 73.93),
    ref_lat=50.0,
    project=project_opera,
    expected_proj=("+proj=laea",),  # vérifiée en nombres par `_is_opera_projection`
    pixel_m=OPERA_PIXEL_M,
)


def encode_dbzh(values: np.ndarray) -> np.ndarray:
    """Codes d'intensité (octet) de réflectivités en dBZ : 0 sous `MIN_DBZ`, sans mesure ou hors couverture."""
    codes = np.zeros(values.shape, dtype=np.uint8)
    wet = values >= MIN_DBZ  # `nodata`, `undetect` et NaN exclus
    codes[wet] = np.searchsorted(DBZ_LEVELS, values[wet], side="right")
    return codes


def mm_h_from_dbzh(values: np.ndarray) -> np.ndarray:
    """La pluie (mm/h, réels 32 bits) de réflectivités en dBZ par Marshall-Palmer ; 0 sous `MIN_DBZ` ou sans mesure.

    Pas encore lue par la passerelle : c'est l'entrée d'une pluie prolongée en Europe (`app/radar_nowcast.py` ne lit aujourd'hui que
    les mm des îles), après le bilan du banc des Antilles."""
    rate = np.zeros(values.shape, dtype=np.float32)
    wet = values >= MIN_DBZ
    rate[wet] = ((10.0 ** (values[wet] / 10.0)) / ZR_A) ** (1.0 / ZR_B)
    return rate


def _text(value: object) -> str:
    return value.decode() if isinstance(value, bytes) else str(value)


# Les paramètres de `where/projdef` qui fixent la grille (le fichier écrit `55.0`, `1950000.0`... : comparés en nombres).
OPERA_PROJ = {"+lat_0": 55.0, "+lon_0": 10.0, "+x_0": 1950000.0, "+y_0": -2100000.0}


def _is_opera_projection(projdef: str) -> bool:
    params = {key: value for key, _, value in (token.partition("=") for token in projdef.split())}
    if params.get("+proj") != "laea" or params.get("+ellps", "WGS84") != "WGS84":
        return False
    try:
        return all(float(params[key]) == value for key, value in OPERA_PROJ.items())
    except (KeyError, ValueError):
        return False


def decode_opera(content: bytes) -> RadarFrame:
    """L'image d'un composite OPERA `DBZH` (réflectivité maximale, 1 km). `ValueError` si le fichier n'est pas celui qu'on sait lire."""
    import h5py  # import tardif, comme dans `radar_grid`

    with _H5_LOCK:
        try:
            f = h5py.File(io.BytesIO(content), "r")
        except OSError as exc:
            raise ValueError(f"fichier HDF5 illisible : {exc}") from exc
        with f:
            try:
                where = f["where"].attrs
                proj = _text(where["projdef"])
                if not _is_opera_projection(proj):
                    raise ValueError(f"projection inattendue : {proj[:120]}")
                if int(where["xsize"]) != OPERA_COLS or int(where["ysize"]) != OPERA_ROWS or float(where["xscale"]) != OPERA_PIXEL_M:
                    raise ValueError("grille inattendue (taille ou pas)")
                if _text(f["what"].attrs["object"]) != "COMP":
                    raise ValueError("pas un composite")
                what = f["dataset1/data1/what"].attrs
                if _text(what["quantity"]) != "DBZH" or float(what["gain"]) != 1.0 or float(what["offset"]) != 0.0:
                    raise ValueError("grandeur inattendue (DBZH, gain 1 attendus)")
                if float(what["nodata"]) != OPERA_NODATA or float(what["undetect"]) != OPERA_UNDETECT:
                    raise ValueError("codes nodata/undetect inattendus")
                when = f["dataset1/what"].attrs
                end = datetime.strptime(_text(when["enddate"]) + _text(when["endtime"]), "%Y%m%d%H%M%S").replace(tzinfo=UTC)
                data = f["dataset1/data1/data"]
                if data.shape != (OPERA_ROWS, OPERA_COLS):
                    raise ValueError("image inattendue")
                codes = np.empty((OPERA_ROWS, OPERA_COLS), dtype=np.uint8)
                for start in range(0, OPERA_ROWS, OPERA_BAND_ROWS):
                    codes[start : start + OPERA_BAND_ROWS] = encode_dbzh(data[start : start + OPERA_BAND_ROWS])
            except KeyError as exc:
                raise ValueError(f"champ absent du fichier : {exc}") from exc
    return RadarFrame(end=end, codes=codes, area=EUROPE)


# ------------------------------------------------------------------------------------------------ GeoMet (Amérique du Nord)

# La grille : les pixels de la carte Web Mercator au zoom 6 (16 384 px pour le tour de la Terre) qui couvrent la boîte de la couche
# `RADAR_1KM_RRAI` (-170,32 à -50 ; 16,93 à 67,19, lue dans ses capacités le 30/11/2026).
WORLD_PX = 16384
MERCATOR_PIXEL_M = 2 * math.pi * 6378137.0 / WORLD_PX  # 2 445,98 m (projetés)
NA_X0, NA_X1 = 440, 5917
NA_Y0, NA_Y1 = 4017, 7411
NA_COLS = NA_X1 - NA_X0
NA_ROWS = NA_Y1 - NA_Y0


def _world_px(lon: Any) -> Any:
    return (np.asarray(lon) + 180.0) / 360.0 * WORLD_PX


def _world_py(lat: Any) -> Any:
    lat = np.clip(np.asarray(lat, dtype=np.float64), -85.05112878, 85.05112878)
    return (1.0 - np.arcsinh(np.tan(np.radians(lat))) / np.pi) / 2.0 * WORLD_PX


def project_north_america(lat: Any, lon: Any) -> tuple[Any, Any]:
    """(x, y) en mètres projetés dans la grille nord-américaine (coin bas-gauche à (0 ; 0))."""
    return (_world_px(lon) - NA_X0) * MERCATOR_PIXEL_M, (NA_Y1 - _world_py(lat)) * MERCATOR_PIXEL_M


def _lon_of(px: float) -> float:
    return px / WORLD_PX * 360.0 - 180.0


def _lat_of(py: float) -> float:
    return math.degrees(math.atan(math.sinh(math.pi * (1 - 2 * py / WORLD_PX))))


NORTH_AMERICA = RadarArea(
    slug="north-america",
    dpradar="",
    rows=NA_ROWS,
    cols=NA_COLS,
    bounds=(round(_lon_of(NA_X0), 2), round(_lat_of(NA_Y1), 2), round(_lon_of(NA_X1), 2), round(_lat_of(NA_Y0), 2)),
    ref_lat=0.0,  # pixels en mètres projetés, comme ceux de l'écran
    project=project_north_america,
    expected_proj=(),
    pixel_m=MERCATOR_PIXEL_M,
)

# La boîte de la requête GetMap (EPSG:3857, x puis y) : exactement la grille.
NA_BBOX_3857 = (
    (NA_X0 - WORLD_PX / 2) * MERCATOR_PIXEL_M,
    (WORLD_PX / 2 - NA_Y1) * MERCATOR_PIXEL_M,
    (NA_X1 - WORLD_PX / 2) * MERCATOR_PIXEL_M,
    (WORLD_PX / 2 - NA_Y0) * MERCATOR_PIXEL_M,
)
GEOMET_LAYER = "RADAR_1KM_RRAI"
GEOMET_STYLE = "Radar-Rain_Dis-14colors"
# Les couleurs du style discret (relevées le 30/11/2026 dans sa légende et dans des images de la couche) et le minimum de leur
# tranche (mm/h). Deux couleurs ont une variante d'un ou deux niveaux (légende contre image) : les deux sont reconnues.
GEOMET_COLORS: tuple[tuple[tuple[int, int, int], float], ...] = (
    ((153, 204, 255), 0.1),
    ((0, 153, 255), 1.0),
    ((0, 255, 102), 2.0),
    ((0, 204, 0), 4.0),
    ((0, 153, 0), 8.0),
    ((0, 102, 0), 12.0),
    ((255, 255, 0), 16.0),
    ((255, 204, 0), 24.0),
    ((255, 153, 0), 32.0),
    ((255, 102, 0), 50.0),
    ((255, 0, 0), 64.0),
    ((255, 2, 153), 100.0),
    ((255, 0, 153), 100.0),
    ((153, 51, 204), 125.0),
    ((102, 0, 153), 200.0),
    ((102, 0, 152), 200.0),
)
# Au-delà de cette part de pixels colorés de couleur inconnue, l'image est refusée (le style a changé : mieux vaut ne rien
# montrer que des classes fausses).
GEOMET_MAX_UNKNOWN = 0.005


def _rgb_key(rgb: np.ndarray) -> np.ndarray:
    return (rgb[..., 0].astype(np.uint32) << 16) | (rgb[..., 1].astype(np.uint32) << 8) | rgb[..., 2].astype(np.uint32)


_KEYS = np.array([(r << 16) | (g << 8) | b for (r, g, b), _ in GEOMET_COLORS], dtype=np.uint32)


def _geomet_codes() -> np.ndarray:
    """Le code de chaque couleur : le milieu (géométrique) de sa tranche, arrêté au premier seuil de notre légende qu'elle
    contient (la tranche 50 à 64 finit au nôtre ; 0,1 à 1 contient notre seuil 0,5 et reste dans la classe de son minimum)."""
    minimums = sorted({minimum for _, minimum in GEOMET_COLORS})
    out = []
    for _, low in GEOMET_COLORS:
        above = [value for value in (*minimums, *THRESHOLDS_MM_H) if value > low]
        out.append(math.sqrt(low * min(above)) if above else low)
    return codes_from_mm_h(np.asarray(out, dtype=np.float32))


_CODES = _geomet_codes()
_ORDER = np.argsort(_KEYS)
_SORTED_KEYS = _KEYS[_ORDER]
_SORTED_CODES = _CODES[_ORDER]


def encode_geomet(rgba: np.ndarray) -> tuple[np.ndarray, int, int]:
    """Codes d'une image RGBA du style discret ; rend aussi le nombre de pixels colorés et celui de couleur inconnue."""
    opaque = rgba[..., 3] > 0
    keys = _rgb_key(rgba[..., :3])
    at = np.clip(np.searchsorted(_SORTED_KEYS, keys), 0, len(_SORTED_KEYS) - 1)
    known = _SORTED_KEYS[at] == keys
    codes = np.where(opaque & known, _SORTED_CODES[at], 0).astype(np.uint8)
    return codes, int(opaque.sum()), int((opaque & ~known).sum())


def decode_geomet(content: bytes, end: datetime) -> RadarFrame:
    """L'image d'un GetMap PNG de la grille nord-américaine. `ValueError` si elle n'a pas la taille attendue ou trop de couleurs
    inconnues."""
    import imagecodecs  # import tardif : seul ce chemin s'en sert ici

    try:
        rgba = imagecodecs.png_decode(content)
    except Exception as exc:  # imagecodecs lève ses propres erreurs
        raise ValueError(f"PNG illisible : {exc}") from exc
    if rgba.ndim != 3 or rgba.shape[0] != NA_ROWS or rgba.shape[1] != NA_COLS or rgba.shape[2] != 4 or rgba.dtype != np.uint8:
        raise ValueError(f"image inattendue : {rgba.shape} {rgba.dtype}")
    codes = np.empty((NA_ROWS, NA_COLS), dtype=np.uint8)
    coloured = unknown = 0
    for start in range(0, NA_ROWS, 512):  # par bandes : les clés de couleur d'un bloc prendraient 74 Mo de plus
        band, opaque, odd = encode_geomet(rgba[start : start + 512])
        codes[start : start + 512] = band
        coloured += opaque
        unknown += odd
    if coloured and unknown > GEOMET_MAX_UNKNOWN * coloured:
        raise ValueError(f"palette inattendue : {unknown} pixels de couleur inconnue sur {coloured}")
    return RadarFrame(end=end, codes=codes, area=NORTH_AMERICA)


WORLD_AREAS: dict[str, RadarArea] = {a.slug: a for a in (EUROPE, NORTH_AMERICA)}
