"""Mosaïque radar Météo-France (lame d'eau, métropole) : lecture du fichier HDF5, projection, tuiles PNG.

Fichier lu le 18/11/2026 (`DPRadar/v1/mosaiques/METROPOLE/observations/LAME_D_EAU/produit?maille=500`, HDF5 « H5rad 2.3 »,
2 Mo) : une image `dataset1/data1/data` de 3 472 x 3 472 entiers 16 bits, `ACRR` (cumul sur 5 min, `gain` 0,01 mm, `0` = sec,
`65535` = hors couverture des radars, 51 % de la grille), en projection stéréographique polaire (`+proj=stere +lat_0=90
+lon_0=0 +lat_ts=45 +ellps=WGS84`), pixels de 500 m, coin haut-gauche à (0 ; 1 736 000) m. La formule de projection
reproduit les quatre coins du fichier à 4 mm près (`tests/test_radar_grid.py`) ; le calage a été comparé à la carte PIAF
(corrélation maximale sans décalage, nettement plus basse à 4 pixels).

La carte est gardée sous forme de classes d'intensité (octet par pixel), pas en mm : c'est tout ce que la tuile montre.
Pas de h5py hors de ce module, pas de pyproj : la projection est écrite ici (numpy).

Trois mosaïques d'outre-mer (`ANTILLES`, `REUNION`, `NOUVELLE-CALEDONIE`, fichiers lus le 21/11/2026) ont le même format
HDF5 (`ACRR` 0,01 mm, 500 m, `65535` hors portée) mais une grille rectangulaire en projection **Mercator** (`+proj=merc
+lat_ts=...` avec fausse origine : le coin haut-gauche est à (0 ; hauteur) comme en métropole). Chaque zone est décrite par un
`RadarArea` ; les fonctions prennent la zone de l'image (par défaut la métropole, comme avant).
"""

from __future__ import annotations

import io
import struct
import threading
import zlib
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

import numpy as np

# Serialize libhdf5 calls across worker threads (h5py / libhdf5 may not be built thread-safe).
_H5_LOCK = threading.Lock()

SIZE = 3472  # grille de la métropole (carrée) ; les autres zones ont leur `RadarArea.rows` / `cols`
PIXEL_M = 500.0
TOP_M = SIZE * PIXEL_M  # ordonnée du bord haut de l'image de la métropole (le bord gauche est à x = 0)
EXPECTED_PROJ = ("+proj=stere", "+lat_0=90", "+lon_0=0", "+lat_ts=45", "+ellps=WGS84", "+x_0=619652.07", "+y_0=5262818.34")
UNDETECT = 65534
NODATA = 65535
# 5 min d'accumulation en mm -> mm/h
MM_5MIN_TO_MM_H = 12.0

# Seuils des classes d'intensité (mm/h) : en dessous du premier, ou hors couverture, rien n'est dessiné.
THRESHOLDS_MM_H = (0.1, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0)
# Une intensité représentative (mm/h) par classe 0..9, et son logarithme, pour l'interpolation bilinéaire des zooms fins.
_CLASS_TO_MM_H = np.array([0.0, 0.25, 0.72, 1.45, 2.85, 5.70, 11.3, 22.6, 45.2, 80.0], dtype=np.float32)
_CLASS_TO_LOG = np.log1p(_CLASS_TO_MM_H * np.float32(10.0))
_LOG_THRESHOLDS = np.log1p(np.asarray(THRESHOLDS_MM_H, dtype=np.float32) * np.float32(10.0))
# Rayon (en mailles) autour du centre d'un pic local isolé où l'on garde au moins la classe du pic.
_PEAK_CORE_RADIUS_SQ = np.float32(0.35 * 0.35)
# Une couleur (R, V, B, A) par classe 1..9 ; la classe 0 est transparente.
PALETTE = (
    (0, 0, 0, 0),
    (166, 206, 227, 170),
    (96, 165, 250, 200),
    (37, 99, 235, 215),
    (34, 197, 94, 225),
    (250, 204, 21, 235),
    (249, 115, 22, 240),
    (220, 38, 38, 245),
    (162, 28, 175, 250),
    (88, 28, 135, 255),
)

def legend() -> list[dict[str, object]]:
    """Les classes 1..9 : intensité minimale (mm/h), couleur `#rrggbb` et opacité propre, pour les clients qui dessinent une légende."""
    return [
        {"min_mm_h": minimum, "color": "#%02x%02x%02x" % rgba[:3], "alpha": round(rgba[3] / 255, 2)}
        for minimum, rgba in zip(THRESHOLDS_MM_H, PALETTE[1:], strict=True)
    ]


# Boîte (ouest, sud, est, nord) en degrés qui contient la grille : coins du fichier du 18/11/2026.
BOUNDS = (-9.97, 37.45, 17.57, 53.67)

TILE = 256
MIN_ZOOM = 3
MAX_ZOOM = 10

_A = 6378137.0
_F = 1 / 298.257223563
_E = (2 * _F - _F * _F) ** 0.5
_X0 = 619652.07
_Y0 = 5262818.34


def _t(phi: np.ndarray | float) -> np.ndarray | float:
    s = np.sin(phi)
    return np.tan(np.pi / 4 - phi / 2) / (((1 - _E * s) / (1 + _E * s)) ** (_E / 2))


_PHI_C = np.radians(45.0)
_M_C = np.cos(_PHI_C) / np.sqrt(1 - (_E * np.sin(_PHI_C)) ** 2)
_T_C = _t(_PHI_C)


def project(lat: np.ndarray | float, lon: np.ndarray | float) -> tuple[np.ndarray, np.ndarray]:
    """(x, y) en mètres, dans le repère du fichier, d'un point latitude/longitude WGS84 (stéréographique polaire nord)."""
    rho = _A * _M_C * _t(np.radians(lat)) / _T_C
    lam = np.radians(lon)
    return _X0 + rho * np.sin(lam), _Y0 - rho * np.cos(lam)


@dataclass(frozen=True)
class RadarArea:
    """Une mosaïque de DPRadar : son nom chez Météo-France, sa grille, sa projection et sa boîte."""

    slug: str  # le nom dans nos adresses (`/v1/radar/{slug}/...`)
    dpradar: str  # le nom de la zone dans l'API DPRadar
    rows: int
    cols: int
    bounds: tuple[float, float, float, float]  # ouest, sud, est, nord (degrés)
    ref_lat: float  # latitude où l'on calcule la taille d'un pixel d'écran (réduction de l'image)
    project: Callable[[Any, Any], tuple[Any, Any]]
    expected_proj: tuple[str, ...]
    # Le côté d'un pixel dans le repère de `project` : 500 m pour les mosaïques de Météo-France, 1 km pour OPERA, et un pixel de
    # la carte Web Mercator au zoom 6 pour l'Amérique du Nord (`app/radar_world.py`).
    pixel_m: float = PIXEL_M

    @property
    def top_m(self) -> float:
        return self.rows * self.pixel_m


def mercator(lat_ts: float, x0: float, y0: float) -> Callable[[Any, Any], tuple[Any, Any]]:
    """La projection Mercator ellipsoïdale à latitude d'échelle vraie `lat_ts` (`+proj=merc`) et fausse origine (`x0`, `y0`)."""
    phi_ts = np.radians(lat_ts)
    k0 = np.cos(phi_ts) / np.sqrt(1 - (_E * np.sin(phi_ts)) ** 2)

    def project_mercator(lat: Any, lon: Any) -> tuple[Any, Any]:
        phi = np.radians(lat)
        sin_phi = np.sin(phi)
        psi = np.arcsinh(np.tan(phi)) - _E * np.arctanh(_E * sin_phi)
        return x0 + _A * k0 * np.radians(lon), y0 + _A * k0 * psi

    return project_mercator


METROPOLE = RadarArea(
    slug="france",
    dpradar="METROPOLE",
    rows=SIZE,
    cols=SIZE,
    bounds=BOUNDS,
    ref_lat=46.5,
    project=project,
    expected_proj=EXPECTED_PROJ,
)
# Fichiers lus le 21/11/2026 (`where/projdef`, `xsize`, `ysize`, coins `UL_lat`...) ; `bounds` = (UL_lon, LL_lat, UR_lon, UL_lat).
ANTILLES = RadarArea(
    slug="antilles",
    dpradar="ANTILLES",
    rows=2310,
    cols=1930,
    bounds=(-66.0, 10.59, -57.0, 21.0),
    ref_lat=16.0,
    project=mercator(15.501, 7081535.14, -1135674.47),
    expected_proj=("+proj=merc", "+lat_ts=15.501", "+x_0=7081535.14", "+y_0=-1135674.47"),
)
REUNION = RadarArea(
    slug="reunion",
    dpradar="REUNION",
    rows=2000,
    cols=2300,
    bounds=(51.0, -25.02, 62.02, -16.0),
    ref_lat=-20.5,
    project=mercator(-20.387, -5323837.27, 2681326.18),
    expected_proj=("+proj=merc", "+lat_ts=-20.387", "+x_0=-5323837.27", "+y_0=2681326.18"),
)
NOUVELLE_CALEDONIE = RadarArea(
    slug="new-caledonia",
    dpradar="NOUVELLE-CALEDONIE",
    rows=2528,
    cols=2528,
    bounds=(159.7, -27.27, 171.58, -16.2),
    ref_lat=-22.0,
    project=mercator(-17.0, -17005787.17, 3001128.55),
    expected_proj=("+proj=merc", "+lat_ts=-17", "+x_0=-17005787.17", "+y_0=3001128.55"),
)
AREAS: dict[str, RadarArea] = {a.slug: a for a in (METROPOLE, ANTILLES, REUNION, NOUVELLE_CALEDONIE)}


def classify(values: np.ndarray) -> np.ndarray:
    """Classes d'intensité (octet) d'une image ACRR brute : 0 = pas de pluie ou hors couverture, 1..9 = intensité croissante.

    Traitée par bandes de lignes : d'un bloc, `searchsorted` rendrait 8 octets par pixel (96 Mo) et la conversion en mm/h
    48 Mo de plus, de quoi dépasser la mémoire de la passerelle."""
    thresholds = np.asarray(THRESHOLDS_MM_H, dtype=np.float32)
    classes = np.empty(values.shape, dtype=np.uint8)
    for start in range(0, values.shape[0], 256):
        band = values[start : start + 256]
        mm_h = band.astype(np.float32) * (0.01 * MM_5MIN_TO_MM_H)
        out = np.searchsorted(thresholds, mm_h, side="right").astype(np.uint8)
        out[band >= UNDETECT] = 0
        classes[start : start + 256] = out
    return classes


@dataclass
class RadarFrame:
    """Une image : la fin de ses 5 minutes de cumul et ses classes d'intensité."""

    end: datetime
    classes: np.ndarray  # uint8, (area.rows, area.cols)
    area: RadarArea = METROPOLE
    _pools: dict[int, np.ndarray] = field(default_factory=dict, repr=False)
    _pools_lock: threading.Lock = field(default_factory=threading.Lock, init=False, repr=False, compare=False)

    @property
    def epoch(self) -> int:
        return int(self.end.timestamp())

    def pooled(self, factor: int) -> np.ndarray:
        """L'image réduite d'un facteur 1, 2, 4 ou 8 : la classe maximale de chaque bloc (une averse reste visible)."""
        if factor == 1:
            return self.classes
        if factor not in (2, 4, 8):
            raise ValueError("facteur de réduction inconnu")
        with self._pools_lock:
            if factor not in self._pools:
                rows, cols = self.classes.shape
                padded_rows, padded_cols = -(-rows // factor) * factor, -(-cols // factor) * factor
                image = self.classes
                if (padded_rows, padded_cols) != (rows, cols):  # une grille qui n'est pas un multiple du facteur : bord complété de zéros
                    image = np.zeros((padded_rows, padded_cols), dtype=np.uint8)
                    image[:rows, :cols] = self.classes
                self._pools[factor] = image.reshape(padded_rows // factor, factor, padded_cols // factor, factor).max(axis=(1, 3))
            return self._pools[factor]


def _text(value: object) -> str:
    """Un attribut HDF5 texte : octets dans le vrai fichier, `str` selon la version de h5py."""
    return value.decode() if isinstance(value, bytes) else str(value)


# Écart toléré entre la projection d'un fichier et celle attendue, par paramètre numérique. Le 14/12/2026 Météo-France a écrit
# les fausses origines en simple précision (`+x_0` de 0,01 m, `+y_0` de 0,16 m ; jusqu'à 0,83 m pour la Nouvelle-Calédonie) pour un
# pixel de 500 m : la comparaison du texte exact a alors refusé tous les fichiers pendant presque quatre jours. Les fausses
# origines se comparent donc à 2 m près, les angles à 0,001 degré.
PROJ_TOLERANCE_M = 2.0
PROJ_TOLERANCE_DEG = 0.001
_PROJ_METRIC = ("x_0", "y_0")


def _proj_parameters(text: str) -> dict[str, str]:
    """Les paramètres `+clé=valeur` d'une définition PROJ (un `+clé` seul vaut une chaîne vide)."""
    out: dict[str, str] = {}
    for token in text.split():
        if token.startswith("+"):
            key, _, value = token[1:].partition("=")
            out[key] = value
    return out


def projection_matches(proj: str, expected: tuple[str, ...]) -> bool:
    """La définition PROJ `proj` du fichier a-t-elle tous les paramètres `expected` : le texte pour un nom, les nombres à une
    tolérance près (`PROJ_TOLERANCE_M` pour les fausses origines, `PROJ_TOLERANCE_DEG` pour les angles)."""
    found = _proj_parameters(proj)
    for token in expected:
        (key, value), = _proj_parameters(token).items()
        if key not in found:
            return False
        try:
            wanted, got = float(value), float(found[key])
        except ValueError:
            if found[key] != value:
                return False
            continue
        if abs(wanted - got) > (PROJ_TOLERANCE_M if key in _PROJ_METRIC else PROJ_TOLERANCE_DEG):
            return False
    return True


def decode_hdf5(content: bytes, area: RadarArea = METROPOLE) -> RadarFrame:
    """L'image d'un fichier mosaïque `LAME_D_EAU` à 500 m de cette zone. `ValueError` si le fichier n'est pas celui qu'on sait lire."""
    end, data = read_hdf5(content, area)
    return RadarFrame(end=end, classes=classify(data), area=area)


def read_hdf5(content: bytes, area: RadarArea = METROPOLE) -> tuple[datetime, np.ndarray]:
    """La fin du cumul et l'image brute (`ACRR`, uint16 en 0,01 mm) d'un fichier `LAME_D_EAU` à 500 m de cette zone (pour la
    pluie prolongée des îles, `app/radar_nowcast.py`). `ValueError` si le fichier n'est pas celui qu'on sait lire."""
    import h5py  # import tardif : la bibliothèque est lourde et seul ce chemin s'en sert

    with _H5_LOCK:
        try:
            f = h5py.File(io.BytesIO(content), "r")
        except OSError as exc:
            raise ValueError(f"fichier HDF5 illisible : {exc}") from exc
        with f:
            try:
                where = f["where"].attrs
                proj = _text(where["projdef"])
                if not projection_matches(proj, area.expected_proj):
                    raise ValueError(f"projection inattendue : {proj[:120]}")
                if int(where["xsize"]) != area.cols or int(where["ysize"]) != area.rows or float(where["xscale"]) != PIXEL_M:
                    raise ValueError("grille inattendue (taille ou pas)")
                what = f["dataset1/data1/what"].attrs
                quantity = _text(what["quantity"])
                if quantity != "ACRR" or float(what["gain"]) != 0.01 or float(what["offset"]) != 0.0:
                    raise ValueError("grandeur inattendue (ACRR, 0,01 mm attendus)")
                if int(what["nodata"]) != NODATA or int(what["undetect"]) != UNDETECT:
                    raise ValueError("codes nodata/undetect inattendus")
                when = f["dataset1/what"].attrs
                end = datetime.strptime(_text(when["enddate"]) + _text(when["endtime"]), "%Y%m%d%H%M%S").replace(tzinfo=UTC)
                data = f["dataset1/data1/data"][:]
            except KeyError as exc:
                raise ValueError(f"champ absent du fichier : {exc}") from exc
    if data.shape != (area.rows, area.cols) or data.dtype != np.uint16:
        raise ValueError("image inattendue")
    return end, data


# ------------------------------------------------------------------------------------------------ tuiles


def _chunk(kind: bytes, payload: bytes) -> bytes:
    return struct.pack(">I", len(payload)) + kind + payload + struct.pack(">I", zlib.crc32(kind + payload) & 0xFFFFFFFF)


def encode_png(indexed: np.ndarray) -> bytes:
    """Un PNG à palette (8 bits) de l'image de classes ; la transparence vient de la table `tRNS`."""
    height, width = indexed.shape
    rows = np.zeros((height, width + 1), dtype=np.uint8)  # un octet de filtre (0) devant chaque ligne
    rows[:, 1:] = indexed
    palette = b"".join(bytes(c[:3]) for c in PALETTE)
    alpha = bytes(c[3] for c in PALETTE)
    return (
        b"\x89PNG\r\n\x1a\n"
        + _chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 3, 0, 0, 0))
        + _chunk(b"PLTE", palette)
        + _chunk(b"tRNS", alpha)
        + _chunk(b"IDAT", zlib.compress(rows.tobytes(), 6))
        + _chunk(b"IEND", b"")
    )


TRANSPARENT_TILE = encode_png(np.zeros((TILE, TILE), dtype=np.uint8))


def pool_factor(zoom: int, ref_lat: float = 46.5, pixel_m: float = PIXEL_M) -> int:
    """Le facteur de réduction de l'image à ce zoom : un pixel d'écran vaut 1 à 8 pixels de la grille (500 m par défaut), calculé à
    la latitude de la zone (une grille en Web Mercator, dont les pixels se mesurent comme ceux de l'écran, passe `ref_lat` = 0)."""
    metres_per_pixel = 156543.03 * np.cos(np.radians(ref_lat)) / (2**zoom)
    for factor in (1, 2, 4):
        if metres_per_pixel < 2 * factor * pixel_m:
            return factor
    return 8


def _tile_lonlat_1d(z: int, x: int, y: int) -> tuple[np.ndarray, np.ndarray]:
    """Les longitudes `(1, TILE)` et latitudes `(TILE, 1)` du centre des pixels de la tuile (z, x, y), à diffuser l'une sur l'autre
    (256 + 256 calculs trigonométriques au lieu de 65 536)."""
    n = 2**z
    steps = (np.arange(TILE) + 0.5) / TILE
    lon = ((x + steps) / n * 360.0 - 180.0)[None, :]
    lat = np.degrees(np.arctan(np.sinh(np.pi * (1.0 - 2.0 * (y + steps) / n))))[:, None]
    return lon, lat


def tile_lonlat(z: int, x: int, y: int) -> tuple[np.ndarray, np.ndarray]:
    """Les longitudes et latitudes (degrés, WGS84) du centre des 256 x 256 pixels de la tuile (z, x, y), lignes du nord au sud."""
    lon, lat = _tile_lonlat_1d(z, x, y)
    lon_grid, lat_grid = np.meshgrid(lon[0], lat[:, 0])
    return lon_grid, lat_grid


def _isolated_peak_mask(classes: np.ndarray, ra: int, rb: int, ca: int, cb: int) -> np.ndarray | None:
    """Masque `(rb - ra, cb - ca)` des sommets locaux isolés (`1x1` ou doublet `1x2` / `2x1` de classe >= 2).

    Utilise une marge de 2 mailles (complétée par 0 hors de la grille) afin de vérifier aussi les voisins du second
    sommet d'un doublet : les extrémités d'une crête `1x3` ou `1x10`, d'un coude, d'une marche ou d'un plateau sont
    exclues, et le résultat est identique de part et d'autre d'une frontière de tuile. Retourne `None` s'il n'y a aucun pic.
    """
    rows, cols = classes.shape
    bh, bw = rb - ra, cb - ca
    pa, pb = max(0, ra - 2), min(rows, rb + 2)
    qa, qb = max(0, ca - 2), min(cols, cb + 2)
    pad_top, pad_bottom = 2 - (ra - pa), 2 - (pb - rb)
    pad_left, pad_right = 2 - (ca - qa), 2 - (qb - cb)
    sub_ext = classes[pa:pb, qa:qb]
    if int(sub_ext.max()) < 2:
        return None
    if pad_top or pad_bottom or pad_left or pad_right:
        pad_sub = np.pad(sub_ext, ((pad_top, pad_bottom), (pad_left, pad_right)), mode="constant")
    else:
        pad_sub = sub_ext

    c1 = pad_sub[1 : bh + 3, 1 : bw + 3]
    u1 = pad_sub[0 : bh + 2, 1 : bw + 3]
    d1 = pad_sub[2 : bh + 4, 1 : bw + 3]
    l1 = pad_sub[1 : bh + 3, 0 : bw + 2]
    r1 = pad_sub[1 : bh + 3, 2 : bw + 4]
    top1 = (c1 >= 2) & (c1 >= u1) & (c1 >= d1) & (c1 >= l1) & (c1 >= r1)
    if not top1[1 : 1 + bh, 1 : 1 + bw].any():
        return None

    strict1 = (c1 > u1).astype(np.uint8) + (c1 > d1) + (c1 > l1) + (c1 > r1)
    cc = c1[1 : 1 + bh, 1 : 1 + bw]
    single = (cc >= 2) & (strict1[1 : 1 + bh, 1 : 1 + bw] == 4)
    end1 = top1 & (strict1 == 3)
    end_c = end1[1 : 1 + bh, 1 : 1 + bw]
    if end_c.any():
        pair = end_c & (
            ((cc == c1[0:bh, 1 : 1 + bw]) & end1[0:bh, 1 : 1 + bw])
            | ((cc == c1[2 : 2 + bh, 1 : 1 + bw]) & end1[2 : 2 + bh, 1 : 1 + bw])
            | ((cc == c1[1 : 1 + bh, 0:bw]) & end1[1 : 1 + bh, 0:bw])
            | ((cc == c1[1 : 1 + bh, 2 : 2 + bw]) & end1[1 : 1 + bh, 2 : 2 + bw])
        )
        mask = single | pair
    else:
        mask = single
    return mask if mask.any() else None


def _sample_bilinear(
    classes: np.ndarray,
    area: RadarArea,
    px: np.ndarray,
    py: np.ndarray,
    *,
    preserve_peaks: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Les classes aux points donnés, interpolées entre les centres des mailles (en log1p(mm/h / 0,1)) puis reclassées.

    Utilisée là où l'image n'est pas réduite (`pool_factor` = 1). Hors couverture, une maille vaut 0 (sec) : l'interpolation
    ne dépasse jamais la plus forte des quatre mailles voisines, donc ne crée pas de pluie là où aucune n'est mesurée."""
    cell = area.pixel_m
    rows, cols = classes.shape
    fx_raw = px / cell
    fy_raw = (area.top_m - py) / cell
    inside = (fx_raw >= 0.0) & (fx_raw < cols) & (fy_raw >= 0.0) & (fy_raw < rows)
    if not inside.any():
        return np.zeros(px.shape, dtype=np.uint8), inside

    all_in = bool(inside.all())
    # Le centre d'une maille est en (col + 0,5, row + 0,5) * maille ; la demi-maille du bord prend la valeur de la maille du bord.
    fx = np.clip((fx_raw if all_in else fx_raw[inside]) - 0.5, 0.0, cols - 1.0).ravel()
    fy = np.clip((fy_raw if all_in else fy_raw[inside]) - 0.5, 0.0, rows - 1.0).ravel()
    c0 = fx.astype(np.int32)
    r0 = fy.astype(np.int32)
    c1 = np.minimum(c0 + 1, cols - 1)
    r1 = np.minimum(r0 + 1, rows - 1)

    ra, rb = int(r0.min()), int(r1.max()) + 1
    ca, cb = int(c0.min()), int(c1.max()) + 1
    sub = classes[ra:rb, ca:cb]
    if not sub.any():
        return np.zeros(px.shape, dtype=np.uint8), inside

    sw = cb - ca
    lr0 = (r0 - ra) * sw
    lr1 = (r1 - ra) * sw
    lc0 = c0 - ca
    lc1 = c1 - ca
    sub_flat = _CLASS_TO_LOG[np.minimum(sub, 9)].ravel()
    v00 = sub_flat[lr0 + lc0]
    v01 = sub_flat[lr0 + lc1]
    v10 = sub_flat[lr1 + lc0]
    v11 = sub_flat[lr1 + lc1]

    wx = (fx - c0).astype(np.float32)
    wy = (fy - r0).astype(np.float32)
    h0 = v00 + wx * (v01 - v00)
    h1 = v10 + wx * (v11 - v10)
    val = h0 + wy * (h1 - h0)

    # Aux zooms fins (z >= 7), préserve la classe au cœur (r <= 0,35 maille) des pics isolés (1x1 ou 1x2) uniquement
    # sur les pixels déjà humides (`val >= _LOG_THRESHOLDS[0]`) pour ne jamais étendre la surface mouillée.
    if preserve_peaks:
        is_peak = _isolated_peak_mask(classes, ra, rb, ca, cb)
        if is_peak is not None:
            cn_rel = np.where(wx >= np.float32(0.5), lc1, lc0)
            rn_rel = np.where(wy >= np.float32(0.5), r1 - ra, r0 - ra)
            peak_hit = is_peak[rn_rel, cn_rel] & (val >= _LOG_THRESHOLDS[0])
            if peak_hit.any():
                hit_idx = np.flatnonzero(peak_hit)
                fx_in = (fx_raw if all_in else fx_raw[inside]).ravel()
                fy_in = (fy_raw if all_in else fy_raw[inside]).ravel()
                cn_abs = cn_rel[hit_idx] + ca
                rn_abs = rn_rel[hit_idx] + ra
                dx = fx_in[hit_idx] - (cn_abs.astype(np.float64) + 0.5)
                dy = fy_in[hit_idx] - (rn_abs.astype(np.float64) + 0.5)
                in_core = (dx * dx + dy * dy) <= float(_PEAK_CORE_RADIUS_SQ)
                if in_core.any():
                    core_idx = hit_idx[in_core]
                    cls_nn = np.minimum(sub[rn_rel[core_idx], cn_rel[core_idx]], 9)
                    val[core_idx] = np.maximum(val[core_idx], _CLASS_TO_LOG[cls_nn])

    out = np.searchsorted(_LOG_THRESHOLDS, val, side="right").astype(np.uint8)
    if all_in:
        return out.reshape(px.shape), inside
    image = np.zeros(px.shape, dtype=np.uint8)
    image[inside] = out
    return image, inside


def sample_classes(frame: RadarFrame, z: int, lon_grid: np.ndarray, lat_grid: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Les classes de l'image aux points donnés (interpolées si l'image n'est pas réduite au zoom `z`, sinon lues dans l'image
    réduite) et où ces points tombent dans la grille de l'image."""
    area = frame.area
    px, py = area.project(lat_grid, lon_grid)
    target_shape = np.broadcast_shapes(lat_grid.shape, lon_grid.shape)
    if px.shape != target_shape or py.shape != target_shape:
        px, py = np.broadcast_arrays(
            np.broadcast_to(px, target_shape),
            np.broadcast_to(py, target_shape),
        )
    factor = pool_factor(z, area.ref_lat, area.pixel_m)
    if factor == 1:
        return _sample_bilinear(frame.classes, area, px, py, preserve_peaks=z >= 7)
    cell = area.pixel_m * factor
    col = np.floor(px / cell).astype(np.int64)
    row = np.floor((area.top_m - py) / cell).astype(np.int64)
    pooled = frame.pooled(factor)
    inside = (col >= 0) & (col < pooled.shape[1]) & (row >= 0) & (row < pooled.shape[0])
    image = np.zeros(target_shape, dtype=np.uint8)
    if inside.any():
        image[inside] = pooled[row[inside], col[inside]]
    return image, inside


def tile_png(frame: RadarFrame, z: int, x: int, y: int) -> bytes:
    """La tuile (z, x, y) de la carte Web Mercator (schéma « slippy map ») : PNG de 256 px, transparent où il ne pleut pas."""
    if not (0 <= z <= MAX_ZOOM) or not (0 <= x < 2**z) or not (0 <= y < 2**z):
        raise ValueError("tuile hors de la carte")
    lon_grid, lat_grid = _tile_lonlat_1d(z, x, y)
    image, inside = sample_classes(frame, z, lon_grid, lat_grid)
    if not inside.any() or not image.any():
        return TRANSPARENT_TILE
    return encode_png(image)
