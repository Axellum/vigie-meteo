"""Pluie au sol maintenant et chances de pluie de 0 à 90 min, apprises sur le radar et les pluviomètres : calcul **en ombre**.

Aucune de ces probabilités n'est servie aux clients de Vigie. À chaque image radar de la métropole, et seulement si `METEO_RAIN_MODEL_SHADOW` vaut 1, les quatre
probabilités sont calculées à l'emplacement des pluviomètres publics de Météo-France et rangées sur disque, pour être comparées plus
tard à ce qu'ils ont mesuré. Les entrées tirées du radar sont données à vigie-api (`latest.npz`, `GET /v1/rain-model/inputs`), qui y
ajoute l'air et la pluie des stations et refait le calcul, lui aussi en ombre. Il y joint 12 nombres qui ne servent pas aux arbres d'ici : si les
averses qui viennent ont grossi ou faibli depuis t-10 (`CHANGE_STEPS`). Une probabilité est un calcul, pas une mesure : elle ne doit jamais remplacer une valeur du radar.

Le calcul (données, notes et limites : `app/data/rain-model.md`) :

1. les images de t, t-5, t-10 et t-15 min, moyennées de 500 m à 1 km sur la grille de PIAF, au pas de 0,12 mm/h des archives ;
2. le mouvement des averses entre t-10 et t (`dense_flow`), lissé en donnant plus de poids aux endroits où il pleut ;
3. pour chaque point, le chemin que suit la pluie qui arrive sur lui, par pas de 5 min, et ce que le radar y voit, net et flouté ;
4. des arbres de décision, lus par NumPy seul (`app/data/rain-model.npz`), qui rendent une probabilité d'au moins 0,2 mm en 30 min.

Une seule carte floutée existe à la fois : elle est lue aux points, puis jetée. C'est ce qui tient le calcul dans la mémoire du serveur.
"""

from __future__ import annotations

import contextlib
import logging
import math
import os
import shutil
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from functools import lru_cache
from pathlib import Path

import numpy as np

from app.radar_grid import PIXEL_M, SIZE, TOP_M, RadarFrame, project
from app.radar_optflow import dense_flow
from app.radar_scale import CODE_LEVELS_MM_H

log = logging.getLogger(__name__)

DATA = Path(__file__).resolve().parent / "data"
MODEL_FILE = DATA / "rain-model.npz"
GAUGES_FILE = DATA / "rain-gauges.npz"
# `now` : au moins 0,2 mm de t-18 à t+12 min ; les autres : au moins 0,2 mm dans la demi-heure nommée.
TARGETS = ("now", "0-30", "30-60", "60-90")

# La grille PIAF sans sa dernière ligne ni sa dernière colonne ; les lignes montent vers le nord.
ROWS, COLS = 1050, 1650
LAT0, LON0, STEP_DEG = 41.0, -6.0, 0.01
KM_PIXEL = (1.112, 0.776)  # nord-sud, est-ouest à 46° N : les valeurs de l'apprentissage, à ne pas « corriger » seules
STEP_S = 300
STEPS = 18  # 90 min
IMAGES_NEEDED_S = 1800  # l'image de t-15 min doit être encore gardée quand le calcul de t passe, son retard compris
ARCHIVE_STEP_MM_H = 0.12  # 0,01 mm en 5 min, le pas des images d'archives
BLURS_KM = (2.0, 5.5, 13.0)
WET_MM_H = 0.1
# Où lire si les averses grossissent ou faiblissent : au point, puis d'où vient la pluie du milieu de chaque demi-heure, en pas de 5 min.
CHANGE_STEPS = (0, 3, 9, 15)
CHANGE_BLURS_KM, CHANGE_HIGHEST_KM = BLURS_KM[:2], 5.0
CHANGES = len(CHANGE_STEPS) * (len(CHANGE_BLURS_KM) + 1)
# Règle « il pleut » de vigie-api (ADR 0082), rangée à côté pour comparer : 0,1 mm/h sur place ou 0,5 mm/h à moins d'1 km.
RULE_AT_MM_H, RULE_NEAR_MM_H, RULE_RADIUS_PX = 0.1, 0.5, 2
LATEST = "latest.npz"  # la dernière image seulement : ses entrées pèsent dix fois les probabilités
PROBABILITY_SCALE = 200  # une probabilité sur disque : un octet, au demi-point près

# Le milieu (géométrique) de chaque palier d'intensité.
_CODE_MM_H = np.concatenate([[0.0], CODE_LEVELS_MM_H * 1.02930224**0.5]).astype(np.float32)


# ------------------------------------------------------------------------------------------------ filtres (NumPy seul)


def gaussian(field: np.ndarray, sigma: tuple[float, float], truncate: float = 3.0) -> np.ndarray:
    """Flou gaussien séparable, bords en miroir : les mêmes valeurs que `scipy.ndimage.gaussian_filter`, qui a servi à l'apprentissage."""
    out = np.asarray(field, dtype=np.float32)
    for axis, width in enumerate(sigma):
        radius = int(truncate * width + 0.5)
        kernel = np.exp(-0.5 * (np.arange(radius + 1) / width) ** 2)
        kernel /= kernel[0] + 2 * kernel[1:].sum()
        padded = np.pad(out, [(radius, radius) if a == axis else (0, 0) for a in (0, 1)], mode="symmetric")
        n = out.shape[axis]
        view = padded if axis == 0 else padded.T
        total = view[radius : radius + n] * np.float32(kernel[0])
        pair = np.empty_like(total)
        for k in range(1, radius + 1):
            np.add(view[radius - k : radius - k + n], view[radius + k : radius + k + n], out=pair)
            pair *= np.float32(kernel[k])
            total += pair
        out = total if axis == 0 else total.T
    return np.ascontiguousarray(out)


def highest_around(field: np.ndarray, km: float) -> np.ndarray:
    """Le plus fort dans le rectangle de `km` de part et d'autre de chaque maille."""
    out = field
    for axis, size in enumerate(KM_PIXEL):
        radius = int(round(km / size))
        n, window = field.shape[axis], 2 * radius + 1
        padded = np.pad(out, [(radius, radius) if a == axis else (0, 0) for a in (0, 1)], mode="symmetric")
        view = padded if axis == 0 else padded.T
        done = 1  # la fenêtre déjà couverte : elle double à chaque tour
        while done < window:
            shift = min(done, window - done)
            view = np.maximum(view[: len(view) - shift], view[shift:])
            done += shift
        out = view[:n] if axis == 0 else view[:n].T
    return np.ascontiguousarray(out)


def sample(field: np.ndarray, y: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Lecture bilinéaire aux points (lignes, colonnes) ; 0 hors de la carte."""
    row, col = np.floor(y).astype(np.int32), np.floor(x).astype(np.int32)
    inside = (row >= 0) & (col >= 0) & (row < field.shape[0] - 1) & (col < field.shape[1] - 1)
    row, col = np.where(inside, row, 0), np.where(inside, col, 0)
    wy, wx = y - row, x - col
    top = (1 - wx) * field[row, col] + wx * field[row, col + 1]
    bottom = (1 - wx) * field[row + 1, col] + wx * field[row + 1, col + 1]
    return np.where(inside, (1 - wy) * top + wy * bottom, 0).astype(np.float32)


# ------------------------------------------------------------------------------------------------ images à 1 km


@lru_cache(1)
def _cells() -> tuple[np.ndarray, np.ndarray]:
    """Pour chaque maille de 1 km : la ligne et la colonne du coin des 2 x 2 pixels de 500 m autour de son centre."""
    row, col = np.empty((ROWS, COLS), np.int16), np.empty((ROWS, COLS), np.int16)
    for top in range(0, ROWS, 70):  # par bandes : la projection de toute la grille d'un coup prendrait 40 Mo de plus
        lines = slice(top, min(top + 70, ROWS))
        lon, lat = np.meshgrid(LON0 + STEP_DEG * np.arange(COLS), LAT0 + STEP_DEG * np.arange(ROWS)[lines])
        x, y = project(lat, lon)
        row[lines] = np.clip(np.rint((TOP_M - y) / PIXEL_M) - 1, 0, SIZE - 2)
        col[lines] = np.clip(np.rint(x / PIXEL_M) - 1, 0, SIZE - 2)
    return row, col


def _mean_2x2(read: Callable[[np.ndarray, np.ndarray], np.ndarray]) -> np.ndarray:
    row, col = _cells()
    total = np.zeros((ROWS, COLS), np.float32)
    for r, c in ((0, 0), (1, 0), (0, 1), (1, 1)):
        total += read(row + r, col + c)
    return total * np.float32(0.25)


def covered_1km(covered: np.ndarray) -> np.ndarray:
    return _mean_2x2(lambda r, c: covered[r, c]) > 0.99


def rain_1km(codes: np.ndarray, covered: np.ndarray) -> np.ndarray:
    """La lame d'eau en mm/h à 1 km, au pas des archives ; 0 là où le radar ne mesure pas (`covered`, à 1 km)."""
    mm_h = _mean_2x2(lambda r, c: _CODE_MM_H[codes[r, c]])
    return np.where(covered, np.rint(mm_h / ARCHIVE_STEP_MM_H) * ARCHIVE_STEP_MM_H, 0).astype(np.float32)


# ------------------------------------------------------------------------------------------------ entrées du modèle


def motion(before: np.ndarray, now: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Le déplacement (lignes, colonnes) en mailles pour 5 min, d'après les images de t-10 et t. Nul s'il ne pleut presque nulle part."""

    def half(v: np.ndarray) -> np.ndarray:
        return np.log1p(v.reshape(ROWS // 2, 2, COLS // 2, 2).mean(axis=(1, 3)))

    a, b = half(before), half(now)
    flow = dense_flow(a, b, max_disp=20.0, min_wet=0.0005)
    if flow is None:
        zero = np.zeros((ROWS, COLS), np.float32)
        return zero, zero
    # Loin des averses le mouvement estimé tombe à zéro : celui des averses voisines y est prolongé.
    weight = gaussian(np.minimum(np.minimum(a, b), 1.5), (3.0, 3.0), truncate=4.0)
    spread = gaussian(weight, (10.0, 10.0)) + 1e-4
    out = []
    for v in flow:
        mean = float((v * weight).sum() / weight.sum())
        smooth = (gaussian(v * weight, (10.0, 10.0)) + 1e-4 * mean) / spread
        # Le couple couvre 10 min et cette grille 2 mailles : les deux facteurs se compensent.
        out.append(np.repeat(np.repeat(smooth, 2, 0), 2, 1).astype(np.float32))
    return out[0], out[1]


def features(
    images: Callable[[int], np.ndarray], covered: np.ndarray, epoch: int, row: np.ndarray, col: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Les 52 entrées de chaque point, dans l'ordre de l'apprentissage, les points dont tout le chemin est couvert par le radar, et les
    12 nombres de l'évolution en amont : pour chaque pas de `CHANGE_STEPS`, l'écart entre t et t-10 le long du mouvement, sur la carte
    floutée à 2 puis 5,5 km et sur le plus fort à 5 km.

    `images(minutes)` rend l'image à 1 km de 0, -5, -10 ou -15 min."""
    now, old = images(0), images(-10)
    vy, vx = motion(old, now)
    y, x = row.astype(np.float32), col.astype(np.float32)
    path_y, path_x = np.empty((STEPS, len(row)), np.float32), np.empty((STEPS, len(row)), np.float32)
    for k in range(STEPS):
        dy, dx = sample(vy, y, x), sample(vx, y, x)
        y, x = y - dy, x - dx
        path_y[k], path_x[k] = y, x
    here_vy, here_vx = vy[row, col], vx[row, col]
    del vy, vx

    def along(field: np.ndarray) -> np.ndarray:
        """La carte lue sur les 18 pas du chemin, rangée par demi-heure : (3, 6, points)."""
        return np.stack([sample(field, path_y[k], path_x[k]) for k in range(STEPS)]).reshape(3, 6, -1)

    def upstream(field: np.ndarray, earlier: int = 0) -> np.ndarray:
        """La carte lue en amont, en ligne droite avec le mouvement au point : (4, points). `earlier` : de combien de pas elle est plus vieille."""
        steps = [k + earlier for k in CHANGE_STEPS]
        return np.stack([np.log1p(sample(field, row - k * here_vy, col - k * here_vx)) for k in steps])

    paths, here, change = [along(now)], [now[row, col]], []
    for km in BLURS_KM:
        blurred = gaussian(now, (km / KM_PIXEL[0], km / KM_PIXEL[1]))
        paths.append(along(blurred))
        here.append(blurred[row, col])
        if km in CHANGE_BLURS_KM:
            change.append(upstream(blurred))
    for km in (CHANGE_HIGHEST_KM, 15.0):
        highest = highest_around(now, km)
        paths.append(along(highest))
        here.append(highest[row, col])
        if km == CHANGE_HIGHEST_KM:
            change.append(upstream(highest))
    wet = (now >= WET_MM_H).astype(np.float32)
    for km in (5.5, 13.0):
        paths.append(along(gaussian(wet, (km / KM_PIXEL[0], km / KM_PIXEL[1]))))
    change[2] -= upstream(highest_around(old, CHANGE_HIGHEST_KM), earlier=2)
    for i, km in enumerate(CHANGE_BLURS_KM):
        past = gaussian(old, (km / KM_PIXEL[0], km / KM_PIXEL[1]))  # la dernière, à 5,5 km, sert aussi aux 52 entrées
        change[i] -= upstream(past, earlier=2)
    came_from = sample(past, row - 2 * here_vy, col - 2 * here_vx)

    out: list[np.ndarray] = []
    for w in range(3):
        out += [p[w].mean(0) / 2 for p in paths[:4]]  # mm en 30 min : net, puis flouté à 2, 5,5 et 13 km
        out += [paths[0][w].max(0), (paths[0][w] >= WET_MM_H).mean(0)]
        out += [p[w].mean(0) for p in paths[4:]]
        out.append(paths[2][w][-1])
    out += here
    out += [images(-5)[row, col], old[row, col], images(-15)[row, col]]
    out += [np.log1p(here[2]) - np.log1p(came_from), np.log1p(here[2]) - np.log1p(past[row, col])]
    out += [np.hypot(here_vy * KM_PIXEL[0], here_vx * KM_PIXEL[1]) * 12, here_vy, here_vx]
    hour = (epoch % 86400) / 86400 * 2 * np.pi
    day = datetime.fromtimestamp(epoch, tz=UTC).timetuple().tm_yday / 365.25 * 2 * np.pi
    share = float((now[covered] >= 0.5).mean()) if covered.any() else 0.0
    out += [np.full(len(row), v) for v in (np.sin(hour), np.cos(hour), np.sin(day), np.cos(day), share)]
    seen = covered[row, col] & (along(covered.astype(np.float32)).min(axis=(0, 1)) > 0.5)
    return np.stack(out, axis=1).astype(np.float32), seen, np.stack(change, axis=1).reshape(CHANGES, -1).T.astype(np.float32)


# ------------------------------------------------------------------------------------------------ arbres


@dataclass(frozen=True)
class Trees:
    """Les arbres d'une question, bout à bout. Une feuille se renvoie à elle-même."""

    roots: np.ndarray
    feature: np.ndarray
    threshold: np.ndarray
    left: np.ndarray
    right: np.ndarray
    value: np.ndarray
    baseline: float
    depth: int

    def probability(self, x: np.ndarray) -> np.ndarray:
        node = np.broadcast_to(self.roots, (len(x), len(self.roots))).copy()
        points = np.arange(len(x))[:, None]
        for _ in range(self.depth):
            goes_left = x[points, self.feature[node]] <= self.threshold[node]
            node = np.where(goes_left, self.left[node], self.right[node])
        return 1 / (1 + np.exp(-(self.baseline + self.value[node].sum(axis=1))))


@lru_cache(1)
def load_model(path: Path = MODEL_FILE) -> dict[str, Trees]:
    with np.load(path) as z:
        return {
            t: Trees(
                *(z[f"{t}/{name}"] for name in ("roots", "feature", "threshold", "left", "right", "value")),
                baseline=float(z[f"{t}/baseline"]),
                depth=int(z[f"{t}/depth"]),
            )
            for t in TARGETS
        }


def probabilities(x: np.ndarray) -> np.ndarray:
    """(points, 4) : la probabilité de chaque question de `TARGETS`."""
    return np.stack([trees.probability(x) for trees in load_model().values()], axis=1)


# ------------------------------------------------------------------------------------------------ ombre


def radar_rule(codes: np.ndarray, lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    """Ce que dit la règle « il pleut » de vigie-api sur la même image, sans sa clause PIAF."""
    x, y = project(lat, lon)
    row, col = ((TOP_M - y) / PIXEL_M).astype(int), (x / PIXEL_M).astype(int)
    r = RULE_RADIUS_PX
    disc = [(i, j) for i in range(-r, r + 1) for j in range(-r, r + 1) if i * i + j * j <= r * r]
    near = np.max([_CODE_MM_H[codes[np.clip(row + i, 0, SIZE - 1), np.clip(col + j, 0, SIZE - 1)]] for i, j in disc], axis=0)
    return (_CODE_MM_H[codes[row, col]] >= RULE_AT_MM_H) | (near >= RULE_NEAR_MM_H)


def _write(target: Path, **arrays: object) -> None:
    """Un `.npz` écrit à côté puis mis en place d'un coup : un lecteur a l'ancien ou le nouveau, jamais un morceau."""
    tmp = target.with_name(f"{target.name}.{os.getpid()}.tmp")
    try:
        with tmp.open("wb") as handle:
            np.savez_compressed(handle, **arrays)
        os.replace(tmp, target)
    except BaseException:
        with contextlib.suppress(OSError):
            tmp.unlink()
        raise


class RainShadow:
    """Calcule aux pluviomètres, à chaque image, range `<jour>/<fin du cumul>.npz` et les entrées dans `latest.npz`. Ne demande rien à personne."""

    def __init__(
        self,
        directory: str | Path,
        load: Callable[[int], RadarFrame | None],
        covered: Callable[[], np.ndarray],
        keep_days: int = 30,
        gauges: Path = GAUGES_FILE,
    ) -> None:
        self.directory = Path(directory)
        self._load = load
        self._covered = covered
        self.keep_days = keep_days
        with np.load(gauges) as z:
            lat, lon, self.station = z["lat"], z["lon"], z["station"]
        self.lat, self.lon = lat, lon
        self.row = np.rint((lat - LAT0) / STEP_DEG).astype(int)
        self.col = np.rint((lon - LON0) / STEP_DEG).astype(int)

    def path(self, epoch: int) -> Path:
        return self.directory / datetime.fromtimestamp(epoch, tz=UTC).strftime("%Y-%m-%d") / f"{epoch}.npz"

    def run(self, epoch: int) -> bool:
        """Vrai si l'image a été calculée ; faux si elle l'était déjà ou s'il manque une des quatre images."""
        target = self.path(epoch)
        if target.exists():
            return False
        self.purge(epoch)  # avant d'écrire : un disque plein se libère même si l'écriture échoue
        started = time.perf_counter()
        covered = covered_1km(self._covered())
        rule: np.ndarray | None = None

        def image(minutes: int) -> np.ndarray:
            nonlocal rule
            frame = self._load(epoch + 60 * minutes)
            if frame is None:
                raise LookupError(f"image {minutes} min absente")
            if minutes == 0:
                rule = radar_rule(frame.codes, self.lat, self.lon)
            return rain_1km(frame.codes, covered)

        try:
            x, seen, change = features(image, covered, epoch, self.row, self.col)
        except LookupError as exc:  # après un arrêt ou une panne du radar : rien n'est rangé, jamais une valeur inventée
            log.info("pluie apprise : %s, image %d passée", exc, epoch)
            return False
        chances = np.rint(probabilities(x) * PROBABILITY_SCALE).astype(np.uint8)
        found = {"station": self.station, "chances": chances, "seen": seen, "rule": rule}
        target.parent.mkdir(parents=True, exist_ok=True)
        radar = {"inputs": x, "seen": seen, "change": change}
        _write(self.directory / LATEST, epoch=epoch, station=self.station, lat=self.lat, lon=self.lon, **radar)
        _write(target, computed_at=time.time(), seconds=time.perf_counter() - started, **found)
        return True

    def purge(self, now: float) -> None:
        """Retire les jours plus vieux que `keep_days`. Ne touche qu'aux dossiers nommés comme un jour."""
        if not self.directory.is_dir():
            return
        oldest = math.floor(now / 86400) - self.keep_days
        for day in self.directory.iterdir():
            with contextlib.suppress(ValueError):
                if datetime.strptime(day.name, "%Y-%m-%d").replace(tzinfo=UTC).timestamp() // 86400 < oldest:
                    shutil.rmtree(day, ignore_errors=True)
